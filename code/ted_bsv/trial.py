from collections import Counter
from typing import Any

import numpy as np
from scipy.stats import rankdata

from .archive import Settings
from .contrasts import completed_contrasts, crude, decision, designs
from .endpoints import (
    Outcome,
    Rule,
    assess,
    component_report,
    persistence,
    state_counts,
)
from .estimation import Estimate, independent_columns, linear_effect
from .missingness import imputations, linked_data, shifted
from .predictors import Vector
from .records import Person, verify_cohort
from .visits import baseline, select


def catastrophic_summary(rows: list[Person], outcomes: list[Outcome]) -> dict[str, Any]:
    failures = np.array([bool(p.catastrophe) for p in rows])
    group = np.array([float(p.assigned().assigned == "assisted") for p in rows])
    composite = np.asarray([e.components.composite for e in outcomes], dtype=float)
    reduction = np.asarray([e.position_change() for e in outcomes], dtype=float)
    failure_event = np.where(failures, 1.0, composite)
    position_rank = np.where(failures, -np.inf, reduction)
    available = ~np.isnan(position_rank)
    ranked = rankdata(position_rank[available], method="average")
    ranks: dict[str, Any] = {}
    for i, label in enumerate(("control", "assisted")):
        subset = ranked[group[available] == i]
        ranks[label] = {
            "n": len(subset),
            "mean_rank": float(subset.mean()) if subset.size else None,
            "events": dict(
                Counter(
                    p.catastrophe
                    for p in rows
                    if p.catastrophe and p.assigned().assigned == label
                )
            ),
        }
    return {
        "binary_failure": crude(group, failure_event),
        "worst_rank": ranks,
        "unknown_position_excluded": int((~available).sum()),
    }


def primary(
    rows: list[Person],
    settings: Settings,
    rule: Rule = "primary",
    nested: bool = False,
    sensitivity: bool = False,
) -> dict[str, Any]:
    verify_cohort(rows, "trial")
    design = designs(rows, nested)
    endpoints = [assess(p, rule=rule) for p in rows]
    linked = linked_data(rows, endpoints, design.mar)
    observed, _ = linked.reconstruct(linked.values)
    result: dict[str, Any] = {
        "crude": crude(linked.assigned, observed),
        "n": len(rows),
        "ordinary_or_undefined_missing": int(linked.missing().sum()),
    }
    if any(e.undefined_event or e.undefined_reduction for e in endpoints):
        result["decision"] = decision({}, {}, {}, settings.review.margin_mm, True)
        result["catastrophe"] = catastrophic_summary(rows, endpoints)
        result["imputations"] = 0
        return result
    cfg = settings.engineering
    completed = np.stack(list(imputations(linked, cfg)))
    result["imputations"] = len(completed) if linked.missing().any() else 0
    estimates = completed_contrasts(
        design, linked, completed, cfg.bootstrap, cfg.seed, settings.review.margin_mm
    )
    result.update(estimates)
    if sensitivity and linked.missing().any():
        shifts = []
        for odds in cfg.odds_grid:
            for loss in cfg.loss_grid_mm:
                if odds == 1 and loss == 0:
                    continue
                moved = shifted(linked, completed, odds, loss, cfg.seed)
                entry = completed_contrasts(
                    design,
                    linked,
                    moved,
                    cfg.bootstrap,
                    cfg.seed,
                    settings.review.margin_mm,
                )
                shifts.append({"odds": odds, "loss_mm": loss, **entry})
        result["shifts"] = shifts
        result["first_changes"] = tipping(estimates["decision"], shifts)
    return result


def tipping(initial: dict[str, Any], grid: list[dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for endpoint in ("superiority", "noninferiority", "joint", "supported"):
        candidates = [
            row
            for row in grid
            if initial.get(endpoint) is not None
            and row["decision"].get(endpoint) is not None
            and row["decision"][endpoint] != initial[endpoint]
        ]
        frontier = []
        for row in candidates:
            odds = row["odds"]
            loss = row["loss_mm"]
            if any(
                other["odds"] <= odds
                and other["loss_mm"] <= loss
                and (other["odds"] < odds or other["loss_mm"] < loss)
                for other in candidates
            ):
                continue
            frontier.append({"odds": odds, "loss_mm": loss})
        output[endpoint] = frontier
    return output


def influence(rows: list[Person], settings: Settings) -> dict[str, Any]:
    leave_out = {}
    for centre in sorted({p.centre for p in rows}):
        retained = [p for p in rows if p.centre != centre]
        if len({p.assigned().assigned for p in retained}) < 2:
            leave_out[centre] = {
                "status": "BLOCKED",
                "reason": "Insufficient centres or groups",
            }
        else:
            leave_out[centre] = primary(retained, settings)
    return {
        "omit_centre": leave_out,
        "surgeon_within_centre": primary(rows, settings, nested=True),
    }


def adherence_summary(rows: list[Person]) -> dict[str, Any]:
    allocations = [p.assigned() for p in rows]
    included = [a for a in allocations if a.adherent()]
    reasons = {
        "major_eligibility": sum(a.eligibility_error for a in allocations),
        "never_started": sum(a.initial is None for a in allocations),
        "opposite_strategy": sum(
            a.initial is not None and a.initial != a.assigned for a in allocations
        ),
        "prohibited_intervention": sum(a.prohibited for a in allocations),
    }
    return {
        "assigned": len(rows),
        "included": len(included),
        "excluded": len(rows) - len(included),
        "overlapping_reasons": reasons,
        "included_takeovers": sum(a.takeover for a in included),
        "included_bilateral": sum(
            len(p.intended()) == 2 and p.assigned().adherent() for p in rows
        ),
    }


def descriptive(rows: list[Person]) -> dict[str, Any]:
    summary = {}
    for arm in ("control", "assisted"):
        arm_rows = [p for p in rows if p.assigned().assigned == arm]
        summary[arm] = {
            "six_months": component_report(arm_rows, "M6"),
            "twelve_months": component_report(arm_rows, "M12"),
            "present_both_visits": state_counts([persistence(p) for p in arm_rows]),
            "masking_disclosures": sum(
                v.masking_breach for p in arm_rows for v in p.visits
            ),
            "takeovers": sum(p.assigned().takeover for p in arm_rows),
            "cancelled": sum(p.assigned().initial is None for p in arm_rows),
            "adherence": adherence_summary(arm_rows),
        }
    return summary


def continuous_measure(person: Person, window: str, name: str) -> float | None:
    visit = baseline(person) if window == "BL" else select(person, window)
    if visit is None or visit.function is None:
        return None
    function = visit.function
    if name == "field_fraction":
        return function.field_fraction()
    value = getattr(function, name)
    return float(value) if value is not None else None


def adjusted_secondary(arm: Vector, base: Vector, followup: Vector) -> dict[str, Any]:
    valid = np.isfinite(base) & np.isfinite(followup)
    x = np.column_stack([np.ones(len(arm)), arm, base])[valid]
    if len(x) <= 3 or len(np.unique(x[:, 1])) < 2:
        return {"status": "BLOCKED", "n": len(x)}
    x = independent_columns(x)
    if np.max(np.diag(x @ np.linalg.pinv(x))) >= 1 - 1e-10:
        return {"status": "BLOCKED", "n": len(x)}
    return {"n": len(x), **linear_effect(x, followup[valid]).interval()}


def risk_difference(arm: Vector, outcome: Vector) -> dict[str, Any]:
    report = crude(arm, outcome)
    diff = report["risk_difference"]
    if diff is None:
        return report
    variance = 0.0
    for group in ("control", "assisted"):
        p = report[group]["risk"]
        variance += p * (1 - p) / report[group]["known"]
    report["interval"] = Estimate(diff, variance).interval()
    return report


def secondary(rows: list[Person]) -> dict[str, Any]:
    arm = np.array([float(p.assigned().assigned == "assisted") for p in rows])
    results: dict[str, Any] = {}
    for window in ("H24", "D7", "M1", "M3", "M6", "M12"):
        data = {}
        for name in (
            "distance_item",
            "reading_item",
            "visual_function",
            "appearance",
            "field_fraction",
            "horizontal",
            "vertical",
            "ductions",
        ):
            base = np.array(
                [continuous_measure(p, "BL", name) for p in rows], dtype=float
            )
            follow = np.array(
                [continuous_measure(p, window, name) for p in rows], dtype=float
            )
            data[name] = adjusted_secondary(arm, base, follow)
        selected = [select(p, window) for p in rows]
        symptoms = np.asarray(
            [v.primary.binocular() if v and v.primary else None for v in selected],
            dtype=float,
        )
        data["diplopia"] = risk_difference(arm, symptoms)
        if window in ("M6", "M12"):
            outcomes = [assess(p, "M6" if window == "M6" else "M12") for p in rows]
            for component in ("rescue", "overlap"):
                values = np.asarray(
                    [getattr(o.components, component) for o in outcomes], dtype=float
                )
                data[component] = risk_difference(arm, values)
            attainment = np.array(
                [o.attained(p.repeat_day) for p, o in zip(rows, outcomes, strict=True)],
                dtype=float,
            )
            data["target_without_repeat"] = risk_difference(arm, attainment)
        results[window] = data
    return results


def interactions(rows: list[Person]) -> dict[str, Any]:
    design = designs(rows)
    endpoints = [assess(p) for p in rows]
    outcomes = {
        "event": np.asarray([e.components.composite for e in endpoints], dtype=float),
        "position": np.asarray([e.position_change() for e in endpoints], dtype=float),
    }
    modifiers = {
        "restriction": [max(o.restriction for o in p.orbits) for p in rows],
        "bilateral": [float(len(p.intended()) == 2) for p in rows],
        "experience": [p.assigned().experience for p in rows],
    }
    result = {}
    for label, values in modifiers.items():
        modifier = np.array(values, dtype=float)
        modifier -= modifier.mean()
        effects: dict[str, Any] = {}
        for endpoint, y in outcomes.items():
            base = design.binary if endpoint == "event" else design.position
            valid = np.isfinite(y)
            if len(np.unique(base[valid, 1])) != 2:
                effects[endpoint] = {"status": "BLOCKED"}
                continue
            x = independent_columns(np.column_stack([base, modifier])[valid])
            augmented = np.column_stack([x, modifier[valid] * x[:, 1]])
            if (
                np.linalg.matrix_rank(augmented) < augmented.shape[1]
                or np.max(np.diag(augmented @ np.linalg.pinv(augmented))) >= 1 - 1e-10
            ):
                effects[endpoint] = {"status": "BLOCKED"}
                continue
            effects[endpoint] = linear_effect(augmented, y[valid], -1).interval()
        result[label] = effects
    return result


def trial_analysis(
    rows: list[Person], settings: Settings, full: bool
) -> dict[str, Any]:
    main = primary(rows, settings, sensitivity=full)
    out = {
        "primary": main,
        "observed": descriptive(rows),
        "secondary": secondary(rows),
        "heterogeneity": interactions(rows),
    }
    if full:
        out["fixed_day_180"] = primary(rows, settings, "fixed")
        out["uncertain_indications"] = primary(rows, settings, "broad")
        out["influence"] = influence(rows, settings)
        out["worst_rank"] = catastrophic_summary(rows, [assess(p) for p in rows])
    return out
