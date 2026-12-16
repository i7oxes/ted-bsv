from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .archive import Review
from .endpoints import assess
from .records import Person, Side, verify_cohort
from .visits import baseline

Vector = NDArray[np.float64]
Indices = NDArray[np.int64]
Tier = Literal["clinical", "index_ct", "paired_ct", "movement"]
Cohort = Literal["development", "independent", "temporal"]
TIERS: tuple[Tier, ...] = ("clinical", "index_ct", "paired_ct", "movement")
SIDES: tuple[Side, Side] = ("R", "L")


@dataclass(frozen=True)
class Example:
    key: str
    site: str
    scanner: str
    period: str
    restriction: float
    features: dict[str, float | None]
    event: float | None
    reduction: float | None
    reason: str | None


@dataclass(frozen=True)
class Partition:
    development: list[Person]
    independent: list[Person]
    temporal: list[Person]


def partition(rows: list[Person], review: Review) -> Partition:
    verify_cohort(rows, "historical")
    if review.external_centre is None or review.temporal_start is None:
        raise ValueError("Specify both locked cohort boundaries before development")
    parts = Partition([], [], [])
    for p in rows:
        if not p.eligible:
            continue
        if p.centre == review.external_centre:
            parts.independent.append(p)
        elif p.calendar >= review.temporal_start:
            parts.temporal.append(p)
        else:
            parts.development.append(p)
    if not all((parts.development, parts.independent, parts.temporal)):
        raise ValueError("An eligible cohort is empty")
    if {p.centre for p in parts.temporal} - {p.centre for p in parts.development}:
        raise ValueError("Temporal records must come from development sites")
    return parts


def index_side(person: Person, positions: dict[Side, float]) -> Side:
    intended = person.intended()
    if len(intended) == 1:
        return intended[0]
    return "R" if positions["R"] >= positions["L"] else "L"


def imaging(person: Person, side: Side, prefix: str) -> dict[str, float | None]:
    anatomy = person.orbit(side).anatomy
    if anatomy is None:
        return {}
    return {
        f"{prefix}_bone": anatomy.orbit,
        f"{prefix}_medial_rectus": anatomy.medial_rectus,
        f"{prefix}_lateral_rectus": anatomy.lateral_rectus,
    }


def movements(person: Person) -> dict[str, float | None]:
    right = person.orbit("R").motion
    left = person.orbit("L").motion
    if not right or not left:
        return {}
    result: dict[str, float | None] = {}
    for field in ("amplitudes", "angles"):
        pairs = zip(getattr(right, field), getattr(left, field), strict=True)
        for i, (r, left_value) in enumerate(pairs):
            name = f"{field}_{i}"
            result[f"R_{name}"] = r
            result[f"L_{name}"] = left_value
            result[f"difference_{name}"] = (
                None if r is None or left_value is None else r - left_value
            )
    return result


def features(person: Person, tier: Tier) -> tuple[dict[str, float | None], str | None]:
    if not person.intended():
        return {}, "missing_preoperative_plan"
    first = baseline(person)
    if not first or not person.plan_supported:
        return {}, "baseline_or_support"
    values: dict[str, float | None] = {
        "deviation": person.deviation,
        "bilateral": float(len(person.intended()) == 2),
    }
    positions: dict[Side, float] = {}
    for side in SIDES:
        eye = first.eye(side)
        if eye and eye.usable():
            positions[side] = eye.mean()
        orbit = person.orbit(side)
        values[f"{side}_position"] = positions.get(side)
        values[f"{side}_restriction"] = orbit.restriction
        values[f"{side}_planned"] = float(orbit.plan is not None)
        for field in ("medial", "lateral", "target"):
            values[f"{side}_{field}"] = (
                getattr(orbit.plan, field) if orbit.plan else 0.0
            )
    if tier == "clinical":
        return values, None
    index = index_side(person, positions)
    scans = imaging(person, index, "index")
    if not scans or all(x is None for x in scans.values()):
        return {}, "missing_index_ct"
    values["index_right"] = float(index == "R")
    values.update(scans)
    if tier == "index_ct":
        return values, None
    other = imaging(person, "L" if index == "R" else "R", "other")
    if not other or all(x is None for x in other.values()):
        return {}, "missing_other_ct"
    values.update(other)
    if tier == "movement":
        photo = movements(person)
        for side in SIDES:
            for kind in ("angles", "amplitudes"):
                if not any(
                    v is not None
                    for k, v in photo.items()
                    if k.startswith(f"{side}_{kind}")
                ):
                    return {}, "missing_movement"
        values.update(photo)
    return values, None


def examples(rows: list[Person], tier: Tier) -> list[Example]:
    result = []
    for person in rows:
        inputs, reason = features(person, tier)
        endpoints = assess(person)
        outcome = endpoints.components.composite
        risk = float(outcome) if outcome is not None else None
        restriction = max(o.restriction for o in person.orbits)
        result.append(
            Example(
                person.key,
                person.centre,
                person.scanner,
                person.period,
                restriction,
                inputs,
                risk,
                endpoints.position_change(),
                reason,
            )
        )
    return result


def feasibility(rows: list[Person]) -> dict[str, object]:
    result: dict[str, object] = {}
    for centre in sorted({p.centre for p in rows}):
        group = [p for p in rows if p.centre == centre]
        eligible = [p for p in group if p.eligible]
        planned = [p for p in eligible if p.intended()]
        outcomes = [assess(p) for p in planned]
        metrics = {}
        for tier in TIERS:
            sample = examples(eligible, tier)
            available = [e for e in sample if not e.reason]
            metrics[tier] = {
                "available": len(available),
                "event": sum(e.event is not None for e in available),
                "reduction": sum(e.reduction is not None for e in available),
                "both": sum(
                    e.event is not None and e.reduction is not None for e in available
                ),
                "excluded": dict(Counter(e.reason for e in sample if e.reason)),
            }
        dates = [p.calendar for p in group]
        result[centre] = {
            "records": len(group),
            "eligible": len(eligible),
            "missing_preoperative_plan": len(eligible) - len(planned),
            "documented_plan": {
                "records": len(planned),
                "event_known": sum(
                    o.components.composite is not None for o in outcomes
                ),
                "reduction_known": sum(
                    o.position_change() is not None for o in outcomes
                ),
                "both_known": sum(
                    o.components.composite is not None
                    and o.position_change() is not None
                    for o in outcomes
                ),
                "visit_missing": sum(o.day is None for o in outcomes),
                "rescue_unknown": sum(o.components.rescue is None for o in outcomes),
            },
            "range": [min(dates), max(dates)],
            "imaging": dict(Counter(p.scanner for p in group)),
            "protocols": dict(Counter(p.acquisition or "unknown" for p in group)),
            "missing_reasons": dict(
                Counter(p.missing_reason for p in group if p.missing_reason)
            ),
            "available_by_tier": metrics,
        }
    return result


def matrix(rows: list[Example], names: tuple[str, ...]) -> Vector:
    if not rows or not names or any(set(r.features) != set(names) for r in rows):
        raise ValueError("Inconsistent predictor groups")
    return np.array(
        [[row.features[k] for k in names] for row in rows], dtype=np.float64
    )


@dataclass(frozen=True)
class Scaling:
    median: Vector
    centre: Vector
    scale: Vector
    active: NDArray[np.bool_]

    @classmethod
    def fit(cls, x: Vector) -> "Scaling":
        available = np.isfinite(x).any(axis=0)
        median = np.zeros(x.shape[1], dtype=np.float64)
        median[available] = np.nanmedian(x[:, available], axis=0)
        filled = np.where(np.isnan(x), median, x)
        centre = filled.mean(axis=0)
        sd = filled.std(axis=0)
        active = available & (sd > 1e-12)
        return cls(median, centre, np.where(active, sd, 1.0), active)

    def apply(self, x: Vector) -> Vector:
        if x.ndim != 2 or x.shape[1] != self.median.size:
            raise ValueError("Feature width mismatch")
        filled = np.where(np.isnan(x), self.median, x)
        values = (filled - self.centre) / self.scale
        values[:, ~self.active] = 0
        return values


def inner_folds(
    keys: list[str], count: int, seed: int
) -> list[tuple[Indices, Indices]]:
    if len(keys) != len(set(keys)) or len(keys) < count:
        raise ValueError("Need distinct participants in every fold")
    order = np.argsort(keys)
    permuted = np.random.default_rng(seed).permutation(order)
    folds = []
    for validation in np.array_split(permuted, count):
        training = np.setdiff1d(order, validation)
        folds.append((training, validation))
    return folds
