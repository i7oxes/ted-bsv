from collections import Counter
from dataclasses import dataclass
from statistics import mean, stdev
from typing import Any, Literal

import numpy as np

from .records import Person, verify_cohort
from .visits import baseline


@dataclass(frozen=True)
class BaselineProfile:
    person: Person
    age_years: float | None
    sex: str | None
    smoking: Literal["never", "current", "former"] | None
    thyroid_status: str | None
    duration_months: float | None
    previous_medical: bool | None
    previous_radiation: bool | None

    def __post_init__(self) -> None:
        if self.age_years is not None and self.age_years < 0:
            raise ValueError("Invalid age")
        if self.duration_months is not None and self.duration_months < 0:
            raise ValueError("Invalid disease duration")


def describe(values: list[float | None]) -> dict[str, Any]:
    valid = [v for v in values if v is not None]
    output: dict[str, Any] = {
        "measured": len(valid),
        "missing": len(values) - len(valid),
    }
    if valid:
        q1, median, q3 = np.quantile(valid, [0.25, 0.5, 0.75])
        output.update(
            mean=mean(valid),
            sd=stdev(valid) if len(valid) > 1 else None,
            lower_quartile=float(q1),
            median=float(median),
            upper_quartile=float(q3),
        )
    return output


def frequencies(values: list[Any]) -> dict[str, Any]:
    labels = Counter(str(v) for v in values if v is not None)
    known = sum(labels.values())
    return {
        "observed": known,
        "missing": len(values) - known,
        "levels": {
            k: {"n": v, "fraction_known": v / known} for k, v in sorted(labels.items())
        },
    }


def baseline_characteristics(rows: list[BaselineProfile]) -> dict[str, Any]:
    output: dict[str, Any] = {"participants": len(rows)}
    for field in (
        "smoking",
        "sex",
        "thyroid_status",
        "previous_medical",
        "previous_radiation",
    ):
        output[field] = frequencies([getattr(row, field) for row in rows])
    for field in ("age_years", "duration_months"):
        output[field] = describe([getattr(row, field) for row in rows])
    people = [row.person for row in rows]
    positions: list[float | None] = []
    targets: list[float | None] = []
    asymmetries: list[float | None] = []
    for p in people:
        first = baseline(p)
        eyes = []
        if first:
            for side in p.intended():
                value = first.eye(side)
                if value is not None:
                    eyes.append(value.mean())
        positions.append(mean(eyes) if eyes else None)
        targets.append(
            mean(p.plan(side).target for side in p.intended()) if p.intended() else None
        )
        if len(p.intended()) == 2:
            asymmetries.append(abs(eyes[1] - eyes[0]) if len(eyes) == 2 else None)
    output["baseline_mean_mm"] = describe(positions)
    output["target_mean_mm"] = describe(targets)
    output["bilateral_asymmetry_mm"] = describe(asymmetries)
    output["deviation"] = describe([p.deviation for p in people])
    output["restriction"] = describe(
        [max(eye.restriction for eye in p.orbits) for p in people]
    )
    output["bilateral"] = frequencies(
        [len(p.intended()) == 2 if p.intended() else None for p in people]
    )
    output["both_ct"] = frequencies([all(o.anatomy for o in p.orbits) for p in people])
    output["paired_photographs"] = frequencies(
        [all(o.motion for o in p.orbits) for p in people]
    )
    if people and people[0].study != "historical":
        output["experience"] = describe([p.assigned().experience for p in people])
    return output


def profiles(rows: list[BaselineProfile]) -> dict[str, Any]:
    study = rows[0].person.study
    verify_cohort([r.person for r in rows], study)
    strata = {}
    for centre in sorted({r.person.centre for r in rows}):
        members = [r for r in rows if r.person.centre == centre]
        strata[centre] = baseline_characteristics(members)
    report: dict[str, Any] = {
        "overall": baseline_characteristics(rows),
        "sites": strata,
    }
    if study != "historical":
        report["assignment"] = {
            arm: baseline_characteristics(
                [r for r in rows if r.person.assigned().assigned == arm]
            )
            for arm in ("assisted", "control")
        }
    return report
