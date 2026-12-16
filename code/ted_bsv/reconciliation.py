from collections import Counter
from dataclasses import dataclass
from math import isclose
from statistics import fmean
from typing import Any

from .endpoints import Rule, adjudicate, assess
from .records import Hertel, Person, Response, Side, State, Visit, verify_cohort
from .visits import baseline


@dataclass(frozen=True)
class IndependentRead:
    baseline_day: int | None
    day: int | None
    diplopia: State
    rescue: State
    event: State
    eyes: dict[Side, float | None]
    average: float | None


def read_exam(test: Response | None) -> State:
    if test is None or not test.safe or test.distance != 6.0:
        return None
    if not all((test.straight, test.habitual, test.unaided)):
        return None
    if test.double is not True:
        return test.double
    confirmation = (test.left_covered_single, test.right_covered_single)
    return True if confirmation == (True, True) else None


def read_treatment(person: Person, date: int | None, rule: Rule) -> State:
    fixed = rule == "fixed" or date is None
    bound = 180 if date is None or fixed else date
    uncertain = person.ascertained_to is None or person.ascertained_to < bound
    for entry in sorted(person.rescue, key=lambda e: e.day):
        if entry.day > bound:
            break
        if entry.kind not in {"prism", "occlusion", "botulinum", "strabismus"}:
            continue
        if entry.indication in {"reading", "diagnostic", "prophylaxis", "other"}:
            continue
        if entry.day == bound and not fixed:
            if entry.before_exam is False:
                continue
            if entry.before_exam is None:
                uncertain = True
                continue
        if entry.indication == "primary" or rule == "broad":
            return True
        uncertain = True
    return None if uncertain else False


def reference_reading(value: Hertel | None) -> float | None:
    if value is None or not all((value.upright, value.primary, value.calibrated)):
        return None
    if value.landmark_changed and not value.comparability_confirmed:
        return None
    return fmean(value.readings)


def raw_eye(visit: Visit | None, side: Side) -> Hertel | None:
    if visit is None:
        return None
    return {"R": visit.right, "L": visit.left}[side]


def match_measurements(first: Hertel | None, last: Hertel | None) -> float | None:
    if not first or not last:
        return None
    for label in ("base", "examiner", "instrument"):
        if getattr(first, label) != getattr(last, label):
            return None
    initial = reference_reading(first)
    final = reference_reading(last)
    if initial is None or final is None:
        return None
    return initial - final


def independently_read(person: Person, rule: Rule) -> IndependentRead:
    intended = [o.side for o in person.orbits if o.plan]
    candidates = sorted(person.visits, key=lambda v: (v.day, v.hour or 0))
    first = None
    selected = None
    distance = 22
    for visit in candidates:
        if (
            visit.before_lock
            and -30 <= visit.day <= 0
            and read_exam(visit.primary) is not None
        ):
            if all(reference_reading(raw_eye(visit, s)) is not None for s in intended):
                first = visit
        if 159 <= visit.day <= 201 and abs(180 - visit.day) < distance:
            distance = abs(180 - visit.day)
            selected = visit
    day = selected.day if selected else None
    symptom = read_exam(selected.primary if selected else None)
    treatment = read_treatment(person, day, rule)
    pair = (symptom, treatment)
    event: State = False if pair == (False, False) else None
    if True in pair:
        event = True
    changes = {
        side: match_measurements(raw_eye(first, side), raw_eye(selected, side))
        for side in intended
    }
    valid = [v for v in changes.values() if v is not None]
    average = fmean(valid) if valid and len(valid) == len(intended) else None
    return IndependentRead(
        first.day if first else None, day, symptom, treatment, event, changes, average
    )


def same_amount(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return isclose(a, b, abs_tol=1e-10, rel_tol=1e-12)


def discordances(person: Person, rule: Rule) -> list[str]:
    review = independently_read(person, rule)
    standard = assess(person, rule=rule)
    first = baseline(person)
    pairs = {
        "baseline": (review.baseline_day, first.day if first else None),
        "visit": (review.day, standard.day),
        "diplopia": (review.diplopia, standard.components.diplopia),
        "rescue": (review.rescue, standard.components.rescue),
        "composite": (review.event, standard.components.composite),
    }
    issues = [key for key, (a, b) in pairs.items() if a != b]
    for change in standard.changes:
        if not same_amount(review.eyes[change.side], change.reduction):
            issues.append(f"reduction_{change.side}")
    if not same_amount(review.average, standard.position_change()):
        issues.append("participant_reduction")
    return issues


def reconcile(rows: list[Person]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Empty review set")
    verify_cohort(rows, rows[0].study)
    failures: Counter[str] = Counter()
    affected = 0
    rules: tuple[Rule, ...] = ("primary", "fixed", "broad")
    for person in rows:
        problems = [
            f"{rule}.{label}" for rule in rules for label in discordances(person, rule)
        ]
        affected += bool(problems)
        failures.update(problems)
    return {
        "records": len(rows),
        "affected": affected,
        "discrepancies": dict(failures),
        "status": "FAIL" if affected else "PASS",
    }


@dataclass(frozen=True)
class Judgment:
    first: State
    second: State
    third: State
    first_masked: bool
    second_masked: bool
    reviewed_independently: bool

    def resolved(self) -> State:
        if not (
            self.first_masked and self.second_masked and self.reviewed_independently
        ):
            return None
        return adjudicate(self.first, self.second, self.third)


@dataclass(frozen=True)
class ReviewPair:
    symptom: Judgment
    treatment: Judgment
    intended_eyes_confirmed: bool
    source_records_complete: bool


def adjudication_audit(rows: list[ReviewPair]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "incomplete_sources": sum(not r.source_records_complete for r in rows),
        "unconfirmed_eyes": sum(not r.intended_eyes_confirmed for r in rows),
    }
    for field in ("symptom", "treatment"):
        judgments = [getattr(r, field) for r in rows]
        result[field] = {
            "discordant": sum(j.first != j.second for j in judgments),
            "third_review": sum(
                j.first != j.second and j.third is not None for j in judgments
            ),
            "unresolved": sum(j.resolved() is None for j in judgments),
            "masking_or_independence": sum(
                not all((j.first_masked, j.second_masked, j.reviewed_independently))
                for j in judgments
            ),
        }
    return result
