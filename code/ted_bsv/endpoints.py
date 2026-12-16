from collections import Counter
from dataclasses import dataclass
from statistics import mean
from typing import Literal

from .records import Person, Rescue, Side, State, Visit
from .visits import baseline, select

Window = Literal["M6", "M12"]
Rule = Literal["primary", "fixed", "broad"]


@dataclass(frozen=True)
class Components:
    diplopia: State
    rescue: State

    @property
    def composite(self) -> State:
        if self.diplopia or self.rescue:
            return True
        if self.diplopia is None or self.rescue is None:
            return None
        return False

    @property
    def overlap(self) -> State:
        if self.diplopia is False or self.rescue is False:
            return False
        if self.diplopia is None or self.rescue is None:
            return None
        return True


@dataclass(frozen=True)
class EyeChange:
    side: Side
    baseline: float | None
    reduction: float | None
    target: float
    lower: float
    upper: float

    @property
    def error(self) -> float | None:
        return None if self.reduction is None else self.reduction - self.target

    def classification(self) -> str:
        if self.reduction is None:
            return "unknown"
        if self.reduction < self.lower:
            return "under"
        if self.reduction > self.upper:
            return "over"
        return "within"


@dataclass(frozen=True)
class Outcome:
    day: int | None
    cutoff: int
    components: Components
    changes: tuple[EyeChange, ...]
    undefined_event: bool
    undefined_reduction: bool

    def position_change(self) -> float | None:
        reductions = [c.reduction for c in self.changes if c.reduction is not None]
        if not reductions or len(reductions) != len(self.changes):
            return None
        return mean(reductions)

    def asymmetry(self) -> float | None:
        if len(self.changes) != 2:
            return None
        right, left = self.changes
        if right.reduction is None or left.reduction is None:
            return None
        if right.baseline is None or left.baseline is None:
            return None
        return abs(
            (right.baseline - right.reduction) - (left.baseline - left.reduction)
        )

    def attained(self, repeat_day: int | None) -> State:
        if not self.changes:
            return None
        if repeat_day is not None and repeat_day <= self.cutoff:
            return False
        labels = {v.classification() for v in self.changes}
        if labels & {"under", "over"}:
            return False
        return None if "unknown" in labels else True


def qualifying(item: Rescue, cutoff: int, visit_cutoff: bool, broad: bool) -> State:
    if item.day > cutoff or item.kind == "other":
        return False
    if item.indication not in ("primary", "uncertain"):
        return False
    if visit_cutoff and item.day == cutoff and item.before_exam is not True:
        return item.before_exam
    if item.indication == "uncertain" and not broad:
        return None
    return True


def treatment(person: Person, cutoff: int, visit_cutoff: bool, broad: bool) -> State:
    results = [qualifying(item, cutoff, visit_cutoff, broad) for item in person.rescue]
    if any(results):
        return True
    if (
        None in results
        or person.ascertained_to is None
        or person.ascertained_to < cutoff
    ):
        return None
    return False


def change(
    person: Person, side: Side, first: Visit | None, last: Visit | None
) -> EyeChange:
    start = first.eye(side) if first else None
    end = last.eye(side) if last else None
    plan = person.plan(side)
    reduction = None
    base = start.mean() if start and start.usable() else None
    if start and end and start.comparable(end):
        reduction = start.mean() - end.mean()
    return EyeChange(side, base, reduction, plan.target, plan.lower, plan.upper)


def assess(person: Person, window: Window = "M6", rule: Rule = "primary") -> Outcome:
    first = baseline(person)
    last = select(person, window)
    day = last.day if last else None
    use_visit = last is not None and rule != "fixed"
    cutoff = last.day if use_visit and last else (180 if window == "M6" else 365)
    diplopia = last.primary.binocular() if last and last.primary else None
    rescue = treatment(person, cutoff, use_visit, rule == "broad")
    components = Components(diplopia, rescue)
    changes = tuple(change(person, side, first, last) for side in person.intended())
    undefined_event = person.undefined_event and components.composite is None
    undefined_position = person.undefined_reduction and any(
        c.reduction is None for c in changes
    )
    return Outcome(
        day, cutoff, components, changes, undefined_event, undefined_position
    )


def state_counts(values: list[State]) -> dict[str, int]:
    return {
        "yes": values.count(True),
        "no": values.count(False),
        "unknown": values.count(None),
    }


def component_report(
    rows: list[Person], window: Window, rule: Rule = "primary"
) -> dict[str, object]:
    outcomes = [assess(p, window, rule) for p in rows]
    details = []
    for p, result in zip(rows, outcomes, strict=True):
        for item in p.rescue:
            if item.day <= result.cutoff:
                details.append(
                    {
                        "day": item.day,
                        "type": item.kind,
                        "duration": item.duration,
                        "indication": item.indication,
                        "exam_known": item.preceding_exam is not None,
                    }
                )
    counts = {
        attr: state_counts([getattr(o.components, attr) for o in outcomes])
        for attr in ("diplopia", "rescue", "overlap", "composite")
    }
    positions = [x for o in outcomes if (x := o.position_change()) is not None]
    asymmetry = [a for o in outcomes if (a := o.asymmetry()) is not None]
    eyes = [c for o in outcomes for c in o.changes]
    errors = [c.error for c in eyes if c.error is not None]
    attainment = [o.attained(p.repeat_day) for p, o in zip(rows, outcomes, strict=True)]
    return {
        **counts,
        "assigned": len(rows),
        "assessable_reduction": len(positions),
        "mean_reduction": mean(positions) if positions else None,
        "eye_counts": dict(Counter(c.classification() for c in eyes)),
        "mean_eye_error": mean(errors) if errors else None,
        "mean_asymmetry": mean(asymmetry) if asymmetry else None,
        "target_without_repeat": state_counts(attainment),
        "interventions": details,
        "missed": sum(o.day is None for o in outcomes),
        "undefined_event": sum(o.undefined_event for o in outcomes),
        "undefined_reduction": sum(o.undefined_reduction for o in outcomes),
    }


def persistence(person: Person) -> State:
    statuses = [
        assess(person, "M6").components.diplopia,
        assess(person, "M12").components.diplopia,
    ]
    if False in statuses:
        return False
    return None if None in statuses else True


def adjudicate(first: State, second: State, third: State = None) -> State:
    return first if first == second else third
