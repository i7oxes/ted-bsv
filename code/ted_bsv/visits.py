from dataclasses import dataclass
from itertools import combinations

from .records import Gaze, Person, Screening, Visit

WINDOWS = {
    "D7": (7, 2),
    "M1": (30, 7),
    "M3": (90, 14),
    "M6": (180, 21),
    "M12": (365, 30),
}
HEADERS = ("BL", "D0", "Early", "M1", "M3", "M6", "M12")
SCHEDULE = {
    "consent_and_goal": "YCNNNNN",
    "imaging_and_plan": "YCAAAAA",
    "allocation_and_logs": "NYNNNNN",
    "diplopia": "YCYYYYY",
    "motility_photographs_field": "YCAAYYY",
    "position": "YCAYYYY",
    "questionnaires": "YCNAYYY",
    "safety": "YYYYYYY",
    "rescue_and_harm": "YYYYYYY",
}


def schedule(visit: str) -> dict[str, str]:
    key = "Early" if visit in ("D7", "H24") else visit
    pos = HEADERS.index(key)
    return {domain: states[pos] for domain, states in SCHEDULE.items()}


def concordance(first: Gaze, second: Gaze) -> set[int]:
    if first.day > second.day or second.day < -30:
        return set()
    if first.array != second.array or first.angles != second.angles:
        return set()
    if (
        first.primary.binocular() is not False
        or second.primary.binocular() is not False
    ):
        return set()
    return first.positive_directions() & second.positive_directions()


def phenotype(exams: tuple[Gaze, ...]) -> set[int]:
    ordered = sorted(exams, key=lambda g: g.day)
    if len(ordered) < 2:
        return set()
    initial = concordance(ordered[0], ordered[1])
    if len(ordered) == 2:
        return initial
    if initial:
        return (
            initial & ordered[-1].positive_directions()
            if concordance(ordered[0], ordered[-1])
            else set()
        )
    agreed = set()
    for first, second in combinations(ordered, 2):
        if second.specialist:
            agreed.update(concordance(first, second))
    return agreed


def exclusions(screen: Screening) -> list[str]:
    reasons = {
        "age": screen.age < 18,
        "diagnosis": not screen.confirmed_ted,
        "activity": screen.activity >= 3,
        "unstable": screen.stable_months < 6,
        "thyroid_status": screen.euthyroid_months < 6,
        "indication": not screen.independent_indication,
        "operation": not screen.balanced_same_session,
        "consent": not screen.written_consent,
        "assessment": not screen.able_to_participate,
        "access": not screen.both_procedures_available,
        "history": screen.intermittent_primary,
        "urgent": screen.urgent_neuropathy or screen.urgent_corneal,
        "course": screen.progression or screen.treatment_change,
        "prior_surgery": screen.previous_decompression
        or screen.previous_strabismus_surgery,
        "cause": screen.other_cause,
        "additional_surgery": screen.planned_fat_removal
        or screen.extra_wall_or_muscle
        or screen.staged_or_strabismus,
        "device": screen.contraindication,
        "two_examinations": not phenotype(screen.examinations),
    }
    return [label for label, failed in reasons.items() if failed]


def baseline(person: Person) -> Visit | None:
    available = []
    for v in person.visits:
        if not v.before_lock or v.day < -30 or v.primary is None:
            continue
        if v.primary.binocular() is None:
            continue
        if all(
            (eye := v.eye(side)) is not None and eye.usable()
            for side in person.intended()
        ):
            available.append(v)
    return max(available, key=lambda v: (v.day, v.hour or 0), default=None)


def select(person: Person, window: str) -> Visit | None:
    if window == "BL":
        return baseline(person)
    eligible = [v for v in person.visits if not v.before_lock]
    if window == "H24":
        early = [v for v in eligible if v.hour is not None and 0 <= v.hour <= 24]
        return max(early, key=lambda v: v.hour or 0, default=None)
    day, width = WINDOWS[window]
    candidates = [v for v in eligible if abs(v.day - day) <= width]
    return min(
        candidates, key=lambda v: (abs(v.day - day), v.day, v.hour or 0), default=None
    )


@dataclass(frozen=True)
class ScreenLog:
    centre: str
    eligible: bool
    approached: bool
    declined: bool
    randomised: bool
    technology_exclusion: bool
    reason: str | None
    bilateral: bool
    imaging_complete: bool
    surgeon_experience: float

    def __post_init__(self) -> None:
        if self.randomised and (
            self.declined or not self.approached or not self.eligible
        ):
            raise ValueError("Inconsistent screening flow")
        if self.declined and not self.approached:
            raise ValueError("Decline without approach")
        if not self.randomised and self.reason is None:
            raise ValueError("Record loss or exclusion reason")


def screening_flow(records: list[ScreenLog]) -> dict[str, object]:
    from collections import Counter
    from statistics import mean

    result: dict[str, object] = {}
    for centre in sorted({item.centre for item in records}):
        group = [x for x in records if x.centre == centre]
        counts = {
            key: sum(getattr(x, key) for x in group)
            for key in (
                "eligible",
                "approached",
                "declined",
                "randomised",
                "technology_exclusion",
            )
        }
        result[centre] = {
            **counts,
            "assessed": len(group),
            "reasons": dict(Counter(x.reason for x in group if x.reason)),
            "bilateral": mean(x.bilateral for x in group),
            "imaging_complete": mean(x.imaging_complete for x in group),
            "experience": mean(x.surgeon_experience for x in group),
        }
    return result
