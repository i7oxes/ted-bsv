from dataclasses import dataclass
from typing import Literal

Side = Literal["R", "L"]
State = bool | None
Arm = Literal["control", "assisted"]
Study = Literal["historical", "pilot", "trial"]


@dataclass(frozen=True)
class Hertel:
    examiner: str
    instrument: str
    base: float
    readings: tuple[float, float, float]
    calibrated: bool = True
    upright: bool = True
    primary: bool = True
    landmark_changed: bool = False
    comparability_confirmed: bool = False

    def __post_init__(self) -> None:
        if min(self.readings) <= 0 or self.base <= 0:
            raise ValueError("Positive measurements required")

    def usable(self) -> bool:
        valid_landmark = not self.landmark_changed or self.comparability_confirmed
        return self.calibrated and self.upright and self.primary and valid_landmark

    def mean(self) -> float:
        return sum(self.readings) / 3

    def comparable(self, other: "Hertel") -> bool:
        return (
            self.usable()
            and other.usable()
            and self.examiner == other.examiner
            and self.instrument == other.instrument
            and self.base == other.base
        )


@dataclass(frozen=True)
class Response:
    double: State
    right_covered_single: State
    left_covered_single: State
    safe: bool = True
    distance: float = 6.0
    straight: bool = True
    habitual: bool = True
    unaided: bool = True

    def binocular(self) -> State:
        if not (
            self.safe
            and self.distance == 6
            and self.straight
            and self.habitual
            and self.unaided
        ):
            return None
        if self.double is False:
            return False
        if (
            self.double is True
            and self.right_covered_single
            and self.left_covered_single
        ):
            return True
        return None


@dataclass(frozen=True)
class Gaze:
    day: int
    primary: Response
    eccentric: tuple[Response, ...]
    angles: tuple[float, ...]
    array: str
    specialist: bool = False

    def __post_init__(self) -> None:
        if len(self.eccentric) != 8 or len(self.angles) != 8:
            raise ValueError("Eight eccentric directions required")
        if self.day > 0:
            raise ValueError("Screening must precede allocation")

    def positive_directions(self) -> set[int]:
        return {i for i, r in enumerate(self.eccentric) if r.binocular() is True}


@dataclass(frozen=True)
class Screening:
    age: int
    confirmed_ted: bool
    activity: int
    stable_months: int
    euthyroid_months: int
    independent_indication: bool
    balanced_same_session: bool
    written_consent: bool
    able_to_participate: bool
    both_procedures_available: bool
    intermittent_primary: bool
    urgent_neuropathy: bool
    urgent_corneal: bool
    progression: bool
    treatment_change: bool
    previous_decompression: bool
    previous_strabismus_surgery: bool
    other_cause: bool
    planned_fat_removal: bool
    extra_wall_or_muscle: bool
    staged_or_strabismus: bool
    contraindication: bool
    examinations: tuple[Gaze, ...]

    def __post_init__(self) -> None:
        if (
            not 0 <= self.activity <= 7
            or min(self.age, self.stable_months, self.euthyroid_months) < 0
        ):
            raise ValueError("Invalid screening score or duration")


@dataclass(frozen=True)
class Anatomy:
    orbit: float | None
    medial_rectus: float | None
    lateral_rectus: float | None
    series: str
    acquired_day: int

    def __post_init__(self) -> None:
        if self.acquired_day > 0:
            raise ValueError("Postoperative CT cannot enter baseline")


@dataclass(frozen=True)
class Motion:
    amplitudes: tuple[float | None, ...]
    angles: tuple[float | None, ...]
    acquired_day: int

    def __post_init__(self) -> None:
        if len(self.amplitudes) != 9 or len(self.angles) != 9 or self.acquired_day > 0:
            raise ValueError("Require preoperative nine-position measurements")


@dataclass(frozen=True)
class Plan:
    target: float
    lower: float
    upper: float
    medial: float
    lateral: float

    def __post_init__(self) -> None:
        if (
            not 0 <= self.lower <= self.target <= self.upper
            or min(self.medial, self.lateral) < 0
        ):
            raise ValueError("Inconsistent target or wall extent")


@dataclass(frozen=True)
class Orbit:
    side: Side
    plan: Plan | None
    restriction: float
    anatomy: Anatomy | None = None
    motion: Motion | None = None


@dataclass(frozen=True)
class Function:
    distance_item: float | None = None
    reading_item: float | None = None
    visual_function: float | None = None
    appearance: float | None = None
    field_single: float | None = None
    field_total: float | None = None
    horizontal: float | None = None
    vertical: float | None = None
    ductions: float | None = None

    def field_fraction(self) -> float | None:
        if self.field_single is None or self.field_total is None:
            return None
        if self.field_total <= 0 or not 0 <= self.field_single <= self.field_total:
            raise ValueError("Invalid common gaze field area")
        return self.field_single / self.field_total


@dataclass(frozen=True)
class Visit:
    day: int
    primary: Response | None
    right: Hertel | None
    left: Hertel | None
    before_lock: bool = False
    masking_breach: bool = False
    missing_reason: str | None = None
    function: Function | None = None
    hour: float | None = None

    def __post_init__(self) -> None:
        if self.before_lock and self.day > 0:
            raise ValueError("Post-allocation baseline")
        if self.day < 0 and not self.before_lock:
            raise ValueError("Pre-allocation lock flag required")
        if self.hour is not None and int(self.hour // 24) != self.day:
            raise ValueError("Visit day and elapsed hours disagree")

    def eye(self, side: Side) -> Hertel | None:
        return self.right if side == "R" else self.left


@dataclass(frozen=True)
class Rescue:
    day: int
    kind: Literal["prism", "occlusion", "botulinum", "strabismus", "other"]
    indication: Literal[
        "primary", "diagnostic", "prophylaxis", "reading", "uncertain", "other"
    ]
    duration: int | None = None
    preceding_exam: State = None
    before_exam: State = None

    def __post_init__(self) -> None:
        if self.day < 0 or (self.duration is not None and self.duration < 0):
            raise ValueError("Invalid rescue date or duration")


@dataclass(frozen=True)
class Allocation:
    assigned: Arm
    initial: Arm | None
    surgeon: str
    experience: float
    sequence: str
    lock_time: int
    release_time: int
    eligibility_error: bool = False
    prohibited: bool = False
    takeover: bool = False
    exposed: bool = False

    def __post_init__(self) -> None:
        if self.release_time <= self.lock_time:
            raise ValueError("Allocation precedes baseline lock")
        if self.initial is None and (self.exposed or self.takeover):
            raise ValueError("Device activity in cancelled procedure")

    def adherent(self) -> bool:
        return self.initial == self.assigned and not (
            self.eligibility_error or self.prohibited
        )


@dataclass(frozen=True)
class Person:
    study: Study
    key: str
    centre: str
    calendar: int
    scanner: str
    period: str
    deviation: float
    orbits: tuple[Orbit, Orbit]
    visits: tuple[Visit, ...]
    rescue: tuple[Rescue, ...]
    ascertained_to: int | None
    eligible: bool
    permitted: bool
    plan_supported: bool
    allocation: Allocation | None = None
    repeat_day: int | None = None
    catastrophe: Literal["death", "irreversible_loss"] | None = None
    undefined_event: bool = False
    undefined_reduction: bool = False
    missing_reason: str | None = None
    acquisition: str | None = None
    history: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if {o.side for o in self.orbits} != {"R", "L"}:
            raise ValueError("Supply both orbits")
        if not self.intended() and (self.study != "historical" or self.plan_supported):
            raise ValueError(
                "Only unsupported historical records can lack a preoperative plan"
            )
        if (self.study == "historical") != (self.allocation is None):
            raise ValueError("Allocation must match study phase")
        if (self.undefined_event or self.undefined_reduction) and not self.catastrophe:
            raise ValueError("Undefined outcomes require a catastrophic event")
        if self.repeat_day is not None and self.repeat_day < 0:
            raise ValueError("Invalid repeat procedure day")
        timestamps = {(v.day, v.hour, v.before_lock) for v in self.visits}
        if len(timestamps) != len(self.visits):
            raise ValueError("Ambiguous visit timestamp")

    def intended(self) -> tuple[Side, ...]:
        return tuple(o.side for o in self.orbits if o.plan is not None)

    def orbit(self, side: Side) -> Orbit:
        return next(o for o in self.orbits if o.side == side)

    def assigned(self) -> Allocation:
        if self.allocation is None:
            raise ValueError("Historical records have no study assignment")
        return self.allocation

    def plan(self, side: Side) -> Plan:
        value = self.orbit(side).plan
        if value is None:
            raise ValueError("Unplanned eye")
        return value


def verify_cohort(rows: list[Person], study: Study) -> None:
    if not rows or any(p.study != study for p in rows):
        raise ValueError("Study phase mismatch")
    if len({p.key for p in rows}) != len(rows):
        raise ValueError("Multiple records for one participant")
    if any(not p.permitted for p in rows):
        raise ValueError("Secondary use permission missing")
    if study != "historical" and len({p.assigned().sequence for p in rows}) != len(
        rows
    ):
        raise ValueError("Reused allocation sequence identifier")
