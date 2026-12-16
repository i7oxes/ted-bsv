from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .archive import Settings
from .comparisons import timing
from .endpoints import assess
from .estimation import paired_samples, percentile, proportion
from .predictors import Vector
from .records import Person, Side, State, verify_cohort


@dataclass(frozen=True)
class Session:
    version: str
    synchronised: bool
    activated: bool
    attempted: bool
    report_available: bool
    viewed: bool
    suggestions: int
    accepted: int
    changes: int
    takeover: bool
    contaminated: bool
    preparation_minutes: float
    procedure_minutes: float
    interruptions: int
    conversion: bool

    def __post_init__(self) -> None:
        if (
            not 0 <= self.accepted <= self.suggestions
            or not 0 <= self.changes <= self.accepted
        ):
            raise ValueError("Inconsistent displayed suggestions and actions")
        if self.viewed and not self.report_available:
            raise ValueError("Viewed report was unavailable")
        if (self.activated or self.takeover) and not self.attempted:
            raise ValueError("Attempted assistance missing")
        if (
            min(self.preparation_minutes, self.procedure_minutes, self.interruptions)
            < 0
        ):
            raise ValueError("Negative time or interruptions")


@dataclass(frozen=True)
class PilotCase:
    person: Person
    first: State
    second: State
    session: Session | None
    unresolved_signal: bool


def agreement_values(first: Vector, second: Vector) -> dict[str, float | None]:
    identical = float(np.mean(first == second))
    positive = float(np.sum((first == 1) & (second == 1)))
    denominator = float(first.sum() + second.sum())
    p = float(first.mean())
    q = float(second.mean())
    chance = p * q + (1 - p) * (1 - q)
    return {
        "agreement": identical,
        "positive": 2 * positive / denominator if denominator else None,
        "kappa": (identical - chance) / (1 - chance) if chance < 1 else None,
    }


def pilot_agreement(rows: list[PilotCase], settings: Settings) -> dict[str, Any]:
    paired = [
        (a.first, a.second)
        for a in rows
        if a.first is not None and a.second is not None
    ]
    output: dict[str, Any] = {
        "assessed": len(paired),
        "unresolved": len(rows) - len(paired),
    }
    if not paired:
        return output
    a, b = np.asarray(paired, dtype=float).T
    estimates = agreement_values(a, b)
    indices = paired_samples(
        len(paired), settings.engineering.bootstrap, settings.engineering.seed
    )
    samples = [agreement_values(a[ix], b[ix]) for ix in indices]
    for key, value in estimates.items():
        valid = [s[key] for s in samples if s[key] is not None]
        interval = percentile(np.array(valid)) if len(valid) > 1 else {}
        output[key] = {"estimate": value, "valid_resamples": len(valid), **interval}
    return output


def delivery(rows: list[PilotCase]) -> dict[str, Any]:
    total = len(rows)
    logs = [r.session for r in rows if r.session is not None]
    available = sum(s.report_available for s in logs)
    attempted = sum(s.attempted for s in logs)
    suggestions = sum(s.suggestions for s in logs)
    return {
        "allocated": total,
        "missing_logs": total - len(logs),
        "versions": dict(Counter(s.version for s in logs)),
        "activation": proportion(sum(s.activated for s in logs), total),
        "viewing": proportion(sum(s.viewed for s in logs), available),
        "acceptance": proportion(sum(s.accepted for s in logs), suggestions),
        "takeover": proportion(sum(s.takeover for s in logs), attempted),
        "auditability": proportion(sum(s.synchronised for s in logs), total),
        "changes": sum(s.changes for s in logs),
        "contamination": sum(s.contaminated for s in logs),
        "preparation_minutes": timing([s.preparation_minutes for s in logs]),
        "procedure_minutes": timing([s.procedure_minutes for s in logs]),
        "interruptions": sum(s.interruptions for s in logs),
        "conversion": proportion(sum(s.conversion for s in logs), len(logs)),
    }


def endpoint_availability(rows: list[PilotCase]) -> dict[str, int]:
    outcomes = [assess(r.person) for r in rows]
    valid = [
        (x.components.composite is not None, x.position_change() is not None)
        for x in outcomes
    ]
    return {
        "event": sum(a for a, b in valid),
        "position": sum(b for a, b in valid),
        "both": sum(a and b for a, b in valid),
    }


def pilot_by_site(rows: list[PilotCase]) -> dict[str, Any]:
    sites = {}
    for site in sorted({r.person.centre for r in rows}):
        group = [r for r in rows if r.person.centre == site]
        assisted = [r for r in group if r.person.assigned().assigned == "assisted"]
        counts = endpoint_availability(group)
        sites[site] = {
            "assigned": len(group),
            "assisted": len(assisted),
            "known_event": proportion(counts["event"], len(group)),
            "known_position": proportion(counts["position"], len(group)),
            "both_known": proportion(counts["both"], len(group)),
            "assistance": delivery(assisted),
        }
    return sites


def pilot(rows: list[PilotCase], settings: Settings) -> dict[str, Any]:
    verify_cohort([r.person for r in rows], "pilot")
    if len(rows) != 60 or len({r.person.centre for r in rows}) != 4:
        raise ValueError("Pilot requires 60 participants in four centres")
    arms = {
        arm: [r for r in rows if r.person.assigned().assigned == arm]
        for arm in ("control", "assisted")
    }
    if len(arms["assisted"]) != 30:
        raise ValueError("Unbalanced pilot allocation")
    complete = endpoint_availability(rows)["both"]
    agreement = pilot_agreement(rows, settings)
    raw_agreement = sum(r.first is not None and r.first == r.second for r in rows)
    assisted = delivery(arms["assisted"])
    threshold = settings.review.activation_minimum
    rate = assisted["activation"]["estimate"]
    criteria = {
        "completeness": complete >= 54,
        "agreement": raw_agreement / len(rows) >= 0.90,
        "activation": rate >= threshold if threshold is not None else None,
        "auditability": assisted["auditability"]["estimate"] >= 0.95,
        "no_unresolved_signal": not any(r.unresolved_signal for r in rows),
        "capacity_review": None,
        "independent_clearance": None,
    }
    unmet = sorted(key for key, observed in criteria.items() if observed is False)
    pending = sorted(key for key, observed in criteria.items() if observed is None)
    return {
        "assisted": assisted,
        "control": delivery(arms["control"]),
        "both_known": proportion(complete, len(rows)),
        "all_assigned_agreement": proportion(raw_agreement, len(rows)),
        "readers": agreement,
        "criteria": criteria,
        "progression": "FAIL" if unmet else "BLOCKED",
        "pending": pending,
        "unmet": unmet,
        "sites": pilot_by_site(rows),
    }


@dataclass(frozen=True)
class SiteYield:
    centre: str
    observation_months: float
    randomised: int
    followup_due: int
    complete: int
    remaining_months: float

    def __post_init__(self) -> None:
        if self.observation_months <= 0 or self.remaining_months < 0:
            raise ValueError("Invalid observation horizon")
        if not 0 <= self.complete <= self.followup_due <= self.randomised:
            raise ValueError("Follow-up denominator mismatch")


def capacity_review(
    sites: list[SiteYield], target: int, required_assessable: int
) -> dict[str, Any]:
    if len({s.centre for s in sites}) != len(sites):
        raise ValueError("Repeated centre")
    if not 0 < required_assessable <= target:
        raise ValueError("Require justified recruitment and retention targets")
    projections: list[dict[str, Any]] = []
    for site in sites:
        rate = site.randomised / site.observation_months
        places = rate * site.remaining_months
        retention = proportion(site.complete, site.followup_due)
        fraction = retention["estimate"]
        projections.append(
            {
                "centre": site.centre,
                "rate": rate,
                "retention": retention,
                "places": places,
                "assessable": None if fraction is None else fraction * places,
            }
        )
    total = sum(item["places"] for item in projections)
    usable = [item["assessable"] for item in projections]
    sufficient = None if None in usable else sum(usable) >= required_assessable
    return {
        "sites": projections,
        "recruitment_sufficient": total >= target,
        "retention_sufficient": sufficient,
    }


@dataclass(frozen=True)
class Harm:
    side: Side | None
    onset_day: int
    severity: str
    attribution: str
    treatment: str
    outcome: str
    resolved_day: int | None
    category: Literal[
        "acuity", "pupils", "colour", "cornea", "motility", "bleeding", "other"
    ]

    def __post_init__(self) -> None:
        if self.resolved_day is not None and self.resolved_day < self.onset_day:
            raise ValueError("Resolution precedes onset")


@dataclass(frozen=True)
class Surveillance:
    person: Person
    consent_day: int
    followup_day: int
    events: tuple[Harm, ...]
    postoperative_imaging: Literal["indicated", "authorised", "none"]
    imaging_reason: str | None

    def __post_init__(self) -> None:
        if self.consent_day > 0 or self.followup_day < self.consent_day:
            raise ValueError("Invalid safety period")
        if self.postoperative_imaging != "none" and self.imaging_reason is None:
            raise ValueError("Missing selection reason for postoperative imaging")
        for h in self.events:
            if h.onset_day < self.consent_day or h.onset_day > self.followup_day:
                raise ValueError("Event outside surveillance")
            if h.resolved_day is not None and h.resolved_day > self.followup_day:
                raise ValueError("Resolution outside observation")


def harm_counts(rows: list[Surveillance]) -> dict[str, Any]:
    events = [event for row in rows for event in row.events]
    result: dict[str, Any] = {
        "people": len(rows),
        "affected": sum(bool(r.events) for r in rows),
        "events": len(events),
        "unresolved": sum(h.resolved_day is None for h in events),
        "short_followup": sum(r.followup_day < 365 for r in rows),
    }
    for field in (
        "severity",
        "attribution",
        "treatment",
        "outcome",
        "category",
        "onset_day",
    ):
        result[field] = dict(Counter(str(getattr(h, field)) for h in events))
    result["imaging_selection"] = dict(
        Counter(r.imaging_reason for r in rows if r.imaging_reason)
    )
    return result


def safety_summary(rows: list[Surveillance]) -> dict[str, Any]:
    verify_cohort([r.person for r in rows], "trial")
    surgical = [r for r in rows if r.person.assigned().initial is not None]
    return {
        "assignment": {
            arm: harm_counts([r for r in rows if r.person.assigned().assigned == arm])
            for arm in ("assisted", "control")
        },
        "exposure": {
            label: harm_counts(
                [r for r in surgical if r.person.assigned().exposed == state]
            )
            for label, state in (("device", True), ("unexposed", False))
        },
    }


@dataclass(frozen=True)
class Incident:
    trigger: Literal[
        "tracking",
        "unexpected_motion",
        "severe_device_signal",
        "cluster",
        "masking",
        "integrity",
    ]
    retained: bool
    notified: bool
    independent_review: bool
    assigned_followup: bool
    closed: bool


def incident_audit(rows: list[Incident]) -> dict[str, Any]:
    missing: Counter[str] = Counter()
    reviewers: Counter[str] = Counter()
    for r in rows:
        if r.trigger in ("tracking", "unexpected_motion"):
            reviewers["operating_team_and_safety_officer"] += 1
            if not r.retained:
                missing["state_and_history"] += 1
        elif r.trigger in ("severe_device_signal", "cluster"):
            reviewers["independent_board"] += 1
            if not r.independent_review:
                missing["board_review"] += 1
            if r.trigger == "severe_device_signal" and not (r.retained and r.notified):
                missing["reporting_and_preservation"] += 1
        else:
            reviewers["coordinating_centre_and_analyst"] += 1
            if not r.assigned_followup:
                missing["assigned_followup"] += 1
    return {
        "triggers": dict(Counter(r.trigger for r in rows)),
        "reviewers": dict(reviewers),
        "incomplete": dict(missing),
        "unresolved": sum(not r.closed for r in rows),
    }
