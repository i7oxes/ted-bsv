from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean
from typing import Any, Literal

import numpy as np

from .archive import Engineering
from .estimation import mean_interval, paired_samples, percentile, proportion
from .predictors import Vector
from .scores import Scored


@dataclass(frozen=True)
class Replica:
    source: str
    replica: str
    surgeon: str
    platform: str
    plan: str
    condition: Literal["feedback", "static"]
    order: int
    masked: bool
    separate_scan: bool
    signed_distance_mm: tuple[float, ...]
    area_weights: tuple[float, ...]
    region: str
    randomised_order: bool

    def __post_init__(self) -> None:
        if self.order not in (1, 2) or not self.randomised_order:
            raise ValueError("Missing randomised test order")
        if not self.masked or not self.separate_scan:
            raise ValueError("Independent masked scan required")
        if not self.signed_distance_mm or len(self.signed_distance_mm) != len(
            self.area_weights
        ):
            raise ValueError("Mismatch between samples and surface areas")
        if min(self.area_weights) <= 0:
            raise ValueError("Surface weights must be positive")

    def distance(self) -> float:
        return float(
            np.average(np.abs(self.signed_distance_mm), weights=self.area_weights)
        )


def phantom(records: list[Replica], cfg: Engineering) -> dict[str, Any]:
    by_source: dict[str, list[Replica]] = defaultdict(list)
    for item in records:
        by_source[item.source].append(item)
    if len(by_source) != 30:
        raise ValueError("Expected 30 independent anatomical sources")
    differences = []
    order = []
    static = []
    feedback = []
    for pair in by_source.values():
        if len(pair) != 2 or {r.condition for r in pair} != {"feedback", "static"}:
            raise ValueError("One static and one feedback replica required")
        if {r.order for r in pair} != {1, 2} or len({r.replica for r in pair}) != 2:
            raise ValueError("Check replica identity or order")
        for field in ("surgeon", "platform", "plan", "region"):
            if len({getattr(r, field) for r in pair}) != 1:
                raise ValueError(f"Unmatched {field} in paired comparison")
        first, second = sorted(pair, key=lambda x: x.order)
        values = {item.condition: item.distance() for item in (first, second)}
        static.append(values["static"])
        feedback.append(values["feedback"])
        differences.append(values["feedback"] - values["static"])
        order.append(first.condition)
    index = paired_samples(len(by_source), cfg.bootstrap, cfg.seed)
    delta = mean_interval(np.array(differences), index)
    return {
        "sources": len(by_source),
        "first": dict(Counter(order)),
        "static_mm": mean(static),
        "feedback_mm": mean(feedback),
        "paired_mm": delta,
        "geometric_benefit": delta["upper"] < 0,
    }


@dataclass(frozen=True)
class Challenge:
    condition: Literal["occlusion", "drift", "misalignment"]
    hours: float
    deviations: int
    missed: int
    false_alarms: int
    rejected: int
    response_seconds: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.hours <= 0 or not 0 <= self.missed <= self.deviations:
            raise ValueError("Invalid exposure or deviation counts")
        if min(self.false_alarms, self.rejected) < 0 or any(
            t < 0 for t in self.response_seconds
        ):
            raise ValueError("Invalid timed event count")
        if len(self.response_seconds) > self.deviations - self.missed:
            raise ValueError("More response times than detected deviations")


def timing(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": mean(values),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "maximum": max(values),
    }


def challenge_report(rows: list[Challenge]) -> dict[str, Any]:
    result = {}
    for condition in ("occlusion", "drift", "misalignment"):
        subset = [r for r in rows if r.condition == condition]
        hours = sum(r.hours for r in subset)
        events = sum(r.deviations for r in subset)
        missed = sum(r.missed for r in subset)
        alarms = sum(r.false_alarms for r in subset)
        result[condition] = {
            "hours": hours,
            "missed": proportion(missed, events),
            "false_alarms_per_hour": alarms / hours if hours else None,
            "rejected": sum(r.rejected for r in subset),
            "seconds": timing([t for r in subset for t in r.response_seconds]),
        }
    return result


@dataclass(frozen=True)
class Silent:
    encounter: str
    inputs_at: float | None
    complete_at: float | None
    decision_at: float
    isolated: bool
    conventional: bool
    risk: float | None
    expected_mm: float | None
    event: bool | None
    observed_mm: float | None

    def __post_init__(self) -> None:
        if not self.isolated or not self.conventional:
            raise ValueError(
                "Silent assessment requires isolated output and conventional care"
            )
        if self.complete_at is not None and (
            self.inputs_at is None or self.complete_at < self.inputs_at
        ):
            raise ValueError("Inconsistent silent assessment timestamps")
        if self.risk is not None and not 0 <= self.risk <= 1:
            raise ValueError("Invalid probability")
        if self.complete_at is None and (
            self.risk is not None or self.expected_mm is not None
        ):
            raise ValueError("Output without timestamp")

    def complete(self) -> bool:
        return self.risk is not None and self.expected_mm is not None

    def ready(self) -> bool:
        return (
            self.complete()
            and self.complete_at is not None
            and self.complete_at < self.decision_at
        )


def silent_report(rows: list[Silent], cfg: Engineering) -> dict[str, Any]:
    if len({r.encounter for r in rows}) != len(rows):
        raise ValueError("Duplicate eligible encounter")
    delays = [
        r.complete_at - r.inputs_at
        for r in rows
        if r.inputs_at is not None and r.complete_at is not None
    ]
    n = len(rows)
    report: dict[str, Any] = {
        "inputs": proportion(sum(r.inputs_at is not None for r in rows), n),
        "complete": proportion(sum(r.complete() for r in rows), n),
        "ready": proportion(sum(r.ready() for r in rows), n),
        "processing_delay": timing(delays),
    }
    for task in ("event", "reduction"):
        pairs = []
        for r in rows:
            if not r.complete():
                continue
            outcome, estimate = (
                (r.event, r.risk) if task == "event" else (r.observed_mm, r.expected_mm)
            )
            if outcome is not None and estimate is not None:
                pairs.append((float(outcome), estimate))
        if pairs:
            y, p = np.asarray(pairs).T
            if task == "event":
                report[task] = Scored("event", y, p, None).summary(cfg.bins)
            else:
                from .scores import calibration

                report[task] = {
                    "calibration": calibration(y, p, "reduction", cfg.bins),
                    "mae": float(np.abs(y - p).mean()),
                    "n": len(pairs),
                }
        else:
            report[task] = {"n": 0}
    return report


@dataclass(frozen=True)
class Rating:
    risk: float | None
    reduction: float | None
    seconds: float | None = None
    confidence: float | None = None

    def __post_init__(self) -> None:
        if self.risk is not None and not 0 <= self.risk <= 1:
            raise ValueError("Probability out of range")
        if self.seconds is not None and self.seconds < 0:
            raise ValueError("Invalid review time")


@dataclass(frozen=True)
class ReaderPair:
    reader: str
    case: str
    first: Literal["unaided", "aided"]
    washout: float
    held_out: bool
    inputs_preoperative: bool
    event: bool
    reduction: float
    unaided: Rating
    aided: Rating
    frozen: Rating

    def __post_init__(self) -> None:
        if self.washout <= 0 or not self.held_out or not self.inputs_preoperative:
            raise ValueError(
                "Reader study requires held-out cases, preoperative data and washout"
            )


def crossed_interval(
    records: list[ReaderPair], delta: Vector, cfg: Engineering
) -> dict[str, Any]:
    readers, ri = np.unique([r.reader for r in records], return_inverse=True)
    cases, ci = np.unique([r.case for r in records], return_inverse=True)
    if min(len(readers), len(cases)) < 2:
        return {"estimate": float(delta.mean()), "status": "BLOCKED"}
    rng = np.random.default_rng(cfg.seed)
    samples = []
    for _ in range(cfg.bootstrap):
        by_reader = np.bincount(
            rng.integers(len(readers), size=len(readers)), minlength=len(readers)
        )
        by_case = np.bincount(
            rng.integers(len(cases), size=len(cases)), minlength=len(cases)
        )
        weights = by_reader[ri] * by_case[ci]
        if weights.sum():
            samples.append(float(np.average(delta, weights=weights)))
    result: dict[str, Any] = {
        "estimate": float(delta.mean()),
        "valid_resamples": len(samples),
    }
    if len(samples) > 1:
        result.update(percentile(np.array(samples)))
    return result


def rating_errors(pair: ReaderPair, field: str) -> list[float] | None:
    values = [
        getattr(rating, field) for rating in (pair.unaided, pair.aided, pair.frozen)
    ]
    if None in values:
        return None
    if field == "risk":
        return [(x - float(pair.event)) ** 2 for x in values]
    return [abs(x - pair.reduction) for x in values]


def reader_report(rows: list[ReaderPair], cfg: Engineering) -> dict[str, Any]:
    cases: dict[str, tuple[bool, float, Rating]] = {}
    seen = set()
    for item in rows:
        key = (item.reader, item.case)
        if key in seen:
            raise ValueError("Repeated reader-case pair")
        seen.add(key)
        details = (item.event, item.reduction, item.frozen)
        if cases.setdefault(item.case, details) != details:
            raise ValueError("Case outcomes or frozen estimates vary between readers")
    if len({r.first for r in rows}) < 2:
        raise ValueError("Both presentation orders are required")
    report: dict[str, Any] = {
        "orders": dict(Counter(r.first for r in rows)),
        "washout": timing([r.washout for r in rows]),
    }
    names = ("unaided", "aided", "frozen")
    for name in names:
        scores = [getattr(r, name) for r in rows]
        report[name] = {
            "missing_risk": sum(r.risk is None for r in scores),
            "missing_reduction": sum(r.reduction is None for r in scores),
            "seconds": timing([r.seconds for r in scores if r.seconds is not None]),
            "confidence": timing(
                [r.confidence for r in scores if r.confidence is not None]
            ),
        }
    for field in ("risk", "reduction"):
        complete = []
        errors = []
        for item in rows:
            individual = rating_errors(item, field)
            if individual is not None:
                complete.append(item)
                errors.append(individual)
        if not errors:
            report[field] = {"status": "BLOCKED", "complete": 0}
            continue
        matrix = np.array(errors)
        contrast = {}
        for i, j in ((1, 0), (2, 0), (1, 2)):
            delta = matrix[:, i] - matrix[:, j]
            label = f"{names[i]}_minus_{names[j]}"
            contrast[label] = {
                **crossed_interval(complete, delta, cfg),
                "improved": int((delta < 0).sum()),
                "worse": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()),
            }
        report[field] = {
            "complete": len(complete),
            "mean_error": dict(zip(names, matrix.mean(axis=0).tolist(), strict=True)),
            "contrasts": contrast,
        }
    return report
