from dataclasses import dataclass
from typing import Any

from .records import State


@dataclass(frozen=True)
class Acceptability:
    max_abs_risk_intercept: float
    max_risk_slope_error: float
    max_brier: float
    max_abs_position_intercept: float
    max_position_slope_error: float
    max_mae_mm: float
    min_interval_coverage: float
    min_coverage: float
    max_distance_mm: float
    max_delay: float
    max_probability_deterioration: float
    max_position_deterioration: float

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value < 0:
                raise ValueError(f"Negative limit for {name}")
        probabilities = (
            self.max_brier,
            self.min_interval_coverage,
            self.min_coverage,
            self.max_probability_deterioration,
            self.max_position_deterioration,
        )
        if any(value > 1 for value in probabilities):
            raise ValueError("Probability limit outside unit interval")


@dataclass(frozen=True)
class IndependentReview:
    version: str
    limits: Acceptability
    prespecified: bool
    calibration_improved: State
    temporal_concordance: State
    geometric_review: State
    reader_review: State
    silent_review: State


def calibration_limits(
    scores: dict[str, Any], intercept: float, slope_error: float
) -> dict[str, State]:
    calibration = scores["calibration"]
    a = calibration["intercept"]
    b = calibration["slope"]
    return {
        "intercept": None if a is None else abs(a) <= intercept,
        "slope": None if b is None else abs(b - 1) <= slope_error,
    }


def model_limits(result: dict[str, Any], limits: Acceptability) -> dict[str, State]:
    checks: dict[str, State] = {}
    for test in ("independent", "temporal"):
        for task in ("event", "reduction"):
            key = f"{test}_{task}"
            study = result[task][test]
            if "metrics" not in study:
                checks[key] = None
                continue
            values = study["metrics"]["movement"]["overall"]
            counts = study["coverage"]["movement"]
            checks[f"{key}_coverage"] = counts["fraction"] >= limits.min_coverage
            if task == "event":
                checks[f"{key}_brier"] = values["brier"] <= limits.max_brier
                bounds = calibration_limits(
                    values, limits.max_abs_risk_intercept, limits.max_risk_slope_error
                )
            else:
                checks[f"{key}_mae"] = values["mae"] <= limits.max_mae_mm
                checks[f"{key}_interval"] = (
                    values["interval_coverage"] >= limits.min_interval_coverage
                )
                bounds = calibration_limits(
                    values,
                    limits.max_abs_position_intercept,
                    limits.max_position_slope_error,
                )
            for term, status in bounds.items():
                checks[f"{key}_{term}"] = status
    checks["external_brier_upper"] = result["incremental"].get(
        "independent_upper_negative"
    )
    checks["temporal_brier_direction"] = result["incremental"].get(
        "temporal_point_negative"
    )
    return checks


def interaction_limits(
    bench: dict[str, Any],
    silent: dict[str, Any],
    readers: dict[str, Any],
    limits: Acceptability,
) -> dict[str, State]:
    delay = silent["processing_delay"]
    checks: dict[str, State] = {
        "geometric_improvement": bench["geometric_benefit"],
        "mean_distance": bench["feedback_mm"] <= limits.max_distance_mm,
        "delay": delay["maximum"] <= limits.max_delay if delay["n"] else None,
        "ready": silent["ready"]["estimate"] >= limits.min_coverage,
    }
    for task, bound in (
        ("risk", limits.max_probability_deterioration),
        ("reduction", limits.max_position_deterioration),
    ):
        scores = readers[task]
        n = scores["complete"]
        checks[f"{task}_deterioration"] = None
        if n:
            delta = scores["contrasts"]["aided_minus_unaided"]
            checks[f"{task}_deterioration"] = delta["worse"] / n <= bound
    return checks


def stage_evidence(
    review: IndependentReview,
    development: dict[str, Any],
    bench: dict[str, Any],
    silent: dict[str, Any],
    readers: dict[str, Any],
) -> dict[str, Any]:
    if review.version != development["lock"]["bundle_sha256"]:
        raise ValueError("Version differs from the frozen study bundle")
    model = model_limits(development, review.limits)
    interaction = interaction_limits(bench, silent, readers, review.limits)
    votes = {
        "improved_calibration": review.calibration_improved,
        "temporal_concordance": review.temporal_concordance,
        "bench_review": review.geometric_review,
        "reader_review": review.reader_review,
        "silent_review": review.silent_review,
        "limits_prespecified": review.prespecified,
    }
    checks = {**model, **interaction, **votes}
    unknown = sorted(k for k, v in checks.items() if v is None)
    failed = sorted(k for k, v in checks.items() if v is False)
    if not all(
        development[t]["development"]["movement"]["fit"]["converged"]
        for t in ("event", "reduction")
    ):
        failed.append("optimisation")
    return {
        "version": review.version,
        "model": model,
        "comparisons": interaction,
        "review": votes,
        "unknown": unknown,
        "unmet": failed,
        "status": (
            "BLOCKED"
            if unknown or not review.prespecified
            else ("FAIL" if failed else "PASS")
        ),
    }
