from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from scipy.special import logit
from scipy.stats import rankdata

from .estimation import logistic, mean_interval, paired_samples, percentile
from .predictors import Indices, Tier, Vector
from .shrinkage import Task


def auc(target: Vector, probability: Vector) -> float | None:
    positive = target == 1
    n = int(positive.sum())
    other = len(target) - n
    if not n or not other:
        return None
    ranks = rankdata(probability, method="average")
    return float((ranks[positive].sum() - n * (n + 1) / 2) / (n * other))


def curve(target: Vector, values: Vector, bins: int) -> list[dict[str, float]]:
    cut = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))
    groups = np.searchsorted(cut[1:-1], values, side="left")
    result = []
    for index in np.unique(groups):
        mask = groups == index
        result.append(
            {
                "n": int(mask.sum()),
                "observed": float(target[mask].mean()),
                "fitted": float(values[mask].mean()),
            }
        )
    return result


def calibration_terms(target: Vector, values: Vector, task: Task) -> dict[str, Any]:
    output: dict[str, Any] = {
        "intercept": None,
        "slope": None,
    }
    predictor = logit(np.clip(values, 1e-12, 1 - 1e-12)) if task == "event" else values
    design = np.column_stack([np.ones(len(target)), predictor])
    if np.linalg.matrix_rank(design) < 2:
        return output
    if task == "event":
        if len(np.unique(target)) < 2:
            return output
        fit = logistic(design, target)
        if fit is None:
            return output
        output["bias_reduced"] = fit.adjusted
        beta = fit.beta
    else:
        beta = np.linalg.lstsq(design, target, rcond=None)[0]
    output.update(intercept=float(beta[0]), slope=float(beta[1]))
    return output


def calibration(
    target: Vector, values: Vector, task: Task, bins: int
) -> dict[str, Any]:
    return {
        "curve": curve(target, values, bins),
        **calibration_terms(target, values, task),
    }


@dataclass(frozen=True)
class Scored:
    task: Task
    truth: Vector
    estimate: Vector
    radius: float | None

    def __post_init__(self) -> None:
        if (
            self.truth.ndim != 1
            or self.estimate.shape != self.truth.shape
            or not self.truth.size
        ):
            raise ValueError("Score vectors must be nonempty and paired")
        if not np.isfinite(self.truth).all() or not np.isfinite(self.estimate).all():
            raise ValueError("Nonfinite score")
        if self.task == "event":
            if not np.isin(self.truth, [0, 1]).all() or np.any(
                (self.estimate < 0) | (self.estimate > 1)
            ):
                raise ValueError("Invalid event or probability")
        elif self.radius is None or self.radius < 0:
            raise ValueError("Reduction needs a nonnegative interval radius")

    def errors(self) -> dict[str, Vector]:
        residual = self.estimate - self.truth
        if self.task == "event":
            return {"brier": residual**2}
        return {
            "mae": np.abs(residual),
            "signed_error": residual,
            "interval_coverage": (np.abs(residual) <= self.radius).astype(float),
        }

    def summary(self, bins: int) -> dict[str, Any]:
        output: dict[str, Any] = {k: float(v.mean()) for k, v in self.errors().items()}
        if self.task == "event":
            output["auc"] = auc(self.truth, self.estimate)
        output["calibration"] = calibration(self.truth, self.estimate, self.task, bins)
        output["n"] = len(self.truth)
        return output

    def subset(self, idx: Indices) -> "Scored":
        return Scored(self.task, self.truth[idx], self.estimate[idx], self.radius)


def differences(earlier: Scored, later: Scored, indices: Indices) -> dict[str, object]:
    if earlier.task != later.task or not np.array_equal(earlier.truth, later.truth):
        raise ValueError("Contrasts require common outcomes")
    old = earlier.errors()
    new = later.errors()
    out: dict[str, object] = {
        name: mean_interval(new[name] - old[name], indices) for name in old
    }
    if earlier.task == "event":
        scores = []
        for index in indices:
            y = earlier.truth[index]
            a = auc(y, earlier.estimate[index])
            b = auc(y, later.estimate[index])
            if a is not None and b is not None:
                scores.append(b - a)
        before = auc(earlier.truth, earlier.estimate)
        after = auc(later.truth, later.estimate)
        out["auc_valid_resamples"] = len(scores)
        if before is not None and after is not None and len(scores) >= 2:
            out["auc"] = {"estimate": after - before, **percentile(np.array(scores))}
        else:
            out["auc"] = None
    return out


def calibration_distribution(scored: Scored, indices: Indices) -> Vector:
    result = np.full((len(indices) + 1, 2), np.nan)
    for i in range(len(result)):
        subset = scored if i == 0 else scored.subset(indices[i - 1])
        terms = calibration_terms(subset.truth, subset.estimate, subset.task)
        result[i, :] = terms["intercept"], terms["slope"]
    return result


def paired_calibration(old: Vector, new: Vector) -> dict[str, Any]:
    difference = new - old
    report = {}
    for column, name in enumerate(("intercept", "slope")):
        point = difference[0, column]
        draws = difference[1:, column]
        finite = draws[np.isfinite(draws)]
        bounds = percentile(finite) if finite.size >= 2 else {}
        report[name] = {
            "estimate": float(point) if np.isfinite(point) else None,
            "valid_resamples": len(finite),
            **bounds,
        }
    return report


def paired_comparisons(
    results: dict[Tier, Scored], repeats: int, seed: int
) -> dict[str, Any]:
    count = len(next(iter(results.values())).truth)
    indices = paired_samples(count, repeats, seed)
    distributions = {
        tier: calibration_distribution(scored, indices)
        for tier, scored in results.items()
    }
    pairs = {}
    for previous, current in combinations(results, 2):
        pairs[f"{current}_minus_{previous}"] = differences(
            results[previous], results[current], indices
        )
        pairs[f"{current}_minus_{previous}"]["calibration"] = paired_calibration(
            distributions[previous], distributions[current]
        )
    return pairs


def subgroup_scores(scored: Scored, labels: list[str], bins: int) -> dict[str, Any]:
    report = {}
    for value in sorted(set(labels)):
        idx = np.flatnonzero([label == value for label in labels])
        report[value] = scored.subset(idx).summary(bins)
    return report
