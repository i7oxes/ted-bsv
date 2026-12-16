from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from scipy.special import expit
from scipy.stats import t

from .predictors import Indices, Vector

Z = NormalDist().inv_cdf(0.975)


@dataclass(frozen=True)
class Estimate:
    value: float
    variance: float

    def __post_init__(self) -> None:
        if (
            not np.isfinite(self.value)
            or not np.isfinite(self.variance)
            or self.variance < 0
        ):
            raise ValueError("Nonfinite estimate or negative variance")

    def interval(self, critical: float = Z) -> dict[str, float]:
        width = critical * self.variance**0.5
        return {
            "estimate": self.value,
            "lower": self.value - width,
            "upper": self.value + width,
            "se": self.variance**0.5,
        }


def pool(estimates: list[Estimate]) -> dict[str, float]:
    if not estimates:
        raise ValueError("Missing completed estimates")
    within = float(np.mean([item.variance for item in estimates]))
    values = [item.value for item in estimates]
    m = len(values)
    between = float(np.var(values, ddof=1)) if m > 1 else 0.0
    extra = (1 + 1 / m) * between
    total = within + extra
    critical = Z
    if extra > 0:
        df = (m - 1) * (1 + within / extra) ** 2
        critical = float(t.ppf(0.975, df))
    result = Estimate(float(np.mean(values)), total).interval(critical)
    return {**result, "within": within, "between": between, "completed": m}


def percentile(values: Vector) -> dict[str, float]:
    if values.size < 2 or not np.isfinite(values).all():
        raise ValueError("Invalid bootstrap distribution")
    low, high = np.quantile(values, [0.025, 0.975])
    return {"lower": float(low), "upper": float(high)}


def mean_interval(values: Vector, indices: Indices) -> dict[str, float]:
    return {
        "estimate": float(values.mean()),
        **percentile(values[indices].mean(axis=1)),
    }


def proportion(success: int, total: int) -> dict[str, float | None]:
    if success < 0 or total < success:
        raise ValueError("Inconsistent counts")
    if total == 0:
        return {
            "numerator": 0,
            "denominator": 0,
            "estimate": None,
            "lower": None,
            "upper": None,
        }
    p = success / total
    denom = 1 + Z**2 / total
    centre = (p + Z**2 / (2 * total)) / denom
    half = Z * np.sqrt(p * (1 - p) / total + Z**2 / (4 * total**2)) / denom
    return {
        "numerator": success,
        "denominator": total,
        "estimate": p,
        "lower": max(0.0, float(centre - half)),
        "upper": min(1.0, float(centre + half)),
    }


def indicators(labels: list[str]) -> Vector:
    levels = sorted(set(labels))
    return np.asarray(
        [[float(x == level) for level in levels[1:]] for x in labels], dtype=float
    )


def independent_columns(x: Vector, required: int = 2) -> Vector:
    selected = x[:, :required]
    if np.linalg.matrix_rank(selected) != required:
        raise ArithmeticError("Required contrast is unidentified")
    for column in x[:, required:].T:
        candidate = np.column_stack([selected, column])
        if np.linalg.matrix_rank(candidate) > selected.shape[1]:
            selected = candidate
    return selected


def linear_effect(x: Vector, y: Vector, column: int = 1) -> Estimate:
    n, k = x.shape
    if n <= k or np.linalg.matrix_rank(x) < k:
        raise ArithmeticError("Linear effect is unidentified")
    inv = np.linalg.inv(x.T @ x)
    influence = inv @ x.T
    beta = influence @ y
    residual = y - x @ beta
    leverage = np.sum(x * influence.T, axis=1)
    if np.any(leverage >= 1 - 1e-10):
        raise ArithmeticError("Unit leverage prevents HC3 variance estimation")
    variance = float(np.sum((influence[column] * residual / (1 - leverage)) ** 2))
    return Estimate(float(beta[column]), variance)


@dataclass(frozen=True)
class Logistic:
    beta: Vector
    adjusted: bool

    def risks(self, design: Vector) -> Vector:
        return np.asarray(expit(design @ self.beta), dtype=float)


def log_likelihood(x: Vector, y: Vector, beta: Vector, bias_reduced: bool) -> float:
    linear = x @ beta
    value = float(np.sum(y * linear - np.logaddexp(0, linear)))
    if bias_reduced:
        prob = expit(linear)
        info = x.T @ ((prob * (1 - prob))[:, None] * x)
        sign, det = np.linalg.slogdet(info)
        if sign <= 0:
            return -np.inf
        value += 0.5 * float(det)
    return value


def fisher(x: Vector, y: Vector, adjust: bool) -> Vector | None:
    beta = np.zeros(x.shape[1])
    previous = log_likelihood(x, y, beta, adjust)
    for _ in range(150):
        eta = x @ beta
        p = expit(eta)
        w = p * (1 - p)
        if not adjust and np.max(np.abs(eta)) > 30:
            return None
        information = x.T @ (x * w[:, None])
        if np.linalg.matrix_rank(information) < x.shape[1]:
            return None
        residual = y - p
        if adjust:
            hat = w * np.sum((x @ np.linalg.inv(information)) * x, axis=1)
            residual = residual + hat * (0.5 - p)
        step = np.linalg.solve(information, x.T @ residual)
        if np.max(np.abs(step)) < 1e-8:
            return beta
        rate = 1.0
        while rate > 1e-10:
            candidate = beta + rate * step
            objective = log_likelihood(x, y, candidate, adjust)
            if objective >= previous - 1e-12:
                previous = objective
                beta = candidate
                break
            rate *= 0.5
        else:
            return None
    return None


def logistic(x: Vector, y: Vector) -> Logistic | None:
    if np.linalg.matrix_rank(x) != x.shape[1] or not np.isin(y, [0, 1]).all():
        return None
    for adjust in (False, True):
        beta = fisher(x, y, adjust)
        if beta is not None:
            return Logistic(beta, adjust)
    return None


def paired_samples(n: int, repeats: int, seed: int) -> Indices:
    if n < 1 or repeats < 2:
        raise ValueError("Invalid bootstrap dimensions")
    return np.random.default_rng(seed).integers(n, size=(repeats, n), dtype=np.int64)


def stratified_samples(
    strata: list[tuple[str, int]], repeats: int, seed: int
) -> Indices:
    rng = np.random.default_rng(seed)
    output = np.empty((repeats, len(strata)), dtype=np.int64)
    for key in sorted(set(strata)):
        positions = np.flatnonzero([s == key for s in strata])
        output[:, positions] = rng.choice(
            positions, (repeats, len(positions)), replace=True
        )
    return output
