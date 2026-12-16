from dataclasses import dataclass
from typing import Iterator

import numpy as np
from scipy.special import expit

from .archive import Engineering
from .endpoints import Outcome
from .estimation import indicators
from .predictors import SIDES, Vector
from .records import Person

IMPUTATIONS = 50


@dataclass(frozen=True)
class Linked:
    values: Vector
    structural: np.ndarray[tuple[int, int], np.dtype[np.bool_]]
    covariates: Vector
    assigned: Vector

    def missing(self) -> np.ndarray[tuple[int, int], np.dtype[np.bool_]]:
        return np.isnan(self.values) & ~self.structural

    def reconstruct(self, completed: Vector) -> tuple[Vector, Vector]:
        binary = completed[:, :2]
        event = np.where(
            np.any(binary == 1, axis=1),
            1.0,
            np.where(np.all(binary == 0, axis=1), 0.0, np.nan),
        )
        intended = ~self.structural[:, 2:]
        observed = completed[:, 2:]
        denominator = np.maximum(1, intended.sum(axis=1))
        reduction = np.where(intended, observed, 0.0).sum(axis=1) / denominator
        reduction[~intended.any(axis=1)] = np.nan
        return event, reduction


def linked_data(
    rows: list[Person], outcomes: list[Outcome], baseline: Vector
) -> Linked:
    values = np.full((len(rows), 4), np.nan)
    structural = np.zeros_like(values, dtype=bool)
    history = []
    for i, (person, endpoint) in enumerate(zip(rows, outcomes, strict=True)):
        components = endpoint.components
        values[i, 0] = components.diplopia
        values[i, 1] = components.rescue
        changes = {c.side: c.reduction for c in endpoint.changes}
        for j, side in enumerate(SIDES, 2):
            structural[i, j] = side not in changes
            if side in changes:
                values[i, j] = changes[side]
        history.append(
            [
                float(person.assigned().takeover),
                float(person.repeat_day is not None),
                float(len(person.rescue)),
                float(endpoint.day is not None),
                max(o.restriction for o in person.orbits),
                *person.history,
            ]
        )
    if len({len(h) for h in history}) != 1:
        raise ValueError("Historical covariates must have consistent definitions")
    reasons = indicators([p.missing_reason or "recorded" for p in rows])
    predictors = np.column_stack(
        [baseline, np.array(history, dtype=float), reasons, structural[:, 2:]]
    )
    if not np.isfinite(predictors).all():
        raise ValueError("Missing adjustment covariates")
    return Linked(values, structural, predictors, baseline[:, 1])


def chain_design(base: Vector, current: Vector, column: int) -> Vector:
    others = np.delete(current, column, axis=1)
    data = np.column_stack([base, others])
    scale = data.std(axis=0)
    keep = scale > 1e-10
    z = (data[:, keep] - data[:, keep].mean(axis=0)) / scale[keep]
    return np.column_stack([np.ones(len(z)), z])


def draw_binary(
    x: Vector, y: Vector, missing: Vector, rng: np.random.Generator
) -> Vector:
    beta = np.zeros(x.shape[1])
    prior = np.eye(x.shape[1])
    prior[0, 0] = 0.04
    for _ in range(60):
        p = expit(x @ beta)
        score = x.T @ (y - p) - prior @ beta
        precision = x.T @ ((p * (1 - p))[:, None] * x) + prior
        step = np.linalg.solve(precision, score)
        beta += step / max(1.0, float(np.linalg.norm(step)) / 3)
        if np.linalg.norm(step) < 1e-8:
            break
    else:
        raise ArithmeticError("Binary conditional fit did not converge")
    draw = beta + np.linalg.solve(
        np.linalg.cholesky(precision).T, rng.normal(size=len(beta))
    )
    return np.asarray(rng.binomial(1, expit(missing @ draw)), dtype=float)


def draw_position(
    x: Vector, y: Vector, missing: Vector, rng: np.random.Generator
) -> Vector:
    prior = np.eye(x.shape[1])
    prior[0, 0] = 1e-6
    precision = x.T @ x + prior
    mean = np.linalg.solve(precision, x.T @ y)
    residual = y - x @ mean
    scale = float(residual @ residual + mean @ prior @ mean + 0.01)
    variance = scale / rng.chisquare(len(y) + 2)
    perturbation = np.linalg.solve(
        np.linalg.cholesky(precision).T, rng.normal(size=len(mean))
    )
    draw = mean + np.sqrt(variance) * perturbation
    return np.asarray(
        missing @ draw + rng.normal(0, np.sqrt(variance), len(missing)), dtype=float
    )


def imputations(linked: Linked, settings: Engineering) -> Iterator[Vector]:
    missing = linked.missing()
    observed = np.isfinite(linked.values)
    if not missing.any():
        yield linked.values.copy()
        return
    if np.any((observed.sum(axis=0) == 0) & missing.any(axis=0)):
        raise ValueError("Entire required outcome column unavailable")
    rng = np.random.default_rng(settings.seed)
    active = np.flatnonzero(missing.any(axis=0))
    for _ in range(IMPUTATIONS):
        current = np.nan_to_num(linked.values)
        for j in active:
            current[missing[:, j], j] = rng.choice(
                linked.values[observed[:, j], j], int(missing[:, j].sum())
            )
        for _ in range(settings.sweeps):
            for j in rng.permutation(active):
                design = chain_design(linked.covariates, current, int(j))
                train = observed[:, j]
                predict = missing[:, j]
                fn = draw_binary if j < 2 else draw_position
                current[predict, j] = fn(
                    design[train], linked.values[train, j], design[predict], rng
                )
        current[linked.structural] = np.nan
        if not np.array_equal(current[observed], linked.values[observed]):
            raise ArithmeticError("Observed data changed during imputation")
        yield current


def shifted(
    linked: Linked, draws: Vector, odds: float, loss: float, seed: int
) -> Vector:
    if odds < 1 or loss < 0:
        raise ValueError("Sensitivity shifts must disadvantage the assisted arm")
    result = draws.copy()
    assisted = linked.assigned == 1
    missing = linked.missing()
    unknown = ~np.any(linked.values[:, :2] == 1, axis=1) & missing[:, :2].any(axis=1)
    rng = np.random.default_rng(seed)
    if odds > 1:
        for i in np.flatnonzero(unknown & assisted):
            positive = np.any(draws[:, i, :2] == 1, axis=1)
            weights = np.where(positive, odds, 1.0)
            cumulative = np.cumsum(weights) / weights.sum()
            positions = (np.arange(len(draws)) + rng.random()) / len(draws)
            indices = np.searchsorted(cumulative, positions)
            result[:, i, :] = draws[indices, i, :]
    for column in (2, 3):
        result[:, assisted & missing[:, column], column] -= loss
    return result
