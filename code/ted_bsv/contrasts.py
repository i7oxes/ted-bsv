from dataclasses import dataclass
from statistics import mean
from typing import Any

import numpy as np

from .estimation import (
    Estimate,
    independent_columns,
    indicators,
    linear_effect,
    logistic,
    pool,
    stratified_samples,
)
from .missingness import Linked
from .predictors import Indices, Vector
from .records import Person
from .visits import baseline


@dataclass(frozen=True)
class Designs:
    binary: Vector
    position: Vector
    mar: Vector
    adherent: np.ndarray[tuple[int], np.dtype[np.bool_]]
    strata: list[tuple[str, int]]


def designs(rows: list[Person], nested: bool = False) -> Designs:
    adjustment = []
    strata = []
    for p in rows:
        start = baseline(p)
        if not start:
            raise ValueError("A complete intended-eye baseline is required")
        assigned = int(p.assigned().assigned == "assisted")
        sides = p.intended()
        positions = [
            item.mean() for side in sides if (item := start.eye(side)) is not None
        ]
        targets = [p.plan(side).target for side in sides]
        adjustment.append(
            [
                1.0,
                assigned,
                int(len(sides) == 2),
                p.deviation,
                mean(positions),
                mean(targets),
            ]
        )
        strata.append((p.centre, assigned))
    core = np.array(adjustment, dtype=float)
    labels = [p.centre for p in rows]
    if nested:
        labels = [f"{p.centre}|{p.assigned().surgeon}" for p in rows]
    centre = indicators(labels)
    binary = np.column_stack([core[:, :4], centre])
    position = np.column_stack([core[:, [0, 1, 2, 4, 5]], centre])
    mar = np.column_stack([core, centre])
    return Designs(
        binary, position, mar, np.array([p.assigned().adherent() for p in rows]), strata
    )


def identifiable(x: Vector) -> bool:
    if len(x) < 2:
        return False
    nuisance = np.delete(x, 1, axis=1)
    return bool(np.linalg.matrix_rank(x) > np.linalg.matrix_rank(nuisance))


def standardise(x: Vector, y: Vector) -> tuple[float, bool] | None:
    if not identifiable(x):
        return None
    fit = logistic(x, y)
    if fit is None:
        return None
    fixed = x.copy()
    fixed[:, 1] = 0.0
    control = fit.risks(fixed)
    fixed[:, 1] = 1.0
    assisted = fit.risks(fixed)
    return float(np.mean(assisted - control)), fit.adjusted


def standard_error(
    x: Vector, y: Vector, indices: Indices
) -> tuple[Estimate, int] | None:
    point = standardise(x, y)
    if point is None:
        return None
    values = []
    corrected = int(point[1])
    for ix in indices:
        xb = x[ix]
        if np.linalg.matrix_rank(xb) < xb.shape[1]:
            if not identifiable(xb):
                return None
            xb = independent_columns(xb)
        item = standardise(xb, y[ix])
        if item is None:
            return None
        values.append(item[0])
        corrected += int(item[1])
    return Estimate(point[0], float(np.var(values, ddof=1))), corrected


def crude(arm: Vector, y: Vector) -> dict[str, Any]:
    report: dict[str, Any] = {}
    rates = []
    for k, name in enumerate(("control", "assisted")):
        group = y[arm == k]
        valid = group[np.isfinite(group)]
        count = int((valid == 1).sum())
        rate = count / len(valid) if valid.size else None
        rates.append(rate)
        report[name] = {
            "events": count,
            "known": len(valid),
            "assigned": len(group),
            "risk": rate,
        }
    a, b = rates
    report["risk_difference"] = b - a if a is not None and b is not None else None
    report["risk_ratio"] = b / a if a and b is not None else None
    return report


def binary_contrast(
    design: Designs, events: Vector, repeats: int, seed: int
) -> dict[str, Any]:
    if not np.isfinite(events).all():
        raise ValueError("Incomplete binary outcome")
    if not identifiable(design.binary):
        return {
            "status": "BLOCKED",
            "reason": "Assignment is not identifiable with the specified adjustment",
        }
    x = independent_columns(design.binary)
    indices = stratified_samples(design.strata, repeats, seed)
    estimates = []
    corrected = 0
    for y in events:
        item = standard_error(x, y, indices)
        if item is None:
            return {
                "status": "BLOCKED",
                "reason": "Unidentified adjusted risk difference",
            }
        value, count = item
        estimates.append(value)
        corrected += count
    return {**pool(estimates), "bias_reduced_fits": corrected}


def position_contrast(
    design: Designs, reductions: Vector, adherence: bool
) -> dict[str, Any]:
    keep = design.adherent if adherence else np.ones(len(design.adherent), dtype=bool)
    x = design.position[keep]
    if not identifiable(x):
        return {"status": "BLOCKED", "reason": "Insufficient groups"}
    matrix = independent_columns(x)
    if len(matrix) <= matrix.shape[1]:
        return {
            "status": "BLOCKED",
            "reason": "Insufficient residual degrees of freedom",
        }
    leverage = np.diag(matrix @ np.linalg.pinv(matrix))
    if max(leverage) >= 1 - 1e-10:
        return {"status": "BLOCKED", "reason": "Unit leverage"}
    effects = [linear_effect(matrix, y[keep]) for y in reductions]
    return {**pool(effects), "n": int(keep.sum())}


def decision(
    binary: dict[str, Any],
    position: dict[str, Any],
    adherent: dict[str, Any],
    margin: float | None,
    undefined: bool = False,
) -> dict[str, Any]:
    if undefined or margin is None or "upper" not in binary or "lower" not in position:
        return {
            "status": "BLOCKED",
            "undefined": undefined,
            "margin": margin,
            "joint": None,
            "supported": None,
        }
    if margin <= 0:
        raise ValueError("Non-positive margin")
    event = binary["upper"] < 0
    reduction = position["lower"] > -margin
    support = adherent["lower"] > -margin if "lower" in adherent else None
    return {
        "superiority": event,
        "noninferiority": reduction,
        "margin": margin,
        "adherence": support,
        "joint": event and reduction,
        "supported": event and reduction and support,
    }


def completed_contrasts(
    design: Designs,
    linked: Linked,
    draws: Vector,
    repeats: int,
    seed: int,
    margin: float | None,
) -> dict[str, Any]:
    paired = [linked.reconstruct(item) for item in draws]
    events = np.stack([pair[0] for pair in paired])
    positions = np.stack([pair[1] for pair in paired])
    binary = binary_contrast(design, events, repeats, seed)
    reduction = position_contrast(design, positions, False)
    adherence = position_contrast(design, positions, True)
    return {
        "adjusted_risk": binary,
        "adjusted_reduction": reduction,
        "adherent_reduction": adherence,
        "decision": decision(binary, reduction, adherence, margin),
    }
