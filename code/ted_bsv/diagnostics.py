from typing import Any

import numpy as np
from scipy.special import expit

from .predictors import Vector
from .shrinkage import FitState


def coefficient_check(state: FitState, raw: Vector, target: Vector) -> dict[str, Any]:
    scaler = state.scaling
    x = raw.copy()
    missing = np.where(~np.isfinite(x))
    x[missing] = scaler.median[missing[1]]
    x = (x - scaler.centre) / scaler.scale
    x[:, ~scaler.active] = 0.0
    design = np.column_stack([np.ones(len(target)), x])
    beta = state.model.coefficient.detach().numpy()
    penalty = np.full(len(beta), state.penalty)
    penalty[0] = 0.0
    linear = design @ beta
    if state.model.task == "event":
        value = expit(linear)
        residual = value - target
        data_loss = float(np.mean(np.logaddexp(0, linear) - target * linear))
        slope = value * (1.0 - value)
    else:
        residual = linear - target
        data_loss = float(np.dot(residual, residual) / (2 * len(target)))
        slope = np.ones_like(target)
    loss = data_loss + 0.5 * float(np.sum(penalty * beta**2))
    gradient = design.T @ residual / len(target) + penalty * beta
    information = design.T @ (slope[:, None] * design) / len(target) + np.diag(penalty)
    eigenvalues = np.linalg.eigvalsh(information)
    if not np.isclose(loss, state.trace.final, rtol=1e-9, atol=1e-10):
        raise ArithmeticError("Objective differs from independent calculation")
    if not np.isclose(
        np.linalg.norm(gradient), state.trace.gradient_norm, rtol=1e-7, atol=1e-9
    ):
        raise ArithmeticError("Gradient differs from independent calculation")
    if eigenvalues[0] <= 0:
        raise ArithmeticError("Nonpositive penalised information")
    result = {
        "rank": int(np.linalg.matrix_rank(design)),
        "inactive": [
            name
            for name, active in zip(state.names, scaler.active, strict=True)
            if not active
        ],
        "imputed_cells": len(missing[0]),
        "objective": loss,
        "gradient_max": float(np.max(np.abs(gradient))),
        "condition_number": float(eigenvalues[-1] / eigenvalues[0]),
    }
    if state.model.task == "reduction":
        closed = np.linalg.solve(information, design.T @ target / len(target))
        result["normal_equation_max_error"] = float(np.max(np.abs(closed - beta)))
    return result


def scaling_review(raw: Vector, state: FitState) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for i, name in enumerate(state.names):
        column = raw[:, i]
        finite = column[np.isfinite(column)]
        if not finite.size:
            fields[name] = {"observed": 0, "missing": len(column)}
            continue
        field = {
            "observed": len(finite),
            "missing": len(column) - len(finite),
            "minimum": float(finite.min()),
            "maximum": float(finite.max()),
            "median": float(np.quantile(finite, 0.5)),
            "active": bool(state.scaling.active[i]),
        }
        if not np.isclose(field["median"], state.scaling.median[i]):
            raise ArithmeticError("Development imputation mismatch")
        fields[name] = field
    return fields


def range_shift(
    raw: Vector, summary: dict[str, Any], names: tuple[str, ...]
) -> dict[str, Any]:
    flags = np.zeros(len(raw), dtype=bool)
    counts = {}
    for i, name in enumerate(names):
        field = summary[name]
        column = raw[:, i]
        finite = np.isfinite(column)
        if not field["observed"]:
            outside = finite
        else:
            outside = finite & (
                (column < field["minimum"]) | (column > field["maximum"])
            )
        flags |= outside
        counts[name] = {
            "missing": int((~finite).sum()),
            "outside_development_range": int(outside.sum()),
        }
    return {
        "records": len(raw),
        "any_outside": int(flags.sum()),
        "measurements": counts,
    }
