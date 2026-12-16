import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .archive import Engineering, atomic_target
from .parallel import FoldObjective
from .predictors import Scaling, Vector, inner_folds

Task = Literal["event", "reduction"]
TASKS: tuple[Task, Task] = ("event", "reduction")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Ridge(nn.Module):
    def __init__(self, width: int, task: Task) -> None:
        super().__init__()
        self.task = task
        self.coefficient = nn.Parameter(torch.zeros(width + 1, dtype=torch.float64))

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.coefficient[1:] + self.coefficient[0]

    def objective(self, x: Tensor, y: Tensor, penalty: float) -> Tensor:
        linear = self.forward(x)
        if self.task == "event":
            residual = F.binary_cross_entropy_with_logits(linear, y)
        else:
            residual = 0.5 * F.mse_loss(linear, y)
        return residual + 0.5 * penalty * self.coefficient[1:].square().sum()

    def curvature(self, x: Tensor, penalty: float) -> Tensor:
        design = torch.cat([torch.ones_like(x[:, :1]), x], dim=1)
        if self.task == "event":
            prob = torch.sigmoid(self.forward(x))
            weight = prob * (1 - prob)
        else:
            weight = torch.ones_like(x[:, 0])
        hessian = design.T @ (weight[:, None] * design) / len(x)
        hessian.diagonal()[1:].add_(penalty)
        return hessian


@dataclass(frozen=True)
class Trace:
    initial: float
    final: float
    updates: int
    gradient_norm: float
    change: float
    converged: bool


def check_arrays(x: Vector, y: Vector, task: Task) -> None:
    if x.ndim != 2 or y.shape != (len(x),) or not len(x) or not x.shape[1]:
        raise ValueError("Expected a dense matrix and participant vector")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Fit requires finite inputs")
    if task == "event" and set(y.tolist()) != {0.0, 1.0}:
        raise ValueError("Development risk fit requires both classes")


def fit(
    x: Vector,
    y: Vector,
    task: Task,
    penalty: float,
    settings: Engineering,
    model: Ridge | None = None,
) -> tuple[Ridge, Trace]:
    check_arrays(x, y, task)
    if penalty <= 0:
        raise ValueError("Expected a positive penalty")
    net = model if model is not None else Ridge(x.shape[1], task)
    if net.task != task or net.coefficient.numel() != x.shape[1] + 1:
        raise ValueError("Model does not match design")
    data = torch.as_tensor(x, dtype=torch.float64)
    target = torch.as_tensor(y, dtype=torch.float64)
    start = net.coefficient.detach().clone()
    objective = FoldObjective(net, data, target, penalty)
    initial = float(objective.value())
    steps = 0
    while True:
        net.zero_grad(set_to_none=True)
        loss = objective.differentiate()
        gradient = net.coefficient.grad
        if gradient is None or not torch.isfinite(gradient).all():
            raise ArithmeticError("Invalid gradient")
        norm = float(gradient.norm())
        if norm <= settings.tolerance or steps >= settings.iterations:
            break
        with torch.no_grad():
            hessian = objective.information()
            direction = torch.linalg.solve(hessian, gradient)
            reference = net.coefficient.clone()
            rate = 1.0
            slope = float(direction @ gradient)
            for _ in range(40):
                net.coefficient.copy_(reference - rate * direction)
                candidate = objective.value()
                if candidate <= loss.detach() - 1e-4 * rate * slope + 1e-14:
                    break
                rate *= 0.5
            else:
                net.coefficient.copy_(reference)
                raise ArithmeticError("No finite descent step")
        steps += 1
    change = float((net.coefficient.detach() - start).norm())
    return net, Trace(
        initial, float(loss.detach()), steps, norm, change, norm <= settings.tolerance
    )


def fitted_values(model: Ridge, x: Vector) -> Vector:
    with torch.no_grad():
        linear = model.forward(torch.as_tensor(x, dtype=torch.float64))
        values = torch.sigmoid(linear) if model.task == "event" else linear
        return np.asarray(values.numpy(), dtype=np.float64)


@dataclass(frozen=True)
class FitState:
    model: Ridge
    scaling: Scaling
    names: tuple[str, ...]
    penalty: float
    cv_errors: tuple[float, ...]
    trace: Trace
    seed: int
    residual_radius: float | None

    def values(self, x: Vector) -> Vector:
        return fitted_values(self.model, self.scaling.apply(x))

    def save(self, path: Path) -> None:
        scale = {k: torch.from_numpy(v.copy()) for k, v in asdict(self.scaling).items()}
        payload = {
            "format": 1,
            "task": self.model.task,
            "coefficients": self.model.state_dict(),
            "scaling": scale,
            "names": self.names,
            "penalty": self.penalty,
            "errors": self.cv_errors,
            "trace": asdict(self.trace),
            "seed": self.seed,
            "radius": self.residual_radius,
        }
        with atomic_target(path) as temporary:
            torch.save(payload, temporary)

    @classmethod
    def load(cls, path: Path) -> "FitState":
        data: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
        if data["format"] != 1 or data["task"] not in TASKS:
            raise ValueError("Unsupported state")
        set_seed(data["seed"])
        names = tuple(data["names"])
        model = Ridge(len(names), data["task"])
        model.load_state_dict(data["coefficients"], strict=True)
        scaling = Scaling(**{k: v.numpy() for k, v in data["scaling"].items()})
        if scaling.scale.size != len(names) or (scaling.scale <= 0).any():
            raise ValueError("Invalid saved scaling")
        return cls(
            model,
            scaling,
            names,
            data["penalty"],
            tuple(data["errors"]),
            Trace(**data["trace"]),
            data["seed"],
            data["radius"],
        )


def train_ridge(
    x: Vector,
    y: Vector,
    keys: list[str],
    names: tuple[str, ...],
    task: Task,
    settings: Engineering,
) -> FitState:
    if x.shape != (len(keys), len(names)) or y.size != len(keys):
        raise ValueError("Development cohort shape mismatch")
    set_seed(settings.seed)
    folds = inner_folds(keys, settings.folds, settings.seed)
    residual = np.empty((len(settings.penalties), len(y)))
    for train, validation in folds:
        scaler = Scaling.fit(x[train])
        xt = scaler.apply(x[train])
        xv = scaler.apply(x[validation])
        for idx, penalty in enumerate(settings.penalties):
            model, _ = fit(xt, y[train], task, penalty, settings)
            residual[idx, validation] = fitted_values(model, xv) - y[validation]
    errors = np.mean(residual**2, axis=1)
    best = int(np.argmin(errors))
    selected = settings.penalties[best]
    scaling = Scaling.fit(x)
    model, trace = fit(scaling.apply(x), y, task, selected, settings)
    radius = None
    if task == "reduction":
        radius = float(np.quantile(np.abs(residual[best]), 0.95, method="higher"))
    return FitState(
        model,
        scaling,
        names,
        selected,
        tuple(map(float, errors)),
        trace,
        settings.seed,
        radius,
    )
