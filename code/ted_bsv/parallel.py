from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator

import torch
from torch import Tensor
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

if TYPE_CHECKING:
    from .shrinkage import Ridge


@dataclass(frozen=True)
class Workers:
    rank: int
    size: int

    @property
    def leader(self) -> bool:
        return self.rank == 0

    @classmethod
    def current(cls) -> "Workers":
        if dist.is_available() and dist.is_initialized():
            return cls(dist.get_rank(), dist.get_world_size())
        return cls(0, 1)

    def barrier(self) -> None:
        if self.size > 1:
            dist.barrier()

    def local_slice(self, count: int) -> slice:
        if count < self.size:
            raise ValueError("Every worker needs a participant in every training fold")
        return slice(self.rank, count, self.size)

    def combined(self, local: Tensor, weight: float) -> Tensor:
        total = local.detach() * weight
        if self.size > 1:
            dist.all_reduce(total, op=dist.ReduceOp.SUM)
        return total

    def agree(self, digest: str) -> None:
        if self.size == 1:
            return
        signatures = [None] * self.size
        dist.all_gather_object(signatures, digest)
        if len(set(signatures)) != 1:
            raise ValueError("Input or settings differ between workers")


@contextmanager
def development_group(enabled: bool) -> Iterator[Workers]:
    size = int(os.environ.get("WORLD_SIZE", "1"))
    start = enabled and size > 1 and not dist.is_initialized()
    if start:
        dist.init_process_group(backend="gloo")
    try:
        yield Workers.current()
    finally:
        if start:
            dist.destroy_process_group()


class DistributedObjective(nn.Module):
    def __init__(self, model: Ridge, weight: float) -> None:
        super().__init__()
        self.model = model
        self.weight = weight

    def forward(self, data: Tensor, target: Tensor, penalty: float) -> Tensor:
        loss: Tensor = self.model.objective(data, target, penalty)
        return loss * self.weight


class FoldObjective:
    def __init__(self, net: Ridge, x: Tensor, y: Tensor, penalty: float) -> None:
        self.workers = Workers.current()
        shard = self.workers.local_slice(len(x))
        self.data = x[shard]
        self.target = y[shard]
        self.net = net
        self.penalty = penalty
        self.weight = len(self.data) / len(x)
        objective = DistributedObjective(net, self.workers.size * self.weight)
        self.wrapper = (
            DistributedDataParallel(objective) if self.workers.size > 1 else objective
        )

    def differentiate(self) -> Tensor:
        local = self.wrapper(self.data, self.target, self.penalty)
        torch.autograd.backward(local)
        return self.workers.combined(local, 1 / self.workers.size)

    def value(self) -> Tensor:
        with torch.no_grad():
            local = self.net.objective(self.data, self.target, self.penalty)
            return self.workers.combined(local, self.weight)

    def information(self) -> Tensor:
        with torch.no_grad():
            local = self.net.curvature(self.data, self.penalty)
            return self.workers.combined(local, self.weight)
