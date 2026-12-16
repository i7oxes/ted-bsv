import dataclasses as dc
import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import UnionType
from typing import (
    Any,
    Iterator,
    Literal,
    TypeVar,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

from omegaconf import OmegaConf

T = TypeVar("T")


@lru_cache
def annotations(cls: type[Any]) -> dict[str, Any]:
    return get_type_hints(cls)


def decode(kind: Any, value: Any, field: str) -> Any:
    origin = get_origin(kind)
    args = get_args(kind)
    if origin is UnionType and type(None) in args:
        if value is None:
            return None
        return decode(next(a for a in args if a is not type(None)), value, field)
    if origin is Literal:
        if value not in args:
            raise ValueError(f"{field} must be one of {args}")
        return value
    if origin is tuple:
        if not isinstance(value, list):
            raise ValueError(f"{field} must be a list")
        if args[-1] is not Ellipsis and len(value) != len(args):
            raise ValueError(f"{field} must contain {len(args)} entries")
        return tuple(
            decode(args[0] if args[-1] is Ellipsis else args[i], v, f"{field}[{i}]")
            for i, v in enumerate(value)
        )
    if dc.is_dataclass(kind):
        if not isinstance(value, dict):
            raise ValueError(f"{field} must be an object")
        types = annotations(cast(Any, kind))
        if set(value) - set(types):
            raise ValueError(f"{field} contains an unknown field")
        required = {
            f.name
            for f in dc.fields(kind)
            if f.default is dc.MISSING and f.default_factory is dc.MISSING
        }
        if missing := required - value.keys():
            raise ValueError(f"{field} requires {sorted(missing)}")
        return cast(type[Any], kind)(
            **{k: decode(types[k], v, f"{field}.{k}") for k, v in value.items()}
        )
    if kind is float and type(value) in (float, int) and math.isfinite(value):
        return float(value)
    if kind in (str, int, bool) and type(value) is kind:
        if kind is str and not value.strip():
            raise ValueError(f"Empty {field}")
        return value
    raise ValueError(f"Invalid type or value at {field}")


def distinct_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
    record = dict(items)
    if len(items) != len(record):
        raise ValueError("Repeated JSON key")
    return record


def read_records(path: Path, kind: type[T]) -> list[T]:
    rows: list[Any] = []
    if path.suffix.lower() == ".pdf":
        raise ValueError(
            "Protocol PDFs contain planning assumptions only. Use capacity --protocol for Table 6."
        )
    with path.open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            if not rows and line.strip().startswith("scenario,control,assisted,"):
                raise ValueError(
                    "Planning scenarios cannot be used as study records. Use capacity for Table 6."
                )
            raw = json.loads(line, object_pairs_hook=distinct_keys)
            if isinstance(raw, dict) and (
                "planning_source" in raw
                or {"scenario", "control", "assisted"} <= raw.keys()
            ):
                raise ValueError(
                    "Planning inputs and results cannot be used as study records"
                )
            rows.append(decode(kind, raw, f"record {number}"))
    if not rows:
        raise ValueError("Empty study file")
    return rows


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def atomic_target(path: Path) -> Iterator[Path]:
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        yield temp
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path: Path, value: object) -> None:
    payload = json.dumps(
        value, allow_nan=False, indent=2, sort_keys=True, ensure_ascii=False
    )
    with atomic_target(path) as temp:
        temp.write_text(payload + "\n", encoding="utf-8")


@dc.dataclass(frozen=True)
class Engineering:
    seed: int
    folds: int
    penalties: tuple[float, ...]
    iterations: int
    tolerance: float
    bootstrap: int
    bins: int
    sweeps: int
    odds_grid: tuple[float, ...]
    loss_grid_mm: tuple[float, ...]

    def __post_init__(self) -> None:
        if not 0 <= self.seed < 2**32 or min(self.folds, self.bootstrap, self.bins) < 2:
            raise ValueError("Invalid seed or resampling dimensions")
        if min(self.iterations, self.sweeps) < 1 or self.tolerance <= 0:
            raise ValueError("Invalid optimisation limits")
        if not self.penalties or min(self.penalties) <= 0:
            raise ValueError("Use positive ridge penalties")
        for grid, start in [(self.odds_grid, 1.0), (self.loss_grid_mm, 0.0)]:
            if not grid or grid[0] != start or tuple(sorted(set(grid))) != grid:
                raise ValueError(
                    "Sensitivity grid must start at the unshifted value and increase"
                )


@dc.dataclass(frozen=True)
class Review:
    external_centre: str | None
    temporal_start: int | None
    margin_mm: float | None
    activation_minimum: float | None

    def __post_init__(self) -> None:
        if self.margin_mm is not None and self.margin_mm <= 0:
            raise ValueError("Positive margin required")
        if self.activation_minimum is not None and not 0 < self.activation_minimum <= 1:
            raise ValueError("Activation threshold outside (0,1]")


@dc.dataclass(frozen=True)
class Settings:
    engineering: Engineering
    review: Review


def load_settings(path: Path, overrides: list[str] | None = None) -> Settings:
    merged = OmegaConf.merge(
        OmegaConf.load(path), OmegaConf.from_dotlist(overrides or [])
    )
    plain = OmegaConf.to_container(merged, resolve=False)
    return cast(Settings, decode(Settings, plain, "design"))
