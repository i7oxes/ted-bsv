import csv
from dataclasses import asdict, dataclass
from decimal import Decimal
from math import ceil, isfinite, sqrt
from pathlib import Path
from statistics import NormalDist


@dataclass(frozen=True)
class Scenario:
    scenario: str
    control: float
    assisted: float
    margin: float
    sd: float
    difference: float

    def __post_init__(self) -> None:
        if not 0 < self.assisted < self.control < 1:
            raise ValueError("Risk assumptions must imply benefit")
        if self.sd <= 0 or self.margin <= 0 or self.margin + self.difference <= 0:
            raise ValueError("Non-positive SD, margin or distance from the null")
        if not all(map(isfinite, (self.margin, self.sd, self.difference))):
            raise ValueError("Non-finite assumption")


@dataclass(frozen=True)
class Design:
    alpha: float = 0.025
    power: float = 0.95
    missing: float = 0.10
    centres: int = 12
    monthly_rate: int = 2
    horizon: int = 32

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 0.5 or not 0.5 < self.power < 1:
            raise ValueError("Invalid marginal operating characteristics")
        if (
            not 0 <= self.missing < 1
            or min(self.centres, self.monthly_rate, self.horizon) <= 0
        ):
            raise ValueError("Invalid retention or capacity")

    @property
    def rate(self) -> int:
        return self.centres * self.monthly_rate

    @property
    def retention(self) -> Decimal:
        return Decimal(1) - Decimal(str(self.missing))

    def inflate(self, assessable: int) -> int:
        return ceil(Decimal(assessable) / self.retention)

    def capacity(self) -> dict[str, int]:
        places = self.horizon * self.rate
        return {
            "available": places,
            "per_arm": places // 2,
            "assessable_per_arm": int((places // 2) * self.retention),
        }

    def bounds(self) -> dict[str, float]:
        return {
            "joint_type_one_upper": self.alpha,
            "joint_power_lower": float(
                max(Decimal(0), 2 * Decimal(str(self.power)) - 1)
            ),
        }


def requirements(s: Scenario, d: Design) -> tuple[int, int]:
    null = NormalDist().inv_cdf(1 - d.alpha)
    power = NormalDist().inv_cdf(d.power)
    pooled = (s.control + s.assisted) / 2
    common = 2 * pooled * (1 - pooled)
    separate = s.control * (1 - s.control) + s.assisted * (1 - s.assisted)
    event = (
        (null * sqrt(common) + power * sqrt(separate)) / (s.control - s.assisted)
    ) ** 2
    reduction = 2 * s.sd**2 * (null + power) ** 2 / (s.margin + s.difference) ** 2
    return ceil(event), ceil(reduction)


def enrolment(s: Scenario, d: Design) -> dict[str, object]:
    event, reduction = requirements(s, d)
    binary = d.inflate(event)
    continuous = d.inflate(reduction)
    total = 2 * max(binary, continuous)
    months = ceil(total / d.rate)
    return {
        "assumptions": asdict(s),
        "assessable_event_per_arm": event,
        "assessable_reduction_per_arm": reduction,
        "event": 2 * binary,
        "reduction": 2 * continuous,
        "total": total,
        "months": months,
        "fits": months <= d.horizon,
        "shortfall": max(0, total - d.horizon * d.rate),
    }


def read_scenarios(path: Path) -> list[Scenario]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(Scenario.__annotations__):
            raise ValueError("Unexpected planning columns")
        rows = []
        for row in reader:
            if None in row or not all(str(v or "").strip() for v in row.values()):
                raise ValueError("Incomplete or extra planning columns")
            rows.append(
                Scenario(
                    row["scenario"].strip(),
                    float(row["control"]),
                    float(row["assisted"]),
                    float(row["margin"]),
                    float(row["sd"]),
                    float(row["difference"]),
                )
            )
    if not rows or len({row.scenario for row in rows}) != len(rows):
        raise ValueError("Empty or duplicated scenarios")
    return rows


def planning_table(
    path: Path | list[Scenario], d: Design = Design()
) -> dict[str, object]:
    scenarios = read_scenarios(path) if isinstance(path, Path) else path
    entries = [enrolment(item, d) for item in scenarios]
    return {
        "design": asdict(d),
        "capacity": d.capacity(),
        "bounds": d.bounds(),
        "scenarios": entries,
        "feasible": sum(bool(item["fits"]) for item in entries),
    }
