import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .archive import Review
from .predictors import Example, Partition
from .records import Person


@dataclass(frozen=True)
class PriorUse:
    key: str
    stage: str
    version: str


def freeze_summary(
    parts: Partition, review: Review, previous: list[PriorUse]
) -> dict[str, Any]:
    if review.temporal_start is None or review.external_centre is None:
        raise ValueError("Test boundaries are missing")
    seen = {r.key for r in previous}
    current: set[str] = set()
    reports = {}
    for label, group in (
        ("development", parts.development),
        ("independent", parts.independent),
        ("temporal", parts.temporal),
    ):
        codes = [p.key for p in group]
        if current.intersection(codes) or len(codes) != len(set(codes)):
            raise ValueError("Participant overlap between phases")
        current.update(codes)
        if label != "development" and seen.intersection(codes):
            raise ValueError("Prior use of a proposed test participant")
        dates = [p.calendar for p in group]
        centres = {p.centre for p in group}
        if label == "independent":
            if centres != {review.external_centre}:
                raise ValueError("Independent sample contains a development centre")
        elif review.external_centre in centres:
            raise ValueError("External site in a development period")
        if label == "temporal" and min(dates) < review.temporal_start:
            raise ValueError("Temporal sample overlaps development period")
        if label == "development" and max(dates) >= review.temporal_start:
            raise ValueError("Development exceeds historical cutoff")
        reports[label] = {
            "participants": len(group),
            "centres": len(centres),
            "first": min(dates),
            "last": max(dates),
            "calendar_bands": dict(Counter(p.period for p in group)),
            "participants_by_site": dict(Counter(p.centre for p in group)),
        }
    return {
        "cohorts": reports,
        "prior_records": len(previous),
        "prior_use_check": "PASS" if previous else "NOT_RUN",
    }


def common_coverage(groups: dict[str, list[Example]], task: str) -> dict[str, Any]:
    universes = [{r.key for r in rows} for rows in groups.values()]
    if not universes or any(u != universes[0] for u in universes):
        raise ValueError("Comparison denominators differ")
    membership: dict[str, set[str]] = {}
    reasons = {}
    for name, items in groups.items():
        membership[name] = {
            x.key for x in items if x.reason is None and getattr(x, task) is not None
        }
        reasons[name] = dict(
            Counter(
                x.reason or "unknown_outcome"
                for x in items
                if x.key not in membership[name]
            )
        )
    shared = set.intersection(*membership.values())
    return {
        "eligible": len(universes[0]),
        "shared": len(shared),
        "additional_outside_comparison": {
            name: len(keys - shared) for name, keys in membership.items()
        },
        "losses": reasons,
    }


def manifest_digest(files: list[Path]) -> str:
    from .archive import sha256

    payload = [(p.name, sha256(p)) for p in sorted(files)]
    if not files or len({p.name for p in files}) != len(files):
        raise ValueError("Invalid model inventory")
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode()
    ).hexdigest()


def acquisition_audit(rows: list[Person]) -> dict[str, Any]:
    result = {}
    for site in sorted({p.centre for p in rows}):
        members = [p for p in rows if p.centre == site]
        scans: Counter[str] = Counter()
        photographs: Counter[str] = Counter()
        reasons: Counter[str] = Counter()
        for person in members:
            scanners = sum(o.anatomy is not None for o in person.orbits)
            motion = sum(o.motion is not None for o in person.orbits)
            scans[str(scanners)] += 1
            photographs[str(motion)] += 1
            if person.acquisition is None:
                reasons["protocol_missing"] += 1
            if not person.intended():
                reasons["plan_missing"] += 1
            elif not person.plan_supported:
                reasons["plan_support_unknown"] += 1
            if person.ascertained_to is None:
                reasons["no_rescue_through_date"] += 1
        result[site] = {
            "n": len(members),
            "ct_orbits": dict(scans),
            "motion_orbits": dict(photographs),
            "data_quality": dict(reasons),
        }
    return result
