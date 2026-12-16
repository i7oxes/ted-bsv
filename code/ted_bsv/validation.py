from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .archive import Settings, sha256, write_json
from .diagnostics import coefficient_check, range_shift, scaling_review
from .lockbook import (
    PriorUse,
    acquisition_audit,
    common_coverage,
    freeze_summary,
    manifest_digest,
)
from .parallel import Workers
from .predictors import TIERS, Example, Tier, examples, feasibility, matrix, partition
from .records import Person
from .scores import Scored, paired_comparisons, subgroup_scores
from .shrinkage import TASKS, FitState, Task, train_ridge


def assessable(rows: list[Example], task: Task) -> list[Example]:
    return [r for r in rows if r.reason is None and getattr(r, task) is not None]


def coverage(records: list[Example], task: Task) -> dict[str, Any]:
    available = [r for r in records if not r.reason]
    outcome = assessable(records, task)
    return {
        "eligible": len(records),
        "supported": len(available),
        "assessable": len(outcome),
        "fraction": len(available) / len(records),
        "unknown_outcome": len(available) - len(outcome),
        "withheld": dict(Counter(r.reason for r in records if r.reason)),
    }


def strata(rows: list[Example], threshold: float) -> dict[str, list[str]]:
    return {
        "centre": [r.site for r in rows],
        "scanner": [r.scanner for r in rows],
        "restriction": [
            "above_development_median" if r.restriction > threshold else "at_or_below"
            for r in rows
        ],
        "period": [r.period for r in rows],
    }


def fit_comparisons(
    development: list[Person], task: Task, settings: Settings, output: Path
) -> tuple[dict[Tier, FitState], dict[str, Any]]:
    states: dict[Tier, FitState] = {}
    details: dict[str, Any] = {}
    groups = {tier: examples(development, tier) for tier in TIERS}
    common = set.intersection(
        *[{r.key for r in assessable(group, task)} for group in groups.values()]
    )
    if not common:
        raise ValueError("No common development cases")
    for tier, records in groups.items():
        subset = [r for r in records if r.key in common]
        names = tuple(subset[0].features)
        x = matrix(subset, names)
        y = np.asarray([getattr(r, task) for r in subset], dtype=float)
        state = train_ridge(
            x, y, [r.key for r in subset], names, task, settings.engineering
        )
        dest = output / f"{task}_{tier}.pt"
        workers = Workers.current()
        if workers.leader:
            state.save(dest)
        workers.barrier()
        loaded = FitState.load(dest)
        if not np.array_equal(loaded.values(x), state.values(x)):
            raise ArithmeticError("Saved parameters differ")
        states[tier] = loaded
        details[tier] = {
            "n": len(common),
            "features": list(names),
            "penalty": loaded.penalty,
            "cv_mse": list(loaded.cv_errors),
            "fit": asdict(loaded.trace),
            "interval_radius": loaded.residual_radius,
            "sha256": sha256(dest),
            "independent_check": coefficient_check(loaded, x, y),
            "training_features": scaling_review(x, loaded),
        }
    return states, details


def evaluate_cohort(
    rows: list[Person],
    states: dict[Tier, FitState],
    task: Task,
    settings: Settings,
    threshold: float,
    training: dict[str, Any],
) -> dict[str, Any]:
    cfg = settings.engineering
    data = {tier: examples(rows, tier) for tier in TIERS}
    shared = set.intersection(
        *[{r.key for r in assessable(items, task)} for items in data.values()]
    )
    availability = {}
    for tier, records in data.items():
        groups = strata(records, threshold)
        breakdown = {}
        for group, labels in groups.items():
            breakdown[group] = {
                label: coverage(
                    [r for r, v in zip(records, labels, strict=True) if v == label],
                    task,
                )
                for label in sorted(set(labels))
            }
        availability[tier] = {**coverage(records, task), "groups": breakdown}
    result: dict[str, Any] = {
        "common": len(shared),
        "coverage": availability,
        "membership": common_coverage({str(k): v for k, v in data.items()}, task),
    }
    if len(shared) < 2:
        result["status"] = "BLOCKED"
        return result
    evaluated: dict[Tier, Scored] = {}
    metrics = {}
    for tier, values in data.items():
        paired = [r for r in values if r.key in shared]
        state = states[tier]
        x = matrix(paired, state.names)
        truth = np.asarray([getattr(item, task) for item in paired], dtype=float)
        scored = Scored(task, truth, state.values(x), state.residual_radius)
        evaluated[tier] = scored
        metrics[tier] = {
            "overall": scored.summary(cfg.bins),
            "shift": range_shift(x, training[tier]["training_features"], state.names),
            "groups": {
                k: subgroup_scores(scored, labels, cfg.bins)
                for k, labels in strata(paired, threshold).items()
            },
        }
    result["metrics"] = metrics
    result["paired"] = paired_comparisons(evaluated, cfg.bootstrap, cfg.seed)
    return result


def incremental_review(results: dict[str, Any]) -> dict[str, Any]:
    key = "movement_minus_paired_ct"
    comparison = {}
    for cohort in ("independent", "temporal"):
        event = results["event"][cohort]
        if "paired" not in event:
            return {"status": "BLOCKED", "reason": "Insufficient common test records"}
        comparison[cohort] = event["paired"][key]["brier"]
    return {
        "brier_change": comparison,
        "independent_upper_negative": comparison["independent"]["upper"] < 0,
        "temporal_point_negative": comparison["temporal"]["estimate"] < 0,
        "added_value": "BLOCKED",
        "reason": "Calibration improvement, concordance and clinical error limits require independent review",
    }


def validation_study(
    rows: list[Person],
    settings: Settings,
    output: Path,
    previous: list[PriorUse] | None = None,
) -> dict[str, Any]:
    parts = partition(rows, settings.review)
    study_lock = freeze_summary(parts, settings.review, previous or [])
    workers = Workers.current()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh destination for each frozen analysis")
    workers.barrier()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    overview = feasibility(rows)
    study_lock["acquisition"] = acquisition_audit(rows)
    if workers.leader:
        write_json(output / "availability.json", overview)
    threshold = float(
        np.median([max(o.restriction for o in p.orbits) for p in parts.development])
    )
    locked = {"independent": parts.independent, "temporal": parts.temporal}
    states = {}
    result: dict[str, Any] = {"feasibility": overview, "restriction_median": threshold}
    for task in TASKS:
        fitted, history = fit_comparisons(parts.development, task, settings, output)
        states[task] = fitted
        result[task] = {"development": history}
    if not workers.leader:
        return result
    study_lock["bundle_sha256"] = manifest_digest(list(output.glob("*.pt")))
    result["lock"] = study_lock
    write_json(output / "lock.json", study_lock)
    for task in TASKS:
        for cohort, test in locked.items():
            result[task][cohort] = evaluate_cohort(
                test,
                states[task],
                task,
                settings,
                threshold,
                result[task]["development"],
            )
    result["incremental"] = incremental_review(result)
    return result
