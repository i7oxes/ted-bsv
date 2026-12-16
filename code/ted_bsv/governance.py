from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Literal

from .estimation import proportion
from .records import Person, State
from .visits import schedule, select


@dataclass(frozen=True)
class ActionRecord:
    event: str
    observation_time: float
    confirmation_time: float | None
    action_time: float | None
    subsequent_time: float | None
    confirmed: State
    executed: State
    changed_path: State
    clock: str
    state_clock: str
    actual_deviation: float | None
    residual_deviation: float | None

    def classification(self) -> str:
        if self.clock != self.state_clock:
            return "clock_mismatch"
        if self.confirmed is False:
            if self.executed:
                return "conflicting_decision"
            return "documented_rejection"
        if self.confirmed is None or self.confirmation_time is None:
            return "missing_decision"
        if not self.executed or self.action_time is None:
            return "missing_action"
        if self.subsequent_time is None or self.residual_deviation is None:
            return "missing_remeasurement"
        if self.actual_deviation is None:
            return "missing_observation"
        if (
            not self.observation_time
            <= self.confirmation_time
            <= self.action_time
            < self.subsequent_time
        ):
            return "clock_order"
        if self.changed_path is None:
            return "unrecorded_change"
        return "changed" if self.changed_path else "unchanged"


@dataclass(frozen=True)
class SessionAudit:
    session: str
    software: str
    frozen_version: str
    allocated_plan: str
    final_plan: str
    change_reason: str | None
    targets_preserved: bool
    default_locked: int
    release: int
    final_locked: int
    procedure_start: int
    actions: tuple[ActionRecord, ...]
    online_revision: bool
    warnings_logged: bool
    faults_logged: bool
    takeover_logged: bool

    def deficiencies(self) -> list[str]:
        errors = []
        if self.software != self.frozen_version or self.online_revision:
            errors.append("version")
        if (
            not self.default_locked
            < self.release
            <= self.final_locked
            < self.procedure_start
        ):
            errors.append("locking_order")
        if self.allocated_plan != self.final_plan and not self.change_reason:
            errors.append("undocumented_revision")
        if not self.targets_preserved:
            errors.append("changed_targets")
        if len({a.event for a in self.actions}) != len(self.actions):
            errors.append("repeated_event")
        if not all((self.warnings_logged, self.faults_logged, self.takeover_logged)):
            errors.append("incomplete_log")
        return errors


def session_audit(rows: list[SessionAudit]) -> dict[str, Any]:
    if len({r.session for r in rows}) != len(rows):
        raise ValueError("Repeated session")
    actions = Counter(a.classification() for r in rows for a in r.actions)
    problems = Counter(x for r in rows for x in r.deficiencies())
    linked = actions["changed"] + actions["unchanged"]
    return {
        "sessions": len(rows),
        "violations": dict(problems),
        "session_issues": sum(bool(r.deficiencies()) for r in rows),
        "actions": dict(actions),
        "measured_changes": proportion(actions["changed"], linked),
        "no_recorded_actions": sum(not r.actions for r in rows),
    }


Role = Literal[
    "local_team",
    "adjudicators",
    "core_lab",
    "safety_board",
    "statistician",
    "steering_group",
    "coordinator",
]
Stage = Literal["historical", "silent", "reader", "pilot", "trial", "secondary_imaging"]


@dataclass(frozen=True)
class StageReview:
    stage: Stage
    ethics_determined: bool
    permissions: bool
    required_consent: bool
    local_linkage_only: bool
    model_frozen: bool
    manual_frozen: bool
    versions_recorded: bool
    ranges_documented: bool
    clinical_thresholds: bool
    staff_training: bool
    prospective_registration: bool
    site_authorisation: bool
    device_authorisation: bool
    stop_authority: bool
    role_separation: bool
    independent_retesting: bool
    revision: bool

    def missing_evidence(self) -> list[str]:
        items = [
            "ethics_determined",
            "permissions",
            "required_consent",
            "local_linkage_only",
        ]
        if self.stage in ("silent", "reader", "pilot", "trial"):
            items.extend(["model_frozen", "versions_recorded", "role_separation"])
            if self.revision:
                items.append("independent_retesting")
        if self.stage in ("pilot", "trial"):
            items.extend(
                [
                    "manual_frozen",
                    "ranges_documented",
                    "clinical_thresholds",
                    "staff_training",
                    "prospective_registration",
                    "site_authorisation",
                    "device_authorisation",
                    "stop_authority",
                ]
            )
        return [label for label in items if not getattr(self, label)]


@dataclass(frozen=True)
class Amendment:
    field: str
    at: int
    reason: str
    responsible: Role
    original_preserved: bool
    risk_change: bool
    independent_review: bool
    renewed_consent_required: bool
    renewed_consent: bool

    def issues(self) -> list[str]:
        items = []
        if not self.original_preserved:
            items.append("lost_history")
        if self.risk_change and not self.independent_review:
            items.append("risk_review")
        if self.renewed_consent_required and not self.renewed_consent:
            items.append("consent")
        return items


def amendments(rows: list[Amendment]) -> dict[str, Any]:
    chronology: dict[str, list[int]] = defaultdict(list)
    issues = Counter(label for item in rows for label in item.issues())
    for item in rows:
        chronology[item.field].append(item.at)
    unordered = sum(seq != sorted(set(seq)) for seq in chronology.values())
    return {
        "changes": len(rows),
        "fields": len(chronology),
        "unordered_histories": unordered,
        "roles": dict(Counter(r.responsible for r in rows)),
        "issues": dict(issues),
    }


def visit_inventory(rows: list[Person]) -> dict[str, Any]:
    output = {}
    for name in ("BL", "H24", "D7", "M1", "M3", "M6", "M12"):
        visits = [select(p, name) for p in rows]
        found = [v for v in visits if v]
        output[name] = {
            "schedule": schedule(name),
            "ascertained": proportion(len(found), len(rows)),
            "missing": len(rows) - len(found),
            "symptom_available": sum(
                v.primary is not None and v.primary.binocular() is not None
                for v in found
            ),
            "masking_disclosures": sum(v.masking_breach for v in found),
            "reasons": dict(
                Counter(v.missing_reason for v in found if v.missing_reason)
            ),
        }
    return output


@dataclass(frozen=True)
class AccessReview:
    role: Role
    allocation_visible: bool
    operative_record_visible: bool
    direct_linkage_visible: bool
    separate_access: bool
    vendor_control: bool

    def breaches(self) -> list[str]:
        flags = []
        if self.role in ("adjudicators", "core_lab") and (
            self.allocation_visible or self.operative_record_visible
        ):
            flags.append("masking")
        if self.role != "local_team" and self.direct_linkage_visible:
            flags.append("linkage")
        if self.role == "safety_board" and not self.separate_access:
            flags.append("unmasked_access_separation")
        if self.vendor_control:
            flags.append("analysis_control")
        return flags


def governance_review(
    stages: list[StageReview], access: list[AccessReview]
) -> dict[str, Any]:
    if len({s.stage for s in stages}) != len(stages):
        raise ValueError("Conflicting stage reviews")
    return {
        "missing_by_stage": {s.stage: s.missing_evidence() for s in stages},
        "role_breaches": dict(Counter(flag for a in access for flag in a.breaches())),
        "reviewed_roles": sorted({item.role for item in access}),
    }
