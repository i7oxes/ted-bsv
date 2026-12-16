from dataclasses import fields, is_dataclass
from types import UnionType
from typing import Any, Literal, get_args, get_origin

from .archive import annotations
from .comparisons import Challenge, ReaderPair, Replica, Silent
from .governance import AccessReview, Amendment, SessionAudit, StageReview
from .oversight import Incident, PilotCase, SiteYield, Surveillance
from .profiles import BaselineProfile
from .reconciliation import ReviewPair
from .records import Person, Screening
from .review_limits import IndependentReview
from .visits import ScreenLog

FORMS: dict[str, type[Any]] = {
    "screen": Screening,
    "profiles": BaselineProfile,
    "evidence": IndependentReview,
    "flow": ScreenLog,
    "develop": Person,
    "reconcile": Person,
    "trial": Person,
    "inventory": Person,
    "feasibility": Person,
    "pilot": PilotCase,
    "safety": Surveillance,
    "incidents": Incident,
    "yield": SiteYield,
    "paired": Replica,
    "challenge": Challenge,
    "silent": Silent,
    "readers": ReaderPair,
    "actions": SessionAudit,
    "judgments": ReviewPair,
    "stages": StageReview,
    "access": AccessReview,
    "amendments": Amendment,
}

UNITS = {
    "readings": "mm",
    "base": "mm",
    "target": "mm",
    "lower": "mm",
    "upper": "mm",
    "deviation": "site-defined ocular deviation scale",
    "distance": "m",
    "age": "years",
    "angles": "degrees",
    "day": "study day relative to allocation",
    "hour": "elapsed hours",
    "calendar": "integer study time, same origin across sites",
    "ascertained_to": "inclusive study day",
    "repeat_day": "study day",
    "duration": "days",
    "signed_distance_mm": "mm",
    "response_seconds": "seconds",
    "risk": "probability",
    "reduction": "mm",
    "observed_mm": "mm",
    "expected_mm": "mm",
    "amplitudes": "fixed nine-position order",
    "history": "prespecified numeric auxiliaries in a common order",
}


def field_spec(kind: Any, definitions: dict[str, Any]) -> dict[str, Any]:
    origin = get_origin(kind)
    parts = get_args(kind)
    if origin is UnionType:
        return {"anyOf": [field_spec(arg, definitions) for arg in parts]}
    if origin is Literal:
        return {"enum": list(parts)}
    if origin is tuple:
        if parts[-1] is Ellipsis:
            return {"type": "array", "items": field_spec(parts[0], definitions)}
        return {
            "type": "array",
            "prefixItems": [field_spec(t, definitions) for t in parts],
            "minItems": len(parts),
            "maxItems": len(parts),
        }
    if isinstance(kind, type) and is_dataclass(kind):
        name = kind.__name__
        if name not in definitions:
            definitions[name] = form_definition(kind, definitions)
        return {"$ref": f"#/$defs/{name}"}
    names = {
        str: "string",
        bool: "boolean",
        int: "integer",
        float: "number",
        type(None): "null",
    }
    if kind not in names:
        raise TypeError("Unsupported study field")
    return {"type": names[kind]}


def form_definition(kind: Any, definitions: dict[str, Any]) -> dict[str, Any]:
    from dataclasses import MISSING

    hints = annotations(kind)
    properties = {}
    required = []
    for item in fields(kind):
        spec = field_spec(hints[item.name], definitions)
        if item.default is MISSING:
            required.append(item.name)
        else:
            spec["default"] = item.default
        if item.name in UNITS:
            spec["description"] = UNITS[item.name]
        properties[item.name] = spec
    return {
        "type": "object",
        "additionalProperties": False,
        "required": required,
        "properties": properties,
    }


def form_schema(command: str) -> dict[str, Any]:
    definitions: dict[str, Any] = {}
    root = field_spec(FORMS[command], definitions)
    return {"title": FORMS[command].__name__, "$defs": definitions, **root}
