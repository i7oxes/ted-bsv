import json
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from .archive import sha256
from .capacity import Design, Scenario, enrolment, read_scenarios

DESIGN = Path("code/design")
PUBLISHED_CSV = DESIGN / "planning.csv"
SOURCE = DESIGN / "table6.json"
PRINTED_FIELDS = ("event", "reduction", "total", "months")


@dataclass(frozen=True)
class PrintedRow:
    parameters: Scenario
    published: tuple[int, ...]


@dataclass(frozen=True)
class PlanningInput:
    scenarios: list[Scenario]
    provenance: dict[str, Any]


def paper_rows(layout: str, labels: str) -> list[PrintedRow]:
    lines = [" ".join(line.split()) for line in layout.replace("−", "-").splitlines()]
    headers = [
        i
        for i, line in enumerate(lines)
        if line.startswith("Scenario Risks")
        and line.endswith("Event Reduction Total Months")
    ]
    if len(headers) != 1:
        raise ValueError("Expected a single Table 6 heading")
    names = {}
    for line in labels.splitlines():
        match = re.match(r"^([A-Za-z][A-Za-z -]+?)\s+\d+\s*,\s*\d+\s+", line.strip())
        if match:
            name = " ".join(match[1].split())
            names[name.replace(" ", "")] = name
    rows = []
    for line in lines[headers[0] + 1 :]:
        compact = line.replace(" ", "")
        if compact.startswith("Risksarelistedin"):
            break
        if not line:
            continue
        match = re.fullmatch(
            r"([A-Za-z -]+?) (\d+)\s*,\s*(\d+) (\d+(?:\.\d+)?)\s*/\s*"
            r"(\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?) ((?:[\d,]+ ){3}[\d,]+)",
            line,
        )
        if not match or match[1].replace(" ", "") not in names:
            raise ValueError("Ambiguous or incomplete Table 6 row")
        name = names[match[1].replace(" ", "")]
        parameters = Scenario(
            name,
            float(Decimal(match[2]) / 100),
            float(Decimal(match[3]) / 100),
            float(match[4]),
            float(match[5]),
            float(match[6]),
        )
        columns = tuple(int(x.replace(",", "")) for x in match[7].split())
        rows.append(PrintedRow(parameters, columns))
    else:
        raise ValueError("Table 6 footnote missing")
    if not rows or len({r.parameters.scenario for r in rows}) != len(rows):
        raise ValueError("Empty table or repeated planning scenario")
    return rows


def read_protocol(path: Path, metadata: dict[str, Any]) -> list[PrintedRow]:
    if sha256(path) != metadata["document_sha256"]:
        raise ValueError(
            "The PDF does not match the registered TED-BSV protocol version"
        )
    document = PdfReader(path)
    if not document.metadata or document.metadata.title != metadata["title"]:
        raise ValueError("Protocol title mismatch")
    page = document.pages[metadata["page"] - 1]
    rows = paper_rows(page.extract_text(extraction_mode="layout"), page.extract_text())
    if len(rows) != metadata["rows"]:
        raise ValueError("Missing Table 6 scenarios")
    return rows


def check_published(rows: list[PrintedRow]) -> dict[str, Any]:
    discrepancies = []
    for row in rows:
        result = enrolment(row.parameters, Design())
        for field, expected in zip(PRINTED_FIELDS, row.published, strict=True):
            if result[field] != expected:
                discrepancies.append(f"{row.parameters.scenario} {field}")
    if discrepancies:
        raise ArithmeticError(
            "Planning results disagree with the protocol in " + ", ".join(discrepancies)
        )
    return {
        "status": "PASS",
        "design": "protocol",
        "rows": len(rows),
        "outputs_compared": len(rows) * len(PRINTED_FIELDS),
    }


def planning_input(csv_path: Path | None, protocol: Path | None) -> PlanningInput:
    if csv_path is not None and protocol is not None:
        raise ValueError("Select one planning source")
    if csv_path is not None and csv_path.resolve() != PUBLISHED_CSV.resolve():
        return PlanningInput(
            read_scenarios(csv_path),
            {
                "kind": "user_scenarios",
                "participant_level": False,
                "csv_sha256": sha256(csv_path),
            },
        )
    metadata = json.loads(SOURCE.read_text(encoding="utf-8"))
    if sha256(PUBLISHED_CSV) != metadata["csv_sha256"]:
        raise ValueError("The registered Table 6 inputs have changed")
    cached = read_scenarios(PUBLISHED_CSV)
    if len(cached) != metadata["rows"]:
        raise ValueError("Incomplete registered planning inputs")
    if protocol is None:
        return PlanningInput(
            cached,
            {
                **metadata,
                "read_from": "verified_csv",
                "pdf_review": {"status": "NOT_RUN"},
            },
        )
    rows = read_protocol(protocol, metadata)
    parameters = [r.parameters for r in rows]
    if parameters != cached:
        raise ValueError("The extracted parameters differ from the registered CSV")
    checks = check_published(rows)
    return PlanningInput(
        parameters,
        {
            **metadata,
            "read_from": "protocol_pdf",
            "pdf_review": {
                **checks,
                "inputs_compared": len(rows) * (len(Scenario.__annotations__) - 1),
            },
        },
    )
