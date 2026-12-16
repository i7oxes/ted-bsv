import argparse
import json
import logging
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import package_versions
from .archive import Settings, load_settings, read_records, sha256, write_json
from .capacity import Design, planning_table
from .comparisons import challenge_report, phantom, reader_report, silent_report
from .forms import FORMS, form_schema
from .governance import amendments, governance_review, session_audit, visit_inventory
from .lockbook import PriorUse
from .oversight import capacity_review, incident_audit, pilot, safety_summary
from .parallel import Workers, development_group
from .predictors import feasibility
from .profiles import profiles
from .reconciliation import adjudication_audit, reconcile
from .records import Person, verify_cohort
from .review_limits import stage_evidence
from .table6 import DESIGN, planning_input
from .trial import trial_analysis
from .validation import validation_study
from .visits import exclusions, screening_flow


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        prog="ted_bsv", description="TED-BSV offline study analysis"
    )
    commands = cli.add_subparsers(dest="command", required=True)
    schema = commands.add_parser(
        "form", help="Inspect the record contract for one analysis"
    )
    schema.add_argument("name", choices=sorted(FORMS))
    schema.add_argument("--output", type=Path)
    for name in ("capacity", *FORMS):
        command = commands.add_parser(name)
        if name != "capacity":
            command.add_argument("input", type=Path)
            command.add_argument(
                "--config", type=Path, default=DESIGN / "analysis.yaml"
            )
            command.add_argument(
                "--set", action="append", default=[], metavar="FIELD=VALUE"
            )
        command.add_argument("--output", type=Path)
        if name == "capacity":
            source = command.add_mutually_exclusive_group()
            source.add_argument(
                "--protocol",
                type=Path,
                help="Extract and verify Table 6 from the original protocol PDF",
            )
            source.add_argument(
                "--scenarios",
                type=Path,
                help="Use a separate planning CSV for sensitivity analysis",
            )
            command.add_argument("--centres", type=int, default=12)
            command.add_argument("--per-month", type=int, default=2)
            command.add_argument("--months", type=int, default=32)
        if name == "evidence":
            for label in ("develop", "paired", "silent", "readers"):
                command.add_argument("--" + label, type=Path, required=True)
        if name == "trial":
            command.add_argument("--sensitivity", action="store_true")
        if name == "develop":
            command.add_argument("--previous", type=Path)
            command.add_argument("--states", type=Path, required=True)
        if name == "yield":
            command.add_argument("--target", type=int, required=True)
            command.add_argument("--assessable", type=int, required=True)
        if name in ("access", "stages"):
            command.add_argument("--paired-file", type=Path, required=True)
    return cli


def locked_audit(rows: list[Person]) -> dict[str, Any]:
    report = reconcile(rows)
    if report["affected"]:
        raise ArithmeticError("Visit or outcome review disagreement")
    return report


def analyse_records(
    args: argparse.Namespace, rows: list[Any], settings: Settings
) -> Any:
    name = args.command
    cfg = settings.engineering
    if name == "profiles":
        return profiles(rows)
    if name == "evidence":
        if len(rows) != 1:
            raise ValueError("Expected one independent review")
        source = {}
        for label in ("develop", "paired", "silent", "readers"):
            report = json.loads(getattr(args, label).read_text(encoding="utf-8"))
            if report["study"] != label:
                raise ValueError("Evidence type does not match input")
            source[label] = report["results"]
        return stage_evidence(
            rows[0],
            source["develop"]["study"],
            source["paired"],
            source["silent"],
            source["readers"],
        )
    if name == "screen":
        reasons = [exclusions(row) for row in rows]
        return {
            "assessed": len(rows),
            "eligible": sum(not r for r in reasons),
            "exclusion_reasons": dict(Counter(x for group in reasons for x in group)),
        }
    if name == "flow":
        return screening_flow(rows)
    if name == "feasibility":
        verify_cohort(rows, "historical")
        return feasibility(rows)
    if name == "inventory":
        verify_cohort(rows, rows[0].study)
        return visit_inventory(rows)
    if name == "reconcile":
        return reconcile(rows)
    if name == "develop":
        audit = locked_audit(rows)
        return {
            "review": audit,
            "study": validation_study(
                rows,
                settings,
                args.states,
                read_records(args.previous, PriorUse) if args.previous else None,
            ),
        }
    if name == "trial":
        audit = locked_audit(rows)
        return {
            "review": audit,
            "analysis": trial_analysis(rows, settings, args.sensitivity),
        }
    if name == "pilot":
        return pilot(rows, settings)
    if name == "safety":
        return safety_summary(rows)
    if name == "incidents":
        return incident_audit(rows)
    if name == "yield":
        return capacity_review(rows, args.target, args.assessable)
    if name == "paired":
        return phantom(rows, cfg)
    if name == "silent":
        return silent_report(rows, cfg)
    if name == "readers":
        return reader_report(rows, cfg)
    if name == "challenge":
        return challenge_report(rows)
    if name == "actions":
        return session_audit(rows)
    if name == "judgments":
        return adjudication_audit(rows)
    if name == "amendments":
        return amendments(rows)
    if name == "stages":
        return governance_review(rows, read_records(args.paired_file, FORMS["access"]))
    if name == "access":
        return governance_review(read_records(args.paired_file, FORMS["stages"]), rows)
    raise ValueError("Invalid study command")


def execute(args: argparse.Namespace) -> dict[str, Any]:
    if args.command == "form":
        return form_schema(args.name)
    inputs = {
        name: sha256(path)
        for name in (
            "input",
            "config",
            "scenarios",
            "protocol",
            "paired_file",
            "previous",
            "develop",
            "paired",
            "silent",
            "readers",
        )
        if (path := getattr(args, name, None)) is not None
    }
    if args.command == "capacity":
        source = planning_input(args.scenarios, args.protocol)
        inputs["scenarios"] = source.provenance["csv_sha256"]
        design = Design(
            centres=args.centres, monthly_rate=args.per_month, horizon=args.months
        )
        return {
            "inputs": inputs,
            "planning_source": source.provenance,
            "protocol_design": design == Design()
            and source.provenance["kind"] == "planning_assumptions",
            **planning_table(source.scenarios, design),
        }
    settings = load_settings(args.config, args.set)
    Workers.current().agree(json.dumps([inputs, asdict(settings)], sort_keys=True))
    rows = read_records(args.input, FORMS[args.command])
    analysis = analyse_records(args, rows, settings)
    return {
        "study": args.command,
        "versions": package_versions(),
        "inputs": inputs,
        "settings": asdict(settings),
        "records": len(rows),
        "results": analysis,
    }


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.output and args.output.exists():
        raise FileExistsError("Choose a new analysis file")
    with development_group(args.command == "develop") as workers:
        report = execute(args)
        if not workers.leader:
            return
    if args.output:
        write_json(args.output, report)
        logging.info("Analysis saved")
    else:
        logging.info("%s", json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
