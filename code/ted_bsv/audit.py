import argparse
import ast
import json
import logging
import re
import tokenize
from collections import defaultdict
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

from .archive import sha256, write_json

MANIFEST = Path("integrity_manifest.json")
CLAIMS = Path("claim_to_code.json")
VERIFICATION = Path("verification_report.json")
PACKAGE = Path("code/ted_bsv")
CHECKS = Path("code/checks")
EXCLUDED = {
    ".git",
    ".venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "build",
    "dist",
}


def inventory() -> list[Path]:
    records = []
    for path in sorted(Path(".").rglob("*")):
        if EXCLUDED.intersection(path.parts) or any(
            p.endswith(".egg-info") for p in path.parts
        ):
            continue
        if path.is_symlink():
            raise ValueError("Symbolic link in release tree")
        if path.is_file() and path != MANIFEST:
            records.append(path)
    return records


@dataclass(frozen=True)
class Source:
    path: Path
    content: str
    tree: ast.Module

    @classmethod
    def read(cls, path: Path) -> "Source":
        text = path.read_text(encoding="utf-8")
        return cls(path, text, ast.parse(text))

    def definitions(self) -> dict[str, int]:
        locations = {}
        for node in self.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                locations[node.name] = node.lineno
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, ast.FunctionDef):
                        locations[f"{node.name}.{child.name}"] = child.lineno
        return locations

    def dependencies(self) -> set[str]:
        imported = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    imported.add(node.module or "__init__")
                elif node.module and node.module.startswith("ted_bsv."):
                    imported.add(node.module.partition(".")[2])
        return imported

    def statement_lines(self) -> set[int]:
        skip = {
            tokenize.COMMENT,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.ENDMARKER,
        }
        tokens = tokenize.generate_tokens(StringIO(self.content).readline)
        return {
            token.start[0]
            for token in tokens
            if token.type not in skip and re.search(r"\w", token.string)
        }

    def problems(self) -> list[str]:
        errors = []
        for token in tokenize.generate_tokens(StringIO(self.content).readline):
            if token.type == tokenize.COMMENT:
                errors.append(f"comment at {token.start[0]}")
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Pass) or (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and node.value.value is Ellipsis
            ):
                errors.append(f"empty body at {node.lineno}")
            if (
                isinstance(node, ast.Raise)
                and isinstance(node.exc, ast.Name)
                and node.exc.id == "NotImplementedError"
            ):
                errors.append(f"unimplemented at {node.lineno}")
            if (
                isinstance(node, (ast.If, ast.While))
                and isinstance(node.test, ast.Constant)
                and not node.test.value
            ):
                errors.append(f"unreachable block at {node.lineno}")
        return errors


def duplicate_bodies(files: list[Source]) -> list[list[str]]:
    signatures: dict[str, list[str]] = defaultdict(list)
    for source in files:
        for element in ast.walk(source.tree):
            if isinstance(element, ast.FunctionDef):
                sig = ast.dump(
                    ast.Module(body=element.body, type_ignores=[]),
                    include_attributes=False,
                )
                signatures[sig].append(f"{source.path}:{element.lineno}")
    return [names for names in signatures.values() if len(names) > 1]


def repeated_blocks(files: list[Source], width: int = 10) -> list[list[str]]:
    origins: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for file in files:
        lines = file.content.splitlines()
        indices = sorted(file.statement_lines())
        for start in range(len(indices) - width + 1):
            selection = indices[start : start + width]
            text = tuple(lines[i - 1].strip() for i in selection)
            origins[text].append(f"{file.path}:{selection[0]}")
    return [positions for positions in origins.values() if len(positions) > 1]


def reachability(files: list[Source]) -> list[str]:
    modules = {s.path.stem: s for s in files if s.path.parent == PACKAGE}
    roots = {"__main__", "audit"}
    reached = set()
    while roots:
        name = roots.pop()
        if name in modules and name not in reached:
            reached.add(name)
            roots.update(modules[name].dependencies() - reached)
    return sorted(set(modules) - reached)


def resolve_claims(sources: list[Source]) -> dict[str, Any]:
    data = json.loads(CLAIMS.read_text(encoding="utf-8"))
    symbols = {str(source.path): source.definitions() for source in sources}
    identifiers = set()
    unresolved = []
    references = 0
    for claim in data["claims"]:
        label = claim["id"]
        if label in identifiers:
            raise ValueError("Repeated protocol reference")
        identifiers.add(label)
        if not claim["location"] or not claim["claim"] or not claim["implementation"]:
            unresolved.append(label)
        for group in ("implementation", "tests"):
            for reference in claim[group]:
                path = reference["file"]
                for name in reference["symbols"]:
                    references += 1
                    if name not in symbols.get(path, {}):
                        unresolved.append(f"{label} {path} {name}")
    return {
        "claims": len(identifiers),
        "symbol_references": references,
        "unresolved": unresolved,
    }


def content_scan(paths: list[Path]) -> dict[str, Any]:
    findings: dict[str, list[str]] = defaultdict(list)
    disallowed_suffixes = {
        ".pt",
        ".safetensors",
        ".jsonl",
        ".log",
        ".pyc",
        ".pem",
        ".p12",
        ".env",
    }
    patterns = {
        "email": r"[\w.-]+@[\w.-]+\.[a-zA-Z]{2,}",
        "host_path": r"(?:^|[\s\"'=])(?:/(?:Users|home|private|tmp|var|opt|mnt|usr)/|[a-zA-Z]:\\)",
        "credential": r"(?i)(?:password|api[_-]?key|access[_-]?token|secret)\s*[:=]\s*[\"']?[a-zA-Z0-9_-]{8,}",
        "private_material": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    }
    for path in paths:
        if path.suffix in disallowed_suffixes or path.name.startswith(".DS_"):
            findings["unexpected_asset"].append(str(path))
            continue
        if path.suffix.lower() == ".md" and path != Path("README.md"):
            findings["additional_document"].append(str(path))
        if {".github", "workflows"} & set(path.parts):
            findings["workflow"].append(str(path))
        if path.suffix == ".py" and path.parts[0] != "code":
            findings["source_location"].append(str(path))
        content = path.read_text(encoding="utf-8")
        for name, pattern in patterns.items():
            if re.search(pattern, content, re.MULTILINE):
                findings[name].append(str(path))
        if path != Path("dataset_urls.txt") and re.search(r"https?://[^\s]+", content):
            findings["external_url"].append(str(path))
    return dict(findings)


def inspect_tree() -> dict[str, Any]:
    paths = inventory()
    sources = [Source.read(p) for p in paths if p.suffix == ".py"]
    errors = {str(s.path): notes for s in sources if (notes := s.problems())}
    counts = {}
    for folder in (PACKAGE, CHECKS):
        selected = [s for s in sources if s.path.parent == folder]
        counts[str(folder)] = {
            "files": len(selected),
            "lines_with_identifiers_or_values": sum(
                len(s.statement_lines()) for s in selected
            ),
            "nonempty_lines": sum(
                sum(bool(line.strip()) for line in s.content.splitlines())
                for s in selected
            ),
        }
    review = resolve_claims(sources)
    findings = {
        "implementation": errors,
        "unreferenced_modules": reachability(sources),
        "duplicate_function_bodies": duplicate_bodies(sources),
        "repeated_ten_line_blocks": repeated_blocks(sources),
        "source_and_privacy_patterns": content_scan(paths),
        "broken_mappings": review["unresolved"],
    }
    urls = Path("dataset_urls.txt").read_text(encoding="utf-8").splitlines()
    if urls:
        findings["links_requiring_source_review"] = len(urls)
    return {
        "status": "FAIL" if any(findings.values()) else "PASS",
        "counts": counts,
        "mapping": review,
        "issues": findings,
        "dataset_links": len(urls),
    }


def seal() -> dict[str, Any]:
    mapping = json.loads(CLAIMS.read_text(encoding="utf-8"))
    results = json.loads(VERIFICATION.read_text(encoding="utf-8"))
    review = inspect_tree()
    if review["status"] != "PASS":
        return review
    entries = []
    for path in inventory():
        entries.append(
            {
                "path": path.as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    manifest = {
        "title": mapping["context"]["title"],
        "source_sha256": mapping["context"]["source_sha256"],
        "verification": results["status"],
        "scope": "Relative files excluding this inventory and local build caches",
        "algorithm": "SHA-256",
        "files": entries,
        "review": review,
    }
    write_json(MANIFEST, manifest)
    return check_manifest()


def check_manifest() -> dict[str, Any]:
    stored = json.loads(MANIFEST.read_text(encoding="utf-8"))
    known = {row["path"]: row for row in stored["files"]}
    files = inventory()
    current = {p.as_posix() for p in files}
    modified = []
    for path in files:
        item = known.get(path.as_posix())
        if item is None:
            continue
        if item["sha256"] != sha256(path) or item["bytes"] != path.stat().st_size:
            modified.append(path.as_posix())
    missing = sorted(known.keys() - current)
    extra = sorted(current - known.keys())
    valid = not (modified or missing or extra) and len(known) == len(stored["files"])
    return {
        "status": "PASS" if valid else "FAIL",
        "checked": len(files),
        "modified": modified,
        "missing": missing,
        "unexpected": extra,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check protocol references and release integrity"
    )
    parser.add_argument("action", choices=("check", "seal", "scan"))
    args = parser.parse_args()
    functions = {"check": check_manifest, "seal": seal, "scan": inspect_tree}
    result = functions[args.action]()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info("%s", json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
