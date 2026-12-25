#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Validate `docs/features/feature-registry.yaml` against its JSON schema.

This is the Phase-1 author-facing fast-feedback validator. This script only enforces schema shape (the R1-R5 semantic checks of
the retired Rust Doctor collector are no longer run).

Exit codes:
    0 -- registry is schema-valid.
    1 -- registry has one or more schema violations.
    2 -- the registry file is missing / unreadable / unparseable,
         the schema is missing / unreadable / unparseable, or a
         required Python module is not installed.

CLI:
    python validate_feature_registry.py                # human table
    python validate_feature_registry.py --json         # JSON to stdout
    python validate_feature_registry.py --check        # alias for default
    python validate_feature_registry.py --registry PATH --schema PATH

Project root is detected as `Path(__file__).resolve().parents[2]`
(script lives at `.laiath/scripts/`).

Note on dependencies (intentional deviation from the stdlib-only
convention used by `audit_release_notes_deps.py`): YAML and JSON Schema
draft 2020-12 validation are NOT in the Python stdlib. We deliberately
depend on `pyyaml` and `jsonschema` rather than vendor a partial YAML
parser, because the registry MUST round-trip cleanly with the same YAML
shape humans hand-edit. If either dependency is missing we print a
one-line `pip install` hint and exit 2.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = REPO_ROOT / "docs" / "features" / "feature-registry.yaml"
DEFAULT_SCHEMA = REPO_ROOT / "docs" / "features" / "feature-registry.schema.json"


def _die(msg: str, code: int = 2) -> None:
    print(f"validate_feature_registry: {msg}", file=sys.stderr)
    sys.exit(code)


def _import_yaml() -> Any:
    try:
        import yaml  # type: ignore
    except ImportError:
        _die(
            "pyyaml is required. Install with: "
            "pip install pyyaml"
        )
    return yaml


def _import_jsonschema() -> Any:
    try:
        import jsonschema  # type: ignore
    except ImportError:
        _die(
            "jsonschema is required. Install with: "
            "pip install jsonschema"
        )
    return jsonschema


def _load_registry(path: Path) -> Any:
    if not path.is_file():
        _die(f"registry not found: {path}")
    yaml = _import_yaml()
    try:
        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except yaml.YAMLError as e:
        _die(f"YAML parse error in {path}: {e}")
    except OSError as e:
        _die(f"read error on {path}: {e}")


def _load_schema(path: Path) -> dict[str, Any]:
    if not path.is_file():
        _die(f"schema not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        _die(f"schema JSON parse error in {path}: line {e.lineno} col {e.colno}: {e.msg}")
    except OSError as e:
        _die(f"read error on {path}: {e}")
    return {}  # unreachable


def _collect_errors(registry: Any, schema: dict[str, Any]) -> list[dict[str, Any]]:
    jsonschema = _import_jsonschema()
    # Draft 2020-12 is the schema dialect we authored against.
    Validator = jsonschema.Draft202012Validator
    try:
        Validator.check_schema(schema)
    except jsonschema.SchemaError as e:
        _die(f"schema itself is invalid: {e.message}")
    validator = Validator(schema)
    errors = []
    for err in validator.iter_errors(registry):
        path = "/".join(str(p) for p in err.absolute_path) or "<root>"
        errors.append(
            {
                "path": path,
                "message": err.message,
                "validator": err.validator,
                "schema_path": "/".join(str(p) for p in err.absolute_schema_path),
            }
        )
    return errors


def _summarize_registry(registry: Any) -> dict[str, Any]:
    if not isinstance(registry, dict):
        return {"row_count": 0, "by_category": {}, "by_audit_status": {}}
    features = registry.get("features", []) or []
    by_cat: dict[str, int] = {}
    by_audit: dict[str, int] = {}
    for row in features:
        if not isinstance(row, dict):
            continue
        cat = row.get("category", "?")
        by_cat[cat] = by_cat.get(cat, 0) + 1
        st = row.get("audit_status", "?")
        by_audit[st] = by_audit.get(st, 0) + 1
    return {
        "row_count": len(features),
        "by_category": by_cat,
        "by_audit_status": by_audit,
    }


def _format_table(errors: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    lines = []
    lines.append(f"Rows: {summary['row_count']}")
    if summary["by_category"]:
        cat_str = ", ".join(f"{k}={v}" for k, v in sorted(summary["by_category"].items()))
        lines.append(f"  by category: {cat_str}")
    if summary["by_audit_status"]:
        st_str = ", ".join(f"{k}={v}" for k, v in sorted(summary["by_audit_status"].items()))
        lines.append(f"  by audit_status: {st_str}")
    lines.append("")
    if not errors:
        lines.append("PASS: registry conforms to schema.")
        return "\n".join(lines)
    lines.append(f"FAIL: {len(errors)} schema violation(s).")
    lines.append("")
    headers = ["#", "Path", "Validator", "Message"]
    widths = [3, 40, 16, 80]
    fmt = lambda cols: "  ".join(c[:widths[i]].ljust(widths[i]) for i, c in enumerate(cols))
    lines.append(fmt(headers))
    lines.append(fmt(["-" * w for w in widths]))
    for idx, err in enumerate(errors, 1):
        lines.append(fmt([str(idx), err["path"], err["validator"], err["message"]]))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--registry",
        default=str(DEFAULT_REGISTRY),
        help="path to feature-registry.yaml",
    )
    parser.add_argument(
        "--schema",
        default=str(DEFAULT_SCHEMA),
        help="path to feature-registry.schema.json",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit JSON to stdout instead of human-readable table",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="alias for default behavior (validate and exit non-zero on errors)",
    )
    args = parser.parse_args()

    registry = _load_registry(Path(args.registry))
    schema = _load_schema(Path(args.schema))
    errors = _collect_errors(registry, schema)
    summary = _summarize_registry(registry)

    if args.json:
        print(
            json.dumps(
                {
                    "summary": summary,
                    "errors": errors,
                    "pass": not errors,
                },
                indent=2,
            )
        )
    else:
        print(_format_table(errors, summary))

    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
