#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Audit upstream dependencies of the `/laiath:release-notes` skill.

Reads the embedded JSON manifest block from
`docs/harness/release-notes-skill-deps.md` (delimited by the
literal HTML comments `<!-- DEPS-MANIFEST-START -->` and
`<!-- DEPS-MANIFEST-END -->`) and runs each row's declared checks against
the actual repo state.

Exit codes:
    0 -- all checks PASS (or SKIP); no FAILs.
    1 -- at least one check FAILed.
    2 -- manifest itself is malformed (missing, unparseable, markers absent).

CLI:
    python audit_release_notes_deps.py            # human-readable table
    python audit_release_notes_deps.py --json     # JSON object to stdout
    python audit_release_notes_deps.py --manifest <path>

Project root is detected as `Path(__file__).resolve().parents[2]`
(script lives at `.laiath/scripts/`). All manifest paths are
repo-root-relative.

Stdlib only -- Python 3.10+.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "docs" / "harness" / "release-notes-skill-deps.md"
START_MARKER = "<!-- DEPS-MANIFEST-START -->"
END_MARKER = "<!-- DEPS-MANIFEST-END -->"


def _die(msg: str, code: int = 2) -> None:
    print(f"audit_release_notes_deps: {msg}", file=sys.stderr)
    sys.exit(code)


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        _die(f"manifest not found: {path}")
    text = path.read_text(encoding="utf-8")
    if START_MARKER not in text:
        _die(f"manifest start marker missing in {path}: {START_MARKER!r}")
    if END_MARKER not in text:
        _die(f"manifest end marker missing in {path}: {END_MARKER!r}")
    # Use the LAST occurrence of each marker so that any backticked
    # references to the markers earlier in the doc body don't shadow the
    # real block (the canonical block is always the final pair).
    start_idx = text.rfind(START_MARKER) + len(START_MARKER)
    end_idx = text.rfind(END_MARKER)
    if end_idx <= start_idx:
        _die(f"manifest end marker before start marker in {path}")
    between = text[start_idx:end_idx]
    # Strip a fenced ```json ... ``` if present.
    m = re.search(r"```json\s*(.*?)```", between, re.DOTALL)
    if m:
        between = m.group(1)
    between = between.strip()
    try:
        return json.loads(between)
    except json.JSONDecodeError as e:
        _die(f"manifest JSON parse error in {path}: line {e.lineno} col {e.colno}: {e.msg}")
    return {}  # unreachable


def _resolve_json_path(data: Any, dotted: str) -> tuple[bool, str]:
    cur = data
    for seg in dotted.split("."):
        if isinstance(cur, list):
            try:
                idx = int(seg)
            except ValueError:
                return False, f"non-integer segment {seg!r} into list"
            if idx < 0 or idx >= len(cur):
                return False, f"list index {idx} out of range"
            cur = cur[idx]
        elif isinstance(cur, dict):
            if seg not in cur:
                return False, f"key {seg!r} not present"
            cur = cur[seg]
        else:
            return False, f"cannot descend into {type(cur).__name__} at segment {seg!r}"
    return True, "ok"


def _run_check(check: dict[str, Any], target_override: str | None = None) -> tuple[str, str]:
    """Return (status, message). status in {PASS, FAIL}."""
    ctype = check.get("type")
    path_str = target_override if target_override is not None else check.get("path", "")
    if not ctype:
        return "FAIL", f"missing check type"
    full = REPO_ROOT / path_str

    if ctype == "file_exists":
        if full.is_file():
            return "PASS", f"file_exists: {path_str}"
        return "FAIL", f"File not found: {path_str}"

    if ctype == "contains_literal":
        text = check.get("text", "")
        if not full.is_file():
            return "FAIL", f"File not found: {path_str}"
        try:
            content = full.read_bytes()
        except OSError as e:
            return "FAIL", f"read error on {path_str}: {e}"
        if text.encode("utf-8") in content:
            return "PASS", f"contains_literal: {text[:60]}"
        return "FAIL", f"Literal not found in {path_str}: {text[:60]}..."

    if ctype == "contains_regex":
        pattern = check.get("pattern", "")
        if not full.is_file():
            return "FAIL", f"File not found: {path_str}"
        try:
            content = full.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            return "FAIL", f"read error on {path_str}: {e}"
        try:
            if re.search(pattern, content, re.MULTILINE):
                return "PASS", f"contains_regex: {pattern[:60]}"
            return "FAIL", f"Regex {pattern!r} did not match in {path_str}"
        except re.error as e:
            return "FAIL", f"regex compile error: {e}"

    if ctype == "json_has_path":
        jpath = check.get("json_path", "")
        if not full.is_file():
            return "FAIL", f"File not found: {path_str}"
        try:
            data = json.loads(full.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            return "FAIL", f"JSON load error on {path_str}: {e}"
        ok, msg = _resolve_json_path(data, jpath)
        if ok:
            return "PASS", f"json_has_path: {jpath}"
        return "FAIL", f"JSON path {jpath} missing in {path_str}: {msg}"

    return "FAIL", f"unknown check type: {ctype}"


def _evaluate_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    runtime = bool(row.get("runtime", False))
    sample_path = row.get("sample_path")
    checks = row.get("checks", [])
    results = []
    for check in checks:
        target_override = None
        if runtime:
            if not sample_path:
                results.append(
                    {
                        "row_id": row.get("id", "?"),
                        "path": row.get("path", "?"),
                        "status": "SKIP",
                        "message": "runtime input -- no sample_path declared",
                        "check_type": check.get("type", "?"),
                    }
                )
                continue
            sample_full = REPO_ROOT / sample_path
            if not sample_full.exists():
                results.append(
                    {
                        "row_id": row.get("id", "?"),
                        "path": row.get("path", "?"),
                        "status": "SKIP",
                        "message": f"runtime input -- sample not present at {sample_path}",
                        "check_type": check.get("type", "?"),
                    }
                )
                continue
            target_override = sample_path
        status, message = _run_check(check, target_override=target_override)
        results.append(
            {
                "row_id": row.get("id", "?"),
                "path": row.get("path", "?") if target_override is None else target_override,
                "status": status,
                "message": message,
                "check_type": check.get("type", "?"),
            }
        )
    return results


def _format_table(rows: list[dict[str, Any]]) -> str:
    headers = ["ID", "Category", "Path", "Check", "Status", "Message"]
    widths = [len(h) for h in headers]
    for r in rows:
        widths[0] = max(widths[0], len(str(r["row_id"])))
        widths[1] = max(widths[1], len(str(r["category"])))
        widths[2] = max(widths[2], len(str(r["path"])))
        widths[3] = max(widths[3], len(str(r["check_type"])))
        widths[4] = max(widths[4], len(str(r["status"])))
        widths[5] = max(widths[5], len(str(r["message"])))
    # Cap path + message widths to keep table readable.
    widths[2] = min(widths[2], 60)
    widths[5] = min(widths[5], 80)

    def _fmt(cols: list[str]) -> str:
        return "  ".join(c[: widths[i]].ljust(widths[i]) for i, c in enumerate(cols))

    out_lines = [_fmt(headers), _fmt(["-" * w for w in widths])]
    for r in rows:
        out_lines.append(
            _fmt(
                [
                    str(r["row_id"]),
                    str(r["category"]),
                    str(r["path"]),
                    str(r["check_type"]),
                    str(r["status"]),
                    str(r["message"]),
                ]
            )
        )
    return "\n".join(out_lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", action="store_true", help="emit JSON to stdout instead of table")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="path to manifest doc")
    args = parser.parse_args()

    manifest = _load_manifest(Path(args.manifest))
    categories = manifest.get("categories", [])
    all_rows: list[dict[str, Any]] = []
    for cat in categories:
        cname = cat.get("name", "?")
        for row in cat.get("rows", []):
            for result in _evaluate_row(row):
                result["category"] = cname
                all_rows.append(result)

    n_pass = sum(1 for r in all_rows if r["status"] == "PASS")
    n_fail = sum(1 for r in all_rows if r["status"] == "FAIL")
    n_skip = sum(1 for r in all_rows if r["status"] == "SKIP")
    n_total = len(all_rows)
    summary = {"total": n_total, "pass": n_pass, "fail": n_fail, "skip": n_skip}

    if args.json:
        print(json.dumps({"summary": summary, "rows": all_rows}, indent=2))
    else:
        print(_format_table(all_rows))
        print()
        print(f"Total: {n_total} rows  -  {n_pass} pass  -  {n_fail} fail  -  {n_skip} skip")

    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
