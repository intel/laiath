#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Post Testset Lint — PostToolUse Hook for Write/Edit/MultiEdit (F3a).

Feedback at write time for the same two S-591 gate_ready blockers that
`validation_status.py build` only surfaces at the end of a task: an
`unclassified` provenance.pid (`_classify_pid`) and an L7 `machine`/`run.cmd`
contradiction (`_machine_error`). Catching these when the testset is authored
(during `plan`'s design phase) is cheaper than discovering them after a full
validation run.

Trigger: PostToolUse, tool_name in (Write, Edit, MultiEdit), and
`tool_input.file_path` matches `.laiath/tasks/*/validation-testset.yaml`.

Reuses from `.laiath/scripts/validation_status.py` (inserted into
`sys.path`, as its own `common.*` imports require):
  - `_load_testset`
  - `_classify_pid`
  - `_machine_error`

Also reuses `validation_lint.lint_testset` (same `.laiath/scripts`
directory, a pure module with no filesystem/CLI of its own — see
`.laiath/scripts/validation_lint.py`) for the full S-591 §4 rule set
(G1-G3, B4, S1-S8, R1-R5, W1/W2), so authors get the same static
lint findings `validation_status.py lint/build` would report, but at
write time instead of at the end of the task.

It loops over `cases` the same way `cmd_build` does and collects:
  - a yaml parse error (`_load_testset` fails to parse the file)
  - `unclassified: <id> (<pid>)`
  - `<id>: <machine_error>`
  - every `lint_testset` error/warning, formatted `<rule_id> <case_id>:
    <msg>` (errors and warnings both surfaced; severity is not
    distinguished in the message — the hook is feedback, not a gate).
    If importing `validation_lint` fails for any reason, this source of
    findings is silently skipped (fail-open) rather than raising.

If there are findings, it emits `additionalContext` `post-testset-lint: warned
(lint-findings) - <first 5>. NEXT: fix them, then run validation_status.py lint <task>.` (cap 4000 B). Otherwise it is silent. It is read-only and never writes
validation-status.json.

On any exception (including a parse-error SystemExit from `_load_testset`)
it never blocks the tool call: findings are best-effort feedback, not a gate.

Hook input  (stdin JSON): { "tool_name": "Write"|"Edit"|"MultiEdit",
                            "tool_input": { "file_path": "..." } }
Hook output (stdout JSON, only when there are findings):
  { "hookSpecificOutput": { "hookEventName": "PostToolUse",
                            "additionalContext": "post-testset-lint: warned ..." } }
Silent = exit 0 with no output.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    elif hasattr(sys.stdout, "detach"):
        sys.stdout = _io.TextIOWrapper(
            sys.stdout.detach(), encoding="utf-8", errors="replace"
        )

HOOKS_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.normpath(os.path.join(HOOKS_DIR, "..", "..", ".laiath", "scripts"))

TESTSET_PATH_RE = re.compile(r"(?:^|/)\.laiath/tasks/[^/]+/validation-testset\.yaml$")


def _matches_testset_path(file_path: str) -> bool:
    norm = (file_path or "").replace("\\", "/")
    return bool(TESTSET_PATH_RE.search(norm))


def _collect_findings(task_dir: Path):
    """Returns (findings, parse_error) for the testset at `task_dir`.

    `_load_testset` prints and `sys.exit(2)`s on a yaml/OSError parse
    failure rather than raising, so that path is caught here as SystemExit
    and turned into a finding instead of propagating.
    """
    if SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, SCRIPTS_DIR)
    from validation_status import _classify_pid, _load_testset, _machine_error  # noqa: E402

    try:
        testset = _load_testset(task_dir)
    except SystemExit:
        return [f"yaml parse error: {task_dir / 'validation-testset.yaml'}"], True

    if testset is None:
        return [], False

    findings: list[str] = []

    if not isinstance(testset, dict):
        # Testset root is not a mapping (a YAML list/scalar root) -- report
        # the same G4 finding `validation_status.py` build/summary/run
        # surface, via `lint_testset` below, instead of crashing on the
        # `testset.get("cases")` call further down (fail-open: still never
        # raises even if the `validation_lint` import fails).
        try:
            from validation_lint import lint_testset  # noqa: E402
            lint_errors, _lint_warnings = lint_testset(testset)
            for rule_id, lint_cid, msg in lint_errors:
                findings.append(f"{rule_id} {lint_cid}: {msg}")
        except Exception:
            pass
        return findings, False

    for case in testset.get("cases") or []:
        cid = case.get("id", "")
        pid = (case.get("provenance") or {}).get("pid", "")
        bucket, _slug = _classify_pid(pid)
        if bucket == "unclassified":
            findings.append(f"unclassified: {cid} ({pid})")
        m_err = _machine_error(case, bucket)
        if m_err:
            findings.append(f"{cid}: {m_err}")

    try:
        from validation_lint import lint_testset  # noqa: E402
        lint_errors, lint_warnings = lint_testset(testset)
        for rule_id, lint_cid, msg in [*lint_errors, *lint_warnings]:
            findings.append(f"{rule_id} {lint_cid}: {msg}")
    except Exception:
        pass  # fail-open: lint findings are best-effort, never block on them

    return findings, False


def main() -> None:
    try:
        data = json.loads(sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read())
        if data.get("tool_name") not in ("Write", "Edit", "MultiEdit"):
            sys.exit(0)

        file_path = (data.get("tool_input") or {}).get("file_path") or ""
        if not _matches_testset_path(file_path):
            sys.exit(0)

        task_dir = Path(file_path).resolve().parent
        findings, _parse_error = _collect_findings(task_dir)

        if findings:
            first = "; ".join(findings[:5])
            msg = (
                "post-testset-lint: warned (lint-findings) - " + first + ". "
                "NEXT: fix them, then run validation_status.py lint <task>."
            )
            if len(msg.encode("utf-8")) > 4000:
                msg = msg.encode("utf-8")[:3900].decode("utf-8", "ignore") + (
                    " ... NEXT: fix them, then run validation_status.py lint <task>."
                )
            print(json.dumps({
                "hookSpecificOutput": {
                    "hookEventName": "PostToolUse",
                    "additionalContext": msg,
                }
            }, ensure_ascii=False))
        sys.exit(0)
    except SystemExit:
        raise
    except Exception:
        sys.exit(0)  # read-only feedback hook: never block, never crash the tool call


if __name__ == "__main__":
    main()
