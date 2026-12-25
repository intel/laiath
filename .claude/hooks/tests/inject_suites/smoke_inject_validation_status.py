#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# HOOK-CHANGE-TRIAGE 2026-11-28: run_tests.py now discovers this script (moved from tests/ into inject_suites/ and renamed);
# failure was "none (new coverage)"; verdict: ADDED;
# evidence: the suite moved one directory deeper; action: test edited (paths re-anchored for inject_suites/ depth).
"""Smoke tests for inject-validation-status.py. Run directly; exits non-zero on failure."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent.parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _tmpscope  # noqa: E402,F401

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
HOOK = HERE / ".." / ".." / "inject-validation-status.py"
REPO_SCRIPTS_DIR = (HERE / ".." / ".." / ".." / ".." / ".laiath" / "scripts").resolve()
PY = os.environ.get("PYTHON", sys.executable)


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS: {msg}")


def _run(project_dir: Path) -> tuple[int, str]:
    payload = {"hook_event_name": "SessionStart", "source": "compact"}
    env = os.environ.copy()
    env["CLAUDE_PROJECT_DIR"] = str(project_dir)
    # The fixture project dir has no .laiath/scripts/common of its own —
    # point PYTHONPATH at the real repo's so `import common.paths` resolves.
    env["PYTHONPATH"] = str(REPO_SCRIPTS_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [PY, str(HOOK)],
        input=json.dumps(payload),
        capture_output=True, text=True, env=env, encoding="utf-8",
    )
    return proc.returncode, proc.stdout


def _make_project(task_status: dict | None) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="inject-vstatus-test-"))
    (tmp / ".laiath").mkdir()
    task_dir = tmp / ".laiath" / "tasks" / "x"
    task_dir.mkdir(parents=True)
    (tmp / ".laiath" / ".current-task").write_text(".laiath/tasks/x", encoding="utf-8")
    if task_status is not None:
        (task_dir / "validation-status.json").write_text(
            json.dumps(task_status), encoding="utf-8"
        )
    return tmp


def main() -> None:
    # Case 1: no current task at all -> silent.
    tmp = Path(tempfile.mkdtemp(prefix="inject-vstatus-test-notask-"))
    (tmp / ".laiath").mkdir()
    rc, out = _run(tmp)
    expect(rc == 0, "no-task: rc==0")
    expect(out.strip() == "", f"no-task: silent (got: {out!r})")

    # Case 2: current task set but no validation-status.json -> silent.
    tmp = _make_project(None)
    rc, out = _run(tmp)
    expect(rc == 0, "no-status: rc==0")
    expect(out.strip() == "", f"no-status: silent (got: {out!r})")

    # Case 3: status present, one stale case + one fresh PASS case + one
    # unclassified id -> only the non-fresh-PASS ids surface, <=15 lines.
    status = {
        "schema": "validation-status/v1",
        "task": "x",
        "generated_at": "2026-09-26T00:00:00Z",
        "head_commit": "abc123",
        "taxonomy": {
            "harness": {
                "harness/unit": [
                    {"id": "V01", "state": "fresh", "last_outcome": "PASS"},
                    {"id": "V03", "state": "stale", "last_outcome": "PASS"},
                    {"id": "V04", "state": "not_run", "last_outcome": None},
                ]
            }
        },
        "unclassified_case_ids": ["V99"],
        "summary": {"total_cases": 4, "fresh": 1, "stale": 1, "not_run": 1, "gate_ready": False},
    }
    tmp = _make_project(status)
    rc, out = _run(tmp)
    expect(rc == 0, "with-status: rc==0")
    expect(out.strip() != "", "with-status: emits additionalContext")
    payload = json.loads(out)
    ctx = payload["hookSpecificOutput"]["additionalContext"]
    lines = ctx.splitlines()
    expect(len(lines) <= 15, f"with-status: <=15 lines (got {len(lines)}: {ctx!r})")
    expect("V01" not in ctx, f"with-status: fresh+PASS id V01 excluded (got: {ctx!r})")
    expect("V03: stale" in ctx, f"with-status: stale id V03 included (got: {ctx!r})")
    expect("V04: not_run" in ctx, f"with-status: not_run id V04 included (got: {ctx!r})")
    expect("V99: unclassified" in ctx, f"with-status: unclassified id V99 included (got: {ctx!r})")
    expect("gate_ready: false" in ctx, f"with-status: gate_ready surfaced (got: {ctx!r})")
    expect("validation_status.py run" in ctx, f"with-status: run command surfaced (got: {ctx!r})")
    expect("--tier tier0" in ctx and "--tier smoke" not in ctx, "inject tier0 gate command")

    # Case 4: gate_ready true, no open cases -> "open cases" line omitted.
    status2 = json.loads(json.dumps(status))
    for entry in status2["taxonomy"]["harness"]["harness/unit"]:
        entry["state"] = "fresh"
        entry["last_outcome"] = "PASS"
    status2["unclassified_case_ids"] = []
    status2["summary"]["gate_ready"] = True
    tmp = _make_project(status2)
    rc, out = _run(tmp)
    expect(rc == 0, "all-pass: rc==0")
    payload = json.loads(out)
    ctx = payload["hookSpecificOutput"]["additionalContext"]
    expect("open cases:" not in ctx, f"all-pass: no open-cases line (got: {ctx!r})")
    expect("gate_ready: true" in ctx, f"all-pass: gate_ready true surfaced (got: {ctx!r})")

    print("ALL PASS")


if __name__ == "__main__":
    main()
