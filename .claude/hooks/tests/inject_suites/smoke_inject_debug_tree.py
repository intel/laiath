#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# HOOK-CHANGE-TRIAGE 2026-11-28: run_tests.py now discovers this script (moved from tests/ into inject_suites/ and renamed);
# failure was "none (new coverage)"; verdict: ADDED;
# evidence: the suite moved one directory deeper; action: test edited (paths re-anchored for inject_suites/ depth).
"""Subprocess test: inject-subagent-context.py offers the debug decision tree.

Usage: python smoke_inject_debug_tree.py [task] [notask]   (default: both)

Suites:
  task    temp repo with a current-task dir
  notask  temp repo without a current task

The SKILL.md under test is `LAIATH_TREE_SKILL` when set, else the real
skills/debug/debug_decision_tree/SKILL.md. It is copied into the temp repo at the
path the hook reads. The test never writes markers itself.
"""

from __future__ import annotations

import json
import os
import shutil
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
HOOK = HERE / ".." / ".." / "inject-subagent-context.py"
REAL_TREE_SKILL = (
    HERE / ".." / ".." / ".." / ".." / "skills" / "debug" / "debug_decision_tree" / "SKILL.md"
)
PY = os.environ.get("PYTHON", sys.executable)

BEGIN = "<!-- ROUTING-TABLE:BEGIN -->"
END = "<!-- ROUTING-TABLE:END -->"
HEADING = "## Debug decision tree (S-577) routing table"
READ_LINE = "Read skills/debug/debug_decision_tree/SKILL.md"


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS: {msg}")


def _tree_source() -> Path:
    override = os.environ.get("LAIATH_TREE_SKILL")
    return Path(override) if override else REAL_TREE_SKILL


def _expected_rows(skill_text: str) -> list[str]:
    b = skill_text.find(BEGIN)
    e = skill_text.find(END, b + len(BEGIN)) if b >= 0 else -1
    if b < 0 or e < 0:
        return []
    return [ln for ln in skill_text[b + len(BEGIN):e].splitlines() if ln.strip()]


def _make_repo(with_task: bool) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="inject-debug-tree-test-"))
    (tmp / ".git").mkdir()
    (tmp / ".laiath").mkdir()
    dest = tmp / "skills" / "debug" / "debug_decision_tree" / "SKILL.md"
    dest.parent.mkdir(parents=True)
    shutil.copyfile(_tree_source(), dest)
    if with_task:
        (tmp / ".laiath" / "tasks" / "x").mkdir(parents=True)
        (tmp / ".laiath" / ".current-task").write_text(
            ".laiath/tasks/x", encoding="utf-8"
        )
    return tmp


def _run(repo: Path) -> tuple[int, str, str]:
    payload = {
        "tool_name": "Agent",
        "tool_input": {"subagent_type": "debug", "prompt": "diagnose the hang"},
        "cwd": str(repo),
    }
    env = os.environ.copy()
    env.pop("CLAUDE_PROJECT_DIR", None)
    proc = subprocess.run(
        [PY, "-I", "-S", str(HOOK)],
        input=json.dumps(payload),
        capture_output=True, text=True, env=env, encoding="utf-8",
        timeout=60,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _suite(name: str, with_task: bool) -> None:
    rows = _expected_rows(_tree_source().read_text(encoding="utf-8"))
    expect(bool(rows), f"{name}: tree SKILL.md has ROUTING-TABLE rows ({_tree_source()})")
    repo = _make_repo(with_task)
    try:
        rc, out, err = _run(repo)
    finally:
        shutil.rmtree(repo, ignore_errors=True)
    expect(rc == 0, f"{name}: hook rc==0 (stderr: {err[-200:]!r})")
    expect(out.strip() != "", f"{name}: hook emitted output")
    prompt = json.loads(out)["hookSpecificOutput"]["updatedInput"]["prompt"]
    expect(
        HEADING in prompt and all(r in prompt for r in rows) and READ_LINE in prompt,
        f"{name}: debug context has routing table rows and Read line",
    )


def main() -> None:
    suites = [a for a in sys.argv[1:] if a in ("task", "notask")] or ["task", "notask"]
    for s in suites:
        _suite(s, with_task=(s == "task"))
    print("ALL SUITES OK: " + " ".join(suites))


if __name__ == "__main__":
    main()
