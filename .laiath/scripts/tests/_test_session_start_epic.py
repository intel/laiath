#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V07: session-start hook epic-stage injection, done status, legacy child.

Runs the real hook once per scenario against a temp CLAUDE_PROJECT_DIR (bounded:
4 subprocess runs, no recursion).
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HOOK = Path(__file__).resolve().parents[3] / ".claude" / "hooks" / "session-start.py"
SENTINEL = "SENTINEL_PARENT_PLAN_XYZZY"
PRD_TEXT = "CHILD_PRD_UNIQUE_TEXT_42"


def wjson(p: Path, d) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d), encoding="utf-8")


def run_hook(proj: Path, task: str) -> str:
    (proj / ".laiath").mkdir(parents=True, exist_ok=True)
    (proj / ".laiath" / ".current-task").write_text(task, encoding="utf-8")
    env = os.environ.copy()
    env["CLAUDE_PROJECT_DIR"] = str(proj)
    env.pop("CLAUDE_NON_INTERACTIVE", None)
    env.pop("OPENCODE_NON_INTERACTIVE", None)
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run([sys.executable, str(HOOK)], input='{"source":"resume"}',
                       capture_output=True, text=True, encoding="utf-8",
                       timeout=60, env=env)
    assert r.returncode == 0, f"hook exit {r.returncode}: {r.stderr}"
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        proj = Path(tmp)
        tasks = proj / ".laiath" / "tasks"
        parent = tasks / "epic-parent"
        wjson(parent / "task.json", {"title": "epic", "status": "in_progress"})
        (parent / "plan.md").write_text(SENTINEL, encoding="utf-8")
        wjson(parent / "scope" / "scope.json", {"roadmap": [
            {"id": "S1", "title": "one", "depends_on": []},
            {"id": "S2", "title": "two", "depends_on": ["S1"]}]})
        wjson(parent / "handoff.json", {"stages": [
            {"stage": "S1", "status": "done", "task": "stage-1", "commit": "abc1234",
             "capability_rows_changed": [], "smoke_rerun": {"result": "pass"}}]})
        child = tasks / "stage-2"
        wjson(child / "task.json", {"title": "stage two", "status": "in_progress",
                                    "parent": "epic-parent", "meta": {"stage_id": "S2"}})
        (child / "prd.md").write_text(PRD_TEXT, encoding="utf-8")

        out = run_hook(proj, "stage-2")
        assert "<epic-stage>" in out and "abc1234" in out and PRD_TEXT in out, out[-2000:]
        assert SENTINEL not in out
        print("session-start epic-inject ok")

        solo = tasks / "solo"
        wjson(solo / "task.json", {"title": "solo", "status": "in_progress", "parent": None})
        out = run_hook(proj, "solo")
        assert "<epic-stage>" not in out and "<ready>" in out
        print("session-start no-parent ok")

        for st in ("completed", "done"):
            wjson(solo / "task.json", {"title": "solo", "status": st})
            assert "Status: COMPLETED" in run_hook(proj, "solo"), st
        print("session-start done-status ok")

        legacy = tasks / "phase-1"
        wjson(legacy / "task.json", {"title": "legacy", "status": "in_progress",
                                     "parent": "epic-parent"})
        (legacy / "prd.md").write_text("legacy prd", encoding="utf-8")
        out = run_hook(proj, "phase-1")
        assert "<epic-stage>" not in out and "<task-status>" in out and "<ready>" in out
        print("session-start legacy-child ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
