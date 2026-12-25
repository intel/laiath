#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""U-WP26b: dispatch gate refuses stage plan L1 on a missing S6 consume; session-start flags it, never blocks.

Runs the real hooks from a temp repo copy whose stage_io.py is a stub honouring the C-18 contract
(`check <stage> <task-dir> [--flag-only]`, `STAGE-IO ...` lines, exit 1 on a miss). Bounded: 5 subprocess runs.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
STUB = '''import sys
from pathlib import Path


def next_stage(task_dir):
    return "done", "STAGE-IO next: done"


if __name__ == "__main__":
    td = Path(sys.argv[3]); flag = "--flag-only" in sys.argv
    miss = not (td / "HAVE_INPUT").exists()
    print("STAGE-IO S6 consumes parent_base_commit " + ("missing: no base_commit" if miss else "ok"))
    sys.exit(1 if miss and not flag else 0)
'''


def build_repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    (repo / ".claude" / "hooks").mkdir(parents=True)
    for f in (REPO / ".claude" / "hooks").glob("*.py"):
        shutil.copy(f, repo / ".claude" / "hooks" / f.name)
    shutil.copytree(REPO / ".laiath" / "scripts", repo / ".laiath" / "scripts",
                    ignore=shutil.ignore_patterns("tests", "__pycache__"))
    (repo / ".laiath" / "scripts" / "stage_io.py").write_text(STUB, encoding="utf-8")
    return repo


def mk_task(repo: Path, name: str, stage: bool, have: bool) -> Path:
    d = repo / ".laiath" / "tasks" / name
    d.mkdir(parents=True)
    meta = {"stage_id": "S1"} if stage else {}
    (d / "task.json").write_text(json.dumps({"title": name, "status": "in_progress", "meta": meta}), encoding="utf-8")
    (d / "plan.md").write_text("plan", encoding="utf-8")
    if have:
        (d / "HAVE_INPUT").write_text("x", encoding="utf-8")
    return d


def gate(repo: Path, name: str) -> str:
    env = os.environ.copy()
    env["CLAUDE_PROJECT_DIR"] = str(repo)
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("LAIATH_HEADLESS_GOAL", None)
    ev = {"tool_name": "Agent", "cwd": str(repo),
          "tool_input": {"subagent_type": "plan", "prompt": f"design .laiath/tasks/{name}/ now"}}
    r = subprocess.run([sys.executable, str(repo / ".claude" / "hooks" / "implement-dispatch-gate.py")],
                       input=json.dumps(ev), capture_output=True, text=True, encoding="utf-8", timeout=60, env=env)
    assert r.returncode == 0, r.stderr
    return r.stdout


def session(repo: Path, name: str) -> str:
    (repo / ".laiath" / ".current-task").write_text(name, encoding="utf-8")
    env = os.environ.copy()
    env["CLAUDE_PROJECT_DIR"] = str(repo)
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("CLAUDE_NON_INTERACTIVE", None)
    env.pop("OPENCODE_NON_INTERACTIVE", None)
    r = subprocess.run([sys.executable, str(repo / ".claude" / "hooks" / "session-start.py")],
                       input='{"source":"resume"}', capture_output=True, text=True, encoding="utf-8",
                       timeout=60, env=env)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]


def main() -> int:
    with tempfile.TemporaryDirectory() as t:
        repo = build_repo(Path(t))
        mk_task(repo, "st-miss", True, False)
        mk_task(repo, "st-ok", True, True)
        mk_task(repo, "plain", False, False)
        out = gate(repo, "st-miss")
        assert '"deny"' in out and "S6" in out and "missing: no base_commit" in out, out
        assert gate(repo, "st-ok").strip() == "", "all present must allow"
        assert gate(repo, "plain").strip() == "", "non-stage task unchanged"
        ctx = session(repo, "st-miss")
        assert "<stage-io-flag>" in ctx and "missing: no base_commit" in ctx
        assert "<stage-io-flag>" not in session(repo, "st-ok")
        assert "<stage-io-flag>" not in session(repo, "plain")
    # the enable-flow no-task hint is `stage_io.py order --brief`, generated from the table: S0b sits between S0 and S1
    r = subprocess.run([sys.executable, str(REPO / ".laiath" / "scripts" / "stage_io.py"), "order", "--brief"],
                       capture_output=True, text=True, encoding="utf-8", timeout=60)
    ids = [ln.split()[0] for ln in r.stdout.splitlines() if ln.strip()]
    assert r.returncode == 0 and ids.index("S0b") == ids.index("S0") + 1 == ids.index("S1") - 1, r.stdout
    assert "S0b host readiness -> " in r.stdout and "host_ready.py check" in r.stdout, r.stdout
    print("stage-io wiring ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
