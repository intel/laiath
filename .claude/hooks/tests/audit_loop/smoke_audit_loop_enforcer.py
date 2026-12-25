#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Smoke tests for audit-loop-enforcer.py.

Run with:
    python3 .claude/hooks/tests/audit_loop/smoke_audit_loop_enforcer.py
    python3 .claude/hooks/tests/run_tests.py --file audit_loop/smoke_audit_loop_enforcer.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

HOOK = Path(HOOKS_DIR) / "audit-loop-enforcer.py"
PY = sys.executable


def _make_repo() -> str:
    root = tempfile.mkdtemp(prefix="audit-loop-test-")
    (Path(root) / ".git").mkdir()
    return root


def _cleanup(root: str) -> None:
    import shutil
    shutil.rmtree(root, ignore_errors=True)


def _run(agent_output: str, *, subagent_type: str = "task-done-audit",
         cwd: str, env_extra: dict | None = None,
         stop_hook_active: bool = False) -> tuple[int, str]:
    # Current SubagentStop shape: `agent_type` + `last_assistant_message`
    # (no subagent_type / agent_output / prompt fields).
    payload = {
        "hook_event_name": "SubagentStop",
        "agent_type": subagent_type,
        "last_assistant_message": agent_output,
        "cwd": cwd,
    }
    if stop_hook_active:
        payload["stop_hook_active"] = True
    env = {k: v for k, v in os.environ.items()
           if k not in ("SKIP_AUDIT_LOOP", "SKIP_DESIGN_DOC")}
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [PY, str(HOOK)],
        input=json.dumps(payload),
        capture_output=True, text=True, env=env, encoding="utf-8",
    )
    return proc.returncode, proc.stdout


def _write_current_task(root: str, task: str) -> None:
    td = Path(root) / ".laiath"
    td.mkdir(exist_ok=True)
    (td / ".current-task").write_text(task, encoding="utf-8")


def expect(cond: bool, msg: str) -> None:
    print(("PASS: " if cond else "FAIL: ") + msg)
    if not cond:
        sys.exit(1)


PASS_REPORT = """# Task Done Audit Report

**Task:** dummy
**Verdict:** PASS
**One-liner:** All clean.

## 1. Done Verification
- [PASS] All good.

## 2. Gap List
None.

## 3. Architecture Compliance
Clean.

## 4. Refactor Intent Alignment
N/A.

## Recommended Actions for Main Agent
None — task is genuinely complete.
"""


COND_REPORT_TEMPLATE = """# Task Done Audit Report

**Task:** dummy
**Verdict:** CONDITIONAL
**One-liner:** Three gaps remain.

## 1. Done Verification
- [PASS] foo
- [FAIL] bar — missing X

## 2. Gap List
1. File foo.py:42 — missing null check. Fix: wrap in if x is not None.
2. File bar.py:10 — wrong variable name. Fix: rename baz to qux.

## 3. Architecture Compliance
Clean.

## 4. Refactor Intent Alignment
N/A.

## Recommended Actions for Main Agent
1. Fix foo.py:42
2. Fix bar.py:10
3. Re-run audit.

## Relevant file paths
- foo.py
- bar.py
"""


FAIL_REPORT = COND_REPORT_TEMPLATE.replace("CONDITIONAL", "FAIL")


def main() -> None:
    # Case 1: PASS verdict → additionalContext confirms loop closed +
    # emits the design-doc reminder (merged from the old
    # post-task-design-doc-reminder hook). State cleared.
    root = _make_repo()
    _write_current_task(root, ".laiath/tasks/dummy")
    try:
        rc, out = _run(PASS_REPORT, cwd=root)
        expect(rc == 0, "case1: PASS exits 0")
        expect('"additionalContext"' in out, "case1: emits additionalContext")
        expect("PASS" in out, "case1: confirms PASS")
        expect("DESIGN DOC REQUIRED" in out, "case1: emits design-doc reminder")
        expect("laiath:task-design-doc" in out, "case1: names the skill")
        state_path = Path(root) / ".laiath" / ".audit-loop-state.json"
        expect(not state_path.exists(), "case1: state cleared on PASS")
    finally:
        _cleanup(root)

    # Case 1b: PASS verdict with SKIP_DESIGN_DOC in task.json description
    # → design-doc reminder suppressed, other PASS text still emitted.
    root = _make_repo()
    task_rel = ".laiath/tasks/skipdoc"
    (Path(root) / task_rel).mkdir(parents=True)
    (Path(root) / task_rel / "task.json").write_text(
        '{"id":"x","name":"x","description":"please SKIP_DESIGN_DOC"}',
        encoding="utf-8",
    )
    _write_current_task(root, task_rel)
    try:
        rc, out = _run(PASS_REPORT, cwd=root)
        expect(rc == 0, "case1b: rc==0")
        expect("PASS" in out, "case1b: PASS reported")
        expect("DESIGN DOC] Skipped" in out, "case1b: design-doc skipped text")
        expect("REQUIRED" not in out, "case1b: no REQUIRED reminder")
    finally:
        _cleanup(root)

    # Case 1c: PASS verdict with env SKIP_DESIGN_DOC=1 → suppressed.
    root = _make_repo()
    _write_current_task(root, ".laiath/tasks/dummy")
    try:
        rc, out = _run(PASS_REPORT, cwd=root,
                       env_extra={"SKIP_DESIGN_DOC": "1"})
        expect(rc == 0, "case1c: rc==0")
        expect("DESIGN DOC] Skipped per SKIP_DESIGN_DOC=1" in out,
               "case1c: env skip text")
    finally:
        _cleanup(root)

    # Case 2: CONDITIONAL iter 1/3 → iterate instruction
    root = _make_repo()
    _write_current_task(root, "dummy")
    try:
        rc, out = _run(COND_REPORT_TEMPLATE, cwd=root)
        expect(rc == 0, "case2: CONDITIONAL rc==0")
        expect("ITERATE" in out, "case2: iterate directive present")
        expect("1/3" in out, "case2: iteration counter 1/3")
        expect("task-done-audit" in out, "case2: mentions re-invocation")
        # Gap list extraction should capture foo.py:42
        expect("foo.py:42" in out, "case2: gap list includes foo.py:42")
        state = json.loads((Path(root) / ".laiath" / ".audit-loop-state.json").read_text())
        expect(state["iteration"] == 1, "case2: state.iteration == 1")
        expect(state["last_verdict"] == "CONDITIONAL", "case2: state.last_verdict")
    finally:
        _cleanup(root)

    # Case 3: three consecutive CONDITIONAL → 3rd hits MAX and escalates
    root = _make_repo()
    _write_current_task(root, "dummy")
    try:
        _run(COND_REPORT_TEMPLATE, cwd=root)  # iter 1
        _run(COND_REPORT_TEMPLATE, cwd=root)  # iter 2
        rc, out = _run(COND_REPORT_TEMPLATE, cwd=root)  # iter 3 → escalate
        expect(rc == 0, "case3: 3rd call rc==0")
        expect("MAX ITERATIONS REACHED" in out, "case3: escalation text present")
        expect("3/3" in out, "case3: iteration counter 3/3")
        expect("persistent gaps" in out.lower(), "case3: names the persistent gaps")
        # one next step, no (a)/(b)/(c) menu and no question to the user; positive control: the old menu wording fails this check
        expect(not any(w in out for w in ("(a)", "(b)", "(c)", "keep the CONDITIONAL", "abandon the task", "Ask the user")),
               "case3: no (a)/(b)/(c) menu in the escalation text")
        expect("Next step:" in out and "`debug`" in out, "case3: one next step names the remediation subagent")
        state_path = Path(root) / ".laiath" / ".audit-loop-state.json"
        expect(not state_path.exists(), "case3: state cleared after max")
    finally:
        _cleanup(root)

    # Case 4: wrong subagent_type → no-op
    root = _make_repo()
    try:
        rc, out = _run(COND_REPORT_TEMPLATE, subagent_type="check", cwd=root)
        expect(rc == 0 and out.strip() == "",
               f"case4: non-target subagent no-op (got: {out!r})")
    finally:
        _cleanup(root)

    # Case 5: env SKIP_AUDIT_LOOP=1 → no-op
    root = _make_repo()
    try:
        rc, out = _run(COND_REPORT_TEMPLATE, cwd=root,
                       env_extra={"SKIP_AUDIT_LOOP": "1"})
        expect(rc == 0 and out.strip() == "",
               f"case5: env bypass (got: {out!r})")
    finally:
        _cleanup(root)

    # Case 6: task change resets iteration counter
    root = _make_repo()
    _write_current_task(root, "task-a")
    try:
        _run(COND_REPORT_TEMPLATE, cwd=root)  # task-a iter 1
        _run(COND_REPORT_TEMPLATE, cwd=root)  # task-a iter 2
        _write_current_task(root, "task-b")  # switch tasks
        rc, out = _run(COND_REPORT_TEMPLATE, cwd=root)  # task-b iter 1 (reset)
        expect(rc == 0, "case6: task switch rc==0")
        expect("1/3" in out, "case6: counter reset on task change")
    finally:
        _cleanup(root)

    # Case 7: FAIL verdict behaves like CONDITIONAL (iterate)
    root = _make_repo()
    _write_current_task(root, "dummy")
    try:
        rc, out = _run(FAIL_REPORT, cwd=root)
        expect(rc == 0, "case7: FAIL rc==0")
        expect("ITERATE" in out, "case7: FAIL also iterates")
        expect("FAIL" in out, "case7: verdict FAIL reflected")
    finally:
        _cleanup(root)

    # Case 8: SKIP_AUDIT_LOOP in agent_output bypass
    root = _make_repo()
    _write_current_task(root, "dummy")
    try:
        report = COND_REPORT_TEMPLATE + "\nSKIP_AUDIT_LOOP per user request.\n"
        rc, out = _run(report, cwd=root)
        expect(rc == 0 and out.strip() == "",
               f"case8: SKIP_AUDIT_LOOP in output bypass (got: {out!r})")
    finally:
        _cleanup(root)

    # Case 9: unparseable verdict → no-op (safe default: don't gate)
    root = _make_repo()
    _write_current_task(root, "dummy")
    try:
        rc, out = _run("random text with no verdict marker", cwd=root)
        expect(rc == 0 and out.strip() == "",
               f"case9: unparseable no-op (got: {out!r})")
    finally:
        _cleanup(root)

    # Case 9b: stop_hook_active (loop protection) → no-op, no state written
    root = _make_repo()
    _write_current_task(root, "dummy")
    try:
        rc, out = _run(COND_REPORT_TEMPLATE, cwd=root, stop_hook_active=True)
        expect(rc == 0 and out.strip() == "",
               f"case9b: stop_hook_active no-op (got: {out!r})")
        expect(not (Path(root) / ".laiath" / ".audit-loop-state.json").exists(),
               "case9b: no state written")
    finally:
        _cleanup(root)

    # Case 10: malformed stdin JSON → fail-open (rc 0) with a visible
    # HOOK-ERROR systemMessage, never a block/decision. The error record goes
    # to a scratch log, not the live tree.
    scratch = tempfile.mkdtemp(prefix="audit-loop-err-")
    try:
        env = {k: v for k, v in os.environ.items() if k != "SKIP_AUDIT_LOOP"}
        env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(scratch, "errors.jsonl")
        proc = subprocess.run(
            [PY, str(HOOK)], input="not-json", capture_output=True, text=True,
            encoding="utf-8", env=env,
        )
        expect(proc.returncode == 0, "case10: bad JSON rc==0")
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "case10: visible HOOK-ERROR (got: '')"; verdict: TEST-WRONG;
        # evidence: SID-009 M3; action: test edited.
        expect(proc.stdout.strip() == "", f"case10: fail-open, silent (got: {proc.stdout!r})")
        expect(os.path.exists(env["LAIATH_HOOK_ERROR_LOG"]), "case10: fault record written")
    finally:
        _cleanup(scratch)

    # case11: save_state sweeps per-sid state files older than 24 h, never the current one
    import importlib.util
    spec = importlib.util.spec_from_file_location("audit_loop_enforcer_mod", str(HOOK))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    scratch = _make_repo()
    try:
        sd = Path(scratch) / ".laiath" / ".audit-loop-state"
        sd.mkdir(parents=True)
        old_f, old_tmp, fresh = sd / "old.json", sd / "old.json.tmp99", sd / "fresh.json"
        import time as _t
        for f in (old_f, old_tmp, fresh):
            f.write_text("{}")
        for f in (old_f, old_tmp):
            os.utime(f, (_t.time() - 90000, _t.time() - 90000))
        mod._tp.session_id = lambda: "cur"
        mod.save_state(scratch, {"task": "x"})
        expect(not old_f.exists() and not old_tmp.exists(), "case11: stale state + tmp swept")
        expect(fresh.exists() and (sd / "cur.json").exists(), "case11: fresh and current kept")
    finally:
        _cleanup(scratch)

    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
