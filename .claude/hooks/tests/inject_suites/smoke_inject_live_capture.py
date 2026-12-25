#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# HOOK-CHANGE-TRIAGE 2026-11-28: run_tests.py now discovers this script (moved from tests/ into inject_suites/ and renamed);
# failure was "none (new coverage)"; verdict: ADDED;
# evidence: the suite moved one directory deeper; action: test edited (paths re-anchored for inject_suites/ depth).
"""Test: inject-subagent-context.py live-capture route (S-595, plan.md section K10).

Usage: python smoke_inject_live_capture.py [route] [records] [notask] [hook] [sendmessage] [docs]
(default: all six)

Suites:
  route        one prompt per trigger key -> block, heading, Triggers line, step line
  records      tmp task dir: newest run record of a named testset id -> triggers + evidence
  notask       no task dir: prompt triggers work, bad paths never raise
  hook         the hook run as a subprocess (task and no-task branch)
  sendmessage  SendMessage resume of a debug agent + settings.json matcher
  docs         debug.md trigger table has one row per key; runner.md names SUSPECT + D63 rule

Every spawn here is a single bounded subprocess.run (timeout=60); nothing loops.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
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

HERE = Path(__file__).resolve().parent
HOOK = HERE.parent.parent / "inject-subagent-context.py"
REPO = next(p for p in HERE.parents if (p / ".laiath").is_dir())
PY = os.environ.get("PYTHON", sys.executable)

HEADING = "## Live capture route (S-595)"
SUITES = ("route", "records", "notask", "hook", "sendmessage", "docs")

PROMPTS = {
    "hang": "the case hung after the first request",
    "timeout": "the run ended with TIMEOUT after 40 minutes",
    "suspect": "[validation_status] SUSPECT case=V07 state=suspect windows=3",
    "device-lost": "the queue reported device lost on submit",
    "crash": "the process crashed with SIGSEGV in the kernel launch",
    "reach": "did the code reach this point in the decode loop?",
}


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS: {msg}")


def _reg_text(h: dict) -> str:
    """Command plus args of one registration, so exec-form entries are found too."""
    return " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])


def _load_hook():
    spec = importlib.util.spec_from_file_location("inject_subagent_context", str(HOOK))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_repo(with_task: bool) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="inject-live-capture-test-"))
    (tmp / ".git").mkdir()
    (tmp / ".laiath").mkdir()
    if with_task:
        (tmp / ".laiath" / "tasks" / "x").mkdir(parents=True)
        (tmp / ".laiath" / ".current-task").write_text(".laiath/tasks/x", encoding="utf-8")
    return tmp


def _run_hook(payload: dict) -> tuple[int, str, str]:
    env = os.environ.copy()
    env.pop("CLAUDE_PROJECT_DIR", None)
    proc = subprocess.run(
        [PY, "-I", "-S", str(HOOK)],
        input=json.dumps(payload),
        capture_output=True, text=True, env=env, encoding="utf-8",
        timeout=60,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _triggers_line(block: str) -> str:
    for ln in block.splitlines():
        if ln.startswith("Triggers:"):
            return ln
    return ""


def suite_route(hook) -> None:
    repo = _make_repo(False)
    try:
        for key, prompt in PROMPTS.items():
            block = hook.get_live_capture_route(str(repo), None, prompt)
            step = f"- {key}: {hook.LIVE_CAPTURE_STEPS[key]}"
            expect(
                HEADING in block and _triggers_line(block) == f"Triggers: {key}" and step in block,
                f"route {key}",
            )
        none = hook.get_live_capture_route(str(repo), None, "update the README wording")
        expect(none == "", "route none")
        for prose in ("the mtp leg hit a join timeout (stats join_timeouts=1)",
                      "4 of 16 legs timed out and latched", "wait_idle timed out"):
            expect(hook.get_live_capture_route(str(repo), None, prose) == "",
                   f"route deadline prose is no timeout trigger: {prose!r}")
        b = hook.get_live_capture_route(str(repo), None, "[validation_status] TIMEOUT after 2520s state=quiet")
        expect(_triggers_line(b) == "Triggers: timeout", "route harness TIMEOUT line")
    finally:
        shutil.rmtree(repo, ignore_errors=True)
    expect(
        set(hook.LIVE_CAPTURE_TRIGGERS) == set(hook.LIVE_CAPTURE_STEPS) == set(PROMPTS),
        "route keys: TRIGGERS == STEPS == hang timeout suspect device-lost crash reach",
    )


def _write_records(repo: Path) -> None:
    task = repo / ".laiath" / "tasks" / "x"
    ids = ["V01", "V02", "V03", "V04", "V05", "V06", "V07"]
    (task / "validation-testset.yaml").write_text(
        "cases:\n" + "".join(f"  - id: {i}\n    tier: tier0\n" for i in ids),
        encoding="utf-8",
    )
    runs = [
        {"case": "V01", "outcome": "INCONCLUSIVE", "timestamp": "2026-10-30T10:00:00+00:00",
         "stuck": {"kind": "hang", "reason": "spin", "captures": ["runs/V01-a-capture"]}},
        {"case": "V02", "outcome": "INCONCLUSIVE", "timestamp": "2026-10-30T10:00:00+00:00",
         "inconclusive_reason": "timeout-no-stuck-evidence:quiet"},
        {"case": "V03", "outcome": "INCONCLUSIVE", "timestamp": "2026-10-30T10:00:00+00:00",
         "inconclusive_reason": "timeout-no-stuck-evidence:suspect"},
        {"case": "V04", "outcome": "FAIL", "timestamp": "2026-10-30T10:00:00+00:00",
         "capture": [{"kind": "crash", "status": "ok", "dir": "runs/V04-a-capture", "gpu": "ok"}]},
        {"case": "V05", "outcome": "FAIL", "timestamp": "2026-10-30T10:00:00+00:00",
         "capture": [{"kind": "devlost", "status": "ok", "dir": "runs/V05-a-capture", "gpu": "lost"}]},
        {"case": "V06", "outcome": "FAIL", "timestamp": "2026-10-30T09:00:00+00:00",
         "stuck": {"kind": "hang", "reason": "spin", "captures": ["runs/V06-old-capture"]}},
        {"case": "V07", "outcome": "INCONCLUSIVE", "timestamp": "2026-10-30T10:00:00+00:00",
         "stuck": {"kind": "hang", "reason": "spin", "captures": ["runs/V07-a-capture"]}},
    ]
    (task / "validation-runs.jsonl").write_text(
        "not json\n\n" + "\n".join(json.dumps(r) for r in runs) + "\n", encoding="utf-8"
    )
    # newer clean record for V06 in the pending file: it must win over the stuck one
    (task / "validation-pending.jsonl").write_text(
        json.dumps({"case": "V06", "outcome": "PASS", "timestamp": "2026-10-30T11:00:00+00:00"}) + "\n",
        encoding="utf-8",
    )


def suite_records(hook) -> None:
    repo = _make_repo(True)
    try:
        _write_records(repo)
        task = ".laiath/tasks/x"

        def route(case: str) -> str:
            return hook.get_live_capture_route(str(repo), task, f"look at case {case} again")

        b = route("V01")
        expect(_triggers_line(b) == "Triggers: hang" and "Capture evidence: runs/V01-a-capture" in b,
               "records stuck")
        b = route("V02")
        expect(_triggers_line(b) == "Triggers: timeout", "records timeout")
        b = route("V03")
        expect(_triggers_line(b) == "Triggers: timeout, suspect", "records suspect")
        b = route("V04")
        expect(_triggers_line(b) == "Triggers: crash" and "Capture evidence: runs/V04-a-capture" in b,
               "records crash")
        b = route("V05")
        expect(_triggers_line(b) == "Triggers: device-lost" and "Capture evidence: runs/V05-a-capture" in b,
               "records devlost")
        expect(route("V06") == "", "records newest wins (pending clean record hides older stuck)")
        expect(
            hook.get_live_capture_route(str(repo), task, "look at the failure") == "",
            "records unnamed id adds nothing",
        )
        b = hook.get_live_capture_route(
            str(repo), task,
            "[validation_status] CAPTURE kind=hang status=ok dir=runs/V09-z-capture summary=s reason=r",
        )
        expect("Capture evidence: runs/V09-z-capture" in b, "records CAPTURE line dir in prompt")
        for other in (".laiath/tasks/B", r".laiath\tasks\B"):
            expect(hook.get_live_capture_route(str(repo), task, f"look at case V07 in {other}") == "",
                   f"records of another task are not read ({other})")
        b = hook.get_live_capture_route(str(repo), task, "look at case V07 in .laiath/tasks/x")
        expect(_triggers_line(b) == "Triggers: hang" and "Capture evidence: runs/V07-a-capture" in b,
               "records prompt citing own task dir")
        for p in ("Task: .laiath/tasks/x. look at case V07", "see .laiath/tasks/x, case V07",
                  "[.laiath/tasks/x] V07"):
            b = hook.get_live_capture_route(str(repo), task, p)
            expect(_triggers_line(b) == "Triggers: hang" and "Capture evidence: runs/V07-a-capture" in b,
                   f"records own task dir with trailing punctuation ({p})")
        expect(hook.get_live_capture_route(str(repo), task, "look at case V07 in .laiath/tasks/B.") == "",
               "records another task dir with trailing punctuation")
        for p in ("see **.laiath/tasks/x** V07", "see __.laiath/tasks/x__ V07", "{.laiath/tasks/x} V07"):
            b = hook.get_live_capture_route(str(repo), task, p)
            expect(_triggers_line(b) == "Triggers: hang" and "Capture evidence: runs/V07-a-capture" in b,
                   f"records own task dir in emphasis or braces ({p})")
        expect(hook.get_live_capture_route(str(repo), task, "look at case V07 in **.laiath/tasks/B**") == "",
               "records another task dir in emphasis")
    finally:
        shutil.rmtree(repo, ignore_errors=True)


def suite_notask(hook) -> None:
    repo = _make_repo(False)
    try:
        b = hook.get_live_capture_route(str(repo), None, PROMPTS["hang"])
        expect(_triggers_line(b) == "Triggers: hang", "notask prompt trigger works")
    finally:
        shutil.rmtree(repo, ignore_errors=True)
    bad = "/nonexistent-dir-\x00/zz"
    ok = True
    try:
        r1 = hook.get_live_capture_route(bad, "x", "case V01 hung")
        r2 = hook.get_live_capture_route(None, "x", "case V01 hung")
        r3 = hook.get_live_capture_route(bad, None, None)
        ok = _triggers_line(r1) == "Triggers: hang" and isinstance(r2, str) and r3 == ""
    except Exception:
        ok = False
    expect(ok, "notask bad path never raises")


def suite_hook(_hook) -> None:
    for with_task in (True, False):
        repo = _make_repo(with_task)
        try:
            payload = {
                "tool_name": "Agent",
                "tool_input": {
                    "subagent_type": "debug",
                    "prompt": "diagnose [validation_status] STUCK case=V01 capture=runs/V01-a-capture",
                },
                "cwd": str(repo),
            }
            rc, out, err = _run_hook(payload)
        finally:
            shutil.rmtree(repo, ignore_errors=True)
        label = "task" if with_task else "no-task"
        expect(rc == 0 and out.strip() != "", f"hook {label} branch rc==0 with output (stderr: {err[-200:]!r})")
        prompt = json.loads(out)["hookSpecificOutput"]["updatedInput"]["prompt"]
        expect(HEADING in prompt and "Triggers: hang" in prompt, f"hook {label} branch carries the route block")
    print("PASS: hook task branch")


def _meta_tree(base: Path, agent_type: str | None) -> tuple[str, str]:
    session_id = "sess1"
    transcript = base / "proj" / f"{session_id}.jsonl"
    meta_dir = base / "proj" / session_id / "subagents"
    meta_dir.mkdir(parents=True, exist_ok=True)
    if agent_type is not None:
        (meta_dir / "agent-abc123.meta.json").write_text(
            json.dumps({"agentType": agent_type}), encoding="utf-8"
        )
    return str(transcript), session_id


def suite_sendmessage(_hook) -> None:
    repo = _make_repo(True)
    base = Path(tempfile.mkdtemp(prefix="inject-live-capture-sm-"))
    try:
        def send(agent_type, message, to="abc123") -> str:
            sub = base / (agent_type or "none")
            transcript, sid = _meta_tree(sub, agent_type)
            payload = {
                "tool_name": "SendMessage",
                "tool_input": {"to": to, "message": message, "summary": "resume"},
                "transcript_path": transcript,
                "session_id": sid,
                "cwd": str(repo),
            }
            rc, out, err = _run_hook(payload)
            expect(rc == 0, f"sendmessage rc==0 for {agent_type} (stderr: {err[-200:]!r})")
            return out

        out = send("debug", "SUBTASK: t9 the case hung again")
        upd = json.loads(out)["hookSpecificOutput"]["updatedInput"]
        ok = (upd["message"].startswith("[message from your dispatcher (main), not from the user]\nSUBTASK: t9 the case hung again")
              and HEADING in upd["message"] and upd["to"] == "abc123" and upd["summary"] == "resume")
        out_impl = send("implement", "the case hung again")
        out_nometa = send(None, "the case hung again")
        out_notrig = send("debug", "carry on with the fix")
        # HOOK-CHANGE-TRIAGE 2026-11-28 S11-B: inject-subagent-context.py prefixes every message main sends to a known running child;
        # failure was "implement and no-trigger sends expected no output"; verdict: TEST-WRONG;
        # evidence: the dispatcher line is added for any child with a meta file, the route only for a debug trigger; action: test edited.
        line = "[message from your dispatcher (main), not from the user]\n"
        upd_impl = json.loads(out_impl)["hookSpecificOutput"]["updatedInput"]["message"]
        upd_notrig = json.loads(out_notrig)["hookSpecificOutput"]["updatedInput"]["message"]
        ok = ok and upd_impl == line + "the case hung again" and out_nometa.strip() == ""
        ok = ok and upd_notrig == line + "carry on with the fix"
        expect(ok, "sendmessage")
    finally:
        shutil.rmtree(repo, ignore_errors=True)
        shutil.rmtree(base, ignore_errors=True)
    settings = json.loads((REPO / ".claude" / "settings.json").read_text(encoding="utf-8"))
    entries = [e for e in settings["hooks"]["PreToolUse"] if e.get("matcher") == "SendMessage"]
    cmds = [_reg_text(h) for e in entries for h in e.get("hooks", [])]
    expect(any("inject-subagent-context.py" in c for c in cmds), "settings sendmessage")


def suite_docs(hook) -> None:
    debug_md = (REPO / ".claude" / "agents" / "debug.md").read_text(encoding="utf-8")
    rows = [ln for ln in debug_md.splitlines() if ln.lstrip().startswith("|")]
    first_cells = [ln.strip().strip("|").split("|")[0].strip().strip("`").lower() for ln in rows]
    missing = [
        k for k in hook.LIVE_CAPTURE_STEPS
        if not any(re.search(rf"(?<![\w-]){re.escape(k)}(?![\w-])", c) for c in first_cells)
    ]
    expect(not missing, f"docs debug table has a row per key (missing: {missing})")
    tokens = {"hang": "summary.json", "timeout": "liveness.jsonl", "suspect": "--case-tag",
              "device-lost": "proc_snapshot.py gpu", "crash": "crash-excerpt.txt", "reach": "proc_snapshot.py probe"}
    bad = []
    for k, tok in tokens.items():
        row = next((ln for ln, c in zip(rows, first_cells)
                    if re.search(rf"(?<![\w-]){re.escape(k)}(?![\w-])", c)), "")
        if tok not in row:
            bad.append(k)
    expect(not bad, f"docs debug table row holds its step token (missing: {bad})")
    timeout_row = next((ln for ln, c in zip(rows, first_cells)
                        if re.search(r"(?<![\w-])timeout(?![\w-])", c)), "")
    timeout_step = hook.LIVE_CAPTURE_STEPS["timeout"]
    for label, text in (("debug.md timeout row", timeout_row), ("LIVE_CAPTURE_STEPS timeout", timeout_step)):
        for tok in ("debug-capture-gate.py", "CAPTURE-FIRST-UNMET:", "NEXT: debug", "spinning", "-capture"):
            expect(tok in text, f"docs {label} holds {tok!r}")
        expect("alone" in text and "TESTSET-WRONG" in text, f"docs {label} progressing alone is no est_min basis")
    expect("CAPTURE-FIRST-UNMET:" in debug_md and "NEXT: debug" in debug_md and "debug-capture-gate.py" in debug_md,
           "docs debug.md Branch H names the gate and the refused-report form")
    branch_h = debug_md.split("**Branch H (hang/timeout)", 1)[-1].split("**Live capture triggers.**", 1)[0]
    expect(all(f"({w})" in branch_h for w in "abcde"), "docs debug.md Branch H names ways (a)-(e)")
    skill_md = (REPO / "skills" / "debug" / "live_capture" / "SKILL.md").read_text(encoding="utf-8")
    expect("every case cap timeout, also when the case still moved" in skill_md, "docs SKILL.md claims capture on every cap timeout")
    expect("moved=" in skill_md and "TIMEOUT after <s>s state=<state> moved=" in skill_md, "docs SKILL.md names the TIMEOUT moved= field")
    moved_sent = next((s for s in re.split(r"(?<=[.:])\s+", skill_md.replace("\n", " ")) if "`moved=` is" in s), "")
    expect(bool(moved_sent) and all(f"`{k}`" in moved_sent for k in ("out", "io", "gpuc"))
           and not re.search(r"\bcpu\b", moved_sent), "docs SKILL.md moved= sentence names out, io, gpuc and no cpu")
    runner_md = (REPO / ".claude" / "agents" / "runner.md").read_text(encoding="utf-8")
    d63 = re.search(r"proc_snapshot\.py.{0,400}verbatim|verbatim.{0,400}proc_snapshot\.py",
                    runner_md, re.DOTALL)
    expect("SUSPECT" in runner_md and d63 is not None, "docs runner names SUSPECT and the D63 rule")


def main() -> None:
    suites = [a for a in sys.argv[1:] if a in SUITES] or list(SUITES)
    hook = _load_hook()
    fns = {
        "route": suite_route, "records": suite_records, "notask": suite_notask,
        "hook": suite_hook, "sendmessage": suite_sendmessage, "docs": suite_docs,
    }
    for s in suites:
        fns[s](hook)
    print("ALL SUITES OK: " + " ".join(suites))


if __name__ == "__main__":
    main()
