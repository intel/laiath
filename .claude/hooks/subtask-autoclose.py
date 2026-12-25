#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SubagentStop hook: auto-complete the ledger item a returning agent was dispatched for.

Item = the `SUBTASK: t<N>` line of the dispatch prompt, else (implement) the item whose
`brief` equals the `WP-BRIEF:` line. pending/in_progress -> completed with evidence
`auto: <agent_type> <agent_id> returned, <n> calls, transcript <path>`; calls recorded by
item id on every stop (idempotent). completed items keep their status; cancelled items are
untouched (no calls either). Held (status unchanged, `auto-held:` evidence, one
`record_note` telemetry line, nothing printed) when the final report starts with BLOCKED/INCOMPLETE or a
transcript tool_result is an is_error HOOK-ERROR "denied to be safe". When an agent named an item
but nothing is closed or held (no ledger file, item not in the ledger, item cancelled), one
`record_note("skipped")` telemetry line names why; a completed item is not a skip.
Never blocks; fails open.
"""

import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import _handback
    from _hook_errors import fault_point, hook_error, record_note
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR subtask-autoclose helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "subtask-autoclose"
# verdict then the one NEXT action first (the note detail is cut at DENY_REASON_MAX = 160)
NO_LEDGER_NOTE = ("{item} no-ledger: not auto-closed. NEXT: python .laiath/scripts/subtasks.py set {item} completed "
                  "--evidence <what>; task.py start <task> restores the ledger.")
# Brief path (no SUBTASK line): the label is a brief file name, not a ledger item id, so no `subtasks.py set` NEXT is named.
# HOOK-CHANGE-TRIAGE 2026-11-28: the brief-path note named `subtasks.py set <brief>.md completed`, a command that cannot work.
NO_LEDGER_BRIEF_NOTE = ("{item} no-ledger: not auto-closed (a brief file is no ledger item). NEXT: task.py start <task> "
                        "restores the ledger.")
SUBTASK_RE = re.compile(r"^\s*SUBTASK:\s*(t\d+)\b", re.M)


def _gate():
    spec = importlib.util.spec_from_file_location(
        "implement_tests_gate", os.path.join(HERE, "implement-tests-gate.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HELD_RE = re.compile(r"^(BLOCKED|INCOMPLETE|JOB-RUNNING)(:|\s|$)")


def _hold_signal(p, tpath):
    """(signal, first report line) when the item must be held, else (None, first line)."""
    _, deny = _handback.scan(tpath)
    report = _handback.report_text(p)
    first = next((ln.strip() for ln in report.splitlines() if ln.strip()), "")
    m = HELD_RE.match(first)
    if m:
        return m.group(1), first
    return ("HOOK-ERROR-DENY" if deny else None), first


def _task_dir(g):
    from common.paths import get_repo_root
    import os as _os, sys as _sys
    _d = _os.path.dirname(_os.path.abspath(__file__))
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
    import _task_pointer as _tp
    from pathlib import Path
    root = Path(g._root())
    td = _tp.current_task_path(get_repo_root(root))
    return td if td is not None and Path(td).is_dir() else None


def _user_text(rec):
    content = (rec.get("message") or {}).get("content", rec.get("content"))
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content
                         if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _subtask_prompt(g, tpath):
    """(text, since): the last user record after the first that has a SUBTASK line
    (a SendMessage resume), with its timestamp; else (first prompt, None)."""
    found = None
    first = True
    with open(tpath, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict) or rec.get("type") != "user":
                continue
            if first:
                first = False
                continue
            text = _user_text(rec)
            if SUBTASK_RE.search(text):
                found = (text, g._parse_ts(rec.get("timestamp")) if rec.get("timestamp") else None)
    return found if found else (g._first_user_prompt(tpath), None)


def _check_record(g, tpath, since=None):
    """The check_verdict record written during this agent's run, else None (fail-closed)."""
    import check_verdict
    start = since or g._agent_start(tpath)
    if start is None:
        return None
    td = _task_dir(g)
    if td is None:
        return None
    return check_verdict.latest(td, since=start)


def _has_live_work(p):
    """True when the stopping agent still has a live background shell task or child agent (bounded by T5_bg_hold_s). Fail-open: False on any error."""
    try:
        import _subagent_live
        return bool(_subagent_live.stop_live_ids(p))
    except Exception:
        return False


_PAYLOAD = None


def _head_sha(cwd):
    """Short HEAD sha of the checkout at cwd (D9 evidence); empty string when git fails."""
    try:
        import subprocess
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True,
                           text=True, timeout=10)
        out = r.stdout.strip()
        return out if r.returncode == 0 and re.fullmatch(r"[0-9a-f]{7,40}", out) else ""
    except Exception:
        return ""


def main():
    global _PAYLOAD
    try:
        _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
        if not _raw.strip():
            sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
        p = json.loads(_raw)
    except Exception as e:
        hook_error(NAME, e, None, "open")
    _PAYLOAD = p
    try:
        import _task_pointer as _tpp
        _tpp.set_payload(p)
    except ImportError:
        pass
    fault_point(NAME)
    if not isinstance(p, dict):
        return
    tpath = p.get("agent_transcript_path")
    if not tpath or not os.path.isfile(tpath):
        return
    g = _gate()
    prompt, since = _subtask_prompt(g, tpath)
    agent_type = p.get("agent_type") or "agent"
    m = SUBTASK_RE.search(prompt)
    briefs = set(g.BRIEF_RE.findall(prompt.replace("\\", "/")))
    if not m and not (agent_type == "implement" and len(briefs) == 1):
        return
    sys.path.insert(0, os.path.join(g.HERE_ROOT, ".laiath", "scripts"))
    import subtasks
    cwd0 = p.get("cwd") if isinstance(p.get("cwd"), str) and os.path.isdir(p.get("cwd")) else os.getcwd()
    os.chdir(g._root())  # ledger resolution walks up from cwd
    named = m.group(1) if m else os.path.basename(next(iter(briefs)))  # label: the brief's file name, no directory part
    signal, first = _hold_signal(p, tpath)
    if agent_type != "check" and not signal and _has_live_work(p):
        return  # an interim stop (own background shell or child still live) closes nothing for any agent type
    try:
        ledger = subtasks.resolve_subtasks_file()
    except subtasks.SubtasksError:
        record_note(NAME, "skipped", (NO_LEDGER_NOTE if m else NO_LEDGER_BRIEF_NOTE).format(item=named), p.get("session_id"))
        return
    if not ledger.is_file():
        record_note(NAME, "skipped", (NO_LEDGER_NOTE if m else NO_LEDGER_BRIEF_NOTE).format(item=named), p.get("session_id"))
        return
    agent_id = p.get("agent_id") or os.path.basename(tpath)
    n = g._tool_calls(tpath)
    brief = None if m else next(iter(briefs))
    rec = None
    if agent_type == "check" and not signal:
        try:
            rec = _check_record(g, tpath, since)
        except Exception:
            rec = None
        if rec is None and _has_live_work(p):
            return  # an interim stop (own background suite or child still live) is not a return: no hold, no evidence rewrite
        if rec is None:
            signal = "NO-VERDICT"
            first = "no check_verdict record written during this run"
    held = []
    skipped = []

    head_sha = _head_sha(cwd0)

    def mutate(data):
        if m:
            item = data.get("items", {}).get(m.group(1))
        else:
            item = subtasks.find_item_by_brief(data, brief)
        if item is None:
            skipped.append(("not-in-ledger", f"ledger has no item {named}, nothing closed"))
            return
        if item.get("status") == "cancelled":
            skipped.append(("cancelled", f"item {named} is cancelled, left untouched"))
            return
        subtasks._set_agent_calls(item, agent_id, n)
        runs = [r for r in (item.get("runs") or []) if isinstance(r, dict)]
        for r in runs:
            if r.get("id") == agent_id:
                r["state"] = "done"
                r["ended_at"] = subtasks._now()
        if runs:
            item["runs"] = runs[-8:]
        if signal and item.get("status") in ("pending", "in_progress"):
            item["evidence"] = f"auto-held: {agent_type} {agent_id} {signal}: {first[:160]}"
            held.append(item.get("id") or (m.group(1) if m else os.path.basename(brief)))
            return
        if item.get("status") in ("pending", "in_progress"):
            item["status"] = "completed"
            item["ended_at"] = subtasks._now()
            item["evidence"] = (f"auto: {agent_type} {agent_id} returned, {n} calls, "
                                f"transcript {tpath}")
            if head_sha:
                item["evidence"] += f" sha {head_sha}"
            if rec is not None:
                item["evidence"] += (f" verdict={rec.get('verdict')} {rec.get('mode')} "
                                     f"{str(rec.get('sha', ''))[:12]}")

    subtasks.with_ledger(ledger, mutate)
    if held:
        record_note(NAME, f"held:{signal}", f"{held[0]} {first}", p.get("session_id"))  # the cause line fits the 160-char telemetry cap; the long record hint did not and cut the cause
    elif skipped:
        record_note(NAME, "skipped", f"{named} {skipped[0][0]}: {skipped[0][1]}", p.get("session_id"))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, _PAYLOAD if isinstance(_PAYLOAD, dict) else None, "open")
    sys.exit(0)
