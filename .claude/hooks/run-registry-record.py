#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse (Agent|Bash), PostToolUse (Bash|Agent|SendMessage|TaskStop), SubagentStart and SubagentStop hook: record background runs in the per-session run registry.

Writes launch rows for async Agent launches (with or without a `SUBTASK:` line), SendMessage resumes (`resumedAgentId`) and background
or moved-to-background Bash commands, and a stop row at a final SubagentStop. Additions: a PreToolUse `pending` launch row (id
`tu:<tool_use_id>`, closed by a stop row written by the PostToolUse of the same call), a SubagentStart launch row (`via=start`, no owner)
and a TaskStop stop row (`via=stop-tool`). Never denies, prints nothing, exits 0, fails open.
Row format and bounds: `_run_registry.py`.
"""

import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    from _hook_errors import fault_point, hook_error
    import _run_registry as reg
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR run-registry-record helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "run-registry-record"
SUBTASK_RE = re.compile(r"^\s*SUBTASK:\s*(t\d+)\b", re.M)
_PAYLOAD = None


def _strings(v, depth=0):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict) and depth < 3:
        for x in v.values():
            yield from _strings(x, depth + 1)
    elif isinstance(v, list) and depth < 3:
        for x in v[:20]:
            yield from _strings(x, depth + 1)


def _id(v):
    return v.strip()[:120] if isinstance(v, str) and v.strip() else None


def _read_payload():
    raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
    if not raw.strip():
        sys.exit(0)                                # empty/blank stdin: no payload, a silent no-op
    return json.loads(raw)


def _row(ev, kind, rid, owner, **kw):
    r = {"v": 1, "ts": round(time.time(), 3), "ev": ev, "kind": kind, "id": rid, "owner": owner}
    r.update({k: v for k, v in kw.items() if v})
    return r


def _shell_row(p, ti, tr, owner):
    texts = list(_strings(tr))
    bg = ti.get("run_in_background") is True
    if not bg and not tr.get("backgroundTaskId") and not any("background" in t for t in texts):
        return None                                # a moved shell with empty stdout carries only backgroundTaskId
    from _option_pipeline import _BG_SHELL_LAUNCH_RE
    from _subagent_live import _OUT_PATH_RE
    rid, moved, out = _id(tr.get("backgroundTaskId")), False, None
    for t in texts:
        # anchored at the start of the result text: a foreground command that merely prints or greps the launch wording (a test run,
        # a source listing) must not record a phantom shell
        m = _BG_SHELL_LAUNCH_RE.match(t.lstrip())
        if m:
            moved = moved or "moved to the background" in m.group(0)
            rid = rid or _id(m.group(1))
            pm = _OUT_PATH_RE.search(t)
            if pm and not out and '"' not in pm.group(1) and "'" not in pm.group(1):
                out = pm.group(1)
    if not rid or not (bg or moved or tr.get("backgroundTaskId")):
        return None
    if rid and not out:
        # the launch wording with the output path is in the message content (the transcript), not in toolUseResult
        from _subagent_live import shell_out_from_transcript
        got = shell_out_from_transcript([p.get("agent_transcript_path"), p.get("transcript_path")], rid)
        if isinstance(got, str) and '"' not in got and "'" not in got:
            out = got
    return _row("launch", "shell", rid, owner, out=out, via="moved" if moved and not bg else "launch")


def _pre_row(p, tool, ti, owner):
    """PreToolUse: a `pending` launch row for an Agent call or a background Bash call; None when the payload has no tool_use_id."""
    # Step 0: PreToolUse and PostToolUse payloads carry `tool_use_id` (transcript tool_use blocks carry `id`; _claim_ledger.py:95 reads
    # the payload field and treats its absence as a gap), so a missing id writes nothing and the registry stays as before.
    tu = _id(p.get("tool_use_id"))
    if not tu:
        return None
    if tool == "Agent":
        kind = "agent"
    elif tool == "Bash" and ti.get("run_in_background") is True:
        kind = "shell"
    else:
        return None
    return _row("launch", kind, "tu:" + tu[:100], owner, via="pending")


def rows_of(p):
    """The rows one hook payload yields, in append order (stop of the call's `pending` id first). Total for a dict payload; the shadow
    script (`.laiath/scripts/run_registry_shadow.py`) calls it with payloads rebuilt from a transcript."""
    out = []
    owner = _id(p.get("agent_id"))
    tool = p.get("tool_name")
    ti = p.get("tool_input") if isinstance(p.get("tool_input"), dict) else {}
    tr = p.get("tool_response") if isinstance(p.get("tool_response"), dict) else {}
    row = None
    event = p.get("hook_event_name")
    if event == "PreToolUse":
        row = _pre_row(p, tool, ti, owner)
    elif event == "SubagentStart":
        # Step 0: the SubagentStart payload names the NEW agent in `agent_id` / `agent_type` and no parent (the hook
        # payload fields used in option-pipeline-conduct.py are session_id, agent_id, agent_type, source); the owner is therefore unknown and the
        # row has none; the PostToolUse launch row of the parent supplies the owner (merge in `_run_registry.live_rows`).
        aid = _id(p.get("agent_id"))
        at = p.get("agent_type")
        if aid:
            row = _row("launch", "agent", aid, None, atype=at[:60] if isinstance(at, str) else None, via="start")
    elif tool == "TaskStop":
        # Step 0: corpus TaskStop success result is {message, task_id, task_type, command} and the input is {task_id}; an error result
        # (tool disabled) has no task_id. `Monitor` is not recorded: its input is a shell command with no task id, and no corpus row holds
        # a successful Monitor result, so no close id can be taken from it.
        tid = _id(tr.get("task_id"))                   # only a success result (it echoes task_id) closes the id
        if tid:
            row = _row("stop", "agent", tid, None, via="stop-tool")
    elif tool is None and (p.get("hook_event_name") == "SubagentStop" or "agent_transcript_path" in p):
        aid = _id(p.get("agent_id"))
        if aid:
            from _subagent_live import stop_live_ids
            if not stop_live_ids(p):
                row = _row("stop", "agent", aid, None)
    elif tool == "Agent":
        aid = _id(tr.get("agentId"))
        if tr.get("status") == "async_launched" and aid:
            prompt = ti.get("prompt")
            m = SUBTASK_RE.search(prompt) if isinstance(prompt, str) else None
            atype = ti.get("subagent_type") if isinstance(ti.get("subagent_type"), str) else "agent"
            row = _row("launch", "agent", aid, owner, atype=atype[:60], item=m.group(1) if m else None, via="launch")
    elif tool == "SendMessage":
        from _subagent_live import target_of, is_main_name
        to = target_of(ti)
        rid = _id(tr.get("resumedAgentId"))
        if to and not is_main_name(to) and rid:
            row = _row("launch", "agent", rid, owner, via="resume")
    elif tool == "Bash":
        row = _shell_row(p, ti, tr, owner)
    elif tool == "Workflow":
        # a Workflow launch result is {status: async_launched, taskId, taskType: local_workflow}; its completion arrives as a task notification
        wid = _id(tr.get("taskId"))
        if tr.get("status") == "async_launched" and wid:
            row = _row("launch", "agent", wid, owner, atype="workflow", via="launch")
    if event == "PostToolUse" and tool in ("Agent", "Bash") and (tool == "Agent" or ti.get("run_in_background") is True):
        tu = _id(p.get("tool_use_id"))
        if tu:                                     # close the PreToolUse `pending` row of this call before its own launch row
            out.append(_row("stop", "agent" if tool == "Agent" else "shell", "tu:" + tu[:100], None))
    if row is not None:
        out.append(row)
    return out


def main():
    global _PAYLOAD
    try:
        p = _read_payload()
    except Exception as e:
        hook_error(NAME, e, None, "open")
    _PAYLOAD = p
    fault_point(NAME)
    if not isinstance(p, dict):
        return
    sid = p.get("session_id")
    if reg.path_of("x", sid) is None:
        return
    root = os.environ.get("CLAUDE_PROJECT_DIR") or p.get("cwd") or os.getcwd()
    for row in rows_of(p):
        reg.append(root, sid, row)
    reg.sweep(root)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, _PAYLOAD if isinstance(_PAYLOAD, dict) else None, "open")
    sys.exit(0)
