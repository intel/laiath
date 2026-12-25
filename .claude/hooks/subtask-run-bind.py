#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PostToolUse hook (matcher Agent): bind a background agent run to the ledger item its dispatch names.

An async Agent launch (`tool_response.status == "async_launched"`, `tool_response.agentId`) whose prompt carries a standalone
`SUBTASK: t<N>` line gets one entry in that item's `runs` list: `{id, kind: "agent", agent_type, state: "live", at}`,
replaced by id, newest last, at most 8. `subtask-autoclose.py` marks it done when the agent returns; the Stop hook
(`bound_wait_state`) judges a wait line against it. No ledger, no item, a cancelled item or any other payload: no write.
Prints nothing, exits 0, fails open.
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    from _hook_errors import fault_point, hook_error
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR subtask-run-bind helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "subtask-run-bind"
SUBTASK_RE = re.compile(r"^\s*SUBTASK:\s*(t\d+)\b", re.M)
MAX_RUNS = 8
_PAYLOAD = None


def main():
    global _PAYLOAD
    try:
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
    except Exception as e:
        hook_error(NAME, e, None, "open")
    if not raw.strip():
        return      # empty stdin carries no payload: silent no-op, not a fault
    try:
        p = json.loads(raw)
    except Exception as e:
        hook_error(NAME, e, None, "open")
    _PAYLOAD = p
    fault_point(NAME)
    if not isinstance(p, dict):
        return
    tr = p.get("tool_response") if isinstance(p.get("tool_response"), dict) else {}
    ti = p.get("tool_input") if isinstance(p.get("tool_input"), dict) else {}
    aid = tr.get("agentId")
    if tr.get("status") != "async_launched" or not isinstance(aid, str) or not aid.strip():
        return
    prompt = ti.get("prompt")
    m = SUBTASK_RE.search(prompt) if isinstance(prompt, str) else None
    if not m:
        return
    aid = aid.strip()[:120]
    atype = ti.get("subagent_type") if isinstance(ti.get("subagent_type"), str) else "agent"
    root = os.environ.get("CLAUDE_PROJECT_DIR") or p.get("cwd") or os.getcwd()
    sys.path.insert(0, os.path.join(HERE, "..", "..", ".laiath", "scripts"))  # the hook tree's own scripts, as subtask-autoclose
    import subtasks
    os.chdir(root)  # ledger resolution walks up from cwd
    try:
        ledger = subtasks.resolve_subtasks_file()
    except subtasks.SubtasksError:
        return
    if not ledger.is_file():
        return
    label = m.group(1)
    try:
        pre = subtasks.load_ledger(ledger).get("items", {}).get(label)
    except Exception:
        return
    if not isinstance(pre, dict) or pre.get("status") == "cancelled":
        return      # with_ledger saves on every call: decide before it, so a no-write case leaves the file untouched

    def mutate(data):
        item = data.get("items", {}).get(label)
        if not isinstance(item, dict) or item.get("status") == "cancelled":
            return
        runs = [r for r in (item.get("runs") or []) if isinstance(r, dict) and r.get("id") != aid]
        runs.append({"id": aid, "kind": "agent", "agent_type": atype, "state": "live", "at": subtasks._now()})
        item["runs"] = runs[-MAX_RUNS:]

    subtasks.with_ledger(ledger, mutate)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, _PAYLOAD if isinstance(_PAYLOAD, dict) else None, "open")
    sys.exit(0)
