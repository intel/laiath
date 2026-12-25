#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse hook (SendMessage, SubagentHandback): message topology, rule card line RC16 (registered in `.claude/settings.json`).

Rule (RC16): a subagent may message its own direct child (downward, allowed) and its dispatcher or main (upward, allowed here and
held by `subagent-live-gate` while the sender has live work); main may message its own children (direct, depth-1 agents).
Sibling, grandparent, grandchild and unknown-meta targets are denied.

Where the dispatcher is knowable: not in the PreToolUse payload (it carries `agent_id`, `agent_type`, `transcript_path`, no parent field).
The platform records it in `<session transcript minus .jsonl>/subagents/agent-<id>.meta.json`: `spawnDepth` and `parentAgentId` (the
latter absent at depth 1, whose dispatcher is main). This hook reads that file for the caller and, for main's sends, for the target.

Fail modes (stated, tested):
  unknown caller parent (no transcript path, no meta, depth > 1 without `parentAgentId`) -> DENY a subagent's SendMessage, and a
      SubagentHandback that names a recipient: the gate cannot prove the target is the dispatcher, and a wrong message cannot be recalled.
  a SubagentHandback with no recipient field -> allow (the platform alone routes it to the dispatcher; nothing to check).
  main's target that resolves to no meta -> allow (the gate cannot prove a skipped level).
  malformed stdin, an internal exception -> allow (fail open, `hook_error`).
Stdlib plus the hooks folder (runs under `-I -S`). A deny is exit 0 with `permissionDecision = "deny"`; an allow prints nothing.
"""

import json
import os
import sys

NAME = "agent-message-topology-gate"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error
    import _sidechain
    import _subagent_live as _live
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

TOOLS = ("SendMessage", "SubagentHandback")


def decide(payload):
    """`None` to allow, else `(kind, what, next)`. Pure apart from small meta reads. A subagent's upward message (to its dispatcher or
    main) is allowed here; whether it is held while the sender has live background work is judged by `subagent-live-gate` (`classify`)."""
    tool = payload.get("tool_name")
    if tool not in TOOLS:
        return None
    ti = payload.get("tool_input")
    ti = ti if isinstance(ti, dict) else {}
    to = _live.target_of(ti)
    is_sub, aid, _atype, tp = _sidechain.resolve_sidechain(payload)
    sdir = _live.subagents_dir(payload.get("transcript_path") if not tp else tp) or _live.subagents_dir(payload.get("transcript_path"))
    if not is_sub:
        if tool == "SubagentHandback" or to is None or _live.is_main_name(to):
            return None
        meta = _live.read_meta(sdir, _live.ident(to))
        if meta is not None and meta.get("spawnDepth") not in (None, 1):
            return ("skip_level", f"{to} is not your direct child (spawnDepth {meta.get('spawnDepth')}); main messages only the agents it launched.",
                    "message the direct child that launched it, or read its report.")
        return None
    kind = _live.classify(payload)
    if kind in ("downward", "upward"):
        return None
    if kind == "unknown":
        return ("unknown_dispatcher", "your dispatcher cannot be determined (no subagent meta with a parent), so the target cannot be proved to be it or your child.",
                "end your turn with your final report; the platform delivers it to your dispatcher.")
    parent = _live.dispatcher_of(sdir, aid)
    shown = "main" if parent == "main" else parent
    return ("not_in_chain", f"messages follow the dispatch chain; siblings and level-skipping targets are denied. Allowed targets: your dispatcher ({shown}) "
            f"and agents you launched; target {to if to is not None else '(none)'} is a sibling, a grandparent, a grandchild or no agent.",
            f"send to {shown} or to a direct child, or end your turn with your final report; return anything for another agent to {shown}.")


def emit_deny(kind, what, nxt, payload):
    text = "\n".join((f"{NAME}: denied ({kind}) — {what}", f"NEXT: {nxt}",
                      "STOP: a denied call is not retried with another target or tool; return your result to your dispatcher."))
    try:
        import _hook_errors
        text = _hook_errors.repeat_form(NAME, payload, text)
        _hook_errors.record_deny(NAME, "deny", payload, text)
    except Exception:
        pass
    sys.stdout.write(json.dumps({
        "hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": text},
    }) + "\n")


def main() -> None:
    payload = None
    try:
        fault_point(NAME)
        try:
            import _claim_stdin
            payload = _claim_stdin.read_payload(sys.stdin.buffer)
        except Exception as e:
            if type(e).__name__ == "EmptyPayload":
                return                                 # empty/blank stdin: no payload, a silent no-op
            hook_error(NAME, e, None, "open")
            return
        if not isinstance(payload, dict):
            hook_error(NAME, ValueError("hook payload is not a JSON object"), None, "open")
            return
        res = decide(payload)
        if res:
            emit_deny(res[0], res[1], res[2], payload)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


if __name__ == "__main__":
    main()
    sys.exit(0)
