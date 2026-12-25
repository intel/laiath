#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse hook (SendMessage, SubagentHandback): upward live-work hold (registered in `.claude/settings.json`).

A subagent's UPWARD message (to its dispatcher or main, or a hand-back) is denied while it has a live non-audit child or background
task (`upward_background_live`), and a second hand-back after a delivered one is denied (`handback_spent`). Downward messages, main
and every exception path pass (fail-open). The hold is bound by wall clock only (`T5_bg_hold_s`); at 0 left the gate allows.
Stateless, no ledger. Silent on pass. Stdlib plus the hooks folder (runs under `-I -S`).
"""

import json
import os
import sys
import time

NAME = "subagent-live-gate"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error
    import _sidechain
    import _subagent_live as L
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

TOOLS = ("SendMessage", "SubagentHandback")


def _text(kind, **kw):
    try:
        import _claim_schema as S
        cause, fix = S.schema()["deny_text"][kind]
    except Exception:
        cause, fix = {
            "upward_background_live": ("Hand-back refused: background task {ids} still runs.",
                                       "Do not hand back; end your turn with an EMPTY reply and wait: the completion wakes you with its result, then hand back."),
            "handback_spent": ("Your hand-back was already delivered and no new message reached you since.",
                               "Send no other; if a new message came after it, answer it in plain text and end the turn."),
        }[kind]
    if kind == "handback_spent":
        fix = ("send no other hand-back; if a new message came after it, answer it in plain text, "
               "then end your turn with an EMPTY reply and wait.")
    try:
        return cause.format(**kw), fix.format(**kw)
    except Exception:
        return cause, fix


def decide(payload, now=None):
    """None to allow, else (kind, what, next)."""
    tool = payload.get("tool_name")
    if tool not in TOOLS:
        return None
    is_sub, aid, _atype, tp = _sidechain.resolve_sidechain(payload)
    if not is_sub or not aid:
        return None
    if L.classify(payload) != "upward":
        return None
    sdir = L.subagents_dir(tp or payload.get("transcript_path"))
    own = os.path.join(sdir, "agent-%s.jsonl" % aid) if sdir else None
    tp = own if own and os.path.isfile(own) else tp
    if not tp:
        return None
    if tool == "SubagentHandback":
        import _handback
        tuid = payload.get("tool_use_id")
        if _handback.delivery(tp, tuid if isinstance(tuid, str) and tuid else None, strict=True)["state"] == "delivered":
            what, nxt = _text("handback_spent")
            return ("handback_spent", what, nxt)
    from _option_pipeline import read_tail
    entries, _trunc = read_tail(tp)
    ids = L.live_children(entries, None, {}, sdir, aid)
    metas = {i: L.read_meta(sdir, i) for i in ids}
    ids = L.live_children(entries, None, metas, sdir, aid)
    if not ids:
        return None
    ts = L.launch_ts(entries, ids)
    if ts is None:
        ts = L.launch_ts(entries, ids, loose=True)
    if ts is None:
        # Unknown launch time = bound unknown = treated as spent (allow). The author hold anchors such a child on its row store
        # (`_claim_author._bg_anchor_left`); this gate is stateless and has no row to anchor on, and a wall bound never restarts per stop.
        return None
    left = L.bound_left(ts, time.time() if now is None else now)
    if left <= 0:
        return None
    what, nxt = _text("upward_background_live", ids=", ".join(ids), left=int(left))
    return ("upward_background_live", what, nxt)


def emit_deny(kind, what, nxt, payload):
    try:
        import _hook_errors as _he
        tier = _he.tier_prefix("RC23")
        if tier:
            what = tier + " " + what
    except Exception:
        pass
    text = f"{what}\nNEXT: {nxt}"
    try:
        import _claim_schema as S
        text = S.contract_message(NAME, "denied", kind, what, nxt)
    except Exception:
        pass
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
