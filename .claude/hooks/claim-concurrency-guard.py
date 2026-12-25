#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse hook (Agent, Task): claim-concurrency-guard (registered in `.claude/settings.json`).

Keeps room for the claim-audit seats under the platform concurrent-subagent cap. The audit dispatcher and its `seat_cap` reviewer seats
count against the same cap as the authors, so a caller that fills the cap with its own children leaves the dispatcher unable to launch
("Concurrent subagent limit reached"). For a launch of any type except `claim-audit-dispatcher` / `claim-reviewer`, this hook counts the caller's
live non-audit children (`_subagent_live.live_children`) and denies when `live + 1 + AUDIT_RESERVE > cap`, `AUDIT_RESERVE` = 1 dispatcher +
the schema constant `seat_cap`, `cap` = env `LAIATH_SUBAGENT_CAP` (default 20; a malformed or non-positive value uses 20).
Claim-audit mode `full` only: with the mode off the hook allows silently. Fails open on any exception (an unreadable transcript included);
an allow prints nothing. A deny is exit 0 with `hookSpecificOutput.permissionDecision = "deny"`.
"""

import json
import os
import sys
import time

NAME = "claim-concurrency-guard"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

CAP_ENV = "LAIATH_SUBAGENT_CAP"
DEFAULT_CAP = 20
AUDIT_TARGETS = ("claim-audit-dispatcher", "claim-reviewer")

# HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard: claim-concurrency-guard.py added (the guard that keeps room for the audit seats);
# failure was "Concurrent subagent limit reached: the claim-audit dispatcher cannot launch"; verdict: HOOK-WRONG;
# evidence: docs/harness/claim-audit-hook-gate-mechanism.md:187 (audit seat budget); action: hook fixed.
# HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard-kill-switch: claim-concurrency-guard.py `decide` now honours the S1 kill switch (L.kill_switch_eval) like claim-dispatch-gate.py:316;
# failure was "none (guard denied under CLAIM_GATE_BYPASS=S1, switch ignored)"; verdict: HOOK-WRONG;
# evidence: .claude/hooks/claim_promotion.json (S1 lists this hook), .claude/hooks/claim-dispatch-gate.py:316; action: hook fixed.


def cap_value(env=None):
    """The platform subagent cap this hook plans against: env `LAIATH_SUBAGENT_CAP`, else 20 (a malformed or non-positive value is 20)."""
    env = os.environ if env is None else env
    try:
        v = int(str(env.get(CAP_ENV, "")).strip())
    except (ValueError, TypeError):
        return DEFAULT_CAP
    return v if v > 0 else DEFAULT_CAP


def audit_reserve():
    """Slots kept free: the dispatcher plus the `seat_cap` reviewer seats (the schema constant; no second copy)."""
    import _claim_schema as S
    return 1 + int(S.const("seat_cap"))


def _live_count(payload):
    """Number of live non-audit background children of the caller. Raises on an unreadable transcript (the caller fails open)."""
    import _sidechain
    import _subagent_live as L
    from _option_pipeline import read_tail
    is_sub, aid, _atype, tp = _sidechain.resolve_sidechain(payload)
    tp = tp or payload.get("transcript_path")
    sdir = L.subagents_dir(tp)
    own = None
    if is_sub and aid:
        own = aid
        own_tp = os.path.join(sdir, "agent-%s.jsonl" % aid) if sdir else None
        tp = own_tp if own_tp and os.path.isfile(own_tp) else tp
    if not isinstance(tp, str) or not tp:
        return 0                                                 # no transcript named: nothing to count
    entries, _trunc = read_tail(tp)                              # OSError for an unreadable file
    ids = L.live_children(entries, None, {}, sdir, own)
    ids = L.live_children(entries, None, {i: L.read_meta(sdir, i) for i in ids}, sdir, own)
    return len(ids)


def decide(payload, live_fn=None):
    """None to allow, else `{"kind", "text"}` for a deny."""
    if payload.get("tool_name") not in ("Agent", "Task"):
        return None
    ti = payload.get("tool_input")
    raw = ti.get("subagent_type") if isinstance(ti, dict) else None
    target = raw.strip().lower().rsplit(":", 1)[-1] if isinstance(raw, str) else ""
    if target in AUDIT_TARGETS:
        return None                                              # the audit launches always pass: they use the reserve
    import _claim_ledger as L
    import _claim_step as ST
    root = L.project_root(ST.real_cwd(payload.get("cwd")))
    if L.claim_audit_off(root):
        return None
    if L.kill_switch_eval(root, "S1", time.time(), sid=L.payload_sid(payload))[0]:
        return None                                              # the S1 kill switch (flag, CLAIM_GATE_BYPASS, .claim-gates-off) releases this guard
    reserve = audit_reserve()
    cap = cap_value()
    live = (live_fn or _live_count)(payload)
    if live + 1 + reserve <= cap:
        return None
    import _claim_schema as S
    cause = ("a launch would leave no room for the claim-audit seats under the subagent cap: live=%d own children, reserve=%d "
             "(1 claim-audit-dispatcher + %d reviewer seats), cap=%d; the cap counts the dispatcher and the seats with the authors."
             % (live, reserve, reserve - 1, cap))
    fix = ("wait for a running child to finish by ending the turn (its completion wakes you), then launch; the cap is env %s "
           "(default %d) and is not stored in any repo file." % (CAP_ENV, DEFAULT_CAP))
    return {"kind": "audit_seats_reserved", "text": S.contract_message(NAME, "denied", "audit_seats_reserved", cause, fix)}


def emit_deny(result, payload=None):
    text = result["text"]
    try:
        import _claim_schema as S
        import _hook_errors
        _hook_errors.record_deny(NAME, "deny", payload, text)
        text = _hook_errors.repeat_form(NAME, payload, S.fit_message(text, NAME, result.get("kind")))
    except Exception:
        pass
    sys.stdout.write(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                                        "permissionDecisionReason": text}}) + "\n")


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
            hook_error(NAME, ValueError("hook payload is not a JSON object: " + type(payload).__name__), None, "open")
            return
        res = decide(payload)
        if res is not None:
            emit_deny(res, payload)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


if __name__ == "__main__":
    main()
    sys.exit(0)
