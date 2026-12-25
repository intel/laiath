#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse hook (SubagentHandback, and an upward SendMessage): claim-audit handback gate, slice S3 (registered in `.claude/settings.json`).

Denies an author subagent's `SubagentHandback` call while a claim of the caller's OWN owner is REGISTERED, PENDING or UNRESOLVED: the
hand-back would end the run with that claim unaudited and the one-shot report spent. The decision is `_claim_author.handback_decision`
(pure decision); this file is the shell: stdin, kill switch S3, `_claim_ledger.transact` (lock, read, decide, one append), the deny JSON
and a once-per-owner canary event `claim.handback_gate_checked`.

Exemption: a caller that is not an author subagent (main, a reviewer, a payload with no sidechain fields) is allowed untouched, before the ledger lock is taken (avoids lock contention on seat hand-backs); an author
with no open claim is allowed (an author with an empty ledger is allowed: accepted risk); a `waiting` return with a live
non-audit child is allowed. Bound: `C10_handback_denies` denies per set of open claims (1 when every open claim is UNRESOLVED), then
the call is allowed with a `hook_gap(handback_gate_ceiling)` row.

Kill switch S3 turns this gate off together with `claim-author-hold` (the Stop hold is off too). Rollback: remove the settings entry
(the schema text line stays valid, it names the Stop rule). Fails open on any exception, a malformed or empty stdin, an unreadable root,
a ledger lock timeout and a kill by the timeout (`hook_timeouts_s["claim-handback-gate"]`, pinned by `claim_schema.json`
`constants_version`; see the hooks-governance rules). A deny is exit 0 with `hookSpecificOutput.permissionDecision = "deny"`; an allow prints
nothing and never prints `additionalContext`. Stdlib plus the hooks folder only (runs under `-I -S`).
"""

import json
import os
import sys
import time

NAME = "claim-handback-gate"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error
except Exception as _e:
    try:
        import _claim_ledger as _L
        _L.import_gap(NAME, "helper-import", _e)
    except Exception:
        pass
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

CANARY = "claim.handback_gate_checked"
# HOOK-CHANGE-TRIAGE 2026-11-29 handback-lock-wait: claim-handback-gate.py waits HANDBACK_LOCK_WAIT_S for the ledger lock instead of the shared 3 s;
# failure was "a hand-back that lost the 3 s ledger lock failed open and ran undecided"; verdict: HOOK-WRONG;
# evidence: claim-verdict-recorder.py VERDICT_LOCK_WAIT_S precedent; action: hook fixed.
# Lock wait of this gate alone. A hand-back that loses the lock fails open (`hook_error`, no decision), so an author could hand back with an
# open claim. Seats and authors stop together and each locked transaction costs 2-4 s on a large ledger, so the shared `lock_wait_s` (3 s)
# is too short. Must stay below the hook `timeout` (15 s, settings.json, PreToolUse `SendMessage|SubagentHandback`) minus the gate's own
# work (dispatcher-liveness read, one transaction, the canary): wait + 4 s <= 15 s. The ledger hook `claim-handback-ledger.py` keeps the shared wait.
HANDBACK_LOCK_WAIT_S = 10.0


def _fit(result, payload=None):
    """The deny text in the hook message contract (`fit_message`), in the repeat form for a repeated denial; the text as it is on any failure."""
    try:
        import _claim_schema as S
        import _hook_errors
        text = S.fit_message(result["text"], NAME, result.get("kind"))
        return _hook_errors.repeat_form(NAME, payload, text)
    except Exception:
        return result["text"]


def _record_deny(payload, text):
    try:
        import _hook_errors
        _hook_errors.record_deny(NAME, "deny", payload, text)
    except Exception:
        pass


def emit_deny(result, payload):
    text = _fit(result, payload)
    _record_deny(payload, text)
    sys.stdout.write(json.dumps({
        "hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                               "permissionDecisionReason": text},
    }) + "\n")


# HOOK-CHANGE-TRIAGE hook-message-contract: SendMessage branch gets its own kinds; failure was "upward message refused with hand-back wording"; verdict: HOOK-WRONG; evidence: the SendMessage branch refused an upward message with hand-back wording.
def _upward_result(result):
    """The deny of an upward SendMessage in its own kinds (`upward_message_open`, `upward_message_none`; "Message refused ..." wording): the
    same decision, only the text differs from the SubagentHandback deny. Total: any failure returns the result unchanged."""
    try:
        import re
        import _claim_author as A
        import _claim_schema as S
        sch = S.schema()
        text = result["text"]
        if result.get("kind") != "handback_open":
            return result
        head = "claim-handback-gate: denied (handback_open) \u2014 "
        if not text.startswith(head):
            return result
        body = text[len(head):]
        cause_t = sch["deny_text"]["handback_open"][0]
        m = re.match("^" + re.escape(cause_t).replace(re.escape("{states}"), "(?P<states>.*?)") + "$", body.split("\n", 1)[0])
        if m:
            kind = "upward_message_open"
            cause = sch["deny_text"][kind][0].replace("{states}", m.group("states"))
        elif body.startswith(A.NO_CLAIM_CAUSE):
            kind = "upward_message_none"
            cause = sch["deny_text"][kind][0]
        else:
            return result
        if kind == "upward_message_none":
            fix = sch["deny_text"][kind][1]
        else:
            nxt = text.split("\n")[1] if text.count("\n") else ""
            if not nxt.startswith("NEXT: "):
                return result
            fix = nxt[len("NEXT: "):].replace("hand back after the verdict", "send the message after the verdict")
        text = S.contract_message("claim-handback-gate", "denied", kind, cause, fix)
        out = dict(result)
        out["kind"] = kind
        out["text"] = text
        return out
    except Exception:
        return result


def _canary_seen(root, session, aid):
    for d in (os.path.join(root, "telemetry_local"), os.path.join(root, ".laiath", "telemetry")):
        ep = os.path.join(d, "events.ndjson")
        if not os.path.isfile(ep):
            continue
        try:
            import _safe_io as IO
            raw, cut = IO.read_tail(ep, 4 * 1024 * 1024)
            text = (raw.partition(b"\n")[2] if cut else raw).decode("utf-8", "replace")
            for ln in text.splitlines():
                if CANARY not in ln:
                    continue
                try:
                    ev = json.loads(ln)
                except (ValueError, RecursionError):
                    continue
                if isinstance(ev, dict) and ev.get("event_name") == CANARY and ev.get("session_id") == session \
                        and ev.get("agent_id") == aid:
                    return True
        except Exception:
            continue
    return False


def _canary(root, session, payload, now):
    """One `claim.handback_gate_checked {agent_type}` per owner (session + agent id) for an author caller; a failure changes nothing."""
    try:
        import _claim_schema as S
        import _hook_errors
        import _sidechain
        is_sub, aid, atype, _tp = _sidechain.resolve_sidechain(payload)
        if not is_sub or not atype or atype not in S.schema()["author_agents"]:
            return
        aid = aid or "agent-unknown"
        if _canary_seen(root, session, aid):
            return
        _hook_errors.append_event(root, {
            "event_name": CANARY,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            "session_id": session,
            "agent_id": aid,
            "agent_type": atype,
            "data": {"agent_type": atype},
        })
    except Exception:
        pass


def _is_author_caller(payload):
    """True when the caller is an author subagent; True on any doubt (the decision function then settles it under the lock)."""
    try:
        import _claim_schema as S
        import _sidechain
        is_sub, _aid, atype, _tp = _sidechain.resolve_sidechain(payload)
        return bool(is_sub) and atype in S.schema()["author_agents"]
    except Exception:
        return True


def _dlive(payload, root, now):
    """Dispatcher-liveness predicate for the caller (view key `dispatcher_live` shape: `claim id -> (live, dead)`), read from the author's own
    transcript tail as the dispatcher's caller, loaded before the ledger lock. Total: any failure is None (the old policy applies)."""
    try:
        import _claim_stop as CS
        import _sidechain
        import _subagent_live as SL
        from _option_pipeline import read_tail
        _is, _aid, _t, tp = _sidechain.resolve_sidechain(payload)
        sdir = SL.subagents_dir(tp or payload.get("transcript_path"))
        own = os.path.join(sdir, "agent-%s.jsonl" % _aid) if sdir and _aid else None
        tp = own if own and os.path.isfile(own) else tp
        entries = read_tail(tp)[0] if tp else []
        pred = CS._default_dispatcher_pred(payload, root, now, caller_entries=entries, sdir=sdir)
        pred("")                            # load the claim files now, outside the lock
        return pred
    except Exception:
        return None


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
        tool = payload.get("tool_name")
        if tool not in ("SubagentHandback", "SendMessage"):
            return
        if tool == "SendMessage":
            import _subagent_live as SL
            if SL.classify(payload) != "upward":
                return      # only the upward message (the platform's handback-send-enforce path) is judged like a hand-back; downward and unknown pass
        import _claim_ledger as L
        import _claim_author as A
        import _claim_step as ST
        session = payload.get("session_id")
        root = L.project_root(ST.real_cwd(payload.get("cwd")))
        if L.claim_audit_off(root):                    # mode off: pass silently, before any ledger write or kill-switch
            return
        if not L.session_ok(session):
            L.unreadable(root, None, "session_id")
            return
        if not os.path.isdir(os.path.join(root, ".laiath")):
            return
        if not _is_author_caller(payload):
            return          # a non-author (a seat, main) needs no ledger lock; taking it only added contention and lock-timeout hook errors
        now = time.time()
        ks = L.kill_switch_eval(root, "S3", now, sid=L.payload_sid(payload))
        errs = []
        dlive = _dlive(payload, root, now)
        result, _written = L.transact(
            root, session,
            lambda rows, fold: A.handback_decision(payload, rows, fold, now, ks, dlive),
            wait=HANDBACK_LOCK_WAIT_S, now=now, errors=errs)
        if errs:
            hook_error(NAME, errs[0], payload, "open")
        if result is None:
            hook_error(NAME, RuntimeError("ledger transact returned no result (lock timeout or I/O)"), payload, "open")
            return
        if result.get("why") != "not-author":
            _canary(root, session, payload, now)
        if result.get("decision") == "deny":
            emit_deny(_upward_result(result) if tool == "SendMessage" else result, payload)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


if __name__ == "__main__":
    main()
    sys.exit(0)
