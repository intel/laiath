#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse hook (Agent, Task): claim-audit dispatch-step gate, slice S4 (registered in `.claude/settings.json`).

Denies a dispatch to a downstream type (the schema list `hold_types`: `implement`, `kernel-design-impl`, `kernel-implement`; other `downstream_known` values are informational labels only) while a blocking-class claim whose `downstream_agent` is that
type is not closed: the first deny opens the dispatch-step HOLD, a HOLD that T3 or C3 ended releases a reversible claim and leaves an
irreversible one under a standing deny (STEP-DROPPED) until it closes. The decision is `_claim_step.step_decision` (pure, shared with
`claim_funnel.py replay`); this file is the shell: stdin, the fast path (a call out of scope is allowed before any lock and creates nothing;
a session with no ledger file is decided like any other: the null check denies a downstream dispatch with no claim), kill switch, `_claim_ledger.transact` (lock, read, decide, one append) and the deny JSON. A deny is exit 0 with
`hookSpecificOutput.permissionDecision = "deny"`; an allow prints nothing. Fails open on any exception, a lock timeout and a kill by the
timeout (the harness treats a killed hook as no decision).
"""

import json
import os
import sys
import time

NAME = "claim-step-gate"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error
except Exception as _e:
    try:                                                 # N9: the gap record of this fail-open exit (the ledger library does not import the failed helper)
        import _claim_ledger as _L
        _L.import_gap(NAME, "helper-import", _e)
    except Exception:
        pass
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)


def _record_deny(payload, result):
    """One `hook.deny` telemetry line (`_hook_errors.record_deny`) for a deny this hook prints; an import or write failure changes nothing."""
    try:
        import _hook_errors
        _hook_errors.record_deny(NAME, "deny", payload, result["text"])
    except Exception:
        pass


def _fit(result, payload=None):
    """The deny text in the hook message contract, its DETAIL lines moved to a file when it runs long (playbook R12), in the repeat form (R4) for a
    repeated denial of the same reason and lineage; the text as it is when anything fails. `step_null_claims` is never shortened: its DETAIL
    names the claim that blocks this call (it changes with the ledger), and the repeat form drops a long DETAIL (harness-test #102: hours of
    retries on a bare `denied again`)."""
    try:
        import _claim_schema as S
        import _hook_errors
        text = S.fit_message(result["text"], NAME, result.get("kind"))
        if result.get("kind") == "step_null_claims":
            return text
        return _hook_errors.repeat_form(NAME, payload, text)
    except Exception:
        return result["text"]


def emit_deny(result, note="", payload=None):
    if payload is not None:                              # the hook's own deny paths pass the call's payload; a bare call records nothing
        _record_deny(payload, result)
    out = {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                  "permissionDecisionReason": _fit(result, payload)}}
    if note and note.strip():                            # only a closed fault line (HOOK-ERROR ...) rides as a systemMessage
        out["systemMessage"] = note.strip()[:200]
    sys.stdout.write(json.dumps(out) + "\n")


def _lost_records(payload, deny=None):
    """A spool write that failed leaves an allow with no recorded gap: say so. With a deny in hand the notice rides in its
    systemMessage, so the decision is never lost to it."""
    mod = sys.modules.get("_claim_ledger")
    lost = mod.take_failures() if mod is not None else []
    if not lost:
        return False
    if deny is not None:
        emit_deny(deny, " HOOK-ERROR %s record-lost: %s" % (NAME, lost[0]), payload)
        return True
    hook_error(NAME, lost[0], payload if isinstance(payload, dict) else None, "open")
    return True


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
        import _task_pointer as _tpp
        _tpp.set_payload(payload)
        import _claim_ledger as L
        import _claim_step as ST
        if ST.classify_step(payload) is None:
            return                                     # out of scope: untouched, no ledger read
        session = payload.get("session_id")
        root = L.project_root(ST.real_cwd(payload.get("cwd")))      # R2-ca2r2-1: the environment first (as the ledger does), else the walk of the REAL cwd (a symlinked cwd finds its project)
        if L.claim_audit_off(root):                    # mode off: pass silently, no null check, before any ledger write or kill-switch
            return
        if not L.session_ok(session):
            L.unreadable(root, None, "session_id")
            _lost_records(payload)
            return
        if not os.path.isdir(os.path.join(root, ".laiath")):
            return                                     # not a Laiath project (a cwd with no project): nothing to read, nothing is created there
        # No early return for a session with no ledger file (UD-1, G3, G8): the null check of `step_decision` is default-on for every
        # `null_check_types` (`implement`, `kernel-design-impl`, `kernel-implement`) type, and a session that never registered a claim is exactly the case it denies. An allow with nothing to
        # record appends nothing, so no ledger file appears for an allowed call; a deny records its one `step_denied` row.
        now = time.time()
        ks = L.kill_switch_eval(root, "S4", now, sid=L.payload_sid(payload))
        errs = []
        result, _written = L.transact(
            root, session,
            lambda rows, fold: ST.step_decision(payload, rows, fold, now, ks=ks, env=os.environ, root=root),
            now=now, errors=errs)
        if errs:
            hook_error(NAME, errs[0], payload, "open")
        deny = result if result and result.get("decision") == "deny" else None
        if not _lost_records(payload, deny) and deny is not None:
            fi_note = _flag_invalid_note(ks)
            if fi_note:
                try:
                    import _hook_errors
                    _hook_errors.record_note(NAME, "flag-invalid", fi_note)
                except Exception:
                    pass
            emit_deny(deny, payload=payload)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


def _flag_invalid_note(ks):
    """Telemetry note (record_note, nothing printed) when an invalid kill-switch entry was ignored and the gate denied."""
    if not isinstance(ks, tuple) or len(ks) < 3 or ks[0]:
        return ""
    for item in ks[2] or ():
        if isinstance(item, tuple) and len(item) >= 2 and item[0] == "bypass":
            d = item[1]
            if isinstance(d, dict) and d.get("kind") == "flag-invalid":
                return "flag-invalid ignored (gates stay ON)"
    return ""


if __name__ == "__main__":
    main()
    sys.exit(0)
