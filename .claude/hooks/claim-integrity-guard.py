#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse hook (Write, Edit, MultiEdit, NotebookEdit, Bash, SendMessage): claim-audit integrity guard, slice S6 (REGISTERED AND ACTIVE).

Denies an agent write to the claim ledger directory, the kill-switch file and the seal key directory, a Bash command that is an explicit write form (redirect, tee, sed -i, cp, mv, rm, truncate, dd of=, touch, mkdir, install, rsync, ln, find -delete) naming one of those
markers, a `SendMessage` resume of a guarded downstream type and a Bash `claude --agent <guarded type>` launch that carry no
`claim_ids:` header with standing. Every other call is untouched and opens no ledger. The decision is `_claim_integrity.guard_decision` (pure, shared
with `claim_funnel.py replay`); this file is the shell: stdin, the static verdict (a call that needs no ledger is allowed before any lock and
creates nothing), the kill switch, `_claim_ledger.transact` (lock, read, decide, one append) and the deny JSON. A deny is exit 0 with
`hookSpecificOutput.permissionDecision = "deny"`; a plain allow prints nothing. Fails open on any exception and a kill by the timeout (a payload over the 8 MiB stdin cap is allowed with one recorded `hook_gap(field_unreadable)`); a lock
timeout, any other ledger fault (an unreadable or oversized ledger, a failed append, an unusable session id) and a crash of the decision lift only the two
ledger-reading rules (G11, DR-S6-17): a path or marker deny needs no ledger and stands without a row, with the fault named in its system message.
Registered in `.claude/settings.json` under PreToolUse.
"""

import json
import os
import sys
import time

NAME = "claim-integrity-guard"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_hook_error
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
    repeated denial of the same reason and lineage; the text as it is when anything fails."""
    try:
        import _claim_schema as S
        import _hook_errors
        return _hook_errors.repeat_form(NAME, payload, S.fit_message(result["text"], NAME, result.get("kind")))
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


def _lost_records(payload, deny=None, lead=""):
    """A spool write that failed leaves an allow with no recorded gap: say so. With a deny in hand the notice rides in its own systemMessage (after `lead`)."""
    mod = sys.modules.get("_claim_ledger")
    lost = mod.take_failures() if mod is not None else []
    if not lost:
        return False
    note = lead + " HOOK-ERROR %s record-lost: %s" % (NAME, lost[0])
    if deny is not None:
        emit_deny(deny, note, payload)
        return True
    hook_error(NAME, lost[0], payload if isinstance(payload, dict) else None, "open")
    return True


def _ledger_free_deny(lib, payload, v, ks):
    """The deny of a path or marker verdict `v` that needs no ledger (None: no verdict, an honoured kill switch, an unproved combination, any other kind)."""
    if lib is None or v is None or (ks and ks[0] and not lib.mode_guarded(payload, v)):
        return None
    try:
        return lib.static_deny(payload, v, os.environ)
    except Exception:
        return None


def _deny_with_fault(deny, fault, payload):
    """Record `fault` (the ledger fault that did not lift a ledger-free deny) and print `deny` with the fault named in its system message."""
    try:
        record_hook_error(NAME, fault, payload if isinstance(payload, dict) else None, "note")
    except Exception:
        pass
    emit_deny(deny, " HOOK-ERROR %s ledger-fault, the deny needs no ledger and stands: %s" % (NAME, type(fault).__name__), payload)


def _oversize_gap(exc):
    """A payload over the stdin cap cannot be judged: allow, but record `hook_gap(field_unreadable)` on the field the tool is judged by, read from the first bytes of the payload
    (session_id, cwd and tool_name come before the tool input). Not for a payload of a tool this hook does not decide, nor under an honoured kill switch. Never raises (R3-B-4)."""
    try:
        import _claim_stdin
        if not isinstance(exc, _claim_stdin.PayloadTooLarge):
            return
        import _claim_integrity as I
        import _claim_ledger as L
        stub = I.oversize_stub(exc.prefix)
        if stub is None:
            return
        root = L.project_root(I.usable_cwd(stub))
        now = time.time()
        ks = L.kill_switch_eval(root, "S6", now, sid=L.payload_sid(stub))
        if ks and ks[0]:
            return
        if L.session_ok(stub.get("session_id")):
            L.transact(root, stub["session_id"], lambda rows, fold: I.oversize_decision(stub, rows, fold, now, root, os.environ), now=now)
        else:
            L.unreadable(root, None, "session_id")
    except Exception:
        pass


def main() -> None:
    payload = None
    lib = v = ks = None
    try:
        fault_point(NAME)
        try:
            import _claim_stdin
            payload = _claim_stdin.read_payload(sys.stdin.buffer)
        except Exception as e:
            if type(e).__name__ == "EmptyPayload":
                return                                 # empty/blank stdin: no payload, a silent no-op
            _oversize_gap(e)
            hook_error(NAME, e, None, "open")
            return
        if not isinstance(payload, dict):
            hook_error(NAME, ValueError("hook payload is not a JSON object: " + type(payload).__name__), None, "open")
            return
        import _claim_integrity as I
        import _claim_ledger as L
        tool = I.classify(payload)
        if tool is None:
            return                                     # out of scope: untouched, no ledger read, none created
        root = L.project_root(I.usable_cwd(payload))      # a cwd over PATH_MAX is not walked (static_verdict records the gap)
        target_type = I.resolve_send_target(payload) if tool == "SendMessage" else None
        v = I.static_verdict(payload, root, os.environ, target_type)
        if v["kind"] == "none":
            return                                     # nothing to decide: no ledger is opened
        lib = I
        now = time.time()
        ks = L.kill_switch_eval(root, "S6", now, sid=L.payload_sid(payload))
        session = payload.get("session_id")
        errs, result = [], None
        if L.session_ok(session):
            result, _written = L.transact(
                root, session,
                lambda rows, fold: I.guard_decision(payload, rows, fold, now, root=root, ks=ks, env=os.environ, target_type=target_type, verdict=v),
                now=now, errors=errs)
        else:
            L.unreadable(root, None, "session_id")     # nothing to write a row to: the ledger-free rules below still apply
        if result is None:                             # lock timeout, any ledger fault or no usable session: the path and marker rules stand without a row (G11)
            result = _ledger_free_deny(I, payload, v, ks)
        deny = result if result and result.get("decision") == "deny" else None
        if errs and deny is None:
            hook_error(NAME, errs[0], payload, "open")
            return
        lead = ""
        if errs:
            lead = " HOOK-ERROR %s ledger-fault, the deny needs no ledger and stands: %s" % (NAME, type(errs[0]).__name__)
            try:
                record_hook_error(NAME, errs[0], payload, "note")
            except Exception:
                pass
        if not _lost_records(payload, deny, lead) and deny is not None:
            emit_deny(deny, lead, payload)
    except SystemExit:
        raise
    except Exception as e:
        deny = _ledger_free_deny(lib, payload, v, ks)
        if deny is not None:
            _deny_with_fault(deny, e, payload)
            return
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


if __name__ == "__main__":
    main()
    sys.exit(0)
