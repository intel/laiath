#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse hook (Agent, Task): claim-audit positive downstream gate, slice S7 (registered in `.claude/settings.json`).

Gates a dispatch to a guarded downstream type (the schema list `guarded_downstream_set`: `kernel-design-impl`, `kernel-implement`): it is
allowed only when its citation (`_claim_cite.cited_ids`: a first non-blank prompt line `claim_ids: c1,c2` or the `## Claims` section of a `wp/` or `fix/` brief named in the prompt) lists a claim that is a current PASS for that type, and then it carries the `VERIFIED CLAIMS`
block built from the ledger (added by `updatedInput` where that delivery is proved, else denied once with the exact block). Every other call
is untouched and opens no ledger. The decision is `_claim_pass_gate.pass_gate_decision` (pure, shared with `claim_funnel.py replay`); this
file is the shell: stdin, the fast path (a call out of scope is allowed before any lock and creates nothing), kill switch,
`_claim_ledger.transact` (lock, read, decide, one append), the deny JSON and the `updatedInput` allow JSON. A deny is exit 0 with
`hookSpecificOutput.permissionDecision = "deny"`; a plain allow prints nothing. Fails open on any exception, a lock timeout and a kill by the
timeout (the harness treats a killed hook as no decision).
"""

import json
import os
import sys
import time

NAME = "claim-pass-gate"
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
    repeated denial of the same reason and lineage; the text as it is when anything fails."""
    try:
        import _claim_schema as S
        import _hook_errors
        fitted = S.fit_message(result["text"], NAME, result.get("kind"))
        if result.get("kind") == "supplement_fallback":      # the deny carries the supplement to send once: never shortened to a delta
            return fitted
        return _hook_errors.repeat_form(NAME, payload, fitted)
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


def emit_allow_updated(result, note=""):
    out = {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow",
                                  "updatedInput": result["updated_input"]}}
    if note and note.strip().startswith("HOOK-ERROR"):
        out["systemMessage"] = note.strip()[:200]
    sys.stdout.write(json.dumps(out) + "\n")


def _lost_records(payload, deny=None, allow=None):
    """A spool write that failed leaves an allow with no recorded gap: say so. With a deny (or an `updatedInput` allow) in hand the notice rides
    in its own systemMessage, so the decision is never lost to it."""
    mod = sys.modules.get("_claim_ledger")
    lost = mod.take_failures() if mod is not None else []
    if not lost:
        return False
    note = " HOOK-ERROR %s record-lost: %s" % (NAME, lost[0])
    if deny is not None:
        emit_deny(deny, note, payload)
        return True
    if allow is not None:
        emit_allow_updated(allow, note)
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
        import _claim_ledger as L
        import _claim_pass_gate as PG
        if PG.classify(payload, os.environ) is None:
            return                                     # out of scope: untouched, no ledger read, none created
        session = payload.get("session_id")
        root = L.project_root(payload.get("cwd"))
        if L.claim_audit_off(root):                    # mode off: pass silently, before any ledger write or kill-switch
            return
        if not L.session_ok(session):
            L.unreadable(root, None, "session_id")
            _lost_records(payload)
            return
        now = time.time()
        ks = L.kill_switch_eval(root, "S7", now, sid=L.payload_sid(payload))
        errs = []
        result, _written = L.transact(
            root, session,
            lambda rows, fold: PG.pass_gate_decision(payload, rows, fold, now, root=root, ks=ks, env=os.environ),
            now=now, errors=errs)
        if errs:
            hook_error(NAME, errs[0], payload, "open")
        deny = result if result and result.get("decision") == "deny" else None
        upd = result if result and result.get("decision") == "allow" and isinstance(result.get("updated_input"), dict) else None
        if not _lost_records(payload, deny, upd):
            if deny is not None:
                emit_deny(deny, payload=payload)
            elif upd is not None:
                emit_allow_updated(upd)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


if __name__ == "__main__":
    main()
    sys.exit(0)
