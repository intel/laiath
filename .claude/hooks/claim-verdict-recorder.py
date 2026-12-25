#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SubagentStop hook (matcher `claim-reviewer`): claim-audit verdict recorder, slice S2 (registered in `.claude/settings.json`).

Records what a `claim-reviewer` answered: one `verdict` row per `### Claim ID:` section of its final report, the completion
rows the fold implies (`round_complete`, `closed_quorum`, `late_quorum`), the lazy rows that are due (`no_seat`, `orphaned`),
the repaired answers of reviewers whose stop was missed (`reconciled`) and the audit rows of an answer that cannot count
(`unmatched`, `hook_gap`). The decision is `_claim_record.record_decision` (pure, shared with `claim_funnel.py replay`); this
file is the shell: stdin, the kill switch, the report (through `_handback.final_report` only: the SubagentHandback, and at a
first stop with none nothing unless the transcript shows the tool was not offered, R1-rework-9) and the head of the reviewer's
transcript, `_claim_ledger.transact` (lock, read, decide, one append). It never blocks and prints nothing: on a SubagentStop
`additionalContext` would loop the agent, so the only stdout is the `systemMessage` of `hook_error` on the fail-open branch.
Fails open on any exception, a lock timeout, a chain break and a kill by the timeout.
"""

import json
import os
import sys
import time

NAME = "claim-verdict-recorder"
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

REVIEWER = "claim-reviewer"
REPORT_SOURCE_MAX_BYTES = 16 * 1024 * 1024       # a transcript `_handback` may scan whole; over this the payload text is used
# Lock wait of the recorder alone. A seat's verdict is the one write that cannot be redone later: a lock timeout drops it
# (fail open, no row), its round then waits out T2 without it and round 2 can neither be launched nor counted (surfaced in audit diagnostics).
# Seats of one round stop together and each locked transaction costs 2-4 s on a large ledger (fold twice plus the reconcile
# scan), so the shared `lock_wait_s` (3 s) lets the 2nd or 3rd seat time out. Must stay below the hook `timeout` (15 s,
# settings.json) minus one transaction.
VERDICT_LOCK_WAIT_S = 10.0


def _lost_records(payload):
    """A spool write that failed leaves a decision with no recorded gap: say so (a visible HOOK-ERROR, exit 0)."""
    mod = sys.modules.get("_claim_ledger")
    lost = mod.take_failures() if mod is not None else []
    if not lost:
        return False
    hook_error(NAME, lost[0], payload if isinstance(payload, dict) else None, "open")
    return True


def build_view(payload, root):
    """What the decision needs from the payload and the transcript: never raises (an unreadable source is None)."""
    import _claim_record as REC
    import _handback
    import _safe_io as IO
    tpath = payload.get("agent_transcript_path")
    tpath = tpath if isinstance(tpath, str) and tpath else None
    scan_ok = False
    if tpath is not None:
        try:
            IO.check_regular(tpath, REPORT_SOURCE_MAX_BYTES)   # a FIFO or an oversize file is never scanned
            scan_ok = True
        except (OSError, ValueError):
            scan_ok = False
    safe = {**payload, "agent_transcript_path": tpath if scan_ok else None}      # the payload text stays `_handback`'s to read
    try:
        report, pending = _handback.final_report(safe)      # R1-rework-9: no handback at a first stop is a report not sent yet
    except Exception:                               # unreachable today (`_handback.scan` skips a record it cannot parse, `final_report` catches OSError and ValueError); kept as the last resort: the payload text
        report, pending = _handback.final_report({**safe, "agent_transcript_path": None})
    prompt, model = REC.transcript_facts(tpath) if tpath is not None else (None, None)
    sub = os.path.dirname(tpath) if tpath is not None and os.path.basename(tpath).startswith("agent-") else None
    return {"agent_type": payload.get("agent_type"), "agent_id": payload.get("agent_id"),
            "session_id": payload.get("session_id"), "report": report if isinstance(report, str) else "", "pending": pending is True,
            "prompt": prompt, "model": model, "subagents_dir": sub, "root": root}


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
        if payload.get("agent_type") != REVIEWER:      # R-25: any other agent is none of this hook's business
            return
        import _claim_ledger as L
        import _claim_record as REC
        session = payload.get("session_id")
        root = L.project_root(payload.get("cwd"))
        if L.claim_audit_off(root):                    # mode off: pass silently, before any ledger write, gap or kill-switch
            return
        if not L.session_ok(session):
            L.unreadable(root, None, "session_id")
            _lost_records(payload)
            return
        now = time.time()
        ks = L.kill_switch_eval(root, "S2", now, sid=L.payload_sid(payload))
        if ks and ks[0]:        # the switch is on: the decision is `flag_off` and reads nothing of the view, so the transcript is never scanned (R4-A-2)
            view = {"agent_type": payload.get("agent_type"), "session_id": session, "root": root}
        else:
            view = build_view(payload, root)
        errs = []
        L.transact(root, session, lambda rows, fold: REC.record_decision(view, rows, fold, now, ks, L.reconcile), wait=VERDICT_LOCK_WAIT_S,
                   now=now, errors=errs)
        if errs:
            hook_error(NAME, errs[0], payload, "open")
        else:
            _lost_records(payload)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


if __name__ == "__main__":
    main()
    sys.exit(0)
