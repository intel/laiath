#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SubagentStop hook (matcher: the author agents of the schema): claim-audit author hold, slice S3 (registered in `.claude/settings.json`).

While an author owns an open claim round, or a claim that is registered, unresolved or failed and not closed by its own return,
or owns no claim at all (a claim is mandatory, G14), this hook holds its stop: it blocks until the author's final report ends in an
admissible return block (`claims`, `claim-dispositions`, `status`), or, after `C8_author_hold_ceiling` = 5 blocks of every kind, it
releases the stop unverified and hands the claim to the main thread (`author_released_unverified`, `handed_to_main`). An unintercepted
author takes route R4 and names its claims in the return block. The decision is `_claim_author.author_decision` (pure, shared with `claim_funnel.py replay`); this file
is the shell: stdin, the kill switch, the report (through `_handback.report_text` only), the in-hook wait for an open round
(`in_hook_wait_s` = 240 s polling every `poll_s` = 2 s inside the 500 s hook timeout; each poll is its own `_claim_ledger.transact`,
the decision never waits), and the one JSON `{"decision":"block","reason":...}` a block prints. It never prints
`additionalContext` (on a SubagentStop it acts as a continue and loops the agent). It fails open on any exception, a lock
timeout and a kill by the timeout, and on a chain break at most `chain_break_failopen_max` times per session (each a recorded `hook_gap`; then one block, DR-F2); `stop_hook_active` is ignored (the ledger counts the attempts, and the chain-break block is released after `C8_author_hold_ceiling` blocks).
"""

import json
import os
import sys
import time

NAME = "claim-author-hold"
_HOOKS_DIR = os.path.dirname(os.path.abspath(__file__))
if _HOOKS_DIR not in sys.path:  # tests load this file many times: no growth
    sys.path.insert(0, _HOOKS_DIR)
try:
    from _hook_errors import fault_point, hook_error, repeat_form, system_cap
except Exception as _e:
    try:                                                 # N9: the gap record of this fail-open exit (the ledger library does not import the failed helper)
        import _claim_ledger as _L
        _L.import_gap(NAME, "helper-import", _e)
    except Exception:
        pass
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

REPORT_SOURCE_MAX_BYTES = 16 * 1024 * 1024       # a transcript `_handback` may scan whole; over this the payload text is used
RECONCILE_EVERY = 15                             # polls between two reconcile scans of the wait loop (the first poll always scans)
_sleep = time.sleep                              # replaced by tests
_monotonic = time.monotonic


_NOTICE = []                                     # the visible HOOK-ERROR text a block carries beside its reason (R1-B-2)


def _lost_records(payload, blocking=False):
    """A spool write that failed leaves a decision with no recorded gap: say so (a visible HOOK-ERROR, exit 0). With
    `blocking` (the decision is a block, whose JSON is the one output the hook exists to give) the failure is recorded and its
    text left in `_NOTICE` for `main` to print as the `systemMessage` of the block; the hook does not exit before the block."""
    mod = sys.modules.get("_claim_ledger")
    lost = mod.take_failures() if mod is not None else []
    if not lost:
        return False
    if blocking:
        try:
            import _hook_errors as HE
            rec = HE.record_hook_error(NAME, lost[0], payload if isinstance(payload, dict) else None, "open")
            _NOTICE.append(HE._text(rec, "open")[0])
        except Exception:                        # the helper is the last resort: a block is never lost to it
            _NOTICE.append(f"HOOK-ERROR {NAME} record-failed: helper fault")
        return True
    hook_error(NAME, lost[0], payload if isinstance(payload, dict) else None, "open")
    return True


def build_view(payload, root):
    """What the decision needs from the payload and the transcript: never raises (an unreadable source gives an empty report)."""
    import _claim_author as A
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
    safe = {**payload, "agent_transcript_path": tpath if scan_ok else None}
    try:
        report = _handback.report_text(safe)
    except Exception:                               # unreachable today (`_handback.scan` skips a record it cannot parse, `report_text` catches OSError and ValueError); kept as the last resort: the payload text
        report = _handback.report_text({**safe, "agent_transcript_path": None})
    delivered = False
    if scan_ok:
        try:
            delivered = _handback.delivery(tpath, strict=False)["state"] == "delivered"      # NF-03: the author already made its SubagentHandback call
        except (OSError, ValueError):
            delivered = False
    sub = os.path.dirname(tpath) if tpath is not None and os.path.basename(tpath).startswith("agent-") else None
    bg = payload.get("background_tasks")
    live, left = _live_children(tpath if scan_ok else None, sub, bg, payload.get("agent_id") if isinstance(payload.get("agent_id"), str) else None)
    view = {"agent_type": payload.get("agent_type"), "agent_id": payload.get("agent_id"),
            "session_id": payload.get("session_id"), "report": report if isinstance(report, str) else "",
            "background": _non_audit_background(bg, live, tpath if scan_ok else None), "subagents_dir": sub, "root": root,
            "handback_delivered": delivered, "live_children": live, "bg_left_s": left}
    view["_tpath"], view["_bg"] = (tpath if scan_ok else None), bg
    view["dispatcher_live"] = _dispatcher_pred(payload, root, tpath if scan_ok else None, sub)
    return view


def _non_audit_background(bg, live, tpath=None):
    """The view key `background`: does the author have a live child that is NOT an audit agent. The stop payload's `background_tasks` also lists
    the author's own `claim-audit-dispatcher` (it made `background` true, so the dispatcher-live wait of `_claim_author` was skipped and the
    report was judged, `author-grammar`, while the author's own round ran). True when `live` (the non-audit children) is non-empty, or a live
    payload entry is neither typed as an audit agent nor shown by the transcript as an audit launch. Total, fail-open to the old reading."""
    try:
        import _claim_author as A
        import _subagent_live as SL
        if not isinstance(bg, list):
            return False
        if live:
            return True
        audit = set(SL._payload_audit_ids(bg))
        if tpath:
            from _option_pipeline import read_tail
            audit |= set(SL._audit_launch_ids(read_tail(tpath)[0]))
        return any(A.entry_live(e) and not (isinstance(e, dict) and any(e.get(k) in audit for k in ("id", "task_id", "agent_id", "agentId")))
                   for e in bg)
    except Exception:
        return isinstance(bg, list) and bool(bg)


def _dispatcher_pred(payload, root, tpath, sub):
    """Dispatcher-liveness predicate: `claim id -> (live, dead)`, read with the author's own transcript tail as the dispatcher's caller.
    Total and fail-open: any failure is no predicate (the old policy applies)."""
    try:
        import _claim_stop as CS
        entries = []
        if tpath:
            from _option_pipeline import read_tail
            entries = read_tail(tpath)[0]
        return CS._default_dispatcher_pred(payload, root, time.time(), caller_entries=entries, sdir=sub)
    except Exception:
        return None


def _live_children(tpath, sub, bg, own_id=None):
    """Return `(ids, seconds left of T5_bg_hold_s)` of the live non-audit children of this author: the stop payload's `background_tasks` union the
    ids its own transcript shows launched and not closed (`_subagent_live`). Fail-open per signal: `([], None)` when nothing can be read."""
    try:
        import time
        import _valid_pause
        entries = []
        if tpath:
            from _option_pipeline import read_tail
            entries = read_tail(tpath)[0]
        ids, _ts, left = _valid_pause.set_bound(entries, bg, sub, own_id, time.time(), loose=False)
        return ids, left                                 # unknown launch time: left None, `_claim_author._bg_anchor_left` anchors it
    except Exception:
        return [], None


REGISTER_GATE_FILE = "claim-author-register-gate.py"
REGISTER_GATE_ROW_MARGIN_S = 5.0                 # rows written this close to the start of this stop are the parallel register gate's own rows


def register_gate_check(payload, root, t_stop):
    """RC-S7 (extra-4, BD-3): the one decider of an author stop. `claim-author-register-gate` runs in parallel on the same SubagentStop;
    when its `decide` owns this stop (`block`: it prints its own block text; `register`: it registers the author's `claims/<agent>-<slug>.yaml` batch and prints the
    dispatch prompt) the hold must add no second text and no second counted block. Returns a callable `rows -> verdict` (`allow`,
    `block`, `register`, or None when the gate cannot be read) for `_claim_author.author_decision` (view key `register_gate`). It
    reads the rows written before this stop began (`at` earlier than `t_stop` minus a margin), so the `declared` rows the register gate
    writes during this same stop do not hide its decision. The transcript tail is read here, once, outside the session lock."""
    try:
        import importlib.util
        import _safe_io as IO
        spec = importlib.util.spec_from_file_location("claim_author_register_gate", os.path.join(os.path.dirname(os.path.abspath(__file__)), REGISTER_GATE_FILE))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        tpath = payload.get("agent_transcript_path")
        if not isinstance(tpath, str) or not tpath:
            return None
        raw, cut = IO.read_tail(tpath, mod.TRANSCRIPT_MAX_BYTES)
        text = (raw.partition(b"\n")[2] if cut else raw).decode("utf-8", "replace")
    except (Exception, SystemExit):                  # SystemExit: the gate module's own import-failure exit
        return None                                  # the register gate cannot decide here: the hold judges the stop itself

    def check(rows):
        rg_kinds = ("declared", "entry_dropped", "hold_block", "handed_to_main")
        prior = [r for r in rows if not (isinstance(r, dict) and r.get("kind") in rg_kinds
                                          and isinstance(r.get("at"), (int, float)) and not isinstance(r.get("at"), bool)
                                          and r["at"] >= t_stop - REGISTER_GATE_ROW_MARGIN_S)]
        try:
            return mod.decide(payload, root, prior, text)[0]
        except Exception:
            return None
    return check


def decide_once(root, session, view, errs):
    """One `transact`: `(result, written)`; `result` None is a fail-open (lock timeout or I/O failure). The file facts of the
    decision (`RepoFs`, a 2 s wall budget) are built HERE, once per decision: built once per hook run the budget would be spent
    by the 90 s wait before the first file check (R1-A-1)."""
    import _claim_ledger as L
    import _claim_author as A
    view["fs"] = A.RepoFs(root)
    now = time.time()
    ks = L.kill_switch_eval(root, A.SLICE, now, sid=session)
    if not (ks and ks[0]) and "parsed" not in view:
        view["parsed"] = A.parse_author_return(view.get("report"))     # the fence scan runs BEFORE the session lock, never under it (R4-C-6)
    return L.transact(root, session, lambda rows, fold: A.author_decision(view, rows, fold, now, ks, L.reconcile), now=now, errors=errs)


def run(payload):
    """The whole hook for one parsed payload: returns the block reason to print, else None."""
    import _claim_author as A
    import _claim_ledger as L
    import _claim_schema as S
    if payload.get("agent_type") not in S.schema()["author_agents"]:
        return None                                  # not an author: none of this hook's business
    session = payload.get("session_id")
    root = L.project_root(payload.get("cwd"))
    if L.claim_audit_off(root):                      # mode off: pass silently, no wait loop, no transcript scan, before any ledger write or kill-switch
        return None
    if not L.session_ok(session):
        L.unreadable(root, None, "session_id")
        _lost_records(payload)
        return None
    ks0 = L.kill_switch_eval(root, A.SLICE, time.time(), sid=L.payload_sid(payload))
    if ks0 and ks0[0]:       # the switch is on: the decision is `flag_off` and reads nothing of the view, so the transcript is never scanned (R4-A-2 class)
        view = {"agent_type": payload.get("agent_type"), "agent_id": payload.get("agent_id"), "session_id": session, "report": "",
                "background": False, "subagents_dir": None, "root": root}
    else:
        t_stop = time.time()
        view = build_view(payload, root)
        view["register_gate"] = register_gate_check(payload, root, t_stop)
    wait_s, poll_s = S.const("in_hook_wait_s"), S.const("poll_s")
    t0, i = _monotonic(), 0
    while True:
        view["waited"] = _monotonic() - t0 >= wait_s
        view["reconcile_now"] = i % RECONCILE_EVERY == 0 or view["waited"]
        errs = []
        result, _written = decide_once(root, session, view, errs)
        if errs:
            hook_error(NAME, errs[0], payload, "open")
            return None
        if result is None:                           # lock timeout or I/O failure: recorded, fail open
            _lost_records(payload)
            return None
        if result.get("decision") == "wait":
            _sleep(poll_s)
            i += 1
            if view.get("live_children"):                # re-read the live set so a child that ended mid-wait releases the stop
                view["live_children"], view["bg_left_s"] = _live_children(
                    view.get("_tpath"), view.get("subagents_dir"), view.get("_bg"), payload.get("agent_id") if isinstance(payload.get("agent_id"), str) else None)
            continue
        blocking = result.get("decision") == "block"
        _lost_records(payload, blocking)
        return result.get("reason") if blocking else None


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
        reason = run(payload)
        if reason:
            try:
                import _claim_schema as S
                import re as _re
                _m = _re.match(r"^[^(]*\(([^)]*)\)", reason)
                reason = S.fit_message(reason, NAME, _m.group(1) if _m else "author-hold")
            except Exception:
                pass
            reason = repeat_form(NAME, payload, reason)
            out = {"decision": "block", "reason": reason}
            if _NOTICE:
                out["systemMessage"] = system_cap(_NOTICE[0])
            print(json.dumps(out))
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


if __name__ == "__main__":
    main()
    sys.exit(0)
