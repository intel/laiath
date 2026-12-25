#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stop hook (main thread): claim-audit main stop, slice S5 (registered in `.claude/settings.json`).

Delivers the claim state that needs the main thread: the main-decision HOLD (notice, reminders, C3 expiry), the decision ladder
(the `claim-decisions` block of the last reply is validated, selected and recorded) and the C3 budget of dispatch-step HOLDs. The
decision is `_claim_stop.stop_decision` (pure, shared with `claim_funnel.py replay`); this file is the shell: stdin, the fast path
(no ledger file: nothing is pending, nothing is created), kill switch, the carrier read (outside the lock), `_claim_ledger.transact`
(lock, read, decide, one append) and the block JSON. A block is exit 0 with `{"decision":"block","reason":...,"systemMessage":...}`;
an allow prints nothing (a note goes to `record_note`). Every path prints at most one JSON object: an error
record, a lost-record notice and a note ride in the same object (R1-w7fixa-3). Fails open on any exception, a lock timeout and a kill by the timeout.
"""

import io
import json
import os
import sys
import time

NAME = "claim-main-stop"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, repeat_form
except Exception as _e:
    try:                                                 # N9: the gap record of this fail-open exit (the ledger library does not import the failed helper)
        import _claim_ledger as _L
        _L.import_gap(NAME, "helper-import", _e)
    except Exception:
        pass
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)


def emit_block(result, note="", payload=None):
    reason = result["reason"]
    try:
        import _claim_schema as S
        reason = S.fit_message(reason, NAME, result.get("kind"))      # playbook R12: the DETAIL lines go to a file when the text runs long
    except Exception:
        pass
    reason = repeat_form(NAME, payload, reason)
    out = {"decision": "block", "reason": reason}
    if note and note.strip():                            # only a closed fault line (HOOK-ERROR ...) rides as a systemMessage
        out["systemMessage"] = note.strip()[:200]
    sys.stdout.write(json.dumps(out) + "\n")


def record_allow_note(text):
    """An allow that carries exec lines or step notes prints nothing: the note goes to telemetry (record_note)."""
    try:
        from _hook_errors import record_note
        record_note(NAME, "allow-note", text)
    except Exception:
        pass


def _error_out(exc, payload, block=None, note=""):
    """R1-w7fixa-3: record the error through `hook_error` (which writes its own JSON line and exits), then print ONE object that carries the block (or the
    note) and the error message. Never returns."""
    buf, real = io.StringIO(), sys.stdout
    sys.stdout = buf
    try:
        hook_error(NAME, exc, payload if isinstance(payload, dict) else None, "open")
    except SystemExit:
        pass
    finally:
        sys.stdout = real
    msgs = []
    for line in buf.getvalue().splitlines():
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(obj, dict) and obj.get("systemMessage"):
            msgs.append(str(obj["systemMessage"]))
    err = " ".join(msgs)
    if block is not None:
        emit_block(block, (" " + err) if err else "", payload)
    else:
        if note:
            record_allow_note(note)
        if err:
            sys.stdout.write(json.dumps({"systemMessage": err if err.startswith("HOOK-ERROR") else f"HOOK-ERROR {NAME} {err}"}) + "\n")   # a failed fault record only
    sys.stdout.flush()
    sys.exit(0)


def _lost_records(payload, block=None, note=""):
    """A spool write that failed leaves an allow with no recorded gap: say so. With a block in hand the notice rides in its
    systemMessage, so the decision is never lost to it."""
    mod = sys.modules.get("_claim_ledger")
    lost = mod.take_failures() if mod is not None else []
    if not lost:
        return False
    if block is not None:
        emit_block(block, " HOOK-ERROR %s record-lost: %s" % (NAME, lost[0]), payload)
        return True
    _error_out(lost[0], payload, None, note)
    return True


def _bg_seen(root, session, bg, now):
    """`{id: first-seen epoch}` of the running background ids, kept in `bg-seen.<session>.json` of the ledger directory (one small state
    file, no log; an id no longer running is dropped), so a skip whose launch time the transcript cannot give still ends `T5_bg_hold_s` after the
    first Stop that saw the id. Total: {} when the file cannot be read or written (the skip then keeps the whole bound, as before)."""
    try:
        import _claim_ledger as L
        import _safe_io as IO
        import _valid_pause
        path = os.path.join(L.ledger_dir(root), "bg-seen.%s.json" % L._safe(session))
        try:
            prev = json.loads(IO.read_text(path, L.SMALL_MAX_BYTES))
        except Exception:
            prev = {}
        seen = _valid_pause.bg_first_seen(prev, bg, now)
        if seen and seen != prev:
            # HOOK-CHANGE-TRIAGE 2026-11-28: claim-main-stop.py drops the redundant makedirs (main() returns before this helper when the ledger file, which lives in this directory, is absent);
            # failure was "none (the directory always exists here)"; verdict: HOOK-WRONG;
            # evidence: claim-main-stop.py main() os.path.exists(L.ledger_path) early return; action: hook fixed.
            _bg_seen_prune(path, now)
            IO.replace_text(path, json.dumps(seen, ensure_ascii=True))
        return seen
    except Exception:
        return {}


def _bg_seen_prune(path, now):
    """Remove the `bg-seen.*.json` files of OTHER sessions next to `path` whose mtime is more than `BLOCK_DIR_MAX_AGE_S` (7 days, the
    bound of the block-directory prune) before now: a session that ended with a task running never reaches the clearing Stop.
    The current file, a fresh file and a symlink are kept. Total: every error is swallowed, a prune never blocks a Stop."""
    try:
        import fnmatch
        import _claim_render as R
        d = os.path.dirname(path)
        for name in os.listdir(d):
            p = os.path.join(d, name)
            if p == path or not fnmatch.fnmatchcase(name, "bg-seen.*.json") or os.path.islink(p):
                continue
            try:
                if now - os.path.getmtime(p) > R.BLOCK_DIR_MAX_AGE_S:
                    os.unlink(p)
            except OSError:
                continue
    except Exception:
        pass


def _bg_seen_clear(root, session):
    """No background task runs at this main Stop: drop the first-seen state, so a later task that carries no id (positional id `bg#0`) starts a
    fresh bound instead of inheriting the first-seen time of an earlier one. Total (an absent or unwritable file is ignored)."""
    try:
        import _claim_ledger as L
        os.unlink(os.path.join(L.ledger_dir(root), "bg-seen.%s.json" % L._safe(session)))
    except Exception:
        pass


def _bg_bound_left(payload, bg, now, first_seen=None, unknown=None):
    """Seconds left of `T5_bg_hold_s` for the newest running background id of a main Stop; the arithmetic lives in `_valid_pause.bg_bound_left_newest`
    (moved verbatim; its docstring states the 16 MB transcript-tail limit). `first_seen` and `unknown` pass through. Total: any failure keeps the skip (1)."""
    try:
        import _valid_pause
        return _valid_pause.bg_bound_left_newest(payload, bg, now, first_seen, unknown)
    except Exception:
        return 1


def main() -> None:
    payload = None
    try:
        fault_point(NAME)
        try:
            import _claim_stdin
            payload = _claim_stdin.read_payload(sys.stdin.buffer)
        except Exception as e:
            if type(e).__name__ == "EmptyPayload":
                return                                 # no payload: a hand run (`</dev/null`), not a Stop event; nothing to record
            hook_error(NAME, e, None, "open")
            return
        if not isinstance(payload, dict):
            hook_error(NAME, ValueError("hook payload is not a JSON object: " + type(payload).__name__), None, "open")
            return
        import _claim_ledger as L
        import _claim_stop as ST
        aid = payload.get("agent_id")
        if aid is not None and not (isinstance(aid, str) and not aid.strip()):
            return                                     # a subagent Stop: not main's, no ledger read
        session = payload.get("session_id")
        root = L.project_root(payload.get("cwd"))
        if L.claim_audit_off(root):                    # mode off: pass silently, before any ledger write, gap or kill-switch
            return
        if not L.session_ok(session):
            L.unreadable(root, None, "session_id")
            _lost_records(payload)
            return
        if not os.path.exists(L.ledger_path(root, session)):
            return                                     # nothing pending: S5 never creates a ledger
        bg = payload.get("background_tasks")
        if isinstance(bg, list) and any(not isinstance(b, dict) or b.get("status") in (None, "running") for b in bg):
            txt = ST.carrier_text(payload)
            if not (isinstance(txt, str) and "claim-decisions" in txt):
                t_now, unknown = time.time(), []
                left = _bg_bound_left(payload, bg, t_now, _bg_seen(root, session, bg, t_now), unknown)
                if left > 0:
                    if unknown:                        # the skip rests on a first-seen time, not a launch time: say so (the note channel, no new log)
                        record_allow_note("bg-skip launch-unknown ids=%s left_s=%d bound=T5_bg_hold_s" % (",".join(map(str, unknown))[:80], int(left)))
                    return                             # main waits on a live background task (an audit round, a runner or executor) inside the T5 bound of its NEWEST running id: no block, no counted C3 block; past the bound the normal C3 path runs. A message carrying a decision fence is still recorded below
        else:
            _bg_seen_clear(root, session)              # nothing runs: the first-seen state of an earlier task must not date a later id-less one
        now = time.time()
        ks = L.kill_switch_eval(root, "S5", now, sid=L.payload_sid(payload))
        text = None if ks[0] else ST.carrier_text(payload)
        sub = ST.subagents_dir(payload)
        errs = []
        result, _written = L.transact(
            root, session,
            lambda rows, fold: ST.stop_decision(payload, rows, fold, now, ks=ks, env=os.environ, carrier=text,
                                                reconcile=L.reconcile, subagents_dir=sub, root=root),
            now=now, errors=errs)
        block = result if result and result.get("decision") == "block" else None
        note = "" if block is not None or not result else (result.get("notes") or "")      # F-6, F-16: an allow that carries the exec lines or the step notes
        if errs:
            if result and result.get("carrier_unreadable"):
                L.unreadable(root, session, ST.FIELD)
            _error_out(errs[0], payload, None, note)                    # a failed append fails open: the decision was not recorded, so no block is printed
        if result and result.get("carrier_unreadable"):
            L.unreadable(root, session, ST.FIELD)      # the next append drains it into the ledger as hook_gap
        if not _lost_records(payload, block, note) and block is not None:
            emit_block(block, "", payload)
        elif block is None and note:
            record_allow_note(note)                    # an allow that carries the exec lines or the step notes: telemetry only, nothing printed
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


if __name__ == "__main__":
    main()
    sys.exit(0)
