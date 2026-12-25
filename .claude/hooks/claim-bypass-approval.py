#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Claim-gate bypass approval hook (ask-user authorization -> kill-switch entry).

PreToolUse and PostToolUse on AskUserQuestion. A bypass question cites one d- id whose ledger record is an authorization
record with a bypass subject ("claim-gate bypass S<n> for <N> minutes", parsed only by `_option_pipeline.bypass_request`).

  Pre: deny `bypass-prefilled-answer` (tool_input.answers non-empty), `bypass-option-shape` (not exactly one approve
    label plus >= 1 decline label, a "(Recommended)" label, multiSelect, or another question in the call) and
    `bypass-subject-mismatch` (the question shows another slice or minutes than the record subject). Any other call: silent.
  Post: the user's approve answer writes the kill-switch line (`_claim_ledger.kill_switch_write`) only when B1-B8 all hold
    (checked in that order; B8: the model's own tool_use input (session transcript entry of `tool_use_id`) carries no
    `answers`; a missing entry refuses); one option-pipeline event per bypass call (`claim-bypass:on|declined|no-answer|refused <B-id>`).
    Output only on `on`: one additionalContext line. Every other path prints nothing.

A subagent or a headless run (B1) is always refused: no person answers there. A headless run switches a gate off by calling
`claim_funnel.py flag <slice> --minutes N --reason "<why>"` itself, which leaves a row in the session's approvals file; the
refusal outcome for a headless run is `claim-bypass:refused B1 headless-use-flag`.

This hook reads the ledger, the events and the gate state without a lock (torn lines are tolerated by `read_jsonl`, the
state is replaced atomically). Every failure path allows (the catch-all records a hook error and exits 0).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_hook_error
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR claim-bypass-approval helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "claim-bypass-approval"
APPROVE_RE = re.compile(r"^(?:allow|approve|yes)\b", re.I)
RECOMMENDED_RE = re.compile(r"\(recommended\)", re.I)
REASON_MAX = 1500
B8_TAIL_MULT = 4


def _text(q):
    return str(q.get("header", "") or "") + " " + str(q.get("question", "") or "")


def _labels(q):
    opts = q.get("options") if isinstance(q.get("options"), list) else []
    return [str(o.get("label", "")).strip() for o in opts if isinstance(o, dict)]


def _approve_label(labels):
    return next((x for x in labels if APPROVE_RE.match(x)), None)


def _shape_ok(L, q):
    """Exactly one approve label, >= 1 other label that is a decline word, no "(Recommended)", single select."""
    if q.get("multiSelect") is True:
        return False
    labels = _labels(q)
    if any(RECOMMENDED_RE.search(x) for x in labels):
        return False
    approve = [x for x in labels if APPROVE_RE.match(x)]
    rest = [x for x in labels if not APPROVE_RE.match(x)]
    return len(approve) == 1 and len(rest) >= 1 and all(L.FREE_ONLY_RE.match(x) for x in rest)


def _row(L, root, sid, did):
    """Newest effective ledger row of this session for `did`, or None."""
    for r in L.effective_ledger(L.read_jsonl(L.ledger_path(root))):
        if str(r.get("session_id")) == sid and r["decision"]["id"] == did:
            return r
    return None


def _row_raw(L, root, sid, did):
    """Newest raw ledger row of this session for `did` (a superseded row included), or None."""
    hit = None
    for r in L.read_jsonl(L.ledger_path(root)):
        d = r.get("decision")
        if str(r.get("session_id")) == sid and isinstance(d, dict) and d.get("id") == did:
            hit = r
    return hit


def _ids(L, q):
    return list(dict.fromkeys(L.DECISION_ID_RE.findall(_text(q))))


def _bypass_candidate(L, root, sid, qdicts):
    """(question, d-id, row) of the first question citing exactly one id whose record subject holds a bypass phrase, else None.
    The loose phrase test is the library regex (S0, S6, 0 minutes, a superseded or non-authorization record still count here: B2 and B3 refuse them later, they are not ignored)."""
    for q in qdicts:
        ids = _ids(L, q)
        if len(ids) != 1:
            continue
        row = _row(L, root, sid, ids[0]) or _row_raw(L, root, sid, ids[0])
        subject = str(((row or {}).get("decision") or {}).get("subject", ""))
        if L._BYPASS_RE.search(subject[:4000]):
            return q, ids[0], row
    return None


def _pre(L, root, sid, payload):
    tool_input = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
    qs = tool_input.get("questions")
    if not isinstance(qs, list):
        return
    qdicts = [q for q in qs if isinstance(q, dict)]
    found, n_bypass = None, 0
    for q in qdicts:
        ids = _ids(L, q)
        if len(ids) != 1:
            continue
        row = _row(L, root, sid, ids[0])
        dec = (row or {}).get("decision") or {}
        if dec.get("user_only_reason") == "authorization" and L.bypass_request(str(dec.get("subject", ""))):
            n_bypass += 1
            found = found or (q, ids[0], dec)
    if not found:
        return
    q, did, dec = found
    reason = None
    answers = tool_input.get("answers")
    if isinstance(answers, dict) and answers:
        reason = ("bypass-prefilled-answer — the call carries `answers`, so the question would be answered by the agent, not the user.\n"
                  "NEXT: drop `answers` from the AskUserQuestion call; the user answers.")
    elif not _shape_ok(L, q) or n_bypass != 1 or len(qdicts) != 1:
        reason = ("bypass-option-shape — a bypass question needs exactly one approve option (Allow, Approve or Yes) and at least one "
                  "decline option (Cancel, Skip, None or Other), no \"(Recommended)\" label, single select, and it must be the only "
                  "question of its call.\n"
                  "NEXT: fix the labels (or ask the bypass question alone in its call); keep the same d- id (%s) and question text." % did)
    elif L.bypass_request(_text(q)) != L.bypass_request(str(dec.get("subject", ""))):
        reason = ("bypass-subject-mismatch — the question shows another slice or minutes than the record subject of %s.\n"
                  "NEXT: record a new d- id with `decide.py record ... --supersedes %s` whose subject equals the question you intend to ask, "
                  "then ask with the new id (a corrected question under the same id is a new lineage and gets C5 reused-id)." % (did, did))
    if reason is None:
        return
    reason = reason[:REASON_MAX]
    try:
        import _hook_errors
        _hook_errors.record_deny(NAME, "deny", payload, reason)
    except Exception:
        pass
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                             "permissionDecisionReason": reason}}, ensure_ascii=False))


def _id_in_file(tp, tuid):
    """True when one line of the whole file carries the id and `"tool_use"` (one bounded streaming pass, raw bytes, no parse)."""
    needle = tuid.encode("utf-8", "replace")
    with open(tp, "rb") as fh:
        for ln in fh:
            if needle in ln and b'"tool_use"' in ln:
                return True
    return False


def _model_answers_clean(L, payload):
    """B8 source: the model's own tool_use input (transcript entry of tool_use_id) carries no `answers`.
    Returns (ok, cause, size): cause ok | prefilled | no-ids | unreadable | window (entry dropped by the tail window, id found
    earlier in the file; a single record larger than the window also lands here) | no-entry (id in no tool_use line)."""
    tuid = payload.get("tool_use_id")
    tp = payload.get("transcript_path")
    if not (isinstance(tuid, str) and tuid.strip() and isinstance(tp, str) and tp.strip()):
        return False, "no-ids", 0
    try:
        size = os.stat(tp).st_size
        entries, truncated = L.read_tail(tp, B8_TAIL_MULT * L.TAIL_BYTES)
    except OSError:
        return False, "unreadable", 0
    found = False
    for e in entries:
        if not isinstance(e, dict) or e.get("type") != "assistant":
            continue
        msg = e.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("type") == "tool_use" and item.get("id") == tuid:
                inp = item.get("input")
                if not (isinstance(inp, dict) and inp.get("answers") in (None, {})):
                    return False, "prefilled", size      # any prefilled entry of the id refuses, even with a later clean duplicate
                found = True
    if found:
        return True, "ok", size
    if truncated:
        try:
            if _id_in_file(tp, tuid):
                return False, "window", size
        except OSError:
            return False, "unreadable", 0
    return False, "no-entry", size


def _post(L, root, sid, payload, started):
    import _claim_ledger
    tool_input = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
    qs = tool_input.get("questions")
    if not isinstance(qs, list):
        return
    qdicts = [q for q in qs if isinstance(q, dict)]
    cand = _bypass_candidate(L, root, sid, qdicts)
    if cand is None:
        return
    q, did, _row0 = cand
    subagent = "agent_id" in payload
    headless = os.environ.get("LAIATH_HEADLESS_GOAL") == "1"

    def emit(outcome):
        ev = L.make_event(sid, "AUQ", "S1", "allow", "none", headless=headless, subagent=subagent, key=did, outcome=outcome,
                          escalated_to_user=True, n_options=len(_labels(q)), ms=int((time.monotonic() - started) * 1000))
        return L.write_event(root, ev)

    def refuse(bid):
        emit("claim-bypass:refused " + bid)

    # B1: a subagent never answers its own question, and a headless run has no person to answer, so this hook writes no switch there.
    # A headless run switches a gate off with the allowed `claim_funnel.py flag <slice> --minutes N --reason "<why>"` call (any slice except S6 and *; it leaves
    # an approvals row); this hook handles only a person's answer. The outcome "B1 headless-use-flag" (41 characters with its prefix,
    # inside the 64-character outcome cap) tells a reader of the events that the refusal is by design and names the route.
    if subagent or headless:
        return refuse("B1 headless-use-flag" if headless else "B1")
    # B2: one d- id over all questions; the newest effective row of this session
    all_ids = list(dict.fromkeys(i for x in qdicts for i in _ids(L, x)))
    if len(all_ids) != 1:
        return refuse("B2")
    row = _row(L, root, sid, did)
    dec = (row or {}).get("decision") or {}
    approve = _approve_label(_labels(q))
    if row is None or dec.get("escalated_to_user") is not True or dec.get("user_only_reason") != "authorization":
        return refuse("B2")
    if dec.get("resolved_by"):
        if dec.get("resolved_by") != "user":
            return refuse("B2")
        if approve is None or str(dec.get("user_answer", "")).strip() != approve:
            return emit("claim-bypass:declined") and None
    # B3
    subject_req = L.bypass_request(str(dec.get("subject", "")))
    if subject_req is None or subject_req != L.bypass_request(_text(q)):
        return refuse("B3")
    # B4
    state, st = L.read_state(root, sid)
    if st != "ok" or did not in (state.get("esc_used") or {}):
        return refuse("B4")
    # B5
    if len(qdicts) != 1 or not _shape_ok(L, q):
        return refuse("B5")
    # B6: tool_response only
    resp = payload.get("tool_response")
    answers = resp.get("answers") if isinstance(resp, dict) and isinstance(resp.get("answers"), dict) else None
    val = answers.get(q.get("question")) if answers is not None else None
    if isinstance(val, list):
        val = ", ".join(str(x) for x in val if isinstance(x, (str, int, float)))
    if not isinstance(val, (str, int, float)) or isinstance(val, bool) or not str(val).strip():
        out = "claim-bypass:no-answer"
        if isinstance(resp, dict):
            keys = ",".join(sorted(str(k) for k in resp)[:8])
            if keys and len(out) + 1 + len(keys) <= 64:
                out += " " + keys
        emit(out)
        return
    if str(val).strip() != approve:
        emit("claim-bypass:declined")
        return
    # B7: an earlier `on` event of this (session, id) pair
    for ev in L.read_jsonl(L.events_path(root)):
        if (str(ev.get("session_id")) == sid and ev.get("key") == did
                and str(ev.get("outcome") or "").startswith("claim-bypass:on")):
            return refuse("B7")
    # B8
    ok8, cause8, size8 = _model_answers_clean(L, payload)
    if not ok8:
        return refuse("B8 cause=%s size=%d" % (cause8, size8))
    sl, minutes = subject_req
    line = _claim_ledger.kill_switch_write(L.project_dir(), sl, minutes, sid=sid)   # bound to the payload session; unbound only without a sid
    expiry = int(_claim_ledger._ks_parts(line)[1])
    wrote = emit("claim-bypass:on " + line)
    if not wrote:
        record_hook_error(NAME, RuntimeError("claim-bypass:on event write failed"), payload, "open")
    until = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(expiry))
    ctx = "claim-gate bypass %s on until %s UTC (user approval %s); re-dispatch the blocked call" % (sl, until, did)
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": ctx[:300]}}, ensure_ascii=False))


def main():
    started = time.monotonic()
    payload = None
    try:
        try:
            import _option_pipeline as L
        except Exception as e:
            hook_error(NAME, e, payload, "open")
        try:
            _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
            if not _raw.strip():
                sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
            payload = json.loads(_raw)
            if not isinstance(payload, dict):
                raise ValueError("payload is not an object")
        except Exception as e:
            hook_error(NAME, e, None, "open")
        fault_point(NAME)
        if payload.get("tool_name") not in (None, "AskUserQuestion"):
            sys.exit(0)
        sid = L.effective_session_id(payload)
        if sid is None:
            sys.exit(0)
        root = L.pipeline_root()
        ev = payload.get("hook_event_name")
        if ev == "PostToolUse":
            _post(L, root, sid, payload, started)
        elif ev == "PreToolUse":
            _pre(L, root, sid, payload)
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001 - fail open
        hook_error(NAME, e, payload, "open")
    sys.exit(0)


if __name__ == "__main__":
    main()
