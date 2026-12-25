#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SubagentStop hook (matcher `.*`): stop hold for every NON-author subagent type (registered in `.claude/settings.json`).

A subagent that stops while it has a live non-audit child or background task would discard that result and let its dispatcher
see an early report. This stop is a valid pause: the hook prints nothing and writes a `hook.note` (`live-pass`); the hand-back gate denies the hand-back. Authors (schema
`author_agents`) are skipped: `claim-author-hold.py` owns them. Audit seats (`claim-audit-dispatcher`, `claim-reviewer`) are skipped.
The bound is wall clock only (`T5_bg_hold_s`). At 0 left the stop is released silently on stdout (note `live-release`); that expiry
branch prints the engine-format `[laiath] DEADLINE-MISS` line first, then a MOMENT block (rows read before the release), site
`subagent_bg_hold` (hook-side emitter `emit_moment`, same line grammar as `laiath-engine-base/src/moment.rs`).
An unknown launch time leaves the hold released (a stateless hook has no row to anchor a bound on). Stateless, no ledger;
fails open on every exception. Stdlib plus the hooks folder (runs under `-I -S`).
"""

import json
import os
import sys
import time

NAME = "subagent-live-hold"
SITE = "subagent_bg_hold"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_note as _record_note
    import _sidechain
    import _subagent_live as L
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

_FALLBACK_AUTHORS = ("red-team", "check", "kernel-design-impl", "plan", "debug", "kernel-perf-optimization", "profiling", "scope", "research")
_TAG = "[laiath]"


def _authors():
    try:
        import _claim_schema as S
        got = S.schema().get("author_agents")
        if isinstance(got, (list, tuple)) and got:
            return tuple(got)
    except Exception:
        pass
    return _FALLBACK_AUTHORS


def _one_line(s):
    return str(s).replace("\n", " ").replace("\r", " ")


def format_miss_line(site, pid, detail=""):
    d = _one_line(detail).strip()
    return f"{_TAG} DEADLINE-MISS site={site} pid={pid}" + (f" {d}" if d else "") + "\n"


def format_block(site, pid, rows):
    """`rows` is a list of strings, or a str reason when the rows could not be read (status=failed)."""
    if isinstance(rows, str):
        tok = "_".join(rows.split())
        out = f"{_TAG} MOMENT site={site} pid={pid} status=failed reason={tok}\n"
    else:
        out = f"{_TAG} MOMENT site={site} pid={pid} status=ok rows={len(rows)}\n"
        for r in rows:
            out += f"{_TAG} MOMENT-ROW site={site} pid={pid} {_one_line(r)}\n"
    return out + f"{_TAG} MOMENT-END site={site} pid={pid}\n"


def emit_moment(site, detail, rows, stream=None):
    """The expiry-branch emitter: the DEADLINE-MISS line first, then one MOMENT block, each written whole to stderr (never stdout:
    stdout carries the hook JSON)."""
    stream = sys.stderr if stream is None else stream
    pid = os.getpid()
    try:
        stream.write(format_miss_line(site, pid, detail))
        stream.flush()
        stream.write(format_block(site, pid, rows))
        stream.flush()
    except Exception:
        pass


def decide(payload, now=None):
    """None to allow; ("block", ids, left, reason-text) to hold; ("expired", ids, rows) when the bound ran out with children live."""
    if not isinstance(payload, dict):
        return None
    atype = payload.get("agent_type")
    if isinstance(atype, str) and (atype in _authors() or atype in L.AUDIT_TYPES):
        return None
    tp = payload.get("agent_transcript_path")
    tp = tp if isinstance(tp, str) and tp else None
    sdir = os.path.dirname(tp) if tp and os.path.basename(tp).startswith("agent-") else None
    entries = []
    if tp:
        try:
            from _option_pipeline import read_tail
            entries = read_tail(tp)[0]
        except Exception:
            entries = []
    bg = payload.get("background_tasks")
    bg = bg if isinstance(bg, list) else []
    own = payload.get("agent_id") if isinstance(payload.get("agent_id"), str) else None
    t = time.time() if now is None else now
    import _valid_pause
    ids, ts, left = _valid_pause.set_bound(entries, bg, sdir, own, t, loose=True)
    if not ids or left is None:
        return None                                       # no live child, or unknown launch time = bound unknown = spent
    if left <= 0:
        rows = [f"agent_type={atype} agent_id={payload.get('agent_id')} late_child={i} age_s={int(t - ts)} bound_s={int(L.t5())}" for i in ids]
        return ("expired", ids, rows)
    return ("block", ids, left)


def main():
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
        if res is None:
            return
        if res[0] == "block":
            # HOOK-CHANGE-TRIAGE hook-message-contract: the note carries the session id so a live session's own note is not a run_tests TELEMETRY-LEAK.
            # a valid pause: the stop passes silently; the hand-back gate owns the correction
            _record_note(NAME, "live-pass", ",".join(res[1]), payload.get("session_id"))
            return
        emit_moment(SITE, "cause=bg-timeout late=%s" % ",".join(res[1]), res[2])
        _record_note(NAME, "live-release", ",".join(res[1]), payload.get("session_id"))
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


if __name__ == "__main__":
    main()
    sys.exit(0)
