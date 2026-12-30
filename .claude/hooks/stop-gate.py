#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Option pipeline Stop hook (design: docs/harness/option-pipeline-v2.md sections 5.3 to 5.6, 6, 7).

Subagent transcripts (`<transcript path without .jsonl>/subagents/agent-*.jsonl`, design K31) are read from the byte
offset consumed at the previous Stop: their Write/Edit calls join V4 and the tool counter, their SubagentHandback
messages join the decision-prose scope. On a SubagentStop payload (hook_event_name "SubagentStop") the hook checks only
the subagent's final report (`_handback.report_text`: the SubagentHandback message, else the payload's last message; plus the
payload's last message itself, and the last text of its transcript only when neither holds text; S5 prose questions and
`ask-user` lines of each source, each through the scope-first gate) and holds it once per question, at most 2 per agent; it is registered for SubagentStop in `.claude/settings.json` (no matcher, every
subagent type; a return with no question allows silently, a payload with no message or transcript allows and records an event).
The same SubagentStop appends a run row to runs.jsonl for an option-scout or option-reviewer (NF-08; pipeline records name these
agent ids), and holds a return that lists unrecorded decisions once per id (`_subagent_decision_hold`); ids it does not hold are
handed to the next main Stop, which records them as an event row (BD-5).

Checks the turn being ended: S5 (a prose question to the user), V3 (a decision-json block that fails the schema or
whose pipeline_ref does not resolve), V4 (a declared tier below the files touched), S3b (headless run with no
decision record although it dispatched subagents or ran tool calls), plus S4 (correction events) and S6 (headless
session summary). Evaluation precedence S5, V3, V4, S3b; the first violation that is not yet capped blocks.

  headless (LAIATH_HEADLESS_GOAL == "1"): blocks, at most once per key, once per chain, 3 per session; all
    once-per-key state lives in the hook's own state file, never in stop_hook_active (read only for the chain flag).
  interactive: S5 (a prose question without its own valid escalation record, design 17) and S3b block under the same
    caps; V3 and V4 become an event only (no systemMessage). Every interactive Stop writes an S6 event row.
  A prose question whose sentence (or the line before it) cites a valid escalation d- id is not S5: event
    outcome prose-in-scope.

OPTION_PIPELINE_BYPASS=1 (launcher env) and the library kill switch allow silently. Every failure path allows (the
catch-all records a hook error and exits 0). Registered in `.claude/settings.json`.

Hook input (stdin JSON): {"hook_event_name": "Stop", "session_id", "transcript_path", "stop_hook_active",
  "last_assistant_message", "background_tasks": [...]}
Hook output (stdout JSON, only when blocking or reporting):
  {"decision": "block", "reason": "<full recovery>"}   (block; the interactive V3/V4 notice is an event only)
"""

from __future__ import annotations

import json
import os
import sys
import time

for _stream in (sys.stdout, sys.stderr):      # R3-A2-5: ensure_ascii=False output must survive an ASCII or cp1252 stdout
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_hook_error
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR stop-gate helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "stop-gate"
# FB6 (R1-F1D-4): the S3b text lives in `_option_pipeline.py`; this sentence names the route that answers a co-fired claim-audit hold
CLAIM_ROUTE_SENTENCE = ("If the claim-audit Stop hook also held this turn, one claim-decisions block for its claims counts as a "
                        "recorded decision for this check, so answering that hold answers this one.")
WAIT_NOTE_TEXT = ("waiting on %s for %d turns without a completion; check its state (ListAgents / task output) and, "
                  "if it is stuck, report it or re-dispatch")
LOCK_BROKEN_MESSAGE = ("HOOK-NOTE stop-gate: a stale gate lock of this session (older than %d s) was broken and "
                       "taken; the decision check ran normally.")
STATE_INVALID_MESSAGE = ("HOOK-NOTE stop-gate: the gate state file of this session is unreadable, so decisions "
                         "were not checked this Stop; the file was not changed (delete .option-pipeline/gate/<session>.json to reset it).")


# HOOK-CHANGE-TRIAGE hook-message-contract: the state-invalid and lock-failed stdout notices go to record_note; failure was "systemMessage expected, stdout empty"; verdict: TEST-WRONG (hook kept); evidence: SID-009 M3 (internal-fault text goes to the fault log) and M4 (silent pass, exit 0 allow with nothing to deny); action: tests and mutant anchor edited.
def _note(text):
    """Fault/notice text goes to the fault log, never stdout (SID-009 M3/M4). Never raises."""
    try:
        import _hook_errors
        _hook_errors.record_note(NAME, "stop-warn", text)
    except Exception:
        pass


def _valid_pause_hit(payload, role, kinds, bind_line=None, ids_out=None):
    """True when `_valid_pause` finds a pause of one of `kinds` (live-only kinds; never a kind that would release a
    decision, escalation or question check); emits `valid_pause.hit`. With `bind_line`, at least one id of the pause must occur in
    that announced line (the S8 id binding of `_valid_pause.py` step 6); a dead or unknown id is no hit. Any failure returns False and the old check runs (fail open)."""
    try:
        from _valid_pause import valid_pause
        p = valid_pause(payload, role)
        if p is None or p.kind not in kinds:
            return False
        if bind_line is not None and not any(i in bind_line for i in p.ids):
            return False
        if ids_out is not None:
            ids_out.extend(i for i in p.ids if bind_line is None or i in bind_line)
        try:
            from _hook_errors import append_event
            sid = payload.get("session_id")
            append_event(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or "",
                         {"event_name": "valid_pause.hit", "timestamp": time.time(), "session_id": sid if isinstance(sid, str) else "",
                          "hook": NAME, "role": role, "kind": p.kind, **(getattr(p, "extra", None) or {})})
        except Exception:
            pass
        return True
    except Exception:
        return False


def _quarantine_state(L, root, sid):
    """F6: rename an invalid state file to `<name>.bad` once, so the next stop starts from an empty state. Never raises, never deletes."""
    if not L.RELEASE_ENFORCE.get("F6"):
        return
    try:
        path = L.state_path(root, sid)
        os.replace(path, path + ".bad")
    except Exception:
        pass


def _event(L, root, sid, stage, action, released_by, headless, subagent, started, **kw):
    ceiling = 0 if stage == "S8" else L.STOP_SESSION_CAP     # S8 has no session cap
    ev = L.make_event(sid, "Stop", stage, action, released_by, headless=headless, subagent=subagent,
                      session_ceiling=ceiling, ms=int((time.monotonic() - started) * 1000), **kw)
    L.write_event(root, ev)


def _error_event(L, root, sid, headless, subagent, started, tag):
    _event(L, root, sid, "S3", "allow", "error", headless, subagent, started, outcome="error:" + tag)


def _scan_denies(L, sid):
    """R1-A-1 (I-14): at a main-thread Stop, append a `telemetry:hook.deny:<hook>:<kind>` row to the active task's
    `harness-gaps.md` for each hook that denied this session 3 times or more (`gap_record.scan_denies`, write mode).
    Fails open: a missing task, events file or script, or any error, changes nothing."""
    try:
        base = L.project_dir()
        task = L.active_task_dir(base)
        script = os.path.join(base, ".laiath", "scripts", "gap_record.py")
        if not task or not os.path.isfile(script):
            return
        import importlib.util
        from pathlib import Path
        spec = importlib.util.spec_from_file_location("_gap_record_stop", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for d in (os.path.join(base, "telemetry_local"), os.path.join(base, ".laiath", "telemetry")):
            ev = os.path.join(d, "events.ndjson")
            if os.path.isfile(ev):
                mod.scan_denies(Path(ev), Path(task) / mod.FILENAME, session=sid, write=True)
    except BaseException as e:  # noqa: BLE001 - never block a Stop
        if isinstance(e, SystemExit):
            raise


def main():
    started = time.monotonic()
    payload = None
    L = None
    root = sid = None
    headless = subagent = False
    try:
        try:
            import _option_pipeline as L
        except Exception as e:
            hook_error(NAME, e, payload, "open")      # payload is still None here: nothing was read yet
        if not L.OPTION_PIPELINE_ENABLED:
            sys.exit(0)
        try:
            _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
            if not _raw.strip():
                sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
            payload = json.loads(_raw)   # any stdin encoding
            if not isinstance(payload, dict):
                raise ValueError("payload is not an object")
        except Exception as e:
            hook_error(NAME, e, None, "open")
        fault_point(NAME)
        L.set_payload(payload)                         # session pointer reads (scan-denies, task dir) resolve this payload's session
        headless = os.environ.get("LAIATH_HEADLESS_GOAL") == "1"
        subagent = "agent_id" in payload
        sid = L.effective_session_id(payload)
        root = L.pipeline_root()
        if os.environ.get("OPTION_PIPELINE_BYPASS") == "1":
            if sid:
                _event(L, root, sid, "S3", "allow", "bypass", headless, subagent, started, outcome="bypass")
            sys.exit(0)
        if sid is None:
            sys.exit(0)  # R2b: nothing written, no state key exists
        fault_point(NAME + ".state")
        peek, status = L.read_state(root, sid)
        if status == "invalid":
            _error_event(L, root, sid, headless, subagent, started, "state-invalid")
            record_hook_error(NAME, ValueError("state file invalid, not overwritten"), payload, "note")
            _note(STATE_INVALID_MESSAGE)
            _quarantine_state(L, root, sid)
            sys.exit(0)
        if payload.get("hook_event_name") == "SubagentStop":
            _subagent_stop(L, root, sid, payload, headless, peek, started)
            sys.exit(0)
        _scan_denies(L, sid)
        fault_point(NAME + ".transcript")
        last_message = payload.get("last_assistant_message")
        last_message = last_message if isinstance(last_message, str) else ""
        entries, truncated, tr_ok = [], False, False
        tp = payload.get("transcript_path")
        if isinstance(tp, str) and tp:
            try:
                entries, truncated = L.read_tail(tp)
                tr_ok = True
            except OSError:
                tr_ok = False
        sub = None
        if tr_ok:
            fault_point(NAME + ".subagents")
            try:
                sub = L.read_subagents(tp, peek["scope"].get("sub_offsets") or {}, L.project_dir())
            except OSError:
                sub = None                    # fail open: subagent transcripts stay unread this Stop (K31)
        an = L.analyze_stop(last_message, entries, peek["scope"]["marker"], root, sid, L.project_dir(),
                            transcript_ok=tr_ok, truncated=truncated, sub=sub, state=peek)
        if subagent:
            an["register_open"] = None
            an["open_state"] = None               # The open-work pause check is for the main thread's closing only
        vwarn = None
        if an.get("validator_errors"):       # R3-A1-1: a validator fault skipped a block: visible hook error, event, allow
            rec = record_hook_error(NAME, RuntimeError("validator fault, block skipped: " + an["validator_errors"][0]), payload, "open")
            _error_event(L, root, sid, headless, subagent, started, "validator")
            vwarn = ("HOOK-ERROR %s %s: %d decision block(s) were not checked (validator fault); S3 skipped them [key=%s]"
                     % (NAME, rec.get("exc_type"), len(an["validator_errors"]), rec.get("key")))
        fault_point(NAME + ".lock")
        bg = payload.get("background_tasks")
        # A wait-form closing line naming a live id is a pause. `_valid_pause.check` returns live-agent/live-shell
        # before wait-line (never reached when a live id exists), so all three are honoured, each only when an id of the pause
        # occurs in the closing paragraph of the announced sentence (bind_line); a dead or unknown id keeps the S8 block.
        _ann = an.get("announced")
        wait_ids = []
        live_pause = bool(
            not subagent and isinstance(_ann, dict) and _ann.get("waitform")
            and _valid_pause_hit(payload, "main-headless" if headless else "main",
                                    ("live-agent", "live-shell", "wait-line"), bind_line=str((an.get("announced_view") or {}).get("context") or _ann.get("line") or ""),
                                    ids_out=wait_ids))
        if (not live_pause and not subagent and isinstance(an.get("open_state"), dict) and not _ann
                and _valid_pause_hit(payload, "main-headless" if headless else "main", ("live-agent", "live-shell"))):
            live_pause = True        # an open-state closing with no announced line is free only while a bound live agent or shell exists
        wait_due = []

        def _on_break(age):                        # the break is an event and a visible note, like a state fault
            nonlocal vwarn
            _error_event(L, root, sid, headless, subagent, started, "lock-broken")
            vwarn = (vwarn + " " if vwarn else "") + LOCK_BROKEN_MESSAGE % L.LOCK_STALE_S
        try:
            with L.locked(root, sid, on_break=_on_break):
                state, status = L.read_state(root, sid)
                if status == "invalid":
                    _error_event(L, root, sid, headless, subagent, started, "state-invalid")
                    _note(STATE_INVALID_MESSAGE)
                    _quarantine_state(L, root, sid)
                    sys.exit(0)
                L.note_prose_questions(state, an.get("prose_notes"))      # C5 across messages: a passing prose question owns its id
                res = L.stop_decide(state, an, headless, bool(payload.get("stop_hook_active")),
                                    bg if isinstance(bg, list) else bool(bg),
                                    claim_decisions=lambda: L.claim_decision_count(None, sid, payload.get("cwd")),
                                    live=live_pause)
                wait_due = L.note_wait(state, [str(i) for i in wait_ids] if live_pause else [])      # GAP-50k: advisory only
                handed = [] if subagent else L.take_handed(state, root, sid)     # BD-5 b: subagent decisions left to main
                L.write_state(root, sid, state)
        except L.LockError:
            _event(L, root, sid, "S3", "allow", "error", headless, subagent, started, outcome="lock-failed")      # OPT-G34
            if vwarn:
                _note(vwarn)
            sys.exit(0)
        # state is durably replaced: ledger, events and output follow
        feats = list(an["features"])
        for b in res["new_blocks"]:
            L.append_ledger(root, sid, b["lineage"], b["decision"], rev=b.get("rev"), supersedes=b.get("supersedes"), headless=headless)
            # the witness the audit joins ledger rows to (OPT-G24): one event per row, outcome ledger:r<rev>
            _event(L, root, sid, "S4", "allow", "none", headless, subagent, started, lineage_id=b["lineage"], tier=b["tier"],
                   key=b["id"], outcome="ledger:r%d" % (b.get("rev") or 1))
        if res["new_blocks"]:
            # the rows this Stop appended are its own: the next Stop reads decide.py rows only from after them
            try:
                with L.locked(root, sid):
                    st2, st2_status = L.read_state(root, sid)
                    if st2_status == "ok":
                        st2["scope"]["ledger_pos"] = L.ledger_size(root)
                        L.write_state(root, sid, st2)
            except (L.LockError, OSError):
                pass
        for b in res["s4"]:
            _event(L, root, sid, "S4", "allow", "none", headless, subagent, started, lineage_id=b["lineage"], tier=b["tier"],
                   matched_features=feats, key=b["id"], escalated_to_user=b["decision"].get("escalated_to_user") is True)
        v = res["violation"]
        out = None
        for pq in an.get("prose_in_scope") or []:       # design 17: a prose question with a valid escalation record
            _event(L, root, sid, "S5", "allow", "none", headless, subagent, started, matched_features=feats + ["prose_question"],
                   escalated_to_user=True, outcome="prose-in-scope", key=pq["key"])
        for _f in an.get("release_shadow") or []:          # F12 shadow: the verdict is computed, the old result stands
            _event(L, root, sid, "S8", "allow", "none", headless, subagent, started, outcome="release-shadow:" + _f, key=_f)
        if res.get("s8_live_unknown"):
            _event(L, root, sid, "S8", "allow", "none", headless, subagent, started,
                   matched_features=list(dict.fromkeys(feats + ["announced_step"])), block_n=0,
                   outcome="announced-step-live-unknown", key=res["s8_live_unknown"]["key"])
        if not headless:
            # interactive (S8): S5, S3b and S8 block once under their Stop caps; V3 and V4 stay event-only
            blocked = v if res["action"] == "block" else None
            for pv in res["pending"]:
                if blocked is not None and pv is blocked:
                    continue
                s3b_f, kw = _s3b_diag(pv, res)
                rel = res["released_by"] if (pv is v and pv["code"] in ("S5", "S3b", "S8")) else "none"
                _event(L, root, sid, L.violation_stage(pv), "allow", rel, False, subagent, started, lineage_id=pv["lineage"],
                       tier=pv["tier"], matched_features=feats + _code_features(pv) + s3b_f + L.v4_features(pv),
                       block_n=res["block_n"] if pv is v else 0,
                       outcome=_outcome(pv, "allow"), key=pv["key"] if pv["code"] != "S3b" else None, **kw)
            if blocked is not None:
                s3b_f, kw = _s3b_diag(v, res)
                _event(L, root, sid, L.violation_stage(v), "block", "none", False, subagent, started, lineage_id=v["lineage"],
                       tier=v["tier"], matched_features=feats + _code_features(v) + s3b_f + L.v4_features(v),
                       block_n=res["block_n"], outcome=_outcome(v), key=None if v["code"] == "S3b" else v["key"], **kw)
                out = {"decision": "block", "reason": L.stop_reason(v)}
                if v["code"] == "S3b":      # the route that answers a co-fired claim hold, in both forms of S3b
                    out["reason"] += " " + CLAIM_ROUTE_SENTENCE
            # OI-5: every interactive Stop leaves an event row, with or without a question; the event schema fixes the S6 action
            # to `allow`, so a blocking interactive Stop is carried by the outcome `s6:block` (FC7: "s6:" + decision)
            _event(L, root, sid, "S6", "allow", "none", False, subagent, started,
                   matched_features=_s6_features(feats, state, res), decision_records=res["stored"],
                   outcome="s6:block" if blocked is not None else "s6:allow")
        elif res["action"] == "block":
            f2 = feats + _code_features(v)
            s3b_f, kw = _s3b_diag(v, res)
            f2 += s3b_f + L.v4_features(v)
            _event(L, root, sid, L.violation_stage(v), "block", "none", True, subagent, started, lineage_id=v["lineage"],
                   tier=v["tier"], matched_features=f2, block_n=res["block_n"], outcome=_outcome(v),
                   key=None if v["code"] == "S3b" else v["key"], **kw)
            out = {"decision": "block", "reason": L.stop_reason(v)}
            if v["code"] == "S3b":      # the route that answers a co-fired claim hold, in both forms of S3b
                out["reason"] += " " + CLAIM_ROUTE_SENTENCE
            # FC1: the headless block leaves the per-Stop S6 row too (allow and interactive paths already did); the event schema
            # fixes the S6 action to `allow`, so the block is carried by the outcome `s6:block` (FC7)
            _event(L, root, sid, "S6", "allow", "none", True, subagent, started,
                   matched_features=_s6_features(feats, state, res), decision_records=res["stored"], outcome="s6:block")
        else:
            if v is not None:
                f2 = feats + _code_features(v)
                s3b_f, kw = _s3b_diag(v, res)
                f2 += s3b_f + L.v4_features(v)
                _event(L, root, sid, L.violation_stage(v), "allow", res["released_by"], True, subagent, started, lineage_id=v["lineage"],
                       tier=v["tier"], matched_features=f2, block_n=res["block_n"], outcome=_outcome(v, "allow"),
                       key=None if v["code"] == "S3b" else v["key"], **kw)
            _event(L, root, sid, "S6", "allow", "none", True, subagent, started,
                   matched_features=_s6_features(feats, state, res), decision_records=res["stored"], outcome="s6:allow")
        if handed:      # BD-5 b: a non-blocking notice line (a blocking main notice is not admitted), one event per id
            for did in handed:
                _event(L, root, sid, "S3", "allow", "none", headless, False, started, matched_features=["subagent_decision_unrecorded"],
                       outcome="subagent-decisions:notice-main", key=did[-64:])   # event only: no user copy
        # HOOK-CHANGE-TRIAGE hook-message-contract: the interactive V3/V4 systemMessage, stop_notice and the vwarn merge into stdout are deleted;
        # failure was "systemMessage expected, stdout empty" in 6 tests; verdict: TEST-WRONG (hook kept); evidence: SID-009 M3/M4; action: tests, model and mutant table edited, event S6 stays.
        if vwarn:
            _note(vwarn)
        if res.get("notice") and res["action"] != "block" and not wait_due:     # F2/F5: a non-closing notice, systemMessage only
            out = dict(out or {}, systemMessage=res["notice"])
        if wait_due:        # GAP-50k: one visible non-blocking note per id; the pause stays valid and nothing is cancelled
            wmsg = "; ".join(WAIT_NOTE_TEXT % (i, L.WAIT_NOTE_THRESHOLD) for i in wait_due)
            out = dict(out or {}, systemMessage=wmsg)
        if out is not None:
            print(json.dumps(out, ensure_ascii=False))
        sys.exit(0)
    except SystemExit:
        raise
    except Exception as e:
        try:
            if L is not None and root and sid:
                _error_event(L, root, sid, headless, subagent, started, type(e).__name__[:40])
        except Exception:
            pass
        hook_error(NAME, e, payload, "open")


def _code_features(v):
    if v["code"] == "S5":
        return ["prose_question"]
    if v["code"] == "S8":
        return ["unreported_result"] if v.get("kind") == "unreported" else ["open_work_pause"] if v.get("kind") == "open-state" else ["announced_step"]
    return []


def _outcome(v, action="block"):
    if v["code"] == "S5":
        return "prose"
    if v["code"] == "S8":
        if v.get("kind") == "unreported":
            return "unreported-result" if action == "block" else "unreported-result-released"
        if v.get("kind") == "open-state":
            return "open-work-pause" if action == "block" else "open-work-pause-released"
        return "announced-step" if action == "block" else "announced-step-released"
    return v["code"]


def _s3b_diag(v, res):
    """The S3b diagnostics of one event row, the same on the interactive and the headless path (OP-09: the interactive row carried only
    `decision_records`, so the S3b variant could not be told from the log). Returns (extra features, extra event fields); empty for any
    other violation. `decision_records` here is what S3b counted: every stored decision, T0 included (the gate JSON `decision_records`
    and the S6 `tier_records` count T1/T2 only)."""
    if v["code"] != "S3b":
        return [], {}
    f = ["tools:%d" % v.get("tools", 0), "subret:%d" % v.get("subret", 0)]
    if v.get("incomplete"):
        f += ["incomplete", "prose:%d" % v.get("prose", 0), "units:%d" % v.get("units", 0)]
    return f, {"decision_records": res["stored"]}


def _s6_features(feats, state, res):
    """Features of the per-Stop S6 row: `tier_records` never above the stored count the row reports (the stored map is capped, the
    state counter is not; R1-w7reviewb-10), and `claim_decisions:<n>` when the claim channel suppressed S3b (R1-w7reviewb-7)."""
    f = feats + ["tier_records:%d" % min(state["decision_records"], res["stored"])]
    if res.get("claim_decisions"):
        f.append("claim_decisions:%d" % res["claim_decision_n"])
    return f


def _last_assistant_text(L, path):
    """Text of the last assistant entry of a subagent transcript (fallback when the payload has no message)."""
    entries, _trunc = L.read_tail(path)
    for e in reversed(entries):
        t = L._assistant_text(e)
        if t:
            return t
    return ""


def _resolve_subagent_transcript(payload, agent_id):
    """Resolve `agent_transcript_path`, falling back to `<transcript_dir>/subagents/agent-<agent_id>.jsonl` when omitted."""
    raw_tp = payload.get("agent_transcript_path")
    if isinstance(raw_tp, str) and raw_tp:
        return raw_tp
    if raw_tp is not None and raw_tp != "":         # non-string corrupt field: preserve fail-open diagnostic
        return None
    parent_tp = payload.get("transcript_path")
    if isinstance(parent_tp, str) and parent_tp.endswith(".jsonl") and agent_id != "unknown":
        cand = os.path.join(parent_tp[:-6], "subagents", "agent-%s.jsonl" % agent_id)
        if os.path.isfile(cand):
            return cand
    return None


def _has_tool_only_assistant_turn(L, path):
    """True when the final turn in a readable subagent transcript is a non-SubagentHandback tool_use with no text."""
    try:
        entries, _trunc = L.read_tail(path)
    except (OSError, ValueError):
        return False
    last_idx = None
    for idx in range(len(entries) - 1, -1, -1):
        e = entries[idx]
        if not isinstance(e, dict):
            continue
        et = e.get("type")
        if et == "user":
            return False                            # trailing user/tool_result awaits an unflushed final assistant turn
        if et == "assistant":
            last_idx = idx
            break
    if last_idx is None:
        return False
    last_msg = entries[last_idx].get("message")
    target_id = last_msg.get("id") if isinstance(last_msg, dict) and isinstance(last_msg.get("id"), str) and last_msg.get("id") else None
    turn_entries = [entries[last_idx]]
    if target_id is not None:
        for idx in range(last_idx - 1, -1, -1):
            e = entries[idx]
            if not isinstance(e, dict):
                continue
            if e.get("type") == "user":
                break
            if e.get("type") != "assistant":
                continue
            m = e.get("message")
            if isinstance(m, dict) and m.get("id") == target_id:
                turn_entries.append(e)
            else:
                break
    saw_non_handback_tool = False
    for e in turn_entries:
        msg = e.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for b in content:
            if not isinstance(b, dict):
                continue
            bt = b.get("type")
            if bt == "text" and isinstance(b.get("text"), str) and b.get("text").strip():
                return False
            if bt == "tool_use":
                if b.get("name") == "SubagentHandback":
                    return False
                saw_non_handback_tool = True
    return saw_non_handback_tool


def _subagent_stop(L, root, sid, payload, headless, peek, started):
    """SubagentStop (design 17, row 36): a subagent's return that ends with a question for the user, or a
    `NEXT: ask-user` line, without its own valid escalation record is held once per question (cap 2 per agent), whether
    the question sits in the handback message or in the payload's last message. The payload is read defensively (DR-F4):
    no text in any source and no transcript text fail open with an event."""
    agent_id = payload.get("agent_id")
    agent_id = agent_id if isinstance(agent_id, str) and agent_id else "unknown"
    _event(L, root, sid, "S3", "allow", "none", headless, True, started, matched_features=["subagent_return"],
           outcome="subagent-return:%s" % (payload.get("agent_type") or "unknown"), key=("subret:%s" % agent_id)[-64:])
    import _handback                                # only this path needs it: a Stop never loads it
    tp = _resolve_subagent_transcript(payload, agent_id)
    safe = {**payload, "agent_transcript_path": tp}
    parent_tp = payload.get("transcript_path")
    can_retry = bool(
        (tp and os.path.exists(os.path.dirname(tp) or "."))
        or (
            tp is None
            and payload.get("agent_transcript_path") in (None, "")
            and isinstance(parent_tp, str)
            and parent_tp.endswith(".jsonl")
            and agent_id != "unknown"
            and os.path.exists(os.path.dirname(parent_tp) or ".")
        )
    )
    # every source of the return is checked (R2-ca5cr2-1): the handback message (`_handback.report_text`, which returns it even
    # when it holds no question or is empty) and the payload's own last message; a question in either one holds the return
    texts = []
    max_attempts = 4 if can_retry else 1
    for attempt in range(max_attempts):
        if attempt > 0:
            time.sleep(0.04)
            if tp is None:
                tp = _resolve_subagent_transcript(payload, agent_id)
                safe = {**payload, "agent_transcript_path": tp}
        for t in (_handback.report_text(safe), payload.get("last_assistant_message")):
            if isinstance(t, str) and t and t not in texts:
                texts.append(t)
        if not texts and tp:                        # no text at all: the last text of the subagent transcript
            try:
                t = _last_assistant_text(L, tp)
            except (OSError, ValueError):
                t = ""
            if t:
                texts.append(t)
        if texts:
            break
    _pipeline_run_row(L, root, sid, safe, headless, started, texts)
    if not texts:
        if tp and payload.get("agent_type") not in L.PIPELINE_RUN_AGENTS and _has_tool_only_assistant_turn(L, tp):
            return                                  # legitimate tool-only subagent completion (no prose question or decision listing)
        _event(L, root, sid, "S5", "allow", "error", headless, True, started, outcome="error:subagent-stop-no-message",
               key="sub-none")
        return
    try:                                            # F15 (shadow): an announced step in a subagent return is event-only, never a block
        for t in texts:
            if L._announced_full(t):
                _event(L, root, sid, "S8", "allow", "none", headless, True, started, outcome="release-shadow:F15", key=("subret:%s" % agent_id)[-64:])
                break
    except Exception:
        pass
    questions, seen = [], set()
    for t in texts:                                 # one gate call per message (ids counted within a message); a sentence of two messages counts once
        for sent, g in L.subagent_stop_questions(t, root, sid, peek):
            if sent not in seen:
                seen.add(sent)
                questions.append((sent, g))
    if questions and not _valid_pause_hit(safe, "subagent", ("live-agent", "live-shell", "wait-line")) and _subagent_question_hold(L, root, sid, headless, started, agent_id, questions):
        return                                      # a question hold ends this Stop; the decision check runs at the next return
    _subagent_decision_hold(L, root, sid, safe, headless, started, agent_id, texts)


def _subagent_question_hold(L, root, sid, headless, started, agent_id, questions):
    """Hold the return once per question (see `_subagent_stop`). Returns True when this Stop printed a block."""
    for sent, g in questions:
        if g["result"] != "deny":
            _event(L, root, sid, "S5", "allow", "none", headless, True, started, matched_features=["prose_question"],
                   escalated_to_user=True, outcome="subagent-in-scope", key=L.sentence_key(sent) or "qs-empty")
    try:
        with L.locked(root, sid):
            state, status = L.read_state(root, sid)
            if status == "invalid":
                _error_event(L, root, sid, headless, True, started, "state-invalid")
                return False
            res = L.subagent_stop_decide(state, agent_id, questions)
            if res["action"] == "block":
                L.write_state(root, sid, state)
    except L.LockError:
        _event(L, root, sid, "S5", "allow", "error", headless, True, started, outcome="lock-failed", key="sub-lock")
        return False
    if res["sentence"] is None:
        return False
    key = L.sentence_key(res["sentence"]) or "qs-empty"
    if res["action"] == "block":
        _event(L, root, sid, "S5", "block", "none", headless, True, started, matched_features=["prose_question", "subagent_stop"],
               block_n=res["block_n"], outcome="subagent-stop:" + str(res["why"]), key=key)
        print(json.dumps({"decision": "block", "reason": L.SUBAGENT_STOP_REASON % res["sentence"]}, ensure_ascii=False))
        return True
    else:
        _event(L, root, sid, "S5", "allow", res["released_by"], headless, True, started,
               matched_features=["prose_question", "subagent_stop"], block_n=res["block_n"],
               outcome="subagent-stop:" + str(res["why"]), key=key)
    return False


def _handback_delivered(tp):
    """True when the subagent transcript holds a delivered SubagentHandback (its run has ended: a hold cannot be answered)."""
    if not tp:
        return False
    import _handback
    try:
        return _handback.delivery(tp, strict=False)["state"] == "delivered"
    except (OSError, ValueError):
        return False


def _subagent_decision_hold(L, root, sid, payload, headless, started, agent_id, texts):
    """Hold a subagent return that lists decisions ("Decisions I made myself" section) the decision ledger does not hold, once
    per decision id (cap per agent); the hold text names both remedies (decide.py record, or a decisions json block when that
    call is refused; one rule text, L.subagent_decision_rule, BD-6). Not held, and handed to main at once (BD-5 c): an agent whose
    definition grants no Bash, and a return delivered by SubagentHandback (the run has ended). An unrecorded id this Stop does not
    hold (held before, or past a cap) gets an allow event released_by cap (BD-5 a). Every unrecorded id that is not held is handed
    to the next main Stop, which names it in a non-blocking notice (BD-5 b; a blocking main notice is not admitted)."""
    ids = []
    for t in texts:
        for did in L.subagent_listed_decisions(t):
            if did not in ids:
                ids.append(did)
    if not ids:
        return
    recorded = {did for did in ids if L.ledger_row(root, sid, did) is not None}
    unrecorded = [did for did in ids if did not in recorded]
    if not unrecorded:
        return
    no_hold = not L.agent_has_bash(L.project_dir(), payload.get("agent_type")) or _handback_delivered(payload.get("agent_transcript_path"))
    try:
        with L.locked(root, sid):
            state, status = L.read_state(root, sid)
            if status == "invalid":
                _error_event(L, root, sid, headless, True, started, "state-invalid")
                return
            if no_hold:
                res = {"action": "allow", "ids": [], "key": None, "released": [], "handed": unrecorded}
            else:
                res = L.subagent_decision_hold(state, agent_id, ids, recorded)
                res["handed"] = res["released"]
            L.hand_to_main(state, res["handed"])
            L.write_state(root, sid, state)
    except L.LockError:
        _event(L, root, sid, "S3", "allow", "error", headless, True, started, outcome="lock-failed", key="sub-lock")
        return
    for did in res["released"]:
        _event(L, root, sid, "S3", "allow", "cap", headless, True, started, matched_features=["subagent_decision_unrecorded"],
               outcome="subagent-decisions:unrecorded-released", key=("subd:%s:%s" % (agent_id, did))[-64:])
    if no_hold:
        for did in res["handed"]:
            _event(L, root, sid, "S3", "allow", "none", headless, True, started, matched_features=["subagent_decision_unrecorded"],
                   outcome="subagent-decisions:handed-to-main", key=("subd:%s:%s" % (agent_id, did))[-64:])
    if res["action"] != "block":
        return
    _event(L, root, sid, "S3", "block", "none", headless, True, started,
           matched_features=["subagent_decision_unrecorded"], block_n=1, outcome="subagent-decisions:unrecorded",
           key=res["key"][-64:])
    print(json.dumps({"decision": "block", "reason": L.subagent_decision_reason(res["ids"])}, ensure_ascii=False))


def _pipeline_run_row(L, root, sid, payload, headless, started, texts):
    """NF-08: an option-scout or option-reviewer SubagentStop appends its run row (runs.jsonl); a pipeline record names these agent
    ids. Fails open: a failed write is a hook-error note and an event, never a block."""
    if payload.get("agent_type") not in L.PIPELINE_RUN_AGENTS:
        return
    try:
        if not L.append_run(root, sid, payload.get("agent_id"), payload.get("agent_type"), texts[0] if texts else ""):
            raise ValueError("run row refused (agent id missing or invalid)")
    except Exception as e:
        record_hook_error(NAME, e, payload, "note")
        _error_event(L, root, sid, headless, True, started, "run-row")


if __name__ == "__main__":
    main()
