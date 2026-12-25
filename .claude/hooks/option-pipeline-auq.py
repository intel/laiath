#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Option pipeline AskUserQuestion hook (design: docs/harness/option-pipeline-v2.md sections 5.1, 5.2, 5.7, 6, 7, 8).

PreToolUse on AskUserQuestion. Scope first, in every mode (design 17, library `question_gate`): each question must cite
its own `d-` id whose ledger row passes checks C1-C8 (escalated, one of the four kinds or a DC-STD-005 section 4
condition, subject equal to the question, escalation evidence plus a pipeline reference, id not used for another
question, an authorization naming a user-only action, a credential question with a credential-kind record). No
question class is released by its shape and no question is released by a count.
  S1 interactive main (no `agent_id`, env LAIATH_HEADLESS_GOAL != "1"): a question that passes is allowed (event with
    escalated_to_user true, state esc_used); any other is denied every time with `auq_scope_reason` (state denied).
  S2 interactive subagent: a question that passes is denied with the subagent-return text (the subagent returns it
    to its parent, which asks it with the same id); any other is denied. No parent counter is written.
  S2 headless (main or subagent): a question that passes is allowed with an injected context: a credential or secret record
    gets the blocked-line text (`INFRA-ABORT user-only <kind> <d-id>`); an authorization record is approved by the run: one row
    is appended to `gate/<session_id>.approvals.jsonl` (`append_headless_record`) and the text tells the agent to carry out the
    action and go on (a row that cannot be written gives the skip-and-list-as-blocked text, the action is not approved); any other record
    gets the no-answerer text. Any question that does not pass is denied (R8) with `auq_reason`; there is no R5 pipeline-record release (P7b). A headless subagent counts in its own state key `<sid>__a-<agent_id>`.

Before the gate, a decide.py or flow_verify.py Bash call of the turn that hides its exit code (pipe, `|| true`, `; echo`) denies the
question (`masked-exit-code`). An interactive allow prints one provenance line (d- id, kind, scout and reviewer agent ids).

PostToolUse on AskUserQuestion (R1-rework-15): each answered question that cites one d- id gets its answer recorded by the library
function `record_user_answer` (the code of `decide.py answer`); nothing is printed.

OPTION_PIPELINE_BYPASS=1 (launcher env) and the library kill switch allow silently. Every failure path allows (the
catch-all records a hook error and exits 0); a deny is printed only after the state was replaced.

Hook input (stdin JSON): {"hook_event_name": "PreToolUse", "tool_name": "AskUserQuestion", "session_id", "tool_input":
  {"questions": [...]}, optional "agent_id"}
Hook output (stdout JSON, only when denying, nudging or reporting):
  {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": "..."},
   "systemMessage": "<one sentence>"}
  {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow", "additionalContext": "..."}}
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

for _stream in (sys.stdout, sys.stderr):      # R3-A2-5: ensure_ascii=False output must survive an ASCII or cp1252 stdout
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# HOOK-CHANGE-TRIAGE hook-message-contract: option-pipeline-auq.py module docstring only (R5 caps 3 per lineage, 5 per session added); no code or message change; verdict: TEST-WRONG-doc (hook kept); evidence: the module docstring omitted the R5 caps; _option_pipeline.py:39-40 (LINEAGE_CAP, SESSION_CAP); action: docstring edited.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_hook_error, system_cap
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR option-pipeline-auq helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "option-pipeline-auq"
# R1-rework-14: the outcome names the shape class of the question (`_question_class`), never what the question is about: a
# credential question with a menu of routes is shape D, so the old names "decision" and "credential" misread as kinds
CLASS_NAMES = {"C": "shape-c", "D": "shape-d", "U": "shape-u"}


def _annotate_multi_question(L, reason: str, gate: dict, questions: list, prior=None) -> str:
    """Tag line 1 of `reason` with `[question i/N (<d-id>)]` when a multi-question AskUserQuestion call fails."""
    if len(questions) <= 1 or " — " not in reason:
        return reason
    per = gate.get("per_question") or []
    idx = next((i for i, w in enumerate(per) if w), 0)
    did = gate.get("ids", [])[idx] if idx < len(gate.get("ids", [])) else None
    if not did and idx < len(questions):
        found = list(dict.fromkeys(L.DECISION_ID_RE.findall(questions[idx].get("text", ""))))
        did = ",".join(found) if found else "no d-id"
    tag = "[question %d/%d (%s)] " % (idx + 1, len(questions), did or "no d-id")
    head, rest = reason.split(" — ", 1)
    cand = head + " — " + tag + rest
    again = isinstance(prior, list) and prior and isinstance(prior[0], int) and prior[0] >= 1
    cap = L.SCOPE_REPEAT_MAX_BYTES if again else L.SCOPE_FIRST_MAX_BYTES
    return cand if len(cand.encode("utf-8")) <= cap else reason


def _n_options(q):
    """Option count of one question dict (0 for a question without an option list)."""
    opts = q.get("options") if isinstance(q, dict) else None
    return len(opts) if isinstance(opts, list) else 0


def _hint_features(L, tool_input, cls):
    """Hint terms, the word hint as the feature `tier_hint:<t1|t2>` (R1-rework-14: the hint is a guess, never the event tier) and
    the shape class of `tool_input`."""
    tier, terms = L.tier_hint(tool_input)
    return list(terms) + ["tier_hint:" + tier.lower(), "class:" + cls.lower()]


def _record_tier(L, root, sid, did):
    """R1-rework-14: tier level of the ledger record that `did` names in this session, or None (no id, no row, no tier)."""
    row = L.ledger_row(root, sid, did) if did else None
    tier = ((row or {}).get("decision") or {}).get("tier")
    return tier.get("level") if isinstance(tier, dict) else None


def _allow(context=None):
    out = {"hookEventName": "PreToolUse", "permissionDecision": "allow"}
    if context:
        out["additionalContext"] = context
    return {"hookSpecificOutput": out}


def _headless_context(L, root, sid, payload, ids):
    """additionalContext of an allowed question of a headless run. A credential or secret record: the blocked-line text. Else an
    authorization record: one approval row is written (with the task of the run), then the text tells the agent to carry out the
    action (a claim-gate bypass subject gets the text that names `claim_funnel.py flag`); a row that cannot be written gives the
    skip-and-list-as-blocked text (the action is then not approved). Any other record: the safest-R0 text."""
    uo_kind, uo_ref = L.headless_user_only(root, sid, ids)
    if uo_kind is None:
        did, subject = L.headless_auto_approved(root, sid, ids)
        if did:
            task = L._current_task(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or ".")
            if L.append_headless_record(root, payload, "AUQ", "approval", subject, ref=did, task=task):
                return (L.AUQ_AUTO_APPROVE_FLAG if L.is_bypass_subject(subject) else L.AUQ_AUTO_APPROVE) % did
            uo_kind, uo_ref = "authorization", did
    return L.auq_context("no-answerer", uo_kind, uo_ref)


def _masked_cli(L, payload):
    """the masking command when the latest decide.py / flow_verify.py Bash call of this turn hides its exit code (read from the
    transcript tail named by the payload), else None. Any read failure gives None (fail open)."""
    try:
        path = payload.get("transcript_path")
        if not (isinstance(path, str) and path):
            return None
        entries, _truncated = L.read_tail(path)
        return L.masked_cli_since_user(entries)
    except Exception:
        return None


def _provenance(L, root, sid, ids):
    """the d- id, kind, scout and reviewer agent ids of an allowed question (one line); "" on any failure."""
    try:
        return L.allowed_question_provenance(root, sid, ids)
    except Exception:
        return ""


def _answer_text(value):
    """One answer of the `answers` map: a label, or the labels of a multi-select answer joined by ", "; "" for anything else."""
    if isinstance(value, list):
        return ", ".join(str(x) for x in value if isinstance(x, (str, int, float)))
    return str(value) if isinstance(value, (str, int, float)) else ""


def record_answers(L, root, sid, tool_input, tool_response, headless, subagent, stage):
    """R1-rework-15, PostToolUse(AskUserQuestion): for each question that cites exactly one d- id and has an answer, record the
    answer with the library answer function (one ledger row and one `ledger:user-answer` event per id, `decide.py answer`'s
    code). The answers map is `tool_response.answers` (question text to label, the archived shape), else `tool_input.answers`."""
    resp = tool_response if isinstance(tool_response, dict) else {}
    answers = resp.get("answers") if isinstance(resp.get("answers"), dict) else tool_input.get("answers")
    if not isinstance(answers, dict):
        return
    for q in tool_input.get("questions") or []:
        if not isinstance(q, dict):
            continue
        text = str(q.get("header", "") or "") + " " + str(q.get("question", "") or "")
        ids = list(dict.fromkeys(L.DECISION_ID_RE.findall(text)))
        answer = _answer_text(answers.get(q.get("question"))).strip()
        if len(ids) != 1 or not answer:
            continue
        opts = q.get("options") if isinstance(q.get("options"), list) else []
        labels = [str(o.get("label", "")) for o in opts if isinstance(o, dict)]
        L.record_user_answer(root, sid, ids[0], answer, headless=headless, surface="AUQ", stage=stage, subagent=subagent,
                             labels=labels)


def main():
    started = time.monotonic()
    payload = None
    L = None
    root = sid = None
    ctx = {"headless": False, "subagent": False, "stage": "S1"}

    def event(action, released_by, **kw):
        ev = L.make_event(sid, "AUQ", ctx["stage"], action, released_by, headless=ctx["headless"],
                          subagent=ctx["subagent"], session_ceiling=L.SESSION_CAP,
                          ms=int((time.monotonic() - started) * 1000), **kw)
        L.write_event(root, ev)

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
        L.set_payload(payload)                         # session pointer reads resolve this payload's session
        if payload.get("tool_name") not in (None, "AskUserQuestion"):
            sys.exit(0)
        headless_env = os.environ.get("LAIATH_HEADLESS_GOAL") == "1"
        subagent = "agent_id" in payload
        h = headless_env or subagent                                    # headless-equivalent (design 5)
        ctx.update(headless=headless_env, subagent=subagent, stage="S2" if h else "S1")
        sid = L.effective_session_id(payload)
        root = L.pipeline_root()
        tool_input = payload.get("tool_input")
        if not isinstance(tool_input, dict):
            sys.exit(0)
        qs = tool_input.get("questions")
        if not isinstance(qs, list) or not any(isinstance(q, dict) and q.get("question") for q in qs):
            sys.exit(0)
        cls = L.classify(tool_input)
        lineage = L.lineage_id(tool_input)
        tier, terms = L.tier_hint(tool_input)                          # the deny text of the R8 ladder still names the hint
        n_opts = sum(_n_options(q) for q in qs)
        # a call-level event (bypass, error, R5 release, R8 deny) has no cited record: tier null, the hint is a feature
        common = dict(lineage_id=lineage, tier=None, matched_features=_hint_features(L, tool_input, cls),
                      n_options=min(n_opts, 64), outcome=CLASS_NAMES[cls])
        if payload.get("hook_event_name") == "PostToolUse":
            # R1-rework-15: the question was answered; record each answer to a question that cites an escalation record
            if os.environ.get("OPTION_PIPELINE_BYPASS") != "1" and sid is not None:
                record_answers(L, root, sid, tool_input, payload.get("tool_response"), headless_env, subagent, ctx["stage"])
            sys.exit(0)
        if os.environ.get("OPTION_PIPELINE_BYPASS") == "1":
            if sid:
                event("allow", "bypass", outcome="bypass")
            sys.exit(0)
        if sid is None:
            sys.exit(0)  # R2b: nothing written, no state key exists
        # scope-first gate (design 17): every question needs its own valid escalation record, in every mode
        questions = L.gate_questions(tool_input)
        glin = L.gate_lineage(tool_input)                               # cited ids removed (denied / esc_used keys)
        common["gate_lineage"] = glin or None                           # BD-9: the event names the state key it joins
        actor = "subagent" if (subagent and not headless_env) else "main"
        # headless subagent: its own counters (R1-W11-7); file-name-safe key, never the parent's
        skey = sid
        if headless_env and subagent and L.valid_session_id(sid + "__a-" + str(payload.get("agent_id"))):
            skey = sid + "__a-" + str(payload.get("agent_id"))
        fault_point(NAME + ".state")

        def deny(reason, system):
            try:                                                        # one `hook.deny` telemetry line per printed deny; a failure changes nothing
                import _hook_errors
                _hook_errors.record_deny(NAME, "deny", payload, reason)
            except Exception:
                pass
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                                     "permissionDecisionReason": reason},
                              "systemMessage": system_cap(system)}, ensure_ascii=False))

        masked = _masked_cli(L, payload)
        if masked:                                                      # a masked decide.py / flow_verify.py call is a deny
            event("deny", "none", block_n=1, **dict(common, outcome="scope-deny:masked-exit-code"))
            deny(L.auq_scope_reason("masked-exit-code"), L.auq_scope_system("masked-exit-code"))
            sys.exit(0)

        def with_state(key_sid, work):
            """Run `work(state)` on the state of `key_sid` read under its lock and replace the state when `work` says so
            (`work` returns (value, write)). Every decision of the call is taken from a state read under the lock and
            recorded under the same lock (round 1 row R1-op1-7); returns `work`'s value."""
            fault_point(NAME + ".lock")
            with L.locked(root, key_sid, on_break=lambda age: event("allow", "error", outcome="error:lock-broken")):
                state, st = L.read_state(root, key_sid)
                if st == "invalid":
                    event("allow", "error", outcome="error:state-invalid")
                    record_hook_error(NAME, ValueError("state file invalid, not overwritten"), payload, "note")
                    sys.exit(0)
                value, write = work(state)
                if write:
                    L.write_state(root, key_sid, state)                     # durable before anything is printed
                return value

        qdicts = [q for q in qs if isinstance(q, dict)]                 # the questions `gate_questions` checks, in its order

        def question_events(action, outcome_of, **kw):
            """R1-rework-13: one event per question of the call, keyed by that question's own d- id, with its option count, hint
            and shape class; R1-rework-14: its tier is the tier of the ledger record it cites (null when it cites none)."""
            for i, q in enumerate(qdicts):
                did = gate["ids"][i] if i < len(gate["ids"]) else None
                qcls = L._question_class(q)
                event(action, "none", key=did, **dict(common, tier=_record_tier(L, root, sid, did),
                                                     matched_features=_hint_features(L, {"questions": [q]}, qcls),
                                                     n_options=min(_n_options(q), 64), outcome=outcome_of(i, qcls)), **kw)

        record_id = None
        if headless_env:                                                # record read only for the `lr-` lineage fallback and the allow-event key; R5 release was removed
            record_id = L.find_lineage_record(root, lineage, sid, tool_input=tool_input) if (lineage or tool_input) else None
        own_key = skey != sid                                           # headless subagent: the ladder counts under its own key

        def headless_ladder(state, g):
            """Headless, out of scope: always deny (R8; R5 pipeline-record release removed in P7b, `auq_decide` ignores
            its `record_ok` argument, kept for its signature: tests and selfcheck mutants call it); no cap release. Notes the deny and decides on `state`; returns (auq_decide result, session blocks)."""
            nonlocal lineage
            if record_id and not lineage:
                lineage = "lr-" + L._hex16(record_id)               # FC4: `lr-` is the record-id lineage fallback (not an R5 release), never the `ld-` of a real decision lineage
                common["lineage_id"] = lineage
            L.note_question(state, g, glin, questions)
            r = L.auq_decide(state, lineage, cls, True, record_id is not None)
            return r, state["session"]["blocks"]

        def gate_work(state):
            """The scope-first gate on the locked state of `sid`, and its record: a pass (C5) and an interactive main deny
            are noted, a headless deny runs the ladder when it counts under `sid` itself."""
            g = L.question_gate(questions, root, sid, state, actor, "auq")
            out = {"gate": g, "prior": None, "n": 1, "res": None, "blocks": 0}
            if g["result"] != "deny":
                if g["result"] == "return" or not (subagent and not headless_env):
                    L.note_question(state, g, glin, questions)          # C5: the id now belongs to this lineage
                    return out, True
                return out, False
            if not headless_env:
                if subagent:                                            # interactive subagent: no parent counters
                    return out, False
                out["prior"] = list((state.get("denied") or {}).get(glin or "", []) or []) or None
                out["n"] = L.note_question(state, g, glin, questions)
                return out, True
            if own_key:
                return out, False                                       # the ladder runs under the lock of its own key
            out["res"], out["blocks"] = headless_ladder(state, g)
            return out, True

        try:
            got = with_state(sid, gate_work)
            gate, prior, n, res, session_blocks = got["gate"], got["prior"], got["n"], got["res"], got["blocks"]
            if gate["result"] == "allow":
                question_events("allow", lambda i, c: "scope-allow:" + CLASS_NAMES[c], escalated_to_user=True)
                if headless_env:
                    print(json.dumps(_allow(_headless_context(L, root, sid, payload, gate["ids"])), ensure_ascii=False))
                else:                                                   # the allowed question says which record and agents back it
                    prov = _provenance(L, root, sid, gate["ids"])
                    if prov:
                        print(json.dumps(_allow(prov), ensure_ascii=False))
                sys.exit(0)
            if not headless_env:
                # a question that passed inside a denied call takes the call's first reason: it was denied because of it
                question_events("deny", lambda i, c: "scope-deny:" + (gate["per_question"][i] or gate["why"]), block_n=max(1, n))
                deny(_annotate_multi_question(L, L.auq_scope_reason(gate["why"], prior), gate, questions, prior),
                     L.auq_scope_system(gate["why"]))
                sys.exit(0)
            if own_key:
                res, session_blocks = with_state(skey, lambda st: (headless_ladder(st, gate), True))
        except L.LockError:
            event("allow", "error", outcome="lock-failed")
            sys.exit(0)
        if res["action"] == "deny":
            event("deny", "none", block_n=res["block_n"], **dict(common, outcome="scope-deny:" + gate["why"]))
            reason = L.auq_reason(lineage, tier, terms, res["block_n"], session_blocks, consent=(cls == "C"),
                                  subagent=subagent)
            if gate["why"] not in ("out-of-scope", "recommended"):
                reason = _annotate_multi_question(L, L.auq_scope_reason(gate["why"]), gate, questions) + "\n" + reason
            deny(reason, L.AUQ_SYSTEM_DENY)
        else:
            event("allow", "pipeline", key=record_id, **common)
        sys.exit(0)
    except SystemExit:
        raise
    except Exception as e:
        try:
            if L is not None and root and sid:
                event("allow", "error", outcome="error:" + type(e).__name__[:40])
        except Exception:
            pass
        hook_error(NAME, e, payload, "open")


if __name__ == "__main__":
    main()
