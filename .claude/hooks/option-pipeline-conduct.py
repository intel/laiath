#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Option pipeline conduct hook (design: docs/harness/option-pipeline-v2.md section 2, 10.3).

Injects the code of conduct as `hookSpecificOutput.additionalContext` on
  SessionStart  (sources startup, resume, fork, clear, compact; registered with that matcher) and
  SubagentStart (all agent types).
The text is the FULL conduct text when the environment is headless (LAIATH_HEADLESS_GOAL == "1"; nobody can answer, a
subagent included). In an interactive session a SessionStart gets the SHORT text and a SubagentStart gets the
SUBAGENT text: both keep the narrowed ask-user relay (a subagent returns `ask-user <d-id>: <question>` only for a question of
the four kinds or a section 4 condition that carries its escalation d- id, and its parent asks the human with that id;
any other question is decided and recorded, never relayed; AskUserQuestion is refused in a subagent), the subagent text still requires the
alternatives, tier and revisit trigger of every choice it makes itself (round 3, R3-A2-4 and R3-A4-1: the full text told
interactive subagents never to leave a choice for user confirmation, which suppressed the relay). After the text come the `session_id: <id>` line and a bounded lessons block
(the last 10 ledger decisions that carry a lesson plus up to 10 open revisit triggers, newest first, 3000 characters,
each entry cut at 200) read from `.laiath/.option-pipeline/ledger.jsonl`.

The `scope` agent gets the SCOPE text (`subagent_scope`) instead, in an interactive and a headless run (R1-rework-20): its
decisions live in scope.json `decision_log` (scope.md step 7) and are not recorded with decide.py.

The texts live next to the library in `_option_pipeline_conduct.json` (`full`, `short`, `subagent_interactive` and
`subagent_scope`, each a list of lines). A
missing or corrupt text file is a visible hook error and nothing is injected. An unreadable ledger is a visible hook
error and the conduct text is injected without lessons. The hook writes one event per injection (surface = the hook event,
SessionStart or SubagentStart, R1-rework-19; stage S4, outcome
`conduct-injected:v<N>`, key `<hook event>[:<source>][:<agent id>]`, lineage_id and tier null; OPT-G29) and no state. A
SubagentStart of an agent id that was started before (Claude Code fires it again on every resume of a background agent; BD-8) is
logged as `conduct-reinjected:v<N>`, so one agent id counts as one injection. Such a resume gets one line,
`conduct-version: v<N> (unchanged; the text is earlier in your context)`, plus the lessons and open triggers whose decision id the
agent transcript does not hold yet (R1-rework-19); it gets the whole text again when the transcript holds a compaction boundary
after the last whole text, or when the version it holds is not the current one. The launcher bypass
env and the library kill switch inject nothing. Every failure path exits 0.

Hook input (stdin JSON): {"hook_event_name": "SessionStart"|"SubagentStart", "session_id", optional "source",
  optional "agent_id", "agent_type"}
Hook output (stdout JSON): {"hookSpecificOutput": {"hookEventName": "...", "additionalContext": "<text>"}}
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_hook_error
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR option-pipeline-conduct helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "option-pipeline-conduct"
TEXTS_FILE = "_option_pipeline_conduct.json"
LESSONS_MAX = 3000
CONDUCT_MAX_CHARS = 8500
ENTRY_MAX = 200
LESSON_N = 10
TRIGGER_N = 10
LEDGER_TAIL_BYTES = 524288
TRANSCRIPT_HEAD_BYTES = 1048576
TRANSCRIPT_TAIL_BYTES = 16777216                 # R1-rework-19: the compaction boundary is searched in the newest 16 MiB too
EVENTS = ("SessionStart", "SubagentStart")
SURFACES = ("Stop",) + EVENTS                    # R1-rework-19: conduct rows written before the fix carry surface Stop
SCOPE_AGENT = "scope"                            # R1-rework-20: the agent type that gets the `subagent_scope` text
TEXT_KEYS = ("full", "short", "subagent_interactive", "subagent_scope")
RESUME_LINE = "conduct-version: v%d (unchanged; the text is earlier in your context)"
# a whole text ends its version line with the session_id line; the resume line goes on with " (unchanged"
VERSION_RE = re.compile(rb"conduct-version: v(\d+)(?! \(unchanged)")
ANY_VERSION_RE = re.compile(rb"conduct-version: v(\d+)")
COMPACT_RE = re.compile(rb'"subtype"\s*:\s*"compact_boundary"')


def all_texts():
    """{key: text} of the conduct texts TEXT_KEYS, the `{subagent_decision_recording}` placeholder filled; raises on a missing or
    malformed file."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), TEXTS_FILE)
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    out = {}
    rule = d["subagent_decision_recording"]          # BD-6: the one owner of who records a subagent's decisions
    if not (isinstance(rule, str) and rule):
        raise ValueError("conduct key 'subagent_decision_recording' is not a non-empty string")
    for key in TEXT_KEYS:
        lines = d[key]
        if not (isinstance(lines, list) and lines and all(isinstance(x, str) for x in lines)):
            raise ValueError("conduct text %r is not a non-empty list of lines" % key)
        out[key] = "\n".join(lines + d["harness_rules"]).replace("{subagent_decision_recording}", rule)   # every text carries the hook-rule lines
    return out


def load_texts():
    """(full, short, subagent_interactive) conduct texts; raises on a missing or malformed file."""
    t = all_texts()
    return t["full"], t["short"], t["subagent_interactive"]


def load_version():
    """The conduct text version (integer `conduct_version` of the texts file); raises on a missing or invalid one."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), TEXTS_FILE)
    with open(path, encoding="utf-8") as fh:
        n = json.load(fh)["conduct_version"]
    if not (isinstance(n, int) and not isinstance(n, bool) and n >= 1):
        raise ValueError("conduct_version %r is not a positive integer" % (n,))
    return n


def read_ledger(path):
    """Decisions of the ledger tail, deduplicated by (session_id, id) keeping the last line, oldest first.
    A missing file is empty; any other read failure raises OSError."""
    try:
        with open(path, "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            cut = size > LEDGER_TAIL_BYTES
            if cut:
                fh.seek(size - LEDGER_TAIL_BYTES)
            raw = fh.read()
    except FileNotFoundError:
        return []
    lines = raw.decode("utf-8", errors="replace").split("\n")
    if cut:
        lines = lines[1:]                                               # drop the partial first line
    order, last, gone = [], {}, {}
    for ln in lines:
        try:
            row = json.loads(ln)
        except ValueError:
            continue
        d = row.get("decision") if isinstance(row, dict) else None
        if not (isinstance(d, dict) and isinstance(d.get("id"), str)):
            continue
        key = (str(row.get("session_id")), d["id"])
        if key in last:
            order.remove(key)
        order.append(key)
        last[key] = d
        for o in row.get("supersedes") or ():                       # K32: a later row replaced these ids
            if isinstance(o, str) and o != d["id"]:
                gone.setdefault((key[0], o), d["id"])
    out = []
    for k in order:
        d = last[k]
        sb = d.get("superseded_by")
        # K39 (A08): the same rule as the library's effective_ledger: a row is replaced only by a successor that stands
        stands = isinstance(sb, str) and sb != k[1] and (k[0], sb) in last and (k[0], sb) not in gone
        if stands:
            pass
        elif k in gone:
            d = dict(d, superseded_by=gone[k])                      # open trigger no longer listed, lesson kept
        elif sb:
            d = dict(d, superseded_by=None)                         # successor never recorded: the trigger stays open
        out.append(d)
    return out


def _cut(text):
    text = " ".join(str(text).split())
    return text if len(text) <= ENTRY_MAX else text[:ENTRY_MAX - 3] + "..."


def lessons_block(decisions, known=None):
    """The bounded lessons block, or "" when there is nothing to show. `known` (bytes, the agent transcript of a resume): a decision
    whose id it holds is already in the agent's context and is left out (R1-rework-19)."""
    if known is not None:
        decisions = [d for d in decisions if d["id"].encode("utf-8") not in known]
    lessons = [d for d in decisions if isinstance(d.get("lesson"), str) and d["lesson"].strip()][-LESSON_N:][::-1]
    triggers = [d for d in decisions if isinstance(d.get("revisit_trigger"), str) and d["revisit_trigger"].strip()
                and not isinstance(d.get("resolved_by"), str)      # R1-r6-2: a string `resolved_by` (the user answered) closes the trigger, the audit's rule
                and not d.get("superseded_by")][-TRIGGER_N:][::-1]
    if not lessons and not triggers:
        return ""
    out = []
    if lessons:                                   # no header without an entry (K31)
        out.append("LESSONS from earlier decisions (ledger, newest first):")
    for d in lessons:
        out.append("- " + _cut("%s: %s" % (d["id"], d["lesson"])))
    if triggers:
        out.append("Open revisit triggers:")
        for d in triggers:
            out.append("- " + _cut("%s: %s" % (d["id"], d["revisit_trigger"])))
    text = "\n".join(out)
    return text if len(text) <= LESSONS_MAX else text[:LESSONS_MAX - 3] + "..."


def _read_transcript(tp):
    """Bytes of the agent transcript: the first TRANSCRIPT_HEAD_BYTES plus the newest TRANSCRIPT_TAIL_BYTES; None when unreadable."""
    try:
        if not (isinstance(tp, str) and tp):
            return None
        with open(tp, "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            raw = fh.read(TRANSCRIPT_HEAD_BYTES)
            if size > TRANSCRIPT_HEAD_BYTES:
                fh.seek(max(TRANSCRIPT_HEAD_BYTES, size - TRANSCRIPT_TAIL_BYTES))
                raw += fh.read()
        return raw
    except Exception:
        return None


def _key_matches(row_key, key, aid=None):
    rk = str(row_key or "")
    if rk == key[:64]:
        return True
    if isinstance(aid, str) and aid and rk.endswith(":" + aid):
        return True
    return False


def prior_injection(L, payload, key, aid=None, tpath=None):
    """What the subagent already holds: {"seen": started before, "version": the conduct version of
    the last whole text it holds (None: unknown), "compacted": a compaction boundary follows that text, "known": the transcript
    bytes or None}. The agent's own transcript decides when it holds a conduct-version line; else the event store (a conduct row
    with the same key or trailing ':<aid>') decides. Any read failure counts as not seen (a first start)."""
    out = {"seen": False, "version": None, "compacted": False, "known": None}
    raw = _read_transcript(payload.get("agent_transcript_path") or tpath)
    if raw is not None:
        out["known"] = raw
        whole = list(VERSION_RE.finditer(raw))
        if whole or ANY_VERSION_RE.search(raw):
            out["seen"] = True
            if whole:
                out["version"] = int(whole[-1].group(1))
                out["compacted"] = COMPACT_RE.search(raw, whole[-1].end()) is not None
            return out
    if already_injected(L, payload, key, aid=aid, tpath=tpath):
        out["seen"] = True
        out["version"] = _store_version(L, key, aid=aid)
    return out


def _store_version(L, key, aid=None):
    """Version of the newest conduct row with this key (or trailing ':<aid>') in the event store, None when unknown."""
    found = None
    needle = (":" + aid) if (isinstance(aid, str) and aid) else key
    try:
        with open(L.events_path(L.pipeline_root()), "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            if size > LEDGER_TAIL_BYTES:
                fh.seek(size - LEDGER_TAIL_BYTES)
            raw = fh.read().decode("utf-8", errors="replace")
        for ln in raw.split("\n"):
            if needle in ln and "conduct-" in ln:
                try:
                    row = json.loads(ln)
                except ValueError:
                    continue
                m = re.match(r"^conduct-(?:re)?injected:v(\d+)$", str(row.get("outcome") or "")) if isinstance(row, dict) else None
                if m and _key_matches(row.get("key"), key, aid=aid):
                    found = int(m.group(1))
    except Exception:
        return None
    return found


def already_injected(L, payload, key, aid=None, tpath=None):
    """BD-8: Claude Code fires SubagentStart on resume and SessionStart:compact on subagent compaction. True when this agent
    id was started before: the agent's own transcript already holds `conduct-version: v<N>`, or the event store holds a conduct
    row with the same key or trailing ':<aid>'. Any read failure is False (a first start)."""
    raw = _read_transcript(payload.get("agent_transcript_path") or tpath)
    if raw is not None and b"conduct-version: v" in raw:
        return True
    needle = (":" + aid) if (isinstance(aid, str) and aid) else key
    try:
        with open(L.events_path(L.pipeline_root()), "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            if size > LEDGER_TAIL_BYTES:
                fh.seek(size - LEDGER_TAIL_BYTES)
            raw = fh.read().decode("utf-8", errors="replace")
        for ln in raw.split("\n"):
            if needle in ln and "conduct-" in ln:                          # cheap filter before the parse
                try:
                    row = json.loads(ln)
                except ValueError:
                    continue
                if (isinstance(row, dict) and _key_matches(row.get("key"), key, aid=aid) and row.get("surface") in SURFACES
                        and str(row.get("outcome") or "").startswith(("conduct-injected:", "conduct-reinjected:"))):
                    return True
    except Exception:
        pass
    return False


def main():
    started = time.monotonic()                                       # the event's `ms`: this start to the event write
    payload = None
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
        event = payload.get("hook_event_name")
        if event not in EVENTS:
            sys.exit(0)
        if os.environ.get("OPTION_PIPELINE_BYPASS") == "1":
            sys.exit(0)
        fault_point(NAME + ".text")
        texts = all_texts()
        full, short, sub = texts["full"], texts["short"], texts["subagent_interactive"]
        headless = os.environ.get("LAIATH_HEADLESS_GOAL") == "1"
        from _sidechain import resolve_sidechain
        sub_sidechain, derived_aid, derived_atype, derived_tp = resolve_sidechain(payload)
        is_subagent = (event == "SubagentStart") or sub_sidechain
        eff_atype = payload.get("agent_type") if "agent_type" in payload else derived_atype
        text = full if headless else (sub if is_subagent else short)
        if is_subagent and eff_atype == SCOPE_AGENT:                        # scope decisions live in scope.json
            text = texts["subagent_scope"]
        sid = L.effective_session_id(payload) if L.valid_session_id(payload.get("session_id")) else None
        version = load_version()
        src = payload.get("source")
        raw_aid = payload.get("agent_id")
        aid = raw_aid if isinstance(raw_aid, str) and raw_aid else derived_aid   # FC5 + S1 sidechain compact aid
        key = (event + (":" + src if isinstance(src, str) and src else "")
               + (":" + aid if isinstance(aid, str) and aid else ""))
        # BD-8: a SubagentStart resume or sidechain SessionStart:compact of an already-started agent_id is logged as conduct-reinjected
        prior = prior_injection(L, payload, key, aid=aid, tpath=derived_tp) if is_subagent and isinstance(aid, str) and aid else None
        again = bool(prior and prior["seen"])
        # A SubagentStart resume whose context still holds this version gets one line; SessionStart:compact always re-injects full text
        resume = (event == "SubagentStart") and again and prior["version"] == version and not prior["compacted"]
        if resume:
            text = RESUME_LINE % version
        else:
            text += "\nconduct-version: v%d" % version
            text += "\nsession_id: " + (sid or "unavailable")
        warn = None
        try:
            fault_point(NAME + ".ledger")
            block = lessons_block(read_ledger(L.ledger_path(L.pipeline_root())), prior["known"] if resume else None)
            if block:
                text += "\n" + block
        except Exception as e:
            rec = record_hook_error(NAME, e, payload, "open")
            warn = ("HOOK-ERROR %s %s: %s; conduct text injected without lessons [key=%s]"
                    % (NAME, rec.get("exc_type"), str(rec.get("msg"))[:200], rec.get("key")))
        if len(text) > CONDUCT_MAX_CHARS:
            text = text[:CONDUCT_MAX_CHARS - 3] + "..."
        if sid:
            L.write_event(L.pipeline_root(), L.make_event(
                sid, event, "S4", "allow", "none", headless=headless, subagent=is_subagent, session_ceiling=L.STOP_SESSION_CAP,
                outcome=("conduct-reinjected:v%d" if again else "conduct-injected:v%d") % version,
                ms=int((time.monotonic() - started) * 1000), key=key))
        out = {"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}
        if warn:
            out["systemMessage"] = warn
        print(json.dumps(out, ensure_ascii=False))
        sys.exit(0)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload, "open")


if __name__ == "__main__":
    main()
