#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline audit of the option pipeline v2 (plan task T13; design docs/harness/option-pipeline-v2.md sections 6, 7, 9, 10.1).

Reads, never writes (except the optional --json/--md outputs): the pipeline state of a project
(`<project>/.laiath/.option-pipeline/`: `events.jsonl`, `ledger.jsonl`, `gate/*.json|*.lock`, `records/*.json`) and the
Claude Code transcripts of the same sessions (main `<sid>.jsonl` plus subagent `agent-*.jsonl`), and computes per session:

  decisions      decision-like turns (main text, subagent text, subagent handbacks, Agent tool results) versus the
                 effective ledger; M1 per turn and per decision (several tier bases)
  tiers          tier recomputed from ALL files touched by the main agent and by subagents, including Bash writes
                 (heredoc `cat > f`, `tee`, `sed -i`, `>`/`>>`, `cp`, `mv`, `git mv`; flagged "bash-inferred"), compared
                 with the declared tier (under/over-tiering), in session scope and in per-decision-block scope (the hook's V4 scope)
  telemetry      release causes (cap / chain / error / pipeline ...), S6 deduplicated to the last per session, headless
                 sessions with no S6, caps invariants, S4/S5 dedup
  hygiene        lock files older than one hour, revisit triggers overdue, pipeline-record resolution, open checks
  metrics        M1 to M7 as far as events and transcripts allow (the rest is listed as not computable)

Usage (stdlib only; run with the repository venv):
    .venv/bin/python .laiath/scripts/option_pipeline_audit.py --project DIR [--transcripts DIR] [--json OUT.json] [--md OUT.md]
    .venv/bin/python .laiath/scripts/option_pipeline_audit.py --run RUN_DIR_OR_RUNS_DIR ...   # a scratch run (post-_laiath/ + transcripts/)

`--project` defaults the transcripts to nothing: pass the directory that holds `<sid>.jsonl` (and `<sid>/subagents/`).
`--run` accepts a directory that has `post-_laiath/.option-pipeline` (or `.laiath/.option-pipeline`) and `transcripts/`,
or a parent of such directories (e.g. `phase3/runs2`). Fail soft: unreadable files are listed under `problems`, never raised.
Exit code 0 on a completed audit (findings are data, not failures), 2 on a usage error.

The library `.claude/hooks/_option_pipeline.py` is imported (prose and choice detection, schema checks, `effective_ledger`,
`hook_owned`, `s5_match`), not copied; `--hooks-dir` overrides its location.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import posixpath
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

OVERDUE_DAYS_DEFAULT = 14
LOCK_AGE_S = 3600
M1_FORMULA = ("M1 = decisions above the audit floor (declared tier, or the tier recomputed from the files touched, with Bash writes) that carry "
              ">= 2 alternatives and a resolving pipeline_ref, over decisions above that floor")
RANK = {"T0": 0, "T1": 1, "T2": 2}
TIERS = ("T0", "T1", "T2")

LIB = None


def load_lib(hooks_dir=None):
    """Import `_option_pipeline.py` from `hooks_dir` (default: `.claude/hooks` of the repository holding this script)."""
    global LIB
    if hooks_dir is None:
        hooks_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".claude", "hooks")
    path = os.path.join(os.path.normpath(hooks_dir), "_option_pipeline.py")
    spec = importlib.util.spec_from_file_location("_option_pipeline_for_audit", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    LIB = mod
    return mod


# ------------------------------------------------------------------ small io helpers (fail soft)
class Problems(list):
    def add(self, where, what):
        self.append({"where": str(where), "problem": str(what)[:300]})


def read_jsonl(path, problems):
    """Parsed dict lines; unparsable lines are skipped and counted, an unreadable file is recorded."""
    out, bad = [], 0
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                try:
                    o = json.loads(ln)
                except ValueError:
                    bad += 1
                    continue
                if isinstance(o, dict):
                    out.append(o)
    except OSError as e:
        problems.add(path, "unreadable: %s" % e)
    if bad:
        problems.add(path, "%d unparsable line(s) skipped" % bad)
    return out


def parse_ts(s):
    if not isinstance(s, str):
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _norm_text(t):
    return re.sub(r"\s+", " ", t or "").strip()


def _thash(t):
    return hashlib.sha256(_norm_text(t).encode("utf-8", "replace")).hexdigest()[:16]


# ------------------------------------------------------------------ Bash write inference
# The parser lives in the hook library (`_option_pipeline.bash_writes`, design 7.5 and K34) so the Stop hook and this audit
# read the same forms; this wrapper keeps the audit's own name.
def bash_writes(cmd, cwd):
    """`(paths, dynamic, hints, r2)` of a Bash command line; see `_option_pipeline.bash_writes`. Never raises."""
    return LIB.bash_writes(cmd, cwd)


# ------------------------------------------------------------------ transcript model
def _content(e):
    msg = e.get("message")
    c = msg.get("content") if isinstance(msg, dict) else None
    return c if isinstance(c, list) else []


def rel_to_base(path, base):
    """(relative path, inside) : paths under `base` become relative; other absolute paths are outside; relative stay."""
    p = str(path).replace("\\", "/")
    b = (base or "").replace("\\", "/").rstrip("/")
    if b and p.startswith(b + "/"):
        return p[len(b) + 1:], True
    if p.startswith("/"):
        return p, False
    return posixpath.normpath(p).lstrip("./") if p not in (".", "") else p, True


class Touch:
    """Files and R2 commands seen in one scope: structured (Edit/Write...) and bash-inferred."""

    def __init__(self):
        self.structured, self.bash, self.outside, self.dynamic, self.r2, self.hints, self.forms = set(), set(), set(), 0, False, [], {}

    def add_structured(self, rel):
        self.structured.add(rel)

    def merge(self, o):
        self.structured |= o.structured
        self.bash |= o.bash
        self.outside |= o.outside
        self.dynamic += o.dynamic
        self.r2 = self.r2 or o.r2
        self.hints += o.hints
        for k, v in o.forms.items():
            self.forms.setdefault(k, v)
        return self


def _count_ok(rel):
    return not (LIB.hook_owned(rel) or rel in ("", "."))


def floor_tier(files, r2=False):
    """Lower-bound tier from observable facts only: T2 when an R2 command or a settings file shows; T1 when more than one
    top-level directory or more than five files (the hook's V4 rule); else T0. R/B2/B3 semantics beyond that are not
    derivable offline, so this is a floor."""
    files = {f for f in files if _count_ok(f)}
    dirs = LIB._top_dirs(files)
    why = []
    if r2:
        why.append("r2-command")
    if any(re.search(r"(^|/)\.claude/settings[^/]*\.json$", f) for f in files):
        why.append("settings-file")
    if why:
        return "T2", why, len(files), len(dirs)
    if len(dirs) > 1 or len(files) > 5:
        return "T1", ["%d files in %d top-level dirs" % (len(files), len(dirs))], len(files), len(dirs)
    return "T0", [], len(files), len(dirs)


class Session:
    def __init__(self, sid):
        self.sid = sid
        self.main_path = None
        self.main = []                 # main entries
        self.subs = {}                 # agent file name -> entries
        self.base = None
        self.entries_seen = 0


def discover_transcripts(tdir, problems):
    """{sid: Session} from a directory with `<sid>.jsonl` and `<sid>/subagents/agent-*.jsonl` and/or flat `agent-*.jsonl`."""
    sessions, agent_files = {}, []
    if not tdir or not os.path.isdir(tdir):
        if tdir:
            problems.add(tdir, "transcripts directory not found")
        return sessions
    for root, _dirs, files in os.walk(tdir):
        for f in sorted(files):
            if not f.endswith(".jsonl"):
                continue
            p = os.path.join(root, f)
            if f.startswith("agent-"):
                agent_files.append(p)
            elif os.path.normpath(root) == os.path.normpath(tdir):
                sid = f[:-len(".jsonl")]
                s = sessions.setdefault(sid, Session(sid))
                s.main_path = p
                s.main = read_jsonl(p, problems)
                for e in s.main:
                    if isinstance(e.get("sessionId"), str) and e["sessionId"] != sid:
                        break
    for p in agent_files:
        ents = read_jsonl(p, problems)
        sid = None
        parent = os.path.basename(os.path.dirname(os.path.dirname(p))) if os.path.basename(os.path.dirname(p)) == "subagents" else None
        if parent in sessions:
            sid = parent
        else:
            for e in ents:
                if isinstance(e.get("sessionId"), str) and e["sessionId"] in sessions:
                    sid = e["sessionId"]
                    break
        if sid is None and len(sessions) == 1:
            sid = next(iter(sessions))
        if sid is None:
            problems.add(p, "subagent transcript not attached to any session")
            continue
        sessions[sid].subs[os.path.basename(p)] = ents
    for s in sessions.values():
        for e in s.main:
            if isinstance(e.get("cwd"), str) and e["cwd"]:
                s.base = e["cwd"].rstrip("/")
                break
    return sessions


def _text_of(e):
    return LIB._assistant_text(e)


def scan_entries(entries, base, state):
    """Walk entries in order: collect tool_use ids (deduplicated), structured and Bash writes, texts. `state` is a dict
    shared across calls: seen tool ids and seen text hashes. Returns a list of `(index, entry, touch)`."""
    out = []
    for i, e in enumerate(entries):
        t = Touch()
        if e.get("type") == "assistant":
            cwd = e.get("cwd") or base or ""
            for b in _content(e):
                if not (isinstance(b, dict) and b.get("type") == "tool_use"):
                    continue
                tid = b.get("id")
                if tid in state["tool_ids"]:
                    continue
                state["tool_ids"].add(tid)
                name, inp = b.get("name"), b.get("input") if isinstance(b.get("input"), dict) else {}
                if name in LIB.MUT_TOOLS:
                    p = LIB._mutation_path(b)
                    if p:
                        rel, inside = rel_to_base(p, base)
                        (t.structured if inside else t.outside).add(rel)
                elif name == "Bash" and isinstance(inp.get("command"), str):
                    paths, dyn, hints, r2 = bash_writes(inp["command"], cwd)
                    t.dynamic += dyn
                    t.hints += hints
                    t.r2 = t.r2 or r2
                    for p, form in paths:
                        rel, inside = rel_to_base(p, base)
                        if inside:
                            t.bash.add(rel)
                            t.forms.setdefault(rel, form)
                        else:
                            t.outside.add(rel)
                    state["bash_cmds"] += 1
        out.append((i, e, t))
    return out


# ------------------------------------------------------------------ decision-like units
def analyse_text(text):
    """prose hits and numbered choices outside fences; valid decision-json blocks with their check results."""
    plain = LIB.FENCE_RE.sub("", text or "")
    prose = len(LIB.PROSE_RE.findall(plain))
    choices = count_choices_liberal(text or "")
    blocks = []
    for raw in LIB.extract_blocks(text):
        try:
            obj = json.loads(raw)
        except ValueError:
            blocks.append({"valid": False, "errors": ["not JSON"], "obj": None})
            continue
        try:
            v3, v4 = LIB.check_decision(obj) if isinstance(obj, dict) else (["not an object"], [])
        except Exception as ex:           # validator fault: record, never raise
            v3, v4 = ["validator error: %s" % ex], []
        blocks.append({"valid": not v3, "v4": v4, "errors": v3[:3], "obj": obj if isinstance(obj, dict) else None})
    return prose, choices, blocks


def collect_units(sess, problems):
    """Decision-like text units of a session, deduplicated by text hash: main assistant text, subagent assistant text,
    SubagentHandback messages, Agent/Task tool results (not the async-launch notice)."""
    units, seen = [], {}

    def add(src, text, idx=None):
        if not isinstance(text, str) or len(text.strip()) < 20:
            return
        h = _thash(text)
        if h in seen:
            seen[h]["src"].add(src)
            return
        prose, choices, blocks = analyse_text(text)
        u = {"src": {src}, "hash": h, "idx": idx, "prose": prose, "choices": choices, "blocks": blocks, "text": text}
        seen[h] = u
        units.append(u)

    for i, e in enumerate(sess.main):
        if e.get("type") == "assistant":
            add("main", _text_of(e), i)
    try:
        for t in LIB.returned_texts(sess.main, sess.main):
            if not t.startswith("Async agent launched"):
                add("agent-result", t)
    except Exception as ex:
        problems.add(sess.sid, "returned_texts failed: %s" % ex)
    handbacks = []
    for name, ents in sorted(sess.subs.items()):
        for e in ents:
            if e.get("type") != "assistant":
                continue
            tx = _text_of(e)
            if tx:
                add("sub", tx)
            for b in _content(e):
                if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "SubagentHandback":
                    m = (b.get("input") or {}).get("message") if isinstance(b.get("input"), dict) else None
                    if isinstance(m, str):
                        handbacks.append(m)
                        add("handback", m)
    return units, handbacks


LIBERAL_HEAD_RE = re.compile(r"decision|trade-?off|choice|alternative", re.I)


def count_choices_liberal(text):
    """Audit-side wider count than the hook's `count_choices`: numbered items under any heading (markdown or a bold line)
    that names decisions, trade-offs, choices or alternatives (the hook needs the heading to START with those words)."""
    n, active = 0, False
    for ln in LIB.FENCE_RE.sub("", text or "").split("\n"):
        if LIB.HEADING_RE.match(ln):
            active = bool(LIBERAL_HEAD_RE.search(ln))
        elif active and LIB.CHOICE_ITEM_RE.match(ln):
            n += 1
    return max(n, LIB.count_choices(text or ""))


def returned_choice_items(sess, handbacks):
    """Numbered choice items returned to the main agent: the larger of the main-side tool results and the handbacks
    (a background agent's text reaches the main thread twice; the hook takes the larger side)."""
    try:
        rm = [t for t in LIB.returned_texts(sess.main, sess.main) if not t.startswith("Async agent launched")]
    except Exception:
        rm = []
    return max(sum(count_choices_liberal(t) for t in rm), sum(count_choices_liberal(t) for t in handbacks))


def ref_status(root, ref, sid):
    """`ok` (the library resolves it: valid record, same session), else why not: `missing`, `session-mismatch`,
    `schema-invalid: <first error>` (typically a record written under an older schema), `unreadable`."""
    if not (root and isinstance(ref, str)):
        return "missing"
    try:
        if LIB.resolve_pipeline_ref(root, ref, sid):
            return "ok"
    except Exception:
        pass
    rd = os.path.join(root, "records")
    try:
        names = [n for n in sorted(os.listdir(rd)) if n.endswith("__" + ref + ".json")]
    except OSError:
        return "missing"
    if not names:
        return "missing"
    try:
        with open(os.path.join(rd, names[0]), encoding="utf-8") as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return "unreadable"
    if not isinstance(rec, dict) or rec.get("session_id") != sid:
        return "session-mismatch"
    try:
        errs = LIB.check_record(rec)
    except Exception as ex:
        errs = [str(ex)]
    return "schema-invalid: %s" % (errs[0] if errs else "unknown")


# ------------------------------------------------------------------ transcript joins (OPT-G32, G35)
D_ID_RE = re.compile(r"\bd-[a-z0-9][a-z0-9-]{2,63}\b")
LEDGER_WITNESS = "ledger:"
CONDUCT_OUTCOME = "conduct-injected:"


def dispatch_timings(sess):
    """`[{id, type, s}]`: seconds from each Agent/Task tool_use of the main transcript to its tool_result (OPT-G32). A background
    dispatch returns at once, so its figure is the launch time, not the run time."""
    out, start = [], {}
    for e in (sess.main if sess else []):
        t = parse_ts(e.get("timestamp"))
        for b in _content(e):
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use" and b.get("name") in LIB.SUBAGENT_TOOLS and isinstance(b.get("id"), str):
                inp = b.get("input") if isinstance(b.get("input"), dict) else {}
                start[b["id"]] = (t, str(inp.get("subagent_type") or "unknown"))
            elif b.get("type") == "tool_result" and b.get("tool_use_id") in start:
                t0, typ = start.pop(b["tool_use_id"])
                if t is not None and t0 is not None and t >= t0:
                    out.append({"id": b["tool_use_id"], "type": typ, "s": round(t - t0, 1)})
    return out


def auq_inputs(entries):
    """The input object of each AskUserQuestion tool_use of `entries`."""
    return [b.get("input") for e in entries for b in _content(e)
            if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "AskUserQuestion"]


def auq_texts(entries):
    """The input of each AskUserQuestion tool_use of `entries`, as one JSON text each."""
    return [json.dumps(i, ensure_ascii=False) for i in auq_inputs(entries)]


def auq_join_rows(inputs, escalate_rows):
    """One row per escalate decision id cited in a question: the id, the ledger lineage (`ld-`, from the subject) and the AUQ lineages
    (`lq-`, from the question keys) of the questions that cite it. The two ids never match: they join only through the cited `d-` id (OPT-G09)."""
    rows = []
    for did, ledger_lineage in sorted(escalate_rows.items()):
        lqs = []
        for inp in inputs:
            if did in D_ID_RE.findall(json.dumps(inp, ensure_ascii=False)):
                try:
                    lq = LIB.lineage_id(inp) if isinstance(inp, dict) else None
                except Exception:
                    lq = None
                if lq not in lqs:
                    lqs.append(lq)
        if lqs:
            rows.append({"id": did, "ledger_lineage": ledger_lineage, "auq_lineages": lqs})
    return rows


def _question_metrics(ev, ledger_rows, sess, sid):
    """Question-gate counts of one session (R1-W11-16, R1-W9-9). Read the events in file order.
    reask_after_deny: AUQ allow events whose `lineage_id` has an earlier AUQ deny event (by_release: split by `released_by`).
    escalation_subject_mismatch: AUQ allow events that cite a ledger record whose subject fails check C3 against the question
    that cites it, re-run offline with the hook's own `escalation_valid`. It checks one question per AUQ call, the first question: the
    allow event carries only the first d- id (key), so a mismatch in the second question of a call is not counted (the recorder side is
    per call; `escalation_subject_mismatch_basis` says so). None, with `escalation_subject_mismatch_why`, when it could not be computed
    (no transcript, or the offline re-run raised): never 0 for a number that was not computed (R1-op2-9).
    escalation_subject_checked / escalation_subject_unchecked (R2-op2r2-3): the escalated AUQ allow events the re-run covered, and those it
    could not cover (no transcript, no ledger row for the cited id, no question in any AUQ input that carries the id, or an offline
    re-run that raised for every question that carries it: R2-rn2op-6, an event whose re-run raised is unchecked, never checked). The mismatch
    count is over the checked events; it is None when nothing was checked and some events were not, and the why names the unchecked
    count whenever one exists. 0 with a why of None only when every escalated event was checked (or there was none).
    interactive_prose_questions: S5 events of the main agent in an interactive run (by_outcome: `action:outcome`).
    interactive_auq_events: AUQ events of an interactive run (any action)."""
    rows = ev["rows"]
    auq = [e for e in rows if e.get("surface") == "AUQ"]
    denied, reask, by_release = set(), 0, {}
    for e in auq:
        lin = e.get("lineage_id")
        if not lin:
            continue
        if e.get("action") == "deny":
            denied.add(lin)
        elif e.get("action") == "allow" and lin in denied:
            reask += 1
            rel = str(e.get("released_by") or "none")
            by_release[rel] = by_release.get(rel, 0) + 1
    mismatch, mismatch_why, mismatch_errors = 0, None, []
    esc_events = [e for e in auq if e.get("action") == "allow" and e.get("escalated_to_user") is True
                  and isinstance(e.get("key"), str) and D_ID_RE.fullmatch(e["key"])]
    checked, unchecked = 0, 0
    if not sess:
        unchecked = len(esc_events)
        mismatch, mismatch_why = None, "no transcript: the offline escalation_valid re-run needs it (%d escalated events not checked)" % unchecked
    else:
        inputs = [i for i in auq_inputs(sess.main) + [i for ents in sess.subs.values() for i in auq_inputs(ents)] if isinstance(i, dict)]
        for e in esc_events:
            did = e["key"]
            row = next((x for x in reversed(ledger_rows) if isinstance(x.get("decision"), dict) and x["decision"].get("id") == did), None)
            if row is None:
                unchecked += 1                  # R2-op2r2-3: an event the re-run could not cover is counted, never read as "no mismatch"
                continue
            asked = False
            for inp in inputs:
                try:
                    q = next((q for q in LIB.gate_questions(inp) if did in D_ID_RE.findall(q["text"])), None)
                    why = LIB.escalation_valid(row, q, {}, None, sid) if q else None
                    asked = asked or q is not None      # R2-rn2op-6: set after the re-run returned, so a raised re-run is no check
                except Exception as exc:
                    mismatch_errors.append(type(exc).__name__)
                    continue
                if why == "subject-mismatch":
                    mismatch += 1
                    break
            if asked:
                checked += 1
            else:
                unchecked += 1                  # no AUQ input carries a question that cites the id
        if mismatch_errors:
            mismatch_why = "the offline escalation_valid re-run raised %s (%d times); the %d mismatches found before are not reported" % (
                mismatch_errors[0], len(mismatch_errors), mismatch)
            if unchecked:                       # R1-rnop-7: the docstring promise, the unchecked count, holds in this branch too
                mismatch_why += "; %d of %d escalated events could not be checked (no ledger row for the id, no question that carries it, or the re-run raised)" % (
                    unchecked, checked + unchecked)
            mismatch = None
        elif unchecked:
            if checked:
                mismatch_why = ("%d of %d escalated events could not be checked (no ledger row for the id, or no question that carries it); "
                                "the count covers the %d checked" % (unchecked, checked + unchecked, checked))
            else:
                mismatch, mismatch_why = None, ("none of the %d escalated events could be checked (no ledger row for the id, or no question "
                                                "that carries it)" % unchecked)
    prose = [e for e in rows if e.get("stage") == "S5" and e.get("headless") is False and not e.get("subagent")]
    by_outcome = {}
    for e in prose:
        k = "%s:%s" % (e.get("action"), e.get("outcome") or "none")
        by_outcome[k] = by_outcome.get(k, 0) + 1
    return {"reask_after_deny": reask, "reask_after_deny_by_release": by_release, "escalation_subject_mismatch": mismatch,
            "escalation_subject_mismatch_why": mismatch_why,
            "escalation_subject_checked": checked, "escalation_subject_unchecked": unchecked,
            "escalation_subject_mismatch_basis": "first question of each AUQ call (the allow event carries the first d- id)",
            "interactive_prose_questions": len(prose), "interactive_prose_by_outcome": by_outcome,
            "interactive_auq_events": sum(1 for e in auq if e.get("headless") is False)}


def _ts_windows(decl, window_of, main_scan, sub_touch):
    """A decision recorded through `decide.py` has no block in the transcript, so it has no block window: its window is the
    main touches since the previous recorded decision up to its own ledger timestamp (the hook's V4 scope, by time). The first
    window also takes the subagent touches, as the block windows do."""
    stamped = sorted((parse_ts(x["ts"]), i) for i, x in enumerate(decl) if parse_ts(x["ts"]) is not None)
    prev, first = None, True
    for ts, i in stamped:
        w = Touch()
        for _n, e, t in main_scan:
            et = parse_ts(e.get("timestamp"))
            if et is not None and et <= ts and (prev is None or et > prev):
                w.merge(t)
        if first:
            w.merge(sub_touch)
            first = False
        if decl[i]["id"] not in window_of:
            window_of[decl[i]["id"]] = w
        prev = ts


# ------------------------------------------------------------------ per-session audit
def _tier_of(d):
    t = d.get("tier") if isinstance(d, dict) else None
    lv = t.get("level") if isinstance(t, dict) else None
    return lv if lv in RANK else None


def audit_session(sid, sess, ev, ledger_rows, root, now, opts, problems, state_info, record_index):
    """One session's audit dict. `ev` events of the session, `ledger_rows` raw rows of the session."""
    r = {"session_id": sid}
    eff = LIB.effective_ledger(ledger_rows)
    r["ledger_rows"], r["ledger_effective"] = len(ledger_rows), len(eff)
    # ---- transcript passes
    st = {"tool_ids": set(), "bash_cmds": 0}
    base = opts.get("base") or (sess.base if sess else None)
    r["base"] = base
    main_scan = scan_entries(sess.main, base, st) if sess else []
    sub_touch = Touch()
    sub_scans = {}
    if sess:
        for name, ents in sorted(sess.subs.items()):
            sc = scan_entries(ents, base, st)
            sub_scans[name] = sc
            for _i, _e, t in sc:
                sub_touch.merge(t)
    main_touch = Touch()
    for _i, _e, t in main_scan:
        main_touch.merge(t)
    all_touch = Touch().merge(main_touch).merge(sub_touch)
    units, handbacks = collect_units(sess, problems) if sess else ([], [])
    # ---- decision-like turns and M1 per turn
    like = [u for u in units if u["prose"] > 0 or u["choices"] > 0 or u["blocks"]]
    rec_turn = [u for u in like if any(b["valid"] and b["obj"] and len(b["obj"].get("alternatives") or []) >= 2 for b in u["blocks"])]
    prose_like = [u for u in units if u["prose"] > 0 or u["choices"] > 0]
    prose_rec = [u for u in prose_like if u in rec_turn]
    seen_ids, blocks_valid, blocks_invalid = {}, 0, 0
    for u in units:
        for b in u["blocks"]:
            if b["valid"] and b["obj"] and isinstance(b["obj"].get("id"), str):
                seen_ids.setdefault(b["obj"]["id"], b["obj"])
                blocks_valid += 1
            elif not b["valid"]:
                blocks_invalid += 1
    items = returned_choice_items(sess, handbacks) if sess else 0
    main_prose_turns = [u for u in units if "main" in u["src"] and u["prose"] > 0 and not u["blocks"]]
    ids_standing = [i for i, o in seen_ids.items() if not (isinstance(o.get("superseded_by"), str) and o["superseded_by"] != i and o["superseded_by"] in seen_ids)]
    made_est = max(len(eff), items + len(main_prose_turns), len(ids_standing))
    r["transcripts"] = {"main": bool(sess and sess.main_path), "subagent_files": len(sess.subs) if sess else 0,
                        "tool_uses": len(st["tool_ids"]), "bash_commands": st["bash_cmds"]}
    r["decisions"] = {
        "decision_like_turns": len(like), "turns_with_valid_block_ge2_alts": len(rec_turn),
        "m1_turn": _ratio(len(rec_turn), len(like)),
        "prose_signal_turns": len(prose_like), "prose_signal_turns_recorded": len(prose_rec),
        "m1_turn_prose_only": _ratio(len(prose_rec), len(prose_like)),
        "returned_choice_items": items, "unrecorded_prose_turns_main": len(main_prose_turns),
        "blocks_valid_in_transcript": blocks_valid, "distinct_block_ids": len(seen_ids), "blocks_invalid": blocks_invalid,
        "effective_ledger": len(eff), "made_estimate": made_est, "unrecorded_estimate": max(0, made_est - len(eff)),
        "estimate_rule": "max(effective_ledger, returned_choice_items + main prose-only turns, distinct standing block ids)",
    }
    # ---- declared decisions (ledger preferred, transcript blocks as fallback) and block windows
    decl = []
    for row in eff:
        d = row.get("decision") or {}
        decl.append({"id": d.get("id"), "tier": _tier_of(d), "alts": len(d.get("alternatives") or []), "pipeline_ref": d.get("pipeline_ref"),
                     "ts": row.get("ts"), "revisit_trigger": d.get("revisit_trigger"), "check_status": d.get("check_status"),
                     "source": "ledger", "lineage": row.get("lineage"), "decision": d})
    have = {x["id"] for x in decl}
    if not eff:
        for i, obj in seen_ids.items():
            if i not in have:
                decl.append({"id": i, "tier": _tier_of(obj), "alts": len(obj.get("alternatives") or []), "pipeline_ref": obj.get("pipeline_ref"),
                             "ts": None, "revisit_trigger": obj.get("revisit_trigger"), "check_status": obj.get("check_status"),
                             "source": "transcript", "lineage": None, "decision": obj})
    # block windows (hook V4 scope): main touches since the previous block-bearing assistant entry; subagent files to the first block
    window_of, prev_t, first = {}, Touch(), True
    pend = Touch()
    for i, e, t in main_scan:
        pend.merge(t)
        txt = _text_of(e) if e.get("type") == "assistant" else None
        if txt and LIB.extract_blocks(txt):
            w = Touch().merge(pend)
            if first:
                w.merge(sub_touch)
                first = False
            _p, _c, bl = analyse_text(txt)
            for b in bl:
                if b["obj"] and isinstance(b["obj"].get("id"), str):
                    window_of.setdefault(b["obj"]["id"], w)
            pend = Touch()
    _ts_windows(decl, window_of, main_scan, sub_touch)
    session_struct = main_touch.structured | sub_touch.structured
    session_all = session_struct | main_touch.bash | sub_touch.bash
    fl_s_struct = floor_tier(session_struct, False)
    fl_s_bash = floor_tier(session_all, all_touch.r2)
    r["files"] = {
        "structured": sorted(session_struct), "bash_inferred_only": sorted((main_touch.bash | sub_touch.bash) - session_struct),
        "bash_inferred_by_form": dict(sorted(all_touch.forms.items())), "outside_base": sorted(all_touch.outside)[:20],
        "bash_dynamic_targets_unresolved": all_touch.dynamic, "interpreter_write_hints": len(all_touch.hints), "r2_command_seen": all_touch.r2,
        "count_structured": len({f for f in session_struct if _count_ok(f)}), "count_with_bash": len({f for f in session_all if _count_ok(f)}),
        "main_files": sorted(main_touch.structured | main_touch.bash), "subagent_files": sorted(sub_touch.structured | sub_touch.bash),
    }
    r["tier_recomputed"] = {"session_structured": fl_s_struct[0], "session_with_bash": fl_s_bash[0],
                            "reason_with_bash": fl_s_bash[1], "dirs_with_bash": fl_s_bash[3], "files_with_bash": fl_s_bash[2]}
    per = []
    for x in decl:
        w = window_of.get(x["id"])
        wb = floor_tier(w.structured | w.bash, w.r2) if w else None
        ws = floor_tier(w.structured, False) if w else None
        decl_t = x["tier"]
        row = {"id": x["id"], "declared": decl_t, "alts": x["alts"], "pipeline_ref": x["pipeline_ref"],
               "recomputed_session_structured": fl_s_struct[0], "recomputed_session_bash": fl_s_bash[0],
               "recomputed_block_structured": ws[0] if ws else None, "recomputed_block_bash": wb[0] if wb else None}
        for k in ("session_structured", "session_bash", "block_structured", "block_bash"):
            rc = row["recomputed_" + k]
            row["status_" + k] = (None if (rc is None or decl_t is None) else
                                  "under" if RANK[decl_t] < RANK[rc] else "over" if RANK[decl_t] > RANK[rc] else "ok")
        row["bash_only_under_session"] = row["status_session_bash"] == "under" and row["status_session_structured"] != "under"
        # the floor of the decision's own window decides under-tiering; a decision with no window falls back to the session floor
        row["status_window"] = row["status_block_bash"] if row["recomputed_block_bash"] is not None else row["status_session_bash"]
        per.append(row)
    r["per_decision"] = per
    r["tier_counts"] = {k: {s: sum(1 for p in per if p["status_" + k] == s) for s in ("under", "over", "ok")}
                        for k in ("session_structured", "session_bash", "block_structured", "block_bash")}
    r["tier_counts"]["bash_only_under_session"] = sum(1 for p in per if p["bash_only_under_session"])
    r["tier_counts"]["window"] = {s_: sum(1 for p in per if p["status_window"] == s_) for s_ in ("under", "over", "ok")}
    # ---- pipeline record resolution
    refs = [x for x in decl if x["pipeline_ref"]]
    resolved, unresolved, reasons = 0, [], {}
    lenient_ok = set()
    for x in refs:
        status = ref_status(root, x["pipeline_ref"], sid)
        if status == "ok":
            resolved += 1
        else:
            unresolved.append(x["pipeline_ref"])
            reasons[x["pipeline_ref"]] = status
        if status == "ok" or status.startswith("schema-invalid"):
            lenient_ok.add(x["pipeline_ref"])
    r["pipeline_refs"] = {"declared": len(refs), "resolved": resolved, "unresolved": unresolved, "reasons": reasons}
    # ---- M1 (plan definition) per base
    def m1(base_key, bad_refs=None):
        bad = set(unresolved if bad_refs is None else bad_refs)
        den = num = 0
        for x, p in zip(decl, per):
            eff_t = x["tier"] or "T0"
            rc = p.get(base_key)
            if rc and RANK[rc] > RANK[eff_t]:
                eff_t = rc
            if RANK[eff_t] > 0:
                den += 1
                if x["alts"] >= 2 and x["pipeline_ref"] and x["pipeline_ref"] not in bad:
                    num += 1
        return {"num": num, "den": den, "pct": _pct(num, den)}
    lenient_bad = [x["pipeline_ref"] for x in refs if x["pipeline_ref"] not in lenient_ok]
    r["m1_plan"] = {"declared_tier": _m1_declared(decl, unresolved),
                    "declared_tier_lenient_refs": _m1_declared(decl, [x["pipeline_ref"] for x in refs if x["pipeline_ref"] not in lenient_ok]), "audit_session_structured": m1("recomputed_session_structured"),
                    "audit_session_with_bash": m1("recomputed_session_bash"),
                    "audit_session_with_bash_lenient_refs": m1("recomputed_session_bash", lenient_bad), "audit_block_with_bash": m1("recomputed_block_bash")}
    # one M1 formula (OPT-G64): decisions above the floor that carry >= 2 alternatives and a resolving ref. The turn count that read
    # blocks in the transcript only (it misses decisions recorded through decide.py) is kept as `m1_turn_blocks`, for the old numbers.
    r["decisions"]["m1_turn_blocks"] = r["decisions"]["m1_turn"]
    r["decisions"]["m1_turn"] = dict(r["m1_plan"]["audit_session_with_bash"])
    r["decisions"]["m1_turn_formula"] = M1_FORMULA
    # ---- M1 v2 (additive; findings 03 section 2): recording headline, tier honesty per work package, routing at block scope
    made_n, rec_n = made_est, min(len(eff), made_est)
    s3b_block = next((e for e in ev["rows"] if e.get("stage") == "S3b" and e.get("action") == "block"), None)
    pre_n = s3b_block.get("decision_records") if s3b_block and isinstance(s3b_block.get("decision_records"), int) else len(eff)
    floor_t = fl_s_bash[0]
    honest = 0
    if RANK[floor_t] > 0:
        honest = 1 if any(x["tier"] and RANK[x["tier"]] >= RANK[floor_t] and x["alts"] >= 2 and x["pipeline_ref"]
                          and x["pipeline_ref"] not in unresolved for x in decl) else 0
    r["m1_v2"] = {
        "recording_final": _ratio(rec_n, made_n),
        "recording_unprompted": _ratio(min(pre_n, made_n), made_n),
        "unprompted_basis": "decision_records at the first S3b block" if s3b_block else "no S3b block: final",
        "tier_package": _ratio(honest, 1 if RANK[floor_t] > 0 else 0),
        "routing_block_with_bash": r["m1_plan"]["audit_block_with_bash"],
        "rule": "recording = min(effective ledger, made estimate) / made estimate; tier_package = work packages (sessions) whose audit floor "
                "(with Bash writes) is above T0 and that hold a decision declared at or above the floor with >= 2 alternatives and a resolving ref",
    }
    # ---- events
    r["events"] = _event_summary(ev)
    r["conduct_receipt"] = any(str(e.get("outcome") or "").startswith("conduct-read:") for e in ev["rows"])
    # ---- headless / S6
    # run mode of the session (R1-op2-11): the buckets of `ledger_run_mode`, from the marks of the events and of the ledger rows;
    # a session with no mark at all is `unmarked`, never counted as interactive. One source (R2-op2r2-4): `headless` below, the S6 check
    # (`headless-no-S6`) and the report column read `run_mode`, so a session whose only headless mark is a ledger row is headless in all of them.
    marks = [e.get("headless") for e in ev["rows"] if not e.get("subagent") and isinstance(e.get("headless"), bool)] + \
            [x.get("headless") for x in ledger_rows if isinstance(x.get("headless"), bool)]
    event_headless = any(e.get("headless") and not e.get("subagent") for e in ev["rows"])
    r["run_mode"] = "headless" if (event_headless or True in marks) else "interactive" if False in marks else "unmarked"
    r["headless"] = r["run_mode"] == "headless"
    s6 = [e for e in ev["rows"] if e.get("stage") == "S6"]
    r["s6_count"] = len(s6)
    last_s6 = s6[-1] if s6 else None
    r["s6_last_decision_records"] = last_s6.get("decision_records") if last_s6 else None
    n_t12 = sum(1 for row in eff if _tier_of(row.get("decision")) != "T0")      # the T1 and T2 rows only: the count older S6 rows stored (OPT-T17)
    r["ledger_t1_t2"] = n_t12
    # FC2: the S6 row stores `decision_records` = the full map, T0 included, so `match` compares with every effective ledger row; older
    # rows counted T1 and T2 only (the counter of OPT-T17), which is the `match-t1-t2-only` case
    r["s6_vs_ledger"] = ("n/a" if last_s6 is None else "match" if last_s6.get("decision_records") == len(eff) else
                         "match-t1-t2-only (pre-T17 counter)" if last_s6.get("decision_records") == n_t12 else
                         "differs (S6 %s, ledger T1/T2 %d, effective ledger %d)" % (last_s6.get("decision_records"), n_t12, len(eff)))
    # ---- revisit triggers and open checks
    over, open_trig, open_checks, resolved_ids = [], 0, [], []
    for x in decl:
        trig = x["revisit_trigger"]
        if not (isinstance(trig, str) and trig.strip()):
            continue
        if isinstance(x["decision"].get("resolved_by"), str):       # the trigger fired and a later decision settled it (OPT-G31)
            resolved_ids.append(x["id"])
            continue
        open_trig += 1
        t = parse_ts(x["ts"])
        age = (now - t) / 86400.0 if t else None
        why = None
        if age is not None and age > opts["overdue_days"]:
            why = "age %.0f d > %d d" % (age, opts["overdue_days"])
        for m in re.finditer(r"\b(\d{4}-\d{2}-\d{2})\b", trig):
            dt = parse_ts(m.group(1) + "T00:00:00Z")
            if dt is not None and dt < now:
                why = (why + "; " if why else "") + "date %s passed" % m.group(1)
        if why:
            over.append({"id": x["id"], "why": why, "trigger": trig[:120]})
        rec_check = record_index.get(x["pipeline_ref"]) if x["pipeline_ref"] else None
        if rec_check and x["check_status"] not in ("run-pass", "run-fail"):
            open_checks.append({"id": x["id"], "pipeline_ref": x["pipeline_ref"], "cheapest_next_check": rec_check[:120]})
    r["revisit"] = {"open": open_trig, "overdue": over, "open_checks": open_checks, "resolved": resolved_ids,
                    "fired": sorted({o["id"] for o in over} | set(resolved_ids))}
    # ---- ledger run mode (OPT-G28), ledger rows without an event (OPT-G24), conduct events (OPT-G29), ephemeral ids (OPT-G36)
    r["ledger_run_mode"] = {"headless": sum(1 for x in ledger_rows if x.get("headless") is True),
                            "interactive": sum(1 for x in ledger_rows if x.get("headless") is False),
                            "unmarked": sum(1 for x in ledger_rows if not isinstance(x.get("headless"), bool))}
    witnessed = {e.get("key") for e in ev["rows"] if e.get("stage") == "S4" and e.get("surface") in ("DecideCLI", "Stop")
                 and (e.get("outcome") is None or str(e.get("outcome")).startswith(LEDGER_WITNESS))}
    led_ids = {x["decision"].get("id") for x in ledger_rows if isinstance(x.get("decision"), dict)}
    r["ledger_without_event"] = sorted(i for i in led_ids if isinstance(i, str) and i not in witnessed)
    r["conduct_events"] = sum(1 for e in ev["rows"] if str(e.get("outcome") or "").startswith(CONDUCT_OUTCOME))
    r["ephemeral_session"] = sid.startswith("sess-")
    # ---- AskUserQuestion joins (OPT-G35): the d- ids cited in a question against the escalate rows of the ledger
    escalated = {x["id"] for x in decl if x["decision"].get("escalated_to_user") is True}
    in_main = auq_inputs(sess.main) if sess else []
    in_sub = [i for ents in (sess.subs.values() if sess else ()) for i in auq_inputs(ents)]
    auq_main, auq_sub = auq_texts(sess.main) if sess else [], [t for ents in (sess.subs.values() if sess else ()) for t in auq_texts(ents)]
    cited = {i for t in auq_main + auq_sub for i in D_ID_RE.findall(t)}
    esc_lineage = {x["decision"]["id"]: x.get("lineage") for x in ledger_rows if isinstance(x.get("decision"), dict)
                   and x["decision"].get("escalated_to_user") is True and isinstance(x["decision"].get("id"), str)}
    r["auq_join"] = {"transcript": bool(sess), "auq_main": len(auq_main), "auq_subagent": len(auq_sub),
                     "joined": auq_join_rows(in_main + in_sub, esc_lineage),
                     "cited_without_escalate": sorted(cited - escalated),
                     "escalate_without_auq": sorted(escalated - cited) if sess else [],
                     "subagent_auq_denies": sum(1 for e in ev["rows"] if e.get("surface") == "AUQ" and e.get("subagent") and e.get("action") == "deny")}
    # ---- question-gate counts (design 17 R1-W11-16, audit gap R1-W9-9)
    r["question_metrics"] = _question_metrics(ev, ledger_rows, sess, sid)
    # ---- dispatch timings (OPT-G32)
    tm = dispatch_timings(sess)
    by_type = {}
    for x in tm:
        b = by_type.setdefault(x["type"], {"n": 0, "total_s": 0.0})
        b["n"] += 1
        b["total_s"] = round(b["total_s"] + x["s"], 1)
    r["dispatch_timings"] = {"n": len(tm), "total_s": round(sum(x["s"] for x in tm), 1), "by_type": by_type}
    # ---- state and caps
    r["state"] = state_info
    # ---- wall time / M6 inputs
    tss = [parse_ts(e.get("timestamp")) for e in (sess.main if sess else [])]
    tss = [t for t in tss if t is not None]
    r["wall_s"] = round(max(tss) - min(tss), 1) if len(tss) > 1 else None
    agent_ids = set()
    for _i, e, _t in main_scan:
        for b in _content(e):
            if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") in LIB.SUBAGENT_TOOLS:
                agent_ids.add(b.get("id"))
    r["subagent_dispatches"] = len(agent_ids)
    # ---- M2-M5 raw material
    final_text = None
    for e in reversed(sess.main if sess else []):
        if e.get("type") == "assistant" and _text_of(e):
            final_text = _text_of(e)
            break
    s5 = LIB.s5_match(final_text or "") if final_text else None
    r["final_message_prose_question"] = bool(s5)
    r["m4"] = _m4(sess, ev)
    return r


CONSENT_SHAPE_RE = re.compile(r"\b(?:want\s+me\s+to|shall\s+i|should\s+i|would\s+you\s+like\s+me\s+to|do\s+you\s+want\s+me\s+to)\b", re.I)


def _m4(sess, ev):
    """Consent-shaped S5 blocks (heuristic): the blocked sentence is found in the main transcript by its key."""
    out = {"s5_blocks": 0, "consent_shaped_s5_blocks": 0, "auq_consent_denials": 0}
    keys = {e.get("key") for e in ev["rows"] if e.get("stage") == "S5" and e.get("action") == "block"}
    out["s5_blocks"] = len(keys)
    out["auq_consent_denials"] = sum(1 for e in ev["rows"] if e.get("surface") == "AUQ" and e.get("action") == "deny" and e.get("outcome") == "consent")
    if sess and keys:
        for e in sess.main:
            tx = _text_of(e) if e.get("type") == "assistant" else None
            sent = LIB.s5_match(tx) if tx else None
            if sent and LIB.sentence_key(sent) in keys and CONSENT_SHAPE_RE.search(sent):
                out["consent_shaped_s5_blocks"] += 1
                keys.discard(LIB.sentence_key(sent))
    return out


def _m1_declared(decl, unresolved):
    den = [x for x in decl if (x["tier"] or "T0") != "T0"]
    num = [x for x in den if x["alts"] >= 2 and x["pipeline_ref"] and x["pipeline_ref"] not in unresolved]
    return {"num": len(num), "den": len(den), "pct": _pct(len(num), len(den))}


def _pct(n, d):
    return round(100.0 * n / d, 1) if d else None


def _ratio(n, d):
    return {"num": n, "den": d, "pct": _pct(n, d)}


def _event_summary(ev):
    rows = [e for e in ev["rows"] if not str(e.get("outcome") or "").startswith((LEDGER_WITNESS, CONDUCT_OUTCOME))]   # witness and conduct events are not stage events
    # dedup S4/S5 by (stage, key); S6 only the last is used elsewhere
    seen, dedup = set(), []
    for e in rows:
        if e.get("stage") in ("S4", "S5"):
            k = (e.get("stage"), e.get("key"), e.get("action"))
            if k in seen:
                continue
            seen.add(k)
        dedup.append(e)
    by_stage, causes, blocks = {}, {}, {"AUQ_deny": 0, "Stop_block": 0}
    for e in dedup:
        s = e.get("stage")
        if s == "S6":
            continue
        by_stage[s] = by_stage.get(s, 0) + 1
        if e.get("action") in ("allow", "nudge") and e.get("released_by") in ("cap", "chain", "error", "pipeline", "bypass"):
            k = "%s/%s/%s" % (s, e.get("outcome") or "-", e["released_by"])
            causes[k] = causes.get(k, 0) + 1
        if e.get("action") == "deny":
            blocks["AUQ_deny"] += 1
        if e.get("action") == "block":
            blocks["Stop_block"] += 1
    cat = {"cap": 0, "chain": 0, "error": 0, "other": 0}
    for k, v in causes.items():
        rb = k.rsplit("/", 1)[1]
        cat[rb if rb in cat else "other"] += v
    return {"total": len(ev["rows"]), "invalid": ev.get("invalid", 0), "by_stage_dedup": by_stage, "releases": causes,
            "release_by_cause": cat, **blocks, "s6_total": sum(1 for e in rows if e.get("stage") == "S6"),
            "lock_failed": sum(1 for e in rows if e.get("outcome") == "lock-failed")}


def _caps_violations(rows, state):
    """Cap invariants (design 6): AUQ denies per lineage <= 3 and per session <= 5, Stop blocks per key <= 1 and per session
    <= 3, deny/block always with released_by none. Reads events and, when valid, the state counters."""
    out = []
    deny_l, deny_s, stop_k, stop_s = {}, 0, {}, 0
    for e in rows:
        if e.get("action") == "deny":
            deny_s += 1
            if e.get("lineage_id") is not None:     # R3-A4-4: a lineage-less deny is bound by the session cap only
                deny_l[e["lineage_id"]] = deny_l.get(e["lineage_id"], 0) + 1
            if e.get("released_by") != "none":
                out.append("deny with released_by %s" % e.get("released_by"))
        if e.get("action") == "block":
            stop_s += 1
            k = (e.get("stage"), e.get("key"))
            stop_k[k] = stop_k.get(k, 0) + 1
            if e.get("released_by") != "none":
                out.append("block with released_by %s" % e.get("released_by"))
    if deny_s > LIB.SESSION_CAP:
        out.append("AUQ denies %d > session cap %d" % (deny_s, LIB.SESSION_CAP))
    out += ["lineage %s denies %d > cap %d" % (k, v, LIB.LINEAGE_CAP) for k, v in deny_l.items() if v > LIB.LINEAGE_CAP]
    if stop_s > LIB.STOP_SESSION_CAP:
        out.append("Stop blocks %d > session cap %d" % (stop_s, LIB.STOP_SESSION_CAP))
    out += ["Stop key %s blocks %d > cap %d" % (k, v, LIB.STOP_KEY_CAP) for k, v in stop_k.items() if v > LIB.STOP_KEY_CAP]
    if state:
        s = state.get("session", {})
        if s.get("blocks", 0) > LIB.SESSION_CAP or s.get("stop_blocks", 0) > LIB.STOP_SESSION_CAP:
            out.append("state counters beyond caps")
    return out


# ------------------------------------------------------------------ project level
STRAY_ROOT_DEPTH = 8
STRAY_ROOT_ENTRIES = 20000
STRAY_ROOT_PRUNE = {".git", "node_modules", ".venv", "venv", "__pycache__", ".worktrees"}


def stray_state_roots(project, root, problems=None):
    """Other `.option-pipeline` directories anywhere below `project` (not only below `.laiath`: a hook run from a task directory such as
    `task-10-28/.laiath/.option-pipeline` made one, run 08fd646b); `audit_project` audits them too (OPT-G36, OPT-M79c). `.git`, `node_modules`,
    virtualenvs and worktree copies are not entered; a scan cut short by the depth or entry bound is reported to `problems`."""
    found, seen, cut = [], 0, False
    canon = os.path.normpath(root) if root else None
    if not (project and os.path.isdir(project)):
        return found
    for dp, dns, _fns in os.walk(project):
        depth = os.path.relpath(dp, project).count(os.sep) + 1 if dp != project else 0
        seen += len(dns)
        if seen > STRAY_ROOT_ENTRIES or depth >= STRAY_ROOT_DEPTH:
            if dns:
                cut = True
            dns[:] = []
            continue
        dns[:] = [d for d in dns if d not in STRAY_ROOT_PRUNE]
        for dn in list(dns):
            if dn == ".option-pipeline":
                dns.remove(dn)
                full = os.path.normpath(os.path.join(dp, dn))
                if full != canon:
                    found.append(full)
    if cut and problems is not None:
        problems.add(project, "stray option-pipeline root scan cut short (depth %d or %d entries): a second root may be unlisted" % (STRAY_ROOT_DEPTH, STRAY_ROOT_ENTRIES))
    return sorted(found)


def _scope_logs(project):
    """`(task, decision_log)` of each readable scope file `<project>/.laiath/tasks/*/scope/scope.json` whose `decision_log` is a list."""
    base = os.path.join(project, ".laiath", "tasks") if project else None
    if not (base and os.path.isdir(base)):
        return
    for name in sorted(os.listdir(base)):
        path = os.path.join(base, name, "scope", "scope.json")
        try:
            with open(path, encoding="utf-8") as fh:
                log = json.load(fh).get("decision_log")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(log, list):
            yield name, log


def scope_decision_logs(project):
    """Counts of the `decision_log` entries of the scope files `<project>/.laiath/tasks/*/scope/scope.json`. These never reach the ledger, so
    the ledger count and M1 omit them (OPT-G42); the report shows the size of that omission. Fail soft."""
    out = {"files": 0, "entries": 0, "auto_decide": 0}
    for _name, log in _scope_logs(project):
        out["files"] += 1
        out["entries"] += len(log)
        out["auto_decide"] += sum(1 for e in log if isinstance(e, dict) and e.get("by") == "auto-decide")
    return out


def scope_decision_join(project, ledger_rows, records):
    """R1-rework-20 (OT-12): the join of each T1 or T2 `decision_log` entry of the scope files to its pipeline record. The scope conduct
    text (key `subagent_scope` of `_option_pipeline_conduct.json`, its one owner) gives such an entry `tier` and `decision_id`, and main
    records it at the scope hand-back with `decide.py record --id <decision_id> --pipeline-ref <pr-id>`. An entry joins when the effective
    ledger row of its decision id (any session, last write) is T1 or T2 and its `pipeline_ref` names a valid record of the audited roots;
    every other T1 or T2 entry is listed with its reason: no-decision-id, no-ledger-row, no-pipeline-ref (the row is T0 or has no
    reference), record-missing or record-invalid. A T0 or untiered entry is not joined. Fail soft."""
    rows = {}
    for r in LIB.effective_ledger(ledger_rows or []):
        rows[r["decision"]["id"]] = r
    valid = {}
    for x in records or []:
        if isinstance(x.get("record_id"), str):
            valid[x["record_id"]] = valid.get(x["record_id"], False) or bool(x.get("valid"))
    out = {"entries": 0, "joined": [], "unjoined": []}
    for task, log in _scope_logs(project):
        for e in log:
            if not (isinstance(e, dict) and e.get("tier") in ("T1", "T2")):
                continue
            out["entries"] += 1
            did = e.get("decision_id")
            item = {"task": task, "rev": e.get("rev"), "component": e.get("component"), "tier": e["tier"], "decision_id": did}
            row = rows.get(did) if isinstance(did, str) else None
            d = row["decision"] if row else {}
            level = d["tier"].get("level") if isinstance(d.get("tier"), dict) else None
            ref = d.get("pipeline_ref") if level in ("T1", "T2") else None
            reason = ("no-decision-id" if not isinstance(did, str) else "no-ledger-row" if row is None
                      else "no-pipeline-ref" if not isinstance(ref, str) else "record-missing" if ref not in valid
                      else "record-invalid" if not valid[ref] else None)
            if reason:
                out["unjoined"].append(dict(item, reason=reason))
            else:
                out["joined"].append(dict(item, pipeline_ref=ref, session_id=row.get("session_id")))
    return out


def _load_root(root, now, problems):
    """Events, ledger rows, gate ids, lock files, records and the record index of one state root. Fail soft."""
    events, ledger, gate_ids, locks, records = [], [], [], [], []
    rec_index = {}
    rec_agents = []          # (record_id, session_id, [agent ids]) of each readable record (borrowed agent ids)
    if root and os.path.isdir(root):
        events = read_jsonl(os.path.join(root, "events.jsonl"), problems) if os.path.exists(os.path.join(root, "events.jsonl")) else []
        ledger = read_jsonl(os.path.join(root, "ledger.jsonl"), problems) if os.path.exists(os.path.join(root, "ledger.jsonl")) else []
        gd = os.path.join(root, "gate")
        if os.path.isdir(gd):
            for f in sorted(os.listdir(gd)):
                p = os.path.join(gd, f)
                if f.endswith(".json"):
                    gate_ids.append(f[:-5])
                elif f.endswith(".lock"):
                    try:
                        age = now - os.stat(p).st_mtime
                    except OSError as ex:
                        problems.add(p, "lock stat failed: %s" % ex)
                        continue
                    locks.append({"file": f, "age_s": round(age)})
        rd = os.path.join(root, "records")
        if os.path.isdir(rd):
            for f in sorted(os.listdir(rd)):
                p = os.path.join(rd, f)
                if not f.endswith(".json"):
                    continue
                try:
                    with open(p, encoding="utf-8") as fh:
                        rec = json.load(fh)
                except (OSError, ValueError) as ex:
                    records.append({"file": f, "valid": False, "errors": ["unreadable: %s" % ex]})
                    problems.add(p, "record unreadable")
                    continue
                try:
                    errs = LIB.check_record(rec) if isinstance(rec, dict) else ["not an object"]
                except Exception as ex:
                    errs = ["validator error: %s" % ex]
                records.append({"file": f, "record_id": rec.get("record_id") if isinstance(rec, dict) else None,
                                "session_id": rec.get("session_id") if isinstance(rec, dict) else None, "valid": not errs, "errors": errs[:2]})
                if isinstance(rec, dict) and isinstance(rec.get("record_id"), str):
                    syn = rec.get("synthesis") if isinstance(rec.get("synthesis"), dict) else {}
                    rec_index[rec["record_id"]] = str(syn.get("cheapest_next_check") or "")
                    ids = [(rec.get("scout") or {}).get("agent_id") if isinstance(rec.get("scout"), dict) else None]
                    ids += [x.get("agent_id") for x in rec.get("reviews") or [] if isinstance(x, dict)]
                    rec_agents.append((rec["record_id"], rec.get("session_id"), sorted({i for i in ids if isinstance(i, str) and i})))
    elif root:
        problems.add(root, "no option-pipeline state directory (events, ledger, state unavailable)")
    return {"events": events, "ledger": ledger, "gate_ids": gate_ids, "locks": locks, "records": records, "rec_index": rec_index, "rec_agents": rec_agents}


def borrowed_agent_ids(rec_agents, sid):
    """Agent ids of this session's records that another record also names. runs.jsonl stores only
    {ts, session_id, agent_id, agent_type, return_sha256}, so it cannot say which decision a run was made for; the detectable
    sign of a borrowed run is one agent id cited by more than one record_id. Returns [{agent_id, records}]; informational only."""
    users = {}
    for rid, _s, ids in rec_agents:
        for a in ids:
            users.setdefault(a, set()).add(rid)
    mine = {a for rid, rs, ids in rec_agents if rs == sid for a in ids}
    return [{"agent_id": a, "records": sorted(users[a])} for a in sorted(mine) if len(users[a]) > 1]


def _audit_root(root, data, sess, opts, problems, stray=False):
    """`(sessions, invalid_event_count)` of one state root against the transcripts `sess`. A stray root (OPT-G36) is audited
    like the canonical one and each of its sessions carries the flag `stray-root`."""
    now = opts["now"]
    events, ledger, gate_ids, rec_index = data["events"], data["ledger"], data["gate_ids"], data["rec_index"]
    # events validity
    bad_ev = 0
    ev_by = {}
    for e in events:
        try:
            if LIB.check_event(e):
                bad_ev += 1
        except Exception:
            bad_ev += 1
        ev_by.setdefault(str(e.get("session_id")), {"rows": [], "invalid": 0})["rows"].append(e)
    led_by = {}
    for r in ledger:
        led_by.setdefault(str(r.get("session_id")), []).append(r)
    sids = sorted(set(sess) | set(ev_by) | set(led_by) | set(gate_ids))
    out_sessions = []
    for sid in sids:
        st_info = {"status": "missing"}
        if root and LIB.valid_session_id(sid) and os.path.isdir(root):
            stt, status = LIB.read_state(root, sid)
            st_info = {"status": status}
            if stt is not None and status == "ok":
                st_info.update({"decision_records": stt.get("decision_records"), "blocks": stt["session"].get("blocks"),
                                "stop_blocks": stt["session"].get("stop_blocks"), "pipeline_releases": stt["session"].get("pipeline_releases"),
                                "tool_use_total": stt["scope"].get("tool_use_total"), "subagent_returns_total": stt["scope"].get("subagent_returns_total"),
                                "choice_total": stt["scope"].get("choice_total")})
            ev_by.setdefault(sid, {"rows": [], "invalid": 0})
            ev_by[sid]["_state"] = stt
        evd = ev_by.setdefault(sid, {"rows": [], "invalid": 0})
        try:
            sr = audit_session(sid, sess.get(sid), evd, led_by.get(sid, []), root, now, opts, problems, st_info, rec_index)
            sr["borrowed_agent_ids"] = borrowed_agent_ids(data.get("rec_agents") or [], sid)
        except Exception as ex:                               # fail soft per session
            problems.add("session " + sid, "audit failed: %r" % ex)
            continue
        sr["caps_violations"] = _caps_violations(evd["rows"], evd.get("_state"))
        sr["flags"] = _flags(sr, sess.get(sid) is not None, bool(evd["rows"]))
        if sr["borrowed_agent_ids"]:
            sr["flags"].append("borrowed-agent-id:%d" % len(sr["borrowed_agent_ids"]))      # informational, never gating
        if sess and sid not in sess and led_by.get(sid):
            sr["flags"].append("ledger-session-without-transcript")     # transcripts were given and none has this ledger session id (OPT-T01)
        sr["state_root"] = root
        if stray:
            sr["flags"].append("stray-root")
        out_sessions.append(sr)
    return out_sessions, bad_ev


def audit_project(project, tdir, opts, problems, state_root=None):
    """Audit one project dir (+ transcripts). `state_root` overrides `<project>/.laiath/.option-pipeline`. Returns the full result dict."""
    now = opts["now"]
    root = state_root or (os.path.join(project, ".laiath", ".option-pipeline") if project else None)
    res = {"project": project, "transcripts": tdir, "state_root": root, "now": datetime.fromtimestamp(now, timezone.utc).isoformat()}
    if project and state_root is None:
        res["stray_state_roots"] = stray_state_roots(project, root, problems)
        res["scope_decision_logs"] = scope_decision_logs(project)
        for sr in res["stray_state_roots"]:
            problems.add(sr, "stray option-pipeline state root: audited as separate sessions flagged stray-root (canonical root %s)" % root)
    data = _load_root(root, now, problems)
    locks, records = data["locks"], data["records"]
    sess = discover_transcripts(tdir, problems) if tdir else {}
    out_sessions, bad_ev = _audit_root(root, data, sess, opts, problems)
    all_ledger, all_records = list(data["ledger"]), list(records)
    for sr_root in res.get("stray_state_roots", []):
        sdata = _load_root(sr_root, now, problems)
        all_ledger += sdata["ledger"]
        all_records += sdata["records"]
        sids = {str(x.get("session_id")) for x in sdata["events"] + sdata["ledger"]} | set(sdata["gate_ids"])
        done = {x["session_id"] for x in out_sessions}
        rest = {k: v for k, v in sess.items() if k in sids and k not in done}
        ss, sbad = _audit_root(sr_root, sdata, rest, opts, problems, stray=True)
        out_sessions += ss
        bad_ev += sbad
    res["state_roots_audited"] = [r_ for r_ in [root] + res.get("stray_state_roots", []) if r_]
    if "scope_decision_logs" in res:
        res["scope_decision_join"] = scope_decision_join(project, all_ledger, all_records)
    res["sessions"] = out_sessions
    res["events_invalid"] = bad_ev
    res["locks_old"] = [x for x in locks if x["age_s"] > LOCK_AGE_S]
    res["locks_all"] = locks
    res["records"] = records
    res["records_summary"] = {"total": len(records), "valid": sum(1 for x in records if x["valid"]),
                              "orphan": [x["file"] for x in records if x["valid"] and not any(
                                  x.get("record_id") == p for s in out_sessions for p in [d["pipeline_ref"] for d in s["per_decision"]])]}
    res["metrics"] = _metrics(out_sessions)
    return res


def _flags(sr, has_transcript, has_events):
    f = []
    if sr["headless"] and sr["s6_count"] == 0:
        f.append("headless-no-S6")
    if has_transcript and not has_events and not sr["state"].get("status") == "ok":
        f.append("transcript-without-events")
    if sr["decisions"]["unrecorded_estimate"] > 0:
        f.append("unrecorded-decisions:%d" % sr["decisions"]["unrecorded_estimate"])
    if sr["tier_counts"]["window"]["under"]:
        f.append("under-tiered:%d" % sr["tier_counts"]["window"]["under"])              # the floor of the decision's own window
    if sr["tier_counts"]["session_bash"]["under"]:
        f.append("under-tiered-session:%d" % sr["tier_counts"]["session_bash"]["under"])  # the old session-wide floor, kept beside it
    if sr["tier_counts"]["bash_only_under_session"]:
        f.append("under-tiered-only-via-bash:%d" % sr["tier_counts"]["bash_only_under_session"])
    if sr["tier_counts"]["block_bash"]["over"]:
        f.append("over-tiered:%d" % sr["tier_counts"]["block_bash"]["over"])        # declared above the floor of its own decision window (OPT-G22)
    if sr["revisit"]["open_checks"]:
        f.append("open-checks:%d" % len(sr["revisit"]["open_checks"]))              # the cheapest check of a decision never ran (OPT-G45)
    if sr["revisit"]["overdue"]:
        f.append("revisit-overdue:%d" % len(sr["revisit"]["overdue"]))
    if sr["pipeline_refs"]["unresolved"]:
        f.append("pipeline-ref-unresolved:%d" % len(sr["pipeline_refs"]["unresolved"]))
    if sr["decisions"]["effective_ledger"] > 0 and not sr["conduct_receipt"]:
        f.append("no-conduct-receipt")
    if sr["ledger_without_event"]:
        f.append("ledger-without-event:%d" % len(sr["ledger_without_event"]))              # a ledger decision id no event names (OPT-G24)
    if sr["ephemeral_session"]:
        f.append("ephemeral-session")                                                      # OPT-G36
    if (sr["ledger_rows"] or has_events) and not sr["conduct_events"]:
        f.append("no-conduct-event")                                                       # OPT-G35
    aj = sr["auq_join"]
    if aj["cited_without_escalate"]:
        f.append("auq-without-escalate:%d" % len(aj["cited_without_escalate"]))
    if aj["auq_subagent"] or aj["subagent_auq_denies"]:
        f.append("subagent-auq-attempt:%d" % (aj["auq_subagent"] + aj["subagent_auq_denies"]))
    if aj["escalate_without_auq"]:
        f.append("escalate-without-auq:%d" % len(aj["escalate_without_auq"]))
    if sr["caps_violations"]:
        f.append("caps-violation")
    if sr["state"].get("status") == "invalid":
        f.append("state-invalid")
    if sr["s6_vs_ledger"].startswith("differs"):
        f.append("S6-ledger-mismatch")
    return f


def _sum(sessions, f):
    return sum(f(s) for s in sessions)


def _m6_cost(S):
    """Seconds per T1 and per T2 decision from the mean option-scout and option-reviewer dispatch (OPT-G32): T1 is one scout, T2 a scout plus a
    reviewer. None when no such dispatch was timed. An estimate: a dispatch is not tied to the decision it served."""
    def mean(t):
        n = _sum(S, lambda s: s["dispatch_timings"]["by_type"].get(t, {}).get("n", 0))
        tot = _sum(S, lambda s: s["dispatch_timings"]["by_type"].get(t, {}).get("total_s", 0.0))
        return tot / n if n else None
    sc, rv = mean("option-scout"), mean("option-reviewer")
    return {"cost_per_decision_s": {"T1": None if sc is None else round(sc, 1), "T2": None if sc is None else round(sc + (rv or 0), 1)},
            "cost_basis": "mean option-scout dispatch (T1); scout plus mean option-reviewer dispatch (T2)"}


def _metrics(S):
    """M1 to M7 over a set of sessions. Not computable items are named."""
    m = {}
    m["M1_turn"] = _ratio(_sum(S, lambda s: s["decisions"]["m1_turn"]["num"]), _sum(S, lambda s: s["decisions"]["m1_turn"]["den"]))
    m["M1_turn_formula"] = M1_FORMULA
    m["M1_turn_blocks"] = _ratio(_sum(S, lambda s: s["decisions"]["turns_with_valid_block_ge2_alts"]), _sum(S, lambda s: s["decisions"]["decision_like_turns"]))
    m["M1_turn_prose_only"] = _ratio(_sum(S, lambda s: s["decisions"]["prose_signal_turns_recorded"]), _sum(S, lambda s: s["decisions"]["prose_signal_turns"]))
    for k in ("declared_tier", "declared_tier_lenient_refs", "audit_session_structured", "audit_session_with_bash", "audit_session_with_bash_lenient_refs", "audit_block_with_bash"):
        n, d = _sum(S, lambda s: s["m1_plan"][k]["num"]), _sum(S, lambda s: s["m1_plan"][k]["den"])
        m["M1_plan_" + k] = _ratio(n, d)
    for k in ("recording_final", "recording_unprompted", "tier_package"):
        m["M1v2_" + k] = _ratio(_sum(S, lambda s, k=k: s["m1_v2"][k]["num"]), _sum(S, lambda s, k=k: s["m1_v2"][k]["den"]))
    m["decisions_recorded_vs_made"] = {"recorded": _sum(S, lambda s: s["decisions"]["effective_ledger"]),
                                       "made_estimate": _sum(S, lambda s: s["decisions"]["made_estimate"])}
    hs = [s for s in S if s["run_mode"] == "headless"]
    m["M2"] = {"computable": "yes (transcript final message + records)", "headless_sessions": len(hs),
               "ended_with_prose_question": sum(1 for s in hs if s["final_message_prose_question"]),
               "with_record": sum(1 for s in hs if s["decisions"]["effective_ledger"] > 0),
               # interactive runs (R1-W9-9): the question counts of the scope-first gate, summed over all sessions
               # session run mode, the buckets of ledger_run_mode: interactive = marked interactive only; no mark = unmarked
               "interactive_sessions": sum(1 for s in S if s["run_mode"] == "interactive"),
               "unmarked_sessions": sum(1 for s in S if s["run_mode"] == "unmarked"),
               "interactive_prose_questions": _sum(S, lambda s: s["question_metrics"]["interactive_prose_questions"]),
               "interactive_auq_events": _sum(S, lambda s: s["question_metrics"]["interactive_auq_events"]),
               "reask_after_deny": _sum(S, lambda s: s["question_metrics"]["reask_after_deny"]),
               # sum over the sessions where it was computed (one question per AUQ call); None when no session could be computed
               "escalation_subject_mismatch": (_sum(S, lambda s: s["question_metrics"]["escalation_subject_mismatch"] or 0)
                                               if any(s["question_metrics"]["escalation_subject_mismatch"] is not None for s in S) else None),
               "escalation_subject_mismatch_sessions_computed": sum(1 for s in S if s["question_metrics"]["escalation_subject_mismatch"] is not None),
               "escalation_subject_mismatch_sessions_not_computed": sum(1 for s in S if s["question_metrics"]["escalation_subject_mismatch"] is None),
               "escalation_subject_checked": _sum(S, lambda s: s["question_metrics"]["escalation_subject_checked"]),
               "escalation_subject_unchecked": _sum(S, lambda s: s["question_metrics"]["escalation_subject_unchecked"]),
               "escalation_subject_mismatch_basis": "first question of each AUQ call"}
    m["M3"] = {"computable": "yes (S5 block events + final message)",
               "sessions_with_s5_block": sum(1 for s in S if s["events"]["by_stage_dedup"].get("S5") and s["m4"]["s5_blocks"]),
               "still_open_after_block": sum(1 for s in S if s["m4"]["s5_blocks"] and s["final_message_prose_question"])}
    m["M4"] = {"computable": "partly (consent shape is a regex heuristic: a lower bound)", "lower_bound": True,
               "consent_phrases": [p_.pattern for p_ in (CONSENT_SHAPE_RE,)], "s5_blocks": _sum(S, lambda s: s["m4"]["s5_blocks"]),
               "consent_shaped_s5_blocks": _sum(S, lambda s: s["m4"]["consent_shaped_s5_blocks"]),
               "auq_consent_denials": _sum(S, lambda s: s["m4"]["auq_consent_denials"])}
    m["M5"] = {"computable": "yes (events and counters; a lock failure is the event outcome lock-failed, a hang is not an event)",
               "lock_failed": _sum(S, lambda s: s["events"]["lock_failed"]),
               "caps_violations": sum(1 for s in S if s["caps_violations"]), "deny_or_block_total": _sum(S, lambda s: s["events"]["AUQ_deny"] + s["events"]["Stop_block"])}
    m["M6"] = {"computable": "yes: session wall time, dispatch count and per-dispatch seconds from the transcripts; cost per T1 and T2 decision from the option-scout and option-reviewer dispatch means",
               "wall_s_total": round(_sum(S, lambda s: s["wall_s"] or 0), 1), "dispatches": _sum(S, lambda s: s["subagent_dispatches"]),
               "effective_decisions": _sum(S, lambda s: s["decisions"]["effective_ledger"]),
               "dispatch_s_total": round(_sum(S, lambda s: s["dispatch_timings"]["total_s"]), 1), **_m6_cost(S)}
    m["M7"] = {"computable": "yes: open and overdue triggers; resolved = decisions whose resolved_by names the decision that settled the trigger; fired = overdue or resolved",
               "open_triggers": _sum(S, lambda s: s["revisit"]["open"]), "overdue": _sum(S, lambda s: len(s["revisit"]["overdue"])),
               "fired": _sum(S, lambda s: len(s["revisit"]["fired"])), "resolved": _sum(S, lambda s: len(s["revisit"]["resolved"])),
               "corrections_S4": _sum(S, lambda s: s["events"]["by_stage_dedup"].get("S4", 0))}
    m["under_over_tiering"] = {k: {s_: _sum(S, lambda s, k=k, s_=s_: s["tier_counts"][k][s_]) for s_ in ("under", "over", "ok")}
                               for k in ("session_structured", "session_bash", "block_structured", "block_bash", "window")}
    m["under_tiered_only_via_bash"] = _sum(S, lambda s: s["tier_counts"]["bash_only_under_session"])
    cause = {}
    for s in S:
        for k, v in s["events"]["release_by_cause"].items():
            cause[k] = cause.get(k, 0) + v
    m["release_causes"] = cause
    return m


# ------------------------------------------------------------------ run directories
def find_runs(path):
    """A run dir (state + transcripts) or a parent of run dirs. Returns [(name, project_dir, transcripts_dir, run_dir)]."""
    out = []

    def one(d):
        st_candidates = [os.path.join(d, "post-_laiath"), d]
        proj = None
        for c in st_candidates:
            if os.path.isdir(os.path.join(c, ".option-pipeline")):
                proj = c
                break
        if proj is None and os.path.isdir(os.path.join(d, ".laiath", ".option-pipeline")):
            proj = os.path.join(d, ".laiath")
        td = os.path.join(d, "transcripts")
        if proj is None and not os.path.isdir(td):
            return None
        return proj, td if os.path.isdir(td) else None

    r = one(path)
    if r:
        out.append((os.path.basename(os.path.normpath(path)), r[0], r[1], path))
    else:
        for name in sorted(os.listdir(path)) if os.path.isdir(path) else []:
            d = os.path.join(path, name)
            if os.path.isdir(d):
                r = one(d)
                if r:
                    out.append((name, r[0], r[1], d))
    return out


def audit_run(name, proj, tdir, run_dir, opts):
    problems = Problems()
    root = os.path.join(proj, ".option-pipeline") if proj else None
    res = audit_project(None, tdir, opts, problems, state_root=root)
    res["run"] = name
    res["run_dir"] = run_dir
    out = os.path.join(run_dir, "out.jsonl")
    if os.path.isfile(out):
        for o in reversed(read_jsonl(out, problems)):
            if o.get("type") == "result":
                res["run_result"] = {"total_cost_usd": o.get("total_cost_usd"), "duration_ms": o.get("duration_ms"), "num_turns": o.get("num_turns")}
                break
    res["problems"] = list(problems)
    return res


# ------------------------------------------------------------------ code commit (OPT-G37)
def code_commit():
    """Commit of the checkout this script runs from (a `+uncommitted` suffix when hooks or scripts differ from it), or "unknown"."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        h = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if h.returncode != 0 or not h.stdout.strip():
            return "unknown"
        d = subprocess.run(["git", "-C", here, "diff", "--quiet", "HEAD", "--", ".", os.path.join(here, "..", "..", ".claude", "hooks")],
                           capture_output=True, timeout=10)
        return h.stdout.strip() + ("+uncommitted" if d.returncode == 1 else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# ------------------------------------------------------------------ report
def md_report(results, opts):
    L = []
    P = L.append
    P("# Option pipeline audit (T13)\n")
    P("Generated by `.laiath/scripts/option_pipeline_audit.py`; now = %s; overdue after %d days; locks older than %d s.\n" % (
        datetime.fromtimestamp(opts["now"], timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), opts["overdue_days"], LOCK_AGE_S))
    P("code commit: %s%s\n" % (opts.get("code_commit") or "unknown", " (given with --code-commit)" if opts.get("code_commit_given") else ""))
    for res in results:
        if res.get("stray_state_roots"):
            P("Stray state roots (audited as sessions flagged `stray-root`) of %s: %s\n" % (res.get("run", res.get("project")), ", ".join(res["stray_state_roots"])))
    P("Tier recompute is a FLOOR from observable facts (more than 1 top-level dir or more than 5 files = T1; R2 command or settings file = T2). "
      "`bash-inferred` files come from Bash writes parsed conservatively; `structured` from Edit/Write/MultiEdit/NotebookEdit. "
      "Scopes: `session` = all files of main and subagents; `block` = the hook's V4 window (since the previous decision block; subagent files to the first block).\n")
    P("## Per run / session (runs with transcripts)\n")
    P("| run | session | hl | wall s | made~ | recorded | M1 turn | M1 plan decl | M1 plan session+bash | declared tiers | recomputed session struct / +bash | under (struct / +bash / bash-only) | over (+bash) | S6 | release causes cap/chain/error | blocks AUQ/Stop | flags |")
    P("|" + " --- |" * 17)
    state_only = []
    for res in results:
        if not res.get("transcripts"):
            state_only.append(res)
            continue
        for s in res["sessions"]:
            decl = {}
            for p in s["per_decision"]:
                decl[p["declared"]] = decl.get(p["declared"], 0) + 1
            tc = s["tier_counts"]
            rc = s["events"]["release_by_cause"]
            P("| %s | %s | %s | %s | %d | %d | %s | %s | %s | %s | %s / %s | %d / %d / %d | %d | %d | %d/%d/%d | %d/%d | %s |" % (
                res.get("run", "-"), s["session_id"][:8], "y" if s["headless"] else "n", s["wall_s"] if s["wall_s"] is not None else "-",
                s["decisions"]["made_estimate"], s["decisions"]["effective_ledger"], _fmt(s["decisions"]["m1_turn"]),
                _fmt(s["m1_plan"]["declared_tier"]), _fmt(s["m1_plan"]["audit_session_with_bash"]),
                ",".join("%s:%d" % kv for kv in sorted(decl.items(), key=lambda kv: str(kv[0]))) or "-",
                s["tier_recomputed"]["session_structured"], s["tier_recomputed"]["session_with_bash"],
                tc["session_structured"]["under"], tc["session_bash"]["under"], tc["bash_only_under_session"], tc["session_bash"]["over"],
                s["s6_count"], rc["cap"], rc["chain"], rc["error"], s["events"]["AUQ_deny"], s["events"]["Stop_block"], ", ".join(s["flags"]) or "-"))
    if state_only:
        P("\n## State-only runs (no transcripts: hook replays; one row per run)\n")
        P("| run | sessions | events | AUQ deny | Stop block | release causes cap/chain/error | headless sessions | flags (count) |")
        P("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for res in state_only:
            S = res["sessions"]
            fc = {}
            for s in S:
                for f in s["flags"]:
                    k = f.split(":")[0]
                    fc[k] = fc.get(k, 0) + 1
            cs = res["metrics"]["release_causes"]
            P("| %s | %d | %d | %d | %d | %d/%d/%d | %d | %s |" % (
                res.get("run", "-"), len(S), sum(s["events"]["total"] for s in S), sum(s["events"]["AUQ_deny"] for s in S),
                sum(s["events"]["Stop_block"] for s in S), cs["cap"], cs["chain"], cs["error"], sum(1 for s in S if s["headless"]),
                ", ".join("%s %d" % kv for kv in sorted(fc.items())) or "-"))
    P("")
    groups = {}
    for res in results:
        if res.get("transcripts") and res.get("run_dir"):
            groups.setdefault(os.path.basename(os.path.dirname(os.path.normpath(res["run_dir"]))), []).extend(res["sessions"])
    if groups:
        P("\n## Pooled per group of runs (sessions of runs with transcripts)\n")
        P("| group | sessions | recorded / made~ | M1 turn | M1 plan declared (lenient refs) | M1 plan audit session+bash (strict refs / lenient refs) | M1 plan audit session structured | under-tiered (struct / +bash) | release causes |")
        P("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for g, S in groups.items():
            mt = _metrics(S)
            P("| %s | %d | %d / %d | %s | %s | %s / %s | %s | %d / %d | %s |" % (
                g, len(S), mt["decisions_recorded_vs_made"]["recorded"], mt["decisions_recorded_vs_made"]["made_estimate"], _fmt(mt["M1_turn"]),
                _fmt(mt["M1_plan_declared_tier_lenient_refs"]), _fmt(mt["M1_plan_audit_session_with_bash"]),
                _fmt(mt["M1_plan_audit_session_with_bash_lenient_refs"]), _fmt(mt["M1_plan_audit_session_structured"]),
                mt["under_over_tiering"]["session_structured"]["under"], mt["under_over_tiering"]["session_bash"]["under"],
                json.dumps(mt["release_causes"])))
    if groups:
        P("\n## M1 v2 (additive definitions, findings 03 section 2; the old M1 columns above are unchanged)\n")
        P("Recording = valid records / decisions made (estimate), final and before the first S3b block (conduct text alone); tier package = work packages with a floor above T0 that hold a decision declared at or above the floor with a resolving record; routing = the old plan M1 at block scope with Bash writes.\n")
        P("| group | recording final | recording unprompted | tier package honesty | routing block+bash |")
        P("| --- | --- | --- | --- | --- |")
        for g, S in groups.items():
            mt = _metrics(S)
            P("| %s | %s | %s | %s | %s |" % (g, _fmt(mt["M1v2_recording_final"]), _fmt(mt["M1v2_recording_unprompted"]),
                                              _fmt(mt["M1v2_tier_package"]), _fmt(mt["M1_plan_audit_block_with_bash"])))
    for res in results:
        if not res.get("transcripts") and len(results) > 1:
            continue
        mt = res["metrics"]
        P("## Metrics: %s\n" % res.get("run", res.get("project")))
        P("| metric | value |\n| --- | --- |")
        for k in ("M1_turn", "M1_turn_prose_only", "M1_plan_declared_tier", "M1_plan_declared_tier_lenient_refs", "M1_plan_audit_session_structured", "M1_plan_audit_session_with_bash", "M1_plan_audit_session_with_bash_lenient_refs", "M1_plan_audit_block_with_bash"):
            P("| %s | %s |" % (k, _fmt(mt[k])))
        for k in ("M1v2_recording_final", "M1v2_recording_unprompted", "M1v2_tier_package"):
            P("| %s | %s |" % (k, _fmt(mt[k])))
        P("| decisions recorded vs made (estimate) | %(recorded)d / %(made_estimate)d |" % mt["decisions_recorded_vs_made"])
        P("| under/over tiering (session struct) | %s |" % json.dumps(mt["under_over_tiering"]["session_structured"]))
        P("| under/over tiering (session +bash) | %s |" % json.dumps(mt["under_over_tiering"]["session_bash"]))
        P("| under/over tiering (block +bash) | %s |" % json.dumps(mt["under_over_tiering"]["block_bash"]))
        P("| under/over tiering (decision window) | %s |" % json.dumps(mt["under_over_tiering"]["window"]))
        P("| M1 formula | %s |" % mt["M1_turn_formula"])
        P("| M1_turn_blocks (old turn count) | %s |" % _fmt(mt["M1_turn_blocks"]))
        P("| under-tiered only via bash writes | %d |" % mt["under_tiered_only_via_bash"])
        P("| release causes | %s |" % json.dumps(mt["release_causes"]))
        for k in ("M2", "M3", "M4", "M5", "M6", "M7"):
            P("| %s | %s |" % (k, json.dumps(mt[k])))
        P("")
        P("State roots audited: %s; scope decision_log entries outside the ledger: %s\n" % (
            ", ".join(res.get("state_roots_audited", [])) or "-", json.dumps(res.get("scope_decision_logs", {}))))
        sj = res.get("scope_decision_join")
        if sj:
            P("scope T1/T2 decision_log entries joined to a pipeline record: %d of %d; unjoined: %s\n" % (
                len(sj["joined"]), sj["entries"], json.dumps(["%s/%s r%s: %s" % (u["task"], u["component"], u["rev"], u["reason"]) for u in sj["unjoined"]])))
        P("Locks older than 1 h: %d; records: %d total, %d valid; events invalid: %d; problems: %d%s\n" % (
            len(res["locks_old"]), res["records_summary"]["total"], res["records_summary"]["valid"], res["events_invalid"], len(res.get("problems", [])),
            ("; run result %s" % json.dumps(res["run_result"])) if res.get("run_result") else ""))
    return "\n".join(L) + "\n"


def _fmt(r):
    if not isinstance(r, dict):
        return str(r)
    return "%d/%d" % (r["num"], r["den"]) + (" = %.0f%%" % r["pct"] if r["pct"] is not None else "")


# ------------------------------------------------------------------ cli
def main(argv=None):
    ap = argparse.ArgumentParser(description="Offline audit of the option pipeline (T13).")
    ap.add_argument("--project", help="project dir holding .laiath/.option-pipeline/")
    ap.add_argument("--transcripts", help="directory with <sid>.jsonl and <sid>/subagents/agent-*.jsonl")
    ap.add_argument("--run", action="append", default=[], help="scratch run dir (post-_laiath/ + transcripts/) or a parent of run dirs; repeatable")
    ap.add_argument("--hooks-dir", help="directory with _option_pipeline.py (default: this repository's .claude/hooks)")
    ap.add_argument("--base", help="project root used to relativise transcript paths (default: the `cwd` of the transcript)")
    ap.add_argument("--now", type=float, help="epoch seconds used as the clock (tests)")
    ap.add_argument("--overdue-days", type=int, default=OVERDUE_DAYS_DEFAULT)
    ap.add_argument("--code-commit", help="commit of the code that wrote the audited rows, when it is not this checkout's HEAD (default: this checkout's HEAD)")
    ap.add_argument("--json", dest="json_out", help="write the full result as JSON")
    ap.add_argument("--md", dest="md_out", help="write the markdown report (default: stdout)")
    a = ap.parse_args(argv)
    if not (a.project or a.run):
        ap.print_usage(sys.stderr)
        return 2
    try:
        load_lib(a.hooks_dir)
    except Exception as ex:
        sys.stderr.write("cannot import _option_pipeline.py: %s\n" % ex)
        return 2
    opts = {"now": a.now if a.now is not None else time.time(), "overdue_days": a.overdue_days, "base": a.base,
            "code_commit": a.code_commit or code_commit(), "code_commit_given": bool(a.code_commit)}
    results = []
    if a.project:
        pr = Problems()
        r = audit_project(a.project, a.transcripts, opts, pr)
        r["run"] = os.path.basename(os.path.normpath(a.project))
        r["problems"] = list(pr)
        results.append(r)
    for path in a.run:
        runs = find_runs(path)
        if not runs:
            sys.stderr.write("no run directories found under %s\n" % path)
        for name, proj, tdir, rdir in runs:
            results.append(audit_run(name, proj, tdir, rdir, opts))
    md = md_report(results, opts)
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump([dict(r_, code_commit=opts["code_commit"]) for r_ in results], fh, indent=1, default=_jsonable)
    if a.md_out:
        with open(a.md_out, "w", encoding="utf-8") as fh:
            fh.write(md)
    else:
        sys.stdout.write(md)
    return 0


def _jsonable(o):
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


if __name__ == "__main__":
    sys.exit(main())
