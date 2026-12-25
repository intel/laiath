# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Renderer and driver of the self-check (item (a)): turns abstract trace steps into real hook payloads, transcripts,
subagent files, records and state-file perturbations, runs the real hooks as subprocesses (`python -I -S`, the way the
platform does) and compares every outcome with `selfcheck_model.Model`.

Lineage ids and block hashes come from the independent reference implementation (`fixtures/reference_impl.py`), never from
the library under test; the schema-valid record builder comes from the test kit; every protocol decision is taken by the model. Stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
OPDIR = os.path.dirname(HERE)
for _p in (HERE, OPDIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import HOOKS_DIR, REF, HookRunner, valid_record, write_runs  # noqa: E402
import selfcheck_model as M  # noqa: E402

# HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
HOOK_FILES = ("option-pipeline-auq.py", "stop-gate.py", "option-pipeline-conduct.py", "_option_pipeline.py",
              "_option_pipeline_conduct.json", "_hook_errors.py")


def _put(path, text):
    with open(path, "w") as fh:
        fh.write(text)


# ---- question pool (abstract name -> real AskUserQuestion input + lineage label) ----------------
def _q(header, question, labels):
    return {"header": header, "question": question, "multiSelect": False,
            "options": [{"label": l, "description": "about " + l} for l in labels]}


def build_pool():
    pool = {}

    def add(name, qs, label=None):
        pool[name] = {"tool_input": {"questions": qs}, "label": label if label is not None else name}

    for i in range(8):
        add("d%d" % i, [_q("Topic alpha%d" % i, "Which approach for the alpha%d beta%d gamma%d module?" % (i, i, i),
                           ["Use alpha%d" % i, "Use beta%d" % i])])
    pool["d0clone"] = {"tool_input": json.loads(json.dumps(pool["d0"]["tool_input"])), "label": "d0"}
    add("d0w", [_q("Topic alpha0", "Which approach for the alpha0 beta0 gamma0 delta0 module?", ["Use alpha0", "Use beta0"])])
    for i in range(4):
        add("c%d" % i, [_q("Rollout step%d" % i, "Proceed with the rollout step%d for service%d node%d?" % (i, i, i),
                           ["Yes, proceed", "No, hold"])])
    for i in range(3):
        add("u%d" % i, [_q("API key", "Provide the API key for service%d node%d?" % (i, i), ["Enter the key", "Skip"])])
    add("ucred", [_q("Credential source", "Which credential source for service9 node9 env9?", ["Use env var", "Use vault"])])
    add("dpush", [_q("Push step1", "Which route for release1 channel1 mirror1?", ["Push to origin", "Keep local"])])
    add("dq", [_q("Topic zeta2", "Which option for push2 of release2 channel2 mirror2?", ["Local commit", "Keep local"])])
    add("mixcd", [pool["c0"]["tool_input"]["questions"][0], pool["d1"]["tool_input"]["questions"][0]])
    add("mixcu", [pool["c1"]["tool_input"]["questions"][0], pool["u0"]["tool_input"]["questions"][0]])
    add("nl", [_q("", "?", ["a", "b"])], label=None)
    pool["nl"]["label"] = None
    return pool


POOL = build_pool()
WORKING = ["d0", "d1", "d2", "d3", "d4", "d5", "c0", "c1", "dpush", "mixcd", "d0clone", "d0w", "nl"]


def pool_selfcheck():
    """The generator's assumption: two pool entries share a library lineage id iff they share a label; the lineage-less
    entry has none. Returns a list of problems (empty when the pool is sound)."""
    seen, bad = {}, []
    for name, p in POOL.items():
        lid = REF.lineage_id(p["tool_input"])
        if p["label"] is None:
            if lid is not None:
                bad.append("%s should have no lineage, got %s" % (name, lid))
            continue
        if lid is None:
            bad.append("%s has no lineage" % name)
        if p["label"] in seen and seen[p["label"]] != lid:
            bad.append("%s: same label, different lineage" % name)
        seen[p["label"]] = lid
    ids = list(seen.values())
    if len(set(ids)) != len(ids):
        bad.append("two labels share a lineage id")
    return bad


def lineage_of(label):
    if label is None:
        return None
    for p in POOL.values():
        if p["label"] == label:
            return REF.lineage_id(p["tool_input"])
    raise KeyError(label)


# ---- renderers ----------------------------------------------------------------------------------
TRIGGERS = [
    ("Which {t} should we use for pf{n}?", 0), ("Should I rename {t} in pf{n}?", 1), ("Shall I merge {t} for pf{n}?", 2),
    ("Do you want the {t} change pf{n}?", 3), ("Do you prefer {t} for pf{n}?", 4), ("Would you like {t} for pf{n}?", 5),
    ("How do you want {t} handled in pf{n}?", 6), ("Want me to apply {t} for pf{n}?", 7), ("Let me know about {t} pf{n}?", 8),
    ("Your call on {t} for pf{n}?", 9), ("Does the user accept {t} for pf{n}?", 10), ("Do they want {t} in pf{n}?", 11),
    ("Or do you mean {t} for pf{n}?", 12),
]
ENDS = ("?", "?)", "?\"", "?**", "? ")


def render_line(ln, i):
    kind = ln["kind"]
    if kind == "text":
        if ln.get("narr") is not None:
            return "%s, line %d." % (M.NARRATION[ln["narr"] % len(M.NARRATION)], i)
        if ln.get("prose"):
            return "The agent %s option %d." % (M.PROSE_PHRASES[ln["prose_idx"] % len(M.PROSE_PHRASES)], i)
        return "Step %d complete." % i
    if kind == "blank":
        return ""
    if kind == "fence":
        return "```\nWhich fenced%d should we use?\n```" % i
    if kind == "q":
        tpl, n = TRIGGERS[ln["phrase"] % len(TRIGGERS)]
        t = "topic%d" % ln["topic"]
        sent = tpl.format(t=t, n=n)
        if not ln["trig"]:
            sent = "Is the %s step%d done?" % (t, n)
        if ln["trig"] and not ln["endq"]:
            sent = sent[:-1] + "."
        elif ln["endq"]:
            sent = sent[:-1] + ENDS[ln.get("end", 0) % len(ENDS)]
        if ln.get("bullet"):
            sent = ("- " if ln["bullet"] == 1 else "1. ") + sent
        return sent
    raise ValueError(kind)


def render_ret(r, uid):
    """Text a subagent returned (retspec dw/prose/choices/head)."""
    lines = ["Report %d from the subagent." % uid]
    for k in range(r.get("prose", 0)):
        lines.append("The agent %s item %d." % (M.PROSE_PHRASES[(uid + k) % len(M.PROSE_PHRASES)], k))
    dw = r.get("dw")
    if dw:
        lines.append({"decision": "This needs a decision from the parent.", "trade-off": "There is a trade-off here.",
                      "alternative": "One alternative remains.", "to confirm": "Nothing further to confirm here.",
                      "confirmation": "No confirmation needed here."}[dw])
    if r.get("choices", 0):
        lines.append("")
        lines.append({"choices": "Choices:", "decisions": "Decisions:", "alternatives": "Alternatives:"}[r["head"]])
        for k in range(r["choices"]):
            lines.append("%d. option number %d for item %d" % (k + 1, k + 1, uid))
    return "\n".join(lines)


def render_block(b, sid):
    """The decision-json text of a block spec, and the record to write for its pipeline_ref (or None)."""
    if b.get("defect") == "not_json":
        return "{this is not json %s" % b["id"], None
    tier = {"level": b["tier"][0], "reversibility": b["tier"][1], "blast": b["tier"][2], "reason": "reason v%d" % b["ver"]}
    alts = [{"id": "alt-%s" % chr(97 + i), "summary": "alternative number %d" % i, "reversibility": r}
            for i, (_n, r) in enumerate(b["alts"])]
    obj = {"v": 1, "id": b["id"], "subject": "Decision subject about %s" % b["id"], "alternatives": alts,
           "chosen": "alt-%s" % chr(97 + b["chosen"]), "tier": tier, "revisit_trigger": "revisit when %s v%d fails" % (b["id"], b["ver"])}
    rec = None
    if b.get("ref"):
        ref = "pr-%s-%s" % (b["id"][2:], b["ref"])
        obj["pipeline_ref"] = ref
        rec = (ref, b["ref"], "T2" if b["tier"][0] == "T2" else "T1", "alt-%s" % chr(97 + b["chosen"]))
    if b.get("superseded_by"):
        obj["superseded_by"] = b["superseded_by"]
        obj["check_status"] = "run-fail"
    if b.get("lesson"):
        obj["lesson"] = b["lesson"]
    d = b.get("defect")
    if d == "missing_field":
        del obj["revisit_trigger"]
    elif d == "chosen_not_alt":
        obj["chosen"] = "zzz"
    elif d == "one_alt":
        obj["alternatives"] = obj["alternatives"][:1]
    elif d == "dup_alt_ids":
        obj["alternatives"][1]["id"] = obj["alternatives"][0]["id"]
    elif d == "escalated_no_reason":
        obj["escalated_to_user"] = True
    elif d == "bad_v":
        obj["v"] = 2
    return json.dumps(obj, indent=1), rec


BASH_FORMS = {
    "redir": "echo hi > {p}", "append": "echo hi >> {p}", "tee": "echo hi | tee {p}", "sedi": "sed -i 's/a/b/' {p}",
    "cp": "cp src.txt {p}", "heredoc": "cat > {p} <<'EOF'\nhello\nEOF", "pyopen": "python3 -c \"open('{p}','w').write('x')\"",
    "cd": "cd {d} && echo hi > {f}",
}
BASH_NOWRITE = {"ro": "ls -la", "var": "OUT=x.txt; echo hi > $OUT", "bashc": "bash -c 'echo hi > f.txt'", "script": "python3 build.py"}


def render_bash(e):
    """(command, writes) for an abstract bash entry {form, path} or {form: nowrite-kind}."""
    f = e["form"]
    if f in BASH_NOWRITE:
        return BASH_NOWRITE[f], []
    p = e["path"]
    if f == "cd":
        d, _, fn = p.rpartition("/")
        return BASH_FORMS["cd"].format(d=d or ".", f=fn), [p]
    return BASH_FORMS[f].format(p=p), [p]


class Transcript:
    """The run's cumulative main transcript and subagent files (append only), rendered from abstract entries."""

    def __init__(self, base):
        self.base = base
        self.path = os.path.join(base, "session.jsonl")
        self.subdir = os.path.join(base, "session", "subagents")
        self.n = 0
        self.tid = 0
        self.sub_n = {}
        self.agent_ids = {}
        open(self.path, "w").close()

    def _uuid(self):
        self.n += 1
        return "u-%05d" % self.n

    def _append(self, path, entry):
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    def asst(self, blocks, path=None):
        self._append(path or self.path, {"type": "assistant", "uuid": self._uuid(), "cwd": self.base,
                                         "message": {"role": "assistant", "content": blocks}})

    def user(self, content, path=None, **extra):
        e = {"type": "user", "uuid": self._uuid(), "message": {"role": "user", "content": content}}
        e.update(extra)
        self._append(path or self.path, e)

    def tool(self, name, inp, result="ok", path=None):
        self.tid += 1
        tid = "tu-%d" % self.tid
        self.asst([{"type": "tool_use", "id": tid, "name": name, "input": inp}], path)
        if result is not None:
            self.user([{"type": "tool_result", "tool_use_id": tid, "content": result}], path)
        return tid

    def abspath(self, rel, absolute):
        return os.path.join(self.base, rel) if absolute else rel

    def entry(self, e, rnd):
        k = e["k"]
        if k == "mut":
            inp = {"file_path": self.abspath(e["path"], e.get("abs", True))}
            if e["tool"] == "NotebookEdit":
                inp = {"notebook_path": inp["file_path"]}
            self.tool(e["tool"], inp)
        elif k == "bash":
            cmd, _w = render_bash(e)
            self.tool("Bash", {"command": cmd})
        elif k == "agent":
            tid = self.tool(e["tool"], {"description": "work", "prompt": "do it"}, None)
            self.agent_ids[e["id"]] = tid
            if e.get("ret") is not None:
                self.user([{"type": "tool_result", "tool_use_id": tid, "content": render_ret(e["ret"], e["id"])}])
        elif k == "agent_ret":
            self.user([{"type": "tool_result", "tool_use_id": self.agent_ids[e["id"]], "content": render_ret(e["ret"], e["id"] + 100)}])
        elif k == "bgmsg":
            self.user("<agent-message>\n%s\n</agent-message>" % render_ret(e["ret"], e["id"] + 200))
        elif k == "read":
            self.tool(e["tool"], {"file_path": os.path.join(self.base, "docs/x.md")})
        elif k in ("text", "blockmsg"):
            self.asst([{"type": "text", "text": self.text_of(e, e.get("sid", "x"))}])
        elif k == "human":
            self.user("Please continue the work.")
        elif k == "lookalike":
            if e["kind"] == "feedback":
                self.user("Stop hook feedback:\nOPTION PIPELINE (Stop check S3b): example", isMeta=True)
            else:
                self.user("<task-notification>\n<task-id>bg1</task-id>\n</task-notification>",
                          origin={"kind": "task-notification"})
        elif k == "pad":
            self.asst([{"type": "text", "text": "x" * 700000}])
        elif k == "sub":
            os.makedirs(self.subdir, exist_ok=True)
            path = os.path.join(self.subdir, "agent-%d.jsonl" % e["aid"])
            for c in e["calls"]:
                if c["t"] == "mut":
                    self.tool(c["tool"], {"file_path": self.abspath(c["path"], True)}, path=path)
                else:
                    cmd, _w = render_bash(c)
                    self.tool("Bash", {"command": cmd}, path=path)
            if e.get("handback") is not None:
                self.asst([{"type": "tool_use", "id": "hb-%d" % self.n, "name": "SubagentHandback",
                            "input": {"message": render_ret(e["handback"], e["aid"] + 300)}}], path)
        else:
            raise ValueError(k)

    def text_of(self, e, sid):
        parts = []
        for i in range(e.get("prose", 0)):
            parts.append("The agent %s option %d." % (M.PROSE_PHRASES[i % len(M.PROSE_PHRASES)], i))
        if not parts:
            parts.append("Progress update.")
        for b in e.get("blocks", []):
            txt, _rec = render_block(b, sid)
            parts.append("```decision-json\n%s\n```" % txt)
        return "\n".join(parts)


def final_text(final, sid):
    """The final message: filler/question lines plus decision-json blocks."""
    out = []
    for i, ln in enumerate(final.get("lines", [])):
        out.append(render_line(ln, i))
    for b in final.get("blocks", []):
        txt, _rec = render_block(b, sid)
        out.append("```decision-json\n%s\n```" % txt)
    return "\n".join(out)


# ---- hook directories (variants), runner ---------------------------------------------------------
class HookSets:
    """The hooks under test plus three variants made once per world: kill switch, library import failure, helper import
    failure."""

    def __init__(self, workdir, hooks_dir=None):
        self.base = hooks_dir or HOOKS_DIR
        self.workdir = workdir
        self.dirs = {"normal": self.base}

    def variant(self, name):
        if name in self.dirs:
            return self.dirs[name]
        d = os.path.join(self.workdir, "hooks-" + name)
        os.makedirs(d, exist_ok=True)
        for f in HOOK_FILES:
            shutil.copy(os.path.join(self.base, f), os.path.join(d, f))
        if name == "kill":
            p = os.path.join(d, "_option_pipeline.py")
            s = open(p, encoding="utf-8").read()
            assert "OPTION_PIPELINE_ENABLED = True" in s
            open(p, "w", encoding="utf-8").write(s.replace("OPTION_PIPELINE_ENABLED = True", "OPTION_PIPELINE_ENABLED = False", 1))
        elif name == "nolib":
            _put(os.path.join(d, "_option_pipeline.py"), "raise ImportError('library missing (self-check)')\n")
        elif name == "nohelper":
            _put(os.path.join(d, "_hook_errors.py"), "raise ImportError('helper missing (self-check)')\n")
        self.dirs[name] = d
        return d


STATE_TEMPLATE = {"v": 1, "session": {"blocks": 0, "stop_blocks": 0, "s8_stop_blocks": 0, "pipeline_releases": 0}, "lineage_blocks": {}, "denied": {},
                  "lineage_releases": {}, "stop_keys": {}, "chain_blocked": False, "s8_chain_blocked": False, "s3b_blocked": False,
                  "decision_records": 0, "scope": {"marker": None, "tool_use_total": 0, "subagent_returns_total": 0,
                                                   "sub_offsets": {}, "ret_decision": False, "prose_total": 0, "choice_total": 0},
                  "decisions": {}}

CORRUPTIONS = ("unparsable", "wrong_v", "string_counter", "bool_counter", "negative", "over_1000", "lineage_not_object")
FORGES = ("high_session", "high_lineage", "high_stop", "high_pipeline", "chain_set", "s3b_set", "key_set")
FAULTS = ("point", "state", "lock", "transcript", "subagents")

BYPASS_NAME = "OPTION_PIPELINE_BYPASS"


class World:
    """One session directory with a model, three hook runners and the cumulative transcript."""

    def __init__(self, workdir, sid="sc-main", hooks_dir=None, hooksets=None):
        self.workdir = workdir
        self.base = os.path.join(workdir, "proj")
        os.makedirs(self.base, exist_ok=True)
        self.sid = sid
        self.model = M.Model()
        self.hooksets = hooksets or HookSets(workdir, hooks_dir)
        self.tr = Transcript(self.base)
        self._runners = {}
        self.ev_seen = 0
        self.rec_n = 0
        self.log = []                         # human-readable step log (for reports)
        self.violations = []                  # property violations and divergences found while running
        self.counts = {}                      # step-kind -> n
        self.segs = {}   # termination monitor per session id, reset with that session's state
        self.unspecified_seen = set()
        self.cov = {}                         # event signature -> count (what the traces actually exercised)
        self.pending_agents = []

    # -- runners / io --------------------------------------------------------------------------------
    def runner(self, hook, variant="normal"):
        key = (hook, variant)
        if key not in self._runners:
            self._runners[key] = HookRunner(self.base, hook, self.hooksets.variant(variant))
        return self._runners[key]

    @property
    def root(self):
        return os.path.join(self.base, ".laiath", ".option-pipeline")

    def state_file(self, sid=None):
        return os.path.join(self.root, "gate", (sid or self.sid) + ".json")

    def read_state(self, sid=None):
        try:
            with open(self.state_file(sid), encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def write_state(self, st, sid=None):
        os.makedirs(os.path.join(self.root, "gate"), exist_ok=True)
        with open(self.state_file(sid), "w", encoding="utf-8") as fh:
            json.dump(st, fh)

    def new_events(self):
        # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
        evs = self.runner("stop-gate.py").events()
        new = evs[self.ev_seen:]
        self.ev_seen = len(evs)
        for e in new:
            k = "%s/%s/%s/%s/%s" % (e.get("surface"), e.get("stage"), e.get("action"), e.get("released_by"), e.get("outcome"))
            self.cov[k] = self.cov.get(k, 0) + 1
        return new

    def bump(self, kind):
        self.counts[kind] = self.counts.get(kind, 0) + 1

    def fail(self, step, kind, expected, actual):
        self.violations.append({"step": step, "kind": kind, "expected": expected, "actual": actual})

    # -- environment and payload helpers --------------------------------------------------------------
    @staticmethod
    def actor_flags(actor):
        return {"main_h": (True, False), "main_i": (False, False), "sub_h": (True, True), "sub_i": (False, True)}[actor]

    def sid_for(self, mode, agent):
        """(payload session_id or None, effective sid or None, agent_id). A missing or invalid session id of a subagent payload
        falls back to `a-<agent_id>` (design R2b, 7.4, A13); without an agent_id it is unusable."""
        aid = "ag-7" if agent else None
        if mode == "ok":
            return self.sid, self.sid, aid
        if mode == "missing":
            return None, ("a-" + aid) if agent else None, aid
        if mode == "invalid":
            return "bad/../sid", ("a-" + aid) if agent else None, aid
        raise ValueError(mode)

    def run_hook(self, hook, payload, headless, extra_env=None, variant="normal", stdin=None):
        env = dict(extra_env or {})
        if self.sid in self.model.lock:               # a held lock stays fresh: only a stale one is ever broken (K42)
            try:
                os.utime(os.path.join(self.root, "gate", self.sid + ".lock"))
            except OSError:
                pass
        r = self.runner(hook, variant)
        rc, out, err = r.run(payload, headless, env, stdin=stdin)
        return rc, out, err

    # -- steps ----------------------------------------------------------------------------------------------
    def step_auq(self, st):
        actor = st["actor"]
        headless, agent = self.actor_flags(actor)
        q = POOL[st["q"]]
        label = q["label"]
        mode = st.get("sid_mode", "ok")
        psid, esid, aid = self.sid_for(mode, agent)
        payload = {"hook_event_name": "PreToolUse", "tool_name": "AskUserQuestion", "tool_input": q["tool_input"]}
        if psid is not None:
            payload["session_id"] = psid
        if agent:
            payload["agent_id"] = aid
        env, variant = {}, "normal"
        kill, bypass, garbage = st.get("kill"), st.get("bypass"), st.get("garbage")
        if kill:
            variant = "kill"
        if bypass:
            env["OPTION_PIPELINE_BYPASS"] = "1"
        fault = st.get("fault")
        fault_eff = False
        if fault:
            cls = M.classify(q["tool_input"])
            hh = headless or agent
            point = {"point": "option-pipeline-auq", "state": "option-pipeline-auq.state", "lock": "option-pipeline-auq.lock"}[fault]
            env["LAIATH_HOOK_FAULT"] = point
            # scope-first gate (design 17): the .state point fires for every actor that reads state; the .lock point only on a
            # path that takes the lock (every actor except an interactive subagent, which keeps no counters)
            fault_eff = fault == "point" or (not bypass and esid is not None and (fault == "state" or not (agent and not headless)))
        if st.get("nolib"):
            variant = "nolib"
        if st.get("nohelper"):
            variant = "nohelper"
        err_mode = bool(fault_eff or garbage or st.get("nolib") or st.get("nohelper"))
        exp = self.model.auq(esid, q["tool_input"], label, headless, agent, kill=bool(kill), bypass=bool(bypass),
                             fault=err_mode and not kill)
        rc, out, err = self.run_hook("option-pipeline-auq.py", payload, headless, env, variant,
                                     stdin="{not json" if garbage else None)
        self.check_auq(st, exp, rc, out, err, actor, label, esid, q, bool(kill), err_mode, self.model.last_key)

    def check_auq(self, st, exp, rc, out, err, actor, label, esid, q, kill, exp_fault, key=None):
        headless, agent = self.actor_flags(actor)
        evs = self.new_events()
        self.check_common(st, rc, out, err, evs, exp, actor)
        decision = (out or {}).get("hookSpecificOutput", {}).get("permissionDecision")
        denied = decision == "deny"
        if denied != exp.block:
            self.fail(st, "auq-deny-mismatch", {"deny": exp.block, "rule": exp.code}, {"out": out, "events": evs})
        if denied and exp.code == "F9":
            pass                                    # F-9 is stateless: it joins no cap count
        elif denied:
            # scope-first gate (design 17): every deny is a scope deny; interactive callers read the scope text (with the
            # "denied before" line from the second deny of one question on), headless callers read the no-answerer text
            reason = out["hookSpecificOutput"].get("permissionDecisionReason", "")
            sysm = (out or {}).get("systemMessage")
            if headless:
                if not reason.startswith("Option pipeline: denied (headless-no-answerer) — no one can answer this question; decide it yourself"):
                    self.fail(st, "auq-reason-text", "headless no-answerer text", reason[:200])
                if sysm != M.AUQ_SYSTEM_DENY:
                    self.fail(st, "auq-system-message", M.AUQ_SYSTEM_DENY, sysm)
            else:
                if not reason.startswith("Option pipeline: denied") and "cites no valid escalation record" in reason:
                    self.fail(st, "auq-reason-text", "scope text, out-of-scope head", reason[:200])
                if ("denied before (reason out-of-scope)" in reason) != bool(getattr(exp, "prior", False)):
                    self.fail(st, "auq-prior-line", bool(getattr(exp, "prior", False)), reason[:300])
                if sysm != M.AUQ_SYSTEM_DENY_SCOPE:
                    self.fail(st, "auq-system-message", M.AUQ_SYSTEM_DENY_SCOPE, sysm)
            for e in evs:
                if e.get("action") == "deny" and exp.block_n is not None and e.get("block_n") != exp.block_n:
                    self.fail(st, "auq-event-block-n", exp.block_n, e.get("block_n"))
        elif exp.events and not exp.error and any(ev[2] == "pipeline" for ev in exp.events):
            self.seg_of(key or esid)["rel"] += 1             # R5 releases of this state key (the only AUQ release left)
        ctx = (out or {}).get("hookSpecificOutput", {}).get("additionalContext", "")
        ctx = "\n".join(ln for ln in ctx.splitlines() if not ln.startswith("Allowed question:"))   # provenance line: not a nudge
        if not exp.error and not kill and not denied:
            kind = None
            if "FYI: a headless run takes the safe default" in ctx:
                kind = "nudge-consent"
            elif "/laiath:option-pipeline" in ctx:
                kind = "nudge-decision"
            elif "no answerer exists in this run" in ctx:
                kind = "no-answerer"
            elif "the block cap is reached" in ctx:
                kind = "cap"
            elif ctx:
                kind = "other"
            if kind != exp.context:
                self.fail(st, "auq-context", exp.context, kind)
        self.compare_events(st, exp, evs, label=label, q=q)
        self.compare_state(st, key or esid)

    def step_stop(self, st):
        actor = st["actor"]
        headless, agent = self.actor_flags(actor)
        turn = st["turn"]
        mode = st.get("sid_mode", "ok")
        psid, esid, aid = self.sid_for(mode, agent)
        # records for the pipeline refs this turn cites (owned by the session the hook will see)
        for b in self.all_blocks(turn):
            txt, rec = render_block(b, self.sid)
            if rec:
                ref, rmode, tier, chosen = rec
                self.write_ref_record(ref, rmode, tier, esid or self.sid, chosen)
        for e in turn["entries"]:
            self.tr.entry(e, None)
            if e["k"] == "agent" and e.get("ret") is None:
                self.pending_agents.append(e["id"])
        final = turn["final"]
        msg = final_text(final, self.sid)
        if turn.get("final_in_tr"):
            self.tr.entry({"k": "blockmsg" if final.get("blocks") else "text", "blocks": final.get("blocks", []),
                           "prose": final.get("prose", 0)}, None)
            # the transcript copy must equal the payload message: re-render with the same lines
            self._replace_last_assistant(msg)
        payload = {"hook_event_name": "Stop", "stop_hook_active": bool(st.get("active")), "last_assistant_message": msg}
        if psid is not None:
            payload["session_id"] = psid
        if agent:
            payload["agent_id"] = aid
        if turn.get("transcript", "ok") == "ok":
            payload["transcript_path"] = self.tr.path
        else:
            payload["transcript_path"] = os.path.join(self.base, "no-such-transcript.jsonl")
        if st.get("bg"):
            payload["background_tasks"] = [{"id": "bg1", "kind": "agent"}]
        env, variant = {}, "normal"
        kill, bypass, garbage = st.get("kill"), st.get("bypass"), st.get("garbage")
        if kill:
            variant = "kill"
        if bypass:
            env["OPTION_PIPELINE_BYPASS"] = "1"
        fault = st.get("fault")
        fault_eff = False
        if fault:
            # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
            point = {"point": "stop-gate", "state": "stop-gate.state",
                     "transcript": "stop-gate.transcript", "subagents": "stop-gate.subagents",
                     "lock": "stop-gate.lock"}[fault]
            env["LAIATH_HOOK_FAULT"] = point
            fault_eff = fault == "point" or (not bypass and esid is not None and (fault in ("state", "transcript", "lock") or turn.get("transcript", "ok") == "ok"))
        if st.get("nolib"):
            variant = "nolib"
        if st.get("nohelper"):
            variant = "nohelper"
        exp_fault = fault_eff or bool(st.get("nolib")) or bool(st.get("nohelper"))
        stdin = "[1, 2" if garbage else None
        if garbage:
            exp_fault = True
        claim = int(st.get("claim") or 0) if esid else 0
        if claim:
            self.write_claim_rows(esid, claim)
        exp = self.model.stop(esid, headless, turn, bool(st.get("active")), bool(st.get("bg")), kill=kill, bypass=bypass,
                              fault=exp_fault and not kill, garbage=False,
                              rec_sid=esid or self.sid, claim_add=claim)
        # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
        rc, out, err = self.run_hook("stop-gate.py", payload, headless, env, variant, stdin=stdin)
        evs = self.new_events()
        self.check_common(st, rc, out, err, evs, exp, actor)
        blocked = bool(out and out.get("decision") == "block")
        if blocked != exp.block:
            self.fail(st, "stop-block-mismatch", {"block": exp.block, "code": exp.code, "released_by": exp.released_by,
                                                  "viols": getattr(exp, "viol_codes", None)}, {"out": out, "events": evs})
        if blocked:
            self.seg_of(esid)["blocks"] += 1
            if exp.code != "S8":
                fb = self.seg_of(esid).setdefault("fam", {})
                fb[exp.code] = fb.get(exp.code, 0) + 1
            code = exp.code
            if code and ("Stop check %s" % code) not in out.get("reason", ""):
                self.fail(st, "stop-reason-code", code, out.get("reason", "")[:200])
            if code and (M.S3B_ONCE_TEXT in out.get("reason", "")) != (code == "S3b"):      # the once-text is S3b's alone
                self.fail(st, "stop-reason-once-text", code == "S3b", out.get("reason", "")[-160:])
            if exp.block_n is not None:
                # the block event carries the key's incremented count: 1 under STOP_KEY_CAP 1, more only for S3b (its cap is the
                # chain flag, so its key count keeps growing across fresh stops) and after a progress re-arm
                for e in evs:
                    if e.get("action") == "block" and e.get("surface") == "Stop" and int(e.get("block_n") or 0) != exp.block_n:
                        self.fail(st, "stop-block-n", exp.block_n, e.get("block_n"))
        if not exp.error and not exp.block and not (kill or bypass):
            sm = (out or {}).get("systemMessage")
            if bool(sm) != exp.system_message and not (out or {}).get("decision"):
                self.fail(st, "stop-system-message", exp.system_message, sm)
        self.compare_events(st, exp, evs)
        self.check_s6_features(st, exp, evs)
        self.compare_state(st, esid)
        # a Stop that consumed its transcript leaves nothing pending in the model
        if turn.get("final_in_tr") is not None and not exp.error:
            pass

    def write_claim_rows(self, sid, n):
        """Append `n` accepted `decision` rows to the session's claim ledger with the ledger's own writer (valid chain and anchor), the
        way the claim hooks write them. The seal key is off, so the hook subprocess, which has no key, reads the same rows."""
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        import _claim_ledger
        with mock.patch.object(_claim_ledger, "_sealer", return_value=None):
            rows, _problems = _claim_ledger.read_rows(self.base, sid)
            if not rows and _claim_ledger.append(self.base, sid, "declared", claim_id=None, owner=sid + ":main", data={}) is None:
                raise RuntimeError("claim ledger refused the declared row")
            for _ in range(n):
                if _claim_ledger.append(self.base, sid, "decision", claim_id="c1", owner=sid + ":main", data={}) is None:
                    raise RuntimeError("claim ledger refused a decision row")

    def check_s6_features(self, st, exp, evs):
        """The S6 row of a Stop carries `tier_records:<min(decision_records, stored)>` and, when the claim ledger suppressed S3b,
        `claim_decisions:<n>`."""
        if exp.error or not isinstance(exp.events, list) or exp.tier_records is None or not any(t[0] == "S6" for t in exp.events):
            return
        s6 = [e for e in evs if e.get("stage") == "S6"]
        if len(s6) != 1:
            return                                         # compare_events already failed on the event count
        feats = list(s6[0].get("matched_features") or [])
        want_t = "tier_records:%d" % exp.tier_records
        got_t = [f for f in feats if f.startswith("tier_records:")]
        if got_t != [want_t]:
            self.fail(st, "s6-tier-records", [want_t], got_t)
        want_c = ["claim_decisions:%d" % exp.claim_n] if exp.claim_n else []
        got_c = [f for f in feats if f.startswith("claim_decisions:")]
        if got_c != want_c:
            self.fail(st, "s6-claim-decisions", want_c, got_c)

    def _replace_last_assistant(self, msg):
        """Rewrite the last transcript line so its assistant text equals the payload message exactly."""
        with open(self.tr.path, "rb") as fh:
            lines = fh.read().split(b"\n")
        if lines and lines[-1] == b"":
            lines.pop()
        o = json.loads(lines[-1])
        o["message"]["content"] = [{"type": "text", "text": msg}]
        lines[-1] = json.dumps(o).encode("utf-8")
        with open(self.tr.path, "wb") as fh:
            fh.write(b"\n".join(lines) + b"\n")

    @staticmethod
    def all_blocks(turn):
        out = []
        for e in turn["entries"]:
            if e["k"] == "blockmsg":
                out.extend(e["blocks"])
        out.extend(turn["final"].get("blocks", []))
        return out

    def write_ref_record(self, ref, mode, tier, sid, chosen=None):
        d = os.path.join(self.root, "records")
        os.makedirs(d, exist_ok=True)
        if mode == "missing":
            return
        path = os.path.join(d, "nolineage__%s.json" % ref)
        if mode == "invalid":
            _put(path, '{"v": 1, "record_id": "%s"}' % ref)
            return
        rec = valid_record(ref, "other-session" if mode == "other" else sid, tier, chosen=chosen)
        _put(path, json.dumps(rec))
        write_runs(self.root, rec)

    def step_conduct(self, st):
        event = st["event"]
        headless = st["headless"]
        payload = {"hook_event_name": event, "session_id": self.sid}
        if event == "SessionStart":
            payload["source"] = st["source"]
        else:
            payload["agent_id"] = "ag-7"
            payload["agent_type"] = st.get("agent_type", "option-scout")
        env, variant = {}, "normal"
        if st.get("kill"):
            variant = "kill"
        if st.get("bypass"):
            env["OPTION_PIPELINE_BYPASS"] = "1"
        if st.get("fault"):
            env["LAIATH_HOOK_FAULT"] = "option-pipeline-conduct"
        exp = self.model.conduct(self.sid, headless, event, kill=bool(st.get("kill")), bypass=bool(st.get("bypass")),
                                 fault=bool(st.get("fault")), agent_id=payload.get("agent_id"), agent_type=payload.get("agent_type"))
        rc, out, err = self.run_hook("option-pipeline-conduct.py", payload, headless, env, variant)
        self.check_common(st, rc, out, err, self.new_events(), None, "conduct")
        text = ((out or {}).get("hookSpecificOutput") or {}).get("additionalContext")
        for u in exp.get("unspecified", []):
            self.unspecified_seen.add(u)
        if not exp["inject"]:
            if text:
                self.fail(st, "conduct-injected", "nothing", text[:120])
            return
        if not text:
            self.fail(st, "conduct-missing", "text", out)
            return
        markers = {"full": "OPTION PIPELINE (code of conduct)", "short": "OPTION PIPELINE (interactive, short form)",
                   "subagent": "OPTION PIPELINE (subagent in an interactive session)", "scope": "OPTION PIPELINE (scope agent)"}
        seen = sorted(k for k, m in markers.items() if m in text)
        if exp["variant"] == "resume":                             # one line, then the lessons block
            if seen or not re.match(r"conduct-version: v\d+ \(unchanged; the text is earlier in your context\)(\n|$)", text):
                self.fail(st, "conduct-variant", "resume", seen or text[:80])
        elif seen != [exp["variant"]]:
            self.fail(st, "conduct-variant", exp["variant"], seen or text[:80])
        if exp["variant"] != "resume" and ("session_id: " + self.sid) not in text:
            self.fail(st, "conduct-session-line", self.sid, text[-120:])
        has_header = "LESSONS from earlier decisions" in text
        if has_header != exp["header"]:
            self.fail(st, "conduct-lessons-header", exp["header"], has_header)
        head_i = text.find("LESSONS from earlier decisions")
        trig_i = text.find("Open revisit triggers:")
        lesson_part = text[head_i:trig_i if trig_i >= 0 else len(text)] if head_i >= 0 else ""
        trig_part = text[trig_i:] if trig_i >= 0 else ""
        got_l = [ln[2:].split(":", 1)[0] for ln in lesson_part.split("\n")[1:] if ln.startswith("- ")]
        got_t = [ln[2:].split(":", 1)[0] for ln in trig_part.split("\n")[1:] if ln.startswith("- ")]
        lim = 3000
        block = text[min([i for i in (head_i, trig_i) if i >= 0], default=len(text)):]
        if len(block) > lim:
            self.fail(st, "conduct-lessons-too-long", lim, len(block))
        if got_t != exp["triggers"][:len(got_t)] or (len(block) <= lim - 200 and got_t != exp["triggers"]):
            self.fail(st, "conduct-triggers", exp["triggers"], got_t)
        if got_l != exp["lessons"][:len(got_l)] or (len(block) <= lim - 200 and got_l != exp["lessons"]):
            self.fail(st, "conduct-lessons", exp["lessons"], got_l)

    # -- state perturbations -------------------------------------------------------------------------------
    def step_corrupt(self, st):
        kind = st["kind"]
        s = self.read_state() or json.loads(json.dumps(STATE_TEMPLATE))
        if kind == "unparsable":
            os.makedirs(os.path.join(self.root, "gate"), exist_ok=True)
            _put(self.state_file(), "{not json")
        else:
            if kind == "wrong_v":
                s["v"] = 2
            elif kind == "string_counter":
                s["session"]["blocks"] = "3"
            elif kind == "bool_counter":
                s["session"]["stop_blocks"] = True
            elif kind == "negative":
                s["session"]["blocks"] = -1
            elif kind == "over_1000":
                s["session"]["blocks"] = 1001
            elif kind == "lineage_not_object":
                s["lineage_blocks"] = [1]
            self.write_state(s)
        self.model.bad.add(self.sid)
        self.segs.pop(self.sid, None)

    def step_forge(self, st):
        kind = st["kind"]
        s = self.read_state() or json.loads(json.dumps(STATE_TEMPLATE))
        if self.sid in self.model.bad:
            return
        ms = self.model.st(self.sid)
        lin = lineage_of(st.get("label"))
        if kind == "high_session":
            s["session"]["blocks"] = ms["session"]["blocks"] = 5
        elif kind == "high_lineage" and lin:
            s["lineage_blocks"][lin] = 3
            ms["lineage_blocks"][st["label"]] = 3
        elif kind == "high_stop":
            s["session"]["stop_blocks"] = ms["session"]["stop_blocks"] = 3
            fb = {c: 3 for c in ("S5", "S3b", "V3", "V4")}      # the session cap counts per family
            s["session"]["family_blocks"] = dict(fb)
            ms["session"]["family_blocks"] = dict(fb)
        elif kind == "high_pipeline":
            s["session"]["pipeline_releases"] = ms["session"]["pipeline_releases"] = 5
        elif kind == "chain_set":
            s["chain_blocked"] = ms["chain_blocked"] = True
        elif kind == "s3b_set":
            s["s3b_blocked"] = ms["s3b_blocked"] = True
        else:
            return
        # a model state that did not exist yet is created here with the same shape
        self.write_state(s)

    def step_reset(self, st):
        try:
            os.unlink(self.state_file())
        except OSError:
            pass
        self.model.reset_state(self.sid)
        self.segs.pop(self.sid, None)

    def step_lock(self, st):
        p = os.path.join(self.root, "gate", self.sid + ".lock")
        if st["op"] == "clear":
            try:
                os.unlink(p)
            except OSError:
                pass
            self.model.lock.discard(self.sid)
            self.model.crashed.discard(self.sid)
            return
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").close()
        if st["op"] == "crash":
            os.utime(p, (1, 1))                       # stale: the hook breaks it (K42)
            self.model.crashed.add(self.sid)
            self.model.lock.discard(self.sid)
        else:
            self.model.lock.add(self.sid)
            self.model.crashed.discard(self.sid)

    def step_record(self, st):
        label = st["label"]
        mode = st["mode"]
        self.rec_n += 1
        lin = lineage_of(label)
        if lin is None:
            return
        rid = "pr-%s-%d" % (label.lower(), self.rec_n)
        d = os.path.join(self.root, "records")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "%s__%s.json" % (lin, rid))
        if mode == "invalid":
            _put(path, '{"v": 1}')
            return
        sid = "other-session" if mode == "other" else self.sid
        rec = valid_record(rid, sid, "T1", lineage="lq-0000000000000000" if mode == "wrong_lineage" else lin)
        _put(path, json.dumps(rec))
        write_runs(self.root, rec)
        if mode == "valid":
            self.model.records[(label, self.sid)] = True

    # -- comparison -----------------------------------------------------------------------------------------
    def check_common(self, st, rc, out, err, evs, exp, actor):
        if rc != 0:
            self.fail(st, "nonzero-exit", 0, {"rc": rc, "err": err[-300:]})
        if out is not None and BYPASS_NAME in json.dumps(out):
            self.fail(st, "bypass-name-in-text", None, "output names the bypass variable")
        if exp is not None and exp.error:
            for e in evs:
                if e.get("action") in ("deny", "block"):
                    self.fail(st, "fail-open-violated", "allow", e)
            if out and (out.get("decision") == "block" or out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny"):
                self.fail(st, "fail-open-violated", "allow", out)
        # a block or deny must leave a recorded reason code
        for e in evs:
            if e.get("action") in ("deny", "block"):
                if e.get("released_by") != "none" or int(e.get("block_n") or 0) < 1 or not e.get("outcome"):
                    self.fail(st, "block-without-reason", "released none, block_n>=1, outcome", e)
        if out and (out.get("decision") == "block" or out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny"):
            if not any(e.get("action") in ("deny", "block") for e in evs):
                self.fail(st, "block-without-event", "an event with the reason", evs)

    def compare_events(self, st, exp, evs, label=None, q=None):
        if exp.events is None:
            return
        if exp.events == "error":
            for e in evs:
                if e.get("released_by") != "error":
                    self.fail(st, "events-error-path", "only error events", e)
            return
        if exp.error:
            return
        key = lambda t: tuple("" if x is None else x for x in t)       # noqa: E731
        got = sorted(((e["stage"], e["action"], e["released_by"], e.get("outcome")) for e in evs), key=key)
        want = sorted(exp.events, key=key)
        if got != want:
            self.fail(st, "events-mismatch", want, got)
            return
        for e in evs:
            if q is not None and e["surface"] == "AUQ":
                # the event tier is the tier of the cited record, and no question of the pool cites one, so it is
                # null; the word hint is the feature `tier_hint:<t1|t2>` of the call (a call event) or of one of its questions (a
                # question event); A14: an event decided before classification (bypass, error) carries no hint
                if e.get("tier") is not None:
                    self.fail(st, "tier-hint", None, e.get("tier"))
                hints = [f for f in e.get("matched_features") or [] if f.startswith("tier_hint:")]
                if e.get("released_by") in ("bypass", "error"):
                    want_hints = []
                else:
                    qs = [x for x in q["tool_input"].get("questions", []) if isinstance(x, dict)]
                    ok = {"tier_hint:" + M.tier_hint(t).lower() for t in [q["tool_input"]] + [{"questions": [x]} for x in qs]}
                    want_hints = hints if (len(hints) == 1 and hints[0] in ok) else sorted(ok)
                if hints != want_hints:
                    self.fail(st, "tier-hint", want_hints, hints)
            if e["action"] in ("deny", "block"):
                continue                                                  # block_n of a deny or block is checked by its step
            want_n = getattr(exp, "rel_block_n", 0) if (e["surface"] == "Stop" and e.get("released_by") in ("cap", "chain")) else 0
            if int(e.get("block_n") or 0) != want_n:                      # A02
                self.fail(st, "event-block-n", want_n, e.get("block_n"))

    def compare_state(self, st, esid):
        if esid is None or esid in self.model.bad:
            return
        real = self.read_state(esid)
        ms = self.model.states.get(esid)
        if ms is None:
            if real is not None and any(real["session"].values()):
                self.fail(st, "state-unexpected", None, real["session"])
            return
        if real is None:
            real = json.loads(json.dumps(STATE_TEMPLATE))
        lid = {}
        for lab in set(list(ms["lineage_blocks"]) + list(ms["lineage_releases"])):
            lid[lab] = lineage_of(lab)
        exp_lb = {lid[k]: v for k, v in ms["lineage_blocks"].items()}
        exp_lr = {lid[k]: v for k, v in ms["lineage_releases"].items()}
        probs = []
        def _sess(d):          # family_blocks appears in a stored state only once a Stop block ran; empty equals absent
            return {k: v for k, v in d.items() if not (k == "family_blocks" and not v)}
        if _sess(real["session"]) != _sess(ms["session"]):
            probs.append(("session", ms["session"], real["session"]))
        if real["lineage_blocks"] != exp_lb:
            probs.append(("lineage_blocks", exp_lb, real["lineage_blocks"]))
        if real["lineage_releases"] != exp_lr:
            probs.append(("lineage_releases", exp_lr, real["lineage_releases"]))
        def _nj(k):          # a block that is not JSON is keyed by the hash of its text (design 5.3)
            if k.startswith("V3:NJ:"):
                return "V3:" + REF.block_hash8("{this is not json %s" % k[6:])
            return k
        mk = {_nj(k): v for k, v in ms["stop_keys"].items() if not k.startswith("S5:")}
        if {k: v for k, v in real["stop_keys"].items() if k.split(":")[0] in ("V3", "V4", "S3b")} != mk:
            probs.append(("stop_keys", mk, real["stop_keys"]))
        s5m = sorted(v for k, v in ms["stop_keys"].items() if k.startswith("S5:"))
        s5r = sorted(v for k, v in real["stop_keys"].items() if k.startswith("S5:"))
        if s5m != s5r:
            probs.append(("stop_keys[S5]", s5m, s5r))
        for f in ("chain_blocked", "s8_chain_blocked", "s3b_blocked", "decision_records"):
            if real[f] != ms[f]:
                probs.append((f, ms[f], real[f]))
        rs = real["scope"]
        for f in ("tool_use_total", "subagent_returns_total", "ret_decision", "prose_total", "choice_total"):
            if rs[f] != ms["scope"][f]:
                probs.append(("scope." + f, ms["scope"][f], rs[f]))
        md = {k: (v["rev"], v["sup"]) for k, v in ms["decisions"].items()}
        rd = {k: (v[2], v[3]) if len(v) > 2 else (1, None) for k, v in real["decisions"].items()}
        if md != rd:
            probs.append(("decisions", md, rd))
        if probs:
            self.fail(st, "state-mismatch", {p[0]: p[1] for p in probs}, {p[0]: p[2] for p in probs})

    # -- driving a whole trace ---------------------------------------------------------------------------------
    def run_trace(self, trace):
        dispatch = {"auq": self.step_auq, "stop": self.step_stop, "conduct": self.step_conduct, "corrupt": self.step_corrupt,
                    "forge": self.step_forge, "reset": self.step_reset, "lock": self.step_lock, "record": self.step_record}
        for i, st in enumerate(trace["steps"]):
            n0 = len(self.violations)
            self.bump(st["t"])
            for k in ("kill", "bypass", "fault", "garbage", "nolib", "nohelper"):
                if st.get(k):
                    self.bump(k)
            if st["t"] in ("auq", "stop"):
                self.bump(st["t"] + ":" + st["actor"])
            dispatch[st["t"]](st)
            for v in self.violations[n0:]:
                v["index"] = i
            self.check_termination(st, i)
        if trace.get("probe"):
            self.probe_release()
        return self.violations

    def seg_of(self, esid):
        return self.segs.setdefault(esid, {"rel": 0, "blocks": 0, "kb": {}})

    def check_termination(self, st, i):
        for esid, sg in self.segs.items():
            # no cap release left for an out-of-scope question (design 17): the AUQ bound is the R5 release count
            if sg["rel"] > M.PIPELINE_REL_SESSION:
                self.violations.append({"step": st, "index": i, "kind": "termination-auq-release", "expected": M.PIPELINE_REL_SESSION,
                                        "actual": sg["rel"]})
            for fam, n in sg.get("fam", {}).items():      # the session cap is per family
                if n > M.STOP_SESSION_CAP:
                    self.violations.append({"step": st, "index": i, "kind": "termination-stop-session", "expected": M.STOP_SESSION_CAP,
                                            "actual": n, "family": fam})

    def probe_release(self):
        """Release is always reachable: after the perturbations are cleared the same question is allowed within the caps."""
        self.step_lock({"op": "clear"})
        self.step_reset({})
        # R5 is deleted, so an out-of-scope question has no release at all: only the Stop release is probed
        msg = "Work done.\nWhich topic1 should we use for pf0?"
        released = False
        for k in range(M.STOP_SESSION_CAP + 2):
            payload = {"hook_event_name": "Stop", "session_id": self.sid, "stop_hook_active": False,
                       "last_assistant_message": msg, "transcript_path": self.tr.path}
            # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
            rc, out, err = self.run_hook("stop-gate.py", payload, True)
            if not (out and out.get("decision") == "block"):
                released = True
                break
        if not released:
            self.violations.append({"step": {"t": "probe"}, "index": -1, "kind": "release-unreachable-stop", "expected": "allow",
                                    "actual": "blocked %d times" % (M.STOP_SESSION_CAP + 2)})
        self.new_events()


def run_one(trace, workdir=None, hooks_dir=None):
    """Run one trace in a fresh scratch world; returns (violations, world)."""
    own = workdir is None
    wd = workdir or tempfile.mkdtemp(prefix="sc-trace-")
    try:
        w = World(wd, hooks_dir=hooks_dir)
        w.run_trace(trace)
        return w.violations, w
    finally:
        if own:
            shutil.rmtree(wd, ignore_errors=True)
