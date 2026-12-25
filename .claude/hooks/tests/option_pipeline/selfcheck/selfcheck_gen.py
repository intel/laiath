# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Seeded random trace generator for the self-check model (item (a)).

A trace is a JSON-serialisable dict {"seed", "scenario", "profile", "steps": [...], "probe": bool}. Steps draw EVERY actor
(`main_h` headless main, `main_i` interactive main, `sub_h` and `sub_i` subagent payloads, the hook-owned writer through
`corrupt` / `forge` / `reset` / `lock` steps) and every event kind the design names:

  AskUserQuestion: classes C, D, U and mixed calls, lineage clones and rewordings, no-lineage call, pipeline records of every
    validity (R5), caps R6/R7, kill switch, bypass, invalid / missing session id, garbage stdin, injected faults, library and
    helper import failure.
  Stop: S5 question lines (every trigger phrase, end styles, bullets, fences, last-6 window), V3 defects, V4 tier floor and
    file counting (structured edits, Bash writes of every parsed form, subagent edits and Bash writes, hook-owned and
    ignored paths), S3b from tool counts, subagent returns, decision words, prose and incomplete records, S4 corrections
    (lesson, superseded_by), supersede chains, 201+ ids, background tasks, stop_hook_active, chain flag, caps, tail
    truncation (pad), missing transcript, look-alike user entries, final message in or lagging the transcript.
  Conduct: every SessionStart source, SubagentStart, lessons and triggers from the ledger, kill, bypass, fault.
  State: corrupt (7 shapes), forged high counters, deleted state, lock held or left by a crash.

`gen_trace(seed)` is deterministic. Stdlib only.
"""
from __future__ import annotations

import random

import selfcheck_world as W

PROFILES = ("headless", "interactive", "mixed", "subagent", "chaos")
SCENARIOS = ("plain", "plain", "plain", "plain", "plain", "flood_auq", "release_r5", "stop_chain", "i58", "long_run",
             "supersede", "id_overflow", "interactive_all", "s5_window", "bash_matrix")
DIRS = ("laiath", "docs", "hooks", "tests", "tools", "data", "cfg")
ROOT_FILES = ("README.md", "Makefile")
ACTOR_W = {
    "headless": {"main_h": 70, "sub_h": 20, "main_i": 5, "sub_i": 5},
    "interactive": {"main_i": 70, "sub_i": 15, "main_h": 10, "sub_h": 5},
    "mixed": {"main_h": 30, "main_i": 30, "sub_h": 20, "sub_i": 20},
    "subagent": {"sub_h": 40, "sub_i": 30, "main_h": 20, "main_i": 10},
    "chaos": {"main_h": 25, "main_i": 25, "sub_h": 25, "sub_i": 25},
}
ALL_Q = sorted(W.POOL)
RET_WORDS = (None, None, None, "decision", "trade-off", "alternative", "to confirm", "confirmation")
HEADS = ("choices", "decisions", "alternatives")
DEFECTS = ("not_json", "missing_field", "chosen_not_alt", "one_alt", "dup_alt_ids", "escalated_no_reason", "bad_v")
TOOLS = ("Edit", "Write", "MultiEdit", "NotebookEdit")


def finalize(b):
    """`raw` stands for the rendered decision text: everything the renderer prints, nothing else (equal raw == equal text)."""
    if b["defect"] == "not_json":
        b["raw"] = "not_json:%s" % b["id"]
        return b
    b["raw"] = repr((b["id"], b["ver"], list(b["tier"]), [list(a) for a in b["alts"]], b["chosen"], b["ref"], b["defect"],
                     b["superseded_by"], b["lesson"]))
    return b


class Gen:
    def __init__(self, seed):
        self.seed = seed
        self.r = random.Random(seed)
        self.block_n = 0
        self.agent_n = 0
        self.known = {}                 # id -> last block spec
        self.future = []                # reserved ids named by superseded_by, not emitted yet
        self.pending_agents = []
        self.uid = 0
        self.focus = self.r.choice(DIRS)
        self.locked = False
        self.corrupt = False

    # -- primitives --------------------------------------------------------------------------------------
    def wchoice(self, weights):
        keys = list(weights)
        return self.r.choices(keys, [weights[k] for k in keys])[0]

    def path(self, ignorable=False):
        r = self.r
        x = r.random()
        if x < 0.06:
            return r.choice(ROOT_FILES)
        d = self.focus if x < 0.7 else r.choice(DIRS)
        return "%s/%s%d.py" % (d, r.choice(("f", "g", "m")), r.randint(1, 9))

    def retspec(self):
        r = self.r
        rs = {"dw": r.choice(RET_WORDS), "prose": r.choice((0, 0, 0, 1, 1, 2)), "choices": r.choice((0, 0, 0, 1, 2, 3))}
        if rs["choices"]:
            rs["head"] = r.choice(HEADS)
        return rs

    # -- decision blocks ---------------------------------------------------------------------------------
    def block(self):
        r = self.r
        self.uid += 1
        base = None
        if self.known and r.random() < 0.3:
            base = dict(r.choice(list(self.known.values())))
            if r.random() < 0.5:
                self.known[base["id"]] = base
                return dict(base)                                   # exact repeat: unchanged
            base["ver"] += 1
        if base is None:
            if self.future and r.random() < 0.6:
                bid = self.future.pop(0)
            else:
                self.block_n += 1
                bid = "d-b%03d" % self.block_n
            base = {"id": bid, "ver": 1}
        x = r.random()
        if x < 0.50:
            tier, alts, chosen, ref = ["T0", "R0", "B1"], [("a", "R0"), ("b", r.choice(("R0", "R1")))], 0, None
        elif x < 0.58:
            tier, alts, chosen, ref = ["T0", r.choice(("R0", "R1")), "B2"], [("a", "R0"), ("b", "R1")], 0, None   # V4: B2 or R1 under T0
            if tier[1] == "R0":
                tier[2] = "B2"
        elif x < 0.80:
            tier, alts, chosen, ref = ["T1", "R1", r.choice(("B1", "B2"))], [("a", "R1"), ("b", "R0")], 0, r.choices(
                ("ok", "missing", "other", "invalid"), (75, 8, 9, 8))[0]
        elif x < 0.88:
            tier, alts, chosen, ref = ["T2", "R2", "B3"], [("a", "R2"), ("b", "R1")], 0, r.choices(("ok", "missing", "other"), (80, 10, 10))[0]
        elif x < 0.92:
            tier, alts, chosen, ref = ["T1", "R1", "B2"], [("a", "R1"), ("b", "R0")], 0, None                       # V3: no ref
        elif x < 0.96:
            tier, alts, chosen, ref = ["T1", r.choice(("R2", "R1")), r.choice(("B3", "B2"))], [("a", "R1"), ("b", "R0")], 0, "ok"
            if tier[1] == "R1" and tier[2] == "B2":
                tier[2] = "B3"                                                                  # V4: below the R2 or B3 floor
        elif x < 0.98:
            tier, alts, chosen, ref = ["T0", "R0", "B1"], [("a", "R1"), ("b", "R1")], 0, None                        # V3: tier R below chosen
        else:
            tier, alts, chosen, ref = ["T0", "R0", "B1"], [("a", "R0"), ("b", "R0")], 1, "ok"
        base.update(tier=tier, alts=alts, chosen=chosen, ref=ref, defect=None, superseded_by=None, lesson=None,
                    revisit="revisit when %s fails" % base["id"], subject="subject %s" % base["id"])
        if r.random() < 0.06:
            base["defect"] = r.choice(DEFECTS)
        if r.random() < 0.10:
            if self.known and r.random() < 0.5:
                base["superseded_by"] = r.choice([k for k in self.known if k != base["id"]] or [None])
            if not base["superseded_by"]:
                self.block_n += 1
                nid = "d-b%03d" % self.block_n
                self.future.append(nid)
                base["superseded_by"] = nid
        if r.random() < 0.12:
            base["lesson"] = "lesson number %d about this" % self.uid
        base["tier"] = list(tier)
        finalize(base)
        self.known[base["id"]] = base
        return base

    # -- transcript entries ----------------------------------------------------------------------------------------
    def entry(self, allow_pad):
        r = self.r
        w = {"mut": 28, "bash": 16, "agent": 9, "agent_ret": 4, "bgmsg": 3, "read": 8, "text": 8, "blockmsg": 6, "human": 2,
             "lookalike": 3, "sub": 9, "pad": 1.5 if allow_pad else 0}
        if not self.pending_agents:
            w["agent_ret"] = 0
        k = self.wchoice(w)
        if k == "mut":
            return {"k": "mut", "tool": r.choice(TOOLS), "path": self.maybe_ignored(self.path(), False), "abs": r.random() < 0.5}
        if k == "bash":
            return self.bash_entry()
        if k == "agent":
            self.agent_n += 1
            e = {"k": "agent", "tool": r.choice(("Agent", "Task")), "id": self.agent_n, "ret": self.retspec() if r.random() < 0.8 else None}
            if e["ret"] is None:
                self.pending_agents.append(e["id"])
            return e
        if k == "agent_ret":
            i = self.pending_agents.pop(r.randrange(len(self.pending_agents)))
            return {"k": "agent_ret", "id": i, "ret": self.retspec()}
        if k == "bgmsg":
            self.agent_n += 1
            return {"k": "bgmsg", "id": self.agent_n, "ret": self.retspec()}
        if k == "read":
            return {"k": "read", "tool": r.choice(("Read", "Grep", "Glob"))}
        if k == "text":
            return {"k": "text", "prose": r.choice((0, 1, 1, 2, 3))}
        if k == "blockmsg":
            return {"k": "blockmsg", "blocks": [self.block() for _ in range(r.choice((1, 1, 2)))], "prose": r.choice((0, 0, 1))}
        if k == "human":
            return {"k": "human"}
        if k == "lookalike":
            return {"k": "lookalike", "kind": r.choice(("feedback", "notification"))}
        if k == "sub":
            return self.sub_entry()
        if k == "pad":
            self.pending_agents = []
            return {"k": "pad"}
        raise AssertionError(k)

    def maybe_ignored(self, p, bash):
        r = self.r
        x = r.random()
        if x < 0.03:
            return ".laiath/.option-pipeline/records/r%d.json" % r.randint(1, 3)
        if x < 0.05:
            return "%s/__pycache__/m.pyc" % self.focus
        if bash and x < 0.07:
            return ".git/COMMIT_EDITMSG"
        if bash and x < 0.09:
            return "/dev/null"
        return p

    def bash_entry(self):
        r = self.r
        form = r.choice(list(W.BASH_FORMS) + list(W.BASH_NOWRITE) * 2)
        if form in W.BASH_NOWRITE:
            return {"k": "bash", "form": form, "writes": []}
        p = self.maybe_ignored(self.path(), True)
        if form == "cd" and "/" not in p:
            p = "%s/%s" % (self.focus, p)
        if p == "/dev/null" and form not in ("redir", "append", "tee"):
            p = self.path()
        return {"k": "bash", "form": form, "path": p, "writes": [p]}

    def sub_entry(self):
        r = self.r
        calls = []
        for _ in range(r.choice((1, 1, 2, 3))):
            if r.random() < 0.6:
                calls.append({"t": "mut", "tool": r.choice(TOOLS[:3]), "path": self.maybe_ignored(self.path(), False)})
            else:
                b = self.bash_entry()
                calls.append({"t": "bash", "form": b["form"], "path": b.get("path"), "writes": b["writes"]})
        return {"k": "sub", "aid": r.randint(1, 3), "calls": calls, "handback": self.retspec() if r.random() < 0.3 else None}

    # -- turns ---------------------------------------------------------------------------------------------------------
    def final(self, force_q=None):
        r = self.r
        lines = []
        for _ in range(r.choice((0, 1, 2, 3))):
            if r.random() < 0.25:
                lines.append({"kind": "text", "prose": 1, "prose_idx": r.randint(0, 10)})
            else:
                lines.append({"kind": "text"})
        if r.random() < 0.03:
            lines.append({"kind": "fence"})
        nq = force_q if force_q is not None else r.choices((0, 1, 2), (80, 17, 3))[0]
        for _ in range(nq):
            lines.append({"kind": "q", "phrase": r.randint(0, 12), "topic": r.randint(0, 3), "trig": r.random() < 0.8,
                          "endq": r.random() < 0.9, "end": r.randint(0, 4), "bullet": r.choice((0, 0, 0, 1, 2)),
                          "key": None})
        if nq and r.random() < 0.3:
            lines.append({"kind": "blank"})
        if nq and r.random() < 0.35:
            for _ in range(r.randint(1, 7)):
                lines.append({"kind": "text"})
        for ln in lines:
            if ln["kind"] == "q":
                ln["key"] = "%d:%d" % (ln["phrase"] % len(W.TRIGGERS), ln["topic"]) if ln["trig"] else "nt%d" % ln["topic"]
        blocks = [self.block() for _ in range(r.choices((0, 1, 2), (55, 38, 7))[0])]
        return {"lines": lines, "blocks": blocks, "prose": sum(1 for ln in lines if ln.get("prose"))}

    def turn(self, allow_pad=False, n=None):
        r = self.r
        self.pending_agents = []                                  # an agent_ret only follows its own agent within one turn
        ents = [self.entry(allow_pad) for _ in range(n if n is not None else r.choice((0, 1, 2, 3, 4, 6)))]
        if r.random() < 0.12:
            for _ in range(r.randint(5, 8)):                      # a burst of edits (V4 file counts)
                ents.append({"k": "mut", "tool": "Edit", "path": self.path(), "abs": True})
        return {"entries": ents, "final": self.final(), "final_in_tr": r.random() < 0.55,
                "transcript": "ok" if r.random() < 0.96 else "missing"}

    # -- steps -------------------------------------------------------------------------------------------------------------
    def perturb(self, st, kinds):
        r = self.r
        if r.random() < 0.02:
            st["bypass"] = True
        x = r.random()
        if x < 0.015:
            st["kill"] = True
        elif x < 0.025:
            st["nolib"] = True
        elif x < 0.035:
            st["nohelper"] = True
        if r.random() < 0.015:
            st["garbage"] = True
        if r.random() < 0.02:
            st["fault"] = r.choice(kinds)
        return st

    def auq_step(self, profile, working):
        r = self.r
        actor = self.wchoice(ACTOR_W[profile])
        name = r.choice(working) if r.random() < 0.7 else r.choice(ALL_Q)
        st = {"t": "auq", "actor": actor, "q": name}
        x = r.random()
        if x < 0.025:
            st["sid_mode"] = "missing"
        elif x < 0.04:
            st["sid_mode"] = "invalid"                 # a subagent payload falls back to a-<agent_id> (A13)
        return self.perturb(st, ("point", "state", "lock"))

    def stop_step(self, profile, allow_pad=True):
        r = self.r
        actor = self.wchoice({"main_h": 60, "main_i": 30, "sub_h": 6, "sub_i": 4} if profile in ("headless", "mixed", "chaos", "subagent")
                             else {"main_i": 75, "main_h": 20, "sub_i": 5})
        st = {"t": "stop", "actor": actor, "turn": self.turn(allow_pad), "active": r.random() < 0.35, "bg": r.random() < 0.12}
        if actor.startswith("sub") and r.random() < 0.5:
            st["sid_mode"] = "missing"
        elif r.random() < 0.02:
            st["sid_mode"] = "invalid"
        return self.perturb(st, ("point", "state", "transcript", "subagents", "lock"))

    def conduct_step(self):
        r = self.r
        if r.random() < 0.7:
            st = {"t": "conduct", "event": "SessionStart", "source": r.choice(("startup", "resume", "clear", "compact", "fork")),
                  "headless": r.random() < 0.5}
        else:
            st = {"t": "conduct", "event": "SubagentStart", "agent_type": r.choice(("option-scout", "plan", "general-purpose")),
                  "headless": r.random() < 0.5}
        x = r.random()
        if x < 0.02:
            st["kill"] = True
        elif x < 0.04:
            st["bypass"] = True
        elif x < 0.06:
            st["fault"] = True
        return st

    def state_step(self):
        r = self.r
        x = r.random()
        if self.locked and r.random() < 0.5:
            self.locked = False
            return {"t": "lock", "op": "clear"}
        if x < 0.3:
            self.corrupt = True
            return {"t": "corrupt", "kind": r.choice(W.CORRUPTIONS)}
        if x < 0.65:
            return {"t": "forge", "kind": r.choice(W.FORGES), "label": r.choice(("d0", "d1", "d2", "c0", "dpush"))}
        if x < 0.85:
            self.corrupt = False
            return {"t": "reset"}
        self.locked = True
        return {"t": "lock", "op": r.choice(("held", "crash"))}


# Fixed claim-ledger traces (R1-w7reviewb-15). They are hand-built, not drawn: a draw from the seeded stream would shift every
# existing trace. Seeds FIXED_BASE.. name them; `selfcheck_run.py first` and the unit test run them after the seeded range.
FIXED_BASE = 10000
FIXED_CLAIM_N = 3                                     # traces 0..2: the claim ledger
FIXED_N = FIXED_CLAIM_N + len(W.M.PROSE_PHRASES) + len(W.M.NARRATION)     # then one trace per counted form, then one per narration


def _quiet_turn(n_tools, prose=0, pad_blocks=()):
    ents = [{"k": "bash", "form": "ro", "writes": []} for _ in range(n_tools)]
    lines = [{"kind": "text", "prose": 1, "prose_idx": i} for i in range(prose)] or [{"kind": "text"}]
    return {"entries": ents, "final": {"lines": lines, "blocks": list(pad_blocks), "prose": prose}, "final_in_tr": True, "transcript": "ok"}


def _stop(actor, turn, claim=0):
    st = {"t": "stop", "actor": actor, "active": False, "bg": False, "turn": turn}
    if claim:
        st["claim"] = claim
    return st


def fixed_trace(k):
    """0: the claim ledger holds decisions and S3b would fire (tool calls), headless: suppressed, S6 names the count, a second Stop
    with more tool calls is suppressed again. 1: interactive, no ledger: S3b blocks once with the once-text and releases at the
    next Stop; then a decision row appears and the next Stop is suppressed. 2: the prose trigger (all four first-person forms)
    with a ledger row, interactive then headless. FIXED_CLAIM_N..: one trace per entry of the model's PROSE_PHRASES (a Stop whose
    final message holds that form twice: S3b must hold the turn) and one per NARRATION sentence (twice: S3b must not fire;
    R2-w7review2b-4)."""
    if k >= FIXED_CLAIM_N:
        j = k - FIXED_CLAIM_N
        nf = len(W.M.PROSE_PHRASES)
        if j < nf:
            lines, prose, scen = [{"kind": "text", "prose": 1, "prose_idx": j} for _ in range(2)], 2, "prose_form"
        else:
            lines, prose, scen = [{"kind": "text", "narr": j - nf} for _ in range(2)], 0, "prose_narration"
        turn = {"entries": [], "final": {"lines": lines, "blocks": [], "prose": prose}, "final_in_tr": True, "transcript": "ok"}
        return {"seed": FIXED_BASE + k, "scenario": scen, "profile": "mixed", "steps": [_stop("main_h", turn)], "probe": False}
    if k == 0:
        steps = [_stop("main_h", _quiet_turn(5), claim=2), _stop("main_h", _quiet_turn(5)), _stop("sub_h", _quiet_turn(6), claim=1)]
        scen = "claim_headless"
    elif k == 1:
        steps = [_stop("main_i", _quiet_turn(6)), _stop("main_i", _quiet_turn(1)), _stop("main_i", _quiet_turn(1), claim=1),
                 _stop("main_h", _quiet_turn(6))]
        scen = "claim_once_text"
    else:
        steps = [_stop("main_i", _quiet_turn(0, prose=4), claim=1), _stop("main_h", _quiet_turn(0, prose=4)),
                 _stop("main_i", _quiet_turn(2, prose=2))]
        scen = "claim_prose"
    return {"seed": FIXED_BASE + k, "scenario": scen, "profile": "mixed", "steps": steps, "probe": False}


def gen_trace(seed):
    if seed >= FIXED_BASE:
        return fixed_trace(seed - FIXED_BASE)
    g = Gen(seed)
    r = g.r
    scenario = SCENARIOS[seed % len(SCENARIOS)]
    profile = r.choice(PROFILES)
    working = r.sample(W.WORKING, 3)
    steps = []
    if r.random() < 0.6:
        steps.append(g.conduct_step())
    n = r.randint(7, 16)
    weights = {"auq": 40, "stop": 30, "record": 6, "conduct": 6, "state": 8}
    if scenario == "flood_auq":
        profile = "headless"
        n = r.randint(12, 22)
        weights = {"auq": 90, "stop": 0, "record": 3, "conduct": 0, "state": 4}
        working = r.sample(["d0", "d1", "d2", "d3", "d4", "d5", "c0", "dpush", "nl"], 3)
    elif scenario == "release_r5":
        profile = "headless"
        working = ["d1", "d2", "d3"]
        steps.append({"t": "record", "label": "d1", "mode": "valid"})
        weights = {"auq": 80, "stop": 3, "record": 10, "conduct": 0, "state": 2}
        n = r.randint(12, 20)
    elif scenario == "stop_chain":
        profile = "headless"
        weights = {"auq": 0, "stop": 90, "record": 0, "conduct": 4, "state": 4}
        n = r.randint(8, 14)
    elif scenario == "interactive_all":
        profile = "interactive"
        weights = {"auq": 45, "stop": 40, "record": 3, "conduct": 6, "state": 5}
    elif scenario == "s5_window":
        profile = "headless"
        weights = {"auq": 0, "stop": 100, "record": 0, "conduct": 0, "state": 0}
        n = r.randint(6, 12)
    for _ in range(n):
        k = g.wchoice(weights)
        if k == "auq":
            steps.append(g.auq_step(profile, working))
        elif k == "stop":
            st = g.stop_step(profile)
            if scenario == "stop_chain":
                st["actor"] = "main_h"
                st["active"] = r.random() < 0.5
                st["turn"]["transcript"] = "ok"
            if scenario == "s5_window":
                st["actor"] = r.choice(("main_h", "main_h", "main_i"))
                st["turn"]["final"] = g.final(force_q=r.choice((1, 1, 2)))
                st["turn"]["entries"] = st["turn"]["entries"][:2]
            steps.append(st)
        elif k == "record":
            steps.append({"t": "record", "label": W.POOL[r.choice([x for x in working if W.POOL[x]["label"]] or ["d1"])]["label"],
                          "mode": r.choices(("valid", "other", "invalid", "wrong_lineage"), (60, 15, 10, 15))[0]})
        elif k == "conduct":
            steps.append(g.conduct_step())
        else:
            steps.append(g.state_step())
    if scenario == "i58":
        steps.append({"t": "stop", "actor": "main_h", "active": False, "bg": False,
                      "turn": {"entries": [{"k": "agent", "tool": "Agent", "id": 900 + i, "ret": {"dw": "decision", "prose": 0, "choices": 0}}
                                           for i in range(4)] + [{"k": "bash", "form": "ro", "writes": []}] * 2,
                               "final": {"lines": [{"kind": "text", "prose": 1, "prose_idx": 6}], "blocks": [], "prose": 1},
                               "final_in_tr": True, "transcript": "ok"}})
    if scenario == "long_run":
        ents = []
        for d in range(3):
            for i in range(10):
                ents.append({"k": "mut", "tool": "Edit", "path": "%s/w%d.py" % (DIRS[d], i), "abs": True})
            b = g.block()
            b.update(tier=["T1", "R1", "B2"], ref="ok", defect=None, alts=[("a", "R1"), ("b", "R0")], chosen=0)
            b["tier"] = ["T1", "R1", "B2"]
            finalize(b)
            ents.append({"k": "blockmsg", "blocks": [b], "prose": 0})
        ents.append({"k": "mut", "tool": "Edit", "path": "docs/last.md", "abs": True})
        t0 = g.block()
        t0.update(tier=["T0", "R0", "B1"], ref=None, defect=None, alts=[("a", "R0"), ("b", "R0")], chosen=0, superseded_by=None, lesson=None)
        t0["tier"] = ["T0", "R0", "B1"]
        finalize(t0)
        steps.append({"t": "stop", "actor": "main_h", "active": False, "bg": False,
                      "turn": {"entries": ents, "final": {"lines": [{"kind": "text"}], "blocks": [t0], "prose": 0},
                               "final_in_tr": True, "transcript": "ok"}})
    if scenario == "supersede":
        a, b = g.block(), g.block()
        for x in (a, b):
            x.update(tier=["T0", "R0", "B1"], ref=None, defect=None, alts=[("a", "R0"), ("b", "R0")], chosen=0, lesson=None)
            x["tier"] = ["T0", "R0", "B1"]
        a["superseded_by"] = None
        finalize(a)
        finalize(b)
        a2 = finalize(dict(a, ver=a["ver"] + 1, superseded_by=b["id"], lesson="lesson about the replacement"))
        steps.append({"t": "stop", "actor": "main_h", "active": False, "bg": False, "turn": {
            "entries": [], "final": {"lines": [{"kind": "text"}], "blocks": [a], "prose": 0}, "final_in_tr": True, "transcript": "ok"}})
        steps.append({"t": "stop", "actor": "main_h", "active": False, "bg": False, "turn": {
            "entries": [], "final": {"lines": [{"kind": "text"}], "blocks": [a2], "prose": 0}, "final_in_tr": False, "transcript": "ok"}})
        steps.append({"t": "conduct", "event": "SessionStart", "source": "resume", "headless": True})
        steps.append({"t": "stop", "actor": "main_h", "active": False, "bg": False, "turn": {
            "entries": [], "final": {"lines": [{"kind": "text"}], "blocks": [b], "prose": 0}, "final_in_tr": True, "transcript": "ok"}})
        steps.append({"t": "conduct", "event": "SubagentStart", "agent_type": "option-scout", "headless": False})
    if scenario == "id_overflow":
        blocks = []
        for i in range(205):
            b = {"id": "d-o%03d" % i, "ver": 1, "tier": ["T0", "R0", "B1"], "alts": [("a", "R0"), ("b", "R0")], "chosen": 0, "ref": None,
                 "defect": None, "superseded_by": None, "lesson": None, "revisit": "x", "subject": "s"}
            finalize(b)
            blocks.append(b)
        steps.append({"t": "stop", "actor": "main_i", "active": False, "bg": False, "turn": {
            "entries": [], "final": {"lines": [{"kind": "text"}], "blocks": blocks, "prose": 0}, "final_in_tr": False, "transcript": "ok"}})
    if scenario == "bash_matrix":
        ents = []
        for form in list(W.BASH_FORMS) + list(W.BASH_NOWRITE):
            if form in W.BASH_NOWRITE:
                ents.append({"k": "bash", "form": form, "writes": []})
            else:
                p = "%s/bm_%s.txt" % (DIRS[len(ents) % 3], form)
                ents.append({"k": "bash", "form": form, "path": p, "writes": [p]})
        t0 = g.block()
        t0.update(tier=["T0", "R0", "B1"], ref=None, defect=None, alts=[("a", "R0"), ("b", "R0")], chosen=0, superseded_by=None, lesson=None)
        t0["tier"] = ["T0", "R0", "B1"]
        finalize(t0)
        steps.append({"t": "stop", "actor": r.choice(("main_h", "main_i")), "active": False, "bg": False,
                      "turn": {"entries": ents, "final": {"lines": [{"kind": "text"}], "blocks": [t0], "prose": 0},
                               "final_in_tr": True, "transcript": "ok"}})
    if g.locked:
        steps.append({"t": "lock", "op": "clear"})
    return {"seed": seed, "scenario": scenario, "profile": profile, "steps": steps, "probe": r.random() < 0.35}
