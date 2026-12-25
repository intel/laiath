#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The successor of a decided fix claim (R1-rework-12): the registration of `_claim_gate.gate_decision` and the fold `_claim_fold` versus
`Model.register_batch` and `Model.declare(succeeds=...)` of the reference model (MODEL REV 28). Random traces of registrations by main and
by one author (one or two entries per call; evidence drawn from a small pool in random order and spacing, so the evidence set and not its
order decides; downstream agent none, check or runner; half of the entries copy the evidence and downstream agent of a claim that main
decided), dispatches, reviewer launches, verdicts, main decisions (fix-full, fix-staged, defer) and time ticks past T1 (a decided claim
that idles goes ORPHANED fix-unregistered and is no predecessor any more). At every registration the claim ids the gate writes and the
`succeeds` value of each `declared` row are compared with the claims the model mints and their predecessor; after every step the fold of
the rows so far is compared with the model: every claim (state, cause, round, quorum, severity, revision, text), every successor link,
and no fold problem. A second class pins the fold's own check of a `succeeds` value it did not write itself.

The model's main is the bare `main`; the ledger's main is `s1:main`, so the rows of the trace driver are written with that owner.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_fix_successor_differential.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_fix_successor_differential.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR, os.path.join(TESTS_DIR, "fixtures", "claim_audit")):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_ledger as L  # noqa: E402
import claim_reference_model as M  # noqa: E402
import test_claim_fold_differential as D  # noqa: E402

SESSION = "s1"
MAIN_ROW = "s1:main"
AUTHOR = "s1:a"
PROVE = {"CLAIM_GATE_PROVE": "main:Skill,main:Agent,subagent:Agent"}
EVIDENCE = ("cmd:pytest -q", "out/a.log", "out/b.log")
DOWN = ("none", "check", "runner")
FIX = ("fix-full", "fix-staged")


class Stats(dict):
    def hit(self, k):
        self[k] = self.get(k, 0) + 1


class Driver(D.Driver):
    """The trace driver of the fold differential, with the rows of the model's `main` written as the ledger's `s1:main`."""

    def _row(self, at, kind, cid, owner, data):
        super()._row(at, kind, cid, MAIN_ROW if owner == "main" else owner, data)


def _fold_ev(x):
    return " ".join(x.split())


def draw_entry(d, rng, n):
    """One entry: half of the time the evidence (shuffled, re-spaced) and downstream agent of a decided claim, else a fresh draw."""
    decided = [c for c in d.m.claims.values() if c.decided in FIX and c.state not in M.CLOSED]
    if decided and rng.random() < 0.5:
        c = rng.choice(decided)
        ev, ds = list(c.evidence), c.downstream or "none"
        if rng.random() < 0.2:
            ds = rng.choice(DOWN)                       # sometimes another downstream agent: no successor
        if rng.random() < 0.2 and len(ev) > 1:
            ev = ev[:-1]                                # sometimes a smaller evidence set: no successor
    else:
        ev, ds = rng.sample(EVIDENCE, rng.choice([1, 2])), rng.choice(DOWN)
    ev = list(ev)
    rng.shuffle(ev)
    ev = [x.replace(" ", "  ") if rng.random() < 0.3 else x for x in ev]
    if d.m.claims and rng.random() < 0.1:
        text = rng.choice(list(d.m.claims.values())).text  # a re-sent text: `same`, `same_stuck` or `duplicate`
    else:
        text = f"the kernel build {len(d.rows)} passes its control check {n}"   # a text the gate's placeholder check accepts
    return {"label": f"l{len(d.rows)}x{n}", "claim": text, "claim_kind": "other", "criticality": "routine",
            "irreversible_downstream": False, "downstream_agent": ds, "evidence": ev}


def register(d, ts, rng, stats, author):
    entries = [draw_entry(d, rng, 0)]
    if rng.random() < 0.25:
        entries.append(draw_entry(d, rng, 1))
    owner = AUTHOR if author else "main"
    model_entries = [{"label": e["label"], "text": e["claim"], "evidence": tuple(_fold_ev(x) for x in e["evidence"]),
                      "downstream": M._ds(e["downstream_agent"]), "critical": False, "irrev": False, "claim_kind": "other"}
                     for e in entries]
    d.m.expire(ts)
    before = set(d.m.claims)
    try:
        d.m.register_batch(ts, owner, model_entries, caller=None if author else "main")
        want = [(f"c{c.cid}", f"c{c.succeeds}" if c.succeeds else None) for cid, c in d.m.claims.items() if cid not in before]
    except ValueError:
        want = []
    payload = {"session_id": SESSION, "tool_use_id": f"t{len(d.rows)}", "tool_name": "Agent",
               "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": json.dumps(entries)}}
    if author:
        payload["agent_id"] = "a"
    res, specs = G.gate_decision(payload, d.rows, F.fold(d.rows, ts), ts, {}, root=None, env=PROVE)
    got = [(s[1], s[3].get("succeeds")) for s in specs if s[0] == "declared"]
    assert got == want, (got, want, entries, res.get("text"))
    for cid in set(d.m.claims) - before:
        c = d.m.claims[cid]
        if c.succeeds is None:
            c.sev_in = max(c.sev_floor, rng.choice([1, 2, 3]))   # the severity a FAIL verdict of this claim yields (test input)
        d.sev_in[cid] = c.sev_in
    for _cid, succ in want:
        stats.hit(("author-" if author else "main-") + ("successor" if succ else "new"))
    if not want:
        stats.hit("refused-or-same")
    d.rows = L.pseudo_rows(d.rows, specs, ts)


def decide(d, ts, rng, stats):
    d.m.expire(ts)
    open_ = [c for c in d.m.claims.values() if c.state in M.DECIDABLE and not (c.decided and c.state == "AWAITING_MAIN")]
    if not open_:
        return
    c = rng.choice(open_)
    option = rng.choice(["fix-full", "fix-full", "fix-staged", "defer"])
    succ = None
    fit = [x.cid for x in d.m.claims.values() if x.state in ("REGISTERED", "PENDING") and x.downstream == c.downstream]
    if fit and option != "defer" and rng.random() < 0.4:
        succ = rng.choice(fit)                          # C round 2d: name a fix registered before the decision (MODEL REV 30)
    if d.m.decision(ts, c.cid, option, containment="kept off the main path", revisit="next run", successor=succ) == "ok":
        data = {"chosen": option, "containment": "kept off the main path", "revisit": "next run"}
        if succ is not None:
            data["successor"] = f"c{succ}"
            d.sev_in[succ] = d.m.claims[succ].sev_in   # the successor's raised floor is the severity a FAIL of it yields (test input)
            stats.hit("decision-successor")
        d._row(ts, "decision", f"c{c.cid}", "main", data)
        stats.hit("decision-" + option)


def compare(d, ts, tag, stats):
    d.m.expire(ts)
    f = F.fold(d.rows, ts)
    assert D.snapshot_fold(f) == D.snapshot_model(d.m), f"{tag}: claims differ at {ts}"
    links = {f"c{c.cid}": (f"c{c.succeeds}" if c.succeeds else None, f"c{c.successor}" if c.successor else None) for c in d.m.claims.values()}
    assert {cid: (c.succeeds, c.successor) for cid, c in f.claims.items()} == links, (tag, ts)
    assert f.problems == [], f"{tag}: {f.problems}"
    for c in d.m.claims.values():
        if c.state == "ORPHANED" and c.cause == "fix-unregistered":
            stats.hit("orphaned-fix-unregistered")


def run_trace(seed, steps, stats):
    rng = random.Random(seed)
    d = Driver()
    ts = 0
    for _ in range(steps):
        ts += rng.choice([0, 1, 2, 5, 30, 200, 650, 2000])
        ids = [i for i, c in d.m.claims.items()]
        op = rng.choice(["main-reg", "main-reg", "author-reg", "dispatch", "launch", "verdict", "verdict", "verdict", "decide",
                         "decide", "tick"])
        if op in ("main-reg", "author-reg") or not ids:
            register(d, ts, rng, stats, op == "author-reg")
        elif op == "dispatch":
            reg = [i for i in ids if d.m.claims[i].state == "REGISTERED"]
            if reg:
                d.dispatch(ts, rng.choice(reg), None)
        elif op == "launch":
            pend = [i for i in ids if d.m.claims[i].state == "PENDING"]
            if pend:
                d.launch(ts, rng.choice(pend))
        elif op == "verdict":
            pend = [i for i in ids if d.m.claims[i].state == "PENDING"]
            if pend:
                cid = rng.choice(pend)
                c = d.m.claims[cid]
                d.verdict(ts, cid, c.round, rng.choice(D.SEATS), rng.choice(("REFUTE", "REFUTE", "CONFIRM", "INSUFF")), True, c.revision)
        elif op == "decide":
            decide(d, ts, rng, stats)
        else:
            d.m.expire(ts)
        compare(d, ts, f"seed {seed}", stats)
    return d


class TestFixSuccessorDifferential(unittest.TestCase):
    def test_every_registration_and_every_step_agrees_with_the_reference_model(self):
        stats = Stats()
        for seed in range(300):
            run_trace(seed, 40, stats)
        for k in ("main-successor", "author-successor", "main-new", "author-new", "refused-or-same", "decision-fix-full",
                  "decision-fix-staged", "decision-defer", "orphaned-fix-unregistered", "decision-successor"):
            self.assertGreater(stats.get(k, 0), 3, (k, dict(stats)))


class TestDownstreamNoneIsNoAgent(unittest.TestCase):
    """F-2 of the C round 2a3 build: the model reads a declared or amended downstream `none` as no downstream agent, as the fold
    does (`_ds`), so the duplicate key of a re-send with `downstream: none` finds the claim in the model as the gate does (R1-rework-4)."""

    def test_model_and_fold_store_none_alike_and_a_resend_finds_the_claim(self):
        m = M.Model()
        c = m.register(1, AUTHOR, label="l1", text="t", evidence=("cmd:pytest -q",), downstream="none", claim_kind="other")
        f = F.fold([{"seq": 1, "at": 1, "kind": "declared", "claim_id": "c1", "owner": AUTHOR,
                     "data": {"text": "t", "evidence": ["cmd:pytest -q"], "downstream": "none", "claim_kind": "other"}}], 2)
        self.assertEqual(c.downstream, f.claims["c1"].downstream)
        self.assertIsNone(c.downstream)
        again = m.register(2, AUTHOR, label="l2", text="t", evidence=("cmd:pytest -q",), downstream="none", claim_kind="other")
        self.assertIs(again, c)

    def test_an_amended_downstream_none_is_no_agent(self):
        m = M.Model()
        c = m.register(1, AUTHOR, label="l1", text="t", evidence=("cmd:pytest -q",), downstream="check", claim_kind="other")
        m.register(2, AUTHOR, label="l1", text="t", evidence=("cmd:pytest -q",), downstream="none", claim_kind="other", reason="no gate")
        self.assertEqual((c.downstream, c.declared_downstream), (None, None))


class TestFoldSucceedsRow(unittest.TestCase):
    """The fold re-checks a `succeeds` value (a forged or stale row links nothing): the named claim must exist, be decided fix-full or
    fix-staged and not be closed, and the row's owner must be main or that claim's owner; else `succeeds_invalid`, the new claim is
    declared without the link and the named claim keeps its state."""

    REFUTE = {"scope": "core", "impact": "part", "cost": "S"}

    def rows(self, chosen="fix-full", owner=MAIN_ROW, succ_owner=MAIN_ROW, succ="c1"):
        r = [{"seq": 1, "at": 1, "kind": "declared", "claim_id": "c1", "owner": owner, "data": {"text": "old", "evidence": ["e"]}},
             {"seq": 2, "at": 2, "kind": "dispatched", "claim_id": "c1", "owner": owner, "data": {"round": 1}}]
        for i in range(2):
            r.append({"seq": 3 + i, "at": 3, "kind": "verdict", "claim_id": "c1", "owner": owner,
                      "data": {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": "REFUTE", "prompt_ok": True, "finding": self.REFUTE}})
        if chosen:
            r.append({"seq": 5, "at": 4, "kind": "decision", "claim_id": "c1", "owner": MAIN_ROW, "data": {"chosen": chosen}})
        r.append({"seq": 6, "at": 5, "kind": "declared", "claim_id": "c2", "owner": succ_owner,
                  "data": {"text": "new", "evidence": ["e"], "succeeds": succ}})
        return F.fold(r, 6)

    def test_a_valid_link_closes_the_decided_claim(self):
        for owner, succ_owner in ((MAIN_ROW, MAIN_ROW), (AUTHOR, AUTHOR), (AUTHOR, MAIN_ROW)):
            f = self.rows(owner=owner, succ_owner=succ_owner)
            self.assertEqual((f.claims["c1"].state, f.claims["c1"].cause, f.claims["c1"].successor, f.claims["c2"].succeeds),
                             ("CORRECTED", "superseded", "c2", "c1"))
            self.assertEqual(f.problems, [])

    def test_an_invalid_link_is_recorded_and_links_nothing(self):
        cases = {"undecided": {"chosen": None}, "decided defer": {"chosen": "defer"}, "unknown id": {"succ": "c9"},
                 "not a string": {"succ": 7}, "another agent": {"owner": AUTHOR, "succ_owner": "s1:b"}}
        for name, kw in cases.items():
            with self.subTest(name):
                f = self.rows(**kw)
                self.assertEqual(f.problems, ["succeeds_invalid:seq6"])
                self.assertIn("c2", f.claims)
                self.assertIsNone(f.claims["c2"].succeeds)
                self.assertNotEqual(f.claims["c1"].cause, "superseded")


if __name__ == "__main__":
    unittest.main()
