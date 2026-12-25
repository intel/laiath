#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Parity of the reference model (`claim_reference_model.Model`) with the fold (`_claim_fold.Fold`) on the issue 33 rules: the C4 round cap
and its refunds ( `_refund_pred` of a PASS successor, `_refund_unjudged` once per claim at a never-audited hand-off), the 2A
re-audit of a ceiling orphan whose owner has room again, the 4a fix of a hold-step-decided claim naming a PASS successor, and the 4b
one-to-many successor (`successor_ok`, `PREDS_MAX`, the evidence overlap of a second predecessor, the fold's string filter `_ev`).

Gate review of 43571b0b5 (`.laiath/tasks/claim-audit-stall-fix-review/gate-review.md`), findings MED "no parity test", LOW "model
successor_ok lacks the `_ev` filter" and LOW "no test kills the mutant that drops `pred.successor is None`". The older differentials
(`test_claim_fold_differential`, `test_claim_fix_successor_differential`) compare states and links only, so a model mutation of a refund,
the room rule, PREDS_MAX or hold_fix_open survived all of them (MM1-MM6).

The driver runs every operation on the model and offers the same operation to the fold as a ledger row; at each decision, declaration
with `succeeds` and author hand-off it compares acceptance (the model answers `ok` / no ValueError / a live hold; the fold leaves the row
out of `audit` and adds no `problems`) and keeps the row only when both accept. After every step it compares every claim (state, cause,
round, quorum, severity, revision, text, decided, charged, unjudged_refunded, succeeds, successor, preds) and `rounds_by_owner`.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_fold_model_parity.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import glob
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
import _claim_schema as S  # noqa: E402
import claim_reference_model as M  # noqa: E402
import test_claim_fold_differential as D  # noqa: E402

MAIN_ROW = "s1:main"
OWNERS = ("s1:a", "s1:b", "s1:main")
POOL = ("cmd:pytest -q", "cmd:cargo test", "out/a.log")
ODD = (7, {"path": "out/a.log"})                 # non-string evidence items: the fold's `_ev` ignores them
DOWN = (None, "dstream-a")
OPTIONS = ("fix-full", "fix-full", "fix-staged", "defer", "contain", "hold-step", "re-audit")
TEXT = {"containment": "kept off the main path", "revisit": "next run"}


def row_owner(owner):
    return MAIN_ROW if owner == "main" else owner


class Stats(dict):
    def hit(self, k):
        self[k] = self.get(k, 0) + 1


class Driver(D.Driver):
    """The fold differential's driver plus the issue 33 operations, each offered to both sides and compared on acceptance."""

    def __init__(self, stats=None):
        super().__init__()
        self.stats = stats if stats is not None else Stats()
        self.n = 0

    def _row(self, at, kind, cid, owner, data):
        super()._row(at, kind, cid, row_owner(owner), data)

    def _fold_accepts(self, ts, kind, cid, owner, data):
        """Would the fold give this row a state effect? Not in `audit` and no new `problems` (an invalid link is a problem)."""
        f0 = F.fold(self.rows, ts)
        trial = self.rows + [{"seq": len(self.rows) + 1, "at": ts, "kind": kind, "claim_id": cid, "owner": row_owner(owner), "data": data}]
        f1 = F.fold(trial, ts)
        return not any(a[0] == len(trial) for a in f1.audit) and len(f1.problems) == len(f0.problems)

    def declare_ev(self, ts, owner, evidence, downstream, sev, succeeds=None, task=""):
        self.n += 1
        text = f"the build step {self.n} passes its check"
        data = {"critical": False, "irrev": False, "downstream": downstream, "text": text, "evidence": list(evidence),
                "reason": "", "claim_kind": "other"}
        if task:
            data["task"] = task
        if succeeds is not None:
            data["succeeds"] = f"c{succeeds}"
        try:
            c = self.m.declare(ts, owner, sev=sev, downstream=downstream, evidence=tuple(evidence), text=text, succeeds=succeeds,
                               claim_kind="other", task=task)
        except ValueError:
            self.m.expire(ts)
            c = None
        if succeeds is not None:
            fold_ok = self._fold_accepts(ts, "declared", f"c{len(self.m.claims) + (0 if c else 1)}", owner, data)
            assert fold_ok == (c is not None), ("succeeds acceptance differs", succeeds, c is not None, fold_ok)
            self.stats.hit("succeeds-declared" if c else "succeeds-refused")
        if c is None:
            return None
        self.sev_in[c.cid] = c.sev_in
        if succeeds is not None:
            self.sev_in[c.cid] = c.sev_in
        self._row(ts, "declared", f"c{c.cid}", owner, data)
        return c.cid

    def dispatch(self, ts, cid, caller):
        r = super().dispatch(ts, cid, caller)
        if r == "round_cap":
            self.stats.hit("round-cap-refused")
        return r

    def decide(self, ts, cid, option, successor=None):
        self.m.expire(ts)
        c = self.m.claims[cid]
        holdfix = c.decided in ("hold-step", "fix-full", "fix-staged") and c.state == "AWAITING_MAIN" and option in M.FIX_DECISIONS
        reaudit_ceiling = option == "re-audit" and c.cause == "ceiling"
        out = self.m.decision(ts, cid, option, containment=TEXT["containment"], revisit=TEXT["revisit"], successor=successor)
        data = dict(TEXT, chosen=option)
        if successor is not None:
            data["successor"] = f"c{successor}"
        fold_ok = self._fold_accepts(ts, "decision", f"c{cid}", "main", data)
        assert fold_ok == (out == "ok"), ("decision acceptance differs", cid, option, successor, out, fold_ok)
        self.stats.hit(f"decision-{option}-{'ok' if out == 'ok' else 'refused'}")
        if out != "ok":
            if successor is not None and option in M.FIX_DECISIONS and c.state in M.DECIDABLE:
                self.stats.hit("successor-refused")
            return False
        if successor is not None and option in M.FIX_DECISIONS:
            self.stats.hit("successor-linked")
            self.sev_in[successor] = self.m.claims[successor].sev_in
            if len(self.m.claims[successor].preds) > 1:
                self.stats.hit("successor-many")
            if self.m.claims[successor].state == "PASS":
                self.stats.hit("successor-pass")
        if holdfix:
            self.stats.hit("holdfix-ok")
        if reaudit_ceiling:
            self.stats.hit("reaudit-ceiling-ok")
        self._row(ts, "decision", f"c{cid}", "main", data)
        return True

    def handoff(self, ts, owner):
        """The author hand-off at the safety ceiling (`handed_to_main` cause `ceiling` = `Model.release_hold`)."""
        if M._is_main_owner(owner):
            return False
        self.m.expire(ts)
        live = bool((self.m.owner_hold.get(owner) or {}).get("live"))
        data = {"cause": "ceiling", "claims": []}
        fold_ok = self._fold_accepts(ts, "handed_to_main", None, owner, data)
        assert fold_ok == live, ("hand-off acceptance differs", owner, live, fold_ok)
        if not live:
            return False
        before = self.m.rounds_by_owner.get(owner, 0)
        self.m.release_hold(owner)
        if self.m.rounds_by_owner.get(owner, 0) < before:
            self.stats.hit("handoff-refund")
        self._row(ts, "handed_to_main", None, owner, data)
        return True

    def fail(self, ts, cid):
        """Dispatch, launch and two REFUTE votes: a quorate FAIL when the round opens (the cap may orphan it instead)."""
        self.dispatch(ts, cid, None)
        if self.m.claims[cid].state != "PENDING":
            return
        for seat in (0, 1, 2):
            self.launch(ts, cid)
        c = self.m.claims[cid]
        for seat in (0, 1):
            self.verdict(ts, cid, c.round, seat, "REFUTE", True, c.revision)

    def passed(self, ts, cid):
        self.dispatch(ts, cid, None)
        if self.m.claims[cid].state != "PENDING":
            return
        for seat in (0, 1, 2):
            self.launch(ts, cid)
        c = self.m.claims[cid]
        for seat in (0, 1):
            self.verdict(ts, cid, c.round, seat, "CONFIRM", True, c.revision)

    def compare(self, ts, tag="", allow_replay_ceiling=False):
        self.m.expire(ts)
        f = F.fold(self.rows, ts)
        assert D.snapshot_fold(f) == D.snapshot_model(self.m), f"{tag}: claims differ at {ts}"
        ref = lambda x: f"c{x}" if x else None
        want = {f"c{c.cid}": (c.decided, c.charged, c.charged_rev, c.unjudged_refunded, ref(c.succeeds), ref(c.successor),
                              [f"c{p}" for p in c.preds], row_owner(c.audit_owner),
                              {(row_owner(ao), tk or ""): v for (ao, tk), v in c.carried.items() if v}, c.task or "")
                for c in self.m.claims.values()}
        got = {cid: (c.decided, c.charged, c.charged_rev, c.unjudged_refunded, c.succeeds, c.successor, list(c.preds),
                     c.audit_owner, {k: v for k, v in c.carried.items() if v}, c.task or "")
               for cid, c in f.claims.items()}
        assert got == want, f"{tag}: issue 33 / C4 fields differ at {ts}: " + repr(
            {k: (got.get(k), want.get(k)) for k in set(got) | set(want) if got.get(k) != want.get(k)})
        rb_m = {row_owner(o): n for o, n in self.m.rounds_by_owner.items() if n}
        rb_f = {o: n for o, n in f.rounds_by_owner.items() if n}
        assert rb_f == rb_m, f"{tag}: rounds_by_owner differ at {ts}: fold {rb_f} model {rb_m}"
        debt_m = {(row_owner(ao), tk or ""): v for (ao, tk), v in self.m.debt.items() if v}
        debt_f = {(ao, tk or ""): v for (ao, tk), v in f.debt.items() if v}
        assert debt_f == debt_m, f"{tag}: debt differs at {ts}: fold {debt_f} model {debt_m}"
        lt_m = {(row_owner(ow), tk or ""): v for (ow, tk), v in self.m.lifetime.items() if v}
        lt_f = {(ow, tk or ""): v for (ow, tk), v in f.lifetime.items() if v}
        assert lt_f == lt_m, f"{tag}: lifetime differs at {ts}: fold {lt_f} model {lt_m}"
        i1 = {}
        for c in f.claims.values():
            if c.state not in F.CLOSED:
                if c.charged:
                    k = (c.audit_owner, c.task or "")
                    i1[k] = i1.get(k, 0) + c.charged
                for ck, amt in c.carried.items():
                    if amt:
                        i1[ck] = i1.get(ck, 0) + amt
        assert debt_f == i1, f"{tag}: I1 invariant violated at {ts}: debt={debt_f} expected={i1}"
        assert f.problems == [], f"{tag}: {f.problems}"
        for o, n in rb_m.items():
            if n >= M.MAX_ROUNDS:
                self.stats.hit("owner-at-cap")
        if not allow_replay_ceiling:
            assert not any(c.state == "ORPHANED" and c.cause == "ceiling" for c in self.m.claims.values())
        return f


def draw_evidence(rng):
    ev = rng.sample(POOL, rng.choice([1, 1, 2]))
    if rng.random() < 0.08:
        ev.append(rng.choice(ODD))
    return ev


def pick_successor(d, rng, c):
    later = [x for x in d.m.claims.values() if x.cid > c.cid]
    if not later or rng.random() < 0.1:
        return rng.choice(list(d.m.claims))         # anything, the model and the fold must refuse alike
    same = [x for x in later if x.downstream == c.downstream and x.state in ("PASS", "REGISTERED", "PENDING")]
    if c.decided == "hold-step":
        same = [x for x in same if x.state == "PASS"] or same      # 4a: only a PASS successor reopens a hold-step claim
    return rng.choice(same or later).cid


def run_trace(seed, steps, stats):
    rng = random.Random(seed)
    d = Driver(stats)
    ts = 0
    for _ in range(steps):
        ts += rng.choice([0, 1, 2, 5, 30, 200, 650])
        ids = list(d.m.claims)
        op = rng.choice(["declare", "declare", "succeeds", "dispatch", "launch", "verdict", "verdict", "verdict", "decide", "decide",
                         "decide", "handoff", "burst", "tick"])
        if op == "burst":                               # one owner opens several rounds: hits C4 round_cap without orphaning
            owner = rng.choice(OWNERS)
            for _ in range(rng.choice([2, 3, 4])):
                cid = d.declare_ev(ts, owner, draw_evidence(rng), rng.choice(DOWN), rng.choice([1, 2, 3]))
                d.dispatch(ts, cid, None)
        elif op == "declare" or not ids:
            d.declare_ev(ts, rng.choice(OWNERS), draw_evidence(rng), rng.choice(DOWN), rng.choice([1, 2, 3]))
        elif op == "succeeds":
            decided = [c for c in d.m.claims.values() if c.decided in M.FIX_DECISIONS]
            target = rng.choice(decided).cid if decided and rng.random() < 0.8 else rng.choice(ids)
            t = d.m.claims[target]
            owner = rng.choice((t.owner, "s1:main", "s1:b"))
            d.declare_ev(ts, owner, list(t.evidence) or draw_evidence(rng), t.downstream, rng.choice([1, 2]), succeeds=target)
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
                d.verdict(ts, cid, c.round, rng.choice(D.SEATS), rng.choice(("REFUTE", "CONFIRM", "CONFIRM", "INSUFF")), True, c.revision)
        elif op == "decide":
            rest = [i for i in ids if d.m.claims[i].state in M.DECIDABLE]
            cid = rng.choice(rest) if rest and rng.random() < 0.9 else rng.choice(ids)
            option = rng.choice(OPTIONS)
            succ = pick_successor(d, rng, d.m.claims[cid]) if option in M.FIX_DECISIONS and rng.random() < 0.6 else None
            d.decide(ts, cid, option, succ)
        elif op == "handoff":
            d.handoff(ts, rng.choice(("s1:a", "s1:b")))
        else:
            d.m.expire(ts)
        d.compare(ts, f"seed {seed}")
    return d


class TestRandomParity(unittest.TestCase):
    def test_random_traces_agree_on_acceptance_refunds_links_and_the_round_cap(self):
        stats = Stats()
        for seed in range(150):
            run_trace(seed, 60, stats)
        for k in ("decision-fix-full-ok", "decision-fix-full-refused", "decision-hold-step-ok", "decision-re-audit-ok",
                  "decision-re-audit-refused", "successor-linked", "successor-refused", "successor-pass", "succeeds-declared",
                  "succeeds-refused", "handoff-refund", "owner-at-cap", "round-cap-refused", "successor-many"):
            # the explicit-ceiling replay re-audit with room and the 4a hold-step fix are driven in TestScriptedParity
            self.assertGreater(stats.get(k, 0), 2, (k, dict(sorted(stats.items()))))


class TestScriptedParity(unittest.TestCase):
    """The rare paths a random trace reaches seldom, each compared at every step."""

    def failed_main_claims(self, d, n, evidence=("cmd:pytest -q",), ts=1):
        out = []
        for _ in range(n):
            cid = d.declare_ev(ts, "s1:main", evidence, "dstream-a", 2)
            d.fail(ts, cid)
            d.compare(ts)
            out.append(cid)
        return out

    def test_one_pass_successor_closes_at_most_preds_max_and_refunds_each_once(self):
        d = Driver()
        preds = self.failed_main_claims(d, M.PREDS_MAX + 1)
        self.assertTrue(all(d.m.claims[p].state == "FAIL" for p in preds))
        s = d.declare_ev(2, "s1:main", ("cmd:pytest -q",), "dstream-a", 1)
        d.passed(2, s)
        d.compare(2)
        self.assertEqual(d.m.claims[s].state, "PASS")
        before = d.m.rounds_by_owner["s1:main"]
        got = [d.decide(3, p, "fix-full", s) for p in preds]
        d.compare(3)
        self.assertEqual(got, [True] * M.PREDS_MAX + [False])
        self.assertEqual(d.m.rounds_by_owner["s1:main"], before - M.PREDS_MAX)    # each predecessor's own round, once
        self.assertEqual(len(d.m.claims[s].preds), M.PREDS_MAX)

    def test_a_second_predecessor_without_shared_evidence_is_refused_alike(self):
        d = Driver()
        p1, = self.failed_main_claims(d, 1, ("cmd:pytest -q",))
        p2, = self.failed_main_claims(d, 1, ("out/a.log",))
        s = d.declare_ev(2, "s1:main", ("cmd:pytest -q",), "dstream-a", 1)
        d.passed(2, s)
        self.assertEqual([d.decide(3, p1, "fix-full", s), d.decide(3, p2, "fix-full", s)], [True, False])
        d.compare(3)

    def test_non_string_evidence_is_no_overlap_on_both_sides(self):
        """LOW model successor_ok: an int or dict item shared by both claims is no evidence overlap (the fold's `_ev`)."""
        for odd in ODD:
            with self.subTest(odd=odd):
                d = Driver()
                p1, = self.failed_main_claims(d, 1, ("cmd:pytest -q",))
                p2, = self.failed_main_claims(d, 1, ("out/b.log", odd))
                s = d.declare_ev(2, "s1:main", ("cmd:pytest -q", odd), "dstream-a", 1)
                d.passed(2, s)
                self.assertTrue(d.decide(3, p1, "fix-full", s))
                self.assertFalse(d.decide(3, p2, "fix-full", s))          # only the non-string item is shared
                d.compare(3)

    def test_hold_step_then_fix_naming_a_pass_successor(self):
        d = Driver()
        p, = self.failed_main_claims(d, 1)
        self.assertTrue(d.decide(2, p, "hold-step"))
        s = d.declare_ev(3, "s1:main", ("cmd:pytest -q",), "dstream-a", 1)
        self.assertFalse(d.decide(3, p, "fix-full", s))                   # not PASS yet: hold_fix_open needs a PASS successor
        d.passed(3, s)
        self.assertFalse(d.decide(4, p, "fix-full"))                       # no successor: still already decided
        self.assertTrue(d.decide(4, p, "fix-staged", s))
        d.compare(4)
        self.assertEqual(d.m.claims[p].state, "CORRECTED")

    def test_never_audited_hand_off_releases_current_rev_only(self):
        d = Driver()
        c = d.declare_ev(1, "s1:a", ("cmd:pytest -q",), "dstream-a", 2)
        d.dispatch(1, c, None)
        d.compare(1)
        self.assertEqual(d.m.rounds_by_owner["s1:a"], 1)
        self.assertEqual(d.amend(2, c, "s1:a", "revised text", "clarify", None, None, None), "ok")
        d.dispatch(3, c, None)
        d.compare(3)
        self.assertEqual((d.m.claims[c].charged, d.m.claims[c].charged_rev), (2, 1))
        self.assertTrue(d.handoff(4, "s1:a"))
        d.compare(4)
        self.assertEqual((d.m.claims[c].state, d.m.claims[c].cause, d.m.claims[c].audit_owner),
                         ("ORPHANED", "never-audited", "s1:main"))
        self.assertEqual((d.m.claims[c].charged, d.m.claims[c].charged_rev), (1, 0))
        self.assertEqual(d.m.rounds_by_owner.get("s1:a", 0), 0)
        self.assertEqual(d.m.rounds_by_owner.get("s1:main", 0), 1)
        self.assertTrue(d.decide(5, c, "re-audit"))
        d.compare(5)
        self.assertEqual((d.m.claims[c].state, d.m.claims[c].audit_owner), ("REGISTERED", "s1:main"))

    def test_round_cap_refuses_without_orphan_and_explicit_ceiling_replay_reaudits_with_room(self):
        d = Driver()
        cids = [d.declare_ev(1, "s1:a", (f"out/{i}.log",), None, 1) for i in range(M.MAX_ROUNDS + 1)]
        for cid in cids[:-1]:
            self.assertEqual(d.dispatch(1, cid, None), "ok")
        self.assertEqual(d.dispatch(1, cids[-1], None), "round_cap")
        d.compare(1)
        last = cids[-1]
        self.assertEqual((d.m.claims[last].state, d.m.claims[last].cause), ("REGISTERED", ""))
        # Explicit historic `ceiling` replay arm: ORPHANED(ceiling) and re-audit allowed only with room
        self.assertTrue(d.m.replay_ceiling(2, last))
        d._row(2, "ceiling", f"c{last}", "s1:a", {"round": 1})
        d.compare(2, allow_replay_ceiling=True)
        self.assertEqual((d.m.claims[last].state, d.m.claims[last].cause), ("ORPHANED", "ceiling"))
        self.assertFalse(d.decide(3, last, "re-audit"))                    # no room: refused alike
        for seat in (0, 1, 2):
            d.launch(3, cids[0])
        for seat in (0, 1):
            d.verdict(3, cids[0], 1, seat, "CONFIRM", True, 1)             # a PASS gives its round back
        d.compare(3, allow_replay_ceiling=True)
        self.assertEqual(d.m.claims[cids[0]].state, "PASS")
        self.assertTrue(d.decide(4, last, "re-audit"))
        d.compare(4, allow_replay_ceiling=True)
        self.assertEqual(d.m.claims[last].state, "REGISTERED")


class TestSuccessorOkPredicate(unittest.TestCase):
    """LOW (mutant M11): `pred.successor is None` in `successor_ok`. A predecessor that already has a successor is refused another one,
    in the fold and in the model, even when it would otherwise qualify. The decision path never reaches it (a CORRECTED claim is not
    decidable), so the predicate is pinned directly."""

    def test_a_predecessor_with_a_successor_is_refused_a_second_one(self):
        d = Driver()
        p = d.declare_ev(1, "s1:main", ("cmd:pytest -q",), "dstream-a", 2)
        d.fail(1, p)
        s1 = d.declare_ev(2, "s1:main", ("cmd:pytest -q",), "dstream-a", 1)
        d.passed(2, s1)
        s2 = d.declare_ev(2, "s1:main", ("cmd:pytest -q",), "dstream-a", 1)
        d.passed(2, s2)
        self.assertTrue(d.decide(3, p, "fix-full", s1))
        f = d.compare(3)
        self.assertEqual((f.claims[f"c{p}"].successor, d.m.claims[p].successor), (f"c{s1}", s1))
        self.assertFalse(f.successor_ok(f.claims[f"c{p}"], f"c{s2}", "fix-full"))
        self.assertFalse(d.m.successor_ok(d.m.claims[p], s2, "fix-full"))
        # the same predicate with the link removed is accepted: the only refusing condition is the existing successor
        f.claims[f"c{p}"].successor = None
        f.claims[f"c{p}"].state = "FAIL"
        d.m.claims[p].successor = None
        d.m.claims[p].state = "FAIL"
        self.assertTrue(f.successor_ok(f.claims[f"c{p}"], f"c{s2}", "fix-full"))
        self.assertTrue(d.m.successor_ok(d.m.claims[p], s2, "fix-full"))


def _replay_ledger_on_model(rows, now=None):
    """Replay a recorded ledger row list through `M.Model()` for fold-vs-model parity."""
    m = M.Model()
    id_map = {}
    last_at = 0.0
    for r in F.usable_rows(rows):
        at = r["at"] if r.get("at") is not None else last_at
        at = max(last_at, at)
        last_at = at
        m.expire(at)
        k, cid, owner, d = r["kind"], r.get("claim_id"), r.get("owner") or "", r.get("data") or {}
        if k == "declared":
            mcid = len(m.claims) + 1
            id_map[cid] = mcid
            sup = id_map.get(d["supersedes"]) if isinstance(d.get("supersedes"), str) else None
            suc = id_map.get(d["succeeds"]) if isinstance(d.get("succeeds"), str) else None
            ext_inh = d.get("ext_inherit") if isinstance(d.get("ext_inherit"), dict) else None
            c = m.declare(
                at, owner,
                critical=bool(d.get("critical")), irrev=bool(d.get("irrev")),
                sev=1, downstream=d.get("downstream"),
                supersedes=sup, caller=owner, label=d.get("label"),
                text=d.get("text") or "", reason=d.get("reason") or "",
                ext_ref=d.get("ext_ref"), ext=ext_inh,
                evidence=tuple(S.as_list(d.get("evidence"))),
                claim_kind=d.get("claim_kind") or "other",
                succeeds=suc,
                task=d["task"] if "task" in d and isinstance(d["task"], str) else "",
                evidence_hash=dict(S.as_dict(d.get("evidence_hash"))),
            )
            if "task" not in d or not isinstance(d["task"], str):
                c.task = None
        elif k == "amended":
            mc = id_map.get(cid)
            if mc is not None and mc in m.claims:
                ev = tuple(S.as_list(d["evidence"])) if "evidence" in d else None
                m.amend(at, mc, caller=owner, text=d.get("text"), reason=d.get("reason", ""),
                        critical=d.get("critical"), irrev=d.get("irrev"),
                        downstream=d.get("downstream"), evidence=ev, claim_kind=d.get("claim_kind"))
                if "evidence" in d or "evidence_hash" in d:
                    m.claims[mc].evidence_hash = dict(S.as_dict(d.get("evidence_hash")))
        elif k == "dispatched":
            mc = id_map.get(cid)
            if mc is not None and mc in m.claims and d.get("round", 1) == 1:
                c = m.claims[mc]
                if c.state == "REGISTERED":
                    m.open_round(c, 1, at)
        elif k == "ceiling":
            mc = id_map.get(cid)
            if mc is not None and mc in m.claims:
                m.replay_ceiling(at, mc)
        elif k == "reviewer_launched":
            mc = id_map.get(cid)
            if mc is not None and mc in m.claims:
                c = m.claims[mc]
                if c.state == "PENDING" and d.get("revision") in (None, c.revision):
                    rnd = d.get("round", c.round)
                    if d.get("vote") is True:
                        if c.charge_due and rnd == c.round:
                            if m.at_cap(c, {}):
                                continue
                            c.charge_due = False
                            m._charge(c)
                        c.votes[rnd] = c.votes.get(rnd, 0) + 1
                        c.launched.add(rnd)
        elif k == "verdict":
            mc = id_map.get(cid)
            if mc is not None and mc in m.claims:
                c = m.claims[mc]
                finding = d.get("finding")
                if isinstance(finding, dict):
                    try:
                        sev = S.severity([finding], c.critical, c.irrev)
                    except Exception:
                        sev = 1
                    c.sev_in = max(c.sev_in, sev)
                m.verdict(at, mc, d.get("round"), d.get("seat"), d.get("verdict"),
                          prompt_ok=(d.get("prompt_ok") is True), rev=d.get("revision"), finding=finding)
        elif k == "withdrawn":
            mc = id_map.get(cid)
            if mc is not None:
                m.withdraw(at, mc, caller=owner, reason=d.get("reason", ""))
        elif k == "pass_pinned":
            mc = id_map.get(cid)
            if mc is not None:
                m.pin(at, mc)
        elif k == "handed_to_main":
            cause = d.get("cause")
            if cause == "main-stop":
                mc = id_map.get(cid)
                if mc is not None and mc in m.claims:
                    c = m.claims[mc]
                    if not m._live(c.owner) and c.state not in M.CLOSED:
                        if (c.state == "FAIL" and (c.sev >= 2 or m.blocking(c))) or c.state == "UNRESOLVED":
                            m._set(c, "AWAITING_MAIN", "handed-main")
                            m._handoff_claim(c)
            elif cause in ("c1", "t4", "ceiling", "idle-after-report", "needs-main"):
                if m._live(owner):
                    m.release_hold(owner)
        elif k == "closed_disposition":
            if m._live(owner):
                for disp in S.as_list(d.get("dispositions")):
                    if not isinstance(disp, dict):
                        continue
                    mc = id_map.get(disp.get("claim_id"))
                    if mc is None or mc not in m.claims:
                        continue
                    c = m.claims[mc]
                    if c.owner != owner or c.state != "FAIL" or m.blocking(c):
                        continue
                    act = disp.get("action")
                    if act == "corrected" and c.sev == 2:
                        m.corrected(at, mc)
                    elif act == "acknowledged" and c.sev == 1:
                        m.acknowledged(at, mc)
                    elif act == "refuted" and c.sev in (1, 2):
                        m.refuted(at, mc, ref=r.get("seq"))
                if d.get("state") != "waiting":
                    m.owner_hold[owner]["live"] = False
        elif k == "hold_opened_author":
            if owner and not M._is_main_owner(owner) and owner not in m.owner_hold:
                m.owner_hold[owner] = {"opened": at, "blocks": 0, "stops": 0, "live": True}
        elif k == "hold_block":
            if m._live(owner):
                h = m.owner_hold[owner]
                h["stops"] += 1
                if not (d.get("kind") == "author-round-open" and not d.get("idle")):
                    h["blocks"] += 1
        elif k == "decision":
            mc = id_map.get(cid)
            if mc is not None and mc in m.claims:
                c = m.claims[mc]
                chosen = d.get("chosen")
                if chosen == "re-audit":
                    if m.reaudit_open(c, m):
                        m._reaudit(c)
                else:
                    succ = id_map.get(d["successor"]) if isinstance(d.get("successor"), str) else None
                    ref_opt = next((o for o in S.as_list(d.get("options")) if isinstance(o, dict) and o.get("option") == "refute"), None)
                    m.decision(at, mc, chosen, dtype=d.get("downstream_type"),
                               containment=d.get("containment"), revisit=d.get("revisit"),
                               successor=succ, reason=(ref_opt or {}).get("reason"))
        elif k == "hold_opened_step":
            mc = id_map.get(cid)
            typ = d.get("type")
            if mc is not None and mc in m.claims and isinstance(typ, str) and typ:
                c = m.claims[mc]
                if c.state not in M.CLOSED:
                    if d.get("source") == "decision" and c.decided == "hold-step" and c.dtype == typ:
                        c.step[typ] = {"opened": at, "blocks": 0, "state": "open"}
                    elif d.get("source") == "deny" and typ not in c.step:
                        c.step[typ] = {"opened": at, "blocks": 0, "state": "open"}
        elif k == "hold_opened_main":
            mc = id_map.get(cid)
            if mc is not None and mc in m.claims:
                c = m.claims[mc]
                if c.mhold is None and not c.mhold_done and not c.decided and c.state in ("AWAITING_MAIN", "ORPHANED"):
                    if not (c.state == "ORPHANED" and not m.blocking(c)):
                        c.mhold = {"blocks": 0}
        elif k == "main_block":
            target = d.get("target")
            mc = id_map.get(cid)
            if mc is not None and mc in m.claims and target not in (None, "reject", "register"):
                c = m.claims[mc]
                if target == "main" and c.mhold is not None:
                    c.mhold["blocks"] += 1
                elif target in c.step and c.step[target]["state"] == "open":
                    c.step[target]["blocks"] += 1
        elif k == "hold_expired":
            mc = id_map.get(cid)
            typ = d.get("type")
            if mc is not None and mc in m.claims and isinstance(typ, str):
                c = m.claims[mc]
                h = c.step.get(typ)
                if h is not None and h["state"] == "open" and d.get("cause") == "c3" and h["blocks"] >= M.HOLD_BLOCKS:
                    m._step_expire(c, typ)
        elif k == "discuss":
            mc = id_map.get(cid)
            if mc is not None and mc in m.claims and d.get("cause") == "c3":
                c = m.claims[mc]
                if c.mhold is not None and c.mhold["blocks"] >= M.HOLD_BLOCKS:
                    c.mhold, c.mhold_done = None, True
                    m._set(c, "ORPHANED", "no-decision")
    if now is not None:
        m.expire(max(last_at, now))
    return m, id_map


class TestC4CarriedReplayAndC2Parity(unittest.TestCase):
    """ parity rows (RT-33, RT-43, RT-46, ): carried hand-off at ORPHANED and release at CLOSED across
    {T1 idle, owner end, capped-then-T1} x {carried non-empty}, explicit-ceiling carried move once, recorded-ledger
    replay parity, and c2_state round-skip parity."""

    def test_carried_handoff_at_orphaned_and_release_at_closed(self):
        # 1. T1 idle x carried non-empty (both predecessor handed -> (s1:main, t1) and not handed -> (s1:a, t1))
        for handed in (False, True):
            with self.subTest(case="T1_idle", pred_handed=handed):
                d = Driver()
                p = d.declare_ev(1, "s1:a", ("cmd:pytest -q",), "dstream-a", 2, task="t1")
                d.fail(1, p)
                if handed:
                    d.handoff(2, "s1:a")
                k_pred = ("s1:main" if handed else "s1:a", "t1")
                d.decide(3, p, "fix-full")
                s = d.declare_ev(4, "s1:main" if handed else "s1:a", ("cmd:pytest -q",), "dstream-a", 1, succeeds=p, task="t1")
                f_link = d.compare(4, "link")
                self.assertEqual(f_link.claims[f"c{s}"].carried, {k_pred: 1})
                sum_before = sum(f_link.debt.values())
                t_idle = 4 + M.T_IDLE + 5
                f_orph = d.compare(t_idle, "t1_idle")
                self.assertEqual((f_orph.claims[f"c{s}"].state, f_orph.claims[f"c{s}"].cause), ("ORPHANED", "never-dispatched"))
                self.assertEqual(f_orph.claims[f"c{s}"].carried, {("s1:main", "t1"): 1})
                if not handed:
                    self.assertEqual(f_orph.debt.get(("s1:a", "t1"), 0), 0)
                self.assertEqual(f_orph.debt.get(("s1:main", "t1"), 0), 1)
                self.assertEqual(sum(f_orph.debt.values()), sum_before)
                # Close ORPHANED claim -> carried released
                self.assertTrue(d.decide(t_idle + 1, s, "defer"))
                f_closed = d.compare(t_idle + 1, "closed")
                self.assertEqual(f_closed.claims[f"c{s}"].state, "DEFERRED")
                self.assertEqual(f_closed.claims[f"c{s}"].carried, {})
                self.assertEqual(f_closed.debt.get(("s1:main", "t1"), 0), 0)

        # 2. Owner end x carried non-empty (pred_owner carries from (pred_owner, t1))
        for pred_owner in ("s1:a", "s1:b"):
            with self.subTest(case="owner_end", pred_owner=pred_owner):
                d = Driver()
                p = d.declare_ev(1, pred_owner, ("cmd:pytest -q",), "dstream-a", 2, task="t1")
                d.fail(1, p)
                d.decide(2, p, "fix-full")
                s = d.declare_ev(3, pred_owner, ("cmd:pytest -q",), "dstream-a", 1, succeeds=p, task="t1")
                f_link = d.compare(3, "owner_end link")
                self.assertEqual(f_link.claims[f"c{s}"].carried, {(pred_owner, "t1"): 1})
                sum_before = sum(f_link.debt.values())
                self.assertTrue(d.handoff(4, pred_owner))
                f_end = d.compare(4, "owner_end handoff")
                self.assertEqual((f_end.claims[f"c{s}"].state, f_end.claims[f"c{s}"].cause), ("ORPHANED", "never-dispatched"))
                self.assertEqual(f_end.claims[f"c{s}"].carried, {("s1:main", "t1"): 1})
                self.assertEqual(f_end.debt.get((pred_owner, "t1"), 0), 0)
                self.assertEqual(f_end.debt.get(("s1:main", "t1"), 0), 1)
                self.assertEqual(sum(f_end.debt.values()), sum_before)
                self.assertTrue(d.decide(5, s, "defer"))
                f_closed = d.compare(5, "owner_end closed")
                self.assertEqual(f_closed.claims[f"c{s}"].carried, {})
                self.assertEqual(sum(f_closed.debt.values()), 0)

        # 3. Capped-then-T1 x carried non-empty
        d = Driver()
        for i in range(M.MAX_ROUNDS):
            mc = d.declare_ev(1, "s1:main", (f"out/m{i}.log",), None, 1, task="t1")
            self.assertEqual(d.dispatch(1, mc, None), "ok")
        p = d.declare_ev(2, "s1:a", ("cmd:pytest -q",), "dstream-a", 2, task="t1")
        d.fail(2, p)
        d.decide(3, p, "fix-full")
        s = d.declare_ev(4, "s1:main", ("cmd:pytest -q",), "dstream-a", 1, succeeds=p, task="t1")
        self.assertEqual(d.dispatch(5, s, None), "round_cap")
        f_cap = d.compare(5, "capped_then_T1 cap")
        self.assertEqual(f_cap.claims[f"c{s}"].state, "REGISTERED")
        self.assertEqual(f_cap.claims[f"c{s}"].carried, {("s1:a", "t1"): 1})
        sum_before = sum(f_cap.debt.values())
        t_idle = 5 + M.T_IDLE + 5
        f_t1 = d.compare(t_idle, "capped_then_T1 idle")
        self.assertEqual((f_t1.claims[f"c{s}"].state, f_t1.claims[f"c{s}"].cause), ("ORPHANED", "never-dispatched"))
        self.assertEqual(f_t1.claims[f"c{s}"].carried, {("s1:main", "t1"): 1})
        self.assertEqual(f_t1.debt.get(("s1:a", "t1"), 0), 0)
        self.assertEqual(f_t1.debt.get(("s1:main", "t1"), 0), M.MAX_ROUNDS + 1)
        self.assertEqual(sum(f_t1.debt.values()), sum_before)
        self.assertTrue(d.decide(t_idle + 1, s, "defer"))
        f_closed = d.compare(t_idle + 1, "capped_then_T1 closed")
        self.assertEqual(f_closed.claims[f"c{s}"].carried, {})
        self.assertEqual(f_closed.debt.get(("s1:main", "t1"), 0), M.MAX_ROUNDS)

    def test_explicit_ceiling_row_moves_carried_once(self):
        d = Driver()
        p = d.declare_ev(1, "s1:a", ("cmd:pytest -q",), "dstream-a", 2, task="t1")
        d.fail(1, p)
        d.decide(2, p, "fix-full")
        s = d.declare_ev(3, "s1:a", ("cmd:pytest -q",), "dstream-a", 1, succeeds=p, task="t1")
        f_before = d.compare(3, "before explicit ceiling")
        self.assertEqual(f_before.debt.get(("s1:a", "t1"), 0), 1)
        self.assertEqual(f_before.debt.get(("s1:main", "t1"), 0), 0)

        self.assertTrue(d.m.replay_ceiling(4, s))
        d._row(4, "ceiling", f"c{s}", "s1:a", {"round": 1})
        f_once = d.compare(4, "after explicit ceiling", allow_replay_ceiling=True)
        self.assertEqual((f_once.claims[f"c{s}"].state, f_once.claims[f"c{s}"].cause), ("ORPHANED", "ceiling"))
        self.assertEqual(f_once.claims[f"c{s}"].carried, {("s1:main", "t1"): 1})
        self.assertEqual(f_once.debt.get(("s1:a", "t1"), 0), 0)
        self.assertEqual(f_once.debt.get(("s1:main", "t1"), 0), 1)

        # Second explicit ceiling row on already-ORPHANED claim is a no-op (moved once)
        self.assertFalse(d.m.replay_ceiling(5, s))
        d._row(5, "ceiling", f"c{s}", "s1:a", {"round": 1})
        f_twice = d.compare(5, "second explicit ceiling", allow_replay_ceiling=True)
        self.assertEqual(f_twice.debt.get(("s1:a", "t1"), 0), 0)
        self.assertEqual(f_twice.debt.get(("s1:main", "t1"), 0), 1)

        self.assertTrue(d.decide(6, s, "defer"))
        f_closed = d.compare(6, "explicit ceiling closed")
        self.assertEqual(f_closed.debt.get(("s1:main", "t1"), 0), 0)
        self.assertEqual(f_closed.claims[f"c{s}"].carried, {})

    def test_replay_every_recorded_ledger_parity(self):
        base = os.path.join(TESTS_DIR, "fixtures", "claim_audit")
        ledgers = []
        run2_path = os.path.join(base, "run2_89e8a9ea_ledger.jsonl")
        with open(run2_path, encoding="utf-8") as fh:
            ledgers.append(("run2_89e8a9ea_ledger.jsonl", [json.loads(ln) for ln in fh if ln.strip()], None))
        for path in sorted(glob.glob(os.path.join(base, "**", "*.json"), recursive=True)):
            with open(path, encoding="utf-8") as fh:
                doc = json.load(fh)
            if isinstance(doc, dict) and "ledger" in doc:
                ledgers.append((os.path.relpath(path, base), doc["ledger"], doc.get("now")))
        self.assertGreater(len(ledgers), 200)
        self.assertIn("replay/hold-ceiling-five-stops.json", [name for name, _, _ in ledgers])

        sch = S.schema()
        old_hold = list(sch["hold_types"])
        sch["hold_types"] = list(sch["downstream_known"])
        try:
            for name, rows, now in ledgers:
                with self.subTest(ledger=name):
                    f = F.fold(rows, now)
                    self.assertEqual(f.problems, [], name)
                    m, id_map = _replay_ledger_on_model(rows, now)
                    f_debt = {(ao, tk or ""): v for (ao, tk), v in f.debt.items() if v}
                    m_debt = {k: v for k, v in m.debt.items() if v}
                    self.assertEqual(f_debt, m_debt, name)
                    f_lt = {(ow, tk or ""): v for (ow, tk), v in f.lifetime.items() if v}
                    m_lt = {k: v for k, v in m.lifetime.items() if v}
                    self.assertEqual(f_lt, m_lt, name)
                    for cid, fc in f.claims.items():
                        mc = m.claims[id_map[cid]]
                        f_tup = (fc.state, fc.cause, fc.round, fc.quorate, fc.sev, fc.revision, fc.decided,
                                 fc.charged, fc.charged_rev, fc.audit_owner, fc.carried, fc.pinned, fc.contain)
                        m_tup = (mc.state, mc.cause, mc.round, mc.quorate, mc.sev, mc.revision, mc.decided,
                                 mc.charged, mc.charged_rev, mc.audit_owner, mc.carried, mc.pinned, mc.contain)
                        self.assertEqual(f_tup, m_tup, (name, cid))
        finally:
            sch["hold_types"] = old_hold

    def test_c2_state_round_skip_parity(self):
        m = M.Model()
        rows = []
        seq = 0

        def add_row(at, kind, cid, owner, data):
            nonlocal seq
            seq += 1
            rows.append({"seq": seq, "at": at, "kind": kind, "claim_id": cid, "owner": owner, "data": data})

        def assert_c2_eq(tag):
            got = F.c2_state(rows, owner="s1:d")
            want = {"run": m.c2_run, "spent": m.c2_run >= M.C2_CAP, "bypass_written": m.c2_bypass}
            self.assertEqual(got, want, tag)

        c_done = m.declare(1, "s1:main", text="closed claim for denied-round", evidence=("cmd:pytest -q",))
        add_row(1, "declared", "c1", "s1:main", {"claim_kind": "other", "text": c_done.text})
        self.assertEqual(m.dispatch(1, c_done.cid, "s1:main"), "ok")
        add_row(1, "dispatched", "c1", "s1:main", {"round": 1})
        m.verdict(1, c_done.cid, 1, 0, "CONFIRM")
        add_row(1, "verdict", "c1", "s1:main", {"round": 1, "revision": 1, "seat": "s0", "verdict": "CONFIRM", "prompt_ok": True})
        m.verdict(1, c_done.cid, 1, 1, "CONFIRM")
        add_row(1, "verdict", "c1", "s1:main", {"round": 1, "revision": 1, "seat": "s1", "verdict": "CONFIRM", "prompt_ok": True})
        c = m.declare(1, "s1:d", text="c2 round skip claim", evidence=("cmd:pytest -q",))
        add_row(1, "declared", "c2", "s1:d", {"claim_kind": "other", "text": c.text})
        # 5 round refusals on a closed claim: neither model nor fold spends C2
        for i in range(5):
            out = m.launch(2 + i, c_done.cid, conforming=True, proved=True)
            self.assertEqual(out, "denied-round")
            self.assertEqual(m.c2_for_launch(2 + i, out), "allow")
            add_row(2 + i, "launch_denied", "c1", "s1:d", {"kind": "round", "call": f"rnd-{i}"})
            assert_c2_eq(f"round-{i}")
        self.assertEqual(m.c2_run, 0)

        # Open round 1 -> non-round launch refusals spend C2 up to cap and then bypass once
        self.assertEqual(m.dispatch(10, c.cid, "s1:d"), "ok")
        add_row(10, "dispatched", "c2", "s1:d", {"round": 1})
        for i in range(M.C2_CAP):
            out = m.launch(11 + i, c.cid, conforming=False, proved=True)
            self.assertEqual(out, "denied-mismatch")
            self.assertEqual(m.c2_for_launch(11 + i, out), "deny")
            add_row(11 + i, "launch_denied", "c2", "s1:d", {"kind": "prompt_mismatch", "call": f"pm-{i}"})
            assert_c2_eq(f"mismatch-{i}")
        self.assertEqual(m.c2_run, M.C2_CAP)

        # Bypass episode triggered by counted mismatch; round refusal while spent does not reset or alter bypass
        out_byp = m.launch(15, c.cid, conforming=False, proved=True)
        self.assertEqual(m.c2_for_launch(15, out_byp), "allow-bypass")
        add_row(15, "bypass", None, "s1:d", {"kind": "prompt_mismatch", "call": "pm-byp"})
        assert_c2_eq("bypass")

        # Vote launch resets C2 on both sides
        out_v = m.launch(16, c.cid, conforming=True, proved=True)
        self.assertEqual(out_v, "vote")
        self.assertEqual(m.c2_for_launch(16, out_v), "allow")
        add_row(16, "reviewer_launched", "c1", "s1:d", {"round": 1, "vote": True, "launcher": "claim-audit-dispatcher"})
        assert_c2_eq("reset-vote")

        # Recorded run2 ledger: seqs 239, 240, 246 are launch_denied(round) for a1ca0426aae665acd
        run2_path = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "run2_89e8a9ea_ledger.jsonl")
        with open(run2_path, encoding="utf-8") as fh:
            run2_rows = [json.loads(ln) for ln in fh if ln.strip()]
        round_owner = "89e8a9ea-7759-4449-9704-1945ee934e16:a1ca0426aae665acd"
        self.assertEqual(F.c2_state(run2_rows, owner=round_owner), {"run": 0, "spent": False, "bypass_written": False})
        self.assertEqual(F.c2_state(run2_rows), {"run": 1, "spent": False, "bypass_written": False})


if __name__ == "__main__":
    unittest.main()
