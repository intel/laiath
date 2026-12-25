#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
C4 open audit debt, clamped release, carried transfer with inherited audit_owner, C9 lifetime, hand-off move, and I1.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_c4_debt.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_c4_debt.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_schema as S  # noqa: E402

SESSION = "s1"
OWNER = f"{SESSION}:a1"
OTHER = f"{SESSION}:a2"
MAIN = f"{SESSION}:main"
T0 = 10_000.0
T1 = S.const("T1_idle_s")
T2 = S.const("T2_round_s")
C4 = S.const("C4_rounds_per_owner")
FINDING = {
    1: {"scope": "wording", "impact": "none", "cost": "S"},
    2: {"scope": "core", "impact": "part", "cost": "S"},
    3: {"scope": "core", "impact": "irreversible", "cost": "M"},
}
_NO_TASK = object()


class Led:
    def __init__(self):
        self.rows = []

    def add(self, kind, cid, at, owner=OWNER, **data):
        self.rows.append({"seq": len(self.rows) + 1, "at": at, "kind": kind, "claim_id": cid, "owner": owner, "data": data})
        return self

    def declared(self, cid, at=T0, owner=OWNER, task="t1", downstream="none", **kw):
        d = {"claim_kind": "other", "text": f"text of {cid}", "evidence": ["a.py"], "downstream": downstream}
        if task is not _NO_TASK:
            d["task"] = task
        d.update(kw)
        return self.add("declared", cid, at, owner, **d)

    def dispatch(self, cid, at=T0 + 1, owner=OWNER):
        return self.add("dispatched", cid, at, owner, round=1)

    def vote_launch(self, cid, at=T0 + 1, owner=OWNER, rnd=1, rev=1, vote=True):
        return self.add("reviewer_launched", cid, at, owner, round=rnd, revision=rev, launcher="claim-audit-dispatcher", vote=vote)

    def pending(self, cid, at=T0, owner=OWNER, task="t1", downstream="none", with_vote=True, **kw):
        self.declared(cid, at, owner, task=task, downstream=downstream, **kw)
        self.dispatch(cid, at + 1, owner)
        if with_vote:
            self.vote_launch(cid, at + 1, owner, rnd=1, rev=1, vote=True)
        return self

    def verdicts(self, cid, at, vs, sev=2, owner=OWNER, rnd=1, rev=1):
        for i, v in enumerate(vs):
            d = {"round": rnd, "revision": rev, "seat": f"s{i}", "verdict": v, "prompt_ok": True}
            if v != "CONFIRM":
                d["finding"] = FINDING[sev]
            self.add("verdict", cid, at + i, owner, **d)
        return self

    def passed(self, cid, at=T0, owner=OWNER, task="t1", downstream="none", **kw):
        self.pending(cid, at, owner, task=task, downstream=downstream, **kw)
        return self.verdicts(cid, at + 2, ["CONFIRM", "CONFIRM"], owner=owner)

    def fail(self, cid, sev=2, at=T0, owner=OWNER, task="t1", downstream="none", **kw):
        self.pending(cid, at, owner, task=task, downstream=downstream, **kw)
        return self.verdicts(cid, at + 2, ["REFUTE", "REFUTE"], sev=sev, owner=owner)


def assert_i1(testcase, fold):
    expected = {}
    for c in fold.claims.values():
        if c.state not in F.CLOSED:
            k = (c.audit_owner, c.task or "")
            if c.charged:
                expected[k] = expected.get(k, 0) + c.charged
            for ck, amt in c.carried.items():
                if amt:
                    expected[ck] = expected.get(ck, 0) + amt
    for k in set(fold.debt) | set(expected):
        testcase.assertEqual(fold.debt.get(k, 0), expected.get(k, 0), f"I1 mismatch for key {k}")
        testcase.assertGreaterEqual(fold.debt.get(k, 0), 0)
    owner_sum = {}
    for (ow, _tk), v in fold.debt.items():
        owner_sum[ow] = owner_sum.get(ow, 0) + v
    testcase.assertEqual(fold.rounds_by_owner, owner_sum)


class TestC4DebtAndTransfer(unittest.TestCase):
    def test_release_per_cause(self):
        # 1. Each close cause releases charged debt to 0
        cases = (
            ("PASS_quorum", lambda led: led.passed("c1", T0, OWNER, task="t1")),
            ("DEFERRED_defer", lambda led: led.fail("c1", 2, T0, MAIN, task="t1").add("decision", "c1", T0 + 10, MAIN, chosen="defer")),
            ("DEFERRED_contain", lambda led: led.fail("c1", 2, T0, MAIN, task="t1").add("decision", "c1", T0 + 10, MAIN, chosen="contain")),
            ("DEFERRED_ack", lambda led: led.fail("c1", 1, T0, OWNER, task="t1").add("closed_disposition", None, T0 + 10, OWNER, state="done", dispositions=[{"claim_id": "c1", "action": "acknowledged"}])),
            ("CORRECTED_disp", lambda led: led.fail("c1", 2, T0, OWNER, task="t1").add("closed_disposition", None, T0 + 10, OWNER, state="done", dispositions=[{"claim_id": "c1", "action": "corrected"}])),
            ("DEFERRED_hook_rule_row", lambda led: led.fail("c1", 1, T0, OWNER, task="t1").add("handed_to_main", None, T0 + 10, OWNER, cause="ceiling").add("closed_hook_rule", "c1", T0 + 11, MAIN, rule="r8")),
            ("DEFERRED_hook_rule_t1", lambda led: led.fail("c1", 1, T0, MAIN, task="t1")),
        )
        for name, build in cases:
            with self.subTest(case=name):
                led = Led()
                build(led)
                now = T0 + 2 + T1 + 5 if name == "DEFERRED_hook_rule_t1" else T0 + 20
                f = F.fold(led.rows, now)
                c = f.claims["c1"]
                self.assertIn(c.state, F.CLOSED)
                self.assertEqual(c.charged, 0)
                self.assertEqual(c.charged_rev, 0)
                assert_i1(self, f)
                self.assertEqual(sum(f.debt.values()), 0)

        # 2. Clamp-once (N2): debt never goes negative and second release is a no-op
        f = F.fold(Led().pending("c1", T0, OWNER, task="t1").rows, T0 + 5)
        c = f.claims["c1"]
        f.debt[(OWNER, "t1")] = 0
        f._set(c, "REFUTED", "refuted")
        self.assertEqual(f.debt[(OWNER, "t1")], 0)
        self.assertEqual(c.charged, 0)
        f._release(c, "refuted")
        self.assertEqual(f.debt[(OWNER, "t1")], 0)

        # 3. Amend-then-handoff releases only current revision's rounds (N3/I7)
        led = Led().pending("c1", T0, OWNER, task="t1", with_vote=False)
        led.add("amended", "c1", T0 + 5, OWNER, text="revised text", reason="clarify")
        led.dispatch("c1", T0 + 6, OWNER)
        f_mid = F.fold(led.rows, T0 + 7)
        self.assertEqual((f_mid.claims["c1"].charged, f_mid.claims["c1"].charged_rev), (2, 1))
        self.assertEqual(f_mid.debt[(OWNER, "t1")], 2)
        led.add("handed_to_main", None, T0 + 8, OWNER, cause="ceiling")
        f_hand = F.fold(led.rows, T0 + 9)
        c1 = f_hand.claims["c1"]
        self.assertEqual((c1.state, c1.cause, c1.audit_owner), ("ORPHANED", "never-audited", MAIN))
        self.assertEqual((c1.charged, c1.charged_rev), (1, 0))
        self.assertEqual(f_hand.debt.get((OWNER, "t1"), 0), 0)
        self.assertEqual(f_hand.debt.get((MAIN, "t1"), 0), 1)
        assert_i1(self, f_hand)
        led.add("decision", "c1", T0 + 10, MAIN, chosen="defer")
        f_end = F.fold(led.rows, T0 + 11)
        self.assertEqual((f_end.claims["c1"].state, f_end.claims["c1"].charged), ("DEFERRED", 0))
        self.assertEqual(f_end.debt.get((MAIN, "t1"), 0), 0)
        assert_i1(self, f_end)

        # 4. Owner end: REGISTERED -> ORPHANED(never-dispatched), never-audited -> ORPHANED(never-audited) released, audited PENDING -> handed
        led = Led()
        led.declared("c_reg", T0, OWNER, task="t1")
        led.pending("c_unjudged", T0 + 1, OWNER, task="t1", with_vote=False)
        led.pending("c_voted", T0 + 2, OWNER, task="t1", with_vote=True)
        led.add("handed_to_main", None, T0 + 5, OWNER, cause="ceiling")
        f_own = F.fold(led.rows, T0 + 6)
        self.assertEqual((f_own.claims["c_reg"].state, f_own.claims["c_reg"].cause), ("ORPHANED", "never-dispatched"))
        self.assertEqual((f_own.claims["c_unjudged"].state, f_own.claims["c_unjudged"].cause, f_own.claims["c_unjudged"].charged), ("ORPHANED", "never-audited", 0))
        self.assertEqual((f_own.claims["c_voted"].state, f_own.claims["c_voted"].audit_owner, f_own.claims["c_voted"].charged), ("PENDING", MAIN, 1))
        self.assertEqual(f_own.debt.get((OWNER, "t1"), 0), 0)
        self.assertEqual(f_own.debt.get((MAIN, "t1"), 0), 1)
        assert_i1(self, f_own)

    def test_transfer_carried_at_link(self):
        for succ_kind in ("REGISTERED", "PENDING", "PASS"):
            for pred_handed in (False, True):
                with self.subTest(succ=succ_kind, handed=pred_handed):
                    led = Led().fail("p1", 2, T0, OWNER, task="t1", downstream="dstream-a")
                    if pred_handed:
                        led.add("handed_to_main", None, T0 + 5, OWNER, cause="ceiling")
                    k_pred = (MAIN if pred_handed else OWNER, "t1")
                    expected_ao = MAIN if pred_handed else OWNER

                    if succ_kind == "REGISTERED":
                        led.add("decision", "p1", T0 + 10, MAIN, chosen="fix-full")
                        led.declared("s1", T0 + 11, OWNER, task="t1", downstream="dstream-a", succeeds="p1")
                        f_link = F.fold(led.rows, T0 + 12)
                        p1, s1 = f_link.claims["p1"], f_link.claims["s1"]
                        self.assertEqual((p1.state, p1.cause, p1.charged), ("CORRECTED", "superseded", 0))
                        self.assertEqual(s1.audit_owner, expected_ao)
                        self.assertEqual(s1.carried, {k_pred: 1})
                        self.assertEqual(f_link.debt.get(k_pred, 0), 1)
                        assert_i1(self, f_link)
                        led.dispatch("s1", T0 + 15, OWNER)
                        f_open = F.fold(led.rows, T0 + 16)
                        s1_open = f_open.claims["s1"]
                        self.assertEqual(s1_open.carried, {})
                        self.assertEqual(s1_open.charged, 1)
                        self.assertEqual(f_open.debt.get(k_pred, 0), 1)
                        assert_i1(self, f_open)
                    elif succ_kind == "PENDING":
                        led.pending("s1", T0 + 6, OWNER, task="t1", downstream="dstream-a", with_vote=True)
                        led.add("decision", "p1", T0 + 10, MAIN, chosen="fix-full", successor="s1")
                        f_link = F.fold(led.rows, T0 + 12)
                        p1, s1 = f_link.claims["p1"], f_link.claims["s1"]
                        self.assertEqual((p1.state, p1.cause, p1.charged), ("CORRECTED", "superseded", 0))
                        self.assertEqual(s1.audit_owner, expected_ao)
                        self.assertEqual(s1.carried, {})
                        self.assertEqual(s1.charged, 1)
                        self.assertEqual(f_link.debt.get((expected_ao, "t1"), 0), 1)
                        if pred_handed:
                            self.assertEqual(f_link.debt.get((OWNER, "t1"), 0), 0)
                        assert_i1(self, f_link)
                    else:
                        led.passed("s1", T0 + 6, OWNER, task="t1", downstream="dstream-a")
                        led.add("decision", "p1", T0 + 10, MAIN, chosen="fix-full", successor="s1")
                        f_link = F.fold(led.rows, T0 + 12)
                        p1, s1 = f_link.claims["p1"], f_link.claims["s1"]
                        self.assertEqual((p1.state, p1.cause, p1.charged), ("CORRECTED", "superseded", 0))
                        self.assertEqual(s1.carried, {})
                        self.assertEqual(f_link.debt.get(k_pred, 0), 0)
                        assert_i1(self, f_link)

    def test_open_round_at_cap_no_orphan(self):
        led = Led()
        for i in range(C4):
            led.pending(f"c{i}", T0 + i, OWNER, task="t1")
        led.declared("c_extra", T0 + 20, OWNER, task="t1")
        f_before = F.fold(led.rows, T0 + 21)
        self.assertTrue(f_before.at_cap(f_before.claims["c_extra"], {}))
        led.dispatch("c_extra", T0 + 22, OWNER)
        f = F.fold(led.rows, T0 + 23)
        c = f.claims["c_extra"]
        self.assertEqual((c.state, c.cause, c.charged), ("REGISTERED", "", 0))
        self.assertEqual(f.debt[(OWNER, "t1")], C4)
        self.assertEqual(f.lifetime[(OWNER, "t1")], C4)
        assert_i1(self, f)

    def test_orphaned_carried_moves_to_main(self):
        # Row 1: T1 idle (with k_pred = (MAIN, t1) AND k_pred = (OWNER, t1))
        for handed, k_pred in ((True, (MAIN, "t1")), (False, (OWNER, "t1"))):
            with self.subTest(row="T1_idle", handed=handed):
                led = Led().fail("p1", 2, T0, OWNER, task="t1", downstream="dstream-a")
                if handed:
                    led.add("handed_to_main", None, T0 + 5, OWNER, cause="ceiling")
                led.add("decision", "p1", T0 + 6, MAIN, chosen="fix-full")
                led.declared("s1", T0 + 7, MAIN if handed else OWNER, task="t1", downstream="dstream-a", succeeds="p1")
                f_idle = F.fold(led.rows, T0 + 7 + T1 + 5)
                s1 = f_idle.claims["s1"]
                self.assertEqual((s1.state, s1.cause), ("ORPHANED", "never-dispatched"))
                self.assertEqual(s1.carried, {(MAIN, "t1"): 1})
                if handed:
                    self.assertEqual(f_idle.debt.get(k_pred, 0), 1)
                else:
                    self.assertEqual(f_idle.debt.get((OWNER, "t1"), 0), 0)
                    self.assertEqual(f_idle.debt.get((MAIN, "t1"), 0), 1)
                assert_i1(self, f_idle)
                led.add("decision", "s1", T0 + 7 + T1 + 6, MAIN, chosen="defer")
                f_closed = F.fold(led.rows, T0 + 7 + T1 + 10)
                self.assertEqual(f_closed.debt.get((MAIN, "t1"), 0), 0)
                self.assertEqual(f_closed.claims["s1"].carried, {})
                assert_i1(self, f_closed)

        # Row 2: owner end
        with self.subTest(row="owner_end"):
            led = Led().fail("p1", 2, T0, OWNER, task="t1", downstream="dstream-a")
            led.add("handed_to_main", None, T0 + 5, OWNER, cause="ceiling")
            led.add("decision", "p1", T0 + 6, MAIN, chosen="fix-full")
            led.declared("s1", T0 + 7, OWNER, task="t1", downstream="dstream-a", succeeds="p1")
            led.add("handed_to_main", None, T0 + 8, OWNER, cause="ceiling")
            f = F.fold(led.rows, T0 + 9)
            s1 = f.claims["s1"]
            self.assertEqual((s1.state, s1.cause, s1.carried), ("ORPHANED", "never-dispatched", {(MAIN, "t1"): 1}))
            self.assertEqual(f.debt.get((MAIN, "t1"), 0), 1)
            assert_i1(self, f)
            led.add("decision", "s1", T0 + 10, MAIN, chosen="defer")
            f_closed = F.fold(led.rows, T0 + 11)
            self.assertEqual(f_closed.debt.get((MAIN, "t1"), 0), 0)
            assert_i1(self, f_closed)

        # Row 3: capped-then-T1 (s1 carries from (OWNER, t1), main already at C4)
        with self.subTest(row="capped_then_T1"):
            led = Led()
            for i in range(C4):
                led.pending(f"m{i}", T0 + i, MAIN, task="t1")
            led.fail("p1", 2, T0 + 10, OWNER, task="t1", downstream="dstream-a")
            led.add("decision", "p1", T0 + 15, MAIN, chosen="fix-full")
            led.declared("s1", T0 + 16, MAIN, task="t1", downstream="dstream-a", succeeds="p1")
            led.dispatch("s1", T0 + 17, MAIN)
            f_cap = F.fold(led.rows, T0 + 18)
            self.assertEqual(f_cap.claims["s1"].state, "REGISTERED")
            self.assertEqual(f_cap.claims["s1"].carried, {(OWNER, "t1"): 1})
            f_t1 = F.fold(led.rows, T0 + 18 + T1 + 5)
            s1_t1 = f_t1.claims["s1"]
            self.assertEqual((s1_t1.state, s1_t1.cause), ("ORPHANED", "never-dispatched"))
            self.assertEqual(s1_t1.carried, {(MAIN, "t1"): 1})
            self.assertEqual(f_t1.debt.get((OWNER, "t1"), 0), 0)
            self.assertEqual(f_t1.debt.get((MAIN, "t1"), 0), C4 + 1)
            assert_i1(self, f_t1)
            led.add("decision", "s1", T0 + 18 + T1 + 6, MAIN, chosen="defer")
            f_closed = F.fold(led.rows, T0 + 18 + T1 + 10)
            self.assertEqual(f_closed.debt.get((MAIN, "t1"), 0), C4)
            assert_i1(self, f_closed)

    def test_round2_at_cap_chain(self):
        led = Led()
        for i in range(C4 - 1):
            led.pending(f"m{i}", T0 + i, OWNER, task="t1")
        led.pending("c_r2", T0 + 10, OWNER, task="t1", with_vote=True)
        led.verdicts("c_r2", T0 + 12, ["CONFIRM", "REFUTE", "INSUFFICIENT"], owner=OWNER, rnd=1)
        f1 = F.fold(led.rows, T0 + 15)
        c = f1.claims["c_r2"]
        self.assertEqual((c.state, c.round, c.charge_due), ("PENDING", 2, True))
        self.assertEqual(f1.debt[(OWNER, "t1")], C4)

        # Round-2 vote launch at cap is refused without orphaning
        led.vote_launch("c_r2", T0 + 16, OWNER, rnd=2, rev=1, vote=True)
        f2 = F.fold(led.rows, T0 + 17)
        c2 = f2.claims["c_r2"]
        self.assertEqual((c2.state, c2.round, c2.charge_due), ("PENDING", 2, True))
        self.assertEqual(c2.votes.get(2, 0), 0)
        self.assertEqual(f2.debt[(OWNER, "t1")], C4)
        self.assertEqual(f2.lifetime[(OWNER, "t1")], C4)

        # T2 expires -> UNRESOLVED
        t_t2 = T0 + 15 + T2 + 1
        f3 = F.fold(led.rows, t_t2)
        self.assertEqual(f3.claims["c_r2"].state, "UNRESOLVED")
        self.assertEqual(f3.debt[(OWNER, "t1")], C4)

        # Author hold ends -> T1 expires UNRESOLVED -> AWAITING_MAIN(handed-timer), debt of c_r2 moves to (MAIN, t1)
        led.add("closed_disposition", None, t_t2 + 1, OWNER, state="done", dispositions=[])
        f4 = F.fold(led.rows, t_t2 + 1 + T1 + 5)
        c4 = f4.claims["c_r2"]
        self.assertEqual((c4.state, c4.cause, c4.audit_owner), ("AWAITING_MAIN", "handed-timer", MAIN))
        self.assertEqual(f4.debt[(MAIN, "t1")], 1)
        self.assertEqual(f4.debt[(OWNER, "t1")], C4 - 1)
        assert_i1(self, f4)

    def test_successor_inherits_main_audit_owner(self):
        # Single predecessor handed vs not handed
        led = Led()
        led.fail("p_handed", 2, T0, OWNER, task="t1", downstream="dstream-a")
        led.add("handed_to_main", None, T0 + 5, OWNER, cause="ceiling")
        led.add("decision", "p_handed", T0 + 6, MAIN, chosen="fix-full")
        led.declared("s_main", T0 + 7, OWNER, task="t1", downstream="dstream-a", succeeds="p_handed")

        led2 = Led()
        led2.fail("p_agent", 2, T0, OWNER, task="t1", downstream="dstream-a")
        led2.add("decision", "p_agent", T0 + 6, MAIN, chosen="fix-full")
        led2.declared("s_agent", T0 + 7, OWNER, task="t1", downstream="dstream-a", succeeds="p_agent")

        self.assertEqual(F.fold(led.rows, T0 + 10).claims["s_main"].audit_owner, MAIN)
        self.assertEqual(F.fold(led2.rows, T0 + 10).claims["s_agent"].audit_owner, OWNER)

        # Multi-predecessor: agent first then main -> inherits main; main first then agent -> stays main
        for first_main in (False, True):
            with self.subTest(first_main=first_main):
                mled = Led()
                mled.fail("pa", 2, T0, OWNER, task="t1", downstream="dstream-a")
                mled.fail("pm", 2, T0 + 1, OWNER, task="t1", downstream="dstream-a")
                mled.add("rev_exhausted", "pm", T0 + 5, OWNER, revision=1)
                first, second = ("pm", "pa") if first_main else ("pa", "pm")
                mled.add("decision", first, T0 + 6, MAIN, chosen="fix-full")
                mled.declared("sm", T0 + 7, OWNER, task="t1", downstream="dstream-a", succeeds=first)
                mled.add("decision", second, T0 + 8, MAIN, chosen="fix-full", successor="sm")
                f = F.fold(mled.rows, T0 + 10)
                self.assertEqual(f.claims["sm"].audit_owner, MAIN)
                assert_i1(self, f)

    def test_c9_lifetime_on_authoring_owner(self):
        led = Led().pending("c1", T0, OWNER, task="t1", downstream="dstream-a", with_vote=True)
        led.verdicts("c1", T0 + 2, ["CONFIRM", "REFUTE", "INSUFFICIENT"], owner=OWNER, rnd=1)
        led.add("handed_to_main", None, T0 + 5, OWNER, cause="t4")
        f_hand = F.fold(led.rows, T0 + 6)
        self.assertEqual(f_hand.claims["c1"].audit_owner, MAIN)
        self.assertEqual(f_hand.debt.get((MAIN, "t1"), 0), 1)
        self.assertEqual(f_hand.debt.get((OWNER, "t1"), 0), 0)
        self.assertEqual(f_hand.lifetime.get((OWNER, "t1"), 0), 1)

        # Successor authored by OWNER inherits audit_owner=MAIN; its round 1 + round 2 charge (MAIN, t1) debt,
        # while C9 lifetime stays on authoring (OWNER, t1)
        led.add("decision", "c1", T0 + 6, MAIN, chosen="fix-full")
        led.declared("s1", T0 + 7, OWNER, task="t1", downstream="dstream-a", succeeds="c1")
        led.dispatch("s1", T0 + 8, MAIN)
        led.verdicts("s1", T0 + 9, ["CONFIRM", "REFUTE", "INSUFFICIENT"], owner=OWNER, rnd=1)
        led.vote_launch("s1", T0 + 12, MAIN, rnd=2, rev=1, vote=True)
        f_r2 = F.fold(led.rows, T0 + 13)
        self.assertEqual(f_r2.debt[(MAIN, "t1")], 2)
        self.assertEqual(f_r2.lifetime[(OWNER, "t1")], 3)
        self.assertEqual(f_r2.lifetime.get((MAIN, "t1"), 0), 0)

        # Close PASS: debt released, lifetime preserved; successor authored by OWNER also counts on OWNER
        led.verdicts("s1", T0 + 14, ["CONFIRM", "CONFIRM"], owner=OWNER, rnd=2)
        f_pass = F.fold(led.rows, T0 + 16)
        self.assertEqual(f_pass.debt[(MAIN, "t1")], 0)
        self.assertEqual(f_pass.lifetime[(OWNER, "t1")], 3)

        led.fail("p2", 2, T0 + 18, OWNER, task="t1", downstream="dstream-a")
        led.add("handed_to_main", None, T0 + 20, OWNER, cause="ceiling")
        led.add("decision", "p2", T0 + 21, MAIN, chosen="fix-full")
        led.declared("s2", T0 + 22, OWNER, task="t1", downstream="dstream-a", succeeds="p2")
        led.dispatch("s2", T0 + 23, MAIN)
        f_succ = F.fold(led.rows, T0 + 24)
        self.assertEqual(f_succ.claims["s2"].audit_owner, MAIN)
        self.assertEqual(f_succ.debt[(MAIN, "t1")], 1)
        self.assertEqual(f_succ.lifetime[(OWNER, "t1")], 5)
        assert_i1(self, f_succ)

    def test_handoff_moves_debt(self):
        # R1 (ceiling)
        led_r1 = Led().fail("c1", 2, T0, OWNER, task="t1")
        led_r1.add("handed_to_main", None, T0 + 5, OWNER, cause="ceiling")
        f_r1 = F.fold(led_r1.rows, T0 + 6)
        self.assertEqual((f_r1.claims["c1"].state, f_r1.claims["c1"].audit_owner), ("AWAITING_MAIN", MAIN))
        self.assertEqual((f_r1.debt.get((OWNER, "t1"), 0), f_r1.debt.get((MAIN, "t1"), 0)), (0, 1))
        assert_i1(self, f_r1)

        # R5 (rev_exhausted)
        led_r5 = Led().fail("c1", 2, T0, OWNER, task="t1")
        led_r5.add("rev_exhausted", "c1", T0 + 5, OWNER, revision=1)
        f_r5 = F.fold(led_r5.rows, T0 + 6)
        self.assertEqual((f_r5.claims["c1"].state, f_r5.claims["c1"].cause, f_r5.claims["c1"].audit_owner),
                         ("AWAITING_MAIN", "revision-cap", MAIN))
        self.assertEqual((f_r5.debt.get((OWNER, "t1"), 0), f_r5.debt.get((MAIN, "t1"), 0)), (0, 1))
        assert_i1(self, f_r5)

        # R7 (T1 timer on FAIL / UNRESOLVED once author hold is no longer live)
        led_r7 = Led().pending("c1", T0, OWNER, task="t1", with_vote=True)
        led_r7.verdicts("c1", T0 + 2, ["CONFIRM", "REFUTE", "INSUFFICIENT"], owner=OWNER, rnd=1)
        led_r7.vote_launch("c1", T0 + 6, OWNER, rnd=2, rev=1, vote=True)
        t_unres = T0 + 6 + T2 + 1
        led_r7.add("closed_disposition", None, t_unres, OWNER, state="done", dispositions=[])
        f_r7 = F.fold(led_r7.rows, t_unres + T1 + 5)
        self.assertEqual((f_r7.claims["c1"].state, f_r7.claims["c1"].cause, f_r7.claims["c1"].audit_owner),
                         ("AWAITING_MAIN", "handed-timer", MAIN))
        self.assertEqual((f_r7.debt.get((OWNER, "t1"), 0), f_r7.debt.get((MAIN, "t1"), 0)), (0, 2))
        assert_i1(self, f_r7)

    def test_i1_debt_equals_open_charges(self):
        owners = (OWNER, OTHER, MAIN)
        tasks = ("t1", "t2", "", _NO_TASK)
        for seed in range(25):
            rng = random.Random(seed)
            f = F.Fold()
            t = T0
            seq = 0
            cid_num = 0
            for _ in range(45):
                t += rng.choice([1, 5, 200, T2 + 1, T1 + 1])
                f.expire(t)
                seq += 1
                op = rng.choice(["declare", "dispatch", "launch", "verdict", "amend", "handoff", "rev_exhausted", "decide", "ceiling", "expire"])
                row = None
                cids = list(f.claims)
                if op == "declare" or not cids:
                    cid_num += 1
                    cid = f"c{cid_num}"
                    ow = rng.choice(owners)
                    tk = rng.choice(tasks)
                    ds = rng.choice(["none", "dstream-a"])
                    d = {"claim_kind": "other", "text": f"claim {cid}", "evidence": ["x.py"], "downstream": ds}
                    if tk is not _NO_TASK:
                        d["task"] = tk
                    # Occasionally link via succeeds
                    fix_preds = [
                        c for c in f.claims.values()
                        if c.state not in F.CLOSED and c.decided in F.FIX_DECISIONS
                        and c.downstream == ds and (ow == c.owner or ow == MAIN)
                    ]
                    if fix_preds and rng.random() < 0.5:
                        d["succeeds"] = rng.choice(fix_preds).claim_id
                    row = {"seq": seq, "at": t, "kind": "declared", "claim_id": cid, "owner": ow, "data": d}
                elif op == "dispatch":
                    reg = [c for c in f.claims.values() if c.state == "REGISTERED"]
                    if reg:
                        c = rng.choice(reg)
                        row = {"seq": seq, "at": t, "kind": "dispatched", "claim_id": c.claim_id, "owner": c.owner, "data": {"round": 1}}
                elif op == "launch":
                    pend = [c for c in f.claims.values() if c.state == "PENDING"]
                    if pend:
                        c = rng.choice(pend)
                        row = {"seq": seq, "at": t, "kind": "reviewer_launched", "claim_id": c.claim_id, "owner": c.audit_owner,
                               "data": {"round": c.round, "revision": c.revision, "launcher": "claim-audit-dispatcher", "vote": True}}
                elif op == "verdict":
                    pend = [c for c in f.claims.values() if c.state == "PENDING"]
                    if pend:
                        c = rng.choice(pend)
                        v = rng.choice(["CONFIRM", "REFUTE", "INSUFFICIENT"])
                        d = {"round": c.round, "revision": c.revision, "seat": f"s{rng.randint(0, 2)}", "verdict": v, "prompt_ok": True}
                        if v != "CONFIRM":
                            d["finding"] = FINDING[rng.choice([1, 2, 3])]
                        row = {"seq": seq, "at": t, "kind": "verdict", "claim_id": c.claim_id, "owner": c.owner, "data": d}
                elif op == "amend":
                    open_c = [c for c in f.claims.values() if c.state not in F.CLOSED and c.amends < S.const("C7_amend_cap")]
                    if open_c:
                        c = rng.choice(open_c)
                        row = {"seq": seq, "at": t, "kind": "amended", "claim_id": c.claim_id, "owner": c.owner,
                               "data": {"text": f"amended {seq}", "reason": f"fix {seq}"}}
                elif op == "handoff":
                    live_ow = [ow for ow in (OWNER, OTHER) if f.owner_hold_live(ow)]
                    if live_ow:
                        ow = rng.choice(live_ow)
                        row = {"seq": seq, "at": t, "kind": "handed_to_main", "claim_id": None, "owner": ow,
                               "data": {"cause": rng.choice(["ceiling", "t4"])}}
                elif op == "rev_exhausted":
                    open_c = [c for c in f.claims.values() if c.state not in F.CLOSED and not c.rev_exhausted]
                    if open_c:
                        c = rng.choice(open_c)
                        row = {"seq": seq, "at": t, "kind": "rev_exhausted", "claim_id": c.claim_id, "owner": c.owner,
                               "data": {"revision": c.revision}}
                elif op == "decide":
                    dec_c = [c for c in f.claims.values() if f.decision_open(c)]
                    if dec_c:
                        c = rng.choice(dec_c)
                        opts = f.decision_options(c)
                        if opts:
                            ch = rng.choice(opts)
                            d = {"chosen": ch}
                            if ch in ("contain", "defer") and f.blocking(c):
                                d["containment"] = "scoped"
                                d["revisit"] = "later"
                            if ch in F.FIX_DECISIONS:
                                succs = [s for s in f.claims.values() if f.successor_ok(c, s.claim_id, ch)]
                                if succs and rng.random() < 0.5:
                                    d["successor"] = rng.choice(succs).claim_id
                            row = {"seq": seq, "at": t, "kind": "decision", "claim_id": c.claim_id, "owner": MAIN, "data": d}
                elif op == "ceiling":
                    reg = [c for c in f.claims.values() if c.state == "REGISTERED"]
                    if reg:
                        c = rng.choice(reg)
                        row = {"seq": seq, "at": t, "kind": "ceiling", "claim_id": c.claim_id, "owner": c.owner, "data": {"round": 1}}
                if row is not None:
                    f.apply(row)
                else:
                    f.expire(t)
                self.assertEqual(f.problems, [], f"seed {seed} problems={f.problems}")
                assert_i1(self, f)

    def test_task_fallback(self):
        led = Led()
        led.pending("c_missing", T0, OWNER, task=_NO_TASK)
        led.pending("c_empty", T0 + 1, OWNER, task="")
        led.pending("c_t1", T0 + 2, OWNER, task="t1")
        led.pending("c_t2", T0 + 3, OWNER, task="t2")
        f = F.fold(led.rows, T0 + 5)
        self.assertIsNone(f.claims["c_missing"].task)
        self.assertEqual(f.claims["c_empty"].task, "")
        self.assertEqual(f.debt[(OWNER, "")], 2)
        self.assertEqual(f.debt[(OWNER, "t1")], 1)
        self.assertEqual(f.debt[(OWNER, "t2")], 1)
        self.assertEqual(f.lifetime[(OWNER, "")], 2)
        self.assertEqual(f.rounds_by_owner[OWNER], 4)

        # Filling (OWNER, "t1") to C4 does not block (OWNER, "t2")
        for i in range(C4 - 1):
            led.pending(f"fill{i}", T0 + 10 + i, OWNER, task="t1")
        led.declared("c_t2_new", T0 + 30, OWNER, task="t2")
        led.dispatch("c_t2_new", T0 + 31, OWNER)
        f2 = F.fold(led.rows, T0 + 32)
        self.assertEqual(f2.claims["c_t2_new"].state, "PENDING")
        self.assertEqual(f2.debt[(OWNER, "t1")], C4)
        self.assertEqual(f2.debt[(OWNER, "t2")], 2)
        assert_i1(self, f2)

    def test_chain_carried_moves(self):
        led = Led().fail("A", 2, T0, OWNER, task="t1", downstream="dstream-a")
        led.add("handed_to_main", None, T0 + 5, OWNER, cause="ceiling")
        led.add("decision", "A", T0 + 6, MAIN, chosen="fix-full")
        led.declared("B", T0 + 7, MAIN, task="t1", downstream="dstream-a", succeeds="A")
        f_ab = F.fold(led.rows, T0 + 8)
        self.assertEqual((f_ab.claims["A"].charged, f_ab.claims["B"].carried), (0, {(MAIN, "t1"): 1}))
        self.assertEqual(f_ab.debt[(MAIN, "t1")], 1)
        assert_i1(self, f_ab)

        # B rests ORPHANED(never-dispatched) by T1 idle, then C succeeds B
        t_idle = T0 + 8 + T1 + 5
        led.add("decision", "B", t_idle + 1, MAIN, chosen="fix-full")
        led.declared("C", t_idle + 2, MAIN, task="t1", downstream="dstream-a", succeeds="B")
        f_abc = F.fold(led.rows, t_idle + 3)
        self.assertEqual(f_abc.claims["B"].state, "CORRECTED")
        self.assertEqual(f_abc.claims["B"].carried, {})
        self.assertEqual(f_abc.claims["C"].carried, {(MAIN, "t1"): 1})
        self.assertEqual(f_abc.debt[(MAIN, "t1")], 1)
        assert_i1(self, f_abc)

        # C opens round 1: carried released, round 1 charged
        led.dispatch("C", t_idle + 4, MAIN)
        f_open = F.fold(led.rows, t_idle + 5)
        self.assertEqual((f_open.claims["C"].state, f_open.claims["C"].carried, f_open.claims["C"].charged),
                         ("PENDING", {}, 1))
        self.assertEqual(f_open.debt[(MAIN, "t1")], 1)
        assert_i1(self, f_open)

    def test_rekey_over_c4_refuses_only_new_registration(self):
        led = Led()
        for i in range(C4 - 1):
            led.pending(f"m{i}", T0 + i, MAIN, task="t1")
        led.fail("p1", 2, T0 + 10, OWNER, task="t1", downstream="dstream-a")
        led.add("handed_to_main", None, T0 + 11, OWNER, cause="ceiling")
        # Agent claim in PENDING round 2 (charged = 2 on OWNER)
        led.pending("c_succ", T0 + 12, OWNER, task="t1", downstream="dstream-a", with_vote=True)
        led.verdicts("c_succ", T0 + 14, ["CONFIRM", "REFUTE", "INSUFFICIENT"], owner=OWNER, rnd=1)
        led.vote_launch("c_succ", T0 + 17, OWNER, rnd=2, rev=1, vote=True)
        # Link p1 -> c_succ: c_succ re-keys to MAIN (+2), p1 carried (1) released -> 8 + 2 - 1 = 9 > C4
        led.add("decision", "p1", T0 + 20, MAIN, chosen="fix-full", successor="c_succ")
        f_over = F.fold(led.rows, T0 + 21)
        self.assertGreater(f_over.debt[(MAIN, "t1")], C4)
        self.assertEqual(f_over.claims["c_succ"].state, "PENDING")
        self.assertEqual(f_over.claims["c_succ"].audit_owner, MAIN)
        assert_i1(self, f_over)

        # New registration on MAIN is allowed, but its round-1 open is refused until debt drops below C4
        led.declared("c_new", T0 + 22, MAIN, task="t1")
        led.dispatch("c_new", T0 + 23, MAIN)
        f_refused = F.fold(led.rows, T0 + 24)
        self.assertEqual((f_refused.claims["c_new"].state, f_refused.claims["c_new"].charged), ("REGISTERED", 0))
        assert_i1(self, f_refused)

        # Close c_succ as PASS (-2 -> 7 < C4): now c_new opens round 1
        led.verdicts("c_succ", T0 + 25, ["CONFIRM", "CONFIRM"], owner=OWNER, rnd=2)
        led.dispatch("c_new", T0 + 28, MAIN)
        f_ok = F.fold(led.rows, T0 + 29)
        self.assertEqual((f_ok.claims["c_new"].state, f_ok.claims["c_new"].charged), ("PENDING", 1))
        self.assertEqual(f_ok.debt[(MAIN, "t1")], C4)
        assert_i1(self, f_ok)


if __name__ == "__main__":
    unittest.main(verbosity=2)
