#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
fold states (withdrawn, REFUTED, pass_pinned, T1/T3, blocks_target, decision_options, reaudit_open, C5 lineage, C2 per owner).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_fold_states.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_fold_states.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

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
T3 = S.const("T3_hold_step_s")
C2 = S.const("C2_validation_denies")
C4 = S.const("C4_rounds_per_owner")
C5 = S.const("C5_lineage_cap")
FINDING = {
    1: {"scope": "wording", "impact": "none", "cost": "S"},
    2: {"scope": "core", "impact": "part", "cost": "S"},
    3: {"scope": "core", "impact": "irreversible", "cost": "M"},
}


class Led:
    def __init__(self):
        self.rows = []

    def add(self, row_kind, cid, at, owner=OWNER, **data):
        seq = len(self.rows) + 1
        self.rows.append({"seq": seq, "at": at, "kind": row_kind, "claim_id": cid, "owner": owner, "data": data})
        return seq

    def declared(self, cid, at=T0, owner=OWNER, task="t1", downstream="none", critical=False, irrev=False, **kw):
        d = {"claim_kind": "other", "text": f"text of {cid}", "evidence": ["a.py"],
             "downstream": downstream, "critical": critical, "irrev": irrev, "task": task}
        d.update(kw)
        self.add("declared", cid, at, owner, **d)
        return self

    def dispatch(self, cid, at=T0 + 1, owner=OWNER):
        self.add("dispatched", cid, at, owner, round=1)
        return self

    def vote_launch(self, cid, at=T0 + 1, owner=OWNER, rnd=1, rev=1, vote=True):
        self.add("reviewer_launched", cid, at, owner, round=rnd, revision=rev, launcher="claim-audit-dispatcher", vote=vote)
        return self

    def pending(self, cid, at=T0, owner=OWNER, task="t1", downstream="none", critical=False, irrev=False, with_vote=True, **kw):
        self.declared(cid, at, owner, task=task, downstream=downstream, critical=critical, irrev=irrev, **kw)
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

    def fail(self, cid, sev=2, at=T0, owner=OWNER, task="t1", downstream="none", critical=False, irrev=False, **kw):
        self.pending(cid, at, owner, task=task, downstream=downstream, critical=critical, irrev=irrev, **kw)
        return self.verdicts(cid, at + 2, ["REFUTE", "REFUTE"], sev=sev, owner=owner)


def _refute_opts(reason="disproved by test"):
    return [{"option": "refute", "risk": "LOW", "income": "FULL", "cost": "S", "reversible": True, "reason": reason}]


class TestFoldStates(unittest.TestCase):
    def test_withdraw_voids_pending_round(self):
        with self.subTest(row="pending_voided_and_refunded"):
            led = Led().pending("c1", T0, OWNER, task="t1")
            led.add("withdrawn", "c1", T0 + 5, OWNER, reason="claim moot")
            f = F.fold(led.rows, T0 + 6)
            c = f.claims["c1"]
            self.assertEqual((c.state, c.cause, c.round_void, c.charge_due), ("CORRECTED", "withdrawn", True, False))
            self.assertEqual(c.charged, 0)
            self.assertEqual(f.debt.get((OWNER, "t1"), 0), 0)
            self.assertEqual(f.lifetime.get((OWNER, "t1"), 0), 1)

        with self.subTest(row="registered_withdrawn"):
            led = Led().declared("c1", T0, OWNER, task="t1")
            led.add("withdrawn", "c1", T0 + 2, OWNER, reason="retracted")
            f = F.fold(led.rows, T0 + 3)
            self.assertEqual((f.claims["c1"].state, f.claims["c1"].cause), ("CORRECTED", "withdrawn"))

        with self.subTest(row="foreign_owner_ignored"):
            led = Led().pending("c1", T0, OWNER, task="t1")
            led.add("withdrawn", "c1", T0 + 2, OTHER, reason="not mine")
            f = F.fold(led.rows, T0 + 3)
            self.assertEqual(f.claims["c1"].state, "PENDING")
            self.assertIn("withdrawn", [k for _s, k, _c in f.audit])

        with self.subTest(row="non_empty_carried_ignored"):
            led = Led().fail("p1", 2, T0, OWNER, task="t1", downstream="implement")
            led.add("handed_to_main", None, T0 + 5, OWNER, cause="ceiling")
            led.add("decision", "p1", T0 + 6, MAIN, chosen="fix-full")
            led.declared("s1", T0 + 7, OWNER, task="t1", downstream="implement", succeeds="p1")
            led.add("withdrawn", "s1", T0 + 8, OWNER, reason="try to drop carried")
            f = F.fold(led.rows, T0 + 9)
            s1 = f.claims["s1"]
            self.assertEqual(s1.state, "REGISTERED")
            self.assertEqual(s1.carried, {(MAIN, "t1"): 1})
            self.assertEqual(f.debt.get((MAIN, "t1"), 0), 1)

    def test_withdraw_pending_with_launched_seats_allowed(self):
        led = Led().pending("c1", T0, OWNER, task="t1", with_vote=True)
        led.vote_launch("c1", T0 + 2, OWNER, rnd=1, rev=1, vote=True)
        led.vote_launch("c1", T0 + 3, OWNER, rnd=1, rev=1, vote=True)
        f_mid = F.fold(led.rows, T0 + 4)
        self.assertFalse(F.Fold.never_audited(f_mid.claims["c1"]))
        self.assertTrue(F.Fold.never_judged(f_mid.claims["c1"]))

        led.add("withdrawn", "c1", T0 + 5, OWNER, reason="superseded externally")
        f = F.fold(led.rows, T0 + 6)
        c = f.claims["c1"]
        self.assertEqual((c.state, c.cause, c.round_void), ("CORRECTED", "withdrawn", True))
        self.assertEqual(f.debt.get((OWNER, "t1"), 0), 0)
        self.assertEqual(f.lifetime.get((OWNER, "t1"), 0), 1)

    def test_withdraw_after_amend_history_refused(self):
        with self.subTest(row="judged_history_refused"):
            led = Led().fail("c1", 2, T0, OWNER, task="t1")
            led.add("amended", "c1", T0 + 5, OWNER, text="new text", reason="clarify")
            led.dispatch("c1", T0 + 6, OWNER)
            led.add("withdrawn", "c1", T0 + 7, OWNER, reason="give up")
            f = F.fold(led.rows, T0 + 8)
            c = f.claims["c1"]
            self.assertFalse(F.Fold.never_judged(c))
            self.assertTrue(F.Fold.never_judged(c, current=True))
            self.assertEqual(c.state, "PENDING")
            self.assertFalse(c.round_void)

        with self.subTest(row="noseat_history_allowed"):
            led = Led().pending("c1", T0, OWNER, task="t1")
            # Round 1 T2 expires with NOSEAT -> round 2; round 2 T2 expires with NOSEAT -> UNRESOLVED
            t_unres = T0 + 1 + 2 * T2 + 5
            led.add("amended", "c1", t_unres, OWNER, text="revised text", reason="reword")
            led.dispatch("c1", t_unres + 1, OWNER)
            led.add("withdrawn", "c1", t_unres + 2, OWNER, reason="not needed")
            f = F.fold(led.rows, t_unres + 3)
            c = f.claims["c1"]
            self.assertTrue(F.Fold.never_judged(c))
            self.assertEqual((c.state, c.cause, c.round_void), ("CORRECTED", "withdrawn", True))

    def test_late_vote_on_withdrawn_ignored(self):
        led = Led().pending("c1", T0, OWNER, task="t1")
        led.add("withdrawn", "c1", T0 + 5, OWNER, reason="withdrawn before verdict")
        led.verdicts("c1", T0 + 6, ["CONFIRM", "CONFIRM"], owner=OWNER)
        f = F.fold(led.rows, T0 + 10)
        c = f.claims["c1"]
        self.assertEqual((c.state, c.cause), ("CORRECTED", "withdrawn"))
        self.assertEqual(c.seats, {})
        self.assertEqual(sum(1 for _s, k, _cid in f.audit if k == "late_verdict"), 2)
        f._recompute_late(c)
        self.assertEqual((c.state, c.cause), ("CORRECTED", "withdrawn"))

    def test_refuted_routes(self):
        with self.subTest(row="author_disposition_nonblocking"):
            led = Led().fail("c1", 2, T0, OWNER, task="t1")
            seq = led.add("closed_disposition", None, T0 + 5, OWNER, state="done",
                          dispositions=[{"claim_id": "c1", "action": "refuted"}])
            f = F.fold(led.rows, T0 + 6)
            c = f.claims["c1"]
            self.assertEqual((c.state, c.cause, c.refute_ref), ("REFUTED", "refuted", seq))
            self.assertEqual(f.debt.get((OWNER, "t1"), 0), 0)

        with self.subTest(row="author_disposition_blocking_ignored_B3_8"):
            led = Led().fail("c1", 2, T0, OWNER, task="t1", critical=True)
            led.add("closed_disposition", None, T0 + 5, OWNER, state="done",
                    dispositions=[{"claim_id": "c1", "action": "refuted"}])
            f = F.fold(led.rows, T0 + 6)
            c = f.claims["c1"]
            self.assertEqual(c.state, "FAIL")
            self.assertIsNone(c.refute_ref)

        with self.subTest(row="main_decision_nonblocking"):
            led = Led().fail("c1", 2, T0, MAIN, task="t1")
            seq = led.add("decision", "c1", T0 + 5, MAIN, chosen="refute", options=_refute_opts("proven false"))
            f = F.fold(led.rows, T0 + 6)
            c = f.claims["c1"]
            self.assertEqual((c.state, c.cause, c.refute_ref), ("REFUTED", "refute", seq))
            self.assertEqual(f.debt.get((MAIN, "t1"), 0), 0)

        with self.subTest(row="unaudited_refused"):
            led = Led().declared("c1", T0, MAIN, task="t1")
            led.add("decision", "c1", T0 + T1 + 5, MAIN, chosen="refute", options=_refute_opts("no audit"))
            f = F.fold(led.rows, T0 + T1 + 6)
            c = f.claims["c1"]
            self.assertEqual(c.state, "ORPHANED")
            self.assertIsNone(c.refute_ref)

        with self.subTest(row="blocking_blocks_target_false_no_containment_ignored_B5_3"):
            led = Led().fail("c1", 2, T0, MAIN, task="t1", downstream="implement", critical=True)
            led.add("hold_opened_step", "c1", T0 + 5, MAIN, type="implement", source="deny")
            # T3 releases reversible hold (T1 also moved MAIN FAIL -> AWAITING_MAIN at T0+4+T1)
            t_rel = T0 + 5 + T3 + 1
            led.add("decision", "c1", t_rel, MAIN, chosen="refute", options=_refute_opts("false"))
            f = F.fold(led.rows, t_rel + 1)
            c = f.claims["c1"]
            self.assertEqual(c.state, "AWAITING_MAIN")
            self.assertFalse(f.blocks_target(c))
            self.assertIsNone(c.refute_ref)

        with self.subTest(row="blocking_blocks_target_false_with_containment_revisit_refuted_B5_3"):
            led = Led().fail("c1", 2, T0, MAIN, task="t1", downstream="implement", critical=True)
            led.add("hold_opened_step", "c1", T0 + 5, MAIN, type="implement", source="deny")
            t_rel = T0 + 5 + T3 + 1
            seq = led.add("decision", "c1", t_rel, MAIN, chosen="refute",
                          containment="revert callsite", revisit="after fix lands",
                          options=_refute_opts("false"))
            f = F.fold(led.rows, t_rel + 1)
            c = f.claims["c1"]
            self.assertEqual((c.state, c.contain, c.refute_ref), ("REFUTED", True, seq))
            self.assertEqual(f.step_effective(c, "implement"), "released")

        with self.subTest(row="unresolved_insufficient_refutable_B5_10"):
            led = Led().pending("c1", T0, MAIN, task="t1")
            led.verdicts("c1", T0 + 2, ["INSUFFICIENT", "INSUFFICIENT", "INSUFFICIENT"], owner=MAIN, rnd=1)
            led.verdicts("c1", T0 + 10, ["INSUFFICIENT", "INSUFFICIENT", "INSUFFICIENT"], owner=MAIN, rnd=2)
            seq = led.add("decision", "c1", T0 + 15, MAIN, chosen="refute", options=_refute_opts("unsupported"))
            f = F.fold(led.rows, T0 + 16)
            c = f.claims["c1"]
            self.assertEqual((c.state, c.refute_ref), ("REFUTED", seq))

        with self.subTest(row="unresolved_noseat_only_ignored_B5_10"):
            led = Led().pending("c1", T0, MAIN, task="t1")
            t_unres = T0 + 1 + 2 * T2 + 5
            led.add("decision", "c1", t_unres, MAIN, chosen="refute", options=_refute_opts("no seats"))
            f = F.fold(led.rows, t_unres + 1)
            c = f.claims["c1"]
            self.assertEqual(c.state, "UNRESOLVED")
            self.assertIsNone(c.refute_ref)

        with self.subTest(row="decided_awaiting_main_refused_B5_6"):
            led = Led().fail("c1", 2, T0, MAIN, task="t1")
            led.add("decision", "c1", T0 + 5, MAIN, chosen="fix-full")
            led.add("decision", "c1", T0 + 6, MAIN, chosen="refute", options=_refute_opts("too late"))
            f = F.fold(led.rows, T0 + 7)
            c = f.claims["c1"]
            self.assertEqual((c.state, c.decided), ("AWAITING_MAIN", "fix-full"))
            self.assertNotIn("refute", f.decision_options(c))
            self.assertIsNone(c.refute_ref)

    def test_pass_pinned_row(self):
        led = Led().passed("c1", T0, OWNER, task="t1")
        led.pending("c2", T0, OWNER, task="t1")
        f_before = F.fold(led.rows, T0 + 5)
        self.assertFalse(f_before.claims["c1"].pinned)

        led.add("pass_pinned", "c1", T0 + 6, MAIN)
        led.add("pass_pinned", "c2", T0 + 7, MAIN)
        f_after = F.fold(led.rows, T0 + 8)
        self.assertTrue(f_after.claims["c1"].pinned)
        self.assertFalse(f_after.claims["c2"].pinned)

    def test_t1_skipped_while_hold_live(self):
        # Grade-2 FAIL and UNRESOLVED while owner hold is live -> T1 must not hand off
        led = Led().fail("c1", 2, T0, OWNER, task="t1")
        led.pending("c2", T0, OWNER, task="t1")
        t_unres = T0 + 1 + 2 * T2 + 1
        f_live = F.fold(led.rows, t_unres + T1 + 50)
        self.assertTrue(f_live.owner_hold_live(OWNER))
        self.assertEqual((f_live.claims["c1"].state, f_live.claims["c1"].audit_owner), ("FAIL", OWNER))
        self.assertEqual((f_live.claims["c2"].state, f_live.claims["c2"].audit_owner), ("UNRESOLVED", OWNER))

        # After the author hold ends (e.g. closed_disposition on another claim or main-owned claim), T1 fires
        led_main = Led().fail("m1", 2, T0, MAIN, task="t1")
        f_main = F.fold(led_main.rows, T0 + 5 + T1 + 5)
        self.assertFalse(f_main.owner_hold_live(MAIN))
        self.assertEqual((f_main.claims["m1"].state, f_main.claims["m1"].cause), ("AWAITING_MAIN", "handed-timer"))

    def test_decision_options(self):
        with self.subTest(row="reversible_live_vs_released_hold"):
            led = Led().fail("c1", 2, T0, MAIN, task="t1", downstream="implement", critical=True, irrev=False)
            led.add("hold_opened_step", "c1", T0 + 5, MAIN, type="implement", source="deny")
            f_live = F.fold(led.rows, T0 + 6)
            c_live = f_live.claims["c1"]
            self.assertTrue(f_live.blocks_target(c_live))
            for opt in ("contain", "defer", "refute"):
                self.assertNotIn(opt, f_live.decision_options(c_live))
            # _decision refuses contain and refute while live
            for bad_opt in ("contain", "refute"):
                led_bad = Led()
                led_bad.rows = list(led.rows)
                if bad_opt == "refute":
                    led_bad.add("decision", "c1", T0 + 6, MAIN, chosen="refute", containment="c", revisit="r",
                                options=_refute_opts("blocked"))
                else:
                    led_bad.add("decision", "c1", T0 + 6, MAIN, chosen="contain", containment="c", revisit="r")
                self.assertEqual(F.fold(led_bad.rows, T0 + 7).claims["c1"].state, "FAIL")

            # After T3, reversible step hold is released -> contain, defer, refute offered and accepted
            t_rel = T0 + 5 + T3 + 1
            f_rel = F.fold(led.rows, t_rel)
            c_rel = f_rel.claims["c1"]
            self.assertEqual(f_rel.step_effective(c_rel, "implement"), "released")
            self.assertFalse(f_rel.blocks_target(c_rel))
            for opt in ("contain", "defer", "refute"):
                self.assertIn(opt, f_rel.decision_options(c_rel))
            led_ref = Led()
            led_ref.rows = list(led.rows)
            led_ref.add("decision", "c1", t_rel, MAIN, chosen="refute", containment="c", revisit="r",
                        options=_refute_opts("released refute"))
            self.assertEqual(F.fold(led_ref.rows, t_rel + 1).claims["c1"].state, "REFUTED")
            led.add("decision", "c1", t_rel, MAIN, chosen="contain", containment="c", revisit="r")
            self.assertEqual(F.fold(led.rows, t_rel + 1).claims["c1"].state, "DEFERRED")

        with self.subTest(row="irreversible_live_vs_dropped_hold"):
            led = Led().fail("c1", 3, T0, MAIN, task="t1", downstream="implement", critical=True, irrev=True)
            led.add("hold_opened_step", "c1", T0 + 5, MAIN, type="implement", source="deny")
            f_live = F.fold(led.rows, T0 + 6)
            self.assertNotIn("contain", f_live.decision_options(f_live.claims["c1"]))
            self.assertNotIn("refute", f_live.decision_options(f_live.claims["c1"]))

            t_drop = T0 + 5 + T3 + 1
            f_drop = F.fold(led.rows, t_drop)
            c_drop = f_drop.claims["c1"]
            self.assertEqual(f_drop.step_effective(c_drop, "implement"), "dropped")
            self.assertFalse(f_drop.blocks_target(c_drop))
            for opt in ("contain", "defer", "refute"):
                self.assertIn(opt, f_drop.decision_options(c_drop))
            led.add("decision", "c1", t_drop, MAIN, chosen="refute", containment="c", revisit="r",
                    options=_refute_opts("irrev refuted"))
            self.assertEqual(F.fold(led.rows, t_drop + 1).claims["c1"].state, "REFUTED")

        with self.subTest(row="judged_fail_awaiting_main_reaudited_amended"):
            led = Led().fail("c1", 2, T0, OWNER, task="t1")
            led.add("handed_to_main", None, T0 + 5, OWNER, cause="ceiling")
            f_am = F.fold(led.rows, T0 + 6)
            self.assertEqual(f_am.claims["c1"].state, "AWAITING_MAIN")
            self.assertIn("refute", f_am.decision_options(f_am.claims["c1"]))

            # Amended, re-audited FAIL -> refute offered
            led.add("amended", "c1", T0 + 7, MAIN, text="amended claim", reason="reword")
            led.dispatch("c1", T0 + 8, MAIN)
            led.verdicts("c1", T0 + 9, ["REFUTE", "REFUTE"], sev=2, owner=MAIN, rnd=1, rev=2)
            f_re = F.fold(led.rows, T0 + 12)
            self.assertIn("refute", f_re.decision_options(f_re.claims["c1"]))

        with self.subTest(row="never_judged_noseat_history_no_refute"):
            led = Led().pending("c1", T0, MAIN, task="t1")
            t_unres = T0 + 1 + 2 * T2 + 5
            led.add("amended", "c1", t_unres, MAIN, text="amended", reason="retry")
            led.dispatch("c1", t_unres + 1, MAIN)
            t_unres2 = t_unres + 2 + 2 * T2 + 5
            f = F.fold(led.rows, t_unres2)
            c = f.claims["c1"]
            self.assertEqual(c.state, "UNRESOLVED")
            self.assertNotIn("refute", f.decision_options(c))

        with self.subTest(row="amended_handed_before_reaudit_no_refute_B4_8"):
            led = Led().fail("c1", 2, T0, OWNER, task="t1")
            led.add("amended", "c1", T0 + 5, OWNER, text="new text", reason="fix")
            led.add("rev_exhausted", "c1", T0 + 6, OWNER, revision=2)
            f = F.fold(led.rows, T0 + 7)
            c = f.claims["c1"]
            self.assertEqual(c.state, "AWAITING_MAIN")
            self.assertEqual(c.seats, {})
            self.assertFalse(F.Fold.never_judged(c))
            self.assertTrue(F.Fold.never_judged(c, current=True))
            self.assertNotIn("refute", f.decision_options(c))
            led.add("decision", "c1", T0 + 8, MAIN, chosen="refute", options=_refute_opts("unreviewed rev"))
            self.assertEqual(F.fold(led.rows, T0 + 9).claims["c1"].state, "AWAITING_MAIN")

    def test_reaudit_open_uses_at_cap(self):
        # Task t1 at C4, task t2 has a historic ceiling orphan -> t2 still has room under (owner, "t2")
        led = Led()
        for i in range(C4):
            led.pending(f"m{i}", T0 + i, OWNER, task="t1")
        led.declared("c_ceil", T0 + 20, OWNER, task="t2")
        led.add("ceiling", "c_ceil", T0 + 21, OWNER, round=1)
        f = F.fold(led.rows, T0 + 22)
        c = f.claims["c_ceil"]
        self.assertEqual((c.state, c.cause), ("ORPHANED", "ceiling"))
        self.assertEqual(f.rounds_by_owner[OWNER], C4)
        self.assertFalse(f.at_cap(c, {}))
        self.assertTrue(F.Fold.reaudit_open(c, f))

        # Now fill task t2 to C4 as well -> at_cap is True, reaudit_open is False until one closes
        for i in range(C4):
            led.pending(f"n{i}", T0 + 30 + i, OWNER, task="t2")
        f_cap = F.fold(led.rows, T0 + 50)
        self.assertTrue(f_cap.at_cap(f_cap.claims["c_ceil"], {}))
        self.assertFalse(F.Fold.reaudit_open(f_cap.claims["c_ceil"], f_cap))
        self.assertNotIn("re-audit", f_cap.decision_options(f_cap.claims["c_ceil"]))

        led.verdicts("n0", T0 + 51, ["CONFIRM", "CONFIRM"], owner=OWNER)
        f_room = F.fold(led.rows, T0 + 55)
        self.assertFalse(f_room.at_cap(f_room.claims["c_ceil"], {}))
        self.assertTrue(F.Fold.reaudit_open(f_room.claims["c_ceil"], f_room))
        led.add("decision", "c_ceil", T0 + 56, MAIN, chosen="re-audit")
        self.assertEqual(F.fold(led.rows, T0 + 57).claims["c_ceil"].state, "REGISTERED")

    def test_c5_lineage_counts_succeeds(self):
        with self.subTest(row="registration_succeeds_chain_and_cap"):
            led = Led().fail("p0", 2, T0, MAIN, task="t1", downstream="implement", critical=True)
            led.add("decision", "p0", T0 + 5, MAIN, chosen="fix-full")
            led.declared("p1", T0 + 6, MAIN, task="t1", downstream="implement", succeeds="p0")
            led.dispatch("p1", T0 + 7, MAIN).vote_launch("p1", T0 + 7, MAIN)
            led.verdicts("p1", T0 + 8, ["REFUTE", "REFUTE"], sev=2, owner=MAIN)
            led.add("decision", "p1", T0 + 12, MAIN, chosen="fix-full")
            led.declared("p2", T0 + 13, MAIN, task="t1", downstream="implement", succeeds="p1")
            led.dispatch("p2", T0 + 14, MAIN).vote_launch("p2", T0 + 14, MAIN)
            led.verdicts("p2", T0 + 15, ["REFUTE", "REFUTE"], sev=2, owner=MAIN)
            f = F.fold(led.rows, T0 + 20)
            self.assertEqual((f.claims["p0"].lineage_len, f.claims["p1"].lineage_len, f.claims["p2"].lineage_len), (0, 1, 2))
            self.assertFalse(f.lineage_room(f.claims["p2"]))
            self.assertFalse(f.blocks_target(f.claims["p2"]))
            opts = f.decision_options(f.claims["p2"])
            self.assertNotIn("fix-full", opts)
            self.assertNotIn("fix-staged", opts)
            for o in ("contain", "defer", "refute"):
                self.assertIn(o, opts)

            # fix-full ignored at cap, succeeds over cap -> succeeds_invalid
            led_bad = Led()
            led_bad.rows = list(led.rows)
            led_bad.add("decision", "p2", T0 + 21, MAIN, chosen="fix-full")
            led_bad.declared("p3", T0 + 22, MAIN, task="t1", downstream="implement", succeeds="p2")
            f_bad = F.fold(led_bad.rows, T0 + 23)
            self.assertEqual(f_bad.claims["p2"].state, "FAIL")
            self.assertEqual(f_bad.claims["p2"].decided, "")
            self.assertIn("succeeds_invalid", [p.split(":")[0] for p in f_bad.problems])

            # blank refute-option reason ignored (B7-5), valid refute accepted at C5 cap
            led_blank = Led()
            led_blank.rows = list(led.rows)
            led_blank.add("decision", "p2", T0 + 21, MAIN, chosen="refute", containment="c", revisit="r",
                          options=_refute_opts("   "))
            self.assertEqual(F.fold(led_blank.rows, T0 + 22).claims["p2"].state, "FAIL")

            led.add("decision", "p2", T0 + 21, MAIN, chosen="refute", containment="c", revisit="r",
                    options=_refute_opts("cap exit refute"))
            self.assertEqual(F.fold(led.rows, T0 + 22).claims["p2"].state, "REFUTED")

        with self.subTest(row="decision_link_and_two_predecessors_max"):
            led = Led().fail("a0", 2, T0, MAIN, task="t1", downstream="implement")
            led.add("decision", "a0", T0 + 5, MAIN, chosen="fix-full")
            led.declared("a1", T0 + 6, MAIN, task="t1", downstream="implement", succeeds="a0")
            led.dispatch("a1", T0 + 7, MAIN).vote_launch("a1", T0 + 7, MAIN)
            led.verdicts("a1", T0 + 8, ["REFUTE", "REFUTE"], sev=2, owner=MAIN)
            led.fail("b0", 2, T0 + 10, MAIN, task="t1", downstream="implement")
            # Register fix claim before decisions, then link both a1 (ll=1 -> 2) and b0 (ll=0 -> 1)
            led.passed("fix", T0 + 15, MAIN, task="t1", downstream="implement")
            led.add("decision", "a1", T0 + 20, MAIN, chosen="fix-full", successor="fix")
            led.add("decision", "b0", T0 + 21, MAIN, chosen="fix-full", successor="fix")
            f = F.fold(led.rows, T0 + 22)
            self.assertEqual(f.claims["fix"].lineage_len, 2)
            self.assertEqual((f.claims["a1"].state, f.claims["b0"].state), ("CORRECTED", "CORRECTED"))

    def test_c5_skips_unjudged_predecessor(self):
        cases = (
            ("unresolved_noseat_only", lambda led: (
                led.pending("p", T0, MAIN, task="t1", downstream="implement"),
                led.add("decision", "p", T0 + 1 + 2 * T2 + 5, MAIN, chosen="fix-full"),
                T0 + 1 + 2 * T2 + 6,
            ), 0),
            ("orphaned_never_dispatched", lambda led: (
                led.declared("p", T0, MAIN, task="t1", downstream="implement"),
                led.add("decision", "p", T0 + T1 + 5, MAIN, chosen="fix-full"),
                T0 + T1 + 6,
            ), 0),
            ("awaiting_main_noseat_only", lambda led: (
                led.pending("p", T0, OWNER, task="t1", downstream="implement"),
                led.add("handed_to_main", None, T0 + 2, OWNER, cause="ceiling"),
                led.add("decision", "p", T0 + 3, MAIN, chosen="fix-full"),
                T0 + 4,
            ), 0),
            ("unresolved_insufficient_counted", lambda led: (
                led.pending("p", T0, MAIN, task="t1", downstream="implement"),
                led.verdicts("p", T0 + 2, ["INSUFFICIENT", "INSUFFICIENT", "INSUFFICIENT"], owner=MAIN, rnd=1),
                led.verdicts("p", T0 + 10, ["INSUFFICIENT", "INSUFFICIENT", "INSUFFICIENT"], owner=MAIN, rnd=2),
                led.add("decision", "p", T0 + 15, MAIN, chosen="fix-full"),
                T0 + 16,
            ), 1),
            ("history_judged_counted", lambda led: (
                led.fail("p", 2, T0, OWNER, task="t1", downstream="implement"),
                led.add("amended", "p", T0 + 5, OWNER, text="revised", reason="reword"),
                led.add("handed_to_main", None, T0 + 6, OWNER, cause="ceiling"),
                led.add("decision", "p", T0 + 7, MAIN, chosen="fix-full"),
                T0 + 8,
            ), 1),
        )
        for name, setup, expected_ll in cases:
            with self.subTest(row=name):
                led = Led()
                *_, t_succ = setup(led)
                led.declared("s1", t_succ, MAIN, task="t1", downstream="implement", succeeds="p")
                f = F.fold(led.rows, t_succ + 1)
                self.assertEqual(f.claims["s1"].lineage_len, expected_ll)
                self.assertEqual(f.link_len(f.claims["p"]), expected_ll)

    def test_succeeds_to_refuted_not_linked(self):
        led = Led().fail("p1", 2, T0, MAIN, task="t1", downstream="implement")
        led.add("decision", "p1", T0 + 5, MAIN, chosen="refute", options=_refute_opts("false"))
        led.declared("s1", T0 + 6, MAIN, task="t1", downstream="implement", succeeds="p1")
        f = F.fold(led.rows, T0 + 7)
        p1, s1 = f.claims["p1"], f.claims["s1"]
        self.assertEqual(p1.state, "REFUTED")
        self.assertIsNone(p1.successor)
        self.assertEqual((s1.state, s1.succeeds, s1.preds, s1.lineage_len), ("REGISTERED", None, [], 0))
        self.assertIn("succeeds_invalid", [p.split(":")[0] for p in f.problems])

    def test_c2_state_per_owner(self):
        led = Led().declared("c1", T0, OWNER, task="t1").declared("c2", T0 + 1, OTHER, task="t1")
        for i in range(C2):
            led.add("reg_denied", None, T0 + 2 + i, OWNER, kind="entry", call=f"a-{i}")
        led.add("reg_denied", None, T0 + 10, OTHER, kind="entry", call="b-0")
        led.add("bypass", None, T0 + 11, OWNER, kind="entry", call="a-final")
        # Reset for OTHER does not clear OWNER
        led.add("dispatched", "c2", T0 + 12, OTHER, round=1)
        self.assertEqual(F.c2_state(led.rows, owner=OWNER), {"run": C2, "spent": True, "bypass_written": True})
        self.assertEqual(F.c2_state(led.rows, owner=OTHER), {"run": 0, "spent": False, "bypass_written": False})
        # Reset for OWNER clears only OWNER
        led.add("dispatched", "c1", T0 + 13, OWNER, round=1)
        self.assertEqual(F.c2_state(led.rows, owner=OWNER), {"run": 0, "spent": False, "bypass_written": False})
        # owner=None keeps session-wide count
        led.add("reg_denied", None, T0 + 14, OWNER, kind="entry", call="a-after")
        led.add("reg_denied", None, T0 + 15, OTHER, kind="entry", call="b-after")
        self.assertEqual(F.c2_state(led.rows)["run"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
