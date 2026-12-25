#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Liveness and stall-regression tests for claim-audit:
- C4 open audit debt release and carried-charge transfer (`StallLiveness`, `HoldStepFix`, `OneToManySuccessor`, `DedupeAtRoundCap`);
- SubagentStop partial fallback & never-audited refund (`PartialFallbackRegistration`, `StallReviewFollowupFixes`, `test_g7_random_ledger_liveness_property`);
- property test (`test_g8_gate_liveness`) driving real gate, step, stop, and author decisions on a temp ledger, checking invariants I1-I7, D-07 items 2-3, no refusal without a pending freeing event, and bounded resolution;
- Table suites `test_d1_d4_regressions`, `test_handoff_routes` (R1-R8), and `test_i6_option_at_cap`.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_stall_liveness.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_stall_liveness.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (TESTS_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
from _hookharness import HOOKS_DIR  # noqa: E402
if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_ladder as LD  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_pass_gate as PG  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_step as STEP  # noqa: E402
import _claim_stop as ST  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402

SESSION = "s1"
MAIN = "s1:main"
AUTHOR = "s1:a1"
T0 = 10_000.0
CAP = S.const("C4_rounds_per_owner")
C2_CAP = S.const("C2_validation_denies")
C3_CAP = S.const("C3_main_blocks")
C5_CAP = S.const("C5_lineage_cap")
C7_CAP = S.const("C7_amend_cap")
C8_CAP = S.const("C8_author_hold_ceiling")
C9_CAP = S.const("C9_rounds_lifetime")
T1 = S.const("T1_idle_s")
T2 = S.const("T2_round_s")
T3 = S.const("T3_hold_step_s")
T4 = S.const("T4_author_wait_s")
PROVE = {"CLAIM_GATE_PROVE": "main:Skill,main:Agent,subagent:Agent"}
FINDING = {
    1: {"scope": "wording", "impact": "none", "cost": "S"},
    2: {"scope": "core", "impact": "part", "cost": "S"},
    3: {"scope": "core", "impact": "irreversible", "cost": "M"},
}


def _lineage(led, n, t, linked=True):
    """`n` times: a claim of main FAILs, main decides fix-full, a PASS claim of main (linked by `succeeds`) closes it."""
    k = 0
    for _ in range(n):
        k += 1
        a = f"c{k}"
        led.fail(a, 2, t, MAIN, downstream="agent:x"); t += 100
        led.add("decision", a, t, MAIN, chosen="fix-full"); t += 10
        k += 1
        kw = {"succeeds": a} if linked else {}
        led.passed(f"c{k}", t, MAIN, downstream="agent:x", **kw); t += 100
    return k, t


def _assert_i1(tc, fold, ctx=""):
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
        tc.assertEqual(fold.debt.get(k, 0), expected.get(k, 0), f"I1 debt mismatch for {k} ({ctx})")
        tc.assertGreaterEqual(fold.debt.get(k, 0), 0, f"I1 negative debt for {k} ({ctx})")
    owner_sum = {}
    for (ow, _tk), v in fold.debt.items():
        owner_sum[ow] = owner_sum.get(ow, 0) + v
    tc.assertEqual(fold.rounds_by_owner, owner_sum, f"I1 rounds_by_owner mismatch ({ctx})")


class StallLiveness(unittest.TestCase):
    def test_linked_pass_successor_frees_cap(self):
        led = Led()
        k, t = _lineage(led, CAP, T0)
        f = F.fold(led.rows, t)
        self.assertEqual(f.problems, [])
        self.assertEqual(f.rounds_by_owner.get(MAIN, 0), 0)

    def test_ninth_claim_is_audited_not_orphaned(self):
        led = Led()
        k, t = _lineage(led, CAP, T0)
        z = f"c{k + 1}"
        led.registered(z, t + 1, MAIN); led.add("dispatched", z, t + 2, MAIN, round=1)
        c = F.fold(led.rows, t + 3).claims[z]
        self.assertNotEqual((c.state, c.cause), ("ORPHANED", "ceiling"))

    def test_refund_is_once_and_bounded(self):
        led = Led()
        k, t = _lineage(led, 1, T0)
        f = F.fold(led.rows, t)
        self.assertEqual(f.rounds_by_owner.get(MAIN, 0), 0)
        self.assertEqual(f.claims["c1"].charged, 0)          # zeroed: no second refund
        self.assertGreaterEqual(min(f.rounds_by_owner.values()), 0)

    def test_unlinked_replacement_keeps_cap_for_unverified_work(self):
        led = Led()
        k, t = _lineage(led, CAP, T0, linked=False)
        self.assertEqual(F.fold(led.rows, t).rounds_by_owner.get(MAIN, 0), CAP)

    def test_round_cap_refusal_keeps_claim_registered_at_spent_cap(self):
        led = Led()
        k, t = _lineage(led, CAP, T0, linked=False)           # cap spent
        z = f"c{k + 1}"
        led.registered(z, t + 1, MAIN, label="z-lbl", downstream="agent:x")
        # Spend C2 via counted `prompt_mismatch` refusals (not `round`, which skips).
        for i in range(C2_CAP):
            led.add("launch_denied", None, t + 2 + i, MAIN, kind="prompt_mismatch", call=f"pm-{i}")
        f = F.fold(led.rows, t + 10)
        self.assertTrue(F.c2_state(led.rows, owner=MAIN)["spent"])
        self.assertTrue(f.at_cap(f.claims[z]))
        self.assertEqual(L.plan_open_batch(f, [z], t + 10), (["round_cap"], []))
        payload = {
            "session_id": SESSION, "tool_use_id": "tu-z", "tool_name": "Agent",
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": G.dispatch_prompt(f, [z])},
        }
        res, specs = G.gate_decision(payload, led.rows, f, t + 10, {}, root=None, env=PROVE)
        self.assertEqual((res["decision"], res["kind"]), ("deny", "round_cap"))
        self.assertEqual([s[0] for s in specs], ["reg_denied"])
        f_after = F.fold(L.pseudo_rows(led.rows, specs, t + 10), t + 10)
        self.assertEqual(f_after.claims[z].state, "REGISTERED")
        self.assertEqual(f_after.claims[z].cause, "")

        # Closing an existing open claim via real main decision frees room for `z` without hand-setting debt.
        # `_lineage` leaves `c1` AWAITING_MAIN(decided=fix-full) with PASS sibling `c2` (neither superseded nor closed).
        led.add("decision", "c1", t + 12, MAIN, chosen="fix-full", successor="c2")
        f_room = F.fold(led.rows, t + 13)
        self.assertFalse(f_room.at_cap(f_room.claims[z]))
        res2, specs2 = G.gate_decision(payload, led.rows, f_room, t + 13, {}, root=None, env=PROVE)
        self.assertEqual(res2["decision"], "allow")
        self.assertTrue(any(s[0] == "dispatched" and s[1] == z for s in specs2), specs2)


def _fix_with_pass_successor(first_decision):
    """c1 FAILs (downstream agent:x), main decides `first_decision`, a PASS claim c2 of the same downstream agent exists."""
    led = Led()
    led.fail("c1", 2, T0, MAIN, downstream="agent:x")
    led.add("decision", "c1", T0 + 10, MAIN, chosen=first_decision)
    led.passed("c2", T0 + 100, MAIN, downstream="agent:x")
    return led


class HoldStepFix(unittest.TestCase):
    """Issue 33 change 4a: a claim main decided `hold-step` can still be closed by `fix-full` naming a PASS successor."""

    def test_fix_full_on_hold_step_claim_closes_it_with_pass_successor(self):
        led = _fix_with_pass_successor("hold-step")
        led.add("decision", "c1", T0 + 200, MAIN, chosen="fix-full", successor="c2")
        f = F.fold(led.rows, T0 + 300)
        c = f.claims["c1"]
        self.assertEqual(f.problems, [])
        self.assertEqual((c.state, c.cause, c.successor, f.claims["c2"].succeeds), ("CORRECTED", "superseded", "c2", "c1"))
        self.assertEqual(f.rounds_by_owner.get(MAIN, 0), 0)

    def test_fix_full_without_a_pass_successor_stays_refused_on_hold_step_claim(self):
        led = Led()
        led.fail("c1", 2, T0, MAIN, downstream="agent:x")
        led.add("decision", "c1", T0 + 10, MAIN, chosen="hold-step")
        led.add("decision", "c1", T0 + 20, MAIN, chosen="fix-full")
        c = F.fold(led.rows, T0 + 30).claims["c1"]
        self.assertEqual((c.state, c.decided), ("AWAITING_MAIN", "hold-step"))

    def test_step_hold_note_names_the_pass_fix_of_a_hold_step_claim(self):
        """Review of issue 33 (F5): change 4a is reachable only if main learns it. The F-6 note of a hold-step claim's step hold names
        each PASS claim that `hold_fix_open` accepts as its fix, so main can decide fix-full naming it (else it waits out T1)."""
        import test_claim_main_stop as MS
        led = MS.down()
        r = MS.rec("c1", "hold-step", options=[MS.opt("hold-step")], downstream_type="dstream-a")
        MS.run(led, MS.carrier(r), now=T0 + 602)
        led.passed("c2", T0 + 700, MAIN, downstream="dstream-a")
        res, _specs, f = MS.run(led, now=T0 + 800)
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].decided), ("AWAITING_MAIN", "hold-step"))
        line = [x for x in res["notes"].splitlines() if x.startswith("- claim c1 (AWAITING_MAIN): dispatch of dstream-a")]
        self.assertEqual(len(line), 1)
        self.assertIn("fix-full or fix-staged with successor c2", line[0])

    def test_main_stop_accepts_the_fix_record_of_a_hold_step_claim(self):
        """Gate review MED (mutant M17): the main-Stop record path of change 4a. `_claim_stop.view` reports the hold-step claim undecided
        when `hold_fix_open` admits the record (`and not holdfix`); without it the ladder refuses the record `already_decided`, the
        refusal issue 33 cause 3 reports, and the claim never closes. The record goes through the Stop, not straight into the fold."""
        import test_claim_main_stop as MS
        led = MS.down()
        MS.run(led, MS.carrier(MS.rec("c1", "hold-step", options=[MS.opt("hold-step")], downstream_type="dstream-a")), now=T0 + 602)
        led.passed("c2", T0 + 700, MAIN, downstream="dstream-a")
        _res, specs, f = MS.run(led, MS.carrier(MS.rec("c1", "fix-full", successor="c2")), now=T0 + 800)
        self.assertEqual(MS.why_of(specs), [])
        self.assertEqual([s[3].get("successor") for s in MS.rows_of(specs, "decision")], ["c2"])
        c1 = f.claims["c1"]
        self.assertEqual((c1.state, c1.cause, c1.successor, f.claims["c2"].succeeds), ("CORRECTED", "superseded", "c2", "c1"))
        self.assertEqual(f.problems, [])

    def test_other_decided_claims_keep_the_second_decision_refusal(self):
        # Stall-review Item 3.2 allows fix-full/fix-staged -> PASS successor closure; non-PASS successors and non-fix second decisions stay refused:
        led = Led()
        led.fail("c1", 2, T0, MAIN, downstream="agent:x")
        led.add("decision", "c1", T0 + 10, MAIN, chosen="fix-staged")
        led.registered("c2", T0 + 100, MAIN, downstream="agent:x")
        led.add("decision", "c1", T0 + 200, MAIN, chosen="fix-full", successor="c2")
        led.add("decision", "c1", T0 + 210, MAIN, chosen="contain", containment="c", revisit="r")
        self.assertEqual(F.fold(led.rows, T0 + 300).claims["c1"].decided, "fix-staged")


class OneToManySuccessor(unittest.TestCase):
    """Issue 33 change 4b: one PASS claim may close several predecessors, each checked on its own; each frees its own charge."""

    def _led(self, n=2):
        led = Led()
        for i in range(n):
            led.fail(f"c{i + 1}", 2, T0 + 100 * i, MAIN, downstream="agent:x")
        led.passed(f"c{n + 1}", T0 + 100 * n, MAIN, downstream="agent:x")
        for i in range(n):
            led.add("decision", f"c{i + 1}", T0 + 1000 + i, MAIN, chosen="fix-full", successor=f"c{n + 1}")
        return led

    def test_one_pass_successor_closes_two_predecessors_and_frees_both(self):
        f = F.fold(self._led().rows, T0 + 2000)
        self.assertEqual(f.problems, [])
        for p in ("c1", "c2"):
            self.assertEqual((f.claims[p].state, f.claims[p].successor), ("CORRECTED", "c3"))
            self.assertEqual(f.claims[p].charged, 0)
        self.assertEqual(f.rounds_by_owner.get(MAIN, 0), 0)

    def test_a_predecessor_with_another_downstream_is_refused(self):
        led = Led()
        led.fail("c1", 2, T0, MAIN, downstream="agent:x")
        led.fail("c2", 2, T0 + 100, MAIN, downstream="agent:y")
        led.passed("c3", T0 + 200, MAIN, downstream="agent:x")
        led.add("decision", "c1", T0 + 1000, MAIN, chosen="fix-full", successor="c3")
        led.add("decision", "c2", T0 + 1001, MAIN, chosen="fix-full", successor="c3")
        f = F.fold(led.rows, T0 + 2000)
        self.assertEqual(f.claims["c1"].state, "CORRECTED")
        self.assertNotEqual(f.claims["c2"].state, "CORRECTED")

    def test_preds_max_bounds_one_successor(self):
        """Review of issue 33 (F4): one successor closes at most PREDS_MAX predecessors; the next one is refused."""
        n = F.PREDS_MAX + 1
        f = F.fold(self._led(n).rows, T0 + 5000)
        closed = [f"c{i + 1}" for i in range(n) if f.claims[f"c{i + 1}"].state == "CORRECTED"]
        self.assertEqual(closed, [f"c{i + 1}" for i in range(F.PREDS_MAX)])
        self.assertEqual(f.claims[f"c{n + 1}"].preds, closed)
        self.assertEqual(f.problems, [f"successor_invalid:seq{len(self._led(n).rows)}"])

    def test_second_predecessor_with_disjoint_evidence_is_refused(self):
        """Review of issue 33 (F4): a second predecessor must share evidence with the successor."""
        led = Led()
        led.fail("c1", 2, T0, MAIN, downstream="agent:x", evidence=["cmd:a"])
        led.fail("c2", 2, T0 + 100, MAIN, downstream="agent:x", evidence=["cmd:b"])
        led.passed("c3", T0 + 200, MAIN, downstream="agent:x", evidence=["cmd:a"])
        led.add("decision", "c1", T0 + 1000, MAIN, chosen="fix-full", successor="c3")
        f = F.fold(led.rows, T0 + 1500)
        self.assertEqual(f.claims["c1"].state, "CORRECTED")
        self.assertFalse(f.successor_ok(f.claims["c2"], "c3", "fix-full"))

    def test_successor_rule_is_total_on_unhashable_evidence(self):
        """Review of issue 33 (F3): the one-to-many evidence overlap is total: a forged row whose evidence holds an object refuses the
        link (no TypeError out of `successor_ok`, which the main Stop calls outside the fold's per-row guard)."""
        led = Led()
        led.fail("c1", 2, T0, MAIN, downstream="agent:x", evidence=[{"a": 1}])
        led.fail("c2", 2, T0 + 50, MAIN, downstream="agent:x", evidence=[{"a": 1}])
        led.passed("c3", T0 + 100, MAIN, downstream="agent:x", evidence=[{"a": 1}])
        led.add("decision", "c1", T0 + 200, MAIN, chosen="fix-full", successor="c3")
        f = F.fold(led.rows, T0 + 300)
        self.assertEqual(f.claims["c1"].state, "CORRECTED")
        self.assertFalse(f.successor_ok(f.claims["c2"], "c3", "fix-full"))
        self.assertFalse(f.hold_fix_open(f.claims["c2"], "fix-full", "c3"))


class DedupeAtRoundCap(unittest.TestCase):
    """At spent C4 cap, a newly registered claim stays REGISTERED and is refused `round_cap` at by-id dispatch;
    re-sending its entry dedupes onto that REGISTERED claim (no second claim), and closing debt frees it to dispatch."""

    def test_resend_of_registered_claim_at_cap_dedupes_and_dispatches_after_close(self):
        led = Led()
        k, t = _lineage(led, CAP, T0, linked=False)
        z = f"c{k + 1}"
        led.registered(z, t + 1, MAIN, label="again",
                       text="the kernel build passes its control check",
                       evidence=["cmd:pytest -q"], downstream="agent:x")
        for i in range(C2_CAP):
            led.add("launch_denied", None, t + 2 + i, MAIN, kind="prompt_mismatch", call=f"pm-{i}")
        f = F.fold(led.rows, t + 10)
        self.assertEqual(f.claims[z].state, "REGISTERED")

        disp_payload = {
            "session_id": SESSION, "tool_use_id": "t-disp", "tool_name": "Agent",
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": G.dispatch_prompt(f, [z])},
        }
        res_cap, specs_cap = G.gate_decision(disp_payload, led.rows, f, t + 10, {}, root=None, env=PROVE)
        self.assertEqual((res_cap["decision"], res_cap["kind"]), ("deny", "round_cap"))
        self.assertEqual([s[0] for s in specs_cap], ["reg_denied"])
        self.assertEqual(F.fold(L.pseudo_rows(led.rows, specs_cap, t + 10), t + 10).claims[z].state, "REGISTERED")

        entry = {
            "label": "again", "claim": "the kernel build passes its control check",
            "claim_kind": "other", "criticality": "routine",
            "irreversible_downstream": False, "downstream_agent": "agent:x",
            "evidence": ["cmd:pytest -q"],
        }
        payload = {
            "session_id": SESSION, "tool_use_id": "t-x", "tool_name": "Agent",
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": json.dumps([entry])},
        }
        _res, specs = G.gate_decision(payload, led.rows, f, t + 11, {}, root=None, env=PROVE)
        self.assertEqual([s for s in specs if s[0] == "declared"], [])          # no second claim

        led.add("decision", "c1", t + 12, MAIN, chosen="fix-full", successor="c2")
        f_room = F.fold(led.rows, t + 13)
        res_ok, specs_ok = G.gate_decision(disp_payload, led.rows, f_room, t + 13, {}, root=None, env=PROVE)
        self.assertEqual(res_ok["decision"], "allow")
        self.assertTrue(any(s[0] == "dispatched" and s[1] == z for s in specs_ok), specs_ok)


class PartialFallbackRegistration(unittest.TestCase):
    """Issue 33 change 3A: the SubagentStop fallback registers the valid entries of a `claims/plan-<slug>.yaml` and writes one ledger row per
    dropped entry; the all-malformed file still registers nothing and blocks."""

    def _run(self, claims):
        import test_claim_author_register_from_yaml as Y
        case = Y.Case("test_unintercepted_dispatch_registers_the_claims_of_claims_yaml")
        case.setUp()
        self.addCleanup(case.doCleanup if hasattr(case, "doCleanup") else (lambda: None))
        self.addCleanup(case._td.cleanup)
        case.unintercepted()
        out = case.run_hook(claims=claims)
        return case, out

    def test_valid_entry_registers_and_dropped_entry_gets_a_ledger_row(self):
        import test_claim_author_register_from_yaml as Y
        bad = Y.ENTRY.format(text="x", label="bad-one").replace("critical", "bogus-criticality")
        case, out = self._run(Y.yaml_of(("The cache is bounded by the size cap", "cache-bounded")) + bad)
        self.assertEqual([r["data"]["label"] for r in case.declared()], ["cache-bounded"])
        gaps = [r for r in case.rows() if r.get("kind") == "hook_gap" and (r.get("data") or {}).get("what") == "entry_dropped"]
        self.assertEqual(len(gaps), 1)
        self.assertIn("entry 2", gaps[0]["data"]["problem"])
        self.assertIn("NOT registered", out)

    def test_all_malformed_registers_nothing(self):
        import test_claim_author_register_from_yaml as Y
        bad = Y.ENTRY.format(text="x", label="bad-one").replace("critical", "bogus-criticality")
        case, out = self._run("claims:\n" + bad)
        self.assertEqual(case.declared(), [])
        self.assertIn('"block"', out)

    def test_partial_registration_spends_no_author_stop(self):
        """Review of issue 33 (F2): a partial registration records its dropped entries as `hook_gap` rows only; it adds no `hold_block`
        row to the author's hold (live from the `declared` rows it just wrote), so it spends no stop of the safety ceiling
        `C8_author_hold_ceiling`, as the full registration spends none."""
        import test_claim_author_register_from_yaml as Y
        bad = Y.ENTRY.format(text="x", label="bad-one").replace("critical", "bogus-criticality")
        case, _out = self._run(Y.yaml_of(("The cache is bounded by the size cap", "cache-bounded")) + bad)
        rows = case.rows()
        self.assertEqual([r for r in rows if r.get("kind") == "hold_block" and r.get("owner") == Y.OWNER], [])
        h = F.fold(rows, max(r["at"] for r in rows)).hold_state(Y.OWNER)
        self.assertEqual((h["live"], h["stops"], h["blocks"]), (True, 0, 0))

    def test_never_audited_refund_is_once_per_claim(self):
        """never-audited hand-off releases current revision's `charged_rev` from C4 debt while C9 lifetime keeps growing,
        and `reaudit_open` closes once open C4 debt reaches CAP."""
        import test_claim_main_reaudit as RA
        led = RA.Led()
        led.seatless_handed("c1", RA.AUTHOR)
        # Re-audit + never-audited hand-off releases charged_rev each time while lifetime advances.
        led.add("decision", "c1", MAIN, chosen="re-audit")
        led.declare("x0", RA.AUTHOR)
        led.add("dispatched", "c1", RA.AUTHOR, round=1)
        led.add("handed_to_main", None, RA.AUTHOR, cause="ceiling")
        f = led.fold()
        self.assertEqual(f.claims["c1"].charged, 0)
        self.assertEqual(f.lifetime.get((RA.AUTHOR, ""), 0), 2)
        self.assertEqual(f.problems, [])
        # `never-audited` stays reaudit_open even when `(MAIN, "")` is at CAP (unlike `ceiling` orphans); `ceiling` closes at CAP.
        led.declare("c_ceil", MAIN)
        led.add("ceiling", "c_ceil", MAIN, round=1)
        for i in range(CAP):
            led.declare(f"fill{i}", MAIN)
            led.add("dispatched", f"fill{i}", MAIN, round=1)
        f_cap = led.fold()
        self.assertTrue(F.Fold.reaudit_open(f_cap.claims["c1"], f_cap))
        self.assertFalse(F.Fold.reaudit_open(f_cap.claims["c_ceil"], f_cap))

    def test_never_audited_hand_off_gives_its_round_back_once(self):
        """a claim handed off with no reviewer ever judging it costs the cap nothing (revert `_refund_unjudged` in `_hold_release`: fails)."""
        import test_claim_main_reaudit as RA
        led = RA.Led()
        led.declare("c1", RA.AUTHOR); led.add("dispatched", "c1", RA.AUTHOR, round=1)
        owner_before = led.fold().rounds_by_owner.get(RA.AUTHOR, 0)
        self.assertEqual(owner_before, 1)                                  # charged while the round is open
        led.add("handed_to_main", None, RA.AUTHOR, cause="ceiling")
        f = led.fold()
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].cause), ("ORPHANED", "never-audited"))
        self.assertEqual(f.rounds_by_owner.get(RA.AUTHOR, 0), 0)
        self.assertEqual(f.claims["c1"].charged, 0)

    def test_judged_hand_off_keeps_its_charge(self):
        """A claim that had a vote seat is judged work: its hand-off moves its charge to main."""
        import test_claim_main_reaudit as RA
        led = RA.Led().declare("c1", RA.AUTHOR)
        led.add("dispatched", "c1", RA.AUTHOR, round=1)
        led.add("reviewer_launched", "c1", RA.AUTHOR, round=1, revision=1, launcher="claim-audit-dispatcher", vote=True)
        led.add("handed_to_main", None, RA.AUTHOR, cause="ceiling")
        f = led.fold()
        self.assertEqual(f.rounds_by_owner.get(MAIN, 0), 1)
        self.assertEqual(f.rounds_by_owner.get(RA.AUTHOR, 0), 0)

    def test_judged_unlinked_work_still_holds_the_cap(self):
        """The refund is only for rounds nobody judged: audited failures with unlinked replacements keep their charge."""
        led = Led()
        k, t = _lineage(led, 2, T0, linked=False)
        self.assertEqual(F.fold(led.rows, t).rounds_by_owner.get(MAIN, 0), 2)


class StallReviewFollowupFixes(unittest.TestCase):
    """Stall-review regression suite covering 372 fs-budget-gap-masked, Item 3.2, and G7."""

    def test_hg001_author_own_labels_canonicalize_in_claims_and_dispositions(self):
        import _claim_author as A_mod
        owner = "s1:a1"
        led = Led()
        led.fail("c1", 2, T0, owner, label="cache-bound", critical=False, irrev=False)
        f = F.fold(led.rows, T0 + 5)
        open_fids = list(f.finding_ids("c1")[1])
        self.assertTrue(open_fids)
        msg = "Done.\n```json\n" + json.dumps({
            "claims": ["cache-bound"],
            "claim-dispositions": [
                {"claim_id": "cache-bound", "finding_id": fid, "action": "corrected", "ref": "src/a.py:10"}
                for fid in open_fids
            ],
            "status": {"state": "done"},
        }) + "\n```"

        class _OkFs:
            def exists(self, _p):
                return True

            def newer_than(self, _p, _t):
                return True

        view = {"session_id": "s1", "agent_id": "a1", "agent_type": "plan", "report": msg, "fs": _OkFs()}
        res, specs = A_mod.author_decision(view, led.rows, f, T0 + 5, ks=None)
        self.assertEqual(res["decision"], "allow", (res, specs))
        self.assertIn("closed_disposition", [s[0] for s in specs])

    def test_fs_budget_gap_not_masked_by_entry_dropped_gap(self):
        import _claim_author as A_mod
        owner = "s1:a1"
        led = Led()
        led.fail("c1", 2, T0, owner, label="l1", critical=False, irrev=False)
        led.add("hook_gap", None, T0 + 4, None, kind="hold_not_judged", what="entry_dropped", problem="entry 2: bad")
        f = F.fold(led.rows, T0 + 5)
        open_fids = list(f.finding_ids("c1")[1])
        msg = "```json\n" + json.dumps({
            "claims": ["c1"],
            "claim-dispositions": [
                {"claim_id": "c1", "finding_id": fid, "action": "corrected", "ref": "src/a.py:1"}
                for fid in open_fids
            ],
            "status": {"state": "done"},
        }) + "\n```"

        class _BudgetFs:
            def exists(self, _p):
                raise A_mod.Budget()

            def newer_than(self, _p, _t):
                raise A_mod.Budget()

        view = {"session_id": "s1", "agent_id": "a1", "agent_type": "plan", "report": msg, "fs": _BudgetFs()}
        res, specs = A_mod.author_decision(view, led.rows, f, T0 + 5, ks=None)
        self.assertEqual(res["decision"], "fail_open")
        self.assertTrue(any(s[0] == "hook_gap" and s[3].get("what") == "fs_budget" for s in specs), specs)

    def test_hg003_closed_deferred_or_corrected_redecision_is_already_decided(self):
        import test_claim_main_stop as MS
        opt = {"option": "contain", "risk": "LOW", "income": "FULL", "cost": "S", "reversible": True}
        record = {"claim_id": "c1", "options": [opt], "chosen": "contain", "containment": "c", "revisit": "r"}
        for st in ("DEFERRED", "CORRECTED"):
            out = LD.validate_record(record, {"state": st, "decided": False, "blocking": False,
                                              "irrev": False, "downstream": None, "rev_exhausted": False})
            self.assertEqual(out["why"], "already_decided", (st, out))
        led = Led()
        led.fail("c1", 1, T0, MAIN, critical=False, irrev=False)
        led.add("declared", "c2", T0, MAIN, text="other", label="l2", claim_kind="other", evidence=["cmd:y"])  # c2 rests ORPHANED so pending==True (A09) without author handback fallback
        # T1 idle hook-rule closes S1 non-blocking FAIL to DEFERRED with c.decided == "":
        t_after = T0 + T1 + 50
        f = F.fold(led.rows, t_after)
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].decided), ("DEFERRED", ""))
        self.assertEqual(f.claims["c2"].state, "ORPHANED")
        res, specs, _f2 = MS.run(led, MS.carrier(MS.rec("c1", "contain", options=[MS.opt("contain")])), now=t_after)
        self.assertEqual(res["decision"], "allow", (res, specs))
        rejs = [s for s in specs if s[0] == "ladder_rejected"]
        self.assertEqual(len(rejs), 1)
        self.assertEqual(rejs[0][3]["why"], "already_decided")
        self.assertEqual([s for s in specs if s[0] == "main_block"], [])

    def test_hg004_round2_noseat_unresolved_refunds_unjudged_round(self):
        led = Led()
        led.add("declared", "c1", T0, "s1:a1", text="x", label="l1", claim_kind="other", evidence=["cmd:x"])
        led.add("dispatched", "c1", T0 + 1, "s1:a1", round=1)
        t_r2_done = T0 + 1 + 2 * T2 + 5
        f = F.fold(led.rows, t_r2_done)
        self.assertEqual(f.claims["c1"].state, "UNRESOLVED")
        self.assertTrue(f.never_audited(f.claims["c1"]))
        # T2 UNRESOLVED keeps charged until close or never-audited hand-off
        self.assertEqual(f.rounds_by_owner.get("s1:a1", 0), 1)
        self.assertEqual(f.claims["c1"].charged, 1)
        led.add("handed_to_main", None, t_r2_done + 1, "s1:a1", cause="ceiling")
        f_hand = F.fold(led.rows, t_r2_done + 2)
        self.assertEqual((f_hand.claims["c1"].state, f_hand.claims["c1"].cause), ("AWAITING_MAIN", "handed"))
        # T2 UNRESOLVED handed off to AWAITING_MAIN(handed) keeps charged=1 on MAIN until closed by a decision.
        self.assertEqual(f_hand.rounds_by_owner.get(MAIN, 0), 1)
        self.assertEqual(f_hand.claims["c1"].charged, 1)
        led.add("decision", "c1", t_r2_done + 3, MAIN, chosen="defer", containment="bounded", revisit="later")
        f_closed = F.fold(led.rows, t_r2_done + 4)
        self.assertEqual(f_closed.rounds_by_owner.get(MAIN, 0), 0)
        self.assertEqual(f_closed.claims["c1"].charged, 0)

    def test_stall_review_item_3_2_hold_fix_open_accepts_fix_full_and_fix_staged(self):
        for prior in ("hold-step", "fix-full", "fix-staged"):
            led = Led()
            led.fail("c1", 2, T0, MAIN, downstream="implement", evidence=["src/a.py"])
            led.add("decision", "c1", T0 + 10, MAIN, chosen=prior)
            led.passed("c2", T0 + 20, MAIN, downstream="implement", evidence=["src/b.py"])
            f = F.fold(led.rows, T0 + 30)
            self.assertTrue(f.hold_fix_open(f.claims["c1"], "fix-full", "c2"), prior)
            led.add("decision", "c1", T0 + 31, MAIN, chosen="fix-full", successor="c2")
            f2 = F.fold(led.rows, T0 + 32)
            self.assertEqual((f2.claims["c1"].state, f2.claims["c1"].cause), ("CORRECTED", "superseded"))

    def test_hg005_refusal_detail_includes_enums_and_checkout_root_and_cwd_hint(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as wt:
            os.makedirs(os.path.join(wt, "sub"), exist_ok=True)
            with open(os.path.join(wt, "sub", "only_in_wt.py"), "w", encoding="utf-8") as fh:
                fh.write("x = 1\n")
            bad = {
                "label": "l1", "claim": "the cache bound holds under load",
                "claim_kind": "bogus_kind", "criticality": "bogus_crit",
                "irreversible_downstream": False, "downstream_agent": "none",
                "evidence": ["sub/only_in_wt.py"],
            }
            probs = S.validate_claim(bad, root=root, cwd=wt)
            joined = " | ".join(probs)
            self.assertIn("root_cause, design_premise, verification_result, other", joined)
            self.assertIn("critical, routine", joined)
            self.assertIn(root, joined)
            self.assertIn(wt, joined)

    def test_g7_random_ledger_liveness_property(self):
        """G7: across 50 random multi-claim ledgers (including seatless rounds, refutations, and C4 saturation),
        advancing timers or applying available main decisions never leaves an owner permanently deadlocked without
        either a closed state or an eligible decision/re-audit/successor exit."""
        for seed in range(50):
            rng = random.Random(7000 + seed)
            led = Led()
            t = T0
            for idx in range(1, 12):
                cid = f"c{idx}"
                owner = rng.choice([MAIN, "s1:a1"])
                t += rng.randint(1, 30)
                led.add("declared", cid, t, owner, text=f"claim {seed}-{idx}", label=f"lbl-{idx}",
                        claim_kind="other", evidence=[f"cmd:test-{idx}"], downstream="implement",
                        critical=rng.choice([False, True]), irrev=False)
                if rng.random() < 0.85:
                    t += 1
                    led.add("dispatched", cid, t, owner, round=1)
                    mode = rng.choice(["seatless", "pass", "fail", "split"])
                    if mode != "seatless":
                        for s in (1, 2, 3):
                            led.add("reviewer_launched", cid, t + s, owner, round=1, revision=1,
                                    launcher="claim-audit-dispatcher", vote=True)
                        if mode == "pass":
                            led.add("verdict", cid, t + 4, owner, round=1, revision=1, seat="a", verdict="CONFIRM", prompt_ok=True)
                            led.add("verdict", cid, t + 5, owner, round=1, revision=1, seat="b", verdict="CONFIRM", prompt_ok=True)
                            led.add("closed_quorum", cid, t + 5, owner, round=1, revision=1, outcome="confirm")
                        elif mode == "fail":
                            led.add("verdict", cid, t + 4, owner, round=1, revision=1, seat="a", verdict="REFUTE", finding="f1.1.1: x", prompt_ok=True)
                            led.add("verdict", cid, t + 5, owner, round=1, revision=1, seat="b", verdict="REFUTE", finding="f1.1.2: y", prompt_ok=True)
                            led.add("closed_quorum", cid, t + 5, owner, round=1, revision=1, outcome="refute")
                        else:
                            led.add("verdict", cid, t + 4, owner, round=1, revision=1, seat="a", verdict="CONFIRM", prompt_ok=True)
                            led.add("verdict", cid, t + 5, owner, round=1, revision=1, seat="b", verdict="REFUTE", finding="f1.1.1: x", prompt_ok=True)
                if owner != MAIN and rng.random() < 0.5:
                    t += 6
                    led.add("handed_to_main", None, t, owner, cause="ceiling")
                t += rng.choice([5, T2 + 5, T1 + 5])
            f = F.fold(led.rows, t + 2 * T1 + 10)
            self.assertEqual(f.problems, [], f"seed {seed}: {f.problems}")
            for cid, c in f.claims.items():
                if c.state in F.CLOSED:
                    continue
                # Every non-closed claim after 2*T1 must be resting in ORPHANED/AWAITING_MAIN (or FAIL/UNRESOLVED if its author hold is still live) with >=1 decision option!
                allowed = ("FAIL", "UNRESOLVED", "ORPHANED", "AWAITING_MAIN") if f.owner_hold_live(c.owner) else ("ORPHANED", "AWAITING_MAIN")
                self.assertIn(c.state, allowed, (seed, cid, c.state))
                opts = f.decision_options(c)
                self.assertTrue(opts, f"seed {seed} claim {cid} ({c.state}, {c.cause}) has zero decision_options")


# ---- real-event temp-ledger harness, property test, regressions, routes, and I6 ----

_VOCAB = (
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
)


def _distinct_text(n):
    """Materially distinct claim text per integer `n` (token Jaccard < 0.9 across distinct `n`)."""
    a = _VOCAB[n % len(_VOCAB)]
    b = _VOCAB[(n // len(_VOCAB)) % len(_VOCAB)]
    c = _VOCAB[(n // (len(_VOCAB) * len(_VOCAB))) % len(_VOCAB)]
    return f"invariant {a} {b} {c} token_{n} holds under load"


def _setup_workspace(td, session=SESSION, task="t1"):
    os.makedirs(os.path.join(td, ".laiath", "tasks", task, "claims"), exist_ok=True)
    open(os.path.join(td, ".laiath", "tasks", task, "task.json"), "w", encoding="utf-8").close()  # a real task dir holds task.json
    os.makedirs(os.path.join(td, "src"), exist_ok=True)
    for rel in ("src/a.py", "src/b.py", "src/c.py", "out.md"):
        with open(os.path.join(td, rel), "w", encoding="utf-8") as fh:
            fh.write(f"# {rel}\n")
    with open(os.path.join(td, ".laiath", ".current-task"), "w", encoding="utf-8") as fh:
        fh.write(f"tasks/{task}\n")
    key_file = os.path.join(td, "seal.key")
    L.load_key(key_file, create=True)
    return key_file


def _fenced_return(obj):
    return "Done.\n\n```json\n" + json.dumps(obj) + "\n```\n"


def _write_yaml_batch(root, rel_path, entries):
    lines = ["claims:"]
    for e in entries:
        if "withdraw" in e:
            lines.append(f"  - claim_id: {e['claim_id']}")
            if "label" in e:
                lines.append(f"    label: {e['label']}")
            lines.append("    withdraw:")
            lines.append(f"      reason: {json.dumps(e['withdraw']['reason'])}")
            continue
        lines.append(f"  - claim: {json.dumps(e['claim'])}")
        if "claim_id" in e:
            lines.append(f"    claim_id: {e['claim_id']}")
        if "label" in e:
            lines.append(f"    label: {e['label']}")
        lines.append(f"    claim_kind: {e['claim_kind']}")
        lines.append(f"    criticality: {e['criticality']}")
        lines.append(f"    irreversible_downstream: {'true' if e['irreversible_downstream'] else 'false'}")
        lines.append(f"    downstream_agent: {json.dumps(e['downstream_agent'])}")
        lines.append("    evidence:")
        for ev in e["evidence"]:
            lines.append(f"      - {json.dumps(ev)}")
        if "amendment" in e:
            lines.append("    amendment:")
            lines.append(f"      reason: {json.dumps(e['amendment']['reason'])}")
    full = os.path.join(root, rel_path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


class _EnvSim:
    """Drives the real gate, step, stop, and author decision entry points on a temp ledger via `L.transact`."""

    def __init__(self, root, session=SESSION, task="t1", now=T0):
        self.root = root
        self.session = session
        self.task = task
        self.now = now
        self.seq_call = 0
        self.yaml_seq = 0
        self.last_res = None
        self.last_written = []

    def _call_id(self):
        self.seq_call += 1
        return f"tu-{self.seq_call}"

    def rows_and_fold(self):
        rows, probs = L.read_rows(self.root, self.session)
        assert not probs, probs
        return rows, F.fold(rows, self.now)

    def _run_tx(self, fn):
        res, written = L.transact(self.root, self.session, fn, now=self.now)
        self.last_res = res
        self.last_written = written or []
        return res, self.last_written

    def declare_yaml(self, agent_type, agent_id, entry, slug=None):
        self.yaml_seq += 1
        prefix = "main" if agent_id is None else agent_type
        rel = f".laiath/tasks/{self.task}/claims/{prefix}-{slug or self.yaml_seq}.yaml"
        _write_yaml_batch(self.root, rel, [entry])
        self._last_yaml_rel = rel
        payload = {
            "session_id": self.session, "tool_use_id": self._call_id(), "tool_name": "Agent",
            "cwd": self.root,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel}"},
        }
        if agent_id is not None:
            payload["agent_id"] = agent_id
            payload["agent_type"] = agent_type
        return self._run_tx(lambda rows, fold: G.gate_decision(payload, rows, fold, self.now, root=self.root, env=PROVE))

    def amend_or_withdraw_yaml(self, agent_type, agent_id, entry, rel=None):
        if rel is None:
            self.yaml_seq += 1
            prefix = "main" if agent_id is None else agent_type
            rel = f".laiath/tasks/{self.task}/claims/{prefix}-upd-{self.yaml_seq}.yaml"
        _write_yaml_batch(self.root, rel, [entry])
        payload = {
            "session_id": self.session, "tool_use_id": self._call_id(), "tool_name": "Agent",
            "cwd": self.root,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel}"},
        }
        if agent_id is not None:
            payload["agent_id"] = agent_id
            payload["agent_type"] = agent_type
        return self._run_tx(lambda rows, fold: G.gate_decision(payload, rows, fold, self.now, root=self.root, env=PROVE))

    def dispatch_by_id(self, agent_type, agent_id, cid):
        _, fold = self.rows_and_fold()
        payload = {
            "session_id": self.session, "tool_use_id": self._call_id(), "tool_name": "Agent",
            "cwd": self.root,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": G.dispatch_prompt(fold, [cid])},
        }
        if agent_id is not None:
            payload["agent_id"] = agent_id
            payload["agent_type"] = agent_type
        return self._run_tx(lambda rows, f: G.gate_decision(payload, rows, f, self.now, root=self.root, env=PROVE))

    def launch_reviewer(self, cid, rnd=None, launcher_id="d1"):
        _, fold = self.rows_and_fold()
        c = fold.claims[cid]
        use_rnd = rnd if rnd is not None else (1 if c.state == "REGISTERED" else c.round)
        prompt = R.reviewer_prompt([fold.dossier(cid)], use_rnd)
        payload = {
            "session_id": self.session, "tool_use_id": self._call_id(), "tool_name": "Agent",
            "agent_id": launcher_id, "agent_type": "claim-audit-dispatcher", "cwd": self.root,
            "tool_input": {"subagent_type": "claim-reviewer", "prompt": prompt},
        }
        return self._run_tx(lambda rows, f: G.gate_decision(payload, rows, f, self.now, root=self.root, env=PROVE))

    def record_verdict(self, cid, owner, rnd, rev, seat, verdict, sev=2):
        data = {"round": rnd, "revision": rev, "seat": seat, "verdict": verdict, "prompt_ok": True}
        if verdict != "CONFIRM":
            data["finding"] = FINDING[sev]
            data["reason"] = "checked"
        else:
            data["reason"] = "confirmed"
        return self._run_tx(lambda _rows, _fold: ({"decision": "recorded"}, [("verdict", cid, owner, data, self.now)]))

    def author_stop(self, agent_type, agent_id, report="", waited=False, background=False, handback=False):
        class _StaticFs:
            def __init__(self, root):
                self.root = root

            def exists(self, p):
                return isinstance(p, str) and bool(p) and os.path.exists(os.path.join(self.root, p))

            def newer_than(self, p, _ts):
                return isinstance(p, str) and bool(p) and os.path.isfile(os.path.join(self.root, p))

        view = {
            "agent_type": agent_type, "agent_id": agent_id, "session_id": self.session,
            "report": report, "fs": _StaticFs(self.root), "background": background,
            "waited": waited, "reconcile_now": False, "root": self.root,
            "subagents_dir": None, "handback_delivered": handback,
        }
        return self._run_tx(lambda rows, fold: A.author_decision(view, rows, fold, self.now))

    def main_stop(self, records=None, text="done"):
        msg = text
        if records is not None:
            msg = text + "\n```claim-decisions\n" + json.dumps({"claim_followups": list(records)}) + "\n```\n"
        payload = {"session_id": self.session, "last_assistant_message": msg, "cwd": self.root}
        return self._run_tx(lambda rows, fold: ST.stop_decision(payload, rows, fold, self.now, ks=(False, "", []),
                                                                env={}, carrier=msg, root=self.root))

    def step_check(self, downstream_type, prompt="implement task"):
        payload = {
            "session_id": self.session, "tool_use_id": self._call_id(), "tool_name": "Agent",
            "cwd": self.root,
            "tool_input": {"subagent_type": downstream_type, "prompt": prompt},
        }
        return self._run_tx(lambda rows, fold: STEP.step_decision(payload, rows, fold, self.now, ks=(False, "", []),
                                                                  env=PROVE, root=self.root))

    def step_check_pass_gate(self, downstream_type, prompt):
        payload = {
            "session_id": self.session, "tool_use_id": self._call_id(), "tool_name": "Agent",
            "cwd": self.root,
            "tool_input": {"subagent_type": downstream_type, "prompt": prompt},
        }
        return self._run_tx(lambda rows, fold: PG.pass_gate_decision(payload, rows, fold, self.now, root=self.root,
                                                                       ks=(False, "", []), env=PROVE))


def _record_for(fold, cid, chosen, reason="decided by property test", successor=None):
    opt = {"option": chosen, "risk": "LOW", "income": "FULL", "cost": "S", "reversible": True}
    if chosen == "refute":
        opt["reason"] = reason
    rec = {"claim_id": cid, "options": [opt], "chosen": chosen}
    if chosen in ("contain", "defer", "refute") and fold.blocking(fold.claims[cid]):
        rec["containment"] = "guarded manually"
        rec["revisit"] = "next milestone"
    if successor is not None:
        rec["successor"] = successor
    return rec


def _lineage_rounds(fold, cid, memo=None):
    if memo is None:
        memo = {}
    if cid in memo:
        return memo[cid]
    c = fold.claims[cid]
    own_rounds = sum(len(h.get("rounds") or []) for h in c.history) + len(c.opened)
    parents = []
    if c.predecessor and c.predecessor in fold.claims:
        parents.append(c.predecessor)
    for p in c.preds:
        if p in fold.claims:
            parents.append(p)
    best_parent = max((_lineage_rounds(fold, p, memo) for p in parents), default=0)
    memo[cid] = own_rounds + best_parent
    return memo[cid]


class G8GateLivenessProperty(unittest.TestCase):
    """ property test over real gate, step, stop, and author decision functions on a temp ledger."""

    def _assert_all_invariants(self, prev_fold, fold, event_kind, res, written, sim):
        self.assertEqual(fold.problems, [], f"fold problems after {event_kind}: {fold.problems}")
        _assert_i1(self, fold, ctx=event_kind)

        # I2: lifetime monotone non-decreasing; agent key never exceeds C9 via by-id dispatch.
        for k, v in prev_fold.lifetime.items():
            self.assertGreaterEqual(fold.lifetime.get(k, 0), v, f"I2 lifetime decreased on {k} at {event_kind}")

        # I3: agent key debt <= C4 always; non-handoff/non-transfer events never raise any key past max(prev, C4).
        for k, v in fold.debt.items():
            if not F._is_main_owner(k[0]):
                self.assertLessEqual(v, CAP, f"I3 agent debt > C4 on {k} at {event_kind}")
            elif event_kind not in ("author_stop", "main_stop", "time_skip", "amend", "decision", "declare"):
                self.assertLessEqual(v, max(prev_fold.debt.get(k, 0), CAP), f"I3 debt exceeded C4 on {k} at {event_kind}")

        # I4: charged/carried releases only at close, transfer, or never-audited hand-off; plain declare never releases.
        for cid, prev_c in prev_fold.claims.items():
            curr_c = fold.claims[cid]
            if curr_c.charged < prev_c.charged:
                self.assertTrue(
                    curr_c.state in F.CLOSED or (curr_c.state == "ORPHANED" and curr_c.cause == "never-audited"),
                    f"I4 charged decreased on {cid} ({curr_c.state}, {curr_c.cause}) at {event_kind}",
                )
            prev_car = sum(prev_c.carried.values())
            curr_car = sum(curr_c.carried.values())
            if curr_car < prev_car:
                self.assertTrue(
                    curr_c.state in F.CLOSED or (prev_c.state == "REGISTERED" and curr_c.state == "PENDING"),
                    f"I4 carried decreased on {cid} ({prev_c.state}->{curr_c.state}) at {event_kind}",
                )
            # I7: never-audited release returns only current revision's rounds.
            if (prev_c.state != "ORPHANED" and curr_c.state == "ORPHANED" and curr_c.cause == "never-audited"
                    and prev_c.audit_owner == curr_c.audit_owner):
                self.assertEqual(prev_c.charged - curr_c.charged, prev_c.charged_rev,
                                 f"I7 never-audited release mismatch on {cid}")

        if event_kind == "declare" and not any(r.get("kind") == "declared" and "succeeds" in (r.get("data") or {}) for r in written):
            self.assertEqual(sum(fold.debt.values()), sum(prev_fold.debt.values()), "I4 plain declare must not release debt")

        # I5: per-lineage round bound <= (1 + C7) * 2 * (C5 + 1).
        bound_i5 = (1 + C7_CAP) * 2 * (C5_CAP + 1)
        memo = {}
        for cid in fold.claims:
            self.assertLessEqual(_lineage_rounds(fold, cid, memo), bound_i5, f"I5 lineage bound exceeded on {cid}")

        # I6: at C4 debt, some open claim on that key has a freeing option/exit.
        for k, d_amt in fold.debt.items():
            if d_amt >= CAP:
                open_on_k = [
                    c for c in fold.claims.values()
                    if c.state not in F.CLOSED and ((c.audit_owner, c.task or "") == k or c.carried.get(k, 0) > 0)
                ]
                self.assertTrue(open_on_k, f"I6 debt {d_amt} on {k} with no open claim")
                has_exit = any(
                    c.state in ("REGISTERED", "PENDING")
                    or any(o in fold.decision_options(c) for o in ("refute", "contain", "defer", "fix-full", "fix-staged"))
                    or (c.state == "AWAITING_MAIN" and c.decided in ("fix-full", "fix-staged", "hold-step"))
                    or (c.state in ("FAIL", "UNRESOLVED") and fold.owner_hold_live(c.owner))
                    for c in open_on_k
                )
                self.assertTrue(has_exit, f"I6 no freeing exit for key {k} at cap")

        # D-07 items 2-3 detector: refute only when decision_open, current revision judged, and not blocks_target.
        for cid, c in fold.claims.items():
            opts = fold.decision_options(c)
            if "refute" in opts:
                self.assertTrue(fold.decision_open(c), f"D-07 refute offered when not decision_open on {cid}")
                self.assertFalse(fold.never_judged(c, current=True), f"D-07 refute offered on unjudged current rev {cid}")
                self.assertFalse(fold.blocks_target(c), f"D-07 refute offered while blocks_target on {cid}")
            if (c.state in LD.DECIDABLE and not c.decided and c.revision > 1
                    and not c.seats and fold.never_judged(c, current=True)):
                self.assertNotIn("refute", opts, f"D-07 item 3 unreviewed rev {c.revision} offered refute on {cid}")

        # No refusal without a pending freeing event.
        if isinstance(res, dict) and res.get("decision") == "deny":
            open_claims = [c for c in fold.claims.values() if c.state not in F.CLOSED]
            has_pending = bool(open_claims) or res.get("kind") == "step_null_claims"
            self.assertTrue(has_pending, f"refusal {res.get('kind')} with no pending freeing event")

    def _run_c9_and_i7_and_d07_phase(self, sim):
        """Deterministic coverage of C9 exhaustion, I7 amend-then-handoff, withdraw-never-judged, and D-07 items 2-3."""
        # Part A: I7 + D-07 item 3: rev 1 fails (judged), amend to rev 2, dispatch round 1, then C8 ceiling -> ORPHANED(never-audited)
        # releasing ONLY rev 2's round (rev 1 stays charged); also test withdraw refusal on judged rev 2 and refute refusal.
        ev_counter = 0

        def next_entry(owner_type, ds="implement", irrev=False, ev=("src/a.py",)):
            nonlocal ev_counter
            ev_counter += 1
            return {
                "label": f"det-{ev_counter}",
                "claim": _distinct_text(500 + ev_counter),
                "claim_kind": "other",
                "criticality": "critical" if irrev else "routine",
                "irreversible_downstream": irrev,
                "downstream_agent": ds,
                "evidence": list(ev),
            }

        def step(kind, fn):
            _, prev_f = sim.rows_and_fold()
            res, written = fn()
            _, curr_f = sim.rows_and_fold()
            self._assert_all_invariants(prev_f, curr_f, kind, res, written, sim)
            return res, written, curr_f

        # 1. I7 + D-07 item 3 on author a1 (plan)
        plan_i7_rel = ".laiath/tasks/t1/claims/plan-i7.yaml"
        step("declare", lambda: sim.declare_yaml("plan", "a1", next_entry("plan", ds="runner", irrev=False), slug="i7"))
        _, f = sim.rows_and_fold()
        cid_i7 = max(f.claims, key=lambda x: int(x[1:]))
        step("launch", lambda: sim.launch_reviewer(cid_i7, 1))
        step("verdict", lambda: sim.record_verdict(cid_i7, f"{SESSION}:a1", 1, 1, "s0", "REFUTE", sev=2))
        step("verdict", lambda: sim.record_verdict(cid_i7, f"{SESSION}:a1", 1, 1, "s1", "REFUTE", sev=2))
        # Withdraw after judged rev 1 must be refused.
        res_wd_bad, _, _ = step("withdraw", lambda: sim.amend_or_withdraw_yaml(
            "plan", "a1", {"claim_id": cid_i7, "withdraw": {"reason": "cannot withdraw judged"}}, rel=plan_i7_rel))
        self.assertEqual((res_wd_bad["decision"], res_wd_bad["kind"]), ("deny", "entry"))
        # Amend to rev 2 in the same plan-i7.yaml, open round 1 of rev 2 (charged_rev=1, charged=2).
        ev_counter += 1
        step("amend", lambda: sim.amend_or_withdraw_yaml("plan", "a1", {
            "claim_id": cid_i7, "label": "det-1", "claim": _distinct_text(600 + ev_counter),
            "claim_kind": "other", "criticality": "routine", "irreversible_downstream": False,
            "downstream_agent": "runner", "evidence": ["src/a.py"],
            "amendment": {"reason": "reworded for rev 2"},
        }, rel=plan_i7_rel))
        step("dispatch", lambda: sim.dispatch_by_id("plan", "a1", cid_i7))
        # Exhaust C8 author stops so hold releases -> ORPHANED(never-audited) with charged==1 (I7).
        for _ in range(C8_CAP + 1):
            r_stop, _, f_stop = step("author_stop", lambda: sim.author_stop("plan", "a1", report=""))
            if r_stop.get("decision") == "handed":
                break
        self.assertEqual((f_stop.claims[cid_i7].state, f_stop.claims[cid_i7].cause), ("ORPHANED", "never-audited"))
        self.assertEqual(f_stop.claims[cid_i7].charged, 1)
        # D-07 item 3: unreviewed rev 2 is not refutable; refute record is refused `no_eligible`.
        self.assertNotIn("refute", f_stop.decision_options(f_stop.claims[cid_i7]))
        _, w_ref_rej, _ = step("main_stop", lambda: sim.main_stop([_record_for(f_stop, cid_i7, "refute")]))
        self.assertTrue(any(r["kind"] == "ladder_rejected" and r["data"]["why"] == "no_eligible" for r in w_ref_rej))
        # Main closes cid_i7 with defer so debt is 0 before C9 exhaustion loop.
        _, f_stop2 = sim.rows_and_fold()
        step("decision", lambda: sim.main_stop([_record_for(f_stop2, cid_i7, "defer")]))

        # 2. Withdraw-never-judged on PENDING + late verdict ignored
        _, written, _ = step("declare", lambda: sim.declare_yaml("debug", "a2", next_entry("debug", ds="runner")))
        cid_wd = next(r["claim_id"] for r in written if r["kind"] == "declared")
        step("launch", lambda: sim.launch_reviewer(cid_wd, 1))
        step("withdraw", lambda: sim.amend_or_withdraw_yaml("debug", "a2", {
            "claim_id": cid_wd, "withdraw": {"reason": "superseded by observation"},
        }))
        _, f_wd = sim.rows_and_fold()
        task_key = f".laiath/tasks/{sim.task}"
        self.assertEqual((f_wd.claims[cid_wd].state, f_wd.claims[cid_wd].cause), ("CORRECTED", "withdrawn"))
        self.assertEqual(f_wd.debt.get((f"{SESSION}:a2", task_key), 0), 0)
        step("verdict", lambda: sim.record_verdict(cid_wd, f"{SESSION}:a2", 1, 1, "s0", "CONFIRM"))
        _, f_late = sim.rows_and_fold()
        self.assertEqual(f_late.claims[cid_wd].state, "CORRECTED")
        step("author_stop", lambda: sim.author_stop("debug", "a2", report=_fenced_return({
            "claims": [cid_wd], "claim-dispositions": [], "status": {"state": "done", "artifact": "out.md"},
        })))

        # 3. C9 exhaustion for agent a2 (lifetime reaches C9_CAP=24, by-id dispatch refused `lifetime_cap`, handoff to main frees it)
        _, f_now = sim.rows_and_fold()
        owner_a2 = f"{SESSION}:a2"
        while f_now.lifetime.get((owner_a2, task_key), 0) < C9_CAP:
            lt_cur = f_now.lifetime.get((owner_a2, task_key), 0)
            _, w, _ = step("declare", lambda: sim.declare_yaml("debug", "a2", next_entry("debug", ds="runner")))
            cid_loop = next(r["claim_id"] for r in w if r["kind"] == "declared")
            step("launch", lambda: sim.launch_reviewer(cid_loop, 1))
            if C9_CAP - lt_cur >= 2:
                step("verdict", lambda: sim.record_verdict(cid_loop, owner_a2, 1, 1, "s0", "CONFIRM"))
                step("verdict", lambda: sim.record_verdict(cid_loop, owner_a2, 1, 1, "s1", "REFUTE", sev=2))
                step("verdict", lambda: sim.record_verdict(cid_loop, owner_a2, 1, 1, "s2", "INSUFFICIENT", sev=2))
                step("launch", lambda: sim.launch_reviewer(cid_loop, 2))
                step("verdict", lambda: sim.record_verdict(cid_loop, owner_a2, 2, 1, "s0", "CONFIRM"))
                step("verdict", lambda: sim.record_verdict(cid_loop, owner_a2, 2, 1, "s1", "CONFIRM"))
            else:
                step("verdict", lambda: sim.record_verdict(cid_loop, owner_a2, 1, 1, "s0", "CONFIRM"))
                step("verdict", lambda: sim.record_verdict(cid_loop, owner_a2, 1, 1, "s1", "CONFIRM"))
            _, f_now = sim.rows_and_fold()
        self.assertGreaterEqual(f_now.lifetime[(owner_a2, task_key)], C9_CAP)
        _, w_c9, _ = step("declare", lambda: sim.declare_yaml("debug", "a2", next_entry("debug", ds="runner")))
        cid_c9 = next(r["claim_id"] for r in w_c9 if r["kind"] == "declared")
        res_c9, _, f_c9 = step("dispatch", lambda: sim.dispatch_by_id("debug", "a2", cid_c9))
        self.assertEqual((res_c9["decision"], res_c9["kind"]), ("deny", "lifetime_cap"))
        # Hand off cid_c9 to main via R3 idle-after-report; main decides re-audit -> dispatches (C9 exempt) -> PASS!
        r_h, _, f_h = step("author_stop", lambda: sim.author_stop("debug", "a2", report="", handback=True))
        self.assertEqual((r_h["decision"], r_h["cause"]), ("handed", "idle-after-report"))
        self.assertEqual(f_h.claims[cid_c9].audit_owner, MAIN)
        step("decision", lambda: sim.main_stop([_record_for(f_h, cid_c9, "re-audit")]))
        res_main_ok, _, _ = step("dispatch", lambda: sim.dispatch_by_id(None, None, cid_c9))
        self.assertEqual(res_main_ok["decision"], "allow")
        step("launch", lambda: sim.launch_reviewer(cid_c9, 1))
        step("verdict", lambda: sim.record_verdict(cid_c9, MAIN, 1, 1, "s0", "CONFIRM"))
        step("verdict", lambda: sim.record_verdict(cid_c9, MAIN, 1, 1, "s1", "CONFIRM"))

    def _resolve_all(self, sim, step_fn):
        """Best-effort bounded resolver: drive all open claims to a closed/settled state and verify step gates allow."""
        for _ in range(90):
            _, f = sim.rows_and_fold()
            open_cs = [c for c in f.claims.values() if c.state not in F.CLOSED]
            if not open_cs:
                break
            progressed = False
            # 1. End any live author hold cleanly or via C8/R3.
            for aid, atype in (("a1", "plan"), ("a2", "debug")):
                own = f"{sim.session}:{aid}"
                if f.owner_hold_live(own):
                    mine = [c for c in open_cs if c.owner == own]
                    if any(c.state == "PENDING" for c in mine):
                        for c in mine:
                            if c.state == "PENDING":
                                rnd = c.round
                                if c.charge_due and f.at_cap(c):
                                    sim.now += T2 + 5
                                    step_fn("time_skip", lambda: sim.main_stop())
                                else:
                                    if not c.votes.get(rnd):
                                        step_fn("launch", lambda c=c, rnd=rnd: sim.launch_reviewer(c.claim_id, rnd))
                                    _, f_p = sim.rows_and_fold()
                                    if f_p.claims[c.claim_id].state == "PENDING" and f_p.claims[c.claim_id].votes.get(rnd):
                                        step_fn("verdict", lambda c=c, rnd=rnd: sim.record_verdict(c.claim_id, own, rnd, c.revision, "s0", "CONFIRM"))
                                        step_fn("verdict", lambda c=c, rnd=rnd: sim.record_verdict(c.claim_id, own, rnd, c.revision, "s1", "CONFIRM"))
                                        if sim.rows_and_fold()[1].claims[c.claim_id].state == "PENDING":
                                            sim.now += T2 + 5
                                            step_fn("time_skip", lambda: sim.main_stop())
                                    else:
                                        sim.now += T2 + 5
                                        step_fn("time_skip", lambda: sim.main_stop())
                                progressed = True
                                break
                    elif any(c.state == "REGISTERED" for c in mine):
                        step_fn("author_stop", lambda aid=aid, atype=atype: sim.author_stop(atype, aid, report="", handback=True))
                        progressed = True
                    else:
                        if all(c.state in ("AWAITING_MAIN", "ORPHANED") for c in mine):
                            rep = _fenced_return({
                                "claims": [c.claim_id for c in mine], "claim-dispositions": [],
                                "status": {"state": "done", "artifact": "out.md"},
                            })
                            step_fn("author_stop", lambda aid=aid, atype=atype, rep=rep: sim.author_stop(atype, aid, report=rep))
                        if sim.rows_and_fold()[1].owner_hold_live(own):
                            step_fn("author_stop", lambda aid=aid, atype=atype: sim.author_stop(atype, aid, report="", handback=True))
                        if sim.rows_and_fold()[1].owner_hold_live(own):
                            for _ in range(C8_CAP + 1):
                                r, _, _ = step_fn("author_stop", lambda aid=aid, atype=atype: sim.author_stop(atype, aid, report=""))
                                if r.get("decision") in ("handed", "allow"):
                                    break
                        progressed = True
                    if progressed:
                        break
            if progressed:
                continue

            # 2. Finish PENDING or REGISTERED claims (withdraw never-judged non-plan if possible, else launch & confirm).
            for c in open_cs:
                if c.state == "PENDING":
                    rnd = c.round
                    if c.charge_due and f.at_cap(c):
                        sim.now += T2 + 5
                        step_fn("time_skip", lambda: sim.main_stop())
                    else:
                        if not c.votes.get(rnd):
                            step_fn("launch", lambda c=c, rnd=rnd: sim.launch_reviewer(c.claim_id, rnd))
                        _, f_p = sim.rows_and_fold()
                        if f_p.claims[c.claim_id].state == "PENDING" and f_p.claims[c.claim_id].votes.get(rnd):
                            step_fn("verdict", lambda c=c, rnd=rnd: sim.record_verdict(c.claim_id, c.owner, rnd, c.revision, "s0", "CONFIRM"))
                            step_fn("verdict", lambda c=c, rnd=rnd: sim.record_verdict(c.claim_id, c.owner, rnd, c.revision, "s1", "CONFIRM"))
                            if sim.rows_and_fold()[1].claims[c.claim_id].state == "PENDING":
                                sim.now += T2 + 5
                                step_fn("time_skip", lambda: sim.main_stop())
                        else:
                            sim.now += T2 + 5
                            step_fn("time_skip", lambda: sim.main_stop())
                    progressed = True
                    break
                if c.state == "REGISTERED":
                    if f.at_cap(c) and f.never_judged(c) and not any(v > 0 for v in c.carried.values()) and not c.owner.endswith(":a1"):
                        atype = "debug" if c.owner.endswith(":a2") else None
                        aid = None if atype is None else c.owner.rsplit(":", 1)[-1]
                        step_fn("withdraw", lambda c=c, atype=atype, aid=aid: sim.amend_or_withdraw_yaml(
                            atype, aid, {"claim_id": c.claim_id, "withdraw": {"reason": "resolved by withdraw"}}))
                    else:
                        step_fn("launch", lambda c=c: sim.launch_reviewer(c.claim_id, 1))
                        _, f_l = sim.rows_and_fold()
                        if f_l.claims[c.claim_id].state == "PENDING":
                            step_fn("verdict", lambda c=c: sim.record_verdict(c.claim_id, c.owner, 1, c.revision, "s0", "CONFIRM"))
                            step_fn("verdict", lambda c=c: sim.record_verdict(c.claim_id, c.owner, 1, c.revision, "s1", "CONFIRM"))
                        else:
                            # At C4 cap for a plan/carried claim: close another decidable claim or advance T1.
                            dec_other = next((o for o in open_cs if o.claim_id != c.claim_id and o.state in LD.DECIDABLE and not o.decided), None)
                            if dec_other is not None:
                                if f_l.blocks_target(dec_other):
                                    sim.now += T3 + 5
                                    step_fn("time_skip", lambda: sim.main_stop())
                                    _, f_l = sim.rows_and_fold()
                                opts_o = f_l.decision_options(dec_other)
                                pick_o = next((o for o in ("refute", "defer", "contain") if o in opts_o), opts_o[0])
                                step_fn("decision", lambda dec_other=dec_other, pick_o=pick_o: sim.main_stop([_record_for(f_l, dec_other.claim_id, pick_o)]))
                                progressed = True
                                break
                            continue
                    progressed = True
                    break
            if progressed:
                continue

            # 3. Decide FAIL / UNRESOLVED / AWAITING_MAIN / ORPHANED claims.
            for c in open_cs:
                if c.state in ("FAIL", "UNRESOLVED") and not f.owner_hold_live(c.owner):
                    step_fn("main_stop", lambda: sim.main_stop())
                    progressed = True
                    break
                if c.state in LD.DECIDABLE and not c.decided:
                    if f.blocks_target(c):
                        sim.now += T3 + 5
                        step_fn("time_skip", lambda: sim.main_stop())
                        _, f = sim.rows_and_fold()
                    opts = f.decision_options(c)
                    if c.succeeds is not None:
                        pick = next((o for o in ("fix-full", "re-audit", "refute", "defer") if o in opts), opts[0])
                    else:
                        pick = next((o for o in ("refute", "defer", "contain", "re-audit", "fix-full") if o in opts), opts[0])
                    step_fn("decision", lambda c=c, pick=pick: sim.main_stop([_record_for(f, c.claim_id, pick)]))
                    progressed = True
                    break
                if c.state == "AWAITING_MAIN" and c.decided in ("fix-full", "fix-staged", "hold-step"):
                    fix_entry = {
                        "label": f"fix-{c.claim_id}",
                        "claim": _distinct_text(900 + int(c.claim_id[1:])),
                        "claim_kind": "other",
                        "criticality": "critical" if c.critical else "routine",
                        "irreversible_downstream": bool(c.irrev),
                        "downstream_agent": c.downstream or "none",
                        "evidence": list(c.evidence) if c.evidence else ["src/a.py"],
                    }
                    _, w, _ = step_fn("declare", lambda: sim.declare_yaml(None, None, fix_entry))
                    sid = next((r["claim_id"] for r in w if r["kind"] == "declared"), None)
                    if sid:
                        step_fn("launch", lambda sid=sid: sim.launch_reviewer(sid, 1))
                        _, f_s = sim.rows_and_fold()
                        if f_s.claims[sid].state == "PENDING":
                            step_fn("verdict", lambda sid=sid: sim.record_verdict(sid, MAIN, 1, 1, "s0", "CONFIRM"))
                            step_fn("verdict", lambda sid=sid: sim.record_verdict(sid, MAIN, 1, 1, "s1", "CONFIRM"))
                        else:
                            sim.now += T1 + 5
                            step_fn("time_skip", lambda: sim.main_stop())
                        _, f2 = sim.rows_and_fold()
                        if f2.claims[c.claim_id].state not in F.CLOSED and f2.hold_fix_open(f2.claims[c.claim_id], "fix-full", sid):
                            step_fn("decision", lambda c=c, sid=sid: sim.main_stop([_record_for(f2, c.claim_id, "fix-full", successor=sid)]))
                    progressed = True
                    break
            if not progressed:
                sim.now += T1 + 5
                step_fn("time_skip", lambda: sim.main_stop())

        # Ensure a standing PASS claim exists in claims/plan-anchor.yaml for implement and a PASS for kernel-implement.
        _, f = sim.rows_and_fold()
        for ds, slug, atype, aid in (
            ("implement", "anchor", "plan", "a1"),
            ("kernel-implement", "main-kernel", None, None),
        ):
            have_pass = any(c.state == "PASS" and c.pass_superseded_by is None and c.downstream == ds for c in f.claims.values())
            if ds == "implement":
                pass_imp = next((c for c in f.claims.values() if c.state == "PASS" and c.pass_superseded_by is None and c.downstream == "implement"), None)
                if pass_imp is not None:
                    _write_yaml_batch(sim.root, f".laiath/tasks/{sim.task}/claims/plan-anchor.yaml", [{
                        "claim": pass_imp.text, "label": "anchor-imp", "claim_kind": "other",
                        "criticality": "routine", "irreversible_downstream": False,
                        "downstream_agent": "implement", "evidence": list(pass_imp.evidence) or ["src/a.py"],
                    }])
                    continue
            if not have_pass:
                e = {
                    "label": f"anchor-{ds}",
                    "claim": _distinct_text(1400 + (1 if ds == "implement" else 2)),
                    "claim_kind": "other", "criticality": "routine",
                    "irreversible_downstream": False, "downstream_agent": ds,
                    "evidence": ["src/c.py"],
                }
                _, w, _ = step_fn("declare", lambda e=e, atype=atype, aid=aid, slug=slug: sim.declare_yaml(atype, aid, e, slug=slug))
                cid = next(r["claim_id"] for r in w if r["kind"] == "declared")
                step_fn("launch", lambda cid=cid: sim.launch_reviewer(cid, 1))
                owner_c = f"{sim.session}:{aid}" if aid else MAIN
                step_fn("verdict", lambda cid=cid, owner_c=owner_c: sim.record_verdict(cid, owner_c, 1, 1, "s0", "CONFIRM"))
                step_fn("verdict", lambda cid=cid, owner_c=owner_c: sim.record_verdict(cid, owner_c, 1, 1, "s1", "CONFIRM"))
                if aid is not None:
                    step_fn("author_stop", lambda atype=atype, aid=aid, cid=cid: sim.author_stop(
                        atype, aid, report=_fenced_return({
                            "claims": [cid], "claim-dispositions": [],
                            "status": {"state": "done", "artifact": "out.md"},
                        }),
                    ))
                _, f = sim.rows_and_fold()

        _, f_end = sim.rows_and_fold()
        imp_pass = next(c.claim_id for c in f_end.claims.values() if c.state == "PASS" and c.pass_superseded_by is None and c.downstream == "implement")
        kern_pass = next(c.claim_id for c in f_end.claims.values() if c.state == "PASS" and c.pass_superseded_by is None and c.downstream == "kernel-implement")
        r_imp, _ = sim.step_check("implement", prompt=f"claim_ids: {imp_pass}\nTask: .laiath/tasks/{sim.task}/")
        r_kern, _ = sim.step_check("kernel-implement", prompt=f"claim_ids: {kern_pass}\nTask: .laiath/tasks/{sim.task}/")
        r_run, _ = sim.step_check("runner", prompt=f"Task: .laiath/tasks/{sim.task}/")
        self.assertEqual(r_imp["decision"], "allow", r_imp)
        self.assertEqual(r_kern["decision"], "allow", r_kern)
        self.assertEqual(r_run["decision"], "allow", r_run)

    def test_g8_gate_liveness(self):
        """Property test: 8 fixed seeds of real gate/step/stop/author events on a temp ledger satisfy I1-I7,
        D-07 items 2-3, no unrecoverable refusal, and bounded resolution to step-gate allow."""
        for seed in range(8):
            rng = random.Random(8000 + seed)
            with tempfile.TemporaryDirectory() as td:
                key_file = _setup_workspace(td)
                with mock.patch.dict(os.environ, {"HOME": td, "CLAIM_AUDIT_SEAL_KEY_FILE": key_file}):
                    sim = _EnvSim(td)
                    seq_txt = 1

                    def step(kind, fn):
                        _, prev_f = sim.rows_and_fold()
                        res, written = fn()
                        _, curr_f = sim.rows_and_fold()
                        self._assert_all_invariants(prev_f, curr_f, kind, res, written, sim)
                        return res, written, curr_f

                    if seed == 0:
                        self._run_c9_and_i7_and_d07_phase(sim)

                    owners = ((None, None), ("plan", "a1"), ("debug", "a2"))
                    downstreams = ("implement", "kernel-implement", "runner")
                    evs = (("src/a.py",), ("src/b.py",), ("src/a.py", "src/b.py"))
                    claim_yaml = {}

                    for _step_i in range(28):
                        _, f = sim.rows_and_fold()
                        open_cs = [c for c in f.claims.values() if c.state not in F.CLOSED]
                        reg_cs = [c for c in open_cs if c.state == "REGISTERED"]
                        pend_cs = [c for c in open_cs if c.state == "PENDING"]
                        dec_cs = [c for c in open_cs if c.state in LD.DECIDABLE and not c.decided and not f.owner_hold_live(c.owner)]
                        amend_cs = [c for c in open_cs if c.state in ("FAIL", "UNRESOLVED", "AWAITING_MAIN")
                                    and not (c.state == "AWAITING_MAIN" and c.decided and c.decided not in F.FIX_DECISIONS)
                                    and c.amends < C7_CAP]
                        wd_cs = [c for c in open_cs if c.state in ("REGISTERED", "PENDING") and f.never_judged(c)
                                 and not any(v > 0 for v in c.carried.values()) and not c.owner.endswith(":a1")]

                        choices = ["declare", "step", "main_stop", "author_stop", "time_skip"]
                        if reg_cs:
                            choices += ["dispatch", "launch"]
                        if pend_cs:
                            choices += ["launch", "verdict", "verdict"]
                        if dec_cs:
                            choices += ["decision", "decision"]
                        if amend_cs:
                            choices.append("amend")
                        if wd_cs:
                            choices.append("withdraw")

                        act = rng.choice(choices)
                        if act == "declare":
                            atype, aid = rng.choice(owners)
                            seq_txt += 1
                            ds = rng.choice(downstreams)
                            irrev = rng.choice([False, True])
                            crit = "critical" if (irrev or rng.random() < 0.4) else "routine"
                            entry = {
                                "label": f"lbl-{seed}-{seq_txt}",
                                "claim": _distinct_text(seq_txt),
                                "claim_kind": "other",
                                "criticality": crit,
                                "irreversible_downstream": irrev,
                                "downstream_agent": ds,
                                "evidence": list(rng.choice(evs)),
                            }
                            _, w_decl, _ = step("declare", lambda atype=atype, aid=aid, entry=entry: sim.declare_yaml(atype, aid, entry))
                            for r in w_decl:
                                if r.get("kind") == "declared" and r.get("claim_id"):
                                    claim_yaml[r["claim_id"]] = sim._last_yaml_rel
                        elif act == "dispatch":
                            c = rng.choice(reg_cs)
                            atype = "plan" if c.owner.endswith(":a1") else ("debug" if c.owner.endswith(":a2") else None)
                            aid = None if atype is None else c.owner.rsplit(":", 1)[-1]
                            step("dispatch", lambda atype=atype, aid=aid, c=c: sim.dispatch_by_id(atype, aid, c.claim_id))
                        elif act == "launch":
                            pool = [c for c in open_cs if c.state == "REGISTERED" or (c.state == "PENDING" and not c.votes.get(c.round))]
                            if pool:
                                c = rng.choice(pool)
                                rnd = 1 if c.state == "REGISTERED" else c.round
                                step("launch", lambda c=c, rnd=rnd: sim.launch_reviewer(c.claim_id, rnd))
                        elif act == "verdict":
                            c = rng.choice(pend_cs)
                            rnd = c.round
                            if not c.votes.get(rnd) and not (c.charge_due and f.at_cap(c)):
                                step("launch", lambda c=c, rnd=rnd: sim.launch_reviewer(c.claim_id, rnd))
                            _, f = sim.rows_and_fold()
                            c = f.claims[c.claim_id]
                            if c.state == "PENDING" and c.votes.get(c.round):
                                seat = f"s{len(f._round_seats(c))}"
                                v = rng.choice(["CONFIRM", "REFUTE", "INSUFFICIENT"])
                                step("verdict", lambda c=c, seat=seat, v=v: sim.record_verdict(
                                    c.claim_id, c.owner, c.round, c.revision, seat, v, sev=rng.choice([1, 2, 3])))
                        elif act == "amend":
                            c = rng.choice(amend_cs)
                            atype = "plan" if c.owner.endswith(":a1") else ("debug" if c.owner.endswith(":a2") else None)
                            aid = None if atype is None else c.owner.rsplit(":", 1)[-1]
                            seq_txt += 1
                            entry = {
                                "claim_id": c.claim_id,
                                "label": c.label or f"lbl-{c.claim_id}",
                                "claim": _distinct_text(seq_txt),
                                "claim_kind": c.decl["claim_kind"],
                                "criticality": "critical" if c.declared_crit else "routine",
                                "irreversible_downstream": bool(c.decl["irrev"]),
                                "downstream_agent": c.decl["downstream"] or "none",
                                "evidence": list(c.evidence),
                                "amendment": {"reason": f"refined rev {c.revision + 1}"},
                            }
                            step("amend", lambda atype=atype, aid=aid, entry=entry, rel=claim_yaml.get(c.claim_id):
                                 sim.amend_or_withdraw_yaml(atype, aid, entry, rel=rel))
                        elif act == "withdraw":
                            c = rng.choice(wd_cs)
                            atype = "debug" if c.owner.endswith(":a2") else None
                            aid = None if atype is None else c.owner.rsplit(":", 1)[-1]
                            step("withdraw", lambda atype=atype, aid=aid, c=c: sim.amend_or_withdraw_yaml(
                                atype, aid, {"claim_id": c.claim_id, "withdraw": {"reason": "withdrawn in fuzz"}}))
                        elif act == "decision":
                            c = rng.choice(dec_cs)
                            opts = f.decision_options(c)
                            if c.succeeds is not None:
                                opts = [o for o in opts if o in ("fix-full", "fix-staged", "re-audit")] or opts
                            if opts:
                                pick = rng.choice(opts)
                                step("decision", lambda c=c, pick=pick: sim.main_stop([_record_for(f, c.claim_id, pick)]))
                        elif act == "author_stop":
                            atype, aid = rng.choice((("plan", "a1"), ("debug", "a2")))
                            own = f"{SESSION}:{aid}"
                            mine = [c for c in open_cs if c.owner == own]
                            rep = ""
                            if mine and rng.random() < 0.5:
                                fail_disp = []
                                for c in mine:
                                    if c.state == "FAIL" and not f.blocking(c) and c.sev in (1, 2):
                                        act_d = "acknowledged" if c.sev == 1 else rng.choice(["corrected", "refuted"])
                                        ref_d = "src/a.py" if act_d == "corrected" else ""
                                        for fid in f.finding_ids(c.claim_id)[1]:
                                            fail_disp.append({"claim_id": c.claim_id, "finding_id": fid, "action": act_d, "ref": ref_d})
                                rep = _fenced_return({
                                    "claims": [c.claim_id for c in mine],
                                    "claim-dispositions": fail_disp,
                                    "status": {"state": "done", "artifact": "out.md"},
                                })
                            step("author_stop", lambda atype=atype, aid=aid, rep=rep: sim.author_stop(
                                atype, aid, report=rep, waited=True, handback=rng.random() < 0.3))
                        elif act == "main_stop":
                            step("main_stop", lambda: sim.main_stop())
                        elif act == "step":
                            ds = rng.choice(downstreams)
                            pass_c = next((c.claim_id for c in f.claims.values() if c.state == "PASS" and c.downstream == ds), None)
                            prompt = (f"claim_ids: {pass_c}\nTask: .laiath/tasks/{sim.task}/" if pass_c
                                      else f"Task: .laiath/tasks/{sim.task}/")
                            step("step", lambda ds=ds, prompt=prompt: sim.step_check(ds, prompt=prompt))
                        elif act == "time_skip":
                            sim.now += rng.choice([10, T2 + 5, T3 + 5, T1 + 5])
                            step("time_skip", lambda: sim.main_stop())

                    self._resolve_all(sim, step)


class G8RegressionsAndRoutes(unittest.TestCase):
    """ table suites: D1-D4 regressions, handoff routes and I6 options at C4."""

    def test_d1_d4_regressions(self):
        cases = ("D1", "D2", "D3", "D4")
        for case in cases:
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as td:
                    key_file = _setup_workspace(td)
                    with mock.patch.dict(os.environ, {"HOME": td, "CLAIM_AUDIT_SEAL_KEY_FILE": key_file}):
                        sim = _EnvSim(td)
                        if case == "D1":
                            # D1: main 4 split claims x 2 rounds (8 = C4), 5th refused round_cap, then fix-full + successor (9th round) dispatches.
                            for i in range(1, 5):
                                e = {
                                    "label": f"d1-{i}", "claim": _distinct_text(i), "claim_kind": "other",
                                    "criticality": "routine", "irreversible_downstream": False,
                                    "downstream_agent": "implement", "evidence": ["src/a.py"],
                                }
                                _, w = sim.declare_yaml(None, None, e)
                                cid = next(r["claim_id"] for r in w if r["kind"] == "declared")
                                sim.launch_reviewer(cid, 1)
                                sim.record_verdict(cid, MAIN, 1, 1, "s0", "CONFIRM")
                                sim.record_verdict(cid, MAIN, 1, 1, "s1", "REFUTE", sev=2)
                                sim.record_verdict(cid, MAIN, 1, 1, "s2", "INSUFFICIENT", sev=2)
                                sim.launch_reviewer(cid, 2)
                                sim.record_verdict(cid, MAIN, 2, 1, "s0", "CONFIRM")
                                sim.record_verdict(cid, MAIN, 2, 1, "s1", "REFUTE", sev=2)
                                sim.record_verdict(cid, MAIN, 2, 1, "s2", "INSUFFICIENT", sev=2)
                                sim.now += T2 + 5
                                sim.main_stop()
                            _, f_cap = sim.rows_and_fold()
                            task_key = f".laiath/tasks/{sim.task}"
                            self.assertEqual(f_cap.debt.get((MAIN, task_key)), CAP)
                            # 5th claim with disjoint evidence stays REGISTERED and is refused round_cap.
                            e5 = {
                                "label": "d1-5", "claim": _distinct_text(50), "claim_kind": "other",
                                "criticality": "routine", "irreversible_downstream": False,
                                "downstream_agent": "implement", "evidence": ["src/b.py"],
                            }
                            _, w5 = sim.declare_yaml(None, None, e5)
                            cid5 = next(r["claim_id"] for r in w5 if r["kind"] == "declared")
                            r_cap, _ = sim.dispatch_by_id(None, None, cid5)
                            self.assertEqual((r_cap["decision"], r_cap["kind"]), ("deny", "round_cap"))

                            # Main decides fix-full on c1 and registers replacement c6 (auto-links succeeds=c1).
                            sim.main_stop([_record_for(f_cap, "c1", "fix-full")])
                            e6 = {
                                "label": "d1-fix", "claim": _distinct_text(60), "claim_kind": "other",
                                "criticality": "routine", "irreversible_downstream": False,
                                "downstream_agent": "implement", "evidence": ["src/a.py"],
                            }
                            _, w6 = sim.declare_yaml(None, None, e6)
                            cid6 = next(r["claim_id"] for r in w6 if r["kind"] == "declared")
                            _, f_link = sim.rows_and_fold()
                            self.assertEqual((f_link.claims["c1"].state, f_link.claims[cid6].carried.get((MAIN, task_key))), ("CORRECTED", 2))
                            r_ok, w_ok = sim.dispatch_by_id(None, None, cid6)
                            self.assertEqual(r_ok["decision"], "allow")
                            self.assertTrue(any(r["kind"] == "dispatched" and r["claim_id"] == cid6 for r in w_ok))
                            _, f_after = sim.rows_and_fold()
                            self.assertEqual(f_after.debt.get((MAIN, task_key)), CAP - 1)

                        elif case == "D2":
                            # D2: irreversible blocker fails -> STEP-DROPPED -> amended & re-audited PASS -> step gate allows.
                            e = {
                                "label": "d2-irrev", "claim": _distinct_text(10), "claim_kind": "other",
                                "criticality": "critical", "irreversible_downstream": True,
                                "downstream_agent": "implement", "evidence": ["src/a.py"],
                            }
                            _, w = sim.declare_yaml("plan", "a1", e, slug="d2")
                            cid = next(r["claim_id"] for r in w if r["kind"] == "declared")
                            sim.launch_reviewer(cid, 1)
                            sim.record_verdict(cid, f"{SESSION}:a1", 1, 1, "s0", "REFUTE", sev=3)
                            sim.record_verdict(cid, f"{SESSION}:a1", 1, 1, "s1", "REFUTE", sev=3)
                            r_hold, _ = sim.step_check("implement", prompt=f"Task: .laiath/tasks/{sim.task}/")
                            self.assertEqual((r_hold["decision"], r_hold["kind"]), ("deny", "step_hold"))
                            for _ in range(C3_CAP + 1):
                                sim.main_stop()
                            r_drop, _ = sim.step_check("implement", prompt=f"Task: .laiath/tasks/{sim.task}/")
                            self.assertEqual((r_drop["decision"], r_drop["kind"]), ("deny", "step_dropped"))

                            # Amend & re-audit PASS.
                            sim.amend_or_withdraw_yaml("plan", "a1", {
                                "claim_id": cid, "label": "d2-irrev", "claim": _distinct_text(11),
                                "claim_kind": "other", "criticality": "critical",
                                "irreversible_downstream": True, "downstream_agent": "implement",
                                "evidence": ["src/a.py"], "amendment": {"reason": "fixed irreversible risk"},
                            }, rel=".laiath/tasks/t1/claims/plan-d2.yaml")
                            sim.launch_reviewer(cid, 1)
                            sim.record_verdict(cid, f"{SESSION}:a1", 1, 2, "s0", "CONFIRM")
                            sim.record_verdict(cid, f"{SESSION}:a1", 1, 2, "s1", "CONFIRM")
                            _, f_pass = sim.rows_and_fold()
                            self.assertEqual(f_pass.claims[cid].state, "PASS")
                            self.assertEqual(F.Fold.step_effective(f_pass.claims[cid], "implement"), "released")
                            r_allow, _ = sim.step_check("implement", prompt=f"claim_ids: {cid}\nTask: .laiath/tasks/{sim.task}/")
                            self.assertEqual(r_allow["decision"], "allow")

                        elif case == "D3":
                            # D3: DEFERRED text in claims/plan-*.yaml satisfies null check alongside a PASS ticket.
                            e1 = {
                                "label": "d3-def", "claim": _distinct_text(20), "claim_kind": "other",
                                "criticality": "routine", "irreversible_downstream": False,
                                "downstream_agent": "none", "evidence": ["src/a.py"],
                            }
                            e2 = {
                                "label": "d3-pass", "claim": _distinct_text(21), "claim_kind": "other",
                                "criticality": "routine", "irreversible_downstream": False,
                                "downstream_agent": "implement", "evidence": ["src/b.py"],
                            }
                            _write_yaml_batch(td, ".laiath/tasks/t1/claims/plan-d3.yaml", [e1, e2])
                            _, w1 = sim.declare_yaml(None, None, e1, slug="main-d3a")
                            cid1 = next(r["claim_id"] for r in w1 if r["kind"] == "declared")
                            sim.launch_reviewer(cid1, 1)
                            sim.record_verdict(cid1, MAIN, 1, 1, "s0", "REFUTE", sev=2)
                            sim.record_verdict(cid1, MAIN, 1, 1, "s1", "REFUTE", sev=2)
                            _, f_d = sim.rows_and_fold()
                            sim.main_stop([_record_for(f_d, cid1, "defer")])

                            _, w2 = sim.declare_yaml(None, None, e2, slug="main-d3b")
                            cid2 = next(r["claim_id"] for r in w2 if r["kind"] == "declared")
                            sim.launch_reviewer(cid2, 1)
                            sim.record_verdict(cid2, MAIN, 1, 1, "s0", "CONFIRM")
                            sim.record_verdict(cid2, MAIN, 1, 1, "s1", "CONFIRM")

                            _, f_ok = sim.rows_and_fold()
                            self.assertEqual(f_ok.claims[cid1].state, "DEFERRED")
                            self.assertEqual(STEP._yaml_claim_gaps(f_ok, [e1["claim"], e2["claim"]], td), ([], [], []))
                            r_ok, _ = sim.step_check("implement", prompt=f"claim_ids: {cid2}\nTask: .laiath/tasks/{sim.task}/")
                            self.assertEqual(r_ok["decision"], "allow")

                        elif case == "D4":
                            # D4: new session citing old session PASS id is denied and names re-registration.
                            cur_task = os.path.join(td, ".laiath", ".current-task")
                            if os.path.exists(cur_task):
                                os.remove(cur_task)
                            sim2 = _EnvSim(td, session="s2")
                            r_step, _ = sim2.step_check("implement", prompt="claim_ids: c1\nwork")
                            self.assertEqual((r_step["decision"], r_step["kind"]), ("deny", "step_null_claims"))
                            self.assertIn("unknown to this session", r_step["text"])
                            self.assertIn("register", r_step["text"])

                            r_pg, _ = sim2.step_check_pass_gate("kernel-implement", prompt="claim_ids: c1\nTask: .laiath/tasks/t1/")
                            self.assertEqual((r_pg["decision"], r_pg["kind"]), ("deny", "pass_denied"))
                            self.assertIn("unknown to this session", r_pg["text"])
                            self.assertIn("register", r_pg["text"])

    def test_handoff_routes(self):
        """Table over R1-R8: verifies resulting state, cause, audit_owner, debt load, and author/main texts."""
        for route in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"):
            with self.subTest(route=route):
                with tempfile.TemporaryDirectory() as td:
                    key_file = _setup_workspace(td)
                    with mock.patch.dict(os.environ, {"HOME": td, "CLAIM_AUDIT_SEAL_KEY_FILE": key_file}):
                        sim = _EnvSim(td)
                        base_entry = {
                            "label": f"route-{route}", "claim": _distinct_text(300 + int(route[1:])),
                            "claim_kind": "other", "criticality": "routine",
                            "irreversible_downstream": False, "downstream_agent": "implement",
                            "evidence": ["src/a.py"],
                        }

                        task_key = f".laiath/tasks/{sim.task}"
                        if route == "R1":
                            _, w = sim.declare_yaml("debug", "a1", base_entry)
                            cid = next(r["claim_id"] for r in w if r["kind"] == "declared")
                            sim.launch_reviewer(cid, 1)
                            sim.record_verdict(cid, AUTHOR, 1, 1, "s0", "REFUTE", sev=2)
                            sim.record_verdict(cid, AUTHOR, 1, 1, "s1", "REFUTE", sev=2)
                            last_block_reason = ""
                            for _ in range(C8_CAP):
                                r_b, _ = sim.author_stop("debug", "a1", report="")
                                self.assertEqual(r_b["decision"], "block")
                                last_block_reason = r_b["reason"]
                            self.assertIn("R1", last_block_reason)
                            self.assertIn("re-audit owner: main", last_block_reason)
                            r_rel, _ = sim.author_stop("debug", "a1", report="")
                            self.assertEqual((r_rel["decision"], r_rel["cause"]), ("handed", "ceiling"))
                            _, f = sim.rows_and_fold()
                            self.assertEqual((f.claims[cid].state, f.claims[cid].cause, f.claims[cid].audit_owner),
                                             ("AWAITING_MAIN", "handed", MAIN))
                            self.assertEqual((f.debt.get((MAIN, task_key), 0), f.debt.get((AUTHOR, task_key), 0)), (1, 0))
                            r_m, _ = sim.main_stop()
                            self.assertIn("route R1", r_m["reason"])
                            self.assertIn("re-audit owner: main", r_m["reason"])

                        elif route == "R2":
                            consts = S.schema()["constants"]
                            old_t4 = consts["T4_author_wait_s"]
                            consts["T4_author_wait_s"] = 250
                            try:
                                _, w = sim.declare_yaml("debug", "a1", base_entry)
                                cid = next(r["claim_id"] for r in w if r["kind"] == "declared")
                                sim.launch_reviewer(cid, 1)
                                sim.now += 200
                                r_open, _ = sim.author_stop("debug", "a1", report="", waited=True)
                                self.assertEqual((r_open["decision"], r_open["kind"]), ("block", "author-round-open"))
                                # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: the author round-open block no longer names route R2 or the hand-off owner (internal names the author cannot act on); the hand-off notice to main still asserts both.
                                self.assertIn(" left before timeout", r_open["reason"])
                                sim.now += 60
                                r_t4, _ = sim.author_stop("debug", "a1", report="")
                                self.assertEqual((r_t4["decision"], r_t4["cause"]), ("handed", "t4"))
                                _, f = sim.rows_and_fold()
                                # PENDING with a live vote seat stays PENDING on t4 so the running reviewer can finish,
                                # while audit_owner and debt move to MAIN.
                                self.assertEqual((f.claims[cid].state, f.claims[cid].cause, f.claims[cid].audit_owner),
                                                 ("PENDING", "", MAIN))
                                self.assertEqual((f.debt.get((MAIN, task_key), 0), f.debt.get((AUTHOR, task_key), 0)), (1, 0))
                                r_m0, _ = sim.main_stop()
                                self.assertEqual(r_m0["decision"], "allow")
                                sim.now += 2 * T2 + 5
                                r_m, _ = sim.main_stop()
                                self.assertEqual(r_m["decision"], "block")
                                self.assertIn("re-audit owner: main", r_m["reason"])
                            finally:
                                consts["T4_author_wait_s"] = old_t4

                        elif route == "R3":
                            blk_entry = {**base_entry, "criticality": "critical"}
                            _, w = sim.declare_yaml("debug", "a1", blk_entry)
                            cid = next(r["claim_id"] for r in w if r["kind"] == "declared")
                            e_pend = {**base_entry, "label": "r3-pend", "claim": _distinct_text(333), "evidence": ["src/b.py"]}
                            _, w2 = sim.declare_yaml("debug", "a1", e_pend, slug="r3-pend")
                            cid2 = next(r["claim_id"] for r in w2 if r["kind"] == "declared")
                            sim.launch_reviewer(cid2, 1)
                            r_r3, _ = sim.author_stop("debug", "a1", report="", waited=True, handback=True)
                            self.assertEqual((r_r3["decision"], r_r3["cause"]), ("handed", "idle-after-report"))
                            self.assertIn("R3", r_r3["notice"])
                            self.assertIn("re-audit owner: main", r_r3["notice"])
                            _, f = sim.rows_and_fold()
                            self.assertEqual((f.claims[cid].state, f.claims[cid].cause, f.claims[cid].audit_owner),
                                             ("ORPHANED", "never-dispatched", MAIN))
                            self.assertEqual((f.claims[cid2].state, f.claims[cid2].audit_owner), ("PENDING", MAIN))
                            self.assertEqual((f.debt.get((MAIN, task_key), 0), f.debt.get((AUTHOR, task_key), 0)), (1, 0))
                            r_m, _ = sim.main_stop()
                            self.assertIn("route R3", r_m["reason"])
                            self.assertIn("re-audit owner: main", r_m["reason"])

                        elif route == "R4":
                            sim._run_tx(lambda _r, _f: (
                                {"decision": "allow"},
                                [("child_launched", None, AUTHOR, {"child_type": "claim-audit-dispatcher", "tool": "Agent"}, sim.now)],
                            ))
                            rep = _fenced_return({"claims": ["unregistered claim alpha"], "claim-dispositions": [],
                                                  "status": {"state": "done", "artifact": "out.md"}})
                            r_r4, _ = sim.author_stop("debug", "a1", report=rep)
                            self.assertEqual((r_r4["decision"], r_r4["cause"]), ("handed", "needs-main"))
                            _, f = sim.rows_and_fold()
                            self.assertEqual(f.claims, {})
                            self.assertEqual(f.needs_main[AUTHOR]["names"], ["unregistered claim alpha"])
                            self.assertEqual(f.debt, {})
                            r_m, _ = sim.main_stop()
                            self.assertEqual((r_m["decision"], r_m["kind"]), ("block", "register"))
                            self.assertIn("unregistered claim alpha", r_m["reason"])

                        elif route == "R5":
                            _, w = sim.declare_yaml("debug", "a1", base_entry)
                            cid = next(r["claim_id"] for r in w if r["kind"] == "declared")
                            for rev in range(1, C7_CAP + 1):
                                sim.launch_reviewer(cid, 1)
                                sim.record_verdict(cid, AUTHOR, 1, rev, "s0", "REFUTE", sev=2)
                                sim.record_verdict(cid, AUTHOR, 1, rev, "s1", "REFUTE", sev=2)
                                sim.amend_or_withdraw_yaml("debug", "a1", {
                                    "claim_id": cid, "label": base_entry["label"],
                                    "claim": _distinct_text(350 + rev),
                                    "claim_kind": "other", "criticality": "routine",
                                    "irreversible_downstream": False, "downstream_agent": "implement",
                                    "evidence": ["src/a.py"], "amendment": {"reason": f"rev {rev + 1}"},
                                })
                            sim.launch_reviewer(cid, 1)
                            sim.record_verdict(cid, AUTHOR, 1, C7_CAP + 1, "s0", "REFUTE", sev=2)
                            sim.record_verdict(cid, AUTHOR, 1, C7_CAP + 1, "s1", "REFUTE", sev=2)
                            r_rev, _ = sim.amend_or_withdraw_yaml("debug", "a1", {
                                "claim_id": cid, "label": base_entry["label"],
                                "claim": _distinct_text(390),
                                "claim_kind": "other", "criticality": "routine",
                                "irreversible_downstream": False, "downstream_agent": "implement",
                                "evidence": ["src/a.py"], "amendment": {"reason": "over cap"},
                            })
                            self.assertEqual((r_rev["decision"], r_rev["kind"]), ("deny", "rev_exhausted"))
                            # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json rev_exhausted names no route (R5), keeps 're-audit owner: main';
                            # failure was "'R5' not found in 'claim-dispatch-gate: denied (rev_exhausted) — the claim has u"; verdict: TEST-WRONG;
                            # evidence: (agent text names no internal route); action: test edited.
                            self.assertNotIn("R5", r_rev["text"])
                            self.assertIn("re-audit owner: main", r_rev["text"])
                            _, f = sim.rows_and_fold()
                            self.assertEqual((f.claims[cid].state, f.claims[cid].cause, f.claims[cid].audit_owner),
                                             ("AWAITING_MAIN", "revision-cap", MAIN))
                            self.assertEqual((f.debt.get((MAIN, task_key), 0), f.debt.get((AUTHOR, task_key), 0)), (C7_CAP + 1, 0))
                            r_a, _ = sim.author_stop("debug", "a1", report=_fenced_return({
                                "claims": [cid], "claim-dispositions": [],
                                "status": {"state": "done", "artifact": "out.md"},
                            }))
                            self.assertIn("R5", r_a["notice"])
                            self.assertIn("re-audit owner: main", r_a["notice"])
                            r_m, _ = sim.main_stop()
                            self.assertIn("route R5", r_m["reason"])
                            self.assertIn("re-audit owner: main", r_m["reason"])

                        elif route == "R6":
                            _, w = sim.declare_yaml(None, None, base_entry)
                            cid = next(r["claim_id"] for r in w if r["kind"] == "declared")
                            sim.launch_reviewer(cid, 1)
                            sim.record_verdict(cid, MAIN, 1, 1, "s0", "REFUTE", sev=2)
                            sim.record_verdict(cid, MAIN, 1, 1, "s1", "REFUTE", sev=2)
                            r_m, _ = sim.main_stop()
                            _, f = sim.rows_and_fold()
                            self.assertEqual((f.claims[cid].state, f.claims[cid].cause, f.claims[cid].audit_owner),
                                             ("AWAITING_MAIN", "handed-main", MAIN))
                            self.assertEqual(f.debt.get((MAIN, task_key), 0), 1)
                            self.assertIn("route R6", r_m["reason"])
                            self.assertIn("re-audit owner: main", r_m["reason"])

                        elif route == "R7":
                            _, w = sim.declare_yaml("debug", "a1", base_entry)
                            cid = next(r["claim_id"] for r in w if r["kind"] == "declared")
                            sim.launch_reviewer(cid, 1)
                            sim.record_verdict(cid, AUTHOR, 1, 1, "s0", "REFUTE", sev=2)
                            sim.record_verdict(cid, AUTHOR, 1, 1, "s1", "REFUTE", sev=2)
                            sim._run_tx(lambda _r, _f: (
                                {"decision": "closed"},
                                [("closed_disposition", None, AUTHOR, {"state": "done", "dispositions": []}, sim.now)],
                            ))
                            sim.now += T1 + 10
                            _, f = sim.rows_and_fold()
                            self.assertEqual((f.claims[cid].state, f.claims[cid].cause, f.claims[cid].audit_owner),
                                             ("AWAITING_MAIN", "handed-timer", MAIN))
                            self.assertEqual((f.debt.get((MAIN, task_key), 0), f.debt.get((AUTHOR, task_key), 0)), (1, 0))
                            # Reopen author hold with a second claim to verify author sees R7 notice, then close hold so main sees R7.
                            e2 = {**base_entry, "label": "r7-c2", "claim": _distinct_text(399), "evidence": ["src/b.py"]}
                            _, w2 = sim.declare_yaml("debug", "a1", e2, slug="r7-c2")
                            cid2 = next(r["claim_id"] for r in w2 if r["kind"] == "declared")
                            sim.launch_reviewer(cid2, 1)
                            sim.record_verdict(cid2, AUTHOR, 1, 1, "s0", "CONFIRM")
                            sim.record_verdict(cid2, AUTHOR, 1, 1, "s1", "CONFIRM")
                            r_a, _ = sim.author_stop("debug", "a1", report=_fenced_return({
                                "claims": [cid, cid2], "claim-dispositions": [],
                                "status": {"state": "done", "artifact": "out.md"},
                            }))
                            self.assertIn("R7", r_a["notice"])
                            self.assertIn("re-audit owner: main", r_a["notice"])
                            r_m, _ = sim.main_stop()
                            self.assertIn("route R7", r_m["reason"])
                            self.assertIn("re-audit owner: main", r_m["reason"])

                        elif route == "R8":
                            _, w = sim.declare_yaml(None, None, {**base_entry, "downstream_agent": "none"})
                            cid = next(r["claim_id"] for r in w if r["kind"] == "declared")
                            sim.launch_reviewer(cid, 1)
                            sim.record_verdict(cid, MAIN, 1, 1, "s0", "REFUTE", sev=1)
                            sim.record_verdict(cid, MAIN, 1, 1, "s1", "REFUTE", sev=1)
                            r_m, written = sim.main_stop()
                            self.assertEqual(r_m["decision"], "allow")
                            self.assertTrue(any(r["kind"] == "closed_hook_rule" and r["claim_id"] == cid for r in written))
                            _, f = sim.rows_and_fold()
                            self.assertEqual((f.claims[cid].state, f.claims[cid].cause), ("DEFERRED", "hook-rule"))
                            self.assertEqual(f.debt.get((MAIN, task_key), 0), 0)

    def test_i6_option_at_cap(self):
        """Table: at C4 debt cap, each option kind (refute, contain, defer, fix-full, fix-staged, withdraw) lowers or transfers debt."""
        for opt_kind in ("refute", "contain", "defer", "fix-full", "fix-staged", "withdraw"):
            with self.subTest(option=opt_kind):
                with tempfile.TemporaryDirectory() as td:
                    key_file = _setup_workspace(td)
                    with mock.patch.dict(os.environ, {"HOME": td, "CLAIM_AUDIT_SEAL_KEY_FILE": key_file}):
                        sim = _EnvSim(td)
                        task_key = f".laiath/tasks/{sim.task}"
                        cids = []
                        for i in range(1, CAP + 1):
                            e = {
                                "label": f"i6-{i}", "claim": _distinct_text(400 + i),
                                "claim_kind": "other",
                                "criticality": "critical" if (i == 1 and opt_kind == "defer") else "routine",
                                "irreversible_downstream": False,
                                "downstream_agent": "implement",
                                "evidence": ["src/a.py" if i == 1 else f"src/b.py"],
                            }
                            _, w = sim.declare_yaml(None, None, e)
                            cid = next(r["claim_id"] for r in w if r["kind"] == "declared")
                            cids.append(cid)
                            sim.launch_reviewer(cid, 1)
                            if not (i == 1 and opt_kind == "withdraw"):
                                sim.record_verdict(cid, MAIN, 1, 1, "s0", "REFUTE", sev=2)
                                sim.record_verdict(cid, MAIN, 1, 1, "s1", "REFUTE", sev=2)
                        if opt_kind == "defer":
                            # Blocking claim c1 opens step hold, then C3 releases it so `defer` opens under I6.
                            sim.step_check("implement", prompt=f"Task: .laiath/tasks/{sim.task}/")
                            for _ in range(C3_CAP + 1):
                                sim.main_stop()

                        _, f_cap = sim.rows_and_fold()
                        self.assertEqual(f_cap.debt.get((MAIN, task_key)), CAP)
                        c1 = f_cap.claims["c1"]
                        self.assertTrue(f_cap.at_cap(c1))

                        if opt_kind == "withdraw":
                            # c1 is PENDING and never judged -> withdraw lowers debt to CAP - 1.
                            self.assertTrue(f_cap.never_judged(c1))
                            r_wd, _ = sim.amend_or_withdraw_yaml(None, None, {
                                "claim_id": "c1", "withdraw": {"reason": "withdrawn at cap"},
                            })
                            self.assertEqual(r_wd["decision"], "allow")
                            _, f_after = sim.rows_and_fold()
                            self.assertEqual((f_after.claims["c1"].state, f_after.claims["c1"].cause), ("CORRECTED", "withdrawn"))
                            self.assertEqual(f_after.debt.get((MAIN, task_key)), CAP - 1)
                        else:
                            self.assertIn(opt_kind, f_cap.decision_options(c1))
                            sim.main_stop([_record_for(f_cap, "c1", opt_kind)])
                            _, f_after = sim.rows_and_fold()
                            if opt_kind in ("refute", "contain", "defer"):
                                self.assertEqual(f_after.debt.get((MAIN, task_key)), CAP - 1)
                                self.assertFalse(f_after.at_cap(f_after.claims["c2"]))
                            else:
                                # fix-full / fix-staged: register successor -> transfers c1 charge to carried -> dispatches at cap!
                                fix_e = {
                                    "label": "i6-fix", "claim": _distinct_text(499),
                                    "claim_kind": "other", "criticality": "routine",
                                    "irreversible_downstream": False, "downstream_agent": "implement",
                                    "evidence": ["src/a.py"],
                                }
                                _, wf = sim.declare_yaml(None, None, fix_e)
                                sid = next(r["claim_id"] for r in wf if r["kind"] == "declared")
                                _, f_link = sim.rows_and_fold()
                                self.assertEqual((f_link.claims["c1"].state, f_link.claims[sid].carried.get((MAIN, task_key))),
                                                 ("CORRECTED", 1))
                                r_disp, _ = sim.dispatch_by_id(None, None, sid)
                                self.assertEqual(r_disp["decision"], "allow")
                                _, f_open = sim.rows_and_fold()
                                self.assertEqual(f_open.claims[sid].state, "PENDING")
                                self.assertEqual(f_open.debt.get((MAIN, task_key)), CAP)


if __name__ == "__main__":
    unittest.main()
