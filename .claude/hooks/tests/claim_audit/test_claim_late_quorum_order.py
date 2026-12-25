#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The order of the rows one reviewer stop writes around a quorum:

  in quorum    the stop that makes quorum writes `verdict`, then `round_complete`, then `closed_quorum`; never `late_quorum`
  after close  a seat that answers after the claim closed writes its `verdict` row only: no completion row, no `late_quorum`
  late quorum  a stop that makes quorum for a claim already past its round (UNRESOLVED, ORPHANED or AWAITING_MAIN) first writes the rows that
               the round's end made due (`no_seat`, `round_complete` with outcome no_quorum), dated at the deadline, then its `verdict`, then
               `late_quorum` as the last row, and no `closed_quorum`; the third seat that follows it writes `verdict` only

`late_quorum` therefore means "quorum reached after the round had ended without one", not "a verdict after the close".

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_late_quorum_order.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_late_quorum_order.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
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
import test_claim_record_decision as TD  # noqa: E402

T0, T2 = TD.T0, TD.T2


def kinds(specs):
    return TD.kinds(specs)


def stop(led, agent, now, verdict="CONFIRM", rnd=1):
    """One reviewer stop of seat `agent` for round `rnd` at `now`, applied to the ledger; returns the rows (specs) it wrote, in order."""
    v = TD.view(led, TD.section("c1", verdict), rnd=rnd, agent=agent, prompt=TD.prompt_for(led, ("c1",), rnd, now))
    _r, specs = TD.decide(led, v, now=now)
    TD.apply(led, specs)
    return specs


class TestOrderAroundQuorum(unittest.TestCase):
    def test_the_stop_that_makes_quorum_writes_verdict_round_complete_closed_quorum(self):
        led = TD.Led().pending("c1")
        self.assertEqual(kinds(stop(led, "a1", T0 + 20)), ["verdict"])
        self.assertEqual(kinds(stop(led, "a2", T0 + 21)), ["verdict", "round_complete", "closed_quorum"])
        self.assertEqual(led.fold(T0 + 22).claims["c1"].state, "PASS")

    def test_a_third_seat_after_the_close_writes_the_verdict_row_only(self):
        led = TD.Led().pending("c1")
        stop(led, "a1", T0 + 20)
        stop(led, "a2", T0 + 21)
        got = kinds(stop(led, "a3", T0 + 22))
        self.assertEqual(got, ["verdict"])
        self.assertEqual([r["kind"] for r in led.rows].count("closed_quorum"), 1)


class TestLateQuorum(unittest.TestCase):
    def ended_round2(self):
        """Round 1 splits (CONFIRM, REFUTE, INSUFFICIENT), round 2 gets one answer and its time runs out: UNRESOLVED."""
        led = TD.Led().pending("c1")
        for i, v in enumerate(("CONFIRM", "REFUTE", "INSUFFICIENT")):
            stop(led, f"a{i + 1}", T0 + 20 + i, v)
        stop(led, "a4", T0 + 30, rnd=2)
        late = T0 + 22 + T2 + 5
        self.assertEqual(led.fold(late).claims["c1"].state, "UNRESOLVED")
        return led, late

    def test_quorum_after_the_round_ended_writes_the_due_rows_then_verdict_then_late_quorum(self):
        led, late = self.ended_round2()
        specs = stop(led, "a5", late, rnd=2)
        got = kinds(specs)
        self.assertEqual(got[-2:], ["verdict", "late_quorum"])
        self.assertEqual(got[:-2], ["no_seat", "no_seat", "round_complete"])
        self.assertNotIn("closed_quorum", got)
        self.assertEqual(specs[2][3]["outcome"], "no_quorum")
        deadline = specs[2][4]
        self.assertLess(deadline, late)                                # the due rows are dated at the end of the round, before the late stop
        self.assertEqual({s[4] for s in specs[:2]}, {deadline})
        self.assertEqual(specs[3][4], late)
        self.assertEqual(led.fold(late + 1).claims["c1"].state, "PASS")

    def test_the_seat_after_a_late_quorum_writes_the_verdict_row_only(self):
        led, late = self.ended_round2()
        stop(led, "a5", late, rnd=2)
        self.assertEqual(kinds(stop(led, "a6", late + 1, rnd=2)), ["verdict"])
        self.assertEqual([r["kind"] for r in led.rows].count("late_quorum"), 1)

    def test_a_late_stop_that_makes_no_quorum_writes_no_late_quorum(self):
        led, late = self.ended_round2()
        got = kinds(stop(led, "a5", late, verdict="REFUTE", rnd=2))
        self.assertEqual(got[-1], "verdict")
        self.assertNotIn("late_quorum", got)


if __name__ == "__main__":
    unittest.main()
