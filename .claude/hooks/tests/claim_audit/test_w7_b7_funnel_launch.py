#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
W7 batch 7 (F-5a, reader side): the funnel's W1 measure (`claim_funnel._w1`) does not count a `child_launched` row that answers a `step_denied` row
of the same owner and type. The observer and the step gate are parallel hooks, so a denied Agent call leaves a phantom launch row before or after its `step_denied` row.
Each `step_denied` row cancels the launch row of that owner and type that is nearest to it in time (R2-w7review2a-3: the rows carry `at`, seconds; the window is
`launch_pairing.DENY_PAIR_SECONDS`), the same rule as `_claim_author.non_audit_child` (`denied_launches`).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_w7_b7_funnel_launch.py -v
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import claim_funnel as CF  # noqa: E402

OWNER = "s1:a1"


class FakeClaim:
    def __init__(self, state, downstream):
        self.state, self.downstream = state, downstream


class FakeFold:
    def __init__(self, claims):
        self.claims = claims


def deny(seq, owner=OWNER, typ="implement", at=None):
    return {"seq": seq, "kind": "step_denied", "at": float(seq) if at is None else at, "owner": owner, "data": {"type": typ}}


def launch(seq, owner=OWNER, typ="implement", at=None):
    return {"seq": seq, "kind": "child_launched", "at": float(seq) if at is None else at, "owner": owner, "data": {"child_type": typ}}


def w1_seqs(rows):
    """The seq numbers W1 reports for `rows` while one open claim declares another downstream type (so every counted launch is a mismatch)."""
    with mock.patch.object(CF.F, "fold", lambda r, at: FakeFold({"c1": FakeClaim("FAIL", "kernel-design-impl")})):
        found, capped = CF._w1(rows)
    assert capped is False
    return [m["seq"] for m in found]


class TestFunnelDeniedLaunch(unittest.TestCase):
    def test_a_launch_alone_is_counted(self):
        self.assertEqual(w1_seqs([launch(1)]), [1])

    def test_a_launch_that_answers_a_deny_of_the_same_owner_and_type_is_not_counted(self):
        self.assertEqual(w1_seqs([deny(1), launch(2)]), [])

    def test_one_deny_cancels_one_launch_row_only(self):
        self.assertEqual(w1_seqs([deny(1), launch(2), launch(3)]), [3])

    def test_two_denies_cancel_two_launch_rows_and_a_third_still_counts(self):
        self.assertEqual(w1_seqs([deny(1), deny(2), launch(3), launch(4)]), [])
        self.assertEqual(w1_seqs([deny(1), deny(2), launch(3), launch(4), launch(5)]), [5])

    def test_a_deny_of_another_type_or_another_owner_cancels_nothing(self):
        self.assertEqual(w1_seqs([deny(1, typ="plan"), launch(2)]), [2])
        self.assertEqual(w1_seqs([deny(1, owner="s1:a2"), launch(2)]), [2])

    def test_a_deny_after_the_launch_cancels_that_launch(self):
        """R1-w7fixa-5 (R1-w7reviewa-5): the observer and the step gate are parallel hooks; the launch row may come first, and the deny must not wait for the next one."""
        self.assertEqual(w1_seqs([launch(1), deny(2)]), [])
        self.assertEqual(w1_seqs([launch(1), deny(2), launch(3)]), [3])               # the later, genuine launch is still counted
        self.assertEqual(w1_seqs([launch(1), launch(2), deny(3)]), [1])               # the nearer launch (2) is the denied one

    def test_a_deny_cancels_the_launch_nearest_in_time_not_the_earlier_or_the_next_row(self):
        """R2-w7review2a-3: a genuine launch right before a denied call's launch row must stay counted."""
        genuine, phantom, gate = launch(1, at=100.0), launch(2, at=200.0), deny(3, at=200.2)
        self.assertEqual(w1_seqs([genuine, phantom, gate]), [1])
        self.assertEqual(w1_seqs([genuine, gate, phantom]), [1])                   # the other hook order: the same
        self.assertEqual(w1_seqs([gate, genuine, phantom]), [1])
        near, far = launch(1, at=198.0), launch(2, at=204.0)
        self.assertEqual(w1_seqs([near, far, deny(3, at=200.5)]), [2])             # 2.5 s before against 3.5 s after: the earlier launch is the nearer one
        self.assertEqual(w1_seqs([far, near, deny(3, at=200.5)]), [2])

    def test_a_tie_in_distance_goes_to_the_earlier_launch_time(self):
        self.assertEqual(w1_seqs([launch(1, at=198.0), launch(2, at=202.0), deny(3, at=200.0)]), [2])
        self.assertEqual(w1_seqs([launch(2, at=202.0), launch(1, at=198.0), deny(3, at=200.0)]), [2])

    def test_a_deny_with_no_launch_in_the_window_cancels_nothing_and_is_not_carried_over(self):
        self.assertEqual(w1_seqs([deny(1, at=100.0), launch(2, at=200.0)]), [2])
        self.assertEqual(w1_seqs([launch(1, at=100.0), deny(2, at=200.0)]), [1])
        self.assertEqual(w1_seqs([deny(1, at=100.0), launch(2, at=105.0)]), [])           # 5 s: inside the window
        self.assertEqual(w1_seqs([deny(1, at=100.0), launch(2, at=105.5)]), [2])          # beyond it

    def test_a_launch_row_is_cancelled_at_most_once(self):
        self.assertEqual(w1_seqs([launch(1, at=100.0), deny(2, at=100.1), deny(3, at=100.2)]), [])
        self.assertEqual(w1_seqs([launch(1, at=100.0), launch(2, at=100.05), deny(3, at=100.1), deny(4, at=100.2)]), [])
        self.assertEqual(w1_seqs([launch(1, at=100.0), launch(2, at=100.05), launch(3, at=100.07), deny(4, at=100.1), deny(5, at=100.2)]), [1])

    def test_a_row_without_a_usable_time_pairs_with_nothing(self):
        for bad in ("1", float("nan"), float("inf"), True):
            self.assertEqual(w1_seqs([launch(1, at=bad), deny(2, at=1.0)]), [1], bad)
            self.assertEqual(w1_seqs([launch(1, at=1.0), deny(2, at=bad)]), [1], bad)
        no_time = launch(1)
        del no_time["at"]
        self.assertEqual(w1_seqs([no_time, deny(2, at=1.0)]), [1])

    def test_a_forged_owner_or_type_on_a_deny_or_launch_does_not_crash_and_pairs_nothing(self):
        rows = [deny(1, owner=["s1", "a1"]), launch(2, owner=["s1", "a1"]), deny(3, typ=["implement"]), launch(4), {"kind": "step_denied", "owner": OWNER}]
        self.assertEqual(w1_seqs(rows), [2, 4])


if __name__ == "__main__":
    unittest.main()
