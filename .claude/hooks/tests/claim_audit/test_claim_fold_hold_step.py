#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Two fold checks of `_claim_fold`:

1. A `hold-step` decision for a claim aimed at a hold type (`implement`) is accepted. (This is not a defect: the fold keeps a
   `hold-step` for a non-held type by design, so old ledgers replay unchanged; the write path refuses it, pinned by
   `test_claim_hold_types.py:239`.)
2. Both supersede paths of the fold, the decision's `successor` (`_decision` -> `successor_ok`) and the declared row's `succeeds`
   (`_declared` inline guards), refuse the same forged input (unknown id, non-string id, a claim of another agent) and link nothing;
   the valid input is the positive control: both link.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_fold_hold_step.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_fold_hold_step.py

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
import _claim_fold as F  # noqa: E402

MAIN_ROW = "s1:main"
AUTHOR = "s1:a"
OTHER = "s1:b"
REFUTE = {"scope": "core", "impact": "part", "cost": "S"}


def failed_claim(owner, downstream=None):
    """Rows of claim c1 judged FAIL by two REFUTE verdicts (decidable by main), seq 1-4."""
    data = {"text": "old", "evidence": ["e"]}
    if downstream:
        data["downstream"] = downstream
    rows = [{"seq": 1, "at": 1, "kind": "declared", "claim_id": "c1", "owner": owner, "data": data},
            {"seq": 2, "at": 2, "kind": "dispatched", "claim_id": "c1", "owner": owner, "data": {"round": 1}}]
    for i in range(2):
        rows.append({"seq": 3 + i, "at": 3, "kind": "verdict", "claim_id": "c1", "owner": owner,
                     "data": {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": "REFUTE", "prompt_ok": True,
                              "finding": REFUTE}})
    return rows


class TestHoldStepNeedsHoldingDownstream(unittest.TestCase):
    def fold(self, downstream):
        rows = failed_claim(MAIN_ROW, downstream)
        rows.append({"seq": 5, "at": 4, "kind": "decision", "claim_id": "c1", "owner": MAIN_ROW, "data": {"chosen": "hold-step"}})
        return F.fold(rows, 5)

    def test_a_hold_type_is_still_accepted(self):
        c = self.fold("implement").claims["c1"]
        # HOOK-CHANGE-TRIAGE fold-hold-step: a hold-step decision on a hold type is still accepted and keeps the claim AWAITING_MAIN;
        # failure was "the accepted hold-step fold was unpinned"; verdict: TEST-WRONG;
        # evidence: the fold accepts a hold-step on a hold type and links a valid successor, and refuses a forged one.
        self.assertTrue(F.Fold.holds(c))
        self.assertEqual((c.decided, c.state, c.dtype), ("hold-step", "AWAITING_MAIN", "implement"))


class TestSupersedePathsRefuseTheSameForgery(unittest.TestCase):
    def via_decision(self, owner, succ_owner, ref):
        """c2 is declared first (no link), then main's decision on c1 names it as `successor`."""
        rows = failed_claim(owner)
        rows.append({"seq": 5, "at": 4, "kind": "declared", "claim_id": "c2", "owner": succ_owner,
                     "data": {"text": "new", "evidence": ["e"]}})
        rows.append({"seq": 6, "at": 5, "kind": "decision", "claim_id": "c1", "owner": MAIN_ROW,
                     "data": {"chosen": "fix-full", "successor": ref}})
        return F.fold(rows, 6)

    def via_declared(self, owner, succ_owner, ref):
        """Main decides c1 first, then c2 is declared with `succeeds`."""
        rows = failed_claim(owner)
        rows.append({"seq": 5, "at": 4, "kind": "decision", "claim_id": "c1", "owner": MAIN_ROW, "data": {"chosen": "fix-full"}})
        rows.append({"seq": 6, "at": 5, "kind": "declared", "claim_id": "c2", "owner": succ_owner,
                     "data": {"text": "new", "evidence": ["e"], "succeeds": ref}})
        return F.fold(rows, 6)

    def test_a_valid_link_is_accepted_by_both_paths(self):
        for name, path in (("decision", self.via_decision), ("declared", self.via_declared)):
            with self.subTest(name):
                f = path(MAIN_ROW, MAIN_ROW, "c1" if name == "declared" else "c2")
                # HOOK-CHANGE-TRIAGE fold-hold-step: both supersede paths accept a valid successor link;
                # failure was "the valid-link acceptance was unpinned"; verdict: TEST-WRONG;
                # evidence: the fold accepts a hold-step on a hold type and links a valid successor, and refuses a forged one.
                self.assertEqual(f.problems, [])
                self.assertEqual((f.claims["c1"].successor, f.claims["c2"].succeeds), ("c2", "c1"))

    def test_the_same_forged_input_links_nothing_on_both_paths(self):
        cases = {"unknown id": (MAIN_ROW, MAIN_ROW, "c9"),
                 "not a string": (MAIN_ROW, MAIN_ROW, 7),
                 "another agent": (AUTHOR, OTHER, None)}      # None: the valid reference of each path
        for name, (owner, succ_owner, ref) in cases.items():
            with self.subTest(name):
                dec = self.via_decision(owner, succ_owner, "c2" if ref is None else ref)
                decl = self.via_declared(owner, succ_owner, "c1" if ref is None else ref)
                # HOOK-CHANGE-TRIAGE fold-hold-step: both supersede paths reject the same forged link and link nothing;
                # failure was "the shared forgery refusal was unpinned"; verdict: TEST-WRONG;
                # evidence: the fold accepts a hold-step on a hold type and links a valid successor, and refuses a forged one.
                self.assertEqual(dec.problems, ["successor_invalid:seq6"])
                self.assertEqual(decl.problems, ["succeeds_invalid:seq6"])
                for f in (dec, decl):
                    self.assertIsNone(f.claims["c1"].successor)
                    self.assertIsNone(f.claims["c2"].succeeds)
                    self.assertNotEqual(f.claims["c1"].cause, "superseded")


if __name__ == "__main__":
    unittest.main()
