#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Adaptive third reviewer seat (`Fold.launch_cap`): two seats for a plain claim, a third only on disagreement or for a critical or
irreversible claim; `seat_policy: always3` restores three seats. Quorum and the verdict rule are unchanged (two agreeing seats close the round).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_fold_adaptive_seat.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import copy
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
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402

OWNER = "s1:a"
REFUTE = {"scope": "core", "impact": "part", "cost": "S"}


def rows_for(cid, verdicts, critical=False):
    data = {"text": "t " + cid, "evidence": ["e"]}
    if critical:
        data["critical"] = True
    rows = [{"kind": "declared", "claim_id": cid, "owner": OWNER, "data": data},
            {"kind": "dispatched", "claim_id": cid, "owner": OWNER, "data": {"round": 1}}]
    for i, v in enumerate(verdicts):
        d = {"round": 1, "revision": 1, "seat": f"{cid}-s{i}", "verdict": v, "prompt_ok": True}
        if v == "REFUTE":
            d["finding"] = REFUTE
        rows.append({"kind": "verdict", "claim_id": cid, "owner": OWNER, "data": d})
    return rows


def fold(*groups):
    rows = [r for g in groups for r in g]
    for i, r in enumerate(rows, 1):
        r["seq"], r["at"] = i, i
    return F.fold(rows, len(rows))


def launches(cid, n):
    return [{"kind": "reviewer_launched", "claim_id": cid, "owner": OWNER,
             "data": {"round": 1, "launcher": "claim-audit-dispatcher", "vote": True}} for _ in range(n)]


def gate(f, *cids):
    return R.check_launch(R.reviewer_prompt([f.dossier(c) for c in cids], 1), f)[0]


class AdaptiveSeat(unittest.TestCase):
    def test_no_answer_yet_launches_two(self):
        f = fold(rows_for("claim-a", []))
        self.assertEqual(f.launch_cap(f.claims["claim-a"]), 2)

    def test_two_agreeing_seats_close_the_round(self):
        f = fold(rows_for("claim-a", ["CONFIRM", "CONFIRM"]))
        c = f.claims["claim-a"]
        self.assertEqual(c.state, "PASS")
        self.assertEqual(f.launch_cap(c), 2)             # no third seat needed

    def test_disagreement_allows_the_third(self):
        f = fold(rows_for("claim-a", ["CONFIRM", "REFUTE"]))
        c = f.claims["claim-a"]
        self.assertEqual(c.state, "PENDING")
        self.assertEqual(f.launch_cap(c), 3)
        f = fold(rows_for("claim-a", ["CONFIRM", "REFUTE", "CONFIRM"]))
        self.assertEqual(f.claims["claim-a"].state, "PASS")

    def test_critical_claim_gets_three(self):
        f = fold(rows_for("claim-a", [], critical=True))
        self.assertEqual(f.launch_cap(f.claims["claim-a"]), 3)

    def test_mixed_batch_third_seat_only_where_no_quorum(self):
        f = fold(rows_for("claim-a", ["CONFIRM", "CONFIRM"]), rows_for("claim-b", ["CONFIRM", "REFUTE"]),
                 rows_for("claim-c", ["REFUTE", "REFUTE"]))
        caps = {k: f.launch_cap(c) for k, c in f.claims.items()}
        self.assertEqual((f.claims["claim-a"].state, f.claims["claim-c"].state), ("PASS", "FAIL"))
        self.assertEqual(caps["claim-b"], 3)
        self.assertEqual(caps["claim-a"], 2)
        self.assertEqual(caps["claim-c"], 2)

    def test_always3_policy_restores_three(self):
        sch = copy.deepcopy(S.schema())
        sch["seat_policy"] = "always3"
        old = S._CACHE.copy()
        try:
            for k in list(S._CACHE):
                S._CACHE[k] = sch
            f = fold(rows_for("claim-a", []))
            self.assertEqual(f.launch_cap(f.claims["claim-a"]), 3)     # positive control: the switch changes the cap
        finally:
            S._CACHE.clear()
            S._CACHE.update(old)
        f = fold(rows_for("claim-a", []))
        self.assertEqual(f.launch_cap(f.claims["claim-a"]), 2)

    def test_gate_denies_third_launch_of_a_plain_claim(self):
        self.assertIsNone(gate(fold(rows_for("claim-a", []), launches("claim-a", 1)), "claim-a"))
        self.assertEqual(gate(fold(rows_for("claim-a", []), launches("claim-a", 2)), "claim-a"), "seat_cap")

    def test_gate_allows_third_launch_on_disagreement(self):
        f = fold(rows_for("claim-a", ["CONFIRM", "REFUTE"]), launches("claim-a", 2))
        self.assertIsNone(gate(f, "claim-a"))
        f = fold(rows_for("claim-a", ["CONFIRM", "REFUTE"]), launches("claim-a", 3))
        self.assertEqual(gate(f, "claim-a"), "seat_cap")

    def test_gate_allows_third_launch_of_a_critical_claim(self):
        self.assertIsNone(gate(fold(rows_for("claim-a", [], critical=True), launches("claim-a", 2)), "claim-a"))
        self.assertEqual(gate(fold(rows_for("claim-a", [], critical=True), launches("claim-a", 3)), "claim-a"), "seat_cap")

    def test_gate_mixed_batch_is_decided_per_claim(self):
        f = fold(rows_for("claim-a", []), launches("claim-a", 2), rows_for("claim-b", [], critical=True), launches("claim-b", 2))
        self.assertEqual(gate(f, "claim-a", "claim-b"), "seat_cap")      # claim-a is at its cap
        self.assertIsNone(gate(f, "claim-b"))                       # claim-b alone may still launch

    def test_gate_always3_restores_the_old_cap(self):
        sch = copy.deepcopy(S.schema())
        sch["seat_policy"] = "always3"
        old = S._CACHE.copy()
        try:
            for k in list(S._CACHE):
                S._CACHE[k] = sch
            f = fold(rows_for("claim-a", []), launches("claim-a", 2))
            self.assertIsNone(gate(f, "claim-a"))                   # positive control: adaptive denies this launch
            f = fold(rows_for("claim-a", []), launches("claim-a", 3))
            self.assertEqual(gate(f, "claim-a"), "seat_cap")
        finally:
            S._CACHE.clear()
            S._CACHE.update(old)
        self.assertEqual(gate(fold(rows_for("claim-a", []), launches("claim-a", 2)), "claim-a"), "seat_cap")

    def test_default_policy_is_adaptive(self):
        self.assertEqual(S.schema()["seat_policy"], "adaptive")


if __name__ == "__main__":
    unittest.main()
