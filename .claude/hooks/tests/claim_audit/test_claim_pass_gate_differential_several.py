#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Several standing PASS claims listed together in one dispatch header, `pass_gate_decision` versus `Model.has_standing` (split out of `test_claim_pass_gate_differential.py`: that file ran 84-90 s against the 60 s `FILE_BUDGET_S`; this test is 42 s of it). Seeds 600 to 679 (120 steps) over the guarded pool with an all-CONFIRM mix (`run_trace`, `GUARDED` and `KNOWN_SEVERAL` are those of `test_claim_pass_gate_differential.py`).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_pass_gate_differential_several.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_pass_gate_differential_several.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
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
import test_claim_stop_differential as SD  # noqa: E402
import test_claim_pass_gate_differential as P  # noqa: E402


class TestPassGateDifferentialSeveral(unittest.TestCase):
    def test_several_standing_claims_listed_together_agree_with_the_model(self):
        """a pool of the two guarded types and an all-CONFIRM mix make several standing PASS claims common, so the ids that reach the block, their order and the
        not-verified lines after them are compared with the model on lists of two and three standing ids (the default pool reaches two only rarely)."""
        stats = SD.Stats()
        for seed in (x for x in range(600, 680) if x not in P.KNOWN_SEVERAL):
            P.run_trace(seed, 120, stats, pool=P.GUARDED, mix=("CONFIRM",) * 5)
        self.assertGreater(stats.get("oracle-two-standing", 0), 5, dict(stats))
        self.assertGreater(stats.get("oracle-not-verified-lines", 0), 5, dict(stats))


if __name__ == "__main__":
    unittest.main()
