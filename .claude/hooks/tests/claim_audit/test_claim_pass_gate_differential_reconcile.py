#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The 90-step traces and the reconcile path of `pass_gate_decision` versus `Model.has_standing` (split out of `test_claim_pass_gate_differential.py`: that file ran 84-90 s against the 60 s `FILE_BUDGET_S`; this test is 26 s of it). Seeds 300 to 399 (90 steps), the same generator and comparison, the hit floors `FLOORS` and the reconcile-by-the-real-scan floor (`run_trace`, `FLOORS` and the exclusion lists are those of `test_claim_pass_gate_differential.py`).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_pass_gate_differential_reconcile.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_pass_gate_differential_reconcile.py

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


class TestPassGateDifferentialReconcile(unittest.TestCase):
    def test_longer_traces_and_the_reconcile_path_agree(self):
        stats = SD.Stats()
        for seed in (x for x in range(300, 400) if x not in P.KNOWN_MODEL_DISAGREEMENT):
            P.run_trace(seed, 90, stats)
        for k in P.FLOORS:
            self.assertGreater(stats.get(k, 0), 2, (k, dict(stats)))
        self.assertGreater(stats.get("reconciled-by-the-real-scan", 0), 0, dict(stats))
        self.assertGreater(stats.get("stop-block", 0) + stats.get("stop-accept", 0), 10, dict(stats))


if __name__ == "__main__":
    unittest.main()
