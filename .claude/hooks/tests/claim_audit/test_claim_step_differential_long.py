#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The 80-step traces of `step_decision` versus `Model.gate` (split out of `test_claim_step_differential.py`: that file ran 65-69 s
against the 60 s `FILE_BUDGET_S`; this test alone is 40 s of the 65). Seeds 300 to 519 (80 steps), the same generator, the same
comparison at every dispatch and after every step, and the hit floors of the T3 / C3 / standing-deny kinds and of every row shape
(`run_trace` and `Stats` are the ones of `test_claim_step_differential.py`). Seeds 0 to 259 and 1200 to 1229 stay in that file.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_step_differential_long.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_step_differential_long.py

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
import test_claim_step_differential as T  # noqa: E402


class TestStepDifferentialLong(unittest.TestCase):
    def test_longer_traces_reach_t3_c3_and_the_standing_deny(self):
        stats = T.Stats()
        for seed in (x for x in range(300, 520) if x not in T.KNOWN_MODEL_DISAGREEMENT):
            T.run_trace(seed, 80, stats)
        for k in ("gate-standing", "lazy-hold_expired", "lazy-gate_released", "lazy-step_dropped", "step-c3-end", "gate-allow-with-blockers",
                  "stop-block", "stop-accept", "gate-allow-cites-standing"):          # the allow direction of the null check ran
            self.assertGreater(stats.get(k, 0), 2, (k, dict(stats)))
        self.assertGreater(sum(v for k, v in stats.items() if k.startswith("gate-")), 100, dict(stats))
        for k in ("kind-step_hold_sub", "kind-step_dropped_sub", "kind-step_wait", "lazy-step_released", "reconciled-by-the-real-scan"):
            self.assertGreater(stats.get(k, 0), 0, (k, dict(stats)))                              # a floor for every row shape


if __name__ == "__main__":
    unittest.main()
