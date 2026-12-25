#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The 70-step traces of `stop_decision` with dispatch-step holds versus `Model.main_stop` (split out of `test_claim_stop_differential.py`:
that file ran 60-65 s against the 60 s `FILE_BUDGET_S`; this test alone is 44 s of the 60). Seeds 300 to 559 (70 steps), the same
generator, the same comparison at every Stop and after every step, and the same hit floors (`run_trace` and `Stats` are the ones of
`test_claim_stop_differential.py`). Seeds 0 to 299 (40 steps) stay in that file.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_stop_differential_long.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_stop_differential_long.py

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
import test_claim_stop_differential as T  # noqa: E402


class TestStopDifferentialLong(unittest.TestCase):
    def test_longer_traces_with_step_holds_agree_with_the_model(self):
        stats = T.Stats()
        for seed in (x for x in range(300, 560) if x not in T.KNOWN_MODEL_DISAGREEMENT):
            T.run_trace(seed, 70, stats)
        for k in ("step-hold-opened-by-deny", "stop-accept-headless", "mb-reject-rejected", "stop-nothing-pending", "noclaim-budget-spent",
                  "reconciled-by-the-real-scan"):
            self.assertGreater(stats.get(k, 0), 2, (k, dict(stats)))
        self.assertGreater(sum(v for k, v in stats.items() if k.endswith("-step_hold")), 3, dict(stats))


if __name__ == "__main__":
    unittest.main()
