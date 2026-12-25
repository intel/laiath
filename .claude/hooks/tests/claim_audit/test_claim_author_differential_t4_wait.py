#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The T4 release and the free-wait traces of `author_decision` against `Model.author_stop` (split out of `test_claim_author_differential.py`, CA-4 that file ran 125 s against the 60 s `FILE_BUDGET_S`).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_author_differential_t4_wait.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_author_differential_t4_wait.py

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

import test_claim_author_differential as AD  # noqa: E402  (the trace machinery: `run_trace`, `Stats`)

run_trace, Stats = AD.run_trace, AD.Stats


class TestAuthorDifferentialT4Wait(unittest.TestCase):
    def test_the_t4_release_agrees_when_the_constant_is_below_the_round_expiry(self):
        stats = Stats()
        for seed in range(700, 1000):
            run_trace(seed, 50, stats, lower_t4=300)
        self.assertGreater(stats.get("handed-t4", 0), 3, dict(stats))

    def test_the_wait_that_ended_agrees_with_the_model_free_wait(self):
        stats = Stats()
        for seed in range(1000, 1200):
            run_trace(seed, 40, stats, waited=True)
        self.assertGreater(stats.get("free-block", 0), 3, dict(stats))
        for seed in range(1200, 1260):                                      # counted blocks reach the ceiling (free ones do not count)
            run_trace(seed, 40, stats, waited=True, ceiling=1)
        self.assertGreater(stats.get("handed-ceiling", 0), 3, dict(stats))


if __name__ == "__main__":
    unittest.main()
