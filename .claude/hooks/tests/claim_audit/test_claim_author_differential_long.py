#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Long random traces of `author_decision` against `Model.author_stop` (split out of `test_claim_author_differential.py`, CA-4 DR-F19: that file ran 125 s against the 60 s `FILE_BUDGET_S`).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_author_differential_long.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_author_differential_long.py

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


class TestAuthorDifferentialLong(unittest.TestCase):
    def test_longer_random_traces_agree_with_the_model(self):
        stats = Stats()
        for seed in range(300, 500):
            run_trace(seed, 60, stats)
        self.assertGreater(stats.get("block", 0), 20, dict(stats))


if __name__ == "__main__":
    unittest.main()
