#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The completion rows of the recorder against the reference model: the 150 random traces of the recorder differential that took
18 of its 37 seconds, split out so that `test_claim_record_differential.py` stays under the 60 s file budget on a loaded runner
(the P1 budget note: 57-63 s measured against the cap). The driver and the trace generator are the ones of that file.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_record_differential_completion.py -v
"""
from __future__ import annotations

import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_claim_record_differential import random_trace  # noqa: E402


class TestRecorderCompletionRows(unittest.TestCase):
    def test_the_completion_rows_are_the_ones_the_model_implies(self):
        seen = {k: 0 for k in ("quorum", "late", "no_quorum", "ops")}
        for seed in range(150):
            d, _ts = random_trace(random.Random(seed), 150)
            for exp, wrote, _state in d.expected:
                self.assertEqual(sorted(wrote), sorted(exp), f"seed {seed}")
                seen["ops"] += 1
                seen["quorum"] += ("closed_quorum", "confirm") in exp or ("closed_quorum", "refute") in exp
                seen["late"] += any(k == "late_quorum" for k, _o in exp)
                seen["no_quorum"] += ("round_complete", "no_quorum") in exp
        for k in ("quorum", "late"):
            self.assertGreater(seen[k], 5, f"the traces never exercised {k}: {seen}")


if __name__ == "__main__":
    unittest.main()
