#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The extended (R1-C-7) traces of `test_claim_author_differential.py`, split out so each file stays under the 60 s budget
(TEST-BUDGET): the return side of an author stop (grammar, empty claims, foreign id, waiting, missing artifact, stale ref, reconcile)
against the model, and the T4 release with the constant lowered, on the same trace builders.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_author_differential_ext.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_claim_author_differential as T  # noqa: E402  (module import only: its TestCase is not re-collected here)

Stats = T.Stats
run_trace = T.run_trace
closure_trace = T.closure_trace
main_stop_leaves_live_holds_alone = T.main_stop_leaves_live_holds_alone


class TestAuthorDifferentialExt(unittest.TestCase):
    def test_r1_c_7_returns_of_every_variant_agree_with_the_model(self):
        """The return side (grammar, empty claims, foreign id, waiting with and without a child and over an own round, missing artifact,
        stale ref, a reconcile that repairs a verdict) against the model's own answer, with `main_stop` called after every step."""
        stats = Stats()
        for seed in range(2000, 2150):
            run_trace(seed, 45, stats, ext=True)
        for seed in range(3000, 3400):
            closure_trace(seed, stats, ext=True)
            main_stop_leaves_live_holds_alone(*(lambda d: (d, d.m.now, stats))(closure_trace(seed + 10000, stats, ext=True)))
        for seed in range(2600, 2680):                                      # the safety ceiling lowered so the extended traces reach it
            run_trace(seed, 45, stats, ext=True, ceiling=2)
        for k in ("ext-author-grammar", "ext-author-unknown-finding", "ext-author-empty-claims", "ext-author-foreign-id", "ext-author-waiting-no-child",
                  "ext-author-artifact-missing", "ext-author-corrected-not-allowed", "ext-author-outstanding-claims", "ext-allow-waiting",
                  "ext-author-waiting-own-round", "ext-free-block", "ext-allow-closed", "ext-handed-ceiling", "ext-author-no-claim", "reconcile-verdicts",
                  "main-stop-live", "main-stop-no-live"):
            self.assertGreater(stats.get(k, 0), 2, (k, dict(stats)))

    def test_r1_c_7_extended_traces_reach_the_t4_release_with_the_constant_lowered(self):
        stats = Stats()
        for seed in range(2300, 2450):
            run_trace(seed, 45, stats, lower_t4=300, ext=True)
        self.assertGreater(stats.get("ext-handed-t4", 0) + stats.get("handed-t4", 0), 3, dict(stats))


if __name__ == "__main__":
    unittest.main()
