#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""(a) a status line "needs your decision" is a hand-over, not an announced step (S8); (b) a closing that ends in a
labelled question "Decision for you: should I close ..." is a prose question for S5.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_handover_closings.py
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (HERE, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB  # noqa: E402

STUCK = ("Still open: Escalate verdict: 9550 is stuck on  . It is not a user-only question kind, "
         "so it needs your decision or a rule change.")
LABELLED = ("Done so far:\n\n- t185 superseded by t200\n- t197 superseded by t201\n- t223 superseded by t230\n\n"
            "Decision for you: should I close `t185`, `t197` and `t223` as superseded by the later items, or keep them open?")


class HandoverClosings(unittest.TestCase):
    def test_needs_your_decision_is_a_handover_not_an_announced_step(self):
        # HOOK-CHANGE-TRIAGE 2026-12-09 _option_pipeline.py S8 treats a needs-your-decision status line as a hand-over; failure was "none (new coverage)"; verdict: ADDED; evidence: new test, no old assertion changed (WRITING_TESTS.md HOOK-CHANGE-TRIAGE); action: test added.
        self.assertIsNone(LIB.announced_step(STUCK))

    def test_labelled_decision_question_is_s5(self):
        # HOOK-CHANGE-TRIAGE 2026-12-09 _option_pipeline.py S5 matches a labelled Decision-for-you question; failure was "none (new coverage)"; verdict: ADDED; evidence: new test, no old assertion changed (WRITING_TESTS.md HOOK-CHANGE-TRIAGE); action: test added.
        self.assertTrue(LIB._s5_prose_candidates(LABELLED), LABELLED)
        self.assertIsNotNone(LIB.s5_match(LABELLED), LABELLED)

    def test_unlabelled_modal_question_unchanged(self):
        # HOOK-CHANGE-TRIAGE 2026-12-09 _option_pipeline.py unlabelled modal question keeps its S5 match; failure was "none (new coverage)"; verdict: ADDED; evidence: new test, no old assertion changed (WRITING_TESTS.md HOOK-CHANGE-TRIAGE); action: test added.
        t = "Should I close t185 and t197 as superseded, or keep them open?"
        self.assertIsNotNone(LIB.s5_match(t), t)

    def test_label_without_question_is_free(self):
        # HOOK-CHANGE-TRIAGE 2026-12-09 _option_pipeline.py a label without a question is not an S5 candidate; failure was "none (new coverage)"; verdict: ADDED; evidence: new test, no old assertion changed (WRITING_TESTS.md HOOK-CHANGE-TRIAGE); action: test added.
        t = "Decision for you: none, I closed t185 as superseded."
        self.assertEqual(LIB._s5_prose_candidates(t), [], t)


if __name__ == "__main__":
    unittest.main()
