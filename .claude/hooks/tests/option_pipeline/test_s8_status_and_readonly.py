#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""S8 frees a list whose every item is a status statement and an interpretive `I'll treat X as Y`.
A list with one open item, the line-7175 open-work shape and the timing/no-`as` forms stay announced steps.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_s8_status_and_readonly.py
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (TESTS_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB  # noqa: E402

TAIL_STATUS_LIST = (
    "Still open:\n"
    "- HG-001, HG-009, HG-010 and HG-012 are unfixed.\n"
    "- HG-013 carries HG-012's content.\n"
    "- The `ULT-ROWS: all` token (HG-014) and the single-alt T0 refusal in `decide.py` (HG-016) are still open.\n"
    "- Six `_SCOPE_HEADS` NEXT lines are over the 400 B line cap at HEAD (deferred LOW).\n"
    "- The P6 claim-audit fixes, including HG-018, are held.\n\n"
    "I have no live agents or background tasks running.")
TAIL_BOLD_LIST = (
    "**Still open:**\n"
    "- **Looser S8 exemption:** \"Can you confirm?\" followed by an \"If it's green, I'll run…\" paragraph is now released. "
    "I deferred it as a low finding, to revisit if a real announced-step escape cites it.\n"
    "- **Hook errors:** about 300 hook-error rows are unclassified.\n"
    "- **Held for P6:** 66 claim-related stops and the claim families. They wait for your approval.\n"
    "- **Gaps and tests:** HG-001 and HG-008 to HG-011 are recorded but not fixed, and the 10 baseline test failures are untouched.\n\n"
    "The findings are in `session-a-findings.md` and `check-findings-session-a.md` in the parent task.")
TAIL_STEP_LIST = (
    "**Open work:**\n"
    "- The follow-up task is only a stub. Its `prd.md` is only the auto-created stub, so it has no scope, plan or entry yet.\n"
    "- The earlier task is still waiting on `plan-lite`, which needs a note about the chain-release path.\n\n"
    "No agent is running. The next steps are to write the follow-up task's prd and add an entry for it, then run `plan-lite` on it.")
MIXED = "Still open:\n- HG-001 and HG-009 are unfixed.\n- the second pass\n\nNo agent is running now."
MIXED2 = "Open work:\n- claim c1 still awaits my block.\n- HG-013 is still open.\n\nNo agent is running now."

FREE_LIST = [TAIL_STATUS_LIST, TAIL_BOLD_LIST]
OWNSTEP = "Still open:\n- HG-001 is unfixed, and I'll dispatch debug on it next.\n\nNo agent is running now."
NEEDS = "Open work:\n- HG-013 needs the fix, deferred from last round.\n\nNo agent is running now."
PENDING = "Pending:\n- the tier0 sweep is pending.\n- the check review is pending.\n\nNo agent is running now."
HELD_LIST = [TAIL_STEP_LIST, MIXED, MIXED2, OWNSTEP, NEEDS, PENDING]
FREE_SENT = [
    "I'll treat its findings as read-only evidence.",
    "I'll regard the claim rows as held.",
    "Subagent a0b1c2d3e4f5a6b7c is running.\n\nI'll treat its findings as read-only evidence.",
]
HELD_SENT = [
    "I'll run the check as soon as it lands.",
    "I'll take the next item as soon as the build finishes.",
    "I'll count the rows and report.",
    "I'll fix the read-only mount issue next.",
    "I'll treat this as done and run the sweep.",
    "I'll take the next step as planned.",
]


class StatusAndInterpretiveTests(unittest.TestCase):
    def test_status_lists_are_free(self):
        for text in FREE_LIST:
            with self.subTest(text=text):
                self.assertIsNone(LIB.announced_step(text))

    def test_open_lists_stay_announced_steps(self):
        for text in HELD_LIST:
            with self.subTest(text=text):
                self.assertIsNotNone(LIB.announced_step(text))

    def test_interpretive_sentences_are_free(self):
        for text in FREE_SENT:
            with self.subTest(text=text):
                self.assertIsNone(LIB.announced_step(text))

    def test_timing_and_step_forms_stay_announced(self):
        for text in HELD_SENT:
            with self.subTest(text=text):
                self.assertIsNotNone(LIB.announced_step(text))

    def test_positive_control_status_helper(self):
        # mutated input: the same item as an open noun phrase / step is not a status statement
        self.assertTrue(LIB._open_item_status("Gap rows 1 and 12 are unfixed."))
        self.assertFalse(LIB._open_item_status("the second pass"))
        self.assertFalse(LIB._open_item_status("write the unfixed rows"))


if __name__ == "__main__":
    unittest.main()
