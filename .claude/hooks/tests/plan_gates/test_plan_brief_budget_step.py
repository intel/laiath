#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The plan agent brief names the write-and-return step for the read budget.

The plan-explore-budget hook denies the 45th+ read-only call of a plan subagent while the task has
no plan.md. The brief (`.claude/agents/plan.md`) must tell the agent what to do when that deny
arrives (write the analysis file with what it has and return), and the deny text must keep naming
the limit and the plan.md write. The brief itself is not edited here: this is a regression guard.

Run with:
    python3 .claude/hooks/tests/plan_gates/test_plan_brief_budget_step.py -v
    python3 .claude/hooks/tests/run_tests.py --file plan_gates/test_plan_brief_budget_step.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import REPO_ROOT, load_hook  # noqa: E402

BRIEF = os.path.join(REPO_ROOT, ".claude", "agents", "plan.md")


# The [PLAN BUDGET] sentence must tie the deny to the write-and-return step: "[PLAN BUDGET] deny means:
# write gguf-analysis.md ... and return" (a short "with what you have" clause may sit between).
WRITE_AND_RETURN_RE = re.compile(
    r"\[PLAN BUDGET\][^.\n]*?\bdeny\s+means:\s+write\s+gguf-analysis\.md\b[^.\n]*?\band\s+return\b")
NEW_SENTENCE = ("In analysis mode a [PLAN BUDGET] deny means: write gguf-analysis.md with what you have "
                "and return.")


def _paragraphs(text):
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def budget_step_problems(brief_text, limit):
    """List of problems with how the brief handles the read-budget deny (empty = fine)."""
    problems = []
    if not re.search(rf"hard-stops read-only calls after {limit}\b", brief_text):
        problems.append(f"brief does not state the {limit}-call hard stop")
    holders = [p for p in _paragraphs(brief_text) if "[PLAN BUDGET]" in p]
    if not holders:
        problems.append("brief never names the [PLAN BUDGET] deny")
    elif not any(WRITE_AND_RETURN_RE.search(p) for p in holders):
        problems.append("the [PLAN BUDGET] paragraph does not say to write gguf-analysis.md and return")
    return problems


class PlanBriefBudgetStep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hook = load_hook("plan-explore-budget.py")
        with open(BRIEF, encoding="utf-8") as f:
            cls.brief = f.read()

    def test_brief_names_the_write_and_return_step(self):
        self.assertEqual(budget_step_problems(self.brief, self.hook.LIMIT), [])

    def test_new_sentence_matches_and_ambiguous_form_does_not(self):
        self.assertIn(NEW_SENTENCE, self.brief)
        self.assertTrue(WRITE_AND_RETURN_RE.search(NEW_SENTENCE))
        self.assertFalse(WRITE_AND_RETURN_RE.search(
            "A [PLAN BUDGET] deny is final. Elsewhere, write gguf-analysis.md and return."))
        self.assertFalse(WRITE_AND_RETURN_RE.search("In analysis mode a [PLAN BUDGET] deny means: keep reading."))

    def test_deny_text_names_limit_and_plan_write(self):
        deny = self.hook.DENY
        self.assertIn("[PLAN BUDGET]", deny)
        self.assertIn(str(self.hook.LIMIT), deny)
        self.assertIn("write <task>/plan.md now", deny)

    def test_checker_rejects_a_brief_without_the_step(self):
        # The guard must discriminate: each degraded brief below has to be reported.
        no_step = self.brief.replace(NEW_SENTENCE, "In analysis mode a [PLAN BUDGET] deny means: keep reading.")
        self.assertNotEqual(no_step, self.brief)
        self.assertTrue(budget_step_problems(no_step, self.hook.LIMIT))
        # An old-ambiguous form (the deny and the write-and-return named in separate sentences, with no
        # statement that the deny means the write) must not satisfy the check.
        ambiguous = self.brief.replace(
            NEW_SENTENCE, "A [PLAN BUDGET] deny is final. Elsewhere, write gguf-analysis.md and return.")
        self.assertNotEqual(ambiguous, self.brief)
        self.assertTrue(budget_step_problems(ambiguous, self.hook.LIMIT))
        no_deny = self.brief.replace("[PLAN BUDGET]", "budget")
        self.assertTrue(budget_step_problems(no_deny, self.hook.LIMIT))
        self.assertTrue(budget_step_problems(self.brief, self.hook.LIMIT + 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
