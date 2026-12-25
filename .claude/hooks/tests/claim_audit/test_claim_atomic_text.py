#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
A claim that bundles a fact a search can prove with a consequence only a run can show must not pass at full strength:

  plan card      Step 4 tells the plan author to write the static fact and the runtime consequence as separate atomic claims
  reviewer card  a section tells a reviewer to answer INSUFFICIENT when a stated consequence needs an execution that no cited evidence performed,
                 and to name that execution as the one check that settles it

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_atomic_text.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_atomic_text.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

PLAN = os.path.join(REPO_ROOT, ".claude", "agents", "plan.md")
REVIEWER = os.path.join(REPO_ROOT, ".claude", "agents", "claim-reviewer.md")
SCHEMA = os.path.join(HOOKS_DIR, "claim_schema.json")   # claim_schema.json: the verdict values the card names


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _section(text, head):
    m = re.search(r"^" + re.escape(head) + r".*?(?=^#{2,3} |\Z)", text, re.S | re.M)
    return m.group(0) if m else ""


def _blocks(text):
    return [(m.start(), text.index("<!-- claim-schema:end " + m.group(1), m.start()))
            for m in re.finditer(r"<!-- claim-schema:begin ([\w-]+) -->", text)]


class TestPlanCardSplitsStaticFromRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.step = _section(_read(PLAN), "### Step 4: Claim Formulation")

    def test_step_4_exists(self):
        self.assertTrue(self.step)

    def test_it_says_to_split_a_static_fact_from_a_runtime_consequence(self):
        low = self.step.lower()
        for want in ("static fact", "runtime consequence", "separate"):
            self.assertIn(want, low, want)

    def test_it_names_the_evidence_each_part_needs(self):
        low = self.step.lower()
        self.assertRegex(low, r"runtime consequence[^.]*(run|trace|load|execut)")


class TestReviewerCardInsufficientForUnrunConsequence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = _read(REVIEWER)
        cls.section = _section(cls.text, "## Static facts and runtime consequences")

    def test_the_section_exists(self):
        self.assertTrue(self.section, "no `## Static facts and runtime consequences` section")

    def test_it_gives_insufficient_for_a_consequence_no_evidence_ran(self):
        self.assertIn("INSUFFICIENT", self.section)
        low = self.section.lower()
        self.assertIn("execution", low)
        self.assertRegex(low, r"no cited evidence[^.]*(perform|ran|run)")

    def test_it_asks_for_the_one_check_that_settles_it(self):
        self.assertRegex(self.section.lower(), r"one check|the execution")

    def test_the_verdict_it_names_is_a_verdict_the_schema_accepts(self):
        with open(SCHEMA, encoding="utf-8") as fh:
            verdicts = json.load(fh)["enums"]["verdict"]
        self.assertIn("INSUFFICIENT", verdicts)
        for v in re.findall(r"\b(CONFIRM|REFUTE|INSUFFICIENT)\b", self.section):
            self.assertIn(v, verdicts)

    def test_it_sits_outside_the_generated_blocks(self):
        at = self.text.index("## Static facts and runtime consequences")
        self.assertFalse([b for b in _blocks(self.text) if b[0] < at < b[1]])


if __name__ == "__main__":
    unittest.main()
