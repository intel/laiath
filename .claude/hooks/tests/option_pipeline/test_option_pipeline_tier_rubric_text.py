#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
A decision that sets what the task builds, or its scope, is not T0 because its record touches one small file.

The tier rule counts files and directories of the planned action. A decision about what to build changes the blast
of everything built after it, so the rubric must say so in the design document, in both command texts and in the
three conduct texts the hook injects, and the conduct version must move so a read receipt of the old text is refused.

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_tier_rubric_text.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_option_pipeline_tier_rubric_text.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import HOOKS_DIR, REPO_ROOT  # noqa: E402

DESIGN = os.path.join(REPO_ROOT, "docs", "harness", "option-pipeline-v2.md")
PIPELINE_CMD = os.path.join(REPO_ROOT, ".claude", "commands", "laiath", "option-pipeline.md")
AUTO_DECIDE_CMD = os.path.join(REPO_ROOT, ".claude", "commands", "laiath", "auto-decide.md")
CONDUCT = os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json")

RULE = re.compile(r"a decision that sets what the task builds or its scope is t1 at least", re.I)


def _flat(text):
    return " ".join(text.split())


def _file(path):
    import glob
    paths = [path]
    if os.path.basename(path) == "option-pipeline-v2.md":
        paths.extend(sorted(glob.glob(os.path.join(os.path.dirname(path), "modules", "option-pipeline-v2-*.md"))))
    return _flat("\n\n".join(open(p, encoding="utf-8").read() for p in paths))


class TestTierRubricNamesScopeSettingDecisions(unittest.TestCase):
    def test_design_document_states_the_rule_next_to_the_formula(self):
        # the conduct texts are mirrored in the same document, so the rule must also sit in the tier section itself
        text = _file(DESIGN)
        at = text.index("Tier: T2 if R2 or B3; T0 if R0 and B1; otherwise T1.")
        self.assertRegex(text[at:at + 400], RULE)

    def test_option_pipeline_command_states_the_rule(self):
        self.assertRegex(_file(PIPELINE_CMD), RULE)

    def test_auto_decide_command_states_the_rule(self):
        self.assertRegex(_file(AUTO_DECIDE_CMD), RULE)

    def test_every_conduct_text_states_the_rule(self):
        with open(CONDUCT, encoding="utf-8") as fh:
            conduct = json.load(fh)
        for key in ("full", "short", "subagent_interactive"):
            self.assertRegex(_flat("\n".join(conduct[key])), RULE, key)

    def test_the_rule_says_a_one_file_record_does_not_lower_the_tier(self):
        low = _file(DESIGN).lower()
        at = RULE.search(low)
        self.assertTrue(at)
        self.assertIn("one file", low[at.start():at.start() + 300])

    def test_conduct_version_moved_past_the_old_text(self):
        with open(CONDUCT, encoding="utf-8") as fh:
            self.assertGreaterEqual(json.load(fh)["conduct_version"], 15)

    def test_the_formula_line_is_unchanged(self):
        self.assertIn("Tier: T2 if R2 or B3; T0 if R0 and B1; otherwise T1.", _file(DESIGN))


if __name__ == "__main__":
    unittest.main()
