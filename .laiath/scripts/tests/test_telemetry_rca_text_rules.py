# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pins the instruction text added by the telemetry hook-error RCA (S6-S9): each needle must stay where an agent reads it."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def txt(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


class TextRules(unittest.TestCase):
    def test_ra_environment_template_and_install_order(self):
        s = txt(".claude/agents/plan.md")
        for needle in ("RA environment template", ". ~/.config/laiath/env.sh", "LD_LIBRARY_PATH=laiath/target/release",
                       "Install order"):
            self.assertIn(needle, s)

    def test_l2rt_boundary(self):
        self.assertIn("L2-RT edits no brief and folds no fact card", txt(".claude/agents/plan.md"))

    def test_research_tool_boundary(self):
        s = txt(".claude/agents/research.md")
        self.assertIn("NEEDS-FETCH:", s)
        self.assertIn("no Bash and no page fetch", s)
        self.assertIn("Write", s)

    def test_hook_block_rule_in_workflow(self):
        s = txt(".laiath/workflow.md")
        self.assertIn("gap_record.py scan-denies", s)
        self.assertIn("Hook blocks:", s)

    def test_stage_projection_documented(self):
        self.assertIn("## Stage projection", txt("docs/harness/scope-stage.md"))

    def test_install_guide_group_relogin_note(self):
        s = txt("docs/setup/PREFLIGHT_GUIDE.md")
        self.assertIn("usermod -a -G render,video", s)
        self.assertIn("sg render -c", s)


if __name__ == "__main__":
    unittest.main()
