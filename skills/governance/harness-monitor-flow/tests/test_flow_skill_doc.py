# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Doc-contract test for the harness-monitor-flow SKILL.md (L13)."""
import re
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]
SKILL = ROOT / "skills/governance/harness-monitor-flow/SKILL.md"
MANIFEST = ROOT / ".harness/skills/definitions/meta/harness-monitor-flow.yaml"
INDEX = ROOT / ".harness/INDEX.md"
SOURCES = ["CLAUDE.md", "AGENTS.md", ".laiath/workflow.md", ".claude/agents/*.md"]


class SkillDoc(unittest.TestCase):
    def setUp(self):
        self.text = SKILL.read_text(encoding="utf-8")

    def test_headings(self):
        for n in range(5):
            self.assertRegex(self.text, rf"(?m)^## {n}\. \S")

    def test_sources_named(self):
        for s in SOURCES:
            self.assertIn(s, self.text)

    def test_cross_links(self):
        for s in ["skills/governance/harness-monitor/scripts/flow.json", "flow_verify.py",
                  "HM/tests/test_harness_monitor_flow.py", "--write-hashes",
                  "MISSING-ANCHOR", "CHANGED"]:
            self.assertIn(s, self.text)

    def test_no_external_repo_paths(self):
        self.assertNotIn("scripts/harness_monitor/", self.text.replace("skills/governance/harness-monitor/scripts/", ""))
        self.assertIn("--at-base", self.text)

    def test_detector_order_documented(self):
        self.assertIn("`order`", self.text)

    def test_manifest(self):
        m = next(d for d in yaml.safe_load_all(MANIFEST.read_text(encoding="utf-8")) if d)
        self.assertEqual(m["id"], "S-593")
        self.assertEqual(m["source"], "skills/governance/harness-monitor-flow/SKILL.md")

    def test_index_row_once(self):
        rows = re.findall(r"(?m)^\| S-593 \| harness-monitor-flow \| "
                          r"\.harness/skills/definitions/meta/harness-monitor-flow\.yaml \|$",
                          INDEX.read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 1)


if __name__ == "__main__":
    unittest.main()
