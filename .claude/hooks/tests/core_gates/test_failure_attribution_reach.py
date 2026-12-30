#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The failure-attribution runbook exists, lists every cause code, carries no task-local ids, and is named where a
compliance failure is recorded: gap_record.py, the open-state stop deny text, and the debug and check cards.

Positive control: a runbook text with a cause-code row removed or a bare task id added fails the same checks
(test_controls). No process is spawned except one bounded `ref_lint.py text` call (timeout 60 s).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_failure_attribution_reach.py
"""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUNBOOK_REL = "docs/harness/failure-attribution.md"
RUNBOOK = ROOT / RUNBOOK_REL
CODES = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "H1", "E1", "M1", "U")
REACH = (".laiath/scripts/gap_record.py", ".claude/hooks/_option_pipeline.py",
         ".claude/agents/debug.md", ".claude/agents/check.md")
TASK_ID_RE = re.compile(r"\b(?:d-[a-z][\w-]+|HG-\d+|DA-\d+|RT-\d+|WP\d+|FIX\d+)\b")


def missing_codes(text: str) -> list[str]:
    return [c for c in CODES if not re.search(r"^\| %s \|" % c, text, re.M)]


class TestReach(unittest.TestCase):
    def test_runbook_exists_with_codes(self):
        self.assertTrue(RUNBOOK.is_file(), RUNBOOK_REL)
        self.assertEqual(missing_codes(RUNBOOK.read_text(encoding="utf-8")), [])

    def test_no_task_ids(self):
        self.assertEqual(TASK_ID_RE.findall(RUNBOOK.read_text(encoding="utf-8")), [])

    def test_ref_lint_clean(self):
        script = ROOT / ".laiath/scripts/ref_lint.py"
        if not script.is_file():
            print("SKIP: ref_lint.py absent")
            return
        r = subprocess.run([sys.executable, str(script), "text", "--file", str(RUNBOOK)],
                           capture_output=True, text=True, timeout=60, cwd=str(ROOT))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_reach_points(self):
        for rel in REACH:
            self.assertIn(RUNBOOK_REL, (ROOT / rel).read_text(encoding="utf-8"), rel)

    def test_controls(self):
        text = RUNBOOK.read_text(encoding="utf-8")
        self.assertEqual(missing_codes(text.replace("| F4 |", "| x |")), ["F4"])
        self.assertTrue(TASK_ID_RE.findall(text + " see " + "WP" + "5 and " + "HG" + "-012"))


if __name__ == "__main__":
    unittest.main()
