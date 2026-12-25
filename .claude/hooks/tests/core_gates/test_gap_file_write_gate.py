#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
gap-file-write-gate.py: deny Write/Edit/MultiEdit/NotebookEdit on `harness-gaps.md`; allow other files and Bash.

Run with:
    python3 .claude/hooks/tests/core_gates/test_gap_file_write_gate.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_gap_file_write_gate.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import load_hook, run_main  # noqa: E402

GAPS = ".laiath/tasks/t/harness-gaps.md"


class GapFileWriteGate(unittest.TestCase):
    def setUp(self):
        self.mod = load_hook("gap-file-write-gate.py")
        self.root = tempfile.mkdtemp()
        self.env = {"CLAUDE_PROJECT_DIR": self.root}

    def _run(self, tool, **ti):
        return run_main(self.mod, {"tool_name": tool, "tool_input": ti}, env=self.env)

    def _denied(self, d):
        self.assertIsNotNone(d)
        h = d["hookSpecificOutput"]
        self.assertEqual(h["permissionDecision"], "deny")
        # HOOK-CHANGE-TRIAGE gap-file-status: the deny text of gap-file-write-gate.py changed with the in-place status rule;
        # failure was "the old assertions pinned the words append-only and gap_record.py add as the only remedy"; verdict: TEST-WRONG;
        # evidence: the hook deny text now names gap_record.py close and the file is no longer append only, so the test pins the new remedy; action: assertions updated.
        reason = h["permissionDecisionReason"]
        self.assertIn("gap_record.py add", reason)
        self.assertIn("gap_record.py close", reason)
        self.assertNotIn("append-only", reason.lower())
        self.assertNotIn("append only", reason.lower())

    def test_write_denied(self):
        code, d = self._run("Write", file_path=GAPS, content="x")
        self.assertEqual(code, 0)
        self._denied(d)

    def test_edit_denied(self):
        _, d = self._run("Edit", file_path=os.path.join(self.root, GAPS), old_string="a", new_string="b")
        self._denied(d)

    def test_multiedit_denied(self):
        _, d = self._run("MultiEdit", file_path=GAPS, edits=[{"old_string": "a", "new_string": "b"}])
        self._denied(d)

    def test_other_file_allowed(self):
        code, d = self._run("Write", file_path=".laiath/tasks/t/notes.md", content="x")
        self.assertEqual((code, d), (0, None))

    def test_bash_gap_record_allowed(self):
        code, d = self._run("Bash", command="python3 .laiath/scripts/gap_record.py add --task t")
        self.assertEqual((code, d), (0, None))

    def test_bad_payload_fails_open(self):
        code, d = run_main(self.mod, {"tool_name": "Write", "tool_input": "oops"}, env=self.env)
        self.assertEqual((code, d), (0, None))


if __name__ == "__main__":
    unittest.main()
