#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The step gate resolves the claim set from the session-bound task first: a foreign `tasks/<name>/` path cited in the prompt
(for example an archived task) no longer decides the claim set when a session pointer exists. Without a session pointer the
cited paths decide, as before.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_step_task_resolution.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_step as SG  # noqa: E402,F401
from test_ca2_step_gate import AT, Base, DENY_KIND  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402

CID = "c" + "1"  # the claim_id stamp format c<n>, built so the id is not a bare task-local reference
PROMPT = f"claim_ids: {CID}\nsee tasks/archive-old/notes.md for background"


class TestSessionTaskFirst(Base):
    def setUp(self):
        super().setUp()
        for k in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID"):   # the pointer is the legacy `.current-task` file, whatever session runs the test
            saved = os.environ.pop(k, None)
            if saved is not None:
                self.addCleanup(os.environ.__setitem__, k, saved)

    def _led(self):
        led = Led()
        led.passed("c1", AT, downstream="implement")
        return led

    def _setup(self):
        self.yaml(f"text of {CID}", task="cur", name="plan-01.yaml")            # the session task: has a plan claim file
        # the foreign task: a claims dir with an empty plan file (would deny when it decides the set)
        self.yaml(task="archive-old", name="plan-01.yaml")

    def _point(self, task):
        self.write(os.path.join(".laiath", ".current-task"), task + "\n")

    def test_foreign_cited_path_ignored_with_session_pointer(self):
        self._setup()
        self._point("tasks/cur")
        self.assertAllow(self._led(), PROMPT)

    def test_without_session_pointer_cited_path_decides(self):
        """Positive control: the same prompt with no pointer still reads the cited task and denies."""
        self._setup()
        res, _ = self.gate(self._led(), PROMPT)
        self.assertEqual((res["decision"], res["kind"]), ("deny", DENY_KIND), res)
        self.assertIn("archive-old", res["text"])

    def test_wp_brief_task_still_read_with_session_pointer(self):
        self._setup()
        self._point("tasks/cur")
        self.yaml(task="other", name="plan-01.yaml")
        brief = self.brief("# one\n## Claims\nc1\n", task="other")
        res, _ = self.gate(self._led(), f"WP-BRIEF: {brief}\nsee tasks/archive-old/x.md")
        self.assertEqual((res["decision"], res["kind"]), ("deny", DENY_KIND), res)
        self.assertIn("tasks/other/claims/plan-01.yaml", res["text"])
        self.assertNotIn("archive-old", res["text"])


if __name__ == "__main__":
    unittest.main()
