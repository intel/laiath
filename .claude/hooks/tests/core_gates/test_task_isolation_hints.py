#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Task-isolation hints: `context_load.py headings --brief`, the worktree NEXT hint of
`task.py create|start`, and the narrowed sibling guard of the create refusal.

Run with:
    python3 .claude/hooks/tests/core_gates/test_task_isolation_hints.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_task_isolation_hints.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import REPO_ROOT  # noqa: E402

SCRIPTS = os.path.join(REPO_ROOT, ".laiath", "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import task_cmds  # noqa: E402


class HeadingsBrief(unittest.TestCase):
    def test_brief_lists_non_startup_headings_within_budget(self):
        r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "context_load.py"), "headings", "--brief"],
                           capture_output=True, text=True, encoding="utf-8", cwd=REPO_ROOT)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout.strip()
        self.assertTrue(out)
        self.assertLessEqual(len(out), 600)
        names = [n.strip() for n in out.split(";")]
        self.assertNotIn("Rule 1", names)
        self.assertNotIn("Workflow Overview", names)
        self.assertIn("Lite Tasks", out)

    def test_no_type_renders_over_slice_budget_or_quick_start(self):
        data = json.loads(Path(REPO_ROOT, ".laiath", "context-types.json").read_text(encoding="utf-8"))
        for name, spec in data["types"].items():
            self.assertNotIn("## Quick Start", spec["headings"], name)
            r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "context_load.py"), "render", name],
                               capture_output=True, text=True, encoding="utf-8", cwd=REPO_ROOT)
            self.assertLessEqual(len(r.stdout), 7500, name)


class WorktreeHint(unittest.TestCase):
    def _hint(self, info):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            task_cmds._worktree_hint("12-21-my-task", info)
        return buf.getvalue()

    def test_hint_when_no_worktree(self):
        self.assertIn("NEXT: worktree_create.py my-task", self._hint({"meta": {}}))

    def test_no_hint_when_worktree_recorded(self):
        # positive control: the same call prints the hint without the worktree record
        self.assertEqual(self._hint({"meta": {"worktree": {"path": "/x"}}}), "")
        self.assertNotEqual(self._hint({"meta": {"worktree": {}}}), "")


class SiblingGuard(unittest.TestCase):
    def test_only_session_bound_siblings_count(self):
        with tempfile.TemporaryDirectory(dir=os.path.join(REPO_ROOT, ".laiath", "tmp")
                                         if os.path.isdir(os.path.join(REPO_ROOT, ".laiath", "tmp")) else None) as d:
            folder = Path(d) / "12-21-sib"
            folder.mkdir()
            (folder / "session-log.jsonl").write_text(json.dumps({"sid": "sid-mine"}) + "\n", encoding="utf-8")
            old = {k: os.environ.pop(k, None) for k in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")}
            try:
                os.environ["LAIATH_SESSION_ID"] = "sid-mine"
                self.assertTrue(task_cmds._bound_by_session(Path(d), folder))
                os.environ["LAIATH_SESSION_ID"] = "sid-other"   # mutated input: another session
                self.assertFalse(task_cmds._bound_by_session(Path(d), folder))
            finally:
                os.environ.pop("LAIATH_SESSION_ID", None)
                for k, v in old.items():
                    if v is not None:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
