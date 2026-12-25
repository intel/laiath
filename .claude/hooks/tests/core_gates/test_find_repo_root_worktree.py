# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""find_repo_root in six hooks must treat a `.git` FILE (git worktree) as the repo root.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_find_repo_root_worktree.py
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

from _hookharness import load_hook  # noqa: E402

NAMES = (
    "audit-loop-enforcer.py",
    "kernel-routing-gate.py",
    "post-merge-followup-check.py",
    "post-step-done-audit-reminder.py",
    "post-task-done-audit-reminder.py",
    "pre-push-harness-check.py",
)


class FindRepoRootWorktreeTests(unittest.TestCase):
    def test_git_file_is_repo_root(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
            outer = os.path.join(td, "primary")
            os.makedirs(os.path.join(outer, ".git"))
            wt = os.path.join(outer, "wt")
            sub = os.path.join(wt, "a", "b")
            os.makedirs(sub)
            with open(os.path.join(wt, ".git"), "w", encoding="utf-8") as fh:
                fh.write("gitdir: /x/.git/worktrees/wt\n")
            for name in NAMES:
                with self.subTest(hook=name):
                    # HOOK-CHANGE-TRIAGE 2026-12-22 task-isolation worktree: verdict: ADDED (new test; hook was HOOK-WRONG: isdir on .git)
                    self.assertEqual(load_hook(name).find_repo_root(sub), wt)


if __name__ == "__main__":
    unittest.main()
