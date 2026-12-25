#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
.harness/scripts/check_index.py must find the repository root from inside a
git worktree, where `.git` is a file (a `gitdir:` pointer), not a directory.

The worktree sits inside the hub checkout (as `.worktrees/<id>` does in
the hub repo), so the root search climbs through the hub. The hub of each case lacks `.harness/INDEX.md`; only the worktree's branch
carries it, so a root search that skips the worktree and climbs to the hub fails
with "INDEX.md missing".

Run with:
    python3 .claude/hooks/tests/laiath_scripts/test_check_index_worktree_root.py -v
    python3 .claude/hooks/tests/run_tests.py --file laiath_scripts/test_check_index_worktree_root.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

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

SCRIPT = os.path.join(REPO_ROOT, ".harness", "scripts", "check_index.py")

GIT_ENV = {
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid",
}


def git(cwd: Path, *args: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_ENV)
    subprocess.run(["git", "-C", str(cwd), *args], check=True, env=env,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def run_check(cwd: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run([sys.executable, SCRIPT], cwd=str(cwd), env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True)


class CheckIndexRepoRootTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.hub = Path(self._tmp.name).resolve() / "hub"
        self.hub.mkdir()
        git(self.hub, "init", "-q", "-b", "main")
        (self.hub / "README.md").write_text("hub without a skill index\n")
        git(self.hub, "add", "README.md")
        git(self.hub, "commit", "-q", "-m", "hub")

    def _add_index_files(self, root: Path) -> None:
        (root / ".harness").mkdir(parents=True)
        (root / ".harness" / "INDEX.md").write_text("# index\n")
        (root / ".harness" / "INDEX-kernel.md").write_text("# kernel index\n")

    def test_git_worktree_root_is_found(self) -> None:
        git(self.hub, "checkout", "-q", "-b", "idx")
        self._add_index_files(self.hub)
        git(self.hub, "add", ".harness")
        git(self.hub, "commit", "-q", "-m", "index files")
        git(self.hub, "checkout", "-q", "main")
        wt = self.hub / ".worktrees" / "wt"
        git(self.hub, "worktree", "add", "-q", str(wt), "idx")
        self.assertTrue((wt / ".git").is_file(), "worktree .git must be a file")
        self.assertFalse((self.hub / ".harness").exists(), "hub must lack the index")
        res = run_check(wt)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("[OK]", res.stdout)

    def test_plain_repo_root_is_still_found(self) -> None:
        self._add_index_files(self.hub)
        sub = self.hub / "sub" / "dir"
        sub.mkdir(parents=True)
        res = run_check(sub)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("[OK]", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
