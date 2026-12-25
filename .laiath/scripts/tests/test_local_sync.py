# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for .laiath/scripts/local_sync.py (plan.md D3, RT-1, DA-6, DA-11). A temp git repo stands in for the
trusted root (local_sync.ROOT patched); the baseline_worktree.py call is a runner stub doing
`git worktree add --detach`. No network, no GPU."""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))
import local_sync  # noqa: E402

TASK_REL = ".laiath/tasks/t"


def git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "repo"
        self.root.mkdir()
        git(self.root, "init", "-q", "-b", "main")
        git(self.root, "config", "user.email", "t@t")
        git(self.root, "config", "user.name", "t")
        (self.root / "a.txt").write_text("one")
        git(self.root, "add", "a.txt")
        git(self.root, "commit", "-qm", "c1")
        self.base = git(self.root, "rev-parse", "HEAD")
        (self.root / "a.txt").write_text("two")
        git(self.root, "commit", "-qam", "c2")
        self.head = git(self.root, "rev-parse", "HEAD")
        self.task = self.root / ".laiath" / "tasks" / "t"
        self.task.mkdir(parents=True)
        self.write_intake(self.head, str(self.root))
        self.wts = []
        p = mock.patch.object(local_sync, "ROOT", self.root)
        p.start()
        self.addCleanup(p.stop)
        self.env = {"LAIATH_SYNC_COMMIT": self.head, "LAIATH_CASE_CMD": "echo hi",
                    "LAIATH_TASK_DIR": TASK_REL, "NO_PROXY": "127.0.0.1,localhost,::1"}

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except OSError:
            pass

    def write_intake(self, head, worktree):
        (self.task / "pr-intake.json").write_text(json.dumps({"head_sha": head, "worktree": worktree}))

    def runner(self, cmd, cwd=None):
        """Real git; the baseline_worktree.py call becomes `git worktree add --detach` in the temp repo."""
        if len(cmd) > 1 and str(cmd[1]).endswith("baseline_worktree.py"):
            sha = cmd[cmd.index("--base") + 1]
            wt = Path(self.tmp.name) / f"wt-{sha[:8]}"
            if not wt.exists():
                subprocess.run(["git", "worktree", "add", "--detach", str(wt), sha], cwd=self.root,
                               capture_output=True, text=True, check=True)
            return 0, f"BASELINE_WORKTREE={wt}\nBASELINE_SHA={sha}\n", ""
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
        return p.returncode, p.stdout, p.stderr

    def call(self, env=None):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = local_sync.main(env=env or self.env, runner=self.runner)
        return rc, out.getvalue(), err.getvalue()


class LocalSyncTests(Base):
    def test_base_and_head_trees_differ(self):
        rc, out, err = self.call()
        self.assertEqual(rc, 0, err)
        self.assertIn(f"SYNCED {self.head}", out)
        self.assertEqual((Path(self.root) / "a.txt").read_text(), "two")
        env = dict(self.env, LAIATH_SYNC_COMMIT=self.base)
        rc2, out2, err2 = self.call(env)
        self.assertEqual(rc2, 0, err2)
        self.assertIn(f"SYNCED {self.base}", out2)
        base_tree = out2.splitlines()[1].split("'")[1]
        head_tree = out.splitlines()[1].split("'")[1]
        self.assertNotEqual(base_tree, head_tree)
        self.assertEqual((Path(base_tree) / "a.txt").read_text(), "one")
        # LAIATH_SYNC_TREE=base at the head sha also takes a baseline tree, not the intake worktree
        rc3, out3, err3 = self.call(dict(self.env, LAIATH_SYNC_TREE="base"))
        self.assertEqual(rc3, 0, err3)
        self.assertNotEqual(out3.splitlines()[1].split("'")[1], head_tree)

    def test_dirty_tree_no_synced(self):
        (self.root / "a.txt").write_text("dirty")
        rc, out, err = self.call()
        self.assertEqual(rc, 1)
        self.assertNotIn("SYNCED", out)
        self.assertIn("tree-dirty", err)

    def test_exec_line(self):
        rc, out, err = self.call()
        self.assertEqual(rc, 0, err)
        lines = out.splitlines()
        self.assertEqual(lines[0], f"SYNCED {self.head}")
        self.assertEqual(lines[1], f"EXEC cd '{self.root.as_posix()}' && echo hi")

    def test_head_mismatch_exit1(self):
        self.write_intake(self.base, str(self.root))  # intake says head=base, so the worktree path is the repo
        rc, out, err = self.call(dict(self.env, LAIATH_SYNC_COMMIT=self.base, LAIATH_SYNC_TREE=""))
        self.assertEqual(rc, 1)
        self.assertNotIn("SYNCED", out)
        self.assertIn("head-mismatch", err)

    def test_task_dir_empty_refused(self):
        for bad in ("", str(self.root / ".laiath" / "tasks" / "t")):
            rc, out, err = self.call(dict(self.env, LAIATH_TASK_DIR=bad))
            self.assertEqual(rc, 1, bad)
            self.assertIn("task-dir-empty", err)
            self.assertNotIn("SYNCED", out)
        (self.task / "pr-intake.json").unlink()
        rc, out, err = self.call()
        self.assertEqual(rc, 1)
        self.assertIn("intake-missing", err)
        self.assertNotIn("SYNCED", out)


if __name__ == "__main__":
    unittest.main()
