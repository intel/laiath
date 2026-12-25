# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`task.py create` writes a `prd.md` stub; `task.py start` prints the reference-repo status hint."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".laiath" / "scripts"
HINT = "ref_repos.py status"


def _git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def _make_repo(root):
    _git(root, "init", "-q", "-b", "feat/x")
    _git(root, "config", "user.email", "t@t")
    _git(root, "config", "user.name", "t")
    shutil.copytree(SCRIPTS, root / ".laiath" / "scripts",
                    ignore=shutil.ignore_patterns("tests", "__pycache__"))
    (root / ".laiath" / "tasks").mkdir(parents=True, exist_ok=True)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")


def _task(root, *extra, slug="a"):
    r = subprocess.run(
        [sys.executable, str(root / ".laiath/scripts/task.py"), "create", "Add the thing",
         "--slug", slug, "--assignee", "t", *extra],
        cwd=root, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return root / r.stdout.strip().splitlines()[-1].strip(), r


def _start(root, task_dir):
    return subprocess.run(
        [sys.executable, str(root / ".laiath/scripts/task.py"), "start", str(task_dir.relative_to(root))],
        cwd=root, capture_output=True, text=True, encoding="utf-8")


class TaskCreateStub(unittest.TestCase):
    def test_create_lists_a_prd_stub_with_the_request_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_repo(root)
            task_dir, r = _task(root, "--description", "make it work on the new box")
            prd = task_dir / "prd.md"
            self.assertTrue(prd.is_file(), sorted(p.name for p in task_dir.iterdir()))
            text = prd.read_text(encoding="utf-8")
            self.assertEqual(text.splitlines()[0], "# Add the thing")
            for sec in ("## Request (verbatim)", "## Goal", "## Not decided"):
                self.assertIn(sec, text)
            self.assertIn("make it work on the new box", text)
            # the stub is listed on stderr and the task path stays the last stdout line
            self.assertIn("prd.md", r.stderr)
            self.assertTrue(r.stdout.strip().splitlines()[-1].endswith(task_dir.name))

    def test_create_does_not_overwrite_an_existing_prd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_repo(root)
            task_dir, _ = _task(root)
            (task_dir / "prd.md").write_text("# kept\n", encoding="utf-8")
            _task(root)  # same slug again: the task directory already exists
            self.assertEqual((task_dir / "prd.md").read_text(encoding="utf-8"), "# kept\n")


class TaskStartRegistryHint(unittest.TestCase):
    def test_start_prints_registry_status_hint_when_registry_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_repo(root)
            self.assertFalse((root / ".laiath" / "reference-repos.json").exists())
            task_dir, _ = _task(root)
            r = _start(root, task_dir)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(HINT, r.stdout)
            self.assertIn("registry", r.stdout.lower())

    def test_start_hint_says_an_empty_repos_list_is_valid(self):                        # I-18 / R1-A-12b
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_repo(root)
            task_dir, _ = _task(root)
            r = _start(root, task_dir)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("empty", r.stdout)
            self.assertIn("ref_research: skipped", r.stdout)

    def test_start_prints_the_hint_when_the_registry_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_repo(root)
            (root / ".laiath" / "reference-repos.json").write_text(
                json.dumps({"schema": "laiath.reference-repos/v1", "repos": []}), encoding="utf-8")
            task_dir, _ = _task(root)
            r = _start(root, task_dir)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(HINT, r.stdout)


class TaskStartWorktreeHint(unittest.TestCase):
    def test_start_prints_the_worktree_command_with_slug_and_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_repo(root)
            task_dir, _ = _task(root, slug="thing")
            r = _start(root, task_dir)
            self.assertEqual(r.returncode, 0, r.stderr)
            slug = task_dir.name[6:]
            self.assertIn(f"worktree_create.py {slug} --task {task_dir.name}", r.stdout)

    def test_start_prints_no_worktree_line_when_meta_worktree_is_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_repo(root)
            task_dir, _ = _task(root)
            tj = task_dir / "task.json"
            d = json.loads(tj.read_text(encoding="utf-8"))
            d.setdefault("meta", {})["worktree"] = ".laiath/tmp/worktrees/x"
            tj.write_text(json.dumps(d), encoding="utf-8")
            r = _start(root, task_dir)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("worktree_create.py", r.stdout)

    def test_start_prints_no_worktree_line_for_a_research_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_repo(root)
            task_dir, _ = _task(root, "--workflow", "research")
            r = _start(root, task_dir)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("worktree_create.py", r.stdout)

    def test_create_stdout_is_exactly_the_task_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_repo(root)
            task_dir, r = _task(root)
            self.assertEqual(r.stdout.strip(), str(task_dir.relative_to(root)))


class TaskClassifyPrompt(unittest.TestCase):
    def test_create_prints_prompt_on_stderr_and_seeds_empty_dod(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_repo(root)
            task_dir, r = _task(root)
            self.assertIn("Classify the request", r.stderr)
            self.assertNotIn("Classify the request", r.stdout)
            self.assertEqual(r.stdout.strip(), str(task_dir.relative_to(root)))
            self.assertIn("## Definition of done", (task_dir / "prd.md").read_text(encoding="utf-8"))

    def test_start_prompt_only_while_dod_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_repo(root)
            task_dir, _ = _task(root)
            self.assertIn("Classify the request", _start(root, task_dir).stdout)
            prd = task_dir / "prd.md"
            text = prd.read_text(encoding="utf-8").replace(
                "## Definition of done\n", "## Definition of done\n\nThe hook denies X and the doc agrees.\n", 1)
            prd.write_text(text, encoding="utf-8")
            self.assertNotIn("Classify the request", _start(root, task_dir).stdout)

    def test_start_prints_no_prompt_for_a_research_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_repo(root)
            task_dir, _ = _task(root, "--workflow", "research")
            self.assertNotIn("Classify the request", _start(root, task_dir).stdout)


if __name__ == "__main__":
    unittest.main()
