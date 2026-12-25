# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`task.py start` prints the Task Force reminder only for research-only tasks
(`meta.workflow == "research"`), not for every task without `dev_type`."""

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
MARKER = "Launch Task Force"


def _git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def _make_repo(root):
    _git(root, "init", "-q", "-b", "feat/x")
    _git(root, "config", "user.email", "t@t")
    _git(root, "config", "user.name", "t")
    shutil.copytree(SCRIPTS, root / ".laiath" / "scripts",
                    ignore=shutil.ignore_patterns("tests", "__pycache__"))
    workflow = REPO / ".laiath" / "workflow.md"
    if workflow.is_file():
        shutil.copy2(workflow, root / ".laiath" / "workflow.md")
    (root / ".laiath" / "tasks").mkdir(parents=True, exist_ok=True)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")


def _task_json(root, slug):
    files = list((root / ".laiath" / "tasks").glob(f"*-{slug}/task.json"))
    assert len(files) == 1, files
    return files[0]


def _create(root, slug):
    r = subprocess.run(
        [sys.executable, str(root / ".laiath/scripts/task.py"), "create", "T " + slug,
         "--slug", slug, "--assignee", "t"],
        cwd=root, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return _task_json(root, slug)


def _start(root, task_json):
    return subprocess.run(
        [sys.executable, str(root / ".laiath/scripts/task.py"), "start",
         str(task_json.parent.relative_to(root))],
        cwd=root, capture_output=True, text=True, encoding="utf-8")


def _set_meta(task_json, workflow):
    data = json.loads(task_json.read_text(encoding="utf-8"))
    data.pop("dev_type", None)
    meta = dict(data.get("meta") or {})
    meta.pop("workflow", None)
    if workflow:
        meta["workflow"] = workflow
    data["meta"] = meta
    task_json.write_text(json.dumps(data, indent=2), encoding="utf-8")


class TaskStartTaskForce(unittest.TestCase):
    def test_reminder_only_for_research_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_repo(root)
            a = _create(root, "a")
            b = _create(root, "b")
            _set_meta(a, "research")
            _set_meta(b, None)
            ra = _start(root, a)
            self.assertEqual(ra.returncode, 0, ra.stderr)
            self.assertIn(MARKER, ra.stdout)
            rb = _start(root, b)
            self.assertEqual(rb.returncode, 0, rb.stderr)
            self.assertNotIn(MARKER, rb.stdout)


if __name__ == "__main__":
    unittest.main()
