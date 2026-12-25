# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""worktree_create records `base_commit` of the new worktree HEAD into the task, and tolerates a failing recorder."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent
ROOT = SCRIPTS.parent.parent
sys.path.insert(0, str(SCRIPTS))

import laiath_tmp  # noqa: E402


def _git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout.strip()


def _setup(tmp: Path, task_py_body: str):
    repo = tmp / "repo"
    (repo / ".laiath" / "scripts").mkdir(parents=True)
    (repo / ".laiath" / "tasks" / "tk").mkdir(parents=True)
    (repo / ".laiath" / "tasks" / "tk" / "task.json").write_text(json.dumps({"meta": {}}), encoding="utf-8")
    (repo / ".laiath" / "scripts" / "worktree_create.py").write_text(
        (SCRIPTS / "worktree_create.py").read_text(encoding="utf-8"), encoding="utf-8")
    (repo / ".laiath" / "scripts" / "task.py").write_text(task_py_body, encoding="utf-8")
    (repo / ".gitignore").write_text(".laiath/tasks/\n.laiath/tmp/\n", encoding="utf-8")
    for k, v in (("user.email", "t@t"), ("user.name", "t"), ("commit.gpgsign", "false")):
        _git_cfg(repo, k, v)
    return repo


def _git_cfg(repo, k, v):
    if not (repo / ".git").exists():
        subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    _git(repo, "config", k, v)


def _run(repo: Path):
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    return subprocess.run(
        [sys.executable, str(repo / ".laiath" / "scripts" / "worktree_create.py"), "slug1", "--task", "tk",
         "--base", "origin/main", "--primary", str(repo)], capture_output=True, text=True, cwd=repo)


def test_base_commit_recorded():
    with tempfile.TemporaryDirectory(dir=laiath_tmp.base()) as d:
        body = ("import sys, pathlib\n"
                "pathlib.Path(sys.argv[2]).joinpath('base.txt').write_text(sys.argv[3])\n")
        repo = _setup(Path(d), body)
        r = _run(repo)
        assert r.returncode == 0, r.stderr
        sha = _git(repo, "rev-parse", "main")
        assert f"recorded base_commit {sha[:8]}" in r.stdout
        assert (repo / ".laiath" / "tasks" / "tk" / "base.txt").read_text() == sha


def test_recorder_failure_tolerated():
    with tempfile.TemporaryDirectory(dir=laiath_tmp.base()) as d:
        repo = _setup(Path(d), "import sys\nsys.exit(3)\n")
        r = _run(repo)
        assert r.returncode == 0, r.stderr
        assert "warning: set-base-commit failed" in r.stdout
        assert "recorded base_commit" not in r.stdout
