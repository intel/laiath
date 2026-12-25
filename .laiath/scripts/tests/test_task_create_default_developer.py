# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`task.py create` and `task.py list --mine` use the git-config default developer when no .developer file exists."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".laiath" / "scripts"
NO_DEVELOPER = "Error: No developer set. Run init_developer.py first or use --assignee"


def _git(cwd, *a):
    subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True)


@pytest.fixture
def clean_env(tmp_path, monkeypatch):
    """No global git identity and no login name in the environment; returns a repo with no .developer file."""
    empty = tmp_path / "empty-gitconfig"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("HOME", str(tmp_path))
    for var in ("USER", "USERNAME", "LOGNAME"):
        monkeypatch.delenv(var, raising=False)
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    shutil.copytree(SCRIPTS, root / ".laiath" / "scripts", ignore=shutil.ignore_patterns("tests", "__pycache__"))
    (root / ".laiath" / "tasks").mkdir(parents=True, exist_ok=True)
    _git(root, "add", "-A")
    _git(root, "-c", "user.name=seed", "-c", "user.email=seed@example.invalid", "commit", "-q", "-m", "init")
    assert not (root / ".laiath" / ".developer").exists()
    return root


def _task(root, *args):
    return subprocess.run([sys.executable, str(root / ".laiath/scripts/task.py"), *args], cwd=root,
                          capture_output=True, text=True, encoding="utf-8")


def _assignee(root, out):
    return json.loads((root / out.strip().splitlines()[-1].strip() / "task.json").read_text(encoding="utf-8"))["assignee"]


def test_create_uses_the_git_default_developer(clean_env):
    _git(clean_env, "config", "user.name", "Ada Lovelace")
    r = _task(clean_env, "create", "Add the thing", "--slug", "a")
    assert r.returncode == 0, r.stderr
    assert _assignee(clean_env, r.stdout) == "Ada Lovelace"


def test_create_uses_the_login_name_when_git_has_none(clean_env, monkeypatch):
    monkeypatch.setenv("USER", "builder")
    r = _task(clean_env, "create", "Add the thing", "--slug", "a")
    assert r.returncode == 0, r.stderr
    assert _assignee(clean_env, r.stdout) == "builder"


def test_create_fails_with_the_same_message_when_no_name_exists(clean_env):
    r = _task(clean_env, "create", "Add the thing", "--slug", "a")
    assert r.returncode == 1
    assert NO_DEVELOPER in r.stderr
    assert not list((clean_env / ".laiath" / "tasks").iterdir())


def test_stored_developer_wins_over_the_default(clean_env):
    _git(clean_env, "config", "user.name", "Ada Lovelace")
    (clean_env / ".laiath" / ".developer").write_text("name=stored\n", encoding="utf-8")
    r = _task(clean_env, "create", "Add the thing", "--slug", "a")
    assert r.returncode == 0, r.stderr
    assert _assignee(clean_env, r.stdout) == "stored"


def test_list_mine_uses_the_default_developer(clean_env):
    _git(clean_env, "config", "user.name", "Ada Lovelace")
    assert _task(clean_env, "create", "Add the thing", "--slug", "a").returncode == 0
    r = _task(clean_env, "list", "--mine")
    assert r.returncode == 0, r.stderr
    assert "My tasks (assignee: Ada Lovelace)" in r.stdout
    assert "a" in r.stdout
