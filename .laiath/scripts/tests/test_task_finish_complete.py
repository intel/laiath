# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`task.py finish --complete [dir]` (R6-R7): gated on open subtasks items, marks completed, clears the pointer."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".laiath" / "scripts"
NAME = "12-01-demo"


def _git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def root(tmp_path, monkeypatch):
    empty = tmp_path / "empty-gitconfig"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LAIATH_HEADLESS_GOAL", raising=False)
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q")
    shutil.copytree(SCRIPTS, r / ".laiath" / "scripts", ignore=shutil.ignore_patterns("tests", "__pycache__"))
    d = r / ".laiath" / "tasks" / NAME
    d.mkdir(parents=True)
    (d / "task.json").write_text(json.dumps(dict(id=NAME, name=NAME, status="in_progress", commit="", createdTs="2026-01-01T00:00:00Z",
                                                 parent=None, children=[])), encoding="utf-8")
    (d / "prd.md").write_text("x", encoding="utf-8")
    _git(r, "add", "-A")
    _git(r, "-c", "user.name=seed", "-c", "user.email=seed@example.invalid", "commit", "-q", "-m", "init")
    return r


def _task(root, *args):
    return subprocess.run([sys.executable, str(root / ".laiath/scripts/task.py"), *args],
                          cwd=root, capture_output=True, text=True, encoding="utf-8")


def _status(root):
    return json.loads((root / ".laiath/tasks" / NAME / "task.json").read_text(encoding="utf-8"))


def _ledger(root, status):
    (root / ".laiath/tasks" / NAME / "subtasks.json").write_text(
        json.dumps({"items": {"t1": {"status": status}}}), encoding="utf-8")


def test_r6_complete_with_no_open_items_then_archive_without_force(root):
    assert _task(root, "start", f".laiath/tasks/{NAME}").returncode == 0
    _ledger(root, "completed")
    r = _task(root, "finish", "--complete")
    assert r.returncode == 0, r.stderr
    data = _status(root)
    assert data["status"] == "completed" and data["completedAt"]
    assert "No current task" in _task(root, "finish").stdout
    a = _task(root, "archive", NAME, "--no-commit")
    assert a.returncode == 0, a.stderr


def test_r6_complete_refused_with_pending_item(root):
    _ledger(root, "pending")
    r = _task(root, "finish", "--complete", NAME)
    assert r.returncode == 1
    assert "t1" in r.stderr
    assert _status(root)["status"] == "in_progress"


def test_r6_complete_with_no_ledger_succeeds(root):
    r = _task(root, "finish", "--complete", NAME)
    assert r.returncode == 0, r.stderr
    assert _status(root)["status"] == "completed"


def test_r6_plain_finish_unchanged(root):
    assert _task(root, "start", f".laiath/tasks/{NAME}").returncode == 0
    r = _task(root, "finish")
    assert r.returncode == 0 and "Cleared current task" in r.stdout
    assert _status(root)["status"] == "in_progress"


def test_r7_create_refusal_names_finish_complete(root):
    assert _task(root, "start", f".laiath/tasks/{NAME}").returncode == 0
    r = _task(root, "create", "T", "--assignee", "dev")
    assert r.returncode == 2
    assert "task.py finish" in r.stderr
    # the sibling/cap texts carry _FINISH_NEXT
    import importlib.util
    spec = importlib.util.spec_from_file_location("tc", root / ".laiath/scripts/task_cmds.py")
    sys.path.insert(0, str(root / ".laiath/scripts"))
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    assert "finish --complete <dir>" in mod._close_destroy_text({}, root, root)
