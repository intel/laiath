# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for `task.py add-context --mode inline|read` and `validate` of the mode field."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".laiath" / "scripts"


def _git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "feat/x")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    shutil.copytree(SCRIPTS, tmp_path / ".laiath" / "scripts",
                    ignore=shutil.ignore_patterns("tests", "__pycache__"))
    (tmp_path / ".laiath" / "tasks" / "t1").mkdir(parents=True)
    (tmp_path / "skill.md").write_text("body\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def _task(repo, *args):
    return subprocess.run(
        [sys.executable, str(repo / ".laiath/scripts/task.py"), *args],
        cwd=repo, capture_output=True, text=True)


def _entries(repo):
    f = repo / ".laiath" / "tasks" / "t1" / "check.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_default_has_no_mode_field(repo):
    r = _task(repo, "add-context", ".laiath/tasks/t1", "check", "skill.md", "why")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _entries(repo) == [{"file": "skill.md", "reason": "why"}]


def test_read_mode_written(repo):
    r = _task(repo, "add-context", ".laiath/tasks/t1", "check", "skill.md", "why", "--mode", "read")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _entries(repo) == [{"file": "skill.md", "reason": "why", "mode": "read"}]


def test_bad_mode_rejected_by_add_context(repo):
    r = _task(repo, "add-context", ".laiath/tasks/t1", "check", "skill.md", "why", "--mode", "bogus")
    assert r.returncode != 0


def test_validate_rejects_missing_read_path(repo):
    f = repo / ".laiath" / "tasks" / "t1" / "check.jsonl"
    f.write_text(json.dumps({"file": "gone.md", "reason": "r", "mode": "read"}) + "\n", encoding="utf-8")
    r = _task(repo, "validate", ".laiath/tasks/t1")
    assert r.returncode != 0
    assert "gone.md" in r.stdout


def test_validate_rejects_unknown_mode(repo):
    f = repo / ".laiath" / "tasks" / "t1" / "check.jsonl"
    f.write_text(json.dumps({"file": "skill.md", "reason": "r", "mode": "bogus"}) + "\n", encoding="utf-8")
    r = _task(repo, "validate", ".laiath/tasks/t1")
    assert r.returncode != 0
    assert "Unknown mode" in r.stdout


def test_validate_accepts_good_read_entry(repo):
    f = repo / ".laiath" / "tasks" / "t1" / "check.jsonl"
    f.write_text(json.dumps({"file": "skill.md", "reason": "r", "mode": "read"}) + "\n", encoding="utf-8")
    r = _task(repo, "validate", ".laiath/tasks/t1")
    assert r.returncode == 0, r.stdout


def test_add_context_rejects_absolute_path(repo):
    outside = repo.parent / "outside.md"
    outside.write_text("x\n", encoding="utf-8")
    r = _task(repo, "add-context", ".laiath/tasks/t1", "check", str(outside), "why", "--mode", "read")
    assert r.returncode != 0
    assert not (repo / ".laiath" / "tasks" / "t1" / "check.jsonl").exists()


def test_add_context_rejects_dotdot_path(repo):
    (repo.parent / "outside2.md").write_text("x\n", encoding="utf-8")
    r = _task(repo, "add-context", ".laiath/tasks/t1", "check", "../outside2.md", "why")
    assert r.returncode != 0
    assert not (repo / ".laiath" / "tasks" / "t1" / "check.jsonl").exists()


def test_validate_rejects_outside_path(repo):
    (repo.parent / "outside3.md").write_text("x\n", encoding="utf-8")
    f = repo / ".laiath" / "tasks" / "t1" / "check.jsonl"
    f.write_text(json.dumps({"file": "../outside3.md", "reason": "r", "mode": "read"}) + "\n", encoding="utf-8")
    r = _task(repo, "validate", ".laiath/tasks/t1")
    assert r.returncode != 0
    assert "outside" in r.stdout.lower()


@pytest.mark.parametrize("name", ["finish", "research", "plan", "red-team"])
def test_validate_covers_all_hook_list_files(repo, name):
    f = repo / ".laiath" / "tasks" / "t1" / f"{name}.jsonl"
    f.write_text(json.dumps({"file": "gone.md", "reason": "r", "mode": "read"}) + "\n", encoding="utf-8")
    r = _task(repo, "validate", ".laiath/tasks/t1")
    assert r.returncode != 0
    assert "gone.md" in r.stdout


def test_tmp_path_under_run_root(tmp_path):
    run_root = (REPO / ".laiath" / "tmp" / "run").resolve()
    assert run_root in tmp_path.resolve().parents


def test_add_context_allow_scratch(repo, tmp_path):
    # Neither `add-context --allow-scratch` nor `validate` reads or stats a sanctioned scratch path
    # (task_cmds.py:255, :294), so the test names a path under the `.laiath/tmp/` scratch root without writing a real file there.
    scratch_file = f".laiath/tmp/scratch_test_{tmp_path.name}.txt"
    r = _task(repo, "add-context", ".laiath/tasks/t1", "research", scratch_file, "paper", "--mode", "read", "--allow-scratch")
    assert r.returncode == 0
    r_val = _task(repo, "validate", ".laiath/tasks/t1")
    assert r_val.returncode == 0


def test_env_scratch_root_is_scratch(repo, tmp_path, monkeypatch):
    root = tmp_path / "extra_scratch"
    root.mkdir()
    target = str(root / "note.txt")
    monkeypatch.syspath_prepend(str(repo / ".laiath" / "scripts"))
    monkeypatch.chdir(repo)
    import task_cmds
    monkeypatch.delenv("LAIATH_SCRATCH_ROOTS", raising=False)
    assert not task_cmds._is_scratch(target)
    monkeypatch.setenv("LAIATH_SCRATCH_ROOTS", str(root))
    assert task_cmds._is_scratch(target)


def test_validate_rejects_unflagged_scratch_path(repo):
    f = repo / ".laiath" / "tasks" / "t1" / "check.jsonl"
    f.write_text(json.dumps({"file": "/tmp/protex_unflagged.txt", "reason": "r"}) + "\n", encoding="utf-8")
    r = _task(repo, "validate", ".laiath/tasks/t1")
    assert r.returncode != 0
    assert "outside" in r.stdout.lower()


def test_init_context_is_noop_and_add_context_still_writes(repo):
    r = _task(repo, "init-context", ".laiath/tasks/t1", "backend")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "no-op" in r.stdout
    assert not list((repo / ".laiath" / "tasks" / "t1").glob("*.jsonl"))
    r = _task(repo, "add-context", ".laiath/tasks/t1", "check", "skill.md", "why")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _entries(repo) == [{"file": "skill.md", "reason": "why"}]
