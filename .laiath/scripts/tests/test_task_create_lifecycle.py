# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`task.py create` lifecycle rules R1-R4: date-prefix slug, open current task, committed open siblings, open-task cap."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".laiath" / "scripts"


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
    for var in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "me")
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q")
    shutil.copytree(SCRIPTS, r / ".laiath" / "scripts", ignore=shutil.ignore_patterns("tests", "__pycache__"))
    (r / ".laiath" / "tasks").mkdir(parents=True, exist_ok=True)
    _git(r, "add", "-A")
    _git(r, "-c", "user.name=seed", "-c", "user.email=seed@example.invalid", "commit", "-q", "-m", "init")
    return r


def _create(root, *args):
    return subprocess.run([sys.executable, str(root / ".laiath/scripts/task.py"), "create", "T", "--assignee", "dev", *args],
                          cwd=root, capture_output=True, text=True, encoding="utf-8")


def _task_dirs(root):
    # `ensure_tasks_dir` always creates the `archive/` container; it is not a task directory.
    return sorted(p.name for p in (root / ".laiath" / "tasks").iterdir() if p.name != "archive")


def _sibling(root, name, status="in_progress", commit="", created="2026-01-01T00:00:00Z", parent=None, sid="me"):
    d = root / ".laiath" / "tasks" / name
    d.mkdir(parents=True)
    (d / "task.json").write_text(json.dumps(dict(id=name, name=name, status=status, commit=commit, createdTs=created,
                                                parent=parent, children=[])), encoding="utf-8")
    (d / "prd.md").write_text("x", encoding="utf-8")
    if sid:  # the session that bound the task (a row of its session log)
        (d / "session-log.jsonl").write_text(json.dumps(dict(sid=sid, at="2026-01-01T00:00:00Z")) + "\n", encoding="utf-8")
    return d


def _age(d, secs_ago):
    t = time.time() - secs_ago
    for p in [d, *d.rglob("*")]:
        os.utime(p, (t, t))


def _head_time(root):
    return float(_git(root, "log", "-1", "--format=%ct"))


def test_r1_date_prefix_slug_refused_even_with_force(root):
    assert _create(root, "--slug", "12-08-x").returncode == 2
    assert _create(root, "--slug", "12-08-x", "--force").returncode == 2
    assert _task_dirs(root) == []
    assert _create(root, "--slug", "x").returncode == 0


def _point(root, name):
    sessions = root / ".laiath" / ".sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    (sessions / "me.task").write_text(f".laiath/tasks/{name}", encoding="utf-8")


def test_r2_open_current_task_needs_parent(root):
    _sibling(root, "cur")
    _point(root, "cur")
    r = _create(root, "--slug", "a")
    assert r.returncode == 2 and "--parent" in r.stderr
    assert _task_dirs(root) == ["cur"]


def test_r2_parent_force_and_completed_current(root):
    _sibling(root, "cur")
    _point(root, "cur")
    r = _create(root, "--slug", "a", "--parent", "cur")
    assert r.returncode == 0, r.stderr
    assert "children" in json.loads((root / ".laiath/tasks/cur/task.json").read_text(encoding="utf-8"))
    assert len(json.loads((root / ".laiath/tasks/cur/task.json").read_text(encoding="utf-8"))["children"]) == 1
    assert _create(root, "--slug", "b", "--force").returncode == 0
    done = _sibling(root, "old", status="completed")
    _point(root, done.name)
    assert _create(root, "--slug", "c").returncode == 0


def test_r3_committed_open_sibling_refused(root):
    d = _sibling(root, "sib", commit="0000000")
    _age(d, 3600)
    r = _create(root, "--slug", "a")
    assert r.returncode == 2 and "task.py finish" in r.stderr and "sib" in r.stderr
    assert _task_dirs(root) == ["sib"]
    assert _create(root, "--slug", "a", "--force").returncode == 0


def test_r3_newer_file_or_same_commit_passes(root):
    d = _sibling(root, "sib", commit="0000000")
    _age(d, 3600)
    (d / "new.md").write_text("fresh", encoding="utf-8")
    os.utime(d / "new.md", (_head_time(root) + 100, _head_time(root) + 100))
    assert _create(root, "--slug", "a").returncode == 0
    d2 = _sibling(root, "same", commit=_git(root, "rev-parse", "--short", "HEAD"))
    _age(d2, 3600)
    os.utime(d / "new.md", (0, 0))
    _age(d, 3600)
    shutil.rmtree(d)
    assert _create(root, "--slug", "b").returncode == 0


def test_r4_cap_ignores_tasks_bound_to_other_sessions(root):
    for i in range(9):
        _sibling(root, f"o{i}", created=f"2026-01-0{i + 1}T00:00:00Z", sid="other")
    assert _create(root, "--slug", "a").returncode == 0


def test_cap_refusal_carries_close_rules_and_only_my_tasks(root):
    for i in range(9):
        _sibling(root, f"s{i}", commit="", created=f"2026-01-0{i + 1}T00:00:00Z")
    for i in range(2):
        _sibling(root, f"o{i}", commit="", created="2026-02-01T00:00:00Z", sid="other")
    err = _create(root, "--slug", "a").stderr
    assert "finish --complete <dir> -> worktree_finish.py <slug> --remove" in err
    assert "task.py archive <dir>" in err
    assert "user-approved decide.py authorization record" in err and "never purge" in err
    assert "--force" in err and "only on the user's explicit request, with --cross-session" in err
    assert "  s0 status=" in err and "  o0 status=" not in err and "  o1 status=" not in err


def test_r4_open_cap(root):
    for i in range(9):
        _sibling(root, f"s{i}", commit="", created=f"2026-01-0{i + 1}T00:00:00Z")
    r = _create(root, "--slug", "a")
    assert r.returncode == 2 and "cap 8" in r.stderr
    oldest_line = [ln for ln in r.stderr.splitlines() if "oldest:" in ln][0]
    for i in range(5):
        assert f"s{i}" in oldest_line
    assert "s5" not in oldest_line
    assert _create(root, "--slug", "a", "--force").returncode == 0
    shutil.rmtree(root / ".laiath/tasks/s8")
    shutil.rmtree(root / ".laiath/tasks" / [n for n in _task_dirs(root) if n.endswith("-a")][0])
    assert _create(root, "--slug", "b").returncode == 0


def test_epic_child_under_parent_is_not_capped(root):
    _sibling(root, "P")
    for i in range(9):
        _sibling(root, f"c{i}", created=f"2026-01-0{i + 1}T00:00:00Z", parent="P")
    assert _create(root, "--slug", "a", "--parent", "P").returncode == 0
    for i in range(9):
        _sibling(root, f"s{i}", created=f"2026-01-0{i + 1}T00:00:00Z")
    r = _create(root, "--slug", "b")
    assert r.returncode == 2 and "cap 8" in r.stderr


def test_epic_child_under_parent_keeps_committed_work_refusal(root):
    _sibling(root, "P")
    d = _sibling(root, "c0", commit="0000000", parent="P")
    _age(d, 3600)
    r = _create(root, "--slug", "a", "--parent", "P")
    assert r.returncode == 2 and "open sibling tasks with committed work" in r.stderr and "c0" in r.stderr
