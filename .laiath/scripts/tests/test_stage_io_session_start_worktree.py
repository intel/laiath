# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""S6p `session-start`: the start.head ancestor check runs in the task's code worktree (task.json meta.worktree.path)
when it exists, and in the checkout that holds the task dir otherwise. Through a worktree's tasks symlink the task dir
resolves to the primary checkout, whose HEAD is another branch, so a start.head taken in the worktree was refused."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import stage_io  # noqa: E402


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True).stdout.strip()


def _commit(cwd: Path, name: str) -> str:
    (cwd / name).write_text(name + "\n", encoding="utf-8")
    _git(cwd, "add", name)
    _git(cwd, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", name)
    return _git(cwd, "rev-parse", "HEAD")


@pytest.fixture()
def layout(tmp_path):
    """Primary checkout on main (commit c0), a worktree on feat with one more commit c1; the task dir in the primary."""
    prim = tmp_path / "primary"
    prim.mkdir()
    _git(prim, "init", "-q", "-b", "main")
    c0 = _commit(prim, "a.txt")
    wt = tmp_path / "wt"
    _git(prim, "worktree", "add", "-q", "-b", "feat", str(wt))
    c1 = _commit(wt, "b.txt")
    task = prim / ".laiath" / "tasks" / "t1"
    task.mkdir(parents=True)
    (task / "path-handoff.json").write_text(json.dumps(
        {"stages": [{"stage": "S1", "session": "perf", "status": "pending", "start": {"head": c1}}]}), encoding="utf-8")
    return prim, wt, task, c0, c1


def _write_task(task: Path, meta: dict) -> None:
    (task / "task.json").write_text(json.dumps({"meta": meta}), encoding="utf-8")


def test_session_start_uses_task_worktree_head(layout):
    prim, wt, task, _c0, _c1 = layout
    _write_task(task, {"worktree": {"path": str(wt), "branch": "feat", "slug": "s", "base": "origin/main"}})
    ok, why = stage_io._path_session_start(stage_io.Ctx(task), [])
    assert ok, why


def test_session_start_without_worktree_meta_uses_task_checkout(layout):
    # unchanged behaviour: no meta.worktree -> the primary checkout's HEAD (main) is checked, and c1 is not on it
    prim, _wt, task, _c0, c1 = layout
    _write_task(task, {})
    ok, why = stage_io._path_session_start(stage_io.Ctx(task), [])
    assert not ok and c1 in why


def test_session_start_missing_worktree_dir_falls_back(layout, tmp_path):
    prim, _wt, task, c0, _c1 = layout
    _write_task(task, {"worktree": {"path": str(tmp_path / "gone")}})
    h = json.loads((task / "path-handoff.json").read_text(encoding="utf-8"))
    h["stages"][0]["start"]["head"] = c0  # an ancestor of the primary HEAD
    (task / "path-handoff.json").write_text(json.dumps(h), encoding="utf-8")
    ok, why = stage_io._path_session_start(stage_io.Ctx(task), [])
    assert ok, why
