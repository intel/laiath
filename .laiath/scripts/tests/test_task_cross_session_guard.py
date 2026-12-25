# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Closing or destroying a task another session holds needs `--cross-session` (the user's explicit request)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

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
    for k in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM"):
        monkeypatch.setenv(k, str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "me")
    monkeypatch.delenv("LAIATH_HEADLESS_GOAL", raising=False)
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q", "-b", "scratch")
    shutil.copytree(SCRIPTS, r / ".laiath" / "scripts", ignore=shutil.ignore_patterns("tests", "__pycache__"))
    d = r / ".laiath" / "tasks" / NAME
    d.mkdir(parents=True)
    (d / "task.json").write_text(json.dumps(dict(id=NAME, name=NAME, status="completed", commit="", createdTs="2026-01-01T00:00:00Z",
                                                 parent=None, children=[])), encoding="utf-8")
    _git(r, "add", "-A")
    _git(r, "-c", "user.name=s", "-c", "user.email=s@example.invalid", "commit", "-q", "-m", "init")
    return r


def _point(root, sid):
    p = root / ".laiath" / ".sessions"
    p.mkdir(parents=True, exist_ok=True)
    (p / f"{sid}.task").write_text(f".laiath/tasks/{NAME}", encoding="utf-8")
    return p / f"{sid}.task"


def _task(root, *args):
    return subprocess.run([sys.executable, str(root / ".laiath/scripts/task.py"), *args],
                          cwd=root, capture_output=True, text=True, encoding="utf-8")


def _status(root):
    return json.loads((root / ".laiath/tasks" / NAME / "task.json").read_text(encoding="utf-8"))["status"]


@pytest.mark.parametrize("argv", [["archive", NAME, "--no-commit"], ["finish", "--complete", NAME]])
def test_foreign_held_is_refused_untouched(root, argv):
    other = _point(root, "other")
    before = (root / ".laiath/tasks" / NAME / "task.json").read_text(encoding="utf-8")
    r = _task(root, *argv)
    assert r.returncode != 0
    assert "session other" in r.stderr
    assert "bound by another conversation" in r.stderr
    assert "NEXT: re-run with --cross-session" in r.stderr
    assert other.exists()
    assert (root / ".laiath/tasks" / NAME / "task.json").read_text(encoding="utf-8") == before
    assert not (root / ".laiath/tasks" / NAME / "session-log.jsonl").exists()


def test_cross_session_archive_notices_and_logs(root):
    other = _point(root, "other")
    r = _task(root, "archive", NAME, "--no-commit", "--cross-session")
    assert r.returncode == 0, r.stderr
    assert "NOTICE: released pointer of session other" in r.stdout
    assert not other.exists()
    logs = list((root / ".laiath/tasks").rglob("session-log.jsonl"))
    rows = [json.loads(x) for f in logs for x in f.read_text(encoding="utf-8").splitlines()]
    assert any(x.get("event") == "archived" and x.get("released") == ["other"] and x.get("sid") == "me" for x in rows)


def test_cross_session_finish_complete(root):
    other = _point(root, "other")
    data = json.loads((root / ".laiath/tasks" / NAME / "task.json").read_text(encoding="utf-8"))
    data["status"] = "in_progress"
    (root / ".laiath/tasks" / NAME / "task.json").write_text(json.dumps(data), encoding="utf-8")
    r = _task(root, "finish", "--complete", NAME, "--cross-session")
    assert r.returncode == 0, r.stderr
    assert "NOTICE: released pointer of session other" in r.stdout
    assert _status(root) == "completed" and not other.exists()
    row = json.loads((root / ".laiath/tasks" / NAME / "session-log.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert row["event"] == "completed" and row["released"] == ["other"]


@pytest.mark.parametrize("bind", ["own", "none"])
def test_own_or_unheld_needs_no_flag(root, bind):
    if bind == "own":
        _point(root, "me")
    r = _task(root, "archive", NAME, "--no-commit")
    assert r.returncode == 0, r.stderr
    assert "NOTICE" not in r.stdout


def test_worktree_remove_refused_for_foreign_held(root, monkeypatch, capsys):
    sys.path.insert(0, str(SCRIPTS))
    import worktree_finish as wf
    _point(root, "other")
    wt = root / ".laiath/tmp/worktrees/slug"
    (wt / ".git").mkdir(parents=True)
    ok = SimpleNamespace(stdout="", returncode=0, stderr="")
    monkeypatch.setattr(wf, "git", lambda *a, **k: ok)
    called = []
    monkeypatch.setattr(wf, "salvage", lambda *a, **k: called.append(1))
    rc = wf.main(["slug", "--primary", str(root), "--remove", "--task", NAME])
    err = capsys.readouterr().err
    assert rc == 3 and "NEXT: re-run with --cross-session" in err and "session other" in err and not called


def _create(root, sid, slug="mine"):
    import os
    env = {**os.environ, "CLAUDE_CODE_SESSION_ID": sid} if sid else {k: v for k, v in os.environ.items()
                                                                     if k not in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")}
    r = subprocess.run([sys.executable, str(root / ".laiath/scripts/task.py"), "create", "Add the thing", "--slug", slug,
                        "--assignee", "t"], cwd=root, capture_output=True, text=True, encoding="utf-8", env=env)
    assert r.returncode == 0, r.stderr
    return root / r.stdout.strip().splitlines()[-1].strip()


@pytest.mark.parametrize("sid", ["sess-a", ""])
def test_create_records_creator_sid_and_first_log_row(root, sid):
    d = _create(root, sid)
    meta = json.loads((d / "task.json").read_text(encoding="utf-8"))["meta"]
    assert meta.get("created_by_sid", "") == sid  # no sid: the key is absent (meta stays empty)
    rows = [json.loads(x) for x in (d / "session-log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["event"] == "created" and rows[0]["sid"] == sid and rows[0]["at"] and rows[0]["cwd"]


def _stamp(d, sid, age_s):
    from datetime import datetime, timedelta, timezone
    meta = json.loads((d / "task.json").read_text(encoding="utf-8"))
    meta.setdefault("meta", {})["created_by_sid"] = sid
    (d / "task.json").write_text(json.dumps(meta), encoding="utf-8")
    at = (datetime.now(timezone.utc) - timedelta(seconds=age_s)).isoformat(timespec="seconds")
    (d / "session-log.jsonl").write_text(json.dumps({"sid": sid, "at": at, "cwd": "x", "event": "created"}) + "\n", encoding="utf-8")


def test_recent_creator_without_pointer_is_a_foreign_holder(root):
    d = root / ".laiath/tasks" / NAME
    _stamp(d, "gone", 60)
    r = _task(root, "archive", NAME, "--no-commit")
    assert r.returncode != 0 and "session gone" in r.stderr and "NEXT: re-run with --cross-session" in r.stderr
    assert (d / "task.json").exists()


def test_old_creator_orphan_is_not_blocked(root):
    _stamp(root / ".laiath/tasks" / NAME, "gone", 3 * 3600)
    r = _task(root, "archive", NAME, "--no-commit")
    assert r.returncode == 0, r.stderr


def test_own_creator_is_not_foreign(root):
    _stamp(root / ".laiath/tasks" / NAME, "me", 60)
    r = _task(root, "archive", NAME, "--no-commit")
    assert r.returncode == 0, r.stderr


def test_worktree_remove_refused_for_recent_creator(root, monkeypatch, capsys):
    sys.path.insert(0, str(SCRIPTS))
    import worktree_finish as wf
    _stamp(root / ".laiath/tasks" / NAME, "gone", 60)
    wt = root / ".laiath/tmp/worktrees/slug"
    (wt / ".git").mkdir(parents=True)
    ok = SimpleNamespace(stdout="", returncode=0, stderr="")
    monkeypatch.setattr(wf, "git", lambda *a, **k: ok)
    monkeypatch.setattr(wf, "salvage", lambda *a, **k: None)
    rc = wf.main(["slug", "--primary", str(root), "--remove", "--task", NAME])
    assert rc == 3 and "session gone" in capsys.readouterr().err
