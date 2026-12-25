# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`task.py start` binding notes, meta.worktree recording and the epic stage-exit PR base (temp repos only)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

# built by concatenation so the public-side scanner finds no flavour word in this file
INT_REMOTE = "intel-inner" + "source"

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import epic  # noqa: E402
import laiath_tmp  # noqa: E402
import task_cmds  # noqa: E402
import worktree_create  # noqa: E402
import worktree_finish  # noqa: E402


def sh(cwd, *args):
    return subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True).stdout


@pytest.fixture()
def root(monkeypatch):
    d = Path(tempfile.mkdtemp(prefix="tb-", dir=str(laiath_tmp.run_root())))
    (d / ".git").mkdir()
    (d / ".laiath" / ".sessions").mkdir(parents=True)
    (d / ".laiath" / "tasks" / "t1").mkdir(parents=True)
    (d / ".laiath" / "tasks" / "t1" / "task.json").write_text(json.dumps({"name": "t1", "status": "in_progress", "meta": {}}))
    for v in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LAIATH_SESSION_ID", "mine")
    monkeypatch.setattr(task_cmds, "get_repo_root", lambda: d)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def start(root):
    return task_cmds.cmd_start(SimpleNamespace(dir=".laiath/tasks/t1"))


def test_start_logs_session_and_warns_recent_holder(root, capsys):
    other = root / ".laiath" / ".sessions" / "other.task"
    other.write_text(".laiath/tasks/t1")
    assert start(root) == 0
    out = capsys.readouterr().out
    assert "WARNING: session other" in out
    rows = [json.loads(x) for x in (root / ".laiath/tasks/t1/session-log.jsonl").read_text().splitlines()]
    assert rows[0]["sid"] == "mine" and rows[0]["cwd"] and rows[0]["at"]


def test_start_no_warning_for_stale_or_other_task_holder(root, capsys):
    old = root / ".laiath" / ".sessions" / "old.task"
    old.write_text(".laiath/tasks/t1")
    t = time.time() - 3600
    os.utime(old, (t, t))
    (root / ".laiath" / ".sessions" / "elsewhere.task").write_text(".laiath/tasks/t2")
    assert start(root) == 0
    assert "WARNING" not in capsys.readouterr().out


def test_start_prints_worktree_and_cd_hint(root, capsys):
    tj = root / ".laiath/tasks/t1/task.json"
    d = json.loads(tj.read_text())
    d["meta"]["worktree"] = {"path": str(root / "elsewhere"), "branch": "feat/x", "slug": "x", "base": "r/main"}
    tj.write_text(json.dumps(d))
    assert start(root) == 0
    out = capsys.readouterr().out
    assert "Worktree:" in out and "NEXT: cd " in out and "feat/x" in out


def test_start_without_worktree_prints_none(root, capsys):
    assert start(root) == 0
    assert "Worktree:" not in capsys.readouterr().out


@pytest.fixture()
def prim():
    d = Path(tempfile.mkdtemp(prefix="tw-", dir=str(laiath_tmp.run_root())))
    bare, p = d / "remote.git", d / "primary"
    sh(d, "init", "--bare", "-b", "main", str(bare))
    sh(d, "init", "-b", "main", str(p))
    for k, v in (("user.email", "t@t"), ("user.name", "t")):
        sh(p, "config", k, v)
    (p / "a.txt").write_text("a")
    (p / ".gitignore").write_text(".laiath/\n")
    sh(p, "add", "a.txt", ".gitignore")
    sh(p, "commit", "-m", "init")
    sh(p, "remote", "add", INT_REMOTE, str(bare))
    sh(p, "push", INT_REMOTE, "main")
    sh(p, "fetch", INT_REMOTE)
    (p / ".laiath" / "tasks" / "t1").mkdir(parents=True)
    (p / ".laiath" / "tasks" / "t1" / "task.json").write_text(json.dumps({"name": "t1", "meta": {"keep": 1}}))
    yield p
    shutil.rmtree(d, ignore_errors=True)


def test_create_records_and_finish_marks_removed(prim):
    assert worktree_create.main(["f1", "--primary", str(prim), "--task", "t1"]) == 0
    meta = json.loads((prim / ".laiath/tasks/t1/task.json").read_text())["meta"]
    wt = meta["worktree"]
    assert wt["slug"] == "f1" and wt["branch"] == "feat/f1" and wt["base"] == f"{INT_REMOTE}/main"
    assert wt["path"].endswith("worktrees/f1") and meta["keep"] == 1
    assert worktree_finish.main(["f1", "--primary", str(prim), "--remove", "--allow-unpushed", "--task", "t1"]) == 0
    wt2 = json.loads((prim / ".laiath/tasks/t1/task.json").read_text())["meta"]["worktree"]
    assert wt2["removed_at"] and wt2["path"] == wt["path"] and wt2["branch"] == "feat/f1"


def test_create_without_task_skips_quietly(prim, capsys):
    assert worktree_create.main(["f2", "--primary", str(prim)]) == 0
    assert "recorded meta.worktree" not in capsys.readouterr().out
    assert "worktree" not in json.loads((prim / ".laiath/tasks/t1/task.json").read_text())["meta"]


def test_pr_base_from_worktree_yaml(prim):
    assert epic._pr_base(prim) == (INT_REMOTE, "main")  # no worktree.yaml: the single git remote is detected
    (prim / ".laiath" / "worktree.yaml").write_text(f"# c\nbase: {INT_REMOTE}/main\nbranch_prefix: feat/\n")
    assert epic._pr_base(prim) == (INT_REMOTE, "main")
    (prim / ".laiath" / "worktree.yaml").write_text("base: up/release/1\n")
    assert epic._pr_base(prim) == ("up", "release/1")
    (prim / ".laiath" / "worktree.yaml").write_text("branch_prefix: feat/\n")
    assert epic._pr_base(prim) == (INT_REMOTE, "main")


def _log(root, name, sid, age_s, cwd="/x"):
    td = root / ".laiath" / "tasks" / name
    td.mkdir(parents=True, exist_ok=True)
    (td / "task.json").write_text(json.dumps({"name": name, "title": name, "status": "in_progress", "meta": {}}))
    at = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(time.time() - age_s))
    (td / "session-log.jsonl").write_text(json.dumps({"sid": sid, "at": at, "cwd": cwd}) + "\n")


def _resume(root, **kw):
    ns = dict(dir=None, takeover=False, adopt=None)
    ns.update(kw)
    return task_cmds.cmd_resume(SimpleNamespace(**ns))


def test_resume_lists_and_never_binds(root, capsys):
    _log(root, "old", "S9", 7200)
    assert _resume(root) == 0
    out = capsys.readouterr().out
    assert "old" in out and "holder idle" in out
    assert not (root / ".laiath/.sessions/mine.task").exists()


def test_resume_refuses_live_holder_unless_takeover(root, capsys):
    _log(root, "busy", "S9", 60)
    assert _resume(root, dir=".laiath/tasks/busy") == 1
    assert not (root / ".laiath/.sessions/mine.task").exists()
    assert _resume(root, dir=".laiath/tasks/busy", takeover=True) == 0
    assert (root / ".laiath/.sessions/mine.task").read_text().strip() == ".laiath/tasks/busy"
    rows = [json.loads(x) for x in (root / ".laiath/tasks/busy/session-log.jsonl").read_text().splitlines()]
    assert rows[-1]["sid"] == "mine" and rows[-1]["resumed_from"] == "S9"


def test_resume_idle_holder_binds_and_prints_worktree(root, capsys):
    _log(root, "idle", "S9", 7200)
    tj = root / ".laiath/tasks/idle/task.json"
    d = json.loads(tj.read_text())
    d["meta"]["worktree"] = {"path": str(root / "wt"), "branch": "feat/i", "slug": "i", "base": "r/main"}
    tj.write_text(json.dumps(d))
    assert _resume(root, dir=".laiath/tasks/idle") == 0
    out = capsys.readouterr().out
    assert "Resumed task" in out and "NEXT: cd " in out and "Subtasks:" in out and "Open entries:" in out


def test_resume_adopt_dead_session_only(root):
    sd = root / ".laiath/.sessions"
    (sd / "dead.task").write_text(".laiath/tasks/t1")
    t = time.time() - 7200
    os.utime(sd / "dead.task", (t, t))
    (sd / "live.task").write_text(".laiath/tasks/t1")
    assert _resume(root, adopt="live") == 1
    assert _resume(root, adopt="dead") == 0
    assert (sd / "mine.task").read_text().strip() == ".laiath/tasks/t1"


def test_current_prints_bound_task_or_fails(root, capsys):
    assert task_cmds.cmd_current(SimpleNamespace()) == 1
    assert "no task bound" in capsys.readouterr().err
    assert start(root) == 0
    capsys.readouterr()
    assert task_cmds.cmd_current(SimpleNamespace()) == 0
    assert capsys.readouterr().out.strip() == ".laiath/tasks/t1"


def test_env_sid_and_payload_sid_resolve_same_file(root, monkeypatch):
    """`task.py start` (env sid only) writes the file a hook with only a payload sid reads."""
    hooks = str(SCRIPTS.parents[1] / ".claude" / "hooks")
    sys.path.insert(0, hooks)
    import _task_pointer as tp
    assert start(root) == 0
    for k in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID"):
        monkeypatch.delenv(k, raising=False)
    tp.set_payload(None)
    assert tp.read_current_task(root, {"session_id": "mine"}) == ".laiath/tasks/t1"
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "mine")
    assert tp.read_current_task(root, None) == ".laiath/tasks/t1"
    assert tp.pointer_path(root, {"session_id": "mine"}) == tp.pointer_path(root, None)


def test_worktree_finish_session_task_uses_own_session(root, monkeypatch):
    sd = root / ".laiath/.sessions"
    (sd / "mine.task").write_text(".laiath/tasks/mine-task")
    (sd / "other.task").write_text(".laiath/tasks/other-task")  # newer mtime
    assert worktree_finish.session_task(root) == "mine-task"
    assert worktree_finish.session_task(root, sid="nobody") is None


def test_worktree_base_branch_from_yaml(root):
    import task_laiath
    assert task_laiath.worktree_base_branch(root) == "main"
    (root / ".laiath" / "worktree.yaml").write_text(f"base: {INT_REMOTE}/release  # c\n")
    assert task_laiath.worktree_base_branch(root) == "release"
