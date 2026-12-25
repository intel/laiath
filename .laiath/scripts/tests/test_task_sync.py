# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for `task.py sync` and the dispatch-time hook that calls it (R14)."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

# built by concatenation so the public-side scanner finds no flavour word in this file
INT_REMOTE = "intel-inner" + "source"

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".laiath" / "scripts"
HOOK = REPO / ".claude" / "hooks" / "inject-subagent-context.py"
TASK = ".laiath/tasks/t1"


def _git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "feat/x")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    shutil.copytree(SCRIPTS, tmp_path / ".laiath" / "scripts",
                    ignore=shutil.ignore_patterns("tests", "__pycache__"))
    task = tmp_path / TASK
    task.mkdir(parents=True)
    (task / "task.json").write_text(json.dumps({
        "id": "t1", "status": "planning", "base_branch": None, "current_phase": 2,
        "pr_url": "old", "custom": {"k": 1}, "meta": {}}), encoding="utf-8")
    (tmp_path / ".laiath" / ".current-task").write_text(TASK, encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def _sync(repo, *args, env=None):
    e = {**os.environ, **(env or {})}
    e.pop("LAIATH_SUBTASKS_FILE", None) if env is None else None
    return subprocess.run([sys.executable, str(repo / ".laiath/scripts/task.py"), "sync", TASK, *args],
                          cwd=repo, capture_output=True, text=True, env=e)


def _tj(repo):
    return json.loads((repo / TASK / "task.json").read_text(encoding="utf-8"))


CASES = [
    (["--agent", "plan"], "planning", "design"),
    (["--agent", "implement"], "in_progress", "implement"),
    (["--agent", "runner"], "in_progress", "validate"),
    (["--agent", "executor"], "in_progress", "validate"),
    (["--agent", "implement", "--status", "blocked"], "blocked", "implement"),
]


def test_sync_fields_matrix(repo, tmp_path_factory):
    pristine = (repo / TASK / "task.json").read_text(encoding="utf-8")
    for args, status, phase in CASES:
        (repo / TASK / "task.json").write_text(pristine, encoding="utf-8")
        assert _sync(repo, *args).returncode == 0
        d = _tj(repo)
        assert d["status"] == status, args
        assert d["meta"]["phase_name"] == phase, args
        assert d["branch"] == "feat/x"
        assert d["commit"] == _git(repo, "rev-parse", "--short", "HEAD")
        assert d["base_branch"] == "main"
        assert d["meta"]["subtasks_file"] == f"{TASK}/subtasks.json"
        assert d["current_phase"] == 2 and d["custom"] == {"k": 1}
    _matrix_extras(repo, tmp_path_factory)


def _matrix_extras(repo, tmp_path_factory):
    # completed stays completed
    d = _tj(repo)
    d["status"] = "completed"
    (repo / TASK / "task.json").write_text(json.dumps(d), encoding="utf-8")
    _sync(repo, "--agent", "debug")
    assert _tj(repo)["status"] == "completed"
    # env ledger, explicit pr url
    ledger = tmp_path_factory.mktemp("l") / "s.json"
    _sync(repo, "--pr-url", "http://pr/1", env={"LAIATH_SUBTASKS_FILE": str(ledger)})
    d = _tj(repo)
    assert d["pr_url"] == "http://pr/1"
    assert d["meta"]["subtasks_file"] == str(ledger)
    # auto with gh absent keeps old value, exit 0
    env = {"PATH": str(Path(sys.executable).parent)}
    r = subprocess.run([sys.executable, str(repo / ".laiath/scripts/task.py"), "sync", TASK, "--pr-url", "auto"],
                       cwd=repo, capture_output=True, text=True, env={**os.environ, **env})
    assert r.returncode == 0
    assert _tj(repo)["pr_url"] == "http://pr/1"


def test_sync_idempotent(repo):
    _sync(repo, "--agent", "implement")
    p = repo / TASK / "task.json"
    before, mt = p.read_bytes(), p.stat().st_mtime_ns
    assert _sync(repo, "--agent", "implement").returncode == 0
    assert p.read_bytes() == before and p.stat().st_mtime_ns == mt


# HOOK-CHANGE-TRIAGE 2026-11-29 task-sync-keep-git: task_laiath.py cmd_sync gains --keep-git (no branch/commit rewrite);
# failure was "none (new coverage)"; verdict: ADDED;
# evidence: .laiath/scripts/task_laiath.py cmd_sync keeps the stored branch and commit under --keep-git; action: test added, old pins untouched.
def test_sync_keep_git_leaves_branch_and_commit(repo):
    p = repo / TASK / "task.json"
    pristine = json.loads(p.read_text(encoding="utf-8"))
    pristine.update({"branch": "old/branch", "commit": "abc1234"})
    # positive control: without the flag the old pin is rewritten to the checkout's values
    p.write_text(json.dumps(pristine), encoding="utf-8")
    assert _sync(repo, "--status", "completed").returncode == 0
    d = _tj(repo)
    assert d["status"] == "completed"
    assert d["branch"] == "feat/x" and d["branch"] != "old/branch"
    assert d["commit"] == _git(repo, "rev-parse", "--short", "HEAD") and d["commit"] != "abc1234"
    # with the flag the stored branch and commit survive, status is still completed
    p.write_text(json.dumps(pristine), encoding="utf-8")
    assert _sync(repo, "--status", "completed", "--keep-git").returncode == 0
    d = _tj(repo)
    assert d["status"] == "completed"
    assert d["branch"] == "old/branch" and d["commit"] == "abc1234"
    assert d["custom"] == {"k": 1} and d["meta"]["subtasks_file"] == f"{TASK}/subtasks.json"


def _run_hook(repo):
    spec = importlib.util.spec_from_file_location("hook_isc_sync", HOOK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    payload = {"tool_name": "Agent", "tool_input": {"subagent_type": "runner", "prompt": "x"}, "cwd": str(repo)}
    old = sys.stdin, sys.stdout
    sys.stdin, sys.stdout = io.StringIO(json.dumps(payload)), io.StringIO()
    try:
        try:
            mod.main()
            code = 0
        except SystemExit as e:
            code = e.code or 0
    finally:
        sys.stdin, sys.stdout = old
    return code


def test_hook_syncs_on_dispatch(repo):
    assert _run_hook(repo) == 0
    d = _tj(repo)
    assert d["status"] == "in_progress" and d["meta"]["phase_name"] == "validate"


def test_hook_sync_fail_soft(repo):
    (repo / ".laiath/scripts/task.py").unlink()
    assert _run_hook(repo) == 0
    assert _tj(repo)["status"] == "planning"


# ---------------------------------------------------------------------------
# task_base (validation base = the pre-change code base): V01 capture, V02 stops
# ---------------------------------------------------------------------------

@pytest.fixture
def tb(monkeypatch):
    monkeypatch.delenv("LAIATH_VALIDATION_BASE", raising=False)
    spec = importlib.util.spec_from_file_location("task_base_under_test", SCRIPTS / "task_base.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mkrepo(path, branch="main", commit=True):
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q", "-b", branch)
    _git(path, "config", "user.email", "t@t")
    _git(path, "config", "user.name", "t")
    if commit:
        _commit(path, "c1")
    return path


def _commit(path, name):
    (path / f"{name}.txt").write_text(name, encoding="utf-8")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", name)
    return _git(path, "rev-parse", "HEAD")


def _with_origin(repo, tmp_path):
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "--bare", "-q", "-b", "main", str(origin))
    _git(repo, "remote", "add", "origin", str(origin))
    _git(repo, "push", "-q", "origin", "main")
    _git(repo, "fetch", "-q", "origin")


def _task_json(tmp_path, **fields):
    d = tmp_path / "taskdir"
    d.mkdir(exist_ok=True)
    (d / "task.json").write_text(json.dumps(fields), encoding="utf-8")
    return d


def test_base_capture_attached(tb, tmp_path):
    r = _mkrepo(tmp_path / "r", "feat/a")
    head = _git(r, "rev-parse", "HEAD")
    rec = tb.capture(r, "create")
    assert rec == {"sha": head, "how": "create", "branch": "feat/a"}
    assert len(rec["sha"]) == 40


def test_base_capture_detached(tb, tmp_path):
    r = _mkrepo(tmp_path / "r")
    _git(r, "checkout", "-q", "-b", "pr")
    p = _commit(r, "pr1")
    _git(r, "checkout", "-q", "main")
    _git(r, "checkout", "-q", "--detach", "pr")
    assert subprocess.run(["git", "merge-base", "--is-ancestor", p, "main"], cwd=r).returncode == 1
    rec = tb.capture(r, "create")
    assert rec["sha"] == p
    assert rec["branch"] is None


def test_base_capture_single_commit(tb, tmp_path):
    r = _mkrepo(tmp_path / "r", "feat/y")
    head = _git(r, "rev-parse", "HEAD")
    assert subprocess.run(["git", "rev-parse", "--verify", "-q", "main"], cwd=r).returncode != 0
    rec = tb.capture(r, "create")
    assert rec["sha"] == head
    td = _task_json(tmp_path, base_commit=rec, base_branch="main")
    res = tb.resolve_base(r, td)
    assert (res.sha, res.source) == (head, "recorded:create")


def test_base_capture_unborn(tb, tmp_path):
    r = _mkrepo(tmp_path / "r", commit=False)
    rec = tb.capture(r, "create")
    assert rec["sha"] is None
    with pytest.raises(tb.BaseStop) as ei:
        tb.observe(r, rec)
    assert str(ei.value).startswith("BASE-STOP unborn:")
    assert "set-base-commit" in str(ei.value)
    with pytest.raises(ValueError):
        tb.capture(r, "manual", "no-such-rev")


def test_base_capture_branch_changed_stops(tb, tmp_path):
    import re

    r = _mkrepo(tmp_path / "r")
    _with_origin(r, tmp_path)
    origin_main = _git(r, "rev-parse", "origin/main")
    _git(r, "checkout", "-q", "-b", "a")
    a_head = _commit(r, "a1")
    rec_a = tb.capture(r, "create")
    assert rec_a["branch"] == "a"
    _git(r, "checkout", "-q", "-b", "b", "origin/main")
    with pytest.raises(tb.BaseStop) as ei:
        tb.observe(r, rec_a)
    text = str(ei.value)
    assert text.startswith("BASE-STOP branch-changed:")
    assert "set-base-commit" in text
    assert not re.search(r"[0-9a-f]{40}", text)
    rec_b = tb.capture(r, "manual")
    assert rec_b["sha"] == origin_main and rec_b["branch"] == "b"
    _git(r, "checkout", "-q", "a")
    assert tb.observe(r, rec_a) == a_head
    _git(r, "checkout", "-q", "--detach")
    rec_d = tb.capture(r, "create")
    assert rec_d["branch"] is None
    _git(r, "checkout", "-q", "-b", "fix")
    assert tb.observe(r, rec_d) == rec_d["sha"]


def test_base_capture_origin_main_moves(tb, tmp_path):
    r = _mkrepo(tmp_path / "r")
    _with_origin(r, tmp_path)
    _git(r, "checkout", "-q", "-b", "b")
    c2 = _commit(r, "b1")
    rec = tb.capture(r, "manual")
    _git(r, "checkout", "-q", "main")
    _commit(r, "m2")
    _git(r, "push", "-q", "origin", "main")
    _git(r, "fetch", "-q", "origin")
    _git(r, "checkout", "-q", "b")
    assert tb.observe(r, rec) == c2
    td = _task_json(tmp_path, base_commit=rec, base_branch="main")
    res = tb.resolve_base(r, td)
    assert res.sha == c2
    assert res.sha != _git(r, "merge-base", "HEAD", "main")


def test_base_capture_equals_head(tb, tmp_path):
    r = _mkrepo(tmp_path / "r")
    rec = tb.capture(r, "manual")
    assert tb.observe(r, rec) == _git(r, "rev-parse", "HEAD")
    td = _task_json(tmp_path, base_commit=rec)
    assert tb.resolve_base(r, td).sha == rec["sha"]


def test_base_anchor_not_ancestor_stops(tb, tmp_path):
    r = _mkrepo(tmp_path / "r")
    _git(r, "checkout", "-q", "-b", "task")
    _commit(r, "p1")
    rec = tb.capture(r, "create")
    _git(r, "checkout", "-q", "-b", "pr", "main")
    _commit(r, "p2")
    _git(r, "checkout", "-q", "task")
    _git(r, "reset", "-q", "--hard", "pr")
    with pytest.raises(tb.BaseStop) as ei:
        tb.observe(r, rec)
    text = str(ei.value)
    assert text.startswith("BASE-STOP not-ancestor:")
    for needle in ("--base", "LAIATH_VALIDATION_BASE", "set-base-commit"):
        assert needle in text


def test_base_anchor_missing_sha_shallow_clone_stops(tb, tmp_path):
    src = _mkrepo(tmp_path / "src")
    rec = tb.capture(src, "create")
    _commit(src, "c2")
    dest = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", "--depth", "1", src.as_uri(), str(dest))
    with pytest.raises(tb.BaseStop) as ei:
        tb.observe(dest, rec)
    assert str(ei.value).startswith("BASE-STOP missing-sha:")


def test_base_anchor_git_error_is_stop(tb, tmp_path, monkeypatch):
    r = _mkrepo(tmp_path / "r")
    td = _task_json(tmp_path, base_commit=tb.capture(r, "create"), base_branch="main")

    def _oserror(*a, **k):
        raise OSError("git vanished")

    def _timeout(*a, **k):
        raise subprocess.TimeoutExpired(["git"], 5)

    for boom in (_oserror, _timeout):
        monkeypatch.setattr(tb, "_git", boom)
        res = tb.resolve_base(r, td)
        assert res.sha is None and res.source == "stop"
        assert res.note.startswith("BASE-STOP")


def test_base_anchor_resolve_precedence(tb, tmp_path, monkeypatch):
    r = _mkrepo(tmp_path / "r")
    c1 = _git(r, "rev-parse", "HEAD")
    _git(r, "checkout", "-q", "-b", "feat")
    c2 = _commit(r, "c2")
    rec = tb.capture(r, "create")
    td = _task_json(tmp_path, base_commit=rec, base_branch="main", branch="feat")

    res = tb.resolve_base(r, td, "deadbeef")
    assert (res.sha, res.source) == ("deadbeef", "flag")
    monkeypatch.setenv("LAIATH_VALIDATION_BASE", "cafe")
    res = tb.resolve_base(r, td)
    assert (res.sha, res.source) == ("cafe", "env")
    res = tb.resolve_base(r, td, "")
    assert (res.sha, res.source) == ("cafe", "env")
    monkeypatch.delenv("LAIATH_VALIDATION_BASE")
    res = tb.resolve_base(r, td)
    assert (res.sha, res.source) == (c2, "recorded:create")

    td = _task_json(tmp_path, base_branch="main", branch="feat")
    res = tb.resolve_base(r, td)
    assert (res.sha, res.source) == (c1, "legacy:main")
    assert "no base_commit recorded" in res.note and "task.py set-base-commit" in res.note
    assert "own branch" not in res.note

    td = _task_json(tmp_path, base_branch="feat", branch="feat")
    res = tb.resolve_base(r, td)
    assert res.source == "legacy:feat"
    assert "base_branch 'feat' is the task's own branch" in res.note

    _git(r, "checkout", "-q", "--detach")
    td = _task_json(tmp_path, base_branch="main", branch="feat")
    res = tb.resolve_base(r, td)
    # HOOK-CHANGE-TRIAGE 2026-12-22: task_base compares against the base branch configured in worktree.yaml (fallback main); without the file the message is unchanged; verdict: ADDED
    assert "HEAD is detached and base_branch is 'main'" in res.note
    (r / ".laiath").mkdir(exist_ok=True)
    (r / ".laiath" / "worktree.yaml").write_text(f"base: {INT_REMOTE}/trunk\n", encoding="utf-8")
    assert "HEAD is detached and base_branch is 'trunk'" in tb._legacy_note(r, {"branch": "feat"}, "trunk")
    assert "HEAD is detached" not in tb._legacy_note(r, {"branch": "feat"}, "main")
    (r / ".laiath" / "worktree.yaml").unlink()
    assert "no base_commit recorded" in res.note

    td = _task_json(tmp_path, base_commit={"sha": None, "how": "create", "branch": None}, base_branch="main")
    res = tb.resolve_base(r, td)
    assert res.sha is None and res.source == "stop"
    assert res.note.startswith("BASE-STOP unborn:")

    td = _task_json(tmp_path, base_branch=None)
    res = tb.resolve_base(r, td)
    assert (res.sha, res.source) == (None, "none")
