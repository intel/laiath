# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for `task.py create --workflow research` (C-MARK, D15)."""

from __future__ import annotations

import importlib.util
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
    (tmp_path / ".laiath" / "tasks").mkdir(parents=True)
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def _create(repo, slug, *extra):
    return subprocess.run(
        [sys.executable, str(repo / ".laiath/scripts/task.py"), "create", "T " + slug,
         "--slug", slug, "--assignee", "t", *extra],
        cwd=repo, capture_output=True, text=True)


def _meta(repo, slug):
    files = list((repo / ".laiath" / "tasks").glob(f"*-{slug}/task.json"))
    assert len(files) == 1
    return json.loads(files[0].read_text(encoding="utf-8"))["meta"]


def test_workflow_research_sets_marker(repo):
    r = _create(repo, "a", "--workflow", "research")
    assert r.returncode == 0, r.stderr
    assert _meta(repo, "a")["workflow"] == "research"


def test_no_flag_meta_empty(repo):
    r = _create(repo, "b")
    assert r.returncode == 0, r.stderr
    assert _meta(repo, "b") == {}


def test_bad_value_rejected(repo):
    r = _create(repo, "c", "--workflow", "foo")
    assert r.returncode != 0


# --- base_commit writers (task.py create / set-base-commit) ---

EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def _task_base():
    spec = importlib.util.spec_from_file_location("task_base_cli_under_test", SCRIPTS / "task_base.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tpath(repo, slug):
    files = list((repo / ".laiath" / "tasks").glob(f"*-{slug}/task.json"))
    assert len(files) == 1
    return files[0]


def _tj(repo, slug):
    return json.loads(_tpath(repo, slug).read_text(encoding="utf-8"))


def _rel(repo, slug):
    return _tpath(repo, slug).parent.relative_to(repo).as_posix()


def _task_cmd(repo, *args, cwd=None):
    return subprocess.run([sys.executable, str(repo / ".laiath/scripts/task.py"), *args],
                          cwd=cwd or repo, capture_output=True, text=True)


def _commit(repo, name):
    (repo / name).write_text(name, encoding="utf-8")
    _git(repo, "add", name)
    _git(repo, "commit", "-q", "-m", name)
    return _git(repo, "rev-parse", "HEAD")


def _new_task(repo, slug):
    r = _create(repo, slug)
    assert r.returncode == 0, r.stderr
    return _rel(repo, slug)


def test_base_cli_create_records_base_commit(repo, monkeypatch):
    monkeypatch.delenv("LAIATH_VALIDATION_BASE", raising=False)
    head = _git(repo, "rev-parse", "HEAD")
    _new_task(repo, "att")
    tj = _tj(repo, "att")
    assert tj["base_commit"] == {"sha": head, "how": "create", "branch": "feat/x"}
    assert tj["base_branch"] == "feat/x"
    _git(repo, "checkout", "-q", "--detach")
    _new_task(repo, "det")
    tj = _tj(repo, "det")
    assert tj["base_commit"] == {"sha": head, "how": "create", "branch": None}
    assert tj["base_branch"] == "main"


def test_base_cli_sync_leaves_base_commit(repo, monkeypatch):
    monkeypatch.delenv("LAIATH_VALIDATION_BASE", raising=False)
    rel = _new_task(repo, "s")
    before = json.dumps(_tj(repo, "s")["base_commit"], sort_keys=True)
    _git(repo, "checkout", "-q", "-b", "topic")
    _commit(repo, "a.txt")
    r = _task_cmd(repo, "sync", rel)
    assert r.returncode == 0, r.stderr
    assert json.dumps(_tj(repo, "s")["base_commit"], sort_keys=True) == before
    _git(repo, "checkout", "-q", "feat/x")
    r = _task_cmd(repo, "sync", rel)
    assert r.returncode == 0, r.stderr
    assert json.dumps(_tj(repo, "s")["base_commit"], sort_keys=True) == before
    orphan = _git(repo, "commit-tree", EMPTY_TREE, "-m", "orphan")
    tp = _tpath(repo, "s")
    data = json.loads(tp.read_text(encoding="utf-8"))
    data["base_commit"] = {"sha": orphan, "how": "manual", "branch": "feat/x"}
    tp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    before = json.dumps(data["base_commit"], sort_keys=True)
    r = _task_cmd(repo, "sync", rel)
    assert r.returncode == 0, r.stderr
    assert json.dumps(_tj(repo, "s")["base_commit"], sort_keys=True) == before


def test_base_cli_legacy_not_backfilled(repo, monkeypatch):
    monkeypatch.delenv("LAIATH_VALIDATION_BASE", raising=False)
    rel = _new_task(repo, "leg")
    tp = _tpath(repo, "leg")
    data = json.loads(tp.read_text(encoding="utf-8"))
    del data["base_commit"]
    tp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    r = _task_cmd(repo, "sync", rel)
    assert r.returncode == 0, r.stderr
    assert "base_commit" not in _tj(repo, "leg")


def test_base_cli_set_base_commit_head_and_rev(repo, monkeypatch):
    monkeypatch.delenv("LAIATH_VALIDATION_BASE", raising=False)
    tb = _task_base()
    rel = _new_task(repo, "sb")
    c2 = _commit(repo, "c2.txt")
    c3 = _commit(repo, "c3.txt")
    r = _task_cmd(repo, "set-base-commit", rel)
    assert r.returncode == 0, r.stderr
    rec = _tj(repo, "sb")["base_commit"]
    assert rec == {"sha": c3, "how": "manual", "branch": "feat/x"}
    r = _task_cmd(repo, "set-base-commit", rel, "HEAD~1")
    assert r.returncode == 0, r.stderr
    rec = _tj(repo, "sb")["base_commit"]
    assert rec == {"sha": c2, "how": "manual", "branch": "feat/x"}
    assert len(rec["sha"]) == 40
    raw = _tpath(repo, "sb").read_bytes()
    r = _task_cmd(repo, "set-base-commit", rel, "no-such-rev")
    assert r.returncode != 0
    assert _tpath(repo, "sb").read_bytes() == raw
    # rebase onto a newer main, then re-record
    _git(repo, "branch", "main", "HEAD~2")
    _git(repo, "checkout", "-q", "-b", "feat2", "HEAD~2")
    _commit(repo, "f1.txt")
    _git(repo, "checkout", "-q", "main")
    main_tip = _commit(repo, "m1.txt")
    _git(repo, "checkout", "-q", "feat2")
    _git(repo, "rebase", "-q", "main")
    r = _task_cmd(repo, "set-base-commit", rel, main_tip)
    assert r.returncode == 0, r.stderr
    rec = _tj(repo, "sb")["base_commit"]
    assert rec == {"sha": main_tip, "how": "manual", "branch": "feat2"}
    assert tb.observe(repo, rec) == main_tip


def test_base_cli_set_base_commit_after_branch(repo, monkeypatch):
    monkeypatch.delenv("LAIATH_VALIDATION_BASE", raising=False)
    _git(repo, "checkout", "-q", "-b", "main")
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", base)
    rel = _new_task(repo, "ab")
    assert _tj(repo, "ab")["base_commit"]["how"] == "create"
    _git(repo, "checkout", "-q", "-b", "topic", "origin/main")
    r = _task_cmd(repo, "set-base-commit", rel)
    assert r.returncode == 0, r.stderr
    rec = _tj(repo, "ab")["base_commit"]
    assert rec == {"sha": base, "how": "manual", "branch": "topic"}
    assert set(rec) == {"sha", "how", "branch"}
    before = json.dumps(rec, sort_keys=True)
    newer = _commit(repo, "n.txt")
    _git(repo, "update-ref", "refs/remotes/origin/main", newer)
    r = _task_cmd(repo, "sync", rel)
    assert r.returncode == 0, r.stderr
    assert json.dumps(_tj(repo, "ab")["base_commit"], sort_keys=True) == before


def test_base_cli_set_base_branch_keeps_base_commit(repo, monkeypatch):
    monkeypatch.delenv("LAIATH_VALIDATION_BASE", raising=False)
    rel = _new_task(repo, "bb")
    before = _tj(repo, "bb")["base_commit"]
    r = _task_cmd(repo, "set-base-branch", rel, "release")
    assert r.returncode == 0, r.stderr
    tj = _tj(repo, "bb")
    assert tj["base_branch"] == "release"
    assert tj["base_commit"] == before


def test_headless_create_start_contract(repo):
    """H1/H2: the headless create + start command lines, with no .laiath/.developer."""
    assert not (repo / ".laiath" / ".developer").exists()
    script = str(repo / ".laiath" / "scripts" / "task.py")
    r = subprocess.run(
        [sys.executable, script, "create", "issue #7", "--slug", "issue-7", "--assignee", "harness"],
        cwd=repo, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert r.returncode == 0, r.stderr
    rel = r.stdout.strip().splitlines()[-1].strip()
    assert rel.endswith("-issue-7")
    r = subprocess.run(
        [sys.executable, script, "start", rel],
        cwd=repo, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert r.returncode == 0, r.stderr
    pointer = (repo / ".laiath" / ".current-task").read_text(encoding="utf-8")
    assert pointer == str(Path(rel))

