# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A script run from a linked worktree reads the session pointer bound in the primary checkout."""
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, SCRIPTS_DIR)
from common import paths  # noqa: E402

SID = "sid-fallback-1"


@pytest.fixture
def pair(tmp_path, monkeypatch):
    for var in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID"):
        monkeypatch.delenv(var, raising=False)
    primary, wt = tmp_path / "primary", tmp_path / "wt"
    (primary / ".git" / "worktrees" / "wt").mkdir(parents=True)
    (primary / ".laiath" / ".sessions").mkdir(parents=True)
    (wt / ".laiath").mkdir(parents=True)
    (wt / ".git").write_text(f"gitdir: {primary}/.git/worktrees/wt\n", encoding="utf-8")
    return primary, wt


def _bind(primary, sid, task):
    (primary / ".laiath" / ".sessions" / f"{sid}.task").write_text(task + "\n", encoding="utf-8")


def test_linked_worktree_reads_primary_pointer_of_same_sid(pair):
    primary, wt = pair
    _bind(primary, SID, ".laiath/tasks/t-one")
    assert paths.get_current_task(wt, SID) == ".laiath/tasks/t-one"


def test_own_pointer_wins(pair):
    primary, wt = pair
    _bind(primary, SID, ".laiath/tasks/t-one")
    (wt / ".laiath" / ".sessions").mkdir()
    _bind(wt, SID, ".laiath/tasks/t-own")
    assert paths.get_current_task(wt, SID) == ".laiath/tasks/t-own"


def test_other_sid_is_not_borrowed(pair):
    primary, wt = pair
    _bind(primary, "other-sid", ".laiath/tasks/t-one")
    assert paths.get_current_task(wt, SID) is None


def test_no_sid_never_reads_primary(pair, monkeypatch):
    primary, wt = pair
    _bind(primary, SID, ".laiath/tasks/t-one")
    assert paths.get_current_task(wt, None) is None


def test_legacy_file_of_primary_is_never_used(pair):
    primary, wt = pair
    (primary / ".laiath" / ".current-task").write_text(".laiath/tasks/t-legacy\n", encoding="utf-8")
    assert paths.get_current_task(wt, SID) is None


def test_non_worktree_checkout_has_no_fallback(tmp_path):
    root = tmp_path / "plain"
    (root / ".git").mkdir(parents=True)
    (root / ".laiath").mkdir()
    assert paths.get_current_task(root, SID) is None
