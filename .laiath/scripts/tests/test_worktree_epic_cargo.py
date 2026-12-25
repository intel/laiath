# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP22: epic one-worktree-one-branch binding (epic.bind_child_branch, worktree_create) and the CARGO_TARGET_DIR hint."""
from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import epic  # noqa: E402
import worktree_create  # noqa: E402
from test_worktree_helpers import create, repo  # noqa: E402,F401  (repo is a pytest fixture)


def test_bind_second_child_same_branch_refused(tmp_path):
    parent = tmp_path / "epic1"
    parent.mkdir()
    assert epic.bind_child_branch(parent, "c1", "feat/a") is None
    assert epic.bind_child_branch(parent, "c1", "feat/a") is None          # same child re-binds fine
    why = epic.bind_child_branch(parent, "c2", "feat/a")
    assert why and "c1" in why and "NEXT" in why
    assert epic.bind_child_branch(parent, "c2", "feat/b") is None
    data = json.loads((parent / epic.BRANCH_BINDINGS).read_text(encoding="utf-8"))
    assert data == {"c1": "feat/a", "c2": "feat/b"}


def _epic_child(prim, name, parent="ep"):
    d = prim / ".laiath" / "tasks" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "task.json").write_text(json.dumps({"parent": parent, "meta": {"stage_id": "S1"}}), encoding="utf-8")
    (prim / ".laiath" / "tasks" / parent).mkdir(parents=True, exist_ok=True)


def test_worktree_create_refuses_branch_held_by_sibling(repo, capsys):
    _epic_child(repo, "c1")
    _epic_child(repo, "c2")
    assert worktree_create.main(["f1", "--primary", str(repo), "--task", "c1"]) == 0
    assert worktree_create.main(["f1", "--primary", str(repo), "--task", "c2"]) == 2
    assert "already bound to sibling child c1" in capsys.readouterr().err
    assert worktree_create.main(["f2", "--primary", str(repo), "--task", "c2"]) == 0


def test_cargo_target_hint_written_when_env_unset(repo, monkeypatch, capsys):
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    assert create(repo, "f1") == 0
    hint = repo / ".laiath" / "tmp" / "worktrees" / "f1" / ".laiath" / ".cargo-target"
    want = repo / ".laiath" / "tmp" / "cargo-target"
    assert hint.read_text(encoding="utf-8").strip() == str(want)
    assert f"export CARGO_TARGET_DIR={want}" in capsys.readouterr().out


def test_cargo_target_hint_skipped_when_env_set(repo, monkeypatch, capsys):
    monkeypatch.setenv("CARGO_TARGET_DIR", str(repo / "mine"))
    assert create(repo, "f1") == 0
    assert not (repo / ".laiath" / "tmp" / "worktrees" / "f1" / ".laiath" / ".cargo-target").exists()
    assert "export CARGO_TARGET_DIR" not in capsys.readouterr().out
