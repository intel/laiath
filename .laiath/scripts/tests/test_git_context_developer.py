# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Session context: a repo with no developer file falls back to the git identity."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".laiath" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from common.git_context import get_context_text  # noqa: E402


def _git(cwd, *a):
    subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True)


@pytest.fixture
def clean_env(tmp_path, monkeypatch):
    """No global git identity and no login name in the environment."""
    empty = tmp_path / "empty-gitconfig"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("USER", raising=False)
    monkeypatch.delenv("USERNAME", raising=False)
    monkeypatch.delenv("LOGNAME", raising=False)
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    (root / ".laiath").mkdir()
    return root


def test_git_identity_is_the_default_developer(clean_env):
    _git(clean_env, "config", "user.name", "Ada Lovelace")
    text = get_context_text(clean_env)
    assert "ERROR: Not initialized" not in text
    assert "Name: Ada Lovelace" in text
    assert "## GIT STATUS" in text


def test_default_developer_names_the_persist_command(clean_env):
    _git(clean_env, "config", "user.name", "Ada Lovelace")
    text = get_context_text(clean_env)
    line = next(l for l in text.splitlines() if l.startswith("Name: "))
    assert "default from git config" in line
    assert "init_developer.py" in line


def test_login_name_is_the_second_fallback(clean_env, monkeypatch):
    monkeypatch.setenv("USER", "builder")
    text = get_context_text(clean_env)
    assert "ERROR: Not initialized" not in text
    assert "Name: builder" in text


def test_no_identity_anywhere_keeps_the_error(clean_env):
    text = get_context_text(clean_env)
    assert "ERROR: Not initialized" in text


def test_initialized_developer_wins_over_git_identity(clean_env):
    _git(clean_env, "config", "user.name", "Ada Lovelace")
    (clean_env / ".laiath" / ".developer").write_text("name=zed\n", encoding="utf-8")
    text = get_context_text(clean_env)
    assert "Name: zed" in text
    assert "Ada Lovelace" not in text
