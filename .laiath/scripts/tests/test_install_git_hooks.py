# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""install_git_hooks: install/check/uninstall on a temp repo; the pre-commit hook follows the scanner's exit code."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
REPO = SCRIPTS.parent.parent
sys.path.insert(0, str(SCRIPTS))
import install_git_hooks as H  # noqa: E402
import laiath_tmp  # noqa: E402

SEED = "-----BEGIN RSA PRIV" + "ATE KEY-----\n"  # matches a precommit-blocking catalog rule, written split so this file stays clean


def sh(cwd, *args, env=None):
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=False, env=env)


@pytest.fixture()
def repo(monkeypatch):
    monkeypatch.delenv("LAIATH_OSS_SCAN_ROLLOUT", raising=False)
    d = Path(tempfile.mkdtemp(prefix="hooks-", dir=str(laiath_tmp.run_root())))
    sh(d, "init", "-q", "-b", "main")
    sh(d, "config", "user.email", "t@example.invalid")
    sh(d, "config", "user.name", "t")
    (d / "tools" / "githooks").mkdir(parents=True)
    shutil.copy(REPO / "tools" / "githooks" / "pre-commit", d / "tools" / "githooks" / "pre-commit")
    (d / "tools" / "githooks" / "pre-commit").chmod(0o755)
    (d / ".laiath" / "scripts").mkdir(parents=True)
    for name in ("scan_refs.py", "oss_catalog.py", "laiath_resolve.py"):
        shutil.copy(SCRIPTS / name, d / ".laiath" / "scripts" / name)
    (d / "docs" / "harness").mkdir(parents=True)
    shutil.copy(REPO / "docs" / "harness" / "oss-parity-catalog.yaml", d / "docs" / "harness" / "oss-parity-catalog.yaml")
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_install_check_uninstall_roundtrip(repo):
    assert H.main(["--check", "--root", str(repo)]) == 1
    assert H.main(["install", "--root", str(repo)]) == 0
    assert H.main(["install", "--root", str(repo)]) == 0  # idempotent
    assert H.main(["--check", "--root", str(repo)]) == 0
    assert sh(repo, "config", "--local", "--get", "core.hooksPath").stdout.strip() == "tools/githooks"
    assert H.main(["--uninstall", "--root", str(repo)]) == 0
    assert H.main(["--check", "--root", str(repo)]) == 1
    assert sh(repo, "config", "--local", "--get", "core.hooksPath").returncode != 0


def test_foreign_hooks_path_is_not_overwritten(repo):
    sh(repo, "config", "--local", "core.hooksPath", "other/hooks")
    assert H.main(["install", "--root", str(repo)]) == 1
    assert H.main(["--uninstall", "--root", str(repo)]) == 1
    assert sh(repo, "config", "--local", "--get", "core.hooksPath").stdout.strip() == "other/hooks"


def test_install_needs_the_hook_file(repo):
    (repo / "tools" / "githooks" / "pre-commit").unlink()
    assert H.main(["install", "--root", str(repo)]) == 2


def _stage(repo, text):
    (repo / "notes.md").write_text(text)
    sh(repo, "add", "notes.md")


def _hook(repo, rollout=None):
    env = dict(os.environ)
    env.pop("LAIATH_OSS_SCAN_ROLLOUT", None)
    if rollout:
        env["LAIATH_OSS_SCAN_ROLLOUT"] = rollout
    return subprocess.run(["sh", str(repo / "tools" / "githooks" / "pre-commit")], cwd=str(repo), env=env,
                          capture_output=True, text=True, check=False)


def test_precommit_clean_staged_file_passes(repo):
    _stage(repo, "plain words\n")
    r = _hook(repo)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ref:" not in r.stdout


def test_precommit_seeded_hit_warns_by_default_and_blocks_on_request(repo):
    _stage(repo, SEED)
    r = _hook(repo)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ref: notes.md:1: secret-private-key-header" in r.stdout
    r = _hook(repo, "block")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "ref: notes.md:1: secret-private-key-header" in r.stdout
    assert "--no-verify" in r.stdout


def test_precommit_does_nothing_without_the_scanner(repo):
    (repo / ".laiath" / "scripts" / "scan_refs.py").unlink()
    _stage(repo, SEED)
    r = _hook(repo, "block")
    assert r.returncode == 0 and r.stdout == ""


def test_precommit_runs_through_git_commit_once_installed(repo):
    assert H.main(["install", "--root", str(repo)]) == 0
    _stage(repo, SEED)
    env = dict(os.environ, LAIATH_OSS_SCAN_ROLLOUT="block")
    r = sh(repo, "commit", "-q", "-m", "x", env=env)
    assert r.returncode != 0
    assert "ref: notes.md:1: secret-private-key-header" in r.stdout + r.stderr
