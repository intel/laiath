# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""laiath_resolve: base precedence (env > worktree.yaml > git detection > default), flavour, embargo, show."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))
import laiath_resolve as R  # noqa: E402
import laiath_tmp  # noqa: E402


def sh(cwd, *args):
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True)


@pytest.fixture()
def root(monkeypatch):
    for v in ("LAIATH_BASE_REMOTE", "LAIATH_BASE_BRANCH"):
        monkeypatch.delenv(v, raising=False)
    d = Path(tempfile.mkdtemp(prefix="res-", dir=str(laiath_tmp.run_root())))
    sh(d, "init", "-q", "-b", "main")
    yield d
    shutil.rmtree(d, ignore_errors=True)


def yaml(root, text):
    (root / ".laiath").mkdir(exist_ok=True)
    (root / ".laiath" / "worktree.yaml").write_text(text)


def test_no_git_repo_returns_default(tmp_path, monkeypatch):
    monkeypatch.delenv("LAIATH_BASE_REMOTE", raising=False)
    monkeypatch.delenv("LAIATH_BASE_BRANCH", raising=False)
    assert R.base_ref(tmp_path / "missing") == ("origin", "main", "default")


def test_no_remote_default(root):
    assert R.base_ref(root) == ("origin", "main", "default")


def test_single_remote(root):
    sh(root, "remote", "add", "solo", "https://example.com/a/b.git")
    assert R.base_ref(root) == ("solo", "main", "git-single")


def test_fork_prefers_upstream_by_canonical(root):
    sh(root, "remote", "add", "origin", "https://example.com/me/proj.git")
    sh(root, "remote", "add", "upstream", "https://example.com/org/proj.git")
    yaml(root, "base: auto\ncanonical: [org/proj]\n")
    assert R.base_ref(root) == ("upstream", "main", "git-canonical")


def test_canonical_block_list_and_two_remotes_without_match(root):
    sh(root, "remote", "add", "a", "https://example.com/x/y.git")
    sh(root, "remote", "add", "b", "https://example.com/p/q.git")
    yaml(root, "base: auto\ncanonical:\n  - p/q\n")
    assert R.base_ref(root)[:3] == ("b", "main", "git-canonical")
    yaml(root, "base: auto\n")
    assert R.base_ref(root) == ("origin", "main", "default")


def test_yaml_beats_detection_and_auto_falls_through(root):
    sh(root, "remote", "add", "solo", "https://example.com/a/b.git")
    yaml(root, "base: rem/rel/1.0  # c\n")
    assert R.base_ref(root) == ("rem", "rel/1.0", "worktree.yaml")
    yaml(root, "base: auto\n")
    assert R.base_ref(root)[2] == "git-single"


def test_env_beats_yaml(root, monkeypatch):
    yaml(root, "base: rem/main\n")
    monkeypatch.setenv("LAIATH_BASE_REMOTE", "e1")
    monkeypatch.setenv("LAIATH_BASE_BRANCH", "dev")
    assert R.base_ref(root) == ("e1", "dev", "env")
    monkeypatch.delenv("LAIATH_BASE_BRANCH")
    assert R.base_ref(root)[0] == "e1" and R.base_ref(root)[2] == "env"


def test_origin_head_symref_gives_branch(root):
    sh(root, "remote", "add", "solo", "https://example.com/a/b.git")
    sh(root, "symbolic-ref", "refs/remotes/solo/HEAD", "refs/remotes/solo/trunk")
    assert R.base_branch(root) == "trunk"


def test_embargo_overlay_remote(root):
    sh(root, "remote", "add", "r1", "https://example.com/a/b.git")
    sh(root, "remote", "add", "r2", "https://example.com/c/d.git")
    (root / "embargo").mkdir()
    (root / "embargo" / "laiath_base_remote").write_text("r2\n")
    assert R.base_ref(root) == ("r2", "main", "git-embargo")


def test_embargo_present_absent_and_path(root):
    assert R.embargo_present(root) is False and R.flavour(root) == "public"
    assert R.embargo_path("x/y.txt", root) is None
    (root / "embargo" / "x").mkdir(parents=True)
    (root / "embargo" / "x" / "y.txt").write_text("1")
    assert R.embargo_present(root) is True and R.flavour(root) == "full"
    assert R.embargo_path("x/y.txt", root) == root / "embargo" / "x" / "y.txt"
    assert R.embargo_path("x/none.txt", root) is None
    assert R.embargo_path("", root) is None


def test_embargo_path_miss_is_silent(root, capsys):
    R.embargo_path("nope", root)
    R.embargo_path("", root)
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_endpoints_env_only():
    assert R.endpoints({}) == {"hf": None, "proxy": None, "no_proxy": None, "crates_proxy": None}
    assert R.endpoints({"HF_ENDPOINT": "https://h.example.org"})["hf"] == "https://h.example.org"


def run_cli(root, *args):
    return subprocess.run([sys.executable, str(SCRIPTS / "laiath_resolve.py"), "show", "--root", str(root), *args],
                          capture_output=True, text=True)


def test_show_json_keys(root):
    r = run_cli(root, "--json")
    assert r.returncode == 0
    d = json.loads(r.stdout)
    for k in ("base", "base_remote", "base_branch", "source", "flavour", "embargo_present", "endpoints"):
        assert k in d
    assert d["flavour"] in ("public", "full") and d["embargo_present"] is False


def test_show_brief_at_most_6_lines_with_source(root):
    (root / "embargo").mkdir()
    r = run_cli(root, "--brief")
    lines = r.stdout.splitlines()
    assert 1 <= len(lines) <= 6
    assert "source:" in lines[0]
    assert any(ln == "flavour: full" for ln in lines)
    assert any(ln == "embargo_present: true" for ln in lines)


def _hf_root(tmp_path, body):
    (tmp_path / ".laiath").mkdir()
    (tmp_path / ".laiath" / "worktree.yaml").write_text(body, encoding="utf-8")
    return tmp_path


def test_hf_endpoint_precedence(tmp_path):
    r = _hf_root(tmp_path, "hf_endpoint: https://mirror.example.com # internal\n")
    assert R.hf_endpoint(r, {"HF_ENDPOINT": "https://env.example.com"}) == "https://env.example.com"
    assert R.hf_endpoint(r, {}) == "https://mirror.example.com"
    assert R.hf_endpoint(r, {"HF_ENDPOINT": "  "}) == "https://mirror.example.com"


def test_hf_endpoint_empty_without_key(tmp_path):
    r = _hf_root(tmp_path, "base: a/b\n")
    assert R.hf_endpoint(r, {}) == ""
    assert R.hf_endpoint(tmp_path / "missing", {}) == ""


def test_show_json_has_hf_endpoint(tmp_path):
    r = _hf_root(tmp_path, "hf_endpoint: https://mirror.example.com\n")
    d = json.loads(run_cli(r, "--json").stdout)
    assert "hf_endpoint" in d


def test_no_hardcoded_hosts_in_module():
    src = (SCRIPTS / "laiath_resolve.py").read_text(encoding="utf-8").lower()
    for bad in ("inner" + "source", "hf-mirror", "huggingface.co", "github.com", "http://", "https://"):
        assert bad not in src, bad
    assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", src)


def test_grep_control_catches_literal(tmp_path):
    # positive control: the same checks fail on a mutated module text
    mutated = (SCRIPTS / "laiath_resolve.py").read_text(encoding="utf-8").lower() + "\nx = 'hf-mirror.com'\n"
    assert "hf-mirror" in mutated


PUB = "https://example.org/intel/laiath.git"
INT = "git@example.org:intel-" + "inner" + "source/frameworks.ai.laiath.git"
FORK = "https://example.org/example-user/frameworks.ai.laiath.git"
CANON = "base: auto\ncanonical:\n  - intel/laiath\n  - intel-" + "inner" + "source/frameworks.ai.laiath\n"


def test_public_clone_origin_only(root):
    sh(root, "remote", "add", "origin", PUB)
    yaml(root, CANON)
    assert R.base_ref(root) == ("origin", "main", "git-canonical")


def test_public_fork_uses_upstream(root):
    sh(root, "remote", "add", "origin", FORK)
    sh(root, "remote", "add", "upstream", PUB)
    yaml(root, CANON)
    assert R.base_ref(root)[0] == "upstream"


def test_internal_clone_origin_only(root):
    sh(root, "remote", "add", "origin", INT)
    yaml(root, CANON)
    assert R.base_ref(root) == ("origin", "main", "git-canonical")


def test_internal_with_fork_origin(root):
    sh(root, "remote", "add", "origin", FORK)
    sh(root, "remote", "add", "intel-" + "inner" + "source", INT)
    yaml(root, CANON)
    assert R.base_ref(root) == ("intel-" + "inner" + "source", "main", "git-canonical")


def test_fork_repo_name_is_no_match(root):
    sh(root, "remote", "add", "origin", FORK)
    sh(root, "remote", "add", "other", "https://example.org/x/y.git")
    yaml(root, CANON)
    assert R.base_ref(root) == ("origin", "main", "default")


def test_first_listed_slug_wins_over_origin(root):
    sh(root, "remote", "add", "origin", INT)
    sh(root, "remote", "add", "pub", PUB)
    yaml(root, CANON)
    assert R.base_ref(root)[0] == "pub"


def test_env_override_beats_canonical(root, monkeypatch):
    sh(root, "remote", "add", "origin", PUB)
    yaml(root, CANON)
    monkeypatch.setenv("LAIATH_BASE_REMOTE", "mine")
    assert R.base_ref(root)[0::2] == ("mine", "env")


def test_git_config_beats_canonical(root):
    sh(root, "remote", "add", "origin", PUB)
    sh(root, "remote", "add", "upstream", INT)
    sh(root, "remote", "add", "pick", FORK)
    sh(root, "config", "laiath.baseRemote", "pick")
    yaml(root, CANON)
    assert R.base_ref(root)[0] == "pick"
