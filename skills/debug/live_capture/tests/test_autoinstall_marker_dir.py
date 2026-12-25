# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`autoinstall._marker_dir` lives under the one cache root (`.laiath/cache/dbgtools`), with the old per-user dir as a read fallback."""
from pathlib import Path

import autoinstall as ai

CHECKOUT = Path(ai.__file__).resolve().parents[3]


def test_default_is_under_checkout_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("LAIATH_CACHE_DIR", raising=False)
    # a legacy dir that does not exist must not be chosen
    env = {"HOME": str(tmp_path / "home"), "XDG_CACHE_HOME": str(tmp_path / "xdg")}
    got = Path(ai._marker_dir(env, "linux"))
    assert got == CHECKOUT / ".laiath" / "cache" / "dbgtools" / "autoinstall"
    assert got.parent.is_dir()  # cache_dir creates the subdir


def test_env_override_wins(tmp_path):
    env = {"HOME": str(tmp_path / "home"), "LAIATH_CACHE_DIR": str(tmp_path / "c")}
    assert Path(ai._marker_dir(env, "linux")) == tmp_path / "c" / "dbgtools" / "autoinstall"


def test_process_env_override_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("LAIATH_CACHE_DIR", str(tmp_path / "p"))
    assert Path(ai._marker_dir({"HOME": str(tmp_path)}, "linux")) == tmp_path / "p" / "dbgtools" / "autoinstall"


def test_legacy_dir_used_when_new_absent(tmp_path):
    xdg = tmp_path / "xdg"
    (xdg / "laiath-dbgtools" / "autoinstall").mkdir(parents=True)
    env = {"XDG_CACHE_HOME": str(xdg), "LAIATH_CACHE_DIR": str(tmp_path / "fresh")}
    assert Path(ai._marker_dir(env, "linux")) == xdg / "laiath-dbgtools" / "autoinstall"


def test_new_dir_preferred_when_both_exist(tmp_path):
    xdg = tmp_path / "xdg"
    (xdg / "laiath-dbgtools").mkdir(parents=True)
    new = tmp_path / "c" / "dbgtools"
    new.mkdir(parents=True)
    env = {"XDG_CACHE_HOME": str(xdg), "LAIATH_CACHE_DIR": str(tmp_path / "c")}
    assert Path(ai._marker_dir(env, "linux")) == new / "autoinstall"


def test_marker_dir_does_not_mutate_os_environ(monkeypatch, tmp_path):
    monkeypatch.setenv("LAIATH_CACHE_DIR", str(tmp_path / "proc"))
    before = dict(ai.os.environ)
    got = Path(ai._marker_dir({"HOME": str(tmp_path), "LAIATH_CACHE_DIR": str(tmp_path / "inj")}, "linux"))
    assert got == tmp_path / "inj" / "dbgtools" / "autoinstall"
    assert dict(ai.os.environ) == before
