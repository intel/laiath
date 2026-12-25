# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A local case command sees the running venv interpreter directory first on PATH (once); no change outside a venv."""
import os
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import laiath_tmp  # noqa: E402
import validation_status  # noqa: E402


def _case_env(monkeypatch, in_venv: bool, path: str) -> dict:
    monkeypatch.setattr(sys, "base_prefix", sys.prefix + ("-base" if in_venv else ""))
    monkeypatch.setenv("PATH", path)
    with tempfile.TemporaryDirectory(dir=laiath_tmp.base()) as d:
        runs = Path(d)
        _cap, _live, env = validation_status._make_watch(
            runs, runs, runs, "n", "C1", "tag", runs / "l.log", "cpu", None, "true")
    return env


def test_venv_dir_first_once(monkeypatch):
    vdir = os.path.dirname(sys.executable)
    env = _case_env(monkeypatch, True, os.pathsep.join(["/usr/bin", vdir, "/bin"]))
    parts = env["PATH"].split(os.pathsep)
    assert parts[0] == vdir
    assert parts.count(vdir) == 1
    assert parts[1:] == ["/usr/bin", "/bin"]


def test_no_venv_path_untouched(monkeypatch):
    env = _case_env(monkeypatch, False, os.pathsep.join(["/usr/bin", "/bin"]))
    assert env["PATH"] == os.pathsep.join(["/usr/bin", "/bin"])
