# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""validation_status._probe_key ignores bytecode under <task>/scenarios."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import validation_status as vs  # noqa: E402


def test_probe_key_bytecode_ignored(tmp_path):
    td = tmp_path / "task"
    scen = td / "scenarios"
    scen.mkdir(parents=True)
    (td / "validation-testset.yaml").write_text("cases: []\n", encoding="utf-8")
    (scen / "drv.py").write_text("print(1)\n", encoding="utf-8")
    k0 = vs._probe_key(td, tmp_path)
    (scen / "__pycache__").mkdir()
    (scen / "__pycache__" / "drv.cpython-312.pyc").write_bytes(b"\x00\x01")
    (scen / "sub").mkdir()
    (scen / "sub" / "x.pyc").write_bytes(b"\x02")
    assert vs._probe_key(td, tmp_path) == k0


def test_probe_key_bytecode_source_change_moves_key(tmp_path):
    td = tmp_path / "task"
    scen = td / "scenarios"
    scen.mkdir(parents=True)
    (td / "validation-testset.yaml").write_text("cases: []\n", encoding="utf-8")
    (scen / "drv.py").write_text("print(1)\n", encoding="utf-8")
    k0 = vs._probe_key(td, tmp_path)
    (scen / "new.py").write_text("print(2)\n", encoding="utf-8")
    assert vs._probe_key(td, tmp_path) != k0
