# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""weights_fit.py: when host-ready.json holds no weights-dir disk value and the target is this box, the free space of
the GGUF's own folder stands in for it. The stand-in only feeds the no-fit direction: a fit still needs the weights-dir
value from host-ready.json (a mounted network volume may report space that mmap does not honour)."""

from __future__ import annotations

import json
import shutil
import sys
from collections import namedtuple
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import weights_fit as wf  # noqa: E402

# One "GiB" of the script is scaled to 1 MiB here so the fixture files stay small (the units are consistent).
GIB = 1024 ** 2
Usage = namedtuple("Usage", "total used free")


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    monkeypatch.setattr(wf, "GIB", GIB)
    monkeypatch.setattr(wf, "probe_facts", lambda g: {"tensor_type_by_role": {"token_embd.weight": ["Q4_K"]}})
    monkeypatch.setattr(wf, "probe_model_info", lambda g, ctx: {"kv_bytes_per_token": {str(ctx): GIB // 2}})


def _run(tmp_path, monkeypatch, free_units, *extra, exec_kind="local", host_disk=None, gib=4):
    gguf = tmp_path / "m.gguf"
    with open(gguf, "wb") as f:
        f.truncate(gib * GIB)
    (tmp_path / "intake.json").write_text(json.dumps({"gguf_path": str(gguf)}), encoding="utf-8")
    host = {"ram_gb": 64, "free_disk_gb": {"repo": 100, **(host_disk or {})}, "target": {"exec": exec_kind}}
    (tmp_path / "host-ready.json").write_text(json.dumps(host), encoding="utf-8")
    seen = []

    def fake_usage(p):
        seen.append(Path(p))
        return Usage(100 * GIB, 0, int(free_units * GIB))

    monkeypatch.setattr(shutil, "disk_usage", fake_usage)
    assert wf.main(["--task", str(tmp_path), *extra]) == 0
    return json.loads((tmp_path / "weights-fit.json").read_text(encoding="utf-8")), seen, gguf


def test_missing_weights_dir_disk_uses_the_gguf_folder_and_can_say_no_fit(tmp_path, monkeypatch):
    r, seen, gguf = _run(tmp_path, monkeypatch, 2)
    assert r["verdict"] == "no-fit", r
    assert seen == [gguf.parent]
    assert any("gguf folder" in x for x in r["reasons"]), r["reasons"]


def test_the_fallback_never_claims_a_fit(tmp_path, monkeypatch):
    r, _, _ = _run(tmp_path, monkeypatch, 50, "--ceiling-gb", "30", "--ceiling-source", "profile")
    assert r["verdict"] == "unknown", r
    assert any("free weights-dir disk" in x and "missing" in x for x in r["reasons"]), r["reasons"]


def test_a_remote_target_gets_no_fallback(tmp_path, monkeypatch):
    r, seen, _ = _run(tmp_path, monkeypatch, 2, exec_kind="remote")
    assert r["verdict"] == "unknown", r
    assert seen == []
    assert not any("gguf folder" in x for x in r["reasons"])


def test_a_host_ready_value_wins_over_the_fallback(tmp_path, monkeypatch):
    r, seen, _ = _run(tmp_path, monkeypatch, 2, "--ceiling-gb", "30", "--ceiling-source", "profile",
                      host_disk={"weights_dir": 100})
    assert r["verdict"] == "fit", r
    assert seen == []
