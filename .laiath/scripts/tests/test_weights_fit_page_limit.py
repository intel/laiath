# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""weights_fit.py compares the weights (plus KV) with the TTM page limit of the box (machine-facts `pages_limit`:
pages x page size), the translation-table limit on memory the GPU may map. Over it the verdict is no-fit even when
RAM, disk and the usable ceiling are unknown or large; an unreadable limit changes nothing."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import weights_fit as wf  # noqa: E402

# One "GiB" of the script is scaled to 1 MiB here so the fixture files stay small (the units are consistent).
GIB = 1024 ** 2
HOST = {"ram_gb": 64, "free_disk_gb": {"repo": 100, "weights_dir": 100}}
GPU = {"gpu": {"value": {"model": "B580", "memory_kind": "integrated (UMA)"}}}


def _pages(gib=None, status="known", page_size=4096, extra=None):
    if gib is None:
        return {"status": status, "value": extra or {}}
    return {"status": status, "value": {"pages": int(gib * GIB // page_size), "page_size_bytes": page_size,
                                        "unknown_fields": {}}}


@pytest.fixture(autouse=True)
def stub_probes(monkeypatch):
    monkeypatch.setattr(wf, "GIB", GIB)
    monkeypatch.setattr(wf, "probe_facts", lambda g: {"tensor_type_by_role": {"token_embd.weight": ["Q4_K"]}})
    monkeypatch.setattr(wf, "probe_model_info", lambda g, ctx: {"kv_bytes_per_token": {str(ctx): GIB // 2}})


def _run(tmp_path, pages, *extra, gib=4):
    gguf = tmp_path / "m.gguf"
    with open(gguf, "wb") as f:
        f.truncate(gib * GIB)
    (tmp_path / "intake.json").write_text(json.dumps({"gguf_path": str(gguf)}), encoding="utf-8")
    (tmp_path / "host-ready.json").write_text(json.dumps(HOST), encoding="utf-8")
    facts = dict(GPU)
    if pages is not None:
        facts["pages_limit"] = pages
    (tmp_path / "scope").mkdir()
    (tmp_path / "scope" / "machine-facts.json").write_text(json.dumps({"facts": facts}), encoding="utf-8")
    assert wf.main(["--task", str(tmp_path), *extra]) == 0
    return json.loads((tmp_path / "weights-fit.json").read_text(encoding="utf-8"))


def test_weights_over_the_page_limit_are_no_fit_without_a_ceiling(tmp_path):
    r = _run(tmp_path, _pages(2))
    assert r["verdict"] == "no-fit", r
    assert r["device"]["page_limit_gb"] == 2.0
    assert any("page limit" in x for x in r["reasons"]), r["reasons"]


def test_weights_plus_kv_over_the_page_limit_are_no_fit(tmp_path):
    r = _run(tmp_path, _pages(4.25), "--ctx", "4096", "--ceiling-gb", "30", "--ceiling-source", "profile")
    assert r["verdict"] == "no-fit", r
    assert any("page limit" in x and "weights+kv" in x for x in r["reasons"]), r["reasons"]


def test_weights_under_the_page_limit_still_fit(tmp_path):
    r = _run(tmp_path, _pages(96), "--ceiling-gb", "30", "--ceiling-source", "profile")
    assert r["verdict"] == "fit", r
    assert r["device"]["page_limit_gb"] == 96.0


def test_without_a_ceiling_a_roomy_page_limit_stays_unknown(tmp_path):
    r = _run(tmp_path, _pages(96))
    assert r["verdict"] == "unknown", r


@pytest.mark.parametrize("pages", [
    None,
    {"status": "unknown", "value": {}},
    {"status": "known", "value": {"applicable": False, "target_os": "windows"}},
    {"status": "known", "value": {"pages": 524288, "page_size_bytes": None, "unknown_fields": {"page_size": "x"}}},
])
def test_an_unreadable_or_inapplicable_limit_changes_nothing(tmp_path, pages):
    r = _run(tmp_path, pages, "--ceiling-gb", "30", "--ceiling-source", "profile")
    assert r["verdict"] == "fit", r
    assert r["device"]["page_limit_gb"] is None
    assert not any("page limit" in x for x in r["reasons"])


if __name__ == "__main__":
    unittest.main()
