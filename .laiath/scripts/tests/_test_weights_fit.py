#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Selftest for weights_fit.py: temp task dirs, fixture JSONs, capability_probe stubbed. Prints `weights_fit <row> ok`."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str((HERE / "..").resolve()))
import weights_fit as wf  # noqa: E402

GIB = 1024 ** 3


def _stub_facts(g):
    return {"tensor_type_by_role": {"blk.N.ffn_up.weight": ["Q4_K"], "token_embd.weight": ["Q6_K", "Q4_K"]}}


def _stub_info(g, ctx):
    return {"kv_bytes_per_token": {str(ctx): GIB // 2}}


wf.probe_facts = _stub_facts
wf.probe_model_info = _stub_info


def _task(tmp, host=None, facts=None, intake=True, gib=4):
    t = Path(tmp)
    g = t / "m.gguf"
    with open(g, "wb") as f:
        f.truncate(gib * GIB)  # sparse
    if intake:
        (t / "intake.json").write_text(json.dumps({"gguf_path": str(g), "sha256": "abc"}), encoding="utf-8")
    if host is not None:
        (t / "host-ready.json").write_text(json.dumps(host), encoding="utf-8")
    if facts is not None:
        (t / "scope").mkdir(exist_ok=True)
        (t / "scope" / "machine-facts.json").write_text(json.dumps(facts), encoding="utf-8")
    return t, g


def _run(t, *extra):
    rc = wf.main(["--task", str(t), *extra])
    out = t / "weights-fit.json"
    return rc, json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None


HOST = {"ram_gb": 64, "free_disk_gb": {"repo": 100, "weights_dir": 100}}
FACTS = {"facts": {"gpu": {"value": {"model": "B580", "memory_kind": "integrated (UMA)"}},
                   "gpu_memory": {"value": {"total_memory": 32 * GIB}}}}


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        t, _ = _task(d, host={**HOST, "ram_gb": 2}, facts=FACTS)
        rc, r = _run(t, "--ceiling-gb", "30", "--ceiling-source", "profile")
        assert rc == 0 and r["verdict"] == "no-fit" and any("RAM" in x for x in r["reasons"]), r
        print("weights_fit no-fit-ram ok")
    with tempfile.TemporaryDirectory() as d:
        t, _ = _task(d, host={"ram_gb": 64, "free_disk_gb": {"repo": 100, "weights_dir": 1}}, facts=FACTS)
        rc, r = _run(t)
        assert r["verdict"] == "no-fit" and any("disk" in x for x in r["reasons"]), r
        print("weights_fit no-fit-disk ok")
    with tempfile.TemporaryDirectory() as d:
        t, _ = _task(d, host=HOST, facts=FACTS)
        rc, r = _run(t)
        dev = r["device"]
        assert r["verdict"] == "unknown" and dev["usable_ceiling_gb"] == "[needs-measurement]", r
        assert dev["ceiling_source"] == "needs-measurement" and dev["memory_total_gb"] == 32.0, dev
        print("weights_fit unknown-no-ceiling ok")
    with tempfile.TemporaryDirectory() as d:
        t, g = _task(d, host=HOST, facts=FACTS)
        rc, r = _run(t, "--ceiling-gb", "30", "--ceiling-source", "profile", "--ctx", "4096")
        assert r["verdict"] == "fit" and r["kv_estimate_gb"] == 0.5, r
        assert r["gguf"]["sha256"] == "abc" and r["gguf"]["quant_types"] == {"Q4_K": 2, "Q6_K": 1}, r["gguf"]
        assert r["gguf"]["size_bytes"] == 4 * GIB and r["weights_dir_free_gb"] == 100
        rc, r = _run(t, "--ceiling-gb", "4.2", "--ceiling-source", "profile", "--ctx", "4096")
        assert r["verdict"] == "no-fit", r  # 4 + 0.5 > 4.2
        print("weights_fit fit-with-ceiling ok")
    with tempfile.TemporaryDirectory() as d:
        t, _ = _task(d, host=None, facts=FACTS)
        rc, r = _run(t, "--ceiling-gb", "30", "--ceiling-source", "profile")
        assert r["verdict"] == "unknown" and r["host"]["ram_gb"] is None, r
        assert any("host_ready.py" in x for x in r["reasons"]), r
        print("weights_fit unknown-no-host ok")
    with tempfile.TemporaryDirectory() as d:
        t, _ = _task(d, host=HOST, intake=False)
        rc, r = _run(t)
        assert rc == 2 and r is None
        print("weights_fit missing-gguf ok")
    with tempfile.TemporaryDirectory() as d:
        t, g = _task(d, host=HOST)
        rc, r = _run(t, "--gguf", str(g))
        assert rc == 0 and r["device"]["memory_total_gb"] is None
        assert {"schema", "gguf", "weights_dir_free_gb", "host", "device", "verdict", "reasons"} <= set(r), r
        assert r["schema"] == "laiath.weights-fit/v1" and "kv_estimate_gb" not in r
        assert {"path", "size_bytes", "quant_types"} <= set(r["gguf"])
        assert {"platform_id", "gpu_model", "facts_known", "memory_total_gb", "usable_ceiling_gb", "ceiling_source"} <= set(r["device"])
        print("weights_fit schema ok")
    KNOWN = {"facts": {"gpu": {"status": "known", "value": {"model": "B580", "memory_kind": "integrated (UMA)"}},
                       "gpu_memory": {"value": {"total_memory": 32 * GIB}}}}
    with tempfile.TemporaryDirectory() as d:
        t, _ = _task(d, host=HOST, facts=KNOWN)
        rc, r = _run(t, "--platform", "ptl-local")
        dev = r["device"]
        assert dev["platform_id"] == "ptl-local" and dev["gpu_model"] == "B580" and dev["facts_known"] is True, dev
        assert not any("gpu facts unknown" in x for x in r["reasons"]), r
        (t / "scope").mkdir(exist_ok=True)
        (t / "scope" / "scope.json").write_text(json.dumps({"platforms": [{"id": "from-scope"}]}), encoding="utf-8")
        rc, r = _run(t)
        assert r["device"]["platform_id"] == "from-scope", r["device"]
        (t / "scope" / "scope.json").write_text(json.dumps({"platforms": [{"id": "a"}, {"id": "b"}]}), encoding="utf-8")
        rc, r = _run(t)
        assert r["device"]["platform_id"] is None, r["device"]
        assert any("declared platform ambiguous or absent: pass --platform" in x for x in r["reasons"]), r
        print("weights_fit declared-platform ok")
    with tempfile.TemporaryDirectory() as d:
        t, _ = _task(d, host=HOST, facts=FACTS)  # gpu status missing -> not known
        (t / "platforms-input.json").write_text(json.dumps([{"id": "from-input"}]), encoding="utf-8")
        rc, r = _run(t)
        dev = r["device"]
        assert dev["platform_id"] == "from-input" and dev["facts_known"] is False and dev["gpu_model"] == "B580", dev
        assert any("gpu facts unknown in machine-facts.json" in x for x in r["reasons"]), r
        assert dev["memory_total_gb"] == 32.0, dev
        print("weights_fit facts-unknown ok")
    with tempfile.TemporaryDirectory() as d:  # I-17: a bare re-run must not drop a recorded ceiling
        t, _ = _task(d, host=HOST, facts=FACTS)
        rc, r = _run(t, "--ceiling-gb", "30", "--ceiling-source", "measured:test")
        assert rc == 0 and r["device"]["usable_ceiling_gb"] == 30.0, r
        rc, r = _run(t)
        assert rc == 3, rc
        assert r["device"]["usable_ceiling_gb"] == 30.0 and r["device"]["ceiling_source"] == "measured:test", r
        rc, r = _run(t, "--force")
        assert rc == 0 and r["device"]["usable_ceiling_gb"] == "[needs-measurement]", r
        print("weights_fit ceiling-kept ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
