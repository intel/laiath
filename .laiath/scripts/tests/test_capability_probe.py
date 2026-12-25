#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""capability_probe tests on synthetic GGUF fixtures (stdlib only)."""
from __future__ import annotations

import atexit
import json
import subprocess
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))

import capabilities  # noqa: E402
import gguf_fixture as gf  # noqa: E402

PROBE = SCRIPTS / "capability_probe.py"
EXPECTED = json.loads((HERE / "fixtures" / "expected_probe.json").read_text(encoding="utf-8"))


def row(name: str) -> None:
    print(f"probe {name} ok")


def run(path: Path, *extra: str) -> subprocess.CompletedProcess:
    # one bounded subprocess per call, no recursion
    return subprocess.run([sys.executable, str(PROBE), str(path), *extra],
                          capture_output=True, text=True, check=False)


def states(path: Path) -> dict:
    p = run(path)
    assert p.returncode == 0, p.stderr
    return {r["id"]: r for r in json.loads(p.stdout)["capabilities"]}


def custom(d: Path, name: str, meta: dict, tensors: list) -> Path:
    base = {"general.architecture": "x", "x.context_length": 8192}
    base.update(meta)
    return gf.write_gguf(d / name, base, tensors)


def main() -> int:
    d = Path(tempfile.mkdtemp())
    atexit.register(shutil.rmtree, d, True)
    A = gf.nemotron_shaped(d / "a.gguf")
    B = gf.dense_vision_mtp(d / "b.gguf")
    C = gf.minimal_dense(d / "c.gguf")
    toks = [f"t{i}" for i in range(12)]

    # tool-calling: template marker -> include; none -> n/a
    s = states(custom(d, "t1.gguf", {"tokenizer.chat_template": "<tool_call>"}, []))
    assert s["tool_calling"]["state"] == "include"
    s = states(custom(d, "t2.gguf", {"tokenizer.chat_template": "plain"}, []))
    assert s["tool_calling"]["state"] == "n/a"
    row("tool-calling")

    # thinking: both tokens needed
    both = custom(d, "k1.gguf", {"tokenizer.ggml.tokens": toks + ["<think>", "</think>"]}, [])
    one = custom(d, "k2.gguf", {"tokenizer.ggml.tokens": toks + ["<think>"]}, [])
    other = custom(d, "k3.gguf", {"tokenizer.ggml.tokens": toks + ["</think>"]}, [])
    assert states(both)["thinking"]["state"] == "include"
    assert states(one)["thinking"]["state"] == "n/a"
    assert states(other)["thinking"]["state"] == "n/a"
    row("thinking")

    # mtp: metadata key or nextn tensor
    assert states(custom(d, "m1.gguf", {"x.nextn_predict_layers": 1}, []))["mtp_spec"]["state"] == "include"
    assert states(custom(d, "m2.gguf", {}, ["blk.3.nextn.eh_proj.weight"]))["mtp_spec"]["state"] == "include"
    assert states(custom(d, "m3.gguf", {"x.nextn_predict_layers": 0}, ["blk.0.attn_q.weight"]))["mtp_spec"]["state"] == "n/a"
    row("mtp")

    # vision: v./mm. tensor, sibling mmproj, none
    # vision is a default capability: a signal drafts `include` with the signal as evidence, no signal stays n/a
    v1 = states(custom(d, "v1.gguf", {}, ["v.blk.0.w"]))["vision"]
    assert v1["state"] == "include" and v1["evidence"].startswith("gguf:"), v1
    assert states(custom(d, "v2.gguf", {}, ["mm.0.weight"]))["vision"]["state"] == "include"
    sub = d / "sib"
    sub.mkdir()
    main_g = custom(sub, "model.gguf", {}, ["blk.0.attn_q.weight"])
    assert states(main_g)["vision"]["state"] == "n/a"
    custom(sub, "mmproj-model.gguf", {"general.architecture": "clip"}, ["v.blk.0.w"])
    assert states(main_g)["vision"]["state"] == "include"
    row("vision")

    # context evidence carries the value
    assert "262144" in states(A)["long_context"]["evidence"]
    assert "131072" in states(B)["long_context"]["evidence"]
    row("context")

    # deterministic, include / n/a / opt-in excluded only, rows cover the graph ids
    o1, o2 = run(B).stdout, run(B).stdout
    assert o1 == o2 and o1
    for f in (A, B, C):
        rows = json.loads(run(f).stdout)["capabilities"]
        assert {r["state"] for r in rows} <= {"include", "n/a", "excluded"}
        assert {r["id"] for r in rows if r["state"] == "excluded"} <= {"turboquant_kv"}
        assert [r["id"] for r in rows] == sorted(capabilities.CAPABILITY_IDS)
    row("deterministic")

    # planned graph nodes probe n/a; 17 rows
    planned = {n["id"] for n in capabilities.load_graph()["nodes"] if n.get("status") == "planned"}
    assert planned == {"cascaded_decode"}, planned
    for f in (A, B, C):
        sf = states(f)
        assert len(sf) == 17, len(sf)
        assert all(sf[i]["state"] == "n/a" for i in planned), planned
        for i in ("moe_expert_offload", "chunk_prefill", "scheduler"):
            assert sf[i]["state"] == "include" and sf[i]["evidence_kind"] == "engine-graph", sf[i]
    row("planned-na")

    # expected rows, row for row
    def match(path: Path, key: str) -> None:
        got = {i: {"state": r["state"], "evidence": r["evidence"]} for i, r in states(path).items()}
        assert got == EXPECTED[key], (key, got)

    match(B, "dense_vision_mtp")
    for k in ("tool_calling", "thinking", "mtp_spec"):
        assert states(B)[k]["state"] == "include", k
    assert states(B)["vision"]["state"] == "include"  # default capability
    row("dense-vision-mtp")

    sc = states(C)
    for k in ("tool_calling", "thinking", "mtp_spec", "vision"):
        assert sc[k]["state"] == "n/a", k
    row("minimal-dense")

    match(A, "nemotron_shaped")
    row("nemotron-shaped")

    # unreadable GGUF -> exit 2
    bad = d / "bad.gguf"
    bad.write_bytes(b"nope")
    assert run(bad).returncode == 2
    assert run(d / "missing.gguf").returncode == 2

    # --roadmap
    out = json.loads(run(B, "--roadmap", "--platform", "p1").stdout)
    assert out["roadmap"] and out["platforms"][0]["id"] == "p1"

    # --facts: extra key only on request; states unchanged
    assert "facts" not in json.loads(run(A).stdout)
    fa = json.loads(run(A, "--facts").stdout)
    assert fa["capabilities"] == json.loads(run(A).stdout)["capabilities"]
    assert fa["facts"]["arch"] and isinstance(fa["facts"]["block_kinds"], dict)
    assert isinstance(fa["facts"]["tensor_types"], list) and fa["facts"]["tensor_types"]
    row("facts")

    # mixer kind: Mamba2 (ssm_d) vs gated delta net (ssm_alpha/ssm_beta, attn_qkv is not attention)
    mx = custom(d, "mx.gguf", {}, [
        "blk.0.ssm_d", "blk.0.ssm_in.weight",
        "blk.1.ssm_alpha.weight", "blk.1.ssm_beta.weight", "blk.1.attn_qkv.weight", "blk.1.ffn_gate_inp.weight",
        "blk.2.attn_q.weight", "blk.2.ffn_gate_inp.weight"])
    lk = json.loads(run(mx, "--facts").stdout)["facts"]["layer_kinds"]
    assert lk == "M" + "GE" + "AE", lk
    row("mixer-kind")

    # recurrent state bytes: a gated-delta-net layer adds (conv + recurrent) bytes like a Mamba layer; Mamba unchanged
    ssm = {"x.ssm.conv_kernel": 4, "x.ssm.inner_size": 16, "x.ssm.state_size": 8}
    gdn_only = custom(d, "gdn_only.gguf", ssm, ["blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight"])
    mam_only = custom(d, "mam_only.gguf", ssm, ["blk.0.ssm_d", "blk.0.ssm_in.weight"])
    sb_g = json.loads(run(gdn_only, "--model-info").stdout)["state_bytes"]
    sb_m = json.loads(run(mam_only, "--model-info").stdout)["state_bytes"]
    assert sb_m == (4 - 1) * (16 + 2 * 1 * 8) * 4 + 16 * 8 * 4, sb_m  # Mamba formula, one layer
    assert sb_g > 0 and sb_g == (4 - 1) * 16 * 4 + 16 * 8 * 4, sb_g
    row("gdn-state-bytes")

    # model-info: tied lm head (no output.weight) counts token_embd in full once more; untied does not
    tied = custom(d, "tied.gguf", {}, [("token_embd.weight", [8, 100], 0)])
    mi = json.loads(run(tied, "--model-info").stdout)
    # one row 8*4 = 32 + full logits matrix 800*4 = 3200; flops 2*800
    assert mi["weight_bytes_per_token"] == 3232 and mi["flops_per_token"] == 1600, mi
    untied = custom(d, "untied.gguf", {}, [("token_embd.weight", [8, 100], 0), ("output.weight", [8, 100], 0)])
    mu = json.loads(run(untied, "--model-info").stdout)
    assert mu["weight_bytes_per_token"] == 32 + 3200 and mu["flops_per_token"] == 1600, mu
    row("model-info-tied")

    # attention layer with a head_count list and no key_length: klen resolves to 0 -> approx
    att = custom(d, "att.gguf", {"x.attention.head_count": [4], "x.attention.head_count_kv": [2],
                                 "x.embedding_length": 64, "x.block_count": 1},
                 [("blk.0.attn_q.weight", [8, 8], 0)])
    ma = json.loads(run(att, "--model-info").stdout)
    assert ma["approx"] is True, ma
    row("model-info-klen0")

    # streaming & split shards: never reads trailing payload bytes; merges shard 00001..00002 tensor tables
    sh_dir = d / "sharded"
    sh_dir.mkdir()
    sh1 = custom(sh_dir, "Model-00001-of-00002.gguf",
                 {"general.architecture": "x", "x.context_length": 16384, "tokenizer.chat_template": "<tool_call>"},
                 [("token_embd.weight", [8, 100], 0), ("blk.0.attn_q.weight", [8, 8], 0)])
    sh2 = custom(sh_dir, "Model-00002-of-00002.gguf",
                 {"general.architecture": "x"},
                 [("blk.1.nextn.eh_proj.weight", [8, 8], 0), ("output.weight", [8, 100], 0)])
    with sh1.open("ab") as fh:
        fh.write(b"\xaa" * 65536)  # trailing payload bytes ignored by header stream reader
    sh_out = json.loads(run(sh_dir, "--facts", "--model-info").stdout if False else run(sh_dir, "--facts").stdout)
    sh_caps = {r["id"]: r for r in sh_out["capabilities"]}
    assert sh_caps["tool_calling"]["state"] == "include", sh_caps
    assert sh_caps["mtp_spec"]["state"] == "include", sh_caps  # nextn tensor comes from shard 2!
    sh_mi = json.loads(run(sh1, "--model-info").stdout)
    assert sh_mi["weight_bytes_per_token"] == 32 + 256 + 256 + 3200, sh_mi  # output.weight on shard 2 prevents false tied double-count
    # incomplete split shard set (missing shard 2 of 3) must fail unreadable with exit 2
    inc_dir = d / "incomplete_sharded"
    inc_dir.mkdir()
    inc1 = custom(inc_dir, "Model-00001-of-00003.gguf", {"general.architecture": "x"}, [])
    assert run(inc1).returncode == 2
    row("split-shards-streaming")

    print("ALL SUITES OK")
    return 0


def test_capability_probe_suite() -> None:
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
