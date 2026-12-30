#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""roofline_basis and capability_probe --model-info tests (stdlib only; one bounded subprocess per call)."""
from __future__ import annotations

import atexit
import math
import json
import subprocess
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
sys.path.insert(0, str(HERE))

import gguf_fixture as gf  # noqa: E402

RB = SCRIPTS / "roofline_basis.py"
PROBE = SCRIPTS / "capability_probe.py"
TARGET = {"os": "windows", "exec_target": {"kind": "local", "ref": None}}

# exact stdout of the base 85ab04633 capability_probe.py for the no-loop fixture below (--model-info --ctx 100)
NONLOOPED_PRE_CHANGE = """\
{
 "approx": false,
 "arch": "x",
 "attn_flops_per_kv_pos": 1024,
 "flops_per_token": 13568,
 "gemm_flops_per_token": 768,
 "glue_bytes_per_token": 10176,
 "glue_replicated_bytes_per_token": 4352,
 "hidden_size": 64,
 "kv_bytes_per_pos": 512,
 "kv_bytes_per_token": {
  "100": 51200
 },
 "layer_weight_bytes": 1024,
 "lm_head_bytes": 6800,
 "lm_head_flops": 12800,
 "model_info_version": 3,
 "moe_flops_per_token": 256,
 "moe_total_bytes": 2048,
 "moe_weight_bytes_per_token": 512,
 "n_layers": 4,
 "state_bytes": 0,
 "state_flops_per_token": 0,
 "tp_allreduce_bytes_per_token": 1024,
 "weight_bytes_per_token": 8404
}
"""


def row(name: str) -> None:
    print(f"roofline {name} ok")


def run(script: Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True, check=False)


def close(a, b, tol=1e-6):
    return abs(a - b) <= abs(b) * tol


def _check_rounds_by_ctx(rb, out, sp, spec, mi2) -> None:
    """rounds_by_ctx: tokens/rounds replaces 1+sum(accept) at its ctx only; bad entries and unmatched keys refuse."""
    def go(rbc, *ctx):
        sp.write_text(json.dumps(dict(spec, draft_kv_bytes={"2048": 0, "1024": 0}, rounds_by_ctx=rbc)),
                      encoding="utf-8")
        return rb(*[a for c in ctx for a in ("--ctx", c)], "--spec-info", sp, info=mi2)

    mi2.write_text(json.dumps({"weight_bytes_per_token": 1337837568, "flops_per_token": 5008916480,
                               "kv_bytes_per_token": {"1024": 29360128, "2048": 58720256}}), encoding="utf-8")
    ent = {"completion_tokens": 600, "rounds": 200, "run": "x"}
    p = go({"2048": ent}, 2048, 1024)
    assert p.returncode == 0, p.stderr
    pts = {x["ctx"]: x for x in json.loads(out.read_text())["points"]}
    assert close(pts[2048]["spec_e_tokens"], 3.0)
    assert close(pts[2048]["spec_decode_bound_raw_tok_s"], 3.0 * 105.707e9 / pts[2048]["spec_round_bytes"])
    assert close(pts[1024]["spec_e_tokens"], 1 + 0.6883 + 0.4952 + 0.3824)
    for bad, why in (({"2048": dict(ent, rounds=0)}, "rounds 0"), ({"2048": dict(ent, rounds=100)}, "E > 1+K"),
                     ({"4096": ent}, "unmatched key")):
        p = go(bad, 2048)
        assert p.returncode == 2 and "rounds_by_ctx" in p.stderr, (why, p.returncode, p.stderr)
    row("rounds-by-ctx")


def _check_rounds_by_ctx_offload(rb, out, sp, spec, mi2) -> None:
    """rounds_by_ctx_offload: own E and bound per ctx, resident keys untouched, absent ctx gets none; bad entries refuse."""
    def go(rbc, *ctx, resident=None):
        extra = {"rounds_by_ctx": resident} if resident else {}
        sp.write_text(json.dumps(dict(spec, draft_kv_bytes={"2048": 0, "1024": 0}, rounds_by_ctx_offload=rbc,
                                      **extra)), encoding="utf-8")
        return rb(*[a for c in ctx for a in ("--ctx", c)], "--spec-info", sp, info=mi2)

    mi2.write_text(json.dumps({"weight_bytes_per_token": 1337837568, "flops_per_token": 5008916480,
                               "kv_bytes_per_token": {"1024": 29360128, "2048": 58720256}}), encoding="utf-8")
    ent = {"completion_tokens": 500, "rounds": 200, "run": "x"}
    res = {"2048": {"completion_tokens": 600, "rounds": 200, "run": "x"}}
    p = go({"2048": ent}, 2048, 1024, resident=res)
    assert p.returncode == 0, p.stderr
    pts = {x["ctx"]: x for x in json.loads(out.read_text())["points"]}
    assert close(pts[2048]["spec_offload_e_tokens"], 2.5)
    assert close(pts[2048]["spec_offload_decode_bound_raw_tok_s"], 2.5 * 105.707e9 / pts[2048]["spec_round_bytes"])
    assert close(pts[2048]["spec_offload_decode_min_tok_s"], 0.65 * pts[2048]["spec_offload_decode_bound_tok_s"])
    assert not any(k.startswith("spec_offload") for k in pts[1024]), pts[1024]
    assert close(pts[2048]["spec_e_tokens"], 3.0)
    sp.write_text(json.dumps(dict(spec, draft_kv_bytes={"2048": 0, "1024": 0}, rounds_by_ctx=res)), encoding="utf-8")
    rb("--ctx", 2048, "--spec-info", sp, info=mi2)
    base = {x["ctx"]: x for x in json.loads(out.read_text())["points"]}[2048]
    assert all(base[k] == pts[2048][k] for k in base), "resident keys changed by the offload key"
    for bad, why in (({"2048": dict(ent, rounds=0)}, "rounds 0"), ({"2048": dict(ent, rounds=100)}, "E > 1+K"),
                     ({"4096": ent}, "unmatched key")):
        p = go(bad, 2048)
        assert p.returncode == 2 and "rounds_by_ctx_offload" in p.stderr, (why, p.returncode, p.stderr)
    row("rounds-by-ctx-offload")


def _load_plan_and_gate():
    import importlib.util
    sys.path.insert(0, str(SCRIPTS))
    import roofline_basis as gate
    tp_path = SCRIPTS.parents[1] / "skills" / "llm-roofline-analyzer" / "scripts" / "tier_penalty.py"
    spec = importlib.util.spec_from_file_location("s311_tier_penalty", tp_path)
    tp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tp)
    return tp, gate


def _old_prefill_time(info, L, C, xmx, bw, clock=1.0, cards=1, link=None):
    """The prefill model v3 before sparse attention / per-MMA peak (frozen copy): dense results stay bit-identical."""
    N = max(1, int(cards))
    P, BW = xmx * 1e12 * clock * N, bw * 1e9 * N
    g_fl, moe_fl = float(info["gemm_flops_per_token"]), float(info.get("moe_flops_per_token") or 0.0)
    moe_tot, moe_act = float(info.get("moe_total_bytes") or 0.0), float(info.get("moe_weight_bytes_per_token") or 0)
    frac = moe_act / moe_tot if moe_tot > 0 else 0.0
    d_fl, d_by = g_fl - moe_fl, float(info["layer_weight_bytes"])
    a_fl, kv_pos = float(info["attn_flops_per_kv_pos"]), float(info["kv_bytes_per_pos"])
    s_fl, s_by = float(info.get("state_flops_per_token") or 0.0), float(info.get("state_bytes") or 0.0)
    glue = float(info["glue_bytes_per_token"])
    if N > 1:
        rep = float(info.get("glue_replicated_bytes_per_token") or 0.0)
        glue = rep * N + (glue - rep)
        ar = float(info.get("tp_allreduce_bytes_per_token") or 0.0)
        LINK = float(link or 57.0) * 1e9
    t = {"weights": 0.0, "glue": 0.0, "attn": 0.0, "state": 0.0, "lm_head": 0.0}
    if N > 1:
        t["comm"] = 0.0
    for k in range(max(1, math.ceil(L / C))):
        m = min(C, L - k * C)
        union = moe_tot * (1.0 - (1.0 - frac) ** m) if moe_tot > 0 and frac > 0 else 0.0
        t["weights"] += max(d_fl * m / P, d_by / BW) + (max(moe_fl * m / P, union / BW) if moe_fl else 0.0)
        t["glue"] += m * glue / BW
        t["attn"] += max(a_fl * m * (k * C + (m + 1) / 2.0) / P, kv_pos * (k * C + m) / BW)
        t["state"] += max(s_fl * m / P, 2.0 * s_by / BW) if (s_fl or s_by) else 0.0
        if N > 1:
            t["comm"] += m * ar / LINK
    t["lm_head"] = max(float(info["lm_head_flops"]) / P, float(info.get("lm_head_bytes") or 0.0) / BW)
    return sum(t.values()), t


def _hc_sparse_model(hc=4, low_rank=256, select=2048):
    """A hybrid MoE model with hyper-connection streams and top-k sparse attention (generic shapes): hidden 2048,
    8 layers (2 attention with an indexer, 6 GDN), top-8 of 64 experts of width 512 + a 512-wide shared expert."""
    import capability_probe as cprobe
    hid, nl, ne, k, ffn, hq, hkv, hd, voc = 2048, 8, 64, 8, 512, 16, 2, 256, 32000
    meta = {"general.architecture": "y", "y.block_count": nl, "y.embedding_length": hid,
            "y.attention.head_count": hq, "y.attention.head_count_kv": hkv, "y.attention.key_length": hd,
            "y.attention.value_length": hd, "y.expert_used_count": k, "y.ssm.inner_size": 4096,
            "y.ssm.state_size": 128}
    if hc:
        meta.update({"y.hyper_connection.count": hc, "y.hyper_connection.low_rank": low_rank})
    if select:
        meta["y.attention.indexer.top_k"] = select
    tens = [("token_embd.weight", [hid, voc], 1), ("output.weight", [hid, voc], 1)]
    for i in range(nl):
        b = f"blk.{i}."
        if i % 4 == 3:
            tens += [(b + "attn_q.weight", [hid, hq * hd], 1), (b + "attn_k.weight", [hid, hkv * hd], 1),
                     (b + "attn_v.weight", [hid, hkv * hd], 1), (b + "attn_output.weight", [hq * hd, hid], 1),
                     (b + "indexer.q_proj.weight", [hid, 4 * 128], 1), (b + "indexer.k_proj.weight", [hid, 128], 1)]
        else:
            tens += [(b + "ssm_in.weight", [hid, 8192], 1), (b + "ssm_alpha.weight", [hid, 32], 1),
                     (b + "ssm_out.weight", [4096, hid], 1)]
        tens += [(b + "ffn_gate_inp.weight", [hid, ne], 0), (b + "ffn_up_exps.weight", [hid, ffn, ne], 12),
                 (b + "ffn_gate_exps.weight", [hid, ffn, ne], 12), (b + "ffn_down_exps.weight", [ffn, hid, ne], 12),
                 (b + "ffn_up_shexp.weight", [hid, ffn], 1), (b + "ffn_gate_shexp.weight", [hid, ffn], 1),
                 (b + "ffn_down_shexp.weight", [ffn, hid], 1)]
        if hc:
            tens += [(b + "hc_attn_down.weight", [hc * hid, low_rank], 30), (b + "hc_attn_up.weight", [low_rank, hc * hid], 30),
                     (b + "hc_ffn_down.weight", [hc * hid, low_rank], 30), (b + "hc_ffn_up.weight", [low_rank, hc * hid], 30)]
    return cprobe.model_info(meta, tens, [8192])


def test_prefill_plan_equals_gate() -> None:
    """The skill plan code (tier_penalty.py) and the gate (roofline_basis.py) are one prefill model: same inputs give
    the same t_s and parts over dense, sparse (top-k + indexer), int8-split, hyper-connection and TP > 1 cases; dense
    results stay bit-identical to the model before sparse attention / per-MMA peak."""
    tp, gate = _load_plan_and_gate()
    assert tp.INT8_PEAK_X == gate.INT8_PEAK_X == 2.0 and tp.PREFILL_V3_OPTIONAL_KEYS == gate.PREFILL_V3_OPTIONAL_KEYS
    dense = _hc_sparse_model(hc=0, select=0)
    assert not any(k in dense for k in ("attn_select_positions", "indexer_flops_per_kv_pos", "hyper_connection_count"))
    hc_sp = _hc_sparse_model()
    d_fl = dense["gemm_flops_per_token"] - dense["moe_flops_per_token"]
    cases = {"dense": dense, "sparse": dict(dense, attn_select_positions=2048, indexer_flops_per_kv_pos=2048),
             "sparse-no-indexer": dict(dense, attn_select_positions=1000),
             "int8": dict(dense, gemm_int8_flops_per_token=d_fl // 3), "hc-sparse": hc_sp,
             "hc-sparse-int8": dict(hc_sp, gemm_int8_flops_per_token=d_fl // 2)}
    for name, info in cases.items():
        for L, C in ((1500, 4096), (2541, 512), (8192, 4096), (32768, 2048), (9000, 4096)):
            for cards, link in ((1, None), (2, None), (4, 37.0)):
                for i8 in (None, 250.0):
                    a = tp.prefill_time(info, L, C, 155.0, 587.0, 0.9, cards, link, i8)
                    b = gate.prefill_time(info, L, C, 155.0, 587.0, 0.9, cards, link, i8)
                    assert a == b, (name, L, C, cards, i8, a, b)
                    pa, pb = (m.prefill_bound(info, L, C, 155.0, 587.0, 0.9, cards, link, i8) for m in (tp, gate))
                    assert pa == pb, (name, L, C, cards, pa, pb)
                    if name == "dense":
                        t_old, parts_old = _old_prefill_time(info, L, C, 155.0, 587.0, 0.9, cards, link)
                        assert a["t_s"] == t_old and a["parts_s"] == parts_old, (L, C, cards, a, parts_old)
    # sparse closed form = the brute-force sum of min(position, S); prompt within S = dense attention exactly
    for k0, m, s in ((0, 512, 2048), (1536, 1024, 2048), (2048, 4096, 2048), (8192, 7, 2048), (3, 5, 4)):
        assert gate.sparse_positions(k0, m, s) == sum(min(p, s) for p in range(k0 + 1, k0 + m + 1)), (k0, m, s)
    sp = cases["sparse"]
    short_d, short_s = (gate.prefill_time(i, 2000, 512, 155.0, 1e9) for i in (dense, sp))
    assert close(short_s["parts_s"]["attn"], short_d["parts_s"]["attn"], 1e-12) and short_s["parts_s"]["indexer"] == 0
    long_d, long_s = (gate.prefill_time(i, 32768, 4096, 155.0, 1e9) for i in (dense, sp))
    a_fl = dense["attn_flops_per_kv_pos"]
    want = a_fl * sum(min(p, 2048) for p in range(1, 32769)) / 155e12
    assert close(long_s["parts_s"]["attn"], want, 1e-9) and long_s["parts_s"]["attn"] < long_d["parts_s"]["attn"] / 5
    ix = 2048 * sum(4096 * (k * 4096 + 4097 / 2.0) for k in range(8)) / 155e12  # every chunk ends past S = 2048
    assert close(long_s["parts_s"]["indexer"], ix, 1e-12), long_s
    assert "indexer" not in gate.prefill_time(cases["sparse-no-indexer"], 32768, 4096, 155.0, 587.0)["parts_s"]
    # per-MMA peak: int8 FLOPs at the int8 peak (default 2 x bf16); int8 peak = bf16 peak gives the dense result
    i8 = cases["int8"]
    hi = gate.prefill_time(i8, 8192, 4096, 155.0, 1e9)
    lo = gate.prefill_time(dense, 8192, 4096, 155.0, 1e9)
    d8 = d_fl // 3
    assert close(lo["parts_s"]["weights"] - hi["parts_s"]["weights"], 8192 * d8 / 310e12, 1e-9), (lo, hi)
    assert close(gate.prefill_time(i8, 8192, 4096, 155.0, 1e9, 1.0, 1, None, 155.0)["t_s"], lo["t_s"], 1e-12)
    assert gate.int8_peak(155.0) == (310.0, "assumed:2x-bf16") and gate.int8_peak(155.0, 300.0) == (300.0, "measured")
    try:
        gate.prefill_time(dict(dense, gemm_int8_flops_per_token=d_fl + 1), 4096, 4096, 155.0, 587.0)
        raise AssertionError("int8 FLOPs above the dense GEMM FLOPs accepted")
    except ValueError:
        pass
    # hyper-connection glue: per site (2 emb + 5 HC emb + 2 low_rank) x 2 B, two sites per layer, final output site
    # (2 emb + 4 HC emb + 2 low_rank) x 2 B in place of the final norm; all of it replicated under TP
    emb, nl, hcn, lr = 2048, 8, 4, 256
    site_plain, site_hc = 4 * emb * 2, (2 * emb + 5 * hcn * emb + 2 * lr) * 2
    fin_plain, fin_hc = 2 * emb * 2, (2 * emb + 4 * hcn * emb + 2 * lr) * 2
    assert hc_sp["glue_bytes_per_token"] - dense["glue_bytes_per_token"] == \
        nl * 2 * (site_hc - site_plain) + fin_hc - fin_plain, (hc_sp, dense)
    assert dense["glue_replicated_bytes_per_token"] == nl * 2 * site_plain + fin_plain
    assert hc_sp["glue_replicated_bytes_per_token"] == nl * 2 * site_hc + fin_hc, hc_sp
    assert hc_sp["hyper_connection_count"] == hcn and hc_sp["hyper_connection_low_rank"] == lr
    # top-k sparse keys from the GGUF: S = {arch}.attention.indexer.top_k; indexer FLOPs 2 x q_proj width / KPOOL
    assert hc_sp["attn_select_positions"] == 2048 and hc_sp["indexer_flops_per_kv_pos"] == 2 * 2 * 512 // 4, hc_sp
    row("prefill-plan-equals-gate")


def test_sparse_decode_read() -> None:
    """Top-k sparse decode: capability_probe's kv_read_bytes_per_token = the skill's decode_kv_read_bytes (selected
    KV + pooled indexer keys + index once ctx > S); kv_bytes_per_token stays the stored KV; the gate prices decode
    from the read map and refuses a sparse model-info without it."""
    import capability_probe as cprobe
    tp, gate = _load_plan_and_gate()
    hid, hq, hkv, hd = 2048, 16, 2, 256
    meta = {"general.architecture": "y", "y.block_count": 4, "y.embedding_length": hid,
            "y.attention.head_count": hq, "y.attention.head_count_kv": hkv, "y.attention.key_length": hd,
            "y.attention.value_length": hd, "y.attention.indexer.top_k": 2048}
    tens = [("token_embd.weight", [hid, 32000], 1), ("output.weight", [hid, 32000], 1)]
    for i in range(4):
        b = f"blk.{i}."
        tens += [(b + "attn_q.weight", [hid, hq * hd], 1), (b + "attn_k.weight", [hid, hkv * hd], 1),
                 (b + "attn_v.weight", [hid, hkv * hd], 1), (b + "attn_output.weight", [hq * hd, hid], 1),
                 (b + "ffn_up.weight", [hid, 4096], 1), (b + "ffn_down.weight", [4096, hid], 1)]
        if i % 2:  # two of the four attention layers are sparse
            tens += [(b + "indexer.q_proj.weight", [hid, 4 * 128], 1), (b + "indexer.k_proj.weight", [hid, 128], 1)]
    ctxs = [1024, 2048, 8192, 32768]
    info = cprobe.model_info(meta, tens, ctxs)
    per_pos = 4 * hkv * 2 * hd * 2
    assert info["kv_bytes_per_token"] == {str(c): per_pos * c for c in ctxs}, info["kv_bytes_per_token"]
    ix, idx = 2 * 128 * 2 / cprobe.INDEXER_KPOOL, 2 * (2048 // cprobe.INDEXER_KPOOL) * 4
    assert info["kv_bytes_per_pos_sparse"] == per_pos // 2 and info["indexer_key_bytes_per_kv_pos"] == ix, info
    for c in ctxs:
        want = tp.decode_kv_read_bytes(c, per_pos / 2, 2048, per_pos / 2, ix, idx)
        assert info["kv_read_bytes_per_token"][str(c)] == round(want), (c, info["kv_read_bytes_per_token"], want)
    r = info["kv_read_bytes_per_token"]
    assert r["1024"] == info["kv_bytes_per_token"]["1024"] and r["2048"] == info["kv_bytes_per_token"]["2048"]
    assert r["32768"] - r["8192"] == (per_pos / 2 + ix) * (32768 - 8192), r  # dense layers + indexer grow, not S
    # the gate: read map -> decode KV; sparse without it -> refused; dense model unchanged (no read map)
    prof = {"bandwidth": {"median_gbps": 500.0}, "xmx": {"sustained_tflops": 100.0}}
    out = gate.compute(prof, info, [32768], "sha", "fx")
    assert out["points"][0]["kv_bytes"] == r["32768"] and out["points"][0]["kv_basis"] == "sparse-read", out
    bad = {k: v for k, v in info.items() if k != "kv_read_bytes_per_token"}
    try:
        gate.compute(prof, bad, [32768], "sha", "fx")
        raise AssertionError("sparse model-info without kv_read_bytes_per_token accepted")
    except gate.Refuse:
        pass
    meta.pop("y.attention.indexer.top_k")
    dn = cprobe.model_info(meta, tens, ctxs)
    assert "kv_read_bytes_per_token" not in dn
    assert gate.compute(prof, dn, [32768], "sha", "fx")["points"][0]["kv_basis"] == "dense"
    row("sparse-decode-read")


def main() -> int:
    d = Path(tempfile.mkdtemp())
    atexit.register(shutil.rmtree, d, True)
    pdir = d / "platforms"
    pdir.mkdir()

    def profile(pid="fx", bw=100.0, trusted=True, confirmed="me", tgt=TARGET):
        (pdir / f"{pid}.json").write_text(json.dumps({
            "bandwidth": {"median_gbps": bw}, "xmx": {"sustained_tflops": 20.0}, "trusted": trusted,
            "confirmed_by": confirmed, "target": tgt}), encoding="utf-8")

    mi = d / "mi.json"
    mi.write_text(json.dumps({"weight_bytes_per_token": 3_000_000_000, "flops_per_token": 4_000_000_000,
                              "kv_bytes_per_token": {"1024": 1_000_000_000, "2048": 2_000_000_000},
                              "approx": True}), encoding="utf-8")
    md = d / "mi.md"
    md.write_text("# t\n\n```roofline-model-info\n" + mi.read_text() + "\n```\n", encoding="utf-8")
    out = d / "out.json"

    def rb(*extra, info=mi, platform="fx"):
        return run(RB, "--platform", platform, "--model-info", info, "--out", out, "--platforms-dir", pdir, *extra)

    # hand-computed bounds: 100e9/(3e9+1e9)=25 (TPOT 40 ms >= 20 ms: no tier penalty), min 75% = 18.75;
    # prefill ideal 20e12/4e9=5000 (v1 model-info: flat bound); no arch -> engine default chunk 512; no routed
    # experts -> dense chunk eta 1 - 0.30 x 0.2 = 0.94: bound 4700, min 60% = 2820
    profile()
    p = rb("--ctx", 1024)
    assert p.returncode == 0, p.stderr
    o = json.loads(out.read_text())
    pt = o["points"][0]
    assert close(pt["decode_bound_tok_s"], 25.0) and close(pt["decode_min_tok_s"], 18.75), pt
    assert close(pt["decode_bound_ideal_tok_s"], 25.0) and pt["eta_ma"] == 1.0 and pt["decode_pct"] == 75
    assert close(pt["prefill_bound_ideal_tok_s"], 5000.0) and close(pt["prefill_bound_tok_s"], 4700.0), pt
    assert close(pt["prefill_min_tok_s"], 2820.0) and o["prefill_chunk"] == 512 and close(o["chunk_eta"], 0.94)
    assert o["prefill_chunk_source"] == "engine-default:unknown-arch", o
    assert "ROOFLINE-PREFILL chunk=512 source=engine-default:unknown-arch chunk_eta=0.9400 moe=false model=v1-flat" in p.stdout, p.stdout
    assert o["pct"] == 75 and o["pct_by_metric"] == {"decode": 75.0, "prefill": 60.0} and len(o["profile_sha"]) == 64
    assert o["bandwidth_gbps"] == 100.0 and o["schema"] == "laiath.roofline-basis/v3"
    assert "decode_min_tok_s=18.7500" in p.stdout and "pct=75" in p.stdout and "ROOFLINE-POINTS n=1" in p.stdout
    assert "ROOFLINE-TIER ctx=1024 tpot_raw_ms=40.000" in p.stdout and "below_min_tier=0" in p.stdout, p.stdout
    assert "ROOFLINE-POINTS n=2" in rb(info=md).stdout  # markdown fence form, all ctxs
    assert close(json.loads(out.read_text())["points"][1]["decode_bound_tok_s"], 20.0)
    profile(bw=200.0)
    rb("--ctx", 1024)
    assert close(json.loads(out.read_text())["points"][0]["decode_bound_tok_s"], 50.0)
    row("bounds")

    # prefill chunk penalty (user decisions 2026-12-04 / 12-05): MoE <=512 0.70, 2048 0.85, >=4096 1.00,
    # log2-linear between; dense keeps 20% of the loss (512 0.94, 2048 0.97)
    sys.path.insert(0, str(SCRIPTS))
    import roofline_basis as gate
    for c, e in ((64, 0.70), (512, 0.70), (1024, 0.775), (2048, 0.85), (3072, 0.85 + 0.15 * math.log2(1.5)),
                 (4096, 1.0), (8192, 1.0)):
        assert close(gate.chunk_eta(c), e), (c, gate.chunk_eta(c), e)
        assert close(gate.chunk_eta(c, False), 1 - (1 - e) * 0.2), c
    for chunk, want in ((2048, 0.97 * 5000), (4096, 5000.0)):
        assert rb("--ctx", 1024, "--prefill-chunk", chunk).returncode == 0
        o = json.loads(out.read_text())
        assert o["prefill_chunk_source"] == "arg" and close(o["points"][0]["prefill_bound_tok_s"], want), o
    assert rb("--ctx", 1024, "--prefill-chunk", 0).returncode == 2
    mia = d / "mi_arch.json"
    mia.write_text(json.dumps(dict(json.loads(mi.read_text()), arch="qwen35moe")), encoding="utf-8")
    assert rb("--ctx", 1024, info=mia).returncode == 0
    o = json.loads(out.read_text())
    assert o["prefill_chunk"] == 4096 and o["prefill_chunk_source"] == "arch-default:qwen35moe", o
    assert close(o["points"][0]["prefill_bound_tok_s"], 5000.0)
    row("prefill-chunk-penalty")

    # ARCH_PREFILL_CHUNK is the engine's default_prefill_chunk_size (laiath-model/src/arches.rs)
    import re
    rs = (SCRIPTS.parents[1] / "laiath" / "crates" / "laiath-model" / "src" / "arches.rs").read_text(encoding="utf-8")
    body = rs[rs.index("pub fn default_prefill_chunk_size"):]
    body = body[:body.index("\n}\n")]
    arms = {k: int(v) for k, v in re.findall(r'^\s*"([a-z0-9_]+)"\s*=>\s*(\d+),', body, re.M)}
    dflt = int(re.search(r"^\s*_\s*=>\s*(\d+),", body, re.M).group(1))
    assert arms == gate.ARCH_PREFILL_CHUNK and dflt == gate.DEFAULT_PREFILL_CHUNK, (arms, dflt)
    row("arch-chunk-default")

    # tier penalty (xpu skills Roofline single-card, "Achievable roofline"): small model, high bandwidth
    sm = d / "small.json"
    sm.write_text(json.dumps({"weight_bytes_per_token": 200_000_000, "flops_per_token": 4_000_000_000,
                              "kv_bytes_per_token": {"1024": 50_000_000}}), encoding="utf-8")
    profile()
    assert rb("--ctx", 1024, info=sm).returncode == 0
    pt = json.loads(out.read_text())["points"][0]
    e_ma, e_d = 0.72, 0.77  # TPOT 2.5 ms: the 2.5 ms row (eta_dense = t / (t + 0.75 ms) below 5 ms)
    t_pen = (0.2e9 / e_d + 0.05e9 / e_ma) / 100e9
    assert close(pt["tpot_ideal_ms"], 2.5) and close(pt["eta_ma"], e_ma) and close(pt["eta_dense"], e_d), pt
    assert close(pt["decode_bound_tok_s"], 1 / t_pen) and close(pt["decode_min_tok_s"], 0.75 / t_pen), pt
    assert close(pt["decode_bound_ideal_tok_s"], 400.0) and pt["penalty_source"] == "tier"
    assert pt["below_min_tier"] is False, pt
    # raw roofline (no-penalty roofline): canonical raw keys, legacy *_ideal_* keys carry the same values
    assert close(pt["decode_bound_raw_tok_s"], 400.0) and close(pt["tpot_raw_ms"], 2.5), pt
    assert pt["decode_bound_raw_tok_s"] == pt["decode_bound_ideal_tok_s"] and pt["tpot_raw_ms"] == pt["tpot_ideal_ms"]
    assert pt["prefill_bound_raw_tok_s"] == pt["prefill_bound_ideal_tok_s"], pt
    # between rows: log(TPOT)-linear; below the 0.5 ms row: that row holds and below_min_tier is set
    f = math.log(2.2 / 2.0) / math.log(2.5 / 2.0)
    assert all(close(a, b) for a, b in zip(gate.tier_eta(2.2), (0.70 + 0.02 * f, 0.73 + 0.04 * f)))
    lo = gate.decode_point(100, 0.02e9, 0, 0, 0.005e9)  # 0.25 ms
    assert close(lo["eta_ma"], 0.40) and close(lo["eta_dense"], 0.40) and lo["below_min_tier"] is True, lo
    row("tier-penalty")
    # batch 4: KV x4 (TPOT 4 ms), decay d(4) = 2/3, target 75 - 3 = 72
    assert rb("--ctx", 1024, "--batch", 4, info=sm).returncode == 0
    o = json.loads(out.read_text())
    pt = o["points"][0]
    d4 = (1 - 0.80) / 0.30
    e_ma, e_d = 1 - (1 - 0.78) * d4, 1 - (1 - 0.84) * d4  # TPOT 4 ms: the 4 ms row
    t_pen = (0.2e9 / e_d + 0.2e9 / e_ma) / 100e9
    assert close(pt["decay"], d4, 1e-3) and close(pt["decode_bound_tok_s"], 4 / t_pen, 1e-3), pt
    assert pt["decode_pct"] == 72 and o["pct_by_metric"]["decode"] == 72 and o["batch"] == 4
    # batch 20: drop capped at 10; speculative width 2: 65 - 0
    assert rb("--ctx", 1024, "--batch", 20, info=sm).returncode == 0
    assert json.loads(out.read_text())["points"][0]["decode_pct"] == 65
    nod = ("--draft", "model", "--draft-weight-bytes", 0, "--draft-head-bytes", 0)  # a zero draft: verify only
    assert rb("--ctx", 1024, "--spec-width", 2, info=sm).returncode == 2  # speculative without its draft: refused
    assert rb("--ctx", 1024, "--spec-width", 2, *nod, info=sm).returncode == 0
    o = json.loads(out.read_text())
    assert o["points"][0]["decode_pct"] == 65 and close(o["points"][0]["decay"], (1 - 0.75) / 0.30, 1e-3)
    assert rb("--ctx", 1024, "--spec-width", 2, "--batch", 3, *nod, info=sm).returncode == 0
    assert json.loads(out.read_text())["points"][0]["decode_pct"] == 63
    # T >= 12: no penalty left
    assert rb("--ctx", 1024, "--batch", 12, info=sm).returncode == 0
    pt = json.loads(out.read_text())["points"][0]
    assert pt["eta_ma"] == 1.0 and pt["eta_dense"] == 1.0 and close(pt["decode_bound_tok_s"], pt["decode_bound_ideal_tok_s"])
    assert rb("--ctx", 1024, "--accept-len", 3, info=sm).returncode == 2  # accept > width refused
    row("batch-spec-target")
    # MoE: routed-expert bytes go to the MA side and grow as the expert union over T tokens
    moe = d / "moe.json"
    moe.write_text(json.dumps({"weight_bytes_per_token": 300_000_000, "flops_per_token": 4_000_000_000,
                               "kv_bytes_per_token": {"1024": 0}, "moe_weight_bytes_per_token": 100_000_000,
                               "moe_total_bytes": 800_000_000}), encoding="utf-8")
    assert rb("--ctx", 1024, "--batch", 2, info=moe).returncode == 0
    pt = json.loads(out.read_text())["points"][0]
    assert close(pt["moe_bytes"], 800e6 * (1 - (1 - 1 / 8) ** 2)) and close(pt["dense_bytes"], 200e6), pt
    # two cards: max(tier, multi-card skill (ma/hw_eff + dense)/0.9) per card
    assert rb("--ctx", 1024, "--cards", 2, info=moe).returncode == 0
    pt = json.loads(out.read_text())["points"][0]
    t_ideal = 300e6 / 200e9 * 1e3
    e_ma, e_d = 0.66, 0.67  # 1.5 ms per card: the 1.5 ms row
    t_tier = (200e6 / e_d + 100e6 / e_ma) / 200e9 * 1e3
    t_mc = (100e6 / 0.70 + 200e6) / 0.9 / 200e9 * 1e3
    assert close(pt["tpot_ideal_ms"], t_ideal) and close(pt["tpot_pen_ms"], max(t_tier, t_mc)), (pt, t_tier, t_mc)
    row("moe-union-multicard")
    # draft term: one speculative round = verify (W rows) + its draft, one tier penalty for the whole round
    mtp = d / "mtp.json"
    mi = {"weight_bytes_per_token": 300_000_000, "flops_per_token": 4_000_000_000, "kv_bytes_per_token": {"1024": 0},
          "moe_weight_bytes_per_token": 100_000_000, "moe_total_bytes": 800_000_000, "lm_head_bytes": 50_000_000,
          "mtp_dense_bytes": 10_000_000, "mtp_moe_total_bytes": 80_000_000, "mtp_moe_weight_bytes_per_token": 10_000_000,
          "mtp_kv_read_bytes_per_token": {"1024": 1_000_000}}
    mtp.write_text(json.dumps(mi), encoding="utf-8")
    assert rb("--ctx", 1024, "--spec-width", 3, "--accept-len", 2.5, "--draft", "mtp", info=mtp).returncode == 0
    pt = json.loads(out.read_text())["points"][0]
    f8 = 1 / 8
    exp_d = 2 * (10e6 + 50e6)  # K = W - 1 = 2 calls, each: MTP layers + the target LM head
    exp_ma = 80e6 * (1 - (1 - f8) ** 2.5) + 80e6 * f8 + 2 * 1e6  # catch-up over A rows + 1 chained row, KV per call
    assert pt["draft_calls"] == 2 and pt["draft_kind"] == "mtp", pt
    assert close(pt["draft_dense_bytes"], exp_d) and close(pt["draft_ma_bytes"], exp_ma), pt
    verify = gate.decode_point(100, 200e6, 800e6, f8, 0.0, 1, 3, 2.5)
    whole = gate.decode_point(100, 200e6, 800e6, f8, 0.0, 1, 3, 2.5, 1, 0.0, exp_d, exp_ma)
    assert close(pt["decode_bound_tok_s"], whole["decode_bound_tok_s"]), (pt, whole)
    assert pt["decode_bound_tok_s"] < verify["decode_bound_tok_s"], (pt, verify)
    assert close(pt["tpot_raw_ms"], (200e6 + exp_d + verify["ma_bytes"] + exp_ma) / 100e9 * 1e3), pt
    # --draft-calls / --draft-head-bytes: a 4-bit head, one call
    assert rb("--ctx", 1024, "--spec-width", 3, "--draft", "mtp", "--draft-calls", 1, "--draft-head-bytes", 1e6,
              info=mtp).returncode == 0
    pt = json.loads(out.read_text())["points"][0]
    assert pt["draft_calls"] == 1 and close(pt["draft_dense_bytes"], 11e6), pt
    # external drafter: one call, weights + target head, KV capped at the window
    dmi = d / "drafter.json"
    dmi.write_text(json.dumps({"weight_bytes_per_token": 30_000_000, "flops_per_token": 1, "lm_head_bytes": 0,
                               "kv_bytes_per_token": {"1024": 0}, "kv_bytes_per_pos": 5120}), encoding="utf-8")
    assert rb("--ctx", 1024, "--spec-width", 4, "--draft", "model", "--draft-model-info", dmi, "--draft-kv-window",
              512, info=mtp).returncode == 0
    pt = json.loads(out.read_text())["points"][0]
    assert pt["draft_calls"] == 1 and close(pt["draft_dense_bytes"], 30e6 + 50e6), pt
    assert close(pt["draft_ma_bytes"], 5120 * 512), pt
    assert rb("--ctx", 1024, "--spec-width", 4, "--draft", "model", "--draft-weight-bytes", 7e6, "--draft-model-info",
              dmi, info=mtp).returncode == 0
    assert close(json.loads(out.read_text())["points"][0]["draft_dense_bytes"], 57e6)  # explicit weights win
    # refusals: mtp keys missing, model without weights, draft options without --draft, --draft at width 1
    assert rb("--ctx", 1024, "--spec-width", 3, "--draft", "mtp", info=moe).returncode == 2
    assert rb("--ctx", 1024, "--spec-width", 3, "--draft", "model", info=mtp).returncode == 2
    assert rb("--ctx", 1024, "--spec-width", 3, "--draft-calls", 2, info=mtp).returncode == 2
    assert rb("--ctx", 1024, "--draft", "mtp", info=mtp).returncode == 2
    row("draft-term")

    # S-311 (skills/llm-roofline-analyzer/scripts/tier_penalty.py, same file as the xpu skills Roofline single-card
    # skill) and this gate must carry the same constants and give the same numbers
    import importlib.util
    tp_path = SCRIPTS.parents[1] / "skills" / "llm-roofline-analyzer" / "scripts" / "tier_penalty.py"
    spec = importlib.util.spec_from_file_location("s311_tier_penalty", tp_path)
    tp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tp)
    for k in ("TIERS", "HW_EFF", "DECAY", "MC_PIPELINE", "AR_PCT", "SPEC_PCT", "BATCH_STEP_PCT", "BATCH_MAX_DROP",
              "PREFILL_PCT", "CHUNK_ETA", "DENSE_CHUNK_RELIEF", "M_TIERS", "NO_CLOCK_FACTOR"):
        assert getattr(tp, k) == getattr(gate, k), k
    for args in ((587, 1.15e9, 0, 0, 0.176e9, 1, 1), (587, 0.8e9, 11.2e9, 1 / 8, 0.08e9, 4, 2), (105, 16e9, 0, 0, 1e8, 8, 1)):
        for cards in (1, 2):
            for dr in ({}, {"draft_dense": 0.6e9, "draft_ma": 0.05e9}):  # draft of a speculative round too
                g, t = gate.decode_point(*args, cards=cards, **dr), tp.decode_point(*args, cards=cards, **dr)
                assert all(close(g[k], t[k]) for k in ("decode_bound_tok_s", "decode_bound_ideal_tok_s", "eta_ma",
                                                         "eta_dense", "decode_min_tok_s", "dense_bytes", "ma_bytes")), (g, t)
    assert all(close(gate.chunk_eta(c), tp.chunk_eta(c)) for c in (256, 512, 1000, 2048, 3000, 4096, 9000))
    # the prefill model v3 block is byte-equal in both files (one source of the per-chunk prefill model)
    marks = ("# --- prefill model v3 (begin", "# --- prefill model v3 (end) ---")

    def block(path):
        t = path.read_text(encoding="utf-8")
        return t[t.index(marks[0]):t.index(marks[1])]
    assert block(RB) == block(tp_path), "prefill model v3 block differs between roofline_basis.py and S-311"
    row("s311-skill-equals-gate")

    # H1 / H2 / H3: MiniCPM5-2B shapes (42 layers, hidden 2048, 16 q / 2 kv heads x 128, ffn 6144, vocab 130560,
    # tied lm head, bf16): 8145-token prompt, 98.3 TF. GEMM 328.4 ms + causal attention 116.1 ms = 444.5 ms
    # (issue #261: the v1 flat bound was 372.7 ms: lm_head on every token, no attention).
    import capability_probe as cprobe
    lyr, hid, hq, hkv, hd, ffn, voc = 42, 2048, 16, 2, 128, 6144, 130560
    m5 = {"general.architecture": "minicpm5", "minicpm5.block_count": lyr, "minicpm5.attention.head_count": hq,
          "minicpm5.attention.head_count_kv": hkv, "minicpm5.embedding_length": hid,
          "minicpm5.attention.key_length": hd, "minicpm5.attention.value_length": hd}
    t5 = [("token_embd.weight", [hid, voc], 1)]
    for i in range(lyr):
        b = f"blk.{i}."
        t5 += [(b + "attn_q.weight", [hid, hq * hd], 1), (b + "attn_k.weight", [hid, hkv * hd], 1),
               (b + "attn_v.weight", [hid, hkv * hd], 1), (b + "attn_output.weight", [hq * hd, hid], 1),
               (b + "ffn_gate.weight", [hid, ffn], 1), (b + "ffn_up.weight", [hid, ffn], 1),
               (b + "ffn_down.weight", [ffn, hid], 1)]
    i5 = cprobe.model_info(m5, t5, [8192])
    assert i5["model_info_version"] == 3 and i5["lm_head_flops"] == 2 * hid * voc, i5
    assert i5["gemm_flops_per_token"] + i5["lm_head_flops"] == i5["flops_per_token"], i5
    assert i5["attn_flops_per_kv_pos"] == 4 * hq * hd * lyr and i5["kv_bytes_per_pos"] == 2 * hkv * hd * 2 * lyr, i5
    assert close(8145 * i5["flops_per_token"] / 98.3e12 * 1e3, 372.7, 1e-3)  # the old flat bound
    h1 = dict(i5, glue_bytes_per_token=0, lm_head_flops=0, lm_head_bytes=0)
    r = gate.prefill_time(h1, 8145, 4096, 98.3, 1e9)  # bandwidth ~infinite: compute terms only
    assert close(r["parts_s"]["weights"] * 1e3, 328.4, 1e-3) and close(r["parts_s"]["attn"] * 1e3, 116.1, 1e-3), r
    assert close(r["t_s"] * 1e3, 444.5, 1e-3), r
    row("h1-attention-lm-head-flops")
    # H2: per-chunk attention with the prefix = one causal pass; weights re-read per chunk; glue at every M (glue never fuses into a GEMM)
    one = gate.prefill_time(h1, 8192, 8192, 98.3, 1e9)
    many = gate.prefill_time(h1, 8192, 512, 98.3, 1e9)
    assert close(one["parts_s"]["attn"], many["parts_s"]["attn"], 1e-9) and many["chunks"] == 16, (one, many)
    slow = gate.prefill_time(h1, 8192, 512, 98.3, 50.0)  # 50 GB/s: re-reading 3.96 GB per chunk is memory bound
    assert close(slow["parts_s"]["weights"], 16 * i5["layer_weight_bytes"] / 50e9), slow
    assert not hasattr(gate, "f_into_gemm") and not hasattr(gate, "GLUE_FUSE_M")
    tail = gate.prefill_time(i5, 520, 512, 98.3, 456.0)  # last chunk m = 8: full glue bytes, no fusion discount
    assert close(tail["parts_s"]["glue"], 520 * i5["glue_bytes_per_token"] / 456e9), tail
    assert [gate.m_tier(m) for m in (1, 8, 9, 64, 65, 511, 512)] == ["D", "D", "V", "V", "T", "T", "P"]
    g = gate.prefill_time(i5, 8145, 4096, 98.3, 456.0)
    assert close(g["parts_s"]["glue"], 8145 * i5["glue_bytes_per_token"] / 456e9), g
    clk = gate.prefill_time(i5, 8145, 4096, 98.3, 456.0, 0.5)  # clock scales compute terms only
    assert close(clk["parts_s"]["weights"], 2 * g["parts_s"]["weights"]) and clk["parts_s"]["glue"] == g["parts_s"]["glue"]
    pb = gate.prefill_bound(i5, 8192, 512, 98.3, 456.0)
    assert pb["model"] == "v3-chunked" and close(pb["chunk_eta"], 0.94) and not pb["moe"], pb
    moe5 = dict(i5, moe_total_bytes=10**9, moe_weight_bytes_per_token=10**8, moe_flops_per_token=2 * 10**8)
    assert close(gate.prefill_bound(moe5, 8192, 512, 98.3, 456.0)["chunk_eta"], 0.70)
    tpb = tp.prefill_bound(i5, 8192, 512, 98.3, 456.0)
    assert close(tpb["bound"], pb["bound"]), (tpb, pb)
    row("h2-per-chunk-prefill")
    # TP (cards > 1): per-card work / N (compute terms halve at N = 2), residual + RMSNorm replicated, plus the
    # per-chunk all-reduces m x 2 x hidden x 2 B x layers / link BW; cards = 1 is bit-identical to no argument
    assert i5["tp_allreduce_bytes_per_token"] == 2 * lyr * hid * 2 and i5["hidden_size"] == hid, i5
    c1 = gate.prefill_time(i5, 8192, 512, 98.3, 456.0)
    assert c1 == gate.prefill_time(i5, 8192, 512, 98.3, 456.0, 1.0, 1, 64.0) and "comm" not in c1["parts_s"], c1
    c2 = gate.prefill_time(h1, 8192, 4096, 98.3, 1e9, 1.0, 2, 57.0)
    assert close(c2["parts_s"]["weights"], gate.prefill_time(h1, 8192, 4096, 98.3, 1e9)["parts_s"]["weights"] / 2)
    assert close(c2["parts_s"]["comm"], 8192 * 2 * lyr * hid * 2 / 57e9), c2
    g2 = gate.prefill_time(i5, 8192, 4096, 98.3, 456.0, 1.0, 2)
    rep = i5["glue_replicated_bytes_per_token"]
    assert close(g2["parts_s"]["glue"], 8192 * (rep + (i5["glue_bytes_per_token"] - rep) / 2) / 456e9), g2
    assert close(tp.prefill_bound(i5, 8192, 512, 98.3, 456.0, 1.0, 2, 37.0)["bound"],
                 gate.prefill_bound(i5, 8192, 512, 98.3, 456.0, 1.0, 2, 37.0)["bound"])
    row("prefill-tp-cards")
    test_prefill_plan_equals_gate()
    test_sparse_decode_read()
    # gate int8 peak source: --xmx-int8, else the profile's xmx.int8_sustained_tflops, else 2 x bf16 (assumed)
    i8mi = d / "i8mi.json"
    i8mi.write_text(json.dumps(dict(i5, weight_bytes_per_token=4_000_000_000, gemm_int8_flops_per_token=10**9)),
                    encoding="utf-8")
    assert rb("--ctx", 8192, info=i8mi).returncode == 0
    o = json.loads(out.read_text())
    assert o["xmx_int8_tflops"] == 40.0 and o["xmx_int8_source"] == "assumed:2x-bf16", o
    assert o["prefill_model_info"]["gemm_int8_flops_per_token"] == 10**9, o["prefill_model_info"]
    want = gate.prefill_bound(i5 | {"gemm_int8_flops_per_token": 10**9}, 8192, o["prefill_chunk"], 20.0, 100.0)
    assert close(o["points"][0]["prefill_bound_tok_s"], want["bound"]), (o["points"][0], want)
    assert rb("--ctx", 8192, "--xmx-int8", 33.0, info=i8mi).returncode == 0
    o = json.loads(out.read_text())
    assert o["xmx_int8_tflops"] == 33.0 and o["xmx_int8_source"] == "arg", o
    prof = json.loads((pdir / "fx.json").read_text())
    prof["xmx"]["int8_sustained_tflops"] = 35.0
    (pdir / "fx.json").write_text(json.dumps(prof), encoding="utf-8")
    assert rb("--ctx", 8192, info=i8mi).returncode == 0
    o = json.loads(out.read_text())
    assert o["xmx_int8_tflops"] == 35.0 and o["xmx_int8_source"] == "profile", o
    # no measured int8 but the profile's probe override records int8_peak_x (integer DPAS at the bf16 rate)
    del prof["xmx"]["int8_sustained_tflops"]
    prof["xmx"]["int8_peak_x"] = 1.0
    (pdir / "fx.json").write_text(json.dumps(prof), encoding="utf-8")
    assert rb("--ctx", 8192, info=i8mi).returncode == 0
    o = json.loads(out.read_text())
    assert o["xmx_int8_tflops"] == 20.0 and o["xmx_int8_source"] == "assumed:1x-bf16:profile", o
    assert gate.int8_peak(155.0, None, 1.0) == (155.0, "assumed:1x-bf16:profile")
    i8mi.write_text(json.dumps(dict(i5, weight_bytes_per_token=4_000_000_000, gemm_int8_flops_per_token=10**13)),
                    encoding="utf-8")
    p = rb("--ctx", 8192, info=i8mi)
    assert p.returncode == 2 and "gemm_int8_flops_per_token" in p.stderr, (p.returncode, p.stderr)
    profile()
    row("prefill-int8-peak-source")
    # --spec-info (plan 15.1): W 1337837568, KV 58720256, BW 105.707, E=1+1.5659, u_mean = top_k -> 120.34
    spec = {"accept": [0.6883, 0.4952, 0.3824], "u_mean": 16, "moe_layers": 27, "top_k": 16,
            "expert_bytes": 1351680, "draft_bytes": 857272128, "lmhead_bytes": 0,
            "draft_kv_bytes": {"2048": 0}, "source": "test"}
    mi2 = d / "mi2.json"
    mi2.write_text(json.dumps({"weight_bytes_per_token": 1337837568, "flops_per_token": 5008916480,
                               "kv_bytes_per_token": {"2048": 58720256}}), encoding="utf-8")
    sp = d / "spec.json"
    sp.write_text(json.dumps(spec), encoding="utf-8")
    profile(bw=105.707)
    p = rb("--ctx", 2048, "--spec-info", sp, info=mi2)
    assert p.returncode == 0, p.stderr
    o = json.loads(out.read_text())
    p0 = o["points"][0]
    # raw round time ~21.3 ms: tier 1.0, so the gate equals the raw roofline; target 65 (speculative, batch 1)
    assert abs(p0["spec_decode_bound_raw_tok_s"] - 120.34) <= 0.05, p0
    assert close(p0["spec_decode_bound_tok_s"], p0["spec_decode_bound_raw_tok_s"]) and p0["spec_width"] == 4, p0
    assert p0["spec_decode_pct"] == 65 and close(p0["spec_decode_min_tok_s"], 0.65 * p0["spec_decode_bound_tok_s"])
    assert o["spec_info"] == spec
    assert rb("--ctx", 2048, info=mi2).returncode == 0
    o = json.loads(out.read_text())
    assert "spec_info" not in o and not any(k.startswith("spec_") for k in o["points"][0]), o
    bad = dict(spec)
    del bad["u_mean"]
    sp.write_text(json.dumps(bad), encoding="utf-8")
    p = rb("--ctx", 2048, "--spec-info", sp, info=mi2)
    assert p.returncode == 2 and "u_mean" in p.stderr, (p.returncode, p.stderr)
    sp.write_text(json.dumps(dict(spec, draft_kv_bytes={"1024": 0})), encoding="utf-8")
    p = rb("--ctx", 2048, "--spec-info", sp, info=mi2)
    assert p.returncode == 2 and "draft_kv_bytes" in p.stderr, (p.returncode, p.stderr)
    row("spec-info")
    # tier penalty on the spec round (high bandwidth): round time 3.84 ms, tier 3-4 ms rows, decay at T = 4
    sp.write_text(json.dumps(spec), encoding="utf-8")
    profile(bw=587.0)
    assert rb("--ctx", 2048, "--spec-info", sp, info=mi2).returncode == 0
    p0 = json.loads(out.read_text())["points"][0]
    moe = 27 * 1351680
    s_dense, s_ma = 1337837568 - moe * 16 + 857272128, moe * 16 + 58720256
    t_raw = (s_dense + s_ma) / 587e9 * 1e3
    f = math.log(t_raw / 3.0) / math.log(4.0 / 3.0)
    d4 = round((1 - 0.80) / 0.30, 4)  # DECAY table value
    e_ma, e_d = 1 - (1 - (0.74 + 0.04 * f)) * d4, 1 - (1 - (0.80 + 0.04 * f)) * d4
    t_pen = (s_dense / e_d + s_ma / e_ma) / 587e9 * 1e3
    e_tok = 1 + 0.6883 + 0.4952 + 0.3824
    assert close(p0["spec_tpot_raw_ms"], t_raw) and close(p0["spec_tpot_pen_ms"], t_pen), (p0, t_raw, t_pen)
    assert close(p0["spec_decode_bound_raw_tok_s"], e_tok / t_raw * 1e3), p0
    assert close(p0["spec_decode_bound_tok_s"], e_tok / t_pen * 1e3) and p0["spec_decode_bound_tok_s"] < \
        p0["spec_decode_bound_raw_tok_s"], p0
    assert close(p0["spec_decode_min_tok_s"], 0.65 * p0["spec_decode_bound_tok_s"]), p0
    assert rb("--ctx", 2048, "--spec-info", sp, "--batch", 2, info=mi2).returncode == 2  # spec-info is batch 1
    profile(bw=105.707)
    row("spec-tier-penalty")
    _check_rounds_by_ctx(rb, out, sp, spec, mi2)
    _check_rounds_by_ctx_offload(rb, out, sp, spec, mi2)

    # untrusted / unconfirmed -> 1; missing profile, block, ctx -> 2
    profile(trusted=False)
    assert rb().returncode == 1
    profile(confirmed=None)
    assert rb().returncode == 1
    profile()
    assert rb(platform="nope").returncode == 2
    assert rb(info=d / "none.json").returncode == 2
    nob = d / "nob.md"
    nob.write_text("# no block\n", encoding="utf-8")
    assert rb(info=nob).returncode == 2
    assert rb("--ctx", 7).returncode == 2
    row("exit-codes")

    # --scope target check
    srow = {"id": "fx", "os": "windows", "exec_target": {"kind": "local", "ref": None}}
    ok, bad, miss = d / "ok.json", d / "bad.json", d / "miss.json"
    ok.write_text(json.dumps({"platforms": [srow]}), encoding="utf-8")
    bad.write_text(json.dumps({"platforms": [dict(srow, os="linux", exec_target={"kind": "remote", "ref": "h"})]}),
                   encoding="utf-8")
    miss.write_text(json.dumps({"platforms": []}), encoding="utf-8")
    p = rb("--scope", ok)
    assert p.returncode == 0 and "ROOFLINE-BASIS bandwidth_gbps=100.0 weight_bytes=3000000000" in p.stdout, p.stdout
    assert rb("--scope", bad).returncode == 1
    assert rb("--scope", miss).returncode == 2
    row("scope-target")

    # probe --model-info: MoE active experts only, approx on hybrid
    # tensor bytes: embd Q8_0 [64,100] one row 64/32*34=68; dense F32 [8,8]=256 B; exps F32 [4,4,8] 512 B, used 2 of 8
    meta = {"general.architecture": "x", "x.context_length": 4096, "x.expert_used_count": 2,
            "x.attention.head_count": 4, "x.attention.head_count_kv": 2, "x.embedding_length": 64}
    tens = [("token_embd.weight", [64, 100], 8), ("blk.0.attn_q.weight", [8, 8], 0),
            ("blk.0.ffn_up_exps.weight", [4, 4, 8], 0), ("blk.0.ffn_gate_inp.weight", [4, 8], 0)]
    g = gf.write_gguf(d / "a.gguf", meta, tens)
    p = run(PROBE, g, "--model-info", "--ctx", 100)
    assert p.returncode == 0, p.stderr
    info = json.loads(p.stdout)
    # no output.weight: tied lm head reads token_embd in full once more (6400 el Q8_0 = 6800 B, 2*6400 flops)
    assert info["weight_bytes_per_token"] == 68 + 256 + 128 + 128 + 6800, info  # exps 512*2/8, router 32 el*4
    assert info["flops_per_token"] == 128 + 64 + 64 + 12800, info  # attn 2*64, exps 2*128*2/8, router 2*32, tied logits
    assert info["kv_bytes_per_token"] == {"100": 2 * (16 + 16) * 2 * 100}, info  # 1 attn layer, 2 kv heads, hd 16
    assert info["approx"] is False
    assert info["moe_weight_bytes_per_token"] == 128 and info["moe_total_bytes"] == 512, info  # tier-penalty split
    assert info["arch"] == "x", info  # picks the engine default prefill chunk in roofline_basis.py
    row("moe-active-only")
    # per-layer expert_used_count list (nemotron_h_moe shape): blk.1 uses 2 of 8, blk.0 has no experts (0)
    meta_l = dict(meta, **{"x.expert_used_count": [0, 2]})
    tens_l = [("blk.0.attn_q.weight", [8, 8], 0), ("blk.1.ffn_up_exps.weight", [4, 4, 8], 0)]
    info = json.loads(run(PROBE, gf.write_gguf(d / "l.gguf", meta_l, tens_l), "--model-info", "--ctx", 100).stdout)
    assert info["weight_bytes_per_token"] == 256 + 128, info  # exps 512 B * 2/8, not the whole 512
    assert info["flops_per_token"] == 128 + 64, info
    row("moe-per-layer-used")
    # ggml type 41 (Q1_0) has no sourced block size: refused, not guessed
    p = run(PROBE, gf.write_gguf(d / "q1.gguf", meta, [("blk.0.attn_q.weight", [128, 8], 41)]), "--model-info")
    assert p.returncode == 2 and "no size for ggml type 41" in p.stderr, p.stderr
    row("type41-no-size")
    hyb = gf.write_gguf(d / "h.gguf", {"general.architecture": "x", "x.context_length": 4096},
                        [("blk.0.ssm_d", [4], 0), ("blk.0.ssm_in.weight", [8, 8], 0)])
    info = json.loads(run(PROBE, hyb, "--model-info").stdout)
    assert info["approx"] is True and info["weight_bytes_per_token"] == 16 + 256
    assert run(PROBE, d / "missing.gguf", "--model-info").returncode == 2
    # the doc block feeds roofline_basis end to end
    p = rb(info=md, platform="fx")
    assert p.returncode == 0
    row("approx-hybrid")
    # looped arch (C-LOOP): blocks 1-2 run x3 (loop.count absent -> LOOP_PASSES_DEFAULT), embedding + tied head once
    lmeta = dict(meta, **{"x.block_count": 4, "x.loop.start": 1, "x.loop.end": 3})
    ltens = [("token_embd.weight", [64, 100], 8)]
    for i in range(4):
        ltens += [(f"blk.{i}.attn_q.weight", [8, 8], 0), (f"blk.{i}.ffn_up_exps.weight", [4, 4, 8], 0)]
    li = json.loads(run(PROBE, gf.write_gguf(d / "lp.gguf", lmeta, ltens), "--model-info", "--ctx", 100).stdout)
    # weight multiplicity 1+3+3+1 = 8 over (attn 256 + exps 128 active); embedding 68 once + tied head 6800
    assert li["layer_applications"] == 8 and li["n_layers"] == 4, li
    assert li["weight_bytes_per_token"] == 68 + 6800 + 8 * (256 + 128), li
    assert li["flops_per_token"] == 12800 + 8 * (128 + 64), li
    assert li["moe_weight_bytes_per_token"] == 8 * 128 and li["moe_total_bytes"] == 8 * 512, li
    assert li["layer_weight_bytes"] == 8 * 256, li
    assert li["kv_bytes_per_token"] == {"100": 16 * 32 * 2 * 100}, li  # 8 applications x 2 kv heads
    assert li["kv_bytes_per_pos"] == 1024 and "swa_kv_bytes_per_pos" not in li, li
    row("looped-arch")
    # the same tables without loop keys (and with an invalid loop range) are the pre-change output
    nl = run(PROBE, gf.write_gguf(d / "nl.gguf", {k: v for k, v in lmeta.items() if "loop" not in k}, ltens),
             "--model-info", "--ctx", 100)
    bad = run(PROBE, gf.write_gguf(d / "nb.gguf", dict(lmeta, **{"x.loop.start": 3, "x.loop.end": 3}), ltens),
              "--model-info", "--ctx", 100)
    assert nl.returncode == 0, nl.stderr
    assert nl.stdout.replace("\r\n", "\n") == NONLOOPED_PRE_CHANGE, nl.stdout
    assert json.loads(nl.stdout) == json.loads(NONLOOPED_PRE_CHANGE), nl.stdout
    assert bad.stdout == nl.stdout, (nl.stdout, bad.stdout)
    ni = json.loads(nl.stdout)
    assert "layer_applications" not in ni and "swa_kv_bytes_per_pos" not in ni, ni
    assert ni["weight_bytes_per_token"] == 68 + 6800 + 4 * (256 + 128) and ni["kv_bytes_per_pos"] == 512, ni
    assert ni["kv_bytes_per_token"] == {"100": 51200} and ni["tp_allreduce_bytes_per_token"] == 2 * 4 * 64 * 2, ni
    row("non-looped-identical")
    # MTP / NextN layers: kept in the target step (AR basis unchanged) and also reported per draft call (mtp_*);
    # lookup tables read one row
    mmeta = {"general.architecture": "x", "x.context_length": 4096, "x.attention.head_count": 4,
             "x.attention.head_count_kv": 2, "x.embedding_length": 64, "x.block_count": 3,
             "x.nextn_predict_layers": 1, "x.expert_used_count": 2}
    mtens = [("token_embd.weight", [64, 100], 0), ("per_layer_token_embd.weight", [32, 100], 0),
             ("output.weight", [64, 100], 0)]
    for i in range(3):
        mtens += [(f"blk.{i}.attn_q.weight", [64, 64], 0), (f"blk.{i}.ffn_up_exps.weight", [64, 8, 4], 0)]
    mtens.append(("blk.2.nextn.eh_proj.weight", [128, 64], 0))
    mi_ = json.loads(run(PROBE, gf.write_gguf(d / "mtp.gguf", mmeta, mtens), "--model-info", "--ctx", 16).stdout)
    # target: 3 layers x (q 64x64 + experts 2/4 of 64x8x4) + the nextn eh_proj 128x64 + token / PLE one row
    # (64 + 32) + head 64x100, f32
    assert mi_["n_layers"] == 3 and mi_["mtp_layers"] == 1, mi_
    assert mi_["weight_bytes_per_token"] == 4 * (3 * (4096 + 1024) + 8192 + 96 + 6400), mi_
    assert mi_["moe_total_bytes"] == 4 * 3 * 2048 and mi_["lm_head_bytes"] == 4 * 6400, mi_
    assert mi_["mtp_dense_bytes"] == 4 * (4096 + 8192) and mi_["mtp_moe_total_bytes"] == 4 * 2048, mi_
    assert mi_["mtp_moe_weight_bytes_per_token"] == 4 * 1024, mi_
    assert mi_["kv_bytes_per_token"] == {"16": 3 * 128 * 16} and mi_["mtp_kv_read_bytes_per_token"] == {"16": 128 * 16}, mi_  # 2 KV heads x (16 + 16) x 2 B per layer
    nom = json.loads(run(PROBE, gf.write_gguf(d / "nomtp.gguf", {k: v for k, v in mmeta.items() if "nextn" not in k},
                                              [t for t in mtens if ".nextn." not in t[0]]), "--model-info", "--ctx", 16).stdout)
    assert nom["n_layers"] == 3 and "mtp_layers" not in nom, nom  # no MTP key, no nextn tensor: no mtp_* keys
    assert {k: v for k, v in mi_.items() if not k.startswith("mtp_")} == dict(nom, weight_bytes_per_token=
        nom["weight_bytes_per_token"] + 4 * 8192, flops_per_token=nom["flops_per_token"] + 2 * 8192,
        gemm_flops_per_token=nom["gemm_flops_per_token"] + 2 * 8192, layer_weight_bytes=nom["layer_weight_bytes"] + 4 * 8192,
        glue_bytes_per_token=mi_["glue_bytes_per_token"]), (mi_, nom)  # the target step is the same blocks
    row("mtp-split-lookup")
    # SWA cap per application (C-LOOP-SWA): window 2, pattern [T,F,T,T], blocks 1..3 x3, ctx 8
    smeta = {"general.architecture": "x", "x.context_length": 4096, "x.attention.head_count": 4,
             "x.attention.head_count_kv": 2, "x.embedding_length": 64, "x.block_count": 4,
             "x.attention.sliding_window": 2, "x.attention.sliding_window_pattern": [True, False, True, True]}
    stens = [(f"blk.{i}.attn_q.weight", [8, 8], 0) for i in range(4)]
    lsm = dict(smeta, **{"x.loop.start": 1, "x.loop.end": 4, "x.loop.count": 3})
    si = json.loads(run(PROBE, gf.write_gguf(d / "sw.gguf", lsm, stens), "--model-info", "--ctx", 8).stdout)
    # per layer-application KV/pos = 2 heads x (16 + 16) x 2 = 128; global applications 1 x 3, SWA 1 + 3 + 3
    assert si["layer_applications"] == 10, si
    assert si["kv_bytes_per_pos"] == 3 * 128 and si["swa_kv_bytes_per_pos"] == 7 * 128, si
    assert si["kv_bytes_per_token"] == {"8": 3 * 128 * 8 + 7 * 128 * 2}, si
    assert si["swa_attn_flops_per_kv_pos"] == 7 * 256 and si["attn_flops_per_kv_pos"] == 3 * 256, si
    assert si["sliding_window"] == 2, si
    st = json.loads(run(PROBE, gf.write_gguf(d / "st.gguf", smeta, stens), "--model-info", "--ctx", 8).stdout)
    assert st["kv_bytes_per_token"] == {"8": 4 * 128 * 8} and st["kv_bytes_per_pos"] == 512, st  # no cap
    assert not {"swa_kv_bytes_per_pos", "swa_attn_flops_per_kv_pos", "sliding_window", "layer_applications"} & set(st), st
    row("swa-cap")
    # conv state per application (gated on looped) and the capped SWA prefill term
    cmeta = dict(smeta, **{"x.shortconv.l_cache": 3})
    ctens = stens + [(f"blk.{i}.shortconv_conv.weight", [3, 5], 0) for i in range(4)]
    ctens.append(("blk.1.shortconv_conv_proj.weight", [5, 10], 0))  # not a conv state tensor
    lc = json.loads(run(PROBE, gf.write_gguf(d / "lc.gguf", dict(cmeta, **{"x.loop.start": 1, "x.loop.end": 4, "x.loop.count": 3}),
                                             ctens), "--model-info", "--ctx", 8).stdout)
    assert lc["state_bytes"] == 2 * 5 * 4 * 10, lc  # (l_cache - 1) x D x 4 B x 10 applications
    assert lc["kv_bytes_per_token"] == {"8": 3 * 128 * 8 + 7 * 128 * 2 + 400}, lc
    nc = json.loads(run(PROBE, gf.write_gguf(d / "nc.gguf", cmeta, ctens), "--model-info", "--ctx", 8).stdout)
    assert nc["state_bytes"] == 0 and nc["kv_bytes_per_token"] == {"8": 4 * 128 * 8}, nc
    sys.path.insert(0, str(SCRIPTS))
    import roofline_basis as rbm
    base = {"gemm_flops_per_token": 0, "lm_head_flops": 0, "attn_flops_per_kv_pos": 0, "kv_bytes_per_pos": 0,
            "glue_bytes_per_token": 0, "layer_weight_bytes": 0}
    swa = dict(base, swa_kv_bytes_per_pos=1, swa_attn_flops_per_kv_pos=1e12, sliding_window=2)
    t0 = rbm.prefill_time(base, 4, 2, 1.0, 1.0)
    t1 = rbm.prefill_time(swa, 4, 2, 1.0, 1.0)
    # chunk 0: queries 1,2 -> 1 + 2 = 3 positions; chunk 1: queries 3,4 capped at 2 -> 4 positions; x 1e12 / 1e12
    assert close(t1["parts_s"]["attn"] - t0["parts_s"]["attn"], 7.0, 1e-9), (t0, t1)
    assert t0 == rbm.prefill_time(dict(base, swa_unused=1), 4, 2, 1.0, 1.0) and t0["parts_s"]["attn"] == 0.0, t0
    row("conv-prefill-swa")
    print("ALL SUITES OK")
    return 0


def test_main() -> None:
    """pytest entry: the whole suite (the `_check_*` helpers take main()'s fixtures, so pytest must not collect them)."""
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
