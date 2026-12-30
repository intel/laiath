#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Selftest of me_hf_ref on a tiny random Qwen3_5Moe model (no real weights). Prints HF_REF_SELFTEST PASS."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
    import torch
    import transformers
    import safetensors.torch as st
except ImportError:
    print("SKIP: torch/transformers not installed")
    sys.exit(0)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hf_ref_muse_glimmer as mg  # noqa: E402
import hf_ref_qwen4moe as q4  # noqa: E402
import me_hf_ref  # noqa: E402
import me_metrics  # noqa: E402

ARCH = "Qwen3_5MoeForConditionalGeneration"
TOL = 1e-4


def run_cli(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = me_hf_ref.main(argv)
    return rc, buf.getvalue().strip()


def write_cfg(d, **raw):
    (Path(d) / "config.json").write_text(json.dumps({"architectures": [ARCH], **raw}), encoding="utf-8")


def guard_cases(root):
    def mk(name, cfg, shards=True):
        d = Path(root) / name
        d.mkdir()
        write_cfg(d, **cfg)
        if shards:
            (d / "model.safetensors").write_bytes(b"")
        return d

    def reason(d):
        return me_hf_ref.precheck(d)[1]

    assert reason(mk("bf16", {"torch_dtype": "bfloat16"})) is None
    assert reason(mk("bf16text", {"text_config": {"dtype": "bfloat16"}})) is None
    assert reason(mk("quant", {"torch_dtype": "bfloat16", "quantization_config": {"x": 1}})).startswith("quantized")
    assert reason(mk("quanttext", {"text_config": {"dtype": "bfloat16", "quantization_config": {"x": 1}}})) \
        == "quantized"
    assert reason(mk("fp16", {"torch_dtype": "float16"})).startswith("dtype-")
    assert reason(mk("nost", {"torch_dtype": "bfloat16"}, shards=False)) == "no-safetensors"
    assert reason(Path(root) / "absent") == "no-dir"


def tiny_config():
    text = dict(vocab_size=128, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                head_dim=256, linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
                linear_num_key_heads=2, linear_num_value_heads=4, moe_intermediate_size=32,
                shared_expert_intermediate_size=32, num_experts=4, num_experts_per_tok=2,
                layer_types=["linear_attention", "full_attention"], max_position_embeddings=128)
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                  num_position_embeddings=16, patch_size=4)
    cfg = transformers.Qwen3_5MoeConfig(text_config=text, vision_config=vision)
    cfg.architectures = [ARCH]
    return cfg


def write_model(d, model, cfg, index_rename=None):
    d = Path(d)
    cfg.save_pretrained(d)
    c = json.loads((d / "config.json").read_text(encoding="utf-8"))
    c["torch_dtype"] = "bfloat16"
    (d / "config.json").write_text(json.dumps(c), encoding="utf-8")
    sd = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    keys = sorted(sd)
    half = len(keys) // 2
    wm = {}
    for fn, part in (("model-00001-of-00002.safetensors", keys[:half]), ("model-00002-of-00002.safetensors", keys[half:])):
        st.save_file({k: sd[k] for k in part}, str(d / fn))
        wm.update({k: fn for k in part})
    if index_rename:
        wm[index_rename[1]] = wm.pop(index_rename[0])
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}), encoding="utf-8")


FAKE_CONFIG_PY = '''from transformers import PretrainedConfig


class FakeConfig(PretrainedConfig):
    model_type = "fakeremote"
'''

FAKE_MODEL_PY = '''import torch
from transformers import PreTrainedModel
from .configuration_fakeremote import FakeConfig


class FakeRotaryEmbedding(torch.nn.Module):
    pass


class FakeForCausalLM(PreTrainedModel):
    config_class = FakeConfig

    def __init__(self, config):
        super().__init__(config)
        self.proj = torch.nn.Linear(4, 4, bias=False)
        self.rot = FakeRotaryEmbedding()
'''


def write_auto_map_dir(d):
    d = Path(d)
    d.mkdir()
    (d / "configuration_fakeremote.py").write_text(FAKE_CONFIG_PY, encoding="utf-8")
    (d / "modeling_fakeremote.py").write_text(FAKE_MODEL_PY, encoding="utf-8")
    (d / "config.json").write_text(json.dumps({
        "architectures": ["FakeForCausalLM"], "model_type": "fakeremote", "torch_dtype": "bfloat16",
        "auto_map": {"AutoConfig": "configuration_fakeremote.FakeConfig",
                     "AutoModelForCausalLM": "modeling_fakeremote.FakeForCausalLM"}}), encoding="utf-8")
    st.save_file({"proj.weight": torch.zeros(4, 4, dtype=torch.bfloat16)}, str(d / "model.safetensors"))
    return d


def test_precheck_auto_map():
    with tempfile.TemporaryDirectory() as root:
        d = write_auto_map_dir(Path(root) / "remote")
        raw, reason = me_hf_ref.precheck(d)
        assert reason is None and raw["architectures"] == ["FakeForCausalLM"], reason
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        del cfg["auto_map"]
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        assert me_hf_ref.precheck(d)[1].startswith("no-transformers-class")


def test_build_meta_auto_map():
    with tempfile.TemporaryDirectory() as root:
        d = write_auto_map_dir(Path(root) / "remote")
        model, keymap, missing, ckpt = me_hf_ref.build_meta(d)
        assert type(model).__name__ == "FakeForCausalLM" and missing == [], missing
        assert keymap == {"proj.weight": "proj.weight"} and "proj.weight" in ckpt
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
        assert "default" in ROPE_INIT_FUNCTIONS
        assert hasattr(type(model.rot), "compute_default_rope_parameters")  # the shim reached the dynamic module


# ----------------------------------------------------------------------------------------------- qwen4_moe (tiny)
Q4_H, Q4_LOW, Q4_V = 32, 8, 50
Q4_TEXT = dict(vocab_size=Q4_V, hidden_size=Q4_H, num_hidden_layers=4, layer_types=[
    "linear_attention", "linear_attention", "linear_attention", "full_attention"], rms_norm_eps=1e-6,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16, partial_rotary_factor=0.25,
    rope_parameters={"rope_theta": 10000.0, "partial_rotary_factor": 0.25}, linear_num_key_heads=2,
    linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
    num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8, shared_expert_intermediate_size=8,
    hc_count=4, hc_lowrank=Q4_LOW, ple_embed_dim=16, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2,
    split_ngram_parts=2, eos_token_id=7, indexer_budget=64, dtype="bfloat16")


def q4_write(d, layer_types=None, seed=0, drop=None):
    g = torch.Generator().manual_seed(seed)
    text = dict(Q4_TEXT)
    if layer_types:
        text["layer_types"] = list(layer_types)
        text["num_hidden_layers"] = len(layer_types)
    H, V, hd = Q4_H, Q4_V, 16
    rn = lambda *sh, s=0.2: (torch.randn(*sh, generator=g) * s).to(torch.bfloat16)
    t = {"model.language_model.embed_tokens.weight": rn(V, H, s=1.0), "lm_head.weight": rn(V, H, s=0.5)}
    mp = "model.language_model.hyper_connection_mixer."
    t[mp + "hc_norm.weight"] = rn(4 * H, s=0.1)
    t[mp + "input_mix_weight_down.weight"] = rn(Q4_LOW, 4 * H)
    t[mp + "input_mix_weight_up.weight"] = rn(4 * H, Q4_LOW)
    for i, kind in enumerate(text["layer_types"]):
        p = f"model.language_model.layers.{i}."
        for hcn in ("attn", "mlp"):
            t[p + f"{hcn}_hyper_connection.hc_norm.weight"] = rn(4 * H, s=0.1)
            t[p + f"{hcn}_hyper_connection.input_mix_weight_down.weight"] = rn(Q4_LOW, 4 * H)
            t[p + f"{hcn}_hyper_connection.input_mix_weight_up.weight"] = rn(4 * H, Q4_LOW)
            t[p + f"{hcn}_hyper_connection.block_inject_weight.weight"] = rn(4, 4 * H)
        t[p + "mlp.gate.weight"] = rn(4, H, s=0.5)
        t[p + "mlp.experts.gate_up_proj"] = rn(4, 16, H)
        t[p + "mlp.experts.down_proj"] = rn(4, H, 8)
        for n, sh in (("gate_proj", (8, H)), ("up_proj", (8, H)), ("down_proj", (H, 8))):
            t[p + f"mlp.shared_expert.{n}.weight"] = rn(*sh)
        t[p + "mlp.shared_expert_gate.weight"] = rn(1, H)
        if kind == "linear_attention":
            q = p + "linear_attn."
            c = 2 * 2 * 8 + 4 * 8
            t.update({q + "in_proj_qkv.weight": rn(c, H), q + "in_proj_z.weight": rn(32, H),
                      q + "in_proj_b.weight": rn(4, H), q + "in_proj_a.weight": rn(4, H),
                      q + "conv1d.weight": rn(c, 1, 4), q + "A_log": rn(4, s=0.5), q + "dt_bias": rn(4, s=0.5),
                      q + "norm.weight": rn(8, s=0.3) + 1, q + "out_proj.weight": rn(H, 32)})
        else:
            q = p + "self_attn."
            t.update({q + "q_proj.weight": rn(4 * hd * 2, H), q + "k_proj.weight": rn(2 * hd, H),
                      q + "v_proj.weight": rn(2 * hd, H), q + "o_proj.weight": rn(H, 4 * hd),
                      q + "q_norm.weight": rn(hd, s=0.1), q + "k_norm.weight": rn(hd, s=0.1)})
        if i == 1:
            q = p + "ple."
            t.update({q + "conv1d.weight": rn(4 * H, 1, 4), q + "key_proj.weight": rn(4 * H, 16),
                      q + "value_proj.weight": rn(H, 16), q + "norm_conv.weight": rn(4 * H, s=0.3) + 1,
                      q + "norm_key.weight": rn(4 * H, s=0.3) + 1, q + "norm_query.weight": rn(4 * H, s=0.3) + 1,
                      q + "ple_embedding.layer_multipliers": torch.tensor([3, 5, 7], dtype=torch.int64),
                      q + "ple_embedding.ngram_heads_offsets": torch.tensor([0, 10, 20, 30], dtype=torch.int64),
                      q + "ple_embedding.ngram_heads_vocab_sizes": torch.tensor([10, 10, 10, 10], dtype=torch.int64)})
            for j in range(2):
                t[q + f"ple_embedding.ngram_embedding.shard_{j}.weight"] = rn(20, 4, s=1.0)
    if drop:
        t.pop(drop)
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"architectures": ["Qwen4MoeForConditionalGeneration"],
                                               "model_type": "qwen4_moe", "text_config": text}), encoding="utf-8")
    keys = sorted(t)
    half = len(keys) // 2
    wm = {}
    for fn, part in (("model-00001-of-00002.safetensors", keys[:half]), ("model-00002-of-00002.safetensors", keys[half:])):
        st.save_file({k: t[k].contiguous() for k in part}, str(d / fn))
        wm.update({k: fn for k in part})
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}), encoding="utf-8")
    return d


def q4_cfg():
    return q4.Cfg({"model_type": "qwen4_moe", "text_config": dict(Q4_TEXT)})


def f64(x):
    return np.asarray(x.detach().double() if hasattr(x, "detach") else x, dtype=np.float64)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu_np(x):
    return x * sig(x)


def close(a, b, tol=1e-4, what=""):
    a, b = f64(a), f64(b)
    err = float(np.abs(a - b).max() / (np.abs(b).max() + 1e-9))
    assert err <= tol, f"{what}: rel err {err}"


def test_q4_hc_math():
    g = torch.Generator().manual_seed(1)
    T, H, L = 5, 12, 6
    res = torch.randn(T, 4, H, generator=g)
    gamma, wd, wu = torch.randn(4 * H, generator=g) * 0.1, torch.randn(L, 4 * H, generator=g), torch.randn(4 * H, L, generator=g)
    wi, block = torch.randn(4, 4 * H, generator=g), torch.randn(T, H, generator=g)
    inj_prev = torch.randn(T, 4, generator=g)
    r, ga, d, u, wn, b, ij = (f64(x) for x in (res, gamma, wd, wu, wi, block, inj_prev))
    # combine: res_s += block * 2 sigmoid(inj_s / hc)
    want = np.stack([[r[t, s] + b[t] * 2 * sig(ij[t, s] / 4) for s in range(4)] for t in range(T)])
    close(q4.hc_combine(res, block, inj_prev), want, what="combine")
    # grouped norm (one RMS per stream), plus1 on/off
    for plus1 in (False, True):
        xn = np.stack([[r[t, s] / np.sqrt((r[t, s] ** 2).mean() + 1e-6) * (ga.reshape(4, H)[s] + plus1) for s in range(4)]
                       for t in range(T)])
        close(q4.hc_norm(res, gamma, 1e-6, plus1), xn, what=f"norm plus1={plus1}")
    xn_t = q4.hc_norm(res, gamma, 1e-6, True)
    close(q4.hc_inject(xn_t, wi), np.stack([wn @ f64(xn_t[t]).reshape(-1) for t in range(T)]), what="inject")
    xn = f64(xn_t)
    want = []
    for t in range(T):
        lo = silu_np((d @ xn[t].reshape(-1)) / 4)
        gt = (u @ lo).reshape(4, H)
        want.append((xn[t] * sig(gt)).sum(0) / 4)
    close(q4.hc_mix(xn_t, wd, wu), np.stack(want), what="mix")


def test_q4_ple_hash():
    ids = lambda h, c, m=(3, 5, 7), eos=999: q4.ple_row_ids(h, c, list(m), [0, 100, 200, 300], [7, 11, 13, 17], eos, 3, 2)
    # ctx = [30, 20, 10]: n=2 -> (30*3)^(20*5) = 62, n=3 -> 62^(10*7) = 120
    assert ids([10, 20, 30], 2) == [62 % 7, 62 % 11 + 100, 120 % 13 + 200, 120 % 17 + 300] == [6, 107, 203, 301]
    assert ids([10, 20, 30], 2, m=(3, 5, 8)) != ids([10, 20, 30], 2)  # control: a different multiplier moves the ids
    e = ids([999, 20, 30], 2)  # EOS predecessor at distance 2 cuts: ctx = [30, 20, EOS]
    assert e[:2] == ids([10, 20, 30], 2)[:2] and e[2] == (62 ^ (999 * 7)) % 13 + 200
    f = ids([40], 0)  # first token: both predecessors read as EOS
    assert f[0] == ((40 * 3) ^ (999 * 5)) % 7 and f[2] == (((40 * 3) ^ (999 * 5)) ^ (999 * 7)) % 13 + 200
    big = 2 ** 63 + 1  # unsigned wrap
    w = q4.ple_row_ids([5, 6], 1, [big, 5, 7], [0] * 4, [10 ** 9 + 7] * 4, 999, 3, 2)
    assert w[0] == (((6 * big) % 2 ** 64) ^ (5 * 5)) % (10 ** 9 + 7)


def tiny_lw(kind, seed=3):
    g = torch.Generator().manual_seed(seed)
    rn = lambda *sh, s=0.3: (torch.randn(*sh, generator=g) * s).to(torch.bfloat16)
    H = Q4_H
    if kind == "linear_attention":
        c = 2 * 2 * 8 + 4 * 8
        return {"linear_attn.in_proj_qkv.weight": rn(c, H), "linear_attn.in_proj_z.weight": rn(32, H),
                "linear_attn.in_proj_b.weight": rn(4, H), "linear_attn.in_proj_a.weight": rn(4, H),
                "linear_attn.conv1d.weight": rn(c, 1, 4, s=0.5), "linear_attn.A_log": rn(4, s=0.5),
                "linear_attn.dt_bias": rn(4, s=0.5), "linear_attn.norm.weight": rn(8) + 1,
                "linear_attn.out_proj.weight": rn(H, 32)}
    return {"self_attn.q_proj.weight": rn(128, H), "self_attn.k_proj.weight": rn(32, H), "self_attn.v_proj.weight": rn(32, H),
            "self_attn.o_proj.weight": rn(H, 64), "self_attn.q_norm.weight": rn(16, s=0.1), "self_attn.k_norm.weight": rn(16, s=0.1)}


def test_q4_gdn_step():
    cfg, lw = q4_cfg(), tiny_lw("linear_attention")
    T = 7
    x = torch.randn(T, Q4_H, generator=torch.Generator().manual_seed(4))
    W = {k: f64(v) for k, v in lw.items()}
    xs = f64(x)
    qkv, z = xs @ W["linear_attn.in_proj_qkv.weight"].T, (xs @ W["linear_attn.in_proj_z.weight"].T).reshape(T, 4, 8)
    b, a = xs @ W["linear_attn.in_proj_b.weight"].T, xs @ W["linear_attn.in_proj_a.weight"].T
    cw = W["linear_attn.conv1d.weight"][:, 0, :]
    conv = np.zeros_like(qkv)
    for t in range(T):
        for k in range(4):
            if t - 3 + k >= 0:
                conv[t] += cw[:, k] * qkv[t - 3 + k]
    conv = silu_np(conv)
    q, k, v = conv[:, :16].reshape(T, 2, 8), conv[:, 16:32].reshape(T, 2, 8), conv[:, 32:].reshape(T, 4, 8)
    S = np.zeros((4, 8, 8))
    o = np.zeros((T, 4, 8))
    for t in range(T):
        for h in range(4):
            qh, kh = q[t, h // 2], k[t, h // 2]  # head h reads k group h // 2 (repeat_interleave)
            qh = qh / np.sqrt((qh ** 2).sum() + 1e-6) / np.sqrt(8)
            kh = kh / np.sqrt((kh ** 2).sum() + 1e-6)
            gg = -np.exp(W["linear_attn.A_log"][h]) * np.log1p(np.exp(a[t, h] + W["linear_attn.dt_bias"][h]))
            S[h] *= np.exp(gg)
            dl = (v[t, h] - S[h].T @ kh) * sig(b[t, h])
            S[h] += np.outer(kh, dl)
            o[t, h] = S[h].T @ qh
    on = o / np.sqrt((o ** 2).mean(-1, keepdims=True) + 1e-6) * W["linear_attn.norm.weight"]
    outs = {}
    for name, act in (("sigmoid", sig), ("silu", silu_np)):
        want = (on * act(z)).reshape(T, -1) @ W["linear_attn.out_proj.weight"].T
        got = q4.gdn_mixer(cfg, lw, x, q4.GATE_ACT[name])
        close(got, want, what=f"gdn {name}")
        outs[name] = got
    assert float((outs["sigmoid"] - outs["silu"]).abs().max()) > 1e-3  # control: the gate choice is visible


def test_q4_fa_gated():
    cfg, lw = q4_cfg(), tiny_lw("full_attention")
    T = 9
    x = torch.randn(T, Q4_H, generator=torch.Generator().manual_seed(5))
    W = {k: f64(v) for k, v in lw.items()}
    xs = f64(x)
    qg = (xs @ W["self_attn.q_proj.weight"].T).reshape(T, 4, 32)
    q, gate = qg[..., :16], qg[..., 16:]
    k = (xs @ W["self_attn.k_proj.weight"].T).reshape(T, 2, 16)
    v = (xs @ W["self_attn.v_proj.weight"].T).reshape(T, 2, 16)
    nrm = lambda a, w: a / np.sqrt((a ** 2).mean(-1, keepdims=True) + 1e-6) * (w + 1.0)
    q, k = nrm(q, W["self_attn.q_norm.weight"]), nrm(k, W["self_attn.k_norm.weight"])

    def rot(a, t):  # partial RoPE: 4 of 16 dims, pairs (i, i + 2)
        a = a.copy()
        for i in range(2):
            ang = t * 10000.0 ** (-2 * i / 4)
            x1, x2 = a[:, i].copy(), a[:, i + 2].copy()
            a[:, i], a[:, i + 2] = x1 * np.cos(ang) - x2 * np.sin(ang), x2 * np.cos(ang) + x1 * np.sin(ang)
        return a

    q = np.stack([rot(q[t], t) for t in range(T)])
    k = np.stack([rot(k[t], t) for t in range(T)])
    o = np.zeros((T, 4, 16))
    for t in range(T):
        for h in range(4):
            sc = np.array([q[t, h] @ k[s, h // 2] for s in range(t + 1)]) / 4.0
            p = np.exp(sc - sc.max())
            p /= p.sum()
            o[t, h] = sum(p[s] * v[s, h // 2] for s in range(t + 1))
    want = (o * sig(gate)).reshape(T, -1) @ W["self_attn.o_proj.weight"].T
    close(q4.fa_mixer(cfg, lw, x, True), want, what="fa")
    try:
        q4.fa_mixer(cfg, lw, torch.zeros(65, Q4_H), True)
        raise AssertionError("fa beyond the indexer budget must fail")
    except q4.RefError:
        pass


def test_q4_moe():
    cfg = q4_cfg()
    g = torch.Generator().manual_seed(6)
    rn = lambda *sh: (torch.randn(*sh, generator=g) * 0.4).to(torch.bfloat16)
    lw = {"mlp.gate.weight": rn(4, Q4_H), "mlp.experts.gate_up_proj": rn(4, 16, Q4_H), "mlp.experts.down_proj": rn(4, Q4_H, 8),
          "mlp.shared_expert.gate_proj.weight": rn(8, Q4_H), "mlp.shared_expert.up_proj.weight": rn(8, Q4_H),
          "mlp.shared_expert.down_proj.weight": rn(Q4_H, 8), "mlp.shared_expert_gate.weight": rn(1, Q4_H)}
    xs = [torch.randn(3, Q4_H, generator=g), torch.randn(2, Q4_H, generator=g)]
    W = {k: f64(v) for k, v in lw.items()}
    want = []
    for x in xs:
        for row in f64(x):
            lg = W["mlp.gate.weight"] @ row
            p = np.exp(lg - lg.max())
            p /= p.sum()
            top = np.argsort(-p)[:2]
            w = p[top] / p[top].sum()
            y = np.zeros(Q4_H)
            for e, we in zip(top, w):
                h = W["mlp.experts.gate_up_proj"][e] @ row
                y += we * (W["mlp.experts.down_proj"][e] @ (silu_np(h[:8]) * h[8:]))
            sh = W["mlp.shared_expert.down_proj.weight"] @ (silu_np(W["mlp.shared_expert.gate_proj.weight"] @ row)
                                                           * (W["mlp.shared_expert.up_proj.weight"] @ row))
            want.append(y + sh * sig(W["mlp.shared_expert_gate.weight"] @ row))
    got = q4.moe_block(cfg, lw, xs)
    assert [t.shape[0] for t in got] == [3, 2]
    close(torch.cat(got), np.stack(want), what="moe")


def test_q4_gate_probe(root):
    V = 248320
    base = np.full(512, 2.0)
    blk = np.repeat(np.linspace(-0.3, 0.9, 32), 16)  # autocorrelated: constant inside each 16-token block
    alt = np.tile(np.r_[np.full(16, 1.0), np.full(16, -0.9)], 16)[:512]  # per block +1.0 / -0.9: mean 0.05
    hits = lambda f: np.arange(512) < int(512 * f)
    nan_b = base.copy()
    nan_b[5] = np.nan
    nan_both = base.copy()
    nan_both[5] = np.nan
    wob = base + 0.5 + 0.01 * np.sin(np.arange(512))
    cases = [  # name, nll_sigmoid, hit_sigmoid, nll_silu, hit_silu, expected subset
        ("sigmoid-wins", base, hits(.5), wob, hits(.5), dict(chosen="sigmoid", decisive=1, ref_ok=1)),
        ("silu-wins", wob, hits(.5), base, hits(.5), dict(chosen="silu", decisive=1, ref_ok=1)),
        ("non-decisive", base, hits(.5), base + alt, hits(.5), dict(decisive=0)),
        ("nonfinite-counted-as-loss", base, hits(.5), nan_b, hits(.5),
         dict(nonfinite_silu=1, nonfinite_sigmoid=0, chosen="sigmoid")),
        ("both-nonfinite-d0", nan_both, hits(.5), nan_both, hits(.5),
         dict(nonfinite_sigmoid=1, nonfinite_silu=1, chosen="silu", ref_ok=0, diff_mean=0.0)),
        ("ref-ok-nll-bound", np.full(512, 4.9), hits(.3), np.full(512, 9.0), hits(.3), dict(chosen="sigmoid", ref_ok=1)),
        ("ref-bad-nll", np.full(512, 5.1), hits(.3), np.full(512, 9.0), hits(.3), dict(chosen="sigmoid", ref_ok=0)),
        ("ref-bad-top1", np.full(512, 4.0), hits(.2), np.full(512, 9.0), hits(.3), dict(chosen="sigmoid", ref_ok=0)),
        ("ref-ok-top1-edge", np.full(512, 4.0), hits(.25), np.full(512, 9.0), hits(.0), dict(chosen="sigmoid", ref_ok=1)),
    ]
    for name, na, ha, nb, hb, want in cases:
        got = q4.probe_statistics(na, ha, nb, hb, V)
        for k, v in want.items():
            assert got[k] == v, f"{name}: {k} {got[k]} != {v} ({got})"
    # non-finite term scored 2 ln(vocab) for that stream
    got = q4.probe_statistics(base, hits(.5), nan_b, hits(.5), V)
    assert abs(got["silu_nll"] - (511 * 2.0 + 2 * math.log(V)) / 512) < 1e-9
    assert got["diff_mean"] > 0 and got["blocks"] == 32
    # both signs: |diff_mean| is printed, the sign is `chosen`
    pos = q4.probe_statistics(base, hits(.5), base + 0.3 + blk * 0.01, hits(.5), V)
    neg = q4.probe_statistics(base + 0.3 + blk * 0.01, hits(.5), base, hits(.5), V)
    assert pos["chosen"] == "sigmoid" and neg["chosen"] == "silu" and abs(pos["diff_mean"] - neg["diff_mean"]) < 1e-9
    # block SE is not the naive per-token SE on an autocorrelated array (constant per 16-token block: 4x)
    got = q4.probe_statistics(base, hits(.5), base + blk, hits(.5), V)
    naive = float(np.std(blk, ddof=1) / math.sqrt(512))
    assert got["diff_se"] > 2 * naive, (got["diff_se"], naive)
    # the printed line carries every field
    line = q4.probe_line(got, "ab" * 32)
    for f in ("tokens=512", "passage_sha256=", "sigmoid_nll=", "silu_nll=", "nonfinite_sigmoid=", "nonfinite_silu=",
              "diff_mean=", "diff_se=", "blocks=32", "decisive=", "chosen=", "chosen_top1=", "ref_ok="):
        assert f in line, f
    # stream isolation (RT-65): the two-stream pass equals two single-stream passes (TOL 1e-4)
    d = q4_write(Path(root) / "q4iso")
    ids = [int(i) for i in torch.randint(0, Q4_V, (17,), generator=torch.Generator().manual_seed(9))]
    two = q4.nll_arrays(d, ids, ["sigmoid", "silu"])
    one = {g: q4.nll_arrays(d, ids, [g])[g] for g in ("sigmoid", "silu")}
    for g in ("sigmoid", "silu"):
        diff = float(np.abs(two[g][0] - one[g][0]).max())
        assert diff <= TOL, f"stream {g} isolation diff {diff}"
        assert (two[g][1] == one[g][1]).all()
    assert float(np.abs(two["sigmoid"][0] - two["silu"][0]).max()) > TOL  # control: the streams really differ


def test_q4_end_to_end(root):
    root = Path(root)
    d = q4_write(root / "q4")
    rc, line = run_cli(["available", "--hf-dir", str(d)])
    assert rc == 0 and line == "HF_REF level=full reason=ok", line
    bad = q4_write(root / "q4bad", drop="model.language_model.layers.0.mlp.gate.weight")
    rc, line = run_cli(["available", "--hf-dir", str(bad)])
    assert line.startswith("HF_REF level=none reason=key-mismatch"), line
    seqs = [[3, 7, 11, 5, 9], [2, 4, 6, 8, 10, 12, 14]]
    out = root / "q4out"
    rc, line = run_cli(["logits", "--hf-dir", str(d), "--ids", json.dumps(seqs), "--out", str(out)])
    assert rc == 0 and "sequences=2 positions=12 layers=4" in line, line
    for j, s in enumerate(seqs):
        got = me_metrics.read_logits(out / str(j))
        assert len(got) == len(s)
        rows = np.stack([np.asarray(r) for _, r in got])
        assert rows.shape == (len(s), Q4_V) and np.isfinite(rows).all()
        del got, rows
        for i in range(4):
            assert np.fromfile(out / str(j) / f"layer_{i}.f32", dtype="<f4").shape == (Q4_H,)
    # causality: a longer sequence reproduces the prefix rows
    lg, _, _, _ = q4.run_logits(d, [seqs[1], seqs[1][:4]])
    assert float(np.abs(lg[0, :4] - lg[1, :4]).max()) <= TOL
    # --gdn-gate changes only the GDN gate: an all-FA model is identical under both, a GDN model is not
    fa = q4_write(root / "q4fa", layer_types=["full_attention"] * 2)
    a, b = (q4.run_logits(fa, [seqs[1]], gdn_gate=g)[0] for g in ("sigmoid", "silu"))
    assert float(np.abs(a - b).max()) == 0.0
    a, b = (q4.run_logits(d, [seqs[1]], gdn_gate=g)[0] for g in ("sigmoid", "silu"))
    assert float(np.abs(a - b).max()) > TOL
    # dense attention beyond the indexer budget is refused
    try:
        q4.run_logits(d, [[i % Q4_V for i in range(65)]])  # in-vocab ids (Q4_V < 65), so the budget check is reached
        raise AssertionError("a sequence beyond indexer_budget must be refused")
    except q4.RefError:
        pass
    keys = {r["key"]: r["value"] for r in json.loads((Path(__file__).resolve().parents[1] / "thresholds.json").read_text())}
    assert (keys["2b2.q5_k.kl_mean"], keys["2b2.q5_k.kl_p99"], keys["2b2.q5_k.top1_lo95"]) == (0.10, 1.0, 0.80)


def q4_tests(root):
    test_q4_hc_math()
    test_q4_ple_hash()
    test_q4_gdn_step()
    test_q4_fa_gated()
    test_q4_moe()
    test_q4_gate_probe(root)
    test_q4_end_to_end(root)


# --------------------------------------------------------------------------------------------- muse_glimmer
MG_V, MG_H, MG_I, MG_L, MG_NH, MG_NKV, MG_HD, MG_WIN = 40, 16, 24, 4, 4, 2, 8, 4
MG_THETA = 10000.0


def mg_text_cfg():
    return dict(vocab_size=MG_V, hidden_size=MG_H, intermediate_size=MG_I, num_hidden_layers=MG_L,
                num_attention_heads=MG_NH, num_key_value_heads=MG_NKV, head_dim=MG_HD, rms_norm_eps=1e-5,
                post_norm_eps=1e-8, qk_scale_factor=3.87, output_multiplier=0.5, final_logit_softcapping=5.0,
                sliding_window=MG_WIN, rope_parameters={"rope_theta": MG_THETA, "rope_type": "default"},
                layer_types=["sliding_attention"] * 3 + ["full_attention"],
                layer_rope_theta=[MG_THETA] * 3 + [0], eos_token_id=1)


def mg_weights(seed=5):
    """Checkpoint-named random f32 weights (layer norm w around 0: gamma = 1 + w)."""
    rng = np.random.default_rng(seed)
    r = lambda *s: (rng.standard_normal(s) / math.sqrt(s[-1])).astype(np.float32)
    nw = lambda: (rng.standard_normal(MG_H) * 0.3).astype(np.float32)
    W = {"embed": rng.standard_normal((MG_V, MG_H)).astype(np.float32), "head": r(MG_V, MG_H), "norm": nw(),
         "layers": []}
    for _ in range(MG_L):
        W["layers"].append({
            "input_layernorm": nw(), "post_attention_layernorm": nw(), "pre_feedforward_layernorm": nw(),
            "post_feedforward_layernorm": nw(),
            "q": r(MG_NH * MG_HD, MG_H), "k": r(MG_NKV * MG_HD, MG_H), "v": r(MG_NKV * MG_HD, MG_H),
            "g": r(MG_NH * MG_HD, MG_H), "o": r(MG_H, MG_NH * MG_HD),
            "gate": r(MG_I, MG_H), "up": r(MG_I, MG_H), "down": r(MG_H, MG_I)})
    return W


MG_NAMES = {"input_layernorm": "input_layernorm.weight", "post_attention_layernorm": "post_attention_layernorm.weight",
            "pre_feedforward_layernorm": "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm": "post_feedforward_layernorm.weight", "q": "self_attn.q_proj.weight",
            "k": "self_attn.k_proj.weight", "v": "self_attn.v_proj.weight", "g": "self_attn.gate_proj.weight",
            "o": "self_attn.o_proj.weight", "gate": "mlp.gate_proj.weight", "up": "mlp.up_proj.weight",
            "down": "mlp.down_proj.weight"}


def mg_write_bf16_dir(d, W):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"model_type": "muse_glimmer", "dtype": "bfloat16",
                                               "text_config": mg_text_cfg()}), encoding="utf-8")
    t = {"model.language_model.embed_tokens.weight": W["embed"], "lm_head.weight": W["head"],
         "model.language_model.norm.weight": W["norm"]}
    for i, lw in enumerate(W["layers"]):
        for k, n in MG_NAMES.items():
            t[f"model.language_model.layers.{i}.{n}"] = lw[k]
    st.save_file({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in t.items()}, str(d / "model.safetensors"))


def mg_qk_permute(a, n_head):
    """The GGUF converter's q/k row permute (llama `permute`): HF row h*hd + j*hd/2 + i -> h*hd + 2*i + j."""
    a = np.asarray(a)
    return a.reshape(n_head, 2, a.shape[0] // n_head // 2, a.shape[1]).swapaxes(1, 2).reshape(a.shape)


def mg_write_gguf(path, W, qk_perturb=None, qk_permute=True):
    import gguf
    w = gguf.GGUFWriter(str(path), "muse-glimmer")
    perm = {"q": MG_NH, "k": MG_NKV} if qk_permute else {}
    add = lambda n, a: w.add_tensor(n, np.ascontiguousarray(a, dtype=np.float32))
    add("token_embd.weight", W["embed"])
    add("output.weight", W["head"])
    add("output_norm.weight", W["norm"])  # the final norm is stored plain
    for i, lw in enumerate(W["layers"]):
        p = f"blk.{i}."
        for g, h in (("attn_norm", "input_layernorm"), ("post_attention_norm", "post_attention_layernorm"),
                     ("ffn_norm", "pre_feedforward_layernorm"), ("post_ffw_norm", "post_feedforward_layernorm")):
            add(p + g + ".weight", lw[h] + 1.0)  # layer norms store 1 + w
        for g, h in (("attn_q", "q"), ("attn_k", "k"), ("attn_v", "v"), ("attn_gate", "g"), ("attn_output", "o"),
                     ("ffn_gate", "gate"), ("ffn_up", "up"), ("ffn_down", "down")):
            add(p + g + ".weight", mg_qk_permute(lw[h], perm[h]) if h in perm else lw[h])
        qn = np.full(MG_HD, 3.87, dtype=np.float32)
        if qk_perturb == i:
            qn[2] += 0.01
        add(p + "attn_q_norm.weight", qn)
        add(p + "attn_k_norm.weight", np.ones(MG_HD, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def mg_numpy_forward(W, ids, theta_on=(1, 1, 1, 0), window=MG_WIN, gate=True):
    """Independent dense f64 forward: full TxT attention with an explicit mask, no blocking."""
    f = lambda a: np.asarray(a, dtype=np.float64)
    ms = lambda x, e: x / np.sqrt((x * x).mean(-1, keepdims=True) + e)
    cn = lambda x, w, e: ms(x, e) * (1.0 + f(w))
    sg = lambda x: 1.0 / (1.0 + np.exp(-x))
    t = len(ids)
    h = ms(f(W["embed"])[ids], 1e-5)
    inv = 1.0 / MG_THETA ** (np.arange(0, MG_HD, 2) / MG_HD)
    ang = np.arange(t)[:, None] * inv[None]
    cos, sin = np.concatenate([np.cos(ang)] * 2, -1)[:, None], np.concatenate([np.sin(ang)] * 2, -1)[:, None]
    rot = lambda x: x * cos + np.concatenate([-x[..., MG_HD // 2:], x[..., :MG_HD // 2]], -1) * sin
    for i, lw in enumerate(W["layers"]):
        x = cn(h, lw["input_layernorm"], 1e-5)
        q = (x @ f(lw["q"]).T).reshape(t, MG_NH, MG_HD)
        k = (x @ f(lw["k"]).T).reshape(t, MG_NKV, MG_HD)
        v = (x @ f(lw["v"]).T).reshape(t, MG_NKV, MG_HD)
        q, k = ms(q, 1e-5) * 3.87, ms(k, 1e-5)
        if theta_on[i]:
            q, k = rot(q), rot(k)
        k, v = np.repeat(k, MG_NH // MG_NKV, 1), np.repeat(v, MG_NH // MG_NKV, 1)
        sc = np.einsum("thd,shd->hts", q, k) / math.sqrt(MG_HD)
        ti, si = np.arange(t)[:, None], np.arange(t)[None, :]
        ok = si <= ti
        if i < 3:
            ok = ok & (ti - si < window)
        sc = np.where(ok[None], sc, -np.inf)
        pr = np.exp(sc - sc.max(-1, keepdims=True))
        pr /= pr.sum(-1, keepdims=True)
        ctx = np.einsum("hts,shd->thd", pr, v).reshape(t, -1)
        if gate:
            ctx = ctx * sg(x @ f(lw["g"]).T)
        h = h + cn(ctx @ f(lw["o"]).T, lw["post_attention_layernorm"], 1e-8)
        m = cn(h, lw["pre_feedforward_layernorm"], 1e-5)
        a = m @ f(lw["gate"]).T
        m = ((a * sg(a)) * (m @ f(lw["up"]).T)) @ f(lw["down"]).T
        h = h + cn(m, lw["post_feedforward_layernorm"], 1e-8)
    lg = (ms(h, 1e-5) * f(W["norm"])) @ f(W["head"]).T * 0.5
    return np.tanh(lg / 5.0) * 5.0


def mg_logits(d, seqs, weights="bf16", **cfg_set):
    cfg = mg.load_cfg(d)
    for k, v in cfg_set.items():
        setattr(cfg, k, v)
    return list(mg.iter_logits(d, seqs, weights, cfg))


def test_mg_all(root):
    W = mg_weights()
    d = Path(root) / "mg_bf16"
    mg_write_bf16_dir(d, W)
    assert mg.available(d) is None
    assert mg.weights_source_id("bf16") == "bf16" and mg.weights_source_id("gguf:/a/b/x.gguf") == "gguf:x.gguf"
    ids = [3, 9, 1, 17, 5, 22, 8, 30, 2, 11, 6]  # 11 tokens > window 4
    want = mg_numpy_forward(W, ids)
    got = mg_logits(d, [ids])[0][1]
    assert got.shape == (11, MG_V) and float(np.abs(got - want).max()) <= 1e-4, float(np.abs(got - want).max())
    old = mg.QBLOCK
    mg.QBLOCK = 3  # block boundaries inside the window
    try:
        assert float(np.abs(mg_logits(d, [ids])[0][1] - want).max()) <= 1e-4
    finally:
        mg.QBLOCK = old
    # each branch flips the output when mutated (positive controls of the equality above)
    muts = {"nope": dict(layer_rope_theta=[MG_THETA] * MG_L), "window": dict(window=100), "gate": dict(gate=False),
            "softcap": dict(softcap=1.0)}
    for name, kw in muts.items():
        alt = mg_logits(d, [ids], **kw)[0][1]
        assert float(np.abs(alt - got).max()) > 1e-2, f"{name} mutation did not change the output"
    assert float(np.abs(mg_numpy_forward(W, ids, theta_on=(1, 1, 1, 1)) - want).max()) > 1e-2
    # generator: one unpadded sequence per step
    seqs = [ids[:5], ids]
    g = mg.iter_logits(d, seqs, "bf16")
    assert iter(g) is g
    rows = list(g)
    assert [r[0] for r in rows] == [0, 1] and [r[1].shape for r in rows] == [(5, MG_V), (11, MG_V)]
    assert len(rows[0][2]) == MG_L and rows[0][2][0].shape == (MG_H,)
    assert float(np.abs(rows[0][1] - mg_logits(d, [ids[:5]])[0][1]).max()) <= 1e-5
    full, hidden, n_layers, peak = mg.run_logits(d, seqs)
    assert full.shape == (2, 11, MG_V) and n_layers == MG_L and peak > 0 and (full[0, 5:] == 0).all()
    # gguf source: same logits, the QKNORM line once; one perturbed q-norm element is rc 2
    gp = Path(root) / "mg.gguf"
    mg_write_gguf(gp, W)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gg = list(mg.iter_logits(d, [ids], f"gguf:{gp}"))
    assert buf.getvalue().count(f"QKNORM layers={MG_L} q=3.87 k=1 const=true") == 1, buf.getvalue()
    assert float(np.abs(gg[0][1] - want).max()) <= 1e-4
    # positive control of the q/k un-permute: a GGUF holding the HF row order (no converter permute) differs
    np_path = Path(root) / "mg_noperm.gguf"
    mg_write_gguf(np_path, W, qk_permute=False)
    with contextlib.redirect_stdout(io.StringIO()):
        gn = list(mg.iter_logits(d, [ids], f"gguf:{np_path}"))
    assert float(np.abs(gn[0][1] - want).max()) > 1e-2, "q/k un-permute had no effect"
    bad = Path(root) / "mg_bad.gguf"
    mg_write_gguf(bad, W, qk_perturb=2)
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        rc = mg.main(["--hf-dir", str(d), "--weights", f"gguf:{bad}", "--probe-layer", "0"])
    assert rc == 2 and "HF_REF error: qk norm not constant layer=2" in err.getvalue(), (rc, err.getvalue())
    # CLI: probe lines, a LAYER-TIME per layer, PEAK-RSS with the head tail
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = mg.main(["--hf-dir", str(d), "--probe-layer", "0,3", "--tokens", "8", "--head"])
    text = out.getvalue()
    assert rc == 0 and text.count("LAYER-TIME layer=") == 2 and text.count("PROBE-LAYER layer=") == 2, text
    assert "layer=3 kind=full_attention nope=1" in text
    assert re.search(r"PEAK-RSS bytes=\d+ tokens=8 layer=3 head=1\s*$", text), text


def main():
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        guard_cases(root)

        cfg = tiny_config()
        model = transformers.Qwen3_5MoeForConditionalGeneration(cfg).float().eval()
        ref_hidden = {}
        for i, layer in enumerate(model.model.language_model.layers):
            layer.register_forward_hook(
                lambda m, a, o, i=i: ref_hidden.__setitem__(i, (o[0] if isinstance(o, tuple) else o)))
        hf = root / "hf"
        hf.mkdir()
        write_model(hf, model, cfg)

        rc, line = run_cli(["available", "--hf-dir", str(hf)])
        assert rc == 0 and line.startswith("HF_REF level=full"), line

        seqs = [[3, 7, 11, 5, 9], [2, 4, 6, 8, 10, 12, 14, 16, 18]]
        out = root / "out"
        rc, line = run_cli(["logits", "--hf-dir", str(hf), "--ids", json.dumps(seqs), "--out", str(out)])
        assert rc == 0 and "sequences=2 positions=14 layers=2" in line, line

        for j, s in enumerate(seqs):
            with torch.inference_mode():
                want = model(input_ids=torch.tensor([s]), attention_mask=torch.ones(1, len(s), dtype=torch.long),
                             use_cache=False).logits[0].float().numpy()
            got = me_metrics.read_logits(out / str(j))
            assert len(got) == len(s)
            for p, (line_j, row) in enumerate(got):
                assert line_j["pos"] == p and line_j["seq"] == j and line_j["phase"] == "prefill"
                assert line_j["chosen"] == int(np.argmax(want[p]))
                diff = float(np.abs(np.asarray(row) - want[p]).max())
                assert diff <= TOL, f"seq {j} pos {p} logits diff {diff}"
            del got, row  # an open memmap blocks the temp dir cleanup on Windows
            for i in range(2):
                w = ref_hidden[i][0, -1].float().numpy()  # hooks hold the forward of sequence j just run
                g = np.fromfile(out / str(j) / f"layer_{i}.f32", dtype="<f4")
                assert g.shape == (64,)
                diff = float(np.abs(g - w).max())
                assert diff <= TOL, f"seq {j} layer {i} hidden diff {diff}"

        bad = root / "bad"
        bad.mkdir()
        write_model(bad, model, cfg, index_rename=("lm_head.weight", "lm_head.renamed"))
        rc, line = run_cli(["available", "--hf-dir", str(bad)])
        assert rc == 0 and line.startswith("HF_REF level=none reason=key-mismatch"), line

        assert me_hf_ref.cache_key(hf, [[1, 2], [3]]) != me_hf_ref.cache_key(hf, [[1, 2], [4]])
        assert me_hf_ref.cache_key(hf, [[1, 2], [3]]) == me_hf_ref.cache_key(hf, [[1, 2], [3]])
        assert me_hf_ref.cache_key(hf, [[1, 2], [3]]) != me_hf_ref.cache_key(bad, [[1, 2], [3]])
        cache = root / "cache"
        os.environ["LAIATH_ME_REF_CACHE"] = str(cache)
        cache.mkdir()
        out2, out3 = root / "out2", root / "out3"
        assert run_cli(["logits", "--hf-dir", str(hf), "--ids", json.dumps(seqs[0]), "--out", str(out2)])[0] == 0
        assert (cache / me_hf_ref.cache_key(hf, [seqs[0]]) / "0" / "logits.bin").is_file()
        rc, line = run_cli(["logits", "--hf-dir", str(hf), "--ids", json.dumps(seqs[0]), "--out", str(out3)])
        assert rc == 0 and "cached=1" in line, line
        rc, line = run_cli(["logits", "--hf-dir", str(bad), "--ids", json.dumps(seqs[0]), "--out", str(root / "out4")])
        assert "cached=1" not in line, line  # another checkpoint never reads this cache entry
        del os.environ["LAIATH_ME_REF_CACHE"]
        a = me_metrics.read_logits(out2 / "0")
        b = me_metrics.read_logits(out3 / "0")
        assert len(a) == len(b) == 5 and (np.asarray(a[0][1]) == np.asarray(b[0][1])).all()
        del a, b
        q4_tests(root)
        test_mg_all(root)
    print("HF_REF_SELFTEST PASS")


if __name__ == "__main__":
    main()
