#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Layer-streamed BF16 reference forward of the qwen4_moe text path (WP-ORACLE-a, D16).

No released transformers ships `qwen4_moe` (scope A2), so the text path is written here from the safetensors key
names and `config.json` `text_config`; the engine is not imported. CPU, BF16 weights, F32 activations; one decoder
layer resident at a time. Teacher-forced: next-token logits at every input position.

  gate-probe --hf-dir <d> --passage <file> [--tokens 512]   GDN-GATE-PROBE line (sigmoid vs silu GDN output gate)
  --hf-dir <d> --probe-layer 0,1 [--tokens 8]                run those layers on a short id run, print PEAK-RSS bytes=<n>

Dense full attention is exact only while the sequence fits the indexer budget (top_k 2048): the sparse indexer then
keeps every token, so it is not modelled and `len <= indexer_budget` is asserted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

try:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
except ImportError as e:
    raise SystemExit(f"hf_ref_qwen4moe: {e}")

MODEL_TYPE = "qwen4_moe"
HC = 4
LAYER = "model.language_model.layers.{}."
EMBED = "model.language_model.embed_tokens.weight"
MIXER = "model.language_model.hyper_connection_mixer."
M64 = (1 << 64) - 1
DEFAULT_GDN_GATE = "sigmoid"  # text_config.output_gate_type
# Norm families whose checkpoint weight w means gamma = 1 + w. The GGUF stores each of them as w + 1 (hc_*_norm, q/k
# norm, output_hc_norm, ple_norm_key/query/conv; ssm_norm stored as w), task 12-05 debug-graph-16 exp-1.
DEFAULT_PLUS1 = ("hc", "qk", "ple")
PROBE_BLOCK = 16
NLL_MAX = 5.0
TOP1_MIN = 0.25


class RefError(Exception):
    pass


# --------------------------------------------------------------------------------------------- config / checkpoint
class Cfg:
    def __init__(self, raw):
        t = raw.get("text_config") or raw
        self.vocab = int(t["vocab_size"])
        self.H = int(t["hidden_size"])
        self.n_layers = int(t["num_hidden_layers"])
        self.layer_types = list(t["layer_types"])
        self.eps = float(t["rms_norm_eps"])
        self.nh = int(t["num_attention_heads"])
        self.nkv = int(t["num_key_value_heads"])
        self.hd = int(t["head_dim"])
        rp = t.get("rope_parameters") or {}
        self.theta = float(rp.get("rope_theta", t.get("rope_theta", 1e7)))
        self.partial = float(rp.get("partial_rotary_factor", t.get("partial_rotary_factor", 0.25)))
        self.lk = int(t["linear_num_key_heads"])
        self.lv = int(t["linear_num_value_heads"])
        self.lkd = int(t["linear_key_head_dim"])
        self.lvd = int(t["linear_value_head_dim"])
        self.n_exp = int(t["num_experts"])
        self.topk = int(t["num_experts_per_tok"])
        self.norm_topk = bool(t.get("norm_topk_prob", True))
        self.ple_dim = int(t["ple_embed_dim"])
        self.ple_kernel = int(t["ple_conv_kernel_size"])
        self.ngram = int(t["ngram_size"])
        self.hpn = int(t["heads_per_ngram"])
        eos = t["eos_token_id"]
        self.eos = int(eos[0] if isinstance(eos, list) else eos)
        self.budget = int(t["indexer_budget"])
        self.n_ple_heads = (self.ngram - 1) * self.hpn
        self.ple_row = self.ple_dim // self.n_ple_heads


def load_cfg(hf_dir):
    p = Path(hf_dir) / "config.json"
    if not p.is_file():
        raise RefError("no-config")
    return Cfg(json.loads(p.read_text(encoding="utf-8")))


def is_qwen4moe(raw):
    return isinstance(raw, dict) and raw.get("model_type") == MODEL_TYPE


class Ckpt:
    def __init__(self, hf_dir):
        self.dir = Path(hf_dir)
        idx = self.dir / "model.safetensors.index.json"
        if idx.is_file():
            self.map = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
        else:
            one = self.dir / "model.safetensors"
            with safe_open(str(one), "pt", "cpu") as f:
                self.map = {k: one.name for k in f.keys()}
        self._h = {}

    def _handle(self, name):
        shard = self.map[name]
        if shard not in self._h:
            self._h[shard] = safe_open(str(self.dir / shard), "pt", "cpu")
        return self._h[shard]

    def get(self, name):
        return self._handle(name).get_tensor(name)

    def slice(self, name):
        return self._handle(name).get_slice(name)

    def layer(self, i):
        p = LAYER.format(i)
        return {k[len(p):]: self.get(k) for k in self.map
                if k.startswith(p) and "ngram_embedding.shard_" not in k}


def available(hf_dir):
    """None when the checkpoint is usable by this reference, else a reason string. Reads no tensor."""
    d = Path(hf_dir)
    if not d.is_dir():
        return "no-dir"
    if not any(d.glob("*.safetensors")):
        return "no-safetensors"
    p = d / "config.json"
    if not p.is_file():
        return "no-config"
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not is_qwen4moe(raw):
        return f"model-type-{raw.get('model_type')}"
    text = raw.get("text_config") or {}
    if raw.get("quantization_config") or text.get("quantization_config"):
        return "quantized"
    dt = raw.get("torch_dtype") or raw.get("dtype") or text.get("torch_dtype") or text.get("dtype")
    if str(dt).replace("torch.", "") != "bfloat16":
        return f"dtype-{dt}"
    try:
        cfg = Cfg(raw)
        ck = Ckpt(d)
    except (KeyError, ValueError, OSError) as e:
        return f"build-failed {type(e).__name__}: {e}"
    need = [EMBED, "lm_head.weight"] + [MIXER + s for s in
                                        ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")]
    for i in range(cfg.n_layers):
        p = LAYER.format(i)
        mix = "linear_attn.in_proj_qkv.weight" if cfg.layer_types[i] == "linear_attention" else "self_attn.q_proj.weight"
        need += [p + s for s in ("attn_hyper_connection.hc_norm.weight", "mlp_hyper_connection.hc_norm.weight",
                                 "mlp.gate.weight", "mlp.experts.gate_up_proj", mix)]
    missing = [k for k in need if k not in ck.map]
    if missing:
        return f"key-mismatch {len(missing)} first={missing[0]}"
    return None


# --------------------------------------------------------------------------------------------- numerics
def rms(x, w, eps, plus1):
    """RMSNorm over the last dim; gamma = w (+ 1 for the zero-centred families)."""
    g = w.float() + (1.0 if plus1 else 0.0)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g


def lin(x, w):
    return x @ w.float().T


def hc_norm(res, gamma, eps, plus1):
    """res [T, hc, H] -> grouped RMSNorm (one RMS per stream) * gamma[hc*H]."""
    return rms(res, gamma.float().view(HC, -1), eps, plus1)


def hc_inject(xn, w_inject):
    """Inject logits [T, hc] = W_inject[hc, hc*H] . xn (applied to the next residual update)."""
    return xn.reshape(xn.shape[0], -1) @ w_inject.float().T


def hc_mix(xn, w_down, w_up):
    """Stream collapse [T, H]: (1/hc) sum_s xn_s * sigmoid(up(silu(down(xn) / hc)))."""
    t = xn.shape[0]
    lo = F.silu((xn.reshape(t, -1) @ w_down.float().T) / HC)
    gate = (lo @ w_up.float().T).view(t, HC, -1)
    return (xn * torch.sigmoid(gate)).sum(1) / HC


def hc_combine(res, block, inj):
    """res_s += block * 2 * sigmoid(inj_s / hc)."""
    return res + block[:, None, :] * (2.0 * torch.sigmoid(inj / HC))[:, :, None]


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def gdn_mixer(cfg, lw, x, gate_act):
    """Gated delta rule linear attention. x [T, H] -> [T, H]. gate_act: activation of the RMSNormGated output gate."""
    t = x.shape[0]
    p = "linear_attn."
    qkv = lin(x, lw[p + "in_proj_qkv.weight"])
    z = lin(x, lw[p + "in_proj_z.weight"]).view(t, cfg.lv, cfg.lvd)
    b = lin(x, lw[p + "in_proj_b.weight"])
    a = lin(x, lw[p + "in_proj_a.weight"])
    cw = lw[p + "conv1d.weight"].float()
    c, k_sz = qkv.shape[1], cw.shape[-1]
    y = F.silu(F.conv1d(qkv.T[None], cw, groups=c, padding=k_sz - 1)[0, :, :t].T)
    q, k, v = torch.split(y, [cfg.lk * cfg.lkd, cfg.lk * cfg.lkd, cfg.lv * cfg.lvd], dim=-1)
    rep = cfg.lv // cfg.lk
    q = q.reshape(t, cfg.lk, cfg.lkd).repeat_interleave(rep, 1)
    k = k.reshape(t, cfg.lk, cfg.lkd).repeat_interleave(rep, 1)
    v = v.reshape(t, cfg.lv, cfg.lvd)
    q = l2norm(q) * cfg.lkd ** -0.5
    k = l2norm(k)
    beta = torch.sigmoid(b)
    g = -torch.exp(lw[p + "A_log"].float()) * F.softplus(a + lw[p + "dt_bias"].float())
    state = torch.zeros(cfg.lv, cfg.lkd, cfg.lvd)
    o = torch.empty(t, cfg.lv, cfg.lvd)
    for i in range(t):
        state = state * torch.exp(g[i])[:, None, None]
        kv = (state * k[i][:, :, None]).sum(1)
        delta = (v[i] - kv) * beta[i][:, None]
        state = state + k[i][:, :, None] * delta[:, None, :]
        o[i] = (state * q[i][:, :, None]).sum(1)
    on = rms(o, lw[p + "norm.weight"], cfg.eps, False) * gate_act(z)
    return lin(on.reshape(t, -1), lw[p + "out_proj.weight"])


def rope(x, theta, rot):
    """Partial RoPE on the first `rot` dims, rotate_half layout; text positions are equal in all M-RoPE sections."""
    t = x.shape[0]
    inv = theta ** (-torch.arange(0, rot, 2, dtype=torch.float32) / rot)
    ang = torch.arange(t, dtype=torch.float32)[:, None] * inv[None]
    cos, sin = torch.cat([ang.cos()] * 2, -1)[:, None, :], torch.cat([ang.sin()] * 2, -1)[:, None, :]
    xr, xp = x[..., :rot], x[..., rot:]
    h = rot // 2
    rh = torch.cat([-xr[..., h:], xr[..., :h]], -1)
    return torch.cat([xr * cos + rh * sin, xp], -1)


def fa_mixer(cfg, lw, x, plus1_qk):
    """Gated GQA attention, dense causal. Valid while the indexer keeps every token (len <= indexer_budget)."""
    t = x.shape[0]
    if t > cfg.budget:
        raise RefError(f"sequence length {t} > indexer_budget {cfg.budget}: dense attention is not exact")
    p = "self_attn."
    q, gate = lin(x, lw[p + "q_proj.weight"]).view(t, cfg.nh, 2 * cfg.hd).chunk(2, -1)
    k = lin(x, lw[p + "k_proj.weight"]).view(t, cfg.nkv, cfg.hd)
    v = lin(x, lw[p + "v_proj.weight"]).view(t, cfg.nkv, cfg.hd)
    q = rms(q, lw[p + "q_norm.weight"], cfg.eps, plus1_qk)
    k = rms(k, lw[p + "k_norm.weight"], cfg.eps, plus1_qk)
    rot = int(cfg.hd * cfg.partial)
    q, k = rope(q, cfg.theta, rot), rope(k, cfg.theta, rot)
    rep = cfg.nh // cfg.nkv
    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    sc = torch.einsum("thd,shd->hts", q, k) / math.sqrt(cfg.hd)
    sc = sc.masked_fill(torch.triu(torch.ones(t, t, dtype=torch.bool), 1)[None], float("-inf"))
    o = torch.einsum("hts,shd->thd", torch.softmax(sc, -1), v) * torch.sigmoid(gate)
    return lin(o.reshape(t, -1), lw[p + "o_proj.weight"])


def moe_block(cfg, lw, xs):
    """Routed top-k experts (softmax router, renormalised top-k) + shared expert with sigmoid gate.
    xs: list of [T_k, H]; rows are independent, so the experts run once over the concatenation."""
    x = torch.cat(xs, 0)
    pr = torch.softmax(lin(x, lw["mlp.gate.weight"]), -1)
    tv, ti = torch.topk(pr, cfg.topk, -1)
    if cfg.norm_topk:
        tv = tv / tv.sum(-1, keepdim=True)
    out = torch.zeros_like(x)
    gu, dn = lw["mlp.experts.gate_up_proj"], lw["mlp.experts.down_proj"]
    for e in torch.unique(ti).tolist():
        rows, slot = (ti == e).nonzero(as_tuple=True)
        g, u = (x[rows] @ gu[e].float().T).chunk(2, -1)
        y = (F.silu(g) * u) @ dn[e].float().T
        out.index_add_(0, rows, y * tv[rows, slot][:, None])
    s = (F.silu(lin(x, lw["mlp.shared_expert.gate_proj.weight"])) * lin(x, lw["mlp.shared_expert.up_proj.weight"]))
    s = lin(s, lw["mlp.shared_expert.down_proj.weight"]) * torch.sigmoid(lin(x, lw["mlp.shared_expert_gate.weight"]))
    out = out + s
    return list(torch.split(out, [a.shape[0] for a in xs], 0))


# --------------------------------------------------------------------------------------------- PLE
def ple_row_ids(hist, cur, mult, offs, vocabs, eos, ngram, hpn):
    """Row ids (global, over all ngram shards) of token `hist[cur]`: hashed n-gram, 2..ngram, `hpn` heads each.
    A missing or EOS predecessor cuts the window; it and everything older read as EOS."""
    ctx = [hist[cur]]
    cut = False
    for s in range(1, ngram):
        t = None if (cut or s > cur) else hist[cur - s]
        cut = cut or t is None or t == eos
        ctx.append(eos if cut else t)
    out = [0] * ((ngram - 1) * hpn)
    for n in range(2, ngram + 1):
        mixed = (ctx[0] * mult[0]) & M64
        for j in range(1, n):
            mixed ^= (ctx[j] * mult[j]) & M64
        for g in range(hpn):
            h = (n - 2) * hpn + g
            out[h] = mixed % vocabs[h] + offs[h]
    return out


class PleReader:
    """Reads PLE rows by slice from `ngram_embedding.shard_<k>` (never the whole table); immutable row cache."""

    def __init__(self, ck, cfg, layer):
        p = LAYER.format(layer) + "ple.ple_embedding."
        u64 = lambda n: [int(v) & M64 for v in ck.get(p + n).tolist()]
        self.mult, self.offs, self.vocabs = u64("layer_multipliers"), u64("ngram_heads_offsets"), u64("ngram_heads_vocab_sizes")
        self.shards = sorted(int(k.rsplit("shard_", 1)[1].split(".")[0]) for k in ck.map if k.startswith(p + "ngram_embedding.shard_"))
        self.slices = {j: ck.slice(f"{p}ngram_embedding.shard_{j}.weight") for j in self.shards}
        self.rows_per = self.slices[self.shards[0]].get_shape()[0]
        self.cache = {}
        self.cfg = cfg

    def row(self, r):
        if r not in self.cache:
            j, i = divmod(r, self.rows_per)
            self.cache[r] = self.slices[j][i:i + 1].float()[0]
        return self.cache[r]

    def emb(self, ids):
        c = self.cfg
        out = torch.empty(len(ids), c.n_ple_heads * c.ple_row)
        for t in range(len(ids)):
            rows = ple_row_ids(ids, t, self.mult, self.offs, self.vocabs, c.eos, c.ngram, c.hpn)
            out[t] = torch.cat([self.row(r) for r in rows])
        return out


def ple_block(cfg, lw, res, emb, plus1_ple):
    """PLE on the residual streams res [T, hc, H]: gate from normed key/query, depthwise dilated causal conv."""
    t, _, d = res.shape
    p = "ple."
    key = lin(emb, lw[p + "key_proj.weight"]).view(t, HC, d)
    val = lin(emb, lw[p + "value_proj.weight"])
    g = lambda n: lw[p + n + ".weight"].float().view(HC, d)
    kn = rms(key, g("norm_key"), cfg.eps, plus1_ple)
    qn = rms(res, g("norm_query"), cfg.eps, plus1_ple)
    sc = (kn * qn).sum(-1) / math.sqrt(d)
    gate = torch.sigmoid(torch.sign(sc) * sc.abs().sqrt())
    gv = gate[:, :, None] * val[:, None, :]
    x = rms(gv, g("norm_conv"), cfg.eps, plus1_ple).reshape(t, HC * d)
    w = lw[p + "conv1d.weight"].float()[:, 0, :]  # [C, K]
    k_sz, dil = w.shape[1], cfg.ngram
    xp = torch.cat([torch.zeros((k_sz - 1) * dil, HC * d), x], 0)
    y = sum(w[:, k][None] * xp[k * dil:k * dil + t] for k in range(k_sz))
    return res + gv + F.silu(y).view(t, HC, d)


# --------------------------------------------------------------------------------------------- streamed forward
class Stream:
    """All mutable state of one teacher-forced sequence (nothing is shared between streams)."""

    def __init__(self, ids, gate=DEFAULT_GDN_GATE):
        if gate not in ("sigmoid", "silu"):
            raise RefError(f"gdn gate {gate}")
        self.ids, self.gate = [int(i) for i in ids], gate
        self.res = None
        self.hidden = []


GATE_ACT = {"sigmoid": torch.sigmoid, "silu": F.silu}


def _init_stream(ck, cfg, st):
    sl = ck.slice(EMBED)
    rows = {i: sl[i:i + 1].float()[0] for i in sorted(set(st.ids))}
    emb = torch.stack([rows[i] for i in st.ids])
    st.res = emb[:, None, :].repeat(1, HC, 1)
    st.inj = None


def _layer_bytes(lw):
    return sum(v.numel() * v.element_size() for v in lw.values())


def forward_layers(ck, cfg, streams, layers=None, plus1=DEFAULT_PLUS1):
    """Embed, then apply decoder layers `layers` (default all) to every stream, one layer resident. Returns peak bytes."""
    layers = list(range(cfg.n_layers)) if layers is None else list(layers)
    peak = 0
    for st in streams:
        _init_stream(ck, cfg, st)
    ple_cache = {}
    for i in layers:
        lw = ck.layer(i)
        peak = max(peak, _layer_bytes(lw))
        kind = cfg.layer_types[i]
        if "ple.key_proj.weight" in lw:
            if i not in ple_cache:
                ple_cache[i] = PleReader(ck, cfg, i)
            for st in streams:
                st.res = ple_block(cfg, lw, st.res, ple_cache[i].emb(st.ids), "ple" in plus1)
        mixed = []
        for st in streams:
            xn = hc_norm(st.res, lw["attn_hyper_connection.hc_norm.weight"], cfg.eps, "hc" in plus1)
            inj = hc_inject(xn, lw["attn_hyper_connection.block_inject_weight.weight"])
            m = hc_mix(xn, lw["attn_hyper_connection.input_mix_weight_down.weight"],
                       lw["attn_hyper_connection.input_mix_weight_up.weight"])
            out = gdn_mixer(cfg, lw, m, GATE_ACT[st.gate]) if kind == "linear_attention" else fa_mixer(cfg, lw, m, "qk" in plus1)
            st.res = hc_combine(st.res, out, inj)
            xn = hc_norm(st.res, lw["mlp_hyper_connection.hc_norm.weight"], cfg.eps, "hc" in plus1)
            st.inj = hc_inject(xn, lw["mlp_hyper_connection.block_inject_weight.weight"])
            mixed.append(hc_mix(xn, lw["mlp_hyper_connection.input_mix_weight_down.weight"],
                                lw["mlp_hyper_connection.input_mix_weight_up.weight"]))
        for st, blk in zip(streams, moe_block(cfg, lw, mixed)):
            st.res = hc_combine(st.res, blk, st.inj)
            st.hidden.append(st.res[-1].mean(0).clone())
        del lw
    return peak


def head_logits(ck, cfg, streams, plus1=DEFAULT_PLUS1):
    """Final hc collapse (hyper_connection_mixer) + lm_head -> list of logits [T, vocab] f32."""
    g = {n: ck.get(MIXER + n) for n in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")}
    head = ck.get("lm_head.weight").float()
    out = []
    for st in streams:
        xn = hc_norm(st.res, g["hc_norm.weight"], cfg.eps, "hc" in plus1)
        out.append(hc_mix(xn, g["input_mix_weight_down.weight"], g["input_mix_weight_up.weight"]) @ head.T)
    return out


def run_logits(hf_dir, seqs, gdn_gate=DEFAULT_GDN_GATE, plus1=DEFAULT_PLUS1):
    """(logits [n, width, vocab] f32, hidden[layer][seq] vectors, n_layers, peak layer bytes)."""
    cfg, ck = load_cfg(hf_dir), Ckpt(hf_dir)
    streams = [Stream(s, gdn_gate) for s in seqs]
    with torch.inference_mode():
        peak = forward_layers(ck, cfg, streams, plus1=plus1)
        lg = head_logits(ck, cfg, streams, plus1)
    width = max(len(s) for s in seqs)
    out = np.zeros((len(seqs), width, cfg.vocab), dtype=np.float32)
    for j, l in enumerate(lg):
        out[j, :l.shape[0]] = l.numpy()
    hidden = [[st.hidden[i].numpy() for st in streams] for i in range(cfg.n_layers)]
    return out, hidden, cfg.n_layers, peak


# --------------------------------------------------------------------------------------------- gate probe
def nll_arrays(hf_dir, ids, gates, plus1=DEFAULT_PLUS1, layers=None):
    """ONE layer-streamed teacher-forced pass over len(ids)-1 input positions carrying one stream per gate in
    `gates`. Returns {gate: (nll [N] f64 raw, hit [N] bool)}; non-finite terms stay non-finite here."""
    cfg, ck = load_cfg(hf_dir), Ckpt(hf_dir)
    ids = [int(i) for i in ids]
    if len(ids) < 2:
        raise RefError("need at least 2 ids")
    streams = [Stream(ids[:-1], g) for g in gates]
    tgt = torch.tensor(ids[1:])
    with torch.inference_mode():
        forward_layers(ck, cfg, streams, layers=layers, plus1=plus1)
        lg = head_logits(ck, cfg, streams, plus1)
        res = {}
        for g, l in zip(gates, lg):
            nll = (torch.logsumexp(l, -1) - l.gather(1, tgt[:, None])[:, 0]).double().numpy()
            res[g] = (nll, (l.argmax(-1) == tgt).numpy())
    return res


def probe_statistics(nll_a, hit_a, nll_b, hit_b, vocab, block=PROBE_BLOCK):
    """Gate-probe statistic. a = sigmoid stream, b = silu stream; each raw NLL array has one term per token.
    A non-finite term is counted and replaced by 2*ln(vocab) for that stream (a loss, never a skip)."""
    loss = 2.0 * math.log(vocab)
    na, nb = np.array(nll_a, dtype=np.float64), np.array(nll_b, dtype=np.float64)
    bad_a, bad_b = ~np.isfinite(na), ~np.isfinite(nb)
    na[bad_a], nb[bad_b] = loss, loss
    ha, hb = np.array(hit_a, dtype=bool) & ~bad_a, np.array(hit_b, dtype=bool) & ~bad_b
    d = nb - na
    n = len(d)
    blocks = [d[i:i + block].mean() for i in range(0, n, block)]
    diff_mean = float(d.mean())
    se = float(np.std(blocks, ddof=1) / math.sqrt(len(blocks))) if len(blocks) > 1 else float("inf")
    decisive = int(abs(diff_mean) > 2.0 * se)
    chosen = "sigmoid" if diff_mean > 0 else "silu"
    c_nll, c_hit, c_bad = (na, ha, bad_a) if chosen == "sigmoid" else (nb, hb, bad_b)
    top1 = float(c_hit.mean())
    ref_ok = int(float(c_nll.mean()) <= NLL_MAX and top1 >= TOP1_MIN and int(c_bad.sum()) == 0)
    return {"tokens": n, "sigmoid_nll": float(na.mean()), "silu_nll": float(nb.mean()),
            "nonfinite_sigmoid": int(bad_a.sum()), "nonfinite_silu": int(bad_b.sum()),
            "diff_mean": abs(diff_mean), "diff_se": se, "blocks": len(blocks), "decisive": decisive,
            "chosen": chosen, "chosen_top1": top1, "ref_ok": ref_ok}


def probe_line(s, sha):
    return ("GDN-GATE-PROBE tokens={tokens} passage_sha256={sha} sigmoid_nll={sigmoid_nll:.6f} silu_nll={silu_nll:.6f} "
            "nonfinite_sigmoid={nonfinite_sigmoid} nonfinite_silu={nonfinite_silu} diff_mean={diff_mean:.6f} "
            "diff_se={diff_se:.6f} blocks={blocks} decisive={decisive} chosen={chosen} chosen_top1={chosen_top1:.4f} "
            "ref_ok={ref_ok}").format(sha=sha, **s)


def tokenize_passage(hf_dir, text):
    """Ids of the passage with the checkpoint tokenizer: tokenizer.json (tokenizers) when present, else the
    checkpoint's tiktoken.model with the pattern of tokenization_qwen4.py (the real checkpoint ships no tokenizer.json)."""
    d = Path(hf_dir)
    if (d / "tokenizer.json").is_file():
        from tokenizers import Tokenizer
        return Tokenizer.from_file(str(d / "tokenizer.json")).encode(text, add_special_tokens=False).ids
    if (d / "tiktoken.model").is_file():
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe
        pat = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
               r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
        enc = tiktoken.Encoding(name="qwen4", pat_str=pat, mergeable_ranks=load_tiktoken_bpe(str(d / "tiktoken.model")),
                                special_tokens={})
        return enc.encode_ordinary(text)
    raise RefError("no tokenizer.json and no tiktoken.model in --hf-dir")


def cmd_gate_probe(a):
    cfg = load_cfg(a.hf_dir)
    raw = Path(a.passage).read_bytes()
    n = a.tokens
    ids = tokenize_passage(a.hf_dir, raw.decode("utf-8"))
    if len(ids) < n + 1:
        raise RefError(f"passage has {len(ids)} ids, need {n + 1}")
    res = nll_arrays(a.hf_dir, ids[:n + 1], ["sigmoid", "silu"], plus1=_plus1(a))
    s = probe_statistics(res["sigmoid"][0], res["sigmoid"][1], res["silu"][0], res["silu"][1], cfg.vocab)
    print(probe_line(s, hashlib.sha256(raw).hexdigest()))
    return 0


def peak_rss_bytes():
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except ImportError:
        try:
            import psutil
            return int(psutil.Process().memory_info().peak_wset)
        except Exception:
            return 0


def cmd_probe_layers(a):
    cfg, ck = load_cfg(a.hf_dir), Ckpt(a.hf_dir)
    layers = [int(x) for x in a.probe_layer.split(",")]
    n = a.tokens or 8
    st = Stream(list(range(1, n + 1)), a.gdn_gate)
    with torch.inference_mode():
        peak = forward_layers(ck, cfg, [st], layers=layers, plus1=_plus1(a))
    for i, h in zip(layers, st.hidden):
        print(f"PROBE-LAYER layer={i} kind={cfg.layer_types[i]} finite={int(bool(torch.isfinite(h).all()))} "
              f"norm={float(h.norm()):.4f} layer_bytes_max={peak}")
    print(f"PEAK-RSS bytes={peak_rss_bytes()}")
    return 0


def _plus1(a):
    return tuple(x for x in a.plus1.split(",") if x)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=["gate-probe"])
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--passage")
    ap.add_argument("--tokens", type=int, help="gate-probe: number of NLL terms (default 512); probe: id run (default 8)")
    ap.add_argument("--probe-layer", help="comma list of layers to run, e.g. 0,1")
    ap.add_argument("--gdn-gate", choices=["sigmoid", "silu"], default=DEFAULT_GDN_GATE)
    ap.add_argument("--plus1", default=",".join(DEFAULT_PLUS1), help="norm families with gamma = 1 + w: hc,qk,ple")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "gate-probe":
            if not a.passage:
                raise RefError("gate-probe needs --passage")
            a.tokens = a.tokens or 512
            return cmd_gate_probe(a)
        if a.probe_layer:
            return cmd_probe_layers(a)
        raise RefError("nothing to do: give gate-probe or --probe-layer")
    except (RefError, ValueError, OSError) as e:
        print(f"HF_REF error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
