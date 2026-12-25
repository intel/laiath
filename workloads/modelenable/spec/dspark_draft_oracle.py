#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""numpy-only oracle of the Inkling DSpark draft forward (P01 of the inkling2_mini S3 session).

    python -I dspark_draft_oracle.py --weights <dir>/mtp.safetensors --dump <DIR> --out <DIR> --tag P01
                                     [--target-dir <checkpoint dir>] [--last-post-norm]

No torch: safetensors files are parsed by their JSON header and raw buffers (BF16 -> f32 by bit shift). The
engine's C-TAP dump (`LAIATH_INKLING2_TAP_DUMP`, f32 .npy) supplies the target taps and the engine's draft round:
  taps.npy [rows,4,2304]  head_in.npy [rows,2304]  logits_argmax.npy [rows]
  fuse_alpha.npy [4,4]  noise_in.npy [8,2304]  block_first.npy / block_last.npy [8,2304]  draft_argmax.npy [7]
The fuse form is fixed: alphas = softmax(mtp.fuse_weight, dim=-1) (conversion-inkling2.py:542), never read from the
engine dump. Draft graph (per layer l of 3): ctx_l = rms(sum_i alpha[l,i] tap_i) * dflare_norm_l feeds K/V ctx
(per-head k_ctx_norm, RoPE on K only); the noise block (slot 0 = anchor embedding, slots 1..7 = mask_embed) attends
non-causally over [ctx K/V, own K/V] (GQA 24/8, SWA on layers 0 and 2), then SwiGLU; `norm` ends the block. The
Markov head runs sequentially over slots 1..7 (rnn_hidden) and the logits are the full-vocabulary unembed
(200058 rows, softcap 30, no subset). Prints the P01 evidence lines (order fixed) and `P01 PASS` last.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

FUSE_TOL = 0.004
TOP1_FLOOR = 0.97
ENDQ_FLOOR = 0.30
ENDQ_MIN_ROWS = 64
ENDQ_MAX_ROWS = 96
N_HEAD, N_KV, HEAD_DIM, EMBD = 24, 8, 128, 2304
EPS = 1e-6
THETA = 1e6
SWA_WINDOW = 1024
SWA_LAYERS = (True, False, True)
N_LAYER = 3
BLOCK = 8
RANK = 256
VOCAB = 200058
SOFTCAP = 30.0


class OracleError(Exception):
    pass


# ---------------------------------------------------------------- safetensors (header + raw buffers)

_DT = {"F32": np.float32, "F16": np.float16, "BF16": None}


def read_header(path):
    """(header dict, data start offset) of a safetensors file."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n).decode("utf-8"))
    hdr.pop("__metadata__", None)
    return hdr, 8 + n


def bf16_to_f32(u16):
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf16_round(x):
    """Round-to-nearest-even f32 -> bf16 -> f32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) & 0xFFFF0000).astype(np.uint32).view(np.float32)


class Safetensors:
    """Lazy reader over one or more safetensors files (a tensor is memory-mapped and decoded on demand)."""

    def __init__(self, paths):
        self.index = {}
        for p in paths:
            hdr, base = read_header(p)
            for name, meta in hdr.items():
                self.index[name] = (Path(p), base, meta)

    def names(self):
        return list(self.index)

    def shape(self, name):
        return tuple(self.index[name][2]["shape"])

    def get(self, name, rows=None):
        path, base, meta = self.index[name]
        s, e = meta["data_offsets"]
        shape = tuple(meta["shape"])
        dt = meta["dtype"]
        if dt not in _DT:
            raise OracleError(f"{name}: unsupported dtype {dt}")
        npdt = np.uint16 if dt == "BF16" else _DT[dt]
        raw = np.memmap(path, dtype=npdt, mode="r", offset=base + s, shape=(int(np.prod(shape)),)).reshape(shape)
        if rows is not None:
            raw = raw[:rows]
        return bf16_to_f32(raw) if dt == "BF16" else np.asarray(raw, dtype=np.float32)


# ---------------------------------------------------------------- numerics

def softmax(x, axis=-1):
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return (e / e.sum(axis=axis, keepdims=True)).astype(np.float32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def rms(x, w, q, eps=EPS):
    x = np.asarray(x, dtype=np.float32)
    y = x / np.sqrt((x.astype(np.float64) ** 2).mean(axis=-1, keepdims=True) + eps).astype(np.float32)
    return q(y * w)


def rope(x, pos):
    """NEOX rotary on x [T,H,D] at integer positions pos [T]."""
    d = x.shape[-1] // 2
    freq = THETA ** (-np.arange(d, dtype=np.float64) * 2.0 / x.shape[-1])
    ang = np.asarray(pos, dtype=np.float64)[:, None] * freq[None, :]
    c, s = np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :]
    x1, x2 = x[..., :d], x[..., d:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def rel_l2(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    den = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / den) if den > 0 else float(np.linalg.norm(a - b))


def hidden_tol(self_rel_l2):
    """HIDDEN_TOL = min(0.05, max(0.02, 4 x SELFCHECK rel_l2)) (plan C-contract, DA-8)."""
    return min(0.05, max(0.02, 4.0 * self_rel_l2))


def ident(x):
    return x


# ---------------------------------------------------------------- weights

class DraftWeights:
    """Exact tensor names of the reference mtp.safetensors (54 names, header dump of the checkpoint); shapes are
    stored [out, in]. markov_w1 is [201024, 256] (padded vocabulary): only the first VOCAB = 200058 rows are read."""
    ROLES = {
        "attn_norm": "input_layernorm.weight", "ffn_norm": "post_attention_layernorm.weight",
        "q": "self_attn.q_proj.weight", "k": "self_attn.k_proj.weight", "v": "self_attn.v_proj.weight",
        "o": "self_attn.o_proj.weight", "q_norm": "self_attn.q_norm.weight", "k_norm": "self_attn.k_norm.weight",
        "gate": "mlp.gate_proj.weight", "up": "mlp.up_proj.weight", "down": "mlp.down_proj.weight",
        "k_ctx": "self_attn.k_proj_ctx.weight", "v_ctx": "self_attn.v_proj_ctx.weight",
        "k_ctx_norm": "self_attn.k_norm_ctx.weight", "dflare_norm": "dflare_norm.weight",
    }
    ROOT = ("fuse_weight", "mask_embed", "norm.weight", "markov_head.dflare_norm.weight",
            "markov_head.hidden_out.weight", "markov_head.hidden_out.bias", "markov_head.markov_w1.weight",
            "markov_head.rnn_proj.weight", "markov_head.rnn_proj.bias")

    @classmethod
    def required(cls):
        return [f"layers.{l}.{s}" for l in range(N_LAYER) for s in cls.ROLES.values()] + list(cls.ROOT)

    def __init__(self, st):
        self.st = st
        have = set(st.names())
        miss = [n for n in self.required() if n not in have]
        if miss:
            raise OracleError(f"missing tensor names {miss}")
        self.layers = [{r: st.get(f"layers.{l}.{s}") for r, s in self.ROLES.items()} for l in range(N_LAYER)]
        self.out_norm = st.get("norm.weight")
        self.fuse_weight = st.get("fuse_weight")
        self.mask_embed = st.get("mask_embed").reshape(-1)
        mh = "markov_head."
        self.w1 = st.get(mh + "markov_w1.weight", rows=VOCAB)
        self.joint_w = st.get(mh + "rnn_proj.weight")
        self.joint_b = st.get(mh + "rnn_proj.bias")
        self.markov_norm = st.get(mh + "dflare_norm.weight")
        self.hid_w = st.get(mh + "hidden_out.weight")
        self.hid_b = st.get(mh + "hidden_out.bias")
        self.alpha = softmax(self.fuse_weight, axis=-1)  # conversion-inkling2.py:542


def load_target(target_dir):
    """(unembed [VOCAB,2304] f32, embed [VOCAB,2304] f32, embed_norm weight or None) from the target checkpoint."""
    files = sorted(Path(target_dir).glob("*.safetensors"))
    files = [f for f in files if f.name != "mtp.safetensors"]
    if not files:
        raise OracleError(f"no target *.safetensors under {target_dir}")
    st = Safetensors(files)
    names = st.names()
    un = [n for n in ("lm_head.weight", "model.llm.unembed.weight", "model.language_model.unembed.weight") if n in names]
    if not un:
        un = [n for n in names if n.endswith("unembed.weight") or n.endswith("lm_head.weight")]
    em = [n for n in ("model.llm.embed.weight", "model.llm.embed_tokens.weight",
                      "model.language_model.embed_tokens.weight", "model.language_model.embed.weight",
                      "model.embed_tokens.weight", "embed_tokens.weight") if n in names]
    if not em:
        em = [n for n in names if re.search(r"(embed_tokens|\.embed)\.weight$", n) and "unembed" not in n
              and st.shape(n)[-1] == EMBD and st.shape(n)[0] >= VOCAB]
    en = [n for n in ("model.llm.embed_norm.weight", "model.language_model.embed_norm.weight",
                      "model.language_model.embed_tokens.embed_norm.weight") if n in names]
    if not un or not em:
        raise OracleError(f"target unembed/embed not found in {target_dir} (unembed={un} embed={em})")
    return st.get(un[0], rows=VOCAB), st.get(em[0], rows=VOCAB), (st.get(en[0]) if en else None)


# ---------------------------------------------------------------- draft forward

def ctx_kv(W, taps, q=ident):
    """Per layer (K [R,8,128] RoPE'd, V [R,8,128]) of the context rows; K/V of a row do not depend on later rows."""
    taps = np.asarray(taps, dtype=np.float32)
    pos = np.arange(taps.shape[0])
    out = []
    for l in range(N_LAYER):
        L = W.layers[l]
        mix = q(np.einsum("i,rid->rd", W.alpha[l], taps))
        c = rms(mix, L["dflare_norm"], q)
        k = q(c @ L["k_ctx"].T).reshape(-1, N_KV, HEAD_DIM)
        v = q(c @ L["v_ctx"].T).reshape(-1, N_KV, HEAD_DIM)
        k = rope(rms(k, L["k_ctx_norm"], q), pos)
        out.append((k, v))
    return out


def block(W, ckv, n_ctx, noise, q=ident):
    """Draft block over the first n_ctx context rows; noise [8,2304] sits at positions n_ctx..n_ctx+7.
    Returns (after layer 0, after the last layer pre-norm, post output norm)."""
    x = q(np.asarray(noise, dtype=np.float32))
    npos = n_ctx + np.arange(BLOCK)
    first = None
    for l in range(N_LAYER):
        L = W.layers[l]
        h = rms(x, L["attn_norm"], q)
        qq = rope(rms(q(h @ L["q"].T).reshape(BLOCK, N_HEAD, HEAD_DIM), L["q_norm"], q), npos)
        kk = rope(rms(q(h @ L["k"].T).reshape(BLOCK, N_KV, HEAD_DIM), L["k_norm"], q), npos)
        vv = q(h @ L["v"].T).reshape(BLOCK, N_KV, HEAD_DIM)
        lo = max(0, n_ctx - SWA_WINDOW) if SWA_LAYERS[l] else 0
        K = np.concatenate([ckv[l][0][lo:n_ctx], kk], axis=0)
        V = np.concatenate([ckv[l][1][lo:n_ctx], vv], axis=0)
        rep = N_HEAD // N_KV
        Kh, Vh = np.repeat(K, rep, axis=1), np.repeat(V, rep, axis=1)
        sc = np.einsum("shd,nhd->hsn", qq, Kh) / np.sqrt(HEAD_DIM)
        p = softmax(sc, axis=-1)
        att = q(np.einsum("hsn,nhd->shd", p, Vh).reshape(BLOCK, N_HEAD * HEAD_DIM))
        x = q(x + q(att @ L["o"].T))
        h2 = rms(x, L["ffn_norm"], q)
        act = q(silu(q(h2 @ L["gate"].T)) * q(h2 @ L["up"].T))
        x = q(x + q(act @ L["down"].T))
        if l == 0:
            first = x.copy()
    return first, x, rms(x, W.out_norm, q)


def f_rnn_of(W, tap_row, q=ident):
    mix = q(np.einsum("i,id->d", W.alpha[N_LAYER], np.asarray(tap_row, dtype=np.float32)))
    return rms(mix, W.markov_norm, q)


def markov_step(W, state, prev, hid, f_rnn, q=ident):
    """One rnn_hidden step: returns (new state, the vector fed to the unembed = hid + hidden_out(markov))."""
    x = np.concatenate([state, W.w1[prev], hid, f_rnn]).astype(np.float32)
    j = q(W.joint_w @ x + W.joint_b)
    gate, cand, mk = sigmoid(j[:RANK]), np.tanh(j[RANK:2 * RANK]), np.tanh(j[2 * RANK:])
    state = q(gate * state + (1.0 - gate) * cand)
    y = q(W.hid_w @ q(mk) + W.hid_b)
    return state, q(hid + y)


def argmax_full(unembed, vecs):
    """Argmax over the full unpadded vocabulary of each row of vecs [n,2304] (softcap is strictly monotone)."""
    return np.argmax(np.asarray(vecs, dtype=np.float32) @ unembed.T, axis=-1)


def draft_round(W, unembed, ckv, n_ctx, noise, anchor, f_rnn, q=ident, force=None):
    """Slots 1..7: (block outputs, argmax tokens [7]). `force` = tokens fed as prev instead of the own argmax."""
    first, last, hidden = block(W, ckv, n_ctx, noise, q)
    state, prev, toks = np.zeros(RANK, np.float32), int(anchor), []
    for i in range(1, BLOCK):
        state, v = markov_step(W, state, prev, hidden[i], f_rnn, q)
        t = int(argmax_full(unembed, v[None])[0])
        toks.append(t)
        prev = int(force[i - 1]) if force is not None else t
    return first, last, np.array(toks)


def anchor_noise(W, embed, embed_norm, tok, q=ident):
    e = embed[int(tok)].astype(np.float32)
    if embed_norm is not None:
        e = rms(e, embed_norm, q)
    return np.concatenate([e[None], np.tile(W.mask_embed[None], (BLOCK - 1, 1))], axis=0)


# ---------------------------------------------------------------- evidence lines (pure)

def fmt_fuse(max_abs, form, ok):
    return f"{{tag}} FUSE-ALPHA max_abs={max_abs:.6f} tol={FUSE_TOL} form={form}" + (" ok" if ok else "")


def fmt_selfcheck(rel, top1):
    return f"{{tag}} SELFCHECK rel_l2={rel:.6f} top1={top1:.4f}"


def fmt_tap48(rows, equal):
    return f"{{tag}} TAP48 rows={rows} equal={equal}" + (" ok" if rows == equal and rows > 0 else "")


def fmt_block(which, rel, tol):
    return f"{{tag}} ORACLE block={which} rel_l2={rel:.6f} tol={tol:.6f}" + (" ok" if rel <= tol else "")


def fmt_top1(k, n):
    return f"{{tag}} ORACLE top1 agree={k}/{n} floor={TOP1_FLOOR}" + (" ok" if n > 0 and k / n >= TOP1_FLOOR else "")


def fmt_endq(k, n):
    return f"{{tag}} ENDQ agree={k}/{n} floor={ENDQ_FLOOR:.2f}" + (" ok" if n >= ENDQ_MIN_ROWS and k / n >= ENDQ_FLOOR else "")


# ---------------------------------------------------------------- P01

def engine_fuse_form(out_dir, alpha_engine):
    """The engine log's `INKLING2-SPEC fuse=<form>` value; else inferred from the dumped rows (sum to 1 = softmax)."""
    for log in sorted(Path(out_dir).glob("**/server.log")):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.search(r"INKLING2-SPEC fuse=(softmax|as-is)", line)
            if m:
                return m.group(1)
    return "softmax" if np.allclose(np.asarray(alpha_engine).sum(axis=-1), 1.0, atol=1e-3) else "as-is"


def run_p01(a):
    tag = a.tag
    ok_all = True

    def emit(fmt, ok=None):
        nonlocal ok_all
        s = fmt.replace("{tag}", tag)
        print(s, flush=True)
        if ok is None:
            ok = s.endswith(" ok")
        ok_all = ok_all and ok

    def diverge(check, idx, vals):
        print(f"{tag} DIVERGE {check} {idx} {vals}", flush=True)

    d = Path(a.dump)
    need = ["taps", "head_in", "logits_argmax", "fuse_alpha", "noise_in", "block_first", "block_last", "draft_argmax"]
    miss = [n for n in need if not (d / f"{n}.npy").exists()]
    if miss:
        diverge("dump", "-", f"missing={miss}")
        return 1
    L = {n: np.load(d / f"{n}.npy") for n in need}
    taps, head_in, amax = L["taps"].astype(np.float32), L["head_in"].astype(np.float32), L["logits_argmax"].astype(np.int64)
    rows = taps.shape[0]
    try:
        W = DraftWeights(Safetensors([a.weights]))
        unembed, embed, embed_norm = load_target(a.target_dir or Path(a.weights).resolve().parent)
    except OracleError as e:
        diverge("weights", "-", str(e))
        return 1

    # FUSE-ALPHA: reference form is softmax(mtp.fuse_weight), the engine dump is only what is compared
    ref = W.alpha
    mx = float(np.abs(L["fuse_alpha"].astype(np.float32) - ref).max())
    form = engine_fuse_form(a.out, L["fuse_alpha"])
    emit(fmt_fuse(mx, form, mx <= FUSE_TOL), mx <= FUSE_TOL)
    if mx > FUSE_TOL:
        i = np.unravel_index(np.abs(L["fuse_alpha"] - ref).argmax(), ref.shape)
        diverge("fuse", tuple(int(x) for x in i), f"engine={L['fuse_alpha'][i]:.6f} ref={ref[i]:.6f}")

    # draft inputs of the dumped round: anchor = the target's greedy token after the last prefill row
    n_ctx = rows
    anchor = int(amax[rows - 1])
    noise = L["noise_in"].astype(np.float32)
    ckv32 = ctx_kv(W, taps)
    f32 = f_rnn_of(W, taps[-1])
    ckv16 = ctx_kv(W, taps, bf16_round)
    first32, last32, tok32 = draft_round(W, unembed, ckv32, n_ctx, noise, anchor, f32)
    first16, last16, tok16 = draft_round(W, unembed, ckv16, n_ctx, noise, anchor, f_rnn_of(W, taps[-1], bf16_round), bf16_round)
    self_rel = rel_l2(last16, last32)
    top1_self = float((tok32 == tok16).mean())
    emit(fmt_selfcheck(self_rel, top1_self), True)
    tol = hidden_tol(self_rel)

    eq = sum(1 for r in range(rows) if taps[r, 3].tobytes() == head_in[r].tobytes())
    emit(fmt_tap48(rows, eq))
    if eq != rows:
        bad = next(r for r in range(rows) if taps[r, 3].tobytes() != head_in[r].tobytes())
        diverge("tap48", bad, f"max_abs={float(np.abs(taps[bad, 3] - head_in[bad]).max()):.6g}")

    # block outputs (last compared pre output-norm unless --last-post-norm)
    eng_first, eng_last = L["block_first"].astype(np.float32), L["block_last"].astype(np.float32)
    ref_last = rms(last32, W.out_norm, ident) if a.last_post_norm else last32
    for which, e, r in (("first", eng_first, first32), ("last", eng_last, ref_last)):
        rel = rel_l2(e, r)
        emit(fmt_block(which, rel, tol), rel <= tol)
        if rel > tol:
            diverge(f"block={which}", int(np.abs(e - r).argmax() // e.shape[-1]), f"rel_l2={rel:.6f} tol={tol:.6f}")

    # full-vocab argmax of the engine's draft slots, each slot fed the engine's previous token (teacher forcing)
    eng_tok = L["draft_argmax"].astype(np.int64).reshape(-1)[:BLOCK - 1]
    _, _, tf = draft_round(W, unembed, ckv32, n_ctx, noise, anchor, f32, force=eng_tok)
    k = int((tf[:len(eng_tok)] == eng_tok).sum())
    emit(fmt_top1(k, len(eng_tok)))
    if k < len(eng_tok):
        i = int(np.nonzero(tf[:len(eng_tok)] != eng_tok)[0][0])
        diverge("top1", i + 1, f"engine={int(eng_tok[i])} oracle={int(tf[i])}")

    # ENDQ: oracle slot-1 argmax from the engine taps vs the target greedy argmax of the next position
    emb_chk = anchor_noise(W, embed, embed_norm, anchor)[0]
    print(f"{tag} EMBED rel_l2={rel_l2(emb_chk, noise[0]):.6f}", flush=True)
    n_end = min(rows - 1, ENDQ_MAX_ROWS)
    rs = list(range(rows - 1 - n_end, rows - 1))
    vecs = []
    for r in rs:
        nz = anchor_noise(W, embed, embed_norm, int(amax[r]))
        _, _, hid = block(W, ckv32, r + 1, nz)
        _, v = markov_step(W, np.zeros(RANK, np.float32), int(amax[r]), hid[1], f_rnn_of(W, taps[r]))
        vecs.append(v)
    got = argmax_full(unembed, np.array(vecs)) if vecs else np.array([], dtype=np.int64)
    kq = int(sum(int(g) == int(amax[r + 1]) for g, r in zip(got, rs)))
    emit(fmt_endq(kq, len(rs)))

    print(f"{tag} PASS" if ok_all else f"{tag} FAIL", flush=True)
    return 0 if ok_all else 1


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="mtp.safetensors of the reference checkpoint")
    ap.add_argument("--dump", required=True, help="the engine's LAIATH_INKLING2_TAP_DUMP directory")
    ap.add_argument("--out", required=True, help="run directory (the engine log `server.log` is read from below it)")
    ap.add_argument("--tag", default="P01")
    ap.add_argument("--target-dir", help="target checkpoint dir (default: the parent of --weights)")
    ap.add_argument("--last-post-norm", action="store_true", help="compare block_last after the output norm")
    return ap


def main(argv=None):
    return run_p01(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
