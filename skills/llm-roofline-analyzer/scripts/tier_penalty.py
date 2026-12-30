#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Achievable (tier-penalized) decode roofline and decode / prefill targets. Stdlib only.

Model (references/achievable-roofline-penalty.md):
  bytes per decode step  dense = every weight that is not a routed expert (attention / dense FFN / lm_head ...)
                         ma    = routed experts (union over T = batch x verify width tokens)
                                 + batch x (attention KV + recurrent state) bytes
  raw step               t_raw = (dense + ma) / (BW x cards)              (per-card raw TPOT, ms: the raw roofline =
                         no-penalty roofline; fields tpot_raw_ms / decode_bound_raw_tok_s, legacy *_ideal_*)
  tier                   (eta_ma, eta_dense) from TIERS at t_raw, linear in log(TPOT) between rows
  decay                  eta' = 1 - (1 - eta) x d(T), d(T) = (1 - hw_eff(T)) / (1 - hw_eff(1)) of the multi-card table
  penalized step         t_pen = (dense / eta_dense' + ma / eta_ma') / (BW x cards)
                         cards > 1: max(t_pen, (ma / hw_eff(T) + dense) / 0.9 / (BW x cards)), then + comm_ms
  speculative round      verify width W > 1: one round = the verify step + its draft. draft dense = calls x (draft
                         weights + draft LM head) (MTP: W - 1 calls in sequence; DFlash / block drafter: 1 call),
                         draft ma = draft routed experts + batch x draft KV; added before the tier (one penalty for
                         the round). Count each weight once per call, only what the algorithm reads; the head is the
                         one the engine's draft route runs. accept_len = measured tokens per round (rounds, not 1 + K
                         x rate). --spec-width > 1 without --draft-dense-gb is refused.
  roofline               tok/s = batch x accept_len / t
  decode target          (75 AR | 65 speculative, any width) - min(batch - 1, 10)  percent of the penalized roofline
  prefill                no tier penalty: per-chunk model (prefill model v3 block): per chunk weights
                         max(FLOPs / peak, bytes / BW) + glue bytes at every M (glue never fuses into a GEMM)
                         + causal attention with the prefix (top-k sparse: min(position, S) per query, plus the
                         indexer); int8 x int8 dense GEMM FLOPs at the int8 peak, the rest at the bf16 peak; glue
                         includes hyper-connection sites (glue_floor())
                         + recurrent state, lm_head once; compute terms at the measured prefill clock
                         (peak TF x measured MHz / reference MHz; no clock: x 0.75 and a warning), bandwidth terms
                         unscaled; bound = L / t x chunk_eta(chunk) (MoE: <= 512 0.70, 2048 0.85, >= 4096 1.00,
                         linear in log2(chunk); dense: 1 - (1 - eta) x 0.2), target 60 percent

usage:
  tier_penalty.py --bw 587 --dense-gb 1.15 --kv-gb 0.176 [--moe-active-gb A --moe-total-gb T] [--batch B]
  tier_penalty.py --bw 587 --dense-gb 1.15 --ctx 32768 --kv-per-pos-sparse 30720 --select 2048 --indexer-key-per-pos 768
                  (top-k sparse decode: selected KV + indexer keys, decode_kv_read_bytes)
                  [--spec-width W --accept-len A --draft-dense-gb D [--draft-ma-gb M]] [--cards N] [--comm-ms X]
  tier_penalty.py --prefill-chunk N [--dense]  print the prefill chunk penalty for chunk N (MoE, or dense)
  tier_penalty.py --prefill-model-info F --prefill-tokens L [--prefill-chunk C] --xmx TF --bw GB/s [--clock X]
                  [--xmx-int8 TF] [--cards N --link-gbps X]
                  per-chunk prefill bound (F: capability_probe.py --model-info JSON, v3 keys); --xmx = bf16 peak,
                  --xmx-int8 = int8 peak for gemm_int8_flops_per_token (default 2 x --xmx, reported as assumed);
                  --cards N = TP N (per-card --xmx / --bw), TP all-reduce link GB/s per card (default 57, PCIe pix)
  tier_penalty.py --table            print the tier, decay and chunk tables
  tier_penalty.py --self-test        prefill model self-test (previous numbers bit-identical, new rules)
Output: one JSON object (raw (no-penalty) / penalized TPOT and tok/s, etas, decay, target percent, decode min tok/s).
"""
from __future__ import annotations

import argparse
import json
import math
import sys

AR_PCT, SPEC_PCT, BATCH_STEP_PCT, BATCH_MAX_DROP, PREFILL_PCT = 75, 65, 1, 10, 60
# (per-card raw TPOT ms, eta for MoE experts + attention KV / recurrent state, eta for dense weights)
# below 5 ms: eta_dense = t / (t + 0.75 ms) (per dependent stage the bytes in flight are small against BW x latency:
# 2B dense, 42 layers x 5 stages x ~2 MB / 587 GB/s ~ 0.75 ms), eta_ma = min(previous eta_ma, eta_dense);
# below 0.5 ms the 0.5 ms row holds (below_min_tier: a missed target needs an explanation, no further relief)
TIERS = ((0.5, 0.40, 0.40), (0.75, 0.50, 0.50), (1.0, 0.57, 0.57), (1.5, 0.66, 0.67), (2.0, 0.70, 0.73),
         (2.5, 0.72, 0.77), (3.0, 0.74, 0.80), (4.0, 0.78, 0.84), (5.0, 0.80, 0.87), (10.0, 0.90, 1.00),
         (20.0, 1.00, 1.00))
HW_EFF = ((1, 0.70), (2, 0.75), (4, 0.80), (8, 0.95), (12, 1.00))
DECAY = tuple((t, round((1.0 - e) / (1.0 - HW_EFF[0][1]), 4)) for t, e in HW_EFF)
MC_PIPELINE = 0.9


def _lin(pts, x):
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


# --- prefill model v3 (begin; byte-equal in roofline_basis.py and S-311 / xpu skills tier_penalty.py) ---
# H1 FLOPs split, H2 per-chunk prefill, H2a glue segments, H3 dense / MoE chunk eta (plan nonflop_roofline_1205).
# A prompt of L tokens runs as ceil(L / C) chunks; chunk k has m_k = min(C, L - kC) tokens.
#   weights   max(gemm FLOPs x m / P, bytes / BW), dense and routed experts apart (experts: union over m tokens);
#             per-MMA peak: the dense GEMM FLOPs that run as int8 x int8 under the engine's default activation
#             policy (gemm_int8_flops_per_token, default 0) take P8, the rest P: (d - d8) x m / P + d8 x m / P8
#   glue      m x glue_bytes_per_token / BW at every M: glue ops fuse only among themselves, never into a GEMM / SDP;
#             one segment between two GEMMs (residual + RMSNorm [+ act quant], rope, SwiGLU [+ quant], MoE gather,
#             hyper-connection combine / low-rank act / collapse) counts its boundary tensors once (GEMM output read,
#             next GEMM input write), no intermediates
#   attention max(attn_flops_per_kv_pos x A_k / P, kv_bytes_per_pos x (kC + m) / BW), A_k = sum over the chunk's
#             queries (positions p = kC + 1 .. kC + m) of the positions each attends: dense causal (no
#             attn_select_positions, or 0) m x (kC + (m + 1) / 2); top-k sparse (QSA-style, S = attn_select_positions)
#             sum of min(p, S) (exact closed form); KV bytes stay the whole prefix (the selection reads it)
#   indexer   sparse only, chunks whose last position exceeds S: indexer_flops_per_kv_pos x m x (kC + (m + 1) / 2) / P
#   state     max(state_flops_per_token x m / P, 2 x state_bytes / BW)            (GDN / Mamba layers)
#   once      lm_head for the last token: max(lm_head_flops / P, lm_head_bytes / BW)
#   bound     L / sum x chunk_eta(C); P = bf16 XMX peak x clock factor, P8 = int8 XMX peak x clock factor (no
#             measured int8 peak: INT8_PEAK_X x the bf16 peak, source "assumed"); compute terms only, BW never scaled.
#   TP N      cards > 1 (tensor parallel, per-card P / BW): GEMM, attention, indexer, state, lm_head FLOPs and weight /
#             KV / state bytes / N; glue: residual + RMSNorm and hyper-connection sites replicated
#             (glue_replicated_bytes_per_token), the rest / N; plus per chunk the TP all-reduces:
#             m x tp_allreduce_bytes_per_token / link BW (2 x hidden x 2 B per layer; link BW = TP_LINK_GBPS (PCIe pix
#             57 GB/s, multi-card skill section 3.2.1) or measured).
CHUNK_ETA = ((512, 0.70), (2048, 0.85), (4096, 1.00))  # MoE (any routed experts, hybrid + MoE too)
DENSE_CHUNK_RELIEF = 0.2      # dense models: eta = 1 - (1 - eta_moe) x 0.2 (512 0.94, 2048 0.97, 4096 1.00)
M_TIERS = ((8, "D"), (64, "V"), (511, "T"))  # M tier names (D decode, V verify, T small chunk, P prefill)
NO_CLOCK_FACTOR = 0.75        # no valid prefill clock: assume 25% below the reference clock (PERF_CLOCK_WARN)
TP_LINK_GBPS = 57.0           # TP all-reduce link bandwidth per card (PCIe pix mode) when none is measured
INT8_PEAK_X = 2.0             # int8 XMX peak / bf16 XMX peak when no int8 peak is measured (hardware.md section 3)
PREFILL_V3_KEYS = ("gemm_flops_per_token", "lm_head_flops", "attn_flops_per_kv_pos", "kv_bytes_per_pos",
                   "glue_bytes_per_token", "layer_weight_bytes")
# optional v3 keys (absent = dense causal attention, every GEMM at the bf16 peak, no hyper-connection glue)
PREFILL_V3_OPTIONAL_KEYS = ("attn_select_positions", "indexer_flops_per_kv_pos", "gemm_int8_flops_per_token",
                            "swa_kv_bytes_per_pos", "swa_attn_flops_per_kv_pos", "sliding_window")


def chunk_eta(chunk: int, moe: bool = True) -> float:
    """Prefill chunk penalty: CHUNK_ETA interpolated in log2(chunk), clamped; dense models keep 20% of the loss."""
    if chunk <= CHUNK_ETA[0][0]:
        e = CHUNK_ETA[0][1]
    elif chunk >= CHUNK_ETA[-1][0]:
        e = CHUNK_ETA[-1][1]
    else:
        e = CHUNK_ETA[0][1]
        for (c0, e0), (c1, e1) in zip(CHUNK_ETA, CHUNK_ETA[1:]):
            if chunk <= c1:
                e = e0 + (e1 - e0) * (math.log2(chunk) - math.log2(c0)) / (math.log2(c1) - math.log2(c0))
                break
    return e if moe else 1.0 - (1.0 - e) * DENSE_CHUNK_RELIEF


def m_tier(m: int) -> str:
    for top, name in M_TIERS:
        if m <= top:
            return name
    return "P"


def has_prefill_v3(info: dict) -> bool:
    return all(k in info for k in PREFILL_V3_KEYS)


def sparse_positions(k0: int, m: int, S: int) -> float:
    """Sum over the queries at positions k0 + 1 .. k0 + m of min(position, S): queries up to S attend their whole
    prefix (arithmetic series), later ones attend S positions."""
    p0, p1 = k0 + 1, k0 + m
    lo = max(0, min(p1, S) - p0 + 1)
    return (2 * p0 + lo - 1) * lo / 2.0 + (m - lo) * S


def int8_peak(xmx_tflops: float, xmx_int8_tflops: float | None = None, ratio: float | None = None) -> tuple:
    """-> (int8 TFLOPS, source): the measured int8 peak, else ratio (the profile's xmx.int8_peak_x, from its probe
    override; e.g. 1.0 on a part whose integer DPAS runs at the bf16 rate) or INT8_PEAK_X x the bf16 peak (assumed)."""
    if xmx_int8_tflops:
        return float(xmx_int8_tflops), "measured"
    x = float(ratio) if ratio else INT8_PEAK_X
    return x * float(xmx_tflops), f"assumed:{x:g}x-bf16" + (":profile" if ratio else "")


def prefill_time(info: dict, L: int, C: int, xmx_tflops: float, bw_gbps: float, clock: float = 1.0,
                 cards: int = 1, link_gbps: float | None = None, xmx_int8_tflops: float | None = None) -> dict:
    """Per-chunk prefill time (s) of an L-token prompt at chunk C (per card under TP); see the block header."""
    N = max(1, int(cards))
    P, BW = xmx_tflops * 1e12 * clock * N, bw_gbps * 1e9 * N  # work / N on one card == the whole work at N x
    g_fl, moe_fl = float(info["gemm_flops_per_token"]), float(info.get("moe_flops_per_token") or 0.0)
    moe_tot, moe_act = float(info.get("moe_total_bytes") or 0.0), float(info.get("moe_weight_bytes_per_token") or 0)
    frac = moe_act / moe_tot if moe_tot > 0 else 0.0
    d_fl, d_by = g_fl - moe_fl, float(info["layer_weight_bytes"])
    d8 = float(info.get("gemm_int8_flops_per_token") or 0.0)
    if not 0.0 <= d8 <= d_fl:
        raise ValueError(f"gemm_int8_flops_per_token {d8:g} outside [0, dense GEMM FLOPs {d_fl:g}]")
    P8 = int8_peak(xmx_tflops, xmx_int8_tflops)[0] * 1e12 * clock * N
    a_fl, kv_pos = float(info["attn_flops_per_kv_pos"]), float(info["kv_bytes_per_pos"])
    S = int(info.get("attn_select_positions") or 0)
    ix_fl = float(info.get("indexer_flops_per_kv_pos") or 0.0) if S else 0.0
    s_fl, s_by = float(info.get("state_flops_per_token") or 0.0), float(info.get("state_bytes") or 0.0)
    swa_kv = float(info.get("swa_kv_bytes_per_pos") or 0.0)  # looped arch: SWA applications, prefix capped at the window
    swa_fl, swa_w = float(info.get("swa_attn_flops_per_kv_pos") or 0.0), int(info.get("sliding_window") or 0)
    glue = float(info["glue_bytes_per_token"])
    if N > 1:  # replicated part read on every card: N x the replicated bytes at N x BW
        rep = float(info.get("glue_replicated_bytes_per_token") or 0.0)
        glue = rep * N + (glue - rep)
        ar = float(info.get("tp_allreduce_bytes_per_token") or 0.0)
        LINK = float(link_gbps or TP_LINK_GBPS) * 1e9
    t = {"weights": 0.0, "glue": 0.0, "attn": 0.0, "state": 0.0, "lm_head": 0.0}
    if ix_fl:
        t["indexer"] = 0.0
    if N > 1:
        t["comm"] = 0.0
    n = max(1, math.ceil(L / C))
    for k in range(n):
        m = min(C, L - k * C)
        union = moe_tot * (1.0 - (1.0 - frac) ** m) if moe_tot > 0 and frac > 0 else 0.0
        d_t = (d_fl - d8) * m / P + d8 * m / P8 if d8 else d_fl * m / P
        t["weights"] += max(d_t, d_by / BW) + (max(moe_fl * m / P, union / BW) if moe_fl else 0.0)
        t["glue"] += m * glue / BW
        a_t = a_fl * sparse_positions(k * C, m, S) / P if S else a_fl * m * (k * C + (m + 1) / 2.0) / P
        t["attn"] += max(a_t, kv_pos * (k * C + m) / BW)
        if swa_kv and swa_w:
            t["attn"] += max(swa_fl * sparse_positions(k * C, m, swa_w) / P, swa_kv * min(k * C + m, swa_w) / BW)
        if ix_fl and k * C + m > S:
            t["indexer"] += ix_fl * m * (k * C + (m + 1) / 2.0) / P
        t["state"] += max(s_fl * m / P, 2.0 * s_by / BW) if (s_fl or s_by) else 0.0
        if N > 1:
            t["comm"] += m * ar / LINK
    t["lm_head"] = max(float(info["lm_head_flops"]) / P, float(info.get("lm_head_bytes") or 0.0) / BW)
    total = sum(t.values())
    return {"t_s": total, "parts_s": t, "chunks": n, "m_tier": m_tier(min(C, L)), "clock": clock, "cards": N}


def prefill_bound(info: dict, L: int, C: int, xmx_tflops: float, bw_gbps: float, clock: float = 1.0,
                  cards: int = 1, link_gbps: float | None = None, xmx_int8_tflops: float | None = None) -> dict:
    """-> {ideal, bound (tok/s), chunk_eta, t_s, parts_s, ...}: v3 per-chunk model, or the v1 flat compute bound
    (xmx / flops_per_token, every token, no attention) when the model-info predates v3."""
    moe = float(info.get("moe_total_bytes") or 0.0) > 0
    ce = chunk_eta(C, moe)
    if not has_prefill_v3(info):
        ideal = xmx_tflops * 1e12 * clock / float(info["flops_per_token"])
        return {"model": "v1-flat", "ideal": ideal, "bound": ideal * ce, "chunk_eta": ce, "moe": moe,
                "t_s": L / ideal, "parts_s": {}, "chunks": max(1, math.ceil(L / C)), "m_tier": m_tier(min(C, L))}
    r = prefill_time(info, L, C, xmx_tflops, bw_gbps, clock, cards, link_gbps, xmx_int8_tflops)
    ideal = L / r["t_s"]
    r.update({"model": "v3-chunked", "ideal": ideal, "bound": ideal * ce, "chunk_eta": ce, "moe": moe})
    return r
# --- prefill model v3 (end) ---


# --- glue floor helpers (H2a g_floor; same formula as capability_probe.py --model-info in LAIATH) ---
def residual_site_glue_bytes(hidden: float, act_bytes: float = 2, hyper_connection_count: int = 0,
                             hyper_connection_low_rank: int = 0) -> float:
    """Glue bytes per token of one residual site (2 per layer). Plain residual + RMSNorm: read x, residual; write
    residual, normed = 4 x emb x act. Hyper-connection (HC = hyper_connection_count residual streams, low_rank =
    width of the hc down / up GEMMs): combine + norm (read the block output emb + the HC residual HC x emb; write
    the HC residual + the HC normed, 2 x HC x emb), low-rank act between down and up (read + write low_rank),
    collapse after up (read HC gate + HC normed, 2 x HC x emb; write the sublayer input emb)
    = (2 x emb + 5 x HC x emb + 2 x low_rank) x act."""
    if hyper_connection_count:
        return (2.0 * hidden + 5.0 * hyper_connection_count * hidden + 2.0 * hyper_connection_low_rank) * act_bytes
    return 4.0 * hidden * act_bytes


def final_site_glue_bytes(hidden: float, act_bytes: float = 2, hyper_connection_count: int = 0,
                          hyper_connection_low_rank: int = 0) -> float:
    """Once per token after the last layer: the final norm (read + write emb), or with hyper-connection the output
    HC site that stands in for it: a residual site without the dead HC residual write,
    (2 x emb + 4 x HC x emb + 2 x low_rank) x act."""
    if hyper_connection_count:
        return (2.0 * hidden + 4.0 * hyper_connection_count * hidden + 2.0 * hyper_connection_low_rank) * act_bytes
    return 2.0 * hidden * act_bytes


def glue_floor(hidden: int, n_layers: int, act_bytes: float = 2, ffn_eff=(), top_k: int = 0, moe_layers=(),
               q_dim: int = 0, kv_dim: int = 0, hyper_connection_count: int = 0,
               hyper_connection_low_rank: int = 0) -> tuple:
    """-> (glue_bytes_per_token, glue_replicated_bytes_per_token), the H2a g_floor of the model-info: per layer
    2 residual sites (plain or hyper-connection) + SwiGLU (3 x ffn_eff[i]) + MoE dispatch / combine
    (4 x emb x top_k on MoE layers); once rope on q and k (2 x (q_dim + kv_dim)) and the final site (final norm, or
    the output HC site). Residual sites and the final site are replicated under TP (the HC residual streams live on
    every card). ffn_eff: per-layer effective SwiGLU width (dense ffn, or top_k x expert ffn + shared ffn)."""
    hc = (hyper_connection_count, hyper_connection_low_rank)
    site = residual_site_glue_bytes(hidden, act_bytes, *hc)
    final = final_site_glue_bytes(hidden, act_bytes, *hc)
    moe_l = set(moe_layers)
    glue = 0.0
    for i in range(n_layers):
        glue += 2 * site
        glue += 3 * (ffn_eff[i] if i < len(ffn_eff) else 0.0) * act_bytes
        if top_k and i in moe_l:
            glue += 4 * hidden * top_k * act_bytes
    glue += 2 * (q_dim + kv_dim) * act_bytes
    glue += final
    return glue, 2 * site * n_layers + final



def tier_eta(tpot_ms: float):
    if tpot_ms <= TIERS[0][0]:
        return TIERS[0][1], TIERS[0][2]
    if tpot_ms >= TIERS[-1][0]:
        return TIERS[-1][1], TIERS[-1][2]
    for a, b in zip(TIERS, TIERS[1:]):
        if tpot_ms <= b[0]:
            f = (math.log(tpot_ms) - math.log(a[0])) / (math.log(b[0]) - math.log(a[0]))
            return a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f
    return TIERS[-1][1], TIERS[-1][2]


# skill default prefill chunk when no chunk source is found (run log / engine config / arch default); the LAIATH gate
# (roofline_basis.py) uses the engine's arch default table instead
SKILL_DEFAULT_PREFILL_CHUNK = 4096


def decode_pct(batch: int, spec_width: int) -> float:
    return float((SPEC_PCT if spec_width > 1 else AR_PCT) - min(BATCH_STEP_PCT * (batch - 1), BATCH_MAX_DROP))


def decode_kv_read_bytes(ctx: int, kv_bytes_per_pos: float = 0.0, select: int = 0, kv_bytes_per_pos_sparse: float = 0.0,
                         indexer_key_bytes_per_pos: float = 0.0, index_bytes: float = 0.0,
                         state_bytes: float = 0.0) -> float:
    """KV + state bytes one decode step reads for one sequence at context ctx (the --kv-gb input of decode_point).
    kv_bytes_per_pos: dense attention layers (K + V per position, summed over the layers); kv_bytes_per_pos_sparse:
    top-k sparse layers, which read only min(ctx, select) positions, plus once ctx > select the indexer keys of
    every position (indexer_key_bytes_per_pos, pooled keys amortized) and the selection index (index_bytes);
    state_bytes: recurrent state. select 0 = no sparse layers (kv_bytes_per_pos_sparse then counts as dense)."""
    if select <= 0:
        return (kv_bytes_per_pos + kv_bytes_per_pos_sparse) * ctx + state_bytes
    b = kv_bytes_per_pos * ctx + kv_bytes_per_pos_sparse * min(ctx, select) + state_bytes
    if ctx > select:
        b += indexer_key_bytes_per_pos * ctx + index_bytes
    return float(b)


def decode_point(bw_gbps, dense, moe_total, moe_frac, kv, batch=1, spec_width=1, accept_len=None, cards=1,
                 comm_ms=0.0, draft_dense=0.0, draft_ma=0.0) -> dict:
    """One decode step, or one speculative round (spec_width > 1): draft_dense / draft_ma = the draft of the round
    (weights + LM head per draft call / draft experts + draft KV), priced with the verify step (one penalty)."""
    t_tok = batch * spec_width
    moe = moe_total * (1.0 - (1.0 - moe_frac) ** t_tok) if moe_total > 0 and moe_frac > 0 else 0.0
    ma = moe + batch * kv + draft_ma
    dense = dense + draft_dense
    acc = float(accept_len if accept_len else spec_width)
    bw = bw_gbps * 1e9 * cards
    t_ideal = (dense + ma) / bw * 1e3
    e_ma, e_d = tier_eta(t_ideal)
    d = max(0.0, _lin(DECAY, t_tok))
    e_ma2, e_d2 = 1.0 - (1.0 - e_ma) * d, 1.0 - (1.0 - e_d) * d
    t_tier = (dense / e_d2 + ma / e_ma2) / bw * 1e3
    t_mc = ((ma / _lin(HW_EFF, t_tok) + dense) / MC_PIPELINE) / bw * 1e3 if cards > 1 else 0.0
    t_pen = max(t_tier, t_mc)
    pct = decode_pct(batch, spec_width)
    bound = batch * acc / ((t_pen + comm_ms) / 1e3)
    return {"dense_bytes": dense, "ma_bytes": ma, "moe_bytes": moe, "draft_dense_bytes": draft_dense,
            "draft_ma_bytes": draft_ma, "tpot_ideal_ms": t_ideal,
            "tpot_raw_ms": t_ideal, "tpot_pen_ms": t_pen + comm_ms, "eta_ma": e_ma2, "eta_dense": e_d2, "decay": d, "T": t_tok,
            "penalty_source": "multi-card" if t_mc > t_tier else "tier", "eta_total": t_ideal / t_pen,
            "below_min_tier": t_ideal < TIERS[0][0],
            "decode_bound_raw_tok_s": batch * acc / ((t_ideal + comm_ms) / 1e3),
            "decode_bound_ideal_tok_s": batch * acc / ((t_ideal + comm_ms) / 1e3), "decode_bound_tok_s": bound,
            "decode_pct": pct, "decode_min_tok_s": pct / 100.0 * bound}


# self-test model-infos (synthetic shapes, no real model): a dense model and a hybrid MoE + recurrent-state model
_ST_DENSE = dict(gemm_flops_per_token=3.6e9, lm_head_flops=2 * 151936 * 2048, lm_head_bytes=151936 * 2048 * 2,
                 attn_flops_per_kv_pos=2 * 16 * (128 + 128) * 28, kv_bytes_per_pos=2 * 8 * 128 * 2 * 28,
                 glue_bytes_per_token=28 * (8 * 2048 * 2 + 3 * 6144 * 2) + 2 * (2048 + 1024) * 2 + 2 * 2048 * 2,
                 glue_replicated_bytes_per_token=8 * 2048 * 2 * 28 + 2 * 2048 * 2, layer_weight_bytes=3.4e9,
                 tp_allreduce_bytes_per_token=2 * 28 * 2048 * 2)
_ST_MOE = dict(gemm_flops_per_token=6.0e9, moe_flops_per_token=4.8e9, moe_total_bytes=18e9,
               moe_weight_bytes_per_token=0.6e9, lm_head_flops=2 * 248320 * 2048, lm_head_bytes=0.42e9,
               attn_flops_per_kv_pos=2 * 16 * 512 * 10, kv_bytes_per_pos=2 * 10 * 2 * 256 * 2,
               state_bytes=30 * 32 * 128 * 128 * 4, state_flops_per_token=4 * 4096 * 128 * 30,
               glue_bytes_per_token=1.9e6, glue_replicated_bytes_per_token=0.66e6, layer_weight_bytes=1.8e9,
               tp_allreduce_bytes_per_token=2 * 40 * 2048 * 2)
# (info, L, C, clock, cards) -> (t_s, bound) of the previous code (dense causal, one bf16 peak, no HC), xmx 150, bw 580
_ST_GOLDEN = (
    ("dense", 2541, 4096, 1.0, 1, 0.07562702652168828, 33599.09964556511),
    ("dense", 8192, 4096, 0.857, 1, 0.3181938428639955, 25745.312751075067),
    ("dense", 32768, 2048, 1.0, 2, 1.0179157814142776, 31225.530225927367),
    ("dense", 5000, 512, 0.75, 1, 0.20354857783908045, 23090.31116746825),
    ("moe", 2541, 4096, 1.0, 1, 0.11528147253627585, 22041.70318175298),
    ("moe", 8192, 4096, 0.857, 1, 0.4566974974954492, 17937.475122866486),
    ("moe", 32768, 2048, 1.0, 2, 1.2164974100313048, 22895.897492525895),
    ("moe", 5000, 512, 0.75, 1, 0.40178583658817224, 8711.108459473837),
)


def self_test() -> int:
    """Dense + single peak + no HC reproduces the previous code bit-for-bit; sparse top-k, per-MMA and HC glue
    behave as specified (block header). Prints one line per check; exit 1 on any failure."""
    infos, fails = {"dense": _ST_DENSE, "moe": _ST_MOE}, []

    def check(name, ok):
        print(("PASS " if ok else "FAIL ") + name)
        if not ok:
            fails.append(name)

    XMX, BW = 150.0, 580.0
    for name, L, C, clk, N, t_old, b_old in _ST_GOLDEN:
        r = prefill_bound(infos[name], L, C, XMX, BW, clk, N)
        check(f"golden {name} L={L} C={C} clock={clk} cards={N}", r["t_s"] == t_old and r["bound"] == b_old)
        z = dict(infos[name], attn_select_positions=0, indexer_flops_per_kv_pos=0, gemm_int8_flops_per_token=0)
        r0 = prefill_bound(z, L, C, XMX, BW, clk, N, None, 2.5 * XMX)
        check(f"golden {name} L={L}: explicit zero keys and an int8 peak change nothing", r0["t_s"] == t_old)
    # sparse positions: closed form == brute force
    ok = True
    for p0, m, S in ((1, 4096, 2048), (4097, 4096, 2048), (1, 1000, 2048), (2000, 100, 2048), (1, 7, 3)):
        ok &= sparse_positions(p0 - 1, m, S) == float(sum(min(p, S) for p in range(p0, p0 + m)))
        ok &= sparse_positions(p0 - 1, m, p0 + m) == m * ((p0 - 1) + (m + 1) / 2.0)  # S past the chunk = dense
    check("sparse_positions closed form == brute force; S past the chunk == dense causal", ok)
    # sparse: S >= L equals dense attention FLOPs, plus the indexer only once the prefix exceeds S
    base = dict(_ST_MOE)
    L, C = 32768, 4096
    dense = prefill_time(base, L, C, XMX, BW)["parts_s"]
    big = prefill_time(dict(base, attn_select_positions=L, indexer_flops_per_kv_pos=1e4), L, C, XMX, BW)["parts_s"]
    check("sparse S >= L: attention == dense, indexer 0", abs(big["attn"] / dense["attn"] - 1) < 1e-12
          and big["indexer"] == 0.0)
    S, ix = 2048, 2 * 4 * 128 * 10 / 4
    sp = prefill_time(dict(base, attn_select_positions=S, indexer_flops_per_kv_pos=ix), L, C, XMX, BW)
    P, BWb = XMX * 1e12, BW * 1e9
    want_a = want_i = 0.0
    for k in range(L // C):
        pos = sum(min(p, S) for p in range(k * C + 1, k * C + C + 1))
        want_a += max(base["attn_flops_per_kv_pos"] * pos / P, base["kv_bytes_per_pos"] * (k * C + C) / BWb)
        if k * C + C > S:
            want_i += ix * sum(range(k * C + 1, k * C + C + 1)) / P
    check("sparse S=2048: attention = sum min(p, S) x flops, KV bytes = prefix",
          abs(sp["parts_s"]["attn"] / want_a - 1) < 1e-12)
    check("sparse S=2048: indexer = flops x causal positions on chunks past S",
          abs(sp["parts_s"]["indexer"] / want_i - 1) < 1e-12)
    check("sparse attention < dense attention at L >> S", sp["parts_s"]["attn"] < dense["attn"])
    # per-MMA: int8 FLOPs at the int8 peak (default 2 x bf16, assumed); all dense FLOPs int8 at 2x == half the time
    cmp_info = dict(base, layer_weight_bytes=1.0)  # weights compute-bound at every chunk
    b16 = prefill_time(cmp_info, 8192, 4096, XMX, BW)
    i8 = dict(cmp_info, gemm_int8_flops_per_token=cmp_info["gemm_flops_per_token"] - cmp_info["moe_flops_per_token"])
    r8 = prefill_time(i8, 8192, 4096, XMX, BW)
    d16 = sum(max((6.0e9 - 4.8e9) * m / P, 1.0 / BWb) for m in (4096, 4096))
    moe_t = b16["parts_s"]["weights"] - d16
    check("per-MMA: all dense int8, default peak 2x -> dense GEMM time halves, assumed recorded",
          abs((r8["parts_s"]["weights"] - moe_t) / (d16 / 2) - 1) < 1e-9
          and int8_peak(XMX) == (2 * XMX, "assumed:2x-bf16"))
    r8m = prefill_time(i8, 8192, 4096, XMX, BW, xmx_int8_tflops=3 * XMX)
    check("per-MMA: measured int8 peak used, not assumed",
          abs((r8m["parts_s"]["weights"] - moe_t) / (d16 / 3) - 1) < 1e-9
          and int8_peak(XMX, 3 * XMX) == (3 * XMX, "measured"))
    try:
        prefill_time(dict(cmp_info, gemm_int8_flops_per_token=2e9), 8192, 4096, XMX, BW)
        bad = False
    except ValueError:
        bad = True
    check("per-MMA: int8 FLOPs above the dense GEMM FLOPs are refused", bad)
    # HC glue: no HC == the plain v3 formula; HC sites and the output HC site as specified
    emb, nl, act, ffn, k8, lr, hc = 2048, 40, 2, [8 * 512 + 512] * 40, 8, 64, 4
    g0, r0 = glue_floor(emb, nl, act, ffn, k8, range(nl), 4096, 1024)
    plain = sum(2 * 4 * emb * act + 3 * ffn[i] * act + 4 * emb * k8 * act for i in range(nl)) \
        + 2 * (4096 + 1024) * act + 2 * emb * act
    check("glue_floor without HC == plain residual + RMSNorm v3 formula",
          g0 == plain and r0 == 2 * 4 * emb * act * nl + 2 * emb * act)
    g1, r1 = glue_floor(emb, nl, act, ffn, k8, range(nl), 4096, 1024, hc, lr)
    site = (2 * emb + 5 * hc * emb + 2 * lr) * act
    out = (2 * emb + 4 * hc * emb + 2 * lr) * act
    check("glue_floor HC: 2 sites x (2 emb + 5 HC emb + 2 low_rank) x act replace 4 emb; output HC site "
          "(2 emb + 4 HC emb + 2 low_rank) x act replaces the final norm",
          g1 - g0 == nl * 2 * (site - 4 * emb * act) + out - 2 * emb * act and r1 == 2 * site * nl + out)
    tp1 = prefill_time(dict(base, glue_bytes_per_token=g1, glue_replicated_bytes_per_token=r1), L, C, XMX, BW, 1.0, 2)
    check("HC glue under TP 2: replicated part on every card",
          abs(tp1["parts_s"]["glue"] / (L * (r1 * 2 + (g1 - r1)) / (2 * BWb)) - 1) < 1e-12)
    # sparse decode KV: select >= ctx == dense; hand count; only the indexer term grows with context
    d = decode_kv_read_bytes(8192, 1024.0, 0, 30720.0, 0, 0, 1e6)
    check("sparse decode: select 0 == dense read", d == (1024.0 + 30720.0) * 8192 + 1e6)
    check("sparse decode: select >= ctx == dense, no indexer",
          decode_kv_read_bytes(8192, 1024.0, 8192, 30720.0, 768.0, 6144.0, 1e6) == d)
    s1 = decode_kv_read_bytes(32768, 1024.0, 2048, 30720.0, 768.0, 6144.0, 1e6)
    check("sparse decode: hand count", s1 == 1024.0 * 32768 + 30720.0 * 2048 + 768.0 * 32768 + 6144.0 + 1e6)
    s2 = decode_kv_read_bytes(65536, 0.0, 2048, 30720.0, 768.0, 6144.0, 0.0)
    s1b = decode_kv_read_bytes(32768, 0.0, 2048, 30720.0, 768.0, 6144.0, 0.0)
    check("sparse decode: doubling ctx adds only the indexer term", s2 - s1b == 768.0 * 32768)
    print(f"{len(fails)} failed" if fails else "all passed")
    return 1 if fails else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--bw", type=float, help="measured (or spec) memory bandwidth per card, GB/s")
    ap.add_argument("--dense-gb", type=float, default=0.0, help="non-expert weight bytes read per step, GB (1e9)")
    ap.add_argument("--kv-gb", type=float, default=0.0, help="attention KV + recurrent state bytes per sequence, GB")
    ap.add_argument("--ctx", type=int, help="decode context; with --kv-per-pos / --kv-per-pos-sparse computes --kv-gb "
                    "(decode_kv_read_bytes)")
    ap.add_argument("--kv-per-pos", type=float, default=0.0, help="dense attention K + V bytes per position (all layers)")
    ap.add_argument("--kv-per-pos-sparse", type=float, default=0.0, help="top-k sparse layers' K + V bytes per position")
    ap.add_argument("--select", type=int, default=0, help="positions a sparse layer reads per query (attn_select_positions)")
    ap.add_argument("--indexer-key-per-pos", type=float, default=0.0, help="indexer key bytes read per position per step")
    ap.add_argument("--index-bytes", type=float, default=0.0, help="selection index bytes per step")
    ap.add_argument("--state-bytes", type=float, default=0.0, help="recurrent state bytes per sequence")
    ap.add_argument("--moe-active-gb", type=float, default=0.0, help="routed-expert bytes read at batch 1, GB")
    ap.add_argument("--moe-total-gb", type=float, default=0.0, help="all routed-expert bytes, GB")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--spec-width", type=int, default=1)
    ap.add_argument("--accept-len", type=float)
    ap.add_argument("--draft-dense-gb", type=float, help="speculative round: draft weights + draft LM head over all "
                                                         "draft calls of one round, GB (required with --spec-width > 1)")
    ap.add_argument("--draft-ma-gb", type=float, default=0.0, help="speculative round: draft routed experts + draft "
                                                                   "KV of one round, GB")
    ap.add_argument("--cards", type=int, default=1)
    ap.add_argument("--comm-ms", type=float, default=0.0)
    ap.add_argument("--prefill-chunk", type=int, help="print the prefill chunk penalty for this chunk")
    ap.add_argument("--dense", action="store_true", help="with --prefill-chunk alone: the dense-model chunk eta")
    ap.add_argument("--prefill-model-info", help="model-info JSON (v3 keys) for the per-chunk prefill bound")
    ap.add_argument("--prefill-tokens", type=int, help="prompt tokens L of the prefill bound")
    ap.add_argument("--xmx", type=float, help="sustained bf16 XMX TFLOPS at the reference clock")
    ap.add_argument("--clock", type=float, default=1.0, help="measured / reference prefill clock (0.75 = no clock)")
    ap.add_argument("--link-gbps", type=float, help="prefill with --cards > 1: TP all-reduce link GB/s per card")
    ap.add_argument("--xmx-int8", type=float, help="sustained int8 XMX TFLOPS (default: 2 x --xmx, assumed)")
    ap.add_argument("--self-test", action="store_true", help="run the prefill model self-test and exit")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.prefill_model_info:
        if not (a.prefill_tokens and a.xmx and a.bw):
            ap.error("--prefill-model-info needs --prefill-tokens, --xmx and --bw (--prefill-chunk: the run's chunk)")
        src = "arg" if a.prefill_chunk else f"skill-default:{SKILL_DEFAULT_PREFILL_CHUNK} (no chunk source)"
        a.prefill_chunk = a.prefill_chunk or SKILL_DEFAULT_PREFILL_CHUNK
        with open(a.prefill_model_info, encoding="utf-8") as f:
            info = json.load(f)
        try:
            r = prefill_bound(info, a.prefill_tokens, a.prefill_chunk, a.xmx, a.bw, a.clock, a.cards, a.link_gbps,
                              a.xmx_int8)
        except ValueError as e:
            ap.error(str(e))
        r["xmx_int8_tflops"], r["xmx_int8_source"] = int8_peak(a.xmx, a.xmx_int8)
        r["prefill_min_tok_s"] = PREFILL_PCT / 100.0 * r["bound"]
        # raw roofline (no-penalty): the per-chunk model at the reference clock, no chunk_eta, no clock scaling;
        # "ideal" = legacy key, same value
        r["raw"] = r["ideal"] = prefill_bound(info, a.prefill_tokens, a.prefill_chunk, a.xmx, a.bw, 1.0, a.cards,
                                              a.link_gbps, a.xmx_int8)["ideal"]
        r["prefill_chunk"], r["prefill_chunk_source"] = a.prefill_chunk, src
        r["parts_ms"] = {k: round(v * 1e3, 3) for k, v in r.pop("parts_s").items()}
        json.dump({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, sys.stdout, indent=1)
        print()
        return 0
    if a.prefill_chunk:
        json.dump({"prefill_chunk": a.prefill_chunk, "moe": not a.dense,
                   "chunk_eta": round(chunk_eta(a.prefill_chunk, not a.dense), 4),
                   "prefill_pct": PREFILL_PCT}, sys.stdout, indent=1)
        print()
        return 0
    if a.table:
        json.dump({"tiers_tpot_ms_eta_ma_eta_dense": TIERS, "decay_T_d": DECAY, "hw_eff": HW_EFF,
                   "ar_pct": AR_PCT, "spec_pct": SPEC_PCT, "batch_step_pct": BATCH_STEP_PCT,
                   "batch_max_drop": BATCH_MAX_DROP, "prefill_pct": PREFILL_PCT, "chunk_eta": CHUNK_ETA,
                   "dense_chunk_relief": DENSE_CHUNK_RELIEF, "m_tiers": M_TIERS,
                   "no_clock_factor": NO_CLOCK_FACTOR, "int8_peak_x": INT8_PEAK_X},
                  sys.stdout, indent=1)
        print()
        return 0
    if not a.bw:
        ap.error("--bw is required")
    if a.spec_width > 1 and a.draft_dense_gb is None:
        ap.error("--spec-width > 1 prices a speculative round: give its draft (--draft-dense-gb, --draft-ma-gb); "
                 "a bound without the draft is too fast")
    tot = a.moe_total_gb or a.moe_active_gb
    frac = a.moe_active_gb / tot if tot else 0.0
    kv = a.kv_gb * 1e9
    if a.ctx is not None:
        if a.kv_gb:
            ap.error("give either --kv-gb or --ctx with the per-position inputs")
        kv = decode_kv_read_bytes(a.ctx, a.kv_per_pos, a.select, a.kv_per_pos_sparse, a.indexer_key_per_pos,
                                  a.index_bytes, a.state_bytes)
    r = decode_point(a.bw, a.dense_gb * 1e9, tot * 1e9, frac, kv, a.batch, a.spec_width, a.accept_len,
                     a.cards, a.comm_ms, (a.draft_dense_gb or 0.0) * 1e9, a.draft_ma_gb * 1e9)
    if a.ctx is not None:
        r["kv_read_bytes"] = kv
    json.dump({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
