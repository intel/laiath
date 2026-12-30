#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Roofline basis (C-13): decode and prefill bounds from a confirmed platform profile and a model-info block.

usage: roofline_basis.py --platform ID --model-info <json|md> [--ctx N ...] --out FILE
                         [--batch B] [--spec-width W] [--accept-len A] [--cards N] [--comm-ms X]
                         [--prefill-chunk N] [--link-gbps X] [--xmx-int8 TF]
                         [--platforms-dir DIR] [--scope scope.json] [--spec-info <json>]
                         [--draft mtp|model [--draft-calls N] [--draft-head-bytes B] [--draft-model-info <json|md>]
                          [--draft-weight-bytes B] [--draft-kv-window N]]

Same model as the xpu skills Roofline single-card skill ("Achievable roofline: TPOT-tier penalty"):
  hardware       bandwidth = the profile's measured read BW (bandwidth.median_gbps), never the spec peak; compute =
                 per MMA format (skills/llm-roofline-analyzer/references/quantization-precision.md section 3,
                 hardware.md section 4: MMA format = wider(weight, activation)): the bf16 XMX peak
                 (xmx.sustained_tflops) for every GEMM whose activation stays bf16 (weight-only W4A16 / W8A16), and
                 the int8 XMX peak for the dense GEMM FLOPs that run as int8 x int8 under the engine's default
                 activation policy (model-info gemm_int8_flops_per_token, default 0). The int8 peak is --xmx-int8,
                 else the profile's xmx.int8_sustained_tflops (measured by a probe-override profile), else the
                 profile's xmx.int8_peak_x x the bf16 peak ("assumed:<x>x-bf16:profile"), else 2 x the bf16 peak
                 (xmx_int8_source "assumed:2x-bf16"). Both peaks and the bandwidth are the measured values of the
                 platform profile (platform_profile.py measure), never datasheet numbers. The attention XVE floor (quantization-precision.md section 5) binds only for
                 FP8 / FP4 attention, which no profiled device runs natively (B70 / B390 have no FP8 MMA), so it is
                 not a term of this gate (a probe-override profile may record fp8 / fp4 peaks in xmx.formats_tflops;
                 the gate does not price FP8 / FP4 MMA yet).
  raw decode     raw roofline (no-penalty roofline; "ideal" in older names): t_raw = (dense_bytes + ma_bytes) / BW
                 per step; ma = routed experts (union over T = B*W tokens) + B * KV/state bytes; dense = every other
                 weight. KV/state bytes = model-info kv_read_bytes_per_token when present (top-k sparse: the
                 selected KV + the indexer keys, kv_basis sparse-read), else kv_bytes_per_token (kv_basis dense);
                 a sparse model (attn_select_positions > 0) without the read map is refused. Point fields tpot_raw_ms / decode_bound_raw_tok_s = B*A / (t_raw + comm) (and
                 prefill_bound_raw_tok_s); the legacy keys tpot_ideal_ms / *_bound_ideal_tok_s carry the same values.
                 Internal only (trace / JSON): user reports, targets and grading use the penalized bound.
  penalty        tier by the per-card raw step time (ms), interpolated in log(TPOT):
                 TIERS (tpot_ms, eta_ma, eta_dense); decayed by T = B*W: eta' = 1 - (1 - eta) * d(T), d from DECAY.
                 t_pen = (dense/eta_dense' + ma/eta_ma') / BW; cards > 1: max(t_pen, multi-card skill
                 (ma/hw_eff(T) + dense)/0.9 / BW) per card; bound (the gate) = B*A / (t_pen + comm).
  draft          speculative decode (W > 1) prices one ROUND = the verify step + the draft that proposed it; a W > 1
                 basis without --draft (or --spec-info) is refused. Per round: draft dense bytes = calls x (draft
                 network weights + draft LM head), draft ma bytes = draft routed experts + B x draft KV; added to the
                 verify step's dense / ma bytes before the tier (one penalty for the whole round, tier at the round's
                 raw time, decay at T = B*W). --draft mtp (built-in MTP / NextN layers, model-info mtp_* keys from
                 capability_probe): calls = W - 1 (one call per drafted token, run in sequence; the first call
                 re-reads the accepted rows: experts = union over B*A rows + (calls - 1) x union over B rows), head =
                 the target lm_head_bytes. --draft model (an external drafter, DFlash / block drafter): calls = 1
                 (one forward proposes the block), weights = --draft-weight-bytes, else the drafter model-info
                 weight_bytes_per_token - its lm_head_bytes (GPU-resident tensors only: host-only tables do not
                 count), KV = its kv_bytes_per_pos x min(ctx, --draft-kv-window), head = the target lm_head_bytes.
                 --draft-head-bytes overrides the head (a 4-bit / vocabulary-subset draft head the engine really
                 runs); count each weight the algorithm reads once per call, never an implementation re-read.
                 Point fields draft_kind, draft_calls, draft_dense_bytes, draft_ma_bytes.
  decode target  pct = (75 AR | 65 speculative W > 1) - min(B - 1, 10); decode_min = pct/100 * bound.
  prefill        no tier penalty; v3 per-chunk model (prefill model v3 block below, model-info v3 from
                 capability_probe.py): sum over the ceil(L/C) chunks of weights max(FLOPs/P, bytes/BW) (int8 x int8
                 dense GEMM FLOPs at the int8 peak) + glue bytes at every M (H2a: glue never fuses into a GEMM;
                 hyper-connection sites included) + causal attention with the prefix (dense: kC + (m+1)/2 per query;
                 top-k sparse, attn_select_positions = S: min(position, S) per query plus the indexer
                 indexer_flops_per_kv_pos over the prefix) + recurrent state, plus lm_head once,
                 at the profile clock (prefill_ref_mhz), L = the point ctx; bound (the gate) = L/t x chunk_eta(C),
                 CHUNK_ETA (MoE: <= 512 0.70, 2048 0.85, >= 4096 1.00, log2-linear; dense: 1 - (1 - eta) x 0.2).
                 --cards N (TP): per-card work / N, residual + RMSNorm / hyper-connection sites replicated, plus per
                 chunk the TP
                 all-reduces at --link-gbps (default 57, PCIe pix). A v1 model-info (no v3 keys) keeps the flat
                 bound xmx / flops_per_token (single card). chunk = --prefill-chunk,
                 else the engine's per-arch default (ARCH_PREFILL_CHUNK = arches.rs default_prefill_chunk_size, by
                 the model-info `arch`), else 512. Acceptance recomputes the bound at the measured prefill clock
                 (me_perf_roofline.py PERF_CLOCK; compute terms only; no valid clock -> PERF_CLOCK_WARN, factor
                 NO_CLOCK_FACTOR 0.75) and refuses a run at another chunk (PERF_CHUNK).
                 pct = PREFILL_PCT (60).
The model-info is a JSON file or a markdown file with a fenced block whose info string is `roofline-model-info`.
--scope: the scope.json platforms[] row of --platform must match the profile's recorded target {os, exec_target}.
--spec-info: DSpark spec bound per point; keys in SPEC_KEYS. One round reads spec_round_bytes and yields E accepted
                 tokens (rounds_by_ctx, else 1 + sum(accept)); verify width W = 1 + len(accept). Split:
                 dense = weights - experts x top_k + draft + lm_head, ma = experts x u_mean + KV + draft KV. The round
                 time gets the same tier penalty as decode (tier at the per-card raw round time, decay at T = B x W,
                 multi-card take-the-larger, + comm). spec_decode_bound_raw_tok_s = E / t_raw (raw roofline),
                 spec_decode_bound_tok_s = E / t_pen (the gate), spec_decode_min_tok_s = decode_pct(B, W) (65
                 speculative, -1 per extra batch) of the gate; the same for rounds_by_ctx_offload (spec_offload_*).
Exit: 0 ok, 1 untrusted/unconfirmed profile or target mismatch, 2 missing profile, block or input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PLATFORMS_DIR = REPO / ".laiath" / "platforms"
import math

AR_PCT = 75            # decode target, autoregressive, batch 1 (80 until 2026-12-06)
SPEC_PCT = 65          # decode target with MTP / DSpark / any speculative verify (any width)
BATCH_STEP_PCT = 1     # target -1 point per extra concurrent sequence ...
BATCH_MAX_DROP = 10    # ... at most -10
PREFILL_PCT = 60       # prefill target (clock-scaled, chunk-penalized bound, no tier penalty)
# engine per-arch default prefill chunk (laiath-model/src/arches.rs default_prefill_chunk_size; the test
# _test_roofline_basis.py arch-chunk-default parses arches.rs and fails when they differ)
ARCH_PREFILL_CHUNK = {"gemma4": 2048, "qwen35moe": 4096, "qwen35": 4096, "qwen4exp": 4096, "minicpm5": 2048}
DEFAULT_PREFILL_CHUNK = 512
DEFAULT_PCT = PREFILL_PCT  # kept for older readers: the prefill pct
# (per-card ideal TPOT ms, eta for MoE experts + attention KV / recurrent state, eta for dense weights)
# below 5 ms: eta_dense = t / (t + 0.75 ms) (per dependent stage the bytes in flight are small against BW x latency:
# 2B dense, 42 layers x 5 stages x ~2 MB / 587 GB/s ~ 0.75 ms), eta_ma = min(previous eta_ma, eta_dense);
# below 0.5 ms the 0.5 ms row holds (below_min_tier: a missed target needs an explanation, no further relief)
TIERS = ((0.5, 0.40, 0.40), (0.75, 0.50, 0.50), (1.0, 0.57, 0.57), (1.5, 0.66, 0.67), (2.0, 0.70, 0.73),
         (2.5, 0.72, 0.77), (3.0, 0.74, 0.80), (4.0, 0.78, 0.84), (5.0, 0.80, 0.87), (10.0, 0.90, 1.00),
         (20.0, 1.00, 1.00))
# penalty decay over T = batch x verify width: (1 - hw_eff(T)) / (1 - hw_eff(1)) of the multi-card skill table
HW_EFF = ((1, 0.70), (2, 0.75), (4, 0.80), (8, 0.95), (12, 1.00))
DECAY = tuple((t, round((1.0 - e) / (1.0 - HW_EFF[0][1]), 4)) for t, e in HW_EFF)
MC_PIPELINE = 0.9      # multi-card skill pipeline_overhead
SCHEMA_ID = "laiath.roofline-basis/v3"
# DSpark spec-info: round bytes and accepted tokens per round; bound tier-penalized like decode (spec_point)
SPEC_KEYS = ("accept", "u_mean", "moe_layers", "top_k", "expert_bytes", "draft_bytes", "lmhead_bytes",
             "draft_kv_bytes", "source")


class Refuse(Exception):
    def __init__(self, rc: int, msg: str):
        super().__init__(msg)
        self.rc = rc


def _load_json(p: Path, what: str):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Refuse(2, f"{what} unreadable: {p}: {e}")


def load_model_info(path: Path) -> dict:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise Refuse(2, f"model-info unreadable: {path}: {e}")
    m = re.search(r"```roofline-model-info[ \t]*\r?\n(.*?)```", text, re.S)
    if m:
        try:
            info = json.loads(m.group(1))
        except ValueError as e:
            raise Refuse(2, f"roofline-model-info block is not JSON: {e}")
    elif path.suffix.lower() == ".md":
        raise Refuse(2, f"no roofline-model-info block in {path}")
    else:
        try:
            info = json.loads(text)
        except ValueError as e:
            raise Refuse(2, f"model-info is not JSON: {e}")
    for k in ("weight_bytes_per_token", "flops_per_token", "kv_bytes_per_token"):
        if k not in info:
            raise Refuse(2, f"model-info lacks {k}")
    if not isinstance(info["kv_bytes_per_token"], dict) or not info["kv_bytes_per_token"]:
        raise Refuse(2, "model-info kv_bytes_per_token must be a non-empty {ctx: bytes} map")
    return info


def check_target(profile: dict, scope_path: Path, pid: str) -> None:
    scope = _load_json(scope_path, "scope")
    rows = [r for r in scope.get("platforms", []) if isinstance(r, dict) and r.get("id") == pid]
    if not rows:
        raise Refuse(2, f"scope has no platforms[] row for {pid}")
    row, tgt = rows[0], profile.get("target")
    if not isinstance(tgt, dict):
        raise Refuse(1, f"profile {pid} records no target: cannot match the scope row")
    ex_row, ex_tgt = row.get("exec_target") or {}, tgt.get("exec_target") or {}
    got = (tgt.get("os"), ex_tgt.get("kind"), ex_tgt.get("ref"))
    want = (row.get("os"), ex_row.get("kind"), ex_row.get("ref"))
    if got != want:
        raise Refuse(1, f"target mismatch for {pid}: profile {got} vs scope row {want}")


def _lin(pts, x):
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


def tier_eta(tpot_ms: float):
    """(eta_ma, eta_dense) at this per-card ideal step time, linear in log(TPOT) between TIERS rows."""
    if tpot_ms <= TIERS[0][0]:
        return TIERS[0][1], TIERS[0][2]
    if tpot_ms >= TIERS[-1][0]:
        return TIERS[-1][1], TIERS[-1][2]
    for a, b in zip(TIERS, TIERS[1:]):
        if tpot_ms <= b[0]:
            f = (math.log(tpot_ms) - math.log(a[0])) / (math.log(b[0]) - math.log(a[0]))
            return a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f
    return TIERS[-1][1], TIERS[-1][2]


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


def prefill_chunk(info: dict, chunk: int | None) -> tuple:
    """-> (chunk, source): --prefill-chunk, else the arch default of the model-info `arch`, else 512."""
    if chunk:
        return int(chunk), "arg"
    arch = info.get("arch")
    if arch in ARCH_PREFILL_CHUNK:
        return ARCH_PREFILL_CHUNK[arch], f"arch-default:{arch}"
    return DEFAULT_PREFILL_CHUNK, f"engine-default:{arch or 'unknown-arch'}"


def decay(t: float) -> float:
    return max(0.0, _lin(DECAY, t))


def hw_eff(t: float) -> float:
    return _lin(HW_EFF, t)


def decode_pct(batch: int, spec_width: int) -> float:
    return float((SPEC_PCT if spec_width > 1 else AR_PCT) - min(BATCH_STEP_PCT * (batch - 1), BATCH_MAX_DROP))


def decode_point(bw_gbps: float, dense: float, moe_total: float, moe_frac: float, kv: float, batch: int = 1,
                 spec_width: int = 1, accept_len: float | None = None, cards: int = 1, comm_ms: float = 0.0,
                 draft_dense: float = 0.0, draft_ma: float = 0.0) -> dict:
    """One decode point of the tier model (bytes per step or speculative round, ms, tok/s); see the module
    docstring. draft_dense / draft_ma: the draft of one round (draft_bytes), priced with the verify step."""
    t_tok = batch * spec_width
    moe = moe_total * (1.0 - (1.0 - moe_frac) ** t_tok) if moe_total > 0 and moe_frac > 0 else 0.0
    ma = moe + batch * kv + draft_ma
    dense = dense + draft_dense
    acc = float(accept_len if accept_len else spec_width)
    bw = bw_gbps * 1e9 * cards
    t_ideal = (dense + ma) / bw * 1e3
    e_ma, e_d = tier_eta(t_ideal)
    d = decay(t_tok)
    e_ma2, e_d2 = 1.0 - (1.0 - e_ma) * d, 1.0 - (1.0 - e_d) * d
    t_tier = (dense / e_d2 + ma / e_ma2) / bw * 1e3
    t_mc = ((ma / hw_eff(t_tok) + dense) / MC_PIPELINE) / bw * 1e3 if cards > 1 else 0.0
    t_pen = max(t_tier, t_mc)
    pct = decode_pct(batch, spec_width)
    ideal = batch * acc / ((t_ideal + comm_ms) / 1e3)
    bound = batch * acc / ((t_pen + comm_ms) / 1e3)
    return {"dense_bytes": dense, "ma_bytes": ma, "moe_bytes": moe, "draft_dense_bytes": draft_dense,
            "draft_ma_bytes": draft_ma, "tpot_ideal_ms": t_ideal,
            "tpot_raw_ms": t_ideal, "tpot_pen_ms": t_pen + comm_ms, "eta_ma": e_ma2, "eta_dense": e_d2, "decay": d, "T": t_tok,
            "penalty_source": "multi-card" if t_mc > t_tier else "tier", "eta_total": t_ideal / t_pen,
            "below_min_tier": t_ideal < TIERS[0][0],
            "decode_bound_raw_tok_s": ideal, "decode_bound_ideal_tok_s": ideal, "decode_bound_tok_s": bound, "decode_pct": pct,
            "decode_min_tok_s": pct / 100.0 * bound}


def load_spec_info(path: Path) -> dict:
    spec = _load_json(path, "spec-info")
    if not isinstance(spec, dict):
        raise Refuse(2, "spec-info must be a JSON object")
    for k in SPEC_KEYS:
        if k not in spec:
            raise Refuse(2, f"spec-info lacks {k}")
    if not isinstance(spec["accept"], list) or not spec["accept"] or (
            not all(isinstance(a, (int, float)) and 0 <= a <= 1 for a in spec["accept"])):
        raise Refuse(2, "spec-info accept must be a non-empty list of floats in [0,1]")
    if not isinstance(spec["draft_kv_bytes"], dict):
        raise Refuse(2, "spec-info draft_kv_bytes must be a {ctx: bytes} map")
    for key in ("rounds_by_ctx", "rounds_by_ctx_offload"):
        if key not in spec:
            continue
        rbc = spec[key]
        if not isinstance(rbc, dict):
            raise Refuse(2, f"spec-info {key} must be a {{ctx: {{completion_tokens, rounds, run}}}} map")
        for c, ent in rbc.items():
            ok = isinstance(ent, dict)
            ct, rd = (ent.get("completion_tokens"), ent.get("rounds")) if ok else (None, None)
            if not (ok and type(ct) is int and ct > 0 and type(rd) is int and rd > 0):
                raise Refuse(2, f"spec-info {key} {c} needs int completion_tokens > 0 and int rounds > 0")
            if not 1 <= ct / rd <= 1 + len(spec["accept"]):
                raise Refuse(2, f"spec-info {key} {c} tokens per round {ct / rd:g} outside "
                                f"[1, {1 + len(spec['accept'])}]")
    return spec


def spec_point(bw_gbps: float, dense: float, ma: float, e_tok: float, width: int, batch: int = 1, cards: int = 1,
               comm_ms: float = 0.0) -> dict:
    """One DSpark round (dense / ma bytes, e_tok accepted tokens per sequence) under the decode tier model."""
    bw = bw_gbps * 1e9 * cards
    t_raw = (dense + ma) / bw * 1e3
    e_ma, e_d = tier_eta(t_raw)
    t_tok = batch * width
    d = decay(t_tok)
    e_ma2, e_d2 = 1.0 - (1.0 - e_ma) * d, 1.0 - (1.0 - e_d) * d
    t_tier = (dense / e_d2 + ma / e_ma2) / bw * 1e3
    t_mc = ((ma / hw_eff(t_tok) + dense) / MC_PIPELINE) / bw * 1e3 if cards > 1 else 0.0
    t_pen = max(t_tier, t_mc)
    pct = decode_pct(batch, width)
    bound = batch * e_tok / ((t_pen + comm_ms) / 1e3)
    return {"tpot_raw_ms": t_raw, "tpot_pen_ms": t_pen + comm_ms, "eta_ma": e_ma2, "eta_dense": e_d2, "decay": d,
            "T": t_tok, "below_min_tier": t_raw < TIERS[0][0],
            "penalty_source": "multi-card" if t_mc > t_tier else "tier",
            "bound_raw": batch * e_tok / ((t_raw + comm_ms) / 1e3), "bound": bound, "pct": pct,
            "min": pct / 100.0 * bound}


def union(total: float, frac: float, rows: float) -> float:
    """Routed-expert bytes read for `rows` tokens: total x (1 - (1 - frac)^rows) (uniform routing)."""
    return total * (1.0 - (1.0 - frac) ** rows) if total > 0 and frac > 0 else 0.0


def draft_bytes(info: dict, draft: dict, ctx: str, batch: int, spec_width: int, accept_len: float | None) -> tuple:
    """(dense, ma, calls) bytes of the draft of one speculative round; see the module docstring (draft)."""
    kind = draft["kind"]
    head = float(draft["head_bytes"] if draft.get("head_bytes") is not None else info.get("lm_head_bytes") or 0.0)
    if kind == "mtp":
        need = ("mtp_dense_bytes", "mtp_moe_total_bytes", "mtp_moe_weight_bytes_per_token", "mtp_kv_read_bytes_per_token")
        miss = [k for k in need if k not in info]
        if miss:
            raise Refuse(2, f"--draft mtp needs model-info {', '.join(miss)} (capability_probe.py --model-info of a "
                            "GGUF with MTP / NextN layers)")
        calls = int(draft.get("calls") or spec_width - 1)
        tot, act = float(info["mtp_moe_total_bytes"]), float(info["mtp_moe_weight_bytes_per_token"])
        frac = act / tot if tot > 0 else 0.0
        rows = float(accept_len or spec_width)
        experts = union(tot, frac, batch * rows) + (calls - 1) * union(tot, frac, batch)
        kvm = {str(k): float(v) for k, v in info["mtp_kv_read_bytes_per_token"].items()}
        if ctx not in kvm:
            raise Refuse(2, f"ctx {ctx} not in model-info mtp_kv_read_bytes_per_token")
        dense = calls * (float(info["mtp_dense_bytes"]) + head)
        return dense, experts + calls * batch * kvm[ctx], calls
    calls = int(draft.get("calls") or 1)
    w, kv_pos = draft.get("weight_bytes"), float(draft.get("kv_bytes_per_pos") or 0.0)
    if w is None:
        raise Refuse(2, "--draft model needs --draft-weight-bytes or --draft-model-info")
    win = draft.get("kv_window")
    pos = min(int(ctx), int(win)) if win else int(ctx)
    return calls * (float(w) + head), calls * batch * kv_pos * pos, calls


def compute(profile: dict, info: dict, ctxs: list, sha: str, pid: str, batch: int = 1, spec_width: int = 1,
            accept_len: float | None = None, cards: int = 1, comm_ms: float = 0.0,
            chunk: int | None = None, link_gbps: float | None = None, spec: dict | None = None,
            xmx_int8: float | None = None, draft: dict | None = None) -> dict:
    try:
        bw = float(profile["bandwidth"]["median_gbps"])
        xmx = float(profile["xmx"]["sustained_tflops"])
    except (KeyError, TypeError, ValueError):
        raise Refuse(2, f"profile {pid} lacks bandwidth.median_gbps or xmx.sustained_tflops")
    # int8 peak (per-MMA rule): --xmx-int8, else the profile's measured int8 peak, else INT8_PEAK_X x bf16 (assumed)
    i8_prof = (profile.get("xmx") or {}).get("int8_sustained_tflops")
    i8_tf, i8_src = int8_peak(xmx, xmx_int8 or i8_prof, (profile.get("xmx") or {}).get("int8_peak_x"))
    if xmx_int8:
        i8_src = "arg"
    elif i8_prof:
        i8_src = "profile"
    w, fl = float(info["weight_bytes_per_token"]), float(info["flops_per_token"])
    moe_act = float(info.get("moe_weight_bytes_per_token") or 0.0)
    moe_tot = float(info.get("moe_total_bytes") or moe_act)
    moe_frac = moe_act / moe_tot if moe_tot > 0 else 0.0
    dense = w - moe_act
    kv = {str(k): float(v) for k, v in info["kv_bytes_per_token"].items()}
    # decode read: a top-k sparse model reads only the selected KV + the indexer keys (kv_read_bytes_per_token,
    # capability_probe); kv_bytes_per_token is the stored KV. A sparse model without the read map is priced as a
    # dense read of the whole context (bound too slow, roofline % too high): refused.
    kv_read = info.get("kv_read_bytes_per_token")
    if kv_read is not None:
        if not isinstance(kv_read, dict) or set(map(str, kv_read)) != set(kv):
            raise Refuse(2, "model-info kv_read_bytes_per_token must be a {ctx: bytes} map with the ctxs of "
                            "kv_bytes_per_token")
        kv = {str(k): float(v) for k, v in kv_read.items()}
        kv_basis = "sparse-read"
    elif int(info.get("attn_select_positions") or 0) > 0:
        raise Refuse(2, "model-info has attn_select_positions (top-k sparse attention) but no "
                        "kv_read_bytes_per_token: decode would price a dense KV read; regenerate with "
                        "capability_probe.py --model-info")
    else:
        kv_basis = "dense"
    want = [str(c) for c in ctxs] if ctxs else sorted(kv, key=int)
    clk = profile.get("clock") or {}
    lock = profile.get("lock") or {}
    ref_mhz = clk.get("median_mhz") or (lock.get("max_mhz") if lock.get("applied") else None)
    pchunk, psrc = prefill_chunk(info, chunk)
    ceta = chunk_eta(pchunk, moe_tot > 0)
    pmodel = "v1-flat"
    pts = []
    for c in want:
        if c not in kv:
            raise Refuse(2, f"ctx {c} not in model-info kv_bytes_per_token ({', '.join(sorted(kv, key=int))})")
        d_dense, d_ma, d_calls = (draft_bytes(info, draft, c, batch, spec_width, accept_len) if draft
                                  else (0.0, 0.0, 0))
        pt = decode_point(bw, dense, moe_tot, moe_frac, kv[c], batch, spec_width, accept_len, cards, comm_ms,
                          d_dense, d_ma)
        pt.update({"draft_kind": draft["kind"] if draft else None, "draft_calls": d_calls})
        try:
            pb = prefill_bound(info, int(c), pchunk, xmx, bw, 1.0, cards, link_gbps, i8_tf)
        except ValueError as e:
            raise Refuse(2, f"model-info: {e}")
        pmodel = pb["model"]
        pre_ideal, pre = pb["ideal"], pb["bound"]
        pt.update({"ctx": int(c), "kv_bytes": kv[c], "kv_basis": kv_basis, "prefill_bound_raw_tok_s": pre_ideal,
                   "prefill_bound_ideal_tok_s": pre_ideal,
                   "prefill_bound_tok_s": pre, "prefill_min_tok_s": PREFILL_PCT / 100.0 * pre,
                   "prefill_pct": float(PREFILL_PCT), "prefill_chunks": pb["chunks"], "prefill_m_tier": pb["m_tier"],
                   "prefill_parts_ms": {k: round(v * 1e3, 4) for k, v in pb["parts_s"].items()}})
        if spec is not None:
            if batch != 1:
                raise Refuse(2, "--spec-info models one sequence (round bytes at batch 1); drop --batch")
            if c not in spec["draft_kv_bytes"]:
                raise Refuse(2, f"ctx {c} not in spec-info draft_kv_bytes")
            ent = spec.get("rounds_by_ctx", {}).get(c)
            e_tok = (ent["completion_tokens"] / ent["rounds"] if ent
                     else 1 + sum(float(a) for a in spec["accept"]))
            moe = float(spec["moe_layers"]) * float(spec["expert_bytes"])
            s_dense = w - moe * float(spec["top_k"]) + float(spec["draft_bytes"]) + float(spec["lmhead_bytes"])
            s_ma = moe * float(spec["u_mean"]) + kv[c] + float(spec["draft_kv_bytes"][c])
            rbytes = s_dense + s_ma
            if not rbytes > 0:
                raise Refuse(2, f"spec_round_bytes {rbytes:g} is not positive at ctx {c}")
            width = 1 + len(spec["accept"])
            sp_ = spec_point(bw, s_dense, s_ma, e_tok, width, batch, cards, comm_ms)
            pt.update({"spec_e_tokens": e_tok, "spec_round_bytes": rbytes, "spec_width": width,
                       "spec_dense_bytes": s_dense, "spec_ma_bytes": s_ma,
                       "spec_tpot_raw_ms": sp_["tpot_raw_ms"], "spec_tpot_pen_ms": sp_["tpot_pen_ms"],
                       "spec_eta_ma": sp_["eta_ma"], "spec_eta_dense": sp_["eta_dense"], "spec_decay": sp_["decay"],
                       "spec_penalty_source": sp_["penalty_source"], "spec_below_min_tier": sp_["below_min_tier"],
                       "spec_decode_pct": sp_["pct"], "spec_decode_bound_raw_tok_s": sp_["bound_raw"],
                       "spec_decode_bound_tok_s": sp_["bound"], "spec_decode_min_tok_s": sp_["min"]})
            oent = spec.get("rounds_by_ctx_offload", {}).get(c)
            if oent:
                oe = oent["completion_tokens"] / oent["rounds"]
                op = spec_point(bw, s_dense, s_ma, oe, width, batch, cards, comm_ms)
                pt.update({"spec_offload_e_tokens": oe, "spec_offload_decode_bound_raw_tok_s": op["bound_raw"],
                           "spec_offload_decode_bound_tok_s": op["bound"],
                           "spec_offload_decode_min_tok_s": op["min"]})
        pts.append(pt)
    if spec is not None:
        for key in ("rounds_by_ctx", "rounds_by_ctx_offload"):
            for k in spec.get(key, {}):
                if k not in want:
                    raise Refuse(2, f"spec-info {key} {k} matches no ctx point")
    # a --spec-info basis is speculative at its own width (1 + len(accept)) even without --spec-width
    dpct = decode_pct(batch, max(spec_width, 1 + len(spec["accept"])) if spec is not None else spec_width)
    out = {"schema": SCHEMA_ID, "platform": pid, "profile_sha": sha, "bandwidth_gbps": bw,
            "xmx_tflops": xmx, "xmx_int8_tflops": i8_tf, "xmx_int8_source": i8_src,
            "weight_bytes": w, "flops_per_token": fl,
            "approx": bool(info.get("approx", False)), "pct": dpct,
            "pct_by_metric": {"decode": dpct, "prefill": float(PREFILL_PCT)},
            "batch": batch, "spec_width": spec_width, "accept_len": float(accept_len or spec_width), "cards": cards,
            "draft": draft,
            "comm_ms": comm_ms, "prefill_ref_mhz": ref_mhz,
            "prefill_chunk": pchunk, "prefill_chunk_source": psrc, "chunk_eta": ceta,
            "prefill_model": pmodel, "prefill_moe": moe_tot > 0, "no_clock_factor": NO_CLOCK_FACTOR,
            "prefill_link_gbps": float(link_gbps or TP_LINK_GBPS) if cards > 1 else None,
            "prefill_model_info": {k: info[k] for k in PREFILL_V3_KEYS + (
                "flops_per_token", "moe_flops_per_token", "moe_total_bytes", "moe_weight_bytes_per_token",
                "lm_head_bytes", "state_bytes", "state_flops_per_token", "glue_replicated_bytes_per_token",
                "tp_allreduce_bytes_per_token", "hidden_size", "n_layers") + PREFILL_V3_OPTIONAL_KEYS if k in info},
            "penalty_model": {"tiers": [list(t) for t in TIERS], "decay": [list(t) for t in DECAY],
                              "hw_eff": [list(t) for t in HW_EFF], "mc_pipeline": MC_PIPELINE,
                              "ar_pct": AR_PCT, "spec_pct": SPEC_PCT, "batch_step_pct": BATCH_STEP_PCT,
                              "batch_max_drop": BATCH_MAX_DROP, "prefill_pct": PREFILL_PCT,
                              "chunk_eta": [list(t) for t in CHUNK_ETA], "dense_chunk_relief": DENSE_CHUNK_RELIEF,
                              "no_clock_factor": NO_CLOCK_FACTOR, "int8_peak_x": INT8_PEAK_X,
                              "source": "xpu skills Roofline single-card: Achievable roofline (TPOT-tier penalty)"},
            "points": pts}
    if spec is not None:
        out["spec_info"] = spec
    return out


def draft_arg(a) -> dict | None:
    """The --draft* options as the compute() draft dict, None without --draft."""
    if not a.draft:
        if any(v is not None for v in (a.draft_calls, a.draft_head_bytes, a.draft_model_info, a.draft_weight_bytes,
                                        a.draft_kv_window)):
            raise Refuse(2, "--draft-* options need --draft mtp|model")
        return None
    if a.spec_width < 2:
        raise Refuse(2, "--draft needs --spec-width >= 2 (the verify width of the round)")
    if a.draft_calls is not None and a.draft_calls < 1:
        raise Refuse(2, "--draft-calls >= 1")
    d = {"kind": a.draft, "calls": a.draft_calls, "head_bytes": a.draft_head_bytes, "kv_window": a.draft_kv_window,
         "weight_bytes": a.draft_weight_bytes, "kv_bytes_per_pos": 0.0}
    if a.draft == "model":
        if a.draft_model_info:
            di = load_model_info(Path(a.draft_model_info))
            if d["weight_bytes"] is None:
                d["weight_bytes"] = float(di["weight_bytes_per_token"]) - float(di.get("lm_head_bytes") or 0.0)
            d["kv_bytes_per_pos"] = float(di.get("kv_bytes_per_pos") or 0.0)
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--platform", required=True)
    ap.add_argument("--model-info", required=True)
    ap.add_argument("--ctx", type=int, action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--platforms-dir", default=str(DEFAULT_PLATFORMS_DIR))
    ap.add_argument("--scope")
    ap.add_argument("--batch", type=int, default=1, help="concurrent decode sequences (default 1)")
    ap.add_argument("--spec-width", type=int, default=1, help="tokens verified per sequence per step (MTP/DSpark > 1)")
    ap.add_argument("--accept-len", type=float, help="accepted tokens per sequence per step (default = spec width)")
    ap.add_argument("--cards", type=int, default=1, help="tensor-parallel cards (bytes split evenly)")
    ap.add_argument("--comm-ms", type=float, default=0.0, help="multi-card comm + sync ms per step (multi-card skill)")
    ap.add_argument("--prefill-chunk", type=int, help="server prefill chunk of the perf run (default: the arch default)")
    ap.add_argument("--link-gbps", type=float, help="TP all-reduce link GB/s per card for the prefill bound (cards > 1; "
                                                    "default TP_LINK_GBPS 57, PCIe pix; use a measured value)")
    ap.add_argument("--xmx-int8", type=float, help="int8 XMX TFLOPS for gemm_int8_flops_per_token (default: the "
                                                   "profile's xmx.int8_sustained_tflops, else its xmx.int8_peak_x, else 2 x "
                                                   "the bf16 peak)")
    ap.add_argument("--spec-info")
    ap.add_argument("--draft", choices=("mtp", "model"),
                    help="speculative decode draft priced in each round (required with --spec-width > 1): mtp = the "
                         "GGUF's MTP / NextN layers, model = an external drafter (DFlash / block drafter)")
    ap.add_argument("--draft-calls", type=int, help="draft forward calls per round (default: mtp W-1, model 1)")
    ap.add_argument("--draft-head-bytes", type=float, help="LM head bytes one draft call reads (default: the target "
                                                           "lm_head_bytes; set it for a 4-bit / subset draft head)")
    ap.add_argument("--draft-model-info", help="capability_probe.py --model-info of the drafter GGUF (--draft model)")
    ap.add_argument("--draft-weight-bytes", type=float, help="GPU-resident drafter weights read per call, without "
                                                             "the head (--draft model; overrides the model-info)")
    ap.add_argument("--draft-kv-window", type=int, help="drafter KV positions read per call, at most (sliding window)")
    a = ap.parse_args(argv)
    if a.prefill_chunk is not None and a.prefill_chunk < 1:
        print("roofline_basis: --prefill-chunk >= 1", file=sys.stderr)
        return 2
    if a.batch < 1 or a.spec_width < 1 or a.cards < 1 or a.comm_ms < 0 or (a.accept_len is not None and not
                                                                          0 < a.accept_len <= a.spec_width):
        print("roofline_basis: --batch/--spec-width/--cards >= 1, --comm-ms >= 0, 0 < --accept-len <= --spec-width",
              file=sys.stderr)
        return 2
    try:
        ppath = Path(a.platforms_dir) / f"{a.platform}.json"
        if not ppath.is_file():
            raise Refuse(2, f"no profile {ppath}")
        profile = _load_json(ppath, "profile")
        if not profile.get("trusted"):
            raise Refuse(1, f"profile {a.platform} is not trusted")
        if not profile.get("confirmed_by"):
            raise Refuse(1, f"profile {a.platform} is not confirmed (platform_profile.py confirm)")
        if a.scope:
            check_target(profile, Path(a.scope), a.platform)
        info = load_model_info(Path(a.model_info))
        sha = hashlib.sha256(ppath.read_bytes()).hexdigest()
        spec = load_spec_info(Path(a.spec_info)) if a.spec_info else None
        draft = draft_arg(a)
        if a.spec_width > 1 and draft is None and spec is None:
            raise Refuse(2, "--spec-width > 1 prices a speculative round: give its draft (--draft mtp | --draft "
                            "model ..., or --spec-info); a bound without the draft is too fast")
        out = compute(profile, info, a.ctx, sha, a.platform, a.batch, a.spec_width, a.accept_len, a.cards,
                      a.comm_ms, a.prefill_chunk, a.link_gbps, spec, a.xmx_int8, draft)
    except Refuse as e:
        print(f"roofline_basis: {e}", file=sys.stderr)
        return e.rc
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    p0 = out["points"][0]
    print(f"ROOFLINE platform={a.platform} profile_sha={sha} decode_bound_tok_s={p0['decode_bound_tok_s']:.4f} "
          f"decode_min_tok_s={p0['decode_min_tok_s']:.4f} pct={out['pct']:g}")
    print(f"ROOFLINE-PREFILL chunk={out['prefill_chunk']} source={out['prefill_chunk_source']} "
          f"chunk_eta={out['chunk_eta']:.4f} moe={str(out['prefill_moe']).lower()} model={out['prefill_model']} "
          f"prefill_bound_raw_tok_s={p0['prefill_bound_raw_tok_s']:.4f} "
          f"prefill_bound_tok_s={p0['prefill_bound_tok_s']:.4f}")
    for p in out["points"]:
        parts = " ".join(f"{k}={v:.2f}" for k, v in p["prefill_parts_ms"].items())
        print(f"ROOFLINE-PREFILL-PARTS ctx={p['ctx']} chunks={p['prefill_chunks']} tier={p['prefill_m_tier']} "
              f"ms: {parts or 'flat (model-info v1: no attention / glue terms)'}")
    for p in out["points"]:
        print(f"ROOFLINE-TIER ctx={p['ctx']} tpot_raw_ms={p['tpot_raw_ms']:.3f} eta_ma={p['eta_ma']:.3f} "
              f"eta_dense={p['eta_dense']:.3f} decay={p['decay']:.3f} source={p['penalty_source']} "
              f"decode_bound_raw_tok_s={p['decode_bound_raw_tok_s']:.4f} decode_pct={p['decode_pct']:g} "
              f"prefill_pct={p['prefill_pct']:g} below_min_tier={int(p['below_min_tier'])}")
    if out.get("draft"):
        for p in out["points"]:
            print(f"ROOFLINE-DRAFT ctx={p['ctx']} kind={p['draft_kind']} calls={p['draft_calls']} "
                  f"dense_bytes={int(p['draft_dense_bytes'])} ma_bytes={int(p['draft_ma_bytes'])} "
                  f"round_bytes={int(p['dense_bytes'] + p['ma_bytes'])} tpot_raw_ms={p['tpot_raw_ms']:.3f}")
    print(f"ROOFLINE-POINTS n={len(out['points'])}")
    if a.scope:
        print(f"ROOFLINE-BASIS bandwidth_gbps={out['bandwidth_gbps']} weight_bytes={int(out['weight_bytes'])} "
              f"kv_bytes={int(p0['kv_bytes'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
