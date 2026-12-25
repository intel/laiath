#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Bring-up stage scoring for ADR-007 (Qwen3.8-27B dense GGUF enablement).

Compares an HF reference's `.npy` dumps against LAIATH's own `.npy` dumps,
one row per bring-up stage, per ADR-007 Section 5.2 (order + tolerances) and
Section 5.1 (the V-head permutation rule) -- local decision record, not
distributed with this PR.

Reference mode (`--reference-mode`, default `realdequant`) selects which HF
capture is the correctness gate:

  realdequant (default, THE GATE) - `capture_hf_reference_realdequant.py`'s
      output (`reference_data_qwen38_realdequant_fixed/`). It replays HF's own
      forward pass with every weight swapped for the REAL dequantized Q4_K_M
      GGUF values LAIATH's own engine uses, so it is weight-matched to
      LAIATH and isolates genuine engine bugs from quantization noise. Phase 4
      of ADR-007 (2026-08-17/18) established that the original bf16-vs-Q4_K_M
      comparison was failing stages 3/6 purely from ~64-layer-compounded
      quantization error, not an engine defect (see the ADR's "Phase 4
      close-out" note) -- this mode is the fix for that false-failure.
  bf16 (informational only, NOT the gate) - `capture_hf_reference.py`'s
      output (`reference_data_qwen38/`), the original unquantized bf16
      safetensors replay. Comparing LAIATH's real Q4_K_M output against this
      necessarily bakes in the full Q4_K_M quantization error budget on top
      of any real engine error, amplified geometrically across 64 layers --
      useful only as a "how much does quantization cost us" budget number,
      never as a pass/fail gate.

`--hf-dir` still works as an explicit override (e.g. pointing at a different
model's captures) and takes precedence over the mode's default directory name.

Usage (gating, default realdequant mode):
    python score_stages.py \
        --laiath-hidden-dir dumpA/ --laiath-attn-norm-dir dumpB/ \
        --laiath-gdn-raw-dir dumpC/ --laiath-fa-gate-dir dumpD/

Usage (informational bf16 quantization-budget comparison):
    python score_stages.py --reference-mode bf16 \
        --laiath-hidden-dir dumpA/ --laiath-attn-norm-dir dumpB/ \
        --laiath-gdn-raw-dir dumpC/ --laiath-fa-gate-dir dumpD/

Exit code: 0 if all gating stages pass, 1 if any gating stage fails.
Stage 8 is reported but non-gating if its input files are absent (its data
comes from a full generation run, which may not exist yet).
"""

import argparse
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# STAGE_FILES: one entry per bring-up stage, filenames relative to --hf-dir /
# the relevant LAIATH_DUMP_* directory for that stage. Confirmed against the
# actual HF capture script and LAIATH dump call sites (ADR-007 Phase 4).
# Stage 1 and Stage 2 have multiple file pairs and are handled specially
# below (not through this single-pair map).
# ---------------------------------------------------------------------------
STAGE_FILES = {
    3: ("stage3_gdn_out_l0.npy", "attn_out_layer_00.npy"),
    4: ("stage4_dense_ffn_l0.npy", "moe_accum_layer_00.npy"),
    5: ("stage5_post_gate_l3.npy", "layer_03_fa_post_gate.npy"),
    6: ("stage6_hidden_l{layer}.npy", "hidden_after_layer_{layer:02}.npy"),  # formatted per-layer
    7: ("stage7_logits.npy", "logits.npy"),
    8: ("stage8_generated_tokens.npy", "laiath_stage8_generated_tokens.npy"),
}

# Stage 1: two independent file pairs (token_embd, and layer-0 attn_norm),
# each scored against the LAIATH_DUMP_HIDDEN dir / LAIATH_DUMP_ATTN_NORM dir
# respectively.
STAGE1_FILES = [
    ("stage1_token_embd.npy", "hidden_after_emb.npy", "hidden", "token_embd"),
    ("stage1_post_attn_norm_l0.npy", "attn_norm_layer_00.npy", "attn_norm", "layer-0 attn_norm"),
]

# Stage 2: three independent q_exp/k_exp/v file pairs from LAIATH_DUMP_GDN_RAW.
STAGE2_FILES = [
    ("stage2_q_exp_l0.npy", "layer_00_q_exp.npy", "q_exp"),
    ("stage2_k_exp_l0.npy", "layer_00_k_exp.npy", "k_exp"),
    ("stage2_v_l0.npy", "layer_00_v.npy", "v"),
]

STAGE6_LAYERS = list(range(64))  # 0..63

# Stage 2 permutation config (ADR §5.1, family-general rule).
N_QK_HEADS = 16
N_V_HEADS = 48
REP = N_V_HEADS // N_QK_HEADS  # 3
# 0.99 is a binary correctness signal, not a precision tolerance (ADR
# open-questions Q2): a wrong head-permutation mapping collapses per-head
# cosine to ~0.0-0.5, so 0.99 only needs to distinguish "right head" from
# "wrong head", with wide margin to spare.
STAGE2_COS_THRESHOLD = 0.99

# Stage 1 cosine threshold (ADR §5.2). The HF reference tensors are saved as
# bf16 (capture_hf_reference.py), so a max-abs-error gate is mathematically
# unsatisfiable: bf16 storage ULP alone exceeds 1e-3 at these tensors'
# magnitudes. Measured LAIATH-vs-HF floor is ~0.9973-0.9976 (Q4_K embedding
# dequant noise); 0.995 leaves headroom while staying a meaningful gate.
STAGE1_COS_THRESHOLD = 0.995

# Massive-activation sink channel detection. Some hidden-state channels (e.g.
# channel 3994 on this model, at some layers) carry the overwhelming majority
# of a vector's L2 energy. A full-vector cosine similarity is then dominated
# by that single channel and can read as near-1.0 (e.g. 0.99976) while the
# *other* channels -- where most real numerical bugs actually show up --
# disagree substantially (e.g. 0.98351 excluding the sink, an 8% amplitude
# contraction). Detected per-comparison (not hardcoded to one channel index or
# layer) via an energy-fraction threshold on the last (channel) axis, so it
# generalizes across models/layers where the sink location varies.
SINK_ENERGY_THRESHOLD = 0.5  # a channel carrying > 50% of total L2 energy is a sink


def load_npy(directory, filename):
    path = os.path.join(directory, filename)
    if not os.path.isfile(path):
        return None, path
    return np.load(path), path


def cosine_similarity(a, b):
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def compute_alpha(hf, laiath):
    """Per-comparison magnitude ratio alpha = ||laiath|| / ||hf reference||.

    alpha == 1.0 means matching amplitude; alpha < 1.0 means LAIATH's output
    is contracted relative to the reference (e.g. 0.9188 == an 8% shrink)
    even if direction (cosine) looks fine.
    """
    hf = hf.reshape(-1).astype(np.float64)
    laiath = laiath.reshape(-1).astype(np.float64)
    hf_norm = np.linalg.norm(hf)
    if hf_norm == 0:
        return None
    return float(np.linalg.norm(laiath) / hf_norm)


def _channel_energy_fraction(a):
    """Per-channel L2 energy fraction, treating the last axis as "channel"."""
    a = a.astype(np.float64)
    energy = np.sum(a * a, axis=tuple(range(a.ndim - 1)))
    total = np.sum(energy)
    if total == 0:
        return np.zeros_like(energy)
    return energy / total


def detect_sink_channels(hf, laiath, threshold=SINK_ENERGY_THRESHOLD):
    """Detect massive-activation sink channels for this hf/laiath comparison.

    A channel is flagged if it alone carries more than `threshold` fraction
    of total L2 energy in either the reference or the LAIATH output (last
    axis == channel dim). Detected fresh per call, not hardcoded to a fixed
    index, so it generalizes across models/layers.
    """
    if hf.shape != laiath.shape or hf.ndim < 1:
        return []
    frac_hf = _channel_energy_fraction(hf)
    frac_laiath = _channel_energy_fraction(laiath)
    sinks = set(np.nonzero(frac_hf > threshold)[0].tolist())
    sinks |= set(np.nonzero(frac_laiath > threshold)[0].tolist())
    return sorted(sinks)


def _exclude_channels(a, channels):
    mask = np.ones(a.shape[-1], dtype=bool)
    mask[list(channels)] = False
    return a[..., mask]


def score_vector_pair(hf, laiath):
    """Score one reference/LAIATH vector pair: full-vector cosine, sink-channel
    detection/exclusion, and alpha (magnitude ratio).

    `primary_cos`/`primary_alpha` are the sink-excluded cosine/alpha when a
    sink channel is detected, otherwise the plain full-vector cosine/alpha. A
    massive-activation sink channel can dominate both metrics: it can pull a
    full-vector cosine toward 1.0 while other channels disagree, AND (since
    the sink channel itself is usually well-matched) pull a full-vector alpha
    toward 1.0 while the other channels are contracted/expanded -- so alpha
    must be recomputed on the same sink-excluded vectors as the primary
    cosine to actually surface the amplitude error. The full-vector cosine
    and alpha are always retained as secondary/informational numbers.
    """
    full_cos = cosine_similarity(hf, laiath)
    full_alpha = compute_alpha(hf, laiath)
    sinks = detect_sink_channels(hf, laiath)
    if sinks:
        hf_excl, laiath_excl = _exclude_channels(hf, sinks), _exclude_channels(laiath, sinks)
        excl_cos = cosine_similarity(hf_excl, laiath_excl)
        excl_alpha = compute_alpha(hf_excl, laiath_excl)
    else:
        excl_cos = excl_alpha = None
    return {
        "full_cos": full_cos,
        "excl_cos": excl_cos,
        "sink_channels": sinks,
        "full_alpha": full_alpha,
        "alpha": excl_alpha if excl_alpha is not None else full_alpha,
        "primary_cos": excl_cos if excl_cos is not None else full_cos,
    }


def sink_note(scored):
    """Format a note string reporting alpha and (if present) sink-exclusion
    details for a `score_vector_pair` result. Appended to Row.note."""
    parts = []
    if scored["alpha"] is not None:
        parts.append(f"alpha(||laiath||/||hf||)={scored['alpha']:.4f}")
    if scored["sink_channels"]:
        parts.append(
            f"sink channel(s) {scored['sink_channels']} (>{SINK_ENERGY_THRESHOLD:.0%} energy) excluded "
            f"from primary score: full-vector cos={scored['full_cos']:.5f} alpha={scored['full_alpha']:.4f}, "
            f"sink-excluded cos={scored['excl_cos']:.5f} alpha={scored['alpha']:.4f}"
        )
    return "; ".join(parts)


def gguf_slot_to_hf_head(g, n_qk_heads=N_QK_HEADS, rep=REP):
    """ADR §5.1: GGUF V-head slot g holds HF V-head h = rep*(g mod n_k) + floor(g/n_k)."""
    return rep * (g % n_qk_heads) + (g // n_qk_heads)


class Row:
    def __init__(self, stage, description, metric, value, tolerance, passed, gating=True, note=""):
        self.stage = stage
        self.description = description
        self.metric = metric
        self.value = value
        self.tolerance = tolerance
        self.passed = passed
        self.gating = gating
        self.note = note


def score_stage1(hf_dir, dirs):
    rows = []
    for hf_file, laiath_file, dir_key, label in STAGE1_FILES:
        hf, hf_path = load_npy(hf_dir, hf_file)
        laiath, laiath_path = load_npy(dirs[dir_key], laiath_file)
        if hf is None or laiath is None:
            rows.append(Row(1, label, "cosine_similarity", None, f">= {STAGE1_COS_THRESHOLD}", False,
                             note=f"missing file(s): {hf_path if hf is None else ''} {laiath_path if laiath is None else ''}".strip()))
            continue
        scored = score_vector_pair(hf, laiath)
        sim = scored["primary_cos"]
        rows.append(Row(1, label, "cosine_similarity", sim, f">= {STAGE1_COS_THRESHOLD}", sim >= STAGE1_COS_THRESHOLD,
                         note=sink_note(scored)))
    return rows


def _per_head_scores(hf, laiath, n_heads, permute):
    """hf/laiath are seq-major: [seq_len, n_heads, head_dim]. Index head h as arr[:, h, :]."""
    scores = []
    for g in range(n_heads):
        h = gguf_slot_to_hf_head(g) if permute else g
        scores.append(cosine_similarity(hf[:, h, :], laiath[:, g, :]))
    return scores


def score_stage2(hf_dir, dirs):
    """Per-head binary judgment on raw q_exp/k_exp/v. Arrays are seq-major:
    [seq_len, n_heads, head_dim].

    NOTE on the permutation: the same GGUF-slot<->HF-head formula applies to
    Q, K, AND V, not just V. Derivation: LAIATH's split/expand kernel
    (element_wise.cpp `laiath_qkv_split_expand`) tiles Q/K into slot
    `r*n_qk_heads + head` for `head` in `0..n_qk_heads`, i.e. slot `g` holds
    qk-head `g % n_qk_heads` -- this is the pairing required to line up with
    LAIATH's permuted V storage (verified: `floor(h(g)/rep) == g % n_qk_heads`
    where `h(g)` is the V permutation formula below). HF's capture script
    instead expands Q/K via `torch.repeat_interleave(rep, dim=2)`, so its
    expanded index `j` holds qk-head `floor(j/rep)` -- a DIFFERENT expansion
    order than LAIATH's tiling. An identity mapping (`g == j`) therefore
    compares mismatched qk-heads for most slots; confirmed empirically via a
    synthetic fixture built from each side's actual expansion formula: under
    identity, Q/K per-head cosine scores collapse to ~0.0-0.05 (like a wrong
    permutation), while under the SAME permuted mapping used for V they are
    ~1.0. So Q, K, and V are all scored under the permuted mapping; the
    identity-mapping control row is reported for all three (not just V) so a
    reviewer can see the discrimination directly.
    """
    rows = []
    for hf_file, laiath_file, label in STAGE2_FILES:
        hf, hf_path = load_npy(hf_dir, hf_file)
        laiath, laiath_path = load_npy(dirs["gdn_raw"], laiath_file)
        if hf is None or laiath is None:
            rows.append(Row(2, f"layer-0 GDN raw {label}", "cosine_similarity (per head)",
                             None, ">= 0.99 per head", False,
                             note=f"missing file(s): {hf_path if hf is None else ''} {laiath_path if laiath is None else ''}".strip()))
            continue

        n_heads = laiath.shape[1]

        # Real test: permuted mapping (same formula for q, k, and v).
        real_scores = _per_head_scores(hf, laiath, n_heads, permute=True)
        n_pass_real = sum(1 for s in real_scores if s >= STAGE2_COS_THRESHOLD)
        real_all_pass = n_pass_real == n_heads
        rows.append(Row(
            2, f"layer-0 GDN raw {label} -- PERMUTED mapping (real test)",
            f"per-head cosine sim ({n_pass_real}/{n_heads} heads >= {STAGE2_COS_THRESHOLD})",
            min(real_scores), f">= {STAGE2_COS_THRESHOLD} for every head", real_all_pass,
            note=f"per-head scores: {['%.4f' % s for s in real_scores]}",
        ))

        # Identity mapping (control row -- must NOT also pass, or the
        # permuted "pass" would not be a meaningful discrimination).
        identity_scores = _per_head_scores(hf, laiath, n_heads, permute=False)
        n_pass_identity = sum(1 for s in identity_scores if s >= STAGE2_COS_THRESHOLD)
        identity_all_pass = n_pass_identity == n_heads
        rows.append(Row(
            2, f"layer-0 GDN raw {label} -- IDENTITY mapping (control, non-gating)",
            f"per-head cosine sim ({n_pass_identity}/{n_heads} heads >= {STAGE2_COS_THRESHOLD})",
            min(identity_scores), f"< {STAGE2_COS_THRESHOLD} for at least one head (expected to fail)",
            not identity_all_pass, gating=False,
            note=("WARNING: identity mapping also passes all heads -- the permuted-mapping pass is "
                  "NOT a meaningful discrimination, re-check the permutation formula"
                  if identity_all_pass else
                  f"per-head scores: {['%.4f' % s for s in identity_scores]}"),
        ))
    return rows


def score_cosine_stage(stage, description, hf_dir, laiath_dir, tolerance_val, tolerance_str):
    hf_file, laiath_file = STAGE_FILES[stage]
    hf, hf_path = load_npy(hf_dir, hf_file)
    laiath, laiath_path = load_npy(laiath_dir, laiath_file)
    if hf is None or laiath is None:
        return [Row(stage, description, "cosine_similarity", None, tolerance_str, False,
                     note=f"missing file(s): {hf_path if hf is None else ''} {laiath_path if laiath is None else ''}".strip())]
    scored = score_vector_pair(hf, laiath)
    sim = scored["primary_cos"]
    return [Row(stage, description, "cosine_similarity", sim, tolerance_str, sim >= tolerance_val,
                 note=sink_note(scored))]


def score_stage6(hf_dir, dirs):
    hf_tmpl, laiath_tmpl = STAGE_FILES[6]
    rows = []
    per_layer_scores = {}
    for layer in STAGE6_LAYERS:
        hf_file = hf_tmpl.format(layer=layer)
        laiath_file = laiath_tmpl.format(layer=layer)
        hf, hf_path = load_npy(hf_dir, hf_file)
        laiath, laiath_path = load_npy(dirs["hidden"], laiath_file)
        if hf is None or laiath is None:
            per_layer_scores[layer] = None
            continue
        per_layer_scores[layer] = score_vector_pair(hf, laiath)

    available = {l: s for l, s in per_layer_scores.items() if s is not None}
    if not available:
        return [Row(6, "per-layer hidden states 0..63", "cosine_similarity", None,
                     ">= 0.999 at L0, >= 0.99 cumulative at L63", False,
                     note="no per-layer files found")]

    trend = ", ".join(f"L{l}={s['primary_cos']:.4f}" for l, s in sorted(available.items()))

    l0 = available.get(0)
    if l0 is not None:
        note = f"trend: {trend}"
        extra = sink_note(l0)
        if extra:
            note += f"; {extra}"
        rows.append(Row(6, "per-layer hidden states -- layer 0", "cosine_similarity", l0["primary_cos"],
                         ">= 0.999", l0["primary_cos"] >= 0.999, note=note))
    else:
        rows.append(Row(6, "per-layer hidden states -- layer 0", "cosine_similarity", None,
                         ">= 0.999", False, note="layer 0 file missing"))

    l63 = available.get(63)
    if l63 is not None:
        note = f"trend: {trend}"
        extra = sink_note(l63)
        if extra:
            note += f"; {extra}"
        rows.append(Row(6, "per-layer hidden states -- layer 63 (cumulative)", "cosine_similarity", l63["primary_cos"],
                         ">= 0.99", l63["primary_cos"] >= 0.99, note=note))
    else:
        rows.append(Row(6, "per-layer hidden states -- layer 63 (cumulative)", "cosine_similarity", None,
                         ">= 0.99", False, note="layer 63 file missing"))
    return rows


def score_stage7(hf_dir, dirs):
    hf_file, laiath_file = STAGE_FILES[7]
    hf, hf_path = load_npy(hf_dir, hf_file)
    laiath, laiath_path = load_npy(dirs["hidden"], laiath_file)
    if hf is None or laiath is None:
        return [Row(7, "output_norm + lm_head logits", "top1_agreement", None, "100% over <= 64 tokens",
                     False, note=f"missing file(s): {hf_path if hf is None else ''} {laiath_path if laiath is None else ''}".strip())]
    hf_top1 = np.argmax(hf, axis=-1)  # [seq_len]

    if laiath.ndim == 1:
        # LAIATH's production forward_qwen prefill only computes the LM-head
        # matvec for the last prompt token (prefill.rs "LM head — dequant-
        # matvec on last token only"), so `logits.npy` is [vocab], not
        # [seq_len, vocab]. The ADR's full "all positions" stage 7 check
        # needs a per-position logits capture that doesn't exist yet -- fall
        # back to a last-token-only comparison and say so explicitly.
        laiath_top1_last = int(np.argmax(laiath))
        hf_top1_last = int(hf_top1[-1])
        match = laiath_top1_last == hf_top1_last
        return [Row(7, "output_norm + lm_head logits (last token only -- "
                        "no per-position logits capture exists yet)",
                     "top1_agreement", 1.0 if match else 0.0, "== 1.0 (last token)", match,
                     note="LAIATH logits.npy is last-prompt-token-only ([vocab]); "
                          "full per-position stage 7 needs a new dump point")]

    n = min(len(hf_top1), len(laiath), 64)
    laiath_top1 = np.argmax(laiath[:n], axis=-1)
    agree = np.mean(hf_top1[:n] == laiath_top1)
    return [Row(7, "output_norm + lm_head logits", "top1_agreement", agree, "== 1.0 over <= 64 tokens", agree == 1.0)]


def score_stage8(hf_dir, dirs):
    hf_file, laiath_file = STAGE_FILES[8]
    hf, hf_path = load_npy(hf_dir, hf_file)
    laiath, laiath_path = load_npy(dirs["hidden"], laiath_file)
    if hf is None or laiath is None:
        # This stage's data comes from an actual generation-loop capture, not
        # a single forward pass, so it is non-gating -- but report it as a
        # FAIL (not a fabricated pass) when the capture hasn't been run yet,
        # so a missing capture can't read as a false-positive green row.
        return [Row(8, "E2E greedy generation",
                     "exact_token_match", None, ">= 32 tokens exact match", False, gating=False,
                     note=f"stage 8 files not found -- not yet run: "
                          f"{hf_path if hf is None else ''} {laiath_path if laiath is None else ''}".strip())]
    n = min(len(hf), len(laiath), 32)
    match = np.array_equal(hf[:n], laiath[:n])
    return [Row(8, "E2E greedy generation", "exact_token_match", n if match else 0,
                 ">= 32 tokens exact match", match and n >= 32, gating=False,
                 note="stage 8 is reported but non-gating (generation-run dependent)")]


def run(hf_dir, dirs):
    rows = []
    rows.extend(score_stage1(hf_dir, dirs))
    rows.extend(score_stage2(hf_dir, dirs))
    rows.extend(score_cosine_stage(3, "layer-0 GDN recurrence ssm_out", hf_dir, dirs["hidden"], 0.999, ">= 0.999"))
    rows.extend(score_cosine_stage(4, "layer-0 dense FFN moe_accum", hf_dir, dirs["hidden"], 0.999, ">= 0.999"))
    rows.extend(score_cosine_stage(5, "layer-3 FA pre-o_proj post-gate (coarse aggregate only -- "
                                       "HF's finer q_norm/k_norm/rope/gate sub-captures have no "
                                       "LAIATH counterpart yet)", hf_dir, dirs["fa_gate"], 0.99, ">= 0.99"))
    rows.extend(score_stage6(hf_dir, dirs))
    rows.extend(score_stage7(hf_dir, dirs))
    rows.extend(score_stage8(hf_dir, dirs))
    return rows


def format_value(v):
    if v is None:
        return "N/A"
    if isinstance(v, (float, np.floating)):
        return f"{v:.6f}"
    return str(v)


def print_report(rows):
    headers = ["Stage", "Description", "Metric", "Value", "Tolerance", "Result"]
    table = []
    for r in rows:
        result = "PASS" if r.passed else ("FAIL" if r.gating else "FAIL (non-gating)")
        table.append([str(r.stage), r.description, r.metric, format_value(r.value), r.tolerance, result])

    widths = [max(len(row[i]) for row in ([headers] + table)) for i in range(len(headers))]

    def fmt_row(row):
        return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))

    sep = "-+-".join("-" * w for w in widths)
    print(fmt_row(headers))
    print(sep)
    for row, r in zip(table, rows):
        print(fmt_row(row))
        if r.note:
            print(f"    note: {r.note}")


# Default --hf-dir per --reference-mode, relative to this script's directory.
# realdequant is the gate (see module docstring); bf16 is informational only.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REFERENCE_MODE_DEFAULT_DIR = {
    "realdequant": os.path.join(_SCRIPT_DIR, "reference_data_qwen38_realdequant_fixed"),
    "bf16": os.path.join(_SCRIPT_DIR, "reference_data_qwen38"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference-mode", choices=sorted(_REFERENCE_MODE_DEFAULT_DIR), default="realdequant",
                         help="Which HF reference is the correctness gate. 'realdequant' (default) is "
                              "weight-matched to LAIATH's real Q4_K_M weights and is THE GATE for pass/fail. "
                              "'bf16' is the original unquantized-weight replay -- informational quantization-"
                              "budget comparison only, not a correctness gate (see module docstring).")
    parser.add_argument("--hf-dir", default=None,
                         help="Directory of HF reference .npy dumps. Defaults to the standard "
                              "reference_data_qwen38{,_realdequant_fixed} dir for --reference-mode; override "
                              "to point at a different model's captures.")
    parser.add_argument("--laiath-hidden-dir", required=True,
                         help="LAIATH_DUMP_HIDDEN dir (hidden_after_emb, attn_out_layer_*, "
                              "moe_accum_layer_*, final_norm, logits -- requires LAIATH_DUMP_INTERMEDIATES=1)")
    parser.add_argument("--laiath-attn-norm-dir", required=True,
                         help="LAIATH_DUMP_ATTN_NORM dir (attn_norm_layer_*)")
    parser.add_argument("--laiath-gdn-raw-dir", required=True,
                         help="LAIATH_DUMP_GDN_RAW dir (layer_*_q_exp/k_exp/v)")
    parser.add_argument("--laiath-fa-gate-dir", required=True,
                         help="LAIATH_DUMP_FA_GATE dir (layer_*_fa_post_gate)")
    args = parser.parse_args()

    hf_dir = args.hf_dir or _REFERENCE_MODE_DEFAULT_DIR[args.reference_mode]
    if args.reference_mode == "bf16":
        print("NOTE: --reference-mode bf16 is an INFORMATIONAL quantization-budget comparison "
              "(original unquantized weights vs LAIATH's real Q4_K_M output) -- it necessarily "
              "includes the full Q4_K_M error budget and is NOT the correctness gate. Use the "
              "default 'realdequant' mode to gate real engine correctness.\n")
    print(f"reference-mode={args.reference_mode} hf-dir={hf_dir}\n")

    dirs = {
        "hidden": args.laiath_hidden_dir,
        "attn_norm": args.laiath_attn_norm_dir,
        "gdn_raw": args.laiath_gdn_raw_dir,
        "fa_gate": args.laiath_fa_gate_dir,
    }

    rows = run(hf_dir, dirs)
    print_report(rows)

    gating_failures = [r for r in rows if r.gating and not r.passed]
    if gating_failures:
        print(f"\n{len(gating_failures)} gating stage(s) FAILED.")
        return 1
    print("\nAll gating stages PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
