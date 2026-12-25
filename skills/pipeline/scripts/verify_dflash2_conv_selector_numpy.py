#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""ADR-009 §12 task 4 — standalone, GPU-free bit-exactness check for the two
new DFlash2 ops (`GroupedDynamicCausalConv`, `CandidateSelector`) against a
pure-numpy re-implementation.

This is the "no GPU, no engine" stage-4/stage-6 gate from ADR-009 §7: it
proves the ALGORITHM (ADR §4.4/§4.5, A16/A18) is understood correctly
*before* anyone writes the Rust host implementation — the numpy functions
here (`grouped_dynamic_convolve_np`, `candidate_selector_select_np`) are the
literal spec the Rust port must match, verified against the real trained
weights + PyTorch reference on synthetic random activations (ADR §7 stage 4:
"host conv vs torch `_grouped_dynamic_convolve` on fixed random [8,5120]").

Only needs the small (~4 GB) DFlash2 DRAFT checkpoint — no target model, no
GPU required (runs fine on CPU; the draft is tiny).

Usage:
    pip install transformers==4.57.3 torch==2.9.0 accelerate safetensors
    PYTHONPATH=/path/to/cloned/z-lab/dflash python verify_dflash2_conv_selector_numpy.py

Environment overrides:
    QWEN38_27B_DFLASH2_PATH   default: /root/models/Qwen3.8-27B-DFlash2
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch


DRAFT_PATH = Path(os.environ.get(
    "QWEN38_27B_DFLASH2_PATH", "/root/models/Qwen3.8-27B-DFlash2",
))

SEED = 0


# ---------------------------------------------------------------------------
# Pure-numpy re-implementations (the "spec" a Rust host port must match)
# ---------------------------------------------------------------------------


def grouped_dynamic_convolve_np(hidden: np.ndarray, dynamic: np.ndarray,
                                 base: np.ndarray, group_size: int) -> np.ndarray:
    """Grouped dynamic convolve (ADR-009 A16).

    hidden:  [T, hidden_size]  f64
    dynamic: [T, kernel_size, groups]  f64  (the per-position, per-group dynamic kernel)
    base:    [kernel_size, hidden_size]  f64  (the static learned kernel for this phase)
    Returns: [T, hidden_size]  f64
    """
    T, hidden_size = hidden.shape
    kernel_size = base.shape[0]
    groups = hidden_size // group_size
    blocks = hidden.reshape(T, groups, group_size)
    # dynamic broadcasts over the group_size channels of its group.
    dyn = dynamic.reshape(T, kernel_size, groups, 1)
    out = np.zeros_like(blocks)
    for offset in range(kernel_size):
        if offset == 0:
            values = blocks
        else:
            values = np.zeros_like(blocks)
            values[offset:] = blocks[:-offset]
        kernel = base[offset].reshape(1, groups, group_size)
        out = out + kernel * values
        out = out + dyn[:, offset] * values
    return out.reshape(T, hidden_size)


def candidate_selector_select_np(hidden: np.ndarray, unary: np.ndarray,
                                  candidates: np.ndarray, anchor_id: int,
                                  hidden_projection_w: np.ndarray,
                                  pred_codebook: np.ndarray,
                                  succ_codebook: np.ndarray) -> np.ndarray:
    """Candidate selector select (greedy path, ADR A18).

    hidden:               [T, hidden_size]  f64  (draft hidden BEFORE hidden_projection)
    unary:                [T, top_k]        f64  (top-k logits per position)
    candidates:           [T, top_k]        int  (top-k token ids per position)
    anchor_id:            scalar int        (the last-accepted real token)
    hidden_projection_w:  [rank, hidden_size] f64  (nn.Linear weight, no bias)
    pred_codebook:        [vocab, rank]      f64  (predecessor_codebook.weight)
    succ_codebook:        [vocab, rank]      f64  (successor_codebook.weight)
    Returns: path [T] int64 — the greedily-chosen token id per position.
    """
    T = hidden.shape[0]
    hp = hidden @ hidden_projection_w.T  # [T, rank]
    predecessor = anchor_id
    path = np.zeros(T, dtype=np.int64)
    for t in range(T):
        pred_vec = pred_codebook[predecessor] * hp[t]        # [rank]
        cand_ids = candidates[t]                              # [top_k]
        succ_mat = succ_codebook[cand_ids]                    # [top_k, rank]
        scores = unary[t] + succ_mat @ pred_vec               # [top_k]
        idx = int(np.argmax(scores))
        predecessor = int(cand_ids[idx])
        path[t] = predecessor
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    try:
        from dflash.model import DFlash2DraftModel, GroupedDynamicCausalConv, CandidateSelector
        from dflash.model import _grouped_dynamic_convolve as ref_convolve
    except ImportError as e:
        print(f"[error] `dflash` package not importable: {e}", file=sys.stderr)
        print("Clone https://github.com/z-lab/dflash and put it on PYTHONPATH.",
              file=sys.stderr)
        return 1

    if not DRAFT_PATH.exists():
        print(f"[error] draft model not found at {DRAFT_PATH}", file=sys.stderr)
        return 1

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print(f"[load] draft config + weights from {DRAFT_PATH} (CPU, small — no GPU needed)")
    draft = DFlash2DraftModel.from_pretrained(str(DRAFT_PATH), torch_dtype=torch.float64)
    draft.eval()

    hidden_size = draft.config.hidden_size
    group_size = int(draft.layers[0].attention_conv.group_size)
    kernel_size = int(draft.layers[0].attention_conv.kernel_size)
    groups = hidden_size // group_size
    rank = int(draft.candidate_selector.hidden_projection.out_features)
    top_k = int(draft.candidate_selector.top_k)
    vocab = draft.config.vocab_size
    T = 8  # matches this checkpoint's block_size

    print(f"[info] hidden_size={hidden_size} group_size={group_size} "
          f"kernel_size={kernel_size} groups={groups} rank={rank} top_k={top_k}")

    all_pass = True

    # -----------------------------------------------------------------------
    # Stage 4: GroupedDynamicCausalConv, fixed random [T, hidden_size], f64
    # -----------------------------------------------------------------------
    print("\n=== stage 4: GroupedDynamicCausalConv (host numpy vs torch reference) ===")

    conv: GroupedDynamicCausalConv = draft.layers[0].attention_conv
    hidden_t = torch.randn(1, T, hidden_size, dtype=torch.float64)

    with torch.inference_mode():
        prep_out_ref, dyn_tail_ref = conv.prepare(hidden_t)
        # finish() consumes a DIFFERENT tensor (the sub-layer's output) plus
        # the stashed dynamic tail from prepare() — simulate with another
        # random tensor of the same shape, exactly like a real o_proj output.
        subout_t = torch.randn(1, T, hidden_size, dtype=torch.float64)
        finish_out_ref = conv.finish(subout_t, dyn_tail_ref)

    base_kernel_np = conv.base_kernel.detach().double().numpy()  # [2, kernel_size, hidden]
    kernel_proj_w_np = conv.kernel_projection.weight.detach().double().numpy()  # [2*ks*groups, hidden]

    hidden_np = hidden_t[0].numpy()
    dynamic_full_np = hidden_np @ kernel_proj_w_np.T  # [T, 2*kernel_size*groups]
    dynamic_full_np = dynamic_full_np.reshape(T, 2, kernel_size, groups)
    dyn_prepare_np = dynamic_full_np[:, 0]  # phase 0 -> used immediately by prepare's own conv
    dyn_tail_np = dynamic_full_np[:, 1]     # phase 1 -> stashed, consumed by finish()

    prep_out_np = grouped_dynamic_convolve_np(
        hidden_np, dyn_prepare_np, base_kernel_np[0], group_size)

    prep_ref_np = prep_out_ref[0].numpy()
    prep_max_err = float(np.abs(prep_out_np - prep_ref_np).max())
    print(f"  prepare(): max_abs_err = {prep_max_err:.3e} "
          f"({'PASS' if prep_max_err < 1e-9 else 'FAIL'})")
    all_pass &= prep_max_err < 1e-9

    dyn_tail_max_err = float(np.abs(dyn_tail_np - dyn_tail_ref[0].numpy()).max())
    print(f"  prepare() dynamic tail: max_abs_err = {dyn_tail_max_err:.3e} "
          f"({'PASS' if dyn_tail_max_err < 1e-9 else 'FAIL'})")
    all_pass &= dyn_tail_max_err < 1e-9

    subout_np = subout_t[0].numpy()
    finish_out_np = grouped_dynamic_convolve_np(
        subout_np, dyn_tail_np, base_kernel_np[1], group_size)
    finish_ref_np = finish_out_ref[0].numpy()
    finish_max_err = float(np.abs(finish_out_np - finish_ref_np).max())
    print(f"  finish():  max_abs_err = {finish_max_err:.3e} "
          f"({'PASS' if finish_max_err < 1e-9 else 'FAIL'})")
    all_pass &= finish_max_err < 1e-9

    # -----------------------------------------------------------------------
    # Stage 6: CandidateSelector, fixed random hidden/logits, greedy
    # -----------------------------------------------------------------------
    print("\n=== stage 6: CandidateSelector (host numpy vs torch reference) ===")

    Tsel = 7  # block_size - 1
    hidden_sel_t = torch.randn(1, Tsel, hidden_size, dtype=torch.float64)
    logits_t = torch.randn(1, Tsel, vocab, dtype=torch.float64)
    anchor_id = int(torch.randint(0, vocab, (1,)).item())
    anchor_t = torch.tensor([anchor_id], dtype=torch.long)

    with torch.inference_mode():
        path_ref, candidates_ref, _ = draft.candidate_selector.select(
            hidden_sel_t, logits_t, anchor_t, 0.0)

    unary_t, candidates_t = torch.topk(logits_t, top_k, dim=-1, sorted=False)
    hidden_proj_w_np = draft.candidate_selector.hidden_projection.weight.detach().double().numpy()
    pred_cb_np = draft.candidate_selector.predecessor_codebook.weight.detach().double().numpy()
    succ_cb_np = draft.candidate_selector.successor_codebook.weight.detach().double().numpy()

    path_np = candidate_selector_select_np(
        hidden_sel_t[0].numpy(), unary_t[0].numpy(), candidates_t[0].numpy(),
        anchor_id, hidden_proj_w_np, pred_cb_np, succ_cb_np,
    )
    path_ref_np = path_ref[0].numpy()

    match = bool((path_np == path_ref_np).all())
    print(f"  path: numpy={path_np.tolist()}")
    print(f"        torch={path_ref_np.tolist()}")
    print(f"  {'PASS' if match else 'FAIL'} — all {Tsel} chosen token ids identical")
    all_pass &= match

    # Also verify the top-k harvesting (unary/candidates) matches, since the
    # ADR's §4.5 design assumes this can be done via a plain top-k op with
    # host-side tie-break behavior matching torch's (sorted=False).
    cand_match = bool((candidates_t[0].numpy() == candidates_ref[0].numpy()).all())
    print(f"  top-k candidates self-consistency: {'PASS' if cand_match else 'FAIL'}")
    all_pass &= cand_match

    print(f"\n{'=' * 60}")
    print(f"OVERALL: {'PASS' if all_pass else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
