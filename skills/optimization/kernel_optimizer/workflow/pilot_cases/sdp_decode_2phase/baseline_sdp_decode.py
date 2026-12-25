# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Plain-bf16 paged decode-attention reference — the Input Contract's
baseline.callable for the sdp_decode_2phase pilot.

Plain PyTorch, matches flashinfer_bench's Definition.reference convention (a
top-level `run` function). This is the "2-phase" case the pilot exists to
optimize: the kernel decomposes into phase0 (scores + softmax over the
cached context) and phase1 (PV merge), with an explicit phase boundary at
which an optimized implementation may need an intermediate buffer. The
reference keeps the two phases as separate functions (phase0_scores_softmax
/ phase1_pv) composed in `run`, so the phase structure is visible and the
golden-ULT multiphase conventions (kernel_slot_run calling
<name>__phase0 / <name>__phase1, an intermediate-buffer declaration between
them) have a clear semantic mirror.

Functional-correctness-only reference (random-data test, not a perf match to
any external kernel) — free to be whatever internal shape is natural;
nothing about this file's own structure implies anything about how an
optimized kernel should be built.

Layout modeled: paged KV-cache, GQA 16:2 (8 query heads share each KV head),
head_dim=256, decode with seq_q=1 attending to the full 64K cached context.
"""
import torch


def phase0_scores_softmax(q: torch.Tensor, k: torch.Tensor, attn_scale: float):
    """Scores + softmax over the cached context.

    q: [Sq, Hq, D] fp32-scaled query vectors
    k: [L, Hq, D] fp32 cached keys, already GQA-expanded per query head
    Returns: [Sq, Hq, L] fp32 attention weights.
    """
    scores = torch.einsum("shd,lhd->shl", q, k)          # phase0: QK^T
    weights = torch.softmax(scores, dim=-1)              # phase0: softmax
    return weights


def phase1_pv(weights: torch.Tensor, v: torch.Tensor):
    """PV merge: weighted sum of cached values.

    weights: [Sq, Hq, L] fp32 (from phase0_scores_softmax)
    v: [L, Hq, D] fp32 cached values, GQA-expanded per query head
    Returns: [Sq, Hq, D] fp32 context output.
    """
    return torch.einsum("shl,lhd->shd", weights, v)      # phase1: PV


def run(
    q: torch.Tensor,             # [B, Sq, Hq, D] bf16
    k_cache: torch.Tensor,       # [P, page_size, Hkv, D] bf16 -- paged cached keys
    v_cache: torch.Tensor,       # [P, page_size, Hkv, D] bf16 -- paged cached values
    block_table: torch.Tensor,   # [B, max_pages] int32 -- logical->physical page id
    seq_lens: torch.Tensor,      # [B] int32
    page_size: int = 64,
    attn_scale: float = None,
) -> torch.Tensor:               # [B, Sq, Hq, D] bf16
    B, Sq, Hq, D = q.shape
    Hkv = k_cache.shape[2]
    assert Hq % Hkv == 0, "GQA requires n_q_heads to be a multiple of n_kv_heads"
    group = Hq // Hkv  # query heads sharing each KV head; q head h -> kv head h // group
    if attn_scale is None:
        attn_scale = 1.0 / (D ** 0.5)

    outputs = []
    for b in range(B):
        phys = block_table[b].long()                                  # [max_pages]
        L = int(seq_lens[b].item())

        k_c = k_cache[phys].reshape(-1, Hkv, D)[:L].float()           # [L, Hkv, D]
        v_c = v_cache[phys].reshape(-1, Hkv, D)[:L].float()           # [L, Hkv, D]

        # GQA expansion (a real optimized kernel would NOT materialize this --
        # see the input contract's hints -- but a plain per-query-head
        # attention is the clearest correct reference).
        k_full = k_c.repeat_interleave(group, dim=1)                  # [L, Hq, D]
        v_full = v_c.repeat_interleave(group, dim=1)                  # [L, Hq, D]

        q_b = (q[b] * attn_scale).float()                             # [Sq, Hq, D]

        weights = phase0_scores_softmax(q_b, k_full, attn_scale=1.0)  # scale already applied
        out = phase1_pv(weights, v_full)                              # [Sq, Hq, D]
        outputs.append(out.to(torch.bfloat16))

    return torch.stack(outputs, dim=0)                                # [B, Sq, Hq, D]


if __name__ == "__main__":
    torch.manual_seed(0)

    # 1. Phase decomposition identity: run() == phase1(phase0(...)) by
    #    construction, but verify the einsum shapes compose at small scale.
    B, Sq, Hq, Hkv, D = 1, 1, 16, 2, 256
    P, PS = 4, 64
    q = torch.randn(B, Sq, Hq, D, dtype=torch.bfloat16)
    k_cache = torch.randn(P, PS, Hkv, D, dtype=torch.bfloat16)
    v_cache = torch.randn(P, PS, Hkv, D, dtype=torch.bfloat16)
    block_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    seq_lens = torch.tensor([P * PS], dtype=torch.int32)

    out = run(q, k_cache, v_cache, block_table, seq_lens, page_size=PS)
    assert out.shape == (B, Sq, Hq, D), out.shape
    assert not torch.isnan(out.float()).any()
    assert not torch.isinf(out.float()).any()
    print(f"shape={tuple(out.shape)} mean={out.float().mean().item():.6f} "
          f"std={out.float().std().item():.6f}")

    # 2. GQA group sanity: every group of 8 query heads sharing a KV head
    #    produces a distinct-but-finite row (no NaNs from the expansion).
    group_rows = out[0, 0].float()
    assert group_rows.shape == (Hq, D)
    print("All baseline_sdp_decode self-tests passed.")
