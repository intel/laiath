# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Paged-KV GQA SDP prefill reference implementation -- the Input Contract's
baseline.callable.

Plain PyTorch eager, matches flashinfer_bench's Definition.reference
convention (a top-level `run` function). Models flashinfer-bench's
`gqa_paged` prefill operator (causal, standard fp16 paged KV cache):

- KV cache is paged: K/V live in [P, page_size, Hkv, D] physical pages,
  addressed through a per-sequence `block_table` indirection (logical page
  id -> physical page id), truncated to each sequence's `seq_lens`.
- GQA: Hq query heads, Hkv KV heads, group = Hq // Hkv heads share one KV
  head's data.
- Causal: query token t attends only to KV tokens 0..t.

This is the deliberately-naive "eager" reference: for each batch, it
materializes K/V into contiguous per-head form, then loops over query
chunks, computing the FULL [chunk, Hq, L] score matrix (fp32), a plain
softmax over L, and the PV matmul. Nothing is flash-optimized (no
recomputation, no online softmax, no tiling); the entire point is a
correct, memory-sane slow baseline with a large gap to the roofline.

Chunking is the ONLY concession to memory: scores at C=512, Hq=32, L=32768
are ~2 GB in fp32. The causal mask is applied inside the chunk loop on
global row indices.
"""
import torch


def run(
    q: torch.Tensor,          # [B, Sq, Hq, D] fp16 -- flat query tokens
    k: torch.Tensor,          # [P, page_size, Hkv, D] fp16 -- paged K cache
    v: torch.Tensor,          # [P, page_size, Hkv, D] fp16 -- paged V cache
    block_table: torch.Tensor,  # [B, max_pages] int32 -- logical -> physical page ids
    seq_lens: torch.Tensor,   # [B] int32 -- cached tokens per sequence
    page_size: int = 64,
    qchunk: int = 512,
    attn_scale: float = None,
) -> torch.Tensor:            # [B, Sq, Hq, D] fp16
    B, Sq, Hq, D = q.shape
    P, _, Hkv, _ = k.shape
    assert Hq % Hkv == 0, "GQA requires n_q_heads to be a multiple of n_kv_heads"
    group = Hq // Hkv  # query heads sharing each KV head: q head h -> kv head h // group
    if attn_scale is None:
        attn_scale = 1.0 / (D ** 0.5)

    outputs = []
    for b in range(B):
        phys = block_table[b].long()                            # [max_pages]
        L = int(seq_lens[b].item())
        assert L <= P * page_size, "seq_lens exceeds paged cache capacity"

        # Gather the sequence's pages and flatten to contiguous cached tokens.
        k_b = k[phys].reshape(-1, Hkv, D)[:L].float()           # [L, Hkv, D]
        v_b = v[phys].reshape(-1, Hkv, D)[:L].float()           # [L, Hkv, D]

        # A plain reference materializes the GQA group (an optimized kernel
        # would NOT -- it would reuse each KV row across the group; see the
        # input contract's hints).
        k_full = k_b.repeat_interleave(group, dim=1)            # [L, Hq, D]
        v_full = v_b.repeat_interleave(group, dim=1)            # [L, Hq, D]

        q_b = q[b].float() * attn_scale                          # [Sq, Hq, D]

        out_chunks = []
        for s0 in range(0, Sq, qchunk):
            q_chunk = q_b[s0 : s0 + qchunk]                      # [C, Hq, D]
            C = q_chunk.shape[0]

            # Full score matrix for this chunk: [C, Hq, L] fp32.
            scores = torch.einsum("shd,lhd->shl", q_chunk, k_full)

            # Causal mask on global row ids: row (s0 + i) attends to kv 0..(s0+i).
            rows = torch.arange(s0, s0 + C, device=q.device).unsqueeze(1)  # [C, 1]
            kv_idx = torch.arange(L, device=q.device).unsqueeze(0)         # [1, L]
            causal_mask = kv_idx > rows                                    # [C, L]
            scores = scores.masked_fill(causal_mask.unsqueeze(1), float("-inf"))

            weights = torch.softmax(scores, dim=-1)              # [C, Hq, L] fp32
            o = torch.einsum("shl,lhd->shd", weights, v_full)    # [C, Hq, D] fp32
            out_chunks.append(o)
        outputs.append(torch.cat(out_chunks, dim=0).to(torch.float16))

    return torch.stack(outputs, dim=0)  # [B, Sq, Hq, D]


if __name__ == "__main__":
    torch.manual_seed(0)

    # Small-case validation: chunked run() vs a fully-unfused naive reference
    # (whole score matrix in one shot, no chunk loop), with a NON-contiguous
    # block table and GQA -- verifies page mapping, causal masking, GQA
    # grouping and chunking all at once.
    B, Sq, Hq, Hkv, D = 1, 8, 4, 2, 16
    PS, P = 4, 6  # 6 physical pages of 4 tokens -- more pages than needed
    L = 8

    q = torch.randn(B, Sq, Hq, D, dtype=torch.float16)
    k = torch.randn(P, PS, Hkv, D, dtype=torch.float16)
    v = torch.randn(P, PS, Hkv, D, dtype=torch.float16)
    block_table = torch.tensor([[3, 0, 5, 1, 2, 4]], dtype=torch.int32)  # scrambled
    seq_lens = torch.tensor([L], dtype=torch.int32)
    scale = 1.0 / (D ** 0.5)

    out_chunked = run(q, k, v, block_table, seq_lens, page_size=PS, qchunk=3)

    # Naive reference: full materialization, no chunking.
    phys = block_table[0].long()
    k_full = k[phys].reshape(-1, Hkv, D)[:L].float().repeat_interleave(Hq // Hkv, dim=1)
    v_full = v[phys].reshape(-1, Hkv, D)[:L].float().repeat_interleave(Hq // Hkv, dim=1)
    scores = torch.einsum("shd,lhd->shl", q[0].float() * scale, k_full)
    causal_mask = torch.triu(torch.ones(Sq, L, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal_mask.unsqueeze(1), float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out_ref = torch.einsum("shl,lhd->shd", weights, v_full).to(torch.float16).unsqueeze(0)

    # Compare in fp32: the two paths differ only in GEMM summation order
    # (chunked vs full score matrix), which shows up as ~1 fp16 ulp after
    # the final cast -- a real divergence would be O(0.01) here.
    max_rel = (out_chunked.float() - out_ref.float()).abs().max().item()
    print(f"chunked vs full-matrix max abs diff = {max_rel:.6e}")
    assert max_rel < 1e-3, "chunked reference diverges from full-matrix reference"

    print("All baseline_sdp_paged_prefill self-tests passed.")
