# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Reference implementation of the qsa_sparse_sdp_prefill pilot kernel.

Sparse SDP over per-query TOKEN selections (Qwen3.8-Flash-Next QSA shape):
each query row attends to NB 4-token blocks (block_indices gives each block's
first token position; rows are sorted ascending, deduped, and causally valid
by construction -- see gen_pilot_data.py). KV is NOT paged: K/V are plain
contiguous [SKV, HKV, D] tensors.

This eager implementation is the functional ground truth AND the perf
baseline the workflow's benchmark_agent reproduces. It is deliberately
straightforward (chunked gather + matmul softmax attention per kv-head
group) BUT memory-lean: query-chunked so the gathered [chunk, T, D]
intermediate stays ~256 MB fp32, never the full-batch ~8.6 GB a naive
one-shot gather would materialize.
"""
import torch

BLOCK = 4
QUERY_CHUNK = 128  # queries per gather/matmul chunk (bounds the intermediate)


def run(q, k, v, block_indices, block_size: int = BLOCK, query_chunk: int = QUERY_CHUNK):
    """q [SQ, HQ, D] bf16; k/v [SKV, HKV, D] bf16;
    block_indices [SQ, NB] int32 (token start of each block_size-token block).

    Returns out [SQ, HQ, D] bf16.
    """
    SQ, HQ, D = q.shape
    HKV = k.shape[1]
    group = HQ // HKV
    scale = 1.0 / (D ** 0.5)

    tokens = block_indices.to(torch.int64).unsqueeze(-1) + torch.arange(
        block_size, device=q.device, dtype=torch.int64
    )                                                     # [SQ, NB, block_size]

    out = torch.empty_like(q)
    for c0 in range(0, SQ, query_chunk):
        c1 = min(SQ, c0 + query_chunk)
        tk = tokens[c0:c1].reshape(c1 - c0, -1)           # [C, T] ascending
        for g in range(HKV):
            qg = q[c0:c1, g * group:(g + 1) * group].float()   # [C, G, D]
            kg = k[:, g, :]
            vg = v[:, g, :]
            ks = kg[tk].float()                            # [C, T, D] chunked
            vs = vg[tk].float()
            scores = torch.baddbmm(
                torch.empty(1, 1, 1, device=q.device, dtype=torch.float32),
                qg, ks.transpose(1, 2), alpha=scale)       # [C, G, T]
            probs = torch.softmax(scores, dim=-1)
            og = torch.bmm(probs, vs)                      # [C, G, D]
            out[c0:c1, g * group:(g + 1) * group, :] = og.to(q.dtype)
    return out
