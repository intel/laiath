# InfLLMv2 Decode Pattern Detection Pipeline

## Overview

The decode path performs incremental sparse pattern detection each token, selecting which KV blocks the sparse SDP kernel should attend to. The pipeline has 7 stages, all running on GPU.

## Pipeline Stages

### 1. Incremental K Pooling

Computes pooled (compressed) representations of K cache blocks for scoring.

**Incremental optimization (batch==1):** If `seq_len == cached_seq_len + 1`, reuse the cached `pooled_k` tensor and only update the last 2 pooled blocks. This avoids re-pooling the entire KV cache each decode step.

**Why 2 blocks:** The pooling kernel uses `KERNEL_SIZE=32` and `STRIDE=16`. A new token at position `seq_len-1` affects the current sparse block and potentially the previous pooled block due to the sliding window boundary. The stride-16 overlap means one new token can change two consecutive pooled outputs.

**Full recompute fallback:** If batch > 1 or seq_len != cached+1 (e.g., after chunked prefill), the entire pooled_k is recomputed from scratch.

### 2. QK GEMM Decode (Thread-Striped)

Computes dot products between the current query token and all pooled K blocks.

**Thread-striping:** `ts` threads are launched per `(batch, kv_head)` pair. Each thread handles blocks at indices `[tid, tid+ts, tid+2*ts, ...]`, scattering its output into the shared `block_scores` buffer. This distributes work evenly across threads regardless of sequence length and avoids atomic contention since each thread writes to non-overlapping locations.

**Output:** `block_scores[batch, nkvh, num_pooled_blocks]` in fp32.

### 3. Softmax Decode (SLM Cooperative)

Normalizes block scores via softmax across all pooled blocks for each (batch, kv_head).

**Implementation details:**
- Uses **SLM (Shared Local Memory) cooperative reduction**, NOT ESIMD intrinsics
- `reqd_sub_group_size(32)`, `WG_SIZE = 16` (16 sub-groups of 32 threads = 512 threads)
- **3-pass algorithm:**
  1. **Max pass:** Each sub-group computes local max, SLM reduction across sub-groups for global max
  2. **Sum pass:** Subtract max, exponentiate, local sum, SLM reduction for global sum
  3. **Normalize pass:** Divide each score by global sum
- Standard ESIMD softmax is unsuitable here because the number of pooled blocks varies at runtime and can be large (>1000 at long context)

### 4. GQA Mean Pooling

Averages softmax scores across `GQA_SIZE = 16` query heads that share each KV head, producing a single importance score per KV head per block.

**Rationale:** Different query heads may disagree on block importance. Mean pooling produces a consensus score, ensuring the selected blocks are broadly useful across all query heads in the GQA group.

**Output:** `kv_block_scores[batch, nkvh, num_pooled_blocks]` in fp32.

### 5. Max Pooling + Init/Local Mask

Applies max pooling to convert pooled-block scores back to sparse-block granularity, then masks out init and local blocks (which are always attended to, not subject to topk selection).

**Shared with prefill path** -- the same kernel handles both decode and prefill max pooling.

**Init/local mask:** The first `init_blocks=2` and last `local_blocks=4` sparse blocks are forced into the attention mask unconditionally. Their scores are set to `-inf` before topk so they don't consume topk slots.

### 6. Top-K Selection

Selects the top `topk=64` sparse blocks by score.

**Shared with prefill path** -- same GPU topk kernel.

**Output:** `topk_output[batch, nkvh, topk]` containing sparse block indices.

### 7. Force Last Block

Ensures the current token's sparse block is always in the topk set. See `force-last-block.md` for full details.

**Dispatch:** `range<2>(batch, nkvh)`, 1 thread per (batch, kv_head) pair.

## Pre-Allocated Buffer Management

All intermediate tensors use a **grow-only** strategy:
- `block_scores`, `kv_block_scores`, `pooled_scores`, `topk_output` are allocated once and grown (reallocated) only when sequence length exceeds current capacity.
- Each step **zeros only the active portion** (up to `num_pooled_blocks` or `num_sparse_blocks`) rather than the full tensor, minimizing memset overhead.

## Timing Breakdown (BMG, batch=1, 75K context)

| Stage | Time |
|---|---|
| K pooling (incremental) | ~0.1 ms |
| QK GEMM decode | ~0.5 ms |
| Softmax decode | ~0.1 ms |
| GQA mean pooling | ~0.05 ms |
| Max pooling + mask | ~0.05 ms |
| Top-K selection | ~0.05 ms |
| Force last block | ~0.01 ms |
| Sparse SDP kernel | ~0.5 ms |
| **Total** | **~1.4 ms** |

The dominant costs are QK GEMM (scoring all pooled blocks) and the sparse SDP kernel itself. Pattern detection overhead (stages 1-7) is roughly equal to the sparse SDP cost, meaning the decode pipeline is ~2x the cost of a single sparse SDP call. At 75K context this is still far cheaper than dense attention (~5ms+).
