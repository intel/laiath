# Force Last Block: Root Cause Analysis and GPU-Side Fix

## The Bug

At long context (>8K tokens), decode produces garbled output. The model cannot see its most recent tokens, causing incoherent generation that worsens with sequence length.

**Symptom pattern:**
- Short sequences (<8K): fine (dense path used, no sparse selection)
- Medium sequences (8K-16K): intermittent garbling (last block sometimes makes topk, sometimes not)
- Long sequences (>32K): always garbled (last block almost never makes topk naturally)

## Root Cause

The topk selection operates on **pooled block scores**, not raw sparse block scores. K pooling uses `KERNEL_SIZE=32` and `STRIDE=16`, which does not fully cover the tail of the KV cache.

The current decode token's sparse block index is `(seq_len - 1) / 64`. The pooled representation of this block is weak because:

1. The pooling window averages the block's K vectors with **padding** (unfilled positions beyond seq_len)
2. A partially-filled block produces a diluted pooled vector that scores low against the query
3. The topk=64 selection picks 64 blocks with highest scores, and the diluted last block loses to fully-populated earlier blocks

**Concrete example:**
- `seq_len = 8193`
- `last_sparse_block = (8193 - 1) / 64 = 128`
- Sparse block 128 contains only 1 token (position 8192), but is pooled with 63 empty positions
- Its pooled score is suppressed, does not appear in top-64
- The model's decode attention misses tokens 8128-8192 entirely

## The Fix: GPU-Side `force_last_block` Kernel

A lightweight GPU kernel that runs after topk selection to guarantee the last sparse block is present in the topk set.

**Algorithm:**
1. Compute `last_blk = (seq_len - 1) / 64`
2. Load all 64 topk entries: 2 SIMD loads of 32 `int32` values each
3. Check presence via `simd_mask` comparison: `mask = (topk_vec == last_blk)`
4. If `last_blk` not found in any of the 64 entries, replace `topk[63]` (lowest-scoring entry) with `last_blk`

**Dispatch:** `range<2>(batch, nkvh)` -- 1 thread per (batch, kv_head) pair. Minimal overhead.

## Why Not Other Approaches

| Approach | Problem |
|---|---|
| **Bias the pooling score** | Arbitrary bias magnitude; too small = still misses at very long context, too large = wastes topk slots on unimportant blocks |
| **Add to init_mask** | Wrong address space; init_mask is for the first N blocks (fixed positions), not a dynamic per-step block |
| **Python post-processing** | Requires GPU-to-CPU sync to read topk results, modify, and write back. Adds ~1ms latency per decode step -- unacceptable for decode-bound workloads |
| **GPU-side force (chosen)** | Clean O(1) kernel, no CPU-GPU sync, deterministic, trivial to verify |

## ULT Coverage

`test_esimd_sdp_sparse.py` includes the `gen_mask_partial_last` test case:
- Constructs a scenario where the last sparse block would not naturally appear in topk
- Verifies that after `force_last_block`, the block is present in the topk output
- Validates that sparse SDP with the corrected mask produces correct attention output matching dense reference

This test directly reproduces the bug condition and confirms the fix.
