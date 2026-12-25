---
name: infllmv2-decode-sparse-sdp
description: >
  InfLLMv2 decode block-sparse paged SDP kernel for Intel Xe2/Xe3 GPUs.
  Covers the mask-directed sparse decode phase1 kernel that reads only selected
  KV blocks from paged cache, the dense phase2 reduction, and the force-last-block
  integration. Use this skill when implementing, optimizing, or debugging sparse
  decode attention with paged KV cache.
  Trigger for: "sparse decode SDP", "mask-directed decode", "decode phase1 sparse",
  "sdp_paged_decode_sparse", "sparse decode paged". Depends on infllmv2-gpu-hw-info.
---

# InfLLMv2 Decode Block-Sparse Paged SDP (Xe2/Xe3 ESIMD)

Sparse decode SDP processes only the KV blocks selected by pattern detection's topk output.
Instead of scanning all KV blocks sequentially, reads blocks via the sparse mask.

## Kernel: Sparse Decode Phase1

```cpp
template<int HD, int SP_BLK, int NSB, int CHUNK, int QHT, bool IS_BF16>
sdp_paged_decode_sparse_phase1(
    query, kv_cache, output, block_table, seq_lens,
    sparse_mask, num_heads, num_kv_heads, ...);
```

**Template parameters:**
| Param | Typical | Description |
|-------|---------|-------------|
| `HD` | 128 | Head dimension |
| `SP_BLK` | 64 | Tokens per sparse block |
| `NSB` | 64 | Number of sparse blocks (topk) |
| `CHUNK` | 256 | Tokens processed per WG pass |
| `QHT` | 4 | Q heads per thread |
| `IS_BF16` | true/false | KV cache dtype |

**Dispatch:**
- 1 thread per (batch_elem, kv_head) pair
- Thread processes all `NSB` sparse blocks for its assigned KV head
- Each thread handles `QHT` Q heads (GQA: `group_size / QHT` iterations)

**Algorithm:**
1. Load Q vectors for `QHT` heads
2. For each sparse block in mask (`sparse_mask[batch, kvh, i]`):
   - Translate sparse block index → paged physical address via block_table
   - Load K tile (64 tokens x HD) from paged KV cache
   - Compute QK scores via dot product
   - Online softmax: update running max, rescale old accumulator
   - Load V tile (64 tokens x HD)
   - Accumulate weighted V
3. Normalize: `output = accumulated_V / sum_exp`
4. Write output for `QHT` heads

**Key difference from dense decode:** The loop iterates over `sparse_mask[0..NSB-1]`
instead of sequential `0..num_pages-1`. This means:
- Non-sequential memory access (scattered pages)
- Fewer total blocks (64 vs hundreds/thousands)
- Same online softmax logic

## Integration with Phase2

For batch>1 or multi-phase decode, the sparse decode output feeds into the standard
phase2 reduction kernel (`sdp_paged_decode_opt_phase2` from `sdp_paged.h`):

```
Phase1 (per-chunk): QK dot + softmax + V accum → scratch buffers
Phase2 (reduction): merge across chunks → final output
```

For batch=1 with NSB=64 (4096 tokens), typically completes in a single phase1 pass
(CHUNK=256 → 16 iterations over 64 blocks of 64 tokens).

## Performance

| Batch | KV Len | Sparse Blocks | GB/s | BW% (450 GB/s peak) |
|-------|--------|---------------|------|---------------------|
| 1 | 8K | 64 | ~94 | 21% |
| 1 | 16K | 64 | ~94 | 21% |
| 8 | 8K | 64 | ~200 | 44% |

**Note:** Sparse decode reads the same amount of KV data regardless of total kv_len
(always `NSB * SP_BLK * HD * 2 bytes` for K+V). The bottleneck shifts from bandwidth
to launch overhead for small batches.

Compared to dense decode at same kv_len:
- Dense 8K: ~277 GB/s (sequential access, better cache behavior)
- Sparse 8K: ~94 GB/s (scattered access, but constant with kv_len)
- **Crossover**: Sparse wins when `NSB * SP_BLK < kv_len` (typically at >8K)

## Pitfalls

1. **Force-last-block must run BEFORE sparse decode**: The topk mask from pattern detection
   may not contain the block with the current token. Without `force_last_block`, the model
   cannot see its own most recent context and produces garbage.

2. **sparse_mask_cnt is unused for decode**: Decode always uses all `NSB` blocks (the mask
   is fully populated by topk). The `mask_cnt` tensor passed to the kernel is a dummy.

3. **BF16↔FP16 conversion in kernel**: When `IS_BF16=true`, KV data loaded as `unsigned short`
   is converted via bit-shift: `u32 = u16 << 16; float = bitcast(u32); fp16 = float`.

4. **Scattered memory access**: Sparse blocks are non-sequential physical pages. L3 cache
   helps but can't achieve the sequential-access bandwidth of dense decode.

## Assets

| File | Purpose |
|------|---------|
| `assets/sdp_paged_sparse.h` | Sparse decode phase1 + sparse prefill kernel |
| `assets/test_esimd_sdp_sparse.py` | ULT correctness + perf benchmarks |

## References

| File | Purpose |
|------|---------|
| `references/sparse-vs-dense-decode.md` | Performance comparison and crossover analysis |

## Related Skills

| Skill | When to use |
|-------|-------------|
| `infllmv2-prefill-sparse-sdp` | Prefill-phase sparse SDP |
| `infllmv2-decode-pattern` | Pattern detection producing the sparse mask |
| `sdp-kernels` | Dense decode kernels (fallback path) |
| `infllmv2-vllm-integration` | Backend orchestration |
