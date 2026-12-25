---
name: infllmv2-prefill-sparse-sdp
description: >
  InfLLMv2 prefill block-sparse paged SDP kernels for Intel Xe2/Xe3 GPUs.
  Covers the fast GQA-grouped sparse prefill kernel (16x less memory traffic),
  the mask conversion kernel (per-token to per-q-block union), and the original
  per-Q-head sparse prefill kernel. Uses 2D surface loads, DPAS, paged KV addressing,
  and online softmax. Use this skill when implementing, optimizing, or debugging
  sparse prefill attention with paged KV cache.
  Trigger for: "sparse prefill SDP", "GQA sparse prefill", "mask convert",
  "union mask", "paged sparse prefill", "sdp_paged_sparse_gqa".
  Depends on infllmv2-gpu-hw-info for hardware constraints.
---

# InfLLMv2 Prefill Block-Sparse Paged SDP (Xe2/Xe3 ESIMD)

Sparse prefill SDP processes only the KV blocks selected by pattern detection,
reducing computation from O(q_len * kv_len) to O(q_len * topk * sparse_block).

## Two Kernel Variants

### 1. Fast GQA-Grouped Kernel (Primary — `sdp_paged_sparse_gqa.h`)

```cpp
template<bool IS_CAUSAL, bool IS_BF16>
flashAttnSparseMha128GQA_paged(
    query, kv_cache, output, block_table, seq_lens,
    sparse_mask, sparse_mask_cnt, ...);
```

- **16x less memory traffic** vs per-Q-head kernel (loads KV once for all GQA heads)
- Dispatch: `nd_range<2>({groupH, groupV*16}, {1, 16})`
  - `groupH = (qlen+15)/16`, `groupV = num_kv_heads`
  - 16 threads per WG, each handles 1 Q position x all GQA heads
- Per-thread: loads Q for one position, processes all sparse blocks
- Online softmax: running max + sum_exp, normalize at end

**Processing loop (per sparse block chunk of 64):**
1. Load 64 mask entries from `sparse_mask[kvh, qb, chunk*64..chunk*64+63]`
2. For each KV block in chunk:
   - Compute Y_base via `get_Y_base(kv_blk_id)` (paged addressing)
   - Load K tile (2D surface, 16x16 VNNI format)
   - Q@K via DPAS → scores
   - Apply causal/boundary mask
   - Update running max, rescale old sum, accumulate exp(score - new_max)
   - Load V tile (2D surface, 16x16)
   - Convert V to SLM via scatter (VNNI format for DPAS)
   - Attn@V via DPAS → accumulate output
3. Normalize output: `output / sum_exp` (per-lane, zero-protected)
4. Write output via scatter across GQA heads

### 2. Original Per-Q-Head Kernel (Legacy — `sdp_paged_sparse.h`)

```cpp
template<bool IS_CAUSAL, bool IS_BF16>
sdp_paged_prefill_sparse_dpas_128(
    query, kv_cache, output, block_table, ...);
```

- Dispatch: per Q-head group (16 Q positions, 1 KV head)
- Loads KV once per head group, reuses across 16 Q positions
- Higher memory traffic for GQA (loads KV `group_size` times)
- Kept for reference/debugging

## Mask Conversion (`mask_convert.h`)

Before sparse prefill, per-token masks must be merged into per-Q-block union masks:

```
Input:  topk [nkvh, qlen, 64]       — 64 KV block indices per Q position
Output: union_mask [nkvh, q_blocks, 1024]  — up to 1024 unique blocks per 16-Q block
        union_cnt [nkvh, q_blocks]          — actual count per Q block
```

**Algorithm:**
1. Each thread handles one (kv_head, q_block) pair
2. Allocate SLM bitmap (up to 32768 bits = 4KB) indexed by KV block value
3. For each of 16 Q positions: load 64 indices, set bits in bitmap
4. Scan bitmap: extract set bit positions → sorted unique indices
5. Write sorted indices + count

**Key insight:** Bitmap is sized by `total_kv_blocks` (index range), not by union count.
At 128K context with block=64: 2048 KV blocks → 64 bitmap words → 256 bytes.

## Paged KV Cache Addressing

```cpp
auto get_Y_base = [&](uint32_t kv_blk_id) -> uint32_t {
    int logical_tok = (int)(kv_blk_id * 64);
    int pg_idx      = logical_tok / block_size;
    int pg_off      = logical_tok % block_size;
    int phys_pg     = block_table_ptr[pg_idx];
    return (uint32_t)(phys_pg << phys_block_shift) + (uint32_t)pg_off;
};
```

One block_table lookup per 64-token sparse block — negligible overhead.

## 2D Surface Setup

```cpp
// Surface width = row_stride_bytes - 1 (for K/V across kv_heads * head_dim)
uint32_t kv_surf_w = (uint32_t)(num_kv_heads * head_dim * sizeof(fp16)) - 1;
uint32_t kv_surf_h = 0x3FFFFF;  // safe upper bound (pages are scattered)

// K surface: VNNI transposed load (uint32_t, K/2 x N)
config_2d_mem_access<uint32_t, 8, 16, 1> payloadK(
    kv_cache_ptr, kv_surf_w, kv_surf_h, kv_surf_w, kCoordX, Y_base);

// V surface: direct load (fp16, 16 x 16)
config_2d_mem_access<fp16, 16, 16, 2> payloadV(
    kv_cache_ptr + kv_stride_split, kv_surf_w, kv_surf_h, kv_surf_w, vCoordX, Y_base);
```

## Performance

| Config | TFLOPS | Notes |
|--------|--------|-------|
| q=4096, kv=16K, 64 blocks (bf16) | ~25 | Scattered mask |
| q=4096, kv=16K, 128 blocks (bf16) | ~30 | More blocks = better cache |
| q=8192, kv=128K, 64 blocks (bf16) | ~28 | Long context |

Peak dense SDP comparison: ~84 TFLOPS. Sparse is lower due to scattered memory access
(non-sequential KV blocks) and mask overhead.

## Pitfalls

1. **Per-lane normalization**: The GQA kernel normalizes each Q-head lane independently.
   A zero divisor (no attended tokens) must be protected: `out / max(sum, eps)`.

2. **kvSeqLen boundary in last block**: The last sparse block may extend beyond the actual
   sequence length. Must mask out invalid tokens within the block.

3. **Mask count > 1024**: Theoretically impossible (16 * 64 = 1024), but round-up and
   duplicate handling can cause issues. The bitmap approach guarantees uniqueness.

4. **SLM bitmap size**: Must accommodate up to `total_kv_blocks` bits. At 2M tokens with
   block=64: 32768 blocks → 4KB bitmap. This is the maximum SLM allocation per WG.

## Assets

| File | Purpose |
|------|---------|
| `assets/sdp_paged_sparse_gqa.h` | Fast GQA sparse prefill kernel |
| `assets/sdp_paged_sparse.h` | Original sparse prefill + decode phase1 |
| `assets/mask_convert.h` | Mask union conversion kernel |
| `assets/test_esimd_sdp_sparse.py` | ULT correctness + perf benchmarks |

## References

| File | Purpose |
|------|---------|
| `references/gqa-optimization.md` | Why GQA grouping gives 16x BW reduction |
| `references/paged-addressing.md` | Detailed paged KV cache addressing |

## Related Skills

| Skill | When to use |
|-------|-------------|
| `infllmv2-decode-sparse-sdp` | Decode-phase sparse SDP |
| `infllmv2-prefill-pattern` | Pattern detection producing the sparse mask |
| `sdp-sparse-mask-paged` | Dense→sparse paged migration |
| `dpas-operand-patterns` | DPAS tile loading patterns |
| `esimd-lsc-2d-gather-scatter` | 2D surface operations |
