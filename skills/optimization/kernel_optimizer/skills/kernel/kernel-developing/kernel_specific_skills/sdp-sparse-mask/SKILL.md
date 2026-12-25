---
name: sdp-sparse-mask
description: "Use this skill when writing, optimizing, benchmarking, or debugging sparse head-group-level attention masking for Flash Attention SDP on Intel Xe2/Xe3 GPU using SYCL ESIMD. Covers the full sparse pipeline: mask_orig format, MaskConvertFunctor (SLM bitmap deduplication), sparse prefill (flash.attn.sparse.mha128.gqa.h), sparse decode (decode_sdp_sparse.h), and non-aligned/2M-token/OOB corner cases."
---

# ESIMD Sparse SDP — Head-Group Mask Pipeline

Specialized knowledge for sparse GQA flash attention on Intel Xe2/Xe3 (architecture-agnostic;
per-platform hardware numbers come from the resolved `skills/HW/<platform>/SKILL.md`).
This skill covers the sparse mask pipeline built on top of the full-dense SDP kernels.
See `sdp-kernels` skill for the underlying full-dense ESIMD patterns.

---

## Quick-Reference Rules (must follow every time)

### Sparse Mask Data Layout

```
mask_orig : [num_kv_heads, q_len, 64]    uint32_t — sorted kv_block indices per (kv_head, q_pos)
mask_out  : [num_kv_heads, q_blocks, 1024] uint32_t — unioned per q_block (union of 16 q-positions)
mask_cnt  : [num_kv_heads, q_blocks]       uint32_t — count of valid entries in each mask_out slot

kv_block index: a kv_block covers 64 consecutive KV tokens (kv_block_id × 64 .. +63)
q_block: 16 consecutive query positions
```

- Each q-position has exactly 64 kv_block indices in `mask_orig` (sorted ascending).
- Union across 16 q-positions → at most 1024 unique indices in `mask_out` (16×64 worst case).
- `mask_cnt` holds the actual count (may be < 1024).

### MaskConvertFunctor — SLM Bitmap

- Uses SLM as a **bit array** indexed by kv_block index value (not count).
- `MAX_KV_BLOCKS = 32768` → SLM bitmap = 32768/8 = **4096 bytes** (fixed allocation).
- Supports kv_len up to 32768 × 64 = **2M tokens**.
- Algorithm:
  1. Zero only `bm_words = ceil(total_kv_blocks / 32)` words of SLM (not all 4096 bytes).
  2. For each of 16 q-positions: load 64 indices, set corresponding bits via SLM read-modify-write.
  3. Scan bitmap words with `__builtin_ctz` to collect set bits → sorted output.
- **No barrier needed** — single-thread WG (LocalRange = {1}).
- Output count ≤ 1024 regardless of kv_len (only 64 entries per q_pos are selected).

### Sparse Prefill API

```cpp
// Include
#include "flash.attn.sparse.mha128.gqa.h"

// Dispatch (template IS_CAUSAL)
SparseFlashAttnFunctor<IS_CAUSAL> f{Q, K, V, normAlpha, out,
    mask_flat, mask_cnt,
    activationLength, kvSeqLen, history_len, headQ, headKv};
q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        nd_range<2>({q_blocks, headKv * 16}, {1, 16}),
        f);
}).wait();

// mask_flat : [num_kv_heads, q_blocks, 1024]  uint32_t  (from MaskConvertFunctor)
// mask_cnt  : [num_kv_heads, q_blocks]         uint32_t
```

- Same dispatch shape as full-dense prefill.
- Each WG loads its own mask_cnt to get the loop bound — replaces `kvSeqOutLoopCount`.
- Inner loop iterates over `mask_cnt` kv_block indices (not all of kvSeqLen).

### Sparse Decode API

```cpp
// Include
#include "decode_sdp_sparse.h"   // also includes decode_sdp_gqa.h for Reduce

// Phase 1: sparse (uses mask)
flashAttnMha128GQAdecodeSparse<HD, headQ, headKv, Q_HEAD_PER_T, sp_blk_size,
                                num_sparse_blocks, chunk_size>(
    d_Q, d_K, d_V, d_mask,
    d_out, d_lse, d_max,
    attscale, kv_len, dpcpp_queue);

// Phase 2: reuse dense reduce (same as full-dense)
int chunk_num = num_sparse_blocks / (chunk_size / sp_blk_size);
flashAttnMha128GQADecodeReduce<HD, headQ>(d_out, d_lse, d_max, d_final,
    chunk_num, dpcpp_queue);

// d_mask layout: [headKv, num_sparse_blocks] uint32_t — kv_block_id per slot
```

### Sparse Decode Mask Layout

```
mask[kv_head_idx * num_sparse_blocks + sparse_slot] = kv_block_id
kv_block_id: physical kv_block in the KV cache (0-based)
actual token offset = kv_block_id * sp_blk_size
```

- `num_sparse_blocks` must be divisible by `chunk_size / sp_blk_size`.
- Phase 2 reduce reused unchanged from dense kernel.

### valid_t for Sparse Decode OOB

Sparse kv_block indices are absolute into the KV cache. The last kv_block may extend beyond `kv_len`:

```cpp
uint32_t kv_blk_id = mask[kv_head_idx * num_sparse_blocks + sparse_slot];
uint32_t kvLogicalOffset = kv_blk_id * sp_blk_size;
uint32_t kvRealOffset    = kvLogicalOffset * headKv * HD + kv_head_idx * HD;

// Clamp to kv_len (handles partial last block)
int valid_t = (int)sp_blk_size;
int tok_end = (int)kv_len - (int)kvLogicalOffset;
if (tok_end < valid_t) valid_t = tok_end > 0 ? tok_end : 0;
```

### Hardware limits (same as full-dense)

- **Max WG threads = 32** (doubleGRF) on Xe2 and Xe3. Mask convert uses WG=1. Sparse decode WG = 16.
- **Always compile with `doubleGRF`**.
- **Barrier symmetry**: MaskConvert has no barrier (WG=1). Sparse kernels: same barrier count as dense equivalents.
- Per-platform limits (SLM, threads, GRF) come from the resolved `skills/HW/<platform>/SKILL.md`.

### No `if` / `?:` in inner loop

The sparse inner loop iterates over the kv_block index list — each iteration loads a different (non-sequential) address. No conditional needed inside the loop body; all boundary checks (`valid_t`) are pre-computed.

### Performance testing (cache-bust applies)

Sparse decode is still memory-bound. Use N_BUF=4 rotating KV buffers. See `references/perf-testing.md`.

### Compile command

```bash
icpx <src>.cpp -o <out>.exe \
  -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device <ptl|bmg> -options -doubleGRF" -O3
```
(device target follows the resolved platform — `ptl` for Xe3-PTL contracts, `bmg` for Xe2-BMG)

---

## Workflow

1. **Generate `mask_orig`** on host: for each (kv_head, q_pos), produce 64 sorted kv_block indices.
2. **Run MaskConvertFunctor** to produce `mask_out` + `mask_cnt` (per q_block union).
3. **Run sparse prefill** with `mask_out` + `mask_cnt` (replaces full KV scan).
4. **For decode**: build `[headKv, num_sparse_blocks]` mask from the single-token's 64 indices.
5. **Run sparse decode** Phase 1 with mask, then Phase 2 reduce.
6. **Correctness**: compare against full-dense output with same attention pattern.
7. **Benchmark** with N_BUF=4 and confirm the sparse speedup at kv=64K (measured ~13–18× vs dense on Xe2-BMG — see `references/perf-testing.md` "Measured example"; per-platform expectations from the resolved `skills/HW/<platform>/SKILL.md`).

---

## Assets

```bash
icpx <file>.cpp -o <file>.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device <ptl|bmg> -options -doubleGRF" -O3
```
(device target follows the resolved platform — `ptl` for Xe3-PTL contracts, `bmg` for Xe2-BMG)

| Asset | Purpose | Perf |
|-------|---------|------|
| `assets/mask_convert.h` | MaskConvertFunctor: mask_orig → mask_out + mask_cnt | Up to kv_len=2M tokens |
| `assets/flash.attn.sparse.mha128.gqa.h` | Sparse GQA prefill, causal/non-causal | Comparable to full-dense % roofline for active blocks |
| `assets/decode_sdp_sparse.h` | Sparse GQA decode Phase 1 (reuses Phase 2 from dense) | ~18× vs dense at kv=64K sparse (measured on Xe2-BMG — see perf-testing.md) |
| `assets/sdp_perf_all.cpp` | Unified perf test — all 5 kernels including sparse | run directly |
| `assets/sdp_correctness_all.cpp` | Unified correctness — 86 cases including Sections 2,5,6 | 86/86 PASSED |

---

## Reference files

| File | Contents |
|------|----------|
| `references/mask-pipeline.md` | Full mask format spec, MaskConvertFunctor algorithm, SLM bitmap details, corner cases |
| `references/sparse-kernel-patterns.md` | Sparse prefill loop structure, sparse decode index lookup, valid_t OOB fix |
| `references/perf-testing.md` | Cache-bust for sparse kernels, expected speedup table, bandwidth calculation |
| `references/correctness-testing.md` | Sparse correctness checks, NaN guard, CPU reference for sparse attention |
| `references/code-index.md` | Per-file annotations, mask_orig format, dispatch shapes, parameter summary |

## Cross-References

- **Scoring semantics catalog** - [kernel_specific_skills/SKILL.md](../SKILL.md), Fusion Components group. Token-level per-query selection (DSA/QSA family: top-2048 tokens per query) must be mapped to an execution granularity before a sparse SDP can consume it (block-union bitmask vs gather-compact vs per-query page table). The scoring semantics catalog is the entry point; see the study note in qwen3.8-flash-next-study for the worked analysis.

## Token-level selections (DSA/QSA family) -> dedicated skill

A per-query token-level selection (DeepSeek DSA, Qwen3.8-Flash-Next QSA:
top-k tokens per query delivered as pooled 4-token runs) is a DIFFERENT
regime from the mask-shaped sparse SDP this skill covers: it is decisively
memory-bound, needs sort-and-coalesce execution to avoid Xe's varying-gather
penalty, and has its own DPAS layout for the GQA group. The full strategy -
mem-bound analysis, structural vs W-gated union reuse, execution forms,
DPAS layout, decode/spec-decode instantiation - lives in
[dsa-qsa-sparse-attention](../dsa-qsa-sparse-attention/SKILL.md).
