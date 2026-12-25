# Code Index — SDP Sparse Mask

## Asset Files

### mask_convert.h
**MaskConvertFunctor — mask_orig to mask_out union**

| Item | Value |
|------|-------|
| Entry point | `MaskConvertFunctor` (SYCL functor) |
| Dispatch | `nd_range<1>({num_kv_heads * q_blocks}, {1})` |
| WG threads | 1 (single-thread, no sync needed) |
| SLM usage | 4096 bytes fixed (32768-bit bitmap) |
| Max kv_len | 32768 × 64 = 2M tokens |
| Input | `mask_orig: [num_kv_heads, q_len, 64]` uint32 |
| Output | `mask_out: [num_kv_heads, q_blocks, 1024]` uint32 + `mask_cnt: [num_kv_heads, q_blocks]` |

Key fields:
- `mask_orig`: pointer to kv_block index arrays
- `mask_out`: pointer to output union arrays
- `mask_cnt_out`: pointer to count array
- `qlen`: number of query positions
- `num_kv_heads`: number of KV heads
- `total_kv_blocks`: kv_len / 64 (used to size the bitmap)

---

### flash.attn.sparse.mha128.gqa.h
**Sparse GQA Prefill**

| Item | Value |
|------|-------|
| Entry point | `flashAttnBMha128GQASparse<IS_CAUSAL>()` (inline function) |
| Functor | `SparseFlashAttnFunctor<IS_CAUSAL>` |
| Template | `IS_CAUSAL` bool |
| Dispatch | `nd_range<2>({q_blocks, headKv * 16}, {1, 16})` |
| WG threads | 16 |
| Mask args | `mask_flat: [num_kv_heads, q_blocks, 1024]`, `mask_cnt: [num_kv_heads, q_blocks]` |
| Inner loop | Iterates `mask_cnt[kv_head, q_block]` times over kv_block indices |
| KV block size | 64 tokens (same as mask_convert's block size) |
| Performance | Proportional to `avg(mask_cnt) / total_kv_blocks × dense_time` |

Same DPAS tile sizes and SLM ping-pong as full-dense prefill.

---

### decode_sdp_sparse.h
**Sparse GQA Decode Phase 1**

| Item | Value |
|------|-------|
| Entry point | `flashAttnMha128GQAdecodeSparse<HD,headQ,headKv,Q_HEAD_PER_T,sp_blk_size,num_sparse_blocks,chunk_size>()` |
| Template params | HD, headQ, headKv, Q_HEAD_PER_T, sp_blk_size, num_sparse_blocks, chunk_size |
| Best config | Q_HEAD_PER_T=8, sp_blk_size=32, chunk_size=256, num_sparse_blocks=64 |
| Phase 2 | Reuses `flashAttnMha128GQADecodeReduce` from `decode_sdp_gqa.h` |
| Mask layout | `[headKv, num_sparse_blocks]` uint32 (absolute kv_block_ids) |
| Constraint | `num_sparse_blocks % (chunk_size/sp_blk_size) == 0` |
| kv_len arg | Needed for `valid_t` clamping of partial last blocks |
| Dispatch | `nd_range<3>({1, chunk_num*sp_blk_num_per_t, headKv*head_groups_per_g}, {1, sp_blk_num_per_t, head_groups_per_g})` |

chunk_num = num_sparse_blocks / sp_blk_num_per_t = 64 / 8 = 8 for typical config.

---

### sdp_perf_all.cpp
**Unified Performance Test**

| Section | Kernel |
|---------|--------|
| 1 | mask_convert |
| 2 | Sparse prefill |
| 3 | Full-dense prefill |
| 4 | Full-dense decode |
| 5 | Sparse decode |

---

### sdp_correctness_all.cpp
**Unified Correctness — 86 cases**

Sparse-related sections: 1, 2, 5, 6.

---

## Parameter Summary

| Parameter | Typical | Notes |
|-----------|---------|-------|
| HD | 128 | Fixed |
| headQ | 32 | Must be multiple of 16 |
| headKv | 2 | GQA group_size = headQ/headKv = 16 |
| num_sparse_blocks | 64 | Per decode token |
| kv_block_size | 64 | Tokens per kv_block (fixed) |
| Q_HEAD_PER_T | 8 | Best config for decode |
| chunk_size | 256 | Best config for decode |
| sp_blk_size | 32 | Fixed |
| MAX_KV_BLOCKS | 32768 | Compile-time limit for mask_convert |

## Compile Command

```bash
icpx <file>.cpp -o <file>.exe \
  -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device <ptl|bmg> -options -doubleGRF" -O3
```
(device target follows the resolved platform — `ptl` for Xe3-PTL contracts, `bmg` for Xe2-BMG)
