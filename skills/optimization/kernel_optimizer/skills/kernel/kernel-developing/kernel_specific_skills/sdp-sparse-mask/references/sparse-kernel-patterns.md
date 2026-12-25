# Sparse Kernel Patterns — Prefill and Decode

## Sparse Prefill Inner Loop Structure

Sparse prefill replaces the sequential KV scan with an indexed scan over `mask_cnt` kv_block indices.

```cpp
// Per-WG: load this q_block's mask count
uint32_t num_active = mask_cnt[kv_head * q_blks + q_block];

// Inner loop over active kv_blocks only
for (uint32_t mi = 0; mi < num_active; mi++) {
    uint32_t kv_blk_id = mask_flat[(kv_head * q_blks + q_block) * 1024 + mi];
    uint32_t kCoordY   = kv_blk_id * 64;  // first row of this kv_block

    // Set payload Y coordinate
    payloadK.set_y(kCoordY);
    payloadV.set_y(kv_blk_id * 64 * ... );  // V SLM offset

    // QK compute (DPAS, same as full-dense)
    // ...
    barrier();
    // S×V compute (DPAS from SLM, same as full-dense)
    // ...
}
```

Key difference from dense: `kCoordY` is now `kv_blk_id × 64` (random access) rather than `loopIdx × 64` (sequential).

---

## Sparse Decode: kv_block Index Lookup

Each thread's `sparse_slot` maps to a kv_block via the mask:

```cpp
int sparse_slot = chunk_idx * sp_blk_num_per_t + sp_blk_idx;
simd<uint32_t, 1> kv_blk_v =
    block_load<uint32_t, 1>(mask + kv_head_idx * num_sparse_blocks + sparse_slot);
uint32_t kv_blk_id = kv_blk_v[0];

// Physical KV offset for this block
uint32_t kvLogicalOffset = kv_blk_id * sp_blk_size;  // token index in KV cache
uint32_t kvRealOffset    = kvLogicalOffset * headKv * HD + kv_head_idx * HD;
```

---

## valid_t OOB Handling (Sparse Decode)

Unlike dense decode where `kvLogicalOffset = chunk_idx * chunk_size + sp_blk_idx * sp_blk_size` is always within `kv_len` (after ceiling division), sparse decode's `kv_blk_id` is an **absolute** index. It may point to a partially filled last block:

```cpp
// MANDATORY: clamp iteration count to kv_len
int valid_t = (int)sp_blk_size;
int tok_end = (int)kv_len - (int)kvLogicalOffset;
if (tok_end < valid_t) valid_t = tok_end > 0 ? tok_end : 0;

for (int t = 0; t < valid_t; t++) {
    simd<fp16, HD> kIn = block_load<fp16, HD>(kState + kvRealOffset + t * headKv * HD);
    simd<fp16, HD> vIn = block_load<fp16, HD>(vState + kvRealOffset + t * headKv * HD);
    // ...
}
```

Without `valid_t`, reading beyond `kv_len` can load garbage or cause OOB access.

---

## Sparse Decode WG Layout

Identical to dense decode WG layout — only the address computation changes:

```
Dense:  kvLogicalOffset = chunk_idx * chunk_size + sp_blk_idx * sp_blk_size
Sparse: kvLogicalOffset = mask[kv_head_idx * num_sparse_blocks
                              + chunk_idx * sp_blk_num_per_t + sp_blk_idx] * sp_blk_size
```

Same SLM layout, same reduction, same barrier count.

---

## Dispatch Shape Comparison

### Dense decode Phase 1:
```cpp
chunk_num = (kv_len + chunk_size - 1) / chunk_size   // variable
GlobalRange = {1, chunk_num * sp_blk_num_per_t, headKv * head_groups_per_g}
```

### Sparse decode Phase 1:
```cpp
chunk_num = num_sparse_blocks / sp_blk_num_per_t     // fixed (= 64/8 = 8 for typical config)
GlobalRange = {1, chunk_num * sp_blk_num_per_t, headKv * head_groups_per_g}
// = {1, num_sparse_blocks, headKv * head_groups_per_g}
```

For kv=64K, dense: chunk_num=256. Sparse: chunk_num=8. That's 32× fewer WGs → the sparse speedup.

---

## Phase 2 Reduce Reuse

Sparse decode reuses `flashAttnMha128GQADecodeReduce<HD, headQ>` unchanged:

```cpp
// decode_sdp_sparse.h includes decode_sdp_gqa.h
#include "decode_sdp_gqa.h"

// After Phase 1:
int chunk_num_sparse = num_sparse_blocks / sp_blk_num_per_t;
flashAttnMha128GQADecodeReduce<HD, headQ>(
    d_out, d_lse, d_max, d_final, chunk_num_sparse, dpcpp_queue);
```

The reduce kernel just takes `chunk_num` as a parameter — works the same whether it came from dense or sparse Phase 1.

---

## Causal Mask + Sparse

For sparse prefill with `IS_CAUSAL=true`:
- The `num_active` loop already restricts which kv_blocks are visited.
- **Still apply the causal mask** on individual KV positions within each active block.
- The causal boundary `kv_pos > history_len + q_pos` is applied per-element inside the block.

This means sparse causal attention is correct: the sparse mask selects coarse blocks, the causal mask refines within each block.

---

## Barrier Symmetry in Sparse Prefill

Every WG iterates `num_active` times. Since `num_active` varies by WG (from mask), **each WG may execute a different number of barriers**.

This is valid because different WGs are independent — barrier symmetry is required only **within** a WG (all threads in one WG must execute the same count). Since the count is uniform across the WG (all threads use the same `num_active`), there is no issue.

Contrast with: would be a problem if different threads **within** the same WG had different `if` branches around `barrier()`.
