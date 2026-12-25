# Sparse Mask Pipeline — Format, Algorithm, Corner Cases

## Terminology

| Term | Definition |
|------|-----------|
| kv_block | A block of 64 consecutive KV tokens: tokens [id×64 .. id×64+63] |
| kv_block_id | Integer index of a kv_block (0-based) |
| q_block | 16 consecutive query positions: [b×16 .. b×16+15] |
| q_pos | A single query token position (0-based) |
| total_kv_blocks | kv_len / 64 (kv_len must be multiple of 64 for mask indexing) |
| num_sparse_blocks | Number of kv_blocks a single decode token attends to (typically 64) |

---

## mask_orig Format

```
mask_orig: [num_kv_heads, q_len, 64]  uint32_t

mask_orig[kv_head * q_len * 64 + q_pos * 64 + i] = kv_block_id_i

Properties:
- Exactly 64 entries per (kv_head, q_pos) pair
- Sorted ascending: mask_orig[..+0] < mask_orig[..+1] < ... < mask_orig[..+63]
- Values in range [0, total_kv_blocks - 1]
- Generated externally (e.g., from a block-sparse attention pattern)
```

---

## MaskConvertFunctor Algorithm

**Input:** `mask_orig [num_kv_heads, q_len, 64]`
**Output:** `mask_out [num_kv_heads, q_blocks, 1024]` + `mask_cnt [num_kv_heads, q_blocks]`

**Goal:** For each (kv_head, q_block), compute the UNION of the 64 kv_block indices from all 16 q-positions in the q_block, deduplicate, and output sorted.

### Why a bitmap?

Naive union of 16×64=1024 values requires deduplication. A bitmap provides O(1) set-membership and O(total_kv_blocks/32) scan.

The bitmap is indexed by **kv_block_id value** (not by union count). For kv_len=131072 → total_kv_blocks=2048 → need 2048 bits = 64 uint32 words, NOT 32 words (which would only cover kv_block_ids 0..1023).

### SLM bitmap

```
SLM: 4096 bytes = 32768 bits (one bit per possible kv_block_id, up to id=32767)
MAX_KV_BLOCKS = 32768 → max kv_len = 32768 × 64 = 2M tokens

Bit layout:
  bit (kv_block_id) = SLM word at byte (kv_block_id / 32 * 4), bit (kv_block_id % 32)
```

### Step-by-step (per-workgroup, one WG per (kv_head, q_block)):

1. `bm_words = ceil(total_kv_blocks / 32)` — only these words need zeroing.
2. Zero `bm_words` words (in 8-word = 32-byte chunks via `lsc_slm_block_store`).
3. For each of `q_end - q_start` q-positions in this q_block:
   - Load `mask_orig[kv_head, q_pos, 0:32]` and `mask_orig[kv_head, q_pos, 32:64]` via `block_load<uint32_t, 32>`.
   - For each index: `boff = (idx >> 5) * 4; bm[boff] |= 1 << (idx & 31)` via SLM read-modify-write.
4. Scan bitmap words 0..bm_words-1 with `__builtin_ctz` (count trailing zeros) to extract set bits → output `mask_out[kv_head, q_block, cnt++] = w*32 + ctz(word)`.
5. Write `mask_cnt[kv_head * q_blks + q_block] = cnt`.

### SLM read-modify-write pattern

```cpp
uint32_t boff = (kv_block_id >> 5) * 4u;           // byte offset of the word
uint32_t old  = lsc_slm_block_load<uint32_t, 1>(boff)[0];
lsc_slm_block_store<uint32_t, 1>(boff,
    simd<uint32_t,1>(old | (1u << (kv_block_id & 31u))));
```

No atomic needed — single-thread WG, no races.

---

## Dispatch

```cpp
MaskConvertFunctor f{d_orig, d_out, d_cnt, qlen, num_kv_heads, total_kv_blocks};
q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<1>({(size_t)(num_kv_heads * q_blocks), 1}, {1}),
        f);
}).wait();
```

- `q_blocks = (qlen + 15) / 16`
- LocalRange = {1} → single-thread WG, no synchronization needed.

---

## Corner Cases

| Case | Behavior |
|------|----------|
| `q_len` not multiple of 16 | Last q_block has fewer than 16 q-positions. `q_end = min(q_start+16, qlen)` handles this. |
| `total_kv_blocks = 1` | bm_words=1, zero only 4 bytes. OK. |
| `total_kv_blocks > 32768` | NOT supported. Must ensure kv_len ≤ 32768×64 = 2M tokens. |
| All 64 indices in one q_pos are distinct from another q_pos | Union correctly deduplicates via bitmap. |
| All 16 q-positions share same 64 indices | cnt = 64 (not 1024). |
| max union size | 1024 when all 16 q-positions select completely different kv_blocks. mask_out has capacity 1024 ✓ |

---

## mask_out Usage in Sparse Prefill

```cpp
// Each WG reads its q_block's mask_cnt:
uint32_t my_cnt = mask_cnt[kv_head * q_blks + q_block];

// Main loop iterates over kv_block indices (not raw KV positions):
for (uint32_t mi = 0; mi < my_cnt; mi++) {
    uint32_t kv_blk_id = mask_out[(kv_head * q_blks + q_block) * 1024 + mi];
    // load K/V starting at kv_blk_id * 64 tokens
}
```

---

## mask for Sparse Decode

For decode (q_len=1), the per-token mask is simpler:

```
mask: [headKv, num_sparse_blocks]  uint32_t
mask[kv_head * num_sparse_blocks + i] = kv_block_id
```

- Derived from `mask_orig[kv_head, q_pos=0, 0:64]` when q_len=1.
- `num_sparse_blocks` is typically 64 (one per selected kv_block).
- Must be divisible by `chunk_size / sp_blk_size` for the two-phase dispatch.
