# Correctness Testing — Sparse SDP Kernels

## Test Cases in sdp_correctness_all.cpp

| Section | Count | Coverage |
|---------|-------|---------|
| 1 | 19 | MaskConvertFunctor: various kv_len, q_len, alignment |
| 2 | 30 | Sparse prefill: causal/non-causal, small/large kv_len |
| 5 | 12 | Sparse decode: various kv_len, num_sparse_blocks |
| 6 | 2  | End-to-end: mask_convert → sparse prefill |

Expected: `86/86 PASSED -- ALL PASSED`

---

## NaN Guard (Critical)

Always check NaN before max_diff:

```cpp
int nan_count = 0;
for (int i = 0; i < total; i++)
    if (std::isnan((float)h_out[i])) nan_count++;
if (nan_count > 0) { printf("FAIL NaN\n"); return false; }
```

**NaN in sparse SDP:** can occur when the sparse mask selects no valid kv_blocks (empty mask). If `mask_cnt = 0` for a q_block, the softmax denominator is 0. Guard: if all scores are -inf, output 0.

---

## CPU Reference for Sparse Attention

Use the same CPU reference as dense, but mask out non-selected kv_blocks:

```cpp
// Sparse CPU reference
for (int q = 0; q < q_len; q++) {
    int q_block = q / 16;
    for (int h = 0; h < headQ; h++) {
        int kv_h = h / group_size;
        std::vector<float> scores(kv_len, -1e30f);  // all masked by default

        // Only attend to active kv_blocks
        int cnt = mask_cnt[kv_h * q_blocks + q_block];
        for (int mi = 0; mi < cnt; mi++) {
            int blk_id = mask_out[(kv_h * q_blocks + q_block) * 1024 + mi];
            int k_start = blk_id * 64;
            int k_end   = std::min(k_start + 64, (int)kv_len);
            for (int k = k_start; k < k_end; k++) {
                float s = 0;
                for (int d = 0; d < HD; d++)
                    s += Q[q*headQ*HD + h*HD + d] * K[k*headKv*HD + kv_h*HD + d];
                if (!causal || k <= history_len + q)
                    scores[k] = s * scale;
            }
        }
        // softmax + weighted V sum...
    }
}
```

---

## Threshold

Same as full-dense:
```cpp
float thresh = (scale <= 0.1f) ? 0.1f : scale * 1.5f;
// thresh ≈ 0.1 for typical scale = 1/sqrt(128)
bool pass = (max_diff < thresh) && (nan_count == 0);
```

---

## MaskConvert Correctness

Verify that `mask_out` contains exactly the union of all kv_block indices from the 16 q-positions, sorted and deduplicated:

```cpp
// CPU reference for mask_convert:
for each (kv_head, q_block):
    std::set<uint32_t> union_set;
    for (int qi = q_block*16; qi < min(q_block*16+16, q_len); qi++)
        for (int i = 0; i < 64; i++)
            union_set.insert(mask_orig[kv_head*q_len*64 + qi*64 + i]);

    // Compare union_set to mask_out[kv_head*q_blocks+q_block, 0..cnt-1]
    assert(cnt == union_set.size());
    auto it = union_set.begin();
    for (int i = 0; i < cnt; i++, ++it)
        assert(mask_out[...] == *it);
```

---

## Corner Cases

| Case | Expected behavior |
|------|------------------|
| `mask_cnt = 0` for a q_block | Zero output for that q_block. NaN if not guarded. |
| kv_blk_id points to partial last block | `valid_t` clamping handles OOB. |
| `num_sparse_blocks` not divisible by `chunk_size/sp_blk_size` | Static assert fires at compile time. Pad the mask. |
| `total_kv_blocks > 32768` | MaskConvert does not support this. Assertion or overflow. |
| `q_len` not multiple of 16 | Last q_block covers fewer positions. `q_end = min(q_start+16, qlen)` handles it. |
| All 16 q-positions in a q_block have identical masks | `mask_cnt = 64` (not 1024). Correct. |
| kv_block_id in mask is beyond `kv_len` (stale mask) | `valid_t = 0` → no reads. Output 0 for that block. |
