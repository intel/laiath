---
name: infllmv2-prefill-pattern
description: >
  InfLLMv2 prefill-phase pattern detection kernels for Intel Xe2/Xe3 GPUs.
  Covers K cache sliding-window pooling, QK GEMM with online softmax via DPAS/XMX,
  max pooling with init/local masking, and top-K index selection.
  Use this skill when implementing, debugging, or optimizing the prefill pattern
  detection pipeline that determines which KV blocks to attend to.
  Trigger for: "k_pooling", "qk_gemm prefill", "max pooling", "topk indices",
  "pattern detection prefill", "block scoring". Depends on infllmv2-gpu-hw-info
  for hardware specs and intel-esimd-base for ESIMD fundamentals.
---

# InfLLMv2 Prefill Pattern Detection (Xe2/Xe3 ESIMD)

Pattern detection selects the most important KV blocks for each query position.
The prefill pipeline has 4 stages, each implemented as an ESIMD kernel.

## Pipeline

```
K_cache [bsz, nkvh, kv_len, hd]
  → k_pooling → pooled_k [bsz, nkvh, num_blocks, hd]
    → qk_gemm → block_scores [bsz, nkvh, q_len, num_blocks]
      → max_pooling → pooled_scores [bsz, nkvh, q_len, num_pooled]
        → topk_indices → topk [bsz, nkvh, q_len, TOPK]
```

## Stage 1: K Cache Sliding Window Pooling

```cpp
template<int NUM_KV_HEADS, int HEAD_DIM, int KERNEL_SIZE, int KERNEL_STRIDE>
void infllmv2_k_pooling(fp16* key_cache, fp16* key_pooled,
                         int kv_len, int num_blocks, sycl::id<3> idx);
```

- Each thread pools one (batch, kv_head, block) triple
- Sliding window mean: `sum(K[window_start..window_end]) / window_size`
- FP16 accumulation (sufficient for representative vectors)
- Dispatch: `range<3>(batch, NUM_KV_HEADS, num_blocks)`
- Config: `KERNEL_SIZE=32, KERNEL_STRIDE=16` → 2x compression

**Paged variant** (`infllmv2_k_pooling_paged` in `infllmv2_utils.h`):
- Reads K directly from paged KV cache via block_table
- Supports both BF16 and FP16 KV cache formats
- `start_pooled_block` parameter enables incremental update (skip already-pooled blocks)

## Stage 2: QK GEMM with Online Softmax (DPAS)

```cpp
template<int NUM_HEADS, int NUM_KV_HEADS, int HEAD_DIM, int VS, int KERNEL_STRIDE>
void infllmv2_qk_gemm(fp16* query, fp16* key_pooled, fp16* block_scores,
                       int seq_len, int num_blocks, int cache_len,
                       bool causal, sycl::nd_item<3> item);
```

- Each thread handles one (batch, kv_head, seq_idx) position
- GQA: processes `GQA_SIZE = NUM_HEADS/NUM_KV_HEADS` query heads per KV head
- Uses DPAS (Data Processing Arithmetic/Systolic) for Q@K^T matmul
- 2D memory access: `lsc_load_2d` for Q and K tiles
- Online softmax: two passes — (1) compute running max + sum_exp, (2) recompute + normalize
- Output: attention-weighted block importance scores (averaged across GQA heads)
- Causal masking: blocks beyond `(seq_idx + cache_len) / KERNEL_STRIDE` get -inf
- Config: `VS=32` (blocks per DPAS tile), Q tile `M=8, K=16`, K tile `K/2, N=16` (VNNI format)

**Key DPAS pattern:**
```cpp
o_tiles[mt] = xmx::dpas<8, 8, fp16, fp16, fp16, fp16>(
    o_tiles[mt], k_tile, q_tiles[mt][kt]);
```

## Stage 3: Block Score Max Pooling

```cpp
template<int NUM_KV_HEADS, int BLOCK_SIZE, int KERNEL_STRIDE>
void infllmv2_qk_max_pooling(fp16* block_scores, fp16* pooled_scores,
                              int seq_len, int num_blocks, int num_pooled,
                              int init_block, int local_block, int cache_len,
                              sycl::id<3> idx);
```

- Each thread processes one (batch, kv_head, seq_idx) row
- Window of `POOLING_STRIDE + 2` block scores → max-pool to one value
- Processes `BS=32` outputs at a time using SIMD gather
- **Init/local attention mask**: init blocks and local blocks get score `+inf` (always selected)
  ```cpp
  mask = (kv_idxs < init_block) | ((kv_idxs <= q_idx) & (kv_idxs + local_block >= q_idx));
  max_elems = merge(fp16(65504.0), max_elems, mask);
  ```

## Stage 4: Top-K Index Selection

```cpp
template<int NUM_KV_HEADS, int TOPK>
void infllmv2_topk_indices(const fp16* input, int32_t* output,
                           int seq_len, int num_pooled, sycl::id<3> idx);
```

- Each thread finds top-K indices for one row
- Maintains running `topk_vals[TOPK]` and `topk_idxs[TOPK]` registers
- `replace_min`: uses `pack_mask` + `fbl` (find-bottom-bit-left) to find min position in O(1)
- Processes `BS=64` elements at a time via `block_load`
- Output: sorted block indices for sparse SDP

## Template Configurations (MiniCPM4-8B)

| Kernel | Template Args | Value |
|--------|--------------|-------|
| k_pooling | `<2, 128, 32, 16>` | nkvh=2, hd=128, ks=32, stride=16 |
| qk_gemm | `<32, 2, 128, 32, 16>` | nh=32, nkvh=2, hd=128, vs=32, stride=16 |
| max_pooling | `<2, 64, 16>` | nkvh=2, block=64, stride=16 |
| topk | `<2, 64>` | nkvh=2, topk=64 |

## Pitfalls

1. **Causal boundary computation**: `boundary = (seq_idx + cache_len) / KERNEL_STRIDE`
   — cache_len is the number of tokens before the current chunk (history_len for prefill).

2. **K tile loading in VNNI format**: K is loaded as `uint32_t` (2 fp16 packed) with
   Transposed=true for DPAS consumption. Do not load as fp16 directly.

3. **Online softmax precision**: Uses `exp()` on FP16 values. For very long sequences
   (>100K blocks), consider FP32 accumulation in the sum reduction.

4. **Init/local mask must use +inf (65504)**, not a moderate high value. TopK selection
   relies on these being strictly larger than any real score.

## Assets

| File | Purpose |
|------|---------|
| `assets/infllmv2_pattern.h` | Complete ESIMD kernel header (7 kernels) |
| `assets/infllmv2_utils.h` | Paged K pooling + force last block |
| `assets/test_esimd_sdp_sparse.py` | ULT correctness + perf benchmarks |

## References

| File | Purpose |
|------|---------|
| `references/pattern-pipeline.md` | Detailed pipeline flow with tensor shapes |
| `references/dpas-qk-gemm.md` | DPAS tile configuration for QK scoring |

## Related Skills

| Skill | When to use |
|-------|-------------|
| `infllmv2-decode-pattern` | Decode-phase pattern detection (different dispatch) |
| `infllmv2-sparse-attention` | Full pipeline overview |
| `intel-esimd-qk-gemm-softmax` | Dense QK GEMM reference |
| `intel-esimd-pooling` | Pooling kernel patterns |
| `intel-esimd-topk` | Top-K selection algorithms |
| `dpas-operand-patterns` | DPAS instruction details |
