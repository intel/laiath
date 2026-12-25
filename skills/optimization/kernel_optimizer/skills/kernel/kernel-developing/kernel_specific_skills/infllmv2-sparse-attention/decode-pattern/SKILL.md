---
name: infllmv2-decode-pattern
description: >
  InfLLMv2 decode-phase pattern detection kernels for Intel Xe2/Xe3 GPUs.
  Covers decode-specific QK GEMM (thread-striped), cooperative SLM softmax,
  GQA mean pooling, max pooling, top-K selection, and the GPU-side force-last-block fix.
  Use this skill when implementing or debugging decode pattern detection, incremental K pooling,
  or the last-block insertion that prevents decode from missing its own context.
  Trigger for: "decode pattern", "qk_gemm_decode", "softmax decode", "pooling decode",
  "force last block", "incremental k pooling". Depends on infllmv2-prefill-pattern
  for shared kernels (k_pooling, max_pooling, topk).
---

# InfLLMv2 Decode Pattern Detection (Xe2/Xe3 ESIMD)

Decode pattern detection is specialized for `q_len=1` (single new token per batch element).
Uses thread-striped dispatch instead of per-position dispatch, cooperative SLM softmax,
and GQA mean pooling to reduce per-head scores to per-KV-head scores.

## Pipeline

```
pooled_k (cached, incrementally updated)
  → qk_gemm_decode → block_scores [bsz, nh, 1, num_pooled_blocks]
    → softmax_decode → normalized block_scores (in-place)
      → pooling_decode → kv_block_scores [bsz, nkvh, 1, num_pooled_blocks]
        → max_pooling → pooled_scores [bsz, nkvh, 1, num_pooled]
          → topk_indices → topk [bsz, nkvh, 1, TOPK]
            → force_last_block → topk (with last block guaranteed)
```

## Kernel 1: QK GEMM Decode (Thread-Striped)

```cpp
template<int NUM_HEADS, int NUM_KV_HEADS, int HEAD_DIM, int KERNEL_STRIDE>
void infllmv2_qk_gemm_decode(fp16* query, fp16* key_pooled, fp16* block_scores,
                               int seq_len, int num_blocks, int cache_len,
                               bool causal, int ts, sycl::nd_item<3> item);
```

**Key differences from prefill QK GEMM:**
- No DPAS — uses dot product (`detail::sum<fp16, fp16, HEAD_DIM>(q * k)`)
- Thread-striping: `ts` threads cooperatively cover all blocks, each thread handles blocks `tid, tid+ts, tid+2ts, ...`
- All GQA Q vectors pre-loaded once, reused across all K blocks
- Output via `scatter<fp16, GQA_SIZE>` across head strides
- Dispatch: `range<3>(batch, nkvh, seq_len * ts)`

## Kernel 2: Softmax Decode (SLM Cooperative)

```cpp
template<int NUM_HEADS, int WG_SIZE>
void infllmv2_softmax_decode_kernel(fp16* block_scores, int seq_len, int num_blocks,
                                     sycl::nd_item<3> item,
                                     sycl::local_accessor<float, 1> slm);
```

**NOTE**: This kernel uses `reqd_sub_group_size(32)`, NOT `sycl_explicit_simd`.
- WG_SIZE threads cooperate on one row (batch, head, seq) via SLM reduction
- 3-pass: (1) find max via SLM, (2) sum exp(x-max) via SLM, (3) normalize in-place
- FP32 intermediate precision for accuracy
- SLM: `WG_SIZE * 2` floats (max + sum sections)

## Kernel 3: GQA Mean Pooling

```cpp
template<int NUM_HEADS, int NUM_KV_HEADS>
void infllmv2_pooling_decode(fp16* input, fp16* output,
                              int seq_len, int num_blocks, sycl::nd_item<3> item);
```

- Averages `GQA_SIZE` Q-head scores into one KV-head score per block
- Uses `gather<fp16, GQA_SIZE>` with stride offsets to load across head dimension
- FP32 accumulation for mean, then cast back to FP16
- Dispatch: `range<3>(batch, nkvh, seq_len * num_blocks)`

## Kernel 4: Force Last Block (GPU-Side)

```cpp
template<int TOPK>
void infllmv2_force_last_block(int32_t* sparse_mask, const int* seq_lens,
                                int num_kv_heads, int sparse_block_size,
                                sycl::id<2> idx);
```

**Critical bug fix**: After topk selection, the current token's sparse block may not be in
the selected set because K pooling doesn't fully cover the tail of the sequence.

- Computes `last_blk = (seq_len - 1) / sparse_block_size`
- Loads all TOPK values (2 block_loads of 32 int32s)
- Checks if `last_blk` already present via SIMD comparison
- If not found: replaces `topk[TOPK-1]` with `last_blk`
- Dispatch: `range<2>(batch, num_kv_heads)` — 1 thread per (batch, kv_head)
- **No CPU sync required** — runs entirely on GPU

## Incremental K Pooling (Python-Side)

The vLLM backend (`infllmv2_esimd_attn.py`) caches `pooled_k` across decode steps:

```python
# When seq_len incremented by 1 (typical decode):
if batch == 1 and max_sl == cached_sl + 1:
    # Extend pooled_k if needed, recompute only last 2 blocks
    start_block = max(0, num_pooled_blocks - 2)
    esimd_k_pooling_paged(..., start_block=start_block)
else:
    # Full recompute
    esimd_k_pooling_paged(..., start_block=0)
```

**Why 2 blocks**: The new token can affect the current pooled block AND the next one
(if the window spans the boundary).

## Pre-Allocated Buffers

Decode reuses pre-allocated intermediate tensors across steps to avoid allocation overhead:

| Buffer | Shape | Dtype | Purpose |
|--------|-------|-------|---------|
| `block_scores` | [batch, nh, 1, num_pooled_blocks] | fp16 | QK scores |
| `kv_block_scores` | [batch, nkvh, 1, num_pooled_blocks] | fp16 | After GQA pooling |
| `pooled_scores` | [batch, nkvh, 1, num_pooled] | fp16 | After max pooling |
| `topk_output` | [batch, nkvh, 1, TOPK] | int32 | Selected block indices |

Buffers are lazily allocated and grow-only (never shrink).

## Pitfalls

1. **Force-last-block is essential**: Without it, decode at long context produces completely
   garbled output because the model cannot see its own most recent tokens.

2. **Softmax is NOT ESIMD**: Uses `reqd_sub_group_size(32)` — do not add `sycl_explicit_simd`
   attribute or ESIMD intrinsics.

3. **Thread-striping parameter `ts`**: Chosen at dispatch time in the .sycl file. Too low = not
   enough parallelism; too high = overhead from atomic-like scatter.

4. **Zeroing buffers**: Pre-allocated buffers must be zeroed before each use (only the active
   portion: `[:batch, :, :, :num_pooled_blocks]`).

## Assets

| File | Purpose |
|------|---------|
| `assets/infllmv2_pattern.h` | Complete kernel header (includes decode kernels 5-7) |
| `assets/infllmv2_utils.h` | Force last block + paged K pooling |
| `assets/test_esimd_sdp_sparse.py` | ULT including decode correctness tests |

## References

| File | Purpose |
|------|---------|
| `references/decode-pipeline.md` | Decode flow with incremental update details |
| `references/force-last-block.md` | Root cause analysis of the last-block bug |

## Related Skills

| Skill | When to use |
|-------|-------------|
| `infllmv2-prefill-pattern` | Prefill pattern detection (shared k_pooling, max_pooling, topk) |
| `infllmv2-decode-sparse-sdp` | Sparse decode SDP (consumes topk output) |
| `infllmv2-vllm-integration` | Backend orchestration of decode pipeline |
| `esimd-lsc-slm` | SLM patterns used in softmax |
