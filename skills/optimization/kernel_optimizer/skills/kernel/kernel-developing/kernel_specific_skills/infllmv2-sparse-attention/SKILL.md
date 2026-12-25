---
name: infllmv2-sparse-attention
description: "Generic block-sparse attention reference on Intel Xe2/Xe3 GPUs using SYCL ESIMD (with InfLLMv2 as the worked example, generalizable to H2O, SnapKV, Quest, MInference). Covers (1) sparse pattern discovery (K pooling, QK scoring, top-K selection, mask conversion) and (2) block-sparse paged SDP for prefill and decode, plus vLLM V1 INFLLMV2_ESIMD_ATTN integration."
---

# Sparse Attention on Intel GPU (Xe2/Xe3) — InfLLMv2 as the worked example

End-to-end block-sparse attention based on [InfLLMv2](https://arxiv.org/abs/2509.24663)
for long-context LLM inference on Intel Battlemage (Xe2) and Panther Lake (Xe3) GPUs.
**InfLLMv2 is the example, not the boundary**: the two halves below — sparse
pattern discovery (K pooling → QK pattern detection → top-K → mask) and
sparse prefill/decode SDP — are the reusable skeleton for any block-sparse
attention method. The pattern-discovery kernels are thin wrappers over the
Fusion Components in the index (`intel-esimd-qk-gemm-*`, `intel-esimd-pooling`,
`intel-esimd-topk*`); the SDP halves generalize directly (block-sparse paged
KV works the same regardless of which selection rule produced the mask).

## Architecture Overview

```
seq_len <= 8192:  Dense paged SDP (standard ESIMD_ATTN path)
seq_len >  8192:  InfLLMv2 sparse path (below)

PREFILL (chunked, e.g. 8K token chunks):
  KV → paged KV cache (triton_reshape_and_cache_flash)
  K_all → k_pooling_paged → pooled_k [bsz, nkvh, num_pooled, hd]
  Q + pooled_k → qk_gemm → block_scores [bsz, nkvh, q_len, num_pooled]
  block_scores → qk_max_pooling → pooled_scores [bsz, nkvh, q_len, num_pooled_out]
  pooled_scores → topk_indices → topk [bsz, nkvh, q_len, 64]  (per-token mask)
  topk → mask_convert → union_mask [nkvh, q_blocks, 1024] + cnt [nkvh, q_blocks]
  Q + paged_kv + union_mask → sparse prefill SDP → output

DECODE (incremental):
  K_new → paged KV cache
  pooled_k (cached) → incremental update (last 2 blocks only)
  Q + pooled_k → qk_gemm_decode → scores [bsz, nh, 1, num_pooled]
  scores → softmax_decode → normalized
  scores → pooling_decode → [bsz, nkvh, 1, num_pooled] (GQA mean)
  → qk_max_pooling → pooled → topk_indices → [bsz, nkvh, 1, 64]
  → force_last_block (GPU-side, no CPU sync)
  Q + paged_kv + topk → sparse decode SDP → output
```

## Configuration (MiniCPM4-8B defaults)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `KERNEL_SIZE` | 32 | K pooling sliding window size |
| `KERNEL_STRIDE` | 16 | K pooling stride (2x compression) |
| `SPARSE_BLOCK` | 64 | Tokens per sparse block |
| `TOPK` | 64 | KV blocks selected per token |
| `INIT_BLOCKS` | 2 | Initial blocks always attended |
| `LOCAL_BLOCKS` | 4 | Local window in pooled blocks |
| `DENSE_LEN` | 8192 | Threshold: dense below this |

## Kernel Stack

| Layer | File | Purpose |
|-------|------|---------|
| ESIMD kernels | `esimd_kernels/infllmv2_pattern.h` | K pooling, QK GEMM, max pooling, topk |
| ESIMD kernels | `esimd_kernels/infllmv2_utils.h` | Paged K pooling, force last block |
| ESIMD kernels | `esimd_kernels/mask_convert.h` | Per-token → per-q-block mask union |
| ESIMD kernels | `esimd_kernels/sdp_paged_sparse.h` | Sparse decode phase1, sparse prefill |
| ESIMD kernels | `esimd_kernels/sdp_paged_sparse_gqa.h` | Fast GQA sparse prefill (16x less BW) |
| SYCL dispatch | `infllmv2_kernels_lgrf.sycl` | Host-side template dispatch |
| Torch binding | `torch_extension_sycl_lgrf.cc` | TORCH_LIBRARY_FRAGMENT registration |
| Python wrapper | `esimd_ops.py` | Typed Python function wrappers |
| vLLM backend | `infllmv2_esimd_attn.py` | Attention backend orchestration |

## Sub-Skills

All sub-skills are located under this skill's directory. Each has its own `SKILL.md`,
`assets/` (kernel sources, Python wrappers, ULT tests), and `references/` (deep-dive docs).

### 1. `prefill-pattern/` — Prefill Pattern Detection
K cache sliding-window pooling, QK GEMM with online softmax via DPAS/XMX, max pooling
with init/local masking, and top-K index selection. 4-stage pipeline that selects which
KV blocks each query position should attend to during prefill.
- **Kernels**: `infllmv2_k_pooling`, `infllmv2_qk_gemm`, `infllmv2_qk_max_pooling`, `infllmv2_topk_indices`
- **Key**: DPAS-based QK scoring, GQA head averaging, causal boundary handling
- **References**: `pattern-pipeline.md`, `dpas-qk-gemm.md`

### 2. `decode-pattern/` — Decode Pattern Detection
Decode-specific QK GEMM (thread-striped), cooperative SLM softmax (NOT ESIMD),
GQA mean pooling, and the GPU-side force-last-block fix. Specialized for q_len=1.
- **Kernels**: `infllmv2_qk_gemm_decode`, `infllmv2_softmax_decode_kernel`, `infllmv2_pooling_decode`, `infllmv2_force_last_block`
- **Key**: Incremental K pooling cache, pre-allocated decode buffers, last-block bug fix
- **References**: `decode-pipeline.md`, `force-last-block.md`

### 3. `prefill-sparse-sdp/` — Prefill Block-Sparse Paged SDP
Fast GQA-grouped sparse prefill kernel (16x less memory traffic), mask conversion
(per-token → per-q-block union via SLM bitmap), and paged KV addressing.
- **Kernels**: `flashAttnSparseMha128GQA_paged` (primary), `sdp_paged_prefill_sparse_dpas_128` (legacy), `MaskConvertFunctor`
- **Key**: 2D surface loads, DPAS, online softmax, SLM V scatter for VNNI
- **References**: `gqa-optimization.md`, `paged-addressing.md`

### 4. `decode-sparse-sdp/` — Decode Block-Sparse Paged SDP
Mask-directed sparse decode phase1 kernel that reads only topk-selected KV blocks
from paged cache, plus phase2 reduction for multi-chunk/multi-batch scenarios.
- **Kernels**: `sdp_paged_decode_sparse_phase1`, reuses `sdp_paged_decode_opt_phase2`
- **Key**: Scattered page access (94 GB/s on BMG), constant data regardless of kv_len
- **References**: `sparse-vs-dense-decode.md`

### 5. `vllm-integration/` — vLLM V1 Backend Integration
The `INFLLMV2_ESIMD_ATTN` attention backend: metadata builder, KV cache update,
dense/sparse dispatch, incremental K pooling cache, pre-allocated decode buffers.
- **Files**: `infllmv2_esimd_attn.py` (842 lines), `test_minicpm4_8b_infllmv2_xpu.py`
- **Key**: `forward_includes_kv_cache_update = False` (critical), dispatch at seq_len > 8192
- **References**: `vllm-v1-attention-api.md`, `incremental-pooling.md`

### 6. `kernel-build/` — Kernel Package Build
Building vllm-kernel-custom SYCL ESIMD extension: setup_sycl.py, doubleGRF (LGRF)
compilation, AOT targeting for BMG, two-extension architecture.
- **Files**: `setup_sycl.py`, `esimd_build_extention.py`, `torch_extension_sycl_lgrf.cc`
- **Key**: doubleGRF must be in BOTH compile AND device-link steps (9x slowdown if missing)
- **References**: `doublegrf-dlink-fix.md`, `build-troubleshooting.md`

### 7. `gpu-hw-info/` — Hardware Specifications
Xe2 (BMG, LNL) and Xe3 (PTL, PTLH) hardware specs relevant to sparse attention:
memory bandwidth, XMX/DPAS throughput, GRF sizes, SLM limits, L3 cache.
- **Assets**: `roofline_sparse.py` (roofline calculator)
- **Key**: BMG 456 GB/s / 163.8 TFLOPS, sparse vs dense crossover analysis
- **References**: `platform-comparison.md`

## Critical Implementation Notes

### Last-Block Bug Fix
Decode topk operates on pooled blocks (0..num_pooled-1), but the current token's sparse
block can exceed num_pooled because k_pooling doesn't cover the tail completely.
**Fix**: GPU-side `force_last_block` kernel inserts `(seq_len-1)/64` into topk mask after
selection. Without this fix, decode misses its own immediate context and produces garbage.

### Incremental K Pooling
Decode caches `pooled_k` across steps. When `seq_len` increments by 1 (typical decode),
only the last 2 pooled blocks are recomputed. Falls back to full recompute on batch
mismatch or after prefill.

### GQA Sparse Prefill (16x BW Reduction)
The fast GQA kernel (`sdp_paged_sparse_gqa.h`) processes all Q heads sharing a KV head
in a single pass, loading KV data once instead of per-Q-head. This reduces memory traffic
by `group_size` (16 for MiniCPM4-8B).

### DoubleGRF Requirement
All LGRF kernels (pattern detection, sparse SDP) require doubleGRF compilation:
`-Xs -device bmg -options -doubleGRF` in BOTH compile AND device-link steps.
Missing from dlink causes 9x slowdown (10KB register spill).

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `INFLLMV2_SPARSE_PREFILL` | `1` | Enable sparse prefill SDP |
| `INFLLMV2_SPARSE_DECODE` | `1` | Enable sparse decode SDP |
| `INFLLMV2_DEBUG_TRACE` | `0` | Enable tensor diagnostic logging |

## Performance (MiniCPM4-8B on BMG)

| Phase | Config | Metric |
|-------|--------|--------|
| Sparse prefill | q=4096, kv=16K, 64 blocks | ~25 TFLOPS |
| Sparse decode | batch=1, kv=8K, 64 blocks | ~94 GB/s (in-order queue) |
| E2E prefill | 84K tokens | 1781 tok/s |
| E2E decode | after 84K prefill | 6.94 tok/s |

## Assets

| File | Purpose |
|------|---------|
| `assets/infllmv2_kernels_lgrf.sycl` | SYCL host-side dispatch for all InfLLMv2 kernels |
| `assets/esimd_ops.py` | Python wrappers for all kernel ops |

## References

| File | Purpose |
|------|---------|
| `references/sub-skills-index.md` | Full directory tree and sub-skill dependency map |

## Related Skills

| Skill | When to use |
|-------|-------------|
| `sdp-sparse-mask-paged` | Dense→sparse paged migration details |
| `sdp-kernels` | Dense paged SDP (fallback path) |
| `intel-esimd-base` | ESIMD fundamentals |
| `intel-gpu-hw-info` | Full hardware specification |
| `kernel_xpu_integration_linux` | PyTorch extension build pipeline |
| [Scoring semantics catalog](../SKILL.md) (Fusion Components group) | Method-level map of scoring functions (softmax / stateless ReLU-sum "lightning" / cosine / state-update) to kernel fusion freedom — read before extending the pattern-discovery pipeline for a new algorithm (e.g. a DSA/QSA-style indexer, Qwen3.8-Flash-Next 2026-08) |
| [Token-level selection strategy](../dsa-qsa-sparse-attention/SKILL.md) | How a per-query token set becomes an executed sparse SDP on Xe2/Xe3 (prefill/chunk/decode/spec-decode): mem-bound analysis, structural (GQA-group) vs statistical (W-gated union) reuse, sort-and-coalesce baseline, DPAS layout for the GQA group |
