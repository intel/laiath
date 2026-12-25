---
name: moe-kernels
description: >
  Master skill for MoE (Mixture-of-Experts) ESIMD kernels on Intel Xe2/Xe3 GPUs.
  Covers the full MoE pipeline: fused sigmoid+topK routing, W4A16 GPTQ decode GEMV,
  GGEMV+oneDNN prefill, and vLLM integration. Designed for MiniCPM5 (E=160, topk=16,
  K=2048, N=512) but patterns generalize. Use this skill when building, optimizing,
  debugging, or understanding MoE kernels for LLM inference on Intel discrete GPUs.
  Trigger for: "MoE kernel", "mixture of experts", "expert routing", "MoE decode",
  "MoE prefill", "fused topk", "GGEMV", "moe_decode", "moe_prefill", "sigmoid topk".
  Sub-skills cover decode, prefill, and routing in detail.
---

# MoE Kernels for Intel GPU (Xe2/Xe3) — SYCL ESIMD

End-to-end Mixture-of-Experts kernel stack for W4A16 GPTQ INT4 MoE models
on Intel Battlemage (Xe2) and Panther Lake (Xe3) GPUs.

## Architecture Overview

```
MoE Forward (per layer):
  router_logits [M, E] ──► ROUTING ──► topk_weights [M, topk], topk_ids [M, topk]
                               │
                               ▼
  hidden_states [M, K]  ──► MOE COMPUTE ──► moe_output [M, K]
                               │
                               ├─ M ≤ 8:   ESIMD Decode (3 fused GEMV launches)
                               ├─ M > 64:  ESIMD Prefill (GGEMV ≤64 | oneDNN >64)
                               └─ else:    vLLM Triton fallback
                               │
  hidden_states [M, K]  ──► SHARED EXPERT ──► shared_output [M, K]
                               │
  moe_output * scaling + shared_output ──► final output
```

## Model Configuration (MiniCPM5)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `hidden_size` (K) | 2048 | Model hidden dimension |
| `moe_intermediate_size` (N) | 512 | Per-expert FFN intermediate size |
| `n_routed_experts` (E) | 160 | Total routed experts |
| `num_experts_per_tok` (topk) | 16 | Active experts per token |
| `n_shared_experts` | 1 | Shared expert count (intermediate=512) |
| `num_hidden_layers` | 28 | 1 dense (layer 0) + 27 MoE |
| `group_size` (GS) | 128 | GPTQ quantization group size |
| `routed_scaling_factor` | 3.66 | Output scaling for routed experts |
| Scoring | sigmoid + bias | DeepSeek V3-style e_score_correction_bias |

## Kernel Stack

| Layer | File | Extension | Purpose |
|-------|------|-----------|---------|
| Routing | `esimd_kernels/moe_sigmoid_topk.h` | common_ops | Fused sigmoid+bias+topk+renorm |
| Routing | `moe_sigmoid_topk.sycl` | common_ops | ATen entry point |
| Decode | `esimd_kernels/moe_decode.h` | common_ops | W4A16 GEMV: up_gate_silu, down, gather |
| Decode | `moe_decode.sycl` | common_ops | ATen entry points (3 kernels) |
| Prefill | `esimd_kernels/moe_prefill.h` | common_ops | CPU routing, gather, oneDNN cache, accumulate |
| Prefill | `moe_prefill.sycl` | common_ops | Master dispatch entry |
| Prefill GGEMV | `esimd_kernels/moe_prefill_lgrf.h` | common_ops_lgrf | DPAS GGEMV (doubleGRF) |
| Prefill GGEMV | `moe_prefill_lgrf.sycl` | common_ops_lgrf | GGEMV entry points |
| Torch binding | `torch_extension_sycl.cc` | common_ops | Op registration |
| Torch binding | `torch_extension_sycl_lgrf.cc` | common_ops_lgrf | GGEMV op registration |
| Python wrapper | `esimd_ops.py` | — | Typed Python function wrappers |
| vLLM model | `minicpm5_moe.py` | — | E2E dispatch + integration |

## Sub-Skills

All sub-skills are in this skill's directory. Each has `SKILL.md`, `assets/`, `references/`.

### 1. `moe-decode/` — MoE Decode Kernel (W4A16 GEMV)
Memory-bandwidth-bound GEMV for small batch sizes (M=1..8). Three fused kernel launches:
up_gate_silu → down → gather. Achieves **370 GB/s (82% of 450 GB/s peak)** at M=8.
- **Kernels**: `moe_up_gate_silu_rows`, `moe_down_rows`, `moe_gather_kernel`
- **Key patterns**: dequant_dot fusion, ROWS batching, SIMD nibble interleaving
- **From**: `esimd-quantized-gemv` (W4A16 dequant), `intel-esimd-base` (register budget)

### 2. `moe-prefill/` — MoE Prefill Kernel (GGEMV + oneDNN)
Compute-bound prefill for M=64..8192. CPU routing dispatches tokens to experts, then
GGEMV (≤64 tok/expert, doubleGRF DPAS) or oneDNN W4A16 matmul (>64). Reported 136 TFLOPS (host wall time, MiniCPM5) — **superseded, not credible as a HW number** (flat time from M = 512 to 4096, above 88% of measured XMX peak with host routing); for many-expert GGUF prefill see `moe-prefill-gguf-grouped/references/q4k-gateup-86pct.md`.
- **Kernels**: `moe_up_forward_v29`, `moe_down_forward_v29`, `moe_onednn_forward`
- **Key patterns**: DPAS 8x8 tiling, OneDNNShapeCache, dual scale layouts
- **From**: `esimd-fp16-gemm` (DPAS), `onednn-fp8-gemm` (oneDNN API), `dpas-operand-patterns`

### 2b. `moe-prefill-gguf-grouped/` — GGUF mixed-format grouped MoE prefill (XMX)
Many experts (256, top-8), per-layer formats Q4_K / IQ4_XS / Q5_K gate_up and Q5_K / Q6_K down, all
routing on device: grouped gate_up per format with exact scale folding, fused deterministic
down + combine (ticket-ordered), routing v2. Qwen4-35B-A3B 4K prefill on B70: gate_up 34–54%,
down ~80% of own roofline. **Use this, not `moe-prefill/`, for GGUF prefill with many experts.**

### 3. `moe-routing/` — Fused Sigmoid+TopK Routing
Fuses 3 PyTorch ops (sigmoid + topk + renorm) into single ESIMD kernel. E=160, topk=16.
Iterative max-and-mask algorithm with hmax32 tree reduction. **10.3x speedup** at M=16K.
- **Kernels**: `moe_fused_sigmoid_topk`
- **Key patterns**: Tree reduction, iterative selection, register-only (no SLM)
- **From**: `intel-esimd-fuse` (fusion principles), `intel-esimd-topk` (topk patterns)

### 4. `vllm-integration/` — vLLM Model Integration
Dispatch logic in `minicpm5_moe.py`: M-based routing (decode/prefill/fallback),
transposed scale management, environment variable controls, prefix caching gotchas.
- **Files**: `minicpm5_moe.py`, test scripts
- **Key**: `MINICPM5_ESIMD_MOE=1`, prefix caching must be disabled for real benchmarks
- **From**: `kernel_xpu_integration_linux` (build), `vllm-xpu-bmg-setup` (runtime)

## Critical Design Decisions

### W4A16 INT4 Dequantization
All MoE kernels use symmetric GPTQ INT4: `(u4_value - 8) * scale`.
Nibbles packed as interleaved lo/hi per byte. SIMD extraction:
```cpp
simd<uint8_t, VL/2> packed = block_load<uint8_t, VL/2>(ptr);
simd<uint16_t, VL/2> p16 = convert<uint16_t>(packed);
simd<float, VL/2> lo = convert<float>(p16 & 0x0F) - 8.0f;  // even indices
simd<float, VL/2> hi = convert<float>(p16 >> 4) - 8.0f;     // odd indices
// Apply per-group scale, interleave back to VL
```

### Scale Layout Strategy
| Consumer | Layout | Shape | Why |
|----------|--------|-------|-----|
| Decode GEMV | non-transposed | `[E, 2*N, K/GS]` | block_load on contiguous K/GS dim |
| Prefill GGEMV | non-transposed | `[E, 2*N, K/GS]` | scatter-gather with stride |
| Prefill oneDNN | transposed | `[E, K/GS, 2*N]` | `set_scales(mask=3, groups={GS,1})` |

Transposed scales created lazily via `_ensure_transposed_scales()` — one-time cost.

### Decode vs Prefill Dispatch
```
M ≤ 8:    ESIMD decode  (memory-bound GEMV, 370 GB/s)
8 < M ≤ 64: vLLM Triton fallback (gap region)
M > 64:   ESIMD prefill (compute-bound GGEMV/oneDNN; the old 136 TFLOPS claim is superseded, see section 2)
```
Gap at M=9..64: neither GEMV (too many tokens) nor GGEMV (too few for DPAS efficiency).

### oneDNN Primitive Cache
Pre-create W4A16 matmul primitives for M=1..init_max_m (indexed by M-1).
Overflow M values cached on-demand via hash map. Critical for avoiding JIT latency.
**Gotcha**: zero_point_buf must use `sycl::malloc_shared` (host address → DEVICE_LOST).

### Prefix Caching Gotcha
vLLM V1 enables automatic prefix caching (APC) by default. When benchmarking with
repeated prompts, runs after warmup get **100% KV cache hit** and skip all prefill
compute — yielding fake ~160ms instead of real ~4000ms. Always set
`enable_prefix_caching=False` and add `torch.xpu.synchronize()` for wall-time benchmarks.

## Performance Summary

### MoE Decode (M=1..8, memory-bound)
| M | Time | GB/s | % of 450 peak |
|---|------|------|----------------|
| 1 | 88us | 295 | 65.6% |
| 4 | 292us | 357 | 79.3% |
| 8 | 563us | 370 | 82.2% |

### MoE Prefill (M=512..8192, compute-bound)
| M | Time | TFLOPS | Notes |
|---|------|--------|-------|
| 512 | 3.03ms | 17T | Small batch, GGEMV-dominated |
| 4096 | 3.31ms | 125T | Mixed GGEMV + oneDNN |
| 8192 | 6.06ms | 136T (host wall time; superseded, not credible) | oneDNN-dominated |

### Fused Sigmoid+TopK Routing
| M | PyTorch | ESIMD | Speedup |
|---|---------|-------|---------|
| 64 | 0.14ms | 0.02ms | 7x |
| 4096 | 0.47ms | 0.06ms | 8x |
| 16384 | 1.50ms | 0.15ms | 10.3x |

### E2E Wall-Time (25K tokens, dense attention, no prefix caching)
| MoE Backend | TTFT | Throughput | vs Triton |
|-------------|------|------------|-----------|
| Triton | 8025ms | 3,115 tok/s | baseline |
| ESIMD+oneDNN | 4269ms | 5,850 tok/s | **1.88x** |

### E2E Wall-Time (25K tokens, sparse InfLLMv2 attention)
| MoE Backend | TTFT | Throughput | vs Triton |
|-------------|------|------------|-----------|
| Triton | 7890ms | 3,168 tok/s | baseline |
| ESIMD+oneDNN | 3462ms | 7,220 tok/s | **2.28x** |

### Roofline Analysis (25K tokens, 96 TFLOPS FP16 DPAS)
Total linear FLOPs: **111.4 TFLOP** (27 MoE layers + 28 attention layers + shared experts).
Roofline: 1.16s. ESIMD measured: 4.27s → 26.1 TFLOPS (27% of peak).
Gap due to: attention SDP O(n^2), scheduling overhead, Python dispatch.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MINICPM5_ESIMD_MOE` | `0` | Enable ESIMD MoE (decode+prefill) |
| `MINICPM5_ESIMD_MOE_TS` | `0` | Force transposed scales in decode (slower) |
| `MINICPM5_MOE_INSPECT` | `0` | Dump shapes/values on first decode |

## Test Scripts

| Script | Location | Purpose |
|--------|----------|---------|
| `test_moe_decode_esimd.py` | `vllm/` | Decode correctness + perf (32-buffer cache bust) |
| `test_moe_prefill_esimd.py` | `vllm/` | Prefill correctness + perf vs CPU reference |
| `test_moe_sigmoid_topk.py` | `vllm/` | Routing correctness + perf |
| `test_prefill_walltime.py` | `tests/e2e/` | E2E wall-time (prefix caching disabled) |
| `test_moe_prefill_e2e_compare.py` | `tests/e2e/` | Triton vs ESIMD side-by-side comparison |

## Related Skills

| Skill | Relevance |
|-------|-----------|
| `esimd-quantized-gemv` | W4A16 GEMV patterns: SIMD dequant, K-split, SLM reduction |
| `esimd-fp16-gemm` | DPAS tiling, VNNI loads, payload CSE — used in GGEMV |
| `dpas-operand-patterns` | DPAS operand load patterns (lsc_load_2d, lsc_gather) |
| `onednn-fp8-gemm` | oneDNN matmul API: scales mask, primitive cache, INT4 support |
| `intel-esimd-fuse` | Fusion principles: sigmoid+topk, reduce pitfalls |
| `intel-esimd-topk` | TopK selection patterns, tree reduction |
| `kernel_xpu_integration_linux` | Build system: setup_sycl.py, doubleGRF, op registration |
| `vllm-xpu-bmg-setup` | vLLM runtime: model loading, attention backends |
| `intel-gpu-hw-info` | BMG specs: 450 GB/s, 96 TFLOPS FP16, 20 Xe cores |
| `intel-gpu-kernel-opt` | Profiling methodology: VTune, roofline analysis |
| `infllmv2-sparse-attention` | Sparse attention integration (used with MoE for long context) |

## Assets (Parent Level)

- [esimd_ops.py](assets/esimd_ops.py) — Python wrappers: `esimd_moe_decode`, `esimd_moe_prefill`, `esimd_moe_sigmoid_topk`
- [moe_decode.sycl](assets/moe_decode.sycl) — Decode ATen dispatch
- [moe_prefill.sycl](assets/moe_prefill.sycl) — Prefill ATen dispatch + oneDNN path
- [moe_sigmoid_topk.sycl](assets/moe_sigmoid_topk.sycl) — Routing ATen dispatch

## Source Code Locations

All kernel code in `~/vllm_env/vllm-kernel-custom/`:
```
csrc/xpu/esimd_kernels/
  moe_decode.h              # Decode GEMV kernels
  moe_prefill.h             # Prefill: routing, gather, oneDNN, accumulate
  moe_prefill_lgrf.h        # Prefill GGEMV (doubleGRF)
  moe_sigmoid_topk.h        # Fused routing kernel
csrc/xpu/
  moe_decode.sycl           # Decode ATen entry
  moe_prefill.sycl          # Prefill ATen entry
  moe_prefill_lgrf.sycl     # GGEMV ATen entry
  moe_sigmoid_topk.sycl     # Routing ATen entry
  torch_extension_sycl.cc   # common_ops registration
  torch_extension_sycl_lgrf.cc  # common_ops_lgrf registration
include/
  vllm_kernel_ops.h         # C++ declarations
python/vllm_kernel_custom/
  esimd_ops.py              # Python wrappers
```

vLLM integration in `~/vllm_env/vllm/`:
```
vllm/model_executor/models/minicpm5_moe.py  # Model dispatch
tests/e2e/test_prefill_walltime.py           # Wall-time benchmark
tests/e2e/test_moe_prefill_e2e_compare.py    # Triton vs ESIMD comparison
```
