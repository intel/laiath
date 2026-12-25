# MoE Kernels — Sub-Skills Index

## Skill Tree

```
moe-kernels/                     ← Master skill (this directory)
├── SKILL.md                     ← Architecture overview, perf summary, related skills
├── references/
│   └── sub-skills-index.md      ← This file
│
├── assets/                      ← Parent-level assets
│   ├── esimd_ops.py             ← Python wrappers (MoE decode/prefill/routing)
│   ├── moe_decode.sycl          ← Decode ATen dispatch
│   ├── moe_prefill.sycl         ← Prefill ATen dispatch + oneDNN
│   └── moe_sigmoid_topk.sycl   ← Routing ATen dispatch
│
├── moe-decode/                  ← Sub-skill: Decode GEMV
│   ├── SKILL.md                 ← dequant_dot, ROWS batching, transposed scales
│   ├── assets/
│   │   ├── moe_decode.h         ← ESIMD kernel (451 lines)
│   │   ├── moe_decode.sycl      ← ATen entry points (353 lines)
│   │   └── test_moe_decode_esimd.py ← ULT: 13 configs
│   └── references/
│       ├── dequant-dot-fusion.md   ← Fused dequant+dot, register savings
│       └── rows-batching.md        ← Input load amortization, BW savings
│
├── moe-prefill/                 ← Sub-skill: Prefill GGEMV + oneDNN
│   ├── SKILL.md                 ← DPAS tiling, OneDNNShapeCache, dual scales
│   ├── assets/
│   │   ├── moe_prefill.h        ← CPU routing, oneDNN cache (336 lines)
│   │   ├── moe_prefill_lgrf.h   ← GGEMV DPAS, doubleGRF (282 lines)
│   │   ├── moe_prefill.sycl     ← Master dispatch (201 lines)
│   │   ├── moe_prefill_lgrf.sycl← GGEMV entry (62 lines)
│   │   └── test_moe_prefill_esimd.py ← ULT: correctness + perf
│   └── references/
│       ├── ggemv-dpas-tiling.md    ← DPAS 8x8 tiling, 184/256 GRF budget
│       ├── onednn-cache-design.md  ← Shape cache, malloc_shared gotcha
│       └── dual-scale-layouts.md   ← Non-transposed vs transposed scales
│
├── moe-routing/                 ← Sub-skill: Fused Sigmoid+TopK
│   ├── SKILL.md                 ← hmax32, iterative max-and-mask, 10.3x speedup
│   ├── assets/
│   │   ├── moe_sigmoid_topk.h   ← ESIMD kernel (140 lines)
│   │   ├── moe_sigmoid_topk.sycl← ATen entry (41 lines)
│   │   └── test_moe_sigmoid_topk.py ← ULT: 9 configs, exact match
│   └── references/
│       └── iterative-topk-algorithm.md ← hmax32, complexity vs RadixSort
│
└── vllm-integration/            ← Sub-skill: vLLM Integration
    ├── SKILL.md                 ← Dispatch logic, prefix caching, roofline
    ├── assets/
    │   ├── minicpm5_moe.py      ← vLLM model dispatch (1097 lines)
    │   ├── test_prefill_walltime.py ← E2E wall-time benchmark
    │   └── test_moe_prefill_e2e_compare.py ← Triton vs ESIMD
    └── references/
        ├── prefix-caching-gotcha.md  ← APC causes fake benchmarks
        ├── dispatch-thresholds.md    ← M-based decode/prefill/fallback
        └── roofline-analysis.md      ← 111.4 TFLOP, per-component breakdown
```

## Dependency Matrix

| Component | Depends On | Used By |
|-----------|-----------|---------|
| moe-routing | — | moe-decode, moe-prefill |
| moe-decode | moe-routing | vllm-integration (M ≤ 8) |
| moe-prefill | moe-routing | vllm-integration (M > 64) |
| vllm-integration | moe-decode, moe-prefill, moe-routing | E2E inference |

## Cross-References to Other Skills

| This Skill Uses | From Skill | What |
|----------------|-----------|------|
| W4A16 SIMD dequant | `esimd-quantized-gemv` | Nibble interleaving, ROWS batching |
| DPAS 8×8 tiling | `esimd-fp16-gemm` | GGEMV accumulator layout |
| DPAS load patterns | `dpas-operand-patterns` | lsc_load_2d, scatter-gather |
| oneDNN matmul API | `onednn-fp8-gemm` | Scales mask, primitive cache |
| Fusion principles | `intel-esimd-fuse` | Sigmoid+topk, vectorized exp |
| TopK patterns | `intel-esimd-topk` | Tree reduction, iterative selection |
| Build system | `kernel_xpu_integration_linux` | setup_sycl.py, doubleGRF |
| vLLM runtime | `vllm-xpu-bmg-setup` | Model loading, attention backends |
| Hardware specs | `intel-gpu-hw-info` | BMG 450 GB/s, 96T FP16 |
| Profiling | `intel-gpu-kernel-opt` | VTune, roofline methodology |
| Sparse attention | `infllmv2-sparse-attention` | Long-context E2E testing |

## Source Code Quick Reference

### Kernel Headers (vllm-kernel-custom/csrc/xpu/esimd_kernels/)
| File | Lines | Key Functions |
|------|-------|---------------|
| `moe_decode.h` | ~500 | dequant_dot, moe_up_gate_silu_rows, moe_down_rows, moe_gather_kernel |
| `moe_prefill.h` | ~600 | moe_gather_states, moe_accumulate, moe_onednn_forward, OneDNNShapeCache |
| `moe_prefill_lgrf.h` | ~400 | moe_up_forward_v29, moe_silu_mul_v29, moe_down_forward_v29 |
| `moe_sigmoid_topk.h` | ~200 | hmax32, find_and_mask32, moe_fused_sigmoid_topk |

### Entry Points (vllm-kernel-custom/csrc/xpu/)
| File | Extension | Ops Registered |
|------|-----------|---------------|
| `moe_decode.sycl` | common_ops | esimd_moe_decode, esimd_moe_decode_ts |
| `moe_prefill.sycl` | common_ops | esimd_moe_prefill |
| `moe_prefill_lgrf.sycl` | common_ops_lgrf | esimd_moe_prefill_ggemv |
| `moe_sigmoid_topk.sycl` | common_ops | esimd_moe_sigmoid_topk |

### Test Scripts
| Script | Type | Coverage |
|--------|------|----------|
| `test_moe_decode_esimd.py` | ULT | 13 configs, 32-buffer cache bust |
| `test_moe_prefill_esimd.py` | ULT | M=512/4096/8192, TFLOPS reporting |
| `test_moe_sigmoid_topk.py` | ULT | 9 configs, exact match validation |
| `tests/e2e/test_prefill_walltime.py` | E2E | Wall-time, prefix caching disabled |
| `tests/e2e/test_moe_prefill_e2e_compare.py` | E2E | Triton vs ESIMD comparison |
