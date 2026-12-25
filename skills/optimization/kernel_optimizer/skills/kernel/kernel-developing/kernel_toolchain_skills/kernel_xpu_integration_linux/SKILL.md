---
name: kernel_xpu_integration_linux
description: >
  Use this skill when setting up, building, testing, or debugging the vllm-kernel-custom
  PyTorch SYCL/ESIMD/oneDNN kernel extension on Intel XPU (Xe2: Battlemage/BMG) on Linux.
  Covers the full workflow: conda environment (vllm_xpu), oneAPI setvars.sh, building with
  setup_sycl.py + SyclExtension, doubleGRF LGRF compilation for Flash Attention SDP kernels,
  oneDNN FP8 GEMM integration, and running correctness + performance tests.
  Compared to the Windows kernel_xpu_integration skill, this targets Linux with PyTorch's
  TORCH_LIBRARY_FRAGMENT for op registration (vs pybind11) and includes 30+ ESIMD kernels
  for full vLLM/SGLang inference (vs 5 ops on Windows).
  CRITICAL: when adding or debugging doubleGRF kernels, always check the device-link step
  (sycl_dlink_post_cflags in build.ninja) — see references/doublegrf-dlink-fix.md.
---

# Kernel XPU Integration — Linux

Internal platform notes: see `an internal-only file`.

This skill covers building and testing SYCL/ESIMD/oneDNN kernel extensions for PyTorch on
Intel XPU (Linux). The project is `vllm-kernel-custom` at `~/vllm_env/vllm-kernel-custom`.

## Project Structure

```
vllm-kernel-custom/
├── setup_sycl.py                    # Build config: two SyclExtensions
├── esimd_build_extention.py         # Custom BuildExtension (ninja-based, patched for dlink doubleGRF)
├── pyproject_sycl.toml              # Version info
├── csrc/xpu/
│   ├── uni_esimd_kernel.sycl        # 30+ ESIMD kernel implementations (~3000 lines) [standard GRF]
│   ├── uni_esimd_kernel_lgrf.sycl   # LGRF kernels: MLA SDP + full attention SDP [doubleGRF]
│   ├── onednn_fp8.sycl              # oneDNN FP8 GEMM (per-N scale) [standard GRF]
│   ├── awq_dequantize.sycl          # AWQ weight dequantization [standard GRF]
│   ├── torch_extension_sycl.cc      # TORCH_LIBRARY_FRAGMENT for standard ops
│   ├── torch_extension_sycl_lgrf.cc # TORCH_LIBRARY_FRAGMENT for LGRF ops
│   ├── SYCLHelpers.h                # SYCL kernel submission utilities
│   └── esimd_kernels/               # Reusable kernel headers
│       ├── sdpa_gemm.h              # MLA-style SDPA with XMX
│       ├── flash.attn.b.mha128.fp16.opt.h  # FP16 Flash Attention [needs doubleGRF]
│       ├── flash.attn.b.mha128.bf16.h      # BF16 Flash Attention [needs doubleGRF]
│       ├── flash.attn.b.mha128.bf16io.h    # BF16io hybrid Flash Attention [needs doubleGRF]
│       ├── fp8_GEMV.h, fp16_GEMV.h
│       ├── rmsNorm.h, rotary_pos_emb.h
│       ├── topk.h, cat.h, sdpa_norm.h
│       └── utils.h
├── include/
│   ├── vllm_kernel_ops.h            # All op declarations
│   ├── sgl_kernel_ops.h             # SGLang compatibility stubs
│   └── utils.h                      # CUDA/general utilities (not SYCL-specific)
├── python/vllm_kernel_custom/
│   ├── __init__.py                  # Package exports
│   ├── esimd_ops.py                 # Python wrappers for all named ops
│   ├── gemm.py                      # AWQ wrappers
│   └── version.py
└── tests/
    ├── test_sdp_full_attn.py        # SDP Flash Attention FP16/BF16/BF16io + perf benchmark
    ├── test_onednn_fp8.py           # oneDNN FP8 GEMM (5 tests)
    ├── test_basic.py                # esimd_add + esimd_mul_lgrf
    ├── test_cat_qk.py              # QK concatenation
    ├── test_fp8_dequant.py          # FP8 dequantization
    ├── test_gemv_fp8.py             # ESIMD FP8 GEMV
    ├── test_grouped_topk.py         # MoE grouped top-K
    ├── test_rms_norm.py             # RMSNorm
    ├── test_rope.py                 # Rotary position embedding
    ├── test_topk.py                 # Multi-round top-K
    ├── test_update_kv.py            # KV cache scatter
    └── sdp_standalone.cpp           # Standalone icpx spill-check (no PyTorch deps)
```

## Environment Setup

### Prerequisites
- **Intel oneAPI 2025.3+** installed at `~/intel/oneapi/`
- **Conda env**: `vllm_xpu` with Python 3.12
- **PyTorch XPU**: Pre-installed in conda env
- **oneDNN**: System-wide at `/usr/local/lib/libdnnl.so`

### Build Command
```bash
conda activate vllm_xpu
source ~/intel/oneapi/setvars.sh --force
cd ~/vllm_env/vllm-kernel-custom
export TORCH_XPU_ARCH_LIST=bmg-g21
python setup_sycl.py clean && python setup_sycl.py install
```

### Verify Build (check for spill)
```bash
python setup_sycl.py install 2>&1 | grep -i spill
# Should print: NO matches (zero spill)
```

## Build System — Two Extensions

### 1. `common_ops` (standard GRF) — NO doubleGRF
- Sources: `uni_esimd_kernel.sycl`, `onednn_fp8.sycl`, `awq_dequantize.sycl`, `torch_extension_sycl.cc`
- Compile flags: `-ffast-math -fsycl-device-code-split=per_kernel`
- Link flags: `-ldnnl`
- Contains: 30+ ESIMD kernels + oneDNN FP8 GEMM + AWQ
- **Must NOT have doubleGRF** (std-GRF; LGRF twins separate)

### 2. `common_ops_lgrf` (doubleGRF) — MUST have doubleGRF
- Sources: `uni_esimd_kernel_lgrf.sycl`, `torch_extension_sycl_lgrf.cc`
- Compile flags: `-fsycl-targets=spir64_gen -Xs "-device bmg -options -doubleGRF"`
- Contains: Flash Attention SDP (FP16/BF16/BF16io) + MLA SDP
- **MUST have doubleGRF in BOTH compile AND device-link steps**

### CRITICAL: doubleGRF in Device-Link Step

PyTorch's SYCL build has a device-link phase (`-fsycl-link`) that re-finalizes device code.
If doubleGRF is only in the compile step but missing from the device-link step, the kernels
will spill registers and run 9x slower (~9 TFLOPS instead of ~80 TFLOPS).

**Diagnosis**: `grep doubleGRF build/temp.*/build.ninja` must show it in `sycl_dlink_post_cflags`.

The fix is in `esimd_build_extention.py` — propagate doubleGRF from extension compile flags
to dlink flags. See `references/doublegrf-dlink-fix.md` for full details.

### Op Registration
Uses `TORCH_LIBRARY_FRAGMENT(vllm_kernel_custom, m)` — integrates with PyTorch dispatcher.
Both extensions register into the same namespace. Each op:
```cpp
m.def("op_name(Tensor...) -> Tensor");
m.impl("op_name", torch::kXPU, &func);
```

## Kernel API

### oneDNN FP8 GEMM (common_ops, standard GRF)
```python
from vllm_kernel_custom import onednn_w8a16_fp8

# x: [M, K] FP16/BF16, weight: [N, K] FP8_E4M3, scales: [N] FP32
# output: [M, N] same dtype as x
onednn_w8a16_fp8(x, weight, scales, bias, output, M, N, K, has_bias)
```
- Per-N (per-output-channel) scale via `set_scales_mask(DNNL_ARG_WEIGHTS, 2)`
- FP16 → optimized JIT kernel; BF16 → may use reference on some platforms
- Uses `at::ScalarType` (not `torch::ScalarType`) — required for SYCL compilation context

### Full Attention SDP (common_ops_lgrf, doubleGRF)
```python
from vllm_kernel_custom import esimd_sdp_fp16, esimd_sdp_bf16, esimd_sdp_bf16io

# Q, K, V: [L, H, 128] contiguous (squeezed from [B=1, L, H, D])
# norm_alpha: [H, 128] float32, all 1.0 for standard attention
# output: [L, H, 128] same dtype
esimd_sdp_fp16(Q, K, V, norm_alpha, output, q_len, kv_len, head_q, head_kv)
```
- Non-causal only, head_dim=128 hardcoded, scale=1/sqrt(128) hardcoded
- BF16io is fastest variant (~84 TFLOPS on BMG via PyTorch ext, ~115 TFLOPS standalone)
- Layout is `[L, H, D]` NOT `[B, H, L, D]` — zero-copy squeeze from `[1, L, H, D]`
- SDP kernel headers need: `#define FP32_MIN` and `using namespace sycl::ext::intel::experimental::esimd`

### ESIMD Inference Kernels (30+ ops, common_ops, standard GRF)
See `esimd_ops.py` for full API. Key ops:
- `esimd_gemv_fp8` — FP8 weight GEMV with block scales
- `esimd_rms_norm` — RMSNorm with optional residual
- `esimd_rope` — Rotary position embedding (interleaved rotation)
- `esimd_grouped_topk` — MoE expert selection (DeepSeek-V3 style)
- `esimd_cat_qk` — QK concatenation for MLA
- `esimd_update_kv` — KV cache indexed scatter (head_dim=576)
- `esimd_mla_mega` — Fused MLA pipeline (15 input tensors)
- `esimd_dsa_mega` — Fused DSA pipeline (20 input tensors)

## Testing

### Run All Tests
```bash
conda activate vllm_xpu
source ~/intel/oneapi/setvars.sh --force
cd ~/vllm_env/vllm-kernel-custom

for f in tests/test_basic.py tests/test_cat_qk.py tests/test_fp8_dequant.py \
         tests/test_gemv_fp8.py tests/test_grouped_topk.py tests/test_onednn_fp8.py \
         tests/test_rms_norm.py tests/test_rope.py tests/test_sdp_full_attn.py \
         tests/test_topk.py tests/test_update_kv.py; do
    echo "--- $f ---" && python "$f"
done
```

### Standalone Spill Check (no PyTorch dependency)
```bash
icpx tests/sdp_standalone.cpp -o sdp_standalone \
  -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device bmg -options -doubleGRF" \
  -I csrc/xpu/esimd_kernels \
  2>&1 | grep -i spill
# Must show NO spill. If it does, the kernel headers themselves have a problem.
```

### Expected Results (BMG)

**oneDNN FP8 GEMM** (rel_rms vs FP16 reference):
- No-bias: ~0.026, Large shapes (4K/10K): ~0.026
- With-bias: ~0.055

**SDP Flash Attention** correctness (rel_rms vs PyTorch SDPA):

| Shape | FP16 | BF16 | BF16io |
|-------|------|------|--------|
| 512x512 | 0.0009 | 0.0074 | 0.0027 |
| 1Kx1K | 0.0013 | 0.0100 | 0.0029 |

**SDP Flash Attention** performance (B=1, H=32, D=128, doubleGRF, no spill):

| Shape | FP16 | BF16 | BF16io | torch SDPA |
|-------|------|------|--------|------------|
| 8Kx8K | 13.8ms / 79.7TF | 13.6ms / 81.1TF | 13.1ms / 83.9TF | 19.1ms / 57.4TF |
| 8Kx16K | 27.4ms / 80.2TF | 27.0ms / 81.4TF | 26.5ms / 83.0TF | 38.2ms / 57.6TF |

## Key Technical Details

### GRF Rules
- **standard GRF (32KB)**: All kernels in `uni_esimd_kernel.sycl` — NO doubleGRF
- **doubleGRF (64KB)**: All kernels in `uni_esimd_kernel_lgrf.sycl` — MUST have doubleGRF
- **Never mix**: A kernel designed for doubleGRF will spill massively without it (9x slowdown)
- **Device-link step**: Must match compile step — both need doubleGRF for LGRF kernels

### Parameter Mapping Gotchas
- **Grouped TopK**: `experts` param → `renormalize` internally (0=raw sigmoid, 1=normalize)
- **RoPE**: Uses interleaved complex rotation, NOT half-split (GPT-J style)
- **Update KV**: head_dim=576 hardcoded (5 threads: 4×128+64)
- **SDP kernels**: Need `#define FP32_MIN` and `using namespace sycl::ext::intel::experimental::esimd`
- **SYCL .sycl files**: Use `at::ScalarType` not `torch::ScalarType`

### Linux vs Windows Differences
| Aspect | Linux (this skill) | Windows (kernel_xpu_integration) |
|--------|-------------------|----------------------------------|
| Package | `vllm_kernel_custom` | `sycl_kernels` |
| Binding | TORCH_LIBRARY_FRAGMENT | pybind11 |
| Build | setup_sycl.py + SyclExtension | CMake + Ninja |
| Compiler | icpx (C++17) | icx (C++20) |
| LGRF | Separate .so extension | Separate DLL + import lib |
| LGRF build | PyTorch dlink (needs dlink fix) | Standalone icpx (no dlink issue) |
| Ops | 30+ (full inference) | 5 (FP8/INT4 GEMM + SDP) |
| oneDNN | System libdnnl.so | pip onednn/onednn_devel |
| SDP perf | ~84 TFLOPS (PyTorch ext) | ~115 TFLOPS (standalone DLL) |

## References
| File | Contents |
|------|----------|
| `references/doublegrf-dlink-fix.md` | Root cause and fix for doubleGRF device-link spill bug |
| `references/build-pipeline.md` | Full build pipeline details (phases, flags, ninja) |
| `references/sdp-performance.md` | SDP performance numbers and roofline analysis |

## Assets
| File | Contents |
|------|----------|
| `assets/sdp_standalone.cpp` | Standalone SDP spill-check (compile with icpx, no PyTorch) |
| `assets/test_sdp_full_attn.py` | SDP correctness + performance test |
| `assets/test_onednn_fp8.py` | oneDNN FP8 GEMM correctness test |

## Related Skills
| Skill | When to use |
|-------|-------------|
| `kernel_xpu_integration` | Same workflow on Windows |
| `sycl-esimd-build` | icpx compile flags, AOT targeting, spill detection |
| `onednn-fp8-gemm` | oneDNN FP8/INT4 programming details |
| `sdp-bf16` | Flash Attention kernel internals (BF16 variants) |
| `vllm-xpu-bmg-setup` | vLLM inference on BMG |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
