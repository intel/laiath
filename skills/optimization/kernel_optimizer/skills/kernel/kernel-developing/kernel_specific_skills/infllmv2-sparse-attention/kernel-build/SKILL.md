---
name: infllmv2-kernel-build
description: >
  Building the vllm-kernel-custom SYCL ESIMD extension for InfLLMv2 sparse attention
  on Intel Xe2/Xe3 GPUs. Covers setup_sycl.py, doubleGRF (LGRF) compilation, AOT
  targeting for BMG, the custom esimd_build_extention.py, two-extension architecture
  (common_ops + common_ops_lgrf), and troubleshooting IGC compiler crashes.
  Use this skill when building, rebuilding, or debugging build issues for the
  InfLLMv2 kernel package.
  Trigger for: "build vllm-kernel-custom", "setup_sycl.py", "doubleGRF build",
  "kernel build", "LGRF compilation", "IGC crash". Depends on sycl-esimd-build
  for icpx compilation fundamentals.
---

# InfLLMv2 Kernel Package Build (vllm-kernel-custom)

## Quick Build

```bash
cd ~/vllm_env/vllm/vllm-kernel-custom
source ~/intel/oneapi/setvars.sh --force 2>/dev/null
export TORCH_XPU_ARCH_LIST=bmg-g21
python setup_sycl.py clean && python setup_sycl.py install
```

## Architecture: Two Extensions

The package builds two separate shared libraries:

| Extension | Sources | GRF Mode | Purpose |
|-----------|---------|----------|---------|
| `common_ops` | `uni_esimd_kernel.sycl`, `onednn_fp8.sycl`, `awq_dequantize.sycl`, `torch_extension_sycl.cc` | Standard (128 regs) | Non-attention ops: oneDNN GEMM, AWQ dequant, element-wise |
| `common_ops_lgrf` | `uni_esimd_kernel_lgrf.sycl`, `infllmv2_kernels_lgrf.sycl`, `torch_extension_sycl_lgrf.cc` | **DoubleGRF (256 regs)** | All attention + InfLLMv2 sparse |

**Why two extensions?** DoubleGRF (`-Xs -device bmg -options -doubleGRF`) changes register
allocation for the entire compilation unit. Non-attention kernels don't need it and would
lose occupancy. Splitting ensures each extension uses optimal GRF mode.

## setup_sycl.py Key Sections

```python
# Extension 1: Standard GRF
sources = [
    "csrc/xpu/awq_dequantize.sycl",
    "csrc/xpu/uni_esimd_kernel.sycl",
    "csrc/xpu/onednn_fp8.sycl",
    "csrc/xpu/torch_extension_sycl.cc",
]
extra_compile_args = {
    "cxx": ["-O3", "-std=c++17"],
    "sycl": ["-ffast-math", "-fsycl-device-code-split=per_kernel",
             f"-I{torch_include}"],
}

# Extension 2: LGRF (doubleGRF)
sources = [
    "csrc/xpu/uni_esimd_kernel_lgrf.sycl",
    "csrc/xpu/infllmv2_kernels_lgrf.sycl",
    "csrc/xpu/torch_extension_sycl_lgrf.cc",
]
extra_compile_args = {
    "cxx": ["-O3", "-std=c++17"],
    "sycl": ["-fsycl", "-ffast-math", "-fsycl-device-code-split=per_kernel",
             "-fsycl-targets=spir64_gen", "-Xs", "-device bmg -options -doubleGRF"],
}
```

## CRITICAL: DoubleGRF in Device-Link

The `-doubleGRF` flag must appear in BOTH:
1. **Compile step**: `-Xs -device bmg -options -doubleGRF` in `extra_compile_args["sycl"]`
2. **Device-link step**: `-fsycl-link -Xs "-device bmg -options -doubleGRF"`

The standard PyTorch `BuildExtension` does NOT pass compile flags to the device-link step.
The custom `esimd_build_extention.py` fixes this.

**Without doubleGRF in dlink**: Kernels compile but spill 10KB+ to memory → **9x slowdown**.
SDP drops from ~84 TFLOPS to ~9 TFLOPS.

### How to detect spill
```bash
# In build output, look for:
# Total scratch memory per thread: 10240 bytes  ← SPILL!
# Should be: 0 bytes (or < 256 bytes)
```

## Custom Build Extension (esimd_build_extention.py)

Key modifications over standard PyTorch `BuildExtension`:
1. Extracts `-fsycl-targets=...` and `-Xs ...` from compile args
2. Passes them to the device-link (`-fsycl-link`) step
3. Handles `per_kernel` device code split correctly

## AOT Target: BMG

```
-fsycl-targets=spir64_gen
-Xs "-device bmg -options -doubleGRF"
```

- `spir64_gen`: GPU-specific AOT compilation (no JIT at runtime)
- `bmg`: Battlemage discrete GPU target
- Can also use `bmg-g21` for specific BMG SKU

**Dual target caution**: Using `-fsycl-targets=spir64_gen,spir64` (for both AOT + JIT)
can trigger IGC compiler crashes with certain kernel patterns. Prefer single target.

## File Structure

```
vllm-kernel-custom/
├── setup_sycl.py                    # setuptools configuration
├── esimd_build_extention.py         # Custom BuildExtension class
├── pyproject_sycl.toml              # Version info
├── csrc/xpu/
│   ├── esimd_kernels/               # ESIMD kernel headers
│   │   ├── infllmv2_pattern.h       # Pattern detection kernels
│   │   ├── infllmv2_utils.h         # Paged K pooling, force last block
│   │   ├── mask_convert.h           # Mask union conversion
│   │   ├── sdp_paged_sparse.h       # Sparse decode + prefill
│   │   ├── sdp_paged_sparse_gqa.h   # Fast GQA sparse prefill
│   │   ├── sdp_paged.h              # Dense paged SDP
│   │   └── ...                      # Other kernel headers
│   ├── infllmv2_kernels_lgrf.sycl   # InfLLMv2 dispatch (LGRF)
│   ├── uni_esimd_kernel_lgrf.sycl   # Dense SDP dispatch (LGRF)
│   ├── uni_esimd_kernel.sycl        # Non-LGRF kernels
│   ├── torch_extension_sycl_lgrf.cc # Torch ops registration (LGRF)
│   └── torch_extension_sycl.cc      # Torch ops registration (non-LGRF)
├── include/
│   └── vllm_kernel_ops.h            # Forward declarations
├── python/vllm_kernel_custom/
│   ├── __init__.py                  # Package init + exports
│   ├── esimd_ops.py                 # Python wrappers
│   └── version.py                   # Version
└── tests/
    └── test_esimd_sdp_sparse.py     # Sparse SDP ULT
```

## Torch Op Registration

In `torch_extension_sycl_lgrf.cc`:

```cpp
TORCH_LIBRARY_FRAGMENT(vllm_kernel_custom, m) {
    // Dense SDP
    m.def("esimd_sdp_paged(...)");

    // Sparse SDP
    m.def("esimd_sdp_paged_sparse(...)");

    // InfLLMv2 pattern detection
    m.def("esimd_infllmv2_k_pooling(...)");
    m.def("esimd_infllmv2_pattern_prefill(...)");
    m.def("esimd_infllmv2_pattern_decode(...)");
    m.def("esimd_infllmv2_mask_convert(...)");
    m.def("esimd_infllmv2_k_pooling_paged(...)");
    m.def("esimd_infllmv2_force_last_block(...)");
}
```

## Common Build Issues

| Issue | Symptom | Fix |
|-------|---------|-----|
| Missing oneAPI | `icpx: command not found` | `source ~/intel/oneapi/setvars.sh --force` |
| Wrong triton | `ModuleNotFoundError: triton` | `pip install triton-xpu==3.6.0` |
| IGC crash (exit 245) | `error: ocloc returned exit code -11` | Simplify kernel or use single target |
| 10KB spill | Kernel runs 9x slow | Ensure doubleGRF in dlink step |
| SYCL type error | `at::ScalarType` vs `torch::ScalarType` | Use `at::ScalarType` in .sycl files |
| Stale build | Old kernel behavior | `python setup_sycl.py clean` first |

## Verification

```python
import vllm_kernel_custom
print(vllm_kernel_custom.__version__)

# Check all InfLLMv2 ops are available
from vllm_kernel_custom import (
    esimd_sdp_paged_sparse,
    esimd_infllmv2_k_pooling,
    esimd_infllmv2_k_pooling_paged,
    esimd_infllmv2_pattern_prefill,
    esimd_infllmv2_pattern_decode,
    esimd_infllmv2_mask_convert,
    esimd_infllmv2_force_last_block,
)
print("All InfLLMv2 ops loaded successfully")
```

## Assets

| File | Purpose |
|------|---------|
| `assets/setup_sycl.py` | Build configuration reference |
| `assets/torch_extension_sycl_lgrf.cc` | Torch op registration reference |

## References

| File | Purpose |
|------|---------|
| `references/doublegrf-dlink-fix.md` | DoubleGRF device-link fix details |
| `references/build-troubleshooting.md` | Common build issues and solutions |

## Related Skills

| Skill | When to use |
|-------|-------------|
| `sycl-esimd-build` | icpx compilation fundamentals |
| `kernel_xpu_integration_linux` | Full PyTorch extension build pipeline |
| `infllmv2-sparse-attention` | What the kernels do |
| `infllmv2-gpu-hw-info` | Hardware targets |
