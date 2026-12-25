# DoubleGRF Device-Link Fix

## Problem

The `-doubleGRF` flag (passed as `-Xs "-doubleGRF"` to icpx) must be present in **both** the compile step and the device-link (`-fsycl-link`) step. PyTorch's standard `BuildExtension` only passes compiler flags during the compile step. The device-link step uses a separate invocation with default flags, missing `-doubleGRF`.

## Impact

Without the fix:
- **Compile step**: Generates IR with 256 registers (doubleGRF) -- correct
- **Device-link step**: Re-optimizes/finalizes the binary with 128 registers (standard GRF) -- WRONG
- Result: Massive register spill. Kernels that need 200+ registers spill to scratch memory.
- **10KB+ spill per thread** (10240 bytes typical)
- Performance: **84 TFLOPS drops to 9 TFLOPS** (9.3x slowdown)
- Functionally correct but unusably slow

## Fix: Custom esimd_build_extention.py

The fix modifies the device-link step to include the same SYCL target and backend flags:

```python
# In esimd_build_extention.py, during the -fsycl-link step:
# 1. Extract -fsycl-targets=... from compile flags
# 2. Extract -Xs "..." flags (includes -doubleGRF) from compile flags
# 3. Inject both into the device-link command

# Before fix (PyTorch default):
#   icpx -fsycl -fsycl-link obj1.o obj2.o -o linked.o
#
# After fix:
#   icpx -fsycl -fsycl-link -fsycl-targets=spir64_gen -Xs "-device bmg-g21 -doubleGRF" obj1.o obj2.o -o linked.o
```

## Verification

### Method 1: IGC Shader Dump
```bash
export IGC_ShaderDumpEnable=1
python setup_sycl.py install 2>&1 | grep "scratch memory"
```
- **Good**: `scratch memory: 0 bytes` (or small, < 256 bytes)
- **Bad**: `scratch memory: 10240 bytes` (doubleGRF missing from dlink)

### Method 2: Runtime Performance
```python
# Run SDP benchmark
# Good (doubleGRF working): ~80-84 TFLOPS for bf16 prefill
# Bad (spilling): ~9 TFLOPS for bf16 prefill
```

### Method 3: Build Log Inspection
```bash
python setup_sycl.py install 2>&1 | grep "fsycl-link"
# Should see -Xs "-device bmg-g21 -doubleGRF" in the dlink command
```

## Two-Extension Architecture

Because doubleGRF affects ALL kernels in an extension (not per-kernel), the build produces two separate extensions:

| Extension | GRF Mode | Kernels | Rationale |
|-----------|----------|---------|-----------|
| `common_ops` | Standard (128 regs) | Non-attention: K pooling, topk, mask convert, misc | These kernels use few registers. DoubleGRF would halve occupancy for no benefit. |
| `common_ops_lgrf` | Double (256 regs) | All attention: prefill SDP, decode SDP, sparse SDP, GDN | Attention kernels need 200+ registers for tile accumulation. Spilling destroys performance. |

Both are built by `setup_sycl.py` and imported separately in Python:
```python
import vllm_kernel_custom.common_ops as ops          # standard GRF
import vllm_kernel_custom.common_ops_lgrf as ops_lgrf # doubleGRF
```

## Key Files

- `vllm-kernel-custom/esimd_build_extention.py` -- Custom build extension with dlink fix
- `vllm-kernel-custom/setup_sycl.py` -- Top-level build script defining both extensions
- `vllm-kernel-custom/csrc/xpu/uni_esimd_kernel_lgrf.sycl` -- Main doubleGRF kernel dispatch
- `vllm-kernel-custom/csrc/xpu/infllmv2_kernels_lgrf.sycl` -- InfLLMv2 doubleGRF kernels
