# doubleGRF Device-Link Fix

## Problem

When building ESIMD LGRF kernels through PyTorch's `SyclExtension` + custom `BuildExtension`,
the SDP Flash Attention kernels showed massive register spill (~10KB) and ran at 9 TFLOPS
instead of expected 80+ TFLOPS, even though `-Xs '-options -doubleGRF'` was set in
`extra_compile_args['sycl']`.

## Root Cause

PyTorch's SYCL build pipeline has **two compilation phases**:

1. **Compile** (`-c`): Each `.sycl` source → `.o` object file
2. **Device-link** (`-fsycl-link`): Links all device object files → `sycl_dlink.o`

The `extra_compile_args['sycl']` flags only affect phase 1 (compile).
Phase 2 (device-link) uses `_SYCL_DLINK_FLAGS` from `esimd_build_extention.py`:

```python
_SYCL_DLINK_FLAGS = [
    *_COMMON_SYCL_FLAGS,      # -fsycl -fsycl-targets=spir64_gen,spir64
    '-fsycl-link',
    '--offload-compress',
    f'-Xs "-device {_get_sycl_arch_list()}"',  # MISSING: -options -doubleGRF
]
```

The device-link step re-finalizes device code. Without `-doubleGRF` at link time,
the IGC backend allocates standard GRF (32KB), causing all LGRF kernels to spill.

## Diagnosis Method

### 1. Standalone icpx compile (no spill)
```bash
icpx sdp_standalone.cpp -o sdp_standalone \
  -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device bmg -options -doubleGRF" \
  -I../csrc/xpu/esimd_kernels \
  2>&1 | grep -i spill
# → NO SPILL
```

### 2. PyTorch build (spill)
```
Spill memory used = 10304 bytes for kernel sdp_fp16_kernel
Spill memory used = 9152 bytes for kernel sdp_bf16io_kernel
```

### 3. Check ninja dlink flags
```bash
grep sycl_dlink build/temp.linux-x86_64-cpython-312/build.ninja
# sycl_dlink_post_cflags = ... -Xs "-device bmg-g21"
# MISSING: -options -doubleGRF
```

## Fix

In `esimd_build_extention.py`, propagate `-doubleGRF` from the extension's compile
flags to the dlink step. On line 812, replace:

```python
sycl_dlink_post_cflags = _SYCL_DLINK_FLAGS
```

with:

```python
sycl_dlink_post_cflags = list(_SYCL_DLINK_FLAGS)
# Propagate -doubleGRF from extension compile flags to dlink
if any('doubleGRF' in f for f in sycl_post_cflags):
    sycl_dlink_post_cflags = [
        f.replace(f'-device {_get_sycl_arch_list()}"',
                  f'-device {_get_sycl_arch_list()} -options -doubleGRF"')
        if '-Xs' in f and '-device' in f else f
        for f in sycl_dlink_post_cflags
    ]
```

This ensures:
- `common_ops` (standard GRF): dlink without doubleGRF
- `common_ops_lgrf` (large GRF): dlink WITH doubleGRF

## Result

| Metric | Before (spill) | After (no spill) |
|--------|----------------|------------------|
| FP16 8Kx8K | 124.5 ms / 8.83 TF | 13.8 ms / 79.7 TF |
| BF16io 8Kx8K | 122.0 ms / 9.01 TF | 13.1 ms / 83.9 TF |
| Spill bytes | 10,304 | 0 |
| Speedup | — | **9x** |

## Key Takeaway

**Always check the device-link step for doubleGRF.** The compile step and link step
are independent in PyTorch's SYCL build pipeline. Both must have `-options -doubleGRF`
in their `-Xs` flags for LGRF kernels to avoid register spill.
