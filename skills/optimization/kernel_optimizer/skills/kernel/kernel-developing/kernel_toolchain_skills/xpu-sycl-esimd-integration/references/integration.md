# Integrating Kernels into LightX2V

How to wire ESIMD kernels into the LightX2V Python framework. The binding
approach differs between Windows (pybind11) and Linux (TORCH_LIBRARY_FRAGMENT).

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Host-Side C++ Wrapper](#host-side-c-wrapper)
3. [Windows: pybind11 Module Registration](#windows-pybind11-module-registration)
4. [Linux: TORCH_LIBRARY_FRAGMENT Registration](#linux-torch_library_fragment-registration)
5. [Python API Design](#python-api-design)
6. [Tensor Layout Conventions](#tensor-layout-conventions)
7. [SYCL Queue Management](#sycl-queue-management)
8. [Adding a New Kernel Checklist](#adding-a-new-kernel-checklist)

---

## Architecture Overview

### Windows (pybind11)

```
Python                    C++ (PYD)                    ESIMD (DLL)
------                    ---------                    ----------
sycl_kernels.my_op()  ->  entry.cpp (pybind11)
                          -> my_op_wrapper()
                             (extracts pointers,
                              gets SYCL queue)
                             -> my_kernel(q, ptrs...)   [if doubleGRF: DLL call]
                             or inline kernel launch    [if standard GRF: in PYD]
```

### Linux (TORCH_LIBRARY_FRAGMENT)

```
Python                              C++ (.so)                      ESIMD (.so)
------                              ---------                      -----------
torch.ops.pkg.my_op()          ->  torch_extension_sycl.cc
                                    (TORCH_LIBRARY_FRAGMENT)
                                    -> my_op_impl()
                                       (extracts pointers,         [if doubleGRF:
                                        gets SYCL queue)            common_ops_lgrf.so]
                                       -> kernel launch            [if std GRF:
                                                                    common_ops.so]
```

### Common Layers

- **Python layer**: type-safe API with doc strings
- **C++ wrapper**: converts PyTorch tensors to raw pointers, obtains the SYCL queue
- **Kernel**: pure ESIMD, no PyTorch dependency

---

## Host-Side C++ Wrapper

Every kernel needs a thin C++ wrapper that bridges PyTorch tensors and SYCL.

### Standard Pattern

```cpp
// csrc/my_kernel.cpp
#include <torch/extension.h>
#include "utils.h"  // provides get_current_sycl_queue()

// For doubleGRF kernels imported from DLL:
#include "sdp_kernels.h"  // extern "C" ESIMD_API declarations

torch::Tensor my_kernel_wrapper(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t param1)
{
    // 1. Validate inputs
    TORCH_CHECK(input.is_xpu(), "input must be on XPU");
    TORCH_CHECK(input.dtype() == torch::kFloat16, "input must be FP16");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");

    // 2. Extract dimensions
    int64_t M = input.size(0);
    int64_t K = input.size(1);
    int64_t N = weight.size(0);

    // 3. Allocate output
    auto output = torch::empty({M, N}, input.options());

    // 4. Get SYCL queue from PyTorch's XPU stream
    sycl::queue& q = get_current_sycl_queue();

    // 5. Get raw pointers
    auto* in_ptr  = (sycl::half*)input.data_ptr<at::Half>();
    auto* wt_ptr  = (sycl::half*)weight.data_ptr<at::Half>();
    auto* out_ptr = (sycl::half*)output.data_ptr<at::Half>();

    // 6. Call kernel
    my_kernel(q, in_ptr, wt_ptr, out_ptr, M, N, K);

    return output;
}
```

### utils.h: SYCL Queue Helper

```cpp
#pragma once
#include <c10/xpu/XPUStream.h>

inline sycl::queue& get_current_sycl_queue() {
    auto xpu_stream = c10::xpu::getCurrentXPUStream();
    return xpu_stream.queue();
}
```

### Type Casting Notes

| PyTorch type | C++ type | SYCL/ESIMD type |
|---|---|---|
| `torch::kFloat16` / `at::Half` | `at::Half*` | `sycl::half*` |
| `torch::kBFloat16` / `at::BFloat16` | `at::BFloat16*` | Cast to `sycl::ext::oneapi::bfloat16*` |
| `torch::kFloat32` | `float*` | `float*` |
| `torch::kFloat8_e4m3fn` | `at::Float8_e4m3fn*` | Cast as needed |

`at::Half` and `sycl::half` are both 16-bit IEEE 754 -- a `reinterpret_cast` is safe.

---

## Windows: pybind11 Module Registration

All kernel wrappers are registered in a single `entry.cpp`:

```cpp
// csrc/entry.cpp
#include <torch/extension.h>

// Forward declarations of all wrappers
torch::Tensor my_kernel_wrapper(torch::Tensor, torch::Tensor, int64_t);
torch::Tensor sdp_fp16_wrapper(torch::Tensor, torch::Tensor, torch::Tensor);
// ... more wrappers ...

PYBIND11_MODULE(_ext, m) {
    m.def("my_kernel", &my_kernel_wrapper,
          "My ESIMD kernel (FP16)",
          py::arg("input"), py::arg("weight"), py::arg("param1"));

    m.def("sdp_fp16", &sdp_fp16_wrapper,
          "Flash Attention SDP (FP16, non-causal, HD=128)",
          py::arg("Q"), py::arg("K"), py::arg("V"));

    // ... more bindings ...
}
```

**Naming convention**: Python-visible name should be descriptive
(`sdp_fp16`, `onednn_w8a16_fp8`), not abbreviated.

---

## Python API Design

### Package Structure

```python
# python/sycl_kernels/__init__.py
from sycl_kernels._ext import (
    my_kernel,
    sdp_fp16,
    sdp_bf16,
    sdp_bf16io,
    onednn_w8a16_fp8,
    onednn_w4a16,
)
```

Users import as:
```python
import sycl_kernels
output = sycl_kernels.sdp_fp16(Q, K, V)
```

### Docstring Pattern

```python
def sdp_fp16(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Flash Attention SDP (FP16, non-causal, head_dim=128).

    Args:
        Q: [B, L_q, H_q, 128] FP16, contiguous, B=1
        K: [B, L_kv, H_kv, 128] FP16, contiguous
        V: [B, L_kv, H_kv, 128] FP16, contiguous

    Returns:
        [B, L_q, H_q, 128] FP16
    """
    ...
```

---

## Tensor Layout Conventions

LightX2V ESIMD kernels use specific tensor layouts that differ from PyTorch defaults.

### Attention Tensors

| Convention | Layout | Used by |
|---|---|---|
| **LightX2V ESIMD** | `[B, L, H, D]` | All SDP kernels |
| **PyTorch SDPA** | `[B, H, L, D]` | `torch.nn.functional.scaled_dot_product_attention` |

The kernel internally works with `[L, H, D]` -- a `squeeze(0)` on `[1, L, H, D]`
gives this directly with zero copy. **Do NOT use `[B, H, L, D]`** -- that requires
`permute + contiguous` which adds overhead.

### Converting Between Layouts (for Testing)

```python
# LightX2V [B, L, H, D] -> PyTorch SDPA [B, H, L, D]
Q_sdpa = Q.permute(0, 2, 1, 3).contiguous()

# PyTorch SDPA [B, H, L, D] -> LightX2V [B, L, H, D]
output_lx2v = output_sdpa.permute(0, 2, 1, 3).contiguous()
```

### GEMM Tensors

Standard row-major: `[M, K]` for activations, `[N, K]` for weights (transposed).

---

## SYCL Queue Management

### Getting the Queue from PyTorch

PyTorch XPU manages SYCL queues through its stream abstraction. Always use the
current stream's queue to ensure proper ordering with PyTorch operations:

```cpp
#include <c10/xpu/XPUStream.h>

sycl::queue& q = c10::xpu::getCurrentXPUStream().queue();
```

### In the DLL (doubleGRF kernels)

DLL functions receive the queue by reference from the PYD wrapper:

```cpp
// DLL export signature
extern "C" ESIMD_API void my_kernel(sycl::queue& q, sycl::half* in,
                                     sycl::half* out, int N);

// PYD wrapper calls it:
sycl::queue& q = get_current_sycl_queue();
my_kernel(q, in_ptr, out_ptr, N);
```

### Synchronization

- DLL kernels call `.wait()` internally before returning
- PYD wrappers should NOT add extra `.wait()` (let PyTorch manage async)
- Tests must call `torch.xpu.synchronize()` before timing measurements

---

## Adding a New Kernel Checklist

### Both Platforms

- [ ] **Kernel code**: header in appropriate directory (see platform-specific items below)
- [ ] **Host wrapper**: C++ function bridging PyTorch tensors to SYCL kernel call
- [ ] **Input validation**: check device, dtype, contiguity in the C++ wrapper
- [ ] **Correctness test**: `test/test_my_kernel.py` with NaN guard + FP32 reference
- [ ] **Performance test**: with warmup, buffer rotation, roofline reporting
- [ ] **Build verification**: no spill warnings, smoke test passes

### Windows (pybind11 + CMake)

- [ ] **Kernel location**: `lgrf_uni/single_kernels/` (doubleGRF) or `csrc/` (standard GRF)
- [ ] **DLL export** (doubleGRF): `extern "C" ESIMD_API` in `lgrf_uni/sdp_kernels.cpp`
- [ ] **DLL import** (doubleGRF): declaration in `csrc/sdp_kernels.h`
- [ ] **CMake** (standard GRF): add `.cpp` to `SYCL_SRCS` in `CMakeLists.txt`
- [ ] **pybind11**: add `m.def(...)` in `csrc/entry.cpp`
- [ ] **Python export**: add to `python/sycl_kernels/__init__.py`

### Linux (TORCH_LIBRARY_FRAGMENT + setup_sycl.py)

- [ ] **Kernel location**: `csrc/xpu/esimd_kernels/` (header), called from `.sycl` file
- [ ] **doubleGRF kernel**: add call in `uni_esimd_kernel_lgrf.sycl`, register in `torch_extension_sycl_lgrf.cc`
- [ ] **Standard GRF kernel**: add call in `uni_esimd_kernel.sycl`, register in `torch_extension_sycl.cc`
- [ ] **Op registration**: `m.def(...)` + `m.impl(...)` in the appropriate `.cc` file
- [ ] **Python wrapper**: add to `python/my_package/esimd_ops.py`
- [ ] **Spill check**: `python setup_sycl.py install 2>&1 | grep -i spill` must be clean

---

## Linux: TORCH_LIBRARY_FRAGMENT Registration

On Linux, the kernel package uses PyTorch's `TORCH_LIBRARY_FRAGMENT` instead of
pybind11. This integrates with PyTorch's dispatcher for seamless op registration.

### Registration Pattern

Each `.cc` file registers ops for one extension:

```cpp
// torch_extension_sycl.cc (standard GRF ops)
#include <torch/library.h>

// Forward declarations
torch::Tensor my_op_impl(torch::Tensor input, torch::Tensor weight);

TORCH_LIBRARY_FRAGMENT(my_package, m) {
    m.def("my_op(Tensor input, Tensor weight) -> Tensor");
    m.impl("my_op", torch::kXPU, &my_op_impl);
}
```

```cpp
// torch_extension_sycl_lgrf.cc (doubleGRF ops)
#include <torch/library.h>

torch::Tensor sdp_fp16_impl(torch::Tensor Q, torch::Tensor K, torch::Tensor V,
                             torch::Tensor norm_alpha, torch::Tensor output,
                             int64_t q_len, int64_t kv_len,
                             int64_t head_q, int64_t head_kv);

TORCH_LIBRARY_FRAGMENT(my_package, m) {
    m.def("esimd_sdp_fp16(Tensor Q, Tensor K, Tensor V, Tensor norm_alpha, "
          "Tensor output, int q_len, int kv_len, int head_q, int head_kv) -> ()");
    m.impl("esimd_sdp_fp16", torch::kXPU, &sdp_fp16_impl);
}
```

Both extensions register into the **same namespace** (`my_package`). PyTorch
merges the op registrations at load time.

### Python Usage

```python
import torch
torch.ops.load_library("path/to/common_ops.so")
torch.ops.load_library("path/to/common_ops_lgrf.so")

# Call ops via dispatcher
output = torch.ops.my_package.my_op(input, weight)
```

Or wrap in a Python module:

```python
# python/my_package/esimd_ops.py
def my_op(input, weight):
    """Wrapper with docstring and validation."""
    return torch.ops.my_package.my_op(input, weight)
```

### Key Differences: pybind11 vs TORCH_LIBRARY_FRAGMENT

| Aspect | pybind11 (Windows) | TORCH_LIBRARY_FRAGMENT (Linux) |
|--------|-------------------|-------------------------------|
| Registration | `PYBIND11_MODULE` | `TORCH_LIBRARY_FRAGMENT` |
| Python usage | `sycl_kernels.my_op()` | `torch.ops.pkg.my_op()` |
| Dispatch | Direct function call | PyTorch dispatcher |
| Build system | CMake + scikit-build | `setup_sycl.py` + `SyclExtension` |
| Op schema | Implicit from C++ signature | Explicit string schema required |
| Compiler | `icx` (C++20) | `icpx` (C++17) |
| Type notes | `torch::ScalarType` | `at::ScalarType` (required in `.sycl` files) |
