---
name: lightx2v-sycl-esimd-integration
description: >
  End-to-end guide for writing SYCL ESIMD kernels on Intel Xe2 (Lunar Lake/LNL, Battlemage/BMG)
  and Xe3 (Panther Lake/PTL) Intel GPUs and integrating them into the LightX2V video generation
  framework. Covers project layout, ESIMD DLL compilation (standard GRF vs doubleGRF),
  CMake/scikit-build integration, pybind11 module wiring, correctness testing (C++ and PyTorch),
  performance benchmarking with roofline analysis, Python API design, and wheel packaging.
  Use this skill whenever the user wants to add a new SYCL ESIMD kernel to LightX2V, build or
  package lightx2v_kernel_xpu, write correctness or performance tests for Intel XPU kernels,
  or set up the CMake/scikit-build pipeline for SYCL ESIMD kernel extensions on Intel GPUs.
  Also trigger when the user mentions LightX2V + Intel GPU, Intel XPU kernel packaging,
  SYCL ESIMD kernel integration into any PyTorch inference framework, or pip-installable
  SYCL kernel wheels for Intel GPUs.
---

# LightX2V SYCL ESIMD Kernel Integration

Guide for developing SYCL ESIMD GPU kernels on Intel Xe2/Xe3 Intel GPUs and shipping
them inside the [LightX2V](https://github.com/ModelTC/LightX2V) video generation
framework as a pip-installable Python package (`sycl-kernels`).

## Workflow Overview

Adding a new kernel to LightX2V follows five stages:

1. **Write the kernel** -- ESIMD C++ in a `.cpp` or `.h` header
2. **Build** -- compile the ESIMD DLL (if doubleGRF) + CMake PYD extension
3. **Test** -- correctness (NaN guard, FP32 reference) + performance (roofline)
4. **Integrate** -- wire into pybind11 entry, expose Python API
5. **Package** -- `pip wheel` via scikit-build-core to produce a `.whl`

Each stage is covered in the reference files linked below. This SKILL.md provides
the project layout, essential ESIMD programming knowledge, and quick-start commands.

---

## Project Structure

```
lightx2v_kernel_xpu/
├── CMakeLists.txt              # IntelSYCL + Torch + Python + oneDNN + ESIMD DLL
├── pyproject.toml              # scikit-build-core packaging config
├── build.bat                   # Windows: full build pipeline (DLL -> PYD -> wheel)
├── csrc/
│   ├── entry.cpp               # pybind11 PYBIND11_MODULE -- all op bindings
│   ├── sdp.cpp                 # Host-side wrapper for ESIMD SDP kernels
│   ├── onednn_fp8.cpp          # FP8 GEMM via oneDNN (if needed)
│   ├── onednn.cpp              # INT4 GEMM via oneDNN (if needed)
│   ├── sdp_kernels.h           # DLL import declarations (__declspec(dllimport))
│   └── utils.h                 # SYCL queue helper (c10::xpu::getCurrentXPUStream)
├── lgrf_uni/                   # ESIMD DLL source (compiled with doubleGRF)
│   ├── sdp_kernels.cpp         # DLL entry: extern "C" exports
│   ├── esimd_kernel_api.h      # __declspec(dllexport/dllimport) macros
│   └── single_kernels/         # Kernel header files
├── python/sycl_kernels/
│   ├── __init__.py             # Package re-exports
│   └── _ext.pyd                # Built native extension (copied by build)
├── includes/
│   └── ur_api.h                # Auto-generated shim (CMake creates this)
└── test/
    ├── test_sdp.py             # SDP correctness + perf benchmark
    └── test_fp8.py             # GEMM correctness + perf benchmark
```

**Key separation**: kernels that need doubleGRF live in `lgrf_uni/` and compile into
a standalone DLL. Standard-GRF kernels compile directly into the PYD via CMake.
Never mix doubleGRF and standard-GRF code in the same compilation unit -- doubleGRF
halves the thread count (finer splits compensate).

---

## ESIMD Kernel Development Essentials

This section covers common SYCL ESIMD patterns applicable to any kernel type.
For algorithm-specific guidance (SDP, GEMM, GEMV, etc.), see the dedicated
kernel-specific skills (e.g., `esimd-fp16-gemm`, `sdp-kernels`, etc.).

### Headers and Namespace

```cpp
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd::xmx;          // for dpas()
using namespace sycl::ext::intel::experimental::esimd;  // for lsc_load_2d, etc.
```

Every ESIMD kernel lambda must carry the annotation:
```cpp
[=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL { ... }
// or equivalently:
[=](sycl::nd_item<2> item) [[intel::sycl_explicit_simd]] { ... }
```

### Core Data Type: `simd<T, N>`

`simd<half, N>` is the workhorse register vector. Common operations:

```cpp
simd<half, 64> a = block_load<half, 64>(ptr);   // load 64 FP16 from memory
simd<half, 64> b = block_load<half, 64>(ptr2);
simd<half, 64> c = a + b;                        // element-wise add
block_store(out_ptr, c);                         // store back

// Reductions
float sum = reduce<float>(a, std::plus<>());     // horizontal sum (promoted to FP32)
half  mx  = hmax(a);                             // horizontal max
```

**Optimal widths**: multiples of 32 on Xe2+ (512-bit SIMD). `simd<half, 128>` = 4
hardware instructions -- the compiler splits automatically; no manual tiling needed.

### Memory Access Patterns

| Pattern | Use when | Example |
|---------|----------|---------|
| `block_load<T,N>(ptr)` | Contiguous, aligned | Loading a row of a matrix |
| `gather<T,N>(ptr, offsets)` | Non-contiguous | Strided or indexed access |
| `lsc_load_2d` | 2D tile load | GEMM tile from a surface |
| `slm_block_load<T,N>(offset)` | Shared local memory | Workgroup cooperation |

**Block load/store** require the pointer to be aligned to `N * sizeof(T)` bytes.
For unaligned access, use gather/scatter or smaller block sizes.

### Workgroup Patterns

```cpp
// 2D nd_range: dim0 = heads, dim1 = sequence blocks
q.parallel_for(
    sycl::nd_range<2>({H * 16, num_blocks}, {16, 1}),
    [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        int head   = item.get_group(0);          // which head
        int blk    = item.get_group(1);          // which sequence block
        int tid    = item.get_local_id(0);       // thread 0..15
        // ...
    }
);
```

Each workgroup of 16 threads shares 128 KB of SLM. Use `barrier()` to synchronize.

### SLM (Shared Local Memory)

```cpp
slm_init<65536>();  // declare 64 KB SLM for this workgroup

// Thread 0 loads data into SLM
if (tid == 0) {
    simd<half, 128> data = block_load<half, 128>(global_ptr);
    slm_block_store<half, 128>(0, data);
}
barrier();  // all threads wait

// All threads read from SLM
simd<half, 128> shared = slm_block_load<half, 128>(0);
```

SLM limit: 128 KB per workgroup on Xe2/Xe3. Keep below 64 KB for better occupancy.

### Register Budget

| Architecture | GRF/thread | doubleGRF | FP16 capacity |
|---|---|---|---|
| **Xe2** (BMG/LNL) | 8 KB (256 regs) | 16 KB (512 regs) | ~4096 / ~8192 elements |
| **Xe3** (PTL) | 8 KB (256 regs) | 16 KB (512 regs) | ~4096 / ~8192 elements |

Exceeding the budget causes register spilling -- the compiler warns at build time.
doubleGRF halves the thread count per EU; pair with k-split / finer
per-thread work for GEMV-class kernels.

### Type Conversion

```cpp
simd<half, 64> h = ...;
simd<float, 64> f = convert<float>(h);    // FP16 -> FP32 (for accumulation)
simd<half, 64> h2 = convert<half>(f);     // FP32 -> FP16 (for output)
```

Accumulate in FP32 for numerical stability, convert back to FP16 for storage.

### DLL Export Pattern (for doubleGRF kernels)

```cpp
// esimd_kernel_api.h
#ifdef BUILD_ESIMD_KERNEL_LIB
  #define ESIMD_API __declspec(dllexport)
#else
  #define ESIMD_API __declspec(dllimport)
#endif

// sdp_kernels.cpp (DLL source)
extern "C" ESIMD_API void my_kernel(sycl::queue& q, sycl::half* input,
                                     sycl::half* output, int N) {
    q.parallel_for(sycl::nd_range<1>({N}, {16}),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            // kernel body
        }).wait();
}
```

### Compilation Targets

```bash
# Xe2 Battlemage (dGPU)
-Xs "-device bmg -options -doubleGRF"

# Xe2 Lunar Lake (iGPU)
-Xs "-device lnl-m -options -doubleGRF"

# Xe3 Panther Lake-H (iGPU)
-Xs "-device ptl-h -options -doubleGRF"

# Without doubleGRF (standard GRF kernels)
-Xs "-device bmg"
```

---

## Quick Start: Build on Windows

```batch
REM 1. Activate environment
conda activate lightx2v_kernel

REM 2. Initialize oneAPI compiler
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"

REM 3. Run build pipeline (DLL -> PYD -> copy -> smoke test -> wheel)
cd lightx2v_kernel_xpu
build.bat
```

The Windows build pipeline performs five steps:
1. Compile ESIMD DLL (`lgrf_uni/esimd.unify.lgrf.dll`) with icpx + doubleGRF
2. CMake configure + ninja build -> `_ext.*.pyd`
3. Copy PYD + DLL into `python/sycl_kernels/`
4. Run smoke test (`test/test_sdp.py`)
5. Build pip wheel (`dist/*.whl`)

## Quick Start: Build on Linux

```bash
# 1. Activate environment
conda activate vllm_xpu
source ~/intel/oneapi/setvars.sh --force

# 2. Set target architecture
export TORCH_XPU_ARCH_LIST=bmg-g21

# 3. Build and install
cd vllm-kernel-custom
python setup_sycl.py clean && python setup_sycl.py install

# 4. Verify no spill
python setup_sycl.py install 2>&1 | grep -i spill
# Should print NO matches
```

The Linux build uses `setup_sycl.py` with PyTorch's `SyclExtension`, producing
two `.so` extensions: `common_ops` (standard GRF) and `common_ops_lgrf` (doubleGRF).

See `references/kernel-build.md` for the full build pipeline details on both platforms.

---

## Windows vs Linux: Key Differences

The build and integration approach differs significantly between platforms:

| Aspect | Windows | Linux |
|--------|---------|-------|
| **Build system** | CMake + scikit-build-core | `setup_sycl.py` + `SyclExtension` |
| **Op binding** | pybind11 (`PYBIND11_MODULE`) | `TORCH_LIBRARY_FRAGMENT` |
| **Python usage** | `sycl_kernels.op()` | `torch.ops.pkg.op()` |
| **Compiler** | `icx` (C++20) | `icpx` (C++17) |
| **doubleGRF output** | Standalone DLL + import lib | Separate `.so` extension |
| **doubleGRF pitfall** | None (single icpx invocation) | Must fix device-link step |
| **Packaging** | `pip wheel` -> `.whl` | `python setup_sycl.py install` |
| **Op count** | ~5 ops (GEMM + SDP) | 30+ ops (full inference) |

See `references/kernel-build.md` for platform-specific build details and
`references/integration.md` for both binding patterns.

---

## Adding a New Kernel (Step-by-Step)

### Step 1: Write the Kernel

Create a header in `lgrf_uni/single_kernels/` (if doubleGRF) or `csrc/` (standard GRF).

### Step 2: Wire Into Build System

**Windows (CMake + pybind11):**

- doubleGRF: add `extern "C" ESIMD_API` export in `lgrf_uni/sdp_kernels.cpp`,
  import declaration in `csrc/sdp_kernels.h`
- Standard GRF: add `.cpp` to `SYCL_SRCS` in `CMakeLists.txt`
- Add binding in `csrc/entry.cpp`: `m.def("my_kernel", &wrapper, "desc");`
- Export in `python/sycl_kernels/__init__.py`

**Linux (setup_sycl.py + TORCH_LIBRARY_FRAGMENT):**

- doubleGRF: add kernel call in `uni_esimd_kernel_lgrf.sycl`,
  register in `torch_extension_sycl_lgrf.cc`
- Standard GRF: add kernel call in `uni_esimd_kernel.sycl`,
  register in `torch_extension_sycl.cc`
- Add Python wrapper in `python/vllm_kernel_custom/esimd_ops.py`

### Step 3: Write Tests

Create `test/test_my_kernel.py` with correctness + performance sections.
See `references/testing.md` for the testing methodology.

### Step 4: Build and Verify

```bash
# Windows
build.bat

# Linux
python setup_sycl.py clean && python setup_sycl.py install
python setup_sycl.py install 2>&1 | grep -i spill  # must be zero
```

---

## Reference Files

| File | When to read |
|------|-------------|
| `references/kernel-build.md` | Building ESIMD DLL/SO, CMake vs setup_sycl.py, compiler flags, doubleGRF, spill detection, device-link fix (Linux), Xe2 vs Xe3 targets |
| `references/testing.md` | Writing correctness tests (C++ and PyTorch), performance benchmarks, roofline analysis |
| `references/integration.md` | Wiring kernels via pybind11 (Windows) or TORCH_LIBRARY_FRAGMENT (Linux), Python API patterns, tensor layout conventions |
| `references/packaging.md` | scikit-build-core wheel (Windows), setup_sycl.py install (Linux), distribution |

## Assets

| File | Description |
|------|-------------|
| `assets/CMakeLists.txt` | Reference CMake config (Windows): IntelSYCL + Torch + ESIMD DLL import |
| `assets/build.bat` | Complete Windows build script (5-step pipeline) |
| `assets/pyproject.toml` | scikit-build-core packaging configuration (Windows) |
