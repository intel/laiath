# Kernel Build Pipeline

Complete build pipeline for SYCL ESIMD kernels in the LightX2V kernel package.
The build approach differs between Windows and Linux.

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Two-Artifact Architecture](#two-artifact-architecture)
3. [Windows Build Pipeline](#windows-build-pipeline)
4. [Linux Build Pipeline](#linux-build-pipeline)
5. [Compiler Flags Reference](#compiler-flags-reference)
6. [Device Targets (Xe2 vs Xe3)](#device-targets)
7. [doubleGRF: When and Why](#doublegrf)
8. [Spill Detection](#spill-detection)
9. [ur_api.h Shim (Windows)](#ur_apih-shim)
10. [Incremental Builds](#incremental-builds)
11. [Common Build Errors](#common-build-errors)

---

## Prerequisites

### Windows
- **Intel oneAPI Base Toolkit 2025.2+** (provides `icpx` compiler, SYCL runtime)
- **Conda environment** with Python 3.11, PyTorch XPU, cmake, ninja, scikit-build-core
- **Visual Studio** (MSVC toolchain for linking)

```batch
conda activate lightx2v_kernel
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
```

### Linux
- **Intel oneAPI 2025.3+** installed at `~/intel/oneapi/`
- **Conda environment** with Python 3.12, PyTorch XPU
- **System oneDNN**: `/usr/local/lib/libdnnl.so`

```bash
conda activate vllm_xpu
source ~/intel/oneapi/setvars.sh --force
```

Verify compiler is available (both platforms):
```bash
icpx --version   # Intel(R) oneAPI DPC++/C++ Compiler
sycl-ls           # Should show Intel GPU device
```

---

## Two-Artifact Architecture

Both Windows and Linux separate doubleGRF and standard-GRF kernels into
independent compilation units. The reason is the same on both platforms:

The `-doubleGRF` flag doubles the register file per thread (8 KB -> 16 KB) but
halves the thread count. Register-hungry kernels (Flash Attention) need this.
Lightweight kernels (element-wise ops, small GEMVs) perform worse with doubleGRF
because they lose occupancy. Compiling them separately keeps each at its optimal
configuration.

### Windows

```
Source                          Build               Output
------                          -----               ------
lgrf_uni/sdp_kernels.cpp   --> icpx (doubleGRF) --> esimd.unify.lgrf.dll + .lib
csrc/*.cpp                 --> CMake + ninja     --> _ext.cp311-win_amd64.pyd
```

The PYD links against the DLL's import library (`.lib`) at build time and loads
the DLL at runtime. Both must be in the same directory.

### Linux

```
Source                              Build                     Output
------                              -----                     ------
uni_esimd_kernel_lgrf.sycl     --> SyclExtension (doubleGRF) --> common_ops_lgrf.so
uni_esimd_kernel.sycl + others --> SyclExtension (std GRF)   --> common_ops.so
```

Both `.so` extensions are installed into the Python package via `setup_sycl.py install`.
They register ops into the same PyTorch namespace via `TORCH_LIBRARY_FRAGMENT`.

---

## Windows Build Pipeline

### Step 1: ESIMD DLL Build

```bash
cd lgrf_uni
icpx sdp_kernels.cpp -shared -o esimd.unify.lgrf.dll \
    -DBUILD_ESIMD_KERNEL_LIB \
    -fsycl -fsycl-targets=spir64_gen \
    -Xs "-device ptl-h -options -doubleGRF" \
    -O3
```

This produces:
- `esimd.unify.lgrf.dll` -- runtime library
- `esimd.unify.lgrf.lib` -- import library (for CMake linking)

**`-DBUILD_ESIMD_KERNEL_LIB`** activates `__declspec(dllexport)` in the API header.

**Build order**: DLL must be built before the PYD (CMake references the `.lib`).

#### DLL Export Convention

All exported functions use `extern "C"` with the `ESIMD_API` macro:

```cpp
// esimd_kernel_api.h
#ifdef BUILD_ESIMD_KERNEL_LIB
  #define ESIMD_API __declspec(dllexport)
#else
  #define ESIMD_API __declspec(dllimport)
#endif

// sdp_kernels.cpp
extern "C" ESIMD_API void my_kernel(sycl::queue& q, /* params */) {
    q.parallel_for(nd_range, [=](nd_item item) SYCL_ESIMD_KERNEL { ... }).wait();
}
```

### Step 2: CMake PYD Build

```bash
cmake -GNinja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=icx \
    -DCMAKE_CXX_STANDARD=20 \
    "-DCMAKE_PREFIX_PATH=$(python -c 'import torch; print(torch.__path__[0])')" \
    "-DPython_EXECUTABLE=$(which python)" \
    -B _cmake_build -S .

cmake --build _cmake_build --config Release -j
```

#### CMakeLists.txt Key Elements

```cmake
find_package(IntelSYCL REQUIRED)
find_package(Torch REQUIRED)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

# SYCL sources (compiled with -fsycl)
set(SYCL_SRCS csrc/onednn.cpp csrc/onednn_fp8.cpp)
# All sources (SYCL + host wrappers)
set(ALL_SRCS ${SYCL_SRCS} csrc/entry.cpp csrc/sdp.cpp)

Python_add_library(${MODULE_NAME} MODULE WITH_SOABI ${ALL_SRCS})
add_sycl_to_target(TARGET ${MODULE_NAME} SOURCES ${SYCL_SRCS})

# Link ESIMD DLL import library
add_library(esimd_lgrf_lib STATIC IMPORTED)
set_target_properties(esimd_lgrf_lib PROPERTIES
    IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/lgrf_uni/esimd.unify.lgrf.lib")

target_link_libraries(${MODULE_NAME} PRIVATE
    ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY}
    ${DNNL_LIBRARY} esimd_lgrf_lib)
```

See `assets/CMakeLists.txt` for the complete reference file.

### Step 3: Copy Artifacts

After building, copy both artifacts into the Python package directory:

```batch
copy _cmake_build\_ext*.pyd python\sycl_kernels\
copy lgrf_uni\esimd.unify.lgrf.dll python\sycl_kernels\
```

The DLL must be co-located with the PYD for runtime loading.

---

## Linux Build Pipeline

### Build System: setup_sycl.py + SyclExtension

Linux uses PyTorch's `SyclExtension` (analogous to `CUDAExtension`) configured
in `setup_sycl.py`. This produces two `.so` extensions:

```python
# setup_sycl.py (simplified)
from esimd_build_extention import SyclExtension, BuildExtension

ext_modules = [
    SyclExtension(
        "common_ops",
        sources=["csrc/xpu/uni_esimd_kernel.sycl",
                 "csrc/xpu/torch_extension_sycl.cc"],
        extra_compile_args={
            "sycl": ["-ffast-math", "-fsycl-device-code-split=per_kernel"]
        },
    ),
    SyclExtension(
        "common_ops_lgrf",
        sources=["csrc/xpu/uni_esimd_kernel_lgrf.sycl",
                 "csrc/xpu/torch_extension_sycl_lgrf.cc"],
        extra_compile_args={
            "sycl": ["-fsycl-targets=spir64_gen",
                     '-Xs', '-device bmg -options -doubleGRF']
        },
    ),
]
```

### Build Commands

```bash
conda activate vllm_xpu
source ~/intel/oneapi/setvars.sh --force
export TORCH_XPU_ARCH_LIST=bmg-g21

cd vllm-kernel-custom
python setup_sycl.py clean && python setup_sycl.py install
```

### Verify No Spill

```bash
python setup_sycl.py install 2>&1 | grep -i spill
# Must print NO matches
```

### CRITICAL: doubleGRF in Device-Link Step

PyTorch's SYCL build has a device-link phase (`-fsycl-link`) that re-finalizes
device code. If doubleGRF is only in the compile step but missing from the
device-link step, the kernels silently spill registers and run ~9x slower
(e.g., ~9 TFLOPS instead of ~80 TFLOPS on BMG).

**Diagnosis:**
```bash
grep doubleGRF build/temp.*/build.ninja
# Must show doubleGRF in sycl_dlink_post_cflags
```

**Fix:** The `esimd_build_extention.py` (custom `BuildExtension`) must propagate
doubleGRF from the extension's compile flags into the `sycl_dlink_post_cflags`
in `build.ninja`. Without this fix, only the compile phase gets doubleGRF; the
device-link phase strips it, causing massive register spills.

This issue does NOT affect Windows because the standalone `icpx` DLL build
handles compile and link in a single invocation.

### Op Registration (Linux)

Linux uses `TORCH_LIBRARY_FRAGMENT` instead of pybind11:

```cpp
// torch_extension_sycl.cc
#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(my_package, m) {
    m.def("my_op(Tensor input, Tensor weight) -> Tensor");
    m.impl("my_op", torch::kXPU, &my_op_impl);
}
```

Both `common_ops` and `common_ops_lgrf` register ops into the same namespace.
Python usage: `torch.ops.my_package.my_op(input, weight)`

### Visibility on Linux

On Linux, replace Windows `__declspec(dllexport/dllimport)` with
`__attribute__((visibility("default")))` for exported kernel functions.

---

## Compiler Flags Reference

### icpx (ESIMD DLL)

| Flag | Purpose |
|------|---------|
| `-fsycl` | Enable SYCL compilation mode |
| `-fsycl-targets=spir64_gen` | AOT compile to GPU ISA via IGC |
| `-Xs "-device <target>"` | Target specific GPU ISA |
| `-Xs "-options -doubleGRF"` | Enable 512-register GRF mode |
| `-shared` | Build shared library (DLL/SO) |
| `-DBUILD_ESIMD_KERNEL_LIB` | Activate dllexport in API header |
| `-O3` | Optimization level (host code only; GPU ISA unaffected) |

### CMake (PYD extension)

| Setting | Value |
|---------|-------|
| `CMAKE_CXX_COMPILER` | `icx` (Intel C++ compiler, wraps icpx for SYCL) |
| `CMAKE_CXX_STANDARD` | `20` |
| Generator | Ninja (`-GNinja`) |
| `CMAKE_PREFIX_PATH` | Path to PyTorch installation |

---

## Device Targets

| GPU | Architecture | Device flag | Notes |
|-----|-------------|-------------|-------|
| Battlemage (BMG) | Xe2 dGPU | `-device bmg` | 20-32 XE cores, 520 GB/s, 135 TF FP16 |
| Lunar Lake (LNL) | Xe2 iGPU | `-device lnl-m` | 8 XE cores, 90 GB/s |
| Panther Lake (PTL) | Xe3 iGPU | `-device ptl-h` | 12 XE cores, 112 GB/s |
| Arc A-series (DG2) | Xe-HPG dGPU | `-device dg2` | Legacy, different ISA |

**Multi-target build** (AOT + JIT fallback):
```bash
-fsycl-targets=spir64_gen,spir64 -Xs "-device bmg -options -doubleGRF"
```

---

## doubleGRF

### When to Use

| Kernel type | doubleGRF? | Reason |
|-------------|-----------|--------|
| Flash Attention SDP | Yes | Large tile + softmax state = ~12 KB registers |
| Large-tile GEMM (M=N tile > 32) | Yes | Wide accumulator tiles |
| GEMV, RMSNorm, RoPE, TopK | No | Small register footprint, need occupancy |
| Element-wise ops | No | Trivial register use |

### Impact

- Registers: 256 -> 512 per thread (8 KB -> 16 KB)
- Threads per EU: 8 -> 4 (halved occupancy)
- Net effect: register-hungry kernels run faster; occupancy-bound kernels run slower

### Both Compile AND Link

On Linux with PyTorch's SyclExtension, doubleGRF must appear in both the compile
flags AND the device-link step (`sycl_dlink_post_cflags` in `build.ninja`). If
missing from device-link, the kernel spills registers and runs ~9x slower.

On Windows with standalone icpx DLL build, this is not an issue -- the single
`icpx` invocation handles both phases.

---

## Spill Detection

After any compilation, check for spill warnings:

```bash
icpx ... 2>&1 | grep -i spill
```

| Spill bytes | Severity | Action |
|-------------|----------|--------|
| 0 | Clean | Proceed |
| 1-512 | Minor | Tolerable, but investigate if performance is below expectation |
| >512 | Significant | Reduce tile size, unroll factor, or live register count |
| 3840+ | Critical | Kernel may fail to load at runtime ("No kernel named...") |

**Zero spill is the goal.** Any spill on a hot kernel (SDP, GEMM) should be investigated.

---

## ur_api.h Shim

Conda's Python environment ships its own `ur_api.h` that conflicts with oneAPI's
version. The CMakeLists.txt resolves this by generating a shim:

```cmake
file(WRITE "${CMAKE_BINARY_DIR}/includes/ur_api.h"
    "#pragma once\n#include \"${SYCL_INCLUDE_DIR}/ur_api.h\"\n")
set(CMAKE_CXX_FLAGS "/I\"${CMAKE_BINARY_DIR}/includes\" ${CMAKE_CXX_FLAGS}")
```

This ensures the compiler's ur_api.h takes precedence over conda's.

---

## Incremental Builds

### Windows
- **DLL**: delete `esimd.unify.lgrf.dll` to force rebuild. If it exists, the
  build script can skip this step (AOT compilation is the slowest step).
- **PYD**: ninja handles incremental builds automatically. Only changed `.cpp`
  files recompile.
- **Full clean**: `rmdir /s /q _cmake_build` then rebuild.

### Linux
- `python setup_sycl.py install` rebuilds only changed `.sycl` / `.cc` files
  (ninja-based under the hood).
- **Full clean**: `python setup_sycl.py clean` removes `build/` directory.
- AOT recompilation is the slowest step; avoid touching kernel headers
  unnecessarily.

---

## Common Build Errors

| Error | Cause | Fix |
|-------|-------|-----|
| `icpx not found` | oneAPI env not initialized | Run `setvars.bat` / `setvars.sh` |
| `ur_api.h` symbol errors | Conda's ur_api.h used instead of oneAPI's | Check CMake shim is generating correctly |
| `torch not found` | CMAKE_PREFIX_PATH wrong | Set to `$(python -c "import torch; print(torch.__path__[0])")` |
| `dnnl not found` | oneDNN not installed | `pip install onednn==2025.2.0 onednn_devel==2025.2.0` |
| `esimd.unify.lgrf.lib not found` | DLL not built before PYD | Build DLL first (Step 1) |
| `No kernel named X was found` (runtime) | Severe spill or wrong AOT target | Check spill warnings; verify device target matches hardware |
| `kineto_LIBRARY-NOTFOUND` warning | PyTorch CMake looking for Kineto | Harmless; ignore |
| `-doubleGRF` silently ignored | Passed as top-level flag | Must be inside `-Xs "... -options -doubleGRF"` |

### Windows-Specific: setvars.bat Hangs

`setvars.bat` spawns persistent background processes. If launched via
`Start-Process -Wait`, it hangs indefinitely. Use a poll-based approach:

1. Batch script redirects output to a log file and writes `===FINISHED===` at end
2. Launch with `Start-Process` (no `-Wait`)
3. Poll the log file for the marker
4. Force-kill the process tree once found

### Windows-Specific: `find` vs `find.exe`

In Git Bash, bare `find` resolves to Unix `find` (filesystem crawler), not Windows
`find.exe` (text search). This can recursively scan the entire C: drive. Always use
`%SystemRoot%\System32\find.exe /c` or avoid the `find` command entirely.

### Linux-Specific: doubleGRF Missing from Device-Link

If SDP kernels show ~9x slowdown (e.g., 9 TFLOPS instead of 80 TFLOPS on BMG),
check `build.ninja` for the device-link step:

```bash
grep doubleGRF build/temp.*/build.ninja
```

If `sycl_dlink_post_cflags` is missing doubleGRF, patch `esimd_build_extention.py`
to propagate compile flags to the device-link step.

### Linux-Specific: SYCL .sycl File Type Conventions

- Use `at::ScalarType` not `torch::ScalarType` in `.sycl` files (required for
  SYCL compilation context)
- Kernel headers need `#define FP32_MIN` and
  `using namespace sycl::ext::intel::experimental::esimd`
