---
name: kernel_xpu_integration
description: >
  Use this skill when setting up, building, testing, or debugging a PyTorch + SYCL/oneDNN
  C++ kernel extension project targeting Intel XPU (Xe2: Lunar Lake/LNL, Battlemage/BMG; Arc) on Windows. Xe2 is the GPU architecture; LNL and BMG are product names.
  Covers the full integration workflow: conda environment setup with proxy handling,
  PyTorch XPU wheel installation, oneDNN pip packages, oneAPI compiler (icx/icpx) configuration,
  CMake/Ninja/scikit-build builds producing .pyd Python extensions, ur_api.h shim workarounds,
  ESIMD DLL compilation with doubleGRF for Flash Attention SDP kernels,
  and running correctness + performance tests (FP8, FP16, BF16 GEMM kernels, SDP attention).
  Use whenever the user mentions lightx2v_kernel_xpu, XPU kernel builds, PyTorch XPU extension
  compilation, oneDNN matmul integration, FP8 quantized GEMM testing, ESIMD SDP kernel
  integration, Flash Attention on Intel GPU, or any conda+oneAPI+PyTorch+SYCL build pipeline
  on Windows.
---

# Kernel XPU Integration

This skill captures the full workflow for building and testing SYCL/oneDNN C++ kernel
extensions that integrate with PyTorch on Intel XPU (Windows). The reference project is
`lightx2v_kernel_xpu`, which implements:
- FP8 (E4M3) and INT4 quantized GEMM kernels via oneDNN's matmul primitive
- ESIMD Flash Attention SDP kernels (FP16, BF16, BF16io) via a separate DLL with doubleGRF
All exposed to Python through pybind11.

## Project Structure

```
lightx2v_kernel_xpu/
├── CMakeLists.txt          # Build config: IntelSYCL, Torch, PythonExtensions, oneDNN, ESIMD DLL
├── build.bat               # Windows build script (cmake + ninja)
├── csrc/
│   ├── entry.cpp           # pybind11 module definition (PYBIND11_MODULE)
│   ├── onednn.cpp          # W4A16 INT4 GEMM via oneDNN
│   ├── onednn_fp8.cpp      # W8A16 FP8_E4M3 GEMM via oneDNN
│   ├── sdp.cpp             # PyTorch wrapper for ESIMD SDP kernels
│   ├── sdp_kernels.h       # DLL import declarations for SDP functions
│   └── utils.h             # SYCL queue helper (c10::xpu::getCurrentXPUStream)
├── lgrf_uni/               # ESIMD SDP DLL source (compiled with doubleGRF)
│   ├── esimd_kernel_api.h  # Export/import macros (__declspec(dllexport/dllimport))
│   ├── sdp_kernels.cpp     # DLL entry: exports sdp_fp16, sdp_bf16, sdp_bf16io
│   ├── build.bat           # icpx build with -doubleGRF flag
│   └── single_kernels/     # Flash attention kernel headers
│       ├── flash.attn.b.mha128.fp16.opt.h
│       ├── flash.attn.b.mha128.bf16.h
│       └── flash.attn.b.mha128.bf16io.h
├── includes/
│   └── ur_api.h            # Auto-generated shim (CMake creates this)
├── test_fp8.py             # oneDNN GEMM correctness + benchmark
├── test_sdp.py             # SDP correctness + perf + roofline
├── test_linear.py          # Additional test (INT4 quick check)
├── onednn_ult/             # Pure C++ oneDNN ULT (no PyTorch dependency)
│   ├── test_onednn.cpp     # FP8/INT4 matmul correctness + perf tests
│   ├── build.bat           # icpx build (links dnnl.lib)
│   ├── run_ult.bat         # Build + run with logging
│   └── run_ult.ps1         # PowerShell polling wrapper
└── build/
    └── sycl_kernels.cp311-win_amd64.pyd  # Built output
```

## Environment Setup

### Prerequisites
- **Miniforge3** (or Mambaforge/Miniconda) installed
- **Intel oneAPI Base Toolkit 2025.2** installed (provides `icx` compiler and SYCL runtime)
  - Default location: `C:\Program Files (x86)\intel\oneAPI\`
  - setvars.bat must be callable

### Proxy Configuration 
If behind a corporate proxy, set these before any network operations:
```batch
set HTTPS_PROXY=http://<your-proxy-host>:<port>
set HTTP_PROXY=http://<your-proxy-host>:<port>
```
For conda specifically, these env vars are respected automatically. For pip, they are
also respected. The key gotcha: when spawning subprocesses (e.g., `Start-Process` in
PowerShell), the proxy env vars must be set in the parent process environment, not just
passed as arguments.

### Step-by-Step Setup

1. **Create conda environment** (Python 3.11 to match cp311 .pyd):
   ```
   conda create -n lightx2v_kernel python=3.11 -y
   conda activate lightx2v_kernel
   ```

2. **Install build tools**:
   ```
   pip install cmake scikit-build setuptools==72
   conda install -c conda-forge ninja -y
   ```
   - `setuptools==72` is pinned — newer versions may break scikit-build compatibility
   - `ninja` from conda-forge (not pip) to get the Windows binary

3. **Install PyTorch XPU**:
   ```
   pip install --no-cache-dir torch==2.9.1+xpu torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
   ```
   This pulls in all Intel runtime dependencies: intel-sycl-rt, dpcpp-cpp-rt,
   intel-opencl-rt, onemkl-sycl-*, mkl, tbb, etc.

4. **Install oneDNN**:
   ```
   pip install onednn==2025.2.0 onednn_devel==2025.2.0
   ```
   - `onednn` provides the runtime library (dnnl.dll)
   - `onednn_devel` provides headers and import library (dnnl.lib)
   - These install into conda env's `Library/lib/` and `Library/include/`

5. **Initialize oneAPI environment and build**:
   ```batch
   call "C:\Program Files (x86)\intel\oneAPI\setvars.bat"
   build.bat
   ```
   The build produces `sycl_kernels.cp311-win_amd64.pyd` which gets copied to the
   project root for direct import.

## Build System Details

### CMakeLists.txt Key Points

- **Compiler**: `icx` (IntelLLVM 2025.2.0) with C++20 standard
- **Generator**: Ninja (via `-GNinja`)
- **Find packages**: IntelSYCL, Torch, Python, PythonExtensions
- **SYCL integration**: `add_sycl_to_target()` for SYCL source files
- **Link libraries**: torch, torch_python, dnnl, esimd_lgrf_lib (imported .lib)

### ur_api.h Shim Problem

Conda's Python environment ships its own `ur_api.h` at `<env>/include/ur_api.h` that
conflicts with oneAPI's version. The oneAPI 2025.x compiler headers require symbols
(e.g., `UR_CONTEXT_INFO_ATOMIC_FENCE_SCOPE_CAPABILITIES`) not present in conda's copy.

The CMakeLists.txt solves this by:
1. Generating a shim `includes/ur_api.h` that `#include`s the compiler's version
2. Injecting `/I"includes/"` into `CMAKE_CXX_FLAGS` (flags appear before includes)
3. Also using `target_include_directories(BEFORE)` for the compiler's own include paths

If you see `ur_api.h` related compilation errors, this is the likely cause.

### ESIMD DLL Build (`lgrf_uni/build.bat`)

The SDP kernels are compiled as a separate DLL because they require the `-doubleGRF`
compiler flag, which would affect all code in the compilation unit. The DLL is built
with AOT compilation targeting BMG:

```batch
icpx sdp_kernels.cpp -shared -o esimd.unify.lgrf.dll -DBUILD_ESIMD_KERNEL_LIB \
    -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg -options -doubleGRF"
```

This produces both `esimd.unify.lgrf.dll` (runtime) and `esimd.unify.lgrf.lib` (import
library for linking). The PYD's CMakeLists.txt references the import library:
```cmake
add_library(esimd_lgrf_lib STATIC IMPORTED)
set_target_properties(esimd_lgrf_lib PROPERTIES
    IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/lgrf_uni/esimd.unify.lgrf.lib")
target_link_libraries(${MODULE_NAME} ... esimd_lgrf_lib)
```

**Build order**: DLL must be built before PYD. The `build_and_test.bat` handles this.

**Incremental build**: `build_and_test.bat` skips DLL AOT recompilation if
`esimd.unify.lgrf.dll` already exists (delete it to force rebuild). PYD uses
ninja incremental build (no `rmdir /s /q build`).

**CRITICAL: `find` vs `find.exe` on Windows Git Bash**: Never use bare `find` in
batch scripts that may be invoked through Git Bash — `find /c "pattern"` (Windows
text search) gets intercepted by Unix `find` (filesystem crawler), which recursively
scans the entire C: drive with permission errors. Either use the full path
`%SystemRoot%\System32\find.exe /c` or avoid `find` entirely. The same applies to
`sort`, `type`, and other commands that exist in both Windows and Unix.

### build.bat Mechanics

```batch
# Discovers scikit-build and torch paths via Python
# Runs cmake with:
#   -GNinja
#   -DCMAKE_BUILD_TYPE=Release
#   -DCMAKE_MODULE_PATH=<scikit-build>/resources/cmake
#   -DCMAKE_PREFIX_PATH=<torch>
#   -DCMAKE_CXX_COMPILER=icx
#   -DCMAKE_CXX_STANDARD=20
# Then: cmake --build build --config Release -j
# Then: copy build\*.pyd .
```

### Known Build Warning
CMake may warn about `kineto_LIBRARY-NOTFOUND` — this is harmless and comes from
PyTorch's CMake config looking for the Kineto profiling library.

## Kernel Architecture

### oneDNN Quantized GEMM

For detailed oneDNN programming patterns (FP8, INT4, scale masks, bias fusion),
see the **`onednn-fp8-gemm`** skill. Key points for this integration project:

- FP8 GEMM: `sycl_kernels.onednn_w8a16_fp8(x, qweight, scales, bias)` in `onednn_fp8.cpp`
- INT4 GEMM: `sycl_kernels.onednn_w4a16(x, weight, scales, zeros, bias)` in `onednn.cpp`
- Both FP16×FP8 and BF16×FP8 have JIT kernels on BMG (oneDNN 2025.2)
- Standalone C++ ULT: `onednn_ult/test_onednn.cpp` validates all patterns without PyTorch

### ESIMD SDP Flash Attention (DLL-based)

Three non-causal Flash Attention variants compiled as a separate DLL (`esimd.unify.lgrf.dll`)
with doubleGRF enabled. The DLL is built with `icpx -fsycl -fsycl-targets=spir64_gen
-Xs "-device bmg -options -doubleGRF"`.

**Architecture**:
- DLL exports 3 `extern "C"` functions: `sdp_fp16`, `sdp_bf16`, `sdp_bf16io`
- PYD links against the import library (`.lib`) and dynamically loads the DLL at runtime
- The DLL must be in the same directory as the PYD or on PATH

**Kernel variants**:
- **FP16 opt**: FP16 Q/K/V, FP16 DPAS, barrier+interleave optimization
- **BF16 pure**: BF16 Q/K/V, BF16 DPAS for both QK and SxV
- **BF16io**: BF16 input/output, hybrid — BF16 DPAS for QK, FP16 DPAS for SxV
  (best performer, ~4% faster than FP16 opt)

**Tensor layout**: Input/output is `[B, L, H, D]` (B=1). The kernel internally uses
`[L, H, D]` contiguous — `squeeze(0)` on `[B, L, H, D]` gives this directly with
zero copy. **Do NOT use `[B, H, L, D]`** — that requires permute+contiguous which
adds ~5% overhead (2ms on 16Kx16K). PyTorch SDPA uses `[B, H, L, D]`, so tests
must convert between layouts for the reference comparison.

**nd_range**: `({H_q * 16, q_blocks}, {16, 1})` where `q_blocks = (activationLength + 255) / 256`.
- dim 0 = heads (group(0) = headIdx, local_id(0) = thread 0..15)
- dim 1 = sequence blocks (group(1) = seq block index)
- Each workgroup: 16 threads processing 256 Q positions for one head

**normAlpha**: `float[H * 128]` buffer passed to kernels. Set to all 1.0f for
standard attention. The 1/sqrt(128) scaling is hardcoded in the kernel as
`matMulQuantCoeff = 0.08838834764831844f`.

**Namespace requirements** for DLL source: Must include:
```cpp
using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd::xmx;        // for dpas()
using namespace sycl::ext::intel::experimental::esimd; // for 2d mem access
```

### Python API

```python
import sycl_kernels

# FP8 GEMM
output = sycl_kernels.onednn_w8a16_fp8(x, qweight, scales, bias=None)
# x:       [M, K]  FP16/BF16
# qweight: [N, K]  float8_e4m3fn
# scales:  [N, 1]  FP32 (or [N] — the kernel squeezes to 1D internally)
# bias:    [N]     same dtype as x (optional)
# returns: [M, N]  same dtype as x

# INT4 GEMM
output = sycl_kernels.onednn_w4a16(x, weight, scales, zeros, bias=None)

# SDP Flash Attention (non-causal, head_dim=128)
output = sycl_kernels.sdp_fp16(Q, K, V)     # FP16 optimized
output = sycl_kernels.sdp_bf16(Q, K, V)     # BF16 pure
output = sycl_kernels.sdp_bf16io(Q, K, V)   # BF16io hybrid (fastest)
# Q: [B, L_q, H_q, 128]    FP16 or BF16  (B=1, contiguous)
# K: [B, L_kv, H_kv, 128]  FP16 or BF16
# V: [B, L_kv, H_kv, 128]  FP16 or BF16
# returns: [B, L_q, H_q, 128]  same dtype as input
# NOTE: Layout is [B, L, H, D], NOT [B, H, L, D]. Zero-copy to kernel's [L, H, D].
```

## Testing

### test_fp8.py

Tests three LightX2V attention/FFN shapes:
- `[512, 4096, 4096]` — attention to_q/k/v/out
- `[512, 10240, 4096]` — FFN up-proj
- `[512, 4096, 10240]` — FFN down-proj

**Correctness tests** (threshold: rel_rms < 0.05):
- FP16 × FP8 vs FP16 × FP16 reference
- BF16 × FP8 vs BF16 × BF16 reference
- Bias correctness (FP16 and BF16)

**Performance benchmarks** (10 iterations, 10 warmup):
- oneDNN FP8 kernel vs native dequant+GEMM
- Reports ms/iter, TFLOPS, rel_rms, and speedup factor

### Expected Results (Battlemage/PTL)
- FP16 correctness: rel_rms ~0.026, all PASS
- BF16 correctness: rel_rms ~0.027, all PASS
- Bias correctness: rel_rms ~0.031, all PASS
- FP16 benchmark: 104-116 TFLOPS, 4.3-4.7x speedup over native
- BF16 benchmark: 80-92 TFLOPS, 3.4-3.9x speedup over native

### test_sdp.py

Tests ESIMD Flash Attention SDP kernels (non-causal, MHA, head_dim=128, H=32).
See the "ESIMD SDP Flash Attention" section above for full correctness/performance tables.

**Correctness** (rel_rms vs PyTorch SDPA on XPU, threshold < 0.05):

| Config | FP16 | BF16 | BF16io |
|--------|------|------|--------|
| 512x512 | 0.0009 | 0.0074 | 0.0027 |
| 1Kx1K | 0.0012 | 0.0100 | 0.0029 |
| 14Kx512 | 0.0009 | 0.0074 | 0.0027 |
| 14Kx14K | 0.0174 | 0.0388 | 0.0177 |

**Performance** (B=1, H=32, D=128, BMG, [B,L,H,D] layout):

| Config | FP16 opt | BF16 | BF16io | torch SDPA FP16 | torch SDPA BF16 |
|--------|----------|------|--------|-----------------|-----------------|
| 8Kx8K | 10.0ms / 110 TFLOPS / 81% | 11.3ms / 97 TFLOPS / 72% | 9.5ms / 115 TFLOPS / 85% | 14.5ms / 76 TFLOPS / 56% | 14.0ms / 79 TFLOPS / 58% |
| 8Kx16K | 19.6ms / 112 TFLOPS / 83% | 22.5ms / 98 TFLOPS / 73% | 19.0ms / 116 TFLOPS / 86% | 28.9ms / 76 TFLOPS / 56% | 27.7ms / 79 TFLOPS / 59% |
| 14Kx512 | 1.4ms / 86 TFLOPS / 64% | 1.4ms / 82 TFLOPS / 61% | 1.2ms / 95 TFLOPS / 71% | 1.8ms / 65 TFLOPS / 48% | 1.8ms / 66 TFLOPS / 49% |
| 14Kx14K | 29.1ms / 111 TFLOPS / 82% | 33.1ms / 97 TFLOPS / 72% | 27.8ms / 116 TFLOPS / 86% | 39.8ms / 81 TFLOPS / 60% | 39.6ms / 82 TFLOPS / 60% |
| 16Kx16K | 39.4ms / 112 TFLOPS / 83% | 44.8ms / 98 TFLOPS / 73% | 37.8ms / 116 TFLOPS / 86% | 57.0ms / 77 TFLOPS / 57% | 54.8ms / 80 TFLOPS / 60% |

**Roofline** (BMG: 135 TFLOPS FP16 peak):
- Large shapes (8K+) are compute-bound: FP16 81-83%, BF16io 85-86% of peak
- Short KV (14Kx512): lower efficiency (64-71%) due to smaller compute-to-overhead ratio
- ESIMD kernels are 1.3-1.5x faster than torch SDPA across all shapes
- BF16io is consistently the fastest variant

## Troubleshooting & Windows Shell Execution Notes

Network/proxy/build/runtime troubleshooting plus Windows `setvars.bat` polling (`Start-Process` without `-Wait`, `===FINISHED===` marker, process-tree cleanup) and `cmd.exe` log redirection patterns live in [`references/troubleshooting-and-shell-notes.md`](references/troubleshooting-and-shell-notes.md).

## Assets

Code files from the reference project `lightx2v_kernel_xpu`:

| Asset | Description |
|-------|-------------|
| `assets/CMakeLists.txt` | Build config: IntelSYCL, Torch, PythonExtensions, oneDNN, ESIMD DLL import |
| `assets/build_and_test.bat` | Full build+test script: DLL AOT, PYD build, test execution |
| `assets/run_build_test.ps1` | PowerShell polling wrapper for setvars.bat hang workaround |
| `assets/sdp.cpp` | PyTorch C++ wrapper for ESIMD SDP kernels ([B,L,H,D] layout) |
| `assets/onednn_fp8.cpp` | FP8 GEMM wrapper (FP16/BF16 x FP8_E4M3 via oneDNN) |
| `assets/test_sdp.py` | SDP correctness + perf + roofline benchmark |
| `assets/test_fp8.py` | oneDNN FP8 GEMM correctness + perf benchmark |
| `assets/conda_env.txt` | Conda environment spec (pip freeze output) |

## References

| File | Contents |
|------|----------|
| `references/build-pipeline.md` | Step-by-step build pipeline: conda setup, oneAPI init, CMake/ninja, DLL AOT |
| `references/sdp-performance.md` | Full SDP benchmark tables: FP16/BF16/BF16io across all tested shapes |
| `references/windows-automation.md` | setvars.bat hang fix, find vs find.exe, incremental build patterns |

## Related Skills

| Skill | When to use |
|-------|-------------|
| `onednn-fp8-gemm` | oneDNN quantized GEMM programming (FP8, INT4, scale masks, API patterns) |
| `esimd-fp16-gemm` | Writing/optimizing raw ESIMD GEMM kernels (DPAS, tile patterns, GRF) |
| `sdp-kernels` | Flash Attention SDP kernel internals (optimization, decode, GQA) |
| `sycl-esimd-build` | SYCL ESIMD compile commands, flags, spill detection |
