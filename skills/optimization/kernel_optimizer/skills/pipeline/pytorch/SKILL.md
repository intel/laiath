---
name: pytorch-xpu-integration
description: >
  End-to-end PyTorch pipeline skill: building PyTorch with Intel XPU support,
  compiling custom SYCL ESIMD GPU kernels as a pip-installable package, and
  integrating them into measurement harnesses as optimized Solutions — the
  flashinfer-bench harness today, with vllm/sglang/transformers harnesses to
  follow on the same adapter pattern. Covers conda environment setup, PyTorch
  XPU (source build with oneAPI 2026.1 on Windows, or the torch 2.9.1+xpu
  wheel on Linux — JIT vs AOT strategies), doubleGRF/standard-GRF ESIMD
  kernel compilation, CMake+pybind11 extension packaging (.pyd on Windows /
  .so on Linux), and harness adapter wiring for automated benchmarking. Use
  this skill whenever the user needs to: set up a PyTorch XPU environment,
  build a custom SYCL ESIMD kernel extension package, integrate new GPU
  kernels into the pipeline's harness (flashinfer-bench today), or debug
  oneAPI/ocloc/JIT compilation issues on Windows or Linux.
---

# PyTorch-XPU Kernel Integration Pipeline (flashinfer-bench harness)

Complete pipeline for compiling PyTorch with Intel XPU support, building
custom SYCL ESIMD kernel extensions, and integrating them as optimized
Solutions into the measurement harness (FlashInfer-Bench today; vllm/
sglang/transformers harnesses are future work on the same slot). This is
the pipeline-side skill for `pipeline.type == "pytorch"`.

Targets: Windows boxes — Intel Arc B390 (XE3 PTL), oneAPI 2026.1.
Linux boxes — Intel Arc B60/B70 (Xe2 BMG), oneAPI 2025.3, torch 2.9.1+xpu
wheel, device xpu0 (see `assets/launch_env.sh` + `assets/kernel_package/build.sh`
for the Linux equivalents of the `.bat` recipes below; the Windows stage
scripts remain the reference recipe).

## Workflow Overview

```
┌─────────────────────────────────────────────────────┐
│ 1. Build PyTorch XPU from source                    │
│    build_pytorch_xpu.bat                            │
├─────────────────────────────────────────────────────┤
│ 2. Verify PyTorch XPU works                         │
│    launch_pytorch_xpu.bat test_pytorch_xpu.py       │
├─────────────────────────────────────────────────────┤
│ 3. Build custom SYCL ESIMD kernel package           │
│    kernel_package/build.bat                         │
├─────────────────────────────────────────────────────┤
│ 4. Test kernel integration                          │
│    launch_pytorch_xpu.bat test_kernel_integration.py│
├─────────────────────────────────────────────────────┤
│ 5. Wire into FlashInfer-Bench as Solution           │
│    Write adapter + register via BYOK TraceSet       │
├─────────────────────────────────────────────────────┤
│ 6. Run flashinfer-bench evaluation                  │
│    launch_pytorch_xpu.bat test_flashinfer_bench.py  │
└─────────────────────────────────────────────────────┘
```

---

## Stage 1: PyTorch XPU Source Build

### Prerequisites

- **oneAPI 2026.1** at `C:\Program Files (x86)\Intel\oneAPI\`
- **Visual Studio 2022** (Community or higher)
- **conda** (miniforge3)
- **Git** with submodule support

### Environment

```batch
conda create -y -n pytorch-xpu python=3.10
conda activate pytorch-xpu
pip install mkl-static mkl-include mkl-devel
pip install -r pytorch/requirements-build.txt
pip install -r pytorch/requirements.txt
```

### Git Submodules

PyTorch requires 37 git submodules. Initialize before building:

```bash
cd pytorch
git submodule sync --recursive
git submodule update --init --recursive
```

On Windows, use `--force` if submodules are partially initialized.
If the CMake submodule check blocks the build, create dummy `CMakeLists.txt`
+ `LICENSE` files in empty third_party directories.

### Build Configuration

| Variable | Value | Purpose |
|----------|-------|---------|
| `USE_XPU` | `1` | Enable Intel GPU |
| `USE_CUDA` | `0` | Disable CUDA |
| `USE_ROCM` | `0` | Disable ROCm |
| `USE_DISTRIBUTED` | `0` | Skip distributed (faster) |
| `USE_NCCL` | `0` | Skip NCCL |
| `XPU_ENABLE_KINETO` | `0` | Skip profiling (avoids PTI dep) |
| `TORCH_XPU_ARCH_LIST` | `none` | JIT-only (no ocloc AOT) |
| `CMAKE_PREFIX_PATH` | `%CONDA_PREFIX%\Library` | Find MKL, oneDNN |

### JIT vs AOT Compilation

**JIT mode** (recommended for development):
- `TORCH_XPU_ARCH_LIST=none` + custom `BuildFlags.cmake` patch
- Compiles SYCL to generic SPIR-V → JIT at runtime
- Build: ~1.5h, no ocloc bottleneck
- First kernel call triggers JIT (~few seconds per kernel type)

**AOT mode** (for production deployment):
- `TORCH_XPU_ARCH_LIST=ptl-h` (single target)
- Pre-compiles GPU kernels via ocloc → faster first inference
- Build: 3h+, ocloc may deadlock with too many parallel instances

**Critical patch** for JIT mode in `pytorch/third_party/torch-xpu-ops/cmake/BuildFlags.cmake`:

```cmake
if(AOT_TARGETS STREQUAL "none")
    set(SYCL_TARGETS_OPTION -fsycl-targets=spir64)     # ADD THESE
    list(APPEND SYCL_KERNEL_OPTIONS ${SYCL_TARGETS_OPTION})
    list(APPEND SYCL_DEVICE_LINK_FLAGS ${SYCL_TARGETS_OPTION})
    set(TORCH_XPU_ARCH_LIST "jit" PARENT_SCOPE)
endif()
```

Without this patch, `none` produces CPU-only build (no GPU support).

### Build

```batch
cd pytorch
python -m pip install --no-build-isolation -v -e .
```

Use `build_pytorch_xpu.bat` for a fully automated build.

### Runtime Launcher

PyTorch XPU requires oneAPI runtime DLLs. The launcher sources them:

```batch
launch_pytorch_xpu.bat [script.py]
```

Required DLL paths:
- `oneAPI\2026.1\bin\` — mkl_sycl_blas.6.dll, etc.
- `oneAPI\compiler\2026.1\bin\` — sycl9.dll, libmmd.dll
- `oneAPI\mkl\2026.1\bin\` — mkl_intel_thread.3.dll

### Common Build Issues

| Symptom | Cause | Fix |
|---------|-------|-----|
| ocloc processes at 0% CPU, build stuck | ocloc AOT deadlock | Kill processes, switch to JIT |
| `icx: error: gen compiler command failed` | ocloc not on PATH | Add ocloc vars.bat |
| `Submodule appears incomplete` | Submodules not init'd | `git submodule update --init --recursive --force` |
| `Could NOT find Pti` | Profiling tool missing | `XPU_ENABLE_KINETO=0` |
| `license-files must match` | Empty submodule dirs | Create dummy markers |
| OMP Error #15 | Duplicate OpenMP | `KMP_DUPLICATE_LIB_OK=TRUE` |

---

## Stage 2: Custom SYCL ESIMD Kernel Package

### Project Structure

```
kernel_package/
├── CMakeLists.txt                 # IntelSYCL + Torch + pybind11
├── build.bat                      # Full build: CMake configure + ninja
├── csrc/
│   ├── entry.cpp                  # PYBIND11_MODULE — op registrations
│   ├── sdp.cpp                     # Host-side PyTorch ↔ SYCL wrappers
│   ├── sdp_kernels.h              # DLL import decls (doubleGRF kernels)
│   └── utils.h                    # c10::xpu::getCurrentXPUStream helper
├── lgrf_uni/                      # doubleGRF kernel sources (separate DLL)
│   ├── sdp_kernels.cpp            # extern "C" ESIMD_API exports
│   ├── esimd_kernel_api.h         # dllexport/dllimport macros
│   └── single_kernels/
│       ├── vector_add_kernel.h    # Standard GRF example
│       └── fma_reduce_kernel.h    # doubleGRF example
├── python/sycl_kernels/
│   ├── __init__.py                # Package init + DLL loading
│   └── _ext.*.pyd                 # Built extension (copied by build)
└── test/
    └── test_kernels.py            # Correctness + perf tests
```

### Standard GRF vs DoubleGRF

| Aspect | Standard GRF | DoubleGRF |
|--------|-------------|-----------|
| GRF/thread | 8 KB (256 regs) | 16 KB (512 regs) |
| Compilation | into PYD via CMake | separate DLL via icx directly |
| Flag | (default) | `-Xs "-device ptl-h -options -doubleGRF"` |
| Use for | Element-wise, small kernels | Large tile ops, fused kernels |

**Never mix doubleGRF and standard GRF in the same translation unit.**

### Kernel Development Rules

- **Avoid `sycl::min` / `sycl::max` in ESIMD lambdas** — use ternary: `(a<b)?a:b`
- **Compile PYD with `/std:c++20`** — PyTorch headers need C++20 features
- **SYCL queue**: `c10::xpu::getCurrentXPUStream(device_idx).queue()`
- **ESIMD kernel annotation**: `[=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL { ... }`

### Building

```batch
cd kernel_package

# Step 1: Compile doubleGRF DLL (requires AOT, may be skipped for JIT)
cd lgrf_uni
icx.exe -fsycl -O2 -DBUILD_ESIMD_KERNEL_LIB ^
    -Xs "-device ptl-h -options -doubleGRF" ^
    -shared -o esimd.unify.lgrf.dll sdp_kernels.cpp

# Step 2: Build PYD
cd ..
set CMAKE_PREFIX_PATH=%CONDA_PREFIX%\Library;...\torch\share\cmake
cmake -G Ninja -B build -DCMAKE_CXX_COMPILER=icx.exe ^
    -DPython_EXECUTABLE=%CONDA_PREFIX%\python.exe
cmake --build build --config Release

# Step 3: Install
copy build\_ext.*.pyd python\sycl_kernels\
```

### Python Usage

```python
import sys
sys.path.insert(0, r'path\to\kernel_package\python')
import sycl_kernels._ext as ext

a = torch.randn(1000, device="xpu")
b = torch.randn(1000, device="xpu")
c = ext.vector_add(a, b)  # custom ESIMD kernel on XPU
```

---

## Stage 3: FlashInfer-Bench Integration

### Architecture

Custom kernels integrate into FlashInfer-Bench as **Solutions** that are
evaluated against **Definitions** with specific **Workloads**:

```
apply("my_kernel", args)  /  ApplyTable dispatch
    │
    ▼  [TraceSet-driven dispatch: persisted Definition + Workload + Solution]
Adapter.run_wrapper()
    │
    ├─ Extract tensors from args
    ├─ Normalize layout (HND ↔ NHD, dtype casts)
    ├─ Apply custom kernel via sycl_kernels._ext
    └─ Write back outputs (output, lse, ...)
```

### FlashInfer Operator Types

| Op Type | Variants | Key Axes |
|---------|----------|----------|
| `gqa_paged` | decode, prefill | num_qo_heads, num_kv_heads, head_dim, page_size |
| `gqa_ragged` | prefill | num_qo_heads, num_kv_heads, head_dim |
| `gemm` | — | m, n, k |
| `mla_paged` | decode, prefill | num_heads, qk_nope_head_dim, v_head_dim |
| `moe` | — | num_experts, top_k, intermediate_size |
| `rmsnorm` | — | hidden_size |
| `rope` | — | head_dim, rotary_dim |
| `dsa_paged` | decode, prefill | (linear / cascade attention) |
| `gdn` | chunked | (gated delta network) |

### Writing a FlashInfer Adapter

1. Create `flashinfer_bench/integration/flashinfer/adapters/my_op.py`
2. Implement:
   - `targets()` → list of `PatchSpec` identifying APIs to intercept
   - `make_wrapper(spec, orig)` → wrapped function that calls custom kernel
3. The wrapper must:
   - Check compatibility (dtype, layout, shape, page_size)
   - Normalize KV layout: FlashInfer uses HND, our kernel expects NHD
   - Call `flashinfer_bench.apply.apply()` with a definition-name resolver
   - Write back outputs via `write_back_outputs()`

### Running flashinfer-bench on XPU

```batch
launch_pytorch_xpu.bat test_flashinfer_bench_xpu.py
```

Test coverage:
- GQA decode SDP (paged, page_size=1/16/64, head_dim=64/128)
- GQA prefill SDP (causal, head_dim=64/128/256)
- GEMM (m=1..4096, edge-model FFN/QKV/lm_head sizes)
- Linear Attention (GLA/GDN: einsum-based KV state)
- Cascade Attention (DSA: coarse scoring + top-k)
- RMSNorm, RoPE

### Adding a New Kernel to FlashInfer-Bench

```python
# 1. Define the kernel in flashinfer-trace format
from flashinfer_bench.data import Definition, AxisVar, AxisConst, TensorSpec, DType
definition = Definition(
    name="my_custom_kernel_hd128",
    op_type="gqa_paged",
    axes={...},
    inputs={...},
    outputs={...},
    reference="""import torch\ndef run(...): ...""",
)

# 2. Create a Solution wrapping your custom kernel
from flashinfer_bench.data import Solution
solution = Solution(
    name="my_esimd_kernel_v1",
    definition="my_custom_kernel_hd128",
    kind="python",
    entry="my_kernel_module.run_kernel",
)

# 3. Register the Solution so apply() dispatches to it (BYOK / TraceSet)
#    The persistent registration convention is
#    docs/tutorials/bring-your-own-kernel.mdx in the flashinfer-bench repo:
#    append a PASSED execution Trace (Definition + Workload + Solution) to the
#    on-disk TraceSet; apply()'s ApplyTable then finds and dispatches to the
#    Solution. (The older PatchManager/PatchSpec interception mechanism this
#    file previously showed is superseded by that TraceSet-driven dispatch --
#    do NOT use it for new integrations.)
#    The workflow's integration_agent follows this exact path; see
#    workflow/knowledge/pytorch_pipeline.md's "Writing integration
#    code" section for the parameterized procedure.
```

---

## Stage 4: Device Targets Reference

| Architecture | `-device` flag | Products |
|---|---|---|
| Xe2 Battlemage | `bmg-g21`, `bmg` | Arc B380, B580 |
| Xe2 Lunar Lake | `lnl-m`, `lnl` | Core Ultra 200V |
| Xe3 Panther Lake-H | `ptl-h`, `ptl` | Arc B390 (XE3-PTL) |
| Xe3 Panther Lake-U | `ptl-u` | (iGPU) |
| Generic Xe2 | `xe2` | Any Xe2 GPU |
| Generic Xe3 | `xe3`, `xe3p` | Any Xe3 GPU |

Verify supported targets: `ocloc compile --help`

---

## Assets

All scripts under this skill directory are runnable:

| Asset | Description |
|-------|-------------|
| `assets/build_pytorch_xpu.bat` | Fully automated PyTorch XPU build (JIT mode) |
| `assets/launch_pytorch_xpu.bat` | Runtime launcher — sources oneAPI, sets DLL PATH |
| `assets/test_pytorch_xpu.py` | PyTorch XPU sanity (device, tensor, matmul, softmax, reduction) |
| `assets/test_flashinfer_bench_xpu.py` | FlashInfer-Bench integration test (all op types, edge sizes) |
| `assets/test_kernel_integration.py` | Custom kernel PYD loading + correctness test |
| `assets/kernel_package/` | Full SYCL ESIMD kernel extension project (CMake + pybind11) |

## References

- [PyTorch Intel GPU Build](https://github.com/pytorch/pytorch#intel-gpu-support)
- [FlashInfer-Bench](https://github.com/flashinfer-ai/flashinfer-bench)
- [FlashInfer-Trace Dataset](https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace)
- `kernel_optimizer/skills/kernel/` — ESIMD kernel development skills (SDP, GEMM, GEMV, etc.)
- `kernel_optimizer/skills/pipeline/` — Pipeline skills (this skill)
