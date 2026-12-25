# Packaging the Kernel Package

How to build and distribute SYCL ESIMD kernel packages. Windows uses
scikit-build-core to produce a pip-installable `.whl`. Linux uses
`setup_sycl.py install` for direct installation.

---

## Table of Contents

1. [Package Layout](#package-layout)
2. [Windows: pyproject.toml + scikit-build-core](#windows-pyprojecttoml--scikit-build-core)
3. [Linux: setup_sycl.py Install](#linux-setup_syclpy-install)
4. [Building the Wheel (Windows)](#building-the-wheel-windows)
5. [What Goes Into the Wheel](#what-goes-into-the-wheel)
6. [Installing and Verifying](#installing-and-verifying)
7. [Version Management](#version-management)
8. [Common Packaging Issues](#common-packaging-issues)

---

## Package Layout

The wheel contains the Python package and all native binaries:

```
sycl_kernels/
├── __init__.py              # Re-exports from _ext
├── _ext.cp311-win_amd64.pyd # Native extension (standard GRF kernels + host wrappers)
└── esimd.unify.lgrf.dll     # ESIMD DLL (doubleGRF kernels)
```

Both the PYD and DLL must be in the same directory for the DLL to load at runtime.
The `CMakeLists.txt` `install()` directives handle this:

```cmake
install(TARGETS ${MODULE_NAME} LIBRARY DESTINATION sycl_kernels)
install(FILES lgrf_uni/esimd.unify.lgrf.dll DESTINATION sycl_kernels)
```

---

## Windows: pyproject.toml + scikit-build-core

```toml
[build-system]
requires = [
    "scikit-build-core>=0.10",
    "torch>=2.7.0",
    "wheel",
]
build-backend = "scikit_build_core.build"

[project]
name = "sycl-kernels"
version = "0.0.1"
description = "SYCL ESIMD kernels for Intel XPU (Xe2/Xe3)"
readme = "README.md"
requires-python = ">=3.9"
dependencies = []

[tool.scikit-build]
cmake.build-type = "Release"
cmake.args = ["-GNinja"]
minimum-version = "build-system.requires"

wheel.py-api = "cp311"
wheel.license-files = []
wheel.packages = ["python/sycl_kernels"]

[tool.scikit-build.cmake.define]
CMAKE_CXX_COMPILER = "icx"
CMAKE_CXX_STANDARD = "20"
```

### Key Settings

| Setting | Value | Purpose |
|---------|-------|---------|
| `build-backend` | `scikit_build_core.build` | CMake-based Python package builder |
| `cmake.build-type` | `Release` | Optimization level |
| `cmake.args` | `["-GNinja"]` | Use Ninja generator for faster builds |
| `wheel.py-api` | `cp311` | Target Python 3.11 ABI |
| `wheel.packages` | `["python/sycl_kernels"]` | Python package source location |
| `CMAKE_CXX_COMPILER` | `icx` | Intel C++ compiler (SYCL-capable) |
| `CMAKE_CXX_STANDARD` | `20` | C++20 standard |

### Build Dependencies

- `scikit-build-core>=0.10`: bridges CMake builds into Python packaging
- `torch>=2.7.0`: needed at build time for Torch CMake modules and headers
- `wheel`: standard wheel building

---

## Linux: setup_sycl.py Install

On Linux, the package is installed directly into the conda environment via
`setup_sycl.py` rather than building a wheel.

### Install Command

```bash
conda activate vllm_xpu
source ~/intel/oneapi/setvars.sh --force
export TORCH_XPU_ARCH_LIST=bmg-g21

cd vllm-kernel-custom
python setup_sycl.py clean && python setup_sycl.py install
```

This compiles both extensions (`common_ops` and `common_ops_lgrf`) and installs
them into the active conda environment's `site-packages/`.

### What Gets Installed

| Extension | GRF mode | Contents |
|-----------|----------|----------|
| `common_ops.so` | Standard | 30+ ESIMD kernels, element-wise ops |
| `common_ops_lgrf.so` | doubleGRF | Flash Attention SDP (FP16/BF16/BF16io) |

Both extensions register ops into the same namespace via `TORCH_LIBRARY_FRAGMENT`.

### Verify Installation

```python
import torch
from vllm_kernel_custom import esimd_sdp_fp16
print("Linux kernel package installed and working")
```

### Building a Wheel on Linux (Optional)

If a distributable wheel is needed on Linux:

```bash
pip wheel . --no-build-isolation -w dist
```

Or use `python -m build --no-isolation` if `build` is installed.

---

## Building the Wheel (Windows)

### Prerequisites

Before building the wheel, the ESIMD DLL must already be compiled (Step 1 of the
build pipeline). The wheel build (Step 5) only runs CMake for the PYD and packages
everything together.

### Using pip wheel

```batch
REM Ensure oneAPI env and conda are active
conda activate lightx2v_kernel
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"

REM Set torch path for CMake
for /f "tokens=*" %%t in ('python -c "import torch; print(torch.__path__[0])"') do set CMAKE_PREFIX_PATH=%%t

REM Build the wheel
pip wheel . --no-build-isolation -w dist
```

**`--no-build-isolation`** is important: scikit-build-core injects `cmake>=3.22` as
a dynamic build requirement, but the `build` package may reject it if cmake is only
a system binary (not pip-installed). Skipping isolation avoids this check.

### Using the build.bat Pipeline

The `build.bat` script handles everything (Steps 1-5):

```batch
cd lightx2v_kernel_xpu
build.bat
```

The wheel appears in `dist/sycl_kernels-0.0.1-cp311-cp311-win_amd64.whl`.

---

## What Goes Into the Wheel

The wheel includes:

| File | Source | Size (typical) |
|------|--------|----------------|
| `sycl_kernels/__init__.py` | `python/sycl_kernels/__init__.py` | ~1 KB |
| `sycl_kernels/_ext.cp311-win_amd64.pyd` | CMake build output | ~500 KB |
| `sycl_kernels/esimd.unify.lgrf.dll` | icpx DLL build output | ~2-10 MB |
| Metadata | Auto-generated | ~1 KB |

The wheel does **not** include:
- SYCL runtime libraries (user must have oneAPI or PyTorch XPU installed)
- oneDNN runtime (user must have `pip install onednn`)
- PyTorch (listed as external dependency)

---

## Installing and Verifying

### Windows: Install Wheel

```bash
pip install dist/sycl_kernels-0.0.1-cp311-cp311-win_amd64.whl
```

```python
import sycl_kernels
import torch
x = torch.randn(16, 128, dtype=torch.float16, device='xpu')
# sycl_kernels.my_kernel(x)
print("sycl_kernels installed and working")
```

### Linux: Verify setup_sycl.py Install

```python
import torch
from vllm_kernel_custom import esimd_sdp_fp16
print("Linux kernel package installed and working")
```

### Runtime Dependencies (Both Platforms)

- PyTorch XPU (`torch` with XPU support)
- Intel SYCL runtime (from oneAPI or PyTorch XPU wheels)
- Intel GPU driver

---

## Version Management

Version is set in `pyproject.toml`:
```toml
[project]
version = "0.0.1"
```

For release builds, update this before building the wheel. The version appears
in the wheel filename: `sycl_kernels-{version}-cp311-cp311-{platform}.whl`.

---

## Common Packaging Issues

| Issue | Cause | Fix |
|-------|-------|-----|
| `cmake>=3.22` rejected | `build` package validates build deps | Use `--no-build-isolation` |
| DLL not found at import | DLL not co-located with PYD | Check `install()` in CMakeLists.txt copies both |
| Wrong Python ABI tag | `wheel.py-api` mismatch | Set to match your Python version (e.g., `cp311`) |
| `torch not found` during build | torch not in build env | Install torch before running `pip wheel` |
| Wheel too large | Debug symbols included | Ensure `cmake.build-type = "Release"` |
| Import error on different machine | Missing SYCL runtime | Install oneAPI or PyTorch XPU on target machine |
| `scikit-build-core` not found | Not installed | `pip install scikit-build-core>=0.10` |

### Platform Wheel Tags

The wheel is platform-specific (contains compiled binaries):
- Windows: `cp311-cp311-win_amd64`
- Linux: `cp311-cp311-linux_x86_64`

These wheels are **not** cross-platform. Build separately for each target OS.
