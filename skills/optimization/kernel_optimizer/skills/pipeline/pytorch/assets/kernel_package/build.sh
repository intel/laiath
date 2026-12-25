#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ===========================================================================
# build.sh — Build sycl-kernels (PyTorch XPU ESIMD extension) — Linux port
# of build.bat (JIT-only approach: builds the standard-GRF .so; the doubleGRF
# AOT DLL step is skipped, kernels are JIT-compiled at runtime).
# ===========================================================================
# Requirements:
#   - conda env with a PyTorch XPU wheel (torch 2.9.1+xpu etc.); activate it
#     first (CONDA_ENV_DIR is auto-derived from CONDA_PREFIX, overridable).
#   - oneAPI 2025.3 at /opt/intel/oneapi (ONEAPI_ROOT overridable).
#   - ninja on PATH.
# Usage: bash build.sh            (run from this directory)
# Output: python/sycl_kernels/_ext.*.so
# NOTE: run torch processes via ../../launch_env.sh (torch mode keeps the
# pip runtime libs; oneAPI libs are kept HERE at build time so the link is
# consistent with icx 2025.3).
# NOTE: no `set -euo pipefail` until AFTER the setvars.sh source — setvars.sh
# is not safe under `set -u`/`pipefail` (it touches unset vars) and can abort
# the whole shell mid-source.
# ===========================================================================
cd "$(dirname "$0")"

# --- oneAPI env (kept for build-time link consistency with icx) -----------
ONEAPI_ROOT="${ONEAPI_ROOT:-/opt/intel/oneapi}"
if [ ! -f "$ONEAPI_ROOT/setvars.sh" ]; then
  echo "ERROR: $ONEAPI_ROOT/setvars.sh not found (set ONEAPI_ROOT)" >&2
  exit 1
fi
# shellcheck disable=SC1090
if ! source "$ONEAPI_ROOT/setvars.sh" --force >/dev/null 2>&1; then
  echo "ERROR: setvars.sh failed to source" >&2
  exit 1
fi

set -euo pipefail

# --- conda env with torch ------------------------------------------------
CONDA_ENV_DIR="${CONDA_ENV_DIR:-${CONDA_PREFIX:-}}"
if [ -z "$CONDA_ENV_DIR" ] || [ ! -x "$CONDA_ENV_DIR/bin/python" ]; then
  echo "ERROR: no conda env with torch — activate one or set CONDA_ENV_DIR" >&2
  exit 1
fi
PY_VER="$("$CONDA_ENV_DIR/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
TORCH_CMAKE="$CONDA_ENV_DIR/lib/python$PY_VER/site-packages/torch/share/cmake"
if [ ! -d "$TORCH_CMAKE" ]; then
  echo "ERROR: torch cmake config not found at $TORCH_CMAKE (torch installed in this env?)" >&2
  exit 1
fi

echo "============================================"
echo "SYCL ESIMD Kernel .so Build (JIT-only)"
echo "  oneAPI: $ONEAPI_ROOT  env: $CONDA_ENV_DIR  python: $PY_VER"
echo "============================================"

echo "[1/3] Configuring CMake..."
CMAKE_PREFIX_PATH="$TORCH_CMAKE" cmake -G Ninja -B build \
    -DCMAKE_C_COMPILER=icx \
    -DCMAKE_CXX_COMPILER=icx \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=20 \
    -DPython_EXECUTABLE="$CONDA_ENV_DIR/bin/python"

echo "[2/3] Building .so..."
cmake --build build --config Release

echo "[3/3] Installing into python/sycl_kernels/..."
mkdir -p python/sycl_kernels
# shellcheck disable=SC2086
find build -name '_ext*.so' -exec cp -f {} python/sycl_kernels/ \;

echo
echo "============================================"
echo "BUILD SUCCESSFUL"
echo "============================================"
ls -la python/sycl_kernels/_ext*.so
