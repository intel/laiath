#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ============================================================
# launch_env.sh — PyTorch XPU / oneAPI environment bootstrap (Linux)
# Linux port of launch_pytorch_xpu.bat. Sources the oneAPI
# environment (PATH: icpx/ocloc/...), pins device 0 (xpu0-only
# scope — the current supported scope), then runs
# the given command.
#
# Usage: launch_env.sh [command...]      (no command -> python3)
#   ONEAPI_ROOT=/opt/intel/oneapi (auto-detected, overridable)
#   ZE_AFFINITY_MASK / SYCL_DEVICE_FILTER / TORCH_XPU_ARCH_LIST
#   are pre-set but overridable by the caller's environment.
#   CONDA_PREFIX=<python_env> — the CALLER-PROVIDED env from
#   INPUT_CONTRACT.meta.pipeline.paths.python_env (torch/oneAPI alignment
#   is the caller's responsibility; see the schema description for the
#   reference pairing).
#   KEEP_ONEAPI_LIBS=1  -> keep setvars.sh's LD_LIBRARY_PATH
#                          (for running STANDALONE ULT binaries
#                          linked against the oneAPI runtime).
#
# CRITICAL Linux/Windows difference (why we do NOT mirror the
# .bat's PATH approach): on Windows torch needs oneAPI runtime
# DLLs added to PATH. On Linux the torch XPU wheel bundles its
# own runtime (pip intel-sycl-rt, libur_loader.so.1), and if
# setvars.sh's oneAPI 2025.3 lib dirs shadow it on
# LD_LIBRARY_PATH, torch fails at import with
#   undefined symbol: urEnqueueCooperativeKernelLaunchExp,
#   version LIBUR_LOADER_0.12
# (verified: the pip wheel's runtime and oneAPI's libs clash on
# LD_LIBRARY_PATH). Hence: PATH from setvars, LD_LIBRARY_PATH
# restored to the caller's value unless KEEP_ONEAPI_LIBS=1.
# KMP_DUPLICATE_LIB_OK is Windows-only (torch's libiomp5md.dll);
# Linux duplicate-lib handling is the loader's job.
# ============================================================
# NOTE: no `set -euo pipefail` until AFTER the setvars.sh source —
# setvars.sh is not safe under `set -u`/`pipefail` (it touches
# unset vars) and can abort the whole shell mid-source.

# --- oneAPI root (auto-detect, overridable) ------------------
if [ -z "${ONEAPI_ROOT:-}" ]; then
  if [ -d /opt/intel/oneapi ]; then
    ONEAPI_ROOT=/opt/intel/oneapi
  elif [ -d "$HOME/intel/oneapi" ]; then
    ONEAPI_ROOT="$HOME/intel/oneapi"
  else
    echo "[FAIL] oneAPI not found — set ONEAPI_ROOT" >&2
    exit 1
  fi
fi
export ONEAPI_ROOT

# --- source the oneAPI environment (PATH only, see header) ----
SETVARS="$ONEAPI_ROOT/setvars.sh"
if [ ! -f "$SETVARS" ]; then
  echo "[FAIL] $SETVARS not found" >&2
  exit 1
fi
PATH_BEFORE="$PATH"
CONDA_PREFIX_BEFORE="${CONDA_PREFIX:-}"
LD_LIBRARY_PATH_BEFORE="${LD_LIBRARY_PATH:-}"
# shellcheck disable=SC1090
if ! source "$SETVARS" --force >/dev/null 2>&1; then
  echo "[FAIL] setvars.sh failed to source" >&2
  exit 1
fi

set -euo pipefail

if [ "${KEEP_ONEAPI_LIBS:-0}" != "1" ]; then
  # torch wheel bundles its own runtime — restore the caller's PATH,
  # CONDA_PREFIX (setvars.sh OVERWRITES it with intelpython's base, whose
  # libur_loader.so.0 0.11.10 predates the LIBUR_LOADER_0.12 versioned
  # symbol torch's 2025.2.1 runtime requires) and LD_LIBRARY_PATH.
  export PATH="$PATH_BEFORE"
  if [ -n "$CONDA_PREFIX_BEFORE" ]; then
    export CONDA_PREFIX="$CONDA_PREFIX_BEFORE"
  else
    unset CONDA_PREFIX
  fi
  if [ -n "$LD_LIBRARY_PATH_BEFORE" ]; then
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH_BEFORE"
  else
    unset LD_LIBRARY_PATH
  fi
fi

# --- device pinning: xpu0 only (current scope) ---------------
# Multiple identical GPUs may be present; the pipeline supports device 0 only.
export ZE_AFFINITY_MASK="${ZE_AFFINITY_MASK:-0}"
export SYCL_DEVICE_FILTER="${SYCL_DEVICE_FILTER:-level_zero:gpu}"
export ZES_ENABLE_SYSMAN="${ZES_ENABLE_SYSMAN:-1}"
export USE_XPU="${USE_XPU:-1}"

# --- torch build/runtime knobs --------------------------------
# BMG (B60) AOT arch string for torch extension builds;
# harmless at runtime (prebuilt torch 2.9.1+xpu ignores it).
export TORCH_XPU_ARCH_LIST="${TORCH_XPU_ARCH_LIST:-bmg-g21}"

# --- LD_LIBRARY_PATH: prepend active conda env lib dir --------
# torch's .so deps live in the conda env's lib; oneAPI libs are
# deliberately NOT on the path in torch mode (see header).
if [ -n "${CONDA_PREFIX:-}" ] && [ -d "$CONDA_PREFIX/lib" ]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi

# --- diagnostics ------------------------------------------------
echo "env: oneAPI=$ONEAPI_ROOT conda=${CONDA_PREFIX:-none} python3=$(command -v python3 || echo MISSING)"
echo "device: ZE_AFFINITY_MASK=$ZE_AFFINITY_MASK SYCL_DEVICE_FILTER=$SYCL_DEVICE_FILTER"
if [ "${KEEP_ONEAPI_LIBS:-0}" = "1" ]; then
  echo "runtime: oneAPI libs on LD_LIBRARY_PATH (standalone-ULT mode)"
else
  echo "runtime: pip/conda torch libs only (torch mode)"
fi
if command -v icpx >/dev/null 2>&1; then
  echo "  [OK] icpx on PATH"
else
  echo "  [FAIL] icpx NOT on PATH"
fi

# --- run the provided command ------------------------------------
if [ $# -eq 0 ]; then
  exec python3
fi
exec "$@"
