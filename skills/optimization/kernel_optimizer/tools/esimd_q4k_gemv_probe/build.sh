#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ============================================================================
# build.sh — compile esimd_q4k_gemv_probe from source (LGRF, matches the
#   production dpas_multirow asset's own build recipe: doubleGRF link flag +
#   256-GRF-per-thread IGC override).
#   usage: build.sh [device]        (default: bmg — BMG die incl. B60/B70)
#   output: ./esimd_q4k_gemv_probe.exe
# Needs the oneAPI env: source /opt/intel/oneapi/setvars.sh --force first
# ============================================================================
cd "$(dirname "$0")"

ONEAPI_ROOT="${ONEAPI_ROOT:-/opt/intel/oneapi}"
# shellcheck disable=SC1090
if ! source "$ONEAPI_ROOT/setvars.sh" --force >/dev/null 2>&1; then
  echo "ERROR: setvars.sh failed to source (ONEAPI_ROOT=$ONEAPI_ROOT)" >&2
  exit 1
fi
set -euo pipefail

DEVICE="${1:-bmg}"
export IGC_ExtraOCLOptions="-cl-intel-256-GRF-per-thread"
echo "=== Compiling esimd_q4k_gemv_probe.exe (-device $DEVICE, LGRF) ==="
icpx esimd_q4k_gemv_probe.cpp -o esimd_q4k_gemv_probe.exe \
  -fsycl -fsycl-targets=spir64_gen -Xs "-device $DEVICE -options -doubleGRF" -O2
echo "=== BUILD OK: ./esimd_q4k_gemv_probe.exe ==="
