#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# build_scalar.sh — compile esimd_q4k_gemv_scalar_probe (standard 128 GRF —
#   memory-bound GEMV; no doubleGRF per esimd-quantized-gemv/SKILL.md).
cd "$(dirname "$0")"
ONEAPI_ROOT="${ONEAPI_ROOT:-/opt/intel/oneapi}"
# shellcheck disable=SC1090
if ! source "$ONEAPI_ROOT/setvars.sh" --force >/dev/null 2>&1; then
  echo "ERROR: setvars.sh failed to source (ONEAPI_ROOT=$ONEAPI_ROOT)" >&2
  exit 1
fi
set -euo pipefail
DEVICE="${1:-bmg}"
echo "=== Compiling esimd_q4k_gemv_scalar_probe.exe (-device $DEVICE) ==="
icpx esimd_q4k_gemv_scalar_probe.cpp -o esimd_q4k_gemv_scalar_probe.exe \
  -fsycl -fsycl-targets=spir64_gen -Xs "-device $DEVICE" -O2
echo "=== BUILD OK: ./esimd_q4k_gemv_scalar_probe.exe ==="
