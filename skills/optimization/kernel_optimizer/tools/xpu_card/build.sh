#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ============================================================================
# build.sh — compile xpu_card (Linux only: maps SYCL GPU index -> DRM card).
#   usage: build.sh
#   output: ./xpu_card.exe (ELF; name kept for parity with the other probes)
# ============================================================================
cd "$(dirname "$0")"

ONEAPI_ROOT="${ONEAPI_ROOT:-/opt/intel/oneapi}"
# shellcheck disable=SC1090
if ! source "$ONEAPI_ROOT/setvars.sh" --force >/dev/null 2>&1; then
  echo "ERROR: setvars.sh failed to source (ONEAPI_ROOT=$ONEAPI_ROOT)" >&2
  exit 1
fi
set -euo pipefail

echo "=== Compiling xpu_card.exe ==="
icpx -fsycl xpu_card.cpp -o xpu_card.exe -O2
echo "=== BUILD OK: ./xpu_card.exe ==="
