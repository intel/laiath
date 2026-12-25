#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ============================================================================
# build.sh — compile cache_probe from source (same recipe as ../bw_probe).
#   usage: build.sh [device]        (default: bmg — BMG die incl. B60/B70)
#   output: ./cache_probe.exe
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
echo "=== Compiling cache_probe.exe (-device $DEVICE) ==="
icpx cache_probe.cpp -o cache_probe.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device $DEVICE" -O2
echo "=== BUILD OK: ./cache_probe.exe ==="
