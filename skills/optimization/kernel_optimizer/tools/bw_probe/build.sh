#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ============================================================================
# build.sh — Linux port of build.bat: compile bw_probe from source.
#   usage: build.sh [device]        (default: bmg — BMG die incl. B60/B70)
#   output: ./bw_probe.exe (ELF; name kept for role-file parity)
# Needs the oneAPI env: source /opt/intel/oneapi/setvars.sh --force first
# (or set ONEAPI_ROOT). The Windows DLL-collection step has no Linux
# equivalent — the binary links the oneAPI runtime resolved at run time.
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
echo "=== Compiling bw_probe.exe (-device $DEVICE) ==="
icpx bw_probe.cpp -o bw_probe.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device $DEVICE" -O2
echo "=== BUILD OK: ./bw_probe.exe ==="
