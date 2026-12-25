#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ============================================================================
# run_ult.sh — run the golden ULT exe on Linux (xpu0-only scope)
# Linux counterpart of the Windows PowerShell run wrapper: sources the oneAPI
# runtime (the ULT is linked against it — KEEP_ONEAPI_LIBS semantics) and
# pins device 0 via ZE_AFFINITY_MASK=0. The box has 4 identical GPUs; the
# pipeline scope is device 0 only, so every ult.exe/probe invocation must be
# pinned — the default sycl::gpu_selector lands on level_zero:0, but an
# explicit mask makes the pin deterministic and prevents accidental
# multi-GPU usage.
#
# TP golden ULT (ult_framework_tp.cpp, platform.tp): set ZE_AFFINITY_MASK to
# platform.gpu_ids in rank order before calling (the default 0 below is the
# single-GPU scope). ULT_TIMEOUT_S bounds every run (see the end).
#
# Usage (from the scratch dir containing ult.exe):
#   bash run_ult.sh            (equivalent of ./ult.exe)
#   bash run_ult.sh profile    (pass through any args)
# ============================================================================
cd "$(dirname "$0")"

ONEAPI_ROOT="${ONEAPI_ROOT:-/opt/intel/oneapi}"
# shellcheck disable=SC1090
if ! source "$ONEAPI_ROOT/setvars.sh" --force >/dev/null 2>&1; then
  echo "RUN_ULT_ICPX_ENV_FAIL: setvars.sh failed to source" >&2
  exit 1
fi

export ZE_AFFINITY_MASK="${ZE_AFFINITY_MASK:-0}"
export SYCL_DEVICE_FILTER="${SYCL_DEVICE_FILTER:-level_zero:gpu}"
export ZES_ENABLE_SYSMAN=1

# Every run is bounded (default 900 s; ULT_TIMEOUT_S=0 disables): a candidate
# whose grid is not co-resident, or a TP peer that never writes, spins forever
# and would hold a shared card. Killing a spinning kernel can reset the GPU;
# after a RUN_ULT_TIMEOUT check the card's PCIe link (link_check.sh) before
# trusting the next number.
ULT_TIMEOUT_S="${ULT_TIMEOUT_S:-900}"
if [ "$ULT_TIMEOUT_S" = "0" ]; then
  exec ./ult.exe "$@"
fi
timeout --signal=KILL "$ULT_TIMEOUT_S" ./ult.exe "$@"
rc=$?
if [ $rc -eq 137 ]; then
  echo "RUN_ULT_TIMEOUT: ult.exe killed after ${ULT_TIMEOUT_S}s (hang: non-resident grid or a wait that never ends)"
fi
exit $rc
