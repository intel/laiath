#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Build the P2P demo and the latency probe from this directory (needs oneAPI DPC++ 2025+).
set -e
cd "$(dirname "$0")"
ONEAPI=${ONEAPI:-/opt/intel/oneapi/setvars.sh}
[ -n "$CMPLR_ROOT" ] || source "$ONEAPI" >/dev/null 2>&1
DEV=${DEV:-bmg}
for s in p2p_allreduce_demo p2p_latency_probe; do
  icpx -fsycl -O2 -std=c++17 -fsycl-targets=spir64_gen -Xs "-device $DEV" $s.cpp -o $s
done
echo built: p2p_allreduce_demo p2p_latency_probe
