#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Run on a box with two GPUs that have PCIe P2P between them. GPUS selects them (default 0,1).
set -e
cd "$(dirname "$0")"
ONEAPI=${ONEAPI:-/opt/intel/oneapi/setvars.sh}
[ -n "$CMPLR_ROOT" ] || source "$ONEAPI" >/dev/null 2>&1
export ONEAPI_DEVICE_SELECTOR=level_zero:${GPUS:-0,1}
for m in 0 1; do                       # 0 = no communication, 1 = in-kernel all-reduce (dual tags)
  ./p2p_allreduce_demo 500 $m 1
  ./p2p_allreduce_demo 500 $m 64
done
./p2p_latency_probe 5000 0 64 0        # push ping-pong, 64 floats, no fence: one-way = round trip / 2
./p2p_latency_probe 5000 0 2048 2      # 2048 floats + system-scope release fence before the flag
