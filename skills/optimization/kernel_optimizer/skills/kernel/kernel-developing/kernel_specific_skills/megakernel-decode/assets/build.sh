#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Build the probes from this directory (oneAPI DPC++ 2025+, Xe2).
set -e
cd "$(dirname "$0")"
ONEAPI=${ONEAPI:-/opt/intel/oneapi/setvars.sh}
[ -n "$CMPLR_ROOT" ] || source "$ONEAPI" >/dev/null 2>&1
DEV=${DEV:-bmg}
icpx -fsycl -O2 -std=c++17 -fsycl-targets=spir64_gen -Wno-deprecated-declarations -Wno-ignored-attributes -Xs "-device $DEV" sync_cost_probe.cpp -o sync_cost_probe
icpx -fsycl -O2 -std=c++17 -fsycl-targets=spir64_gen -fsyntax-only -x c++ handoff_check.cpp
echo built: sync_cost_probe, handoff primitives compile
