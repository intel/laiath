#!/usr/bin/env bash
# Build the Layout-B load check and the bandwidth probe from this directory (oneAPI DPC++ 2025+, Xe2).
set -e
cd "$(dirname "$0")"
ONEAPI=${ONEAPI:-/opt/intel/oneapi/setvars.sh}
[ -n "$CMPLR_ROOT" ] || source "$ONEAPI" >/dev/null 2>&1
DEV=${DEV:-bmg}
icpx -fsycl -O2 -std=c++17 -fsycl-targets=spir64_gen -Xs "-device $DEV" layout_b_check.cpp -o layout_b_check
icpx -fsycl -O3 -std=c++17 -fsycl-targets=spir64_gen -Xs "-device $DEV" layout_probe.cpp -o layout_probe
echo built: layout_b_check, layout_probe
