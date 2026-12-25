#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# build.sh <out> [flags]   e.g. ./build.sh v1 -DVAR=1   (VAR 0 = one-WG radix select, 1 = distributed, 2 = sync floor, 3 = 32K redundant select)
# SRCDIR = the patched csrc/xpu/qwen4_mono directory (it provides qsa.h, stages.h, decode.h and select_dist.h).
set -e
cd "$(dirname "$0")"
OUT=$1; shift
: "${SRCDIR:?set SRCDIR to the patched csrc/xpu/qwen4_mono directory}"
icpx -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg-g31-a0" \
  -std=c++20 -Wno-psabi -O3 -DQ4_SPEC_LONG -I. -I"$SRCDIR" -I"$SRCDIR/../.." "$@" bench.cpp -o "$OUT"
