#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# build.sh <out> [extra flags]: standalone idx vrow bench (JIT spir64, laiath-kernels fp flags). Run from this directory.
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
S=$(cd "$(dirname "$0")/../../sycl" && pwd)
O=$1; shift
icpx -fsycl -O2 -std=c++20 -fno-associative-math -fno-reciprocal-math -ffp-contract=off -I. -I"$S" "$@" ib.cpp -o "$O"
