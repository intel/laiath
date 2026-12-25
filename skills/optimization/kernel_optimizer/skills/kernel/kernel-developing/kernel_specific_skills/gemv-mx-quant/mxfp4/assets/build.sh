#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# usage: ./build.sh src.cpp out [extra flags...]   (EXTRA_XS="-doubleGRF" for 256 GRF)
set -e
source /opt/intel/oneapi/2026.1/oneapi-vars.sh --force >/dev/null 2>&1
SRC=$1; OUT=$2; shift 2
SYCLTLA=${SYCLTLA:-$HOME/sycl_tla_eval/sycl-tla}  # sycl-tla checkout (override via env)
icpx "$SRC" -o "$OUT" -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device bmg ${EXTRA_XS:+-options $EXTRA_XS}" \
  -Xspirv-translator -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate \
  -DCUTLASS_ENABLE_SYCL -DSYCL_INTEL_TARGET \
  -I$SYCLTLA/include -I$SYCLTLA/tools/util/include -I$SYCLTLA/examples/common \
  -std=c++17 -O3 "$@"
