#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Rebuild + run the 6 best MXFP4 configs (B70, N=K=4096). Usage: ./reproduce.sh [build|run|all]
# Prereqs: oneAPI 2026.1, sycl-tla checkout in $SYCLTLA (see build.sh), clock locked first
# (~/kernel_optimizer/tools/lock_freq.sh 2600 [card]). GPU: ZE_AFFINITY_MASK (default 0).
set -e
cd "$(dirname "$0")"
mode=${1:-all}
mkdir -p bin
if [ "$mode" != run ]; then
  EXTRA_XS=-doubleGRF ./build.sh esimd_mxfp4.cpp bin/esimd_m1  -DMM=1  -DDQ=3 &
  EXTRA_XS=-doubleGRF ./build.sh esimd_mxfp4.cpp bin/esimd_m8  -DMM=8  -DDQ=3 &
  EXTRA_XS=-doubleGRF ./build.sh esimd_mxfp4.cpp bin/esimd_m16 -DMM=16 -DDQ=0 &
  EXTRA_XS=-ze-opt-large-register-file ./build.sh sycltla_mxfp4.cpp bin/sycltla_m1  -DMM=1  -DDQ=3 &
  EXTRA_XS=-ze-opt-large-register-file ./build.sh sycltla_mxfp4.cpp bin/sycltla_m8  -DMM=8  -DDQ=0 &
  EXTRA_XS=-ze-opt-large-register-file ./build.sh sycltla_mxfp4.cpp bin/sycltla_m16 -DMM=16 -DDQ=0 -DPFL2=1 &
  wait
fi
if [ "$mode" != build ]; then
  for b in esimd_m1 sycltla_m1 esimd_m8 sycltla_m8 esimd_m16 sycltla_m16; do
    echo "== $b"; ITERS=${ITERS:-2000} ./run.sh bin/$b | grep -E "check|median"
  done
fi
