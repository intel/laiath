#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Rebuild + run the 6 fastest IQ2_XXS kernels (B70, N=K=4096). Usage: ./reproduce.sh [build|run|all]
# Prereqs: oneAPI 2026.1 (/opt/intel/oneapi/2026.1), sycl-tla at $HOME/sycl_tla_eval/sycl-tla
# (path set in build.sh), clock locked first: ~/kernel_optimizer/tools/lock_freq.sh 2600 (card0).
set -e
cd "$(dirname "$0")"
mode=${1:-all}
mkdir -p out
E="-DMASKARG=1 -DMB4=1 -DRSPLIT=0 -DLATE1=1"
T="-DKT=32 -DRB=8 -DA2D=1 -DSBW=0 -DRTL=0 -DRED2=0"
if [ "$mode" != run ]; then
  EXTRA_XS=-doubleGRF ./build.sh esimd_iq2_v4.cpp out/esimd_m1  $E -DMM=1  -DKT=32 -DRB=8 -DREDALL=1 &
  EXTRA_XS=-doubleGRF ./build.sh esimd_iq2_v4.cpp out/esimd_m8  $E -DMM=8  -DKT=16 -DRB=8 -DREDALL=1 &
  EXTRA_XS=-doubleGRF ./build.sh esimd_iq2_v4.cpp out/esimd_m16 $E -DMM=16 -DKT=32 -DRB=8 -DREDALL=0 -DPFL2=1 &
  EXTRA_XS=-ze-opt-large-register-file ./build.sh sycltla_iq2_v1.cpp out/sycltla_m1  $T -DMM=1  -DREDALL=1 -DMBV=0 -DPFL2=0 -DTABV=3 -DAAFTER=1 &
  EXTRA_XS=-ze-opt-large-register-file ./build.sh sycltla_iq2_v1.cpp out/sycltla_m8  $T -DMM=8  -DREDALL=0 -DMBV=6 -DFMALAG=1 -DPFL2=1 -DRBUNROLL=8 -DRROT=1 &
  EXTRA_XS=-ze-opt-large-register-file ./build.sh sycltla_iq2_v1.cpp out/sycltla_m16 $T -DMM=16 -DREDALL=0 -DMBV=6 -DFMALAG=1 -DPFL2=1 -DRBUNROLL=8 -DPFUC=1 &
  wait
fi
if [ "$mode" != build ]; then
  d=out
  for b in esimd_m1 sycltla_m1 esimd_m8 sycltla_m8 esimd_m16 sycltla_m16; do
    echo "== $b"; ./run.sh $d/$b | grep -E "check|median"
  done
fi
