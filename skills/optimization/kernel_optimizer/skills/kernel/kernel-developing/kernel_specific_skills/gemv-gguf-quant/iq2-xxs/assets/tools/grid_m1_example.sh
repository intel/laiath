#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Knob-grid sweep for the sycl-tla kernel (the M=1 grid that found TABV=3+AAFTER=1).
# Run from assets/: tools/grid_m1_example.sh. Builds in parallel (CPU), then times SERIALLY
# (never time two kernels on the GPU at once). Lock the clock first.
cd "$(dirname "$0")/.."
mkdir -p grid
T="-DKT=32 -DRB=8 -DA2D=1 -DSBW=0 -DRTL=0 -DRED2=0 -DMM=1 -DREDALL=1 -DPFL2=0"
for mb in 0 6; do for fl in 0 1; do for nc in 0 1; do for tv in 1 3; do for aa in 0 1; do for gr in L S; do
  n=grid/m1_b${mb}f${fl}n${nc}t${tv}a${aa}$gr
  [ -x $n ] && continue
  X=""; [ $gr = L ] && X=-ze-opt-large-register-file
  EXTRA_XS=$X ./build.sh sycltla_iq2_v1.cpp $n $T -DMBV=$mb -DFMALAG=$fl -DNOCHAIN=$nc -DTABV=$tv -DAAFTER=$aa \
    > $n.log 2>&1 &
  while [ $(jobs -r | wc -l) -ge 16 ]; do sleep 2; done
done; done; done; done; done; done
wait
for f in grid/m1_*; do [ -x $f ] || continue
  echo "$(basename $f) $(./run.sh $f | grep -E 'check|median' | tr '\n' ' ' |
        sed 's/.*bad=\([0-9]*\).*median \([0-9.]*\) us.*/bad=\1 \2/')"
done | sort -k3 -n > grid/m1.txt
head grid/m1.txt   # NOTE: NOCHAIN=1 with FMALAG=1 is an invalid combo (FAILs), ignore it
