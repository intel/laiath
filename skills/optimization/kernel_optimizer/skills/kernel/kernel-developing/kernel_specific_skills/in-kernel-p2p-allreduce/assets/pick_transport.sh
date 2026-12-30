#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Run every all-reduce transport on this machine (correctness + time) and name the one to use: the fastest that
# passes all sizes. Usage: ./pick_transport.sh [gpuA gpuB [iterations]]   (nothing else may use the two GPUs)
cd "$(dirname "$0")"
A=${1:-0}; B=${2:-1}; N=${3:-100000}; SRC=tp2_allreduce_transports.cpp; BIN=./tp2_allreduce_transports
source "${ONEAPI:-/opt/intel/oneapi/setvars.sh}" --force >/dev/null 2>&1 || true
[ -x $BIN ] || icpx -fsycl -O2 -std=c++20 $SRC -o $BIN -lze_loader 2>/dev/null ||
  icpx -fsycl -O2 -std=c++20 $SRC -o $BIN || exit 1
best=""; best_us=""
for t in p2p hostipc memfd; do
  ok=1; us=""
  for w in 512 1024 2048; do
    out=$(timeout 170 $BIN $t $w $N $A $B 2>&1); r=$?
    echo "$out" | grep -E "rank 0|RESULT|FAILED"
    [ $r -ne 0 ] && { ok=0; echo "$t words $w: exit $r, skipping the larger sizes"; break; }
    us=$(echo "$out" | sed -n 's/^\[rank 0\].* \([0-9.]*\) us each$/\1/p')   # the largest size decides
  done
  if [ $ok = 1 ] && { [ -z "$best" ] || awk "BEGIN{exit !($us < $best_us)}"; }; then best=$t; best_us=$us; fi
done
if [ -n "$best" ]; then echo "USE: $best ($best_us us per 2048-value all-reduce)"; else echo "USE: none passed"; exit 1; fi
