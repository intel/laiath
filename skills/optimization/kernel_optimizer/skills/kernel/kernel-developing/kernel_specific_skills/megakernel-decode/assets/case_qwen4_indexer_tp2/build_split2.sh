#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# build_split2.sh <src_dir> <out.so>
# Builds the patched qwen4_mono sources (vllm-xpu-kernels csrc/xpu/qwen4_mono + qwen4_mono_indexer_opt.patch)
# into a torch extension, one object per translation unit (Q4_TU = 1..10, 99).
# TU 10 (the long-context SpecLong kernel) goes into its own shared library <out>_long.so, which
# <out.so> links through $ORIGIN: a separate .so is a separate set of device modules, so adding or
# editing SpecLong cannot reschedule the other kernels (see the module co-compilation trap in
# sycl-simt-codegen/references/igc-scheduling-and-isa-audit.md).
# Env: EXTRA = flags for every TU (e.g. "$(cat flags_qsa.txt) -DQ4_SPEC_LONG");
#      EXTRA6 / EXTRA9 / EXTRA10 = flags for TU 6 (K3) / TU 9 (32K Spec) / TU 10 (SpecLong) only;
#      CSRC = include root that provides the shared vllm-xpu-kernels headers (default: <src_dir>/../..).
set -e
SRC=$1; OUT=$2
# TORCH_DIR: torch package dir. Resolve it before sourcing the oneAPI compiler env (importing torch with the
# compiler env loaded can fail on a libsycl / UR loader mismatch).
TP=${TORCH_DIR:-$(python -c "import torch,os;print(os.path.dirname(torch.__file__))")}
CS=${CSRC:-$SRC/../..}
INC="-I$CS -I$SRC -I$TP/include -I$TP/include/torch/csrc/api/include"
DEF="-D_GLIBCXX_USE_CXX11_ABI=1 -DTORCH_API_INCLUDE_EXTENSION_H -DTORCH_EXTENSION_NAME=qwen4_mono"
F="-fsycl -fsycl-targets=spir64_gen -std=c++20 -Wno-psabi -O3 -fPIC $EXTRA $DEF $INC"
B=$(mktemp -d -p "$(dirname "$OUT")")
for tu in 1 2 3 4 5 6 7 8 9 10 99; do
  X=""; [ $tu = 10 ] && X="$EXTRA10"; [ $tu = 6 ] && X="$EXTRA6"; [ $tu = 9 ] && X="$EXTRA9"
  icpx $F $X -DQ4_TU=$tu -c $SRC/decode.cpp -o $B/decode_$tu.o &
done
icpx $F -c $SRC/ops.cpp -o $B/ops.o &
wait
LIBS="-L$TP/lib -ltorch -ltorch_xpu -lc10 -lc10_xpu -ltorch_cpu -lze_loader"
LONG=$(basename ${OUT%.so})_long.so
DIR=$(dirname $OUT)
icpx -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg-g31-a0" -shared $B/decode_10.o -o $DIR/$LONG $LIBS
mv $B/decode_10.o $B/long.o
icpx -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg-g31-a0" -shared \
  $B/decode_?.o $B/decode_99.o $B/ops.o -o $OUT $LIBS -L$DIR -l:$LONG -Wl,-rpath,'$ORIGIN'
rm -rf $B; ls -la $OUT $DIR/$LONG
