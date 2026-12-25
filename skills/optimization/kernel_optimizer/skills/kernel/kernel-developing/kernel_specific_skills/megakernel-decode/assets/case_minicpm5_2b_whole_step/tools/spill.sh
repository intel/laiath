#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# usage: tools/spill.sh <out_bin> <icpx args...>
# Builds with the IGC shader dump and prints the REAL spill size per kernel from the final ISA
# (the icpx "spilled around N" warning is not reliable for this kernel). The dump stays under
# $OUT/igc_dump/<bin name> (never a system temp dir).
set -e
out=$1; shift
d="${OUT:-$(dirname "$out")}/igc_dump/$(basename "$out")"
rm -rf "$d"; mkdir -p "$d"
[ -n "$CMPLR_ROOT" ] || source "${ONEAPI:-/opt/intel/oneapi/setvars.sh}" --force >/dev/null 2>&1
export TMPDIR="$d" TEMP="$d" TMP="$d"
rc=0
IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir="$d" timeout 900 icpx -fsycl -O2 -std=c++17 -fsycl-targets=spir64_gen \
  -Xs "-device ${DEV:-bmg-g31}" -Wno-deprecated-declarations "$@" -o "$out" > "$d/build.log" 2>&1 || rc=$?
for a in "$d"/*simd16*.asm "$d"/*simd32*.asm; do
  [ -f "$a" ] || continue
  k=$(sed -n 's|//.kernel ||p' "$a" | head -1); g=$(sed -n 's|//.thread_config numGRF=\([0-9]*\).*|\1|p' "$a")
  sp=$(sed -n 's|//.spill size ||p' "$a"); n=$(sed -n 's|//.instCount ||p' "$a")
  echo "rc=$rc $k GRF=$g spill=${sp:-0} inst=$n"
done
[ $rc -eq 0 ] || { tail -20 "$d/build.log"; exit $rc; }
