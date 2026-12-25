#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ============================================================================
# build.sh — GOLDEN ULT BUILD SCRIPT (IMMUTABLE) — Linux port of build.bat
# ============================================================================
# The ONLY three knobs in the whole build, all optional:
#   build.sh [device] [grf] [flavor]
#     device : jit (default) | ptl | bmg      -- AOT -device target string
#     grf    : std (default) | double         -- doubleGRF ESIMD mode
#     flavor : kernel (default) | empty | profile
#       kernel  = real-kernel build (baseline SYCL kernel / candidate)
#       empty   = empty-stub build, -DULT_EMPTY_STUB=1 (benchmark_agent only:
#                 framework-overhead measurement, no func/perf validation)
#       profile = reduced-count build for VTune/ocloc profiling,
#                 -DULT_PROFILE_WARMUP=2 -DULT_PROFILE_ITERS=32; never used
#                 for verdict numbers. One whole-kernel profile exe serves
#                 every phase -- VTune's -group-by=computing-task export
#                 splits it per kernel symbol, so there is NO per-phase
#                 build variant.
# EVERYTHING ELSE IS FROZEN: compiler flags, standards, link line, output
# names, manifest. No agent may add, remove, or reorder flags here.
#
# AOT + GRF MODE MECHANICS (mirrors build.bat; read before touching):
#   * The AOT tag `-fsycl-targets=spir64_gen,spir64` goes on the -c steps AND
#     the link step. WITHOUT the tag at -c the objects hold generic spir64 IR
#     and the link-step AOT silently produces a kernel-less binary (verified
#     by laiath-kernels/build.rs).
#   * `-Xs "-device <dev> [ -options -doubleGRF]"` is a LINK-STEP option
#     ONLY. On a -c step icpx warns "argument unused" and drops it; an earlier
#     build.bat put them at -c and produced spir64-JIT binaries where neither
#     the AOT device nor doubleGRF ever applied (verified: 0 zebin blobs).
#     The JIT path does NOT honor -doubleGRF, so grf=double with device=jit
#     is a configuration error and FAILS loudly below.
#   * Device + GRF ride ONE combined -Xs string (`-device ptl -options
#     -doubleGRF`) -- the exact form laiath-kernels/build.rs uses and the
#     only form verified to reproduce production ISA byte-for-byte.
#
# Mechanics (this is why downstream agents never recompile the framework):
#   1. ult_framework.cpp + ult_config.h + the flavor/AOT-tag strings are
#      hashed; if unchanged since the last build, ult_framework.obj is REUSED
#      (no recompile). The flavor is part of the hash because the framework TU
#      must see the same ULT_EMPTY_STUB / ULT_PROFILE_* defines as the slot
#      TU -- an empty-stub or profile framework obj must never be reused for
#      a kernel build. The AOT tag is part of the hash because the framework
#      obj must carry the same spir64_gen IR tag as the slot obj.
#   2. kernel_slot.cpp is ALWAYS recompiled (it is the only mutable part).
#   3. Link, then write/refresh manifest.json with all source hashes + flags
#      (including build_script_sha256 so the cross-run .ult_cache invalidates
#      when this script is revised).
#
# Usage by role:
#   benchmark_agent : first build (config generated + frozen); empty-stub
#                     build via "build.sh <dev> <grf> empty".
#   impl/verify     : copy this script into their scratch; compile their
#                     kernel_slot.cpp against the SAME frozen framework +
#                     config; "build.sh <dev> <grf>".
#   verify_agent    : ONE profiling exe via "build.sh <dev> <grf> profile"
#                     (whole-kernel; VTune's -group-by=computing-task
#                     splits it per phase kernel -- no phase arg exists).
#
# Linux port notes (mirrors build.bat in flags & behavior):
#   - certutil -hashfile -> sha256sum ; fc /b -> cmp -s ; move /y -> mv -f
#   - where python       -> command -v ; py -3 fallback dropped (python3)
#   - Output name stays "ult.exe" (an ELF named ult.exe runs fine on Linux;
#     keeps every downstream agent/schema reference to ult.exe valid).
#   - Needs the oneAPI env on PATH first: source /opt/intel/oneapi/setvars.sh
#   - Flag sets are bash ARRAYS: cmd.exe re-tokenizes embedded quotes inside
#     -Xs "-device bmg" at expansion time, bash does not (naive "$VAR"
#     splitting yields a literal 'bmg"' argument) -- hence "${FLAGS[@]}".
#     The manifest strings are kept byte-identical to build.bat's, quotes
#     included, so resume evidence matches across platforms.
# ============================================================================

set -euo pipefail
cd "$(dirname "$0")"

DEVICE="${1:-jit}"
GRF="${2:-std}"
FLAVOR="${3:-kernel}"

# ---- grf=double requires an AOT device (doubleGRF is AOT-only) -------------
if [ "$GRF" = "double" ] && [ "$DEVICE" = "jit" ]; then
  echo "ULT_GRF_DOUBLE_REQUIRES_DEVICE: grf=double needs device=ptl or bmg. doubleGRF is AOT-only; the JIT path never honors -doubleGRF." >&2
  exit 2
fi

# ---- frozen flag sets (do not edit) -------------------------------------
BASE_FLAGS="-fsycl -O2 -std=c++17 -Wall -D_CRT_SECURE_NO_WARNINGS"
AOT_TAG=()
AOT_TAG_STR=""
case "$DEVICE" in
  ptl|bmg) AOT_TAG=(-fsycl-targets=spir64_gen,spir64); AOT_TAG_STR="-fsycl-targets=spir64_gen,spir64" ;;
esac
LINK_XS=()
LINK_XS_STR=""
case "$DEVICE" in
  ptl|bmg)
    if [ "$GRF" = "double" ]; then
      LINK_XS=(-Xs "-device $DEVICE -options -doubleGRF")
      LINK_XS_STR="-Xs \"-device $DEVICE -options -doubleGRF\""
    else
      LINK_XS=(-Xs "-device $DEVICE")
      LINK_XS_STR="-Xs \"-device $DEVICE\""
    fi
    ;;
esac
FLAVOR_FLAGS=()
case "$FLAVOR" in
  empty)   FLAVOR_FLAGS=(-DULT_EMPTY_STUB=1) ;;
  profile) FLAVOR_FLAGS=(-DULT_PROFILE_WARMUP=2 -DULT_PROFILE_ITERS=32) ;;
esac

command -v icpx >/dev/null 2>&1 || {
  echo "ULT_ICPX_MISSING: icpx not on PATH — source the oneAPI env first (e.g. . /opt/intel/oneapi/setvars.sh --force)" >&2
  exit 1
}

# ---- 1. framework object: rebuild only when framework/config/flavor changed
write_fw_hash() { # $1 = target file
  {
    sha256sum ult_framework.cpp
    sha256sum ult_config.h
    sha256sum ult_compare.h
    echo "${FLAVOR_FLAGS[*]}"
    echo "${AOT_TAG_STR}"
  } > "$1"
}

if [ -f ult_framework.obj ]; then
  write_fw_hash .fw_hash.new
  if [ -f .fw_hash.old ]; then
    if ! cmp -s .fw_hash.old .fw_hash.new; then
      icpx -c $BASE_FLAGS "${AOT_TAG[@]}" "${FLAVOR_FLAGS[@]}" ult_framework.cpp -o ult_framework.obj
    fi
  else
    icpx -c $BASE_FLAGS "${AOT_TAG[@]}" "${FLAVOR_FLAGS[@]}" ult_framework.cpp -o ult_framework.obj
  fi
  mv -f .fw_hash.new .fw_hash.old
else
  icpx -c $BASE_FLAGS "${AOT_TAG[@]}" "${FLAVOR_FLAGS[@]}" ult_framework.cpp -o ult_framework.obj
  write_fw_hash .fw_hash.old
fi

# ---- 2. kernel slot: always recompiled (the only mutable part) ------------
icpx -c $BASE_FLAGS "${AOT_TAG[@]}" "${FLAVOR_FLAGS[@]}" kernel_slot.cpp -o kernel_slot.obj

# ---- 3. link (device AOT + doubleGRF happen HERE via LINK_XS) --------------
icpx -fsycl "${AOT_TAG[@]}" "${LINK_XS[@]}" ult_framework.obj kernel_slot.obj -o ult.exe

# ---- 4. manifest.json (resume-reuse evidence) -----------------------------
# Requires a python3 on PATH (the agent's build env must provide one). The
# manifest values travel via ENV VARS, exactly as in build.bat: os.environ
# reads them back byte-exact — no shell tokenization ever touches the
# embedded quotes inside the -Xs flag strings.
PYCMD=python3
command -v python3 >/dev/null 2>&1 || PYCMD=python
command -v "$PYCMD" >/dev/null 2>&1 || {
  echo "ULT_MANIFEST_PYTHON_MISSING: need a python interpreter on PATH to write manifest.json" >&2
  exit 1
}

export ULT_JSON_DEVICE="$DEVICE"
export ULT_JSON_GRF="$GRF"
export ULT_JSON_FLAVOR="$FLAVOR"
export ULT_JSON_BASE="$BASE_FLAGS"
export ULT_JSON_TAG="$AOT_TAG_STR"
export ULT_JSON_LINK="$LINK_XS_STR"
export ULT_JSON_FLAVORF="${FLAVOR_FLAGS[*]}"
"$PYCMD" -c "import os,json,hashlib;e=os.environ;g=lambda k:e.get(k,'');d={'device':g('ULT_JSON_DEVICE'),'grf':g('ULT_JSON_GRF'),'flavor':g('ULT_JSON_FLAVOR'),'framework_sha256':hashlib.sha256(open('ult_framework.cpp','rb').read()).hexdigest(),'config_sha256':hashlib.sha256(open('ult_config.h','rb').read()).hexdigest(),'slot_sha256':hashlib.sha256(open('kernel_slot.cpp','rb').read()).hexdigest(),'build_script_sha256':hashlib.sha256(open('build.sh','rb').read()).hexdigest(),'flags':{'base':g('ULT_JSON_BASE'),'tag':g('ULT_JSON_TAG'),'link':g('ULT_JSON_LINK'),'flavor':g('ULT_JSON_FLAVORF')}};json.dump(d,open('manifest.json','w'),indent=1)"

echo "ULT_BUILD_OK device=$DEVICE grf=$GRF flavor=$FLAVOR"
