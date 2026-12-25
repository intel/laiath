#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Rebuild + run the node-12 TQ-SDP decode kernel (B70) in its golden ULT.
# Usage: ./reproduce.sh            (needs oneAPI on the box; clock locked first:
#                                   <KO_ROOT>/tools/lock_freq.sh 2600)
# Env: KO_ROOT (default: this repo), BUF (buffer dir), PY (python with torch-xpu, only to
#      generate missing buffers), ZE_AFFINITY_MASK (GPU, default 0).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
# temp root, never the system temp dir (SDL): <LAIATH>/.laiath/tmp/run, else <kernel_optimizer>/.tmp/run
tmp_root() {
  local d="$1" ko=""
  while :; do
    if [ -f "$d/.laiath/scripts/laiath_tmp.py" ]; then echo "$d/.laiath/tmp/run"; return; fi
    if [ -z "$ko" ] && [ -f "$d/workflow/kernel_optimizer.workflow.js" ]; then ko="$d"; fi
    if [ "$d" = / ]; then echo "${ko:-$1}/.tmp/run"; return; fi
    d=$(dirname "$d")
  done
}
TMPROOT=$(tmp_root "$HERE"); mkdir -p "$TMPROOT"; export TMPDIR="$TMPROOT"   # icpx temp files too
KO_ROOT=${KO_ROOT:-$(git -C "$HERE" rev-parse --show-toplevel)}
CASE="$KO_ROOT/workflow/pilot_cases/tq_sdp_decode"
BUF=${BUF:-$CASE/buffers}
if [ ! -f "$BUF/output.bin" ]; then
  echo "generating buffers in $BUF (gen_pilot_data.py; needs torch-xpu)"
  (cd "$CASE" && ${PY:-python3} gen_pilot_data.py >/dev/null)
fi
W=$(mktemp -d -p "$TMPROOT")
cp "$HERE"/{kernel_slot.cpp,ult_framework.cpp,ult_compare.h,build.sh,run_ult.sh} "$W/"
sed "s#@BUF@#$BUF#g" "$HERE/ult_config.h.in" > "$W/ult_config.h"
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
bash "$W/build.sh" bmg double | tail -1
bash "$W/run_ult.sh" | grep -E "ULT_CORRECTNESS|ULT_DETERMINISM|ULT_RESULT|PERF" || true
echo "(work dir: $W)"
