#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Run the prototype: random weights of the MiniCPM5-2B Q4_K_M shapes, CPU check of the first layers
# and the lm_head argmax, then device time of the whole 42-layer step.
# usage: run.sh [pos=3600] [nl_check=2] [iters=50]   (pos 3600 ~ the 4k case, 7800 ~ the 8k case)
# Pick an idle card: ZE_AFFINITY_MASK=<n> (default 0). A busy card (another user) reads 2-3x slower.
set -e
cd "$(dirname "$0")"
OUT=${OUT:-$PWD/out}
[ -n "$CMPLR_ROOT" ] || source "${ONEAPI:-/opt/intel/oneapi/setvars.sh}" >/dev/null 2>&1
export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0}
export TMPDIR="$OUT" TEMP="$OUT" TMP="$OUT"
"$OUT/${NAME:-proto}" "${1:-3600}" "${2:-2}" "${3:-50}"
