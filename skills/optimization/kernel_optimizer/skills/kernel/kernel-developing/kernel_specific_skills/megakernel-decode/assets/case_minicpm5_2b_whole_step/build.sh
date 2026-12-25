#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Build the whole-step megakernel prototype from this directory (oneAPI DPC++ 2026.1, Xe2 B70).
# Extra flags are passed to icpx, e.g. `bash build.sh -DMEGA_TS` (in-kernel stage timestamps) or an
# off-by-default knob from mega_simt.hpp (`-DMEGA_FLAGBAR=1`). Output: $OUT/proto (default ./out).
set -e
cd "$(dirname "$0")"
export OUT=${OUT:-$PWD/out}; mkdir -p "$OUT"
NAME=${NAME:-proto}
bash tools/spill.sh "$OUT/$NAME" -DMEGA_SIMT "$@" proto.cpp
echo "built: $OUT/$NAME"
