#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# run.sh <bench args> -- bins...   one card (ZE_AFFINITY_MASK, default 0), 120 s timeout per binary
# bench args: <n keys> <tail> <dist> <iters> [check_only]   (dist 8 = correctness sweep over 8 distributions)
cd "$(dirname "$0")"
export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0}
ARGS=()
while [ "$1" != "--" ]; do ARGS+=("$1"); shift; done; shift
for b in "$@"; do timeout 120 ./$b "${ARGS[@]}" 2>&1 | grep -v "^device"; done
