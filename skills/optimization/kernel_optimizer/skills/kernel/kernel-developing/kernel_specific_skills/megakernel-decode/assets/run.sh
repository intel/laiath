#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

set -e
cd "$(dirname "$0")"
ONEAPI=${ONEAPI:-/opt/intel/oneapi/setvars.sh}
[ -n "$CMPLR_ROOT" ] || source "$ONEAPI" >/dev/null 2>&1
export ONEAPI_DEVICE_SELECTOR=level_zero:${GPU:-0}
./sync_cost_probe
