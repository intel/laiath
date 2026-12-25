#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

source /opt/intel/oneapi/2026.1/oneapi-vars.sh --force >/dev/null 2>&1
export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0}
exec "$@"
