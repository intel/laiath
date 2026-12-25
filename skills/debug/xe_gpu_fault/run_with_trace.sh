#!/bin/sh
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Run any command under the Level Zero fault tracer: run_with_trace.sh [-o TRACE.jsonl] -- cmd args...
# Builds ze_fault_trace.so next to this script on first use (needs gcc and the level-zero headers).
here=$(cd "$(dirname "$0")" && pwd)
out=""
if [ "$1" = "-o" ]; then out=$2; shift 2; fi
[ "$1" = "--" ] && shift
so="$here/ze_fault_trace/ze_fault_trace.so"
if [ ! -f "$so" ] || [ "$here/ze_fault_trace/ze_fault_trace.c" -nt "$so" ]; then
  gcc -shared -fPIC -O1 "$here/ze_fault_trace/ze_fault_trace.c" -o "$so" -lze_loader -ldl -lpthread || exit 3
fi
[ -n "$out" ] && export ZE_FAULT_TRACE_OUT="$out"
export ZE_ENABLE_TRACING_LAYER=1
LD_PRELOAD="$so${LD_PRELOAD:+:$LD_PRELOAD}" exec "$@"
