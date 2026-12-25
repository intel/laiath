#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# WP0: build and run the multi-card probes on the target box.
#   --build-only  build both binaries into $BIN
#   (default)     build, run every mc_probe_events row except sweep, then mc_probe_threads
#   --sweep       build, run the sweep row only (V02)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
BIN="${BIN:-$(python3 "$(cd "$(dirname "$0")/../../.." && pwd)/.laiath/scripts/laiath_tmp.py" --task-dir)/multicard-probes/bin}"
MODE=default
case "${1:-}" in
  --build-only) MODE=build ;;
  --sweep) MODE=sweep ;;
  "") ;;
  *) echo "usage: $0 [--build-only|--sweep]" >&2; exit 2 ;;
esac

if [ -f /usr/include/level_zero/ze_api.h ]; then LZ=""
elif [ -f "$HOME/mc_ze/inc/level_zero/ze_api.h" ]; then LZ="-I$HOME/mc_ze/inc"
else
  echo "ERROR: Level Zero headers not found: neither /usr/include/level_zero nor $HOME/mc_ze/inc/level_zero (copy level-zero v1.28 headers there)" >&2
  exit 3
fi
command -v icpx >/dev/null 2>&1 || { echo "ERROR: icpx not on PATH (source the oneAPI env first)" >&2; exit 3; }
mkdir -p "$BIN" || exit 3

icpx -fsycl -O2 -std=c++17 $LZ "$HERE/mc_probe_events.cpp" -l:libze_loader.so.1 -o "$BIN/mc_probe_events" || { echo "BUILD FAIL mc_probe_events" >&2; exit 4; }
icpx -fsycl -O2 -std=c++17 $LZ "$HERE/mc_probe_threads.cpp" -l:libze_loader.so.1 -ldnnl -o "$BIN/mc_probe_threads" || { echo "BUILD FAIL mc_probe_threads" >&2; exit 4; }
echo "BUILD OK $BIN"

case "$MODE" in
  build) exit 0 ;;
  sweep) exec "$BIN/mc_probe_events" --sweep ;;
esac
rc=0
"$BIN/mc_probe_events" || rc=1
"$BIN/mc_probe_threads" || rc=1
exit $rc
