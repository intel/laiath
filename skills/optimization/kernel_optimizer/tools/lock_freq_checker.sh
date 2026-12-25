#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ============================================================================
# lock_freq_checker.sh — live-clock hold sampler, Linux counterpart of the Windows checker
# ============================================================================
# Samples the ACTUAL GPU frequency every 0.5 s and verifies the lock holds:
# PASS iff min_seen >= target - MaxDrop (default 100 MHz).
# Which sysfs file: `act_freq` when the driver exposes it (xe), else
# `cur_freq`. On xe, `cur_freq` is the REQUESTED frequency: it stays at the
# lock value while the card is power-capped (B65 box 2026-11-04: lock 2400,
# sustained fp16 GEMM -> cur_freq 2400, act_freq 2017-2083, throttle
# reasons pl2, card power at the 200 W cap; the cur_freq-based checker
# printed CHECKER_PASS min_seen=2400). act_freq reads 0 while the GT is idle
# (RC6), so 0 samples are skipped; a run with no non-zero sample is a FAIL
# (nothing was verified -- run the checker under load). FREQ_CARD selects
# the DRM card (default 0) -- it must be the card of the device under test
# (see tools/xpu_card: xpu0 is not always card0).
# Emits the SAME contract as the Windows checker:
#   SAMPLE <elapsed_ms> <mhz>  (one per sample, to stdout and/or logfile)
#   CHECKER_PASS <min_seen> / CHECKER_FAIL <min_seen> <target>  (exit 0/1)
#
# Usage:
#   lock_freq_checker.sh <target_mhz> [duration_s] [max_drop_mhz] [logfile]
#     defaults: duration 10, max_drop 100, logfile stdout-only
#   lock_freq_checker.sh <target_mhz> 30 100 <RUN_DIR>/scratch/freq_check.log   (never the system temp dir)
#
# Root NOT required — sysfs freq reads are world-readable. Run this under a
# GPU load to verify the lock holds under stress (the .ps1 counterpart is
# run by verify/input-check steps; the director runs the short variant).
# ============================================================================
set -euo pipefail

TARGET="${1:?usage: lock_freq_checker.sh <target_mhz> [duration_s] [max_drop_mhz] [logfile]}"
DURATION="${2:-10}"
MAX_DROP="${3:-100}"
LOGFILE="${4:-}"
FREQ0="/sys/class/drm/card${FREQ_CARD:-0}/device/tile0/gt0/freq0"

[ -d "$FREQ0" ] || { echo "CHECKER_FAIL $FREQ0 not found" >&2; exit 1; }

emit() { # $1 = line
  if [ -n "$LOGFILE" ]; then echo "$1" >> "$LOGFILE"; fi
  echo "$1"
}

FREQ_FILE=cur_freq
[ -r "$FREQ0/act_freq" ] && FREQ_FILE=act_freq
THROTTLE="$FREQ0/throttle/reasons"

min_seen=999999
throttled=""
end_ms=$(( $(date +%s%N) / 1000000 + DURATION * 1000 ))
while [ $(( $(date +%s%N) / 1000000 )) -lt "$end_ms" ]; do
  mhz=$(cat "$FREQ0/$FREQ_FILE" 2>/dev/null || echo 0)
  elapsed_ms=$(( $end_ms - $(date +%s%N) / 1000000 ))
  emit "SAMPLE $elapsed_ms $mhz"
  if [ "$FREQ_FILE" = cur_freq ] || [ "$mhz" -gt 0 ]; then
    [ "$mhz" -lt "$min_seen" ] && min_seen=$mhz
    if [ -r "$THROTTLE" ]; then
      r=$(cat "$THROTTLE" 2>/dev/null || echo "")
      if [ -n "$r" ] && [ "$r" != none ]; then throttled="$r"; fi
    fi
  fi
  sleep 0.5
done
[ "$min_seen" -eq 999999 ] && min_seen=0

floor=$(( TARGET - MAX_DROP ))
extra="source=$FREQ_FILE"
[ -n "$throttled" ] && extra="$extra throttle=$throttled"
if [ "$min_seen" -ge "$floor" ]; then
  emit "CHECKER_PASS min_seen=$min_seen target=$TARGET max_drop=$MAX_DROP $extra"
  exit 0
fi
emit "CHECKER_FAIL min_seen=$min_seen target=$TARGET max_drop=$MAX_DROP $extra"
exit 1
