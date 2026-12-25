#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ============================================================================
# gpu_lock.sh — run one GPU command under an exclusive per-GPU lock
# ============================================================================
# Several jobs often share one GPU (two kernel agents, a KO run plus a
# serving benchmark, a profiler collection). Overlapping GPU work corrupts
# every timing taken during the overlap, and "check that nothing else is
# running, then launch" is a race. This wrapper serialises GPU work with
# flock(1) on a shared lock file and appends one line per event to
# <lock>.log so waits and overlaps can be audited after the run.
#
# Usage:
#   gpu_lock.sh <lock_file> <tag> <cmd> [args...]
#
#   lock_file  same path for every job that uses this GPU (one file per GPU;
#              on a container target, a path inside a mount all jobs see)
#   tag        short label written to the log (role / agent / node id)
#
# Log lines:  <UTC> WAIT|GOT|DONE <tag> <pid> [rc=<n>] [: <cmd>]
#
# Rules (see workflow/user_discipline.md "Shared GPU"):
# - The process that does the GPU work holds the lock (this wrapper's child).
#   Never hold the lock from a watcher loop tied to some other session or
#   process: an ssh ControlMaster session never exits, and a holder that
#   waits on it deadlocks every later job (observed).
# - Keep one locked section short (one test, one A/B block, one profiler
#   collection) so other jobs can interleave. Builds and offline asm dumps do
#   not touch the GPU and must not take the lock.
# - Put the timeout INSIDE the lock (gpu_lock.sh L t timeout -s KILL 900 cmd)
#   so a hung command releases the GPU.
# ============================================================================
set -uo pipefail

LOCK="${1:?usage: gpu_lock.sh <lock_file> <tag> <cmd> [args...]}"
TAG="${2:?usage: gpu_lock.sh <lock_file> <tag> <cmd> [args...]}"
shift 2
[ "$#" -ge 1 ] || { echo "gpu_lock.sh: no command given" >&2; exit 2; }
command -v flock >/dev/null 2>&1 || { echo "gpu_lock.sh: flock(1) not found (util-linux)" >&2; exit 2; }

LOG="${LOCK}.log"
mkdir -p "$(dirname "$LOCK")"
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

exec 9>>"$LOCK" || { echo "gpu_lock.sh: cannot open $LOCK" >&2; exit 2; }
echo "$(ts) WAIT $TAG $$" >> "$LOG"
flock 9
echo "$(ts) GOT  $TAG $$ : $*" >> "$LOG"
"$@" 9>&-
rc=$?
echo "$(ts) DONE $TAG $$ rc=$rc" >> "$LOG"
exit "$rc"
