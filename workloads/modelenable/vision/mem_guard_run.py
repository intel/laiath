# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run one command and SIGTERM its process group when MemAvailable falls below a floor.

On a UMA box the GPU-held pages are not on the LRU, so a global OOM kills the user session before swap is used
(debug-graph-5 exp-v12-killer). This guard stops only the command it started. Usage:
    mem_guard_run.py --floor-mb 800 -- <cmd> [args...]
Prints `MEMGUARD min_avail_mb=<n> tripped=<0|1> rc=<rc>` as the last line.
"""
import argparse
import os
import signal
import subprocess
import sys
import time


def avail_mb():
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return 1 << 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor-mb", type=int, default=800)
    ap.add_argument("--period-s", type=float, default=0.2)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command")
    p = subprocess.Popen(cmd, start_new_session=True)
    low, tripped = avail_mb(), 0
    while p.poll() is None:
        m = avail_mb()
        low = min(low, m)
        if m < a.floor_mb and not tripped:
            tripped = 1
            os.killpg(p.pid, signal.SIGTERM)
        time.sleep(a.period_s)
    print(f"MEMGUARD min_avail_mb={low} tripped={tripped} rc={p.returncode}", flush=True)
    return 0 if p.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
