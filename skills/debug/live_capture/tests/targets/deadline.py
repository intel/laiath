# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Live-capture acceptance target for the moment probe (suite `moment` of live_check.py).

Usage: deadline.py [--arm-after S]   (default 8)

After S seconds a worker thread blocks in a native sleep (Linux libc usleep, Windows kernel32 SleepEx), the main
thread joins it with a 20 ms deadline, and on the miss calls one distinctive native function (the failure handler),
prints DEADLINE-MISSED and exits 0 without waiting for the worker. A probe armed at MOMENT_LOC therefore dumps every
thread, the worker inside its sleep call included, at the moment the miss is handled. Stdlib ctypes only.
"""
import ctypes
import os
import sys
import threading
import time

LINUX = sys.platform.startswith("linux")
WIN = sys.platform == "win32"

# Probe LOC the suite passes (`probe --at`). Linux: libc getpgid, called once by the failure handler.
# Windows: ntdll!RtlGetCurrentProcessorNumber (the code behind kernel32.GetCurrentProcessorNumber);
# unverified in cdb, no case uses it (the Windows branch only has to run).
MOMENT_LOC = "getpgid" if LINUX else "ntdll!RtlGetCurrentProcessorNumber"
JOIN_TIMEOUT_S = 0.02


def _worker():
    if WIN:
        ctypes.windll.kernel32.SleepEx(30000, False)
    else:
        ctypes.CDLL(None).usleep(30_000_000)


def _handler():
    """The failure-handling function: one distinctive native call."""
    if WIN:
        ctypes.windll.kernel32.GetCurrentProcessorNumber()
    else:
        ctypes.CDLL(None).getpgid(0)


def main(argv):
    arm = 8.0
    if "--arm-after" in argv:
        arm = float(argv[argv.index("--arm-after") + 1])
    time.sleep(arm)
    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()
    worker.join(timeout=JOIN_TIMEOUT_S)
    if worker.is_alive():
        _handler()
        print("DEADLINE-MISSED", flush=True)
        os._exit(0)  # do not wait for the worker's native sleep
    print("DEADLINE-MET", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
