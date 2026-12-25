#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""gpu_ceiling.py - the usable GPU memory ceiling for the weights fit check, read and never probed by allocation
(`.claude/commands/laiath/memory-formula.md` `### Reading the usable ceiling`). Stdlib only, Python 3.8, Linux and Windows.

    python .laiath/scripts/gpu_ceiling.py [--device N]

Run it on the GPU target from the repo root (through $LAIATH_GPU_EXEC like machine_facts.py). The device is the Level Zero
index the run uses, picked like machine_facts.py `device.l0_index` (the MEM index of gpu_free_mem.py in this folder):
`--device N`, else `ONEAPI_DEVICE_SELECTOR=level_zero:N`, else the only GPU; several GPUs with neither is an error, never
a guess. It prints one line:
  UMA iGPU (loc=system)   ceiling = min(Sysman size, host available RAM)   the device cap, lowered only when the host
                          has less RAM free (Linux `MemAvailable`, Windows `ullAvailPhys` of GlobalMemoryStatusEx)
    GPU-CEILING gb=<x> loc=system size_gb=<s> avail_gb=<a> source=read:min(sysman-size,avail)
  discrete GPU (loc=device) ceiling = Sysman free VRAM; above it the driver evicts (pages out) to system memory
    GPU-CEILING gb=<x> loc=device size_gb=<s> free_gb=<f> source=read:sysman-free-vram
Pass it on as `weights_fit.py --ceiling-gb <x> --ceiling-source <source>`.
When a value cannot be read it prints `GPU-CEILING-ERR <reason>` and exits 1: the ceiling stays [needs-measurement].
It allocates no memory and changes nothing. Units: GiB (1024**3).
"""
import argparse
import ctypes
import os
import re
import subprocess
import sys

GIB = 1024 ** 3
READER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_free_mem.py")
MEM_RE = re.compile(r"^MEM (\d+) loc=(\w+) free=(\d+) size=(\d+)$")
SEL_RE = re.compile(r"^level_zero:(\d+)$")


def selected_device(arg, selector):
    """The device index from --device, else from a single-device ONEAPI_DEVICE_SELECTOR, else None."""
    if arg is not None:
        return arg
    m = SEL_RE.match((selector or "").strip())
    return int(m.group(1)) if m else None


def device_mem(reader_out, device):
    """((loc, free bytes, size bytes), None) of the MEM line of `device` (None: the only MEM line), else (None, reason)."""
    lines = [m for m in (MEM_RE.match(x.strip()) for x in reader_out.splitlines()) if m]
    if device is None:
        gpus = len(lines) + len(re.findall(r"^MEM-ERR \d+ ", reader_out, re.M))
        if gpus > 1:
            return None, ("%d GPUs and no device named: pass --device <l0_index> (machine-facts device.l0_index) "
                          "or set ONEAPI_DEVICE_SELECTOR=level_zero:<n>" % gpus)
        device = int(lines[0].group(1)) if lines else 0
    for m in lines:
        if int(m.group(1)) == device:
            return (m.group(2), int(m.group(3)), int(m.group(4))), None
    errs = [x.strip() for x in reader_out.splitlines() if x.startswith("MEM-ERR")]
    return None, "no Sysman memory reading for device %d: %s" % (
        device, errs[0] if errs else "gpu_free_mem.py printed no MEM line for it")


def read_mem(device):
    try:
        p = subprocess.run([sys.executable, READER], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        return None, "gpu_free_mem.py did not run: %s" % e
    return device_mem(p.stdout, device)


def meminfo_available(text):
    """MemAvailable of a /proc/meminfo text in bytes, else None."""
    m = re.search(r"^MemAvailable:\s+(\d+)\s*kB", text, re.M)
    return int(m.group(1)) * 1024 if m else None


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def read_available():
    """(available host RAM in bytes, None) or (None, reason)."""
    if sys.platform == "win32":
        st = _MemStatus()
        st.dwLength = ctypes.sizeof(_MemStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None, "GlobalMemoryStatusEx failed"
        return int(st.ullAvailPhys), None
    try:
        with open("/proc/meminfo") as fh:
            v = meminfo_available(fh.read())
    except OSError as e:
        return None, "/proc/meminfo unreadable: %s" % e
    return (v, None) if v is not None else (None, "no MemAvailable line in /proc/meminfo")


def uma_line(size, avail):
    return "GPU-CEILING gb=%.2f loc=system size_gb=%.2f avail_gb=%.2f source=read:min(sysman-size,avail)" % (
        min(size, avail) / GIB, size / GIB, avail / GIB)


def vram_line(size, free):
    return "GPU-CEILING gb=%.2f loc=device size_gb=%.2f free_gb=%.2f source=read:sysman-free-vram" % (
        free / GIB, size / GIB, free / GIB)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gpu_ceiling.py", description=__doc__.split("\n")[0])
    ap.add_argument("--device", type=int, help="Level Zero device index of the run (machine-facts device.l0_index)")
    a = ap.parse_args(argv)
    mem, why = read_mem(selected_device(a.device, os.environ.get("ONEAPI_DEVICE_SELECTOR")))
    if mem is not None:
        loc, free, size = mem
        if loc == "device":
            print(vram_line(size, free))
            return 0
        avail, why = read_available()
        if avail is not None:
            print(uma_line(size, avail))
            return 0
    print("GPU-CEILING-ERR %s" % why)
    return 1


if __name__ == "__main__":
    sys.exit(main())
