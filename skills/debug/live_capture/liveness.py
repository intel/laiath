# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Read-only liveness probes and the tagged reap of the live-capture skill (plan K1, K2, K10).

    sample(roots, pids, tag, logs)   one sample of a case tree (JSON of plan K1)
    machine()                        one machine-level sample (JSON of plan K10)
    reap_targets(procs, tag, pids)   pure: the pids a reap may signal
    reap(tag, pids, wait, kill)      SIGKILL / TerminateProcess to those pids, verify the tree is gone

`sample` and `machine` read files and query APIs only: no ptrace, no signal, no write, no debugger.
`null` (None) means unknown, never 0.  Flat module (shipped top level by the remote payload): sibling
modules are imported by their flat names.  Test seams (env): LAIATH_PROC_ROOT (proc_snapshot),
LAIATH_LIVENESS_DRM_ROOT (default /sys/class/drm), LAIATH_LIVENESS_FDINFO_ROOT (default the proc root),
LAIATH_LIVENESS_DEV_ROOT (default /dev/dri).  `machine` inside a WSL VM samples the Windows host through
the WSL interop (the only spawn of this module; a VM reading is never reported as the host).
Stdlib only.
"""
import base64
import errno
import glob
import io
import json
import mmap
import os
import re
import shutil
import signal
import struct
import subprocess
import tarfile
import threading
import time

DRM_ROOT = "/sys/class/drm"
DEV_ROOT = "/dev/dri"
_CYCLES_RE = re.compile(r"^drm-cycles-(\w+):\s*(\d+)", re.M)
_IO_RE = re.compile(r"^(rchar|wchar):\s*(\d+)", re.M)
_PDH_INST_RE = re.compile(r"pid_(\d+)_luid_(0x[0-9A-Fa-f]+)_(0x[0-9A-Fa-f]+)_phys_(\d+)_(eng_\d+_engtype_\w+)")
_GPU_ENGINE_PATH = "\\GPU Engine(*)\\Running Time"
_PDH_MORE_DATA = 0x800007D2
_GPU_MEM_DEDICATED_PATH = "\\GPU Adapter Memory(*)\\Dedicated Usage"
_GPU_MEM_SHARED_PATH = "\\GPU Adapter Memory(*)\\Shared Usage"


def _ps():
    import proc_snapshot
    return proc_snapshot


def _proc_root():
    return _ps()._proc_root()


def _text(path):
    try:
        with open(path, "r", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _drm_root():
    return os.environ.get("LAIATH_LIVENESS_DRM_ROOT") or DRM_ROOT


def _clk_tck():
    try:
        return float(os.sysconf("SC_CLK_TCK"))
    except (AttributeError, ValueError, OSError):
        return 100.0


def _norm_state(c):
    return c if c in ("R", "S", "D", "Z", "T") else ("T" if c == "t" else "?")


# ------------------------------------------------------------------ host

def _host_linux(root):
    up = _text(os.path.join(root, "uptime"))
    try:
        uptime = float(up.split()[0])
    except (AttributeError, ValueError, IndexError):
        uptime = None
    bid = _text(os.path.join(root, "sys", "kernel", "random", "boot_id"))
    return {"uptime_s": uptime, "boot_id": bid.strip() if bid and bid.strip() else None}


def _host_windows():
    try:
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetTickCount64.restype = ctypes.c_ulonglong
        return {"uptime_s": k32.GetTickCount64() / 1000.0, "boot_id": None}
    except Exception:
        return {"uptime_s": None, "boot_id": None}


def _cpu_name_linux(root):
    """The CPU model name from <root>/cpuinfo: the first `model name` value, else a `Hardware` /
    `Processor` value (ARM); None when it cannot be read (never invented)."""
    text = _text(os.path.join(root, "cpuinfo"))
    if not text:
        return None
    found = {}
    for line in text.splitlines():
        key, sep, val = line.partition(":")
        key, val = key.strip().lower(), val.strip()
        if sep and val and key in ("model name", "hardware", "processor") and key not in found:
            found[key] = val
    return found.get("model name") or found.get("hardware") or found.get("processor") or None


def _cpu_name_windows():
    """ProcessorNameString of HKLM\\HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0; None on any error."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
        val = str(val).strip()
        return val or None
    except Exception:  # noqa: BLE001 - unreadable is None, never a guess
        return None


# --------------------------------------------------------------- GPU (Linux)

def _gtidle(drm_root):
    """{<gt dir relative to the drm root>: idle_residency_ms} of every gtidle node that reads."""
    out = {}
    pattern = os.path.join(drm_root, "card*", "device", "tile*", "gt*", "gtidle", "idle_residency_ms")
    for path in sorted(glob.glob(pattern)):
        raw = _text(path)
        try:
            val = int((raw or "").strip())
        except ValueError:
            continue
        gt_dir = os.path.dirname(os.path.dirname(path))
        out[os.path.relpath(gt_dir, drm_root).replace(os.sep, "/")] = val
    return out


def _gt_role(drm_root, gt):
    """"main" (the gt has an rcs / ccs / bcs engine), "media" (only vcs / vecs / gsccs) or None (engines not
    readable) for one `_gtidle` key, from the xe `engines/` directory of that gt."""
    try:
        names = set(os.listdir(os.path.join(drm_root, gt, "engines")))
    except OSError:
        return None
    if names & {"rcs", "ccs", "bcs"}:
        return "main"
    if names & {"vcs", "vecs", "gsccs"}:
        return "media"
    return None


def _fdinfo_pid(froot, pid, tid=None):
    """-> ("cycles", n) | ("none", 0) | ("absent", 0) | ("unreadable", 0) for one pid.
    cycles: drm-cycles-* lines read (n = sum, 0 is a known 0); none: readable, no drm- line at all
    (no GPU client); absent: drm- lines but no drm-cycles-* (i915 drm-engine-only, RT-03).
    tid: a zombie leader has no fd table of its own, its live thread's fdinfo is read instead."""
    base = os.path.join(froot, str(pid), "fdinfo") if tid is None else \
        os.path.join(froot, str(pid), "task", str(tid), "fdinfo")
    try:
        names = os.listdir(base)
    except OSError:
        return "unreadable", 0
    total, seen_cycles, seen_drm, read_any = 0, False, False, False
    for n in names:
        raw = _text(os.path.join(base, n))
        if raw is None:
            continue
        read_any = True
        for m in _CYCLES_RE.finditer(raw):
            total += int(m.group(2))
            seen_cycles = True
        if re.search(r"^drm-", raw, re.M):
            seen_drm = True
    if names and not read_any:
        return "unreadable", 0
    if seen_cycles:
        return "cycles", total
    return ("absent", 0) if seen_drm else ("none", 0)


def _gpu_client_linux(plist):
    froot = os.environ.get("LAIATH_LIVENESS_FDINFO_ROOT") or _proc_root()
    probes = []
    for x in plist:
        if x["state"] != "Z":
            probes.append((x["pid"], None))
        else:
            live = [t["tid"] for t in x["threads"] if t["state"] != "Z"]
            if live:
                probes.append((x["pid"], live[0]))
    if not probes:
        return {"cycles": None, "reason": "no-procs"}
    res = [_fdinfo_pid(froot, pid, tid) for pid, tid in probes]
    kinds = {k for k, _ in res}
    if "absent" in kinds:
        return {"cycles": None, "reason": "drm-cycles-absent"}
    if "unreadable" in kinds:
        return {"cycles": None, "reason": "fdinfo-unreadable"}
    if "cycles" in kinds:
        return {"cycles": sum(n for k, n in res if k == "cycles"), "reason": "ok"}
    return {"cycles": 0, "reason": "no-gpu-client"}


# ------------------------------------------------------------- Linux sample

def _linux_proc(root, pid, p, clk):
    base = os.path.join(root, str(pid))
    raw = _text(os.path.join(base, "stat"))
    if raw is None:
        return None
    try:
        state, ut, st = _ps()._parse_stat_cpu(raw)
    except (ValueError, IndexError):
        return None
    threads = []
    try:
        tids = [t for t in os.listdir(os.path.join(base, "task")) if t.isdigit()]
    except OSError:
        tids = []
    for t in sorted(tids, key=int):
        traw = _text(os.path.join(base, "task", t, "stat"))
        if traw is None:
            continue
        try:
            tstate, tut, tst = _ps()._parse_stat_cpu(traw)
        except (ValueError, IndexError):
            continue
        threads.append({"tid": int(t), "state": tstate, "cpu_s": (tut + tst) / clk})
    io = _text(os.path.join(base, "io"))
    io_b = None
    if io is not None:
        vals = dict(_IO_RE.findall(io))
        if "rchar" in vals and "wchar" in vals:
            io_b = int(vals["rchar"]) + int(vals["wchar"])
    live = sum(1 for t in threads if t["state"] != "Z") if state == "Z" else 0
    return {"pid": pid, "start": str(p["start"]), "comm": p["image"], "state": _norm_state(state),
            "cpu_s": (ut + st) / clk, "io_b": io_b, "threads": threads,
            "zombie_leader_live_threads": live}


# ----------------------------------------------------------- Windows probes

def _win_k32():
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenThread.restype = wintypes.HANDLE
    k32.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    k32.GetThreadTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    return k32


def _ft(ft):
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


def _win_times(k32, getter, handle):
    """kernel + user time of a process / thread handle in seconds, None when unreadable."""
    import ctypes
    from ctypes import wintypes

    ft = [wintypes.FILETIME() for _ in range(4)]
    if not getter(handle, *[ctypes.byref(x) for x in ft]):
        return None
    return (_ft(ft[2]) + _ft(ft[3])) / 1e7


def _win_threads(k32, pid_set):
    """{pid: [(tid, cpu_s)]} for every thread owned by a pid of the set (Toolhelp32 + GetThreadTimes)."""
    import ctypes
    from ctypes import wintypes

    class THREADENTRY32(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                    ("th32ThreadID", wintypes.DWORD), ("th32OwnerProcessID", wintypes.DWORD),
                    ("tpBasePri", ctypes.c_long), ("tpDeltaPri", ctypes.c_long),
                    ("dwFlags", wintypes.DWORD)]

    k32.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
    k32.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
    out = {}
    snap = k32.CreateToolhelp32Snapshot(0x4, 0)  # TH32CS_SNAPTHREAD
    if snap in (None, ctypes.c_void_p(-1).value):
        return out
    try:
        te = THREADENTRY32()
        te.dwSize = ctypes.sizeof(THREADENTRY32)
        ok = k32.Thread32First(snap, ctypes.byref(te))
        while ok:
            if te.th32OwnerProcessID in pid_set:
                h = k32.OpenThread(0x800, False, te.th32ThreadID)  # THREAD_QUERY_LIMITED_INFORMATION
                if h:
                    cpu = _win_times(k32, k32.GetThreadTimes, h)
                    k32.CloseHandle(h)
                    if cpu is not None:
                        out.setdefault(te.th32OwnerProcessID, []).append((te.th32ThreadID, cpu))
            ok = k32.Thread32Next(snap, ctypes.byref(te))
    finally:
        k32.CloseHandle(snap)
    return out


def _win_io(k32, handle):
    import ctypes
    from ctypes import wintypes

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    k32.GetProcessIoCounters.argtypes = [wintypes.HANDLE, ctypes.POINTER(IO_COUNTERS)]
    ioc = IO_COUNTERS()
    if not k32.GetProcessIoCounters(handle, ctypes.byref(ioc)):
        return None
    return ioc.ReadTransferCount + ioc.WriteTransferCount + ioc.OtherTransferCount


def _windows_procs(tree, procs):
    k32 = _win_k32()
    threads = _win_threads(k32, set(tree))
    out = []
    for pid in tree:
        cpu, io_b = None, None
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if h:
            cpu = _win_times(k32, k32.GetProcessTimes, h)
            io_b = _win_io(k32, h)
            k32.CloseHandle(h)
        th = [{"tid": "%x" % tid, "state": "?", "cpu_s": c} for tid, c in threads.get(pid, [])]
        if cpu is None:
            cpu = sum(t["cpu_s"] for t in th)
        p = procs[pid]
        out.append({"pid": pid, "start": str(p["start"]), "comm": p["image"], "state": "?",
                    "cpu_s": cpu, "io_b": io_b, "threads": th, "zombie_leader_live_threads": 0})
    return out


def _pdh_engines():
    """{PDH instance name: cumulative Running Time (100 ns)} of `\\GPU Engine(*)\\Running Time`.
    Raises OSError / RuntimeError on any PDH failure (callers turn that into null + a reason)."""
    return _pdh_raw(_GPU_ENGINE_PATH)


def _pdh_raw(path):
    """{PDH instance name: raw counter value} of the wildcard counter `path` (one collect, no rate).
    Raises OSError / RuntimeError on any PDH failure; the PDH rc stays in the message."""
    import ctypes
    from ctypes import wintypes

    pdh = ctypes.WinDLL("pdh")

    class PDH_RAW_COUNTER(ctypes.Structure):
        _fields_ = [("CStatus", wintypes.DWORD), ("TimeStamp", wintypes.FILETIME),
                    ("FirstValue", ctypes.c_longlong), ("SecondValue", ctypes.c_longlong),
                    ("MultiCount", wintypes.DWORD)]

    class PDH_RAW_COUNTER_ITEM_W(ctypes.Structure):
        _fields_ = [("szName", wintypes.LPWSTR), ("RawValue", PDH_RAW_COUNTER)]

    for fn in ("PdhOpenQueryW", "PdhAddEnglishCounterW", "PdhCollectQueryData", "PdhGetRawCounterArrayW",
               "PdhCloseQuery"):
        getattr(pdh, fn).restype = ctypes.c_uint32
    pdh.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
    pdh.PdhAddEnglishCounterW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR, ctypes.c_size_t,
                                          ctypes.POINTER(ctypes.c_void_p)]
    pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
    pdh.PdhGetRawCounterArrayW.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD),
                                           ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]

    query = ctypes.c_void_p()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
        raise OSError("PdhOpenQueryW failed")
    try:
        counter = ctypes.c_void_p()
        rc = pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(counter))
        if rc != 0:
            raise OSError("PdhAddEnglishCounterW 0x%08x" % rc)
        rc = pdh.PdhCollectQueryData(query)
        if rc != 0:
            raise OSError("PdhCollectQueryData 0x%08x" % rc)
        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        rc = pdh.PdhGetRawCounterArrayW(counter, ctypes.byref(size), ctypes.byref(count), None)
        if rc != _PDH_MORE_DATA:
            raise OSError("PdhGetRawCounterArrayW size 0x%08x" % rc)
        buf = ctypes.create_string_buffer(size.value)
        rc = pdh.PdhGetRawCounterArrayW(counter, ctypes.byref(size), ctypes.byref(count), buf)
        if rc != 0:
            raise OSError("PdhGetRawCounterArrayW 0x%08x" % rc)
        items = ctypes.cast(buf, ctypes.POINTER(PDH_RAW_COUNTER_ITEM_W))
        out = {}
        for i in range(count.value):
            if items[i].RawValue.CStatus in (0, 1):  # PDH_CSTATUS_VALID_DATA / NEW_DATA
                out[items[i].szName] = int(items[i].RawValue.FirstValue)
        return out
    finally:
        pdh.PdhCloseQuery(query)


def _gpu_client_windows(tree):
    try:
        engines = _pdh_engines()
    except Exception:  # any PDH / ctypes failure is "unknown", never a crash of the sample
        return {"cycles": None, "reason": "pdh-unavailable"}
    mine = set(tree)
    total = 0
    for name, val in engines.items():
        m = _PDH_INST_RE.match(name)
        if m and int(m.group(1)) in mine:
            total += val
    return {"cycles": total, "reason": "ok"}


# ------------------------------------------------------------------- sample

def _log_stat(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return {"size": st.st_size, "mtime": st.st_mtime}


def _sample_roots(procs, roots, pids, tag):
    ps = _ps()
    windows = ps.PLATFORM == "windows"
    out = [r for r in roots if r in procs]
    for pid, start in pids:
        if pid in procs and str(procs[pid]["start"]) == str(start) and pid not in out:
            out.append(pid)
    if tag is not None:
        marker = ("%s=%s" % (ps.TAG_VAR, tag)).encode()
        for pid, p in procs.items():
            if not windows and p["environ"] and marker in p["environ"] and pid not in out:
                out.append(pid)
        for pid in ps.read_pidfile(tag, procs, windows):
            if pid in procs and pid not in out:
                out.append(pid)
    return out


def sample(roots, pids, tag, logs=(), procs=None):
    """One K1 sample.  roots: pids; pids: [(pid, start_str)] of the previous sample (kept only while the
    start still matches); tag: case tag or None; logs: paths whose size / mtime are reported."""
    ps = _ps()
    windows = ps.PLATFORM == "windows"
    procs = ps.list_processes() if procs is None else procs
    tree = ps.tree_pids(procs, _sample_roots(procs, roots, pids, tag))
    # C-DUT-ORDER: the DUT lookup (it may spawn Level Zero enumeration) runs before `t`, so `t` and the
    # gtidle read below stay adjacent and the lookup time never enters the gpud window.
    if windows:
        dut, dut_why = None, "windows-no-gtidle"
    else:
        _, dut, dut_why = _cards_dut(_drm_root())
        dut, dut_why = _dut_env_guard(dut, dut_why, procs, tree)
    t = time.time()
    if windows:
        plist = _windows_procs(tree, procs)
        host = _host_windows()
        client = _gpu_client_windows(tree) if tree else {"cycles": None, "reason": "no-procs"}
        device = {"idle_ms": None, "reason": "windows-no-gtidle"}
    else:
        root = _proc_root()
        clk = _clk_tck()
        plist = [x for x in (_linux_proc(root, pid, procs[pid], clk) for pid in tree) if x]
        host = _host_linux(root)
        client = _gpu_client_linux(plist)
        idle = _gtidle(_drm_root())
        device = {"idle_ms": idle, "reason": "ok"} if idle else {"idle_ms": None, "reason": "no-gtidle"}
    return {"t": t, "host": host, "procs": plist, "gpu_client": client, "gpu_device": device,
            "dut": dut, "dut_reason": dut_why, "logs": {p: _log_stat(p) for p in logs}}


# ------------------------------------------------------------------ machine

def _cpu_linux(root):
    text = _text(os.path.join(root, "stat")) or ""
    line = next((ln for ln in text.splitlines() if ln.startswith("cpu ")), None)
    ncpu = sum(1 for ln in text.splitlines() if re.match(r"cpu\d+ ", ln)) or os.cpu_count()
    load = _text(os.path.join(root, "loadavg"))
    try:
        load1 = float(load.split()[0])
    except (AttributeError, ValueError, IndexError):
        load1 = None
    busy = total = None
    if line:
        try:
            f = [int(x) for x in line.split()[1:9]]  # user nice system idle iowait irq softirq steal
            total = sum(f)
            busy = total - f[3] - f[4]
        except (ValueError, IndexError):
            busy = total = None
    return {"busy_ticks": busy, "total_ticks": total, "ncpu": ncpu, "load1": load1}


def _cpu_windows():
    import ctypes
    from ctypes import wintypes

    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetSystemTimes.argtypes = [ctypes.POINTER(wintypes.FILETIME)] * 3
        ft = [wintypes.FILETIME() for _ in range(3)]
        if not k32.GetSystemTimes(*[ctypes.byref(x) for x in ft]):
            raise OSError("GetSystemTimes failed")
    except Exception:
        return {"busy_ticks": None, "total_ticks": None, "ncpu": os.cpu_count(), "load1": None}
    idle, kernel, user = (_ft(x) for x in ft)
    total = kernel + user  # kernel time includes idle time
    return {"busy_ticks": total - idle, "total_ticks": total, "ncpu": os.cpu_count(), "load1": None}


_DXCORE_FACTORY_IID = "78ee5945-c36e-4b13-a669-005dd11c0f06"  # IDXCoreAdapterFactory
_DXCORE_ADAPTER_IID = "f0db4c7f-fe5a-42a2-bd62-f2a6cf6fc83e"  # IDXCoreAdapter
_DXCORE_IS_INTEGRATED = 12  # DXCoreAdapterProperty::IsIntegrated


def _guid(text):
    import ctypes
    import uuid

    class GUID(ctypes.Structure):
        _fields_ = [("b", ctypes.c_ubyte * 16)]

    g = GUID()
    ctypes.memmove(ctypes.byref(g), uuid.UUID(text).bytes_le, 16)
    return g


def _com_call(obj, index, argtypes, *args):
    """Call vtable slot `index` of the COM object `obj` (a c_void_p); the HRESULT as a signed int. Windows only;
    the name tests patch (there is no COM object on the test box)."""
    import ctypes

    tbl = ctypes.cast(ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
    return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(tbl[index])(obj, *args)


def _com_release(obj):
    try:
        _com_call(obj, 2, ())
    except Exception:  # noqa: BLE001 - a failed Release only leaks the handle
        pass


def _hex_rc(rc):
    return "0x%08X" % (rc & 0xFFFFFFFF)


def _dxcore_factory():
    """-> (IDXCoreAdapterFactory c_void_p|None, why): one factory per `_win_adapters` call."""
    import ctypes

    try:
        lib = ctypes.WinDLL("dxcore")
    except Exception as exc:  # noqa: BLE001
        return None, "DXCore not loadable (%s)" % _one_line(exc)
    try:
        f = ctypes.c_void_p()
        rc = lib.DXCoreCreateAdapterFactory(ctypes.byref(_guid(_DXCORE_FACTORY_IID)), ctypes.byref(f))
    except Exception as exc:  # noqa: BLE001
        return None, "DXCoreCreateAdapterFactory failed (%s)" % _one_line(exc)
    if rc != 0 or not f.value:
        return None, "DXCoreCreateAdapterFactory rc %s" % _hex_rc(rc)
    return f, ""


def _dxcore_integrated(factory, hi, lo):
    """-> (True|False|None, why): DXCore IsIntegrated of the adapter with the D3DKMT LUID (hi, lo); None names the
    failed call and its HRESULT. The class is a platform-reported property, never read from a name or an id."""
    import ctypes
    from ctypes import wintypes

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", ctypes.c_long)]

    vp = ctypes.c_void_p
    ad = vp()
    try:
        luid = LUID(lo, ctypes.c_long(hi).value)
        rc = _com_call(factory, 4, (vp, vp, vp), ctypes.byref(luid), ctypes.byref(_guid(_DXCORE_ADAPTER_IID)),
                       ctypes.byref(ad))  # IDXCoreAdapterFactory::GetAdapterByLuid
    except Exception as exc:  # noqa: BLE001
        return None, "GetAdapterByLuid failed (%s)" % _one_line(exc)
    if rc != 0 or not ad.value:
        return None, "GetAdapterByLuid rc %s" % _hex_rc(rc)
    try:
        flag = ctypes.c_ubyte(0)
        rc = _com_call(ad, 6, (ctypes.c_int, ctypes.c_size_t, vp), _DXCORE_IS_INTEGRATED, 1,
                       ctypes.byref(flag))  # IDXCoreAdapter::GetProperty
        if rc != 0:
            return None, "GetProperty(IsIntegrated) rc %s" % _hex_rc(rc)
        return bool(flag.value), ""
    except Exception as exc:  # noqa: BLE001
        return None, "GetProperty(IsIntegrated) failed (%s)" % _one_line(exc)
    finally:
        _com_release(ad)


def _win_adapters():
    """{(luid high, luid low): {"name": str|None, "kind": "gpu"|"npu"|"software"|None, "seg": (dedicated video,
    dedicated system, shared system bytes)|None, "integrated": True|False|None, "class_reason": why|None}} of
    every adapter D3DKMTEnumAdapters3 lists (compute-only ones included: an NPU is compute-only), else of
    D3DKMTEnumAdapters2; {} on any failure (best effort: the PDH rows stay, without name / kind). `seg` (QAI
    type 3 GETSEGMENTSIZE) is read in its own try: a failure gives None and keeps the adapter's name and kind.
    `integrated` (kind gpu only) is DXCore IsIntegrated by LUID, one factory per call; None + `class_reason`
    when DXCore cannot answer."""
    factory, factory_why, opened = None, None, False
    try:
        import ctypes
        from ctypes import wintypes

        gdi = ctypes.WinDLL("gdi32")

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", ctypes.c_long)]

        class AINFO(ctypes.Structure):
            _fields_ = [("hAdapter", ctypes.c_uint), ("AdapterLuid", LUID), ("NumOfSources", ctypes.c_ulong),
                        ("bPrecise", wintypes.BOOL)]

        class ENUM3(ctypes.Structure):
            _fields_ = [("Filter", ctypes.c_ulonglong), ("NumAdapters", ctypes.c_ulong),
                        ("pAdapters", ctypes.POINTER(AINFO))]

        class ENUM2(ctypes.Structure):
            _fields_ = [("NumAdapters", ctypes.c_ulong), ("pAdapters", ctypes.POINTER(AINFO))]

        class QAI(ctypes.Structure):
            _fields_ = [("hAdapter", ctypes.c_uint), ("Type", ctypes.c_int), ("pPrivateDriverData", ctypes.c_void_p),
                        ("PrivateDriverDataSize", ctypes.c_uint)]

        class REG(ctypes.Structure):
            _fields_ = [(n, ctypes.c_wchar * 260) for n in ("AdapterString", "BiosString", "DacType", "ChipType")]

        class CLOSE(ctypes.Structure):
            _fields_ = [("hAdapter", ctypes.c_uint)]

        class SEG(ctypes.Structure):  # D3DKMT_SEGMENTSIZEINFO
            _fields_ = [(n, ctypes.c_ulonglong) for n in ("ded_video", "ded_system", "shared")]

        arr = (AINFO * 64)()
        n = 0
        if hasattr(gdi, "D3DKMTEnumAdapters3"):
            e3 = ENUM3(1, 64, arr)  # Filter = IncludeComputeOnly
            if gdi.D3DKMTEnumAdapters3(ctypes.byref(e3)) == 0:
                n = e3.NumAdapters
        if not n:
            e2 = ENUM2(64, arr)
            if gdi.D3DKMTEnumAdapters2(ctypes.byref(e2)) != 0:
                return {}
            n = e2.NumAdapters
        out = {}
        for i in range(min(n, 64)):
            a = arr[i]
            reg = REG()
            q = QAI(a.hAdapter, 8, ctypes.cast(ctypes.byref(reg), ctypes.c_void_p), ctypes.sizeof(reg))
            name = reg.AdapterString.strip() if gdi.D3DKMTQueryAdapterInfo(ctypes.byref(q)) == 0 else ""
            bits = ctypes.c_uint(0)
            q2 = QAI(a.hAdapter, 15, ctypes.cast(ctypes.byref(bits), ctypes.c_void_p), 4)  # KMTQAITYPE_ADAPTERTYPE
            known = gdi.D3DKMTQueryAdapterInfo(ctypes.byref(q2)) == 0
            seg = None
            try:
                sg = SEG()
                q3 = QAI(a.hAdapter, 3, ctypes.cast(ctypes.byref(sg), ctypes.c_void_p), ctypes.sizeof(sg))
                if gdi.D3DKMTQueryAdapterInfo(ctypes.byref(q3)) == 0:
                    seg = (int(sg.ded_video), int(sg.ded_system), int(sg.shared))
            except Exception:  # noqa: BLE001 - total unknown, name / kind kept
                seg = None
            gdi.D3DKMTCloseAdapter(ctypes.byref(CLOSE(a.hAdapter)))
            hi, lo = a.AdapterLuid.HighPart & 0xFFFFFFFF, a.AdapterLuid.LowPart & 0xFFFFFFFF
            kind = adapter_kind(bits.value) if known else None
            integrated = reason = None
            if kind == "gpu":
                if not opened:
                    opened = True
                    factory, factory_why = _dxcore_factory()
                if factory is None:
                    reason = factory_why
                else:
                    integrated, reason = _dxcore_integrated(factory, hi, lo)
            out[(hi, lo)] = {"name": name or None, "kind": kind, "seg": seg, "integrated": integrated,
                             "class_reason": reason or None}
        return out
    except Exception:  # noqa: BLE001 - names / kinds are best effort
        return {}
    finally:
        if factory is not None:
            _com_release(factory)


def adapter_kind(bits):
    """D3DKMT_ADAPTERTYPE bits -> kind: bit 2 SoftwareDevice -> software; bit 11 ComputeOnly without bit 1
    DisplaySupported -> npu; else gpu."""
    if bits & (1 << 2):
        return "software"
    if bits & (1 << 11) and not bits & (1 << 1):
        return "npu"
    return "gpu"


def _gpus_windows():
    """-> (gpus|None, reason): per adapter `{"id", "engines": {<engtype>: cumulative Running Time 100ns}}`
    (the consumer takes the delta per engine and the adapter's busy % is the max over engines; instances
    of dead processes vanish, so a per-engine delta can be negative and is skipped there)."""
    try:
        engines = _pdh_engines()
    except Exception:
        return None, "pdh-unavailable"
    adapters = {}
    for name, val in engines.items():
        m = _PDH_INST_RE.match(name)
        if not m:
            continue
        aid = "luid_%s_%s_phys_%s" % (m.group(2), m.group(3), m.group(4))
        eng = adapters.setdefault(aid, {})
        eng[m.group(5)] = eng.get(m.group(5), 0) + val
    if not adapters:
        return None, "no-gpu-engine"
    return [{"id": aid, "engines": e} for aid, e in sorted(adapters.items())], "ok"


_AID_RE = re.compile(r"luid_(0x[0-9A-Fa-f]+)_(0x[0-9A-Fa-f]+)_phys_\d+$")


def windows_split(rows, adapters):
    """PDH adapter rows -> (gpus, npus, dut, dut_reason). Each row gains `name` / `kind` from `adapters`
    (`_win_adapters`); a row without adapter info whose engines are all Neural is an NPU, and an `npu` row with
    any non-Neural engine is a GPU. NPUs leave the GPU list. DUT: the only adapter of kind gpu, else None with a reason."""
    gpus, npus = [], []
    for r in rows or []:
        m = _AID_RE.match(r.get("id") or "")
        info = adapters.get((int(m.group(1), 16), int(m.group(2), 16))) if m else None
        kind = (info or {}).get("kind")
        if kind is None:
            engs = list((r.get("engines") or {}).keys())
            kind = "npu" if engs and all(e.endswith("_engtype_Neural") for e in engs) else "gpu"
        if kind == "npu" and any(not e.endswith("_engtype_Neural") for e in (r.get("engines") or {})):
            kind = "gpu"  # a compute-only discrete GPU (no display) still has a non-Neural engine
        row = dict(r, name=(info or {}).get("name"), kind=kind, dut=False)
        (npus if kind == "npu" else gpus).append(row)
    real = [g for g in gpus if g["kind"] == "gpu"]
    if len(real) == 1:
        real[0]["dut"] = True
        return gpus, npus, {"id": real[0]["id"], "name": real[0]["name"], "basis": "only GPU adapter"}, ""
    reason = "no GPU adapter" if not real else \
        "%d GPU adapters; the device selector is mapped on Linux only" % len(real)
    return gpus, npus, None, reason


# ----------------------------------------------------------- GPU memory (Windows)

_MEM_INST_RE = re.compile(r"luid_(0x[0-9A-Fa-f]+)_(0x[0-9A-Fa-f]+)_phys_(\d+)$")
_PDH_MEM_NAME = "PDH \\GPU Adapter Memory"
_PDH_DENIED_RE = re.compile(r"0x(?:0*5|c0000bdb)\b", re.I)


def _mem_inst_key(text):
    m = _MEM_INST_RE.match(text or "")
    return (int(m.group(1), 16), int(m.group(2), 16), int(m.group(3))) if m else None


def _pdh_mem_reason(exc):
    msg = " ".join(str(exc).split())
    if _PDH_DENIED_RE.search(msg):
        return "no permission: %s counters not readable for this user" % _PDH_MEM_NAME
    return "counter not readable: %s: %s" % (_PDH_MEM_NAME, msg)


def _gpu_mem_windows(adapters, busy_ids):
    """-> (entries|None, reason): per adapter of kind gpu that has a PDH GPU Adapter Memory instance or a busy
    row (`busy_ids`) one entry {id, name, class, pool, pci, used, total, reason} (plan C-GPUMEM, C-GPUCLASS). The
    class is the adapter's DXCore IsIntegrated (`_win_adapters`); the pool follows it: discrete -> dedicated
    (Dedicated Usage / DedicatedVideoMemorySize), integrated -> shared (Dedicated + Shared Usage over the three
    segments, the platform's configurable GPU-accessible limit), class not reported -> unknown. Never invents a
    reading: an unread value is None with a reason of one of the three class prefixes."""
    if not adapters:
        return None, "adapter list not readable (D3DKMTEnumAdapters)"
    counters, errs = {}, {}
    for pool, path in (("dedicated", _GPU_MEM_DEDICATED_PATH), ("shared", _GPU_MEM_SHARED_PATH)):
        counters[pool] = {}
        try:
            for name, val in _pdh_raw(path).items():
                k = _mem_inst_key(name)
                if k:
                    counters[pool][k] = (name, int(val))
        except Exception as exc:  # noqa: BLE001 - one counter failing never fails the sample
            errs[pool] = _pdh_mem_reason(exc)
    busy = {}
    for bid in busy_ids or []:
        k = _mem_inst_key(bid)
        if k:
            busy[k] = bid
    out = []
    for luid, info in sorted(adapters.items()):
        info = info or {}
        if info.get("kind") != "gpu":
            continue
        keys = {k for c in counters.values() for k in c if k[:2] == luid} | {k for k in busy if k[:2] == luid}
        for k in sorted(keys):
            text = next((c[k][0] for c in counters.values() if k in c), busy.get(k))
            out.append(_gpu_mem_entry(text, k, info, counters, errs))
    if not out:
        return None, next(iter(errs.values()), "no GPU adapter with a memory counter")
    return out, "ok"


def _gpu_mem_entry(text, key, info, counters, errs):
    e = {"id": text, "name": info.get("name"), "class": "unknown", "pool": "unknown", "pci": None, "used": None,
         "total": None, "reason": ""}
    integrated, seg = info.get("integrated"), info.get("seg")
    if integrated is None:
        e["reason"] = "counter not readable: GPU class not reported (%s), memory pool unknown" % (
            info.get("class_reason") or "no class information")
        return e
    pool = "shared" if integrated else "dedicated"
    e["class"], e["pool"] = ("integrated" if integrated else "discrete"), pool
    read = ("dedicated", "shared") if integrated else ("dedicated",)  # an igfx: Dedicated + Shared Usage
    for p in read:
        if p in errs:
            e["reason"] = errs[p]
            return e
    for p in read:
        if key not in counters[p]:
            e["reason"] = "counter not readable: no PDH GPU Adapter Memory instance for this adapter"
            return e
    for p in read:
        if counters[p][key][1] < 0:
            e["reason"] = "counter not readable: %s reports a negative %s usage" % (_PDH_MEM_NAME, p)
            return e
    used = sum(counters[p][key][1] for p in read)
    e["used"] = used
    if seg is None:
        e["reason"] = "total unknown: D3DKMT GETSEGMENTSIZE failed"
        return e
    total = sum(seg) if integrated else seg[0]
    if not total:
        e["reason"] = "total unknown: %s pool size 0" % pool
        return e
    e["total"] = total
    if used > total:
        e["used"] = None
        e["reason"] = "counter not readable: %s usage exceeds the %s pool size" % (_PDH_MEM_NAME, pool)
        return e
    e["reason"] = "ok"
    return e


# ------------------------------------------------------- Linux DUT card

def _dev_root():
    return os.environ.get("LAIATH_LIVENESS_DEV_ROOT") or DEV_ROOT


def _uevent(path):
    out = {}
    for ln in (_text(os.path.join(path, "uevent")) or "").splitlines():
        k, _, v = ln.partition("=")
        if k:
            out[k.strip()] = v.strip()
    return out


def _pci_of(dev_dir):
    return (_uevent(dev_dir).get("PCI_SLOT_NAME") or os.path.basename(os.path.realpath(dev_dir))).lower()


def _driver_of(dev_dir):
    """Kernel driver bound to the PCI device: basename of its `driver` symlink, else the uevent DRIVER key
    (same value), else None."""
    try:
        name = os.path.basename(os.readlink(os.path.join(dev_dir, "driver")))
    except OSError:
        name = _uevent(dev_dir).get("DRIVER")
    return name or None


def intel_cards(drm_root):
    """{"cardN": {"pci", "pci_id", "driver", "nodes": {node name}, "devs": {"maj:min"}}} of every Intel
    display-class DRM card (uevent PCI_ID 8086:*, PCI_CLASS 3*); render nodes of the same PCI device join its
    node sets; `driver` is the bound kernel driver (None when unreadable)."""
    cards, by_pci = {}, {}
    try:
        names = sorted(os.listdir(drm_root))
    except OSError:
        return cards
    for n in names:
        if not re.match(r"^card\d+$", n):
            continue
        ue = _uevent(os.path.join(drm_root, n, "device"))
        pci_id = ue.get("PCI_ID", "").upper()
        if not pci_id.startswith("8086:") or not ue.get("PCI_CLASS", "").startswith("3"):
            continue
        c = {"pci": _pci_of(os.path.join(drm_root, n, "device")), "pci_id": pci_id,
             "driver": _driver_of(os.path.join(drm_root, n, "device")), "nodes": {n}, "devs": set()}
        cards[n] = c
        by_pci[c["pci"]] = c
    for n in names:
        if n in cards or not re.match(r"^(card|renderD)\d+$", n):
            continue
        c = by_pci.get(_pci_of(os.path.join(drm_root, n, "device")))
        if c is not None:
            c["nodes"].add(n)
    for c in cards.values():
        for n in c["nodes"]:
            d = (_text(os.path.join(drm_root, n, "dev")) or "").strip()
            if d:
                c["devs"].add(d)
    return cards


def _dev_nodes(dev_root):
    """(node names, {"maj:min" of char devices}) this execution environment holds (a container gets a subset),
    None when the dev root is unreadable."""
    import stat as _st

    try:
        names = os.listdir(dev_root)
    except OSError:
        return None
    devs = set()
    for n in names:
        try:
            st = os.stat(os.path.join(dev_root, n))
        except OSError:
            continue
        if _st.S_ISCHR(st.st_mode):
            devs.add("%d:%d" % (os.major(st.st_rdev), os.minor(st.st_rdev)))
    return set(names), devs


_SEL_RE = re.compile(r"^(?:level_zero|\*):(\d+)(?:\.\d+)?$")
_ZE_RE = re.compile(r"^(\d+)(?:\.\d+)?$")


def _l0_gpu_pcis(timeout=5.0):
    """PCI addresses ("dddd:bb:dd.f") of the Level Zero GPU devices in enumeration order (the loader applies
    ZE_AFFINITY_MASK of this environment), None when Level Zero is absent or slow. Read-only queries in a
    daemon thread so a stuck driver never holds the sample."""
    res = {}

    def run():
        try:
            import ctypes

            lib = ctypes.CDLL("libze_loader.so.1")
            if lib.zeInit(0) != 0:
                return

            class Addr(ctypes.Structure):
                _fields_ = [(k, ctypes.c_uint32) for k in ("domain", "bus", "device", "function")]

            class Speed(ctypes.Structure):
                _fields_ = [("gen", ctypes.c_int32), ("width", ctypes.c_int32), ("maxBandwidth", ctypes.c_int64)]

            class Pci(ctypes.Structure):
                _fields_ = [("stype", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("address", Addr),
                            ("maxSpeed", Speed)]

            n = ctypes.c_uint32(0)
            lib.zeDriverGet(ctypes.byref(n), None)
            drv = (ctypes.c_void_p * n.value)()
            lib.zeDriverGet(ctypes.byref(n), drv)
            out = []
            for d in drv:
                m = ctypes.c_uint32(0)
                lib.zeDeviceGet(ctypes.c_void_p(d), ctypes.byref(m), None)
                devs = (ctypes.c_void_p * m.value)()
                lib.zeDeviceGet(ctypes.c_void_p(d), ctypes.byref(m), devs)
                for dv in devs:
                    props = ctypes.create_string_buffer(4096)
                    ctypes.c_uint32.from_buffer(props, 0).value = 0x3  # ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES
                    if lib.zeDeviceGetProperties(ctypes.c_void_p(dv), props) != 0 \
                            or ctypes.c_uint32.from_buffer(props, 16).value != 1:  # type != ZE_DEVICE_TYPE_GPU
                        continue
                    p = Pci()
                    p.stype = 0x10008  # ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES
                    if lib.zeDevicePciGetPropertiesExt(ctypes.c_void_p(dv), ctypes.byref(p)) != 0:
                        out.append(None)
                        continue
                    a = p.address
                    out.append("%04x:%02x:%02x.%x" % (a.domain, a.bus, a.device, a.function))
            res["pcis"] = out
        except Exception:  # noqa: BLE001 - no Level Zero here
            return

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    return res.get("pcis")


def linux_dut(cards):
    """-> ({card, pci, pci_id, basis} | None, reason). Basis order: the only Intel card whose device node this
    environment holds (a container's pass-through subset); the card the ONEAPI_DEVICE_SELECTOR level_zero index
    or ZE_AFFINITY_MASK of this environment names (Level Zero enumeration -> PCI address); the only Intel GPU
    card; else None with the reason."""
    if not cards:
        return None, "no Intel GPU card"

    def pick(name, basis):
        c = cards[name]
        return {"card": name, "pci": c["pci"], "pci_id": c["pci_id"], "basis": basis}, ""

    nodes = _dev_nodes(_dev_root())
    if nodes is not None and len(cards) > 1:
        names, devs = nodes
        by_dev = [k for k, c in cards.items() if c["devs"] & devs]
        held = by_dev if devs and by_dev else [k for k, c in cards.items() if c["nodes"] & names]
        if len(held) == 1:
            return pick(held[0], "only GPU device node in this environment")
    sel = (os.environ.get("ONEAPI_DEVICE_SELECTOR") or "").strip()
    ze = (os.environ.get("ZE_AFFINITY_MASK") or "").strip()
    m, mz = _SEL_RE.match(sel), _ZE_RE.match(ze)
    idx = int(m.group(1)) if m else (0 if mz else None)
    if idx is not None:
        what = ("ONEAPI_DEVICE_SELECTOR=%s" % sel) if m else ("ZE_AFFINITY_MASK=%s" % ze)
        pcis = _l0_gpu_pcis()
        if pcis is None:
            return None, "%s set, Level Zero enumeration unavailable" % what
        if idx >= len(pcis) or pcis[idx] is None:
            return None, "%s names L0 device %d of %d" % (what, idx, len(pcis))
        hit = [k for k, c in cards.items() if c["pci"] == pcis[idx]]
        if hit:
            return pick(hit[0], what)
        return None, "%s -> PCI %s, no DRM card" % (what, pcis[idx])
    if len(cards) == 1:
        return pick(next(iter(cards)), "only Intel GPU")
    return None, "%d Intel GPUs visible, ONEAPI_DEVICE_SELECTOR / ZE_AFFINITY_MASK unset" % len(cards)


# ------------------------------------------------------------ GPU memory (Linux)

_CAP_SYS_ADMIN, _CAP_PERFMON = 21, 38


def _sysman_lib():
    """The Level Zero loader (carries the Sysman entry points); raises OSError when it is not loadable."""
    import ctypes

    return ctypes.CDLL("libze_loader.so.1")


def _cap_eff():
    """CapEff of this process (int), None when /proc/self/status does not give it."""
    m = re.search(r"^CapEff:\s*([0-9a-fA-F]+)", _text("/proc/self/status") or "", re.M)
    return int(m.group(1), 16) if m else None


def _one_line(exc):
    return " ".join(str(exc).split())


def _sysman_walk(res):
    """Thread body: every Sysman device of every driver as {"pci", "mods": [(location, free, size)], "err",
    "integrated": True|False|None, "class_err"} into res["devs"], or res["fail"] = the reason text. Read-only
    Level Zero calls; never writes os.environ."""
    import ctypes

    vp, pu32, u32 = ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32

    class Addr(ctypes.Structure):
        _fields_ = [(k, u32) for k in ("domain", "bus", "device", "function")]

    class Speed(ctypes.Structure):
        _fields_ = [("gen", ctypes.c_int32), ("width", ctypes.c_int32), ("maxBandwidth", ctypes.c_int64)]

    class Pci(ctypes.Structure):  # zes_pci_properties_t
        _fields_ = [("stype", u32), ("pNext", vp), ("address", Addr), ("maxSpeed", Speed),
                    ("haveBandwidthCounters", ctypes.c_uint8), ("havePacketCounters", ctypes.c_uint8),
                    ("haveReplayCounters", ctypes.c_uint8)]

    class MemProps(ctypes.Structure):  # zes_mem_properties_t (mirror of gpu_free_mem.py)
        _fields_ = [("stype", u32), ("pNext", vp), ("type", u32), ("onSubdevice", ctypes.c_uint8),
                    ("subdeviceId", u32), ("location", u32), ("physicalSize", ctypes.c_uint64),
                    ("busWidth", ctypes.c_int32), ("numChannels", ctypes.c_int32)]

    class MemState(ctypes.Structure):  # zes_mem_state_t
        _fields_ = [("stype", u32), ("pNext", vp), ("health", u32), ("free", ctypes.c_uint64),
                    ("size", ctypes.c_uint64)]

    class Rc(Exception):
        pass

    def call(lib, name, *args):
        rc = getattr(lib, name)(*args)
        if rc != 0:
            raise Rc("Sysman %s rc 0x%x" % (name, rc))

    def handles(lib, name, parent):
        n = ctypes.c_uint32(0)
        head = () if parent is None else (parent,)
        call(lib, name, *(head + (ctypes.byref(n), None)))
        if n.value == 0:
            return []
        arr = (ctypes.c_void_p * n.value)()
        call(lib, name, *(head + (ctypes.byref(n), arr)))
        return list(arr)[:n.value]

    try:
        lib = _sysman_lib()
    except Exception as exc:  # noqa: BLE001
        res["fail"] = "Level Zero loader libze_loader.so.1 not loadable (%s)" % _one_line(exc)
        return
    try:
        zesinit = getattr(lib, "zesInit", None)  # zesInit alone enumerates the Sysman devices (no zeInit)
        if zesinit is None:
            res["fail"] = "Sysman zesInit missing"
            return
        zesinit.argtypes, zesinit.restype = [u32], u32
        rc = zesinit(0)
        if rc != 0:
            res["fail"] = "Sysman zesInit rc 0x%x" % rc
            return
        for name, argtypes in (("zesDriverGet", [pu32, vp]), ("zesDeviceGet", [vp, pu32, vp]),
                               ("zesDevicePciGetProperties", [vp, vp]),
                               ("zesDeviceEnumMemoryModules", [vp, pu32, vp]),
                               ("zesMemoryGetProperties", [vp, vp]), ("zesMemoryGetState", [vp, vp])):
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = argtypes, u32
        props_fn = getattr(lib, "zesDeviceGetProperties", None)
        if props_fn is not None:
            props_fn.argtypes, props_fn.restype = [vp, vp], u32
        devs = []
        for drv in handles(lib, "zesDriverGet", None):
            for dev in handles(lib, "zesDeviceGet", vp(drv)):
                pci = None
                p = Pci()
                p.stype = 0x2  # ZES_STRUCTURE_TYPE_PCI_PROPERTIES
                if lib.zesDevicePciGetProperties(vp(dev), ctypes.byref(p)) == 0:
                    a = p.address
                    pci = "%04x:%02x:%02x.%x" % (a.domain, a.bus, a.device, a.function)
                d = {"pci": pci, "mods": [], "err": None, "integrated": None, "class_err": None}
                if props_fn is None:
                    d["class_err"] = "Sysman zesDeviceGetProperties missing"
                else:
                    # zes_device_properties_t: stype ZES at byte 0, pNext 0 at byte 8, the ze_device_properties_t
                    # `core` member EMBEDDED at byte 16 (stype ZE 0x3; no pNext chain), its flags at byte 44
                    b = ctypes.create_string_buffer(2048)
                    ctypes.c_uint32.from_buffer(b, 0).value = 0x1
                    ctypes.c_uint32.from_buffer(b, 16).value = 0x3
                    rc = props_fn(vp(dev), b)
                    if rc != 0:
                        d["class_err"] = "Sysman zesDeviceGetProperties rc 0x%x" % rc
                    else:  # ZE_DEVICE_PROPERTY_FLAG_INTEGRATED = bit 0
                        d["integrated"] = bool(ctypes.c_uint32.from_buffer(b, 44).value & 1)
                try:
                    for mem in handles(lib, "zesDeviceEnumMemoryModules", vp(dev)):
                        props, state = MemProps(), MemState()
                        call(lib, "zesMemoryGetProperties", vp(mem), ctypes.byref(props))
                        call(lib, "zesMemoryGetState", vp(mem), ctypes.byref(state))
                        d["mods"].append((int(props.location), int(state.free), int(state.size)))
                except Rc as exc:
                    d["err"] = str(exc)
                devs.append(d)
        res["devs"] = devs
    except Rc as exc:
        res["fail"] = str(exc)
    except Exception as exc:  # noqa: BLE001
        res["fail"] = "Sysman read failed: %s: %s" % (type(exc).__name__, _one_line(exc))


_TTM_PAGES_LIMIT = "/sys/module/ttm/parameters/pages_limit"
_XE_DEVICE_QUERY = 0xC0286440  # DRM_IOCTL_XE_DEVICE_QUERY
_XE_QUERY_MEM_REGIONS = 1
_XE_REGION_STRIDE = 88  # sizeof(struct drm_xe_mem_region); the regions start at byte 8 of the result
_XE_NOTE = ("excludes the BIOS stolen (dedicated) carve-out: its size is not readable without root on Linux")


def _page_size():
    return mmap.PAGESIZE


def _ioctl(fd, req, buf):
    """fcntl.ioctl, imported lazily (no fcntl on Windows); the name tests patch."""
    import fcntl

    return fcntl.ioctl(fd, req, buf)


def _xe_sysmem_used(render_path):
    """-> (used bytes|None, reason): the xe system-memory region (mem_class 0) `used` of the render node, from two
    DRM_IOCTL_XE_DEVICE_QUERY MEM_REGIONS calls (size, then data); readable by a user that can open the node.
    reason is "ok" or one `no permission:` / `counter not readable:` text."""
    import ctypes

    try:
        fd = os.open(render_path, os.O_RDWR)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EPERM):
            return None, "no permission: render node %s not openable by this user" % render_path
        if exc.errno == errno.ENOENT:
            return None, "counter not readable: render node %s not present in this environment" % render_path
        return None, "counter not readable: render node %s not openable (%s)" % (
            render_path, errno.errorcode.get(exc.errno, exc.errno))
    try:
        req = bytearray(struct.pack("<QIIQQQ", 0, _XE_QUERY_MEM_REGIONS, 0, 0, 0, 0))  # extensions, query, size, data
        _ioctl(fd, _XE_DEVICE_QUERY, req)
        size = struct.unpack_from("<I", req, 12)[0]
        if size < 8:
            return None, "counter not readable: xe memory region query returned no data"
        buf = ctypes.create_string_buffer(size)
        req = bytearray(struct.pack("<QIIQQQ", 0, _XE_QUERY_MEM_REGIONS, size, ctypes.addressof(buf), 0, 0))
        _ioctl(fd, _XE_DEVICE_QUERY, req)
    except OSError as exc:
        return None, "counter not readable: xe memory region query failed (%s)" % errno.errorcode.get(
            exc.errno, exc.errno)
    finally:
        os.close(fd)
    raw = buf.raw
    n = min(struct.unpack_from("<I", raw, 0)[0], (size - 8) // _XE_REGION_STRIDE)
    for i in range(n):  # mem_class, instance, min_page_size, total_size, used, cpu_visible_size, cpu_visible_used
        mem_class, _, _, _, used, _, _ = struct.unpack_from("<HHIQQQQ", raw, 8 + _XE_REGION_STRIDE * i)
        if mem_class == 0:
            return used, "ok"
    return None, "counter not readable: xe reports no system memory region"


def _ttm_limit():
    """-> (bytes|None, reason): the TTM `pages_limit` x page size, the GPU-accessible system-memory limit xe
    allocates under (a soft, TTM-global limit)."""
    try:
        with open(_TTM_PAGES_LIMIT, "r") as f:
            pages = int(f.read().strip())
        if pages <= 0:
            raise ValueError("value %d" % pages)
        return pages * _page_size(), "ok"
    except (OSError, ValueError) as exc:
        return None, "total unknown: TTM pages_limit not readable (%s)" % _one_line(exc)


def _sysman_dev(devs, card):
    pci = (card.get("pci") or "").lower()
    return next((d for d in devs if d["pci"] and d["pci"] == pci), None)


def _linux_read(cards, res):
    """Thread body of `_gpu_mem_linux`: the Sysman walk, then (every blocking call inside the joined thread) the TTM
    limit and, per xe integrated card, the xe sysmem region `used` of its render node into res["xe"][card]."""
    _sysman_walk(res)
    devs = res.get("devs")
    if devs is None:
        return
    xe = {}
    for card, c in cards.items():
        dev = _sysman_dev(devs, c)
        if dev is None or dev["integrated"] is not True or c.get("driver") != "xe":
            continue
        node = next((n for n in sorted(c.get("nodes") or ()) if re.match(r"^renderD\d+$", n)), None)
        if node:
            xe[card] = _xe_sysmem_used(os.path.join(_dev_root(), node))
    if xe:
        res["ttm"] = _ttm_limit()
    res["xe"] = xe


def _gpu_mem_linux(cards, timeout=5.0):
    """-> (entries|None, reason): one entry {id, name, class, pool, pci, used, total, reason} per Intel card of
    `intel_cards` (plan C-GPUMEM, C-GPUCLASS), read in a daemon thread joined for `timeout` s. The class is the
    Sysman core INTEGRATED flag and the pool follows it. discrete -> dedicated: Sysman device-module (location 1)
    used = size - free. integrated (xe) -> shared: used = the xe system-memory region used of the render node,
    total = the TTM pages_limit x page size; the entry carries `note` (the unread BIOS stolen carve-out). Class
    not reported -> unknown + reason. Never writes os.environ."""
    if not cards:
        return None, "no Intel GPU card"
    res = {}
    t = threading.Thread(target=_linux_read, args=(cards, res), daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        fail, devs = "Sysman read timed out after %g s" % timeout, None
    else:
        fail, devs = res.get("fail"), res.get("devs")
    xe, ttm = res.get("xe") or {}, res.get("ttm")
    cap = None
    out = []
    for card in sorted(cards):
        c = cards[card]
        e = {"id": card, "name": "%s %s" % (card, c.get("pci_id")), "class": "unknown", "pool": "unknown",
             "pci": c.get("pci"), "used": None, "total": None, "reason": ""}
        out.append(e)
        if devs is None:
            e["reason"] = "counter not readable: " + (fail or "Sysman gave no result")
            continue
        dev = _sysman_dev(devs, c)
        if dev is None:
            e["reason"] = "counter not readable: no Level Zero Sysman device for %s in this environment" % c.get("pci")
            continue
        if dev["integrated"] is None:
            e["reason"] = "counter not readable: GPU class not reported (%s), memory pool unknown" % (
                dev.get("class_err") or "no class information")
            continue
        if dev["integrated"]:
            e["class"], e["pool"], e["note"] = "integrated", "shared", _XE_NOTE
            if c.get("driver") != "xe":
                e["reason"] = ("counter not readable: driver %s has no memory region query this sampler reads "
                               "(xe only)" % (c.get("driver") or "unknown"))
                continue
            if card not in xe:
                e["reason"] = "counter not readable: no render node for %s in this environment" % c.get("pci")
                continue
            used, why = xe[card]
            e["total"] = ttm[0]  # the TTM limit is soft: used above it stays a reading (reason ok)
            if used is None:
                e["reason"] = why
                continue
            e["used"] = used
            e["reason"] = "ok" if ttm[0] is not None else ttm[1]
            continue
        e["class"], e["pool"] = "discrete", "dedicated"
        if dev["err"]:
            e["reason"] = "counter not readable: " + dev["err"]
            continue
        mods = dev["mods"]
        dm = [m for m in mods if m[0] == 1]
        if not dm:
            if any(m[0] == 0 for m in mods):
                e["reason"] = ("counter not readable: Sysman reports only the system memory pool (loc=system) for "
                               "this GPU; its free figure is host-wide, not this GPU's use")
            else:
                e["reason"] = "counter not readable: Sysman lists no memory module"
            continue
        free, size = sum(m[1] for m in dm), sum(m[2] for m in dm)
        if size == 0:
            e["reason"] = "total unknown: Sysman reports size 0"
            continue
        e["total"] = size
        if free > size:
            e["total"] = None
            e["reason"] = "counter not readable: Sysman reports free memory above the size"
            continue
        if free == size:
            if cap is None:
                cap = _cap_eff()
            if cap is None or not cap & ((1 << _CAP_PERFMON) | (1 << _CAP_SYS_ADMIN)):
                e["reason"] = ("no permission: Sysman reports no device memory use (free == size) to this process "
                               "(CapEff=%s, no CAP_PERFMON / CAP_SYS_ADMIN); the xe / i915 driver reports use only "
                               "to such a caller" % ("0x%x" % cap if cap is not None else "unreadable"))
                continue
        e["used"] = size - free
        e["reason"] = "ok"
    return out, "ok"


def _gpu_mem_safe(read):
    """read() -> (entries, reason); an exception gives (None, "gpu mem read failed: <exc>"): the sample never fails."""
    try:
        return read()
    except Exception as exc:  # noqa: BLE001
        return None, "gpu mem read failed: %s" % _one_line(exc)


# ------------------------------------------------------------- WSL hop

HOP_PY = ("import base64,io,os,sys,tarfile,tempfile,shutil,subprocess;"
          "b=sys.stdin.buffer.read();d=tempfile.mkdtemp();"
          "t=tarfile.open(fileobj=io.BytesIO(base64.b64decode(b)),mode='r:gz');"
          "k=dict(filter='data') if hasattr(tarfile,'data_filter') else dict();"
          "t.extractall(d,**k);t.close();os.environ['LAIATH_CAPTURE']='1';"
          "r=subprocess.run([sys.executable,os.path.join(d,'proc_snapshot.py'),'machine'],"
          "capture_output=True,text=True);"
          "sys.stdout.write(r.stdout+r.stderr);shutil.rmtree(d,ignore_errors=True)")
# Shell-neutral `python -c` body (none of " $ % ` \ ! ^ & | < >): unpack the base64 tar.gz of the skill scripts
# read from stdin into a temp dir, run `proc_snapshot.py machine`, print its output, remove the dir. The WSL hop
# and the harness' cmd-shell sample form share it.


def _wsl(root):
    if os.path.exists(os.path.join(root, "sys", "fs", "binfmt_misc", "WSLInterop")):
        return True
    rel = (_text(os.path.join(root, "sys", "kernel", "osrelease")) or "").lower()
    return "microsoft" in rel and os.path.isdir(os.path.join(root, "sys", "fs", "binfmt_misc"))


def _skill_payload():
    here = os.path.dirname(os.path.abspath(__file__))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in sorted(glob.glob(os.path.join(here, "*.py"))):
            tf.add(p, arcname=os.path.basename(p))
    return base64.b64encode(buf.getvalue())


def _wsl_host_sample(timeout=20.0):
    """-> (Windows host MACHINE-SAMPLE dict | None, why): Windows python through the WSL interop (python.exe,
    py.exe, then cmd.exe /d /c python), cwd the exe's Windows drive dir, stdin the skill payload."""
    try:
        payload = _skill_payload()
    except OSError as exc:
        return None, "payload: %s" % exc
    cands = []
    for exe in ("python.exe", "py.exe"):
        p = shutil.which(exe)
        if p:
            cands.append([p, "-c", HOP_PY])
    cmd = shutil.which("cmd.exe")
    if cmd:
        cands.append([cmd, "/d", "/c", "python", "-c", HOP_PY])
    if not cands:
        return None, "no python.exe / cmd.exe on the WSL PATH"
    why = ""
    for argv in cands:
        cwd = os.path.dirname(argv[0]) if argv[0].startswith("/mnt/") else None
        try:
            r = subprocess.run(argv, input=payload, capture_output=True, timeout=timeout, cwd=cwd,
                               env=dict(os.environ, LAIATH_LIVENESS_WSL_HOP="1"))
        except subprocess.TimeoutExpired:
            why = "%s timed out" % os.path.basename(argv[0])
            continue
        except OSError as exc:
            why = "%s: %s" % (os.path.basename(argv[0]), exc)
            continue
        text = (r.stdout or b"").decode("utf-8", "replace")
        m = re.search(r"^MACHINE-SAMPLE (\{.*\})\s*$", text, re.M)
        try:
            d = json.loads(m.group(1)) if m else None
        except ValueError:
            d = None
        if isinstance(d, dict):
            return d, ""
        tail = ((r.stderr or b"").decode("utf-8", "replace") or text).strip().splitlines()
        why = "%s rc=%s %s" % (os.path.basename(argv[0]), r.returncode, (tail[-1] if tail else "").strip()[:120])
    return None, why


def _machine_windows(t):
    rows, reason = _gpus_windows()
    host = _host_windows()
    host["cpu_name"] = _cpu_name_windows()
    out = {"t": t, "os": "windows", "host": host, "cpu": _cpu_windows(), "gpus": rows,
           "gpu_reason": reason, "npus": [], "dut": None, "dut_reason": reason}
    adapters = _win_adapters()
    if rows is not None:
        gpus, npus, dut, why = windows_split(rows, adapters)
        out.update(gpus=gpus or None, npus=npus, dut=dut, dut_reason=why,
                   gpu_reason="ok" if gpus else "no-gpu-engine")
    out["gpu_mem"], out["gpu_mem_reason"] = _gpu_mem_safe(
        lambda: _gpu_mem_windows(adapters, [r.get("id") for r in rows or []]))
    return out


def _cards_dut(drm_root):
    """(cards, dut, why): the Intel cards and the DUT of this environment; best effort, never raises."""
    try:
        cards = intel_cards(drm_root)
        dut, why = linux_dut(cards)
    except Exception as exc:  # noqa: BLE001 - the DUT is best effort, the sample never fails
        cards, dut, why = {}, None, "dut lookup failed: %s" % exc
    return cards, dut, why


_DUT_ENV_KEYS = ("ONEAPI_DEVICE_SELECTOR", "ZE_AFFINITY_MASK")


def _dut_env_guard(dut, why, procs, tree):
    """C-DUT-ENV: a DUT derived from the sampler's selector env is dropped when a sampled process with a
    readable environ carries a different (ONEAPI_DEVICE_SELECTOR, ZE_AFFINITY_MASK) pair."""
    basis = (dut or {}).get("basis") or ""
    if not any(basis.startswith(k + "=") for k in _DUT_ENV_KEYS):
        return dut, why
    mine = {k: os.environ.get(k) for k in _DUT_ENV_KEYS}
    for pid in tree:
        environ = (procs.get(pid) or {}).get("environ")
        if not isinstance(environ, list):
            continue
        case = {}
        for item in environ:
            k, sep, v = (item.decode("utf-8", "replace") if isinstance(item, bytes) else str(item)).partition("=")
            if sep and k in _DUT_ENV_KEYS:
                case[k] = v
        for k in _DUT_ENV_KEYS:
            if case.get(k) != mine[k]:
                return None, "case env %s=%s differs from the sampler's" % (k, case.get(k, "<unset>"))
    return dut, why


def _machine_linux(t, root):
    idle = _gtidle(_drm_root())
    cards, dut, why = _cards_dut(_drm_root())
    gpus = []
    for k, v in idle.items():
        card = k.split("/", 1)[0]
        gpus.append({"id": k, "idle_ms": v, "card": card, "pci": (cards.get(card) or {}).get("pci"),
                     "dut": bool(dut and dut["card"] == card), "gt_role": _gt_role(_drm_root(), k)})
    host = _host_linux(root)
    host["cpu_name"] = _cpu_name_linux(root)
    mem, mem_reason = _gpu_mem_safe(lambda: _gpu_mem_linux(cards))
    return {"t": t, "os": "linux", "host": host, "cpu": _cpu_linux(root), "gpus": gpus or None,
            "gpu_reason": "ok" if gpus else "no-gtidle", "dut": dut, "dut_reason": why,
            "gpu_mem": mem, "gpu_mem_reason": mem_reason}


def machine():
    """One K10 machine-level sample: {t, os, host, cpu, gpus, gpu_reason, dut, dut_reason, gpu_mem, gpu_mem_reason}
    (+ npus on Windows); gpu_mem = per-GPU memory used / total entries or None with gpu_mem_reason (plan C-GPUMEM).
    Inside a WSL VM: the Windows host's sample (+ via), or no reading (+ host_reason), never the VM's.
    host.cpu_name is the CPU model name (None when unreadable); on the WSL no-reading branch it is the one
    VM-side read (the VM's /proc/cpuinfo reports the same physical CPU)."""
    ps = _ps()
    t = time.time()
    if ps.PLATFORM == "windows":
        return _machine_windows(t)
    root = _proc_root()
    if _wsl(root) and os.environ.get("LAIATH_LIVENESS_WSL_HOP") != "1":  # the env guards against a second hop
        d, why = _wsl_host_sample()
        if d is not None:
            d["via"] = "wsl-interop"
            return d
        reason = "wsl-vm: windows host not reached (%s)" % why
        # cpu_name is the one VM-side read here: the VM's /proc/cpuinfo reports the same physical CPU
        return {"t": t, "os": "windows", "via": "wsl-interop",
                "host": {"uptime_s": None, "boot_id": None, "cpu_name": _cpu_name_linux("/proc")},
                "cpu": {"busy_ticks": None, "total_ticks": None, "ncpu": None, "load1": None}, "gpus": None,
                "gpu_reason": reason, "host_reason": reason, "npus": [], "dut": None, "dut_reason": reason,
                "gpu_mem": None, "gpu_mem_reason": reason}
    return _machine_linux(t, root)


# --------------------------------------------------------------------- reap

def reap_targets(procs, tag, pids):
    """Pure.  The pids a reap may signal: processes carrying LAIATH_CASE_TAG=<tag> in their environ
    (Linux) and listed (pid, start) whose start still matches (a reused pid never does).  Never this
    process or one of its ancestors; never anything else (D35)."""
    ps = _ps()
    keep = set()
    if tag is not None and ps.PLATFORM != "windows":
        marker = ("%s=%s" % (ps.TAG_VAR, tag)).encode()
        keep.update(pid for pid, p in procs.items() if p["environ"] and marker in p["environ"])
    for pid, start in pids:
        if pid in procs and str(procs[pid]["start"]) == str(start):
            keep.add(pid)
    skip, pid, hops = set(), os.getpid(), 0
    while pid in procs and pid not in skip and hops < 64:
        skip.add(pid)
        pid, hops = procs[pid]["ppid"], hops + 1
    skip.add(os.getpid())
    return sorted(keep - skip)


def _kill_pid(pid):
    """SIGKILL (Linux) / OpenProcess(PROCESS_TERMINATE) + TerminateProcess (Windows); False on failure."""
    if _ps().PLATFORM == "windows":
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        h = k32.OpenProcess(0x1, False, pid)  # PROCESS_TERMINATE
        if not h:
            return False
        ok = bool(k32.TerminateProcess(h, 1))
        k32.CloseHandle(h)
        return ok
    try:
        os.kill(pid, signal.SIGKILL)
        return True
    except OSError:
        return False


def _win_alive(pid):
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k32.OpenProcess(0x1000, False, pid)
    if not h:
        return False
    code = wintypes.DWORD()
    ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
    k32.CloseHandle(h)
    return bool(ok) and code.value == 259  # STILL_ACTIVE


def _alive(pid):
    """A pid is alive while any of its threads is not a zombie (a zombie leader keeps live threads)."""
    if _ps().PLATFORM == "windows":
        return _win_alive(pid)
    base = os.path.join(_proc_root(), str(pid))
    states = []
    try:
        tids = [t for t in os.listdir(os.path.join(base, "task")) if t.isdigit()]
    except OSError:
        tids = []
    for t in tids:
        raw = _text(os.path.join(base, "task", t, "stat"))
        if raw:
            try:
                states.append(_ps()._parse_stat_cpu(raw)[0])
            except (ValueError, IndexError):
                pass
    if not states:
        raw = _text(os.path.join(base, "stat"))
        if raw is None:
            return False
        try:
            states.append(_ps()._parse_stat_cpu(raw)[0])
        except (ValueError, IndexError):
            return False
    return any(s != "Z" for s in states)


def reap(tag, pids, wait=10.0, kill=_kill_pid):
    """Kill every target of `reap_targets`, then re-check every 0.5 s for up to `wait` seconds.
    -> {"status": "clean"|"survivors", "targets": [pid], "survivors": [pid]}.  `kill(pid)` is the seam."""
    ps = _ps()
    targets = reap_targets(ps.list_processes(), tag, pids)
    for pid in targets:
        kill(pid)
    deadline = time.time() + max(0.0, wait)
    while True:
        procs = ps.list_processes()
        left = [pid for pid in reap_targets(procs, tag, pids) if _alive(pid)]
        if not left or time.time() >= deadline:
            break
        time.sleep(0.5)
    return {"status": "survivors" if left else "clean", "targets": targets, "survivors": left}
