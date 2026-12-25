#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Live-process evidence capture: the single entry script of the live-capture skill (S-595).

    proc_snapshot.py preflight [--json]
    proc_snapshot.py launch --case-tag T --log FILE -- <cmd...>
    proc_snapshot.py hang (--tree PID | --case-tag T) --out DIR [--samples 3] [--interval 2] [--budget 90]
                          [--native] [--stdout-bundle] [--attach-timeout 20] [--win-method auto|dump|live]
                          [--server-log FILE]
    proc_snapshot.py crash --out DIR [--throw] [--budget 90] [--attach-timeout 20] -- <cmd...>
    proc_snapshot.py gpu --since EPOCH [--tree PID | --case-tag T] --out DIR [--interval 1] [--stdout-bundle]
    proc_snapshot.py sample (--tree PID | --case-tag T) [--pids PID:START,...] [--server-log P]... [--log P]...
    proc_snapshot.py reap [--case-tag T] [--pids PID:START,...] [--wait 10]
    proc_snapshot.py machine
    proc_snapshot.py probe (--tree PID | --case-tag T) [--image NAME] --at LOC [--at LOC ...] [--expr E ...]
                           [--max-hits 20] [--duration 60] --out DIR

Exit: 0 ok (or none), 3 partial / failed, 4 refused (no own target, crash-once, probe refusals), 2 usage.
The last stdout line is always
    LIVE-CAPTURE kind=<k> status=<s> dir=<DIR|-> summary=<DIR>/summary.json|- reason=<token|-> [pid=<pid>]
except sample / reap / machine (read-only liveness probes, liveness.py), whose one line is
    LIVENESS-SAMPLE <json> | LIVENESS-REAP status=clean|survivors pids=<pid,...|-> | MACHINE-SAMPLE <json>
(sample exits 3 when no process matched, reap exits 3 on survivors).  `probe` ends with
    LIVE-CAPTURE kind=probe status=ok|partial pid=<p> hits=<n> end=hit-limit|duration|target-exit|error out=<DIR>
    [reason=<token>]   (a refusal: LIVE-CAPTURE kind=probe status=refused reason=<r> [marker=<path>])

Only processes carrying the case tag (or the descendants of the tree / tag pidfile roots) are ever
selected; there is no --pid option.  Platform bodies live in capture_linux / capture_windows /
gpu_dump (imported lazily).  Stdlib only.
"""
import argparse
import datetime
import glob
import importlib
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import stacks

PROC_ROOT = "/proc"
PLATFORM = "windows" if os.name == "nt" else "linux"
SCHEMA = "laiath.live-capture/v1"
SKIP_IMAGES = {"bash", "sh", "dash", "cmd", "conhost", "timeout", "ssh", "docker", "sleep"}
MAX_TARGETS = 6
TAG_VAR = "LAIATH_CASE_TAG"
_TAG_RE = re.compile(r"[A-Za-z0-9._-]+")
_PY_RE = re.compile(r"python(\d+(\.\d+)*)?(\.exe)?")


def _proc_root():
    return os.environ.get("LAIATH_PROC_ROOT") or PROC_ROOT


# --------------------------------------------------------- process listing

def _read_bytes(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def _parse_stat(text):
    """-> (state, ppid, start) from /proc/<pid>/stat (comm may hold spaces and parens)."""
    tail = text.rsplit(")", 1)[-1].split()
    return tail[0], int(tail[1]), int(tail[19])


def _parse_stat_cpu(text):
    """-> (state, utime, stime) in clock ticks from /proc/<pid>/stat (fields 3, 14, 15)."""
    tail = text.rsplit(")", 1)[-1].split()
    return tail[0], int(tail[11]), int(tail[12])


def list_processes_linux(root=None):
    """{pid: {pid, ppid, start, image, cmdline, exe, environ}}; unreadable entries are skipped."""
    root = root or _proc_root()
    procs = {}
    try:
        names = os.listdir(root)
    except OSError:
        return procs
    for name in names:
        if not name.isdigit():
            continue
        base = os.path.join(root, name)
        raw = _read_bytes(os.path.join(base, "stat"))
        if raw is None:
            continue
        try:
            _, ppid, start = _parse_stat(raw.decode("utf-8", "replace"))
        except (ValueError, IndexError):
            continue
        cmd = _read_bytes(os.path.join(base, "cmdline"))
        cmdline = [a.decode("utf-8", "replace") for a in (cmd or b"").split(b"\0") if a]
        comm = (_read_bytes(os.path.join(base, "comm")) or b"").decode("utf-8", "replace").strip()
        image = comm or (os.path.basename(cmdline[0]) if cmdline else "")
        try:
            exe = os.readlink(os.path.join(base, "exe"))
        except OSError:
            exe = ""
        env = _read_bytes(os.path.join(base, "environ"))
        procs[int(name)] = {"pid": int(name), "ppid": ppid, "start": start, "image": image,
                            "cmdline": cmdline, "exe": exe,
                            "environ": None if env is None else [e for e in env.split(b"\0") if e]}
    return procs


def list_processes_windows():
    """Toolhelp32 snapshot via ctypes; start = GetProcessTimes creation FILETIME (None if unreadable)."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long),
                    ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]

    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                               ctypes.POINTER(wintypes.DWORD)]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]

    snap = k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if snap in (None, ctypes.c_void_p(-1).value):
        return {}
    procs = {}
    try:
        pe = PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = k32.Process32FirstW(snap, ctypes.byref(pe))
        while ok:
            pid = pe.th32ProcessID
            start, exe = None, ""
            h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if h:
                ft = [wintypes.FILETIME() for _ in range(4)]
                if k32.GetProcessTimes(h, *[ctypes.byref(x) for x in ft]):
                    start = (ft[0].dwHighDateTime << 32) | ft[0].dwLowDateTime
                buf = ctypes.create_unicode_buffer(1024)
                size = wintypes.DWORD(len(buf))
                if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                    exe = buf.value
                k32.CloseHandle(h)
            procs[pid] = {"pid": pid, "ppid": pe.th32ParentProcessID, "start": start,
                          "image": pe.szExeFile, "cmdline": [], "exe": exe, "environ": None}
            ok = k32.Process32NextW(snap, ctypes.byref(pe))
    finally:
        k32.CloseHandle(snap)
    return procs


def list_processes():
    return list_processes_windows() if PLATFORM == "windows" else list_processes_linux()


# ---------------------------------------------------------------- selection

def _name(p):
    n = p["image"].lower()
    return n[:-4] if n.endswith(".exe") else n


def _is_python(p):
    cands = [p["image"].lower()]
    if p["cmdline"]:
        cands.append(os.path.basename(p["cmdline"][0]).lower())
    return any(_PY_RE.fullmatch(c) for c in cands)


def _is_leader(p):
    """The harness `_leader` python (validation_status.py _leader ...) is skipped like a shell."""
    c = p["cmdline"]
    return _is_python(p) and any(a.endswith("validation_status.py") and c[i + 1] == "_leader"
                                 for i, a in enumerate(c[:-1]))


def _skipped(p):
    return _name(p) in SKIP_IMAGES or _is_leader(p)


def tree_pids(procs, roots):
    """Roots plus their live descendants (child start >= parent start, so a reused parent pid never
    adopts a foreign process), breadth first, no shell / wrapper filter.  Roots must be keys of procs."""
    kids = {}
    for pid, p in procs.items():
        kids.setdefault(p["ppid"], []).append(pid)
    reached, queue = [], list(roots)
    while queue:
        pid = queue.pop(0)
        if pid in reached:
            continue
        reached.append(pid)
        pstart = procs[pid]["start"]
        for c in kids.get(pid, []):
            cstart = procs[c]["start"]
            if pstart is not None and cstart is not None and cstart >= pstart:
                queue.append(c)
    return reached


def select_targets(procs, tree=None, tag=None, pidfile_pids=(), windows=False, self_pid=None):
    """-> ([Target], targets_missed).  Roots: the tree pid, or tagged processes (/proc environ) plus
    the pidfile pids.  Selected = roots and live descendants whose start time >= their parent's
    (a reused parent pid never adopts a foreign process), minus shells / wrappers / `_leader`."""
    self_pid = os.getpid() if self_pid is None else self_pid
    roots = []
    if tree is not None:
        if tree in procs:
            roots.append(tree)
    else:
        marker = ("%s=%s" % (TAG_VAR, tag)).encode()
        for pid, p in procs.items():
            if not windows and p["environ"] and marker in p["environ"]:
                roots.append(pid)
        for pid in pidfile_pids:
            if pid in procs and pid not in roots:
                roots.append(pid)
    reached = tree_pids(procs, roots)
    eligible = [procs[pid] for pid in reached if pid != self_pid and not _skipped(procs[pid])]
    eligible.sort(key=lambda p: (0 if p["image"].lower().startswith("laiath") else 1, p["pid"]))
    chosen, extra = eligible[:MAX_TARGETS], eligible[MAX_TARGETS:]
    missed = [{"pid": p["pid"], "image": p["image"], "reason": "cap"} for p in extra]
    if windows and roots:
        rstarts = [procs[r]["start"] for r in roots if procs[r]["start"] is not None]
        images = {c["image"].lower() for c in chosen}
        for pid, p in procs.items():
            if (pid in reached or p["ppid"] in procs or p["start"] is None or not rstarts
                    or p["start"] < min(rstarts) or _skipped(p)):
                continue
            if p["image"].lower().startswith("laiath") or p["image"].lower() in images:
                missed.append({"pid": pid, "image": p["image"], "reason": "orphan-parent-gone"})
    targets = [stacks.Target(pid=p["pid"], image=p["image"], cmdline=p["cmdline"],
                             is_python=_is_python(p), exe=p["exe"]) for p in chosen]
    return targets, missed


def _state_dir():
    """Dir of the pidfiles and probe-died markers: env LAIATH_CASE_PID_DIR, else `<checkout>/.laiath/tmp/run`
    when this file sits in a checkout, else the OS temp dir (a copy of the skill outside a checkout)."""
    d = os.environ.get("LAIATH_CASE_PID_DIR")
    if not d:
        root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
        d = tempfile.gettempdir()
        if os.path.isdir(os.path.join(root, ".laiath")):
            d = os.path.join(root, ".laiath", "tmp", "run")
    os.makedirs(d, exist_ok=True)
    return d


def pidfile_path(tag):
    if not _TAG_RE.fullmatch(tag or ""):
        return None
    return os.path.join(_state_dir(), "laiath-case-%s.pid" % tag)


def read_pidfile(tag, procs=None, windows=False):
    """Pids recorded by `launch` for `tag` (live ones only; Linux drops a pid that started after the file)."""
    path = pidfile_path(tag)
    if not path or not os.path.isfile(path):
        return []
    pids = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            parts = line.split()
            native = [x for x in parts if x.isdigit()]
            if parts and parts[-1].isdigit():
                pids.append(int(parts[-1]))
            elif native:
                pids.append(int(native[0]))
    if not windows and procs:
        btime = _boot_time()
        if btime is not None:
            written = os.path.getmtime(path)
            pids = [p for p in pids if p not in procs or btime + procs[p]["start"] / 100.0 <= written + 2]
    return pids


def _boot_time():
    text = (_read_bytes(os.path.join(_proc_root(), "stat")) or b"").decode("utf-8", "replace")
    m = re.search(r"^btime (\d+)", text, re.M)
    return int(m.group(1)) if m else None


def resolve_targets(args):
    procs = list_processes()
    windows = PLATFORM == "windows"
    pids = []
    if args.case_tag is not None:
        pids = read_pidfile(args.case_tag, procs, windows)
    return select_targets(procs, args.tree, args.case_tag, pids, windows)


# ------------------------------------------------------------------ output

def _emit(st, kind, status, dir_="-", reason="-", pid=None):
    summary = "-" if dir_ == "-" else "%s/summary.json" % dir_
    line = "LIVE-CAPTURE kind=%s status=%s dir=%s summary=%s reason=%s" % (kind, status, dir_, summary, reason)
    if pid is not None:
        line += " pid=%s" % pid
    sys.stdout.flush()
    print(line)
    sys.stdout.flush()
    st["emitted"] = True


def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _list_artifacts(out):
    names = []
    for base, _, files in os.walk(out):
        for f in files:
            names.append(os.path.relpath(os.path.join(base, f), out).replace(os.sep, "/"))
    return sorted(set(names) | {"summary.json", "summary.md"})


def _summary_md(s):
    lines = ["# live-capture %s: %s (%s)" % (s["kind"], s.get("status", "?"), s.get("reason", "-")), ""]
    for t in s.get("targets") or []:
        lines.append("## pid %s %s method=%s attach=%s %s" % (
            t.get("pid"), t.get("image"), t.get("method"), t.get("attach"), t.get("attach_reason", "-")))
        for g in t.get("groups") or []:
            lines.append("- x%d [%s] %s" % (g["count"], g["class"], " <- ".join(g["top"][:8]) or "(no frames)"))
        lines.append("")
    for m in s.get("targets_missed") or []:
        lines.append("missed: pid %s %s (%s)" % (m["pid"], m["image"], m["reason"]))
    return "\n".join(lines) + "\n"


def write_summary(out, kind, started, status, reason, preflight=None, targets=None, missed=None, gpu=None,
                  extra=None):
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "summary.json")
    s = {}
    if gpu is not None and os.path.isfile(path):  # gpu merges into the hang summary
        with open(path, "r", encoding="utf-8") as f:
            s = json.load(f)
    merged = bool(s)
    s.setdefault("schema", SCHEMA)
    s.setdefault("kind", kind)
    s.setdefault("platform", PLATFORM)
    s.setdefault("started", started)
    if not merged:
        s.update({"status": status, "reason": reason})
    if preflight is not None:
        s["preflight"] = preflight
    if targets is not None:
        s["targets"] = targets
    s.setdefault("targets", [])
    if missed is not None:
        s["targets_missed"] = missed
    s.setdefault("targets_missed", [])
    if gpu is not None:
        s["gpu"] = gpu
    s.setdefault("gpu", None)
    if extra:
        s.update(extra)
    s["artifacts"] = _list_artifacts(out)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2, default=_json_default)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(_summary_md(s))
    return s


def _json_default(o):
    if isinstance(o, (bytes, bytearray)):
        return "<%d bytes>" % len(o)
    return str(o)


SERVER_LOG_TAIL_BYTES = 65536


def _server_log_tail(args, out):
    """`--server-log PATH`: copy its last 64 KiB to <out>/server-log-tail.txt (plan C4); missing file = skip."""
    path = getattr(args, "server_log", None)
    if not path:
        return
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - SERVER_LOG_TAIL_BYTES))
            data = f.read()
    except OSError:
        return
    try:
        with open(os.path.join(out, "server-log-tail.txt"), "wb") as f:
            f.write(data)
    except OSError:
        return


def _bundle(args, out):
    if getattr(args, "stdout_bundle", False) and os.path.isdir(out):
        stacks.write_bundle(out, sys.stdout)


def _mod(name):
    return importlib.import_module(name)


def _platform_mod():
    return _mod("capture_windows" if PLATFORM == "windows" else "capture_linux")


# ------------------------------------------------------------ auto-install

INSTALL_CAP_DEFAULT = 300.0


def _clock():
    return time.monotonic()


def _install_cap():
    """`LAIATH_DBG_INSTALL_CAP` seconds (default 300; unparsable or negative -> default)."""
    try:
        v = float(os.environ.get("LAIATH_DBG_INSTALL_CAP", ""))
    except ValueError:
        return INSTALL_CAP_DEFAULT
    return v if v >= 0 else INSTALL_CAP_DEFAULT


def _capture_cap(args):
    """Install cap on the hang / crash paths: leaves attach_timeout + 10 s of `--budget` for the capture."""
    return max(0.0, min(_install_cap(), args.budget - args.attach_timeout - 10))


def _autoinstall(cap_s):
    """Run `autoinstall.ensure(cap_s)`, print one `AUTOINSTALL` line per tool that was not already
    present, return the result dict (with `elapsed_s` measured here).  Never raises: an installer
    fault must not fail a capture."""
    t0 = _clock()
    try:
        import autoinstall
        res = autoinstall.ensure(cap_s)
    except Exception as e:  # noqa: BLE001 - the installer must never fail the capture
        res = {"enabled": True, "error": "%s: %s" % (type(e).__name__, e), "tools": {}}
    res["elapsed_s"] = round(_clock() - t0, 3)
    for tool, r in (res.get("tools") or {}).items():
        if r.get("result") == "present":
            continue
        print("AUTOINSTALL tool=%s result=%s reason=%s secs=%.1f"
              % (tool, r.get("result", "-"), r.get("reason", "-"), float(r.get("secs") or 0.0)))
    sys.stdout.flush()
    return res


# ---------------------------------------------------------------- commands

def cmd_preflight(args, st):
    ai = _autoinstall(_install_cap())
    pf = _platform_mod().preflight()
    pf["autoinstall"] = ai
    if args.json:
        print(json.dumps(pf, indent=2, default=_json_default))
    else:
        for k, v in pf.items():
            print("%s: %s" % (k, v))
    ok = pf.get("status") == "ok"
    _emit(st, "preflight", "ok" if ok else "partial", reason="-" if ok else (pf.get("reason") or "-"))
    return 0 if ok else 3


def cmd_launch(args, st):
    pidfile = pidfile_path(args.case_tag)
    env = dict(os.environ)
    env[TAG_VAR] = args.case_tag
    kw = {"stdin": subprocess.DEVNULL, "stderr": subprocess.STDOUT, "env": env}
    if PLATFORM == "windows":
        kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
    else:
        kw["start_new_session"] = True
    try:
        with open(args.log, "ab") as log:
            proc = subprocess.Popen(args.cmd, stdout=log, **kw)
    except OSError as e:
        print("launch failed: %s" % e, file=sys.stderr)
        _emit(st, "launch", "failed", reason="launch-error")
        return 3
    with open(pidfile, "a", encoding="utf-8") as f:
        f.write("%d %s\n" % (proc.pid, proc.pid if PLATFORM == "windows" else "-"))
    _emit(st, "launch", "ok", pid=proc.pid)
    return 0


PREFLIGHT_WHY = ("no-cap-sys-ptrace", "no-new-privs", "no-tool")


def _attach_failed_token(pf, ai, results):
    """C-REASON: `attach-failed/<why>[:<prov>]`, no spaces. <why> = the preflight reason when it names the
    missing privilege/tool, else the first failed target's attach_reason; <prov> (only after a preflight
    reason) = the cap-copies provisioning reason, else the first failed tool's reason, else omitted."""
    pre = pf.get("reason")
    if pre in PREFLIGHT_WHY:
        why = pre
    else:
        why = next((r.get("attach_reason") for r in results
                    if r.get("attach") != "ok" and r.get("attach_reason") not in (None, "", "-")), None)
    if not why:
        return "attach-failed"
    tok = "attach-failed/%s" % why
    if why in PREFLIGHT_WHY:
        tools = (ai or {}).get("tools") or {}
        entry = tools.get("cap-copies")
        prov = (entry or {}).get("reason") if entry is not None else next(
            (t.get("reason") for t in tools.values() if t.get("result") == "failed"), None)
        if prov and prov != "-":
            tok += ":%s" % prov
    return re.sub(r"\s+", "_", tok)


def cmd_hang(args, st):
    out = args.out
    os.makedirs(out, exist_ok=True)
    started = _now()
    targets, missed = resolve_targets(args)  # before preflight: a refusal returns at once
    if not targets:
        write_summary(out, "hang", started, "refused", "no-own-target", missed=missed)
        _server_log_tail(args, out)
        _bundle(args, out)
        _emit(st, "hang", "refused", out, "no-own-target")
        return 4
    mod = _platform_mod()
    ai = _autoinstall(_capture_cap(args))
    budget = max(1, args.budget - int(ai["elapsed_s"]))  # the whole capture stays inside --budget
    pf = mod.preflight()
    pf["autoinstall"] = ai
    if PLATFORM == "windows":
        results = mod.hang(targets, out, args.samples, args.interval, budget, args.native,
                           attach_timeout=args.attach_timeout, win_method=args.win_method)
    else:
        results = mod.hang(targets, out, args.samples, args.interval, budget, args.native,
                           attach_timeout=args.attach_timeout, pf=pf)
    missed = list(missed) + [{"pid": r["pid"], "image": r.get("image", ""), "reason": "gone"}
                             for r in results if r.get("attach_reason") == "gone"]
    if any(r.get("attach") != "ok" for r in results):
        status, reason, rc = "partial", _attach_failed_token(pf, ai, results), 3
    elif any(r.get("budget_hit") for r in results):
        status, reason, rc = "partial", "budget", 3
    else:
        status, reason, rc = "ok", "-", 0
    write_summary(out, "hang", started, status, reason, preflight=pf, targets=results, missed=missed)
    _server_log_tail(args, out)
    _bundle(args, out)
    _emit(st, "hang", status, out, reason)
    return rc


def cmd_crash(args, st):
    out = args.out
    os.makedirs(out, exist_ok=True)
    started = _now()
    marker = os.path.join(out, "crash.started")
    try:
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        _emit(st, "crash", "refused", out, "crash-once")
        return 4
    os.close(fd)
    mod = _platform_mod()
    ai = _autoinstall(_capture_cap(args))
    budget = max(1, args.budget - int(ai["elapsed_s"]))
    pf = mod.preflight()
    pf["autoinstall"] = ai
    if PLATFORM == "windows":
        res = mod.crash(args.cmd, out, throw=args.throw, attach_timeout=args.attach_timeout,
                        budget=budget)
    else:
        res = mod.crash(args.cmd, out, attach_timeout=args.attach_timeout, budget=budget)
    status, reason = res.get("status", "failed"), res.get("reason") or "-"
    write_summary(out, "crash", started, status, reason, preflight=pf, targets=res.get("targets", []),
                  extra={"crash": {k: v for k, v in res.items() if k != "targets"}})
    _emit(st, "crash", status, out, reason)
    return 0 if status in ("ok", "none") else 3


def _summary_pids(path):
    """`targets[].pid` of an existing `summary.json` (a hang capture of the same dir); [] when unreadable."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            targets = json.load(f).get("targets") or []
        return [int(t["pid"]) for t in targets if isinstance(t, dict) and t.get("pid") is not None]
    except (OSError, ValueError, TypeError, AttributeError):
        return []


def cmd_gpu(args, st):
    out = args.out
    os.makedirs(out, exist_ok=True)
    started = _now()
    pids = []
    if args.tree is not None or args.case_tag is not None:  # a dead server is no refusal here
        pids = [t.pid for t in resolve_targets(args)[0]]
        if not pids:  # a dead server: the pids the hang capture of this dir already recorded (D19 join)
            pids = _summary_pids(os.path.join(out, "summary.json"))
    gpu_dump = _mod("gpu_dump")
    if PLATFORM == "windows":
        res = gpu_dump.collect_windows(args.since, out, host_capture_dir=out)
    else:
        host = None
        sp = os.path.join(out, "summary.json")
        if os.path.isfile(sp):
            with open(sp, "r", encoding="utf-8") as f:
                host = json.load(f)
        res = gpu_dump.collect(args.since, pids, out, host, interval=args.interval)
        xe_fn = getattr(gpu_dump, "collect_xe_journal", None)
        xe = xe_fn(args.since, pids, out, [os.environ["ZE_FAULT_TRACE_OUT"]] if os.environ.get("ZE_FAULT_TRACE_OUT") else None,
                    host_trace=os.environ.get("LAIATH_TRACE_FILE")) if xe_fn else None
        if xe:
            res["xe_fault"] = xe
    with open(os.path.join(out, "gpu.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=_json_default)
    raw, reason = res.get("status"), res.get("reason") or "-"
    if raw == "ok":
        status, rc = "ok", 0
    elif raw == "gpu-spin":
        status, reason, rc = "ok", "gpu-spin", 0
    elif raw == "none":
        status, rc = "none", 0
    elif raw == "blocking-old-dump":
        status, reason, rc = "partial", "blocking-old-dump", 3
    elif raw == "partial":
        status, rc = "partial", 3
    else:
        status, rc = "failed", 3
    write_summary(out, "gpu", started, status, reason, gpu=res)
    _bundle(args, out)
    _emit(st, "gpu", status, out, reason)
    return rc


# ----------------------------------------------------- liveness (read-only)

def _pid_start(text):
    """argparse type for one PID:START item list `PID:START,PID:START` -> [(pid, start_str)]."""
    out = []
    for item in text.split(","):
        pid, sep, start = item.partition(":")
        if not (item and sep and pid.isdigit() and start):
            raise argparse.ArgumentTypeError("--pids wants PID:START[,PID:START...], got %r" % text)
        out.append((int(pid), start))
    return out


def _line(st, text):
    sys.stdout.flush()
    print(text)
    sys.stdout.flush()
    st["emitted"] = True


def cmd_sample(args, st):
    """One liveness sample of a case tree: LIVENESS-SAMPLE <json>; exit 3 when no process matched."""
    roots = [] if args.tree is None else [args.tree]
    logs = list(args.server_log or []) + list(args.log or [])
    res = _mod("liveness").sample(roots, args.pids or [], args.case_tag, logs)
    _line(st, "LIVENESS-SAMPLE " + json.dumps(res, sort_keys=True))
    return 0 if res["procs"] else 3


def cmd_reap(args, st):
    """Force-end the tagged / start-matching listed processes (liveness.reap) and verify they are gone."""
    res = _mod("liveness").reap(args.case_tag, args.pids or [], args.wait)
    survivors = ",".join(str(p) for p in res["survivors"]) or "-"
    _line(st, "LIVENESS-REAP status=%s pids=%s" % (res["status"], survivors))
    return 0 if res["status"] == "clean" else 3


def cmd_machine(args, st):
    """One machine-level (CPU / GPU) sample: MACHINE-SAMPLE <json>."""
    _line(st, "MACHINE-SAMPLE " + json.dumps(_mod("liveness").machine(), sort_keys=True))
    return 0


# ------------------------------------------------------------------- probe

PROBE_MAX_HITS = 20   # each hit stops one thread for one print: 20 shows reach and the thread set, little timing disturbance
PROBE_DURATION = 60   # below the 90 s LAIATH_CAPTURE_BUDGET of one live capture (live_capture SKILL.md, Driver deadline)
PROBE_DRAIN_S = 10.0  # detach + quit of a stopped debugger take seconds; longer = a stuck debugger (left alone, never ended)
_HIT_RE = re.compile(r"^PROBE-HIT loc=(\S+) tid=(\d+) vals=(.*)$")
_BT_END = "PROBE-BT-END"
_EOF = object()


def _probe_line(st, fields):
    """One `LIVE-CAPTURE kind=probe k=v ...` line (the probe keys differ from `_emit`'s)."""
    _line(st, "LIVE-CAPTURE kind=probe " + " ".join("%s=%s" % (k, v) for k, v in fields))


def _probe_refuse(st, out, started, reason, marker=None):
    write_summary(out, "probe", started, "refused", reason, extra={"marker": marker} if marker else None)
    fields = [("status", "refused"), ("reason", reason)]
    if marker:
        fields.append(("marker", marker))
    _probe_line(st, fields)
    return 4


def _own_pids(procs):
    """Pids of processes this caller started: the tree of the caller's parent and of every laiath case root
    (a process whose environ carries TAG_VAR=, or a live pid of a `laiath-case-*.pid` file)."""
    roots = []
    if os.getppid() in procs:
        roots.append(os.getppid())
    marker = (TAG_VAR + "=").encode()
    for pid, p in procs.items():
        if p["environ"] and any(e.startswith(marker) for e in p["environ"]):
            roots.append(pid)
    prefix, windows = "laiath-case-", PLATFORM == "windows"
    for path in glob.glob(os.path.join(glob.escape(_state_dir()), prefix + "*.pid")):
        tag = os.path.basename(path)[len(prefix):-len(".pid")]
        roots.extend(pid for pid in read_pidfile(tag, procs, windows) if pid in procs)
    return set(tree_pids(procs, list(dict.fromkeys(roots))))


def _alive(pid, start):
    p = list_processes().get(pid)
    return p is not None and p["start"] == start


def _probe_run(proc, interrupt, finish, max_hits, duration, hits_path, *, moments=None, on_hit=None):
    """The shared session loop -> (hits, end, outlived, error).  end: hit-limit | duration | error | eof.
    Reads the `PROBE-HIT loc= tid= vals=` lines of the debugger until max-hits or duration, then
    interrupt(proc), finish(proc) and a bounded drain.  A debugger still alive after the drain is recorded
    as outlived and left alone.
    moments (a list, `probe --bt-all`): the text from each PROBE-HIT line to its PROBE-BT-END line is appended
    as {"loc", "lines"}; at the hit limit the loop reads on to the BT-END of the last hit (or the duration)
    before the interrupt.  on_hit(n) runs when the n-th hit line is read (the debugger still holds the target).
    A block without BT-END (cut by the duration or an error) is kept as read, so its file has no END line."""
    q = queue.Queue()

    def reader():
        try:
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                q.put(line)
        except Exception as e:  # noqa: BLE001 - surfaced to the loop below
            q.put(e)
            return
        q.put(_EOF)

    threading.Thread(target=reader, daemon=True).start()
    t0 = _clock()
    hits, end, error = 0, None, None
    cur = None  # {loc, lines} of the moment block being read (moments mode)
    try:
        with open(hits_path, "w", encoding="utf-8") as hf:
            while end is None:
                left = t0 + duration - _clock()
                if left <= 0:
                    end = "duration"
                    break
                try:
                    item = q.get(timeout=min(left, 0.25))
                except queue.Empty:
                    continue
                if item is _EOF:
                    end = "eof"
                    break
                if isinstance(item, BaseException):
                    raise item
                if isinstance(item, (bytes, bytearray)):
                    item = item.decode("utf-8", "replace")
                m = _HIT_RE.match(item.strip())
                if moments is not None and not m and cur is not None:
                    cur["lines"].append(item.strip())
                    if item.strip() == _BT_END:  # the END line stays in the file: it proves the block is whole
                        moments.append(cur)
                        cur = None
                        if hits >= max_hits:
                            end = "hit-limit"
                    continue
                if not m:
                    continue
                if moments is not None:
                    if cur is not None:  # a hit began before the previous block ended: keep that block as it is
                        moments.append(cur)
                    cur = {"loc": m.group(1), "lines": [item.strip()]}
                try:
                    vals = json.loads(m.group(3))
                except ValueError:
                    vals = m.group(3)
                hf.write(json.dumps({"t": round(_clock() - t0, 3), "loc": m.group(1), "tid": int(m.group(2)),
                                     "vals": vals}) + "\n")
                hf.flush()
                hits += 1
                if on_hit is not None:
                    try:
                        on_hit(hits)
                    except Exception:  # noqa: BLE001 - the extra /proc record never ends the probe
                        pass
                if hits >= max_hits and moments is None:
                    end = "hit-limit"
    except Exception as e:  # noqa: BLE001 - the debugger is still ended and the target resumed by the caller
        end, error = "error", "%s: %s" % (type(e).__name__, e)
    if moments is not None and cur is not None:
        moments.append(cur)
    steps = ([interrupt] if end in ("duration", "hit-limit", "error") else []) + [finish]
    for step in steps:
        try:
            step(proc)
        except Exception as e:  # noqa: BLE001 - e.g. the debugger already ended
            error = error or "%s: %s" % (type(e).__name__, e)
    outlived = False
    try:
        proc.wait(timeout=PROBE_DRAIN_S)
    except subprocess.TimeoutExpired:
        outlived = True
    except Exception:  # noqa: BLE001
        pass
    return hits, end, outlived, error


def _write_moments(out, moments, proc_files):
    """`<out>/moment-<n>.txt` per moment block -> the summary list [{n, loc, threads, file[, proc_state]}];
    threads = the count the existing stack parser finds (stacks.parse_cdb on Windows, parse_gdb otherwise)."""
    parse = stacks.parse_cdb if PLATFORM == "windows" else stacks.parse_gdb
    rows = []
    for n, m in enumerate(moments, 1):
        name = "moment-%d.txt" % n
        text = "\n".join(m["lines"]) + "\n"
        with open(os.path.join(out, name), "w", encoding="utf-8") as f:
            f.write(text)
        row = {"n": n, "loc": m["loc"], "threads": len(parse(text)), "file": name}
        if n in proc_files:
            row["proc_state"] = proc_files[n]
        rows.append(row)
    return rows


def cmd_probe(args, st):
    """Report whether a running own process reaches the given locations (gdb dprintf / cdb print-and-go)
    for at most --max-hits hits or --duration seconds, then detach; the target keeps running."""
    out = args.out
    os.makedirs(out, exist_ok=True)
    started = _now()
    locs, exprs = list(args.at), list(args.expr or [])
    if any(a.startswith("*") for a in locs):
        return _probe_refuse(st, out, started, "raw-address")
    key = args.case_tag if args.case_tag is not None else str(args.tree)
    marker = os.path.join(_state_dir(), "probe-died-%s.json" % key)
    if os.path.isfile(marker):
        return _probe_refuse(st, out, started, "probe-died-before", marker)
    targets, missed = resolve_targets(args)
    if args.image:
        want = args.image.lower()
        want = want[:-4] if want.endswith(".exe") else want
        targets = [t for t in targets
                   if (t.image.lower()[:-4] if t.image.lower().endswith(".exe") else t.image.lower()) == want]
    if not targets:
        return _probe_refuse(st, out, started, "no-own-target")
    procs = list_processes()
    if args.tree is not None and args.tree not in _own_pids(procs):
        return _probe_refuse(st, out, started, "not-own-process")
    if len(targets) > 1:
        return _probe_refuse(st, out, started, "ambiguous-target")
    t = targets[0]
    start0 = (procs.get(t.pid) or {}).get("start")
    mod = _platform_mod()
    ctx = {"root": _proc_root(), "out": out, "image": t.image}
    hits, end, outlived, error, not_started, resumed = 0, "error", False, None, None, False
    moments = [] if args.bt_all else None
    proc_files = {}
    state_fn = getattr(mod, "moment_proc_state", None)

    def on_hit(n):  # RT-R6-10: the OS state of the held target at the hit (Linux backend only)
        if state_fn is not None:
            dest = os.path.join(out, "moment-%d.proc.txt" % n)
            state_fn(ctx, t.pid, dest)
            proc_files[n] = os.path.basename(dest)

    try:
        try:
            kw = {"bt_all": True} if moments is not None else {}  # only when set: older backends take 4 args
            proc, interrupt, finish = mod.probe_session(ctx, t.pid, locs, exprs, **kw)
        except FileNotFoundError:
            not_started, end = "no-debugger", "not-started"
        except ValueError:  # the backend refuses an unprintable LOC / expression before a debugger starts
            not_started, end = "bad-location", "not-started"
        else:
            hits, end, outlived, error = _probe_run(proc, interrupt, finish, args.max_hits, args.duration,
                                                    os.path.join(out, "hits.jsonl"), moments=moments,
                                                    on_hit=on_hit if moments is not None else None)
    except Exception as e:  # noqa: BLE001 - the resume below still runs
        error = "%s: %s" % (type(e).__name__, e)
        traceback.print_exc(file=sys.stderr)
    finally:
        resume = getattr(mod, "probe_resume", None)
        if resume is not None and not not_started:
            try:
                resume(ctx, t.pid)
                resumed = True
            except Exception:  # noqa: BLE001
                traceback.print_exc(file=sys.stderr)
    if not_started == "bad-location":
        return _probe_refuse(st, out, started, "bad-location")
    gone = not not_started and not _alive(t.pid, start0)
    if gone:
        end = "target-exit"
        try:
            with open(marker, "w", encoding="utf-8") as f:
                json.dump({"key": key, "pid": t.pid, "image": t.image, "at": _now(), "hits": hits}, f)
        except OSError:
            pass
    elif end == "eof":
        end = "error"
    if not_started:
        status, reason, rc = "partial", not_started, 3
    elif outlived:
        status, reason, rc = "partial", "debugger-outlived", 3
    elif end == "error":
        status, reason, rc = "partial", "session-error", 3
    else:
        status, reason, rc = "ok", "-", 0
    extra = {"pid": t.pid, "locs": locs, "exprs": exprs, "max_hits": args.max_hits,
             "duration": args.duration, "hits": hits, "end": end, "detached": not outlived,
             "resumed": resumed, "debugger_outlived": outlived, "error": error}
    if moments is not None:
        extra["moments"] = _write_moments(out, moments, proc_files)
    write_summary(out, "probe", started, status, reason,
                  targets=[{"pid": t.pid, "image": t.image, "method": "probe"}], missed=missed, extra=extra)
    fields = [("status", status), ("pid", t.pid), ("hits", hits), ("end", end), ("out", out)]
    if reason != "-":
        fields.append(("reason", reason))
    _probe_line(st, fields)
    return rc


# --------------------------------------------------------------------- CLI

class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        print("%s: error: %s" % (self.prog, message), file=sys.stderr)
        print("LIVE-CAPTURE kind=usage status=failed dir=- summary=- reason=usage")
        sys.stdout.flush()
        sys.exit(2)


def build_parser():
    p = _Parser(prog="proc_snapshot.py", description="Live-process evidence capture")
    sub = p.add_subparsers(dest="command", required=True, parser_class=_Parser)
    sp = sub.add_parser("preflight")
    sp.add_argument("--json", action="store_true")
    sp = sub.add_parser("launch")
    sp.add_argument("--case-tag", required=True)
    sp.add_argument("--log", required=True)
    sp = sub.add_parser("hang")
    grp = sp.add_mutually_exclusive_group(required=True)
    grp.add_argument("--tree", type=int)
    grp.add_argument("--case-tag")
    sp.add_argument("--out", required=True)
    sp.add_argument("--samples", type=int, default=3)
    sp.add_argument("--interval", type=float, default=2)
    sp.add_argument("--budget", type=int, default=90)
    sp.add_argument("--native", action="store_true")
    sp.add_argument("--stdout-bundle", action="store_true")
    sp.add_argument("--attach-timeout", type=float, default=20)
    sp.add_argument("--win-method", choices=("auto", "dump", "live"), default="auto")
    sp.add_argument("--server-log")
    sp = sub.add_parser("crash")
    sp.add_argument("--out", required=True)
    sp.add_argument("--throw", action="store_true")
    sp.add_argument("--budget", type=int, default=90)
    sp.add_argument("--attach-timeout", type=float, default=20)
    sp = sub.add_parser("gpu")
    sp.add_argument("--since", type=float, required=True)
    grp = sp.add_mutually_exclusive_group()
    grp.add_argument("--tree", type=int)
    grp.add_argument("--case-tag")
    sp.add_argument("--out", required=True)
    sp.add_argument("--interval", type=float, default=1)
    sp.add_argument("--stdout-bundle", action="store_true")
    sp = sub.add_parser("sample")
    grp = sp.add_mutually_exclusive_group(required=True)
    grp.add_argument("--tree", type=int)
    grp.add_argument("--case-tag")
    sp.add_argument("--pids", type=_pid_start)
    sp.add_argument("--server-log", action="append")
    sp.add_argument("--log", action="append")
    sp = sub.add_parser("reap")
    sp.add_argument("--case-tag")
    sp.add_argument("--pids", type=_pid_start)
    sp.add_argument("--wait", type=float, default=10)
    sub.add_parser("machine")
    sp = sub.add_parser("probe", help="report whether a running own process reaches a location, then detach")
    grp = sp.add_mutually_exclusive_group(required=True)
    grp.add_argument("--tree", type=int)
    grp.add_argument("--case-tag")
    sp.add_argument("--image", help="pick the one process of the tree / tag by image name")
    sp.add_argument("--at", action="append", required=True,
                    help="location: function or file:line (a raw *ADDR is refused); repeatable")
    sp.add_argument("--expr", action="append", help="integer expression printed at each hit; repeatable")
    sp.add_argument("--max-hits", type=int, default=PROBE_MAX_HITS,
                    help="stop after N hits (default %d; each hit stops the thread for one print, so 20 shows "
                         "reach and the thread set while bounding timing disturbance)" % PROBE_MAX_HITS)
    sp.add_argument("--duration", type=float, default=PROBE_DURATION,
                    help="stop after S seconds (default %d; below the 90 s LAIATH_CAPTURE_BUDGET of one live "
                         "capture); an end at the duration is a detach, never a hang verdict" % PROBE_DURATION)
    # D39 optional attach: a flag on `probe` (no new subcommand, no new debugger wrapper): the existing gdb / cdb
    # session, a breakpoint whose commands dump every thread, so a probe armed at a failure handler shows the moment.
    sp.add_argument("--bt-all", action="store_true",
                    help="at each hit also dump every thread's stack: <out>/moment-<n>.txt per hit "
                         "(PROBE-HIT line to PROBE-BT-END line) and `moments` in summary.json")
    sp.add_argument("--out", required=True)
    return p


COMMANDS = {"preflight": cmd_preflight, "launch": cmd_launch, "hang": cmd_hang, "crash": cmd_crash,
            "gpu": cmd_gpu, "sample": cmd_sample, "reap": cmd_reap, "machine": cmd_machine,
            "probe": cmd_probe}


def _run(argv, st):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = []
    if "--" in argv:  # `-- <cmd...>` is split off by hand, argparse REMAINDER differs by version
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    parser = build_parser()
    args = parser.parse_args(argv)
    st["kind"] = args.command
    if args.command in ("launch", "crash"):
        if not cmd:
            parser.error("%s needs a command after --" % args.command)
        args.cmd = cmd
        if args.command == "launch" and pidfile_path(args.case_tag) is None:
            parser.error("--case-tag may only contain letters, digits, '.', '_' and '-'")
    elif cmd:
        parser.error("unexpected arguments after --")
    if args.command == "reap" and args.case_tag is None and not args.pids:
        parser.error("reap needs --case-tag or --pids")
    if args.command == "probe":
        if args.case_tag is not None and pidfile_path(args.case_tag) is None:
            parser.error("--case-tag may only contain letters, digits, '.', '_' and '-'")
        if args.max_hits < 1 or args.duration <= 0:
            parser.error("--max-hits must be >= 1 and --duration > 0")
    return COMMANDS[args.command](args, st)


def main(argv=None):
    st = {"kind": "usage", "emitted": False}
    try:
        return _run(argv, st)
    except Exception:
        traceback.print_exc()
        if not st["emitted"]:
            _emit(st, st["kind"], "failed", reason="internal-error")
        return 3


if __name__ == "__main__":
    sys.exit(main())
