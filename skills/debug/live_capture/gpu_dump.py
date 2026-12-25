# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""GPU-side evidence for live_capture: Linux xe devcoredump, fdinfo spin detection, host join.

Linux: `collect()` lists /sys/class/devcoredump/devcd*, copies each dump's `data` (read-only; a write
would clear the dump), parses sections / the `Process:` line / ascii85 blobs (sizes only), reads
/proc/<pid>/fdinfo `drm-cycles-*` twice to detect a GPU spin when no dump exists, and joins the dump
pid with the host capture summary. Windows: `collect_windows()` delegates to gather_tdr_info.py.
Stdlib only.
"""
import base64
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

_open = open  # seam: tests patch this to raise PermissionError (an unreadable `data`)

_MARKER_RE = re.compile(r"^\*\*\*\* (.+) \*\*\*\*\s*$")
_PROCESS_RE = re.compile(r"^Process: (.+?) \[(\d+)\]")
_BLOB_RE = re.compile(r"^\s*\[(\w+)\]\.(length|data): ?(.*)")
_CYCLES_RE = re.compile(r"^drm-cycles-(\w+):\s*(\d+)")
_CARD_RE = re.compile(r"^card\d+$")
_DEVCD_RE = re.compile(r"^devcd(\d+)$")
_WINDOWS_TIMEOUT = 600  # seconds for the gather_tdr_info.py child (cdb runs inside it)


def parse_devcoredump(text):
    """Parse xe devcoredump text -> {process, sections, blobs, reason}; blobs = decoded byte sizes."""
    sections, blobs = [], {}
    process = None
    reason = None
    pending = {}
    for line in text.splitlines():
        if line.startswith("****"):
            m = _MARKER_RE.match(line)
            if m:
                sections.append(m.group(1))
                continue
        if process is None and line.startswith("Process:"):
            m = _PROCESS_RE.match(line)
            if m:
                process = {"comm": m.group(1), "pid": int(m.group(2))}
                continue
        if reason is None and line.startswith("Reason:"):
            reason = line[len("Reason:"):].strip()
            continue
        if "].data:" in line or "].length:" in line:
            m = _BLOB_RE.match(line)
            if not m:
                continue
            name, kind, value = m.groups()
            if kind == "length":
                pending[name] = value.strip()
            else:
                try:
                    blobs[name] = len(base64.a85decode(value.strip().encode("ascii")))
                except (ValueError, UnicodeEncodeError):
                    blobs[name] = None
    return {"process": process, "sections": sections, "blobs": blobs, "reason": reason}


def _resolve_bdf(path):
    """PCI BDF = last component of the link target (os.readlink, or the text of a plain file)."""
    if os.path.islink(path):
        target = os.readlink(path)
    else:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                target = fh.read()
        except OSError:
            return None
    parts = [p for p in re.split(r"[\\/]", target.strip()) if p]
    return parts[-1] if parts else None


def _find_card(sysfs_root, bdf):
    if not bdf:
        return None
    drm = os.path.join(sysfs_root, "class", "drm")
    try:
        names = sorted(n for n in os.listdir(drm) if _CARD_RE.match(n))
    except OSError:
        return None
    for name in names:
        if _resolve_bdf(os.path.join(drm, name, "device")) == bdf:
            return name
    return None


def _read_cycles(proc_root, pid):
    """Sum of every drm-cycles-* value over the pid's fdinfo files, or None when unreadable/absent."""
    fdinfo = os.path.join(proc_root, str(pid), "fdinfo")
    try:
        names = os.listdir(fdinfo)
    except OSError:
        return None
    total, seen = 0, False
    for name in names:
        try:
            with open(os.path.join(fdinfo, name), "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    m = _CYCLES_RE.match(line)
                    if m:
                        total += int(m.group(2))
                        seen = True
        except OSError:
            continue
    return total if seen else None


def _devcd_dirs(sysfs_root):
    root = os.path.join(sysfs_root, "class", "devcoredump")
    try:
        names = os.listdir(root)
    except OSError:
        return []
    found = []
    for name in names:
        m = _DEVCD_RE.match(name)
        if m and os.path.isdir(os.path.join(root, name)):
            found.append((int(m.group(1)), name, os.path.join(root, name)))
    return sorted(found)


def collect(since, pids, out, host_summary, *, interval=1.0, sleep=time.sleep,
            sysfs_root="/sys", proc_root="/proc"):
    """Collect Linux GPU evidence. Never writes under sysfs_root. See wp/WP3.md L2-3 for the return shape."""
    out_gpu = Path(out) / "gpu"
    dumps = []
    status, reason = "none", "-"
    for num, name, path in _devcd_dirs(sysfs_root):
        entry = {"dir": name, "bdf": _resolve_bdf(os.path.join(path, "failing_device")), "card": None,
                 "mtime": os.stat(path).st_mtime, "process": None, "sections": [], "blobs": {}, "copy": None}
        entry["card"] = _find_card(sysfs_root, entry["bdf"])
        entry["old"] = entry["mtime"] < since
        try:
            chunks = []
            with _open(os.path.join(path, "data"), "rb") as fh:  # st_size is 0 in sysfs: read to EOF
                while True:
                    chunk = fh.read(1 << 20)
                    if not chunk:
                        break
                    chunks.append(chunk)
            data = b"".join(chunks)
        except PermissionError:
            entry["read_error"] = "no-root"
            data = None
        except OSError as exc:
            entry["read_error"] = "read-error:%s" % exc.__class__.__name__
            data = None
        if data is not None:
            parsed = parse_devcoredump(data.decode("utf-8", errors="replace"))
            entry.update(process=parsed["process"], sections=parsed["sections"], blobs=parsed["blobs"])
            entry["dump_reason"] = parsed["reason"]
            out_gpu.mkdir(parents=True, exist_ok=True)
            (out_gpu / ("devcd%d.data" % num)).write_bytes(data)
            entry["copy"] = "gpu/devcd%d.data" % num
            (out_gpu / ("devcd%d.report.json" % num)).write_text(
                json.dumps(entry, indent=2, sort_keys=True), encoding="utf-8")
        dumps.append(entry)

    if dumps:
        fresh = [d for d in dumps if not d["old"]]
        if not fresh:
            status, reason = "blocking-old-dump", "blocking-old-dump"
        elif any("read_error" in d for d in fresh):
            status = "partial"
            err = next(d["read_error"] for d in fresh if "read_error" in d)
            reason = err
        else:
            status = "ok"

    fdinfo = {}
    if pids:
        first = {pid: _read_cycles(proc_root, pid) for pid in pids}
        sleep(interval)
        for pid, r1 in first.items():
            r2 = _read_cycles(proc_root, pid)
            if r1 is None and r2 is None:
                continue
            fdinfo[pid] = {"cycles": [r1, r2], "spin": r1 is not None and r2 is not None and r2 > r1}
    if not dumps and any(v["spin"] for v in fdinfo.values()):
        status = "gpu-spin"

    join = None
    with_proc = [d for d in dumps if d["process"]]
    if with_proc:
        dpid = with_proc[0]["process"]["pid"]
        if dpid in (pids or []):
            groups = []
            for target in (host_summary or {}).get("targets", []):
                if target.get("pid") == dpid:
                    groups = target.get("groups", [])
                    break
            join = {"pid": dpid, "host_groups": groups}
        else:
            join = "pid-mismatch"
    return {"status": status, "reason": reason, "dumps": dumps, "fdinfo": fdinfo, "join": join}


def collect_xe_journal(since, pids, out, trace_paths=None, runner=subprocess.run, host_trace=None):
    """Linux: page faults in the kernel journal, placed on buffers/kernels when a ze_fault_trace exists.
    Returns None when there is no journal access or no fault newer than `since`; else a short summary and writes
    <out>/gpu/xe_fault.{json,md}. Never raises (the devcoredump path must not depend on it)."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "xe_gpu_fault"))
        import xe_fault
        text = xe_fault.read_journal(run=lambda cmd, **kw: runner(cmd, **{**kw, "timeout": 30}))
        events = [e for e in xe_fault.parse_faults(xe_fault.parse_entries(text)) if e["ts"] >= since]
        if not events:
            return None
        results = xe_fault.analyse(events, xe_fault.load_traces(trace_paths or []), since, set(pids) if pids else None)
        host = xe_fault.load_host_trace(host_trace) if host_trace else None  # model layer, needs the engine's trace_origin line
        if host:
            xe_fault.annotate_layers(results, host)
        (Path(out) / "gpu").mkdir(parents=True, exist_ok=True)
        (Path(out) / "gpu" / "xe_fault.json").write_text(json.dumps(xe_fault.to_json(results), indent=2), encoding="utf-8")
        (Path(out) / "gpu" / "xe_fault.md").write_text(xe_fault.to_markdown(results), encoding="utf-8")
        return {"faults": len(events), "attributed": sum(1 for r in results if r["attributed"]),
                "verdicts": [xe_fault.summary(r) for r in results][:5], "report": "gpu/xe_fault.md"}
    except Exception:  # journal unreadable (dmesg_restrict, no journalctl): not a capture failure
        return None


def _run_child(cmd):
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=_WINDOWS_TIMEOUT)
    except subprocess.TimeoutExpired:
        return 124, "timeout"
    return proc.returncode, proc.stdout.decode("utf-8", errors="replace")


def collect_windows(since, out, host_capture_dir, runner=None):
    """Windows: run gather_tdr_info.py on WATCHDOG dumps newer than `since`. runner(cmd) -> (rc, text)."""
    script = Path(__file__).resolve().parent.parent / "gather_tdr_info_skill" / "gather_tdr_info.py"
    if not script.is_file():  # closed-source overlay, same relative path (<embargo>/README.md, internal only)
        script = (Path(__file__).resolve().parents[3] / "embargo" / "skills" / "debug"
                  / "gather_tdr_info_skill" / "gather_tdr_info.py")
    if runner is None and not script.is_file():  # open-source tree: the internal TDR tool is not shipped
        return {"status": "none", "reason": "tool-unavailable", "json": None}
    cmd = [sys.executable, str(script), "auto", "--since", str(int(since)),
           "--host-capture", str(host_capture_dir), "--output-dir", str(Path(out) / "tdr"), "--no-llm"]
    rc, text = (runner or _run_child)(cmd)
    if "reason=watchdog-denied" in text:
        return {"status": "partial", "reason": "watchdog-denied", "json": None}
    if rc != 0:
        return {"status": "failed", "reason": "tool-rc-%d" % rc, "json": None}
    jsons = [ln.split(None, 1)[1].strip() for ln in text.splitlines() if ln.startswith("TDR-JSON ")]
    if jsons:
        return {"status": "ok", "reason": "-", "json": jsons[-1]}
    if "no new WATCHDOG dump since" in text:
        return {"status": "none", "reason": "-", "json": None}
    return {"status": "failed", "reason": "tool-rc-%d" % rc, "json": None}
