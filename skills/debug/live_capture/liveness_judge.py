# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure judgement for the liveness sampler (plan K3 / K10): no I/O, no processes.

Input: K1 sample dicts (`proc_snapshot.py sample` JSON) and hang-capture `summary.json`
dicts. A stuck verdict needs positive evidence; anything ambiguous is `kind: None` with a
reason. `null`/None means unknown, never 0 or flat.

    signals(prev, cur)            -> per-pair deltas
    judge(samples, cap1, cap2)    -> {"kind", "reason", "cpu", "gpuc", "gpud"}
    machine_delta(prev, cur, idle_pct) -> machine block of liveness (K8/K10)
"""
import os
import re

import stacks

DEFAULT_CPU_EPS = 0.02   # core: below one busy-poll thread (#75 showed 0.98 core)
DEFAULT_IDLE_PCT = 5.0   # display threshold only (idle vs busy label), never a verdict
GPU_IDLE_BUSY_FRAC = 0.9  # a gt whose idle_ms grew by < 0.9 * dt * 1000 was busy

# Blocked frames that mean "waiting for I/O" (slow server, socket, file): never stuck.
_IO_WAIT = re.compile(
    r"recv|recvfrom|recvmsg|accept|connect|poll|ppoll|select|pselect|epoll_wait|epoll_pwait"
    r"|(?:^|[^A-Za-z])read(?:64|v)?(?![A-Za-z])|readv|pread|WSARecv|WSAPoll|mswsock|ws2_32"
    r"|NtReadFile|NtDeviceIoControlFile|ReadFile|getaddrinfo")


def cpu_eps():
    try:
        v = float(os.environ.get("LAIATH_LIVENESS_CPU_EPS", ""))
    except ValueError:
        return DEFAULT_CPU_EPS
    return v if v >= 0 else DEFAULT_CPU_EPS


def idle_pct():
    try:
        v = float(os.environ.get("LAIATH_MACHINE_IDLE_PCT", ""))
    except ValueError:
        return DEFAULT_IDLE_PCT
    return v if 0 <= v <= 100 else DEFAULT_IDLE_PCT


# ------------------------------------------------------------------ signals

def _null_sample(s):
    return not isinstance(s, dict) or not isinstance(s.get("procs"), list) \
        or not isinstance(s.get("t"), (int, float))


def _norm_tid(tid):
    """Linux int tid and the Windows hex tail after '.' compare equal across sample and capture."""
    t = str(tid).strip().lower().split(".")[-1]
    if t.startswith("0x"):
        t = t[2:]
    return t.lstrip("0") or "0"


def _pkey(p):
    return (p.get("pid"), str(p.get("start")))


def _thread_cpu(proc):
    return {_norm_tid(t.get("tid")): float(t.get("cpu_s") or 0.0) for t in (proc.get("threads") or [])}


_NULL_SIGNALS = {"dt": None, "out_b": None, "out": None, "io": None, "cpu_s": None, "cpu": None,
                 "gpuc": None, "gpud": None, "tid_cpu": {}, "zombie_cpu": None}


def signals(prev, cur):
    """Deltas between two consecutive K1 samples. A null sample gives an all-null result."""
    if _null_sample(prev) or _null_sample(cur):
        return dict(_NULL_SIGNALS, tid_cpu={})
    eps = cpu_eps()
    dt = float(cur["t"]) - float(prev["t"])
    if dt <= 0:   # clock went backwards or same instant: no usable delta
        return dict(_NULL_SIGNALS, tid_cpu={})
    pprocs = {_pkey(p): p for p in prev["procs"]}

    # out: a case or server log grew or its mtime moved
    out_b, out = 0, False
    plogs, clogs = prev.get("logs") or {}, cur.get("logs") or {}
    for path, c in clogs.items():
        if not c:
            continue
        p = plogs.get(path)
        if not p:
            if c.get("size", 0) > 0:
                out, out_b = True, out_b + c["size"]
            continue
        grew = c.get("size", 0) - p.get("size", 0)
        if grew > 0:
            out_b += grew
        if grew > 0 or c.get("mtime", 0) > p.get("mtime", 0):
            out = True

    # io: any process' rchar+wchar grew (null when no process reports io)
    io, io_known = False, False
    for p in cur["procs"]:
        if p.get("io_b") is None:
            continue
        io_known = True
        q = pprocs.get(_pkey(p))
        before = q.get("io_b") if q else 0
        if before is not None and p["io_b"] > before:
            io = True

    # cpu: tree CPU delta; a process or thread missing from prev counts its whole cpu_s
    cpu_s, tid_cpu, zombie_s, zombie_seen = 0.0, {}, 0.0, False
    for p in cur["procs"]:
        q = pprocs.get(_pkey(p))
        before = _thread_cpu(q) if q else {}
        cpu_s += max(0.0, float(p.get("cpu_s") or 0.0) - (float(q.get("cpu_s") or 0.0) if q else 0.0))
        pd = 0.0
        for tid, c in _thread_cpu(p).items():
            d = max(0.0, c - before.get(tid, 0.0))
            tid_cpu[tid] = tid_cpu.get(tid, 0.0) + d
            pd += d
        if p.get("state") == "Z" and (p.get("zombie_leader_live_threads") or 0) > 0:
            zombie_seen, zombie_s = True, zombie_s + pd
    thr = eps * dt

    # gpuc: client cycles grew; null if either side is null
    gc = (cur.get("gpu_client") or {}).get("cycles")
    gp = (prev.get("gpu_client") or {}).get("cycles")
    gpuc = None if gc is None or gp is None else gc > gp

    # gpud: some gt idle_ms grew by less than 0.9 * dt * 1000 (busy); null when unknown.  With a known DUT
    # card (cur["dut"]["card"]) only that card's gts count; DUT unknown -> every card.
    ci = (cur.get("gpu_device") or {}).get("idle_ms")
    pi = (prev.get("gpu_device") or {}).get("idle_ms")
    gpud = None
    if isinstance(ci, dict) and isinstance(pi, dict) and dt > 0:
        dut = (cur.get("dut") or {}).get("card")
        deltas = [ci[k] - pi[k] for k in ci if k in pi and ci[k] is not None and pi[k] is not None
                  and ci[k] - pi[k] >= 0
                  and (not (isinstance(dut, str) and dut) or k.split("/", 1)[0] == dut)]
        if deltas:
            gpud = any(d < GPU_IDLE_BUSY_FRAC * dt * 1000 for d in deltas)

    return {"dt": dt, "out_b": out_b, "out": out, "io": io if io_known else None,
            "cpu_s": cpu_s, "cpu": cpu_s > thr, "gpuc": gpuc, "gpud": gpud, "tid_cpu": tid_cpu,
            "zombie_cpu": (zombie_s > thr) if zombie_seen else None}


# -------------------------------------------------------------------- judge

def _usable(summary):
    if not isinstance(summary, dict):
        return False
    if summary.get("status") not in (None, "ok", "partial"):
        return False
    return any(t.get("threads") or t.get("groups") for t in (summary.get("targets") or []))


def _threads(summary):
    """[(class, tuple(stripped top frames), normalised tid)] of every target thread."""
    out = []
    for t in summary.get("targets") or []:
        for th in t.get("threads") or []:
            top = tuple(stacks._strip_frame(f) for f in (th.get("top") or th.get("frames") or [])[:8])
            out.append((th.get("class", "unknown"), top, _norm_tid(th.get("tid"))))
    return out


def _groups(summary):
    """[(class, stripped top, {normalised tids})]: from threads when present, else from groups[]."""
    thr = _threads(summary)
    if thr:
        g = {}
        for cls, top, tid in thr:
            g.setdefault((cls, top), set()).add(tid)
        return [(c, top, tids) for (c, top), tids in g.items()]
    out = []
    for t in summary.get("targets") or []:
        for g in t.get("groups") or []:
            top = tuple(stacks._strip_frame(f) for f in (g.get("top") or [])[:8])
            out.append((g.get("class", "unknown"), top, {_norm_tid(x) for x in g.get("tids") or []}))
    return out


def _window(sigs):
    """cpu moving|flat|mixed, gpuc moved|flat|unknown, gpud busy|idle|unknown over every pair."""
    cpus = [s["cpu"] for s in sigs]
    if not cpus or any(c is None for c in cpus):
        cpu = "unknown"
    elif all(cpus):
        cpu = "moving"
    elif not any(cpus):
        cpu = "flat"
    else:
        cpu = "mixed"
    gc = [s["gpuc"] for s in sigs]
    gpuc = "moved" if any(g is True for g in gc) else "flat" if gc and all(g is False for g in gc) \
        else "unknown"
    gd = [s["gpud"] for s in sigs]
    gpud = "busy" if gd and all(g is True for g in gd) else "idle" if gd and all(g is False for g in gd) \
        else "unknown"
    return cpu, gpuc, gpud


def judge(samples, cap1, cap2=None):
    """Verdict over a window of K1 samples (quiet start .. last capture) and the hang
    `summary.json` dicts of capture 1 (and capture 2 when CPU is moving)."""
    samples = list(samples or [])
    sigs = [signals(a, b) for a, b in zip(samples, samples[1:])]
    cpu, gpuc, gpud = _window(sigs)
    g_flat = gpuc == "flat" or (all(s["gpuc"] is None for s in sigs) and gpud == "idle")

    def res(kind, reason):
        return {"kind": kind, "reason": reason, "cpu": cpu, "gpuc": gpuc, "gpud": gpud}

    if any(s["out"] or s["io"] or s["gpuc"] for s in sigs):
        return res(None, "progress")
    if not sigs or any(s["cpu"] is None for s in sigs):
        return res(None, "sample-unknown")
    if cpu == "mixed":
        return res(None, "cpu-mixed")

    if cpu == "moving":
        if _usable(cap1) and _usable(cap2):
            return _judge_moving(sigs, cap1, cap2, g_flat, gpud, gpuc, res)
        if all(s["zombie_cpu"] for s in sigs) and g_flat:
            return res("host-spin", "zombie-leader-cpu")
        return res(None, "no-stacks")

    # cpu flat: stacks of capture 1 must show a blocked wait
    if not _usable(cap1):
        return res(None, "no-stacks")
    threads = _threads(cap1)
    if not threads or any(c not in ("blocked", "gpu-wait") for c, _, _ in threads):
        return res(None, "no-stacks")
    if any(c == "blocked" and any(_IO_WAIT.search(f) for f in top[:3]) for c, top, _ in threads):
        return res(None, "io-wait")
    gpu_wait = any(c == "gpu-wait" for c, _, _ in threads)
    if gpu_wait and gpud == "busy" and gpuc == "flat":
        return res("gpu-hang", "gpu-wait-gpud-busy")
    if not gpu_wait and g_flat and gpud != "busy":
        return res("deadlock", "all-blocked")
    return res(None, "gpu-busy" if gpud == "busy" else "gpu-unknown")


def _judge_moving(sigs, cap1, cap2, g_flat, gpud, gpuc, res):
    eps = cpu_eps()
    spin = ("spinning", "gpu-wait")
    matched = False
    gpu_class = False
    for c1, top1, tids1 in _groups(cap1):
        if c1 not in spin:
            continue
        for c2, top2, tids2 in _groups(cap2):
            if c2 not in spin or top1 != top2:
                continue
            common = [t for t in tids1 & tids2
                      if all(s["tid_cpu"].get(t, 0.0) > eps * s["dt"] for s in sigs)]
            if common:
                matched = True
                gpu_class = gpu_class or "gpu-wait" in (c1, c2)
    if not matched:
        return res(None, "frames-moved")
    if gpu_class and gpud == "busy" and gpuc == "flat":
        return res("gpu-hang", "gpu-wait-gpud-busy")
    if g_flat:
        return res("host-spin", "same-tid-same-top")
    return res(None, "gpu-unknown")


# ----------------------------------------------------------- machine_delta

def _state(pct, idle):
    if pct is None:
        return "unknown"
    return "idle" if pct < idle else "busy"


def _clamp(pct):
    return max(0.0, min(100.0, pct))


def machine_delta(prev, cur, idle_pct=DEFAULT_IDLE_PCT):
    """Machine block from two `MACHINE-SAMPLE` dicts (K10): box CPU busy %, per-GPU busy %.

    gpus is None (with gpu_reason) when either sample has no GPU counters. A Windows row carries
    `engines` ({engtype: cumulative Running Time, 100ns}): per engine busy % = delta / dt; an engine
    missing from the previous sample or with a negative delta (its PDH instances vanished) is skipped;
    the adapter takes the max over the usable engines, None when there is none. `npus` (Windows NPUs, split off
    the GPU list by the sampler) get the same busy rows; row identity (name / kind / card / pci / dut) and the
    sample's os / via / host_reason / dut / dut_reason pass through, and so do gpu_mem / gpu_mem_reason (per-GPU
    memory used / total entries, copied unchanged from the current sample on every return)."""
    ok = isinstance(prev, dict) and isinstance(cur, dict) \
        and isinstance(prev.get("t"), (int, float)) and isinstance(cur.get("t"), (int, float))
    if not ok:
        return {"uptime_s": None, "cpu_busy_pct": None, "cpu_state": "unknown", "load1": None,
                "gpus": None, "gpu_reason": "sample-unavailable", "npus": [], "os": None, "via": None,
                "host_reason": None, "dut": None, "dut_reason": None,
                "gpu_mem": None, "gpu_mem_reason": "sample-unavailable"}
    dt = float(cur["t"]) - float(prev["t"])
    pc, cc = prev.get("cpu") or {}, cur.get("cpu") or {}
    pct = None
    try:
        d_tot = cc["total_ticks"] - pc["total_ticks"]
        d_busy = cc["busy_ticks"] - pc["busy_ticks"]
        if d_tot > 0 and d_busy >= 0:
            pct = _clamp(100.0 * d_busy / d_tot)
    except (KeyError, TypeError):
        pct = None
    out = {"uptime_s": (cur.get("host") or {}).get("uptime_s"), "cpu_busy_pct": pct,
           "cpu_state": _state(pct, idle_pct), "load1": cc.get("load1")}

    # identity of the box / device under test, from the current sample (None / "" when the sampler predates it)
    for k in ("os", "via", "host_reason", "dut", "dut_reason", "gpu_mem", "gpu_mem_reason"):
        out[k] = cur.get(k)
    npus = _rows(prev.get("npus"), cur.get("npus"), dt, idle_pct)
    out["npus"] = npus if npus is not None else []
    gpus = _rows(prev.get("gpus"), cur.get("gpus"), dt, idle_pct)
    if gpus is None:
        out["gpus"] = None
        out["gpu_reason"] = cur.get("gpu_reason") or prev.get("gpu_reason") or "no-gpu-sample"
        return out
    out["gpus"] = gpus
    out["gpu_reason"] = cur.get("gpu_reason") or ""
    return out


_ROW_KEYS = ("name", "kind", "card", "pci", "dut", "gt_role")  # identity fields a sample row may carry, passed through


def _rows(pg, cg, dt, idle_pct):
    """Per-device busy rows of one device list (gpus / npus), None when either sample has no list."""
    if not isinstance(pg, list) or not isinstance(cg, list):
        return None
    pmap = {g.get("id"): g for g in pg}
    rows = []
    for g in cg:
        gid, p = g.get("id"), pmap.get(g.get("id"))
        busy = None
        if p is not None and dt > 0:
            if g.get("idle_ms") is not None and p.get("idle_ms") is not None:
                d = g["idle_ms"] - p["idle_ms"]
                if d >= 0:
                    busy = _clamp(100.0 * (1 - d / (dt * 1000.0)))
            elif isinstance(g.get("engines"), dict) and isinstance(p.get("engines"), dict):
                usable = []
                for eng, v in g["engines"].items():
                    pv = p["engines"].get(eng)
                    if v is None or pv is None or v - pv < 0:
                        continue
                    usable.append(_clamp(100.0 * (v - pv) / (dt * 1e7)))
                busy = max(usable) if usable else None
        row = {"id": gid, "busy_pct": busy, "state": _state(busy, idle_pct)}
        row.update({k: g[k] for k in _ROW_KEYS if k in g})
        rows.append(row)
    return rows
