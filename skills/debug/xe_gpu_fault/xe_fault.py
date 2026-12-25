#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Linux xe GPU page-fault analyser: kernel journal fault block -> GPU VA -> USM buffer -> kernel.

Linux counterpart of <embargo>/skills/debug/gather_tdr_info_skill (internal only). Windows reads a kd.exe dump; on Linux the xe driver
only writes a few journal lines (most faults leave no devcoredump, and /sys/class/devcoredump/*/data is root-only).
What the journal gives: ASID, Faulted Address (a GPU VA, TRUNCATED TO 48 BITS, not sign-extended), FaultType,
AccessType, FaultLevel, engine, `Timedout job ... in <comm> [<host pid>]`. What it does not give: which buffer or kernel.
That comes from a trace written by ze_fault_trace.so (USM alloc/free + kernel launches + pointer-looking kernel args):
a USM pointer equals its GPU VA, so the fault VA can be placed against the allocation table.

Stdlib only. Never writes under /sys or /proc.
"""
import argparse
import bisect
import datetime
import glob
import json
import os
import re
import shutil
import subprocess
import sys

MASK48 = (1 << 48) - 1
SPAN48 = 1 << 48
NEAR_MISS_BYTES = 1 << 30      # a gap up to this is "past the end / before the start of <buffer>"
FAULT_ARG_BYTES = 1 << 20      # a launch argument this close to the faulting VA is the likely culprit (score 4)
WILD_BYTES = 1 << 30            # no allocation within this circular distance -> wild pointer
DEFAULT_WINDOW_S = 60.0         # launches older than this before the fault are not candidates
CLOCK_SKEW_S = 2.0              # tolerated launch-after-fault skew (journal stamps the reset, not the access)

FAULT_TYPE = {0: "not-present", 1: "write-access-violation", 2: "atomic-access-violation"}
ACCESS_TYPE = {0: "read", 1: "write", 2: "atomic", 3: "reserved"}
FAULT_LEVEL = {0: "PTE", 1: "PDE", 2: "PDP", 3: "PML4", 4: "PML5"}

_ENTRY_UNIX = re.compile(r"^(\d{9,11}\.\d+) (\S+) (\S+?)(?:\[\d+\])?: ?(.*)$")
_ENTRY_ISO = re.compile(r"^(\d{4}-\d\d-\d\dT[\d:.]+[+-]\d\d:?\d\d) (\S+) (\S+?)(?:\[\d+\])?: ?(.*)$")
_XE = re.compile(r"^xe (?P<bdf>[0-9a-fA-F:.]+): \[drm\] (?:Tile(?P<tile>\d+): GT(?P<gt>\d+): )?(?P<msg>.*)$", re.S)
_KV = re.compile(r"^\s*(ASID|Faulted Address|FaultType|AccessType|FaultLevel|EngineClass|EngineInstance):\s*(.*?)\s*$")
_RESET = re.compile(r"Engine reset: engine_class=(\w+), logical_mask: (0x[0-9a-f]+), guc_id=(\d+), state=(0x[0-9a-f]+)")
_CAT = re.compile(r"Engine memory CAT error \[(\d+)\]: class=(\w+), logical_mask: (0x[0-9a-f]+), guc_id=(\d+)")
_JOB = re.compile(r"Timedout job: seqno=(\d+), lrc_seqno=(\d+), guc_id=(\d+), flags=(0x[0-9a-f]+) in (.+?) \[(\d+)\]")
_RESP = re.compile(r"Fault response: (.*)")
_DUMP = re.compile(r"Check your (/sys/\S+)")
FAULT_GREP = r"Faulted Address|Fault response|CAT error|Engine reset|Timedout job|coredump|Check your"  # no "xe .*" prefix: a fault block is a multi-line entry and . does not match newline


# ---------------------------------------------------------------- journal ----------------------------------------
def _ts_of(first, iso):
    if not iso:
        return float(first)
    return datetime.datetime.fromisoformat(first).timestamp()


def parse_entries(text):
    """journalctl -k text (-o short-unix or short-iso) -> [(ts, source, message)]. Continuation lines (a multi-line
    printk such as the fault block) join the previous entry."""
    entries = []
    for line in text.splitlines():
        m = _ENTRY_UNIX.match(line)
        iso = False
        if not m:
            m = _ENTRY_ISO.match(line)
            iso = True
        if m:
            entries.append([_ts_of(m.group(1), iso), m.group(3), m.group(4)])
        elif entries and line.strip():
            entries[-1][2] += "\n" + line
    return [tuple(e) for e in entries]


NO_INCIDENT = ("## No xe incident for pid %s" + chr(10)*2 + "The journal holds no fault, reset or `Timedout job` of this pid after `--since`. "
               "If the process is hung (spinning in `zeEventHostSynchronize`) it may be the victim of another process' reset: "
               "capture it first (`proc_snapshot.py hang --tree <pid>`, never kill before), then analyse the pid of the "
               "`Timedout job` line next to it. Do not conclude there was no GPU problem." + chr(10)*2)


def _own_event(events, cur, ts, loc, guc, what):
    """The event a reset / timed-out-job line with `guc_id` belongs to. A fault block's CAT error names the guc_id of the
    engine queue that faulted: a line with another guc_id (or a second line of the same kind) is a different queue
    that was reset with it (a victim with no fault of its own), so it opens an event of its own, never overwriting the
    pid or reset of the faulting process."""
    other = (cur.get("cat_error") and cur["cat_error"]["guc_id"] != guc) or             (cur.get("reset") and cur["reset"]["guc_id"] != guc) or             (cur.get("timedout_job") and (what == "timedout_job" or cur["timedout_job"]["guc_id"] != guc))
    if not other:
        return cur
    ev = {"ts": ts, "ts_last": ts, **loc, "page_fault": False, "pid": None, "comm": None, "dump_path": None,
          "coredump": False, "no_own_fault": True}
    events.append(ev)
    return ev


def parse_faults(entries, group_gap_s=5.0):
    """Group xe journal entries into fault events. A new event starts at a `Faulted Address` block, or at an
    `Engine reset` / `CAT error` with no open event (a hang or reset that is not a page fault). Entries after the
    start (response, CAT error, reset, timed-out job, coredump) attach to it until the next start or a gap."""
    events, cur = [], None
    for ts, _src, msg in entries:
        m = _XE.match(msg)
        if not m:
            continue
        body = m.group("msg")
        loc = {"bdf": m.group("bdf"), "tile": m.group("tile"), "gt": m.group("gt")}
        kv = {}
        for ln in body.splitlines():
            k = _KV.match(ln)
            if k:
                kv[k.group(1)] = k.group(2)
        starts = "Faulted Address" in kv or ("Engine reset" in body and cur is None) or ("CAT error" in body and cur is None)
        if cur is not None and (ts - cur["ts_last"] > group_gap_s or "Faulted Address" in kv):
            cur = None
        if starts and cur is None:
            cur = {"ts": ts, "ts_last": ts, **loc, "page_fault": "Faulted Address" in kv, "pid": None, "comm": None,
                   "dump_path": None, "coredump": False}
            events.append(cur)
        if cur is None:
            continue
        cur["ts_last"] = ts
        if "Faulted Address" in kv:
            va_raw = int(kv["Faulted Address"], 16)
            cur["va_raw"], cur["va"] = va_raw, va_raw & MASK48
            if "ASID" in kv:
                cur["asid"] = int(kv["ASID"])
            for key, name, table in (("FaultType", "fault_type", FAULT_TYPE), ("AccessType", "access_type", ACCESS_TYPE),
                                     ("FaultLevel", "fault_level", FAULT_LEVEL)):
                if key in kv:
                    n = int(kv[key])
                    cur[name], cur[name + "_name"] = n, table.get(n, "?")
            if "EngineClass" in kv:
                parts = kv["EngineClass"].split()
                cur["engine_class"] = parts[-1]
            if "EngineInstance" in kv:
                cur["engine_instance"] = int(kv["EngineInstance"])
        r = _RESP.search(body)
        if r:
            cur["response"] = r.group(1).strip()
        r = _CAT.search(body)
        if r:
            cur["cat_error"] = {"code": int(r.group(1)), "class": r.group(2), "guc_id": int(r.group(4))}
        r = _RESET.search(body)
        if r:
            cur = _own_event(events, cur, ts, loc, int(r.group(3)), "reset")
            cur["ts_last"] = ts
            cur["reset"] = {"class": r.group(1), "guc_id": int(r.group(3)), "state": r.group(4)}
        r = _JOB.search(body)
        if r:
            cur = _own_event(events, cur, ts, loc, int(r.group(3)), "timedout_job")
            cur["ts_last"] = ts
            cur["timedout_job"] = {"seqno": int(r.group(1)), "guc_id": int(r.group(3)), "flags": r.group(4)}
            cur["comm"], cur["pid"] = r.group(5), int(r.group(6))
        if "Xe device coredump has been created" in body:
            cur["coredump"] = True
        r = _DUMP.search(body)
        if r:
            cur["dump_path"] = r.group(1)
    return events


def read_journal(path=None, host=None, run=subprocess.run):
    """Journal text: a saved file, or `journalctl -k` (locally or over ssh `host`). No `--since`: on a box whose clock
    jumped (journald logs "Time jumped backwards") the journal's own time filter returns the wrong entries, so
    filtering is done on the parsed timestamps."""
    if path:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    cmd = ["journalctl", "-k", "--no-pager", "-o", "short-unix", "-g", FAULT_GREP]
    if host:
        cmd = ["ssh", "-o", "BatchMode=yes", host, " ".join("'%s'" % c if " " in c or "|" in c else c for c in cmd)]
    p = run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    out = p.stdout.decode("utf-8", errors="replace")
    if p.returncode not in (0, 1):  # 1 = no match for -g
        raise RuntimeError("journalctl failed (rc=%d): %s" % (p.returncode, p.stderr.decode("utf-8", "replace").strip()[:300]))
    return out


# ------------------------------------------------------------------ trace ----------------------------------------
class Trace:
    """One process's ze_fault_trace JSONL (a rotated `.1` file is read first)."""

    def __init__(self, paths):
        self.paths = list(paths)
        self.hdr = {}
        self.allocs = []      # {ptr, size, kind, t0, t1}
        self.launches = []    # {t, kernel, groups, words:[int], cl}
        self.truncated = False
        open_by_ptr = {}
        for path in self.paths:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue  # a torn last line after a crash
                    ev = e.get("ev")
                    t = e.get("t", 0) / 1e9
                    if ev == "hdr" and not self.hdr:
                        self.hdr = e
                    elif ev == "alloc":
                        ptr = int(e["ptr"], 16)
                        if e.get("replay") and ptr in open_by_ptr:
                            continue
                        rec = {"ptr": ptr, "size": e["size"], "kind": e["kind"], "t0": t, "t1": None,
                               "replayed": bool(e.get("replay"))}
                        open_by_ptr[ptr] = rec
                        self.allocs.append(rec)
                    elif ev == "free":
                        rec = open_by_ptr.pop(int(e["ptr"], 16), None)
                        if rec:
                            rec["t1"] = t
                    elif ev == "launch":
                        words = [int(w, 16) for a in e.get("args", []) for w in a.get("w", [])]
                        self.launches.append({"t": t, "kernel": e.get("kernel", "?"), "groups": e.get("groups"),
                                              "words": words, "cl": e.get("cl")})
                    elif ev == "rotate":
                        self.truncated = True
        self.launches.sort(key=lambda x: x["t"])

    @property
    def pid(self):
        return self.hdr.get("pid")

    def window(self):
        ts = [x["t"] for x in self.launches] or [a["t0"] for a in self.allocs]
        return (min(ts), max(ts)) if ts else (None, None)


def _circ(a, b):
    return (a - b) % SPAN48


def locate(trace, va, t):
    """Place a 48-bit GPU VA against the allocation table at time t.
    -> {where: inside|use-after-free|near-miss|wild, alloc, offset, neighbours:[{alloc, side, gap}]}"""
    inside, freed, near = [], [], []
    for a in trace.allocs:
        base = a["ptr"] & MASK48
        off = _circ(va, base)
        if off < a["size"]:
            (inside if a["t0"] <= t and (a["t1"] is None or t <= a["t1"]) else freed).append((a, off))
            continue
        after = _circ(va, base + a["size"])   # bytes past the end (circular: the heap tops out at 2**48)
        before = _circ(base, va)              # bytes before the start
        side, gap = ("past-end", after) if after <= before else ("before-start", before)
        live = a["t0"] <= t and (a["t1"] is None or t <= a["t1"])
        near.append({"alloc": a, "side": side, "gap": gap, "live": live})
    near.sort(key=lambda n: (not n["live"], n["gap"]))
    out = {"neighbours": near[:3]}
    if inside:
        out.update(where="inside", alloc=inside[0][0], offset=inside[0][1])
    elif freed:
        a, off = max(freed, key=lambda x: x[0]["t1"] or 0)
        out.update(where="use-after-free", alloc=a, offset=off)
    elif near and near[0]["gap"] <= NEAR_MISS_BYTES:
        out.update(where="near-miss", alloc=near[0]["alloc"], side=near[0]["side"], gap=near[0]["gap"])
    else:
        out.update(where="wild", alloc=None)
    return out


def rank_kernels(trace, va, t, loc, window_s=DEFAULT_WINDOW_S, top=5):
    """Launches of this process shortly before the fault, scored by how their pointer arguments relate to the fault:
    4 = an argument lies within FAULT_ARG_BYTES of the fault address itself (a corrupt/wild base pointer passed to that
    kernel), 3 = an argument is inside the blamed buffer, 2 = inside the allocation nearest the fault, 1 = within 1 GiB of it,
    0 = no related pointer (only the most recent launches). Most recent wins ties."""
    blamed = loc.get("alloc")
    cands = [l for l in trace.launches if t - window_s <= l["t"] <= t + CLOCK_SKEW_S]
    rows = []
    for l in cands:
        score, hit, hit_i = 0, None, None
        for i, w in enumerate(l["words"]):
            w48 = w & MASK48
            if min(_circ(w48, va), _circ(va, w48)) <= FAULT_ARG_BYTES:
                score, hit, hit_i = 4, w, i
                break
            if blamed is not None:
                b = blamed["ptr"] & MASK48
                if _circ(w48, b) < blamed["size"]:
                    score, hit = 3, w
                    break
            if loc["neighbours"] and score < 2:
                n0 = loc["neighbours"][0]["alloc"]
                if _circ(w48, n0["ptr"] & MASK48) < n0["size"]:
                    score, hit = 2, w
            if score < 1 and min(_circ(w48, va), _circ(va, w48)) <= WILD_BYTES:
                score, hit = 1, w
        rows.append({"t": l["t"], "kernel": l["kernel"], "groups": l["groups"], "score": score, "arg_ptr": hit, "arg_index": hit_i})
    rows.sort(key=lambda r: (-r["score"], -r["t"]))
    return rows[:top], len(cands)


def intended_buffers(trace, row, host=None, top=3):
    """For a score-4 launch (an argument is the corrupt pointer): the buffers the SAME kernel received in the SAME argument
    slot in earlier launches, best first. Ranked by how many of the launch's other (rarer) pointer arguments the earlier
    launch shares, then same model layer, then launch count. -> [{alloc, offset, n, same_layer, delta}]"""
    i = row.get("arg_index")
    if i is None or row["score"] != 4:
        return []
    bad = row["arg_ptr"] & MASK48
    prev = [l for l in trace.launches if l["t"] < row["t"] and l["kernel"] == row["kernel"] and len(l["words"]) > i]
    il = None
    if host:
        def layer_of(t):
            hit = [x for x in host["layers"] if x["t0"] <= t <= x["t1"]]
            return min(hit, key=lambda x: x["t1"] - x["t0"])["il"] if hit else None
        il = layer_of(row["t"])
    # Sibling arguments: per-layer weights recur together, so an earlier launch that shares the corrupt launch's other
    # (rare) pointer words was the same layer even when no host trace names it. A word seen in every launch carries no signal.
    cur = next((l for l in reversed(trace.launches) if l["t"] == row["t"] and l["kernel"] == row["kernel"]), None)
    freq = {}
    for l in prev:
        for w in set(l["words"]):
            freq[w] = freq.get(w, 0) + 1
    def sim(l):
        if cur is None or len(cur["words"]) != len(l["words"]):
            return 0.0
        return sum(1.0 / freq[w] for j, w in enumerate(l["words"]) if j != i and w == cur["words"][j] and w & MASK48 > 0xffff)
    seen = {}
    for l in reversed(prev):
        w = l["words"][i] & MASK48
        a = next((a for a in trace.allocs if _circ(w, a["ptr"] & MASK48) < a["size"] and a["t0"] <= l["t"] and (a["t1"] is None or l["t"] <= a["t1"])), None)
        if a is None:
            continue
        e = seen.setdefault(a["ptr"], {"alloc": a, "offset": _circ(w, a["ptr"] & MASK48), "n": 0, "same_layer": False,
                                       "delta": (bad - w) % SPAN48 if (bad - w) % SPAN48 < SPAN48 // 2 else -((w - bad) % SPAN48), "sim": 0.0})
        e["n"] += 1
        e["sim"] = max(e["sim"], sim(l))
        if il is not None and host and layer_of(l["t"]) == il:
            e["same_layer"] = True
    return sorted(seen.values(), key=lambda e: (-e["sim"], not e["same_layer"], -e["n"]))[:top]


def intended_confidence(c):
    """-> (label, why). `decided`: the first candidate is separated from the second by evidence (the only buffer ever seen in
    the slot, or a clear lead in shared sibling arguments; launch counts alone never decide: a 5:1 periodic pattern put the
    true buffer second on BMG). `undetermined`: nothing separates the leaders, so no candidate may be presented as the answer (two alternating scratch buffers look exactly like this)."""
    if not c:
        return "none", "no earlier launch of this kernel with a known buffer in that slot"
    if len(c) == 1:
        return "decided", "the only buffer this kernel ever got in that slot"
    d = c[0].get("sim", 0.0) - c[1].get("sim", 0.0)
    if d >= 0.5:
        return "decided", "shares %.1f more sibling-argument weight than the runner-up" % d
    return "undetermined", "the top %d candidates are not separated by shared sibling arguments; launch counts alone do not decide (%s)" % (
        2 + sum(1 for e in c[2:] if abs(e.get("sim", 0.0) - c[0].get("sim", 0.0)) < 0.5 and e["n"] * 4 > c[0]["n"]),
        ", ".join("%dx" % e["n"] for e in c))


def demangle(names):
    exe = shutil.which("c++filt")
    if not exe or not names:
        return {n: n for n in names}
    try:
        p = subprocess.run([exe], input="\n".join(names).encode(), stdout=subprocess.PIPE, timeout=30)
        out = p.stdout.decode("utf-8", "replace").splitlines()
        return dict(zip(names, out)) if len(out) == len(names) else {n: n for n in names}
    except (OSError, subprocess.SubprocessError):
        return {n: n for n in names}


# ----------------------------------------------------------- orchestration ---------------------------------------
def load_traces(specs):
    """specs: files, dirs or globs of *.jsonl -> [Trace]; `X.jsonl.1` joins `X.jsonl` as its older half."""
    files = []
    for s in specs:
        files += sorted(glob.glob(os.path.join(s, "*.jsonl*"))) if os.path.isdir(s) else sorted(glob.glob(s))
    groups = {}
    for f in files:
        groups.setdefault(re.sub(r"\.1$", "", f), []).append(f)
    traces = []
    for base, fs in sorted(groups.items()):
        fs.sort(key=lambda f: 0 if f.endswith(".1") else 1)
        traces.append(Trace(fs))
    return traces


def host_pid_for(trace, journal_pid, proc_root="/proc"):
    """Container pid -> host pid: scan host /proc for a process whose last NSpid equals the trace's pid and whose pid
    namespace is the one the trace recorded. Only works on the host while the process is alive."""
    want_ns, want_pid = trace.hdr.get("pidns"), trace.pid
    try:
        names = [n for n in os.listdir(proc_root) if n.isdigit()]
    except OSError:
        return None
    for n in names:
        try:
            if os.readlink(os.path.join(proc_root, n, "ns", "pid")) != want_ns:
                continue
            with open(os.path.join(proc_root, n, "status")) as fh:
                for line in fh:
                    if line.startswith("NSpid:") and int(line.split()[-1]) == want_pid:
                        return int(n)
        except (OSError, ValueError):
            continue
    return None


def pick_trace(ev, traces, window_s, proc_root="/proc"):
    """The trace of the process that faulted: same pid, else (container) NSpid map, else the one unique trace whose
    comm matches and whose launches bracket the fault. -> (trace, how)"""
    for tr in traces:
        if tr.pid == ev.get("pid"):
            return tr, "pid"
    for tr in traces:
        if ev.get("pid") and tr.hdr.get("pidns") and host_pid_for(tr, ev["pid"], proc_root) == ev["pid"]:
            return tr, "nspid"
    if ev.get("pid") is not None:   # a known other pid is never guessed onto this trace
        # ...except a container trace: its pid is the container's, the process is gone (so no NSpid map), and exactly
        # one trace from another pid namespace has the journal's comm and brackets the fault in time
        try:
            mine = os.readlink(os.path.join(proc_root, "self", "ns", "pid"))
        except OSError:
            mine = None
        cont = []
        for tr in traces:
            lo, hi = tr.window()
            ns = tr.hdr.get("pidns")
            if mine and ns and ns != mine and lo is not None and lo - window_s <= ev["ts"] <= hi + window_s                     and tr.hdr.get("comm", "")[:15] == (ev.get("comm") or "")[:15]:
                cont.append(tr)
        if len(cont) == 1:
            return cont[0], "container comm+time (host pid %s not mappable, process gone)" % ev["pid"]
        return None, "no-trace"
    near = []
    for tr in traces:
        lo, hi = tr.window()
        if lo is not None and lo - window_s <= ev["ts"] <= hi + window_s and tr.hdr.get("comm", "")[:15] == (ev.get("comm") or "")[:15]:
            near.append(tr)
    if len(near) == 1:
        return near[0], "comm+time (journal had no pid)"
    return None, "no-trace"


def asid_pids(events):
    """(bdf, asid) -> pid for every ASID whose binding is proven. The `Timedout job` line (the only line with a pid) is
    attached to the fault block before it, whose ASID names the process address space. A binding is dropped when
    that ASID's fault blocks form more than one contiguous run on the device (interleaved processes, or an ASID
    reused): then the pid line cannot be tied to one address space and no block is attributed through it."""
    runs, last = {}, {}
    for e in events:
        if e.get("asid") is None:
            continue
        key = (e.get("bdf"), e["asid"])
        if last.get(e.get("bdf")) != e["asid"]:
            runs[key] = runs.get(key, 0) + 1
        last[e.get("bdf")] = e["asid"]
    pidmap = {}
    for e in events:
        if e.get("pid") is not None and e.get("asid") is not None:
            pidmap.setdefault((e.get("bdf"), e["asid"]), set()).add(e["pid"])
    return {k: next(iter(v)) for k, v in pidmap.items() if len(v) == 1 and runs.get(k, 0) == 1}


def analyse(events, traces, since=None, pids=None, window_s=DEFAULT_WINDOW_S, proc_root="/proc"):
    names = []
    results = []
    bound = asid_pids(events)
    for ev in events:
        r = {"event": ev, "attributed": True, "reason": "-", "trace": None, "match": None, "locate": None, "kernels": []}
        if since is not None and ev["ts"] < since:
            r.update(attributed=False, reason="older-than-since")
        elif pids and ev.get("pid") not in pids:
            # only the `Timedout job` line carries a pid; every fault block carries the ASID of the address space
            # that faulted. A pid-less block belongs to the process its ASID is bound to (no time window involved).
            if ev.get("pid") is None and bound.get((ev.get("bdf"), ev.get("asid"))) in pids:
                r.update(attributed=False, reason="same-incident")
            else:
                r.update(attributed=False, reason="other-process")
        if r["attributed"] and "va" in ev:
            tr, how = pick_trace(ev, traces, window_s, proc_root)
            r["match"] = how
            if tr is not None:
                loc = locate(tr, ev["va"], ev["ts"])
                rows, ncand = rank_kernels(tr, ev["va"], ev["ts"], loc, window_s)
                for k in rows:
                    k["intended"] = intended_buffers(tr, k)
                r.update(trace=tr, locate=loc, kernels=rows, n_candidates=ncand)
                names += [k["kernel"] for k in rows]
            else:
                r["reason"] = "no-trace"
        results.append(r)
    dm = demangle(sorted(set(names)))
    for r in results:
        for k in r["kernels"]:
            k["demangled"] = dm.get(k["kernel"], k["kernel"])
    return results


# --------------------------------------------------- host trace (model layer) -----------------------------------
_ARG = re.compile(r"(\w+)=(\S+)")


def load_host_trace(path):
    """LAIATH_TRACE_KERNELS jsonl -> {"epoch": s, "layers": [{t0, t1, il, kind, round}]} on the REALTIME clock, or None
    without the `trace_origin` line (a trace written before it existed cannot be placed in time). A span still open at the
    end of the file (the process died inside it) runs to the last timestamp seen: that is where a fault leaves it."""
    epoch, open_, layers, last = None, {}, [], 0
    try:
        fh = open(path, encoding="utf-8", errors="replace")
    except OSError:
        return None
    with fh:
        for line in fh:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if not isinstance(e, dict):
                continue
            ph = e.get("ph")
            if ph == "M" and e.get("name") == "trace_origin":
                epoch = e.get("epoch_ns")
                continue
            ts = e.get("ts")
            if isinstance(ts, int):
                last = max(last, ts + (e.get("dur") or 0 if ph == "X" else 0))
            if e.get("name") != "layer":
                continue
            if ph == "B":
                open_[e.get("id")] = e
            elif ph == "E" and e.get("id") in open_:
                b = open_.pop(e["id"])
                layers.append((b["ts"], e["ts"], b.get("args", ""), b.get("round")))
    if epoch is None:
        return None
    layers += [(b["ts"], last, b.get("args", ""), b.get("round")) for b in open_.values()]
    out = []
    for t0, t1, args, rnd in layers:
        kv = dict(_ARG.findall(args))
        if "il" in kv:
            out.append({"t0": (epoch + t0) / 1e9, "t1": (epoch + t1) / 1e9, "il": kv["il"], "kind": kv.get("kind"), "round": rnd})
    return {"epoch": epoch / 1e9, "layers": out}


def annotate_layers(results, host):
    """Set k["layer"] = {il, kind, round} on every kernel candidate launched inside a `layer` span (innermost wins)."""
    for r in results:
        for k in r["kernels"]:
            hit = [l for l in host["layers"] if l["t0"] <= k["t"] <= l["t1"]]
            k["layer"] = min(hit, key=lambda l: l["t1"] - l["t0"]) if hit else None
            if k["score"] == 4 and r.get("trace"):
                k["intended"] = intended_buffers(r["trace"], k, host)


def _kname(k):
    """Short kernel name: drop the `typeinfo name for` prefix and the SYCL lambda tail."""
    n = k["demangled"]
    n = n[len("typeinfo name for "):] if n.startswith("typeinfo name for ") else n
    return n.split("::{lambda")[0].split("(")[0]


def _layer_txt(k):
    l = k.get("layer")
    return "layer %s (%s) round %s" % (l["il"], l["kind"] or "?", l["round"]) if l else "-"


# ------------------------------------------------------------------ report ---------------------------------------
def _hx(v):
    return "0x%x" % v


def _human(n):
    for unit, s in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n >= s and n % s == 0:
            return "%d %s" % (n // s, unit)
    return "%d B" % n


def _alloc_label(a):
    return "%s USM %s [%s, %s)" % ({"d": "device", "h": "host", "s": "shared"}.get(a["kind"], a["kind"]), _human(a["size"]),
                                    _hx(a["ptr"] & MASK48), _hx((a["ptr"] & MASK48) + a["size"]))


def _how(ev):
    """`write, not-present, PML4` for the verdict tail; empty when the journal gave none of them."""
    parts = [ev.get("access_type_name"), ev.get("fault_type_name"), ev.get("fault_level_name") or ev.get("fault_level")]
    return ", ".join(str(x) for x in parts if x not in (None, "", "?"))


def verdict(r):
    text = _verdict_core(r)
    how = _how(r["event"]) if r["attributed"] and "va" in r["event"] else ""
    return "%s [%s]" % (text, how) if how else text


def _verdict_core(r):
    ev, loc = r["event"], r["locate"]
    if not r["attributed"]:
        return "not attributed (%s)" % r["reason"]
    if "va" not in ev:
        return "engine reset without a page-fault record"
    if loc is None:
        return "page fault at %s, no trace to place it (run the app under ze_fault_trace)" % _hx(ev["va"])
    w = loc["where"]
    if w == "inside":
        return "fault INSIDE a live %s at +%s (permission/migration, not an out-of-range access)" % (_alloc_label(loc["alloc"]), _hx(loc["offset"]))
    if w == "use-after-free":
        return "USE-AFTER-FREE: address was inside %s, freed before the fault" % _alloc_label(loc["alloc"])
    if w == "near-miss":
        return "%s (%s) %s of %s" % ("OUT-OF-BOUNDS", _human(loc["gap"]), "past the end" if loc["side"] == "past-end" else "before the start", _alloc_label(loc["alloc"]))
    return "WILD pointer: no allocation within %s (nearest gaps below)" % _human(WILD_BYTES)


def summary(r):
    """One line for a status panel: the verdict, then the best kernel candidate (score >= 2) and its layer when known."""
    text = verdict(r)
    ks = [k for k in r["kernels"] if k["score"] >= 2]
    if ks:
        k = max(ks, key=lambda x: (x["score"], x["t"]))
        text += " | kernel %s" % _kname(k)
        if k.get("layer"):
            text += " | %s" % _layer_txt(k)
        if k.get("intended"):
            conf, why = intended_confidence(k["intended"])
            cl = "; ".join(
                (_alloc_label(e["alloc"]) if i == 0 else _hx(e["alloc"]["ptr"])) + " (%dx%s)" % (e["n"], ", same layer" if e["same_layer"] else "")
                for i, e in enumerate(k["intended"]))
            if conf == "decided":
                text += " | intended buffer (%s): %s" % (why, cl)
            else:
                text += " | intended buffer NOT determined, one of (do not assume the first): " + cl
    return text


def to_json(results):
    out = []
    for r in results:
        ev, loc = r["event"], r["locate"]
        d = {k: v for k, v in ev.items() if k != "ts_last"}
        d.update(attributed=r["attributed"], reason=r["reason"], verdict=verdict(r), trace_match=r["match"],
                 trace_pid=r["trace"].pid if r["trace"] else None)
        if loc:
            d["locate"] = {"where": loc["where"], "offset": loc.get("offset"), "gap": loc.get("gap"), "side": loc.get("side"),
                           "alloc": loc["alloc"] and {"ptr": _hx(loc["alloc"]["ptr"]), "size": loc["alloc"]["size"], "kind": loc["alloc"]["kind"]},
                           "neighbours": [{"ptr": _hx(n["alloc"]["ptr"]), "size": n["alloc"]["size"], "side": n["side"], "gap": n["gap"], "live": n["live"]} for n in loc["neighbours"]]}
        d["kernels"] = [{"kernel": k["demangled"], "mangled": k["kernel"], "score": k["score"], "groups": k["groups"],
                         "arg_ptr": k["arg_ptr"] and _hx(k["arg_ptr"]), "layer": k.get("layer"), "intended_confidence": intended_confidence(k.get("intended", []))[0], "intended": [{"ptr": _hx(e["alloc"]["ptr"]), "size": e["alloc"]["size"], "kind": e["alloc"]["kind"], "offset": e["offset"], "launches": e["n"], "same_layer": e["same_layer"], "delta": e["delta"]} for e in k.get("intended", [])], "age_s": round(ev["ts"] - k["t"], 6)} for k in r["kernels"]]
        out.append(d)
    return out


def to_markdown(results):
    lines = ["# xe GPU fault report", ""]
    if not results:
        return "\n".join(lines + ["No xe fault or engine-reset entries in the journal."])
    old = [r for r in results if not r["attributed"] and r.get("reason") in ("older-than-since", "same-incident")]
    n_old = sum(1 for r in old if r["reason"] == "older-than-since")
    n_same = len(old) - n_old
    if n_old:
        lines += ["%d older fault(s) before `--since` are not listed (they are in the JSON)." % n_old, ""]
    if n_same:
        lines += ["%d more page-fault block(s) of the same incident (no pid of their own, next to the `Timedout job` line of the wanted pid) are not listed; they are in the JSON." % n_same, ""]
    for i, r in enumerate(results, 1):
        if r in old:
            continue
        ev, loc = r["event"], r["locate"]
        when = datetime.datetime.fromtimestamp(ev["ts"]).astimezone().isoformat(timespec="milliseconds")
        lines += ["## Fault %d  %s" % (i, when), "", "**%s**" % verdict(r), ""]
        if "va" in ev:
            lines.append("- Faulted VA: `%s` (journal prints 48 bits; raw `%s`), %s, %s, level %s (%s)" % (
                _hx(ev["va"]), _hx(ev["va_raw"]), ev.get("access_type_name", "?"), ev.get("fault_type_name", "?"),
                ev.get("fault_level", "?"), ev.get("fault_level_name", "?")))
            lines.append("- Level reading: PML4/PML5 = nothing mapped around the address (wild or never-allocated pointer); PTE/PDE = the page-table path exists, the address is next to mapped memory.")
        lines.append("- Engine: %s%s, ASID %s, process `%s` pid %s" % (ev.get("engine_class", ev.get("reset", {}).get("class", "?")), "" if "engine_instance" not in ev else "/%d" % ev["engine_instance"], ev.get("asid", "?"), ev.get("comm"), ev.get("pid")))
        lines.append("- Journal: response=%s, CAT=%s, reset=%s, coredump=%s%s" % (ev.get("response", "-"), ev.get("cat_error", "-"), ev.get("reset", "-"), ev["coredump"], " (%s, root-only)" % ev["dump_path"] if ev.get("dump_path") else ""))
        if loc:
            lines.append("- Trace: pid %s, matched by %s" % (r["trace"].pid, r["match"]))
            if getattr(r["trace"], "truncated", False):
                lines.append("- Trace rotated (`ZE_FAULT_TRACE_MAX_MB`): the allocation table is complete, but launches older than the kept file are gone, so the kernel list and the intended-buffer history may miss earlier launches.")
            for n in loc["neighbours"]:
                lines.append("  - nearest: %s, %s %s%s" % (_alloc_label(n["alloc"]), _human(n["gap"]), n["side"], "" if n["live"] else " (freed)"))
            if r["kernels"]:
                lines += ["", "Kernel candidates (most related first; %d launches in the last %.0fs):" % (r["n_candidates"], DEFAULT_WINDOW_S), ""]
                for k in r["kernels"]:
                    lines.append("%d. score %d  `%s`  groups=%s  age=%.3fs  arg=%s  %s" % (r["kernels"].index(k) + 1, k["score"], k["demangled"], k["groups"], ev["ts"] - k["t"], _hx(k["arg_ptr"] & MASK48) if k["arg_ptr"] else "-", _layer_txt(k)))
                top4 = next((k for k in r["kernels"] if k["score"] == 4 and k.get("intended")), None)
                if top4:
                    lines += ["", "Candidates for the intended buffer of the corrupt argument %d of `%s` (what the same kernel got in that slot earlier):" % (top4["arg_index"], _kname(top4))]
                    conf, why = intended_confidence(top4["intended"])
                    lines += ["", ("**Decided** (%s): the first one." % why) if conf == "decided" else "**Not determined** (%s): do not treat any of them as the answer; the order below carries no meaning." % why, ""]
                    for e in top4["intended"]:
                        lines.append("  - %s +%s, %d earlier launch(es)%s; the corrupt value is %+d bytes from that pointer" % (_alloc_label(e["alloc"]), _hx(e["offset"]), e["n"], ", same layer" if e["same_layer"] else "", e["delta"]))
                lines.append("")
                lines.append("Score 4 = an argument is at the fault address itself, 3 = an argument points into the blamed buffer; the kernel that was running is usually the newest score>=2 row (a launch is asynchronous: confirm with the host stack / queue sync point).")
        elif r["attributed"]:
            lines.append("- No trace matched (%s)." % r["reason"])
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--journal", help="saved `journalctl -k -o short-unix` text (default: run journalctl)")
    ap.add_argument("--host", help="[user@]host: run journalctl over ssh (container pids/journal are host-only)")
    ap.add_argument("--trace", action="append", default=[], help="ze_fault_trace JSONL file, dir or glob (repeatable)")
    ap.add_argument("--since", type=float, help="epoch seconds: older faults are listed but not attributed")
    ap.add_argument("--pid", type=int, action="append", help="host pid of the run: other processes' faults are not attributed")
    ap.add_argument("--window", type=float, default=DEFAULT_WINDOW_S, help="seconds of launches before a fault to consider")
    ap.add_argument("--host-trace", help="LAIATH_TRACE_KERNELS jsonl of the same run (needs its trace_origin line): names the model layer")
    ap.add_argument("--json", help="write the JSON report here")
    ap.add_argument("--md", help="write the markdown report here")
    a = ap.parse_args(argv)
    try:
        text = read_journal(a.journal, a.host)
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print("xe_fault: cannot read the journal: %s" % exc, file=sys.stderr)
        print("hint: needs the adm/systemd-journal group on the host (containers see dmesg_restrict); use --host or --journal FILE", file=sys.stderr)
        return 2
    events = parse_faults(parse_entries(text))
    results = analyse(events, load_traces(a.trace), a.since, set(a.pid) if a.pid else None, a.window)
    if a.host_trace:
        host = load_host_trace(a.host_trace)
        if host is None:
            print("xe_fault: %s has no trace_origin line (run an engine built with it); layers not resolved" % a.host_trace, file=sys.stderr)
        else:
            annotate_layers(results, host)
    md = to_markdown(results)
    if a.pid and not any(r["attributed"] for r in results):
        md = NO_INCIDENT % ",".join(map(str, a.pid)) + md
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(to_json(results), fh, indent=2, sort_keys=True)
    if a.md:
        with open(a.md, "w", encoding="utf-8") as fh:
            fh.write(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
