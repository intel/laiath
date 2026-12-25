#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Count kernel launches per golden-ULT call (fusion_scope check).

    python3 count_launches.py <ult_dir> [--exe ult.exe] [--calls N] [--slot kernel_slot.cpp]
    python3 count_launches.py --trace-file rank0.log rank1.log [--iters N | --calls N]
    python3 count_launches.py --probe-exe bw_probe.exe

Runs <ult_dir>/run_ult.sh (or the exe directly with --exe) under SYCL_UR_TRACE=2,
counts the Unified Runtime enqueue calls per queue handle and divides the kernel
launches by the number of kernel_slot_run / kernel_slot_tp_run calls of that exe.

Use the PROFILE build (build.sh <dev> <grf> profile): a short trace.

Counting window: the framework prints ULT_TIMED_BEGIN / ULT_TIMED_END around
the timed loop (iters calls, no framework enqueue inside), so when both markers
are in the log only the enqueues between them are counted and divided by the
iteration count (--iters, default 32 = the profile build). That window holds
nothing but the slot's own work: alloc-hook memsets, the correctness runs'
uploads and the D2H copies are outside it. Exception: a ULT built with
ULT_L3_FLUSH (gen_ult_config.py --l3-flush) runs one framework flush kernel
before every call inside the window and says so with a
"ULT_L3_FLUSH_LAUNCHES_PER_CALL: <n>" line; that many launches per call are
subtracted from the busiest queue of each window (the framework queue).
Without the markers (an older framework) the whole trace is counted and divided
by --calls (default 34 = profile warmup 2 + iters 32 + nothing else), and
other_enqueues subtracts the framework's own copies -- a rougher number.

Limits (report them with the evidence): it counts what the SYCL Unified Runtime
sees. A slot that launches through Level Zero directly (zeCommandListAppend*)
or through a library with its own runtime is not counted -- the slot source
scan (--slot) flags such calls and the result is then not compliant evidence.
The UR trace format was checked with oneAPI 2025.3 / driver 25.44; if no
launch is found the tool fails (exit 1, COUNT_LAUNCHES_FAILED) rather than
reporting 0.

Where the trace is read from (the first that has launches): the run's merged
stdout (single-GPU ULT; TP ULT, whose parent prints every rank's log between
ULT_RANK_LOG_BEGIN/END); else the ult_rank<r>.log files the TP ULT wrote in
<ult_dir> during this run (an older TP framework that does not merge them);
or, with --trace-file LOG [LOG ...], existing logs without running anything
(one log per process: a multi-process run outside the golden ULT, e.g. one
log per rank of a launcher). Each process / log keeps its own queue handles.
Both UR trace arrows are accepted: the return line "<--- urEnqueue...(args)"
(oneAPI 2025.3 / driver 25.44) and, when a trace has no return lines with
arguments, the call line "---> urEnqueue...(args)".

When nothing can be counted the tool prints
    COUNT_LAUNCHES_FAILED: reason=<...> sources=<...> enqueue_lines=<n> sample=<line>
plus a JSON object with evidence_ok=false and exits 1. A launch count read off
the trace by hand afterwards must be reported as evidence_source
"manual_count" (verify_agent.md step 3b), never as this tool's output.

--probe-exe EXE runs EXE (any small SYCL program, e.g. bw_probe.exe) under the
trace and prints "COUNT_LAUNCHES_PROBE ok=1 launches=<n> format=<arrow>" when
it can count its launches (exit 0), else "COUNT_LAUNCHES_PROBE ok=0
reason=<...>" (exit 1). director_agent runs it once per run (step 2.8).

Prints one line and a JSON object:
    COUNT_LAUNCHES: kernels_per_call=<max over queues> per_queue=[...] other_enqueues=<n> calls=<n>
other_enqueues = memcpy/fill/memset enqueues of the whole run minus the
framework's own (inputs x sweep copies x ranks uploads, outputs x 2 downloads per
rank, read from ult_config.json next to the exe); report it as
other_enqueues_per_call = other_enqueues / calls.

kernels_per_call_per_rank = the kernel launches of one call summed over ALL queues
of one rank / window (a design that forks onto a side queue counts every
queue), max over ranks. kernels_per_call (max over queues) is kept for the old
readers.

fusion_scope 'one_kernel' is met when kernels_per_call_per_rank == 1 (every rank
under TP) AND evidence_ok is true (integer counts, exit 0, no Level Zero /
native launch in the slot source). fusion_scope 'mega' (also kernel.mega /
kernel.mono true) is met when kernels_per_call_per_rank <= the contract's
kernel.max_kernels_per_call (default 8) AND evidence_ok. --max-kernels N adds
"limit=N within_limit=0|1" to the line and to the JSON. A non-integer count
means launches that do not repeat per call -- report it, it is not compliant
evidence.
"""
import argparse
import collections
import glob
import json
import os
import re
import subprocess
import sys
import time

LAUNCH_RET = re.compile(r"<--- (urEnqueue(?:Cooperative)?KernelLaunch\w*)\(.*?\bhQueue = (0x[0-9a-fA-F]+)")
LAUNCH_CALL = re.compile(r"---> (urEnqueue(?:Cooperative)?KernelLaunch\w*)\(.*?\bhQueue = (0x[0-9a-fA-F]+)")
OTHER_RET = re.compile(r"<--- (urEnqueue(?:USMMemcpy\w*|USMFill\w*|USMMemset\w*|MemBuffer\w*))\(.*?\bhQueue = (0x[0-9a-fA-F]+)")
OTHER_CALL = re.compile(r"---> (urEnqueue(?:USMMemcpy\w*|USMFill\w*|USMMemset\w*|MemBuffer\w*))\(.*?\bhQueue = (0x[0-9a-fA-F]+)")
ANY_ENQUEUE = re.compile(r"urEnqueue\w*KernelLaunch")
FLUSH_MARK = re.compile(r"ULT_L3_FLUSH_LAUNCHES_PER_CALL:\s*(\d+)")


def flush_launches_per_call(sources):
    """Framework L3-flush launches per timed call (0 without ULT_L3_FLUSH)."""
    for _n, lines in sources:
        for ln in lines:
            m = FLUSH_MARK.search(ln)
            if m:
                return int(m.group(1))
    return 0


def subtract_flush(launches, per_call, calls):
    """Remove the framework's flush launches: per (source, window), from the queue
    with the most launches (the framework queue the flush runs on)."""
    if not per_call:
        return launches
    out = collections.Counter(launches)
    groups = collections.defaultdict(list)
    for key in out:
        groups[key[:2]].append(key)
    for keys in groups.values():
        top = max(keys, key=lambda k: out[k])
        out[top] = max(0, out[top] - per_call * calls)
        if out[top] == 0:
            del out[top]
    return out


def run_traced(cmd, cwd):
    env = dict(os.environ, SYCL_UR_TRACE="2")
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace")
    except OSError as e:
        return None, str(e)
    return p, None


def count(sources, windowed_only=None):
    """sources: [(name, [lines])], one per process. Returns a dict with the
    per-(source, window, queue) launch counts for the first arrow format that
    finds any launch, the other-enqueue count and the window count."""
    best = None
    for fmt, LAUNCH, OTHER in (("return", LAUNCH_RET, OTHER_RET), ("call", LAUNCH_CALL, OTHER_CALL)):
        launches = collections.Counter()
        others = 0
        win_total = 0
        any_windowed = False
        for si, (_name, lines) in enumerate(sources):
            windowed = any(ln.strip() == "ULT_TIMED_BEGIN" for ln in lines) and \
                any(ln.strip() == "ULT_TIMED_END" for ln in lines)
            any_windowed = any_windowed or windowed
            win, inside = -1, False
            for line in lines:
                t = line.strip()
                if t == "ULT_TIMED_BEGIN":
                    win += 1; inside = True; continue
                if t == "ULT_TIMED_END":
                    inside = False; continue
                if windowed and not inside:
                    continue
                m = LAUNCH.search(line)
                if m:
                    launches[(si, win, m.group(2))] += 1
                    continue
                if OTHER.search(line):
                    others += 1
            win_total += (win + 1) if windowed else 0
        res = {"format": fmt, "launches": launches, "others": others, "windows": win_total, "windowed": any_windowed}
        if launches:
            return res
        best = best or res
    return best


def fail(reason, sources, exit_code=None):
    lines = [ln for _n, ls in sources for ln in ls]
    enq = [ln for ln in lines if ANY_ENQUEUE.search(ln)]
    sample = (enq[0].strip()[:200] if enq else "")
    names = ",".join(n for n, _ in sources) or "none"
    print(f"COUNT_LAUNCHES_FAILED: reason={reason} sources={names} lines={len(lines)} enqueue_lines={len(enq)}"
          + (f" exit={exit_code}" if exit_code is not None else "") + (f" sample={sample}" if sample else ""))
    print(json.dumps({"evidence_ok": False, "count_status": "failed", "reason": reason, "sources": names,
                      "lines": len(lines), "enqueue_lines": len(enq), "exit_code": exit_code,
                      "evidence_source_if_counted_by_hand": "manual_count"}))
    sys.exit(1)


def failure_reason(sources):
    lines = [ln for _n, ls in sources for ln in ls]
    if not lines:
        return "empty-output"
    if not any("urEnqueue" in ln or "---> ur" in ln or "<--- ur" in ln for ln in lines):
        return "no-ur-trace(SYCL_UR_TRACE not honored, or the ranks' output went elsewhere)"
    if any(ANY_ENQUEUE.search(ln) for ln in lines):
        return "trace-format-unknown(kernel-launch lines present but without a parsable hQueue)"
    return "no-kernel-launch(wrong exe, empty stub)"


def probe(exe):
    p, err = run_traced([exe], os.path.dirname(os.path.abspath(exe)) or ".")
    if p is None:
        print(f"COUNT_LAUNCHES_PROBE ok=0 reason=cannot-run({err})")
        sys.exit(1)
    src = [(os.path.basename(exe), p.stdout.splitlines())]
    r = count(src)
    n = sum(r["launches"].values())
    if n:
        print(f"COUNT_LAUNCHES_PROBE ok=1 launches={n} format={r['format']} exit={p.returncode}")
        sys.exit(0)
    print(f"COUNT_LAUNCHES_PROBE ok=0 reason={failure_reason(src)} exit={p.returncode}")
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ult_dir", nargs="?", default=None)
    ap.add_argument("--exe", default=None, help="run this exe directly instead of run_ult.sh")
    ap.add_argument("--calls", type=int, default=34, help="slot calls of the whole run (no-marker fallback; profile build: 2 + 32)")
    ap.add_argument("--iters", type=int, default=32, help="timed iterations between the ULT_TIMED markers (profile build: 32)")
    ap.add_argument("--slot", default=None, help="kernel_slot.cpp to scan for launches the UR trace cannot see")
    ap.add_argument("--trace-file", nargs="+", default=None,
                    help="count existing trace logs (one per process) instead of running anything")
    ap.add_argument("--max-kernels", type=int, default=None,
                    help="fusion limit to check: kernel launches per call per rank (one_kernel = 1, mega = kernel.max_kernels_per_call, default 8)")
    ap.add_argument("--probe-exe", default=None, help="check that the UR trace of this exe can be counted, then exit")
    a = ap.parse_args()

    if a.probe_exe:
        probe(a.probe_exe)
    if not a.trace_file and not a.ult_dir:
        ap.error("ult_dir is required unless --trace-file or --probe-exe is given")

    exit_code = 0
    if a.trace_file:
        sources = []
        for f in a.trace_file:
            try:
                sources.append((os.path.basename(f), open(f, errors="replace").read().splitlines()))
            except OSError as e:
                fail(f"cannot-read({f}: {e.strerror})", sources)
        r = count(sources)
    else:
        cmd = [os.path.join(a.ult_dir, a.exe)] if a.exe else ["bash", os.path.join(a.ult_dir, "run_ult.sh")]
        t0 = time.time()
        p, err = run_traced(cmd, a.ult_dir)
        if p is None:
            fail(f"cannot-run({err})", [])
        exit_code = p.returncode
        # One ULT_TIMED window per process: the single-GPU ULT has one, the TP
        # ULT one per rank (its rank logs are printed in rank order). Queue
        # handles are only unique inside a process, so the key is (window, queue).
        sources = [("stdout", p.stdout.splitlines())]
        r = count(sources)
        if not r["launches"]:
            # An older TP framework leaves the rank logs in the run directory
            # without merging them: read the ones this run wrote.
            logs = sorted(glob.glob(os.path.join(a.ult_dir, "ult_rank*.log")))
            fresh = [f for f in logs if os.path.getmtime(f) >= t0 - 1]
            if fresh:
                sources = sources + [(os.path.basename(f), open(f, errors="replace").read().splitlines()) for f in fresh]
                r = count(sources)
    if not r["launches"]:
        fail(failure_reason(sources), sources, exit_code if not a.trace_file else None)

    launches, others, windowed = r["launches"], r["others"], r["windowed"]
    fw = None
    cfg = os.path.join(a.ult_dir, "ult_config.json") if a.ult_dir else ""
    flush_pc = flush_launches_per_call(sources)
    if windowed:
        fw = 0                      # nothing of the framework's inside the window
        a.calls = a.iters
        launches = subtract_flush(launches, flush_pc, a.calls)
        if not launches:
            fail("no-kernel-launch(only the framework's L3-flush launches in the window)", sources,
                 exit_code if not a.trace_file else None)
    elif cfg and os.path.exists(cfg):
        c = json.load(open(cfg))
        ranks = (c.get("tp") or {}).get("size", 1)
        fw = ranks * (c["n_in"] * c["sweep_copies"] + c["n_out"] * 2)
    other_slot = others - fw if fw is not None else None

    bypass = []
    if a.slot and os.path.exists(a.slot):
        src = open(a.slot, errors="replace").read()
        bypass = sorted(set(re.findall(r"\b(zeCommandList\w+|zeKernel\w+|cl\w*EnqueueNDRangeKernel|"
                                       r"get_native\w*|make_kernel)\b", src)))
    per_queue = sorted(launches.values(), reverse=True)
    kpc = [n / a.calls for n in per_queue]
    per_rank = collections.Counter()
    for (si, win, _q), n in launches.items():
        per_rank[(si, win)] += n
    kpr = [n / a.calls for n in sorted(per_rank.values(), reverse=True)]
    res = {
        "kernels_per_call": max(kpc),
        "kernels_per_call_per_rank": max(kpr),
        "per_queue": kpc,
        "per_rank": kpr,
        "queues": len(per_queue),
        "windows": r["windows"],
        "calls": a.calls,
        "other_enqueues": other_slot,
        "other_enqueues_per_call": (other_slot / a.calls) if other_slot is not None else None,
        "exit_code": exit_code,
        "window": "timed_loop" if windowed else "whole_run",
        "trace_format": r["format"],
        "l3_flush_launches_subtracted_per_call": flush_pc if windowed else 0,
        "sources": [n for n, _ in sources],
        "ur_bypass_calls_in_slot": bypass,
        "count_status": "ok",
        "evidence_ok": (not bypass) and exit_code == 0 and all(abs(x - round(x)) < 1e-9 for x in kpc + kpr),
    }
    if a.max_kernels is not None:
        res["limit"] = a.max_kernels
        res["within_limit"] = bool(res["evidence_ok"] and max(kpr) <= a.max_kernels)
    print(f"COUNT_LAUNCHES: kernels_per_call={res['kernels_per_call']:g} kernels_per_call_per_rank={res['kernels_per_call_per_rank']:g} "
          f"per_queue={[round(x, 3) for x in kpc]} "
          f"other_enqueues={other_slot} calls={a.calls} window={res['window']} exit={exit_code}"
          f" sources={','.join(res['sources'])}"
          + (f" UR_BYPASS={','.join(bypass)}" if bypass else "")
          + (f" limit={a.max_kernels} within_limit={int(res['within_limit'])}" if a.max_kernels is not None else ""))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
