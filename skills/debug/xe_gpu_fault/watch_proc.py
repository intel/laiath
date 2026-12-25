#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Look at a running GPU process once and say whether it is still executing or looks hung. Never kills, never has a time limit.

  python watch_proc.py <pid> [--trace run.trace.jsonl] [--gap 5] [--save-stack DIR]

Call it now and then while a long run is going; the caller decides what to do next (wait, dump, debug, kill).
Signals, all sampled over `--gap` seconds (a sampling window, not a limit):
  cpu     share of one core used by the process (/proc/<pid>/stat)
  events  new trace lines (ze_fault_trace writes each launch/alloc with write(2)); needs --trace
  stack   top frames of every thread (gdb -batch), taken twice; same stack twice = not moving
A process that burns CPU, adds no trace event and shows the same stack twice is reported `SUSPECTED HUNG`
(typical: sched_yield in libze_intel_gpu under zeEventHostSynchronize); the stack is saved when --save-stack is given
so a later kill loses nothing. A long prefill queued on the GPU also adds no trace event, so the stack is what decides:
a healthy run shows moving frames or a changing event count, a hung one does not. Judge from all three, not one.
"""
import argparse, os, subprocess, sys, time


def cpu_ticks(pid):
    try:
        f = open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()
        return int(f[11]) + int(f[12]), f[0]            # utime+stime, state letter
    except (OSError, IndexError, ValueError):
        return None, None


def trace_lines(path):
    n = 0
    for p in (path, path + ".1"):
        if p and os.path.exists(p):
            with open(p, "rb") as fh:
                n += sum(1 for _ in fh)
    return n


def stack_of(pid):
    try:
        g = subprocess.run(["gdb", "-p", str(pid), "-batch", "-ex", "thread apply all bt"], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=90)
    except (OSError, subprocess.SubprocessError):
        return None
    return g.stdout.decode("utf-8", "replace")


def fingerprint(text):
    # frame function names only (addresses and args move): enough to tell "same place" from "elsewhere"
    keep = []
    for ln in text.splitlines():
        if ln.startswith("#"):
            parts = ln.split(" in ", 1)
            keep.append((parts[1] if len(parts) > 1 else ln).split(" (")[0].strip())
        elif ln.startswith("Thread "):
            keep.append("T")
    return keep


def timedout_in(text, pid):
    # a `Timedout job ... in <comm> [<pid>]` line of the xe driver names the pid whose GPU job was reset: a fault happened
    tag = "[%d]" % pid
    return [ln.strip() for ln in text.splitlines() if "Timedout job" in ln and ln.rstrip().endswith(tag)]


def journal_hit(pid, since):
    try:
        j = subprocess.run(["journalctl", "-k", "-o", "short-unix", "--since", "@%d" % int(since)], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return timedout_in(j.stdout.decode("utf-8", "replace"), pid)


def probe(pid, trace=None, gap=5.0, save_dir=None, since=None):
    t0, state = cpu_ticks(pid)
    if t0 is None:
        return {"verdict": "EXITED", "detail": "process %d is gone" % pid}
    n0 = trace_lines(trace) if trace else None
    s1 = stack_of(pid)
    time.sleep(gap)
    t1, state = cpu_ticks(pid)
    if t1 is None:
        return {"verdict": "EXITED", "detail": "process %d ended while sampling" % pid}
    n1 = trace_lines(trace) if trace else None
    s2 = stack_of(pid)
    hz = os.sysconf("SC_CLK_TCK")
    cpu = 100.0 * (t1 - t0) / hz / (gap + 0.001)
    events = None if n0 is None else n1 - n0
    same = None if (s1 is None or s2 is None) else fingerprint(s1) == fingerprint(s2)
    still = (events or 0) == 0 and same is True
    if still and cpu > 50:
        verdict = "SUSPECTED HUNG"
    elif still:
        verdict = "WAITING (no CPU, no events, same stack): blocked on something, not spinning"
    elif same is None:
        verdict = "UNKNOWN (no gdb: take `proc_snapshot.py hang --tree %d`)" % pid
    else:
        verdict = "EXECUTING"
    hit = journal_hit(pid, since) if since else None
    if hit:
        verdict = "FAULTED (journal has a Timedout job for this pid; run xe_fault.py --pid %d; after SIGINT the process may not exit, flush its host trace with gdb: see SKILL.md)" % pid
    out = {"verdict": verdict, "cpu_pct": round(cpu, 1), "state": state, "trace_events_in_window": events,
           "same_stack_twice": same, "gap_s": gap}
    if verdict.startswith(("SUSPECTED", "WAITING", "FAULTED")) and save_dir and s2:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "pid%d.%d.stack.txt" % (pid, int(time.time())))
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(s2)
        out["stack_saved"] = path
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pid", type=int)
    ap.add_argument("--trace")
    ap.add_argument("--gap", type=float, default=5.0)
    ap.add_argument("--save-stack", dest="save")
    ap.add_argument("--since", type=float, help="epoch seconds when the run started: also look for a Timedout job of this pid in the kernel journal (a sure sign of a fault)")
    a = ap.parse_args()
    r = probe(a.pid, a.trace, a.gap, a.save, a.since)
    print(" ".join("%s=%s" % kv for kv in r.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
