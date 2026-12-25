#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Summarize a vtune-lite per-kernel metrics file (`vtune-lite -q -g <group> -o out app`).

Prints one row per kernel instance with the derived numbers that matter for
roofline work: time, average clock, XMX TFLOPS per data type, DRAM / L3 /
load-store-cache bandwidth, occupancy and stall %, whichever the group has.

Usage: summarize.py <out.metrics.PID> [...] [--kernel SUBSTR] [--all-instances] [--raw COL,...]
       summarize.py <one file per group> --kernel SUBSTR --hw-profile out.json
                    [--eus N --xmx-events-per-eu-clk R]
  --hw-profile merges the median instance of the matching kernel from each
  file (run vtune-lite once per group: ComputeBasic, VectorEngineStalls,
  VectorEngineProfile, L1Profile) into the workflow's verify `hw_profile`
  object (xve / instructions / stalls / memory). xmx_active_pct is only
  filled when --eus and --xmx-events-per-eu-clk (full-rate XMX events per EU
  per clock, measured once per GPU with tools/xmx_probe) are given: the
  built-in ALU2 utilization metric is not normalized per data type.
XMX events count one systolic row per event (see FLOP_PER_XMX_EVENT; verify
on a new GPU with tools/xmx_probe before trusting the TFLOPS column).
"""
import argparse, csv, io, re, sys
from collections import OrderedDict

# flop per XMX event = 2 * N(16) * K-per-row; one event per systolic row (8 rows per dpas.8x8).
FLOP_PER_XMX_EVENT = {"XMX_BF16": 512, "XMX_FP16": 512, "XMX_INT8": 1024,
                      "XMX_FP8": 1024, "XMX_INT4": 2048, "XMX_FP4": 2048}


def parse(path):
    lines = open(path, errors="replace").read().splitlines()
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith("Kernel, GlobalInstanceId") and i + 3 < len(lines):
            name, inst = next(csv.reader(io.StringIO(lines[i + 1]), skipinitialspace=True))[:2]
            hdr = [h.strip() for h in lines[i + 2].split(",")]
            val = [v.strip() for v in lines[i + 3].split(",")]
            row = OrderedDict()
            for h, v in zip(hdr, val):
                key = re.sub(r"\[.*?\]", "", h)
                try:
                    row[key] = float(v)
                except ValueError:
                    row[key] = v
            out.append((name, inst, row))
            i += 4
        else:
            i += 1
    return out


def short(name):
    name = re.sub(r"\[SIMD.*$", "", name)
    return name if len(name) <= 48 else name[:45] + "..."


def derive(r):
    t = r.get("GpuTime", 0.0)
    d = OrderedDict(time_us=t / 1e3, MHz=r.get("AvgGpuCoreFrequencyMHz", 0))
    if not t:
        return d
    for k, f in FLOP_PER_XMX_EVENT.items():
        ev = r.get("XVE_INST_EXECUTED_" + k, 0)
        if ev:
            d[k.replace("XMX_", "xmx_") + "_TF"] = ev * f / t / 1e3
    rd, wr = r.get("GPU_MEMORY_BYTE_READ"), r.get("GPU_MEMORY_BYTE_WRITE")
    if rd is not None:
        d["dram_rd_GBs"], d["dram_wr_GBs"] = rd / t, (wr or 0) / t
    if "L3_BYTE_READ" in r:
        d["l3_rd_GBs"] = r["L3_BYTE_READ"] / t
        if r.get("L3_HIT", 0) + r.get("L3_MISS", 0):
            d["l3_hit%"] = 100 * r["L3_HIT"] / (r["L3_HIT"] + r["L3_MISS"])
    if "LOAD_STORE_CACHE_BYTE_READ" in r:
        d["lsc_rd_GBs"] = r["LOAD_STORE_CACHE_BYTE_READ"] / t
        if r.get("LOAD_STORE_CACHE_ACCESS"):
            d["lsc_hit%"] = 100 * r.get("LOAD_STORE_CACHE_HIT", 0) / r["LOAD_STORE_CACHE_ACCESS"]
    if "SLM_BYTE_READ" in r:
        d["slm_rd_GBs"] = r["SLM_BYTE_READ"] / t
    for k in ("XVE_THREADS_OCCUPANCY_ALL", "XVE_ACTIVE", "XVE_STALL", "GPU_MEMORY_ACTIVE"):
        if k in r:
            d[k.replace("XVE_THREADS_OCCUPANCY_ALL", "occ").lower() + "%"] = r[k]
    for k in [k for k in r if k.startswith("XVE_STALL_")]:
        d[k[10:].lower() + "%"] = r[k]
    return d


def hw_profile(files, kernel, eus=None, rate=None):
    r = {}
    for f in files:
        rows = [x[2] for x in parse(f) if kernel in x[0]]
        if rows:
            med = sorted(rows, key=lambda x: x.get("GpuTime", 0))[len(rows) // 2]
            for k, v in med.items():
                r.setdefault(k, v)
    g = lambda k: r.get(k) if isinstance(r.get(k), float) else None
    t = g("GpuTime")
    xve = {"active_pct": g("XVE_ACTIVE"), "stalled_pct": g("XVE_STALL"),
           "occupancy_pct": g("XVE_THREADS_OCCUPANCY_ALL"),
           "alu0_active_pct": g("XVE_INST_EXECUTED_ALU0_ALL_UTILIZATION"),
           "alu1_active_pct": g("XVE_INST_EXECUTED_ALU1_ALL_UTILIZATION"),
           "alu_xmx_overlap_pct": g("XVE_PIPE_ALU0_AND_ALU2_ACTIVE")}
    if xve["active_pct"] is not None and xve["stalled_pct"] is not None:
        xve["idle_pct"] = max(0.0, 100 - xve["active_pct"] - xve["stalled_pct"])
    if eus and rate and g("XVE_INST_EXECUTED_ALU2_ALL") is not None and g("GpuCoreClocks"):
        xve["xmx_active_pct"] = 100 * g("XVE_INST_EXECUTED_ALU2_ALL") / (eus * rate * g("GpuCoreClocks"))
    ins = {"alu0": g("XVE_INST_EXECUTED_ALU0_ALL"), "alu1": g("XVE_INST_EXECUTED_ALU1_ALL"),
           "xmx": g("XVE_INST_EXECUTED_ALU2_ALL"), "send": g("XVE_INST_EXECUTED_SEND_ALL"),
           "control": g("XVE_INST_EXECUTED_CONTROL_ALL")}
    st = {"instruction_fetch_pct": g("XVE_STALL_INSTFETCH"), "barrier_pct": g("XVE_STALL_BARRIER"),
          "sbid_pct": g("XVE_STALL_SBID"), "dist_or_acc_pct": g("XVE_STALL_ALUWR"),
          "send_pct": g("XVE_STALL_SENDWR"), "pipe_pct": g("XVE_STALL_PIPESTALL"),
          "control_pct": g("XVE_STALL_CONTROL")}
    mem = {}
    if t:
        if g("L3_HIT") is not None and (g("L3_HIT") + (g("L3_MISS") or 0)):
            mem["l3_hit_rate_pct"] = 100 * g("L3_HIT") / (g("L3_HIT") + (g("L3_MISS") or 0))
        if g("L3_BYTE_READ") is not None:
            mem["l3_bandwidth_gbs"] = (g("L3_BYTE_READ") + (g("L3_BYTE_WRITE") or 0)) / t
        if g("SLM_BYTE_READ") is not None:
            mem["slm_bandwidth_gbs"] = (g("SLM_BYTE_READ") + (g("SLM_BYTE_WRITE") or 0)) / t
        if g("LOAD_STORE_CACHE_ACCESS"):
            mem["lsc_miss_ratio_pct"] = 100 - 100 * (g("LOAD_STORE_CACHE_HIT") or 0) / g("LOAD_STORE_CACHE_ACCESS")
        if g("GPU_MEMORY_BYTE_READ") is not None:
            mem["dram_bandwidth_gbs"] = (g("GPU_MEMORY_BYTE_READ") + (g("GPU_MEMORY_BYTE_WRITE") or 0)) / t
    clean = lambda d: {k: (int(v) if k in ins and v is not None else round(v, 2))
                       for k, v in d.items() if v is not None}
    out = {"kernel": kernel, "full_profile_path": ",".join(files),
           "xve": clean(xve), "instructions": {k: int(v) for k, v in ins.items() if v is not None},
           "stalls": clean(st), "memory": clean(mem),
           "stalls_note": "vtune-lite -q; stall %s are per-reason shares of stalled thread time and "
                          "overlap (they do not sum to 100)."}
    return {k: v for k, v in out.items() if v != {}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("metrics", nargs="+")
    ap.add_argument("--hw-profile", help="write a verify hw_profile JSON (needs --kernel)")
    ap.add_argument("--eus", type=int)
    ap.add_argument("--xmx-events-per-eu-clk", type=float)
    ap.add_argument("--kernel", default="")
    ap.add_argument("--all-instances", action="store_true",
                    help="default: median-time instance per kernel")
    ap.add_argument("--raw", default="", help="extra raw columns to print")
    a = ap.parse_args()
    if a.hw_profile:
        import json
        prof = hw_profile(a.metrics, a.kernel, a.eus, a.xmx_events_per_eu_clk)
        json.dump(prof, open(a.hw_profile, "w"), indent=1)
        print(json.dumps(prof, indent=1))
        return 0
    rows = [(n, i, r) for f in a.metrics for n, i, r in parse(f) if a.kernel in n]
    if not a.all_instances:
        by = OrderedDict()
        for n, i, r in rows:
            by.setdefault(n, []).append((n, i, r))
        rows = [sorted(v, key=lambda x: x[2].get("GpuTime", 0))[len(v) // 2] for v in by.values()]
    raw = [c for c in a.raw.split(",") if c]
    for n, i, r in rows:
        d = derive(r)
        cells = [f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items()]
        cells += [f"{c}={r.get(c)}" for c in raw]
        print(f"{short(n)} #{i}: " + " ".join(cells))


if __name__ == "__main__":
    sys.exit(main())
