#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ============================================================================
# curate_hw_profile.py -- turn verify's 3 VTune passes into hw_profile JSONs
# ============================================================================
# verify_agent runs THREE VTune passes against the single whole-kernel
# profile exe and exports each twice:
#   vtune_compute.csv / vtune_compute_ct.csv   (compute-extended)
#   vtune_stall.csv   / vtune_stall_ct.csv     (stall-sampling)
#   vtune_mem.csv     / vtune_mem_ct.csv       (global-memory-accesses)
# (.csv = -group-by=gpu-stack, the whole-kernel merged row; _ct.csv =
# -group-by=computing-task, one row per kernel = per phase for multi-phase
# solutions.)
#
# This script merges the three passes into the schema shape
# (workflow/contracts/hw_profile_full.schema.json) and writes:
#   <dir>/hw_profile_full.json        -- whole-kernel merged profile
#   <dir>/hw_profile_per_kernel.json  -- {"<kernel symbol>": {same shape}}
#                                        one entry per computing-task row,
#                                        including clEnqueueMemcpyINTEL and
#                                        [Outside any task] (verify curates
#                                        phase_profiles from the rows whose
#                                        kernel matches ult.phases symbols).
# It ALSO carries each kernel's VTune 'Computing Task:Average Time' /
# 'Instance Count' into the per-kernel file under "computing_task", which is
# the per-phase GPU-side latency source (verify.phase_profiles[i].perf).
#
# Usage:
#   python curate_hw_profile.py --dir <profile_dir> [--asm-dir <zebin_dump>]
#                                [--out <dir>/hw_profile_full.json]
# Missing CSVs are warned about and their sections omitted -- verify runs
# all three passes, so a missing pass is a signal worth reading.
# ============================================================================

import argparse
import csv
import json
import os
import re
import sys

PASS_FILES = {
    "compute": ("vtune_compute.csv", "vtune_compute_ct.csv"),
    "stall": ("vtune_stall.csv", "vtune_stall_ct.csv"),
    "mem": ("vtune_mem.csv", "vtune_mem_ct.csv"),
}

# VTune CSV field names vary between exports: quoted newlines ("GPU Memory
# Bandwidth\n GB/sec:Read" vs "GPU Memory Bandwidth, GB/sec:Read") and a
# stray comma in the same column's name. Collapse whitespace AND drop
# commas so lookups are robust against both variants.
def _norm_key(k):
    return re.sub(r"\s+", " ", k).replace(",", "").strip()

def _num(row, key, default=None):
    v = row.get(key)
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default

def _int(row, key, default=None):
    v = _num(row, key, default)
    return None if v is None else int(v)

def _read_csv(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = [dict((_norm_key(k), v) for k, v in r.items()) for r in reader]
    return rows

def _row_by_gpu_stack(rows):
    """Whole-kernel merged row: -group-by=gpu-stack CSV rows are named
    'GPU Stack 0'; take the first non-empty row."""
    if not rows:
        return None
    for r in rows:
        if any(v not in (None, "") for v in r.values()):
            return r
    return None

def _row_by_kernel(rows, symbol):
    """Per-kernel row from a _ct.csv whose kernel-name field contains the
    symbol (matches __phase<i> and mangled suffixes). The -group-by
    =computing-task export names its first column 'Computing Task' (NOT
    'GPU Stack' -- that is the -group-by=gpu-stack export's column)."""
    if not rows:
        return None
    for r in rows:
        name = r.get("Computing Task") or r.get("GPU Stack", "")
        if name and symbol in name:
            return r
    return None

# ---------------------------------------------------------------------------
# Section mappers: each returns the partial hw_profile_full shape from one
# pass's row, or {} when the pass/row is absent.
# ---------------------------------------------------------------------------
COMPUTE_XVE = {
    "XVE Array:Active(%)": "active_pct",
    "XVE Array:Stalled(%)": "stalled_pct",
    "XVE Array:Idle(%)": "idle_pct",
    "XVE Threads Occupancy(%)": "occupancy_pct",
    "XVE Pipelines:ALU0 and ALU1 active(%)": "alu0_alu1_active_pct",
    "XVE Pipelines:ALU0 and XMX active(%)": "alu0_xmx_active_pct",
    "XVE Pipelines:Multiple pipes active(%)": "multiple_pipes_active_pct",
    "XVE Pipelines:ALU0 active(%)": "alu0_active_pct",
    "XVE Pipelines:ALU1 active(%)": "alu1_active_pct",
    "XVE Pipelines:XMX active(%)": "xmx_active_pct",
}
COMPUTE_INST = {
    "XVE Instructions:Send Instructions": "send",
    "XVE Instructions:Control Instructions": "control",
    "XVE Instructions:ALU0 Instructions": "alu0",
    "XVE Instructions:ALU1 Instructions": "alu1",
    "XVE Instructions:XMX instructions": "xmx",
    "XVE Instructions:Barrier and Sync Instructions": "barrier_sync",
}
STALL_COLS = {
    "Stall Count:Instruction Fetch": "instruction_fetch_pct",
    "Stall Count:Synchronization": "barrier_pct",
    "Stall Count:SBID": "sbid_pct",
    "Stall Count:Dist or Acc": "dist_or_acc_pct",
    "Stall Count:Send": "send_pct",
    "Stall Count:Pipe": "pipe_pct",
    "Stall Count:Control": "control_pct",
    "Stall Count:Other": "other_pct",
}
MEM_COLS = {
    "GPU L3:Busy(%)": "l3_busy_pct",
    "GPU L3:Stalled(%)": "l3_stalled_pct",
    "GPU L3:SQ Full(%)": "l3_sq_full_pct",
    "GPU L3:Average Bandwidth GB/s:Read": "l3_bandwidth_read_gbs",
    "GPU L3:Average Bandwidth GB/s:Write": "l3_bandwidth_write_gbs",
    "GPU L3:Input Available(%)": "l3_input_available_pct",
    "GPU L3:Output Ready(%)": "l3_output_ready_pct",
    "GPU L3:Miss Ratio(%)": "l3_miss_ratio_pct",
    "TLB Misses": "l3_tlb_misses",
    "GPU Load Store Cache:Miss Ratio(%)": "lsc_miss_ratio_pct",
    "GPU Memory Bandwidth GB/sec:Read": "dram_bandwidth_read_gbs",
    "GPU Memory Bandwidth GB/sec:Write": "dram_bandwidth_write_gbs",
}

def _curate_compute(row):
    out = {}
    xve, inst = {}, {}
    for col, field in COMPUTE_XVE.items():
        v = _num(row, col)
        if v is not None:
            xve[field] = v
    for col, field in COMPUTE_INST.items():
        v = _int(row, col)
        if v is not None:
            inst[field] = v
    if xve:
        out["xve"] = xve
    if inst:
        out["instructions"] = inst
    return out

def _curate_stall(row):
    if not row:
        return {}
    counts = {}
    for col, field in STALL_COLS.items():
        v = _int(row, col)
        if v is not None:
            counts[field] = v
    # Denominator = sum of all 8 reasons PLUS 'Stall Count:Pixel Shader
    # Order' (a pixel-shader-only counter that still carries a few samples
    # on compute kernels) -- this matches the percentages the repo's
    # historical hw_profile files were normalized with, so new profiles
    # diff cleanly against them. Active samples are NOT part of the
    # denominator (it is a stall share, not a cycle share).
    ps_order = _int(row, "Stall Count:Pixel Shader Order") or 0
    denom = sum(counts.values()) + ps_order
    if denom <= 0:
        return {}
    return {"stalls": {k: round(v / denom * 100.0, 3) for k, v in counts.items()}}

def _curate_mem(row):
    out = {}
    mem = {}
    for col, field in MEM_COLS.items():
        v = _num(row, col)
        if v is not None:
            mem[field] = v
    slm_r = _num(row, "GPU Shared Local Memory:Average Bandwidth GB/s:Read")
    slm_w = _num(row, "GPU Shared Local Memory:Average Bandwidth GB/s:Write")
    if slm_r is not None or slm_w is not None:
        mem["slm_bandwidth_gbs"] = round((slm_r or 0.0) + (slm_w or 0.0), 3)
    miss = mem.get("l3_miss_ratio_pct")
    if miss is not None:
        mem["l3_hit_rate_pct"] = round(100.0 - miss, 3)
    if "l3_tlb_misses" in mem:
        mem["l3_tlb_misses"] = int(mem["l3_tlb_misses"])
    if mem:
        out["memory"] = mem
    ic_miss = _num(row, "GPU Instruction cache L3 Miss Ratio(%)")
    if ic_miss is not None:
        out["instruction_cache_miss_ratio_pct"] = ic_miss
    return out

# ---------------------------------------------------------------------------
# asm stats (optional --asm-dir): count dpas/mov/send/spill/fill in the
# ocloc-disassembled per-kernel .asm files.
# ---------------------------------------------------------------------------
ASM_MNEMONICS = {
    "dpas_count": re.compile(r"\b(?:dpas(?:[.\w]*)?)\b"),
    "mov_count": re.compile(r"\bmov\b"),
    "send_count": re.compile(r"\b(?:send|sends|sendc|sendsc)\b"),
    "spill_fill": re.compile(r"\b(?:spill|fill)\b"),
}

def _asm_file_matches(fn, kernel):
    """ocloc names the dumps '.text.<extern-C-symbol>[_mangled].asm' where
    the extern-C symbol is the kernel name's first '::'-token (e.g.
    'sdp_decode_paged_2phase__phase0'); the VTune computing-task name is
    that symbol plus '::{lambda...}::operator()...' suffixes. Match on the
    base symbol; also fall back to a plain substring match."""
    if kernel in fn:
        return True
    base = kernel.split("::")[0]
    return base in fn

def _curate_asm(asm_dir, kernel):
    if not asm_dir or not os.path.isdir(asm_dir):
        return {}
    for fn in os.listdir(asm_dir):
        if fn.endswith(".asm") and _asm_file_matches(fn, kernel):
            path = os.path.join(asm_dir, fn)
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
            out = {"asm_path": path}
            for field, rx in ASM_MNEMONICS.items():
                if field == "spill_fill":
                    continue
                out[field] = len(rx.findall(text))
            out["spill_fill_detected"] = bool(ASM_MNEMONICS["spill_fill"].search(text))
            return out
    return {}

def _curate_asm_whole(asm_dir):
    """Whole-kernel asm = aggregate over ALL .asm files in the dump dir
    (all phase kernels of a multi-phase solution live in the same zebin);
    asm_path points at the dump dir itself."""
    if not asm_dir or not os.path.isdir(asm_dir):
        return {}
    files = sorted(f for f in os.listdir(asm_dir) if f.endswith(".asm"))
    if not files:
        return {}
    out = {"asm_path": asm_dir}
    for field, rx in ASM_MNEMONICS.items():
        if field == "spill_fill":
            continue
        total = 0
        for fn in files:
            with open(os.path.join(asm_dir, fn), encoding="utf-8", errors="replace") as f:
                total += len(rx.findall(f.read()))
        out[field] = total
    out["spill_fill_detected"] = any(
        ASM_MNEMONICS["spill_fill"].search(open(os.path.join(asm_dir, fn), encoding="utf-8", errors="replace").read())
        for fn in files)
    return out

# ---------------------------------------------------------------------------
def merge_profile(passes, row_fn):
    """row_fn(pass_rows) -> the row to curate from each pass."""
    out = {}
    compute_row = None
    for pass_name, (_gpu_file, _ct_file) in PASS_FILES.items():
        rows = passes[pass_name]
        if rows is None:
            continue
        row = row_fn(rows)
        if row is None:
            continue
        if pass_name == "compute":
            compute_row = row
            out.update(_curate_compute(row))
        elif pass_name == "stall":
            out.update(_curate_stall(row))
        else:
            out.update(_curate_mem(row))
    # DRAM bandwidth: take it from the compute-extended row PREFERENTIALLY.
    # The global-memory-accesses pass reports the same columns but at
    # near-zero values (measured artifact on this platform); the compute
    # pass's numbers are the real ones. Overwrite whatever the mem pass
    # contributed.
    if compute_row is not None and "memory" in out:
        mem = out["memory"]
        for col, field in (("GPU Memory Bandwidth GB/sec:Read", "dram_bandwidth_read_gbs"),
                           ("GPU Memory Bandwidth GB/sec:Write", "dram_bandwidth_write_gbs")):
            v = _num(compute_row, col)
            if v is not None:
                mem[field] = v
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="profile dir with the 6 CSVs")
    ap.add_argument("--asm-dir", default=None, help="ocloc disasm output dir (optional)")
    ap.add_argument("--out", default=None, help="output hw_profile_full.json path")
    args = ap.parse_args()

    d = args.dir
    passes = {}
    missing = []
    for pass_name, (gpu_f, ct_f) in PASS_FILES.items():
        gpu = _read_csv(os.path.join(d, gpu_f))
        ct = _read_csv(os.path.join(d, ct_f))
        if gpu is None and ct is None:
            missing.append(pass_name)
            passes[pass_name] = None
        else:
            passes[pass_name] = {"gpu": gpu, "ct": ct}
    if missing:
        print(f"WARN: missing passes (their sections will be omitted): {', '.join(missing)}")

    whole = merge_profile(passes, lambda p: _row_by_gpu_stack(p.get("gpu")))
    whole_asm = _curate_asm_whole(args.asm_dir)
    if whole_asm:
        whole["asm"] = whole_asm

    per_kernel = {}
    for row in (passes.get("compute") or {}).get("ct") or []:
        name = row.get("Computing Task") or row.get("GPU Stack")
        if not name or name in ("GPU Stack 0", "[Outside any task]"):
            continue
        prof = {}
        for pass_name in ("compute", "stall", "mem"):
            p = passes.get(pass_name)
            if not p or not p.get("ct"):
                continue
            krow = _row_by_kernel(p["ct"], name)
            if krow is None:
                continue
            if pass_name == "compute":
                prof.update(_curate_compute(krow))
            elif pass_name == "stall":
                prof.update(_curate_stall(krow))
            else:
                prof.update(_curate_mem(krow))
        # computing-task perf facts (GPU-side per-instance latency)
        ct = {}
        for col, f in (("Computing Task:Total Time", "total_time_s"),
                       ("Computing Task:Average Time", "avg_time_s"),
                       ("Computing Task:Instance Count", "instance_count")):
            v = _num(row, col)
            if v is not None:
                ct[f] = int(v) if f == "instance_count" else v
        if ct:
            prof["computing_task"] = ct
        asm = _curate_asm(args.asm_dir, name)
        if asm:
            prof["asm"] = asm
        per_kernel[name] = prof

    if not whole and not per_kernel:
        print("ERROR: nothing to curate -- check --dir has the CSVs", file=sys.stderr)
        return 2

    out_path = args.out or os.path.join(d, "hw_profile_full.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(whole, f, indent=1)
    pk_path = os.path.join(os.path.dirname(out_path), "hw_profile_per_kernel.json")
    with open(pk_path, "w", encoding="utf-8") as f:
        json.dump(per_kernel, f, indent=1)
    print(f"wrote {out_path}")
    print(f"wrote {pk_path} ({len(per_kernel)} kernels)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
