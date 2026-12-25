#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Build and run ONE kernel_slot.cpp against every support shape case; gate each case.

    python3 workflow/tools/run_shape_cases.py --slot <dir>/kernel_slot.cpp \
        --cases-dir <RUN_DIR>/ult_cases --work <scratch>/shape_cases \
        [--device bmg] [--grf std|double] [--only name1,name2] [--exclude-prefix boundary_] [--timeout 900]

Contract: input_contract.schema.json `support_cases`, user_discipline.md Rule 14. The top-level
shape is the FOCUS case (the normal golden ULT under <RUN_DIR>/ult/); each support case has a
frozen golden ULT of its own, written by benchmark_agent:

    <cases-dir>/<name>/  ult_framework.cpp ult_config.h ult_config.json ult_compare.h
                         build.sh run_ult.sh manifest.json baseline.json

baseline.json = {"latency_ms": <baseline at this shape>, "timing_kind": ..., "source": ...} is
OPTIONAL: benchmark writes it when it could time the baseline at that shape (not eager_wall).

Boundary cases: benchmark_agent may add case directories named boundary_<axis><value> (the
edges of the serving range and the dispatch thresholds of the baseline, benchmark_agent.md
"Boundary cases"). verify_agent runs them only for a node whose design changes the launch grid
(design_result.grid_geometry_change); otherwise it passes --exclude-prefix boundary_.

For every case: copy the frozen files and THE SAME slot (byte-identical, sha256 printed) into
<work>/<name>/, `bash build.sh <device> <grf> kernel`, `bash run_ult.sh` (ZE_AFFINITY_MASK and
ULT_TIMEOUT_S come from the caller's environment), parse ULT_RESULT. A case passes when it builds,
the run reports ULT_SHAPE_CASE == <name>, correctness_passed is true, and -- only when the case
has a baseline -- latency_ms <= MAX_SLOWDOWN (1.5) x baseline. perf status per case:
  faster       latency < baseline
  slower_warn  baseline <= latency <= 1.5 x baseline   (a warning, the case still passes)
  too_slow     latency > 1.5 x baseline                (the case fails)
  no_baseline  no usable baseline.json                 (correctness only)

Slot check (before building): the slot must not read the focus shape from compile-time
constants -- ULT_IN_SIZES / ULT_OUT_SIZES / ULT_TOTAL_BUFFER_BYTES / ULT_RT_* / ult_case_name
outside comments fail it. Dynamic shapes come from ult_in_dim / ult_out_dim / ult_axis or from
the input data (e.g. seq_lens), as in serving; static shape keys may use the ULT_AXIS_* /
ULT_DIM_* constants gen_ult_config.py emits for them.

Prints per case:
  SHAPE_CASE name=<n> build=OK|FAIL correctness=PASS|FAIL|NA latency_ms=<x> baseline_ms=<y> perf=<status> pass=1|0
and SHAPE_SLOT_CHECK=OK|FAIL, SHAPE_CASES_SLOT_SHA256=<sha>, SHAPE_CASE_WARN lines, SHAPE_CASES_OK=1|0.
Writes <work>/shape_cases.json with the same data (verify_agent copies it into support_check).

Row invariance (optional; contract `kernel.row_invariance`, user_discipline.md Rule 9b):
  --row-invariance "x:out"  (inputs before the colon, outputs after; comma-separated)
  [--focus-dir <RUN_DIR>/ult]  (adds the focus case; its candidate outputs must come from the
                                same slot, i.e. run the focus ULT first)
For every pair of cases A, B whose listed inputs agree byte-for-byte on their first k = min(rows_A,
rows_B) rows (dim 0), the candidate outputs must agree byte-for-byte on their first k rows. This is
the "row r does not depend on how many rows are in the call" property a speculative-verify kernel
needs when the verify width changes from round to round; with it, the accuracy gate against the
m=1 kernel can be the default tolerance. Prints ROW_INVARIANCE pair=<A>,<B> rows=<k> PASS|FAIL
lines and ROW_INVARIANCE_OK=1|0|NA (NA = no pair shares a row prefix: build the case inputs as row
prefixes of one another). A declared check that FAILs or is NA fails SHAPE_CASES_OK.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

FROZEN = ("ult_framework.cpp", "ult_config.h", "ult_config.json", "ult_compare.h",
          "build.sh", "run_ult.sh", "build.bat")
MAX_SLOWDOWN = 1.5   # a support case may be at most 50% slower than its baseline (user_discipline.md Rule 14)
FORBIDDEN = ("ULT_IN_SIZES", "ULT_OUT_SIZES", "ULT_TOTAL_BUFFER_BYTES", "ULT_RT_", "ult_case_name")


def strip_comments(src):
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


def slot_check(src):
    code = strip_comments(src)
    return [t for t in FORBIDDEN if re.search(r"\b" + re.escape(t), code)]


def run(cmd, cwd, timeout):
    try:
        p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as e:
        return 124, (e.stdout or "") if isinstance(e.stdout, str) else ""


def _rows_bytes(path, shape, k):
    """First k rows (dim 0) of a raw row-major buffer, or None when unreadable."""
    if not shape or not os.path.isfile(path):
        return None
    size = os.path.getsize(path)
    row = size // shape[0] if shape[0] else 0
    if row == 0 or row * shape[0] != size:
        return None
    with open(path, "rb") as f:
        return f.read(row * k)


def row_invariance_check(spec, case_dirs):
    """spec "x:out"; case_dirs [(name, dir_with_ult_config.json)]. See module doc."""
    ins_s, _, outs_s = spec.partition(":")
    in_names = [x for x in ins_s.split(",") if x]
    out_names = [x for x in outs_s.split(",") if x]
    cases = []
    for name, d in case_dirs:
        cfg_p = os.path.join(d, "ult_config.json")
        if not os.path.isfile(cfg_p):
            print(f"ROW_INVARIANCE_WARN case={name} no ult_config.json in {d}")
            continue
        cfg = json.load(open(cfg_p))
        bufs = {b["name"]: b for b in cfg.get("buffers", [])}
        n_in = cfg.get("n_in", 0)
        in_names_all = [b["name"] for b in cfg.get("buffers", [])][:n_in]
        out_names_all = [b["name"] for b in cfg.get("buffers", [])][n_in:]
        ent = {"name": name, "ins": {}, "outs": {}, "rows": None}
        for n in in_names:
            if n in in_names_all:
                ent["ins"][n] = (cfg["in_paths"][in_names_all.index(n)], bufs[n]["shape"])
        for n in out_names:
            if n in out_names_all:
                ent["outs"][n] = (cfg["out_write_paths"][out_names_all.index(n)], bufs[n]["shape"])
        if len(ent["ins"]) != len(in_names) or len(ent["outs"]) != len(out_names):
            print(f"ROW_INVARIANCE_WARN case={name} missing a named buffer (have in={list(ent['ins'])} out={list(ent['outs'])})")
            continue
        ent["rows"] = min(sh[0] for _, sh in list(ent["ins"].values()) + list(ent["outs"].values()))
        cases.append(ent)
    pairs = []
    for i in range(len(cases)):
        for j in range(i + 1, len(cases)):
            A, B = cases[i], cases[j]
            k = min(A["rows"], B["rows"])
            if k <= 0:
                continue
            same_in = all(_rows_bytes(*A["ins"][n], k) is not None and
                          _rows_bytes(*A["ins"][n], k) == _rows_bytes(*B["ins"][n], k) for n in in_names)
            if not same_in:
                continue
            bad = [n for n in out_names
                   if _rows_bytes(*A["outs"][n], k) is None or _rows_bytes(*A["outs"][n], k) != _rows_bytes(*B["outs"][n], k)]
            pairs.append({"a": A["name"], "b": B["name"], "rows": k, "pass": not bad, "failed_outputs": bad})
            print(f"ROW_INVARIANCE pair={A['name']},{B['name']} rows={k} {'PASS' if not bad else 'FAIL outputs=' + ','.join(bad)}")
    if not pairs:
        print("ROW_INVARIANCE_OK=NA (no two cases share a row prefix of the listed inputs; build case inputs as row prefixes)")
        return {"ok": "NA", "pairs": []}
    ok = all(p["pass"] for p in pairs)
    print(f"ROW_INVARIANCE_OK={1 if ok else 0}")
    return {"ok": 1 if ok else 0, "pairs": pairs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", required=True)
    ap.add_argument("--cases-dir", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--device", default=None, help="default: the case manifest's device")
    ap.add_argument("--grf", default=None, help="default: the case manifest's grf")
    ap.add_argument("--only", default=None, help="comma-separated case names (impl iterations); verify runs all")
    ap.add_argument("--exclude-prefix", action="append", default=[],
                    help="skip case directories whose name starts with this prefix (repeatable; e.g. boundary_)")
    ap.add_argument("--timeout", type=int, default=1200, help="seconds per build and per run")
    ap.add_argument("--row-invariance", default=None, help='"in1,in2:out1,out2" (contract kernel.row_invariance)')
    ap.add_argument("--focus-dir", default=None, help="focus golden ULT dir (its ult_config.json), for row invariance")
    a = ap.parse_args()

    src = open(a.slot).read()
    sha = hashlib.sha256(src.encode()).hexdigest()
    bad = slot_check(src)
    print(f"SHAPE_SLOT_CHECK={'FAIL' if bad else 'OK'}" + (f" tokens={','.join(bad)}" if bad else ""))
    print(f"SHAPE_CASES_SLOT_SHA256={sha}")

    names = sorted(d for d in os.listdir(a.cases_dir) if os.path.isdir(os.path.join(a.cases_dir, d)))
    excluded = [n for n in names if any(n.startswith(p) for p in a.exclude_prefix)]
    names = [n for n in names if n not in excluded]
    if excluded:
        print(f"SHAPE_CASES_EXCLUDED={','.join(excluded)}")
    if a.only:
        want = [x for x in a.only.split(",") if x]
        missing = [x for x in want if x not in names]
        if missing:
            print(f"SHAPE_CASE_ERROR unknown case(s) {missing}; have {names}")
            print("SHAPE_CASES_OK=0")
            return 1
        names = want
    if not names:
        print(f"SHAPE_CASE_ERROR no case directories under {a.cases_dir}")
        print("SHAPE_CASES_OK=0")
        return 1

    results = []
    for n in names:
        cdir = os.path.join(a.cases_dir, n)
        wdir = os.path.join(a.work, n)
        os.makedirs(wdir, exist_ok=True)
        for f in FROZEN:
            if os.path.isfile(os.path.join(cdir, f)):
                shutil.copy2(os.path.join(cdir, f), os.path.join(wdir, f))
        shutil.copy2(a.slot, os.path.join(wdir, "kernel_slot.cpp"))
        man = {}
        if os.path.isfile(os.path.join(cdir, "manifest.json")):
            man = json.load(open(os.path.join(cdir, "manifest.json")))
        dev = a.device or man.get("device", "jit")
        grf = a.grf or man.get("grf", "std")
        base = {}
        if os.path.isfile(os.path.join(cdir, "baseline.json")):
            base = json.load(open(os.path.join(cdir, "baseline.json")))
        base_ms = base.get("latency_ms")
        if not (isinstance(base_ms, (int, float)) and base_ms > 0) or base.get("timing_kind") == "eager_wall":
            base_ms = None
        r = {"name": n, "build_ok": False, "correctness_passed": None, "latency_ms": None,
             "baseline_ms": base_ms, "baseline_timing_kind": base.get("timing_kind"),
             "perf_status": None, "passed": False, "evidence": ""}
        rc, out = run(["bash", "build.sh", dev, grf, "kernel"], wdir, a.timeout)
        open(os.path.join(wdir, "build.log"), "w").write(out)
        if rc != 0:
            r["evidence"] = f"build rc={rc}, see {wdir}/build.log"
        else:
            r["build_ok"] = True
            rc, out = run(["bash", "run_ult.sh"], wdir, a.timeout)
            open(os.path.join(wdir, "run.log"), "w").write(out)
            m = re.findall(r"ULT_RESULT:\s*(\{.*\})", out)
            case_seen = re.findall(r"ULT_SHAPE_CASE:\s*(\S+)", out)
            if not m:
                r["evidence"] = f"no ULT_RESULT (rc={rc}), see {wdir}/run.log"
            else:
                res = json.loads(m[-1])
                r["correctness_passed"] = bool(res.get("correctness_passed"))
                r["latency_ms"] = res.get("latency_ms")
                if case_seen and case_seen[-1] != n:
                    r["evidence"] = f"ULT reports case {case_seen[-1]!r}, expected {n!r} (wrong case directory)"
                elif not case_seen:
                    r["evidence"] = "ULT printed no ULT_SHAPE_CASE (ult_config.h not generated with --case)"
                else:
                    lat = r["latency_ms"]
                    if base_ms is None:
                        r["perf_status"] = "no_baseline"
                    elif not isinstance(lat, (int, float)):
                        r["perf_status"] = "too_slow"
                    elif lat < base_ms:
                        r["perf_status"] = "faster"
                    elif lat <= MAX_SLOWDOWN * base_ms:
                        r["perf_status"] = "slower_warn"
                    else:
                        r["perf_status"] = "too_slow"
                    r["evidence"] = f"run.log rc={rc}"
        r["passed"] = bool(r["build_ok"] and r["correctness_passed"] and r["perf_status"] in ("faster", "slower_warn", "no_baseline")
                           and not bad)
        corr = "NA" if r["correctness_passed"] is None else ("PASS" if r["correctness_passed"] else "FAIL")
        print(f"SHAPE_CASE name={n} build={'OK' if r['build_ok'] else 'FAIL'} correctness={corr} "
              f"latency_ms={r['latency_ms']} baseline_ms={base_ms} perf={r['perf_status']} "
              f"pass={int(r['passed'])}  {r['evidence']}")
        if r["perf_status"] == "slower_warn":
            print(f"SHAPE_CASE_WARN name={n} {r['latency_ms']} ms is slower than baseline {base_ms} ms "
                  f"({r['latency_ms'] / base_ms:.2f}x, within the {MAX_SLOWDOWN}x limit)")
        sys.stdout.flush()
        results.append(r)

    ok = (not bad) and all(r["passed"] for r in results)
    rowinv = None
    if a.row_invariance:
        dirs = [(r["name"], os.path.join(a.cases_dir, r["name"])) for r in results if r["passed"]]
        if a.focus_dir:
            dirs.insert(0, ("focus", a.focus_dir))
        rowinv = row_invariance_check(a.row_invariance, dirs)
        ok = ok and rowinv["ok"] == 1
    summary = {"slot_sha256": sha, "slot_check": {"ok": not bad, "tokens": bad}, "max_slowdown": MAX_SLOWDOWN,
               "cases": results, "subset": bool(a.only or excluded), "excluded": excluded,
               "row_invariance": rowinv, "ok": ok}
    os.makedirs(a.work, exist_ok=True)
    with open(os.path.join(a.work, "shape_cases.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"SHAPE_CASES_OK={1 if ok else 0}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
