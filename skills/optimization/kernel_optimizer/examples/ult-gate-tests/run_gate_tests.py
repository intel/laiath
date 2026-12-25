#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""End-to-end regression for the golden ULT's DEFAULT tolerance policy:

    per-element ABS-or-REL gate with <=3% outlier allowance
    + MANDATORY no-NaN/Inf on candidate and reference

Pipeline: gen_ult_config.py generates ult_config.h + ult_compare.h for a
default-tolerance contract -> test_gate.cpp compiles against the GENERATED
header -> the 9 case bins (see gen_cases.py) run through the generated gate
-> every verdict must match the expected table. This is the standing proof
that the default policy is reliable on real-shaped data and that the dual
regime (large-magnitude judged relative, small-magnitude judged absolute)
plus the 3% allowance behave exactly as designed.

Prereqs (Windows): icx from a oneAPI compiler install; MSVC lib + WinKits
lib on disk for the CRT. Adjust the env detection below only if your
toolchain lives elsewhere.

Usage:  python run_gate_tests.py          (uses this directory as workdir)
        python run_gate_tests.py --work <dir>   (default: a dir under the checkout's temp root,
                                                 never the system temp)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
KO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

ONAPI_DEFAULT = r"C:\Program Files (x86)\Intel\oneAPI"
MSVC_DEFAULT = r"C:\Program Files\Microsoft Visual Studio\2022\Community" \
    r"\VC\Tools\MSVC"
WKITS_DEFAULT = r"C:\Program Files (x86)\Windows Kits\10\Lib"


def _tmp_root():
    """Temp root, never the system temp dir (SDL): <LAIATH checkout>/.laiath/tmp/run when this file sits in a LAIATH
    checkout, else <kernel_optimizer checkout>/.tmp/run (a copy outside both: .tmp/run next to this file)."""
    here = d = os.path.dirname(os.path.abspath(__file__))
    ko = None
    while True:
        if os.path.isfile(os.path.join(d, ".laiath", "scripts", "laiath_tmp.py")):
            base = os.path.join(d, ".laiath", "tmp", "run")
            break
        if ko is None and os.path.isfile(os.path.join(d, "workflow", "kernel_optimizer.workflow.js")):
            ko = d
        if os.path.dirname(d) == d:
            base = os.path.join(ko or here, ".tmp", "run")
            break
        d = os.path.dirname(d)
    os.makedirs(base, exist_ok=True)
    return base


def find_msvc_lib():
    if not os.path.isdir(MSVC_DEFAULT):
        return None
    vers = sorted(os.listdir(MSVC_DEFAULT), reverse=True)
    for v in vers:
        p = os.path.join(MSVC_DEFAULT, v, "lib", "x64")
        if os.path.isdir(p):
            return p
    return None


def find_winkits_lib():
    if not os.path.isdir(WKITS_DEFAULT):
        return None
    vers = sorted(os.listdir(WKITS_DEFAULT), reverse=True)
    for v in vers:
        ucrt = os.path.join(WKITS_DEFAULT, v, "ucrt", "x64")
        um = os.path.join(WKITS_DEFAULT, v, "um", "x64")
        if os.path.isdir(ucrt) and os.path.isdir(um):
            return ucrt, um
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=None, help="work dir (default: under the checkout temp root),"
                                                " kept on failure")
    ap.add_argument("--onapi", default=ONAPI_DEFAULT)
    args = ap.parse_args()

    work = args.work or tempfile.mkdtemp(prefix="ult_gate_tests_", dir=_tmp_root())
    os.makedirs(work, exist_ok=True)
    print(f"work dir: {work}")

    # ---- 1. generate ult_config.h + ult_compare.h (default tolerance) -----
    meta = {
        "kernel": {"name": "gate_tests", "op_kind": "gemm"},
        "io_buffers": {
            "input_bins": [],
            "output_bins": [{
                "name": "output", "shape": [4096], "dtype": "bfloat16",
                "path": os.path.join(work, "bins", "1_identical", "ref.bin"),
            }],
        },
    }
    meta_path = os.path.join(work, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    r = subprocess.run(
        [sys.executable, os.path.join(KO_ROOT, "workflow", "tools",
                                      "gen_ult_config.py"),
         meta_path, "--warmup", "1", "--iters", "1", "--l3-bytes", "16777216",
         "--out-dir", work], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        sys.exit("gen_ult_config.py failed")
    # sanity: default must be the abs-or-rel policy, not a stale dual gate
    cfg = json.loads(r.stdout)
    assert cfg["tol_gates"] == [["max_abs_err", 0.01], ["max_rel_err", 0.01]], \
        cfg["tol_gates"]
    print("generated ult_compare.h with default gates:",
          json.dumps(cfg["tol_gates"]))

    # ---- 2. case bins ------------------------------------------------------
    bins = os.path.join(work, "bins")
    r = subprocess.run([sys.executable, os.path.join(HERE, "gen_cases.py"),
                        bins], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(r.stderr or r.stdout)

    # ---- 3. compile driver against the GENERATED header -------------------
    icx = os.path.join(args.onapi, "compiler", "latest", "bin", "icx.exe")
    if not os.path.exists(icx):
        icx = os.path.join(args.onapi, "compiler", "2026.1", "bin", "icx.exe")
    if not os.path.exists(icx):
        sys.exit(f"icx not found under {args.onapi} -- pass --onapi")
    libs = [os.path.join(args.onapi, "compiler", "latest", "lib"),
            os.path.join(args.onapi, "compiler", "2026.1", "lib")]
    msvc = find_msvc_lib()
    if msvc:
        libs.append(msvc)
    wk = find_winkits_lib()
    if wk:
        libs.extend(wk)
    env = dict(os.environ)
    if libs:
        env["LIB"] = ";".join(libs) + ((";" + env["LIB"]) if env.get("LIB") else "")
    env["PATH"] = os.path.dirname(icx) + ";" + env["PATH"]
    exe = os.path.join(work, "test_gate.exe")
    r = subprocess.run([icx, "/nologo", "/EHsc", f"/I{work}",
                        os.path.join(HERE, "test_gate.cpp"), "/o", exe],
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        sys.exit("icx compile failed")

    # ---- 4. run the 9 cases -----------------------------------------------
    from gen_cases import CASES
    argv = [exe]
    for name, exp, _desc in CASES:
        argv += [os.path.join(bins, name, "cand.bin"),
                 os.path.join(bins, name, "ref.bin"),
                 "PASS" if exp else "FAIL"]
    r = subprocess.run(argv, capture_output=True, text=True)
    print(r.stdout)
    summary = [l for l in r.stdout.splitlines() if l.startswith("SUMMARY")]
    if not summary or r.returncode != 0:
        if args.work is None:
            print(f"(work kept at {work})")
        sys.exit(f"gate regression FAILED: {summary}")
    print("ALL", summary[0])
    if args.work is None:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()