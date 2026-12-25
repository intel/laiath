#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V25: R-DLL isolation check (plan 18.7 V25, 18.11-18.15, DA-30, DA-31, DA-40, DA-42, DA-43).

Stdlib only; run from the checkout root; needs git and cargo on PATH, no GPU, no build.

Final line: MC-DLL-ISOLATION tree_mc=<n> defined_mc=<n> reverted_dirty=<n>
            rename_dirty=<n> scratch_unprefixed=<n> sc_tree_dirty=<n> verdict=PASS|FAIL
Before it, one MC-DLL-ISOLATION-DETAIL <count> <path-or-crate> <n> line per non-zero
contributor. Exit 0 PASS, 1 FAIL, 2 error (MC-DLL-ISOLATION error=<what>).

  --at <rev>     evaluate defined_mc and reverted_dirty at <rev>; other counts print skip
  --group <g>    rename-all | rename | revert | sc-tree: print only MC-DLL-ISOLATION-GROUP <g>=<n>

Exemptions (plan 18.14, 18.15): group 4 omits esimd_qwen4moe_moe_kq_decode.cpp (group 2 owns
it) and applies the KDLL-1b2 rewrite c->shared->ctx -> c->ctx to exactly two files; group 5
(sc_tree) checks every other file under laiath-kernels sycl/ and src/ against a closed table.
--group rename-all is meaningful at the KDLL-1b1 commit only (--group rename-all --at b32242568).
"""
import argparse
import os
import re
import subprocess
import sys

BASE = "1f5946a53"
KD2B = "9f4231088"
PRE = "c909df022"
K = "laiath/crates/laiath-kernels"
SYCL = K + "/sycl"

KD3_ONLY = [SYCL + "/esimd_qwen4moe_" + n + ".cpp" for n in (
    "gdn_core_decode", "gdn_inproj", "idx_attn_decode", "moe_decode",
    "moe_iq4_prefill", "moe_kq_prefill", "moe_q5k_decode", "moe_q5k_rows")]
KQ_DECODE = SYCL + "/esimd_qwen4moe_moe_kq_decode.cpp"
GLUE = ["laiath/crates/laiath-engine-base/src/model/forward/qwen4moe_%s.rs" % n
        for n in ("attn", "gdn", "moe", "prefill")] + [K + "/src/qwen4moe.rs"]
GLUE_RE = re.compile(
    r"_ep\b|\btp2\b|TP2|KV_STRIDE_TP2|MoeEp|\bebase\b|\bn_?local\b|\bep_for\b|"
    r"alloc_ep|moe_ep_rows|kv_row_stride|pool_row_stride|gdn_\w*_shape_ok")
DEFINED_RE = re.compile(
    r"\blaiath_mc_\w+|\bMoeEp\b|\bMcShared\b|\bMcCard\b|\bmc_peer\b|\blaiath_\w+_ep\b")
RENAME_TUS = [SYCL + "/" + n for n in (
    "onednn_ops.cpp", "prefill_gemm_quant.cpp", "element_wise_int4.cpp",
    "esimd_bf16w_matvec.cpp", "esimd_qwen4moe_hc_mix_decode.cpp",
    "esimd_qwen4moe_hc_mix_mrow.cpp", "esimd_qwen4moe_lm_head_rows.cpp",
    # esimd_qwen4moe_moe_kq_decode.cpp is omitted: group 2 owns it (end state R(9f4231088)).
    "esimd_qwen4moe_moe_kq_rows.cpp",
    "element_wise.cpp", "esimd_dequant_iq2.cpp", "esimd_qwen4moe_draft_head_q4r.cpp",
    "esimd_qwen4moe_draft_head_subset.cpp", "gpu_runtime_int4.cpp")]
# wp/KDLL-1b1.md rename map, applied in this order.
RENAME_MAP = [
    (re.compile(rb"\bDeviceContext\b"), b"LaiathExecCtx"),
    (re.compile(rb"\blaiath_mc_tls_ctx\b"), b"laiath_exec_tls_ctx"),
    (re.compile(rb"\blaiath_mc_ext\b"), b"laiath_exec_ext"),
    (re.compile(rb"\bLAIATH_MC_GUARD\b"), b"LAIATH_EXEC_CTX_GUARD"),
    (re.compile(rb"\blaiath_mc_guard_abort\b"), b"laiath_exec_guard_abort"),
    (re.compile(rb"\blaiath_internal_mc_flush_pending\b"),
     b"laiath_internal_exec_flush_pending"),
    (re.compile(rb"\blaiath_internal_mc_ctx_release\b"),
     b"laiath_internal_exec_ctx_release"),
    (re.compile(rb'"mc_device_ctx\.h"'), b'"exec_ctx.h"'),
]
# KDLL-1b2: McShared left LaiathExecCtx; same context object (DA-32), so these two files
# read c->ctx where c909df022 read c->shared->ctx.
POST_1B2 = (SYCL + "/prefill_gemm_quant.cpp", SYCL + "/esimd_bf16w_matvec.cpp")
CTX_REWRITE = (re.compile(rb"\bc->shared->ctx\b"), b"c->ctx")
MC_SYCL = "laiath/crates/laiath-multicard-kernels/sycl"
SCRATCH_RE = re.compile(rb'\blaiath_(?:exec_)?ctx_scratch\(\s*([^,)]*)')
SC_DIRS = (SYCL, K + "/src")
# Group 5 classes. "own" files are checked by another group (KD3_ONLY, KQ_DECODE,
# RENAME_TUS, GLUE entries under K/src).
SC_EXEMPT = (
    SYCL + "/gpu_runtime.cpp",   # KDLL-1b1/1b2, DA-32
    SYCL + "/exec_ctx.h",        # KDLL-1b1/1b2 header split
    SYCL + "/mock_kernels.cpp",  # KDLL-1b3, KDLL-RV stubs
    K + "/src/exec_ctx.rs",      # KDLL-1b2, FIX7
    K + "/src/lib.rs",           # KDLL-1b2/1b3 module lines
    K + "/src/gpu.rs",           # KDLL-1b3
)
SC_GONE = (
    SYCL + "/mc_peer.cpp",       # moved to the MC crate by KDLL-1b3
    SYCL + "/mc_device_ctx.h",   # KDLL-1b3
    K + "/src/mc_peer.rs",       # KDLL-1b3
)
# C-DET binding of laiath_set_prefill_onednn_deterministic (plan RT-3); its C entry lives in
# prefill_gemm_quant.cpp (group 4). Expected = c909df022 text.
SC_PRE = (K + "/src/onednn.rs",)


class Err(Exception):
    pass


def git(args, ok=(0,)):
    try:
        p = subprocess.run(["git"] + args, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE)
    except OSError as e:
        raise Err("git-missing:%s" % e)
    if p.returncode not in ok:
        raise Err("git-%s-rc%d:%s" % (args[0], p.returncode,
                                      p.stderr.decode("utf-8", "replace").strip()[:120]))
    return p


def show(rev, path):
    return git(["show", "%s:%s" % (rev, path)]).stdout


def norm(b):
    return b.replace(b"\r\n", b"\n")


def rename(b):
    for rx, rep in RENAME_MAP:
        b = rx.sub(rep, b)
    return b


def work(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def read_at(rev, path):
    """File text in working tree (rev None) or at rev; None if absent."""
    if rev is None:
        return work(path)
    p = git(["cat-file", "-e", "%s:%s" % (rev, path)], ok=(0, 128, 1))
    if p.returncode != 0:
        return None
    return show(rev, path)


def list_files(rev, root):
    if rev is None:
        out = []
        for d, _, fs in os.walk(root):
            for n in fs:
                out.append(os.path.join(d, n).replace(os.sep, "/"))
        return sorted(out)
    p = git(["ls-tree", "-r", "--name-only", rev, "--", root])
    return sorted(p.stdout.decode("utf-8", "replace").split("\n")[:-1]
                  if p.stdout else [])


def tree_mc(details):
    total = 0
    for args in (["-p", "laiath-engine", "--features", "sycl"],
                 ["-p", "laiath-engine-base"],
                 ["-p", "laiath-kernels", "--features", "sycl"]):
        try:
            p = subprocess.run(["cargo", "tree"] + args + ["-e", "normal", "--prefix", "none"],
                               cwd="laiath", stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as e:
            raise Err("cargo-missing:%s" % e)
        if p.returncode != 0:
            raise Err("cargo-tree-rc%d:%s" % (p.returncode,
                      p.stderr.decode("utf-8", "replace").strip()[:120]))
        n = 0
        for line in p.stdout.decode("utf-8", "replace").splitlines():
            tok = line.split(None, 1)[:1]
            if tok and tok[0] in ("laiath-multicard", "laiath-multicard-kernels"):
                n += 1
        if n:
            details.append(("tree_mc", "cargo-tree:" + " ".join(args), n))
        total += n
    return total


def defined_mc(rev, details):
    files = []
    for f in list_files(rev, SYCL):
        if f.endswith((".cpp", ".h", ".hpp")):
            files.append(f)
    for f in list_files(rev, K + "/src"):
        if f.endswith(".rs"):
            files.append(f)
    files.append(K + "/build.rs")
    total = 0
    for f in files:
        b = read_at(rev, f)
        if b is None:
            continue
        n = len(DEFINED_RE.findall(b.decode("utf-8", "replace")))
        if n:
            details.append(("defined_mc", f, n))
        total += n
    return total


def diff_args(rev, f):
    return [BASE] + ([rev] if rev else []) + ["--", f]


def group1(rev, details):
    total = 0
    for f in KD3_ONLY:
        p = git(["diff", "--quiet"] + diff_args(rev, f), ok=(0, 1))
        if p.returncode != 0:
            details.append(("reverted_dirty", f, 1))
            total += 1
    return total


def group2(rev, details):
    cur = read_at(rev, KQ_DECODE)
    if cur is None or norm(cur) != norm(rename(show(KD2B, KQ_DECODE))):
        details.append(("reverted_dirty", KQ_DECODE, 1))
        return 1
    return 0


def group3(rev, details):
    total = 0
    for f in GLUE:
        out = git(["diff", "-U0"] + diff_args(rev, f)).stdout.decode("utf-8", "replace")
        n = sum(1 for ln in out.splitlines()
                if ln.startswith("+") and not ln.startswith("+++") and GLUE_RE.search(ln[1:]))
        if n:
            details.append(("reverted_dirty", f, n))
            total += 1
    return total


def group4(rev, details):
    total = 0
    for f in RENAME_TUS:
        cur = read_at(rev, f)
        want = rename(show(PRE, f))
        if f in POST_1B2:
            want, k = CTX_REWRITE[0].subn(CTX_REWRITE[1], want)
            if k == 0:
                raise Err("ctx-rewrite-vacuous:" + f)
        if cur is None or norm(cur) != norm(want):
            details.append(("rename_dirty", f, 1))
            total += 1
    return total


def rename_all(rev, details):
    total = 0
    for f in list_files(rev, SYCL):
        name = f
        base_name = f
        if f.endswith("/exec_ctx.h"):
            base_name = f[:-len("exec_ctx.h")] + "mc_device_ctx.h"
        cur = read_at(rev, f)
        base = read_at(PRE, base_name)
        if base is not None and norm(cur) == norm(base):
            continue  # unchanged vs c909df022: not part of the check
        if base is None or norm(cur) != norm(rename(base)):
            details.append(("rename_all", name, 1))
            total += 1
    return total


def scratch_unprefixed(details, root=MC_SYCL):
    if not os.path.isdir(root):
        raise Err("scratch-root-missing:" + root)
    total = 0
    for f in list_files(None, root):
        if not f.endswith((".cpp", ".h", ".hpp")):
            continue
        n = 0
        for m in SCRATCH_RE.findall(work(f)):
            a = m.strip()
            if not a:
                continue  # `name()` with no argument is a prose mention (a real call needs 3 args)
            if a.startswith(b"const char"):
                continue  # declaration or definition
            if a.startswith(b'"'):
                n += 0 if a[1:].startswith(b"mc.") else 1
            else:
                n += 1  # non-literal key: fail closed
        if n:
            details.append(("scratch_unprefixed", f, n))
        total += n
    return total


def sc_class(path):
    if path in KD3_ONLY or path == KQ_DECODE or path in RENAME_TUS or path in GLUE:
        return "own"
    if path in SC_EXEMPT:
        return "exempt"
    if path in SC_GONE:
        return "gone"
    if path in SC_PRE:
        return "pre"
    return "base"


def sc_tree(details, root="."):
    total = 0
    for d in SC_DIRS:
        top = os.path.join(root, d)
        if not os.path.isdir(top):
            raise Err("sc-tree-root-missing:" + d)
        found = set()
        for dp, _, fs in os.walk(top):
            for n in fs:
                found.add(os.path.relpath(os.path.join(dp, n), root).replace(os.sep, "/"))
        paths = found | set(list_files(BASE, d)) | set(list_files(PRE, d))
        for f in sorted(paths):
            c = sc_class(f)
            if c in ("own", "exempt"):
                continue
            cur = work(os.path.join(root, f)) if f in found else None
            if c == "gone":
                bad = cur is not None
            else:
                ref = read_at(PRE if c == "pre" else BASE, f)
                bad = cur is None or ref is None or norm(cur) != norm(ref)
            if bad:
                details.append(("sc_tree", f, 1))
                total += 1
    return total


def emit(details):
    for c, p, n in details:
        print("MC-DLL-ISOLATION-DETAIL %s %s %d" % (c, p, n))


def main():
    sys.stdout.reconfigure(newline="\n")
    ap = argparse.ArgumentParser()
    ap.add_argument("--at")
    ap.add_argument("--group", choices=("rename-all", "rename", "revert", "sc-tree"))
    a = ap.parse_args()
    d = []
    try:
        if a.group:
            rev = a.at
            if a.group == "rename-all":
                n = rename_all(rev, d)
            elif a.group == "rename":
                n = group4(rev, d)
            elif a.group == "sc-tree":
                n = sc_tree(d)
            else:
                n = group1(rev, d) + group2(rev, d)
            emit(d)
            print("MC-DLL-ISOLATION-GROUP %s=%d" % (a.group, n))
            return 0 if n == 0 else 1
        if a.at:
            dm = defined_mc(a.at, d)
            rd = group1(a.at, d) + group2(a.at, d) + group3(a.at, d)
            emit(d)
            ok = dm == 0 and rd == 0
            print("MC-DLL-ISOLATION tree_mc=skip defined_mc=%d reverted_dirty=%d "
                  "rename_dirty=skip scratch_unprefixed=skip sc_tree_dirty=skip verdict=%s"
                  % (dm, rd, "PASS" if ok else "FAIL"))
            return 0 if ok else 1
        tm = tree_mc(d)
        dm = defined_mc(None, d)
        rd = group1(None, d) + group2(None, d) + group3(None, d)
        rn = group4(None, d)
        su = scratch_unprefixed(d)
        sc = sc_tree(d)
        emit(d)
        ok = tm == dm == rd == rn == su == sc == 0
        print("MC-DLL-ISOLATION tree_mc=%d defined_mc=%d reverted_dirty=%d "
              "rename_dirty=%d scratch_unprefixed=%d sc_tree_dirty=%d verdict=%s"
              % (tm, dm, rd, rn, su, sc, "PASS" if ok else "FAIL"))
        return 0 if ok else 1
    except Err as e:
        print("MC-DLL-ISOLATION error=%s" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
