#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Hardware validation of the xe fault attribution on a Linux box with an Intel GPU (xe driver), no root needed.

  python run_cases.py --bin ./pf_sycl [--host user@box]      # --bin built from tests/repro_pf_sycl.cpp (icpx -fsycl)

Run it in a shell where the oneAPI runtime is loaded (setvars.sh) and the user can read the kernel journal (adm group).
Each case runs the repro under run_with_trace.sh, then xe_fault.py on the fresh journal with --pid/--since; it checks the
verdict. A faulting case leaves one GPU reset in the journal (harmless, process-local). Exit 0 = every case passed.
"""
import argparse, json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import watch_proc  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", ".laiath", "scripts"))
import laiath_tmp  # noqa: E402
# mode -> (expected: substring of the verdict of the fault of THIS pid, or None = no fault of this pid)
CASES = {
    "ok": None,                            # in-bounds write: no fault
    "uaf": None,                           # freed VA stays mapped on xe: no fault (documents the limit)
    "oob": "OUT-OF-BOUNDS",                # 256 MiB past the last buffer
    "under": "before the start",           # 4 MiB below the lowest buffer
    "wild": "WILD pointer",                # 0xdead0000, nothing mapped within 1 GiB
    "null": "WILD pointer",                # nullptr
    "oobread": "[read,",                   # the same overrun as oob, but a read fault
    "uafbig": "USE-AFTER-FREE",            # a 1 GiB buffer really freed (a 4 MiB one stays mapped: `uaf`)
}


def run_case(mode, binary, tmp, host, keep, every):
    trace = os.path.join(tmp, mode + ".jsonl")
    t0 = time.time()
    outf = os.path.join(tmp, mode + ".out")
    with open(outf, "wb") as fo:
        p = subprocess.Popen([os.path.join(HERE, "run_with_trace.sh"), "-o", trace, "--", binary, mode],
                             stdout=fo, stderr=subprocess.STDOUT)
        # No time limit. Every `every` seconds look at the process (watch_proc.probe): executing, waiting or suspected hung.
        # A suspected hang is reported with its stack saved, and the process is left running: what to do next is the
        # caller's call (keep waiting, dump, debug, or kill). Ctrl-C saves the stack first, then kills.
        try:
            while True:
                try:
                    p.wait(timeout=every)
                    break
                except subprocess.TimeoutExpired:
                    r = watch_proc.probe(p.pid, trace, 5.0, keep)
                    print("  [%s %ds] %s" % (mode, time.time() - t0, " ".join("%s=%s" % kv for kv in r.items())), flush=True)
        except KeyboardInterrupt:
            r = watch_proc.probe(p.pid, trace, 1.0, keep)
            p.kill()
            p.wait()
            return 124, [], "INTERRUPTED: " + " ".join("%s=%s" % kv for kv in r.items())
    out = open(outf, "rb").read()
    time.sleep(4)                          # the journal line follows the reset by a moment
    js = os.path.join(tmp, mode + ".json")
    cmd = [sys.executable, os.path.join(HERE, "xe_fault.py"), "--trace", trace, "--since", str(t0 - 1), "--pid", str(p.pid), "--json", js]
    if host:
        cmd += ["--host", host]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rows = json.load(open(js)) if os.path.isfile(js) else []
    mine = [x for x in rows if x.get("attributed")]
    return r.returncode, mine, out.decode("utf-8", "replace")[-300:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--host", help="[user@]host whose journal to read when it is not this machine (pids then are host pids)")
    ap.add_argument("--only", action="append", choices=sorted(CASES))
    ap.add_argument("--report-every", type=float, default=30, help="seconds between looks at a still-running case (not a limit)")
    ap.add_argument("--hang-dir", default="xe_fault_hang", help="where the stack of a hung case is written (kept)")
    a = ap.parse_args()
    bad = 0
    with tempfile.TemporaryDirectory(dir=str(laiath_tmp.run_root())) as tmp:
        for mode in a.only or CASES:
            rc, mine, tail = run_case(mode, os.path.abspath(a.bin), tmp, a.host, a.hang_dir, a.report_every)
            want = CASES[mode]
            if rc == 124:
                ok, why = False, "INTERRUPTED (stack kept): " + tail.strip()[:230]
                tail = ""
            elif rc != 0:
                ok, why = False, "xe_fault.py exit %d (journal unreadable?)" % rc
            elif want is None:
                ok, why = not mine, "unexpected attributed fault: %s" % [m["verdict"] for m in mine]
            else:
                v = mine[0]["verdict"] if mine else "(no attributed fault)"
                ok, why = want in v and "[" in v.rsplit("]", 1)[0], v   # verdict also carries [access, type, level]
                if ok and not mine[0]["kernels"]:
                    ok, why = False, "no kernel candidates: " + v
            print("%-5s %s  %s" % (mode, "PASS" if ok else "FAIL", "" if ok else why + " | " + tail.strip()[-120:]))
            bad += not ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
