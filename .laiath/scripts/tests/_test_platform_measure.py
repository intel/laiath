#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for platform_measure.py on an authored sycl-ls --verbose fixture. Prints `platform_measure <row> ok`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
SCRIPT = (HERE / ".." / "platform_measure.py").resolve()
sys.path.insert(0, str((HERE / "..").resolve()))
PY = os.environ.get("PYTHON", sys.executable)

# Authored fixture (not captured from hardware): field names follow sycl-ls --verbose layout;
# "PCI express link" is an assumed key, unverified against a real device.
FIXTURE = """\
Platforms: 1
Platform [#1]:
    Version  : 1.6
    Name     : Intel(R) oneAPI Unified Runtime over Level-Zero
    Devices  : 2
        Device [#0]:
        Type       : cpu
        Name       : Intel(R) Core(TM) Ultra
        Max compute units : 16
        Global memory size: 64 GB
        Device [#1]:
        Type       : gpu
        Version    : 20.1.0
        Name       : Intel(R) Arc(TM) B580 Graphics
        Vendor     : Intel(R) Corporation
        Global memory size: 12 GB
        Max compute units : 160
        PCI express link  : Gen4 x8
"""
NO_FIELDS = FIXTURE.replace("        Global memory size: 12 GB\n", "").replace(
    "        Max compute units : 160\n", "").replace("        PCI express link  : Gen4 x8\n", "")


def expect(cond, msg):
    if not cond:
        print("FAIL: %s" % msg, file=sys.stderr)
        sys.exit(1)


def run(text, *extra):
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "sycl.txt"
        f.write_text(text, encoding="utf-8")
        return subprocess.run([PY, str(SCRIPT), "--id", "arc-b580", "--kind", "dGFX",
                               "--input", str(f), *extra],
                              capture_output=True, text=True)


def main():
    p = run(FIXTURE)
    expect(p.returncode == 0, "cli exit %s: %s" % (p.returncode, p.stderr))
    e = json.loads(p.stdout)
    expect(e.get("memory_gb") == 12.0, "memory_gb %r" % e.get("memory_gb"))
    expect(e.get("eu_count") == 160, "eu_count %r (cpu device must be skipped)" % e.get("eu_count"))
    expect(e.get("pcie_link") == "Gen4 x8", "pcie_link %r" % e.get("pcie_link"))
    q = json.loads(run(NO_FIELDS).stdout)
    for k in ("memory_gb", "eu_count", "pcie_link", "compute_tops", "bandwidth_gbs"):
        expect(k not in q, "%s must be absent, got %r" % (k, q.get(k)))
    expect(run(FIXTURE, "--device", "3").returncode == 2, "missing device must exit 2")
    print("platform_measure parse ok")

    expect(e["source"] == "tool", "source %r" % e["source"])
    import scope_validate as sv
    out = []
    sv._check([e], sv.SCHEMA["properties"]["platforms"], "platforms", out)
    expect(not out, "scope_validate rejected entry: %r" % (out,))
    bad = []
    sv._check([dict(e, kind="bogus")], sv.SCHEMA["properties"]["platforms"], "platforms", bad)
    expect(bad, "schema must reject a bad kind (check is live)")
    print("platform_measure schema ok")

    declare_fingerprint_tests()
    print("platform_measure fingerprint ok")

    quote_from_decision_tests()
    print("platform_measure quote-from-decision ok")

    quote_from_real_decision_tests()
    print("platform_measure quote-from-real-decision ok")


def declare_fingerprint_tests():
    import contextlib
    import io
    import platform_measure as pm

    saved = (pm.PLATFORMS_DIR, pm._check_fingerprint)
    try:
        with tempfile.TemporaryDirectory() as d:
            pdir = Path(d) / "platforms"
            pdir.mkdir()
            (pdir / "arc-b580.json").write_text("{}", encoding="utf-8")
            pm.PLATFORMS_DIR = pdir
            calls = []

            def go(stub, *extra, pid="arc-b580", exec_target="local"):
                def fake(i):
                    calls.append(i)
                    return stub()
                pm._check_fingerprint = fake
                calls.clear()
                task = Path(d) / "task"
                task.mkdir(exist_ok=True)
                err = io.StringIO()
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    rc = pm.declare(["--task", str(task), "--id", pid, "--os", "windows",
                                     "--exec", exec_target, "--quote", "q", *extra])
                row = (task / "platforms-input.json").read_text(encoding="utf-8")
                (task / "platforms-input.json").unlink()
                return rc, err.getvalue(), row

            def boom():
                raise RuntimeError("boom")

            rc0, e0, r0 = go(lambda: (0, "FINGERPRINT_OK"))
            expect(rc0 == 0 and "fingerprint: unchanged -> reuse the profile, skip platform_profile.py measure" in e0,
                   "rc0 line: %r" % e0)
            rc1, e1, r1 = go(lambda: (1, "FINGERPRINT_MISMATCH driver: a -> b"))
            expect(rc1 == 0 and "fingerprint: changed or untrusted -> re-run platform_profile.py measure --id arc-b580" in e1
                   and "FINGERPRINT_MISMATCH driver" in e1, "rc1 line: %r" % e1)
            rc2, e2, r2 = go(lambda: (2, "platform_profile: no profile"))
            expect(rc2 == 0 and "fingerprint: check failed (rc 2): platform_profile: no profile" in e2, "rc2 line: %r" % e2)
            rcx, ex, rx = go(boom)
            expect(rcx == 0 and "fingerprint: check failed (rc ?): boom" in ex, "exception line: %r" % ex)
            rcr, er, rr = go(lambda: (0, ""), exec_target="remote:box")
            expect(rcr == 0 and "fingerprint: not checked (remote target)" in er and not calls, "remote: %r %r" % (er, calls))
            rcn, en, _ = go(lambda: (0, ""), "--new-profile", pid="new-plat")
            expect(rcn == 0 and not calls and "fingerprint" not in en, "new profile must not check: %r %r" % (en, calls))
            expect(r0 == r1 == r2 == rx, "written row must be identical across check results")
            expect(json.loads(rr)[0]["exec_target"]["kind"] == "remote", "remote row written")
    finally:
        pm.PLATFORMS_DIR, pm._check_fingerprint = saved


def quote_from_decision_tests():
    """I-22: declare --measure takes the user's recorded answer as the quote (--quote-from-decision); --quote stays required otherwise."""
    import contextlib
    import io
    import platform_measure as pm

    saved = (pm.PLATFORMS_DIR, pm._decision_user_answer)
    try:
        with tempfile.TemporaryDirectory() as d:
            pdir = Path(d) / "platforms"
            pdir.mkdir()
            pm.PLATFORMS_DIR = pdir
            task = Path(d) / "task"
            task.mkdir()
            fx = Path(d) / "sycl.txt"
            fx.write_text(FIXTURE, encoding="utf-8")
            pm._decision_user_answer = lambda i: (("use the Linux box" if i == "d-1" else None),
                                                  (None if i == "d-1" else "decision %s has no recorded user answer" % i))

            def go(*extra):
                err = io.StringIO()
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    rc = pm.declare(["--task", str(task), "--id", "box", "--os", "linux", "--exec", "local", "--new-profile",
                                     *extra])
                return rc, err.getvalue()

            rc, e = go("--measure", "--kind", "iGFX", "--input", str(fx), "--quote-from-decision", "d-1")
            expect(rc == 0, "decision quote must declare: %r" % e)
            row = json.loads((task / "platforms-input.json").read_text(encoding="utf-8"))[0]
            expect(row["user_quote"] == "use the Linux box" and row["quote_decision"] == "d-1" and row["source"] == "tool",
                   "row %r" % row)
            expect(go("--measure", "--kind", "iGFX", "--input", str(fx), "--quote-from-decision", "d-9")[0] == 2,
                   "an unanswered decision must be refused")
            expect(go("--measure", "--kind", "iGFX", "--input", str(fx))[0] == 2, "no quote at all must be refused")
            expect(go("--quote-from-decision", "d-1")[0] == 2, "decision quote without --measure must be refused")
            expect(go("--quote", "q", "--measure", "--kind", "iGFX", "--input", str(fx), "--quote-from-decision", "d-1")[0] == 2,
                   "both quotes must be refused")
    finally:
        pm.PLATFORMS_DIR, pm._decision_user_answer = saved


def quote_from_real_decision_tests():
    """I-22 integration: a real decide.py ledger (record --escalate, then answer) feeds --quote-from-decision with no stub of
    _decision_user_answer; decide.py show takes the id as a positional argument."""
    import contextlib
    import io
    import platform_measure as pm

    decide = str(HERE.parent / "decide.py")
    saved_env = os.environ.get("CLAUDE_PROJECT_DIR")
    saved_dir = pm.PLATFORMS_DIR
    try:
        with tempfile.TemporaryDirectory() as d:
            proj = Path(d) / "proj"
            proj.mkdir()
            os.environ["CLAUDE_PROJECT_DIR"] = str(proj)
            env = dict(os.environ)
            rec = [sys.executable, "-I", decide, "record", "--session", "s-pm", "--id", "d-box", "--subject",
                   "May I use the Linux box for the platform measurement?", "--alt", "allow:use-the-box:R0", "--chosen", "allow",
                   "--tier", "T0", "--reason", "using a box needs the user's permission", "--revisit-trigger", "the user answers",
                   "--escalate", "--user-only-reason", "authorization", "--escalation-evidence",
                   "using a box needs the user's permission before it runs", "--no-pipeline-reason",
                   "an approval has no option set to compare"]
            p = subprocess.run(rec, capture_output=True, text=True, timeout=120, env=env, stdin=subprocess.DEVNULL)
            expect(p.returncode == 0, "decide.py record failed: %s" % (p.stdout + p.stderr)[-400:])
            pdir = Path(d) / "platforms"
            pdir.mkdir()
            pm.PLATFORMS_DIR = pdir
            task = Path(d) / "task"
            task.mkdir()
            fx = Path(d) / "sycl.txt"
            fx.write_text(FIXTURE, encoding="utf-8")

            def go(did):
                err = io.StringIO()
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    rc = pm.declare(["--task", str(task), "--id", "box", "--os", "linux", "--exec", "local", "--new-profile",
                                     "--measure", "--kind", "iGFX", "--input", str(fx), "--quote-from-decision", did])
                return rc, err.getvalue()

            rc, e = go("d-box")
            expect(rc == 2 and "no recorded user answer" in e, "an unanswered real decision must be refused: %r" % e)
            ans = [sys.executable, "-I", decide, "answer", "--session", "s-pm", "--id", "d-box", "--chosen", "use the Linux box"]
            p = subprocess.run(ans, capture_output=True, text=True, timeout=120, env=env, stdin=subprocess.DEVNULL)
            expect(p.returncode == 0, "decide.py answer failed: %s" % (p.stdout + p.stderr)[-400:])
            rc, e = go("d-box")
            expect(rc == 0, "a real answered decision must declare: %r" % e)
            row = json.loads((task / "platforms-input.json").read_text(encoding="utf-8"))[0]
            expect(row["user_quote"] == "use the Linux box" and row["quote_decision"] == "d-box", "row %r" % row)
    finally:
        pm.PLATFORMS_DIR = saved_dir
        if saved_env is None:
            os.environ.pop("CLAUDE_PROJECT_DIR", None)
        else:
            os.environ["CLAUDE_PROJECT_DIR"] = saved_env


if __name__ == "__main__":
    main()
