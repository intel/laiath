#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Selftest for prefill_freq.py on recorded fixtures (no GPU). Prints `prefill_freq <row> ok`.

Fixtures: fixtures/prefill_freq/freq.csv is a 1-in-4 downsample of a real Linux sysfs capture (Xe3 PTL, unlocked,
7.7K-token prefill) cut to the prefill windows of base_run.log (baseline) and cand_run.log (optimized build);
win_checker.log and bench.csv are hand-written in the Windows checker / llm_bench formats."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
SCRIPT = (HERE / ".." / "prefill_freq.py").resolve()
FIX = HERE / "fixtures" / "prefill_freq"
PY = os.environ.get("PYTHON", sys.executable)


def cli(*args):
    return subprocess.run([PY, str(SCRIPT), *args], capture_output=True, text=True, timeout=60)


def row(name):
    print("prefill_freq %s ok" % name)


def _summary(td, log):
    w = Path(td) / (log + ".win.json")
    r = cli("windows", "--run-log", str(FIX / log))
    assert r.returncode == 0, r.stderr
    w.write_text(r.stdout)
    out = Path(td) / (log + ".pf.json")
    r = cli("summarize", "--freq-csv", str(FIX / "freq.csv"), "--windows", str(w), "--out", str(out))
    assert r.returncode == 0, r.stderr
    return out, json.loads(out.read_text())


def test_power_states():
    with tempfile.TemporaryDirectory() as td:
        _, base = _summary(td, "base_run.log")
        _, cand = _summary(td, "cand_run.log")
        # baseline: mostly PL1 at ~1.68 GHz; optimized build: PL1 at ~1.45 GHz, PL2 at ~1.7 GHz
        assert base["steady"]["power_state"] == "PL1", base["by_power_state"]
        assert 1600 <= base["steady"]["median_mhz"] <= 1750, base["steady"]
        assert cand["steady"]["power_state"] == "PL1" and 1400 <= cand["steady"]["median_mhz"] <= 1500, cand["steady"]
        assert 1650 <= cand["by_power_state"]["PL2"]["median_mhz"] <= 1750, cand["by_power_state"]
        for r in cand["requests"]:
            assert r["n_idle"] >= 0 and r["tok_s_per_ghz"] > 0, r
    row("power states")


def test_suggest():
    with tempfile.TemporaryDirectory() as td:
        pf, _ = _summary(td, "base_run.log")
        r = cli("suggest", "--prefill-freq", str(pf), "--compute-share", "0.9", "--allow-unlocked")
        assert r.returncode == 0, r.stderr
        c = json.loads(r.stdout)["clock"]
        assert c["power_state"] == "PL1" and c["clock_sensitive"] and c["allow_unlocked"], c
        assert c["source"] == "laiath-prefill-freq" and 1600 <= c["suggested_mhz"] <= 1750, c
        r = cli("suggest", "--prefill-freq", str(pf), "--compute-share", "0.5")
        assert json.loads(r.stdout)["clock"]["clock_sensitive"] is False and "memory-bound" in r.stderr
    row("suggest")


def test_ab():
    with tempfile.TemporaryDirectory() as td:
        b, _ = _summary(td, "base_run.log")
        c, _ = _summary(td, "cand_run.log")
        r = cli("ab", "--base", str(b), "--cand", str(c), "--roofline-tok-s", "4132", "--nominal-mhz", "2100")
        assert r.returncode == 0, r.stderr
        d = json.loads(r.stdout)
        assert "PL1" in d["shared_power_states"], d
        pl1 = {x["build"]: x for x in d["rows"] if x["power_state"] == "PL1"}
        assert pl1["speedup"]["tok_s"] > 1.4, pl1
        # the measured-clock percentage is above the nominal one when the clock is below 2100 MHz
        assert pl1["cand"]["pct_roofline_measured"] > pl1["cand"]["pct_roofline_nominal"], pl1
        # no shared state -> exit 1
        only = Path(td) / "only.json"
        only.write_text(json.dumps({"by_power_state": {"thermal": {"n": 1, "median_mhz": 1000, "median_tok_s": 1}}}))
        assert cli("ab", "--base", str(b), "--cand", str(only)).returncode == 1
    row("ab")


def test_windows_log_and_bench_csv():
    with tempfile.TemporaryDirectory() as td:
        r = cli("windows", "--bench-csv", str(FIX / "bench.csv"))
        assert r.returncode == 0, r.stderr
        w = json.loads(r.stdout)
        assert [x["id"] for x in w] == ["it1_p0", "it2_p0"], w  # warm-up and error rows dropped
        assert abs(w[0]["t_end"] - w[0]["t_beg"] - 1.0) < 1e-6 and round(w[0]["prefill_tok_s"]) == 7679
        wf = Path(td) / "w.json"
        wf.write_text(r.stdout)
        r = cli("summarize", "--windows-log", str(FIX / "win_checker.log"), "--windows", str(wf))
        assert r.returncode == 0, r.stderr
        d = json.loads(r.stdout)
        a, b = d["requests"]
        assert a["median_mhz"] == 2100 and b["median_mhz"] == 1950, (a, b)
        assert a["power_state"] == "unknown" and d["source"]["os"] == "windows"
    row("windows log + bench csv")


def test_memcheck():
    r = cli("memcheck", "--base-bytes", "1000", "--cand-bytes", "1500", "--scratch-bytes", "600")
    assert r.returncode == 0 and json.loads(r.stdout)["ok"], r.stdout
    r = cli("memcheck", "--base-bytes", "1000", "--cand-bytes", "5000", "--scratch-bytes", "600")
    assert r.returncode == 1 and "persistent" in r.stderr, r.stderr
    if sys.platform.startswith("linux"):
        r = cli("memcheck", "--pid", str(os.getpid()))
        assert r.returncode in (0, 2), r.stderr  # 2 = this process has no DRM fd
    row("memcheck")


def test_clients_smoke():
    if not sys.platform.startswith("linux"):
        return
    r = cli("clients", "--interval", "0.1")
    assert r.returncode == 0 and "active" in json.loads(r.stdout), r.stderr
    row("clients smoke")


if __name__ == "__main__":
    test_power_states()
    test_suggest()
    test_ab()
    test_windows_log_and_bench_csv()
    test_memcheck()
    test_clients_smoke()
