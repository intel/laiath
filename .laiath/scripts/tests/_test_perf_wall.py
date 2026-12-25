#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Selftest for perf_wall.py (STAB-3 W1-W6, STAB-4a retest contract) and the freq_sampler CSV compat (no GPU).
Prints ALL OK."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str((HERE / "..").resolve()))
import perf_wall as pw  # noqa: E402
from perf_wall import freq_sampler as fs  # noqa: E402

SENS = ("gpu_reasons", "cpu_temp", "cpu_crit_c", "cpu_throttle", "pl1_tau_s")
TMP = HERE / ".." / ".." / "tmp"
TMP.mkdir(exist_ok=True)
C = {"rp0_mhz": 2500.0, "cpu_crit_c": 100.0}
# A Windows dir name cannot hold ':' (WinError 267): the fake sysfs uses intel-rapl_0 there and points perf_wall at it.
RAPL = "intel-rapl:0" if os.name != "nt" else "intel-rapl_0"
pw._TAU = pw._TAU.replace("intel-rapl:0", RAPL)


def mk(n, pl1=0, mhz=2500.0, thermal=0, temp=None, thr=None):
    """n rows; the first round(pl1*n) carry reason pl1, the first `thermal` carry reason thermal."""
    k = round(pl1 * n)
    return [{"t": float(i), "mhz": mhz, "reasons": {"pl1": i < k, "thermal": i < thermal},
             "cpu_temp_c": temp, "cpu_pkg_thr": None if thr is None else thr[min(i, len(thr) - 1)]}
            for i in range(n)]


def test_rules():
    r = pw.classify(mk(100, pl1=0.29, mhz=2408.0), C)
    assert r["wall"] == "power" and r["rules"] == ["P1"], r
    r = pw.classify(mk(100, pl1=0.09, mhz=2490.0), C)
    assert r["wall"] == "none" and r["rules"] == [], r
    # share high but clock at rp0: no wall (clock condition)
    assert pw.classify(mk(100, pl1=0.4, mhz=2500.0), C)["wall"] == "none"
    r = pw.classify(mk(100, thermal=5), C)
    assert r["wall"] == "thermal" and r["rules"] == ["T1"], r
    assert pw.classify(mk(100, thermal=4), C)["rules"] == []
    r = pw.classify(mk(10, thr=[7, 7, 8]), C)
    assert r["wall"] == "thermal" and r["rules"] == ["T2"], r
    # HOOK-CHANGE-TRIAGE 2026-12-20 mk(10, thr=[7]) is 10 samples with delta 0 (T2 evaluable, not fired); T2 is na only
    # with fewer than 2 counter samples (perf_wall.py T2 rule). verdict: TEST-WRONG
    assert "T2" in pw.classify(mk(1, thr=[7]), C)["na"]
    assert "T2" not in pw.classify(mk(10, thr=[7]), C)["rules"]
    r = pw.classify(mk(10, temp=98.0), C)
    assert r["wall"] == "thermal" and r["rules"] == ["T3"], r
    assert pw.classify(mk(10, temp=96.9), C)["rules"] == []
    r = pw.classify(mk(100, pl1=0.29, mhz=2408.0, temp=99.0), C)
    assert r["wall"] == "power+thermal", r
    r = pw.classify([], {})
    assert r["wall"] == "unknown" and r["na"] == ["P1", "T1", "T2", "T3"] and r["values"] == {}, r
    # a Windows-style row with no flags: still unknown
    assert pw.classify([{"t": 0.0, "mhz": 2000.0, "reasons": None}], {})["wall"] == "unknown"
    # one evaluable rule and none fired = none, others stay na
    r = pw.classify(mk(10), {})
    assert r["wall"] == "none" and r["na"] == ["P1", "T2", "T3"], r
    assert pw.THERMAL_SHARE is fs.THERMAL_SHARE


def test_formats():  # U7
    res = {"wall": "power", "rules": ["P1"], "na": [], "values": {}}
    assert pw.point_suffix(res, True) == " wall=power wall_rules=P1 retested=true"
    assert pw.point_suffix({"wall": "none", "rules": []}, False) == " wall=none wall_rules=- retested=false"
    wl = pw.wall_line(2, "low", "sib", 600.0, 700.0, 600.0, 690.0, pw.OUT_RECOVERED)
    assert wl == ("PERF_WALL v=2 req=2 kind=low rule=sib value=600 limit=700 first=600 retest=690 "
                  "outcome=recovered action=retested"), wl
    assert "action=" + pw.ACT_RETESTED in wl
    wm = pw.wall_line(2, "low", "sib", 600.0, 700.0, 600.0, 690.0, pw.OUT_RECOVERED, metric="decode")
    assert wm == wl.replace(" action=", " metric=decode action=") and pw.parse_kv(wm)["metric"] == "decode", wm
    assert pw.cool_line(1, 61.0, 12.5, 30.0) == "PERF_COOL v=2 req=1 start_c=61 waited_s=12.5 idle_s=30"
    assert pw.cool_line(1, None, 0, 0) == "PERF_COOL v=2 req=1 start_c=na waited_s=0 idle_s=0"
    s = pw.summary_line("retested", 2, 1, 1, 1, 0, 6, "partial", ["P1", "T3"], "no-rp0")
    assert s == ("PERF_WALL_SUMMARY v=2 state=retested low=2 recovered=1 still_low=1 power=1 thermal=0 requests=6 "
                 "sensors=partial na=P1,T3 reason=no-rp0"), s
    assert pw.parse_summary("noise\n" + s + "\n") == {
        "v": 2, "state": "retested", "low": 2, "recovered": 1, "still_low": 1, "power": 1, "thermal": 0,
        "requests": 6, "sensors": "partial", "na": "P1,T3", "reason": "no-rp0"}
    c = pw.summary_line("clean", 0, 0, 0, 0, 0, 6, "none", [], None)
    assert c.endswith("sensors=none na=- reason=-") and pw.parse_summary(c)["na"] == "-"
    v1 = "PERF_WALL_SUMMARY v=1 state=filtered power=2 thermal=1 excluded=3 retried=4 clean=5 requests=8"
    assert pw.parse_summary(v1) == {"v": 1, "state": "filtered", "power": 2, "thermal": 1, "excluded": 3,
                                    "retried": 4, "clean": 5, "requests": 8}
    assert pw.parse_summary(v1.replace("filtered", "ungraded"))["state"] == "ungraded"
    assert pw.parse_summary("PERF_WALL_SUMMARY v=3 state=clean") == {"state": "unknown", "reason": "version"}
    kv = pw.parse_kv("PERF_POINT req=1 tps=700 excluded=true")  # old v1 point: not graded
    assert pw.point_counts(kv) == (False, True)
    kv = pw.parse_kv("PERF_POINT req=1 tps=700" + pw.point_suffix(res, True))  # v2 point: always graded
    assert kv["retested"] == "true" and pw.point_counts(kv) == (True, False)
    line = pw.sensors_line({"gpu_reasons": "pl1,pl2", "cpu_temp": "hwmon:coretemp", "cpu_crit_c": 100.0,
                            "cpu_throttle": "package_throttle_count", "pl1_tau_s": 28.0})
    assert line == ("PERF_WALL_SENSORS v=2 gpu_reasons=pl1,pl2 cpu_temp=hwmon:coretemp cpu_crit_c=100 "
                    "cpu_throttle=package_throttle_count pl1_tau_s=28")
    na = {k: None for k in SENS}
    assert pw.sensors_line(na) == ("PERF_WALL_SENSORS v=2 gpu_reasons=na cpu_temp=na cpu_crit_c=na "
                                   "cpu_throttle=na pl1_tau_s=na")
    assert pw.cool_min_s(na) == 28.0 and pw.cool_min_s({"pl1_tau_s": 32.0}) == 32.0


def _w(root, rel, text):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _full(root, zone=False):
    """A fake sysfs with every source present."""
    _w(root, "class/drm/card0/device/tile0/gt0/freq0/throttle/reason_pl1", "0")
    if zone:
        _w(root, "class/thermal/thermal_zone0/type", "x86_pkg_temp")
        _w(root, "class/thermal/thermal_zone0/temp", "50000")
    else:
        _w(root, "class/hwmon/hwmon0/name", "coretemp")
        _w(root, "class/hwmon/hwmon0/temp1_input", "50000")
        _w(root, "class/hwmon/hwmon0/temp1_crit", "100000")
    _w(root, "devices/system/cpu/cpu0/thermal_throttle/package_throttle_count", "0")
    _w(root, f"class/powercap/{RAPL}/constraint_0_time_window_us", "28000000")


def test_sensors():  # U2 U4 U5 U6
    with tempfile.TemporaryDirectory(dir=str(TMP)) as td:  # empty tree: all None
        assert {k: v for k, v in pw.sensors(td).items() if k != "reason"} == {k: None for k in SENS}
    with tempfile.TemporaryDirectory(dir=str(TMP)) as td:
        _full(td)
        full = pw.sensors(td)
        assert full["gpu_reasons"] == "pl1" and full["cpu_crit_c"] == 100.0 and full["pl1_tau_s"] == 28.0, full
        assert full["cpu_throttle"] == "package_throttle_count" and full["cpu_temp"] == "hwmon:coretemp", full
        assert full["reason"] == "-"
    drop = {"gpu_reasons": "class/drm", "cpu_temp": "class/hwmon", "cpu_throttle": "devices",
            "pl1_tau_s": "class/powercap"}
    for key, rel in drop.items():  # each sensor missing alone
        with tempfile.TemporaryDirectory(dir=str(TMP)) as td:
            _full(td)
            shutil.rmtree(Path(td) / rel)
            s = pw.sensors(td)
            assert s[key] is None, (key, s)
            if key == "cpu_temp":
                assert s["cpu_crit_c"] is None
            others = [k for k in SENS if k not in (key, "cpu_crit_c")]
            assert all(s[k] is not None for k in others), (key, s)
            if key == "pl1_tau_s":
                assert pw.cool_min_s(s) == 28
    # classify: every rule na with its token
    r = pw.classify([], {})
    assert r["na_reason"] == {"P1": "no-gpu-reasons", "T1": "no-gpu-reasons", "T2": "no-pkg-thr",
                              "T3": "no-cpu-temp"}, r
    r = pw.classify(mk(10, temp=50.0), {"rp0_mhz": 2500.0})  # temps but no crit
    assert r["na_reason"] == {"T2": "no-pkg-thr", "T3": "no-crit"}, r
    r = pw.classify(mk(10), {})  # U5: rp0 absent
    assert r["na_reason"]["P1"] == "no-rp0" and "P1" in r["na"], r
    with tempfile.TemporaryDirectory(dir=str(TMP)) as td:  # U4: thermal zone source, critical trip point
        _full(td, zone=True)
        _w(td, "class/thermal/thermal_zone0/trip_point_0_type", "passive")
        _w(td, "class/thermal/thermal_zone0/trip_point_0_temp", "90000")
        _w(td, "class/thermal/thermal_zone0/trip_point_1_type", "critical")
        _w(td, "class/thermal/thermal_zone0/trip_point_1_temp", "105000")
        s = pw.sensors(td)
        assert s["cpu_temp"] == "thermal:x86_pkg_temp" and s["cpu_crit_c"] == 105.0, s
        r = pw.classify(mk(10, temp=103.0), {"rp0_mhz": 2500.0, "cpu_crit_c": s["cpu_crit_c"]})
        assert "T3" not in r["na"] and r["rules"] == ["T3"], r
    old = sys.platform  # U6: non-Linux
    sys.platform = "win32"
    try:
        s = pw.sensors("/sys")
    finally:
        sys.platform = old
    assert s["reason"] == "non-linux" and all(s[k] is None for k in SENS), s


def test_g1_and_low():  # U1 U3
    rows = [{"t": float(i), "mhz": 2000.0, "reasons": {}} for i in range(5)]  # CSV without reason_* columns
    r = pw.classify(rows, {"rp0_mhz": 2500.0})
    assert {"P1", "T1"} <= set(r["na"]) and r["na_reason"]["P1"] == "no-gpu-reasons", r
    assert "P1" not in r["values"] and "T1" not in r["values"], r
    recs = [{"req": i, "decode_tps": 100.0, "prefill_tps": 1000.0} for i in range(1, 7)]
    recs[2]["decode_tps"] = 85.0  # 0.85x -> low
    assert pw.low_requests(recs) == [(3, "decode_tps", 85.0, 100.0)]
    recs[2]["decode_tps"] = 95.0  # 0.95x -> not low
    assert pw.low_requests(recs) == []
    recs[2]["decode_tps"] = 85.0
    for r_ in recs:
        r_["prefill_tps"] = None  # prefill absent: only decode judged
    assert [x[1] for x in pw.low_requests(recs)] == ["decode_tps"]
    assert pw.low_requests(recs[:2]) == []  # fewer than 2 siblings
    assert pw.LOW_RATIO == 0.875


def test_foreign_logs():  # U7
    assert pw.parse_summary("PERF_RATIO x=1\n") == {"state": "unknown", "reason": "no-summary-line"}
    assert pw.parse_summary("PERF_WALL_SUMMARY v=2 state=clean")["state"] == "unknown"
    kv = pw.parse_kv("PERF_POINT req=1 tps=700 cpu_c=60")
    assert pw.point_counts(kv) == (True, False)


OLD_CSV = ("t,act,cur,reason_pl1,reason_pl2,reason_pl4,reason_prochot,reason_thermal,temp_mC\n"
           "1.0,2400,2400,1,0,0,0,0,60000\n1.1,2410,2410,1,0,0,0,0,61000\n"
           "1.2,2500,2500,0,0,0,0,0,62000\n1.3,0,0,0,0,0,0,0,\n")


def test_compat():
    with tempfile.TemporaryDirectory(dir=str(TMP)) as td:
        p = Path(td) / "old.csv"
        p.write_text(OLD_CSV)
        rows = fs.load_csv(str(p))
        assert len(rows) == 4 and all(r["cpu_temp_c"] is None and r["cpu_pkg_thr"] is None for r in rows)
        assert rows[0]["temp_c"] == 60.0 and rows[3]["temp_c"] is None and rows[1]["mhz"] == 2410.0
        state, share = fs.classify(rows)  # golden: pl1 share 0.5 -> PL1, thermal untouched
        assert state == "PL1" and share["pl1"] == 0.5 and share["thermal"] == 0.0, (state, share)
        new = OLD_CSV.replace("temp_mC\n", "temp_mC,cpu_temp_mC,cpu_pkg_thr\n")
        new = new.replace("60000\n", "60000,70000,5\n").replace("61000\n", "61000,71500,6\n")
        q = Path(td) / "new.csv"
        q.write_text(new)
        nr = fs.load_csv(str(q))
        assert nr[0]["cpu_temp_c"] == 70.0 and nr[1]["cpu_pkg_thr"] == 6.0 and nr[2]["cpu_temp_c"] is None
        assert pw.classify(nr, {"rp0_mhz": 2500.0})["rules"] == ["T2"]  # delta 6-5 = 1


if __name__ == "__main__":
    test_rules()
    test_formats()
    test_sensors()
    test_g1_and_low()
    test_foreign_logs()
    test_compat()
    print("ALL OK")
