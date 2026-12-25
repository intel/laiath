#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Power/thermal wall detection contract for perf requests (STAB-3, contract W1-W8; stdlib only).

The single home of: the sensor probe (W1), the rule table `RULES` and thresholds (W2), `classify` (W3),
and every PERF_WALL* / PERF_COOL line formatter and parser (W6). The driver imports it to detect, retry and
exclude wall requests (W4/W5); validation_status, epic and the monitor only parse its lines, never re-filter
(DA-9: one filter site; DA-10: one wall parser / threshold table, no copies).

A wall is a request window where the hardware, not the code, limited the clock, so the measured tok/s is not
comparable. A rule whose inputs are missing is `na`, never clean; no evaluable rule means state `unknown`.
"""
from __future__ import annotations

import glob
import os
import re
import statistics
import sys

_FS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "skills", "optimization",
                   "kernel_optimizer", "tools", "freq_sampler")
if _FS not in sys.path:
    sys.path.insert(0, _FS)
import freq_sampler  # noqa: E402  (ImportError here = "perf_wall cannot be imported": monitor shows n/a)

WALL_V = 2

# Retest rule (wall-simplify-plan.md sec. 1). A request is low when a metric is below LOW_RATIO x the median of its
# siblings; it is retested once after RETEST_IDLE_S idle. Reads no sensor.
LOW_RATIO = 0.875  # O2
RETEST_IDLE_S = 60.0  # idle before a retest; about 2x the Intel default PL1 tau
# Thermal start gate (O3): wait up to THERMAL_WAIT_S for the CPU to fall to THERMAL_START_C or to plateau
# (change <= THERMAL_PLATEAU_C over THERMAL_PLATEAU_S), then go on; no INFRA stop.
THERMAL_START_C = 60.0
THERMAL_WAIT_S = 900.0
THERMAL_PLATEAU_C = 1.0
THERMAL_PLATEAU_S = 60.0

# Owned action / outcome words of PERF_WALL lines (driver prints, monitor matches; closes F-A).
ACT_RETESTED = "retested"
OUT_RECOVERED = "recovered"
OUT_STILL_LOW = "still-low"

# W2 limits. Each is a tunable default; the driver exposes them as flags whose defaults are these constants.
# P1: ptl B-8k reqs 1-5 had PL1 share 0.29-0.47 at 2285-2419 MHz (rp0 2500) = wall; ptl A-8k reqs 2-3 had
#     share 0.08-0.09 at ~2490 MHz = no wall (verdict-ptl-1.md:23-38). 0.10 sits between, clock condition guards.
POWER_SHARE = 0.10
CLOCK_DROP = 0.97
# T1: same share freq_sampler.classify uses for a thermal window (single constant, imported).
THERMAL_SHARE = freq_sampler.THERMAL_SHARE
# T3: margin under TjMax (hwmon temp1_crit); a tunable default, driver flag --wall-tj-margin-c.
TJ_MARGIN_C = 3.0
DEFAULT_TAU_S = 28.0  # Intel default PL1 tau, used when the powercap constraint is unreadable

# (id, kind, signal, limit, source) -- the one documented rule table.
RULES = (
    ("P1", "power", "GPU pl1/pl2/pl4 share AND mean busy act MHz <= CLOCK_DROP x rp0", POWER_SHARE,
     "ptl B-8k vs A-8k rows"),
    ("T1", "thermal", "GPU thermal/prochot share", THERMAL_SHARE, "freq_sampler.classify"),
    ("T2", "thermal", "CPU package_throttle_count delta > 0", 0, "kernel counter"),
    ("T3", "thermal", "CPU package temp max >= cpu_crit_c - TJ_MARGIN_C", TJ_MARGIN_C, "hwmon temp1_crit"),
)

_GPU_GLOB = "/sys/class/drm/card*/device/tile0/gt0/freq0"
_TAU = "/sys/class/powercap/intel-rapl:0/constraint_0_time_window_us"


# ---------------------------------------------------------------- W1 sensors
def sensors(sys_root: str = "/sys") -> dict:
    """Probe the detection sources once; every unavailable one is None (printed `na`). Whole state is na off Linux."""
    out = {"gpu_reasons": None, "cpu_temp": None, "cpu_crit_c": None, "cpu_throttle": None, "pl1_tau_s": None,
           "reason": "-"}
    if not sys.platform.startswith("linux") and sys_root == "/sys":
        out["reason"] = "non-linux"
        return out
    hits = sorted(glob.glob(sys_root + _GPU_GLOB[len("/sys"):]))
    if hits:
        names = [os.path.basename(p)[len("reason_"):] for p in sorted(glob.glob(hits[0] + "/throttle/reason_*"))]
        out["gpu_reasons"] = ",".join(names) or None
    src = freq_sampler.cpu_temp_source(sys_root)
    if src["path"]:
        out["cpu_temp"] = src["label"]
        crit = freq_sampler._rd(os.path.dirname(src["path"]) + "/temp1_crit")
        if crit.isdigit():
            out["cpu_crit_c"] = int(crit) / 1000.0
        elif str(src["label"]).startswith("thermal:"):  # G5: zone source -> its critical trip point
            zone = os.path.dirname(src["path"])
            for tp in sorted(glob.glob(zone + "/trip_point_*_type")):
                if freq_sampler._rd(tp) == "critical":
                    t = freq_sampler._rd(tp[:-len("_type")] + "_temp")
                    if t.isdigit():
                        out["cpu_crit_c"] = int(t) / 1000.0
                        break
    if freq_sampler._readable(sys_root + freq_sampler.CPU_PKG_THR[len("/sys"):]):
        out["cpu_throttle"] = "package_throttle_count"
    tau = freq_sampler._rd(sys_root + _TAU[len("/sys"):])
    if tau.isdigit():
        out["pl1_tau_s"] = int(tau) / 1e6
    return out


def sensors_line(s: dict | None = None) -> str:
    s = sensors() if s is None else s
    f = lambda v: "na" if v is None else (f"{v:g}" if isinstance(v, float) else str(v))  # noqa: E731
    return (f"PERF_WALL_SENSORS v={WALL_V} gpu_reasons={f(s['gpu_reasons'])} cpu_temp={f(s['cpu_temp'])} "
            f"cpu_crit_c={f(s['cpu_crit_c'])} cpu_throttle={f(s['cpu_throttle'])} pl1_tau_s={f(s['pl1_tau_s'])}")


def cool_min_s(s: dict) -> float:
    """W5 default idle gap: the PL1 tau when readable, else the Intel default."""
    return s.get("pl1_tau_s") or DEFAULT_TAU_S


# ---------------------------------------------------------------- W3 classify
def classify(rows: list[dict], counters: dict | None = None, *, power_share: float = POWER_SHARE,
             thermal_share: float = THERMAL_SHARE, tj_margin_c: float = TJ_MARGIN_C) -> dict:
    """rows: freq_sampler.load_csv rows of one request window. counters: {"rp0_mhz", "cpu_crit_c",
    "pkg_thr_delta" (optional override of the row counter delta)}."""
    c = counters or {}
    flagged = [r for r in rows if isinstance(r.get("reasons"), dict) and r["reasons"]]  # G1
    busy = [r["mhz"] for r in flagged if r.get("mhz")]
    values: dict = {}
    fired: list = []
    na: list = []
    na_reason: dict = {}

    def share(keys):
        return max(sum(1 for r in flagged if r["reasons"].get(k)) / len(flagged) for k in keys)

    rp0 = c.get("rp0_mhz")
    if flagged and busy and rp0:  # P1
        v = share(("pl1", "pl2", "pl4"))
        values["P1"] = (round(v, 3), power_share)
        if v >= power_share and sum(busy) / len(busy) <= CLOCK_DROP * rp0:
            fired.append("P1")
    else:
        na.append("P1")
        na_reason["P1"] = "no-rp0" if flagged and busy else "no-gpu-reasons"
    if flagged:  # T1
        v = share(("thermal", "prochot"))
        values["T1"] = (round(v, 3), thermal_share)
        if v >= thermal_share:
            fired.append("T1")
    else:
        na.append("T1")
        na_reason["T1"] = "no-gpu-reasons"
    delta = c.get("pkg_thr_delta")
    if delta is None:
        thr = [r["cpu_pkg_thr"] for r in rows if r.get("cpu_pkg_thr") is not None]
        delta = thr[-1] - thr[0] if len(thr) >= 2 else None
    if delta is not None:  # T2
        values["T2"] = (delta, 0)
        if delta > 0:
            fired.append("T2")
    else:
        na.append("T2")
        na_reason["T2"] = "no-pkg-thr"
    temps = [r["cpu_temp_c"] for r in rows if r.get("cpu_temp_c") is not None]
    crit = c.get("cpu_crit_c")
    if temps and crit:  # T3
        limit = crit - tj_margin_c
        values["T3"] = (max(temps), limit)
        if max(temps) >= limit:
            fired.append("T3")
    else:
        na.append("T3")
        na_reason["T3"] = "no-cpu-temp" if not temps else "no-crit"
    kinds = {k for rid, k, *_ in RULES if rid in fired}
    if len(na) == len(RULES):
        wall = "unknown"
    elif not kinds:
        wall = "none"
    else:
        wall = "+".join(k for k in ("power", "thermal") if k in kinds)
    return {"wall": wall, "rules": fired, "na": na, "na_reason": na_reason, "values": values}


# ---------------------------------------------------------------- W6 lines
def _g(v) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def point_suffix(res: dict, retested: bool) -> str:
    """Appended to PERF_POINT (after cpu_c=)."""
    return f" wall={res['wall']} wall_rules={','.join(res['rules']) or '-'} retested={'true' if retested else 'false'}"


def wall_line(req: int, kind: str, rule: str, value, limit, first, retest, outcome: str, metric=None) -> str:
    """kind: power|thermal|power+thermal, or `low` when no rule fired or all are na; rule: P1.. or `sib`.
    metric (decode|prefill), when given, is the low metric this line describes (` metric=` before ` action=`)."""
    mk = f" metric={metric}" if metric else ""
    return (f"PERF_WALL v={WALL_V} req={req} kind={kind} rule={rule} value={_g(value)} limit={_g(limit)} "
            f"first={_g(first)} retest={_g(retest)} outcome={outcome}{mk} action={ACT_RETESTED}")


def cool_line(req: int, start_c, waited_s: float, idle_s: float) -> str:
    sc = "na" if start_c is None else _g(float(start_c))
    return f"PERF_COOL v={WALL_V} req={req} start_c={sc} waited_s={waited_s:g} idle_s={idle_s:g}"


def summary_line(state: str, low: int, recovered: int, still_low: int, power: int, thermal: int, requests: int,
                 sensors: str, na, reason) -> str:
    """state: retested when low > 0 else clean; sensors: ok|partial|none; na: rule ids (list or str)."""
    nas = na if isinstance(na, str) else ",".join(na)
    return (f"PERF_WALL_SUMMARY v={WALL_V} state={state} low={low} recovered={recovered} still_low={still_low} "
            f"power={power} thermal={thermal} requests={requests} sensors={sensors} na={nas or '-'} "
            f"reason={reason or '-'}")


_KV = re.compile(r"(\w+)=(\S*)")
_INT_KEYS_V1 = ("power", "thermal", "excluded", "retried", "clean", "requests")
_INT_KEYS = ("low", "recovered", "still_low", "power", "thermal", "requests")


def parse_kv(line: str) -> dict:
    return dict(_KV.findall(line))


def parse_summary(text: str) -> dict:
    """Last PERF_WALL_SUMMARY line of a log -> dict (v2, or v1 of old logs); missing / foreign version -> unknown."""
    lines = [ln for ln in text.splitlines() if "PERF_WALL_SUMMARY" in ln]
    if not lines:
        return {"state": "unknown", "reason": "no-summary-line"}
    kv = parse_kv(lines[-1])
    v = kv.get("v")
    if v not in ("1", "2"):
        return {"state": "unknown", "reason": "version"}
    out = {"v": int(v), "state": kv.get("state", "unknown")}
    try:
        for k in (_INT_KEYS if v == "2" else _INT_KEYS_V1):
            out[k] = int(kv[k])
    except (KeyError, ValueError):
        return {"state": "unknown", "reason": "malformed"}
    if v == "2":
        out["sensors"] = kv.get("sensors", "none")
        out["na"] = kv.get("na", "-")
        out["reason"] = kv.get("reason", "-")
    return out


def low_requests(records: list[dict], ratio: float = LOW_RATIO) -> list[tuple]:
    """records: [{req, decode_tps, prefill_tps}] (None = metric absent). Per record and metric, compare with the
    median of the other records holding that metric; [(req, metric, value, sib)] for value < ratio x sib.
    Fewer than 2 siblings -> nothing low."""
    out = []
    for r in records:
        for m in ("decode_tps", "prefill_tps"):
            v = r.get(m)
            sibs = [o[m] for o in records if o is not r and o.get(m) is not None]
            if v is None or len(sibs) < 2:
                continue
            sib = statistics.median(sibs)
            if v < ratio * sib:
                out.append((r["req"], m, v, sib))
    return out


def point_counts(kv: dict) -> tuple[bool, bool]:
    """(graded, excluded) of one parsed PERF_POINT: only an old v1 log's `excluded=true` point is not graded; a
    v2 point (retested=) and a point without wall keys are always graded."""
    excluded = kv.get("excluded") == "true"
    return (not excluded, excluded)
