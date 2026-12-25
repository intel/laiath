#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""GPU clock sampler + window summarizer (stdlib only, Linux and Windows logs).

Why: on a power-capped GPU the operating clock is NOT a constant. An unlocked
Xe3 PTL iGPU runs a long compute-bound phase at ~1.65-1.7 GHz while the PL2
(short-term) limit applies and drops to ~1.42-1.45 GHz once PL1 (long-term,
tau ~32 s) takes over; XMX-heavy code clocks lower than XVE-heavy code under
the same cap. A "% of roofline" or an A/B speedup without the clock actually
seen during the measured window is therefore not comparable. This tool gives
every measurement that clock.

Subcommands
  sample     Linux only: poll sysfs every --dt s into a CSV until --duration
             elapses, --stop-file appears, or SIGINT/SIGTERM.
               columns: t (unix s), act, cur, reason_* (0/1), temp_mC,
               cpu_temp_mC, cpu_pkg_thr (package throttle counter)
  summarize  Summarize samples inside one or more [t_beg, t_end] windows.
             Input is either a CSV from `sample`, or (--windows-log) a log
             written by <embargo>/tools/lock_freq_checker.ps1 -UtcTimestamps
             (lines `SAMPLE <elapsed_ms> <mhz> <utc_unix_s> [power_w]`).
             (Path legend: `<embargo>/...` is the repository-root `embargo/`
             mirror of internal-only kernel_optimizer files: `embargo/` in the
             standalone repo, `embargo/skills/optimization/kernel_optimizer/`
             from the LAIATH repository root. An open-source tree has no
             `embargo/`; such paths are then absent by design.)
             Windows come from --window T0 T1 (repeatable) or --windows-json
             (a list of {"id":..,"t_beg":..,"t_end":..}). No window = whole file.
             Output: one JSON object {"windows":[...], "overall":{...}}.

Power-state rule (per window; reason_* are the xe sysfs throttle flags):
  thermal  if reason_thermal (or prochot) is set on >= 5% of samples
  PL1      if reason_pl1 share >= 50%
  PL2      if reason_pl2 share >= 50%
  PL4      if reason_pl4 share >= 50%
  none     if every throttle share < 5%
  mixed    otherwise (a measurement straddling a tier change -- redo it)
  unknown  when the source has no throttle flags (Windows log without them)

act_freq reads 0 while the GT is in RC6 (idle); zero samples are dropped
before the clock statistics (they are still counted in n_idle).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import signal
import statistics
import sys
import time

POWER_KEYS = ("pl1", "pl2", "pl4", "thermal", "prochot")
# Share of samples with reason_thermal/prochot set that makes a window "thermal"; perf_wall rule T1 imports it.
THERMAL_SHARE = 0.05
CPU_PKG_THR = "/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count"


# ---------------------------------------------------------------- sampling
def freq0_dir(card: int | None) -> str:
    if card is not None:
        d = f"/sys/class/drm/card{card}/device/tile0/gt0/freq0"
        if not os.path.isdir(d):
            sys.exit(f"freq_sampler: {d} not found")
        return d
    hits = sorted(glob.glob("/sys/class/drm/card*/device/tile0/gt0/freq0"))
    if not hits:
        sys.exit("freq_sampler: no xe freq0 sysfs dir found (pass --card)")
    if len(hits) > 1:
        sys.exit("freq_sampler: several GPUs found, pass --card (see tools/xpu_card)")
    return hits[0]


def _rd(p: str) -> str:
    try:
        with open(p) as f:
            return f.read().strip()
    except OSError:
        return ""


def _readable(p: str) -> bool:
    try:
        int(_rd(p))
        return True
    except ValueError:
        return False


def _hwmon_temp(h: str) -> str | None:
    """temp1_input of a hwmon dir, else its first readable temp*_input; None when none parses as an int."""
    for p in [h + "/temp1_input"] + sorted(glob.glob(h + "/temp*_input")):
        if _readable(p):
            return p
    return None


def temp_source(sys_root: str = "/sys", card_dev: str | None = None) -> dict:
    """Pick the labelled temperature source: xe hwmon of the sampled card, coretemp, TCPU/x86_pkg_temp zone, none."""
    if card_dev:
        for h in sorted(glob.glob(card_dev + "/hwmon/hwmon*")):
            if _rd(h + "/name") == "xe":
                p = _hwmon_temp(h)
                if p:
                    return {"kind": "gpu", "label": "hwmon:xe", "path": p}
    for h in sorted(glob.glob(sys_root + "/class/hwmon/hwmon*")):
        if _rd(h + "/name") == "coretemp" and _readable(h + "/temp1_input"):
            return {"kind": "cpu-package", "label": "hwmon:coretemp", "path": h + "/temp1_input"}
    for z in sorted(glob.glob(sys_root + "/class/thermal/thermal_zone*")):
        ztype = _rd(z + "/type")
        if ztype in ("x86_pkg_temp", "TCPU") and _readable(z + "/temp"):
            return {"kind": "soc-proxy", "label": "thermal:" + ztype, "path": z + "/temp",
                    "note": "SoC CPU zone; the iGPU has no own sensor"}
    return {"kind": "none", "label": None, "path": None,
            "reason": "no xe/coretemp hwmon and no x86_pkg_temp/TCPU thermal zone"}


def cpu_temp_source(sys_root: str = "/sys") -> dict:
    """CPU package temperature source (coretemp hwmon, then x86_pkg_temp/TCPU zone); path None when absent."""
    src = temp_source(sys_root)
    return src if src["kind"] in ("cpu-package", "soc-proxy") else {"kind": "none", "label": None, "path": None}


def cmd_sample(a) -> int:
    base = freq0_dir(a.card)
    reasons = sorted(glob.glob(base + "/throttle/reason_*"))
    src = temp_source(card_dev=os.path.normpath(base + "/../../.."))
    temp_path = src["path"]
    cpu_path = cpu_temp_source()["path"]
    side = a.out + ".temp.json"
    with open(side + ".tmp", "w") as sf:
        json.dump(src, sf)
    os.replace(side + ".tmp", side)
    stop = {"flag": False}

    def _stop(*_):
        stop["flag"] = True
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    t_end = time.time() + a.duration if a.duration else None
    with open(a.out, "w", newline="") as f:
        f.write("t,act,cur," + ",".join(os.path.basename(r) for r in reasons)
                + ",temp_mC,cpu_temp_mC,cpu_pkg_thr\n")
        while not stop["flag"]:
            now = time.time()
            if t_end is not None and now >= t_end:
                break
            if a.stop_file and os.path.exists(a.stop_file):
                break
            f.write(f"{now:.4f},{_rd(base + '/act_freq')},{_rd(base + '/cur_freq')},"
                    + ",".join(_rd(r) for r in reasons) + ","
                    + (_rd(temp_path) if temp_path else "") + ","
                    + (_rd(cpu_path) if cpu_path else "") + "," + _rd(CPU_PKG_THR) + "\n")
            f.flush()
            time.sleep(a.dt)
    return 0


# ---------------------------------------------------------------- loading
def _num(v, div: float):
    """Float of a CSV cell divided by div; None for a missing column or empty/bad cell (old CSVs)."""
    try:
        return float(v) / div if v not in (None, "") else None
    except ValueError:
        return None


def load_csv(path: str) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                t = float(r["t"])
            except (KeyError, ValueError):
                continue
            act = r.get("act") or ""
            rows.append({
                "t": t,
                "mhz": float(act) if act else None,
                "reasons": {k[len("reason_"):]: r[k] == "1" for k in r if k and k.startswith("reason_")},
                "temp_c": float(r["temp_mC"]) / 1000.0 if r.get("temp_mC") else None,
                "power_w": None,
                "cpu_temp_c": _num(r.get("cpu_temp_mC"), 1000.0),
                "cpu_pkg_thr": _num(r.get("cpu_pkg_thr"), 1.0),
            })
    return rows


def load_windows_log(path: str) -> list[dict]:
    """lock_freq_checker.ps1 -UtcTimestamps: SAMPLE <elapsed_ms> <mhz> <utc_unix_s> [power_w]."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.split()
            if len(p) < 4 or p[0] != "SAMPLE":
                continue
            try:
                rows.append({"t": float(p[3]), "mhz": float(p[2]), "reasons": None, "temp_c": None,
                             "power_w": float(p[4]) if len(p) > 4 and p[4] not in ("", "na") else None})
            except ValueError:
                continue
    return rows


# ---------------------------------------------------------------- summary
def classify(rows: list[dict]) -> tuple[str, dict]:
    with_flags = [r for r in rows if r["reasons"] is not None]
    if not with_flags:
        return "unknown", {}
    n = len(with_flags)
    share = {}
    for k in POWER_KEYS:
        share[k] = sum(1 for r in with_flags if r["reasons"].get(k)) / n
    if share["thermal"] >= THERMAL_SHARE or share["prochot"] >= THERMAL_SHARE:
        return "thermal", share
    for k, name in (("pl1", "PL1"), ("pl2", "PL2"), ("pl4", "PL4")):
        if share[k] >= 0.5:
            return name, share
    if all(v < 0.05 for v in share.values()):
        return "none", share
    return "mixed", share


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if len(xs) == 1:
        return xs[0]
    i = q * (len(xs) - 1)
    lo = int(i)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def summarize(rows: list[dict], t0: float | None = None, t1: float | None = None, wid=None) -> dict:
    s = [r for r in rows if (t0 is None or r["t"] >= t0) and (t1 is None or r["t"] <= t1)]
    busy = [r["mhz"] for r in s if r["mhz"]]
    out = {"id": wid, "t_beg": t0, "t_end": t1, "n": len(s), "n_idle": len(s) - len(busy)}
    if not busy:
        out.update({"median_mhz": None, "power_state": "no_samples"})
        return out
    state, share = classify(s)
    temps = [r["temp_c"] for r in s if r["temp_c"] is not None]
    pw = [r["power_w"] for r in s if r["power_w"] is not None]
    out.update({
        "median_mhz": round(statistics.median(busy), 1),
        "mean_mhz": round(statistics.fmean(busy), 1),
        "p10_mhz": round(_pct(busy, 0.10), 1),
        "p90_mhz": round(_pct(busy, 0.90), 1),
        "min_mhz": min(busy),
        "max_mhz": max(busy),
        "power_state": state,
        "throttle_share": {k: round(v, 3) for k, v in share.items()},
        "temp_c": round(statistics.fmean(temps), 1) if temps else None,
        "power_w": round(statistics.fmean(pw), 2) if pw else None,
    })
    return out


def cmd_summarize(a) -> int:
    rows = load_windows_log(a.windows_log) if a.windows_log else load_csv(a.csv)
    wins = []
    if a.windows_json:
        with open(a.windows_json) as f:
            for i, w in enumerate(json.load(f)):
                wins.append((w.get("id", i), float(w["t_beg"]), float(w["t_end"])))
    for i, (b, e) in enumerate(a.window or []):
        wins.append((f"w{i}", float(b), float(e)))
    res = [summarize(rows, b, e, wid) for wid, b, e in wins] if wins else []
    overall_rows = [r for r in rows if any(b <= r["t"] <= e for _, b, e in wins)] if wins else rows
    out = {"source": a.windows_log or a.csv, "windows": res, "overall": summarize(overall_rows, wid="overall")}
    if not a.windows_log:
        try:
            with open(a.csv + ".temp.json") as sf:
                side = json.load(sf)
            out["temp_kind"] = side.get("kind")
            out["temp_label"] = side.get("label")
        except (OSError, ValueError, AttributeError):
            pass
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--out", required=True)
    s.add_argument("--card", type=int)
    s.add_argument("--dt", type=float, default=0.01)
    s.add_argument("--duration", type=float, default=0.0, help="seconds; 0 = until stopped")
    s.add_argument("--stop-file")
    m = sub.add_parser("summarize")
    src = m.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv")
    src.add_argument("--windows-log")
    m.add_argument("--window", nargs=2, action="append", metavar=("T_BEG", "T_END"))
    m.add_argument("--windows-json")
    a = p.parse_args(argv)
    return cmd_sample(a) if a.cmd == "sample" else cmd_summarize(a)


if __name__ == "__main__":
    sys.exit(main())
