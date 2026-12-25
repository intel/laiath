#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Prefill-phase GPU clock capture, steady-state classification, KO clock advice and A/B acceptance.

Why: on a power-capped GPU the clock during a long prefill is not the HW skill's locked clock and it moves with the
power state. Measured on an unlocked Xe3 PTL iGPU (Linux, PL1 65 W / PL2 70 W, tau ~32 s), 7.7K-token prefill:
~1.65-1.7 GHz while PL2 applies, ~1.42-1.45 GHz once PL1 takes over (after ~32 s of sustained load); the XMX-heavy
optimized build ran ~1.44 GHz where the baseline ran ~1.7 GHz under the same PL1 cap. tok/s follows the clock, so a
number without the clock of ITS OWN prefill window is not comparable (skills/test/platform-measure.md).

  sample    --out F [--os linux|windows] [--card N] [--dt S] [--duration S] [--stop-file F]
            linux: sysfs sampler (no root), CSV. windows: starts <embargo>/tools/lock_freq_checker.ps1 -UtcTimestamps in
            the background (admin, self-elevating); create the --stop-file to end it.
  windows   --bench-csv F [--keep-warmup] | --run-log F        -> JSON list of prefill windows on stdout
            bench-csv: llm_bench_laiath.py CSV (Benchmarks repo), window = [start, start + 1st_latency].
            run-log:   lines `RUN <i> ... prefill_ms=<ms> ... t_end=<unix>`, window = [t_end - prefill_ms, t_end].
  summarize (--freq-csv F | --windows-log F) --windows F [--out F]
            per-request clock + power state, grouped by power state, and the steady state (PL1 when present).
  suggest   --prefill-freq F --compute-share X [--allow-unlocked] [--os linux|windows]
            -> KO Input Contract `meta.clock` (kernel_optimizer user_discipline.md Rule 12) on stdout.
  ab        --base F --cand F [--roofline-tok-s X --nominal-mhz M]
            acceptance table: tok/s, clock, power state, tok/s per GHz, % roofline at the measured and nominal clock,
            compared only inside a shared power state.
  cards     [--pid P]          xe DRM cards {card, pci bdf, igpu, rpn/rp0 MHz}; with --pid the busy DRM cycles of
            that process per card (the card a server really ran on; me_perf_roofline.py --freq-card auto uses it).
  clients   [--interval S]     other GPU users right now (Linux DRM fdinfo of readable processes): per process and
            engine the busy share over the interval. Run it before an A/B: a second GPU client (another server, a
            colleague's job) shows up as a HIGHER clock with LOWER tok/s per GHz, which tok/s alone hides.
  memcheck  --pid P            device memory of a running process (Linux DRM fdinfo, no root)
            --base-bytes B --cand-bytes C [--scratch-bytes S]   storage compliance (no persistent weight copy)

Exit: 0 ok; 1 check failed (ab: no shared power state; memcheck: over budget); 2 usage / environment error.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KO = REPO / "skills" / "optimization" / "kernel_optimizer"
KO_SAMPLER = KO / "tools" / "freq_sampler" / "freq_sampler.py"
WIN_CHECKER = REPO / "embargo" / "skills" / "optimization" / "kernel_optimizer" / "tools" / "lock_freq_checker.ps1"
COMPUTE_SHARE_MIN = 0.80  # >= this share of prefill time in compute-bound kernels -> clock-sensitive


def _sampler():
    if not KO_SAMPLER.is_file():
        sys.exit("prefill_freq: %s missing (restore skills/optimization/kernel_optimizer)" % KO_SAMPLER)
    spec = importlib.util.spec_from_file_location("ko_freq_sampler", KO_SAMPLER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ sample
def cmd_sample(a) -> int:
    if a.os == "linux":
        args = [sys.executable, str(KO_SAMPLER), "sample", "--out", a.out, "--dt", str(a.dt)]
        if a.card is not None:
            args += ["--card", str(a.card)]
        if a.duration:
            args += ["--duration", str(a.duration)]
        if a.stop_file:
            args += ["--stop-file", a.stop_file]
        return subprocess.call(args)
    if not WIN_CHECKER.is_file():
        print("prefill_freq: %s missing (internal tree only); supply the log yourself" % WIN_CHECKER, file=sys.stderr)
        return 2
    stop = a.stop_file or (a.out + ".stop")
    # TargetMHz 0 / huge MaxDrop: sampling only, the checker's pass/fail verdict is not used here.
    args = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(WIN_CHECKER),
            "-TargetMHz", "0", "-MaxDropMHz", "100000", "-IntervalMs", str(max(100, int(a.dt * 1000))),
            "-ReadTimeoutMs", "80", "-UtcTimestamps", "-LogPath", a.out, "-StopFile", stop]
    rc = subprocess.call(args)
    print("prefill_freq: windows sampler started (log %s); create %s to stop it; wait ~2 s before the workload"
          % (a.out, stop))
    return rc


# ------------------------------------------------------------------ cards (H0: the card the server really used)
def xe_cards(sysfs: str = "/sys/class/drm") -> list[dict]:
    """Every DRM card with an xe freq0 dir: {card, bdf, igpu, rpn, rp0}. igpu = PCI bus 00 (the integrated GPU sits
    on the root bus; a discrete card never does)."""
    out = []
    for d in sorted(Path(sysfs).glob("card*/device/tile0/gt0/freq0")):
        name = d.parts[-5]
        if not name[4:].isdigit():
            continue
        try:
            bdf = os.path.basename(os.readlink(Path(sysfs) / name / "device"))
        except OSError:
            bdf = ""

        def rd(f):
            try:
                return float((d / f).read_text().strip())
            except (OSError, ValueError):
                return None
        bus = bdf.split(":")[1] if bdf.count(":") >= 2 else ""
        out.append({"card": int(name[4:]), "bdf": bdf, "igpu": bus == "00", "rpn": rd("rpn_freq"),
                    "rp0": rd("rp0_freq")})
    return out


def pid_drm_busy(pid: int) -> dict:
    """{pci bdf: busy cycles} summed over the DRM clients of one process (Linux fdinfo drm-pdev + drm-cycles-*).
    The device that a server really ran on is the one with busy cycles; {} when fdinfo is unreadable."""
    out: dict = {}
    seen = set()
    try:
        fds = list(Path("/proc/%d/fdinfo" % pid).iterdir())
    except OSError:
        return out
    for fd in fds:
        try:
            txt = fd.read_text()
        except OSError:
            continue
        if "drm-driver" not in txt:
            continue
        pdev = re.search(r"^drm-pdev:\s*(\S+)", txt, re.M)
        cid = re.search(r"^drm-client-id:\s*(\d+)", txt, re.M)
        key = (pdev.group(1) if pdev else "?", cid.group(1) if cid else fd.name)
        if key in seen:
            continue
        seen.add(key)
        busy = sum(int(v) for v in re.findall(r"^drm-cycles-\w+:\s*(\d+)", txt, re.M))
        busy += sum(int(v) for v in re.findall(r"^drm-engine-\w+:\s*(\d+)\s*ns", txt, re.M))
        out[key[0]] = out.get(key[0], 0) + busy
    return out


def cmd_cards(a) -> int:
    rows = xe_cards()
    busy = pid_drm_busy(a.pid) if a.pid else {}
    for r in rows:
        if a.pid:
            r["busy_cycles"] = busy.get(r["bdf"], 0)
    print(json.dumps({"cards": rows, "pid": a.pid}, indent=1))
    return 0 if rows else 2


# ------------------------------------------------------------------ windows
def windows_from_bench_csv(path: str, keep_warmup: bool) -> list[dict]:
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("error"):
                continue
            if not keep_warmup and str(r.get("iteration")) == "0":
                continue
            try:
                t0 = float(r["start"])
                ttft = float(r["1st_latency(ms)"])
                n = int(r["input_size"]) if r.get("input_size") else None
            except (KeyError, ValueError):
                continue
            out.append({"id": "it%s_p%s" % (r.get("iteration"), r.get("prompt_idx")), "t_beg": t0,
                        "t_end": t0 + ttft / 1000.0, "prefill_ms": ttft, "prompt_tokens": n,
                        "prefill_tok_s": (n / (ttft / 1000.0)) if n and ttft > 0 else None})
    return out


def windows_from_run_log(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("RUN "):
                continue
            kv = dict(re.findall(r"(\w+)=([\d.]+)", line))
            if "t_end" not in kv or "prefill_ms" not in kv:
                continue
            te, ms = float(kv["t_end"]), float(kv["prefill_ms"])
            n = int(float(kv["prefill_tokens"])) if "prefill_tokens" in kv else None
            out.append({"id": "run%s" % line.split()[1], "t_beg": te - ms / 1000.0, "t_end": te, "prefill_ms": ms,
                        "prompt_tokens": n, "prefill_tok_s": float(kv["prefill_tok_s"]) if "prefill_tok_s" in kv
                        else ((n / (ms / 1000.0)) if n else None)})
    return out


def cmd_windows(a) -> int:
    w = windows_from_bench_csv(a.bench_csv, a.keep_warmup) if a.bench_csv else windows_from_run_log(a.run_log)
    json.dump(w, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0 if w else 2


# ------------------------------------------------------------------ summarize
def summarize(rows: list[dict], wins: list[dict]) -> dict:
    fs = _sampler()
    reqs = []
    for w in wins:
        s = fs.summarize(rows, w["t_beg"], w["t_end"], w.get("id"))
        s.update({k: w.get(k) for k in ("prefill_ms", "prompt_tokens", "prefill_tok_s")})
        if s.get("median_mhz") and s.get("prefill_tok_s"):
            s["tok_s_per_ghz"] = round(s["prefill_tok_s"] / (s["median_mhz"] / 1000.0), 1)
        reqs.append(s)
    by = {}
    for r in reqs:
        by.setdefault(r.get("power_state", "no_samples"), []).append(r)
    groups = {}
    for st, rs in by.items():
        mhz = [r["median_mhz"] for r in rs if r.get("median_mhz")]
        tps = [r["prefill_tok_s"] for r in rs if r.get("prefill_tok_s")]
        groups[st] = {"n": len(rs), "median_mhz": round(statistics.median(mhz), 1) if mhz else None,
                      "median_tok_s": round(statistics.median(tps), 1) if tps else None,
                      "ids": [r["id"] for r in rs]}
    # Steady state = the long-term limit when it was reached (decision: tune and accept at PL1); else the
    # state with the most requests. mixed / no_samples never qualify.
    cand = {k: v for k, v in groups.items() if k not in ("mixed", "no_samples")}
    steady = "PL1" if "PL1" in cand else (max(cand, key=lambda k: cand[k]["n"]) if cand else None)
    return {"requests": reqs, "by_power_state": groups,
            "steady": dict(power_state=steady, **cand[steady]) if steady else None,
            "warnings": (["%d request(s) straddled a power-state change (mixed): re-measure them" % len(by["mixed"])]
                         if "mixed" in by else [])}


def cmd_summarize(a) -> int:
    fs = _sampler()
    rows = fs.load_windows_log(a.windows_log) if a.windows_log else fs.load_csv(a.freq_csv)
    with open(a.windows) as f:
        wins = json.load(f)
    res = summarize(rows, wins)
    res["source"] = {"freq": a.windows_log or a.freq_csv, "windows": a.windows,
                     "os": "windows" if a.windows_log else "linux"}
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


# ------------------------------------------------------------------ suggest
def cmd_suggest(a) -> int:
    pf = json.loads(Path(a.prefill_freq).read_text(encoding="utf-8"))
    st = pf.get("steady")
    if not st or not st.get("median_mhz"):
        print("prefill_freq: no steady power state in %s" % a.prefill_freq, file=sys.stderr)
        return 2
    sensitive = a.compute_share >= COMPUTE_SHARE_MIN
    clock = {"suggested_mhz": round(st["median_mhz"]), "power_state": st["power_state"],
             "os": a.os or pf.get("source", {}).get("os", "linux"), "clock_sensitive": sensitive,
             "source": "laiath-prefill-freq"}
    if a.allow_unlocked:
        clock["allow_unlocked"] = True
    json.dump({"clock": clock}, sys.stdout, indent=1)
    sys.stdout.write("\n")
    if st["power_state"] != "PL1":
        print("prefill_freq: steady state is %s, not PL1: warm up >= 2x tau (PTL ~70 s of sustained load) and "
              "re-measure, or pass this value knowingly" % st["power_state"], file=sys.stderr)
    if not sensitive:
        print("prefill_freq: compute share %.2f < %.2f -> clock_sensitive=false (memory-bound phase)"
              % (a.compute_share, COMPUTE_SHARE_MIN), file=sys.stderr)
    return 0


# ------------------------------------------------------------------ ab
def cmd_ab(a) -> int:
    b = json.loads(Path(a.base).read_text(encoding="utf-8"))["by_power_state"]
    c = json.loads(Path(a.cand).read_text(encoding="utf-8"))["by_power_state"]
    shared = [s for s in ("PL1", "PL2", "PL4", "none", "thermal") if s in b and s in c]
    rows = []
    for s in shared:
        for name, g in (("base", b[s]), ("cand", c[s])):
            mhz, tps = g["median_mhz"], g["median_tok_s"]
            r = {"power_state": s, "build": name, "n": g["n"], "tok_s": tps, "median_mhz": mhz,
                 "tok_s_per_ghz": round(tps / (mhz / 1000.0), 1) if tps and mhz else None}
            if a.roofline_tok_s and a.nominal_mhz and tps and mhz:
                # compute-bound prefill: the roofline scales with the clock (approximation; memory-bound parts do not)
                r["pct_roofline_nominal"] = round(100.0 * tps / a.roofline_tok_s, 1)
                r["pct_roofline_measured"] = round(100.0 * tps / (a.roofline_tok_s * mhz / a.nominal_mhz), 1)
            rows.append(r)
        bt, ct = b[s]["median_tok_s"], c[s]["median_tok_s"]
        if bt and ct:
            rows.append({"power_state": s, "build": "speedup", "tok_s": round(ct / bt, 3)})
    print(json.dumps({"shared_power_states": shared, "rows": rows,
                      "base_only": sorted(set(b) - set(c)), "cand_only": sorted(set(c) - set(b))}, indent=1))
    if not shared:
        print("prefill_freq: base and candidate share no power state -- re-measure (warm up >= 2x tau)",
              file=sys.stderr)
        return 1
    return 0


# ------------------------------------------------------------------ memcheck
def drm_fdinfo_bytes(pid: int) -> dict:
    """Sum DRM fdinfo memory keys over a process's DRM fds (Linux; xe/i915 expose drm-total-*/drm-resident-*)."""
    tot = {}
    seen = set()
    d = Path("/proc/%d/fdinfo" % pid)
    for fd in d.iterdir():
        try:
            txt = fd.read_text()
        except OSError:
            continue
        if "drm-driver" not in txt:
            continue
        cid = re.search(r"drm-client-id:\s*(\d+)", txt)
        if cid:
            if cid.group(1) in seen:  # several fds can share one DRM client
                continue
            seen.add(cid.group(1))
        # memory regions only: drm-total-cycles-<engine> / drm-engine-* are busy counters, not bytes
        for k, v, unit in re.findall(r"(drm-(?:total|resident)-(?!cycles)[\w-]+):\s*(\d+)[ \t]*(\w*)", txt):
            mul = {"KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3}.get(unit, 1)
            tot[k] = tot.get(k, 0) + int(v) * mul
    return tot


def _drm_cycles() -> dict:
    """{(pid, client_id): {"comm":.., "busy": {engine: cycles}, "total": {engine: cycles}}} over readable processes."""
    out = {}
    for pd in Path("/proc").iterdir():
        if not pd.name.isdigit():
            continue
        try:
            fds = list((pd / "fdinfo").iterdir())
            comm = (pd / "comm").read_text().strip()
        except OSError:
            continue
        for fd in fds:
            try:
                txt = fd.read_text()
            except OSError:
                continue
            if "drm-driver" not in txt:
                continue
            cid = re.search(r"drm-client-id:\s*(\d+)", txt)
            key = (int(pd.name), cid.group(1) if cid else fd.name)
            if key in out:
                continue
            busy = {k: int(v) for k, v in re.findall(r"^drm-cycles-(\w+):\s*(\d+)", txt, re.M)}
            total = {k: int(v) for k, v in re.findall(r"^drm-total-cycles-(\w+):\s*(\d+)", txt, re.M)}
            eng = {k: int(v) for k, v in re.findall(r"^drm-engine-(\w+):\s*(\d+)\s*ns", txt, re.M)}  # i915 style
            pdev = re.search(r"^drm-pdev:\s*(\S+)", txt, re.M)
            out[key] = {"comm": comm, "busy": busy, "total": total, "engine_ns": eng,
                        "pdev": pdev.group(1) if pdev else None}
    return out


def cmd_clients(a) -> int:
    import time
    t0 = time.monotonic()
    s0 = _drm_cycles()
    time.sleep(a.interval)
    dt_ns = (time.monotonic() - t0) * 1e9
    s1 = _drm_cycles()
    rows = []
    for key, v1 in s1.items():
        v0 = s0.get(key)
        if not v0:
            continue
        share = {}
        for e, b1 in v1["busy"].items():
            db = b1 - v0["busy"].get(e, b1)
            dtot = v1["total"].get(e, 0) - v0["total"].get(e, 0)
            if dtot > 0 and db > 0:
                share[e] = round(db / dtot, 3)
        for e, n1 in v1["engine_ns"].items():
            dn = n1 - v0["engine_ns"].get(e, n1)
            if dn > 0:
                share[e] = round(dn / dt_ns, 3)
        rows.append({"pid": key[0], "comm": v1["comm"], "client": key[1], "busy_share": share})
    active = [r for r in rows if r["busy_share"]]
    print(json.dumps({"interval_s": a.interval, "drm_clients": len(rows), "active": active}, indent=1))
    if len({r["pid"] for r in active}) > 1:
        print("prefill_freq: %d processes are using the GPU at the same time -- an A/B now is not clean"
              % len({r["pid"] for r in active}), file=sys.stderr)
    return 0


def cmd_memcheck(a) -> int:
    if a.pid:
        tot = drm_fdinfo_bytes(a.pid)
        print(json.dumps({"pid": a.pid, "bytes": tot,
                          "total_bytes": sum(v for k, v in tot.items() if k.startswith("drm-total-")),
                          "resident_bytes": sum(v for k, v in tot.items() if k.startswith("drm-resident-"))}, indent=1))
        return 0 if tot else 2
    delta = a.cand_bytes - a.base_bytes
    ok = delta <= (a.scratch_bytes or 0)
    print(json.dumps({"base_bytes": a.base_bytes, "cand_bytes": a.cand_bytes, "delta_bytes": delta,
                      "scratch_budget_bytes": a.scratch_bytes or 0, "ok": ok}, indent=1))
    if not ok:
        print("prefill_freq: candidate keeps %d bytes more than base, above the declared scratch: check for a "
              "persistent dequantized weight copy" % delta, file=sys.stderr)
    return 0 if ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--out", required=True)
    s.add_argument("--os", choices=["linux", "windows"], default="linux" if os.name != "nt" else "windows")
    s.add_argument("--card", type=int)
    s.add_argument("--dt", type=float, default=0.01)
    s.add_argument("--duration", type=float, default=0.0)
    s.add_argument("--stop-file")
    w = sub.add_parser("windows")
    g = w.add_mutually_exclusive_group(required=True)
    g.add_argument("--bench-csv")
    g.add_argument("--run-log")
    w.add_argument("--keep-warmup", action="store_true")
    m = sub.add_parser("summarize")
    g = m.add_mutually_exclusive_group(required=True)
    g.add_argument("--freq-csv")
    g.add_argument("--windows-log")
    m.add_argument("--windows", required=True)
    m.add_argument("--out")
    q = sub.add_parser("suggest")
    q.add_argument("--prefill-freq", required=True)
    q.add_argument("--compute-share", type=float, required=True,
                   help="share of prefill time in compute-bound kernels (pipeline profile)")
    q.add_argument("--allow-unlocked", action="store_true")
    q.add_argument("--os", choices=["linux", "windows"])
    b = sub.add_parser("ab")
    b.add_argument("--base", required=True)
    b.add_argument("--cand", required=True)
    b.add_argument("--roofline-tok-s", type=float)
    b.add_argument("--nominal-mhz", type=float)
    cd = sub.add_parser("cards")
    cd.add_argument("--pid", type=int, help="also the busy DRM cycles of this process per card")
    k = sub.add_parser("clients")
    k.add_argument("--interval", type=float, default=1.0)
    c = sub.add_parser("memcheck")
    c.add_argument("--pid", type=int)
    c.add_argument("--base-bytes", type=int)
    c.add_argument("--cand-bytes", type=int)
    c.add_argument("--scratch-bytes", type=int)
    a = p.parse_args(argv)
    if a.cmd == "memcheck" and not a.pid and (a.base_bytes is None or a.cand_bytes is None):
        p.error("memcheck needs --pid, or --base-bytes and --cand-bytes")
    return {"sample": cmd_sample, "windows": cmd_windows, "summarize": cmd_summarize, "suggest": cmd_suggest,
            "ab": cmd_ab, "cards": cmd_cards, "clients": cmd_clients, "memcheck": cmd_memcheck}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
