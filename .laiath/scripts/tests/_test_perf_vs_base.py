#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for perf_vs_base.py (R1 shared perf-vs-base runner), no GPU, no remote box.

Stand-ins (fixtures/perf_vs_base/): fake_cargo.py, stub_server.py (real HTTP), fake_pytest.py, injected through
the C-INJECT env vars. Suites: roles | judge | build | launch | ready. Usage: `_test_perf_vs_base.py [suite ...]` (default: all).
Prints `perf-vs-base <row> ok` per row and `ALL SUITES OK: <suites>`.

Termination: every spawn here is one bounded subprocess.run (timeout=180) of the runner, which starts at most
one stub server per point (<= 2 points) and stops it; the stub also exits by itself after STUB_MAX_S.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
REPO = HERE.parents[2]
RUNNER = SCRIPTS / "perf_vs_base.py"
FIX = HERE / "fixtures" / "perf_vs_base"
TEST_NODE = "workloads/tests_e2e/test_perf_sweep.py::test_perf_sweep_bf16"
PROFILE = {"model_dir": "m", "gguf": "m.gguf", "server_args": "--no-mtp --max-ctx 4096", "model_id": "stub",
           "report_model": "stub", "report_group": "g"}
# Stand-in for proc_snapshot.py (C-INJECT LAIATH_PERF_CAPTURE): records its argv and whether the stub's port
# still accepted a connection, writes the --out dir and prints a LIVE-CAPTURE line. Reads the stub's port from
# the STUB_RECORD file (the stub argv). One short process, no loop.
FAKE_CAPTURE_CODE = (
    "import json,os,socket,sys\n"
    "a=sys.argv[1:]\n"
    "r=json.load(open(os.environ['STUB_RECORD']))\n"
    "p=int(r[r.index('--port')+1])\n"
    "s=socket.socket(); s.settimeout(2); up=s.connect_ex(('127.0.0.1',p))==0; s.close()\n"
    "out=a[a.index('--out')+1]; os.makedirs(out, exist_ok=True)\n"
    "json.dump({'argv':a,'port_open':up}, open(os.environ['FAKE_CAPTURE_RECORD'],'w'))\n"
    "print('LIVE-CAPTURE kind=hang status=ok dir='+out)\n")
FAKE_CAPTURE_ARGV = json.dumps([sys.executable, "-c", FAKE_CAPTURE_CODE])
FORBIDDEN = ("pkill", "killall", "taskkill", "python3", "__file__", "shell=True")


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)


def row(name: str) -> None:
    print(f"perf-vs-base {name} ok", flush=True)


def load_runner():
    spec = importlib.util.spec_from_file_location("perf_vs_base_under_test", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_perf_regex():
    sys.path.insert(0, str(SCRIPTS))
    import validation_status  # noqa: E402
    return validation_status._PERF_RATIO_RE


class Env:
    """tmp/work/tree (cwd of the runner) + tmp/rec (stand-in records, outside the tree)."""

    def __init__(self, with_echo: bool = True, profile: bool = True):
        self.tmp = Path(tempfile.mkdtemp(prefix="pvb_test_"))
        self.work = self.tmp / "work"
        self.tree = self.work / "tree"
        self.rec = self.tmp / "rec"
        for d in (self.tree / "laiath", self.tree / "workloads" / "tests_e2e",
                  self.tree / "workloads" / "ci-profiles", self.rec):
            d.mkdir(parents=True)
        if with_echo:
            shutil.copy(REPO / "workloads" / "tests_e2e" / "server_echo.py", self.tree / "workloads" / "tests_e2e")
        shutil.copy(REPO / "workloads" / "ci-profiles" / "resolve_ci_profile.py",
                    self.tree / "workloads" / "ci-profiles")
        if profile:
            (self.tree / "workloads" / "ci-profiles" / "PERF-STUB.json").write_text(json.dumps(PROFILE))

    def cleanup(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def snapshot(self) -> set:
        return {str(p) for p in self.work.rglob("*")}

    def env(self, **extra) -> dict:
        e = {k: v for k, v in os.environ.items()
             if not k.startswith(("LAIATH_PERF", "LAIATH_VALIDATION", "FAKE_", "STUB_", "LAIATH_WL_REPORT"))}
        e["LAIATH_PERF_CARGO"] = json.dumps([sys.executable, str(FIX / "fake_cargo.py")])
        e["LAIATH_PERF_SERVER_BIN"] = json.dumps([sys.executable, str(FIX / "stub_server.py")])
        e["LAIATH_PERF_PYTEST"] = json.dumps([sys.executable, str(FIX / "fake_pytest.py")])
        e["FAKE_CARGO_RECORD"] = str(self.rec / "cargo.jsonl")
        e["FAKE_PYTEST_RECORD"] = str(self.rec / "pytest.jsonl")
        e["STUB_RECORD"] = str(self.rec / "stub.json")
        e["STUB_MAX_S"] = "120"
        e["FAKE_CAPTURE_RECORD"] = str(self.rec / "capture.json")
        e.update({k: v for k, v in extra.items() if v is not None})
        for k, v in extra.items():
            if v is None:
                e.pop(k, None)
        return e

    def argv(self, points="1k", model_dir=None, *more) -> list:
        return ["--profile", "PERF-STUB", "--test", TEST_NODE, "--points", points, "--key", "V99",
                "--model-dir", str(model_dir or (self.tmp / "models")), *more]

    def run(self, role=None, inline=False, points="1k", args=None, **extra) -> subprocess.CompletedProcess:
        env = self.env(**extra)
        if role:
            env["LAIATH_VALIDATION_ROLE"] = role
        a = args if args is not None else self.argv(points)
        if inline:
            code = f"exec(compile(open({str(RUNNER)!r}, 'rb').read(), 'perf_vs_base.py', 'exec'))"
            cmd = [sys.executable, "-c", code, *a]
        else:
            cmd = [sys.executable, str(RUNNER), *a]
        return subprocess.run(cmd, cwd=str(self.tree), env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=180)

    def records(self, name: str) -> list:
        p = self.rec / name
        if not p.exists():
            return []
        return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def lines_of(out: str, prefix: str) -> list:
    return [ln for ln in out.splitlines() if ln.startswith(prefix)]


def last_line(out: str) -> str:
    return [ln for ln in out.splitlines() if ln.strip()][-1]


def port_closed(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(2)
        return s.connect_ex(("127.0.0.1", port)) != 0


def test_roles() -> None:
    regex = load_perf_regex()
    metrics = ("ttft_warm_ms", "decode_tps_throttled", "decode_tps_unthrottled")

    # base-no-file: one PERF_BASE per positive metric per point, nothing written in the tree or its parent
    e = Env()
    try:
        before = e.snapshot()
        r = e.run(role="base", points="1k,2k")
        expect(r.returncode == 0, f"base role rc={r.returncode}\n{r.stdout}\n{r.stderr}")
        got = re.findall(r"^PERF_BASE (\S+)=(\S+)$", r.stdout, re.M)
        want = {f"{m}_{pt}" for m in metrics for pt in ("1k", "2k")}
        expect({g[0] for g in got} == want and len(got) == len(want), f"PERF_BASE names {got}")
        expect(not lines_of(r.stdout, "PERF_RATIO"), "base role printed PERF_RATIO")
        expect(e.snapshot() == before, f"base role wrote files: {e.snapshot() - before}")
        expect(len(e.records("pytest.jsonl")) == 2, "pytest not run once per point")
        row("base-no-file")

        # head-ratio-parse: median of $LAIATH_PERF_BASE, one PERF_RATIO per metric, tool regex parses them
        base = {"ttft_warm_ms_1k": [100.0, 300.0, 200.0], "decode_tps_throttled_1k": [18.0],
                "decode_tps_unthrottled_1k": [10.0, 40.0]}
        r = e.run(role="head", LAIATH_PERF_BASE=json.dumps(base))
        expect(r.returncode == 0, f"head role rc={r.returncode}\n{r.stdout}\n{r.stderr}")
        ratio_lines = lines_of(r.stdout, "PERF_RATIO")
        parsed = {m.group("metric"): m for m in regex.finditer(r.stdout)}
        expect(len(ratio_lines) == 3 and len(parsed) == 3, f"PERF_RATIO lines {ratio_lines}")
        expect(abs(float(parsed["ttft_warm_ms_1k"].group("base")) - 200.0) < 1e-9, "base is not the median")
        expect(abs(float(parsed["ttft_warm_ms_1k"].group("ratio")) - 0.5) < 1e-9, "ttft ratio")
        expect(abs(float(parsed["decode_tps_unthrottled_1k"].group("base")) - 25.0) < 1e-9, "median of 2")
        expect("PERF_VS_BASE role=head ok=true" in r.stdout, "PERF_VS_BASE line")
        # head without a base value: PERF_BASE_MISSING, exit 2, before any build or server
        n_stub = len(e.records("cargo.jsonl"))
        for raw in (None, "", "{}", "not json", json.dumps({"ttft_warm_ms_1k": [0, None]})):
            r = e.run(role="head", LAIATH_PERF_BASE=raw)
            expect(r.returncode == 2, f"missing base rc={r.returncode} raw={raw!r}")
            expect(last_line(r.stdout) == "PERF_BASE_MISSING key=V99", f"missing base last line: {r.stdout!r}")
        expect(len(e.records("cargo.jsonl")) == n_stub, "build ran although the base was missing")
        # no ratio verdict: head ratios far below 0.5 still give ok=true / exit 0 (C-NO-RATIO-VERDICT)
        slow = {"ttft_warm_ms_1k": [200.0], "decode_tps_throttled_1k": [1e9], "decode_tps_unthrottled_1k": [1e9]}
        r = e.run(role="head", LAIATH_PERF_BASE=json.dumps(slow))
        parsed = {m.group("metric"): float(m.group("ratio")) for m in regex.finditer(r.stdout)}
        expect(r.returncode == 0 and "PERF_VS_BASE role=head ok=true" in r.stdout,
               f"low ratios judged: rc={r.returncode}\n{r.stdout}")
        expect(abs(parsed["ttft_warm_ms_1k"] - 0.5) < 1e-9
               and all(v < 0.5 for k, v in parsed.items() if k.startswith("decode_tps_")), f"ratios {parsed}")
        # --min-ratio is gone: argparse rejects it (exit 2); the runner source has no such token
        mod = load_runner()
        try:
            mod.main(e.argv("1k") + ["--min-ratio", "0.9"])
            expect(False, "--min-ratio accepted")
        except SystemExit as exc:
            expect(exc.code == 2, f"--min-ratio exit {exc.code!r}")
        src = RUNNER.read_text(encoding="utf-8")
        expect("args.min_ratio" not in src and "--min-ratio" not in src, "runner source still names the min-ratio option")
        row("head-ratio-parse")

        # metric-missing: None/0 skipped; base-only metric -> PERF_METRIC_MISSING exit 1; pytest rc 1 -> no PERF lines
        r = e.run(role="base")
        skipped = ("hit_prefill_ms", "accept_throttled", "decode_bw_util_pct", "decode_bw_peak_gbps", "sysman_enabled")
        expect(len(lines_of(r.stdout, "PERF_BASE ")) == 3
               and not any(f"PERF_BASE {s}_1k" in r.stdout for s in skipped), "None/0/constant metric printed")
        base2 = dict(base, ghost_metric_1k=[5.0], hit_prefill_ms_1k=[0, None, -1.0])
        r = e.run(role="head", LAIATH_PERF_BASE=json.dumps(base2))
        expect(r.returncode == 1, f"base-only metric rc={r.returncode}")
        expect("PERF_METRIC_MISSING ghost_metric_1k" in r.stdout, "PERF_METRIC_MISSING line")
        expect("PERF_METRIC_MISSING hit_prefill_ms_1k" not in r.stdout, "non-positive base counted as a metric")
        expect(len(lines_of(r.stdout, "PERF_RATIO")) == 3 and "ok=false" in r.stdout, "ratios / ok=false")
        for role in ("base", "head"):
            r = e.run(role=role, FAKE_PYTEST_RC="1", LAIATH_PERF_BASE=json.dumps(base))
            expect(r.returncode != 0, f"pytest rc 1 -> rc {r.returncode} ({role})")
            expect(not lines_of(r.stdout, "PERF_BASE ") and not lines_of(r.stdout, "PERF_RATIO"),
                   f"PERF lines after a pytest failure ({role})")
            expect("PERF_PYTEST_FAILED" in r.stdout, "PERF_PYTEST_FAILED line")
        row("metric-missing")

        # signed-gain: decode_tps_gain_pct <= 0 at head (samples tie) with a positive base value is not
        # missing and prints no ratio (V23 runs/V23-20261121T035946Z.log:243-245); never printed at base
        signed = dict(base, decode_tps_gain_pct_1k=[0.57])
        r = e.run(role="head", LAIATH_PERF_BASE=json.dumps(signed),
                  FAKE_PYTEST_METRICS=json.dumps({"ttft_warm_ms": 100.0, "decode_tps_throttled": 18.0,
                                                  "decode_tps_unthrottled": 17.9, "decode_tps_gain_pct": -0.55}))
        expect(r.returncode == 0 and "ok=true" in r.stdout and "PERF_METRIC_MISSING" not in r.stdout,
               f"signed gain counted missing: rc={r.returncode}\n{r.stdout}")
        expect(not any("decode_tps_gain_pct" in ln for ln in lines_of(r.stdout, "PERF_RATIO")), "gain ratio printed")
        r = e.run(role="base", FAKE_PYTEST_METRICS=json.dumps({"decode_tps_throttled": 18.0,
                                                               "decode_tps_gain_pct": 11.1}))
        expect("PERF_BASE decode_tps_gain_pct" not in r.stdout, "gain printed at base")
        row("signed-gain")
    finally:
        e.cleanup()


# V23 head/base values copied from runs/V23-20261121T035946Z.log (PERF_RATIO lines :175-186 accept, :207-218 decode_tps,
# hit_prefill_ms, ttft_warm_ms): key -> (head, base).
V23_ROWS = {
    "accept_throttled_16k": (0.8451443569553806, 0.8451443569553806),
    "accept_throttled_1k": (0.938953488372093, 0.9196675900277008),
    "accept_throttled_2k": (0.9491525423728814, 0.9396067415730337),
    "accept_throttled_32k": (0.9104683195592287, 0.9104683195592287),
    "accept_throttled_4k": (0.9382022471910112, 0.9410112359550562),
    "accept_throttled_8k": (0.78, 0.8416230366492147),
    "accept_unthrottled_16k": (0.8451443569553806, 0.8451443569553806),
    "accept_unthrottled_1k": (0.9157458563535912, 0.9065934065934066),
    "accept_unthrottled_2k": (0.9450704225352112, 0.9436619718309859),
    "accept_unthrottled_32k": (0.914364640883978, 0.914364640883978),
    "accept_unthrottled_4k": (0.9369747899159664, 0.9410112359550562),
    "accept_unthrottled_8k": (0.7889447236180904, 0.8120204603580563),
    "decode_tps_throttled_16k": (123.98791540785498, 124.01788952012572),
    "decode_tps_throttled_1k": (156.67618141452584, 156.11685940353013),
    "decode_tps_throttled_2k": (157.80577750460972, 157.36196319018407),
    "decode_tps_throttled_32k": (126.15384615384616, 126.41835224469659),
    "decode_tps_throttled_4k": (154.507084715104, 154.94870247435122),
    "decode_tps_throttled_8k": (129.81256332320163, 137.05583756345177),
    "decode_tps_unthrottled_16k": (123.97293378443693, 124.60529511780423),
    "decode_tps_unthrottled_1k": (155.36038764385222, 154.15852007820726),
    "decode_tps_unthrottled_2k": (157.37051792828686, 157.9190395567185),
    "decode_tps_unthrottled_32k": (126.38717632552405, 127.13966757628381),
    "decode_tps_unthrottled_4k": (155.96051632498103, 156.29280170445898),
    "decode_tps_unthrottled_8k": (131.5654624647707, 135.30961791831356),
    "hit_prefill_ms_16k": (1018.0, 1018.0),
    "hit_prefill_ms_32k": (522.0, 526.0),
    "hit_prefill_ms_8k": (659.0, 662.0),
    "ttft_warm_ms_16k": (4377.0, 4394.0),
    "ttft_warm_ms_1k": (700.0, 698.0),
    "ttft_warm_ms_2k": (1123.0, 1132.0),
    "ttft_warm_ms_32k": (8198.0, 8204.0),
    "ttft_warm_ms_4k": (1566.0, 1565.0),
    "ttft_warm_ms_8k": (2775.0, 2776.0),
}
V23_POINTS = ["1k", "2k", "4k", "8k", "16k", "32k"]
V23_HIT = ["8k", "16k", "32k"]
V23_DROPS = {"1k": 0.085, "2k": 0.03, "4k": 0.03, "8k": 0.09, "16k": 0.03, "32k": 0.03}
V23_POLICY = {"decode_min": 0.97, "ttft_max": 1.05}


def v23():
    return {k: v[0] for k, v in V23_ROWS.items()}, {k: [v[1]] for k, v in V23_ROWS.items()}


def gate(lines, name):
    g = [ln for ln in lines if ln.startswith(f"PERF_JUDGE gate={name} ")]
    expect(len(g) == 1, f"gate {name} lines {g}")
    return g[0]


def test_judge() -> None:
    mod = load_runner()

    def judge(head, base, drops=V23_DROPS, ks=(2, 3), hit=V23_HIT, policy=V23_POLICY):
        return mod.judge_lines(head, base, V23_POINTS, list(ks), drops, hit, policy)

    # v23-head-pass: the logged head run against its base, plan section 27 A map
    head, base = v23()
    lines, ok = judge(head, base)
    expect(ok, "\n".join(lines))
    expect(len([ln for ln in lines if ln.startswith("PERF_STEP ")]) == 12, "PERF_STEP count")
    expect(not any(ln.startswith("PERF_RATIO") for ln in lines), "judge line with the PERF_RATIO prefix")
    g = gate(lines, "decode_step")
    expect("n=12 k=2,3 min_step_ratio=0.9884 floor=0.97 ok=1" in g, g)
    g = gate(lines, "accept_drop")
    expect("n=12 max_drop=0.0616 min_margin=0.0260 worst=unthrottled_4k ok=1" in g, g)
    g = gate(lines, "ttft_warm")
    expect("n=6" in g and g.endswith("ok=1"), g)
    g = gate(lines, "hit_prefill")
    expect("n=3 max_ratio=1.0000 ceil=1.05 ok=1" in g, g)
    g = gate(lines, "decode_raw")
    expect("n=12 min_ratio=0.9472 diagnostic=1" in g, g)
    row("v23-head-pass")
    row("per-point-bound-head-pass")

    # step-slowdown-fails: 8k throttled tps x 0.96 at equal accept
    h2 = dict(head)
    h2["accept_throttled_8k"] = base["accept_throttled_8k"][0]
    h2["decode_tps_throttled_8k"] = base["decode_tps_throttled_8k"][0] * 0.96
    lines, ok = judge(h2, base)
    expect(not ok and gate(lines, "decode_step").endswith("ok=0") and gate(lines, "accept_drop").endswith("ok=1"),
           "\n".join(lines))
    row("step-slowdown-fails")

    # accept-collapse-fails: accept -0.2 at 4k throttled with tps scaled so the step ratio still passes
    h2 = dict(head)
    ab = base["accept_throttled_4k"][0]
    h2["accept_throttled_4k"] = ab - 0.2
    h2["decode_tps_throttled_4k"] = base["decode_tps_throttled_4k"][0] * (1 + 3 * (ab - 0.2)) / (1 + 3 * ab)
    lines, ok = judge(h2, base, ks=(3,))
    expect(not ok and gate(lines, "decode_step").endswith("ok=1") and gate(lines, "accept_drop").endswith("ok=0"),
           "\n".join(lines))
    row("accept-collapse-fails")

    # ttft-fails: 8k ratio 1.06
    h2 = dict(head)
    h2["ttft_warm_ms_8k"] = base["ttft_warm_ms_8k"][0] * 1.06
    lines, ok = judge(h2, base)
    expect(not ok and gate(lines, "ttft_warm").endswith("ok=0"), "\n".join(lines))
    row("ttft-fails")

    # accept-drop-0.08-at-16k-fails: 16k accept 0.765 vs 0.845 in both modes, step scaled to pass
    h2 = dict(head)
    for mode in ("throttled", "unthrottled"):
        ab = base[f"accept_{mode}_16k"][0]
        h2[f"accept_{mode}_16k"] = 0.765
        h2[f"decode_tps_{mode}_16k"] = base[f"decode_tps_{mode}_16k"][0] * (1 + 2 * 0.765) / (1 + 2 * ab)
    lines, ok = judge(h2, base, ks=(2,))
    g = gate(lines, "accept_drop")
    expect(not ok and g.endswith("ok=0") and g.split("worst=")[1].split()[0].endswith("_16k")
           and gate(lines, "decode_step").endswith("ok=1"), "\n".join(lines))
    row("accept-drop-0.08-at-16k-fails")

    # bound-missing-fails: map without 32k
    lines, ok = judge(head, base, drops={k: v for k, v in V23_DROPS.items() if k != "32k"})
    expect(not ok and "PERF_JUDGE bound-missing pt=32k" in lines and gate(lines, "accept_drop").endswith("ok=0"),
           "\n".join(lines))
    row("bound-missing-fails")

    # hit-prefill-fails: 16k hit_prefill x 1.06
    h2 = dict(head)
    h2["hit_prefill_ms_16k"] = base["hit_prefill_ms_16k"][0] * 1.06
    lines, ok = judge(h2, base)
    g = gate(lines, "hit_prefill")
    expect(not ok and g.endswith("ok=0") and "max_ratio=1.0600" in g, g)
    lines, ok = judge(head, base, hit=[])
    expect(ok and not any("gate=hit_prefill" in ln for ln in lines), "no hit gate without hit points")
    row("hit-prefill-fails")

    # missing-row-fails: one accept key removed -> n=11
    h2 = dict(head)
    del h2["accept_unthrottled_2k"]
    lines, ok = judge(h2, base)
    expect(not ok and "n=11" in gate(lines, "decode_step") and gate(lines, "decode_step").endswith("ok=0")
           and "n=11" in gate(lines, "accept_drop"), "\n".join(lines))
    row("missing-row-fails")

    # policy-missing: no perf key -> not ok
    lines, ok = judge(head, base, policy={})
    expect(not ok and "PERF_JUDGE policy-missing decode_min" in lines, "\n".join(lines))

    # end-to-end rows through main (stub server, fake pytest), one point 1k
    jargs = ("--judge-mtp-step", "2,3", "--judge-accept-drop", "1k=0.085")
    good = {"ttft_warm_ms": 100.0, "decode_tps_throttled": 18.0, "decode_tps_unthrottled": 18.0,
            "accept_throttled": 0.9, "accept_unthrottled": 0.9, "decode_tps_gain_pct": -0.5}
    bbase = {"ttft_warm_ms_1k": [100.0], "decode_tps_throttled_1k": [18.0], "decode_tps_unthrottled_1k": [18.0],
             "accept_throttled_1k": [0.9], "accept_unthrottled_1k": [0.9], "decode_tps_gain_pct_1k": [0.5]}
    e = Env()
    try:
        d = e.tree / ".laiath"
        d.mkdir()
        (d / "pr-review-policy.json").write_text(json.dumps({"perf": V23_POLICY}))
        # off-by-default: no judge lines, no gain ratio, ok true
        r = e.run(role="head", LAIATH_PERF_BASE=json.dumps(bbase), FAKE_PYTEST_METRICS=json.dumps(good))
        expect(r.returncode == 0 and "PERF_JUDGE" not in r.stdout and "PERF_STEP" not in r.stdout
               and "decode_tps_gain_pct" not in r.stdout and "PERF_METRIC_MISSING" not in r.stdout
               and last_line(r.stdout) == "PERF_VS_BASE role=head ok=true", r.stdout)
        expect(len(lines_of(r.stdout, "PERF_RATIO")) == 5, "off: PERF_RATIO line set changed")
        row("off-by-default")
        # judge on, passing set -> exit 0 and judge lines before the PERF_VS_BASE line
        r = e.run(role="head", LAIATH_PERF_BASE=json.dumps(bbase), FAKE_PYTEST_METRICS=json.dumps(good),
                  args=e.argv("1k", None, *jargs))
        expect(r.returncode == 0 and last_line(r.stdout) == "PERF_VS_BASE role=head ok=true"
               and "PERF_JUDGE gate=decode_step n=2" in r.stdout, r.stdout)
        # judge on, 11 % slower throttled decode -> exit 1, ok=false
        bad = dict(good, decode_tps_throttled=16.0)
        r = e.run(role="head", LAIATH_PERF_BASE=json.dumps(bbase), FAKE_PYTEST_METRICS=json.dumps(bad),
                  args=e.argv("1k", None, *jargs))
        expect(r.returncode == 1 and last_line(r.stdout) == "PERF_VS_BASE role=head ok=false"
               and gate(r.stdout.splitlines(), "decode_step").endswith("ok=0"), f"rc={r.returncode}\n{r.stdout}")
        row("judge-fail-exit-1")
        # role base ignores the flags
        r = e.run(role="base", FAKE_PYTEST_METRICS=json.dumps(good), args=e.argv("1k", None, *jargs))
        expect(r.returncode == 0 and lines_of(r.stdout, "PERF_BASE ") and "PERF_JUDGE" not in r.stdout
               and "PERF_STEP" not in r.stdout, r.stdout)
        row("base-ignores-judge")
        # argv errors: bare float, hit point outside --points, missing map, K = 0
        for extra in (["--judge-mtp-step", "2", "--judge-accept-drop", "0.03"],
                      ["--judge-mtp-step", "2", "--judge-accept-drop", "1k=0.03", "--judge-hit-points", "8k"],
                      ["--judge-mtp-step", "2"], ["--judge-mtp-step", "0", "--judge-accept-drop", "1k=0.03"]):
            try:
                mod.main(e.argv("1k") + extra)
                expect(False, f"accepted {extra}")
            except SystemExit as exc:
                expect(exc.code == 2, f"{extra} exit {exc.code!r}")
    finally:
        e.cleanup()


def test_build() -> None:
    mod = load_runner()

    # infra-crate-fetch: fake cargo network error -> last line INFRA crate-fetch, exit 1, no server
    e = Env()
    try:
        r = e.run(role="base", FAKE_CARGO_FAIL="fetch")
        expect(r.returncode == 1, f"fetch failure rc={r.returncode}")
        expect(last_line(r.stdout).startswith("INFRA crate-fetch"), f"last line {last_line(r.stdout)!r}")
        expect(not (e.rec / "stub.json").exists() and not e.records("pytest.jsonl"), "server/pytest after INFRA")
        expect(len(e.records("cargo.jsonl")) == 1, "second cargo step ran after a fetch failure")
        r = e.run(role="base", FAKE_CARGO_FAIL="compile")
        expect(r.returncode == 1 and not last_line(r.stdout).startswith("INFRA"),
               f"compile failure must not be INFRA: {last_line(r.stdout)!r}")
        row("infra-crate-fetch")
    finally:
        e.cleanup()

    # oneapi-env: pure picker
    isf = lambda p: p in {"/x/oneapi/setvars.sh", "/opt/intel/oneapi/setvars.sh"}  # noqa: E731
    expect(mod.oneapi_setvars("posix", None, {"ONEAPI_ROOT": "/x/oneapi"}, isf) == "/x/oneapi/setvars.sh", "ONEAPI_ROOT")
    expect(mod.oneapi_setvars("posix", None, {}, isf) == "/opt/intel/oneapi/setvars.sh", "fallback path")
    expect(mod.oneapi_setvars("posix", None, {"ONEAPI_ROOT": "/y"}, isf) == "/opt/intel/oneapi/setvars.sh",
           "ONEAPI_ROOT without file falls back")
    expect(mod.oneapi_setvars("nt", None, {"ONEAPI_ROOT": "/x/oneapi"}, isf) is None, "nt -> None")
    expect(mod.oneapi_setvars("posix", "/usr/bin/icpx", {"ONEAPI_ROOT": "/x/oneapi"}, isf) is None, "icpx found -> None")
    expect(mod.oneapi_setvars("posix", None, {}, lambda p: False) is None, "no file -> None")
    row("oneapi-env")

    # default-shipping: argv builders with C-INJECT unset, then the build seen by the fake cargo
    saved = {k: os.environ.pop(k) for k in ("LAIATH_PERF_CARGO", "LAIATH_PERF_SERVER_BIN", "LAIATH_PERF_PYTEST")
             if k in os.environ}
    try:
        root = Path("/some/root")
        a1, a2 = mod.cargo_argvs(root)
        flags = ["build", "--release", "--offline", "--locked"]
        expect(a1 == (["cargo"] + flags + ["-p", "laiath-engine", "--features", "sycl"], root / "laiath"), f"cargo 1 {a1}")
        expect(a2 == (["cargo"] + flags + ["-p", "laiath-api", "--features", "sycl,http"], root / "laiath"), f"cargo 2 {a2}")
        # diagnostics: requested only on demand and only when the tree's manifest declares the feature
        expect(mod.cargo_argvs(root, diagnostics=True) == mod.cargo_argvs(root), "undeclared tree: argv must not change")
        with tempfile.TemporaryDirectory() as td:
            man = Path(td) / "laiath" / "crates" / "laiath-api" / "Cargo.toml"
            man.parent.mkdir(parents=True)
            man.write_text('[features]\nsycl = []\ndiagnostics = []\n', encoding="utf-8")
            d1, d2 = mod.cargo_argvs(td, diagnostics=True)
            expect(d1[0][-1] == "sycl,diagnostics" and d2[0][-1] == "sycl,http,diagnostics", f"diag argv {d1} {d2}")
            expect([a for a, _ in mod.cargo_argvs(td)] == [a for a, _ in mod.cargo_argvs(root)], "default argv changed")
            man.write_text('[dependencies]\ndiagnostics = "1"\n[features]\nsycl = []\n', encoding="utf-8")
            expect(mod.cargo_argvs(td, diagnostics=True)[1][0][-1] == "sycl,http", "diagnostics outside [features]")
            # admin_args: the flag only when the binary lists it
            fake_exe = [sys.executable, "-c", "import sys; print(sys.argv[1:]); print('--enable-admin')", ]
            expect(mod.admin_args(fake_exe) == ["--enable-admin"], "flag listed")
            expect(mod.admin_args([sys.executable, "-c", "print('--host')"]) == [], "flag not listed")
            expect(mod.admin_args([str(Path(td) / "missing-bin")]) == [], "missing binary")
        exe = "laiath-api.exe" if os.name == "nt" else "laiath-api"
        expect(mod.server_bin(root) == [str(root / "laiath" / "target" / "release" / exe)], f"bin {mod.server_bin(root)}")
        pa = mod.pytest_argv(TEST_NODE, "1k", "http://127.0.0.1:1/v1")
        expect(pa[0] == sys.executable and pa[1:3] == ["-m", "pytest"], f"pytest argv {pa}")
        expect(pa[-3:] == [f"{TEST_NODE}[1k]", "--base-url", "http://127.0.0.1:1/v1"], f"pytest tail {pa}")
        p = subprocess.run(pa + ["--collect-only", "-q"], cwd=str(REPO), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=180)
        m = re.search(r"^(\d+) tests? collected", p.stdout, re.M)
        expect(p.returncode == 0 and m and m.group(1) == "1"
               and f"{TEST_NODE.rsplit('/', 1)[-1]}[1k]" in p.stdout,  # pytest.ini rootdir may print the nodeid rootdir-relative
               f"real collect-only rc={p.returncode}\n{p.stdout[-800:]}\n{p.stderr[-800:]}")
    finally:
        os.environ.update(saved)
    e = Env()
    try:
        r = e.run(role="base", LAIATH_PERF_CARGO=json.dumps([sys.executable, str(FIX / "fake_cargo.py")]))
        expect(r.returncode == 0, f"build+run rc={r.returncode}\n{r.stdout}\n{r.stderr}")
        recs = e.records("cargo.jsonl")
        expect(len(recs) == 2, f"cargo calls {len(recs)}")
        expect(all(os.path.samefile(c["cwd"], e.tree / "laiath") for c in recs), "cargo cwd is not <root>/laiath")
        expect(recs[0]["argv"][-4:] == ["-p", "laiath-engine", "--features", "sycl"]
               and recs[1]["argv"][-4:] == ["-p", "laiath-api", "--features", "sycl,http"], f"cargo argv {recs}")
        row("default-shipping")
    finally:
        e.cleanup()

    # tree-missing: no server_echo / no profile -> last line PERF_TREE_MISSING, exit 1, before any build
    e = Env(with_echo=False)
    try:
        r = e.run(role="base")
        expect(r.returncode == 1 and last_line(r.stdout).startswith("PERF_TREE_MISSING"), f"tree missing: {r.stdout!r}")
        expect(not e.records("cargo.jsonl"), "build ran in a tree without server_echo")
    finally:
        e.cleanup()
    e = Env()
    try:
        r = e.run(role="base", args=["--profile", "NOPE", "--test", TEST_NODE, "--points", "1k", "--key", "V99",
                                     "--model-dir", str(e.tmp / "models")])
        expect(r.returncode == 1 and last_line(r.stdout) == "PERF_TREE_MISSING profile:NOPE", f"profile: {r.stdout!r}")
        row("tree-missing")
    finally:
        e.cleanup()

    # model-dir-empty: no --model-dir and no LAIATH_MODEL_DIR -> PERF_TREE_MISSING model-dir before any cargo call
    e = Env()
    try:
        r = e.run(role="base", LAIATH_MODEL_DIR=None,
                  args=["--profile", "PERF-STUB", "--test", TEST_NODE, "--points", "1k", "--key", "V99"])
        expect(r.returncode == 1 and last_line(r.stdout) == "PERF_TREE_MISSING model-dir", f"model-dir: {r.stdout!r}")
        expect(not e.records("cargo.jsonl"), "build ran with an empty model dir")
        row("model-dir-empty")
    finally:
        e.cleanup()


def test_launch() -> None:
    src = RUNNER.read_text(encoding="utf-8")
    expect(len(src.encode("utf-8")) < 20000, f"runner source {len(src)} bytes is not < 20 KB")

    # own-child-only: stub never ready -> no pytest, non-zero, child gone, no process-kill tokens in the source
    e = Env()
    try:
        r = e.run(role="base", STUB_NEVER_READY="1", LAIATH_PERF_CAPTURE=FAKE_CAPTURE_ARGV,
                  args=e.argv("1k", None, "--ready-timeout", "3"))
        expect(r.returncode == 75, f"never-ready server rc={r.returncode} (want 75)")
        expect("PERF_SERVER_NOT_READY" in r.stdout, f"no PERF_SERVER_NOT_READY: {r.stdout!r}")
        expect(not e.records("pytest.jsonl"), "pytest started before readiness")
        port = int(re.search(r"--port (\d+)", r.stdout).group(1))
        expect(port_closed(port), "stub server still listening after the runner exited")
        bad = [t for t in FORBIDDEN if t in src]
        expect(not bad, f"forbidden tokens in the runner source: {bad}")
        row("own-child-only")

        # server-exit-fast: a server that exits fails fast (well before --ready-timeout)
        t0 = time.time()
        r = e.run(role="base", STUB_EXIT="3", args=e.argv("1k", None, "--ready-timeout", "120"))
        expect(r.returncode != 0 and "exited rc=3" in r.stdout, f"exit-fast: rc={r.returncode} {r.stdout!r}")
        expect(time.time() - t0 < 60, "a dead server was not detected quickly")
        row("server-exit-fast")
    finally:
        e.cleanup()

    # pytest-interp: default pytest prefix = the runner's sys.executable (a fake `pytest` package on PYTHONPATH)
    e = Env()
    try:
        pkg = e.tmp / "fakepkg" / "pytest"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("")
        (pkg / "__main__.py").write_text(
            f"import runpy\nrunpy.run_path({str(FIX / 'fake_pytest.py')!r}, run_name='__main__')\n")
        r = e.run(role="base", LAIATH_PERF_PYTEST=None, PYTHONPATH=str(e.tmp / "fakepkg"))
        expect(r.returncode == 0, f"default pytest prefix rc={r.returncode}\n{r.stdout}\n{r.stderr}")
        recs = e.records("pytest.jsonl")
        expect(len(recs) == 1 and os.path.normcase(os.path.realpath(recs[0]["executable"]))
               == os.path.normcase(os.path.realpath(sys.executable)), f"pytest interpreter {recs}")
        row("pytest-interp")
    finally:
        e.cleanup()

    # inline (python -c from the tmp tree) + launch/argv shape: server argv, pytest argv, cwd, report dir
    e = Env()
    try:
        r = e.run(role="base", inline=True)
        expect(r.returncode == 0, f"inline rc={r.returncode}\n{r.stdout}\n{r.stderr}")
        expect(lines_of(r.stdout, "PERF_BASE "), "inline run printed no PERF_BASE")
        recs = e.records("pytest.jsonl")
        port = int(re.search(r"^SERVER_ARGV .*--port (\d+)", r.stdout, re.M).group(1))
        expect(len(recs) == 1, "pytest runs")
        rc = recs[0]
        expect(rc["base_url"] == f"http://127.0.0.1:{port}/v1", f"base url {rc['base_url']} vs port {port}")
        expect(f"{TEST_NODE}[1k]" in rc["argv"] and rc["argv"].index("--base-url") == rc["argv"].index(f"{TEST_NODE}[1k]") + 1,
               f"pytest argv {rc['argv']}")
        expect(rc["ready_status"] == 200, f"pytest ran against a server that was not ready: {rc['ready_status']}")
        expect(os.path.samefile(rc["cwd"], e.tree), "pytest cwd is not the tree root (the runner cwd)")
        expect(rc["report_dir"] and not rc["report_dir"].startswith(str(e.tree)), "report dir inside the tree")
        stub = json.loads((e.rec / "stub.json").read_text(encoding="utf-8"))
        expect(stub[stub.index("--gguf") + 1].endswith("m.gguf") and stub[stub.index("--port") + 1] == str(port)
               and "--no-mtp" in stub and "--host" in stub, f"stub argv {stub}")
        expect(port_closed(port), "stub still listening after a normal run")
        row("pytest-argv")
        row("inline")
    finally:
        e.cleanup()


def test_ready() -> None:
    # ready-default-no-timeout: no --ready-timeout waits for a server that is ready only after a delay
    e = Env()
    try:
        r = e.run(role="base", STUB_READY_AFTER_S="4")
        expect(r.returncode == 0, f"delayed-ready default rc={r.returncode}\n{r.stdout}\n{r.stderr}")
        expect(len(e.records("pytest.jsonl")) == 1, "pytest did not run after the delayed ready")
        expect("PERF_SERVER_NOT_READY" not in r.stdout, f"unexpected NOT_READY: {r.stdout!r}")
        row("ready-default-no-timeout")

        # ready-explicit-captures: expiry with the server alive -> capture BEFORE the stop, exit 75
        r = e.run(role="base", STUB_NEVER_READY="1", LAIATH_PERF_CAPTURE=FAKE_CAPTURE_ARGV,
                  args=e.argv("1k", None, "--ready-timeout", "3"))
        expect(r.returncode == 75, f"explicit expiry rc={r.returncode}\n{r.stdout}")
        cap = json.loads((e.rec / "capture.json").read_text(encoding="utf-8"))
        a = cap["argv"]
        expect(a[:2] == ["hang", "--tree"] and a[2].isdigit() and a[3] == "--out"
               and a[4].endswith("ready-capture"), f"capture argv {a}")
        expect(cap["port_open"] is True, "capture ran after the server was stopped")
        m = re.search(r"^PERF_SERVER_NOT_READY pt=1k timeout capture=(\S.*)$", r.stdout, re.M)
        expect(m and m.group(1).endswith("ready-capture"), f"NOT_READY line: {r.stdout!r}")
        expect(len(e.records("pytest.jsonl")) == 1, "pytest started before readiness")
        port = int(re.search(r"--port (\d+)", r.stdout).group(1))
        expect(port_closed(port), "stub server still listening after the runner exited")
        # the capture dir outlives the driver and is not under the run's TemporaryDirectory
        cap_dir = Path(m.group(1))
        try:
            expect(cap_dir.is_dir(), f"capture dir {cap_dir} gone after the driver exited")
            expect(not any(p.startswith("perf_vs_base_") for p in cap_dir.parts),
                   f"capture dir {cap_dir} is under the run's temp dir")
        finally:
            shutil.rmtree(cap_dir.parent, ignore_errors=True)
        row("ready-explicit-captures")

        # ready-capture-none: default capture script absent from the tree -> capture=none, still exit 75
        (e.rec / "capture.json").unlink()
        ready_glob = lambda: set(Path(tempfile.gettempdir()).glob("laiath-perf-ready-*"))
        before = ready_glob()
        r = e.run(role="base", STUB_NEVER_READY="1", args=e.argv("1k", None, "--ready-timeout", "3"))
        expect(r.returncode == 75 and "PERF_SERVER_NOT_READY pt=1k timeout capture=none" in r.stdout,
               f"no-capture-script: rc={r.returncode} {r.stdout!r}")
        expect(not (e.rec / "capture.json").exists(), "a capture ran without the script")
        expect(ready_glob() <= before, f"capture=none created a dir: {ready_glob() - before}")
        row("ready-capture-none")
    finally:
        e.cleanup()

    # helper-default-no-timeout: the tree's wait_ready default is None and returns True for a stub ready after 1 s
    spec = importlib.util.spec_from_file_location("server_echo_under_test",
                                                  REPO / "workloads" / "tests_e2e" / "server_echo.py")
    echo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(echo)
    expect(inspect.signature(echo.wait_ready).parameters["timeout"].default is None,
           "server_echo.wait_ready timeout default is not None")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, STUB_READY_AFTER_S="1", STUB_MAX_S="60")  # the stub exits by itself after 60 s
    proc = subprocess.Popen([sys.executable, str(FIX / "stub_server.py"), "--port", str(port)], env=env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        # wait_ready with no timeout ends on ready or on the stub's exit (<= 60 s), so it terminates
        expect(echo.wait_ready(f"http://127.0.0.1:{port}", proc, interval=0.2) is True,
               "wait_ready without a timeout did not return True")
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    row("helper-default-no-timeout")


SUITES = {"roles": test_roles, "judge": test_judge, "build": test_build, "launch": test_launch, "ready": test_ready}


def main() -> None:
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or list(SUITES)
    for n in names:
        expect(n in SUITES, f"unknown suite {n!r} (have {sorted(SUITES)})")
    for n in names:
        SUITES[n]()
    print("ALL SUITES OK: " + " ".join(names))


if __name__ == "__main__":
    main()
