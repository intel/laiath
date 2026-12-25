# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""CLI for the executable model (item (a)): run seeded traces against the real hooks and report divergences.

  python selfcheck_run.py run --seeds 0:200 [--jobs 8] [--out model-run.md] [--shrink]
  python selfcheck_run.py one --seed 17            # print the violations of one trace in full
  python selfcheck_run.py smoke                     # a few seeds, exit 1 on any divergence (used by the unit test)

Each divergence is reported with the seed and a minimal trace (ddmin over steps, keeping the same violation kind).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import selfcheck_gen as G          # noqa: E402
import selfcheck_world as W        # noqa: E402


COVERAGE, UNSPEC = {}, set()


def kinds_of(trace, hooks_dir=None):
    try:
        v, _w = W.run_one(trace, hooks_dir=hooks_dir)
        COVERAGE.update(_w.cov)
        UNSPEC.update(_w.unspecified_seen)
    except Exception as e:                                           # noqa: BLE001 - a driver crash is itself a finding
        return [{"kind": "driver-crash", "expected": None, "actual": repr(e), "step": {}, "index": -1}]
    return v


def _seed_job(args):
    seed, hooks_dir = args
    tr = G.gen_trace(seed)
    COVERAGE.clear()
    UNSPEC.clear()
    v = kinds_of(tr, hooks_dir)
    return seed, tr["scenario"], len(tr["steps"]), v, dict(COVERAGE), sorted(UNSPEC)


def shrink(trace, kind, hooks_dir=None, budget=60):
    """ddmin over the trace steps keeping a violation of `kind`."""
    steps = list(trace["steps"])
    n = 2
    runs = 0

    def bad(ss):
        nonlocal runs
        runs += 1
        t = dict(trace, steps=ss)
        return any(v["kind"] == kind for v in kinds_of(t, hooks_dir))

    while len(steps) >= 2 and runs < budget:
        chunk = max(1, len(steps) // n)
        reduced = False
        for i in range(0, len(steps), chunk):
            cand = steps[:i] + steps[i + chunk:]
            if cand and bad(cand):
                steps, n, reduced = cand, max(n - 1, 2), True
                break
        if not reduced:
            if chunk == 1:
                break
            n = min(len(steps), n * 2)
    return dict(trace, steps=steps)


def brief_step(st):
    """One-line rendering of a step for reports."""
    d = {k: v for k, v in st.items() if k not in ("turn",)}
    t = st.get("turn")
    if t:
        ents = [e.get("k") + (":" + str(e.get("form") or e.get("tool") or "")) for e in t["entries"]]
        fin = t["final"]
        d["turn"] = {"entries": ents, "final_lines": [ln.get("kind") for ln in fin["lines"]],
                     "final_blocks": [b["id"] + "v%d" % b["ver"] for b in fin["blocks"]],
                     "final_in_tr": t["final_in_tr"], "transcript": t["transcript"]}
    return json.dumps(d, sort_keys=True, default=str)


def run_range(seeds, jobs, hooks_dir=None):
    out = []
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for r in ex.map(_seed_job, [(s, hooks_dir) for s in seeds], chunksize=2):
            out.append(r)
    return out


def report(results, seeds, do_shrink, hooks_dir=None, elapsed=0.0):
    by_kind = defaultdict(list)
    for seed, scen, nsteps, viols, _cov, _un in results:
        for v in viols:
            by_kind[v["kind"]].append((seed, v))
    lines = ["# Model run", "", "Seeds %s..%s (%d traces), %d steps in total, %.0f s." % (
        seeds[0], seeds[-1], len(seeds), sum(r[2] for r in results), elapsed), ""]
    scen = Counter(r[1] for r in results)
    lines += ["Scenarios: " + ", ".join("%s=%d" % kv for kv in sorted(scen.items())), ""]
    clean = sum(1 for r in results if not r[3])
    lines += ["Traces with no divergence: %d of %d." % (clean, len(results)), "",
              "## Divergences by kind", "", "| kind | count | seeds (first 8) |", "|---|---|---|"]
    for k, lst in sorted(by_kind.items(), key=lambda kv: -len(kv[1])):
        lines.append("| %s | %d | %s |" % (k, len(lst), ", ".join(str(s) for s in sorted({s for s, _ in lst})[:8])))
    lines.append("")
    cov = Counter()
    unspec = Counter()
    for r in results:
        cov.update(r[4])
        unspec.update(r[5])
    lines += ["## Event coverage (surface/stage/action/released_by/outcome)", "", "| event | count |", "|---|---|"]
    for k, n in sorted(cov.items()):
        lines.append("| %s | %d |" % (k, n))
    import selfcheck_model as M
    lines += ["", "## Ambiguities", "",
              "All %d are decided (DR-A01..DR-A14, K35..K41); no divergence is tolerated, every one is a defect. Traces that still carry an "
              "`unspecified` tag: %d." % (len(M.AMBIGUITIES), len(unspec)), ""]
    if do_shrink:
        lines += ["## Minimal traces", ""]
        for k, lst in sorted(by_kind.items()):
            seed, v = lst[0]
            mt = shrink(G.gen_trace(seed), k, hooks_dir)
            lines += ["### %s (seed %d, minimal trace %d steps)" % (k, seed, len(mt["steps"])), ""]
            for st in mt["steps"]:
                lines.append("- `%s`" % brief_step(st))
            vs = [x for x in kinds_of(mt, hooks_dir) if x["kind"] == k][:1]
            for x in vs:
                lines.append("- expected `%s`" % json.dumps(x["expected"], default=str)[:400])
                lines.append("- actual `%s`" % json.dumps(x["actual"], default=str)[:400])
            lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--seeds", default="0:100")
    r.add_argument("--jobs", type=int, default=max(2, (os.cpu_count() or 4) // 2))
    r.add_argument("--out")
    r.add_argument("--shrink", action="store_true")
    o = sp.add_parser("one")
    o.add_argument("--seed", type=int, required=True)
    o.add_argument("--shrink", action="store_true")
    sp.add_parser("smoke")
    f = sp.add_parser("first")
    f.add_argument("--seeds", default="0:44")
    a = ap.parse_args(argv)
    if a.cmd == "one":
        tr = G.gen_trace(a.seed)
        vs = kinds_of(tr)
        for v in vs:
            print(v["kind"], "#%s" % v.get("index"), "\n  step    ", brief_step(v["step"])[:300],
                  "\n  expected", json.dumps(v["expected"], default=str)[:500], "\n  actual  ", json.dumps(v["actual"], default=str)[:500])
        print("violations:", len(vs))
        return 1 if vs else 0
    if a.cmd == "first":                       # sequential, stops at the first divergence (used by the mutation run)
        lo, hi = (int(x) for x in a.seeds.split(":"))
        for sd in range(lo, hi):
            vs = kinds_of(G.gen_trace(sd))
            if vs:
                print("seed %d diverges: %s" % (sd, vs[0]["kind"]))
                return 1
        for sd in range(G.FIXED_BASE, G.FIXED_BASE + G.FIXED_N):      # the fixed claim-ledger traces (R1-w7reviewb-15)
            vs = kinds_of(G.gen_trace(sd))
            if vs:
                print("seed %d diverges: %s" % (sd, vs[0]["kind"]))
                return 1
        return 0
    if a.cmd == "smoke":
        res = run_range(list(range(0, 12)), 4)
        bad = [(s, [v["kind"] for v in vs]) for s, _sc, _n, vs, _c, _u in res if vs]
        print("smoke: %d traces, %d diverged %s" % (len(res), len(bad), bad))
        return 1 if bad else 0
    lo, hi = (int(x) for x in a.seeds.split(":"))
    seeds = list(range(lo, hi))
    t0 = time.time()
    res = run_range(seeds, a.jobs)
    text = report(res, seeds, a.shrink, None, time.time() - t0)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text[:4000])
    return 0 if all(not r[3] for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
