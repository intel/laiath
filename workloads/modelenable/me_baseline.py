#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Same-model baseline of a model-enable run: `promote` freezes a fully passing run, `check` (row5) judges a later run.

    me_baseline.py promote --model M --from OUT --commit SHA
    me_baseline.py check   --model M --from OUT

promote writes baselines/<M>.json only when every tier report in OUT (me_2a, me_2b1, me_2b2, me_2c .json) is PASS at
SHA (a 2b-2 report with reference_level none is NOT_RUN and is recorded as absent). The baseline holds the sha256 of
each 2a cell's content and the numeric 2b metrics. check compares a fresh run in OUT with it: every 2a cell must hash
equal and no 2b metric may be worse than its baseline by more than MARGIN. No baseline -> `ME_ROW5 NOT_RUN`.
Report: <OUT>/me_row5.json.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import me_report  # noqa: E402

HERE = Path(__file__).resolve().parent
BASELINES = HERE / "baselines"
TIERS = ("2a", "2b1", "2b2", "2c")
MARGIN = 0.05  # relative slack of a 2b metric against its baseline value


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load(src, tier):
    p = Path(src) / me_report.FILES[tier]
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def cell_hashes(report):
    """{`<prompt_id>:<thinking>`: sha256 of the run-1 content} of a 2a report."""
    return {f"{c['prompt_id']}:{c['thinking']}": sha(c["content"]) for c in report["cells"] if c["run"] == 1}


def metric_values(report):
    """Numeric 2b metrics that are judged: kl* (lower is better) and *top1* (higher is better)."""
    return {k: v for k, v in report["metrics"].items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and (k.startswith("kl") or "top1" in k)}


def worse(key, cur, base):
    slack = MARGIN * abs(base) + 1e-9
    return cur > base + slack if key.startswith("kl") else cur < base - slack


def compare(baseline, current):
    """Per-cell compare of two {cell: sha256} maps -> (results, n_identical, n_diverged). A cell missing on
    either side is ERROR."""
    results = []
    for cell in sorted(set(baseline) | set(current)):
        if cell not in baseline or cell not in current:
            results.append({"cell": cell, "status": "ERROR", "identical": False,
                            "error": "missing in " + ("baseline" if cell not in baseline else "current run")})
        else:
            results.append({"cell": cell, "status": "OK", "identical": baseline[cell] == current[cell]})
    n_identical = sum(r["identical"] for r in results)
    return results, n_identical, len(results) - n_identical


def promote(model, src, commit, baseline_dir=BASELINES, manifest_path=None):
    reports = {t: load(src, t) for t in TIERS}
    for t, r in reports.items():
        none_ref = t == "2b2" and r is not None and r["verdict"] == "NOT_RUN" and r["reference_level"] == "none"
        if r is None:
            reason = "no report"
        elif r["commit"] != commit:
            reason = f"commit {r['commit']} is not {commit}"
        elif r["verdict"] != "PASS" and not none_ref:
            reason = f"verdict {r['verdict']}"
        else:
            continue
        print(f"BASELINE_REFUSED tier={t} {reason}")
        return 1
    manifest = json.loads((Path(manifest_path) if manifest_path else HERE / "manifests" / f"{model}.json").read_text(encoding="utf-8"))
    baseline = {"model": model, "commit": commit, "gguf_sha256": manifest["gguf_sha256"], "server_args": manifest["server_args"],
                "date": datetime.date.today().isoformat(), "2a": cell_hashes(reports["2a"]),
                "2b1": metric_values(reports["2b1"]), "2b2": None if reports["2b2"]["verdict"] == "NOT_RUN" else metric_values(reports["2b2"])}
    path = Path(baseline_dir) / f"{model}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline, indent=1) + "\n", encoding="utf-8")
    print(f"ME_BASELINE promoted {path} cells={len(baseline['2a'])} 2b2={'recorded' if baseline['2b2'] else 'absent'}")
    return 0


def check(model, src, baseline_dir=BASELINES):
    """Row5: 0 on PASS or NOT_RUN, 1 on FAIL."""
    path = Path(baseline_dir) / f"{model}.json"
    if not path.exists():
        print(me_report.write(src, "row5", "NOT_RUN", model=model))
        return 0
    base = json.loads(path.read_text(encoding="utf-8"))
    r2a = load(src, "2a")
    if r2a is None:
        print(f"ROW5 FAIL no {me_report.FILES['2a']} in {src}")
        return 1
    results, n_identical, n_diverged = compare(base["2a"], cell_hashes(r2a))
    for r in results:
        print(f"{r['cell']}: {'ERROR' if r['status'] == 'ERROR' else 'IDENTICAL' if r['identical'] else 'DIVERGED'}")
    print(f"{n_identical}/{len(results)} IDENTICAL, {n_diverged}/{len(results)} DIVERGED")
    failures = [{"prompt_id": r["cell"], "position": None, "layer": None,
                 "reason": r.get("error", "content hash differs from the baseline")} for r in results if not r["identical"]]
    metrics = {}
    for tier in ("2b1", "2b2"):
        if base[tier] is None:
            continue
        cur = load(src, tier)
        cur_metrics = metric_values(cur) if cur and cur["verdict"] == "PASS" else {}
        for key, val in base[tier].items():
            metrics[f"{tier}.{key}"] = cur_metrics.get(key)
            if key not in cur_metrics or worse(key, cur_metrics[key], val):
                failures.append({"prompt_id": None, "position": None, "layer": None,
                                 "reason": f"{tier} {key}: {cur_metrics.get(key)} against baseline {val} (margin {MARGIN})"})
    for f in failures:
        print(f"ROW5 FAIL {f['prompt_id']} {f['reason']}")
    samples = [{"prompt_id": c["prompt_id"], "thinking": c["thinking"], "text": c["content"]} for c in r2a["cells"] if c["run"] == 1][:4]
    ok = not failures
    print(me_report.write(src, "row5", "PASS" if ok else "FAIL", model=model, gguf_sha256=base["gguf_sha256"], samples=samples,
                          samples_used=len(results), failures=failures,
                          metrics=dict(metrics, n_identical=n_identical, n_diverged=n_diverged, baseline_commit=base["commit"])))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("promote", "check"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--from", dest="src", required=True, help="output directory of the tier runs")
    ap.add_argument("--commit", help="promote: the commit every report must carry")
    ap.add_argument("--baseline-dir", default=str(BASELINES), help="directory of the baseline files (default: the committed baselines/)")
    ap.add_argument("--manifest", help="promote: manifest json (default: manifests/<model>.json next to this file)")
    a = ap.parse_args(argv)
    if a.action == "promote":
        if not a.commit:
            ap.error("promote needs --commit")
        return promote(a.model, a.src, a.commit, a.baseline_dir, a.manifest)
    return check(a.model, a.src, a.baseline_dir)


if __name__ == "__main__":
    sys.exit(main())
