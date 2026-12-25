#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Collect a read-only live-signal bundle from a running laiath-api server.

This is Step 0 of `skills/governance/laiath-prod-incident-triage.md` and the
mechanical half of `diagnose.md`'s Step 0 — it exists so the `runner` agent
can own the collection (judgment-free, deterministic, no interpretation)
instead of an opus-tier `diagnose` agent spending calls on raw curl/parsing.
`diagnose` reads the SUMMARY.txt this script emits and does the actual
reasoning; this script never guesses at a root cause, only reports what the
server's own endpoints returned plus a handful of threshold-triggered
`signals` lines that are pure arithmetic on that response, not judgment.

No third-party dependencies (stdlib only).

Usage:
    python incident_bundle.py collect --base-url http://127.0.0.1:8080 --outdir ./laiath-incident-bundle
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional
from urllib import error, request

ENDPOINTS = (
    ("text", "health.txt", "/health"),
    ("json", "ready.json", "/ready"),
    ("json", "stats.json", "/v1/stats"),
    ("text", "metrics.txt", "/v1/metrics"),
)


def fetch(base_url: str, path: str, timeout: float) -> dict[str, Any]:
    url = base_url.rstrip("/") + path
    req = request.Request(url)
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return {"ok": True, "status": resp.status, "body": body}
    except error.HTTPError as e:
        # /ready returns 503 by design when not ready — still a successful
        # fetch, just an unhealthy status. Capture the body either way.
        body = e.read().decode("utf-8", errors="replace")
        return {"ok": True, "status": e.code, "body": body}
    except Exception as e:  # noqa: BLE001 — report any failure, never raise
        return {"ok": False, "status": -1, "error": f"{type(e).__name__}: {e}"}


def collect_bundle(base_url: str, outdir: Optional[str], timeout: float) -> Path:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    bundle_dir = Path(outdir or f"./laiath-incident-bundle_{timestamp}").resolve()
    bundle_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    for kind, filename, path in ENDPOINTS:
        result = fetch(base_url, path, timeout)
        results[path] = result
        out_path = bundle_dir / filename
        if not result["ok"]:
            out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            continue
        if kind == "text":
            out_path.write_text(result["body"], encoding="utf-8")
        else:
            # Write verbatim — don't re-serialize (preserves exact server
            # formatting for anyone diffing bundles across incidents).
            out_path.write_text(result["body"], encoding="utf-8")

    (bundle_dir / "metadata.json").write_text(
        json.dumps(
            {"base_url": base_url, "collected_at": timestamp, "timeout_seconds": timeout},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    write_summary(bundle_dir, results)
    return bundle_dir


def try_json(body: str) -> Optional[dict[str, Any]]:
    try:
        return json.loads(body)
    except (json.JSONDecodeError, TypeError):
        return None


def write_summary(bundle_dir: Path, results: dict[str, dict[str, Any]]) -> None:
    health = results.get("/health", {})
    ready = results.get("/ready", {})
    stats_raw = results.get("/v1/stats", {})
    stats = try_json(stats_raw.get("body", "")) or {}

    session = stats.get("session", {}) or {}
    radix = stats.get("radix_cache", {}) or {}
    offload = stats.get("offload_stats", {}) or {}
    hist = stats.get("histograms", {}) or {}

    lines = [
        f"Bundle: {bundle_dir}",
        f"Health: /health status={health.get('status')} "
        f"/ready status={ready.get('status')}",
        f"Max ctx: {stats.get('max_ctx', 'n/a')}",
        "Scheduler (session): "
        f"admitted={session.get('scheduler_admitted', 'n/a')} "
        f"rejected={session.get('scheduler_rejected', 'n/a')} "
        f"queue_depth_p95={session.get('scheduler_queue_depth_p95', 'n/a')}",
        "Radix cache: "
        f"hit_rate={radix.get('hit_rate', 'n/a')} "
        f"hits={radix.get('prefix_match_hits', 'n/a')} "
        f"misses={radix.get('prefix_match_misses', 'n/a')} "
        f"evictions={radix.get('evictions', 'n/a')}",
        "Offload: "
        f"enabled={offload.get('enabled', 'n/a')} "
        f"restore_misses={offload.get('restore_misses', 'n/a')} "
        f"budget_evictions={offload.get('budget_evictions', 'n/a')}",
        "Latency (session histograms, ms): "
        f"ttft_p50/p95/p99={hist.get('ttft_p50', 'n/a')}/{hist.get('ttft_p95', 'n/a')}/{hist.get('ttft_p99', 'n/a')} "
        f"tpot_p50/p95/p99={hist.get('tpot_p50', 'n/a')}/{hist.get('tpot_p95', 'n/a')}/{hist.get('tpot_p99', 'n/a')}",
        f"Kernel fallbacks (session): {session.get('kernel_fallbacks', 'n/a')}",
        "",
        "What stands out:",
    ]

    signals: list[str] = []
    if not health.get("ok") or health.get("status") != 200:
        signals.append(
            "/health did not return 200 — this is a startup/crash/hang problem, "
            "not a live-signal-collection problem. Go to Step 1 (crash bundle)."
        )
    if ready.get("status") == 503:
        signals.append("/ready=503 — server alive but not ready (still loading, or unhealthy).")
    if isinstance(session.get("scheduler_rejected"), (int, float)) and session["scheduler_rejected"] > 0:
        signals.append(
            f"scheduler_rejected={session['scheduler_rejected']} > 0 — admission/capacity "
            "pressure. See debug-decision-tree Branch G before suspecting a kernel regression."
        )
    hits = radix.get("prefix_match_hits", 0) or 0
    misses = radix.get("prefix_match_misses", 0) or 0
    if isinstance(hits, (int, float)) and isinstance(misses, (int, float)) and (hits + misses) > 0:
        hit_rate = radix.get("hit_rate")
        if isinstance(hit_rate, (int, float)) and hit_rate < 0.5:
            signals.append(
                f"radix_cache.hit_rate={hit_rate:.3f} is low with {int(hits + misses)} match "
                "attempts — suspect cache eviction or a prompt-shape/deploy change, not kernel "
                "math. A/B with LAIATH_FORCE_DISABLE_RADIX (debug-decision-tree Branch F)."
            )
    if offload.get("enabled") and isinstance(offload.get("restore_misses"), (int, float)) and offload["restore_misses"] > 0:
        signals.append(
            f"offload_stats.restore_misses={offload['restore_misses']} — NVMe offload budget/"
            "eviction pressure (debug-decision-tree Branch H direction 3)."
        )
    if isinstance(session.get("kernel_fallbacks"), (int, float)) and session["kernel_fallbacks"] > 0:
        signals.append(
            f"kernel_fallbacks={session['kernel_fallbacks']} > 0 — an ESIMD path fell back to "
            "scalar. Perf regression signal, not a correctness signal on its own."
        )
    if not signals:
        signals.append(
            "No threshold-triggered signal from this snapshot. Expected for most LAIATH "
            "correctness/kernel bugs — this bundle only rules out the orchestration layer, "
            "it does not diagnose. Proceed to Step 1 (bundle) / Step 2 (save request)."
        )

    lines.extend(f"- {s}" for s in signals)

    (bundle_dir / "SUMMARY.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect", help="Collect a live-signal bundle")
    collect.add_argument("--base-url", required=True)
    collect.add_argument("--outdir", default=None)
    collect.add_argument("--timeout", type=float, default=10.0)

    args = parser.parse_args()

    if args.command == "collect":
        bundle_dir = collect_bundle(args.base_url, args.outdir, args.timeout)
        print(bundle_dir)
        print((bundle_dir / "SUMMARY.txt").read_text(encoding="utf-8"))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
