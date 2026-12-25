#!/usr/bin/env python
"""Stand-in for `pytest` (perf_vs_base.py C-INJECT LAIATH_PERF_PYTEST). Test file only.

Reads the node `<test>[<pt>]` and `--base-url <url>` from argv, GETs <url minus /v1>/ready
(proof it runs against the launched server), and writes `perf-sweep-<pt>.json` (test_perf_sweep.py
report schema: top-level `comparison` dict) into $LAIATH_WL_REPORT_DIR.
FAKE_PYTEST_METRICS=<json dict>: the `comparison` values (default below; None/0 allowed).
FAKE_PYTEST_RC=<n>: exit n without writing a report.
FAKE_PYTEST_RECORD=<file>: append one JSON line {executable, argv, cwd, base_url, ready_status, report_dir}.
"""
import json
import os
import re
import sys
import urllib.request

DEFAULT_METRICS = {
    "ttft_warm_ms": 100.0,
    "decode_tps_throttled": 18.0,
    "decode_tps_unthrottled": 20.0,
    "hit_prefill_ms": None,
    "accept_throttled": None,
    "decode_bw_util_pct": 0,
    "decode_bw_peak_gbps": 500.0,
    "sysman_enabled": False,
}

argv = sys.argv[1:]
node = next((a for a in argv if "::" in a or a.endswith("]")), "")
base_url = argv[argv.index("--base-url") + 1] if "--base-url" in argv else ""
m = re.search(r"\[([^\]]+)\]$", node)
pt = m.group(1) if m else "x"

status = None
try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    root = base_url[:-3] if base_url.endswith("/v1") else base_url
    with opener.open(root.rstrip("/") + "/ready", timeout=5) as r:
        status = r.status
except Exception as e:  # recorded, the test asserts 200
    status = f"error:{e}"

rdir = os.environ.get("LAIATH_WL_REPORT_DIR", "")
rec = os.environ.get("FAKE_PYTEST_RECORD")
if rec:
    with open(rec, "a", encoding="utf-8") as f:
        f.write(json.dumps({"executable": sys.executable, "argv": argv, "cwd": os.getcwd(),
                            "base_url": base_url, "ready_status": status,
                            "report_dir": rdir}) + "\n")

rc = int(os.environ.get("FAKE_PYTEST_RC", "0"))
if rc:
    sys.exit(rc)

metrics = json.loads(os.environ["FAKE_PYTEST_METRICS"]) if os.environ.get("FAKE_PYTEST_METRICS") \
    else DEFAULT_METRICS
with open(os.path.join(rdir, f"perf-sweep-{pt}.json"), "w", encoding="utf-8") as f:
    json.dump({"label": pt.upper(), "comparison": metrics}, f)
sys.exit(0)
