#!/usr/bin/env python3
"""Compare a perf-sweep metrics JSON against a stored base baseline.

  perf_compare.py extract <perf-sweep-*.json> <quality-*.json|-> <out.json>
      -> writes {decode_tps, ttft_ms, output} (baseline / head record)
  perf_compare.py compare <base.json> <head.json>
      -> prints PERF_RATIO decode_tps / ttft_ms (4 decimals) + QUALITY_MATCH
         exits 1 when decode ratio is outside 1.0 +/- 3%, ttft ratio > 1.05,
         or greedy output differs (plan.md:235).
  perf_compare.py --selftest
"""
import json
import sys


def extract(metrics_path, quality_path):
    m = json.load(open(metrics_path, encoding="utf-8"))
    c = m["comparison"]
    out = (m.get("phase5_radix_hit") or {}).get("output_text")
    if out is None and quality_path and quality_path != "-":
        q = json.load(open(quality_path, encoding="utf-8"))
        out = q["interactions"][0]["output"]
    return {"decode_tps": float(c["decode_tps_unthrottled"]),
            "ttft_ms": float(c["ttft_warm_ms"]), "output": out or ""}


def compare(base, head):
    r_tps = head["decode_tps"] / base["decode_tps"]
    r_ttft = head["ttft_ms"] / base["ttft_ms"]
    same = base["output"] == head["output"]
    print(f"PERF_RATIO decode_tps={head['decode_tps']:.4f} base={base['decode_tps']:.4f} ratio={r_tps:.4f}")
    print(f"PERF_RATIO ttft_ms={head['ttft_ms']:.4f} base={base['ttft_ms']:.4f} ratio={r_ttft:.4f}")
    print("QUALITY_MATCH " + ("identical" if same else "differs"))
    ok = abs(r_tps - 1.0) <= 0.03 and r_ttft <= 1.05 and same
    return 0 if ok else 1


def selftest():
    b = {"decode_tps": 10.0, "ttft_ms": 1000.0, "output": "x"}
    assert compare(b, dict(b)) == 0
    assert compare(b, {**b, "decode_tps": 9.5}) == 1
    assert compare(b, {**b, "ttft_ms": 1100.0}) == 1
    assert compare(b, {**b, "output": "y"}) == 1
    assert compare(b, {**b, "decode_tps": 10.2, "ttft_ms": 900.0}) == 0
    import os
    import tempfile
    d = tempfile.mkdtemp()
    mp = os.path.join(d, "m.json")
    json.dump({"comparison": {"decode_tps_unthrottled": 3.5, "ttft_warm_ms": 120.0},
               "phase5_radix_hit": {"output_text": "hello"}}, open(mp, "w"))
    assert extract(mp, None) == {"decode_tps": 3.5, "ttft_ms": 120.0, "output": "hello"}
    qp = os.path.join(d, "q.json")
    json.dump({"interactions": [{"output": "fromq"}]}, open(qp, "w"))
    json.dump({"comparison": {"decode_tps_unthrottled": 1, "ttft_warm_ms": 2}}, open(mp, "w"))
    assert extract(mp, qp)["output"] == "fromq"
    print("PERF SELFTEST PASS")
    return 0


def main(argv):
    if argv[1:] == ["--selftest"]:
        return selftest()
    if len(argv) == 5 and argv[1] == "extract":
        json.dump(extract(argv[2], argv[3]), open(argv[4], "w", encoding="utf-8"))
        return 0
    if len(argv) == 4 and argv[1] == "compare":
        return compare(json.load(open(argv[2])), json.load(open(argv[3])))
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
