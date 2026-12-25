# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Metamorphic + validity bundle driver (plan.md MR / SM1 / S1; DA-10).

Model-agnostic. Live use (run-through only):
  LAIATH_API=http://127.0.0.1:8080/v1 python test_metamorphic_bundle.py \
      --control-tokens '<|im_end|>,<|channel>,<channel|>' [--spec-off-url URL]
`check_bundle` is the single implementation; the stub unit test imports it.

`runs` layout:  {relation: [(run_a, run_b), ...], "probes": [(expected_tokens, run), ...]}
run = {"key": str, "text": str, "finish_reason": str|None, "completion_tokens": int|None}
"""
import argparse
import json
import os
import sys
import threading
import urllib.request

import pytest

# Printed at start. spec_on_vs_off runs only when the caller supplies a spec-off server.
RELATIONS = ["solo_vs_batched", "stream_vs_nonstream", "spec_on_vs_off",
             "prefix_hit_vs_miss", "run_vs_run"]

MAX_TOKENS = 16
# PROXY values: written by hand for a generic instruct model; a measurement on a
# known-good model replaces them in the run-through (P1). Length is controlled by
# the prompt wording, never by max_tokens.
PROBES = [
    ("p1", "Reply with exactly one word, the colour of a clear daytime sky. Output only that word.", 1),
    ("p2", "Reply with exactly two words: the name of the Earth moon, prefixed by 'the'. Output only those words.", 2),
    ("p3", "Reply with exactly three words: a greeting that says good morning. Output only those words.", 3),
]
PROBE_SLACK = 0          # allowed |completion_tokens - probe length|; PROXY until measured
REP_NGRAM = 4            # word n-gram size for the repetition bound
REP_MAX = 4              # PROXY: a 16-token answer repeating one 4-gram > 4 times is degenerate


def _ngram_repeat(text, n=REP_NGRAM):
    words = text.split()
    seen = {}
    for i in range(len(words) - n + 1):
        g = tuple(words[i:i + n])
        seen[g] = seen.get(g, 0) + 1
    return max(seen.values()) if seen else 0


def _validity(run, control_tokens, max_tokens):
    """SM1 predicates for one run; returns failure strings."""
    out = []
    for tok in control_tokens:
        if tok and tok in run["text"]:
            out.append(f"SM1 FAIL control-token text {tok!r} in content of {run['key']}")
    if _ngram_repeat(run["text"]) > REP_MAX:
        out.append(f"SM1 FAIL n-gram repetition > {REP_MAX} in {run['key']}")
    ct = run.get("completion_tokens")
    if ct is not None and ct > max_tokens:
        out.append(f"SM1 FAIL completion_tokens {ct} > max_tokens {max_tokens} in {run['key']}")
    return out


def check_bundle(runs, control_tokens, max_tokens=MAX_TOKENS, probe_slack=PROBE_SLACK):
    """Return the list of failure strings (empty = bundle accepted)."""
    fails = []
    for rel in RELATIONS:
        for a, b in runs.get(rel, []):
            if a["text"] != b["text"] or a["finish_reason"] != b["finish_reason"]:
                fails.append(f"{rel} FAIL {a['key']}: {a['text']!r}/{a['finish_reason']} != "
                             f"{b['text']!r}/{b['finish_reason']}")
            for r in (a, b):
                fails += _validity(r, control_tokens, max_tokens)
    for expected, r in runs.get("probes", []):
        fails += _validity(r, control_tokens, max_tokens)
        if r["finish_reason"] != "stop":
            fails.append(f"SM1 FAIL probe {r['key']} finish_reason {r['finish_reason']} != stop")
        ct = r.get("completion_tokens")
        if ct is None or abs(ct - expected) > probe_slack:
            fails.append(f"SM1 FAIL probe {r['key']} completion_tokens {ct} != {expected}")
    return fails


def request_once(base_url, model, key, prompt, stream, tag, max_tokens=MAX_TOKENS):
    """One greedy chat request; `tag` goes in X-Bundle-Relation (a stub may key on it)."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0, "max_tokens": max_tokens, "stream": stream}
    if stream:
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "X-Bundle-Relation": tag})
    text, fr, ct = "", None, None
    with urllib.request.urlopen(req, timeout=120) as resp:
        if not stream:
            j = json.loads(resp.read())
            ch = j["choices"][0]
            text, fr = ch["message"]["content"] or "", ch["finish_reason"]
            ct = (j.get("usage") or {}).get("completion_tokens")
        else:
            for line in resp:
                line = line.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                j = json.loads(line[5:])
                if j.get("usage"):
                    ct = j["usage"].get("completion_tokens")
                for ch in j.get("choices", []):
                    text += (ch.get("delta") or {}).get("content") or ""
                    fr = ch.get("finish_reason") or fr
    return {"key": key, "text": text, "finish_reason": fr, "completion_tokens": ct}


def model_id(base_url):
    with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=30) as r:
        return json.loads(r.read())["data"][0]["id"]


def collect_runs(base_url, spec_off_url=None, probes=PROBES):
    """Run every pair for every probe prompt. Bounded: len(probes) threads, fixed calls."""
    model = model_id(base_url)
    runs = {r: [] for r in RELATIONS}
    runs["probes"] = []
    solo = {k: request_once(base_url, model, k, p, False, "solo/a") for k, p, _ in probes}
    batched = {}

    def _w(k, p):
        batched[k] = request_once(base_url, model, k, p, False, "batched/b")
    th = [threading.Thread(target=_w, args=(k, p)) for k, p, _ in probes]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for k, p, n in probes:
        runs["probes"].append((n, solo[k]))
        runs["solo_vs_batched"].append((solo[k], batched[k]))
        runs["stream_vs_nonstream"].append(
            (solo[k], request_once(base_url, model, k, p, True, "stream/b")))
        if spec_off_url:
            runs["spec_on_vs_off"].append(
                (solo[k], request_once(spec_off_url, model_id(spec_off_url), k, p, False, "spec_off/b")))
        runs["prefix_hit_vs_miss"].append(
            (solo[k], request_once(base_url, model, k, p, False, "prefix_hit/b")))
        runs["run_vs_run"].append(
            (solo[k], request_once(base_url, model, k, p, False, "run/b")))
    if not spec_off_url:
        print("RELATION spec_on_vs_off skipped reason=feature absent (no --spec-off-url)")
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("LAIATH_API", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--control-tokens", default=os.environ.get("CONTROL_TOKENS", ""),
                    help="comma-separated control-token texts from the registry row (A2)")
    ap.add_argument("--spec-off-url", default=None)
    a = ap.parse_args(argv)
    toks = [t for t in a.control_tokens.split(",") if t]
    print("RELATIONS", ",".join(RELATIONS))
    fails = check_bundle(collect_runs(a.base_url, a.spec_off_url), toks)
    for f in fails:
        print(f)
    print("BUNDLE", "FAIL" if fails else "PASS")
    return 1 if fails else 0


# pytest entry (live; skipped unless a server URL is exported)
# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.model('server-bound')
def test_bundle_live():
    if not os.environ.get("LAIATH_API"):
        pytest.skip("LAIATH_API not set")
    toks = [t for t in os.environ.get("CONTROL_TOKENS", "").split(",") if t]
    assert check_bundle(collect_runs(os.environ["LAIATH_API"], os.environ.get("SPEC_OFF_URL")), toks) == []


if __name__ == "__main__":
    sys.exit(main())
