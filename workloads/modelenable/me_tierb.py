#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tier B in repo (C-TIERB): serve the conformance corpus through laiath-api and leave the engine prompt-id dump.

  me_tierb.py --gguf <g> --corpus <corpus.jsonl> --out <dir>

Starts me_client.Server (--max-concurrent 1 so dump-line order == corpus-line order), posts every corpus request to
/v1/chat/completions (max_tokens 16, temperature 0), prints `ME_TIERB posted=<n> ok=<k> dump=<path>`.
tools/tok-conformance/compare.py then reads the dump. No file outside this repo is read."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import me_client


def load_expect_reject(path):
    """Indices whose reason starts with `no-reference:` in the compare.py expected-divergences file."""
    if not path:
        return set()
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if isinstance(doc, list):
        return set()
    return {int(e["request_index"]) for e in doc.get("divergences", [])
            if str(e.get("reason", "")).startswith("no-reference:")}


def exit_code(posted, ok, rejected, expect_reject):
    """0 iff the non-200 outcomes are exactly the expected no-reference indices and each answered 400.
    `rejected` = {idx: status} of every non-200 outcome (an exception records None)."""
    if set(rejected) != set(expect_reject):
        return 1
    return 0 if all(s == 400 for s in rejected.values()) else 1


def filter_dump(lines, own_ns):
    """C-BGLOAD: keep only the dump lines of this driver's own requests. The engine dump carries no request id, so each
    own request is matched by the `usage.prompt_tokens` its response reported, in post order (own requests are posted
    one at a time, so their dump lines keep that order); every unmatched line (a background filler) is dropped.
    `own_ns` = prompt_tokens per accepted request, in post order. Returns the kept lines with `i` renumbered 0..k-1;
    when a count is unknown (None) or an own request has no line, the input is returned unchanged (never a silent drop)."""
    if not own_ns or any(n is None for n in own_ns):
        return list(lines)
    recs = [json.loads(ln) for ln in lines if ln.strip()]
    kept, pos = [], 0
    for n in own_ns:
        while pos < len(recs) and recs[pos].get("n") != n:
            pos += 1
        if pos >= len(recs):
            return list(lines)
        kept.append(recs[pos])
        pos += 1
    for i, r in enumerate(kept):
        r["i"] = i
    return [json.dumps(r, separators=(",", ":")) for r in kept]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expected-divergences", default=None)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--exe", default=str(me_client.REPO / "laiath" / "target" / "release" / "laiath-api.exe"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-concurrent", type=int, default=1, help="server --max-concurrent (default 1)")
    ap.add_argument("--max-ctx", type=int, default=32768, help="server --max-ctx (default 32768)")
    ap.add_argument("--pool-blocks", type=int, default=520, help="server --pool-blocks (default 520)")
    a = ap.parse_args(argv)

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dump = out / "dump.jsonl"
    dump.write_text("", encoding="utf-8")  # the engine appends; start empty
    reqs = []
    with open(a.corpus, encoding="utf-8") as f:
        reqs = [json.loads(line) for line in f if line.strip()]

    env = me_client.strip_env(os.environ)
    env["LAIATH_DUMP_PROMPT_IDS"] = dump.as_posix()  # absolute, forward-slash Windows path
    srv = me_client.Server(a.exe, a.gguf, ["--max-concurrent", str(a.max_concurrent), "--max-ctx", str(a.max_ctx),
                                  "--pool-blocks", str(a.pool_blocks)], env, out)
    srv.start()
    expect_reject = load_expect_reject(a.expected_divergences)
    rejected = {}
    own_ns = []
    posted = ok = 0
    try:
        if not srv.wait_ready():
            print(f"ME_TIERB error: server not ready exit={srv.exit_code()} log={srv.log_path}", file=sys.stderr)
            return 1
        for idx, req in enumerate(reqs):
            body = dict(req)
            body["model"] = me_client.MODEL
            body.setdefault("max_tokens", 16)
            body.setdefault("temperature", 0.0)
            posted += 1
            try:
                status, resp = me_client.http_json(srv.base + "/v1/chat/completions", body)
            except Exception as e:  # a failed request is counted, the next one still runs
                print(f"ME_TIERB request#{idx} FAILED: {e}", file=sys.stderr, flush=True)
                rejected[idx] = None
                continue
            if status == 200:
                ok += 1
                usage = resp.get("usage") if isinstance(resp, dict) else None
                own_ns.append(usage.get("prompt_tokens") if isinstance(usage, dict) else None)
                if idx in expect_reject:
                    print(f"ME_TIERB request#{idx} UNEXPECTED: status 200 (expected 400 no-reference)",
                          file=sys.stderr, flush=True)
            else:
                rejected[idx] = status
                if idx in expect_reject and status == 400:
                    print(f"ME_TIERB request#{idx} REJECTED (expected no-reference): status 400",
                          file=sys.stderr, flush=True)
                else:
                    print(f"ME_TIERB request#{idx} FAILED: status {status}", file=sys.stderr, flush=True)
    finally:
        srv.stop()
    raw = dump.read_text(encoding="utf-8").splitlines()
    kept = filter_dump(raw, own_ns)
    if len(kept) != len(raw):
        dump.write_text("".join(ln + "\n" for ln in kept), encoding="utf-8")
        print(f"ME_TIERB dump_filtered kept={len(kept)} dropped={len(raw) - len(kept)}", flush=True)
    print(f"ME_TIERB posted={posted} ok={ok} dump={dump}")
    return exit_code(posted, ok, rejected, expect_reject)


if __name__ == "__main__":
    sys.exit(main())
