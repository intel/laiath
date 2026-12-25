#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""S5 linux e2e rows against one laiath-api server started with --mmproj (WP-V3, plan.md 19b).

Rows: wl07 (concurrent chat sessions that share one long common prefix, workloads/def/wl-07-parallel-sessions.md, the
prefix sized to --max-ctx) and wl13 (one image-classify request per fixture, workloads/def/wl-13-vision-classify.md,
answer checked against the fixture `expect_regex`). Not built on case_gen / the linux-e2e runner (WL-07 is skipped
there, there is no WL-13 row).

Lines: `ME_LINUX_E2E slots mc= kv_blocks= fit=` (the INKLING2-SLOTS line of the server log), for wl07 the decision echo
`ME_LINUX_E2E row=wl07 concurrent= max_concurrent= batch_max=`, one `ME_LINUX_E2E row=<id> ok=<0|1> reason=<text>` per row,
`ME_LINUX_E2E rows=<N> ok=<M>` and `ME_LINUX_E2E PASS` only when M == N and N > 0."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import me_client  # noqa: E402
import me_concurrent_eq as ce  # noqa: E402
import me_radix_hit as rh  # noqa: E402

TAG = "ME_LINUX_E2E"
ROWS = ("wl07", "wl13")
DEFAULT_MAX_CONCURRENT = 4  # laiath-api.rs:106 default
MAX_TOKENS = 2048  # inkling2 thinks with thinking off and the dropped thought counts against max_tokens (me_radix_hit.MAX_TOKENS)
SESSIONS = 4
# Section body length of the wl07 document: me_radix_hit.PASSAGE is 5147 characters, so a quarter-max_ctx prefix at
# max_ctx 8192 (about 8200 characters) held two sections and the third-section question had no answer in the document.
WL07_SECTION_CHARS = 1200

# wl07: each session asks its own question about the shared document (me_radix_hit.build_text layout)
QUESTIONS = (
    ("What is the document id written on the first line? Answer with the id only.", None),  # None: the run nonce
    ("What is the heading of the first section? Answer with the heading only.", r"(?i)section\s*1\b"),
    ("What is the heading of the second section? Answer with the heading only.", r"(?i)section\s*2\b"),
    ("What is the heading of the third section? Answer with the heading only.", r"(?i)section\s*3\b"),
)


class DriverError(Exception):
    pass


# ---------------------------------------------------------------- pure helpers

def wl13_messages(fx):
    return [me_client.image_message(fx["path"], fx["prompt"])]


def wl07_prefix_range(max_ctx):
    """Served-token window of the shared prefix: a quarter of max_ctx, so the prefix, the question and the answer budget
    fit with room to spare (not the 4096 + 8k bench shape)."""
    lo = int(max_ctx) // 4
    return lo, lo + 63


def wl07_text(nchars, nonce):
    """The wl07 document: the me_radix_hit.build_text layout (nonce line, `## Section <i>` headings) with section bodies
    cut to WL07_SECTION_CHARS, so the sized prefix holds every section a question asks about."""
    body = rh.PASSAGE[:WL07_SECTION_CHARS]
    parts, n, i = [], 0, 1
    while n < nchars:
        s = f"## Section {i}\n{body}\n"
        parts.append(s)
        n += len(s)
        i += 1
    return f"Document id {nonce}.\n" + "".join(parts)[:nchars]


def wl07_missing_headings(prefix, n_sessions):
    """Section headings a wl07 question asks about that the prefix does not contain (question k >= 1 asks section k)."""
    return [k for k in range(1, min(n_sessions, len(QUESTIONS))) if f"## Section {k}\n" not in prefix]


def wl07_sessions(prefix, nonce, limit=None):
    """[{messages, regex}] one per session: the shared prefix text, then the session's own question."""
    out = []
    for k, (q, rx) in enumerate(QUESTIONS[:SESSIONS]):
        out.append({"messages": ce.user("Document:\n" + prefix + "\n\nQuestion: " + q),
                    "regex": re.escape(nonce) if rx is None else rx})
    return out[:limit] if limit else out


def judge(resp, markers, regex):
    """Reason the response fails the row verdict, else None: HTTP 200, finish_reason stop, no manifest control marker,
    no n-gram loop (me_client.degeneracy_reason, the rule me_2a_smoke uses), answer regex found."""
    if resp.get("status") != 200:
        return f"HTTP {resp.get('status')}"
    if resp.get("finish") != "stop":
        return f"finish_reason {resp.get('finish')!r}"
    text = resp.get("text") or ""
    bad = me_client.degeneracy_reason(text, markers)
    if bad:
        return bad
    if not re.search(regex, text):
        return f"answer does not match {regex!r}"
    return None


def row_verdict(resps, markers, regexes):
    """(ok, reason) of a row: every response passes judge; no response is a failed row."""
    if not resps:
        return False, "no requests"
    for i, (r, rx) in enumerate(zip(resps, regexes)):
        why = judge(r, markers, rx)
        if why:
            return False, f"request {i}: {why}"
    return True, "all requests ok"


def slots_line(lines):
    p = ce.parse_log(lines)
    s = p["slots"] or {}
    return f"{TAG} slots mc={s.get('mc', 'none')} kv_blocks={s.get('kv_blocks', 'none')} fit={1 if s.get('fit') == 1 else 0}"


def wl07_echo(concurrent, max_concurrent_arg, window_lines):
    """The wl07 decision echo; batch_max is max_batch() over the INKLING2-BATCH step n= lines of the row's log window."""
    mc = DEFAULT_MAX_CONCURRENT if max_concurrent_arg in (None, "") else max_concurrent_arg
    bm = ce.max_batch(ce.parse_log(window_lines))[2]
    return f"{TAG} row=wl07 concurrent={concurrent} max_concurrent={mc} batch_max={bm}"


def row_line(row, ok, reason):
    return f"{TAG} row={row} ok={int(ok)} reason={reason}"


def summary_lines(results):
    n = len(results)
    m = sum(1 for ok in results.values() if ok)
    lines = [f"{TAG} rows={n} ok={m}"]
    if n > 0 and m == n:
        lines.append(f"{TAG} PASS")
    return lines


def parse_rows(text):
    rows = [r.strip() for r in text.split(",") if r.strip()]
    bad = [r for r in rows if r not in ROWS]
    if bad or not rows:
        raise argparse.ArgumentTypeError(f"--rows takes {','.join(ROWS)} (got {text!r})")
    return rows


# ---------------------------------------------------------------- requests

def chat(base, messages):
    """One non-stream greedy chat request -> {status, finish, text}."""
    body = me_client.chat_body(messages, enable_thinking=False, temperature=0, max_tokens=MAX_TOKENS)
    status, resp = me_client.http_json(base + "/v1/chat/completions", body)
    if status != 200 or not isinstance(resp, dict) or not resp.get("choices"):
        return {"status": status, "finish": None, "text": str(resp)[:300]}
    ch = resp["choices"][0]
    return {"status": 200, "finish": ch.get("finish_reason"), "text": (ch.get("message") or {}).get("content") or ""}


def chat_concurrent(base, message_sets):
    """One thread per request, all sent at once; results in order (a thread error becomes a status -1 response)."""
    res = [None] * len(message_sets)

    def work(i):
        try:
            res[i] = chat(base, message_sets[i])
        except Exception as e:  # noqa: BLE001 - a failed request is a failed row, reported by the verdict
            res[i] = {"status": -1, "finish": None, "text": str(e)}

    ths = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(len(message_sets))]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout=1800)
    return [r if r is not None else {"status": -1, "finish": None, "text": "still running after 1800 s"} for r in res]


def run_wl07(srv, a, markers):
    lo, hi = wl07_prefix_range(a.max_ctx)
    nonce = f"wl07-{time.time_ns()}"
    prefix, ptoks = ce.sized_text(srv.base, lambda t: ce.user("Document:\n" + t + "\n\nQuestion: " + QUESTIONS[0][0]),
                                  lo, hi, nonce, build=wl07_text)
    sessions = wl07_sessions(prefix, nonce, a.limit)
    missing = wl07_missing_headings(prefix, len(sessions))
    if missing:
        return False, f"prefix of {ptoks} tokens lacks the section headings {missing} its questions ask about"
    c0 = len(srv.snapshot())
    resps = chat_concurrent(srv.base, [s["messages"] for s in sessions])
    time.sleep(1.0)  # log-pump lag
    window = srv.snapshot()[c0:]
    print(wl07_echo(len(sessions), a.max_concurrent, window), flush=True)
    print(f"{TAG} row=wl07 prefix_tokens={ptoks}", flush=True)
    return row_verdict(resps, markers, [s["regex"] for s in sessions])


def run_wl13(srv, a, markers):
    fx = me_client.read_fixture_table(a.fixtures, a.manifest_json)
    if a.limit:
        fx = fx[:a.limit]
    resps = [chat(srv.base, wl13_messages(f)) for f in fx]
    return row_verdict(resps, markers, [f["expect_regex"] for f in fx])


RUNNERS = {"wl07": run_wl07, "wl13": run_wl13}


# ---------------------------------------------------------------- main

def server_argv(a):
    argv = ["--device", "0", "--max-ctx", a.max_ctx, "--pool-blocks", a.pool_blocks]
    if a.max_concurrent not in (None, ""):
        argv += ["--max-concurrent", a.max_concurrent]
    return argv + ["--mmproj", a.mmproj]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True, type=parse_rows)
    ap.add_argument("--limit", type=int, default=0, help="cap on sessions (wl07) / images (wl13) per row")
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--max-ctx", default="8192")
    ap.add_argument("--pool-blocks", default="520")
    ap.add_argument("--max-concurrent", default=None, help="not passed to the server unless given")
    ap.add_argument("--out", default=".")
    a = ap.parse_args(argv)
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    markers = me_client.manifest_markers(manifest)
    a.manifest_json = manifest
    Path(a.out).mkdir(parents=True, exist_ok=True)
    env = dict(me_client.strip_env(os.environ), RUST_LOG="info")
    srv = me_client.Server(a.exe, a.gguf, server_argv(a), env, Path(a.out) / "server")
    results = {}
    try:
        srv.start()
        if not srv.wait_ready():
            print(f"{TAG} FAIL server not ready, exit={srv.stop()}", flush=True)
            return 1
        print(slots_line(srv.snapshot()), flush=True)
        for row in a.rows:
            try:
                ok, reason = RUNNERS[row](srv, a, markers)
            except Exception as e:  # noqa: BLE001 - a driver error is a failed row
                ok, reason = False, f"driver error: {e}"
            results[row] = ok
            print(row_line(row, ok, reason), flush=True)
    finally:
        try:
            srv.stop()
        except Exception:  # noqa: BLE001
            pass
    lines = summary_lines(results)
    for line in lines:
        print(line, flush=True)
    return 0 if lines[-1] == f"{TAG} PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
