#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Prefix-snapshot (radix) drivers of the inkling2_mini S2 session.

    me_radix_hit.py --canary      --gguf G --exe X [--max-ctx N --pool-blocks N --tag V20 --out DIR]   (V20)
    me_radix_hit.py --hit-vs-cold --gguf G --exe X [--prompt-tokens 2200 --tag V23 --out DIR]           (V23)
    me_radix_hit.py --evict       --gguf G --exe X [--max-ctx 2048 --tag KV1 --out DIR]                  (E4)
    me_radix_hit.py --lockfill    --gguf G --exe X [--max-ctx 2048 --tag LF1 --out DIR]                  (E5)
    me_radix_hit.py --swa-reuse --model gemma4 --gguf G --exe X [--max-ctx 8192 --tag G4 --out DIR]    (E7)
    me_radix_hit.py --replay FILE --gguf G --exe X [--tag V24 --out DIR]                                (V24)
    me_radix_hit.py --row5 --model M --s1-root R --s1-commit C --s1-handoff SHA --head-root R
                    --staged-s1 D --staged-head D --baseline-dir D --out DIR                            (V25)
    me_radix_hit.py --self-test                                                                         (U1, local)

The server runs with every LAIATH_* variable removed; the radix-off twin keeps only LAIATH_FORCE_DISABLE_RADIX=1.
Each laiath-api start is preceded by gpu_free_mem.py and echoes SERVER_ARGV (me_client.Server.start). The C-LOG lines
(INKLING2-RADIX, INKLING2-RADIX-CAPTURE) are parsed from the server log and echoed raw.
Greedy chat responses carry no token ids: "top-5 tokens" are the token strings and bytes of `top_logprobs`, and a
logprob is compared as its serialized string (exact). A difference prints `LOGPROB-DIFF max=<x> pos=<i>`.
Child output is teed by me_client.Server; there is no wall-clock kill (a long prefill is legitimate).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import me_client  # noqa: E402
import me_report  # noqa: E402

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
KV = re.compile(r"(\w+)=(\S+)")
CHUNK = 512
PASSAGE = (HERE / "prompts" / "gate_probe_passage.txt").read_text(encoding="utf-8").strip()
QUESTION = "\n\nQuestion: in one sentence, what is the town named in this document?"
# inkling2 thinks with thinking off and the dropped thought counts against max_tokens: a 48-token budget returns
# empty content (V11, me_2c_e2e_thought_budget.py:9-11; V20 run 20261213T062100Z). Same answer budget as there
# a stopped request decodes only what it needs.
MAX_TOKENS = 2048


class DriverError(Exception):
    pass


# ---------------------------------------------------------------- C-LOG parsing and C-BYTES

def cbytes(b):
    """C-BYTES: snapshot bytes of a prefix of `b` tokens."""
    return 4096 * (8 * b + 40 * min(b, 1023)) + 3833856


def side_cbytes(b):
    """Host bytes copied on a hit at boundary `b`: the SWA window rows and conv state (the global rows are shared
    pool blocks): 4096*40*min(b,1023) + 3833856."""
    return 4096 * 40 * min(b, 1023) + 3833856


def _kv(text):
    out = {}
    for k, v in KV.findall(text):
        out[k] = int(v) if v.isdigit() else v
    return out


def parse_clog(lines):
    """{radix, capture: [(raw, dict)], engine_pool, radix_disabled, evict} from server log lines (ANSI tolerated).
    `evict` is the increase of `tree_evictions` (the radix cumulative evict counter) from the first to the last
    `INKLING2-RADIX route=` line; a route line is printed when a request is admitted (cold) or after its tail
    allocation (hit), so the evictions a request causes show on the next route line (E4) or its own hit line (E5)."""
    out = {"radix": [], "capture": [], "engine_pool": False, "radix_disabled": False, "evict": 0}
    backing = conv = skip = False
    for raw in lines:
        line = ANSI.sub("", raw)
        backing = backing or "INKLING2-KV-BACKING ranks=48" in line
        conv = conv or "INKLING2-CONV-POOL layers=48" in line
        skip = skip or "inkling2_loop_pool_skip" in line
        if "radix_disabled" in line:
            out["radix_disabled"] = True
        i = line.find("INKLING2-RADIX-CAPTURE ")
        if i >= 0:
            out["capture"].append((line[i:], _kv(line[i:])))
            continue
        i = line.find("INKLING2-RADIX route=")
        if i >= 0:
            out["radix"].append((line[i:], _kv(line[i:])))
    out["engine_pool"] = backing and conv and not skip
    ev = [r[1]["tree_evictions"] for r in out["radix"] if isinstance(r[1].get("tree_evictions"), int)]
    out["evict"] = max(0, ev[-1] - ev[0]) if len(ev) >= 2 else 0
    return out


SPEC_ROUND = re.compile(r"INKLING2-SPEC round=")


def count_spec_rounds(log_path, start, end):
    """Number of `INKLING2-SPEC round=` lines in the server log between byte offsets [start, end) (C-LOG)."""
    with open(log_path, "rb") as f:
        f.seek(start)
        data = f.read(max(0, end - start))
    return sum(1 for line in data.decode("utf-8", errors="replace").splitlines() if SPEC_ROUND.search(ANSI.sub("", line)))


SPEC_PUBLISH = re.compile(r"INKLING2-SPEC radix (?:publish|publish=skip)")


def last_spec_publish(log_path, start, end):
    """Last `INKLING2-SPEC radix publish` / `publish=skip` line of the server log in [start, end) (diagnostic only)."""
    with open(log_path, "rb") as f:
        f.seek(start)
        data = f.read(max(0, end - start))
    hits = [ANSI.sub("", ln) for ln in data.decode("utf-8", errors="replace").splitlines()
            if SPEC_PUBLISH.search(ANSI.sub("", ln)) or "publish=skip" in ln]
    return hits[-1] if hits else None


G4_ELIGIBLE = re.compile(r'event="?radix_reuse_eligible"?(.*)')
G4_PIN_MISS = re.compile(r'event="?swa_reuse_pin_miss"?')


def parse_g4(lines):
    """Gemma4 SWA-reuse events of a server log: {eligible: [(snap_pos, src)], pin_miss: n}. Only the AR event
    `radix_reuse_eligible` counts (not the `mtp_`/`gemma4_mtp_` ones: the regex needs `event=` right before it)."""
    out = {"eligible": [], "pin_miss": 0}
    for raw in lines:
        line = ANSI.sub("", raw)
        m = G4_ELIGIBLE.search(line)
        if m:
            sp = re.search(r"snap_pos=(\d+)", m.group(1))
            src = re.search(r'src="?(\w+)', m.group(1))
            if sp:
                out["eligible"].append((int(sp.group(1)), src.group(1) if src else ""))
        if G4_PIN_MISS.search(line):
            out["pin_miss"] += 1
    return out


def bytes_ok(rec):
    return (rec is not None and rec.get("route") == "hit" and rec.get("snap_pos", 0) > 0
            and rec.get("matched", -1) >= rec["snap_pos"] and rec.get("restored_bytes") == cbytes(rec["snap_pos"]))


# ---------------------------------------------------------------- response summary and exact compare

def _args(a):
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except ValueError:
            return a
    return json.dumps(a, sort_keys=True)


def _bytes(b):
    return tuple(b) if b is not None else None


def summarize(resp, route=None, caps=()):
    """Comparable view of a chat response. Tool-call ids are dropped (generated per request)."""
    choice = resp["choices"][0]
    msg = choice.get("message", {})
    lp = []
    for e in ((choice.get("logprobs") or {}).get("content") or []):
        lp.append(((e["token"], _bytes(e.get("bytes")), json.dumps(e["logprob"])),
                   tuple((t["token"], _bytes(t.get("bytes")), json.dumps(t["logprob"])) for t in e.get("top_logprobs") or [])))
    return {"text": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
            "tools": [((tc.get("function") or {}).get("name"), _args((tc.get("function") or {}).get("arguments")))
                      for tc in (msg.get("tool_calls") or [])],
            "finish": choice.get("finish_reason"), "usage": (resp.get("usage") or {}).get("prompt_tokens"),
            "lp": lp, "route": route, "caps": list(caps)}


def compare(a, b):
    """Exact compare of two summaries: {text_equal, top_equal, lp_equal, max, pos} (max/pos only on a logprob difference)."""
    text_eq = (a["text"], a["reasoning"], a["tools"], a["finish"]) == (b["text"], b["reasoning"], b["tools"], b["finish"])
    top_eq = len(a["lp"]) == len(b["lp"])
    lp_eq = top_eq
    mx, pos = 0.0, None
    for i, (x, y) in enumerate(zip(a["lp"], b["lp"])):
        xs, ys = [x[0]] + list(x[1]), [y[0]] + list(y[1])
        if len(xs) != len(ys) or any(p[:2] != q[:2] for p, q in zip(xs, ys)):
            top_eq = False
        if len(xs) != len(ys) or any(p[2] != q[2] for p, q in zip(xs, ys)):
            lp_eq = False
            d = max([abs(float(p[2]) - float(q[2])) for p, q in zip(xs, ys)] or [math.inf])
            if len(xs) != len(ys):
                d = math.inf
            mx = max(mx, d)
            pos = i if pos is None else pos
    if len(a["lp"]) != len(b["lp"]):
        mx, pos = math.inf, min(len(a["lp"]), len(b["lp"]))
    return {"text_equal": text_eq, "top_equal": top_eq, "lp_equal": lp_eq, "max": mx, "pos": pos}


def compare_all(results):
    """Fold compare() over `[(a, b), ...]`; print LOGPROB-DIFF for the first logprob difference."""
    agg = {"text_equal": True, "top_equal": True, "lp_equal": True}
    for a, b in results:
        c = compare(a, b)
        for k in agg:
            agg[k] = agg[k] and c[k]
        if not c["lp_equal"]:
            print(f"LOGPROB-DIFF max={c['max']:g} pos={c['pos']}", flush=True)
    return agg


# ---------------------------------------------------------------- server and requests

def start_server(a, name, twin, dump_dir=None, extra_argv=(), extra_env=None):
    """Start a laiath-api (radix-on or the radix-off twin) after a free-memory read; returns the ready Server.
    `dump_dir` (the V24s dump judge's separate server only) adds LAIATH_DUMP_LOGITS=<dump_dir> (C-LOGITS rows).
    `extra_argv` / `extra_env` (the vision replay: `--mmproj`, LAIATH_DUMP_PROMPT_IDS) are appended / kept in the env."""
    subprocess.run([sys.executable, str(me_client.REPO / ".laiath" / "scripts" / "gpu_free_mem.py")], check=False)
    allow = ["LAIATH_FORCE_DISABLE_RADIX"] if twin else []
    allow += list(extra_env or {})
    if dump_dir is not None:
        allow.append("LAIATH_DUMP_LOGITS")
    env = me_client.strip_env(os.environ, allow)
    if twin:
        env["LAIATH_FORCE_DISABLE_RADIX"] = "1"
    if dump_dir is not None:
        Path(dump_dir).mkdir(parents=True, exist_ok=True)
        env["LAIATH_DUMP_LOGITS"] = str(dump_dir)
        for stale in ("logits.jsonl", "logits.bin"):  # the server truncates the index only at its first row (me_2b.start_server)
            (Path(dump_dir) / stale).unlink(missing_ok=True)
    env.update(extra_env or {})
    srv = me_client.Server(a.exe, a.gguf, ["--device", "0", "--max-ctx", a.max_ctx, "--pool-blocks", a.pool_blocks]
                           + list(extra_argv), env, Path(a.out) / name)
    srv.start()
    if not srv.wait_ready():
        code = srv.stop()
        raise DriverError(f"server {name} not ready, exit={code}")
    return srv


def await_route(srv, n_r, n_c):
    """(route record or None, capture records) logged after the first n_r RADIX / n_c CAPTURE lines."""
    for _ in range(100):  # bounded: 10 s of log-pump lag
        if len(parse_clog(srv.snapshot())["radix"]) > n_r:
            break
        time.sleep(0.1)
    time.sleep(0.3)
    c = parse_clog(srv.snapshot())
    new = c["radix"][n_r:]
    return (new[-1][1] if new else None), [r[1] for r in c["capture"][n_c:]]


def chat(srv, messages, *, thinking=False, max_tokens=MAX_TOKENS, tools=None, extras=None, wait_route=True,
         logprobs=True):
    """One greedy chat request. `extras` is the per-request engine extras object (`engine.disable_radix`);
    `wait_route=False` (gemma4: no INKLING2-RADIX line) skips the route-line wait; `logprobs=False` sends neither
    `logprobs` nor `top_logprobs` (the spec-greedy route: a logprobs request is served by AR, C-ROUTE)."""
    c = parse_clog(srv.snapshot())
    n_r, n_c = len(c["radix"]), len(c["capture"])
    kw = {"tools": tools} if tools else {}
    if extras:
        kw["extras"] = extras
    if logprobs:
        kw.update(logprobs=True, top_logprobs=5)
    body = me_client.chat_body(messages, enable_thinking=thinking, temperature=0, max_tokens=max_tokens, **kw)
    status, resp = me_client.http_json(srv.base + "/v1/chat/completions", body)
    if status != 200 or not isinstance(resp, dict) or not resp.get("choices"):
        raise DriverError(f"HTTP {status}: {str(resp)[:300]}")
    if not wait_route:
        time.sleep(0.3)  # log-pump lag
        return summarize(resp)
    route, caps = await_route(srv, n_r, n_c)
    return summarize(resp, route, caps)


def raw_lines(srv, kind, n):
    """Echo the last n raw C-LOG lines of `kind` ('radix'|'capture')."""
    for raw, _ in parse_clog(srv.snapshot())[kind][-n:]:
        print(raw, flush=True)


def user(text):
    return [{"role": "user", "content": text}]


def answered(r, thinking=False):
    """A response carries a generated answer: non-empty text, or (outside thinking mode) at least one tool call."""
    return bool(r["text"]) or (not thinking and bool(r["tools"]))


def negprefix_requests(base, c2, c3):
    """V23 NEGPREFIX requests in send order on the radix-on server: [(name, messages)].
    The store captures one snapshot per cold prefill, at ((L-1)//512)*512. P1 (cold) captures 1024; P0 (the P2 common
    prefix alone, cold because P1's 1024 entry exceeds its max_pos) captures 512; P2 then hits 512 and P3 is cold.
    P0 must come after P1 (before it, P1 would hit P0's 512 snapshot and capture nothing)."""
    p2_cut, p3_cut = base[:c2], base[:c3]
    return [("p1", user(base + QUESTION)),
            ("p0", user(p2_cut)),
            ("p2", user(p2_cut + " DIVERGENT TAIL: list three rivers." + QUESTION)),
            ("p3", user(p3_cut + " ZQX" + base[c3:] + QUESTION))]


def build_text(nchars, nonce):
    """Document of about nchars characters: numbered passage sections under a nonce line (a unique nonce keeps
    prompts from sharing a prefix snapshot)."""
    parts, n, i = [], 0, 1
    while n < nchars:
        s = f"## Section {i}\n{PASSAGE}\n"
        parts.append(s)
        n += len(s)
        i += 1
    return f"Document id {nonce}.\n" + "".join(parts)[:nchars]


def fit_prompt(srv, lo, hi, target, margin=60, wait_route=True):
    """Grow the document until a probe's usage.prompt_tokens is in [lo+margin, hi-margin]; (chars, tokens, chars/token).
    Probes use distinct same-width nonces, so none shares a prefix snapshot with the real requests."""
    nchars = int(target * 4.4)
    for k in range(6):
        r = chat(srv, user(build_text(nchars, f"N{k:05d}") + QUESTION), max_tokens=1, wait_route=wait_route)
        u = r["usage"]
        if lo + margin <= u <= hi - margin:
            return nchars, u, nchars / u
        nchars = max(200, int(nchars * target / u))
    raise DriverError(f"could not fit a prompt to {lo}..{hi} tokens in 6 probes")


def scenario_chars(ratio, tokens):
    return int(tokens * ratio)


# ---------------------------------------------------------------- V20 canary

def canary(a):
    tag = a.tag
    srv = start_server(a, "radix_on", twin=False)
    try:
        nchars, _, _ = fit_prompt(srv, 513, 1024, 780)
        msgs = user(build_text(nchars, "N90001") + QUESTION)
        first = chat(srv, msgs)
        second = chat(srv, msgs)
        n = first["usage"]
        prompt_ok = n is not None and 513 <= n <= 1024
        print(f"{tag} PROMPT tokens={n} range=513..1024 {'ok' if prompt_ok else 'FAIL'}", flush=True)
        raw_lines(srv, "radix", 2)
        raw_lines(srv, "capture", 1)
        r1, r2 = first["route"] or {}, second["route"] or {}
        cap = [c for c in first["caps"] if c.get("boundary") == CHUNK and c.get("stored") == 1]
        route_ok = r1.get("route") == "cold" and bool(cap) and r2.get("route") == "hit" and r2.get("snap_pos") == CHUNK
        print(f"{tag} ROUTE first={r1.get('route')} capture={cap[0]['boundary'] if cap else 'none'} "
              f"second={r2.get('route')} snap_pos={r2.get('snap_pos')}", flush=True)
        bytes_good = bytes_ok(r2) and r2.get("restored_bytes") == 104497152
        print(f"{tag} BYTES restored_bytes={r2.get('restored_bytes')} expected={cbytes(CHUNK)} {'ok' if bytes_good else 'FAIL'}", flush=True)
        text_ok = first["text"] == second["text"] and bool(first["text"])
        if text_ok:
            print(f"{tag} TEXT-EQUAL ok", flush=True)
        else:
            print(f"{tag} TEXT-EQUAL FAIL {first['text']!r} vs {second['text']!r}", flush=True)
        c = parse_clog(srv.snapshot())
        pool_ok = c["engine_pool"] and not c["radix_disabled"]
        print(f"{tag} ENGINE-POOL {'ok' if pool_ok else 'FAIL'}", flush=True)
        ok = all((prompt_ok, route_ok, bytes_good, text_ok, pool_ok))
    finally:
        srv.stop()
    print(f"{tag} PASS" if ok else f"{tag} FAIL", flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------- E4 pool pressure (--evict)

def evict_checks(r1, caps1, r2, r3, n_evict, texts):
    """Per-check verdicts of the E4 scenario from the A1/A2/A3 route records, the A1 capture records, the count of
    `INKLING2-KV-POOL evict` lines logged while B ran and the three greedy texts."""
    cap = [c for c in caps1 if c.get("boundary") == 1024 and c.get("stored") == 1]
    return {
        "a1": r1.get("route") == "cold" and bool(cap),
        "a2": (r2.get("route") == "hit" and r2.get("snap_pos") == 1024
               and r2.get("copied_bytes") == side_cbytes(1024) and r2.get("shared_global_blocks") == 16),
        "evict": n_evict >= 1,
        "a3": r3.get("route") == "cold",
        "text": bool(texts[0]) and texts[0] == texts[1] == texts[2],
    }


def evict_budget(max_ctx, prompt_tokens, margin=16):
    """Per-request max_tokens that fits the context: the server rejects prompt_len + max_tokens > max_ctx."""
    n = int(max_ctx) - int(prompt_tokens) - margin
    if n < 1:
        raise DriverError(f"no max_tokens budget: max_ctx={max_ctx} prompt_tokens={prompt_tokens} margin={margin}")
    return n


def evict(a):
    """E4: A (1025..1400 tokens) cold + capture 1024, A hit sharing 16 global blocks, B (1700..1900) forces pool
    eviction, A again cold with the same greedy text. One server at --max-ctx 2048 (P = 40 global blocks)."""
    tag = a.tag
    srv = start_server(a, "radix_on", twin=False)
    try:
        for raw in srv.snapshot():
            line = ANSI.sub("", raw)
            for key in ("INKLING2-KV-BACKING", "INKLING2-KV-POOL blocks="):
                i = line.find(key)
                if i >= 0:
                    print(line[i:], flush=True)
        # Both prompts are fitted before A1: the probes are cold prompts of their own (distinct nonces) and
        # must not run between A1 and A3.
        na, ua, _ = fit_prompt(srv, 1025, 1400, 1200)
        nb, ub, _ = fit_prompt(srv, 1700, 1900, 1800)
        ma = user(build_text(na, "N91001") + QUESTION)
        mb = user(build_text(nb, "N92002") + QUESTION)
        mt_a = evict_budget(a.max_ctx, ua)
        mt_b = evict_budget(a.max_ctx, ub)
        a1 = chat(srv, ma, max_tokens=mt_a)
        a2 = chat(srv, ma, max_tokens=mt_a)
        b = chat(srv, mb, max_tokens=mt_b)
        a3 = chat(srv, ma, max_tokens=mt_a)
        # tree_evictions grows during B's allocation and shows on A3's route line (A1..A2 evict nothing).
        n_evict = parse_clog(srv.snapshot())["evict"]
        raw_lines(srv, "radix", 5)
        raw_lines(srv, "capture", 3)
    finally:
        srv.stop()
    r1, r2, r3 = a1["route"] or {}, a2["route"] or {}, a3["route"] or {}
    ck = evict_checks(r1, a1["caps"], r2, r3, n_evict, (a1["text"], a2["text"], a3["text"]))
    print(f"{tag} PROMPT a_tokens={a1['usage']} b_tokens={b['usage']} "
          f"a_max_tokens={mt_a} b_max_tokens={mt_b}", flush=True)
    print(f"{tag} A1 route={r1.get('route')} capture={1024 if ck['a1'] else 'none'}", flush=True)
    print(f"{tag} A2 route={r2.get('route')} snap_pos={r2.get('snap_pos')} copied_bytes={r2.get('copied_bytes')} "
          f"shared_global_blocks={r2.get('shared_global_blocks')}", flush=True)
    print(f"{tag} EVICT lines={n_evict}", flush=True)
    print(f"{tag} A3 route={r3.get('route')}", flush=True)
    if ck["text"]:
        print(f"{tag} TEXT-EQUAL ok", flush=True)
    else:
        print(f"{tag} TEXT-EQUAL FAIL {a1['text']!r} {a2['text']!r} {a3['text']!r}", flush=True)
    ok = all(ck.values())
    print(f"{tag} PASS" if ok else f"{tag} FAIL", flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------- E5 lock + fill (--lockfill)

def lockfill_checks(ra, rb, n_evict, status_b):
    """E5 verdicts from the A and B route records, the `tree_evictions` growth and B's HTTP status. B shares A's
    first 600 tokens (snap_pos 512) and its tail alloc needs more blocks than are free: the matched chain's lock
    must already be released (early unlock), so the alloc evicts instead of answering 503."""
    return {
        "a": ra.get("route") == "cold",
        "b": rb.get("route") == "hit" and rb.get("snap_pos") == CHUNK,
        "evict": n_evict >= 1,
        "no503": status_b == 200,
    }


def http_status(err):
    """HTTP status of a DriverError raised by chat() ('HTTP 503: ...'), else 0."""
    m = re.match(r"HTTP (\d+)", str(err))
    return int(m.group(1)) if m else 0


def lockfill(a):
    """E5: A (1800..1900 tokens) fills the 40-block pool; B = A's first 600 tokens + other filler (1800..1900) hits
    snap_pos 512 and must evict A's blocks while the matched chain stays referenced by B. --max-ctx 2048."""
    tag = a.tag
    srv = start_server(a, "radix_on", twin=False)
    try:
        # Only A is probed: a B probe would share A's 600-token prefix and seed the tree before A.
        na, ua, ratio = fit_prompt(srv, 1800, 1900, 1850)
        a_doc = build_text(na, "N93001")
        kc = int(600 * ratio)
        ma = user(a_doc + QUESTION)
        mb = user(a_doc[:kc] + build_text(na - kc, "N93002") + QUESTION)
        mt_a = evict_budget(a.max_ctx, ua)
        a1 = chat(srv, ma, max_tokens=mt_a)
        status_b, b = 200, None
        try:
            b = chat(srv, mb, max_tokens=evict_budget(a.max_ctx, ua))
        except DriverError as e:
            status_b = http_status(e)
            print(f"{tag} B-ERROR {e}", flush=True)
        n_evict = parse_clog(srv.snapshot())["evict"]
        raw_lines(srv, "radix", 3)
        raw_lines(srv, "capture", 3)
    finally:
        srv.stop()
    ra = a1["route"] or {}
    rb = (b["route"] if b else None) or {}
    ck = lockfill_checks(ra, rb, n_evict, status_b)
    ub = b["usage"] if b else None
    print(f"{tag} PROMPT a_tokens={a1['usage']} b_tokens={ub} shared_chars={kc}", flush=True)
    print(f"{tag} A route={ra.get('route')}", flush=True)
    print(f"{tag} B route={rb.get('route')} snap_pos={rb.get('snap_pos')} http={status_b}", flush=True)
    print(f"{tag} EVICT n={n_evict}", flush=True)
    print(f"{tag} NO503 ok" if ck["no503"] else f"{tag} NO503 FAIL http={status_b}", flush=True)
    ok = all(ck.values())
    print(f"{tag} PASS" if ok else f"{tag} FAIL", flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------- E7 gemma4 SWA window reuse (--swa-reuse)

CONTROL_TOKENS = ("<|channel>", "<channel|>", "<|turn>", "<turn|>", "<eos>")


def swa_reuse_checks(eligible, pin_miss, text2, text3):
    """E7 verdicts from the `radix_reuse_eligible` events and `swa_reuse_pin_miss` count logged while A2 ran and the
    greedy texts of A2 (reused) and A3 (radix disabled for the request)."""
    last = eligible[-1] if eligible else (0, "")
    return {
        "hit": last[0] >= 1024 and last[1] == "grid",
        "pin": pin_miss == 0,
        "text": bool(text2) and text2 == text3 and not any(t in text2 for t in CONTROL_TOKENS),
    }


def swa_reuse(a):
    """E7: gemma4 at --max-ctx 8192. A (2600..3000 tokens) cold; A2 = A plus one user turn must reuse a grid SWA
    window (event `radix_reuse_eligible`, no `swa_reuse_pin_miss`); A3 = A2 with `engine.disable_radix` is the cold
    reference of the same greedy text."""
    tag = a.tag
    srv = start_server(a, "radix_on", twin=False)
    try:
        na, ua, _ = fit_prompt(srv, 2600, 3000, 2800, wait_route=False)
        ma = user(build_text(na, "N94001") + QUESTION)
        a1 = chat(srv, ma, max_tokens=128, wait_route=False)
        ma2 = ma + [{"role": "assistant", "content": a1["text"]},
                    {"role": "user", "content": "Now repeat only the name of the town, nothing else."}]
        n0 = len(srv.snapshot())
        a2 = chat(srv, ma2, max_tokens=128, wait_route=False)
        ev = parse_g4(srv.snapshot()[n0:])
        a3 = chat(srv, ma2, max_tokens=128, extras={"engine.disable_radix": "1"}, wait_route=False)
    finally:
        srv.stop()
    ck = swa_reuse_checks(ev["eligible"], ev["pin_miss"], a2["text"], a3["text"])
    last = ev["eligible"][-1] if ev["eligible"] else (0, "none")
    print(f"{tag} PROMPT a_tokens={a1['usage']} a2_tokens={a2['usage']}", flush=True)
    print(f"{tag} HIT snap_pos={last[0]} src={last[1]}" + ("" if ck["hit"] else " FAIL"), flush=True)
    print(f"{tag} PIN ok" if ck["pin"] else f"{tag} PIN FAIL swa_reuse_pin_miss={ev['pin_miss']}", flush=True)
    if ck["text"]:
        print(f"{tag} TEXT-EQUAL ok", flush=True)
    else:
        print(f"{tag} TEXT-EQUAL FAIL {a2['text']!r} {a3['text']!r}", flush=True)
    ok = all(ck.values())
    print(f"{tag} PASS" if ok else f"{tag} FAIL", flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------- V23 hit == cold

def hit_vs_cold(a):
    on = start_server(a, "radix_on", twin=False)
    try:
        n1, _, ratio = fit_prompt(on, 1025, 1535, 1280)
        n_long = scenario_chars(ratio, max(a.prompt_tokens + 300, 2500))
        long_msgs = user(build_text(n_long, "N90010") + QUESTION)
        c_long, h_long = chat(on, long_msgs), chat(on, long_msgs)
        u1 = user(build_text(scenario_chars(ratio, 1280), "N90011") + QUESTION)
        t1 = chat(on, u1)
        t2_msgs = u1 + [{"role": "assistant", "content": t1["text"]},
                        {"role": "user", "content": "Now repeat the town name alone, nothing else."}]
        h_mt = chat(on, t2_msgs)
        re_msgs = user(build_text(scenario_chars(ratio, 1280), "N90012") + QUESTION)
        c_re, h_re = chat(on, re_msgs), chat(on, re_msgs)
        base = build_text(n1, "N90013")
        c2, c3 = int(n1 * 0.62), int(n1 * 0.30)
        p2_cut, p3_cut = base[:c2], base[:c3]
        neg_msgs = dict(negprefix_requests(base, c2, c3))
        p1_msgs, p2_msgs, p3_msgs = neg_msgs["p1"], neg_msgs["p2"], neg_msgs["p3"]
        neg = {}
        for name, msgs in negprefix_requests(base, c2, c3):
            neg[name] = chat(on, msgs)
        p1, p2, p3 = neg["p1"], neg["p2"], neg["p3"]
        raw_lines(on, "radix", 10)
        raw_lines(on, "capture", 10)
    finally:
        on.stop()
    tw = start_server(a, "radix_off", twin=True)
    try:
        tw_long, tw_mt, tw_re = chat(tw, long_msgs), chat(tw, t2_msgs), chat(tw, re_msgs)
        tw_p1, tw_p2, tw_p3 = chat(tw, p1_msgs), chat(tw, p2_msgs), chat(tw, p3_msgs)
        twin_rows = [tw_long, tw_mt, tw_re, tw_p1, tw_p2, tw_p3]
        p2_tok = chat(tw, user(p2_cut), max_tokens=1)["usage"]
        p3_tok = chat(tw, user(p3_cut), max_tokens=1)["usage"]
        raw_lines(tw, "radix", 8)
    finally:
        tw.stop()

    ok = True
    n = tw_long["usage"]
    prompt_ok = n is not None and n >= a.prompt_tokens and n <= 7999 and n == c_long["usage"]
    ok &= prompt_ok
    print(f"ME_RADIX PROMPT scenario=long tokens={n} {'ok' if prompt_ok else 'FAIL'}", flush=True)
    for name, tok, rng, good in (("p1", tw_p1["usage"], "1025..1535", 1025 <= (tw_p1["usage"] or 0) <= 1535),
                                 ("p2", p2_tok, "600..1000", 600 <= (p2_tok or 0) <= 1000),
                                 ("p3", p3_tok, "<512", (p3_tok or 10**9) < 512)):
        ok &= good
        print(f"ME_RADIX PROMPT scenario={name} tokens={tok} range={rng} {'ok' if good else 'FAIL'}", flush=True)

    def scen(name, cold, hit, twin, min_snap=1, tail=False):
        rec = hit["route"] or {}
        cold_ok = cold is None or (cold["route"] or {}).get("route") == "cold"
        pairs = [(hit, twin)] + ([(cold, twin), (hit, cold)] if cold is not None else [])
        c = compare_all(pairs)
        if not answered(hit):
            print(f"ME_RADIX EMPTY scenario={name} finish={hit['finish']}", flush=True)
            return False
        bok = bytes_ok(rec) and rec.get("snap_pos", 0) >= min_snap
        extra = f" tail={rec.get('prompt_len', 0) - rec.get('snap_pos', 0)}" if tail else ""
        print(f"ME_RADIX HITCOLD scenario={name} route={rec.get('route')} snap_pos={rec.get('snap_pos')}{extra} "
              f"bytes_ok={int(bok and cold_ok)} text_equal={int(c['text_equal'])} top_tokens_equal={int(c['top_equal'])} "
              f"logprob_equal={int(c['lp_equal'])}", flush=True)
        return bok and cold_ok and c["text_equal"] and c["top_equal"] and c["lp_equal"]

    ok &= scen("long", c_long, h_long, tw_long, min_snap=1536)
    ok &= scen("multiturn", None, h_mt, tw_mt)
    ok &= scen("rerequest", c_re, h_re, tw_re, tail=True)
    r2, r3 = p2["route"] or {}, p3["route"] or {}
    cmp_neg = compare_all([(p1, tw_p1), (p2, tw_p2), (p3, tw_p3)])
    neg_ok = (r2.get("route") == "hit" and r2.get("snap_pos") == CHUNK and r3.get("route") == "cold"
              and r3.get("reason") in ("no_match", "no_snapshot") and cmp_neg["text_equal"] and cmp_neg["lp_equal"]
              and cmp_neg["top_equal"])
    if not answered(p2):
        print(f"ME_RADIX EMPTY scenario=negprefix finish={p2['finish']}", flush=True)
        neg_ok = False
    ok &= neg_ok
    print(f"ME_RADIX NEGPREFIX p2={r2.get('route')} snap_pos={r2.get('snap_pos')} p3={r3.get('route')} "
          f"reason={r3.get('reason')} text_equal={int(cmp_neg['text_equal'])} logprob_equal={int(cmp_neg['lp_equal'])}", flush=True)
    cold_n = sum(1 for r in twin_rows if (r["route"] or {}).get("route") == "cold" and (r["route"] or {}).get("reason") == "disabled")
    twin_ok = cold_n == 6
    ok &= twin_ok
    print(f"ME_RADIX COLDTWIN route=cold reason=disabled n={cold_n}", flush=True)
    print("ME_RADIX HITCOLD PASS" if ok else "ME_RADIX HITCOLD FAIL", flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------- V24 replay

def first_content_token(resp):
    """Text of the first content token of a /v1/completions response with legacy logprobs ("" when none)."""
    lp = ((resp.get("choices") or [{}])[0].get("logprobs") or {}) if isinstance(resp, dict) else {}
    toks = lp.get("tokens") or []
    return toks[0] if toks else ""


def system_text(t):
    s = t.get("system_head", "")
    if t.get("system_file"):
        s += "\n" + (HERE / t["system_file"]).read_text(encoding="utf-8").strip()
    return s


IMAGE_PAD_ID = 200054  # manifests/inkling2_mini.json vision.image_token_id


def is_vision_replay(transcripts):
    """True when a replay file carries `{"image": "<fixture name>"}` content parts."""
    return any(isinstance(p, dict) and "image" in p and "type" not in p
               for t in transcripts for turn in t["turns"] for m in turn["append"]
               if isinstance(m.get("content"), list) for p in m["content"])


def expand_images(messages, paths):
    """Copy of `messages` with each `{"image": name}` part replaced by the data-URL `image_url` part of the fixture PNG
    `paths[name]` (me_client.data_url) and each `{"passage": true}` part by the PASSAGE text part (a vision replay must
    exceed one prefill chunk so a snapshot rung exists, plan.md section 32)."""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, dict) and "image" in p and "type" not in p:
                    parts.append({"type": "image_url", "image_url": {"url": me_client.data_url(paths[p["image"]])}})
                elif isinstance(p, dict) and p.get("passage") and "type" not in p:
                    parts.append({"type": "text", "text": PASSAGE})
                else:
                    parts.append(p)
            m = dict(m, content=parts)
        out.append(m)
    return out


def derived_fixture(out_dir):
    """Write <out_dir>/replay_fix/img576r.png: the img576 drawing (480 px) with every black pixel red (220, 20, 20), so
    it has the same geometry (same image-token count) but different pixels (RT-115, plan.md section 32a). Returns the path."""
    sys.path.insert(0, str(HERE / "vision"))
    import make_fixtures as mf
    src = mf.draw_seven(480)
    img = mf.Img(src.w, src.h, lambda x, y: (220, 20, 20) if src.rows[y][x] == (0, 0, 0) else src.rows[y][x])
    d = Path(out_dir) / "replay_fix"
    d.mkdir(parents=True, exist_ok=True)
    path = d / "img576r.png"
    mf.save_png(img, str(path))
    return str(path)


def image_span(ids, image_id=IMAGE_PAD_ID):
    """(first index, last index + 1) of the image-pad ids in a dumped prompt id list; None when there is none."""
    idx = [i for i, t in enumerate(ids) if t == image_id]
    return (idx[0], idx[-1] + 1) if idx else None


def _good(r):
    return bool(r and r.get("text")) and r.get("finish") == "stop"


def vision_verdict(name, turns, twin):
    """(ok, line) of one vision transcript. `turns` = the two turn records {text, finish, route, span} (route = the
    INKLING2-RADIX dict: route, reason, matched, snap_pos); `twin` = the radix-off twin record {text, finish, route} or None.
    vision-same: turn 1 cold, turn 2 hit with snap_pos >= span_end, both good, equal texts. vision-diff: turn 2 hit with
    0 < snap_pos <= span_start and matched <= span_start, twin cold/disabled, both good, turn-2 text == twin text.
    The image reuse is judged on snap_pos (the restored rung), never on matched alone (RT-113)."""
    t1, t2 = turns
    r1, r2 = t1.get("route") or {}, t2.get("route") or {}
    span = t2.get("span")
    matched, snap = r2.get("matched"), r2.get("snap_pos")
    s, e = span if span else (None, None)
    rt = (twin or {}).get("route") or {}
    ref = t1 if name == "vision-same" else (twin or {})
    equal = int(bool(t2.get("text")) and t2.get("text") == ref.get("text"))
    ok = False
    if span is not None and isinstance(snap, int) and isinstance(matched, int):
        if name == "vision-same":
            ok = (r1.get("route") == "cold" and r2.get("route") == "hit" and snap >= e
                  and _good(t1) and _good(t2) and equal == 1)
        elif name == "vision-diff":
            ok = (r2.get("route") == "hit" and 0 < snap <= s and matched <= s and twin is not None
                  and rt.get("route") == "cold" and rt.get("reason") == "disabled"
                  and _good(t2) and _good(twin) and equal == 1)
    if ok and name == "vision-same":
        return True, (f"ME_RADIX transcript={name} hit_len={matched} snap_pos={snap} span_end={e} covers_image=1 "
                      f"text_equal=1")
    if ok:
        return True, (f"ME_RADIX transcript={name} hit_len={matched} snap_pos={snap} span_start={s} "
                      f"stops_before_image=1 text_equal=1")
    return False, (f"ME_RADIX transcript={name} FAIL t1_route={r1.get('route')} t2_route={r2.get('route')} "
                   f"hit_len={matched} snap_pos={snap} span_start={s} span_end={e} text_equal={equal} "
                   f"t1_finish={t1.get('finish')} t2_finish={t2.get('finish')} "
                   f"twin_route={rt.get('route')} twin_reason={rt.get('reason')} twin_finish={(twin or {}).get('finish')}")


def replay_vision(a, transcripts):
    """V10 branch: radix-on server with --mmproj and the prompt-id dump; per transcript the turn-2 request (the one
    whose hit is judged, RT-45) gives the route record of its `INKLING2-RADIX route=hit` line (parse_clog via await_route,
    never usage.prompt_tokens_details.cached_tokens, RT-26; judged on snap_pos) and the image span of its own dumped
    prompt ids (C-IDS). A turn with `"fresh": true` sends its `append` messages without the earlier history. After the
    radix-on server stops, a radix-off twin answers the vision-diff turn-2 messages once: the cold reference of the
    reply text (RT-113). The derived fixture img576r is written before the server starts (RT-115)."""
    import me_metrics
    if not a.fixtures or not a.mmproj:
        raise DriverError("a vision replay needs --fixtures and --mmproj")
    paths = {r["name"]: r["path"] for r in me_client.read_fixture_table(a.fixtures)}
    paths["img576r"] = derived_fixture(a.out)
    ids_path = Path(os.environ.get("LAIATH_DUMP_PROMPT_IDS") or Path(a.out) / "vision_prompt_ids.jsonl")
    srv = start_server(a, "radix_vision", twin=False, extra_argv=["--mmproj", a.mmproj],
                       extra_env={"LAIATH_DUMP_PROMPT_IDS": str(ids_path)})
    records, twin_msgs = {}, None
    try:
        for t in transcripts:
            hist = []
            recs = []
            for k, turn in enumerate(t["turns"]):
                msgs = expand_images(turn["append"], paths)
                msgs = msgs if turn.get("fresh") else hist + msgs
                n0 = len(me_metrics.read_jsonl(ids_path))
                r = chat(srv, msgs, thinking=False, max_tokens=t.get("max_tokens", MAX_TOKENS), logprobs=False)
                rows = me_metrics.read_jsonl(ids_path)[n0:]
                ids = rows[-1]["ids"] if rows else []
                route = r["route"] or {}
                span = image_span(ids)
                print(f"ME_RADIX transcript={t['name']} turn={k + 1} route={route.get('route')} matched={route.get('matched')} "
                      f"snap_pos={route.get('snap_pos')} finish={r['finish']} prompt_len={len(ids)} span={span}", flush=True)
                recs.append({"text": r["text"], "finish": r["finish"], "route": route, "span": span})
                hist = msgs + [{"role": "assistant", "content": r["text"]}]
                if t["name"] == "vision-diff" and k == 1:
                    twin_msgs = (t, msgs)
            records[t["name"]] = recs
    finally:
        srv.stop()
    twin = None
    if twin_msgs is not None:
        tsrv = start_server(a, "radix_vision_twin", twin=True, extra_argv=["--mmproj", a.mmproj])
        try:
            r = chat(tsrv, twin_msgs[1], thinking=False, max_tokens=twin_msgs[0].get("max_tokens", MAX_TOKENS), logprobs=False)
            route = r["route"] or {}
            twin = {"text": r["text"], "finish": r["finish"], "route": route}
            print(f"ME_RADIX transcript=vision-diff twin route={route.get('route')} reason={route.get('reason')} "
                  f"finish={r['finish']}", flush=True)
        finally:
            tsrv.stop()
    ok_n = 0
    for t in transcripts:
        ok, line = vision_verdict(t["name"], records[t["name"]], twin if t["name"] == "vision-diff" else None)
        print(line, flush=True)
        ok_n += int(ok)
    print(f"ME_RADIX REPLAY transcripts={len(transcripts)} ok={ok_n}", flush=True)
    return 0 if ok_n == len(transcripts) else 1


def replay(a):
    transcripts = json.loads(Path(a.replay).read_text(encoding="utf-8"))
    if is_vision_replay(transcripts):
        return replay_vision(a, transcripts)
    plan = []  # (transcript, [message lists per turn])
    on = start_server(a, "radix_on", twin=False)
    on_res = {}
    legs = {}
    try:
        for t in transcripts:
            hist = [{"role": "system", "content": system_text(t)}] if system_text(t) else []
            reqs, res = [], []
            for turn in t["turns"]:
                msgs = hist + turn["append"]
                r = chat(on, msgs, thinking=bool(t.get("enable_thinking")), max_tokens=t.get("max_tokens", 64), tools=t.get("tools"))
                reqs.append(msgs)
                res.append(r)
                hist = msgs + [{"role": "assistant", "content": r["text"]}]
            plan.append((t, reqs))
            on_res[t["name"]] = res
        raw_lines(on, "radix", 40)
        # leg: stream on the last turn of the first transcript (its own snapshot exists, so it is a hit)
        t0, reqs0 = plan[0]
        # seed: a spec-route (no logprobs) request publishes an entry with draft rows, which the spec radix arm restores
        s0 = os.path.getsize(on.log_path)
        chat(on, reqs0[-1], thinking=bool(t0.get("enable_thinking")), max_tokens=t0.get("max_tokens", 64),
             tools=t0.get("tools"), logprobs=False)
        print(f"ME_RADIX REPLAY seed=stream publish={last_spec_publish(on.log_path, s0, os.path.getsize(on.log_path))!r}", flush=True)
        c = parse_clog(on.snapshot())
        n_r = len(c["radix"])
        body = me_client.chat_body(reqs0[-1], enable_thinking=bool(t0.get("enable_thinking")), temperature=0,
                                   max_tokens=t0.get("max_tokens", 64))
        status, chunks = me_client.http_sse(on.base + "/v1/chat/completions", body)
        route, _ = await_route(on, n_r, 0)
        deltas = "".join(((ch.get("choices") or [{}])[0].get("delta") or {}).get("content") or "" for ch in chunks)
        fin = [(ch["choices"][0].get("finish_reason")) for ch in chunks if ch.get("choices") and ch["choices"][0].get("finish_reason")]
        legs["stream"] = {"route": route, "text": deltas, "finish": fin[-1] if fin else None, "status": status}
        # leg: completions with stop = the first cold content token. inkling2 writes a dropped thought with thinking
        # off; the thought tokens count against max_tokens but never reach `text`, so a max_tokens=1 cold request
        # returned text "" (stop=[""], the hit ran to length; V24 run 20261213T072313Z). Take the first content
        # token from the legacy logprobs of a cold request with the answer budget instead.
        cprompt = PASSAGE + "\n\nQuestion: in one sentence, what is the town named in this document?\nAnswer:"
        cbody = {"model": me_client.MODEL, "prompt": cprompt, "temperature": 0, "max_tokens": MAX_TOKENS}
        st, first = me_client.http_json(on.base + "/v1/completions", dict(cbody, logprobs=1))
        if st != 200 or not isinstance(first, dict) or not first.get("choices"):
            raise DriverError(f"completions HTTP {st}: {str(first)[:300]}")
        tok = first_content_token(first)
        print(f"ME_RADIX REPLAY leg=completions-cold tok={tok!r} finish={first['choices'][0].get('finish_reason')} "
              f"completion_tokens={(first.get('usage') or {}).get('completion_tokens')}", flush=True)
        s0 = os.path.getsize(on.log_path)
        st_seed, _seed = me_client.http_json(on.base + "/v1/completions", dict(cbody))
        if st_seed != 200:
            raise DriverError(f"completions seed HTTP {st_seed}: {str(_seed)[:300]}")
        print(f"ME_RADIX REPLAY seed=completions publish={last_spec_publish(on.log_path, s0, os.path.getsize(on.log_path))!r}", flush=True)
        n_r = len(parse_clog(on.snapshot())["radix"])
        st, hit = me_client.http_json(on.base + "/v1/completions", dict(cbody, stop=[tok]))
        route, _ = await_route(on, n_r, 0)
        legs["completions"] = {"route": route, "tok": tok, "status": st, "resp": hit, "prompt": cprompt}
        raw_lines(on, "radix", 5)  # the stream seed, the stream request, the cold completions request, the completions seed, the hit completions request
        # leg: spec-greedy, the same message lists without logprobs; rounds counted per turn in the server log (C-LOG)
        spec_on, spec_rounds = {}, {}
        for t, reqs in plan:
            spec_on[t["name"]], spec_rounds[t["name"]] = [], []
            for m in reqs:
                start = os.path.getsize(on.log_path)
                spec_on[t["name"]].append(chat(on, m, thinking=bool(t.get("enable_thinking")), max_tokens=t.get("max_tokens", 64),
                                               tools=t.get("tools"), logprobs=False))
                spec_rounds[t["name"]].append(count_spec_rounds(on.log_path, start, os.path.getsize(on.log_path)))
    finally:
        on.stop()
    tw = start_server(a, "radix_off", twin=True)
    try:
        tw_res = {}
        for t, reqs in plan:
            tw_res[t["name"]] = [chat(tw, m, thinking=bool(t.get("enable_thinking")), max_tokens=t.get("max_tokens", 64),
                                      tools=t.get("tools")) for m in reqs]
        spec_tw = {t["name"]: [chat(tw, m, thinking=bool(t.get("enable_thinking")), max_tokens=t.get("max_tokens", 64),
                                    tools=t.get("tools"), logprobs=False) for m in reqs] for t, reqs in plan}
        cb ={"model": me_client.MODEL, "prompt": legs["completions"]["prompt"], "temperature": 0,
              "max_tokens": MAX_TOKENS, "stop": [legs["completions"]["tok"]]}
        st, twin_stop = me_client.http_json(tw.base + "/v1/completions", cb)
    finally:
        tw.stop()

    ok = True
    for t, _ in plan:
        name = t["name"]
        eq = lpe = hits = 0
        for h, w in zip(on_res[name], tw_res[name]):
            c = compare_all([(h, w)])
            eq += int(c["text_equal"] and c["top_equal"])
            lpe += int(c["lp_equal"])
            hits += int((h["route"] or {}).get("route") == "hit")
        n = len(on_res[name])
        thinking = bool(t.get("enable_thinking"))
        empty = [(i, h["finish"]) for i, h in enumerate(on_res[name]) if not answered(h, thinking)]
        for i, fin_ in empty:
            print(f"ME_RADIX REPLAY EMPTY transcript={name} turn={i} finish={fin_}", flush=True)
        ok &= eq == n and lpe == n and hits >= 1 and not empty
        print(f"ME_RADIX REPLAY transcript={name} turns={n} equal={eq} logprob_equal={lpe} hits={hits}", flush=True)
    s = legs["stream"]
    twin_last = spec_tw[plan[0][0]["name"]][-1]  # the stream is a spec-route request: compare with the twin's spec reply
    s_eq = (s["status"] == 200 and bool(s["text"]) and s["text"] == twin_last["text"] and s["finish"] == twin_last["finish"])
    if not s["text"]:
        print(f"ME_RADIX REPLAY EMPTY transcript={plan[0][0]['name']} leg=stream finish={s['finish']}", flush=True)
    s_hit = (s["route"] or {}).get("route") == "hit"
    ok &= s_eq and s_hit
    print(f"ME_RADIX REPLAY leg=stream route={(s['route'] or {}).get('route')} stream_equal={int(s_eq)}", flush=True)
    cl = legs["completions"]
    ch = (cl["resp"].get("choices") or [{}])[0] if isinstance(cl["resp"], dict) else {}
    tw_ch = (twin_stop.get("choices") or [{}])[0] if isinstance(twin_stop, dict) else {}
    first_stop = bool(cl["tok"]) and ch.get("text", None) == "" and ch.get("finish_reason") == "stop"
    twin_same = tw_ch.get("text", None) == "" and tw_ch.get("finish_reason") == "stop"
    h_ct = (cl["resp"].get("usage") or {}).get("completion_tokens") if isinstance(cl["resp"], dict) else None
    w_ct = (twin_stop.get("usage") or {}).get("completion_tokens") if isinstance(twin_stop, dict) else None
    ct_eq = h_ct is not None and h_ct == w_ct  # the hit stops at the same decoded token as the twin
    c_hit = (cl["route"] or {}).get("route") == "hit"
    ok &= first_stop and twin_same and ct_eq and c_hit
    print(f"ME_RADIX REPLAY leg=completions-stop route={(cl['route'] or {}).get('route')} first_token_stop={int(first_stop)} "
          f"finish={ch.get('finish_reason')} equal={int(first_stop and twin_same and ct_eq)} "
          f"completion_tokens={h_ct} twin_completion_tokens={w_ct}", flush=True)
    dump = _dump_pass(a, plan, on_res, spec_on)
    sp = spec_leg_stats(plan, spec_on, spec_rounds, tw=spec_tw, on_res=on_res, dump=dump)
    ok &= sp["pass"]
    print(f"ME_RADIX REPLAY leg=spec-greedy turns={sp['n']} equal={sp['equal']} ar_equal={sp['ar_equal']} "
          f"ar_tie={sp['ar_tie']} ar_ok={sp['ar_ok']} turns_with_rounds={sp['with_rounds']} rounds={sp['rounds']}", flush=True)
    print("ME_RADIX REPLAY PASS" if ok else "ME_RADIX REPLAY FAIL", flush=True)
    return 0 if ok else 1


def spec_leg_stats(plan, spec_on, spec_rounds, tw, on_res, dump=None):
    """Fold the spec-greedy leg: each spec turn (text, finish) vs the twin's same turn and vs the first radix-on pass
    (logprobs on, so AR); PASS needs e == ar_ok == t == n and rounds >= 1 (RT-31). A spec-vs-AR difference that is
    one near-tie argmax flip (`ar_tie`) counts as ar_ok; the spec-vs-twin compare stays exact. A turn whose API judge
    reason is `reasoning` (no logprob surface there) takes its `dump` result `(name, i) -> (tie|None, reason)`."""
    n = e = a_eq = a_tie = t_rounds = rounds = 0
    for t, _ in plan:
        name = t["name"]
        for i, (s, w, ar, r) in enumerate(zip(spec_on[name], tw[name], on_res[name], spec_rounds[name])):
            n += 1
            e += int((s["text"], s["finish"]) == (w["text"], w["finish"]))
            if (s["text"], s["finish"]) == (ar["text"], ar["finish"]):
                a_eq += 1
            else:
                tie, why = _ar_tie(ar, s, TIE_TOL)
                if why == "reasoning" and (dump or {}).get((name, i)) is not None:
                    tie, why = dump[(name, i)]
                if tie is not None:
                    a_tie += 1
                    print(f"ME_RADIX REPLAY TIE transcript={name} turn={i} src={tie.get('src', 'api')} "
                          f"k={tie['k']} margin={tie['margin']:.4f} "
                          f"tol=0.25 ar={tie['ar_tok']!r} spec={tie['sp_tok']!r}", flush=True)
                else:
                    print(f"ME_RADIX REPLAY AR-DIVERGE transcript={name} turn={i} reason={why}", flush=True)
            t_rounds += int(r >= 1)
            rounds += r
    ar_ok = a_eq + a_tie
    return {"n": n, "equal": e, "ar_equal": a_eq, "ar_tie": a_tie, "ar_ok": ar_ok, "with_rounds": t_rounds, "rounds": rounds,
            "pass": n > 0 and e == ar_ok == t_rounds == n and rounds >= 1}


TIE_TOL = 0.25  # max rank1-rank2 logprob margin of an AR argmax that the spec route may flip (source plan.md RA-9)


def _tok_text(token, b):
    return bytes(b).decode("utf-8") if b is not None else token


def _ar_tie(ar, sp, tol=TIE_TOL):
    """(tie dict | None, reason). reason is one of finish|align|rank|margin|rank2 when there is no tie."""
    if (ar["text"], ar["finish"]) == (sp["text"], sp["finish"]):
        return None, "finish"
    if ar.get("reasoning", "") != sp.get("reasoning", ""):
        return None, "reasoning"  # chat logprobs cover content tokens only: no margin for a reasoning flip (use _dump_tie)
    s_ar = ar["text"]  # content coordinates: `ar["lp"]` walks the content text from offset 0
    s_sp = sp["text"]
    if s_ar == s_sp:
        return None, "finish"  # a finish-only difference is never a tie
    d = next((i for i in range(min(len(s_ar), len(s_sp))) if s_ar[i] != s_sp[i]), min(len(s_ar), len(s_sp)))
    o, hit = 0, None
    try:
        for k, (ch, top) in enumerate(ar.get("lp") or []):
            txt = _tok_text(ch[0], ch[1])
            if not txt or s_ar[o:o + len(txt)] != txt:
                continue  # a marker token (e.g. the reasoning close) is not part of the string
            if o <= d < o + len(txt):
                hit = (k, o, ch, top)
                break
            o += len(txt)
    except (UnicodeDecodeError, ValueError):
        return None, "align"
    if hit is None:
        return None, "align"
    k, o_k, ch, top = hit
    try:
        if len(top) < 2:
            return None, "rank"
        t1, t2 = top[0], top[1]
        if _tok_text(t1[0], t1[1]) != _tok_text(ch[0], ch[1]) or float(t1[2]) != float(ch[2]):
            return None, "rank"
        margin = float(t1[2]) - float(t2[2])
        if margin > tol:
            return None, "margin"
        t2_txt = _tok_text(t2[0], t2[1])
    except (UnicodeDecodeError, ValueError):
        return None, "align"
    if not t2_txt or not s_sp[o_k:].startswith(t2_txt):
        return None, "rank2"
    return {"k": k, "margin": margin, "ar_tok": _tok_text(ch[0], ch[1]), "sp_tok": t2_txt, "src": "api"}, ""


def _piece_fn(detok):
    """piece(id) -> the bytes `me_2b.Detok.decode` writes for that one id (same three branches, no decode)."""
    def piece(i):
        s, ty = detok.tokens[i], detok.types[i]
        out = bytearray()
        if ty == detok.NORMAL:
            for c in s:
                out += bytes([detok.byte_of[c]]) if c in detok.byte_of else c.encode("utf-8")
        elif ty == detok.BYTE and re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", s):
            out.append(int(s[3:5], 16))
        else:
            out += s.encode("utf-8")
        return bytes(out)
    return piece


def _dump_walk(s_ar, rows, piece):
    """[(row index, byte offset, piece length)] of the rows whose chosen piece is the next bytes of `s_ar`
    (a piece that is not `s_ar[o:o+len]`, e.g. the reasoning close marker, is skipped)."""
    o, out = 0, []
    for j, (line, _row) in enumerate(rows):
        b = piece(int(line["chosen"]))
        if b and s_ar[o:o + len(b)] == b:
            out.append((j, o, len(b)))
            o += len(b)
    return out


def _dump_tie(s_ar, s_sp, rows, piece, tol=TIE_TOL):
    """Dump judge (src=dump): (tie dict | None, reason) from full-vocab C-LOGITS rows of the AR reply; reason is one of
    dump-rows|align|rank|margin|rank2. Same rule as `_ar_tie` (TIE_TOL); the margin is over the whole vocabulary."""
    import numpy as np
    import me_metrics
    if not rows or any(r is None for _, r in rows) or any(b["pos"] - a["pos"] != 1 for (a, _), (b, _) in zip(rows, rows[1:])):
        return None, "dump-rows"
    d = next((i for i in range(min(len(s_ar), len(s_sp))) if s_ar[i] != s_sp[i]), min(len(s_ar), len(s_sp)))
    hit = next(((j, o) for j, o, n in _dump_walk(s_ar, rows, piece) if o <= d < o + n), None)
    if hit is None:
        return None, "align"
    k, o_k = hit
    line, row = rows[k]
    lsm = me_metrics.log_softmax(row)
    r1 = int(np.argmax(lsm))
    if r1 != int(line["chosen"]):
        return None, "rank"
    masked = lsm.copy()
    masked[r1] = -np.inf
    r2 = int(np.argmax(masked))
    margin = float(lsm[r1] - lsm[r2])
    if margin > tol:
        return None, "margin"
    p2 = piece(r2)
    if not p2 or not s_sp[o_k:].startswith(p2):
        return None, "rank2"
    return {"k": k, "margin": margin, "ar_tok": piece(r1).decode("utf-8", "replace"),
            "sp_tok": p2.decode("utf-8", "replace"), "src": "dump"}, ""


def _dump_seq_rows(rows, s_ar, piece):
    """The rows of the one dumped sequence that is the AR re-run, from its last non-decode row on. Under background
    load (LAIATH_ME_BG_LOAD) filler sequences interleave in the same dump, so the first row's seq is not the request's:
    pick the seq whose chosen pieces walk the most bytes of `s_ar` (first seq on a tie; the judge then says why)."""
    by_seq = {}
    for x in rows:
        by_seq.setdefault(x[0]["seq"], []).append(x)

    def trim(rs):
        last = max((j for j, (ln, _) in enumerate(rs) if ln["phase"] != "decode"), default=0)
        return rs[last:]

    best, best_n = [], -1
    for rs in by_seq.values():
        rs = trim(rs)
        n = sum(k for _j, _o, k in _dump_walk(s_ar, rs, piece))
        if n > best_n:
            best, best_n = rs, n
    return best


def _dump_pass(a, plan, on_res, spec_on):
    """{(transcript, turn): (tie|None, reason)} for the spec-greedy turns that differ from the AR first pass and whose
    API judge reason is `reasoning`. A third server `ar_dump` (LAIATH_DUMP_LOGITS) re-runs the AR request; it starts
    only when such a turn exists. `cal_*` (diagnostic only) compares the dump's content-region logprobs with the API's."""
    pending = []
    for t, reqs in plan:
        name = t["name"]
        for i, (s, ar) in enumerate(zip(spec_on[name], on_res[name])):
            if (s["text"], s["finish"]) != (ar["text"], ar["finish"]) and _ar_tie(ar, s, TIE_TOL)[1] == "reasoning":
                pending.append((t, i, reqs[i]))
    res = {}
    if not pending:
        return res
    import me_2b  # lazy: numpy and the GGUF header reader only when a dump runs
    import me_metrics
    piece = _piece_fn(me_2b.Detok(a.gguf))
    dd = Path(a.out) / "ar_dump"
    srv = start_server(a, "ar_dump", twin=True, dump_dir=dd)
    try:
        for t, i, msgs in pending:
            name = t["name"]
            ar, sp = on_res[name][i], spec_on[name][i]
            n0 = len(me_metrics.read_jsonl(dd / "logits.jsonl"))
            r = chat(srv, msgs, thinking=bool(t.get("enable_thinking")), max_tokens=t.get("max_tokens", 64),
                     tools=t.get("tools"), logprobs=True)
            same = (r["reasoning"], r["text"], r["finish"]) == (ar["reasoning"], ar["text"], ar["finish"])
            s_ar = (ar["reasoning"] + ar["text"]).encode("utf-8")
            rows = _dump_seq_rows(me_metrics.read_logits(dd)[n0:], s_ar, piece)
            s_sp = (sp.get("reasoning", "") + sp["text"]).encode("utf-8")
            cal_n, cal_max = 0, 0.0
            try:
                n_r = len(ar["reasoning"].encode("utf-8"))
                walked = [(j, o) for j, o, _n in _dump_walk(s_ar, rows, piece) if o >= n_r]
                api = [float(ch[2]) for ch, _top in ar["lp"]]
                if walked and len(walked) == len(api):
                    vals = [float(me_metrics.log_softmax(rows[j][1])[int(rows[j][0]["chosen"])]) for j, _o in walked]
                    cal_n, cal_max = len(vals), max(abs(x - y) for x, y in zip(vals, api))
            except (ValueError, TypeError, IndexError):
                cal_n, cal_max = 0, 0.0
            print(f"ME_RADIX REPLAY DUMP transcript={name} turn={i} ids={len(rows)} same_text={int(same)} "
                  f"cal_n={cal_n} cal_max={cal_max:.4f}", flush=True)
            res[(name, i)] = _dump_tie(s_ar, s_sp, rows, piece, TIE_TOL) if same else (None, "dump-mismatch")
    finally:
        srv.stop()
    return res


def ar_tie(ar, sp, tol=TIE_TOL):
    """{k, margin, ar_tok, sp_tok} when the spec reply differs from the AR reply by one near-tie argmax flip, else None."""
    return _ar_tie(ar, sp, tol)[0]


# ---------------------------------------------------------------- V25 row5

S1_FILES = (("2a", ("V05/me_2a.json",)), ("2b1", ("V07/me_2b1.json", "V07b/me_2b1.json")),
            ("2b2", ("V07/2b2/me_2b2.json", "V07/me_2b2.json")), ("2c", ("V10/me_2c.json",)))


def stage_reports(root, dest, model, commit):
    """Copy the per-case tier reports under `root` into the one dir `dest`; a missing 2b-2 report becomes a synthetic
    NOT_RUN (reference_level none). Returns (copied tiers, missing required tiers, commit fields of the copied reports)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    copied, missing, commits = [], [], []
    for tier, cands in S1_FILES:
        src = next((Path(root) / c for c in cands if (Path(root) / c).exists()), None)
        if src is None:
            if tier == "2b2":
                me_report.write(dest, "2b2", "NOT_RUN", model=model, reference_level="none", commit=commit)
            else:
                missing.append(tier)
            continue
        shutil.copyfile(src, dest / me_report.FILES[tier])
        copied.append(tier)
        commits.append(json.loads(src.read_text(encoding="utf-8")).get("commit"))
    return copied, missing, commits


def resident_setting(root):
    """Resident-slot setting found in a run's server logs or reports ('unknown' when none names it)."""
    pat = re.compile(r"resident\w*(?:\s+\w+)?[\"']?\s*[=:]\s*(\d+)", re.I)
    for p in sorted(Path(root).rglob("server.log")) + sorted(Path(root).rglob("me_*.json")):
        try:
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                m = pat.search(ANSI.sub("", line))
                if m:
                    return m.group(1)
        except OSError:
            continue
    return "unknown"


def hit_cells(root):
    n = 0
    for p in Path(root).rglob("server.log"):
        n += sum(1 for r in parse_clog(p.read_text(encoding="utf-8", errors="replace").splitlines())["radix"]
                 if r[1].get("route") == "hit")
    return n


def row5(a):
    import me_baseline
    Path(a.out).mkdir(parents=True, exist_ok=True)
    copied, missing, commits = stage_reports(a.s1_root, a.staged_s1, a.model, a.s1_commit)
    field = "empty" if all(c == "" for c in commits) else next((c for c in commits if c != ""), "empty")
    n = len(copied)
    print(f"ME_ROW5 S1-SOURCE root={a.s1_root} commit_field={field} handoff={a.s1_handoff} files={n}", flush=True)
    if missing or any(c != a.s1_commit for c in commits):
        print(f"ME_ROW5 FAIL S1 reports missing={missing} commit_fields={commits}", flush=True)
        return 1
    if me_baseline.promote(a.model, a.staged_s1, a.s1_commit, a.baseline_dir) != 0:  # a function call: the CLI refuses an empty --commit
        return 1
    _, head_missing, _ = stage_reports(a.head_root, a.staged_head, a.model, me_report.git_commit())
    if head_missing:
        print(f"ME_ROW5 FAIL HEAD reports missing={head_missing} under {a.head_root}", flush=True)
        return 1
    print(f"ME_ROW5 CONFOUND resident_head={resident_setting(a.head_root)} resident_s1={resident_setting(a.s1_root)} "
          f"hit_cells={hit_cells(a.head_root)}", flush=True)
    return me_baseline.check(a.model, a.staged_head, a.baseline_dir)


# ---------------------------------------------------------------- self-test

def _resp(tokens, text=None, finish="stop"):
    """tokens: [(token, logprob_str)]; each position lists its token plus one alternative as top-5."""
    content = [{"token": t, "logprob": float(lp), "bytes": list(t.encode()),
                "top_logprobs": [{"token": t, "logprob": float(lp), "bytes": list(t.encode())},
                                 {"token": "z", "logprob": -9.5, "bytes": [122]}]} for t, lp in tokens]
    return {"choices": [{"message": {"content": text if text is not None else "".join(t for t, _ in tokens)},
                         "finish_reason": finish, "logprobs": {"content": content}}], "usage": {"prompt_tokens": 800}}


def _store_run(order, toks):
    """Model of the single-capture store: [(name, route, snap_pos)] over token-list requests sent in `order`."""
    store, out = {}, []
    for name in order:
        t = toks[name]
        last = len(t) - 1
        hit = max((sp for sp, key in store.items() if sp <= last and tuple(t[:sp]) == key), default=0)
        if hit:
            out.append((name, "hit", hit))  # a hit never captures
            continue
        out.append((name, "cold", 0))
        b = (last // CHUNK) * CHUNK
        if b > 0:
            store[b] = tuple(t[:b])
    return out


def _negprefix_fixture():
    p1 = list(range(1100))
    toks = {"p1": p1, "p0": p1[:700], "p2": p1[:700] + [9000 + i for i in range(200)],
            "p3": p1[:300] + [-1] + p1[301:]}
    order = [n for n, _ in negprefix_requests("x" * 1000, 620, 300)]
    assert order == ["p1", "p0", "p2", "p3"], order
    got = _store_run(order, toks)
    assert got == [("p1", "cold", 0), ("p0", "cold", 0), ("p2", "hit", 512), ("p3", "cold", 0)], got
    mutated = _store_run([n for n in order if n != "p0"], toks)  # positive control: without P0, P2 is cold
    assert mutated[1] == ("p2", "cold", 0), mutated
    print("SELF-TEST negprefix order ok")


def self_test():
    log = ["\x1b[2m2026\x1b[0m INFO INKLING2-KV-BACKING ranks=48 page=64 global_blocks=136 swa_blocks=24 bytes=1",
           "INKLING2-CONV-POOL layers=48 slot_bytes=79872 slots=4 bytes=1",
           "INKLING2-RADIX route=cold reason=no_match matched=0 snap_pos=0 prompt_len=800 restored_bytes=0 "
           "copied_bytes=0 shared_global_blocks=0 tree_evictions=0",
           "INKLING2-RADIX-CAPTURE boundary=512 stored=1 reason=ok",
           "INKLING2-RADIX route=hit reason=hit matched=800 snap_pos=512 prompt_len=800 restored_bytes=104497152 "
           "copied_bytes=%d shared_global_blocks=8 tree_evictions=0" % side_cbytes(512)]
    c = parse_clog(log)
    assert [r[1]["route"] for r in c["radix"]] == ["cold", "hit"] and c["engine_pool"] and not c["radix_disabled"]
    skipped = parse_clog(log + ["x inkling2_loop_pool_skip fa_backing=none mtp_backing=none gdn_pool=none"])
    assert not skipped["engine_pool"]  # negative control: a pool-skip line gives ENGINE-POOL FAIL
    assert not parse_clog(log[:1])["engine_pool"]  # negative control: no conv pool line
    assert c["capture"][0][1]["boundary"] == 512 and c["capture"][0][1]["stored"] == 1
    assert cbytes(512) == 104497152 and cbytes(7680) == 423100416
    assert bytes_ok(c["radix"][1][1]) and not bytes_ok(c["radix"][0][1])
    assert not bytes_ok(dict(c["radix"][1][1], restored_bytes=1))  # positive control: a wrong byte count fails
    print("SELF-TEST clog parse ok")

    assert evict_budget(2048, 1400) == 632 and evict_budget(2048, 1900) == 132
    try:
        evict_budget(2048, 2040)  # negative control: no budget left must raise
        raise AssertionError("evict_budget(2048, 2040) did not raise")
    except DriverError:
        pass
    print("SELF-TEST evict_budget ok")

    hit = ("INKLING2-RADIX route=hit reason=hit matched=1100 snap_pos=1024 prompt_len=1100 restored_bytes=%d "
           "copied_bytes=171442176 shared_global_blocks=16 tree_evictions=0" % cbytes(1024))
    cap = {"boundary": 1024, "stored": 1}
    cold3 = "INKLING2-RADIX route=cold reason=no_match matched=0 snap_pos=0 prompt_len=800 restored_bytes=0 " \
            "copied_bytes=0 shared_global_blocks=0 tree_evictions=%d"
    c2 = parse_clog([cold3 % 0, hit, cold3 % 3])
    assert c2["evict"] == 3, c2["evict"]  # evictions = growth of tree_evictions across the route lines
    # Negative controls: an old `INKLING2-KV-POOL evict` line is not counted, a flat counter and a single line give 0.
    assert parse_clog([cold3 % 0, "INKLING2-KV-POOL evict need=29 free_before=24 total=40", hit])["evict"] == 0
    assert parse_clog([cold3 % 5, hit.replace("tree_evictions=0", "tree_evictions=5")])["evict"] == 0
    assert parse_clog([cold3 % 2])["evict"] == 0
    h = c2["radix"][1][1]
    assert h["copied_bytes"] == side_cbytes(1024) == 171442176 and h["shared_global_blocks"] == 16
    assert side_cbytes(512) == 87719936 and bytes_ok(h)
    cold = {"route": "cold", "reason": "no_match"}
    same = ("x", "x", "x")
    good = evict_checks(cold, [cap], h, cold, 1, same)
    assert all(good.values()), good
    # Negative controls: an A3 hit, no eviction line, a wrong shared count and a differing text each fail one check.
    assert not evict_checks(cold, [cap], h, dict(h), 1, same)["a3"]
    assert not evict_checks(cold, [cap], h, cold, 0, same)["evict"]
    assert not evict_checks(cold, [cap], dict(h, shared_global_blocks=8), cold, 1, same)["a2"]
    assert not evict_checks(cold, [cap], h, cold, 1, ("x", "x", "y"))["text"]
    assert not evict_checks(cold, [], h, cold, 1, same)["a1"]
    print("SELF-TEST evict checks ok")

    # E5 --lockfill verdicts: every check has a negative control.
    la, lb = {"route": "cold"}, {"route": "hit", "snap_pos": 512}
    assert all(lockfill_checks(la, lb, 1, 200).values())
    assert not lockfill_checks(dict(la, route="hit"), lb, 1, 200)["a"]
    assert not lockfill_checks(la, dict(lb, snap_pos=1024), 1, 200)["b"]
    assert not lockfill_checks(la, dict(lb, route="cold"), 1, 200)["b"]
    assert not lockfill_checks(la, lb, 0, 200)["evict"]
    assert not lockfill_checks(la, lb, 1, 503)["no503"]
    assert http_status(DriverError("HTTP 503: pool exhausted")) == 503 and http_status(DriverError("x")) == 0
    print("SELF-TEST lockfill checks ok")

    # E7 --swa-reuse: event parser and verdicts, with negative controls.
    g4 = parse_g4([
        '\x1b[2m2026\x1b[0m INFO event="mtp_radix_reuse_eligible" snap_pos=64 src="grid"',
        'INFO event="radix_reuse_eligible" snap_pos=1024 aligned_matched_len=2560 prompt_len=2700 src="grid"',
        "INFO event=\"gemma4_mtp_radix_reuse_eligible\" snap_pos=2048 src=\"tip\""])
    assert g4 == {"eligible": [(1024, "grid")], "pin_miss": 0}, g4
    assert parse_g4(['INFO event="swa_reuse_pin_miss" snap_pos=1024 site="ar"'])["pin_miss"] == 1
    assert all(swa_reuse_checks(g4["eligible"], 0, "Hollowmere", "Hollowmere").values())
    assert not swa_reuse_checks([], 0, "x", "x")["hit"]
    assert not swa_reuse_checks([(512, "grid")], 0, "x", "x")["hit"]
    assert not swa_reuse_checks([(1024, "tip")], 0, "x", "x")["hit"]
    assert not swa_reuse_checks([(1024, "grid")], 1, "x", "x")["pin"]
    assert not swa_reuse_checks([(1024, "grid")], 0, "x", "y")["text"]
    assert not swa_reuse_checks([(1024, "grid")], 0, "", "")["text"]
    assert not swa_reuse_checks([(1024, "grid")], 0, "a<turn|>", "a<turn|>")["text"]
    print("SELF-TEST swa-reuse checks ok")

    base = [("The", "-0.1234567"), (" town", "-0.5"), (" is", "-0.25")]
    a, b = summarize(_resp(base)), summarize(_resp(base))
    r = compare(a, b)
    assert r["text_equal"] and r["top_equal"] and r["lp_equal"] and r["pos"] is None
    print("SELF-TEST equal branch ok")
    diff = summarize(_resp(base[:2] + [(" was", "-0.75")]))
    r = compare(a, diff)
    assert not r["text_equal"] and not r["top_equal"] and not r["lp_equal"] and r["pos"] == 2
    print("SELF-TEST one-token-diff branch ok")
    ulp = math.nextafter(-0.1234567, 0.0)
    ulp_resp = _resp(base)
    ulp_resp["choices"][0]["logprobs"]["content"][0]["logprob"] = ulp
    r = compare(a, summarize(ulp_resp))
    assert r["text_equal"] and r["top_equal"] and not r["lp_equal"] and r["pos"] == 0 and 0 < r["max"] < 1e-15, r
    print("SELF-TEST one-ulp branch ok")
    print("LOGPROB-DIFF max=%g pos=%d" % (r["max"], r["pos"]))
    short = summarize(_resp(base[:2], text="The town"))
    r = compare(a, short)
    assert not r["lp_equal"] and r["pos"] == 2 and r["max"] == math.inf
    print("SELF-TEST length-diff branch ok")
    tool_a = summarize({"choices": [{"message": {"content": "", "tool_calls": [
        {"id": "x1", "function": {"name": "f", "arguments": "{\"b\": 1, \"a\": 2}"}}]}, "finish_reason": "tool_calls"}]})
    tool_b = summarize({"choices": [{"message": {"content": "", "tool_calls": [
        {"id": "y2", "function": {"name": "f", "arguments": {"a": 2, "b": 1}}}]}, "finish_reason": "tool_calls"}]})
    assert compare(tool_a, tool_b)["text_equal"]  # ids and key order are not differences
    tool_c = summarize({"choices": [{"message": {"content": "", "tool_calls": [
        {"id": "y2", "function": {"name": "f", "arguments": {"a": 3, "b": 1}}}]}, "finish_reason": "tool_calls"}]})
    assert not compare(tool_a, tool_c)["text_equal"]
    print("SELF-TEST tool-call compare ok")

    _negprefix_fixture()
    empty_a, empty_b = summarize(_resp([], text="", finish="length")), summarize(_resp([], text="", finish="length"))
    assert compare(empty_a, empty_b)["text_equal"]  # the raw compare alone cannot tell
    assert not answered(empty_a) and not answered(empty_a, thinking=True)  # scen()/NEGPREFIX/replay verdict guard
    assert answered(a) and answered(tool_a) and not answered(tool_a, thinking=True)
    print("SELF-TEST empty-answer guard ok")

    lp_resp = {"choices": [{"text": " Hollowmere.", "finish_reason": "stop",
                            "logprobs": {"tokens": [" Hollow", "mere", "."], "token_logprobs": [-0.1, -0.2, -0.3]}}]}
    assert first_content_token(lp_resp) == " Hollow"
    assert first_content_token({"choices": [{"text": "", "finish_reason": "length"}]}) == ""  # thought-only reply
    print("SELF-TEST completions first content token ok")

    root = Path(me_client.REPO / ".laiath" / "tmp")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as d:
        s1 = Path(d) / "s1"
        for rel in ("V05/me_2a.json", "V07/me_2b1.json", "V10/me_2c.json"):
            (s1 / rel).parent.mkdir(parents=True, exist_ok=True)
            (s1 / rel).write_text(json.dumps({"commit": ""}), encoding="utf-8")
        copied, missing, commits = stage_reports(s1, Path(d) / "st", "m", "")
        assert copied == ["2a", "2b1", "2c"] and missing == [] and commits == ["", "", ""]
        syn = json.loads((Path(d) / "st" / "me_2b2.json").read_text(encoding="utf-8"))
        assert syn["verdict"] == "NOT_RUN" and syn["reference_level"] == "none" and syn["commit"] == ""
        (s1 / "V10/me_2c.json").unlink()
        assert stage_reports(s1, Path(d) / "st2", "m", "")[1] == ["2c"]  # positive control: a missing report is reported
        lg = s1 / "V05" / "2a" / "server.log"
        lg.parent.mkdir(parents=True)
        lg.write_text("\n".join(log) + "\nresident slots=24\n", encoding="utf-8")
        assert hit_cells(s1) == 1 and resident_setting(s1) == "24" and resident_setting(Path(d) / "st") == "unknown"
    print("SELF-TEST row5 staging ok")
    print("SELF-TEST PASS")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--canary", action="store_true")
    ap.add_argument("--hit-vs-cold", action="store_true")
    ap.add_argument("--evict", action="store_true", help="E4 pool-pressure scenario (run at --max-ctx 2048)")
    ap.add_argument("--lockfill", action="store_true", help="E5 lock+fill scenario (run at --max-ctx 2048)")
    ap.add_argument("--swa-reuse", action="store_true", help="E7 gemma4 SWA window reuse (run at --max-ctx 8192)")
    ap.add_argument("--replay", help="replay transcripts file (C-REPLAY)")
    ap.add_argument("--row5", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--gguf")
    ap.add_argument("--exe", default=str(me_client.REPO / "laiath" / "target" / "release" / "laiath-api"))
    ap.add_argument("--max-ctx", default="8192")
    ap.add_argument("--pool-blocks", default="128")
    ap.add_argument("--prompt-tokens", type=int, default=2200)
    ap.add_argument("--tag", default="V20")
    ap.add_argument("--out", default=".")
    ap.add_argument("--model", default="inkling2_mini")
    ap.add_argument("--s1-root")
    ap.add_argument("--s1-commit", default="")
    ap.add_argument("--s1-handoff", default="")
    ap.add_argument("--head-root")
    ap.add_argument("--staged-s1")
    ap.add_argument("--staged-head")
    ap.add_argument("--baseline-dir")
    ap.add_argument("--fixtures", help="vision replay: fixture dir (fixtures.json + PNGs)")
    ap.add_argument("--mmproj", help="vision replay: mmproj GGUF appended to the server argv")
    ap.add_argument("--env-allow", action="append", default=[],
                    help="vision replay: LAIATH_* names kept in the server env (LAIATH_DUMP_PROMPT_IDS is always kept)")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    try:
        if a.row5:
            return row5(a)
        if not a.gguf:
            ap.error("--gguf is required")
        if a.canary:
            return canary(a)
        if a.hit_vs_cold:
            return hit_vs_cold(a)
        if a.evict:
            return evict(a)
        if a.lockfill:
            return lockfill(a)
        if a.swa_reuse:
            if a.model != "gemma4":
                ap.error("--swa-reuse needs --model gemma4")
            return swa_reuse(a)
        if a.replay:
            return replay(a)
    except DriverError as e:
        print(f"ME_RADIX FAIL {e}", flush=True)
        return 1
    ap.error("one of --canary --hit-vs-cold --evict --lockfill --swa-reuse --replay --row5 --self-test")


if __name__ == "__main__":
    sys.exit(main())
