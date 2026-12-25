#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""S4 concurrent-equality driver (C-DRIVER, plan.md section 9): requests sent concurrently to one laiath-api server
must equal their solo twins (sequential requests on the same server, or on the reference server a mode names).

Modes: canary (draft, 2 rows), rows (no draft, 4 rows, every second streamed), mixed (greedy + seeded sampled +
logprobs rows), spec (draft vs a --no-dspark twin), radix (wl07 shape, draft, cold twin), cascade (shared prefix;
twin runs LAIATH_CASCADE_SDP=0), chunk (two ~6K prompts chunk-prefilling beside two decoders), joinleave (6 requests
against mc 4, one cancelled).

Prints one `ME_CONC mode=...` line, the per-mode evidence lines and, last, `<TAG> PASS` or `<TAG> FAIL ...`
(the verdict terms are the functions below; the constants are DA rows and change only with a DA amendment).
Concurrent = a thread per request over urllib (`me_fork_parity.concurrent_pair` is 2-text only).
Prompts are sized with one method: a `max_tokens: 1` chat request whose `usage.prompt_tokens` is the served length (RT-36)."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import me_client  # noqa: E402

N_DRAFT = 7
CHUNK_TIES_MAX = 1
MIN_BATCH = 2
KV_BLOCK_BYTES, SWA_SLOT_BYTES, CONV_SLOT_BYTES, DRAFT_BLOCK_BYTES = 2097152, 251658240, 3833856, 786432
PAGE = 64
ANSI = re.compile(r"\x1b\[[0-9;]*m")
KV = re.compile(r"([A-Za-z_][\w]*)=(\S+)")
DISABLE_RADIX = {"engine.disable_radix": "1"}


class DriverError(Exception):
    pass


# ---------------------------------------------------------------- log parsing (pure)

def kv_of(text):
    """{key: int | str} of the `key=value` tokens of `text`."""
    return {k: (int(v) if re.fullmatch(r"-?\d+", v) else v) for k, v in KV.findall(text)}


def scan(lines, needle):
    """[(line index, kv dict)] of the lines holding `needle` (ANSI colour stripped)."""
    out = []
    for i, raw in enumerate(lines):
        line = ANSI.sub("", raw)
        j = line.find(needle)
        if j >= 0:
            out.append((i, kv_of(line[j + len(needle):])))
    return out


def _accepted(d):
    v = d.get("accepted")
    if isinstance(v, int):
        return [v]
    try:
        return [int(x) for x in str(v).strip("[]").split(",") if x != ""]
    except ValueError:
        return []


def parse_log(lines):
    """The C-LOG records of a server log."""
    slots = scan(lines, "INKLING2-SLOTS ")
    alloc = scan(lines, "INKLING2-ALLOC ")
    return {
        "slots": slots[-1][1] if slots else None,
        "alloc": alloc[-1][1] if alloc else None,
        "devices": [d for _, d in scan(lines, "INKLING2-DEVICE ")],
        "steps": [d.get("n", 0) for _, d in scan(lines, "INKLING2-BATCH step ") if isinstance(d.get("n"), int)],
        "joins": scan(lines, "INKLING2-BATCH join "),
        "leaves": scan(lines, "INKLING2-BATCH leave "),
        "solo": [d.get("reason", "?") for _, d in scan(lines, "INKLING2-BATCH solo ")],
        "spec_batches": [(i, d.get("n", 0), _accepted(d)) for i, d in scan(lines, "INKLING2-SPEC-BATCH ")],
        "spec_stops": scan(lines, "INKLING2-SPEC-STOP "),
        "chunks": [d for _, d in scan(lines, "INKLING2-CHUNK ")],
        "cascades": [d for _, d in scan(lines, "INKLING2-CASCADE ")],
    }


def max_batch(p):
    """(ar_batch, spec_batch, max_batch): largest n over INKLING2-BATCH step lines (AR host) and INKLING2-SPEC-BATCH lines."""
    ar = max(p["steps"], default=0)
    sp = max((n for _, n, _ in p["spec_batches"] if isinstance(n, int)), default=0)
    return ar, sp, max(ar, sp)


def slots_formula(p, mc, max_ctx, draft):
    """SLOTS-FORMULA (the one definition, RT-20/RT-33): the INKLING2-SLOTS fields against the formula recomputed from the
    driver's own mc/max_ctx/draft, and the kv/conv byte terms against the INKLING2-ALLOC `kv=` / `conv=` fields."""
    s, a = p["slots"], p["alloc"]
    if not s or not a:
        return False
    try:
        kvb, swa, conv, total = s["kv_blocks"], s["swa_slots"], s["conv_slots"], s["bytes"]
        kv_term = kvb * KV_BLOCK_BYTES + swa * SWA_SLOT_BYTES + (kvb * DRAFT_BLOCK_BYTES if draft else 0)
        conv_term = conv * CONV_SLOT_BYTES
        return (kvb == mc * math.ceil(max_ctx / PAGE) + 8 and swa == mc
                and conv == 16 + mc + (mc if draft else 0)
                and total == kv_term + conv_term
                and kv_term == a["kv"] and conv_term == a["conv"])
    except (KeyError, TypeError):
        return False


def slots_fit(p):
    return bool(p["slots"]) and p["slots"].get("fit") == 1


def alloc_fits(p):
    return bool(p["alloc"]) and p["alloc"].get("fits") == 1


def device_peak(p):
    """(ok, line suffix): ok only with >= 1 DEVICE line, a numeric ALLOC `limit=` and every DEVICE `peak=` <= it
    (the DEVICE line's own `limit=` is the TTM limit and is not read, RT-30)."""
    peaks = [d["peak"] for d in p["devices"] if isinstance(d.get("peak"), int)]
    lim = (p["alloc"] or {}).get("limit")
    lim_ok = isinstance(lim, int)
    ok = bool(peaks) and lim_ok and all(x <= lim for x in peaks)
    return ok, f"lines={len(p['devices'])} alloc_limit={lim if lim_ok else 'none'} max_peak={max(peaks, default=0)}"


def mixed_accept_rounds(p):
    """INKLING2-SPEC-BATCH rounds whose accept vector holds N_DRAFT and a value below it."""
    return sum(1 for _, _, acc in p["spec_batches"] if N_DRAFT in acc and any(a < N_DRAFT for a in acc))


def stop_in_run(p):
    """INKLING2-SPEC-STOP after_reject=0 lines strictly inside an accepted run (pos < run_len-1) between the first and
    last INKLING2-SPEC-BATCH n>=2 line (reported only)."""
    idx = [i for i, n, _ in p["spec_batches"] if isinstance(n, int) and n >= 2]
    if not idx:
        return 0
    lo, hi = idx[0], idx[-1]
    return sum(1 for i, d in p["spec_stops"]
               if lo <= i <= hi and d.get("after_reject") == 0 and d.get("pos", 1 << 30) < d.get("run_len", 0) - 1)


def accept_hist(p):
    h = [0] * (N_DRAFT + 1)
    for _, _, acc in p["spec_batches"]:
        for a in acc:
            if 0 <= a <= N_DRAFT:
                h[a] += 1
    return h


def cascade_blocks(p, cached):
    """(ok, line suffix) of T07 CASCADE-BLOCKS: every INKLING2-CASCADE n>=2 line's prefix_blocks lies in
    [floor(min cached/64), floor(max cached/64)] of the concurrent requests and that minimum is >= 1 (RT-32)."""
    lines = [d for d in p["cascades"] if isinstance(d.get("n"), int) and d["n"] >= 2]
    seen = [d["prefix_blocks"] for d in lines if isinstance(d.get("prefix_blocks"), int)]
    emin = min(cached) // PAGE if cached else 0
    emax = max(cached) // PAGE if cached else 0
    ok = bool(lines) and len(seen) == len(lines) and emin >= 1 and all(emin <= s <= emax for s in seen)
    return ok, (f"lines={len(lines)} expect_min={emin} expect_max={emax} "
                f"seen_min={min(seen, default=0)} seen_max={max(seen, default=0)}")


def chunk_sessions(p):
    """(sessions with >= 2 INKLING2-CHUNK lines, smallest chunk count among them)."""
    cnt = {}
    for d in p["chunks"]:
        if "sess" in d:
            cnt[d["sess"]] = cnt.get(d["sess"], 0) + 1
    multi = [c for c in cnt.values() if c >= 2]
    return len(multi), min(multi, default=0)


def slot_reuse(p, cancel_mark):
    """(ok, leave slot, join slot): the first leave line logged at or after log index `cancel_mark` (the cancelled
    session's leave) is followed by a join line on the same slot."""
    lv = next(((i, d) for i, d in p["leaves"] if i >= cancel_mark), None)
    if lv is None:
        return False, None, None
    slot = lv[1].get("slot")
    later = [d.get("slot") for i, d in p["joins"] if i > lv[0]]
    return slot is not None and slot in later, slot, (slot if slot in later else (later[0] if later else None))


# ---------------------------------------------------------------- verdict (pure)

def classify(solo, conc, tie_fn=None, cmp_lp=False):
    """('equal'|'tie'|'diff', margin). `tie_fn(solo, conc) -> tie dict | None` is only given where C-TIE applies."""
    same = all(solo.get(k) == conc.get(k) for k in ("text", "reasoning", "tools", "finish"))
    if same and cmp_lp:
        same = solo.get("lp") == conc.get("lp")
    if same:
        return "equal", 0.0
    if tie_fn is not None:
        tie = tie_fn(solo, conc)
        if tie:
            return "tie", float(tie["margin"])
    return "diff", 0.0


def tally(verdicts):
    """{rows, equal, ties, diff, max_margin} of [(kind, margin)]."""
    return {"rows": len(verdicts), "equal": sum(k == "equal" for k, _ in verdicts),
            "ties": sum(k == "tie" for k, _ in verdicts), "diff": sum(k == "diff" for k, _ in verdicts),
            "max_margin": max((m for k, m in verdicts if k == "tie"), default=0.0)}


def passes(mode, t, mb, flags):
    """(ok, failed terms). C-DRIVER: diff 0, ties 0 (chunk, rows-long: <= 1), max_batch >= 2 and the mode's named terms."""
    bad = []
    if t["rows"] < 1 or t["diff"] != 0 or t["equal"] + t["ties"] != t["rows"]:
        bad.append("diff")
    if t["ties"] > (CHUNK_TIES_MAX if mode in ("chunk", "rows-long") else 0):
        bad.append("ties")
    if mb < MIN_BATCH:
        bad.append("max_batch")
    bad += [k for k, v in flags.items() if not v]
    return not bad, bad


def conc_line(mode, n, t, p):
    ar, sp, mb = max_batch(p)
    return (f"ME_CONC mode={mode} n={n} rows={t['rows']} equal={t['equal']} ties={t['ties']} diff={t['diff']} "
            f"max_margin={t['max_margin']:.4f} max_batch={mb} ar_batch={ar} spec_batch={sp} solo={len(p['solo'])}")


# ---------------------------------------------------------------- requests

def _usage_cached(u, met=None):
    """Cached prompt tokens. laiath-api puts actual_prefill_tokens in the top-level `laiath_metrics` object of the
    response (openai/schema.rs:721, on one stream chunk: sse.rs:157), not in `usage` (Usage has only the 3 counts)."""
    u = u or {}
    for k in ("cached_tokens",):
        if isinstance(u.get(k), int):
            return u[k]
    for sub in ("prompt_tokens_details", "input_tokens_details"):
        if isinstance((u.get(sub) or {}).get("cached_tokens"), int):
            return u[sub]["cached_tokens"]
    for src in (met or {}, u):
        if isinstance(src.get("actual_prefill_tokens"), int) and isinstance(u.get("prompt_tokens"), int):
            return u["prompt_tokens"] - src["actual_prefill_tokens"]  # cached = prompt_tokens - actual prefill (engine.rs:328)
    return 0


def _body(spec):
    kw = {"temperature": spec.get("temperature", 0), "max_tokens": spec.get("max_tokens", 256)}
    if spec.get("seed") is not None:
        kw["seed"] = spec["seed"]
    if spec.get("logprobs"):
        kw.update(logprobs=True, top_logprobs=5)
    if spec.get("extras"):
        kw["extras"] = spec["extras"]
    return me_client.chat_body(spec["messages"], enable_thinking=bool(spec.get("thinking", False)), **kw)


def _stream(url, body, cancel_after, on_cancel):
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=me_client._HEADERS)
    text, reasoning, finish, usage, met, n, cancelled = [], [], None, None, None, 0, False
    with me_client._opener().open(req, timeout=900) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            j = json.loads(payload)
            if j.get("usage"):
                usage = j["usage"]
            if j.get("laiath_metrics"):
                met = j["laiath_metrics"]
            ch =(j.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                text.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            if delta.get("content") or delta.get("reasoning_content"):
                n += 1
            finish = ch.get("finish_reason") or finish
            if cancel_after and n >= cancel_after:
                cancelled = True
                if on_cancel:
                    on_cancel()
                break  # leaving the with-block closes the connection: the client cancel
    return {"text": "".join(text), "reasoning": "".join(reasoning), "tools": [], "finish": finish, "lp": [],
            "prompt_tokens": (usage or {}).get("prompt_tokens"), "completion_tokens": (usage or {}).get("completion_tokens"),
            "cached": _usage_cached(usage, met), "cancelled": cancelled}


def run_request(base, spec):
    """One chat request -> {text, reasoning, tools, finish, lp, prompt_tokens, cached, cancelled}."""
    import me_radix_hit as rh
    body, url = _body(spec), base + "/v1/chat/completions"
    if spec.get("stream"):
        return _stream(url, body, spec.get("cancel_after"), spec.get("on_cancel"))
    status, resp = me_client.http_json(url, body)
    if status != 200 or not isinstance(resp, dict) or not resp.get("choices"):
        raise DriverError(f"HTTP {status}: {str(resp)[:300]}")
    s = rh.summarize(resp)
    s["prompt_tokens"] = (resp.get("usage") or {}).get("prompt_tokens")
    s["completion_tokens"] = (resp.get("usage") or {}).get("completion_tokens")
    s["cached"] = _usage_cached(resp.get("usage"), resp.get("laiath_metrics"))
    s["cancelled"] = False
    return s


def run_solo(base, specs, *, lp=False, extras=None):
    """Sequential twins: non-stream, no delay, no cancel."""
    out = []
    for s in specs:
        out.append(run_request(base, dict(s, stream=False, cancel_after=None, on_cancel=None, delay=0,
                                          logprobs=lp or s.get("logprobs"), extras=extras or s.get("extras"))))
    return out


def run_concurrent(base, specs):
    """One thread per spec (start after spec['delay'] s); results in spec order."""
    res, errs = [None] * len(specs), []

    def work(i):
        try:
            time.sleep(specs[i].get("delay", 0))
            res[i] = run_request(base, specs[i])
        except Exception as e:  # noqa: BLE001 - reported once below
            errs.append(f"request {i}: {e}")

    ths = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(len(specs))]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout=1800)
    if errs or any(t.is_alive() for t in ths):
        raise DriverError("; ".join(errs) or "concurrent request still running after 1800 s")
    return res


def served_tokens(base, messages):
    """RT-36: usage.prompt_tokens of a max_tokens=1 request of the same chat template."""
    body = me_client.chat_body(messages, enable_thinking=False, temperature=0, max_tokens=1)
    status, resp = me_client.http_json(base + "/v1/chat/completions", body)
    if status != 200 or not isinstance(resp, dict) or not (resp.get("usage") or {}).get("prompt_tokens"):
        raise DriverError(f"sizing request HTTP {status}: {str(resp)[:200]}")
    return resp["usage"]["prompt_tokens"]


def sized_text(base, wrap, lo, hi, nonce, build=None):
    """Filler text whose wrapped request is served at lo..hi prompt tokens: (text, served tokens). `build(nchars, nonce)`
    makes the document (default me_radix_hit.build_text)."""
    import me_radix_hit as rh
    build = build or rh.build_text
    target = (lo + hi) // 2
    nchars = target * 4
    for _ in range(14):
        text = build(nchars + 400, nonce)[:nchars]
        p = served_tokens(base, wrap(text))
        if lo <= p <= hi:
            return text, p
        if abs(p - target) > 3:
            nchars = max(200, int(nchars * target / p))
        else:
            nchars += (target - p) * 4
    raise DriverError(f"could not size a prompt to {lo}..{hi} tokens (last served {p})")


def user(text):
    return [{"role": "user", "content": text}]


def prompts_by_name():
    d = json.loads((HERE / "prompts" / "me_prompts.json").read_text(encoding="utf-8"))
    return {p["id"]: p["messages"] for p in d}


# ---------------------------------------------------------------- servers and modes

class Run:
    def __init__(self, a):
        self.a, self.servers = a, []

    def start(self, name, *, draft=False, no_dspark=False, env=None):
        a = self.a
        argv = ["--device", "0", "--max-ctx", a.max_ctx, "--pool-blocks", a.pool_blocks, "--max-concurrent", a.max_concurrent]
        if no_dspark:
            argv.append("--no-dspark")
        elif draft:
            argv += ["--dspark-draft", a.draft]
        srv = me_client.Server(a.exe, a.gguf, argv, env if env is not None else me_client.strip_env(os.environ),
                               Path(a.out) / name)
        srv.start()
        self.servers.append(srv)
        if not srv.wait_ready():
            raise DriverError(f"server {name} not ready, exit={srv.stop()}")
        return srv

    def log(self, srv):
        time.sleep(1.0)  # log-pump lag
        return srv.snapshot()

    def close(self):
        for s in self.servers:
            try:
                s.stop()
            except Exception:  # noqa: BLE001
                pass


def pair_verdicts(names, solo, conc, *, tie_idx=(), cmp_lp_idx=()):
    import me_radix_hit as rh
    out = []
    for i, (s, c) in enumerate(zip(solo, conc)):
        out.append(classify(s, c, (lambda s, c: rh._ar_tie(s, c)[0]) if i in tie_idx else None, cmp_lp=i in cmp_lp_idx))
    return out


def print_reqs(tag, conc):
    for i, c in enumerate(conc):
        print(f"ME_CONC_REQ tag={tag} idx={i} prompt_tokens={c.get('prompt_tokens')} cached_tokens={c.get('cached', 0)}", flush=True)


def spec_of(messages, **kw):
    return dict(messages=messages, **kw)


def mode_canary(a, run):
    pr = prompts_by_name()
    srv = run.start("server", draft=True)
    specs = [spec_of(pr["add"], max_tokens=256), spec_of(pr["fact-in-prompt"], max_tokens=256)]
    solo = run_solo(srv.base, specs)
    conc = run_concurrent(srv.base, specs)
    p = parse_log(run.log(srv))
    t = tally(pair_verdicts(None, solo, conc))
    flags = {"slots_fit": slots_fit(p), "slots_formula": slots_formula(p, int(a.max_concurrent), int(a.max_ctx), True),
             "alloc_fits": alloc_fits(p)}
    ok, suffix = device_peak(p)
    flags["device_peak"] = ok
    return t, p, flags, [f"{a.tag} SLOTS-FORMULA ok={int(flags['slots_formula'])}", f"{a.tag} DEVICE-PEAK ok={int(ok)} {suffix}"], conc


def mode_rows(a, run):
    pr = prompts_by_name()
    srv = run.start("server")
    names = ["copy-word", "add", "multiply", "fact-in-prompt"]
    solo_specs = [spec_of(pr[n], max_tokens=256) for n in names]
    conc_specs = [dict(s, stream=bool(i % 2)) for i, s in enumerate(solo_specs)]
    solo = run_solo(srv.base, solo_specs)
    conc = run_concurrent(srv.base, conc_specs)
    p = parse_log(run.log(srv))
    return tally(pair_verdicts(names, solo, conc)), p, {}, [], conc


def mode_rows_long(a, run):
    """RT-15 (C-ROWSLONG): 4 cold rows of 1100..1200 prompt tokens (past kv::WINDOW) + 256 decode tokens, co-batched at 4."""
    srv = run.start("server")
    wraps = [(lambda t, k=k: user("Document:\n" + t + f"\n\nTask: write section {k + 9} of the document in the same style, at least 300 words."))
             for k in range(4)]
    texts = [sized_text(srv.base, wraps[k], 1100, 1200, f"rowslong-s4p-{k}")[0] for k in range(4)]
    solo_specs = [spec_of(wraps[k](texts[k]), max_tokens=256) for k in range(4)]
    conc_specs = [dict(s, stream=bool(i % 2)) for i, s in enumerate(solo_specs)]
    solo = run_solo(srv.base, solo_specs, lp=True, extras=DISABLE_RADIX)
    conc = run_concurrent(srv.base, [dict(s, extras=DISABLE_RADIX) for s in conc_specs])
    print_reqs(a.tag, conc)
    p = parse_log(run.log(srv))
    t = tally(pair_verdicts(None, solo, conc, tie_idx=(0, 1, 2, 3)))
    pmin = min((c.get("prompt_tokens") or 0) for c in conc)
    cmin = min((r.get("completion_tokens") or 0) for r in solo + conc)
    cached_max = max(r.get("cached", 0) for r in solo + conc)
    long_rows = pmin >= 1100 and cmin >= 64
    cold = cached_max == 0
    batch4 = max_batch(p)[0] == int(a.max_concurrent)
    ev = [f"{a.tag} ROWS-LONG ok={int(long_rows)} prompt_min={pmin} completion_min={cmin} kv_max={pmin + cmin} "
          f"cold={int(cold)} cached_max={cached_max}"]
    return t, p, {"long_rows": long_rows, "cold": cold, "batch4": batch4}, ev, conc


def mode_mixed(a, run):
    pr = prompts_by_name()
    srv = run.start("server")
    specs = [spec_of(pr["add"], max_tokens=256), spec_of(pr["multiply"], max_tokens=256),
             spec_of(pr["word-problem"], max_tokens=256, temperature=0.8, seed=7),
             spec_of(pr["ordered-words"], max_tokens=128, logprobs=True)]
    solo = run_solo(srv.base, specs)
    conc = run_concurrent(srv.base, specs)
    p = parse_log(run.log(srv))
    t = tally(pair_verdicts(None, solo, conc, cmp_lp_idx=(3,)))
    print(f"ME_CONC_SOLO reasons={sorted(set(p['solo']))} count={len(p['solo'])}", flush=True)
    return t, p, {"solo_reason": len(p["solo"]) >= 1}, [], conc


def copy_prompt():
    import me_radix_hit as rh
    return user("Repeat the following paragraph back verbatim and add nothing else:\n\n" + rh.PASSAGE)


def mode_spec(a, run):
    pr = prompts_by_name()
    if not a.draft:
        raise DriverError("--mode spec needs --draft")
    specs = [spec_of(copy_prompt(), max_tokens=512)] + [spec_of(pr[n], max_tokens=256)
                                                         for n in ("code-name", "word-problem", "ordered-words")]
    # one model server at a time: two resident copies do not fit the device budget (the second refuses at load)
    ref = run.start("ref-no-dspark", no_dspark=True)
    solo = run_solo(ref.base, specs)
    ref.stop()
    srv = run.start("server", draft=True)
    conc = run_concurrent(srv.base, specs)
    p = parse_log(run.log(srv))
    t = tally(pair_verdicts(None, solo, conc))
    hist = accept_hist(p)
    mar = mixed_accept_rounds(p)
    ok, suffix = device_peak(p)
    flags = {"slots_fit": slots_fit(p), "alloc_fits": alloc_fits(p), "device_peak": ok, "mixed_accept_rounds": mar >= 1}
    ev = [f"{a.tag} SPEC-MIX mixed_accept_rounds={mar} stop_in_run={stop_in_run(p)}",
          "ME_CONC_ACCEPT_HIST " + " ".join(f"a{i}={c}" for i, c in enumerate(hist)),
          f"{a.tag} DEVICE-PEAK ok={int(ok)} {suffix}"]
    return t, p, flags, ev, conc


def mode_radix(a, run):
    if not a.draft:
        raise DriverError("--mode radix needs --draft")
    tails = [f"\n\nQuestion {i}: summarise section {i + 1} of the document in two sentences." for i in range(4)]
    # one model server at a time: two resident copies do not fit the device budget (the second refuses at load)
    # the solo twin runs the same route as the concurrent rows (spec, draft loaded) on a cold server with radix off:
    # spec verify vs AR decode may differ at a near tie (S3 plan RA-9), so an AR twin is not "its solo run"
    ref = run.start("ref-cold", draft=True)
    text, _ = sized_text(ref.base, lambda t: user("Document:\n" + t + tails[0]), 6300, 6600, "radix-s4q")
    specs = [spec_of(user("Document:\n" + text + tl), max_tokens=1024) for tl in tails]
    solo = run_solo(ref.base, specs, extras=DISABLE_RADIX)
    ref.stop()
    srv = run.start("server", draft=True)
    # the sizing request of the final text seeds the radix store (a cold prefill captures snapshots)
    served_tokens(srv.base, user("Document:\n" + text + tails[0]))
    conc = run_concurrent(srv.base, specs)
    print_reqs(a.tag, conc)
    p = parse_log(run.log(srv))
    t = tally(pair_verdicts(None, solo, conc))
    dump_rows(Path(a.out) / "radix-rows.json", solo, conc)
    flags = {"cached_all": all(c.get("cached", 0) > 0 for c in conc)}
    return t, p, flags, [], conc


def first_div(x, y):
    """Index of the first differing character of two strings (len of the shorter when one is a prefix), None if equal."""
    if x == y:
        return None
    return next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))


def dump_rows(path, solo, conc):
    """Diagnostics only (no verdict): each row's solo and concurrent text/reasoning/finish and the first differing char."""
    rows = [{"idx": i, "div_text": first_div(s.get("text") or "", c.get("text") or ""),
             "div_reasoning": first_div(s.get("reasoning") or "", c.get("reasoning") or ""),
             "solo": {k: s.get(k) for k in ("text", "reasoning", "finish", "cached")},
             "conc": {k: c.get(k) for k in ("text", "reasoning", "finish", "cached", "prompt_tokens")}}
            for i, (s, c) in enumerate(zip(solo, conc))]
    Path(path).write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    for r in rows:
        print(f"ME_CONC_DIV idx={r['idx']} div_text={r['div_text']} div_reasoning={r['div_reasoning']}", flush=True)


def mode_cascade(a, run):
    tails = [f"\n\nQuestion {i}: list three facts from the document about topic {i}." for i in range(4)]
    # one model server at a time: two resident copies do not fit the device budget (the second refuses at load)
    ref = run.start("ref-sdp0", env=dict(me_client.strip_env(os.environ), LAIATH_CASCADE_SDP="0"))
    # the last sizing request is the prefix alone: it seeds the twin's radix store
    prefix, ptoks = sized_text(ref.base, lambda t: user("Document:\n" + t), 2048, 2111, "cascade-s4q")
    print(f"ME_CONC_PREFIX tag={a.tag} prefix_tokens={ptoks}", flush=True)
    specs = [spec_of(user("Document:\n" + prefix + tl), max_tokens=192) for tl in tails]
    solo = run_solo(ref.base, specs)
    ref.stop()
    srv = run.start("server")
    served_tokens(srv.base, user("Document:\n" + prefix))  # same radix seed on the cascade server
    conc = run_concurrent(srv.base, specs)
    print_reqs(a.tag, conc)
    p = parse_log(run.log(srv))
    ok, suffix = cascade_blocks(p, [c.get("cached", 0) for c in conc])
    t = tally(pair_verdicts(None, solo, conc))
    return t, p, {"cascade_blocks": ok}, [f"{a.tag} CASCADE-BLOCKS ok={int(ok)} {suffix}"], conc


def mode_chunk(a, run):
    import me_radix_hit as rh
    pr = prompts_by_name()
    srv = run.start("server")
    texts = [sized_text(srv.base, lambda t: user("Document:\n" + t + "\n\nQuestion: name the first section."), 5800, 6200, f"chunk-s4q-{k}")
             for k in range(2)]
    longs = [spec_of(user("Document:\n" + t + "\n\nQuestion: name the first section."), max_tokens=64, delay=1.0) for t, _ in texts]
    decoders = [spec_of(pr["add"], max_tokens=400), spec_of(pr["fact-in-prompt"], max_tokens=400)]
    specs = decoders + longs
    solo = run_solo(srv.base, specs, lp=True, extras=DISABLE_RADIX)
    c0 = len(srv.snapshot())  # CHUNK-SESSIONS counts the concurrent window only (sizing/solo/rerun sessions chunk too)
    conc = run_concurrent(srv.base, specs)
    cs, mn = chunk_sessions(parse_log(run.log(srv)[c0:]))
    print_reqs(a.tag, conc)
    rerun = run_request(srv.base, dict(longs[0], delay=0, stream=False))  # radix hit on the chunk-end captures
    rerun_equal = all(rerun[k] == conc[2][k] for k in ("text", "reasoning", "tools", "finish"))
    print(f"ME_CONC_RERUN tag={a.tag} equal={int(rerun_equal)} cached_tokens={rerun.get('cached', 0)}", flush=True)
    p = parse_log(run.log(srv))
    t = tally(pair_verdicts(None, solo, conc, tie_idx=(2, 3)))
    print(f"{a.tag} CHUNK-SESSIONS chunk_sessions={cs} min_chunks={mn} prompt_tokens={texts[0][1]},{texts[1][1]}", flush=True)
    return t, p, {"chunk_sessions": cs >= 2 and mn >= 2, "rerun_equal": rerun_equal}, [], conc


def mode_joinleave(a, run):
    pr = prompts_by_name()
    srv = run.start("server")
    names = ["copy-word", "add", "multiply", "ordered-words", "word-problem", "fact-in-prompt"]
    mark = [None]
    specs = [spec_of(pr[n], max_tokens=256, delay=d) for n, d in zip(names, (0, 0.2, 0.4, 0.6, 1.5, 1.7))]
    # thinking on: with it off the inkling2 router drops the thought text (laiath-api engine.rs ink_drop_reasoning),
    # so no delta reached the client until the answer began and the 20-delta cancel fired after the batch drained
    # (T09 run 20261218T054144Z: cancel seen at 39 s, after the last leave). Reasoning deltas stream from token one.
    specs[2] = dict(spec_of(user("Write a long essay of at least 600 words on the history of lighthouses."), max_tokens=600,
                            delay=0.4), stream=True, cancel_after=20, thinking=True,
                    on_cancel=lambda: mark.__setitem__(0, len(srv.snapshot())))
    solo_specs = [s for i, s in enumerate(specs) if i != 2]
    solo = run_solo(srv.base, solo_specs)
    conc_all = run_concurrent(srv.base, specs)
    conc = [c for i, c in enumerate(conc_all) if i != 2]
    p = parse_log(run.log(srv))
    t = tally(pair_verdicts(None, solo, conc))
    cancelled = conc_all[2]["cancelled"]
    ok, ls, js = slot_reuse(p, mark[0] if mark[0] is not None else 1 << 30)
    reuse_equal = all(classify(solo[i], conc[i])[0] == "equal" for i in (3, 4))  # the two waiting requests (spec idx 4, 5)
    print(f"{a.tag} SLOT-REUSE slot_reuse={int(ok)} reuse_equal={int(reuse_equal)}", flush=True)
    print(f"ME_CONC_JOINLEAVE cancelled={int(cancelled)} leave_slot={ls} join_slot={js} joins={len(p['joins'])} leaves={len(p['leaves'])}", flush=True)
    return t, p, {"cancelled": cancelled, "slot_reuse": ok, "reuse_equal": reuse_equal}, [], conc


MODES = {"canary": mode_canary, "rows": mode_rows, "mixed": mode_mixed, "spec": mode_spec, "radix": mode_radix,
         "cascade": mode_cascade, "chunk": mode_chunk, "joinleave": mode_joinleave, "rows-long": mode_rows_long}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--draft")
    ap.add_argument("--max-ctx", default="8192")
    ap.add_argument("--pool-blocks", default="520")
    ap.add_argument("--max-concurrent", default="4")
    ap.add_argument("--mode", required=True, choices=sorted(MODES))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=".")
    a = ap.parse_args(argv)
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    markers = me_client.manifest_markers(manifest)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    run = Run(a)
    try:
        t, p, flags, evidence, conc = MODES[a.mode](a, run)
    except DriverError as e:
        print(f"ME_CONC FAIL {a.mode}: {e}", flush=True)
        print(f"{a.tag} FAIL driver", flush=True)
        return 1
    finally:
        run.close()
    leaked = [m for c in conc for m in me_client.scan_markers(c.get("text"), markers)]
    if leaked:
        t = dict(t, diff=t["diff"] + 1)
        print(f"ME_CONC_MARKER leaked={sorted(set(leaked))}", flush=True)
    print(conc_line(a.mode, int(a.max_concurrent), t, p), flush=True)
    for line in evidence:
        print(line, flush=True)
    ok, bad = passes(a.mode, t, max_batch(p)[2], flags)
    print(f"{a.tag} PASS" if ok else f"{a.tag} FAIL {' '.join(bad)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
