#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fork-parity driver (plan.md section 6 C-PAR "Two arms", PROXY): LAIATH vs the prism llama.cpp fork on the same GGUF.

Natural arm (LAIATH server 1, default config; fork default request): 8 fixed raw prompts, 32 tokens, STOP kept as a
token on both sides, per-position KL (stop ids included) over rows 0..d (d = first divergence), one-sided stops counted
(stop_mismatch <= STOP_MISMATCH_MAX, stop_clear = fork stop margin > STOP_FLIP_MARGIN_MAX). Forced arm (LAIATH server 2
with LAIATH_EOS_MASK_MIN_TOKENS=128; fork ignore_eos): both return 32 tokens, KL per position over the top-20 union minus
the stop set (manifest stop_ids + fork EOG ids from the fork's `generation_settings.logit_bias` echo of an ignore_eos probe), no stop id in a LAIATH top-20 row. The streamed
concurrent pair runs on server 2 (128-token replies, windows must overlap, each byte-equal to its solo run).

Lines (last one is the verdict, exit 0 only on PASS, 3 on NOT_RUN): ME_FORKPAR threshold / tokens / tokens_ok /
natural (per prompt and summary) / stopset / forced env / forced (per prompt and summary) / concurrent / PASS|FAIL|NOT_RUN.
The verdict constants (N_TOKENS, TOP_K, STOP_MISMATCH_MAX, STOP_FLIP_MARGIN_MAX) are DA-2 invariant: a later edit needs a DA-2 amendment.
The oracle zip is an untrusted binary: fresh empty dir per run, run from that dir, GGUF passed as an argument.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import me_client  # noqa: E402
import me_metrics  # noqa: E402

N_TOKENS = 32
TOP_K = 20
# Stated tolerance (plan.md C-PAR natural arm): at most 1 of 8 prompts where exactly one engine stops at the first divergence.
STOP_MISMATCH_MAX = 1
# PROXY (plan.md C-PAR): largest fork stop margin (nat) among the exp1.json position-0 stops (0.639).
STOP_FLIP_MARGIN_MAX = 0.64
FORCE_ENV = "LAIATH_EOS_MASK_MIN_TOKENS"   # eos_mask.rs env override read before the model row (RA-12)
FORCE_VALUE = "128"
N_PROMPTS = 8
PAIR_TOKENS = 128
REQ_TIMEOUT = 300.0
READY_TIMEOUT = 600.0
THRESHOLD_KEY = "2b1.kl_max"
SCRATCH = me_client.REPO / ".laiath" / "tmp" / "fork-parity" / "oracle"
_HEADERS = {"Content-Type": "application/json", "User-Agent": "curl/8.0"}


class ReqTimeout(Exception):
    pass


class ReqError(Exception):
    pass


def emit(line):
    print(line, flush=True)


# ---------------------------------------------------------------- HTTP (own timeout; proxy bypassed)

def _open(req, timeout):
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)


def _is_timeout(e):
    return isinstance(e, (socket.timeout, TimeoutError)) or isinstance(getattr(e, "reason", None), (socket.timeout, TimeoutError))


def post_json(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=_HEADERS)
    try:
        with _open(req, timeout) as r:
            raw, status = r.read().decode("utf-8", "replace"), r.status
    except urllib.error.HTTPError as e:
        raw, status = e.read().decode("utf-8", "replace"), e.code
    except (urllib.error.URLError, OSError) as e:
        raise (ReqTimeout(str(e)) if _is_timeout(e) else ReqError(str(e)))
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, raw


def post_sse(url, body, timeout, t_ref):
    """(status, text, first, last) of a streaming POST: text = joined non-empty choices[0].text, first/last =
    seconds since t_ref of the first/last such chunk (None with no content chunk)."""
    req = urllib.request.Request(url, data=json.dumps(dict(body, stream=True)).encode(), headers=_HEADERS)
    parts, first, last = [], None, None
    try:
        with _open(req, timeout) as r:
            if r.status != 200:
                raise ReqError(f"HTTP {r.status}")
            for line in r:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                ch = json.loads(payload).get("choices") or [{}]
                t = ch[0].get("text") or ""
                if t:
                    now = time.monotonic() - t_ref
                    first = now if first is None else first
                    last = now
                    parts.append(t)
    except urllib.error.HTTPError as e:
        raise ReqError(f"HTTP {e.code}")
    except (urllib.error.URLError, OSError) as e:
        raise (ReqTimeout(str(e)) if _is_timeout(e) else ReqError(str(e)))
    except ValueError as e:
        raise ReqError(f"bad sse json: {e}")
    return 200, "".join(parts), first, last


# ---------------------------------------------------------------- response parsing

def parse_laiath(resp, max_tokens=N_TOKENS):
    """({"ids", "tops", "text", "finish_reason", "n", "stop"}, prompt_tokens) from a /v1/completions body with
    return_tokens_as_token_ids (completions.rs:105-131, :211-230); (None, None) for an unusable body.
    stop = len(ids) (the position of the unlisted stop token) when finish_reason is "stop" and fewer than
    max_tokens tokens came back, else None."""
    try:
        ch = resp["choices"][0]
        lp = ch["logprobs"]
        tid = lambda s: int(str(s).split("token_id:", 1)[1])
        ids = [tid(t) for t in lp["tokens"]]
        tops = [{tid(k): float(v) for k, v in row.items()} for row in lp["top_logprobs"]]
        fin = ch.get("finish_reason")
        return ({"ids": ids, "tops": tops, "text": ch.get("text", ""), "finish_reason": fin, "n": len(ids),
                 "stop": len(ids) if fin == "stop" and len(ids) < max_tokens else None}, int(resp["usage"]["prompt_tokens"]))
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None, None


def parse_fork(resp, resolve=None):
    """{"ids", "tops", "stop_type", "stop"} from a fork /completion body: completion_probabilities[].{id,
    top_logprobs[{id, logprob}]} (new) or [].{content, probs[{tok_str, prob}]} (old; ids come from resolve(text) ->
    id|None). stop = index of the last (EOG) entry when stop_type == "eos", else None. None when neither shape is
    present or an id cannot be resolved."""
    try:
        items = resp["completion_probabilities"]
        ids, tops = [], []
        for it in items:
            if "top_logprobs" in it:
                ids.append(int(it["id"]))
                tops.append({int(t["id"]): float(t["logprob"]) for t in it["top_logprobs"]})
            elif "probs" in it:
                if resolve is None:
                    return None
                cid = resolve(it.get("content", ""))
                row = {}
                for p in it["probs"]:
                    k = resolve(p["tok_str"])
                    if k is not None and float(p["prob"]) > 0:
                        row[k] = math.log(float(p["prob"]))
                if cid is None or not row:
                    return None
                ids.append(cid)
                tops.append(row)
            else:
                return None
        if not ids:
            return None
        st = resp.get("stop_type")
        return {"ids": ids, "tops": tops, "stop_type": st, "stop": len(ids) - 1 if st == "eos" else None}
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


_NEG_INF = -1e30


def _is_neg_inf(b):
    return b is None or (isinstance(b, (int, float)) and not isinstance(b, bool) and b <= _NEG_INF)


def fork_eog_from_settings(resp):
    """Sorted unique EOG ids of a fork /completion body: the `generation_settings.logit_bias` entries biased to -inf
    (JSON null) by an ignore_eos request, as {"token", "bias"} dicts or [token, bias] pairs; [] for any other input."""
    try:
        lb = resp["generation_settings"]["logit_bias"]
    except (KeyError, TypeError, IndexError):
        return []
    if not isinstance(lb, list):
        return []
    ids = set()
    for e in lb:
        try:
            if isinstance(e, dict):
                if "bias" in e and _is_neg_inf(e["bias"]):
                    ids.add(int(e["token"]))
            elif isinstance(e, (list, tuple)) and len(e) == 2:
                if e[1] is False or _is_neg_inf(e[1]):
                    ids.add(int(e[0]))
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(ids)


def probe_fork_eog(fork_base, text, timeout):
    """(outcome, ids) of one ignore_eos probe of the fork: outcome is ok | timeout | error | http:<code> | no-key."""
    body = {"prompt": text, "n_predict": 4, "temperature": 0, "n_probs": TOP_K, "ignore_eos": True, "cache_prompt": False}
    try:
        st, r = post_json(fork_base + "/completion", body, timeout)
    except ReqTimeout:
        return "timeout", []
    except (ReqError, ValueError):
        return "error", []
    if st != 200:
        return f"http:{st}", []
    try:
        reachable = isinstance(r["generation_settings"]["logit_bias"], list)
    except (KeyError, TypeError, IndexError):
        reachable = False
    if not reachable:
        return "no-key", []
    return "ok", fork_eog_from_settings(r)


def stopset(manifest_ids, fork_eog):
    """(counted, excluded): counted = manifest stop ids that the fork also treats as EOG (no fallback);
    excluded = manifest union fork EOG (never scored in the forced KL)."""
    man, eog = set(manifest_ids), set(fork_eog)
    return man & eog, man | eog


def _ids(ids):
    return ",".join(str(i) for i in sorted(ids)) if ids else "none"


def load_manifest_stops(path):
    p = Path(path)
    if not p.is_file():
        return ()
    return tuple(int(x) for x in json.loads(p.read_text(encoding="utf-8")).get("stop_ids", []))


# ---------------------------------------------------------------- measurement and verdict

def kl_position(fork_top, lai_top):
    """KL(fork || laiath) over the union of both top-k id sets; a token missing from one side takes that side's
    own smallest top-k logprob; both are renormalised over the union."""
    keys = set(fork_top) | set(lai_top)
    ff, lf = min(fork_top.values()), min(lai_top.values())
    p = {k: math.exp(fork_top.get(k, ff)) for k in keys}
    q = {k: math.exp(lai_top.get(k, lf)) for k in keys}
    sp, sq = sum(p.values()), sum(q.values())
    return sum((p[k] / sp) * math.log((p[k] / sp) / (q[k] / sq)) for k in keys)


def kl_position_excl(fork_top, lai_top, excluded):
    """Forced-arm KL: stop ids (`excluded`) dropped from both rows, each side renormalised over its non-stop entries
    with its own non-stop minimum as floor; None when a side has no non-stop entry."""
    ft = {k: v for k, v in fork_top.items() if k not in excluded}
    lt = {k: v for k, v in lai_top.items() if k not in excluded}
    if not ft or not lt:
        return None
    return kl_position(ft, lt)


def stop_margin(row, stops):
    """|best stop-id logprob - best non-stop logprob| in a top-k row (no stop id in the row: the row's own minimum
    stands in for the stop logprob); None when the row has no non-stop entry."""
    s = [v for k, v in row.items() if k in stops]
    n = [v for k, v in row.items() if k not in stops]
    if not n:
        return None
    return abs((max(s) if s else min(row.values())) - max(n))


STOP = -1  # sentinel id of the stop token in the extended natural sequences


def _extended(ids, stop, is_fork):
    """Sequence with STOP as a token: the fork's last (EOG) entry is replaced by STOP, LAIATH's STOP is appended."""
    ids = list(ids)
    if stop is None:
        return ids
    return ids[:stop] + [STOP] if is_fork else ids + [STOP]


def prompt_row(pid, fork, lai, fork_n, lai_n, bound, stops=()):
    """Natural-arm result row. d = first divergence of the extended sequences (None when equal); stop_ok is false
    when exactly one side has STOP at d; KL (stop ids included, max over rows) over the rows both sides have at 0..d;
    margins at d (fork row; LAIATH row when it exists)."""
    fx = _extended(fork["ids"], fork.get("stop"), True)
    lx = _extended(lai["ids"], lai.get("stop"), False)
    n = min(len(fx), len(lx))
    d = next((i for i in range(n) if fx[i] != lx[i]), None)
    if d is None and len(fx) != len(lx):
        d = n
    stop_ok = True
    if d is not None:
        stop_ok = (d < len(fx) and fx[d] == STOP) == (d < len(lx) and lx[d] == STOP)
    shared = min(len(fork["tops"]), len(lai["tops"]))
    last = shared - 1 if d is None else min(d, shared - 1)
    kls = [kl_position(fork["tops"][i], lai["tops"][i]) for i in range(last + 1)]
    kl = max(kls) if kls else None
    fm = lm = None
    if d is not None:
        fm = stop_margin(fork["tops"][d], stops) if d < len(fork["tops"]) else None
        lm = stop_margin(lai["tops"][d], stops) if d < len(lai["tops"]) else None
    clear = (not stop_ok) and fm is not None and fm > STOP_FLIP_MARGIN_MAX
    return {"id": pid, "skipped": False, "d": d, "rows": len(kls), "kl": kl, "fork_n": fork_n, "laiath_n": lai_n,
            "fork_stop": fork.get("stop"), "laiath_stop": lai.get("stop"), "fork_margin": fm, "laiath_margin": lm,
            "tokens_ok": fork_n == lai_n, "kl_ok": kl is None or kl <= bound, "stop_ok": stop_ok, "stop_clear": clear,
            "lai_seen": {s: sum(1 for row in lai["tops"][:N_TOKENS] if s in row) for s in stops}}


def skip_row(pid):
    return {"id": pid, "skipped": True, "d": None, "rows": 0, "kl": None, "fork_n": None, "laiath_n": None,
            "fork_stop": None, "laiath_stop": None, "fork_margin": None, "laiath_margin": None,
            "tokens_ok": False, "kl_ok": False, "stop_ok": True, "stop_clear": False,
            "len_ok": False, "prefix": 0, "kl_pos_max": None, "fork_len": None, "laiath_len": None, "stop_in_top": 0,
            "lai_seen": {}, "ids_in_top": {}, "fork_seen": {}}


def forced_row(pid, fork, lai, bound, excluded, counted):
    """Forced-arm row (both sides ignore stops): len_ok = both return N_TOKENS; KL per position over 0..first greedy
    divergence inclusive with `excluded` dropped; stop_in_top = LAIATH top-k rows at positions < N_TOKENS holding an
    id of `counted` (a masked id is -inf and dropped, so a correct engine gives 0)."""
    n = min(len(fork["ids"]), len(lai["ids"]), len(fork["tops"]), len(lai["tops"]))
    d = next((i for i in range(n) if fork["ids"][i] != lai["ids"][i]), None)
    last = n - 1 if d is None else d
    kls = [k for k in (kl_position_excl(fork["tops"][i], lai["tops"][i], excluded) for i in range(last + 1)) if k is not None]
    kmax = max(kls) if kls else None
    sit = sum(1 for row in lai["tops"][:N_TOKENS] if any(c in row for c in counted))
    return {"id": pid, "skipped": False, "fork_len": len(fork["ids"]), "laiath_len": len(lai["ids"]),
            "len_ok": len(fork["ids"]) == N_TOKENS and len(lai["ids"]) == N_TOKENS, "prefix": n if d is None else d,
            "rows": len(kls), "kl_pos_max": kmax, "kl_ok": kmax is None or kmax <= bound, "stop_in_top": sit,
            "ids_in_top": {c: sum(1 for row in lai["tops"][:N_TOKENS] if c in row) for c in counted},
            "fork_seen": {c: sum(1 for row in fork["tops"][:N_TOKENS] if c in row) for c in counted}}


def windows_overlap(a, b):
    """True only when a0 < b1 and b0 < a1; a window is (first, last) with None for no content."""
    if None in a or None in b:
        return False
    return a[0] < b[1] and b[0] < a[1]


def decide(nat, forced, equal, overlap):
    """(verdict, reasons): PASS iff tokens_ok = N/N, natural stop_mismatch <= STOP_MISMATCH_MAX with stop_clear 0 and
    natural kl_bad 0, forced len_ok = N/N, forced kl_bad 0 and stop_in_top 0, concurrent equal 2/2 and overlap true."""
    reasons = []
    tok = sum(1 for r in nat if r["tokens_ok"])
    if len(nat) != N_PROMPTS or tok != len(nat):
        reasons.append(f"tokens_ok={tok}/{N_PROMPTS}")
    mism = sum(1 for r in nat if not r["stop_ok"])
    if mism > STOP_MISMATCH_MAX:
        reasons.append(f"stop_mismatch={mism}/{N_PROMPTS}")
    if any(r["stop_clear"] for r in nat):
        reasons.append("stop_clear")
    if not all(r["kl_ok"] for r in nat):
        reasons.append("natural_kl")
    if len(forced) != N_PROMPTS or not all(r["len_ok"] for r in forced):
        reasons.append("forced_len")
    if not all(r["kl_ok"] for r in forced):
        reasons.append("forced_kl")
    if sum(r["stop_in_top"] for r in forced) > 0:
        reasons.append("forced_stop_in_top")
    if equal < 2:
        reasons.append(f"concurrent_equal={equal}/2")
    if not overlap:
        reasons.append("overlap=false")
    return ("FAIL" if reasons else "PASS"), reasons


# ---------------------------------------------------------------- request flow

def load_prompts(path):
    """First N_PROMPTS raw prompt strings as [(id, text)]: an entry is a string, {"id","prompt"}, or {"id","messages"}
    (the user contents joined by a newline, no chat template)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for i, e in enumerate(data):
        if isinstance(e, str):
            out.append((f"p{i}", e))
        elif "prompt" in e:
            out.append((str(e.get("id", f"p{i}")), e["prompt"]))
        else:
            out.append((str(e.get("id", f"p{i}")), "\n".join(m["content"] for m in e["messages"] if m.get("role") == "user")))
    return out[:N_PROMPTS]


def _skip(pid, reason):
    emit(f"ME_FORKPAR skip prompt id={pid} reason={reason}")


def fork_resolver(fork_base, timeout):
    cache = {}

    def resolve(text):
        if text not in cache:
            try:
                st, r = post_json(fork_base + "/tokenize", {"content": text, "add_special": False}, timeout)
                tk = r.get("tokens") if st == 200 and isinstance(r, dict) else None
                cache[text] = int(tk[0]) if tk and len(tk) == 1 else None
            except (ReqError, ReqTimeout, ValueError, TypeError):
                cache[text] = None
        return cache[text]
    return resolve


def _fork_and_laiath(pid, text, fork_base, lai_base, model, timeout, forced):
    """(fork, lai, lai_n, fork_n) of one prompt, or None after printing the skip line. The forced arm sends the
    fork `ignore_eos: true` (LAIATH's forcing is the server env); an empty LAIATH list is kept, never skipped."""
    fork_n = None
    try:
        if not forced:
            st, r = post_json(fork_base + "/tokenize", {"content": text}, timeout)
            if st != 200 or not isinstance(r, dict) or not isinstance(r.get("tokens"), list):
                raise ReqError(f"tokenize HTTP {st}")
            fork_n = len(r["tokens"])
        body = {"prompt": text, "n_predict": N_TOKENS, "temperature": 0, "n_probs": TOP_K, "cache_prompt": False}
        if forced:
            body["ignore_eos"] = True
        st, fr = post_json(fork_base + "/completion", body, timeout)
        if st == 200 and isinstance(fr, dict) and isinstance(fr.get("timings"), dict):
            cn = fr["timings"].get("cache_n")
            if isinstance(cn, int) and not isinstance(cn, bool) and cn > 0:
                emit(f"ME_FORKPAR note fork_cache_n={cn} id={pid}")
        fork = parse_fork(fr, fork_resolver(fork_base, timeout)) if st == 200 else None
    except ReqTimeout:
        _skip(pid, "fork-timeout")
        return None
    except ReqError:
        fork = None
    if fork is None:
        _skip(pid, "fork-error")
        return None
    try:
        st, lr = post_json(lai_base + "/v1/completions",
                           {"model": model, "prompt": text, "max_tokens": N_TOKENS, "temperature": 0, "logprobs": TOP_K,
                            "raw_prompt": True, "return_tokens_as_token_ids": True}, timeout)
    except ReqTimeout:
        _skip(pid, "laiath-timeout")
        return None
    except ReqError:
        _skip(pid, "laiath-error")
        return None
    lai, lai_n = parse_laiath(lr) if st == 200 else (None, None)
    if lai is None:
        _skip(pid, "laiath-error")
        return None
    return fork, lai, lai_n, fork_n


def one_prompt(pid, text, fork_base, lai_base, model, bound, timeout, stops=()):
    """Natural-arm row of one prompt (fork and LAIATH default requests), or a skip row."""
    got = _fork_and_laiath(pid, text, fork_base, lai_base, model, timeout, False)
    if got is None:
        return skip_row(pid)
    fork, lai, lai_n, fork_n = got
    row = prompt_row(pid, fork, lai, fork_n, lai_n, bound, stops)
    emit(f"ME_FORKPAR tokens id={pid} fork_n={fork_n} laiath_n={lai_n}")
    return row


def one_forced(pid, text, fork_base, lai_base, model, bound, timeout, excluded, counted):
    """Forced-arm row of one prompt (fork ignore_eos, LAIATH on the forced server), or a skip row."""
    got = _fork_and_laiath(pid, text, fork_base, lai_base, model, timeout, True)
    if got is None:
        return skip_row(pid)
    return forced_row(pid, got[0], got[1], bound, excluded, counted)


def _pair_body(model, text):
    return {"model": model, "prompt": text, "max_tokens": PAIR_TOKENS, "temperature": 0}


def concurrent_pair(lai_base, model, texts, timeout):
    """(equal, overlap, windows): solo streamed runs (128 tokens) of texts[0], texts[1], then both at once from two
    threads; equal = how many pair texts equal their solo text byte for byte."""
    if len(texts) < 2:
        return 0, False, [(None, None), (None, None)]
    url = lai_base + "/v1/completions"
    solo = []
    for i in (0, 1):
        try:
            solo.append(post_sse(url, _pair_body(model, texts[i]), timeout, time.monotonic())[1])
        except (ReqTimeout, ReqError) as e:
            emit(f"ME_FORKPAR skip prompt id=pair{i} reason={'laiath-timeout' if isinstance(e, ReqTimeout) else 'laiath-error'}")
            return 0, False, [(None, None), (None, None)]
    res = [None, None]
    t_ref = time.monotonic()

    def work(i):
        try:
            res[i] = post_sse(url, _pair_body(model, texts[i]), timeout, t_ref)
        except (ReqTimeout, ReqError) as e:
            res[i] = e

    ths = [threading.Thread(target=work, args=(i,)) for i in (0, 1)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    equal, wins = 0, []
    for i in (0, 1):
        if isinstance(res[i], tuple):
            equal += int(res[i][1] == solo[i])
            wins.append((res[i][2], res[i][3]))
        else:
            emit(f"ME_FORKPAR skip prompt id=pair{i} reason={'laiath-timeout' if isinstance(res[i], ReqTimeout) else 'laiath-error'}")
            wins.append((None, None))
    return equal, windows_overlap(wins[0], wins[1]), wins


def _x(v):
    return "na" if v is None else f"{v:.6g}"


def _k(v):
    return "none" if v is None else str(v)


def run_natural(fork_base, lai_base, model, prompts, bound, stops=(), timeout=REQ_TIMEOUT):
    """Natural arm on server 1: prints the tokens and natural lines; returns the rows."""
    rows = [one_prompt(pid, text, fork_base, lai_base, model, bound, timeout, stops) for pid, text in prompts]
    tok = sum(1 for r in rows if r["tokens_ok"])
    emit(f"ME_FORKPAR tokens_ok={tok}/{N_PROMPTS}")
    for r in rows:
        if r["skipped"]:
            continue
        emit(f"ME_FORKPAR natural id={r['id']} fork_stop={_k(r['fork_stop'])} laiath_stop={_k(r['laiath_stop'])} d={_k(r['d'])} "
             f"rows={r['rows']} fork_margin={_x(r['fork_margin'])} laiath_margin={_x(r['laiath_margin'])} kl={_x(r['kl'])} "
             f"stop_ok={int(r['stop_ok'])} ok={int(r['tokens_ok'] and r['kl_ok'] and not r['stop_clear'])}")
    mism = sum(1 for r in rows if not r["stop_ok"])
    clear = sum(1 for r in rows if r["stop_clear"])
    bad = sum(1 for r in rows if not r["kl_ok"])
    emit(f"ME_FORKPAR natural stop_mismatch={mism}/{N_PROMPTS} stop_clear={clear} kl_bad={bad}")
    emit(f"ME_FORKPAR natural stop_seen={_counts(rows, 'lai_seen', stops)}")
    return rows


def _counts(rows, key, ids):
    """`<id>:<n>,...` of the per-id counts in rows[key] summed over rows, ids sorted; `none` without ids."""
    if not ids:
        return "none"
    return ",".join(f"{i}:{sum(r[key].get(i, 0) for r in rows)}" for i in sorted(ids))


def _kmax(rows):
    return max([r["kl_pos_max"] for r in rows if r["kl_pos_max"] is not None] or [0.0])


def run_forced(fork_base, lai_base, model, prompts, bound, excluded, counted, timeout=REQ_TIMEOUT):
    """Forced arm and the concurrent pair on server 2: prints the forced and concurrent lines; returns
    (rows, equal, overlap)."""
    rows = [one_forced(pid, text, fork_base, lai_base, model, bound, timeout, excluded, counted) for pid, text in prompts]
    for r in rows:
        if r["skipped"]:
            continue
        emit(f"ME_FORKPAR forced id={r['id']} fork_len={r['fork_len']} laiath_len={r['laiath_len']} prefix={r['prefix']} "
             f"rows={r['rows']} kl_pos_max={_x(r['kl_pos_max'])} stop_in_top={r['stop_in_top']} "
             f"ok={int(r['len_ok'] and r['kl_ok'] and r['stop_in_top'] == 0)}")
    emit(f"ME_FORKPAR forced len_ok={sum(1 for r in rows if r['len_ok'])}/{N_PROMPTS} kl_bad={sum(1 for r in rows if not r['kl_ok'])} "
         f"kl_pos_max={_kmax(rows):.6g} rows_total={sum(r['rows'] for r in rows)}/{N_PROMPTS * N_TOKENS} "
         f"stop_in_top={sum(r['stop_in_top'] for r in rows)} stop_in_top_ids={_counts(rows, 'ids_in_top', counted)} "
         f"fork_stop_seen={_counts(rows, 'fork_seen', counted)}")
    equal, overlap, w = concurrent_pair(lai_base, model, [t for _, t in prompts], timeout)
    emit(f"ME_FORKPAR concurrent pairs=2 equal={equal}/2")
    f = lambda x: "none" if x is None else f"{x:.3f}"
    emit(f"ME_FORKPAR concurrent overlap={str(overlap).lower()} a={f(w[0][0])}-{f(w[0][1])} b={f(w[1][0])}-{f(w[1][1])}")
    return rows, equal, overlap


def finish(nat, forced, equal, overlap):
    """Print the verdict line; returns (verdict, reasons)."""
    verdict, reasons = decide(nat, forced, equal, overlap)
    kls = [r["kl"] for r in nat if r["kl"] is not None] + [r["kl_pos_max"] for r in forced if r["kl_pos_max"] is not None]
    tail = (f"kl_pos_max={max(kls or [0.0]):.6g} stop_mismatch={sum(1 for r in nat if not r['stop_ok'])}/{N_PROMPTS} "
            f"stop_clear={sum(1 for r in nat if r['stop_clear'])} forced_len_ok={sum(1 for r in forced if r['len_ok'])}/{N_PROMPTS} "
            f"forced_rows={sum(r['rows'] for r in forced)}/{N_PROMPTS * N_TOKENS} tokens_ok={sum(1 for r in nat if r['tokens_ok'])}/{N_PROMPTS} "
            f"concurrent_equal={equal}/2 overlap={str(overlap).lower()}")
    emit(f"ME_FORKPAR {verdict} " + (f"reasons={','.join(reasons)} " if reasons else "") + tail)
    return verdict, reasons


def emit_stopset(manifest_ids, fork_eog, probe="ok"):
    """Print the stopset line; (counted, excluded, fail) with fail = fork_probe_<kind> | stopset_empty | None."""
    counted, excluded = stopset(manifest_ids, fork_eog)
    emit(f"ME_FORKPAR stopset probe={probe} fork={_ids(fork_eog)} manifest={_ids(manifest_ids)} excluded={_ids(excluded)} "
         f"counted={_ids(counted)}")
    fail = None
    if probe != "ok":
        fail = "fork_probe_" + probe.split(":", 1)[0].replace("-", "_")
    elif not counted:
        fail = "stopset_empty"
    if fail:
        emit(f"ME_FORKPAR FAIL reason={fail.replace('_', '-')}")
    return counted, excluded, fail


def stopset_step(fork_base, manifest_ids, text, timeout):
    """The one stopset step of main and run_compare: probe the fork, print the line; (counted, excluded, fail)."""
    outcome, ids = probe_fork_eog(fork_base, text, timeout)
    return emit_stopset(manifest_ids, ids, outcome)


def run_compare(fork_base, nat_base, forced_base, model, prompts, bound, timeout=REQ_TIMEOUT, manifest_ids=()):
    """Both arms against already running servers (stubs and selftest); returns (verdict, reasons)."""
    counted, excluded, fail = stopset_step(fork_base, manifest_ids, prompts[0][1], timeout)
    if fail:
        return "FAIL", [fail]
    nat = run_natural(fork_base, nat_base, model, prompts, bound, manifest_ids, timeout)
    emit(f"ME_FORKPAR forced env {FORCE_ENV}={FORCE_VALUE}")
    forced, equal, overlap = run_forced(fork_base, forced_base, model, prompts, bound, excluded, counted, timeout)
    return finish(nat, forced, equal, overlap)


# ---------------------------------------------------------------- processes

def stop_proc(proc, grace=10.0):
    """terminate(), then kill() after `grace` s; no-op for None or an exited process."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def wait_fork_ready(base, proc, timeout):
    """True once GET /health is 200; False when the process exits or `timeout` s pass."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if proc.poll() is not None:
            return False
        try:
            with _open(urllib.request.Request(base + "/health", headers=_HEADERS), 5) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(1.0)
    return False


def unzip_oracle(zip_path, scratch):
    """Extract into a NEW empty dir <scratch>/run-<utc ts> (never reused, never inside the repo); returns the dir."""
    import zipfile
    base = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ")
    d = Path(scratch) / base
    n = 1
    while d.exists():
        n += 1
        d = Path(scratch) / f"{base}-{n}"
    d.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(d)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf")
    ap.add_argument("--oracle-zip")
    ap.add_argument("--prompts")
    ap.add_argument("--out")
    ap.add_argument("--n-tokens", type=int, default=N_TOKENS)
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--exe", default=str(me_client.REPO / "laiath" / "target" / "release" / "laiath-api.exe"))
    ap.add_argument("--manifest", default="",
                    help="model manifest (workloads/modelenable/manifests/*.json); server_args and stop_ids are taken from it when given")
    ap.add_argument("--max-ctx", type=int, help="LAIATH server --max-ctx (default: the server's own)")
    ap.add_argument("--pool-blocks", type=int, help="LAIATH server --pool-blocks (default: the server's own)")
    ap.add_argument("--scratch-root", default=str(SCRATCH))
    ap.add_argument("--ready-timeout", type=float, default=READY_TIMEOUT)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not (a.gguf and a.oracle_zip and a.prompts and a.out):
        ap.error("--gguf, --oracle-zip, --prompts and --out are required")
    if (a.n_tokens, a.top_k) != (N_TOKENS, TOP_K):
        emit(f"ME_FORKPAR note n_tokens={a.n_tokens} top_k={a.top_k} differ from the C-PAR constants; the verdict is measured at {N_TOKENS}/{TOP_K}")
    bound = float(me_metrics.load_thresholds()[THRESHOLD_KEY]["value"])
    emit(f"ME_FORKPAR threshold key={THRESHOLD_KEY} value={bound:g} source=PROXY")

    def not_run(why):
        emit(f"ME_FORKPAR NOT_RUN reason={why}")
        return 3

    if not Path(a.oracle_zip).is_file():
        return not_run("oracle-zip-missing")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fork = srv = None
    try:
        try:
            odir = unzip_oracle(a.oracle_zip, a.scratch_root)
        except Exception as e:  # BadZipFile, OSError
            return not_run(f"unzip-failed:{type(e).__name__}")
        exes = sorted(odir.rglob("llama-server.exe")) or sorted(odir.rglob("llama-server"))
        if not exes:
            return not_run("llama-server-not-in-zip")
        fport = me_client.free_port()
        fork_base = f"http://127.0.0.1:{fport}"
        flog = open(out / "fork-server.log", "w", encoding="utf-8")
        fork = subprocess.Popen([str(exes[0]), "-m", str(Path(a.gguf).resolve()), "--host", "127.0.0.1", "--port", str(fport),
                                 "-c", "4096"], cwd=str(exes[0].parent), stdout=flog, stderr=subprocess.STDOUT)
        if not wait_fork_ready(fork_base, fork, a.ready_timeout):
            return not_run("fork-not-ready")
        flog.flush()
        prompts = load_prompts(a.prompts)
        manifest_ids = load_manifest_stops(a.manifest)
        counted, excluded, fail = stopset_step(fork_base, manifest_ids, prompts[0][1], REQ_TIMEOUT)
        if fail:
            return 1
        extra = []
        mp = Path(a.manifest)
        if mp.is_file():
            extra = [str(x) for x in json.loads(mp.read_text(encoding="utf-8")).get("server_args", [])]
        if "--max-concurrent" not in extra:
            extra += ["--max-concurrent", "2"]
        if a.max_ctx and "--max-ctx" not in extra:
            extra += ["--max-ctx", str(a.max_ctx)]
        if a.pool_blocks and "--pool-blocks" not in extra:
            extra += ["--pool-blocks", str(a.pool_blocks)]
        # natural arm: server 1, default config
        srv = me_client.Server(a.exe, a.gguf, extra, me_client.strip_env(os.environ), out / "laiath")
        srv.start()
        if not srv.wait_ready():
            emit("ME_FORKPAR FAIL reason=laiath-not-ready")
            return 1
        nat = run_natural(fork_base, srv.base, me_client.MODEL, prompts, bound, manifest_ids)
        srv.stop()
        # forced arm and concurrent pair: server 2, same argv, env override added after strip_env
        env2 = dict(me_client.strip_env(os.environ), **{FORCE_ENV: FORCE_VALUE})
        srv = me_client.Server(a.exe, a.gguf, extra, env2, out / "laiath-forced")
        srv.start()
        if not srv.wait_ready():
            emit("ME_FORKPAR FAIL reason=laiath-not-ready")
            return 1
        emit(f"ME_FORKPAR forced env {FORCE_ENV}={FORCE_VALUE}")
        forced, equal, overlap = run_forced(fork_base, srv.base, me_client.MODEL, prompts, bound, excluded, counted)
        verdict, _ = finish(nat, forced, equal, overlap)
        return 0 if verdict == "PASS" else 1
    finally:
        stop_proc(fork)
        if srv is not None and srv.proc is not None:
            srv.stop()


# ---------------------------------------------------------------- in-process stubs (selftest and tests)

STUB_EOG = 997  # id of the stub fork's EOG entry


def stub_ids(text, n):
    s = sum(ord(c) for c in text)
    return [(s + 7 * i) % 997 for i in range(n)]


def stub_top(ids, i):
    """Same top-20 table on both stubs: chosen id first."""
    return [(ids[i], -0.1)] + [((ids[i] + k) % 997, -2.0 - 0.3 * k) for k in range(1, TOP_K)]


def _lines_handler(cfg, kind):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send({"status": "ok"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if not isinstance(body, dict):
                body = {}
            if isinstance(cfg.get("calls"), list):
                cfg["calls"].append(self.path)
            if cfg.get("hang"):
                time.sleep(cfg["hang"])
                return
            if kind == "fork":
                first_completion = self.path == "/completion" and not cfg.get("_probe_seen")
                if self.path == "/completion":
                    cfg["_probe_seen"] = True
                if cfg.get("hang_after_probe") and not first_completion and cfg.get("_probe_seen"):
                    time.sleep(cfg["hang_after_probe"])
                    return
                if self.path == "/tokenize":
                    n = len(body["content"].split()) + cfg.get("tok_delta", 0)
                    return self._send({"tokens": list(range(n))})
                if first_completion and cfg.get("probe_status"):
                    return self._send({}, cfg["probe_status"])
                ids = stub_ids(body["prompt"], body["n_predict"])
                eos_at = cfg.get("eos_at")
                stopped = eos_at is not None and not body.get("ignore_eos")
                n = eos_at + 1 if (stopped and eos_at is not None) else len(ids)
                resp = {"content": "", "stop_type": "eos" if stopped else "limit", "completion_probabilities": [
                    {"id": STUB_EOG if stopped and i == eos_at else ids[i], "token": "x", "logprob": -0.1,
                     "top_logprobs": [{"id": t, "token": "x", "logprob": lp} for t, lp in stub_top(ids, i)]}
                    for i in range(n)]}
                if not cfg.get("no_settings"):
                    resp["generation_settings"] = {"logit_bias": [{"token": t, "bias": None} for t in cfg.get("eog", [STUB_EOG])]
                                                   if body.get("ignore_eos") else []}
                return self._send(resp)
            if body.get("stream"):
                ids = stub_ids(body["prompt"], min(body["max_tokens"], cfg.get("stream_n", 24)))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for t in ids:
                    self.wfile.write(("data: " + json.dumps({"choices": [{"index": 0, "text": f"t{t} "}]}) + "\n\n").encode())
                    self.wfile.flush()
                    time.sleep(cfg.get("stream_delay", 0.03))
                self.wfile.write(b"data: [DONE]\n\n")
                return
            ids = stub_ids(body["prompt"], body["max_tokens"])
            stop_at = cfg.get("stop_at")
            fin = "length"
            if stop_at is not None and not cfg.get("forced"):
                ids, fin = ids[:stop_at], "stop"
            lp = {"tokens": [f"token_id:{t}" for t in ids], "token_logprobs": [-0.1] * len(ids),
                  "top_logprobs": [{f"token_id:{t}": v for t, v in stub_top(ids, i)} for i in range(len(ids))],
                  "text_offset": list(range(len(ids)))}
            self._send({"choices": [{"index": 0, "text": "", "logprobs": lp, "finish_reason": fin}],
                        "usage": {"prompt_tokens": len(body["prompt"].split()) + cfg.get("lai_delta", 0)}})
    return H


def start_stub(kind, cfg=None):
    """(httpd, base): a ThreadingHTTPServer on a free port in a daemon thread; shut down with httpd.shutdown()."""
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _lines_handler(cfg if cfg is not None else {}, kind))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


STUB_PROMPTS = [(f"s{i}", " ".join(f"w{i}{j}" for j in range(3 + i))) for i in range(N_PROMPTS)]


def selftest():
    bound = float(me_metrics.load_thresholds()[THRESHOLD_KEY]["value"])
    fh, fb = start_stub("fork")
    lh, lb = start_stub("laiath")
    gh, gb = start_stub("laiath", {"forced": True})
    try:
        verdict, reasons = run_compare(fb, lb, gb, "stub", STUB_PROMPTS, bound, timeout=10, manifest_ids=(STUB_EOG,))
    finally:
        fh.shutdown()
        lh.shutdown()
        gh.shutdown()
    if verdict != "PASS":
        emit(f"ME_FORKPAR SELFTEST FAIL reasons={reasons}")
        return 1
    emit("ME_FORKPAR SELFTEST PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
