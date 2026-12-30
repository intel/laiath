#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tier 2b: engine self-consistency (2b1) and engine vs BF16 HF reference (2b2), full-vocabulary KL; reference sequences.

Every row is read by a prefix prefill: the engine's C-LOGITS writer dumps the last prefill row, so row k (the
distribution over token k+1) is the raw prefill of the text of ids[:k+1]. A prefix whose engine prompt ids differ from
ids[:k+1] (retokenization drift) is skipped and counted; `usable_ok` fails a sequence with too few usable positions.
--tier refseq: engine-generated reference sequences (greedy raw decode of the rendered prompt) -> the manifest `refseq`.
--tier 2b1: per prompt tagged `2b`, server 1 (one prefill chunk) decodes greedily (a) and prefix-prefills the sampled
positions (b); server 2 (`--chunk`) prefix-prefills the same positions (c). Pairs a-b, a-c, b-c are compared.
`--selfref` then runs the 2b2 compare code with the path-b rows as both reference and candidate (KL 0, top-1 1.0).
--vision (2b1 on image prompts): no prefix loop; per prompt one greedy chat request per server, decode rows over an
unchunked (s1) vs a chunked (s2) prefill of the same prompt ids, scored up to the first greedy divergence (pair a-cd);
a near-tie divergence ends that prompt's comparison; each prompt's pre-divergence rows meet the kl_mean bound; the run is
INCONCLUSIVE (exit 75) only with a clean pair and too few rows over all image prompts or more than one short prompt
(plan.md §29, §30).
--tier 2b2: prefix-prefills the sampled positions of each refseq sequence; one `me_hf_ref.py logits` call returns the
BF16 HF rows for the same ids. Gate: KL mean, KL p99 and the Wilson lower bound of top-1 agreement against
`thresholds.json`; per-layer cosine/NMSE and dp stats are recorded, never a verdict.
Lines: `ME_2B1 ...` / `ME_2B2 ...` / `ME_REFSEQ ...`, last line `ME_2B1|ME_2B2|ME_REFSEQ PASS|FAIL|NOT_RUN`.
Reports: <out>/me_2b1.json, me_2b2.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import longctx_needle  # noqa: E402
import me_2c_e2e  # noqa: E402  (image content part + fixture table helpers shared with the 2c driver)
import me_client  # noqa: E402
import me_metrics  # noqa: E402
import me_report  # noqa: E402

HERE = Path(__file__).resolve().parent
SELFREF_KL = 1e-6
PAIRS = (("a-b", "2b1.kl_mean.decode_pair"), ("a-c", "2b1.kl_mean.decode_pair"), ("b-c", "2b1.kl_mean.prefill_pair"))
VISION_PAIRS = (("a-cd", "2b1.kl_mean.prefill_pair"),)  # --vision: decode rows of the unchunked (a) vs the chunked (c) prefill
# PROXY (a design-time proxy): top1 - top2 log-prob margin under which a greedy divergence is a near-tie; value and meaning
# from docs/features/model-forward-contract.md:153-154 (section 5.6 argmax near-tie margin), borrowed for inkling2.
# A near-tie divergence ends that prompt's comparison; each prompt's pre-divergence rows meet the kl_mean bound; the run is
# INCONCLUSIVE only with a clean pair and too few rows over all image prompts or more than one short prompt (plan.md §29, §30).
NEAR_TIE_MARGIN = 3.5
DRIVER_INCONCLUSIVE_EXIT = 75  # validation_status.py DRIVER_INCONCLUSIVE_EXIT
CONFIDENT_P1 = 0.9  # confident stratum: max(p1_ref, p1_cand) >= this (plan.md §34.3 section 1)
SHAPE_DELTA_FLOOR = 0.005  # PROXY, plan.md §34.3 section 6: floor of the shape-arm delta bound
R2R_ENV = "LAIATH_PREFILL_ONEDNN_DETERMINISTIC"
SLIDING_WINDOW = 2048  # muse_glimmer sliding window: rows at positions >= this are the NoPE global layers' region, judged separately from the in-window rows
REGION_MIN_POSITIONS = 8
TOP1_ALPHA = 0.01  # false-fail rate of a correct engine at agreement p0, per gate, under independent rows (plan contract)


def scoped_key(rows, key, model, chunk=None):
    """First key present in `rows` of `<tier>.<model>.c<chunk>.<suffix>` (chunk given), `<tier>.<model>.<suffix>`, `key`
    (exact lookups, no partial match, no fall-through to another model); None when none is present."""
    tier, _, suffix = key.partition(".")
    cands = ([f"{tier}.{model}.c{chunk}.{suffix}"] if chunk is not None else []) + [f"{tier}.{model}.{suffix}", key]
    return next((k for k in cands if k in rows), None)


def resolve_2b1_bounds(rows, model, chunk, vision=False):
    """{"kl_max", "kl_max_confident" (None without a scoped row), "a-b", "a-c", "b-c"}: the threshold keys of one 2b1 run;
    `vision` adds the VISION_PAIRS keys ("a-cd").
    A resolved row whose value is not a number (`VALUE PENDING`) is an error: the run fails closed."""
    out = {"kl_max": scoped_key(rows, "2b1.kl_max", model, chunk),
           "kl_max_confident": scoped_key(rows, "2b1.kl_max_confident", model, chunk)}
    out.update({pair: scoped_key(rows, key, model, chunk) for pair, key in PAIRS + (VISION_PAIRS if vision else ())})
    for name, k in out.items():
        if k is None and name != "kl_max_confident":
            raise ValueError(f"no 2b1 threshold row for {name} (model {model}, chunk {chunk})")
        if k is not None and (isinstance(rows[k]["value"], bool) or not isinstance(rows[k]["value"], (int, float))):
            raise ValueError(f"threshold row {k} has a non-numeric value {rows[k]['value']!r}")
    return out


def resolve_2b1_trim(rows, model, chunk):
    """(key, k): the `2b1.trim_rows` row of one 2b1 run and its value (rows dropped per pair); (None, 0) without a row.
    A value that is not a non-negative int is an error: the run fails closed."""
    key = scoped_key(rows, "2b1.trim_rows", model, chunk)
    if key is None:
        return None, 0
    v = rows[key]["value"]
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f"threshold row {key} has a value {v!r} that is not a non-negative integer")
    return key, v


def drop_top_rows(ref_seqs, cand_seqs, k):
    """(ref2, cand2, cut): the k rows of largest KL(ref || cand) over the positions both sides hold removed from both sides
    (ties: first in `compare` order); `cut` = [(seq_index, pos, kl)] by kl descending. Inputs are not mutated; k = 0 returns
    them as given and []."""
    if k <= 0:
        return ref_seqs, cand_seqs, []
    locs = [(i, pos, float(me_metrics.kl(r[pos], c[pos])))
            for i, (r, c) in enumerate(zip(ref_seqs, cand_seqs)) for pos in sorted(set(r) & set(c))]
    cut = sorted(locs, key=lambda t: -t[2])[:k]  # sorted is stable: ties keep the compare order
    drop = {(i, pos) for i, pos, _ in cut}
    ref2 = [{p: v for p, v in r.items() if (i, p) not in drop} for i, r in enumerate(ref_seqs)]
    cand2 = [{p: v for p, v in c.items() if (i, p) not in drop} for i, c in enumerate(cand_seqs)]
    return ref2, cand2, cut


def confident_max(ref_seqs, cand_seqs, p1_min=CONFIDENT_P1):
    """(max KL(ref || cand) over the confident stratum, n rows in it) over the positions both sides hold; a row is in the
    stratum when max(p1(ref row), p1(cand row)) >= p1_min (p1 = largest softmax probability); (0.0, 0) when empty."""
    best, n = 0.0, 0
    for r, c in zip(ref_seqs, cand_seqs):
        for pos in sorted(set(r) & set(c)):
            p1 = max(float(np.exp(me_metrics.log_softmax(r[pos])).max()), float(np.exp(me_metrics.log_softmax(c[pos])).max()))
            if p1 >= p1_min:
                n += 1
                best = max(best, float(me_metrics.kl(r[pos], c[pos])))
    return best, n


def aggregate_reps(stats):
    """Gated values of one pair over its per-rep stats (dicts of compare + confident_max fields): the median over reps of
    kl_mean, kl_max, kl_max_confident and top1, the minimum n_confident; `worst` / `worst_rep` come from the rep whose
    kl_max is the median (the closest one for an even count)."""
    if not stats or not stats[0].get("positions"):
        return {"positions": 0, "missing": stats[0].get("missing", []) if stats else []}
    med = {k: statistics.median(s[k] for s in stats) for k in ("kl_mean", "kl_max", "kl_max_confident", "top1")}
    rep = min(range(len(stats)), key=lambda i: abs(stats[i]["kl_max"] - med["kl_max"]))
    return {"positions": stats[0]["positions"], "missing": [m for s in stats for m in s["missing"]], **med,
            "n_confident": min(s["n_confident"] for s in stats), "worst": stats[rep]["worst"], "worst_rep": rep,
            "reps": len(stats)}


def pair_check(agg, bound, kl_max_bound, conf_bound=None):
    """(ok, reason) of one pair: positions > 0, no missing, kl_mean <= bound, kl_max <= kl_max_bound and, when
    `conf_bound` is given, n_confident >= 1 and kl_max_confident <= conf_bound (all on the aggregated values)."""
    if agg["positions"] <= 0:
        return False, "no positions"
    if agg["missing"]:
        return False, f"rows held by one side only (first {agg['missing'][0]})"
    why = []
    if not agg["kl_mean"] <= bound:
        why.append(f"kl_mean {agg['kl_mean']:.6g} over bound {bound:g}")
    if not agg["kl_max"] <= kl_max_bound:
        why.append(f"kl_max {agg['kl_max']:.6g} over kl_max bound {kl_max_bound:g} (rep {agg.get('worst_rep', 0)} holds the median)")
    if conf_bound is not None:
        if agg["n_confident"] < 1:
            why.append("n_confident 0 (no confident row)")
        elif not agg["kl_max_confident"] <= conf_bound:
            why.append(f"kl_max_confident {agg['kl_max_confident']:.6g} over bound {conf_bound:g}")
    return not why, "; ".join(why)


def r2r_identity(reps):
    """(rows, identical, ok, first): `reps` = list of {key: row array}; rows = keys in any rep, identical = keys present
    in every rep whose rows are bit-equal (np.array_equal) to rep 0; ok = rows > 0 and identical == rows; first = the
    first differing key or None."""
    keys = sorted({k for r in reps for k in r}, key=repr)
    first, same = None, 0
    for k in keys:
        if all(k in r for r in reps) and all(np.array_equal(reps[0][k], r[k]) for r in reps[1:]):
            same += 1
        elif first is None:
            first = k
    return len(keys), same, bool(keys) and same == len(keys), first


def common_positions(*seqs):
    """The sequence lists restricted per sequence to the positions present in all of them."""
    out = [[] for _ in seqs]
    for rows in zip(*seqs):
        pos = set.intersection(*(set(r) for r in rows))
        for o, r in zip(out, rows):
            o.append({p: r[p] for p in pos})
    return out


def _top1_gate(k, n, p0, lo95_bound):
    """(ok, k_min): with `p0` (the expected top-1 agreement) the binomial lower tail P(X <= k) at n rows must be at least
    TOP1_ALPHA, and k_min is the smallest passing k; with p0 None the Wilson test wilson_lo95(k, n) >= lo95_bound."""
    if p0 is None:
        ok = me_metrics.wilson_lo95(k, n) >= lo95_bound
        k_min = next((i for i in range(n + 1) if me_metrics.wilson_lo95(i, n) >= lo95_bound), n + 1)
        return ok, k_min
    tail, k_min, ok = 0.0, n + 1, False
    for i in range(n + 1):
        tail += math.comb(n, i) * p0 ** i * (1 - p0) ** (n - i)
        if tail >= TOP1_ALPHA:
            k_min = i
            break
    return k >= k_min, k_min


def top1_gate(k, n, rows, qk):
    """(ok, k_min) of the top-1 agreement gate for the 2b2 row set of `qk`: binomial lower tail against
    `2b2.<qk>.top1_expected` when that row exists, else the Wilson test against `2b2.<qk>.top1_lo95`."""
    row = rows.get(f"2b2.{qk}.top1_expected")
    return _top1_gate(k, n, None if row is None else row["value"], rows[f"2b2.{qk}.top1_lo95"]["value"])


def shape_check(ref, dflt, shape, frac, bounds):
    """2b2 shape arm (plan.md §34.3 section 6): `bounds` = {"kl_mean", "kl_p99", "top1_lo95"} of the 2b2 row set. Restricts
    ref, default and shape rows to the common positions; returns the shape stats plus kl_default, delta, delta_bound,
    arms_kl, ratio (diagnostic) and ok / reasons."""
    ref, dflt, shape = common_positions(ref, dflt, shape)
    s = compare(ref, shape)
    if not s["positions"]:
        return {"positions": 0, "ok": False, "reasons": ["0 common positions"]}
    kl_default = compare(ref, dflt)["kl_mean"]
    delta = abs(s["kl_mean"] - kl_default)
    delta_bound = max(frac * kl_default, SHAPE_DELTA_FLOOR)
    arms_kl = compare(dflt, shape)["kl_mean"]
    ratio = delta / arms_kl if arms_kl else float("inf")
    reasons = []
    top1_ok, k_min = _top1_gate(s["k"], s["positions"], bounds.get("top1_expected"), bounds["top1_lo95"])
    if not s["kl_mean"] <= bounds["kl_mean"]:
        reasons.append(f"shape kl_mean {s['kl_mean']:.6g} over bound {bounds['kl_mean']:g}")
    if not s["kl_p99"] <= bounds["kl_p99"]:
        reasons.append(f"shape kl_p99 {s['kl_p99']:.6g} over bound {bounds['kl_p99']:g}")
    if not top1_ok:
        if bounds.get("top1_expected") is None:
            reasons.append(f"shape top1_lo95 {s['top1_lo95']:.6f} under bound {bounds['top1_lo95']:g}")
        else:
            reasons.append(f"shape top1 k={s['k']} of n={s['positions']} under k_min={k_min} (p0={bounds['top1_expected']:g})")
    if not delta <= delta_bound:
        reasons.append(f"|kl_shape - kl_default| {delta:.6g} over delta_bound {delta_bound:.6g}")
    return {"positions": s["positions"], "kl_mean": s["kl_mean"], "kl_p99": s["kl_p99"], "top1_lo95": s["top1_lo95"],
            "top1": s["top1"], "k": s["k"], "k_min": k_min, "kl_default": kl_default, "delta": delta, "delta_bound": delta_bound, "arms_kl": arms_kl, "ratio": ratio,
            "ok": not reasons, "reasons": reasons}


def _byte_of():
    """Inverse of the byte-level BPE byte-to-unicode table."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class Detok:
    """Token ids to text with the GGUF vocabulary (byte-level BPE; control tokens are written literally)."""

    NORMAL, BYTE = 1, 6

    def __init__(self, gguf_path):
        # header-only stdlib reader: the `gguf` package rejects ggml types it does not know (e.g. 143 PTQ1_0)
        import me_manifest  # lazy: only the real-GGUF path needs it
        meta, _ = me_manifest.read_gguf(gguf_path)
        self.tokens = list(meta["tokenizer.ggml.tokens"])
        self.types = [int(t) for t in meta["tokenizer.ggml.token_type"]]
        self.byte_of = _byte_of()

    def decode(self, ids):
        out = bytearray()
        for i in ids:
            s = self.tokens[i]
            if self.types[i] == self.NORMAL:
                for c in s:
                    out += bytes([self.byte_of[c]]) if c in self.byte_of else c.encode("utf-8")
            elif self.types[i] == self.BYTE and re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", s):
                out.append(int(s[3:5], 16))
            else:
                out += s.encode("utf-8")
        return out.decode("utf-8", "replace")


def failure(prompt_id, reason, position=None, layer=None):
    return {"prompt_id": prompt_id, "position": position, "layer": layer, "reason": reason}


def thresholds_used(tier, rows, keys):
    """Print each threshold with its source; return the C-REPORT entries."""
    used = []
    for k in keys:
        print(f"ME_{tier.upper()} threshold key={k} value={rows[k]['value']} source={rows[k]['source']}", flush=True)
        used.append(me_metrics.report_row(rows[k]))
    return used


def mtp_counts(lines):
    """Sum drafted/accepted over the `[q4m_mtp] done rounds=R drafted=D accepted=A ...` server log lines."""
    d = n = 0
    for l in lines:
        m = re.search(r"\[q4m_mtp\] done\b.*?\bdrafted=(\d+)\s+accepted=(\d+)", l)
        if m:
            d += int(m.group(1))
            n += int(m.group(2))
    return d, n


def start_server(a, manifest, out, tag, dumps, chunk=None):
    allow = [n for x in a.env_allow for n in x.split(",") if n]
    env = me_client.strip_env(os.environ, allow)
    env.update(LAIATH_FORCE_DISABLE_RADIX="1", **{k: str(v) for k, v in dumps.items()})
    if "LAIATH_DUMP_LOGITS" in dumps:
        # The server truncates the index only at its first row (logits_dump.rs File::create, lazy), so a
        # file left by an earlier run would make the first pre-request line count (n_lines) stale.
        for stale in ("logits.jsonl", "logits.bin"):
            (Path(dumps["LAIATH_DUMP_LOGITS"]) / stale).unlink(missing_ok=True)
    argv = list(manifest["server_args"]) + ["--max-ctx", a.max_ctx or manifest["max_ctx"]]
    # A dspark draft in LAIATH_ME_EXTRA_ARGV (C-ARGV) keeps the refseq server on spec. Every other server (2b-1 / 2b-2
    # legs) gets --no-dspark (it wins over --dspark-draft; --no-mtp does not unload a DSpark draft): the spec route
    # writes ids-only C-LOGITS lines, and these legs read the logits rows only the AR route writes.
    dspark = "--dspark-draft" in shlex.split(os.environ.get("LAIATH_ME_EXTRA_ARGV", ""))
    spec_refseq = tag == "refseq" and dspark
    if "--no-mtp" not in argv and not (getattr(a, "mtp", False) and tag == "s1") and not spec_refseq:
        argv.append("--no-mtp")
    if dspark and tag != "refseq" and "--no-dspark" not in argv:
        argv.append("--no-dspark")
    # A DFlash2 draft writes no C-LOGITS line on its spec route either; these legs keep it loaded and send every
    # request with `engine.disable_mtp` (post), so it takes the AR route (`MG-SPEC-ROUTE ... reason=disable_mtp`).
    dflash2 = "--dflash2-draft" in shlex.split(os.environ.get("LAIATH_ME_EXTRA_ARGV", ""))
    if a.pool_blocks:
        argv += ["--pool-blocks", a.pool_blocks]
    if getattr(a, "mmproj", None):
        argv += ["--mmproj", a.mmproj]
    if chunk:
        argv += ["--prefill-chunk-size", chunk]
    srv = me_client.Server(a.exe, a.gguf, argv, env, Path(out) / tag)
    srv.bos_id = manifest.get("bos_id")
    for name in dict.fromkeys(allow):  # value read from srv.env, the env Popen gets (me_client.py:191, :200)
        print(f"ME_ENV server={tag} {name}={srv.env.get(name, 'unset')}", flush=True)
    srv.start()
    if dflash2 and tag != "refseq":
        AR_BASES.add(srv.base)
    return srv


AR_BASES = set()  # base URLs of the servers whose requests carry engine.disable_mtp (DFlash2 draft, start_server)


def s1_chunk(a, manifest):
    """2b-1 s1 --prefill-chunk-size: None (engine arch default) under --s1-arch-chunk, else the max context."""
    return None if getattr(a, "s1_arch_chunk", False) else a.max_ctx or manifest["max_ctx"]


def post(base, path, body):
    if base in AR_BASES:
        body = {**body, "extras": {**(body.get("extras") or {}), "engine.disable_mtp": "1"}}
    status, resp = me_client.http_json(base + path, body)
    if status != 200 or not isinstance(resp, dict) or not resp.get("choices"):
        raise RuntimeError(f"HTTP {status}: {str(resp)[:300]}")
    return resp["choices"][0]


def raw_prefill(base, text, max_tokens=1):
    """Generated text of a raw `/v1/completions` request: the prompt is tokenized as is, no chat template."""
    return post(base, "/v1/completions", {"model": me_client.MODEL, "prompt": text, "raw_prompt": True,
                                          "max_tokens": max_tokens, "temperature": 0}).get("text") or ""


def chat_text(base, messages, max_tokens):
    """Generated text of a greedy chat request (the image prompts: the template and the image rows are the server's)."""
    ch = post(base, "/v1/chat/completions", me_client.chat_body(messages, temperature=0, max_tokens=max_tokens))
    return (ch.get("message") or {}).get("content") or ""


def vision_prompts(fixtures_dir):
    """[{id, messages}]: one image user message per fixture (image part first, then the fixture prompt)."""
    return [{"id": f["name"], "messages": [me_2c_e2e.image_message(f, f["prompt"])]} for f in me_2c_e2e.load_fixtures(fixtures_dir)]


def image_span(ids):
    """(start, end, count) of the image rows in a prompt: first index of the image token id, one past the last, count;
    None when the prompt carries none."""
    at = [i for i, t in enumerate(ids) if t == me_2c_e2e.IMAGE_TOKEN_ID]
    return (at[0], at[-1] + 1, len(at)) if at else None


def crossing_boundary(span, chunk):
    """First chunk boundary (a multiple of `chunk`) strictly inside the image rows [s, e), else None."""
    s, e = span[0], span[1]
    b = (s // chunk + 1) * chunk
    return b if b < e else None


def pick_crossing(spans, chunk):
    """Prompt id whose image rows hold a chunk boundary: of the crossing prompts, the middle one by image-row count
    (the median fixture), so the pick does not depend on fixture order. None when no span crosses."""
    ok = sorted(((sp[2], pid) for pid, sp in spans.items() if sp and crossing_boundary(sp, chunk) is not None))
    return ok[len(ok) // 2][1] if ok else None


def n_lines(dir_):
    return len(me_metrics.read_jsonl(Path(dir_) / "logits.jsonl"))


BG_FILLER_RE = re.compile(r"Filler \d+: write a short story about a lighthouse keeper\.")  # me_client._bg_filler text
_FILLER = {}  # tuple(ids) -> True when the ids are a C-BGLOAD filler render (each distinct render decoded once)


def is_filler(ids, detok):
    key = tuple(ids)
    if key not in _FILLER:
        _FILLER[key] = bool(BG_FILLER_RE.search(detok.decode(ids)))
    return _FILLER[key]


def read_ids(path, detok=None):
    """Prompt ids of a LAIATH_DUMP_PROMPT_IDS file in write order. With `detok`, C-BGLOAD filler rows are dropped: the
    LAIATH_ME_BG_LOAD fillers (me_client._bg_filler) write their prompts into the same file between this driver's
    rows, so a positional read without the filter picks filler rows (V07c 20261218T180156Z)."""
    rows = [r["ids"] for r in me_metrics.read_jsonl(path)]
    return rows if detok is None else [r for r in rows if not is_filler(r, detok)]


def own_seq(rows, n0, first_pos, detok=None, text=None):
    """C-BGLOAD: absolute indices into `rows` (me_metrics.read_logits) of the one request that started after line
    `n0`: lines grouped by `seq` (the engine request id), kept are seqs whose first line after `n0` is a prefill line
    at `first_pos`. A filler running before `n0` starts with a decode line; one started after `n0` has its prefill at
    its own prompt length. Two such seqs (equal prompt length) are told apart by `text`, the response text this
    request got; still not one raises RuntimeError, never a guess."""
    seqs = {}
    for i in range(n0, len(rows)):
        seqs.setdefault(rows[i][0].get("seq"), []).append(i)
    cands = [ix for ix in seqs.values() if rows[ix[0]][0]["phase"] == "prefill" and rows[ix[0]][0]["pos"] == first_pos]
    if len(cands) > 1 and detok is not None and text:
        cands = [ix for ix in cands if detok.decode([rows[i][0]["chosen"] for i in ix
                                                     if rows[i][0].get("chosen") is not None]).startswith(text)]
    if len(cands) != 1:
        raise RuntimeError(f"cannot attribute C-LOGITS lines to this request ({len(cands)} seqs start with a prefill "
                           f"line at pos {first_pos})")
    return cands[0]


def new_rows(dir_, n0):
    """[(index line, row copy or None)] of the C-LOGITS lines written after the first `n0`."""
    return [(l, None if r is None else np.array(r)) for l, r in me_metrics.read_logits(dir_)[n0:]]


def sample_positions(n_prompt, n_total, n):
    """`n` evenly spaced row indices over [n_prompt - 1, n_total - 1], both ends included, deduplicated, sorted
    (row k predicts token k+1)."""
    a, b = n_prompt - 1, n_total - 1
    if n <= 1 or b <= a:
        return [b]
    return sorted({round(a + i * (b - a) / (n - 1)) for i in range(n)})


CANON_FRAC_MIN = 0.5  # same ratio as the usable_ok floor (ceil(requested / 2))


def canon_region(n_prompt, n_ids, m):
    """Rows n_prompt-1 .. min(n_ids-2, m): the sampled region of a prompt whose canonical prefix has m ids."""
    return min(n_ids - 2, m) - n_prompt + 2


def region_guard(region, cont, positions):
    """(ok, reason): the region must hold min(positions, continuation rows) rows."""
    if region < min(positions, cont):
        return False, f"canonical coverage: region {region} rows < min(--positions {positions}, continuation {cont})"
    return True, ""


def usable_ok(requested, usable, drifted=0):
    """(ok, reason): a sequence needs at least max(4, ceil(requested / 2)) usable positions."""
    if usable < max(4, math.ceil(requested / 2)):
        return False, f"usable positions {usable} of {requested} (drifted {drifted})"
    return True, ""


def bos_prepend(srv, ids_file, ids, detok):
    """True when the engine prepends BOS to a raw prompt and ids starts with BOS (probed once, cached on `srv`)."""
    bos = getattr(srv, "bos_id", None)
    prepend = False
    if bos is not None and len(ids) > 1 and ids[0] == bos:
        prepend = getattr(srv, "bos_prepends", None)
        if prepend is None:
            n = len(read_ids(ids_file, detok))
            raw_prefill(srv.base, detok.decode(ids[1:2]))
            prepend = srv.bos_prepends = read_ids(ids_file, detok)[n] == ids[:2]
    return prepend


def canonical_len(srv, dump, ids, detok):
    """(m, retok): the engine prompt ids of one raw prefill of the text of all of `ids`, and the length of their common
    prefix with `ids` (the part of the greedy sequence that re-tokenizes to the same ids)."""
    ids_file = dump[1]
    prepend = bos_prepend(srv, ids_file, ids, detok)
    n = len(read_ids(ids_file, detok))
    try:
        raw_prefill(srv.base, detok.decode(ids[1:] if prepend else ids))
    except RuntimeError as e:
        raise RuntimeError(f"canonical probe: {e}") from e
    retok = read_ids(ids_file, detok)[n]
    m = 0
    while m < min(len(retok), len(ids)) and retok[m] == ids[m]:
        m += 1
    return m, retok


def prefix_rows(srv, dump, ids, positions, detok):
    """({k: row}, [drifted k]): the C-LOGITS row of the raw prefill of the text of ids[:k+1] for each k in `positions`.
    `dump` = (logits dir, prompt-ids file). A prefix whose engine prompt ids differ from ids[:k+1] is drifted and
    skipped; a request error or a wrong C-LOGITS line set raises RuntimeError naming k."""
    logits_dir, ids_file = dump
    prepend = bos_prepend(srv, ids_file, ids, detok)
    rows, drifted = {}, []
    for k in positions:
        if prepend and k == 0:
            drifted.append(k)
            continue
        text = detok.decode(ids[1:k + 1] if prepend else ids[:k + 1])
        n_ids, n0 = len(read_ids(ids_file, detok)), n_lines(logits_dir)
        try:
            gen = raw_prefill(srv.base, text)
        except RuntimeError as e:
            raise RuntimeError(f"position {k}: {e}") from e
        if read_ids(ids_file, detok)[n_ids:][:1] != [ids[:k + 1]]:
            drifted.append(k)
            continue
        rows_all = me_metrics.read_logits(logits_dir)  # memmap views; only the own prefill row is copied
        try:
            own = own_seq(rows_all, n0, k, detok, gen)
        except RuntimeError as e:
            raise RuntimeError(f"position {k}: {e}") from e
        lines = [(rows_all[i][0], None if rows_all[i][1] is None else np.array(rows_all[i][1]))
                 for i in own if rows_all[i][0]["phase"] == "prefill"]
        del rows_all
        if len(lines) != 1 or lines[0][0]["pos"] != k or lines[0][1] is None:
            raise RuntimeError(f"position {k}: expected one prefill C-LOGITS line with pos {k} and a logits row, got "
                               f"{[(l['pos'], 'row' if r is not None else 'ids-only') for l, r in lines]}")
        rows[k] = lines[0][1]
    return rows, drifted


def compare(ref_seqs, cand_seqs):
    """Stats over the positions both sides hold, per sequence ({pos: row} lists): KL(ref || cand) mean, max and p99, top-1
    agreement with its Wilson lower bound, dp stats; `worst` is the (sequence, position) of the max KL; `missing` names
    (sequence, first position held by one side only)."""
    kls, locs, agree, ref_rows, cand_rows, missing = [], [], [], [], [], []
    for i, (r, c) in enumerate(zip(ref_seqs, cand_seqs)):
        odd = sorted(set(r) ^ set(c))
        if odd:
            missing.append((i, odd[0]))
        for pos in sorted(set(r) & set(c)):
            kls.append(float(me_metrics.kl(r[pos], c[pos])))
            locs.append((i, pos))
            agree.append(int(np.argmax(r[pos])) == int(np.argmax(c[pos])))
            ref_rows.append(r[pos])
            cand_rows.append(c[pos])
    n, k = len(kls), sum(agree)
    if not n:
        return {"positions": 0, "missing": missing}
    return {"positions": n, "kl_mean": float(np.mean(kls)), "kl_max": float(np.max(kls)), "kl_p99": me_metrics.p99(kls), "top1": k / n, "k": k,
            "top1_lo95": me_metrics.wilson_lo95(k, n), "dp": me_metrics.dp_stats(ref_rows, cand_rows),
            "worst": locs[int(np.argmax(kls))], "missing": missing}


def selfref(seqs):
    """The 2b2 compare on one set of rows as both sides; True when KL is 0 and top-1 is 1."""
    s = compare(seqs, seqs)
    ok = s["positions"] > 0 and not s["missing"] and s["kl_mean"] <= SELFREF_KL and s["top1"] == 1.0
    print(f"ME_2B2_SELFREF positions={s['positions']} kl_mean={s.get('kl_mean', float('nan')):.6g} "
          f"top1={s.get('top1', 0.0):.6f} ok={str(ok).lower()}")
    print(f"ME_2B2_SELFREF {'PASS' if ok else 'FAIL'}")
    return ok


def prompts_2b(limit="all"):
    rows = [p for p in json.loads((HERE / "prompts" / "me_prompts.json").read_text(encoding="utf-8")) if "2b" in p["tags"]]
    return rows if limit == "all" else rows[:int(limit)]


def pad_samples(samples, failures):
    """C-REPORT wants at least 2 samples in a PASS or FAIL report: a run that produced no text names why instead."""
    for f in failures:
        if len(samples) < 2:
            samples.append({"prompt_id": f["prompt_id"], "text": f"(no generated text) {f['reason']}"})
    while len(samples) < 2:
        samples.append({"prompt_id": "-", "text": "(no generated text)"})
    return samples


def write_report(out, tier, ok, failures, **fields):
    """Write the report and print its verdict line (a FAIL carries the first failure reason)."""
    if not ok and not failures:
        failures.append(failure("-", "no usable sequence"))
    line = me_report.write(out, tier, "PASS" if ok else "FAIL", failures=failures, **fields)
    print(line if ok or not failures else f"{line}: {failures[0]['reason']}")


def refseq_record(model, gguf_sha256, max_new, sequences):
    """C-REFSEQ: ids only, no text."""
    return {"model": model, "gguf_sha256": gguf_sha256, "generated_by": "engine", "max_new": max_new,
            "sequences": [{"prompt_id": s["prompt_id"], "prompt_ids": s["prompt_ids"],
                           "continuation_ids": s["continuation_ids"]} for s in sequences]}


def chat_prompt_tokens(base, messages):
    """usage.prompt_tokens of a 1-token greedy chat request (the engine's own count of the rendered prompt)."""
    status, resp = me_client.http_json(base + "/v1/chat/completions",
                                       me_client.chat_body(messages, temperature=0, max_tokens=1))
    if status != 200 or not isinstance(resp, dict) or not resp.get("choices"):
        raise RuntimeError(f"HTTP {status}: {str(resp)[:300]}")
    return (resp.get("usage") or {}).get("prompt_tokens")


def long_prompt_entry(a, manifest):
    """The refseq prompt entry whose user message is an n-token filler (`--long-prompt n`), past the 2048 window."""
    words = me_2c_e2e.filler_words(a.gguf, manifest)
    text, _needle = longctx_needle.build_prompt(words, a.long_prompt)
    return {"id": f"long-{a.long_prompt}", "messages": [{"role": "user", "content": text}]}


def run_refseq(a, manifest, detok):
    path = me_client.REPO / manifest["refseq"]
    ids_file, max_new = Path(a.out) / "ids_refseq.jsonl", a.max_new or 128
    seqs, failures = [], []
    entries = prompts_2b(a.sequences)
    if getattr(a, "long_prompt", None):
        entries = entries + [long_prompt_entry(a, manifest)]
    srv = start_server(a, manifest, a.out, "refseq", {"LAIATH_DUMP_PROMPT_IDS": ids_file})
    if srv.wait_ready():
        for p in entries:
            try:
                k = len(read_ids(ids_file, detok))
                n_tok = chat_prompt_tokens(srv.base, p["messages"])
                print(f"ME_REFSEQ prompt_id={p['id']} prompt_tokens={n_tok}")
                rendered_ids = read_ids(ids_file, detok)[k]
                rendered = detok.decode(rendered_ids)
                gen = raw_prefill(srv.base, rendered, max_new)
                raw_prefill(srv.base, rendered + gen)
                full = read_ids(ids_file, detok)[k + 2]
            except RuntimeError as e:
                failures.append(failure(p["id"], f"request failed: {e}"))
                continue
            if full[:len(rendered_ids)] != rendered_ids or len(full) == len(rendered_ids):
                print(f"ME_REFSEQ skip prompt_id={p['id']} reason=rendered+generated ids do not extend the rendered ids "
                      f"(rendered {len(rendered_ids)}, full {len(full)})")
                continue
            seqs.append({"prompt_id": p["id"], "prompt_ids": rendered_ids, "continuation_ids": full[len(rendered_ids):]})
    else:
        failures.append(failure("-", f"server not ready, exit={srv.exit_code()}"))
    srv.stop()
    for f in failures:
        print(f"ME_REFSEQ failure prompt_id={f['prompt_id']} reason={f['reason']}")
    for sq in seqs:  # the MGP0 log carries the fixture
        print(f"ME_REFSEQ ids prompt_id={sq['prompt_id']} " + json.dumps(
            {"prompt_ids": sq["prompt_ids"], "continuation_ids": sq["continuation_ids"]}, separators=(",", ":")))
    ok = bool(seqs) and not failures
    if seqs:
        rec = refseq_record(manifest["model"], manifest["gguf_sha256"], max_new, seqs)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(f"ME_REFSEQ path={path} sequences={len(seqs)} tokens={sum(len(s['continuation_ids']) for s in seqs)}")
    print("ME_REFSEQ PASS" if ok else f"ME_REFSEQ FAIL: {failures[0]['reason'] if failures else 'no sequence kept'}")
    return 0 if ok else 1


def r2r_report(done, b_seqs, R, failures):
    """V11r: bit-equality of the raw f32 rows per path across repeats (a: decode sent twice, b: R passes, c: s2 twice);
    prints the ME_R2R lines, adds a failure naming the first differing (prompt, position); True when all paths are ok."""
    paths = {"a": [{}, {}], "b": [{} for _ in range(R)], "c": [{}, {}]}
    for r in done:
        for p in r["pos"]:  # the chosen id is appended to a decode row, so a different token is a different row
            paths["a"][0][(r["id"], p)] = np.append(r["a"][p], np.float32(r["a_ch"][p]))
            paths["a"][1][(r["id"], p)] = np.append(r["a2"][p], np.float32(r["a2_ch"].get(p, -1)))
            for i, rb in enumerate(r["b"]):
                paths["b"][i][(r["id"], p)] = rb[p]
            paths["c"][0][(r["id"], p)] = r["c"][p]
            paths["c"][1][(r["id"], p)] = r["c2"][p]
    all_ok = True
    for name, reps in paths.items():
        n, same, path_ok, first = r2r_identity(reps)
        print(f"ME_R2R path={name} reps={len(reps)} rows={n} identical={same} ok={str(path_ok).lower()}")
        if not path_ok:
            all_ok = False
            failures.append(failure(first[0] if first else "-", f"R2R path {name}: {n - same} of {n} rows differ across reps",
                                    position=first[1] if first else None))
    print("ME_R2R PASS" if all_ok else "ME_R2R FAIL" + (f": {failures[-1]['reason']} (prompt {failures[-1]['prompt_id']}, "
                                                        f"position {failures[-1]['position']})" if failures else ""))
    return all_ok


def margin_lines(pair, values, bounds):
    """Diagnostic `ME_2B1 margin` lines: one per gated stat whose bound is not None; values/bounds are dicts by stat name."""
    return [f"ME_2B1 margin pair={pair} stat={s} value={values[s]:.6g} bound={bounds[s]:.6g} ratio={values[s] / bounds[s]:.6g}"
            for s in ("kl_mean", "kl_max", "kl_max_confident") if bounds.get(s) is not None and bounds[s] != 0]


def load_bc_ids(path, manifest):
    """The sequences of a frozen b-c ids fixture ({prompt_id, ids, positions} each); fail closed (ValueError) when its
    `model` or `gguf_sha256` differs from the manifest's."""
    fx = json.loads(Path(path).read_text(encoding="utf-8"))
    for field in ("model", "gguf_sha256"):
        if fx.get(field) != manifest[field]:
            raise ValueError(f"bc-ids fixture {field} mismatch (fixture {fx.get(field)}, manifest {manifest[field]})")
    return fx["sequences"]


def pair_gates(a, rows, bnd, done, seqs, b_seqs, R, metrics, failures, bc=None, trim=0, pairs=PAIRS):
    """The 2b1 pair checks: a-b and b-c on the median of the R path-b reps, a-c once; one `ME_2B1 pair=` line per pair.
    `bc` (--bc-ids) = {"b": per-rep lists of {pos: row}, "c": list of {pos: row}, "ids": fixture prompt ids}: pair b-c is
    scored on it instead of the live rows. `trim` > 0: every pair is scored on its rows minus the `trim` rows of largest KL
    (per rep; the raw stats and the dropped rows are printed)."""
    conf_key = bnd["kl_max_confident"]
    kl_max, conf_bound = rows[bnd["kl_max"]]["value"], rows[conf_key]["value"] if conf_key else None
    ok = True
    if pairs == VISION_PAIRS:
        print("ME_2B1 vision pairs=a-cd ref=decode bound=prefill_pair")
    for pair, _ in pairs:
        stats, raws, cuts = [], [], []
        reps = R if "b" in pair else 1
        names = bc["ids"] if bc is not None and pair == "b-c" else [r["id"] for r in done]
        for i in range(reps):
            x = seqs["a"] if pair[0] == "a" else b_seqs[i]
            y = b_seqs[i] if pair[2] == "b" else seqs["c"]
            have = done
            if bc is not None and pair == "b-c":
                x, y, have = bc["b"][i], bc["c"], bc["c"]
            raw, cut = None, []
            if trim > 0 and have:
                raw = compare(x, y)
                x, y, cut = drop_top_rows(x, y, trim)
            s = compare(x, y) if have else {"positions": 0, "missing": []}
            if s["positions"]:
                s["kl_max_confident"], s["n_confident"] = confident_max(x, y)
            stats.append(s)
            raws.append(raw)
            cuts.append(cut)
            if reps > 1 and s["positions"]:
                extra = (f" trim={trim} raw_kl_mean={raw['kl_mean']:.6g} raw_kl_max={raw['kl_max']:.6g}"
                         if trim > 0 and raw["positions"] else "")
                print(f"ME_2B1 rep={i} pair={pair} chunk={a.chunk} kl_mean={s['kl_mean']:.6g} kl_max={s['kl_max']:.6g} "
                      f"kl_max_confident={s['kl_max_confident']:.6g} n_confident={s['n_confident']} top1={s['top1']:.6f}{extra}")
        agg = aggregate_reps(stats)
        bound = rows[bnd[pair]]["value"]
        pair_ok, why = pair_check(agg, bound, kl_max, conf_bound)
        nan = float("nan")
        trim_fields, trim_metrics = "", {}
        if trim > 0:
            rr = [r for r in raws if r is not None and r["positions"]]
            raw_mean = statistics.median(r["kl_mean"] for r in rr) if rr else nan
            raw_max = statistics.median(r["kl_max"] for r in rr) if rr else nan
            wcut = cuts[agg.get("worst_rep", 0)] if cuts else []
            trimmed = ";".join(f"{names[i]}:{p}" for i, p, _ in wcut) or "none"
            trim_fields = f"trim={trim} raw_kl_mean={raw_mean:.6g} raw_kl_max={raw_max:.6g} trimmed={trimmed} "
            trim_metrics = {"trim": trim, "raw_kl_mean": raw_mean, "raw_kl_max": raw_max, "trimmed": trimmed}
        print(f"ME_2B1 pair={pair} chunk={a.chunk} reps={reps} kl_mean={agg.get('kl_mean', nan):.6g} "
              f"kl_max={agg.get('kl_max', nan):.6g} kl_max_confident={agg.get('kl_max_confident', nan):.6g} "
              f"n_confident={agg.get('n_confident', 0)} top1={agg.get('top1', 0.0):.6f} bound={bound:g} "
              f"kl_max_bound={kl_max:g} kl_max_confident_bound={'none' if conf_bound is None else format(conf_bound, 'g')} "
              f"{trim_fields}ok={str(pair_ok).lower()}")
        for line in margin_lines(pair, {s: agg.get(s, nan) for s in ("kl_mean", "kl_max", "kl_max_confident")},
                                 {"kl_mean": bound, "kl_max": kl_max, "kl_max_confident": conf_bound}):
            print(line)
        metrics["pairs"][pair] = {k: v for k, v in agg.items()} | {"bound": bound, "kl_max_bound": kl_max,
                                                                  "kl_max_confident_bound": conf_bound, "ok": pair_ok} | trim_metrics
        if bc is not None and pair == "b-c":
            metrics["pairs"][pair]["source"] = f"fixture:{bc['path']}"
        if not pair_ok:
            seq, pos = agg.get("worst", (None, None))
            failures.append(failure(names[seq] if seq is not None else "-", f"pair {pair}: {why}", position=pos))
        ok = ok and pair_ok
    if R > 1:
        ident = sum(all(np.array_equal(r["b"][0][p], rb[p]) for rb in r["b"][1:]) for r in done for p in r["pos"])
        print(f"ME_2B1 brep reps={R} rows={sum(len(r['pos']) for r in done)} identical={ident}")
    return ok


def vision_score(a, recs, kl_max, kl_mean_bound, seqs, done, failures):
    """--vision scoring (plan.md §26, §27, §29, §30): per rec the decode rows of path a (unchunked) and path c' (chunked) at
    the positions both hold, kept up to and including the first greedy divergence. A near-tie divergence (margin and KL
    within bounds) ends that prompt's comparison and the prompt is scored; a confident one fails. Each scored prompt's
    pre-divergence rows meet `kl_mean_bound`. Fills seqs["a"], seqs["c"] and `done`; returns the ids of the short
    near-tie prompts (fewer rows than the per-prompt minimum)."""
    near = []
    for r in recs:
        drifted = r.get("drifted", 0)
        scored, first_div = [], None
        if not drifted:
            for p in sorted(q for q in set(r["a"]) & set(r["c"]) if q >= r["n_prompt"] - 1):
                scored.append(p)
                if r["a_ch"].get(p) != r["c_ch"].get(p):
                    first_div = p
                    break
        r["usable"] = len(scored)
        print(f"ME_2B1 positions prompt_id={r['id']} requested={a.positions} usable={len(scored)} drifted={drifted}")
        if drifted:
            continue
        lsm = [me_metrics.log_softmax(r["a"][p]) for p in scored]
        p1 = [float(np.exp(l).max()) for l in lsm]
        div_margin = None
        if first_div is not None:
            top = np.sort(lsm[-1])[-2:]
            div_margin = float(top[1] - top[0])
        print(f"ME_2B1 vision prompt_id={r['id']} image_tokens={r['image_tokens']} rows_a={len(r['a'])} rows_c={len(r['c'])} "
              f"first_div={'none' if first_div is None else first_div} "
              f"div_margin={'none' if div_margin is None else format(div_margin, '.3f')} scored={len(scored)} "
              f"p1_median={statistics.median(p1) if p1 else float('nan'):.4f} "
              f"distinct_argmax={len({int(np.argmax(r['a'][p])) for p in scored})}")
        r["short"] = False
        if first_div is not None:
            div_kl = float(me_metrics.kl(r["a"][first_div], r["c"][first_div]))
            if div_margin <= NEAR_TIE_MARGIN and div_kl <= kl_max:
                print(f"ME_2B1 vision prompt_id={r['id']} near_tie_div={first_div} margin={div_margin:.3f} "
                      f"kl={div_kl:.4f} scored={len(scored)}")
                r["short"] = not usable_ok(a.positions, len(scored), 0)[0]
                if r["short"]:
                    near.append(r["id"])
            else:
                failures.append(failure(r["id"], f"confident divergence at {first_div} margin {div_margin:.3f} kl {div_kl:.4f}"))
                continue
        else:
            good, why = usable_ok(a.positions, len(scored), drifted)
            if not good:
                failures.append(failure(r["id"], why))
                continue
        r["pos"] = scored
        seqs["a"].append({p: r["a"][p] for p in scored})
        seqs["c"].append({p: r["c"][p] for p in scored})
        done.append(r)
        pre = [p for p in scored if first_div is None or p < first_div]
        kls = [float(me_metrics.kl(r["a"][p], r["c"][p])) for p in pre]
        m = sum(kls) / len(kls) if kls else None
        print(f"ME_2B1 vision prompt_id={r['id']} kl_mean={'none' if m is None else format(m, '.6f')} rows={len(pre)}")
        if m is not None and not m <= kl_mean_bound:
            failures.append(failure(r["id"], f"prompt kl_mean {m:.6f} > {kl_mean_bound} over {len(pre)} rows"))
    return near


def run_2b1(a, manifest, rows, detok):
    out = Path(a.out)
    bnd = resolve_2b1_bounds(rows, manifest["model"], a.chunk, a.vision)  # the one resolution site of the 2b1 keys
    trim_key, trim = resolve_2b1_trim(rows, manifest["model"], a.chunk)
    used = thresholds_used("2b1", rows, list(dict.fromkeys(
        k for k in (bnd["kl_max"], bnd["kl_max_confident"], bnd["a-b"], bnd["a-c"], bnd["b-c"], bnd.get("a-cd"), trim_key)
        if k)))
    R = a.b_reps
    prompts, recs, failures = (vision_prompts(a.fixtures) if a.vision else prompts_2b(a.prompts)), [], []
    spans = {}  # --vision: prompt id -> image_span of its prompt ids
    bc_recs = []  # --bc-ids: one rec per fixture sequence: id, ids, positions, b reps, drift, c
    if a.bc_ids:
        try:
            bc_seqs = load_bc_ids(a.bc_ids, manifest)
        except (ValueError, OSError, KeyError) as e:
            failures.append(failure("-", str(e)))
            print(f"ME_2B1 failure prompt_id=- position=None reason={failures[0]['reason']}")
            write_report(out, "2b1", False, failures, model=manifest["model"], gguf_sha256=manifest["gguf_sha256"],
                         samples_used=0, metrics={"prompts": 0, "positions": 0, "pairs": {}}, thresholds=used,
                         samples=pad_samples([], failures))
            return 1
    max_new = a.max_new or 256
    d1, d2 = (out / "logits_1", out / "ids_1.jsonl"), (out / "logits_2", out / "ids_2.jsonl")
    probed = split_n = region_n = canon_cont = canon_region_sum = 0
    splits = {}

    if a.r2r:
        s1_env = me_client.strip_env(os.environ, [n for x in a.env_allow for n in x.split(",") if n])
        print(f"ME_R2R env {R2R_ENV}={s1_env.get(R2R_ENV, 'unset')}", flush=True)
    c1 = s1_chunk(a, manifest)
    print(f"ME_2B1 s1_chunk={'arch_default' if c1 is None else c1}", flush=True)
    srv = start_server(a, manifest, out, "s1", {"LAIATH_DUMP_LOGITS": d1[0], "LAIATH_DUMP_PROMPT_IDS": d1[1]},
                       chunk=c1)
    if srv.wait_ready():
        imgs_a = 0
        for p in prompts:
            try:
                k = len(read_ids(d1[1], detok))
                if a.vision:  # path a: one greedy chat request, the image rows go through the prompt prefill
                    k, n0 = len(read_ids(d1[1], detok)), n_lines(d1[0])
                    gen = chat_text(srv.base, p["messages"], max_new)
                    rendered = None
                else:
                    post(srv.base, "/v1/chat/completions", me_client.chat_body(p["messages"], temperature=0, max_tokens=1))
                    rendered = detok.decode(read_ids(d1[1], detok)[k])
                    k, n0 = len(read_ids(d1[1], detok)), n_lines(d1[0])
                    gen = raw_prefill(srv.base, rendered, max_new)
                base = read_ids(d1[1], detok)[k]
                nb = len(base)
                if a.vision:
                    spans[p["id"]] = image_span(base)
                # memmap views, so only the sampled rows are copied into memory; own_seq drops C-BGLOAD filler lines
                all_rows = me_metrics.read_logits(d1[0])
                own_ix = [i for i in own_seq(all_rows, n0, nb - 1, detok, gen) if all_rows[i][0].get("chosen") is not None]
                lines = [all_rows[i] for i in own_ix]
                del all_rows
                if not lines or any(l["pos"] != nb - 1 + i for i, (l, _) in enumerate(lines)):
                    raise RuntimeError(f"decode lines do not follow the prompt (prompt {nb} ids, line pos "
                                       f"{[l['pos'] for l, _ in lines][:4]})")
                ids = base + [l["chosen"] for l, _ in lines]
                meta = [(l["pos"], l.get("chosen")) for l, _ in lines]
                del lines  # no memmap view stays open across a request
                if a.vision:  # path a: every own decode row and its chosen id; no sampling, no path b
                    n_img, want = base.count(me_2c_e2e.IMAGE_TOKEN_ID), me_2c_e2e.N_MERGED.get(p["id"])
                    if n_img != want:
                        failures.append(failure(p["id"], f"image rows {n_img} != {want}"))
                        continue
                    imgs_a += 1
                    raw = me_metrics.read_logits(d1[0])
                    rows_a = {pos: np.array(raw[own_ix[i]][1]) for i, (pos, _) in enumerate(meta)
                              if raw[own_ix[i]][1] is not None}
                    del raw
                    recs.append({"id": p["id"], "messages": p["messages"], "ids": ids, "n_prompt": nb, "image_tokens": n_img,
                                 "a": rows_a, "a_ch": dict(meta), "drift": set()})
                    continue
                m, retok = canonical_len(srv, d1, ids, detok)
                probed += 1
                cont = len(ids) - nb
                if m < nb:
                    canon_cont += cont
                    failures.append(failure(p["id"], f"canonical prefix ends inside the prompt ({m} of {nb} ids; engine "
                                                     f"ids[{nb-1}:{nb+1}]={ids[nb-1:nb+1]} retokenized={retok[nb-1:nb+1]})"))
                    continue
                region = canon_region(nb, len(ids), m)
                first_split = m - nb if m < len(ids) else "none"
                splits[p["id"]] = first_split
                split_n += m < len(ids)
                canon_cont += cont
                canon_region_sum += region
                print(f"ME_2B1 canon prompt_id={p['id']} ids={len(ids)} n_prompt={nb} canonical={m} "
                      f"first_split={first_split} region={region} cont={cont}")
                good, why = region_guard(region, cont, a.positions)
                if not good:
                    failures.append(failure(p["id"], why))
                    continue
                region_n += 1
                positions = sample_positions(nb, min(len(ids) - 1, m + 1), a.positions)
                raw = me_metrics.read_logits(d1[0])
                rows_a = {pos: np.array(raw[own_ix[i]][1]) for i, (pos, _) in enumerate(meta)
                          if pos in positions and raw[own_ix[i]][1] is not None}
                del raw
                a2, a2_ch = {}, {}
                if a.r2r:  # path a again: the same decode request, rows at the sampled positions and the chosen ids
                    m2 = n_lines(d1[0])
                    gen2 = raw_prefill(srv.base, rendered, max_new)
                    all2 = me_metrics.read_logits(d1[0])
                    raw2 = [all2[i] for i in own_seq(all2, m2, nb - 1, detok, gen2) if all2[i][0].get("chosen") is not None]
                    del all2
                    a2 = {l["pos"]: np.array(r) for l, r in raw2 if l["pos"] in positions and r is not None}
                    a2_ch = {l["pos"]: l["chosen"] for l, _ in raw2}
                    del raw2
                rows_b, drift_b = prefix_rows(srv, d1, ids, positions, detok)
                b_reps, drift = [rows_b], set(drift_b)
                for _ in range(R - 1):  # path b again on the same ids/positions; a drifted position is drifted for all reps
                    rb, db = prefix_rows(srv, d1, ids, positions, detok)
                    b_reps.append(rb)
                    drift |= set(db)
                recs.append({"id": p["id"], "messages": p["messages"], "ids": ids, "n_prompt": nb, "positions": positions,
                             "a": rows_a, "a_ch": dict(meta), "a2": a2, "a2_ch": a2_ch, "b": b_reps, "drift": drift})
            except RuntimeError as e:
                failures.append(failure(p["id"], f"decode/prefill request failed: {e}"))
        if a.vision:  # image rows always enter through the prompt prefill
            print(f"ME_2B1 leg=decode image_path=prefill images={imgs_a}", flush=True)
        for fx in (bc_seqs if a.bc_ids else []):  # path b on the frozen ids, R passes (a drifted position is dropped for all)
            try:
                rb, db = prefix_rows(srv, d1, fx["ids"], fx["positions"], detok)
                reps_b, drift = [rb], set(db)
                for _ in range(R - 1):
                    rb, db = prefix_rows(srv, d1, fx["ids"], fx["positions"], detok)
                    reps_b.append(rb)
                    drift |= set(db)
                bc_recs.append({"id": fx["prompt_id"], "ids": fx["ids"], "positions": fx["positions"], "b": reps_b,
                                "drift": drift})
            except RuntimeError as e:
                failures.append(failure(fx["prompt_id"], f"bc-ids prefill request failed: {e}"))
    else:
        failures.append(failure("-", f"server 1 not ready, exit={srv.exit_code()}"))
    srv.stop()
    if a.vision:
        pick = pick_crossing(spans, a.chunk)
        if pick is None:
            failures.append(failure("-", f"no image span crosses a chunk boundary at --chunk {a.chunk}"))
            print(f"ME_2B1 image_span=none chunk={a.chunk} crosses=0 image_tokens=0")
        else:
            s_, e_, n_ = spans[pick]
            print(f"ME_2B1 image_span=[{s_},{e_}) chunk={a.chunk} crosses=1 image_tokens={n_}")
    if getattr(a, "mtp", False):
        drafted, accepted = mtp_counts(srv.lines)
        print(f"ME_2B1 mtp=on drafted={drafted} accepted={accepted}")
        if drafted == 0:
            failures.append(failure("-", "mtp-not-used"))
            print("ME_2B1 FAIL mtp-not-used")

    canonical_frac = canon_region_sum / canon_cont if canon_cont else 0.0
    frac_ok = canonical_frac >= CANON_FRAC_MIN
    if probed and not frac_ok:
        failures.append(failure("-", f"canonical coverage: frac {canonical_frac:.3f} < {CANON_FRAC_MIN}"))
    print(f"ME_2B1 canon summary prompts={len(prompts)} probed={probed} split={split_n} region_ok={region_n} "
          f"canonical_frac={canonical_frac:.3f} frac_ok={str(frac_ok).lower()}")

    if recs or bc_recs:
        srv = start_server(a, manifest, out, "s2", {"LAIATH_DUMP_LOGITS": d2[0], "LAIATH_DUMP_PROMPT_IDS": d2[1]},
                           chunk=a.chunk)
        if srv.wait_ready():
            imgs_c = 0
            for r in list(recs):
                try:
                    if a.vision:  # path c': the same greedy chat request on the chunked server, its decode rows
                        k2, n0 = len(read_ids(d2[1], detok)), n_lines(d2[0])
                        gen = chat_text(srv.base, r["messages"], max_new)
                        prompt_c = read_ids(d2[1], detok)[k2]
                        imgs_c += prompt_c.count(me_2c_e2e.IMAGE_TOKEN_ID) == me_2c_e2e.N_MERGED.get(r["id"])
                        nb = r["n_prompt"]
                        if prompt_c != r["ids"][:nb]:
                            at = next((i for i, (x, y) in enumerate(zip(prompt_c, r["ids"][:nb])) if x != y),
                                      min(len(prompt_c), nb))
                            failures.append(failure(r["id"], f"vision render drift: first differing index {at}"))
                            r["drifted"] = 1
                            continue
                        all_rows = me_metrics.read_logits(d2[0])
                        own_ix = [i for i in own_seq(all_rows, n0, len(prompt_c) - 1, detok, gen)
                                  if all_rows[i][0].get("chosen") is not None]
                        r["c"] = {all_rows[i][0]["pos"]: np.array(all_rows[i][1]) for i in own_ix if all_rows[i][1] is not None}
                        r["c_ch"] = {all_rows[i][0]["pos"]: all_rows[i][0]["chosen"] for i in own_ix}
                        del all_rows
                        continue
                    r["c"], drift_c = prefix_rows(srv, d2, r["ids"], r["positions"], detok)
                    r["drift"] |= set(drift_c)
                    if a.r2r:  # path c twice
                        r["c2"], drift_c2 = prefix_rows(srv, d2, r["ids"], r["positions"], detok)
                        r["drift"] |= set(drift_c2)
                except RuntimeError as e:
                    failures.append(failure(r["id"], f"chunked prefill request failed: {e}"))
                    recs.remove(r)
            if a.vision:
                print(f"ME_2B1 leg=chunked image_path=prefill images={imgs_c}", flush=True)
            for r in list(bc_recs):
                try:
                    r["c"], drift_c = prefix_rows(srv, d2, r["ids"], r["positions"], detok)
                    r["drift"] |= set(drift_c)
                except RuntimeError as e:
                    failures.append(failure(r["id"], f"bc-ids chunked prefill request failed: {e}"))
                    bc_recs.remove(r)
        else:
            failures.append(failure("-", f"server 2 not ready, exit={srv.exit_code()}"))
            recs, bc_recs = [], []
        srv.stop()

    seqs = {"a": [], "b": [], "c": []}
    done = []
    b_seqs = [[] for _ in range(R)]  # path-b rows per rep
    near = (vision_score(a, recs, rows[bnd["kl_max"]]["value"], rows[bnd["a-cd"]]["value"], seqs, done, failures)
            if a.vision else [])
    for r in ([] if a.vision else recs):
        pos = set(r["a"]) & set(r["c"])
        for rb in r["b"]:
            pos &= set(rb)
        if a.r2r:
            pos &= set(r["a2"]) & set(r["c2"])
        pos = sorted(pos - r["drift"])
        r["usable"] = len(pos)
        print(f"ME_2B1 positions prompt_id={r['id']} requested={len(r['positions'])} usable={len(pos)} drifted={len(r['drift'])}")
        good, why = usable_ok(len(r["positions"]), len(pos), len(r["drift"]))
        if not good:
            failures.append(failure(r["id"], why))
            continue
        r["pos"] = pos
        seqs["a"].append({p: r["a"][p] for p in pos})
        seqs["c"].append({p: r["c"][p] for p in pos})
        for i, rb in enumerate(r["b"]):
            b_seqs[i].append({p: rb[p] for p in pos})
        done.append(r)
    seqs["b"] = b_seqs[0]
    bc = None
    if a.bc_ids:
        bc = {"b": [[] for _ in range(R)], "c": [], "ids": [], "path": a.bc_ids}
        bc_pos = bc_drift = 0
        for r in bc_recs:
            pos = set(r["c"])
            for rb in r["b"]:
                pos &= set(rb)
            pos = sorted(pos - r["drift"])
            good, why = usable_ok(len(r["positions"]), len(pos), len(r["drift"]))
            bc_drift += len(r["drift"])
            if not good:
                failures.append(failure(r["id"], why))
                continue
            bc["ids"].append(r["id"])
            bc["c"].append({p: r["c"][p] for p in pos})
            for i, rb in enumerate(r["b"]):
                bc["b"][i].append({p: rb[p] for p in pos})
            bc_pos += len(pos)
        print(f"ME_2B1 bc_ids path={a.bc_ids} sequences={len(bc['ids'])} positions={bc_pos} drifted={bc_drift} source=fixture")
    total = sum(r["usable"] for r in done)
    drift_n = sum(r.get("drifted", 0) for r in recs) if a.vision else sum(len(r["drift"]) for r in recs)
    print(f"ME_2B1 prompts={len(done)} positions={total} drifted={drift_n}")
    floor_good, need = True, 0
    if a.vision:  # run floor over all image prompts (plan.md §29, §30)
        n_img = len(prompts)
        floor_good, _ = usable_ok(a.positions * n_img, total, drift_n)
        need = max(4, math.ceil(a.positions * n_img / 2))
        full = sum(1 for r in done if not r.get("short"))
        print(f"ME_2B1 vision floor scored={total} need={need} short={','.join(near) or 'none'} full={full}")
    metrics, ok = {"prompts": len(done), "positions": total, "drifted": drift_n, "pairs": {},
                       "splits": splits, "canonical_frac": canonical_frac}, (bool(done) or a.vision) and not failures
    if a.r2r:
        ok = r2r_report(done, b_seqs, R, failures) and ok
    elif a.vision:
        ok = (pair_gates(a, rows, bnd, done, seqs, b_seqs, R, metrics, failures, None, 0, VISION_PAIRS) if done else True) and ok
    else:
        ok = pair_gates(a, rows, bnd, done, seqs, b_seqs, R, metrics, failures, bc, trim) and ok

    samples = [{"prompt_id": r["id"], "text": detok.decode(r["ids"][r["n_prompt"]:])} for r in done]
    for s in samples[:4]:
        print(f"ME_2B1 sample prompt_id={s['prompt_id']} text={s['text'][:200]!r}")
    for f in failures:
        print(f"ME_2B1 failure prompt_id={f['prompt_id']} position={f['position']} reason={f['reason']}")
    self_ok = selfref(seqs["b"]) if a.selfref else True
    if a.vision and ok and (not floor_good or len(near) > 1 or not done):
        # clean pair but too few rows over all image prompts, or more than one short prompt: neither PASS nor FAIL, no report
        print(f"ME_2B1 INCONCLUSIVE near-tie prompts={','.join(near) or 'none'} scored={total} need={need}")
        return DRIVER_INCONCLUSIVE_EXIT
    write_report(out, "2b1", ok, failures, model=manifest["model"], gguf_sha256=manifest["gguf_sha256"],
                 samples_used=len(done), metrics=metrics, thresholds=used, samples=pad_samples(samples, failures))
    return 0 if ok and self_ok else 1


def ppl_stats(fulls, ref_seqs, eng_seqs):
    """(ppl_engine, ppl_ref, ratio, n): exp of the mean next-token NLL over the sampled positions both sides hold
    (row k scores token k+1 of `full`; the last row has no next token in the ids and is left out). None when n == 0."""
    ne = nr = 0.0
    n = 0
    for full, r, c in zip(fulls, ref_seqs, eng_seqs):
        for pos in sorted(set(r) & set(c)):
            if pos + 1 >= len(full):
                continue
            t = full[pos + 1]
            ne -= float(me_metrics.log_softmax(c[pos])[t])
            nr -= float(me_metrics.log_softmax(r[pos])[t])
            n += 1
    if not n:
        return None
    pe, pr = math.exp(ne / n), math.exp(nr / n)
    return pe, pr, pe / pr, n


def past_window_check(ref_seqs, eng_seqs, bounds, window=SLIDING_WINDOW):
    """(ok, stats, line): the 2b2 compare over rows at positions >= `window` only, against the same bounds as the pooled
    rows, so a defect there is not diluted by the in-window rows; the region has its own gate. Fewer than REGION_MIN_POSITIONS usable
    positions fails."""
    pick = lambda seqs: [{p: v for p, v in sq.items() if p >= window} for sq in seqs]  # noqa: E731
    st = compare(pick(ref_seqs), pick(eng_seqs))
    n = st["positions"]
    if not n:
        return False, st, f"ME_2B2 region=past_window positions=0 ok=false"
    p0 = bounds.get("top1_expected")
    top1_ok, k_min = _top1_gate(st["k"], n, p0, bounds["top1_lo95"])
    st["k_min"] = k_min
    ok = (n >= REGION_MIN_POSITIONS and st["kl_mean"] <= bounds["kl_mean"] and st["kl_p99"] <= bounds["kl_p99"]
          and top1_ok)
    head = f"ME_2B2 region=past_window positions={n} kl_mean={st['kl_mean']:.6g} kl_p99={st['kl_p99']:.6g} "
    if p0 is None:
        line = head + f"top1_lo95={st['top1_lo95']:.6f} min_positions={REGION_MIN_POSITIONS} ok={str(ok).lower()}"
    else:
        line = (head + f"top1={st['top1']:.6f} bound_top1={k_min / n:.6f} min_positions={REGION_MIN_POSITIONS} "
                f"ok={str(ok).lower()} k={st['k']} p0={p0:g} alpha={TOP1_ALPHA:g}")
    return ok, st, line


def not_run_2b2(out, manifest, why):
    print(f"SKIP_REASON: {why}")
    print(me_report.write(out, "2b2", "NOT_RUN", model=manifest["model"], gguf_sha256=manifest["gguf_sha256"],
                          reference_level="none"))
    return 0


def hf_level(a, manifest, n_prompts):
    """(level, reason, refseq): `none` when no BF16 reference can be used, `reduced` when the fixture has fewer sequences
    than prompts tagged 2b."""
    path = me_client.REPO / manifest["refseq"]
    if not a.hf_dir:
        return "none", "no --hf-dir given", None
    if not path.exists():
        return "none", f"refseq fixture {manifest['refseq']} missing", None
    r = subprocess.run([sys.executable, str(HERE / "me_hf_ref.py"), "available", "--hf-dir", a.hf_dir],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"HF_REF level=(\w+) reason=(.*)", r.stdout)
    if r.returncode or not m:
        return "none", f"me_hf_ref.py available failed: {(r.stdout + r.stderr).strip()[-200:]}", None
    print(m.group(0).strip())  # the subprocess `HF_REF level=... reason=...` line, verbatim
    refseq = json.loads(path.read_text(encoding="utf-8"))
    level = m.group(1)
    if level == "full" and len(refseq["sequences"]) < n_prompts:
        level = "reduced"
    return level, m.group(2).strip(), refseq


def run_2b2(a, manifest, rows, detok):
    out = Path(a.out)
    if not a.hf_dir and os.environ.get("LAIATH_ME_REF_CACHE_ONLY") == "1":
        a.hf_dir = "-"  # cache-only mode reads nothing from the checkpoint dir; the argument is only a placeholder
    n_prompts = len(prompts_2b())
    level, reason, refseq = hf_level(a, manifest, n_prompts)
    if level == "none":
        return not_run_2b2(out, manifest, f"{a.hf_dir} ({reason})")
    qk = getattr(a, "quant_key", None) or manifest["quant_key"]
    keys = [f"2b2.{qk}.{m}" for m in ("kl_mean", "kl_p99", "top1_lo95")]
    ppl_key = f"2b2.{qk}.ppl_ratio"
    p0 = rows.get(f"2b2.{qk}.top1_expected", {}).get("value")
    # the ppl ratio is gated when --quant-key names a row set or the row exists; a model without the row keeps its old gate
    strict = bool(getattr(a, "quant_key", None)) or ppl_key in rows
    if strict:
        keys.append(ppl_key)
    absent = [k for k in keys if k not in rows]
    if absent:
        raise SystemExit(f"ME_2B2 threshold error: no thresholds.json row for {', '.join(absent)}")
    frac_key = f"2b2.{manifest['model']}.shape_frac"
    frac_row = rows.get(frac_key) if a.shape_chunk else None
    if frac_row is not None and (isinstance(frac_row["value"], bool) or not isinstance(frac_row["value"], (int, float))):
        frac_row = None  # `VALUE PENDING` or any non-number: the shape arm fails closed
    used = thresholds_used("2b2", rows, keys + ([frac_key] if frac_row is not None else []))
    seqs, failures = refseq["sequences"], []
    dump = (out / "logits_2b2", out / "ids_2b2.jsonl")
    dump_dir = out / "hidden_dump"
    dump_dir.mkdir(parents=True, exist_ok=True)

    recs = []
    srv = start_server(a, manifest, out, "s1", {"LAIATH_DUMP_LOGITS": dump[0], "LAIATH_DUMP_PROMPT_IDS": dump[1],
                                                 "LAIATH_DUMP_HIDDEN": dump_dir})
    if srv.wait_ready():
        for i, s in enumerate(seqs):
            full = s["prompt_ids"] + s["continuation_ids"]
            positions = sample_positions(len(s["prompt_ids"]), len(full), a.positions)
            try:
                eng, drifted = prefix_rows(srv, dump, full, positions, detok)
                for stale in dump_dir.glob("layer_*.f32"):
                    stale.unlink()
                k = len(read_ids(dump[1], detok))
                raw_prefill(srv.base, detok.decode(full))
            except RuntimeError as e:
                failures.append(failure(s["prompt_id"], f"request failed: {e}"))
                continue
            print(f"ME_2B2 positions prompt_id={s['prompt_id']} requested={len(positions)} usable={len(eng)} drifted={len(drifted)}")
            good, why = usable_ok(len(positions), len(eng), len(drifted))
            if not good:
                failures.append(failure(s["prompt_id"], why))
                continue
            dumped = sorted(dump_dir.glob("layer_*.f32"))
            hidden = out / "hidden" / str(i)
            if dumped and read_ids(dump[1], detok)[k] == full:
                hidden.mkdir(parents=True, exist_ok=True)
                for f in dumped:
                    shutil.copy2(f, hidden / f.name)
            else:
                hidden = None
            recs.append({"i": i, "id": s["prompt_id"], "full": full, "n_prompt": len(s["prompt_ids"]), "eng": eng, "hidden": hidden})
    else:
        failures.append(failure("-", f"server not ready, exit={srv.exit_code()}"))
    srv.stop()
    shape_ready = False
    if a.shape_chunk:  # s2 at the shape chunk reads the same positions; stopped before me_hf_ref.py runs
        sh_dir, sh_ids, sh_hidden = out / "logits_2b2s", out / "ids_2b2s.jsonl", out / "hidden_dump_s2"
        sh_hidden.mkdir(parents=True, exist_ok=True)
        srv = start_server(a, manifest, out, "s2", {"LAIATH_DUMP_LOGITS": sh_dir, "LAIATH_DUMP_PROMPT_IDS": sh_ids,
                                                     "LAIATH_DUMP_HIDDEN": sh_hidden}, chunk=a.shape_chunk)
        if srv.wait_ready():
            shape_ready = True
            for r in list(recs):
                try:
                    r["shape"], _ = prefix_rows(srv, (sh_dir, sh_ids), r["full"], sorted(r["eng"]), detok)
                except RuntimeError as e:
                    failures.append(failure(r["id"], f"shape arm request failed: {e}"))
                    shape_ready = False
        else:
            failures.append(failure("-", f"shape server not ready, exit={srv.exit_code()}"))
        srv.stop()
    print(f"ME_2B2 reference_level={level} sequences={len(recs)} positions={sum(len(r['eng']) for r in recs)} hf_dir={a.hf_dir}")

    ref_seqs, eng_seqs, diags = [], [], []
    hf_out = out / "hf"
    if recs:
        ids_file = out / "hf_ids.json"  # a file: inline ids can exceed the Windows command-line limit
        ids_file.write_text(json.dumps([r["full"] for r in recs]), encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, str(HERE / "me_hf_ref.py"), "logits", "--hf-dir", a.hf_dir,
                                "--ids", "@" + str(ids_file), "--out", str(hf_out)],
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            hf_err = (p.stdout + p.stderr).strip()[-300:] if p.returncode else None
        except OSError as e:
            hf_err = f"cannot start me_hf_ref.py: {e}"
        none_line = None if hf_err else re.search(r"HF_REF level=none reason=(.*)", p.stdout)
        if none_line:  # cache-only miss: no reference rows, so the tier is NOT_RUN, never a verdict
            print(none_line.group(0).strip())
            return not_run_2b2(out, manifest, f"{a.hf_dir} ({none_line.group(1).strip()})")
        if hf_err:
            failures.append(failure("-", f"me_hf_ref.py logits failed: {hf_err}"))
        else:
            print(f"ME_2B2 {p.stdout.strip().splitlines()[-1] if p.stdout.strip() else 'HF_REF logits done'}")
            for j, r in enumerate(recs):
                hf = {l["pos"]: np.array(row) for l, row in me_metrics.read_logits(hf_out / str(j))
                      if l["phase"] == "prefill" and row is not None and l["pos"] in r["eng"]}
                ref_seqs.append(hf)
                eng_seqs.append(r["eng"])
                if r["hidden"] is None:
                    diags.append({"prompt_id": r["id"], "note": "engine hidden dump: none", "first_jump_layer": None})
                else:
                    diags.append({"prompt_id": r["id"],
                                  **me_metrics.layer_diag(hf_out / str(j), r["hidden"], manifest["layer_kinds"])})
    s = compare(ref_seqs, eng_seqs) if ref_seqs else {"positions": 0, "missing": []}
    for i, pos in s["missing"]:
        failures.append(failure(recs[i]["id"], f"engine and HF rows differ at position {pos}", position=pos))

    ok = bool(ref_seqs) and not failures and s["positions"] > 0
    metrics = {"sequences": len(ref_seqs), "positions": s["positions"]}
    if a.shape_chunk:
        sh_ok = False
        if frac_row is None:
            failures.append(failure("-", f"shape arm: threshold row {frac_key} absent or not a number"))
        elif not shape_ready or not ref_seqs:
            failures.append(failure("-", "shape arm: shape rows or BF16 rows not available"))
        else:
            sc = shape_check(ref_seqs, eng_seqs, [r["shape"] for r in recs], frac_row["value"],
                             {"kl_mean": rows[keys[0]]["value"], "kl_p99": rows[keys[1]]["value"],
                              "top1_lo95": rows[keys[2]]["value"], "top1_expected": p0})
            sh_ok = sc["ok"]
            if sc["positions"]:
                print(f"ME_2B2 shape chunk={a.shape_chunk} positions={sc['positions']} kl_mean={sc['kl_mean']:.6g} "
                      f"kl_p99={sc['kl_p99']:.6g} top1_lo95={sc['top1_lo95']:.6f} kl_default={sc['kl_default']:.6g} "
                      f"delta={sc['delta']:.6g} delta_bound={sc['delta_bound']:.6g} ok={str(sh_ok).lower()}")
                print(f"ME_2B2 shape_diag arms_kl={sc['arms_kl']:.6g} ratio={sc['ratio']:.6g}")
                metrics["shape"] = {k: v for k, v in sc.items() if k != "reasons"} | {"chunk": a.shape_chunk}
            if not sh_ok:
                failures.append(failure("-", "shape arm: " + "; ".join(sc["reasons"])))
        ok = ok and sh_ok
    if s["positions"]:
        worst_id, worst_pos = recs[s["worst"][0]]["id"], s["worst"][1]
        for name, key in (("kl_mean", keys[0]), ("kl_p99", keys[1])):
            g = s[name] <= rows[key]["value"]
            ok = ok and g
            print(f"ME_2B2 {name}={s[name]:.6g} bound={rows[key]['value']:g} source=thresholds.json:{key} ok={str(g).lower()}")
            if not g:
                failures.append(failure(worst_id, f"{name} {s[name]:.6g} over bound {rows[key]['value']:g} ({key}); max KL here",
                                        position=worst_pos))
        g, k_min = top1_gate(s["k"], s["positions"], rows, qk)
        ok = ok and g
        extra = "" if p0 is None else f" k={s['k']} n={s['positions']} k_min={k_min} p0={p0:g} alpha={TOP1_ALPHA:g}"
        print(f"ME_2B2 top1={s['top1']:.6f} lo95={s['top1_lo95']:.6f} bound={rows[keys[2]]['value']:g} "
              f"source=thresholds.json:{keys[2]} ok={str(g).lower()}{extra}")
        if not g:
            failures.append(failure("-", f"top1_lo95 {s['top1_lo95']:.6f} under bound {rows[keys[2]]['value']:g} ({keys[2]})"
                                    if p0 is None else
                                    f"top1 k={s['k']} of n={s['positions']} under k_min={k_min} (p0={p0:g}, {qk}.top1_expected)"))
        pp = ppl_stats([r["full"] for r in recs], ref_seqs, eng_seqs)
        if pp is not None:
            print(f"ME_2B2 ppl engine={pp[0]:.6g} ref={pp[1]:.6g} ratio={pp[2]:.6g} positions={pp[3]}")
            metrics["ppl"] = {"engine": pp[0], "ref": pp[1], "ratio": pp[2], "positions": pp[3]}
        if strict:
            g = pp is not None and pp[2] <= rows[ppl_key]["value"]
            ok = ok and g
            print(f"ME_2B2 ppl_ratio={'nan' if pp is None else format(pp[2], '.6g')} bound={rows[ppl_key]['value']:g} "
                  f"source=thresholds.json:{ppl_key} ok={str(g).lower()}")
            if not g:
                failures.append(failure("-", f"ppl_ratio {'missing' if pp is None else format(pp[2], '.6g')} over bound "
                                             f"{rows[ppl_key]['value']:g} ({ppl_key})"))
        if strict or any(len(r["full"]) > SLIDING_WINDOW for r in recs):
            g, rs, line = past_window_check(ref_seqs, eng_seqs, {"kl_mean": rows[keys[0]]["value"],
                                                                 "kl_p99": rows[keys[1]]["value"],
                                                                 "top1_lo95": rows[keys[2]]["value"],
                                                                 "top1_expected": p0})
            ok = ok and g
            print(line)
            metrics["past_window"] = {k: rs.get(k) for k in ("positions", "kl_mean", "kl_p99", "top1_lo95", "top1", "k", "k_min")} | {"ok": g}
            if not g:
                failures.append(failure("-", f"past-window region (positions >= {SLIDING_WINDOW}): {line[len('ME_2B2 '):]}"))
        jumps = [d["first_jump_layer"] for d in diags if d.get("first_jump_layer") is not None]
        print(f"ME_2B2 diag first_jump_layer={min(jumps) if jumps else 'none'} " +
              " ".join(f"{k}={v:.6g}" for k, v in s["dp"].items()))
        metrics.update({k: s[k] for k in ("kl_mean", "kl_p99", "top1", "top1_lo95", "k")}, k_min=k_min, dp=s["dp"],
                       first_jump_layer=min(jumps) if jumps else None)
    for r in recs[:2]:
        print(f"ME_2B2 sample seq={r['i']} text={detok.decode(r['full'][r['n_prompt']:])[:200]!r}")
    for f in failures:
        print(f"ME_2B2 failure prompt_id={f['prompt_id']} position={f['position']} reason={f['reason']}")
    samples = [{"prompt_id": r["id"], "text": detok.decode(r["full"][r["n_prompt"]:])} for r in recs]
    samples += [{"prompt_id": r["id"], "text": detok.decode(r["full"])} for r in recs[:max(0, 2 - len(samples))]]
    write_report(out, "2b2", ok, failures, model=manifest["model"], gguf_sha256=manifest["gguf_sha256"],
                 reference_level=level, samples_used=len(ref_seqs), metrics=metrics, thresholds=used,
                 samples=pad_samples(samples, failures), diagnostics=diags)
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", required=True, choices=("2b1", "2b2", "refseq"))
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--exe", default=str(me_client.REPO / "laiath" / "target" / "release" / "laiath-api.exe"))
    ap.add_argument("--hf-dir", help="BF16 HF checkpoint dir (2b2); without it 2b2 is NOT_RUN (unless LAIATH_ME_REF_CACHE_ONLY=1)")
    ap.add_argument("--quant-key", help="2b2: thresholds.json row set `2b2.<k>.*` (default: the manifest quant_key); also gates ppl_ratio")
    ap.add_argument("--long-prompt", type=int, help="refseq: add one sequence whose prompt is an n-token filler")
    ap.add_argument("--prompts", default="all", help="2b1: `all` or the number of 2b prompts to run")
    ap.add_argument("--sequences", default="all", help="refseq: `all` or the number of 2b prompts to generate")
    ap.add_argument("--max-new", type=int, help="tokens decoded per prompt (2b1 default 256, refseq default 128)")
    ap.add_argument("--positions", type=int, default=16, help="2b1/2b2: sampled row positions per sequence")
    ap.add_argument("--chunk", type=int, default=64, help="2b1: --prefill-chunk-size of the chunked server")
    ap.add_argument("--s1-arch-chunk", action="store_true",
                    help="2b1: start the s1 server without --prefill-chunk-size (engine default chunk)")
    ap.add_argument("--b-reps", type=int, default=1, help="2b1: path-b (prefix prefill) passes per prompt; pairs with b gate on the median")
    ap.add_argument("--r2r", action="store_true", help="2b1: run-to-run bit-equality mode (needs --b-reps >= 2), pair gates skipped")
    ap.add_argument("--bc-ids", help="2b1: frozen token-id fixture; the b-c pair is scored on it instead of the live path-a ids")
    ap.add_argument("--shape-chunk", type=int, help="2b2: also run a server at this --prefill-chunk-size and gate it (shape arm)")
    ap.add_argument("--selfref", action="store_true", help="2b1: also run the 2b2 compare on path-b rows as both sides")
    ap.add_argument("--max-ctx", type=int, help="server --max-ctx (default: the manifest max_ctx)")
    ap.add_argument("--pool-blocks", type=int)
    ap.add_argument("--env-allow", action="append", default=[], help="LAIATH_* names kept in the server env (repeat or comma-separate)")
    ap.add_argument("--vision", action="store_true", help="2b1: run the self-consistency comparison on the fixture image prompts (needs --fixtures, --mmproj)")
    ap.add_argument("--fixtures", help="--vision: dir with fixtures.json and the fixture PNGs (make_fixtures.py --out)")
    ap.add_argument("--mmproj", help="appended to every server argv as --mmproj <path>")
    ap.add_argument("--mtp", action="store_true", help="2b1: keep MTP on for server s1 (path a) and report drafted/accepted")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.mtp and a.tier != "2b1":
        ap.error("--mtp needs --tier 2b1")
    if a.quant_key and a.tier != "2b2":
        ap.error("--quant-key needs --tier 2b2")
    if a.long_prompt and a.tier != "refseq":
        ap.error("--long-prompt needs --tier refseq")
    if a.b_reps < 1 or (a.r2r and a.b_reps < 2) or (a.r2r and a.tier != "2b1"):
        ap.error("--b-reps must be >= 1; --r2r needs --tier 2b1 and --b-reps >= 2")
    if a.vision and a.tier == "2b1" and not (a.fixtures and a.mmproj):
        ap.error("--vision needs --fixtures and --mmproj")
    if a.vision and (a.r2r or a.bc_ids):
        ap.error("--vision does not combine with --r2r or --bc-ids")
    if a.vision and (a.b_reps > 1 or a.selfref or a.mtp):
        ap.error("--vision does not combine with --b-reps > 1, --selfref or --mtp")
    if a.bc_ids and (a.r2r or a.tier != "2b1"):
        ap.error("--bc-ids needs --tier 2b1 and no --r2r")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    detok = Detok(a.gguf)
    if a.tier == "refseq":
        return run_refseq(a, manifest, detok)
    rows = me_metrics.load_thresholds()
    return (run_2b1 if a.tier == "2b1" else run_2b2)(a, manifest, rows, detok)


if __name__ == "__main__":
    sys.exit(main())
