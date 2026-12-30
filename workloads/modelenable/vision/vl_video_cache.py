# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Video radix-cache scenario driver for Qwen3.6-35B-A3B (+ mmproj): radix-off vs radix-cold vs radix-hit greedy output.

Runs on the GPU box as `python3 -I vl_video_cache.py --legs <list> --exe .. --gguf .. --mmproj .. --fixtures <dir with
manifest.json from video_frames_extract.py> --clips N --out <dir>`. Stdlib only (the box has no numpy): the helpers it
borrows from me_vision_smoke.py (RADIX_COLD_EXTRAS, radix_fields, chunk_equivalent, video_groups, ask, ids_lines) are local
functions here, with these rules (classification on `m2_radix_matched_tokens` only, rank-2 swap near-tie,
per-leg near-tie cap, content-sensitivity control, near-duplicate false-hit control).

MTP mode (`--mtp-gguf`): every leg runs on an MTP server, the reference is MTP off and radix off, an MTP-on reply is
checked by `spec_verdict`, and `VLC MTP` / `MTPLEG` / `MTPROUTE` / `SPECTIE` lines report the draft accept rate.
One server per invocation; every leg runs on it. The radix-off reference is the per-request extras
`engine.disable_radix` on that same server. Lines: VLC_RESP (every response a verdict reads, raw) / VLC PAIR / LEG / CONTROL / COORD / MIDENV / STREAM /
CANARY, then `VLC PASS` (exit 0), `VLC FAIL` (exit 1) or `VLC FAIL inconclusive=<reason>` (exit 75).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
import urllib.error
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ME = HERE.parent
sys.path.insert(0, str(ME))
sys.path.insert(0, str(HERE))
import me_client  # noqa: E402
import make_fixtures  # noqa: E402
from qwen4_hf_oracle import parse_trace  # noqa: E402

LEGS = ["canary", "control", "radix", "prefix", "neardup", "midenv", "multiturn", "stream", "image",
        "mixvi", "twovid", "multiimg", "mixcap", "mtproute", "mtpvid", "mtpimg", "mtptext", "mtpmc", "mtpthink",
        "mtptool"]
EXIT_INCONCLUSIVE = 75

# Radix-off reference: per-request bypass of the radix tree (state.rs:14244; values are strings, schema.rs:130-137).
RADIX_COLD_EXTRAS = {"engine.disable_radix": "1"}
# docs/features/model-forward-contract.md 5.6 (Qwen3.6 text bound; logprob difference == logit difference)
NEAR_TIE_MARGIN = 3.5
NEAR_TIE_MIN_INDEX = 16  # pair_verdict (MTP-off pairs): a fork earlier than this index is never a near tie
# A fork of an MTP-on reply is a tie under this gap at every index: the gap between the base top-1 and the token the MTP-on
# text took. It lies above every MTP-on fork measured on disk (20 forks over the cache and MTP legs, gaps 0.002-0.126, 7 of
# them below index 16 with a maximum of 0.125) and above the base's own run-to-run margin shift (up to 0.155), far under the
# 3.5 above. The 1.65 max logit deviation behind that 3.5 was measured on prefill call-length divergence (the per-expert MoE
# arm), not on this solo decode verify, where the MTP-on reply stayed EQUAL through base margins 0.074 and 0.153.
# Design: docs/features/qwen36-35b-a3b-video-mtp-radix.md.
SPEC_TIE_MARGIN = 0.5
# Token 0 is sampled from the prefill logits, not from the verify kernel, so a first-token difference is no verify dead heat.
SPEC_MIN_FORK_INDEX = 1
# A defect that corrupts decoding forks every reply; with honest fork rates unmeasured off one clip, the run rule only fails a
# run of SPEC_SHARE_MIN_REPLIES or more distinct MTP-on replies in which fewer than SPEC_MIN_EQUAL are EQUAL. Legs that require
# an EQUAL reply (mtpthink, mtptool) are not counted.
SPEC_SHARE_MIN_REPLIES = 4
SPEC_MIN_EQUAL = 1
SHARE_EXEMPT_LEGS = ("mtpthink", "mtptool")
FINISH_END_RE = re.compile(r"[。！？.!?…][\"'”’」』）)\]]?$")
CONTROL_MAX_FIRST_DIFF = 64
MAX_TOKENS = 128
MIN_PROMPT_TOKENS = 0  # --min-prompt-tokens (0 = off): a reply with fewer prompt tokens adds reason `short-prompt`
TEXT_PROMPTS = ["Explain in about six sentences why the sky looks blue during the day and red at sunset.",
                "List five practical tips for keeping a small vegetable garden healthy, one sentence each."]
FINISH_OK = ("stop", "length")
STOP_FINISH = ("stop", "tool_calls")  # finish reasons of a reply that ended by its own stop decision
HIT_BRANCHES = ("shared_skip", "full_skip", "warm")  # mtp_prefill_mrope_delta branches of a radix-hit request
THINK_MAX_TOKENS = 2048  # mtpthink: room for the reasoning, the closing `</think>` and the answer
TOOL_SPEC = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather of a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                   "required": ["city"]}}}
TOOL_PROMPT = "What is the weather in Paris right now? Use the tool."
VISION_START, VIDEO_PAD = 248053, 248057
MIN_LIVE_BYTES = 25_010_000_000  # the server needs 0.95 x free device memory >= this
MODEL_MANIFEST = ME / "manifests" / "qwen36_35b_a3b.json"
EXTRA_MARKERS = ["<|vision_start|>", "<|video_pad|>", "<|im_end|>"]
FOLLOWUP = "Now describe the most important action in the video in one sentence."
MID_TEXTS = ["What is the main subject of this video? Answer in one sentence.",
             "List the colours that appear in this video."]
ANSI = re.compile(r"\x1b\[[0-9;]*m")
IMAGE_PAD = 248056  # QWEN35_VL_IMAGE_TOKEN_ID (laiath-engine-base/src/model/config.rs)
MEDIA_CAP = 10  # the engine rejects a request with more media items (images and videos together) with HTTP 400
MIX_QUESTIONS = {"video1": "Describe what happens in this video in one sentence.",
                 "video2": "Describe this second video in one sentence.",
                 "same": "Is this the same video as the first one? Describe one detail you did not mention before.",
                 "count": "How many videos and how many images did I send? Answer briefly."}


# --- manifest and requests -------------------------------------------------------------------------------------------

def load_manifest(fix_dir):
    m = json.loads((Path(fix_dir) / "manifest.json").read_text(encoding="utf-8"))
    m["clips"] = sorted(m["clips"], key=lambda c: (c["name"], c["profile"]))
    return m


def profile_clips(manifest, profile):
    return [c for c in manifest["clips"] if c["profile"] == profile]


def load_clip(fix_dir, row):
    """Clip row of the manifest plus its frames as PNG data URLs."""
    return dict(row, urls=[me_client.data_url(Path(fix_dir) / n) for n in row["frames"]])


def video_part(urls, fps, indices, total):
    return {"type": "video_frames", "video_frames": {"frames": list(urls), "fps": fps,
                                                      "frames_indices": list(indices), "total_num_frames": total}}


def clip_part(c, urls=None, fps=None, indices=None):
    return video_part(c["urls"] if urls is None else urls, c["fps"] if fps is None else fps,
                      c["frames_indices"] if indices is None else indices, c["total_num_frames"])


def video_message(part, text):
    """Video first, text second: the shared radix key of two requests then covers the whole envelope."""
    return {"role": "user", "content": [part, {"type": "text", "text": text}]}


def near_dup_variants(c1, c2):
    """(name, video part) of the four near-duplicates of a cached clip, none of which may hit."""
    return [("fps2x", clip_part(c1, fps=c1["fps"] * 2)),
            ("lastframe", clip_part(c1, urls=c1["urls"][:-1] + [c2["urls"][-1]])),
            ("reversed", clip_part(c1, urls=c1["urls"][::-1])),
            ("first6", clip_part(c1, urls=c1["urls"][:6], indices=c1["frames_indices"][:6]))]


def markers():
    try:
        base = me_client.manifest_markers(json.loads(MODEL_MANIFEST.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError):
        base = []
    return list(dict.fromkeys(base + EXTRA_MARKERS))


# --- replies -----------------------------------------------------------------------------------------------------------

def parse_tokens(resp):
    """[(token, [(top token, logprob) sorted desc])] of choices[0].logprobs.content; [] when absent."""
    try:
        items = resp["choices"][0]["logprobs"]["content"] or []
        return [(it.get("token", ""), sorted(((t.get("token", ""), float(t["logprob"])) for t in (it.get("top_logprobs") or [])),
                                             key=lambda x: -x[1])) for it in items]
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return []


def feature_fields(resp):
    """(radix_hit, snap, kv, replayed): snap = m2_radix_matched_tokens (the replay start), kv = m2_radix_kv_matched_tokens."""
    try:
        f = resp["laiath_metrics"]["features"] or {}
    except (KeyError, TypeError, AttributeError):
        return False, 0, 0, 0
    return (bool(f.get("m2_radix_hit")), int(f.get("m2_radix_matched_tokens") or 0),
            int(f.get("m2_radix_kv_matched_tokens") or 0), int(f.get("m2_radix_replayed_tokens") or 0))


def mtp_fields(resp):
    """(drafted, accepted) = laiath_metrics.features.m5_mtp_drafted / m5_mtp_accepted; None when absent or null."""
    try:
        f = resp["laiath_metrics"]["features"] or {}
    except (KeyError, TypeError, AttributeError):
        return None, None
    d, a = f.get("m5_mtp_drafted"), f.get("m5_mtp_accepted")
    return (int(d) if d is not None else None), (int(a) if a is not None else None)


def tool_calls_of(message):
    """[(function name, parsed arguments)] of message.tool_calls; the raw string when the arguments are not json."""
    out = []
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass
        out.append((fn.get("name"), args))
    return out


def reply_from(status, resp, mtp_on=False):
    """Normalized reply: compared text = reasoning_content + content. `mtp_on` marks the reply of an MTP-on request."""
    r = {"status": status, "text": "", "finish": None, "toks": [], "radix_hit": False, "snap": 0, "kv": 0,
         "replayed": 0, "prompt_tokens": 0, "drafted": None, "accepted": None, "completion_tokens": 0, "mtp_on": mtp_on,
         "content": "", "reasoning": "", "calls": []}
    if status == 200 and isinstance(resp, dict) and resp.get("choices"):
        ch = resp["choices"][0]
        m = ch.get("message") or {}
        r["text"] = (m.get("reasoning_content") or "") + (m.get("content") or "")
        r["content"] = m.get("content") or ""
        r["reasoning"] = m.get("reasoning_content") or ""
        r["calls"] = tool_calls_of(m)
        r["finish"] = ch.get("finish_reason")
        r["toks"] = parse_tokens(resp)
        r["radix_hit"], r["snap"], r["kv"], r["replayed"] = feature_fields(resp)
        r["prompt_tokens"] = int(((resp.get("usage") or {}).get("prompt_tokens")) or 0)
        r["completion_tokens"] = int(((resp.get("usage") or {}).get("completion_tokens")) or 0)
        r["drafted"], r["accepted"] = mtp_fields(resp)
    return r


def assemble_stream(status, chunks, mtp_on=False):
    """Reply of a streamed request: text, last finish_reason, radix and MTP features of the chunk carrying laiath_metrics
    (the final chunk), completion_tokens of the trailing usage-only chunk (usage set, empty choices)."""
    r = reply_from(0, None, mtp_on)
    r["status"] = status
    for ch in chunks:
        for c in ch.get("choices") or []:
            d = c.get("delta") or {}
            r["text"] += (d.get("reasoning_content") or "") + (d.get("content") or "")
            r["finish"] = c.get("finish_reason") or r["finish"]
        if ch.get("laiath_metrics"):
            r["radix_hit"], r["snap"], r["kv"], r["replayed"] = feature_fields(ch)
            r["drafted"], r["accepted"] = mtp_fields(ch)
        usage = ch.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        r["prompt_tokens"] = pt or r["prompt_tokens"]
        if usage and (not ch.get("choices") or not r["completion_tokens"]):
            r["completion_tokens"] = int(usage.get("completion_tokens") or 0) or r["completion_tokens"]
    return r


def resp_line(tag, r):
    """`VLC_RESP` line: the normalized reply a verdict reads, compact json."""
    keys = ("finish", "prompt_tokens", "radix_hit", "snap", "kv", "replayed", "text")
    body = {k: r[k] for k in keys}
    body["toks"] = [[t, [[n, lp] for n, lp in tops]] for t, tops in r["toks"]]
    if r.get("mtp_on") or r.get("drafted") is not None:
        body.update({k: r.get(k) for k in ("drafted", "accepted", "completion_tokens", "mtp_on")})
    return f"VLC_RESP tag={tag} status={r['status']} body={json.dumps(body, separators=(',', ':'), ensure_ascii=False)}"


# --- verdicts ----------------------------------------------------------------------------------------------------------

def margin(entry):
    """top1 - top2 logprob of a token entry; infinite (not a near-tie) with fewer than 2 tops."""
    tops = entry[1]
    return tops[0][1] - tops[1][1] if len(tops) >= 2 else float("inf")


def rank2(entry):
    """The best top token other than the chosen one, None when absent."""
    return next((t for t, _ in entry[1] if t != entry[0]), None)


def pair_verdict(ref, test):
    """(verdict, first_diff) of two token lists [(token, tops)]. EQUAL on equal sequences; NEAR_TIE only when the first fork
    has margin < NEAR_TIE_MARGIN on both sides, is a rank-2 swap and lies at i >= NEAR_TIE_MIN_INDEX; else DIVERGE (also on a
    missing list or a truncation). first_diff = -1 when equal."""
    if not any(t[0] for t in ref) or not any(t[0] for t in test):  # a missing or all-blank token list is not comparable
        return "DIVERGE", 0
    i = next((k for k, (x, y) in enumerate(zip(ref, test)) if x[0] != y[0]), None)
    if i is None:
        return ("EQUAL", -1) if len(ref) == len(test) else ("DIVERGE", min(len(ref), len(test)))
    a, b = ref[i], test[i]
    swap = rank2(a) == b[0] and rank2(b) == a[0]
    if margin(a) < NEAR_TIE_MARGIN and margin(b) < NEAR_TIE_MARGIN and swap and i >= NEAR_TIE_MIN_INDEX:
        return "NEAR_TIE", i
    return "DIVERGE", i


def text_verdict(a, b):
    """Stream leg: EQUAL iff the assembled texts are equal and non-empty."""
    if a and a == b:
        return "EQUAL", -1
    return "DIVERGE", next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def word_join(s, after):
    """True when the string `s` and the text `after` that follows it run together as one ASCII word (both edges ASCII
    alphanumeric); CJK and punctuation edges never join."""
    return bool(s and after) and s[-1].isascii() and s[-1].isalnum() and after[0].isascii() and after[0].isalnum()


def has_char_rep(text, n=8, times=6):
    """True when one n-character substring without whitespace occurs at least `times` times (works on unsegmented text)."""
    text = text or ""
    if len(text) < n:
        return False
    seen = Counter(text[i:i + n] for i in range(len(text) - n + 1) if not any(ch.isspace() for ch in text[i:i + n]))
    return max(seen.values(), default=0) >= times


def tie_pick(entry, rest):
    """(pick, rank, gap) of the fork token entry (chosen, tops) when the MTP-on text `rest` continues with a base top token
    other than the chosen one whose logprob is within SPEC_TIE_MARGIN of the top-1 (the longest such token, non-blank, not
    followed by an ASCII word character when it ends in one); rank is the 1-based position among the tops. None otherwise."""
    tops = entry[1]
    cands = [(t, k + 1, tops[0][1] - lp) for k, (t, lp) in enumerate(tops)
             if t != entry[0] and t.strip() and rest.startswith(t) and tops[0][1] - lp < SPEC_TIE_MARGIN]
    if not cands:
        return None
    pick, rank, gap = max(cands, key=lambda c: len(c[0]))
    return None if word_join(pick, rest[len(pick):]) else (pick, rank, gap)


def spec_verdict(ref, test):
    """(verdict, first_diff) of an MTP-on reply `test` against the reference reply `ref` (MTP off, with logprobs): EQUAL on
    equal text; else at the first reference token the test text does not continue, NEAR_TIE when the reference strings join
    to its text, the fork index is at least SPEC_MIN_FORK_INDEX and `tie_pick` finds a base top token the test text took
    (other than the top-1, within SPEC_TIE_MARGIN of it); DIVERGE otherwise, also on a text that extends past the reference
    (first_diff = len(reference tokens)). One-sided: the MTP-on side carries no logprobs."""
    rt, tt = ref["text"], test["text"]
    if rt == tt:
        return "EQUAL", -1
    toks = ref["toks"]
    if not toks or "".join(t[0] for t in toks) != rt:
        return "DIVERGE", 0
    acc = ""
    for i, entry in enumerate(toks):
        if not tt.startswith(acc + entry[0]):
            if i >= SPEC_MIN_FORK_INDEX and tie_pick(entry, tt[len(acc):]) is not None:
                return "NEAR_TIE", i
            return "DIVERGE", i
        acc += entry[0]
    return "DIVERGE", len(toks)


def compare(ref, test):
    """Verdict of a compared pair: both replies MTP-on -> exact text; only the test MTP-on -> spec_verdict; else pair_verdict."""
    if ref.get("mtp_on") and test.get("mtp_on"):
        return text_verdict(ref["text"], test["text"])
    if test.get("mtp_on"):
        return spec_verdict(ref, test)
    return pair_verdict(ref["toks"], test["toks"])


def rate_text(drafted, accepted):
    return f"{accepted / drafted:.3f}" if drafted and accepted is not None else "na"


def mtp_line(tag, r):
    d, a = r.get("drafted"), r.get("accepted")
    return (f"VLC MTP tag={tag} drafted={'na' if d is None else d} accepted={'na' if a is None else a} "
            f"rate={rate_text(d, a)} completion_tokens={r.get('completion_tokens', 0)}")


def mtp_leg_line(leg, entries):
    """(line, ok) of a leg's replies; entries = [(reply, log lines of its request)]. A reply marked `expect_ar` (it must
    not draft) is left out of need / fired and of the accept-line rule. ok also needs one `mtp_step_accept_rate` line in the
    window of every drafting MTP-on reply that did not take the legacy bypass."""
    on = [(r, l) for r, l in entries if r.get("mtp_on")]
    off = [r for r, _ in entries if not r.get("mtp_on")]
    spec = [(r, l) for r, l in on if not r.get("expect_ar")]
    need = [r for r, _ in spec if r.get("completion_tokens", 0) >= 4]
    fired = sum(1 for r, _ in spec if (r.get("drafted") or 0) > 0)
    off_fired = sum(1 for r in off if (r.get("drafted") or 0) > 0)
    d, a = sum(r.get("drafted") or 0 for r, _ in on), sum(r.get("accepted") or 0 for r, _ in on)
    fb = sum(1 for _, l in on if any("mtp_not_used_ar_fallback" in ANSI.sub("", x) for x in l))
    pos_missing = sum(1 for r, l in spec if (r.get("drafted") or 0) > 0 and accept_info(l) is None
                      and not any("mtp_legacy_bypass_entered" in ANSI.sub("", x) for x in l))
    ok = bool(on) and all((r.get("drafted") or 0) > 0 for r in need) and off_fired == 0 and fb == 0 and pos_missing == 0
    return (f"VLC MTPLEG leg={leg} reqs={len(on)} need={len(need)} fired={fired} off_fired={off_fired} drafted={d} "
            f"accepted={a} rate={rate_text(d, a)} fallback={fb} ok={int(ok)}"), ok


def field_of(line, key):
    """Value of `key=<value>` in a log line (ANSI stripped, optional quotes removed); None when absent."""
    m = re.search(rf"(?<!\w){key}=\"?([-\w.]+)\"?", ANSI.sub("", line))
    return m.group(1) if m else None


def accept_info(lines):
    """Fields of the first `mtp_step_accept_rate` line (state.rs): rounds_total, rounds_step0_survived,
    rounds_step1_survived and draft_size (ints; draft_size None for the legacy-bypass line, which carries none); None when
    no such line."""
    for line in lines:
        if "mtp_step_accept_rate" in line:
            vals = {k: field_of(line, k) for k in ("rounds_total", "rounds_step0_survived", "rounds_step1_survived", "draft_size")}
            if None in (vals["rounds_total"], vals["rounds_step0_survived"], vals["rounds_step1_survived"]):
                continue
            return {k: (int(v) if v is not None else None) for k, v in vals.items()}
    return None


def pos_line(tag, lines):
    """`VLC MTPPOS` line of a request window, None when it holds no accept line."""
    info = accept_info(lines)
    if info is None:
        return None
    ds = "na" if info["draft_size"] is None else info["draft_size"]
    return (f"VLC MTPPOS tag={tag} rounds={info['rounds_total']} step0={info['rounds_step0_survived']} "
            f"step1={info['rounds_step1_survived']} draft_size={ds}")


def delta_info(lines):
    """[{mtp_delta, session_delta, branch}] of the `mtp_prefill_mrope_delta` log lines (None for a missing field)."""
    out = []
    for line in lines:
        if "mtp_prefill_mrope_delta" in line:
            md, sd = field_of(line, "mtp_delta"), field_of(line, "session_delta")
            out.append({"mtp_delta": int(md) if md and md.lstrip("-").isdigit() else None,
                        "session_delta": int(sd) if sd and sd.lstrip("-").isdigit() else None,
                        "branch": field_of(line, "branch")})
    return out


def delta_check(leg, tag, cls, lines, colds, clip):
    """(line, equal) of `VLC MTPDELTA` for one MTP-on request, judged by its own classification: cls cold -> branch cold and
    mtp_delta == session_delta < 0 (the first such request of the clip sets colds[clip]); cls hit -> a skip or warm branch
    and mtp_delta == colds[clip]; any other cls, or a hit with no clip cold delta, is not equal."""
    na = lambda v: "na" if v is None else v
    infos = delta_info(lines)
    d = infos[0] if infos else {"mtp_delta": None, "session_delta": None, "branch": None}
    md, sd, br = d["mtp_delta"], d["session_delta"], d["branch"]
    if cls == "cold":
        equal = br == "cold" and md is not None and md == sd and md < 0
        if equal:
            colds.setdefault(clip, md)
        cold_text = "na"
    else:
        cold = colds.get(clip)
        equal = cls == "hit" and cold is not None and br in HIT_BRANCHES and md == cold
        cold_text = na(cold)
    equal = bool(equal) and bool(infos)
    return (f"VLC MTPDELTA leg={leg} tag={tag} cls={cls} branch={na(br)} mtp_delta={na(md)} session_delta={na(sd)} "
            f"cold_delta={cold_text} equal={int(equal)}"), equal


def spectie_line(forks, replies, equal):
    """(line, ok) of the run-level MTP-on share: with fewer than SPEC_SHARE_MIN_REPLIES distinct replies there is no rule;
    else at least SPEC_MIN_EQUAL reply must be EQUAL."""
    need = 0 if replies < SPEC_SHARE_MIN_REPLIES else SPEC_MIN_EQUAL
    ok = equal >= need
    return f"VLC SPECTIE near_tie={forks} replies={replies} equal={equal} need_equal={need} ok={int(ok)}", ok


def delta_of(lines):
    """mtp_delta values of the `mtp_prefill_mrope_delta` log lines."""
    out = []
    for line in lines:
        if "mtp_prefill_mrope_delta" in line:
            m = re.search(r"mtp_delta=(-?\d+)", ANSI.sub("", line))
            out.append(int(m.group(1)) if m else None)
    return out


def route_summary(pool, video, image, text, mk=()):
    """(line, ok) of the route canary; video / image / text = (reply, log lines) of the MTP-on request of each media kind."""
    def count(lines, key):
        return sum(key in ANSI.sub("", l) for l in lines)

    def fired(r):
        return int((r.get("drafted") or 0) > 0)

    def one_delta(lines):
        d = delta_of(lines)
        return d[0] if len(d) == 1 else None

    (vr, vl), (ir, il), (tr, tl) = video, image, text
    v_ar, v_fb, v_leg = (count(vl, k) for k in ("video_route_ar", "mtp_not_used_ar_fallback", "mtp_legacy_bypass_entered"))
    v_d, i_d, t_d = one_delta(vl), one_delta(il), one_delta(tl)
    vi = delta_info(vl)
    v_sd, v_br = (vi[0]["session_delta"], vi[0]["branch"]) if len(vi) == 1 else (None, None)
    route = "legacy" if count(il, "mtp_legacy_bypass_entered") else "scheduler"
    sane = all(r["status"] == 200 and r["finish"] in FINISH_OK and not has_leak(r["text"], mk) for r in (vr, ir, tr))
    ok = (pool == 1 and fired(vr) and v_ar == v_fb == v_leg == 0 and v_d is not None and v_d < 0 and v_br == "cold" and v_d == v_sd and fired(ir)
          and fired(tr) and t_d in (0, None) and sane)
    na = lambda v: "na" if v is None else v
    return (f"VLC MTPROUTE pool={pool} video_fired={fired(vr)} video_ar={v_ar} video_fallback={v_fb} video_legacy={v_leg} "
            f"video_delta={na(v_d)} video_session_delta={na(v_sd)} video_branch={na(v_br)} image_fired={fired(ir)} image_route={route} image_delta={na(i_d)} "
            f"text_fired={fired(tr)} text_delta={na(t_d)} ok={int(bool(ok))}"), bool(ok)


def has_leak(text, mk):
    return any(m and m in (text or "") for m in mk)


def has_rep(text, n=4, times=8):
    """True when one n-gram of whitespace words occurs at least `times` times."""
    w = (text or "").split()
    return bool(w) and max(Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1)).values(), default=0) >= times


def classify(radix_hit, snap, seg_start, seg_end):
    """'hit' (replay starts at or past the envelope end), 'midenv' (inside it), 'cold' (at or before its start): snap only."""
    if not radix_hit or snap <= seg_start:
        return "cold"
    return "hit" if snap >= seg_end else "midenv"


def seg_from_lines(lines):
    """(start, end) of the last `video_admitted` log line (envelope_start / envelope_len); (0, 0) when absent."""
    for line in reversed(lines):
        if "video_admitted" in line:
            line = ANSI.sub("", line)
            s, n = re.search(r"envelope_start=(\d+)", line), re.search(r"envelope_len=(\d+)", line)
            if s and n:
                return int(s.group(1)), int(s.group(1)) + int(n.group(1))
    return 0, 0


def pieces_of(lines):
    return [p for req in parse_trace(lines) for p in req]


def seg_from_pieces(pieces):
    """Envelope span of a splice trace (image requests): min start, max end."""
    return (min((p["abs_start"] for p in pieces), default=0), max((p["abs_start"] + p["len"] for p in pieces), default=0))


def coord_ok(seg, pieces, prompt_tokens):
    """The splice pieces of the off request lie inside seg and seg_end <= prompt_tokens (the envelope ends inside the prompt)."""
    s, e = seg
    return bool(pieces) and e > 0 and e <= prompt_tokens and all(s <= p["abs_start"] and p["abs_start"] + p["len"] <= e for p in pieces)


def make_pair(leg, clip, ref, test, seg, seg_src, *, count_hit, hit_classes=("hit",), ref_name="off", verdict=None,
              allowed_src=("off",), mk=None, extra_why=(), reach=None, finish_ok=FINISH_OK, fork=None):
    """One compared pair: verdict, hit classification (snap only), integrity reasons, leak / rep. A spec NEAR_TIE pair is
    exempt from finish equality (text after a fork has no base reference) but the MTP-on finish must end sanely
    (`finish_exempt`); an EQUAL pair and a pair of two MTP-on replies still need equal finish."""
    mk = markers() if mk is None else mk
    v, fd = verdict if verdict is not None else compare(ref, test)
    if v == "EQUAL" and ref["text"] != test["text"]:
        v, fd = "DIVERGE", 0
        text_mismatch = True
    else:
        text_mismatch = False
    cls = classify(test["radix_hit"], test["snap"], seg[0], seg[1])
    why = list(extra_why) + (["text-mismatch"] if text_mismatch else [])
    for who, r in (("ref", ref), ("test", test)):
        if r["status"] != 200:
            why.append(f"{who}-status={r['status']}")
        elif r["finish"] not in finish_ok:
            why.append(f"{who}-finish={r['finish']}")
    if ref["prompt_tokens"] != test["prompt_tokens"]:
        why.append(f"prompt_tokens {ref['prompt_tokens']}!={test['prompt_tokens']}")
    if seg[1] == 0:
        why.append("seg_end=0")
    if seg_src not in allowed_src:
        why.append(f"seg_src={seg_src}")
    if ref_name == "off" and ref["radix_hit"]:
        why.append("off-request-hit")
    if test["radix_hit"] and test["snap"] + test["replayed"] != test["prompt_tokens"]:
        why.append(f"snap+replayed {test['snap'] + test['replayed']}!=prompt_tokens {test['prompt_tokens']}")
    spec = int(bool(test.get("mtp_on")) and not ref.get("mtp_on"))
    tie = bool(spec) and v == "NEAR_TIE"
    finish_exempt = None
    if (ref.get("mtp_on") or test.get("mtp_on")) and ref["finish"] != test["finish"]:  # stop decision of every accepted draft
        if not tie:
            why.append(f"finish {ref['finish']}!={test['finish']}")
        else:
            finish_exempt = f"{ref['finish']}/{test['finish']}"
            if test["finish"] == "stop":
                if not (FINISH_END_RE.search(test["text"].rstrip()) and (test.get("completion_tokens") or 0) > fd):
                    why.append(f"finish-exempt {finish_exempt} unterminated")
            elif test["finish"] == "length":
                if test.get("completion_tokens") != MAX_TOKENS:
                    why.append(f"finish-exempt {finish_exempt} short")
    if MIN_PROMPT_TOKENS and min(ref["prompt_tokens"], test["prompt_tokens"]) < MIN_PROMPT_TOKENS:
        why.append("short-prompt")
    tie_margin = margin(ref["toks"][fd]) if spec and v == "NEAR_TIE" and 0 <= fd < len(ref["toks"]) else None
    pick = None
    if tie_margin is not None:  # a reply with reasoning carries logprobs for its content tokens only
        src = (test.get("content") or "") if ref.get("reasoning") else test["text"]
        acc = "".join(t[0] for t in ref["toks"][:fd])
        pick = tie_pick(ref["toks"][fd], src[len(acc):])
    stop = int(bool(spec) and ref["finish"] in STOP_FINISH and test["finish"] in STOP_FINISH and v == "EQUAL"
               and (test.get("drafted") or 0) > 0)
    tie_key = (clip, fd, test["text"]) if tie else None
    rep = int(has_rep(test["text"]) or has_rep(ref["text"]) or (tie and has_char_rep(test["text"])))
    return {"spec": spec, "stop": stop, "fork": fork, "tie_margin": tie_margin, "reach": reach, "tie_key": tie_key,
            "pick_rank": pick[1] if pick else None, "pick_gap": pick[2] if pick else None,
            "reply_key": (clip, test["text"]) if spec and leg not in SHARE_EXEMPT_LEGS and test["text"].strip() else None,
            "finish_exempt": finish_exempt, "leg": leg, "clip": clip, "ref": ref_name, "verdict": v, "first_diff": fd, "cls": cls,
            "hit": int(cls == "hit"), "hit_ok": int(count_hit and cls in hit_classes), "snap": test["snap"], "kv": test["kv"],
            "replayed": test["replayed"], "prompt_tokens": test["prompt_tokens"], "seg": seg, "seg_src": seg_src,
            "leak": int(has_leak(test["text"], mk) or has_leak(ref["text"], mk)),
            "rep": rep, "why": why,
            "falsehit": int(test["kv"] > seg[0]),
            "comparable": int(any(t[0] for t in ref["toks"]) and any(t[0] for t in test["toks"]) and ref["text"] != test["text"])}


def pair_line(p):
    line = pair_line_base(p)
    if p.get("tie_margin") is not None:
        line += f" margin={p['tie_margin']:.3f} fork={p['first_diff']}"
        if p.get("pick_rank") is not None:
            line += f" pick_rank={p['pick_rank']} pick_gap={p['pick_gap']:.3f}"
    if p.get("finish_exempt"):
        line += f" finish_exempt={p['finish_exempt']}"
    if p.get("reach") is not None:
        line += f" reach_reply={p['reach']}"
    if p.get("fork"):
        line += f" fork_char={p['fork'][0]} region={p['fork'][1]}"
    return line


def pair_line_base(p):
    return (f"VLC PAIR leg={p['leg']} clip={p['clip']} ref={p['ref']} hit={p['hit']} snap={p['snap']} kv={p['kv']} "
            f"replayed={p['replayed']} prompt_tokens={p['prompt_tokens']} seg={p['seg'][0]}-{p['seg'][1]} "
            f"seg_src={p['seg_src']} verdict={p['verdict']} first_diff={p['first_diff']}")


def summarize(leg, pairs, want_hits, extra_ok=True, with_falsehit=False):
    """(line, ok) of a leg: diverge 0, other near_tie <= max(1, pairs // 10), leak 0, rep 0, hits == want_hits, no integrity reason.
    near_tie counts one per fork: spec pairs sharing a (clip, first_diff, text) key count once, other pairs once each. Spec
    forks are judged per fork and by the run-level SPECTIE share, not by the leg cap."""
    n = len(pairs)
    cnt = Counter(p["verdict"] for p in pairs)
    keys = {p["tie_key"] for p in pairs if p.get("tie_key") is not None}
    other = sum(1 for p in pairs if p["verdict"] == "NEAR_TIE" and p.get("tie_key") is None)
    cnt["NEAR_TIE"] = len(keys) + other
    hits = sum(p["hit_ok"] for p in pairs)
    leak, rep = sum(p["leak"] for p in pairs), sum(p["rep"] for p in pairs)
    falsehit = sum(p["falsehit"] for p in pairs)
    ok = (n > 0 and cnt["DIVERGE"] == 0 and other <= max(1, n // 10) and leak == 0 and rep == 0
          and hits == want_hits and not any(p["why"] for p in pairs) and extra_ok and not (with_falsehit and falsehit))
    line = (f"VLC LEG leg={leg} pairs={n} equal={cnt['EQUAL']} near_tie={cnt['NEAR_TIE']} diverge={cnt['DIVERGE']} "
            f"hits={hits} want_hits={want_hits} leak={leak} rep={rep}" + (f" falsehit={falsehit}" if with_falsehit else "")
            + f" ok={int(ok)}")
    return line, ok


def control_summary(pairs):
    """(line, ok): both control pairs DIVERGE with first_diff < CONTROL_MAX_FIRST_DIFF (the compared window is content-sensitive); each pair also needs non-blank token strings and differing texts."""
    div = sum(1 for p in pairs if p["verdict"] == "DIVERGE")
    ok = len(pairs) == 2 and all(p["verdict"] == "DIVERGE" and 0 <= p["first_diff"] < CONTROL_MAX_FIRST_DIFF
                                 and p["comparable"]
                                 and not any(w.startswith(("ref-status", "test-status", "seg_end")) for w in p["why"])
                                 for p in pairs)
    return f"VLC CONTROL pairs={len(pairs)} diverge={div} ok={int(ok)}", ok


# --- run context -------------------------------------------------------------------------------------------------------

class Ctx:
    mtp = False  # MTP mode (--mtp-gguf given): every request without `engine.disable_mtp` is an MTP-on request
    spec_tie_keys = frozenset()  # distinct fork keys over the whole run
    spec_ties = 0  # MTP-on vs base NEAR_TIE pairs over all legs
    spec_eq_replies = frozenset()  # distinct MTP-on replies (clip, text) with an EQUAL pair
    spec_fork_replies = frozenset()  # distinct MTP-on replies (clip, text) with a NEAR_TIE pair
    short_prompt = 0  # pairs with reason `short-prompt`
    stop_pairs = 0  # EQUAL drafting stop / tool_calls pairs over all legs (VLC MTPSTOP)

    def __init__(self, a, srv, manifest, clips, short):
        self.a, self.srv, self.manifest, self.clips, self.short = a, srv, manifest, clips, short
        self.mtp = bool(getattr(a, "mtp_gguf", None)) or bool(getattr(a, "mtp_embedded", False))
        self.leg_replies = []
        self.mk = markers()
        self.fix = Path(a.fixtures)
        self.out = Path(a.out)
        self.ids_path = self.out / "ids.jsonl"
        self.coord = {}
        self.n = 0
        self._cache = {}
        self.last_resp = None
        self.dead = False

    @property
    def ref_extras(self):
        """Per-request extras of a reference request: radix off, plus MTP off in MTP mode."""
        return {**RADIX_COLD_EXTRAS, "engine.disable_mtp": "1"} if self.mtp else RADIX_COLD_EXTRAS

    @property
    def colds(self):
        """Cold mtp_delta per clip (the first cold-classified request of the clip in the run, any leg)."""
        return self.__dict__.setdefault("_colds", {})

    def delta_for(self, leg, tag, clip, test, seg, lines):
        """MTP mode, MTP-on `test` of its own window `lines`: prints `VLC MTPDELTA` judged by the request's own
        classification; returns the pair reasons ([] when equal or not an MTP-on request)."""
        if not (self.mtp and test.get("mtp_on")):
            return []
        cls = classify(test["radix_hit"], test["snap"], seg[0], seg[1])
        line, equal = delta_check(leg, tag, cls, lines, self.colds, clip)
        print(line, flush=True)
        return [] if equal else [f"delta-{tag}"]

    def clip(self, row):
        if row["name"] + row["profile"] not in self._cache:
            self._cache[row["name"] + row["profile"]] = load_clip(self.fix, row)
        return self._cache[row["name"] + row["profile"]]

    def settle(self, m, want, count=1):
        """Server log lines of the request since index m; bounded wait (at most 20 polls) until `want` appears `count` times."""
        for _ in range(20):
            lines = self.srv.snapshot()[m:]
            if not want or sum(want in l for l in lines) >= count:
                return lines
            time.sleep(0.25)
        return self.srv.snapshot()[m:]

    def ask(self, messages, tag, extras=None, thinking=False, want=None, waits=None, max_tokens=None, tools=None):
        """(reply, log lines of the request). `want` = log substring awaited (video_admitted / vit_splice_rows).
        `thinking=None` omits the template key; a drafting MTP-on reply also settles on its `mtp_step_accept_rate` line
        (logged at slot finalize, after the reply) and prints `VLC MTPPOS`.
        Thinking is off: the server attaches logprobs to content tokens only (state.rs emit_token_text_with_logprobs,
        reasoning tokens carry none), so a thinking-on reply of MAX_TOKENS reasoning tokens has an empty token list."""
        self.n += 1
        kw = {"extras": extras} if extras else {}
        if tools:
            kw["tools"] = tools
        mtp_on = self.mtp and "engine.disable_mtp" not in (extras or {})
        if not mtp_on:  # the engine drops logprobs on an MTP-active request, so an MTP-on request does not ask for them
            kw.update(logprobs=True, top_logprobs=5 if self.mtp else 2)
        body = me_client.chat_body(messages, request_id=f"vlc-{self.n}-{tag}", enable_thinking=thinking, temperature=0,
                                   max_tokens=max_tokens or MAX_TOKENS, **kw)
        m = len(self.srv.snapshot())
        status, resp = me_client.http_json(self.srv.base + "/v1/chat/completions", body)
        r = reply_from(status, resp, mtp_on)
        print(resp_line(f"vlc-{self.n}-{tag}", r), flush=True)
        if mtp_on:
            print(mtp_line(f"vlc-{self.n}-{tag}", r), flush=True)
        self.last_resp = resp
        if waits:  # several (log substring, count) waits one after the other
            for w, c in waits:
                lines = self.settle(m, w, c)
        else:
            lines = self.settle(m, want)
        if mtp_on and (r.get("drafted") or 0) > 0:
            lines = self.settle(m, "mtp_step_accept_rate")
            pos = pos_line(f"vlc-{self.n}-{tag}", lines)
            if pos:
                print(pos, flush=True)
        self.leg_replies.append((r, lines))
        return r, lines

    def ask_mix(self, messages, tag, extras, n_video, n_image):
        """Like `ask`, waiting for n_video `video_admitted` lines, then n_video + n_image `vit_splice_rows` lines (none when 0)."""
        waits = ([("video_admitted", n_video)] if n_video else []) + ([("vit_splice_rows", n_video + n_image)] if n_video + n_image else [])
        return self.ask(messages, tag, extras, waits=waits)

    def ask_off(self, messages, tag, clip, thinking=False, max_tokens=None):
        """Reference request (radix off, MTP off in MTP mode): (reply, seg); records the coordinate check of the clip."""
        r, lines = self.ask(messages, tag + "-off", self.ref_extras, thinking, want="video_admitted", max_tokens=max_tokens)
        seg = seg_from_lines(lines)
        self.coord[clip] = self.coord.get(clip, True) and coord_ok(seg, pieces_of(lines), r["prompt_tokens"])
        return r, seg

    def stream(self, messages, tag):
        self.n += 1
        body = me_client.chat_body(messages, request_id=f"vlc-{self.n}-{tag}", enable_thinking=False, temperature=0,
                                   max_tokens=MAX_TOKENS, stream_options={"include_usage": True})
        m = len(self.srv.snapshot())
        try:
            status, chunks = me_client.http_sse(self.srv.base + "/v1/chat/completions", body)
        except urllib.error.HTTPError as e:
            status, chunks = e.code, []
        r = assemble_stream(status, chunks, self.mtp)
        print(resp_line(f"vlc-{self.n}-{tag}", r), flush=True)
        if self.mtp:
            print(mtp_line(f"vlc-{self.n}-{tag}", r), flush=True)
        lines = self.settle(m, None)
        if self.mtp and (r.get("drafted") or 0) > 0:
            lines = self.settle(m, "mtp_step_accept_rate")
            pos = pos_line(f"vlc-{self.n}-{tag}", lines)
            if pos:
                print(pos, flush=True)
        self.leg_replies.append((r, lines))
        return r

    def pair(self, leg, clip, ref, test, seg, **kw):
        p = make_pair(leg, clip, ref, test, seg, kw.pop("seg_src", "off"), mk=self.mk, **kw)
        self.emit(p)
        return p

    @staticmethod
    def emit(p):
        print(pair_line(p), flush=True)
        if p["why"]:
            print(f"VLC PAIRFAIL leg={p['leg']} clip={p['clip']} reasons={';'.join(p['why'])}", flush=True)

    def alive(self, leg):
        """True while the server process runs; else prints VLC SERVER-DIED once and latches `dead` (the run stops after this leg).
        After the latch it returns False and prints nothing."""
        if self.dead:
            return False
        code = self.srv.proc.poll()
        if code is not None:
            print(f"VLC SERVER-DIED leg={leg} code={code}", flush=True)
            self.dead = True
        return code is None

    def mix_ask(self, leg):
        """`ask(messages, radix_on) -> (reply, spans, pieces)` for conv_pairs: the radix-off request reads the media spans
        (video_admitted lines + image pad runs of the dumped ids) and splice pieces; a radix-on request waits for nothing."""
        def ask(messages, radix_on):
            if radix_on:
                r, _ = self.ask(messages, leg + "-on")
                return r, [], []
            nv, ni = count_media(messages)
            r, lines = self.ask_mix(messages, leg + "-off", self.ref_extras, nv, ni)
            spans = media_spans(video_spans_from_lines(lines), image_runs(last_ids(self.ids_path)))
            return r, spans, pieces_of(lines)
        return ask

    def finish(self, leg, pairs, want_hits, **kw):
        if self.mtp:
            mline, mok = mtp_leg_line(leg, self.leg_replies)
            print(mline, flush=True)
            kw["extra_ok"] = kw.get("extra_ok", True) and mok
            self.spec_tie_keys = self.spec_tie_keys | {p["tie_key"] for p in pairs if p.get("tie_key") is not None}
            self.spec_ties = len(self.spec_tie_keys)
            self.spec_eq_replies = self.spec_eq_replies | {p["reply_key"] for p in pairs
                                                           if p.get("reply_key") is not None and p["verdict"] == "EQUAL"}
            self.spec_fork_replies = self.spec_fork_replies | {p["reply_key"] for p in pairs
                                                               if p.get("reply_key") is not None and p["verdict"] == "NEAR_TIE"}
            self.stop_pairs += sum(p.get("stop", 0) for p in pairs)
        self.short_prompt += sum(1 for p in pairs if "short-prompt" in p["why"])
        line, ok = summarize(leg, pairs, want_hits, **kw)
        print(line, flush=True)
        return ok


def ids_groups(path):
    """Temporal groups (a vision_start directly followed by `<|video_pad|>`) of the last dumped prompt; -1 when unreadable."""
    try:
        lines = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        ids = lines[-1]["ids"]
    except (OSError, ValueError, KeyError, IndexError):
        return -1
    return sum(1 for i, t in enumerate(ids[:-1]) if t == VISION_START and ids[i + 1] == VIDEO_PAD)


# --- legs --------------------------------------------------------------------------------------------------------------

def leg_canary(x):
    c = x.clip(x.clips[0])
    img = next(r for r in me_client.read_fixture_table(x.out / "fixtures-img") if r["name"] == "img1024")
    r_img, _ = x.ask([me_client.image_message(img["path"], img["prompt"])], "canary-img", x.ref_extras)
    r_vid, _ = x.ask([video_message(clip_part(c), x.manifest["prompts"]["caption"])], "canary-vid", x.ref_extras)
    groups, want = ids_groups(x.ids_path), len(c["frames"]) // 2
    off_hit = int(r_img["radix_hit"] or r_vid["radix_hit"])
    good = (r_img["status"] == r_vid["status"] == 200 and r_img["finish"] in FINISH_OK and r_vid["finish"] in FINISH_OK
            and not has_leak(r_img["text"], x.mk) and not has_leak(r_vid["text"], x.mk) and groups == want and not off_hit)
    print(f"VLC CANARY groups={groups} want_groups={want} radix_off_hit={off_hit} ok={int(good)}", flush=True)
    return good


def leg_control(x):
    if len(x.short) < 2:
        print("VLC CONTROL pairs=0 diverge=0 ok=0", flush=True)
        return False
    c1, c2 = x.clip(x.short[0]), x.clip(x.short[1])
    cap = x.manifest["prompts"]["caption"]
    ref, seg = x.ask_off([video_message(clip_part(c1), cap)], "ctl1", c1["name"])
    pairs = []
    for label, part in ((c2["name"], clip_part(c2)), (c1["name"] + "-reversed", clip_part(c1, urls=c1["urls"][::-1]))):
        other, _ = x.ask([video_message(part, cap)], "ctl-" + label, x.ref_extras)
        pairs.append(x.pair("control", label, ref, other, seg, count_hit=False))
    line, ok = control_summary(pairs)
    print(line, flush=True)
    return ok


def clip_key(c):
    return c["name"] + c.get("profile", "")


def cold_reasons(mtp, cold, seg):
    """MTP mode: the request meant to be radix-cold must classify cold (a hit there would make the pair prove nothing)."""
    return ["cold-not-cold"] if mtp and classify(cold["radix_hit"], cold["snap"], seg[0], seg[1]) != "cold" else []


def leg_radix(x):
    pairs = []
    for row in x.clips:
        c = x.clip(row)
        msg = [video_message(clip_part(c), x.manifest["prompts"]["caption"])]
        off, seg = x.ask_off(msg, "radix", c["name"])
        cold, cold_lines = x.ask(msg, "radix-cold")
        hit, hit_lines = x.ask(msg, "radix-hit")
        key = clip_key(c)
        cold_why = x.delta_for("radix", "radix-cold", key, cold, seg, cold_lines)  # before the hit: it sets the clip cold delta
        hit_why = x.delta_for("radix", "radix-hit", key, hit, seg, hit_lines)
        pairs.append(x.pair("radix", c["name"], off, cold, seg, count_hit=False,
                            extra_why=cold_reasons(x.mtp, cold, seg) + cold_why))
        hc = compare(cold, hit)
        extra = [f"hit-vs-cold=DIVERGE@{hc[1]}"] if hc[0] == "DIVERGE" else []
        if x.mtp and cold["finish"] != hit["finish"]:
            extra.append(f"hit-vs-cold finish {cold['finish']}!={hit['finish']}")
        pairs.append(x.pair("radix", c["name"], off, hit, seg, count_hit=True, extra_why=extra + hit_why))
    return x.finish("radix", pairs, len(x.clips))


def leg_prefix(x):
    """Per clip: prime (caption), reference, then the detail prompt as a shared-prefix hit. In MTP mode a radix-off MTP-on
    cold request of the detail prompt is also sent: it is compared to the reference as its own pair, and the hit must equal
    it exactly (a forgiven fork is then always an MTP-vs-base tie, never a radix-hit effect)."""
    pairs = []
    for row in x.clips:
        c = x.clip(row)
        prime, prime_lines = x.ask([video_message(clip_part(c), x.manifest["prompts"]["caption"])], "prefix-prime")
        msg = [video_message(clip_part(c), x.manifest["prompts"]["detail"])]
        off, seg = x.ask_off(msg, "prefix", c["name"])
        if x.mtp:
            tag = "prefix-cold"
            cold, cold_lines = x.ask(msg, tag, RADIX_COLD_EXTRAS)
        test, test_lines = x.ask(msg, "prefix-hit")
        why = x.delta_for("prefix", "prefix-prime", clip_key(c), prime, seg, prime_lines)
        if x.mtp:
            cold_why = x.delta_for("prefix", tag, clip_key(c), cold, seg, cold_lines)
            pairs.append(x.pair("prefix", c["name"], off, cold, seg, count_hit=False,
                                extra_why=cold_reasons(x.mtp, cold, seg) + cold_why))
            hc = compare(cold, test)
            if hc[0] == "DIVERGE":
                why = why + [f"hit-vs-cold=DIVERGE@{hc[1]}"]
            if cold["finish"] != test["finish"]:
                why = why + [f"hit-vs-cold finish {cold['finish']}!={test['finish']}"]
        why = why + x.delta_for("prefix", "prefix-hit", clip_key(c), test, seg, test_lines)
        pairs.append(x.pair("prefix", c["name"], off, test, seg, count_hit=True, extra_why=why))
    return x.finish("prefix", pairs, len(x.clips))


def leg_neardup(x):
    if len(x.short) < 2:
        print("VLC LEG leg=neardup pairs=0 equal=0 near_tie=0 diverge=0 hits=0 want_hits=0 leak=0 rep=0 falsehit=0 ok=0", flush=True)
        return False
    c1, c2 = x.clip(x.short[0]), x.clip(x.short[1])
    cap = x.manifest["prompts"]["caption"]
    x.ask([video_message(clip_part(c1), cap)], "neardup-prime")
    pairs = []
    for name, part in near_dup_variants(c1, c2):
        msg = [video_message(part, cap)]
        off, seg = x.ask_off(msg, "nd-" + name, c1["name"])
        test, _ = x.ask(msg, "nd-" + name)
        pairs.append(x.pair("neardup", c1["name"] + "-" + name, off, test, seg, count_hit=True))
    return x.finish("neardup", pairs, 0, with_falsehit=True)


def leg_midenv(x):
    pairs = []
    for row in x.clips:
        c = x.clip(row)
        x.ask([video_message(clip_part(c), x.manifest["prompts"]["caption"])], "midenv-prime")
        for k, text in enumerate(MID_TEXTS):
            msg = [video_message(clip_part(c), text)]
            off, seg = x.ask_off(msg, f"midenv{k}", c["name"])
            test, _ = x.ask(msg, f"midenv{k}-hit")
            pairs.append(x.pair("midenv", c["name"], off, test, seg, count_hit=True, hit_classes=("hit", "midenv")))
    reached = sum(1 for p in pairs if p["cls"] == "midenv")
    print(f"VLC MIDENV pairs={len(pairs)} reached={reached}", flush=True)
    return x.finish("midenv", pairs, 2 * len(x.clips))


def leg_multiturn(x):
    pairs = []
    for row in x.clips:
        c = x.clip(row)
        first = video_message(clip_part(c), x.manifest["prompts"]["caption"])
        t1, _ = x.ask([first], "mt-1")
        msgs = [first, {"role": "assistant", "content": t1.get("content") or "(no answer)"},
                {"role": "user", "content": FOLLOWUP}]
        off, seg = x.ask_off(msgs, "mt-2", c["name"])
        test, test_lines = x.ask(msgs, "mt-2-hit")
        pairs.append(x.pair("multiturn", c["name"], off, test, seg, count_hit=True,
                            reach=int(test["snap"] > t1["prompt_tokens"]) if test.get("mtp_on") else None))
        x.delta_for("multiturn", "mt-2-hit", clip_key(c), test, seg, test_lines)  # information only
    return x.finish("multiturn", pairs, len(x.clips))


def leg_stream(x):
    pairs = []
    for row in x.clips:
        c = x.clip(row)
        msg = [video_message(clip_part(c), x.manifest["prompts"]["caption"])]
        _, lines = x.ask(msg, "stream-prime", want="video_admitted")
        seg = seg_from_lines(lines)  # seg_src=cold: the cold request logs video_admitted (a hit request is never the source)
        ref, _ = x.ask(msg, "stream-ref")
        st = x.stream(msg, f"stream-{c['name']}" if x.mtp else "stream")
        st["prompt_tokens"] = st["prompt_tokens"] or ref["prompt_tokens"]
        p = x.pair("stream", c["name"], ref, st, seg, seg_src="cold", allowed_src=("cold",), count_hit=True,
                   ref_name="cold", verdict=text_verdict(ref["text"], st["text"]))
        if ref["finish"] != st["finish"] and f"finish {ref['finish']}!={st['finish']}" not in p["why"]:
            p["why"].append(f"finish {ref['finish']}!={st['finish']}")
        if x.mtp and not (st.get("drafted") or 0) > 0:
            p["why"].append("stream-not-drafted")
        print(f"VLC STREAM clip={c['name']} equal={int(p['verdict'] == 'EQUAL')} finish={st['finish']}", flush=True)
        pairs.append(p)
    return x.finish("stream", pairs, len(x.clips))


def leg_image(x):
    img = next(r for r in me_client.read_fixture_table(x.out / "fixtures-img") if r["name"] == "img1024")
    part = me_client.image_message(img["path"], "")["content"][1]
    tails = ["First, list the colours you see.", img["prompt"]]
    msgs = [[{"role": "user", "content": [part, {"type": "text", "text": FILLER + " " + t}]}] for t in tails]
    # thinking off here: the answer regex of the fixture must be reachable inside max_tokens (image leg only, same on every request)
    x.ask(msgs[0], "image-prime", thinking=False)
    pairs, regex_ok = [], True
    for k, msg in enumerate(msgs):
        off, lines = x.ask(msg, f"image{k}-off", x.ref_extras, False, want="vit_splice_rows")
        seg = seg_from_pieces(pieces_of(lines))
        test, _ = x.ask(msg, f"image{k}-hit", thinking=False)
        pairs.append(x.pair("image", "img1024", off, test, seg, count_hit=True))
        if k == 1:
            regex_ok = re.search(img["expect_regex"], test.get("content", "")) is not None
            print(f"VLC IMAGE regex_ok={int(regex_ok)}", flush=True)
    return x.finish("image", pairs, 2, extra_ok=regex_ok)


FILLER = ("Please read the following background passage carefully before you answer. A harbour town sits at the mouth of a "
          "wide river, and every morning the fishing boats leave while the mist is still lifting from the water. The baker "
          "opens her shop before dawn, and the smell of warm bread drifts along the cobbled street toward the quay. Children "
          "walk to school past the clock tower, whose bells have rung the hours for three centuries without a single "
          "interruption. In the market square, farmers arrange crates of apples, pears and late plums beside stalls selling "
          "wool, rope and polished brass lamps. Now look at the image that precedes this passage and respond to the final "
          "request below.")


# --- mixed video / image conversation legs (mixvi, twovid, multiimg, mixcap) --------------------------------------------

def video_spans_from_lines(lines):
    """Sorted [(start, end)] of EVERY `video_admitted` line (envelope_start, envelope_start + envelope_len)."""
    out = []
    for line in lines:
        if "video_admitted" in line:
            line = ANSI.sub("", line)
            s, n = re.search(r"envelope_start=(\d+)", line), re.search(r"envelope_len=(\d+)", line)
            if s and n:
                out.append((int(s.group(1)), int(s.group(1)) + int(n.group(1))))
    return sorted(out)


def image_runs(ids, pad=IMAGE_PAD):
    """[(start, end)] of the maximal runs of the image pad id in a prompt id list."""
    out, start = [], None
    for i, t in enumerate(ids):
        if t == pad and start is None:
            start = i
        elif t != pad and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(ids)))
    return out


def last_ids(path):
    """Ids of the last dumped prompt; [] when unreadable."""
    try:
        lines = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        return list(lines[-1]["ids"])
    except (OSError, ValueError, KeyError, IndexError):
        return []


def media_spans(video_spans, image_spans):
    """[(kind, start, end)] of both kinds merged, sorted by start."""
    return sorted([("video", s, e) for s, e in video_spans] + [("image", s, e) for s, e in image_spans], key=lambda x: x[1])


def required_end(spans, n_before):
    """End of span n_before - 1; with n_before == 0 (turn 1: every item is in the last user message) the end of the LAST span,
    never 0 for a non-empty request. 0 only when there are no spans (the pair then fails with `seg_end=0`)."""
    if not spans:
        return 0
    return spans[n_before - 1][2] if n_before > 0 else spans[-1][2]


def media_ok(spans, n_video, n_image, pieces):
    """Reasons ([] = ok): media-count, coord (a splice piece outside every span), coord-empty <kind>:<i> (a span without a
    splice piece; i = index within its kind), overlap."""
    why = []
    nv, ni = sum(1 for k, _, _ in spans if k == "video"), sum(1 for k, _, _ in spans if k == "image")
    if (nv, ni) != (n_video, n_image):
        why.append(f"media-count v={nv}/{n_video} i={ni}/{n_image}")
    if any(not any(s <= p["abs_start"] and p["abs_start"] + p["len"] <= e for _, s, e in spans) for p in pieces):
        why.append("coord")
    seen = Counter()
    for kind, s, e in spans:
        if not any(s <= p["abs_start"] and p["abs_start"] + p["len"] <= e for p in pieces):
            why.append(f"coord-empty {kind}:{seen[kind]}")
        seen[kind] += 1
    if any(spans[i][1] < spans[i - 1][2] for i in range(1, len(spans))):
        why.append("overlap")
    return why


def count_media(messages):
    """(videos, images) over the content parts of all messages."""
    parts = [p for m in messages if isinstance(m.get("content"), list) for p in m["content"]]
    return (sum(1 for p in parts if p.get("type") == "video_frames"), sum(1 for p in parts if p.get("type") == "image_url"))


def user_message(media, text):
    """Media parts first, then the text (media = [(kind, name, part)])."""
    return {"role": "user", "content": [part for _, _, part in media] + [{"type": "text", "text": text}]}


def conv_pairs(leg, turns, ask, mk=None):
    """Pairs and `VLC MIXQA` lines of a conversation. turns = [(media [(kind, name, part)], question, regex or None)];
    ask(messages, radix_on) -> (reply, spans, pieces). Each turn: radix-off request, then radix-on with the same messages;
    the history of the next turn carries the radix-on reply content. After the last turn the whole conversation is sent
    once more radix-on (replay)."""
    pairs, qa, hist, n_before, prev_pt = [], [], [], 0, 0
    off = on = spans = None
    msgs = []
    for k, (media, question, regex) in enumerate(turns, 1):
        msgs = hist + [user_message(media, question)]
        off, spans, pieces = ask(msgs, False)
        on, _, _ = ask(msgs, True)
        nv, ni = count_media(msgs)
        why = media_ok(spans, nv, ni, pieces)
        names = [n for kind, n, _ in media if kind == "image"]
        if regex is not None and any(re.search(regex, r.get("content", "")) is None for r in (on, off)):
            why.append(f"regex-{names[0] if names else 'turn%d' % k}")
        first = spans[0][1] if spans else 0
        reach = int(on["snap"] > prev_pt) if on.get("mtp_on") and k >= 2 else None
        pairs.append(make_pair(leg, f"turn{k}", off, on, (first, required_end(spans, n_before)), "off", count_hit=k >= 2,
                               extra_why=why, mk=mk, reach=reach))
        prev_pt = on["prompt_tokens"]
        qa.append(f"VLC MIXQA leg={leg} turn={k} media={','.join(f'{kind}:{n}' for kind, n, _ in media)} "
                  f"regex_ok={'na' if regex is None else int(not any(w.startswith('regex-') for w in why))}")
        hist = msgs + [{"role": "assistant", "content": on.get("content") or "(no answer)"}]
        n_before += len(media)
    replay, _, _ = ask(msgs, True)
    hv = compare(on, replay)
    extra = [f"hit-vs-first=DIVERGE@{hv[1]}"] if hv[0] == "DIVERGE" else []
    pairs.append(make_pair(leg, "replay", off, replay, (spans[0][1] if spans else 0, required_end(spans, 0)), "off",
                           count_hit=True, extra_why=extra, mk=mk))
    return pairs, qa


def mixcap_pairs(messages, n_video, n_image, ask, mk=None):
    """(pairs, radix-on reply) of the 10-media request: off vs on (not counted), then a radix-on replay (counted hit at the last media end)."""
    off, spans, pieces = ask(messages, False)
    on, _, _ = ask(messages, True)
    seg = (spans[0][1] if spans else 0, required_end(spans, 0))
    p1 = make_pair("mixcap", "ten", off, on, seg, "off", count_hit=False, extra_why=media_ok(spans, n_video, n_image, pieces), mk=mk)
    replay, _, _ = ask(messages, True)
    hv = compare(on, replay)
    p2 = make_pair("mixcap", "ten-replay", off, replay, seg, "off", count_hit=True, mk=mk,
                   extra_why=[f"hit-vs-first=DIVERGE@{hv[1]}"] if hv[0] == "DIVERGE" else [])
    return [p1, p2], on


def error_text(resp):
    return resp if isinstance(resp, str) else json.dumps(resp, ensure_ascii=False)


def count_ok_of(content):
    """Information only: the reply states five videos and five images."""
    c = content or ""
    return bool((re.search(r"\b(5|five)\s+videos?\b", c, re.I) and re.search(r"\b(5|five)\s+(images?|pictures?)\b", c, re.I))
                or re.search(r"\b(5|five)\s+(of\s+)?each\b", c, re.I))


def mixcap_line(ten_status, eleven_status, eleven_body, after, alive, count_ok):
    """(line, ok): ok = (200, 400 whose error text holds `at most 10`, 200 with finish stop|length) and a live server.
    count_ok is information only."""
    cap_msg = f"at most {MEDIA_CAP}" in error_text(eleven_body)
    ok = (ten_status == 200 and eleven_status == 400 and cap_msg and after["status"] == 200
          and after["finish"] in FINISH_OK and bool(alive))
    return (f"VLC MIXCAP ten={ten_status} eleven={eleven_status} cap_msg={int(cap_msg)} after={after['status']} "
            f"ok={int(ok)} count_ok={int(bool(count_ok))}"), ok


def image_part(path):
    return me_client.image_message(path, "")["content"][1]


def image_fixtures(x):
    return {r["name"]: r for r in me_client.read_fixture_table(x.out / "fixtures-img")}


def run_conv_leg(x, leg, turns):
    pairs, qa = conv_pairs(leg, turns, x.mix_ask(leg), mk=x.mk)
    for p in pairs:
        x.emit(p)
    for line in qa:
        print(line, flush=True)
    return x.finish(leg, pairs, 3, extra_ok=x.alive(leg))


def vid(x, row):
    c = x.clip(row)
    return ("video", c["name"], clip_part(c))


def img(x, fx, name):
    return ("image", name, image_part(fx[name]["path"]))


def leg_mixvi(x):
    fx = image_fixtures(x)
    a = vid(x, x.short[0])
    return run_conv_leg(x, "mixvi", [([a], MIX_QUESTIONS["video1"], None),
                                     ([img(x, fx, "img1024")], fx["img1024"]["prompt"], fx["img1024"]["expect_regex"]),
                                     ([a], MIX_QUESTIONS["same"], None)])


def leg_twovid(x):
    if len(x.short) < 2:
        print("VLC LEG leg=twovid pairs=0 equal=0 near_tie=0 diverge=0 hits=0 want_hits=3 leak=0 rep=0 ok=0", flush=True)
        return False
    a, b = vid(x, x.short[0]), vid(x, x.short[1])
    return run_conv_leg(x, "twovid", [([a], MIX_QUESTIONS["video1"], None), ([b], MIX_QUESTIONS["video2"], None),
                                      ([a], MIX_QUESTIONS["same"], None)])


def leg_multiimg(x):
    fx = image_fixtures(x)
    return run_conv_leg(x, "multiimg", [([img(x, fx, n)], fx[n]["prompt"], fx[n]["expect_regex"])
                                        for n in ("img256", "img576", "img256")])


def leg_mixcap(x):
    if len(x.short) < 5:
        print("VLC LEG leg=mixcap pairs=0 equal=0 near_tie=0 diverge=0 hits=0 want_hits=1 leak=0 rep=0 ok=0", flush=True)
        return False
    fx = image_fixtures(x)
    names = ("img256", "img576", "img1024", "img256", "img576")
    media = []
    for k in range(5):
        media += [vid(x, x.short[k]), img(x, fx, names[k])]
    text = {"type": "text", "text": MIX_QUESTIONS["count"]}
    parts = [p for _, _, p in media]
    ten = [{"role": "user", "content": parts + [text]}]
    ask = x.mix_ask("mixcap")
    pairs, on = mixcap_pairs(ten, 5, 5, ask, mk=x.mk)
    for p in pairs:
        x.emit(p)
    eleven = [{"role": "user", "content": parts + [image_part(fx["img1024"]["path"]), text]}]
    e_resp, _ = x.ask(eleven, "mixcap-eleven")
    e_body = x.last_resp
    small = [{"role": "user", "content": [parts[0], parts[1], {"type": "text", "text": MIX_QUESTIONS["video1"]}]}]
    after, _ = x.ask(small, "mixcap-after")
    count_ok = count_ok_of(on.get("content", ""))
    line, ok = mixcap_line(on["status"], e_resp["status"], e_body, after, x.alive("mixcap"), count_ok)
    print(line, flush=True)
    return x.finish("mixcap", pairs, 1, extra_ok=ok)


def no_mtp_leg(leg):
    print(f"VLC LEG leg={leg} pairs=0 equal=0 near_tie=0 diverge=0 hits=0 want_hits=0 leak=0 rep=0 ok=0 reason=no-mtp", flush=True)
    return False


def pool_size(lines):
    """pool_size of the `mtp_scratch_pool_init` startup line; 0 when absent."""
    return next((int(m.group(1)) for l in lines for m in [re.search(r"pool_size=(\d+)", ANSI.sub("", l))]
                 if "mtp_scratch_pool_init" in l and m), 0)


def leg_mtproute(x):
    if not x.mtp:
        print("VLC MTPROUTE ok=0 reason=no-mtp", flush=True)
        return False
    pool = pool_size(x.srv.snapshot())
    c = x.clip(x.short[0])
    delta = "mtp_prefill_mrope_delta"
    video = x.ask([video_message(clip_part(c), x.manifest["prompts"]["caption"])], "mtproute-vid", RADIX_COLD_EXTRAS, want=delta)
    img = image_fixtures(x)["img1024"]
    image = x.ask([me_client.image_message(img["path"], img["prompt"])], "mtproute-img", RADIX_COLD_EXTRAS, want=delta)
    text = x.ask([{"role": "user", "content": TEXT_PROMPTS[0]}], "mtproute-txt", RADIX_COLD_EXTRAS)
    line, ok = route_summary(pool, video, image, text, x.mk)
    print(line, flush=True)
    return ok


def leg_mtpvid(x):
    if not x.mtp:
        return no_mtp_leg("mtpvid")
    pairs = []
    for row in x.clips:
        c = x.clip(row)
        msg = [video_message(clip_part(c), x.manifest["prompts"]["caption"])]
        base, seg = x.ask_off(msg, "mtpvid", c["name"])
        test, _ = x.ask(msg, "mtpvid", RADIX_COLD_EXTRAS)
        pairs.append(x.pair("mtpvid", c["name"], base, test, seg, count_hit=False))
    return x.finish("mtpvid", pairs, 0)


def leg_mtpimg(x):
    if not x.mtp:
        return no_mtp_leg("mtpimg")
    fx = image_fixtures(x)
    pairs = []
    for name in ("img256", "img576", "img1024"):
        msg = [me_client.image_message(fx[name]["path"], fx[name]["prompt"])]
        base, lines = x.ask(msg, f"mtpimg-{name}-off", x.ref_extras, False, want="vit_splice_rows")
        seg = seg_from_pieces(pieces_of(lines))
        test, _ = x.ask(msg, f"mtpimg-{name}", RADIX_COLD_EXTRAS, False)
        miss = any(re.search(fx[name]["expect_regex"], r.get("content", "")) is None for r in (base, test))
        pairs.append(x.pair("mtpimg", name, base, test, seg, count_hit=False, extra_why=[f"regex-{name}"] if miss else []))
    return x.finish("mtpimg", pairs, 0)


def leg_mtptext(x):
    if not x.mtp:
        return no_mtp_leg("mtptext")
    pairs = []
    for k, prompt in enumerate(TEXT_PROMPTS):
        msg = [{"role": "user", "content": prompt}]
        base, _ = x.ask(msg, f"mtptext{k}-off", x.ref_extras)
        test, _ = x.ask(msg, f"mtptext{k}", RADIX_COLD_EXTRAS)
        pairs.append(x.pair("mtptext", f"text{k}", base, test, (0, base["prompt_tokens"]), count_hit=False))
    return x.finish("mtptext", pairs, 0)


def count_lines(lines, key):
    return sum(key in ANSI.sub("", l) for l in lines)


def mc_summary(mc, pool, base, video, image, mk=()):
    """(line, ok) of the mtpmc leg; video / image = (reply, log lines) of the MTP-eligible request, base = reference reply
    of the video request. At max-concurrent > 1 the video request takes the batched AR route and must not draft."""
    (vr, vl), (ir, il) = video, image
    v_ar = count_lines(vl, "video_route_ar")
    batched = int(any("video_route_ar" in l and "batched_decode_unverified" in l for l in map(lambda x: ANSI.sub("", x), vl)))
    spec = count_lines(vl, "spec_path_unverified")
    fb = count_lines(vl, "mtp_not_used_ar_fallback")
    delta = delta_of(vl)
    equal = vr["text"] == base["text"] and vr["finish"] == base["finish"] and bool(base["text"])
    vd = vr.get("drafted")
    sane = all(r["status"] == 200 and not has_leak(r["text"], mk) for r in (base, vr, ir))
    ok = (pool == mc and vd in (None, 0) and v_ar == 1 and batched == 1 and spec == 0 and fb == 0 and not delta and equal
          and (ir.get("drafted") or 0) > 0 and sane)
    return (f"VLC MTPMC mc={mc} pool={pool} video_drafted={'na' if vd is None else vd} video_ar={v_ar} batched_unverified={batched} "
            f"spec_unverified={int(spec > 0)} video_fallback={fb} video_delta={'na' if not delta else delta[0]} "
            f"video_equal={int(equal)} image_fired={int((ir.get('drafted') or 0) > 0)} ok={int(bool(ok))}"), bool(ok)


def leg_mtpmc(x):
    mc = getattr(x.a, "max_concurrent", 1)
    if not x.mtp or mc <= 1:
        print(f"VLC MTPMC ok=0 reason={'no-mtp' if not x.mtp else 'mc1'}", flush=True)
        return False
    pool = pool_size(x.srv.snapshot())
    c = x.clip(x.short[0])
    msg = [video_message(clip_part(c), x.manifest["prompts"]["caption"])]
    base, _ = x.ask_off(msg, "mtpmc-vid", c["name"])
    video = x.ask(msg, "mtpmc-vid", RADIX_COLD_EXTRAS, want="video_route_ar")
    video[0]["expect_ar"] = True  # left out of the MTPLEG need / fired counts: this reply must not draft
    img = image_fixtures(x)["img1024"]
    image = x.ask([me_client.image_message(img["path"], img["prompt"])], "mtpmc-img", RADIX_COLD_EXTRAS)
    line, ok = mc_summary(mc, pool, base, video, image, x.mk)
    print(line, flush=True)
    mline, mok = mtp_leg_line("mtpmc", x.leg_replies)
    print(mline, flush=True)
    return ok and mok


def region_of(base, test):
    """(index of the first differing character of the joined reasoning + content texts, `reasoning` when the two reasoning
    texts differ, else `content`)."""
    a, b = base["text"], test["text"]
    i = next((k for k, (u, v) in enumerate(zip(a, b)) if u != v), min(len(a), len(b)))
    return i, "reasoning" if base.get("reasoning", "") != test.get("reasoning", "") else "content"


def think_verdict(base, test):
    """(verdict, first_diff) of a thinking-default MTP-on reply against its base reply: EQUAL on equal text; a first
    difference in the content is judged by spec_verdict on the content alone (content tokens carry logprobs); a first
    difference in the reasoning (no logprobs) is THINK_FORK at the fork character."""
    if base["text"] == test["text"]:
        return "EQUAL", -1
    fc, region = region_of(base, test)
    if region == "content":
        return spec_verdict(dict(base, text=base.get("content") or ""), dict(test, text=test.get("content") or ""))
    return "THINK_FORK", fc


def think_rep(base_text, test_text, fc):
    """True when the MTP-on text after the fork character repeats an 8-character substring and the base tail does not."""
    return has_char_rep(test_text[fc:]) and not has_char_rep(base_text[fc:])


def think_reasons(base, test, verdict, fc=-1, regex=None):
    """Reasons of an mtpthink pair: think-not-served (the base carries no reasoning), think-not-closed (no answer after
    `</think>` or a finish other than stop), content-diff (EQUAL texts, different content). A THINK_FORK pair (fork
    character `fc`) also needs a closed MTP-on reply (think-fork-not-closed), no repetition after the fork
    (think-fork-rep) and, with an answer `regex`, a matching MTP-on content (think-fork-answer)."""
    why = []
    if not base.get("reasoning"):
        why.append("think-not-served")
    if not base.get("content") or base["finish"] != "stop":
        why.append("think-not-closed")
    if verdict == "EQUAL" and base.get("content") != test.get("content"):
        why.append("content-diff")
    if verdict == "THINK_FORK":
        if not test.get("content") or test["finish"] != "stop":
            why.append("think-fork-not-closed")
        if think_rep(base["text"], test["text"], fc):
            why.append("think-fork-rep")
        if regex and not re.search(regex, test.get("content") or ""):
            why.append("think-fork-answer")
    return why


def think_pair(x, name, b, t, sg, regex=None, count_hit=False, extra_why=()):
    """(pair, ok) of one mtpthink item; prints its pair line and `VLC THINK`."""
    verdict = think_verdict(b, t)
    fork = region_of(b, t) if verdict[0] != "EQUAL" else None
    fc = verdict[1] if verdict[0] == "THINK_FORK" else -1
    p = x.pair("mtpthink", name, b, t, sg, count_hit=count_hit, verdict=verdict, fork=fork,
               extra_why=think_reasons(b, t, verdict[0], fc, regex) + list(extra_why))
    closed = bool(b.get("content") and t.get("content") and b["finish"] == "stop" == t["finish"])
    answer = "na" if not regex else int(bool(re.search(regex, t.get("content") or "")))
    ok = not p["why"] and p["verdict"] in ("EQUAL", "NEAR_TIE", "THINK_FORK")
    print(f"VLC THINK clip={name} region={fork[1] if fork else 'none'} fork_char={fork[0] if fork else -1} "
          f"served={int(bool(b.get('reasoning')))} closed={int(closed)} answer={answer} ok={int(ok)}", flush=True)
    return p, ok


def leg_mtpthink(x):
    """Thinking left at the template default (the key is omitted), THINK_MAX_TOKENS on both sides. The video clip is sent
    twice with the radix on (cold, then an identical hit that must equal the cold reply); the image is sent with the radix off."""
    if not x.mtp:
        return no_mtp_leg("mtpthink")
    pairs, oks = [], []
    c = x.clip(x.short[0])
    key = clip_key(c)
    vmsg = [video_message(clip_part(c), x.manifest["prompts"]["caption"])]
    base, seg = x.ask_off(vmsg, "mtpthink-vid", c["name"], thinking=None, max_tokens=THINK_MAX_TOKENS)
    cold, cold_lines = x.ask(vmsg, "mtpthink-vid", None, None, max_tokens=THINK_MAX_TOKENS)
    hit, hit_lines = x.ask(vmsg, "mtpthink-vid-hit", None, None, max_tokens=THINK_MAX_TOKENS)
    cold_why = x.delta_for("mtpthink", "mtpthink-vid", key, cold, seg, cold_lines)  # before the hit: it sets the clip cold delta
    hit_why = x.delta_for("mtpthink", "mtpthink-vid-hit", key, hit, seg, hit_lines)
    hc = compare(cold, hit)
    extra = [f"hit-vs-cold=DIVERGE@{hc[1]}"] if hc[0] == "DIVERGE" else []
    if cold["finish"] != hit["finish"]:
        extra.append(f"hit-vs-cold finish {cold['finish']}!={hit['finish']}")
    for name, test, count_hit, why in ((c["name"], cold, False, cold_reasons(x.mtp, cold, seg) + cold_why),
                                       (c["name"] + "-hit", hit, True, extra + hit_why)):
        p, ok = think_pair(x, name, base, test, seg, count_hit=count_hit, extra_why=why)
        pairs.append(p)
        oks.append(ok)
    fx = image_fixtures(x)["img1024"]
    imsg = [me_client.image_message(fx["path"], fx["prompt"])]
    ibase, lines = x.ask(imsg, "mtpthink-img-off", x.ref_extras, None, want="vit_splice_rows", max_tokens=THINK_MAX_TOKENS)
    itest, _ = x.ask(imsg, "mtpthink-img", RADIX_COLD_EXTRAS, None, max_tokens=THINK_MAX_TOKENS)
    p, ok = think_pair(x, "img1024", ibase, itest, seg_from_pieces(pieces_of(lines)), regex=fx["expect_regex"])
    pairs.append(p)
    oks.append(ok)
    return x.finish("mtpthink", pairs, 1, extra_ok=all(oks))


def tool_line(base, test, test_lines=()):
    """(line, ok) of the mtptool leg: both finish tool_calls with equal calls, no tool-call tag in the MTP-on content, which
    is empty or the base content, and the MTP-on reply drafted."""
    calls_equal = bool(base["calls"]) and base["calls"] == test["calls"]
    content = test.get("content") or ""
    tail_clean = "<tool_call>" not in content and "</tool_call>" not in content and content in ("", base.get("content") or "")
    d = test.get("drafted")
    ok = base["finish"] == "tool_calls" == test["finish"] and calls_equal and tail_clean and (d or 0) > 0
    return (f"VLC MTPTOOL base_finish={base['finish']} mtp_finish={test['finish']} calls_equal={int(calls_equal)} "
            f"tail_clean={int(tail_clean)} drafted={'na' if d is None else d} ok={int(bool(ok))}"), bool(ok)


def leg_mtptool(x):
    if not x.mtp:
        return no_mtp_leg("mtptool")
    msg = [{"role": "user", "content": TOOL_PROMPT}]
    base, _ = x.ask(msg, "mtptool-off", x.ref_extras, False, tools=[TOOL_SPEC])
    test, lines = x.ask(msg, "mtptool", RADIX_COLD_EXTRAS, False, tools=[TOOL_SPEC])
    line, ok = tool_line(base, test, lines)
    print(line, flush=True)
    p = x.pair("mtptool", "weather", base, test, (0, base["prompt_tokens"]), count_hit=False,
               finish_ok=FINISH_OK + ("tool_calls",))
    return x.finish("mtptool", [p], 0, extra_ok=ok)


def chunk_line(want, lines):
    """(line, ok): the server's `effective prefill_chunk_size = <n>` startup line equals the requested chunk."""
    n = next((int(m.group(1)) for l in lines for m in [re.search(r"effective prefill_chunk_size = (\d+)", ANSI.sub("", l))] if m), None)
    ok = n == want
    return f"VLC CHUNK want={want} effective={'na' if n is None else n} ok={int(ok)}", ok


RUN = {"canary": leg_canary, "control": leg_control, "radix": leg_radix, "prefix": leg_prefix, "neardup": leg_neardup,
       "midenv": leg_midenv, "multiturn": leg_multiturn, "stream": leg_stream, "image": leg_image,
       "mixvi": leg_mixvi, "twovid": leg_twovid, "multiimg": leg_multiimg, "mixcap": leg_mixcap,
       "mtproute": leg_mtproute, "mtpvid": leg_mtpvid, "mtpimg": leg_mtpimg, "mtptext": leg_mtptext,
       "mtpmc": leg_mtpmc, "mtpthink": leg_mtpthink, "mtptool": leg_mtptool}


def run_legs(x, legs, run=None):
    """Run the legs in order; return the failed leg names. The server must be alive after every leg, else the leg fails and the run stops."""
    run = RUN if run is None else run
    failed = []
    for leg in legs:
        x.leg_replies = []
        try:
            ok = run[leg](x)
        except Exception:  # noqa: BLE001 - a leg that raises fails, with the traceback in the log
            traceback.print_exc()
            ok = False
        if not x.alive(leg):
            ok = False
        if not ok:
            failed.append(leg)
        if x.dead:
            break
    return failed


# --- main --------------------------------------------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--legs", required=True, help="comma list of " + ",".join(LEGS))
    ap.add_argument("--exe", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--clips", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", choices=["short", "long"], default="short")
    ap.add_argument("--chunk", type=int, default=None, help="--prefill-chunk-size (omit for the arch default)")
    ap.add_argument("--max-concurrent", type=int, default=1, help="server --max-concurrent (mtpmc needs more than 1)")
    ap.add_argument("--max-ctx", default="16384")
    ap.add_argument("--pool-blocks", default="320")
    ap.add_argument("--mtp-gguf", default=None, help="MTP draft model: switches MTP mode (references run MTP off)")
    ap.add_argument("--mtp-embedded", action="store_true",
                    help="MTP mode with the NextN head embedded in the main GGUF; no --mtp-gguf is passed")
    ap.add_argument("--min-prompt-tokens", type=int, default=0, help="a reply with fewer prompt tokens fails its pair (0 = off)")
    a = ap.parse_args(argv)
    a.legs = [s for s in a.legs.split(",") if s]
    bad = [s for s in a.legs if s not in LEGS]
    if bad or not a.legs:
        ap.error(f"unknown or empty --legs {bad or a.legs}")
    a.legs = [s for s in LEGS if s in a.legs]  # fixed run order
    return a


def server_argv(a):
    argv = ["--mmproj", a.mmproj, "--max-concurrent", str(getattr(a, "max_concurrent", 1)), "--max-ctx", str(a.max_ctx), "--pool-blocks", str(a.pool_blocks)]
    argv += ["--prefill-chunk-size", str(a.chunk)] if a.chunk else []
    return argv + (["--mtp-gguf", str(a.mtp_gguf)] if getattr(a, "mtp_gguf", None) else [])


def read_meminfo_kb(path="/proc/meminfo"):
    """{field: kB} of a /proc/meminfo text file, {} when unreadable."""
    out = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                k, _, v = line.partition(":")
                if v.split():
                    out[k] = int(v.split()[0])
    except (OSError, ValueError):
        return {}
    return out


def effective_free_bytes(sysman_free, meminfo_path="/proc/meminfo"):
    """(free bytes the guard compares, note). On a shared-memory device the Sysman free value mirrors MemFree
    (within 5%), which page cache after model copies drives low although it is reclaimable; use MemAvailable
    there (MemFree when MemAvailable is absent). The note prints both values."""
    mi = read_meminfo_kb(meminfo_path)
    mem_free = mi.get("MemFree", 0) * 1024
    avail = mi.get("MemAvailable", mi.get("MemFree", 0)) * 1024
    note = f"sysman_free={sysman_free} MemFree={mem_free} MemAvailable={avail if 'MemAvailable' in mi else 'absent'}"
    if sysman_free is not None and mem_free and abs(sysman_free - mem_free) <= 0.05 * mem_free and avail > sysman_free:
        return avail, note
    return sysman_free, note


def main(argv=None):
    global MIN_PROMPT_TOKENS
    a = parse_args(argv)
    MIN_PROMPT_TOKENS = a.min_prompt_tokens
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(a.fixtures)
    clips, short = profile_clips(manifest, a.profile)[:a.clips], profile_clips(manifest, "short")
    if not clips:
        print(f"VLC FAIL inconclusive=no-{a.profile}-clips-in-manifest", flush=True)
        return EXIT_INCONCLUSIVE
    free, note = effective_free_bytes(me_client.gpu_free_bytes())
    if free is not None and free * 0.95 < MIN_LIVE_BYTES:
        print(f"VLC FAIL inconclusive=free-memory-{free}-below-need {note}", flush=True)
        return EXIT_INCONCLUSIVE
    make_fixtures.write_fixtures(str(out / "fixtures-img"))
    env = me_client.strip_env(os.environ)
    ids = out / "ids.jsonl"
    ids.unlink(missing_ok=True)
    env["LAIATH_TRACE_SPLICE_ROWS"], env["LAIATH_DUMP_PROMPT_IDS"] = "1", str(ids)
    srv = me_client.Server(a.exe, a.gguf, server_argv(a), env, out, "server-ready")
    srv.start()
    print(f"SERVER_LOG {srv.log_path}", flush=True)
    try:
        if not srv.wait_ready():
            print("VLC FAIL inconclusive=server-not-ready", flush=True)
            return EXIT_INCONCLUSIVE
        x = Ctx(a, srv, manifest, clips, short)
        chunk_ok = True
        if x.mtp and a.chunk:
            line, chunk_ok = chunk_line(a.chunk, srv.snapshot())
            print(line, flush=True)
        failed = run_legs(x, a.legs)
        if not chunk_ok:
            failed.append("chunk")
        if x.coord:
            cok = all(x.coord.values())
            print(f"VLC COORD clips={len(x.coord)} ok={int(cok)}", flush=True)
            if not cok:
                failed.append("coord")
        if x.mtp:
            print(f"VLC MTPSTOP stop_pairs={x.stop_pairs}", flush=True)
            eq, fk = x.spec_eq_replies, x.spec_fork_replies
            line, tok = spectie_line(x.spec_ties, len(eq | fk), len(eq - fk))
            print(line, flush=True)
            if not tok:
                failed.append("spectie")
        if a.min_prompt_tokens > 0:
            print(f"VLC MINPROMPT min={a.min_prompt_tokens} below={x.short_prompt} ok={int(x.short_prompt == 0)}", flush=True)
            if x.short_prompt:
                failed.append("minprompt")
    finally:
        srv.stop()
    if failed:
        print(f"VLC FAIL legs={','.join(failed)}", flush=True)
        return 1
    print("VLC PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
