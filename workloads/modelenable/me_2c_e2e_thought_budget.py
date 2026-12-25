#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Per-case 2c driver for the inkling2_mini cases V09/V10/V11, whose model thinks with thinking off: it imports
`me_2c_e2e` and overrides only `case_continuation` (answer budget that fits the thought, exact-answer verdict).

The shared me_2c_e2e.py / longctx_needle.py stay unchanged because extending them would move the needle budget and
verdict of every other model's 2c cases. Lines: `ME_2C answer_tokens=<n> answer_rule=exact` first, then one
`ME_2C_NEEDLE ...` diagnostic per request, then the shared me_2c_e2e output.

Thinking is off, but the thought tokens still count against max_tokens: V11 earlier ran with a 48-token budget and
returned empty content. That is why the answer budget is 2048. The verdict rule is exact match after strip and
trailing '.'.

It also overrides `case_logprobs` (same prompt and top-k as the shared case, the `ANSWER_TOKENS` budget, entry count
bounded by completion_tokens because the dropped thought has no entry, entries joined equal the content), and
`filler_words` (drops vocab words the BPE merges never build as one token, so W filler words cost W + 1 tokens;
prints `ME_2C filler_bpe ...`).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api_checks  # noqa: E402
import longctx_needle  # noqa: E402
import me_client  # noqa: E402
import me_2c_e2e  # noqa: E402

# Source: probe C, 184 completion tokens at a 2111-token prompt (task scratch/exp-v11-1.log:13); about 11x margin.
# A stopped request decodes only what it needs. No CLI flag (no knob).
ANSWER_TOKENS = 2048
SHARED_FILLER_WORDS = me_2c_e2e.filler_words


def needle_request(base, prompt):
    body = me_client.chat_body([{"role": "user", "content": prompt}], request_id="needle", enable_thinking=False,
                               temperature=0, max_tokens=ANSWER_TOKENS)
    status, resp = me_client.http_json(base + "/v1/chat/completions", body)
    if status != 200 or not isinstance(resp, dict):
        return {"status": status, "content": "", "reasoning": None, "finish_reason": None,
                "completion_tokens": None, "prompt_tokens": None, "raw": resp}
    ch = resp["choices"][0]
    msg = ch["message"]
    usage = resp.get("usage", {})
    return {"status": status, "content": msg.get("content") or "", "reasoning": msg.get("reasoning_content"),
            "finish_reason": ch.get("finish_reason"), "completion_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"), "raw": resp}


def bpe_pieces(piece, rank):
    """GPT-2 byte-BPE of one pre-token: merge the lowest-rank adjacent pair until none is in `rank`."""
    parts = list(piece)
    while len(parts) > 1:
        pairs = [(rank.get((parts[i], parts[i + 1])), i) for i in range(len(parts) - 1)]
        pairs = [p for p in pairs if p[0] is not None]
        if not pairs:
            break
        i = min(pairs)[1]
        parts[i:i + 2] = [parts[i] + parts[i + 1]]
    return parts


def bpe_single_token_words(gguf_path, manifest):
    """The shared filler words minus those whose 'Ġ' + word is a vocab entry the merges never build: the inkling2
    vocab has such entries (6 of the 1500 sampled words, e.g. 'warthog' -> 'Ġwar' 'tho' 'g'), so a filler of W words
    cost more than W + 1 tokens and the 63232-token fill of V10 rendered 63746 prompt tokens (runs/V10-20261209T143627Z.log)."""
    import me_manifest  # lazy: only the real-GGUF path needs it
    words = SHARED_FILLER_WORDS(gguf_path, manifest)
    keep = me_manifest.KEEP_ARRAYS
    me_manifest.KEEP_ARRAYS = keep + ("tokenizer.ggml.merges",)
    try:
        merges = me_manifest.read_gguf(gguf_path)[0].get("tokenizer.ggml.merges") or []
    finally:
        me_manifest.KEEP_ARRAYS = keep
    rank = {tuple(m.split(" ", 1)): i for i, m in enumerate(merges)}
    kept = [w for w in words if len(bpe_pieces("Ġ" + w, rank)) == 1]
    print(f"ME_2C filler_bpe merges={len(merges)} words={len(words)} single_token={len(kept)}", flush=True)
    return kept


def answer_is_key(content, needle):
    return (content or "").strip().rstrip(".") == needle


def case_continuation(base, words, ctx, max_ctx, markers):
    fill = min(ctx, max_ctx - longctx_needle.TEMPLATE_OVERHEAD - ANSWER_TOKENS)
    lo, hi = longctx_needle.prompt_tokens_range(fill, max_ctx)
    out = []
    for depth in me_2c_e2e.DEPTHS:
        prompt, needle = longctx_needle.build_prompt(words, fill, depth=depth)
        r = needle_request(base, prompt)
        content, reasoning, ptok = r["content"], r["reasoning"], r["prompt_tokens"]
        print(f"ME_2C_NEEDLE depth={depth} fill={fill} status={r['status']} finish_reason={r['finish_reason']} "
              f"completion_tokens={r['completion_tokens']} reasoning_chars={len(reasoning or '')} "
              f"content={content!r:.120}", flush=True)
        if r["status"] != 200:
            reason = f"HTTP {r['status']}: {str(r['raw'])[:300]}"
        elif r["finish_reason"] != "stop":
            reason = (f"finish_reason={r['finish_reason']} completion_tokens={r['completion_tokens']} "
                      f"answer_budget={ANSWER_TOKENS}")
        elif reasoning:
            reason = "reasoning returned with thinking off"
        elif not answer_is_key(content, needle):
            reason = f"content {content!r:.200} is not exactly the key {needle}"
        elif ptok is None or not lo <= ptok <= hi:
            reason = f"prompt_tokens {ptok} outside {lo}..{hi}"
        else:
            reason = None
        out.append(me_2c_e2e.judge("continuation", content, markers, reason=reason, depth=depth, fill=fill,
                                   prompt_tokens=ptok, range=f"{lo}..{hi}",
                                   needle_found=longctx_needle.needle_in_answer(content, needle)))
    return out


def case_logprobs(base, markers):
    body = me_2c_e2e.chat({"messages": [{"role": "user", "content": "Count from 1 to 100, one number per line."}]},
                          "logprobs", False, max_tokens=ANSWER_TOKENS, logprobs=True, top_logprobs=me_2c_e2e.TOP_K)
    status, resp = me_client.http_json(base + "/v1/chat/completions", body)
    if status != 200 or not isinstance(resp, dict):
        return me_2c_e2e.judge("logprobs", "", markers, reason=f"HTTP {status}: {str(resp)[:300]}")
    ch = resp["choices"][0]
    content = ch["message"].get("content") or ""
    reasoning = ch["message"].get("reasoning_content")
    entries = (ch.get("logprobs") or {}).get("content") or []
    n = resp.get("usage", {}).get("completion_tokens")
    joined = "".join(e.get("token") or "" for e in entries)
    first_diff = "-"
    if joined != content:
        first_diff = next((i for i, (a, b) in enumerate(zip(joined, content)) if a != b), min(len(joined), len(content)))
    print(f"ME_2C_LOGPROBS status={status} finish_reason={ch.get('finish_reason')} completion_tokens={n} "
          f"entries={len(entries)} reasoning_chars={len(reasoning or '')} content_chars={len(content)} "
          f"joined_eq={'true' if joined == content else 'false'} first_diff={first_diff}", flush=True)
    top_k = me_2c_e2e.TOP_K
    ok, why = api_checks.v_logprobs(resp)
    reason = None
    if ch.get("finish_reason") != "stop":
        reason = f"finish_reason={ch.get('finish_reason')} completion_tokens={n} answer_budget={ANSWER_TOKENS}"
    elif reasoning:
        reason = "reasoning returned with thinking off"
    elif not ok:
        reason = why
    elif n is None or not 1 <= len(entries) <= n:
        reason = f"{len(entries)} logprob entries for {n} completion tokens"
    else:
        for i, t in enumerate(entries):
            vals = [e["logprob"] for e in t["top_logprobs"]]
            if len(vals) != top_k or vals != sorted(vals, reverse=True) or not all(math.isfinite(v) and v <= 0 for v in vals):
                reason = f"token {i}: top_logprobs not {top_k} sorted finite values <= 0"
                break
        else:
            if not content:
                reason = "empty content"
            elif joined != content:
                reason = f"logprob tokens joined != content at {first_diff}"
    return me_2c_e2e.judge("logprobs", content, markers, reason=reason)


def main(argv=None):
    print(f"ME_2C answer_tokens={ANSWER_TOKENS} answer_rule=exact", flush=True)
    me_2c_e2e.TEMPLATE_OVERHEAD = longctx_needle.TEMPLATE_OVERHEAD  # the image case reads these module attributes
    me_2c_e2e.ANSWER_TOKENS = ANSWER_TOKENS
    me_2c_e2e.case_continuation = case_continuation
    me_2c_e2e.case_logprobs = case_logprobs
    me_2c_e2e.filler_words = bpe_single_token_words
    return me_2c_e2e.main(argv)


if __name__ == "__main__":
    sys.exit(main())
