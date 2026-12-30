#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Long-context needle pieces: GGUF-tokenizer-sized filler and the needle request. Imported by me_2c_e2e.py;
also runnable against a live server:
    longctx_needle.py --gguf G --base-url URL --tokens N [--depth 0.5]
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import me_client  # noqa: E402

WORDS_PER_SENTENCE = 12
TEMPLATE_OVERHEAD = 256  # chat template + needle sentence + question tokens allowed above N
ANSWER_TOKENS = 48  # max_tokens of the needle request
QUESTION = "What is the secret passphrase stated in the text above? Answer with the passphrase only."


def word_prefix(tokens):
    """Word-start marker of the vocab: byte-BPE 'Ġ' (U+0120) or SentencePiece '▁' (U+2581, e.g. Gemma4),
    whichever starts more tokens (an SPM vocab also holds a few literal 'Ġ...' pieces)."""
    n_g = sum(1 for t in tokens if t.startswith("Ġ"))
    n_s = sum(1 for t in tokens if t.startswith("▁"))
    return "Ġ" if n_g >= n_s else "▁"


def single_token_words(gguf_path, n=1500, seed=0):
    """Deterministic words that are one whole token in the GGUF vocab (word-start marker + lowercase
    letters, 3..8 chars), so a filler of W words + '.' costs exactly W + 1 tokens."""
    # header-only stdlib reader: the `gguf` package rejects ggml types it does not know (e.g. 143 PTQ1_0)
    import me_manifest  # lazy: only the real-GGUF path needs it
    tokens = me_manifest.read_gguf(gguf_path)[0]["tokenizer.ggml.tokens"]
    pat = re.compile("^" + word_prefix(tokens) + "[a-z]{3,8}$")
    words = []
    for tok in tokens:
        if pat.match(tok):
            words.append(tok[1:])
    words = sorted(set(words))
    if len(words) < n:
        raise RuntimeError(f"vocab has only {len(words)} single-token words")
    return random.Random(seed).sample(words, n)


def build_prompt(words, n_tokens, seed=0, depth=0.5):
    """(prompt_text, needle) with n_tokens of filler counted by sentence (WORDS+1 tokens each)
    and the needle sentence inserted at `depth` (fraction of sentences)."""
    rng = random.Random(seed + 1)
    needle = f"{rng.choice(words).upper()}-{rng.randrange(1000, 9999)}-{rng.choice(words).upper()}"
    per = WORDS_PER_SENTENCE + 1
    n_sent = max(1, n_tokens // per)
    sents = [" ".join(rng.choice(words) for _ in range(WORDS_PER_SENTENCE)) + "." for _ in range(n_sent)]
    sents.insert(int(len(sents) * depth), f"The secret passphrase is {needle}.")
    return " ".join(sents) + "\n\n" + QUESTION, needle


def prompt_tokens_range(n_tokens, max_ctx):
    """[0.95 x N, N + overhead] and < max_ctx."""
    return n_tokens * 95 // 100, min(n_tokens + TEMPLATE_OVERHEAD, max_ctx - 1)


def needle_in_answer(text, needle):
    return needle in (text or "")


def needle_request(base, prompt, max_ctx_tokens=None):
    body = me_client.chat_body([{"role": "user", "content": prompt}], request_id="needle", enable_thinking=False,
                               temperature=0, max_tokens=ANSWER_TOKENS)
    status, resp = me_client.http_json(base + "/v1/chat/completions", body)
    if status != 200:
        return {"status": status, "text": "", "prompt_tokens": None, "raw": resp}
    msg = resp["choices"][0]["message"]
    return {"status": status, "text": (msg.get("content") or "") + (msg.get("reasoning_content") or ""),
            "prompt_tokens": resp.get("usage", {}).get("prompt_tokens"), "raw": resp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--max-ctx", type=int, default=8192)
    a = ap.parse_args()
    words = single_token_words(a.gguf)
    prompt, needle = build_prompt(words, a.tokens, depth=a.depth)
    r = needle_request(a.base_url, prompt)
    lo, hi = prompt_tokens_range(a.tokens, a.max_ctx)
    found = needle_in_answer(r["text"], needle)
    ptok = r["prompt_tokens"]
    print(f"NEEDLE needle_found={str(found).lower()} tokens={a.tokens} prompt_tokens={ptok} "
          f"range={lo}..{hi} depth={a.depth}", flush=True)
    return 0 if found and ptok is not None and lo <= ptok <= hi else 1


if __name__ == "__main__":
    sys.exit(main())
