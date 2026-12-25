#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Model-agnostic HF-tokenizer golden generator.

Emits, for any HF tokenizer (dir or hub id), a set of fixtures that a
Rust-side conformance test suite can consume:

  <out>/encode_fixtures.json   [{"s": str, "ids": [int]}]
  <out>/special_tokens.json    {"count", "tokens": [...], "embedded": [...]}
  <out>/meta.json              {"hf_model", "model_key", "transformers_version", ...}

No per-model special-casing: the special-token probes and vocab sample are
derived entirely from what the loaded HF tokenizer reports for itself.

Usage:
    python gen_goldens.py --hf <dir-or-id> --out <fixtures-dir> --model-key <key>
"""
import argparse
import json
import sys

from transformers import AutoTokenizer
import transformers as _transformers

# Universal edge-case corpus. Deliberately model-independent: punctuation and
# whitespace boundary behavior, contractions, numbers, identifiers, unicode,
# and small code/JSON snippets that historically hide tokenizer bugs (py-spaced
# JSON tool args, underscore+CamelCase splits, whitespace-run collapses).
UNIVERSAL_EDGE_CASES = [
    "",
    " \"_parkingBrakeForce",
    "\"_slopeAngle",
    " \"_brakePedalForce\"",
    "{\"_id\": 1}",
    '["a", "b"]',
    '{"a": 1, "b": 2}',
    '{"a":1,"b":2}',
    "don't",
    "it's",
    "I'll",
    "they've",
    "980.0",
    "12345",
    "snake_case_identifier",
    "camelCaseIdentifier",
    "__dunder_identifier__",
    "\n\n",
    "foo  bar",
    "trailing space ",
    " leading space",
    "\ttab\tindented",
    "你好世界",
    "café résumé",
    "def f(x):\n    return x + 1\n",
    '{"tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}]}',
    "The capital of France is",
    "hello world",
    "a1b2",
    "a  b",
]

VOCAB_SAMPLE_SIZE = 200


def collect_special_tokens(tok):
    """Return {token_str: id} for the tokenizer's full added/special set."""
    specials = {}
    added_vocab = tok.get_added_vocab()
    for token, tid in added_vocab.items():
        specials[token] = tid
    for token in tok.all_special_tokens:
        tid = tok.convert_tokens_to_ids(token)
        if tid is not None and tid >= 0:
            specials[token] = tid
    added_tokens_decoder = getattr(tok, "added_tokens_decoder", None)
    if added_tokens_decoder:
        for tid, added_token in added_tokens_decoder.items():
            specials[str(added_token)] = tid
    return specials


def vocab_sample_strings(tok, n=VOCAB_SAMPLE_SIZE):
    """Deterministic fixed-stride sample of ordinary vocab tokens, decoded
    to text, for round-trip encode coverage."""
    vocab_size = tok.vocab_size
    if vocab_size <= 0:
        return []
    stride = max(1, vocab_size // n)
    ids = list(range(0, vocab_size, stride))[:n]
    out = []
    for tid in ids:
        try:
            text = tok.decode([tid], skip_special_tokens=False)
        except Exception:
            continue
        if text:
            out.append(text)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", required=True, help="HF tokenizer dir or hub id")
    parser.add_argument("--out", required=True, help="output fixtures directory")
    parser.add_argument("--model-key", required=True, help="model key label")
    parser.add_argument(
        "--quarantine", action="append", default=[],
        help="a fixture string (e.g. a specific special token) whose HF golden is a "
             "known non-derivable-from-GGUF divergence; repeatable",
    )
    parser.add_argument(
        "--quarantine-reason", default="known GGUF/HF divergence; see gen_goldens.py invocation",
        help="reason string recorded for every --quarantine entry in expected_divergences.json",
    )
    parser.add_argument(
        "--gguf-derived-count", type=int, default=None,
        help="expected count of CONTROL/USER_DEFINED specials the Rust side derives "
             "from tokenizer.ggml.token_type (may differ from HF's special_tokens.json "
             "count when a token is quarantined); defaults to the HF special count",
    )
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.hf, trust_remote_code=True)

    # --- encode fixtures: universal edge cases ---
    fixtures = []
    for s in UNIVERSAL_EDGE_CASES:
        ids = tok.encode(s, add_special_tokens=False)
        fixtures.append({"s": s, "ids": ids})

    # --- special-token probes: solo + embedded ---
    specials = collect_special_tokens(tok)
    special_entries = [
        {"token": token, "id": tid} for token, tid in sorted(specials.items(), key=lambda kv: kv[1])
    ]
    embedded = []
    for token in specials:
        solo_s = token
        ids = tok.encode(solo_s, add_special_tokens=False)
        fixtures.append({"s": solo_s, "ids": ids})

        embedded_s = f"x{token}y"
        embedded_ids = tok.encode(embedded_s, add_special_tokens=False)
        fixtures.append({"s": embedded_s, "ids": embedded_ids})
        embedded.append({"s": embedded_s, "ids": embedded_ids})

    # --- deterministic vocab sample for round-trip coverage ---
    for s in vocab_sample_strings(tok):
        ids = tok.encode(s, add_special_tokens=False)
        fixtures.append({"s": s, "ids": ids})

    import os
    os.makedirs(args.out, exist_ok=True)

    with open(os.path.join(args.out, "encode_fixtures.json"), "w", encoding="utf-8") as f:
        json.dump(fixtures, f, ensure_ascii=False, indent=2)

    special_tokens_doc = {
        "count": len(specials),
        "tokens": special_entries,
        "embedded": embedded,
    }
    with open(os.path.join(args.out, "special_tokens.json"), "w", encoding="utf-8") as f:
        json.dump(special_tokens_doc, f, ensure_ascii=False, indent=2)

    # --- expected divergences: known non-derivable-from-GGUF quirks ---
    quarantine_set = set(args.quarantine)
    divergences = []
    for token in quarantine_set:
        solo_ids = tok.encode(token, add_special_tokens=False)
        embedded_s = f"x{token}y"
        embedded_ids = tok.encode(embedded_s, add_special_tokens=False)
        divergences.append({
            "s": token,
            "hf_ids": solo_ids,
            "reason": args.quarantine_reason,
        })
        divergences.append({
            "s": embedded_s,
            "hf_ids": embedded_ids,
            "reason": args.quarantine_reason,
        })
    gguf_derived_count = args.gguf_derived_count if args.gguf_derived_count is not None else len(specials)
    expected_divergences_doc = {
        "gguf_derived_count": gguf_derived_count,
        "divergences": divergences,
    }
    with open(os.path.join(args.out, "expected_divergences.json"), "w", encoding="utf-8") as f:
        json.dump(expected_divergences_doc, f, ensure_ascii=False, indent=2)

    meta = {
        "hf_model": args.hf,
        "model_key": args.model_key,
        "transformers_version": _transformers.__version__,
        "generated_note": "deterministic; no timestamp",
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[gen_goldens] model_key={args.model_key} hf={args.hf}")
    print(f"[gen_goldens] encode_fixtures.json: {len(fixtures)} entries "
          f"({len(UNIVERSAL_EDGE_CASES)} universal edge cases, "
          f"{2 * len(specials)} special solo/embedded probes, "
          f"{len(fixtures) - len(UNIVERSAL_EDGE_CASES) - 2 * len(specials)} vocab-sample round-trips)")
    print(f"[gen_goldens] special_tokens.json: count={len(specials)}, embedded={len(embedded)}")
    print(f"[gen_goldens] expected_divergences.json: gguf_derived_count={gguf_derived_count}, "
          f"divergences={len(divergences)}")
    print(f"[gen_goldens] meta.json: transformers={_transformers.__version__}")


if __name__ == "__main__":
    sys.exit(main())
