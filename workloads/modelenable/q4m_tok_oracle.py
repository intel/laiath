#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tokenizer oracle of the Qwen4-35B-A3B S1 quality stage (D17).

Ids come from the HF `Qwen4Tokenizer` (`tokenization_qwen4.py` + `tiktoken.model` of the HF dir, loaded with
importlib; no transformers registry, no AutoTokenizer).

  encode  --hf-dir D --text T                       prints the ids; the id JSON list is the LAST line
  ids     --tier a|b --hf-dir D --corpus C --out F  writes one {"i","ids"} json line per request
  compare --tier a|b --ref F --dump D               compares with an engine LAIATH_DUMP_PROMPT_IDS jsonl

Tier A: raw encode (allow_special=False, as the vendor encoder tokenizes message text) of every message `content`
of every corpus line, in file order (one /v1/completions prompt each). Tier B: vendor chat encode
(`apply_chat_template(tokenize=True)`) of every corpus line with its own tools / thinking / reasoning_effort.
Corpus lines whose text holds a special-token string are reported as `INJECT-TEXT` lines.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

PKG = "q4m_hf_pkg"


# ---------------------------------------------------------------- pure helpers (tests cover each)
def is_thinking_on(v):
    return str(v).lower() in ("high", "medium", "low", "true", "on")


def tier_a_strings(corpus_lines):
    """One string per message content of every corpus line, in file order."""
    return [m["content"] for line in corpus_lines for m in line["messages"]]


def normalize_args(messages):
    """tool_calls[].function.arguments as dict (the vendor encoder reads a dict)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                c = json.loads(json.dumps(c))
                a = c.get("function", {}).get("arguments")
                if isinstance(a, str):
                    try:
                        c["function"]["arguments"] = json.loads(a)
                    except ValueError:
                        pass
                calls.append(c)
            m["tool_calls"] = calls
        out.append(m)
    return out


def tier_b_kwargs(line):
    """apply_chat_template kwargs of a corpus.jsonl line (mirrors q4m_cases.tier_b_body)."""
    kw = {}
    if line.get("tools"):
        kw["tools"] = line["tools"]
    if line.get("reasoning_effort"):
        kw["reasoning_effort"] = line["reasoning_effort"]
    kw["enable_thinking"] = None if line.get("thinking_omitted") else is_thinking_on(line.get("thinking", False))
    return kw


def inject_hits(text, specials):
    return sorted(s for s in specials if s in text)


def _compare_ids_status(ref, dump, status):
    """Tier B with the engine status rows: both-reject is agreement, a one-sided rejection a mismatch."""
    total = len(ref)
    first = None
    bad = 0
    k = compared = rejected = 0
    rejected_ids = []

    def note(why):
        nonlocal first, bad
        bad += 1
        first = first or why

    if len(status) != total:
        note(f"status rows {len(status)} != ref rows {total}")
    for pos in range(min(total, len(status))):
        r, st = ref[pos], status[pos]
        if "rejected" in r:
            if st.get("status") != 400:
                note(f"pos {pos}: vendor rejected, engine status {st.get('status')}")
            elif "chat template render failed" not in str(st.get("detail", "")):
                note(f"pos {pos}: engine 400 not a render failure")
            else:
                rejected += 1
                rejected_ids.append(r["i"])
            continue
        if st.get("status") != 200:
            note(f"pos {pos}: engine rejected")
            continue
        if k >= len(dump):
            note(f"pos {pos}: no dump line")
            k += 1
            continue
        d = dump[k]
        if d.get("i") != k:
            note(f"pos {pos}: dump i={d.get('i')}")
        elif len(d["ids"]) != d.get("n"):
            note(f"pos {pos}: len(ids)={len(d['ids'])} != n={d.get('n')}")
        elif d["ids"] != r["ids"]:
            e, v = d["ids"], r["ids"]
            j = next((x for x in range(min(len(e), len(v))) if e[x] != v[x]), min(len(e), len(v)))
            note(f"pos {pos}: first diff at token {j} engine={e[j:j + 4]} ref={v[j:j + 4]} "
                 f"(engine len {len(e)}, ref len {len(v)})")
        else:
            compared += 1
        k += 1
    for extra in range(k, len(dump)):
        note(f"pos {extra}: surplus dump line")
    ids = ",".join(str(i) for i in rejected_ids) or "none"
    if bad == 0 and total > 0 and compared + rejected == total:
        return (f"TIER_B PASS compared={compared} rejected={rejected} total={total} "
                f"rejected_ids={ids} mismatches=0"), True
    if total == 0:
        first = "empty reference"
    return (f"TIER_B FAIL compared={compared} rejected={rejected} total={total} rejected_ids={ids} "
            f"mismatches={bad} first={first}"), False


def compare_ids(tier, ref, dump, status=None):
    """(line, ok) of the reference id lists vs the engine dump lines ({"i","n","ids"}).

    A request mismatches when its dump line is missing, `dump["i"] != position`, `len(ids) != n` or ids differ;
    surplus dump lines mismatch too. With `status` (tier b): ref rows with `rejected` must meet an engine 400.
    """
    if status is not None:
        return _compare_ids_status(ref, dump, status)
    name = "TIER_A" if tier == "a" else "TIER_B"
    total = len(ref)
    first = None
    bad = 0
    for pos in range(max(total, len(dump))):
        why = None
        if pos >= total:
            why = f"pos {pos}: surplus dump line"
        elif pos >= len(dump):
            why = f"pos {pos}: no dump line"
        else:
            d, r = dump[pos], ref[pos]["ids"]
            if d.get("i") != pos:
                why = f"pos {pos}: dump i={d.get('i')}"
            elif len(d["ids"]) != d.get("n"):
                why = f"pos {pos}: len(ids)={len(d['ids'])} != n={d.get('n')}"
            elif d["ids"] != r:
                k = next((j for j in range(min(len(d["ids"]), len(r))) if d["ids"][j] != r[j]),
                         min(len(d["ids"]), len(r)))
                why = (f"pos {pos}: first diff at token {k} engine={d['ids'][k:k + 4]} ref={r[k:k + 4]} "
                       f"(engine len {len(d['ids'])}, ref len {len(r)})")
        if why:
            bad += 1
            first = first or why
    if bad == 0 and total > 0:
        if tier == "a":
            return f"TIER_A PASS mismatches=0 total={total}", True
        return f"TIER_B PASS compared={total} mismatches=0", True
    if total == 0:
        first = "empty reference"
    if tier == "a":
        return f"TIER_A FAIL mismatches={bad} total={total} first={first}", False
    return f"TIER_B FAIL compared={total} mismatches={bad} first={first}", False


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------------------------------------------------------- HF tokenizer (lazy imports)
def load_tokenizer(hf_dir):
    """Qwen4Tokenizer from tokenization_qwen4.py, imported as a package so its relative import resolves."""
    hf = Path(hf_dir)
    pkg = types.ModuleType(PKG)
    pkg.__path__ = [str(hf)]
    sys.modules[PKG] = pkg
    mod_name = f"{PKG}.tokenization_qwen4"
    mspec = importlib.util.spec_from_file_location(mod_name, hf / "tokenization_qwen4.py")
    mod = importlib.util.module_from_spec(mspec)
    sys.modules[mod_name] = mod
    # the sibling module the tokenizer imports relatively
    espec = importlib.util.spec_from_file_location(f"{PKG}.encoding_qwen4", hf / "encoding_qwen4.py")
    emod = importlib.util.module_from_spec(espec)
    sys.modules[f"{PKG}.encoding_qwen4"] = emod
    espec.loader.exec_module(emod)
    mspec.loader.exec_module(mod)
    added = None
    cfg = hf / "tokenizer_config.json"
    if cfg.exists():
        raw = json.loads(cfg.read_text(encoding="utf-8")).get("added_tokens_decoder")
        if raw:
            from tokenizers import AddedToken
            added = {int(k): AddedToken(v["content"], lstrip=v.get("lstrip", False), rstrip=v.get("rstrip", False),
                                        normalized=v.get("normalized", False), single_word=v.get("single_word", False),
                                        special=v.get("special", True)) for k, v in raw.items()}
    return mod.Qwen4Tokenizer(vocab_file=str(hf / "tiktoken.model"), added_tokens_decoder=added)


def named_specials(tok):
    return [s for s in tok.special_tokens if not s.startswith("<|reserved_token_")]


def encode_text(tok, text):
    return list(tok.tokenize_segment(text, allow_special=False))


def chat_ids(tok, line):
    ids = tok.apply_chat_template(normalize_args(line["messages"]), tokenize=True, add_generation_prompt=True,
                                  **tier_b_kwargs(line))
    return [int(x) for x in ids]


# ---------------------------------------------------------------- commands
def cmd_encode(a):
    tok = load_tokenizer(a.hf_dir)
    for s in inject_hits(a.text, named_specials(tok)):
        print(f"INJECT-TEXT special={s!r}")
    print(json.dumps(encode_text(tok, a.text)))
    return 0


def cmd_ids(a):
    tok = load_tokenizer(a.hf_dir)
    lines = [json.loads(l) for l in Path(a.corpus).read_text(encoding="utf-8").splitlines() if l.strip()]
    specials = named_specials(tok)
    out = []
    if a.tier == "a":
        for i, s in enumerate(tier_a_strings(lines)):
            for h in inject_hits(s, specials):
                print(f"INJECT-TEXT request={i} special={h!r}")
            out.append({"i": i, "ids": encode_text(tok, s)})
    else:
        for i, line in enumerate(lines):
            for m in line["messages"]:
                c = m.get("content")
                for h in inject_hits(c if isinstance(c, str) else "", specials):
                    print(f"INJECT-TEXT request={i} special={h!r}")
            msgs = normalize_args(line["messages"])
            kw = tier_b_kwargs(line)
            try:
                ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **kw)
            except ValueError as e:
                out.append({"i": i, "rejected": f"{type(e).__name__}: {e}"})
                print(f"REJECT request={i} err={type(e).__name__}: {str(e)[:160]}")
                continue
            out.append({"i": i, "ids": [int(x) for x in ids]})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(o) + "\n" for o in out), encoding="utf-8")
    print(f"IDS tier={a.tier} requests={len(out)} out={a.out}")
    return 0


def cmd_compare(a):
    status = read_jsonl(a.status) if a.status else None
    line, ok = compare_ids(a.tier, read_jsonl(a.ref), read_jsonl(a.dump) if Path(a.dump).exists() else [], status)
    print(line)
    return 0 if ok else 1


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("--hf-dir", required=True)
    e.add_argument("--text", required=True)
    i = sub.add_parser("ids")
    i.add_argument("--tier", choices=["a", "b"], required=True)
    i.add_argument("--hf-dir", required=True)
    i.add_argument("--corpus", required=True)
    i.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--tier", choices=["a", "b"], required=True)
    c.add_argument("--ref", required=True)
    c.add_argument("--dump", required=True)
    c.add_argument("--status", default=None)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    return {"encode": cmd_encode, "ids": cmd_ids, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
