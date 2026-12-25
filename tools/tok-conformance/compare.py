#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tier-B element-wise conformance comparator.

For every request in `corpus.jsonl`, builds the HF golden prompt-token-ids
via `apply_chat_template(tokenize=True)` and compares it element-wise against
LAIATH's ACTUAL prompt token ids, as dumped by the engine's opt-in
`LAIATH_DUMP_PROMPT_IDS` feature (one JSON object per request:
`{"i": <counter>, "n": <len>, "ids": [...]}`).

Alignment is by the `i` counter: dump line k is expected to correspond to
corpus line k (request order == dump order, guaranteed by --concurrency 1),
but `i` is a monotonic process-wide counter so a caller can detect skipped/
retried requests rather than silently misaligning on a naive zip(). `n` is
cross-checked against `len(ids)` as a dump-integrity sanity check.

Usage:
    python compare.py --corpus corpus.jsonl --laiath-ids dump.jsonl --hf <dir>
                       [--expected-divergences expected_divergences.json]

Exit code: 0 if all (non-quarantined) requests bit-match; 1 otherwise.
"""
import argparse
import json
import sys


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize_tool_call_args(messages):
    """Mutate a deep-copied messages list so every assistant tool_call's
    string `arguments` becomes a dict, matching what HF's chat template
    Jinja expects (tojson on a string re-serializes it, doubling the
    escaping) — same normalization as benchmark_tmp/compare_corpus.py."""
    msgs = json.loads(json.dumps(messages))
    for m in msgs:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except (ValueError, TypeError):
                        pass
    return msgs


def is_thinking_on(req):
    eb = req.get("extra_body") or {}
    val = eb.get("thinking", req.get("thinking", ""))
    return str(val).lower() in ("high", "medium", "low", "true", "on")


def golden_ids(tok, req, messages=None):
    msgs = normalize_tool_call_args(req["messages"] if messages is None else messages)
    tools = req.get("tools")
    # Corpus contract (corpus/make_corpus.py "Line markers"): a
    # `thinking_omitted` line has no `thinking` key, the engine renders
    # enable_thinking == None, and the reference omits the kwarg (as
    # gen_render_goldens.py does), so the template sees it undefined.
    kwargs = {}
    if not req.get("thinking_omitted"):
        kwargs["enable_thinking"] = is_thinking_on(req)
    try:
        out = tok.apply_chat_template(
            msgs, tools=tools, add_generation_prompt=True,
            tokenize=True, **kwargs,
        )
    except TypeError:
        out = tok.apply_chat_template(
            msgs, tools=tools, add_generation_prompt=True, tokenize=True,
        )
    if hasattr(out, "input_ids"):
        out = list(out.input_ids)
    elif isinstance(out, dict):
        out = list(out["input_ids"])
    if out and isinstance(out[0], list):
        out = out[0]
    return [int(x) for x in out]


def load_expected_divergences(path):
    """Optional quarantine file: {"divergences": [{"request_index": int, "reason": str}, ...]}
    or simply a list of request indices to skip. Keyed on request index in
    corpus.jsonl (0-based), since that's the stable identity across reruns."""
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if isinstance(doc, list):
        return {int(i): "quarantined" for i in doc}
    out = {}
    for entry in doc.get("divergences", []):
        if isinstance(entry.get("substitute_messages"), list):
            continue  # a substituted row is compared, never quarantined
        out[int(entry["request_index"])] = entry.get("reason", "quarantined")
    return out


def _path_steps(path):
    """`messages[1].tool_calls[0].function.arguments` -> ['messages', 1, 'tool_calls', 0, ...]."""
    import re
    steps = []
    for m in re.finditer(r"\[(\d+)\]|\.?([A-Za-z_][A-Za-z0-9_]*)", path):
        steps.append(int(m.group(1)) if m.group(1) is not None else m.group(2))
    return steps


_MASK = object()


def _mask(root, path):
    cur = root
    steps = _path_steps(path)
    if not steps:
        return False
    for st in steps[:-1]:
        try:
            cur = cur[st]
        except (KeyError, IndexError, TypeError):
            return False
    try:
        cur[steps[-1]]
    except (KeyError, IndexError, TypeError):
        return False
    cur[steps[-1]] = _MASK
    return True


def _first_diff(a, b, path):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in list(a) + [k for k in b if k not in a]:
            if k not in a or k not in b:
                return f"{path}.{k}"
            d = _first_diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list) and isinstance(b, list):
        for i in range(max(len(a), len(b))):
            if i >= len(a) or i >= len(b):
                return f"{path}[{i}]"
            d = _first_diff(a[i], b[i], f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b or (a is _MASK and b is _MASK) else path


def load_substitutes(path, reqs):
    """{request_index: substitute messages} for divergence entries carrying a list
    `substitute_messages`. Each must carry `substitute_paths`, and the substitute must
    equal the corpus messages everywhere except at those paths."""
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if isinstance(doc, list):
        return {}
    out = {}
    for entry in doc.get("divergences", []):
        sub = entry.get("substitute_messages")
        if not isinstance(sub, list):
            continue
        idx = int(entry["request_index"])
        paths = entry.get("substitute_paths")
        if not isinstance(paths, list) or not paths:
            print(f"SUBSTITUTE-INVALID request#{idx}: substitute_paths missing", file=sys.stderr)
            sys.exit(2)
        a = {"messages": json.loads(json.dumps(reqs[idx]["messages"]))}
        b = {"messages": json.loads(json.dumps(sub))}
        for p in paths:
            _mask(a, p)
            _mask(b, p)
        d = _first_diff(a, b, "")
        if d:
            d = d.lstrip(".")
            print(f"SUBSTITUTE-INVALID request#{idx}: {d}", file=sys.stderr)
            sys.exit(2)
        out[idx] = sub
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--laiath-ids", required=True)
    ap.add_argument("--hf", required=True, help="HF tokenizer dir or hub id")
    ap.add_argument("--expected-divergences", default=None)
    args = ap.parse_args()

    # A decoded token (e.g. an emoji) that the console codec (gbk on a
    # Chinese-locale Windows) cannot encode must not abort the report.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.hf, trust_remote_code=True)

    reqs = load_jsonl(args.corpus)
    dumps = load_jsonl(args.laiath_ids)
    quarantine = load_expected_divergences(args.expected_divergences)
    substitutes = load_substitutes(args.expected_divergences, reqs)

    print(f"requests={len(reqs)}  dump_lines={len(dumps)}")

    total = 0
    mism = 0
    quarantined = 0
    substituted = 0
    no_ref = 0
    pos = 0  # dump cursor: counts dumped requests; a no-reference request is rejected by the engine and dumps nothing
    any_hard_fail = False

    for idx in range(len(reqs)):
        is_sub = idx in substitutes
        if is_sub:
            try:
                golden_ids(tok, reqs[idx])
                corpus_form_ok = True
            except Exception:
                corpus_form_ok = False
            if corpus_form_ok:
                total += 1
                mism += 1
                any_hard_fail = True
                if pos < len(dumps):
                    pos += 1
                print(f"request#{idx}: SUBSTITUTE-STALE (reference exists)")
                continue
        try:
            hf = golden_ids(tok, reqs[idx], substitutes[idx] if is_sub else None)
        except Exception as e:
            if is_sub:
                raise
            if idx not in quarantine:
                raise
            total += 1
            quarantined += 1
            no_ref += 1
            print(f"request#{idx}: NO REFERENCE (quarantined: {quarantine[idx]}) "
                  f"hf_error={type(e).__name__}: {e}")
            continue
        if pos >= len(dumps):
            break
        dump = dumps[pos]
        if dump.get("i") != pos:
            print(f"!! request#{idx}: dump counter i={dump.get('i')} != expected {pos} "
                  f"— dump/corpus order may have drifted (retry/skip?)")
        pos += 1
        la = [int(x) for x in dump["ids"]]
        if dump.get("n") is not None and dump["n"] != len(la):
            print(f"!! request#{idx}: dump integrity check failed, n={dump.get('n')} "
                  f"but len(ids)={len(la)}")
        total += 1
        same = (la == hf)

        if same:
            if is_sub:
                substituted += 1
                print(f"request#{idx}: PASS (len={len(la)}, substituted reference)")
            else:
                print(f"request#{idx}: PASS (len={len(la)})")
            continue

        if idx in quarantine:
            quarantined += 1
            print(f"request#{idx}: DIVERGENCE (quarantined: {quarantine[idx]})")
            continue

        mism += 1
        any_hard_fail = True
        same_count = len(la) == len(hf)
        diffs = [j for j in range(min(len(la), len(hf))) if la[j] != hf[j]]
        print(f"\n### request#{idx} FAIL  LAIATH_len={len(la)} HF_len={len(hf)} "
              f"count_equal={same_count} n_diff_pos={len(diffs)}")
        for j in diffs[:6]:
            ctx_la = tok.decode(la[max(0, j - 3):j + 3])
            print(f"   @ {j}: LAIATH={la[j]}({tok.decode([la[j]])!r}) "
                  f"HF={hf[j]}({tok.decode([hf[j]])!r})  ctx={ctx_la!r}")
        if len(la) != len(hf):
            print(f"   LEN DIFF {len(la) - len(hf)}; "
                  f"tail LAIATH {tok.decode(la[-12:])!r} | HF {tok.decode(hf[-12:])!r}")

    if len(dumps) != len(reqs) - no_ref:
        print(f"!! COUNT MISMATCH — request corpus has {len(reqs)} lines "
              f"({no_ref} without reference), dump has {len(dumps)}; "
              f"expected {len(reqs) - no_ref} (verify no requests errored/retried)")

    print("\n===== SUMMARY =====")
    print(f"requests compared: {total}")
    print(f"bit-identical:     {total - mism - quarantined}")
    print(f"quarantined:       {quarantined}")
    print(f"substituted:       {substituted}")
    print(f"divergent (hard):  {mism}")
    verdict = "ALL BIT-MATCH (or quarantined)" if not any_hard_fail else "DIVERGENCES FOUND — see above"
    print(f"VERDICT: {verdict}")

    sys.exit(1 if any_hard_fail else 0)


if __name__ == "__main__":
    main()
