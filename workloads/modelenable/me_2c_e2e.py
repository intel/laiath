#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tier 2c end to end: long-context continuation, tool call, stream == non-stream, completions, logprobs.

One server, one request at a time. `continuation` builds a prompt of `--ctx` tokens at run time (single-token words
that occur in repo docs/**/*.md and in the manifest refseq continuations, counted with the GGUF vocab) with a seeded key
sentence at depths 0.1, 0.5, 0.9, one request per depth. Every answer goes through the manifest marker / n-gram
loop check. No score.

Lines: `ME_2C case=<name> ...` per case, `ME_2C markers=<n> loops=<n>`, `ME_2C sample ...`; the last line is
`ME_2C PASS|FAIL` (exit 0 only on PASS). Report: <out>/me_2c.json (none for a one-sample PASS
subset, see report_line).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api_checks  # noqa: E402
import longctx_needle  # noqa: E402
import me_client  # noqa: E402
import me_report  # noqa: E402

DEPTHS = (0.1, 0.5, 0.9)
MIN_POOL = 200
TOP_K = 5
LOGPROB_TOKENS = 16
CASES = ("continuation", "tool_call", "stream_eq", "completions", "logprobs")
# The thought-budget wrapper patches these two attributes; the image case reads them (not longctx_needle's).
TEMPLATE_OVERHEAD = longctx_needle.TEMPLATE_OVERHEAD
ANSWER_TOKENS = longctx_needle.ANSWER_TOKENS
IMAGE_TOKEN_ID = 200054  # <|content_image|> placeholder row of the inkling2 prompt
IMAGE_FIXTURE = "img256"  # the 2c image case sends this fixture first
N_MERGED = {"img256": 64, "img576": 144, "img1024": 256}  # §C-EXPECT E1 (merged rows per fixture, WP5 make_fixtures.py)
IMAGE_MARKERS = 2  # the two image marker tokens around the rows (RT-7)


def load_fixtures(fixtures_dir):
    """[{name, path, prompt, expect_regex}] of `<fixtures_dir>/fixtures.json` (me_client.read_fixture_table)."""
    return me_client.read_fixture_table(fixtures_dir)


def image_message(fx, text):
    """User message: the fixture image part first, then `text`."""
    return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": me_client.data_url(fx["path"])}},
                                        {"type": "text", "text": text}]}


def parse_cases(spec, has_fixtures):
    """Case names of a `--cases` comma list (`all` = the five text cases, plus `image` with fixtures). `image` without
    fixtures raises ValueError (RT-27/RT-38)."""
    names = []
    for tok in [t.strip() for t in spec.split(",") if t.strip()]:
        names += (list(CASES) + (["image"] if has_fixtures else [])) if tok == "all" else [tok]
    bad = [n for n in names if n not in CASES + ("image",)]
    if bad:
        raise ValueError(f"unknown case {bad[0]}")
    if "image" in names and not has_fixtures:
        raise ValueError("image needs --fixtures")
    return list(dict.fromkeys(names))


def image_fill(ctx, max_ctx, n_merged):
    """Filler tokens of the image case: the text rule minus the image rows and their two markers (§C-EXPECT E3)."""
    return min(ctx, max_ctx - TEMPLATE_OVERHEAD - ANSWER_TOKENS - (n_merged + IMAGE_MARKERS))


def image_ptok_ok(ptok, fill, n_merged, max_ctx):
    """True when `usage.prompt_tokens` lies in prompt_tokens_range(fill + n_merged + 2, max_ctx)."""
    lo, hi = longctx_needle.prompt_tokens_range(fill + n_merged + IMAGE_MARKERS, max_ctx)
    return ptok is not None and lo <= ptok <= hi


def count_image_tokens(dump_path, fallback):
    """Count of the image token id in the last row of a LAIATH_DUMP_PROMPT_IDS file; `fallback` when it is absent."""
    if not dump_path or not Path(dump_path).exists():
        return fallback
    last = None
    for line in Path(dump_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            last = line
    return fallback if last is None else sum(1 for t in json.loads(last)["ids"] if t == IMAGE_TOKEN_ID)


def vocab_strings(gguf_path):
    # header-only stdlib reader: the `gguf` package rejects ggml types it does not know (e.g. 143 PTQ1_0)
    import me_manifest  # lazy: only the real-GGUF path needs it
    return list(me_manifest.read_gguf(gguf_path)[0]["tokenizer.ggml.tokens"])


def filler_words(gguf_path, manifest):
    """Single-token words (vocab word-start marker 'Ġ' or '▁' + 3..8 lowercase letters) found in repo docs and
    refseq text; the longctx_needle vocab sample when fewer than MIN_POOL occur."""
    vocab = vocab_strings(gguf_path)
    known = set(vocab)
    sp = longctx_needle.word_prefix(vocab)
    texts = [p.read_text(encoding="utf-8", errors="replace") for p in sorted((me_client.REPO / "docs").rglob("*.md"))]
    ref = me_client.REPO / manifest["refseq"]
    if ref.exists():
        for s in json.loads(ref.read_text(encoding="utf-8"))["sequences"]:
            texts.append("".join(vocab[i] for i in s["continuation_ids"]).replace(sp, " ").replace("Ċ", "\n"))
    found = {w for t in texts for w in re.findall(r"[a-z]{3,8}", t) if sp + w in known}
    return sorted(found) if len(found) >= MIN_POOL else longctx_needle.single_token_words(gguf_path)


def judge(name, text, markers, **fields):
    """Case record: ok/reason from the degeneracy check (a failed case keeps its own reason)."""
    reason = fields.pop("reason", None) or me_client.degeneracy_reason(text, markers)
    return {"name": name, "ok": reason is None, "reason": reason or "-", "text": text,
            "markers": len(me_client.scan_markers(text, markers)), "loop": me_client.ngram_loop(text), **fields}


def case_continuation(base, words, ctx, max_ctx, markers):
    """Filler of `ctx` tokens, capped so filler + template overhead + the answer fit in `max_ctx`."""
    fill = min(ctx, max_ctx - longctx_needle.TEMPLATE_OVERHEAD - longctx_needle.ANSWER_TOKENS)
    lo, hi = longctx_needle.prompt_tokens_range(fill, max_ctx)
    out = []
    for depth in DEPTHS:
        prompt, needle = longctx_needle.build_prompt(words, fill, depth=depth)
        r = longctx_needle.needle_request(base, prompt)
        ptok, found = r["prompt_tokens"], longctx_needle.needle_in_answer(r["text"], needle)
        reason = None
        if r["status"] != 200:
            reason = f"HTTP {r['status']}: {str(r['raw'])[:300]}"
        elif not found:
            reason = f"key {needle} not in the answer"
        elif ptok is None or not lo <= ptok <= hi:
            reason = f"prompt_tokens {ptok} outside {lo}..{hi}"
        out.append(judge("continuation", r["text"], markers, reason=reason, depth=depth, fill=fill, prompt_tokens=ptok,
                         range=f"{lo}..{hi}", needle_found=found))
    return out


def case_image(base, words, ctx, max_ctx, markers, fixtures, dump_path=None):
    """Fixture image first, then a continuation-key retrieval filler; the answer must carry the key, stop, and the
    served prompt_tokens must lie in the range of the image-adjusted fill."""
    fx = next(f for f in fixtures if f["name"] == IMAGE_FIXTURE)
    n_merged = N_MERGED[IMAGE_FIXTURE]
    fill = image_fill(ctx, max_ctx, n_merged)
    prompt, needle = longctx_needle.build_prompt(words, fill, depth=0.5)
    body = me_client.chat_body([image_message(fx, prompt)], request_id="image", enable_thinking=False,
                               temperature=0, max_tokens=ANSWER_TOKENS)
    status, resp = me_client.http_json(base + "/v1/chat/completions", body)
    reason, text, ptok, finish = None, "", None, None
    if status != 200 or not isinstance(resp, dict):
        reason = f"HTTP {status}: {str(resp)[:300]}"
    else:
        ch = resp["choices"][0]
        text, finish = ch["message"].get("content") or "", ch.get("finish_reason")
        ptok = resp.get("usage", {}).get("prompt_tokens")
    ptok_ok = image_ptok_ok(ptok, fill, n_merged, max_ctx)
    if reason is None:
        if not longctx_needle.needle_in_answer(text, needle):
            reason = f"key {needle} not in the answer"
        elif finish != "stop":
            reason = f"finish_reason={finish}"
        elif not ptok_ok:
            reason = f"prompt_tokens {ptok} outside {longctx_needle.prompt_tokens_range(fill + n_merged + IMAGE_MARKERS, max_ctx)}"
    return judge("image", text, markers, reason=reason, max_ctx=max_ctx, fill=fill, prompt_tokens=ptok,
                 image_tokens=count_image_tokens(dump_path, n_merged), ptok_ok=int(ptok_ok))


def tool_thinking(manifest):
    """Thinking mode of the tool_call / stream_eq requests: on when the model has one (manifest think_markers), else key omitted."""
    return True if manifest.get("think_markers") else None


def chat(prompt, rid, thinking, **kw):
    body = me_client.chat_body(prompt["messages"], request_id=rid, enable_thinking=thinking, temperature=0, **kw)
    if prompt.get("tools"):
        body["tools"] = prompt["tools"]
    return body


def case_tool_call(base, prompt, markers, thinking):
    status, resp = me_client.http_json(base + "/v1/chat/completions", chat(prompt, "tool", thinking, max_tokens=512))
    if status != 200 or not isinstance(resp, dict):
        return judge("tool_call", "", markers, reason=f"HTTP {status}: {str(resp)[:300]}")
    ch = resp["choices"][0]
    tcs = ch["message"].get("tool_calls") or []
    reason = None
    if ch.get("finish_reason") != "tool_calls" or not tcs:
        reason = f"finish_reason={ch.get('finish_reason')} tool_calls={len(tcs)}"
    else:
        try:
            args = json.loads(tcs[0]["function"]["arguments"])
        except (TypeError, ValueError, KeyError):
            reason = "arguments not JSON"
        else:
            if not api_checks.schema_ok(args, prompt["tools"][0]["function"]["parameters"]):
                reason = f"arguments {args!r} violate the tool schema"
    return judge("tool_call", json.dumps(tcs, ensure_ascii=False) + (ch["message"].get("content") or ""), markers, reason=reason)


def case_stream_eq(base, prompt, markers, thinking):
    body = chat(prompt, "stream", thinking, max_tokens=512)
    status, resp = me_client.http_json(base + "/v1/chat/completions", body)
    if status != 200 or not isinstance(resp, dict):
        return judge("stream_eq", "", markers, reason=f"HTTP {status}: {str(resp)[:300]}")
    sstatus, chunks = me_client.http_sse(base + "/v1/chat/completions", body)
    ok, why = api_checks.v_stream_eq(api_checks.assemble_sse(chunks), resp)
    msg = resp["choices"][0]["message"]
    text = (msg.get("content") or "") + (json.dumps(msg["tool_calls"], ensure_ascii=False) if msg.get("tool_calls") else "")
    return judge("stream_eq", text, markers,
                 reason=None if ok and sstatus == 200 else f"stream HTTP {sstatus}: {why}")


def case_completions(base, markers, stop_ids):
    body = {"model": me_client.MODEL, "prompt": "Reply with the single word: ok", "max_tokens": 256, "temperature": 0}
    status, resp = me_client.http_json(base + "/v1/completions", body)
    ok, why = api_checks.v_completions(status, resp)
    text = (resp["choices"][0].get("text") or "") if ok else ""
    reason = None if ok else why
    if ok and resp["choices"][0].get("finish_reason") != "stop":
        reason = f"finish_reason={resp['choices'][0].get('finish_reason')} (stop ids {stop_ids})"
    return judge("completions", text, markers, reason=reason)


def case_logprobs(base, markers):
    body = chat({"messages": [{"role": "user", "content": "Count from 1 to 100, one number per line."}]},
                "logprobs", False, max_tokens=LOGPROB_TOKENS, logprobs=True, top_logprobs=TOP_K)
    status, resp = me_client.http_json(base + "/v1/chat/completions", body)
    if status != 200 or not isinstance(resp, dict):
        return judge("logprobs", "", markers, reason=f"HTTP {status}: {str(resp)[:300]}")
    ok, why = api_checks.v_logprobs(resp)
    entries = resp["choices"][0].get("logprobs", {}).get("content") or []
    n = resp.get("usage", {}).get("completion_tokens")
    if ok and len(entries) != n:
        ok, why = False, f"{len(entries)} logprob entries for {n} completion tokens"
    for i, t in enumerate(entries if ok else []):
        vals = [e["logprob"] for e in t["top_logprobs"]]
        if len(vals) != TOP_K or vals != sorted(vals, reverse=True) or not all(math.isfinite(v) and v <= 0 for v in vals):
            ok, why = False, f"token {i}: top_logprobs not {TOP_K} sorted finite values <= 0"
            break
    return judge("logprobs", resp["choices"][0]["message"].get("content") or "", markers, reason=None if ok else why)


def env_echo(tag, srv, allow):
    """One `ME_ENV server=<tag> NAME=<value>` line per allowed name, read from srv.env (the env Popen gets)."""
    for name in dict.fromkeys(allow):
        print(f"ME_ENV server={tag} {name}={srv.env.get(name, 'unset')}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ctx", type=int, required=True, help="continuation filler tokens (capped so the prompt and answer fit in max_ctx)")
    ap.add_argument("--cases", default="all", help="comma list over continuation,tool_call,stream_eq,completions,logprobs,image, "
                    "or all (all includes image when --fixtures is given)")
    ap.add_argument("--fixtures", help="make_fixtures.py output dir; the image case needs it")
    ap.add_argument("--mmproj", help="appended to the server argv as --mmproj <path>")
    ap.add_argument("--exe", default=str(me_client.REPO / "laiath" / "target" / "release" / "laiath-api.exe"))
    ap.add_argument("--max-ctx", type=int, help="server --max-ctx (default: the manifest max_ctx)")
    ap.add_argument("--pool-blocks", type=int)
    ap.add_argument("--env-allow", action="append", default=[], help="LAIATH_* names kept in the server env (repeat or comma-separate)")
    ap.add_argument("--vram-cap", type=int, help="bytes; prints PERF_PEAK_VRAM and fails a vacuous reading")
    ap.add_argument("--vram-floor", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    prompts = json.loads((Path(__file__).parent / "prompts" / "me_prompts.json").read_text(encoding="utf-8"))
    tool_prompt = next(p for p in prompts if "2c" in p["tags"])
    markers = me_client.manifest_markers(manifest)
    try:
        cases = parse_cases(a.cases, bool(a.fixtures))
    except ValueError as e:
        print(f"ME_2C FAIL {e}")
        return 1
    fixtures = load_fixtures(a.fixtures) if "image" in cases else []
    max_ctx = a.max_ctx or manifest["max_ctx"]
    env = me_client.strip_env(os.environ, [n for x in a.env_allow for n in x.split(",") if n])
    argv_extra = list(manifest["server_args"]) + ["--max-ctx", max_ctx]
    if a.pool_blocks:
        argv_extra += ["--pool-blocks", a.pool_blocks]
    if a.mmproj:
        argv_extra += ["--mmproj", a.mmproj]
    words = filler_words(a.gguf, manifest)

    print(f"ME_2C manifest={a.manifest} ctx={a.ctx} max_ctx={max_ctx} cases={a.cases} filler_words={len(words)}", flush=True)
    srv = me_client.Server(a.exe, a.gguf, argv_extra, env, out / "2c")
    env_echo("2c", srv, [n for x in a.env_allow for n in x.split(",") if n])
    results, peak_line, vacuous = [], None, False
    free_before = me_client.gpu_free_bytes() if a.vram_cap else None
    srv.start()
    if srv.wait_ready():
        thinking = tool_thinking(manifest)
        if "continuation" in cases:
            results += case_continuation(srv.base, words, a.ctx, max_ctx, markers)
        if "tool_call" in cases:
            results.append(case_tool_call(srv.base, tool_prompt, markers, thinking))
        if "stream_eq" in cases:
            results.append(case_stream_eq(srv.base, tool_prompt, markers, thinking))
        if "completions" in cases:
            results.append(case_completions(srv.base, markers, manifest["stop_ids"]))
        if "logprobs" in cases:
            results.append(case_logprobs(srv.base, markers))
        if "image" in cases:
            results.append(case_image(srv.base, words, a.ctx, max_ctx, markers, fixtures, srv.env.get("LAIATH_DUMP_PROMPT_IDS")))
        if a.vram_cap:
            free_after = me_client.gpu_free_bytes()
            peak_line, vacuous = me_client.peak_vram_reading(srv.base, free_before, free_after, a.vram_cap, a.vram_floor)
    code = srv.stop()
    if not results:
        print(f"ME_2C FAIL server not ready, exit={code}")
        return 1

    for r in results:
        if r["name"] == "image":  # fixed field order: the V03/T03 evidence regexes read `ok=.. max_ctx=..` and the tail
            print(f"ME_2C case=image ok={str(r['ok']).lower()} max_ctx={r['max_ctx']} fill={r['fill']} prompt_tokens={r['prompt_tokens']} "
                  f"image_tokens={r['image_tokens']} ptok_ok={r['ptok_ok']} reason={r['reason']}", flush=True)
            continue
        extra = " ".join(f"{k}={r[k]}" for k in ("depth", "fill", "prompt_tokens", "range", "needle_found") if k in r)
        print(f"ME_2C case={r['name']} ok={str(r['ok']).lower()} reason={r['reason']} {extra}".rstrip(), flush=True)
    print(f"ME_2C markers={sum(r['markers'] for r in results)} loops={sum(r['loop'] for r in results)}")
    samples = [{"prompt_id": f"{r['name']}@{r.get('depth', '-')}", "text": r["text"]} for r in results]
    first = next((r for r in results if r["name"] == "continuation"), results[0])
    print(f"ME_2C sample case={first['name']} text={first['text'][:200]!r}")
    if peak_line:
        print(peak_line, flush=True)
    ok = all(r["ok"] for r in results) and not vacuous
    failures = [{"prompt_id": r["name"], "position": None, "layer": None, "reason": r["reason"]} for r in results if not r["ok"]]
    if vacuous:
        failures.append({"prompt_id": "peak_vram", "reason": "vacuous"})
    print(report_line(
        out, ok, samples, model=manifest["model"], gguf_sha256=manifest["gguf_sha256"],
        samples_used=len(results), failures=failures, cases=results,
        metrics={"cases": len(results), "cases_ok": sum(r["ok"] for r in results), "ctx": a.ctx, "max_ctx": max_ctx}))
    return 0 if ok else 1


def report_line(out, ok, samples, **fields):
    """Write <out>/me_2c.json and return the `ME_2C PASS|FAIL` line. A tier report needs at least two samples on PASS
    (skills/test/modelenable-tier-run.md:67, me_report.write); a PASS of a one-sample `--cases` subset (e.g. the T03
    `--cases image` canary) is not a tier report: it writes no me_2c.json, says so, and still prints `ME_2C PASS`."""
    if ok and len(samples) < 2:
        print(f"ME_2C report=none samples={len(samples)} reason=cases-subset-not-a-tier-report", flush=True)
        return "ME_2C PASS"
    return me_report.write(out, "2c", "PASS" if ok else "FAIL", samples=samples, **fields)


if __name__ == "__main__":
    sys.exit(main())
