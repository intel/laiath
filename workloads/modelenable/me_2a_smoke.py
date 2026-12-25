#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tier 2a smoke: does the model load, answer, reproduce and keep its output format.

Serves the GGUF, then sends each prompt tagged `2a` (prompts/me_prompts.json) with thinking on and off, twice,
greedy, one request at a time. Per (prompt, thinking) pair: the content of both runs is the expected answer (`match: exact`,
answer-only prompts) or contains it, the two runs are byte-identical (content and reasoning_content). Per cell: finish_reason `stop`, no matched stop
sequence, the last C-LOGITS ids line `chosen` is a manifest stop id, no manifest control marker, no n-gram loop,
reasoning split matches the thinking flag. Markers and stop ids come from the manifest only.

Lines: `ME_2A cell ...` per cell, the count line, `ME_2A sample ...`; the last line is `ME_2A PASS|FAIL`
(exit 0 only on PASS). Report: <out>/me_2a.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import me_client  # noqa: E402
import me_metrics  # noqa: E402
import me_report  # noqa: E402

RUNS = (1, 2)
BG_ROWS = 64  # committed tokens of one C-BGLOAD filler request (me_client._bg_filler max_tokens=64)


def own_decodes(rows, prompt_tokens, completion_tokens, stop_ids):
    """(decode rows of this request, reason when they cannot be attributed). `rows` are the C-LOGITS index lines
    written after the request started; with C-BGLOAD fillers they interleave other requests' rows, so they are
    grouped by `seq` (the engine request id). Only seqs whose first row here is their prefill row started during
    this request; this request's seq has that prefill row at pos prompt_tokens-1 (when usage gives prompt_tokens).
    Two such seqs (a filler with the same prompt length) are told apart by the committed count: completion tokens,
    or completion tokens + the stop id, then (still two) by the last row: a filler that is still running when the
    response returns can have that partial count, but its last row is not a stop id; still two or none is a FAIL,
    never a guess."""
    seqs = {}
    for r in rows:
        seqs.setdefault(r.get("seq"), []).append(r)
    cands = [g for g in seqs.values() if g[0]["phase"] == "prefill"]
    if isinstance(prompt_tokens, int) and prompt_tokens > 0:
        cands = [g for g in cands if g[0].get("pos") == prompt_tokens - 1]
    if len(cands) > 1 and isinstance(completion_tokens, int):
        cands = [g for g in cands if len(g) in (completion_tokens, completion_tokens + 1)]
    if len(cands) > 1:  # a finished filler is BG_ROWS rows not ending on a stop id
        cands = [g for g in cands if not (len(g) == BG_ROWS and g[-1]["chosen"] not in stop_ids)]
    if len(cands) > 1:  # a filler still running when the response returned has a partial count; ours ended on a stop id
        cands = [g for g in cands if g[-1]["chosen"] in stop_ids]
    if len(cands) != 1:
        return [], f"cannot attribute logits rows to this request ({len(cands)} candidate seqs)"
    return [r for r in cands[0] if r["phase"] == "decode"], ""


def run_cell(base, prompt, thinking, run, manifest, logits_dir, max_tokens):
    """One request and its verdict: `{id, status, reason, finish_reason, latency_ms, response_preview, ...}`."""
    on = "on" if thinking else "off"
    cell = {"id": f"{prompt['id']}:{on}:{run}", "prompt_id": prompt["id"], "thinking": on, "run": run,
            "status": "FAIL", "reason": "", "finish_reason": None, "latency_ms": 0.0, "response_preview": "",
            "content": "", "reasoning": "", "markers_hit": 0, "loop": False, "stop_ok": False, "split_ok": False}

    def fail(reason):
        cell.update(status="FAIL", reason=reason)
        return cell

    n_seen = len(me_metrics.read_jsonl(Path(logits_dir) / "logits.jsonl"))
    body = me_client.chat_body(prompt["messages"], request_id=cell["id"], enable_thinking=thinking,
                               temperature=0, max_tokens=max_tokens)
    t0 = time.monotonic()
    status, resp = me_client.http_json(base + "/v1/chat/completions", body)
    cell["latency_ms"] = (time.monotonic() - t0) * 1000
    if status != 200 or not isinstance(resp, dict):
        return fail(f"HTTP {status}: {str(resp)[:300]}")
    if not resp.get("choices"):
        return fail("no choices in response")
    choice = resp["choices"][0]
    msg = choice.get("message", {})
    content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or ""
    cell.update(content=content, reasoning=reasoning, finish_reason=choice.get("finish_reason"),
                response_preview=content[:200])
    if not content.strip():
        return fail("empty response content")

    markers = me_client.manifest_markers(manifest)
    hits = me_client.scan_markers(content, markers) + me_client.scan_markers(reasoning, markers)
    think_in_content = me_client.scan_markers(content, manifest["think_markers"])
    usage = resp.get("usage") or {}
    rows = me_metrics.read_jsonl(Path(logits_dir) / "logits.jsonl")[n_seen:]
    decodes, attrib = own_decodes(rows, usage.get("prompt_tokens"),
                                  usage.get("completion_tokens"), manifest["stop_ids"])
    cell.update(markers_hit=len(hits),
                loop=me_client.ngram_loop(content) or me_client.ngram_loop(reasoning),
                stop_ok=(cell["finish_reason"] == "stop" and resp.get("matched_stop_sequence") is None
                         and choice.get("matched_stop_sequence") is None
                         and bool(decodes) and decodes[-1]["chosen"] in manifest["stop_ids"]),
                split_ok=not think_in_content and bool(reasoning.strip()) == thinking)
    if cell["finish_reason"] != "stop":
        return fail(f"finish_reason={cell['finish_reason']}")
    bad = me_client.degeneracy_reason(content, markers) or me_client.degeneracy_reason(reasoning, markers)
    if bad:
        return fail(f"degenerate output: {bad}")
    if not cell["stop_ok"]:
        return fail("last decoded token is not a manifest stop id" if decodes else (attrib or "no decode line in the logits index"))
    if not cell["split_ok"]:
        return fail(f"reasoning split wrong: thinking={on}, reasoning_chars={len(reasoning)}, "
                    f"think markers in content={think_in_content}")
    cell["status"] = "PASS"
    return cell


def answer_ok(prompt, content):
    """`match: exact` (an answer-only prompt): the stripped content, less one trailing period, is the expected string;
    otherwise the expected string occurs in the content."""
    if prompt.get("expect_regex"):  # image prompts (--vision): the regex comes from fixtures.json
        return re.search(prompt["expect_regex"], content) is not None
    if prompt.get("match") == "exact":
        text = content.strip()
        return (text[:-1] if text.endswith((".", "。")) else text) == prompt["expected"]
    return prompt["expected"] in content


def image_prompts(manifest, fixtures_dir):
    """2a-shaped prompts for the fixture images: `{id, messages, expect_regex, image}`."""
    rows = me_client.read_fixture_table(fixtures_dir, manifest)
    return [{"id": f"img:{r['name']}", "messages": [me_client.image_message(r["path"], r["prompt"])],
             "expect_regex": r["expect_regex"], "image": True} for r in rows]


def image_token_count(ids_path, line_index, token_id):
    """Count of `token_id` in the `ids` of line `line_index` of the LAIATH_DUMP_PROMPT_IDS file (0 when absent)."""
    lines = me_metrics.read_jsonl(Path(ids_path)) if ids_path and Path(ids_path).exists() else []
    return sum(1 for t in lines[line_index]["ids"] if t == token_id) if line_index < len(lines) else 0


def judge_pairs(cells, prompts):
    """(expected_ok, identical_ok, failures): one entry per (prompt, thinking) pair."""
    exp_ok = same_ok = 0
    failures = []
    for p in prompts:
        for on in ("on", "off"):
            pair = [c for c in cells if c["prompt_id"] == p["id"] and c["thinking"] == on]
            if all(answer_ok(p, c["content"]) for c in pair):
                exp_ok += 1
            else:
                failures.append({"prompt_id": p["id"], "position": None, "layer": None,
                                 "reason": f"thinking={on}: content of a run is not {p.get('expected', p.get('expect_regex'))!r}"
                                           f" ({'regex' if p.get('expect_regex') else p.get('match', 'contains')})"})
            if len({(c["content"], c["reasoning"]) for c in pair}) == 1:
                same_ok += 1
            else:
                failures.append({"prompt_id": p["id"], "position": None, "layer": None,
                                 "reason": f"thinking={on}: run 1 and run 2 differ"})
    return exp_ok, same_ok, failures


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--exe", default=str(me_client.REPO / "laiath" / "target" / "release" / "laiath-api.exe"))
    ap.add_argument("--max-ctx", type=int, help="server --max-ctx (default: the manifest max_ctx)")
    ap.add_argument("--pool-blocks", type=int)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--env-allow", action="append", default=[], help="LAIATH_* names kept in the server env (repeat or comma-separate)")
    ap.add_argument("--radix-report", action="store_true",
                    help="print `ME_2A RADIX hits=H second_runs=S` (route=hit lines of the second greedy runs, from the server log) before the report; hits != second_runs fails the run")
    ap.add_argument("--build-side", choices=("head", "base"), help="print the SC-BUILD line of the served process; head exits 3 when not ok")
    ap.add_argument("--vision", action="store_true",
                    help="also run the image prompts of --fixtures (manifest `vision` section) and print `ME_2A vision images=<n> cells_ok=<a>/<b> image_tokens=<t>`")
    ap.add_argument("--fixtures", help="directory of make_fixtures.py output (fixtures.json + PNGs); needed with --vision")
    ap.add_argument("--mmproj", help="appended to the server argv as --mmproj <path>")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.vision and not (a.fixtures and a.mmproj):
        ap.error("--vision needs --fixtures and --mmproj")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    prompts = [p for p in json.loads((Path(__file__).parent / "prompts" / "me_prompts.json").read_text(encoding="utf-8"))
               if "2a" in p["tags"]]
    if a.vision:
        if not manifest.get("vision"):
            print("ME_2A FAIL --vision given but the manifest has no `vision` section")
            return 1
        prompts += image_prompts(manifest, a.fixtures)
    logits_dir = out / "logits_2a"
    allow = [n for x in a.env_allow for n in x.split(",") if n]
    env = me_client.strip_env(os.environ, allow)
    env.update(LAIATH_DUMP_LOGITS=str(logits_dir), LAIATH_DUMP_LOGITS_MODE="ids")
    # The server truncates the index only at its first row (logits_dump.rs File::create, lazy), so a
    # file left by an earlier run would make the first cell's pre-request line count stale.
    for stale in ("logits.jsonl", "logits.bin"):
        (logits_dir / stale).unlink(missing_ok=True)
    argv_extra = list(manifest["server_args"]) + ["--max-ctx", a.max_ctx or manifest["max_ctx"]]
    if a.pool_blocks:
        argv_extra += ["--pool-blocks", a.pool_blocks]
    if a.mmproj:
        argv_extra += ["--mmproj", a.mmproj]
    ids_path = env.get("LAIATH_DUMP_PROMPT_IDS")
    image_ids = {}  # image prompt id -> ids-file line index of its first request

    print(f"ME_2A manifest={a.manifest} stop_ids={manifest['stop_ids']} markers={len(manifest['control_markers'])}", flush=True)
    srv = me_client.Server(a.exe, a.gguf, argv_extra, env, out / "2a")
    srv.start()
    cells = []
    if srv.wait_ready():
        if a.build_side and not me_client.print_build_line(srv, a.build_side) and a.build_side == "head":
            print("SC-BUILD FAIL served process maps libraries outside the HEAD build or maps the multicard dll", flush=True)
            srv.stop()
            return 3
        for p in prompts:
            for thinking in (True, False):
                for run in RUNS:
                    if p.get("image") and p["id"] not in image_ids:
                        image_ids[p["id"]] = len(me_metrics.read_jsonl(Path(ids_path))) if ids_path and Path(ids_path).exists() else 0
                    c = run_cell(srv.base, p, thinking, run, manifest, logits_dir, a.max_tokens)
                    cells.append(c)
                    print(f"ME_2A cell id={c['id']} verdict={c['status']} reason={c['reason'] or '-'} "
                          f"finish={c['finish_reason']} ms={c['latency_ms']:.0f}", flush=True)
    code = srv.stop()
    if not cells:
        print(f"ME_2A FAIL server not ready, exit={code}")
        return 1

    exp_ok, same_ok, failures = judge_pairs(cells, prompts)
    n, n_pass = len(cells), sum(c["status"] == "PASS" for c in cells)
    http_fail = sum(c["status"] == "FAIL" and c["reason"].startswith("HTTP") for c in cells)
    gate_fail = sum(c["status"] == "FAIL" and c["reason"].startswith("degenerate") for c in cells)
    failures += [{"prompt_id": c["prompt_id"], "position": None, "layer": None,
                  "reason": f"thinking={c['thinking']} run {c['run']}: {c['reason']}"} for c in cells if c["status"] == "FAIL"]
    pairs = 2 * len(prompts)
    print(f"ME_2A cells={n} expected_ok={exp_ok}/{pairs} identical_ok={same_ok}/{pairs} "
          f"markers_hit={sum(c['markers_hit'] for c in cells)} loops={sum(c['loop'] for c in cells)} "
          f"stop_ok={sum(c['stop_ok'] for c in cells)}/{n} split_ok={sum(c['split_ok'] for c in cells)}/{n}")
    print(f"ME_2A n_pass={n_pass}/{n} http_fail={http_fail} content_gate_fail={gate_fail}")
    samples = [{"prompt_id": c["prompt_id"], "thinking": c["thinking"], "text": c["content"]}
               for c in cells if c["run"] == 1][:4]
    for s in samples:
        print(f"ME_2A sample prompt_id={s['prompt_id']} thinking={s['thinking']} text={s['text'][:200]!r}")
    for f in failures:
        texts = [c["content"] for c in cells if c["prompt_id"] == f["prompt_id"] and f"thinking={c['thinking']}" in f["reason"]]
        print(f"ME_2A failure prompt_id={f['prompt_id']} reason={f['reason']} texts={[t[:120] for t in texts]!r}")
    ok = n_pass == n and exp_ok == same_ok == pairs
    if a.vision:
        img_cells = [c for c in cells if c["prompt_id"] in image_ids]
        tok_id = manifest["vision"]["image_token_id"]
        image_tokens = sum(image_token_count(ids_path, i, tok_id) for i in image_ids.values())
        print(f"ME_2A vision images={len(image_ids)} cells_ok={sum(c['status'] == 'PASS' for c in img_cells)}/{len(img_cells)} "
              f"image_tokens={image_tokens}", flush=True)
    if a.radix_report:
        import me_radix_hit  # one INKLING2-RADIX line per request, in request (= cell) order
        routes = [r[1].get("route") for r in me_radix_hit.parse_clog(srv.snapshot())["radix"]]
        second = [i for i, c in enumerate(cells) if c["run"] == 2]
        if len(routes) != len(cells):
            print(f"ME_2A RADIX hits=0 second_runs={len(second)} mismatch=lines:{len(routes)} cells:{len(cells)}")
            hits = 0
        else:
            hits = sum(routes[i] == "hit" for i in second)
            print(f"ME_2A RADIX hits={hits} second_runs={len(second)}")
        if hits != len(second):
            ok = False
            failures.append({"prompt_id": None, "position": None, "layer": None,
                             "reason": f"radix: {hits} route=hit lines for {len(second)} second runs"})
    print(me_report.write(
        out, "2a", "PASS" if ok else "FAIL", model=manifest["model"], gguf_sha256=manifest["gguf_sha256"],
        samples_used=len(prompts), samples=samples, failures=failures, cells=cells,
        metrics={"cells": n, "cells_pass": n_pass, "expected_ok": exp_ok, "identical_ok": same_ok, "pairs": pairs}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
