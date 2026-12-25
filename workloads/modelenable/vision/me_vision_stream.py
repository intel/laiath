#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stop decision and stream equality on image prompts (inkling2_mini, S5 quality).

    me_vision_stream.py --fixtures D --gguf G --mmproj MP --manifest M --exe X [--prompts N --max-ctx N --pool-blocks N
                        --max-tokens N --out DIR]

For each of `--prompts` image prompts (fixtures.json rows, cycled): one greedy non-stream and one greedy stream request,
no `logit_bias` (the API forwards only its presence, engine_request.rs:156-162) and no max_tokens cap below the natural
end. The server runs with LAIATH_DUMP_LOGITS=<dir> and LAIATH_DUMP_LOGITS_MODE=ids: one index row per emitted
position. Dump row fields (laiath-engine-base/src/model/logits_dump.rs:96-98 write_row):
`{"phase": "prefill"|"decode", "seq", "pos", "row", "n_vocab", "chunk", "chosen"}`; `chosen` is the emitted token id.
Per prompt the verdict holds when a manifest stop id is chosen only on the last row, that row is a decode or prefill
row (a stop on the first emitted row is the prefill-site emission, RT-46), finish_reason is stop, the text carries no
control marker, and the stream (concatenated deltas, finish_reason) equals the non-stream response.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ME = HERE.parent
sys.path.insert(0, str(ME))
sys.path.insert(0, str(HERE))


# ---------------------------------------------------------------- pure helpers (offline-tested)

def request_rows(rows):
    """(rows of the one request, reason) from the C-LOGITS index lines written during it: they must form one seq."""
    seqs = {}
    for r in rows:
        seqs.setdefault(r.get("seq"), []).append(r)
    if len(seqs) != 1:
        return [], f"{len(seqs)} seqs in the dump rows of one request"
    return next(iter(seqs.values())), ""


def stop_verdict(rows, stop_ids):
    """(ok, stop_phase, reason): a stop id is chosen only on the last row, whose phase is decode or prefill."""
    if not rows:
        return False, None, "no dump rows"
    stops = set(stop_ids)
    early = [i for i, r in enumerate(rows[:-1]) if r["chosen"] in stops]
    if early:
        return False, rows[-1].get("phase"), f"stop id chosen at row {early[0]} of {len(rows)}"
    if rows[-1]["chosen"] not in stops:
        return False, rows[-1].get("phase"), "last row is not a stop id"
    if rows[-1].get("phase") not in ("decode", "prefill"):
        return False, rows[-1].get("phase"), f"stop row phase {rows[-1].get('phase')!r}"
    return True, rows[-1]["phase"], ""


def judge_prompt(ns, st, ns_rows, st_rows, stop_ids, markers, scan_fn):
    """ns/st = {text, reasoning, finish}; rows = the dump rows of that request. Returns (ok, stop_phase, reason, n_rows)."""
    ok, phase, why = stop_verdict(ns_rows, stop_ids)
    if not ok:
        return False, phase, f"non-stream: {why}", len(ns_rows)
    ok2, _, why2 = stop_verdict(st_rows, stop_ids)
    if not ok2:
        return False, phase, f"stream: {why2}", len(ns_rows)
    if ns["finish"] != "stop":
        return False, phase, f"finish_reason={ns['finish']}", len(ns_rows)
    if scan_fn(ns["text"], markers) or scan_fn(ns["reasoning"], markers):
        return False, phase, "control marker in the text", len(ns_rows)
    if (ns["text"], ns["reasoning"], ns["finish"]) != (st["text"], st["reasoning"], st["finish"]):
        return False, phase, "stream differs from non-stream", len(ns_rows)
    return True, phase, "", len(ns_rows)


def summary_lines(results, n_stop_ids):
    """results = [(ok, stop_phase, n_rows)]. Per-prompt `ME_STREAM prompt=<i> stop_phase=<p>` lines, the summary line
    (`ok` only when fired == prompts and decode_site + prefill_site == prompts) and the verdict line."""
    lines = [f"ME_STREAM prompt={i} stop_phase={ph}" for i, (_, ph, _) in enumerate(results)]
    n = len(results)
    fired = sum(1 for ok, _, _ in results if ok)
    dec = sum(1 for ok, ph, _ in results if ok and ph == "decode")
    pre = sum(1 for ok, ph, _ in results if ok and ph == "prefill")
    good = n > 0 and fired == n and dec + pre == n
    lines.append(f"ME_STREAM prompts={n} positions={sum(r for _, _, r in results)} stop_ids={n_stop_ids} fired={fired} "
                 f"decode_site={dec} prefill_site={pre}" + (" ok" if good else ""))
    lines.append("ME_STREAM PASS" if good else "ME_STREAM FAIL")
    return lines


def assemble(chunks):
    """(text, reasoning, finish_reason) of SSE chunks."""
    text = reasoning = ""
    fin = None
    for ch in chunks:
        c = (ch.get("choices") or [{}])[0]
        d = c.get("delta") or {}
        text += d.get("content") or ""
        reasoning += d.get("reasoning_content") or ""
        fin = c.get("finish_reason") or fin
    return text, reasoning, fin


# ---------------------------------------------------------------- driver

def main(argv=None):
    import me_client
    import me_metrics
    from me_vision_conf import server_argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--mmproj")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--exe", default=str(me_client.REPO / "laiath" / "target" / "release" / "laiath-api"))
    ap.add_argument("--max-ctx")
    ap.add_argument("--pool-blocks")
    ap.add_argument("--prompts", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=4096, help="natural-end budget; the replies stop long before it")
    ap.add_argument("--env-allow", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    table = me_client.read_fixture_table(a.fixtures, manifest)
    stop_ids = manifest["stop_ids"]
    markers = me_client.manifest_markers(manifest)
    logits_dir = out / "logits_stream"
    for stale in ("logits.jsonl", "logits.bin"):
        (logits_dir / stale).unlink(missing_ok=True)
    allow = [n for x in a.env_allow for n in x.split(",") if n]
    env = me_client.strip_env(os.environ, allow)
    env.update(LAIATH_DUMP_LOGITS=str(logits_dir), LAIATH_DUMP_LOGITS_MODE="ids")
    srv = me_client.Server(a.exe, a.gguf, server_argv(manifest, a), env, out / "stream")
    srv.start()
    results = []
    try:
        if not srv.wait_ready():
            print(f"ME_STREAM FAIL server not ready, exit={srv.stop()}", flush=True)
            return 1
        idx = logits_dir / "logits.jsonl"
        for i in range(a.prompts):
            r = table[i % len(table)]
            msgs = [me_client.image_message(r["path"], r["prompt"])]
            body = me_client.chat_body(msgs, temperature=0, max_tokens=a.max_tokens)
            n0 = len(me_metrics.read_jsonl(idx))
            status, resp = me_client.http_json(srv.base + "/v1/chat/completions", body)
            ns_rows, why_n = request_rows(me_metrics.read_jsonl(idx)[n0:])
            n1 = len(me_metrics.read_jsonl(idx))
            status_s, chunks = me_client.http_sse(srv.base + "/v1/chat/completions", body)
            st_rows, why_s = request_rows(me_metrics.read_jsonl(idx)[n1:])
            if status != 200 or status_s != 200 or not isinstance(resp, dict) or not resp.get("choices"):
                print(f"ME_STREAM prompt={i} reason=HTTP {status}/{status_s}", flush=True)
                results.append((False, None, 0))
                continue
            ch = resp["choices"][0]
            ns = {"text": (ch.get("message") or {}).get("content") or "",
                  "reasoning": (ch.get("message") or {}).get("reasoning_content") or "",
                  "finish": ch.get("finish_reason")}
            t, rs, fin = assemble(chunks)
            ok, phase, why, n_rows = judge_prompt(ns, {"text": t, "reasoning": rs, "finish": fin}, ns_rows, st_rows,
                                                  stop_ids, markers, me_client.scan_markers)
            if not ok:
                print(f"ME_STREAM prompt={i} image={r['name']} FAIL reason={why or why_n or why_s}", flush=True)
            results.append((ok, phase, n_rows))
    finally:
        srv.stop()
    lines = summary_lines(results, len(stop_ids))
    print("\n".join(lines), flush=True)
    return 0 if lines[-1].endswith("PASS") else 1


if __name__ == "__main__":
    sys.exit(main())
