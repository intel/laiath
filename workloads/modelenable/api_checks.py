#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L1 client-API checks on the served model (V03): thinking default and partition, tool_calls shape for each
schema type, stream == non-stream (greedy), logprobs, /v1/completions (plain, logprobs, stream, stop string),
finish_reason enum, stop on a manifest stop id (the ids and the model key come from the manifest, never from this file).

Row lines:  API_ROW <name>=<ok|fail> [fields] reason=<...>   (evidence format of V03)
Decision echo (one per row):  API_DECISION name=<name> verdict=<ok|fail> reason=<...>
Raw echo (one per judged response, before the rows):  API_RAW rid=<request id> <compact json of the response>
(the stream row adds API_RAW rid=api-stream-<tag>-stream assembled={"reasoning":..,"content":..,"tool_calls":[..],"finish_reason":..}).
partition_prompt is the minicpm5 thinking-on render (hard-coded, not from the manifest); another model fails closed
through the prompt_tokens guard of v_partition_replay.
Last line:  API_CHECKS PASS | API_CHECKS FAIL failed=<rows>.  The row verdicts are pure functions (v_*) so
ULT canned payloads exercise them. No wall-clock kill. Every request sets enable_thinking explicitly except the
thinking_default row, which sends none.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import me_client  # noqa: E402

FINISH_ENUM = {"stop", "length", "tool_calls"}
THINK_MARKERS = ("<think>", "</think>")

# one tool per JSON-schema type of the parameter `value`: (schema, user instruction)
TOOL_CASES = {
    "string": ({"type": "string"}, "Call set_value_string with value 'alice'."),
    "integer": ({"type": "integer"}, "Call set_value_integer with value 42."),
    "number": ({"type": "number"}, "Call set_value_number with value 3.5."),
    "boolean": ({"type": "boolean"}, "Call set_value_boolean with value true."),
    "array": ({"type": "array", "items": {"type": "string"}}, "Call set_value_array with value ['a', 'b', 'c']."),
    "object": ({"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}}, "required": ["x", "y"]},
               "Call set_value_object with value {x: 1, y: 2}."),
    "enum": ({"type": "string", "enum": ["red", "green", "blue"]}, "Call set_value_enum with value green."),
}


def tools_for(kind):
    schema, _ = TOOL_CASES[kind]
    return [{"type": "function", "function": {"name": f"set_value_{kind}", "description": f"Store a {kind} value.",
                                              "parameters": {"type": "object", "properties": {"value": schema}, "required": ["value"]}}}]


# ---------------------------------------------------------------- pure verdicts: (ok, reason)
def schema_ok(value, schema):
    t = schema.get("type")
    if "enum" in schema and value not in schema["enum"]:
        return False
    if t == "string":
        return isinstance(value, str)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "array":
        return isinstance(value, list) and all(schema_ok(v, schema.get("items", {})) for v in value)
    if t == "object":
        if not isinstance(value, dict) or any(k not in value for k in schema.get("required", [])):
            return False
        return all(schema_ok(value[k], s) for k, s in schema.get("properties", {}).items() if k in value)
    return True


def raw_line(rid, resp):
    """One physical line carrying a judged response, so every verdict can be re-judged from the log."""
    return f"API_RAW rid={rid} " + json.dumps(resp, ensure_ascii=True, separators=(",", ":"))


def v_thinking_default(resp):
    m = resp["choices"][0]["message"]
    ok = bool((m.get("reasoning_content") or "").strip())
    return ok, "ok" if ok else "no reasoning_content with the template default"


def v_partition(raw, reasoning, content):
    """Exact split at the single </think> of raw: reasoning == raw before it, content == raw after it.
    A leading <think> is dropped; only boundary whitespace (.strip()) is ignored, interior text is compared exactly."""
    if raw is None:
        return False, "raw_unavailable (no replay text)"
    reasoning, content = reasoning or "", content or ""
    if any(mk in reasoning or mk in content for mk in THINK_MARKERS):
        return False, "think marker left in reasoning_content/content"
    if not reasoning.strip():
        return False, "empty reasoning_content with thinking on"
    n = raw.count("</think>")
    if n != 1:
        return False, f"raw has {n} </think> (want 1)"
    head, tail = raw.split("</think>")
    if head.lstrip().startswith("<think>"):
        head = head.lstrip()[len("<think>"):]
    if "<think>" in head or "<think>" in tail:
        return False, "stray <think> in raw"
    if reasoning.strip() != head.strip():
        return False, "split: reasoning != raw before </think>"
    if content.strip() != tail.strip():
        return False, "split: content != raw after </think>"
    return True, "ok"


def partition_prompt(text):
    """The string the minicpm5 template renders for one user message, enable_thinking true, generation prompt (BOS included)."""
    return "<s><|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n"


def v_partition_replay(chat_resp, raw_resp):
    """Partition verdict of a chat response against the text of a greedy raw-prompt replay of the same prompt."""
    c_pt = (chat_resp.get("usage") or {}).get("prompt_tokens")
    r_pt = (raw_resp.get("usage") or {}).get("prompt_tokens")
    if c_pt != r_pt:
        return False, f"replay prompt_tokens {r_pt} != chat {c_pt}"
    fa, fb = chat_resp["choices"][0].get("finish_reason"), raw_resp["choices"][0].get("finish_reason")
    if fa != "stop" or fb != "stop":
        return False, f"finish_reason chat={fa} replay={fb} (want stop)"
    m = chat_resp["choices"][0]["message"]
    raw = raw_resp["choices"][0].get("text")
    ok, why = v_partition(raw, m.get("reasoning_content"), m.get("content"))
    if not ok:
        c_ct = (chat_resp.get("usage") or {}).get("completion_tokens")
        r_ct = (raw_resp.get("usage") or {}).get("completion_tokens")
        why += f" chat completion_tokens={c_ct} replay={r_ct}"
    return ok, why


def v_tool(resp, kind):
    ch = resp["choices"][0]
    tcs = ch["message"].get("tool_calls") or []
    if ch.get("finish_reason") != "tool_calls":
        return False, f"finish_reason={ch.get('finish_reason')}"
    if not tcs:
        return False, "no tool_calls"
    fn = tcs[0].get("function", {})
    try:
        args = json.loads(fn.get("arguments"))
    except (TypeError, ValueError):
        return False, "arguments not JSON"
    if fn.get("name") != f"set_value_{kind}":
        return False, f"name={fn.get('name')}"
    if not isinstance(args, dict) or "value" not in args:
        return False, "no value argument"
    ok = schema_ok(args["value"], TOOL_CASES[kind][0])
    return ok, "ok" if ok else f"value {args['value']!r} violates the {kind} schema"


def assemble_sse(chunks):
    """Join SSE deltas: content, reasoning_content, tool calls by index, finish_reason, usage."""
    out = {"content": "", "reasoning": "", "tools": {}, "finish_reason": None, "usage": None}
    for c in chunks:
        if c.get("usage"):
            out["usage"] = c["usage"]
        for ch in c.get("choices") or []:
            d = ch.get("delta") or {}
            out["content"] += d.get("content") or ""
            out["reasoning"] += d.get("reasoning_content") or ""
            for tc in d.get("tool_calls") or []:
                t = out["tools"].setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                t["name"] = t["name"] or fn.get("name") or ""
                t["arguments"] += fn.get("arguments") or ""
            if ch.get("finish_reason"):
                out["finish_reason"] = ch["finish_reason"]
    return out


def stream_echo(tag, asm):
    tools = [{"name": t["name"], "arguments": t["arguments"]} for _, t in sorted(asm["tools"].items())]
    return (f"API_RAW rid=api-stream-{tag}-stream assembled="
            + json.dumps({"reasoning": asm["reasoning"], "content": asm["content"], "tool_calls": tools,
                          "finish_reason": asm["finish_reason"]}, ensure_ascii=True, separators=(",", ":")))


def _args(a):
    try:
        return json.loads(a)
    except (TypeError, ValueError):
        return a


def v_stream_eq(asm, resp):
    ch = resp["choices"][0]
    m = ch["message"]
    tools = [(t["function"].get("name"), _args(t["function"].get("arguments"))) for t in (m.get("tool_calls") or [])]
    stools = [(v["name"], _args(v["arguments"])) for _, v in sorted(asm["tools"].items())]
    bad = []
    if asm["content"] != (m.get("content") or ""):
        bad.append("content")
    if asm["reasoning"] != (m.get("reasoning_content") or ""):
        bad.append("reasoning_content")
    if stools != tools:
        bad.append("tool_calls")
    if asm["finish_reason"] != ch.get("finish_reason"):
        bad.append("finish_reason")
    return not bad, "ok" if not bad else "differs: " + ",".join(bad)


def v_logprobs(resp):
    lp = resp["choices"][0].get("logprobs")
    if not lp or not lp.get("content"):
        return False, "no logprobs.content"
    for i, t in enumerate(lp["content"]):
        x = t.get("logprob")
        if not isinstance(x, (int, float)) or not math.isfinite(x) or x > 1e-6:
            return False, f"token {i} logprob {x!r} not finite <= 0"
        top = t.get("top_logprobs") or []
        if not top:
            return False, f"token {i} has no top_logprobs"
        best = max(top, key=lambda e: e.get("logprob", -math.inf))
        if best.get("token") != t.get("token"):
            return False, f"token {i} top-1 {best.get('token')!r} != emitted {t.get('token')!r}"
    return True, "ok"


def v_completions(status, resp):
    ok = status == 200 and isinstance(resp, dict) and bool((resp.get("choices") or [{}])[0].get("text", "").strip())
    return ok, "ok" if ok else f"HTTP {status} or empty text"


def v_completions_logprobs(status, resp):
    """legacy completions logprobs: one finite logprob <= 0 per generated token."""
    if status != 200 or not isinstance(resp, dict):
        return False, f"HTTP {status}"
    lp = (resp.get("choices") or [{}])[0].get("logprobs") or {}
    toks, vals = lp.get("tokens") or [], lp.get("token_logprobs") or []
    if not toks or len(toks) != len(vals):
        return False, f"tokens={len(toks)} token_logprobs={len(vals)}"
    for i, x in enumerate(vals):
        if not isinstance(x, (int, float)) or not math.isfinite(x) or x > 1e-6:
            return False, f"token {i} logprob {x!r} not finite <= 0"
    return True, "ok"


def assemble_completions_sse(chunks):
    """Join /v1/completions SSE frames: text and the last non-empty finish_reason."""
    out = {"text": "", "finish_reason": None}
    for c in chunks:
        for ch in c.get("choices") or []:
            out["text"] += ch.get("text") or ""
            if ch.get("finish_reason"):
                out["finish_reason"] = ch["finish_reason"]
    return out


def v_completions_stream(asm, resp):
    ch = (resp.get("choices") or [{}])[0]
    ok = bool(ch.get("text", "").strip()) and asm["text"] == ch.get("text") and asm["finish_reason"] == ch.get("finish_reason")
    return ok, "ok" if ok else "assembled SSE text/finish_reason differs from the non-stream completion"


def v_completions_stop_string(free_text, status, resp, stop):
    """free_text is the same greedy request without a stop string; it must contain the stop string."""
    if stop not in free_text:
        return False, f"premise: unstopped text has no {stop!r}"
    if status != 200 or not isinstance(resp, dict):
        return False, f"HTTP {status}"
    ch = (resp.get("choices") or [{}])[0]
    ok = ch.get("finish_reason") == "stop" and stop not in ch.get("text", "")
    return ok, "ok" if ok else f"finish_reason={ch.get('finish_reason')} stop string in text={stop in ch.get('text', '')}"


def v_finish_enum(reasons):
    bad = sorted({r for r in reasons if r not in FINISH_ENUM}, key=str)
    ok = bool(reasons) and not bad
    return ok, "ok" if ok else (f"outside enum: {bad}" if bad else "no finish_reason seen")


def v_stop(resp, max_tokens):
    ch = resp["choices"][0]
    n = (resp.get("usage") or {}).get("completion_tokens")
    ok = ch.get("finish_reason") == "stop" and n is not None and n < max_tokens
    return ok, "ok" if ok else f"finish_reason={ch.get('finish_reason')} completion_tokens={n} max={max_tokens}"


# ---------------------------------------------------------------- requests
def chat(base, text, rid, thinking, **kw):
    body = me_client.chat_body([{"role": "user", "content": text}], request_id=rid, enable_thinking=thinking, temperature=0, **kw)
    st, resp = me_client.http_json(base + "/v1/chat/completions", body)
    if st != 200:
        raise RuntimeError(f"{rid}: HTTP {st}: {str(resp)[:200]}")
    return body, resp


def run_rows(base, stop_ids):
    """[(name, ok, reason, extra_fields)] in evidence order; stop_ids = the manifest stop_ids."""
    rows, finishes = [], []

    def add(name, res, fields=""):
        rows.append((name, res[0], res[1], fields))

    def note(resp, rid):
        finishes.extend(c.get("finish_reason") for c in resp["choices"])
        print(raw_line(rid, resp), flush=True)

    def guarded(name, fn):
        try:
            fn()
        except Exception as e:  # a transport/shape error is that row's failure, later rows still run
            rows.append((name, False, f"{type(e).__name__}: {e}", ""))

    def r_default():
        _, r = chat(base, "Briefly, why is the sky blue?", "api-thinking-default", None, max_tokens=192)
        note(r, "api-thinking-default")
        add("thinking_default", v_thinking_default(r))

    def r_partition():
        text = "What is 17 times 3? Think, then answer."
        _, r = chat(base, text, "api-partition", True, max_tokens=192)
        note(r, "api-partition")
        body = {"model": me_client.MODEL, "prompt": partition_prompt(text), "raw_prompt": True, "max_tokens": 192, "temperature": 0,
                "execution_plan": {"lineage": {"request_id": "api-partition-raw"}}}
        st, rr = me_client.http_json(base + "/v1/completions", body)
        if st != 200:
            add("thinking_partition", (False, f"raw replay HTTP {st}"))
            return
        note(rr, "api-partition-raw")
        add("thinking_partition", v_partition_replay(r, rr))

    def r_tools():
        bad = []
        for kind, (_, ask) in TOOL_CASES.items():
            _, r = chat(base, ask, f"api-tool-{kind}", False, max_tokens=256, tools=tools_for(kind), tool_choice="auto")
            note(r, f"api-tool-{kind}")
            ok, why = v_tool(r, kind)
            if not ok:
                bad.append(f"{kind}: {why}")
        add("tool_calls_shape", (not bad, "ok" if not bad else "; ".join(bad)), f"types={len(TOOL_CASES)} ")

    def r_stream():
        cases = [("plain", False, "Name three primary colors.", {}),
                 ("thinking", True, "What is 9 plus 8?", {}),
                 ("tool", False, TOOL_CASES["integer"][1], {"tools": tools_for("integer"), "tool_choice": "auto"})]
        bad = []
        for tag, th, text, extra in cases:
            body, r = chat(base, text, f"api-stream-{tag}", th, max_tokens=96 if tag != "tool" else 256, **extra)
            note(r, f"api-stream-{tag}")
            sbody = dict(body, execution_plan={"lineage": {"request_id": f"api-stream-{tag}-sse"}})
            st, chunks = me_client.http_sse(base + "/v1/chat/completions", sbody)
            asm = assemble_sse(chunks)
            print(stream_echo(tag, asm), flush=True)
            if asm["finish_reason"]:
                finishes.append(asm["finish_reason"])
            ok, why = v_stream_eq(asm, r) if st == 200 else (False, f"HTTP {st}")
            if not ok:
                bad.append(f"{tag}: {why}")
        add("stream_eq_nonstream", (not bad, "ok" if not bad else "; ".join(bad)), f"splits={len(cases)} ")

    def r_logprobs():
        _, r = chat(base, "Say hello in one word.", "api-logprobs", False, max_tokens=16, logprobs=True, top_logprobs=2)
        note(r, "api-logprobs")
        add("logprobs", v_logprobs(r))

    def r_completions():
        body = {"model": me_client.MODEL, "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0,
                "execution_plan": {"lineage": {"request_id": "api-completions"}}}
        st, r = me_client.http_json(base + "/v1/completions", body)
        if st == 200:
            note(r, "api-completions")
        add("completions", v_completions(st, r))

    def comp(prompt, rid, **kw):
        body = {"model": me_client.MODEL, "prompt": prompt, "max_tokens": 24, "temperature": 0,
                "execution_plan": {"lineage": {"request_id": rid}}, **kw}
        return body, *me_client.http_json(base + "/v1/completions", body)

    def r_comp_logprobs():
        _, st, r = comp("The capital of France is", "api-comp-logprobs", logprobs=2)
        if st == 200:
            note(r, "api-comp-logprobs")
        add("completions_logprobs", v_completions_logprobs(st, r))

    def r_comp_stream():
        body, st, r = comp("Name three primary colors:", "api-comp-stream")
        if st != 200:
            add("completions_stream", (False, f"HTTP {st}"))
            return
        note(r, "api-comp-stream")
        sst, chunks = me_client.http_sse(base + "/v1/completions", dict(body, execution_plan={"lineage": {"request_id": "api-comp-stream-sse"}}))
        if sst == 200:
            print("API_RAW rid=api-comp-stream-sse assembled="
                  + json.dumps(assemble_completions_sse(chunks), ensure_ascii=True, separators=(",", ":")), flush=True)
        add("completions_stream", v_completions_stream(assemble_completions_sse(chunks), r) if sst == 200 else (False, f"HTTP {sst}"))

    def r_comp_stop_string():
        prompt, stop = "Count from one to ten in digits separated by commas: 1, 2, 3,", "5"
        _, st0, free = comp(prompt, "api-comp-free", max_tokens=32)
        if st0 == 200 and isinstance(free, dict):
            print(raw_line("api-comp-free", free), flush=True)
        _, st, r = comp(prompt, "api-comp-stopstr", max_tokens=32, stop=[stop])
        if st == 200:
            note(r, "api-comp-stopstr")
        free_text = (free.get("choices") or [{}])[0].get("text", "") if st0 == 200 and isinstance(free, dict) else ""
        add("completions_stop_string", v_completions_stop_string(free_text, st, r, stop))

    stop_resp = {}

    def r_stop_fetch():
        mt = 256
        _, r = chat(base, "Reply with exactly the single word: OK", "api-stop", False, max_tokens=mt)
        note(r, "api-stop")
        stop_resp.update(r=r, mt=mt)

    for name, fn in (("thinking_default", r_default), ("thinking_partition", r_partition), ("tool_calls_shape", r_tools),
                     ("stream_eq_nonstream", r_stream), ("logprobs", r_logprobs), ("completions", r_completions),
                     ("completions_logprobs", r_comp_logprobs), ("completions_stream", r_comp_stream),
                     ("completions_stop_string", r_comp_stop_string), ("stop_ids", r_stop_fetch)):
        guarded(name, fn)
    if "r" in stop_resp:
        ok, why = v_stop(stop_resp["r"], stop_resp["mt"])
        rows.append(("stop_ids", ok, why, f"ids={','.join(map(str, stop_ids))} completion_tokens={(stop_resp['r'].get('usage') or {}).get('completion_tokens')} "))
    ok, why = v_finish_enum(finishes)
    rows.insert(len(rows) - 1, ("finish_reason_enum", ok, why, f"seen={sorted(set(map(str, finishes)))} "))
    return rows


def render(rows):
    out = []
    for name, ok, why, fields in rows:
        out.append(f"API_ROW {name}={'ok' if ok else 'fail'} {fields}reason={why}")
    for name, ok, why, _ in rows:
        out.append(f"API_DECISION name={name} verdict={'ok' if ok else 'fail'} reason={why}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--exe", default=str(me_client.REPO / "laiath" / "target" / "release" / "laiath-api.exe"))
    ap.add_argument("--manifest", default=str(Path(__file__).resolve().parent / "manifests" / "minicpm5_15b_a25b.json"))
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--pool-blocks", type=int, default=None)
    ap.add_argument("--max-concurrent", type=int, default=1)
    ap.add_argument("--env-allow", action="append", default=["LAIATH_SAFE_USM_MB"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    stop_ids = json.loads(Path(a.manifest).read_text(encoding="utf-8"))["stop_ids"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    allow = [n for x in a.env_allow for n in x.split(",") if n]
    env = me_client.strip_env(os.environ, allow)
    print(f"SERVER_ENV names={','.join(me_client.laiath_names(env)) or '-'} allow={','.join(allow) or '-'}", flush=True)
    extra = ["--max-concurrent", a.max_concurrent, "--max-ctx", a.max_ctx]
    if a.pool_blocks:
        extra += ["--pool-blocks", a.pool_blocks]
    extra += ["--kv-cache-dtype", "bf16", "--no-mtp"]
    srv = me_client.Server(a.exe, a.gguf, extra, env, out)
    srv.start()
    rows = []
    if srv.wait_ready():
        rows = run_rows(srv.base, stop_ids)
    else:
        rows = [("server_ready", False, f"server exited {srv.exit_code()} before ready", "")]
    srv.stop()
    nfault = len(me_client.fault_lines(srv.snapshot()))
    rows.append(("gpu_fault", nfault == 0, "ok" if nfault == 0 else "fault lines in server log", f"count={nfault} "))
    for l in render(rows):
        print(l)
    bad = [r[0] for r in rows if not r[1]]
    print("API_CHECKS PASS" if not bad else f"API_CHECKS FAIL failed={','.join(bad)}", flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
