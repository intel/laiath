#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Record real tool_call fixtures from a running laiath-api (V07 capture, WP19).

Separate from gen_tool_goldens.py, which stays offline and engine-free. The prompt is rendered with
the reference Jinja (gen_render_goldens) and sent to POST <url>/v1/completions (no engine tool parser
in the path). That endpoint wraps `prompt` as ONE user message and re-applies the chat template
(completions.rs), so the model saw template(user=<prompt>), not the pre-template render stored in the
fixture `prompt` field (see `prompt_note`, `request_path`). The model output is genuine native-format
output; V07 proves the parser on that output, not prompt-render fidelity. The raw output is parsed by
this file's own Python native-format parser
(<tool_call><function=NAME><parameter=P>VALUE</parameter></function></tool_call>) with schema coercion.
The result must equal the scenario's `pinned_expected` (hand-written from the prompt); `expected_calls`
written is that pinned value, never anything derived from the engine.

Row arch gemma4: the request goes to POST <url>/v1/chat/completions with `messages`, `tools` and
`tool_choice: "none"` (the engine tool router is bypassed, so the text is the model's raw output and the
model input is exactly the chat-template render stored in `prompt`), and the output is parsed by this
file's gemma4 native-format parser (`<|tool_call>call:NAME{k:<|"|>str<|"|>,n:1,...}<tool_call|>`: `<|"|>`
strings, bare numbers/bools/null, nested {} and [], unquoted keys). The fixture records `request_path`.

Parser invoke_tool_json (Inkling-2-Mini): the call form is `NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>`;
args are typed JSON (no coercion), the output is cut after the first `<|end_message|>` following the last marker, the request
carries `raw_prompt: true`, and the render context sets `reasoning_effort: "none"` (the template ignores `thinking: False`).

Usage:
    python capture_tool_fixtures.py --key K --gguf PATH (--url URL | --serve-exe EXE [--serve-args ARGS]) --engine-commit SHA
        [--update-registry] [--registry models.json] [--out-dir tool_fixtures] [--scenario NAME]
Parser recipient_header (muse-glimmer): a call is `to=NAME<|message|>BODY<|eom|>` with BODY the template's
<atem:function_calls> block (values coerced by schema) or a JSON object; raw_prompt is set and the render uses
reasoning_effort "low" (the template has no thinking-off switch).
The call form follows the registry row's template: a template that writes `<function name="N">` blocks (MiniCPM5)
is parsed as <function name="N"><param name="K">V</param></function> (CDATA unwrapped), any other as the Qwen form.
The completions request carries `raw_prompt: true` (the render is the exact model input) for parser minicpm5_xml and for
a row whose `tools.capture_raw_prompt` is true.
Exit: 0 ok, 3 capture rejected after 3 attempts, 4 gguf sha mismatch vs registry, 5 --serve-exe server not ready.
"""
import argparse
import ast
import hashlib
import html
import json
import os
import re
import shlex
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
from gen_render_goldens import build_environment, render_one  # noqa: E402
from gen_tool_goldens import tool_def  # noqa: E402

MAX_ATTEMPTS = 3
# /v1/completions wraps `prompt` as one user message (completions.rs) and only returns visible content, so a
# thinking-default model (Qwen3.6) spends tokens on a reasoning block first; 256 truncated the output.
MAX_TOKENS = 2048
PROMPT_NOTE = ("pre-template string sent as the completions prompt; the server re-applied the chat template "
               "(user message), so this is not the exact model input")

CHAT_PROMPT_NOTE = ("chat-template render of the request messages and tools; sent as chat messages with "
                    "tool_choice none, so it is the exact model input")

SCENARIOS = {
    "single_typed": {
        "tools": [tool_def("f_all", {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "metric": {"type": "boolean"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            "tags": {"type": "array"},
        }, ["city", "days", "metric", "unit", "tags"])],
        "user": 'Call f_all with city=Berlin, days=3, metric=true, unit=celsius, tags=["a","b"]. Reply with the call only.',
        "pinned_expected": [{"name": "f_all", "arguments": {
            "city": "Berlin", "days": 3, "metric": True, "unit": "celsius", "tags": ["a", "b"]}}],
    },
    "parallel": {
        "tools": [tool_def("f_add", {"a": {"type": "integer"}, "b": {"type": "integer"}}, ["a", "b"]),
                  tool_def("f_str", {"p": {"type": "string"}}, ["p"])],
        "user": 'Make both calls now: f_add with a=2, b=40, and f_str with p="second". Reply with the calls only.',
        "pinned_expected": [{"name": "f_add", "arguments": {"a": 2, "b": 40}},
                            {"name": "f_str", "arguments": {"p": "second"}}],
    },
}

CALL_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
UA = {"User-Agent": "curl/8.5.0"}  # the default urllib UA is answered 403 (same header as me_smoke.py)


CALL_RE_MINICPM5 = re.compile(r'<function name="([^"]+)">(.*?)</function>', re.S)
PARAM_RE_MINICPM5 = re.compile(r'<param name="([^"]+)">(.*?)</param>', re.S)
CDATA_RE = re.compile(r"^\s*<!\[CDATA\[(.*)\]\]>\s*$", re.S)


def unwrap_cdata(v):
    m = CDATA_RE.match(v)
    return m.group(1) if m else v


def coerce(value, schema):
    t = (schema or {}).get("type")
    try:
        if t == "integer":
            return int(value.strip())
        if t == "number":
            return float(value.strip())
        if t == "boolean":
            return {"true": True, "false": False}[value.strip().lower()]
        if t in ("array", "object"):
            return json.loads(value)
    except (ValueError, KeyError, RecursionError):
        return value
    return value


def coerce_minicpm5(value, schema):
    """The MiniCPM5 template renders a non-string value with {{ param_value }} (Python str()), so a list or
    dict arrives as ['a', 'b'] / {'k': 1}; read it back as a Python literal when JSON does not parse it
    (same rule as the engine parser, minicpm5_xml.rs coerce_minicpm5)."""
    out = coerce(value, schema)
    t = (schema or {}).get("type")
    if isinstance(out, str) and t in ("array", "object", None) and out.strip()[:1] in ("[", "{", "("):
        try:
            lit = ast.literal_eval(out.strip())
        except (ValueError, SyntaxError):
            return out
        return list(lit) if isinstance(lit, tuple) else lit
    return out


def parse_native(text, tools, parser="qwen_xml"):
    schemas = {t["function"]["name"]: t["function"]["parameters"].get("properties", {}) for t in tools}
    calls = []
    minicpm5 = parser == "minicpm5_xml"
    for m in (CALL_RE_MINICPM5 if minicpm5 else CALL_RE).finditer(text):
        name = m.group(1)
        props = schemas.get(name, {})
        params = ([(p, unwrap_cdata(v)) for p, v in PARAM_RE_MINICPM5.findall(m.group(2))]
                  if minicpm5 else PARAM_RE.findall(m.group(2)))
        conv = coerce_minicpm5 if minicpm5 else coerce
        args = {p: conv(v, props.get(p)) for p, v in params}
        calls.append({"name": name, "arguments": args})
    return calls


G4_Q = '<|"|>'
G4_CALL_RE = re.compile(r"<\|tool_call>call:([^{\s]+)\{")
G4_CLOSE = "<tool_call|>"


class _G4:
    """Recursive-descent reader for the gemma4 argument DSL."""

    def __init__(self, text, i):
        self.t, self.i = text, i

    def value(self):
        t = self.t
        if t.startswith(G4_Q, self.i):
            self.i += len(G4_Q)
            j = t.index(G4_Q, self.i)
            v, self.i = t[self.i:j], j + len(G4_Q)
            return v
        if t[self.i] == "{":
            self.i += 1
            return self.items("}", True)
        if t[self.i] == "[":
            self.i += 1
            return self.items("]", False)
        j = self.i
        while j < len(t) and t[j] not in ",}]":
            j += 1
        tok, self.i = t[self.i:j].strip(), j
        if tok in ("true", "false"):
            return tok == "true"
        if tok == "null":
            return None
        try:
            return int(tok)
        except ValueError:
            return float(tok)

    def items(self, close, keyed):
        out = {} if keyed else []
        while self.t[self.i] != close:
            if keyed:
                j = self.t.index(":", self.i)
                k, self.i = self.t[self.i:j].strip(), j + 1
                out[k] = self.value()
            else:
                out.append(self.value())
            if self.t[self.i] == ",":
                self.i += 1
        self.i += 1
        return out


def parse_gemma4(text, tools=None):
    calls, pos = [], 0
    while True:
        m = G4_CALL_RE.search(text, pos)
        if not m:
            return calls
        try:
            r = _G4(text, m.end())
            args = r.items("}", True)
        except (ValueError, IndexError):
            return calls
        calls.append({"name": m.group(1), "arguments": args})
        pos = r.i


def cut_after_last_gemma4_call(text):
    i = text.rfind(G4_CLOSE)
    return text if i < 0 else text[: i + len(G4_CLOSE)]


def _opener():
    # the server is a local laiath-api: never route it through HTTP(S)_PROXY (a box proxy with no no_proxy
    # answers 127.0.0.1 with its own 403; same opener as workloads/modelenable/me_client.py)
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **UA})
    with _opener().open(req, timeout=600) as r:
        return json.loads(r.read())


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


IT_MARK = "<|content_invoke_tool_json|>"
IT_HEAD = "<|message_model|>"
IT_END = "<|end_message|>"


def parse_invoke_tool_json(text, tools=None):
    """`[<|message_model|>]NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>`.
    Args are typed JSON already (no schema coercion). Stops at the first undecodable call."""
    calls, pos, dec = [], 0, json.JSONDecoder()
    while True:
        i = text.find(IT_MARK, pos)
        if i < 0:
            return calls
        h, e = text.rfind(IT_HEAD, pos, i), text.rfind(IT_END, pos, i)
        start = max(h + len(IT_HEAD) if h >= 0 else pos, e + len(IT_END) if e >= 0 else pos)
        header = text[start:i].strip()
        j = i + len(IT_MARK)
        while j < len(text) and text[j].isspace():
            j += 1
        try:
            body, end = dec.raw_decode(text, j)
        except ValueError:
            return calls
        if not isinstance(body, dict) or not isinstance(body.get("args"), dict):
            return calls
        name = body.get("name")
        if not isinstance(name, str) or not name:
            name = header
        calls.append({"name": name, "arguments": body["args"]})
        pos = end


RH_MESSAGE = "<|message|>"
RH_ENDS = ("<|eom|>", "<|eot|>", "<|end|>", "<|start|>")
RH_NOT_FUNCTION = ("self", "commentary", "user")
RH_HEADER_RE = re.compile(r"to=([^\s<]+)" + re.escape(RH_MESSAGE))
ATEM_INVOKE_RE = re.compile(r'<atem:invoke name="([^"]*)">(.*?)</atem:invoke>', re.S)
ATEM_PARAM_RE = re.compile(r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>', re.S)


def _rh_body_end(text, start):
    ends = [k for k in (text.find(m, start) for m in RH_ENDS) if k >= 0]
    return min(ends) if ends else len(text)


def _rh_name(header):
    return html.unescape(header)[len("functions."):] if header.startswith("functions.") else html.unescape(header)


def parse_recipient_header(text, tools):
    """muse-glimmer: a function call is a message `to=NAME<|message|>BODY` ended by <|eom|>/<|eot|>/<|end|> (or the
    next <|start|>). BODY is the form the chat template renders and its system prompt teaches
    (`<atem:function_calls><atem:invoke name="N"><atem:parameter name="K">V</atem:parameter>..`, values coerced by
    the tool schema) or a JSON object of arguments. Recipients self/commentary/user are not calls. Stops at the first
    body that is neither form."""
    schemas = {t["function"]["name"]: t["function"]["parameters"].get("properties", {}) for t in tools}
    calls, dec = [], json.JSONDecoder()
    for m in RH_HEADER_RE.finditer(text):
        header = _rh_name(m.group(1))
        if header in RH_NOT_FUNCTION:
            continue
        body = text[m.end():_rh_body_end(text, m.end())].strip()
        if body.startswith("{"):
            try:
                args, used = dec.raw_decode(body)
            except ValueError:
                return calls
            if not isinstance(args, dict) or body[used:].strip():
                return calls
            calls.append({"name": header, "arguments": args})
            continue
        invokes = ATEM_INVOKE_RE.findall(body)
        if not invokes:
            return calls
        for name, inner in invokes:
            name = _rh_name(name)
            props = schemas.get(name, {})
            args = {html.unescape(k): coerce(html.unescape(v), props.get(html.unescape(k)))
                    for k, v in ATEM_PARAM_RE.findall(inner)}
            calls.append({"name": name, "arguments": args})
    return calls


def cut_after_last_call(text, parser="qwen_xml"):
    if parser == "recipient_header":
        last = None
        for m in RH_HEADER_RE.finditer(text):
            if _rh_name(m.group(1)) not in RH_NOT_FUNCTION:
                last = m
        if last is None:
            return text
        k = _rh_body_end(text, last.end())
        if k == len(text):
            return text
        end = next(e for e in RH_ENDS if text.startswith(e, k))
        return text[: k + (len(end) if end != "<|start|>" else 0)]
    if parser == "invoke_tool_json":
        i = text.rfind(IT_MARK)
        if i < 0:
            return text
        k = text.find(IT_END, i)
        return text if k < 0 else text[: k + len(IT_END)]
    close = "</function>" if parser == "minicpm5_xml" else "</tool_call>"
    i = text.rfind(close)
    return text if i < 0 else text[: i + len(close)]


def gguf_bos_text(gguf):
    """BOS token text from the GGUF metadata (tokenizer.ggml.tokens[tokenizer.ggml.bos_token_id])."""
    sys.path.insert(0, str(REPO / ".laiath" / "scripts"))
    import capability_probe  # noqa: E402 -- pure-Python GGUF reader, same as gguf_guard.py
    meta, _ = capability_probe.read_gguf_info(Path(gguf))
    return meta["tokenizer.ggml.tokens"][int(meta["tokenizer.ggml.bos_token_id"])]


def capture_one(key, scn_name, scn, template, url, model_id, parser="qwen_xml", bos_token=None, arch=None,
                raw_prompt=False):
    # bos_token: the served chat path passes it for arch llama (tokenizer.rs from_gguf, V16), so the raw
    # prompt carries it too; gen_tierb_reference.py does the same for the Tier B reference.
    messages = [{"role": "user", "content": scn["user"]}]
    ctx = {"messages": messages,
           "tools": scn["tools"], "add_generation_prompt": True, "thinking": False}
    if parser == "invoke_tool_json":
        # the template ignores `thinking`; its default effort 0.9 would spend the token budget on thinking
        ctx["reasoning_effort"] = "none"
    if parser == "recipient_header":
        # muse-glimmer: no thinking-off switch; the lowest effort the template accepts keeps the budget for the call
        ctx["reasoning_effort"] = "low"
    prompt = render_one(template, ctx, bos_token=bos_token)
    gemma4 = arch == "gemma4"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        temp = 0 if attempt == 1 else 0.2
        if gemma4:
            body = {"model": model_id, "messages": messages, "tools": scn["tools"], "tool_choice": "none",
                    "max_tokens": MAX_TOKENS, "temperature": temp, "stream": False}
            full = http_post(url.rstrip("/") + "/v1/chat/completions", body)["choices"][0]["message"]["content"] or ""
            raw = cut_after_last_gemma4_call(full)
            got = parse_gemma4(raw, scn["tools"])
        else:
            body = {"model": model_id, "prompt": prompt, "max_tokens": MAX_TOKENS,
                    "temperature": temp, "stream": False}
            if raw_prompt:
                # the prompt is the reference render: the server must tokenize it as-is, not template it again
                body["raw_prompt"] = True
            full = http_post(url.rstrip("/") + "/v1/completions", body)["choices"][0]["text"]
            raw = cut_after_last_call(full, parser)
            got = (parse_invoke_tool_json(raw, scn["tools"]) if parser == "invoke_tool_json"
                   else parse_recipient_header(raw, scn["tools"]) if parser == "recipient_header"
                   else parse_native(raw, scn["tools"], parser))
        if got and got == scn["pinned_expected"]:
            return {"prompt": prompt, "raw_output": raw, "raw_full": full, "attempts": attempt}
        reason = "zero calls" if not got else f"parsed {json.dumps(got)} != pinned"
        print(f"CAPTURE-REJECT {key} {scn_name} reason={reason} raw_full={json.dumps(full)}", file=sys.stderr)
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--key", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--url", default=None)
    ap.add_argument("--engine-commit", required=True)
    ap.add_argument("--update-registry", action="store_true")
    ap.add_argument("--registry", default=str(HERE / "models.json"))
    ap.add_argument("--out-dir", default=str(HERE / "tool_fixtures"))
    ap.add_argument("--scenario", default=None, choices=sorted(SCENARIOS), help="capture only this scenario")
    ap.add_argument("--model-id", default=None, help="model id sent to the server (default: gguf file stem)")
    ap.add_argument("--serve-exe", default=None,
                    help="start this laiath-api on --gguf (me_client.Server), capture against it, stop it; "
                         "--url is then ignored and the model id defaults to the served one")
    ap.add_argument("--serve-args", default="--max-concurrent 1 --max-ctx 8192 --pool-blocks 160")
    ap.add_argument("--serve-out", default=str(REPO / ".laiath" / "tmp" / "run" / "capture_tool_fixtures"),
                    help="dir for the started server's server.log")
    args = ap.parse_args(argv)
    if not args.serve_exe and not args.url:
        ap.error("--url or --serve-exe is required")

    reg = json.loads(Path(args.registry).read_text(encoding="utf-8"))
    row = reg["models"][args.key]
    sha = file_sha256(args.gguf)
    if row.get("gguf_sha256") and row["gguf_sha256"] != sha:
        print(f"GGUF-SHA-MISMATCH {args.key}: registry {row['gguf_sha256']} != file {sha}", file=sys.stderr)
        return 4
    template_text = (REPO / row["template_jinja"]).read_text(encoding="utf-8")
    template = build_environment(template_text)
    names = [args.scenario] if args.scenario else list(SCENARIOS)
    model_id = args.model_id or Path(args.gguf).stem
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parser = row.get("tools", {}).get("parser", "qwen_xml")
    gemma4 = row.get("arch") == "gemma4"
    # raw_prompt: MiniCPM5 always; another row opts in with tools.capture_raw_prompt (Qwen4-35B-A3B: the
    # re-templated wrapper prompt makes it answer in markdown JSON instead of <tool_call>, WP6d)
    raw_prompt = (parser in ("minicpm5_xml", "invoke_tool_json", "recipient_header")
                  or bool(row.get("tools", {}).get("capture_raw_prompt")))
    prompt_note = "raw_prompt: the prompt field is the exact model input" if raw_prompt else PROMPT_NOTE
    # the template's bos_token: the registry's render_bos_token (the value the engine render passes), else for arch
    # llama the GGUF BOS text
    bos_token = row.get("render_bos_token") or (gguf_bos_text(args.gguf) if row.get("arch") == "llama" else None)
    srv = None
    if args.serve_exe:
        sys.path.insert(0, str(REPO / "workloads" / "modelenable"))
        import me_client  # noqa: E402 -- same server helper as the modelenable drivers
        srv = me_client.Server(args.serve_exe, args.gguf, shlex.split(args.serve_args),
                               me_client.strip_env(os.environ), args.serve_out)
        srv.start()
        if not srv.wait_ready():
            print(f"CAPTURE-SERVER-NOT-READY exit={srv.exit_code()} log={srv.log_path}", file=sys.stderr)
            srv.stop()
            return 5
        args.url = srv.base
        if args.model_id is None:
            model_id = me_client.MODEL
        print(f"[capture_tool_fixtures] server ready {srv.base} model={model_id} log={srv.log_path}")
    try:
        return _capture_all(args, row, reg, names, template, model_id, out_dir, parser, gemma4, raw_prompt,
                            prompt_note, bos_token, sha)
    finally:
        if srv is not None:
            srv.stop()


def _capture_all(args, row, reg, names, template, model_id, out_dir, parser, gemma4, raw_prompt, prompt_note,
                 bos_token, sha):
    for name in names:
        scn = SCENARIOS[name]
        res = capture_one(args.key, name, scn, template, args.url, model_id, parser, bos_token,
                          row.get("arch"), raw_prompt)
        if res is None:
            return 3
        fx = {"key": args.key, "scenario": name, "model_sha256": sha, "gguf_file": Path(args.gguf).name,
              "captured_at": datetime.now(timezone.utc).isoformat(), "engine_commit": args.engine_commit,
              "url_model_id": model_id, "prompt": res["prompt"],
              "prompt_note": prompt_note if not gemma4 else CHAT_PROMPT_NOTE,
              "request_path": "/v1/chat/completions" if gemma4 else "/v1/completions", "tools": scn["tools"],
              "raw_output": res["raw_output"], "raw_full": res["raw_full"],
              "expected_calls": scn["pinned_expected"],
              "expected_source": "pinned in prompt + python " + (
                  "gemma4" if gemma4 else parser if parser in ("invoke_tool_json", "recipient_header")
                  else "native-format")
              + " parser", "attempts": res["attempts"]}
        p = out_dir / f"captured_{args.key}_{name}.json"
        p.write_text(json.dumps(fx, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[capture_tool_fixtures] wrote {p}")

    if args.update_registry:
        if not row.get("gguf_sha256"):
            row["gguf_sha256"] = sha
        tools = row.setdefault("tools", {})
        fixtures = tools.get("fixtures") or []
        tools["fixtures"] = fixtures
        for n in names:
            path = f"tools/tok-conformance/tool_fixtures/captured_{args.key}_{n}.json"
            if path not in fixtures:
                fixtures.append(path)
        Path(args.registry).write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
