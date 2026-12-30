#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tool-call render goldens for the A7 schema-type axis (design record .laiath/acceptance/tool_call.md).

For every registry row of `models.json` whose `tools.applicable` is not false, render
assistant tool calls (one case per A7 type value, plus a combined parallel-call case)
through the row's reference Jinja2 template (the same sandboxed environment as
gen_render_goldens.py) and keep only the `<tool_call>...</tool_call>` segment.
Output: tool_fixtures/golden_<key>.json, consumed by
laiath/crates/laiath-api/tests/tool_registry_test.rs. The engine never renders its own
expected input.

Usage:
    python gen_tool_goldens.py [--registry models.json] [--out-dir tool_fixtures] [--key KEY]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
from gen_render_goldens import build_environment, render_one  # noqa: E402

A7_TYPES = ["bool", "int", "number", "string", "enum", "null", "array", "object", "nested", "optional"]

NESTED_SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "object", "properties": {"b": {"type": "array"}}}},
}

# type -> (param schema, [values]); `optional` additionally has the omitted case.
SCHEMAS = {
    "bool": {"type": "boolean"},
    "int": {"type": "integer"},
    "number": {"type": "number"},
    "string": {"type": "string"},
    "enum": {"type": "string", "enum": ["celsius", "2"]},
    "null": {"type": "null"},
    "array": {"type": "array"},
    "object": {"type": "object"},
    "nested": NESTED_SCHEMA,
    "optional": {"type": "string"},
}
VALUES = {
    "bool": [True, False],
    "int": [0, -7, 42],
    "number": [3.5, 9.0, -0.25],
    "string": ["hello", "42", "true", "line1\nline2", "héllo 世界"],
    "enum": ["celsius", "2"],
    "null": [None],
    "array": [[1, "a", True, None], []],
    "object": [{"k": 1, "s": "x"}, {}],
    "nested": [{"a": {"b": [1, 2, {"c": None}]}}],
    "optional": ["7"],
}


def sha256_text(t):
    # Same normalisation as gguf_guard.sha256_text: line endings only.
    return hashlib.sha256(t.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def tool_def(name, params, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": params, "required": required},
        },
    }


def segment(rendered, first_name, parser="qwen_xml", markers=None):
    if parser == "recipient_header":
        # Header-addressed calls `<|start|>assistant to=NAME<|message|>{..}</atem:function_calls>`: anchor on the
        # first real call, cut to the last call's close tag (the model's text lacks its end token).
        close = "</atem:function_calls>"
        start = rendered.index("<|start|>assistant to=" + first_name + "<|message|>")
        end = rendered.rindex(close) + len(close)
        return rendered[start:end]
    if markers:
        # Row-declared call markers (gemma4 `<|tool_call>call:NAME{...}<tool_call|>`): anchor on the
        # first real call (unique f_* names), cut to the last close marker.
        start = rendered.index(markers[0] + "call:" + first_name + "{")
        end = rendered.rindex(markers[1]) + len(markers[1])
        return rendered[start:end]
    if parser == "minicpm5_xml":
        # Bare <function name="N">..</function> calls, no <tool_call> wrapper (the template renders none):
        # the last </function> closes the surface. Anchor on the first real call (unique f_* names).
        start = rendered.index('<function name="' + first_name + '"')
        end = rendered.rindex("</function>") + len("</function>")
        return rendered[start:end]
    # The system prompt of tool templates contains an example <tool_call>; anchor on the
    # first real call (names are unique f_* tokens).
    qwen = "<tool_call>" + chr(10) + "<function=" + first_name + ">"
    if qwen in rendered:
        start = rendered.index(qwen)
        end = rendered.rindex("</tool_call>") + len("</tool_call>")
        return rendered[start:end]
    # MiniCPM5 form: no <tool_call> wrapper, calls are <function name="NAME">...</function>
    # joined by a newline; the system prompt only shows the placeholder name "function-name".
    start = rendered.index('<function name="' + first_name + '">')
    end = rendered.rindex("</function>") + len("</function>")
    return rendered[start:end]


def render_calls(template, tools, calls, parser="qwen_xml", markers=None):
    msgs = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls
            ],
        },
    ]
    out = render_one(template, {"messages": msgs, "tools": tools, "add_generation_prompt": False})
    return segment(out, calls[0][0], parser, markers)


def build_cases(template, parser="qwen_xml", markers=None):
    cases = []
    for t in A7_TYPES:
        name = f"f_{t}"
        tools = [tool_def(name, {"p": SCHEMAS[t]}, [] if t == "optional" else ["p"])]
        for v in VALUES[t]:
            calls = [(name, {"p": v})]
            cases.append({"type": t, "tools": tools, "calls": [{"name": n, "arguments": a} for n, a in calls],
                          "rendered": render_calls(template, tools, calls, parser, markers)})
        if t == "optional":
            calls = [(name, {})]
            cases.append({"type": t, "omitted": True, "tools": tools,
                          "calls": [{"name": n, "arguments": a} for n, a in calls],
                          "rendered": render_calls(template, tools, calls, parser, markers)})
    # Combined parallel case: one call with every type as a param, then a second call.
    all_params = {t: SCHEMAS[t] for t in A7_TYPES}
    tools = [tool_def("f_all", all_params, [t for t in A7_TYPES if t != "optional"]),
             tool_def("f_str", {"p": {"type": "string"}}, ["p"])]
    all_args = {t: VALUES[t][0] for t in A7_TYPES}
    calls = [("f_all", all_args), ("f_str", {"p": "second"})]
    cases.append({"type": "combined", "tools": tools,
                  "calls": [{"name": n, "arguments": a} for n, a in calls],
                  "rendered": render_calls(template, tools, calls, parser, markers)})
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", default=str(HERE / "models.json"))
    ap.add_argument("--out-dir", default=str(HERE / "tool_fixtures"))
    ap.add_argument("--key", default=None)
    args = ap.parse_args()

    reg = json.loads(Path(args.registry).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for key, row in reg["models"].items():
        if args.key and key != args.key:
            continue
        if row.get("tools", {}).get("applicable") is False:
            continue
        tpl_path = REPO / row["template_jinja"]
        src = tpl_path.read_text(encoding="utf-8")
        template = build_environment(src)
        doc = {
            "key": key,
            "template_jinja": row["template_jinja"],
            "template_sha256": sha256_text(src),
            "cases": build_cases(template, row.get("tools", {}).get("parser", "qwen_xml"),
                                 row.get("tools", {}).get("call_markers")),
        }
        out = out_dir / f"golden_{key}.json"
        out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[gen_tool_goldens] {key}: {len(doc['cases'])} cases -> {out}")
        n += 1
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
