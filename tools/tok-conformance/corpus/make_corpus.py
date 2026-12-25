#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generic synthetic request-corpus generator for Tier-B full-path conformance.

Emits `corpus.jsonl` — one OpenAI chat-completions request per line:
    {"messages": [...], "tools": [...]?, "thinking": "high"|""}

(`thinking` lives at the TOP LEVEL, matching LAIATH's
`ChatCompletionRequest::thinking` custom field — NOT nested under
`extra_body`.)

Model-agnostic: no BFCL coupling, no vendor-specific tool schemas beyond two
small synthetic function defs used to exercise arg-type diversity (string,
int, float, bool, list, nested dict, omitted-optional) and underscore-prefixed
param names (regression coverage for the `"_` tokenization boundary).

Usage:
    python make_corpus.py --out corpus.jsonl [--tools|--no-tools]
"""
import argparse
import json
import os


# Two small synthetic tool schemas. Underscore-prefixed params exercise the
# `"_` BPE boundary; list/dict params exercise py-spaced JSON tool-call args.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "_city_name": {"type": "string", "description": "City name"},
                    "_unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    "_include_forecast": {"type": "boolean"},
                    "_days": {"type": "integer"},
                },
                "required": ["_city_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_trip",
            "description": "Book a multi-city trip with passenger and pricing details.",
            "parameters": {
                "type": "object",
                "properties": {
                    "_destinations": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Ordered list of destination cities",
                    },
                    "_passenger": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "age": {"type": "integer"},
                        },
                    },
                    "_budget": {"type": "number"},
                    "_refundable": {"type": "boolean"},
                },
                "required": ["_destinations", "_passenger"],
            },
        },
    },
]


def tool_call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def req(messages, with_tools, thinking=False):
    # `thinking` must be a value LAIATH's schema accepts:
    # true/false/"high"/"medium"/"low"/integer. An empty string is rejected
    # (HTTP 422). "off" is expressed as the bool False (compare.py maps any
    # truthy value -> HF enable_thinking=True, False -> enable_thinking=False).
    r = {"messages": messages, "thinking": thinking}
    if with_tools:
        r["tools"] = TOOLS
    return r


def build_requests(with_tools):
    reqs = []

    # --- system message ---
    reqs.append(req([
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello, how are you?"},
    ], with_tools))

    # --- single-turn user, no system ---
    reqs.append(req([
        {"role": "user", "content": "What is the capital of France?"},
    ], with_tools))

    # --- multi-turn user/assistant, no tools involved ---
    reqs.append(req([
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "Name a color."},
        {"role": "assistant", "content": "Blue."},
        {"role": "user", "content": "Name another one."},
    ], with_tools))

    if with_tools:
        # --- assistant tool_calls: string arg ---
        reqs.append(req([
            {"role": "user", "content": "What's the weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": [
                tool_call("call_1", "get_weather", {"_city_name": "Paris"}),
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "18C, clear"},
        ], with_tools))

        # --- int + float + bool args ---
        reqs.append(req([
            {"role": "user", "content": "Weather in Tokyo, fahrenheit, with 3-day forecast?"},
            {"role": "assistant", "content": None, "tool_calls": [
                tool_call("call_2", "get_weather", {
                    "_city_name": "Tokyo",
                    "_unit": "fahrenheit",
                    "_include_forecast": True,
                    "_days": 3,
                }),
            ]},
            {"role": "tool", "tool_call_id": "call_2", "content": "72F, sunny, 3-day: sunny/sunny/rain"},
        ], with_tools))

        # --- single-element list arg ---
        reqs.append(req([
            {"role": "user", "content": "Book a trip to Rome for Alice, age 30."},
            {"role": "assistant", "content": None, "tool_calls": [
                tool_call("call_3", "book_trip", {
                    "_destinations": ["Rome"],
                    "_passenger": {"name": "Alice", "age": 30},
                }),
            ]},
            {"role": "tool", "tool_call_id": "call_3", "content": "Booked: Rome"},
        ], with_tools))

        # --- multi-element list + nested dict + float + bool ---
        reqs.append(req([
            {"role": "user", "content": "Book Rome, Paris, and Berlin for Bob, age 45, budget 3500.5, refundable."},
            {"role": "assistant", "content": None, "tool_calls": [
                tool_call("call_4", "book_trip", {
                    "_destinations": ["Rome", "Paris", "Berlin"],
                    "_passenger": {"name": "Bob", "age": 45},
                    "_budget": 3500.5,
                    "_refundable": True,
                }),
            ]},
            {"role": "tool", "tool_call_id": "call_4", "content": "Booked: Rome, Paris, Berlin"},
        ], with_tools))

        # --- omitted-optional args (only required fields present) ---
        reqs.append(req([
            {"role": "user", "content": "Book a trip to Oslo for Carol."},
            {"role": "assistant", "content": None, "tool_calls": [
                tool_call("call_5", "book_trip", {
                    "_destinations": ["Oslo"],
                    "_passenger": {"name": "Carol"},
                }),
            ]},
            {"role": "tool", "tool_call_id": "call_5", "content": "Booked: Oslo"},
        ], with_tools))

        # --- multi-turn with a prior tool round trip, then a follow-up user turn ---
        reqs.append(req([
            {"role": "system", "content": "You are a travel assistant."},
            {"role": "user", "content": "Weather in Berlin?"},
            {"role": "assistant", "content": None, "tool_calls": [
                tool_call("call_6", "get_weather", {"_city_name": "Berlin"}),
            ]},
            {"role": "tool", "tool_call_id": "call_6", "content": "10C, overcast"},
            {"role": "assistant", "content": "It's 10C and overcast in Berlin."},
            {"role": "user", "content": "Now book me a trip there for Dave, age 50."},
        ], with_tools))

        # --- multiple parallel tool_calls in one assistant turn ---
        reqs.append(req([
            {"role": "user", "content": "Weather in Madrid and Lisbon?"},
            {"role": "assistant", "content": None, "tool_calls": [
                tool_call("call_7a", "get_weather", {"_city_name": "Madrid"}),
                tool_call("call_7b", "get_weather", {"_city_name": "Lisbon"}),
            ]},
            {"role": "tool", "tool_call_id": "call_7a", "content": "25C, sunny"},
            {"role": "tool", "tool_call_id": "call_7b", "content": "22C, sunny"},
        ], with_tools))

    # --- thinking high ---
    reqs.append(req([
        {"role": "user", "content": "Explain quantum entanglement briefly."},
    ], with_tools, thinking="high"))

    # --- thinking high, multi-turn ---
    reqs.append(req([
        {"role": "system", "content": "Think step by step."},
        {"role": "user", "content": "What's 17 * 23?"},
        {"role": "assistant", "content": "391."},
        {"role": "user", "content": "And 391 + 9?"},
    ], with_tools, thinking="high"))

    # --- thinking off, explicit ---
    reqs.append(req([
        {"role": "user", "content": "Say hi."},
    ], with_tools, thinking=False))

    if with_tools:
        # --- thinking high + tool_calls together ---
        reqs.append(req([
            {"role": "user", "content": "Weather in Cairo, please think it through."},
            {"role": "assistant", "content": None, "tool_calls": [
                tool_call("call_8", "get_weather", {"_city_name": "Cairo"}),
            ]},
            {"role": "tool", "tool_call_id": "call_8", "content": "35C, hot"},
        ], with_tools, thinking="high"))

    # --- unicode / punctuation content stress ---
    reqs.append(req([
        {"role": "user", "content": "café résumé — don't stop, it's 你好世界!"},
    ], with_tools))

    # --- multi-paragraph content ---
    reqs.append(req([
        {"role": "user", "content": "Write two short paragraphs about the ocean.\n\nMake it vivid."},
        {"role": "assistant", "content": "The ocean stretches endlessly, blue and restless.\n\nIt hides more than it reveals."},
        {"role": "user", "content": "Now do the same for mountains."},
    ], with_tools))

    # --- code snippet content ---
    reqs.append(req([
        {"role": "user", "content": "What does this do?\n```python\ndef f(x):\n    return x + 1\n```"},
    ], with_tools))

    # --- assistant turn with embedded punctuation/contraction content ---
    reqs.append(req([
        {"role": "user", "content": "Summarize: don't, it's, they've, I'll."},
        {"role": "assistant", "content": "Those are common English contractions."},
    ], with_tools))

    # --- numeric-heavy content ---
    reqs.append(req([
        {"role": "user", "content": "Compute 980.0 + 12345 and show snake_case_result."},
    ], with_tools))

    # --- long multi-turn conversation (5 exchanges) ---
    msgs = [{"role": "system", "content": "You are terse."}]
    for i in range(5):
        msgs.append({"role": "user", "content": f"Turn {i}: say a number."})
        msgs.append({"role": "assistant", "content": str(i)})
    msgs.append({"role": "user", "content": "Final turn: say done."})
    reqs.append(req(msgs, with_tools))

    return reqs


# ---------------------------------------------------------------------------
# A1 template-variable GRID (plan invariants R1/TH1).
#
# The free variables of every registry template are enumerated from the
# template AST (jinja2 meta.find_undeclared_variables), not hand-listed. The
# engine's `render` can only rebind ENGINE_AXES (jinja_render.rs `render`
# params), so cells are emitted for those axes: {omitted, falsy, truthy} for
# enable_thinking, {absent, present} for tools, {falsy, truthy} for
# add_generation_prompt, x message shapes. Other free variables (e.g.
# preserve_thinking, add_vision_id) are reported, not rendered.
# Cells are APPENDED after build_requests() so existing line indices (and the
# existing goldens) stay byte-identical.
#
# Line markers (data contract shared with jinja_render.rs and
# gen_render_goldens.py): "thinking_omitted": true (no `thinking` key; the
# engine renders enable_thinking == None, the generator omits the key),
# "omitted": "<var>[,<var>]", "add_generation_prompt": false, "grid": "<tag>",
# "pairwise": "<a>+<b>".
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
_TESTDATA = os.path.join(HERE, "..", "..", "..", "laiath", "crates", "laiath-model", "src", "testdata")
DEFAULT_TEMPLATES = [
    os.path.join(_TESTDATA, "qwen38_chat_template.jinja"),
    os.path.join(_TESTDATA, "minicpm_v47_chat_template.jinja"),
]
NON_FREE = {"messages", "raise_exception", "strftime_now", "namespace", "tojson"}
ENGINE_AXES = ("enable_thinking", "tools", "add_generation_prompt")


def template_vars_and_pairs(src):
    """Return (free variables, set of variable pairs that share an if)."""
    import jinja2
    from jinja2 import meta, nodes

    ast = jinja2.Environment(autoescape=True).parse(src)  # parse only, never rendered
    free = set(meta.find_undeclared_variables(ast)) - NON_FREE
    pairs = set()
    for node in ast.find_all(nodes.If):
        # variables in this if's test plus the tests of ifs nested inside it
        names = set()
        for inner in [node, *node.find_all(nodes.If)]:
            names |= {n.name for n in [inner.test, *inner.test.find_all(nodes.Name)]
                      if isinstance(n, nodes.Name)}
        names &= free
        ordered = sorted(names)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1:]:
                pairs.add((a, b))
    return free, pairs


def _shapes():
    tc = tool_call("g1", "book_trip", {
        "_destinations": ["Rome", {"nested": [1, 2.5, True, None]}],
        "_passenger": {"name": "Zoe", "age": 7},
    })
    tc2 = tool_call("g2", "get_weather", {"_city_name": "Oslo"})
    return [
        ("sys_user", [{"role": "system", "content": "Be brief."},
                      {"role": "user", "content": "Hi."}]),
        ("empty_user", [{"role": "user", "content": ""}]),
        ("non_ascii", [{"role": "user", "content": "caf\u00e9 \u4f60\u597d \U0001F324"},
                       {"role": "assistant", "content": "r\u00e9sum\u00e9 \u2014 ok"},
                       {"role": "user", "content": "again"}]),
        ("tool_nested", [{"role": "user", "content": "Book Rome."},
                         {"role": "assistant", "content": "", "tool_calls": [tc]},
                         {"role": "tool", "tool_call_id": "g1", "content": "Booked"}]),
        ("tool_after_second_user", [
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "tool_calls": [tc2]},
            {"role": "tool", "tool_call_id": "g2", "content": "3C"},
            {"role": "assistant", "content": "3C in Oslo."},
            {"role": "user", "content": "And again?"},
            {"role": "assistant", "content": "", "tool_calls": [tc2]},
            {"role": "tool", "tool_call_id": "g2", "content": "4C"}]),
        ("assistant_empty", [{"role": "user", "content": "x"},
                             {"role": "assistant", "content": ""},
                             {"role": "user", "content": "y"}]),
    ]


_OMIT = object()


def _cell(messages, think, tools_on, agp, tag, pairwise=None):
    r = {"messages": messages}
    omitted = []
    if think is _OMIT:
        r["thinking_omitted"] = True
        omitted.append("enable_thinking")
    else:
        r["thinking"] = think
    if tools_on:
        r["tools"] = TOOLS
    else:
        omitted.append("tools")
    if not agp:
        r["add_generation_prompt"] = False
    if omitted:
        r["omitted"] = ",".join(omitted)
    r["grid"] = tag
    if pairwise:
        r["pairwise"] = pairwise
    return r


def build_grid(template_paths):
    """One-variable-at-a-time grid + the all-default cell, x message shapes,
    plus the full cross of every AST-derived variable pair on engine axes."""
    pairs = set()
    for path in template_paths:
        with open(path, encoding="utf-8") as f:
            _, p = template_vars_and_pairs(f.read())
        pairs |= {q for q in p if q[0] in ENGINE_AXES and q[1] in ENGINE_AXES}
    values = {
        "enable_thinking": [("omit", _OMIT), ("false", False), ("true", True)],
        "tools": [("absent", False), ("present", True)],
        "add_generation_prompt": [("false", False), ("true", True)],
    }
    cells = []
    for shape, msgs in _shapes():
        # all-default cell: nothing set (thinking omitted, no tools, gen prompt true)
        cells.append(_cell(msgs, _OMIT, False, True, f"{shape}/default"))
        for tname, tv in values["enable_thinking"]:
            for sname, sv in values["tools"]:
                if tname == "omit" and not sv:
                    continue  # equals the default cell
                cells.append(_cell(msgs, tv, sv, True, f"{shape}/enable_thinking={tname},tools={sname}"))
        cells.append(_cell(msgs, _OMIT, True, False, f"{shape}/add_generation_prompt=false"))
    pair_shape = dict(_shapes())["tool_nested"]
    for a, b in sorted(pairs):
        for an, av in values[a]:
            for bn, bv in values[b]:
                kw = {"enable_thinking": _OMIT, "tools": False, "add_generation_prompt": True}
                kw[a], kw[b] = av, bv
                cells.append(_cell(pair_shape, kw["enable_thinking"], kw["tools"],
                                   kw["add_generation_prompt"],
                                   f"pair/{a}={an},{b}={bn}", pairwise=f"{a}+{b}"))
    return cells


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="corpus.jsonl", help="output JSONL path")
    ap.add_argument("--tools", dest="tools", action="store_true", default=True,
                     help="include tool-calling requests (default)")
    ap.add_argument("--no-tools", dest="tools", action="store_false",
                     help="omit tool schemas/tool_calls entirely (for models without tool support)")
    ap.add_argument("--no-thinking", dest="thinking", action="store_false", default=True,
                     help="force thinking=False on every request (for models without a "
                          "thinking mode, e.g. gemma4 which 400s on thinking!=false)")
    ap.add_argument("--no-grid", dest="grid", action="store_false", default=True,
                     help="do not append the A1 template-variable grid cells")
    ap.add_argument("--template", action="append", default=None,
                     help="chat template(s) whose AST drives the grid (repeatable; "
                          "default: the laiath-model testdata templates)")
    args = ap.parse_args()

    reqs = build_requests(args.tools)
    if not args.thinking:
        for r in reqs:
            r["thinking"] = False
    n_base = len(reqs)
    if args.grid and args.tools and args.thinking:
        reqs += build_grid(args.template or DEFAULT_TEMPLATES)
        print(f"[make_corpus] grid cells appended after line {n_base}: {len(reqs) - n_base}")

    with open(args.out, "w", encoding="utf-8") as f:
        for r in reqs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[make_corpus] wrote {len(reqs)} requests -> {args.out} (tools={args.tools})")
    print("[make_corpus] sample (first request):")
    print(json.dumps(reqs[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
