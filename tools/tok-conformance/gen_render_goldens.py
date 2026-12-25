#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""HF-render-golden oracle generator (A0, chat-template-minijinja-sole).

Renders a Jinja chat template through the SAME sandboxed Jinja2 environment
`transformers.PreTrainedTokenizerBase.apply_chat_template` builds internally
(`jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True,
lstrip_blocks=True)` + globals `raise_exception`, `strftime_now`, and a
`tojson` filter/global with HF's signature: Python-default `json.dumps(...,
ensure_ascii=False)` unless the template passes `sort_keys=`/`separators=`/
`indent=`), WITHOUT requiring the `transformers` package or a model
download -- this environment construction IS what `apply_chat_template` does
internally; replicating it directly is a legitimate offline oracle.

For each corpus line ({"messages": [...], "thinking": ..., "tools": [...]}),
renders the template and emits `{"index": i, "rendered": <str>}`.

`strftime_now` is registered as a DETERMINISTIC stub (a fixed date, NOT
`datetime.now()`) so goldens are reproducible byte-for-byte across runs and
machines/timezones -- document this if a future corpus/template exercises it
(none of laiath's currently shipped/blessed templates call it).

Usage:
    python gen_render_goldens.py --template <jinja file> --corpus <corpus.jsonl> --out <goldens.json> [--bos-token <text>]
"""
import argparse
import json
import sys
from datetime import datetime

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

# Fixed reference instant for the `strftime_now` stub -- see module docstring.
_FIXED_NOW = datetime(2026, 1, 1)


def raise_exception(msg):
    raise jinja2.exceptions.TemplateError(msg)


def strftime_now(fmt):
    return _FIXED_NOW.strftime(fmt)


def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    # Same signature and body as the `tojson` HF's `apply_chat_template` binds
    # (transformers chat_template_utils): with no arguments it is Python
    # `json.dumps` default separators, `ensure_ascii=False`, insertion order;
    # a template's `sort_keys=` / `separators=` (Inkling-2 tool_declare,
    # inkling2_mini_chat_template.jinja:36) are honoured, never dropped.
    if isinstance(separators, list):
        separators = tuple(separators)
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def is_thinking_on(thinking_value):
    """Same string/bool coercion `tools/tok-conformance/compare.py::is_thinking_on`
    uses for the Tier-B HF golden, so both tiers treat a corpus `"thinking"`
    field identically (the corpus is not purely bool -- e.g. `"high"`)."""
    return str(thinking_value).lower() in ("high", "medium", "low", "true", "on")


class GenerationExtension(Extension):
    """`{% generation %}...{% endgeneration %}` (return_assistant_tokens_mask
    marker): renders its body unchanged, what transformers' AssistantTracker
    does when no mask is requested. Templates without the tag are unaffected."""

    tags = {"generation"}

    def parse(self, parser):
        parser.stream.expect("name:generation")
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def build_environment(template_src):
    env = ImmutableSandboxedEnvironment(
        # Prompt text, not HTML: escaping must stay off or goldens would be mangled.
        autoescape=False,
        trim_blocks=True, lstrip_blocks=True, extensions=[GenerationExtension]
    )
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    env.filters["tojson"] = tojson
    env.globals["tojson"] = tojson
    return env.from_string(template_src)


def normalize_tool_call_args(messages):
    """Deep-copy `messages` and parse every assistant tool_call's string
    `arguments` into a dict/list/etc, matching what the reference template
    (and laiath's minijinja `message_to_value`) expects: the template's
    `{{- call.function.arguments | items }}`/`| tojson` walk a STRUCTURED
    value, not a raw JSON string. Same normalization as
    `compare.py::normalize_tool_call_args`."""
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


def render_one(template, line, bos_token=None):
    ctx = {
        "messages": normalize_tool_call_args(line["messages"]),
        "add_generation_prompt": line.get("add_generation_prompt", True),
        "add_vision_id": False,
    }
    # Omitted cell: the key is ABSENT (undefined) so the template default
    # decides; the engine side renders enable_thinking == None.
    if not line.get("thinking_omitted"):
        ctx["enable_thinking"] = is_thinking_on(line.get("thinking", False))
    # Optional corpus key: passed as a template variable only when present.
    if "reasoning_effort" in line:
        ctx["reasoning_effort"] = line["reasoning_effort"]
    if bos_token is not None:
        ctx["bos_token"] = bos_token
    tools = line.get("tools")
    if tools:
        ctx["tools"] = tools
    # HF apply_chat_template passes bos_token; the engine does for arch llama (tokenizer.rs from_gguf).
    if bos_token is not None:
        ctx["bos_token"] = bos_token
    return template.render(**ctx)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--template", required=True, help="path to the Jinja template file")
    ap.add_argument("--corpus", required=True, help="path to corpus.jsonl")
    ap.add_argument("--out", required=True, help="output goldens JSON path")
    ap.add_argument("--bos-token", default=None,
                    help="bind the template's bos_token variable to this text (absent = unbound, as before)")
    args = ap.parse_args()

    with open(args.template, encoding="utf-8") as f:
        template_src = f.read()
    template = build_environment(template_src)

    goldens = []
    n_ok = 0
    n_err = 0
    with open(args.corpus, encoding="utf-8") as f:
        for i, raw_line in enumerate(f):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            line = json.loads(raw_line)
            try:
                rendered = render_one(template, line, args.bos_token)
                goldens.append({"index": i, "rendered": rendered})
                n_ok += 1
            except Exception as e:  # noqa: BLE001 -- report and continue
                print(f"[gen_render_goldens] index={i} RENDER ERROR: {e}", file=sys.stderr)
                n_err += 1

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(goldens, f, ensure_ascii=False, indent=2)

    print(f"[gen_render_goldens] template={args.template}")
    print(f"[gen_render_goldens] corpus={args.corpus}")
    print(f"[gen_render_goldens] jinja2={jinja2.__version__}")
    print(f"[gen_render_goldens] goldens written: {n_ok} ok, {n_err} errored -> {args.out}")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
