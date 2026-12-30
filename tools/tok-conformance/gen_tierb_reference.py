#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tier B reference prompt ids (S-586 Tier B, Linux route).

For every request of `corpus/make_corpus.py --tools` (same order as the served
corpus), render the template text of the registry row with the sandboxed Jinja2
environment of gen_render_goldens.py (same text the engine renders, RT-7) and encode the
result with the HF tokenizer (`add_special_tokens=False`, as gen_goldens.py does).
The output is read on the GPU box with the Python standard library only (V04,
scenarios/me_smoke.py verdict_tierb: key `requests`, each `{"i", "ids"}`).

Also writes `function_name_ids`: ids of the text `<function name="` (RT-6, V12's
history_calls_rendered_once count).

Usage (local box with jinja2 + transformers; HF tokenizer dir scp'd into a scratch dir):
    python gen_tierb_reference.py --hf <HF dir> [--key minicpm5_2b] [--out tierb_reference_ids_minicpm5_2b.json]
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
from gen_render_goldens import build_environment, render_one  # noqa: E402


# arch -> text whose ids mark a rendered tool call (default `<function name="`); Inkling's template emits the invoke token
TOOL_CALL_MARKER = {
    "inkling2_loop": "<|content_invoke_tool_json|>",
    # muse-glimmer's template opens a tool call with the recipient header `<|start|>assistant to=<function name>`
    "muse-glimmer": "<|start|>assistant to=",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf", required=True, help="HF tokenizer dir")
    ap.add_argument("--registry", default=str(HERE / "models.json"))
    ap.add_argument("--key", default="minicpm5_2b")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    row = json.loads(Path(args.registry).read_text(encoding="utf-8"))["models"][args.key]
    src = (REPO / row["template_jinja"]).read_text(encoding="utf-8")
    template = build_environment(src)
    tok = AutoTokenizer.from_pretrained(args.hf, trust_remote_code=True)

    _run = REPO / ".laiath" / "tmp" / "run"
    _run.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=_run) as td:
        corpus = Path(td) / "corpus.jsonl"
        subprocess.run([sys.executable, str(HERE / "corpus" / "make_corpus.py"), "--out", str(corpus), "--tools"],
                       check=True, stdout=subprocess.DEVNULL)
        lines = [json.loads(l) for l in corpus.read_text(encoding="utf-8").splitlines() if l.strip()]

    requests = []
    for i, req in enumerate(lines):
        # Tier B compares served ids, and the served API always renders the generation prompt (compare.py:62 does the same); the corpus marker is for the in-process render goldens only.
        # bos_token as HF and the served engine (arch llama, muse-glimmer) pass it: the template opens with `{{- bos_token }}` (V16).
        rendered = render_one(template, {**req, "add_generation_prompt": True},
                              bos_token=tok.bos_token if row.get("arch") in ("llama", "muse-glimmer") else None)  # an error here is loud: the corpus must render
        # muse-glimmer: the engine side pins the date to the same instant (gen_render_goldens.render_one strftime_now)
        if row.get("arch") == "muse-glimmer" and rendered.count("Current date: 2026-01-01.") != 1:
            print(f"[gen_tierb_reference] request {i}: rendered text lacks exactly one 'Current date: 2026-01-01.'",
                  file=sys.stderr)
            return 1
        requests.append({"i": i, "ids": tok.encode(rendered, add_special_tokens=False)})

    fn_ids = tok.encode(TOOL_CALL_MARKER.get(row.get("arch"), '<function name="'), add_special_tokens=False)
    n_fn = len(fn_ids)

    def has_run(ids):
        return any(ids[j:j + n_fn] == fn_ids for j in range(len(ids) - n_fn + 1))

    def has_call_history(req):
        return any(m.get("role") == "assistant" and m.get("tool_calls") for m in req.get("messages", []))

    if not any(has_call_history(req) and has_run(r["ids"]) for req, r in zip(lines, requests)):
        print(f"[gen_tierb_reference] function_name_ids {fn_ids} occur in no request with assistant tool_calls history",
              file=sys.stderr)
        return 1

    doc = {
        "key": args.key,
        "template_jinja": row["template_jinja"],
        "n": len(requests),
        "function_name_ids": fn_ids,
        "requests": requests,
    }
    out = Path(args.out) if args.out else HERE / f"tierb_reference_ids_{args.key}.json"
    out.write_text(json.dumps(doc, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"[gen_tierb_reference] {args.key}: {len(requests)} requests -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
