#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""HF apply_chat_template oracle goldens (gemma4 tool calling, plan.md C-GOLD).

For each hand-written case runs
`transformers.AutoTokenizer.from_pretrained(hf_dir, local_files_only=True).apply_chat_template(...)`
twice (tokenize=False -> hf_text, tokenize=True -> hf_ids) and records the transformers
version and the sha256 of tokenizer.json and chat_template.jinja. Offline; nothing is
imported from the HF dir (run with `python3 -I`).

Usage (repo root):
  python3 -I tools/tok-conformance/gen_hf_apply_goldens.py --hf-dir <dir> --cases <cases.json> --out <goldens.json>
"""
import argparse
import hashlib
import json
import os
import sys


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import transformers
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.hf_dir, local_files_only=True)
    with open(args.cases, encoding="utf-8") as f:
        cases = json.load(f)

    out_cases = []
    for c in cases:
        kw = {"add_generation_prompt": c["add_generation_prompt"]}
        if c.get("tools"):
            kw["tools"] = c["tools"]
        if "enable_thinking" in c:
            kw["enable_thinking"] = c["enable_thinking"]
        msgs = json.loads(json.dumps(c["messages"]))
        for m in msgs:
            for tc in m.get("tool_calls") or []:
                a = tc["function"].get("arguments")
                if isinstance(a, str):
                    tc["function"]["arguments"] = json.loads(a)  # HF template wants an object
        text = tok.apply_chat_template(msgs, tokenize=False, **kw)
        enc = tok.apply_chat_template(msgs, tokenize=True, **kw)
        ids = enc["input_ids"] if hasattr(enc, "keys") else enc
        ids = [int(i) for i in ids]
        if not ids:
            print("empty hf_ids for case", c["id"], file=sys.stderr)
            return 1
        rec = {
            "id": c["id"],
            "messages": c["messages"],
            "tools": c.get("tools"),
            "add_generation_prompt": c["add_generation_prompt"],
        }
        if "enable_thinking" in c:
            rec["enable_thinking"] = c["enable_thinking"]
        rec["hf_text"] = text
        rec["hf_ids"] = ids
        out_cases.append(rec)

    doc = {
        "generator": "tools/tok-conformance/gen_hf_apply_goldens.py",
        "transformers": transformers.__version__,
        "hf_tokenizer_sha256": sha256_file(os.path.join(args.hf_dir, "tokenizer.json")),
        "hf_template_sha256": sha256_file(os.path.join(args.hf_dir, "chat_template.jinja")),
        "cases": out_cases,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"cases={len(out_cases)} transformers={transformers.__version__}")
    for c in out_cases:
        print(c["id"], len(c["hf_ids"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
