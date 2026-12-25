#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fill the marked claim-audit text blocks from `.claude/hooks/claim_schema.json`.

A block is the text between `<!-- claim-schema:begin NAME -->` and `<!-- claim-schema:end NAME -->` in the
claim-audit agent prompts. The schema is the single source; generated blocks are committed and a drift test
(`--check`) fails on any mismatch. The run also refuses (exit 3) while the `header-format` template differs from the
prompt `_claim_render.reviewer_prompt` builds.

Usage:
    python .laiath/scripts/gen_claim_text.py            # rewrite the blocks
    python .laiath/scripts/gen_claim_text.py --check    # exit 1 on drift, write nothing
"""
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import _claim_schema as S  # noqa: E402
import _claim_render as R  # noqa: E402
import _rule_card as RC  # noqa: E402

TARGETS = (".claude/agents/claim-reviewer.md", ".claude/agents/claim-audit-dispatcher.md",
           *(f".claude/agents/{a}.md" for a in S.schema()["author_agents"]))
BLOCK = re.compile(r"(<!-- claim-schema:begin (?P<name>[a-z-]+) -->\n)(?P<body>.*?)(<!-- claim-schema:end (?P=name) -->)",
                   re.S)
CARD_TARGET = "AGENTS.md"
CARD_BLOCK = re.compile(r"(<!-- rule-card:begin card -->\n)(?P<body>.*?)(<!-- rule-card:end card -->)", re.S)


def process_card(text, card_text):
    """Rewrite the `rule-card` block of AGENTS.md from `_rule_card.json`; (new, found)."""
    found = []

    def sub(m):
        found.append(1)
        return m.group(1) + "```text\n" + card_text + "\n```\n" + m.group(3)

    return CARD_BLOCK.sub(sub, text), bool(found)


def render(name, value):
    if name == "verdict-values":
        return f"`{value}`\n"
    if name in ("quorum-rule", "batch-rule", "launch-denies"):
        return "".join(f"- {line}\n" for line in value)
    return "```text\n" + "\n".join(value) + "\n```\n"


def process(text, schema_text):
    missing = []

    def sub(m):
        name = m.group("name")
        if name not in schema_text:
            missing.append(name)
            return m.group(0)
        return m.group(1) + render(name, schema_text[name]) + m.group(4)

    out = BLOCK.sub(sub, text)
    return out, missing


def main(argv):
    check = "--check" in argv
    bad = R.template_problems()
    if bad:                                   # the template must match the prompt the hook builds (plan 5.2, round 12 B6)
        print("header-format template differs from the reviewer prompt: " + "; ".join(bad), file=sys.stderr)
        return 3
    schema_text = {**S.schema()["text"], "launch-denies": S.launch_deny_lines()}      # the fix lines of `deny_text`, R20-C-1
    drift = []
    for rel in TARGETS:
        path = os.path.join(ROOT, rel)
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        new, missing = process(text, schema_text)
        if missing:
            print(f"{rel}: unknown block(s) {missing}", file=sys.stderr)
            return 2
        if new != text:
            drift.append(rel)
            if not check:
                with open(path, "w", encoding="utf-8", newline="") as f:
                    f.write(new)
    card = RC.card_text()
    if not card:
        print("rule card did not load", file=sys.stderr)
        return 2
    path = os.path.join(ROOT, CARD_TARGET)
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    new, found = process_card(text, card)
    if not found:
        print(f"{CARD_TARGET}: rule-card block missing", file=sys.stderr)
        return 2
    if new != text:
        drift.append(CARD_TARGET)
        if not check:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(new)
    if check and drift:
        print("claim text drift: " + ", ".join(drift), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
