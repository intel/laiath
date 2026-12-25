# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Text tests for the plan card, scope card, rules-reminder, gap-recording guidance and CLAUDE.md pointer
(cards C-O-3, C-O-5, C-O-6 text half, C-O-8, extra-4 of the O track). Same style as test_harness_text_rules.py."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PLAN = ".claude/agents/plan.md"
SCOPE = ".claude/agents/scope.md"
REMINDER = ".claude/commands/laiath/rules-reminder.md"
GUIDE = "docs/harness/gap-recording-guidance.md"


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def test_plan_card_names_the_stdlib_gguf_header_reader_for_tokenizer_keys() -> None:
    text = _norm(_read(PLAN))
    assert "gguf_header.py" in text
    assert "python3 -I .laiath/scripts/gguf_header.py <gguf>" in text


def test_plan_card_no_comparison_gguf_is_decided_not_relayed() -> None:
    text = _norm(_read(PLAN))
    assert "return the missing path as a question" not in text
    assert "names a comparison path" in text
    assert "no comparison GGUF available" in text


def test_plan_card_analysis_mode_budget_deny_sentence_is_one_clean_sentence() -> None:
    text = _norm(_read(PLAN))
    assert "In analysis mode a [PLAN BUDGET] deny means: write gguf-analysis.md with what you have and return." in text
    assert "then a [PLAN BUDGET] deny means write gguf-analysis.md and return: write the file" not in text


def test_scope_card_host_probe_file_is_named_only_to_say_it_is_not_written() -> None:
    text = _norm(_read(SCOPE))
    hits = [m.start() for m in re.finditer(re.escape("scope/host-probe.md"), text)]
    assert len(hits) == 1, hits
    assert "instead of writing" in text[max(0, hits[0] - 30):hits[0]]


def test_scope_card_host_ready_command_carries_weights_dir() -> None:
    text = _norm(_read(SCOPE))
    assert "host_ready.py check --task <task> --exec <target> --weights-dir <folder of the gguf>" in text


def _denials_section() -> str:
    text = _read(REMINDER)
    i = text.index("### Hook denials")
    j = text.find("\n---", i)
    return _norm(text[i:j if j != -1 else len(text)])


def test_rules_reminder_section_b_has_a_hook_denials_rule() -> None:
    sec = _denials_section()
    assert "whole denial" in sec
    assert "owner" in sec
    assert "if the denial names no remedy that applies, record and stop, never retry the same input" in sec.lower()
    text = _read(REMINDER)
    assert text.index("## B ·") < text.index("### Hook denials") < text.index("## C ·")


def test_claude_md_points_to_the_hook_denials_rule() -> None:
    text = _norm(_read("CLAUDE.md"))
    assert "Hook denials" in text and "rules-reminder" in text
    assert "section B" in text


def test_gap_guidance_b1_says_a_denial_pauses_only_after_its_remedy() -> None:
    text = _norm(_read(GUIDE))
    assert ("A denial becomes a pause trigger (SIG-3) only after its own remedy was tried or shown inapplicable; "
            "it is still recorded as a row.") in text
