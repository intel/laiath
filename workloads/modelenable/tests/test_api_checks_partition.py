# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure-verdict tests of the V12 thinking_partition raw-replay path (no GPU, no server)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_checks  # noqa: E402


def _chat(content="\n\nA.", reasoning="R1\n", pt=18, ct=30, fr="stop"):
    return {"choices": [{"message": {"reasoning_content": reasoning, "content": content}, "finish_reason": fr}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct}}


def _raw(text="R1\n</think>\n\nA.", pt=18, ct=30, fr="stop"):
    return {"choices": [{"text": text, "finish_reason": fr}], "usage": {"prompt_tokens": pt, "completion_tokens": ct}}


def test_partition_prompt_literal():
    assert api_checks.partition_prompt("Q") == "<s><|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\n"


def test_replay_ok():
    assert api_checks.v_partition_replay(_chat(), _raw())[0] is True


def test_replay_text_mismatch():
    ok, why = api_checks.v_partition_replay(_chat(), _raw(text="R2\n</think>\n\nA."))
    assert not ok and "chat completion_tokens=30 replay=30" in why


def test_replay_prompt_tokens_mismatch():
    ok, why = api_checks.v_partition_replay(_chat(), _raw(pt=19))
    assert not ok and "prompt_tokens" in why


def test_replay_completion_tokens_not_a_verdict_input():
    assert api_checks.v_partition_replay(_chat(), _raw(ct=31))[0] is True


def test_chat_content_with_marker():
    assert api_checks.v_partition_replay(_chat(content="\n\nA.</think>"), _raw())[0] is False


def test_raw_line_round_trip():
    import json
    resp = {"choices": [{"message": {"reasoning_content": "r", "content": "cé"}}], "usage": {"prompt_tokens": 18}}
    line = api_checks.raw_line("api-partition", resp)
    assert line.startswith("API_RAW rid=api-partition {") and "\n" not in line
    assert json.loads(line[line.index(" {") + 1:]) == resp


def test_partition_exact_split_table():
    rows = [
        ("a", _chat(reasoning="R1\n\nA.", content=""), _raw(), False, "split"),
        ("b", _chat(reasoning="R", content="1\n\nA."), _raw(), False, "split"),
        ("c", _chat(), _raw(text="R1\n</think>\n\nA.</think>"), False, "want 1"),
        ("d", _chat(), _raw(text="R1\n\nA."), False, "want 1"),
        ("e", _chat(), _raw(text="<think>\nR1\n</think>\n\nA."), True, ""),
        ("f", _chat(), _raw(fr="length"), False, "finish_reason"),
        ("g", _chat(), _raw(), True, ""),
        ("h", _chat(reasoning="R 1\n"), _raw(), False, "split"),
        ("i", _chat(), _raw(text="R1\n</think>\n\n<think>A."), False, "stray"),
        ("j", _chat(), _raw(text="<think>\nR<think>1\n</think>\n\nA."), False, "stray"),
        ("k", _chat(fr="length"), _raw(), False, "finish_reason"),
    ]
    for row, chat, raw, want_ok, sub in rows:
        ok, why = api_checks.v_partition_replay(chat, raw)
        assert ok is want_ok, f"row {row}: ok={ok} why={why}"
        assert sub in why, f"row {row}: {why!r} lacks {sub!r}"


def test_stream_echo_tool_calls():
    asm = {"reasoning": "", "content": "", "tools": {0: {"name": "f", "arguments": "{}"}}, "finish_reason": "tool_calls"}
    line = api_checks.stream_echo("tool", asm)
    assert line.startswith("API_RAW rid=api-stream-tool-stream assembled=")
    assert '"tool_calls":[{"name":"f","arguments":"{}"}]' in line
    assert '"finish_reason":"tool_calls"' in line
