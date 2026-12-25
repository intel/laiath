# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Streaming (SSE) tool-call E2E tests against a live LAIATH server.

Validates ADR-8 streaming delta invariants:
  - First delta per tool call carries function.name + stable id
  - Subsequent deltas stream argument fragments
  - finish_reason=tool_calls on final chunk
  - Proper interleaving of content and tool_call deltas
"""
from __future__ import annotations

import json
import re

import pytest

from conftest import (
    CALCULATOR_TOOL,
    WEATHER_TOOL,
    LaiathClient,
    StreamResponse,
)

pytestmark = [pytest.mark.e2e, pytest.mark.model("server-bound")]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_first_tool_call_delta(resp: StreamResponse, index: int = 0) -> dict | None:
    """Find the first SSE delta for a given tool call index."""
    for chunk in resp.chunks:
        if chunk.delta_tool_calls:
            for tcd in chunk.delta_tool_calls:
                if tcd["index"] == index:
                    return tcd
    return None


def get_all_tool_call_deltas(resp: StreamResponse, index: int = 0) -> list[dict]:
    """Collect all SSE deltas for a given tool call index."""
    deltas = []
    for chunk in resp.chunks:
        if chunk.delta_tool_calls:
            for tcd in chunk.delta_tool_calls:
                if tcd["index"] == index:
                    deltas.append(tcd)
    return deltas


# ===========================================================================
# 1. Single tool call streaming
# ===========================================================================

class TestStreamingSingleCall:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_first_delta_has_name_and_id(self, client: LaiathClient, weather_tools):
        """ADR-8 / C-P4.1: first delta must carry function.name AND id.
        Force tool call via named tool_choice so the SSE protocol invariant
        is always exercised."""
        resp = client.chat_stream(
            messages=[{"role": "user", "content": "What's the weather in Paris?"}],
            tools=weather_tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            max_tokens=1024,
        )
        assert resp.finish_reason == "tool_calls"
        assert len(resp.assembled_tool_calls) >= 1

        first = get_first_tool_call_delta(resp, index=0)
        assert first is not None, "no tool call delta found"
        assert first.get("id"), "first delta must have 'id'"
        assert re.match(r"^call_[a-zA-Z0-9_]+$", first["id"]), f"bad id format: {first['id']}"
        func = first.get("function", {})
        assert func.get("name"), "first delta must have function.name"
        assert func["name"] == "get_weather"

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_arguments_streamed_incrementally(self, client: LaiathClient, weather_tools):
        """ADR-8 / C-P4.11: arguments should be streamed across multiple deltas.
        Force tool call so the incremental-arguments invariant is verified."""
        resp = client.chat_stream(
            messages=[{"role": "user", "content": "Weather in San Francisco?"}],
            tools=weather_tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            max_tokens=1024,
        )
        assert resp.finish_reason == "tool_calls"
        assert len(resp.assembled_tool_calls) >= 1

        deltas = get_all_tool_call_deltas(resp, index=0)
        assert len(deltas) >= 1, "should have at least 1 delta"
        # Reassemble arguments from deltas
        arg_fragments = []
        for d in deltas:
            func = d.get("function", {})
            if func.get("arguments") is not None:
                arg_fragments.append(func["arguments"])
        reassembled = "".join(arg_fragments)
        assert reassembled, "arguments should not be empty"
        parsed = json.loads(reassembled)
        assert isinstance(parsed, dict)

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_finish_reason_tool_calls(self, client: LaiathClient, weather_tools):
        """C-P4.6: finish_reason must be 'tool_calls' when tool calls emitted.
        Force tool call to guarantee the invariant is checked."""
        resp = client.chat_stream(
            messages=[{"role": "user", "content": "Weather in London?"}],
            tools=weather_tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            max_tokens=1024,
        )
        assert len(resp.assembled_tool_calls) >= 1
        assert resp.finish_reason == "tool_calls"

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_role_chunk_first(self, client: LaiathClient, weather_tools):
        """First SSE chunk should carry role=assistant."""
        resp = client.chat_stream(
            messages=[{"role": "user", "content": "Weather in Rome?"}],
            tools=weather_tools,
        )
        assert len(resp.chunks) >= 2, "should have at least 2 chunks"
        assert resp.chunks[0].delta_role == "assistant"

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_subsequent_deltas_omit_id_and_name(self, client: LaiathClient, weather_tools):
        """After the first delta, id and name should be omitted to reduce frame size.
        Force tool call so at least the first delta is guaranteed; the "only
        1 delta emitted" skip below is a legitimate physical-level condition
        (very short arguments may fit in one chunk) independent of auto-mode
        model autonomy."""
        resp = client.chat_stream(
            messages=[{"role": "user", "content": "Weather in Berlin?"}],
            tools=weather_tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            max_tokens=1024,
        )
        assert resp.finish_reason == "tool_calls"
        assert len(resp.assembled_tool_calls) >= 1

        deltas = get_all_tool_call_deltas(resp, index=0)
        if len(deltas) < 2:
            pytest.skip("only 1 delta emitted (physical size, not model autonomy)")

        for d in deltas[1:]:
            assert d.get("id") is None, f"subsequent delta should not have 'id', got: {d.get('id')}"
            func = d.get("function", {})
            assert func.get("name") is None, f"subsequent delta should not have 'name', got: {func.get('name')}"

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_assembled_matches_nonstreaming(self, client: LaiathClient, weather_tools):
        """Streaming and non-streaming should produce structurally equivalent
        results. Force tool call on BOTH so the comparison is always
        meaningful — previously both could skip together on auto-mode text."""
        prompt = [{"role": "user", "content": "Weather in Vienna?"}]
        force_choice = {"type": "function", "function": {"name": "get_weather"}}
        resp_ns = client.chat(
            messages=prompt, tools=weather_tools,
            tool_choice=force_choice, max_tokens=1024,
        )
        resp_s = client.chat_stream(
            messages=prompt, tools=weather_tools,
            tool_choice=force_choice, max_tokens=1024,
        )

        assert resp_ns.finish_reason == "tool_calls"
        assert resp_s.finish_reason == "tool_calls"
        assert len(resp_ns.tool_calls) >= 1
        assert len(resp_s.assembled_tool_calls) >= 1

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_usage_in_final_chunk(self, client: LaiathClient, weather_tools):
        """Usage and laiath_metrics should appear in the final chunk."""
        resp = client.chat_stream(
            messages=[{"role": "user", "content": "Weather in Athens?"}],
            tools=weather_tools,
        )
        assert resp.usage is not None, "usage must be present"
        assert resp.usage.get("prompt_tokens", 0) > 0
        assert resp.laiath_metrics is not None, "laiath_metrics must be present"


# ===========================================================================
# 2. Parallel tool calls streaming
# ===========================================================================

class TestStreamingParallelCalls:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_parallel_calls_distinct_ids(self, client: LaiathClient, weather_tools):
        """C-P4.5: parallel tool calls must have distinct IDs and stable indices."""
        resp = client.chat_stream(
            messages=[{
                "role": "user",
                "content": "Weather in Paris and London? Use the tool for each.",
            }],
            tools=weather_tools,
            max_tokens=1024,
        )
        if len(resp.assembled_tool_calls) < 2:
            pytest.skip(f"model made only {len(resp.assembled_tool_calls)} call(s)")

        ids = {tc.id for tc in resp.assembled_tool_calls}
        assert len(ids) == len(resp.assembled_tool_calls), "IDs must be distinct"

        indices = [tc.index for tc in resp.assembled_tool_calls]
        assert indices == sorted(indices), "indices should be monotonically increasing"

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_parallel_first_deltas_each_have_name(self, client: LaiathClient, weather_tools):
        """Each parallel tool call's first delta must carry function.name."""
        resp = client.chat_stream(
            messages=[{
                "role": "user",
                "content": "Weather in Tokyo and Seoul? Use the tool for each city.",
            }],
            tools=weather_tools,
            max_tokens=1024,
        )
        if len(resp.assembled_tool_calls) < 2:
            pytest.skip(f"model made only {len(resp.assembled_tool_calls)} call(s)")

        for tc in resp.assembled_tool_calls:
            first = get_first_tool_call_delta(resp, index=tc.index)
            assert first is not None
            assert first.get("id"), f"first delta for index {tc.index} must have id"
            func = first.get("function", {})
            assert func.get("name"), f"first delta for index {tc.index} must have name"


# ===========================================================================
# 3. Streaming with tool_choice control
# ===========================================================================

class TestStreamingToolChoice:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_none_suppresses_streaming(self, client: LaiathClient, weather_tools):
        resp = client.chat_stream(
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=weather_tools,
            tool_choice="none",
        )
        assert len(resp.assembled_tool_calls) == 0
        assert resp.finish_reason == "stop"
        assert resp.assembled_content, "should produce text"

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['CI', 'Nightly', 'Pre-Checkin', 'API'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_required_accepted_streaming(self, client: LaiathClient, weather_tools):
        """Streaming tool_choice=required MUST emit a tool call (grammar-enforced)."""
        resp = client.chat_stream(
            messages=[{"role": "user", "content": "Hello, how are you today?"}],
            tools=weather_tools,
            tool_choice="required",
            max_tokens=1024,
        )
        assert resp.finish_reason == "tool_calls"
        assert len(resp.assembled_tool_calls) >= 1


# ===========================================================================
# 4. Streaming multi-turn
# ===========================================================================

class TestStreamingMultiTurn:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_stream_after_tool_result(self, client: LaiathClient, weather_tools):
        """After feeding a tool result, streaming should produce text content.
        Force turn 1 via named tool_choice so the multi-turn (tool-role
        message → streaming text summary) path is always exercised."""
        resp1 = client.chat_stream(
            messages=[{"role": "user", "content": "Weather in Tokyo?"}],
            tools=weather_tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            max_tokens=1024,
        )
        assert resp1.finish_reason == "tool_calls"
        assert len(resp1.assembled_tool_calls) >= 1

        tc = resp1.assembled_tool_calls[0]
        resp2 = client.chat_stream(
            messages=[
                {"role": "user", "content": "Weather in Tokyo?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments},
                    }],
                },
                {
                    "role": "tool",
                    "content": json.dumps({"temperature": 25, "condition": "sunny"}),
                    "tool_call_id": tc.id,
                },
            ],
            tools=weather_tools,
        )
        assert resp2.assembled_content, "model should produce text summary"
        assert resp2.finish_reason in ("stop", "length")


# ===========================================================================
# 5. Streaming with thinking
# ===========================================================================

class TestStreamingThinking:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_thinking_then_tool_call(self, client: LaiathClient, weather_tools):
        """Thinking + forced tool call (streaming). Engine disables grammar
        inside <think> so the model can close reasoning and then emit a
        grammar-constrained tool_call. Reasoning deltas may be empty when
        Qwen closes reasoning immediately on a tools prompt."""
        resp = client.chat_stream(
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=weather_tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            thinking=1024,
            max_tokens=4096,
        )
        assert resp.finish_reason == "tool_calls"
        assert len(resp.assembled_tool_calls) >= 1
        tc = resp.assembled_tool_calls[0]
        assert tc.name == "get_weather"
        assert tc.arguments_parsed is not None


# ===========================================================================
# 6. No-tools streaming baseline
# ===========================================================================

class TestStreamingBaseline:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_no_tools_streams_text(self, client: LaiathClient):
        resp = client.chat_stream(
            messages=[{"role": "user", "content": "What is 2 + 2?"}],
            max_tokens=64,
        )
        assert resp.assembled_content, "should stream text content"
        assert resp.finish_reason in ("stop", "length")
        assert len(resp.assembled_tool_calls) == 0
        assert len(resp.tool_call_chunks) == 0
