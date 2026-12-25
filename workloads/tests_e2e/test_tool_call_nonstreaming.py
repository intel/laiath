# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Non-streaming tool-call E2E tests against a live LAIATH server.

Covers:
  - Single tool call invocation
  - Parallel tool calls (multi-city weather)
  - tool_choice variants (none / auto / required / named function)
  - Multi-turn conversation chains
  - No-tools baseline regression
  - Edge cases (CJK params, empty tools, mixed prose+tool)
"""
from __future__ import annotations

import json
import re

import pytest

from conftest import (
    CALCULATOR_TOOL,
    SEARCH_TOOL,
    WEATHER_TOOL,
    ChatResponse,
    LaiathClient,
)

pytestmark = [pytest.mark.e2e, pytest.mark.model("server-bound")]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def assert_tool_call_shape(tc, *, expected_name: str | None = None):
    """Validate a tool call has the correct OpenAI shape."""
    assert tc.id, "tool call must have a non-empty id"
    assert re.match(r"^call_[a-zA-Z0-9_]+$", tc.id), f"id format wrong: {tc.id}"
    assert tc.name, "tool call must have a function name"
    if expected_name:
        assert tc.name == expected_name, f"expected {expected_name}, got {tc.name}"
    assert tc.arguments is not None, "arguments must not be None"
    assert tc.arguments_parsed is not None, f"arguments must be valid JSON, got: {tc.arguments}"


# ===========================================================================
# 1. Single tool call
# ===========================================================================

class TestSingleToolCall:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_model_calls_weather_tool(self, client: LaiathClient, weather_tools):
        resp = client.chat(
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=weather_tools,
        )
        if not resp.tool_calls:
            pytest.skip("model chose text response (acceptable for auto mode)")
        assert len(resp.tool_calls) >= 1
        tc = resp.tool_calls[0]
        assert_tool_call_shape(tc, expected_name="get_weather")
        assert "city" in tc.arguments_parsed
        assert resp.finish_reason == "tool_calls"

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_finish_reason_is_tool_calls(self, client: LaiathClient, weather_tools):
        resp = client.chat(
            messages=[{"role": "user", "content": "Look up the weather in London using the tool."}],
            tools=weather_tools,
        )
        if resp.tool_calls:
            assert resp.finish_reason == "tool_calls"
        else:
            assert resp.finish_reason in ("stop", "length")

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_usage_present(self, client: LaiathClient, weather_tools):
        resp = client.chat(
            messages=[{"role": "user", "content": "Weather in Tokyo?"}],
            tools=weather_tools,
        )
        assert resp.usage is not None
        assert resp.usage["prompt_tokens"] > 0
        assert resp.usage["total_tokens"] > 0

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_laiath_metrics_present(self, client: LaiathClient, weather_tools):
        resp = client.chat(
            messages=[{"role": "user", "content": "Weather in Berlin?"}],
            tools=weather_tools,
        )
        m = resp.laiath_metrics
        assert m is not None
        assert "prefill_ms" in m
        assert "decode_ms" in m
        assert "decode_tps" in m
        if resp.tool_calls:
            assert m.get("finish_reason_detail") == "tool_calls_emitted"


# ===========================================================================
# 2. Parallel tool calls
# ===========================================================================

class TestParallelToolCalls:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_two_cities_parallel(self, client: LaiathClient, weather_tools):
        resp = client.chat(
            messages=[{
                "role": "user",
                "content": "What's the weather in Paris and London? Use the get_weather tool for each city separately.",
            }],
            tools=weather_tools,
            max_tokens=1024,
        )
        if len(resp.tool_calls) < 2:
            pytest.skip(f"model made only {len(resp.tool_calls)} call(s)")
        assert resp.tool_calls[0].name == "get_weather"
        assert resp.tool_calls[1].name == "get_weather"
        ids = {tc.id for tc in resp.tool_calls}
        assert len(ids) == len(resp.tool_calls), "each tool call must have a unique id"
        cities = {tc.arguments_parsed.get("city", "").lower() for tc in resp.tool_calls}
        assert len(cities) >= 2, f"expected 2 distinct cities, got: {cities}"

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_mixed_tools_parallel(self, client: LaiathClient, multi_tools):
        resp = client.chat(
            messages=[{
                "role": "user",
                "content": (
                    "Do two things: 1) get the weather in Tokyo, "
                    "2) calculate 123 * 456. Use the appropriate tool for each."
                ),
            }],
            tools=multi_tools,
            max_tokens=1024,
        )
        if len(resp.tool_calls) < 2:
            pytest.skip(f"model made only {len(resp.tool_calls)} call(s)")
        names = {tc.name for tc in resp.tool_calls}
        assert "get_weather" in names
        assert "calculate" in names


# ===========================================================================
# 3. tool_choice control
# ===========================================================================

class TestToolChoice:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['none'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_none_suppresses_tool_calls(self, client: LaiathClient, weather_tools):
        resp = client.chat(
            messages=[{"role": "user", "content": "What's the weather in Paris?"}],
            tools=weather_tools,
            tool_choice="none",
        )
        assert len(resp.tool_calls) == 0, "tool_choice=none must suppress all tool calls"
        assert resp.finish_reason == "stop"
        assert resp.content, "model should produce text when tools are suppressed"

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_required_accepted(self, client: LaiathClient, weather_tools):
        """tool_choice=required MUST yield a tool call (enforced by grammar)."""
        resp = client.chat(
            messages=[{"role": "user", "content": "Hello, how are you?"}],
            tools=weather_tools,
            tool_choice="required",
            max_tokens=1024,
        )
        assert resp.finish_reason == "tool_calls", \
            f"required must force a tool call, got finish_reason={resp.finish_reason}"
        assert len(resp.tool_calls) >= 1
        for tc in resp.tool_calls:
            assert_tool_call_shape(tc)

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_auto_default(self, client: LaiathClient, weather_tools):
        resp = client.chat(
            messages=[{"role": "user", "content": "What's the weather in Paris?"}],
            tools=weather_tools,
            tool_choice="auto",
        )
        # auto mode: model decides, either outcome is valid
        if resp.tool_calls:
            assert resp.finish_reason == "tool_calls"
        else:
            assert resp.finish_reason in ("stop", "length")

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly', 'API'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_named_function_accepted(self, client: LaiathClient, multi_tools):
        """tool_choice={type:function,function:{name:X}} MUST call exactly X (grammar-enforced)."""
        resp = client.chat(
            messages=[{"role": "user", "content": "What's the weather in Paris?"}],
            tools=multi_tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            max_tokens=1024,
        )
        assert resp.finish_reason == "tool_calls"
        assert len(resp.tool_calls) >= 1
        for tc in resp.tool_calls:
            assert_tool_call_shape(tc, expected_name="get_weather")


# ===========================================================================
# 4. Multi-turn conversation chains
# ===========================================================================

class TestMultiTurn:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_two_turn_call_result_summary(self, client: LaiathClient, weather_tools):
        """Turn 1: force tool call via grammar. Turn 2: provide result, model summarizes.
        Forcing turn 1 guarantees the multi-turn path (tool role message) is
        always exercised — previously the test was gated on auto-mode model
        autonomy and could silently skip."""
        resp1 = client.chat(
            messages=[{"role": "user", "content": "What's the weather in Tokyo?"}],
            tools=weather_tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            max_tokens=1024,
        )
        assert resp1.finish_reason == "tool_calls"
        assert len(resp1.tool_calls) >= 1

        tc = resp1.tool_calls[0]
        resp2 = client.chat(
            messages=[
                {"role": "user", "content": "What's the weather in Tokyo?"},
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
                    "content": json.dumps({"temperature": 22, "condition": "sunny", "humidity": 45}),
                    "tool_call_id": tc.id,
                },
            ],
            tools=weather_tools,
        )
        assert resp2.content, "model should produce text summary after tool result"
        assert resp2.finish_reason in ("stop", "length")

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_three_turn_chain(self, client: LaiathClient, weather_tools):
        """Turn 1→tool (forced), turn 2→result+optional new tool, turn 3→result→text.
        Turn 1 forced via named tool_choice; later turns left in auto so the
        test can observe whether the model requests a second lookup or
        summarises directly — either outcome is covered by the assertion
        below."""
        resp1 = client.chat(
            messages=[{
                "role": "user",
                "content": "Compare the weather in Paris and Tokyo. Check Paris first.",
            }],
            tools=weather_tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            max_tokens=1024,
        )
        assert resp1.finish_reason == "tool_calls"
        assert len(resp1.tool_calls) >= 1

        tc1 = resp1.tool_calls[0]
        messages_t2 = [
            {"role": "user", "content": "Compare the weather in Paris and Tokyo. Check Paris first."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": tc1.id,
                    "type": "function",
                    "function": {"name": tc1.name, "arguments": tc1.arguments},
                }],
            },
            {
                "role": "tool",
                "content": json.dumps({"temperature": 18, "condition": "cloudy"}),
                "tool_call_id": tc1.id,
            },
        ]
        resp2 = client.chat(messages=messages_t2, tools=weather_tools, max_tokens=1024)

        if resp2.tool_calls:
            tc2 = resp2.tool_calls[0]
            messages_t3 = messages_t2 + [
                {
                    "role": "assistant",
                    "content": resp2.content or "",
                    "tool_calls": [{
                        "id": tc2.id,
                        "type": "function",
                        "function": {"name": tc2.name, "arguments": tc2.arguments},
                    }],
                },
                {
                    "role": "tool",
                    "content": json.dumps({"temperature": 28, "condition": "sunny"}),
                    "tool_call_id": tc2.id,
                },
            ]
            resp3 = client.chat(messages=messages_t3, tools=weather_tools, tool_choice="none", max_tokens=1024)
            assert resp3.content, "final turn should produce text comparison"
        else:
            assert resp2.content, "model should eventually produce text"


# ===========================================================================
# 5. Thinking + tool call coexistence
# ===========================================================================

class TestThinkingWithTools:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_thinking_on_with_tool_call(self, client: LaiathClient, weather_tools):
        """Thinking + forced tool call. The engine disables grammar masking
        inside the <think> region so the model can close reasoning and
        subsequently emit a grammar-constrained tool_call. Qwen3 under tools
        often closes reasoning immediately (empty reasoning_content), which
        is acceptable — the invariant verified here is that the tool_call
        itself is shape-correct."""
        resp = client.chat(
            messages=[{"role": "user", "content": "What's the weather in Berlin?"}],
            tools=weather_tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            thinking=True,
            max_tokens=1024,
        )
        assert resp.finish_reason == "tool_calls"
        assert len(resp.tool_calls) >= 1
        assert_tool_call_shape(resp.tool_calls[0], expected_name="get_weather")

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_thinking_budget_with_tool_call(self, client: LaiathClient, weather_tools):
        """Thinking budget + forced tool call. With the per-request reasoning
        budget (thinking='low' → 128 tokens by default), the engine injects
        </think> once the budget is hit, preventing reasoning from
        consuming the whole max_tokens budget.

        Uses a multi-step reasoning prompt so Qwen actually engages the
        <think> region instead of skipping it — previously the test used
        a simple "Weather in Seoul?" prompt which Qwen answered without
        reasoning, masking whether the budget was ever triggered."""
        resp = client.chat(
            messages=[{
                "role": "user",
                "content": (
                    "I just flew from San Francisco via Tokyo to Seoul. "
                    "Think step by step about which city's weather I should "
                    "check for my current location, then call the tool."
                ),
            }],
            tools=weather_tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            thinking="low",
            max_tokens=1024,
        )
        assert resp.finish_reason == "tool_calls"
        assert len(resp.tool_calls) >= 1
        assert_tool_call_shape(resp.tool_calls[0])
        # Budget enforcement contract: if reasoning was produced at all,
        # it must not have exceeded the 'low' budget (default 128 tokens).
        # `laiath_metrics.reasoning_tokens` is the authoritative count.
        m = resp.laiath_metrics
        assert m is not None, "laiath_metrics must be present"
        rt = m.get("reasoning_tokens")
        if rt is not None and rt > 0:
            # 'low' default = 128; allow +8 slack for the </think> close
            # plus any immediate-post-think tokens the budget-close path
            # consumes before seen_think_end flips.
            assert rt <= 128 + 8, (
                f"reasoning_tokens={rt} exceeded 'low' budget (128 + 8 slack); "
                "budget enforcement may be broken"
            )

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_thinking_false_no_reasoning(self, client: LaiathClient, weather_tools):
        resp = client.chat(
            messages=[{"role": "user", "content": "Weather in Madrid?"}],
            tools=weather_tools,
            thinking=False,
        )
        # reasoning_content should be absent or empty when thinking is off
        assert not resp.reasoning_content


# ===========================================================================
# 6. No-tools baseline regression
# ===========================================================================

class TestNoToolsBaseline:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_no_tools_produces_text(self, client: LaiathClient):
        resp = client.chat(
            messages=[{"role": "user", "content": "What is 2 + 2?"}],
            max_tokens=64,
        )
        assert resp.content, "should produce text content"
        assert resp.finish_reason in ("stop", "length")
        assert len(resp.tool_calls) == 0

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_empty_tools_array(self, client: LaiathClient):
        resp = client.chat(
            messages=[{"role": "user", "content": "Hello!"}],
            tools=[],
            max_tokens=64,
        )
        assert resp.content
        assert len(resp.tool_calls) == 0


# ===========================================================================
# 7. Edge cases
# ===========================================================================

class TestEdgeCases:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_cjk_parameter_values(self, client: LaiathClient, weather_tools):
        """CJK city names should round-trip correctly. Forces a tool call via
        named tool_choice so parser behaviour is always exercised (auto-mode
        skip would silently hide regressions)."""
        resp = client.chat(
            messages=[{"role": "user", "content": "东京的天气怎么样？请用get_weather工具查询。"}],
            tools=weather_tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            max_tokens=1024,
        )
        assert resp.finish_reason == "tool_calls"
        assert len(resp.tool_calls) >= 1
        assert_tool_call_shape(resp.tool_calls[0], expected_name="get_weather")
        args = resp.tool_calls[0].arguments_parsed
        assert "city" in args
        # The city value should be non-empty (may be CJK or romanized)
        assert args["city"], "city parameter should not be empty"

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_arguments_are_valid_json(self, client: LaiathClient, weather_tools):
        """Force a tool call so the JSON-parse assertion is always exercised."""
        resp = client.chat(
            messages=[{"role": "user", "content": "Weather in New York City?"}],
            tools=weather_tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            max_tokens=1024,
        )
        assert resp.finish_reason == "tool_calls"
        assert len(resp.tool_calls) >= 1
        for tc in resp.tool_calls:
            parsed = json.loads(tc.arguments)
            assert isinstance(parsed, dict), f"arguments should be a JSON object, got {type(parsed)}"

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_tool_call_id_format(self, client: LaiathClient, weather_tools):
        """Force a tool call so the id-format regex is always exercised."""
        resp = client.chat(
            messages=[{"role": "user", "content": "Weather in Sydney?"}],
            tools=weather_tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            max_tokens=1024,
        )
        assert resp.finish_reason == "tool_calls"
        assert len(resp.tool_calls) >= 1
        for tc in resp.tool_calls:
            assert re.match(r"^call_[a-zA-Z0-9_]+$", tc.id), f"bad id format: {tc.id}"
