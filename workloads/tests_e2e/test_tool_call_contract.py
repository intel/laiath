# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""API contract tests — validate wire format without relying on model behavior.

These tests verify the server's structural guarantees:
  - Response shapes match OpenAI spec
  - Error handling for malformed requests
  - Schema compliance for all tool-call related fields
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

import pytest

from conftest import (
    WEATHER_TOOL,
    LaiathClient,
    API_KEY,
)

pytestmark = [pytest.mark.e2e, pytest.mark.model("server-bound")]


# ===========================================================================
# 1. Response shape validation
# ===========================================================================

class TestResponseShape:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_non_streaming_response_has_required_fields(self, client: LaiathClient, weather_tools):
        resp = client.chat(
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=weather_tools,
        )
        raw = resp.raw
        assert "id" in raw
        assert raw["object"] == "chat.completion"
        assert "created" in raw
        assert isinstance(raw["created"], int)
        assert "model" in raw
        assert "choices" in raw
        assert len(raw["choices"]) >= 1
        assert "usage" in raw
        assert "laiath_metrics" in raw

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_choice_has_required_fields(self, client: LaiathClient, weather_tools):
        resp = client.chat(
            messages=[{"role": "user", "content": "Hello"}],
            tools=weather_tools,
        )
        choice = resp.raw["choices"][0]
        assert "index" in choice
        assert "message" in choice
        assert "finish_reason" in choice
        msg = choice["message"]
        assert msg["role"] == "assistant"
        assert "content" in msg

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_tool_call_has_openai_shape(self, client: LaiathClient, weather_tools):
        resp = client.chat(
            messages=[{"role": "user", "content": "Weather in London?"}],
            tools=weather_tools,
        )
        if not resp.tool_calls:
            pytest.skip("model chose text response")
        raw_tc = resp.raw["choices"][0]["message"]["tool_calls"][0]
        assert "id" in raw_tc
        assert raw_tc["type"] == "function"
        assert "function" in raw_tc
        assert "name" in raw_tc["function"]
        assert "arguments" in raw_tc["function"]
        assert isinstance(raw_tc["function"]["arguments"], str)

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_usage_shape(self, client: LaiathClient):
        resp = client.chat(
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=16,
        )
        u = resp.usage
        assert u is not None
        assert "prompt_tokens" in u
        assert "completion_tokens" in u
        assert "total_tokens" in u
        assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_laiath_metrics_shape(self, client: LaiathClient, weather_tools):
        resp = client.chat(
            messages=[{"role": "user", "content": "Weather in NYC?"}],
            tools=weather_tools,
        )
        m = resp.laiath_metrics
        assert m is not None
        for key in ("prefill_ms", "decode_ms", "decode_tps", "server_ttft_ms", "finish_reason_detail"):
            assert key in m, f"missing key: {key}"
        assert isinstance(m["prefill_ms"], int)
        assert isinstance(m["decode_ms"], int)
        assert isinstance(m["decode_tps"], (int, float))


# ===========================================================================
# 2. Streaming chunk shape validation
# ===========================================================================

class TestStreamingChunkShape:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_chunks_have_correct_object_type(self, client: LaiathClient, weather_tools):
        resp = client.chat_stream(
            messages=[{"role": "user", "content": "Weather in Berlin?"}],
            tools=weather_tools,
        )
        for chunk in resp.chunks:
            raw = chunk.raw
            assert raw.get("object") == "chat.completion.chunk"
            assert "id" in raw
            assert "model" in raw
            assert "choices" in raw

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_all_chunks_share_same_id(self, client: LaiathClient):
        resp = client.chat_stream(
            messages=[{"role": "user", "content": "Say hello."}],
            max_tokens=32,
        )
        ids = {c.raw["id"] for c in resp.chunks}
        assert len(ids) == 1, f"all chunks should share the same id, got: {ids}"

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.feature('M6-grammar')
    def test_finish_reason_only_on_last_choice_chunk(self, client: LaiathClient, weather_tools):
        resp = client.chat_stream(
            messages=[{"role": "user", "content": "Weather in Milan?"}],
            tools=weather_tools,
        )
        chunks_with_finish = [
            c for c in resp.chunks
            if c.finish_reason is not None
        ]
        assert len(chunks_with_finish) == 1, (
            f"exactly one chunk should have finish_reason, got {len(chunks_with_finish)}"
        )


# ===========================================================================
# 3. Error handling
# ===========================================================================

class TestErrorHandling:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('server-only')
    @pytest.mark.feature('M6-grammar')
    def test_missing_messages_returns_error(self, client: LaiathClient):
        url = client.chat_url
        body = {"model": client.model}
        req = urllib.request.Request(
            url=url,
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {API_KEY}",
            },
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=10)
        assert exc_info.value.code in (400, 422)

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('server-only')
    @pytest.mark.feature('M6-grammar')
    def test_empty_messages_handled(self, client: LaiathClient):
        """Empty messages should either return 4xx OR a valid empty completion.

        LAIATH currently accepts empty messages and generates a default response;
        that's acceptable as long as the wire format stays valid.
        """
        url = client.chat_url
        body = {"model": client.model, "messages": [], "max_tokens": 16}
        req = urllib.request.Request(
            url=url,
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {API_KEY}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            # If accepted, response must still be structurally valid
            assert data.get("object") == "chat.completion"
            assert "choices" in data
        except urllib.error.HTTPError as e:
            assert e.code in (400, 422), f"unexpected status {e.code}"


# ===========================================================================
# 4. Models endpoint
# ===========================================================================

class TestModelsEndpoint:

    # laiath-marker-block
    @pytest.mark.wl('WL-04')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('server-only')
    @pytest.mark.feature('M6-grammar')
    def test_models_list_shape(self, base_url, server_check):
        url = base_url.rstrip("/") + "/models"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        assert data["object"] == "list"
        assert len(data["data"]) >= 1
        card = data["data"][0]
        assert "id" in card
        assert card["object"] == "model"
        assert "created" in card
        assert "owned_by" in card
