# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""API-stage E2E tests for the minijinja-sole chat-template refactor (#1402).

Validates, against a live LAIATH server (Qwen3.x thinking-capable arch), the two
behaviour changes the refactor makes at the /v1/chat/completions surface:

  1. **Omitted `thinking` field defers to the GGUF template's own default**
     (C1/C2/C3). Pre-refactor the server injected a hard-coded per-arch ON;
     now the server passes None -> the minijinja renderer omits the
     `enable_thinking` key -> the template's `{% if enable_thinking is undefined %}`
     branch fires. For a Qwen3.x template (default ON) a request that OMITS the
     thinking field must still produce reasoning_content. (Must send a RAW body
     that omits the key — the shared LaiathClient forces `thinking=false`.)
     An explicit `thinking:false` must still suppress it.

  2. **Tool-calling still renders + extracts** through the sole minijinja
     renderer (D3) and passes the runtime `<tool_call>`-marker structural guard
     (D4) that replaced the blessed-hash admission gate.

Both skip cleanly when no server is reachable (conftest `server_check`).
"""
from __future__ import annotations

import json
import os

import pytest
import requests

pytestmark = [pytest.mark.e2e, pytest.mark.model("server-bound")]


def _raw_chat(base_url: str, model: str, body_extra: dict) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "In one short sentence, what is 17 + 25?"}],
        "max_tokens": 256,
        "temperature": 0.0,
        **body_extra,
    }
    r = requests.post(url, json=body, timeout=600)
    assert r.status_code == 200, f"HTTP {r.status_code}: {r.text[:400]}"
    return r.json()


def _reasoning(data: dict) -> str | None:
    return data["choices"][0]["message"].get("reasoning_content")


def _is_thinking_arch(model: str) -> bool:
    """Qwen3.x (qwen35/qwen35moe) arches whose template defaults thinking ON
    (the omitted-thinking test). Gemma4 also admits thinking
    (laiath-model arches.rs supports_thinking -> true) but its template default
    is off, so it is excluded here. Detected by model id substring, or by the
    GGUF `general.architecture` a server wrapper exports as LAIATH_MODEL_ARCH
    (a qwen35 GGUF can be served under an id without "qwen", e.g. Bonsai)."""
    arch = os.environ.get("LAIATH_MODEL_ARCH", "").lower()
    return "qwen" in model.lower() or arch.startswith("qwen3")


def _is_gemma(model: str) -> bool:
    return "gemma" in model.lower()


# suite 'none': every profile is launched with `--default-thinking off`
# (workloads/ci-profiles/resolve_ci_profile.py), so an omitted `thinking` is
# forced Off and this assertion cannot hold there. Re-enable (API) once a
# server pass without that pin exists.
@pytest.mark.wl('ALL')
@pytest.mark.suite(['none'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.feature('M5-spec-decode')
def test_omitted_thinking_defers_to_template_default(base_url, model_name, server_check):
    """No `thinking` field -> template default (ON for Qwen3.x) -> reasoning_content present.
    Explicit thinking:false -> suppressed. Proves the default now comes from the
    template (omission), not a hard-coded constant, and that omit != force-off."""
    if not _is_thinking_arch(model_name):
        pytest.skip(f"omitted-thinking-default test is for a thinking-capable arch; got {model_name!r}")
    # Omit the key entirely (NOT thinking:false).
    omitted = _raw_chat(base_url, model_name, {})
    # Explicit off.
    off = _raw_chat(base_url, model_name, {"thinking": False})

    r_omit = _reasoning(omitted)
    r_off = _reasoning(off)

    assert r_omit, (
        "omitted-thinking request produced no reasoning_content — the template's "
        "default-ON branch did not fire (regression in the omission default)"
    )
    assert not r_off, (
        f"explicit thinking:false still produced reasoning_content: {r_off[:120]!r}"
    )


@pytest.mark.wl('ALL')
@pytest.mark.suite(['CI', 'API'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.feature('M6-grammar')
def test_tool_call_renders_and_extracts_via_minijinja(base_url, model_name, server_check):
    """A tools request renders the tool surface through the sole minijinja
    renderer and is extracted — exercises the D4 <tool_call>-marker structural
    guard end-to-end (a render that produced no tool surface would 4xx)."""
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
            },
        },
    }]
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model_name,
        "messages": [{"role": "user", "content": "What's the weather in Tokyo? Use the tool."}],
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": 256,
        "temperature": 0.0,
        "thinking": False,
    }
    r = requests.post(url, json=body, timeout=600)
    assert r.status_code == 200, f"HTTP {r.status_code}: {r.text[:400]}"
    data = r.json()
    tcs = data["choices"][0]["message"].get("tool_calls")
    if not tcs:
        pytest.skip("model chose a text response (acceptable for auto mode); render/guard still passed (200)")
    tc = tcs[0]["function"]
    assert tc["name"] == "get_weather", f"unexpected tool: {tc['name']}"
    args = json.loads(tc["arguments"])
    assert "city" in args, f"tool args missing 'city': {args}"


@pytest.mark.wl('ALL')
@pytest.mark.suite(['CI', 'API'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.feature('M5-spec-decode')
def test_gemma4_thinking_capability_gate(base_url, model_name, server_check):
    """Gemma4 admits thinking (laiath-model arches.rs supports_thinking ->
    true for gemma4; the API Router splits the <|channel>thought reasoning
    channel). The complement of the Qwen thinking-default test:
      - omitted `thinking` -> template default off -> NO reasoning_content.
      - explicit `thinking:true` -> HTTP 200 with non-empty reasoning_content;
        no channel/turn marker leaks into content or reasoning_content.
        content may be empty (max_tokens can end inside the reasoning channel);
        the answer text is not judged.
    Skips unless the served model is a Gemma4 arch."""
    if not _is_gemma(model_name):
        pytest.skip(f"gemma4 capability-gate test needs a Gemma4 server; got {model_name!r}")

    # Omitted thinking → 200, no reasoning (Gemma4 does not think).
    omitted = _raw_chat(base_url, model_name, {})
    assert not _reasoning(omitted), (
        f"Gemma4 produced reasoning_content on an omitted-thinking request: "
        f"{_reasoning(omitted)!r} — capability gate should keep it non-thinking"
    )

    # Explicit thinking:true → admitted: 200 with a split reasoning channel.
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model_name,
        "messages": [{"role": "user", "content": "What is 17 + 25?"}],
        "max_tokens": 64,
        "temperature": 0.0,
        "thinking": True,
    }
    r = requests.post(url, json=body, timeout=120)
    assert r.status_code == 200, (
        f"explicit thinking:true on Gemma4 should be admitted (200), "
        f"got HTTP {r.status_code}: {r.text[:300]}"
    )
    msg = r.json()["choices"][0]["message"]
    reasoning = msg.get("reasoning_content")
    content = msg.get("content") or ""
    assert isinstance(reasoning, str) and reasoning, (
        f"thinking:true on Gemma4 produced no reasoning_content: {msg!r:.300}"
    )
    for field_name, text in (("content", content), ("reasoning_content", reasoning)):
        for marker in ("<|channel>", "<channel|>", "<|turn>", "<turn|>"):
            assert marker not in text, f"{marker!r} leaked into {field_name}: {text[:200]!r}"
        assert not text.startswith("thought\n"), (
            f"channel header 'thought\\n' leaked into {field_name}: {text[:200]!r}"
        )
