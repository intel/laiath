# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared helper for the LAIATH Anthropic Messages API benchmark runners.

Mirror of `openai_client.py` — hand-rolled urllib + http.client so the
custom top-level `laiath_metrics` sibling (ADR-ANTH-1) survives end-to-
end. We explicitly avoid the Anthropic Python SDK because its Pydantic
models drop unknown top-level keys silently (same shape as the OpenAI
SDK hazard documented in openai_client.py).

Exposes:
  - wait_for_ready(base_url)                    # polls /ready
  - stream_messages_once(...) -> MessagesResult # one streaming /v1/messages
  - messages_once(...) -> MessagesResult        # non-streaming counterpart
  - warmup(...)                                 # one throwaway request
  - result_to_record(r)                         # JSON-ready record
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

# Windows consoles default to cp1252, which crashes on CJK printouts from
# the multi-turn "Reply in Chinese" fixture. Force UTF-8 as soon as this
# module loads; all runners import it first thing.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:
        pass


DEFAULT_BASE_URL = os.environ.get("LAIATH_API", "http://127.0.0.1:8080/v1")  # non-loopback needs https://; CA via LAIATH_CA_BUNDLE
DEFAULT_MODEL = os.environ.get("LAIATH_MODEL", "Qwen3.5-35B-A3B-Q4_K_M")
DEFAULT_API_KEY = os.environ.get("LAIATH_API_KEY", "not-used")


_LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")


def check_base_url(base_url: str) -> None:
    """Refuse a non-loopback plaintext base URL (TLS on every non-localhost socket)."""
    import urllib.parse

    p = urllib.parse.urlparse(base_url)
    if p.scheme == "https":
        return
    if p.scheme == "http" and (p.hostname or "") in _LOOPBACK_HOSTS:
        return
    raise ValueError(
        f"refusing base URL {base_url!r}: a non-loopback host needs https:// "
        "(use https:// and --ca-bundle / LAIATH_CA_BUNDLE for a private CA)"
    )


def ssl_context_for(base_url: str, ca_bundle: str | None = None):
    """None for loopback http; else a verifying context (system store plus the
    optional CA bundle from `ca_bundle` or env LAIATH_CA_BUNDLE). Never disables
    certificate or hostname verification."""
    import ssl
    import urllib.parse

    check_base_url(base_url)
    if urllib.parse.urlparse(base_url).scheme != "https":
        return None
    ca = ca_bundle or os.environ.get("LAIATH_CA_BUNDLE") or None
    ctx = ssl.create_default_context()
    if ca:
        if not os.path.isfile(ca):
            raise FileNotFoundError(f"CA bundle not found: {ca}")
        ctx.load_verify_locations(cafile=ca)
    return ctx


def open_url(req, timeout: float, ctx=None):
    """urlopen that never uses an env proxy (Intel proxy intercepts 127.0.0.1),
    with or without a TLS context, independent of openai_client being imported."""
    handlers = [urllib.request.ProxyHandler({})]
    if ctx is not None:
        handlers.append(urllib.request.HTTPSHandler(context=ctx))
    return urllib.request.build_opener(*handlers).open(req, timeout=timeout)


def _readiness_url(base_url: str) -> str:
    # base_url is e.g. "https://host:port/v1"; /ready is at the root.
    return base_url.rsplit("/v1", 1)[0].rstrip("/") + "/ready"


# basis: one LAIATH_LIVENESS_QUIET_S window (600 s); the client holds no server process handle, so it cannot tell exit from slow
def wait_for_ready(base_url: str = DEFAULT_BASE_URL, timeout_s: float = 600.0) -> None:
    """Block until `/ready` returns 200. Raises TimeoutError otherwise."""
    ssl_context_for(base_url)  # fail fast on a refused URL / bad CA path
    url = _readiness_url(base_url)
    deadline = time.monotonic() + timeout_s
    last_err: str | None = None
    while time.monotonic() < deadline:
        try:
            with open_url(url, 2.0, ssl_context_for(url)) as resp:
                if resp.status == 200:
                    return
                last_err = f"HTTP {resp.status}"
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}"
        except urllib.error.URLError as e:
            last_err = f"URLError {e.reason}"
        except Exception as e:  # noqa: BLE001
            last_err = type(e).__name__
        time.sleep(1.0)
    raise TimeoutError(
        f"/ready did not return 200 within {timeout_s:.0f}s (last: {last_err})"
    )


@dataclass
class MessagesResult:
    id: str
    # Text assembled across `content_block_delta.text_delta` (or on
    # non-stream: the `text` blocks in `content[]`).
    content: str = ""
    # Thinking content assembled across `thinking_delta` (or `thinking`
    # blocks). Concatenated verbatim — NO `<think>` wrappers on the wire.
    reasoning: str = ""
    # Wall-clock ms to the FIRST SSE frame observed, regardless of type.
    ttft_any_ms: float | None = None
    # Wall-clock ms to the first `content_block_delta` of type
    # `text_delta` (red-team RT5d). Matches OpenAI bench semantics so
    # the baseline-diff is apples-to-apples.
    ttft_content_ms: float | None = None
    # Wall-clock ms to the first `content_block_delta` of type
    # `thinking_delta` (red-team RT5d). Reported as an additional column
    # on the thinking-suite table — NOT used for baseline-diff against
    # the OpenAI run (OpenAI has no analogue).
    ttft_thinking_ms: float | None = None
    total_ms: float = 0.0
    # Anthropic stop_reason, verbatim: "end_turn" | "max_tokens" | "stop_sequence" | "tool_use".
    stop_reason: str | None = None
    prompt_tokens: int | None = None       # rename of usage.input_tokens
    completion_tokens: int | None = None   # rename of usage.output_tokens
    # From `laiath_metrics` sibling (ADR-ANTH-1):
    server_ttft_ms: int | None = None
    prefill_ms: int | None = None
    decode_ms: int | None = None
    decode_tps: float | None = None
    reasoning_tokens: int | None = None
    content_tokens: int | None = None
    finish_reason_detail: str | None = None
    warnings: list[dict[str, Any]] = field(default_factory=list)
    # Structural `think_closed` signal — True iff the SSE stream emitted
    # `content_block_stop(index=0)` followed by
    # `content_block_start(index=1, type="text")` (ADR-ANTH-2).
    think_closed_structural: bool | None = None
    # Model id echoed on `message_start.message.model` (red-team RT5g).
    # Used by the bench to assert ADR-ANTH-4 pin #2: when `--via-alias`
    # is set, the wire-echoed model must equal the client-requested
    # alias, NOT the resolved backend id.
    wire_model: str | None = None
    error: str | None = None
    raw_events: list[dict[str, Any]] = field(default_factory=list)


def _merge_metrics_and_usage(result: MessagesResult, payload: dict[str, Any]) -> None:
    """Pull `usage` + `laiath_metrics` siblings from a stream frame or the
    non-stream Message body.

    Anthropic's `usage` carries `input_tokens` / `output_tokens`; we rename
    them to `prompt_tokens` / `completion_tokens` so the downstream report
    schema aligns 1:1 with the OpenAI benchmark.
    """
    usage = payload.get("usage") or {}
    if usage:
        if "input_tokens" in usage and usage["input_tokens"] is not None:
            # message_start sends output_tokens=0 alongside a non-null
            # input_tokens; message_delta sends output_tokens=M with NO
            # input_tokens. Keep the first non-null input_tokens seen.
            if result.prompt_tokens is None:
                result.prompt_tokens = usage["input_tokens"]
        if "output_tokens" in usage and usage["output_tokens"] is not None:
            # Last-wins — message_delta is the authoritative final value.
            result.completion_tokens = usage["output_tokens"]
    metrics = payload.get("laiath_metrics") or {}
    if metrics:
        for k in (
            "server_ttft_ms",
            "prefill_ms",
            "decode_ms",
            "decode_tps",
            "reasoning_tokens",
            "content_tokens",
            "finish_reason_detail",
        ):
            if k in metrics and metrics[k] is not None:
                setattr(result, k, metrics[k])
        if metrics.get("warnings"):
            result.warnings = list(metrics["warnings"])


def _build_request_body(
    *,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    stream: bool,
    system: str | None,
    thinking: dict[str, Any] | None,
    temperature: float | None,
    top_p: float | None,
    top_k: int | None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: dict[str, Any] | str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if system is not None:
        body["system"] = system
    if thinking is not None:
        body["thinking"] = thinking
    if temperature is not None:
        body["temperature"] = temperature
    if top_p is not None:
        body["top_p"] = top_p
    if top_k is not None:
        body["top_k"] = top_k
    if tools:
        body["tools"] = tools
    if tool_choice is not None:
        # Anthropic accepts: {"type": "auto"} | {"type": "any"}
        # | {"type": "tool", "name": "..."}. Bare strings tolerated
        # for caller convenience: "auto" | "any" | "required" → mapped.
        if isinstance(tool_choice, str):
            mapped = {"required": "any", "auto": "auto", "any": "any"}.get(
                tool_choice.lower(), tool_choice
            )
            body["tool_choice"] = {"type": mapped}
        else:
            body["tool_choice"] = tool_choice
    return body


def _raw_stream_messages(base_url: str, body: dict[str, Any]):
    """Fire a streaming /v1/messages request and yield parsed SSE events.

    Each yielded value is a dict:
      {"event": "<event name>", "data": {...parsed JSON payload...}}

    We parse both the `event:` line and the `data:` line (Anthropic SSE
    emits both, one event per frame). The OpenAI chat API doesn't emit
    the `event:` line, but Anthropic does.
    """
    import http.client
    import urllib.parse

    parsed = urllib.parse.urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path_prefix = parsed.path.rstrip("/")
    body_bytes = json.dumps(body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Authorization": f"Bearer {DEFAULT_API_KEY}",
        # Most Anthropic clients send anthropic-version; the server is
        # permissive (no version gate in v1), but include it for realism.
        "anthropic-version": "2023-06-01",
    }
    ctx = ssl_context_for(base_url)
    conn_kw = {"context": ctx} if ctx is not None else {}
    conn = conn_cls(host, port, timeout=600.0, **conn_kw)  # basis: one LAIATH_LIVENESS_QUIET_S window; the client holds no server process handle, so it cannot tell exit from slow
    try:
        conn.request("POST", f"{path_prefix}/messages", body=body_bytes, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            payload = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status}: {payload[:200]}")
        buf = b""
        while True:
            chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
            if not chunk:
                break
            buf += chunk
            while b"\n\n" in buf:
                frame, buf = buf.split(b"\n\n", 1)
                event_name: str | None = None
                # Per SSE spec (https://html.spec.whatwg.org/multipage/
                # server-sent-events.html#event-stream-interpretation),
                # multiple `data:` lines within a single frame concatenate
                # with newline separators before being parsed. Anthropic
                # rarely emits multi-line `data:` payloads today, but the
                # spec-compliant accumulator is required so we don't
                # silently drop a continuation chunk if they ever add
                # tool_use / redacted_thinking output that wraps (red-team
                # RT5c).
                data_parts: list[str] = []
                for line in frame.split(b"\n"):
                    if line.startswith(b"event: "):
                        event_name = line[len(b"event: "):].decode("utf-8").strip()
                    elif line.startswith(b"data: "):
                        data_parts.append(line[len(b"data: "):].decode("utf-8"))
                if not data_parts:
                    continue
                data_str = "\n".join(data_parts)
                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                # Fall back to data.type when event: header is absent.
                if event_name is None:
                    event_name = data.get("type")
                yield {"event": event_name, "data": data}
    finally:
        conn.close()


def _messages_once_with_tools(
    messages: list[dict[str, Any]],
    *,
    model: str,
    base_url: str,
    system: str | None,
    thinking: dict[str, Any] | None,
    max_tokens: int,
    temperature: float | None,
    top_p: float | None,
    top_k: int | None,
    tools: list[dict[str, Any]] | None,
    tool_choice: dict[str, Any] | str | None,
    request_id: str,
) -> MessagesResult:
    """Non-streaming /v1/messages call that returns a streaming-shaped
    MessagesResult — used when the request carries `tools` /
    `tool_choice` and the engine rejects `stream=true` for those.
    Synthesizes a single `message_delta` raw_event carrying the
    non-stream response's `laiath_metrics` so callers that reverse-
    scan for the terminal usage event continue to work.
    """
    result = MessagesResult(id=request_id)
    body = _build_request_body(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        stream=False,
        system=system,
        thinking=thinking,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        tools=tools,
        tool_choice=tool_choice,
    )
    req = urllib.request.Request(
        url=f"{base_url.rstrip('/')}/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {DEFAULT_API_KEY}",
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with open_url(req, 600.0, ssl_context_for(base_url)) as resp:  # basis: one LAIATH_LIVENESS_QUIET_S window; the client holds no server process handle, so it cannot tell exit from slow
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        _merge_metrics_and_usage(result, data)
        result.stop_reason = data.get("stop_reason")
        wire_model = data.get("model")
        if isinstance(wire_model, str) and wire_model:
            result.wire_model = wire_model
        for block in data.get("content") or []:
            btype = block.get("type")
            if btype == "text":
                result.content += block.get("text") or ""
            elif btype == "thinking":
                result.reasoning += block.get("thinking") or ""
        result.raw_events.append({"event": "message_delta", "data": data})
    except Exception as e:  # noqa: BLE001
        result.error = f"{type(e).__name__}: {e}"
    result.total_ms = (time.perf_counter() - t0) * 1000.0
    if result.server_ttft_ms is None and result.prefill_ms is not None:
        result.server_ttft_ms = result.prefill_ms
    return result


def stream_messages_once(
    messages: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    system: str | None = None,
    thinking: dict[str, Any] | None = None,
    max_tokens: int = 256,
    temperature: float | None = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: dict[str, Any] | str | None = None,
    request_id: str = "",
) -> MessagesResult:
    """Fire one streaming /v1/messages request; return metrics + text +
    stop_reason + structural think_closed signal.

    `temperature=None` omits the field — server falls back to its mode-
    specific default (0.6 for thinking, 0.7 for non-thinking), matching
    laiath-bench CLI parity.

    `tools` / `tool_choice` exercise the engine's grammar-constrained
    decoding path. When set, the engine constructs an llguidance EBNF
    schema covering the union of tool input_schemas (plus a "no_tool"
    text fallback when tool_choice="auto"); `m6_grammar_active=true`
    surfaces in the SSE laiath_metrics.features. tool_choice="any"
    /"required" forces a tool_use response — useful for WL-04's
    grammar gate.
    """
    result = MessagesResult(id=request_id)

    # Anthropic engines today (laiath-api) reject `stream=true` together
    # with `tools` / `tool_choice` (HTTP 400, "streaming with tools/
    # tool_choice is not yet implemented on /v1/messages"). Route those
    # requests through the non-streaming path and synthesize a
    # streaming-shaped MessagesResult so the caller's contract is
    # preserved. Streaming-only fields (ttft_*_ms) are approximated
    # from total_ms because the non-stream response carries the full
    # body atomically.
    if tools or tool_choice is not None:
        return _messages_once_with_tools(
            messages,
            model=model,
            base_url=base_url,
            system=system,
            thinking=thinking,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            tools=tools,
            tool_choice=tool_choice,
            request_id=request_id,
        )

    body = _build_request_body(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        stream=True,
        system=system,
        thinking=thinking,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        tools=tools,
        tool_choice=tool_choice,
    )

    # Track structural think-closed (ADR-ANTH-2): a content_block_stop at
    # index 0 followed by a content_block_start at index 1 with type=text.
    saw_thinking_stop_at_index_0 = False
    saw_text_start_at_index_1 = False
    # Per-block type map so deltas know whether they are text_delta or
    # thinking_delta in case the delta type key is missing.
    block_types: dict[int, str] = {}

    t0 = time.perf_counter()
    try:
        for ev in _raw_stream_messages(base_url, body):
            result.raw_events.append(ev)
            name = ev.get("event")
            data = ev.get("data") or {}
            if result.ttft_any_ms is None:
                result.ttft_any_ms = (time.perf_counter() - t0) * 1000.0

            if name == "message_start":
                msg = data.get("message") or {}
                _merge_metrics_and_usage(result, msg)
                # Red-team RT5g: capture the wire-echoed model id so the
                # bench can assert ADR-ANTH-4 pin #2 (wire echoes the
                # CLIENT-requested id, not the resolved backend id) when
                # `--via-alias` is in play.
                wire_model = msg.get("model")
                if isinstance(wire_model, str) and wire_model:
                    result.wire_model = wire_model
            elif name == "content_block_start":
                idx = data.get("index")
                cb = data.get("content_block") or {}
                if isinstance(idx, int):
                    block_types[idx] = cb.get("type") or "text"
                if idx == 1 and (cb.get("type") == "text"):
                    saw_text_start_at_index_1 = True
            elif name == "content_block_delta":
                idx = data.get("index")
                delta = data.get("delta") or {}
                dtype = delta.get("type")
                # Preferred path: use delta.type.
                # Red-team RT5d: track ttft_content_ms (first text_delta)
                # and ttft_thinking_ms (first thinking_delta) separately.
                # OpenAI-bench baseline-diff keys on ttft_content_ms
                # only; ttft_thinking_ms is an Anthropic-only column on
                # the thinking-suite table.
                if dtype == "text_delta":
                    piece = delta.get("text") or ""
                    if piece and result.ttft_content_ms is None:
                        result.ttft_content_ms = (time.perf_counter() - t0) * 1000.0
                    result.content += piece
                elif dtype == "thinking_delta":
                    piece = delta.get("thinking") or ""
                    if piece and result.ttft_thinking_ms is None:
                        result.ttft_thinking_ms = (time.perf_counter() - t0) * 1000.0
                    result.reasoning += piece
                elif dtype == "signature_delta":
                    pass  # out of scope for the bench record
                else:
                    # Fallback: infer from block_types.
                    btype = block_types.get(idx) if isinstance(idx, int) else None
                    if btype == "text" and "text" in delta:
                        piece = delta.get("text") or ""
                        if piece and result.ttft_content_ms is None:
                            result.ttft_content_ms = (time.perf_counter() - t0) * 1000.0
                        result.content += piece
                    elif btype == "thinking" and "thinking" in delta:
                        piece = delta.get("thinking") or ""
                        if piece and result.ttft_thinking_ms is None:
                            result.ttft_thinking_ms = (time.perf_counter() - t0) * 1000.0
                        result.reasoning += piece
            elif name == "content_block_stop":
                idx = data.get("index")
                if idx == 0 and block_types.get(0) == "thinking":
                    saw_thinking_stop_at_index_0 = True
            elif name == "message_delta":
                # Terminal usage-carrying event (ADR-ANTH-1). Pulls both
                # output_tokens and laiath_metrics (incl. warnings[]).
                _merge_metrics_and_usage(result, data)
                delta = data.get("delta") or {}
                if "stop_reason" in delta:
                    result.stop_reason = delta.get("stop_reason")
            elif name == "message_stop":
                # Stream end marker; nothing to do.
                pass
            elif name == "error":
                result.error = json.dumps(data)
    except Exception as e:  # noqa: BLE001
        result.error = f"{type(e).__name__}: {e}"

    result.total_ms = (time.perf_counter() - t0) * 1000.0
    # Structural think_closed signal: only meaningful when thinking was
    # actually requested. If the caller did not ask for thinking, leave it
    # None so the runner can distinguish "n/a" from "False".
    if thinking is not None:
        result.think_closed_structural = (
            saw_thinking_stop_at_index_0 and saw_text_start_at_index_1
        )
    return result


def messages_once(
    messages: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    system: str | None = None,
    thinking: dict[str, Any] | None = None,
    max_tokens: int = 256,
    temperature: float | None = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    request_id: str = "",
) -> MessagesResult:
    """Non-streaming variant. Reads the full Message body via urllib so
    top-level `laiath_metrics` survives intact."""
    result = MessagesResult(id=request_id)
    body = _build_request_body(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        stream=False,
        system=system,
        thinking=thinking,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )
    req = urllib.request.Request(
        url=f"{base_url.rstrip('/')}/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {DEFAULT_API_KEY}",
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with open_url(req, 600.0, ssl_context_for(base_url)) as resp:  # basis: one LAIATH_LIVENESS_QUIET_S window; the client holds no server process handle, so it cannot tell exit from slow
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        _merge_metrics_and_usage(result, data)
        result.stop_reason = data.get("stop_reason")
        # RT5g parity on the non-stream path: capture the echoed model id.
        wire_model = data.get("model")
        if isinstance(wire_model, str) and wire_model:
            result.wire_model = wire_model
        for block in data.get("content") or []:
            btype = block.get("type")
            if btype == "text":
                result.content += block.get("text") or ""
            elif btype == "thinking":
                result.reasoning += block.get("thinking") or ""
    except Exception as e:  # noqa: BLE001
        result.error = f"{type(e).__name__}: {e}"
    result.total_ms = (time.perf_counter() - t0) * 1000.0
    return result


def warmup(
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
) -> None:
    """Issue one throwaway request to pay the first-decode JIT cost."""
    _ = stream_messages_once(
        [{"role": "user", "content": "Hi"}],
        model=model,
        base_url=base_url,
        system=None,
        thinking=None,
        max_tokens=4,
        temperature=0.0,
        request_id="__warmup__",
    )


# --------------------------------------------------------------------------
# OpenAI-baseline-diff normalisation (bench runner feeds this through
# `bench_anthropic.py`'s record pipeline; mirror of openai_client.result_to_record).
# --------------------------------------------------------------------------


def _normalise_finish_reason(stop_reason: str | None) -> str | None:
    """Anthropic → OpenAI finish_reason bucketing for the baseline-diff
    space (bench §6.3 normalisation table).
      end_turn      → stop
      max_tokens    → length
      stop_sequence → stop (side-channel captured as-is on the record)
      tool_use      → other (out of scope v1)
      anything else → other
    """
    if stop_reason is None:
        return None
    if stop_reason == "end_turn":
        return "stop"
    if stop_reason == "max_tokens":
        return "length"
    if stop_reason == "stop_sequence":
        return "stop"
    return "other"


def result_to_record(r: MessagesResult) -> dict[str, Any]:
    """Serialise a MessagesResult as a JSON-ready record. Shape aligns
    1:1 with openai_client.result_to_record where concepts match so the
    bench-report schema is baseline-diffable."""
    return {
        "id": r.id,
        "content": r.content,
        "reasoning": r.reasoning,
        # OpenAI-shape `finish_reason` for cross-benchmark diffing.
        "finish_reason": _normalise_finish_reason(r.stop_reason),
        # Anthropic-specific value kept verbatim for audit.
        "stop_reason": r.stop_reason,
        "finish_reason_detail": r.finish_reason_detail,
        "ttft_any_ms": round(r.ttft_any_ms, 2) if r.ttft_any_ms is not None else None,
        # RT5d: split TTFT — content = first text_delta (baseline-diffable
        # against the OpenAI bench), thinking = first thinking_delta
        # (Anthropic-only, surfaced on the thinking-suite table).
        "ttft_content_ms": round(r.ttft_content_ms, 2) if r.ttft_content_ms is not None else None,
        "ttft_thinking_ms": round(r.ttft_thinking_ms, 2) if r.ttft_thinking_ms is not None else None,
        "total_wall_ms": round(r.total_ms, 2),
        "server_ttft_ms": r.server_ttft_ms,
        "prefill_ms": r.prefill_ms,
        "decode_ms": r.decode_ms,
        "decode_tps": round(r.decode_tps, 3) if r.decode_tps is not None else None,
        "prompt_tokens": r.prompt_tokens,
        "completion_tokens": r.completion_tokens,
        "reasoning_tokens": r.reasoning_tokens,
        "content_tokens": r.content_tokens,
        "warnings": r.warnings,
        "think_closed_structural": r.think_closed_structural,
        # RT5g: wire-echoed model id (message_start.model / non-stream
        # response `model`). The bench asserts this equals the client-
        # requested alias when `--via-alias` is set.
        "wire_model": r.wire_model,
        "error": r.error,
    }
