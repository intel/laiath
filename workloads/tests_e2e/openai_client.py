# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared helper for the OpenAI-compatible LAIATH API benchmark runners.

Exposes:
  - make_client() -> OpenAI          # configured against the local server
  - wait_for_ready(base_url)         # polls /ready
  - stream_once(messages, ...)       # one streaming chat, full metrics
  - chat_once(messages, ...)         # non-streaming counterpart

Metric conventions (see plan.md §1 ADR-2):
  server_ttft_ms / prefill_ms / decode_ms / decode_tps / reasoning_tokens /
  content_tokens live at the top-level `laiath_metrics` sibling of `usage`
  (NOT inside `usage`). We read them via a raw httpx fallback because the
  openai SDK's Pydantic models drop unknown top-level keys silently.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterable

# Windows consoles default to cp1252, which crashes on CJK printouts from
# the multi-turn "Reply in Chinese" fixture (red-team #15). Force UTF-8
# as soon as this module loads; all runners import it first thing.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:
        pass

# NOTE: the openai SDK is NOT required to run these benchmarks — stream_once
# and chat_once below talk to laiath-api directly via http.client / urllib so
# that our custom `laiath_metrics` sibling field (ADR-2) survives end-to-end.
# `make_client()` below is a convenience wrapper for ad-hoc SDK usage only;
# it lazy-imports openai so the runners work on systems without the SDK.

# Bypass corporate proxy for localhost (Intel proxy intercepts 127.0.0.1).
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
urllib.request.install_opener(
    urllib.request.build_opener(urllib.request.ProxyHandler({}))
)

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
    """urlopen that never uses an env proxy: with a TLS context the default
    urlopen builds a fresh opener that reads HTTPS_PROXY, so build one here."""
    if ctx is None:
        return urllib.request.urlopen(req, timeout=timeout)
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=ctx)
    )
    return opener.open(req, timeout=timeout)


def make_client(base_url: str = DEFAULT_BASE_URL):
    """Optional helper — only imports openai if actually called."""
    from openai import OpenAI  # type: ignore

    import httpx  # type: ignore

    ctx = ssl_context_for(base_url)
    http_client = httpx.Client(verify=ctx) if ctx is not None else None
    return OpenAI(base_url=base_url, api_key=DEFAULT_API_KEY, http_client=http_client)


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
class ChatResult:
    id: str
    content: str = ""
    reasoning: str = ""
    ttft_any_ms: float | None = None
    ttft_content_ms: float | None = None
    total_ms: float = 0.0
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    # From `laiath_metrics` sibling:
    server_ttft_ms: int | None = None
    prefill_ms: int | None = None
    decode_ms: int | None = None
    decode_tps: float | None = None
    decode_tps_sys: float | None = None
    sys_decode_active_ms: int | None = None
    sys_decode_tokens: int | None = None
    reasoning_tokens: int | None = None
    content_tokens: int | None = None
    finish_reason_detail: str | None = None
    error: str | None = None
    warnings: list[dict[str, Any]] = field(default_factory=list)
    raw_chunks: list[dict[str, Any]] = field(default_factory=list)
    request_start_perf: float = 0.0
    token_arrival_ms: list[float] = field(default_factory=list)
    mtp_drafted: int | None = None
    mtp_accepted: int | None = None


def _merge_metrics(result: ChatResult, chunk: dict[str, Any]) -> None:
    """Apply `laiath_metrics` + `usage` siblings from a chunk or response body."""
    usage = chunk.get("usage") or {}
    if usage:
        if "prompt_tokens" in usage:
            result.prompt_tokens = usage["prompt_tokens"]
        if "completion_tokens" in usage:
            result.completion_tokens = usage["completion_tokens"]
    metrics = chunk.get("laiath_metrics") or {}
    if metrics:
        for k in (
            "server_ttft_ms",
            "prefill_ms",
            "decode_ms",
            "decode_tps",
            "decode_tps_sys",
            "sys_decode_active_ms",
            "sys_decode_tokens",
            "reasoning_tokens",
            "content_tokens",
            "finish_reason_detail",
        ):
            if k in metrics and metrics[k] is not None:
                setattr(result, k, metrics[k])
        if metrics.get("warnings"):
            result.warnings = list(metrics["warnings"])


def _raw_stream(base_url: str, model: str, messages: list[dict], **kwargs) -> Iterable[dict]:
    """Fire a streaming chat and yield parsed SSE JSON chunks.

    We bypass the openai SDK here because it parses chunks into Pydantic
    models that discard unknown top-level keys (our `laiath_metrics`).
    """
    import http.client
    import urllib.parse

    parsed = urllib.parse.urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path_prefix = parsed.path.rstrip("/")
    body = json.dumps({"model": model, "messages": messages, "stream": True, **kwargs})
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Authorization": f"Bearer {DEFAULT_API_KEY}",
    }
    ctx = ssl_context_for(base_url)
    conn_kw = {"context": ctx} if ctx is not None else {}
    conn = conn_cls(host, port, timeout=600.0, **conn_kw)  # basis: one LAIATH_LIVENESS_QUIET_S window; the client holds no server process handle, so it cannot tell exit from slow
    try:
        conn.request("POST", f"{path_prefix}/chat/completions", body=body, headers=headers)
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
                for line in frame.split(b"\n"):
                    if line.startswith(b"data: "):
                        payload = line[len(b"data: "):].decode("utf-8")
                        if payload == "[DONE]":
                            return
                        try:
                            yield json.loads(payload)
                        except json.JSONDecodeError:
                            continue
    finally:
        conn.close()


def stream_once(
    messages: list[dict],
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    thinking: bool = False,
    max_tokens: int = 256,
    temperature: float | None = 0.0,
    request_id: str = "",
) -> ChatResult:
    """Fire one streaming chat request; return metrics + text + finish_reason.

    `temperature=None` omits the field entirely — server falls back to its
    mode-specific default (0.6 for thinking, 0.7 for non-thinking) with
    top-p sampling, matching laiath-bench CLI parity.
    """
    result = ChatResult(id=request_id)
    kwargs: dict[str, Any] = {"max_tokens": max_tokens}
    if temperature is not None:
        kwargs["temperature"] = temperature
    kwargs["thinking"] = thinking
    if request_id:
        kwargs["user"] = request_id

    t0 = time.perf_counter()
    result.request_start_perf = t0
    try:
        for chunk in _raw_stream(base_url, model, messages, **kwargs):
            result.raw_chunks.append(chunk)
            if result.ttft_any_ms is None:
                result.ttft_any_ms = (time.perf_counter() - t0) * 1000.0
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    if result.ttft_content_ms is None:
                        result.ttft_content_ms = (time.perf_counter() - t0) * 1000.0
                    result.content += delta["content"]
                    result.token_arrival_ms.append((time.perf_counter() - t0) * 1000.0)
                if delta.get("reasoning_content"):
                    if result.ttft_content_ms is None:
                        result.ttft_content_ms = (time.perf_counter() - t0) * 1000.0
                    result.reasoning += delta["reasoning_content"]
                fr = choices[0].get("finish_reason")
                if fr:
                    result.finish_reason = fr
            _merge_metrics(result, chunk)
    except Exception as e:  # noqa: BLE001
        result.error = f"{type(e).__name__}: {e}"
    result.total_ms = (time.perf_counter() - t0) * 1000.0
    # Server-side engine errors mid-stream surface as a synthesized cancelled
    # final chunk (see laiath-api/src/handlers/chat.rs Ok(Err(_)) arm). The
    # only signal that this is NOT a real client cancel is
    # finish_reason_detail="server_internal_error" + a warning carrying the
    # engine error message. Promote it to result.error so runners that branch
    # on `cr.error` treat it as a transport ERROR rather than an empty-content
    # FAIL.
    if result.error is None and result.finish_reason_detail == "server_internal_error":
        msg = ""
        for w in result.warnings:
            if w.get("code") == "server_internal_error":
                v = w.get("value")
                if isinstance(v, str):
                    msg = v
                    break
        result.error = f"server_internal_error: {msg}" if msg else "server_internal_error"
    return result


def chat_once(
    messages: list[dict],
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    thinking: bool = False,
    max_tokens: int = 256,
    temperature: float = 0.0,
    request_id: str = "",
) -> ChatResult:
    """Non-streaming variant. Reads the full ChatCompletion body via urllib
    so custom top-level `laiath_metrics` survives intact."""
    result = ChatResult(id=request_id)
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    body["thinking"] = thinking
    if request_id:
        body["user"] = request_id

    req = urllib.request.Request(
        url=f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {DEFAULT_API_KEY}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with open_url(req, 600.0, ssl_context_for(base_url)) as resp:  # basis: one LAIATH_LIVENESS_QUIET_S window; the client holds no server process handle, so it cannot tell exit from slow
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        _merge_metrics(result, data)
        choices = data.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            result.content = msg.get("content") or ""
            result.reasoning = msg.get("reasoning_content") or ""
            result.finish_reason = choices[0].get("finish_reason")
    except Exception as e:  # noqa: BLE001
        result.error = f"{type(e).__name__}: {e}"
    result.total_ms = (time.perf_counter() - t0) * 1000.0
    return result


def warmup(
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
) -> None:
    """Issue one throwaway request to pay the first-decode JIT cost (red-team #8).

    We don't care about correctness here — just burn the warmup path.
    """
    _ = stream_once(
        [{"role": "user", "content": "Hi"}],
        model=model,
        base_url=base_url,
        thinking=False,
        max_tokens=4,
        request_id="__warmup__",
    )


def result_to_record(r: ChatResult) -> dict[str, Any]:
    """Serialise a ChatResult as a JSON-ready record. Omits raw_chunks."""
    return {
        "id": r.id,
        "content": r.content,
        "reasoning": r.reasoning,
        "finish_reason": r.finish_reason,
        "finish_reason_detail": r.finish_reason_detail,
        "ttft_any_ms": round(r.ttft_any_ms, 2) if r.ttft_any_ms is not None else None,
        "ttft_content_ms": round(r.ttft_content_ms, 2) if r.ttft_content_ms is not None else None,
        "total_wall_ms": round(r.total_ms, 2),
        "server_ttft_ms": r.server_ttft_ms,
        "prefill_ms": r.prefill_ms,
        "decode_ms": r.decode_ms,
        "decode_tps": round(r.decode_tps, 3) if r.decode_tps is not None else None,
        "decode_tps_sys": round(r.decode_tps_sys, 3) if r.decode_tps_sys is not None else None,
        "sys_decode_active_ms": r.sys_decode_active_ms,
        "sys_decode_tokens": r.sys_decode_tokens,
        "prompt_tokens": r.prompt_tokens,
        "completion_tokens": r.completion_tokens,
        "reasoning_tokens": r.reasoning_tokens,
        "content_tokens": r.content_tokens,
        "error": r.error,
    }
