# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Anthropic /v1/messages SSE parity test suite (Tier-3, live-server).

Plan: .laiath/tasks/04-22-anthropic-sse-test-parity/plan.md §3.2
Checklist: .laiath/tasks/04-22-anthropic-sse-test-parity/checklist.md

Tier-3 owns what Tier-2 mock-engine cannot: real TCP framing, real
headers, real mid-stream disconnect, real CJK UTF-8 over TCP read
boundaries, real TTFT timing on Arc hardware. Module-level
`pytestmark` auto-skips the whole suite if no live server is reachable
(PRD A8 auto-defer). Per-test `skipif(not _has_arc_env())` on
timing-bound rows.

Run via:  /laiath:start-laiath-api  (spawns server first)
Or directly:  LAIATH_API=... python -m pytest test_anthropic_sse.py -v
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import pytest

from anthropic_client import (  # noqa: E402
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    messages_once,
    stream_messages_once,
    wait_for_ready,
)


# --------------------------------------------------------------------------
# Environment probes + module-level gate
# --------------------------------------------------------------------------


def _base_url() -> str:
    return os.environ.get("LAIATH_API", DEFAULT_BASE_URL)


def _model() -> str:
    return os.environ.get("LAIATH_MODEL", DEFAULT_MODEL)


def _health_url() -> str:
    return _base_url().rsplit("/v1", 1)[0].rstrip("/") + "/health"


def _ready_url() -> str:
    return _base_url().rsplit("/v1", 1)[0].rstrip("/") + "/ready"


def _has_live_server() -> bool:
    try:
        with urllib.request.urlopen(_health_url(), timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def _has_arc_env() -> bool:
    return os.environ.get("LAIATH_ARC_PRESENT", "") in ("1", "true", "True")


pytestmark = [
    pytest.mark.skipif(
        not _has_live_server(),
        reason=(
            "No laiath-api server reachable on LAIATH_API; "
            "run via /laiath:start-laiath-api"
        ),
    ),
    pytest.mark.model("server-bound"),
]


# --------------------------------------------------------------------------
# Session-scoped fixtures
# --------------------------------------------------------------------------


@pytest.fixture(scope="session")
def base_url() -> str:
    url = _base_url()
    wait_for_ready(url, timeout_s=60)
    return url


@pytest.fixture(scope="session")
def model() -> str:
    return _model()


# --------------------------------------------------------------------------
# Low-level helpers — raw SSE over http.client so we can inspect headers,
# raw framing, transfer-encoding, and disconnect semantics directly.
# --------------------------------------------------------------------------


def _parse_base(url: str):
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path_prefix = parsed.path.rstrip("/")
    return parsed, host, port, path_prefix


def _raw_post_stream(
    url: str, body: dict[str, Any]
) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    """Open a POST /messages stream; return (conn, response) without
    reading it yet. Caller closes conn explicitly."""
    parsed, host, port, path_prefix = _parse_base(url)
    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(host, port, timeout=60.0)
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "anthropic-version": "2023-06-01",
    }
    conn.request(
        "POST",
        f"{path_prefix}/messages",
        body=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    resp = conn.getresponse()
    return conn, resp


def _iter_raw_frames(resp: http.client.HTTPResponse, max_frames: int = 1024):
    """Yield (frame_bytes, terminator_bytes) tuples. Terminator is \\n\\n
    or \\r\\n\\r\\n depending on what the server emits. Stops after EOF
    or max_frames."""
    buf = b""
    count = 0
    while count < max_frames:
        chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
        if not chunk:
            break
        buf += chunk
        while True:
            idx_nn = buf.find(b"\n\n")
            idx_rnrn = buf.find(b"\r\n\r\n")
            # Pick earliest non-negative terminator
            candidates = [i for i in (idx_nn, idx_rnrn) if i >= 0]
            if not candidates:
                break
            i = min(candidates)
            term = b"\r\n\r\n" if i == idx_rnrn else b"\n\n"
            frame = buf[:i]
            buf = buf[i + len(term):]
            count += 1
            yield frame, term
            if count >= max_frames:
                return
    # Leftover partial frame (if any) is returned as a flag-tuple so
    # §3.1.1 can assert no partial-frame-at-EOF.
    if buf:
        yield buf, b""  # terminator empty = partial


def _parse_frame(frame_bytes: bytes) -> tuple[str | None, dict[str, Any] | None]:
    event_name: str | None = None
    data_parts: list[str] = []
    for line in frame_bytes.split(b"\n"):
        line = line.rstrip(b"\r")
        if line.startswith(b"event: "):
            event_name = line[len(b"event: "):].decode("utf-8").strip()
        elif line.startswith(b"data: "):
            data_parts.append(line[len(b"data: "):].decode("utf-8"))
    if not data_parts:
        return event_name, None
    try:
        data = json.loads("\n".join(data_parts))
    except json.JSONDecodeError:
        return event_name, None
    if event_name is None:
        event_name = data.get("type")
    return event_name, data


def _collect_all(resp: http.client.HTTPResponse) -> list[tuple[str | None, dict[str, Any] | None, bytes, bytes]]:
    """Return list of (event_name, data, raw_frame, terminator)."""
    out = []
    for frame, term in _iter_raw_frames(resp):
        ev, data = _parse_frame(frame)
        out.append((ev, data, frame, term))
    return out


def _simple_user_body(model: str, **extra: Any) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Say hi in one short sentence."}],
        "max_tokens": 32,
        "stream": True,
        "temperature": 0.0,
    }
    body.update(extra)
    return body


# --------------------------------------------------------------------------
# §3.1 Protocol / framing
# --------------------------------------------------------------------------


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('server-only')
def test_sse_3_1_1_frame_terminator_double_newline(base_url, model):
    # §3.1.1 — SSE frames terminate with \n\n (or \r\n\r\n); no partial frame at EOF.
    conn, resp = _raw_post_stream(base_url, _simple_user_body(model))
    try:
        frames = _collect_all(resp)
    finally:
        conn.close()
    assert frames, "no frames received"
    # Every entry must have a non-empty terminator — the iterator returns an
    # empty terminator for a trailing partial frame, which would be a bug.
    for i, (_ev, _data, raw, term) in enumerate(frames):
        assert term in (b"\n\n", b"\r\n\r\n"), (
            f"frame {i} has no terminator (partial frame at EOF): raw={raw!r}"
        )


# --------------------------------------------------------------------------
# §3.7 Proxy / gateway headers
# --------------------------------------------------------------------------


def _stream_response_headers(base_url: str, model: str) -> dict[str, str]:
    conn, resp = _raw_post_stream(base_url, _simple_user_body(model))
    try:
        # Lower-cased header name → value
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        # Drain a frame so the response is actually opened end-to-end.
        _ = resp.read1(4096) if hasattr(resp, "read1") else resp.read(512)
        return hdrs
    finally:
        conn.close()


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['CI', 'Nightly', 'Pre-Checkin'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('server-only')
def test_sse_3_7_1_content_type_is_event_stream(base_url, model):
    # §3.7.1 — Content-Type: text/event-stream
    h = _stream_response_headers(base_url, model)
    ct = h.get("content-type", "")
    assert "text/event-stream" in ct.lower(), f"unexpected content-type: {ct!r}"


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['CI', 'Nightly', 'Pre-Checkin'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('server-only')
def test_sse_3_7_2_no_content_length_on_stream(base_url, model):
    # §3.7.2 — No Content-Length header on streaming response
    h = _stream_response_headers(base_url, model)
    assert "content-length" not in h, (
        f"streaming response must not set Content-Length; got {h.get('content-length')!r}"
    )


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['CI', 'Nightly', 'Pre-Checkin'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('server-only')
def test_sse_3_7_3_cache_control_no_cache(base_url, model):
    # §3.7.3 — Cache-Control: no-cache (R5.d)
    h = _stream_response_headers(base_url, model)
    cc = h.get("cache-control", "")
    assert "no-cache" in cc.lower(), f"missing Cache-Control: no-cache; got {cc!r}"


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['CI', 'Nightly', 'Pre-Checkin'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('server-only')
def test_sse_3_7_4_x_accel_buffering_no(base_url, model):
    # §3.7.4 — X-Accel-Buffering: no (R5.d — nginx buffering disable)
    h = _stream_response_headers(base_url, model)
    xab = h.get("x-accel-buffering", "")
    assert xab.lower() == "no", f"expected X-Accel-Buffering: no; got {xab!r}"


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['CI', 'Nightly', 'Pre-Checkin'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('server-only')
def test_sse_3_7_5_transfer_encoding_chunked(base_url, model):
    # §3.7.5 — chunked framing (implied by no Content-Length + SSE)
    h = _stream_response_headers(base_url, model)
    te = h.get("transfer-encoding", "")
    assert "chunked" in te.lower(), f"expected chunked Transfer-Encoding; got {te!r}"


# --------------------------------------------------------------------------
# §3.2 Streaming data consistency
# --------------------------------------------------------------------------


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['Nightly', 'API'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
def test_sse_3_2c_wire_cjk_no_fffd(base_url, model):
    # §3.2c — CJK prompt; no U+FFFD in any text_delta (UTF-8 boundary safety)
    r = stream_messages_once(
        [{"role": "user", "content": "请用中文简短回答:你好"}],
        model=model,
        base_url=base_url,
        max_tokens=64,
        temperature=0.0,
        request_id="cjk",
    )
    # Scan every text_delta piece in raw_events for U+FFFD.
    for ev in r.raw_events:
        if ev.get("event") == "content_block_delta":
            delta = (ev.get("data") or {}).get("delta") or {}
            piece = delta.get("text") or ""
            assert "\ufffd" not in piece, f"U+FFFD in text_delta: {piece!r}"
    assert "\ufffd" not in r.content, "U+FFFD in assembled content"


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
def test_sse_3_2_6_laiath_metrics_sibling_of_usage_wire(base_url, model):
    # §3.2.6 / §4.3.b — laiath_metrics is top-level SIBLING of usage on message_delta
    r = stream_messages_once(
        [{"role": "user", "content": "Hi"}],
        model=model,
        base_url=base_url,
        max_tokens=8,
        temperature=0.0,
        request_id="sibling",
    )
    found_md_with_metrics = False
    for ev in r.raw_events:
        if ev.get("event") == "message_delta":
            data = ev.get("data") or {}
            usage = data.get("usage")
            lm = data.get("laiath_metrics")
            # laiath_metrics may be absent on non-terminal message_delta;
            # require at least one message_delta to carry it.
            if lm is not None:
                found_md_with_metrics = True
                assert isinstance(usage, dict) or usage is None
                assert "laiath_metrics" not in (usage or {}), (
                    "laiath_metrics must be sibling of usage, not nested"
                )
    assert found_md_with_metrics, "no message_delta carried laiath_metrics"


# --------------------------------------------------------------------------
# §3.3 Timing (Arc-gated per A12 / C-05)
# --------------------------------------------------------------------------


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.skipif(not _has_arc_env(), reason="Requires Arc + GGUF (LAIATH_ARC_PRESENT=1)")
def test_sse_3_3_1_ttft_content_bound(base_url, model):
    """§3.3.1 — TTFT content under liveness bound.

    C-05 four answers:
    1. calibration baseline: captured by a warmup run (reports under .laiath/tasks/04-21-anthropic-api-rebase-bench/reports/).
    2. runner: Arc-gated CI only (LAIATH_ARC_PRESENT=1 + real GGUF).
    3. skip policy: _has_arc_env() — skipped off Arc to avoid false positives.
    4. observed window: liveness floor 5000 ms (p99 × 2 of the calibration
       baseline; not a performance regression bound).
    """
    r = stream_messages_once(
        [{"role": "user", "content": "Say hi."}],
        model=model,
        base_url=base_url,
        max_tokens=16,
        temperature=0.0,
        request_id="ttft_content",
    )
    assert r.ttft_content_ms is not None, "no text_delta observed"
    assert r.ttft_content_ms < 5000.0, f"ttft_content_ms={r.ttft_content_ms}"


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['none'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.skipif(not _has_arc_env(), reason="Requires Arc + GGUF (LAIATH_ARC_PRESENT=1)")
def test_sse_3_3_2_ttft_thinking_split_when_enabled(base_url, model):
    """§3.3.2 — when thinking enabled, ttft_thinking < ttft_content.

    C-05 four answers:
    1. calibration baseline: the thinking-suite warmup run (same reports dir).
    2. runner: Arc-gated CI only.
    3. skip policy: _has_arc_env().
    4. observed window: ordering-only — thinking_delta is always emitted
       before text_delta when thinking is enabled (formerly K-043 §2.3
       ADR-ANTH-2, retired — see issue #1192),
       so ttft_thinking < ttft_content is a structural invariant, not a
       performance bound.
    """
    r = stream_messages_once(
        [{"role": "user", "content": "What is 2+2?"}],
        model=model,
        base_url=base_url,
        thinking={"type": "enabled", "budget_tokens": 2000},
        max_tokens=2048,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        request_id="ttft_split",
    )
    assert r.ttft_thinking_ms is not None, "no thinking_delta observed"
    assert r.ttft_content_ms is not None, "no text_delta observed"
    assert r.ttft_thinking_ms < r.ttft_content_ms, (
        f"expected ttft_thinking ({r.ttft_thinking_ms}) < "
        f"ttft_content ({r.ttft_content_ms})"
    )


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
def test_sse_3_3_3_inter_token_cadence_liveness(base_url, model):
    """§3.3.3 — liveness only: no inter-frame Δ > 60s (C-05 liveness-only).

    C-05 four answers:
    1. calibration baseline: none — liveness bound, not a perf bound.
    2. runner: any host; does not require Arc.
    3. skip policy: none (runs whenever a live server is reachable).
    4. observed window: 60s hard liveness floor; meant to catch hangs, not
       regressions. p50/p99 cadence is not asserted here.
    """
    r = stream_messages_once(
        [{"role": "user", "content": "Hi"}],
        model=model,
        base_url=base_url,
        max_tokens=16,
        temperature=0.0,
        request_id="cadence",
    )
    # raw_events are dicts without receive-timestamps; as a liveness
    # check, assert the whole stream completed in < 60s — same signal.
    assert r.total_ms < 60_000.0, f"stream took {r.total_ms}ms — liveness fail"
    assert r.error is None, f"stream errored: {r.error}"


# --------------------------------------------------------------------------
# §3.4 Exception handling
# --------------------------------------------------------------------------


def _post_expect_error(url: str, body: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
    parsed, host, port, path_prefix = _parse_base(url)
    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(host, port, timeout=30.0)
    try:
        conn.request(
            "POST",
            f"{path_prefix}/messages",
            body=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            },
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw)
        except Exception:
            data = None
        return resp.status, data
    finally:
        conn.close()


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('server-only')
def test_sse_3_4_1_invalid_request_error_envelope(base_url, model):
    # §3.4.1 — 400 invalid_request_error on empty messages[]
    status, data = _post_expect_error(
        base_url,
        {"model": model, "messages": [], "max_tokens": 16},
    )
    assert status == 400, f"expected 400, got {status}: {data!r}"
    assert isinstance(data, dict), f"non-JSON body: {data!r}"
    assert data.get("type") == "error", f"envelope.type != 'error': {data!r}"
    err = data.get("error") or {}
    assert err.get("type") == "invalid_request_error", (
        f"unexpected error.type: {err!r}"
    )
    assert err.get("message"), f"error.message empty: {err!r}"


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
def test_sse_3_4_8a_post_disconnect_liveness(base_url, model):
    # §3.4.8a — client disconnect mid-stream then new request completes.
    conn, resp = _raw_post_stream(base_url, _simple_user_body(model))
    try:
        # Read a couple of frames then drop the socket.
        seen = 0
        for _frame, _term in _iter_raw_frames(resp, max_frames=3):
            seen += 1
            if seen >= 2:
                break
    finally:
        # Forcefully close the underlying socket to simulate abrupt disconnect.
        try:
            if conn.sock is not None:
                conn.sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        conn.close()

    # Wait briefly for the server's cancellation path.
    time.sleep(2.0)

    # Fresh stream must complete within the normal window.
    r = stream_messages_once(
        [{"role": "user", "content": "Say hi."}],
        model=model,
        base_url=base_url,
        max_tokens=8,
        temperature=0.0,
        request_id="post-disconnect",
    )
    assert r.error is None, f"post-disconnect stream failed: {r.error}"
    assert r.stop_reason in ("end_turn", "max_tokens"), (
        f"unexpected stop_reason: {r.stop_reason}"
    )


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('server-only')
def test_sse_3_4_8b_ready_still_200_after_disconnect(base_url, model):
    # §3.4.8b — /ready still 200 after mid-stream disconnect (no zombie).
    conn, resp = _raw_post_stream(base_url, _simple_user_body(model))
    try:
        for _ in _iter_raw_frames(resp, max_frames=2):
            break
    finally:
        try:
            if conn.sock is not None:
                conn.sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        conn.close()
    time.sleep(1.0)
    with urllib.request.urlopen(_ready_url(), timeout=5) as r:
        assert r.status == 200


# --------------------------------------------------------------------------
# §4 Wire-shape / deviation / warning surface
# --------------------------------------------------------------------------


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['none'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
def test_sse_4_3_a_signature_literal_laiath_unsigned(base_url, model):
    # §4.3.a — signature_delta.signature == "laiath-unsigned" (formerly K-043
    # §2.2 note, retired — see issue #1192)
    r = stream_messages_once(
        [{"role": "user", "content": "What is 2+2?"}],
        model=model,
        base_url=base_url,
        thinking={"type": "enabled", "budget_tokens": 2000},
        max_tokens=2048,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        request_id="sig",
    )
    sig_values: list[str] = []
    for ev in r.raw_events:
        if ev.get("event") == "content_block_delta":
            delta = (ev.get("data") or {}).get("delta") or {}
            if delta.get("type") == "signature_delta":
                sig = delta.get("signature")
                if isinstance(sig, str):
                    sig_values.append(sig)
    assert sig_values, "no signature_delta observed on thinking stream"
    for s in sig_values:
        assert s == "laiath-unsigned", f"unexpected signature literal: {s!r}"


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('server-only')
def test_sse_4_3_d_stream_alias_echo(base_url):
    # §4.3.d (stream) — message_start.model echoes client-requested alias
    # (formerly K-043 §5 + ADR-ANTH-4, retired — see issue #1192). Only runs
    # if the configured alias matches
    # the canonical LAIATH alias. Otherwise mark skip (not failure).
    alias = "claude-sonnet-4-6"
    body = {
        "model": alias,
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 4,
        "stream": True,
        "temperature": 0.0,
    }
    # Use anthropic_client's raw stream to introspect message_start.
    r = stream_messages_once(
        [{"role": "user", "content": "Hi"}],
        model=alias,
        base_url=base_url,
        max_tokens=4,
        temperature=0.0,
        request_id="alias-echo",
    )
    if r.error is not None:
        pytest.skip(f"server does not know alias {alias!r}: {r.error}")
    assert r.wire_model == alias, (
        f"expected message_start.model == {alias!r}, got {r.wire_model!r}"
    )
    _ = body  # keep reference for parity with plan text


def _warning_codes_from_stream(r) -> list[str]:
    codes: list[str] = []
    for w in r.warnings or []:
        if isinstance(w, dict) and isinstance(w.get("code"), str):
            codes.append(w["code"])
    return codes


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['none'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
def test_sse_4_1_d_tools_ignored_warning_wire(base_url, model):
    # §4.1.d — tools_ignored warning on message_delta when tools[] present (R5.a)
    r = stream_messages_once(
        [{"role": "user", "content": "Hi"}],
        model=model,
        base_url=base_url,
        max_tokens=8,
        temperature=0.0,
        request_id="tools",
    )
    # stream_messages_once doesn't accept tools; fire raw.
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8,
        "stream": True,
        "temperature": 0.0,
        "tools": [
            {"name": "noop", "description": "noop", "input_schema": {"type": "object"}}
        ],
    }
    conn, resp = _raw_post_stream(base_url, body)
    try:
        frames = _collect_all(resp)
    finally:
        conn.close()
    codes: list[str] = []
    for ev, data, _raw, _term in frames:
        if ev == "message_delta" and isinstance(data, dict):
            lm = data.get("laiath_metrics") or {}
            for w in lm.get("warnings") or []:
                if isinstance(w, dict) and "code" in w:
                    codes.append(w["code"])
    assert "tools_ignored" in codes, f"tools_ignored missing; codes={codes}"
    _ = r


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['none'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
def test_sse_4_1_e_tool_choice_ignored_warning_wire(base_url, model):
    # §4.1.e — tool_choice_ignored warning (R5.a)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8,
        "stream": True,
        "temperature": 0.0,
        "tool_choice": {"type": "auto"},
    }
    conn, resp = _raw_post_stream(base_url, body)
    try:
        frames = _collect_all(resp)
    finally:
        conn.close()
    codes: list[str] = []
    for ev, data, _raw, _term in frames:
        if ev == "message_delta" and isinstance(data, dict):
            lm = data.get("laiath_metrics") or {}
            for w in lm.get("warnings") or []:
                if isinstance(w, dict) and "code" in w:
                    codes.append(w["code"])
    assert "tool_choice_ignored" in codes, f"tool_choice_ignored missing; codes={codes}"


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
def test_sse_4_1_f_cache_control_ignored_warning_wire(base_url, model):
    # §4.1.f — cache_control_ignored warning on content block (R5.b)
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Hi",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            }
        ],
        "max_tokens": 8,
        "stream": True,
        "temperature": 0.0,
    }
    conn, resp = _raw_post_stream(base_url, body)
    try:
        frames = _collect_all(resp)
    finally:
        conn.close()
    codes: list[str] = []
    for ev, data, _raw, _term in frames:
        if ev == "message_delta" and isinstance(data, dict):
            lm = data.get("laiath_metrics") or {}
            for w in lm.get("warnings") or []:
                if isinstance(w, dict) and "code" in w:
                    codes.append(w["code"])
    assert "cache_control_ignored" in codes, (
        f"cache_control_ignored missing; codes={codes}"
    )


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
def test_sse_4_1_g_image_input_ignored_warning_wire(base_url, model):
    # §4.1.g — image_input_ignored warning on image block (R5.c)
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "iVBORw0KGgo=",
                        },
                    },
                    {"type": "text", "text": "Describe."},
                ],
            }
        ],
        "max_tokens": 8,
        "stream": True,
        "temperature": 0.0,
    }
    conn, resp = _raw_post_stream(base_url, body)
    try:
        frames = _collect_all(resp)
    finally:
        conn.close()
    codes: list[str] = []
    for ev, data, _raw, _term in frames:
        if ev == "message_delta" and isinstance(data, dict):
            lm = data.get("laiath_metrics") or {}
            for w in lm.get("warnings") or []:
                if isinstance(w, dict) and "code" in w:
                    codes.append(w["code"])
    assert "image_input_ignored" in codes, (
        f"image_input_ignored missing; codes={codes}"
    )


# --------------------------------------------------------------------------
# xfail strict — D-1..D-4 deferred features
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="formerly K-043 §4.2 D-1, retired (see issue #1192) — tool_use execution deferred — see prd.md D-1",
)
# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('xfail')
@pytest.mark.needs_gpu('inference')
def test_sse_xfail_d1_tools_actual_execution(base_url, model):
    body = {
        "model": model,
        "messages": [
            {"role": "user", "content": "Use the weather tool for Paris."}
        ],
        "max_tokens": 64,
        "stream": True,
        "temperature": 0.0,
        "tools": [
            {
                "name": "get_weather",
                "description": "Get weather for a city",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ],
    }
    conn, resp = _raw_post_stream(base_url, body)
    try:
        frames = _collect_all(resp)
    finally:
        conn.close()
    saw_tool_use = False
    saw_input_json_delta = False
    for ev, data, _raw, _term in frames:
        if ev == "message_delta" and isinstance(data, dict):
            delta = data.get("delta") or {}
            if delta.get("stop_reason") == "tool_use":
                saw_tool_use = True
        if ev == "content_block_delta" and isinstance(data, dict):
            d = data.get("delta") or {}
            if d.get("type") == "input_json_delta":
                saw_input_json_delta = True
    assert saw_tool_use or saw_input_json_delta


@pytest.mark.xfail(
    strict=True,
    reason="formerly K-043 §4.2 D-2, retired (see issue #1192) — cache_control prompt-caching deferred — see prd.md D-2",
)
# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('xfail')
@pytest.mark.needs_gpu('inference')
def test_sse_xfail_d2_cache_control_actual_caching(base_url, model):
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Return 'ok' only.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            }
        ],
        "max_tokens": 8,
        "stream": False,
        "temperature": 0.0,
    }
    # Non-stream; parse full body.
    req = urllib.request.Request(
        url=f"{base_url.rstrip('/')}/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    lm = data.get("laiath_metrics") or {}
    assert "cache_hit" in lm or "prompt_cache_hit" in lm


@pytest.mark.xfail(
    strict=True,
    reason="formerly K-043 §4.2 D-3, retired (see issue #1192) — image/vision support deferred — see prd.md D-3",
)
# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['none'])
@pytest.mark.tier('e2e')
@pytest.mark.status('xfail')
@pytest.mark.needs_gpu('inference')
def test_sse_xfail_d3_image_vision_actual(base_url, model):
    r = messages_once(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "iVBORw0KGgo=",
                        },
                    },
                    {"type": "text", "text": "Describe the image."},
                ],
            }
        ],
        model=model,
        base_url=base_url,
        max_tokens=32,
        temperature=0.0,
        request_id="d3",
    )
    # Image-aware coherent response; today the block is ignored with a
    # warning, so content will not reference the image.
    assert r.error is None
    assert any(
        kw in (r.content or "").lower() for kw in ("pixel", "image", "picture")
    )


@pytest.mark.xfail(
    strict=True,
    reason="formerly K-043 §4.2 D-4, retired (see issue #1192) — stop_sequences actual enforcement deferred — see prd.md D-4",
)
# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('xfail')
@pytest.mark.needs_gpu('inference')
def test_sse_xfail_d4_stop_sequences_actual_enforcement(base_url, model):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Count: one two three four five"}],
        "max_tokens": 64,
        "stream": False,
        "temperature": 0.0,
        "stop_sequences": ["three"],
    }
    req = urllib.request.Request(
        url=f"{base_url.rstrip('/')}/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    assert data.get("stop_reason") == "stop_sequence"
