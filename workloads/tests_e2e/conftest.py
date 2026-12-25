# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures for LAIATH E2E tool-call test suite.

Server URL defaults to http://127.0.0.1:8080/v1.  Override via:
  - env: LAIATH_API=http://host:port/v1
  - CLI: pytest --base-url http://host:port/v1
A non-loopback host must use https:// (plaintext http:// is refused at
collection time).  For a private/self-signed server certificate pass the cert
(or its CA) as the trust anchor, never disable verification:
  - env: LAIATH_CA_BUNDLE=/path/ca.pem
  - CLI: pytest --base-url https://host:port/v1 --ca-bundle /path/ca.pem
"""
from __future__ import annotations

import json
import os
import re
import sys
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Generator, Iterable

import pytest

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DEFAULT_BASE_URL = os.environ.get("LAIATH_API", "http://127.0.0.1:8080/v1")
DEFAULT_MODEL = os.environ.get("LAIATH_MODEL", "auto")
API_KEY = os.environ.get("LAIATH_API_KEY", "not-used")

# Per-case request-log markers (--request-log integration)
_REQUEST_LOG_PATH = os.environ.get("LAIATH_REQUEST_LOG", "")


@pytest.fixture(autouse=True)
def _request_log_case_markers(request):
    """Write case_start/case_end markers to request_events.jsonl for per-case dashboard generation."""
    if not _REQUEST_LOG_PATH or not os.path.exists(_REQUEST_LOG_PATH):
        yield
        return
    case_name = request.node.nodeid.split("::")[-1]
    marker = json.dumps({"ts": time.time(), "type": "case_start", "case": case_name})
    with open(_REQUEST_LOG_PATH, "a") as f:
        f.write(marker + "\n")
    yield
    marker = json.dumps({"ts": time.time(), "type": "case_end", "case": case_name})
    with open(_REQUEST_LOG_PATH, "a") as f:
        f.write(marker + "\n")


def pytest_addoption(parser):
    parser.addoption(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="LAIATH server base URL (default: %(default)s)",
    )
    parser.addoption(
        "--ca-bundle",
        default=os.environ.get("LAIATH_CA_BUNDLE", ""),
        help="PEM CA bundle added to the system trust store for https:// base URLs "
        "(env LAIATH_CA_BUNDLE); certificate verification is always on",
    )
    parser.addoption(
        "--model",
        default=DEFAULT_MODEL,
        help="Model name to use (default: %(default)s)",
    )


# ---------------------------------------------------------------------------
# Marker schema registration + validation (Phase A, plan §9 A1+A5)
# ---------------------------------------------------------------------------

_MARKER_SCHEMA_CACHE: dict[str, Any] | None = None


def _load_marker_schema() -> dict[str, Any]:
    global _MARKER_SCHEMA_CACHE
    if _MARKER_SCHEMA_CACHE is not None:
        return _MARKER_SCHEMA_CACHE
    # workloads/test_markers.yaml relative to repo root
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.normpath(os.path.join(here, "..", ".."))
    path = os.path.join(repo, "workloads", "test_markers.yaml")
    try:
        import yaml  # type: ignore
    except Exception:
        # PyYAML missing -> fall back to the minimal hand-written parser
        # below. We only need 'markers: {key: {required, type, values}}'.
        yaml = None  # type: ignore
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    if yaml is not None:
        data = yaml.safe_load(raw) or {}
    else:
        data = _mini_yaml_parse(raw)
    _MARKER_SCHEMA_CACHE = data
    return data


def _mini_yaml_parse(text: str) -> dict[str, Any]:
    """Tiny YAML subset parser sufficient for the marker vocabulary YAML.

    Handles top-level keys, nested mappings, scalar/bool, inline `[a, b]`
    sequences, AND block-style `- item` lists (multi-line `values:`).
    Intentionally minimal -- only used when PyYAML is absent.
    """
    # Two-pass: first pass strips comments + blank lines and yields
    # (indent, body) tuples; second pass walks the indent tree.
    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        stripped = raw_line.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        lines.append((indent, stripped.lstrip(" ")))

    out: dict[str, Any] = {}
    # Stack entries: (indent, container, kind) where kind in {"map","list"}.
    stack: list[tuple[int, Any, str]] = [(-1, out, "map")]
    # `pending_key` tracks the key on the parent map whose value type
    # (mapping vs list) is decided by the first child line.
    pending: tuple[int, str, dict[str, Any]] | None = None

    for indent, body in lines:
        # Pop frames whose indent is strictly greater than the current line's
        # indent (siblings keep their frame). Root frame (-1) always stays.
        while len(stack) > 1 and stack[-1][0] > indent:
            stack.pop()
        # If a pending key from a parent was awaiting type-resolution and
        # the popped frame includes that depth, it's already resolved or
        # never received a child; leave it alone.
        parent_indent, parent, parent_kind = stack[-1]

        if body.startswith("- "):
            item = body[2:].strip()
            if item.startswith('"') and item.endswith('"'):
                item = item[1:-1]
            # Promote pending key on parent to a list if not yet decided.
            if pending and pending[0] < indent:
                pl_indent, pl_key, pl_parent = pending
                if not isinstance(pl_parent.get(pl_key), list):
                    pl_parent[pl_key] = []
                pl_parent[pl_key].append(item)
                # Push the list onto the stack so subsequent items at this
                # indent attach to it.
                stack.append((indent, pl_parent[pl_key], "list"))
                pending = None
            elif parent_kind == "list":
                parent.append(item)
            continue

        if ":" not in body:
            continue
        key, _, value = body.partition(":")
        key = key.strip()
        value = value.strip()

        # Resolve any prior pending key as a mapping (since we are about to
        # write a child key into it).
        if pending and pending[0] < indent:
            pl_indent, pl_key, pl_parent = pending
            if not isinstance(pl_parent.get(pl_key), dict):
                pl_parent[pl_key] = {}
            stack.append((indent, pl_parent[pl_key], "map"))
            parent_indent, parent, parent_kind = stack[-1]
            pending = None
        elif parent_kind == "list":
            # Cannot write a key into a list; pop back to the enclosing map.
            stack.pop()
            parent_indent, parent, parent_kind = stack[-1]

        if not value:
            # Type is undecided until we see the first child line.
            # Reserve a slot under the key (default to dict; will swap to
            # list if next line begins with `- `).
            parent[key] = {}
            pending = (indent, key, parent)
        elif value.startswith("[") and value.endswith("]"):
            items = [v.strip() for v in value[1:-1].split(",") if v.strip()]
            parent[key] = items
        else:
            if value in ("true", "True"):
                parent[key] = True
            elif value in ("false", "False"):
                parent[key] = False
            else:
                parent[key] = value
    return out


_LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")


def check_base_url(base_url: str) -> None:
    """Refuse a non-loopback plaintext base URL."""
    p = urllib.parse.urlparse(base_url)
    if p.scheme == "https":
        return
    if p.scheme == "http" and (p.hostname or "") in _LOOPBACK_HOSTS:
        return
    raise pytest.UsageError(
        f"refusing --base-url {base_url!r}: a non-loopback host needs https:// "
        "(use https:// and --ca-bundle)"
    )


def ssl_context_for(base_url: str, ca_bundle: str | None = None):
    """None for loopback http; else a verifying context (never CERT_NONE)."""
    if urllib.parse.urlparse(base_url).scheme != "https":
        return None
    ctx = ssl.create_default_context()
    if ca_bundle:
        if not os.path.isfile(ca_bundle):
            raise pytest.UsageError(f"--ca-bundle file not found: {ca_bundle}")
        ctx.load_verify_locations(cafile=ca_bundle)
    return ctx


def pytest_configure(config):
    check_base_url(config.getoption("--base-url"))
    ca = config.getoption("--ca-bundle")
    if ca:
        if not os.path.isfile(ca):
            raise pytest.UsageError(f"--ca-bundle file not found: {ca}")
        # the raw-http helpers (and the sibling client modules) read this env
        os.environ["LAIATH_CA_BUNDLE"] = ca
    schema = _load_marker_schema()
    config._laiath_marker_schema = schema  # type: ignore[attr-defined]
    for key, spec in (schema.get("markers") or {}).items():
        config.addinivalue_line(
            "markers",
            f"{key}(value): LAIATH test metadata key '{key}' (see workloads/test_markers.yaml)",
        )


def _validate_marker(spec: dict[str, Any], key: str, args: tuple, kwargs: dict) -> list[str]:
    errs: list[str] = []
    typ = spec.get("type", "free-text")
    values_enum = spec.get("values") or []
    payload = list(args) + list(kwargs.values())
    if not payload:
        if spec.get("required"):
            errs.append(f"marker {key!r} requires a value")
        return errs
    val = payload[0]
    if typ == "enum":
        if val not in values_enum:
            errs.append(
                f"marker {key}={val!r} not in test_markers.yaml enum {values_enum}"
            )
    elif typ == "enum-list":
        items = val if isinstance(val, (list, tuple)) else [val]
        for item in items:
            # 'enum-list' also allows strings using ';' as separator
            # (the on-disk CSV form).
            sub = item.split(";") if isinstance(item, str) and ";" in item else [item]
            for s in sub:
                if s not in values_enum:
                    errs.append(
                        f"marker {key} value {s!r} not in test_markers.yaml enum {values_enum}"
                    )
    elif typ == "bool":
        if not isinstance(val, bool):
            errs.append(f"marker {key}={val!r} must be bool")
    # free-text: anything goes
    return errs


def pytest_collection_modifyitems(config, items):
    if os.environ.get("LAIATH_SKIP_MARKER_VALIDATION") in ("1", "true", "True"):
        return
    schema = getattr(config, "_laiath_marker_schema", None) or _load_marker_schema()
    spec_map = schema.get("markers") or {}
    required = [k for k, v in spec_map.items() if v.get("required")]
    errors: list[str] = []
    for item in items:
        # Only apply to tests in this directory tree (skip external
        # collection from rootdir if any).
        if "tests_e2e" not in str(getattr(item, "path", "")):
            continue
        present: dict[str, Any] = {}
        for marker in item.iter_markers():
            if marker.name not in spec_map:
                # Only flag unknown LAIATH-domain markers; skip pytest-builtin
                # markers like 'parametrize', 'skip', 'skipif', 'xfail',
                # 'usefixtures', 'asyncio', 'filterwarnings', 'e2e'.
                if marker.name in {
                    "parametrize",
                    "skip",
                    "skipif",
                    "xfail",
                    "usefixtures",
                    "asyncio",
                    "filterwarnings",
                    "tryfirst",
                    "trylast",
                    "e2e",
                }:
                    continue
                errors.append(
                    f"{item.nodeid}: unknown marker key {marker.name!r} not in test_markers.yaml"
                )
                continue
            spec = spec_map[marker.name]
            errs = _validate_marker(spec, marker.name, marker.args, marker.kwargs)
            for e in errs:
                errors.append(f"{item.nodeid}: {e}")
            present[marker.name] = True
        for k in required:
            if k not in present:
                errors.append(
                    f"{item.nodeid}: missing required marker {k!r} (see workloads/test_markers.yaml)"
                )
    if errors:
        msg = "LAIATH marker validation failed:\n  " + "\n  ".join(errors)
        raise pytest.UsageError(msg)


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit",
                },
            },
            "required": ["city"],
        },
    },
}

CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "Evaluate a mathematical expression.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Math expression to evaluate"},
            },
            "required": ["expression"],
        },
    },
}

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for information.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
            },
            "required": ["query"],
        },
    },
}


# ---------------------------------------------------------------------------
# HTTP helpers (raw, bypasses openai SDK to preserve laiath_metrics)
# ---------------------------------------------------------------------------

@dataclass
class ToolCallResult:
    id: str
    name: str
    arguments: str
    arguments_parsed: dict[str, Any] | None = None
    index: int = 0


@dataclass
class ChatResponse:
    raw: dict[str, Any]
    content: str = ""
    reasoning_content: str | None = None
    tool_calls: list[ToolCallResult] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    laiath_metrics: dict[str, Any] | None = None


@dataclass
class StreamChunk:
    raw: dict[str, Any]
    delta_content: str | None = None
    delta_reasoning: str | None = None
    delta_role: str | None = None
    delta_tool_calls: list[dict[str, Any]] | None = None
    finish_reason: str | None = None


@dataclass
class StreamResponse:
    chunks: list[StreamChunk] = field(default_factory=list)
    assembled_content: str = ""
    assembled_reasoning: str = ""
    assembled_tool_calls: list[ToolCallResult] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    laiath_metrics: dict[str, Any] | None = None

    @property
    def tool_call_chunks(self) -> list[StreamChunk]:
        return [c for c in self.chunks if c.delta_tool_calls]


def _post_json(url: str, body: dict, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(
        url=url,
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
        method="POST",
    )
    ctx = ssl_context_for(url, os.environ.get("LAIATH_CA_BUNDLE") or None)
    handlers = [urllib.request.ProxyHandler({})]
    if ctx is not None:
        handlers.append(urllib.request.HTTPSHandler(context=ctx))
    with urllib.request.build_opener(*handlers).open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _stream_sse(url: str, body: dict, timeout: float = 120.0) -> Iterable[dict]:
    import http.client

    parsed = urllib.parse.urlparse(url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    req_body = json.dumps(body)
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Authorization": f"Bearer {API_KEY}",
    }
    ctx = ssl_context_for(url, os.environ.get("LAIATH_CA_BUNDLE") or None)
    conn_kw = {"context": ctx} if ctx is not None else {}
    conn = conn_cls(host, port, timeout=timeout, **conn_kw)
    try:
        conn.request("POST", parsed.path, body=req_body, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            payload = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status}: {payload[:300]}")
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


class LaiathClient:
    """Thin client for LAIATH OpenAI-compatible API."""

    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def chat(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        tool_choice: Any = None,
        thinking: Any = None,
        response_format: Any = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> ChatResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        body["thinking"] = thinking if thinking is not None else False
        if response_format is not None:
            body["response_format"] = response_format

        raw = _post_json(self.chat_url, body)
        resp = ChatResponse(raw=raw)
        resp.usage = raw.get("usage")
        resp.laiath_metrics = raw.get("laiath_metrics")

        choices = raw.get("choices", [])
        if choices:
            c = choices[0]
            msg = c.get("message", {})
            resp.content = msg.get("content", "")
            resp.reasoning_content = msg.get("reasoning_content")
            resp.finish_reason = c.get("finish_reason")
            for tc in msg.get("tool_calls", []):
                args_str = tc["function"]["arguments"]
                try:
                    parsed = json.loads(args_str)
                except (json.JSONDecodeError, TypeError):
                    parsed = None
                resp.tool_calls.append(ToolCallResult(
                    id=tc["id"],
                    name=tc["function"]["name"],
                    arguments=args_str,
                    arguments_parsed=parsed,
                    index=tc.get("index", 0),
                ))
        return resp

    def chat_stream(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        tool_choice: Any = None,
        thinking: Any = None,
        response_format: Any = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> StreamResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        body["thinking"] = thinking if thinking is not None else False
        if response_format is not None:
            body["response_format"] = response_format

        result = StreamResponse()
        tc_accumulators: dict[int, ToolCallResult] = {}

        for raw_chunk in _stream_sse(self.chat_url, body):
            sc = StreamChunk(raw=raw_chunk)
            choices = raw_chunk.get("choices", [])
            if choices:
                delta = choices[0].get("delta", {})
                sc.delta_content = delta.get("content")
                sc.delta_reasoning = delta.get("reasoning_content")
                sc.delta_role = delta.get("role")
                sc.delta_tool_calls = delta.get("tool_calls")
                sc.finish_reason = choices[0].get("finish_reason")

                if sc.delta_content:
                    result.assembled_content += sc.delta_content
                if sc.delta_reasoning:
                    result.assembled_reasoning += sc.delta_reasoning
                if sc.finish_reason:
                    result.finish_reason = sc.finish_reason

                if sc.delta_tool_calls:
                    for tcd in sc.delta_tool_calls:
                        idx = tcd["index"]
                        if idx not in tc_accumulators:
                            tc_accumulators[idx] = ToolCallResult(
                                id=tcd.get("id", ""),
                                name="",
                                arguments="",
                                index=idx,
                            )
                        acc = tc_accumulators[idx]
                        if tcd.get("id"):
                            acc.id = tcd["id"]
                        func = tcd.get("function", {})
                        if func.get("name"):
                            acc.name = func["name"]
                        if func.get("arguments") is not None:
                            acc.arguments += func["arguments"]

            if raw_chunk.get("usage"):
                result.usage = raw_chunk["usage"]
            if raw_chunk.get("laiath_metrics"):
                result.laiath_metrics = raw_chunk["laiath_metrics"]

            result.chunks.append(sc)

        for idx in sorted(tc_accumulators):
            acc = tc_accumulators[idx]
            try:
                acc.arguments_parsed = json.loads(acc.arguments)
            except (json.JSONDecodeError, TypeError):
                acc.arguments_parsed = None
            result.assembled_tool_calls.append(acc)

        return result


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _server_alive(base_url: str) -> bool:
    try:
        ctx = ssl_context_for(base_url, os.environ.get("LAIATH_CA_BUNDLE") or None)
        models_url = base_url.rstrip("/") + "/models"
        req = urllib.request.Request(models_url)
        handlers = [urllib.request.ProxyHandler({})]
        if ctx is not None:
            handlers.append(urllib.request.HTTPSHandler(context=ctx))
        with urllib.request.build_opener(*handlers).open(req, timeout=5) as resp:
            return resp.status == 200
    except Exception:
        return False


@pytest.fixture(scope="session")
def base_url(request) -> str:
    return request.config.getoption("--base-url")


@pytest.fixture(scope="session")
def model_name(request) -> str:
    return request.config.getoption("--model")


@pytest.fixture(scope="session")
def server_check(base_url) -> None:
    if not _server_alive(base_url):
        pytest.skip(f"LAIATH server not reachable at {base_url}")


@pytest.fixture(scope="session")
def client(base_url, model_name, server_check) -> LaiathClient:
    return LaiathClient(base_url, model_name)


@pytest.fixture
def weather_tools() -> list[dict]:
    return [WEATHER_TOOL]


@pytest.fixture
def multi_tools() -> list[dict]:
    return [WEATHER_TOOL, CALCULATOR_TOOL, SEARCH_TOOL]
