# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared writer for nightly `quality-*.json` capture files.

Each nightly case (perf-sweep label or WL case) emits, alongside its existing
`perf-sweep-*.json` / `WL-*.json` metrics report, a sibling
`quality-<stem>.json` that records every input prompt and its corresponding
model output. The downstream grading stage (external, not part of LAIATH) reads these files, grades
each output with an external LLM, and writes the verdict back into the same
file (the `judge` field per interaction).

This module is the single source of truth for that schema so the capture
producers (`test_perf_sweep.py`, `test_bench_wl.py`) and the judge stay in
sync. Pure stdlib — no internal imports — so it is import-safe everywhere.

Schema (v1):
    {
      "schema_version": 1,
      "kind": "perf-sweep" | "WL",
      "ident": "<sibling report stem>",   # e.g. "perf-sweep-8k", "WL-04-prefix-sharing"
      "model": "<model id>",
      "captured_at": "<UTC ISO8601>Z",
      "interactions": [
        {
          "index": 0,
          "input_messages": [{"role": ..., "content": ...}],
          "output": "<generated text>",
          "finish_reason": "stop" | "length" | "cancelled" | ...,
          "finish_reason_detail": "server_internal_error" | null,  # cancel discriminator
          "error": "<transport/engine error>" | null,
          "tool_calls": [{"id": ..., "function": {"name": ..., "arguments": ...}}] | null,
          "max_tokens": 256,       # configured output-token limit for this gen
          "judge": null            # filled by the downstream grading stage
        }
      ]
    }
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


def make_interaction(
    index: int,
    input_messages: list[dict],
    output: str,
    finish_reason: str | None,
    max_tokens: int | None = None,
    finish_reason_detail: str | None = None,
    error: str | None = None,
    tool_calls: list[dict] | None = None,
) -> dict[str, Any]:
    """Build one interaction record in the canonical shape (judge left unset).

    `max_tokens` is the configured output-token limit for the generation; the
    judge uses it together with `finish_reason` to tell an expected
    limit-induced truncation from a genuine mid-thought cut-off.

    `finish_reason_detail` / `error` are diagnostic discriminators: a
    `finish_reason="cancelled"` carrying `finish_reason_detail="server_internal_error"`
    (with an `error` message) is a real mid-stream engine failure, NOT a benign
    cancel — so a cancelled truncation can be told apart from an engine bug.

    `tool_calls` are the assembled tool/function calls the model emitted. A
    tool-call turn produces empty prose `output` (the answer IS the call), so
    without this the judge would wrongly see it as an empty response; recording
    the calls lets the judge grade a `finish_reason="tool_calls"` turn as the
    valid, non-empty response it is.
    """
    return {
        "index": index,
        "input_messages": [dict(m) for m in input_messages],
        "output": output or "",
        "finish_reason": finish_reason,
        "finish_reason_detail": finish_reason_detail,
        "error": error,
        "tool_calls": tool_calls or None,
        "max_tokens": max_tokens,
        "judge": None,
    }


def write_quality_report(
    report_dir: Path | str,
    *,
    kind: str,
    stem: str,
    model: str,
    interactions: list[dict],
    captured_at: str | None = None,
) -> Path | None:
    """Write `quality-<stem>.json` into `report_dir`.

    `stem` mirrors the sibling metrics report's filename stem (so the quality
    file sorts next to it): `perf-sweep-8k` -> `quality-perf-sweep-8k.json`,
    `WL-04-prefix-sharing` -> `quality-WL-04-prefix-sharing.json`.

    Each entry of `interactions` may be a raw `{input_messages, output,
    finish_reason}` dict (a `judge: null` field is added if missing) or a
    record already built by `make_interaction`. Returns the written path, or
    `None` when `interactions` is empty (nothing to grade -> no file).
    """
    if not interactions:
        return None

    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    normalized: list[dict] = []
    for i, it in enumerate(interactions):
        rec = dict(it)
        rec.setdefault("index", i)
        rec.setdefault("finish_reason", None)
        rec.setdefault("finish_reason_detail", None)
        rec.setdefault("error", None)
        rec.setdefault("tool_calls", None)
        rec.setdefault("output", rec.get("output") or "")
        rec.setdefault("judge", None)
        normalized.append(rec)

    doc = {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "ident": stem,
        "model": model,
        "captured_at": captured_at or (_dt.datetime.utcnow().isoformat() + "Z"),
        "interactions": normalized,
    }

    out_path = report_dir / f"quality-{stem}.json"
    out_path.write_text(
        json.dumps(doc, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return out_path
