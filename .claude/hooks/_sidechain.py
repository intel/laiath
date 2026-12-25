#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared sidechain (subagent) payload detector for SessionStart and PreToolUse hooks.

Claude Code fires `SessionStart` (`source: "compact"`) inside auto-compacted
subagents without `agent_id` or `agent_type` in the JSON payload — only
`transcript_path` (`.../subagents/agent-<aid>.jsonl`) and sibling metadata
`agent-<aid>.meta.json` (`{"agentType": "<type>"}`).
Conversely, a main session started with `claude --agent <type>` carries
`agent_type` without `agent_id` or a subagent transcript path, so `agent_type`
alone is NOT a sidechain/subagent payload.
Runs under `python -I -S` (stdlib only).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

_SUBAGENT_TRANSCRIPT_RE = re.compile(r"(?:^|/)subagents/agent-([A-Za-z0-9_-]+)\.jsonl$")


def read_hook_payload() -> dict:
    """Read and parse hook stdin JSON once; return {} on empty, tty, or malformed stdin."""
    try:
        if hasattr(sys.stdin, "isatty") and sys.stdin.isatty():
            return {}
        if hasattr(sys.stdin, "buffer"):
            raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
        else:
            raw = sys.stdin.read()
        if not raw.strip():
            return {}
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _subagent_transcript_match(payload: dict) -> tuple[str | None, re.Match[str] | None]:
    raw_tp = payload.get("agent_transcript_path") or payload.get("transcript_path")
    tpath = raw_tp if isinstance(raw_tp, str) and raw_tp.strip() else None
    m = _SUBAGENT_TRANSCRIPT_RE.search(tpath.replace("\\", "/")) if tpath else None
    return tpath, m


def is_subagent_payload(payload: dict | None) -> bool:
    """True iff `payload` carries `agent_id` or a subagent transcript path; `agent_type` alone is main."""
    if not isinstance(payload, dict):
        return False
    raw_aid = payload.get("agent_id")
    if isinstance(raw_aid, str) and raw_aid.strip():
        return True
    _, m = _subagent_transcript_match(payload)
    return m is not None


def resolve_sidechain(payload: dict | None) -> tuple[bool, str | None, str | None, str | None]:
    """Return `(is_sidechain, agent_id, agent_type, transcript_path)`."""
    if not isinstance(payload, dict):
        return (False, None, None, None)
    raw_aid = payload.get("agent_id")
    aid = raw_aid.strip() if isinstance(raw_aid, str) and raw_aid.strip() else None
    raw_atype = payload.get("agent_type")
    atype = raw_atype.strip() if isinstance(raw_atype, str) and raw_atype.strip() else None

    tpath, m = _subagent_transcript_match(payload)
    if m and not aid:
        aid = m.group(1)

    is_sub = is_subagent_payload(payload)
    if is_sub and not atype and tpath:
        candidates = [Path(re.sub(r"\.jsonl$", ".meta.json", tpath)), Path(tpath + ".meta.json")]
        for mp in candidates:
            try:
                if mp.is_file():
                    meta = json.loads(mp.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(meta, dict):
                        mt = meta.get("agentType") or meta.get("agent_type")
                        if isinstance(mt, str) and mt.strip():
                            atype = mt.strip()
                            break
            except Exception:
                continue
    return (is_sub, aid, atype, tpath if is_sub else None)


def is_sidechain(payload: dict | None) -> bool:
    """True when hook stdin payload originates from a subagent sidechain."""
    return resolve_sidechain(payload)[0]
