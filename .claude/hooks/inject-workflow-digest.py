#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
SessionStart Hook - Inject `.laiath/workflow-digest.md` (one line per workflow
principle) in its own `<workflow-digest>` block.

Sibling of `inject-workflow-context.py`: the digest has its own output budget, so
the size gate of the workflow-context hook can never drop it. Prints for every
task type and with no task; prints nothing for a sidechain (subagent) payload.
Fail-open and never empty: a missing or unreadable file gives a pointer line, and
an over-budget file is cut at a bullet boundary.
Runs under `python -I -S` (stdlib only).
"""

import warnings
warnings.filterwarnings("ignore")

import json
import os
import sys
from pathlib import Path

if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    elif hasattr(sys.stdout, "detach"):
        sys.stdout = _io.TextIOWrapper(sys.stdout.detach(), encoding="utf-8", errors="replace")  # type: ignore[union-attr]

HOOK_DIR = Path(__file__).resolve().parent
if str(HOOK_DIR) not in sys.path:
    sys.path.insert(0, str(HOOK_DIR))

DIGEST_MAX_CHARS = 8500
DIGEST_MAX_BYTES = 9500
POINTER = (
    "Workflow digest missing or unreadable: read .laiath/workflow.md, or run "
    "`python .laiath/scripts/context_load.py more \"<heading>\"`."
)


def _fit(text: str) -> str:
    """Cut `text` at a line boundary so the block stays within both budgets."""
    def ok(s: str) -> bool:
        return len(s) <= DIGEST_MAX_CHARS and len(s.encode("utf-8")) <= DIGEST_MAX_BYTES

    if ok(text):
        return text
    out = ""
    for line in text.split("\n"):
        nxt = f"{out}\n{line}" if out else line
        if not ok(nxt):
            break
        out = nxt
    return out


def _is_sidechain(payload: dict) -> bool:
    try:
        from _sidechain import is_sidechain
        return bool(is_sidechain(payload))
    except ImportError:
        tp = str(payload.get("agent_transcript_path") or payload.get("transcript_path") or "").replace("\\", "/")
        return bool(payload.get("agent_id") or "agent_type" in payload or "/subagents/agent-" in tp)


def main() -> None:
    if os.environ.get("CLAUDE_NON_INTERACTIVE") == "1" or os.environ.get("OPENCODE_NON_INTERACTIVE") == "1":
        sys.exit(0)
    payload: dict = {}
    try:
        try:
            from _sidechain import read_hook_payload
            payload = read_hook_payload()
        except ImportError:
            raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
            payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            payload = {}
    except Exception:
        payload = {}
    if _is_sidechain(payload):
        sys.exit(0)

    project_dir = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
    try:
        text = (project_dir / ".laiath" / "workflow-digest.md").read_text(encoding="utf-8").strip()
    except Exception:
        text = ""
    body = _fit(text) if text else POINTER
    if not body:
        body = POINTER
    result = {
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": f"<workflow-digest>\n{body}\n</workflow-digest>\n\n",
        }
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        sys.exit(0)
