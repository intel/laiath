#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SessionStart hook — re-inject the subtask ledger after a context compaction.

The subtask ledger (`.laiath/scripts/subtasks.py`, schema
`laiath.subtasks/v1`) tracks in-flight subtasks across a long session. A
`/compact` wipes the conversation's TodoWrite state from view, so this hook
surfaces the ledger's current summary as additionalContext on resume,
reminding the agent to keep using `subtasks.py` rather than starting a fresh
TodoWrite list.

Bounded to MAX_OPEN_ROWS = 25 and SUBTASKS_LEDGER_MAX_CHARS = 6000 so a large
ledger never crosses the 10,000-character hook output ceiling.

Silent no-op if there is no ledger in use (no active task, or no
subtasks.json for it) — this hook must never block session start.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    elif hasattr(sys.stdout, "detach"):
        sys.stdout = _io.TextIOWrapper(sys.stdout.detach(), encoding="utf-8", errors="replace")  # type: ignore[union-attr]

PROJECT_DIR = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
SCRIPTS_DIR = PROJECT_DIR / ".laiath" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

MAX_OPEN_ROWS = 25
SUBTASKS_LEDGER_MAX_CHARS = 6000


def _resolve_ledger_path():
    from common.paths import get_repo_root
    import os as _os, sys as _sys
    _d = _os.path.dirname(_os.path.abspath(__file__))
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
    import _task_pointer as _tp

    env_path = os.environ.get("LAIATH_SUBTASKS_FILE")
    if env_path:
        return Path(env_path)

    repo_root = get_repo_root(PROJECT_DIR)
    task_dir = _tp.current_task_path(repo_root)
    if task_dir is not None and task_dir.is_dir():
        return task_dir / "subtasks.json"
    return None


def _cap_summary_rows(raw_summary: str) -> str:
    """Cap open item rows at MAX_OPEN_ROWS while preserving header and footers."""
    import re as _re

    lines = raw_summary.splitlines()
    if not lines:
        return raw_summary
    header_lines: list[str] = []
    item_lines: list[str] = []
    footer_lines: list[str] = []
    row_re = _re.compile(r"^\s*(?:\[|- |\* |\S+\s+\[(?:pending|in_progress|blocked|done|skipped)\])")
    for ln in lines:
        stripped = ln.lstrip()
        if stripped.startswith(("ready:", "completed:", "blocked:", "total:")):
            footer_lines.append(ln)
        elif not item_lines and not row_re.match(ln):
            header_lines.append(ln)
        else:
            item_lines.append(ln)
    if len(item_lines) > MAX_OPEN_ROWS:
        omitted = len(item_lines) - MAX_OPEN_ROWS
        item_lines = item_lines[:MAX_OPEN_ROWS] + [
            f"... +{omitted} more open subtasks; run python .laiath/scripts/subtasks.py summary --all"
        ]
    out_lines = header_lines + item_lines + footer_lines
    return "\n".join(out_lines) + ("\n" if raw_summary.endswith("\n") else "")


def _render_summary(path: Path) -> str | None:
    import subtasks as subtasks_module
    import argparse

    data = subtasks_module.load_ledger(path)
    items = data.get("items") or {}
    if not items:
        return None

    args = argparse.Namespace(all=False)

    import io
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        subtasks_module.cmd_summary(path, args)
    raw = buf.getvalue()
    if not raw:
        return None
    return _cap_summary_rows(raw)


def _build_bounded_context(summary: str) -> str:
    prefix = (
        "## Subtask ledger (survived context compaction)\n\n"
        "```\n"
    )
    suffix = "```\n"
    candidate = f"{prefix}{summary}{suffix}"
    if len(candidate) <= SUBTASKS_LEDGER_MAX_CHARS:
        return candidate

    overflow_note = (
        "\n... +more open subtasks; run python .laiath/scripts/subtasks.py summary --all\n"
    )
    budget = SUBTASKS_LEDGER_MAX_CHARS - len(prefix) - len(overflow_note) - len(suffix)
    trimmed = summary[: max(0, budget)]
    last_nl = trimmed.rfind("\n")
    if last_nl > 0:
        trimmed = trimmed[:last_nl]
    return f"{prefix}{trimmed}{overflow_note}{suffix}"


SUBAGENT_RECOVERY_HINT = (
    "If you are a subagent working on a delegated ledger item, run "
    "`python .laiath/scripts/subtasks.py show <parent-id> --tree` to recover your full spec."
)


def main() -> int:
    try:
        hook_dir = str(Path(__file__).resolve().parent)
        if hook_dir not in sys.path:
            sys.path.insert(0, hook_dir)
        try:
            from _sidechain import is_sidechain, read_hook_payload
            _pl = read_hook_payload()
            import _task_pointer as _tpp
            _tpp.set_payload(_pl)
            sidechain = is_sidechain(_pl)
        except ImportError:
            raw = (sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read())
            p = json.loads(raw) if raw.strip() else {}
            tp = str((p.get("transcript_path") if isinstance(p, dict) else "") or "").replace("\\", "/")
            sidechain = isinstance(p, dict) and bool(p.get("agent_id") or "agent_type" in p or "/subagents/agent-" in tp)

        path = _resolve_ledger_path()
        if path is None or not path.is_file():
            return 0

        text = path.read_text(encoding="utf-8")
        if not text.strip():
            return 0

        try:
            json.loads(text)
        except json.JSONDecodeError:
            return 0

        if sidechain:
            output = {
                "hookSpecificOutput": {
                    "hookEventName": "SessionStart",
                    "additionalContext": SUBAGENT_RECOVERY_HINT,
                },
            }
            print(json.dumps(output, ensure_ascii=False))
            return 0

        summary = _render_summary(path)
        if not summary:
            return 0

        additional_context = _build_bounded_context(summary)

        output = {
            "hookSpecificOutput": {
                "hookEventName": "SessionStart",
                "additionalContext": additional_context,
            },
        }
        print(json.dumps(output, ensure_ascii=False))
        return 0
    except Exception:
        return 0


if __name__ == "__main__":
    sys.exit(main())
