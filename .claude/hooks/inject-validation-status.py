#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SessionStart hook — re-inject validation-status.json after a compaction.

S-591 enforcement L6, modelled on PR #1519's inject-subtasks-ledger.py. A
`/compact` wipes the conversation's view of the current task's validation
progress, so this hook surfaces a short summary as additionalContext on
resume, reminding the agent which cases are still open and how to run them.

Reads the EXISTING validation-status.json — never rebuilds it. Silent no-op
if there is no active task or no validation-status.json for it; never
blocks session start (exit 0 on any exception).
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

MAX_LINES = 15


def _resolve_task_dir() -> Path | None:
    from common.paths import get_repo_root
    import os as _os, sys as _sys
    _d = _os.path.dirname(_os.path.abspath(__file__))
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
    import _task_pointer as _tp

    repo_root = get_repo_root(PROJECT_DIR)
    task_dir = _tp.current_task_path(repo_root)
    if task_dir is not None and task_dir.is_dir():
        return task_dir
    return None


def _open_case_lines(status: dict) -> list[str]:
    """`<id>: <state>` for every case not both state=fresh and last_outcome=PASS."""
    open_lines: list[str] = []
    for slugs in (status.get("taxonomy") or {}).values():
        for entries in slugs.values():
            for entry in entries:
                if entry.get("state") != "fresh" or entry.get("last_outcome") != "PASS":
                    open_lines.append(f"{entry.get('id')}: {entry.get('state')}")
    for cid in status.get("unclassified_case_ids") or []:
        open_lines.append(f"{cid}: unclassified")
    return open_lines


def _render_summary(task_dir: Path, status: dict) -> str:
    """<=MAX_LINES lines: task dir, testset path, plan.md path, gate_ready,
    only non-fresh-PASS ids with state, the run command."""
    summary = status.get("summary") or {}
    lines = [
        f"S-591 validation status ({task_dir.name}):",
        f"task dir: {task_dir}",
        f"testset: {task_dir / 'validation-testset.yaml'}",
        f"plan.md: {task_dir / 'plan.md'}",
        f"gate_ready: {str(summary.get('gate_ready', False)).lower()}",
    ]
    open_lines = _open_case_lines(status)
    if open_lines:
        lines.append("open cases: " + ", ".join(open_lines))
    lines.append(f"run a case: python .laiath/scripts/validation_status.py run {task_dir} <id> --detach")
    lines.append(f"run the tier0 gate: python .laiath/scripts/validation_status.py run {task_dir} --tier tier0 --detach")
    lines.append(f"wait: python .laiath/scripts/validation_status.py wait {task_dir} (repeat until WAIT-DONE)")
    return "\n".join(lines[:MAX_LINES])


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
            if is_sidechain(_pl):
                return 0
        except ImportError:
            raw = (sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read())
            p = json.loads(raw) if raw.strip() else {}
            tp = str((p.get("transcript_path") if isinstance(p, dict) else "") or "").replace("\\", "/")
            if isinstance(p, dict) and (p.get("agent_id") or "agent_type" in p or "/subagents/agent-" in tp):
                return 0

        task_dir = _resolve_task_dir()
        if task_dir is None:
            return 0

        status_path = task_dir / "validation-status.json"
        if not status_path.is_file():
            return 0

        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return 0

        additional_context = _render_summary(task_dir, status)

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
