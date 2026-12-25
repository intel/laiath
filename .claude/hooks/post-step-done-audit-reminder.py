#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Post-Step-Done Audit Reminder — PostToolUse Hook for TodoWrite

Fires when the main agent marks a TodoWrite item as completed (any
transition non-completed -> completed). Compares the new todos list to
the prior state persisted at <session tmp dir>/step-audit-state.json (per session; legacy
.laiath/.step-audit-state.json is read only when that is absent) (keyed by
(content, activeForm)); for each newly-completed item, injects a reminder
to run the `task-done-audit` subagent (`.claude/agents/task-done-audit.md`)
at step-granularity.

Companion to post-task-done-audit-reminder.py (task-level audit on
TaskUpdate). Both use the same single-subagent pattern — NOT Agent Teams.

Trigger: PostToolUse + tool_name=TodoWrite
Output:  additionalContext string listing newly-completed items and the
         current task dir (from the session task pointer; legacy `.laiath/.current-task` only without a sid); no output
         (exit 0) when nothing newly completed.

Decision tree (`main()`; every non-emitting exit is `sys.exit(0)`):
  `LAIATH_HEADLESS_GOAL=1`                         -> exit (headless bypass)
  env SKIP_STEP_AUDIT in (1, true, True)           -> exit (global bypass; state NOT updated)
  stdin not JSON / event != PostToolUse / tool != TodoWrite / todos not a list -> exit
  diff new todos vs prior state; items whose content or activeForm contain
      'SKIP_STEP_AUDIT' are ignored
  persist new todos as the prior state (always, once past the checks above)
  no newly-completed items                         -> exit
  otherwise                                        -> emit the reminder

Bypass per-item: add 'SKIP_STEP_AUDIT' anywhere in the item's content or
activeForm (use for trivial steps like typo fixes).
Bypass globally for this session: set env SKIP_STEP_AUDIT=1 before
launching Claude Code.
Bypass when headless (`LAIATH_HEADLESS_GOAL=1`; check + red-team cover PRD->case
coverage there).
"""

import json
import os
import sys
from datetime import datetime

if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


LEGACY_STATE_FILE = ".laiath/.step-audit-state.json"   # read only when the per-session file is absent; never written
STATE_NAME = "step-audit-state.json"


def find_repo_root(start: str) -> str:
    p = os.path.normpath(os.path.abspath(start))
    for _ in range(20):
        if os.path.exists(os.path.join(p, ".git")):  # file in a git worktree
            return p
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return os.path.normpath(os.path.abspath(start))


def _state_path(repo_root: str, payload: dict):
    """`<session_dir>/step-audit-state.json` (per session; no sid -> the `p<ppid>` key), or None when the layout module is unusable."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import _tmp_layout
        return os.path.join(str(_tmp_layout.session_dir(repo_root, payload)), STATE_NAME)
    except Exception:
        return None


def load_prior_state(repo_root: str, payload: dict = None) -> dict:
    path = _state_path(repo_root, payload or {})
    if path is None or not os.path.exists(path):
        path = os.path.join(repo_root, LEGACY_STATE_FILE)
    if not os.path.exists(path):
        return {"todos": []}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"todos": []}


def save_state(repo_root: str, todos: list, payload: dict = None) -> None:
    path = _state_path(repo_root, payload or {})
    if path is None:
        return
    tmp = path + f".{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(
                {"todos": todos, "last_updated": datetime.now().isoformat()},
                f, indent=2, ensure_ascii=False,
            )
        os.replace(tmp, path)
    except Exception:
        pass

_AUDIT_PATTERNS = (
    r'"subagent_type"\s*:\s*"task-done-audit"',
    r"subagent_type\s*=\s*[\"']task-done-audit[\"']",
)


def done_audit_present(input_data: dict) -> bool:
    """True when the recent transcript tail holds a `task-done-audit` invocation."""
    import re
    path = input_data.get("transcript_path") or ""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 400000))
            tail = f.read().decode("utf-8", errors="replace")
    except Exception:
        return False
    return any(re.search(p, tail) for p in _AUDIT_PATTERNS)


def main():
    if os.environ.get("LAIATH_HEADLESS_GOAL") == "1":
        sys.exit(0)
    # Global bypass
    if os.environ.get("SKIP_STEP_AUDIT", "") in ("1", "true", "True"):
        sys.exit(0)

    try:
        input_data = json.loads(sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read())
    except json.JSONDecodeError:
        sys.exit(0)

    if input_data.get("hook_event_name") != "PostToolUse":
        sys.exit(0)
    if input_data.get("tool_name") != "TodoWrite":
        sys.exit(0)

    tool_input = input_data.get("tool_input", {})
    new_todos = tool_input.get("todos", []) or []
    if not isinstance(new_todos, list):
        sys.exit(0)

    cwd = input_data.get("cwd", os.getcwd())
    repo_root = find_repo_root(cwd)

    # Diff against prior state: find items that transitioned
    # {pending, in_progress} -> completed. Key by (content, activeForm).
    prior = load_prior_state(repo_root, input_data).get("todos", [])
    prior_status = {
        (t.get("content", ""), t.get("activeForm", "")): t.get("status", "pending")
        for t in prior if isinstance(t, dict)
    }

    newly_completed = []
    for item in new_todos:
        if not isinstance(item, dict):
            continue
        status = item.get("status", "")
        content = item.get("content", "") or ""
        active = item.get("activeForm", "") or ""
        if status != "completed":
            continue
        if "SKIP_STEP_AUDIT" in content or "SKIP_STEP_AUDIT" in active:
            continue
        prev = prior_status.get((content, active), "pending")
        if prev != "completed":
            newly_completed.append(content or active or "(untitled step)")

    # Persist the new state no matter what (so next diff is correct)
    save_state(repo_root, new_todos, input_data)

    if not newly_completed:
        sys.exit(0)

    if done_audit_present(input_data):
        sys.exit(0)

    items = "; ".join(newly_completed[:3])
    reminder = (
        f"post-step-done-audit-reminder: warned (done-audit-missing) - {items} "
        "completed without a done-audit. "
        "NEXT: dispatch task-done-audit on it."
    )

    output = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": reminder,
        }
    }
    print(json.dumps(output, ensure_ascii=False))
    sys.exit(0)


if __name__ == "__main__":
    main()
