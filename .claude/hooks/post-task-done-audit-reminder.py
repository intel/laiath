#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Post-Task-Done Audit Reminder — PostToolUse Hook for TaskUpdate

When a task is marked status=completed, injects a reminder instructing the
main agent to launch the `task-done-audit` subagent
(`.claude/agents/task-done-audit.md`; single subagent, not Task Force) to
verify the completion against the PRD + architecture docs
(`docs/architecture/authoritative-architecture.md`).

Trigger: PostToolUse + tool_name=TaskUpdate + tool_input.status=="completed"
Output:  additionalContext string (non-blocking reminder); no output
         (exit 0) on every other path.

Decision tree (`main()`; every non-emitting exit is `sys.exit(0)`):
  `LAIATH_HEADLESS_GOAL=1`                         -> exit (headless bypass)
  stdin not JSON / event != PostToolUse / tool != TaskUpdate -> exit
  tool_input.status != "completed"                 -> exit
  'SKIP_DONE_AUDIT' in tool_input description or subject -> exit
  otherwise                                        -> emit the reminder, with
      the task dir read from the session task pointer (`.laiath/.sessions/<sid>.task`; legacy `.laiath/.current-task` only without a sid) (or "(unknown ...)")

Bypass:  Task description or subject contains 'SKIP_DONE_AUDIT', or headless
         (`LAIATH_HEADLESS_GOAL=1`; check + red-team cover PRD->case
         coverage there)
"""

import json
import os
import sys

if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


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


def read_current_task(repo_root: str) -> str:
    """Read the session task pointer (legacy `.current-task` only without a sid); return task dir path or empty."""
    try:
        hd = os.path.dirname(os.path.abspath(__file__))
        if hd not in sys.path:
            sys.path.insert(0, hd)
        import _task_pointer
        return (_task_pointer.read_current_task(repo_root) or "").strip()
    except Exception:
        return ""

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
    try:
        input_data = json.loads(sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read())
        try:
            import _task_pointer as _tpp
            _tpp.set_payload(input_data)
        except Exception:
            pass
    except json.JSONDecodeError:
        sys.exit(0)

    if input_data.get("hook_event_name") != "PostToolUse":
        sys.exit(0)
    if input_data.get("tool_name") != "TaskUpdate":
        sys.exit(0)

    tool_input = input_data.get("tool_input", {})
    if tool_input.get("status") != "completed":
        sys.exit(0)

    # Bypass marker for trivial tasks (typos, doc-only, etc.)
    desc = tool_input.get("description", "") or ""
    subject = tool_input.get("subject", "") or ""
    if "SKIP_DONE_AUDIT" in desc or "SKIP_DONE_AUDIT" in subject:
        sys.exit(0)

    if done_audit_present(input_data):
        sys.exit(0)

    task_id = tool_input.get("taskId", "?")
    headline = subject or desc[:80] or f"Task #{task_id}"
    reminder = (
        f"post-task-done-audit-reminder: warned (done-audit-missing) - {headline} "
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
