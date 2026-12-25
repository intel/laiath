#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Post-Code Review Reminder — PostToolUse Hook for Write/Edit

After a Write/Edit to a source file (`.rs`, `.cpp`, `.h`, `.cc`) whose path
contains `laiath`, used to inject a reminder to run `/laiath:code-review`; the pass-path
reminder was removed (SID-009 M1-M7), so the hook now emits nothing.

Hook input  (stdin JSON): { "tool_name": "Write"|"Edit", "tool_input": { "file_path": "..." }, "tool_output": "...",
                            "session_id": "...", "agent_id": "..." (present inside a subagent) }
Hook output (stdout JSON): { "hookSpecificOutput": { "hookEventName": "PostToolUse", "additionalContext": "..." } }
                           or prints nothing when there is nothing to say (always exits 0).

Behaviour: reads stdin and prints nothing, always exits 0.
"""

import json
import sys

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    # The pass-path reminder was removed (SID-009 M1-M7); stay silent.
    try:
        json.loads((sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()))
    except Exception:
        pass


if __name__ == "__main__":
    main()
