#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse hook (Write|Edit|MultiEdit|NotebookEdit): keep `harness-gaps.md` written only through its script.

Deny a file-edit tool call whose `tool_input.file_path` has the base name `harness-gaps.md`. The facts of the file
are written only by `gap_record.py` (`add`, `hook`, `scan-denies --write`; a wrong fact is corrected with
`add --corrects HG-<NNN>`), and the Status cell of a row is updated only by `gap_record.py close|block|plan`.
The deny text names these commands. Bash calls are never checked, so `gap_record.py` itself is not blocked.
Fails open (exit 0, call proceeds) on any internal error, visibly and recorded via _hook_errors.
Every deny is recorded as one `hook.deny` telemetry line (_hook_errors.record_deny).
"""

import json
import os
import sys

NAME = "gap-file-write-gate"
TOOLS = ("Write", "Edit", "MultiEdit", "NotebookEdit")
TARGET = "harness-gaps.md"
DENY_TEXT = (
    "gap-file-write-gate: denied (gap-file-direct-edit) — {path} is written only by its script.\n"
    "NEXT: write a fact with `python3 .laiath/scripts/gap_record.py add ...` (or `hook`, or `scan-denies --write`); "
    "to update a row's status run `gap_record.py close HG-<NNN> --evidence ...` or `plan HG-<NNN> --entry E<n>`;\n"
    "`block HG-<NNN> --trigger ... --evidence ... --depends-on <HG-NNN|path|commit|external: condition>` needs --depends-on; "
    "to correct a wrong fact use `add --corrects HG-<NNN>` with the right fact, then run `gap_record.py check`.\n"
    "STOP: if the script cannot express the change, report it as a tool gap; do not edit the file by another tool."
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_deny, repeat_form
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)


def _check(payload: dict) -> None:
    if payload.get("tool_name") not in TOOLS:
        return
    ti = payload.get("tool_input") or {}
    if not isinstance(ti, dict):
        return
    path = ti.get("file_path") or ti.get("notebook_path")
    if not isinstance(path, str) or os.path.basename(path.replace("\\", "/")) != TARGET:
        return
    reason = DENY_TEXT.format(path=TARGET)
    record_deny(NAME, "deny", payload, reason)
    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": repeat_form(NAME, payload, reason),
        },
    }, ensure_ascii=False))


def main() -> None:
    payload = None
    try:
        try:
            raw = (sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer")
                   else sys.stdin.read())
            if not raw.strip():
                sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
            payload = json.loads(raw)
        except Exception as e:
            hook_error(NAME, e, None, "open")
        fault_point(NAME)
        if isinstance(payload, dict):
            _check(payload)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, None, "open")


if __name__ == "__main__":
    main()
    sys.exit(0)
