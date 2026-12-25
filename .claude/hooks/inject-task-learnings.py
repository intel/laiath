#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SessionStart hook: surface `<task>/learnings.md` of the current task.

Advisory only, no gate. Registered under SessionStart startup, resume and
compact. Reads `<current task>/learnings.md` (this session's task pointer `.laiath/.sessions/<sid>.task`)
and injects it as additionalContext, capped at 8500 characters and 9500 UTF-8
bytes (own budget; sibling of the other SessionStart injectors). When the file is
longer, the text is cut at a line boundary and a pointer line names the file so
the agent reads it in full.

Silent (exit 0, no output) when there is no current task, no file, an empty
file, a read error or any other error: this hook must never block session start.

Subagents (sidechain payloads) get nothing: the learnings are main-session
conduct material, and the ledger hook gives a sidechain only a recovery hint,
not its content.

Startup note: session-start.py deletes only THIS session's own pointer file on `startup` and
`clear` (never the shared legacy file or another session's pointer) unless LAIATH_HEADLESS_GOAL=1, so on a plain startup this hook usually
sees no task and stays silent; resume, compact and headless startup see it.
"""

from __future__ import annotations

import json
import os
import sys

MAX_CHARS = 8500
MAX_BYTES = 9500
LEARNINGS_NAME = "learnings.md"


def _trim(text: str, pointer: str) -> str:
    """Cut `text` at a line boundary so text + pointer fits both caps."""
    def fits(s: str) -> bool:
        return len(s) <= MAX_CHARS and len(s.encode("utf-8")) <= MAX_BYTES

    if fits(text):
        return text
    keep = text
    while keep:
        cut = keep.rfind("\n")
        keep = keep[:cut] if cut > 0 else keep[: len(keep) // 2]
        cand = keep + "\n" + pointer
        if fits(cand):
            return cand
    return pointer


def main() -> int:
    try:
        hook_dir = os.path.dirname(os.path.abspath(__file__))
        if hook_dir not in sys.path:
            sys.path.insert(0, hook_dir)
        from _sidechain import is_sidechain, read_hook_payload

        _payload = read_hook_payload()
        if is_sidechain(_payload):
            return 0

        import _task_pointer
        project = os.path.abspath(os.environ.get("CLAUDE_PROJECT_DIR", "."))
        rel = _task_pointer.read_current_task(project, _payload) or ""
        if not rel:
            return 0
        task_dir = os.path.join(project, rel)
        path = os.path.join(task_dir, LEARNINGS_NAME)
        if not os.path.isfile(path):
            return 0
        with open(path, encoding="utf-8") as fh:
            body = fh.read()
        if not body.strip():
            return 0

        shown = rel.replace("\\", "/").rstrip("/") + "/" + LEARNINGS_NAME
        head = (
            "## Task learnings (advisory)\n\n"
            f"Learnings: `{shown}`.\n\n"
        )
        pointer = f"... truncated: read `{shown}` in full."
        ctx = _trim(head + body.rstrip("\n"), pointer)
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart",
                                                 "additionalContext": ctx}},
                         ensure_ascii=False))
    except Exception:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
