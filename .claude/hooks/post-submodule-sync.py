#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Post-Submodule-Sync Hook — PostToolUse Hook for Bash (neutralized)

Formerly intercepted `git submodule update` / `git submodule init` and told
Claude to sync skills from the external skills submodule into
`.harness/skills/definitions/` and `.harness/INDEX.md`. That submodule has been
removed (the LAIATH-relevant dflash skill is now vendored under
`skills/LAIATH-features/`), so there is nothing left to sync. This hook is now a
silent no-op with nothing to enforce or report; it is kept registered so
`.claude/settings.json` stays valid and can be re-pointed if a skills
submodule is ever reintroduced.

Hook input  (stdin JSON): { "tool_name": "Bash", "tool_input": { "command": "..." } }
Hook output: none (drains stdin, emits nothing, exits 0)

Decision tree: `main()` has a single unconditional branch. It parses stdin
and discards the result (parse errors swallowed), so no field of the payload
(`tool_name`, command text) is ever inspected. Draining stdin avoids a
broken-pipe error for the caller.
"""

import json
import sys

if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    elif hasattr(sys.stdout, "detach"):
        sys.stdout = _io.TextIOWrapper(
            sys.stdout.detach(), encoding="utf-8", errors="replace"
        )


def main():
    # Drain stdin so the caller does not see a broken pipe. Nothing to report.
    try:
        json.loads(sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read())
    except Exception:
        pass


if __name__ == "__main__":
    main()
