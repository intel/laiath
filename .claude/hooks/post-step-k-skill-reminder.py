#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Post-Step K/Skill Usage Reminder — PostToolUse Hook for TodoWrite (retired).

The reminder taught a usage-report duty (chat block plus
`knowledge-skill-usage-log.md` entry) that no loaded instruction states, so it
was removed (SID-009 M1-M7).
The hook emits nothing and always exits 0; the registration in
`.claude/settings.json` is left in place.
"""

import sys


def main():
    try:
        sys.stdin.read()
    except Exception:
        pass
    sys.exit(0)


if __name__ == "__main__":
    main()
