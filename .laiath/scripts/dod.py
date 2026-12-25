# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared Definition-of-done check for prd.md, used by the implement dispatch gate and `task_cmds`."""

import re

_DOD_RE = re.compile(r"(?im)^##\s+Definition of done\s*$")


def dod_ok(prd_text):
    """True when prd.md has a `## Definition of done` heading with at least 15 non-space chars before the next `##` heading."""
    m = _DOD_RE.search(prd_text)
    if not m:
        return False
    body = re.split(r"(?m)^##\s", prd_text[m.end():], maxsplit=1)[0]
    return len(re.sub(r"\s", "", body)) >= 15
