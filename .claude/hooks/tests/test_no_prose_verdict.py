#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V10: no hook decides a review/gate verdict from text.

Only _handback.py may read `last_assistant_message` (subscript or .get), plus the one
documented non-verdict reader below, and the four verdict consumers carry none of the old
prose tokens.

`stop-gate.py` reads it for the S5 prose-question backstop (design
docs/harness/option-pipeline-v2.md 5.5, K25): it decides whether a headless turn ends with an
unanswerable question, never a review or gate verdict. It is allow-listed by name; any other
reader still fails.

`phase-audit-enforcer.py` reads it only to detect a phase-transition claim (and to emit the
`(phase-audit-unavailable)` block when the transcript is unreadable), never a verdict.

    python -m pytest .claude/hooks/tests/test_no_prose_verdict.py -q
"""
from __future__ import annotations

import ast
from pathlib import Path

HOOKS = Path(__file__).resolve().parent.parent
KEY = "last_assistant_message"
CONSUMERS = ["ralph-loop.py", "check-gate-enforcer.py", "subtask-autoclose.py", "implement-dispatch-gate.py"]
# HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
ALLOWED_READERS = {"_handback.py", "stop-gate.py", "phase-audit-enforcer.py"}
TOKENS = ["GATE-REVIEW-CLEAR", "VALIDATION_FINISH", "_FINISH", "gate-results"]


def _is_key(n):
    return isinstance(n, ast.Constant) and n.value == KEY


def _readers(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Subscript) and _is_key(n.slice):
            hits.append(n.lineno)
        elif isinstance(n, ast.Call):
            if any(_is_key(a) for a in n.args):
                hits.append(n.lineno)
    return hits


def test_only_handback_reads_last_assistant_message():
    found = {p.name: _readers(p) for p in sorted(HOOKS.glob("*.py"))}
    offenders = {k: v for k, v in found.items() if v and k not in ALLOWED_READERS}
    assert not offenders, offenders
    assert found.get("_handback.py"), "_handback.py must be the reader"


def test_consumers_carry_no_prose_verdict_token():
    for name in CONSUMERS:
        text = (HOOKS / name).read_text(encoding="utf-8")
        for tok in TOKENS:
            assert tok not in text, (name, tok)
