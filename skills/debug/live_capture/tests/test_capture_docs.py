# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V17: the C-DOCS literal table (plan.md 16.7 with the 17.7 delta): doc text, no process.

Every row is one literal that must be in one file; the absent row set lists literals
that must not be in any C-DOCS file. Paths resolve from the repo root.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]

LIVE_SKILL = "skills/debug/live_capture/SKILL.md"
HOST_SETUP = "embargo/skills/debug/live_capture_host_setup/SKILL.md"
TREE_SKILL = "skills/debug/debug_decision_tree/SKILL.md"
INDEX_MD = ".harness/INDEX.md"
DEBUG_MD = ".claude/agents/debug.md"
RUNNER_MD = ".claude/agents/runner.md"
TASK_FORCE_MD = ".claude/commands/laiath/task-force.md"
TESTSET_MD = ".claude/commands/laiath/validation-testset.md"

# (file, literal): WP10a rows, then WP10b rows.
LITERALS = [
    (LIVE_SKILL, "attach-failed/"),
    (LIVE_SKILL, "copies-no-sudo"),
    (LIVE_SKILL, "--bt-all"),
    (LIVE_SKILL, "[case] TIMEOUT"),
    (LIVE_SKILL, "TIMEOUT-SIGNAL"),
    (TESTSET_MD, "[case] TIMEOUT"),
    (TREE_SKILL, "CAPTURE kind=moment"),
    (TREE_SKILL, "[laiath] DEADLINE-MISS"),
    (TREE_SKILL, "moment-"),
    (TREE_SKILL, "failure-handling point"),
    (TREE_SKILL, "LOC not resolvable"),
    (TREE_SKILL, "never attach on the race path"),
    (DEBUG_MD, "validation_status.py exec"),
    (DEBUG_MD, '"launches": false'),
    (DEBUG_MD, "kind=moment"),
    (RUNNER_MD, "validation_status.py exec"),
    (TASK_FORCE_MD, "debugger"),
    (TASK_FORCE_MD, "capture-first"),
]

# (file, literal) that must be absent.
ABSENT = [(LIVE_SKILL, "never changed for capture")] + [
    (f, "--moment-at")
    for f in (LIVE_SKILL, HOST_SETUP, TREE_SKILL, INDEX_MD, DEBUG_MD, RUNNER_MD, TASK_FORCE_MD)
]


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "rel,literal",
    [pytest.param(f, lit, id=f"{Path(f).parent.name}/{Path(f).name}:{lit}") for f, lit in LITERALS],
)
def test_doc_literals(rel: str, literal: str) -> None:
    assert literal in _text(rel), f"{rel} lacks {literal!r}"


def test_doc_absent_literals() -> None:
    # an embargo/ file is absent from the open-source export (embargo/README.md)
    rows = [(f, lit) for f, lit in ABSENT if not (f.startswith("embargo/") and not (ROOT / f).is_file())]
    present = [(f, lit) for f, lit in rows if lit in _text(f)]
    assert not present, f"absent literals found: {present}"
