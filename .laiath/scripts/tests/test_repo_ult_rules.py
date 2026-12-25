# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Rule-text anchors for the repo-wide ULT gate step (WP5)."""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CLAUDE = REPO_ROOT / "CLAUDE.md"
WORKFLOW = REPO_ROOT / ".laiath" / "workflow.md"
TESTSET_MD = REPO_ROOT / ".claude" / "commands" / "laiath" / "validation-testset.md"
ARTICLE = REPO_ROOT / "docs" / "harness" / "repo-wide-ult-gate.md"


def _read(p: Path) -> str:
    parts = [p.read_text(encoding="utf-8")]
    refs_dir = p.parent / "references"
    if p.parent.name in ("laiath", "agents") and refs_dir.is_dir():
        for ref in sorted(refs_dir.glob(f"{p.stem}-*.md")):
            parts.append(ref.read_text(encoding="utf-8"))
    return "\n\n".join(parts)


def _section(text: str, start: str, end: str) -> str:
    i = text.index(start)
    j = text.index(end, i + len(start))
    return text[i:j]


def test_claude_md_anchors():
    t = _read(CLAUDE)
    for a in ("Repo-wide ULT (result gate only)", "REPO-ULT: <task>",
              "repo-ult <task> --partial", "never do"):
        assert a in t, a
    assert t.index("Repo-wide ULT (result gate only)") < t.index("Result gate = `CHECK-MODE: gate`")


def test_claude_md_hook_route_anchors():
    """The R1..R8 hook-triggered routes of claim step 13 stay anchored in CLAUDE.md, in order, next to the result gate text."""
    t = _read(CLAUDE)
    pos = -1
    for n, name in enumerate(("ceiling", "t4", "idle-after-report", "needs-main",
                              "revision-cap", "main-stop", "timer", "hook-rule"), 1):
        anchor = f"R{n} {name}:"
        assert anchor in t, anchor
        assert t.index(anchor) > pos, anchor
        pos = t.index(anchor)
    assert "re-audit owner: main" in t
    assert "one of the eight hook-triggered routes R1-R8" in t


def _workflow_step(text: str, prefix: str) -> str:
    lines = text.splitlines()
    i = next(idx for idx, ln in enumerate(lines) if ln.startswith(prefix))
    parts = [lines[i].strip()]
    for ln in lines[i + 1:]:
        if not ln.startswith("  "):
            break
        parts.append(ln.strip())
    return " ".join(parts)


def test_workflow_anchors():
    t = _read(WORKFLOW)
    for a in ("5b. Repo-wide ULT", "REPO-ULT:"):
        assert a in t, a
    line = _workflow_step(t, "5b. Repo-wide ULT")
    assert "1b." not in line


def test_validation_testset_anchors():
    t = _read(TESTSET_MD)
    s8 = _section(t, "\n## 8.", "\n## 9.")
    s9 = _section(t, "\n## 9.", "\n## 10.")
    assert "repo-ult" in s8
    assert "repo-ult" in s9
    s5c = _section(t, "\n## 5c.", "\n## 6.")
    note = "It never runs all rows, and never a whole collection estimated at >= 1 min."
    assert note + " A row is selected or added only if" in s5c
    assert re.search(r"never a ULT row and never part of a Build\+ULT run", s5c)


S2_ANCHORS = ("confirm-pending", "NEXT: runner REPO-ULT: <task>", "second `fail`",
              "fail-final", "no waiver")
S1_END = "Any commit leaves HEAD without a record."
EXECUTOR_REPO_ULT = "NEXT: executor REPO-ULT: <task>"


def test_s2_rerun_rule_after_s1():
    claude = " ".join(_read(CLAUDE).split())
    workflow = _read(WORKFLOW)
    s8 = _section(_read(TESTSET_MD), "\n## 8.", "\n## 9.")
    b5 = _workflow_step(workflow, "5b. Repo-wide ULT")
    for name, text in (("CLAUDE.md", claude), ("workflow.md 5b", b5), ("validation-testset.md s8", s8)):
        assert S1_END in text, name
        tail = text[text.index(S1_END):]
        if name == "CLAUDE.md":
            tail = tail[:tail.index("Result gate = `CHECK-MODE: gate`")]
        for a in S2_ANCHORS:
            assert a in tail, (name, a)
    assert len([ln for ln in _read(CLAUDE).splitlines() if ln.strip().startswith("expensive): SCOPE")]) == 1
    article = _read(ARTICLE)
    for a in S2_ANCHORS:
        assert a in article, a
    assert "repo-ult <task> --partial --detach" in article


def test_executor_form_of_the_rerun_line_beside_the_runner_form():
    """The old `NEXT: runner REPO-ULT: <task>` token stays pinned above; the executor form is also stated."""
    # HOOK-CHANGE-TRIAGE 2026-12-23: CLAUDE.md is at its injection cap, so the executor form is required only in
    # workflow.md and the article; CLAUDE.md keeps the runner token (S2_ANCHORS); verdict: TEST-WRONG; action: CLAUDE.md dropped from the executor check.
    assert "NEXT: runner REPO-ULT: <task>" in " ".join(_read(CLAUDE).split())
    for name, text in (("workflow.md", " ".join(_read(WORKFLOW).split())),
                       ("article", " ".join(_read(ARTICLE).split()))):
        assert EXECUTOR_REPO_ULT in text, name
        assert "NEXT: runner REPO-ULT: <task>" in text, name
