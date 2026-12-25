# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Agent definitions: the runner states how exec variables reach each call; the research fallback is runnable."""

from __future__ import annotations

import re
from pathlib import Path

AGENTS = Path(__file__).resolve().parents[3] / ".claude" / "agents"


def _read(name: str) -> str:
    return (AGENTS / name).read_text(encoding="utf-8")


def _frontmatter_tools(text: str) -> list[str]:
    m = re.search(r"^tools:\s*(.+)$", text.split("---", 2)[1], re.M)
    assert m, "no tools line"
    return [t.strip() for t in m.group(1).split(",")]


def test_runner_exports_exec_variables_in_the_same_shell_call():
    text = _read("runner.md")
    assert re.search(r"each Bash call (starts|is) a fresh shell", text), "runner.md must say a Bash call has a fresh shell"
    assert "same Bash call" in text and "LAIATH_GPU_EXEC" in text


def test_runner_documents_when_the_local_sync_variable_is_needed():
    text = _read("runner.md")
    para = [p for p in text.split("\n\n") if "LAIATH_GPU_SYNC" in p and "SYNCED" in p]
    assert para, "runner.md must document the LAIATH_GPU_SYNC contract (SYNCED line)"
    joined = " ".join(para)
    assert "base" in joined and "no-sync" in joined and "head" in joined


def test_research_names_a_runnable_fallback_for_missing_web_tools():
    lines = _read("research.md").splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith("4. **External facts without a web tool")), None)
    assert start is not None, "research.md lost its no-web-tool rule"
    end = next((j for j in range(start + 1, len(lines)) if not lines[j].strip()), len(lines))
    para = " ".join(lines[start:end])
    assert "curl" in para and "local copy" in para


def test_research_says_the_tools_line_is_a_request_not_a_grant():
    text = _read("research.md")
    assert "tools line is a request" in text
    # every non-core tool the frontmatter lists is named as possibly absent
    core = {"Read", "Edit", "Glob", "Grep", "Skill", "Agent"}
    for tool in _frontmatter_tools(text):
        if tool in core:
            continue
        family = "exa" if "exa" in tool else "chrome-devtools"
        assert family in text.split("External facts without a web tool")[1], tool


def _frontmatter(name: str) -> str:
    return _read(name).split("---", 2)[1]


def test_executor_card_frontmatter():
    fm = _frontmatter("executor.md")
    assert re.search(r"^model:\s*haiku\s*$", fm, re.M), "executor.md must pin model: haiku"
    assert re.search(r"^claim_role:\s*executor\s*$", fm, re.M)
    assert re.search(r"^omitClaudeMd:\s*true\s*$", fm, re.M)
    assert re.search(r"^experimental:\s*\n\s+cacheTtl:\s*1h\s*$", fm, re.M), "executor.md must set experimental.cacheTtl: 1h"
    assert _frontmatter_tools(_read("executor.md")) == ["Read", "Bash", "Glob", "Grep"]


def test_runner_card_defaults_haiku():
    assert re.search(r"^model:\s*haiku\s*$", _frontmatter("runner.md"), re.M)
