# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Guard: the waiting-time playbook is the only home of wait numbers and poll rules."""
from __future__ import annotations

import fnmatch
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PLAYBOOK = "docs/harness/waiting-time-playbook.md"
EVIDENCE = "docs/harness/waiting-time-evidence.md"
REF_LINE = "Waiting rule (cache TTL, wait caps, poll or end the turn): docs/harness/waiting-time-playbook.md."

WAIT_RULE_NUMERIC = re.compile(
    r"\bwait\s+--max\s+\d+"
    r"|\b(?:150|180)\s?s\b"
    r"|\bsleep\s+(?:240|270|540)\b|\b240-270\s?s"
    r"|\b(?:about|under|over|past|within)\s+4\s+min"
    r"|\b4\s+minutes?\s+or\s+more|\b4-min(?:ute)?\b|\bexpected\s+4\s+min"
    r"|\b(?:5|five)[- ]min(?:ute)?s?\s+(?:prompt[- ])?cache|\bcache\s+(?:lives|TTL)\b"
    r"|\b1[- ]?h(?:our)?\s+(?:cache|TTL)|\bcacheTtl\b",
    re.I,
)

SCANNED = [
    "CLAUDE.md", "AGENTS.md", ".claude/rules/**/*.md", ".claude/agents/**/*.md",
    ".claude/commands/**/*.md", ".laiath/workflow*.md", "docs/**/*.md",
    ".claude/hooks/*.py", ".laiath/scripts/*.py",
]
EXCLUDED_DIRS = ("tests", "skills", "embargo")
HOME = (PLAYBOOK, EVIDENCE)

# (path, exact substring of the hit line, reason). No whole-file rows.
ALLOWLIST = [
    (".claude/agents/runner.md", "cacheTtl", "the runner frontmatter key is the source of constant C2"),
    (".claude/agents/executor.md", "cacheTtl", "the executor frontmatter key is the source of constant C2"),
    (".laiath/scripts/bash_timing_table.py", "share > 150 s", "report column header of the evidence table, not a wait rule"),
]
# Main decision: the exact reference line is exempt from the pattern.
EXEMPT_SUBSTRINGS = (REF_LINE,)

# Files that carry the reference line (action M or R of the migration briefs).
REFERENCE_FILES = [
    ".claude/agents/check.md",
    ".claude/agents/debug.md",
    ".claude/agents/executor.md",
    ".claude/agents/implement.md",
    ".claude/agents/runner.md",
    ".claude/commands/laiath/option-pipeline.md",
    ".claude/commands/laiath/references/rules-reminder-kernel-and-gpu.md",
    ".claude/commands/laiath/references/validation-testset-c-execution-and-gate.md",
    ".claude/commands/laiath/rules-reminder.md",
    ".claude/rules/environment-and-shell.md",
    ".laiath/workflow-digest.md",
    ".laiath/workflow.md",
    "AGENTS.md",
    "CLAUDE.md",
    "docs/harness/executor-vs-runner.md",
    "docs/harness/long-validation-runs.md",
    "docs/harness/runner-error-playbook.md",
]


def _tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, check=True,
                         capture_output=True, text=True, encoding="utf-8").stdout
    return out.splitlines()


def _match(path: str, pat: str) -> bool:
    if "**" in pat:
        head, tail = pat.split("**/", 1)
        return path.startswith(head) and fnmatch.fnmatch(path.rsplit("/", 1)[-1], tail)
    return fnmatch.fnmatch(path, pat) and path.count("/") == pat.count("/")


def _scanned_files() -> list[str]:
    res = []
    for p in _tracked():
        parts = p.split("/")
        if p in HOME or any(d in parts[:-1] for d in EXCLUDED_DIRS):
            continue
        if any(_match(p, pat) for pat in SCANNED):
            res.append(p)
    return res


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def scan_text(path: str, text: str) -> list[str]:
    hits = []
    for n, line in enumerate(text.splitlines(), 1):
        probe = line
        for ex in EXEMPT_SUBSTRINGS:
            probe = probe.replace(ex, "")
        if not WAIT_RULE_NUMERIC.search(probe):
            continue
        if any(path == ap and sub in line for ap, sub, _ in ALLOWLIST):
            continue
        hits.append(f"{path}:{n}: {line.strip()}")
    return hits


def _constants_rows() -> dict[str, list[str]]:
    rows = {}
    sec = _read(PLAYBOOK).split("## 2. Constants", 1)[1].split("\n## ", 1)[0]
    for line in sec.splitlines():
        m = re.match(r"\|\s*(C\d+)\s*\|(.*)\|\s*$", line)
        if m:
            rows[m.group(1)] = [c.strip() for c in m.group(2).split("|")]
    return rows


def test_playbook_has_required_sections():
    text = _read(PLAYBOOK)
    heads = re.findall(r"^## (\d+)\. ", text, re.M)
    assert heads == [str(i) for i in range(1, 11)], heads


def test_playbook_constants_have_sources():
    rows = _constants_rows()
    assert sorted(rows, key=lambda c: int(c[1:])) == [f"C{i}" for i in range(1, 11)]
    for cid, cells in rows.items():
        # cells: name, value, source, owner
        assert len(cells) >= 4, cid
        assert cells[1], f"{cid}: empty value"
        assert cells[2], f"{cid}: empty source"


def test_ttl_table_matches_agent_cards():
    cards = set()
    for p in (ROOT / ".claude/agents").glob("*.md"):
        text = p.read_text(encoding="utf-8")
        fm = text.split("---", 2)[1] if text.startswith("---") else ""
        if re.search(r"^\s*cacheTtl\s*:", fm, re.M) or "cacheTtl:" in fm:
            cards.add(p.stem)
    sec = _read(PLAYBOOK).split("Cache TTL per agent type:", 1)[1].split("\n\n", 2)[1]
    named = set()
    for line in sec.splitlines():
        m = re.match(r"\|\s*`?([a-z-]+)`?\s*\|\s*C2\b", line)
        if m:
            named.add(m.group(1))
    assert cards == named == {"executor", "runner"}, (cards, named)


def test_reference_line_present():
    missing = [f for f in REFERENCE_FILES if REF_LINE not in _read(f)]
    assert not missing, missing


def test_numeric_wait_threshold_outside_home():
    hits = []
    for p in _scanned_files():
        hits += scan_text(p, _read(p))
    assert not hits, "wait rule stated outside the playbook:\n" + "\n".join(hits)


def test_scan_is_not_vacuous():
    """Positive control: a re-added numeric rule fails the scan; the reference line does not."""
    assert scan_text("x.md", "run `validation_status.py wait --max 140` again")
    assert not scan_text("x.md", REF_LINE)
    assert scan_text("x.md", REF_LINE + " cache TTL is 5 min")


def _int_const(rel: str, name: str) -> int:
    m = re.search(rf"^{name}\s*=\s*(\d+)\b", _read(rel), re.M)
    assert m, f"{name} not found in {rel}"
    return int(m.group(1))


def _playbook_seconds(cid: str) -> int:
    m = re.match(r"(\d+)\s*s\b", _constants_rows()[cid][1])
    assert m, cid
    return int(m.group(1))


def test_wait_constants_equal_code():
    """C4 and C5 equal validation_status.py and the headless-goal-guard mirrors."""
    c4, c5 = _playbook_seconds("C4"), _playbook_seconds("C5")
    vs = ".laiath/scripts/validation_status.py"
    guard = ".claude/hooks/headless-goal-guard.py"
    assert _int_const(vs, "JOB_MAX_DEFAULT") == c4
    assert _int_const(vs, "WAIT_MAX_CAP") == c5
    assert _int_const(guard, "DEFAULT_WAIT_MAX_S") == c4
    assert _int_const(guard, "WAIT_MAX_CAP_S") == c5
