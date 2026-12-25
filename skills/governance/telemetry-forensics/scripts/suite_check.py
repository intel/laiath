#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Self-check of the telemetry-forensics playbook suite (rules S1-S7).

Usage: python3 -I suite_check.py [--root DIR] [--repo DIR] [--rule S1,S6]
Prints `SUITE-FAIL <rule> <relative path>: <detail>` per failure and a last
line `SUITE-CHECK: ok` (exit 0) or `SUITE-CHECK: <n> failures` (exit 1).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REQUIRED = [
    "README.md",
    *[
        f"references/{n}.md"
        for n in (
            "01-fetch", "02-parse", "03-audit", "04-rca", "05-fix", "06-close",
            "pause-stop-verify-replay", "fix-plan-policies", "appendix-agreements",
            "appendix-glossary", "appendix-failure-patterns", "appendix-decisions",
        )
    ],
    *[
        f"templates/{n}.md"
        for n in ("evidence-index", "finding-ledger-row", "lane-charter", "fix-plan", "checkpoint")
    ],
    *[f"templates/agents/{n}.md" for n in ("fetch-parse", "auditor", "rca", "verifier")],
    "scripts/telemetry_forensics.py",
    "scripts/suite_check.py",
]

LINK_RE = re.compile(r"\]\(([^)\s]+)\)")
CITE_RE = re.compile(r"(?<![\w./-])((?:\.claude|\.laiath|docs|skills|laiath)/[\w./-]+):(\d+)")
PERCENT_RE = re.compile(r"\b\d+(\.\d+)?\s?%")
DEF_PREFIXES = ("- TP:", "- FP:", "- IB:", "- VB:")
NO_FRONTMATTER_DIRS = ("references", "templates", "templates/agents")


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def _md_in(root: Path, sub: str) -> list[Path]:
    d = root / sub if sub else root
    return sorted(d.glob("*.md")) if d.is_dir() else []


def check(root: Path, repo: Path, rules: set[str]) -> list[str]:
    fails: list[str] = []

    def fail(rule: str, path: Path | str, detail: str) -> None:
        if rule in rules:
            rel = path if isinstance(path, str) else str(path.relative_to(root))
            fails.append(f"SUITE-FAIL {rule} {rel}: {detail}")

    # S1
    skill = root / "SKILL.md"
    if not skill.is_file():
        fail("S1", "SKILL.md", "missing")
    else:
        text = _read(skill)
        lines = text.splitlines()
        if not text.startswith("---"):
            fail("S1", skill, "no frontmatter")
        else:
            end = text.find("\n---", 3)
            fm = text[3:end] if end > 0 else ""
            if end < 0:
                fail("S1", skill, "frontmatter not closed")
            if not re.search(r"^name:\s*telemetry-forensics\s*$", fm, re.M):
                fail("S1", skill, "name is not telemetry-forensics")
            m = re.search(r"^description:\s*(.*)$", fm, re.M)
            if not m:
                fail("S1", skill, "no description")
            elif len(m.group(1).strip()) > 1024:
                fail("S1", skill, f"description {len(m.group(1).strip())} chars > 1024")
        if len(lines) > 500:
            fail("S1", skill, f"{len(lines)} lines > 500")
        if len(text) > 18000:
            fail("S1", skill, f"{len(text)} chars > 18000")

    # S2
    for rel in REQUIRED:
        if not (root / rel).is_file():
            fail("S2", rel, "required file missing")

    # S3
    for f in [skill, root / "README.md", *_md_in(root, "references")]:
        if not f.is_file():
            continue
        text = _read(f)
        for target in LINK_RE.findall(text):
            if "://" in target or target.startswith(("mailto:", "#")):
                continue
            t = target.split("#", 1)[0]
            if t and not (f.parent / t).exists():
                fail("S3", f, f"broken link {target}")
        for path, line in CITE_RE.findall(text):
            p = repo / path
            if not p.is_file():
                fail("S3", f, f"cited path missing {path}:{line}")
                continue
            n = len(_read(p).splitlines()) if p.suffix not in {".png", ".bin"} else 0
            if int(line) > n:
                fail("S3", f, f"{path}:{line} beyond {n} lines")

    # S4
    for sub in NO_FRONTMATTER_DIRS:
        for f in _md_in(root, sub):
            if _read(f).startswith("---"):
                fail("S4", f, "starts with --- (frontmatter)")
    for f in _md_in(root, "references"):
        n = len(_read(f).splitlines())
        if n > 500:
            fail("S4", f, f"{n} lines > 500")

    # S5
    allowed = {root, root / "references", root / "templates", root / "templates" / "agents"}
    for f in sorted(root.rglob("*.md")):
        if "__pycache__" in f.parts:
            continue
        if f.parent not in allowed:
            fail("S5", f, ".md outside root, references, templates, templates/agents")
        elif f.parent != root and f.name in {"README.md", "SKILL.md", "CLAUDE.md"}:
            fail("S5", f, f"{f.name} below the suite root")

    # S6
    pdoc = root / "references" / "pause-stop-verify-replay.md"
    rates = repo / "docs" / "harness" / "gate-replay-rates.md"
    if pdoc.is_file():
        ptext = _read(pdoc)
        plines = set(ptext.splitlines())
        rlines = _read(rates).splitlines() if rates.is_file() else []
        if not rates.is_file():
            fail("S6", pdoc, "docs/harness/gate-replay-rates.md missing")
        for pre in DEF_PREFIXES:
            src = next((ln for ln in rlines if ln.startswith(pre)), None)
            if src is None:
                fail("S6", pdoc, f"definition {pre} not found in gate-replay-rates.md")
            elif src not in plines:
                fail("S6", pdoc, f"definition line {pre} missing or altered")
        for s in ("gate_replay.py", "gate-replay-rates.md"):
            if s not in ptext:
                fail("S6", pdoc, f"missing string {s}")
        for m in PERCENT_RE.finditer(ptext):
            fail("S6", pdoc, f"copied rate token {m.group(0)!r}")
    else:
        fail("S6", "references/pause-stop-verify-replay.md", "missing")

    # S7
    for f in _md_in(root, "templates/agents"):
        first = _read(f).splitlines()[0] if _read(f).strip() else ""
        m = re.fullmatch(r"Agent type: ([a-z][a-z0-9-]*)", first)
        if not m:
            fail("S7", f, "line 1 is not `Agent type: <name>`")
        elif not (repo / ".claude" / "agents" / f"{m.group(1)}.md").is_file():
            fail("S7", f, f"agent type {m.group(1)} has no .claude/agents/{m.group(1)}.md")

    return fails


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=here.parent.parent)
    ap.add_argument("--repo", type=Path, default=None)
    ap.add_argument("--rule", default="")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    repo = (a.repo or root.parents[2]).resolve()
    rules = {r.strip() for r in a.rule.split(",") if r.strip()} or {f"S{i}" for i in range(1, 8)}
    fails = check(root, repo, rules)
    for line in fails:
        print(line)
    if fails:
        print(f"SUITE-CHECK: {len(fails)} failures")
        return 1
    print("SUITE-CHECK: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
