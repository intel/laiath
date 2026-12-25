#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lint the `### Generic pool reuse` table of a task plan (HG-011).

Checks the form and kind of each row's reason, never the outcome: a technical
`new` or `skip` passes. Usage: python .laiath/scripts/pool_reuse_lint.py <task_dir>
"""
from __future__ import annotations

import os
import re
import sys

HEADING = re.compile(r"^#{2,4} Generic pool reuse\b")
OTHER_HEADING = re.compile(r"^#{1,6}\s")
VALID_KINDS = {"capability", "correctness", "memory", "perf", "lifetime", "user-scope"}
INVALID_KINDS = {
    "effort", "loc", "rework", "lite-limit", "task-type", "contract-size",
    "no-consumer", "inherited", "tunable-default",
}
GREENFIELD = re.compile(r"^greenfield:\s*(reuse|extend|new)\b", re.I)
OUTCOME = re.compile(r"^(reuse|extend|new|skip)\s*:", re.I)
DECISION = re.compile(r"(?<!was )\bd-[a-z0-9][a-z0-9-]*", re.I)
INSTANCE = re.compile(
    r"\b(?:arch[- ]owned|second|separate|parallel)\s+instance"
    r"|(?<!engine's )(?<!engine )(?<!no )\b(?:own|new)\s+instance",
    re.I,
)
KIND_TOKEN = re.compile(r"^\s*([A-Za-z][A-Za-z-]*)\s*:")
FILELINE = re.compile(r"[\w./-]+\.[A-Za-z0-9]+:\d+")
UNIT = r"(?:GiB|MiB|KiB|GB|MB|KB|bytes)"
NOT_RATE = r"(?!\s*/\s*s\b)"
# a size used as a cost: "+N unit", or a cost word then N unit within 30 chars; never a rate (unit/s)
COST_SIZE = re.compile(
    r"\+\s*\d+(?:\.\d+)?\s*" + UNIT + r"\b" + NOT_RATE
    + r"|\b(?:costs?|costing|adds|extra|overhead|wastes?|spends?)\b[^;()]{0,30}?\d+(?:\.\d+)?\s*"
    + UNIT + r"\b" + NOT_RATE,
    re.I,
)
FORMULA = re.compile(r"formula:(?:(?!tunable:).)*=", re.I | re.S)
QUOTED = re.compile(r'"[^"]*"')
# (pattern, flags) in the order of the rule
NONTECH = [
    (r"\bLOC\b", 0),
    (r"lines of code", re.I),
    (r"\beffort\b", re.I),
    (r"\brework\b", re.I),
    (r"just shipped", re.I),
    (r"\blite\b", re.I),
    (r"lite-sized", re.I),
    (r"task[- ]type", re.I),
    (r"contract change", re.I),
    (r"shared[- ]contract", re.I),
    (r"no consumer", re.I),
    (r"\binherited\b", re.I),
    (r"kept from", re.I),
    (r"earlier (?:stage'?s? )?(?:decision|choice|record)", re.I),
    (r"(?:decided|chosen|settled) (?:at|in|by) (?:an|the) earlier stage", re.I),
    (r"user scope", re.I),
    (r"\d+\s+(consumers|call sites|callers|uses)\b", re.I),
]
NONTECH = [(re.compile(p, f)) for p, f in NONTECH]


def _table_rows(lines):
    """Return the data rows (list of lines) of the first table after the heading."""
    for i, ln in enumerate(lines):
        if not HEADING.match(ln):
            continue
        j = i + 1
        while j < len(lines) and not lines[j].lstrip().startswith("|"):
            if OTHER_HEADING.match(lines[j]):
                return []
            j += 1
        j += 2  # header line and separator line
        rows = []
        while j < len(lines) and lines[j].lstrip().startswith("|"):
            rows.append(lines[j].strip())
            j += 1
        return rows
    return []


def _cells(row: str):
    s = row
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def _lint_row(cells):
    flags = []
    if len(cells) != 5:
        return [("shape", f"cells={len(cells)}")]
    c2, c4, c5 = cells[1], cells[3], cells[4]
    if not GREENFIELD.match(c4):
        flags.append(("greenfield-missing", c4))
    m = OUTCOME.match(c5)
    if not m:
        flags.append(("outcome-missing", c5))
        return flags
    outcome = m.group(1).lower()
    if not DECISION.search(c5):
        flags.append(("decision-missing", c5))
    rest = c5[m.end():].strip()
    if outcome in ("reuse", "extend"):
        im = INSTANCE.search(c2) or INSTANCE.search(c5)
        if im:
            flags.append(("instance-not-reuse", im.group(0)))
        return flags
    km = KIND_TOKEN.match(rest)
    kind = km.group(1).lower() if km else None
    if kind in VALID_KINDS:
        text = rest[km.end():].strip()
    elif kind in INVALID_KINDS:
        flags.append(("blocker-kind-invalid", kind))
        text = rest[km.end():].strip()
    else:
        flags.append(("blocker-kind-missing", rest[:40]))
        text = rest
    if kind != "user-scope" and not FILELINE.search(text):
        flags.append(("blocker-no-fileline", text[:40]))
    if kind == "user-scope":
        if "prd.md" not in text and not QUOTED.search(text):
            flags.append(("user-scope-no-quote", text[:40]))
    if kind == "memory":
        if not FORMULA.search(text):
            flags.append(("memory-no-formula", text[:40]))
        if "tunable:" not in text.lower():
            flags.append(("memory-no-tunable", text[:40]))
    else:
        sm = COST_SIZE.search(text)
        if sm:
            flags.append(("memory-unformulated", sm.group(0)))
    check = QUOTED.sub("", text) if kind == "user-scope" else text
    for pat in NONTECH:
        nm = pat.search(check)
        if nm:
            flags.append(("blocker-text-nontechnical", nm.group(0)))
            break
    return flags


def lint_text(md: str):
    out = []
    rows = _table_rows(md.splitlines())
    for n, row in enumerate(rows, 1):
        for code, detail in _lint_row(_cells(row)):
            out.append((n, code, detail))
    return out


def _rows_seen(md: str) -> int:
    return len(_table_rows(md.splitlines()))


def lint_task(task_dir: str):
    seen = 0
    flags = []
    for name in ("plan.md", "plan-lite.md"):
        path = os.path.join(task_dir, name)
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            md = f.read()
        seen += _rows_seen(md)
        for n, code, detail in lint_text(md):
            flags.append((name, n, code, detail))
    return seen, flags


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or not os.path.isdir(argv[0]):
        print("usage: pool_reuse_lint.py <task_dir>", file=sys.stderr)
        return 2
    seen, flags = lint_task(argv[0])
    for name, n, code, detail in flags:
        print(f"POOL-ROW {name} {n} {code} {detail}")
    if seen == 0:
        print("POOL-ROWS none")
    else:
        print(f"POOL-ROWS {seen} rows, {len(flags)} flags")
    return 1 if flags else 0


if __name__ == "__main__":
    sys.exit(main())
