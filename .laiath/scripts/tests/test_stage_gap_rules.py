# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V20: stage-gap rule paragraphs (plan.md section 18.2 C-GAPDOCS, 21 rows: its 23 minus the two t95 rows).

A rule paragraph is the lines from its label line to the next blank line (a table
row: that one line). Each row asserts every required literal is in the paragraph
(`test_gap_rule`) and every forbidden token is absent from it
(`test_gap_rule_class_only`). Doc text only: no network, no subprocess.

Dropped (task 11-10-fix-base-red-harness-tests, user decision "Drop or convert the four rows"): rows
`t95-sections` and `t95-gaps` read `.laiath/tasks/11-01-harness-live-capture-hang/debug-t95-harness-gap.md`,
a task note that is in no commit and on no disk, so they could only self-skip. There is nothing to convert
them to: no committed file carries that note's sections or G1-G5 gap rows, and the stage-gap rule text the
gaps produced is already asserted by the 21 rows below. The `file` and `rows` finder kinds and the T95
skip in `_paragraphs` served only those two rows and went with them.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

PLAN = ".claude/agents/plan.md"
REDTEAM = ".claude/agents/red-team.md"
DEBUG = ".claude/agents/debug.md"
IMPL = ".claude/agents/implement.md"
CHECK = ".claude/agents/check.md"
KDI = ".claude/agents/kernel-design-impl.md"
KIMPL = ".claude/agents/kernel-implement.md"
TREE = "skills/debug/debug_decision_tree/SKILL.md"
BRANCH0 = "skills/debug/debug_decision_tree/branches/branch-0-signal-test-env.md"
BRANCHH = "skills/debug/debug_decision_tree/branches/branch-h-hang-timeout.md"
LIVE = "skills/debug/live_capture/SKILL.md"

# D63: class-level text only (no build, issue, value or engine-file naming).
FORBIDDEN = [
    "1662", "1660", "cpu_buffer", "20 ms", "20ms", "20000", "20_000", "0.02 s",
    "join_timeout_us", "#79", "moe_cpu_offload", ".rs:",
    ".cpp", "moment.rs", "emit_moment", "moe_prefetch", "deadline_miss",
]

# finder kinds:
#   contains: first paragraph (label line .. next blank) whose line holds `arg`
#   start:    first paragraph whose label line starts with `arg` (after lstrip)
#   holds:    every blank-delimited block that holds `arg` (case-insensitive)
#   section:  every block holding `arg2` (case-insensitive) inside the section whose heading holds `arg`
# (id, file, kind, arg, arg2, required literals, forbidden tokens)
ROWS = [
    ("plan-bound", PLAN, "contains", "**Latching bounds.**", None,
     ["liveness bound", "latency budget", "source", "never `[invariant]`",
      "worst legal stall", "margin over the work's own time"], FORBIDDEN),
    ("plan-moment", PLAN, "contains", "**Moment site for a new bound.**", None,
     ["moment-capture site", "run state", "wchan", "majflt", "runqueue delay",
      "the WP that adds the expiry branch", "emits a moment",
      "`Moment site: <site> | <expiry branch symbol> | <emitter>` per branch", "adds the OS-state rows", "`kernel-design-impl` routing item", "per expiry branch, the WP or kernel routing item that adds it", "without forcing a deadline miss",
      "No forced-miss ULT row or case is required"], FORBIDDEN),
    ("impl-moment", IMPL, "contains", "**Moment site on every expiry branch.**", None,
     ["`[laiath] DEADLINE-MISS` moment block", "same line and block format, the line first",
      "returns a distinct expiry status", "read before the fallback or abort changes it",
      "while an application lock is held", "test-only bypass", "whose latching branch emitted", "later WP",
      "is not a moment site", "one line per branch", "`<module>.<bound>`", "main sends it to `plan`", "lowercase `[a-z0-9_.]` only", "a `_2`, `_3` suffix", "snapshot the rows under it, unlock, emit", "are not engine code",
      "No emitter reachable is no exemption", "adds a bounded wait", "outside the kernel paths",
      "`BLOCKED: moment-emitter-missing <file:line>`"], FORBIDDEN),
    ("kdi-moment", KDI, "contains", "**Moment site on every expiry branch** (all work", None,
     ["Issue-Debug fixes", "implement.md `Moment site on every expiry branch`", "required step `Moment site: <site> | <expiry branch symbol> | <emitter>`"], FORBIDDEN),
    ("kimpl-moment", KIMPL, "contains", "**Moment site on every expiry branch.**", None,
     ["add per the doc", "through the emitter it names", "List each written site", "not a fix attempt", "its kernel-path exclusion aside", "`BLOCKED: moment-site-unnamed <file:line>`"], FORBIDDEN),
    ("debug-moment", DEBUG, "contains", "**Moment site.** A patch", None,
     ["implement.md `Moment site on every expiry branch`", "under `Fix Applied`", "part of the minimal fix"], FORBIDDEN),
    ("check-moment", CHECK, "contains", "moment sites (plan.md `Moment site for a new bound`", None,
     ["implement.md `Moment site on every expiry branch` defines it", "outside the kernel paths of `kernel-routing-gate.py`",
      "its exclusions included", "fix pins with no DA row included", "moment-site-missing", "plan-deviation",
      "the expiry status its caller emits on", "kernel-design-impl applies the rule"], FORBIDDEN),
    ("plan-precond", PLAN, "contains", "**Failed precondition RA.**", None,
     ["obtain first", "attempt", "`blocked ->`", "`user gap:`", "never revised away",
      "weaker claim", "`ra:`"], FORBIDDEN),
    ("plan-isolation", PLAN, "contains", "**Isolation RA.**", None,
     ["isolation property itself", "disjoint"], FORBIDDEN),
    ("plan-unsourced", PLAN, "contains", "**UNSOURCED-BOUND spawn.**", None,
     ["UNSOURCED-BOUND", "liveness bound", "latency budget", "worst legal stall",
      "FIX brief"], FORBIDDEN),
    ("redteam-bound", REDTEAM, "contains", "**Unsourced latching bound.**", None,
     ["DEMAND tolerance HIGH", "source", "liveness bound", "latency budget",
      "worst legal stall", "margin over the work's own time"], FORBIDDEN),
    ("branch0-vs7", BRANCH0, "start", "| VS7 ", None,
     ["bound's source", "failed environment RA", "bound A/B", "env A/B"], FORBIDDEN),
    ("branchh-latch", BRANCHH, "start", "6. **", None,
     ["Branch 0 VS7", "latch"], FORBIDDEN),
    ("debug-unsourced", DEBUG, "contains", "**Unsourced bound.**", None,
     ["not the spec", "NEXT: plan <id> — UNSOURCED-BOUND <plan file:line>"], FORBIDDEN),
    ("debug-event", DEBUG, "contains", "**Event-triggered capture**", None,
     ["moment dump", "probe --bt-all", "0/N", "switch technique",
      "never rerun the same recorder", "Branch 0 VS7", "bound A/B"], FORBIDDEN),
    ("debug-branchg", DEBUG, "holds", "Branch G (deadline, join or latch miss)", None,
     ["Branch 0 VS7"], FORBIDDEN),
    ("branchg-latch", TREE, "contains",
     "**Branch G: deadline, watchdog or latch counter.**", None,
     ["Branch 0 VS7", "moment"], FORBIDDEN),
    ("branch0-product", BRANCH0, "start", "Not a validation-signal case:", None,
     ["VS7"], FORBIDDEN),
    ("race-tree", TREE, "section", "When NOT to attach", "timing race",
     ["triggered after the event fired", "any signal"], FORBIDDEN),
    ("race-live", LIVE, "holds", "timing race", None,
     ["triggered after the event fired"], FORBIDDEN),
    ("race-branchh", BRANCHH, "holds", "timing race", None,
     ["triggered after the event fired"], FORBIDDEN),
]
ROW_IDS = [r[0] for r in ROWS]
ROW_BY_ID = {r[0]: r for r in ROWS}


def _blocks(lines):
    """Blank-delimited blocks as (start_index, end_index_exclusive)."""
    out, i, n = [], 0, len(lines)
    while i < n:
        if not lines[i].strip():
            i += 1
            continue
        j = i
        while j < n and lines[j].strip():
            j += 1
        out.append((i, j))
        i = j
    return out


def _paragraph_from(lines, i):
    j = i
    while j < len(lines) and lines[j].strip():
        j += 1
    return "\n".join(lines[i:j])


def _paragraphs(row):
    rid, rel, kind, arg, arg2, _lit, _forb = row
    path = ROOT / rel
    assert path.is_file(), f"{rid}: {rel} missing"
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if kind == "contains":
        for i, ln in enumerate(lines):
            if arg in ln:
                return [_paragraph_from(lines, i)]
        return []
    if kind == "start":
        for i, ln in enumerate(lines):
            if ln.lstrip().startswith(arg):
                return [_paragraph_from(lines, i)]
        return []
    if kind == "holds":
        key = arg.lower()
        return ["\n".join(lines[a:b]) for a, b in _blocks(lines)
                if key in "\n".join(lines[a:b]).lower()]
    if kind == "section":
        start = next((i for i, ln in enumerate(lines)
                      if ln.startswith("#") and arg in ln), None)
        if start is None:
            return []
        end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("#")),
                   len(lines))
        sect = lines[start + 1:end]
        key = arg2.lower()
        return ["\n".join(sect[a:b]) for a, b in _blocks(sect)
                if key in "\n".join(sect[a:b]).lower()]
    raise AssertionError(f"unknown kind {kind}")


@pytest.mark.parametrize("row_id", ROW_IDS)
def test_gap_rule(row_id):
    row = ROW_BY_ID[row_id]
    paras = _paragraphs(row)
    assert paras, f"{row_id}: labelled paragraph not found in {row[1]}"
    for para in paras:
        missing = [lit for lit in row[5] if lit not in para]
        assert not missing, f"{row_id}: missing literals {missing} in:\n{para}"


@pytest.mark.parametrize("row_id", ROW_IDS)
def test_gap_rule_class_only(row_id):
    row = ROW_BY_ID[row_id]
    paras = _paragraphs(row)
    assert paras, f"{row_id}: labelled paragraph not found in {row[1]}"
    for para in paras:
        hit = [tok for tok in row[6] if tok in para]
        assert not hit, f"{row_id}: forbidden tokens {hit} in:\n{para}"
