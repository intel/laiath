#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Static lint: every `playbook R<n>` cite in a hook comment resolves to a row of the playbook table.

Hook comments cite `playbook R4`, `R6` and `R12`; the owner table is the section `## Rule ids cited in hook comments` of
`docs/playbooks/hook-script-playbook.md` (rows `| R<n> | ... | owner |`). Two scans, both on text, so the controls feed synthetic snippets:
  1  `cited_ids(source)`: every `(?i)playbook R(\\d+)` of a hook source file (`.claude/hooks/*.py`, tests excluded)
  2  `table_ids(playbook_text)`: the ids of the table rows inside that section
A cited id with no row fails; a row whose owner cell is empty fails; the table must hold at least one cited id (a vacuous scan fails).

Run with:
    python3 .claude/hooks/tests/core_gates/test_playbook_rule_cites.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_playbook_rule_cites.py

No external dependencies -- stdlib only.
"""
# HOOK-CHANGE-TRIAGE 2026-11-28 playbook-rule-cites: new lint test_playbook_rule_cites.py, no hook or older assertion changed;
# failure was "none (new coverage)"; verdict: ADDED;
# evidence: the controls below feed synthetic snippets (a missing id, a missing section, a row outside the section) and the lint flags each; action: test added.
# (the hook sources are read through the snapshot HOOKS_DIR, not LIVE_HOOKS_DIR: WRITING_TESTS.md "Read hook source only through
# _hookharness.HOOKS_DIR"; meta/test_runner_manifest.py test_no_test_file_bypasses_the_hook_snapshot_harness pins it.)
from __future__ import annotations

import glob
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

PLAYBOOK = os.path.join(REPO_ROOT, "docs", "playbooks", "hook-script-playbook.md")
SECTION = "## Rule ids cited in hook comments"
CITE_RE = re.compile(r"(?i)playbook R(\d+)")
ROW_RE = re.compile(r"^\|\s*R(\d+)\s*\|(.*)\|\s*$")


def cited_ids(source: str) -> set[int]:
    """The rule ids a source text cites as `playbook R<n>` (any case)."""
    return {int(m.group(1)) for m in CITE_RE.finditer(source)}


def table_rows(playbook_text: str) -> dict[int, str]:
    """id -> owner cell (the last cell) of every `| R<n> | ... | owner |` row inside the section; {} when the section is absent."""
    rows: dict[int, str] = {}
    in_section = False
    for line in playbook_text.splitlines():
        if line.startswith("## "):
            in_section = line.strip() == SECTION
            continue
        if not in_section:
            continue
        m = ROW_RE.match(line.strip())
        if m:
            owner = m.group(2).rsplit("|", 1)[-1].strip()
            rows[int(m.group(1))] = owner
    return rows


def unresolved(source: str, playbook_text: str) -> list[int]:
    rows = table_rows(playbook_text)
    return sorted(i for i in cited_ids(source) if i not in rows)


def hook_sources() -> dict[str, str]:
    """`.claude/hooks/*.py` only: the tests directory is a subdirectory and is not read."""
    out: dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(HOOKS_DIR, "*.py"))):
        with open(path, encoding="utf-8") as f:
            out[os.path.relpath(path, HOOKS_DIR)] = f.read()
    return out


class PlaybookRuleCites(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(PLAYBOOK, encoding="utf-8") as f:
            cls.playbook = f.read()
        cls.sources = hook_sources()

    def test_every_cited_id_has_a_row(self) -> None:
        bad = {rel: unresolved(src, self.playbook) for rel, src in self.sources.items()}
        bad = {rel: ids for rel, ids in bad.items() if ids}
        self.assertEqual(bad, {}, "a hook comment cites a playbook rule id with no row in '%s' of the playbook" % SECTION)

    def test_scan_is_not_vacuous(self) -> None:
        cited = set().union(*(cited_ids(s) for s in self.sources.values()))
        self.assertTrue({4, 6, 12} <= cited, "hook comments no longer cite R4, R6 and R12 (%s): the scan reads nothing" % sorted(cited))

    def test_every_row_names_an_owner(self) -> None:
        rows = table_rows(self.playbook)
        self.assertTrue({4, 6, 12} <= set(rows), "the table lacks R4, R6 or R12: %s" % sorted(rows))
        for i, owner in rows.items():
            self.assertIn("SID-009", owner, "row R%d owner cell does not cite its SID-009 M-id: %r" % (i, owner))
            self.assertRegex(owner, r"M\d", "row R%d owner cell names no M-id: %r" % (i, owner))

    # --- positive controls: the scan fails on a mutated input ---
    def test_control_unknown_id_is_flagged(self) -> None:
        self.assertEqual(unresolved("# playbook R99: a rule that has no row\n", self.playbook), [99])

    def test_control_known_id_resolves(self) -> None:
        self.assertEqual(unresolved("# playbook R12: the detail file\nx = 1  # Playbook r4 (budget)\n", self.playbook), [])

    def test_control_missing_section_flags_every_cite(self) -> None:
        mutated = self.playbook.replace(SECTION, "## Some other section")
        self.assertEqual(table_rows(mutated), {})
        self.assertEqual(unresolved("# playbook R12\n", mutated), [12])

    def test_control_row_outside_the_section_does_not_count(self) -> None:
        text = "## Other\n| R7 | x | y |\n\n%s\n| R4 | a | SID-009 M2 |\n" % SECTION
        self.assertEqual(sorted(table_rows(text)), [4])


if __name__ == "__main__":
    unittest.main()
