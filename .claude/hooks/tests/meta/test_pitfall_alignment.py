#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Alignment test for the pitfall rules (design: docs/harness/pitfall-reachability-audit.md).

Every file that states a pitfall rule must agree with its owner doc:
  - each registry row's `owner_doc` contains the row id;
  - the start-laiath-api skill makes no claim that model `default` gives HTTP 403 (the incident gave 404);
  - each of the five cards carries the launcher pointer;
  - the audit table names all six cause classes;
  - the runner error playbook refers to no server section that does not exist.

Positive control: `test_default_403_claim_detector_fires` and `test_pointer_detector_fires` run the same detectors over
mutated text and require a hit.
"""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]

REGISTRY = ROOT / "docs/harness/pitfalls.yaml"
START_DOC = ROOT / ".claude/commands/laiath/start-laiath-api.md"
PLAYBOOK = ROOT / "docs/harness/runner-error-playbook.md"
AUDIT = ROOT / "docs/harness/pitfall-reachability-audit.md"
CARDS = ("debug", "runner", "executor", "plan", "check")
POINTER = "tools/server/laiath_server.sh"


def _rows():
    text = REGISTRY.read_text(encoding="utf-8")
    try:
        import yaml
        data = yaml.safe_load(text)
    except ImportError:
        data = json.loads(text)
    return data["pitfalls"]


def default_403_claims(text):
    """Table cells (or lines) that tie HTTP 403 to model `default`; the urllib default User-Agent is not a claim."""
    hits = []
    for line in text.splitlines():
        for cell in line.split("|"):
            scrubbed = re.sub(r"default\s+User-Agent", "", cell, flags=re.I)
            if "403" in scrubbed and re.search(r"\bdefault\b", scrubbed):
                hits.append(cell.strip())
    return hits


def has_pointer(text):
    return POINTER in text


class PitfallAlignment(unittest.TestCase):
    def test_owner_doc_contains_row_id(self):
        rows = _rows()
        self.assertTrue(rows)
        for row in rows:
            doc = ROOT / row["owner_doc"]
            self.assertTrue(doc.is_file(), f"{row['id']}: owner_doc missing {row['owner_doc']}")
            self.assertIn(row["id"], doc.read_text(encoding="utf-8"), f"{row['id']} not named in {row['owner_doc']}")

    def test_start_doc_has_no_default_403_claim(self):
        self.assertEqual(default_403_claims(START_DOC.read_text(encoding="utf-8")), [])

    def test_default_403_claim_detector_fires(self):
        mutated = START_DOC.read_text(encoding="utf-8") + '\n| 9 | HTTP 403 when the request used "model": "default" | x |\n'
        self.assertTrue(default_403_claims(mutated))

    def test_cards_carry_launcher_pointer(self):
        for card in CARDS:
            text = (ROOT / ".claude/agents" / f"{card}.md").read_text(encoding="utf-8")
            self.assertTrue(has_pointer(text), f"{card} card lacks {POINTER}")

    def test_pointer_detector_fires(self):
        self.assertFalse(has_pointer("a card without the launcher pointer"))

    def test_audit_lists_all_six_classes(self):
        text = AUDIT.read_text(encoding="utf-8")
        for cls in ("C1", "C2", "C3", "C4", "C5", "C6"):
            self.assertRegex(text, rf"(?m)^\| {cls} \|", f"audit table lacks class {cls}")
            # the class must also be used by an audit row, except C3 which the doc rates as no measured cause
        for cls in ("C1", "C2", "C4", "C5", "C6"):
            self.assertRegex(text, rf"(?m)^\|[^\n]*\|[^\n|]*\b{cls}\b[^\n|]*\|", f"no audit row carries {cls}")

    def test_audit_has_thirteen_site_rows(self):
        text = AUDIT.read_text(encoding="utf-8")
        sites = re.findall(r"^\| (\d+)\. ", text, re.M)
        self.assertEqual(sites, [str(i) for i in range(1, 14)])

    def test_audit_quotes_inconclusive_experiment(self):
        text = AUDIT.read_text(encoding="utf-8")
        self.assertIn("INCONCLUSIVE", text)
        self.assertIn("unverified for subagents", text)

    def test_playbook_has_no_dangling_server_section(self):
        text = PLAYBOOK.read_text(encoding="utf-8")
        self.assertNotRegex(text, r"server and TDR sections", "playbook refers to a card section that does not exist")


if __name__ == "__main__":
    unittest.main()
