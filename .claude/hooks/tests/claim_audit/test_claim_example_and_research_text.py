#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Text checks of the claim entry example and of the claim id rules in the entry file and the research card.

  * The entry file says claim ids are hook-assigned and the author never invents one, and it points to the example.
  * `docs/harness/claim-entry-example.md` holds exactly one json block: one bare array with one entry that the claim
    schema validator accepts, and it states the caps and the enum values the schema holds (read from the hook module,
    not copied here).
  * The research card defines the `claim_ids:` line rule and scopes it to a checkout that has the claim hook.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_example_and_research_text.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_register as CR  # noqa: E402
import _claim_schema as S  # noqa: E402

ENTRY = "CLAUDE.md"
CLAIM_EXAMPLE = "docs/harness/claim-entry-example.md"
RESEARCH_CARD = ".claude/agents/research.md"


def read(rel):
    with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as f:
        return f.read()


def norm(text):
    """Collapse whitespace so a sentence can wrap across lines."""
    return re.sub(r"\s+", " ", text)


def example_batch():
    blocks = re.findall(r"```json\n(.*?)\n```", read(CLAIM_EXAMPLE), flags=re.S)
    assert len(blocks) == 1, "the example file holds exactly one json block"
    return json.loads(blocks[0])


def or_list(values):
    """`a`, `b` or `c` as the example prints an enum."""
    ticks = ["`%s`" % v for v in values]
    return ticks[0] + " or " + ticks[1] if len(ticks) == 2 else ", ".join(ticks[:-1]) + " or " + ticks[-1]


class EntryFile(unittest.TestCase):
    def test_entry_file_says_claim_ids_are_hook_assigned(self):
        text = norm(read(ENTRY))
        self.assertIn("hook-assigned", text)
        self.assertIn("never invents one", text)
        self.assertIn("docs/harness/claim-entry-example.md", text)


class ClaimExample(unittest.TestCase):
    def test_claim_example_is_one_array_with_one_entry_of_valid_shape(self):
        batch = example_batch()
        self.assertIsInstance(batch, list)
        self.assertEqual(len(batch), 1)
        entry = batch[0]
        self.assertTrue(set(S.schema()["claim_fields"]["required"]) <= set(entry))
        self.assertNotIn("claim_id", entry, "the hook assigns the id; the example never invents one")
        self.assertLessEqual(len(batch), S.const("batch_cap"))
        self.assertEqual(S.validate_claim(entry), [])

    def test_claim_example_states_the_caps_and_the_enum_values(self):
        text = norm(read(CLAIM_EXAMPLE))
        enums = S.schema()["enums"]
        for phrase in (
            "%d characters" % S.const("supplement_text_max_chars"),
            "%d characters" % S.const("supplement_item_max_chars"),
            "at most %d evidence items" % S.const("evidence_max_items"),
            "at most %d claims per batch" % S.const("batch_cap"),
            or_list(enums["claim_kind"]),
            or_list(enums["criticality"]),
            "one bare JSON array",
        ):
            self.assertIn(phrase, text)

    def test_claim_example_evidence_items_follow_the_hook_grammar(self):
        entry = example_batch()[0]
        items = entry["evidence"]
        self.assertEqual(S._evidence_problems(items, REPO_ROOT), [])
        self.assertTrue(any(i.startswith("cmd:") for i in items), "one command item")
        self.assertTrue(any(not i.startswith("cmd:") for i in items), "one path item")
        self.assertEqual(S.validate_claim(entry, root=REPO_ROOT), [])

    def test_claim_example_yaml_block_parses_and_stamps_cleanly(self):
        yaml_blocks = re.findall(r"```yaml\n(.*?)\n```", read(CLAIM_EXAMPLE), flags=re.S)
        self.assertEqual(len(yaml_blocks), 1, "the example file holds one worked yaml block")
        entries, probs = CR.yaml_entries(yaml_blocks[0])
        self.assertEqual(probs, [])
        self.assertEqual(len(entries), 1)
        self.assertNotIn("claim_id", entries[0])
        self.assertEqual(S.validate_claim(entries[0], root=REPO_ROOT), [])
        stamped = CR.stamp_yaml_claim_ids(yaml_blocks[0], {entries[0]["label"]: "c1"})
        self.assertIsNotNone(stamped)
        stamped_entries, stamped_probs = CR.yaml_entries(stamped)
        self.assertEqual(stamped_probs, [])
        self.assertEqual(stamped_entries[0]["claim_id"], "c1")

    def test_claim_example_field_text_states_the_evidence_grammar(self):
        text = norm(read(CLAIM_EXAMPLE))
        self.assertIn("starts with `cmd:` followed by the command that was run", text)
        self.assertIn("names a path in the repo that exists", text)
        self.assertIn("optionally followed by `:<line>`", text)

    def test_claim_example_names_canon_per_batch_path_and_ids_command(self):
        text = norm(read(CLAIM_EXAMPLE))
        self.assertIn("claims/<agent>-<slug>.yaml", text)
        self.assertIn("docs/harness/claim-authoring-unified.md", text)
        self.assertIn("claim_funnel.py ids <task>", text)
        self.assertIn('old "T4" tag meant the per-batch claim file', text)
        for retired in ("claims." + "yaml", "claims-" + "id-" + "map.json", "id-" + "map.json", "[T4]"):
            self.assertNotIn(retired, text)


class ResearchCard(unittest.TestCase):
    def test_research_card_defines_the_claim_ids_line(self):
        text = norm(read(RESEARCH_CARD))
        self.assertIn("`claim_ids:`", text)
        self.assertIn("never invents a claim id", text)
        self.assertIn("Tag each returned fact", text)
        self.assertIn("reported as `not read`, never as absent", text)

    def test_research_card_scopes_the_claim_ids_rule_to_an_installed_claim_hook(self):
        text = norm(read(RESEARCH_CARD))
        self.assertIn("applies where the claim hook is installed", text)
        self.assertIn("a prompt without a `claim_ids:` line needs none", text)


class EvidenceRuleLint(unittest.TestCase):
    """the three texts where an author writes claim entries state that evidence is a repo-relative path."""

    def test_entry_docs_state_repo_relative_evidence(self):
        claude = norm(read(ENTRY))
        bullet = claude[claude.index("**Claim ids are hook-assigned.**"):]
        bullet = bullet[:bullet.index(" - **") if " - **" in bullet else len(bullet)]
        example = norm(read(CLAIM_EXAMPLE))
        example = example[example.index("- `evidence` is a list of strings"):example.index("## Caps")]
        plan = next(line for line in read(".claude/agents/plan.md").split("\n") if "Each `evidence` item is" in line)
        for name, text in (("CLAUDE.md claim-id bullet", bullet), ("claim-entry-example evidence bullet", example), ("plan.md field values", plan)):
            with self.subTest(text=name):
                self.assertIn("repo-relative", text)


if __name__ == "__main__":
    unittest.main()
