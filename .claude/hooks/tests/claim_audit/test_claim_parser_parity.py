#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Parser parity of the two claim-file readers: `_claim_register.yaml_entries` (the registration path of
`claim-dispatch-gate`) and `_claim_step._parse_claim_lines` (the task-filter path of `claim-step-gate`) read the same
`claims/<agent>-<slug>.yaml` text. Parity means registration accepts a subset of what the step reader reads: for text both read, the claim texts agree. A
multi-line claim value (continuation line, folded or literal block, a double-quoted scalar that continues) is read by the
step reader only; registration refuses it ("cannot be read") rather than keep a truncated text. Write a claim value on one line.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_parser_parity.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_register as REG  # noqa: E402
import _claim_step as STEP  # noqa: E402

TAIL = "  label: a\n  evidence:\n    - cmd:x\n"


def entry_yaml(claim_lines):
    return claim_lines + TAIL


def both(text):
    """(texts the registration reader parsed, texts the step reader parsed, step unreadable count)."""
    entries, _problems = REG.yaml_entries(text)
    reg = [e["claim"] for e in entries if isinstance(e.get("claim"), str) and e["claim"]]
    texts, unreadable = STEP._parse_claim_lines(text.splitlines())
    return reg, texts, unreadable


class TestParserParity(unittest.TestCase):
    # HOOK-CHANGE-TRIAGE parser-parity: the registration and step readers agree on one-line claim scalars;
    # failure was "the two readers were never compared"; verdict: BOTH;
    # evidence: the step reader and the registration reader must agree on continuation lines; registration refuses what it cannot read whole.
    def assert_parity(self, text, want):
        reg, texts, _unreadable = both(text)
        self.assertEqual(texts, want, "step reader")
        self.assertEqual(reg, want, "registration reader")
        self.assertEqual(reg, texts)

    def test_one_line_scalars_agree(self):
        cases = {
            "plain": (entry_yaml("- claim: the build passes\n"), ["the build passes"]),
            "double-quoted": (entry_yaml('- claim: "the \\"build\\" passes"\n'), ['the "build" passes']),
            "single-quoted": (entry_yaml("- claim: 'it''s fine'\n"), ["it's fine"]),
            "trailing-comment": (entry_yaml("- claim: plain text # note\n"), ["plain text"]),
            "two-entries": (entry_yaml("- claim: one\n") + entry_yaml("- claim: two\n"), ["one", "two"]),
        }
        # HOOK-CHANGE-TRIAGE parser-parity: each one-line scalar form is read identically by both readers;
        # failure was "the scalar forms were not compared"; verdict: BOTH;
        # evidence: the step reader and the registration reader must agree on continuation lines; registration refuses what it cannot read whole.
        for name, (text, want) in cases.items():
            with self.subTest(name):
                self.assert_parity(text, want)

    # HOOK-CHANGE-TRIAGE parser-parity: unreadable claim values are read by neither reader and registration refuses them;
    # failure was "an unreadable value could register a truncated text"; verdict: BOTH;
    # evidence: the step reader and the registration reader must agree on continuation lines; registration refuses what it cannot read whole.
    def test_unreadable_values_are_read_by_neither_reader(self):
        for name, claim in (("alias", "- claim: *a\n"), ("flow", "- claim: [a, b]\n"), ("empty", "- claim:\n")):
            with self.subTest(name):
                reg, texts, unreadable = both(entry_yaml(claim))
                self.assertEqual((reg, texts), ([], []))
                self.assertEqual(unreadable, 1)                         # the step reader fails closed on it
                _entries, problems = REG.yaml_entries(entry_yaml(claim))
                self.assertTrue(any("cannot be read" in p for p in problems), problems)   # the registration reader refuses it

    # HOOK-CHANGE-TRIAGE parser-parity: a positive control: a mutated reader output makes the parity comparison fail;
    # failure was "the comparison could pass vacuously"; verdict: BOTH;
    # evidence: the step reader and the registration reader must agree on continuation lines; registration refuses what it cannot read whole.
    def test_the_comparison_detects_a_mutated_reader_output(self):
        """positive control: a mutated claim text on one side makes `assert_parity` fail."""
        text = entry_yaml("- claim: the build passes\n")
        reg, texts, _u = both(text)
        self.assertEqual(reg, texts)
        with self.assertRaises(AssertionError):
            self.assertEqual(reg, [t + " x" for t in texts])

    # HOOK-CHANGE-TRIAGE parser-parity: registration refuses a claim text it cannot read whole;
    # failure was "a multi-line scalar registered a truncated claim"; verdict: BOTH;
    # evidence: the step reader and the registration reader must agree on continuation lines; registration refuses what it cannot read whole.
    # The disagreement: the step reader joins continuation lines and block
    # scalars, `_claim_register.scalar` reads one line only. Registration therefore refuses what it cannot read whole (reports
    # "cannot be read", yields no claim), so no claim is registered with a truncated text. The step reader stays unchanged.
    def assert_refused(self, text):
        entries, problems = REG.yaml_entries(text)
        self.assertTrue(any("cannot be read" in p for p in problems), problems)
        self.assertEqual([e.get("claim") for e in entries], [], "a refused entry yields no claim")

    # HOOK-CHANGE-TRIAGE parser-parity: folded, literal and plain continuation scalars are refused;
    # failure was "a block scalar registered a truncated claim"; verdict: BOTH;
    # evidence: the step reader and the registration reader must agree on continuation lines; registration refuses what it cannot read whole.
    def test_folded_block_scalar_is_refused(self):
        self.assert_refused(entry_yaml("- claim: >\n    folded text\n    more\n"))

    def test_literal_block_scalar_is_refused(self):
        self.assert_refused(entry_yaml("- claim: |\n    lit text\n"))

    def test_plain_scalar_continuation_is_refused(self):
        self.assert_refused(entry_yaml("- claim: first part\n    second part\n"))
        self.assert_refused(entry_yaml("- claim: first part\n\n    second part\n"))      # a blank line does not end the scalar

    # HOOK-CHANGE-TRIAGE parser-parity: double-quoted continuation scalars are refused;
    # failure was "a quoted continuation registered a truncated claim"; verdict: BOTH;
    # evidence: the step reader and the registration reader must agree on continuation lines; registration refuses what it cannot read whole.
    def test_double_quoted_continuation_is_refused(self):
        self.assert_refused(entry_yaml('- claim: "first\n    second"\n'))

    # HOOK-CHANGE-TRIAGE parser-parity: a comment-only claim value is refused like the step reader counts it unreadable;
    # failure was "the comment-only value registered an empty claim"; verdict: BOTH;
    # evidence: the step reader and the registration reader must agree on continuation lines; registration refuses what it cannot read whole.
    def test_comment_only_claim_value_is_refused_like_the_step_reader(self):
        """shape a (review 2061290a): `claim: # note` has no value; the step reader counts it unreadable, registration must refuse it (no claim text `# note`)."""
        text = entry_yaml("- claim: # note\n")
        reg, texts, unreadable = both(text)
        self.assertEqual((reg, texts, unreadable), ([], [], 1))
        self.assert_refused(text)

    def test_quoted_claim_with_trailing_comment_agrees(self):
        """shape b: `claim: "text" # why` and the single-quoted form are read as `text` by both readers; a non-comment tail after the quote is refused."""
        # HOOK-CHANGE-TRIAGE parser-parity: quoted claims with a trailing comment agree and a non-comment tail is refused;
        # failure was "a quoted tail was read differently by the readers"; verdict: BOTH;
        # evidence: the step reader and the registration reader must agree on continuation lines; registration refuses what it cannot read whole.
        for name, claim in (("double", '- claim: "the build passes" # why\n'), ("single", "- claim: 'the build passes' # why\n")):
            with self.subTest(name):
                self.assert_parity(entry_yaml(claim), ["the build passes"])
        for name, claim in (("double-tail", '- claim: "the build" passes\n'), ("single-tail", "- claim: 'the build' passes\n"),
                            ("no-space-comment", '- claim: "the build"# why\n')):
            with self.subTest(name):
                self.assert_refused(entry_yaml(claim))

    # HOOK-CHANGE-TRIAGE parser-parity: a comment line followed by a deeper line is refused;
    # failure was "the step reader stopped at the comment and registration kept foo"; verdict: BOTH;
    # evidence: the step reader and the registration reader must agree on continuation lines; registration refuses what it cannot read whole.
    def test_comment_line_then_deeper_line_is_refused(self):
        """shape c (decision of the reviewed batch): `claim: foo` / `  # c` / `    bar` is refused: the step reader stops at the comment and reads only `foo`,
        real YAML ends the scalar at the comment so `bar` is invalid; registration refuses rather than register `foo`."""
        self.assert_refused("- claim: foo\n    # c\n      bar\n" + TAIL)
        self.assert_refused("- claim: foo\n  # c\n    bar\n" + TAIL)

    def test_comment_or_blank_line_after_a_claim_is_not_refused(self):
        """control: an honest one-line claim followed only by a deeper comment line, blank lines or the next key still reads."""
        for name, claim in (("comment", "- claim: the build passes\n    # note\n"),
                            ("blank", "- claim: the build passes\n\n"),
                            ("next-key", "- claim: the build passes\n")):
            with self.subTest(name):
                # HOOK-CHANGE-TRIAGE parser-parity: honest comment or blank lines after a claim still read and agree;
                # failure was "the refusal could reject honest claims"; verdict: BOTH;
                # evidence: the step reader and the registration reader must agree on continuation lines; registration refuses what it cannot read whole.
                entries, problems = REG.yaml_entries(entry_yaml(claim))
                self.assertEqual(problems, [])
                self.assertEqual([e["claim"] for e in entries], ["the build passes"])
                self.assert_parity(entry_yaml(claim), ["the build passes"])


if __name__ == "__main__":
    unittest.main()
