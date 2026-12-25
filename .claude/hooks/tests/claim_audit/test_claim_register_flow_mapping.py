#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`_claim_register.yaml_entries` reads a one-line flow mapping for `amendment` and `withdraw` like its block form; malformed flow mappings keep the refusal.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_register_flow_mapping.py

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
import _claim_register as CR  # noqa: E402


def _one(extra):
    return CR.yaml_entries('- label: x\n  claim_id: c1\n  claim: "text"\n' + extra)


AMEND_REFUSAL = ("entry 1: the amendment mapping cannot be read; write it in block form: "
                 "'amendment:' then an indented 'reason: <text>' line")
WITHDRAW_REFUSAL = ("entry 1: the withdraw mapping cannot be read; write it in block form: "
                    "'withdraw:' then an indented 'reason: <text>' line")


class FlowMappingTests(unittest.TestCase):
    def test_amendment_flow_equals_block(self):
        flow, p1 = _one('  amendment: {reason: "fixed, it: ok", addresses: [f1, "f2"]}  # note\n')
        block, p2 = _one('  amendment:\n    reason: "fixed, it: ok"\n    addresses: [f1, "f2"]\n')
        self.assertEqual((p1, p2), ([], []))
        self.assertEqual(flow, block)

    def test_withdraw_flow_equals_block(self):
        flow, p1 = _one('  withdraw: {reason: "gone"}\n')
        block, p2 = _one('  withdraw:\n    reason: "gone"\n')
        self.assertEqual((p1, p2), ([], []))
        self.assertEqual(flow, block)

    def test_malformed_flow_mapping_is_refused(self):
        for bad in ('{reason: "a", reason: "b"}', '{reason: [unclosed}', '{reason}', '{reason: {x: 1}}',
                    '{reason: "a"} trailing', '{reason: "a"'):
            _entries, probs = _one(f"  amendment: {bad}\n")
            self.assertEqual(probs, [AMEND_REFUSAL], bad)

    def test_malformed_withdraw_flow_mapping_is_refused(self):
        for bad in ('{reason: "a", reason: "b"}', '{reason}', '{reason: "a"'):
            _entries, probs = _one(f"  withdraw: {bad}\n")
            self.assertEqual(probs, [WITHDRAW_REFUSAL], bad)


PLAIN = "; write it in the plain form: "


# HOOK-CHANGE-TRIAGE 2026-11-29 claim-refusal-construct-hint: _claim_register.py the four "cannot be read" refusals name the first unsupported construct and its file line;
# failure was "none (new coverage)"; verdict: ADDED; evidence: new coverage for the refusal text of yaml_entries, no old check changed; action: test added, no old assertion changed
class UnreadableConstructTests(unittest.TestCase):
    def _problems(self, text):
        entries, probs = CR.yaml_entries(text)
        self.assertEqual(entries, [], text)
        self.assertEqual(len(probs), 1, probs)
        return probs[0]

    # HOOK-CHANGE-TRIAGE 2026-11-29 claim-refusal-construct-hint _claim_register.py: block scalar claim text names the indicator and its line;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: new coverage for the refusal text of yaml_entries, no old check changed; action: test added.
    def test_block_scalar_claim_names_indicator_and_line(self):
        p = self._problems('- label: x\n  claim: |\n    first\n    second\n')
        self.assertTrue(p.startswith("entry 1: the claim text cannot be read; "), p)
        self.assertIn("block scalar indicator '|' at line 2" + PLAIN, p)
        p = self._problems('- label: x\n  claim_id: c1\n  claim: >\n    folded\n')
        self.assertIn("block scalar indicator '>' at line 3" + PLAIN, p)

    def test_flow_list_evidence_names_construct_and_line(self):
        p = self._problems('- label: x\n  claim: "t"\n  evidence: [a.py:1, b.py:2]\n')
        self.assertTrue(p.startswith("entry 1: the evidence list cannot be read; "), p)
        self.assertIn("flow list value '[' at line 3" + PLAIN, p)
        p = self._problems('- label: x\n  claim: "t"\n  evidence:\n    - [a.py:1]\n')
        self.assertIn("flow list value '[' at line 4" + PLAIN, p)

    # HOOK-CHANGE-TRIAGE 2026-11-29 claim-refusal-construct-hint _claim_register.py: line separators and unclosed quote, alias and tag name the construct and its file line;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: new coverage for the refusal text of yaml_entries, no old check changed; action: test added.
    def test_line_separator_in_claim_text_names_codepoint_and_file_line(self):
        for ch, name in (("\u2028", "U+2028"), ("\u2029", "U+2029"), ("\u0085", "U+0085")):
            p = self._problems('- label: x\n  claim: "a' + ch + 'b"\n')
            self.assertTrue(p.startswith("entry 1: the claim text cannot be read; "), p)
            self.assertIn(f"{name} character at line 2" + PLAIN, p)

    def test_unclosed_quote_alias_and_tag_in_claim_text(self):
        for value, name in (('"abc', "unclosed quote"), ("'abc", "unclosed quote"), ("*a", "alias '*'"), ("!t x", "tag '!'"), ("&a x", "anchor '&'")):
            p = self._problems(f"- label: x\n  claim: {value}\n")
            self.assertIn(f"{name} at line 2" + PLAIN, p, value)

    def test_other_value_and_entry_refusals_name_the_construct(self):
        p = self._problems('- label: x\n  claim: "t"\n  covers_wp:\n    - [a, b]\n')
        self.assertTrue(p.startswith("entry 1: the covers_wp value cannot be read; "), p)
        self.assertIn("flow list value '[' at line 4" + PLAIN, p)
        p = self._problems("- [a, b]\n")
        self.assertTrue(p.startswith("entry 1: the claim entry cannot be read; "), p)
        self.assertIn("flow list value '[' at line 1" + PLAIN, p)

    # HOOK-CHANGE-TRIAGE 2026-11-29 claim-refusal-construct-hint _claim_register.py: unrecognised cause keeps the refusal text exactly (positive control);
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: new coverage for the refusal text of yaml_entries, no old check changed; action: test added.
    def test_unrecognised_cause_keeps_the_text_exactly(self):
        # positive control: no named construct on the lines, so the refusal text is byte-identical to the old one
        self.assertEqual(self._problems('- label: x\n  claim: "t"\n  evidence: mod.py:5\n'), "entry 1: the evidence list cannot be read")
        self.assertEqual(self._problems("- label: x\n  claim: first part\n    second part\n"), "entry 1: the claim text cannot be read")
        self.assertEqual(self._problems("- label: x\n"), "entry 1: the claim text cannot be read")


if __name__ == "__main__":
    unittest.main()
