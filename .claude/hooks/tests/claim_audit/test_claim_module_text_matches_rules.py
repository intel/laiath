#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Lint-style check that the module text of two claim hooks says what the code does.

  * `_claim_integrity`: the guard denies only an explicit write form that names a protected string; what it cannot read, or cannot finish scanning,
    is allowed and recorded. The text must not say that such a case is "never an allow" or a "recorded deny".
  * `_claim_author`: the author-hold ceiling reads `hold_state(...)["stops"]`, the count of every stop the hold blocked (free blocks included). The
    text must call that count stops, and the ceiling code must read the same key.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_module_text_matches_rules.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import inspect
import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_integrity as I  # noqa: E402
import _claim_schema as S  # noqa: E402


def source(mod):
    with open(mod.__file__, encoding="utf-8") as f:
        return f.read()


class IntegrityTextMatchesAllowAndRecord(unittest.TestCase):
    def test_module_text_does_not_promise_a_deny_for_what_it_cannot_read(self):
        self.assertNotIn("never an allow", I.__doc__)
        self.assertNotIn("or a recorded gap, never", I.__doc__)

    def test_module_text_states_the_allow_and_record_rule(self):
        self.assertIn("allowed and recorded", I.__doc__)
        self.assertRegex(I.__doc__, r"what it cannot read is (?:an allow|a recorded gap|allowed)")

    def test_a_spent_scan_budget_is_not_described_as_a_deny(self):
        text = source(I)
        self.assertNotRegex(text, r"spent its work budget: a recorded deny")
        self.assertNotIn("a recorded deny, never an allow", text)
        self.assertRegex(re.sub(r"\s+", " ", I.bash_verdict.__doc__), r"scan that spends its budget[^.]*are allowed")

    def test_the_documented_rule_is_what_the_guard_does(self):
        """An unreadable-by-design command (a plain read that names a protected path) is allowed, a plain write is denied."""
        self.assertIsNone(I.bash_verdict("ls .laiath/.claim-ledger")["marker"])
        self.assertIsNotNone(I.bash_verdict("rm -f .laiath/.claim-ledger/x")["marker"])


class AuthorCeilingTextMatchesTheCounter(unittest.TestCase):
    def test_the_counter_the_ceiling_reads_is_the_stop_count(self):
        self.assertIn('h["stops"] >= _ceiling()', source(A))
        self.assertIn("`stops` counts every `hold_block`", inspect.getsource(F.Fold.hold_state))

    def test_ceiling_text_names_stops_not_blocks(self):
        flat = re.sub(r"\s+", " ", A.__doc__)
        self.assertRegex(flat, r"THE CEILING.*When the hold has stopped `C8_author_hold_ceiling` times")
        self.assertNotRegex(flat, r"blocked `C8_author_hold_ceiling` times")
        block_doc = re.sub(r"\s+", " ", A._block.__doc__)
        self.assertNotRegex(block_doc, r"blocked `C8_author_hold_ceiling` times")
        self.assertIn("`C8_author_hold_ceiling` stops", block_doc)


class SchemaTextsMatchCanonRules(unittest.TestCase):
    def test_author_register_covers_all_rules_and_fits_budget(self):
        sch = S.schema(os.path.join(HOOKS_DIR, "claim_schema.json"))
        reg = "\n".join(sch["text"]["author-register"])
        ret = "\n".join(sch["text"]["author-return"])
        combined = reg + "\n" + ret
        self.assertLessEqual(len(combined), 8500)
        self.assertLessEqual(len(combined.encode("utf-8")), 9500)
        required = (
            "claims/<agent>-<slug>.yaml",
            "batch_cap",
            "CLAIMS-YAML:",
            "CLAIM-BLOCKS:",
            ".laiath/.claim-ledger/blocks/<session>/",
            "python .laiath/scripts/claim_funnel.py ids <task>",
            "claim_ids:",
            "## Claims",
            "For `implement` in a task whose claims carry `covers_wp`, only a positive brief's `## Claims` cites; the `claim_ids:` header is not accepted there.",
            "downstream_agent",
            "hold_until",
            "open audit debt",
            "C9_rounds_lifetime",
            "C8_author_hold_ceiling",
            "re-audit owner: main",
            "REFUTED",
            "refuted",
            "NOT RELIABLE",
            "not_material",
            "amend_pending",
            "amend_decided",
            "closed",
            "no dispatch-count cap",
            "withdraw: {reason}",
            "launch only claim-audit-dispatcher",
            "option-scout and option-reviewer are main-only",
        )
        for phrase in required:
            self.assertIn(phrase, reg, phrase)
        for route in ("R1 ", "R2 ", "R3 ", "R4 ", "R5 ", "R6 ", "R7 ", "R8 "):
            self.assertIn(route, reg, route)

    def test_schema_texts_have_no_claude_md_home_or_retired_markers(self):
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as fh:
            raw_text = fh.read()
        self.assertNotIn("main" + "@", raw_text)
        self.assertNotIn("author_" + "no_agent", raw_text)
        self.assertNotIn("claims-id-" + "map.json", raw_text)
        sch = json.loads(raw_text)
        for key in ("author-register", "author-return", "author-handoff-next", "author-handed", "author-last-stop", "refuted"):
            val = sch["text"][key]
            joined = "\n".join(val) if isinstance(val, list) else str(val)
            self.assertNotRegex(joined, r"\b(?:CLAUDE|AGENTS)\.md\b", key)
        for kind, pair in sch["deny_text"].items():
            for s in pair:
                self.assertNotRegex(s, r"\b(?:CLAUDE|AGENTS)\.md\b", kind)

    def test_round_cap_deny_text_names_open_audit_debt_and_no_ceiling_orphan(self):
        sch = S.schema(os.path.join(HOOKS_DIR, "claim_schema.json"))
        text = "\n".join(sch["deny_text"]["round_cap"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json round_cap cause says 'open audit rounds' (no debt term);
        # failure was "'open audit debt' not found in "a claim in the call would exceed the owner's cap"; verdict: TEST-WRONG;
        # evidence: SID-009 M1; claim_schema.json:round_cap; action: test edited.
        self.assertIn("open audit rounds", text)
        self.assertNotIn("ORPHANED", text)
        self.assertNotIn("ceiling", text.lower())


if __name__ == "__main__":
    unittest.main()
