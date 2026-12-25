#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Claim schema texts: the author-round-open and hand-back texts name the C8 ceiling and `amend_pending`,
and the hand-back wording agrees with the RC13 card line of AGENTS.md.

Run with: python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_schema_texts.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _hookharness import HOOKS_DIR, REPO_ROOT as ROOT  # noqa: E402


def _find(obj, key):
    """First value stored under `key` anywhere in a nested dict."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find(v, key)
            if r is not None:
                return r
    return None


class ClaimSchemaTexts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as f:
            cls.schema = json.load(f)

    def _text(self, key):
        v = _find(self.schema, key)
        self.assertIsNotNone(v, key)
        return " ".join(v)

    def test_round_open_counts_toward_c8(self):
        t = self._text("author-round-open")
        self.assertIn("each ended turn while the round is open counts toward the C8 ceiling", t)

    def test_handback_texts_name_amend_pending(self):
        for key in ("handback_open", "handback_spent"):
            self.assertIn("amend_pending", self._text(key), key)

    def test_handback_texts_match_card(self):
        with open(os.path.join(ROOT, "AGENTS.md"), encoding="utf-8") as f:
            card = next(l for l in f if re.match(r"CRITICAL-GATE RC13 ", l))
        spent = self._text("handback_spent") + " " + self._text("handback_open")
        for needle in ("end the turn", "SubagentHandback"):
            self.assertIn(needle, card)
            self.assertIn(needle, spent)

    def test_positive_control(self):
        # the substring check fails on a text without the clause
        self.assertNotIn("counts toward the C8 ceiling", "end your turn now")


if __name__ == "__main__":
    unittest.main()
