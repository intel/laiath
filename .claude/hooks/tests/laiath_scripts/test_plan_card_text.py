#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Text checks of the plan agent card.

  * The GGUF analysis document step names the hash the engine really pins for the chat template, SHA-256 (the engine
    fingerprints the embedded template with SHA-256 via `laiath_model::crypto` and `blessed_template_hashes` holds
    those fingerprints), and the tokenizer heading of that step does not tell the plan agent to hash the template
    with blake3, which can never match a pinned fingerprint.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file laiath_scripts/test_plan_card_text.py
"""
from __future__ import annotations

import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402,F401  (snapshot import keeps the manifest reachability rule)

PLAN = os.path.join(REPO_ROOT, ".claude", "agents", "plan.md")


def tokenizer_bullet():
    with open(PLAN, encoding="utf-8") as fh:
        text = re.sub(r"\s+", " ", fh.read())
    m = re.search(r"`Tokenizer and chat template` \((.*?)\), `Nearest integrated model`", text)
    assert m, "the tokenizer heading bullet of the analysis document step is missing"
    return m.group(1)


class AnalysisTokenizerBullet(unittest.TestCase):
    def test_the_template_hash_fallback_names_sha256_not_blake3(self):
        bullet = tokenizer_bullet()
        self.assertIn("SHA-256", bullet)
        self.assertNotIn("blake3", bullet)

    def test_the_fallback_still_marks_a_match_unverified(self):
        self.assertIn("unverified", tokenizer_bullet())


if __name__ == "__main__":
    unittest.main()
