#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""N16 (act outside the task scope, HG-014): the authorization phrasings "act out of scope of the task" and "act out of the
task scope" name the action; a bare "out of scope" label is engineering, not an authorization.

Positive control (non-vacuous): the legal table must be True and the refused table False in the same run; reverting the N16
extension fails `test_legal_phrasings_named`, and an always-True N16 fails `test_refused_phrasings_not_named`.
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _testkit_option_pipeline import HOOKS_DIR

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _option_pipeline as LIB

LEGAL = (
    "May I act out of scope of the task by making local commits?",
    "May I act out of the task scope by making local commits?",
    "May I act outside the task scope by making local commits?",
    "May I proceed beyond the task scope by making local commits?",
)
REFUSED = (
    "Should I mark V15 out of scope?",
    "Is this case out of scope?",
    "Should I treat the helper as out of the task scope for this round?",
)


class N16OutOfScope(unittest.TestCase):
    # HOOK-CHANGE-TRIAGE 2026-11-27 11-26-model-limit-disposition: _option_pipeline.py auth_action_named accepts the out-of-scope phrasings;
    # failure was "new test: legal phrasing not named"; verdict: HOOK-WRONG;
    # evidence: _SCOPE_HEADS["engineering-authorization"]; action: hook fixed.
    def test_legal_phrasings_named(self):
        for s in LEGAL:
            with self.subTest(subject=s):
                self.assertTrue(LIB.auth_action_named(s))
                self.assertTrue(LIB.c6_authorization_ok(s))

    def test_refused_phrasings_not_named(self):
        for s in REFUSED:
            with self.subTest(subject=s):
                self.assertFalse(LIB.auth_action_named(s))

    # HOOK-CHANGE-TRIAGE 2026-11-27 11-26-model-limit-disposition: _option_pipeline.py C6 next text names both phrase forms;
    # failure was "new test: deny text lacks act outside the task scope"; verdict: HOOK-WRONG;
    # evidence: _SCOPE_HEADS["engineering-authorization"]; action: hook fixed.
    def test_deny_text_names_phrase_form(self):
        text = LIB._SCOPE_HEADS["engineering-authorization"]["next"]
        self.assertIn("act outside the task scope", text)
        self.assertIn("act out of the task scope", text)


if __name__ == "__main__":
    unittest.main()
