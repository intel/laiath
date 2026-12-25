#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the DONE_CLAIM_PATTERNS of stop-audit-enforcer.py."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _hookharness import load_hook  # noqa: E402

hook = load_hook("stop-audit-enforcer.py")


class NothingToDoTests(unittest.TestCase):
    def _hit(self, text: str) -> bool:
        return bool(hook._matches_any(text, hook.DONE_CLAIM_PATTERNS))

    def test_nothing_to_do_with_is_not_a_claim(self) -> None:
        self.assertFalse(self._hit("this has nothing to do with V10"))

    def test_nothing_to_do_is_a_claim(self) -> None:
        self.assertTrue(self._hit("There is nothing to do here."))

    def test_nothing_to_implement_is_a_claim(self) -> None:
        self.assertTrue(self._hit("nothing to implement"))


if __name__ == "__main__":
    unittest.main()
