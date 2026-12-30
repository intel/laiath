#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Static pin: every `valid_pause.hit` emitter spreads the pause's `extra` fields into its event dict.

Run with: python3 .claude/hooks/tests/run_tests.py --file test_valid_pause_emitters_static.py
Stdlib only, no subprocess. Positive control: test_mutated_site_is_caught removes the spread from a real site's
text and the same check must then report it.
"""
from __future__ import annotations

import glob
import os
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
HOOKS = os.path.dirname(HERE)
MARK = '"event_name": "valid_pause.hit"'
SPREAD = '**(getattr(p, "extra", None) or {})'
EXPECTED_SITES = 9


def _sites():
    """(file, dict text) for each emitter: from the marker to the closing `})` of the append_event call."""
    out = []
    for path in sorted(glob.glob(os.path.join(HOOKS, "*.py"))):
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        for m in re.finditer(re.escape(MARK), text):
            end = text.find("})", m.start())
            out.append((os.path.basename(path), text[m.start():end + 2]))
    return out


def _missing(sites):
    return [name for name, body in sites if SPREAD not in body]


class EmitterSpread(unittest.TestCase):
    def test_site_count(self):
        self.assertEqual(len(_sites()), EXPECTED_SITES, "a valid_pause.hit emitter was added or removed")

    def test_every_site_spreads_extra(self):
        self.assertEqual(_missing(_sites()), [])

    def test_mutated_site_is_caught(self):
        sites = _sites()
        self.assertTrue(sites)
        name, body = sites[0]
        mutated = [(name, body.replace(SPREAD, ""))] + sites[1:]
        self.assertEqual(_missing(mutated), [name])


if __name__ == "__main__":
    unittest.main()
