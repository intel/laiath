#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Registration test for debug-capture-gate.py (V02).

    python .claude/hooks/tests/test_debug_capture_gate_reg.py
"""

from __future__ import annotations

import json
import os
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


class TestRegistration(unittest.TestCase):
    def test_settings_registration(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            entries = json.load(f)["hooks"]["SubagentStop"]
        found = []
        for m in entries:
            if not re.fullmatch(m.get("matcher", ""), "debug"):
                continue
            for h in m.get("hooks", []):
                cmd = " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])
                if "debug-capture-gate.py" in cmd and "-I -S" in cmd:
                    found.append(m)
        self.assertEqual(len(found), 1, found)


if __name__ == "__main__":
    unittest.main(verbosity=1)
