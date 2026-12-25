# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""task_types brief-name patterns: a Build+ULT stage brief may carry a trailing suffix."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import task_types  # noqa: E402


def _match(name):
    for rx in task_types._BRIEF_RES:
        m = rx.match(name)
        if m:
            return m.group(1), m.group(2)
    return None


class TestBriefNames(unittest.TestCase):
    def test_plain_stage_brief(self):
        self.assertEqual(_match("WP-BUILD-ULT-S3q.md"), ("S3", "q"))

    def test_suffixed_stage_brief(self):
        self.assertEqual(_match("WP-BUILD-ULT-S3q-gpu.md"), ("S3", "q"))
        self.assertEqual(_match("WP-BUILD-ULT-S2p-a.b.md"), ("S2", "p"))

    def test_unrelated_name_not_matched(self):
        self.assertIsNone(_match("WP-BUILD-ULT-S3x.md"))
        self.assertIsNone(_match("WP-BUILD-ULT.md"))


if __name__ == "__main__":
    unittest.main()
