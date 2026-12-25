# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The four Build+ULT stage-brief name matchers must agree on every name."""
import importlib.util
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / ".laiath" / "scripts"))
import task_types  # noqa: E402
import ult_rows  # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO / ".claude" / "hooks"))
    spec.loader.exec_module(mod)
    return mod


ACCEPT = ["WP-BUILD-ULT.md", "WP-BUILD-ULT-2.md", "WP-BUILD-ULT-S3q-gpu.md", "WP-BUILD-ULT-S3q-gpu-x.md"]
REJECT = ["WP-BUILD-ULTX.md", "WP1.md", "WP-BUILD-ULT-.md"]


class StageBriefParity(unittest.TestCase):
    def test_parity(self):
        tests_gate = _load("implement_tests_gate_parity", ".claude/hooks/implement-tests-gate.py")
        dispatch_gate = _load("implement_dispatch_gate_parity", ".claude/hooks/implement-dispatch-gate.py")
        matchers = {
            "tests_gate": tests_gate.STAGE_RE.match,
            "dispatch_gate": dispatch_gate.STAGE_BRIEF_RE.match,
            "ult_rows": ult_rows.STAGE_RE.match,
        }
        for name in ACCEPT:
            for who, m in matchers.items():
                self.assertTrue(m(name), f"{who} rejects {name}")
            self.assertEqual(bool(task_types.brief_session(name)), "-S3q-" in name, name)
        for name in REJECT:
            for who, m in matchers.items():
                self.assertFalse(m(name), f"{who} accepts {name}")
            self.assertIsNone(task_types.brief_session(name), name)


if __name__ == "__main__":
    unittest.main()
