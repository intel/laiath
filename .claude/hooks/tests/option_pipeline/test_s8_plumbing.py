#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
S8 announced-step plumbing tests: event schema, embedded copy, state defaults, stop_reason, violation_stage, and selfcheck model.

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_s8_plumbing.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_s8_plumbing.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
SELFCHECK_DIR = os.path.join(HERE, "selfcheck")
for _p in (TESTS_DIR, HERE, SELFCHECK_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import CHK, LIB, SCHEMA_DIR  # noqa: E402
import selfcheck_model as M  # noqa: E402


class S8PlumbingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(SCHEMA_DIR, "event.schema.json"), encoding="utf-8") as fh:
            cls.event_schema = json.load(fh)

    def test_event_schema_accepts_s8_row(self):
        key = hashlib.sha1(b"Next I will run the lint.").hexdigest()
        for action, released_by, block_n, outcome in (
            ("block", "none", 1, "announced-step"),
            ("allow", "cap", 1, "announced-step-released"),
            ("allow", "chain", 0, "announced-step-released"),
            ("allow", "none", 0, "announced-step-live-unknown"),
        ):
            ev = LIB.make_event(
                "sess-s8",
                "Stop",
                "S8",
                action,
                released_by,
                block_n=block_n,
                session_ceiling=0,
                matched_features=("announced_step",),
                outcome=outcome,
                key=key,
            )
            self.assertEqual(LIB.check_event(ev), [], (action, released_by, outcome))
            self.assertEqual(CHK.check(ev, self.event_schema, self.event_schema, "event.schema.json"), [], outcome)

        # make_event rejects code/turn kwargs; schema enforces additionalProperties=false, Stop-only S8, and <=64 char limits
        with self.assertRaises(TypeError):
            LIB.make_event("sess-s8", "Stop", "S8", "block", "none", code="S8", turn=1)

        bad_extra = copy.deepcopy(LIB.make_event("sess-s8", "Stop", "S8", "allow", "none", key=key, outcome="announced-step"))
        bad_extra["turn"] = 1
        self.assertTrue(CHK.check(bad_extra, self.event_schema, self.event_schema, "event.schema.json"))

        bad_surface = LIB.make_event("sess-s8", "AUQ", "S8", "allow", "none", key=key, outcome="announced-step")
        self.assertTrue(CHK.check(bad_surface, self.event_schema, self.event_schema, "event.schema.json"))

        long_ev = LIB.make_event(
            "sess-s8",
            "Stop",
            "S8",
            "allow",
            "none",
            key="k" * 80,
            outcome="o" * 80,
        )
        self.assertEqual(len(long_ev["key"]), 64)
        self.assertEqual(len(long_ev["outcome"]), 64)
        self.assertEqual(CHK.check(long_ev, self.event_schema, self.event_schema, "event.schema.json"), [])

    def test_embedded_schema_copy_equals_file(self):
        self.assertEqual(LIB.SCHEMAS["event"], self.event_schema)
        self.assertIn("S8", self.event_schema["properties"]["stage"]["enum"])
        stop_then = next(
            clause["then"]["properties"]["stage"]["enum"]
            for clause in self.event_schema["allOf"]
            if clause.get("if", {}).get("properties", {}).get("surface", {}).get("const") == "Stop"
        )
        self.assertIn("S8", stop_then)

    def test_state_s8_fields_default_and_validate(self):
        st = LIB.empty_state()
        self.assertEqual(st["session"]["s8_stop_blocks"], 0)
        self.assertIs(st["s8_chain_blocked"], False)
        self.assertEqual(LIB.validate_state(st), (True, ""))

        for bad_val in (-1, 1001, True, "0", None):
            bad = copy.deepcopy(st)
            bad["session"]["s8_stop_blocks"] = bad_val
            self.assertFalse(LIB.validate_state(bad)[0], bad_val)

        for bad_flag in (0, 1, "false", None):
            bad = copy.deepcopy(st)
            bad["s8_chain_blocked"] = bad_flag
            self.assertFalse(LIB.validate_state(bad)[0], bad_flag)

        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "gate"), exist_ok=True)
            st["session"]["s8_stop_blocks"] = 2
            st["s8_chain_blocked"] = True
            LIB.write_state(tmp, "sess-s8", st)
            loaded, status = LIB.read_state(tmp, "sess-s8")
            self.assertEqual(status, "ok")
            self.assertEqual(loaded, st)

    def test_old_state_file_loads_without_s8_fields(self):
        old = {
            "v": 1,
            "session": {"blocks": 1, "stop_blocks": 2, "pipeline_releases": 0},
            "lineage_blocks": {},
            "lineage_releases": {},
            "stop_keys": {"S5:k": 1},
            "chain_blocked": True,
            "s3b_blocked": False,
            "decision_records": 0,
            "scope": {
                "marker": "u-1",
                "tool_use_total": 3,
                "subagent_returns_total": 0,
                "sub_offsets": {},
                "ret_decision": False,
                "prose_total": 0,
                "choice_total": 0,
                "ledger_pos": 0,
            },
            "decisions": {},
        }
        self.assertEqual(LIB.validate_state(old), (True, ""))
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "gate"), exist_ok=True)
            with open(LIB.state_path(tmp, "sess-old"), "w", encoding="utf-8") as fh:
                json.dump(old, fh)
            loaded, status = LIB.read_state(tmp, "sess-old")
            self.assertEqual(status, "ok")
            self.assertEqual(loaded["session"]["blocks"], 1)
            self.assertEqual(loaded["session"]["stop_blocks"], 2)
            self.assertEqual(loaded["session"]["s8_stop_blocks"], 0)
            self.assertIs(loaded["chain_blocked"], True)
            self.assertIs(loaded["s8_chain_blocked"], False)

    def test_violation_stage_s8(self):
        self.assertEqual(LIB.violation_stage({"code": "S8"}), "S8")
        self.assertEqual(LIB.violation_stage({"code": "S5"}), "S5")
        self.assertEqual(LIB.violation_stage({"code": "S3b"}), "S3b")
        self.assertEqual(LIB.violation_stage({"code": "V3"}), "S3")
        self.assertEqual(LIB.violation_stage({"code": "V4"}), "S3")

    def test_stop_reason_s8_text(self):
        want = ("run the step now with a tool call, or rewrite the closing line as a result plus a live agent or task id "
                "(no \"I'll\", no open to-do)")
        self.assertEqual(LIB._FIX["S8"], want)
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"CLAUDE_PROJECT_DIR": tmp}):
                short = LIB.stop_reason(
                    {"code": "S8", "key": "abc123", "sentence": "Next I will run the lint.", "lineage": None, "tier": None, "errors": []}
                )
                long_txt = LIB.stop_reason(
                    {"code": "S8", "key": "def456", "line": "Next I will " + ("x " * 150), "lineage": None, "tier": None, "errors": []}
                )
        for txt in (short, long_txt):
            self.assertIn("Stop check S8", txt)
            self.assertIn(want, txt)
            self.assertIn("RULE RC1: ", txt)

    def test_selfcheck_model_s8_counters_separate(self):
        m = M.Model()
        sid = "sc-s8"
        turn_s8 = lambda k: {"entries": [], "final": {"lines": [], "blocks": [], "prose": 0, "announce": k}}

        # Interactive S8 blocks without touching stop_blocks or chain_blocked
        e1 = m.stop(sid, False, turn_s8("k1"), active=False, bg=False)
        self.assertTrue(e1.block)
        self.assertEqual(e1.code, "S8")
        self.assertIn(("S8", "block", "none", "announced-step"), e1.events)
        st = m.st(sid)
        self.assertEqual(st["session"]["s8_stop_blocks"], 1)
        self.assertIs(st["s8_chain_blocked"], True)
        self.assertEqual(st["session"]["stop_blocks"], 0)
        self.assertIs(st["chain_blocked"], False)

        # While s8_chain_blocked is True, another S8 releases by chain, but S5 still blocks on its own counters
        e2 = m.stop(sid, False, turn_s8("k2"), active=True, bg=False)
        self.assertFalse(e2.block)
        self.assertEqual(e2.released_by, "chain")
        self.assertIn(("S8", "allow", "chain", "announced-step-released"), e2.events)

        turn_s5 = {"entries": [], "final": {"lines": [{"kind": "q", "trig": True, "endq": True, "key": "q1"}], "blocks": [], "prose": 0}}
        e3 = m.stop(sid, False, turn_s5, active=True, bg=False)
        self.assertTrue(e3.block)
        self.assertEqual(e3.code, "S5")
        self.assertEqual(st["session"]["stop_blocks"], 1)
        self.assertIs(st["chain_blocked"], True)
        self.assertEqual(st["session"]["s8_stop_blocks"], 1)

        # active=False resets both chain flags; hitting STOP_SESSION_CAP on stop_blocks still lets S8 block (S8 has no session cap)
        st["session"]["stop_blocks"] = M.STOP_SESSION_CAP
        e4 = m.stop(sid, True, turn_s8("k3"), active=False, bg=False)
        e5 = m.stop(sid, False, turn_s8("k4"), active=False, bg=False)
        self.assertTrue(e4.block)
        self.assertTrue(e5.block)
        self.assertEqual(st["session"]["s8_stop_blocks"], 3)
        self.assertEqual(st["session"]["stop_blocks"], M.STOP_SESSION_CAP)

        # a fourth distinct S8 key still blocks (no session cap)
        e6 = m.stop(sid, False, turn_s8("k5"), active=False, bg=False)
        self.assertTrue(e6.block)
        self.assertIn(("S8", "block", "none", "announced-step"), e6.events)


if __name__ == "__main__":
    unittest.main(verbosity=2)
