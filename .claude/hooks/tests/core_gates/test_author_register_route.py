#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
claim-author-register-gate.py `decide`: the `dispatch-unintercepted` escape (F3-T, FD4).

An author whose `claim-audit-dispatcher` call was launched but never intercepted (a `child_launched` row, no `declared` row, no refusal row) is
allowed to stop with the reason `dispatch-unintercepted`; the claim-author-hold hook then takes the claims from its final return block. An author
whose dispatcher call was refused (a counted `reg_denied` row) is still blocked, because it must repeat a corrected call.

Run with:
    python3 .claude/hooks/tests/core_gates/test_author_register_route.py
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_author_register_route.py

No external dependencies -- stdlib only.
"""

from __future__ import annotations

import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # tests/ dir holding _hookharness

from _hookharness import load_hook  # noqa: E402

OWNER = "s1:a1"


GATE = load_hook("claim-author-register-gate.py")
PAYLOAD = {"session_id": "s1", "agent_id": "a1", "agent_type": "plan"}


def _launch_row():
    return {"v": 1, "seq": 1, "kind": "child_launched", "owner": OWNER, "at": 1000.0,
            "data": {"child_type": "claim-audit-dispatcher", "tool": "Agent"}}


class RegisterGateRoute(unittest.TestCase):
    def test_unintercepted_dispatch_allows_with_reason(self):
        rows = [_launch_row()]
        self.assertEqual(GATE.decide(dict(PAYLOAD), HERE, rows, ""), ("allow", "dispatch-unintercepted"))

    def test_counted_register_denial_blocks(self):
        rows = [{"v": 1, "seq": 1, "kind": "reg_denied", "owner": OWNER, "at": 1000.0, "data": {"kind": "header"}}]
        verdict, _reason = GATE.decide(dict(PAYLOAD), HERE, rows, "")
        self.assertEqual(verdict, "block")

    def test_counted_register_denial_after_a_launch_still_blocks(self):
        rows = [_launch_row(), {"v": 1, "seq": 2, "kind": "reg_denied", "owner": OWNER, "at": 1001.0, "data": {"kind": "header"}}]
        verdict, _reason = GATE.decide(dict(PAYLOAD), HERE, rows, "")
        self.assertEqual(verdict, "block")


def _combo_row():
    return {"v": 1, "seq": 2, "kind": "hook_gap", "owner": OWNER, "at": 1000.5,
            "data": {"kind": "combo_unproved", "combo": "subagent:Agent"}}


def _write_line(path):
    """One transcript line: a Write tool_use of the claim file `path`."""
    return json.dumps({"message": {"content": [{"type": "tool_use", "name": "Write", "input": {"file_path": path}}]}}) + "\n"


OUTSIDE = os.path.join(os.path.dirname(HERE), "claims", "plan-x.yaml")                       # relpath from HERE: `../claims/plan-x.yaml`
INSIDE_BAD = os.path.join(HERE, ".laiath", "tasks", "t1", "claims", "red-team-x.yaml")       # inside HERE, prefix of another agent


class OutsideRootClaimFileRelease(unittest.TestCase):
    """A claim file outside the repo root is refused every time; the second stop with the same problem is handed to main."""

    def _first_block(self, text):
        """The first stop through `decide`, and the hold_block row `main` writes for it (the key is `_block_key([[], reason])`)."""
        rows = [_launch_row(), _combo_row()]
        verdict, reason = GATE.decide(dict(PAYLOAD), HERE, rows, text)
        key = GATE._block_key([[], reason]) if verdict == "block" else None
        prior = {"v": 1, "seq": 3, "kind": "hold_block", "owner": OWNER, "at": 1001.0,
                 "data": {"n": 1, "kind": "register-gate", "claims": [], "key": key}}
        return verdict, reason, rows + [prior]

    # HOOK-CHANGE-TRIAGE 2026-11-28: claim-author-register-gate.py a repeated outside-root claims-yaml problem hands off;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: the author was blocked five stops for a path it cannot fix;
    # action: hook fixed.
    def test_a_first_stop_with_an_outside_root_path_blocks(self):
        verdict, reason, _rows = self._first_block(_write_line(OUTSIDE))
        self.assertEqual(verdict, "block")
        self.assertIn("claims-yaml-prefix", reason)

    # HOOK-CHANGE-TRIAGE 2026-11-28: claim-author-register-gate.py a repeated outside-root claims-yaml problem hands off;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: the repeated outside-root claims-yaml refusal; action: hook fixed.
    def test_b_second_stop_with_the_same_problem_is_handed_to_main(self):
        text = _write_line(OUTSIDE)
        _v, _reason, rows = self._first_block(text)
        self.assertEqual(GATE.decide(dict(PAYLOAD), HERE, rows, text), ("allow", "needs-main"))
        self.assertEqual(GATE._unintercepted(HERE, rows, OWNER, text, payload=dict(PAYLOAD)), ("allow", "needs-main"))

    # HOOK-CHANGE-TRIAGE 2026-11-28: claim-author-register-gate.py a repeated outside-root claims-yaml problem hands off;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: the repeated outside-root claims-yaml refusal; action: hook fixed.
    def test_c_mixed_problem_set_at_the_second_stop_still_blocks(self):
        outside_only = _write_line(OUTSIDE)
        _v, _reason, rows = self._first_block(outside_only)             # the prior block carries the outside-only key
        mixed = _write_line(OUTSIDE) + _write_line(INSIDE_BAD)
        verdict, _r = GATE._unintercepted(HERE, rows, OWNER, mixed, payload=dict(PAYLOAD))
        self.assertEqual(verdict, "block")
        self.assertNotEqual(GATE.decide(dict(PAYLOAD), HERE, rows, mixed), ("allow", "needs-main"))
        _v2, _reason2, rows_mixed = self._first_block(mixed)            # even with the mixed set's own prior block
        verdict2, _r2 = GATE._unintercepted(HERE, rows_mixed, OWNER, mixed, payload=dict(PAYLOAD))
        self.assertEqual(verdict2, "block")

    # HOOK-CHANGE-TRIAGE 2026-11-28: claim-author-register-gate.py a repeated outside-root claims-yaml problem hands off;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: the repeated outside-root claims-yaml refusal; action: hook fixed.
    def test_d_inside_root_prefix_error_at_the_second_stop_still_blocks(self):
        text = _write_line(INSIDE_BAD)
        verdict, _reason, rows = self._first_block(text)
        self.assertEqual(verdict, "block")
        verdict2, _r = GATE._unintercepted(HERE, rows, OWNER, text, payload=dict(PAYLOAD))
        self.assertEqual(verdict2, "block")
        self.assertNotEqual(GATE.decide(dict(PAYLOAD), HERE, rows, text), ("allow", "needs-main"))


if __name__ == "__main__":
    unittest.main()
