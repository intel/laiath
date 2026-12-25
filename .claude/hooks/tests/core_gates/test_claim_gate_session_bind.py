#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Per-session claim-gate bypass: a `<slice>:<expiry>:<sid>` line switches a gate off for that session only; an unbound
or old two-field line stays checkout-wide (`_claim_ledger.kill_switch_write/kill_switch_eval`, `claim_funnel.flag`).

Run with:
    python3 .claude/hooks/tests/core_gates/test_claim_gate_session_bind.py -v
"""
# HOOK-CHANGE-TRIAGE 2026-12-21: new test_claim_gate_session_bind.py, no older assertion changed; verdict: ADDED;
# evidence: task 12-21-task-isolation-worktree WP9 contract (session-bound bypass line).
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
HOOKS = os.path.dirname(os.path.dirname(HERE))
if HOOKS not in sys.path:
    sys.path.insert(0, HOOKS)
SCRIPTS = os.path.join(os.path.dirname(HOOKS), "..", ".laiath", "scripts")
SCRIPTS = os.path.abspath(SCRIPTS)
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import _claim_ledger as L  # noqa: E402


class SessionBind(unittest.TestCase):
    def setUp(self):
        base = os.path.abspath(os.path.join(HOOKS, "..", "..", ".laiath", "tmp"))
        os.makedirs(base, exist_ok=True)
        self.td = tempfile.TemporaryDirectory(dir=base)
        self.root = self.td.name
        self.env = {}  # no CLAIM_GATE_BYPASS
        self.now = time.time()

    def tearDown(self):
        self.td.cleanup()

    def off(self, sl, sid):
        return L.kill_switch_eval(self.root, sl, self.now, self.env, sid=sid)[0]

    def test_bound_line_only_for_its_sid(self):
        line = L.kill_switch_write(self.root, "S4", 30, self.now, sid="sess-A")
        # HOOK-CHANGE-TRIAGE 2026-12-21: session-bound kill switch; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_claim_ledger.py; action: coverage added with the commit.
        self.assertTrue(line.endswith(":sess-A"))
        self.assertTrue(self.off("S4", "sess-A"))
        self.assertFalse(self.off("S4", "sess-B"))
        self.assertFalse(self.off("S4", None))
        self.assertFalse(self.off("S5", "sess-A"))  # other slice stays on

    def test_unbound_and_old_two_field_line_stay_checkout_wide(self):
        path = os.path.join(self.root, ".laiath", ".claim-gates-off")
        os.makedirs(os.path.dirname(path))
        with open(path, "w") as f:
            f.write("S1:%d\n" % int(self.now + 600))
        L.kill_switch_write(self.root, "S2", 10, self.now)  # unbound writer form
        # HOOK-CHANGE-TRIAGE 2026-12-21: session-bound kill switch; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_claim_ledger.py; action: coverage added with the commit.
        for sid in ("sess-A", "sess-B", None):
            self.assertTrue(self.off("S1", sid))
            self.assertTrue(self.off("S2", sid))

    def test_bound_and_unbound_lines_of_one_slice_coexist(self):
        L.kill_switch_write(self.root, "S3", 10, self.now, sid="sess-A")
        L.kill_switch_write(self.root, "S3", 10, self.now, sid="sess-B")
        L.kill_switch_write(self.root, "S3", 10, self.now, sid="sess-A")  # replaces only A's line
        with open(os.path.join(self.root, ".laiath", ".claim-gates-off")) as f:
            lines = [x for x in f.read().splitlines() if x]
        # HOOK-CHANGE-TRIAGE 2026-12-21: session-bound kill switch; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_claim_ledger.py; action: coverage added with the commit.
        self.assertEqual(len(lines), 2)
        self.assertTrue(self.off("S3", "sess-A") and self.off("S3", "sess-B"))
        self.assertFalse(self.off("S3", "sess-C"))

    def test_bad_bound_sid_is_invalid_and_ignored(self):
        path = os.path.join(self.root, ".laiath", ".claim-gates-off")
        os.makedirs(os.path.dirname(path))
        with open(path, "w") as f:
            f.write("S4:%d:bad sid!\n" % int(self.now + 600))
        off, _why, wanted = L.kill_switch_eval(self.root, "S4", self.now, self.env, sid="bad sid!")
        # HOOK-CHANGE-TRIAGE 2026-12-21: session-bound kill switch; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_claim_ledger.py; action: coverage added with the commit.
        self.assertFalse(off)
        self.assertEqual(wanted[0][1]["kind"], "flag-invalid")

    def test_flag_binds_current_session_and_all_sessions_unbinds(self):
        import claim_funnel as CF
        saved = {k: os.environ.pop(k, None) for k in CF._SESSION_ENV}
        os.environ["CLAUDE_CODE_SESSION_ID"] = "sess-env"
        try:
            self.assertEqual(CF._current_session(), "sess-env")
            CF.flag(self.root, "S6", 5, self.now, sid=CF._current_session())
            CF.flag(self.root, "S7", 5, self.now, sid=None)
        finally:
            os.environ.pop("CLAUDE_CODE_SESSION_ID", None)
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v
        # HOOK-CHANGE-TRIAGE 2026-12-21: session-bound kill switch; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .laiath/scripts/claim_funnel.py; action: coverage added with the commit.
        self.assertTrue(self.off("S6", "sess-env"))
        self.assertFalse(self.off("S6", "other"))
        self.assertTrue(self.off("S7", "other"))

    def test_odd_raw_sid_is_sanitized_not_raised(self):
        line = L.kill_switch_write(self.root, "S4", 5, self.now, sid="a b/c!")
# HOOK-CHANGE-TRIAGE 2026-12-21: odd sid sanitized as the reader does; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_claim_ledger.py kill_switch_write; action: coverage added with the commit.
        self.assertTrue(line.endswith(":a_b_c_"))
        self.assertTrue(self.off("S4", "a b/c!"))
        self.assertFalse(self.off("S4", "other"))

    def test_payload_sid_binds_eval_without_env(self):
        L.kill_switch_write(self.root, "S5", 5, self.now, sid="sess-P")
        sid = L.payload_sid({"session_id": "sess-P"})
# HOOK-CHANGE-TRIAGE 2026-12-21: payload sid reaches kill_switch_eval; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_claim_ledger.py payload_sid; action: coverage added with the commit.
        self.assertEqual(sid, "sess-P")
        self.assertTrue(self.off("S5", sid))
        self.assertFalse(self.off("S5", L.payload_sid({"session_id": "sess-Q"})))

    def test_notice_scan_honours_bound_lines(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("ksn", os.path.join(HOOKS, "kill-switch-notice.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        text = "S4:%d:sess-A\nS5:%d:sess-B\nS6:%d\n" % ((int(self.now) + 600,) * 3)
        act, over, _sk = m.scan(text, self.now, 14400, L._slice_token_ok, 32, "sess-A")
# HOOK-CHANGE-TRIAGE 2026-12-21: notice hook parses the third sid field; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/kill-switch-notice.py scan; action: coverage added with the commit.
        self.assertEqual(sorted(act), ["S4", "S6"])
        self.assertEqual(over, [])
        self.assertEqual(sorted(m.scan(text, self.now, 14400, L._slice_token_ok, 32, "sess-B")[0]), ["S5", "S6"])


if __name__ == "__main__":
    unittest.main()
