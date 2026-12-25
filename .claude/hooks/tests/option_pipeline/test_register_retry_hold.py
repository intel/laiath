#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Register retry hold: a held Stop chain whose retry still ends the turn gets ONE more hold while the task register holds P0/P1 entries
(interactive only, never headless, never for an unreported result); `register_open_state` fails open.

Run with: python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_register_retry_hold.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import LIB  # noqa: E402

FAKE_ENTRIES = (
    "def complete(tf, sf=None):\n"
    "    return {'ok': False, 'untriaged': [], 'notes': [], 'holding': [%s]}\n")


def _base(holding):
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, ".laiath", "scripts"))
    os.makedirs(os.path.join(d, "task"))
    with open(os.path.join(d, ".laiath", ".current-task"), "w") as fh:
        fh.write("task")
    with open(os.path.join(d, "task", "entries.jsonl"), "w") as fh:
        fh.write("")
    with open(os.path.join(d, ".laiath", "scripts", "entries.py"), "w") as fh:
        fh.write(FAKE_ENTRIES % holding)
    return d


def _an(open_state=True, register=None, unreported=None, key="k-open"):
    an = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": "u-1", "features": [],
          "register_open": register}
    if open_state:
        an["open_state"] = {"key": key, "summary": "open items"}
    if unreported:
        an["unreported"] = {"key": "k-unrep", "summary": "unreported"}
    return an


REG = {"ids": ["I7 P0"], "summary": "1 open register entry: I7 P0"}


class RegisterOpenState(unittest.TestCase):
    def test_hot_entries(self):
        b = _base("{'id':'I7','prio':'P0','status':'open','reason':''},{'id':'I2','prio':'P2','status':'open','reason':''}")
        r = LIB.register_open_state(b, "sid")
        self.assertEqual(r["ids"], ["I7 P0"])

    def test_only_p2_or_closed(self):
        b = _base("{'id':'I2','prio':'P2','status':'open','reason':''},{'id':'I3','prio':'P1','status':'closed','reason':'no-evidence'}")
        self.assertIsNone(LIB.register_open_state(b, "sid"))

    def test_missing_pieces_fail_open(self):
        self.assertIsNone(LIB.register_open_state(tempfile.mkdtemp(), "sid"))
        self.assertIsNone(LIB.register_open_state(None))
        b = _base("")
        os.remove(os.path.join(b, "task", "entries.jsonl"))
        self.assertIsNone(LIB.register_open_state(b, "sid"))

    def test_broken_entries_module_fails_open(self):
        b = _base("")
        with open(os.path.join(b, ".laiath", "scripts", "entries.py"), "w") as fh:
            fh.write("raise RuntimeError('x')\n")
        self.assertIsNone(LIB.register_open_state(b, "sid"))


class RetryHold(unittest.TestCase):
    def _seq(self, an, headless=False, n=3):
        st = LIB.empty_state()
        out = []
        for i in range(n):
            an = dict(an, open_state={"key": "k%d" % i, "summary": "s"}) if an.get("open_state") else an
            if an.get("unreported"):
                an = dict(an, unreported={"key": "u%d" % i, "summary": "u"})
            r = LIB.stop_decide(st, an, headless, i > 0, False)
            out.append((r["action"], r["released_by"]))
        return out, st

    # HOOK-CHANGE-TRIAGE 2026-12-09 chain release with open state and no tool: _option_pipeline.py stop_decide no-progress hold (NOPROG_CAP=2) adds holds before the chain release;
    # failure was the old expected sequences; verdict: STALE-EXPECTATION; evidence: plan-lite.md R2 and test_stop_release_paths.py D2 cases;
    # action: expected sequences updated in this file (register, no-register and headless tests), release still ends in "chain", no assertion dropped.
    def test_register_gives_one_extra_hold_then_chain_release(self):
        out, _ = self._seq(_an(register=REG), n=5)
        # after the register hold, two no-progress holds (no tool ran, open state) precede the chain release
        self.assertEqual(out, [("block", "none")] * 4 + [("allow", "chain")])

    def test_extra_hold_text_names_register(self):
        st = LIB.empty_state()
        LIB.stop_decide(st, _an(register=REG, key="a"), False, False, False)
        r = LIB.stop_decide(st, _an(register=REG, key="b"), False, True, False)
        self.assertEqual(r["action"], "block")
        self.assertEqual(r["violation"]["register"], REG["summary"])

    def test_no_register_keeps_old_release(self):
        out, _ = self._seq(_an(register=None), n=4)
        # two no-progress holds, then the old chain release
        self.assertEqual(out, [("block", "none"), ("block", "none"), ("block", "none"), ("allow", "chain")])

    def test_headless_unchanged(self):
        out, _ = self._seq(_an(register=REG), headless=True, n=4)
        self.assertEqual(out[1][0], "block")      # no-progress hold, not the register hold
        self.assertEqual(out[3], ("allow", "chain"))

    def test_unreported_kind_unchanged(self):
        out, _ = self._seq(_an(open_state=False, register=REG, unreported=True))
        self.assertEqual(out, [("block", "none"), ("allow", "chain"), ("allow", "chain")])

    def test_clean_retry_allows(self):
        st = LIB.empty_state()
        LIB.stop_decide(st, _an(register=REG, key="a"), False, False, False)
        r = LIB.stop_decide(st, _an(open_state=False, register=REG), False, True, False)
        self.assertEqual(r["action"], "allow")

    def test_fresh_chain_resets_retry(self):
        st = LIB.empty_state()
        LIB.stop_decide(st, _an(register=REG, key="a"), False, False, False)
        LIB.stop_decide(st, _an(register=REG, key="b"), False, True, False)
        r = LIB.stop_decide(st, _an(register=REG, key="c"), False, False, False)   # wake-up Stop: new chain
        self.assertEqual(r["action"], "block")
        r = LIB.stop_decide(st, _an(register=REG, key="d"), False, True, False)
        self.assertEqual(r["action"], "block")               # retry hold available again


if __name__ == "__main__":
    unittest.main()
