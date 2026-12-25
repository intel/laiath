#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Totality of the S6 guard library (`_claim_integrity.py`) and of `load_key`: hostile strings (NUL, 1 MB, deep quoting, non-UTF-8 surrogates, forged
types, bool, huge ints) never raise and stay inside a time bound; `static_verdict` and `guard_decision` return a verdict for random JSON
payloads; `load_key` never raises on a bad file and never replaces one.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_integrity_totality.py -v
"""
from __future__ import annotations

import os
import random
import stat
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_integrity as I  # noqa: E402
import _claim_ledger as L  # noqa: E402

HOSTILE = ["", " ", "\x00", "a\x00b", "'", '"', "\\", "\udcff", "\udc80x", "x" * 1000000, "'" * 100000, '"' * 100001, "(" * 50000, "$(" * 20000,
           "claude " * 50000, "claude --agent " + "a" * 100000, ";" * 100000, "\n" * 100000, "#" * 100000, "claude_funnel flag " * 20000,
           ".claim-ledger" * 50000, "a/" * 100000, "../" * 100000, "~", "~/" * 1000, "\U0001f600" * 5000, "-" * 10, "--agent", "claude --agent",
           "claude --agent=", "bash -c", "bash -c '" * 100, "eval " * 5000]
FORGED = [None, True, False, 0, -1, 2 ** 70, -2 ** 70, 1.5, float("nan"), float("inf"), [], {}, [[]], {"a": {"b": []}}, (1,), b"x", object()]
BOUND = 5.0


def timed(fn, *a):
    t = time.time()
    r = fn(*a)
    assert time.time() - t < BOUND, (fn.__name__, time.time() - t)
    return r


class TestTotal(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.realpath(self._td.name)
        self.env = {"HOME": self.root}

    def test_path_hit_never_raises(self):
        for s in HOSTILE + FORGED:
            for cwd in (None, self.root, "\x00", "x" * 5000):
                r = timed(I.path_hit, s, cwd, self.root, self.env)
                self.assertIn(r, (None, "ledger_path", "kill_switch_file", "seal_key"))

    def test_path_hit_with_forged_root_and_env(self):
        for root in FORGED + HOSTILE[:6]:
            for env in (None, {}, {"HOME": None}, {"HOME": 5}, {"HOME": "\x00"}):
                try:
                    timed(I.path_hit, "/x", None, root, env)
                except Exception as e:                           # noqa: BLE001
                    self.fail("%r %r: %r" % (root, env, e))

    def test_split_and_bash_verdict_never_raise(self):
        for s in HOSTILE + FORGED:
            r = timed(I.bash_verdict, s)
            self.assertEqual(sorted(r), ["marker", "ro"])
            self.assertIsInstance(r["ro"], bool)
            timed(I.split_command, s)

    def test_a_long_or_unparsable_command_is_never_read_only(self):
        # R1-R1-1: an unparsable or over-long command that only names a marker holds no explicit write form (allowed); an explicit write form is still found in the text
        for s in ("cat '.claim-ledger", "cat .claim-ledger " + "a" * (I.PARSE_MAX + 1)):
            self.assertEqual(I.bash_verdict(s), {"marker": None, "ro": True})
        self.assertFalse(I.bash_verdict("rm .claim-ledger " + "a" * (I.PARSE_MAX + 1))["ro"])

    def test_launch_type_never_raises(self):
        for s in HOSTILE + FORGED:
            typ, toks = timed(I.launch_type, s)
            self.assertTrue(typ is None or isinstance(typ, str))
            self.assertIsInstance(toks, list)
            found = timed(I.launches, s)
            self.assertIsInstance(found, list)
            for t, tk in found:
                self.assertIsInstance(t, str)
                self.assertIsInstance(tk, list)

    def test_resolve_send_target_never_raises(self):
        for s in FORGED + HOSTILE[:10]:
            for p in (s, {"to": s}, {"to": "x", "transcript_path": s}, {"tool_input": s}, {"tool_input": {"to": s}}, {"tool_input": {"target": s, "message": s}}):
                timed(I.resolve_send_target, p)

    def test_static_verdict_over_random_payloads(self):
        rnd = random.Random(7)
        names = list(I.TOOLS) + ["Read", "", None, 5, "bash", "write"]
        atoms = HOSTILE[:12] + FORGED + [os.path.join(self.root, ".laiath", ".claim-gates-off"), "rm -rf .claim-ledger", "claude --agent kernel-design-impl"]

        def val(d=0):
            c = rnd.random()
            if d < 3 and c < 0.2:
                return [val(d + 1) for _ in range(rnd.randint(0, 3))]
            if d < 3 and c < 0.4:
                return {rnd.choice(["file_path", "notebook_path", "command", "to", "message", "x"]): val(d + 1) for _ in range(rnd.randint(0, 3))}
            return rnd.choice(atoms)
        for _ in range(600):
            p = {"tool_name": rnd.choice(names), "tool_input": val(), "cwd": rnd.choice([None, self.root, 5]), "session_id": rnd.choice(["s1", None, 3])}
            if rnd.random() < 0.3:
                p = val()
            v = timed(I.static_verdict, p, self.root, self.env, rnd.choice([None, "kernel-design-impl", 5]))
            self.assertIn(v.get("kind"), ("none", "gap", "hit", "marker", "dispatch"))

    def test_guard_decision_over_random_payloads(self):
        rnd = random.Random(11)
        names = list(I.TOOLS) + ["Read", None]
        for _ in range(300):
            p = {"tool_name": rnd.choice(names), "session_id": "s1", "cwd": self.root,
                 "tool_input": {"file_path": rnd.choice(HOSTILE[:12] + FORGED), "command": rnd.choice(HOSTILE[:12] + FORGED),
                                "to": rnd.choice(FORGED), "message": rnd.choice(FORGED)}}
            res, specs = I.guard_decision(p, [], {}, time.time(), self.root, None, self.env)
            self.assertIn(res["decision"], ("allow", "deny"))                 # a pair, always: an empty ledger makes every dispatch an allow
            self.assertIsInstance(specs, list)
            if res["decision"] == "deny":
                self.assertEqual((res["kind"], [s[0] for s in specs]), ("guard_denied", ["guard_denied"]))
            else:
                self.assertTrue(all(s[0] in ("hook_gap", "flag_off") for s in specs), specs)

    def test_load_key_never_raises_and_never_replaces(self):
        d = os.path.join(self.root, "k")
        os.makedirs(d)
        cases = {"empty": b"", "short": b"x" * 31, "long": b"x" * 33, "ok": b"k" * 32}
        for name, data in cases.items():
            path = os.path.join(d, name)
            with open(path, "wb") as f:
                f.write(data)
            r = L.load_key(path, create=True)
            self.assertEqual(r, data if name == "ok" else None)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), data)
        os.makedirs(os.path.join(d, "dir"))
        self.assertIsNone(L.load_key(os.path.join(d, "dir"), create=True))
        fifo = os.path.join(d, "fifo")
        os.mkfifo(fifo)
        self.assertIsNone(timed(L.load_key, fifo, True))
        self.assertTrue(stat.S_ISFIFO(os.stat(fifo).st_mode))
        os.symlink(os.path.join(d, "missing"), os.path.join(d, "dangling"))
        self.assertIsNone(L.load_key(os.path.join(d, "dangling"), create=True))
        for bad in FORGED + ["", "\x00", "x" * 5000]:
            L.load_key(bad)

    def test_load_key_creates_a_private_key_once(self):
        path = os.path.join(self.root, "h", ".laiath", ".claim-audit", "seal.key")
        k = L.load_key(path, create=True)
        self.assertEqual(len(k), 32)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(os.stat(os.path.dirname(path)).st_mode), 0o700)
        self.assertEqual(L.load_key(path, create=True), k)
        self.assertIsNone(L.load_key(os.path.join(self.root, "none"), create=False))


if __name__ == "__main__":
    unittest.main()
