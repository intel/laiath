#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
DA-4: a claim ledger survives a byte-identical move of its directory. Rows are sealed over their content, not
over their path, so after the workflow directory is renamed (or the ledger dir is copied to another project
root) `read_rows` reports no problem and `verify_seals` reports none. Positive control: one flipped byte in the
moved ledger file is reported.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_ledger_move.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_ledger_move.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, SEAL_KEY_ENV, own_seal_key_placement  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

SESSION = "s1"


class LedgerMove(unittest.TestCase):
    def setUp(self):
        own_seal_key_placement(self)            # this test places its own key; the harness default key is dropped and restored
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        base = os.path.realpath(self._td.name)
        self.a = os.path.join(base, "a")
        self.b = os.path.join(base, "b")
        for r in (self.a, self.b):
            os.makedirs(r)
        key_dir = os.path.join(base, "keys")
        os.makedirs(key_dir)
        key = os.path.join(key_dir, "seal.key")
        fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)
        try:
            os.write(fd, os.urandom(32))
        finally:
            os.close(fd)
        os.environ[SEAL_KEY_ENV] = key          # restored by own_seal_key_placement's cleanup
        self.key = L.load_key(key, create=False)

    def _write_rows(self, n=5):
        for i in range(n):
            if i % 2:
                L.append(self.a, SESSION, "hook_gap", None, None, {"kind": "field_unreadable", "what": "w%d" % i}, at=float(i))
            else:
                specs = [("hook_gap", None, None, {"kind": "field_unreadable", "what": "w%d" % i}, float(i))]
                L.transact(self.a, SESSION, lambda rows, fold, specs=specs: (None, specs))

    def _verify(self, root):
        rows, problems = L.read_rows(root, SESSION)
        return rows, problems, L.verify_seals(rows, self.key, L.read_anchor(root, SESSION))

    def test_copied_ledger_dir_reads_and_verifies(self):
        self.assertTrue(S.seal_enabled(), "the shipped schema seals the ledger; the test needs the seal on")
        self._write_rows()
        rows_a, problems_a, seals_a = self._verify(self.a)
        self.assertEqual((problems_a, seals_a), ([], []))
        self.assertGreaterEqual(len(rows_a), 5)

        shutil.copytree(L.ledger_dir(self.a), L.ledger_dir(self.b))
        rows_b, problems_b, seals_b = self._verify(self.b)
        self.assertEqual(problems_b, [])
        self.assertEqual(seals_b, [])
        self.assertEqual(rows_b, rows_a)

    def test_positive_control_flipped_byte_is_reported(self):
        self._write_rows()
        shutil.copytree(L.ledger_dir(self.a), L.ledger_dir(self.b))
        p = L.ledger_path(self.b, SESSION)
        with open(p, "rb") as f:
            data = bytearray(f.read())
        i = data.index(b"field_unreadable")
        data[i] ^= 0x01                         # one byte of row content changes, the path and the rest stay
        with open(p, "wb") as f:
            f.write(bytes(data))
        _rows, problems, seals = self._verify(self.b)
        self.assertTrue(problems or seals, "a changed row byte must show up as a read or seal problem")


if __name__ == "__main__":
    unittest.main()
