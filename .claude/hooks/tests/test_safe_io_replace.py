#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
_safe_io.replace_text atomic replacement robustness: unique temp names, mode 0o644, leftover `.tmp` non-blocking, and cleanup on BaseException.

Run with:
    python3 .claude/hooks/tests/test_safe_io_replace.py -v
    python3 .claude/hooks/tests/run_tests.py --file test_safe_io_replace.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import stat
import sys
import tempfile
import threading
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _safe_io as IO  # noqa: E402


class TestSafeIoReplace(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.dir = self._td.name
        self.target = os.path.join(self.dir, "state.json")

    def test_concurrent_replace_no_stale_tmp(self):
        n_threads = 8
        n_iters = 25
        errors = []
        written = set()
        barrier = threading.Barrier(n_threads)

        def worker(tid):
            try:
                barrier.wait(timeout=5)
                for i in range(n_iters):
                    payload = f'{{"t":{tid},"i":{i}}}\n'
                    written.add(payload)
                    IO.replace_text(self.target, payload)
            except BaseException as exc:  # pragma: no cover - captured for assertion
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=15)
            self.assertFalse(th.is_alive())

        self.assertEqual(errors, [])
        self.assertIn(IO.read_text(self.target, 1024), written)
        self.assertEqual(os.listdir(self.dir), ["state.json"])

        with mock.patch.object(os, "replace", side_effect=KeyboardInterrupt("abort")):
            with self.assertRaises(KeyboardInterrupt):
                IO.replace_text(self.target, "should-cleanup")
        self.assertEqual(os.listdir(self.dir), ["state.json"])

    def test_existing_tmp_does_not_block(self):
        legacy_tmp = self.target + ".tmp"

        with open(legacy_tmp, "w", encoding="utf-8") as f:
            f.write("stale")
        IO.replace_text(self.target, "after-file")
        self.assertEqual(IO.read_text(self.target, 1024), "after-file")
        os.unlink(legacy_tmp)

        os.mkfifo(legacy_tmp)
        IO.replace_text(self.target, "after-fifo")
        self.assertEqual(IO.read_text(self.target, 1024), "after-fifo")
        os.unlink(legacy_tmp)

        os.symlink("/nonexistent-target", legacy_tmp)
        IO.replace_text(self.target, "after-symlink")
        self.assertEqual(IO.read_text(self.target, 1024), "after-symlink")
        os.unlink(legacy_tmp)

    def test_replace_keeps_mode_0644(self):
        seen_open = []
        seen_order = []
        orig_open = os.open
        orig_fsync = os.fsync
        orig_replace = os.replace

        def spy_open(path, flags, mode=0o777, *args, **kwargs):
            seen_open.append((os.path.basename(path), flags, mode))
            return orig_open(path, flags, mode, *args, **kwargs)

        def spy_fsync(fd):
            seen_order.append("fsync")
            return orig_fsync(fd)

        def spy_replace(src, dst):
            seen_order.append("replace")
            return orig_replace(src, dst)

        old_umask = os.umask(0o022)
        try:
            with mock.patch.object(os, "open", side_effect=spy_open), \
                 mock.patch.object(os, "fsync", side_effect=spy_fsync), \
                 mock.patch.object(os, "replace", side_effect=spy_replace):
                IO.replace_text(self.target, "mode-check")
        finally:
            os.umask(old_umask)

        self.assertEqual(stat.S_IMODE(os.stat(self.target).st_mode), 0o644)
        self.assertEqual(len(seen_open), 1)
        tmp_name, flags, mode = seen_open[0]
        self.assertTrue(tmp_name.startswith("state.json.") and tmp_name.endswith(".tmp"), tmp_name)
        self.assertNotEqual(tmp_name, "state.json.tmp")
        self.assertTrue(flags & os.O_EXCL)
        self.assertEqual(mode, 0o644)
        self.assertEqual(seen_order, ["fsync", "replace"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
