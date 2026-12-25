#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Regression coverage for the settle wait: a hook-test snapshot taken mid-way
through a multi-step edit can capture a half-finished state and report a
fake exit-1 failure. `run_tests.py`'s `_settle_after_failure` (backed by
`_hooksnapshot.wait_quiet`/`newest_mtime`) waits for the source tree to go
quiet before trusting a no-drift failure as genuine.

Builds its own throwaway temp `.claude/hooks` tree and patches
`run_tests.LIVE_HOOKS_DIR`/`REPO_ROOT` at it -- never reads the live tree
(see `meta/test_runner_manifest.py`'s `_SCRATCH_FIXTURE_ALLOWLIST`/
`_LIVE_HOOKS_DIR_ALLOWLIST`, which this file is on). Loads `run_tests.py`
with `importlib`, the same way `test_runner_manifest.py` does -- deliberately
does NOT import `_hookharness` (it snapshots the live tree as a side effect
on import).

Run with:
    python3 .claude/hooks/tests/meta/test_snapshot_settle.py -v
    python3 .claude/hooks/tests/run_tests.py --file meta/test_snapshot_settle.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)


def _load_run_tests():
    path = os.path.join(TESTS_DIR, "run_tests.py")
    spec = importlib.util.spec_from_file_location(
        "run_tests_settle_probe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rt = _load_run_tests()


class SnapshotSettleTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.mkdtemp(prefix="settle-repo-")
        self._hooks_dir = os.path.join(self._tmp, ".claude", "hooks")
        os.makedirs(self._hooks_dir, exist_ok=True)
        os.makedirs(os.path.join(self._tmp, ".git"), exist_ok=True)
        self._h_path = os.path.join(self._hooks_dir, "h.py")
        self._write("BROKEN")

        # Track the exact snapshot roots THIS test creates (every snapshot
        # goes through `_hooksnapshot.make_snapshot`), so tearDown never
        # touches a concurrent process's `hooksnap-*` temp dir.
        self._created_snaps = []
        _real_make_snapshot = rt._hooksnapshot.make_snapshot

        def _tracking_make_snapshot(*args, **kwargs):
            root, manifest = _real_make_snapshot(*args, **kwargs)
            self._created_snaps.append(root)
            return root, manifest

        self._orig_environ = dict(os.environ)

        self._patches = [
            mock.patch.object(rt, "LIVE_HOOKS_DIR", self._hooks_dir),
            mock.patch.object(rt, "REPO_ROOT", self._tmp),
            # Keep HERE under the fake REPO_ROOT: the `--pytest` path calls
            # os.path.relpath(HERE, REPO_ROOT), which raises across drives.
            mock.patch.object(
                rt, "HERE", os.path.join(self._hooks_dir, "tests")),
            mock.patch.object(rt, "check_manifest_sync", lambda: None),
            mock.patch.object(
                rt, "MANIFEST", {"fake/test_x.py": {"covers": (), "est_s": 0}}),
            mock.patch.object(rt, "SETTLE_QUIET_S", 1.5),
            mock.patch.object(rt, "SETTLE_MAX_WAIT_S", 3),
            mock.patch.object(
                rt._hooksnapshot, "make_snapshot", _tracking_make_snapshot),
        ]
        for p in self._patches:
            p.start()

        self._call_count = 0
        self._timer = None

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        if self._timer is not None:
            self._timer.cancel()
        os.environ.clear()
        os.environ.update(self._orig_environ)
        shutil.rmtree(self._tmp, ignore_errors=True)
        for d in self._created_snaps:
            shutil.rmtree(d, ignore_errors=True)

    def _write(self, content):
        with open(self._h_path, "w", encoding="utf-8") as f:
            f.write(content)

    def _age(self, path, seconds_ago):
        t = time.time() - seconds_ago
        os.utime(path, (t, t))

    def _fake_execute(self, ordered, jobs, timeout):
        self._call_count += 1
        snap_dir = os.environ["LAIATH_HOOK_SNAPSHOT_DIR"]
        with open(os.path.join(snap_dir, ".claude", "hooks", "h.py"),
                  encoding="utf-8") as f:
            content = f.read()
        ok = "BROKEN" not in content
        return [{
            "file": "fake/test_x.py", "ok": ok, "count": 1, "dt": 0.01,
            "timed_out": False, "returncode": 0 if ok else 1,
            "output": content,
        }]

    def _run(self):
        ns = argparse.Namespace(
            pytest=False, file=[], hook=[], since=None, changed=False,
            list=False, jobs=1, timeout=10)
        try:
            rt._main(ns)
            return 0
        except SystemExit as e:
            return 0 if e.code is None else e.code

    def test_mid_edit_snapshot_is_rerun_not_reported_as_failure(self):
        self._timer = threading.Timer(0.5, self._write, args=("FIXED",))
        self._timer.start()
        with mock.patch.object(rt, "_execute", self._fake_execute):
            rc = self._run()
        self.assertEqual(rc, 0)
        self.assertEqual(self._call_count, 2)

    def test_genuine_failure_still_exit_1_after_settle(self):
        with mock.patch.object(rt, "_execute", self._fake_execute):
            start = time.time()
            rc = self._run()
            elapsed = time.time() - start
        self.assertEqual(rc, 1)
        self.assertEqual(self._call_count, 1)
        # Lower bound: the settle wait actually ran (pre-fix this is ~0.05s).
        self.assertGreaterEqual(elapsed, 1.0)
        # Upper bound: it ran with the module-level (patched) constants, not
        # hardcoded literals -- a `wait_quiet(..., 30, 120)` regression would
        # still clear the lower bound but blow straight through this one.
        self.assertLess(elapsed, rt.SETTLE_MAX_WAIT_S + 1.0)

    def test_cold_tree_failure_reports_immediately(self):
        self._age(self._h_path, 3600)
        self._age(self._hooks_dir, 3600)
        with mock.patch.object(rt, "_execute", self._fake_execute):
            start = time.time()
            rc = self._run()
            elapsed = time.time() - start
        self.assertEqual(rc, 1)
        self.assertEqual(self._call_count, 1)
        self.assertLess(elapsed, 0.5)

    def test_passing_run_never_waits(self):
        self._write("FIXED")
        with mock.patch.object(rt, "_execute", self._fake_execute):
            start = time.time()
            rc = self._run()
            elapsed = time.time() - start
        self.assertEqual(rc, 0)
        self.assertEqual(self._call_count, 1)
        self.assertLess(elapsed, 0.5)

    def test_pytest_flow_mid_edit_exits_3_not_1(self):
        # Same race as test 1, through the `--pytest` call site: no rerun
        # machinery there, so drift found after the settle wait must be
        # reported as exit 3 (verdict withheld), never the fake exit 1.
        self._timer = threading.Timer(0.5, self._write, args=("FIXED",))
        self._timer.start()

        seen_env = []

        def _fake_run(cmd, cwd=None, env=None):
            seen_env.append(env)
            res = self._fake_execute(None, None, None)[0]
            return mock.Mock(returncode=res["returncode"])

        ns = argparse.Namespace(
            pytest=True, file=[], hook=[], since=None, changed=False,
            list=False, jobs=1, timeout=10)
        with mock.patch.object(rt.subprocess, "run", _fake_run), \
                mock.patch.object(rt, "_pytest_python", lambda: "python3"):
            try:
                rt._main(ns)
                rc = 0
            except SystemExit as e:
                rc = 0 if e.code is None else e.code
        self.assertEqual(rc, 3)
        self.assertEqual(self._call_count, 1)
        # HOOK-CHANGE-TRIAGE 2026-11-28: the `--pytest` fallback now passes `env=private_tmp_env()` to subprocess.run (run_tests.py _main);
        # failure was "TypeError: _fake_run() got an unexpected keyword argument 'env'"; verdict: TEST-WRONG;
        # evidence: the unified temp root design (the env kwarg is required); action: stub accepts env, assertions below added (none removed).
        self.assertEqual(len(seen_env), 1)
        self.assertIsNotNone(seen_env[0])
        self.assertTrue(rt.laiath_tmp._inside(seen_env[0]["TMPDIR"], str(rt.laiath_tmp.run_root())), seen_env[0].get("TMPDIR"))

    def test_never_quiet_exits_3(self):
        stop_event = threading.Event()

        def _toucher():
            while not stop_event.is_set():
                now = time.time()
                try:
                    os.utime(self._h_path, (now, now))
                except OSError:
                    pass
                stop_event.wait(0.2)

        toucher = threading.Thread(target=_toucher, daemon=True)
        toucher.start()
        buf = io.StringIO()
        try:
            with mock.patch.object(rt, "_execute", self._fake_execute), \
                    contextlib.redirect_stdout(buf):
                start = time.time()
                rc = self._run()
                elapsed = time.time() - start
        finally:
            stop_event.set()
            toucher.join(timeout=2)
        self.assertEqual(rc, 3)
        self.assertEqual(self._call_count, 1)
        # Pin the exit-3 to the settle max-wait ceiling specifically (not the
        # drift path or a snapshot-instability path, which also exit 3).
        self.assertIn("source never went quiet", buf.getvalue())
        self.assertGreaterEqual(elapsed, rt.SETTLE_MAX_WAIT_S - 0.5)


class SweepStaleTests(unittest.TestCase):
    """The startup sweep removes only old, ownerless `hooksnap-*` directories."""

    def test_sweep_removes_only_stale_ownerless(self):
        snap = rt._hooksnapshot
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        old = os.path.join(d, "hooksnap-old")
        new = os.path.join(d, "hooksnap-new")
        live = os.path.join(d, "hooksnap-live")
        other = os.path.join(d, "other-old")
        for p in (old, new, live, other):
            os.mkdir(p)
        with open(os.path.join(live, "SNAPSHOT.json"), "w") as f:
            f.write('{"owner_pid": %d}' % os.getpid())
        for p in (old, live, other):
            os.utime(p, (1, 1))
        self.assertEqual(snap.sweep_stale(d), [old])
        self.assertEqual(sorted(os.listdir(d)), ["hooksnap-live", "hooksnap-new", "other-old"])

    # HOOK-CHANGE-TRIAGE hook-message-contract: no hook text is involved; this pins _hooksnapshot.sweep_stale on a symlinked dir and on a snapshot with no owner_pid;
    # failure was "a stale-sweep edge left a symlink target deleted or a pid-less snapshot kept"; verdict: TEST-WRONG;
    # evidence: _hooksnapshot.py:408-433 documents the owner_pid rule and the test builds both directories itself; action: new test beside the hook-tree change, no hook edited.
    def test_sweep_skips_symlink_and_removes_missing_owner_pid(self):
        snap = rt._hooksnapshot
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        target = os.path.join(d, "target-dir")
        link = os.path.join(d, "hooksnap-link")
        nopid = os.path.join(d, "hooksnap-nopid")
        os.mkdir(target)
        os.mkdir(nopid)
        os.symlink(target, link)
        with open(os.path.join(nopid, "SNAPSHOT.json"), "w") as f:
            f.write("{}")                                   # no owner_pid recorded
        for p in (target, nopid):
            os.utime(p, (1, 1))
        os.utime(link, (1, 1), follow_symlinks=False)
        self.assertEqual(snap.sweep_stale(d), [nopid])
        self.assertTrue(os.path.islink(link))
        self.assertTrue(os.path.isdir(target))

    def test_sweep_covers_known_test_prefixes(self):
        snap = rt._hooksnapshot
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        aged = [os.path.join(d, n) for n in ("hooktest-scratch-x", "step-gate-cwd-x")]
        fresh = os.path.join(d, "hooktest-scratch-fresh")
        for p in aged + [fresh]:
            os.mkdir(p)
        for p in aged:
            os.utime(p, (1, 1))
        self.assertEqual(sorted(snap.sweep_stale(d)), sorted(aged))
        self.assertEqual(os.listdir(d), ["hooktest-scratch-fresh"])


class TmpScopeTests(unittest.TestCase):
    """Importing `_tmpscope` sends a process's temp directories to one directory removed at exit."""

    # HOOK-CHANGE-TRIAGE 2026-11-28: _tmpscope.ROOT now comes from laiath_tmp.mkdtemp, under <checkout>/.laiath/tmp/run/, not under TMPDIR;
    # failure was "os.listdir(d) == []" (the TMPDIR directory is no longer where ROOT is made); verdict: TEST-WRONG;
    # evidence: .claude/hooks/tests/_tmpscope.py ROOT and the unified temp root design; action: test edited (ROOT is checked under the run root and removed at exit, the cleanup check stays).
    def test_scope_is_removed_at_exit(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        code = ("import os, sys, tempfile\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "import _tmpscope\n"
                "made = tempfile.mkdtemp()\n"
                "assert made.startswith(_tmpscope.ROOT), made\n"
                "print(_tmpscope.ROOT)\n")
        env = dict(os.environ, TMPDIR=d)
        env.pop("LAIATH_TMP_ROOT", None)
        r = subprocess.run([sys.executable, "-I", "-c", code, TESTS_DIR], env=env,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        # HOOK-CHANGE-TRIAGE 2026-11-28: same edited test as the comment above; failure was "os.listdir(d) == []"; verdict: TEST-WRONG; evidence: .claude/hooks/tests/_tmpscope.py ROOT; action: test edited.
        scope_root = os.path.realpath(r.stdout.strip())
        run_root = os.path.realpath(os.path.join(TESTS_DIR, "..", "..", "..", ".laiath", "tmp", "run"))
        self.assertTrue(scope_root.startswith(run_root + os.sep), scope_root)
        self.assertFalse(os.path.exists(scope_root))        # removed at interpreter exit
        self.assertEqual(os.listdir(d), [])                 # nothing was made under the TMPDIR the child was given


class BareRunSigtermTests(unittest.TestCase):
    """E53b: a bare `_hookharness` run killed by SIGTERM removes its own snapshot."""

    # HOOK-CHANGE-TRIAGE hook-message-contract: no hook text is involved; a bare _hookharness run killed by SIGTERM must remove its snapshot and exit 128+15;
    # failure was "a SIGTERM-killed bare run left its snapshot directory behind"; verdict: TEST-WRONG;
    # evidence: _hookharness.py:120-124 installs the SIGTERM and SIGHUP handler that removes the snapshot, and the test only observes it; action: new test, no hook edited.
    def test_sigterm_removes_snapshot(self):
        import signal
        import subprocess
        import sys
        code = ("import sys, time; sys.path.insert(0, %r); import _hookharness as H; "
                "print(H.SNAPSHOT_DIR, flush=True); time.sleep(60)" % TESTS_DIR)
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                             env={k: v for k, v in os.environ.items() if not k.startswith("LAIATH_HOOK_SNAPSHOT")})
        try:
            snap_dir = p.stdout.readline().strip()
            self.assertTrue(os.path.isdir(snap_dir))
            # HOOK-CHANGE-TRIAGE hook-message-contract: after SIGTERM the child must exit with 128+SIGTERM and its snapshot directory must be gone;
            # failure was "the child exited 0 or kept its snapshot after SIGTERM"; verdict: TEST-WRONG;
            # evidence: _hookharness.py:120-124 removes the snapshot in the signal handler and exits with the signal code; action: new test, no hook edited.
            p.send_signal(signal.SIGTERM)
            rc = p.wait(timeout=30)
        finally:
            if p.poll() is None:
                p.kill()
        self.assertEqual(rc, 128 + signal.SIGTERM)
        self.assertFalse(os.path.exists(snap_dir))


if __name__ == "__main__":
    unittest.main(verbosity=2)
