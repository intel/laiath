#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Runtime proof that the hook-test infrastructure keeps every temp directory under the unified run root
`<checkout>/.laiath/tmp/run/`: the runner's per-child dirs, a
snapshot, `_tmpscope.ROOT`, the `--pytest` fallback env and a bare `_hookharness` run. Every case runs with
`LAIATH_TMP_ROOT` unset (the child processes drop it), so the run root is the real one; the cases that call `main` or `_main`
run in a child process so this process's own TMPDIR stays untouched.

Does NOT import `_hookharness` here (it snapshots the live tree as a side effect on import); the bare-run case imports it in a
child process. Loads `run_tests.py` with `importlib`, like `meta/test_snapshot_settle.py`.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file meta/test_tmp_root.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
SCRIPTS_DIR = os.path.normpath(os.path.join(TESTS_DIR, "..", "..", "..", ".laiath", "scripts"))
if SCRIPTS_DIR not in sys.path:
    sys.path.append(SCRIPTS_DIR)
import laiath_tmp  # noqa: E402

# The expected root is computed from the helper's own location, never from this process's env.
RUN_ROOT = os.path.realpath(os.path.join(str(laiath_tmp.checkout_root()), ".laiath", "tmp", "run"))
_DROP = ("TMPDIR", "TEMP", "TMP", "LAIATH_TMP_ROOT", "LAIATH_HOOK_SNAPSHOT_DIR", "LAIATH_HOOK_SNAPSHOT_OWNER_PID")


def _load_run_tests():
    spec = importlib.util.spec_from_file_location("run_tests_tmproot_probe", os.path.join(TESTS_DIR, "run_tests.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rt = _load_run_tests()


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in _DROP}
    env.update(extra)
    return env


def _child(code, *args, env=None):
    """Run `code` in a fresh interpreter (bounded: one process, 90 s) and return the CompletedProcess."""
    return subprocess.run([sys.executable, "-I", "-c", code, *args], env=env or _clean_env(),
                          capture_output=True, text=True, timeout=90)


def _system_tmp():
    """The system temp dir as a process with TMPDIR, TEMP and TMP unset sees it."""
    r = _child("import tempfile; print(tempfile.gettempdir())")
    return os.path.realpath(r.stdout.strip())


def _under(path, root=RUN_ROOT):
    path = os.path.realpath(path)
    return path.startswith(root + os.sep)


class RunnerTmpDirTests(unittest.TestCase):

    # HOOK-CHANGE-TRIAGE 2026-11-28: run_tests.py private_tmp_env moved to laiath_tmp.mkdtemp;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: the unified temp root design and .claude/hooks/tests/run_tests.py private_tmp_env; action: test added, no old assertion changed.
    def test_private_tmp_env_dirs_are_in_run_root_with_own_sentinels(self):
        made = []
        for _ in range(2):
            env, d = rt.private_tmp_env()
            self.addCleanup(shutil.rmtree, d, True)
            made.append(d)
            self.assertTrue(_under(d), d)
            self.assertTrue(os.path.isdir(os.path.join(d, ".laiath")))
            self.assertTrue(os.path.isdir(os.path.join(d, ".git")))
            self.assertEqual((env["TMPDIR"], env["TEMP"], env["TMP"]), (d, d, d))
            self.assertIn(os.path.realpath(str(laiath_tmp.base())), env["GIT_CEILING_DIRECTORIES"].split(os.pathsep))
        # HOOK-CHANGE-TRIAGE 2026-11-28: same new test as the comment above; failure was "none (new coverage)"; verdict: ADDED; evidence: the unified temp root design; action: test added.
        self.assertNotEqual(made[0], made[1])           # workers never share one dir (or its sentinels)
        self.assertTrue(os.path.isdir(os.path.join(RUN_ROOT, ".laiath")))

    # HOOK-CHANGE-TRIAGE 2026-11-28: _hooksnapshot.make_snapshot moved to laiath_tmp.mkdtemp;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: the unified temp root design and .claude/hooks/tests/_hooksnapshot.py make_snapshot; action: test added, no old assertion changed.
    def test_make_snapshot_dir_is_in_run_root_with_both_sentinels(self):
        fake = tempfile.mkdtemp(prefix="tmproot-fake-")
        self.addCleanup(shutil.rmtree, fake, True)
        hooks = os.path.join(fake, "fake-hooks-dir")     # make_snapshot keys its files as `.claude/hooks/<rel>` whatever the source dir is called
        os.makedirs(hooks)
        with open(os.path.join(hooks, "x.py"), "w") as f:
            f.write("X = 1\n")
        root, manifest = rt._hooksnapshot.make_snapshot(hooks, fake)
        self.addCleanup(rt._hooksnapshot.remove_snapshot, root)
        self.assertTrue(_under(root), root)
        self.assertTrue(os.path.isdir(os.path.join(root, ".laiath")))
        self.assertTrue(os.path.isdir(os.path.join(root, ".git")))
        # HOOK-CHANGE-TRIAGE 2026-11-28: same new test as the comment above; failure was "none (new coverage)"; verdict: ADDED; evidence: the unified temp root design; action: test added.
        self.assertIn(".claude/hooks/x.py", manifest["files"])

    # HOOK-CHANGE-TRIAGE 2026-11-28: the snapshot copies .laiath/scripts/laiath_tmp.py;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: .claude/hooks/tests/_hooksnapshot.py TRACKED_SCRIPTS; action: test added, no old assertion changed.
    def test_snapshot_carries_the_tmp_helper(self):
        self.assertIn(".laiath/scripts/laiath_tmp.py", rt._hooksnapshot.TRACKED_SCRIPTS)


class TmpScopeRootTests(unittest.TestCase):

    # HOOK-CHANGE-TRIAGE 2026-11-28: _tmpscope.ROOT moved to laiath_tmp.mkdtemp;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: the unified temp root design and .claude/hooks/tests/_tmpscope.py; action: test added, no old assertion changed.
    def test_scope_root_is_in_run_root_and_removed_at_exit(self):
        code = ("import os, sys, tempfile\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "import _tmpscope\n"
                "made = tempfile.mkdtemp()\n"
                "print(_tmpscope.ROOT, made, os.path.isdir(os.path.join(_tmpscope.ROOT, '.laiath')),\n"
                "      os.path.isdir(os.path.join(_tmpscope.ROOT, '.git')), sep='|')\n")
        r = _child(code, TESTS_DIR)
        self.assertEqual(r.returncode, 0, r.stderr)
        scope_root, made, laiath_dir, git_dir = r.stdout.strip().split("|")
        self.assertTrue(_under(scope_root), scope_root)
        # HOOK-CHANGE-TRIAGE 2026-11-28: same new test as the comment above; failure was "none (new coverage)"; verdict: ADDED; evidence: the unified temp root design; action: test added.
        self.assertTrue(made.startswith(scope_root + os.sep), made)
        self.assertEqual((laiath_dir, git_dir), ("True", "True"))
        self.assertFalse(os.path.exists(scope_root))        # removed at interpreter exit
        self.assertTrue(os.path.isdir(os.path.join(RUN_ROOT, ".laiath")))


class MainRootGuardTests(unittest.TestCase):

    def _run_main(self, patch_use_for_process):
        code = ("import importlib.util, sys\n"
                "spec = importlib.util.spec_from_file_location('rt_probe', sys.argv[1])\n"
                "rt = importlib.util.module_from_spec(spec); spec.loader.exec_module(rt)\n"
                "if sys.argv[2] == '1':\n"
                "    rt.laiath_tmp.use_for_process = lambda: rt.laiath_tmp.run_root()   # mutation: TMPDIR never moves\n"
                "sys.argv = ['run_tests.py', '--list', '--file', 'meta/test_tmp_root.py']\n"
                "rt.main()\n")
        return _child(code, os.path.join(TESTS_DIR, "run_tests.py"), "1" if patch_use_for_process else "0")

    # HOOK-CHANGE-TRIAGE 2026-11-28: run_tests.main moves the process TMPDIR into the run root and asserts it;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: the unified temp root design and .claude/hooks/tests/run_tests.py main; action: test added, no old assertion changed.
    def test_main_moves_tmpdir_into_run_root(self):
        r = self._run_main(False)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("TMP-ROOT-VIOLATION", r.stdout)

    # HOOK-CHANGE-TRIAGE 2026-11-28: negative control: with the move disabled the check fires;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: .claude/hooks/tests/run_tests.py main prints TMP-ROOT-VIOLATION and exits 2; action: test added, no old assertion changed.
    def test_main_reports_a_temp_dir_outside_the_run_root(self):
        r = self._run_main(True)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("TMP-ROOT-VIOLATION: " + _system_tmp(), r.stdout)

    # HOOK-CHANGE-TRIAGE 2026-11-28: negative control for the `_under` check used by the other cases;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: this file's `_under` and laiath_tmp._inside; action: test added, no old assertion changed.
    def test_a_system_temp_dir_is_outside(self):
        d = tempfile.mkdtemp(dir=_system_tmp(), prefix="tmproot-neg-")
        self.addCleanup(shutil.rmtree, d, True)
        self.assertFalse(_under(d), d)
        self.assertFalse(laiath_tmp._inside(d, str(laiath_tmp.run_root())))


class PytestFallbackEnvTests(unittest.TestCase):

    # HOOK-CHANGE-TRIAGE 2026-11-28: the --pytest fallback now passes private_tmp_env() to subprocess.run;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: the unified temp root design and .claude/hooks/tests/run_tests.py _main; action: test added, no old assertion changed.
    def test_pytest_fallback_passes_run_root_env(self):
        calls = []
        fake = tempfile.mkdtemp(prefix="tmproot-snap-")
        self.addCleanup(shutil.rmtree, fake, True)
        manifest = {"sha": "0" * 40, "files": {}}

        def fake_run(cmd, **kw):
            calls.append(kw)
            return mock.Mock(returncode=0)

        args = argparse.Namespace(pytest=True, ignore=[], file=[], hook=[], since=None, changed=False, list=False,
                                  show_findings=False, jobs=1, timeout=10)
        with mock.patch.object(rt, "_take_snapshot", return_value=(fake, manifest)), \
                mock.patch.object(rt, "_pytest_python", return_value=sys.executable), \
                mock.patch.object(rt.subprocess, "run", fake_run), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                rt._main(args)
        self.assertEqual(cm.exception.code, 0)
        # HOOK-CHANGE-TRIAGE 2026-11-28: same new test as the comment above; failure was "none (new coverage)"; verdict: ADDED; evidence: the unified temp root design; action: test added.
        self.assertEqual(len(calls), 1)
        env = calls[0].get("env")
        self.assertIsNotNone(env, "the --pytest fallback passed no env")
        # HOOK-CHANGE-TRIAGE 2026-11-28: same new test as the comment above; failure was "none (new coverage)"; verdict: ADDED; evidence: the unified temp root design; action: test added.
        self.assertTrue(_under(env["TMPDIR"]), env["TMPDIR"])
        self.assertIn(os.path.realpath(str(laiath_tmp.base())), env["GIT_CEILING_DIRECTORIES"].split(os.pathsep))
        self.assertFalse(os.path.exists(env["TMPDIR"]))     # the per-run dir is removed after the child exits


class BareRunTests(unittest.TestCase):

    # HOOK-CHANGE-TRIAGE 2026-11-28: a bare _hookharness run takes its snapshot before _tmpscope loads;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: the unified temp root design and .claude/hooks/tests/_hookharness.py snapshot before import _tmpscope; action: test added, no old assertion changed.
    def test_bare_run_snapshot_is_in_run_root_with_both_sentinels(self):
        code = ("import os, sys\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "import _hookharness as H\n"
                "d = H.SNAPSHOT_DIR\n"
                "print(d, os.path.isdir(os.path.join(d, '.laiath')), os.path.isdir(os.path.join(d, '.git')), sep='|')\n")
        r = _child(code, TESTS_DIR)           # TMPDIR, TEMP, TMP and LAIATH_TMP_ROOT are all unset here
        self.assertEqual(r.returncode, 0, r.stderr)
        snap, laiath_dir, git_dir = r.stdout.strip().splitlines()[-1].split("|")
        self.assertTrue(_under(snap), snap)
        self.assertEqual((laiath_dir, git_dir), ("True", "True"))
        # HOOK-CHANGE-TRIAGE 2026-11-28: same new test as the comment above; failure was "none (new coverage)"; verdict: ADDED; evidence: the unified temp root design; action: test added.
        self.assertFalse(os.path.exists(snap))              # removed by the run's own atexit


class CopytreeOfLaiathIgnoresTmpTests(unittest.TestCase):
    """The unified run root lives under `<checkout>/.laiath/tmp/run`, so a copy of the real `.laiath` into a temp dir would copy
    itself into itself unless its ignore list names `tmp` (seen as failures and timeouts at five sites)."""

    SITES = (
        ("tests", "test_sidechain_main_agent.py"),
        ("tests", "core_gates/test_session_start_sidechain_compact.py"),
        ("tests", "core_gates/test_session_start_size.py"),
        ("tests", "test_session_start_current_task.py"),
        ("scripts", "context_size_guard.py"),
    )

    @staticmethod
    def _unguarded_calls(source):
        """Line numbers of every `copytree(<the real .laiath>, ...)` call whose constants lack "tmp"."""
        tree = ast.parse(source)
        bad = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            if not (getattr(fn, "attr", None) == "copytree" or getattr(fn, "id", None) == "copytree"):
                continue
            if not node.args:
                continue
            first = node.args[0]
            seg = (ast.get_source_segment(source, first) or "").rstrip(") ")
            if not (seg.endswith('".laiath"') or (isinstance(first, ast.Name) and first.id == "laiath_src")):
                continue
            consts = {c.value for c in ast.walk(node) if isinstance(c, ast.Constant) and isinstance(c.value, str)}
            if "tmp" not in consts:
                bad.append(node.lineno)
        return bad

    def _scan(self):
        found, bad = set(), []
        for label, base in (("tests", TESTS_DIR), ("scripts", SCRIPTS_DIR)):
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = [d for d in dirnames if d != "__pycache__"]
                for name in filenames:
                    if not name.endswith(".py"):
                        continue
                    path = os.path.join(dirpath, name)
                    rel = os.path.relpath(path, base).replace(os.sep, "/")
                    with open(path, encoding="utf-8", errors="replace") as fh:
                        source = fh.read()
                    if "copytree" not in source:
                        continue
                    try:
                        tree_bad = self._unguarded_calls(source)
                        has_site = tree_bad or self._guarded_sites(source)
                    except SyntaxError:
                        continue
                    if has_site:
                        found.add((label, rel))
                    bad.extend(f"{label}/{rel}:{ln}" for ln in tree_bad)
        return found, bad

    @classmethod
    def _guarded_sites(cls, source):
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.args and getattr(node.func, "attr", getattr(node.func, "id", None)) == "copytree":
                first = node.args[0]
                seg = (ast.get_source_segment(source, first) or "").rstrip(") ")
                if seg.endswith('".laiath"') or (isinstance(first, ast.Name) and first.id == "laiath_src"):
                    return True
        return False

    # HOOK-CHANGE-TRIAGE 2026-11-28: five .laiath copy sites now ignore "tmp";
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: the unified temp root design (copy-site ignore list); action: test added, no old assertion changed.
    def test_copytree_of_laiath_ignores_tmp(self):
        found, bad = self._scan()
        self.assertEqual(bad, [], "copytree of the real .laiath without 'tmp' in its ignore list")
        # HOOK-CHANGE-TRIAGE 2026-11-28: same new test as the comment above; failure was "none (new coverage)"; verdict: ADDED; evidence: the unified temp root design (copy-site ignore list); action: test added.
        missing = [s for s in self.SITES if s not in found]
        self.assertEqual(missing, [], "a known copy site vanished from the scan")

    # HOOK-CHANGE-TRIAGE 2026-11-28: positive and negative control for the scan above;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: this class's _unguarded_calls; action: test added, no old assertion changed.
    def test_scan_controls_report_an_unguarded_copy_and_pass_a_guarded_one(self):
        unguarded = 'import shutil\nshutil.copytree(REPO / ".laiath", d)\n'
        guarded = 'import shutil\nshutil.copytree(REPO / ".laiath", d, ignore=shutil.ignore_patterns("tasks", "tmp"))\n'
        joined = 'import shutil\nshutil.copytree(os.path.join(ROOT, ".laiath"), d, ignore=shutil.ignore_patterns("tasks"))\n'
        named = 'copytree(laiath_src, d, ignore=ignore_patterns("tasks"))\n'
        other = 'shutil.copytree(SCRIPTS, d / "scripts", ignore=shutil.ignore_patterns("tests"))\n'
        self.assertEqual(self._unguarded_calls(unguarded), [2])
        self.assertEqual(self._unguarded_calls(guarded), [])
        self.assertEqual(self._unguarded_calls(joined), [2])
        self.assertEqual(self._unguarded_calls(named), [1])
        self.assertEqual(self._unguarded_calls(other), [])


class OwnTmpdirTests(unittest.TestCase):

    # HOOK-CHANGE-TRIAGE 2026-11-28: laiath_tmp.env replaces a TMPDIR outside the run root;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: the unified temp root design and .laiath/scripts/laiath_tmp.py env; action: test added, no old assertion changed.
    def test_env_replaces_a_system_tmpdir_and_keeps_a_nested_one(self):
        sys_tmp = _system_tmp()
        out = laiath_tmp.env({"TMPDIR": sys_tmp, "TEMP": sys_tmp, "TMP": sys_tmp})
        self.assertEqual(tuple(os.path.realpath(out[k]) for k in ("TMPDIR", "TEMP", "TMP")), (RUN_ROOT,) * 3)
        inner = laiath_tmp.mkdtemp("tmproot-inner-")
        self.addCleanup(shutil.rmtree, inner, True)
        self.assertEqual(laiath_tmp.env({"TMPDIR": inner})["TMPDIR"], inner)


if __name__ == "__main__":
    unittest.main(verbosity=2)
