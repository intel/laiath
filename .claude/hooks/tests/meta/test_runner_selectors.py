#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`run_tests.py` selection and reporting: the `--file` forms, `--hook` with no `covers` row, `--show-findings`, the
`.laiath` directory leak guard, and the `_source_order.def_body` helper.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file meta/test_runner_selectors.py

Stdlib only; a fake MANIFEST and a temp working directory stand in for the real ones.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(TESTS_DIR, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rt = _load("run_tests_selector_probe", "run_tests.py")
so = _load("source_order_probe", "_source_order.py")

FAKE = {
    "claim_audit/test_foo.py": {"est_s": 1, "covers": (".claude/hooks/claim-a.py",)},
    "claim_audit/test_bar.py": {"est_s": 1, "covers": ()},
    "core_gates/test_foo.py": {"est_s": 1, "covers": ()},
    "core_gates/test_baz.py": {"est_s": 1, "covers": ()},
}
PASS = {"file": "x.py", "ok": True, "xfail": False, "dt": 0.0, "passed": True, "timed_out": False, "returncode": 0}


class FileSelectionTests(unittest.TestCase):

    def test_the_four_file_forms_and_the_unknown_value(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: run_tests.py --file gained bare-name, path and folder forms; failure was "none (new coverage)"; verdict: ADDED; evidence: no old assertion changed; action: test added.
        with mock.patch.object(rt, "MANIFEST", FAKE):
            self.assertEqual(rt.resolve_file_arg("claim_audit/test_foo.py"), {"claim_audit/test_foo.py"})
            self.assertEqual(rt.resolve_file_arg("test_bar.py"), {"claim_audit/test_bar.py"})
            self.assertEqual(rt.resolve_file_arg(".claude/hooks/tests/core_gates/test_baz.py"), {"core_gates/test_baz.py"})
            self.assertEqual(rt.resolve_file_arg("claim_audit"), {"claim_audit/test_foo.py", "claim_audit/test_bar.py"})
            with self.assertRaises(SystemExit) as dup:                     # control: a bare name shared by two keys is refused
                rt.resolve_file_arg("test_foo.py")
            with self.assertRaises(SystemExit) as bad:
                rt.resolve_file_arg("claim_audit/test_fooo.py")
        # HOOK-CHANGE-TRIAGE hook-message-contract: same change as the mark above (--file forms); failure was "none (new coverage)"; verdict: ADDED; evidence: no old assertion changed; action: test added.
        self.assertIn("claim_audit/test_foo.py", str(bad.exception))
        self.assertIn("more than one", str(dup.exception))

    def test_a_hook_with_no_covers_row_runs_nothing_and_exits_2(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: --hook with no covers row no longer runs the whole suite; failure was "none (new coverage)"; verdict: ADDED; evidence: no old assertion changed; action: test added.
        out = io.StringIO()
        with mock.patch.object(rt, "MANIFEST", FAKE), contextlib.redirect_stdout(out):
            self.assertEqual(rt.select_by_hook(["claim-a.py"]), {"claim_audit/test_foo.py"})
            with self.assertRaises(SystemExit) as cm:
                rt.select_by_hook(["unmapped.py"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("NO-HOOK-MAPPING", out.getvalue())
        self.assertIn("--file <folder>", out.getvalue())
        self.assertEqual(len(out.getvalue().strip().splitlines()), 1)


class ReportTests(unittest.TestCase):

    def _finish(self, show, leaks=()):
        passing = dict(PASS, output="ok\nFINDING [T-F] a thing\nnoise FINDING not at the start\n")
        out = io.StringIO()
        with mock.patch.object(rt, "_SHOW_FINDINGS", show), mock.patch.object(rt, "_LAIATH_DIR_LEAKS", list(leaks)), \
                mock.patch.object(rt, "_TELEMETRY_LEAKS", []), mock.patch.object(rt, "_disown_snapshot"), \
                mock.patch.object(rt._hooksnapshot, "remove_snapshot"), contextlib.redirect_stdout(out):
            try:
                rt._finish([passing], "/nonexistent", {"sha": "0" * 12})
                code = 0
            except SystemExit as e:
                code = e.code
        return code, out.getvalue()

    def test_show_findings_prints_the_finding_lines_of_passing_files(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: run_tests.py --show-findings is new; failure was "none (new coverage)"; verdict: ADDED; evidence: no old assertion changed; action: test added.
        code, text = self._finish(True)
        self.assertEqual(code, 0)
        self.assertIn("x.py: FINDING [T-F] a thing", text)
        self.assertNotIn("noise FINDING", text)
        self.assertNotIn("FINDING", self._finish(False)[1])               # control: the default output is unchanged

    def test_a_laiath_dir_created_in_the_start_directory_fails_the_run(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: the run now fails on a new .laiath dir in its start cwd; failure was "none (new coverage)"; verdict: ADDED; evidence: no old assertion changed; action: test added.
        with tempfile.TemporaryDirectory() as d:
            before = rt.laiath_dir_state(d)
            self.assertIsNone(rt.laiath_dir_leak(before))
            os.makedirs(os.path.join(d, ".laiath"))
            leak = rt.laiath_dir_leak(before)
            self.assertEqual(leak, os.path.join(d, ".laiath"))
            self.assertIsNone(rt.laiath_dir_leak(rt.laiath_dir_state(d)))      # control: a directory that already existed is not a leak
            code, text = self._finish(False, leaks=[leak])
        self.assertEqual(code, 1)
        self.assertIn("LAIATH-DIR-LEAK", text)

    def test_execute_records_a_laiath_dir_made_in_the_start_directory(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: _execute compares the start cwd before and after; failure was "none (new coverage)"; verdict: ADDED; evidence: no old assertion changed; action: test added.
        with tempfile.TemporaryDirectory() as d:
            old = os.getcwd()
            os.chdir(d)
            self.addCleanup(os.chdir, old)
            fake = dict(PASS, output="")

            def run_one(f, timeout):
                os.makedirs(os.path.join(d, ".laiath"), exist_ok=True)
                return dict(fake)

            with mock.patch.object(rt, "run_one", run_one), mock.patch.object(rt, "MANIFEST", {"x.py": {"est_s": 0, "covers": ()}}), \
                    mock.patch.object(rt, "_LAIATH_DIR_LEAKS", []) as leaks, contextlib.redirect_stdout(io.StringIO()):
                rt._execute(["x.py"], 1, 5)
                rt._execute(["x.py"], 1, 5)                                   # the second call sees it already there: no second row
            # HOOK-CHANGE-TRIAGE hook-message-contract: same change as the mark above (start-cwd compare); failure was "none (new coverage)"; verdict: ADDED; evidence: no old assertion changed; action: test added.
            self.assertEqual([os.path.realpath(p) for p in leaks], [os.path.realpath(os.path.join(d, ".laiath"))])
            os.chdir(old)


class UnmappedSelectionTests(unittest.TestCase):

    def _select(self, paths, **kw):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            got = rt.select_by_source_paths(paths, **kw)
        return got, out.getvalue()

    def test_script_only_unmapped_returns_default_set_and_lists_it(self):
        # HOOK-CHANGE-TRIAGE 2026-12-23 new selector behaviour; failure was "none (new coverage)"; verdict: ADDED.
        got, out = self._select([".laiath/scripts/tests/test_zz_unmapped_probe.py"])
        self.assertIsNotNone(got)
        self.assertIn("meta/test_runner_manifest.py", got)
        self.assertIn("UNMAPPED (not run by this selector):", out)
        self.assertIn("by name: .venv/bin/python -m pytest .laiath/scripts/tests/test_zz_unmapped_probe.py -q", out)

    def test_strict_returns_none(self):
        got, out = self._select([".laiath/scripts/tests/test_zz_unmapped_probe.py"], strict=True)
        self.assertIsNone(got)
        self.assertIn("FULL run", out)

    def test_unmapped_hook_still_returns_none(self):
        got, _ = self._select([".claude/hooks/x-nohook.py"])
        self.assertIsNone(got)


class DefBodyTests(unittest.TestCase):

    def test_def_body_is_the_one_function_and_a_missing_name_raises(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: _source_order.def_body is a new helper; failure was "none (new coverage)"; verdict: ADDED; evidence: no old assertion changed; action: test added.
        src = "def helper(x):\n    return x\n\n\n@deco\ndef main():\n    if helper(1):\n        pass\n\n\nclass K:\n    z = helper(2)\n"
        self.assertIn("if helper(1)", so.def_body(src, "main"))
        self.assertNotIn("helper(2)", so.def_body(src, "main"))           # control: the call in the next class is outside it
        self.assertNotIn("if helper(1)", so.def_body(src, "helper"))      # control: the def line alone does not hold the call site
        self.assertTrue(so.def_body(src, "helper").startswith("def helper"))
        with self.assertRaises(LookupError):
            so.def_body(src, "absent")


if __name__ == "__main__":
    unittest.main()
