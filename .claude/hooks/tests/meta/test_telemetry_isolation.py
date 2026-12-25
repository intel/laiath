#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
A hook test run must not append to the real `.laiath/telemetry/events.ndjson`.

Mechanism: `run_tests.py` sets LAIATH_HOOK_TEST_CHECKOUT for every child (`_hook_errors` then writes no telemetry
line into the checkout under test); `tests/conftest.py` gives a direct pytest run the same guard; and `run_tests.py`
measures the real telemetry file's size around every `_execute` and fails the run (`TELEMETRY-LEAK`, `_finish` exit 1)
when it grew. This file proves the measuring (a temp file stands in for the real one through LAIATH_HOOK_TEST_TELEMETRY:
a full run of the suite cannot run inside the suite) and the conftest default.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file meta/test_telemetry_isolation.py

Stdlib only; never imports `_hookharness`, never reads the live telemetry file.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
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


rt = _load("run_tests_telemetry_probe", "run_tests.py")

ROW = json.dumps({"event_name": "hook.deny", "session_id": "u2", "hook": "protected-path-gate"}) + "\n"


class TelemetryGuardTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="tel-iso-")
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, "events.ndjson")
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(ROW * 3)
        env = mock.patch.dict(os.environ, {"LAIATH_HOOK_TEST_TELEMETRY": self.path})
        env.start()
        self.addCleanup(env.stop)
        leaks = mock.patch.object(rt, "_TELEMETRY_LEAKS", [])
        leaks.start()
        self.addCleanup(leaks.stop)

    def _run_execute(self, appender):
        fake = {"file": "x.py", "ok": True, "passed": True, "xfail": False, "timed_out": False,
                "dt": 0.0, "returncode": 0, "output": ""}

        def run_one(f, timeout):
            appender()
            return dict(fake)

        manifest = {"x.py": {"est_s": 0, "covers": ()}}
        with mock.patch.object(rt, "run_one", run_one), mock.patch.object(rt, "MANIFEST", manifest), \
                contextlib.redirect_stdout(io.StringIO()):
            rt._execute(["x.py"], 1, 5)

    def test_path_defaults_to_real_checkout_file_without_override(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("LAIATH_HOOK_TEST_TELEMETRY")
            self.assertEqual(rt.telemetry_events_path(),
                             os.path.join(rt.REPO_ROOT, ".laiath", "telemetry", "events.ndjson"))

    def test_unchanged_file_has_no_growth_and_run_does_not_fail(self):
        before = rt.telemetry_size()
        self.assertEqual(rt.telemetry_growth(before), [])
        self._run_execute(lambda: None)
        self.assertEqual(rt._TELEMETRY_LEAKS, [])
        # `_finish` with no failure and no leak returns normally
        with mock.patch.object(rt._hooksnapshot, "remove_snapshot"), mock.patch.object(rt, "_disown_snapshot"), \
                contextlib.redirect_stdout(io.StringIO()):
            rt._finish([{"file": "x.py", "ok": True, "xfail": False, "dt": 0.0, "passed": True,
                         "timed_out": False, "returncode": 0, "output": ""}], "/nonexistent", {"sha": "0" * 12})

    def test_growth_during_run_is_detected_and_fails_the_run(self):
        def append():
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(ROW * 2)

        self._run_execute(append)
        self.assertEqual(len(rt._TELEMETRY_LEAKS), 2)
        out = io.StringIO()
        with mock.patch.object(rt, "_disown_snapshot"), contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as cm:
                rt._finish([{"file": "x.py", "ok": True, "xfail": False, "dt": 0.0, "passed": True,
                             "timed_out": False, "returncode": 0, "output": ""}], "/nonexistent",
                           {"sha": "0" * 12})
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("TELEMETRY-LEAK", out.getvalue())
        self.assertIn("session='u2'", out.getvalue())

    def test_rows_of_a_live_uuid_session_that_wrote_before_the_run_are_not_a_leak(self):
        live = "00000000-0000-4000-8000-000000000000"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event_name": "claim.child_launched", "session_id": live}) + "\n")

        def append():
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"event_name": "claim.child_launched", "session_id": live}) + "\n")

        self._run_execute(append)
        self.assertEqual(rt._TELEMETRY_LEAKS, [])

    def test_uuid_session_not_seen_before_the_run_and_test_ids_stay_leaks(self):
        def append():
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"event_name": "hook.deny", "session_id": "u2"}) + "\n")
                f.write(json.dumps({"event_name": "hook.deny",
                                    "session_id": "11111111-2222-3333-4444-555555555555"}) + "\n")

        self._run_execute(append)
        self.assertEqual(len(rt._TELEMETRY_LEAKS), 2)


class ConftestGuardTests(unittest.TestCase):

    def test_conftest_names_the_checkout_when_the_variable_is_unset(self):
        env = {k: v for k, v in os.environ.items() if k != "LAIATH_HOOK_TEST_CHECKOUT"}
        code = ("import os,runpy,sys; runpy.run_path(sys.argv[1]); print(os.environ['LAIATH_HOOK_TEST_CHECKOUT'])")
        r = subprocess.run([sys.executable, "-I", "-c", code, os.path.join(TESTS_DIR, "conftest.py")],
                           env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(os.path.realpath(r.stdout.strip()), os.path.realpath(rt.REPO_ROOT))

    def test_conftest_keeps_a_value_the_runner_set(self):
        env = dict(os.environ, LAIATH_HOOK_TEST_CHECKOUT="/runner/value")
        code = ("import os,runpy,sys; runpy.run_path(sys.argv[1]); print(os.environ['LAIATH_HOOK_TEST_CHECKOUT'])")
        r = subprocess.run([sys.executable, "-I", "-c", code, os.path.join(TESTS_DIR, "conftest.py")],
                           env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(r.stdout.strip(), "/runner/value")


if __name__ == "__main__":
    unittest.main()
