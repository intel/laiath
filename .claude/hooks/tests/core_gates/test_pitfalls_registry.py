#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Pitfall registry: schema lint, one pinned test per row (sample trigger and signature match, owner doc exists),
absent_re matches invocation forms only, and a mutated registry fails the lint (positive control).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_pitfalls_registry.py
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT as ROOT  # noqa: E402

sys.path.insert(0, HOOKS_DIR)

import _pitfalls  # noqa: E402

EXPECTED_IDS = {"P-LAUNCH-LIBPATH", "P-MODEL-ID-UNSERVED", "P-SMOKE-FIRST", "P-DISK-QUOTA",
                "P-DEVICE-NOT-READY", "P-ENV-MISSING-TOOL"}


def _rows():
    return _pitfalls.load(ROOT)


def _row(rid):
    return next(r for r in _rows() if r["id"] == rid)


class RegistryLint(unittest.TestCase):
    def test_shipped_registry_lints_clean(self):
        self.assertEqual(_pitfalls.lint(ROOT), [])

    def test_lint_cli_exits_zero(self):
        r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, "_pitfalls.py"), "--lint", ROOT],
                           capture_output=True, text=True, timeout=30, cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_expected_rows_present(self):
        self.assertEqual({r["id"] for r in _rows()}, EXPECTED_IDS)

    def test_mutated_registry_fails_lint(self):
        """Positive control: break one sample and the lint must report it."""
        doc = {"schema": _pitfalls.SCHEMA, "pitfalls": copy.deepcopy(_rows())}
        doc["pitfalls"][0]["sample_signature"] = "nothing relevant here"
        doc["pitfalls"][1]["sample_trigger"] = {"tool": "Bash", "command": "echo hi"}
        with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, ".laiath", "tmp") if os.path.isdir(
                os.path.join(ROOT, ".laiath", "tmp")) else None) as d:
            os.makedirs(os.path.join(d, "docs", "harness"))
            with open(os.path.join(d, _pitfalls.REGISTRY), "w", encoding="utf-8") as fh:
                json.dump(doc, fh)
            errs = _pitfalls.lint(d)
        joined = "\n".join(errs)
        self.assertIn("sample_signature does not match", joined)
        self.assertIn("sample_trigger does not match", joined)


class PerRow(unittest.TestCase):
    def test_each_row_is_pinned(self):
        for r in _rows():
            with self.subTest(row=r["id"]):
                st = r["sample_trigger"]
                self.assertEqual(len(_pitfalls.match_command([r], st["command"], None)), 1)
                if r.get("signature"):
                    self.assertEqual(_pitfalls.match_output([r], r["sample_signature"]), [r])
                self.assertTrue(os.path.isfile(os.path.join(ROOT, r["owner_doc"])), r["owner_doc"])
                self.assertTrue(os.path.isfile(os.path.join(ROOT, r["owner_test"])), r["owner_test"])
                adv = _pitfalls.format_advisory(r)
                self.assertTrue(adv.startswith("PITFALL " + r["id"]))
                self.assertLessEqual(len(adv), _pitfalls.MAX_ADVISORY)

    def test_launch_libpath_triggers_and_ignores(self):
        rows = [_row("P-LAUNCH-LIBPATH")]
        for cmd in ("./laiath-api --port 1", "cd x && nohup ./target/release/laiath-api -m a", "A=1 laiath-api",
                    "cargo run --release -p laiath-api"):
            self.assertTrue(_pitfalls.match_command(rows, cmd, "debug"), cmd)
        for cmd in ("ls laiath-api-notes", "git log --oneline"):
            self.assertFalse(_pitfalls.match_command(rows, cmd, "debug"), cmd)

    def test_absent_re_cancels_on_invocation_forms_only(self):
        rows = [_row("P-LAUNCH-LIBPATH")]
        cancel = ("bash tools/server/laiath_server.sh start --model m && ./laiath-api",
                  "tools/server/laiath_server.sh smoke; ./laiath-api -m x",
                  "source tools/server/lib_laiath_server.sh\nlaiath_start m\n./laiath-api -m x")
        for cmd in cancel:
            self.assertFalse(_pitfalls.match_command(rows, cmd, None), cmd)
        keep = ("# use tools/server/laiath_server.sh start\n./laiath-api -m x",
                "echo tools/server/laiath_server.sh start; ./laiath-api -m x",
                "echo source lib_laiath_server.sh; ./laiath-api -m x")
        for cmd in keep:
            self.assertTrue(_pitfalls.match_command(rows, cmd, None), cmd)

    def test_model_default_literal_triggers_served_id_does_not(self):
        rows = [_row("P-MODEL-ID-UNSERVED")]
        bad = "python3 -c \"import requests; requests.post(u + '/v1/chat/completions', json={'model': 'default'})\""
        good = "curl -s localhost:1/v1/chat/completions -d '{\"model\": \"Qwen4-35B\"}'"
        self.assertTrue(_pitfalls.match_command(rows, bad, None))
        self.assertFalse(_pitfalls.match_command(rows, good, None))

    def test_smoke_first_cancelled_by_smoke_call(self):
        rows = [_row("P-SMOKE-FIRST")]
        self.assertTrue(_pitfalls.match_command(rows, "bash run_all.sh", None))
        self.assertFalse(_pitfalls.match_command(rows, "tools/server/laiath_server.sh smoke; bash run_all.sh", None))

    def test_agent_filter(self):
        r = copy.deepcopy(_row("P-DISK-QUOTA"))
        r["trigger"]["agents"] = ["runner"]
        self.assertFalse(_pitfalls.match_command([r], "rm -rf x", "debug"))
        self.assertTrue(_pitfalls.match_command([r], "rm -rf x", "runner"))

    def test_no_task_local_ids_in_row_text(self):
        import re
        pat = re.compile(r"\b(d-[a-z]|HG-\d|DA-\d|RT-\d|WP\d|FIX\d)")
        for r in _rows():
            for k in ("prevention", "fix"):
                self.assertIsNone(pat.search(r[k]), (r["id"], k))


if __name__ == "__main__":
    unittest.main()
