#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for post-testset-lint.py (F3a).

Run with either:
    python -m unittest .claude/hooks/tests/test_post_testset_lint.py -v
    python -m pytest .claude/hooks/tests/test_post_testset_lint.py -v

No external dependencies beyond pyyaml (already required by validation_status.py).
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE_PATH = os.path.join(HERE, "..", "post-testset-lint.py")
SCRIPTS_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".laiath", "scripts"))

# Pre-import validation_status (and the `common` package it pulls in) against
# the REAL sys.stdin, before any test below monkeypatches sys.stdin with a
# StringIO. `common/__init__.py` reconfigures stdin/stdout/stderr for UTF-8 on
# import, and StringIO's inherited `detach()` raises `UnsupportedOperation` --
# importing once now means later `from validation_status import ...` calls
# inside the hook just hit the sys.modules cache, matching how the hook
# actually runs in production (against a real stdin pipe).
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
import validation_status  # noqa: E402,F401


def _load_module():
    spec = importlib.util.spec_from_file_location("post_testset_lint", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hook = _load_module()

# Verbatim from the 1490 validation-testset.yaml (both `machine: local` with a
# run.cmd that matches the GPU-signature regex -- see _machine_error).
L10_L12_AND_NEW_PID_FIXTURE = """
cases:
  - id: L10
    title: "laiath-kernels lib tests (non-sycl T1)"
    provenance: {pool: catalog, pid: "ci/t1-unit/rust/laiath-kernels", anchors: ["workloads/tests_catalog.csv:109"]}
    new: false
    tier: full
    est_min: 3
    machine: local
    run: {cmd: "cd laiath && cargo test -p laiath-kernels --lib"}
    pass: "cargo test exit 0"
    baseline: PASS
    evidence_required:
      - {pattern: 'test result: ok\\. [1-9]', why: "positive evidence"}
    acs: [AC4]

  - id: L12
    title: "laiath-api tests (cache_session handlers: pin_mode parse, invalid_pin_mode 400, status map)"
    provenance: {pool: catalog, pid: "ci/t1-unit/rust/laiath-api", anchors: ["workloads/tests_catalog.csv:105"]}
    new: false
    tier: full
    est_min: 5
    machine: local
    run: {cmd: "cd laiath && cargo test -p laiath-api --features sycl,http"}
    pass: "cargo test exit 0"
    baseline: PASS
    evidence_required:
      - {pattern: 'test result: ok\\. [1-9]', why: "positive evidence"}
    acs: [AC3, AC4]

  - id: N1
    title: "new pid case (depends on F0's new/ classification)"
    provenance: {pool: new, pid: "new/ci/t1-unit/rust/laiath-cache::x", anchors: ["x"]}
    new: true
    tier: smoke
    est_min: 1
    machine: local
    run: {cmd: "cargo test -p laiath-cache --lib"}
    pass: "cargo test exit 0"
    baseline: "n/a"
"""

MALFORMED_YAML = """
cases:
  - id: BAD
    provenance: {pool: catalog, pid: "x"
"""

# Minimal v2 testset with a deliberate S1 lint error (duplicate `--max-ctx`
# flag in server.argv, mirroring #1490 layer 6) so the hook's lint_testset
# integration has something concrete to surface.
V2_LINT_ERROR_FIXTURE = """
schema: validation-testset/v2
task_type: [MAINT]
cases:
  - id: Z1
    title: "server case with a duplicate argv flag"
    provenance: {pool: new, pid: "new/harness/unit/z1", anchors: []}
    new: true
    prompt_source: "n/a — hook lint-surface test"
    tier: smoke
    est_min: 1
    machine: local
    server:
      profile: none
      argv: ["--max-ctx", "4096", "--max-ctx", "8192"]
      env: {}
      formula: {page_size: 64, max_ctx: 4096, pool_blocks: 160}
    run: {cmd: "echo ok; exit 0"}
    pass: "exit 0"
"""

V1_ISSUE1490_FIXTURE_PATH = os.path.join(
    SCRIPTS_DIR, "tests", "fixtures", "testset-v1-issue1490.yaml"
)


def _run_lint(payload) -> tuple[int, str]:
    old_stdin = sys.stdin
    sys.stdin = io.StringIO(json.dumps(payload))
    buf = io.StringIO()
    code = 0
    try:
        with redirect_stdout(buf):
            try:
                hook.main()
            except SystemExit as e:
                code = e.code or 0
    finally:
        sys.stdin = old_stdin
    return code, buf.getvalue()


def _write_testset(tmp_dir: str, content: str) -> str:
    task_dir = os.path.join(tmp_dir, ".laiath", "tasks", "some-task")
    os.makedirs(task_dir, exist_ok=True)
    path = os.path.join(task_dir, "validation-testset.yaml")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


class FixtureFindingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_l10_l12_machine_findings_and_new_pid_classifies(self) -> None:
        path = _write_testset(self._tmp.name, L10_L12_AND_NEW_PID_FIXTURE)
        code, out = _run_lint({"tool_name": "Write", "tool_input": {"file_path": path}})
        self.assertEqual(code, 0)
        self.assertTrue(out.strip(), "expected findings for L10/L12 machine errors")
        msg = json.loads(out)["hookSpecificOutput"]["additionalContext"]
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG. Old banner pinned; M1 form is now
        # "post-testset-lint: warned (lint-findings) - ..." (post-testset-lint.py msg).
        self.assertTrue(msg.startswith("post-testset-lint: warned (lint-findings) - "))
        self.assertIn("NEXT: fix them, then run validation_status.py lint", msg)
        self.assertIn("L10:", msg)
        self.assertIn("L12:", msg)
        self.assertNotIn("unclassified", msg)
        # exactly 2 machine findings (L10 + L12), 0 unclassified
        self.assertEqual(msg.count("machine:"), 2)

    def test_v2_lint_findings_surface(self) -> None:
        """A v2 testset with a deliberate S1 (duplicate argv flag) lint
        error is surfaced by the hook, formatted `<rule_id> <case_id>: <msg>`
        (plan.md WP3)."""
        path = _write_testset(self._tmp.name, V2_LINT_ERROR_FIXTURE)
        code, out = _run_lint({"tool_name": "Write", "tool_input": {"file_path": path}})
        self.assertEqual(code, 0)
        self.assertTrue(out.strip(), "expected a lint finding for the duplicate argv flag")
        msg = json.loads(out)["hookSpecificOutput"]["additionalContext"]
        self.assertIn("S1 Z1:", msg)
        self.assertIn("duplicate flag", msg)

    def test_v1_legacy_nudge(self) -> None:
        """The real #1490 v1 legacy testset lints with only warnings (W1
        v1-schema nudge) and no error-severity finding
        (plan.md WP3; matches `_test_validation_lint.py`'s `legacy` suite)."""
        with open(V1_ISSUE1490_FIXTURE_PATH, "r", encoding="utf-8") as f:
            content = f.read()
        path = _write_testset(self._tmp.name, content)
        code, out = _run_lint({"tool_name": "Write", "tool_input": {"file_path": path}})
        self.assertEqual(code, 0)
        self.assertTrue(out.strip(), "expected the W1 legacy-schema nudge")
        msg = json.loads(out)["hookSpecificOutput"]["additionalContext"]
        # HOOK-CHANGE-TRIAGE hook-message-contract: post-testset-lint.py prints only the first 5
        # findings (SID-009 M3); failure was "'W1 :' not found in
        # post-testset-lint: warned (lint-findings) - ult-in-tier C01...": W1 sorts behind five ult-in-tier
        # findings; verdict: TEST-WRONG (the cap is the plan, and the NEXT line names validation_status.py lint,
        # which prints all); evidence: post-testset-lint.py; action: test edited, W1 and the G-rule checks now
        # run on the complete finding list from the hook's own collector, the message is checked for its shape.
        self.assertTrue(msg.startswith("post-testset-lint: warned (lint-findings) - "))
        self.assertIn("NEXT: fix them, then run validation_status.py lint", msg)
        findings, _ = hook._collect_findings(__import__("pathlib").Path(path).parent)
        joined = "\n".join(findings)
        self.assertIn("W1 :", joined)
        # HOOK-CHANGE-TRIAGE hook-message-contract: the W1 and unclassified checks now read the finding list from hook._collect_findings, not the capped message text above;
        # failure was "'W1 :' not in the five-finding message", which is the cap, not a lint miss;  verdict: TEST-WRONG;
        # evidence: SID-009 M3 caps the printed findings and the NEXT line sends the reader to validation_status.py lint for all of them; action: test edited.
        self.assertNotIn("unclassified", joined)
        # No G1/G2/G3 (the only rules `lint_testset` treats as hard errors
        # regardless of schema) and no pre-existing machine-error findings.
        # HOOK-CHANGE-TRIAGE hook-message-contract: the G1, G2 and G3 absence checks moved with the W1 check from msg to the full joined finding list;
        # failure was "a G-rule hit sorted behind the cap would have passed assertNotIn on the truncated msg";  verdict: TEST-WRONG;
        # evidence: asserting on msg could not see findings past the cap, while hook._collect_findings returns all of them (same source as the line above); action: test edited.
        self.assertNotIn("G1 ", joined)
        self.assertNotIn("G2 ", joined)
        self.assertNotIn("G3 ", joined)


class NonTestsetPathTests(unittest.TestCase):
    def test_non_testset_path_silent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            other = os.path.join(tmp, "some_other_file.yaml")
            with open(other, "w", encoding="utf-8") as f:
                f.write("cases: []\n")
            code, out = _run_lint({"tool_name": "Write", "tool_input": {"file_path": other}})
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "")

    def test_non_write_edit_tool_silent(self) -> None:
        code, out = _run_lint({"tool_name": "Bash", "tool_input": {"file_path": "x"}})
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "")


class MalformedYamlTests(unittest.TestCase):
    def test_malformed_yaml_reports_not_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_testset(tmp, MALFORMED_YAML)
            code, out = _run_lint({"tool_name": "Write", "tool_input": {"file_path": path}})
        self.assertEqual(code, 0)
        self.assertTrue(out.strip(), "malformed yaml should still report a finding")
        msg = json.loads(out)["hookSpecificOutput"]["additionalContext"]
        self.assertIn("yaml parse error", msg)


class NonMappingRootTests(unittest.TestCase):
    """A YAML list/empty-file root must never crash the hook (done-audit
    followup 09-28-validation-ladder-debug-roi): it stays fail-open AND
    reports the same G4 finding `validation_status.py` surfaces."""

    def test_list_root_reports_g4_not_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_testset(tmp, "- a\n- b\n")
            code, out = _run_lint({"tool_name": "Write", "tool_input": {"file_path": path}})
        self.assertEqual(code, 0)
        self.assertTrue(out.strip(), "expected a G4 finding for the list-root testset")
        msg = json.loads(out)["hookSpecificOutput"]["additionalContext"]
        self.assertIn("G4 :", msg)
        self.assertIn("testset root must be a mapping (got list)", msg)

    def test_empty_file_silent_not_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_testset(tmp, "")
            code, out = _run_lint({"tool_name": "Write", "tool_input": {"file_path": path}})
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "")


class NeverBlocksTests(unittest.TestCase):
    def test_lint_hook_never_blocks_on_error(self) -> None:
        old_stdin = sys.stdin
        sys.stdin = io.StringIO("not json")
        buf = io.StringIO()
        code = 0
        try:
            with redirect_stdout(buf):
                try:
                    hook.main()
                except SystemExit as e:
                    code = e.code or 0
        finally:
            sys.stdin = old_stdin
        self.assertEqual(code, 0)
        self.assertEqual(buf.getvalue().strip(), "")

    def test_missing_file_on_disk_never_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, ".laiath", "tasks", "ghost", "validation-testset.yaml")
            code, out = _run_lint({"tool_name": "Edit", "tool_input": {"file_path": missing}})
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "")


if __name__ == "__main__":
    unittest.main()
