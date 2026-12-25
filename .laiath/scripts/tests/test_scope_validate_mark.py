# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`scope_validate.py --mark` checks the files a scope mark pass leaves: the stub scope.json and
`scope/gguf-input.md` (candidates, the proposed one, the confirm line when several candidates remain)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scope_validate.py"
WORKFLOW = Path(__file__).resolve().parents[2] / "workflow.md"
STAGE_DOC = Path(__file__).resolve().parents[3] / "docs" / "harness" / "scope-stage.md"

ONE_CANDIDATE = (
    "# GGUF input\n\n"
    "- candidate: acme/Model-7B-GGUF file Model-7B-Q8_0.gguf\n"
    "- proposed: acme/Model-7B-GGUF file Model-7B-Q8_0.gguf\n"
)
TWO_CANDIDATES = (
    "# GGUF input\n\n"
    "- candidate: acme/Model-7B-GGUF file Model-7B-Q8_0.gguf\n"
    "- candidate: acme/Model-7B-GGUF file Model-7B-Q4_K_M.gguf\n"
    "- proposed: acme/Model-7B-GGUF file Model-7B-Q8_0.gguf\n"
    "which GGUF: main/user to confirm\n"
)


def _task(root, scope=None, gguf_input=None):
    t = Path(root) / "task"
    (t / "scope").mkdir(parents=True)
    (t / "scope" / "scope.json").write_text(
        json.dumps(scope if scope is not None else {"gguf_analysis": "gguf-analysis.md"}), encoding="utf-8")
    if gguf_input is not None:
        (t / "scope" / "gguf-input.md").write_text(gguf_input, encoding="utf-8")
    return t


def _mark(task, *extra):
    return subprocess.run([sys.executable, str(SCRIPT), str(task), "--mark", *extra],
                          capture_output=True, text=True)


class MarkPassFiles(unittest.TestCase):
    def check(self, scope=None, gguf_input=None):
        with tempfile.TemporaryDirectory() as d:
            return _mark(_task(d, scope, gguf_input))

    def test_mark_pass_stub_with_one_candidate_passes(self):
        r = self.check(gguf_input=ONE_CANDIDATE)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_mark_pass_stub_with_confirm_line_for_several_candidates_passes(self):
        r = self.check(gguf_input=TWO_CANDIDATES)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_missing_gguf_input_fails(self):
        r = self.check(gguf_input=None)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("gguf-input.md", r.stdout)

    def test_gguf_input_without_candidate_fails(self):
        r = self.check(gguf_input="# GGUF input\n\n- proposed: none yet\n")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("candidate", r.stdout)

    def test_gguf_input_without_proposed_fails(self):
        r = self.check(gguf_input="- candidate: acme/Model-7B-GGUF file Model-7B-Q8_0.gguf\n")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("proposed", r.stdout)

    def test_several_candidates_without_confirm_line_fail(self):
        r = self.check(gguf_input=TWO_CANDIDATES.replace("which GGUF: main/user to confirm\n", ""))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("which GGUF: main/user to confirm", r.stdout)

    def test_full_scope_file_fails_the_mark_mode(self):
        full = {"gguf_analysis": "gguf-analysis.md", "schema": "laiath.scope/v2", "components": []}
        r = self.check(scope=full, gguf_input=ONE_CANDIDATE)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)

    def test_json_output_names_the_rule(self):
        with tempfile.TemporaryDirectory() as d:
            r = _mark(_task(d), "--json")
        self.assertEqual(r.returncode, 1)
        self.assertEqual(json.loads(r.stdout)[0]["rule"], "scope-mark")


class MarkPassText(unittest.TestCase):
    def test_workflow_step_1b_names_the_mark_check(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("scope_validate.py", text)
        self.assertTrue(any("mark pass" in ln and "--mark" in ln for ln in text.splitlines()),
                        "no workflow line pairs `mark pass` with `--mark`")

    def test_stage_doc_agrees_with_the_validator(self):
        text = STAGE_DOC.read_text(encoding="utf-8")
        self.assertNotIn("has no mark mode", text)
        self.assertIn("--mark", text)


if __name__ == "__main__":
    unittest.main()
