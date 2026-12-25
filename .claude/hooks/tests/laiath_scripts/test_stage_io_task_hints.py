#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Subprocess tests: the text and checks of the stage table `.laiath/stage-io.json` as `stage_io.py` prints them.

  Hints      `next` names the repo-relative task dir (a bare task name is rejected by the scripts the hint names),
             never names `set-type` after the type is set, and names no step that holds for one OS only when the
             step works on both; `order --brief` lists the task start step before the first dispatch.
  Analysis   the analysis stage check for a task whose input is a GGUF file requires the analysis document, also
             when the capability probe of the file passes.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file laiath_scripts/test_stage_io_task_hints.py
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402,F401  (snapshot import keeps the manifest reachability rule)

REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
SCRIPTS = os.path.join(REPO_ROOT, ".laiath", "scripts")
STAGE_IO = os.path.join(SCRIPTS, "stage_io.py")
sys.path.insert(0, os.path.join(SCRIPTS, "tests"))
import gguf_fixture  # noqa: E402

ANCHORS = ("Inputs", "Metadata diff", "Tensor diff", "Layer pattern", "Tokenizer and chat template",
           "Nearest integrated model", "Engine impact", "Kernel impact", "Risks")


def run_stage_io(*args):
    p = subprocess.run([sys.executable, STAGE_IO, *args], capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout, p.stderr


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name
        os.makedirs(os.path.join(self.root, ".laiath", "tasks"))

    def task(self, name, task_type=None, prd=True):
        d = os.path.join(self.root, ".laiath", "tasks", name)
        os.makedirs(d)
        meta = {"task_type": task_type} if task_type else {}
        with open(os.path.join(d, "task.json"), "w", encoding="utf-8") as fh:
            json.dump({"meta": meta}, fh)
        if prd:
            with open(os.path.join(d, "prd.md"), "w", encoding="utf-8") as fh:
                fh.write("# request\n")
        return d

    def next_line(self, d):
        rc, out, err = run_stage_io("next", d)
        self.assertEqual(rc, 0, err)
        return out.splitlines()[0], out


class Hints(Base):
    def test_next_hint_names_the_repo_relative_task_dir_not_the_bare_name(self):
        d = self.task("t-readiness", "model-enable")
        head, _ = self.next_line(d)
        self.assertIn("STAGE-IO next: S0b ", head)
        self.assertIn("--task .laiath/tasks/t-readiness", head)
        self.assertNotIn("<task>", head)
        self.assertNotIn("<dir>", head)

    def test_the_host_ready_missing_text_names_the_repo_relative_task_dir(self):
        d = self.task("t-readiness2", "model-enable")
        _, out, _ = run_stage_io("check", "S0b", d, "--kind", "produces")
        self.assertIn("host_ready.py check --task .laiath/tasks/t-readiness2", out)

    def test_no_set_type_hint_once_the_type_is_set(self):
        d = self.task("t-typed", "model-enable", prd=False)
        head, _ = self.next_line(d)
        self.assertIn("STAGE-IO next: S0 ", head)
        self.assertNotIn("set-type", head)
        self.assertIn("prd.md", head)

    def test_set_type_hint_stays_while_the_type_is_unset(self):
        d = self.task("t-untyped", None)
        head, _ = self.next_line(d)
        self.assertIn("STAGE-IO next: S0 ", head)
        self.assertIn("task.py set-type .laiath/tasks/t-untyped", head)

    def test_set_type_hint_stays_for_a_light_type_on_a_model_input(self):
        d = self.task("t-light-gguf", "doc", prd=False)
        with open(os.path.join(d, "prd.md"), "w", encoding="utf-8") as fh:
            fh.write("Enable the model in Foo-Q8_0.gguf\n")
        head, _ = self.next_line(d)
        self.assertIn("STAGE-IO next: S0 ", head)
        self.assertIn("set-type", head)

    def test_light_type_without_a_box_gets_no_heavy_only_rows(self):
        d = self.task("t-light-general", "general", prd=False)
        with open(os.path.join(d, "prd.md"), "w", encoding="utf-8") as fh:
            fh.write("Tidy a harness script\n")
        head, rest = self.next_line(d)
        self.assertEqual(head, "STAGE-IO next: done")
        self.assertNotIn("S1", head)

    def test_light_type_with_a_box_still_gets_the_platform_row(self):
        d = self.task("t-light-box", "general", prd=False)
        with open(os.path.join(d, "prd.md"), "w", encoding="utf-8") as fh:
            fh.write("Tidy a harness script\n")
        with open(os.path.join(d, "host-ready.json"), "w", encoding="utf-8") as fh:
            fh.write("{}")
        head, _ = self.next_line(d)
        self.assertTrue(head.startswith("STAGE-IO next: S0b ") or head.startswith("STAGE-IO next: S1 "), head)

    def test_heavy_type_still_reaches_the_platform_row(self):
        d = self.task("t-heavy-s1", "feature-enable", prd=False)
        with open(os.path.join(d, "prd.md"), "w", encoding="utf-8") as fh:
            fh.write("Add a feature\n")
        with open(os.path.join(d, "host-ready.json"), "w", encoding="utf-8") as fh:
            fh.write("{}")
        head, _ = self.next_line(d)
        self.assertNotEqual(head, "STAGE-IO next: done")
        # c12: the next stage is the platform row (S0b host check or S1), not any other non-done line
        self.assertTrue(head.startswith("STAGE-IO next: S0b ") or head.startswith("STAGE-IO next: S1 "), head)

    def test_order_ids_is_one_short_line_with_the_brief_pointer(self):
        rc, out, _ = run_stage_io("order", "--ids")
        self.assertEqual(rc, 0)
        self.assertEqual(len(out.strip().splitlines()), 1)
        self.assertLess(len(out), 1200)
        self.assertIn("S1 platform profile", out)
        self.assertIn("order --brief", out)

    def test_order_hints_use_a_placeholder_dir_and_name_no_os_only_step(self):
        rc, out, _ = run_stage_io("order", "--brief")
        self.assertEqual(rc, 0)
        s1 = [ln for ln in out.splitlines() if ln.startswith("S1 ")][0]
        self.assertNotIn("Windows only", s1)
        self.assertIn("platform_profile.py measure", s1)
        self.assertIn("--exec-target", s1)
        self.assertIn("--os", s1)
        self.assertNotIn("{task_rel}", out)
        self.assertIn(".laiath/tasks/<task>", out)

    def test_order_lists_the_task_start_step_between_platforms_and_analysis(self):
        _, out, _ = run_stage_io("order", "--brief")
        ids = [ln.split()[0] for ln in out.splitlines() if ln.strip()]
        self.assertEqual(ids[:3], ["S0", "S0b", "S1"])
        line = [ln for ln in out.splitlines() if ln.startswith("S1b ")]
        self.assertEqual(len(line), 1, out)
        self.assertIn("task.py start .laiath/tasks/<task>", line[0])
        self.assertIn("subtasks.py add", line[0])
        self.assertEqual(ids.index("S1b"), ids.index("S1") + 1)
        self.assertEqual(ids.index("S2"), ids.index("S1b") + 1)

    def test_the_task_start_step_never_stops_next(self):
        d = self.task("t-start", "model-enable")
        rc, out, _ = run_stage_io("check", "S1b", d, "--kind", "all")
        self.assertEqual((rc, out.strip()), (0, ""))


class PrReviewPipeline(Base):
    def test_s0_hint_lists_pr_review(self):
        d = self.task("t-untyped-pr", None)
        head, _ = self.next_line(d)
        self.assertIn("STAGE-IO next: S0 ", head)
        self.assertIn("pr-review", head)

    def test_next_on_a_pr_review_task_after_s1b_names_r0(self):
        d = self.task("t-pr", "pr-review")
        with open(os.path.join(d, "host-ready.json"), "w", encoding="utf-8") as fh:
            json.dump({"schema": "laiath.host-ready/v1", "items": [{"id": "ram", "status": "ok"}]}, fh)
        head, _ = self.next_line(d)
        self.assertIn("STAGE-IO next: R0 ", head)
        self.assertIn("pr_review.py intake .laiath/tasks/t-pr", head)
        rc, out, _ = run_stage_io("check", "S1b", d, "--kind", "all")
        self.assertEqual((rc, out.strip()), (0, ""))
        rc, out, _ = run_stage_io("check", "S3", d, "--kind", "all")
        self.assertIn("n/a", out)


class AnalysisOutputs(Base):
    def heavy_task_with_gguf(self, name):
        d = self.task(name, "model-enable")
        gguf = gguf_fixture.minimal_dense(pathlib.Path(d) / "m.gguf")
        with open(os.path.join(d, "intake.json"), "w", encoding="utf-8") as fh:
            json.dump({"gguf_path": str(gguf)}, fh)
        return d

    def analysis_line(self, d):
        rc, out, _ = run_stage_io("check", "S2", d, "--kind", "produces")
        return rc, out

    def test_a_gguf_task_without_the_analysis_document_is_missing(self):
        d = self.heavy_task_with_gguf("t-gguf-no-doc")
        rc, out = self.analysis_line(d)
        self.assertEqual(rc, 1, out)
        self.assertIn("analysis-outputs missing", out)
        self.assertIn("gguf-analysis.md", out)

    def test_a_gguf_task_with_a_complete_analysis_document_passes(self):
        d = self.heavy_task_with_gguf("t-gguf-doc")
        with open(os.path.join(d, "gguf-analysis.md"), "w", encoding="utf-8") as fh:
            fh.write("".join("## %s\n\ntext\n\n" % a for a in ANCHORS))
        rc, out = self.analysis_line(d)
        self.assertEqual(rc, 0, out)
        self.assertIn("analysis-outputs ok", out)

    def test_a_gguf_task_with_an_incomplete_analysis_document_is_missing(self):
        d = self.heavy_task_with_gguf("t-gguf-partial")
        with open(os.path.join(d, "gguf-analysis.md"), "w", encoding="utf-8") as fh:
            fh.write("## Inputs\n\ntext\n")
        rc, out = self.analysis_line(d)
        self.assertEqual(rc, 1, out)
        self.assertIn("lacks heading", out)

    def test_a_task_without_a_gguf_path_is_unchanged(self):
        d = self.task("t-no-gguf", "model-enable")
        with open(os.path.join(d, "intake.json"), "w", encoding="utf-8") as fh:
            json.dump({"hf_url": "https://example.invalid/x"}, fh)
        os.makedirs(os.path.join(d, "scope"))
        with open(os.path.join(d, "scope", "scope.json"), "w", encoding="utf-8") as fh:
            json.dump({"capabilities": [{"id": "ar_decode", "state": "include", "evidence": "x"}]}, fh)
        rc, out = self.analysis_line(d)
        self.assertEqual(rc, 0, out)


if __name__ == "__main__":
    unittest.main()
