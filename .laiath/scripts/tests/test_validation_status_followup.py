# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for and in validation_status.py."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import validation_status as VS  # noqa: E402


def _run_redteam_verify(repo: Path, task: Path) -> tuple[int, str]:
    buf = io.StringIO()
    args = argparse.Namespace(task_dir=str(task), verify=True, only="plan")
    with mock.patch.object(VS, "get_repo_root", return_value=repo):
        with contextlib.redirect_stdout(buf):
            rc = VS.cmd_redteam(args)
    return rc, buf.getvalue()


def _run_ra(repo: Path, task: Path) -> tuple[int, str]:
    buf = io.StringIO()
    args = argparse.Namespace(task_dir=str(task), id=None)
    with mock.patch.object(VS, "get_repo_root", return_value=repo):
        with contextlib.redirect_stdout(buf):
            rc = VS.cmd_ra(args)
    return rc, buf.getvalue()


class TestHG031OutsideH2RA(unittest.TestCase):
    def test_no_h2_with_subheading_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            task = repo / ".laiath" / "tasks" / "t1"
            task.mkdir(parents=True)
            (task / "plan.md").write_text(
                "# Plan\n\n### 6.1 Runtime assumptions\n\nno yaml here\n",
                encoding="utf-8",
            )
            rows, errs = VS._ra_load(task)
            self.assertEqual(rows, [])
            self.assertTrue(errs)
            rc_rt, out_rt = _run_redteam_verify(repo, task)
            self.assertEqual(rc_rt, 3)
            self.assertIn("RT-OPEN RA-FORM plan", out_rt)
            rc_ra, out_ra = _run_ra(repo, task)
            self.assertEqual(rc_ra, 2)
            self.assertIn("RA-FORM", out_ra)

    def test_no_h2_with_fenced_ra_yaml_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            task = repo / ".laiath" / "tasks" / "t2"
            task.mkdir(parents=True)
            (task / "plan.md").write_text(
                "# Plan\n\n## Notes\n\n```yaml\nra:\n  - id: RA-1\n    class: environment\n```\n",
                encoding="utf-8",
            )
            rows, errs = VS._ra_load(task)
            self.assertEqual(rows, [])
            self.assertTrue(errs)
            rc_rt, out_rt = _run_redteam_verify(repo, task)
            self.assertEqual(rc_rt, 3)
            self.assertIn("RT-OPEN RA-FORM plan", out_rt)

    def test_none_h2_plus_outside_ra_still_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            task = repo / ".laiath" / "tasks" / "t3"
            task.mkdir(parents=True)
            (task / "plan.md").write_text(
                "# Plan\n\n## 6. Runtime assumptions\n\nnone: no runtime assumptions\n\n"
                "## 7. Appendix\n\n#### Runtime assumptions\n\n```yml\nra:\n  - id: RA-2\n```\n",
                encoding="utf-8",
            )
            rows, errs = VS._ra_load(task)
            self.assertEqual(rows, [])
            self.assertEqual(len(errs), 2)
            rc_rt, out_rt = _run_redteam_verify(repo, task)
            self.assertEqual(rc_rt, 3)
            self.assertIn("RT-OPEN RA-FORM plan", out_rt)
            self.assertIn("RT-VERIFY open=2", out_rt)

    def test_valid_none_h2_with_nothing_outside_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            task = repo / ".laiath" / "tasks" / "t4"
            task.mkdir(parents=True)
            (task / "plan.md").write_text(
                "# Plan\n\n## 6. Runtime assumptions\n\nnone: pure python only\n\n## 7. Other\n\nok\n",
                encoding="utf-8",
            )
            rows, errs = VS._ra_load(task)
            self.assertEqual((rows, errs), ([], []))


class TestRedteamReusedIdAttribution(unittest.TestCase):
    """An id a later report reuses must not be answered by an older report's row."""

    OLD = "DEMAND transition HIGH RT-87 | old finding | basis: x\n"
    NEW = "DEMAND transition HIGH RT-87 | new finding | basis: y\n"
    OLD_ROW = "RT-87 | in scope -> WP-A / extend U1 | scope: WP-A old\n"
    NEW_ROW = "RT-87 | in scope -> WP-B / extend U1 | scope: WP-B new\n"

    def _verify(self, plan_body: str, reports: dict[str, str]) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            task = repo / ".laiath" / "tasks" / "reused-id"
            task.mkdir(parents=True)
            for name, body in reports.items():
                (task / name).write_text(body, encoding="utf-8")
            (task / "plan.md").write_text("# Plan\n\n## 12. Red-team disposition\n\n" + plan_body + "\n## 13. Next\n", encoding="utf-8")
            return _run_redteam_verify(repo, task)

    def test_new_demand_without_own_row_is_open(self) -> None:
        rc, out = self._verify(self.OLD_ROW, {"testset-redteam.md": self.OLD, "testset-redteam-delta6.md": self.NEW})
        self.assertEqual(rc, 3, out)
        self.assertIn("RT-OPEN RT-87 plan", out)
        self.assertIn("testset-redteam-delta6.md", out)
        self.assertIn("RT-VERIFY open=2", out)

    def test_new_demand_with_row_under_report_heading_passes(self) -> None:
        plan = (self.OLD_ROW + "\n**Red-team disposition (delta 6, `testset-redteam-delta6.md`, batch B).**\n" + self.NEW_ROW)
        rc, out = self._verify(plan, {"testset-redteam.md": self.OLD, "testset-redteam-delta6.md": self.NEW})
        self.assertEqual(rc, 0, out)
        self.assertIn("RT-VERIFY open=0", out)

    def test_heading_without_report_name_does_not_answer(self) -> None:
        plan = self.OLD_ROW + "\n**Red-team disposition (delta 6, batch B).**\n" + self.NEW_ROW
        rc, out = self._verify(plan, {"testset-redteam.md": self.OLD, "testset-redteam-delta6.md": self.NEW})
        self.assertEqual(rc, 3, out)
        self.assertIn("RT-VERIFY open=2", out)

    def test_old_report_own_row_stays_required_when_new_has_segment(self) -> None:
        plan = "\n**Red-team disposition (delta 6, `testset-redteam-delta6.md`, batch B).**\n" + self.NEW_ROW
        rc, out = self._verify(plan, {"testset-redteam.md": self.OLD, "testset-redteam-delta6.md": self.NEW})
        self.assertEqual(rc, 3, out)
        self.assertIn("testset-redteam.md", out)

    def test_unshared_id_keeps_whole_section_match(self) -> None:
        rc, out = self._verify(self.OLD_ROW, {"testset-redteam.md": self.OLD})
        self.assertEqual(rc, 0, out)

    def test_row_in_other_report_segment_does_not_answer(self) -> None:
        plan = "\n**Red-team disposition (delta 5, `testset-redteam-delta5.md`).**\n" + self.OLD_ROW
        rc, out = self._verify(plan, {"testset-redteam-delta5.md": self.OLD, "testset-redteam-delta6.md": self.NEW})
        self.assertEqual(rc, 3, out)
        self.assertIn("testset-redteam-delta6.md", out)


class TestHG039AssumeAndBoundedRedteam(unittest.TestCase):
    def test_assume_row_re_accepts_backticked_and_plain_cites(self) -> None:
        self.assertIsNotNone(VS._ASSUME_ROW_RE.search("verified: `src/foo.py:42` checked invariant holds"))
        self.assertIsNotNone(VS._ASSUME_ROW_RE.search("verified: src/foo.py:42 checked invariant holds"))
        self.assertIsNone(VS._ASSUME_ROW_RE.search("verified: `src/foo.py:42` short"))
        self.assertIsNone(VS._ASSUME_ROW_RE.search("verified: `src/foo.py` missing line number"))

    def test_fenced_comments_and_h2_boundary_in_redteam_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            task = repo / ".laiath" / "tasks" / "rt1"
            task.mkdir(parents=True)
            (task / "testset-redteam.md").write_text(
                "ASSUMPTION RT-A1 claim | evidence: a.py:1 | UNVERIFIED\n",
                encoding="utf-8",
            )
            # Disposition row appears AFTER a triple-backtick fence containing `# comment` and `## fake heading`,
            # and inside a `### Subsection` within `## 10. Red-team disposition`.
            (task / "plan.md").write_text(
                "# Plan\n\n"
                "## 1. Context\n\n"
                "```markdown\n"
                "# Red-team disposition\n"
                "RT-A1 | verified: `fake.py:1` inside fence before real heading\n"
                "```\n\n"
                "## 10. Red-team disposition\n\n"
                "```python\n"
                "# comment inside fence should not stop scanning\n"
                "## another fenced heading should not stop scanning\n"
                "```\n\n"
                "### Disposition rows\n\n"
                "| RT-A1 | `verified: `src/foo.py:42` verified against source lines` |\n\n"
                "## 11. Next section\n\n"
                "end\n",
                encoding="utf-8",
            )
            rc, out = _run_redteam_verify(repo, task)
            self.assertEqual(rc, 0, out)
            self.assertIn("RT-VERIFY open=0", out)

    def test_disposition_outside_h2_boundary_does_not_satisfy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            task = repo / ".laiath" / "tasks" / "rt2"
            task.mkdir(parents=True)
            (task / "testset-redteam.md").write_text(
                "ASSUMPTION RT-A1 claim | evidence: a.py:1 | UNVERIFIED\n",
                encoding="utf-8",
            )
            (task / "plan.md").write_text(
                "# Plan\n\n"
                "## 10. Red-team disposition\n\n"
                "nothing yet\n\n"
                "## 11. Later section\n\n"
                "| RT-A1 | verified: `src/foo.py:42` placed in wrong section |\n",
                encoding="utf-8",
            )
            rc, out = _run_redteam_verify(repo, task)
            self.assertEqual(rc, 3, out)
            self.assertIn("RT-OPEN RT-A1 plan", out)


class TestHG042DecisionsRegisterLedger(unittest.TestCase):
    def test_absent_decisions_register_unaffected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            task = repo / ".laiath" / "tasks" / "dec0"
            task.mkdir(parents=True)
            (task / "plan.md").write_text("# Plan\n\n## 1. Scope\n\nno decisions table\n", encoding="utf-8")
            self.assertEqual(VS._plan_missing_decision_ids(task, repo), [])
            rc, out = _run_redteam_verify(repo, task)
            self.assertEqual(rc, 0, out)
            self.assertIn("RT-VERIFY open=0", out)

    def test_missing_ledger_file_flags_all_decisions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            task = repo / ".laiath" / "tasks" / "dec1"
            task.mkdir(parents=True)
            (task / "plan.md").write_text(
                "# Plan\n\n## 9. Decisions register\n\n"
                "| id | tier | chosen |\n|---|---|---|\n"
                "| `d-alpha` | `T0` | `x` |\n",
                encoding="utf-8",
            )
            self.assertEqual(VS._plan_missing_decision_ids(task, repo), ["d-alpha"])
            rc, out = _run_redteam_verify(repo, task)
            self.assertEqual(rc, 3, out)
            self.assertIn("RT-OPEN D-LEDGER plan d-alpha not in .laiath/.option-pipeline/ledger.jsonl", out)
            self.assertIn("RT-VERIFY open=1", out)

    def test_ledger_present_checks_wrapped_and_unwrapped_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            ledger = repo / ".laiath" / ".option-pipeline" / "ledger.jsonl"
            ledger.parent.mkdir(parents=True)
            ledger.write_text(
                json.dumps({"v": 1, "decision": {"id": "d-wrapped"}}) + "\n"
                + json.dumps({"id": "d-unwrapped"}) + "\n",
                encoding="utf-8",
            )
            task = repo / ".laiath" / "tasks" / "dec2"
            task.mkdir(parents=True)
            (task / "plan.md").write_text(
                "# Plan\n\n## 9. Decisions register\n\n"
                "| id | tier | chosen |\n|---|---|---|\n"
                "| `d-wrapped` | `T0` | `a` |\n"
                "| d-unwrapped | `T0` | `b` |\n"
                "| `d-missing` | `T0` | `c` |\n\n"
                "```markdown\n"
                "| `d-fenced-ignore` | `T0` | `x` |\n"
                "```\n\n"
                "## 10. Red-team disposition\n\n"
                "| `d-outside-section` | `T0` | `y` |\n",
                encoding="utf-8",
            )
            self.assertEqual(VS._plan_missing_decision_ids(task, repo), ["d-missing"])
            rc, out = _run_redteam_verify(repo, task)
            self.assertEqual(rc, 3, out)
            self.assertIn("RT-OPEN D-LEDGER plan d-missing not in .laiath/.option-pipeline/ledger.jsonl", out)
            self.assertNotIn("d-wrapped", out)
            self.assertNotIn("d-unwrapped", out)
            self.assertNotIn("d-fenced-ignore", out)
            self.assertNotIn("d-outside-section", out)
            self.assertIn("RT-VERIFY open=1", out)


def _git(repo: Path, *args: str) -> str:
    import subprocess

    cmd = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *args]
    return subprocess.run(cmd, cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


class TestR01RequiredMergeAware(unittest.TestCase):
    """`required` must not list files a merged branch brought from the base."""

    def test_changed_paths_ignores_files_merged_from_base(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "laiath").mkdir()
            _git(repo, "init", "-q", "-b", "main")
            (repo / "laiath" / "a.rs").write_text("a\n", encoding="utf-8")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-q", "-m", "A")
            _git(repo, "checkout", "-q", "-b", "feature")
            (repo / "laiath" / "own.rs").write_text("own\n", encoding="utf-8")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-q", "-m", "own")
            _git(repo, "checkout", "-q", "main")
            (repo / "laiath" / "merged.rs").write_text("m\n", encoding="utf-8")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-q", "-m", "B")
            _git(repo, "checkout", "-q", "feature")
            _git(repo, "merge", "-q", "--no-edit", "main")
            _git(repo, "checkout", "-q", "main")
            (repo / "laiath" / "later.rs").write_text("l\n", encoding="utf-8")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-q", "-m", "C")
            _git(repo, "checkout", "-q", "feature")
            base = _git(repo, "rev-parse", "main")
            # positive control: the plain diff against the moved base lists the foreign file
            self.assertIn("laiath/later.rs", _git(repo, "diff", "--name-only", base).splitlines())
            got = VS._changed_paths(repo, base, VS.REQUIRED_DEFAULT_DEPS, VS.REQUIRED_DEFAULT_DEPS_EXCLUDE)
            self.assertEqual(got, ["laiath/own.rs"])

    def test_merge_base_falls_back_to_base_when_unrelated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-q", "-b", "main")
            (repo / "x").write_text("x\n", encoding="utf-8")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-q", "-m", "A")
            self.assertEqual(VS._merge_base_or_base(repo, "no-such-ref"), "no-such-ref")


if __name__ == "__main__":
    unittest.main()
