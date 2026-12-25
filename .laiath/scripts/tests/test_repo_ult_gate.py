# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP2 U1: summary.gate_clear x repo-ult record state at HEAD, `repo-ult` dispatch, `_GUARD_PATHS`."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import unittest
import unittest.mock
from pathlib import Path

TESTS = Path(__file__).resolve().parent
SCRIPTS = TESTS.parent
for _p in (str(SCRIPTS), str(TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import validation_status as vs  # noqa: E402  (pre-import before any stdout redirect: win32 stream rewrap)
import repo_ult  # noqa: E402
import _test_validation_status as T  # noqa: E402


def _record(head: str, kind: str, outcome: str) -> str:
    return json.dumps({
        "schema": "laiath.repo-ult/v1", "ts": "2026-10-30T00:00:00Z", "kind": kind, "head": head,
        "outcome": outcome, "reason": "fixture", "gpu": "n/a",
        "stages": {"t1": {"result": "pass", "counts": {"passed": 1}}},
    }) + "\n"


class GateClearTable(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = T._init_repo()
        self.task = self.repo / ".laiath" / "tasks" / "x"
        T._write_testset(self.task)  # zero cases: gate_ready is true on its own
        self.rec = self.task / repo_ult.RECORD_FILE
        # a resolvable base keeps protected-check from opening an integrity item (gate_clear needs none)
        patcher = unittest.mock.patch.dict(os.environ, {"LAIATH_VALIDATION_BASE": self._head()})
        patcher.start()
        self.addCleanup(patcher.stop)
        # the kept repo-ult truth table runs with the skip off; test_skipped_ignores_record turns it on
        p = unittest.mock.patch.object(repo_ult, "REPO_ULT_SKIPPED", False)
        p.start()
        self.addCleanup(p.stop)

    def _head(self) -> str:
        return T._git(self.repo, "rev-parse", "HEAD").stdout.strip()

    def _status(self) -> dict:
        return vs._compute_status(self.task, self.repo, vs._load_testset(self.task))

    def _check(self, want_state: str, want_clear: bool) -> None:
        st = self._status()
        sm = st["summary"]
        self.assertTrue(sm["gate_ready"] is True, sm)
        self.assertEqual(sm["repo_ult"], want_state)
        self.assertIs(sm["gate_clear"], want_clear, sm)
        if want_state == "missing":
            self.assertIsNone(st["repo_ult"])
        else:
            self.assertEqual(st["repo_ult"]["outcome"], want_state)

    def test_truth_table(self) -> None:
        self._check("missing", False)
        head = self._head()
        for kind, outcome, clear in (("full", "fail", False), ("full", "not_green", False),
                                     ("full", "green", True), ("exempt", "exempt", True)):
            self.rec.write_text(_record(head, kind, outcome), encoding="utf-8")
            self._check(outcome, clear)

    def test_skipped_ignores_record(self) -> None:
        with unittest.mock.patch.object(repo_ult, "REPO_ULT_SKIPPED", True):
            self._check("missing", True)
            self.rec.write_text(_record(self._head(), "full", "fail"), encoding="utf-8")
            self._check("fail", True)

    def test_record_for_older_head_is_missing(self) -> None:
        old = self._head()
        self.rec.write_text(_record(old, "full", "green"), encoding="utf-8")
        (self.repo / "laiath").mkdir(exist_ok=True)  # an input-path delta: no carry (WP-CLOSE-1 C2)
        (self.repo / "laiath" / "more.txt").write_text("x\n", encoding="utf-8")
        T._git(self.repo, "add", "-A")
        T._git(self.repo, "commit", "-q", "-m", "second")
        self.assertNotEqual(old, self._head())
        self._check("missing", False)


class TermKill(unittest.TestCase):
    def test_term_kill_children(self) -> None:
        with unittest.mock.patch.object(vs, "_kill_case_group") as kg, \
                unittest.mock.patch.object(vs, "_kill_recorded_child") as kc:
            vs._term_kill_children({"child": {"pid": 7, "start": "s"}})
            kg.assert_called_once_with()
            kc.assert_called_once_with(7, "s")
        with unittest.mock.patch.object(vs, "_kill_case_group") as kg, \
                unittest.mock.patch.object(vs, "_kill_recorded_child") as kc:
            vs._term_kill_children({"child": None})
            kg.assert_called_once_with()
            kc.assert_not_called()


class Dispatch(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = T._init_repo()
        self.task = self.repo / ".laiath" / "tasks" / "x"
        T._write_testset(self.task)
        self.cwd = os.getcwd()
        os.chdir(self.repo)
        self.orig = repo_ult.main
        self.calls: list[list[str]] = []

        def fake(argv: list[str]) -> int:
            self.calls.append(list(argv))
            return 0

        repo_ult.main = fake

    def tearDown(self) -> None:
        repo_ult.main = self.orig
        os.chdir(self.cwd)

    def _main(self, *argv: str) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = vs.main(list(argv))
        return rc, err.getvalue()

    def test_flags_reach_repo_ult_main(self) -> None:
        self.assertEqual(self._main("repo-ult", str(self.task), "--partial")[0], 0)
        self.assertEqual(self._main("repo-ult", str(self.task), "--show-base")[0], 0)
        self.assertEqual(self.calls, [[str(self.task), "--partial"], [str(self.task), "--show-base"]])

    def test_max_without_detach_is_usage_error(self) -> None:
        rc, err = self._main("repo-ult", str(self.task), "--max", "5")
        self.assertEqual(rc, 1)
        self.assertIn("--max needs --detach", err)
        self.assertEqual(self.calls, [])

    def test_guard_paths_hold_repo_ult_and_loader(self) -> None:
        self.assertIn(".laiath/scripts/repo_ult.py", vs._GUARD_PATHS)
        self.assertIn(".laiath/scripts/repo_ult_stages_local.py", vs._GUARD_PATHS)


if __name__ == "__main__":
    unittest.main()
