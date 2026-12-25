#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Playbook R12: a long hook message keeps the verdict and NEXT inline and stores the detail in a file named by `DETAIL: see <path>`."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _testkit_option_pipeline import LIB as L  # noqa: E402

FIRST_MAX = 1300


class DetailFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self._saved = {k: os.environ.get(k) for k in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_DETAIL_INLINE")}
        os.environ["CLAUDE_PROJECT_DIR"] = self.tmp.name
        os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)
        self.addCleanup(self._restore)

    def _restore(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _file(self, text):
        line = next(ln for ln in text.splitlines() if ln.startswith("DETAIL: see "))
        rel = line[len("DETAIL: see "):].split(" ", 1)[0]
        return Path(self.tmp.name, rel)

    def test_stop_messages_fit_the_first_denial_budget_and_the_file_holds_the_rest(self):
        cases = [{"code": "S3b", "incomplete": True, "records": 0, "units": 9, "prose": 6, "choices": 3, "need": 5},
                 {"code": "S3b", "tools": 30, "subret": 4},
                 {"code": "V3", "key": "k1", "errors": ["x" * 300]},
                 {"code": "S5", "key": "k", "sentence": "Should I?"}]
        for v in cases:
            t = L.stop_reason(v)
            self.assertLessEqual(len(t.encode()), FIRST_MAX, (v["code"], len(t.encode())))
            lines = t.splitlines()
            # HOOK-CHANGE-TRIAGE 2026-11-30 stop block head names the hook: _option_pipeline.py head string;
            # failure was "Option pipeline: blocked (Stop check %s)"; verdict: TEST-WRONG;
            # evidence: SID-009 M1 (the verdict line starts with the hook name); action: test edited.
            # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
            self.assertTrue(lines[0].startswith("stop-gate: blocked (Stop check %s)" % v["code"]), lines[0])
            self.assertTrue(lines[1].startswith("NEXT: "), lines[1])
            body = self._file(t).read_text(encoding="utf-8")
            self.assertIn("NEXT: ", body)
            if v["code"] in L._STOP_EXAMPLE:
                self.assertIn('"v": 1', body)          # the example block lives in the file
                self.assertNotIn('"v": 1', t)

    def test_s5_keeps_its_terminal_rule_inline(self):
        t = L.stop_reason({"code": "S5", "key": "k", "sentence": "Should I?"})
        self.assertIn("\nSTOP: ", t)
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG hook-message-contract. The S5 fix now cuts at "; only a credential" (lower case, `_NEXT_TAIL`),
        # the behaviour pinned here (tail in the file, not inline) is unchanged; only the wording of the cut changed.
        self.assertIn("only a credential", self._file(t).read_text(encoding="utf-8"))
        self.assertNotIn("only a credential", t)

    def test_auq_denial_points_at_a_file_with_the_detail(self):
        t = L.auq_scope_reason("unescalated")
        self.assertIn("DETAIL: see ", t)
        self.assertIn("Accepted actions:", self._file(t).read_text(encoding="utf-8"))
        self.assertLessEqual(len(t.encode()), FIRST_MAX)

    def test_repeat_denial_overwrites_the_same_path(self):
        a = self._file(L.auq_scope_reason("unescalated"))
        b = self._file(L.auq_scope_reason("unescalated", [1, "out-of-scope"]))
        self.assertEqual(a, b)

    def test_failed_write_falls_back_to_the_inline_text(self):
        Path(self.tmp.name, ".laiath").write_text("not a directory", encoding="utf-8")     # makedirs fails
        t = L.auq_scope_reason("unescalated")
        self.assertNotIn("DETAIL: see ", t)
        self.assertIn("Only a credential", t)


if __name__ == "__main__":
    unittest.main(verbosity=2)
