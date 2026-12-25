#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for `decide.py record --supersedes` (F21)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DECIDE = REPO_ROOT / ".laiath" / "scripts" / "decide.py"
HOOKS_DIR = REPO_ROOT / ".claude" / "hooks"
SESSION = "sess-decide-supersedes-test"


def _load_lib():
    spec = importlib.util.spec_from_file_location("_opl_sup", str(HOOKS_DIR / "_option_pipeline.py"))
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    return lib


class TestDecideSupersedes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / ".option-pipeline"
        self.root.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def cli(self, *args, session=SESSION):
        cmd = [sys.executable, str(DECIDE), "--root", str(self.root), "--hooks-dir", str(HOOKS_DIR),
               "record", *args, "--session", session]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return p.returncode, p.stdout, p.stderr

    def t0(self, did, *extra, session=SESSION):
        return self.cli("--id", did, "--subject", "Choice of the retry limit for " + did,
                        "--alt", "a:small limit:R0", "--alt", "b:large limit:R0", "--chosen", "a",
                        "--tier", "T0", "--reason", "smallest change, reverted by one commit",
                        "--revisit-trigger", "a caller fails to build", *extra, session=session)

    def rows(self):
        path = self.root / "ledger.jsonl"
        if not path.exists():
            return []
        with open(path, encoding="utf-8") as fh:
            return [json.loads(x) for x in fh if x.strip()]

    def effective(self, did):
        return [r for r in _load_lib().effective_ledger(self.rows()) if r["decision"]["id"] == did]

    def test_supersedes_refuses_when_old_row_already_has_superseded_by(self):
        # Case A: old row is still in effective_ledger because its `superseded_by` target is not standing
        rc, _o, err = self.t0("d-old-marked", "--superseded-by", "d-future-placeholder")
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(self.effective("d-old-marked")), 1)
        count_before = len(self.rows())

        rc2, _o2, err2 = self.t0("d-new-blocker", "--supersedes", "d-old-marked")
        self.assertEqual(rc2, 2)
        self.assertIn("superseded_by", err2)
        self.assertEqual(len(self.rows()), count_before)

        # Case B: old row was already superseded by a standing decision
        rc3, _o3, err3 = self.t0("d-base")
        self.assertEqual(rc3, 0, err3)
        rc4, _o4, err4 = self.t0("d-ver2", "--supersedes", "d-base")
        self.assertEqual(rc4, 0, err4)
        self.assertEqual(self.effective("d-base"), [])
        self.assertEqual(len(self.effective("d-ver2")), 1)
        count_before_dup = len(self.rows())

        rc5, _o5, err5 = self.t0("d-ver3", "--supersedes", "d-base")
        self.assertEqual(rc5, 2)
        self.assertIn("standing decision", err5)
        self.assertEqual(len(self.rows()), count_before_dup)

    def test_supersedes_normalizes_both_ids_before_self_check(self):
        rc, _o, err = self.t0("d-foo-bar")
        self.assertEqual(rc, 0, err)
        count_before = len(self.rows())

        for new_id, sup_id in (
            ("d-foo-bar", "D_FOO_BAR"),
            ("D_FOO_BAR", "d-foo-bar"),
            ("foo_bar", "D-Foo_Bar"),
            ("d_foo_bar", "foo_bar"),
        ):
            with self.subTest(new_id=new_id, sup_id=sup_id):
                rc_bad, _o_bad, err_bad = self.t0(new_id, "--supersedes", sup_id)
                self.assertEqual(rc_bad, 2)
                self.assertIn("cannot supersede itself", err_bad)
                self.assertEqual(len(self.rows()), count_before)

    def test_supersedes_refuses_unknown_or_other_session_and_accepts_normalized_standing_old(self):
        rc_other, _o, err = self.t0("d-other-sess", session="sess-another")
        self.assertEqual(rc_other, 0, err)
        rc_miss, _o, _err = self.t0("d-try-other", "--supersedes", "d-other-sess")
        self.assertEqual(rc_miss, 2)
        rc_unk, _o, _err = self.t0("d-try-unk", "--supersedes", "d-no-such-id")
        self.assertEqual(rc_unk, 2)

        rc1, _o, err = self.t0("d_first_choice")
        self.assertEqual(rc1, 0, err)
        rc2, _o, err = self.t0("d-second-choice", "--supersedes", "FIRST_CHOICE")
        self.assertEqual(rc2, 0, err)
        self.assertEqual(self.effective("d-first-choice"), [])
        eff = self.effective("d-second-choice")
        self.assertEqual(len(eff), 1)
        self.assertEqual(eff[0].get("supersedes"), ["d-first-choice"])
        state, _ = _load_lib().read_state(str(self.root), SESSION)
        self.assertEqual(state["decisions"]["d-first-choice"][3], "d-second-choice")


if __name__ == "__main__":
    unittest.main()
