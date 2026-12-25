#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Test for `decide.py record --check-status`."""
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
SESSION = "sess-check-status-test"


def _load_lib():
    spec = importlib.util.spec_from_file_location("_opl", str(HOOKS_DIR / "_option_pipeline.py"))
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    return lib


class TestDecideCheckStatus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / ".option-pipeline"
        self.root.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def cli(self, *args):
        cmd = [sys.executable, str(DECIDE), "--root", str(self.root), "--hooks-dir", str(HOOKS_DIR),
               "record", *args, "--session", SESSION]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return p.returncode, p.stdout, p.stderr

    def t0(self, did, *extra):
        return self.cli("--id", did, "--subject", "Choice of the retry limit for " + did,
                        "--alt", "a:small limit:R0", "--alt", "b:large limit:R0", "--chosen", "a",
                        "--tier", "T0", "--reason", "smallest change, reverted by one commit",
                        "--revisit-trigger", "a caller fails to build", *extra)

    def write_pipeline_record(self, record_id):
        """A schema-valid T1 pipeline record whose candidates are the alternatives a and b of the T1 call below."""
        rec = {"v": 1, "record_id": record_id, "session_id": SESSION, "tier": "T1",
               "scout": {"candidates": [{"id": "a", "summary": "Option A", "reversibility": "R1"},
                                        {"id": "b", "summary": "Option B", "reversibility": "R0"}]},
               "reviews": [{"direction": "general", "risk": "low", "evidence_for": ["only 3 callers"],
                            "evidence_against": [], "verdict": "support"}],
               "synthesis": {"chosen": "a", "why_operable_now": "small change now", "overturn_evidence": ["a build fails"],
                             "cheapest_next_check": "run the build"},
               "safe_fallback": "revert the commit"}
        rec["scout"]["agent_id"] = "tkscout-" + record_id                             # NF-08: the runs the record names
        rec["reviews"][0]["agent_id"] = "tkrev0-" + record_id
        lib = _load_lib()
        lib.append_run(str(self.root), SESSION, rec["scout"]["agent_id"], "option-scout", "scout run")
        lib.append_run(str(self.root), SESSION, rec["reviews"][0]["agent_id"], "option-reviewer", "reviewer run")
        records = self.root / "records"
        records.mkdir(exist_ok=True)
        (records / ("nolineage__%s.json" % record_id)).write_text(json.dumps(rec), encoding="utf-8")

    def rows(self):
        path = self.root / "ledger.jsonl"
        if not path.exists():
            return []
        with open(path, encoding="utf-8") as fh:
            return [json.loads(x) for x in fh if x.strip()]

    def effective(self, did):
        return [r for r in _load_lib().effective_ledger(self.rows()) if r["decision"]["id"] == did]

    def test_record_writes_check_status(self):
        # (a) explicit value is written and printed
        rc, out, err = self.t0("d-cs-a", "--check-status", "run-pass")
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.rows()[-1]["decision"]["check_status"], "run-pass")
        self.assertIn('"check_status": "run-pass"', out)
        # (b) default
        rc, out, err = self.t0("d-cs-b")
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.rows()[-1]["decision"]["check_status"], "not-run")
        # (c) bad value refused by argparse, no row written
        n = len(self.rows())
        rc, out, err = self.t0("d-cs-c", "--check-status", "bogus")
        self.assertEqual(rc, 2)
        self.assertIn("invalid choice", err)
        self.assertEqual(len(self.rows()), n)
        # (d) re-record flips the value; the revision resets when the flag is dropped
        rc, _o, err = self.t0("d-cs-flip")
        self.assertEqual(rc, 0, err)
        rc, _o, err = self.t0("d-cs-flip", "--check-status", "run-pass")
        self.assertEqual(rc, 0, err)
        eff = self.effective("d-cs-flip")
        self.assertEqual(len(eff), 1)
        self.assertEqual(eff[0]["decision"]["check_status"], "run-pass")
        self.assertEqual(eff[0]["rev"], 2)
        rc, _o, err = self.t0("d-cs-flip")
        self.assertEqual(rc, 0, err)
        eff = self.effective("d-cs-flip")
        self.assertEqual(len(eff), 1)
        self.assertEqual(eff[0]["decision"]["check_status"], "not-run")
        self.assertEqual(eff[0]["rev"], 3)
        # (e) T1 record keeps pipeline_ref and carries check_status (decide.py resolves the ref: the record file has to exist)
        self.write_pipeline_record("pr-cs-test")
        rc, _o, err = self.cli(
            "--id", "d-cs-t1", "--subject", "Testing T1 carrying check status",
            "--alt", "a:Option A:R1", "--alt", "b:Option B:R0", "--chosen", "a",
            "--tier", "T1", "--reason", "Needs pipeline ref",
            "--revisit-trigger", "a caller fails to build", "--pipeline-ref", "pr-cs-test", "--check-status", "run-pass")
        self.assertEqual(rc, 0, err)
        eff = self.effective("d-cs-t1")
        self.assertEqual(len(eff), 1)
        self.assertEqual(eff[0]["decision"]["pipeline_ref"], "pr-cs-test")
        self.assertEqual(eff[0]["decision"]["check_status"], "run-pass")

    def test_record_supersedes_retires_old_escalation_from_effective_ledger_and_updates_state(self):
        rc1, out1, err1 = self.cli(
            "--id", "d-hf-small-download",
            "--subject", "Approve picking the small model checkpoint variant",
            "--alt", "allow:pick-small:R0", "--chosen", "allow", "--tier", "T0",
            "--reason", "initial misworded escalation",
            "--revisit-trigger", "user answers",
            "--escalate", "--user-only-reason", "authorization",
            "--escalation-evidence", "believed user confirmation was needed before choosing checkpoint",
            "--no-pipeline-reason", "approval has no option set to compare",
        )
        self.assertEqual(rc1, 0, err1)
        self.assertIn("--supersedes", err1)
        self.assertEqual(len(self.effective("d-hf-small-download")), 1)

        # Unknown and self --supersedes are refused (exit 2)
        self.assertEqual(self.t0("d-sup-bad", "--supersedes", "d-no-such-id")[0], 2)
        self.assertEqual(self.t0("d-hf-small-download", "--supersedes", "d-hf-small-download")[0], 2)

        # Valid --supersedes retires d-hf-small-download from effective_ledger and updates state
        rc2, _out2, err2 = self.cli(
            "--id", "d-hf-small-download-v2",
            "--supersedes", "d-hf-small-download",
            "--subject", "May I download the small reference checkpoint from huggingface?",
            "--alt", "allow:download-hf:R0", "--chosen", "allow", "--tier", "T0",
            "--reason", "outside host download requires user approval",
            "--revisit-trigger", "user answers",
            "--escalate", "--user-only-reason", "authorization",
            "--escalation-evidence", "downloading weights from an outside host needs user permission",
            "--no-pipeline-reason", "approval has no option set to compare",
        )
        self.assertEqual(rc2, 0, err2)
        self.assertEqual(self.effective("d-hf-small-download"), [])
        self.assertEqual(len(self.effective("d-hf-small-download-v2")), 1)
        lib = _load_lib()
        state, _ = lib.read_state(str(self.root), SESSION)
        self.assertEqual(state["decisions"]["d-hf-small-download"][3], "d-hf-small-download-v2")


if __name__ == "__main__":
    unittest.main()
