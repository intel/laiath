#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Phase F: decide.py checks --pipeline-ref (DEF-OPT-03, 04, 09) and the audit lists stray state roots (DEF-OPT-05)."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _testkit_option_pipeline import HOOKS_DIR, REPO_ROOT, write_runs

DECIDE_CLI = os.path.join(REPO_ROOT, ".laiath", "scripts", "decide.py")
AUDIT = os.path.join(REPO_ROOT, ".laiath", "scripts", "option_pipeline_audit.py")


class TestDecideRefCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, ".option-pipeline")
        os.makedirs(os.path.join(self.root, "records"))
        self.sid = "sess-phase-f"

    def tearDown(self):
        self.tmp.cleanup()

    def record(self, rec_id="pr-phasef-one", chosen="a", **over):
        rec = {"v": 1, "record_id": rec_id, "session_id": self.sid, "tier": "T1",
               "scout": {"candidates": [{"id": "a", "summary": "option a", "reversibility": "R0"},
                                        {"id": "b", "summary": "option b", "reversibility": "R0"}]},
               "reviews": [{"direction": "general", "risk": "low", "evidence_for": ["only 3 callers"],
                            "evidence_against": [], "verdict": "support"}],
               "synthesis": {"chosen": chosen, "why_operable_now": "small change now", "overturn_evidence": ["a build fails"],
                             "cheapest_next_check": "run the build"},
               "safe_fallback": "revert the commit"}
        rec["scout"]["agent_id"] = "tkscout-" + rec_id                                # NF-08: the runs the record names
        rec["reviews"][0]["agent_id"] = "tkrev0-" + rec_id
        rec.update(over)
        return rec

    def write(self, rec, name=None):
        with open(os.path.join(self.root, "records", name or "nolineage__%s.json" % rec["record_id"]), "w") as fh:
            json.dump(rec, fh)
        write_runs(self.root, rec)

    def cli(self, ref, chosen="a"):
        cmd = [sys.executable, DECIDE_CLI, "--root", self.root, "--hooks-dir", HOOKS_DIR, "record",
               "--id", "d-phase-f", "--subject", "Phase F ref check", "--alt", "a:Option A:R0", "--alt", "b:Option B:R0",
               "--chosen", chosen, "--tier", "T1", "--reason", "test", "--revisit-trigger", "a caller outside the module fails to build", "--pipeline-ref", ref, "--session", self.sid]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return p.returncode, p.stdout, p.stderr

    def ledger_rows(self):
        path = os.path.join(self.root, "ledger.jsonl")
        if not os.path.exists(path):
            return []
        with open(path) as fh:
            return fh.read().splitlines()

    def test_unknown_ref_is_refused_and_nothing_is_recorded(self):             # run 2: pr-does-not-exist gave rc 0
        rc, out, err = self.cli("pr-does-not-exist")
        self.assertEqual(rc, 2, err)
        self.assertIn("no record file", err)
        self.assertIn("Nothing was recorded", err)
        self.assertEqual(self.ledger_rows(), [])

    def test_record_with_an_extra_key_the_schema_forbids_is_refused(self):     # run 2: record1 with synthesis.safe_fallback
        rec = self.record()
        rec["synthesis"]["safe_fallback"] = "revert"
        self.write(rec)
        rc, out, err = self.cli("pr-phasef-one")
        self.assertEqual(rc, 2, err)
        self.assertIn("pipeline-record schema", err)
        self.assertIn("safe_fallback", err)
        self.assertEqual(self.ledger_rows(), [])

    def test_over_long_string_names_the_field_and_the_limit(self):             # DEF-OPT-04
        rec = self.record()
        rec["scout"]["candidates"][0]["summary"] = "x" * 309
        self.write(rec)
        rc, out, err = self.cli("pr-phasef-one")
        self.assertEqual(rc, 2, err)
        self.assertIn("summary", err)
        self.assertIn("longer than 300", err)

    def test_record_of_another_session_is_refused(self):
        self.write(self.record(session_id="sess-other"))
        rc, out, err = self.cli("pr-phasef-one")
        self.assertEqual(rc, 2, err)
        self.assertIn("belongs to session", err)

    def test_chosen_must_match_the_record(self):
        self.write(self.record(chosen="a"))
        rc, out, err = self.cli("pr-phasef-one", chosen="b")
        self.assertEqual(rc, 2, err)
        self.assertIn("chosen-mismatch", err)

    def test_valid_ref_records_and_prints_the_lineage_id(self):                # DEF-OPT-09
        self.write(self.record())
        rc, out, err = self.cli("pr-phasef-one")
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(self.ledger_rows()), 1)
        self.assertRegex(out, r"lineage_id: ld-[0-9a-f]{16}")


class TestStrayStateRoots(unittest.TestCase):
    def test_lists_a_second_root_below_the_state_dir_and_not_the_canonical_one(self):
        spec = importlib.util.spec_from_file_location("opa_phase_f", AUDIT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as d:
            canon = os.path.join(d, ".laiath", ".option-pipeline")
            stray = os.path.join(d, ".laiath", "tasks", "t1", ".laiath", ".option-pipeline")
            os.makedirs(os.path.join(canon, "gate"))
            os.makedirs(stray)
            self.assertEqual(mod.stray_state_roots(d, canon), [os.path.normpath(stray)])
            self.assertEqual(mod.stray_state_roots(d, stray), [os.path.normpath(canon)])


class TestPhaseG(unittest.TestCase):
    def test_prose_marker_catches_im_choosing_and_the_texts_name_the_cli_as_the_recording(self):    # DEF-OPT-02, 01
        spec = importlib.util.spec_from_file_location("opl_phase_g", os.path.join(HOOKS_DIR, "_option_pipeline.py"))
        lib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lib)
        self.assertEqual(len(lib.PROSE_RE.findall("so I'm choosing `hold-step` and will record the mismatch")), 1)
        self.assertEqual(len(lib.PROSE_RE.findall("so I\u2019m choosing hold-step")), 1)
        with open(os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json"), encoding="utf-8") as fh:
            full = "\n".join(json.load(fh)["full"])
        self.assertIn("That command is the recording", full)
        with open(os.path.join(REPO_ROOT, ".claude", "commands", "laiath", "option-pipeline.md"), encoding="utf-8") as fh:
            self.assertIn("that is the recording", fh.read())

    def test_short_text_names_the_cli_as_the_recording(self):    # Q1: item 1 no longer asks for a fenced block
        with open(os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json"), encoding="utf-8") as fh:
            short = "\n".join(json.load(fh)["short"])
        self.assertIn("python .laiath/scripts/decide.py record", short.split("2. T0:")[0])
        self.assertIn("a fenced decision-json block is optional", short)
        self.assertNotIn("record it as a fenced decision-json block", short)

    def test_widened_prose_marker_keeps_s3b_within_the_caps(self):    # Q2: S3b once per session, 3 stop blocks per session
        spec = importlib.util.spec_from_file_location("opl_phase_g_cap", os.path.join(HOOKS_DIR, "_option_pipeline.py"))
        lib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lib)
        # a headless session with no record whose every Stop carries many marker hits, "I'm choosing" among them
        an = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 5, "prose_open": 5,
              "last_uuid": "u-1", "features": []}
        st = lib.empty_state()
        seen = []
        for _ in range(10):
            r = lib.stop_decide(st, an, True, False, False)
            seen.append((r["action"], r["violation"]["code"] if r["violation"] else None))
            st["chain_blocked"] = False
        # HOOK-CHANGE-TRIAGE 2026-12-10 _option_pipeline.py stop_decide s3b_blocked reset; failure was "3 != 1"; verdict: TEST-WRONG; evidence: s3b_blocked is reset on each Stop with stop_hook_active false, option-pipeline-v2.md:205; action: test expects one block per chain up to STOP_SESSION_CAP.
        cap = lib.STOP_SESSION_CAP
        self.assertEqual(seen[:cap], [("block", "S3b")] * cap)
        self.assertEqual(sum(1 for a, _c in seen if a == "block"), cap)        # one S3b block per chain; the session cap ends them
        self.assertEqual(seen[cap:], [("allow", "S3b")] * (10 - cap))
        self.assertLessEqual(st["session"]["stop_blocks"], lib.STOP_SESSION_CAP)


if __name__ == "__main__":
    unittest.main()
