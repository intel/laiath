#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Wrapper test for the option-pipeline v2 schemas, samples and design document.

Runs `.laiath/schemas/option-pipeline/check_schemas.py` as a subprocess, checks that the validator
really rejects mutated instances, and lints the design document (required sections, size, no
repository-internal path strings).

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_schemas.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_option_pipeline_schemas.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import copy
import glob
import importlib.util
import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
SCHEMA_DIR = os.path.join(REPO_ROOT, ".laiath", "schemas", "option-pipeline")
DOC = os.path.join(REPO_ROOT, "docs", "harness", "option-pipeline-v2.md")
DOC_MODULES_GLOB = os.path.join(REPO_ROOT, "docs", "harness", "modules", "option-pipeline-v2-*.md")
BANNED = ("proj" + "ects/", "sess" + "ions/")
MAX_BYTES = 90_000
SECTIONS = (
    "Purpose and intent", "Conduct text", "Tiers and budgets", "Pipeline roles", "Hook behaviours",
    "Release order and termination", "State, ownership and trust", "Lineage", "Telemetry events",
    "Components and registration", "Test plan", "Decisions", "Verified and unverified",
)


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_schemas", os.path.join(SCHEMA_DIR, "check_schemas.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read_json(*parts):
    with open(os.path.join(SCHEMA_DIR, *parts), encoding="utf-8") as fh:
        return json.load(fh)


class SchemaCheckerRun(unittest.TestCase):
    def test_check_schemas_exits_zero(self):
        p = subprocess.run([sys.executable, "-I", os.path.join(SCHEMA_DIR, "check_schemas.py")],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("failures: 0", p.stdout)
        self.assertNotIn("FAIL", p.stdout)

    def test_every_schema_has_enough_samples(self):
        for fn in ("decision-json", "pipeline-record", "event"):
            s = _read_json("samples", fn + ".samples.json")
            self.assertEqual(s["schema"], fn + ".schema.json")
            self.assertGreaterEqual(len(s["valid"]), 3, fn)
            self.assertGreaterEqual(len(s["invalid"]), 5, fn)
            for item in s["invalid"]:
                self.assertTrue(item.get("why"), fn)
                self.assertTrue(item.get("expect"), fn + ": every invalid sample names the error it must produce")


class ValidatorRejectsMutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chk = _load_checker()
        cls.dec = _read_json("decision-json.schema.json")
        cls.rec = _read_json("pipeline-record.schema.json")
        cls.evt = _read_json("event.schema.json")
        cls.dec_ok = _read_json("samples", "decision-json.samples.json")["valid"][1]
        cls.rec_ok = _read_json("samples", "pipeline-record.samples.json")["valid"][1]
        cls.evt_ok = _read_json("samples", "event.samples.json")["valid"][1]

    def errs(self, inst, schema, name):
        return self.chk.check(inst, schema, schema, name)

    def test_valid_baselines_pass(self):
        self.assertEqual(self.errs(self.dec_ok, self.dec, "decision-json.schema.json"), [])
        self.assertEqual(self.errs(self.rec_ok, self.rec, "pipeline-record.schema.json"), [])
        self.assertEqual(self.errs(self.evt_ok, self.evt, "event.schema.json"), [])

    def test_decision_mutations(self):
        for field in ("id", "subject", "alternatives", "chosen", "tier", "revisit_trigger"):
            x = copy.deepcopy(self.dec_ok)
            del x[field]
            self.assertTrue(self.errs(x, self.dec, "decision-json.schema.json"), field)
        x = copy.deepcopy(self.dec_ok)
        del x["lineage_id"]  # optional since v2: the hook assigns lineage
        self.assertEqual(self.errs(x, self.dec, "decision-json.schema.json"), [])
        x = copy.deepcopy(self.dec_ok)
        x["extra"] = 1
        self.assertTrue(self.errs(x, self.dec, "decision-json.schema.json"))
        x = copy.deepcopy(self.dec_ok)
        x["tier"]["level"] = "T0"
        x["tier"]["reversibility"] = "R2"
        self.assertTrue(any("floor" in e for e in self.errs(x, self.dec, "decision-json.schema.json")))

    def test_record_mutations(self):
        x = copy.deepcopy(self.rec_ok)
        del x["session_id"]
        self.assertTrue(self.errs(x, self.rec, "pipeline-record.schema.json"))
        x = copy.deepcopy(self.rec_ok)
        x["reviews"][1]["direction"] = "feasibility"
        self.assertTrue(any("three directions" in e for e in self.errs(x, self.rec, "pipeline-record.schema.json")))
        x = copy.deepcopy(self.rec_ok)
        x["tier"] = "T1"
        x["reviews"] = x["reviews"][:1]
        self.assertTrue(any("general" in e for e in self.errs(x, self.rec, "pipeline-record.schema.json")))

    def test_tier_must_not_be_below_the_chosen_alternative(self):
        x = copy.deepcopy(self.dec_ok)
        x["alternatives"][0]["reversibility"] = "R1"  # the chosen alternative is R1
        x["tier"] = {"level": "T1", "reversibility": "R0", "blast": "B2", "reason": "claims R0 for an R1 choice"}
        self.assertTrue(any("below the chosen alternative" in e for e in self.errs(x, self.dec, "decision-json.schema.json")))
        x["tier"]["reversibility"] = "R2"
        x["tier"]["level"] = "T2"
        self.assertEqual(self.errs(x, self.dec, "decision-json.schema.json"), [])  # higher is allowed

    def test_stage_s6_and_s4_only_allow(self):
        x = copy.deepcopy(self.evt_ok)
        x.update({"surface": "Stop", "stage": "S6", "lineage_id": None, "tier": None, "matched_features": [], "decision_records": 1,
                  "action": "block", "released_by": "none", "block_n": 1, "session_ceiling": 3, "n_options": None, "outcome": None})
        self.assertTrue(any("allow" in e for e in self.errs(x, self.evt, "event.schema.json")))
        x["action"] = "allow"
        x["block_n"] = 0
        self.assertEqual(self.errs(x, self.evt, "event.schema.json"), [])
        x["surface"] = "conduct"
        self.assertTrue(self.errs(x, self.evt, "event.schema.json"))  # no conduct surface in v1

    def test_conduct_surface_carries_stage_s4_only(self):
        """R1-rework-19: a conduct event names its hook event (SessionStart or SubagentStart) as its surface, and such a surface
        carries stage S4 only."""
        x = copy.deepcopy(self.evt_ok)
        x.update({"stage": "S4", "lineage_id": None, "tier": None, "matched_features": [], "decision_records": 0,
                  "action": "allow", "released_by": "none", "block_n": 0, "session_ceiling": 3, "n_options": None,
                  "outcome": "conduct-injected:v18", "key": "SessionStart:startup"})
        for surface in ("SessionStart", "SubagentStart"):
            x["surface"] = surface
            x["stage"] = "S4"
            self.assertEqual(self.errs(x, self.evt, "event.schema.json"), [], surface)
            x["stage"] = "S3"
            self.assertTrue(self.errs(x, self.evt, "event.schema.json"), surface)

    def test_event_mutations(self):
        for field in ("subagent", "key", "decision_records", "ms", "stage"):
            x = copy.deepcopy(self.evt_ok)
            del x[field]
            self.assertTrue(self.errs(x, self.evt, "event.schema.json"), field)
        x = copy.deepcopy(self.evt_ok)
        x["surface"] = "Stop"
        self.assertTrue(self.errs(x, self.evt, "event.schema.json"))  # stage S2 does not belong to Stop
        x = copy.deepcopy(self.evt_ok)
        x["action"] = "block"
        self.assertTrue(self.errs(x, self.evt, "event.schema.json"))  # block only on Stop

    def test_unsupported_keyword_is_loud(self):
        with self.assertRaises(ValueError):
            self.chk.validate({}, {"oneOf": []}, {})


class DesignDocLint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc_files = [DOC] + sorted(glob.glob(DOC_MODULES_GLOB))
        cls.text = "\n\n".join(open(p, encoding="utf-8").read() for p in cls.doc_files)

    def test_size_and_banned_strings(self):
        self.assertGreaterEqual(len(self.doc_files), 2)
        for p in self.doc_files:
            self.assertLessEqual(os.path.getsize(p), MAX_BYTES, p)
            content = open(p, encoding="utf-8").read()
            for b in BANNED:
                self.assertNotIn(b, content, p)

    def test_required_sections_present(self):
        heads = [ln for ln in self.text.split("\n") if ln.startswith("## ")]
        for want in SECTIONS:
            self.assertTrue(any(want in h for h in heads), "missing section: " + want)

    def test_no_placeholder_tokens(self):
        for tok in ("TBD", "TODO", "FIXME", "XXX"):
            self.assertNotIn(tok, self.text)

    def test_every_constant_named_in_the_doc(self):
        for const in ("LINEAGE_CAP", "SESSION_CAP", "PIPELINE_REL_LINEAGE", "PIPELINE_REL_SESSION", "STOP_KEY_CAP",
                      "STOP_SESSION_CAP", "TOOL_MIN", "SUBRET_MIN", "PROSE_MIN", "OPTION_PIPELINE_ENABLED", "LOCK_STALE_S"):
            self.assertIn(const, self.text)
        for gone in ("SHAPE_CAP", "MUT_MIN"):
            self.assertNotIn(gone, self.text)

    def test_every_decision_json_example_validates(self):
        chk = _load_checker()
        schema = _read_json("decision-json.schema.json")
        marker = '{"v": 1, "id": "d-'
        examples = [ln[ln.index(marker):].strip() for ln in self.text.split("\n") if marker in ln]
        self.assertGreaterEqual(len(examples), 4)  # full conduct, short conduct, deny text, Stop text
        for ex in examples:
            self.assertEqual(chk.check(json.loads(ex), schema, schema, "decision-json.schema.json"), [], ex[:60])

    def test_probes_p1_to_p10_are_listed(self):
        for n in range(1, 11):
            self.assertIn("| P%d |" % n, self.text)

    def test_stale_round1_statements_are_gone(self):
        for stale in ("101 words", "nine synthetic edge cases", "class P"):
            self.assertNotIn(stale, self.text.replace("no class P in v1", ""))

    def test_statements_about_lock_scan_registration_and_probes_match_the_code_r4_rb_1_r4_rb_2_r4_rb_10(self):
        # pre-K42 lock, pre-R3-A2-3 scan limits and pre-registration statements must not survive in the design, the hooks
        # README or the tests; each is checked against the code or settings it speaks about
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        from _testkit_option_pipeline import HOOKS_DIR   # the hook snapshot of this run, not the live tree
        lib = os.path.join(HOOKS_DIR, "_option_pipeline.py")
        self.assertIn("RECORD_SCAN_ENTRIES", open(lib, encoding="utf-8").read())
        for stale in ("no stale break", "no stale-lock break", "directory entries examined", "registered there today"):
            self.assertNotIn(stale, self.text, stale)
        claude_dir = os.path.join(REPO_ROOT, ".claude")     # documentation read (the snapshot holds only code), never code under test
        readme = open(os.path.join(claude_dir, "hooks", "README.md"), encoding="utf-8").read()
        self.assertNotIn("for every subagent", readme)
        settings = json.load(open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8"))
        auq = [g for g in settings["hooks"]["PreToolUse"] if g.get("matcher") == "AskUserQuestion"]
        self.assertTrue(auq and "option-pipeline-auq.py" in json.dumps(auq), "AskUserQuestion is registered")
        # probe status: one line may not list a probe both as verified and as verified in part
        for ln in self.text.split("\n"):
            if "Verified in part:" in ln and "Verified:" in ln:
                verified = ln.split("Verified:")[1].split("Verified in part:")[0]
                part = ln.split("Verified in part:")[1]
                import re
                ids = lambda t: set(re.findall(r"\bP\d+b?\b", t))
                for rng in re.findall(r"P(\d+) to P(\d+)", verified):
                    verified += " " + " ".join("P%d" % i for i in range(int(rng[0]), int(rng[1]) + 1))
                self.assertFalse(ids(verified) & ids(part), ln[:80])


if __name__ == "__main__":
    unittest.main(verbosity=2)
