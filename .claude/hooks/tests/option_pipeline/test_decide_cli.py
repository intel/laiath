#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for .laiath/scripts/decide.py CLI helper (DEF-08)."""
from __future__ import annotations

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


class TestDecideCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, ".option-pipeline")
        os.makedirs(self.root, exist_ok=True)
        self.sid = "sess-decide-test"

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *args):
        cmd = [sys.executable, DECIDE_CLI, "--root", self.root, "--hooks-dir", HOOKS_DIR] + list(args)
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return proc.returncode, proc.stdout, proc.stderr

    def _bundle(self, groups, **kw):
        b = {"v": 1, "session_id": self.sid, "tier": "T1", "scout": {"agent_id": "a8c48199b51834e8a"}, "groups": groups}
        b.update(kw)
        path = os.path.join(self.tmp.name, "bundle.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(b, fh)
        return path

    @staticmethod
    def _group(rid, chosen="a", n=2):
        cands = [{"id": c, "summary": "candidate %s of %s" % (c, rid), "reversibility": "R0"} for c in "abcdefghij"[:n]]
        return {"record_id": rid, "candidates": cands,
                "reviews": [{"agent_id": "abace82884528894f", "direction": "general", "risk": "low",
                             "evidence_for": ["%s: fits the scope" % chosen], "evidence_against": [], "verdict": "support"}],
                "synthesis": {"chosen": chosen, "why_operable_now": "the change is local and revertable",
                              "overturn_evidence": ["a unit test fails"], "cheapest_next_check": "run the unit tests"},
                "safe_fallback": "revert the change"}

    def test_record_bundle_splits_groups(self):
        """the groups of one scout pass over several decisions become one pipeline record each (at most 8
        candidates per group); every record is checked before any is written, and an existing different file is never replaced."""
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        import _option_pipeline as lib
        path = self._bundle([self._group("pr-bundle-one"), self._group("pr-bundle-two", chosen="b", n=3)])
        rc, out, err = self.run_cli("record-bundle", "--from", path)
        self.assertEqual(rc, 0, err)
        rec_dir = os.path.join(self.root, "records")
        self.assertEqual(sorted(os.listdir(rec_dir)), ["nolineage__pr-bundle-one.json", "nolineage__pr-bundle-two.json"])
        with open(os.path.join(rec_dir, "nolineage__pr-bundle-two.json"), encoding="utf-8") as fh:
            two = json.load(fh)
        self.assertEqual(lib.check_record(two), [])
        self.assertEqual((two["session_id"], two["tier"], two["scout"]["agent_id"], [c["id"] for c in two["scout"]["candidates"]],
                          two["synthesis"]["chosen"], two["reviews"][0]["agent_id"]),
                         (self.sid, "T1", "a8c48199b51834e8a", ["a", "b", "c"], "b", "abace82884528894f"))
        self.assertIn("pr-bundle-one", out)
        rc, out, err = self.run_cli("record-bundle", "--from", path)          # the same bundle again: nothing changes
        self.assertEqual(rc, 0, err)
        self.assertIn("unchanged", out)
        before = sorted(os.listdir(rec_dir))
        for groups, why in (([self._group("pr-bundle-three", chosen="z")], "not a candidate"),
                            ([self._group("pr-bundle-four"), self._group("pr-bundle-four")], "twice"),
                            ([self._group("pr-bundle-five", n=9)], "pipeline-record schema"),
                            ([self._group("pr-bundle-six"), self._group("pr-bundle-one", chosen="b")], "different")):
            rc, out, err = self.run_cli("record-bundle", "--from", self._bundle(groups))
            self.assertEqual(rc, 2, (why, out, err))
            self.assertIn(why, err)
            self.assertEqual(sorted(os.listdir(rec_dir)), before, why)                   # all or nothing
        lin = "lq-0123456789abcdef"
        rc, out, err = self.run_cli("record-bundle", "--from", self._bundle([dict(self._group("pr-bundle-lin"), lineage_id=lin)]))
        self.assertEqual(rc, 0, err)
        with open(os.path.join(rec_dir, lin + "__pr-bundle-lin.json"), encoding="utf-8") as fh:
            self.assertEqual(json.load(fh)["lineage_id"], lin)

    def test_record_t0_decision_success(self):
        rc, out, err = self.run_cli(
            "record",
            "--id", "d-vram-fit",
            "--subject", "Model 27B quantization selection on Arc B390 30GB UMA",
            "--alt", "q8-0:Q8_0 28.6GB weights:R2",
            "--alt", "q4-k-m:Q4_K_M 16.5GB weights + CPU Q6_K embed:R0",
            "--chosen", "q4-k-m",
            "--tier", "T0",
            "--reason", "Q4_K_M leaves 11.2GB headroom for KV cache; fully git-revertable", "--revisit-trigger", "a caller outside the module fails to build",
            "--session", self.sid
        )
        self.assertEqual(rc, 0, err)
        self.assertIn("Decision recorded successfully: d-vram-fit [T0]", out)
        self.assertIn("```decision-json", out)

        # Verify ledger has entry
        ledger_path = os.path.join(self.root, "ledger.jsonl")
        self.assertTrue(os.path.exists(ledger_path))
        with open(ledger_path, "r", encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["decision"]["id"], "d-vram-fit")
        self.assertEqual(rows[0]["decision"]["chosen"], "q4-k-m")

    def test_two_records_leave_a_valid_gate_state_with_both_decisions(self):          # F-8 run 1: Stop read the state as invalid
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        import _option_pipeline as lib
        for did in ("d-one", "d-two"):
            rc, _out, err = self.run_cli(
                "record", "--id", did, "--subject", "pick a cache size for " + did,
                "--alt", "a:small cache:R0", "--alt", "b:large cache:R1", "--chosen", "a", "--tier", "T0",
                "--reason", "git-revertable", "--revisit-trigger", "a caller outside the module fails to build", "--session", self.sid)
            self.assertEqual(rc, 0, err)
        state, status = lib.read_state(self.root, self.sid)
        self.assertEqual(status, "ok")
        self.assertEqual(sorted(state["decisions"]), ["d-one", "d-two"])
        self.assertEqual(state["decisions"]["d-one"][2], 1)

    def test_alt_summary_may_hold_a_colon(self):                                         # I-18 / message
        rc, _out, err = self.run_cli(
            "record", "--id", "d-colon", "--subject", "pick a retry time for the poll loop",
            "--alt", "a:retry at 15:17Z:R0", "--alt", "b:retry at once:R0", "--chosen", "a", "--tier", "T0",
            "--reason", "git-revertable", "--revisit-trigger", "a caller outside the module fails to build", "--session", self.sid)
        self.assertEqual(rc, 0, err)
        rc, _out, err = self.run_cli(
            "record", "--id", "d-nolabel", "--subject", "pick a retry time for the poll loop",
            "--alt", "a:retry at 15:17Z", "--alt", "b:retry at once:R0", "--chosen", "b", "--tier", "T0",
            "--reason", "git-revertable", "--revisit-trigger", "a caller outside the module fails to build", "--session", self.sid)
        self.assertNotEqual(rc, 0)
        self.assertIn("reversibility", err)

    def test_record_invalid_chosen_fails(self):
        rc, out, err = self.run_cli(
            "record",
            "--id", "d-invalid-choice",
            "--subject", "Testing invalid alternative selection",
            "--alt", "a:Option A:R0",
            "--alt", "b:Option B:R0",
            "--chosen", "nonexistent",
            "--tier", "T0",
            "--reason", "Testing failure", "--revisit-trigger", "a caller outside the module fails to build",
            "--session", self.sid
        )
        self.assertNotEqual(rc, 0)
        self.assertIn("Chosen id 'nonexistent' is not in alternatives", err)

    def test_record_t1_requires_pipeline_ref(self):
        rc, out, err = self.run_cli(
            "record",
            "--id", "d-t1-test",
            "--subject", "Testing T1 requiring pipeline ref",
            "--alt", "a:Option A:R1",
            "--alt", "b:Option B:R0",
            "--chosen", "a",
            "--tier", "T1",
            "--reason", "Needs pipeline ref", "--revisit-trigger", "a caller outside the module fails to build",
            "--session", self.sid
        )
        self.assertEqual(rc, 2)
        self.assertIn("missing required pipeline_ref", err)

    # Goldens captured from the base tree (before the decide HINT lines): the raw V3 lines of decide.py stderr, with --read given so the
    # first-record NOTE line is absent. The new stderr must start with them byte for byte; only HINT lines are added.
    GOLDEN_NO_PIPELINE_REF = "ERROR: Decision failed V3 schema validation:\n  - $: missing required pipeline_ref\n"
    GOLDEN_SHORT_SUBJECT = "ERROR: Decision failed V3 schema validation:\n  - $.subject: shorter than 8\n"

    def _hint_record(self, subject, tier="T0", ref=None, reason="Just a test", revisit="a caller outside the module fails to build", alt_a="Option A"):
        extra = ("--pipeline-ref", ref) if ref else ()
        return self.run_cli(
            "record", "--id", "d-hint-test", "--subject", subject, "--alt", "a:%s:R0" % alt_a, "--alt", "b:Option B:R0",
            "--chosen", "a", "--tier", tier, "--reason", reason, "--revisit-trigger", revisit,
            "--read", "v%d" % self.conduct_version(), "--session", self.sid, *extra)

    # HOOK-CHANGE-TRIAGE decide-hints: decide.py V3 schema errors print one HINT line after the unchanged ERROR lines (decide HINT lines); failure was "none (new coverage)"; verdict: ADDED; evidence: decide.py V3 error path (HINT lines); the golden lines are captured from the base tree; action: test added.
    def test_v3_missing_pipeline_ref_gets_one_hint_after_the_golden_lines(self):
        rc, out, err = self._hint_record("Testing T1 requiring pipeline ref", tier="T1")
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertTrue(err.startswith(self.GOLDEN_NO_PIPELINE_REF), err)
        extra = err[len(self.GOLDEN_NO_PIPELINE_REF):].splitlines()
        self.assertEqual(len(extra), 1, err)
        self.assertTrue(extra[0].startswith("HINT:"), err)
        self.assertIn("--pipeline-ref <pr-id>", extra[0])
        self.assertIn("subagent returns the option set to main", extra[0])
        self.assertNotIn("V4", extra[0])
        self.assertNotIn("CLAUDE.md", extra[0])

    # HOOK-CHANGE-TRIAGE decide-hints: same change as the mark above (decide HINT lines); failure was "none (new coverage)"; verdict: ADDED; evidence: decide.py V3 error path (HINT lines); the golden lines are captured from the base tree; action: test added.
    def test_v3_minlength_lines_get_the_flag_hint(self):
        rc, out, err = self._hint_record("abc")
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertTrue(err.startswith(self.GOLDEN_SHORT_SUBJECT), err)
        extra = err[len(self.GOLDEN_SHORT_SUBJECT):].splitlines()
        self.assertEqual(len(extra), 1, err)
        self.assertTrue(extra[0].startswith("HINT:") and "--subject" in extra[0], err)
        # HOOK-CHANGE-TRIAGE decide-hints: same change as the mark above (decide HINT lines); failure was "none (new coverage)"; verdict: ADDED; evidence: decide.py V3 error path (HINT lines); the golden lines are captured from the base tree; action: test added.
        for kw, flag, needle in (({"revisit": "short"}, "--revisit-trigger", "$.revisit_trigger: shorter than 8"),
                                 ({"reason": "ab"}, "--reason", "$.tier.reason: shorter than 4"),
                                 ({"alt_a": "ab"}, "--alt", "summary: shorter than 4")):
            rc, out, err = self._hint_record("Testing the minLength hints table", **kw)
            self.assertEqual((rc, out), (2, ""), err)
            self.assertIn(needle, err)
            hints = [ln for ln in err.splitlines() if ln.startswith("HINT:")]
            self.assertEqual(len(hints), 1, err)
            self.assertIn(flag, hints[0])
            self.assertNotIn("V4", hints[0])
            self.assertEqual(err.splitlines()[0], "ERROR: Decision failed V3 schema validation:")

    # HOOK-CHANGE-TRIAGE decide-hints: same change as the mark above (decide HINT lines); failure was "none (new coverage)"; verdict: ADDED; evidence: decide.py V3 error path (HINT lines); the golden lines are captured from the base tree; action: test added.
    def test_valid_record_prints_no_hint(self):
        rc, out, err = self._hint_record("Testing that a valid record prints no hint")
        self.assertEqual(rc, 0, err)
        self.assertNotIn("HINT:", err)
        self.assertNotIn("HINT:", out)

    def record_args(self, *extra):
        return ("record", "--id", "d-receipt-test", "--subject", "Testing the conduct read receipt option",
                "--alt", "a:Option A:R0", "--alt", "b:Option B:R0", "--chosen", "a", "--tier", "T0",
                "--reason", "Just a test", "--revisit-trigger", "a caller outside the module fails to build", "--session", self.sid) + extra

    def conduct_version(self):
        with open(os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json"), encoding="utf-8") as fh:
            return json.load(fh)["conduct_version"]

    def events(self):
        path = os.path.join(self.root, "events.jsonl")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as fh:
            return [json.loads(x) for x in fh if x.strip()]

    def test_read_receipt_with_the_current_version_writes_a_conduct_read_event(self):
        rc, out, err = self.run_cli(*self.record_args("--read", "v%d" % self.conduct_version()))
        self.assertEqual(rc, 0, err)
        outcomes = [e.get("outcome") for e in self.events()]
        self.assertIn("conduct-read:v%d" % self.conduct_version(), outcomes)

    def test_read_receipt_with_another_version_is_refused_and_records_nothing(self):
        rc, out, err = self.run_cli(*self.record_args("--read", "v%d" % (self.conduct_version() + 1)))
        self.assertEqual(rc, 1)
        self.assertIn("conduct-version line says v%d" % self.conduct_version(), err)
        self.assertFalse(os.path.exists(os.path.join(self.root, "ledger.jsonl")))

    def test_record_without_read_writes_no_receipt(self):
        rc, out, err = self.run_cli(*self.record_args())
        self.assertEqual(rc, 0, err)
        self.assertFalse([e for e in self.events() if str(e.get("outcome") or "").startswith("conduct-read:")])

    def fail_probe(self, reason):
        """A `--probe` value that fails without network or prompt ( a class-U escalation needs one): git on a missing local
        repository, an unset variable, a missing path."""
        missing = os.path.join(self.tmp.name, "no-such-repo")
        return {"credential": "git:" + missing, "secret": "env:LAIATH_UNSET_PROBE_VAR_T", "resource-access": "path:" + missing}[reason]

    def with_probe(self, args):
        """`args` plus a failing `--probe` when they record a class-U escalation without one."""
        args = list(args)
        if "--escalate" in args and "--user-only-reason" in args and "--probe" not in args:
            reason = args[args.index("--user-only-reason") + 1]
            if reason in ("credential", "secret", "resource-access"):
                args += ["--probe", self.fail_probe(reason)]
        return args

    def _t0(self, *extra):
        return self.with_probe(["record", "--id", "d-fix-a", "--subject", "Choice of the retry limit for the cache fill",
                "--alt", "a:small limit:R0", "--alt", "b:large limit:R0", "--chosen", "a", "--tier", "T0",
                "--reason", "smallest change, reverted by one commit", "--revisit-trigger", "a caller outside the module fails to build", "--session", self.sid] + list(extra))

    def test_without_root_the_record_goes_to_the_checkout_not_the_cwd(self):
        # run 08fd646b: a run from a task directory made a stray pipeline root there
        import shutil
        chk = os.path.join(self.tmp.name, "checkout")
        os.makedirs(os.path.join(chk, ".laiath", "scripts"))
        shutil.copy(DECIDE_CLI, os.path.join(chk, ".laiath", "scripts", "decide.py"))
        shutil.copytree(os.path.join(os.path.dirname(DECIDE_CLI), "common"), os.path.join(chk, ".laiath", "scripts", "common"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        cwd = os.path.join(self.tmp.name, "taskdir")
        os.makedirs(cwd)
        env = {k: v for k, v in os.environ.items() if k != "CLAUDE_PROJECT_DIR"}
        proc = subprocess.run([sys.executable, os.path.join(chk, ".laiath", "scripts", "decide.py"),
                               "--hooks-dir", HOOKS_DIR] + self._t0(),
                              cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(os.listdir(cwd), [])
        self.assertTrue(os.path.exists(os.path.join(chk, ".laiath", ".option-pipeline", "ledger.jsonl")))

    def test_escalate_event_carries_escalated_to_user_and_passes_the_schema(self):
        rc, out, err = self.run_cli(*self._t0("--escalate", "--user-only-reason", "credential", *self.ESC_FLAGS))
        self.assertEqual(rc, 0, err)
        ev_path = os.path.join(self.root, "events.jsonl")
        with open(ev_path, encoding="utf-8") as fh:
            evs = [json.loads(line) for line in fh if line.strip()]
        ev = [e for e in evs if e.get("surface") == "DecideCLI"][0]
        self.assertTrue(ev["escalated_to_user"])
        import importlib.util
        spec = importlib.util.spec_from_file_location("_opl", os.path.join(HOOKS_DIR, "_option_pipeline.py"))
        lib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lib)
        self.assertEqual(lib.check_event(ev), [])

    def test_a_failed_ledger_write_exits_1_and_says_no_row_was_written(self):
        os.makedirs(os.path.join(self.root, "ledger.jsonl"))   # a directory where the file must go
        rc, out, err = self.run_cli(*self._t0())
        self.assertEqual(rc, 1)
        self.assertIn("no ledger row was written", err)

    def ledger_rows(self):
        with open(os.path.join(self.root, "ledger.jsonl"), encoding="utf-8") as fh:
            return [json.loads(x) for x in fh if x.strip()]

    def test_ledger_row_carries_headless_and_the_event_is_the_ledger_witness_g28_g24(self):
        for val, want in (("1", True), ("0", False)):
            root = os.path.join(self.tmp.name, "r" + val, ".option-pipeline")
            os.makedirs(root)
            env = dict(os.environ, LAIATH_HEADLESS_GOAL=val)
            proc = subprocess.run([sys.executable, DECIDE_CLI, "--root", root, "--hooks-dir", HOOKS_DIR] + self._t0(),
                                  env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            with open(os.path.join(root, "ledger.jsonl"), encoding="utf-8") as fh:
                self.assertIs(json.loads(fh.readline())["headless"], want)
            with open(os.path.join(root, "events.jsonl"), encoding="utf-8") as fh:
                ev = [json.loads(x) for x in fh if x.strip() and json.loads(x)["surface"] == "DecideCLI"][0]
            self.assertEqual((ev["stage"], ev["key"], ev["outcome"]), ("S4", "d-fix-a", "ledger:r1"))
            self.assertIs(ev["headless"], want)               # the event carries the run mode its ledger row carries

    def test_record_succeeds_on_a_cp1252_console_hg002(self):
        env = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONUTF8="0")
        proc = subprocess.run([sys.executable, DECIDE_CLI, "--root", self.root, "--hooks-dir", HOOKS_DIR] + self._t0(),
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Decision recorded successfully: d-fix-a", proc.stdout)
        self.assertNotIn("UnicodeEncodeError", proc.stderr)

    def test_t0_records_are_not_counted_in_decision_records_t17(self):
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        import _option_pipeline as lib
        rc, _o, err = self.run_cli(*self._t0())
        self.assertEqual(rc, 0, err)
        state, _st = lib.read_state(self.root, self.sid)
        self.assertEqual(state["decision_records"], 0)
        self.assertEqual(state["decisions"]["d-fix-a"][4], "T0")

    def test_resolves_marks_the_old_decision_in_the_ledger_g31(self):
        rc, _o, err = self.run_cli(*self._t0())
        self.assertEqual(rc, 0, err)
        rc, _o, err = self.run_cli("record", "--id", "d-fix-b", "--subject", "Choice of the retry backoff for the cache fill",
                                   "--alt", "a:fixed:R0", "--alt", "b:jitter:R0", "--chosen", "b", "--tier", "T0",
                                   "--reason", "one commit to revert", "--revisit-trigger", "a caller outside the module fails to build", "--session", self.sid, "--resolves", "d-fix-a")
        self.assertEqual(rc, 0, err)
        rows = self.ledger_rows()
        old = [r for r in rows if r["decision"]["id"] == "d-fix-a"][-1]
        self.assertEqual(old["decision"]["resolved_by"], "d-fix-b")
        self.assertNotIn("resolved_by", [r for r in rows if r["decision"]["id"] == "d-fix-b"][-1]["decision"])

    def test_resolves_an_unknown_decision_is_refused_and_records_nothing_g31(self):
        rc, _o, err = self.run_cli(*self._t0("--resolves", "d-nope-nothing"))
        self.assertNotEqual(rc, 0)
        self.assertIn("Nothing was recorded", err)
        self.assertFalse(os.path.exists(os.path.join(self.root, "ledger.jsonl")))

    def test_list_and_show(self):
        self.run_cli(
            "record",
            "--id", "d-list-test",
            "--subject", "Testing list and show subcommands",
            "--alt", "a:Option A:R0",
            "--alt", "b:Option B:R0",
            "--chosen", "a",
            "--tier", "T0",
            "--reason", "Just a test", "--revisit-trigger", "a caller outside the module fails to build",
            "--session", self.sid
        )
        # List
        rc, out, err = self.run_cli("list")
        self.assertEqual(rc, 0, err)
        self.assertIn("d-list-test", out)

        # Show
        rc, out, err = self.run_cli("show", "d-list-test")
        self.assertEqual(rc, 0, err)
        self.assertIn('"id": "d-list-test"', out)


    # ---- OP-2 (wave 3): escalation flags, V4 on a CLI record, required inputs, record-name hint ----------------------
    ESC_EVIDENCE = "the registry token exists only in the vault of the user and no file holds it"
    ESC_REASON = "the token value lives only in the vault of the user"
    ESC_FLAGS = ("--escalation-evidence", ESC_EVIDENCE, "--no-pipeline-reason", ESC_REASON)

    def esc_args(self, *extra, subject="Which registry token should the publish step use", probe=True):
        """An escalation record whose own flags are given in `extra` (with `probe`, a failing `--probe` is added to a class-U record)."""
        args = ["record", "--id", "d-esc-a", "--subject", subject, "--alt", "a:ask the user for the token:R0",
                "--alt", "b:publish without the token:R0", "--chosen", "a", "--tier", "T0", "--reason", "only the user holds it",
                "--revisit-trigger", "the user states the token is in a file", "--escalate", "--session", self.sid] + list(extra)
        return self.with_probe(args) if probe else args

    def test_quiet_prints_only_the_recorded_line_and_keeps_warnings_and_exit_code(self):
        # --quiet: short stdout, WARNING still printed, same exit code; default output unchanged.
        flags = ("--user-only-reason", "authorization", *self.ESC_FLAGS)
        subj = "Which quantization should the first stage measure"      # a C6 case (see the test below)
        rc0, out0, err0 = self.run_cli(*self.esc_args(*flags, subject=subj))
        self.assertEqual(rc0, 0, err0)
        self.assertIn("Decision recorded successfully", out0)
        self.assertIn("WARNING: C6", err0)
        self.tmp.cleanup()
        self.setUp()
        qargs = self.esc_args(*flags, "--quiet", subject=subj)
        rc1, out1, err1 = self.run_cli(*qargs)
        self.assertEqual(rc1, rc0, err1)
        self.assertEqual(out1.strip(), "recorded " + qargs[qargs.index("--id") + 1])
        self.assertNotIn("decision-json", out1)
        self.assertIn("WARNING: C6", err1)                              # positive control: the warning is not swallowed

    def test_escalate_authorization_warns_on_c6(self):
        # BD-7: the CLI accepted an authorization record the AskUserQuestion gate then denied (C6); it now warns, exit 0.
        # Subjects: the live engineering-only wording, and the live confirm step (d-confirm-platform), which passes C6.
        rc, _out, err = self.run_cli(*self.esc_args("--user-only-reason", "authorization", *self.ESC_FLAGS,
                                                    subject="Which quantization should the first stage measure"))
        self.assertEqual(rc, 0, err)
        self.assertIn("WARNING: C6", err)
        self.assertIn("AskUserQuestion will deny", err)
        self.assertEqual(self.esc_row()["user_only_reason"], "authorization")
        rc, _out, err = self.run_cli(*self.esc_args("--user-only-reason", "authorization", *self.ESC_FLAGS,
                                                    subject="user-confirm platform-confirm: the declared platform profile for this box"))
        self.assertEqual(rc, 0, err)
        self.assertNotIn("C6", err)
        # an engineering subject that only mentions the roadmap after approve gets the C6 warning
        rc, _out, err = self.run_cli(*self.esc_args("--user-only-reason", "authorization", *self.ESC_FLAGS,
                                                    subject="Should we approve the roadmap change that moves WP3 before WP2"))
        self.assertEqual(rc, 0, err)
        self.assertIn("WARNING: C6", err)
        rc, _out, err = self.run_cli(*self.esc_args("--user-only-reason", "credential", *self.ESC_FLAGS))
        self.assertEqual(rc, 0, err)
        self.assertNotIn("C6", err)

    def _approval_row(self, sid, ts, action, task):
        path = os.path.join(self.root, "gate", sid + ".approvals.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        row = {"v": 1, "ts": ts, "session_id": sid, "agent_id": None, "agent_type": None, "task": task, "kind": "approval",
               "source": "Bash", "action": action, "ref": None, "headless": True}
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def test_approvals_mark_reviewed_closes_only_the_listed_rows_of_the_task(self):
        sid = "sess-appr"
        self._approval_row(sid, "2026-01-01T00:00:01Z", "git push", "t-one")
        self._approval_row(sid, "2026-01-01T00:00:02Z", "gh pr merge", "t-two")
        rc, out, err = self.run_cli("approvals", "--task", "t-one", "--mark-reviewed")
        self.assertEqual(rc, 0, err)
        self.assertIn("HEADLESS-APPROVALS 1 unreviewed", out)
        self.assertIn("git push", out)
        self.assertNotIn("gh pr merge", out)
        with open(os.path.join(self.root, "gate", sid + ".approvals.jsonl"), encoding="utf-8") as fh:
            marker = [json.loads(x) for x in fh if x.strip() and json.loads(x)["kind"] == "reviewed"][0]
        self.assertEqual((marker["task"], marker["through"]), ("t-one", "2026-01-01T00:00:01Z"))
        # the row of the other task of the same file is still listed
        rc, out, err = self.run_cli("approvals", "--task", "t-two")
        self.assertEqual(rc, 0, err)
        self.assertIn("HEADLESS-APPROVALS 1 unreviewed", out)
        self.assertIn("gh pr merge", out)
        # a row of t-one written after the listing (later ts than the marker's `through`) is listed again
        self._approval_row(sid, "2026-01-01T00:00:09Z", "cargo publish", "t-one")
        rc, out, err = self.run_cli("approvals", "--task", "t-one")
        self.assertIn("cargo publish", out)
        self.assertNotIn("git push", out)
        # without --task the marker carries no task and covers every task up to its through
        rc, out, err = self.run_cli("approvals", "--mark-reviewed")
        self.assertEqual(rc, 0, err)
        self.assertIn("HEADLESS-APPROVALS 2 unreviewed", out)
        rc, out, err = self.run_cli("approvals")
        self.assertIn("HEADLESS-APPROVALS none", out)

    def test_approvals_task_lists_and_closes_task_less_rows(self):
        """`approvals --task T` lists the rows of T and the rows whose task is unresolved (marked), and `--mark-reviewed` under
        --task closes both while a row of another task stays unreviewed; without --task the output has no marker."""
        sid = "sess-appr-taskless"
        self._approval_row(sid, "2026-01-01T00:00:01Z", "git push", None)
        self._approval_row(sid, "2026-01-01T00:00:02Z", "gh pr merge", "t-two")
        self._approval_row(sid, "2026-01-01T00:00:03Z", "cargo publish", "t-one")
        rc, out, err = self.run_cli("approvals")
        self.assertEqual(rc, 0, err)
        self.assertNotIn("(task unresolved)", out)
        rc, out, err = self.run_cli("approvals", "--task", "t-one", "--mark-reviewed")
        self.assertEqual(rc, 0, err)
        lines = out.splitlines()
        self.assertEqual(lines[0], "HEADLESS-APPROVALS 2 unreviewed")
        self.assertIn("2026-01-01T00:00:01Z main approval git push (task unresolved)", lines)
        self.assertTrue(any("cargo publish" in ln and "(task unresolved)" not in ln for ln in lines), out)
        self.assertNotIn("gh pr merge", out)
        rc, out, err = self.run_cli("approvals", "--task", "t-one")
        self.assertEqual((rc, out.strip()), (0, "HEADLESS-APPROVALS none"), err)
        rc, out, err = self.run_cli("approvals", "--task", "t-two")
        self.assertEqual(out.splitlines()[0], "HEADLESS-APPROVALS 1 unreviewed")
        self.assertIn("gh pr merge", out)
        self.assertNotIn("git push", out)

    def no_ledger(self):
        return not os.path.exists(os.path.join(self.root, "ledger.jsonl"))

    def esc_row(self):
        return self.ledger_rows()[-1]["decision"]

    UNDECIDED_QUESTION = "Which registry token should the publish step use right now"

    def write_pipeline_record(self, rec_id="pr-esc-test", chosen="a", lineage_id=None, direction="general", scout_run=True,
                              undecided=False, question=None, verdict="support"):
        """`undecided` writes the not-able-to-decide shape: an `escalate` candidate, synthesis.chosen `escalate`, the flag and
        synthesis.question; the reviewer verdict is `verdict` (`oppose` is accepted for such a record)."""
        rec = {"v": 1, "record_id": rec_id, "session_id": self.sid, "tier": "T1",
               "scout": {"candidates": [{"id": "a", "summary": "ask the user", "reversibility": "R0"},
                                        {"id": "b", "summary": "publish without it", "reversibility": "R0"}]},
               "reviews": [{"direction": direction, "risk": "low", "evidence_for": ["the vault is user owned"],
                            "evidence_against": [], "verdict": "support"}],
               "synthesis": {"chosen": chosen, "why_operable_now": "nothing else can supply it", "overturn_evidence": ["a file holds it"],
                             "cheapest_next_check": "search the checkout"},
               "safe_fallback": "skip the publish"}
        if undecided:
            rec["scout"]["candidates"].append({"id": "escalate", "summary": "ask the user", "reversibility": "R0"})
            rec["synthesis"].update({"chosen": "escalate", "not_able_to_decide": True, "question": question or self.UNDECIDED_QUESTION})
        rec["reviews"][0]["verdict"] = verdict
        if verdict == "oppose":
            rec["reviews"][0]["evidence_against"] = ["no candidate can be made without the user"]
        rec["scout"]["agent_id"] = "tkscout-" + rec_id                                # NF-08: the runs the record names
        rec["reviews"][0]["agent_id"] = "tkrev0-" + rec_id
        write_runs(self.root, rec)
        if not scout_run:
            rec["scout"]["agent_id"] = "tkscout-unrun-" + rec_id                    # no runs.jsonl row for this id
        if lineage_id is not None:
            rec["lineage_id"] = lineage_id
        os.makedirs(os.path.join(self.root, "records"), exist_ok=True)
        with open(os.path.join(self.root, "records", "%s__%s.json" % (lineage_id or "nolineage", rec_id)), "w", encoding="utf-8") as fh:
            json.dump(rec, fh)
        return rec_id

    def test_escalation_evidence_missing_rejected(self):
        for extra in (("--user-only-reason", "authorization", "--no-pipeline-reason", self.ESC_REASON),
                      ("--user-only-reason", "authorization", "--no-pipeline-reason", self.ESC_REASON,
                       "--escalation-evidence", "cannot decide this"),                       # under 8 words
                      ("--user-only-reason", "authorization", "--no-pipeline-reason", self.ESC_REASON,
                       "--escalation-evidence", "which registry token should the publish step use")):    # repeats the subject
            rc, _o, err = self.run_cli(*self.esc_args(*extra))
            self.assertEqual(rc, 1, err)
            self.assertIn("--escalation-evidence", err)
            self.assertTrue(self.no_ledger())

    def test_escalation_evidence_valid_accepted(self):
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "credential", *self.ESC_FLAGS))
        self.assertEqual(rc, 0, err)
        d = self.esc_row()
        self.assertEqual(d["escalation_evidence"], self.ESC_EVIDENCE)
        self.assertIs(d["escalated_to_user"], True)

    def test_answer_records_the_chosen_option(self):
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "credential", *self.ESC_FLAGS))
        self.assertEqual(rc, 0, err)
        rc, out, err = self.run_cli("answer", "--id", "d-esc-a", "--chosen", "use the token of the vault", "--session", self.sid)
        self.assertEqual(rc, 0, err)
        d = self.esc_row()
        self.assertEqual((d["id"], d["user_answer"]), ("d-esc-a", "use the token of the vault"))

    def test_fc6_answer_appends_a_resolved_row(self):
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "credential", *self.ESC_FLAGS))
        self.assertEqual(rc, 0, err)
        before = len(self.ledger_rows())
        rc, _o, err = self.run_cli("answer", "--id", "d-esc-a", "--chosen", "publish without the token", "--session", self.sid)
        self.assertEqual(rc, 0, err)
        rows = self.ledger_rows()
        self.assertEqual(len(rows), before + 1)                         # one more row for the same id
        d = rows[-1]["decision"]
        self.assertEqual((d["id"], d["resolved_by"], d["user_answer"], d["escalated_to_user"]),
                         ("d-esc-a", "user", "publish without the token", True))
        # an id that was never escalated, and an unknown id, give a non-zero exit and no row
        rc, _o, err = self.run_cli(*self._t0())
        self.assertEqual(rc, 0, err)
        n = len(self.ledger_rows())
        for bad in ("d-fix-a", "d-never-recorded"):
            rc, _o, err = self.run_cli("answer", "--id", bad, "--chosen", "whatever", "--session", self.sid)
            self.assertNotEqual(rc, 0, bad)
            self.assertEqual(len(self.ledger_rows()), n, bad)

    def test_fc6_escalation_records_ask_user_as_chosen(self):
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "credential", *self.ESC_FLAGS))
        self.assertEqual(rc, 0, err)
        d = self.esc_row()
        self.assertEqual(d["chosen"], "ask-user")                       # the agent's own pick is not the decision of an escalation
        self.assertEqual([a["id"] for a in d["alternatives"]], ["a", "b", "ask-user"])
        self.assertEqual(d["alternatives"][-1], {"id": "ask-user", "summary": "ask the user", "reversibility": "R0"})
        # an ask-user alternative that is already given is not added twice
        args = self.esc_args("--user-only-reason", "credential", *self.ESC_FLAGS)
        args[args.index("d-esc-a")] = "d-esc-b"
        args += ["--alt", "ask-user:ask the user for it:R0"]
        rc, _o, err = self.run_cli(*args)
        self.assertEqual(rc, 0, err)
        d = self.esc_row()
        self.assertEqual((d["id"], d["chosen"], [a["id"] for a in d["alternatives"]]), ("d-esc-b", "ask-user", ["a", "b", "ask-user"]))

    def test_escalation_with_one_alt_is_recorded_and_passes_the_hook_record_check(self):
        """Telemetry 20261110 (G7): `--escalate` with one --alt was refused ("At least 2 alternatives") while the auq hook (C9) denied a
        record with a second alternative, so a resource-access question could not be asked. One --alt plus the implicit ask-user is valid."""
        args = ["record", "--id", "d-esc-one", "--subject", "Which build box should run the GPU stages", "--alt", "supply:user names the box:R0",
                "--chosen", "supply", "--tier", "T0", "--reason", "only the user can name the box", "--revisit-trigger", "the box is named",
                "--escalate", "--session", self.sid, "--user-only-reason", "resource-access", *self.ESC_FLAGS]
        rc, _o, err = self.run_cli(*self.with_probe(args))
        self.assertEqual(rc, 0, err)
        d = self.esc_row()
        self.assertEqual([a["id"] for a in d["alternatives"]], ["supply", "ask-user"])
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        import _option_pipeline as lib
        self.assertTrue(lib.record_alternatives_ok(d))                  # the hook side accepts the same record
        plain = [a for a in args if a not in ("--escalate", "--user-only-reason", "resource-access")]
        plain = [a for a in plain if a not in self.ESC_FLAGS]
        rc, _o, err = self.run_cli(*plain)                              # a plain decision still needs two alternatives
        self.assertEqual(rc, 1)
        self.assertIn("At least 2 alternatives", err)

    def test_no_pipeline_reason_missing_rejected(self):
        for extra in (("--user-only-reason", "credential", "--escalation-evidence", self.ESC_EVIDENCE),
                      ("--user-only-reason", "credential", "--escalation-evidence", self.ESC_EVIDENCE,
                       "--no-pipeline-reason", "none exists")):                               # under 6 words
            rc, _o, err = self.run_cli(*self.esc_args(*extra))
            self.assertEqual(rc, 1, err)
            self.assertIn("--no-pipeline-reason", err)
            self.assertIn("--pipeline-ref", err)
            self.assertTrue(self.no_ledger())

    def test_no_pipeline_reason_valid_accepted(self):
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "credential", *self.ESC_FLAGS))
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.esc_row()["no_pipeline_reason"], self.ESC_REASON)
        # a pipeline ref stands in for the reason
        ref = self.write_pipeline_record()
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "credential", "--escalation-evidence", self.ESC_EVIDENCE,
                                                  "--pipeline-ref", ref))
        self.assertEqual(rc, 0, err)
        self.assertNotIn("no_pipeline_reason", self.esc_row())

    def test_t1_record_error_names_the_exact_direction_fix(self):
        ref = self.write_pipeline_record(rec_id="pr-dir-bad", direction="feasibility")
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "credential", "--escalation-evidence", self.ESC_EVIDENCE,
                                                  "--pipeline-ref", ref))
        self.assertNotEqual(rc, 0)
        self.assertIn('T1 needs one review with direction general: set "direction": "general" on the option-reviewer review', err)
        self.assertIn("RULE RC5:", err)

    def test_provenance_error_names_rc6_and_the_next_line(self):
        ref = self.write_pipeline_record(rec_id="pr-prov-bad", scout_run=False)
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "credential", "--escalation-evidence", self.ESC_EVIDENCE,
                                                  "--pipeline-ref", ref))
        self.assertNotEqual(rc, 0)
        self.assertIn("RULE RC6:", err)
        self.assertIn("NEXT: set scout.agent_id", err)

    def test_no_pipeline_reason_above_t0_names_the_t0_route(self):
        """`--no-pipeline-reason` at T1 or T2 used to pass the flag check and die in the V3 schema ('missing required
        pipeline_ref'); the flag check now says to record the escalation at T0."""
        for tier in ("T1", "T2"):
            args = [tier if a == "T0" else a for a in self.esc_args("--user-only-reason", "credential", *self.ESC_FLAGS)]
            rc, _o, err = self.run_cli(*args)
            self.assertEqual(rc, 1, err)
            self.assertIn("--tier %s needs --pipeline-ref" % tier, err)
            self.assertIn("--tier T0", err)
            self.assertNotIn("V3 schema validation", err)
            self.assertTrue(self.no_ledger())

    def test_escalation_lean_r1_needs_pipeline_ref(self):
        """the tier of an escalation is the floor of the alternative the agent leans to (`--chosen`), so a lean of R1
        cannot be recorded at T0 with a no-pipeline reason; at T1 it needs --pipeline-ref like any T1 decision."""
        r1 = ["a:ask the user for the token:R1" if x == "a:ask the user for the token:R0" else x
              for x in self.esc_args("--user-only-reason", "credential", *self.ESC_FLAGS)]
        rc, _o, err = self.run_cli(*r1)
        self.assertEqual(rc, 2, err)
        self.assertIn("tier floor is T1", err)
        self.assertIn("--pipeline-ref", err)
        self.assertIn("Nothing was recorded", err)
        self.assertTrue(self.no_ledger())
        rc, _o, err = self.run_cli(*["T1" if x == "T0" else x for x in r1])
        self.assertEqual(rc, 1, err)
        self.assertIn("--tier T1 needs --pipeline-ref", err)
        self.assertTrue(self.no_ledger())
        # the R0 lean stays a T0 escalation with a no-pipeline reason
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "credential", *self.ESC_FLAGS))
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.esc_row()["tier"]["level"], "T0")

    def test_decide_refuses_class_u_without_probe(self):
        """a credential, secret or resource-access escalation needs `--probe <kind>:<target>`, a read-only access
        attempt that failed; a probe that succeeds (access works: nothing to ask) or a kind that does not fit the reason is refused."""
        for reason in ("credential", "secret", "resource-access"):
            rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", reason, *self.ESC_FLAGS, probe=False))
            self.assertEqual(rc, 1, err)
            self.assertIn("--probe", err)
            self.assertTrue(self.no_ledger())
        env = dict(os.environ, LAIATH_PROBE_SET_FOR_TEST="x")
        proc = subprocess.run([sys.executable, DECIDE_CLI, "--root", self.root, "--hooks-dir", HOOKS_DIR]
                              + self.esc_args("--user-only-reason", "secret", *self.ESC_FLAGS, "--probe", "env:LAIATH_PROBE_SET_FOR_TEST"),
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("succeeded", proc.stderr)
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "credential", *self.ESC_FLAGS, "--probe", "env:SOME_NAME"))
        self.assertEqual(rc, 1, err)                                     # env is a secret probe, not a credential probe
        self.assertTrue(self.no_ledger())

    def test_decide_stores_a_failed_probe(self):
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "secret", *self.ESC_FLAGS, "--probe", "env:LAIATH_PROBE_UNSET_X1"))
        self.assertEqual(rc, 0, err)
        p = self.esc_row()["access_probe"]
        self.assertEqual((p["kind"], p["target"]), ("env", "LAIATH_PROBE_UNSET_X1"))
        self.assertNotEqual(p["exit"], 0)
        self.assertIsInstance(p["at"], float)
        repo = os.path.join(self.tmp.name, "no-such-repo")
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "resource-access", *self.ESC_FLAGS, "--probe", "path:" + repo))
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.esc_row()["access_probe"]["kind"], "path")
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "authorization", *self.ESC_FLAGS, "--probe", "env:X"))
        self.assertEqual(rc, 1, err)                                     # a probe belongs to a class-U record only

    def test_headless_resource_access_prints_the_infra_abort_line(self):
        """CLAUDE.md Questions to the user, step 16 (harness-test #102): headless, a resource-access record with a failed probe prints the
        `INFRA-ABORT input-missing <d-id>` line main ends the run with; an interactive run prints none."""
        from unittest import mock
        repo = os.path.join(self.tmp.name, "no-such-weights")
        args = self.esc_args("--user-only-reason", "resource-access", *self.ESC_FLAGS, "--probe", "path:" + repo)
        with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": "1"}):
            rc, out, err = self.run_cli(*args)
        self.assertEqual(rc, 0, err)
        line = [x for x in out.splitlines() if x.startswith("INFRA-ABORT ")]
        self.assertEqual(len(line), 1, out)
        self.assertTrue(line[0].startswith("INFRA-ABORT input-missing d-"), line)
        self.assertIn("probe=path:" + repo, line[0])
        self.assertIn("step 16", out)
        with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": "0"}):
            rc, out, err = self.run_cli(*args)
        self.assertEqual(rc, 0, err)
        self.assertNotIn("INFRA-ABORT", out + err)

    AUTH_NOTE = "HEADLESS: an authorization question is approved by this run: carry out the action; no answer is needed."

    def test_headless_credential_and_secret_print_the_user_only_line_authorization_the_note(self):
        """Headless, an escalated record of kind credential or secret prints `INFRA-ABORT user-only <kind> <d-id>` and says the agent must
        not decide it; an authorization record prints the one-line approval note and no abort line (the record is still written); a
        section 4 record prints neither; an interactive run prints none of them."""
        from unittest import mock
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG; evidence: docs/standards/hook-script-programming-standard.md section 8 M1;
        # a headless authorization record used to print `INFRA-ABORT user-only authorization <d-id>` so the run ended on it; a headless run
        # now approves an authorization question itself and decide.py prints the approval note instead, while credential and secret still
        # end the run; action: the authorization case expects the note and no INFRA-ABORT line, the credential and secret cases are kept.
        for kind in ("secret", "credential"):
            args = self.esc_args("--user-only-reason", kind, *self.ESC_FLAGS, subject="Which registry token should the publish step use")
            with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": "1"}):
                rc, out, err = self.run_cli(*args)
            self.assertEqual(rc, 0, err)
            line = [x for x in out.splitlines() if x.startswith("INFRA-ABORT ")]
            self.assertEqual(line, ["INFRA-ABORT user-only %s d-esc-a" % kind], out)
            self.assertIn("must not decide it", out)
            self.assertNotIn("INFRA-ABORT input-missing", out)
            self.assertNotIn(self.AUTH_NOTE, out)
            with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": "0"}):
                rc, out, err = self.run_cli(*args)
            self.assertEqual(rc, 0, err)
            self.assertNotIn("INFRA-ABORT", out + err)
        auth = self.esc_args("--user-only-reason", "authorization", *self.ESC_FLAGS, subject="May I push the release branch to the remote")
        with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": "1"}):
            rc, out, err = self.run_cli(*auth)
        self.assertEqual(rc, 0, err)
        self.assertNotIn("INFRA-ABORT", out + err)
        self.assertEqual([x for x in out.splitlines() if x.startswith("HEADLESS:")], [self.AUTH_NOTE], out)
        self.assertEqual(self.esc_row()["user_only_reason"], "authorization")         # the record is written
        with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": "0"}):
            rc, out, err = self.run_cli(*auth)
        self.assertEqual(rc, 0, err)
        self.assertNotIn("HEADLESS:", out + err)
        self.assertNotIn("INFRA-ABORT", out + err)
        mod = self.decide_module()
        d = {"id": "d-x", "escalated_to_user": True, "user_only_reason": "authorization"}
        with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": "1"}):
            self.assertIsNone(mod.headless_abort_line(d))
            self.assertIn("approved by this run", mod.headless_authorization_note(d))
            self.assertEqual(mod.headless_abort_line(dict(d, user_only_reason="credential")), "INFRA-ABORT user-only credential d-x")
            self.assertIsNone(mod.headless_authorization_note(dict(d, user_only_reason="credential")))
        # control: a section 4 escalation is not of these kinds and prints no line even headless
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG; evidence: docs/standards/hook-script-programming-standard.md section 8 M1; action: the control assertions below are kept with the per-kind ones.
        ref =self.write_pipeline_record(undecided=True, verdict="oppose")
        with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": "1"}):
            rc, out, err = self.run_cli(*self.esc_args("--section4-condition", "3", "--escalation-evidence", self.ESC_EVIDENCE,
                                                       "--pipeline-ref", ref, "--tier", "T1"))
        self.assertEqual(rc, 0, err)                 # the record was accepted, so the missing line is not an error
        self.assertNotIn("INFRA-ABORT", out + err)
        self.assertNotIn(self.AUTH_NOTE, out)

    def _approval_rows(self, session, rows):
        """Write one approvals file for `session` (rows are dicts) the way the hook library names it."""
        os.makedirs(os.path.join(self.root, "gate"), exist_ok=True)
        with open(os.path.join(self.root, "gate", session + ".approvals.jsonl"), "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    def test_approvals_lists_filters_by_task_marks_reviewed_and_never_fails(self):
        """`decide.py approvals` prints `HEADLESS-APPROVALS none` when no row exists, else the count and one line per unreviewed row;
        --task keeps one task's rows, --session one session's; --mark-reviewed appends one marker per listed file so the next call
        lists only newer rows; exit 0 in every case."""
        rc, out, err = self.run_cli("approvals")
        self.assertEqual((rc, out.strip()), (0, "HEADLESS-APPROVALS none"), err)
        s1, s2 = "sess-appr-one", "sess-appr-two"
        self._approval_rows(s1, [
            {"v": 1, "ts": "2026-11-27T10:00:00Z", "agent_type": "implement", "task": "t-a", "kind": "approval", "action": "git push",
             "slice": None, "minutes": None, "reason": None},
            {"v": 1, "ts": "2026-11-27T10:01:00Z", "agent_type": None, "task": "t-b", "kind": "bypass", "action": "claim_funnel.py flag",
             "slice": "S3", "minutes": 60, "reason": "the dispatch gate blocks the task"}])
        self._approval_rows(s2, [
            {"v": 1, "ts": "2026-11-27T10:02:00Z", "agent_type": None, "task": "t-a", "kind": "approval", "action": "gh pr create"}])
        with open(os.path.join(self.root, "gate", s1 + ".approvals.jsonl"), "a", encoding="utf-8") as fh:
            fh.write("not json\n")                                                  # an unreadable line is skipped
        rc, out, err = self.run_cli("approvals")
        self.assertEqual(rc, 0, err)
        lines = out.splitlines()
        self.assertEqual(lines[0], "HEADLESS-APPROVALS 3 unreviewed")
        self.assertIn("2026-11-27T10:00:00Z implement approval git push", lines)
        self.assertIn("2026-11-27T10:01:00Z main bypass claim_funnel.py flag S3 60m -- the dispatch gate blocks the task", lines)
        self.assertEqual(len(lines), 4, out)
        rc, out, err = self.run_cli("approvals", "--task", "t-a")
        self.assertEqual((rc, out.splitlines()[0]), (0, "HEADLESS-APPROVALS 2 unreviewed"), err)
        self.assertNotIn("claim_funnel.py flag", out)
        rc, out, err = self.run_cli("approvals", "--task", "t-a", "--session", s1)
        self.assertEqual((rc, out.splitlines()[0]), (0, "HEADLESS-APPROVALS 1 unreviewed"), err)
        rc, out, err = self.run_cli("approvals", "--task", "t-none")
        self.assertEqual((rc, out.strip()), (0, "HEADLESS-APPROVALS none"), err)
        rc, out, err = self.run_cli("approvals", "--mark-reviewed")
        self.assertEqual(rc, 0, err)
        self.assertIn("HEADLESS-APPROVALS 3 unreviewed", out)
        self.assertIn("marked 2 file(s) reviewed", out)
        for s in (s1, s2):
            with open(os.path.join(self.root, "gate", s + ".approvals.jsonl"), encoding="utf-8") as fh:
                last = [json.loads(x) for x in fh if x.strip().startswith("{")][-1]
            self.assertEqual((last["v"], last["kind"]), (1, "reviewed"), s)
            self.assertIn("ts", last)
            self.assertIn("through", last)
        rc, out, err = self.run_cli("approvals")
        self.assertEqual((rc, out.strip()), (0, "HEADLESS-APPROVALS none"), err)
        self._approval_rows(s2, [{"v": 1, "ts": "2026-11-27T11:00:00Z", "agent_type": None, "task": "t-a", "kind": "approval", "action": "gh pr merge"}])
        rc, out, err = self.run_cli("approvals")
        self.assertEqual(rc, 0, err)
        self.assertEqual(out.splitlines()[0], "HEADLESS-APPROVALS 1 unreviewed")
        self.assertIn("gh pr merge", out)
        rc, out, err = self.run_cli("approvals", "--session", "no such session")           # an invalid session id lists nothing, still exit 0
        self.assertEqual((rc, out.strip()), (0, "HEADLESS-APPROVALS none"), err)

    def test_r6_1_a_git_probe_target_is_never_passed_as_an_option(self):
        """a git probe target that starts with a dash (`--upload-pack=<cmd>`) is refused by `parse_probe` and by
        `run_probe` before any process starts, so nothing runs and no record is written; a URL, scp-style remote or local path stays a target."""
        import subprocess as sp
        from unittest import mock
        marker = os.path.join(self.tmp.name, "injected")
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "credential", *self.ESC_FLAGS, "--probe", "git:--upload-pack=touch " + marker))
        self.assertEqual(rc, 1, err)
        self.assertFalse(os.path.exists(marker))
        self.assertTrue(self.no_ledger())
        mod = self.decide_module()
        for bad in ("git:--upload-pack=touch x", "git:-c", "git:not a url"):
            with self.assertRaises(ValueError, msg=bad):
                mod.parse_probe(bad)
        for good in ("git:https://example.invalid/r.git", "git:git@example.invalid:o/r.git", "git:" + os.path.join(self.tmp.name, "r")):
            self.assertEqual(mod.parse_probe(good)[0], "git", good)
        with mock.patch.object(sp, "run", side_effect=AssertionError("a process started")):
            self.assertNotEqual(mod.run_probe("git", "--upload-pack=touch " + marker), 0)
        self.assertFalse(os.path.exists(marker))

    def test_decide_refuses_a_probe_that_succeeds(self):
        # a readable path means the access works, so there is nothing to ask the user and nothing is recorded
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "resource-access", *self.ESC_FLAGS, "--probe", "path:" + self.tmp.name))
        self.assertEqual(rc, 1, err)
        self.assertIn("succeeded", err)
        self.assertIn("Nothing was recorded", err)

    def test_section4_condition_missing_rejected(self):
        # neither kind nor condition; both; condition 5 without a pipeline ref; a flag without --escalate; a value outside 3..7
        rc, _o, err = self.run_cli(*self.esc_args(*self.ESC_FLAGS))
        self.assertEqual(rc, 1, err)
        self.assertIn("--section4-condition", err)
        rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "credential", "--section4-condition", "3", *self.ESC_FLAGS))
        self.assertEqual(rc, 1, err)
        self.assertIn("exactly one", err)
        rc, _o, err = self.run_cli(*self.esc_args("--section4-condition", "5", *self.ESC_FLAGS))
        self.assertEqual(rc, 1, err)
        self.assertIn("--pipeline-ref", err)
        rc, _o, err = self.run_cli(*self._t0("--section4-condition", "3"))
        self.assertEqual(rc, 1, err)
        self.assertIn("--escalate", err)
        rc, _o, err = self.run_cli(*self.esc_args("--section4-condition", "8", *self.ESC_FLAGS))
        self.assertEqual(rc, 2, err)          # argparse choices 3..7
        self.assertTrue(self.no_ledger())

    def test_section4_condition_valid_accepted(self):
        # a section 4 record needs --pipeline-ref to a not-able-to-decide record at T1; reviewers may oppose every candidate
        ref = self.write_pipeline_record(undecided=True, verdict="oppose")
        rc, _o, err = self.run_cli(*self.esc_args("--section4-condition", "3", "--escalation-evidence", self.ESC_EVIDENCE,
                                                  "--pipeline-ref", ref, "--tier", "T1"))
        self.assertEqual(rc, 0, err)
        d = self.esc_row()
        self.assertEqual(d["section4_condition"], 3)
        self.assertNotIn("user_only_reason", d)
        ref = self.write_pipeline_record(rec_id="pr-esc-five", undecided=True)
        rc, _o, err = self.run_cli(*self.esc_args("--section4-condition", "5", "--escalation-evidence", self.ESC_EVIDENCE,
                                                  "--pipeline-ref", ref, "--tier", "T1"))
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.esc_row()["section4_condition"], 5)

    def test_u74_section4_refusals(self):
        """Contract 5: --no-pipeline-reason, T0, no ref, a record without the flag, a reused record, a record with no
        question overlap are each refused (nothing recorded) and name the next command; replay of (condition 6 + reason)."""
        for cond in ("3", "6", "7"):
            rc, _o, err = self.run_cli(*self.esc_args("--section4-condition", cond, *self.ESC_FLAGS))
            self.assertNotEqual(rc, 0, err)
            self.assertIn("--no-pipeline-reason is refused", err)
            self.assertIn("/laiath:option-pipeline", err)
        ref = self.write_pipeline_record(undecided=True)
        rc, _o, err = self.run_cli(*self.esc_args("--section4-condition", "6", "--escalation-evidence", self.ESC_EVIDENCE, "--pipeline-ref", ref))
        self.assertEqual(rc, 1, err)                                       # tier T0
        self.assertIn("--tier T0 is refused", err)
        rc, _o, err = self.run_cli(*self.esc_args("--section4-condition", "6", "--escalation-evidence", self.ESC_EVIDENCE, "--tier", "T1"))
        self.assertEqual(rc, 1, err)                                       # no ref
        self.assertIn("needs --pipeline-ref", err)
        plain = self.write_pipeline_record(rec_id="pr-esc-plain")
        rc, _o, err = self.run_cli(*self.esc_args("--section4-condition", "6", "--escalation-evidence", self.ESC_EVIDENCE,
                                                  "--pipeline-ref", plain, "--tier", "T1"))
        self.assertNotEqual(rc, 0, err)                                    # record lacks not_able_to_decide
        self.assertIn("not_able_to_decide", err)
        far = self.write_pipeline_record(rec_id="pr-esc-far", undecided=True, question="Pick the cache eviction policy for the proxy")
        rc, _o, err = self.run_cli(*self.esc_args("--section4-condition", "6", "--escalation-evidence", self.ESC_EVIDENCE,
                                                  "--pipeline-ref", far, "--tier", "T1"))
        self.assertNotEqual(rc, 0, err)                                    # question shares no word with the subject
        self.assertIn("shares no word", err)
        self.assertTrue(self.no_ledger())
        rc, _o, err = self.run_cli(*self.esc_args("--section4-condition", "6", "--escalation-evidence", self.ESC_EVIDENCE,
                                                  "--pipeline-ref", ref, "--tier", "T1"))
        self.assertEqual(rc, 0, err)                                       # positive control: the same call with a good record
        other = ["record", "--id", "d-esc-b", "--subject", "Which registry token should the publish step use", "--alt", "a:ask the user:R0",
                 "--alt", "b:publish without it:R0", "--chosen", "a", "--tier", "T1", "--reason", "only the user holds it",
                 "--revisit-trigger", "the user answers", "--escalate", "--session", self.sid, "--section4-condition", "6",
                 "--escalation-evidence", self.ESC_EVIDENCE, "--pipeline-ref", ref]
        rc, _o, err = self.run_cli(*other)
        self.assertNotEqual(rc, 0, err)                                    # the record already backs d-esc-a
        self.assertIn("pipeline-record-reused", err)

    def t0_alt(self, summary, *extra, alt_id="a"):
        return ["record", "--id", "d-v4-cli", "--subject", "Choice of the change set for the cache fill",
                "--alt", "%s:%s:R0" % (alt_id, summary), "--alt", "b:leave the cache fill as it is:R0", "--chosen", alt_id,
                "--tier", "T0", "--reason", "smallest change, one commit", "--revisit-trigger", "a caller fails to build",
                "--session", self.sid] + list(extra)

    def test_decide_v4_on_cli_record(self):
        six = "edit lib/a.py lib/b.py lib/c.py lib/d.py lib/e.py lib/f.py together"
        rc, _o, err = self.run_cli(*self.t0_alt(six))
        self.assertEqual(rc, 2, err)
        self.assertIn("V4", err)
        self.assertIn("6 files", err)
        self.assertTrue(self.no_ledger())
        rc, _o, err = self.run_cli(*self.t0_alt("edit src/a.py and docs/b.md"))            # two top-level directories
        self.assertEqual(rc, 2, err)
        self.assertIn("V4", err)
        self.assertIn("2 top-level directories", err)
        self.assertTrue(self.no_ledger())
        rc, _o, err = self.run_cli(*self.t0_alt("edit lib/a.py lib/b.py lib/c.py lib/d.py lib/e.py together"))   # five files, one directory
        self.assertEqual(rc, 0, err)
        rc, _o, err = self.run_cli(*self.t0_alt(six, "--tier", "T1"))                       # the same names are no V4 above T0
        self.assertEqual(rc, 2, err)                                                        # T1 stops on its missing pipeline ref (V3), not on V4
        self.assertNotIn("V4", err)
        self.assertIn("pipeline_ref", err)

    def test_decide_requires_revisit_and_reason(self):
        def without(flag):
            args = self._t0()
            i = args.index(flag)
            return args[:i] + args[i + 2:]
        rc, _o, err = self.run_cli(*without("--reason"))
        self.assertEqual(rc, 1, err)
        self.assertIn("--reason is required", err)
        self.assertTrue(self.no_ledger())
        rc, _o, err = self.run_cli(*without("--revisit-trigger"))
        self.assertEqual(rc, 1, err)
        self.assertIn("--revisit-trigger is required", err)
        self.assertTrue(self.no_ledger())
        rc, _o, err = self.run_cli(*self._t0("--revisit-trigger", "   "))
        self.assertEqual(rc, 1, err)
        self.assertIn("--revisit-trigger is required", err)
        self.assertTrue(self.no_ledger())
        rc, _o, err = self.run_cli(*self._t0("--revisit-trigger", "a caller outside the module fails to build"))
        self.assertEqual(rc, 0, err)
        d = self.esc_row()
        self.assertEqual(d["revisit_trigger"], "a caller outside the module fails to build")
        self.assertEqual(d["tier"]["reason"], "smallest change, reverted by one commit")      # no boilerplate fill

    def test_decide_invalid_rev_blast_rejected(self):
        base = ["record", "--id", "d-rev-bad", "--subject", "Choice of the retry limit for the cache fill",
                "--alt", "a:small limit:R9", "--alt", "b:large limit:R0", "--chosen", "b", "--tier", "T0", "--reason", "one commit",
                "--revisit-trigger", "a caller fails to build", "--session", self.sid]
        rc, _o, err = self.run_cli(*base)                                                    # colon form, unknown label
        self.assertEqual(rc, 1, err)
        self.assertIn("R9", err)
        self.assertIn("not one of R0, R1, R2", err)
        self.assertTrue(self.no_ledger())
        json_alt = json.dumps({"id": "a", "summary": "small limit", "reversibility": "R5"})
        rc, _o, err = self.run_cli(*(base[:6] + [json_alt] + base[7:]))                      # JSON form, unknown label
        self.assertEqual(rc, 1, err)
        self.assertIn("R5", err)
        self.assertTrue(self.no_ledger())
        good = base[:6] + ["a:small limit:R0"] + base[7:]
        rc, _o, err = self.run_cli(*(good + ["--blast", "B9"]))                              # unknown blast (argparse refuses it: exit 2)
        self.assertEqual(rc, 2, err)
        self.assertIn("B9", err)
        rc, _o, err = self.run_cli(*(good + ["--reversibility", "R7"]))                      # unknown tier reversibility (argparse: exit 2)
        self.assertEqual(rc, 2, err)
        self.assertIn("R7", err)
        self.assertTrue(self.no_ledger())
        rc, _o, err = self.run_cli(*good)
        self.assertEqual(rc, 0, err)

    def test_decide_record_hint_matches_auq_lookup(self):
        import re
        rc, out, err = self.run_cli(*self._t0("--revisit-trigger", "a caller outside the module fails to build"))
        self.assertEqual(rc, 0, err)
        hint = [ln for ln in out.splitlines() if ln.strip().startswith("lineage_id:")][0]
        self.assertIn("<lq-lineage>__<pr-id>.json", hint)                                   # the family the question hook looks up
        self.assertIsNone(re.search(r"ld-[0-9a-f]{16}__", out))                              # never the decision's own ld- id
        # only the lq- family or nolineage names a record file ( the hint now also names the no-lineage form)
        self.assertNotIn("<pr-id>.json", hint.replace("<lq-lineage>__<pr-id>.json", "").replace("nolineage__<pr-id>.json", "").replace("ld-<id>__<pr-id>.json", ""))
        self.assertIn("ld- id ties this decision to its ledger row only", hint)              # says which id kind goes where
        self.assertIn("put that same lq- id in the record's lineage_id field", hint)       # R5: file prefix and lineage_id are one id
        self.assertIn("an ld- id is valid only as both the file-name prefix and the lineage_id together", hint)
        rc, _o, err = self.run_cli(*self._t0("--revisit-trigger", "a caller outside the module fails to build",
                                             "--id", "d-fix-b", "--pipeline-ref", "pr-no-such-record"))
        self.assertEqual(rc, 2, err)
        self.assertIn("<lq-lineage>__pr-no-such-record.json", err)
        self.assertIn("put that same lq- id in the record's lineage_id field", err)          # R5: the same rule as the success hint
        self.assertIn("an ld- id is valid only as both the file-name prefix and the lineage_id together", err)

    def test_pipeline_ref_with_another_decisions_ld_id_is_refused(self):
        """A ref'd record whose lineage_id is the ld- id of another decision subject is refused (exit 2, nothing recorded).
        An lq- id, no lineage or this decision's own ld- id is accepted."""
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        import _option_pipeline as lib
        subject = "Which registry token should the publish step use"
        other = lib.decision_lineage("Choice of the retry limit for the cache fill")
        own = lib.decision_lineage(subject)
        self.assertTrue(other.startswith("ld-") and own.startswith("ld-") and other != own)
        ref = self.write_pipeline_record(rec_id="pr-ld-other", lineage_id=other, undecided=True)
        rc, _o, err = self.run_cli(*self.esc_args("--section4-condition", "5", "--escalation-evidence", self.ESC_EVIDENCE,
                                                  "--pipeline-ref", ref, "--tier", "T1"))
        self.assertEqual(rc, 2, err)
        self.assertIn("--pipeline-ref pr-ld-other", err)
        self.assertIn(other, err)
        self.assertIn(own, err)
        self.assertIn("an ld- id is valid only as both the file-name prefix and the lineage_id together", err)   # R5: the remedy is the shared rule
        self.assertTrue(self.no_ledger())                                                    # refused before anything is written
        for rid, lin in (("pr-ld-own", own), ("pr-lq-id", "lq-0123456789abcdef"), ("pr-no-lin", None)):
            ref = self.write_pipeline_record(rec_id=rid, lineage_id=lin, undecided=True)
            rc, _o, err = self.run_cli(*self.esc_args("--section4-condition", "5", "--escalation-evidence", self.ESC_EVIDENCE,
                                                      "--pipeline-ref", ref, "--tier", "T1"))
            self.assertEqual(rc, 0, err)
            self.assertNotIn("WARNING", err, rid)
            self.assertEqual(self.esc_row()["pipeline_ref"], rid)

    # ---- OP-2 wave 3 round 1 fix ( .. 6) ---------------------------------------------------------------
    def decide_module(self):
        """decide.py loaded as a module (its functions are called directly: the in-function guards are not reachable through argparse)."""
        import importlib.util
        spec = importlib.util.spec_from_file_location("decide_under_test", DECIDE_CLI)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def record_namespace(self, **over):
        import argparse
        base = dict(root=self.root, hooks_dir=HOOKS_DIR, id="d-direct-a", subject="Choice of the retry limit for the cache fill",
                    alt=["a:small limit:R0", "b:large limit:R0"], chosen="a", tier="T0", reason="smallest change, one commit",
                    reversibility=None, blast="B1", revisit_trigger="a caller fails to build", pipeline_ref=None, lesson=None,
                    superseded_by=None, resolves=None, check_status="not-run", escalate=False, user_only_reason=None,
                    section4_condition=None, escalation_evidence=None, no_pipeline_reason=None, read=None, session=self.sid, json=False)
        base.update(over)
        return argparse.Namespace(**base)

    def call_record(self, **over):
        """(rc, stderr) of cmd_record called directly with a namespace."""
        import contextlib
        import io
        mod = self.decide_module()
        err, out = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
            rc = mod.cmd_record(self.record_namespace(**over))
        return rc, err.getvalue()

    def test_r1_op2_1_missing_reversibility_label_rejected(self):
        # no documented default label, so a missing one is an error, never a silent R0
        mod = self.decide_module()
        json_no_key = json.dumps({"id": "a", "summary": "small limit"})
        for raw in ("a:small limit", "a", json_no_key):
            with self.assertRaises(ValueError, msg=raw):
                mod.parse_alt(raw)
        for raw, word in (("a:small limit", "no reversibility label"), ("a", "no reversibility label"), (json_no_key, "no reversibility key")):
            args = self._t0()
            args[args.index("--alt") + 1] = raw
            rc, _o, err = self.run_cli(*args)
            self.assertEqual(rc, 1, err)
            self.assertIn(word, err)
            self.assertIn("Nothing was recorded", err)
            self.assertIn("R0|R1|R2", err)
            self.assertTrue(self.no_ledger())
        rc, _o, err = self.run_cli(*self._t0())                                             # the labelled form is recorded
        self.assertEqual(rc, 0, err)

    def test_r1_op2_2_unknown_blast_and_tier_pin_exit_and_text(self):
        # through the CLI argparse refuses the value (exit 2); a direct call reaches the in-function guards, which exit 2 as well
        for flag, value in (("--blast", "B9"), ("--reversibility", "R7"), ("--tier", "T9")):
            rc, _o, err = self.run_cli(*self._t0(flag, value))
            self.assertEqual(rc, 2, err)
            self.assertIn("invalid choice", err)
            self.assertIn(value, err)
            self.assertTrue(self.no_ledger())
        rc, err = self.call_record(blast="B9")
        self.assertEqual(rc, 2, err)
        self.assertIn("--blast 'B9' is not one of B1, B2, B3", err)
        self.assertIn("Nothing was recorded", err)
        rc, err = self.call_record(reversibility="R7")
        self.assertEqual(rc, 2, err)
        self.assertIn("--reversibility 'R7' is not one of R0, R1, R2", err)
        self.assertIn("Nothing was recorded", err)
        rc, err = self.call_record(tier="T9")
        self.assertEqual(rc, 2, err)
        self.assertIn("'T9' not in enum", err)
        self.assertTrue(self.no_ledger())
        rc, err = self.call_record()                                                         # the same namespace with valid values is recorded
        self.assertEqual(rc, 0, err)

    def test_r1_op2_3_t0_with_many_unlisted_files_is_refused(self):
        # the V4 count sees absolute paths, backslash paths, any extension, bare names and globs
        cases = {
            "absolute": "edit /abs/a.py /abs/b.py /abs/c.py /abs/d.py /abs/e.py /abs/f.py together",
            "backslash, six files": "edit lib\\a.py lib\\b.py lib\\c.py lib\\d.py lib\\e.py lib\\f.py together",
            "backslash, two directories": "edit src\\a.py and docs\\b.md",
            "any extension": "edit lib/a.go lib/b.cu lib/c.cl lib/d.ps1 lib/e.ipp lib/f.zig together",
            "bare names": "edit Makefile Dockerfile Jenkinsfile Vagrantfile Rakefile Gemfile together",
            "glob": "rewrite every file that matches lib/*.py",
            "recursive glob": "rewrite **/*.go everywhere",
            "brace glob": "edit lib/{a,b,c,d,e,f}.py together",                              # ( rule 2)
            "extensionless files under a real top-level directory": "edit docs/a docs/b docs/c docs/d docs/e docs/f docs/g",     # rule 4
            "digit-start extensions": "edit a.7z b.7z c.7z d.7z e.7z f.7z together",       # rule 5
        }
        for name, summary in cases.items():
            rc, _o, err = self.run_cli(*self.t0_alt(summary))
            self.assertEqual(rc, 2, "%s: %s" % (name, err))
            self.assertIn("V4", err, name)
            self.assertTrue(self.no_ledger(), name)
        prose = "read/write v1.2 e.g. and/or python 3.x a.k.a. www.example.com"          # prose is no file (a URL holds a colon: test_r2_op2r2_6 sends it in the JSON --alt form)
        rc, _o, err = self.run_cli(*self.t0_alt("edit lib/a.py lib/b.py lib/c.py lib/d.py and " + prose + " lib/e.py"))
        self.assertEqual(rc, 0, err)                                                         # five files in one directory; prose is no file
        # one owner of the limits: the same inputs through decide.py and through the hook library's directory rule
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        import _option_pipeline as lib
        mod = self.decide_module()
        for names in (["a.py", "lib/b.go", "lib/c.cu"], ["src/a.py", "docs/b.md", "src/c.yml"], ["x/y/z.rs", "x/q.h", "w.toml"], []):
            self.assertEqual(mod.named_files(" ".join(names)), (sorted(names), lib._top_dirs(names)), names)
        # the limits are behaviour, not source text. decide.py names them once (V4_MAX_FILES, V4_MAX_DIRS: the numbers the
        # hook applies, 5 files in 1 top-level directory); the five-file record above is recorded, one file more or one directory more is refused.
        self.assertEqual((mod.V4_MAX_FILES, mod.V4_MAX_DIRS), (5, 1))
        over_files = " ".join("lib/f%d.py" % i for i in range(mod.V4_MAX_FILES + 1))
        over_dirs = " ".join("d%d/a.py" % i for i in range(mod.V4_MAX_DIRS + 1))
        for name, summary in (("one file over the limit", over_files), ("one directory over the limit", over_dirs)):
            rc, _o, err = self.run_cli(*self.t0_alt("edit " + summary, alt_id="c"))
            self.assertEqual(rc, 2, "%s: %s" % (name, err))
            self.assertIn("V4", err, name)

    def test_r1_op2_4_case_kept_and_leading_dot_slash_stripped(self):
        # two files that differ only in case are two files; a leading ./ is no directory
        mod = self.decide_module()
        self.assertEqual(mod.named_files("src/A.py src/a.py"), (["src/A.py", "src/a.py"], ["src"]))
        self.assertEqual(mod.named_files("./a/x.py a/y.py"), (["a/x.py", "a/y.py"], ["a"]))
        rc, _o, err = self.run_cli(*self.t0_alt("edit ./lib/a.py and lib/b.py"))             # one directory once ./ is stripped
        self.assertEqual(rc, 0, err)
        rc, _o, err = self.run_cli(*self.t0_alt("edit lib/A.py lib/a.py lib/B.py lib/b.py lib/C.py lib/c.py", alt_id="c"))
        self.assertEqual(rc, 2, err)                                                         # six files, not three
        self.assertIn("6 files", err)

    def checkout_with(self, *dirs):
        """A copy of decide.py in a scratch checkout that has the given top-level directories (rule 4 of reads them from PROJECT_ROOT)."""
        import shutil
        chk = os.path.join(self.tmp.name, "chk-" + "-".join(dirs))
        os.makedirs(os.path.join(chk, ".laiath", "scripts"))
        for d in dirs:
            os.makedirs(os.path.join(chk, d))
        shutil.copy(DECIDE_CLI, os.path.join(chk, ".laiath", "scripts", "decide.py"))
        return chk

    def v4_record(self, summary, checkout, rid):
        """(exit code, stderr) of a T0 record whose chosen alternative holds `summary` (JSON form of --alt: the summary may hold colons)."""
        alt = json.dumps({"id": "a", "summary": summary, "reversibility": "R0"})
        cmd = [sys.executable, os.path.join(checkout, ".laiath", "scripts", "decide.py"), "--root", self.root, "--hooks-dir", HOOKS_DIR,
               "record", "--id", rid, "--subject", "Choice of the change set for the cache fill", "--alt", alt,
               "--alt", "b:leave the cache fill as it is:R0", "--chosen", "a", "--tier", "T0", "--reason", "smallest change, one commit",
               "--revisit-trigger", "a caller fails to build", "--session", self.sid]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return proc.returncode, proc.stderr

    def test_r2_op2r2_1_v4_separator_brace_colon_digit_extension_spellings_refused(self):
        # every spelling the review found that hid files from the V4 count is refused at T0
        chk = self.checkout_with("src", "docs")
        refused = {
            "seven extensionless files under a real top-level directory": "edit src/a src/b src/c src/d src/e src/f src/g",
            "brace group": "edit src/{a,b,c,d,e,f}.py",
            "colon-joined list": "src/a.py:src/b.py:src/c.py:src/d.py:src/e.py:src/f.py",
            "digit-start extensions, no directory": "edit a.7z b.7z c.7z d.7z e.7z f.7z",
            "digit-start extensions in one directory": "edit src/a.7z src/b.7z src/c.7z src/d.7z src/e.7z src/f.7z",
            "character class glob": "edit src/[ab].py",
            "question-mark glob": "edit src/?.py",
            "equals, pipe, comma and semicolon separators": "src/a.py=src/b.py|src/c.py,src/d.py;src/e.py src/f.py",
            "line suffixes do not make one file two": "src/a.py:1 src/b.py:2:3 src/c.py:4 src/d.py:5 src/e.py:6 src/f.py:7",
            "colon list over two directories": "src/a.py:docs/b.md",
        }
        for i, (name, summary) in enumerate(refused.items()):
            rc, err = self.v4_record(summary, chk, "d-v4-bypass-%d" % i)
            self.assertEqual(rc, 2, "%s: %s" % (name, err))
            self.assertIn("V4", err, name)
            self.assertTrue(self.no_ledger(), name)
        # the tokenizer itself, in the scratch checkout (its top-level directories are src and docs)
        mod = self.decide_module()
        mod.PROJECT_ROOT = chk
        files, dirs, globs = mod.v4_scope(refused["seven extensionless files under a real top-level directory"])
        self.assertEqual((len(files), dirs, globs), (7, ["src"], []))
        self.assertEqual(mod.v4_scope(refused["brace group"]), ([], [], ["src/{a,b,c,d,e,f}.py"]))
        files, dirs, globs = mod.v4_scope(refused["colon-joined list"])
        self.assertEqual((len(files), dirs, globs), (6, ["src"], []))
        self.assertEqual(len(mod.v4_scope(refused["digit-start extensions, no directory"])[0]), 6)
        self.assertEqual(mod.v4_scope("src/a.py:12:3 src/a.py:7"), (["src/a.py"], ["src"], []))   # a line suffix is no part
        self.assertEqual(mod.v4_scope("C:/x/a.py")[0], ["C:/x/a.py"])                           # a drive letter stays one path
        self.assertIn("7z", mod.FILE_EXTENSIONS)
        # controls: what is not a bypass is recorded (two extensionless files, a line suffix, a colon after one file)
        rc, err = self.v4_record("edit src/a src/b and src/c.py:12 then note: done", chk, "d-v4-control")
        self.assertEqual(rc, 0, err)

    def test_rn1_rnop_3_v4_line_range_node_id_and_anchor_spellings_count_as_files(self):
        # a line range, a pytest node id and a #L anchor after a file are no part of the name: six such files
        # in one summary are six files, refused at T0 with V4 through the CLI; five of each spelling are recorded
        chk = self.checkout_with("src", "docs")
        mod = self.decide_module()
        mod.PROJECT_ROOT = chk
        spellings = {
            "line range": ["src/a.py:12-14", "src/b.py:3-5", "src/c.py:9-9", "src/d.py:1-2", "src/e.py:4-5", "src/f.py:7-8"],
            "node id": ["src/a.py::t1", "src/b.py::t2", "src/c.py::T3::t3", "src/d.py::t4", "src/e.py::t5", "src/f.py::t6"],
            "anchor": ["src/a.py#L1", "src/b.py#L2", "src/c.py#L3-L9", "src/d.py#L4", "src/e.py#L5", "src/f.py#L6"],
        }
        for i, (name, words) in enumerate(spellings.items()):
            self.assertEqual(len(mod.v4_scope("edit " + " ".join(words))[0]), 6, name)
            rc, err = self.v4_record("edit " + " ".join(words), chk, "d-v4-spell-%d" % i)
            self.assertEqual(rc, 2, "%s: %s" % (name, err))
            self.assertIn("V4", err, name)
            self.assertIn("6 files", err, name)
            self.assertNotIn("d-v4-spell-%d" % i, [] if self.no_ledger() else [r["decision"]["id"] for r in self.ledger_rows()], name)   # the refused record wrote nothing
            rc, err = self.v4_record("edit " + " ".join(words[:5]), chk, "d-v4-spell-ok-%d" % i)
            self.assertEqual(rc, 0, "%s: %s" % (name, err))
        # one file written twice with two spellings is still one file; a bare build file takes a range too
        self.assertEqual(mod.v4_scope("src/a.py:12-14 src/a.py::t1 src/a.py#L1"), (["src/a.py"], ["src"], []))
        self.assertEqual(mod.v4_scope("Makefile:3-5")[0], ["Makefile"])
        self.assertEqual(mod.v4_scope("src/a.py:src/b.py#L1")[0], ["src/a.py", "src/b.py"])           # two paths in one word stay two
        self.assertEqual(mod.v4_scope("issue #12 and note:later std::vector 12:30-14:00"), ([], [], []))

    def test_r2_op2r2_6_v4_urls_and_prose_words_are_not_files(self):
        # a URL, a version, an abbreviation and a word with a slash are prose, so they neither raise
        # the file count nor split a T0 record that names five real files
        chk = self.checkout_with("src", "docs")
        mod = self.decide_module()
        mod.PROJECT_ROOT = chk
        prose = {
            "two URLs on different hosts": "follow https://a.com/x.md and http://b.org/y.html",
            "versions, abbreviation and a www host": "keep python 3.x and node 20.x or a.k.a. www.example.com",
            "words with a slash that are no path": "use and/or read/write TCP/IP and n/a here",
            "a host with an extension-like tail": "ask example.com about it",
            "a URL with a file and a query": "see https://host.io/dir/a.py?x=1 for it",
        }
        for name, text in prose.items():
            self.assertEqual(mod.v4_scope(text), ([], [], []), name)
        # a URL hides nothing: a file written after it still counts, a path with a real top-level directory counts without an extension
        self.assertEqual(mod.v4_scope("see https://a.com/x.md then src/a.py"), (["src/a.py"], ["src"], []))
        self.assertEqual(mod.v4_scope("docs/readme and ./docs/notes"), (["docs/notes", "docs/readme"], ["docs"], []))
        # through the CLI: five real files plus all the prose is recorded; six real files plus the prose are still refused
        five = " ".join("src/f%d.py" % i for i in range(5))
        every = " ".join(prose.values())
        rc, err = self.v4_record("edit " + five + " and " + every, chk, "d-v4-prose-six")
        self.assertEqual(rc, 0, err)
        rc, err = self.v4_record("edit " + five + " src/f5.py and " + every, chk, "d-v4-prose-seven")
        self.assertEqual(rc, 2, err)
        self.assertIn("V4", err)
        self.assertIn("6 files", err)
        self.assertEqual([r["decision"]["id"] for r in self.ledger_rows()], ["d-v4-prose-six"])   # the refused record wrote nothing

    def esc_namespace(self, evidence, pipeline_ref=""):
        import argparse
        return argparse.Namespace(user_only_reason="credential", section4_condition=None, escalation_evidence=evidence,
                                  pipeline_ref=pipeline_ref, no_pipeline_reason="there is no pipeline record for this question",
                                  probe=self.fail_probe("credential"))

    def test_r1_op2_5_subject_plus_two_words_is_refused(self):
        # evidence needs at least 4 tokens that are not in the subject
        subject = "Which registry token should the publish step use"
        for extra, accepted in ((" today please", False), (" alpha beta gamma", False), (" alpha beta gamma delta", True)):
            rc, _o, err = self.run_cli(*self.esc_args("--user-only-reason", "credential", "--escalation-evidence", subject + extra,
                                                      "--no-pipeline-reason", self.ESC_REASON, subject=subject))
            if accepted:
                self.assertEqual(rc, 0, err)
            else:
                self.assertEqual(rc, 1, extra + err)
                self.assertIn("--escalation-evidence", err)
                self.assertIn("not in the subject", err)
                self.assertIn("Nothing was recorded", err)
        self.assertEqual(len(self.ledger_rows()), 1)                                         # only the accepted one
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        import _option_pipeline as lib
        mod = self.decide_module()
        self.assertIsNotNone(mod.escalation_error(lib, self.esc_namespace(subject + " today please"), subject))
        self.assertIsNone(mod.escalation_error(lib, self.esc_namespace(subject + " alpha beta gamma delta"), subject))

    def test_r1_op2_6_evidence_min_words_pinned_to_library(self):
        # decide.py reads the word minimum from the hook library (one owner), so the two cannot drift apart
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        import _option_pipeline as lib
        mod = self.decide_module()
        self.assertFalse(hasattr(mod, "ESCALATION_EVIDENCE_MIN_WORDS"))
        subject = "Which registry token should the publish step use"
        n = lib.EVIDENCE_MIN_WORDS
        words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "omicron", "sigma", "tau"]
        at_min = " ".join(words[:n])
        self.assertIsNone(mod.escalation_error(lib, self.esc_namespace(at_min), subject))
        self.assertIn("--escalation-evidence", mod.escalation_error(lib, self.esc_namespace(" ".join(words[:n - 1])), subject))
        saved = lib.EVIDENCE_MIN_WORDS
        try:
            lib.EVIDENCE_MIN_WORDS = n + 4                                                   # the library's bound moves: decide.py follows
            err = mod.escalation_error(lib, self.esc_namespace(at_min), subject)
            self.assertIsNotNone(err)
            self.assertIn("at least %d words" % (n + 4), err)
        finally:
            lib.EVIDENCE_MIN_WORDS = saved


    # ---- T0 terms, record tier, one record one decision, lineage, docs -------------------------------
    def bound_record(self, rec_id, tier="T1", lineage_id=None):
        """a valid pipeline record of tier `tier` (T2: the three directions), candidates a and b, synthesis.chosen a."""
        dirs = ["general"] if tier == "T1" else ["feasibility", "reversibility-blast", "intent-scope"]
        rec = {"v": 1, "record_id": rec_id, "session_id": self.sid, "tier": tier,
               "scout": {"agent_id": "tkscout-" + rec_id,
                         "candidates": [{"id": "a", "summary": "small limit", "reversibility": "R0"},
                                        {"id": "b", "summary": "large limit", "reversibility": "R0"}]},
               "reviews": [{"agent_id": "tkrev%d-%s" % (i, rec_id), "direction": dr, "risk": "low", "evidence_for": ["the change is local"],
                            "evidence_against": [], "verdict": "support"} for i, dr in enumerate(dirs)],
               "synthesis": {"chosen": "a", "why_operable_now": "nothing else can supply it", "overturn_evidence": ["a file holds it"],
                             "cheapest_next_check": "search the checkout"},
               "safe_fallback": "revert the change"}
        write_runs(self.root, rec)
        if lineage_id is not None:
            rec["lineage_id"] = lineage_id
        os.makedirs(os.path.join(self.root, "records"), exist_ok=True)
        with open(os.path.join(self.root, "records", "%s__%s.json" % (lineage_id or "nolineage", rec_id)), "w", encoding="utf-8") as fh:
            json.dump(rec, fh)
        return rec_id

    def bound_args(self, dec_id, tier, ref, *extra):
        a = ["--id", dec_id, "--tier", tier, "--pipeline-ref", ref]
        if tier == "T2":
            a += ["--blast", "B3"]
        return self._t0(*(a + list(extra)))

    def test_rec_t0_terms(self):
        """rec_t0_terms: a T0 whose chosen alternative names an R2/B3 term is refused; without the term it is accepted; T1 may name it."""
        push = ["record", "--id", "d-fix-a", "--subject", "Choice of the retry limit for the cache fill",
                "--alt", "a:git push origin main:R0", "--alt", "b:large limit:R0", "--chosen", "a", "--tier", "T0",
                "--reason", "smallest change, reverted by one commit", "--revisit-trigger", "a caller outside the module fails to build", "--session", self.sid]
        rc, _o, err = self.run_cli(*push)
        self.assertEqual(rc, 2, err)
        self.assertIn("'push'", err)
        self.assertTrue(self.no_ledger())
        rc, _o, err = self.run_cli(*[x.replace("git push origin main", "git sync origin main") for x in push])
        self.assertEqual(rc, 0, err)
        ref = self.bound_record("pr-rec-terms")
        rc, _o, err = self.run_cli(*[x.replace("T0", "T1") for x in push], "--pipeline-ref", ref, "--id", "d-fix-t1")
        self.assertEqual(rc, 0, err)

    def test_rec_tier_bind(self):
        """rec_tier_bind: a T2 decision citing a T1 record is refused; a T1 decision citing a T2 record is accepted."""
        t1 = self.bound_record("pr-rec-one", "T1")
        rc, _o, err = self.run_cli(*self.bound_args("d-fix-a", "T2", t1))
        self.assertEqual(rc, 2, err)
        self.assertIn("T1 record", err)
        self.assertIn("T2", err)
        self.assertTrue(self.no_ledger())
        t2 = self.bound_record("pr-rec-two", "T2")
        rc, _o, err = self.run_cli(*self.bound_args("d-fix-b", "T1", t2))
        self.assertEqual(rc, 0, err)

    def test_rec_reuse(self):
        """rec_reuse: a second decision citing a record that already backs a standing decision is refused; after --supersedes it is accepted."""
        ref = self.bound_record("pr-rec-reuse")
        rc, _o, err = self.run_cli(*self.bound_args("d-fix-a", "T1", ref))
        self.assertEqual(rc, 0, err)
        rc, _o, err = self.run_cli(*self.bound_args("d-fix-b", "T1", ref))
        self.assertEqual(rc, 2, err)
        self.assertIn("pipeline-record-reused: record pr-rec-reuse already backs decision d-fix-a", err)
        rc, _o, err = self.run_cli(*self.bound_args("d-fix-b", "T1", ref, "--supersedes", "d-fix-a"))
        self.assertEqual(rc, 0, err)

    def test_rec_lineage(self):
        """rec_lineage: a record with another decision's ld- lineage_id is refused; lq- and no lineage are accepted."""
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        import _option_pipeline as lib
        other = lib.decision_lineage("Which registry token should the publish step use")
        ref = self.bound_record("pr-rec-ld", lineage_id=other)
        rc, _o, err = self.run_cli(*self.bound_args("d-fix-a", "T1", ref))
        self.assertEqual(rc, 2, err)
        self.assertIn(other, err)
        for rid, lin in (("pr-rec-lq", "lq-0123456789abcdef"), ("pr-rec-nolin", None)):
            ref = self.bound_record(rid, lineage_id=lin)
            rc, _o, err = self.run_cli(*self.bound_args("d-fix-" + rid[-2:], "T1", ref))
            self.assertEqual(rc, 0, err)

    def test_rec_docs(self):
        """rec_docs: the T2 row states the enforced rule (no `advisory`) and the headless self-approval sentence is present."""
        with open(os.path.join(REPO_ROOT, ".claude", "commands", "laiath", "option-pipeline.md"), encoding="utf-8") as fh:
            text = fh.read()
        t2_row = next(l for l in text.splitlines() if l.startswith("| T2 |"))
        self.assertNotIn("advisory", t2_row)
        self.assertIn("refuses T0", t2_row)
        self.assertIn("an escalated authorization record is not a user question", text)


if __name__ == "__main__":
    unittest.main()
