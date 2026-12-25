#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
P6 (OPT-G38, OPT-G39, OPT-G68): one test per audit flag or data key that the M rows say is test-covered, and the receipt route end to end.

  transcript-without-events, unrecorded-decisions, revisit-overdue, open-checks flag; `open_checks` and `events_invalid` data keys;
  `auq_consent_denials` count (session and metric); `decide.py record --read` followed by the audit on the same root (no hand-built event).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_option_pipeline_audit_flags.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
import json

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_option_pipeline_audit as T  # noqa: E402  (module import only: its TestCases are not re-collected here)
from _testkit_option_pipeline import HOOKS_DIR, REPO_ROOT  # noqa: E402

DECIDE = os.path.join(REPO_ROOT, ".laiath", "scripts", "decide.py")


class AuditFlags(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.p = T.Project(self._tmp.name)

    def test_transcript_without_events_flag(self):
        sid = "sess-noevents-01"
        T.write_jsonl(os.path.join(self.p.tdir, sid + ".jsonl"), [T.entry("user", "hello", 0, sid),
                      T.entry("assistant", [{"type": "text", "text": "hi"}], 1, sid)])
        s = T.session_of(self.p.audit(), sid)
        self.assertIn("transcript-without-events", s["flags"])

    def _two_records(self, sid, shared):
        r1 = T.valid_record("pr-first-record", sid)
        r2 = T.valid_record("pr-second-record", sid)
        if shared:                                   # the second record names the first record's scout run (a borrowed agent id)
            r2["scout"]["agent_id"] = r1["scout"]["agent_id"]
        for r in (r1, r2):
            with open(os.path.join(self.p.root, "records", "nolineage__%s.json" % r["record_id"]), "w") as fh:
                json.dump(r, fh)
            T.write_runs(self.p.root, r)
        self.p.event(sid, "S6", "allow", decision_records=0)

    def _main_rc(self):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            return T.AUDIT.main(["--project", self.p.proj, "--transcripts", self.p.tdir, "--now", str(T.NOW)])

    def test_borrowed_agent_id_flag_is_non_blocking(self):
        sid = "sess-borrow-0001"
        self._two_records(sid, shared=True)
        res = self.p.audit()
        s = T.session_of(res, sid)
        self.assertIn("borrowed-agent-id:1", s["flags"])
        self.assertEqual(s["borrowed_agent_ids"], [{"agent_id": "tkscout-pr-first-record", "records": ["pr-first-record", "pr-second-record"]}])
        self.assertEqual(self._main_rc(), 0)                                   # exit code unchanged when the flag fires

    def test_no_borrowed_agent_id_flag_for_clean_records(self):
        sid = "sess-own-00001"
        self._two_records(sid, shared=False)
        s = T.session_of(self.p.audit(), sid)
        self.assertEqual(s["borrowed_agent_ids"], [])
        self.assertFalse([f for f in s["flags"] if f.startswith("borrowed-agent-id")], s["flags"])
        self.assertEqual(self._main_rc(), 0)

    def test_unrecorded_decisions_flag(self):
        sid, _b = SyntheticMain(self).build()
        s = T.session_of(self.p.audit(), sid)
        self.assertGreater(s["decisions"]["unrecorded_estimate"], 0)
        self.assertTrue([f for f in s["flags"] if f.startswith("unrecorded-decisions:")], s["flags"])

    def test_revisit_overdue_flag_and_open_checks_key(self):
        sid = "sess-overdue-001"
        p = self.p
        p.ledger(sid, T.block("d-old-one", trigger="the cache grows past 1 GB"), ts=T.iso(-20 * 86400))
        p.event(sid, "S6", "allow", decision_records=1)
        s = T.session_of(p.audit(), sid)
        self.assertEqual([x["id"] for x in s["revisit"]["overdue"]], ["d-old-one"])
        self.assertIn("revisit-overdue:1", s["flags"])
        self.assertIsInstance(s["revisit"]["open_checks"], list)

    def test_open_checks_key_lists_a_decision_whose_check_never_ran_and_flags_it(self):
        sid = "sess-opencheck-01"
        p = self.p
        b = T.block("d-chk-one", tier="T1", ref="pr-chk-record")
        p.ledger(sid, b, ts=T.iso(-1))
        rec = T.valid_record("pr-chk-record", sid)
        with open(os.path.join(p.root, "records", "nolineage__pr-chk-record.json"), "w") as fh:
            json.dump(rec, fh)
        p.event(sid, "S6", "allow", decision_records=1)
        s = T.session_of(p.audit(), sid)
        self.assertEqual([x["id"] for x in s["revisit"]["open_checks"]], ["d-chk-one"])
        self.assertEqual(s["revisit"]["open_checks"][0]["cheapest_next_check"], "run the module tests")
        self.assertIn("open-checks:1", s["flags"])

    def test_events_invalid_counts_a_parsed_row_that_fails_the_event_schema(self):
        self.p.line("events.jsonl", {"v": 1})
        res = self.p.audit()
        self.assertEqual(res["events_invalid"], 1)

    def test_auq_consent_denials_counts_only_auq_deny_with_outcome_consent(self):
        sid = "sess-consent-001"
        p = self.p
        p.event(sid, "S1", "deny", outcome="consent")
        p.event(sid, "S1", "deny", outcome="consent")
        p.event(sid, "S1", "deny", outcome="other")                 # an AUQ deny of another outcome
        p.event(sid, "S5", "block", outcome="consent", key="k1")    # a Stop block, not an AUQ deny
        p.event(sid, "S6", "allow", decision_records=0)
        res = p.audit()
        self.assertEqual(T.session_of(res, sid)["m4"]["auq_consent_denials"], 2)
        self.assertEqual(res["metrics"]["M4"]["auq_consent_denials"], 2)


class SyntheticMain:
    """Reuse the main-session builder of the audit test without re-collecting its tests."""

    def __init__(self, case):
        self.t = T.SyntheticProject("build_main_session")
        self.t.p = case.p

    def build(self):
        return self.t.build_main_session()


class ReceiptRoute(unittest.TestCase):
    def test_decide_record_read_then_the_audit_on_the_same_root_has_a_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = T.Project(tmp)
            sid = "sess-receipt-001"
            with open(os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json"), encoding="utf-8") as fh:
                v = json.load(fh)["conduct_version"]

            def record(*extra):
                cmd = [sys.executable, DECIDE, "--root", p.root, "--hooks-dir", HOOKS_DIR, "record", "--id", "d-receipt-e2e",
                       "--subject", "Testing the conduct read receipt end to end", "--alt", "a:Option A:R0", "--alt", "b:Option B:R0",
                       "--chosen", "a", "--tier", "T0", "--reason", "Just a test", "--revisit-trigger", "a caller outside the module fails to build", "--session", sid] + list(extra)
                r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)

            record()
            s = T.session_of(p.audit(), sid)
            self.assertFalse(s["conduct_receipt"])
            self.assertIn("no-conduct-receipt", s["flags"])
            record("--read", "v%d" % v)
            s = T.session_of(p.audit(), sid)
            self.assertTrue(s["conduct_receipt"])
            self.assertNotIn("no-conduct-receipt", s["flags"])


class ReportGaps(unittest.TestCase):
    """OPT-G09, G42, M79c, T01: audit report fields and one flag added for the join, scope-log, stray-root and session-id gaps."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.p = T.Project(self._tmp.name)

    def test_auq_join_rows_show_the_ledger_and_the_auq_lineage_ids_g09(self):
        p = self.p
        sid = "sess-g09-join-001"
        b = T.block("d-esc-join")
        b["escalated_to_user"], b["user_only_reason"] = True, "credential"
        p.ledger(sid, b, lineage="ld-" + "c" * 16)
        q = {"questions": [{"header": "Key", "question": "d-esc-join: which credential?", "options": [{"label": "a"}, {"label": "b"}]}]}
        T.write_jsonl(os.path.join(p.tdir, sid + ".jsonl"), [T.entry("user", "go", 0, sid),
                      T.entry("assistant", [T.tool("AskUserQuestion", q, "q1")], 1, sid)])
        rows = T.session_of(p.audit(), sid)["auq_join"]["joined"]
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["id"], rows[0]["ledger_lineage"]), ("d-esc-join", "ld-" + "c" * 16))
        self.assertRegex(rows[0]["auq_lineages"][0], r"^lq-[0-9a-f]{16}$")

    def test_scope_decision_logs_are_counted_outside_the_ledger_g42(self):
        p = self.p
        d = os.path.join(p.proj, ".laiath", "tasks", "t1", "scope")
        os.makedirs(d)
        log = [{"rev": 1, "component": "C1", "from": "include", "to": "exclude", "by": "auto-decide", "reason": "r"},
               {"rev": 1, "component": "C2", "from": "include", "to": "exclude", "by": "user", "reason": "r"}]
        with open(os.path.join(d, "scope.json"), "w", encoding="utf-8") as fh:
            json.dump({"decision_log": log}, fh)
        self.assertEqual(p.audit()["scope_decision_logs"], {"files": 1, "entries": 2, "auto_decide": 1})

    def test_a_t1_or_t2_scope_entry_joins_its_pipeline_record_r1_rework_20(self):
        """R1-rework-20 (OT-12): main records a T1 or T2 decision_log entry at the scope hand-back with decide.py record --id
        <decision_id> --pipeline-ref <pr-id>; the audit joins the entry to that pipeline record by its decision_id and lists every
        other T1 or T2 entry with the reason it does not join. A T0 entry is not joined."""
        p = self.p
        sid = "sess-scope-join-01"
        d = os.path.join(p.proj, ".laiath", "tasks", "t9", "scope")
        os.makedirs(d)
        e = {"rev": 1, "from": "include", "to": "exclude", "by": "auto-decide", "reason": "r"}
        log = [dict(e, component="C1", tier="T1", decision_id="d-scope-c1"),
               dict(e, component="C2", tier="T2", decision_id="d-scope-c2"),
               dict(e, component="C3", tier="T0", decision_id="d-scope-c3"),
               dict(e, component="C4", tier="T1"),
               dict(e, component="C5", tier="T1", decision_id="d-scope-c5"),
               dict(e, component="C6", tier="T2", decision_id="d-scope-c6")]
        with open(os.path.join(d, "scope.json"), "w", encoding="utf-8") as fh:
            json.dump({"decision_log": log}, fh)
        p.ledger(sid, T.block("d-scope-c1", tier="T1", ref="pr-scope-c1"))
        p.ledger(sid, T.block("d-scope-c5", tier="T1", ref="pr-scope-gone"))
        p.ledger(sid, T.block("d-scope-c6", tier="T0", ref="pr-scope-c1"))      # a T0 row never joins, even with a reference
        with open(os.path.join(p.root, "records", "nolineage__pr-scope-c1.json"), "w", encoding="utf-8") as fh:
            json.dump(T.valid_record("pr-scope-c1", sid), fh)
        res = p.audit()
        j = res["scope_decision_join"]
        self.assertEqual(j["entries"], 5)
        self.assertEqual([(x["component"], x["decision_id"], x["pipeline_ref"]) for x in j["joined"]], [("C1", "d-scope-c1", "pr-scope-c1")])
        self.assertEqual(sorted((x["component"], x["reason"]) for x in j["unjoined"]),
                         [("C2", "no-ledger-row"), ("C4", "no-decision-id"), ("C5", "record-missing"), ("C6", "no-pipeline-ref")])
        self.assertEqual(res["scope_decision_logs"]["entries"], 6)             # the counts are unchanged by the join
        md = T.AUDIT.md_report([dict(res, run="synthetic")], {"now": T.NOW, "overdue_days": 14})
        self.assertIn("scope T1/T2 decision_log entries joined to a pipeline record: 1 of 5", md)

    def test_a_scope_entry_joins_a_record_of_a_stray_root_r1_rework_20(self):
        """R1-rework-20: the join reads the ledger rows and records of every audited state root, the stray ones included."""
        p = self.p
        sid = "sess-scope-join-02"
        d = os.path.join(p.proj, ".laiath", "tasks", "t8", "scope")
        os.makedirs(d)
        with open(os.path.join(d, "scope.json"), "w", encoding="utf-8") as fh:
            json.dump({"decision_log": [{"rev": 2, "component": "C7", "from": "include", "to": "exclude", "by": "auto-decide",
                                         "reason": "r", "tier": "T2", "decision_id": "d-stray-c7"}]}, fh)
        stray = os.path.join(p.proj, "task-11-09", ".laiath", ".option-pipeline")
        os.makedirs(os.path.join(stray, "records"))
        with open(os.path.join(stray, "ledger.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"v": 1, "ts": T.iso(0), "session_id": sid, "lineage": "ld-" + "e" * 16,
                                 "decision": T.block("d-stray-c7", tier="T2", ref="pr-stray-c7")}) + "\n")
        with open(os.path.join(stray, "records", "nolineage__pr-stray-c7.json"), "w", encoding="utf-8") as fh:
            json.dump(T.valid_record("pr-stray-c7", sid, tier="T2"), fh)
        j = p.audit()["scope_decision_join"]
        self.assertEqual(([x["component"] for x in j["joined"]], j["unjoined"]), (["C7"], []))

    def test_a_second_pipeline_root_outside_the_state_dir_is_audited_and_flagged_m79c(self):
        p = self.p
        stray = os.path.join(p.proj, "task-10-28", ".laiath", ".option-pipeline")
        os.makedirs(os.path.join(stray, "gate"))
        sid = "sess-m79c-stray-1"
        with open(os.path.join(stray, "ledger.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"v": 1, "ts": T.iso(0), "session_id": sid, "lineage": "ld-" + "d" * 16, "decision": T.block("d-m79c")}) + "\n")
        res = p.audit()
        self.assertIn(os.path.normpath(stray), res["stray_state_roots"])
        self.assertIn(os.path.normpath(stray), res["state_roots_audited"])
        self.assertIn("stray-root", T.session_of(res, sid)["flags"])

    def test_ledger_session_id_without_a_transcript_of_that_id_is_flagged_t01(self):
        p = self.p
        has, lacks = "sess-t01-has-tr-01", "sess-t01-lacks-tr-1"
        p.ledger(has, T.block("d-t01-a"))
        p.ledger(lacks, T.block("d-t01-b"))
        T.write_jsonl(os.path.join(p.tdir, has + ".jsonl"), [T.entry("user", "go", 0, has)])
        res = p.audit()
        self.assertIn("ledger-session-without-transcript", T.session_of(res, lacks)["flags"])
        self.assertNotIn("ledger-session-without-transcript", T.session_of(res, has)["flags"])

    def test_a_decision_declared_above_its_floor_is_flagged_over_tiered_g22(self):
        p = self.p
        sid = "sess-g22-overtier-1"
        p.ledger(sid, T.block("d-g22-a", tier="T2"))
        p.ledger(sid, T.block("d-g22-b", tier="T0"))
        s = T.session_of(p.audit(), sid)
        self.assertEqual(s["tier_counts"]["window"]["over"], 1, s["tier_counts"])
        self.assertIn("over-tiered:1", s["flags"])


class SupersedeDirection(unittest.TestCase):
    """OPT-M64e: `decide.py record --superseded-by X` retires the recorded decision and never retires its successor X."""

    def test_a_decision_recorded_as_superseded_leaves_its_successor_standing_m64e(self):
        import glob
        sys.path.insert(0, HOOKS_DIR)
        import _option_pipeline as lib  # noqa: E402
        with tempfile.TemporaryDirectory() as tmp:
            p = T.Project(tmp)
            sid = "sess-supersede-001"

            def record(did, *extra):
                cmd = [sys.executable, DECIDE, "--root", p.root, "--hooks-dir", HOOKS_DIR, "record", "--id", did,
                       "--subject", "Testing the supersede direction of the ledger", "--alt", "a:Option A:R0", "--alt", "b:Option B:R0",
                       "--chosen", "a", "--tier", "T0", "--reason", "Just a test", "--revisit-trigger", "a caller outside the module fails to build", "--session", sid] + list(extra)
                r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)

            record("d-successor-new")
            record("d-predecessor-old", "--superseded-by", "d-successor-new")
            path = glob.glob(os.path.join(p.root, "**", "ledger.jsonl"), recursive=True)[0]
            with open(path, encoding="utf-8") as fh:
                rows = [json.loads(x) for x in fh if x.strip()]
            ids = [r["decision"]["id"] for r in lib.effective_ledger(rows)]
            self.assertIn("d-successor-new", ids)
            self.assertNotIn("d-predecessor-old", ids)


if __name__ == "__main__":
    unittest.main()
