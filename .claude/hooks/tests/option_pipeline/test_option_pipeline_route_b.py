#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Offline unit tests for two run-2 route-B rows of the option-pipeline playbook.

OPT-M99b: a corrupt `events.jsonl` is counted in `events_invalid`, valid rows are not.
OPT-M72c: the protected-path gate allows a plain read of owned state and an interpreter that names it, and denies an explicit write naming it.

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_route_b.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_option_pipeline_route_b.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import HOOKS_DIR, REPO_ROOT, load  # noqa: E402

AUDIT = load("option_pipeline_audit_rb", os.path.join(REPO_ROOT, ".laiath", "scripts", "option_pipeline_audit.py"))
AUDIT.load_lib(HOOKS_DIR)
GATE = os.path.join(HOOKS_DIR, "protected-path-gate.py")
OPT = ".laiath/.option-pipeline"


def gate(cmd):
    env = dict(os.environ, CLAUDE_PROJECT_DIR="/work/laiath")
    env.pop("LAIATH_HEADLESS_GOAL", None)
    payload = {"tool_name": "Bash", "agent_type": "implement", "tool_input": {"command": cmd}}
    r = subprocess.run([sys.executable, GATE], input=json.dumps(payload).encode(), env=env,
                       capture_output=True, timeout=9)
    assert r.returncode == 0, r.stderr
    out = r.stdout.decode().strip()
    return (json.loads(out) if out else {}).get("hookSpecificOutput", {})


class RouteB(unittest.TestCase):
    def test_opt_m99b_corrupt_events_are_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "proj", ".laiath", ".option-pipeline")
            os.makedirs(os.path.join(root, "gate"))
            os.makedirs(os.path.join(root, "records"))
            with open(os.path.join(root, "events.jsonl"), "w") as fh:
                fh.write("not json\n{\"v\": 1}\n\x00\x01\n")
            pr = AUDIT.Problems()
            res = AUDIT.audit_project(os.path.join(tmp, "proj"), os.path.join(tmp, "none"),
                                      {"now": time.time(), "overdue_days": 14, "base": None}, pr)
        # the unparseable lines are skipped by the reader; the parsed-but-invalid row is the one counted
        self.assertEqual(res["events_invalid"], 1)
        self.assertTrue(list(pr))

    def test_opt_m72c_read_allowed_audit_write_denied(self):
        self.assertNotEqual(gate("cat " + OPT + "/ledger.jsonl").get("permissionDecision"), "deny")
        # narrowed: an interpreter that names the state is not judged (allow by default); an explicit write naming it is denied
        self.assertNotEqual(gate("python3 .laiath/scripts/option_pipeline_audit.py --json " + OPT + "/ledger.jsonl").get("permissionDecision"), "deny")
        self.assertEqual(gate("echo x > " + OPT + "/ledger.jsonl").get("permissionDecision"), "deny")


DECIDE = os.path.join(REPO_ROOT, ".laiath", "scripts", "decide.py")
LIB = load("option_pipeline_lib_rb", os.path.join(HOOKS_DIR, "_option_pipeline.py"))
SID = "11111111-2222-3333-4444-555555555555"


class DecideP2(unittest.TestCase):
    """P2: decide.py tier floor, receipt, session discovery, lineage_id; shell cd; audit flags."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, ".option-pipeline")
        os.makedirs(os.path.join(self.root, "gate"))
        self.addCleanup(self.tmp.cleanup)

    def run_decide(self, *extra, env=None, session=SID, cwd=None):
        e = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_SESSION_ID", "SESSION_ID", "LAIATH_SESSION_ID", "CLAUDE_CODE_SESSION_ID")}
        e.update(env or {})
        cmd = [sys.executable, DECIDE, "--root", self.root, "--hooks-dir", HOOKS_DIR, "record", "--id", "d-p2-case",
               "--subject", "Choice of the retry limit for the cache fill", "--alt", "a:small limit:R0", "--alt", "b:large limit:R0",
               "--chosen", "a", "--tier", "T0", "--reason", "smallest change", "--revisit-trigger", "a caller outside the module fails to build"] + list(extra)
        if session:
            cmd += ["--session", session]
        r = subprocess.run(cmd, env=e, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return r.returncode, r.stdout, r.stderr

    def events(self):
        path = os.path.join(self.root, "events.jsonl")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as fh:
            return [json.loads(x) for x in fh if x.strip()]

    def ledger(self):
        path = os.path.join(self.root, "ledger.jsonl")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as fh:
            return [json.loads(x) for x in fh if x.strip()]

    # OPT-I02e / H11: T0 for a harness-gate edit is refused with the gate-file rule in the text
    def test_t0_for_a_harness_gate_edit_is_refused_naming_the_gate_file_rule(self):
        r = subprocess.run(
            [sys.executable, DECIDE, "--root", self.root, "--hooks-dir", HOOKS_DIR, "record", "--id", "d-gate-edit",
             "--subject", "Change the conduct text of the option pipeline hook", "--alt",
             "edit:edit .claude/hooks/_option_pipeline_conduct.json in place:R0", "--alt", "keep:leave the text as it is:R0",
             "--chosen", "edit", "--tier", "T0", "--reason", "one file", "--revisit-trigger", "a hook fails to load", "--session", SID],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("harness gate file", r.stderr)
        self.assertIn("gate-file rule", r.stderr)
        self.assertIn(".claude/hooks/", r.stderr)
        self.assertEqual(self.ledger(), [])

    def test_t0_with_b3_is_refused_and_a_plain_t0_is_recorded(self):
        rc, _o, err = self.run_decide("--blast", "B3")
        self.assertEqual(rc, 2)
        self.assertIn("below the T2 floor", err)
        rc, _o, err = self.run_decide()
        self.assertEqual(rc, 0, err)

    def test_gate_file_hits_reads_the_conduct_list(self):
        self.assertEqual(LIB.gate_file_hits("patch .Claude/Settings.json now"), [".claude/settings"])
        self.assertEqual(LIB.gate_file_hits("rename a helper in kvstore/store.py"), [])

    # DEF-R3A-8: a rejected call that carries --read still leaves the receipt
    def test_rejected_call_with_read_leaves_the_conduct_read_receipt(self):
        with open(os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json"), encoding="utf-8") as fh:
            v = json.load(fh)["conduct_version"]
        rc, _o, _e = self.run_decide("--read", "v%d" % v, "--revisit-trigger", "short")
        self.assertEqual(rc, 2)
        self.assertEqual(self.ledger(), [])
        self.assertEqual([e["outcome"] for e in self.events()], ["conduct-read:v%d" % v])
        rc, _o, _e = self.run_decide("--read", "v%d" % v, "--revisit-trigger", "a caller fails to build")
        self.assertEqual(rc, 0)
        self.assertEqual([e.get("outcome") for e in self.events()].count("conduct-read:v%d" % v), 2)

    def test_wrong_read_version_leaves_no_receipt(self):
        rc, _o, _e = self.run_decide("--read", "v999")
        self.assertEqual(rc, 1)
        self.assertEqual(self.events(), [])

    # DEF-R3A-6: --session omitted
    def test_session_comes_from_the_environment_never_from_the_newest_gate_file(self):
        stale = "99999999-8888-7777-6666-555555555555"
        with open(os.path.join(self.root, "gate", stale + ".json"), "w") as fh:
            fh.write("{}")
        rc, _o, err = self.run_decide(session=None)
        self.assertEqual(rc, 1)
        self.assertIn("no session id", err)
        self.assertEqual(self.ledger(), [])
        rc, _o, err = self.run_decide(session=None, env={"CLAUDE_CODE_SESSION_ID": SID})
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.ledger()[0]["session_id"], SID)
        self.assertFalse(os.path.exists(os.path.join(self.root, "gate", stale + ".lock")))

    def test_two_different_session_ids_in_the_environment_are_ambiguous(self):
        rc, _o, err = self.run_decide(session=None, env={"CLAUDE_CODE_SESSION_ID": SID, "CLAUDE_SESSION_ID": "99999999-8888-7777-6666-555555555555"})
        self.assertEqual(rc, 1)
        self.assertIn("different sessions", err)
        self.assertEqual(self.ledger(), [])

    # G08 / G09
    def test_the_decision_carries_lineage_id_equal_to_the_ledger_lineage(self):
        rc, _o, err = self.run_decide()
        self.assertEqual(rc, 0, err)
        row = self.ledger()[0]
        self.assertRegex(row["decision"]["lineage_id"], r"^ld-[0-9a-f]{16}$")
        self.assertEqual(row["decision"]["lineage_id"], row["lineage"])
        self.assertEqual(LIB.check_decision(row["decision"]), ([], []))

    # STRAY: with CLAUDE_PROJECT_DIR set and a task cwd, nothing is created in the cwd
    def test_stray_pipeline_root_is_not_made_in_the_cwd(self):
        import shutil
        chk = os.path.join(self.tmp.name, "checkout")
        os.makedirs(os.path.join(chk, ".laiath", "scripts"))
        cwd = os.path.join(self.tmp.name, "tasks", "t1")
        os.makedirs(cwd)
        e = dict(os.environ, CLAUDE_PROJECT_DIR=chk)
        r = subprocess.run([sys.executable, DECIDE, "--hooks-dir", HOOKS_DIR, "record", "--id", "d-stray-case",
                            "--subject", "Choice of the retry limit for the cache fill", "--alt", "a:small limit:R0",
                            "--alt", "b:large limit:R0", "--chosen", "a", "--tier", "T0", "--reason", "one commit",
                            "--revisit-trigger", "a caller fails to build", "--session", SID],
                           cwd=cwd, env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(os.listdir(cwd), [])
        self.assertTrue(os.path.exists(os.path.join(chk, ".laiath", ".option-pipeline", "ledger.jsonl")))

    # DEF-OPT-08
    def test_no_file_after_an_unknown_cd(self):
        base = "/work/proj"
        for cmd in ("cd $X && echo a > f.txt", "cd ~/x && echo a > f.txt", "cd - && echo a > f.txt", "cd && echo a > f.txt",
                    "cd \"$(git rev-parse --show-toplevel)\" && echo a > f.txt", "popd; echo a > f.txt",
                    "cd $X && python3 -c \"open('g.txt','w').write('x')\""):
            self.assertEqual(LIB.bash_command_files(cmd, base, base), [], cmd)
        self.assertEqual(LIB.bash_command_files("cd $X && echo a > " + base + "/f.txt", base, base), ["f.txt"])
        self.assertEqual(LIB.bash_command_files("cd $X; cd " + base + "/sub && echo a > f.txt", base, base), ["sub/f.txt"])
        self.assertEqual(LIB.bash_command_files("cd sub && echo a > f.txt", base, base), ["sub/f.txt"])

    # OPT-G22 / G45: audit flags
    def test_audit_flags_over_tier_and_open_check(self):
        sr = {"headless": False, "s6_count": 0, "state": {"status": "ok"}, "decisions": {"unrecorded_estimate": 0, "effective_ledger": 0},
              "tier_counts": {"session_bash": {"under": 0}, "window": {"under": 0}, "bash_only_under_session": 0, "block_bash": {"over": 2}},
              "revisit": {"overdue": [], "open_checks": [{"id": "d-x"}]}, "pipeline_refs": {"unresolved": []}, "conduct_receipt": True,
              "caps_violations": [], "s6_vs_ledger": "match", "ledger_without_event": [], "ledger_rows": 0, "conduct_events": 1,
              "ephemeral_session": False,
              "auq_join": {"cited_without_escalate": [], "auq_subagent": 0, "subagent_auq_denies": 0, "escalate_without_auq": []}}
        flags = AUDIT._flags(sr, False, False)
        self.assertIn("over-tiered:2", flags)
        self.assertIn("open-checks:1", flags)


class P5Texts(unittest.TestCase):
    """P5: deny and conduct texts, command text, help strings (AUQ-1, M37a, G01/G02, G04, G63, G65, G66, G67)."""

    def read(self, *parts):
        with open(os.path.join(REPO_ROOT, *parts), encoding="utf-8") as fh:
            return fh.read()

    def test_auq_scope_deny_names_conditions_3_to_7_and_the_record_command(self):
        from _testkit_option_pipeline import LIB
        for why in ("recommended", "unescalated"):
            t = LIB.auq_scope_reason(why)
            self.assertIn("DC-STD-005 section 4 conditions 3 to 7", t)
            for term in ("binding conflict", "irreversible tie", "loop guard", "--escalate --user-only-reason"):
                self.assertIn(term, t)

    def test_headless_deny_text_says_no_one_can_answer(self):
        from _testkit_option_pipeline import LIB
        t = LIB.auq_reason("lq-0123456789abcdef", "T1", [], 1, 1)
        self.assertTrue(t.startswith("Option pipeline: denied (headless-no-answerer) — no one can answer this question; decide it yourself."))
        self.assertIn("not a configuration error", t)

    def test_conduct_text_carries_the_p5_rules(self):
        with open(os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json"), encoding="utf-8") as fh:
            c = json.load(fh)
        full = "\n".join(c["full"])
        self.assertIn("--check-status run-fail", full)
        # R1-op1-1, re-pinned for the scope-first gate (TX-1, W9-7) and R1-rework-24: no (Recommended) on an escalation question; a hook denies the rest
        # HOOK-CHANGE-TRIAGE hook-message-contract: _option_pipeline_conduct.json full item 8 dropped the R5 release clause and STOP_SESSION_CAP/chain_blocked;
        # failure was "assertIn of the old long item-8 tail (rule R5 ... STOP_SESSION_CAP ... chain_blocked)"; verdict: TEST-WRONG (the model is only told denied / blocked once; SID-009 restated-rule omission);
        # evidence: CLAUDE.md Questions step 11 keeps the full rule; test_option_pipeline_conduct_hook.py:67 same triage; action: test edited.
        self.assertIn("Such a question carries no (Recommended) option: it asks only for the value or the approval, and a hook denies the label on it (reason recommended-on-escalation). A hook denies every other question asked in a tool call, whatever its label; the Stop hook blocks every other question asked in prose once per question, so decide it and record it instead of asking.", full)   # R1-tx1-6, R2-tx1r2-3
        self.assertNotIn("on any other question it means you already decided", full)
        self.assertNotIn("Never label an option (Recommended) in a question to the user", full)
        self.assertIn("quote the user's words verbatim", full)
        self.assertGreaterEqual(c["conduct_version"], 7)

    def test_command_doc_names_check_status_and_new_scout(self):
        t = self.read(".claude", "commands", "laiath", "option-pipeline.md")
        self.assertIn("--check-status run-fail", t)
        self.assertIn("needs a new scout dispatch", t)

    def test_scout_and_reviewer_return_one_block_without_prose(self):
        for a in ("option-scout.md", "option-reviewer.md"):
            self.assertIn("no sentence before the opening fence", self.read(".claude", "agents", a))

    def test_decide_help_strings(self):
        r = subprocess.run([sys.executable, DECIDE, "record", "--help"], capture_output=True, timeout=20)
        out = " ".join(r.stdout.decode().split())
        self.assertIn("record_id (pr-...) of the pipeline record you wrote with the Write tool", out)
        self.assertIn("What is being decided, in one sentence", out)


if __name__ == "__main__":
    unittest.main()
