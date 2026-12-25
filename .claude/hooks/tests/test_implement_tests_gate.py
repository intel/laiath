#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for implement-tests-gate.py (V03 unit + V04 replay).

    python -m pytest .claude/hooks/tests/test_implement_tests_gate.py -q
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

os.environ.setdefault("LAIATH_HOOK_REPEAT_OFF", "1")  # run_tests.py sets it for every child; pin it so a direct pytest run gets the first-denial text

HERE = os.path.dirname(os.path.abspath(__file__))
HOOK = os.path.join(HERE, "..", "implement-tests-gate.py")
FIX = os.path.join(HERE, "fixtures", "newtest5")

TESTSET = """cases:
  - id: V01
    provenance: {pid: new/unit}
  - id: V02
    provenance: {pid: bfcl/simple}
  - id: V03
    wp: [WP3]
    provenance: {pid: new/unit}
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        d = os.path.join(self.root, ".laiath", "tasks", "t1")
        os.makedirs(d)
        with open(os.path.join(d, "validation-testset.yaml"), "w", encoding="utf-8") as f:
            f.write(TESTSET)

    def tearDown(self):
        self.tmp.cleanup()

    def transcript(self, prompt, raw=None, records=()):
        p = os.path.join(self.root, "tr.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            if raw is not None:
                f.write(raw)
            else:
                f.write(json.dumps({"type": "user", "message": {"content": prompt}}) + "\n")
                for r in records:
                    f.write(json.dumps(r) + "\n")
        return p

    def run_hook(self, prompt, msg, agent="implement", active=False, raw=None,
                 agent_id=None, env_extra=None, records=()):
        payload = {
            "agent_type": agent, "stop_hook_active": active,
            "agent_transcript_path": self.transcript(prompt, raw, records),
            "last_assistant_message": msg,
        }
        if agent_id:
            payload["agent_id"] = agent_id
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, **(env_extra or {}))
        r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), text=True,
                           capture_output=True, env=env)
        self.assertEqual(r.returncode, 0)
        return json.loads(r.stdout) if r.stdout.strip() else None


P = "Do X. Testset: /work/laiath/.laiath/tasks/t1/validation-testset.yaml. Cases V01."


def seed_pass(task_dir):
    import yaml
    with open(os.path.join(task_dir, "validation-testset.yaml"), encoding="utf-8") as f:
        ids = [c["id"] for c in yaml.safe_load(f)["cases"]]
    with open(os.path.join(task_dir, "validation-pending.jsonl"), "w", encoding="utf-8") as f:
        for i in ids:
            f.write(json.dumps({"case": i, "outcome": "PASS", "timestamp": "2026-09-30T10:05:00+00:00"}) + "\n")


class TestGate(Base):
    def setUp(self):
        super().setUp()
        seed_pass(os.path.join(self.root, ".laiath", "tasks", "t1"))

    def test_block_no_pass(self):
        out = self.run_hook(P, "done, V01 written")
        self.assertEqual(out["decision"], "block")
        self.assertIn("V01", out["reason"])
        # full row-format instructions are in `reason`; there is no systemMessage companion
        self.assertIn("### WP tests", out["reason"])
        # HOOK-CHANGE-TRIAGE: was assertNotIn/assertLess on out[systemMessage]; verdict: TEST-WRONG: pinned a user-only systemMessage no standard requires; the hook prints no systemMessage now.
        self.assertNotIn("systemMessage", out)

    def test_allow_pass(self):
        self.assertIsNone(self.run_hook(P, "| V01 | a::b | cmd | PASS |"))

    def test_gpu_deferred(self):
        p2 = P + " V02."
        self.assertIsNone(self.run_hook(p2, "| V01 | a | c | PASS |\n| V02 | a | c | GPU-DEFERRED |"))
        out = self.run_hook(P, "| V01 | a | c | GPU-DEFERRED |")
        self.assertEqual(out["decision"], "block")

    def test_not_mine(self):
        self.assertIsNone(self.run_hook(P, "| V01 | - | - | NOT-MINE: other WP |"))

    def test_stop_hook_active(self):
        self.assertIsNone(self.run_hook(P, "nothing", active=True))

    def test_no_testset_path(self):
        self.assertIsNone(self.run_hook("Do X. Cases V01.", "nothing"))

    def test_non_implement(self):
        self.assertIsNone(self.run_hook(P, "nothing", agent="check"))

    def test_wp_tag_required(self):
        prompt = "Implement brief .laiath/tasks/t1/wp/WP3.md. Testset .laiath/tasks/t1/validation-testset.yaml"
        out = self.run_hook(prompt, "done")
        self.assertIn("V03", out["reason"])
        self.assertIsNone(self.run_hook(prompt, "| V03 | a | c | PASS |"))

    def test_prose_wp_mention_not_required(self):
        prompt = ("Implement WP3 brief wp/WP3.md. Unlike WP1/WP4 (not yours). "
                  "Testset .laiath/tasks/t1/validation-testset.yaml")
        out = self.run_hook(prompt, "| V03 | a | c | PASS |")
        self.assertIsNone(out)
        prompt = "Note WP3 exists, WP1/WP4 too. Testset .laiath/tasks/t1/validation-testset.yaml"
        self.assertIsNone(self.run_hook(prompt, "done"))

    def test_handback_source_case_table(self):
        rec = {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "SubagentHandback",
             "input": {"message": "| V01 | a::b | cmd | PASS |"}}]}}
        self.assertIsNone(self.run_hook(P, "", records=[rec]))

    def test_wp_v_brief_path(self):
        ts = os.path.join(self.root, ".laiath", "tasks", "t1", "validation-testset.yaml")
        with open(ts, "a", encoding="utf-8") as f:
            f.write("  - id: V09\n    wp: [WP-V]\n    provenance: {pid: new/unit}\n")
        seed_pass(os.path.dirname(ts))
        prompt = "Read .laiath/tasks/t1/wp/WP-V.md. Testset .laiath/tasks/t1/validation-testset.yaml"
        out = self.run_hook(prompt, "done")
        self.assertIn("V09", out["reason"])
        self.assertNotIn("V03", out["reason"])
        self.assertIsNone(self.run_hook(prompt, "| V09 | a | c | PASS |"))

    def test_list_content_blocks(self):
        prompt = [{"type": "text", "text": P}]
        self.assertEqual(self.run_hook(prompt, "x")["decision"], "block")

    def test_malformed_transcript(self):
        self.assertIsNone(self.run_hook(P, "x", raw="not json\n{{{"))


BRIEF = ".laiath/tasks/t1/wp/WP3.md"
CP = ("Do X.\nWP-BRIEF: /work/laiath/" + BRIEF +
      "\nTestset: .laiath/tasks/t1/validation-testset.yaml")


def tool_records(n, dup=False):
    ids = [f"toolu_{i}" for i in range(n)]
    if dup:
        ids.append(ids[0])
    return [{"type": "assistant", "message": {"content": [
        {"type": "text", "text": "hi"}, {"type": "tool_use", "id": i, "name": "Bash", "input": {}}]}}
        for i in ids]


class TestCalls(Base):
    def setUp(self):
        super().setUp()
        self.ledger = os.path.join(self.root, "subtasks.json")
        self.env = {"LAIATH_SUBTASKS_FILE": self.ledger}

    def write_ledger(self, raw=None):
        data = {"schema": "v1", "scope": "t1", "next_id": 2, "items": {
            "t1": {"id": "t1", "status": "pending", "brief": BRIEF}}}
        with open(self.ledger, "w", encoding="utf-8") as f:
            f.write(raw if raw is not None else json.dumps(data))

    def item(self):
        with open(self.ledger, encoding="utf-8") as f:
            return json.load(f)["items"]["t1"]

    def stop(self, aid, n, prompt=CP, msg="| V03 | a | c | PASS |", **kw):
        return self.run_hook(prompt, msg, agent_id=aid, env_extra=self.env,
                             records=tool_records(n, **kw.pop("rec", {})), **kw)

    def test_calls_recorded_for_registered_brief(self):
        self.write_ledger()
        self.run_hook(CP, "| V03 | a | c | PASS |", agent_id="a1", env_extra=self.env,
                      records=tool_records(6, dup=True))
        it = self.item()
        self.assertEqual(it["actual_calls"], 6)
        self.assertEqual(it["agent_calls"], {"a1": 6})

    def test_calls_recorded_even_when_stop_hook_active(self):
        self.write_ledger()
        self.stop("a1", 6, active=True)
        self.assertEqual(self.item()["actual_calls"], 6)
        self.stop("a1", 9)
        self.assertEqual(self.item()["actual_calls"], 9)

    def test_calls_two_agents_sum(self):
        self.write_ledger()
        self.stop("a1", 6)
        self.stop("a2", 4)
        self.assertEqual(self.item()["actual_calls"], 10)

    def test_calls_noop_without_ledger_or_brief(self):
        self.stop("a1", 3)
        self.assertFalse(os.path.exists(self.ledger))
        self.write_ledger()
        two = CP + "\nWP-BRIEF: .laiath/tasks/t1/wp/WP4.md"
        self.stop("a1", 3, prompt=two)
        self.assertNotIn("actual_calls", self.item())

    def test_calls_ledger_corrupt_gating_still_runs(self):
        self.write_ledger(raw="{bad json")
        fix = CP.replace("wp/WP3.md", "wp/FIX3.md")
        out = self.run_hook(fix + " V01.", "nothing", agent_id="a1", env_extra=self.env,
                            records=tool_records(3))
        self.assertIsNone(out)  # a prompt skips the case accounting

    def test_calls_fix_brief_maps_wp_cases(self):
        ts = os.path.join(self.root, ".laiath", "tasks", "t1", "validation-testset.yaml")
        with open(ts, "a", encoding="utf-8") as f:
            f.write("  - id: V07\n    wp: [FIX1]\n    provenance: {pid: new/unit}\n")
        prompt = ("WP-BRIEF: .laiath/tasks/t1/wp/FIX1.md\n"
                  "Testset .laiath/tasks/t1/validation-testset.yaml")
        self.write_ledger()
        with open(self.ledger, encoding="utf-8") as f:
            d = json.load(f)
        d["items"]["t1"]["brief"] = ".laiath/tasks/t1/wp/FIX1.md"
        with open(self.ledger, "w", encoding="utf-8") as f:
            json.dump(d, f)
        out = self.run_hook(prompt, "done", agent_id="a1", env_extra=self.env, records=tool_records(4))
        self.assertIsNone(out)  # no case block
        self.assertEqual(self.item()["actual_calls"], 4)


ULT_BRIEF = (
    "# WP9\n\n## Goal\nx\n\n## ULT\n\n| U | req | design | command |\n|---|---|---|---|\n"
    "| U1 | r | d | `python -m pytest a.py -q` |\n"
    "| U2 | r | d | `python b.py` |\n"
    "| U3 | r | d | `grep \\| foo` |\n\n## Acceptance\n| U9 | x | y | `never` |\n")
LEGACY_BRIEF = "# WP3\n\n## Goal\nx\n\n## Facts (level 2)\nstuff\n"
UBRIEF = ".laiath/tasks/t1/wp/WP9.md"
FIXB = ".laiath/tasks/t1/wp/FIX9.md"
UP = ("Do X.\nWP-BRIEF: " + UBRIEF + "\nTestset: .laiath/tasks/t1/validation-testset.yaml")


def bash(cmd):
    return {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "b" + str(abs(hash(cmd))), "name": "Bash", "input": {"command": cmd}}]}}


def edit_rec(name, path):
    return {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "e1", "name": name, "input": {"file_path": path}}]}}


class TestUlt(Base):
    def write_brief(self, rel, text):
        p = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)

    def setUp(self):
        super().setUp()
        self.write_brief(UBRIEF, ULT_BRIEF)

    ALL = "| U1 | a | c | PASS |\n| U2 | a | c | PASS |\n| U3 | a | c | PASS |"
    RUNS = [bash("python -m pytest a.py -q -rA -p no:cacheprovider | tail -3"),
            bash("cd x &&  python   b.py"), bash("grep | foo f")]

    def test_wp_brief_report_without_ult_rows_not_blocked(self):
        self.assertIsNone(self.run_hook(UP, "done"))
        # all rows with Bash evidence (extra flags, trailing pipe, collapsed whitespace, escaped-pipe span)
        self.assertIsNone(self.run_hook(UP, self.ALL, records=self.RUNS))
        # NOT-MINE needs no Bash evidence
        self.assertIsNone(self.run_hook(UP, "| U1 | a | c | NOT-MINE: x |"))

    def test_ult_table_fail_row_with_pass_text_not_blocked(self):
        # A row marked FAIL that mentions passed tests internally must not be treated as a PASS claim
        report = "| U1 | a | c | PASS |\n| U2 | a | c | FAIL: 3 passed, 1 failed |\n| U3 | a | c | PASS |"
        self.assertIsNone(self.run_hook(UP, report, records=[self.RUNS[0], self.RUNS[2]]))

    def test_ult_table_pass_cell_with_zero_failed_text_is_a_pass_claim(self):
        # The archived U4 hand-back: the result cell leads with PASS and its body says `0 failed`.
        # The verdict is the leading word, so the row claims PASS and, with no matching Bash call, blocks.
        row = "| U1 | a | c | PASS. Exit 0 ... test result: ok. 4 passed; 0 failed; 0 ignored |"
        out = self.run_hook(UP, row)
        self.assertEqual(out["decision"], "block")
        self.assertIn("ULT rows unaccounted for: U1 ", out["reason"])
        self.assertIsNone(self.run_hook(UP, row, records=[self.RUNS[0]]))

    def test_ult_table_fail_cell_with_pass_text_is_no_pass_claim(self):
        # A result cell that leads with FAIL is no PASS claim even when its body holds the word PASS.
        for cell in ("FAIL (3 PASS; 1 failed), NOT-MINE", "FAIL, 3 PASS; 1 failed", "FAILED: 3 PASS"):
            with self.subTest(cell=cell):
                self.assertIsNone(self.run_hook(UP, "| U1 | a | c | " + cell + " |"))

    def test_ult_table_bold_pass_cell_is_a_pass_claim(self):
        for cell in ("**PASS**", "`PASS`", "pass", "PASSED"):
            with self.subTest(cell=cell):
                out = self.run_hook(UP, "| U1 | a | c | " + cell + " |")
                self.assertEqual(out["decision"], "block")
                self.assertIn("ULT rows unaccounted for: U1 ", out["reason"])

    def test_ult_plain_line_verdict_is_the_first_verdict_word(self):
        out = self.run_hook(UP, "U1 PASS. 4 passed; 0 failed")
        self.assertEqual(out["decision"], "block")
        self.assertIsNone(self.run_hook(UP, "U1 FAIL (3 PASS; 1 failed)"))

    def test_ult_prose_line_verdict_must_follow_the_id(self):
        # A description that names the ids and later holds the word PASS as a test scenario ("PASS then allow") is no PASS claim
        desc = "Added class `TestPendingBound` with 6 tests (U1/U2): PENDING denied past C10, C8 valve, PASS then allow, mixed."
        self.assertIsNone(self.run_hook(UP, desc))
        # the claim forms stay claims: a verdict directly after the id, a connector run or a command span
        for claim in ("U1 PASS", "U1: PASS (6/6)", "U1 and U2 PASS", "U1/U2 `python3 x.py` PASSED"):
            out = self.run_hook(UP, claim)
            self.assertEqual(out["decision"], "block", claim)
            self.assertIn("ULT rows unaccounted for: U1", out["reason"], claim)

    def test_ult_pass_claim_without_bash_blocked(self):
        out = self.run_hook(UP, "| U1 | a | c | PASS |")
        self.assertEqual(out["decision"], "block")
        self.assertIn("ULT rows unaccounted for: U1 ", out["reason"])
        self.assertNotIn("U9", out["reason"])
        out = self.run_hook(UP, self.ALL, records=[self.RUNS[0], self.RUNS[2]])
        self.assertEqual(out["decision"], "block")
        self.assertIn("ULT rows unaccounted for: U2 ", out["reason"])
        self.assertIsNone(self.run_hook(UP, "| U1 | a | c | PASS |", records=[self.RUNS[0]]))

    def test_loop_row_hyphen_key(self):
        # a loop row `FIX2-U2` is a different key from stage row U2 (word match excludes a `-` prefix)
        runs = [self.RUNS[0], self.RUNS[2]]  # U2's command is never run
        self.assertIsNone(self.run_hook(UP, "| FIX2-U2 | a | c | PASS |", records=runs))
        out = self.run_hook(UP, "| U2 | a | c | PASS |", records=runs)
        self.assertEqual(out["decision"], "block")
        self.assertIn("ULT rows unaccounted for: U2 ", out["reason"])

    def test_fix_brief_with_ult_denies_run(self):
        self.write_brief(FIXB, ULT_BRIEF)
        pr = "Do X.\nWP-BRIEF: " + FIXB + "\n"
        out = TestRunDeny.run_pre(self, "python .laiath/scripts/validation_status.py run .laiath/tasks/t1 V01",
                                  prompt=pr)
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertIn("FIX-READY", out["hookSpecificOutput"]["permissionDecisionReason"])

    def test_fix_brief_without_ult_legacy_path(self):
        self.write_brief(FIXB, "# FIX9\n\n## Goal\nx\n")
        pr = "Do X.\nWP-BRIEF: " + FIXB + "\n"
        out = TestRunDeny.run_pre(self, "python .laiath/scripts/validation_status.py run .laiath/tasks/t1 V01",
                                  prompt=pr)
        self.assertIsNone(out)

    def test_fix_brief_edit_blocked(self):
        self.write_brief(FIXB, ULT_BRIEF)
        fp = "Do X.\nWP-BRIEF: " + FIXB + "\n"
        for tool in ("Write", "Edit"):
            out = self.run_hook(fp, "done", records=[edit_rec(tool, "/abs/" + FIXB)])
            self.assertEqual(out["decision"], "block")
            self.assertIn("never edits its brief: " + FIXB, out["reason"])

    def test_wp_brief_needs_no_case_record(self):
        ts = os.path.join(self.root, ".laiath", "tasks", "t1", "validation-testset.yaml")
        with open(ts, "a", encoding="utf-8") as f:
            f.write("  - id: V08\n    wp: [WP9]\n    provenance: {pid: new/unit}\n")
        self.assertIsNone(self.run_hook(UP, self.ALL, records=self.RUNS))

    def test_wp_brief_edit_blocks(self):
        for tool in ("Write", "Edit"):
            out = self.run_hook(UP, self.ALL, records=self.RUNS + [edit_rec(tool, "/abs/" + UBRIEF)])
            self.assertEqual(out["decision"], "block")
            self.assertIn("an implement never edits its brief: " + UBRIEF, out["reason"])
        # accepted risk: a Bash sed -i on the brief is not detected
        sed = bash("sed -i s/U1/U7/ " + UBRIEF)
        self.assertIsNone(self.run_hook(UP, self.ALL, records=self.RUNS + [sed]))

    def test_wp_brief_skips_case_accounting(self):
        self.write_brief(".laiath/tasks/t1/wp/WP3.md", LEGACY_BRIEF)
        self.assertIsNone(self.run_hook(CP + " V03.", "| V03 | a | c | PASS |"))


class TestRunDeny(Base):
    BR = ".laiath/tasks/t1/wp/WP3.md"
    PR = "Do X.\nWP-BRIEF: " + BR + "\nTestset: .laiath/tasks/t1/validation-testset.yaml"
    VS = "python .laiath/scripts/validation_status.py "

    def brief(self, rel, text):
        p = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)

    def setUp(self):
        super().setUp()
        self.brief(self.BR, "# WP3\n\n## ULT\n\n| U | c |\n|---|---|\n| U1 | `x` |\n")

    def run_pre(self, command, agent="implement", agent_id="a1", prompt=None, layout="session",
                with_id=True, extra=None):
        prompt = self.PR if prompt is None else prompt
        rec = json.dumps({"type": "user", "message": {"content": prompt}}) + "\n"
        sess = os.path.join(self.root, "proj", "sess")
        name = "agent-" + agent_id + ".jsonl"
        payload = {"hook_event_name": "PreToolUse", "tool_name": "Bash",
                   "tool_input": {"command": command},
                   "transcript_path": os.path.join(self.root, "proj", "sess.jsonl")}
        if agent:
            payload["agent_type"] = agent
        if with_id:
            payload["agent_id"] = agent_id
        if layout == "session":
            tp = os.path.join(sess, "subagents", name)
        elif layout == "direct":
            tp = os.path.join(self.root, "proj", name)
            payload["transcript_path"] = tp
        elif layout == "agentpath":
            tp = os.path.join(self.root, "proj", "ap.jsonl")
            payload["agent_transcript_path"] = tp
        elif layout == "glob":
            tp = os.path.join(self.root, "proj", "other", "subagents", name)
        else:
            tp = None
        if tp:
            os.makedirs(os.path.dirname(tp), exist_ok=True)
            with open(tp, "w", encoding="utf-8") as f:
                f.write(rec)
        payload.update(extra or {})
        # run_tests.py sets LAIATH_HOOK_REPEAT_OFF=1; pin it so a direct pytest run also gets the first-denial text
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, LAIATH_HOOK_REPEAT_OFF="1")
        r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), text=True,
                           capture_output=True, env=env)
        self.assertEqual(r.returncode, 0)
        return json.loads(r.stdout) if r.stdout.strip() else None

    def denied(self, out):
        return bool(out) and (out.get("hookSpecificOutput") or {}).get("permissionDecision") == "deny"

    def test_run_denied_for_wp_brief_implement(self):
        T = ".laiath/tasks/t1"
        for cmd in (self.VS + "run " + T + " V01", self.VS + "run " + T + " --tier smoke",
                    self.VS + "run " + T + " --stale --target V01", self.VS + "run " + T + " --remaining",
                    self.VS + "run " + T + " V01 --at-base", self.VS + "append " + T,
                    self.VS + "promote " + T + " --target V01", self.VS + "build " + T,
                    self.VS + "integrity " + T + " --accept D1",
                    'python ".laiath/scripts/validation_status.py" run ' + T + " V01",
                    "cd x; " + self.VS + "run " + T + " V01"):
            out = self.run_pre(cmd)
            self.assertTrue(self.denied(out), cmd)
            why = out["hookSpecificOutput"]["permissionDecisionReason"]
            self.assertTrue(why.startswith("implement-tests-gate: denied (run-denied)"))
            for frag in ("runs no validation_status.py write subcommand",
                         "recorded case runs go through main's runner",
                         "`FIX-READY: <ids>`"):
                self.assertIn(frag, why)

    def test_run_allowed_outside_wp_brief(self):
        T = ".laiath/tasks/t1"
        RUN = self.VS + "run " + T + " V01"
        self.brief(".laiath/tasks/t1/wp/FIX1.md", "# FIX1\n\n## Goal\nx\n")
        self.brief(".laiath/tasks/t1/wp/WP4.md", "# WP4\n\nFacts only.\n")
        fx = "Do X.\nWP-BRIEF: .laiath/tasks/t1/wp/FIX1.md\n"
        cases = [
            ("fix brief without ULT", RUN, {"prompt": fx}),
            ("no brief line", RUN, {"prompt": "Do X.\n"}),
            ("no ult heading", RUN, {"prompt": "Do X.\nWP-BRIEF: .laiath/tasks/t1/wp/WP4.md\n"}),
            ("lint", self.VS + "lint " + T, {}),
            ("impact", self.VS + "impact " + T + " --target V01", {}),
            ("summary", self.VS + "summary " + T, {}),
            ("redteam", self.VS + "redteam " + T, {}),
            ("integrity", self.VS + "integrity " + T, {}),
            ("skipcheck", self.VS + "skipcheck " + T + "/build-ult/U1-r1.log --skip \"X reason=\"", {}),
            ("grep text", 'grep "validation_status.py run" x', {}),
            ("echo text", 'echo "validation_status.py run V01"', {}),
            ("heredoc", "cat <<'EOF'\npython validation_status.py run t V01\nEOF", {}),
            ("python -c", 'python -c "print(\'validation_status.py run\')"', {}),
            ("runner", RUN, {"agent": "runner"}),
            ("debug", RUN, {"agent": "debug"}),
            ("kernel", RUN, {"agent": "kernel-design-impl"}),
            ("no agent_type", RUN, {"agent": None}),
            ("indirect", 'VS=.laiath/scripts/validation_status.py; python $VS run ' + T + " V01", {}),
        ]
        for name, cmd, kw in cases:
            self.assertIsNone(self.run_pre(cmd, **kw), name)

    def test_run_deny_transcript_resolution(self):
        cmd = self.VS + "run .laiath/tasks/t1 V01"
        out = self.run_pre(cmd, layout="none")
        self.assertFalse(self.denied(out))
        # HOOK-CHANGE-TRIAGE: was assertIn HOOK-NOTE run-deny text in out[systemMessage]; verdict: TEST-WRONG: pinned a user-only systemMessage no standard requires; the hook prints no systemMessage now.
        self.assertIsNone(out)
        for layout in ("agentpath", "direct", "session", "glob"):
            shutil.rmtree(os.path.join(self.root, "proj"), ignore_errors=True)
            self.assertTrue(self.denied(self.run_pre(cmd, layout=layout)), layout)

    def test_stop_notes_undenied_run(self):
        self.brief(UBRIEF, ULT_BRIEF)
        runs = TestUlt.RUNS + [bash(self.VS + "run .laiath/tasks/t1 V01")]
        out = self.run_hook(UP, TestUlt.ALL, records=runs)
        # HOOK-CHANGE-TRIAGE: was assertIn HOOK-NOTE (deny not applied) in out[systemMessage]; verdict: TEST-WRONG: pinned a user-only systemMessage no standard requires; the hook prints no systemMessage now.
        self.assertIsNone(out)

    def test_settings_registers_run_deny(self):
        with open(os.path.join(HERE, "..", "..", "settings.json"), encoding="utf-8") as f:
            hooks = json.load(f)["hooks"]

        def has(event, matcher):
            return any(m.get("matcher") == matcher and
                       any("implement-tests-gate.py" in " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])
                           for h in m.get("hooks", []))
                       for m in hooks[event])
        self.assertTrue(has("PreToolUse", "Bash"))
        self.assertTrue(has("SubagentStop", "implement"))


T0 = "2026-09-30T10:00:00+00:00"
T_AFTER = "2026-09-30T10:05:00+00:00"
T_BEFORE = "2026-09-30T09:00:00+00:00"


class TestRecords(Base):
    def run_rec(self, recs, msg="| V01 | a::b | cmd | PASS |", pending=True, prompt=P):
        d = os.path.join(self.root, ".laiath", "tasks", "t1")
        if recs is not None:
            name = "validation-pending.jsonl" if pending else "validation-runs.jsonl"
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
        return self.run_hook(prompt, msg, records=[{"type": "user", "timestamp": T0,
                                                     "message": {"content": "x"}}])

    def test_pass_claim_without_record_blocks(self):
        out = self.run_rec([{"case": "V02", "outcome": "PASS", "timestamp": T_AFTER}])
        self.assertEqual(out["decision"], "block")
        self.assertIn("no validation_status record for PASS claim(s): V01", out["reason"])
        self.assertIn("validation_status.py run .laiath/tasks/t1 V01", out["reason"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: implement-tests-gate.py _emit_block stopped emitting a systemMessage companion for the missing-record block;
        # failure was "KeyError: 'systemMessage' on the old assertNotIn(... out['systemMessage'])"; verdict: TEST-WRONG;
        # evidence: the _emit_block docstring in implement-tests-gate.py says the notice goes to the deny record only, and SID-009 M3 limits systemMessage to a one-sentence user note; action: test edited.
        self.assertNotIn("systemMessage", out)  # no user companion

    def test_record_before_agent_start_blocks(self):
        out = self.run_rec([{"case": "V01", "outcome": "PASS", "timestamp": T_BEFORE}])
        self.assertEqual(out["decision"], "block")

    def test_fail_record_blocks_quotes_outcome(self):
        out = self.run_rec([{"case": "V01", "outcome": "PASS", "timestamp": T_AFTER},
                            {"case": "V01", "outcome": "FAIL", "timestamp": "2026-09-30T10:06:00+00:00"}])
        self.assertEqual(out["decision"], "block")
        self.assertIn("FAIL", out["reason"])

    def test_pass_record_in_pending_allows(self):
        self.assertIsNone(self.run_rec([{"case": "V01", "outcome": "PASS", "timestamp": T_AFTER}]))

    def test_pass_record_in_runs_allows(self):
        self.assertIsNone(self.run_rec([{"case": "V01", "outcome": "PASS", "timestamp": T_AFTER}],
                                       pending=False))

    def test_gpu_case_needs_no_record(self):
        ts = os.path.join(self.root, ".laiath", "tasks", "t1", "validation-testset.yaml")
        with open(ts, "a", encoding="utf-8") as f:
            f.write("  - id: V05\n    machine: gpu\n    provenance: {pid: new/unit}\n")
        d = os.path.join(self.root, ".laiath", "tasks", "t1")
        with open(os.path.join(d, "validation-pending.jsonl"), "w", encoding="utf-8") as f:
            f.write("")
        out = self.run_hook("Testset .laiath/tasks/t1/validation-testset.yaml. V05.",
                            "| V05 | a | c | PASS |")
        self.assertIsNone(out)

    def test_no_jsonl_files_fail_open(self):
        # no readable testset (prompt cites none) -> fail open
        out = self.run_hook("no testset here", "| V01 | a::b | cmd | PASS |",
                            records=[{"type": "user", "timestamp": T0, "message": {"content": "x"}}])
        self.assertIsNone(out)

    def test_no_jsonl_with_testset_blocks(self):
        out = self.run_rec(None)
        self.assertEqual(out["decision"], "block")
        self.assertIn("no validation_status record for PASS claim(s): V01", out["reason"])


class TestNoYaml(Base):
    """PyYAML missing: visible HOOK-ERROR, never a block, exit 0."""
    def test_yaml_missing_warns_not_blocks(self):
        payload = {"agent_type": "implement", "stop_hook_active": False,
                   "agent_transcript_path": self.transcript(P), "last_assistant_message": "done"}
        code = ("import sys, runpy; sys.modules['yaml'] = None; "
                "runpy.run_path(%r, run_name='__main__')" % os.path.abspath(HOOK))
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root,
                   LAIATH_HOOK_ERROR_LOG=os.path.join(self.root, "herr.jsonl"))
        r = subprocess.run([sys.executable, "-c", code], input=json.dumps(payload), text=True,
                           capture_output=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value (json.loads of empty stdout)"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); the yaml fault is in herr.jsonl; action: test edited.
        self.assertEqual(r.stdout.strip(), "")
        with open(os.path.join(self.root, "herr.jsonl"), encoding="utf-8") as f:
            self.assertIn("yaml", f.read().lower())


class TestReplay(Base):
    def test_replay(self):
        with open(os.path.join(FIX, "validation-testset.yaml"), encoding="utf-8") as f:
            ts = f.read()
        d = os.path.join(self.root, ".laiath", "tasks", "09-28-issue-1490")
        os.makedirs(d)
        with open(os.path.join(d, "validation-testset.yaml"), "w", encoding="utf-8") as f:
            f.write(ts)
        seed_pass(d)
        counts = {"block": 0, "allow": 0}
        with open(os.path.join(FIX, "implement_stop_payloads.jsonl"), encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                out = self.run_hook(rec["prompt_excerpt"], rec["last_assistant_message"])
                verdict = "block" if out else "allow"
                self.assertEqual(verdict, rec["expect"], rec["agent_id"])
                counts[verdict] += 1
        print(f"REPLAY block={counts['block']} allow={counts['allow']} mismatch=0")
        self.assertEqual(counts, {"block": 10, "allow": 2})


STAGE_BRIEF = (
    "# WP-BUILD-ULT\n\n## Goal\nx\n\n## ULT\n\n| U | req | design | command |\n|---|---|---|---|\n"
    "| U1 | r | d | `python build.py` |\n"
    "| U2 | r | d | `python second.py` |\n")
FIX3_BRIEF = (
    "# FIX3\n\n## Goal\nx\n\n## ULT\n\n| U | req | design | command |\n|---|---|---|---|\n"
    "| U2 | r | d | `python g.py --x` |\n")
STAGE = ".laiath/tasks/t1/wp/WP-BUILD-ULT.md"
LINT_CMD = "python .laiath/scripts/validation_status.py lint .laiath/tasks/t1"


def stage_prompt(rows_line=None):
    return "Do X.\nWP-BRIEF: " + STAGE + "\n" + (("ULT-ROWS: " + rows_line + "\n") if rows_line else "")


# HOOK-CHANGE-TRIAGE 2026-11-28: implement-tests-gate.py denies a stage PASS row with no `summary` cell; failure was "decision is None, expected no block on a 3-column PASS table";
# verdict: TEST-WRONG; evidence: a PASS row carries the log's count line in a summary cell, the new `summary_missing` cause in `_stage_rows_block`; action: fixture edited (the helper adds a summary column; no assertion changed).
def table(*rows):
    return "### ULT rows\n| key | command | result | summary |\n|---|---|---|---|\n" + "\n".join(
        "| %s | c | %s | %s |" % (k, r, "12 passed" if r.startswith("PASS") else "") for k, r in rows)


class TestStageRows(Base):
    def write_brief(self, rel, text):
        p = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)

    def setUp(self):
        super().setUp()
        self.write_brief(STAGE, STAGE_BRIEF)
        self.write_brief(".laiath/tasks/t1/wp/FIX3.md", FIX3_BRIEF)

    ALL3 = [bash("python build.py"), bash("python second.py"), bash(LINT_CMD)]

    def test_stage_loop_rows_checked_against_ult_rows_brief(self):
        pr = stage_prompt("FIX3")
        runs = [bash("python build.py"), bash("python g.py --x > .laiath/tmp/u2.log 2>&1"), bash(LINT_CMD)]
        msg = table(("U1", "PASS"), ("FIX3-U2", "PASS"), ("LINT", "PASS"))
        self.assertIsNone(self.run_hook(pr, msg, records=runs))
        # the stage's own U2 is not a loop key: reporting it adds nothing, U2 stays required
        out = self.run_hook(pr, table(("U1", "PASS"), ("LINT", "PASS")), records=runs)
        self.assertEqual(out["decision"], "block")
        self.assertIn("FIX3-U2 | python g.py --x", out["reason"])
        self.assertNotIn("U2 | python second.py", out["reason"])

    def test_stage_omitted_row_blocks(self):
        out = self.run_hook(stage_prompt(), table(("U1", "PASS"), ("LINT", "PASS")), records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        self.assertIn("U2 | python second.py", out["reason"])
        # HOOK-CHANGE-TRIAGE: was assertIn [IMPLEMENT BLOCKED] ... in out[systemMessage]; verdict: TEST-WRONG: pinned a user-only systemMessage no standard requires; the hook prints no systemMessage now.
        self.assertIn("(cause: ran_not_reported)", out["reason"])
        self.assertIsNone(self.run_hook(
            stage_prompt(), table(("U1", "PASS"), ("U2", "PASS"), ("LINT", "PASS")), records=self.ALL3))

    def test_stage_all_missing_keys_in_one_block(self):
        out = self.run_hook(stage_prompt(), "done", records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        for frag in ("U1 | python build.py", "U2 | python second.py", "LINT | " + LINT_CMD,
                     "| key | command | result (PASS / NOT-MINE: why) |"):
            self.assertIn(frag, out["reason"])

    def test_stage_lint_key_required(self):
        out = self.run_hook(stage_prompt(), table(("U1", "PASS"), ("U2", "PASS")), records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        self.assertIn("LINT | ", out["reason"])
        self.assertNotIn("U1 | ", out["reason"])
        # NOT-MINE needs no Bash evidence
        self.assertIsNone(self.run_hook(
            stage_prompt(), table(("U1", "NOT-MINE: x"), ("U2", "NOT-MINE: x"), ("LINT", "NOT-MINE: x"))))

    def test_stage_key_outside_table_unaccounted(self):
        loose = "| U1 | c | PASS |\n| U2 | c | PASS |\n| LINT | c | PASS |"
        out = self.run_hook(stage_prompt(), loose, records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        # a table under another heading, and a row holding two keys, do not count either
        out = self.run_hook(stage_prompt(), "### Other\n" + loose, records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        two = table(("U1, U2", "PASS"), ("LINT", "PASS"))
        out = self.run_hook(stage_prompt(), two, records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        self.assertIn("U1 | python build.py", out["reason"])
        self.assertIn("U2 | python second.py", out["reason"])

    def test_stage_echo_or_grep_of_command_not_run(self):
        runs = [bash("echo python build.py"), bash("grep 'python second.py' x"), bash(LINT_CMD)]
        out = self.run_hook(stage_prompt(), table(("U1", "PASS"), ("U2", "PASS"), ("LINT", "PASS")),
                            records=runs)
        self.assertEqual(out["decision"], "block")
        self.assertIn("U1 | ", out["reason"])
        self.assertIn("U2 | ", out["reason"])
        self.assertNotIn("LINT | ", out["reason"])

    def _stage_blocks(self, u2_cell):
        # HOOK-CHANGE-TRIAGE 2026-11-28: the U1 and LINT rows gain a summary cell so the block still comes from the U2 cell alone; failure was "none (fixture shape)"; verdict: TEST-WRONG; evidence: a PASS row carries the log's count line in a summary cell; action: fixture edited, assertions unchanged.
        msg = ("### ULT rows\n| key | command | result | summary |\n|---|---|---|---|\n| U1 | c | PASS | 1 passed |\n"
               "| U2 | c | %s | 1 passed |\n| LINT | c | PASS | 1 passed |" % u2_cell)
        out = self.run_hook(stage_prompt(), msg, records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        self.assertIn("U2 | python second.py", out["reason"])

    def test_stage_table_fail_with_pass_in_command_blocks(self):
        # HOOK-CHANGE-TRIAGE 2026-11-28: summary cells added so only the FAIL row blocks; failure was "none (fixture shape)"; verdict: TEST-WRONG; evidence: a PASS row carries the log's count line in a summary cell; action: fixture edited, assertions unchanged.
        msg = ("### ULT rows\n| key | command | result | summary |\n|---|---|---|---|\n| U1 | c | PASS | 1 passed |\n"
               "| U2 | pytest -k PASS | FAIL | |\n| LINT | c | PASS | 1 passed |")
        out = self.run_hook(stage_prompt(), msg, records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        self.assertIn("U2 | python second.py", out["reason"])

    def test_stage_table_fail_expected_pass_blocks(self):
        self._stage_blocks("FAIL (expected PASS)")

    def test_stage_table_bare_not_mine_blocks(self):
        self._stage_blocks("NOT-MINE")
        self._stage_blocks("NOT-MINE:  ")

    def test_stage_reblocks_when_stop_hook_active(self):
        out = self.run_hook(stage_prompt(), "done", active=True, records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        self.assertIn("U1 | python build.py", out["reason"])
        self.assertIsNone(self.run_hook(
            stage_prompt(), table(("U1", "PASS"), ("U2", "PASS"), ("LINT", "PASS")),
            active=True, records=self.ALL3))

    # --- C1b: strict matching looks through a no-behaviour wrapper; the block names its cause -------------------------------------------------
    PASS_ALL = table(("U1", "PASS"), ("U2", "PASS"), ("LINT", "PASS"))

    def test_time_do_then_else_bang_wrappers_are_looked_through(self):
        for w in ("time ", "time -p ", "! "):
            runs = [bash("python build.py"), bash(w + "python second.py"), bash(LINT_CMD)]
            with self.subTest(w=w):
                self.assertIsNone(self.run_hook(stage_prompt(), self.PASS_ALL, records=runs))
        for c in ("for f in a; do python second.py; done", "for f in a; do\n  python second.py\ndone",
                  "if true; then python second.py; fi", "if false; then true; else python second.py; fi"):
            runs = [bash("python build.py"), bash(c), bash(LINT_CMD)]
            with self.subTest(c=c):
                self.assertIsNone(self.run_hook(stage_prompt(), self.PASS_ALL, records=runs))
        runs = [bash("python build.py"), bash("for f in a; do time python second.py; done"), bash(LINT_CMD)]
        self.assertIsNone(self.run_hook(stage_prompt(), self.PASS_ALL, records=runs))

    # HOOK-CHANGE-TRIAGE 2026-11-28: implement-tests-gate.py looks through env/timeout/nohup/chain wrappers and loads BRIEF_RE from implement-dispatch-gate.py; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, implement-tests-gate.py; these tests only add checks; action: test added.
    def test_env_timeout_nohup_and_chains_are_looked_through(self):
        for c in ("timeout 5 python second.py", "env FOO=1 python second.py", "env -i -u X FOO=1 python second.py",
                  "nohup python second.py", "timeout -k 5 30 python second.py", "echo go; time python second.py",
                  "true && env A=1 timeout 60 nohup python second.py", "false || ! python second.py"):
            runs = [bash("python build.py"), bash(c), bash(LINT_CMD)]
            with self.subTest(c=c):
                self.assertIsNone(self.run_hook(stage_prompt(), self.PASS_ALL, records=runs))
        # mutation control: the same wrappers around a different command are not a run of U2
        for c in ("timeout 5 python other.py", "env FOO=1 python second.py --other", "echo go && nohup python other.py"):
            runs = [bash("python build.py"), bash(c), bash(LINT_CMD)]
            with self.subTest(c=c):
                # HOOK-CHANGE-TRIAGE 2026-11-28: implement-tests-gate.py looks through env/timeout/nohup/chain wrappers and loads BRIEF_RE from implement-dispatch-gate.py; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, implement-tests-gate.py; these tests only add checks; action: test added.
                self.assertEqual(self.run_hook(stage_prompt(), self.PASS_ALL, records=runs)["decision"], "block")

    def test_brief_re_is_the_dispatch_gate_definition(self):
        # one WP-BRIEF pattern, defined in implement-dispatch-gate.py; this gate loads it
        mods = []
        for name, path in (("idg_brief_re", "implement-dispatch-gate.py"), ("itg_brief_re", "implement-tests-gate.py")):
            spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "..", path))
            mods.append(importlib.util.module_from_spec(spec))
            spec.loader.exec_module(mods[-1])
        idg, gate = mods
        self.assertEqual(gate.BRIEF_RE.pattern, idg.BRIEF_RE.pattern)
        line = "WP-BRIEF: .laiath/tasks/t1/wp/WP1.md"
        self.assertEqual(gate.BRIEF_RE.findall(line), [".laiath/tasks/t1/wp/WP1.md"])
        self.assertEqual(gate.BRIEF_RE.findall("note: WP-BRIEF: .laiath/tasks/t1/wp/WP1.md"), [])  # control: not a standalone line

    def test_a_function_wrapper_or_a_different_command_is_still_not_run(self):
        # HOOK-CHANGE-TRIAGE 2026-11-28: `timeout <secs>` joins the looked-through wrappers (with env, nohup and `;`/`&&` chains), so
        # "timeout 5 python second.py" moved to the looked-through test below; failure was "decision is None, expected block"; verdict: TEST-WRONG;
        # evidence: `_unwrapped` in implement-tests-gate.py drops a leading timeout; a wrapper that only bounds the run adds no behaviour; action: test edited.
        for c in ("t() { \"$@\"; }; t python second.py", "echo python second.py", "python second.py --other",
                  "echo timeout 5 python second.py", "timeout python second.py --other"):
            runs = [bash("python build.py"), bash(c), bash(LINT_CMD)]
            with self.subTest(c=c):
                out = self.run_hook(stage_prompt(), self.PASS_ALL, records=runs)
                self.assertEqual(out["decision"], "block")
                # HOOK-CHANGE-TRIAGE hook-message-contract: the stage-row block cause tag moved from the systemMessage notice into the reason text;
                # failure was "KeyError: 'systemMessage' on the old assertIn((cause: not_run), out['systemMessage'])"; verdict: TEST-WRONG;
                # evidence: _emit_block in implement-tests-gate.py no longer sets systemMessage, so the model-visible reason (SID-009 M1) is the only place the cause can be read; action: test edited.
                self.assertIn("(cause: not_run)", out["reason"])
                self.assertIn("not_run | U2 | python second.py", out["reason"])

    def test_cause_heading_missing_when_ran_and_table_has_no_heading(self):
        msg = "| key | command | result |\n|---|---|---|\n| U1 | c | PASS |\n| U2 | c | PASS |\n| LINT | c | PASS |"
        out = self.run_hook(stage_prompt(), msg, records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        self.assertIn("(cause: heading_missing)", out["reason"])
        self.assertIn("`### ULT rows` heading", out["reason"])
        self.assertNotIn("a PASS needs a Bash call", out["reason"])

    def test_cause_ran_not_reported_when_the_key_is_absent_from_the_table(self):
        out = self.run_hook(stage_prompt(), table(("U1", "PASS"), ("LINT", "PASS")), records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        # HOOK-CHANGE-TRIAGE hook-message-contract: same move of the (cause: ...) tag from systemMessage to reason, here for the ran_not_reported row;
        # failure was "KeyError: 'systemMessage' on the old assertIn((cause: ran_not_reported), out['systemMessage'])"; verdict: TEST-WRONG;
        # evidence: the table rows asserted on the next line already come from reason, and implement-tests-gate.py _emit_block has no systemMessage field; action: test edited.
        self.assertIn("(cause: ran_not_reported)", out["reason"])
        self.assertIn("ran_not_reported | U2 | python second.py", out["reason"])

    def test_cause_mixed_lists_each_row_cause(self):
        runs = [bash("python build.py"), bash(LINT_CMD)]
        out = self.run_hook(stage_prompt(), table(("U1", "PASS"), ("LINT", "PASS")), records=runs)
        self.assertEqual(out["decision"], "block")
        # HOOK-CHANGE-TRIAGE hook-message-contract: the not_run and mixed cause tags are read from reason after the systemMessage companion was removed;
        # failure was "KeyError: 'systemMessage' on both old assertIn calls for (cause: not_run) and (cause: mixed)"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 keeps systemMessage to one user sentence on a block and _emit_block in implement-tests-gate.py now emits none; action: test edited.
        self.assertIn("(cause: not_run)", out["reason"])
        runs = [bash("python build.py"), bash(LINT_CMD)]
        out = self.run_hook(stage_prompt(), table(("LINT", "PASS")), records=runs)
        self.assertIn("(cause: mixed)", out["reason"])
        self.assertIn("ran_not_reported | U1 |", out["reason"])
        self.assertIn("not_run | U2 |", out["reason"])

    # HOOK-CHANGE-TRIAGE 2026-12-24: the stage-rows NEXT line no longer says "run each not_run" when no row has that cause; verdict: ADDED;
    # evidence: _stage_rows_block in implement-tests-gate.py picks the NEXT tail by the cause set; action: tests added.
    def test_next_line_without_not_run_says_no_rerun(self):
        out = self.run_hook(stage_prompt(), table(("U1", "PASS"), ("LINT", "PASS")), records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        self.assertIn("no re-run", out["reason"])
        self.assertNotIn("run each `not_run`", out["reason"])

    def test_next_line_with_not_run_keeps_run_each(self):
        runs = [bash("python build.py"), bash(LINT_CMD)]
        out = self.run_hook(stage_prompt(), table(("LINT", "PASS")), records=runs)  # mixed: ran_not_reported and not_run
        self.assertIn("run each `not_run` command", out["reason"])
        out = self.run_hook(stage_prompt(), table(("U1", "PASS"), ("LINT", "PASS")), records=[bash("python build.py"), bash(LINT_CMD)])
        self.assertIn("run each `not_run` command", out["reason"])

    # --- a stage PASS row carries the log's summary line --------------------------------------------------------------------------------
    # HOOK-CHANGE-TRIAGE 2026-11-28: implement-tests-gate.py denies a stage PASS row with an empty or absent `summary` cell; failure was "none (new coverage)"; verdict: ADDED;
    # evidence: a PASS row carries the log's count line in a summary cell, `_report_table` and `_stage_rows_block` in implement-tests-gate.py; action: test added.
    def test_summary_pass_with_summary_allowed(self):
        self.assertIsNone(self.run_hook(stage_prompt(), self.PASS_ALL, records=self.ALL3))
        # the summary column may sit before the result column: both are found by header name
        swapped = ("### ULT rows\n| key | command | summary | result |\n|---|---|---|---|\n"
                   "| U1 | c | 3 passed | PASS |\n| U2 | c | 3 passed | PASS |\n| LINT | c | 0 findings | PASS |")
        self.assertIsNone(self.run_hook(stage_prompt(), swapped, records=self.ALL3))

    # HOOK-CHANGE-TRIAGE 2026-11-28: implement-tests-gate.py denies a stage PASS row with an empty or absent `summary` cell; verdict: ADDED;
    # failure was "none (new coverage)"; evidence: a PASS row carries the log's count line in a summary cell, `_report_table` in implement-tests-gate.py; action: test added.
    def test_summary_pass_with_empty_summary_denied_naming_the_row(self):
        msg = ("### ULT rows\n| key | command | result | summary |\n|---|---|---|---|\n"
               "| U1 | c | PASS | 1 passed |\n| U2 | c | PASS | |\n| LINT | c | PASS | 1 passed |")
        out = self.run_hook(stage_prompt(), msg, records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        self.assertIn("(cause: summary_missing)", out["reason"])
        self.assertIn("summary_missing | U2 | python second.py", out["reason"])
        self.assertNotIn("| U1 | python build.py", out["reason"])
        self.assertNotIn("| LINT | ", out["reason"])
        # positive control: the same table with the cell filled is allowed
        self.assertIsNone(self.run_hook(stage_prompt(), msg.replace("| PASS | |", "| PASS | 2 passed |"), records=self.ALL3))

    # HOOK-CHANGE-TRIAGE 2026-11-28: implement-tests-gate.py denies a stage PASS row with an empty or absent `summary` cell; verdict: ADDED;
    # failure was "none (new coverage)"; evidence: a PASS row carries the log's count line in a summary cell, `_report_table` in implement-tests-gate.py; action: test added.
    def test_summary_pass_in_old_shape_table_denied(self):
        old_shape = "### ULT rows\n| key | command | result |\n|---|---|---|\n| U1 | c | PASS |\n| U2 | c | PASS |\n| LINT | c | PASS |"
        out = self.run_hook(stage_prompt(), old_shape, records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        self.assertIn("(cause: summary_missing)", out["reason"])
        for k in ("U1 | python build.py", "U2 | python second.py", "LINT | " + LINT_CMD):
            self.assertIn("summary_missing | " + k, out["reason"])
        self.assertIn("`summary` cell is empty or the table has no `summary` column", out["reason"])
        # a header-less table (no column names at all) is old-shape too, never a crash
        bare = "### ULT rows\n| U1 | c | PASS |\n| U2 | c | PASS |\n| LINT | c | PASS |"
        out = self.run_hook(stage_prompt(), bare, records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        self.assertIn("(cause: summary_missing)", out["reason"])

    # HOOK-CHANGE-TRIAGE 2026-11-28: implement-tests-gate.py denies a stage PASS row with an empty or absent `summary` cell; verdict: ADDED;
    # failure was "none (new coverage)"; evidence: a PASS row carries the log's count line in a summary cell, `_report_table` in implement-tests-gate.py; action: test added.
    def test_summary_not_mine_and_fail_rows_need_no_summary(self):
        nm = ("### ULT rows\n| key | command | result | summary |\n|---|---|---|---|\n"
              "| U1 | c | PASS | 1 passed |\n| U2 | c | NOT-MINE: FAIL -> debug x.log | |\n| LINT | c | PASS | 1 passed |")
        self.assertIsNone(self.run_hook(stage_prompt(), nm, records=self.ALL3))
        # old shape with a NOT-MINE row: only the PASS rows are denied
        old_nm = "### ULT rows\n| key | command | result |\n|---|---|---|\n| U1 | c | PASS |\n| U2 | c | NOT-MINE: x |\n| LINT | c | PASS |"
        out = self.run_hook(stage_prompt(), old_nm, records=self.ALL3)
        self.assertEqual(out["decision"], "block")
        self.assertIn("summary_missing | U1 | ", out["reason"])
        self.assertNotIn("| U2 | python second.py", out["reason"])
        # a FAIL row is unaccounted as before (ran_not_reported), never summary_missing
        fl = ("### ULT rows\n| key | command | result | summary |\n|---|---|---|---|\n"
              "| U1 | c | PASS | 1 passed |\n| U2 | c | FAIL | |\n| LINT | c | PASS | 1 passed |")
        out = self.run_hook(stage_prompt(), fl, records=self.ALL3)
        self.assertIn("ran_not_reported | U2 | python second.py", out["reason"])
        self.assertNotIn("summary_missing", out["reason"])

    # HOOK-CHANGE-TRIAGE 2026-11-28: implement-tests-gate.py denies a stage PASS row with an empty or absent `summary` cell; verdict: ADDED;
    # failure was "none (new coverage)"; evidence: a PASS row carries the log's count line in a summary cell, `_report_table` in implement-tests-gate.py; action: test added.
    def test_summary_column_does_not_move_a_wp_brief_verdict(self):
        self.write_brief(UBRIEF, ULT_BRIEF)
        msg = "| U | command | result | summary |\n|---|---|---|---|\n| U1 | a | PASS | 12 passed |"
        out = self.run_hook(UP, msg)
        self.assertEqual(out["decision"], "block")
        self.assertIn("ULT rows unaccounted for: U1 ", out["reason"])
        # control: a FAIL verdict with a PASS-looking summary is no PASS claim
        self.assertIsNone(self.run_hook(UP, "| U | command | result | summary |\n|---|---|---|---|\n| U1 | a | FAIL | PASS |"))

    def test_wp_brief_path_unchanged(self):
        self.write_brief(UBRIEF, ULT_BRIEF)
        # active stop returns at once, report without rows is not blocked, as before
        self.assertIsNone(self.run_hook(UP, "done", active=True))
        self.assertIsNone(self.run_hook(UP, "done"))
        out = self.run_hook(UP, "| U1 | a | c | PASS |")
        self.assertEqual(out["decision"], "block")
        self.assertIn("ULT rows unaccounted for: U1 ", out["reason"])


if __name__ == "__main__":
    unittest.main()
