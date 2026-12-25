#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for subtask-autoclose.py (V12, V17).

    python -m pytest .claude/hooks/tests/test_subtask_autoclose.py -v
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
HOOK = os.path.join(HERE, "..", "subtask-autoclose.py")
SETTINGS = os.path.join(HERE, "..", "..", "settings.json")
AGENT_CARDS = os.path.join(HERE, "..", "..", "agents")
BRIEF = ".laiath/tasks/t/wp/WP1.md"


T1 = "t" + "1"


def handback(msg):
    return {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "hb", "name": "SubagentHandback", "input": {"message": msg}}]}}


def tool_result(text, is_error):
    return {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "u0", "is_error": is_error, "content": text}]}}


RESUME_TEXT = ("The coordinator sent a message while you were working:" + "\n" + "SUBTASK: t2. Re-run it"
               + "\n" + "\n" + "Address this before completing your current task.")


def resume_records(text=RESUME_TEXT, ts="2025-01-01T00:00:00+00:00"):
    """The REAL resume shape: string content, isMeta, coordinator origin, then a meta reminder."""
    return [{"type": "user", "isMeta": True, "origin": {"kind": "coordinator"}, "timestamp": ts,
             "message": {"role": "user", "content": text}},
            {"type": "user", "isMeta": True,
             "message": {"role": "user", "content": [
                 {"type": "text", "text": "<system-reminder>handback</system-reminder>"}]}}]


_SESSION_ENV_KEYS = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")


def _base_env(**extra):
    """os.environ minus the session-id variables, so the legacy .current-task file the tests write is read."""
    env = {k: v for k, v in os.environ.items() if k not in _SESSION_ENV_KEYS}
    env.update(extra)
    return env


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.ledger = os.path.join(self.root, "subtasks.json")

    def tearDown(self):
        self.tmp.cleanup()

    def write_ledger(self, items):
        with open(self.ledger, "w", encoding="utf-8") as f:
            json.dump({"schema": "v1", "scope": "t", "next_id": 9, "items": items}, f)

    def item(self, i="t1"):
        with open(self.ledger, encoding="utf-8") as f:
            return json.load(f)["items"][i]

    def stop(self, prompt, agent="research", ncalls=3, active=False, agent_id="a1",
             extra=(), last="done", transcript=None, held=False, skipped=None, cwd=None):
        tp = transcript or os.path.join(self.root, "tr.jsonl")
        if not transcript:
            with open(tp, "w", encoding="utf-8") as f:
                f.write(json.dumps({"type": "user", "message": {"content": prompt}}) + "\n")
                for k in range(ncalls):
                    f.write(json.dumps({"type": "assistant", "message": {"content": [
                        {"type": "tool_use", "id": f"u{k}", "name": "Read"}]}}) + "\n")
                for rec in extra:
                    f.write(json.dumps(rec) + "\n")
        payload = {"agent_type": agent, "agent_id": agent_id, "stop_hook_active": active,
                   "agent_transcript_path": tp, "last_assistant_message": last}
        if cwd:
            payload["cwd"] = cwd
        os.makedirs(os.path.join(self.root, "telemetry_local"), exist_ok=True)
        env = _base_env(CLAUDE_PROJECT_DIR=self.root, LAIATH_SUBTASKS_FILE=self.ledger)
        r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), text=True,
                           capture_output=True, env=env)
        self.assertEqual(r.returncode, 0)
        # HOOK-CHANGE-TRIAGE: was assertIn AUTOCLOSE-HELD/AUTOCLOSE-SKIPPED in stdout; verdict: TEST-WRONG: pinned user-only text no standard
        # requires (silent note); now stdout is always empty and the state is one record_note telemetry line.
        self.assertEqual(r.stdout.strip(), "")
        notes = self.notes()
        if held:
            self.assertTrue(any(n["key"].startswith("held:") and n["detail"].startswith("t1") for n in notes), notes)
        elif skipped:
            self.assertTrue(any(n["key"] == "skipped" and n["detail"].startswith(skipped) for n in notes), notes)
        else:
            self.assertEqual(notes, [])
        return r

    def notes(self):
        p = os.path.join(self.root, "telemetry_local", "events.ndjson")
        if not os.path.isfile(p):
            return []
        with open(p, encoding="utf-8") as f:
            return [r for r in map(json.loads, f) if r.get("hook") == "subtask-autoclose"]


class TestAutoclose(Base):
    def test_subtask_line_completes_item_with_calls(self):
        self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
        self.stop("Go.\nSUBTASK: t1\n", ncalls=4)
        it = self.item()
        self.assertEqual(it["status"], "completed")
        self.assertEqual(it["actual_calls"], 4)
        self.assertTrue(it["evidence"].startswith("auto: research a1 returned, 4 calls, transcript "))
        self.assertTrue(it["ended_at"])

    def test_evidence_carries_head_sha(self):
        # HOOK-CHANGE-TRIAGE 2026-12-22 WP19: autoclose evidence now names the checkout HEAD sha; failure was "none (new coverage)"; verdict: ADDED.
        repo = os.path.join(self.root, "gitrepo")
        os.makedirs(repo)
        g = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True, text=True)
        g("init", "-q")
        g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x")
        sha = g("rev-parse", "--short", "HEAD").stdout.strip()
        self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
        self.stop("Go.\nSUBTASK: t1\n", ncalls=1, cwd=repo)
        self.assertIn(" sha " + sha, self.item()["evidence"])

    def test_implement_brief_completes_item(self):
        self.write_ledger({"t1": {"id": "t1", "status": "in_progress", "brief": BRIEF}})
        self.stop(f"WP-BRIEF: {BRIEF}\n", agent="implement", ncalls=2)
        self.assertEqual(self.item()["status"], "completed")
        self.assertEqual(self.item()["actual_calls"], 2)

    def test_brief_label_has_no_directory_part(self):
        self.write_ledger({"t2": {"id": "t2", "status": "pending", "brief": ".laiath/tasks/t/wp/WP9.md"}})
        self.stop(f"WP-BRIEF: {BRIEF}\n", agent="implement", skipped="WP1.md not-in-ledger")
        # HOOK-CHANGE-TRIAGE 2026-11-28 S11-B: subtask-autoclose.py labels a brief-matched item by the brief file name;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: the label in the skip note carries no directory part; action: test added.
        self.assertTrue(any("ledger has no item WP1.md," in n["detail"] and "/" not in n["detail"].split("ledger has no item ")[1].split(",")[0]
                            for n in self.notes()), self.notes())

    def test_brief_path_no_ledger_note_names_no_subtasks_set(self):
        # HOOK-CHANGE-TRIAGE 2026-11-28: subtask-autoclose.py brief-path no-ledger note dropped the `subtasks.py set <brief>.md completed` NEXT;
        # failure was "none (new coverage)"; verdict: ADDED (the hook said a wrong NEXT; HOOK-WRONG fixed, no old assertion changed);
        # evidence: subtask-autoclose.py NO_LEDGER_BRIEF_NOTE; action: hook fixed, test added with a ledger-item control.
        self.stop(f"WP-BRIEF: {BRIEF}\n", agent="implement", skipped="WP1.md no-ledger")
        brief_notes = [n["detail"] for n in self.notes()]
        self.assertTrue(brief_notes and all("subtasks.py set" not in d and "task.py start" in d for d in brief_notes), brief_notes)
        os.remove(os.path.join(self.root, "telemetry_local", "events.ndjson"))
        self.stop("SUBTASK: t1", skipped="t1 no-ledger")  # control: the ledger-item path keeps its NEXT
        self.assertTrue(any("subtasks.py set t1 completed" in n["detail"] for n in self.notes()), self.notes())

    def test_no_subtask_noop(self):
        self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
        self.stop("no tag here", agent="research")
        self.assertEqual(self.item(), {"id": "t1", "status": "pending"})

    def test_cancelled_untouched(self):
        self.write_ledger({"t1": {"id": "t1", "status": "cancelled"}})
        self.stop("SUBTASK: t1", skipped="t1 cancelled")
        self.assertEqual(self.item(), {"id": "t1", "status": "cancelled"})

    def test_skip_names_the_reason_for_an_item_not_in_the_ledger(self):
        self.write_ledger({"t2": {"id": "t2", "status": "pending"}})
        r = self.stop("SUBTASK: t1", skipped="t1 not-in-ledger")
        # HOOK-CHANGE-TRIAGE hook-message-contract: subtask-autoclose.py replaced the AUTOCLOSE-SKIPPED systemMessage by record_note("skipped") with item and reason;
        # failure was "ledger has no item t1" not in stdout; verdict: TEST-WRONG (user-only wording pinned in stdout, which is now empty);
        # evidence: SID-009 M3/M4, subtask-autoclose.py record_note skipped; action: assertion reads the note detail.
        self.assertTrue(any("ledger has no item t1" in n["detail"] for n in self.notes()), self.notes())
        self.assertEqual(self.item("t2"), {"id": "t2", "status": "pending"})

    def test_completed_item_is_not_a_skip(self):
        self.write_ledger({"t1": {"id": "t1", "status": "completed"}})
        self.stop("SUBTASK: t1")

    def test_blocked_then_final_stop_idempotent(self):
        self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
        self.stop("SUBTASK: t1", ncalls=2)
        first_end = self.item()["ended_at"]
        self.stop("SUBTASK: t1", ncalls=5, active=True)
        it = self.item()
        self.assertEqual(it["status"], "completed")
        self.assertEqual(it["actual_calls"], 5)
        self.assertEqual(it["ended_at"], first_end)

    def test_missing_ledger_noop(self):
        self.stop("SUBTASK: t1", skipped="t1 no-ledger")
        self.assertFalse(os.path.exists(self.ledger))

    def test_autoclose_skip_hint_names_start(self):
        # HOOK-CHANGE-TRIAGE: test_autoclose_skip_hint_names_start pinned the old hint text "task.py start <task> sets the current task,
        # which resolves the ledger"; verdict: TEST-WRONG: it pinned wording that buried the action; the new assertions pin the verdict
        # prefix and that NEXT: plus `subtasks.py set t1 completed` appear before position 100 of the detail.
        def _next_first(d):
            return (d.startswith("t1 no-ledger") and 0 <= d.find("NEXT:") < 100
                    and 0 <= d.find("subtasks.py set t1 completed") < 100)
        r = self.stop("SUBTASK: t1", skipped="t1 no-ledger")
        self.assertTrue(any(_next_first(n["detail"]) for n in self.notes()), self.notes())
        tp = os.path.join(self.root, "tr.jsonl")
        with open(tp, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "user", "message": {"content": "SUBTASK: t1"}}) + "\n")
        payload = {"agent_type": "research", "agent_id": "a1", "stop_hook_active": False,
                   "agent_transcript_path": tp, "last_assistant_message": "done"}
        env = _base_env(CLAUDE_PROJECT_DIR=self.root)
        env.pop("LAIATH_SUBTASKS_FILE", None)
        r2 = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), text=True,
                            capture_output=True, env=env)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        # HOOK-CHANGE-TRIAGE hook-message-contract: subtask-autoclose.py no-ledger path now records NO_LEDGER_NOTE and prints nothing; failure was "AUTOCLOSE-SKIPPED t1 no-ledger" not in stdout;
        # verdict: TEST-WRONG (stdout wording pinned, stdout is silent by M4); evidence: subtask-autoclose.py NO_LEDGER_NOTE, SID-009 M1;
        # action: assert empty stdout and the verdict-first note with NEXT before position 100.
        self.assertEqual(r2.stdout.strip(), "")
        self.assertTrue(any(_next_first(n["detail"]) for n in self.notes()), self.notes())

    def test_every_agent_card_is_covered_by_autoclose(self):
        """Every agent card in `.claude/agents/` matches the autoclose matcher,
        so an agent added later is covered without editing a name list."""
        with open(SETTINGS, encoding="utf-8") as f:
            entries = json.load(f)["hooks"]["SubagentStop"]
        # An entry without a matcher key applies to every agent type, but it is not the autoclose
        # registration: that is an entry with an explicit matcher that fully matches the agent name.
        names = sorted(n[:-3] for n in os.listdir(AGENT_CARDS) if n.endswith(".md"))
        self.assertIn("scope", names)
        missing = [a for a in names
                   if not any("matcher" in e and re.fullmatch(e["matcher"], a)
                              and any("subtask-autoclose.py" in " ".join(
                                  [h["command"]] + [str(x) for x in h.get("args", [])])
                                  for h in e["hooks"])
                              for e in entries)]
        self.assertEqual(missing, [])


class TestAutocloseHold(Base):
    def assert_held(self, signal):
        it = self.item()
        self.assertEqual(it["status"], "pending")
        self.assertTrue(it["evidence"].startswith("auto-held: research a1 " + signal), it["evidence"])
        self.assertGreaterEqual(it["actual_calls"], 3)

    def test_autoclose_held_on_blocked_token(self):
        for rep, tok in (("BLOCKED: x", "BLOCKED"), ("INCOMPLETE x", "INCOMPLETE"), ("BLOCKED", "BLOCKED")):
            for via in ("handback", "last"):
                with self.subTest(rep=rep, via=via):
                    self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
                    if via == "handback":
                        self.stop("SUBTASK: t1", extra=[handback("\n" + rep + "\nmore")], held=True)
                    else:
                        self.stop("SUBTASK: t1", last=rep, held=True)
                    self.assert_held(tok)

    # HOOK-CHANGE-TRIAGE 2026-12-23: subtask-autoclose.py HELD_RE gains JOB-RUNNING (an executor that handed back early leaves the item open); failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff HELD_RE; BLOCKED and INCOMPLETE assertions above unchanged; action: tests added.
    def test_autoclose_held_on_job_running_report(self):
        for agent in ("executor", "runner"):
            for via in ("handback", "last"):
                with self.subTest(agent=agent, via=via):
                    rep = "JOB-RUNNING t .laiath/tasks/t/runs/job.log"
                    self.write_ledger({T1: {"id": T1, "status": "pending"}})
                    if via == "handback":
                        self.stop("SUBTASK: " + T1, agent=agent, extra=[handback("\n" + rep + "\nmore")], held=True)
                    else:
                        self.stop("SUBTASK: " + T1, agent=agent, last=rep, held=True)
                    it = self.item()
                    self.assertEqual(it["status"], "pending")
                    self.assertTrue(it["evidence"].startswith("auto-held: %s a1 JOB-RUNNING" % agent), it["evidence"])

    def test_executor_normal_report_completes(self):
        self.write_ledger({T1: {"id": T1, "status": "pending"}})
        self.stop("SUBTASK: " + T1, agent="executor", last="EXEC-DONE exit 0 log .laiath/tmp/x.log")
        self.assertEqual(self.item()["status"], "completed")

    def test_job_running_mid_report_does_not_hold(self):
        # only a first report line starting with the token holds; the word later in the report does not
        self.write_ledger({T1: {"id": T1, "status": "pending"}})
        self.stop("SUBTASK: " + T1, agent="executor", last="done\nJOB-RUNNING was seen earlier")
        self.assertEqual(self.item()["status"], "completed")

    def test_autoclose_held_on_hook_error_deny(self):
        deny = "HOOK-ERROR g NameError: x [key=k n=1] denied to be safe. Recovery: y"
        for content in (deny, [{"type": "text", "text": deny}]):
            self.write_ledger({T1: {"id": T1, "status": "pending"}})
            self.stop("SUBTASK: " + T1, extra=[tool_result(content, True)], held=True)
            self.assert_held("HOOK-ERROR-DENY")

    def test_autoclose_completes_normal_report(self):
        cases = {
            "mid": [handback("All done; earlier I was blocked once.")],
            "not_blocked": [handback("NOT BLOCKED, finished")],
            "open_signal": [tool_result("HOOK-ERROR g RuntimeError: x gate NOT enforced", False)],
            "error_no_deny": [tool_result("HOOK-ERROR g Foo: bar", True)],
        }
        for name, extra in cases.items():
            with self.subTest(name):
                self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
                self.stop("SUBTASK: t1", extra=extra)
                self.assertEqual(self.item()["status"], "completed")

    def test_autoclose_incident_replay(self):
        self.write_ledger({"t1": {"id": "t1", "status": "in_progress"}})
        fx = os.path.join(HERE, "fixtures", "round6", "autoclose_blocked.jsonl")
        self.stop("", transcript=fx, held=True)
        it = self.item()
        self.assertEqual(it["status"], "in_progress")
        self.assertIn("HOOK-ERROR-DENY: WP is not done", it["evidence"])

    def test_autoclose_survives_broken_helper_in_implement_tests_gate(self):
        hooks = os.path.join(self.root, ".claude", "hooks")
        os.makedirs(hooks)
        scripts = os.path.join(self.root, ".laiath", "scripts")
        shutil.copytree(os.path.join(HERE, "..", "..", "..", ".laiath", "scripts"), scripts,
                        ignore=shutil.ignore_patterns("tests", "__pycache__"), dirs_exist_ok=True)
        for n in ("subtask-autoclose.py", "implement-tests-gate.py", "_hook_errors.py", "_handback.py", "_safe_io.py"):
            shutil.copy(os.path.join(HERE, "..", n), hooks)
        gate = os.path.join(hooks, "implement-tests-gate.py")
        with open(gate, encoding="utf-8") as f:
            src = f.read()
        self.assertIn("import _hook_errors as _herr", src)
        with open(gate, "w", encoding="utf-8") as f:
            f.write(src.replace("import _hook_errors as _herr", "raise ImportError('poisoned')", 1))
        self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
        tp = os.path.join(self.root, "tr.jsonl")
        with open(tp, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "user", "message": {"content": "SUBTASK: t1"}}) + "\n")
        payload = {"agent_type": "research", "agent_id": "a1", "agent_transcript_path": tp,
                   "last_assistant_message": "done"}
        env = _base_env(CLAUDE_PROJECT_DIR=self.root, LAIATH_SUBTASKS_FILE=self.ledger)
        r = subprocess.run([sys.executable, os.path.join(hooks, "subtask-autoclose.py")],
                           input=json.dumps(payload), text=True, capture_output=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.item()["status"], "completed", r.stdout + r.stderr)
        r = subprocess.run([sys.executable, gate], input="{}", text=True, capture_output=True)
        self.assertIn("HOOK-ERROR implement-tests-gate helper-import", r.stdout)


class TestAutocloseCheckVerdict(Base):
    def setup_task(self, record=None, ts_lines=True):
        td = os.path.join(self.root, ".laiath", "tasks", "tk")
        os.makedirs(td)
        with open(os.path.join(self.root, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
            f.write(".laiath/tasks/tk")
        if record:
            with open(os.path.join(td, "check-verdicts.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    def transcript(self, prompt, ts=True, hb=None):
        tp = os.path.join(self.root, "tr.jsonl")
        recs = [{"type": "user", "message": {"content": prompt}},
                {"type": "assistant", "message": {"content": [
                    {"type": "tool_use", "id": "u0", "name": "Read"}]}}]
        if hb:
            recs.append(handback(hb))
        if ts:
            recs[0]["timestamp"] = "2020-01-01T00:00:00+00:00"
        with open(tp, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        return tp

    REC = {"mode": "review", "sha": "abcdef1234567890", "verdict": "clear",
           "ts": "2030-01-01T00:00:00+00:00"}

    def test_check_mode_no_record_held(self):
        self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
        self.setup_task()
        r = self.stop("", agent="check", held=True,
                      transcript=self.transcript("SUBTASK: t1\nCHECK-MODE: review abc1234"))
        self.assertTrue(any(n["key"] == "held:NO-VERDICT" for n in self.notes()), self.notes())
        # HOOK-CHANGE-TRIAGE hook-message-contract: subtask-autoclose.py moved AUTOCLOSE-HELD to record_note (detail cut at 160 chars), so the
        # 1.9 KB check_verdict.RECORD_HINT was cut at ~100 chars and the note lost the cause; failure was "RECORD_HINT in n['detail']"; verdict: BOTH
        # (hook: the note now carries item id + cause line; test: no standard requires the teaching hint in telemetry);
        # evidence: _hook_errors.py:205 DENY_REASON_MAX=160, SID-009 M1; action: both.
        self.assertTrue(any(n["detail"].startswith("t1 no check_verdict record written") for n in self.notes()), self.notes())
        self.assertTrue(self.item()["evidence"].startswith("auto-held: check a1 NO-VERDICT"))
        self.assertEqual(self.item()["status"], "pending")

    def test_interim_check_stop_leaves_item_open(self):
        """A `check` stop whose last report is an interim (no verdict line, no record this run) never completes its item."""
        self.write_ledger({"t1": {"id": "t1", "status": "in_progress"}})
        self.setup_task()
        # HOOK-CHANGE-TRIAGE hook-message-contract: new test, a check stop with only an interim report holds the item (note held:NO-VERDICT), no stdout; failure was none;
        # verdict: BOTH (hook: held state goes to record_note; test: pins that the item stays in_progress with auto-held evidence);
        # evidence: subtask-autoclose.py _hold_signal and record_note held, SID-009 M4; action: test added.
        self.stop("", agent="check", held=True, last="Still reviewing: interim notes, no verdict yet.",
                  transcript=self.transcript("SUBTASK: t1\nCHECK-MODE: review abc1234"))
        self.assertEqual(self.item()["status"], "in_progress")
        self.assertTrue(self.item()["evidence"].startswith("auto-held: check a1 NO-VERDICT"))

    def test_check_mode_record_completes_with_verdict(self):
        self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
        self.setup_task(self.REC)
        self.stop("", agent="check",
                  transcript=self.transcript("SUBTASK: t1\nCHECK-MODE: review abc1234"))
        it = self.item()
        self.assertEqual(it["status"], "completed")
        self.assertTrue(it["evidence"].endswith(" verdict=clear review abcdef123456"), it["evidence"])

    def test_non_check_mode_check_held_without_record(self):
        self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
        self.setup_task()
        self.stop("", agent="check", held=True,
                  transcript=self.transcript("SUBTASK: t1\nplain review", hb="GATE-REVIEW-CLEAR abc1234"))
        self.assertEqual(self.item()["status"], "pending")

    def test_check_no_transcript_start_held(self):
        self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
        self.setup_task(self.REC)
        self.stop("", agent="check", held=True,
                  transcript=self.transcript("SUBTASK: t1\nCHECK-MODE: gate abc1234", ts=False))
        self.assertEqual(self.item()["status"], "pending")

    def live_shell_transcript(self, out_text=None):
        """check transcript with a background shell launch (fresh timestamp); out_text writes the shell output file."""
        import datetime
        tp = self.transcript("SUBTASK: t1\nCHECK-MODE: review abc1234")
        out = os.path.join(self.root, "bg-task.output")
        if out_text is not None:
            with open(out, "w", encoding="utf-8") as f:
                f.write(out_text)
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        rec = {"type": "user", "timestamp": now, "message": {"content": [
            {"type": "tool_result", "tool_use_id": "u1", "content":
             "Command running in background with ID: bsh1. Output is being written to: " + out}]}}
        with open(tp, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return tp

    def test_live_background_shell_interim_stop_silent(self):
        """No record but a shell task still running -> no hold message, evidence untouched."""
        self.write_ledger({"t1": {"id": "t1", "status": "pending", "evidence": "orig"}})
        self.setup_task()
        self.stop("", agent="check", transcript=self.live_shell_transcript("running\n"))
        self.assertEqual(self.item()["evidence"], "orig")
        self.assertEqual(self.item()["status"], "pending")

    def test_exited_background_shell_still_held(self):
        """The shell task ended (exit marker): a real return, held exactly as before."""
        self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
        self.setup_task()
        # HOOK-CHANGE-TRIAGE hook-message-contract: subtask-autoclose.py replaced the AUTOCLOSE-HELD systemMessage by record_note held:NO-VERDICT; failure was "NO-VERDICT" not in stdout;
        # verdict: TEST-WRONG (stdout wording pinned, the hook is silent on stdout by M4); evidence: subtask-autoclose.py record_note held, SID-009 M3;
        # action: assertion reads the note key, the item evidence assert is unchanged.
        r = self.stop("", agent="check", held=True,
                      transcript=self.live_shell_transcript("done\n[exited with code 0]\n"))
        self.assertTrue(any(n["key"] == "held:NO-VERDICT" for n in self.notes()), self.notes())
        self.assertTrue(self.item()["evidence"].startswith("auto-held: check a1 NO-VERDICT"))

    def test_live_shell_with_record_completes(self):
        """A verdict record wins: the item completes even with live work."""
        self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
        self.setup_task(self.REC)
        self.stop("", agent="check", transcript=self.live_shell_transcript("running\n"))
        self.assertEqual(self.item()["status"], "completed")

    def test_runner_live_shell_interim_stop_silent(self):
        """a runner with a live shell closes nothing: item pending, evidence untouched, no notes."""
        # HOOK-CHANGE-TRIAGE hook-message-contract: subtask-autoclose.py gained an early return for a stop with live background work of any agent type (_has_live_work guard);
        # failure was none (new test); verdict: HOOK-WRONG guard kept (an interim runner stop must not close or touch the item);
        # evidence: subtask-autoclose.py _has_live_work return, SID-009 M4; action: test added.
        self.write_ledger({"t1": {"id": "t1", "status": "pending", "evidence": "orig"}})
        self.setup_task()
        self.stop("", agent="runner", transcript=self.live_shell_transcript("running\n"))
        self.assertEqual(self.item()["evidence"], "orig")
        self.assertEqual(self.item()["status"], "pending")

    def test_runner_exited_shell_completes(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: counterpart of the live-shell guard in subtask-autoclose.py: a runner whose shell exited is not live work, so the item closes;
        # failure was none (new test); verdict: TEST-WRONG (pins unchanged closing behaviour next to the new guard);
        # evidence: subtask-autoclose.py _has_live_work; action: test added.
        self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
        self.setup_task()
        self.stop("", agent="runner", transcript=self.live_shell_transcript("done\n[exited with code 0]\n"))
        self.assertEqual(self.item()["status"], "completed")

    def test_runner_live_shell_blocked_still_held(self):
        """A BLOCKED first report line is a real return: held even with live work."""
        self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
        self.setup_task()
        # HOOK-CHANGE-TRIAGE hook-message-contract: the new live-work early return in subtask-autoclose.py runs only when _hold_signal is empty, so a BLOCKED first line is still held;
        # failure was none (new test); verdict: HOOK-WRONG guard kept (a BLOCKED report with live work must not close the item); evidence: subtask-autoclose.py `not signal and _has_live_work`;
        # action: test added, held evidence asserted via the item.
        self.stop("BLOCKED: no box", agent="runner", held=True, last="BLOCKED: no box",
                  transcript=self.live_shell_transcript("running\n"))
        self.assertTrue(self.item()["evidence"].startswith("auto-held: runner a1 BLOCKED"), self.item())
        self.assertEqual(self.item()["status"], "pending")

    def test_non_check_agent_unchanged(self):
        self.write_ledger({"t1": {"id": "t1", "status": "pending"}})
        self.setup_task()
        self.stop("", agent="research",
                  transcript=self.transcript("SUBTASK: t1\nCHECK-MODE: review abc1234"))
        it = self.item()
        self.assertEqual(it["status"], "completed")
        self.assertNotIn("verdict=", it["evidence"])


class TestResume(Base):
    def test_resume_closes_latest_subtask(self):
        self.write_ledger({"t1": {"id": "t1", "status": "completed", "agent_calls": {"a1": 3},
                                  "actual_calls": 3},
                           "t2": {"id": "t2", "status": "pending"}})
        self.stop("SUBTASK: t1", ncalls=5, extra=resume_records())
        t2 = self.item("t2")
        self.assertEqual(t2["status"], "completed")
        self.assertEqual(t2["agent_calls"], {"a1": 5})
        t1 = self.item("t1")
        self.assertEqual(t1["agent_calls"], {"a1": 3})
        self.assertEqual(t1["actual_calls"], 3)

    def test_tool_result_subtask_ignored(self):
        self.write_ledger({"t1": {"id": "t1", "status": "pending"},
                           "t2": {"id": "t2", "status": "pending"}})
        self.stop("SUBTASK: t1", ncalls=2,
                  extra=[tool_result("SUBTASK: t2", False)])
        self.assertEqual(self.item("t1")["status"], "completed")
        self.assertEqual(self.item("t2"), {"id": "t2", "status": "pending"})

    def test_no_resume_uses_first_prompt(self):
        self.write_ledger({"t1": {"id": "t1", "status": "pending"},
                           "t2": {"id": "t2", "status": "pending"}})
        self.stop("SUBTASK: t1", ncalls=2,
                  extra=resume_records("plain follow-up, no ledger line"))
        self.assertEqual(self.item("t1")["status"], "completed")
        self.assertEqual(self.item("t2"), {"id": "t2", "status": "pending"})

    def test_resumed_check_needs_new_verdict(self):
        helper = TestAutocloseCheckVerdict()
        helper.root, helper.ledger = self.root, self.ledger
        helper.setup_task({"mode": "review", "sha": "abcdef1234567890", "verdict": "clear",
                           "ts": "2022-01-01T00:00:00+00:00"})
        self.write_ledger({"t1": {"id": "t1", "status": "completed"},
                           "t2": {"id": "t2", "status": "pending"}})
        tp = helper.transcript("SUBTASK: t1\nCHECK-MODE: review abc1234")
        with open(tp, "a", encoding="utf-8") as f:
            for rec in resume_records(RESUME_TEXT + "\nCHECK-MODE: review abc1234"):
                f.write(json.dumps(rec) + "\n")
        # the only verdict predates the resume: held
        os.makedirs(os.path.join(self.root, "telemetry_local"), exist_ok=True)
        env = _base_env(CLAUDE_PROJECT_DIR=self.root, LAIATH_SUBTASKS_FILE=self.ledger)
        payload = {"agent_type": "check", "agent_id": "a1", "agent_transcript_path": tp,
                   "last_assistant_message": "done"}
        r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), text=True,
                           capture_output=True, env=env)
        # HOOK-CHANGE-TRIAGE hook-message-contract: subtask-autoclose.py replaced the AUTOCLOSE-HELD systemMessage by record_note held:NO-VERDICT; failure was "AUTOCLOSE-HELD t2 NO-VERDICT" not in stdout;
        # verdict: TEST-WRONG (the stdout text was user-only wording, now silent); evidence: SID-009 M3/M4, subtask-autoclose.py record_note held;
        # action: assertion reads the note key and the item id prefix.
        self.assertEqual(r.stdout.strip(), "")
        self.assertTrue(any(n["key"] == "held:NO-VERDICT" and n["detail"].startswith("t2") for n in self.notes()), self.notes())
        self.assertEqual(self.item("t2")["status"], "pending")
        # a verdict written after the resume closes it
        with open(os.path.join(self.root, ".laiath", "tasks", "tk", "check-verdicts.jsonl"),
                  "a", encoding="utf-8") as f:
            f.write(json.dumps({"mode": "review", "sha": "abcdef1234567890", "verdict": "clear",
                                "ts": "2030-01-01T00:00:00+00:00"}) + "\n")
        r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), text=True,
                           capture_output=True, env=env)
        self.assertEqual(r.stdout.strip(), "")
        self.assertEqual(self.item("t2")["status"], "completed")
        self.assertIn("verdict=clear", self.item("t2")["evidence"])


if __name__ == "__main__":
    unittest.main()
