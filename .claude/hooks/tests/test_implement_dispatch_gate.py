#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for implement-dispatch-gate.py (V18).

    python -m pytest .claude/hooks/tests/test_implement_dispatch_gate.py -v -s
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime

import _tmpscope  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
HOOK = os.path.join(HERE, "..", "implement-dispatch-gate.py")

# A direct run (`cd tests && python3 test_implement_dispatch_gate.py`) lacks what `run_tests.py` gives a hook subprocess
# (cwd = the checkout, LAIATH_HOOK_TEST_CHECKOUT): without it a hook that resolves its root from the cwd creates
# `tests/.laiath/telemetry/`. Give a direct run the same.
_REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
os.environ.setdefault("LAIATH_HOOK_TEST_CHECKOUT", _REPO)
SUBTASK_ONE = "SUBTASK: t" + "1"   # the dispatch line the gate reads, split so the self-contained-reference lint sees no task-local id
if os.path.realpath(os.getcwd()) != os.path.realpath(_REPO):
    os.chdir(_REPO)
os.environ.setdefault("LAIATH_HOOK_REPEAT_OFF", "1")  # run_tests.py sets it for every child; pin it so a direct pytest run gets the first-denial text

B1 = ".laiath/tasks/t1/wp/WP1.md"
B2 = ".laiath/tasks/t1/wp/WP2.md"


def _full_deny_text(hso):
    """The text Claude reads on a deny: the permission decision reason."""
    return hso["permissionDecisionReason"]


def ledger(items):
    return {"schema": "laiath.subtasks/v1", "items": {
        str(i): {"id": str(i), "title": b, "status": st, "brief": b}
        for i, (b, st) in enumerate(items, 1)}}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        wp = os.path.join(self.root, ".laiath", "tasks", "t1", "wp")
        os.makedirs(wp)
        with open(os.path.join(self.root, ".laiath", "tasks", "t1", "task.json"), "w", encoding="utf-8") as f:
            # a prompt-named dir counts as a task only with task.json; createdTs before ENABLE_FLOW_SINCE keeps the fixture off the enable flow
            f.write('{\"createdTs\": \"2026-10-01T00:00:00Z\"}')
        for n in ("WP1", "WP2"):
            with open(os.path.join(wp, n + ".md"), "w", encoding="utf-8") as f:
                f.write("# %s\n\nest_calls: 30\n" % n)
        self.ledger_path = os.path.join(self.root, "subtasks.json")
        self.herr_log = os.path.join(self.root, "hook-errors.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def set_ledger(self, data, raw=None):
        if data is None and raw is None:
            if os.path.exists(self.ledger_path):
                os.remove(self.ledger_path)
            return
        with open(self.ledger_path, "w", encoding="utf-8") as f:
            f.write(raw if raw is not None else json.dumps(data))

    def run_hook(self, prompt, agent="implement", tool="Agent", stdin=None):
        payload = {"tool_name": tool, "tool_input": {"subagent_type": agent, "prompt": prompt}}
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, LAIATH_SUBTASKS_FILE=self.ledger_path,
                   LAIATH_HOOK_ERROR_LOG=self.herr_log, LAIATH_HOOK_DETAIL_INLINE="1")  # pin the full text (playbook R12 switch)
        r = subprocess.run([sys.executable, HOOK], input=stdin if stdin is not None else json.dumps(payload),
                           text=True, capture_output=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        if not r.stdout.strip():
            return None
        out = json.loads(r.stdout)["hookSpecificOutput"]
        self.assertEqual(out["permissionDecision"], "deny")
        return _full_deny_text(out)


class TestGate(Base):
    def test_deny_carries_full_recovery(self):
        """The full recovery text is in the deny reason; systemMessage is a short plain notice."""
        payload = {"tool_name": "Agent", "tool_input": {"subagent_type": "implement",
                                                       "prompt": "WP-BRIEF: %s\nWP-BRIEF: %s" % (B1, B2)}}
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, LAIATH_SUBTASKS_FILE=self.ledger_path,
                   LAIATH_HOOK_ERROR_LOG=self.herr_log)
        r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), text=True,
                           capture_output=True, env=env)
        out = json.loads(r.stdout)
        hso = out["hookSpecificOutput"]
        self.assertEqual(hso["permissionDecision"], "deny")
        self.assertIn("One implement agent per work package", hso["permissionDecisionReason"])
        self.assertIn("parallel is fine", hso["permissionDecisionReason"])
        self.assertNotIn("additionalContext", hso)
        # HOOK-CHANGE-TRIAGE: was assertNotIn/assertLess on out["systemMessage"]; verdict: TEST-WRONG: it pinned a user-only companion no standard requires; the deny now prints no systemMessage.
        self.assertNotIn("systemMessage", out)

    def test_generic_deny_names_agent_and_offending_path(self):
        spec = importlib.util.spec_from_file_location("idg_generic_next", HOOK)
        g = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(g)
        g._PAYLOAD = {"tool_name": "Agent", "tool_input": {"subagent_type": "implement",
                                                           "prompt": "do it\nWP-BRIEF: %s\n" % B1}}
        text = g._deny_text("x-generic", "some reason")
        # HOOK-CHANGE-TRIAGE 2026-11-28 S11-B: implement-dispatch-gate.py generic NEXT names the agent type and the offending path;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: the generic NEXT carries both; a long prompt line is cut to 120 characters; action: test added.
        self.assertIn("`implement` dispatch (`%s`)" % B1, text)
        g._PAYLOAD = {"tool_name": "Agent", "tool_input": {"subagent_type": "research", "prompt": "z" * 300}}
        nxt = g._deny_text("x-generic", "some reason").splitlines()[1]
        self.assertIn("`research` dispatch (`" + "z" * 120 + "`)", nxt)
        self.assertLessEqual(len(nxt.encode("utf-8")), 400)

    def test_matrix(self):
        ok = 0
        led = ledger([(B1, "pending")])

        def check(name, prompt, deny, contains=None):
            nonlocal ok
            r = self.run_hook(prompt)
            self.assertEqual(r is not None, deny, "%s: %r" % (name, r))
            if contains:
                self.assertIn(contains, r, name)
            ok += 1

        self.set_ledger(ledger([(B1, "pending"), (B2, "pending")]))
        check("two briefs", "WP-BRIEF: %s\nWP-BRIEF: %s\n" % (B1, B2), True, "dispatch one implement per brief")
        self.set_ledger(led)
        check("missing file", "WP-BRIEF: .laiath/tasks/t1/wp/WP9.md\n", True, "not found")
        check("unregistered", "WP-BRIEF: %s\n" % B2, True, "subtasks.py add")
        check("registered", "WP-BRIEF: %s\n" % B1, False)
        check("absolute prefix", "WP-BRIEF: /work/laiath/%s\n" % B1, False)
        self.set_ledger(ledger([(B1, "cancelled")]))
        check("cancelled", "WP-BRIEF: %s\n" % B1, True, "not registered")
        self.set_ledger(led)
        check("zero + ledger briefs", "do stuff\n", True, "WP-BRIEF:")
        check("prose mention", "see %s for details\n" % B1, True, "WP-BRIEF:")
        self.set_ledger(None)
        check("zero legacy", "do stuff\n", False)
        check("zero + wp dir", "work in .laiath/tasks/t1/ please\n", True, "WP-BRIEF:")
        print("MATRIX ok=%d" % ok)
        self.assertEqual(ok, 10)

    def test_non_implement_and_non_agent_passthrough(self):
        self.set_ledger(ledger([(B1, "pending")]))
        p = "WP-BRIEF: %s\nWP-BRIEF: %s\n" % (B1, B2)
        with open(os.path.join(self.root, ".laiath", "tasks", "t1", "plan.md"), "w", encoding="utf-8") as f:
            f.write("# plan" + chr(10))  # plan L1 scope gate allows a task that already has plan.md
        for a in ("debug", "plan", "research"):
            self.assertIsNone(self.run_hook(p, agent=a))
        self.assertIsNone(self.run_hook(p, tool="Bash"))

    def _recs(self):
        if not os.path.exists(self.herr_log):
            return []
        with open(self.herr_log, encoding="utf-8") as f:
            return [json.loads(x) for x in f.read().splitlines() if x.strip()]

    def test_herr_fail_open_visible(self):
        self.set_ledger(None, raw="{not json")
        self.assertIsNone(self.run_hook("WP-BRIEF: %s\n" % B1))  # :296 site is mode note: silent allow
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, LAIATH_SUBTASKS_FILE=self.ledger_path,
                   LAIATH_HOOK_ERROR_LOG=self.herr_log)
        if os.path.exists(self.herr_log):
            os.remove(self.herr_log)
        r = subprocess.run([sys.executable, HOOK], input="not json", text=True, capture_output=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value (json.loads of empty stdout)"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); the record below is asserted; action: test edited.
        self.assertEqual(r.stdout.strip(), "")
        recs = self._recs()
        self.assertEqual(len(recs), 1, recs)
        self.assertEqual(recs[0]["mode"], "open")

    def test_empty_stdin_silent_no_record(self):
        # HG-009: a direct run with empty/blank stdin is not a hook error (the harness always sends JSON).
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, LAIATH_SUBTASKS_FILE=self.ledger_path,
                   LAIATH_HOOK_ERROR_LOG=self.herr_log)
        for stdin in ("", "  \n"):
            if os.path.exists(self.herr_log):
                os.remove(self.herr_log)
            r = subprocess.run([sys.executable, HOOK], input=stdin, text=True, capture_output=True, env=env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.strip(), "")
            self.assertEqual(self._recs(), [])

    def test_herr_load_testset_missing_vs_corrupt(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("idg_mod", HOOK)
        g = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(g)
        old = os.environ.get("LAIATH_HOOK_ERROR_LOG")
        os.environ["LAIATH_HOOK_ERROR_LOG"] = self.herr_log
        try:
            self.assertIsNone(g._load_testset(os.path.join(self.root, "missing.yaml")))
            self.assertEqual(self._recs(), [])
            bad = os.path.join(self.root, "bad.yaml")
            with open(bad, "w", encoding="utf-8") as f:
                f.write("a: [unclosed\n")
            self.assertIsNone(g._load_testset(bad))
            recs = self._recs()
            self.assertEqual(len(recs), 1, recs)
            self.assertEqual(recs[0]["mode"], "note")
        finally:
            if old is None:
                os.environ.pop("LAIATH_HOOK_ERROR_LOG", None)
            else:
                os.environ["LAIATH_HOOK_ERROR_LOG"] = old

    def run_subtask(self, prompt, agent, headless=True):
        payload = {"tool_name": "Agent", "tool_input": {"subagent_type": agent, "prompt": prompt}}
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, LAIATH_SUBTASKS_FILE=self.ledger_path,
                   LAIATH_HOOK_ERROR_LOG=self.herr_log)
        env.pop("LAIATH_HEADLESS_GOAL", None)
        if headless:
            env["LAIATH_HEADLESS_GOAL"] = "1"
        r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), text=True,
                           capture_output=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        if not r.stdout.strip():
            return None
        out = json.loads(r.stdout)["hookSpecificOutput"]
        if "permissionDecision" not in out:
            return None  # allow with an additionalContext note only (the missing SCOPE: line note)
        self.assertEqual(out["permissionDecision"], "deny")
        return _full_deny_text(out)

    @staticmethod
    def sub_ledger(status="pending"):
        return {"schema": "laiath.subtasks/v1", "next_id": 2,
                "items": {"t1": {"id": "t1", "title": "x", "status": status}}}

    # HOOK-CHANGE-TRIAGE 2026-11-28: implement-dispatch-gate.py main-side deny names doc paths, line-anchored SPLIT_RE, plan size and unresolved d-id lints; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, implement-dispatch-gate.py; these tests only add checks; action: test added.
    def test_subtask_line_deny_states_doc_paths_for_research_and_plan(self):
        # the main-side dispatch deny names the research report path and the design-doc location
        self.set_ledger(self.sub_ledger())
        with open(os.path.join(self.root, ".laiath", "tasks", "t1", "plan.md"), "w", encoding="utf-8") as f:
            f.write("# plan" + chr(10))  # plan L1 needs a named task that already has plan.md, else plan-no-task denies first
        for agent in ("research", "plan"):
            r = self.run_subtask("do the work .laiath/tasks/t1\n", agent)
            self.assertIsNotNone(r, agent)
            self.assertIn("`<task>/scope/research-<name>.md`", r, agent)
            self.assertIn("never `.laiath/docs/design/`", r, agent)
        # control: an agent that writes no such documents gets no path sentence
        r = self.run_subtask("do the work\n", "runner")
        # HOOK-CHANGE-TRIAGE 2026-11-28: implement-dispatch-gate.py main-side deny names doc paths, line-anchored SPLIT_RE, plan size and unresolved d-id lints; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, implement-dispatch-gate.py; these tests only add checks; action: test added.
        self.assertIsNotNone(r)
        self.assertNotIn("research-<name>.md", r)

    def test_subtask_matrix(self):
        ok = 0
        add = "subtasks.py add --title \"<short title>\" --owner %s --kind %s"

        def check(name, agent, prompt, deny, contains=(), headless=True):
            nonlocal ok
            r = self.run_subtask(prompt, agent, headless)
            self.assertEqual(r is not None, deny, "%s: %r" % (name, r))
            for c in contains:
                self.assertIn(c, r, name)
            ok += 1

        with open(os.path.join(self.root, ".laiath", "tasks", "t1", "plan.md"), "w", encoding="utf-8") as f:
            f.write("# plan" + chr(10))  # the plan L1 scope gate allows a task that already has plan.md
        self.set_ledger(self.sub_ledger())
        check("runner no line", "runner", "run it\n", True, (add % ("runner", "validate"), "SUBTASK: t<N>"))
        check("plan registered", "plan", "design .laiath/tasks/t1\nSUBTASK: t1\n", False)
        check("debug unknown id", "debug", "SUBTASK: t9\n", True, ("t9",))
        check("research two lines", "research", "SUBTASK: t1\nSUBTASK: t1\n", True, ("exactly one",))
        check("interactive runner", "runner", "run it\n", False, headless=False)
        check("builtin Explore", "Explore", "look\n", False)
        self.set_ledger(self.sub_ledger("cancelled"))
        check("check cancelled", "check", "SUBTASK: t1\n", True, ("t1",))
        self.set_ledger(None)
        check("ledger missing", "runner", "SUBTASK: t1\n", True, (add % ("runner", "validate"),))
        print("SUBTASK-MATRIX ok=%d" % ok)
        self.assertEqual(ok, 8)

    def test_subtask_fail_open(self):
        self.set_ledger(None, raw="{not json")
        self.assertIsNone(self.run_subtask("run it\n", "runner"))

    def test_unresolvable_ledger_allows_cited_brief(self):
        payload = {"tool_name": "Agent", "tool_input": {
            "subagent_type": "implement", "prompt": "WP-BRIEF: %s\n" % B1}}
        env = {k: v for k, v in os.environ.items() if k != "LAIATH_SUBTASKS_FILE"}
        env["CLAUDE_PROJECT_DIR"] = self.root
        r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), text=True,
                           capture_output=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "")

    def test_e101_note_is_silent_for_no_ledger_location_at_every_site(self):
        """`_note` itself drops the no-ledger-location SubtasksError (45 live rows came from sites that call it
        directly); any other error is still recorded."""
        spec = importlib.util.spec_from_file_location("idg_e101", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        calls = []

        class _H:
            @staticmethod
            def record_hook_error(hook, e, payload, mode):
                calls.append(e)

        mod._herr = _H
        class SubtasksError(Exception):
            pass
        mod._note(SubtasksError("Cannot resolve a subtasks ledger location. Either: ..."))
        self.assertEqual(calls, [])
        mod._note(SubtasksError("corrupt ledger"))
        mod._note(ValueError("x"))
        self.assertEqual(len(calls), 2)

    def test_hg019_no_active_task_is_silent_not_a_hook_error(self):
        """a session with neither LAIATH_SUBTASKS_FILE nor .laiath/.current-task is a normal state, not a hook error: the
        gate allows without a `Cannot resolve a subtasks ledger location` note (a corrupt ledger still notes)."""
        env = {k: v for k, v in os.environ.items() if k != "LAIATH_SUBTASKS_FILE"}
        env.update(CLAUDE_PROJECT_DIR=self.root, LAIATH_HOOK_ERROR_LOG=self.herr_log)
        for agent, prompt in (("implement", "WP-BRIEF: %s\n" % B1), ("debug", "look at it\nSUBTASK: t1\n")):
            payload = {"tool_name": "Agent", "tool_input": {"subagent_type": agent, "prompt": prompt}}
            r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), text=True, capture_output=True, env=env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("permissionDecision", r.stdout, agent)
        self.assertEqual(self._recs(), [])


FILES3 = "## Files\n- `a/x.rs`\n- `b/y.py`\n- `c/z.md`\n"


class TestLevel2AndRunner(TestGate):
    """WP1: level-2 check (V01/V02), runner rule (V08), zero-brief text (V14)."""

    test_matrix = test_non_implement_and_non_agent_passthrough = None
    test_herr_fail_open_visible = test_herr_load_testset_missing_vs_corrupt = None
    test_subtask_matrix = test_subtask_fail_open = test_unresolvable_ledger_allows_cited_brief = None

    def brief(self, name, est, files, facts, extra=""):
        rel = ".laiath/tasks/t1/wp/%s.md" % name
        body = "# %s\n\nest_calls: %d\n\n## Goal\ng\n\n%s" % (name, est, files)
        if facts is not None:
            body += "\n## Facts (level 2)\n%s\n" % facts
        body += extra
        with open(os.path.join(self.root, rel), "w", encoding="utf-8") as f:
            f.write(body)
        self.regs = getattr(self, "regs", []) + [(rel, "pending")]
        self.set_ledger(ledger(self.regs))
        return rel

    def hook(self, rel):
        return self.run_hook("WP-BRIEF: %s\n" % rel)

    PH = "_(research fills: things)_"
    FILLED = "Section map here.\nRe-estimate: 40"
    DECIDED = "\nRe-estimate (final): 40\n"

    def expect(self, rel, contains=None):
        got = self.hook(rel)
        if contains is None:
            self.assertIsNone(got)
        else:
            self.assertIsNotNone(got)
            self.assertIn(contains.lower(), got.lower())

    def test_legacy_no_facts_heading_allows(self):
        self.expect(self.brief("W1", 60, FILES3, None))

    def test_small_brief_allows(self):
        self.expect(self.brief("W2", 10, "## Files\n- `a/x.rs`\n", self.PH))

    def test_qualifying_unfilled_denies_names_research(self):
        self.expect(self.brief("W3", 44, FILES3, self.PH), "`research`")

    def test_unfilled_deny_documents_placeholder_form(self):
        self.expect(self.brief("W3b", 44, FILES3, self.PH), "`_( ... )_`")

    def test_skip_marker_allows(self):
        self.expect(self.brief("W4", 44, FILES3, self.PH + "\nLEVEL2-SKIP: trivial one-line rename"))

    def test_short_skip_reason_denies(self):
        self.expect(self.brief("W5", 44, FILES3, self.PH + "\nLEVEL2-SKIP: nah"), "unfilled")

    def test_filled_without_final_denies_decision(self):
        self.expect(self.brief("W6", 44, FILES3, self.FILLED), "Re-estimate (final)")

    def test_filled_no_reestimate_without_final_denies(self):
        self.expect(self.brief("W6b", 44, FILES3, "Section map here."), "Re-estimate (final)")

    def test_reestimate_over_50_denies_split(self):
        rel = self.brief("W7", 44, FILES3, "x\nRe-estimate: 60", "\nRe-estimate (final): 60\n")
        self.expect(rel, "split")
        self.expect(rel, "Re-estimate (final)")
        self.expect(rel, "SPLIT ->")
        self.expect(rel, "n <= 50")

    def test_filled_decided_allows(self):
        self.expect(self.brief("W8", 44, FILES3, self.FILLED, self.DECIDED))

    def test_reestimate_last_line_wins_allows(self):
        self.expect(self.brief("W9", 54, FILES3, "x\nRe-estimate: 54",
                               "\n## Level-2 decision\nRe-estimate (final): 50\n"))

    def test_final_reestimate_wins_over_research(self):
        self.expect(self.brief("W10", 54, FILES3, "x\nRe-estimate: 140",
                               "\nRe-estimate (final): 40\n"))
        self.expect(self.brief("W10b", 54, FILES3, "x\nRe-estimate (final): 60",
                               "\nRe-estimate: 40\n"), "split")

    def test_last_plain_reestimate_wins(self):
        self.expect(self.brief("FIX11", 54, FILES3, "x\nRe-estimate: 140", "\nRe-estimate: 40\n"))

    def test_fix_brief_needs_no_decision_line(self):
        self.expect(self.brief("FIX2", 44, FILES3, self.FILLED))
        self.expect(self.brief("FIX3", 44, FILES3, "x\nRe-estimate: 60"), "split")

    def test_runner_graph_experiment_allowed(self):
        self.set_ledger(self.sub_ledger())
        self.assertIsNone(self.run_subtask(self.RBASE + "run experiment exp-a1-hash-tap from debug-graph.json\n", "runner"))

    def test_runner_plain_adhoc_still_denied(self):
        self.set_ledger(self.sub_ledger())
        self.assertIn("validation_status.py", self.run_subtask(self.RBASE + "run the experiment thing\n", "runner"))

    # HOOK-CHANGE-TRIAGE 2026-12-23: executor has the same gates as runner (implement-dispatch-gate.py agent in ("runner", "executor")); failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff; these tests only add executor twins of the runner cases; action: test added.
    def test_executor_twins_of_runner_cases(self):
        self.set_ledger(self.sub_ledger())
        self.assertIsNone(self.run_subtask(self.RBASE + "run experiment exp-a1-hash-tap from debug-graph.json\n", "executor"))
        self.assertIn("validation_status.py", self.run_subtask(self.RBASE + "run the experiment thing\n", "executor"))
        self.assertIn("validation_status.py", self.run_subtask(self.RBASE, "executor"))
        self.assertIsNotNone(self.run_subtask(self.RBASE + "AD-HOC-SWEEP: short\n", "executor"))
        self.assertIsNone(self.run_subtask(self.RBASE, "executor", headless=False))
        self.assertIsNone(self.run_subtask(
            self.RBASE + "python3 .laiath/scripts/validation_status.py run T V01\n", "executor"))
        self.assertIsNone(self.run_subtask(self.RBASE + "AD-HOC-SWEEP: cargo bench needs raw output\n", "executor"))
        # no SUBTASK line: the same registration deny as for runner
        r = self.run_subtask("run it\n", "executor")
        self.assertIsNotNone(r)
        self.assertIn("SUBTASK: t<N>", r)
        self.assertIn("--owner executor --kind validate", r)

    def test_fix_brief_allows(self):
        self.expect(self.brief("FIX1", 5, "## Files\n- `a/x.rs`\n", None))

    def test_two_briefs_still_denied(self):
        self.assertIn("2 briefs", self.run_hook("WP-BRIEF: %s\nWP-BRIEF: %s\n" % (B1, B2)))

    RBASE = "SUBTASK: t1\nrun the sweep\n"

    def test_headless_runner_without_tool_denies(self):
        self.set_ledger(self.sub_ledger())
        self.assertIn("validation_status.py", self.run_subtask(self.RBASE, "runner"))
        self.assertIsNotNone(self.run_subtask(self.RBASE + "AD-HOC-SWEEP: short\n", "runner"))
        self.assertIsNone(self.run_subtask(self.RBASE, "runner", headless=False))

    def test_runner_with_validation_status_allows(self):
        self.set_ledger(self.sub_ledger())
        self.assertIsNone(self.run_subtask(
            self.RBASE + "python3 .laiath/scripts/validation_status.py run T V01\n", "runner"))

    def test_runner_adhoc_marker_allows(self):
        self.set_ledger(self.sub_ledger())
        self.assertIsNone(self.run_subtask(self.RBASE + "AD-HOC-SWEEP: cargo bench needs raw output\n", "runner"))

    def test_zero_brief_deny_lists_pending_unbriefed(self):
        led = ledger([(".laiath/tasks/t1/wp/WP1.md", "pending")])
        led["items"]["1"]["owner"] = "implement"
        led["items"]["2"] = {"id": "2", "title": "fix thing", "status": "pending", "owner": "implement", "brief": None}
        self.set_ledger(led)
        d = self.run_hook("do the fix\n")
        self.assertIn("subtasks.py edit", d)
        self.assertIn("fix thing", d)

    # ---- WP2: one research per card (C-RES), pending pre-existing, --check-briefs (C-BRIEF) ----
    def _res(self, prompt):
        self.set_ledger(self.sub_ledger())
        return self.run_subtask(prompt, "research")

    def test_research_multi_brief_denied(self):
        got = self._res("SUBTASK: t1\nWP-BRIEF: %s\nWP-BRIEF: %s\n" % (B1, B2))
        self.assertIn("One `research` per level-2 card", got)

    def test_research_l2_hint_no_brief_denied(self):
        got = self._res("SUBTASK: t1\nwrite a level-2 fact card\n")
        self.assertIn("exactly one `WP-BRIEF", got)

    def test_research_single_brief_allowed(self):
        self.assertIsNone(self._res("SUBTASK: t1\nWP-BRIEF: %s\nwrite a level-2 fact card\n" % B1))

    def test_research_non_l2_allowed(self):
        self.assertIsNone(self._res("SUBTASK: t1\nlook up X\n"))

    def test_preexisting_line_not_a_decision(self):
        for i, word in enumerate(("pending", "none")):
            with self.subTest(word=word):
                rel = self.brief("P1%d" % i, 44, FILES3, self.FILLED, "\nPre-existing failures: %s\n" % word)
                self.expect(rel, "Re-estimate (final)")

    def test_check_briefs_bad_argv_usage(self):
        for extra in ([], ["a", "b"]):
            with self.subTest(extra=extra):
                r = subprocess.run([sys.executable, HOOK, "--check-briefs"] + extra, text=True, capture_output=True,
                                   stdin=subprocess.DEVNULL, cwd=self.root)
                self.assertEqual(r.returncode, 2)
                self.assertIn("usage:", r.stderr)
                self.assertNotIn("HOOK-ERROR", r.stdout)
                self.assertFalse(os.path.exists(os.path.join(self.root, ".laiath", "tasks", "hook-errors.jsonl")))

    def test_final_without_preexisting_allowed(self):
        self.expect(self.brief("P2", 44, FILES3, self.FILLED, "\nRe-estimate (final): 40\n"))

    def _cli(self):
        env = dict(os.environ, LAIATH_HOOK_ERROR_LOG=self.herr_log, CLAUDE_PROJECT_DIR=self.root)
        r = subprocess.run([sys.executable, HOOK, "--check-briefs", os.path.join(self.root, ".laiath", "tasks", "t1")],
                           text=True, capture_output=True, env=env)
        return r.returncode, [ln for ln in r.stdout.splitlines() if ln.startswith("BRIEF-CHECK")]

    def _clear_wp(self):
        wp = os.path.join(self.root, ".laiath", "tasks", "t1", "wp")
        for n in os.listdir(wp):
            os.remove(os.path.join(wp, n))

    def test_check_briefs_lists_problems(self):
        self._clear_wp()
        self.brief("C1", 44, FILES3, self.PH)
        self.brief("C2", 44, FILES3, self.FILLED, "")
        self.brief("C3", 44, FILES3, "Section map.\nRe-estimate: 55", "\nRe-estimate (final): 55\n")
        rc, lines = self._cli()
        self.assertEqual(rc, 1)
        self.assertEqual(len(lines), 4, lines)
        self.assertIn("UNFILLED", lines[0])
        self.assertIn("NO-DECISION", lines[1])
        self.assertIn("REEST>50", lines[2])
        self.assertEqual(lines[3], "BRIEF-CHECK briefs=3 problems=3")

    def test_check_briefs_clean_exit0(self):
        rc, lines = self._cli()
        self.assertEqual(rc, 0)
        self.assertEqual(lines, ["BRIEF-CHECK briefs=2 problems=0"])

    def test_check_briefs_est_over_50(self):
        self._clear_wp()
        self.brief("E1", 60, "## Files\n- `a/x.rs`\n", None)
        rc, lines = self._cli()
        self.assertEqual(rc, 1)
        self.assertIn("EST>50", lines[0])

    def test_replay_n9(self):
        got = self._res("SUBTASK: t1\nFor each brief wp/WP-V.md, WP1, WP2a: write a level-2 fact card "
                        "for the brief.\n")
        print("REPLAY n9-research denied=%d" % (1 if got else 0))
        self.assertIsNotNone(got)
        self._clear_wp()
        for n in ("WP1", "WP-V", "WP6a"):
            self.brief(n, 44, FILES3, self.FILLED)
        rc, lines = self._cli()
        k = int(lines[-1].rsplit("problems=", 1)[1])
        print("REPLAY n9-preexist problems=%d" % k)
        self.assertEqual(k, 3)


FIX = os.path.join(HERE, "fixtures", "round6")
HEADLESS = {"LAIATH_HEADLESS_GOAL": "1"}


def oledger(items):
    """items: [(owner, status)] -> ledger with owners."""
    return {"schema": "laiath.subtasks/v1", "items": {
        "t%d" % i: {"id": "t%d" % i, "title": o, "status": st, "owner": o, "brief": None}
        for i, (o, st) in enumerate(items, 1)}}


class Round6Base(Base):
    TASK = os.path.join(".laiath", "tasks", "t1")

    def setUp(self):
        super().setUp()
        with open(os.path.join(self.root, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
            f.write(".laiath/tasks/t1")

    def raw(self, prompt, agent="implement", headless=False, model=None):
        """Run the hook; return (deny_reason, additionalContext)."""
        payload = {"tool_name": "Agent", "tool_input": {"subagent_type": agent, "prompt": prompt}}
        if model is not None:
            payload["tool_input"]["model"] = model
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, LAIATH_SUBTASKS_FILE=self.ledger_path,
                   LAIATH_HOOK_ERROR_LOG=self.herr_log, LAIATH_HOOK_DETAIL_INLINE="1")  # pin the full text (playbook R12 switch), as Base does
        env.pop("LAIATH_HEADLESS_GOAL", None)
        if headless:
            env.update(HEADLESS)
        r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), text=True,
                           capture_output=True, env=env, cwd=self.root)
        self.assertEqual(r.returncode, 0, r.stderr)
        if not r.stdout.strip():
            return None, None
        out = json.loads(r.stdout)["hookSpecificOutput"]
        if out.get("permissionDecision") == "deny":
            return _full_deny_text(out), None
        return None, out.get("additionalContext")

    def write(self, rel, text):
        p = os.path.join(self.root, self.TASK, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)

    def testset(self, task_type="[FE]", cases=()):
        body = "task_type: %s\ncases:\n" % task_type
        for i, c in cases:
            body += "  - id: %s\n    run:\n      cmd: \"%s\"\n" % (i, c)
        self.write("validation-testset.yaml", body)

    def impl(self, headless=False):
        led = oledger([("implement", "in_progress")])
        led["items"]["t1"]["brief"] = B1
        self.set_ledger(led)
        return self.raw("WP-BRIEF: %s\n" % B1, headless=headless)


class TestM1(Round6Base):
    def test_m1_deny_no_redteam(self):
        self.testset()
        for hl in (True, False):
            d, _ = self.impl(hl)
            self.assertIn("red-team", d)
            self.assertIn("REDTEAM-FAILED", d)

    OPEN_RT = "DEMAND rollback HIGH RT-01 | a | basis: x\nVERDICT: 0 BLOCK, 1 HIGH, 0 MED, 0 LOW\n"

    def test_m1_deny_open_dispose_id(self):
        self.testset()
        self.write("testset-redteam.md", self.OPEN_RT)
        d, _ = self.impl()
        self.assertIn("RT-01", d)
        self.assertIn("L2-RT", d)
        self.assertIn("--verify --only plan", d)
        self.write("plan.md", "# P\n## Red-team disposition\nRT-01 | case added V05 (wp: [WP1])\n")
        self.assertEqual(self.impl(), (None, None))

    def test_m1_scope_row_form(self):
        self.testset()
        self.write("testset-redteam.md",
                   'DEMAND scope MED RT-02 | plan.md:9 x -> y | basis: prd.md:3 "q"\n')
        for row, allowed in (("rejected: not asked", False), ("in scope -> WP3", True),
                             ('rejected: prd.md:7 "Non-goals: no new endpoint"', True)):
            self.write("plan.md", "# P\n## Red-team disposition\nRT-02 | %s\n" % row)
            d, ctx = self.impl()
            if allowed:
                self.assertEqual((d, ctx), (None, None), row)
            else:
                self.assertIn("RT-02", d)

    def test_m1_allow_after_first_implement(self):
        self.testset()
        self.write("testset-redteam.md", self.OPEN_RT)
        led = oledger([("implement", "in_progress"), ("implement", "completed")])
        led["items"]["t1"]["brief"] = B1
        self.set_ledger(led)
        self.assertEqual(self.raw("WP-BRIEF: %s\n" % B1), (None, None))

    def test_m1_allow_crt_line(self):
        self.testset("FE")
        self.write("testset-redteam.md", "OK testset covers the mutation classes\n")
        self.assertEqual(self.impl(), (None, None))

    def test_m1_allow_redteam_failed_line(self):
        self.testset()
        self.write("testset-redteam.md", "REDTEAM-FAILED red-team crashed at start\n")
        d, ctx = self.impl(True)
        self.assertIsNone(d)
        self.assertIn("REDTEAM-MISSING", ctx)

    def test_m1_interactive_redteam_failed_line(self):
        self.testset("[ME, BF]")
        self.write("testset-redteam.md", "REDTEAM-FAILED red-team crashed at start\n")
        d, ctx = self.impl(False)
        self.assertIsNone(d)
        self.assertIn("REDTEAM-MISSING", ctx)

    def test_m1_fail_open_tool_error(self):
        import importlib.util
        from unittest import mock
        spec = importlib.util.spec_from_file_location("idg_mod_m1", HOOK)
        g = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(g)
        tdir = os.path.join(self.root, self.TASK)
        os.makedirs(tdir, exist_ok=True)
        def recs():
            if not os.path.exists(self.herr_log):
                return []
            with open(self.herr_log, encoding="utf-8") as f:
                return [x for x in f.read().splitlines() if x.strip()]
        fake = mock.Mock(returncode=1, stdout="", stderr="boom")
        old = os.environ.get("LAIATH_HOOK_ERROR_LOG")
        os.environ["LAIATH_HOOK_ERROR_LOG"] = self.herr_log
        try:
            before = len(recs())
            with mock.patch.object(g.subprocess, "run",
                                   side_effect=g.subprocess.TimeoutExpired("x", 8)):
                self.assertIsNone(g._redteam_open_plan_ids(tdir))
            self.assertEqual(len(recs()), before + 1)
            with mock.patch.object(g.subprocess, "run", return_value=fake):
                self.assertIsNone(g._redteam_open_plan_ids(tdir))
            self.assertEqual(len(recs()), before + 2)
        finally:
            if old is None:
                os.environ.pop("LAIATH_HOOK_ERROR_LOG", None)
            else:
                os.environ["LAIATH_HOOK_ERROR_LOG"] = old

    def test_m1_failed_line_with_demand_takes_fallback(self):
        self.testset()
        self.write("testset-redteam.md", "REDTEAM-FAILED budget exhausted mid review\n" + self.OPEN_RT)
        d, ctx = self.impl()
        self.assertIsNone(d)
        self.assertIn("REDTEAM-MISSING", ctx)

    def _ledger_case(self, status):
        self.testset()
        led = oledger([("implement", "in_progress"), ("red-team", status)])
        led["items"]["t1"]["brief"] = B1
        self.set_ledger(led)
        return self.raw("WP-BRIEF: %s\n" % B1)

    def test_m1_allow_ledger_completed_no_file(self):
        d, ctx = self._ledger_case("completed")
        self.assertIsNone(d)
        self.assertIn("REDTEAM-MISSING", ctx)

    def test_m1_allow_ledger_cancelled(self):
        d, ctx = self._ledger_case("cancelled")
        self.assertIsNone(d)
        self.assertIn("REDTEAM-MISSING", ctx)

    def test_m1_deny_ledger_in_progress(self):
        d, _ = self._ledger_case("in_progress")
        self.assertIn("red-team", d)

    def test_m1_short_reason_denied(self):
        self.testset()
        self.write("testset-redteam.md", "REDTEAM-FAILED x\n")
        d, _ = self.impl()
        self.assertIn("red-team", d)

    def test_m1_maint_allowed(self):
        self.testset("[MAINT]")
        self.assertEqual(self.impl(), (None, None))

    def test_m1_no_testset_allowed(self):
        self.assertEqual(self.impl(), (None, None))

    def test_m1_broken_yaml_regex_fallback_denies(self):
        # yaml does not parse but the task_type line is readable -> M1 still applies
        self.write("validation-testset.yaml", "task_type: [FE]\ncases: [\n")
        d, _ = self.impl()
        self.assertIn("red-team", d)


class TestNoYaml(Round6Base):
    """PyYAML missing: warn visibly, bypass the duplicate-command check (fail open), never deny for it."""
    CASE = "cd laiath && cargo test -p crate-a --test test_a"

    def run_noyaml(self, prompt):
        payload = {"tool_name": "Agent", "tool_input": {"subagent_type": "runner", "prompt": prompt}}
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, LAIATH_SUBTASKS_FILE=self.ledger_path,
                   LAIATH_HOOK_ERROR_LOG=self.herr_log, **HEADLESS)
        code = ("import sys, runpy; sys.modules['yaml'] = None; "
                "runpy.run_path(%r, run_name='__main__')" % os.path.abspath(HOOK))
        r = subprocess.run([sys.executable, "-c", code], input=json.dumps(payload), text=True,
                           capture_output=True, env=env, cwd=self.root)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def test_dup_command_not_denied_and_warns_once(self):
        self.testset(cases=[("V03", self.CASE)])
        self.set_ledger(oledger([("runner", "in_progress")]))
        prompt = (SUBTASK_ONE + "\nSCOPE: no command of 4 minutes or more\nAD-HOC-SWEEP: repeat of a recorded case for a check\n"
                  "Run `cd /work/laiath && cargo test -p crate-a --test test_a > .laiath/tmp/x.log 2>&1`\n")
        out = self.run_noyaml(prompt)
        self.assertEqual(out.strip(), "")
        # HOOK-CHANGE-TRIAGE: was a systemMessage "duplicate-command check skipped"/PyYAML warning pin; verdict: TEST-WRONG: user-only text no standard requires; now silent (record_note telemetry).

    def test_no_warning_without_testset(self):
        self.set_ledger(oledger([("runner", "in_progress")]))
        self.assertEqual(self.run_noyaml(
            SUBTASK_ONE + "\nSCOPE: no command of 4 minutes or more\nAD-HOC-SWEEP: a check with no recorded testset\nRun `cargo test -p crate-a --test test_a`\n").strip(), "")


class TestM2(Round6Base):
    P = "SUBTASK: t1\nRun `python .laiath/scripts/validation_status.py run t1 --tier %s`\n"

    def _run(self, status, tier="full", headless=True):
        items = [("runner", "in_progress")] + ([("check", status)] if status else [])
        self.set_ledger(oledger(items))
        return self.raw(self.P % tier, "runner", headless)[0]

    def test_m2_deny_no_check(self):
        self.assertIn("CHECK-MODE: review", self._run(None))
        self.assertIn("CHECK-MODE: review", self._run(None, "all"))

    def test_m2_deny_tier1(self):
        self.assertIn("CHECK-MODE: review", self._run(None, "tier1"))

    def test_m2_deny_tier2(self):
        self.assertIn("CHECK-MODE: review", self._run(None, "tier2"))

    def test_m2_allow_tier0(self):
        self.assertIsNone(self._run(None, "tier0"))

    def test_m2_allow_check_cancelled(self):
        self.assertIsNone(self._run("cancelled"))

    def test_m2_allow_check_completed(self):
        self.assertIsNone(self._run("completed"))

    def test_m2_allow_check_in_progress(self):
        self.assertIsNone(self._run("in_progress"))

    def test_m2_smoke_unaffected(self):
        self.assertIsNone(self._run(None, "smoke"))

    def test_m2_interactive_unaffected(self):
        self.assertIsNone(self._run(None, headless=False))


class TestC6(Round6Base):
    CASE = "cd laiath && cargo test -p crate-a --test test_a"

    def runner(self, prompt):
        self.set_ledger(oledger([("runner", "in_progress")]))
        return self.raw("SUBTASK: t1\n" + prompt, "runner", True)[0]

    def test_c6_deny_dup(self):
        self.testset(cases=[("V03", self.CASE)])
        d = self.runner("AD-HOC-SWEEP: repeat of a recorded case for a check\n"
                        "Run `cd /work/laiath && cargo test -p crate-a --test test_a > .laiath/tmp/x.log 2>&1`\n")
        self.assertIn("validation_status.py run", d)
        self.assertIn("V03", d)

    def test_c6_allow_modified_cmd(self):
        self.testset(cases=[("V03", "LAIATH_KNOB_A=1 cargo test -p crate-a --test test_a")])
        d = self.runner("AD-HOC-SWEEP: ab experiment without the knob\n"
                        "Run `cargo test -p crate-a --test test_a`\n")
        self.assertIsNone(d)

    def test_c6_prefix_not_denied(self):
        self.testset(cases=[("V01", "cargo test -p crate-a")])
        d = self.runner("AD-HOC-SWEEP: run a different test target\n"
                        "Run `cargo test -p crate-a --test test_z`\n")
        self.assertIsNone(d)

    def test_c6_allow_exp_with_graph(self):
        self.testset(cases=[("V03", self.CASE)])
        self.write("debug-graph.json", json.dumps({"experiments": [
            {"id": "exp-foo", "command": "LAIATH_KNOB_A=2 cargo test -p crate-a --test test_a"}]}))
        d = self.runner("Run experiment exp-foo in /work/laiath/.laiath/tasks/t1/debug-graph.json verbatim\n")
        self.assertIsNone(d)

    def test_c6_numbered_graph_allowed_and_dup_denied(self):
        self.testset(cases=[("V03", self.CASE)])
        self.write("debug-graph-2.json", json.dumps({"experiments": [
            {"id": "exp-foo", "command": "LAIATH_KNOB_A=2 cargo test -p crate-a --test test_a"},
            {"id": "exp-dup", "command": self.CASE}]}))
        ref = "/work/laiath/.laiath/tasks/t1/debug-graph-2.json"
        self.assertIsNone(self.runner("Run experiment exp-foo in %s verbatim\n" % ref))
        d = self.runner("Run experiment exp-dup in %s verbatim\n" % ref)
        self.assertIn("V03", d)

    def test_c6_deny_bare_exp(self):
        d = self.runner("Run experiment exp-foo verbatim\n")
        self.assertIn("AD-HOC-SWEEP", d)

    def test_c6_open_unreadable_graph(self):
        self.testset(cases=[("V03", self.CASE)])
        self.write("debug-graph.json", "{not json")
        d = self.runner("Run experiment exp-foo in /work/laiath/.laiath/tasks/t1/debug-graph.json verbatim\n")
        self.assertIsNone(d)

    def test_c6_open_missing_testset(self):
        self.write("debug-graph.json", json.dumps({"experiments": [{"id": "exp-foo", "command": self.CASE}]}))
        d = self.runner("Run experiment exp-foo in /work/laiath/.laiath/tasks/t1/debug-graph.json verbatim\n")
        self.assertIsNone(d)

    def test_replay_n8_adhoc(self):
        import shutil
        td = os.path.join(self.root, self.TASK)
        os.makedirs(td, exist_ok=True)
        shutil.copy(os.path.join(FIX, "n8_testset.yaml"), os.path.join(td, "validation-testset.yaml"))
        shutil.copy(os.path.join(FIX, "n8_debug_graph.json"), os.path.join(td, "debug-graph.json"))
        denied = allowed = 0
        with open(os.path.join(FIX, "n8_adhoc_prompts.jsonl"), encoding="utf-8") as f:
            rows = [json.loads(ln) for ln in f if ln.strip()]
        self.assertEqual(len(rows), 5)
        for r in rows:
            d = self.runner(r["prompt"].split("\n", 1)[1])
            got = "deny" if d else "allow"
            self.assertEqual(got, r["expect"], "line %s: %s" % (r["line"], d))
            denied += got == "deny"
            allowed += got == "allow"
        print("REPLAY n8-adhoc denied=%d allowed=%d" % (denied, allowed))
        self.assertEqual((denied, allowed), (3, 2))


class TestBaseTests(Round6Base):
    """Former base-tests runner prompts (build 67) get the normal runner checks in every ledger state."""
    LOG = ".laiath/tasks/t1/runs/base-tests.log"
    ATT1 = ("SUBTASK: t1\nRead the \"Base-tests\"/test commands named in .laiath/tasks/t1/plan.md and wp/*.md "
            "(local, non-GPU: cargo test -p laiath-engine-base --lib etc., cd laiath first). Run each named command "
            "once at the current HEAD and write raw output + exit codes to " + LOG + ". If the plan names no such "
            "commands, run `cd laiath && cargo test -p laiath-engine-base --lib` and report. Report exit codes verbatim.")
    ATT2 = ("SUBTASK: t1\nAD-HOC-SWEEP: record local cargo base-test results at base HEAD before any implement\n"
            "Run once at the current HEAD (non-GPU): `cd laiath && cargo test -p laiath-engine-base --lib` and "
            "`cargo test -p laiath-kernels` (no sycl feature). Write raw output + exit codes to /work/laiath/" + LOG
            + " (mkdir runs). Report exit codes and pass/fail counts verbatim; do not interpret.")
    DUP = "SUBTASK: t1\nAD-HOC-SWEEP: repeat of a case for a check\nRun `cargo test -p %s`\n"

    def setUp(self):
        super().setUp()
        self.write("validation-testset.yaml",
                   "task_type: [FE]\ncases:\n"
                   "  - id: V01\n    new: true\n    run:\n      cmd: \"cd laiath && cargo test -p laiath-engine-base "
                   "--lib > target/v01-1.log 2>&1\"\n"
                   "  - id: V02\n    new: false\n    run:\n      cmd: \"cd laiath && cargo test -p crate-b --test test_b\"\n")

    def deny(self, prompt, impl=None, calls=None):
        led = oledger([("runner", "in_progress")] + ([("implement", impl)] if impl else []))
        if calls:
            led["items"]["t2"]["agent_calls"] = calls
        self.set_ledger(led)
        return self.raw(prompt, "runner", headless=True)[0]

    def test_base_tests_runner_normal_checks(self):
        for impl, calls in ((None, None), ("pending", None), ("in_progress", None), ("completed", None),
                            ("pending", {"a1": 12})):
            d = self.deny(self.ATT1, impl, calls)
            self.assertIn("validation_status.py", d, (impl, calls))
            d = self.deny(self.ATT2, impl, calls)
            self.assertIn("duplicates validation case V01", d, (impl, calls))
            self.assertIn("validation_status.py run t1 V01", d, (impl, calls))
        # re-plan: WP1 completed + WP2 pending, and a held re-plan (WP1 pending with agent_calls + WP2 pending)
        for first, calls in (("completed", None), ("pending", {"a1": 12})):
            led = oledger([("runner", "in_progress"), ("implement", first), ("implement", "pending")])
            led["items"]["t2"]["brief"] = B1
            led["items"]["t3"]["brief"] = B2
            if calls:
                led["items"]["t2"]["agent_calls"] = calls
            self.set_ledger(led)
            self.assertIn("validation_status.py", self.raw(self.ATT1, "runner", headless=True)[0])
            d = self.raw(self.ATT2, "runner", headless=True)[0]
            self.assertIn("duplicates validation case V01", d)

    def test_base_tests_denied_after_implement(self):
        for impl, calls in (("completed", None), ("in_progress", None), ("pending", {"a1": 12})):
            d = self.deny(self.ATT1, impl, calls)
            self.assertIn("validation_status.py", d)
            d = self.deny(self.ATT2, impl, calls)
            self.assertIn("duplicates validation case V01", d)
            self.assertIn("validation_status.py run t1 V01", d)

    def test_dup_hint_by_case_kind(self):
        d = self.deny(self.DUP % "laiath-engine-base --lib", "pending")
        self.assertIn("new: true", d)
        self.assertIn("do not run it before implement", d)
        self.assertNotIn("base-tests", d)
        # RT-S7: the same text in every ledger state, the command only after the "last WP reported" phrase
        wp2 = oledger([("runner", "in_progress"), ("implement", "completed"), ("implement", "pending")])
        wp2["items"]["t2"]["brief"] = B1
        wp2["items"]["t3"]["brief"] = B2
        wp1 = oledger([("runner", "in_progress"), ("implement", "pending")])
        wp1["items"]["t2"]["brief"] = B1
        for led in (oledger([("runner", "in_progress")]), wp1, wp2):
            self.set_ledger(led)
            d = self.raw(self.DUP % "laiath-engine-base --lib", "runner", headless=True)[0]
            self.assertGreater(d.index("validation_status.py run t1 V01"),
                               d.index("once the last implement WP has reported"))
            self.assertNotIn("Run it through the tool", d)
        d = self.deny(self.DUP % "crate-b --test test_b", "pending")
        self.assertIn("validation_status.py run t1 V02", d)

    def test_unfilled_hint_names_form(self):
        rel = ".laiath/tasks/t1/wp/WP1.md"
        with open(os.path.join(self.root, rel), "w", encoding="utf-8") as f:
            f.write("# WP1\n\nest_calls: 40\n\n## Goal\ng\n\n## Facts (level 2)\n\n")
        self.write("validation-testset.yaml", "task_type: [MAINT]\ncases: []\n")
        self.set_ledger(ledger([(rel, "pending")]))
        d = self.run_hook("WP-BRIEF: %s\n" % rel)
        self.assertIn("ONE `plan` spawn", d)
        self.assertNotIn("base-tests", d)

    def test_deny_texts_name_no_base_tests(self):
        self.write("validation-testset.yaml",
                   "task_type: [FE]\ncases:\n  - id: V06\n    run:\n      cmd: \"echo V06\"\n")
        led = oledger([("runner", "in_progress"), ("implement", "pending")])
        led["items"]["t2"]["brief"] = B1
        self.set_ledger(led)
        d = self.raw(TestMidImplement.P1, "runner", headless=True)[0]
        self.assertIn(TestMidImplement.SENT, d)
        self.assertNotIn("base-tests", d)
        d = self.raw(self.ATT1, "runner", headless=True)[0]
        self.assertIn("validation_status.py", d)
        self.assertNotIn("base-tests", d)
        rel = ".laiath/tasks/t1/wp/WP1.md"
        with open(os.path.join(self.root, rel), "w", encoding="utf-8") as f:
            f.write("# WP1\n\nest_calls: 40\n\n## Goal\ng\n\n## Facts (level 2)\n\n")
        self.write("validation-testset.yaml", "task_type: [MAINT]\ncases: []\n")
        self.set_ledger(ledger([(rel, "pending")]))
        d = self.run_hook("WP-BRIEF: %s\n" % rel)
        self.assertIn("unfilled", d)
        self.assertNotIn("base-tests", d)


class TestMidImplement(Round6Base):
    """Headless runner HEAD validation is denied while a plan WP implement item is unfinished (plan.md K1)."""
    T = "/work/laiath/.laiath/tasks/t1"
    TOOL = "python /work/laiath/.laiath/scripts/validation_status.py"
    P1 = ("SUBTASK: t1\nRun, in order, via the tool:\n" + TOOL + " run " + T + " V06\n"
          "If V06 ends PASS, then the same for V07. Report exit codes.\n")
    P2 = ("SUBTASK: t1\nRun sequentially via the tool; stop at the first FAIL. Task dir T=" + T + ", tool=" + TOOL + ".\n"
          "1. `tool probe $T`\n"
          "2. `export LAIATH_VALIDATION_BASE=abc; tool run $T V01 --at-base`, then V06 --at-base.\n"
          "3. `tool run $T V06`; if PASS, `tool run $T V07`.\nReport each exit code.\n")
    P2_NO3 = P2.rsplit("3. ", 1)[0] + "Report each exit code.\n"
    P3 = ("SUBTASK: t1\nSequentially via the tool (T=" + T + "; tool=" + TOOL + "):\n"
          "`tool probe $T`\nthen `tool run $T V06`, V07, V09.\nReport per case.\n")
    LIST = ("SUBTASK: t1\nRun the cases below via " + TOOL + " (T=.laiath/tasks/t1):\n- V06\n- V07\nReport.\n")
    LOOP = ("SUBTASK: t1\nCases: V06 V07\nFor each: `" + TOOL + " run $T $CASE`\nReport.\n")
    SENT = "HEAD validation starts after the last implement WP reports"
    REMIND = 'subtasks.py set tN cancelled --note'

    def setUp(self):
        super().setUp()
        self.write("validation-testset.yaml",
                   "task_type: [FE]\ncases:\n" + "".join(
                       "  - id: %s\n    run:\n      cmd: \"echo %s\"\n" % (i, i) for i in ("V01", "V06", "V07")))

    def led(self, *impl):
        """impl: (status, brief) per implement item; runner is t1."""
        led = oledger([("runner", "in_progress")] + [("implement", st) for st, _ in impl])
        for n, (_, b) in enumerate(impl, 2):
            led["items"]["t%d" % n]["brief"] = b
        self.set_ledger(led)

    def run_r(self, prompt, headless=True):
        return self.raw(prompt, "runner", headless=headless)[0]

    def test_build67_head_runs_denied_while_wp_pending(self):
        for st in ("pending", "in_progress"):
            self.led((st, B1))
            for name, p in (("P1", self.P1), ("P2", self.P2), ("P3", self.P3), ("list", self.LIST), ("loop", self.LOOP)):
                d = self.run_r(p)
                self.assertIsNotNone(d, (st, name))
                self.assertIn(self.SENT, d, (st, name))
                self.assertIn("t2", d, (st, name))
        self.led(("pending", B1))
        os.remove(os.path.join(self.root, ".laiath", ".current-task"))
        d = self.run_r(self.P1.replace(self.T, "/work/laiath/.laiath/tasks/t1"))
        self.assertIn(self.SENT, d)
        d = self.run_r("SUBTASK: t1\npython .laiath/scripts/validation_status.py run t1 --tier full\n")
        self.assertIn(self.SENT, d)
        self.assertNotIn("before any `check` review", d)

    def test_designed_steps_admitted_while_wp_pending(self):
        self.led(("pending", B1))
        st = "SUBTASK: t1\n"
        tool = ".laiath/scripts/validation_status.py"
        for p in (st + "python " + tool + " probe t1\n",
                  st + "python " + tool + " run t1 V06 --at-base\n",
                  self.P2_NO3,
                  st + "run experiment exp-1 from .laiath/tasks/t1/debug-graph.json (" + tool + ")\n"):
            self.assertIsNone(self.run_r(p), p)
        self.assertIsNone(self.run_r(
            "SUBTASK: t1\nAD-HOC-SWEEP: record base tests before any implement\n"
            "Run once at HEAD: `echo V06`; write output to .laiath/tasks/t1/runs/base-tests.log\n"))

    def test_fix_loop_admitted_while_wp_pending(self):
        self.led(("pending", B1))
        tool = "python .laiath/scripts/validation_status.py"
        pre = "SUBTASK: t1\nFIX-VERIFY: V06\n"
        self.assertIsNone(self.run_r(pre + tool + " run t1 V06\n"))
        self.assertIsNone(self.run_r(pre + tool + " run t1 --stale --target V06\n"))
        self.assertIn(self.SENT, self.run_r(pre + tool + " run t1 V07\n"))
        self.assertIn(self.SENT, self.run_r(pre + tool + " run t1 --remaining\n"))

    def test_no_deny_when_wps_done_or_fix_only(self):
        p = "SUBTASK: t1\npython .laiath/scripts/validation_status.py run t1 V06\n"
        fix = ".laiath/tasks/t1/wp/FIX1.md"
        for impl in ([("completed", B1)], [("cancelled", B1)], [("pending", fix)], [("pending", None)]):
            self.led(*impl)
            d = self.run_r(p)
            self.assertTrue(d is None or self.SENT not in d, (impl, d))

    def test_deny_reminds_ledger_cancel(self):
        self.led(("pending", B1))
        d = self.run_r(self.P1)
        self.assertIn(self.REMIND, d)
        d = self.run_r(self.P1.replace("SUBTASK: t1", "SUBTASK: t9"))
        self.assertIn("not a registered", d)
        self.assertIn(self.REMIND, d)

    def test_interactive_not_gated(self):
        self.led(("pending", B1))
        self.assertIsNone(self.run_r(self.P1, headless=False))


T0, T1, T2 = "2026-10-23T10:00:00+00:00", "2026-10-23T11:00:00+00:00", "2026-10-23T12:00:00+00:00"


class TestBaseTestsHardening(Round6Base):
    """Tool HEAD runs are always checked (also when the prompt names a base-tests log); dup rule kept."""
    SENT = TestMidImplement.SENT
    TOOL = ".laiath/scripts/validation_status.py"

    def setUp(self):
        super().setUp()
        self.write("validation-testset.yaml",
                   "task_type: [FE]\ncases:\n"
                   "  - id: V01\n    new: true\n    run:\n      cmd: \"cd laiath && cargo test -p laiath-engine-base "
                   "--lib > target/v01-1.log 2>&1\"\n"
                   "  - id: V02\n    new: false\n    run:\n      cmd: \"cd laiath && cargo test -p crate-b --test test_b\"\n"
                   "  - id: V06\n    run:\n      cmd: \"echo V06\"\n  - id: V07\n    run:\n      cmd: \"echo V07\"\n")

    @staticmethod
    def mk(*impl):
        """impl: (status, brief, created_at, ended_at, agent_calls); runner is t1, implement items t2.."""
        led = oledger([("runner", "in_progress")] + [("implement", i[0]) for i in impl])
        for n, i in enumerate(impl, 2):
            it = led["items"]["t%d" % n]
            it["brief"] = i[1]
            for key, val in zip(("created_at", "ended_at", "agent_calls"), i[2:]):
                if val:
                    it[key] = val
        return led

    def put(self, *impl):
        self.set_ledger(self.mk(*impl))

    def deny(self, prompt):
        return self.raw(prompt, "runner", headless=True)[0]

    # WP1 completed at T1 with agent_calls
    def queued(self):   # WP2 created before WP1 ended
        self.put(("completed", B1, T0, T1, {"a": 1}), ("pending", B2, T0))

    def replan(self):   # WP2 registered after WP1 ended
        self.put(("completed", B1, T0, T1, {"a": 1}), ("pending", B2, T2))

    def test_d2_base_tests_named_tool_head_run_denied(self):
        self.put(("pending", B1))
        log = "Write output to " + TestBaseTests.LOG + "\n"
        for body in ("python %s run t1 V06\n", "python %s run t1 --tier smoke\n", "python %s run t1 --remaining\n"):
            d = self.deny("SUBTASK: t1\n" + log + body % self.TOOL)
            self.assertIsNotNone(d, body)
            self.assertIn(self.SENT, d, body)

    def test_d7_base_tests_named_designed_steps_admitted(self):
        self.put(("pending", B1))
        pre = "SUBTASK: t1\nWrite output to " + TestBaseTests.LOG + "\n"
        tool = "python " + self.TOOL
        for p in (pre + tool + " probe t1\n",
                  pre + tool + " run t1 V06 --at-base\n",
                  pre + "FIX-VERIFY: V06\n" + tool + " run t1 V06\n",
                  pre + "run experiment exp-1 from .laiath/tasks/t1/debug-graph.json (" + self.TOOL + ")\n"):
            self.assertIsNone(self.deny(p), p)

    def test_replan_state_tool_head_run_denied(self):
        tool = "python " + self.TOOL
        for led in (self.replan, self.queued):
            led()
            d = self.deny(TestMidImplement.P1)
            self.assertIn(self.SENT, d)
            self.assertIn("t3", d)
            d = self.deny(TestMidImplement.P1 + "Output: " + TestBaseTests.LOG + "\n")
            self.assertIn(self.SENT, d)
            self.assertIsNone(self.deny("SUBTASK: t1\n" + tool + " probe t1\n"))
            self.assertIsNone(self.deny("SUBTASK: t1\nFIX-VERIFY: V06\n" + tool + " run t1 V06\n"))

    def test_dup_rule_kept(self):
        self.replan()
        self.assertIn("duplicates validation case V02", self.deny(TestBaseTests.DUP % "crate-b --test test_b"))
        for led in (self.queued,
                    lambda: self.put(("in_progress", B1)),
                    lambda: self.put(("pending", B1, T0, None, {"a": 1})),
                    lambda: self.put(("completed", B1, T0, T1))):
            led()
            self.assertIn("validation_status.py", self.deny(TestBaseTests.ATT1))
            d = self.deny(TestBaseTests.ATT2)
            self.assertIn("duplicates validation case V01", d)
            self.assertIn("validation_status.py run t1 V01", d)


class TestCheckBriefsUlt(Base):
    def cli(self, name, text):
        wp = os.path.join(self.root, ".laiath", "tasks", "t1", "wp")
        for n in os.listdir(wp):
            os.remove(os.path.join(wp, n))
        with open(os.path.join(wp, name), "w", encoding="utf-8") as f:
            f.write(text)
        r = subprocess.run([sys.executable, HOOK, "--check-briefs", os.path.join(self.root, ".laiath", "tasks", "t1")],
                           text=True, capture_output=True, env=dict(os.environ, LAIATH_HOOK_ERROR_LOG=self.herr_log))
        return r.returncode, [ln for ln in r.stdout.splitlines() if ln.startswith("BRIEF-")]

    FACTS = "# WP1\n\nest_calls: 10\n\n## Facts (level 2)\n\nLEVEL2-SKIP: small brief, nothing to research here\n\n"

    def test_check_briefs_ult_long(self):
        hdr = self.FACTS + "## ULT\n\n| U | req | design | est_min | command |\n|---|---|---|---|---|\n"
        rc, lines = self.cli("WP1.md", hdr + "| U1 | r | d | 1 | `a` |\n| U2 | r | d | 3 min | `b` |\n")
        self.assertEqual(rc, 0)
        self.assertTrue(any(ln.endswith("ULT-LONG U2 est_min > 2 (ULT rows: none > 2 min)") for ln in lines), lines)
        rc, lines = self.cli("WP1.md", hdr + "| U1 | r | d | 1 | `a` |\n| U2 | r | d | 2 | `b` |\n")
        self.assertFalse(any("ULT-LONG" in ln for ln in lines), lines)
        rc, lines = self.cli("WP1.md", self.FACTS + "## ULT\n\n| U | req | design | command |\n|---|---|---|---|\n"
                             "| U1 | r | d | `a` |\n")
        self.assertFalse(any("ULT-LONG" in ln for ln in lines), lines)
        rc, lines = self.cli("WP-BUILD-ULT.md", hdr + "| U1 | build | d | 20 | `cargo build` |\n")
        self.assertFalse(any("ULT-LONG" in ln for ln in lines), lines)

    def test_check_briefs_ult_missing(self):
        rc, lines = self.cli("WP1.md", self.FACTS + "## Cases\nV01\n")
        self.assertEqual(rc, 0)
        self.assertTrue(any(ln.startswith("BRIEF-WARN") and "ULT-MISSING" in ln for ln in lines), lines)
        self.assertEqual(lines[-1], "BRIEF-CHECK briefs=1 problems=0")
        rc, lines = self.cli("WP1.md", self.FACTS + "## ULT\n\n| U | req | design | command |\n|---|---|---|---|\n"
                             "| U1 | r | d | no command here |\n")
        self.assertEqual(rc, 0)
        self.assertTrue(any("ULT-NOCMD U1" in ln for ln in lines), lines)
        ok = self.FACTS + ("## ULT\n\n| U | req | design | est_min | command |\n|---|---|---|---|---|\n"
                           "| U1 | r | d | 1 | `echo a \\| b` |\n")
        for name, text in (("WP1.md", ok), ("FIX1.md", self.FACTS + "## ULT\n\nnone: n/a reason\n"),
                           ("WP1.md", self.FACTS + "SPLIT -> WP1a, WP1b\n"),
                           ("WP1.md", "# WP1\n\nest_calls: 10\n\n## Goal\ng\n")):
            rc, lines = self.cli(name, text)
            self.assertEqual(rc, 0)
            self.assertFalse(any(ln.startswith("BRIEF-WARN") for ln in lines), (name, lines))

    def _tr(self, files, ult_rows):
        """(rc, ULT-TESTROW lines) for a brief listing `files` in ## Files with the given ULT body."""
        hdr = "| U | req | design | est_min | command |\n|---|---|---|---|---|\n"
        text = (self.FACTS + "## Files\n" + files + "\n\n## ULT\n\n" + (hdr + ult_rows if ult_rows.startswith("|") else ult_rows))
        rc, lines = self.cli("WP1.md", text)
        return rc, [ln for ln in lines if "ULT-TESTROW" in ln]

    T = ".claude/hooks/tests/test_protected_path_gate.py"

    def test_check_briefs_testrow_flags_none(self):
        rc, w = self._tr("`%s`" % self.T, "none: x\n")
        # HOOK-CHANGE-TRIAGE 2026-11-28: the ULT-TESTROW lint denies (BRIEF-CHECK problem, exit 1) instead of a BRIEF-WARN line;
        # failure was "0 != 1" on the rc assertion; verdict: TEST-WRONG;
        # evidence: a brief that lists a test file but no ULT row running it was dispatchable with only a warning; action: test edited.
        self.assertEqual(rc, 1)
        self.assertTrue(w[0].startswith("BRIEF-CHECK "), w)
        self.assertEqual(len(w), 1, w)
        self.assertIn("test_protected_path_gate.py listed in ## Files but no ## ULT row runs it: add", w[0])
        # HOOK-CHANGE-TRIAGE 2026-11-28 S11-B: implement-dispatch-gate.py names `--file <manifest key>` in the ULT-TESTROW hint;
        # failure was "--hook <test file>.py not in the warning"; verdict: TEST-WRONG;
        # evidence: tests/run_tests.py MANIFEST keys are what `--file` takes; action: test edited.
        self.assertIn("--file <manifest key>", w[0])

    def test_check_briefs_testrow_flags_unrelated_row(self):
        rc, w = self._tr("`%s`" % self.T, "| U1 | r | d | 1 | `python3 x.py --hook other-gate.py` |\n")
        self.assertEqual(len(w), 1, w)
        rc, w = self._tr("`%s`" % self.T, "| U1 | r | d | 1 | `echo hi` |\n")
        self.assertEqual(len(w), 1, w)

    def test_check_briefs_testrow_passes_hook_row(self):
        # replay: a work-package-style row, covered through MANIFEST covers
        rc, w = self._tr("`%s`" % self.T,
                         "| U1 | r | d | 1 | `python3 .claude/hooks/tests/run_tests.py --hook protected-path-gate.py` |\n")
        self.assertEqual(w, [])
        rc, w = self._tr("prose: edit " + self.T,
                         "| U1 | r | d | 1 | `python3 .claude/hooks/tests/run_tests.py --hook=protected-path-gate.py` |\n")
        self.assertEqual(w, [])

    def test_check_briefs_testrow_passes_basename_row(self):
        rc, w = self._tr("`%s`" % self.T,
                         "| U1 | r | d | 1 | `python3 .claude/hooks/tests/run_tests.py --hook test_protected_path_gate.py` |\n")
        self.assertEqual(w, [])

    def test_check_briefs_testrow_passes_full_run_and_changed(self):
        for cmd in ("python3 .claude/hooks/tests/run_tests.py", "python3 .claude/hooks/tests/run_tests.py --changed"):
            rc, w = self._tr("`%s`" % self.T, "| U1 | r | d | 1 | `%s` |\n" % cmd)
            self.assertEqual(w, [], cmd)

    def _hr(self, files, ult_rows):
        hdr = "| U | req | design | est_min | command |\n|---|---|---|---|---|\n"
        text = (self.FACTS + "## Files\n" + files + "\n\n## ULT\n\n" + (hdr + ult_rows if ult_rows.startswith("|") else ult_rows))
        rc, lines = self.cli("WP1.md", text)
        return rc, lines, [ln for ln in lines if "ULT-HARNESSROW" in ln]

    H = ".claude/hooks/some-gate.py"

    def test_check_briefs_harnessrow_flags_none(self):
        rc, _, w = self._hr("`%s`" % self.H, "none: x\n")
        self.assertEqual(rc, 0)
        self.assertEqual(len(w), 1, w)
        self.assertIn("some-gate.py listed in ## Files", w[0])
        self.assertIn("run_tests.py --changed", w[0])

    def test_check_briefs_harnessrow_flags_hook_only_row(self):
        rc, _, w = self._hr("`%s` and CLAUDE.md" % self.H,
                            "| U1 | r | d | 1 | `python3 .claude/hooks/tests/run_tests.py --hook some-gate.py` |\n")
        self.assertEqual(len(w), 1, w)
        self.assertIn("CLAUDE.md", w[0])

    def test_check_briefs_harnessrow_passes_changed_row(self):
        rc, _, w = self._hr("`%s`" % self.H,
                            "| U1 | r | d | 1 | `python3 .claude/hooks/tests/run_tests.py --changed` |\n")
        self.assertEqual(w, [])

    def test_check_briefs_harnessrow_passes_full_run(self):
        rc, _, w = self._hr("`docs/harness/x.md`", "| U1 | r | d | 1 | `python3 .claude/hooks/tests/run_tests.py` |\n")
        self.assertEqual(w, [])

    def test_check_briefs_harnessrow_ignores_non_harness_files(self):
        rc, _, w = self._hr("`laiath/src/x.rs` and `%s`" % self.T, "none: x\n")
        self.assertEqual(w, [])

    def test_check_briefs_harnessrow_warn_only_rc_unchanged(self):
        rc, lines, w = self._hr("`%s`" % self.H, "none: x\n")
        self.assertEqual(len(w), 1, w)
        self.assertEqual(rc, 0)
        self.assertTrue(lines[-1].startswith("BRIEF-CHECK briefs=1 problems="), lines)
        self.assertTrue(lines[-1].endswith("problems=0"), lines)

    def test_check_briefs_testrow_no_ult_section_no_double_warn(self):
        rc, lines = self.cli("WP1.md", self.FACTS + "## Files\n`%s`\n" % self.T)
        self.assertTrue(any("ULT-MISSING" in ln for ln in lines), lines)
        self.assertFalse(any("ULT-TESTROW" in ln for ln in lines), lines)

    def test_check_briefs_testrow_manifest_unparseable_fails_open(self):
        # a test file absent from MANIFEST (new file) with any --hook row is accepted (fail open)
        rc, w = self._tr("`.claude/hooks/tests/test_brand_new_hook.py`",
                         "| U1 | r | d | 1 | `python3 .claude/hooks/tests/run_tests.py --hook whatever.py` |\n")
        self.assertEqual(w, [])
        # a broken MANIFEST source: helper returns None and the check does not flag
        spec = importlib.util.spec_from_file_location("idg_testrow", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod._manifest_covers = lambda: None
        self.assertEqual(mod._testrow_uncovered("`%s`" % self.T, "| U1 | r | d | 1 | `run_tests.py --hook zz.py` |\n"), [])

    def test_check_briefs_testrow_scripts_tests_dir(self):
        f = "`.laiath/scripts/tests/test_entries.py`"
        rc, w = self._tr(f, "none: x\n")
        self.assertEqual(len(w), 1, w)
        rc, w = self._tr(f, "| U1 | r | d | 1 | `python3 -m pytest .laiath/scripts/tests -q` |\n")
        self.assertEqual(w, [])
        rc, w = self._tr(f, "| U1 | r | d | 1 | `python3 -m pytest .laiath/scripts/tests/test_entries.py` |\n")
        self.assertEqual(w, [])

    def test_check_briefs_backticked_pipe_in_ult(self):
        hdr = self.FACTS + "## ULT\n\n| U | req | design | est_min | command |\n|---|---|---|---|---|\n"
        # Unescaped `|` inside backticks must not split cells or cause ULT-NOCMD / ULT-NOEST.
        rc, lines = self.cli("WP1.md", hdr + "| U1 | `req | alt` | d | 1 | `echo a | b` |\n")
        self.assertEqual(rc, 0)
        self.assertFalse(any(ln.startswith("BRIEF-WARN") for ln in lines), lines)
        # est_min is still cells[-2] when command cell contains unescaped `|` inside backticks.
        rc, lines = self.cli("WP1.md", hdr + "| U1 | r | d | 3 min | `echo a | b` |\n")
        self.assertEqual(rc, 0)
        self.assertTrue(any("ULT-LONG U1" in ln for ln in lines), lines)
        self.assertFalse(any("ULT-NOEST" in ln or "ULT-NOCMD" in ln for ln in lines), lines)

    # HOOK-CHANGE-TRIAGE 2026-11-28: implement-dispatch-gate.py main-side deny names doc paths, line-anchored SPLIT_RE, plan size and unresolved d-id lints; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, implement-dispatch-gate.py; these tests only add checks; action: test added.
    def test_check_briefs_split_directive_line_only(self):
        # a real `SPLIT ->` directive line skips the brief; prose that quotes it does not
        prose = "# WP1\n\nest_calls: 60\n\nplan writes a `SPLIT -> WP1a, WP1b` line when it splits.\n"
        rc, lines = self.cli("WP1.md", prose)
        self.assertEqual(rc, 1, lines)
        self.assertTrue(any("EST>50" in ln for ln in lines), lines)
        rc, lines = self.cli("WP1.md", "# WP1\n\nest_calls: 60\n\nSPLIT -> WP1a, WP1b\n")
        self.assertEqual(rc, 0, lines)
        self.assertEqual(lines, ["BRIEF-CHECK briefs=1 problems=0"])
        # the REEST>50 level-2 check uses the same directive pattern
        spec = importlib.util.spec_from_file_location("idg_split", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # HOOK-CHANGE-TRIAGE 2026-11-28: implement-dispatch-gate.py main-side deny names doc paths, line-anchored SPLIT_RE, plan size and unresolved d-id lints; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, implement-dispatch-gate.py; these tests only add checks; action: test added.
        self.assertIsNone(mod.SPLIT_RE.search("write a `SPLIT -> WP1a` line"))
        self.assertIsNotNone(mod.SPLIT_RE.search("x\nSPLIT -> WP1a, WP1b\n"))

    def _plan_cli(self, plan_text, ledger_ids=None):
        tdir = os.path.join(self.root, ".laiath", "tasks", "t1")
        with open(os.path.join(tdir, "plan.md"), "w", encoding="utf-8") as f:
            f.write(plan_text)
        if ledger_ids is not None:
            lp = os.path.join(self.root, ".laiath", ".option-pipeline")
            os.makedirs(lp, exist_ok=True)
            with open(os.path.join(lp, "ledger.jsonl"), "w", encoding="utf-8") as f:
                for i in ledger_ids:
                    f.write(json.dumps({"v": 1, "decision": {"id": i}}) + "\n")
        return self.cli("WP1.md", "# WP1\n\nest_calls: 10\n\n## Goal\ng\n")

    # HOOK-CHANGE-TRIAGE 2026-11-28: implement-dispatch-gate.py main-side deny names doc paths, line-anchored SPLIT_RE, plan size and unresolved d-id lints; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, implement-dispatch-gate.py; these tests only add checks; action: test added.
    def test_check_briefs_plan_size_warning(self):
        # a plan.md over 100 KB warns at brief check; a small one does not
        rc, lines = self._plan_cli("# plan\n" + "x" * (101 * 1024))
        self.assertEqual(rc, 0)
        self.assertTrue(any(ln.startswith("BRIEF-WARN ") and "PLAN-SIZE" in ln for ln in lines), lines)
        rc, lines = self._plan_cli("# plan\n" + "x" * 1024)
        self.assertFalse(any("PLAN-SIZE" in ln for ln in lines), lines)

    # HOOK-CHANGE-TRIAGE 2026-11-28: implement-dispatch-gate.py main-side deny names doc paths, line-anchored SPLIT_RE, plan size and unresolved d-id lints; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, implement-dispatch-gate.py; these tests only add checks; action: test added.
    def test_check_briefs_plan_did_unresolved_lint(self):
        # a d- id named in plan.md that the decision ledger lacks is listed; resolved ids and non-ids are not
        plan = "# plan\nChosen per d-known-one and d-missing-two; also d-other-3.\nPaths: wp/d-not-an-id.md, add-on, id-x.\n"
        rc, lines = self._plan_cli(plan, ledger_ids=["d-known-one"])
        self.assertEqual(rc, 0)
        w = [ln for ln in lines if "PLAN-DID-UNRESOLVED" in ln]
        self.assertEqual(len(w), 1, lines)
        self.assertIn("d-missing-two", w[0])
        self.assertIn("d-other-3", w[0])
        self.assertNotIn("d-known-one ", w[0].split("ledger:")[1])
        # HOOK-CHANGE-TRIAGE 2026-11-28: implement-dispatch-gate.py main-side deny names doc paths, line-anchored SPLIT_RE, plan size and unresolved d-id lints; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, implement-dispatch-gate.py; these tests only add checks; action: test added.
        self.assertNotIn("d-not-an-id", w[0])
        # control: every named id resolves -> no lint line; no ledger at all -> fail open
        rc, lines = self._plan_cli(plan, ledger_ids=["d-known-one", "d-missing-two", "d-other-3"])
        self.assertFalse(any("PLAN-DID-UNRESOLVED" in ln for ln in lines), lines)
        os.remove(os.path.join(self.root, ".laiath", ".option-pipeline", "ledger.jsonl"))
        rc, lines = self._plan_cli(plan)
        self.assertFalse(any("PLAN-DID-UNRESOLVED" in ln for ln in lines), lines)

    def test_check_briefs_non_brief_dir_and_empty_wp_exit2(self):
        env = dict(os.environ, LAIATH_HOOK_ERROR_LOG=self.herr_log)
        # Missing task_dir (tested via relative path to verify abspath resolution).
        r = subprocess.run([sys.executable, HOOK, "--check-briefs", "no_such_task"],
                           text=True, capture_output=True, env=env, cwd=self.root)
        self.assertEqual(r.returncode, 2)
        self.assertIn("BRIEF-CHECK error:", r.stdout)
        self.assertIn(os.path.join(self.root, "no_such_task"), r.stdout)
        # Missing wp/ subdirectory.
        no_wp = os.path.join(self.root, ".laiath", "tasks", "t_no_wp")
        os.makedirs(no_wp)
        r = subprocess.run([sys.executable, HOOK, "--check-briefs", os.path.join(".laiath", "tasks", "t_no_wp")],
                           text=True, capture_output=True, env=env, cwd=self.root)
        self.assertEqual(r.returncode, 2)
        self.assertIn("BRIEF-CHECK error:", r.stdout)
        self.assertIn(os.path.join(no_wp, "wp"), r.stdout)
        # 0 *.md briefs in wp/.
        wp = os.path.join(self.root, ".laiath", "tasks", "t1", "wp")
        for n in os.listdir(wp):
            os.remove(os.path.join(wp, n))
        r = subprocess.run([sys.executable, HOOK, "--check-briefs", os.path.join(".laiath", "tasks", "t1")],
                           text=True, capture_output=True, env=env, cwd=self.root)
        self.assertEqual(r.returncode, 2)
        self.assertIn("BRIEF-CHECK error:", r.stdout)
        self.assertIn(wp, r.stdout)

    def test_check_briefs_ult_selection(self):
        hdr = "## ULT\n\n| U | req | design | est_min | command |\n|---|---|---|---|---|\n"

        def warns(name, text, cls):
            rc, lines = self.cli(name, text)
            self.assertEqual(rc, 0)
            return [ln for ln in lines if ln.startswith("BRIEF-WARN") and (" " + cls + " ") in ln]
        row = "| U%d | r | d | %s | `c` |\n"
        self.assertFalse(warns("WP-BUILD-ULT-5.md", self.FACTS + hdr + row % (1, "3"), "ULT-LONG"))
        self.assertTrue(warns("WP15.md", self.FACTS + hdr + row % (1, "3"), "ULT-LONG"))
        for nm in ("WP-BUILD-ULT-U71.md", "WP-BUILD-ULT-U72.md", "WP-BUILD-ULT-5a.md"):  # letter suffix
            self.assertFalse(warns(nm, self.FACTS + hdr + row % (1, "3"), "ULT-LONG"), nm)
        self.assertTrue(warns("WP1.md", self.FACTS + "## ULT\n\n| U | req | design | command |\n|---|---|---|---|\n"
                              "| U1 | r | d | `a` |\n", "ULT-NOEST"))
        self.assertTrue(warns("WP1.md", self.FACTS + hdr + "| U1 | r | d | soon | `a` |\n", "ULT-NOEST"))
        self.assertFalse(warns("WP1.md", self.FACTS + hdr + row % (1, "2") + row % (2, "2") + row % (3, "1"),
                               "ULT-TOTAL"))
        self.assertTrue(warns("WP1.md", self.FACTS + hdr + row % (1, "2") + row % (2, "2") + row % (3, "1.5"),
                              "ULT-TOTAL"))
        self.assertFalse(warns("WP-BUILD-ULT.md", self.FACTS + hdr + row % (1, "9") + row % (2, "2") + row % (3, "2"),
                               "ULT-TOTAL"))
        rc, lines = self.cli("WP1.md", self.FACTS + "## ULT\n\nnone: n/a reason\n")
        self.assertFalse(any("ULT-MISSING" in ln for ln in lines), lines)
        self.assertTrue(warns("FIX1.md", "# FIX1\n\nest_calls: 5\n\n" + hdr + row % (1, "3"), "ULT-LONG"))


class TestPlanScopeGate(Round6Base):
    """WP4b: plan L1 dispatch needs a valid scope.json (plan.md D6)."""
    FIX = os.path.join(HERE, "..", "..", "..", ".laiath", "scripts", "tests", "fixtures", "scope", "r17")

    def setUp(self):
        super().setUp()
        with open(os.path.join(self.FIX, "prd.md"), "rb") as f:
            data = f.read()
        with open(os.path.join(self.root, self.TASK, "prd.md"), "wb") as f:  # bytes: prd_sha256 must match
            f.write(data)

    def put_scope(self, mutate=None):
        with open(os.path.join(self.FIX, "scope.json"), encoding="utf-8") as f:
            d = json.load(f)
        if mutate:
            mutate(d)
        self.write(os.path.join("scope", "scope.json"), json.dumps(d))

    @staticmethod
    def needs_user(d):
        d["components"][0]["decision"] = "needs-user"

    def plan_dispatch(self, headless=False, prompt="design it\n"):
        return self.raw(prompt, agent="plan", headless=headless)[0]

    def test_plan_scope_missing_denied_interactive(self):
        self.assertIn("scope.json", self.plan_dispatch(False))

    def test_plan_scope_missing_denied_headless(self):
        self.assertIn("scope.json", self.plan_dispatch(True))

    def test_plan_scope_needs_user_denied_interactive(self):
        self.put_scope(self.needs_user)
        self.assertIn("scope-gate-needs-user", self.plan_dispatch(False))

    def test_plan_scope_needs_user_denied_headless(self):
        self.put_scope(self.needs_user)
        self.assertIn("scope-needs-user-headless", self.plan_dispatch(True))

    def test_plan_scope_valid_allowed(self):
        self.put_scope()
        self.assertIsNone(self.plan_dispatch(False))

    def test_plan_scope_skip_line_ignored(self):
        skip = "SCOPE-SKIP: tiny doc-only task, no scope needed\n"
        for hl in (False, True):
            d = self.plan_dispatch(hl, "design it\n" + skip)
            self.assertIn("scope.json", d)
            self.assertNotIn("SCOPE-SKIP", d)

    def test_plan_scope_no_prd_denied(self):
        os.remove(os.path.join(self.root, self.TASK, "prd.md"))
        for hl in (False, True):
            self.assertIn("scope", self.plan_dispatch(hl))
        with open(os.path.join(self.FIX, "prd.md"), "rb") as f:
            data = f.read()
        os.makedirs(os.path.join(self.root, self.TASK, "scope"), exist_ok=True)
        with open(os.path.join(self.root, self.TASK, "scope", "request.md"), "wb") as f:
            f.write(data)
        self.put_scope()
        self.assertIsNone(self.plan_dispatch(False))

    def test_plan_scope_non_task_dir_ignored(self):
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "archive", "2026-09", "x"), exist_ok=True)
        prompt = "design it" + chr(10) + "prior art .laiath/tasks/archive/2026-09/x/plan.md" + chr(10)
        self.put_scope()
        self.assertIsNone(self.plan_dispatch(False, prompt))
        self.assertNotIn("archive", self.plan_dispatch(True, prompt) or "")  # headless: only the SUBTASK line is missing
        os.remove(os.path.join(self.root, self.TASK, "scope", "scope.json"))
        for hl in (False, True):  # only a non-task dir named: falls back to the current task (no scope -> deny)
            self.assertIn("scope.json", self.plan_dispatch(hl, prompt))

    def test_plan_scope_deny_text_actionable(self):
        d = self.plan_dispatch(False)
        for needle in ("subagent_type: scope", ".laiath/tasks/t1/prd.md", ".laiath/tasks/t1/scope/scope.json",
                       "scope_validate.py .laiath/tasks/t1 --gate", "re-dispatch `plan`"):
            self.assertIn(needle, d)
        self.assertNotIn("SCOPE-SKIP", d)
        self.assertNotIn("subtasks.py add", d)
        h = self.plan_dispatch(True)
        for needle in ('subtasks.py add --title "scope t1" --owner scope', "SUBTASK: t<N>", "--gate --headless"):
            self.assertIn(needle, h)
        os.remove(os.path.join(self.root, self.TASK, "prd.md"))
        self.assertIn(".laiath/tasks/t1/scope/request.md", self.plan_dispatch(False))

    def test_plan_scope_validator_raises_denied(self):
        import importlib.util
        import io
        from unittest import mock
        spec = importlib.util.spec_from_file_location("idg_under_test", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.path.insert(0, os.path.join(HERE, "..", "..", "..", ".laiath", "scripts"))
        import scope_validate
        from common.paths import get_current_task_abs  # noqa: F401 (import before stdout is patched)
        data = {"tool_name": "Agent", "tool_input": {"subagent_type": "plan", "prompt": "design it\n"}}
        for hl in ("", "1"):
            env = {"CLAUDE_PROJECT_DIR": self.root, "LAIATH_HEADLESS_GOAL": hl,
                   "LAIATH_HOOK_ERROR_LOG": self.herr_log}
            buf = io.StringIO()
            with mock.patch.dict(os.environ, env), \
                    mock.patch.object(scope_validate, "validate", side_effect=RuntimeError("boom")), \
                    mock.patch("sys.stdout", buf):
                with self.assertRaises(SystemExit):
                    mod._decide(data)
            out = json.loads(buf.getvalue())["hookSpecificOutput"]
            self.assertEqual(out["permissionDecision"], "deny")
            self.assertIn("plan L1 blocked: scope check error RuntimeError: boom", _full_deny_text(out))

    def test_plan_scope_no_current_task_denied(self):
        os.remove(os.path.join(self.root, ".laiath", ".current-task"))
        for prompt in ("design it\n", "see .laiath/tasks/ghost/prd.md\n",
                       "SCOPE-SKIP: whatever reason long enough\n"):
            for hl in (False, True):
                d = self.plan_dispatch(hl, prompt)
                self.assertIn("python .laiath/scripts/task.py start <dir>", d, prompt)
                self.assertIn("dispatch `scope`", d)

    def _task_b(self):
        self.write("plan.md", "# plan\n")  # t1 (current task, "A") has plan.md
        b = os.path.join(self.root, ".laiath", "tasks", "B")
        os.makedirs(b)
        with open(os.path.join(b, "task.json"), "w", encoding="utf-8") as f:
            f.write('{\"createdTs\": \"2026-10-01T00:00:00Z\"}')
        return b

    def test_plan_scope_prompt_task_wins(self):
        self._task_b()
        for hl in (False, True):
            d = self.plan_dispatch(hl, "design .laiath/tasks/B please\n")
            self.assertIn(".laiath/tasks/B", d)
            self.assertIn("scope", d)

    def test_plan_scope_multi_path_denied(self):
        self._task_b()
        os.remove(os.path.join(self.root, ".laiath", ".current-task"))
        for order in ("a", "b"):
            pa, pb = ".laiath/tasks/t1/plan.md", ".laiath/tasks/B"
            prompt = "%s and %s\n" % ((pb, pa) if order == "a" else (pa, pb))
            for hl in (False, True):
                d = self.plan_dispatch(hl, prompt)
                self.assertIn(".laiath/tasks/B", d, (order, hl))
                self.assertNotIn("plan L1 blocked: .laiath/tasks/t1 ", d)

    def test_plan_scope_plan_exists_allowed(self):
        self.write("plan.md", "# plan\n")
        self.assertIsNone(self.plan_dispatch(False))

    def test_task_path_trailing_period_stripped(self):
        os.remove(os.path.join(self.root, ".laiath", ".current-task"))
        d = self.plan_dispatch(False, "design .laiath/tasks/t1.\n")
        self.assertIn(".laiath/tasks/t1", d)
        self.assertIn("scope.json", d)
        self.assertNotIn("plan-no-task", d)
        self.put_scope()
        self.assertIsNone(self.plan_dispatch(False, "see .laiath/tasks/t1.\n"))

    def test_plan_no_task_text_names_path(self):
        os.remove(os.path.join(self.root, ".laiath", ".current-task"))
        d = self.plan_dispatch(False, "see .laiath/tasks/ghost/prd.md\n")
        self.assertIn("python .laiath/scripts/task.py start <dir>", d)
        self.assertIn("dispatch `scope`", d)
        self.assertIn("if ghost is the task, run `python .laiath/scripts/task.py start ghost` first", d)
        repeat = os.path.join(self.root, ".laiath", ".option-pipeline", "hook-repeat", "implement-dispatch-gate.json")
        if os.path.exists(repeat):
            os.remove(repeat)
        d2 = self.plan_dispatch(False, "design .laiath/tasks/ghost2.\n")
        self.assertIn("if ghost2 is the task, run `python .laiath/scripts/task.py start ghost2` first", d2)
        self.assertNotIn("ghost2.", d2)

    def test_plan_no_task_text_without_path_unchanged(self):
        os.remove(os.path.join(self.root, ".laiath", ".current-task"))
        d = self.plan_dispatch(False, "design it\n")
        expected = (
            "implement-dispatch-gate: denied (plan-no-task) \u2014 "
            "plan L1 blocked: no task is named in the prompt and no current task is set.\n"
            "NEXT: run `python .laiath/scripts/task.py start <dir>`, then for a heavy type (model-enable, feature-enable, untyped) "
            "dispatch `scope` (`subagent_type: scope`) first, then `plan`; a light type goes to `plan` directly.\n"
            "STOP: A denied call is never repeated unchanged or routed around: apply its NEXT line once, else report it blocked; "
            "correct the prompt as NEXT says, or report the blocked work to your parent.\n"
            "DETAIL: Ledger: every subagent dispatch carries one `SUBTASK: tN` line; reuse the item registered for this dispatch "
            "in the corrected one, or retire it: `python .laiath/scripts/subtasks.py set tN cancelled --note \"superseded by tM\"`."
        )
        self.assertEqual(d, expected)


class TestTaskTypeGate(Round6Base):
    """WP14a (C-10): light types skip the plan-scope check only without scope.json; scope dispatch denied for light."""
    HEAVY = "plan L1 blocked: .laiath/tasks/t1 has no valid scope (every task needs scope before plan)."

    def typed(self, t):
        with open(os.path.join(self.root, self.TASK, "task.json"), "w", encoding="utf-8") as f:
            json.dump({"meta": {"task_type": t}} if t else {"createdTs": "2026-10-01T00:00:00Z"}, f)
        if t in ("model-enable", "feature-enable"):  # heavy typed task: S0 and S1 done, so the scope check is reached
            td = os.path.join(self.root, self.TASK)
            with open(os.path.join(td, "prd.md"), "w", encoding="utf-8") as f:
                f.write("Fix a typo\n")
            with open(os.path.join(td, "host-ready.json"), "w", encoding="utf-8") as f:
                json.dump({"schema": "laiath.host-ready/v1", "items": [{"id": "ram", "status": "ok"}]}, f)
            with open(os.path.join(td, "platforms-input.json"), "w", encoding="utf-8") as f:
                json.dump([{"id": "p1", "os": "windows", "exec_target": {"kind": "local", "ref": "local"},
                            "source": "user", "user_quote": "run it here"}], f)
            os.makedirs(os.path.join(self.root, ".laiath", "platforms"), exist_ok=True)
            with open(os.path.join(self.root, ".laiath", "platforms", "p1.json"), "w", encoding="utf-8") as f:
                f.write("{}")

    def plan(self):
        return self.raw("design it\n", agent="plan")[0]

    def test_light_types_pass_plan_scope(self):
        for t in ("debug", "doc", "experiment"):
            self.typed(t)
            self.assertIsNone(self.plan(), t)

    def test_heavy_and_untyped_denied_byte_equal(self):
        for t in (None, "model-enable", "feature-enable"):
            self.typed(t)
            d = self.plan()
            self.assertIn(self.HEAVY, d, t)
            self.assertIn("NEXT: dispatch the `scope` agent", d)

    def test_heavy_missing_host_ready_denied(self):
        self.typed("model-enable")
        os.remove(os.path.join(self.root, self.TASK, "host-ready.json"))
        for agent, prompt in (("plan", "design it\n"), ("scope", "scope it\n")):
            d = self.raw(prompt, agent=agent)[0]
            self.assertIn("S0b host readiness", d, agent)
            self.assertIn("host_ready.py check", d, agent)

    def test_light_with_scope_json_keeps_check(self):
        self.typed("debug")
        self.write(os.path.join("scope", "scope.json"), "{}")
        self.assertIn("scope", self.plan())

    def test_scope_dispatch_denied_for_light(self):
        # HOOK-CHANGE-TRIAGE 2026-12-03: task_types._AGENTS["debug"] gains plan and kernel-design-impl (WP33, d-lite-debug-default, d-lite-kernel-allowed); failure was "scope-light-task deny listed only debug, runner"; verdict: TEST-WRONG; evidence: task_types.py _AGENTS; action: expected list updated; FIX4: + implement, check (debug-lite Build+ULT and check gate).
        # HOOK-CHANGE-TRIAGE 2026-12-03 (plan-lite): task_types._AGENTS["debug"] names plan-lite in place of plan (plan-lite plan C1, d-plan-lite-cases); failure was "debug, plan-lite, ... not found"; verdict: TEST-WRONG; evidence: .laiath/scripts/task_types.py:22; action: expected list updated.
        # HOOK-CHANGE-TRIAGE 2026-12-23: task_types._AGENTS gains `executor` after `runner` for debug and experiment (executor-vs-runner alignment); failure was "debug, plan-lite, ... runner, kernel-design-impl not found"; verdict: TEST-WRONG; evidence: .laiath/scripts/task_types.py:25-29; action: expected lists updated.
        for t, ags in (("debug", "debug, plan-lite, implement, check, runner, executor, kernel-design-impl"), ("doc", "implement, check"), ("experiment", "runner, executor, debug")):
            self.typed(t)
            d = self.raw("scope it\n", agent="scope")[0]
            self.assertIn("light `%s` task" % t, d)
            self.assertIn(ags, d)

    def test_scope_dispatch_allowed_for_heavy_and_untyped(self):
        for t in (None, "model-enable"):
            self.typed(t)
            self.assertIsNone(self.raw("scope it\n", agent="scope")[0], t)

    def test_scope_dispatch_light_with_scope_json_allowed(self):
        self.typed("doc")
        self.write(os.path.join("scope", "scope.json"), "{}")
        self.assertIsNone(self.raw("scope it\n", agent="scope")[0])

    def test_task_types_import_failure_fails_closed(self):
        self.typed("debug")
        hook_root = os.path.abspath(os.path.join(HERE, "..", ".."))
        hook_root = os.path.dirname(hook_root)  # repo root holding .claude/ and .laiath/
        tmp = tempfile.mkdtemp()
        try:
            hd = os.path.join(tmp, ".claude", "hooks")
            os.makedirs(hd)
            # HOOK-CHANGE-TRIAGE 2026-12-21 test_implement_dispatch_gate.py: same import closure as the stub above; verdict: TEST-WRONG
            for fn in ("implement-dispatch-gate.py", "_hook_errors.py", "_task_pointer.py", "_safe_io.py"):
                shutil.copy(os.path.join(HERE, "..", fn), hd)
            shutil.copytree(os.path.join(hook_root, ".laiath", "scripts"), os.path.join(tmp, ".laiath", "scripts"),
                            ignore=shutil.ignore_patterns("tests", "__pycache__"))
            os.remove(os.path.join(tmp, ".laiath", "scripts", "task_types.py"))
            payload = {"tool_name": "Agent", "tool_input": {"subagent_type": "plan", "prompt": "design it\n"}}
            env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, LAIATH_HOOK_ERROR_LOG=self.herr_log)
            env.pop("LAIATH_HEADLESS_GOAL", None)
            r = subprocess.run([sys.executable, os.path.join(hd, "implement-dispatch-gate.py")],
                               input=json.dumps(payload), text=True, capture_output=True, env=env, cwd=self.root)
            self.assertEqual(r.returncode, 0, r.stderr)
            out = json.loads(r.stdout)["hookSpecificOutput"]
            self.assertEqual(out["permissionDecision"], "deny")
            self.assertIn("plan L1 blocked: scope check error", _full_deny_text(out))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestPrReviewGate(Round6Base):
    """WP7b (C1/C2/C3b/C8): pr-review plan L1 needs R1 + R1b; implement writes only drivers under the task dir."""

    def typed(self, t):
        with open(os.path.join(self.root, self.TASK, "task.json"), "w", encoding="utf-8") as f:
            json.dump({"meta": {"task_type": t}}, f)

    def plan(self):
        return self.raw("design it\n", agent="plan")[0]

    def valid_r1(self):
        """R1 + R1b built from the REAL producers: `_test_pr_impact.scenario` makes a throwaway base/head git repo
        and runs `pr_impact.scan` (pr-intake.json carries the worktree, so check_findings re-derives base_keys,
        registry_changes and the item key set); reach.json keeps every scanned item."""
        scripts = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), ".laiath", "scripts")
        for p in (scripts, os.path.join(scripts, "tests")):
            if p not in sys.path:
                sys.path.insert(0, p)
        import pr_impact
        import pr_review
        import _test_pr_impact as tpi
        meta_old = os.environ.get(pr_impact.METADATA_ENV)
        src, _wt, imp = tpi.scenario({tpi.EB + "/layers/rope.rs": "pub fn rope() { 1; }\n"})
        root = src.parent
        self.addCleanup(tpi._rm, root)
        self.addCleanup(lambda: os.environ.pop(pr_impact.METADATA_ENV, None) if meta_old is None
                        else os.environ.__setitem__(pr_impact.METADATA_ENV, meta_old))
        intake = json.loads((src / "pr-intake.json").read_text(encoding="utf-8"))
        intake["number"] = 7
        self.write("pr-intake.json", json.dumps(intake))
        self.write("impact.json", (src / "impact.json").read_text(encoding="utf-8"))
        self.write("pr-body.md", "body\n")
        pin = {"head_sha": imp["head_sha"], "merge_base": imp["merge_base"], "number": 7}
        self.write(os.path.join("scope", "pr-scope.json"), json.dumps({
            "schema": pr_review.SCOPE_SCHEMA, "pr": pin,
            "claims": [], "classes": [], "required_paths": [],
            "paths": {p: {"claimed": False, "diff_reached": False} for p in pr_review.PARTS}}))
        self.write(os.path.join("scope", "reach.json"), json.dumps({"schema": "laiath.reach/v1", "items": [
            {"key": i["key"], "claimed": False, "source": "mechanical", "kept": True} for i in imp["items"]]}))
        tdir = os.path.join(self.root, self.TASK)
        # the fixture must be clean under today's producers, else a pass here proves nothing
        self.assertEqual(list(pr_review.scope_findings(tdir)) + list(pr_impact.check_findings(tdir)), [])
        self.assertTrue(imp["items"])

    def test_plan_denied_without_pr_scope(self):
        self.typed("pr-review")
        d = self.plan()
        self.assertIn("pr-review task", d)
        self.assertIn("scope-missing", d)
        self.assertIn("intake-missing", d)

    def test_plan_allowed_with_valid_scope_and_reach(self):
        self.typed("pr-review")
        self.valid_r1()
        self.assertIsNone(self.plan())

    def test_plan_denied_when_reach_missing(self):
        self.typed("pr-review")
        self.valid_r1()
        os.remove(os.path.join(self.root, self.TASK, "scope", "reach.json"))
        self.assertIn("reach-missing", self.plan())

    def test_fe_task_unchanged(self):
        self.typed("feature-enable")
        d = self.plan()
        self.assertNotIn("pr-review task", d or "")

    def pr_impl(self, name, files):
        led = oledger([("implement", "in_progress")])
        b = ".laiath/tasks/t1/wp/%s.md" % name
        led["items"]["t1"]["brief"] = b
        self.set_ledger(led)
        self.write(os.path.join("wp", name + ".md"),
                   "est_calls: 5\n\n# %s\n\n## Files\n%s\n\n## ULT\nnone: x\n" % (name, files))
        return self.raw("WP-BRIEF: %s\n" % b)[0]

    def test_implement_laiath_files_denied(self):
        self.typed("pr-review")
        d = self.pr_impl("WP-V1", "- `laiath/crates/x/src/lib.rs`")
        self.assertIn("validation drivers", d)
        self.assertIn("laiath/crates/x/src/lib.rs", d)

    def test_implement_non_driver_brief_denied(self):
        self.typed("pr-review")
        d = self.pr_impl("WP1", "- `.laiath/tasks/t1/scenarios/a.py`")
        self.assertIn("validation drivers", d)

    def test_implement_scenarios_only_allowed(self):
        self.typed("pr-review")
        d = self.pr_impl("WP-V1", "- `.laiath/tasks/t1/scenarios/a.py`")
        self.assertIsNone(d)

    def test_files_prose_names_ignored(self):
        self.typed("pr-review")
        files = ("- `.laiath/tasks/t1/scenarios/a.py` - driver, see `laiath/x.rs`\n"
                 "Do not edit `_decision_common.py`")
        self.assertIsNone(self.pr_impl("WP-V1", files))
        d = self.pr_impl("WP-V2", files + "\n- `laiath/crates/x/src/lib.rs`")
        self.assertIn("validation drivers", d)
        self.assertIn("laiath/crates/x/src/lib.rs", d)
        self.assertNotIn("_decision_common.py", d)

    def test_stage_brief_allowed_without_files_section(self):
        # a Build+ULT stage brief runs commands: allowed in a pr-review task with no `## Files` paths
        self.typed("pr-review")
        self.assertIsNone(self.pr_impl("WP-BUILD-ULT", ""))
        self.assertIsNone(self.pr_impl("WP-BUILD-ULT-S3q-gpu", ""))

    def test_stage_brief_prefix_only_name_denied(self):
        self.typed("pr-review")
        self.assertIn("validation drivers", self.pr_impl("WP-BUILD-ULTX", ""))
        self.assertIn("validation drivers", self.pr_impl("WP1", ""))


GGUF_HEADS = ("Inputs", "Metadata diff", "Tensor diff", "Layer pattern", "Tokenizer and chat template",
              "Nearest integrated model", "Engine impact", "Kernel impact", "Risks")


class TestEpicPlanMarkerGate(TestTaskTypeGate):
    """EPIC-PLAN binding check: admitted only for the s0 session on its own task, after s0 ran its own scope;
    the ordinary plan checks (start stages, scope) always run."""
    MARK = "EPIC-PLAN: .laiath/tasks/t1\n"

    def s0(self, rm=True):
        """Full s0 fixture: typed model-enable, start stages done, valid scope.json with a roadmap, no plan.md."""
        self.typed("model-enable")
        fix = TestPlanScopeGate.FIX
        with open(os.path.join(fix, "prd.md"), "rb") as f:
            data = f.read()
        with open(os.path.join(self.root, self.TASK, "prd.md"), "wb") as f:  # bytes: prd_sha256 must match
            f.write(data)
        with open(os.path.join(fix, "scope.json"), encoding="utf-8") as f:
            d = json.load(f)
        d["platforms"] = [{"id": "p1", "kind": "iGFX", "os": "windows", "exec_target": {"kind": "local", "ref": "local"},
                           "source": "user", "user_quote": "run it here"}]  # covers platforms-input.json p1
        if rm:
            d["roadmap"] = [{"id": "S1", "title": "core", "depends_on": [], "exit_criteria": ["done"], "capabilities": []}]
        self.write(os.path.join("scope", "scope.json"), json.dumps(d))

    def put_task(self, mutate):
        p = os.path.join(self.root, self.TASK, "task.json")
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        mutate(d)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(d, f)

    def run_plan(self, prompt, env=None, session=None, headless=False):
        from unittest import mock
        with mock.patch.dict(os.environ):
            for k in ("LAIATH_EPIC_DRIVER", "LAIATH_EPIC_SESSION"):
                os.environ.pop(k, None)
            if env:
                os.environ["LAIATH_EPIC_DRIVER"] = env
            if session is not None:
                os.environ["LAIATH_EPIC_SESSION"] = session
            return self.raw(prompt, agent="plan", headless=headless)[0]

    def ext(self, prompt=None, session="0"):
        return self.run_plan(prompt or "epic\n" + self.MARK, "external", session)

    def test_a_s0_admitted(self):
        self.s0()
        self.assertIsNone(self.ext())

    def test_a2_absolute_marker_admitted(self):
        self.s0()
        self.assertIsNone(self.ext("epic\nEPIC-PLAN: /work/laiath/.laiath/tasks/t1\n"))

    def test_b_session_2_denied(self):
        self.s0()
        d = self.ext(session="2")
        self.assertIn("epic-plan-bind", d)
        self.assertIn("LAIATH_EPIC_SESSION", d)

    def test_b2_session_unset_denied(self):
        self.s0()
        d = self.ext(session=None)
        self.assertIn("epic-plan-bind", d)
        self.assertIn("unset", d)

    def test_c_epic_tests_denied(self):
        self.s0()
        self.put_task(lambda d: d["meta"].update({"epic_tests": {"plan_file": "x"}}))
        self.assertIn("meta.epic_tests", self.ext())

    def test_d_parent_other_task_denied(self):
        self.s0()
        self.write("epic-plan.json", json.dumps({"parent": ".laiath/tasks/other", "sessions": []}))
        self.assertIn("names another task", self.ext())

    def test_d2_parent_this_task_admitted(self):
        self.s0()
        self.write("epic-plan.json", json.dumps({"parent": ".laiath/tasks/t1", "sessions": []}))
        self.assertIsNone(self.ext())

    def test_e_untyped_no_scope_denied(self):
        with open(os.path.join(self.root, self.TASK, "task.json"), "w", encoding="utf-8") as f:
            json.dump({"createdTs": "2026-11-01T00:00:00Z"}, f)
        d = self.ext()
        self.assertIn("epic-plan-bind", d)
        self.assertIn("scope", d)
        self.assertIn("EPIC-PLAN maps scope.roadmap", d)

    def test_e2_scope_without_roadmap_denied(self):
        self.s0(rm=False)
        self.assertIn("EPIC-PLAN maps scope.roadmap", self.ext())

    def test_f_plan_md_denied(self):
        self.s0()
        self.write("plan.md", "# plan\n")
        self.assertIn("plan.md already exists", self.ext())

    def test_g_second_task_denied(self):
        self.s0()
        t2 = os.path.join(self.root, ".laiath", "tasks", "t2")
        os.makedirs(t2, exist_ok=True)
        with open(os.path.join(t2, "task.json"), "w", encoding="utf-8") as f:
            json.dump({"createdTs": "2026-11-01T00:00:00Z"}, f)
        d = self.ext("epic\n" + self.MARK + "plan L1 for .laiath/tasks/t2\n")
        self.assertIn("names a task other than", d)

    def test_h_no_driver_marker_inert(self):
        self.s0()
        self.assertIsNone(self.run_plan("epic\n" + self.MARK, None, "0"))
        # ordinary checks decide: an untyped fresh task is still held by the start stages
        with open(os.path.join(self.root, self.TASK, "task.json"), "w", encoding="utf-8") as f:
            json.dump({"createdTs": "2026-11-01T00:00:00Z"}, f)
        self.assertIn("start-stages", self.run_plan("epic\n" + self.MARK, None, "0"))
        self.assertIn("start-stages", self.run_plan("epic\n" + self.MARK, "internal", "0"))

    def test_no_bypass_start_stages_still_checked(self):
        self.s0()
        os.remove(os.path.join(self.root, self.TASK, "host-ready.json"))
        self.assertIn("start-stages", self.ext())

    def test_headless_subtask_still_required(self):
        self.s0()
        self.assertIn("subtask-line", self.run_plan("epic\n" + self.MARK, "external", "0", headless=True))

    def test_gguf_marker_does_not_bypass_epic_bind(self):
        """F1: a prompt with both GGUF-ANALYSIS and EPIC-PLAN lines, GGUF analysis pending, in session 2 -> deny."""
        self.s0()
        self.put_task(lambda d: d.update({"createdTs": "2026-11-01T00:00:00Z"}) or d["meta"].update({"epic_tests": {"plan_file": "x"}}))
        with open(os.path.join(self.root, self.TASK, "prd.md"), "wb") as f:
            f.write(b"Enable Foo-Q8_0.gguf\n")
        gp = os.path.join(self.root, self.TASK, "gguf-analysis.md")
        if os.path.exists(gp):
            os.remove(gp)
        gm = "GGUF-ANALYSIS: .laiath/tasks/t1\n"
        d = self.run_plan("epic\n" + gm + self.MARK, "external", "2")
        self.assertIn("epic-plan-bind", d)


class TestScopeGgufGate(Round6Base):
    """GGUF-before-scope: scope dispatch held until gguf-analysis.md is complete (plan.md C4)."""
    MARK = "GGUF-ANALYSIS: .laiath/tasks/t1\n"

    def task(self, ts="2026-10-21T00:00:00Z", prd=b"Enable Foo-Q8_0.gguf\n"):
        with open(os.path.join(self.root, self.TASK, "task.json"), "w", encoding="utf-8") as f:
            json.dump({"createdTs": ts}, f)
        if prd is not None:
            with open(os.path.join(self.root, self.TASK, "prd.md"), "wb") as f:
                f.write(prd)

    def analysis(self, heads=GGUF_HEADS):
        self.write("gguf-analysis.md", "".join("## %s\nx\n" % h for h in heads))

    def scope(self, headless=False):
        return self.raw("map it\n", agent="scope", headless=headless)[0]

    def marker_plan(self):
        return self.raw("analyse\n" + self.MARK, agent="plan")[0]

    def test_scope_gguf_denied_without_analysis(self):
        self.task()
        d = self.scope()
        for needle in ("subagent_type: plan", "GGUF-ANALYSIS: .laiath/tasks/t1", "gguf-analysis.md"):
            self.assertIn(needle, d)
        self.analysis(GGUF_HEADS[:-1])
        d = self.scope()
        self.assertIn("Risks", d)
        self.assertIn("GGUF-ANALYSIS:", d)

    def test_scope_gguf_denied_headless_names_subtask(self):
        self.task()
        d = self.scope(True)
        for needle in ("--owner plan", "SUBTASK: t<N>", "GGUF-ANALYSIS:"):
            self.assertIn(needle, d)
        self.assertNotIn("subtasks.py add", self.scope(False))

    def test_scope_allowed_with_analysis(self):
        self.task()
        self.analysis()
        self.assertIsNone(self.scope())

    def test_scope_allowed_no_gguf(self):
        self.task(prd=b"Fix a typo in the docs\n")
        self.assertIsNone(self.scope())
        self.task(ts="2026-10-19T00:00:00Z")  # pre-cutoff task naming a .gguf
        self.assertIsNone(self.scope())

    def test_scope_gguf_error_fails_closed(self):
        stub = os.path.join(self.root, "stubroot")
        os.makedirs(os.path.join(stub, ".claude", "hooks"))
        os.makedirs(os.path.join(stub, ".laiath", "scripts", "common"))
        hook = os.path.join(stub, ".claude", "hooks", "implement-dispatch-gate.py")
        # HOOK-CHANGE-TRIAGE 2026-12-21 test_implement_dispatch_gate.py: the gate imports _task_pointer (and _safe_io) for the session pointer; verdict: TEST-WRONG
        for fn in ("implement-dispatch-gate.py", "_hook_errors.py", "_task_pointer.py", "_safe_io.py"):
            shutil.copy(os.path.join(HERE, "..", fn), os.path.join(stub, ".claude", "hooks", fn))
        with open(os.path.join(stub, ".laiath", "scripts", "scope_validate.py"), "w", encoding="utf-8") as f:
            f.write("def enable_flow_required(d):\n    return False\n\n\ndef gguf_stage_required(d):\n    raise RuntimeError('boom')\n")
        with open(os.path.join(stub, ".laiath", "scripts", "stage_io.py"), "w", encoding="utf-8") as f:
            f.write("def next_stage(d):\n    return 'done', 'STAGE-IO next: done'\n")
        with open(os.path.join(stub, ".laiath", "scripts", "common", "paths.py"), "w", encoding="utf-8") as f:
            f.write("def get_current_task_abs(root):\n    return None\n")
        payload = {"tool_name": "Agent", "tool_input": {"subagent_type": "scope",
                                                         "prompt": "map .laiath/tasks/t1\n"}}
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, LAIATH_HOOK_ERROR_LOG=self.herr_log)
        env.pop("LAIATH_HEADLESS_GOAL", None)
        r = subprocess.run([sys.executable, hook], input=json.dumps(payload), text=True,
                           capture_output=True, env=env, cwd=self.root)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)["hookSpecificOutput"]
        self.assertEqual(out.get("permissionDecision"), "deny")
        self.assertIn("boom", out["permissionDecisionReason"])

    def test_gguf_marker_denied_on_non_gguf_task(self):
        self.task(prd=b"Fix a typo\n")
        self.assertIn("scope.json", self.marker_plan())
        self.task(ts="2026-10-19T00:00:00Z")
        self.assertIn("scope.json", self.marker_plan())

    def test_gguf_marker_denied_when_analysis_complete(self):
        self.task()
        self.assertIsNone(self.marker_plan())
        self.analysis()
        self.assertIn("scope.json", self.marker_plan())

    def test_gguf_marker_admitted_while_start_stages_open(self):
        """O-1: an untyped task at stage S0 that is a GGUF task admits the `GGUF-ANALYSIS:` plan dispatch.

        The marker check runs before the S0/S0b/S1 start-of-task check, so the analysis spawn that precedes scope
        is not held by a stage it does not depend on; a plan dispatch without the marker is still held at S0.
        """
        self.task(ts="2026-11-01T00:00:00Z")
        d = self.raw("design it\n.laiath/tasks/t1\n", agent="plan")[0]
        self.assertIn("has not finished the start-of-task stages", d)
        self.assertIn("STAGE-IO next: S0", d)
        self.assertIsNone(self.marker_plan())

    def test_gguf_stray_plan_md_still_holds_scope(self):
        self.task()
        self.write("plan.md", "# stray\n")
        self.assertIn("GGUF-ANALYSIS:", self.scope())
        self.assertIsNone(self.marker_plan())

    def test_scope_declared_gguf_holds_rescope(self):
        self.task(prd=b"Enable the new model\n")
        self.assertIsNone(self.scope())
        self.write(os.path.join("scope", "scope.json"), json.dumps({"gguf_analysis": "gguf-analysis.md"}))
        self.assertIn("GGUF-ANALYSIS: .laiath/tasks/t1", self.scope())
        self.assertIsNone(self.marker_plan())
        self.analysis()
        self.assertIsNone(self.scope())

    def test_scope_no_gguf_bad_input_allowed(self):
        self.task(prd=b"\xff\xfe\x80 bad bytes\n")
        self.assertIsNone(self.scope())
        self.task(ts="2026-10-19T00:00:00Z", prd=b"\xff\xfe\x80 bad bytes\n")
        self.assertIsNone(self.scope())

    def test_order_chain(self):
        self.task()
        self.assertIn("GGUF-ANALYSIS:", self.scope())
        self.assertIsNone(self.marker_plan())
        self.analysis()
        self.assertIsNone(self.scope())
        self.assertIn("scope.json", self.marker_plan())
        fix = os.path.join(TestPlanScopeGate.FIX, "..", "i1490")
        with open(os.path.join(fix, "prd.md"), "rb") as f:
            self.task(prd=f.read())
        with open(os.path.join(fix, "scope.json"), encoding="utf-8") as f:
            d = json.load(f)
        d["gguf_analysis"] = "gguf-analysis.md"
        self.write(os.path.join("scope", "scope.json"), json.dumps(d))
        self.assertIsNone(self.raw("design it\n", agent="plan")[0])

    def test_gguf_marker_trailing_period_stripped(self):
        self.task()
        self.assertIsNone(self.raw("analyse\nGGUF-ANALYSIS: .laiath/tasks/t1.\n", agent="plan")[0])
        self.analysis()
        self.assertIn("scope.json", self.raw("analyse\nGGUF-ANALYSIS: .laiath/tasks/t1.\n", agent="plan")[0])


VALIDATION_STATUS = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".laiath", "scripts", "validation_status.py"))


class TestRA(Round6Base):
    """Runtime-assumption gate (plan.md 6.4): RA verify lines deny implement before the first implement completes."""
    TDIR_REL = ".laiath/tasks/t1"
    RA_BLOCK = ("## 5. Runtime assumptions\n```yaml\nra:\n  - id: RA-1\n    class: bound\n"
                "    claim: \"the helper prints hello (x.py:1)\"\n    why: the design relies on it\n"
                "    consequence: revise the helper call\n    check:\n      machine: local\n"
                "      cmd: \"echo hello\"\n      expect: %s\n      timeout_s: 60\n```\n")
    SENT = "HEAD validation starts after the last implement WP reports"

    def plan_ra(self, expect="hello", extra=""):
        self.write("plan.md", "# P\n" + self.RA_BLOCK % expect + extra)

    def ra_run(self):
        """Run the real `validation_status.py ra` on the tmp task dir (one local `echo` check); return its exit code."""
        tdir = os.path.join(self.root, self.TASK)
        r = subprocess.run([sys.executable, VALIDATION_STATUS, "ra", tdir], capture_output=True, text=True,
                           cwd=os.path.dirname(os.path.dirname(VALIDATION_STATUS)), timeout=120)
        return r.returncode, r.stdout + r.stderr

    def load_hook(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("idg_mod_ra", HOOK)
        g = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(g)
        return g

    def check_in_process(self, g, ledger_items=None):
        """Call `_check_redteam` for the t1 WP1 brief; return (result, deny_stdout)."""
        import contextlib
        import io
        from unittest import mock
        buf = io.StringIO()
        out = None
        env = {"LAIATH_HOOK_ERROR_LOG": self.herr_log}
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(buf):
            try:
                out = g._check_redteam("WP-BRIEF: %s\n" % B1, self.root, ledger_items or oledger([("implement", "in_progress")]))
            except SystemExit:
                out = "DENY"
        return out, buf.getvalue()

    def test_ra_unrun_denies(self):
        self.testset("[MAINT]")
        self.plan_ra()
        d, _ = self.impl()
        self.assertIsNotNone(d)
        self.assertIn("RA-1", d)
        self.assertIn("unrun", d)
        self.assertIn("validation_status.py ra .laiath/tasks/t1", d)
        self.assertIn("runner", d)
        # an M1 task with a clean red-team file is held by the same RA rows
        self.testset("[FE]")
        self.write("testset-redteam.md", "OK testset covers the mutation classes\n")
        d, _ = self.impl()
        self.assertIn("RA-1", d)
        self.assertIn("validation_status.py ra .laiath/tasks/t1", d)
        # the REDTEAM-FAILED fallback branch is held too
        self.write("testset-redteam.md", "REDTEAM-FAILED red-team crashed at start\n")
        d, _ = self.impl()
        self.assertIn("RA-1", d)
        # a run of the checks clears the unrun state
        rc, out = self.ra_run()
        self.assertEqual(rc, 0, out)
        d, ctx = self.impl()
        self.assertIsNone(d)
        self.assertIn("REDTEAM-MISSING", ctx)
        # past the first completed implement the rows are no longer asked for
        self.testset("[MAINT]")
        os.remove(os.path.join(self.root, self.TASK, "ra-results.json"))
        led = oledger([("implement", "in_progress"), ("implement", "completed")])
        led["items"]["t1"]["brief"] = B1
        self.set_ledger(led)
        self.assertEqual(self.raw("WP-BRIEF: %s\n" % B1), (None, None))

    def test_ra_undisposed_fail_denies(self):
        self.testset("[MAINT]")
        self.plan_ra(expect="never-printed")
        rc, out = self.ra_run()
        self.assertEqual(rc, 3, out)
        d, _ = self.impl()
        self.assertIsNotNone(d)
        self.assertIn("RA-1", d)
        self.assertIn("L2-RT", d)
        self.assertNotIn("never ran", d)
        self.plan_ra(expect="never-printed",
                     extra="## Red-team disposition\nRA-1 | revise -> WP1: use another helper instead\n")
        self.assertEqual(self.impl(), (None, None))

    def test_no_ra_heading_no_call(self):
        from unittest import mock
        g = self.load_hook()
        self.testset("[MAINT]")
        for plan in ("# P\n## Design\nno runtime section\n",
                     "# P\n## Runtime assumptions\nnone: no claim about runtime behaviour here\n"):
            self.write("plan.md", plan)
            with mock.patch.object(g.subprocess, "run", side_effect=AssertionError("verify must not run")):
                out, printed = self.check_in_process(g)
            self.assertIsNone(out)
            self.assertEqual(printed, "")
        os.remove(os.path.join(self.root, self.TASK, "plan.md"))
        self.assertEqual(self.impl(), (None, None))

    def test_ra_verify_timeout_fails_closed(self):
        from unittest import mock
        g = self.load_hook()
        self.testset("[MAINT]")
        self.plan_ra()
        tdir = os.path.join(self.root, self.TASK)
        with mock.patch.dict(os.environ, {"LAIATH_HOOK_ERROR_LOG": self.herr_log}):
            err = []
            with mock.patch.object(g.subprocess, "run", side_effect=g.subprocess.TimeoutExpired("x", 8)):
                self.assertIsNone(g._redteam_open_plan_ids(tdir, err))
            self.assertEqual(err, ["timeout"])
            err = []
            with mock.patch.object(g.subprocess, "run", return_value=mock.Mock(returncode=1, stdout="", stderr="boom")):
                self.assertIsNone(g._redteam_open_plan_ids(tdir, err))
            self.assertEqual(err, ["rc 1"])
        with mock.patch.object(g.subprocess, "run", side_effect=g.subprocess.TimeoutExpired("x", 8)):
            out, printed = self.check_in_process(g)
        self.assertEqual(out, "DENY")
        self.assertIn("timeout", printed)
        self.assertIn("redteam .laiath/tasks/t1 --verify --only plan", printed)
        # an M1 task with no RA block keeps the old rule: a tool error allows
        self.write("plan.md", "# P\n## Design\nno runtime section\n")
        self.testset("[FE]")
        self.write("testset-redteam.md", "OK testset covers the mutation classes\n")
        with mock.patch.object(g.subprocess, "run", side_effect=g.subprocess.TimeoutExpired("x", 8)):
            out, printed = self.check_in_process(g)
        self.assertIsNone(out)
        self.assertEqual(printed, "")

    def test_runner_ra_line_allowed(self):
        self.testset("[MAINT]", cases=[("V06", "echo V06")])
        self.plan_ra()
        led = oledger([("runner", "in_progress"), ("implement", "pending")])
        led["items"]["t2"]["brief"] = B1
        self.set_ledger(led)
        tool = "python .laiath/scripts/validation_status.py"
        ra_line = "SUBTASK: t1\nRun `%s ra .laiath/tasks/t1` once, before V06 runs.\n" % tool
        self.assertIsNone(self.raw(ra_line, "runner", headless=True)[0])
        control = ra_line.replace(" ra .laiath", " status .laiath")
        self.assertIn(self.SENT, self.raw(control, "runner", headless=True)[0])
        # implement waits for the RA run; once every row has an ok record the WP dispatch passes
        d, _ = self.raw("WP-BRIEF: %s\n" % B1, headless=True)
        self.assertIn("RA-1", d)
        self.assertIn("unrun", d)
        rc, out = self.ra_run()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.raw("WP-BRIEF: %s\n" % B1, headless=True), (None, None))

    def test_ra_form_error_denies_with_plan_hint(self):
        self.testset("[MAINT]")
        self.write("plan.md", "# P\n## Runtime assumptions\n```yaml\nra: not-a-list\n```\n")
        d, _ = self.impl()
        self.assertIsNotNone(d)
        self.assertIn("RA-FORM", d)
        self.assertIn("## Runtime assumptions", d)
        self.assertIn("plan.md", d)
        self.plan_ra()
        d, _ = self.impl()
        self.assertNotIn("RA-FORM", d)


class TestPrepStage(Round6Base):
    """C-GATE (plan.md 6.5): `--tier prep` is admitted while a WP is pending; a named non-prep HEAD run is denied,
    with or without `AD-HOC-SWEEP:`, while a tier0 case's WP has no implement item; the ledger is per task."""
    TOOL = "python .laiath/scripts/validation_status.py"
    SENT = "HEAD validation starts after the last implement WP reports"
    B_OTHER = ".laiath/tasks/other/wp/WP1.md"
    ADHOC = "AD-HOC-SWEEP: phase-A prerequisite measurement before tier0\n"

    def setUp(self):
        super().setUp()
        cases = (("V06", "tier0", "[WP1]"), ("V07", "prep", "[WP1]"), ("V09", "tier0", "[WP2]"),
                 ("V20", "tier1", "[WP9]"))
        self.write("validation-testset.yaml", "task_type: [FE]\ncases:\n" + "".join(
            "  - id: %s\n    tier: %s\n    wp: %s\n    run:\n      cmd: \"echo %s\"\n" % (i, t, w, i)
            for i, t, w in cases))

    def led(self, *impl):
        """impl: (status, brief) per implement item; runner is t1."""
        led = oledger([("runner", "in_progress")] + [("implement", st) for st, _ in impl])
        for n, (_, b) in enumerate(impl, 2):
            led["items"]["t%d" % n]["brief"] = b
        self.set_ledger(led)

    def run_r(self, prompt):
        return self.raw("SUBTASK: t1\n" + prompt, "runner", headless=True)[0]

    def test_tier_prep_allowed_while_wp_pending(self):
        self.led(("completed", B1), ("pending", B2))
        self.assertIsNone(self.run_r("`" + self.TOOL + " run t1 --tier prep`\n"))
        self.assertIsNone(self.run_r(self.TOOL + " run t1 --tier=prep\n"))
        # the pending-WP rule itself is unchanged for any other HEAD run
        self.assertIn(self.SENT, self.run_r(self.TOOL + " run t1 --tier tier0\n"))

    def test_adhoc_named_denied_unregistered_phase(self):
        self.led(("completed", B1))
        d = self.run_r(self.ADHOC + self.TOOL + " run t1 V06\n")
        self.assertIsNotNone(d)
        self.assertIn(self.SENT, d)
        self.assertIn("WP2", d)
        self.assertNotIn("WP9", d)  # a tier1 case's later docs WP is not an unregistered tier0 phase
        self.assertIn("run t1 --tier prep", d)

    def test_adhoc_named_prep_case_allowed(self):
        self.led(("completed", B1))
        self.assertIsNone(self.run_r(self.ADHOC + self.TOOL + " run t1 V07\n"))
        self.led(("completed", B1), ("pending", B2))
        self.assertIsNone(self.run_r(self.ADHOC + self.TOOL + " run t1 V07\n"))

    def test_fix_verify_still_allowed(self):
        self.led(("completed", B1))
        pre = "FIX-VERIFY: V06\n"
        self.assertIsNone(self.run_r(pre + self.TOOL + " run t1 V06\n"))
        self.assertIn(self.SENT, self.run_r(pre + self.TOOL + " run t1 V09\n"))
        self.assertIsNone(self.run_r(self.TOOL + " run t1 V06 --at-base\n"))
        self.assertIsNone(self.run_r(self.TOOL + " probe t1\n"))
        self.assertIsNone(self.run_r(self.TOOL + " ra t1\n"))

    def test_named_run_no_adhoc_denied_unregistered_phase(self):
        self.led(("completed", B1))
        d = self.run_r(self.TOOL + " run t1 V06\n")
        self.assertIsNotNone(d)
        self.assertIn(self.SENT, d)
        self.assertIn("run t1 --tier prep", d)
        # sweeps keep their own tier gates (UNSTARTED-WP is dropped there): no deny from this rule
        self.assertIsNone(self.run_r(self.TOOL + " run t1 --tier tier0\n"))

    def test_adhoc_named_allowed_after_implement_with_postsweep_docs_wp(self):
        self.led(("completed", B1), ("completed", B2))  # WP9 (tier1 docs WP) is registered after the sweeps
        self.assertIsNone(self.run_r(self.ADHOC + self.TOOL + " run t1 V06\n"))
        self.assertIsNone(self.run_r(self.TOOL + " run t1 V20\n"))

    def test_mixed_line_prep_and_named_denied(self):
        for impl in ((("completed", B1), ("pending", B2)), (("completed", B1),)):
            self.led(*impl)
            d = self.run_r("`" + self.TOOL + " run t1 --tier prep` && `" + self.TOOL + " run t1 V06`\n")
            self.assertIsNotNone(d, impl)
            self.assertIn(self.SENT, d)
            self.assertIsNone(self.run_r("`" + self.TOOL + " run t1 --tier prep` && echo done\n"), impl)

    def test_other_task_ledger_ignored(self):
        self.led(("completed", B1), ("completed", B2), ("pending", self.B_OTHER))
        self.assertIsNone(self.run_r(self.TOOL + " run t1 V06\n"))
        # the other task's WP1 item does not register this task's WP1 either
        self.led(("pending", self.B_OTHER))
        d = self.run_r(self.TOOL + " run t1 V06\n")
        self.assertIsNotNone(d)
        self.assertIn("WP1", d)


class TestVerdictRecord(Base):
    """WP5b: FIX brief must be in a verdict record; unresolved escalate denies."""

    def wp(self, name):
        rel = ".laiath/tasks/t1/wp/%s.md" % name
        with open(os.path.join(self.root, rel), "w", encoding="utf-8") as f:
            f.write("# %s\n\nest_calls: 5\n" % name)
        self.regs = getattr(self, "regs", []) + [(rel, "pending")]
        self.set_ledger(ledger(self.regs))
        return rel

    def rec(self, verdict, fix=None, ts="2026-10-15T10:00:00+00:00"):
        d = {"ts": ts, "mode": "review", "sha": "abc1234", "verdict": verdict, "reason": "reason long enough here"}
        if fix:
            d["fix"] = fix
        with open(os.path.join(self.root, ".laiath", "tasks", "t1", "check-verdicts.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(d) + "\n")

    def plan(self, text):
        with open(os.path.join(self.root, ".laiath", "tasks", "t1", "plan.md"), "w", encoding="utf-8") as f:
            f.write(text)

    def disp(self, rel, agent="implement"):
        return self.run_hook("WP-BRIEF: %s\n" % rel, agent=agent)

    def test_fix_brief_after_escalate_denied(self):
        f1, f2 = self.wp("FIX1"), self.wp("FIX2")
        self.rec("not_clear", [f1], "2026-10-15T10:00:00+00:00")
        self.rec("not_clear", [f2], "2026-10-15T11:00:00+00:00")
        self.assertIsNone(self.disp(f2))
        self.rec("escalate", None, "2026-10-15T12:00:00+00:00")
        r = self.disp(f2)
        self.assertIsNotNone(r)
        self.assertIn("record", r.lower())
        self.assertIn("check_verdict.py record", r)
        self.assertIn("`plan`", r)

    def test_fix_brief_not_in_any_record_denied(self):
        f1, f3 = self.wp("FIX1"), self.wp("FIX3")
        self.rec("not_clear", [f1])
        self.assertIsNone(self.disp(f1))
        r = self.disp(f3)
        self.assertIn("not listed", r)
        self.assertIn("check_verdict.py record", r)
        self.assertIn("WP-<id>.md", r)  # deny text names the plan-originated alternative

    def test_same_review_fix_briefs_dispatchable(self):
        f1, f2 = self.wp("FIX1"), self.wp("FIX2")
        g = lambda *a: subprocess.run(["git", *a], cwd=self.root, capture_output=True, text=True, check=True)
        g("init", "-q")
        g("config", "user.email", "t@t")
        g("config", "user.name", "t")
        g("add", ".")
        g("commit", "-qm", "c1")
        sha = g("rev-parse", "HEAD").stdout.strip()
        cli = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".laiath", "scripts", "check_verdict.py"))
        r = subprocess.run([sys.executable, cli, "record", os.path.join(self.root, ".laiath", "tasks", "t1"),
                            "--mode", "review", "--sha", sha, "--verdict", "not_clear",
                            "--reason", "two fix briefs from one review", "--fix", f1, f2],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIsNone(self.disp(f1))
        self.assertIsNone(self.disp(f2))

    def test_any_brief_after_unresolved_escalate_denied(self):
        w9 = self.wp("WP9")
        self.rec("escalate")
        r9 = self.disp(w9)
        self.assertIn("`plan`", r9)
        # HOOK-CHANGE-TRIAGE: the escalate-open deny now ends with a DETAIL pointer to RECORD_HINT in check_verdict.py instead of pasting the rule text; verdict: TEST-WRONG; evidence: docs/standards/hook-script-programming-standard.md section 8 M1; action: the assertion pins the pointer in the deny text.
        self.assertIn("RECORD_HINT of .laiath/scripts/check_verdict.py", r9)
        self.assertIn("`plan`", self.disp(B1))

    def test_debug_citing_fix_after_escalate_denied(self):
        self.rec("escalate")
        r = self.run_hook("fix .laiath/tasks/t1/wp/FIX1.md please", agent="debug")
        self.assertIn("`plan`", r)
        self.assertIn("check_verdict.py record", r)

    def test_debug_without_fix_path_after_escalate_allowed(self):
        self.rec("escalate")
        self.assertIsNone(self.run_hook("diagnose .laiath/tasks/t1/ failure", agent="debug"))

    def test_resolved_escalate_allows_new_brief(self):
        w9 = self.wp("WP9")
        self.rec("escalate", None, "2026-10-15T12:00:00+00:00")
        self.assertIsNotNone(self.disp(w9))
        self.plan("# plan\nESCALATION-RESOLVED 2026-10-15T12:00:00+00:00\n")
        self.assertIsNone(self.disp(w9))

    def test_legacy_task_without_verdicts_unchanged(self):
        f9 = self.wp("FIX9")
        self.assertIsNone(self.disp(f9))
        self.assertIsNone(self.run_hook("see .laiath/tasks/t1/wp/FIX1.md", agent="debug"))

    # ---- fix-loop cap route (plan-listed FIX brief after an escalate) ----
    T1 = "2026-10-15T10:00:00+00:00"
    T2 = "2026-10-15T11:00:00+00:00"
    E1 = "2026-10-15T12:00:00+00:00"
    E2 = "2026-10-15T13:00:00+00:00"
    ULT = "## ULT\n| U<n> | req | design | est_min | command |\n|---|---|---|---|---|\n| U1 | r | d | 1 | `x` |\n"

    def brief(self, name, ult=True):
        rel = self.wp(name)
        with open(os.path.join(self.root, rel), "w", encoding="utf-8") as f:
            f.write("# %s\n\nest_calls: 5\n\n%s" % (name, self.ULT if ult else ""))
        return rel

    def cap_setup(self):
        """not_clear x2, escalate at E1; returns nothing."""
        self.rec("not_clear", [self.wp("FIX1")], self.T1)
        self.rec("not_clear", [self.wp("FIX2")], self.T2)
        self.rec("escalate", None, self.E1)

    def esc_rec(self, rec):
        with open(os.path.join(self.root, ".laiath", "tasks", "t1", "escalations.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def resolve(self, files, ts=None):
        """What `check_verdict.py resolve` writes: path + sha256 of each listed brief."""
        fix = []
        for rel in files:
            with open(os.path.join(self.root, rel), "rb") as f:
                fix.append({"path": rel, "sha256": hashlib.sha256(f.read()).hexdigest()})
        self.esc_rec({"kind": "resolution", "escalate_ts": ts or self.E1, "fix": fix,
                      "reason": "plan re-planned after the cap", "ts": "2026-11-10T06:00:00Z"})

    def answer(self, ts):
        self.esc_rec({"kind": "user-answer", "escalate_ts": ts, "quote": "go ahead with the sanctioned route",
                      "ts": "2026-11-10T06:00:00Z"})

    def test_cap_route_plan_listed_brief_allowed(self):
        self.cap_setup()
        f3 = self.brief("FIX3")
        self.resolve([f3])
        self.assertIsNone(self.disp(f3))

    def test_cap_route_bare_resolution_still_denies_unlisted(self):
        self.cap_setup()
        f3 = self.brief("FIX3")
        self.resolve([])
        self.assertIn("not listed", self.disp(f3))

    def test_cap_route_bookkeeping_clear_still_blocked(self):
        self.cap_setup()
        f3 = self.brief("FIX3")
        self.rec("not_clear", [f3], "2026-10-15T12:30:00+00:00")  # the old workaround
        r = self.disp(f3)
        self.assertIsNotNone(r)
        self.assertIn("`plan`", r)

    def test_cap_route_forged_ledger_and_plan_line_denied(self):
        # repro B: a plan.md line plus a forged plan ledger item no longer list a brief.
        self.cap_setup()
        f3 = self.brief("FIX3")
        self.plan("# plan\nESCALATION-RESOLVED %s fix: %s\n" % (self.E1, f3))
        data = ledger(self.regs)
        data["items"]["99"] = {"id": "99", "title": "plan", "owner": "plan", "kind": "plan",
                               "status": "completed", "created_at": "2026-10-15T12:10:00+00:00",
                               "ended_at": "2026-10-15T13:00:00+00:00"}
        self.set_ledger(data)
        r = self.disp(f3)
        self.assertIsNotNone(r)
        self.assertIn("not listed", r)
        self.assertIn("check_verdict.py resolve", r)

    def test_cap_route_brief_changed_after_resolve_denied(self):
        # repro C: the brief is edited after plan resolved the escalate.
        self.cap_setup()
        f3 = self.brief("FIX3")
        self.resolve([f3])
        self.assertIsNone(self.disp(f3))
        with open(os.path.join(self.root, f3), "a", encoding="utf-8") as f:
            f.write("\nextra scope added later\n")
        r = self.disp(f3)
        self.assertIsNotNone(r)
        self.assertIn("changed after plan resolved the escalate", r)

    def test_cap_route_unregistered_brief_denied(self):
        self.cap_setup()
        rel = ".laiath/tasks/t1/wp/FIX3.md"
        with open(os.path.join(self.root, rel), "w", encoding="utf-8") as f:
            f.write("# FIX3\n\nest_calls: 5\n\n%s" % self.ULT)
        self.resolve([rel])
        r = self.disp(rel)
        self.assertIsNotNone(r)
        self.assertIn("subtasks.py add", r)

    def test_cap_route_brief_without_ult_denied(self):
        self.cap_setup()
        f3 = self.brief("FIX3", ult=False)
        self.resolve([f3])
        self.assertIn("has no ## ULT row", self.disp(f3))
        with open(os.path.join(self.root, f3), "a", encoding="utf-8") as f:
            f.write("\n## ULT\nnone: doc-only change\n")
        # the edit changes the hash: the first resolution record no longer matches
        self.assertIn("changed after plan resolved", self.disp(f3))

    def test_cap_route_none_ult_brief_allowed(self):
        self.cap_setup()
        f3 = self.brief("FIX3", ult=False)
        with open(os.path.join(self.root, f3), "a", encoding="utf-8") as f:
            f.write("## ULT\nnone: doc-only change\n")
        # a `none:` line above the `## ULT` heading does not count
        f4 = self.brief("FIX4", ult=False)
        with open(os.path.join(self.root, f4), "a", encoding="utf-8") as f:
            f.write("none: reason above the heading\n\n## ULT\n\n## Next\nx\n")
        # one resolution per escalate (the first record wins; `resolve` refuses a second)
        self.resolve([f3, f4])
        self.assertIsNone(self.disp(f3))
        self.assertIn("has no ## ULT row", self.disp(f4))

    def test_cap_route_second_escalate_unresolved_denied(self):
        self.cap_setup()
        f3 = self.brief("FIX3")
        self.resolve([f3])
        self.rec("escalate", None, self.E2)
        r = self.disp(f3)
        self.assertIn("`plan`", r)
        self.assertIn(self.E2, r)

    def test_cap_route_second_escalate_needs_user_answer(self):
        # repro A at the gate: a 2nd escalate with no resolution between stays open until the user's answer is recorded.
        # HOOK-CHANGE-TRIAGE 2026-11-27 CV-GATE: check_verdict.py counts the interactive plan limit since the newest resolution;
        # failure was "unexpectedly None" (E1 was resolved before E2); verdict: TEST-WRONG; evidence:
        # .laiath/tasks/11-23-open-issue-census/wp/WP-CV-gate-text-and-open-loop.md:8 and :19 (a resolved escalate must not make the next loop hit the limit);
        # action: test edited (E1 stays unresolved), positive test added below.
        self.cap_setup()
        self.rec("escalate", None, self.E2)
        f3 = self.brief("FIX3")
        self.resolve([f3], self.E2)
        r = self.disp(f3)
        self.assertIsNotNone(r)
        self.assertIn(self.E2, r)
        self.assertIn("no user-answer record", r)
        self.answer(self.E2)
        self.assertIsNone(self.disp(f3))

    def test_cap_route_second_escalate_after_resolution_needs_no_user_answer(self):
        # the 2nd escalate of the task is the 1st of its loop once E1 is resolved: plan's resolution alone clears it
        self.cap_setup()
        self.resolve([])
        self.rec("escalate", None, self.E2)
        f3 = self.brief("FIX3")
        self.resolve([f3], self.E2)
        self.assertIsNone(self.disp(f3))

    def test_cap_route_unresolved_escalate_blocks_debug_fix(self):
        self.cap_setup()
        f3 = self.brief("FIX3")
        prompt = "fix .laiath/tasks/t1/wp/FIX3.md please"
        r = self.run_hook(prompt, agent="debug")
        self.assertIsNotNone(r)
        self.assertIn("`plan`", r)
        self.assertIn("escalations.jsonl", r)
        self.assertNotIn("plan.md has no line", r)
        self.resolve([f3])
        self.assertIsNone(self.run_hook(prompt, agent="debug"))

    def test_cap_route_ts_without_escalate_denied(self):
        self.rec("not_clear", [self.wp("FIX1")], self.T1)
        f3 = self.brief("FIX3")
        self.resolve([f3], self.T1)
        r = self.disp(f3)
        self.assertIsNotNone(r)
        self.assertIn("route-closed", r)

    def test_fix_named_variant_needs_listing(self):
        self.rec("not_clear", [self.wp("FIX1")], self.T1)
        f = self.wp("FIXnamed")
        r = self.disp(f)
        self.assertIsNotNone(r)
        self.assertIn("not listed", r)



class TestDeferredSettled(Round6Base):
    """WP8h RT-30: no implement dispatch while a scope-deferred item is unsettled."""
    FIX = os.path.join(HERE, "..", "..", "..", ".laiath", "scripts", "tests", "fixtures", "scope", "deferred")

    def setUp(self):
        super().setUp()
        with open(os.path.join(self.FIX, "prd.md"), "rb") as f:
            data = f.read()
        with open(os.path.join(self.root, self.TASK, "prd.md"), "wb") as f:
            f.write(data)
        with open(os.path.join(self.FIX, "scope.json"), encoding="utf-8") as f:
            self.scope = json.load(f)
        self.testset(task_type="[DOC]")

    def put(self, scope, plan):
        self.write(os.path.join("scope", "scope.json"), json.dumps(scope))
        self.write("plan.md", plan)

    def plan(self, rows):
        out = "# Plan\n## Scope decisions\n| C1 | include -> R1 |\n| C2 | deferred -> Q1 |\n| C3 | deferred -> Q2 |\n"
        out += "## Ledger\n| R | req | WP | f | Cases |\n|---|---|---|---|---|\n"
        out += "| R1 | D1: Add a widget cache layer to the request path | WP1 | a.py | V01 |\n"
        out += "## Deferred decisions\n" + "".join(rows)
        return out

    @staticmethod
    def row(n, pd):
        return "| Q%d | %s | exclude | by: %s | %s |\n" % (n, pd["choice"], pd["by"], pd["basis"])

    def test_implement_deferred_unsettled_denied(self):
        dq = self.scope["conclusions"]["deferred"]
        self.put(self.scope, self.plan([self.row(1, dq[0]["plan_decision"])]))
        d = self.impl()[0]
        self.assertIn("scope-deferred-unsettled", d)
        self.assertIn("Q2", d)

    def test_implement_deferred_settled_allowed(self):
        dq = self.scope["conclusions"]["deferred"]
        dq[1]["plan_decision"] = {"choice": "exclude", "outcome": "exclude", "basis": "user answer, relayed verbatim: \"no expiry for now\"",
                                  "by": "user", "revision": self.scope["revision"]}
        self.put(self.scope, self.plan([self.row(1, dq[0]["plan_decision"]), self.row(2, dq[1]["plan_decision"])]))
        d = self.impl()[0]
        self.assertIsNone(d, d)
        self.scope["conclusions"]["deferred"] = []
        self.put(self.scope, self.plan([]))
        self.assertIsNone(self.impl()[0])


class TestLiteCheck(Round6Base):
    """`lite-check` (plan.md C6): feature-lite implement dispatch needs a consistent plan-lite.md, matching brief count, FL testset."""
    GOOD = "# Plan lite\nLITE-CHECK: wps=1 files=3 kernel=no contract=no perf=no -> lite\n"
    FMT = "kernel=yes|no contract=yes|no perf=yes|no -> lite|upgrade"

    def setUp(self):
        super().setUp()
        self.set_type("feature-lite")
        self.write("plan-lite.md", self.GOOD)
        self.testset("[FL]")
        os.remove(os.path.join(self.root, self.TASK, "wp", "WP2.md"))  # one WP brief

    def set_type(self, t):
        self.write("task.json", json.dumps({"createdTs": "2026-10-01T00:00:00Z", "meta": {"task_type": t}}))

    def go(self, brief=B1):
        led = oledger([("implement", "in_progress")])
        led["items"]["t1"]["brief"] = brief
        self.set_ledger(led)
        return self.raw("WP-BRIEF: %s\n" % brief)[0]

    OVER = "# Plan lite\nLITE-CHECK: wps=2 files=12 kernel=no contract=yes perf=no -> %s\n"

    # HOOK-CHANGE-TRIAGE 2026-12-02: implement-dispatch-gate.py _check_lite user-forced marker is new (d-lite-user-forced); failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, implement-dispatch-gate.py _check_lite; these tests only add checks; action: test added.
    def test_user_forced_over_limits_allows(self):
        self.write("wp/WP2.md", "est_calls: 1\n")
        self.write("plan-lite.md", self.OVER % "lite (user-forced)")
        self.assertIsNone(self.go())

    def test_over_limits_without_marker_denies(self):
        self.write("wp/WP2.md", "est_calls: 1\n")
        self.write("plan-lite.md", self.OVER % "lite")
        self.assertIn("lite-check", self.go())

    def test_user_forced_upgrade_denies(self):
        self.write("wp/WP2.md", "est_calls: 1\n")
        self.write("plan-lite.md", self.OVER % "upgrade (user-forced)")
        self.assertIn("lite-check", self.go())

    # HOOK-CHANGE-TRIAGE 2026-12-02: implement-dispatch-gate.py _check_lite (lite-check) is new; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, implement-dispatch-gate.py _check_lite; these tests only add checks; action: test added.
    def test_consistent_allows(self):
        self.assertIsNone(self.go())

    def test_files_over_limit_denies(self):
        self.write("plan-lite.md", self.GOOD.replace("files=3", "files=9"))
        d = self.go()
        self.assertIn("lite-check", d)
        self.assertIn("set-type", d)

    def test_upgrade_denies(self):
        self.write("plan-lite.md", self.GOOD.replace("-> lite", "-> upgrade"))
        d = self.go()
        self.assertIn("lite-check", d)
        self.assertIn("set-type .laiath/tasks/t1 feature-enable", d)

    # HOOK-CHANGE-TRIAGE 2026-12-02: implement-dispatch-gate.py _check_lite (lite-check) is new; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, implement-dispatch-gate.py _check_lite; these tests only add checks; action: test added.
    def test_wps_mismatch_denies(self):
        self.write("plan-lite.md", self.GOOD.replace("wps=1", "wps=2"))
        self.assertIn("lite-check", self.go())

    def test_plan_md_denies(self):
        self.write("plan.md", "# P\n")
        self.assertIn("lite-check", self.go())

    def test_missing_line_denies(self):
        self.write("plan-lite.md", "# Plan lite\n")
        self.assertIn("lite-check", self.go())

    # HOOK-CHANGE-TRIAGE 2026-12-02: implement-dispatch-gate.py _check_lite (lite-check) is new; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, implement-dispatch-gate.py _check_lite; these tests only add checks; action: test added.
    def test_ra_heading_denies(self):
        self.write("plan-lite.md", self.GOOD + "\n## Runtime assumptions\n")
        self.assertIn("lite-check", self.go())

    def test_non_fl_testset_denies(self):
        self.testset("[MAINT]")
        self.assertIn("lite-check", self.go())

    def test_fix_brief_allows(self):
        self.write("plan-lite.md", "broken\n")
        self.write("wp/FIX1.md", "# F\nest_calls: 5\n")
        self.assertIsNone(self.go(".laiath/tasks/t1/wp/FIX1.md"))

    # HOOK-CHANGE-TRIAGE 2026-12-02: implement-dispatch-gate.py _check_lite (lite-check) is new; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, implement-dispatch-gate.py _check_lite; these tests only add checks; action: test added.
    def test_debug_task_dl_stage_brief_allows(self):
        self.set_type("debug")
        self.testset("[DL]")
        self.write("wp/WP-BUILD-ULT.md", "# S\nest_calls: 5\n")
        self.assertIsNone(self.go(".laiath/tasks/t1/wp/WP-BUILD-ULT.md"))

    # HOOK-CHANGE-TRIAGE 2026-12-02: implement-dispatch-gate.py lite-check deny text lacked the LITE-CHECK format; failure was "plan wrote a prose line and main had to message the format"; verdict: HOOK-WRONG; evidence: HG-002; action: test added.
    def test_prose_line_deny_shows_format(self):
        self.write("plan-lite.md", "# Plan lite\nLITE-CHECK is fine, one WP.\n")
        d = self.go()
        self.assertIn("lite-check", d)
        self.assertIn(self.FMT, d)

    def test_wps_mismatch_deny_shows_format(self):
        self.write("plan-lite.md", self.GOOD.replace("wps=1", "wps=2"))
        self.assertIn(self.FMT, self.go())

    # HOOK-CHANGE-TRIAGE 2026-12-03: implement-dispatch-gate.py _check_lite kernel=yes no longer over the lite limits (d-lite-kernel-allowed); failure was "lite could not carry a kernel change"; verdict: HOOK-WRONG; evidence: hook diff, _check_lite; action: test added.
    def test_kernel_yes_allows(self):
        self.write("plan-lite.md", self.GOOD.replace("kernel=no", "kernel=yes"))
        self.assertIsNone(self.go())

    # HOOK-CHANGE-TRIAGE 2026-12-03: implement-dispatch-gate.py _check_lite kernel=yes allowed but contract=yes still over limits (d-lite-kernel-allowed); failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, _check_lite; action: test added.
    def test_kernel_yes_with_contract_denies(self):
        self.write("plan-lite.md", self.GOOD.replace("kernel=no contract=no", "kernel=yes contract=yes"))
        self.assertIn("lite-check", self.go())

    # HOOK-CHANGE-TRIAGE 2026-12-03: implement-dispatch-gate.py _check_lite over-limit deny gains a user-forced hint (d-lite-forced-never-upgrade); failure was "main upgraded a user-forced lite task"; verdict: HOOK-WRONG; evidence: hook diff, _check_lite; action: test added.
    def test_over_deny_names_user_forced(self):
        self.write("plan-lite.md", self.GOOD.replace("files=3", "files=9"))
        self.assertIn("user-forced", self.go())

    # HOOK-CHANGE-TRIAGE 2026-12-03: implement-dispatch-gate.py lite-check fix texts name `plan-lite`; failure was "lite planning moved to its own agent type"; verdict: HOOK-WRONG; evidence: hook diff, _check_lite; action: test added.
    def test_lite_check_deny_names_plan_lite(self):
        self.write("plan-lite.md", self.GOOD.replace("files=3", "files=9"))
        d = self.go()
        self.assertIn("re-spawn `plan-lite`", d)
        self.assertNotIn("PLAN-MODE", d)

    def test_headless_plan_lite_needs_subtask(self):
        d = self.raw("write the plan\n", agent="plan-lite", headless=True)[0]
        self.assertIn("subtask-line", d)
        self.assertIn("--owner plan-lite --kind design", d)


class TestPathSessionOrder(Round6Base):
    """R2 (plan.md C8, R2-ORDER, R2-NAME): plan L1 `PATH-SESSION:` line and implement brief ordering on a path-mode task."""

    def setUp(self):
        super().setUp()
        env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", self.root]
        subprocess.run(git + ["init", "-q"], check=True, env=env, capture_output=True)
        subprocess.run(git + ["commit", "-q", "--allow-empty", "-m", "base"], check=True, env=env, capture_output=True)
        self.head = subprocess.run(git + ["rev-parse", "HEAD"], check=True, env=env, capture_output=True,
                                   text=True).stdout.strip()
        self.write("plan.md", "# P\n")
        self.handoff(("S1", "completed"), ("S1p", "completed"), ("S2", "in_progress"), ("S2p", "pending"),
                     ("S3", "pending"))

    def handoff(self, *rows):
        ents = []
        for tag, st in rows:
            e = {"stage": tag[:2], "session": "perf" if tag.endswith("p") else "quality", "status": st}
            if st in ("completed", "in_progress"):
                e["start"] = {"head": self.head}
            ents.append(e)
        self.write("path-handoff.json", json.dumps({"schema": "laiath.path-handoff/v1", "stages": ents}))

    def plan(self, line=""):
        return self.raw("design it\n.laiath/tasks/t1\n" + line, agent="plan")[0]

    def test_plan_session_line(self):
        self.assertIn("path-session-missing", self.plan())
        d = self.plan("PATH-SESSION: S3/quality\n")
        self.assertIn("path-session-cursor", d)
        self.assertIn("S3/quality", d)
        self.assertIn("S2/quality", d)
        self.assertIn("epic.py context", d)
        self.assertIsNone(self.plan("PATH-SESSION: S2/quality\n"))

    # HOOK-CHANGE-TRIAGE 2026-12-18: implement-dispatch-gate.py _plan_target_dirs; failure was "reference task dir in a plan prompt denied on its own cursor"; verdict: HOOK-WRONG; evidence: HG-001; action: test added.
    def test_plan_reference_task_not_target(self):
        t1 = os.path.join(self.root, self.TASK)
        t0 = os.path.join(self.root, ".laiath", "tasks", "t0")
        os.makedirs(t0, exist_ok=True)
        for name in ("task.json", "plan.md"):
            src = os.path.join(t1, name)
            if os.path.isfile(src):
                shutil.copy(src, os.path.join(t0, name))
        ents = [{"stage": "S1", "session": "quality", "status": "in_progress", "start": {"head": self.head}},
                {"stage": "S2", "session": "quality", "status": "pending"}]
        with open(os.path.join(t0, "path-handoff.json"), "w", encoding="utf-8") as f:
            json.dump({"schema": "laiath.path-handoff/v1", "stages": ents}, f)
        # HOOK-CHANGE-TRIAGE 2026-12-18: implement-dispatch-gate.py _plan_target_dirs; failure was "reference task dir in a plan prompt denied on its own cursor"; verdict: ADDED; evidence: HG-001; action: test added.
        self.assertIsNone(self.raw("design it\n.laiath/tasks/t1\nref: .laiath/tasks/t0/plan.md\n"
                                   "PATH-SESSION: S2/quality\n", agent="plan")[0])
        d = self.raw("design it\n.laiath/tasks/t0\nPATH-SESSION: S2/quality\n", agent="plan")[0]
        self.assertIn("path-session-cursor", d)

    def test_plan_path_done_needs_no_line(self):
        self.handoff(("S1", "completed"), ("S1p", "completed"))
        self.assertIsNone(self.plan())

    def test_plan_s6p_missing_start_denies_stage_inputs(self):
        self.write("path-handoff.json", json.dumps({"schema": "laiath.path-handoff/v1", "stages": [
            {"stage": "S1", "session": "quality", "status": "in_progress"}]}))
        d = self.plan("PATH-SESSION: S1/quality\n")
        self.assertIn("stage-inputs", d)
        self.assertIn("S6p", d)

    def test_plain_task_plan_unchanged(self):
        os.remove(os.path.join(self.root, self.TASK, "path-handoff.json"))
        self.assertIsNone(self.plan())

    def impl_brief(self, name):
        rel = ".laiath/tasks/t1/wp/%s" % name
        with open(os.path.join(self.root, rel), "w", encoding="utf-8") as f:
            f.write("# %s\n\nest_calls: 30\n" % name)
        self.set_ledger(ledger([(rel, "pending")]))
        return self.raw("WP-BRIEF: %s\n" % rel)[0]

    def test_brief_order_at_cursor(self):
        self.assertIn("path-session-brief", self.impl_brief("WP-S3q1.md"))
        self.assertIn("path-session-brief", self.impl_brief("WP-S2p1.md"))
        self.assertIn("path-session-brief", self.impl_brief("WP7.md"))
        d = self.impl_brief("WP-BUILD-ULT.md")
        self.assertIn("path-session-brief", d)
        self.assertIn("epic.py context", d)
        for ok in ("WP-S2q1.md", "WP-S1q2.md", "FIX1.md", "WP-VS2q1.md", "WP-BUILD-ULT-S1q.md", "WP-BUILD-ULT-S2q.md"):
            self.assertIsNone(self.impl_brief(ok), ok)

    def test_brief_after_path_done_passes(self):
        self.handoff(("S1", "completed"), ("S1p", "completed"))
        for ok in ("WP-BUILD-ULT-S2q.md", "FIX2.md", "WP7.md"):
            self.assertIsNone(self.impl_brief(ok), ok)

    def test_brief_plain_and_epic_child_unchanged(self):
        os.remove(os.path.join(self.root, self.TASK, "path-handoff.json"))
        for nm in ("WP7.md", "WP-S3q1.md"):
            self.assertIsNone(self.impl_brief(nm), nm)


class _ExecutorTwin:
    """Mixin: rerun a runner-case class with the agent type `executor` (same fixtures, same expected gates)."""

    def raw(self, prompt, agent="implement", headless=False, model=None):
        return super().raw(prompt, "executor" if agent == "runner" else agent, headless, model)


# HOOK-CHANGE-TRIAGE 2026-12-23: executor twins of every runner gate (implement-dispatch-gate.py agent in ("runner", "executor")); failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff; the runner classes keep passing unchanged; action: tests added.
class TestM2Executor(_ExecutorTwin, TestM2):
    pass


class TestC6Executor(_ExecutorTwin, TestC6):
    pass


class TestBaseTestsExecutor(_ExecutorTwin, TestBaseTests):
    pass


class TestMidImplementExecutor(_ExecutorTwin, TestMidImplement):
    pass


class TestBaseTestsHardeningExecutor(_ExecutorTwin, TestBaseTestsHardening):
    pass


class TestDodGate(Base):
    """A new general task needs a prd `## Definition of done` before a plan or implement dispatch."""
    GOOD = "# P\n\n## Definition of done\nThe hook denies and the docs agree.\n\n## Other\nx\n"

    def task(self, created="2026-12-23T01:00:00Z", ttype="general", prd=None):
        t = os.path.join(self.root, ".laiath", "tasks", "t1")
        with open(os.path.join(t, "task.json"), "w", encoding="utf-8") as f:
            json.dump({"createdTs": created, "meta": {"task_type": ttype}}, f)
        if prd is not None:
            with open(os.path.join(t, "prd.md"), "w", encoding="utf-8") as f:
                f.write(prd)

    def go(self, agent):
        return self.run_hook("work on .laiath/tasks/t1\n", agent=agent)

    # HOOK-CHANGE-TRIAGE 2026-12-23: implement-dispatch-gate.py _check_dod (dod-missing) is new; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, implement-dispatch-gate.py _check_dod; action: tests added.
    def test_missing_dod_denies_plan_and_implement(self):
        self.task(prd="# P\n\nno heading\n")
        for agent in ("plan", "implement"):
            self.assertIn("dod-missing", self.go(agent) or "")

    def test_empty_dod_body_denies(self):
        self.task(prd="# P\n\n## Definition of done\n\n## Other\nlots of other text here to be long\n")
        self.assertIn("dod-missing", self.go("plan") or "")

    def test_dod_present_passes(self):
        self.task(prd=self.GOOD)
        for agent in ("plan", "implement"):
            self.assertNotIn("dod-missing", self.go(agent) or "")

    def test_old_task_passes(self):
        self.task(created="2026-12-22T23:59:59Z", prd="# P\n")
        self.assertNotIn("dod-missing", self.go("plan") or "")

    def test_non_general_passes(self):
        self.task(ttype="debug", prd="# P\n")
        self.assertNotIn("dod-missing", self.go("implement") or "")

    def test_unreadable_prd_fails_open(self):
        self.task()
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "t1", "prd.md"))  # a directory: open() raises
        self.assertNotIn("dod-missing", self.go("plan") or "")


class TestStageLongRow(Base):
    """A Build+ULT stage brief row of 4 minutes or more must be marked `deferred: main`."""

    # HOOK-CHANGE-TRIAGE 2026-12-24: implement-dispatch-gate.py _check_stage_long_rows (stage-long-row) is new; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, _check_stage_long_rows; these tests only add checks; action: test added.
    HDR = "# S\nest_calls: 5\n\n## ULT\n| id | requirement | design | est_min | command |\n|---|---|---|---|---|\n"

    def dispatch(self, name, body):
        rel = ".laiath/tasks/t1/wp/%s" % name
        with open(os.path.join(self.root, rel), "w", encoding="utf-8") as f:
            f.write(self.HDR + body)
        self.set_ledger(ledger([(rel, "pending")]))
        return self.run_hook("WP-BRIEF: %s\n" % rel)

    def test_undeferred_long_row_denies(self):
        d = self.dispatch("WP-BUILD-ULT.md", "| U2 | r | d | 6 | `sleep 1` |\n")
        self.assertIn("stage-long-row", d)
        self.assertIn("deferred: main", d)
        self.assertIn("executor", d)

    def test_positive_control_deferred_row_passes(self):
        self.assertIsNone(self.dispatch("WP-BUILD-ULT.md", "| U2 | r | d | 6 | `sleep 1` | deferred: main |\n"))

    def test_long_u1_row_denies(self):
        # HOOK-CHANGE-TRIAGE 2026-12-24 U1 no longer exempt from stage-long-row; verdict: TEST-WRONG
        d = self.dispatch("WP-BUILD-ULT.md", "| U1 | b | d | 4 | `cargo build` |\n")
        self.assertIn("stage-long-row", d)

    def test_deferred_u1_and_short_row_pass(self):
        body = "| U1 | b | d | 20 | `cargo build` | deferred: main |\n| U2 | r | d | 3 | `true` |\n"
        self.assertIsNone(self.dispatch("WP-BUILD-ULT.md", body))

    def test_non_stage_brief_unaffected(self):
        self.assertIsNone(self.dispatch("wp-one.md", "| U2 | r | d | 6 | `sleep 1` |\n"))


class TestRunnerClassAndScope(Round6Base):
    """A sonnet-required RUNNER-CLASS needs model sonnet; a runner or executor prompt without a SCOPE line gets a note only."""

    # HOOK-CHANGE-TRIAGE 2026-12-24: implement-dispatch-gate.py _check_runner_class (runner-class-model) and the SCOPE note are new; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff; these tests only add checks; action: test added.
    def test_sonnet_class_with_haiku_denies(self):
        for agent in ("runner", "executor"):
            d = self.raw("run it\nSCOPE: x\nRUNNER-CLASS: remote-box\n", agent=agent, model="haiku")[0]
            self.assertIn("runner-class-model", d)
            self.assertIn('model: "sonnet"', d)
        self.assertIn("runner-class-model", self.raw("RUNNER-CLASS: download\nSCOPE: x\n", agent="runner")[0])

    def test_positive_controls_pass(self):
        self.assertIsNone(self.raw("RUNNER-CLASS: remote-box\nSCOPE: x\n", agent="runner", model="sonnet")[0])
        self.assertIsNone(self.raw("run it\nSCOPE: x\n", agent="runner", model="haiku")[0])
        self.assertIsNone(self.raw("RUNNER-CLASS: not-a-class\nSCOPE: x\n", agent="runner", model="haiku")[0])

    def test_scope_line_warns_never_denies(self):
        d, ctx = self.raw("run it\n", agent="runner", model="haiku")
        self.assertIsNone(d)
        self.assertIn("SCOPE:", ctx)
        d, ctx = self.raw("run it\nSCOPE: no command of 4 minutes or more\n", agent="runner")
        self.assertIsNone(d)
        self.assertIsNone(ctx)

    def test_est_cell_forms(self):
        for est in ("~6", "6 min", "6.5"):
            body = "| U2 | r | d | %s | `sleep 1` |\n" % est
            hdr = "# S\nest_calls: 5\n\n## ULT\n| id | requirement | design | est_min | command |\n|---|---|---|---|---|\n"
            rel = ".laiath/tasks/t1/wp/WP-BUILD-ULT.md"
            with open(os.path.join(self.root, rel), "w", encoding="utf-8") as f:
                f.write(hdr + body)
            self.set_ledger(ledger([(rel, "pending")]))
            self.assertIn("stage-long-row", self.raw("WP-BRIEF: %s\n" % rel)[0], est)


class TestPlanBoundTaskWithReference(Round6Base):
    """A plan dispatch naming only a completed other task path is checked against the bound task, not that path."""

    # HOOK-CHANGE-TRIAGE 2026-12-24: implement-dispatch-gate.py _task_dirs/_plan_target_dirs; failure was "reference task dir denied on its own cursor"; verdict: ADDED; evidence: a dispatch citing only a completed task path was denied on that task's own cursor; action: test added.
    def test_other_task_named_alone(self):
        t0 = os.path.join(self.root, ".laiath", "tasks", "t0")
        os.makedirs(t0)
        with open(os.path.join(t0, "task.json"), "w", encoding="utf-8") as f:
            f.write('{"createdTs": "2026-10-01T00:00:00Z", "status": "completed"}')
        with open(os.path.join(t0, "path-handoff.json"), "w", encoding="utf-8") as f:
            json.dump({"schema": "laiath.path-handoff/v1", "stages": [
                {"stage": "S1", "session": "quality", "status": "pending"}]}, f)
        # the bound task t1 is a plain task: the dispatch is checked against it, so no path-session deny from t0
        d = self.raw("design it\nreference: .laiath/tasks/t0/plan.md\n", agent="plan")[0]
        self.assertNotIn("tasks/t0", d or "")
        # positive control: the same dir not completed is the target (its scope gate fires first in this scratch tree)
        with open(os.path.join(t0, "task.json"), "w", encoding="utf-8") as f:
            f.write('{"createdTs": "2026-10-01T00:00:00Z", "status": "in_progress"}')
        self.assertIn("tasks/t0", self.raw("design it\nreference: .laiath/tasks/t0/plan.md\n", agent="plan")[0] or "")
        # HOOK-CHANGE-TRIAGE 2026-12-24: run_subtask now treats an additionalContext-only allow (SCOPE note) as no deny; verdict: TEST-WRONG: the helper assumed every output is a deny; the SCOPE note is allow-only; the no-yaml tests carry a SCOPE: line instead.


if __name__ == "__main__":
    unittest.main()
