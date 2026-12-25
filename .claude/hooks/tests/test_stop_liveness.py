#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A Stop / SubagentStop gate that judges a report must not block while the stopping agent has a live non-audit child or background
shell. Covers `_subagent_live.stop_live_ids`, the `Command was moved to the background (ID: x)` launch result (a shell the Bash tool moved
to the background after its 180 s limit; the replay line is copied from a recorded transcript), and the four SubagentStop
gates that use `stop_live_ids` (ralph-loop, implement-tests-gate, debug-capture-gate, claim-author-register-gate) plus check-gate-enforcer.
Run with: python3 .claude/hooks/tests/run_tests.py --file test_stop_liveness.py
"""
from __future__ import annotations

import datetime
import importlib.util
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _hookharness import HOOKS_DIR  # noqa: E402
from _source_order import def_body  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _subagent_live as L  # noqa: E402

MOVED = ("Command was moved to the background (ID: b1rffdzmn) after running for 180s. Output is being written to: "
         "/tmp/x/tasks/b1rffdzmn.output. You will be notified when it completes.")
DIRECT = "Command running in background with ID: bsh1. Output is being written to: /tmp/x"


def iso(age):
    return (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=age)).isoformat()


def result_rec(text, age=5):
    return {"type": "user", "timestamp": iso(age), "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu-1", "content": text}]}}


def notif(tid):
    return {"type": "user", "timestamp": iso(0), "message": {"role": "user", "content": [
        {"type": "text", "text": "<task-notification><task-id>%s</task-id><status>completed</status></task-notification>" % tid}]}}


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_") + "_live", os.path.join(HOOKS_DIR, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.sub = os.path.join(self._td.name, "sess", "subagents")
        os.makedirs(self.sub)

    def payload(self, recs, atype="check", **kw):
        p = os.path.join(self.sub, "agent-A1.jsonl")
        with open(p, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        out = {"agent_id": "A1", "agent_type": atype, "agent_transcript_path": p, "session_id": "sess"}
        out.update(kw)
        return out


class TestMovedToBackground(Base):
    def test_live_work_counts_the_moved_shell_and_a_notification_closes_it(self):
        self.assertEqual(L.live_work([result_rec(MOVED)]), ["b1rffdzmn"])
        self.assertEqual(L.live_work([result_rec(DIRECT)]), ["bsh1"])
        self.assertEqual(L.live_work([result_rec(MOVED), notif("b1rffdzmn")]), [])
        TIMEOUT_FORM = ("Command did not complete within its 170s timeout and was moved to the background (ID: b7ebggcdm). Output is being written to: /tmp/x")
        self.assertEqual(L.live_work([result_rec(TIMEOUT_FORM)]), ["b7ebggcdm"])      # the Bash `timeout` form of the move

    def test_a_result_that_only_quotes_the_phrase_is_not_a_launch(self):
        self.assertEqual(L.live_work([result_rec("grep hit: Command was moved to the background (ID: zz)")]), [])

    def test_stop_live_ids_replay(self):
        self.assertEqual(L.stop_live_ids(self.payload([result_rec(MOVED)])), ["b1rffdzmn"])
        self.assertEqual(L.stop_live_ids(self.payload([result_rec(MOVED), notif("b1rffdzmn")])), [])

    def test_stop_live_ids_fail_open_and_bound(self):
        self.assertEqual(L.stop_live_ids(None), [])
        self.assertEqual(L.stop_live_ids({"agent_transcript_path": "/nonexistent/x.jsonl"}), [])
        self.assertEqual(L.stop_live_ids(self.payload([result_rec(MOVED, age=999999)])), [])          # bound spent: released
        self.assertEqual(L.stop_live_ids(self.payload([])), [])

    def test_stop_live_ids_reads_the_payload_background_tasks(self):
        self.assertEqual(L.stop_live_ids(self.payload([], background_tasks=[{"id": "t9", "status": "running"}])), [])   # unknown launch time: spent


MOVED_LINE = ("Command was moved to the background (ID: bmv7) after running for 180s. Output is being written to: /tmp/x/tasks/bmv7.output. "
              "You will be notified when it completes. To check interim output, use Read on that file path.")
MOVED_AT_END = "row 1\nrow 2\n" + MOVED_LINE + "\nSession cwd remains /mnt/x; use absolute paths."


class TestMovedCommandLineAtTheEnd(Base):
    """The current harness appends the moved-command line to the END of the output it had printed. The stop-time readers (`stop_live_ids`
    and the S8 `live_and_dead`) read it; the readers behind a hold or a deny keep the default and do not."""

    # HOOK-CHANGE-TRIAGE 2026-11-30 moved-command line at the end of the output: _subagent_live.py stop_live_ids and _option_pipeline.py live_and_dead read the moved-command line when it ends the output;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the live read and the close by a notification;
    # action: tests added, no earlier assertion changed.
    def test_moved_command_line_at_the_end_counts_as_a_live_child_for_stop_gates(self):
        import _option_pipeline as OP
        self.assertEqual(L.stop_live_ids(self.payload([result_rec(MOVED_AT_END)])), ["bmv7"])
        self.assertEqual(OP.live_and_dead([result_rec(MOVED_AT_END)]), (["bmv7"], []))
        # positive control: a closing notification still closes it
        self.assertEqual(L.stop_live_ids(self.payload([result_rec(MOVED_AT_END), notif("bmv7")])), [])
        self.assertEqual(OP.live_and_dead([result_rec(MOVED_AT_END), notif("bmv7")]), ([], ["bmv7"]))

    # HOOK-CHANGE-TRIAGE 2026-11-30 default reading keeps the old wording: _subagent_live.py launch readers default to the old reading and opt in with moved_line;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the default and the opt-in on the same transcript;
    # action: tests added, no earlier assertion changed.
    def test_the_default_reading_does_not_see_the_moved_command_line_at_the_end(self):
        entries = [result_rec(MOVED_AT_END)]
        self.assertEqual(L.live_work(entries), [])
        self.assertEqual(L.live_children(entries, [], {}), [])
        self.assertEqual(L.live_work(entries, moved_line=True), ["bmv7"])                # positive control
        self.assertEqual(L.live_children(entries, [], {}, moved_line=True), ["bmv7"])

    # HOOK-CHANGE-TRIAGE 2026-11-30 opt-in reading ignores quoted wording: _subagent_live.py moved_line reading is end-anchored and adds no id from quoted text;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the quoted shapes and the readings that already counted;
    # action: tests added, no earlier assertion changed.
    def test_the_opt_in_reading_adds_no_launch_from_quotes(self):
        quoted = ("grep: x Command was moved to the background (ID: zz) after running for 180s.",
                  "a\nCommand was moved to the background (ID: zz) after running for 180s. Output is being written to: /tmp/x\nmore output after",
                  "a\nCommand was moved to the background (ID: zz) after running for 180s.\nSession cwd remains /mnt/x\nmore output after")
        for t in quoted:
            self.assertEqual(L._launch_ids_in(t, moved_line=True), [], t)
        self.assertEqual(L._launch_ids_in("a\nCommand was moved to the background (ID: zz) after running for 180s.", moved_line=True), ["zz"])
        # the readings that already counted keep counting, once each
        self.assertEqual(L._launch_ids_in(MOVED, moved_line=True), ["b1rffdzmn"])
        self.assertEqual(L._launch_ids_in(DIRECT, moved_line=True), ["bsh1"])
        old = "Command did not complete within its 170s timeout and was moved to the background (ID: b7ebggcdm). Output is being written to: /tmp/x"
        self.assertEqual(L._launch_ids_in("a\n" + old, moved_line=True), ["b7ebggcdm"])

    # HOOK-CHANGE-TRIAGE 2026-11-30 accepted gap of the hold readers: _subagent_live.py hold and deny readers keep the default reading on purpose;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the stop reader against the hold readers on one transcript;
    # action: tests added, no earlier assertion changed.
    def test_accepted_gap_the_hold_readers_keep_the_old_reading_of_the_moved_command_line(self):
        """Known gap, pinned on purpose: for one transcript whose output ends with the moved-command line, `stop_live_ids` (a stop passes on a
        live id) sees the shell while `live_work` and `live_children` with the default (the hold and deny readers) see nothing. Opting a hold
        reader in later turns the second half of this test red, so that change is a decision, not a drift."""
        entries = [result_rec(MOVED_AT_END)]
        self.assertEqual(L.stop_live_ids(self.payload(entries)), ["bmv7"])
        self.assertEqual(L.live_work(entries), [])
        self.assertEqual(L.live_children(entries, [], {}), [])


class TestGatesSkipWhileChildLive(Base):
    def test_every_gate_helper_sees_the_live_child_and_not_a_closed_one(self):
        for name in ("ralph-loop", "implement-tests-gate", "debug-capture-gate", "claim-author-register-gate"):
            mod = load(name)
            self.assertEqual(mod._live_children_now(self.payload([result_rec(MOVED)])), ["b1rffdzmn"], name)
            self.assertEqual(mod._live_children_now(self.payload([result_rec(MOVED), notif("b1rffdzmn")])), [], name)
            self.assertEqual(mod._live_children_now({}), [], name)

    def test_register_gate_decide_allows_with_a_live_child_and_not_without(self):
        mod = load("claim-author-register-gate")
        live = self.payload([result_rec(MOVED)], atype="debug")
        res = mod.decide(live, self._td.name, [], "")
        self.assertEqual(res[:2], ("allow", "child-live"))
        res2 = mod.decide(self.payload([], atype="debug"), self._td.name, [], "")            # positive control: nothing live, no claim: block
        self.assertEqual(res2[0], "block", res2)

    def test_the_gates_call_the_helper_before_judging(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: the call-site check read the whole hook file, so a mention outside the judging function passed it;
        # failure was "anchor found anywhere in the file, not in the function that must call the helper"; verdict: TEST-WRONG;
        # evidence: tests/_source_order.py def_body (the check now reads the body of the judging function); action: test edited.
        for name, func, anchor in (("ralph-loop", "main", "if _live_children_now(input_data)"), ("implement-tests-gate", "main", "if _live_children_now(p)"),
                                   ("debug-capture-gate", "main", "_live_children_now(p)"), ("claim-author-register-gate", "decide", "if _live_children_now(payload)")):
            with open(os.path.join(HOOKS_DIR, name + ".py"), encoding="utf-8") as f:
                self.assertIn(anchor, def_body(f.read(), func), name)

    def test_check_gate_enforcer_skips_a_live_background_task_before_spending_a_block(self):
        with open(os.path.join(HOOKS_DIR, "check-gate-enforcer.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertLess(src.index("main waits on a live background task"), src.rindex("if not _bump_counter(task_dir, head):"))


# A phase audit block that names a skill the transcript never invoked: the transcript-derived audit contradicts it.
PHASE_CONTRADICTION = "## Phase 1 \u2014 Skill / Knowledge Audit\nSkills invoked: S-999 never-used-skill\nKnowledge cited: none\n"


class TestMainStopEnforcers(unittest.TestCase):
    """stop-audit-enforcer and phase-audit-enforcer judge the closing text of main; a live background task means main waits, not reports."""

    def run_hook(self, name, text, bg, user="go"):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            tp = os.path.join(d, "t.jsonl")
            recs = [{"type": "user", "message": {"role": "user", "content": user}},
                    {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}]
            with open(tp, "w") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            pl = {"hook_event_name": "Stop", "transcript_path": tp, "session_id": "s", "cwd": d}
            if bg is not None:
                pl["background_tasks"] = bg
            env = {k: v for k, v in os.environ.items() if k not in ("LAIATH_HEADLESS_GOAL", "SKIP_DONE_AUDIT", "SKIP_PHASE_AUDIT", "LAIATH_HOOK_FAULT")}
            env["CLAUDE_PROJECT_DIR"] = d
            env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(d, "err.jsonl")
            r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, name + ".py")], input=json.dumps(pl).encode(),
                               capture_output=True, env=env, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr.decode())
            out = r.stdout.decode().strip()
            return json.loads(out) if out else None

    def test_stop_audit_enforcer(self):
        text = "The task is complete and everything is done. Nothing to implement."
        base = self.run_hook("stop-audit-enforcer", text, None)
        self.assertEqual((base or {}).get("decision"), "block", base)                      # positive control
        self.assertIsNone(self.run_hook("stop-audit-enforcer", text, [{"id": "a1", "status": "running"}]))
        self.assertEqual(self.run_hook("stop-audit-enforcer", text, [{"id": "a1", "status": "completed"}]).get("decision"), "block")

    def test_phase_audit_enforcer(self):
        text = PHASE_CONTRADICTION
        base = self.run_hook("phase-audit-enforcer", text, None)
        self.assertEqual((base or {}).get("decision"), "block", base)
        self.assertIsNone(self.run_hook("phase-audit-enforcer", text, [{"id": "a1", "status": "running"}]))

    def test_valid_pause_hit_is_silent_and_a_miss_keeps_the_old_block(self):
        """A user pause request (kind user-pause) releases both gates; no pause keeps the old block (positive control)."""
        for name, text in (("stop-audit-enforcer", "The task is complete and everything is done. Nothing to implement."),
                           ("phase-audit-enforcer", PHASE_CONTRADICTION)):
            self.assertEqual((self.run_hook(name, text, None) or {}).get("decision"), "block", name)
            self.assertIsNone(self.run_hook(name, text, None, user="pause here and tell me your opinion"), name)

    def test_exception_in_valid_pause_falls_through(self):
        sys.path.insert(0, HERE)
        from _hookharness import load_hook
        import _valid_pause
        orig = _valid_pause.valid_pause
        def boom(*a, **k):
            raise RuntimeError("boom")
        _valid_pause.valid_pause = boom
        try:
            for fn in ("stop-audit-enforcer.py", "phase-audit-enforcer.py"):
                self.assertFalse(load_hook(fn)._valid_pause_hit({"session_id": "s"}, "main"), fn)
        finally:
            _valid_pause.valid_pause = orig


class TestSubagentLiveHoldInHookWait(unittest.TestCase):
    """The in-hook wait loop is gone; a block verdict passes silently."""

    # HOOK-CHANGE-TRIAGE: was "the hook polls the live set before it blocks"; verdict: TEST-WRONG; evidence: SID-009 M1
    # (a stop with background work is a valid pause, the hook does nothing).
    def test_block_verdict_passes_silently(self):
        spec = importlib.util.spec_from_file_location("slh_live", os.path.join(HOOKS_DIR, "subagent-live-hold.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        for gone in ("decide_waiting", "WAIT_S", "POLL_S", "_sleep", "_monotonic"):
            self.assertFalse(hasattr(m, gone), gone)



class TestE91RootCauses(Base):
    """(A) a moved shell whose launch line follows earlier output is live; (B) the author's own dispatcher is not a non-audit background."""

    def test_a_timeout_move_line_after_output_is_a_launch_and_a_notification_closes_it(self):
        text = ("row 1\nrow 2\nCommand did not complete within its 170s timeout and was moved to the background (ID: bjhu8fmdj). "
                "Output is being written to: /tmp/x")
        self.assertEqual(L.live_work([result_rec(text)]), ["bjhu8fmdj"])
        self.assertEqual(L.live_work([result_rec(text), notif("bjhu8fmdj")]), [])

    def test_a_quote_inside_a_line_after_output_is_still_not_a_launch(self):
        self.assertEqual(L.live_work([result_rec("out\ngrep: x Command was moved to the background (ID: zz)")]), [])

    def test_quoted_timeout_line_followed_by_more_text_is_not_a_launch(self):
        line = "Command did not complete within its 170s timeout and was moved to the background (ID: ghost1)"
        self.assertEqual(L.live_work([result_rec("a\n" + line)]), ["ghost1"])
        self.assertEqual(L.live_work([result_rec("a\n" + line + "\nmore text after")]), [])
        self.assertEqual(L.live_work([result_rec("a\n" + line + ". Output is being written to: /tmp/x")]), ["ghost1"])
        real = line + ". Output is being written to: /tmp/x.output. You will be notified when it completes. To check interim output, use Read on that file path."
        self.assertEqual(L.live_work([result_rec("a\n" + real + "\nSession cwd remains /mnt/x; ")]), ["ghost1"])

    def test_only_an_audit_dispatcher_in_background_tasks_is_not_background(self):
        m = load("claim-author-hold")
        audit = {"id": "d1", "type": "claim-audit-dispatcher", "status": "running"}
        shell = {"id": "s1", "type": "shell", "status": "running"}
        self.assertFalse(m._non_audit_background([audit], [], None))
        self.assertTrue(m._non_audit_background([audit, shell], ["s1"], None))
        self.assertFalse(m._non_audit_background("x", [], None))

    def _author_view(self, recs, bg):
        m = load("claim-author-hold")
        root = self._td.name
        tp = os.path.join(self.sub, "agent-A1.jsonl")
        with open(tp, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        payload = {"session_id": "sess", "agent_type": "debug", "agent_id": "A1", "cwd": root, "agent_transcript_path": tp,
                   "background_tasks": bg}
        return m.build_view(payload, root)

    def _dispatch_recs(self):
        return [{"type": "assistant", "timestamp": iso(30), "message": {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "tu-d", "name": "Agent", "input": {"subagent_type": "claim-audit-dispatcher", "prompt": "x"}}]}},
                {"type": "user", "timestamp": iso(29), "message": {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu-d", "content": "Async agent launched successfully.\nagentId: disp1 (internal ID)"}]}}]

    def test_build_view_own_dispatcher_transcript_launched_untyped_is_not_background(self):
        v = self._author_view(self._dispatch_recs(), [{"id": "disp1", "status": "running"}])
        self.assertIs(v["background"], False)
        self.assertEqual(v["live_children"], [])

    def test_build_view_own_dispatcher_payload_typed_is_not_background(self):
        v = self._author_view([], [{"id": "disp1", "type": "claim-audit-dispatcher", "status": "running"}])
        self.assertIs(v["background"], False)

    def test_build_view_a_moved_shell_next_to_the_dispatcher_is_background(self):
        recs = self._dispatch_recs() + [result_rec("out\nCommand did not complete within its 120s timeout and was moved to the background (ID: sh9). Output is being written to: /tmp/y")]
        v = self._author_view(recs, [{"id": "disp1", "status": "running"}, {"id": "sh9", "status": "running"}])
        self.assertIs(v["background"], True)
        self.assertIn("sh9", v["live_children"])

    def test_schema_texts_no_longer_ask_for_a_status_report(self):
        with open(os.path.join(HOOKS_DIR, "claim_schema.json")) as fh:
            blob = fh.read()
        self.assertNotIn("status-waiting", blob)


class OptionPipelineLiveSetTests(unittest.TestCase):
    """The S8 live set (`_option_pipeline.live_work`) reads a launch like `_subagent_live`: only at the start of the result text."""

    def test_quoted_launch_phrase_is_not_live_and_real_launch_is(self):
        import _option_pipeline as OP
        # HOOK-CHANGE-TRIAGE hook-message-contract: _option_pipeline.live_work now reads a launch through _subagent_live._launch_ids_in, so a launch phrase quoted
        # in a grep or Read result is no longer live; failure was none (new test, the old regex counted the quoted phrase); verdict: BOTH
        # (hook: one launch reading shared with _subagent_live; test: pins quoted vs real launch); evidence: _option_pipeline.py live_work, SID-009 M4; action: test added.
        quoted = result_rec("grep hit: x = 'Command running in background with ID: fake9. Output is'")
        self.assertEqual(OP.live_work([quoted]), [])
        self.assertEqual(OP.live_work([result_rec(DIRECT)]), ["bsh1"])
        self.assertEqual(OP.live_work([result_rec(MOVED)]), ["b1rffdzmn"])


if __name__ == "__main__":
    unittest.main()
