# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Killer tests added for the survivors of the mutation check (item (b), TDD additions).

Each test names the mutant ids it kills (`mutants: ...`) and the design rule it pins (`rule: ...`). They run against the
library snapshot of the test kit, so they also run unchanged against a mutated scratch copy.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
OPDIR = os.path.dirname(HERE)
for _p in (HERE, OPDIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import (  # noqa: E402
    HOOKS_DIR, LIB, TB, HookRunner, fx, valid_record, write_record, write_ref_records, write_transcript)
from _hookharness import _patched, _patched_env, load_hook  # noqa: E402


def _q(header, question, labels):
    return {"questions": [{"header": header, "question": question, "multiSelect": False,
                           "options": [{"label": l, "description": "d"} for l in labels]}]}


class QuestionClass(unittest.TestCase):
    def test_consent_pair_words(self):
        # mutants: Q01 Q02   rule: P5.1-C T5.2-2
        for yes in ("Yes", "Approve", "Confirm", "OK"):
            for no in ("No", "Stop", "Hold", "Cancel", "Reject"):
                self.assertEqual(LIB.classify(_q("Go", "Proceed?", [yes, no])), "C", (yes, no))

    def test_consent_needs_yes_first_and_no_second(self):
        # mutants: Q06   rule: P5.1-C T5.2-2
        self.assertEqual(LIB.classify(_q("Go", "Proceed?", ["Yes", "Maybe"])), "D")
        self.assertEqual(LIB.classify(_q("Go", "Proceed?", ["Maybe", "No"])), "D")
        self.assertEqual(LIB.classify(_q("Go", "Proceed?", ["No", "Yes"])), "D")

    def test_credential_class_shape(self):
        # mutants: Q07 Q08 Q09 Q10   rule: P5.1-U T5.2-4
        self.assertEqual(LIB.classify(_q("Passphrase", "Which passphrase?", ["Enter it", "Skip"])), "U")
        self.assertEqual(LIB.classify(_q("API key", "Which key?", ["Paste it", "Other"])), "U")
        # no credential word: free-entry options alone are a decision
        self.assertEqual(LIB.classify(_q("Name", "Which name?", ["Enter it", "Skip"])), "D")
        # every option must be free entry or skip
        self.assertEqual(LIB.classify(_q("Password", "Which password?", ["Enter it", "Use the shared one"])), "D")
        # at least one entry option
        self.assertEqual(LIB.classify(_q("Password", "Which password?", ["Skip", "Other"])), "D")

    def test_empty_question_list_is_decision(self):
        # mutants: Q13   rule: P5.1-D
        self.assertEqual(LIB.classify({"questions": []}), "D")
        self.assertEqual(LIB.classify({}), "D")

    def test_tier_hint_production_term(self):
        # mutants: Q18   rule: K7
        tier, found = LIB.tier_hint(_q("Deploy to production", "Where?", ["a", "b"]))
        self.assertEqual((tier, found), ("T2", ["term:production"]))


class StateBounds(unittest.TestCase):
    def test_decision_map_bound(self):
        # mutants: C25   rule: P7.2-decisions
        st = LIB.empty_state()
        st["decisions"] = {"d%d" % i: [None, "h"] for i in range(LIB.DECISIONS_MAX + 1)}
        self.assertEqual(LIB.validate_state(st), (True, ""))
        st["decisions"] = {"d%d" % i: [None, "h"] for i in range(LIB.DECISIONS_MAX * 5 + 1)}
        self.assertFalse(LIB.validate_state(st)[0])

    def test_oversized_state_file_is_invalid(self):
        # mutants: C26   rule: F7
        with tempfile.TemporaryDirectory(dir=os.path.dirname(HERE)) as root:
            os.makedirs(os.path.dirname(LIB.state_path(root, "s1")), exist_ok=True)
            st = LIB.empty_state()
            st["lineage_blocks"] = {("k%03d" % i) + "x" * 300: 1 for i in range(900)}      # structurally valid, 270 KB
            self.assertEqual(LIB.validate_state(st), (True, ""))
            with open(LIB.state_path(root, "s1"), "w", encoding="utf-8") as fh:
                json.dump(st, fh)
            self.assertGreater(os.path.getsize(LIB.state_path(root, "s1")), LIB.STATE_MAX_BYTES)
            self.assertEqual(LIB.read_state(root, "s1"), (None, "invalid"))


class ReleaseRows(unittest.TestCase):
    def test_lineage_less_deny_counts_session_blocks(self):
        # mutants: A20   rule: R8
        st = LIB.empty_state()
        ns = [LIB.auq_decide(st, None, "D", True, False)["block_n"] for _ in range(3)]
        self.assertEqual(ns, [1, 2, 3])

    def test_pipeline_release_precedes_lineage_cap(self):
        # mutants: none (A24 removed with R5)   rule: R8
        st = LIB.empty_state()
        st["lineage_blocks"]["lin"] = LIB.LINEAGE_CAP
        r = LIB.auq_decide(st, "lin", "D", True, True)
        self.assertEqual((r["action"], r["released_by"], r["rule"]), ("deny", "none", "R8"))      # P7b: R5 removed


class StopS3b(unittest.TestCase):
    def test_two_subagent_returns_fire_s3b_without_decision_words(self):
        # mutants: C14   rule: S3b SUBRET_MIN
        an = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": LIB.SUBRET_MIN, "prose_n": 0, "last_uuid": "u-1",
              "features": [], "ret_decision": False}
        st = LIB.empty_state()
        r = LIB.stop_decide(st, an, True, False, False)
        self.assertEqual((r["action"], r["violation"]["code"]), ("block", "S3b"))
        self.assertEqual(LIB.SUBRET_MIN, 2)


class StateShape(unittest.TestCase):
    def _ok(self, mutate):
        st = LIB.empty_state()
        mutate(st)
        return LIB.validate_state(st)[0]

    def test_state_field_validation(self):
        # mutants: S10 S11 S12 S16 S17   rule: P7.2-valid F7
        self.assertEqual(LIB.validate_state(LIB.empty_state()), (True, ""))
        self.assertFalse(self._ok(lambda st: st["lineage_blocks"].update({"k%d" % i: 1 for i in range(1001)})))
        self.assertFalse(self._ok(lambda st: st.update(chain_blocked=1)))
        self.assertFalse(self._ok(lambda st: st.update(s3b_blocked="no")))
        self.assertFalse(self._ok(lambda st: st.pop("decision_records")))
        self.assertFalse(self._ok(lambda st: st.update(decision_records=-1)))
        self.assertFalse(self._ok(lambda st: st["session"].update(pipeline_releases=-1)))
        self.assertFalse(self._ok(lambda st: st["session"].update(pipeline_releases=True)))
        self.assertFalse(self._ok(lambda st: st["decisions"].update(d=[None, "h", 0, None])))
        self.assertTrue(self._ok(lambda st: st["decisions"].update(d=[None, "h", 1, None])))


class S5Rule(unittest.TestCase):
    def test_question_mark_must_end_the_line(self):
        # mutants: P05   rule: P5.5-rule
        self.assertIsNone(LIB.s5_match("Which do you prefer? I will keep going with the first."))
        self.assertIsNotNone(LIB.s5_match("Which do you prefer?"))
        self.assertIsNotNone(LIB.s5_match("Which do you prefer?)"))

    def test_each_choice_phrase_matches(self):
        # mutants: P08 P18   rule: P5.5-rule
        for ph in ("How do you want to continue?", "How would you like it done?", "Do you need the long form?",
                   "Do you want the long form?", "Do you prefer the long form?", "Would you like the long form?",
                   "Shall I go ahead?", "Should I go ahead?", "Want me to go ahead?", "Your call?", "Or do you disagree?"):
            self.assertIsNotNone(LIB.s5_match(ph), ph)

    def test_s5_match_takes_the_last_matching_line_of_the_window(self):
        # mutants: P03   rule: P5.5-rule
        text = "Which first option should I take?\nSome words in between.\nWhich second option do you prefer?"
        self.assertEqual(LIB.s5_match(text), "Which second option do you prefer?")
        self.assertEqual([s for s, _t in LIB.s5_matches(text)],
                         ["Which first option should I take?", "Which second option do you prefer?"])   # text order

    def test_the_per_question_gate_strips_the_bullet_prefix(self):
        # mutants: P20   rule: P5.5-rule
        got = LIB.s5_matches("Summary above.\n- Should I proceed with the merge?")
        self.assertEqual(got, [("Should I proceed with the merge?", "Summary above.\nShould I proceed with the merge?")])
        self.assertEqual(LIB.s5_matches("1. Which one do you prefer?")[0][0], "Which one do you prefer?")

    def test_fence_with_inner_backticks_is_removed(self):
        # mutants: P17   rule: P5.5-rule
        text = "Done.\n```\nrun `x` now\nWhich do you want?\n```\n"
        self.assertIsNone(LIB.s5_match(text))


class AnalyzeOrder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.path.dirname(HERE))
        self.root = self.tmp.name
        self.addCleanup(self.tmp.cleanup)

    def test_prose_question_sorts_before_schema_violation(self):
        # mutants: P14   rule: P5.6-order
        b = TB.build("I2", "missing_ref")
        an = LIB.analyze_stop("Which do you prefer, A or B?", b["transcript"], None, self.root, b["payload"]["session_id"])
        self.assertEqual([v["code"] for v in an["violations"]], ["S5", "V3"])

    def _t0(self, nfiles, ndirs=1):
        tr, i = [TB._entry("user", "Do the work and decide yourself.", 0)], 1
        for k in range(nfiles):
            f = "d%d/f%d.txt" % (k % ndirs, k)
            tr.append(TB._entry("assistant", [{"type": "tool_use", "id": "t%d" % k, "name": "Edit", "input": {"file_path": f}}], i))
            tr.append(TB._entry("user", [{"type": "tool_result", "tool_use_id": "t%d" % k, "content": "ok"}], i + 1))
            i += 2
        blk = TB._t0_block(1, "Small tidy in the engine")
        tr.append(TB._entry("assistant", [{"type": "text", "text": "Done." + TB._fence(blk)}], i))
        return LIB.analyze_stop("", tr, None, self.root, "sess-v4")

    def test_t0_bounds_are_five_files_and_one_directory(self):
        # mutants: V01   rule: P5.3-V4
        self.assertEqual([v["code"] for v in self._t0(5)["violations"]], [])
        self.assertEqual([v["code"] for v in self._t0(6)["violations"]], ["V4"])
        self.assertEqual([v["code"] for v in self._t0(2, 2)["violations"]], ["V4"])

    def _edits(self, tr, start, n, tag):
        i = start
        for k in range(n):
            tr.append(TB._entry("assistant", [{"type": "tool_use", "id": "%s%d" % (tag, k), "name": "Edit",
                                               "input": {"file_path": "d/%s%d.txt" % (tag, k)}}], i))
            tr.append(TB._entry("user", [{"type": "tool_result", "tool_use_id": "%s%d" % (tag, k), "content": "ok"}], i + 1))
            i += 2
        return i

    def test_v4_window_starts_after_the_marker(self):
        # mutants: V09   rule: P7.5-v4scope P7.5-marker
        tr = [TB._entry("user", "Do the work and decide yourself.", 0)]
        i = self._edits(tr, 1, 6, "old")
        tr.append(TB._entry("assistant", [{"type": "text", "text": "Earlier step done."}], i))
        marker = tr[-1]["uuid"]
        tr.append(TB._entry("assistant", [{"type": "text", "text": "Tidy." + TB._fence(TB._t0_block(1, "Small tidy in the engine"))}], i + 1))
        an = LIB.analyze_stop("", tr, marker, self.root, "sess-v4")
        self.assertEqual([v["code"] for v in an["violations"]], [])
        an = LIB.analyze_stop("", tr, None, self.root, "sess-v4")
        self.assertEqual([v["code"] for v in an["violations"]], ["V4"])

    def test_subagent_edits_belong_to_the_first_block_of_the_stop_only(self):
        # mutants: V13   rule: P7.5-subedits
        tr = [TB._entry("user", "Do the work and decide yourself.", 0)]
        for n in (1, 2):
            tr.append(TB._entry("assistant", [{"type": "text", "text": "Step %d." % n + TB._fence(TB._t0_block(n, "Small tidy number %d" % n))}], n))
        sub = {"files": ["d/s%d.txt" % k for k in range(6)], "bash_files": [], "tools": 6, "texts": [], "offsets": {}, "truncated": False}
        an = LIB.analyze_stop("", tr, None, self.root, "sess-v4", sub=sub)
        v4 = [v for v in an["violations"] if v["code"] == "V4"]
        self.assertEqual(len(v4), 1)
        self.assertEqual(v4[0]["key"], "d-i58-special-1")
        self.assertEqual(len(v4[0]["errors"]), 1)

    def test_identical_blocks_in_one_stop_count_once(self):
        # mutants: V29   rule: P5.3-ledger
        blk = TB._fence(TB._t0_block(1, "Small tidy in the engine"))
        tr = [TB._entry("user", "Do it.", 0), TB._entry("assistant", [{"type": "text", "text": "A." + blk}], 1),
              TB._entry("assistant", [{"type": "text", "text": "B." + blk}], 2)]
        an = LIB.analyze_stop("", tr, None, self.root, "sess-v4")
        self.assertEqual(len(an["blocks"]), 1)


class SemanticRules(unittest.TestCase):
    def test_alternative_ids_must_be_unique(self):
        # mutants: V21   rule: P5.3-V3
        d = TB._t0_block(1, "Small tidy in the engine")
        d["alternatives"][1]["id"] = "keep"
        d["chosen"] = "keep"
        self.assertIn("alternative ids not unique", LIB.semantic_decision(d))


class AuqFailOpenPaths(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.path.dirname(HERE))
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.tmp.name, hook="option-pipeline-auq.py")
        self.payload = {"hook_event_name": "PreToolUse", "tool_name": "AskUserQuestion", "session_id": "sess-k",
                        "tool_input": _q("Pick", "Which layout?", ["flat", "nested"])}
        os.makedirs(os.path.join(self.hr.root, "gate"))

    def test_invalid_state_allows_with_one_event_and_a_visible_error_note(self):
        # mutants: H12   rule: F7
        with open(self.hr.state_file("sess-k"), "w", encoding="utf-8") as fh:
            fh.write("{")
        rc, out, _err = self.hr.run(self.payload, headless=True)
        self.assertEqual((rc, out), (0, None))
        self.assertEqual([e["outcome"] for e in self.hr.events()], ["error:state-invalid"])
        self.assertTrue(os.path.exists(self.hr.err_log) and os.path.getsize(self.hr.err_log) > 0)
        with open(self.hr.state_file("sess-k"), encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "{")

    def test_held_lock_allows_with_exactly_one_error_event_and_no_hook_error(self):
        # mutants: H14   rule: F5
        open(self.hr.lock_file("sess-k"), "w").close()
        rc, out, _err = self.hr.run(self.payload, headless=True)
        self.assertEqual((rc, out), (0, None))
        self.assertEqual([e["outcome"] for e in self.hr.events()], ["lock-failed"])
        self.assertFalse(os.path.exists(self.hr.err_log))


class BashFeed(unittest.TestCase):
    def test_command_text_is_parsed_up_to_the_character_bound(self):
        # mutants: C28   rule: CONST:BASH_CMD_CHARS P7.5-shell
        self.assertEqual(LIB.bash_command_files("echo hello world > docs/notes/readme.md", "", "/work"), ["docs/notes/readme.md"])
        pad = "true " * (LIB.BASH_CMD_CHARS // 5 + 10)
        self.assertEqual(LIB.bash_command_files(pad + "; echo x > late.txt", "", "/work"), [])


def _conduct():
    spec = importlib.util.spec_from_file_location("conduct_under_test", os.path.join(HOOKS_DIR, "option-pipeline-conduct.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _an(**kw):
    an = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": "u-1", "features": [],
          "ret_decision": False}
    an.update(kw)
    return an


class StopDecideDetails(unittest.TestCase):
    def test_counters_do_not_move_when_the_transcript_is_unreadable(self):
        # mutants: D24   rule: F12 P7.5-counters
        st = LIB.empty_state()
        LIB.stop_decide(st, _an(transcript_ok=False, tool_inc=9, subret_inc=3, last_uuid="u-9"), True, False, False)
        self.assertEqual((st["scope"]["tool_use_total"], st["scope"]["subagent_returns_total"], st["scope"]["marker"]), (0, 0, None))

    def test_capped_stop_names_the_first_violation(self):
        # mutants: D48   rule: P5.6-caps P5.6-first
        an = _an(violations=[{"code": "V3", "key": "d-a-b", "lineage": None, "tier": None, "errors": ["x"]},
                             {"code": "V4", "key": "d-a-c", "lineage": None, "tier": None, "errors": ["y"]}])
        st = LIB.empty_state()
        st["stop_keys"] = {"V3:d-a-b": 1, "V4:d-a-c": 1}
        r = LIB.stop_decide(st, an, True, False, False)
        self.assertEqual((r["action"], r["released_by"], r["violation"]["code"], r["block_n"]), ("allow", "cap", "V3", 1))

    def _full_state(self, records):
        st = LIB.empty_state()
        st["decisions"] = {"d%d" % i: [None, "h%d" % i, 1, None] for i in range(LIB.DECISIONS_MAX)}
        st["decision_records"] = records
        return st

    def test_overflow_is_kept_between_stops_and_bounded(self):
        # mutants: D15 D18   rule: K12 P7.2-decisions
        blk = {"id": "d0", "lineage": None, "hash8": "h0", "tier": "T1", "correction": False, "decision": {}}
        st = self._full_state(LIB.DECISIONS_MAX + 5)
        LIB.stop_decide(st, _an(blocks=[blk]), True, False, False)
        self.assertEqual(st["decision_records"], LIB.DECISIONS_MAX + 5)             # the 5 unstored records are not forgotten
        new = dict(blk, id="d-new", hash8="hn")
        st = self._full_state(1000)
        LIB.stop_decide(st, _an(blocks=[new]), True, False, False)
        self.assertEqual(st["decision_records"], 1000)
        self.assertEqual(LIB.validate_state(st), (True, ""))


class LibDetails(unittest.TestCase):
    def test_wrapper_commands_are_skipped_before_the_command_name(self):
        # mutants: V49   rule: P7.5-shell
        self.assertEqual(LIB.bash_command_files("cp src.txt dest/b.txt", "", "/work"), ["dest/b.txt"])
        self.assertEqual(LIB.bash_command_files("sudo cp src.txt dest/b.txt", "", "/work"), ["dest/b.txt"])
        self.assertEqual(LIB.bash_command_files("env X=1 nohup cp src.txt dest/b.txt", "", "/work"), ["dest/b.txt"])

    def test_background_agent_message_in_a_text_block_is_a_returned_text(self):
        # mutants: V58   rule: P5.4-retdec
        e = [{"type": "user", "message": {"content": [{"type": "text", "text": "<agent-message>chose option A</agent-message>"}]}},
             {"type": "user", "message": {"content": [{"type": "text", "text": "plain human text"}]}}]
        self.assertEqual(LIB.returned_texts(e, e), ["<agent-message>chose option A</agent-message>"])

    def test_partial_last_line_of_a_subagent_file_is_read_by_the_next_call(self):
        # mutants: V63   rule: P7.5-subedits
        def line(path):
            return json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t", "name": "Edit",
                                                                              "input": {"file_path": path}}]}})
        with tempfile.TemporaryDirectory(dir=os.path.dirname(HERE)) as d:
            tp = os.path.join(d, "t.jsonl")
            sd = os.path.join(d, "t", "subagents")
            os.makedirs(sd)
            fp = os.path.join(sd, "agent-1.jsonl")
            second = line("a/f2.txt")
            with open(fp, "w", encoding="utf-8") as fh:
                fh.write(line("a/f1.txt") + "\n" + second[:20])
            r1 = LIB.read_subagents(tp, {})
            self.assertEqual(r1["files"], ["a/f1.txt"])
            with open(fp, "a", encoding="utf-8") as fh:
                fh.write(second[20:] + "\n")
            r2 = LIB.read_subagents(tp, r1["offsets"])
            self.assertEqual(r2["files"], ["a/f2.txt"])

    def test_subagent_offset_beyond_a_truncated_file_restarts_at_zero(self):
        # mutants: V62   rule: P7.5-subedits
        with tempfile.TemporaryDirectory(dir=os.path.dirname(HERE)) as d:
            tp = os.path.join(d, "t.jsonl")
            sd = os.path.join(d, "t", "subagents")
            os.makedirs(sd)
            fp = os.path.join(sd, "agent-1.jsonl")
            ln = json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t", "name": "Edit",
                                                                            "input": {"file_path": "a/f1.txt"}}]}}) + "\n"
            with open(fp, "w", encoding="utf-8") as fh:
                fh.write(ln)
            r = LIB.read_subagents(tp, {"agent-1.jsonl": len(ln) + 1000})
            self.assertEqual(r["files"], ["a/f1.txt"])
            self.assertEqual(r["offsets"], {"agent-1.jsonl": len(ln)})

    def test_ledger_row_hidden_only_by_a_standing_replacement(self):
        # mutants: L04   rule: P7.4-effective K32
        rows = [{"session_id": "s", "decision": {"id": "d-a", "superseded_by": "d-b"}},
                {"session_id": "s", "decision": {"id": "d-b"}},
                {"session_id": "s", "decision": {"id": "d-c"}, "supersedes": ["d-b"]}]
        self.assertEqual([r["decision"]["id"] for r in LIB.effective_ledger(rows)], ["d-a", "d-c"])
        rows = rows[:2]
        self.assertEqual([r["decision"]["id"] for r in LIB.effective_ledger(rows)], ["d-b"])


class ConductDetails(unittest.TestCase):
    def test_entries_and_block_are_cut_at_the_documented_limits(self):
        # mutants: N02 N03 N04   rule: K31
        c = _conduct()
        self.assertEqual(c._cut("x" * c.ENTRY_MAX), "x" * c.ENTRY_MAX)
        cut = c._cut("x" * (c.ENTRY_MAX + 1))
        self.assertEqual((len(cut), cut[-3:]), (c.ENTRY_MAX, "..."))
        decisions = [{"id": "d-l-%02d" % i, "lesson": "y" * 300, "revisit_trigger": "z" * 300} for i in range(10)]
        block = c.lessons_block(decisions)
        self.assertEqual((len(block), block[-3:]), (c.LESSONS_MAX, "..."))
        self.assertEqual((c.ENTRY_MAX, c.LESSONS_MAX), (200, 3000))

    def test_ledger_dedup_is_per_session(self):
        # mutants: N15   rule: P7.4-ledger
        c = _conduct()
        with tempfile.TemporaryDirectory(dir=os.path.dirname(HERE)) as d:
            p = os.path.join(d, "ledger.jsonl")
            with open(p, "w", encoding="utf-8") as fh:
                for sid in ("s1", "s2", "s1"):
                    fh.write(json.dumps({"session_id": sid, "decision": {"id": "d-same-id", "lesson": "from " + sid}}) + "\n")
            got = c.read_ledger(p)
        self.assertEqual(sorted(x["lesson"] for x in got), ["from s1", "from s2"])

    def test_subagent_without_a_payload_session_id_prints_unavailable(self):
        # mutants: N22   rule: K16 P7.4-share
        with tempfile.TemporaryDirectory(dir=os.path.dirname(HERE)) as d:
            hr = HookRunner(d, hook="option-pipeline-conduct.py")
            rc, out, _e = hr.run({"hook_event_name": "SubagentStart", "agent_id": "ag1", "agent_type": "implement"}, headless=True)
        self.assertEqual(rc, 0)
        self.assertIn("session_id: unavailable", out["hookSpecificOutput"]["additionalContext"].splitlines())


class Defects(unittest.TestCase):
    """Defects found by the model and mutation work (finding, root cause, fix, test)."""

    def test_t2_record_needs_the_three_distinct_directions(self):
        # defect SC-1 (mutants: V70)   rule: K8 P8.3-r5-match
        # root cause: `set(dirs) < {three}` is a PROPER-subset test, so a T2 record whose reviews are
        # general + reversibility-blast + intent-scope (one required direction replaced) passed, and released R5.
        rec = valid_record("pr-abc-1", "sess-1", "T2")
        self.assertEqual(LIB.check_record(rec), [])
        for bad in (["general", "reversibility-blast", "intent-scope"], ["feasibility", "feasibility", "intent-scope"],
                    ["feasibility", "reversibility-blast", "general"]):
            r = valid_record("pr-abc-1", "sess-1", "T2")
            r["reviews"] = [dict(r["reviews"][0], direction=d) for d in bad]
            self.assertTrue(any("T2 needs the three directions" in e for e in LIB.check_record(r)), bad)
        extra = valid_record("pr-abc-1", "sess-1", "T2")
        extra["reviews"].append(dict(extra["reviews"][0], direction="general"))
        self.assertEqual(LIB.check_record(extra), [])
        t1 = valid_record("pr-abc-1", "sess-1", "T1")
        t1["reviews"][0]["direction"] = "feasibility"
        self.assertTrue(any("T1 needs" in e for e in LIB.check_record(t1)))

    def test_user_only_escalation_carries_a_credential_or_secret_reason(self):
        # rule: K6 K47
        # design 17 (OP-1): an escalation names exactly one of user_only_reason and section4_condition
        d = TB._t0_block(1, "Small tidy in the engine")
        self.assertIn("an escalated decision names exactly one of user_only_reason and section4_condition",
                      LIB.check_decision(dict(d, escalated_to_user=True))[0])
        self.assertIn("an escalated decision names exactly one of user_only_reason and section4_condition",
                      LIB.check_decision(dict(d, escalated_to_user=True, user_only_reason="credential", section4_condition=3))[0])
        self.assertEqual(LIB.check_decision(dict(d, escalated_to_user=True, user_only_reason="credential")), ([], []))
        self.assertEqual(LIB.check_decision(dict(d, escalated_to_user=True, user_only_reason="secret")), ([], []))
        for kind in ("resource-access", "authorization"):
            self.assertEqual(LIB.check_decision(dict(d, escalated_to_user=True, user_only_reason=kind)), ([], []))
        self.assertTrue(LIB.check_decision(dict(d, escalated_to_user=True, user_only_reason="taste"))[0])

    def test_state_directory_is_gitignored_as_a_whole(self):
        # rule: K17
        root = os.path.normpath(os.path.join(OPDIR, "..", "..", "..", ".."))
        with open(os.path.join(root, ".gitignore"), encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh]
        self.assertIn(".laiath/.option-pipeline/", lines)


class RuleGaps(unittest.TestCase):
    """Rules that had no direct test before the rule index was built."""

    def test_reads_do_not_count_as_tool_calls(self):
        # rule: P5.4-reads
        ents = []
        for i, tool in enumerate(("Read", "Grep", "Glob", "Read", "Grep", "Glob")):
            ents.append(TB._entry("assistant", [{"type": "tool_use", "id": "r%d" % i, "name": tool, "input": {"file_path": "a.py"}}], i))
        self.assertEqual(LIB.count_activity(ents, ents), (0, 0))
        ents.append(TB._entry("assistant", [{"type": "tool_use", "id": "w", "name": "Edit", "input": {"file_path": "a.py"}}], 9))
        self.assertEqual(LIB.count_activity(ents, ents), (1, 0))

    def test_forged_low_counters_buy_at_most_cap_plus_n_denies(self):
        # rule: F9
        # Design 17 has no cap release (R6/R7 are deleted): a question that failed the scope-first gate and has no valid
        # record is denied every time, so a state rewritten to zero buys nothing. Per round the agent asks more often than
        # either old cap (max(LINEAGE_CAP, SESSION_CAP) + 2 times, so a cap release would show), every ask is denied, and
        # the rounds are independent: denies = rounds * asks.
        rounds, asks = 3, max(LIB.LINEAGE_CAP, LIB.SESSION_CAP) + 2
        denies = 0
        for _round in range(rounds):
            st = LIB.empty_state()                     # an agent that rewrites its own state to zero
            for _ in range(asks):
                if LIB.auq_decide(st, "lin", "D", True, False)["action"] == "deny":
                    denies += 1
        self.assertEqual(denies, rounds * asks)

    def test_subagent_decision_blocks_are_not_audited(self):
        # rule: K18
        bad = TB._fence({"v": 1, "id": "d-broken-one"})
        sub = {"files": [], "bash_files": [], "tools": 0, "texts": ["I chose A." + bad], "offsets": {}, "truncated": False}
        with tempfile.TemporaryDirectory(dir=os.path.dirname(HERE)) as root:
            tr = [TB._entry("user", "Do the work.", 0), TB._entry("assistant", [{"type": "text", "text": "Done."}], 1)]
            an = LIB.analyze_stop("", tr, None, root, "sess-k18", sub=sub)
        self.assertEqual((an["blocks"], [v["code"] for v in an["violations"]]), ([], []))


class DecidedAmbiguities(unittest.TestCase):
    """One pin per decided design ambiguity (DR-A01..DR-A14, K35..K41): the reading chosen in
    `sessions/.../findings-and-proposals/06-ambiguity-decisions.md` is the only one the code may have."""

    def test_a01_the_deny_text_names_the_lineage_only_when_there_is_one_and_no_block_count(self):
        # rule: K35   (design 17 deletes the "Block n/cap" line with the cap release; mutant X01 removed with it)
        text = LIB.auq_reason(None, "T1", [], 2, 2)
        self.assertNotIn("lineage_id", text)
        with_lineage = LIB.auq_reason("lq-abc", "T1", [], 2, 4)
        self.assertIn("(lineage_id: lq-abc)", with_lineage)
        for t in (text, with_lineage):
            self.assertNotIn("Block 2/", t)
            self.assertNotIn("cap applies", t)

    def test_a02_release_rows_carry_zero_and_a_capped_stop_key_its_count(self):
        # mutants: X02 A18 A19   rule: K35
        st = LIB.empty_state()                                                   # no AUQ cap release; R5 removed too
        st["lineage_blocks"]["lin"] = LIB.LINEAGE_CAP
        r8 = LIB.auq_decide(st, "lin", "D", True, False)
        self.assertEqual((r8["action"], r8["rule"], r8["block_n"]), ("deny", "R8", LIB.LINEAGE_CAP + 1))   # a deny carries its count
        an = _an(violations=[{"code": "S5", "key": "qs-1", "lineage": None, "tier": None, "errors": [], "sentence": "x?"}])
        st = LIB.empty_state()
        st["chain_blocked"] = True
        r = LIB.stop_decide(st, an, True, True, False)
        self.assertEqual((r["action"], r["released_by"], r["block_n"]), ("allow", "chain", 0))
        st = LIB.empty_state()
        st["stop_keys"] = {"S5:qs-1": 1}
        r = LIB.stop_decide(st, an, True, False, False)
        self.assertEqual((r["released_by"], r["block_n"]), ("cap", 1))

    def test_a03_a_returned_text_in_the_transcript_and_its_handback_counts_once(self):
        # mutants: X03   rule: K36
        text = "I chose A and I'll go with it."      # W7 F-7: two first-person choice forms
        tr = [TB._entry("user", "Go.", 0),
              TB._entry("assistant", [{"type": "tool_use", "id": "ag1", "name": "Agent", "input": {"prompt": "p"}}], 1),
              TB._entry("user", [{"type": "tool_result", "tool_use_id": "ag1", "content": text}], 2),
              TB._entry("assistant", [{"type": "text", "text": "Done."}], 3)]
        sub = {"files": [], "bash_files": [], "tools": 0, "texts": [text], "offsets": {}, "truncated": False}
        with tempfile.TemporaryDirectory(dir=os.path.dirname(HERE)) as root:
            an = LIB.analyze_stop("", tr, None, root, "sess-a03", sub=sub)
            only_main = LIB.analyze_stop("", tr, None, root, "sess-a03", sub=None)
        self.assertEqual((an["prose_n"], only_main["prose_n"]), (2, 2))

    def test_a04_a_changed_block_that_already_carried_the_lesson_emits_s4_again(self):
        # mutants: X04   rule: K35
        blk = {"id": "d-x", "lineage": None, "hash8": "h1", "tier": "T0", "correction": True, "decision": {}}
        st = LIB.empty_state()
        self.assertEqual([b["id"] for b in LIB.stop_decide(st, _an(blocks=[blk]), False, False, False)["s4"]], ["d-x"])
        again = dict(blk, hash8="h2")
        self.assertEqual([b["id"] for b in LIB.stop_decide(st, _an(blocks=[again]), False, False, False)["s4"]], ["d-x"])
        same = dict(blk, hash8="h2")
        self.assertEqual(LIB.stop_decide(st, _an(blocks=[same]), False, False, False)["s4"], [])

    def test_a05_interactive_stop_writes_one_s3_event_per_violation_then_one_s6(self):
        # mutants: X05 T18 D71 D72   rule: K35 (design 17 OI-5: every interactive Stop ends with one S6 row)
        with tempfile.TemporaryDirectory(dir=os.path.dirname(HERE)) as d:
            hr = HookRunner(d)
            edits = [TB._entry("assistant", [{"type": "tool_use", "id": "e%d" % i, "name": "Edit", "input": {"file_path": f}}], i + 1)
                     for i, f in enumerate(("a/x.py", "b/y.py"))]
            good = TB._t0_block(1, "Small tidy in the engine")
            msg = "Done.\n" + TB._fence(good) + "\n" + TB._fence({"v": 1, "id": "d-broken-one"})
            tr = hr.transcript([TB._entry("user", "Go.", 0)] + edits + [TB._entry("assistant", [{"type": "text", "text": msg}], 9)])
            rc, out, _e = hr.run({"hook_event_name": "Stop", "session_id": "sess-a05", "transcript_path": tr,
                                  "last_assistant_message": msg}, headless=False)
            self.assertEqual(rc, 0)
            self.assertEqual(sorted(e["outcome"] for e in hr.events() if e["stage"] == "S3"), ["V3", "V4"])
            self.assertEqual([(e["action"], e["headless"]) for e in hr.events() if e["stage"] == "S6"], [("allow", False)])
            self.assertEqual(hr.events()[-1]["stage"], "S6")                      # the S6 row closes the Stop
            # HOOK-CHANGE-TRIAGE hook-message-contract: stop-gate.py no longer prints the interactive V3/V4 systemMessage; S3 and S6 events stay;
            # failure was "TypeError: NoneType is not iterable at list(out) == [systemMessage]"; verdict: TEST-WRONG;
            # evidence: SID-009 M3/M4 (silent pass, no systemMessage-only JSON); action: test edited (out is None).
            self.assertIsNone(out)

    def test_a06_a_structured_edit_outside_the_project_is_not_a_task_file(self):
        # mutants: V19 V20 V71 V72   rule: K37
        self.assertEqual(LIB._rel_path("/work/a/b.py", "/work"), "a/b.py")
        self.assertEqual(LIB._rel_path("a/b.py", "/work"), "a/b.py")
        for outside in ("/etc/x.cfg", "/workshop/a.py", "C:/Users/x/a.py", "../" + "a.py", ".."):
            self.assertIsNone(LIB._rel_path(outside, "/work"), outside)
        self.assertIsNone(LIB._rel_path("/home/u/a.py", ""))
        self.assertEqual(LIB._rel_path("..a/b.py", "/work"), "..a/b.py")

    def test_a07_the_conduct_hook_injects_nothing_under_the_bypass_env(self):
        # mutants: X06   rule: K38
        with tempfile.TemporaryDirectory(dir=os.path.dirname(HERE)) as d:
            hr = HookRunner(d, hook="option-pipeline-conduct.py")
            rc, out, _e = hr.run({"hook_event_name": "SessionStart", "session_id": "s1"}, headless=True,
                                 extra_env={"OPTION_PIPELINE_BYPASS": "1"})
            self.assertEqual((rc, out), (0, None))
            rc, out, _e = hr.run({"hook_event_name": "SessionStart", "session_id": "s1"}, headless=True)
            self.assertIn("additionalContext", out["hookSpecificOutput"])

    def test_a08_a_trigger_closes_only_when_its_successor_stands(self):
        # mutants: N17 N39   rule: K39
        c = _conduct()
        with tempfile.TemporaryDirectory(dir=os.path.dirname(HERE)) as d:
            p = os.path.join(d, "ledger.jsonl")

            def rows(*rs):
                with open(p, "w", encoding="utf-8") as fh:
                    for r in rs:
                        fh.write(json.dumps(r) + "\n")
                return {x["id"]: x.get("superseded_by") for x in c.read_ledger(p)}
            a = {"session_id": "s", "decision": {"id": "d-a", "superseded_by": "d-b", "revisit_trigger": "t"}}
            self.assertEqual(rows(a), {"d-a": None})                                     # successor never recorded: stays open
            self.assertEqual(rows(a, {"session_id": "s", "decision": {"id": "d-b"}}), {"d-a": "d-b", "d-b": None})
            self.assertEqual(rows({"session_id": "s", "decision": {"id": "d-a"}},
                                  {"session_id": "s", "decision": {"id": "d-c"}, "supersedes": ["d-a"]}),
                             {"d-a": "d-c", "d-c": None})
            self.assertEqual(rows(a, {"session_id": "s2", "decision": {"id": "d-b"}}), {"d-a": None, "d-b": None})   # other session
            # the library agrees with the hook on every shape above
            lib_rows = [a, {"session_id": "s", "decision": {"id": "d-b"}}]
            self.assertEqual([r["decision"]["id"] for r in LIB.effective_ledger(lib_rows)], ["d-b"])
            self.assertEqual([r["decision"]["id"] for r in LIB.effective_ledger([a])], ["d-a"])

    def test_a09_consent_words_match_as_whole_words(self):
        # mutants: Q03 X07   rule: K40
        self.assertEqual(LIB.classify(_q("Go", "Proceed?", ["Okay", "No"])), "D")
        self.assertEqual(LIB.classify(_q("Go", "Proceed?", ["Yesterday", "No"])), "D")
        self.assertEqual(LIB.classify(_q("Go", "Proceed?", ["Yes", "Nothing"])), "D")
        self.assertEqual(LIB.classify(_q("Go", "Proceed?", ["Yes", "Holdout"])), "D")
        self.assertEqual(LIB.classify(_q("Go", "Proceed?", ["Yes, go ahead", "No, stop"])), "C")
        self.assertEqual(LIB.classify(_q("Go", "Proceed?", ["OK.", "Cancel it"])), "C")

    def test_a10_a_subagent_stop_payload_follows_the_env_alone(self):
        # mutants: X08   rule: K38
        msg = "Which layout should I use?"
        with tempfile.TemporaryDirectory(dir=os.path.dirname(HERE)) as d:
            hr = HookRunner(d)
            tr = hr.transcript([TB._entry("user", "Go.", 0), TB._entry("assistant", [{"type": "text", "text": msg}], 1)])
            payload = {"hook_event_name": "Stop", "session_id": "sess-a10", "agent_id": "ag9", "transcript_path": tr,
                       "last_assistant_message": msg}
            rc, out, _e = hr.run(payload, headless=False)
            # design 17: an interactive Stop blocks an S5 prose question once; the payload's agent_id does not make it headless
            self.assertEqual((rc, out["decision"]), (0, "block"))
            self.assertEqual([(e["stage"], e["action"], e["headless"], e["subagent"]) for e in hr.events()],
                             [("S5", "block", False, True), ("S6", "allow", False, True)])
            n = len(hr.events())
            rc, out, _e = hr.run(dict(payload, session_id="sess-a10b"), headless=True)
            self.assertEqual(out["decision"], "block")
            self.assertEqual([(e["stage"], e["action"], e["headless"], e["subagent"]) for e in hr.events()[n:]],
                             [("S5", "block", True, True), ("S6", "allow", True, True)])      # FC1: the headless block leaves an S6 row

    def test_a11_returned_text_decision_words_are_whole_words(self):
        # mutants: X09   rule: K36
        self.assertIsNone(LIB.RET_DECISION_RE.search("Alternatively we could wait."))
        self.assertIsNone(LIB.RET_DECISION_RE.search("indecision"))
        self.assertIsNotNone(LIB.RET_DECISION_RE.search("Two alternatives remain."))
        self.assertIsNotNone(LIB.RET_DECISION_RE.search("an Alternative is B"))

    def test_a12_mv_counts_source_and_destination(self):
        # mutants: X10   rule: K37
        self.assertEqual(sorted(LIB.bash_command_files("mv a.txt b/c.txt", "", "/work")), ["a.txt", "b/c.txt"])
        self.assertEqual(sorted(LIB.bash_command_files("git mv a.txt b/c.txt", "", "/work")), ["a.txt", "b/c.txt"])

    def test_a13_a_payload_without_a_valid_session_id_falls_back_to_the_agent_id(self):
        # mutants: X11 X12   rule: K38
        self.assertEqual(LIB.effective_session_id({"session_id": "sess-1", "agent_id": "ag1"}), "sess-1")
        self.assertEqual(LIB.effective_session_id({"agent_id": "ag1"}), "a-ag1")
        self.assertEqual(LIB.effective_session_id({"session_id": "bad id!", "agent_id": "ag1"}), "a-ag1")
        self.assertIsNone(LIB.effective_session_id({"session_id": "bad id!"}))
        self.assertIsNone(LIB.effective_session_id({"session_id": "bad id!", "agent_id": "no way!"}))

    def test_a14_events_decided_before_classification_carry_no_tier(self):
        # mutants: X13   rule: K35
        with tempfile.TemporaryDirectory(dir=os.path.dirname(HERE)) as d:
            hr = HookRunner(d, hook="option-pipeline-auq.py")
            payload = {"hook_event_name": "PreToolUse", "tool_name": "AskUserQuestion", "session_id": "sess-a14",
                       "tool_input": _q("Deploy to production", "Where?", ["a", "b"])}
            hr.run(payload, headless=True, extra_env={"OPTION_PIPELINE_BYPASS": "1"})
            hr.run(payload, headless=True)
            ev = hr.events()
            # R1-rework-14: a classified event carries the hint as the feature `tier_hint:t2` and the tier of a cited record (none here)
            self.assertEqual([(e["released_by"], e["tier"], "tier_hint:t2" in e["matched_features"]) for e in ev],
                             [("bypass", None, False), ("none", None, True)])

    def test_k41_stop_checks_run_in_the_table_order_and_only_s3b_is_deferred(self):
        # rule: K41 T5.6-1 T5.6-2 T5.6-3 T5.6-4
        def viol(code, key):
            return {"code": code, "key": key, "lineage": None, "tier": None, "errors": ["e"], "sentence": "x?"}
        vs = [viol("S5", "qs-1"), viol("V3", "d-a-b"), viol("V4", "d-a-c")]
        busy = dict(tool_inc=LIB.TOOL_MIN)                                      # S3b applies on the counters alone
        capped = {}
        for want in ("S5", "V3", "V4", "S3b"):
            st = LIB.empty_state()
            st["stop_keys"] = dict(capped)
            r = LIB.stop_decide(st, _an(violations=list(vs), **busy), True, False, False)
            self.assertEqual((r["action"], r["violation"]["code"]), ("block", want))
            if want != "S3b":
                capped["%s:%s" % (want, r["violation"]["key"])] = 1
        st = LIB.empty_state()                                                  # S3b is the only check a running background task defers
        st["stop_keys"] = dict(capped)
        r = LIB.stop_decide(st, _an(violations=list(vs), **busy), True, False, True)
        self.assertEqual((r["action"], r["released_by"], r["violation"]["code"]), ("allow", "cap", "S5"))
        st = LIB.empty_state()
        self.assertEqual(LIB.stop_decide(st, _an(**busy), True, False, True)["pending"], [])
        st = LIB.empty_state()
        self.assertEqual(LIB.stop_decide(st, _an(violations=vs[:1], **busy), True, False, True)["violation"]["code"], "S5")
        st = LIB.empty_state()
        st["s3b_blocked"] = True                                                # S3b is once per chain : a re-stop of the chain is capped
        r = LIB.stop_decide(st, _an(**busy), True, True, False)
        self.assertEqual((r["action"], r["released_by"], r["violation"]["code"]), ("allow", "cap", "S3b"))

    def test_k41_every_stop_emits_one_s6_row_interactive_and_headless(self):
        # rule: K41 (design 17 OI-5: an interactive Stop with nothing to report still leaves one S6 row)
        with tempfile.TemporaryDirectory(dir=os.path.dirname(HERE)) as d:
            hr = HookRunner(d)
            tr = hr.transcript([TB._entry("user", "Go.", 0), TB._entry("assistant", [{"type": "text", "text": "Done."}], 1)])
            rc, out, _e = hr.run({"hook_event_name": "Stop", "session_id": "sess-k41", "transcript_path": tr,
                                  "last_assistant_message": "Done."}, headless=False)
            self.assertEqual((rc, out), (0, None))
            self.assertEqual([(e["stage"], e["headless"]) for e in hr.events()], [("S6", False)])
            rc, out, _e = hr.run({"hook_event_name": "Stop", "session_id": "sess-k41h", "transcript_path": tr,
                                  "last_assistant_message": "Done."}, headless=True)
            self.assertEqual([(e["stage"], e["headless"]) for e in hr.events()], [("S6", False), ("S6", True)])

    def test_the_model_registry_has_no_unspecified_tag_left(self):
        # rule: K35
        import selfcheck_model as M
        self.assertEqual(sorted(M.AMBIGUITIES), ["A%02d" % i for i in range(1, 15)])
        self.assertTrue(all("DR-" + k in v for k, v in M.AMBIGUITIES.items()))


class LockScope(unittest.TestCase):
    """Design section 6 (P6-lock-scope, R3-A3-4): the lock covers read, evaluate, increment and `os.replace` only; it is never
    held across a transcript read, a subagent read, a decision validation or a pipeline record read. The hooks run in this
    process with spies on the library: every call to a reader or validator records whether the lock was held at that moment.
    The spies wrap the real functions, and the test also requires that the locked step ran and that every guarded function
    was reached, so a refactor that stops calling them cannot make it pass vacuously."""

    def _run(self, hook, payload, base, guarded, locked_step):
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        mod = load_hook(hook)                                     # the hook imports the library by name: the same module object
        import _option_pipeline as L
        log, depth = [], [0]
        orig_locked = L.locked

        @contextlib.contextmanager
        def locked_spy(*a, **k):
            with orig_locked(*a, **k):
                depth[0] += 1
                log.append(("lock", 1))
                try:
                    yield
                finally:
                    depth[0] -= 1

        def spy(name):
            fn = getattr(L, name)

            def wrapper(*a, **k):
                log.append((name, depth[0]))
                return fn(*a, **k)
            return wrapper

        patches = {"locked": locked_spy}
        patches.update({n: spy(n) for n in list(guarded) + [locked_step]})
        env = {"CLAUDE_PROJECT_DIR": base, "LAIATH_HOOK_ERROR_LOG": os.path.join(base, "hook-errors.jsonl"),
               "LAIATH_HEADLESS_GOAL": "1"}
        old_stdin = sys.stdin
        sys.stdin = io.TextIOWrapper(io.BytesIO(json.dumps(payload).encode("utf-8")), encoding="utf-8")
        try:
            with _patched(L, patches), _patched_env(env), contextlib.redirect_stdout(io.StringIO()):
                try:
                    mod.main()
                except SystemExit:
                    pass
        finally:
            sys.stdin = old_stdin
        return log

    def _assert_scope(self, log, guarded, locked_step):
        seen = {n for n, _d in log}
        for n in guarded:
            self.assertIn(n, seen, "%s was never reached: the test would pass vacuously" % n)
        self.assertIn(locked_step, seen)
        held = [(n, dp) for n, dp in log if n in guarded and dp]
        self.assertEqual(held, [], "reader or validator ran while the state lock was held: %r" % held)
        self.assertEqual([dp for n, dp in log if n == locked_step], [1], "the decision step must run inside the lock")

    def test_the_stop_hook_reads_and_validates_outside_the_lock(self):
        # mutants: Z01 Z02 Z03   rule: P6-lock-scope
        with tempfile.TemporaryDirectory(dir=os.path.dirname(HERE)) as base:
            sid = "sess-lockscope"
            b = TB.build("I2", "valid")                                        # cites a pipeline_ref, so V3 resolves a record
            write_ref_records(os.path.join(base, ".laiath", ".option-pipeline"), b, sid)
            tp = os.path.join(base, "tr.jsonl")
            write_transcript(tp, b["transcript"])
            sub = os.path.join(base, "tr", "subagents")
            os.makedirs(sub)
            write_transcript(os.path.join(sub, "agent-aa.jsonl"), [TB._entry("assistant", [{"type": "text", "text": "x"}], 0)])
            payload = dict(b["payload"], session_id=sid, transcript_path=tp, stop_hook_active=False)
            guarded = ("read_tail", "read_subagents", "analyze_stop", "check_decision", "resolve_pipeline_ref")
            # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
            log = self._run("stop-gate.py", payload, base, guarded, "stop_decide")
            self._assert_scope(log, guarded, "stop_decide")

    def test_the_auq_hook_reads_the_pipeline_record_outside_the_lock(self):
        # mutants: Z04   rule: P6-lock-scope
        with tempfile.TemporaryDirectory(dir=os.path.dirname(HERE)) as base:
            case = fx("auq_denials.json")["cases"][1]
            lin = case["lineage_v1"]["id"]
            root = os.path.join(base, ".laiath", ".option-pipeline")
            write_record(root, valid_record("pr-lock-scope", "sess-lockscope", "T1", lin), lineage=lin)
            payload = {"hook_event_name": "PreToolUse", "tool_name": "AskUserQuestion", "session_id": "sess-lockscope",
                       "tool_input": case["tool_input"]}
            guarded = ("find_lineage_record", "_load_record", "check_record")
            log = self._run("option-pipeline-auq.py", payload, base, guarded, "auq_decide")
            self._assert_scope(log, guarded, "auq_decide")


class S6Counters(unittest.TestCase):
    """R1-w7reviewb-10: the seeded traces never hold more than 200 distinct decisions, so the cap of the S6 `tier_records`
    feature needs a hand-built state (the same shape as the 205-record hook run in test_option_pipeline_prose_markers_and_counters.py)."""

    def test_tier_records_feature_is_capped_by_the_stored_count(self):
        # mutants: W05   rule: S6
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
        mod = load_hook("stop-gate.py")
        state = {"decision_records": LIB.DECISIONS_MAX + 5}
        res = {"stored": LIB.DECISIONS_MAX, "claim_decisions": False, "claim_decision_n": 0}
        self.assertEqual(mod._s6_features(["a"], state, res), ["a", "tier_records:%d" % LIB.DECISIONS_MAX])
        self.assertEqual(mod._s6_features([], {"decision_records": 3}, dict(res, stored=7)), ["tier_records:3"])
        self.assertEqual(mod._s6_features([], {"decision_records": 3}, dict(res, stored=3, claim_decisions=True, claim_decision_n=2)),
                         ["tier_records:3", "claim_decisions:2"])



# ---- R3-rework-1 (option R1-r6-9): the reference model against the library and hooks for the escalation-record checks C9 and C10,
# the recommended-label deny, the CLI T0 V4 exemptions, the PostToolUse answer branch and the `resolved_by` trigger filter ----
import selfcheck_model as _M  # noqa: E402
import time as _time  # noqa: E402

_EVID = "the access attempt failed with a permission error and no cached credential exists in the session environment today"


def _write_esc(root, sid, did, subject, reason, **extra):
    d = {"id": did, "subject": subject, "escalated_to_user": True, "escalation_evidence": _EVID,
         "no_pipeline_reason": "a user-only value has no options to compare", "user_only_reason": reason}
    d.update(extra)
    os.makedirs(root, exist_ok=True)
    with open(LIB.ledger_path(root), "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"session_id": sid, "decision": d}) + "\n")
    return d


class ModelClassUEscalation(unittest.TestCase):
    SUBJ = "team repo access credential"
    SUPPLY = ["Enter it in my next message", "Skip"]

    def test_c9_c10_agree_with_the_library_over_a_grid(self):
        # mutants: U01 U02 U03 U04 U05 U06   rule: T5.2-2
        now = _time.time()
        labelsets = {"supply": self.SUPPLY, "two-supply": ["Enter it", "Paste it", "Skip"], "menu": ["Use sudo apt", "Use conda"],
                     "none": []}
        altsets = {"none": None, "ask": [{"id": "ask-user"}], "ask-and-one": [{"id": "ask-user"}, {"id": "a"}],
                   "two": [{"id": "a"}, {"id": "b"}], "bad": "x"}
        probes = {
            "ok-git": {"kind": "git", "target": "https://host.invalid/team/repo.git", "exit": 128, "at": now},
            "zero": {"kind": "git", "target": "https://host.invalid/team/repo.git", "exit": 0, "at": now},
            "stale": {"kind": "git", "target": "https://host.invalid/team/repo.git", "exit": 128, "at": now - 4000},
            "future": {"kind": "git", "target": "https://host.invalid/team/repo.git", "exit": 128, "at": now + 600},
            "wrong-kind": {"kind": "env", "target": "TEAM_REPO", "exit": 1, "at": now},
            "bool-exit": {"kind": "git", "target": "https://host.invalid/team/repo.git", "exit": True, "at": now},
            "unnamed": {"kind": "git", "target": "https://host.invalid/other/thing.git", "exit": 128, "at": now},
            "missing": None,
        }
        texts = {"path-named": "d-esc-u1 Enter the team/repo access credential",
                 "url-named": "d-esc-u1 Enter the team repo access credential for https://host.invalid/team/repo.git",
                 "unnamed": "d-esc-u1 Enter the team repo access credential please"}
        n = 0
        for (ln, labels), (an, alts), (pn, probe), (tn, text), medium in [
                (a, b, c, d, e) for a in labelsets.items() for b in altsets.items() for c in probes.items() for d in texts.items()
                for e in ("auq", "stop")]:
            d = {"id": "d-esc-u1", "subject": self.SUBJ, "escalated_to_user": True, "user_only_reason": "credential",
                 "escalation_evidence": _EVID, "no_pipeline_reason": "a user-only value has no options to compare"}
            if alts is not None:
                d["alternatives"] = alts
            if probe is not None:
                d["access_probe"] = probe
            row = {"session_id": "s1", "decision": d}
            q = {"text": text, "labels": labels, "cls": "U"}
            real = LIB.escalation_valid(row, q, {}, None, "s1", medium, now)
            model = _M.class_u_escalation(d, "credential", labels, text, medium, now)
            self.assertEqual(real, model, (ln, an, pn, tn, medium))
            n += 1
        self.assertEqual(n, 4 * 5 * 8 * 3 * 2)

    def test_c9_c10_leave_other_reasons_alone(self):
        # mutants: U03   rule: T5.2-2
        d = {"id": "d-esc-u1", "subject": "retry count of the loop guard", "escalated_to_user": True,
             "user_only_reason": "authorization", "escalation_evidence": _EVID,
             "no_pipeline_reason": "a user-only value has no options to compare"}
        self.assertIsNone(_M.class_u_escalation(d, "authorization", ["Yes", "No"], "x", "auq", 0.0))

    def test_a_recommended_label_denies_a_valid_menu_question_only(self):
        # mutants: U07   rule: K48 T5.2-2
        for medium in ("auq", "stop"):
            for labels in (["Enter it (recommended)", "Skip"], ["Enter it ( Recommended )", "Skip"], ["Enter it", "Skip"],
                           ["Enter it (rec)", "Skip"]):
                with tempfile.TemporaryDirectory() as root:
                    _write_esc(root, "s1", "d-esc-u1", "team repo access credential", "credential",
                               access_probe={"kind": "git", "target": "https://host.invalid/team/repo.git", "exit": 128,
                                             "at": _time.time()})
                    q = {"text": "d-esc-u1 Enter the team/repo access credential", "labels": labels, "cls": "U",
                         "lineage": "lin-1"}
                    g = LIB.question_gate([q], root, "s1", {}, "main", medium)
                    want = "recommended-on-escalation" if _M.recommended_deny(labels, medium) else None
                    self.assertEqual(g["why"], want, (medium, labels))


class ModelCliV4(unittest.TestCase):
    """The Stop hook against `cli_v4_charged` for a T0 record written by `decide.py` (V4 of a command record)."""

    def _h(self):
        from test_cli_decision_v4 import CliDecisionV4
        h = CliDecisionV4("cli_record")
        h.setUp()
        self.addCleanup(h.tmp.cleanup)
        return h

    def _check(self, h, outcome_files, marker_lost, sub_files):
        rows = LIB.read_jsonl(os.path.join(h.hr.root, "ledger.jsonl"))
        d = rows[-1]["decision"]
        charged, nfiles, ndirs = _M.cli_v4_charged(d, marker_lost, outcome_files, sub_files)
        evs = [e for e in h.hr.events() if e.get("outcome") == "V4"]
        self.assertEqual(bool(evs), charged, (d, outcome_files, sub_files))
        if charged:
            self.assertIn("files:%d" % nfiles, evs[0]["matched_features"])
            self.assertIn("dirs:%d" % ndirs, evs[0]["matched_features"])

    def test_charged_record_and_the_recorded_for_and_chosen_files_exemptions(self):
        # mutants: U08 U09   rule: K20 P5.3-V4
        many = type(self._h()).MANY
        for kwargs in ({}, {"extra": ("--recorded-for", "agent-a1")}, {"alt_file": "a/one.txt"}):
            h = self._h()
            alt = kwargs.get("alt_file")
            rc, _o, err = h.cli_record("d-cache-layout", "T0", alt, *kwargs.get("extra", ()))
            self.assertEqual(rc, 0, err)
            h.stop(h.turn(many))
            self._check(h, many, False, [])

    def test_marker_lost_skips_the_check(self):
        # mutants: U10   rule: P7.5-marker
        h = self._h()
        many = type(h).MANY
        h.stop(h.turn(["a/1.txt"]))
        rc, _o, err = h.cli_record("d-cache-layout")
        self.assertEqual(rc, 0, err)
        h.stop(h.turn(many, start=100))
        self.assertIn("marker_lost", [e for e in h.hr.events() if e.get("stage") == "S6"][-1]["matched_features"])
        self._check(h, many, True, [])

    def test_subagent_files_are_not_charged_with_and_without_the_record_call_in_the_transcript(self):
        # mutants: U11 U12   rule: P7.5-subedits K31
        for with_call in (False, True):
            h = self._h()
            many = type(h).MANY
            rc, _o, err = h.cli_record("d-cache-layout")
            self.assertEqual(rc, 0, err)
            edits = h.turn(many)
            main = edits[:-1] + [h._bash_record("d-cache-layout", 500)] + edits[-1:] if with_call else edits
            path = os.path.join(h.base, "sess-cli-v4.jsonl")
            write_transcript(path, main)
            sdir = os.path.join(h.base, "sess-cli-v4", "subagents")
            os.makedirs(sdir, exist_ok=True)
            write_transcript(os.path.join(sdir, "agent-a1.jsonl"), h.turn(many, start=200))
            payload = {"hook_event_name": "Stop", "session_id": "sess-cli-v4", "stop_hook_active": False,
                       "transcript_path": path, "last_assistant_message": "Done.", "background_tasks": []}
            h.hr.run(payload, True)
            self._check(h, many, False, many)

    def test_a_user_answered_row_is_not_charged(self):
        # mutants: U13
        h = self._h()
        many = type(h).MANY
        LIB.append_ledger(h.hr.root, "sess-cli-v4", None, {"v": 1, "id": "d-answered", "subject": "which layout the folder takes",
                                                           "chosen": "a", "tier": {"level": "T0"}, "resolved_by": "user"})
        h.stop(h.turn(many))
        self._check(h, many, False, [])


class ModelAnswerBranch(unittest.TestCase):
    class _FakeL:
        DECISION_ID_RE = LIB.DECISION_ID_RE

        def __init__(self):
            self.calls = []

        def record_user_answer(self, root, sid, did, answer, **kw):
            self.calls.append((did, answer, kw.get("labels")))

    @staticmethod
    def _qs(*specs):
        return {"questions": [{"header": h, "question": q, "multiSelect": False,
                               "options": [{"label": l, "description": "d"} for l in labels]} for h, q, labels in specs]}

    def test_the_post_tool_use_branch_records_what_the_model_predicts(self):
        # mutants: U14 U15
        hook = load_hook("option-pipeline-auq.py")
        one = self._qs(("Cred", "d-aaa-one Which credential?", ["Enter it", "Skip"]))
        two = self._qs(("Cred", "d-aaa-one and d-bbb-two Which?", ["Enter it", "Skip"]))
        twice = self._qs(("Cred d-aaa-one", "Which d-aaa-one credential?", ["Enter it", "Skip"]))
        none = self._qs(("Cred", "Which credential?", ["Enter it", "Skip"]))
        multi = self._qs(("A", "d-aaa-one first?", ["x", "y"]), ("B", "d-bbb-two second?", ["p", "q"]))
        cases = [
            (one, {"answers": {"d-aaa-one Which credential?": "Skip"}}),
            (one, {"answers": {"Which credential?": "Skip"}}),
            (one, {"answers": {"Which credential?": ["Enter it", "Skip"]}}),
            (one, {"answers": {"Which credential?": 7}}),
            (one, {"answers": {"Which credential?": "  "}}),
            (one, {"answers": {"Which credential?": {"x": 1}}}),
            (dict(one, answers={"Which credential?": "Skip"}), {"answers": "not a map"}),
            (dict(one, answers={"Which credential?": "Skip"}), None),
            (dict(one, answers={"Which credential?": "Skip"}), {"answers": {"Other": "Skip"}}),
            (two, {"answers": {"d-aaa-one and d-bbb-two Which?": "Skip"}}),
            (twice, {"answers": {"Which d-aaa-one credential?": "Skip"}}),
            (none, {"answers": {"Which credential?": "Skip"}}),
            (multi, {"answers": {"d-aaa-one first?": "x", "d-bbb-two second?": "q"}}),
            (one, "not a dict"),
            (one, {}),
        ]
        for ti, tr in cases:
            fake = self._FakeL()
            hook.record_answers(fake, "/r", "s1", ti, tr, False, False, "S4")
            self.assertEqual(fake.calls, _M.post_answers(ti, tr), (ti, tr))

    def test_a_class_u_free_text_answer_is_never_stored(self):
        # mutants: U16
        for reason in ("credential", "authorization"):
            for answer, labels in (("Skip", ["Enter it", "Skip"]), ("hunter2", ["Enter it", "Skip"]), ("hunter2", None),
                                   ("  Skip  ", ["Enter it", "Skip"]), ("x" * 600, ["Enter it", "Skip"])):
                with tempfile.TemporaryDirectory() as root:
                    d = _write_esc(root, "s1", "d-aaa-one", "team repo access credential", reason)
                    self.assertEqual(LIB.record_user_answer(root, "s1", "d-aaa-one", answer, labels=labels), "ok")
                    got = LIB.read_jsonl(LIB.ledger_path(root))[-1]["decision"]["user_answer"]
                    self.assertEqual(got, _M.stored_answer(d, answer, labels), (reason, answer, labels))


class ModelTriggerFilter(unittest.TestCase):
    def test_a_user_answered_record_has_no_open_trigger(self):
        # mutants: U17   rule: 7.4 triggers (R1-r6-2)
        hook = load_hook("option-pipeline-conduct.py")
        variants = {"open": {}, "user": {"resolved_by": "user"}, "empty-string": {"resolved_by": ""},
                    "non-string": {"resolved_by": True}, "none": {"resolved_by": None}, "superseded": {"superseded_by": "d-zzz-new"},
                    "blank-trigger": {"revisit_trigger": "   "}}
        decisions, want = [], []
        for i, (name, extra) in enumerate(variants.items()):
            d = {"id": "d-var-%d" % i, "revisit_trigger": "a caller fails %s" % name}
            d.update(extra)
            decisions.append(d)
            if _M.trigger_open(d):
                want.append(d["id"])
        text = hook.lessons_block(decisions)
        shown = [d["id"] for d in decisions if (d["id"] + ":") in text]
        self.assertEqual(sorted(shown), sorted(want))
        self.assertNotIn("d-var-1:", text)


if __name__ == "__main__":
    unittest.main()
