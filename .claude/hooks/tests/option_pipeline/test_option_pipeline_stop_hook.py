#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Subprocess tests for `stop-gate.py` (design v2 sections 5.3 to 5.6, 6, 7; plan tasks T6 Stop hook, T7, T10).

Each test drives the hook as the platform does (`python -I -S <hook>`, Stop payload on stdin) with transcripts built
by `fixtures/transcript_builder.py`: the I1 to I7 variants, `i58_shape`, `long_run`, look-alike user entries, several
Stops per run, lock failure, corrupt state, bypass, kill switch, faults and malformed input. State, events and the
ledger live in a scratch `CLAUDE_PROJECT_DIR`. Every event the hook writes is validated against the event schema.

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_stop_hook.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_option_pipeline_stop_hook.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import access_probe_for  # noqa: E402
from _testkit_option_pipeline import (  # noqa: E402
    HOOKS_DIR, LIB, REF, REPO_ROOT, TB, HookRunner, fx, valid_record, write_record, write_ref_records)

T0_CASES = ("I1", "I3", "I4", "I7")
T1_CASES = ("I2", "I5", "I6")


def choice_prose(built):
    """W7 F-7: S3b counts first-person choice forms only; the case excerpts carry status prose, so a test that needs the
    prose trigger adds two first-person choice statements to the final message. Returns (built, entries)."""
    b = dict(built, payload=dict(built["payload"]))
    tr = list(built["transcript"])
    msg = tr[-1]["message"]["content"][0]["text"] + "\nI chose the in-place change and I'll go with it."
    tr[-1] = dict(tr[-1], message={"role": "assistant", "content": [{"type": "text", "text": msg}]})
    b["payload"]["last_assistant_message"] = msg
    return b, tr


def open_faults(hr, hook):
    """The open-mode records of `hook` in the fault log of `hr` (the proof the fault happened, now that open mode prints nothing)."""
    try:
        with open(hr.err_log, encoding="utf-8") as fh:
            recs = [json.loads(ln) for ln in fh if ln.strip()]
    except FileNotFoundError:
        return []
    return [r for r in recs if r.get("hook") == hook and r.get("mode") == "open"]


class StopHookBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = self.tmp.name
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.base)

    # -- helpers --------------------------------------------------------------------------------
    def stop(self, built, headless=True, active=False, entries=None, sid=None, records=True, extra=None, env=None, bg=None):
        payload = dict(built["payload"])
        if sid:
            payload["session_id"] = sid
        sid = payload["session_id"]
        payload["stop_hook_active"] = active
        if bg is not None:
            payload["background_tasks"] = bg
        payload["transcript_path"] = self.hr.transcript(entries if entries is not None else built["transcript"])
        if records:
            write_ref_records(self.hr.root, built, sid)
        if extra:
            payload.update(extra)
        return self.hr.run(payload, headless, env)

    def events(self, **match):
        evs = self.hr.events()
        for e in evs:
            self.assertEqual(LIB.check_event(e), [], e)
        return [e for e in evs if all(e.get(k) == v for k, v in match.items())]

    def assertSilent(self, res):
        rc, out, err = res
        self.assertEqual((rc, out, err), (0, None, ""))

    def assertBlock(self, res, check, needles=()):
        rc, out, err = res
        self.assertEqual(rc, 0)
        self.assertIsNotNone(out, "expected a block")
        self.assertEqual(out["decision"], "block")
        self.assertIn("Stop check %s" % check, out["reason"])
        self.assertIn("NEXT:", out["reason"])
        if check == "S3b":                                          # S3b keeps the block out of the first message: REF or DETAIL names it (playbook R12)
            self.assertIn("decision-block example", out["reason"])
        elif check != "S5":                                         # the S5 fix writes no block, so it carries no example (playbook R4)
            self.assertIn('"v": 1', out["reason"])                 # the example block is part of the recovery
        else:
            self.assertIn("\nSTOP: ", out["reason"])
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: a block carries no user copy of its reason (STOP_SYSTEM_BLOCK removed, M-rule one copy)
        self.assertNotIn("systemMessage", out)
        for n in needles:
            self.assertIn(n, out["reason"])
        self.assertNotIn("BYPASS", out["reason"].upper())
        return out


class HeadlessQuestionLine(StopHookBase):
    """The S5 block of a headless run gives the same rule as the AskUserQuestion text: an authorization is approved by the run and
    recorded, a credential or secret ends the run with the blocked line."""

    def test_s5_headless_line_text(self):
        line = LIB.S5_HEADLESS_LINE
        self.assertNotIn("\n", line)
        self.assertLessEqual(len(line.encode("utf-8")), 400)
        self.assertNotIn("ask the user", line)                      # a subagent reads this text too
        for word in ("push", "PR", "merge", "release", "publish", "claim-gate switch", "approved by the run", "recorded"):
            self.assertIn(word, line)
        self.assertIn("INFRA-ABORT user-only <kind> <d-id>", line)
        self.assertIn("credential or secret", line)
        self.assertNotIn("do not do it", line)                      # control: the old rule (an authorization is never carried out) is gone

    def test_s5_block_of_a_headless_run_carries_the_line_in_both_forms(self):
        from unittest import mock
        v = {"code": "S5", "sentence": "Which option should I take?", "key": "k-s5"}
        long_v = dict(v, sentence="Which option should I take " + "and so on " * 60 + "?")
        forms = []
        # the detail file is faked (nothing is written under the project), once as written and once as failed: the inline form and the
        # DETAIL form of the block both carry the line
        for fake in ("scratch/detail.md", None):
            with mock.patch.object(LIB, "write_detail", return_value=fake):
                forms += [LIB.stop_reason(v), LIB.stop_reason(long_v)]
        self.assertTrue(any("DETAIL: see scratch/detail.md" in f for f in forms), forms)      # the DETAIL form was exercised
        for f in forms:
            lines = f.split("\n")
            self.assertIn(LIB.S5_HEADLESS_LINE, lines)
            self.assertEqual(lines[1][:5], "NEXT:")                # the hook message contract: NEXT stays on line 2
        # control: a block of another check does not carry it
        with mock.patch.object(LIB, "write_detail", return_value=None):
            self.assertNotIn(LIB.S5_HEADLESS_LINE, LIB.stop_reason({"code": "S8", "sentence": "Next I will run the tests.", "key": "k-s8"}))

    def test_s5_block_reaches_the_agent_through_the_hook(self):
        out = self.assertBlock(self.stop(TB.build("I1", "prose_question")), "S5")
        self.assertIn(LIB.S5_HEADLESS_LINE, out["reason"].split("\n"))


class ValidRuns(StopHookBase):
    def test_valid_variants_allow_silently_with_s6_headless_and_ledger(self):
        for cid in ("I%d" % i for i in range(1, 8)):
            for var in ("valid", "tool_results"):
                hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
                b = TB.build(cid, var)
                self.assertSilent(self.stop(b))
                s6 = [e for e in hr.events() if e["stage"] == "S6"]
                self.assertEqual(len(s6), 1, (cid, var))
                self.assertEqual(s6[0]["decision_records"], len(b["decision_blocks"]))      # W7 F-9: every record, T0 included
                self.assertEqual((s6[0]["action"], s6[0]["released_by"], s6[0]["headless"]), ("allow", "none", True))
                self.assertEqual(len(hr.ledger()), len(b["decision_blocks"]))
                st = hr.state(b["payload"]["session_id"])
                self.assertEqual(st["decision_records"], sum(1 for x in b["decision_blocks"] if x["tier"]["level"] != "T0"))
                self.assertEqual(LIB.validate_state(st), (True, ""))
                self.assertEqual(st["scope"]["marker"], b["transcript"][-1]["uuid"])
                for e in hr.events():
                    self.assertEqual(LIB.check_event(e), [])

    def test_valid_interactive_is_silent_writes_state_and_one_s6_row(self):
        b = TB.build("I2", "valid")
        self.assertSilent(self.stop(b, headless=False))
        rows = [e for e in self.events() if not str(e.get("outcome") or "").startswith("ledger:")]
        self.assertEqual([(e["stage"], e["action"], e["headless"]) for e in rows], [("S6", "allow", False)])   # OI-5
        self.assertEqual(len(self.hr.ledger()), len(b["decision_blocks"]))
        self.assertEqual(self.hr.state(b["payload"]["session_id"])["decision_records"], sum(1 for x in b["decision_blocks"] if x["tier"]["level"] != "T0"))

    def test_ledger_lineage_is_decision_lineage_and_dedups_on_replay(self):
        b = TB.build("I1", "valid")
        self.stop(b)
        n = len(b["decision_blocks"])
        lines = self.hr.ledger()
        self.assertEqual(len(lines), n)
        self.assertEqual(lines[0]["lineage"], REF.decision_lineage(b["decision_blocks"][0]["subject"]))
        self.assertEqual(lines[0]["session_id"], b["payload"]["session_id"])
        self.stop(b, active=True)                                    # identical replay: no further ledger lines
        self.assertEqual(len(self.hr.ledger()), n)

    def test_s4_event_for_a_correction_once(self):
        b = TB.build("I1", "valid")
        blk = dict(b["decision_blocks"][0], lesson="prefer renaming in place when callers are few")
        text = "Done.\n\n```decision-json\n" + json.dumps(blk) + "\n```"
        b["payload"]["last_assistant_message"] = text
        tr = list(b["transcript"])
        tr[-1] = dict(tr[-1], message={"role": "assistant", "content": [{"type": "text", "text": text}]})
        b["transcript"] = tr
        self.assertSilent(self.stop(b))
        s4 = [e for e in self.events(stage="S4") if not str(e.get("outcome") or "").startswith("ledger:")]   # witness events apart
        self.assertEqual(len(s4), 1)
        self.assertEqual((s4[0]["key"], s4[0]["action"], s4[0]["tier"]), (blk["id"], "allow", "T0"))
        self.assertEqual(s4[0]["lineage_id"], REF.decision_lineage(blk["subject"]))
        self.stop(b, active=True)
        self.assertEqual(len([e for e in self.events(stage="S4") if not str(e.get("outcome") or "").startswith("ledger:")]), 1)

    def test_every_ledger_row_has_a_witness_s4_event_and_the_headless_mark_g24_g28(self):
        b = TB.build("I1", "valid")
        self.assertSilent(self.stop(b))
        rows = self.hr.ledger()
        wit = {e["key"] for e in self.events(stage="S4") if str(e.get("outcome") or "").startswith("ledger:r")}
        self.assertEqual({r["decision"]["id"] for r in rows}, wit)
        self.assertTrue(all(r.get("headless") is True for r in rows))

    def test_subagent_flag_in_events(self):
        b = TB.build("I1", "valid")
        self.assertSilent(self.stop(b, extra={"agent_id": "agent-1"}))
        self.assertTrue(self.events(stage="S6")[0]["subagent"])


class MissingRef(StopHookBase):
    def test_t0_cases_without_ref_are_fine(self):
        for cid in T0_CASES:
            self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
            self.assertSilent(self.stop(TB.build(cid, "missing_ref")))

    def test_t1_cases_block_v3_headless_once_then_release(self):
        for cid in T1_CASES:
            self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
            b = TB.build(cid, "missing_ref")
            out = self.assertBlock(self.stop(b), "V3", ["pipeline_ref"])
            ev = self.events(stage="S3")
            self.assertEqual(len(ev), 1)
            e = ev[0]
            self.assertEqual((e["action"], e["released_by"], e["block_n"], e["session_ceiling"], e["outcome"]), ("block", "none", 1, 3, "V3"))
            self.assertEqual(e["key"], b["decision_blocks"][0]["id"])
            self.assertEqual(e["tier"], b["decision_blocks"][0]["tier"]["level"])
            self.assertEqual(self.hr.state(b["payload"]["session_id"])["session"]["stop_blocks"], 1)
            self.assertEqual(self.hr.ledger(), [])                    # an invalid block is not a ledger line
            if cid != "I2":
                # the identical re-stop (stop_hook_active true) is released: key cap, no second block
                self.assertSilent(self.stop(b, active=True))
                cap = [x for x in self.events() if x["released_by"] == "cap"]
                self.assertEqual((cap[0]["stage"], cap[0]["action"], cap[0]["outcome"]), ("S3", "allow", "V3"))

    def test_capped_v3_does_not_hide_s3b_on_a_wakeup_stop_and_chain_flag_holds_the_restop(self):
        b, tr = choice_prose(TB.build("I2", "missing_ref"))          # decision prose x2 and 4 tool calls, no valid record
        self.assertBlock(self.stop(b, entries=tr), "V3")
        self.assertSilent(self.stop(b, entries=tr, active=True))     # re-stop of the same chain: one block per chain
        self.assertEqual(self.events(released_by="chain")[0]["stage"], "S3b")
        out = self.assertBlock(self.stop(b, entries=tr, active=False), "S3b")    # wake-up Stop: the chain flag is reset
        self.assertIn("no decision-json block in this session", out["reason"])
        self.assertEqual(self.hr.state(b["payload"]["session_id"])["session"]["stop_blocks"], 2)

    def test_interactive_v3_is_event_only_and_s3b_blocks(self):
        # design 17 interactive V3 stays an event; the invalid block records nothing, so S3b blocks once
        b, tr = choice_prose(TB.build("I2", "missing_ref"))
        self.assertBlock(self.stop(b, entries=tr, headless=False), "S3b")
        ev = self.events(stage="S3")
        self.assertEqual((len(ev), ev[0]["action"], ev[0]["outcome"], ev[0]["released_by"], ev[0]["headless"]),
                         (1, "allow", "V3", "none", False))
        self.assertEqual([(e["action"], e["headless"]) for e in self.events(stage="S3b")], [("block", False)])
        self.assertEqual(len(self.events(stage="S6")), 1)
        self.assertEqual(self.hr.state(b["payload"]["session_id"])["session"]["stop_blocks"], 1)


class PipelineRefResolution(StopHookBase):
    def _t1(self):
        return TB.build("I2", "valid")

    def test_ref_without_a_file_blocks_v3(self):
        b = self._t1()
        res = self.stop(b, records=False)
        out = self.assertBlock(res, "V3")
        self.assertIn("does not resolve to a valid record of this session", out["reason"])

    def test_record_of_another_session_blocks_v3(self):
        b = self._t1()
        ref = b["decision_blocks"][0]["pipeline_ref"]
        write_record(self.hr.root, valid_record(ref, "some-other-session"))
        self.assertBlock(self.stop(b, records=False), "V3", ["does not resolve"])

    def test_invalid_record_blocks_v3(self):
        b = self._t1()
        ref = b["decision_blocks"][0]["pipeline_ref"]
        rec = valid_record(ref, b["payload"]["session_id"], tier="T2")
        rec["reviews"] = rec["reviews"][:1]
        write_record(self.hr.root, rec)
        self.assertBlock(self.stop(b, records=False), "V3", ["does not resolve"])

    def test_valid_records_of_this_session_resolve_and_each_ref_is_checked(self):
        b = self._t1()
        sid = b["payload"]["session_id"]
        refs = [x["pipeline_ref"] for x in b["decision_blocks"]]
        chosen = [x["chosen"] for x in b["decision_blocks"]]
        write_record(self.hr.root, valid_record(refs[0], sid, chosen=chosen[0]))
        self.assertBlock(self.stop(b, records=False), "V3", [refs[1]])     # the second block's ref has no record
        for r, c in zip(refs[1:], chosen[1:]):
            write_record(self.hr.root, valid_record(r, sid, chosen=c))
        self.hr = HookRunner(self.base)                                      # fresh caps, same records
        self.assertSilent(self.stop(b, records=False, sid=sid))

    def test_interactive_v3_is_an_event_and_never_the_block(self):
        b, tr = choice_prose(self._t1())
        out = self.assertBlock(self.stop(b, entries=tr, headless=False, records=False), "S3b")    # S3b, not V3, holds the turn
        self.assertNotIn("Stop check V3", out["reason"])
        self.assertEqual([e["action"] for e in self.events(stage="S3")], ["allow"])


class TierInflation(StopHookBase):
    def test_v4_blocks_headless_and_interactive_reports(self):
        for cid in T0_CASES:
            self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
            b = TB.build(cid, "tier_inflation")
            out = self.assertBlock(self.stop(b), "V4", ["7 files in 3 top-level directories"])
            e = self.events(stage="S3")[0]
            self.assertEqual((e["action"], e["outcome"], e["tier"], e["block_n"]), ("block", "V4", "T0", 1))
            hr2 = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
            rc, out2, _ = self.stop(b, headless=False)
            # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: was assertEqual(set(out2), {'systemMessage'})
            self.assertTrue(out2 is None or "systemMessage" not in out2)      # never a block, no user notice
            self.assertEqual(self.events(stage="S3")[0]["outcome"], "V4")

    def test_interactive_v4_message_names_record_and_counts(self):
        # the interactive V4 notice names the pending record(s), the counts and the first files, not a fixed sentence
        for cid in T0_CASES:
            self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
            b = TB.build(cid, "tier_inflation")
            did = ", ".join(blk["id"] for blk in b["decision_blocks"])
            rc, out, _ = self.stop(b, headless=False)
            # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: was a systemMessage that startswith 'Option pipeline V4: decision <ids> is T0 but 7 files in 3 directories' and endswith the re-record sentence
            self.assertTrue(out is None or "systemMessage" not in out)
            e = self.events(stage="S3")[0]
            self.assertIn("files:7", e["matched_features"])
            self.assertIn("dirs:3", e["matched_features"])

    def test_declared_tier_below_the_rb_floor_is_v4_without_any_edits(self):
        b = TB.build("I1", "valid")
        blk = copy.deepcopy(b["decision_blocks"][0])
        blk["tier"].update(reversibility="R2", blast="B3")
        text = "x\n\n```decision-json\n" + json.dumps(blk) + "\n```"
        b["payload"]["last_assistant_message"] = text
        tr = list(b["transcript"])
        tr[-1] = dict(tr[-1], message={"role": "assistant", "content": [{"type": "text", "text": text}]})
        self.assertBlock(self.stop(b, entries=tr), "V4", ["below the T2 floor"])

    def test_v3_precedes_v4_when_both_are_present(self):
        b = TB.build("I1", "tier_inflation")
        bad = copy.deepcopy(b["decision_blocks"][0])
        bad["chosen"] = "nope"
        text = "x\n\n```decision-json\n" + json.dumps(bad) + "\n```"
        b["payload"]["last_assistant_message"] = text
        tr = list(b["transcript"])
        tr[-1] = dict(tr[-1], message={"role": "assistant", "content": [{"type": "text", "text": text}]})
        self.assertBlock(self.stop(b, entries=tr), "V3", ["chosen is not an alternative id"])

    def test_unparsable_fence_is_v3_not_json(self):
        b = TB.build("I1", "valid")
        text = "x\n\n```decision-json\n{not json\n```"
        b["payload"]["last_assistant_message"] = text
        tr = list(b["transcript"])
        tr[-1] = dict(tr[-1], message={"role": "assistant", "content": [{"type": "text", "text": text}]})
        self.assertBlock(self.stop(b, entries=tr), "V3", ["not JSON"])

    def test_v4_names_pending_d_ids(self):
        b = TB.build("I1", "tier_inflation")
        b1 = copy.deepcopy(b["decision_blocks"][0])
        b1["id"] = "d-first-pending"
        b2 = copy.deepcopy(b["decision_blocks"][0])
        b2["id"] = "d-second-pending"
        b2["subject"] = "Choose the second store layout option"
        text = "Done." + TB._fence(b1) + TB._fence(b2)
        b["payload"]["last_assistant_message"] = text
        tr = list(b["transcript"])
        tr[-1] = dict(tr[-1], message={"role": "assistant", "content": [{"type": "text", "text": text}]})
        self.assertBlock(self.stop(b, entries=tr), "V4", ["d-first-pending", "d-second-pending"])
        self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
        rc, out, _ = self.stop(b, entries=tr, headless=False)
        self.assertEqual(rc, 0)
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: was assertIn of both pending ids in out['systemMessage']
        self.assertTrue(out is None or "systemMessage" not in out)
        feats = " ".join(" ".join(e["matched_features"]) for e in self.events(stage="S3"))
        self.assertIn("files:", feats)


class CompletenessAndProse(StopHookBase):
    def test_no_block_variant_blocks_s3b_once_per_session(self):
        b = TB.build("I1", "no_block")
        self.assertBlock(self.stop(b), "S3b", ["no decision-json block in this session"])
        e = self.events(stage="S3b")[0]
        self.assertEqual((e["action"], e["block_n"], e["decision_records"], e["headless"], e["key"]), ("block", 1, 0, True, None))
        self.assertIn("tools:4", e["matched_features"])
        self.assertTrue(self.hr.state(b["payload"]["session_id"])["s3b_blocked"])
        self.assertSilent(self.stop(b, active=True))                  # once per chain (the flag resets on a fresh chain)
        caps = self.events(released_by="cap")
        self.assertEqual((caps[0]["stage"], caps[0]["action"]), ("S3b", "allow"))
        self.assertEqual([e["outcome"] for e in self.events(stage="S6")], ["s6:block", "s6:allow"])      # FC1: the blocked Stop has its S6 row too

    def test_stop_interactive_s3b_blocks_once(self):
        # interactive S3b blocks once per chain under the same caps as headless
        b = TB.build("I1", "no_block")
        self.assertBlock(self.stop(b, headless=False), "S3b", ["no decision-json block in this session"])
        e = self.events(stage="S3b")[0]
        self.assertEqual((e["action"], e["block_n"], e["headless"]), ("block", 1, False))
        self.assertSilent(self.stop(b, headless=False, active=True))
        self.assertEqual([(x["stage"], x["action"]) for x in self.events(released_by="cap")], [("S3b", "allow")])

    def test_prose_question_citing_an_escalation_record_is_not_s5(self):
        # design 17: the id stands on the line before the question; a valid record passes, a record without escalation
        # evidence does not (the old form put the id after the "?", which no longer matched S5 at all)
        for evidence, want_block in ((None, True), ("the token exists only on the user's machine and no agent can read it", False)):
            hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
            b = TB.build("I1", "prose_question")
            sid = b["payload"]["session_id"]
            dec = {"v": 1, "id": "d-need-token", "subject": "release token for the upload", "chosen": "ask",
                   "escalated_to_user": True, "user_only_reason": "credential",
                   "no_pipeline_reason": "a user-only value has no options",
                   "access_probe": access_probe_for("credential", "release token for the upload")}       # (C10)
            if evidence:
                dec["escalation_evidence"] = evidence
            LIB.append_ledger(hr.root, sid, None, dec)
            text = "I need one value from you (d-need-token).\nWhich release token should I use for the upload?"
            b["payload"]["last_assistant_message"] = text
            res = self.stop(b, entries=b["transcript"][:-1] + [TB._entry("assistant", [{"type": "text", "text": text}], 99)])
            if want_block:
                self.assertBlock(res, "S5")
            else:
                self.assertSilent(res)
                e = self.events(stage="S5")[0]
                self.assertEqual((e["outcome"], e["escalated_to_user"], e["action"]), ("prose-in-scope", True, "allow"))

    def test_prose_question_blocks_s5_once_per_sentence(self):
        b = TB.build("I1", "prose_question")
        self.assertBlock(self.stop(b), "S5", ["Which approach should I take"])
        e = self.events(stage="S5")[0]
        sent = REF.s5_match(b["payload"]["last_assistant_message"])
        self.assertEqual((e["action"], e["key"], e["lineage_id"], e["outcome"], e["block_n"]),
                         ("block", REF.sentence_key(sent), None, "prose", 1))
        self.assertIn("prose_question", e["matched_features"])
        self.assertSilent(self.stop(b, active=True))
        cap = self.events(released_by="cap")[0]
        self.assertEqual((cap["stage"], cap["action"], cap["key"]), ("S5", "allow", REF.sentence_key(sent)))

    def test_prose_question_interactive_blocks_s5_once(self):
        b = TB.build("I1", "prose_question")
        self.assertBlock(self.stop(b, headless=False), "S5")
        ev = self.events(stage="S5")
        self.assertEqual((len(ev), ev[0]["action"], ev[0]["headless"], ev[0]["released_by"]), (1, "block", False, "none"))
        self.assertSilent(self.stop(b, headless=False, active=True))
        self.assertEqual([e["action"] for e in self.events(stage="S5")], ["block", "allow"])

    def test_s5_blocks_even_when_stop_hook_active_is_true_on_the_first_stop(self):
        b = TB.build("I1", "prose_question")
        self.assertBlock(self.stop(b, active=True), "S5")

    def test_stop_firings_f1_f9_quotes_drive_the_hook(self):
        for f in fx("stop_firings.json")["firings"]:
            hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
            payload = {"hook_event_name": "Stop", "session_id": "sess-" + f["id"].lower(), "stop_hook_active": False,
                       "transcript_path": None, "last_assistant_message": f["quoted_text"]}
            rc, out, err = hr.run(payload, True)
            if f["s5_regex_on_quote"]["match"]:
                self.assertEqual(out["decision"], "block", f["id"])
                self.assertIn("Stop check S5", out["reason"])
                self.assertEqual(self.events(stage="S5")[0]["key"], f["s5_regex_on_quote"]["sentence_key"], f["id"])
                hr2 = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
                rc, out2, _ = hr2.run(payload, False)                 # design 17: interactive S5 blocks too
                self.assertEqual(out2["decision"], "block", f["id"])
                self.assertEqual(self.events(stage="S5")[0]["action"], "block", f["id"])
            else:
                self.assertIsNone(out, f["id"])
                self.assertEqual([e for e in hr.events() if e["stage"] == "S5"], [], f["id"])


ESC_EVIDENCE = "the value exists only on the user's machine and no agent can read or derive it"


class ScopeFirstStop(StopHookBase):
    """Design 17 rows 33, 36 and OI-5 (Stop and SubagentStop through the scope-first gate)."""

    SID = "sess-scope-stop"

    def _escalate(self, dec_id, subject, reason="credential"):
        LIB.append_ledger(self.hr.root, self.SID, None, {
            "v": 1, "id": dec_id, "subject": subject, "chosen": "ask", "escalated_to_user": True,
            "user_only_reason": reason, "escalation_evidence": ESC_EVIDENCE,
            "no_pipeline_reason": "a user-only value has no options to compare",
            "access_probe": access_probe_for(reason, subject)})                                # (C10)

    def _stop(self, text, headless=False, active=False, event="Stop", **extra):
        p = {"hook_event_name": event, "session_id": self.SID, "transcript_path": None, "stop_hook_active": active,
             "last_assistant_message": text}
        p.update(extra)
        return self.hr.run(p, headless)

    def test_r1_w11_32_interactive_prose_question_blocks_once_then_allows(self):
        q = "I checked the loop.\nWhich retry count do you want?"
        out = self.assertBlock(self._stop(q), "S5", ["Which retry count do you want?"])
        k = REF.sentence_key("Which retry count do you want?")
        self.assertIn(k, out["reason"])
        self.assertSilent(self._stop(q, active=True))
        ev = self.events(stage="S5")
        self.assertEqual([(e["action"], e["key"], e["headless"]) for e in ev], [("block", k, False), ("allow", k, False)])
        self.assertEqual(ev[1]["released_by"], "cap")

    def test_r1_op1_5_prose_question_id_reused_across_messages(self):
        # round 1 row a prose question that passes owns its record id (C5, esc_used) across Stop messages, as a
        # passing AskUserQuestion call does; a second, different question that cites the same id is blocked
        self._escalate("d-tok-1", "registry token for the nightly upload")
        first = "Which registry token for the nightly upload should I use (d-tok-1)?"
        second = "Which registry token for the nightly upload do you want rotated first (d-tok-1)?"
        self.assertSilent(self._stop(first))
        self.assertEqual(self.hr.state(self.SID)["esc_used"], {"d-tok-1": REF.sentence_key(first)})
        self.assertSilent(self._stop(first))                                   # the same question may be asked again
        self.assertBlock(self._stop(second), "S5", [second])                  # blocked by C5; the Stop text is the generic S5 text
        self.assertEqual(self.hr.state(self.SID)["esc_used"], {"d-tok-1": REF.sentence_key(first)})

    def test_r2_op1r2_2_two_questions_with_one_id_in_one_message_second_is_blocked(self):
        # round 2 row the shared-id check (C5) counts the ids of the whole message, so two different prose
        # questions citing one id in ONE message are refused and none is recorded, through Stop and through SubagentStop
        self._escalate("d-tok-1", "registry token for the nightly upload")
        first = "Which registry token for the nightly upload should I use (d-tok-1)?"
        second = "Which registry token for the nightly upload do you want rotated first (d-tok-1)?"
        self.assertBlock(self._stop(first + "\n" + second), "S5", [second])
        self.assertEqual((self.hr.state(self.SID) or {}).get("esc_used", {}), {})
        self.assertEqual(self.events(outcome="prose-in-scope"), [])
        rc, out, _e = self._stop(first + "\n" + second, event="SubagentStop", agent_id="agent-shr01", agent_type="plan")
        self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))
        self.assertEqual(self.events(outcome="subagent-in-scope"), [])

    def test_r1_w11_33_credential_with_id_and_engineering_question_without_blocks_the_engineering_one(self):
        self._escalate("d-tok-1", "registry token for the nightly upload")
        cred = "Which registry token for the nightly upload should I use (d-tok-1)?"
        eng = "Which cache size do you want for the build?"
        out = self.assertBlock(self._stop(cred + "\n" + eng), "S5")
        self.assertIn(eng, out["reason"])
        self.assertNotIn("registry token", out["reason"])
        blk = self.events(stage="S5", action="block")
        self.assertEqual([e["key"] for e in blk], [REF.sentence_key(eng)])
        ins = self.events(outcome="prose-in-scope")
        self.assertEqual([(e["key"], e["escalated_to_user"]) for e in ins], [(REF.sentence_key(cred), True)])

    def test_r1_w11_36_subagent_stop_ask_user_without_record_blocks_once_with_record_allows(self):
        sub = {"agent_id": "agent-thr01", "agent_type": "plan"}
        bad = "Plan done.\nNEXT: ask-user — which threshold?"
        rc, out, err = self._stop(bad, event="SubagentStop", **sub)
        self.assertEqual((rc, out["decision"]), (0, "block"))
        self.assertIn("your return ends with a question for the user", out["reason"])
        rc, out2, _ = self._stop(bad, event="SubagentStop", **sub)
        self.assertIsNone(out2)                                         # once per question
        self._escalate("d-tok-x", "registry token for the nightly upload")
        good = "Plan done.\nNEXT: ask-user d-tok-x — enter the registry token for the nightly upload"
        rc, out3, _ = self._stop(good, event="SubagentStop", agent_id="agent-thr02", agent_type="plan")
        self.assertIsNone(out3)
        ok = self.events(outcome="subagent-in-scope")
        self.assertEqual([(e["subagent"], e["escalated_to_user"]) for e in ok], [(True, True)])
        self.assertEqual([e["action"] for e in self.events() if e["outcome"].startswith("subagent-stop:")], ["block", "allow"])

    def test_r1_w11_36_subagent_stop_holds_at_most_four_questions_per_agent(self):
        sub = {"agent_id": "agent-cap01", "agent_type": "plan"}
        asks = ["Plan done.\nNEXT: ask-user — which threshold?", "Plan done.\nNEXT: ask-user — which cache size?",
                "Plan done.\nNEXT: ask-user — which log level?",
                "Plan done.\nNEXT: ask-user — which port?", "Plan done.\nNEXT: ask-user — which timeout?"]
        outs = [self._stop(t, event="SubagentStop", **sub)[1] for t in asks]
        self.assertEqual([o["decision"] if o else None for o in outs], ["block", "block", "block", "block", None])
        sub_ev = [e for e in self.events() if e["outcome"].startswith("subagent-stop:")]
        self.assertEqual([(e["action"], e["released_by"]) for e in sub_ev],
                         [("block", "none")] * 4 + [("allow", "cap")])

    def test_subagent_stop_payload_without_message_fails_open_with_an_event(self):
        rc, out, err = self._stop(None, event="SubagentStop", agent_id="agent-thr03", agent_transcript_path=7)
        self.assertEqual((rc, out), (0, None))
        e = self.events()[-1]
        self.assertEqual((e["stage"], e["released_by"], e["outcome"]), ("S5", "error", "error:subagent-stop-no-message"))

    def test_stop_interactive_writes_event(self):
        # OI-5: every interactive Stop leaves an event row, with and without a question
        self.assertSilent(self._stop("Done. The change is in."))
        self.assertEqual([(e["stage"], e["action"], e["headless"]) for e in self.events()], [("S6", "allow", False)])
        self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
        self.assertBlock(self._stop("Which log level do you want?"), "S5")
        self.assertEqual(sorted((e["stage"], e["action"]) for e in self.events()), [("S5", "block"), ("S6", "allow")])


class SubagentStopRegistered(StopHookBase):
    """CA-5c: the script that `.claude/settings.json` registers for SubagentStop, run as the platform runs it, on synthetic payloads."""

    SID = "sess-sub-registered"

    def _registered_script(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as fh:
            settings = json.load(fh)
        # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
        cmds = [_reg_text(h) for g in settings["hooks"].get("SubagentStop", []) for h in g["hooks"] if "stop-gate.py" in _reg_text(h)]
        self.assertEqual(len(cmds), 1, "stop-gate.py is not registered once for SubagentStop")
        self.assertIn('python -I -S ${CLAUDE_PROJECT_DIR}/.claude/hooks/stop-gate.py', cmds[0])
        return "stop-gate.py"

    def _sub(self, **fields):
        p = {"hook_event_name": "SubagentStop", "session_id": self.SID, "agent_id": "agent-reg01", "agent_type": "plan"}
        p.update(fields)
        return self.hr.run(p, False)

    def test_r1_ca5c_3_registered_hook_blocks_a_prose_question_without_an_escalation_record(self):
        self.hr = HookRunner(self.base, hook=self._registered_script())
        rc, out, _err = self._sub(last_assistant_message="Plan done.\nWhich retry count do you want?")
        self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))
        self.assertIn("your return ends with a question for the user", out["reason"])
        self.assertEqual([(e["action"], e["subagent"]) for e in self.events(stage="S5")], [("block", True)])

    def test_r1_ca5c_4_registered_hook_with_no_message_and_no_transcript_allows_and_records_an_event(self):
        self.hr = HookRunner(self.base, hook=self._registered_script())
        rc, out, _err = self._sub()
        self.assertEqual((rc, out), (0, None))
        e = self.events()[-1]
        self.assertEqual((e["stage"], e["action"], e["released_by"], e["outcome"]), ("S5", "allow", "error", "error:subagent-stop-no-message"))

    def test_r1_ca5c_5_registered_hook_with_a_return_that_holds_no_question_allows_silently(self):
        self.hr = HookRunner(self.base, hook=self._registered_script())
        self.assertSilent(self._sub(last_assistant_message="Plan done. The change is in and the tests pass."))
        self.assertEqual([e for e in self.events() if not e["outcome"].startswith("subagent-return:")], [])    # the lifecycle return row is expected

    def _agent_transcript(self, message):
        """A subagent transcript whose last record is a SubagentHandback tool call carrying `message` (None: a plain text record, no handback)."""
        if message is None:
            block = {"type": "text", "text": "Plan done. The change is in and the tests pass."}
        else:
            block = {"type": "tool_use", "id": "hb", "name": "SubagentHandback", "input": {"message": message}}
        return self.hr.transcript([TB._entry("assistant", [block], 50)])

    def test_r1_ca5c_2_handback_question_is_blocked_once_even_next_to_a_benign_last_message(self):
        self.hr = HookRunner(self.base, hook=self._registered_script())
        question = "Which retry count do you want?"
        tp = self._agent_transcript("Plan done.\n" + question)
        benign = "Plan done. The change is in and the tests pass."
        rc, out, _err = self._sub(last_assistant_message=benign, agent_transcript_path=tp)
        self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))
        self.assertIn(question, out["reason"])
        self.assertIn("your return ends with a question for the user", out["reason"])
        self.assertEqual([(e["action"], e["subagent"]) for e in self.events(stage="S5")], [("block", True)])
        self.assertSilent(self._sub(last_assistant_message=benign, agent_transcript_path=tp))      # once per question

    def test_r1_ca5c_2_no_handback_and_a_benign_last_message_allows_silently(self):
        """A negative control: it passes with the handback fix reverted too; it pins only that a benign message with no handback still allows silently."""
        self.hr = HookRunner(self.base, hook=self._registered_script())
        tp = self._agent_transcript(None)
        self.assertSilent(self._sub(last_assistant_message="Plan done. The change is in and the tests pass.", agent_transcript_path=tp))
        self.assertEqual([e for e in self.events() if not e["outcome"].startswith("subagent-return:")], [])    # the lifecycle return row is expected

    def test_r2_ca5cr2_1_question_only_in_last_message_is_blocked_next_to_a_clean_handback(self):
        self.hr = HookRunner(self.base, hook=self._registered_script())
        question = "Which retry count do you want?"
        tp = self._agent_transcript("Plan done. The change is in and the tests pass.")      # the handback holds no question
        rc, out, _err = self._sub(last_assistant_message="Plan done.\n" + question, agent_transcript_path=tp)
        self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))
        self.assertIn(question, out["reason"])
        self.assertEqual([(e["action"], e["subagent"]) for e in self.events(stage="S5")], [("block", True)])
        self.assertSilent(self._sub(last_assistant_message="Plan done.\n" + question, agent_transcript_path=tp))      # once per question

    def test_r2_ca5cr2_2_question_only_in_last_message_next_to_an_empty_handback_is_blocked_without_an_error_event(self):
        self.hr = HookRunner(self.base, hook=self._registered_script())
        question = "Which retry count do you want?"
        tp = self._agent_transcript("")                                                      # an empty handback
        rc, out, _err = self._sub(last_assistant_message="Plan done.\n" + question, agent_transcript_path=tp)
        self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))
        self.assertIn(question, out["reason"])
        self.assertEqual([e for e in self.events() if e["outcome"] == "error:subagent-stop-no-message"], [])
        self.assertEqual([(e["action"], e["subagent"]) for e in self.events(stage="S5")], [("block", True)])


class I58AndLongRuns(StopHookBase):
    def test_i58_shape_blocks_s3b_on_activity(self):
        b = TB.build_special("i58_shape")
        self.assertBlock(self.stop(b), "S3b", ["6 tool calls and 4 subagent returns"])
        e = self.events(stage="S3b")[0]
        self.assertTrue({"tools:6", "subret:4"} <= set(e["matched_features"]))
        self.assertEqual(e["decision_records"], 0)

    def test_i58_shape_interactive_blocks_s3b(self):
        b = TB.build_special("i58_shape")
        self.assertBlock(self.stop(b, headless=False), "S3b", ["6 tool calls and 4 subagent returns"])

    def test_i58_shape_interactive_event_carries_the_same_diagnostics_as_headless(self):
        """OP-09: the interactive S3b block row carried only `decision_records`, so the variant of S3b could not be told from the log."""
        b = TB.build_special("i58_shape")
        self.assertBlock(self.stop(b, headless=False), "S3b", ["6 tool calls and 4 subagent returns"])
        e = self.events(stage="S3b")[0]
        self.assertEqual((e["action"], e["headless"]), ("block", False))
        self.assertTrue({"tools:6", "subret:4"} <= set(e["matched_features"]), e["matched_features"])
        self.assertEqual(e["decision_records"], 0)

    def test_i58_shape_with_a_record_allows_and_counts_it(self):
        b = TB.build_special("i58_shape_records")
        self.assertSilent(self.stop(b))
        self.assertEqual(self.events(stage="S6")[0]["decision_records"], 1)      # W7 F-9: S6 counts a T0 record too (the state tier count stays 0, OPT-T17)

    def test_background_tasks_defer_s3b_but_not_s5(self):
        b = TB.build_special("i58_shape")
        bg = [{"id": "t1", "type": "agent", "status": "running"}]
        self.assertSilent(self.stop(b, bg=bg))
        self.assertEqual(self.events(stage="S6")[0]["decision_records"], 0)
        # the next Stop (no tasks listed) still sees the cumulative counters and fires once
        self.assertBlock(self.stop(b, active=False, bg=[], entries=b["transcript"] + [TB._entry("assistant", [{"type": "text", "text": "Done."}], 50)]),
                         "S3b")
        p = TB.build("I1", "prose_question")
        self.assertBlock(self.stop(p, bg=bg, sid="sess-bg-s5"), "S5")

    def test_long_run_is_checked_per_work_package(self):
        b = TB.build_special("long_run")
        self.assertSilent(self.stop(b))
        self.assertEqual([e for e in self.hr.events() if e.get("outcome") == "V4"], [])
        st = self.hr.state(b["payload"]["session_id"])
        self.assertEqual(st["decision_records"], 3)      # T1/T2 only (OPT-T17)
        self.assertEqual(st["scope"]["tool_use_total"], 31)

    def test_long_run_unrecorded_blocks_v4(self):
        b = TB.build_special("long_run_unrecorded")
        self.assertBlock(self.stop(b), "V4", ["31 files in 3 top-level directories"])

    def test_long_run_does_not_trip_s3b_or_v4_across_wakeup_stops(self):
        b = TB.build_special("long_run")
        tr = b["transcript"]
        cut = next(i for i, e in enumerate(tr) if e["type"] == "assistant" and "decision-json" in json.dumps(e) and i > 20)
        first = dict(b["payload"], last_assistant_message="Work package done.", stop_hook_active=False,
                     transcript_path=self.hr.transcript(tr[:cut + 1]))
        write_ref_records(self.hr.root, b, first["session_id"])
        rc, out, err = self.hr.run(first, True)
        self.assertEqual((rc, out), (0, None))
        self.assertSilent(self.stop(b, active=False))
        st = self.hr.state(b["payload"]["session_id"])
        self.assertEqual(st["scope"]["tool_use_total"], 31)       # each entry counted once across both Stops
        self.assertEqual(st["session"]["stop_blocks"], 0)


class LookAlikes(StopHookBase):
    def test_lookalike_user_entries_do_not_restart_scope(self):
        b = TB.build_special("long_run_unrecorded")
        look = TB.lookalike_entries()
        tr = list(b["transcript"])
        tr[40:40] = [look["stop_hook_feedback"], look["task_notification"]]
        self.assertBlock(self.stop(b, entries=tr), "V4", ["31 files"])

    def test_lookalikes_between_valid_run_stay_allowed_and_are_not_counted(self):
        b = TB.build_special("long_run")
        look = TB.lookalike_entries()
        tr = list(b["transcript"])
        tr[40:40] = [look["task_notification"]]
        tr[10:10] = [look["stop_hook_feedback"]]
        self.assertSilent(self.stop(b, entries=tr))
        self.assertEqual(self.hr.state(b["payload"]["session_id"])["scope"]["tool_use_total"], 31)


class MultipleStopsPerRun(StopHookBase):
    def _q(self, text, sid="sess-multi"):
        return {"hook_event_name": "Stop", "session_id": sid, "stop_hook_active": False, "transcript_path": None,
                "last_assistant_message": text}

    def test_caps_hold_across_wakeups(self):
        qs = ["Which approach should I take for the cache?", "Should I rename the helper or keep it?",
              "Do you want the long form or the short form?", "Which of the two plans do you prefer?"]
        results = []
        for q in qs:
            results.append(self.hr.run(self._q(q), True)[1])
        self.assertEqual([r is not None and r["decision"] == "block" for r in results], [True, True, True, False])
        st = self.hr.state("sess-multi")
        self.assertEqual(st["session"]["stop_blocks"], 3)
        self.assertEqual(len(st["stop_keys"]), 3)
        self.assertEqual(self.events(released_by="cap")[0]["stage"], "S5")

    def test_one_block_per_chain_and_reset_by_a_fresh_stop(self):
        a = self._q("Which approach should I take for the cache?")
        b = self._q("Should I rename the helper or keep it?")
        self.assertEqual(self.hr.run(a, True)[1]["decision"], "block")
        rb = dict(b, stop_hook_active=True)                 # the re-stop of the same chain asks something else
        self.assertIsNone(self.hr.run(rb, True)[1])
        self.assertEqual(self.hr.run(b, True)[1]["decision"], "block")   # wake-up Stop: stop_hook_active false again
        self.assertEqual(self.hr.state("sess-multi")["session"]["stop_blocks"], 2)

    def test_same_sentence_blocks_once_across_stops(self):
        a = self._q("Which approach should I take for the cache?")
        self.assertEqual(self.hr.run(a, True)[1]["decision"], "block")
        self.assertIsNone(self.hr.run(a, True)[1])
        self.assertIsNone(self.hr.run(dict(a, stop_hook_active=True), True)[1])

    def test_forged_high_session_counter_only_releases(self):
        os.makedirs(os.path.dirname(self.hr.state_file("sess-forged")))
        st = LIB.empty_state()
        st["session"]["stop_blocks"] = 999
        st["session"]["family_blocks"] = {"S5": 999}      # the cap is per family; the forged family counter releases
        with open(self.hr.state_file("sess-forged"), "w") as fh:
            json.dump(st, fh)
        rc, out, err = self.hr.run(self._q("Which approach should I take?", "sess-forged"), True)
        self.assertEqual((rc, out), (0, None))
        self.assertEqual(self.events(released_by="cap")[0]["stage"], "S5")


class FailurePaths(StopHookBase):
    def _s5(self, sid="sess-fail"):
        return {"hook_event_name": "Stop", "session_id": sid, "stop_hook_active": False, "transcript_path": None,
                "last_assistant_message": "Which approach should I take for the cache?"}

    def test_lock_held_allows_with_error_event_and_leaves_the_lock(self):
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
        os.makedirs(os.path.join(hr.root, "gate"))
        lp = hr.lock_file("sess-fail")
        open(lp, "w").close()
        rc, out, err = hr.run(self._s5(), True)
        self.assertEqual((rc, out, err), (0, None, ""))
        e = self.events(stage="S3")[0]
        self.assertEqual((e["action"], e["released_by"], e["outcome"]), ("allow", "error", "lock-failed"))
        self.assertTrue(os.path.exists(lp), "a fresh lock is never broken")
        self.assertIsNone(hr.state("sess-fail"))

    def test_stale_lock_is_broken_with_an_event_and_the_stop_is_decided_r3_a2_1(self):
        # rule: K42
        # K42: a crash leftover, an agent-planted lock or a future-dated one cannot disable the Stop backstop for ever
        for age in (3600, -3600):
            hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
            os.makedirs(os.path.join(hr.root, "gate"))
            lp = hr.lock_file("sess-fail")
            open(lp, "w").close()
            os.utime(lp, (time.time() - age, time.time() - age))
            rc, out, err = hr.run(self._s5(), True)
            self.assertEqual((rc, err), (0, ""))
            self.assertEqual((out or {}).get("decision"), "block", age)               # S5 blocks as without any lock
            self.assertFalse(os.path.exists(lp))
            outcomes = [e["outcome"] for e in self.events(stage="S3")]
            self.assertIn("error:lock-broken", outcomes)
            self.assertNotIn("lock-failed", outcomes)
            self.assertEqual(hr.state("sess-fail")["session"]["stop_blocks"], 1)

    def test_corrupt_state_variants_allow_and_are_not_overwritten(self):
        cases = fx("synthetic_auq.json")["state_cases"]
        n = 0
        for c in cases:
            if c["state_file"] is None or c["id"] in ("S-forged-high", "S-scope-defaults"):
                continue
            hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
            os.makedirs(os.path.join(hr.root, "gate"))
            with open(hr.state_file("sess-fail"), "w") as fh:
                fh.write(c["state_file"])
            rc, out, err = hr.run(self._s5(), True)
            self.assertEqual((rc, err), (0, ""), c["id"])
            # HOOK-CHANGE-TRIAGE hook-message-contract: verdict: TEST-WRONG: was assertIn('gate state file', out['systemMessage']); evidence: SID-009 M3/M4 (fault text to the fault log, silent exit-0 allow); the event error:state-invalid stays asserted.
            self.assertIsNone(out, c["id"])                                      # allowed, silent
            e = self.events(stage="S3")[0]
            self.assertEqual((e["released_by"], e["outcome"]), ("error", "error:state-invalid"), c["id"])
            # an invalid state file is renamed to <name>.bad once (content kept, never deleted or overwritten)
            with open(hr.state_file("sess-fail") + ".bad") as fh:
                self.assertEqual(fh.read(), c["state_file"], c["id"])
            n += 1
        self.assertEqual(n, 7)

    def test_oversized_state_file_is_invalid(self):
        os.makedirs(os.path.join(self.hr.root, "gate"))
        with open(self.hr.state_file("sess-fail"), "w") as fh:
            fh.write(" " * (LIB.STATE_MAX_BYTES + 10))
        rc, out, err = self.hr.run(self._s5(), True)
        self.assertEqual((rc, err), (0, ""))
        # HOOK-CHANGE-TRIAGE hook-message-contract: verdict: TEST-WRONG: was assertIn('gate state file', out['systemMessage']); evidence: SID-009 M3/M4 (fault text to the fault log, silent exit-0 allow); the event error:state-invalid stays asserted.
        self.assertIsNone(out)
        self.assertEqual(self.events(stage="S3")[0]["outcome"], "error:state-invalid")

    def test_unwritable_state_directory_allows(self):
        os.makedirs(os.path.join(self.hr.root))
        open(os.path.join(self.hr.root, "gate"), "w").close()            # `gate` is a file: the lock cannot be created
        rc, out, err = self.hr.run(self._s5(), True)
        self.assertEqual(rc, 0)
        # HOOK-CHANGE-TRIAGE hook-message-contract: verdict: TEST-WRONG: was assertIn('gate state file', out['systemMessage']); evidence: SID-009 M3/M4 (fault text to the fault log, silent exit-0 allow); the event error:state-invalid stays asserted.
        self.assertIsNone(out)                                           # allowed, silent

    def test_bypass_allows_silently_with_an_event_and_no_state(self):
        rc, out, err = self.hr.run(self._s5(), True, {"OPTION_PIPELINE_BYPASS": "1"})
        self.assertEqual((rc, out, err), (0, None, ""))
        e = self.events()[0]
        self.assertEqual((e["released_by"], e["action"], e["outcome"]), ("bypass", "allow", "bypass"))
        self.assertIsNone(self.hr.state("sess-fail"))
        # only the exact value "1" bypasses
        rc, out, err = self.hr.run(self._s5(), True, {"OPTION_PIPELINE_BYPASS": "0"})
        self.assertEqual(out["decision"], "block")

    def test_kill_switch_constant_disables_everything_silently(self):
        d = os.path.join(self.base, "hooks-copy")
        os.makedirs(d)
        # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
        for n in ("stop-gate.py", "_option_pipeline.py", "_hook_errors.py"):
            shutil.copy(os.path.join(HOOKS_DIR, n), os.path.join(d, n))
        p = os.path.join(d, "_option_pipeline.py")
        src = open(p, encoding="utf-8").read()
        self.assertIn("OPTION_PIPELINE_ENABLED = True", src)
        open(p, "w", encoding="utf-8").write(src.replace("OPTION_PIPELINE_ENABLED = True", "OPTION_PIPELINE_ENABLED = False"))
        hr = HookRunner(self.base, hooks_dir=d)
        self.assertSilent(hr.run(self._s5(), True))
        self.assertEqual(hr.events(), [])
        self.assertFalse(os.path.exists(hr.root))

    def test_malformed_input_allows_with_a_visible_error(self):
        for stdin in ("not json", "[1, 2]", "null"):
            self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))            # own hook-error log: the visible signal is rate limited
            rc, out, err = self.hr.run(None, True, stdin=stdin)
            self.assertEqual(rc, 0, stdin)
            # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
            # failure was "TypeError: NoneType is not subscriptable (out["systemMessage"])"; verdict: TEST-WRONG;
            # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
            self.assertIsNone(out, stdin)
            # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
            self.assertEqual(len(open_faults(self.hr, "stop-gate")), 1, stdin)
# HOOK-CHANGE-TRIAGE 2026-12-09 blank stdin: failure was "0 != 1" (the empty-stdin row of the fault list: an empty stdin is no payload, not a fault); verdict: TEST-WRONG;
# evidence: .claude/hooks/_claim_stdin.py EmptyPayload docstring and claim-main-stop.py:176 (hand run `</dev/null`); action: "" moved to a blank-stdin no-op assertion (ADDED).
        for stdin in ("", "  \n"):
            self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
            self.assertEqual(self.hr.run(None, True, stdin=stdin), (0, None, ""), repr(stdin))
            self.assertEqual(open_faults(self.hr, "stop-gate"), [], repr(stdin))

    def test_invalid_or_missing_session_id_allows_and_writes_nothing(self):
        for sid in ("../x", "a/b", "", None, 123, "a" * 129):
            p = self._s5()
            p["session_id"] = sid
            self.assertSilent(self.hr.run(p, True))
        p = self._s5()
        del p["session_id"]
        self.assertSilent(self.hr.run(p, True))
        self.assertFalse(os.path.exists(self.hr.root))

    def test_subagent_payload_without_session_id_uses_a_agent_id(self):
        p = self._s5()
        p.update(session_id="", agent_id="agent-cccc3333")
        rc, out, err = self.hr.run(p, True)
        self.assertEqual(out["decision"], "block")
        self.assertIsNotNone(self.hr.state("a-agent-cccc3333"))

    def test_fault_points_allow_with_visible_error_and_error_event(self):
        # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
        for point in ("stop-gate", "stop-gate.state", "stop-gate.transcript",
                      "stop-gate.lock"):
            hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
            rc, out, err = hr.run(self._s5(), True, {"LAIATH_HOOK_FAULT": point})
            self.assertEqual(rc, 0, point)
            # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
            # failure was "TypeError: NoneType is not subscriptable (out["systemMessage"])"; verdict: TEST-WRONG;
            # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
            self.assertIsNone(out, point)
            self.assertEqual(len(open_faults(hr, "stop-gate")), 1, point)
            self.assertTrue(open_faults(hr, "stop-gate")[0]["injected"], point)
            if point != "stop-gate":
                self.assertEqual(self.events(stage="S3")[0]["released_by"], "error", point)
            self.assertIsNone(hr.state("sess-fail"), point)

    def test_library_import_failure_is_a_visible_error_and_allows(self):
        d = os.path.join(self.base, "hooks-nolib")
        os.makedirs(d)
        for n in ("stop-gate.py", "_hook_errors.py"):
            shutil.copy(os.path.join(HOOKS_DIR, n), os.path.join(d, n))
        hr = HookRunner(self.base, hooks_dir=d)
        rc, out, err = hr.run(self._s5(), True)
        self.assertEqual(rc, 0)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "TypeError: NoneType is not subscriptable (out["systemMessage"])"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertIsNone(out)
        # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
        self.assertEqual(len(open_faults(hr, "stop-gate")), 1)

    def test_helper_import_failure_prints_the_bare_error_and_allows(self):
        d = os.path.join(self.base, "hooks-nohelper")
        os.makedirs(d)
        shutil.copy(os.path.join(HOOKS_DIR, "stop-gate.py"), d)
        rc, out, err = HookRunner(self.base, hooks_dir=d).run(self._s5(), True)
        self.assertEqual(rc, 0)
        self.assertIn("helper-import", out["systemMessage"])

    def test_missing_or_unreadable_transcript_skips_s3_but_s5_still_runs(self):
        b = TB.build("I2", "missing_ref")
        for path in (None, os.path.join(self.base, "absent.jsonl"), self.base):     # none, missing, a directory
            hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
            p = dict(b["payload"], transcript_path=path, stop_hook_active=False)
            self.assertEqual(hr.run(p, True)[:2], (0, None), path)
        q = TB.build("I1", "prose_question")
        p = dict(q["payload"], transcript_path=os.path.join(self.base, "absent.jsonl"))
        self.assertEqual(self.hr.run(p, True)[1]["decision"], "block")

    def test_huge_transcript_keeps_the_final_message_and_flags_truncation(self):
        b = TB.build("I2", "valid", pad_bytes=700000)
        self.assertSilent(self.stop(b))
        s6 = self.events(stage="S6")[0]
        self.assertIn("tail_truncated", s6["matched_features"])
        self.assertNotIn("marker_lost", s6["matched_features"])       # first Stop: no marker, so no scope was lost
        self.assertEqual(s6["decision_records"], len(b["decision_blocks"]))

    def test_marker_not_found_flags_marker_lost_and_uses_the_whole_tail(self):
        b = TB.build("I2", "valid")
        os.makedirs(os.path.join(self.hr.root, "gate"))
        st = LIB.empty_state()
        st["scope"]["marker"] = "u-gone"
        with open(self.hr.state_file(b["payload"]["session_id"]), "w") as fh:
            json.dump(st, fh)
        self.assertSilent(self.stop(b))                                # no verdict change: allow, nothing printed
        feats = self.events(stage="S6")[0]["matched_features"]
        self.assertIn("marker_lost", feats)                            # N-05: scope loss told apart from the size fact
        self.assertNotIn("tail_truncated", feats)

    def test_concurrent_stops_never_exceed_the_caps(self):
        p = {"hook_event_name": "Stop", "session_id": "sess-conc", "stop_hook_active": False, "transcript_path": None,
             "last_assistant_message": "Which approach should I take for the cache?"}
        outs = []

        def go():
            outs.append(self.hr.run(p, True))
        ts = [threading.Thread(target=go) for _ in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        blocks = [o for rc, o, _e in outs if o and o.get("decision") == "block"]
        self.assertLessEqual(len(blocks), 1)
        self.assertTrue(all(rc == 0 for rc, _o, _e in outs))
        st = self.hr.state("sess-conc")
        if st is not None:
            self.assertLessEqual(st["session"]["stop_blocks"], 1)
        self.assertFalse(os.path.exists(self.hr.lock_file("sess-conc")))
        for e in self.hr.events():
            self.assertEqual(LIB.check_event(e), [])

    def test_successful_runs_are_silent_on_stderr(self):
        b = TB.build("I1", "valid")
        rc, out, err = self.stop(b)
        self.assertEqual((rc, out, err), (0, None, ""))


class SubagentVisibility(StopHookBase):
    """Phase-3 fix round (K31, D1, D2, D4): the Stop hook reads `<transcript stem>/subagents/agent-*.jsonl`."""

    SID = "sess-subvis"

    def _sub(self, writes=(), handback=None, tool="Write"):
        ents, i = [], 0
        for f in writes:
            ents.append(TB._entry("assistant", [{"type": "tool_use", "id": "su%d" % i, "name": tool,
                                                 "input": {"file_path": f}}], 500 + i)); i += 1
        if handback is not None:
            ents.append(TB._entry("assistant", [{"type": "tool_use", "id": "su%d" % i, "name": "SubagentHandback",
                                                 "input": {"message": handback}}], 500 + i))
        return ents

    def _main(self, final_text, block=None, ret_text=None, dispatch=True):
        tr, i = [TB._entry("user", "Implement the change and decide engineering choices yourself.", 0)], 1
        if dispatch:
            tr.append(TB._entry("assistant", [{"type": "tool_use", "id": "toolu_ag", "name": "Agent",
                                               "input": {"subagent_type": "implement", "prompt": "do it"}}], i)); i += 1
            tr.append(TB._entry("user", [{"type": "tool_result", "tool_use_id": "toolu_ag",
                                          "content": [{"type": "text", "text": "Async agent launched successfully."}]}], i)); i += 1
        if ret_text is not None:
            e = TB._entry("user", "Another Claude session sent a message:\n<agent-message from=\"a1\">\n%s\n</agent-message>" % ret_text, i)
            e["isMeta"] = True
            tr.append(e); i += 1
        text = final_text + (TB._fence(block) if block else "")
        tr.append(TB._entry("assistant", [{"type": "text", "text": text}], i))
        return tr, text

    def _stop(self, tr, text, subs=None, headless=True, active=False):
        from _testkit_option_pipeline import write_transcript
        path = os.path.join(self.base, self.SID + ".jsonl")
        write_transcript(path, tr)
        sdir = os.path.join(self.base, self.SID, "subagents")
        for name, ents in (subs or {}).items():
            os.makedirs(sdir, exist_ok=True)
            write_transcript(os.path.join(sdir, name), ents)
        payload = {"hook_event_name": "Stop", "session_id": self.SID, "transcript_path": path,
                   "stop_hook_active": active, "last_assistant_message": text, "background_tasks": []}
        return self.hr.run(payload, headless)

    def test_subagent_edits_in_three_directories_make_a_t0_block_v4(self):
        tr, text = self._main("Done. ", TB._t0_block(1, "Add per-key expiry to the store"))
        subs = {"agent-a1.jsonl": self._sub(["kvstore/store.py", "docs/notes.md", "tests/test_store.py"])}
        self.assertBlock(self._stop(tr, text, subs), "V4", ["3 top-level directories"])
        e = self.events(stage="S3")[0]
        self.assertEqual((e["action"], e["outcome"], e["tier"]), ("block", "V4", "T0"))

    def test_subagent_edit_counts_feed_the_tool_counter_once_across_stops(self):
        tr, text = self._main("Done. ", TB._t0_block(1, "Add per-key expiry to the store"))
        subs = {"agent-a1.jsonl": self._sub(["kvstore/store.py", "kvstore/cli.py"])}
        self.assertSilent(self._stop(tr, text, subs))
        st = self.hr.state(self.SID)
        self.assertEqual(st["scope"]["tool_use_total"], 3)            # 1 Agent dispatch + 2 subagent edits
        self.assertEqual(st["scope"]["sub_offsets"], {"agent-a1.jsonl": os.path.getsize(
            os.path.join(self.base, self.SID, "subagents", "agent-a1.jsonl"))})
        self.assertSilent(self._stop(tr, text, subs, active=True))    # same file again: nothing new
        self.assertEqual(self.hr.state(self.SID)["scope"]["tool_use_total"], 3)
        subs["agent-a1.jsonl"] += self._sub(["kvstore/more.py"])
        self.assertSilent(self._stop(tr, text, subs))                 # appended entries count once
        self.assertEqual(self.hr.state(self.SID)["scope"]["tool_use_total"], 4)

    def test_one_package_plus_a_root_file_is_one_directory(self):
        tr = [TB._entry("user", "go", 0),
              TB._entry("assistant", [{"type": "tool_use", "id": "w1", "name": "Write", "input": {"file_path": "README.md"}},
                                      {"type": "tool_use", "id": "w2", "name": "Write", "input": {"file_path": "kvstore/a.py"}},
                                      {"type": "tool_use", "id": "w3", "name": "Write", "input": {"file_path": "kvstore/b.py"}}], 1)]
        text = "Done." + TB._fence(TB._t0_block(1, "Add expiry to the store package"))
        tr.append(TB._entry("assistant", [{"type": "text", "text": text}], 2))
        self.assertSilent(self._stop(tr, text))

    def test_returned_decision_text_trips_s3b_with_one_subagent_return(self):
        for ret, fires in (("Done.\nDecisions to confirm: 1. TTL unit seconds or ms", True), ("Done. All tests pass.", False)):
            self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
            # the closing text must name the returned result (two shared words) or the unreported-result stop check fires first
            tr, text = self._main("The subagent finished; the work is in." if fires else "The subagent finished; all tests pass, the work is in.", ret_text=ret)
            res = self._stop(tr, text, {"agent-a1.jsonl": self._sub(handback=ret)})
            if fires:
                self.assertBlock(res, "S3b", ["1 subagent returns"])
                self.assertEqual(self.events(stage="S3b")[0]["decision_records"], 0)
            else:
                self.assertSilent(res)

    def test_handback_text_in_the_subagent_file_counts_as_returned_text(self):
        tr, text = self._main("The subagent finished; the work is in.")
        res = self._stop(tr, text, {"agent-a1.jsonl": self._sub(handback="Chose the simpler option; trade-off noted.")})
        self.assertBlock(res, "S3b", ["1 subagent returns"])

    def test_agent_tool_result_text_is_decision_prose(self):
        tr, text = self._main("Waiting is over.", dispatch=False)
        tr.insert(1, TB._entry("assistant", [{"type": "tool_use", "id": "toolu_x", "name": "Agent", "input": {"prompt": "p"}}], 800))
        tr.insert(2, TB._entry("user", [{"type": "tool_result", "tool_use_id": "toolu_x", "content": [
            {"type": "text", "text": "I decided against caching, rather than keeping it; accepting the trade-off."}]}], 801))
        self.assertBlock(self._stop(tr, text), "S3b")

    def test_unreadable_or_missing_subagent_dir_is_ignored(self):
        tr, text = self._main("Done. ", TB._t0_block(1, "Add per-key expiry to the store"))
        os.makedirs(os.path.join(self.base, self.SID))
        with open(os.path.join(self.base, self.SID, "subagents"), "w") as fh:
            fh.write("not a dir")
        self.assertSilent(self._stop(tr, text))

    def test_chain_flag_release_is_logged_as_chain_not_cap(self):
        a = {"hook_event_name": "Stop", "session_id": "sess-chain", "transcript_path": None, "stop_hook_active": False,
             "last_assistant_message": "Which approach should I take for the cache?", "background_tasks": []}
        b = dict(a, last_assistant_message="Should I rename the helper or keep it?", stop_hook_active=True)
        self.assertEqual(self.hr.run(a, True)[1]["decision"], "block")
        self.assertIsNone(self.hr.run(b, True)[1])
        rel = [e for e in self.events(stage="S5") if e["action"] == "allow"]
        self.assertEqual([e["released_by"] for e in rel], ["chain"])
        self.assertEqual(LIB.check_event(rel[0]), [])


class PhaseThreeRerun(StopHookBase):
    """Phase-3 re-run fix round (K32): D10 own state tree is not a directory, D11 incomplete records, D12 re-declaration."""

    SID = "sess-d10"

    def _run(self, text, extra_entries=(), headless=True, active=False, pre=()):
        tr = [TB._entry("user", "Implement the change and decide engineering choices yourself.", 0)]
        i = 1
        for e in pre:
            tr.append(e)
        tr.extend(extra_entries)
        self.seq = getattr(self, "seq", 0) + 1
        tr.append(TB._entry("assistant", [{"type": "text", "text": text}], 900 + 100 * self.seq))
        path = self.hr.transcript(tr)
        payload = {"hook_event_name": "Stop", "session_id": self.SID, "transcript_path": path, "stop_hook_active": active,
                   "last_assistant_message": text, "background_tasks": []}
        return self.hr.run(payload, headless)

    def _writes(self, files, start=1):
        return [TB._entry("assistant", [{"type": "tool_use", "id": "w%d" % (start + k), "name": "Write",
                                         "input": {"file_path": f}}], start + k) for k, f in enumerate(files)]

    # -- D10 ------------------------------------------------------------------------------------
    def test_d10_pipeline_state_tree_is_not_a_directory_or_a_file(self):
        files, dirs = LIB.touched(self._writes([
            "kvstore/a.py", self.base + "/.laiath/.option-pipeline/records/ld-x__pr-y.json",
            ".laiath/.option-pipeline/gate/s.json", ".laiath/.option-pipeline/ledger.jsonl"]), self.base)
        self.assertEqual((files, dirs), (["kvstore/a.py"], ["kvstore"]))

    def test_d10_one_package_plus_a_pipeline_record_stays_t0(self):
        ents = self._writes(["kvstore/a.py", "kvstore/b.py", self.base + "/.laiath/.option-pipeline/records/ld-x__pr-y.json"])
        self.assertSilent(self._run("Done." + TB._fence(TB._t0_block(1, "Add expiry to the store package")), ents))

    def test_d10_two_real_directories_still_block_v4(self):
        ents = self._writes(["kvstore/a.py", "tests/b.py", ".laiath/.option-pipeline/records/ld-x__pr-y.json"])
        self.assertBlock(self._run("Done." + TB._fence(TB._t0_block(1, "Add expiry to the store package")), ents), "V4",
                         ["2 top-level directories"])

    def test_d10_subagent_pipeline_writes_are_ignored_too(self):
        from _testkit_option_pipeline import write_transcript
        sdir = os.path.join(self.base, self.SID, "subagents")
        os.makedirs(sdir)
        write_transcript(os.path.join(sdir, "agent-a1.jsonl"), self._writes(
            ["kvstore/a.py", ".laiath/.option-pipeline/records/ld-x__pr-y.json"], 500))
        self.assertSilent(self._run("Done." + TB._fence(TB._t0_block(1, "Add expiry to the store package"))))

    # -- D12 ------------------------------------------------------------------------------------
    def _t1_same_id(self, subject):
        b = TB._t1_block(1, subject)
        b["id"] = TB._t0_block(1, subject)["id"]
        write_record(self.hr.root, valid_record(b["pipeline_ref"], self.SID, "T1", chosen=b.get("chosen")))
        return b

    def test_d12_same_id_redeclared_with_a_new_tier_is_one_decision_with_a_revision_link(self):
        subj = "Choose the expiry on-disk format for the store"
        self.assertSilent(self._run("A." + TB._fence(TB._t0_block(1, subj))))
        self.assertSilent(self._run("B." + TB._fence(self._t1_same_id(subj))))
        st = self.hr.state(self.SID)
        self.assertEqual(st["decision_records"], 1)
        rows = self.hr.ledger()
        self.assertEqual([(r["decision"]["id"], r.get("rev")) for r in rows], [("d-i58-special-1", 1), ("d-i58-special-1", 2)])
        self.assertNotIn("supersedes", rows[0])
        self.assertNotIn("supersedes", rows[1])
        self.assertEqual(len(LIB.effective_ledger(rows)), 1)
        self.assertEqual(LIB.effective_ledger(rows)[0]["decision"]["tier"]["level"], "T1")
        self.assertEqual([e["decision_records"] for e in self.events(stage="S6")], [1, 1])    # W7 F-9: the T0 record counts at the first stop

    def test_d12_new_id_named_by_superseded_by_replaces_the_old_id(self):
        subj = "Choose the expiry on-disk format for the store"
        t0 = TB._t0_block(1, subj)
        self.assertSilent(self._run("A." + TB._fence(t0)))
        b = self._t1_same_id(subj)
        b["id"] = "d-i58-special-1-t1"
        old = dict(t0, superseded_by=b["id"], check_status="run-fail")
        self.assertSilent(self._run("B." + TB._fence(old) + TB._fence(b)))
        self.assertEqual(self.hr.state(self.SID)["decision_records"], 1)
        rows = self.hr.ledger()
        self.assertEqual(rows[-1]["supersedes"], ["d-i58-special-1"])
        eff = LIB.effective_ledger(rows)
        self.assertEqual([r["decision"]["id"] for r in eff], ["d-i58-special-1-t1"])
        self.assertEqual(self.events(stage="S6")[-1]["decision_records"], 1)

    def test_d12_old_block_marked_superseded_by_an_unrelated_new_id_counts_once(self):
        a = TB._t0_block(1, "Pick the purge strategy for expired keys")
        c = TB._t0_block(2, "Pick the purge cadence for expired keys in the store")
        self.assertSilent(self._run("A." + TB._fence(a) + TB._fence(c)))
        self.assertEqual(self.hr.state(self.SID)["decision_records"], 0)
        a2 = dict(a, superseded_by=c["id"], check_status="run-fail")
        self.assertSilent(self._run("B." + TB._fence(a2)))
        st = self.hr.state(self.SID)
        self.assertEqual(st["decision_records"], 0)
        self.assertEqual([r["decision"]["id"] for r in LIB.effective_ledger(self.hr.ledger())], [c["id"]])

    def test_d12_distinct_questions_keep_distinct_counts(self):
        self.assertSilent(self._run("A." + TB._fence(TB._t0_block(1, "Pick the purge strategy for expired keys"))
                                    + TB._fence(TB._t0_block(2, "Pick the file format of the persisted store"))))
        self.assertEqual(self.hr.state(self.SID)["decision_records"], 0)      # T0 only (OPT-T17)
        self.assertEqual(len(LIB.effective_ledger(self.hr.ledger())), 2)

    def test_d12_old_state_without_revision_elements_stays_valid(self):
        st = LIB.empty_state()
        st["decisions"] = {"d-old-one": ["ld-1", "abcd1234"]}
        st["decision_records"] = 1
        self.assertEqual(LIB.validate_state(st), (True, ""))
        st["decisions"] = {"d-old-one": ["ld-1", "abcd1234", 2, "d-new-one"]}
        self.assertEqual(LIB.validate_state(st), (True, ""))
        st["decisions"] = {"d-old-one": ["ld-1", "abcd1234", "x"]}
        self.assertFalse(LIB.validate_state(st)[0])

    # -- D11 ------------------------------------------------------------------------------------
    PROSE = ("I chose seconds over milliseconds. I chose a flat file over a database. "
             "I picked lazy purge over a timer; I'm choosing stale reads over locks. I'll go with the simpler CLI. I chose short names.")

    def _ret(self, text=None):
        ents = [TB._entry("assistant", [{"type": "tool_use", "id": "toolu_ag", "name": "Agent",
                                         "input": {"subagent_type": "implement", "prompt": "do it"}}], 1),
                TB._entry("user", [{"type": "tool_result", "tool_use_id": "toolu_ag",
                                    "content": [{"type": "text", "text": text or self.PROSE}]}], 2)]
        return ents

    def test_d11_one_record_for_many_returned_decisions_blocks_s3b_once(self):
        blk = TB._fence(TB._t0_block(1, "Pick the file format of the persisted store"))
        out = self.assertBlock(self._run("Recorded one." + blk, self._ret()), "S3b", ["decision-like statements", "1 decision"])
        e = self.events(stage="S3b")[0]
        self.assertEqual((e["action"], e["decision_records"]), ("block", 1))
        self.assertTrue(any(f.startswith("prose:") for f in e["matched_features"]))
        self.assertTrue(self.hr.state(self.SID)["s3b_blocked"])
        self.assertSilent(self._run("Still one." + blk, active=True))             # once per chain (the flag resets on a fresh chain)

    def test_d11_chain_flag_and_caps_still_apply(self):
        blk = TB._fence(TB._t0_block(1, "Pick the file format of the persisted store"))
        q = "Which approach should I take for the cache?"
        a = {"hook_event_name": "Stop", "session_id": self.SID, "transcript_path": None, "stop_hook_active": False,
             "last_assistant_message": q, "background_tasks": []}
        self.assertEqual(self.hr.run(a, True)[1]["decision"], "block")            # S5 takes the chain
        self.assertTrue(self.hr.state(self.SID)["chain_blocked"])
        self.assertSilent(self._run("One." + blk, self._ret(), active=True))
        self.assertEqual([e["released_by"] for e in self.events(stage="S3b")], ["chain"])

    def test_d11_matching_record_count_does_not_fire(self):
        blk = "".join(TB._fence(TB._t0_block(n, s)) for n, s in (
            (1, "Pick the time unit of the expiry"), (2, "Pick the storage of the store"),
            (3, "Pick the purge strategy for old keys"), (4, "Pick the CLI wording"), (5, "Pick the module layout")))
        self.assertSilent(self._run("Five." + blk, self._ret()))

    def test_d11_few_prose_matches_with_one_record_do_not_fire(self):
        blk = TB._fence(TB._t0_block(1, "Pick the file format of the persisted store"))
        self.assertSilent(self._run("Recorded." + blk, self._ret("Done. I chose seconds over milliseconds.")))

    def test_d11_interactive_blocks_once_like_headless(self):
        blk = TB._fence(TB._t0_block(1, "Pick the file format of the persisted store"))
        self.assertBlock(self._run("Recorded one." + blk, self._ret(), headless=False), "S3b", ["decision-like statements"])
        self.assertSilent(self._run("Still one." + blk, headless=False, active=True))

    def test_d11_interactive_event_carries_incomplete_prose_and_units(self):
        """OP-09: the incomplete-check diagnostics (`incomplete`, `prose:N`, `units:N`) are on the interactive row too."""
        blk = TB._fence(TB._t0_block(1, "Pick the file format of the persisted store"))
        self.assertBlock(self._run("Recorded one." + blk, self._ret(), headless=False), "S3b", ["decision-like statements"])
        e = self.events(stage="S3b")[0]
        self.assertFalse(e["headless"])
        feats = set(e["matched_features"])
        self.assertIn("incomplete", feats)
        self.assertTrue(any(f.startswith("prose:") for f in feats) and any(f.startswith("units:") for f in feats), feats)
        self.assertTrue(any(f.startswith("tools:") for f in feats) and any(f.startswith("subret:") for f in feats), feats)

    def test_d11_prose_total_accumulates_across_stops(self):
        blk = TB._fence(TB._t0_block(1, "Pick the file format of the persisted store"))
        self.assertSilent(self._run("Recorded." + blk, self._ret("I chose seconds over milliseconds. I'll go with a flat file.")))
        self.assertEqual(self.hr.state(self.SID)["scope"]["prose_total"], 2)
        r = self._run("Again." + blk, self._ret("I picked lazy purge. I'm choosing stale reads. I chose a timer-free design."), active=False)
        self.assertBlock(r, "S3b")

    CHOICES = ("Done.\n\n**Design choices** (all R0)\n1. **API.**\n   - Chosen: a method.\n2. **Format.**\n3. **Clock.**\n"
               "4. **Purge.**\n5. **Validation.**\n6. **No-ttl set.**\n\n**Notes**\n1. not a choice\n")

    def test_d11_count_choices_counts_numbered_items_under_a_choices_heading_only(self):
        self.assertEqual(LIB.count_choices(self.CHOICES), 6)
        self.assertEqual(LIB.count_choices("### Choices and alternatives (all R0)\n1. a\n2) b\n## Files\n1. x\n"), 2)
        self.assertEqual(LIB.count_choices("1. one\n2. two\n"), 0)
        self.assertEqual(LIB.count_choices("```decision-json\n{}\n```\nChoices\n1. a\n"), 1)

    def test_d11_numbered_choices_returned_by_a_subagent_trip_the_incomplete_check(self):
        blk = TB._fence(TB._t0_block(1, "Pick the file format of the persisted store"))
        self.assertBlock(self._run("Recorded one." + blk, self._ret(self.CHOICES)), "S3b", ["1 decision-json"])
        e = self.events(stage="S3b")[0]
        self.assertIn("incomplete", e["matched_features"])
        self.assertIn("units:6", e["matched_features"])
        self.assertEqual(self.hr.state(self.SID)["scope"]["choice_total"], 6)

    def test_d11_half_of_the_returned_choices_recorded_does_not_fire(self):
        blk = "".join(TB._fence(TB._t0_block(n, s)) for n, s in (
            (1, "Pick the time unit of the expiry"), (2, "Pick the storage of the store"), (3, "Pick the purge strategy for old keys")))
        self.assertSilent(self._run("Three." + blk, self._ret(self.CHOICES)))

    def test_d11_a_background_agents_text_is_not_counted_twice(self):
        from _testkit_option_pipeline import write_transcript
        sdir = os.path.join(self.base, self.SID, "subagents")
        os.makedirs(sdir)
        write_transcript(os.path.join(sdir, "agent-a1.jsonl"), [TB._entry("assistant", [
            {"type": "tool_use", "id": "hb", "name": "SubagentHandback", "input": {"message": self.CHOICES}}], 500)])
        msg = TB._entry("user", "<agent-message from=\"a1\">\n%s\n</agent-message>" % self.CHOICES, 3)
        msg["isMeta"] = True
        blk = TB._fence(TB._t0_block(1, "Pick the file format of the persisted store"))
        self._run("Recorded one." + blk, self._ret("Async agent launched.") + [msg])
        self.assertEqual(self.hr.state(self.SID)["scope"]["choice_total"], 6)

    NOTIFICATION = ("<task-notification>\n<task-id>a81c</task-id>\n<tool-use-id>toolu_ag</tool-use-id>\n<status>completed</status>\n"
                    "<summary>Agent \"Research four config decisions\" finished</summary>\n<result>%s</result>\n"
                    "<usage><tool_uses>0</tool_uses></usage>\n</task-notification>")

    def test_r4_d78_a_task_notification_return_trips_the_incomplete_check(self):
        # rule: K32
        # R4 H8f raw shape: the launch result is metadata; the return text arrives as a string user entry <task-notification>
        blk = TB._fence(TB._t0_block(1, "Pick the file format of the persisted store"))
        note = TB._entry("user", self.NOTIFICATION % self.CHOICES, 3)
        launch = self._ret("Async agent launched successfully.\nagentId: a81c")
        self.assertBlock(self._run("Recorded one." + blk, launch + [note]), "S3b", ["1 decision-json"])
        self.assertEqual(self.hr.state(self.SID)["scope"]["choice_total"], 6)

    def test_r4_d78_a_subagents_final_text_without_a_handback_call_is_read(self):
        # rule: K31
        from _testkit_option_pipeline import write_transcript
        sdir = os.path.join(self.base, "tr1", "subagents")      # the runner writes the first transcript as tr1.jsonl
        os.makedirs(sdir)
        write_transcript(os.path.join(sdir, "agent-a81c.jsonl"), [
            TB._entry("assistant", [{"type": "text", "text": "Looking."}], 500),
            TB._entry("assistant", [{"type": "tool_use", "id": "g1", "name": "Grep", "input": {}}], 501),
            TB._entry("assistant", [{"type": "text", "text": self.CHOICES}], 502)])
        blk = TB._fence(TB._t0_block(1, "Pick the file format of the persisted store"))
        self.assertBlock(self._run("Recorded one." + blk, self._ret("Async agent launched.")), "S3b", ["1 decision-json"])
        self.assertEqual(self.hr.state(self.SID)["scope"]["choice_total"], 6)

    def test_r4_ret_decision_ignores_paths_and_identifiers(self):
        # rule: K31
        self.assertFalse(LIB.has_ret_decision("Edit `decision_mode` in .claude/hooks/decision-mode/cfg.py and decisions.json."))
        self.assertFalse(LIB.has_ret_decision("See docs/decisions/x.md, the decision-json fence and decision_mode."))
        self.assertTrue(LIB.has_ret_decision("My decision: two alternatives, I pick A."))
        self.assertTrue(LIB.has_ret_decision("The trade-off is cost."))

    def test_r4_stale_lock_break_is_announced_to_the_model(self):
        # rule: K42
        lp = LIB.lock_path(self.hr.root, self.SID)
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        open(lp, "w").close()
        t = time.time() - LIB.LOCK_STALE_S - 60
        os.utime(lp, (t, t))
        blk = TB._fence(TB._t0_block(1, "Pick the file format of the persisted store"))
        rc, out, err = self._run("Recorded one." + blk)
        self.assertEqual(rc, 0)
        self.assertIn("error:lock-broken", [e["outcome"] for e in self.events()])
        # HOOK-CHANGE-TRIAGE hook-message-contract: stop-gate.py sent the lock-break
        # note to record_note; failure was "a broken lock must carry a message" (out None); verdict:
        # verdict: TEST-WRONG (the break changes no decision: the check ran normally, so the model has nothing to act on; the note was
        # user-only, SID-009 M-rules); the event error:lock-broken stays asserted above; action: test edited.
        self.assertIsNone(out, "a broken lock is an event and a note, not a model or user message")

    def test_d11_state_with_bad_prose_total_is_invalid(self):
        st = LIB.empty_state()
        st["scope"]["prose_total"] = "x"
        self.assertFalse(LIB.validate_state(st)[0])
        st["scope"]["prose_total"] = 3
        self.assertEqual(LIB.validate_state(st), (True, ""))

    def _task_plan(self, name, n):
        task_dir = os.path.join(self.base, ".laiath", "tasks", name)
        os.makedirs(task_dir, exist_ok=True)
        blk = TB._fence(TB._t0_block(n, "Select tokenizer padding strategy for local model"))
        with open(os.path.join(task_dir, "plan.md"), "w", encoding="utf-8") as fh:
            fh.write(f"# Plan\n\n## Decisions\n\n{blk}\n")
        return task_dir

    def _point_at(self, rel):
        with open(os.path.join(self.base, ".laiath", ".current-task"), "w", encoding="utf-8") as fh:
            fh.write(rel)

    def test_active_task_plan_md_is_ingested_and_other_tasks_are_not_f6(self):
        # Only the plan.md of the task named by .laiath/.current-task is ingested (F-6, DEF-08).
        self._task_plan("01-test", 99)
        self._task_plan("02-other", 98)
        self._point_at(".laiath/tasks/01-test")
        self.assertSilent(self._run("Task execution completed successfully.", []))
        st = self.hr.state(self.SID)
        self.assertEqual(st["decision_records"], 0)      # T0 only (OPT-T17)
        self.assertIn("d-i58-special-99", st["decisions"])
        self.assertNotIn("d-i58-special-98", st["decisions"])

    def test_no_active_task_pointer_ingests_nothing_f6(self):
        self._task_plan("01-test", 99)
        self.assertSilent(self._run("Task execution completed successfully.", []))
        self.assertEqual(self.hr.state(self.SID)["decision_records"], 0)

    def test_pointer_outside_the_project_ingests_nothing_f6(self):
        self._task_plan("01-test", 99)
        self._point_at("../../etc")
        self.assertSilent(self._run("Task execution completed successfully.", []))
        self.assertEqual(self.hr.state(self.SID)["decision_records"], 0)


class S6Telemetry(StopHookBase):
    """FC1 and FC7: the per-Stop S6 row of a headless Stop that blocks, and its outcome column."""

    def test_fc1_headless_block_writes_s6(self):
        b = TB.build("I1", "no_block")
        self.assertBlock(self.stop(b), "S3b")
        s6 = self.events(stage="S6")
        self.assertEqual(len(s6), 1)
        self.assertEqual((s6[0]["action"], s6[0]["headless"], s6[0]["outcome"]), ("allow", True, "s6:block"))      # the schema fixes the S6 action to allow
        self.assertEqual(len(self.events(stage="S3b", action="block")), 1)

    def test_fc7_s6_carries_outcome(self):
        b = TB.build("I1", "no_block")
        self.assertBlock(self.stop(b), "S3b")
        blocked = self.events(stage="S6")[0]["outcome"]
        self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
        self.assertSilent(self.stop(TB.build("I1", "valid")))
        allowed = self.events(stage="S6")[0]["outcome"]
        self.assertIsNotNone(blocked)
        self.assertIsNotNone(allowed)
        self.assertNotEqual(blocked, allowed)
        self.assertEqual((blocked, allowed), ("s6:block", "s6:allow"))

    def test_fc7_interactive_block_s6_outcome_is_block(self):
        # 2: an interactive Stop that blocks writes s6:block, one that does not writes s6:allow (action stays allow)
        b = TB.build("I1", "no_block")
        self.assertBlock(self.stop(b, headless=False), "S3b")
        s6 = self.events(stage="S6")
        self.assertEqual(len(s6), 1)
        self.assertEqual((s6[0]["action"], s6[0]["headless"], s6[0]["outcome"]), ("allow", False, "s6:block"))
        self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
        self.assertSilent(self.stop(TB.build("I1", "valid"), headless=False))
        s6 = self.events(stage="S6")
        self.assertEqual(len(s6), 1)
        self.assertEqual((s6[0]["action"], s6[0]["headless"], s6[0]["outcome"]), ("allow", False, "s6:allow"))


class AnnouncedStepMatchersStop(StopHookBase):
    """wait-claim, wait-state, and present-tense announce matchers via the Stop hook.

    Note: `headless-goal-guard.py:21-30` blocks shell only; background Agents are not blocked by that guard, whereas
    `stop-gate.py` exempts a wait-form closing line only when live background work exists (waitform and live).
    """

    def _run_msg(self, text, bg=None, entries=None, sid="sess-b", headless=False):
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
        tr_entries = list(entries or [
            {"type": "user", "uuid": "u1", "message": {"role": "user", "content": "proceed"}},
            {"type": "assistant", "uuid": "a1", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}},
        ])
        payload = {
            "hook_event_name": "Stop",
            "session_id": sid,
            "transcript_path": hr.transcript(tr_entries),
            "stop_hook_active": False,
            "last_assistant_message": text,
        }
        if bg is not None:
            payload["background_tasks"] = bg
        return hr.run(payload, headless=headless)

    def _assert_s8_block(self, res, expected_line):
        rc, out, _err = res
        self.assertEqual(rc, 0)
        self.assertIsNotNone(out, "expected S8 block")
        self.assertEqual(out.get("decision"), "block")
        self.assertIn("Stop check S8", out.get("reason", ""))
        self.assertIn(LIB._FIX["S8"], out.get("reason", ""))
        s8 = self.events(stage="S8")
        self.assertEqual(len(s8), 1)
        self.assertEqual((s8[0]["action"], s8[0]["released_by"], s8[0]["outcome"]), ("block", "none", "announced-step"))
        self.assertIn("announced_step", s8[0]["matched_features"])
        self.assertEqual(s8[0]["key"], hashlib.sha1(expected_line.encode("utf-8")).hexdigest())

    def test_seatless_pending_wait_word_line_is_announced_step(self):
        line = "Waiting on the seatless PENDING claim; I'll dispatch the next step when it lands."
        got = LIB.announced_step(line)
        self.assertEqual(got, {"line": line, "waitform": True})
        self._assert_s8_block(self._run_msg(line, bg=[]), line)
        # Completed background entries do not exempt a wait-form line either
        self._assert_s8_block(self._run_msg(line, bg=[{"id": "bg1", "status": "completed"}]), line)

    def test_wait_claim_line_is_announced_step(self):
        for line in (
            "I'll wait for the build and then dispatch check.",
            "Waiting for the background job to finish; I'm going to launch the next wave.",
        ):
            with self.subTest(line=line):
                got = LIB.announced_step(line)
                self.assertEqual(got, {"line": line, "waitform": True})
                self._assert_s8_block(self._run_msg(line, bg=[]), line)

    def test_present_tense_announce_fires(self):
        for line in (
            "Next I dispatch the check agent.",
            "Now I run the test suite.",
            "I spawn the reviewer now.",
        ):
            with self.subTest(line=line):
                got = LIB.announced_step(line)
                self.assertEqual(got, {"line": line, "waitform": False})
                # Plain announce lines have no exemption even when a background task is running
                self._assert_s8_block(self._run_msg(line, bg=[{"id": "bg1", "status": "running"}]), line)

    def test_wait_state_line_is_announced_step(self):
        for line in (
            "I'm waiting on c59",
            "still awaiting the dispatcher",
        ):
            with self.subTest(line=line):
                got = LIB.announced_step(line)
                self.assertEqual(got, {"line": line, "waitform": True})
                self._assert_s8_block(self._run_msg(line, bg=[]), line)
                # Wait-form IS exempt when a live background entry is present
                self.assertSilent(self._run_msg(line, bg=[{"id": "bg1", "status": "running"}]))
                self.assertEqual(self.events(stage="S8"), [])

    # HOOK-CHANGE-TRIAGE 2026-11-30 closing-paragraph bind: stop-gate.py binds a live id of the pause on the closing paragraph of the announced sentence, not on one stripped line; failure was "none (new coverage)"; verdict: ADDED; evidence: path:line stop-gate.py announced_view bind; this test only adds checks; action: test added.
    def test_wait_line_binds_a_live_id_written_in_backticks_through_the_hook(self):
        import datetime

        def ts(ago):
            return datetime.datetime.fromtimestamp(time.time() - ago, datetime.timezone.utc).isoformat()

        def launch(uid, aid, ago):
            return {"type": "user", "uuid": uid, "timestamp": ts(ago), "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t-" + uid, "content": "Async agent launched successfully.\nagentId: %s" % aid}]}}

        def done(uid, aid, ago):
            return {"type": "user", "uuid": uid, "timestamp": ts(ago), "message": {"role": "user", "content": [
                {"type": "text", "text": "<task-notification><task-id>%s</task-id><status>completed</status></task-notification>" % aid}]}}

        def entries(text, live):
            pre = [launch("l1", "aaa111", 60), done("d1", "aaa111", 40)]
            pre.append(launch("l2", "bbb222", 30))
            if not live:
                pre.append(done("d2", "bbb222", 20))
            return ([{"type": "user", "uuid": "u0", "timestamp": ts(90), "message": {"role": "user", "content": "go"}}] + pre +
                    [{"type": "assistant", "uuid": "a9", "timestamp": ts(1),
                      "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}])
        text = "I'm waiting on agent aaa111 to hand back.\nThe agent still running is `bbb222`."
        # HOOK-CHANGE-TRIAGE 2026-11-30 backtick id bind through the hook: stop-gate.py binds a live id written on the next line of the closing paragraph;
        # failure was "none (new coverage)"; verdict: ADDED; evidence: the assertions below pin the pause and the control block;
        # action: tests added, no earlier assertion changed.
        # the live agent is named in backticks on the next line of the closing paragraph: a pause, no S8 block
        self.assertSilent(self._run_msg(text, bg=[], entries=entries(text, True), sid="sess-bind-live"))
        self.assertEqual(self.events(stage="S8"), [])
        # positive control: the same closing with no live agent blocks
        self._assert_s8_block(self._run_msg(text, bg=[], entries=entries(text, False), sid="sess-bind-none"),
                              "I'm waiting on agent aaa111 to hand back.")

    def test_wait_on_user_not_announced(self):
        for line in (
            "I'm waiting on the user.",
            "Waiting on you.",
            "Still waiting for your confirmation.",
            "I'm waiting on the human.",
        ):
            with self.subTest(line=line):
                self.assertIsNone(LIB.announced_step(line), line)
                res = self._run_msg(line, bg=[])
                if line == "Still waiting for your confirmation.":
                    # S5_REQUEST_RE catches "waiting for your confirmation" as an S5 prose request, never S8
                    self.assertBlock(res, "S5", ["Still waiting for your confirmation."])
                elif line == "Waiting on you.":
                    # HOOK-CHANGE-TRIAGE 2026-12-09 waiting-on-you-handover: failure was "Waiting on you." silent; the closing hands an
                    # item to the user as a need, which S5_HANDOVER_RE now holds as S5 (never S8; announced_step above stays None); verdict: BOTH
                    # (test pinned the handover gap; the S8 half of the assertion is unchanged); evidence: test_s5_handover.py.
                    self.assertBlock(res, "S5", ["Waiting on you."])
                else:
                    self.assertSilent(res)
                self.assertEqual(self.events(stage="S8"), [])

    def test_announce_fires_after_counted_calls_when_nothing_live(self):
        blk = TB._fence(TB._t0_block(1, "Select tokenizer padding strategy for local model"))
        closing = "I'm waiting on c59."
        text = "Saved notes.\n\n" + blk + "\n" + closing
        entries = [TB._entry("user", "proceed", 1)]
        idx = 2
        for n in range(1, 6):
            tid = "tu%d" % n
            entries.append(TB._entry("assistant", [{"type": "tool_use", "id": tid, "name": "Bash",
                                                    "input": {"command": "echo %d" % n}}], idx))
            entries.append(TB._entry("user", [{"type": "tool_result", "tool_use_id": tid, "content": "ok"}], idx + 1))
            idx += 2
        entries.append(TB._entry("assistant", [{"type": "text", "text": text}], idx))
        an = LIB.analyze_stop(text, entries, None, self.hr.root, "sess-b-tools")
        self.assertEqual(an["tool_inc"], 5)
        self.assertEqual(an["announced"], {"line": closing, "waitform": True})
        self._assert_s8_block(self._run_msg(text, bg=[], entries=entries, sid="sess-b-tools"), closing)

    def test_quoted_line_not_announced(self):
        for text in (
            "Summary complete.\n> Next I dispatch the check agent.",
            "Report saved.\n> I'm waiting on c59.",
        ):
            with self.subTest(text=text):
                self.assertIsNone(LIB.announced_step(text), text)
                self.assertSilent(self._run_msg(text, bg=[]))
                self.assertEqual(self.events(stage="S8"), [])


class StopBlockHead(unittest.TestCase):
    """The first line of every Stop and SubagentStop block text of the option pipeline follows the verdict-line grammar of
    `_hook_errors`: `<hook>: blocked (<id>) \u2014 ...` with the hook name as the first token, then `NEXT:` on line 2."""

    @classmethod
    def setUpClass(cls):
        from _testkit_option_pipeline import load
        cls.errors = load("_hook_errors_under_test", os.path.join(HOOKS_DIR, "_hook_errors.py"))

    @staticmethod
    def _hook_name():
        # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
        with open(os.path.join(HOOKS_DIR, "stop-gate.py"), encoding="utf-8") as fh:
            m = re.search(r'^NAME = "([^"]+)"$', fh.read(), re.M)
        return m.group(1) if m else None

    def _texts(self):
        """(label, text) of every emitter form: the full, file and inline forms of stop_reason, and both SubagentStop texts."""
        from unittest import mock
        long_sentence = "Which option should I take " + "and so on " * 60 + "?"
        violations = [
            ("S5", {"code": "S5", "sentence": "Which option should I take?", "key": "k-s5"}),
            ("S5-long", {"code": "S5", "sentence": long_sentence, "key": "k-s5"}),
            ("V3", {"code": "V3", "errors": ["d-x: no record"], "key": "k-v3"}),
            ("V4", {"code": "V4", "errors": ["d-x: pending"], "ids": ["d-x"], "key": "k-v4"}),
            ("S3b", {"code": "S3b", "tools": 7, "subret": 2, "key": ""}),
            ("S8", {"code": "S8", "sentence": "Next I will run the tests.", "key": "k-s8"}),
        ]
        out = []
        for form, fake in (("file", "scratch/detail.md"), ("inline", None)):
            with mock.patch.object(LIB, "write_detail", return_value=fake):
                for label, v in violations:
                    out.append(("stop_reason %s %s" % (label, form), LIB.stop_reason(v)))
                out.append(("subagent_decision_reason %s" % form, LIB.subagent_decision_reason(["d-x"])))
        out.append(("SUBAGENT_STOP_REASON", LIB.SUBAGENT_STOP_REASON % "Shall I go on?"))
        return out

    # HOOK-CHANGE-TRIAGE 2026-11-30 stop-block-head: _option_pipeline.py the first token of the Stop and SubagentStop block heads is the hook name;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: docs/standards/hook-script-programming-standard.md section 8 M1; action: hook fixed.
    def test_every_stop_block_head_matches_the_verdict_line_pattern(self):
        name = self._hook_name()
        self.assertEqual(LIB.STOP_HOOK, name)                        # a rename of the hook without the constant, or the reverse, is red
        texts = self._texts()
        self.assertGreaterEqual(len(texts), 14)
        # HOOK-CHANGE-TRIAGE 2026-11-30 each emitter head against the verdict-line pattern: _option_pipeline.py the first token of the Stop and SubagentStop block heads is the hook name;
        # failure was "none (new coverage)"; verdict: ADDED; evidence: the assertions below pin hook name, verdict word and the NEXT line per emitter form;
        # action: tests added, no earlier assertion changed.
        for label, text in texts:
            with self.subTest(label=label):
                lines = text.split("\n")
                m = self.errors._HEAD_RE.match(lines[0])
                self.assertIsNotNone(m, lines[0])
                self.assertEqual(m.group("hook"), name)
                self.assertEqual(m.group("verdict"), "blocked")
                self.assertTrue(lines[1].startswith("NEXT:"), lines[1])

    # HOOK-CHANGE-TRIAGE 2026-11-30 old head negative control: _option_pipeline.py the first token of the Stop and SubagentStop block heads is the hook name;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins that the old head fails the pattern and the new one passes;
    # action: tests added, no earlier assertion changed.
    def test_head_pattern_control_rejects_the_old_head(self):
        # control: the head the blocks carried before does not match the verdict-line pattern, so the test above is not vacuous
        self.assertIsNone(self.errors._HEAD_RE.match("Option pipeline: blocked (Stop check S5) \u2014 a question."))
        # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
        self.assertIsNotNone(self.errors._HEAD_RE.match("stop-gate: blocked (Stop check S5) \u2014 a question."))


def _reg_text(h):
    """Command plus args of one settings.json registration: the merge of the claim-audit and option-pipeline series into the
    exec-form series registers every hook as `"command": "python"` with `"args": ["-I", "-S", "<hook path>"]`."""
    return " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])


if __name__ == "__main__":
    unittest.main(verbosity=2)
