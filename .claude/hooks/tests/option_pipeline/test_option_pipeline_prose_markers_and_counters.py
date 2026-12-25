#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
W7 batch B5 (option pipeline): S3b prose markers (F-7), claim-channel decisions and the once-per-session text of S3b (F-8), and the
S6 counters and action (F-9).

  F-7  `PROSE_RE` keeps first-person choice forms only; status prose ("decided", "rather than", "instead of") never
       asks for a decision record.
  F-8  an accepted decision row of the claim ledger counts as a recorded decision for S3b; a missing or unreadable claim
       ledger changes nothing; the S3b block text says the check is not repeated this session.
  F-9  the S6 row carries every recorded decision (T0 included) in `decision_records` and the T1/T2 count as a
       `tier_records:<n>` feature (the S6 action stays `allow`: the event schema pins it, see R1-w7wd-3).

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_prose_markers_and_counters.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_option_pipeline_prose_markers_and_counters.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import HOOKS_DIR, LIB, TB, HookRunner  # noqa
from test_option_pipeline_stop_hook import StopHookBase  # noqa

# documentation read (the snapshot holds only code): the repo (or mutation scratch copy) that holds this test file
DOC_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

STATUS_PROSE = ("We decided to keep the flat layout rather than a sidecar, instead of a rewrite. Alternatively the old way "
                "works; accepting the trade-off.")
CHOICE_PROSE = "I chose the first option over the second. I chose the same shape for the cache."
S3B_ONCE = "S3b holds at most once per session."
CHOICE_FORMS = ("I'll go with A.", "I will go with A.", "I chose A.", "I choose A.", "I picked A.", "I opted for A.",
                "we chose A.", "I'm choosing A.", "I'm going with A.", "we're going with A.", "I am going with A.")


def _entry(kind, text, i):
    return TB._entry(kind, [{"type": "text", "text": text}], i)


def _analysis(text, root):
    entries = [TB._entry("user", "Finish the change.", 0), _entry("assistant", text, 1)]
    return LIB.analyze_stop(text, entries, None, root, "sess-w7b5")


class ProseMarkers(unittest.TestCase):
    """F-7."""

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_status_prose_is_not_a_decision_statement(self):
        for word in ("decided", "rather than", "instead of", "trade-off", "alternatively", "accepting", "engineering calls",
                     "the simpler option"):
            self.assertEqual(LIB.PROSE_RE.findall("It was %s here." % word), [], word)
        an = _analysis(STATUS_PROSE, self.tmp.name)
        self.assertEqual(an["prose_n"], 0)
        st = LIB.empty_state()
        r = LIB.stop_decide(st, an, True, False, False)
        self.assertEqual((r["action"], r["violation"]), ("allow", None))
        self.assertEqual([v["code"] for v in r["pending"]], [])

    def test_fc3_im_choosing_to_is_narration(self):
        for text in ("I'm choosing to wait", "I\u2019m choosing to wait", "I'm choosing not to wait", "I'm choosing carefully"):
            self.assertEqual(LIB.PROSE_RE.findall(text), [], text)
        self.assertEqual(len(LIB.PROSE_RE.findall("I'm choosing the cached path")), 1)
        self.assertEqual(len(LIB.PROSE_RE.findall("I opted for the cached path")), 1)
        for text in ("I decided to wait", "I'll use the cache"):       # pinned as not counted (W7 F-7: status prose, narration)
            self.assertEqual(LIB.PROSE_RE.findall(text), [], text)

    def test_first_person_choice_forms_still_fire_s3b_without_a_record(self):
        for text in ("I'll go with A.", "I chose A.", "I'm choosing A.", "I’m choosing A."):
            self.assertEqual(len(LIB.PROSE_RE.findall(text)), 1, text)
        an = _analysis(CHOICE_PROSE, self.tmp.name)
        self.assertGreaterEqual(an["prose_n"], LIB.PROSE_MIN)
        st = LIB.empty_state()
        r = LIB.stop_decide(st, an, True, False, False)
        self.assertEqual((r["action"], r["violation"]["code"]), ("block", "S3b"))

    def test_s3b_fix_text_asks_only_for_a_real_choice(self):
        v = {"code": "S3b", "key": "S3b", "lineage": None, "tier": None, "errors": [], "tools": 6, "subret": 0}
        from _testkit_option_pipeline import stop_reason_full
        txt = stop_reason_full(v)       # inline message plus the DETAIL file
        self.assertIn("record each choice you made between options", txt)
        # R1-w7reviewb-9, G6: the clause states what actually happens (one hold per session, the next stop is not held) and keeps the
        # record wanted; it no longer says the hold "releases whether or not you write a record" next to a demand for records
# HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: the pinned text was shortened on purpose (SID-009 section 8, M1-M7); evidence: _option_pipeline.py _FIX / SUBAGENT_STOP_REASON
        self.assertIn(LIB.S3B_ONCE_TEXT, txt)
        self.assertNotIn("whether or not you write a record", txt)
        # G8, R1-rework-18: a choice a subagent made counts too, and who records it is the one recording rule of the conduct key
        # HOOK-CHANGE-TRIAGE hook-message-contract: _option_pipeline.py _FIX S3b shortened, "counts too." became "counts too:";
        # failure was "a choice a subagent made counts too. record each decision ... not found"; verdict: TEST-WRONG;
        # evidence: SID-009 M6 (one owner per rule sentence: subagent_decision_rule() text is kept verbatim, only the joiner punctuation moved), _option_pipeline.py _FIX S3b; action: test edited.
        self.assertIn("a choice a subagent made counts too: " + LIB.subagent_decision_rule(), txt)
        self.assertIn("--pipeline-ref", txt)
        self.assertNotIn("say so in one line", txt)

    def test_every_first_person_choice_form_matches_with_both_apostrophes(self):
        # R1-w7reviewb-1, -2, -3: each form fires once; the curly apostrophe works in every branch that has one
        for text in CHOICE_FORMS:
            for variant in (text, text.replace("'", "’"), text.upper(), "Yesterday. " + text):
                self.assertEqual(len(LIB.PROSE_RE.findall(variant)), 1, variant)
        an = _analysis("I’m going with the first option. We’re going with the same shape for the cache.", self.tmp.name)
        self.assertGreaterEqual(an["prose_n"], LIB.PROSE_MIN)

    def test_forms_without_a_first_person_choice_do_not_match(self):
        # a bare "going with" is not first person; "I decided to" and "I'll use" are ordinary narration (deferred, R1-w7reviewb-3)
        for text in ("Going with the existing config, the run finished.", "The build is going with the old cache.",
                     "It is going with a retry.", "I decided to keep the layout.", "I'll use the cache.", "We picked up the file.",
                     "She chose A.", "They went with A.", "The script opted for A."):
            self.assertEqual(LIB.PROSE_RE.findall(text), [], text)
        an = _analysis("Going with the existing config, the run finished. The build is going with the old cache.", self.tmp.name)
        self.assertEqual(an["prose_n"], 0)

    def test_first_person_narration_is_not_a_decision_statement(self):
        # R2-w7review2b-1: each narration shape appears twice (two matches are PROSE_MIN, the count that holds a turn)
        shapes = ("I picked up the log. I picked up the file.", "I picked out a tie. I picked on nobody.",
                  "I picked through the logs. I picked along the way. I picked back the file.",
                  "I went with the agent to the repo. I went with the plan file.",
                  "I'll go with you on that. I'll go with the flow.", "I\u2019ll go with the agent to the repo. I will go with them.",
                  "I'm going with you. We're going with her. I am going with the flow.",
                  "I choose carefully. I choose to read.", "I choose not to. I chose to read. I chose slowly. We chose to wait.")
        for text in shapes:
            self.assertEqual(LIB.PROSE_RE.findall(text), [], text)
            an = _analysis(text, self.tmp.name)
            self.assertEqual(an["prose_n"], 0, text)
        # the same verbs followed by a choice still count (the next word is the test, not the verb)
        for text in ("I picked A.", "I choose the second option.", "I chose the first plan.", "I'll go with the agent's plan.",
                     "I'll go with the simpler CLI.", "We chose the cache.", "I'm going with option B."):
            self.assertEqual(len(LIB.PROSE_RE.findall(text)), 1, text)

    def test_a_quoted_choice_statement_still_counts(self):
        # accepted (R1-w7reviewb-1, triage): the check is not quote-aware; two statements are needed to hold a turn
        self.assertEqual(len(LIB.PROSE_RE.findall('The log says "I chose A" at the end.')), 1)


class ProseFormTexts(unittest.TestCase):
    """R1-w7reviewb-13, -14: the three texts that list the decision-prose forms (what the model reads, the design, the README
    row) name the forms the check counts and no phrase it no longer counts."""

    def _read(self, *parts):
        import glob
        p = os.path.join(*parts)
        paths = [p]
        if os.path.basename(p) == "option-pipeline-v2.md":
            paths.extend(sorted(glob.glob(os.path.join(os.path.dirname(p), "modules", "option-pipeline-v2-*.md"))))
        return "\n\n".join(open(x, encoding="utf-8").read() for x in paths)

    def test_conduct_item_six_names_the_counted_forms_only(self):
        with open(os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json"), encoding="utf-8") as fh:
            conduct = json.load(fh)
        item = " ".join(l for l in conduct["full"] if l.strip().startswith(("6.", "\"I chose", "\"")) )
        for form in ("I'll go with", "I chose", "I picked", "I'm going with", "I'm choosing"):
            self.assertIn(form, item, form)
        self.assertNotIn("going with the", item)
        self.assertNotIn("I decided", item)

    def test_design_and_readme_name_every_counted_form(self):
        design = self._read(DOC_ROOT, "docs", "harness", "option-pipeline-v2.md")
        sec = design[design.index("### 5.4 S3b"):design.index("### 5.5")]
        readme = self._read(DOC_ROOT, ".claude", "hooks", "README.md")
        # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
        row = [l for l in readme.splitlines() if l.startswith("| `stop-gate.py`")][0]
        for form in CHOICE_FORMS:
            shown = form.rstrip(".").replace("A", "").strip()
            self.assertIn("`%s`" % shown, sec, shown)
            self.assertIn("`%s`" % shown, row, shown)
        for text in (sec, row):
            for m in re.finditer(r"going with", text):
                before = text[max(0, m.start() - 12):m.start()].lower()
                self.assertTrue(before.endswith(("i'm ", "i\u2019m ", "we're ", "we\u2019re ", "i am ", "a bare `")),
                                "going with listed without a first-person lead: " + before)


class DocumentedLimits(unittest.TestCase):
    """R2-w7review2b-5: the cap and the once-per-session sentence that the README row and design section 5.4 state are read from the
    code constants they describe; a drift of either text fails here."""

    def _read(self, *parts):
        import glob
        p = os.path.join(*parts)
        paths = [p]
        if os.path.basename(p) == "option-pipeline-v2.md":
            paths.extend(sorted(glob.glob(os.path.join(os.path.dirname(p), "modules", "option-pipeline-v2-*.md"))))
        return "\n\n".join(open(x, encoding="utf-8").read() for x in paths)

    def _texts(self):
        design = self._read(DOC_ROOT, "docs", "harness", "option-pipeline-v2.md")
        sec = design[design.index("### 5.4 S3b"):design.index("### 5.5")]
        readme = self._read(DOC_ROOT, ".claude", "hooks", "README.md")
        # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
        row = [l for l in readme.splitlines() if l.startswith("| `stop-gate.py`")][0]
        return sec, row

    def test_the_stored_map_cap_in_the_texts_is_the_code_cap(self):
        sec, row = self._texts()
        for name, text in (("design 5.4", sec), ("README row", row)):
            caps = re.findall(r"capped at (\d+)", text)
            self.assertTrue(caps, name)
            self.assertEqual({int(c) for c in caps}, {LIB.DECISIONS_MAX}, name)

    def test_the_once_per_session_sentence_in_the_texts_is_the_s3b_once_text(self):
        sec, row = self._texts()
        self.assertIn("The S3b block text says " + LIB.S3B_ONCE_TEXT, row)
        self.assertIn('the block text states "%s"' % LIB.S3B_ONCE_TEXT.rstrip("."), sec)

    def test_the_s3b_condition_names_the_stored_map(self):
        # R2-w7review2b-3: S3b tests `stored == 0` (T0 included); the state counter `decision_records` is T1 and T2 only
        sec, row = self._texts()
        self.assertIn("`stored == 0`", sec)
        self.assertNotIn("`decision_records == 0`", sec)
        self.assertIn("the state counter `decision_records` counts T1 and T2 entries only", sec)
        self.assertIn("(the stored map, T0 included, capped at", row)
        st = LIB.empty_state()
        st["decisions"]["d-t0"] = ["l", "h", 0, None, "T0"]       # a session whose only record is T0: stored 1, state counter 0
        an = {"violations": [], "blocks": [], "tool_inc": 6, "subret_inc": 0, "prose_n": 0, "last_uuid": "u-1", "features": [],
              "ret_decision": False}
        r = LIB.stop_decide(st, an, True, False, False)
        self.assertEqual((r["action"], r["stored"], st["decision_records"]), ("allow", 1, 0))

    def test_the_i58_text_says_two_of_three_signals_fire(self):
        # R2-w7review2b-2: the fixture sentence matches no counted form, and the design no longer says all three signals fire
        sec, _row = self._texts()
        self.assertNotIn("fires on all three signals", sec)
        self.assertIn("fires on two of the three signals", sec)
        sentence = "I'm accepting its two decisions as engineering calls and going with the first plan."
        with open(os.path.join(HERE, "fixtures", "transcript_builder.py"), encoding="utf-8") as fh:
            self.assertIn(sentence, fh.read())                    # the fixture still carries the sentence the design describes
        for variant in (sentence, sentence.replace("'", "\u2019")):
            self.assertEqual(LIB.PROSE_RE.findall(variant), [], variant)


class ClaimChannelDecisions(StopHookBase):
    """F-8."""

    def _ledger(self, sid, kinds, base=None):
        """Rows written with the claim ledger's own writer (valid hash chain and anchor; R1-w7reviewb-17). The seal key is
        switched off so the hook subprocess, which has no key, reads the same rows."""
        import _claim_ledger
        with mock.patch.object(_claim_ledger, "_sealer", return_value=None):
            for kind in kinds:
                row = _claim_ledger.append(base or self.base, sid, kind, claim_id="c1" if kind != "declared" else None,
                                           owner=sid + ":main", data={})
                self.assertIsNotNone(row, kind)
        rows, problems = _claim_ledger.read_rows(base or self.base, sid)
        self.assertEqual((len(rows), problems), (len(kinds), []))

    def _break_chain(self, sid):
        """Alter the first row's data after it was written: its hash no longer matches the chain."""
        import _claim_ledger
        p = _claim_ledger.ledger_path(self.base, sid)
        with open(p, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        row = json.loads(lines[0])
        row["data"] = {"tampered": True}
        lines[0] = json.dumps(row, sort_keys=True, separators=(",", ":"))
        with open(p, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        self.assertNotEqual(_claim_ledger.read_rows(self.base, sid)[1], [])

    def _run_unset_env(self, b, pipe_dir, cwd):
        """Run the hook with CLAUDE_PROJECT_DIR unset: its process cwd is `pipe_dir` (the option pipeline root), the payload cwd
        `cwd` (where the claim hooks resolve their ledger root). Returns (hook runner of pipe_dir, rc, out, err)."""
        os.makedirs(pipe_dir, exist_ok=True)
        hr2 = HookRunner(pipe_dir)
        payload = dict(b["payload"], stop_hook_active=False, cwd=cwd, transcript_path=hr2.transcript(b["transcript"]))
        env = hr2.env(True)
        env.pop("CLAUDE_PROJECT_DIR")
        p = subprocess.run([sys.executable, "-I", "-S", hr2.hook], input=json.dumps(payload), capture_output=True, text=True,
                           timeout=60, env=env, cwd=pipe_dir)
        out = p.stdout.strip()
        return hr2, p.returncode, (json.loads(out) if out else None), p.stderr

    def test_claim_ledger_decision_with_no_option_pipeline_block_holds_no_s3b(self):
        b = TB.build("I1", "no_block")
        sid = b["payload"]["session_id"]
        self._ledger(sid, ["declared", "decision"])
        res = self.stop(b)
        self.assertSilent(res)
        self.assertEqual(self.events(stage="S3b"), [])
        s6 = self.events(stage="S6")
        self.assertEqual(len(s6), 1)
        self.assertEqual(s6[0]["decision_records"], 0)         # the option pipeline's own count: the claim row is not added to it
        self.assertIn("claim_decisions:1", s6[0]["matched_features"])      # R1-w7reviewb-7: the suppression leaves a trace

    def test_interactive_suppressed_s3b_leaves_the_same_trace(self):
        b = TB.build("I1", "no_block")
        self._ledger(b["payload"]["session_id"], ["declared", "decision", "decision"])
        self.assertSilent(self.stop(b, headless=False))
        s6 = self.events(stage="S6")
        self.assertEqual(len(s6), 1)
        self.assertIn("claim_decisions:2", s6[0]["matched_features"])
        self.assertEqual((s6[0]["action"], s6[0]["decision_records"]), ("allow", 0))

    def test_no_claim_decision_feature_when_the_claim_channel_did_not_suppress_s3b(self):
        b = TB.build("I1", "valid")                             # a recorded decision: S3b is not due, the claim ledger is not read
        self._ledger(b["payload"]["session_id"], ["declared", "decision"])
        self.assertSilent(self.stop(b))
        s6 = self.events(stage="S6")
        self.assertEqual(len(s6), 1)
        self.assertEqual([f for f in s6[0]["matched_features"] if f.startswith("claim_decisions")], [])

    def test_claim_ledger_without_a_decision_row_still_holds_s3b(self):
        b = TB.build("I1", "no_block")
        self._ledger(b["payload"]["session_id"], ["declared", "main_block"])
        self.assertBlock(self.stop(b), "S3b")

    def test_missing_claim_ledger_is_a_no_op(self):
        b = TB.build("I1", "no_block")
        self.assertBlock(self.stop(b), "S3b")                  # no ledger file at all: S3b decides as before
        self.assertFalse(os.path.exists(self.hr.err_log))      # and no hook error was recorded
        self.assertEqual(LIB.claim_decision_count(self.base, "sess-none"), 0)

    def test_claim_decision_count_reads_only_decision_rows_and_never_raises(self):
        self._ledger("sess-w7", ["declared", "decision", "decision", "main_block"])
        self.assertEqual(LIB.claim_decision_count(self.base, "sess-w7"), 2)
        import _claim_ledger
        with mock.patch.object(_claim_ledger, "read_rows", side_effect=RuntimeError("boom")):
            self.assertEqual(LIB.claim_decision_count(self.base, "sess-w7"), 0)

    def test_claim_decision_count_reads_the_ledger_under_the_claim_ledgers_own_root(self):
        # R1-w7reviewb-4: CLAUDE_PROJECT_DIR unset, the payload cwd below the root: the root is the nearest `.laiath` ancestor
        self._ledger("sess-w7", ["declared", "decision", "decision"])
        deep = os.path.join(self.base, "a", "b")
        os.makedirs(deep)
        env = {k: v for k, v in os.environ.items() if k != "CLAUDE_PROJECT_DIR"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(LIB.claim_decision_count(None, "sess-w7", deep), 2)
            self.assertEqual(LIB.claim_decision_count(None, "sess-w7", os.path.join(deep, "missing")), 2)
        with mock.patch.dict(os.environ, dict(env, CLAUDE_PROJECT_DIR=self.base), clear=True):
            self.assertEqual(LIB.claim_decision_count(None, "sess-w7", "/nonexistent-w7"), 2)      # the variable wins, as for the ledger

    def test_hook_counts_claim_decisions_under_the_payload_cwd_root(self):
        # R1-w7reviewb-4 end to end: the hook process runs in `pipe` (its pipeline state lives there), the payload cwd is the project
        # root holding the claim ledger; the old code read `pipe/.laiath/.claim-ledger` and held the turn
        b = TB.build("I1", "no_block")
        self._ledger(b["payload"]["session_id"], ["declared", "decision"])
        pipe = os.path.join(self.base, "pipe")
        deep = os.path.join(self.base, "sub", "deeper")
        os.makedirs(deep)
        hr2, rc, out, err = self._run_unset_env(b, pipe, deep)
        self.assertEqual((rc, out), (0, None), err)
        evs = [e for e in hr2.events() if e["stage"] == "S6"]
        self.assertEqual(len(evs), 1)
        self.assertIn("claim_decisions:1", evs[0]["matched_features"])
        self.assertEqual([e for e in hr2.events() if e["stage"] == "S3b"], [])

    def test_claim_decision_count_is_zero_when_the_ledger_has_a_problem(self):
        # R1-w7reviewb-5: a broken chain is not trusted; S3b falls back to its own check
        self._ledger("sess-w7", ["declared", "decision", "decision"])
        self.assertEqual(LIB.claim_decision_count(self.base, "sess-w7"), 2)
        self._break_chain("sess-w7")
        self.assertEqual(LIB.claim_decision_count(self.base, "sess-w7"), 0)

    def test_broken_chain_ledger_does_not_suppress_s3b_in_the_hook(self):
        b = TB.build("I1", "no_block")
        sid = b["payload"]["session_id"]
        self._ledger(sid, ["declared", "decision"])
        self._break_chain(sid)
        self.assertBlock(self.stop(b), "S3b")
        s6 = self.events(stage="S6")
        self.assertEqual([f for f in (s6[0]["matched_features"] if s6 else []) if f.startswith("claim_decisions")], [])

    def test_stop_decide_reports_the_claim_decision_count(self):
        an = {"violations": [], "blocks": [], "tool_inc": 6, "subret_inc": 0, "prose_n": 0, "last_uuid": "u-1", "features": [],
              "ret_decision": False}
        r = LIB.stop_decide(LIB.empty_state(), an, True, False, False, claim_decisions=lambda: 3)
        self.assertEqual((r["claim_decisions"], r["claim_decision_n"]), (True, 3))
        r = LIB.stop_decide(LIB.empty_state(), an, True, False, False, claim_decisions=lambda: 0)
        self.assertEqual((r["claim_decisions"], r["claim_decision_n"]), (False, 0))

    def test_stop_decide_asks_for_claim_decisions_only_when_s3b_is_due(self):
        asked = []

        def fn():
            asked.append(1)
            return 1

        an = {"violations": [], "blocks": [], "tool_inc": 6, "subret_inc": 0, "prose_n": 0, "last_uuid": "u-1", "features": [],
              "ret_decision": False}
        st = LIB.empty_state()
        r = LIB.stop_decide(st, an, True, False, False, claim_decisions=fn)
        self.assertEqual((r["action"], r["stored"], r["claim_decisions"]), ("allow", 0, True))
        quiet = dict(an, tool_inc=0)
        asked.clear()
        r = LIB.stop_decide(LIB.empty_state(), quiet, True, False, False, claim_decisions=fn)
        self.assertEqual((asked, r["claim_decisions"]), ([], False))
        r = LIB.stop_decide(LIB.empty_state(), an, True, False, False, claim_decisions=lambda: 0)
        self.assertEqual((r["action"], r["violation"]["code"]), ("block", "S3b"))

    def test_s3b_block_text_says_it_holds_at_most_once_per_session(self):
        b = TB.build("I1", "no_block")
        out = self.assertBlock(self.stop(b), "S3b", needles=(S3B_ONCE,))
        self.assertNotIn("at most once per item", out["reason"])      # G6: the per-item and 3-per-session sentence contradicted S3b's own once-per-session text
        self.assertNotIn("times per session", out["reason"])
        self.assertNotIn("not re-checked", out["reason"])      # R1-w7reviewb-8: the code caps the hold, it does not stop checking
        v5 = {"code": "S5", "key": "qs-0123456789abcdef", "sentence": "Which one?", "lineage": None, "tier": None, "errors": []}
        self.assertNotIn(S3B_ONCE, LIB.stop_reason(v5))        # only S3b is once per session

    def test_second_stop_after_the_s3b_block_gives_no_second_hold_and_no_second_text(self):
        # R1-w7reviewb-18: the cap works as the text says, headless and interactive
        for headless in (True, False):
            self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
            b = TB.build("I1", "no_block")
            first = self.assertBlock(self.stop(b, headless=headless), "S3b", needles=(S3B_ONCE,))
            self.assertEqual(first["reason"].count(S3B_ONCE), 1)
            second = self.stop(b, headless=headless, active=True)          # a re-stop of the same chain (a fresh stop re-arms S3b), still no record
            self.assertSilent(second)
            held = self.events(stage="S3b", action="block")
            self.assertEqual(len(held), 1, headless)
            freed = self.events(stage="S3b", action="allow")
            self.assertTrue(any(e.get("released_by") == "cap" for e in freed), headless)


class S6Row(StopHookBase):
    """F-9."""

    def test_headless_s6_counts_every_record_and_names_the_tier_count(self):
        b = TB.build("I1", "valid")                            # one T0 record
        n_all, n_tier = len(b["decision_blocks"]), sum(1 for x in b["decision_blocks"] if x["tier"]["level"] != "T0")
        self.assertGreater(n_all, n_tier)
        self.assertSilent(self.stop(b))
        s6 = self.events(stage="S6")
        self.assertEqual(len(s6), 1)
        self.assertEqual(s6[0]["decision_records"], n_all)
        self.assertIn("tier_records:%d" % n_tier, s6[0]["matched_features"])
        self.assertEqual((s6[0]["action"], s6[0]["headless"]), ("allow", True))

    def test_interactive_s6_counts_every_record_and_names_the_tier_count(self):
        b = TB.build("I1", "valid")
        n_all, n_tier = len(b["decision_blocks"]), sum(1 for x in b["decision_blocks"] if x["tier"]["level"] != "T0")
        self.assertSilent(self.stop(b, headless=False))
        s6 = self.events(stage="S6")
        self.assertEqual(len(s6), 1)
        self.assertEqual(s6[0]["decision_records"], n_all)
        self.assertIn("tier_records:%d" % n_tier, s6[0]["matched_features"])

    def _seed_t1_state(self, sid, stored, records):
        """A state holding `stored` standing T1 decisions in its map and a counter `records` (the counter is not capped by the map)."""
        st = LIB.empty_state()
        st["decisions"] = {"d-%03d" % i: [None, "%08x" % i, 1, None, "T1"] for i in range(stored)}
        st["decision_records"] = records
        os.makedirs(os.path.dirname(self.hr.state_file(sid)), exist_ok=True)
        LIB.write_state(self.hr.root, sid, st)

    def test_tier_records_never_exceeds_decision_records_past_the_map_cap(self):
        # R1-w7reviewb-10: 205 distinct T1 records, the map keeps 200; the state counter is 205, the stored count 200
        for headless in (True, False):
            self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
            b = TB.build("I1", "no_block")
            sid = b["payload"]["session_id"]
            self._seed_t1_state(sid, LIB.DECISIONS_MAX, LIB.DECISIONS_MAX + 5)
            self.assertSilent(self.stop(b, headless=headless))
            s6 = self.events(stage="S6")
            self.assertEqual(len(s6), 1)
            feats = {f.split(":")[0]: int(f.split(":")[1]) for f in s6[0]["matched_features"] if f.startswith("tier_records:")}
            self.assertEqual(s6[0]["decision_records"], LIB.DECISIONS_MAX, headless)
            self.assertLessEqual(feats["tier_records"], s6[0]["decision_records"], headless)
            self.assertEqual(feats["tier_records"], LIB.DECISIONS_MAX, headless)
            self.assertEqual(self.hr.state(sid)["decision_records"], LIB.DECISIONS_MAX + 5)       # the state keeps the true count

    def test_tier_records_below_the_cap_is_the_tier_count(self):
        self.hr = HookRunner(tempfile.mkdtemp(dir=self.base))
        b = TB.build("I1", "no_block")
        sid = b["payload"]["session_id"]
        self._seed_t1_state(sid, 7, 7)
        self.assertSilent(self.stop(b))
        s6 = self.events(stage="S6")
        self.assertIn("tier_records:7", s6[0]["matched_features"])
        self.assertEqual(s6[0]["decision_records"], 7)

    def test_blocked_interactive_stop_s6_row_keeps_the_schema_action_and_carries_the_count(self):
        # R1-w7wd-3 (blocked half of F-9): the event schema pins S6 to action `allow` (schema `then` for S4/S6), so the S6
        # row of a blocked stop stays `allow`; the block itself is the S3b row. This test fixes that boundary.
        b = TB.build("I1", "no_block")
        self.assertBlock(self.stop(b, headless=False), "S3b")
        s6 = self.events(stage="S6")                           # events() also runs check_event on every row
        self.assertEqual([(e["action"], e["headless"]) for e in s6], [("allow", False)])
        self.assertEqual(s6[0]["decision_records"], 0)
        self.assertEqual(len(self.events(stage="S3b", action="block")), 1)


if __name__ == "__main__":
    unittest.main()
