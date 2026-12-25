#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Regression tests for review rounds 3 and 4 (thread option-pipeline-v2, fix rounds C1, G and D).

Kill evidence (R4-RB-7): this file was run alone, with no early stop, against every mutant of
`selfcheck/selfcheck_mutants_table.py` (400 mutants; `evidence/review-r4/fix-D-round3-kill-matrix.json` of the redesign
session): 27 of its 33 tests fail for at least one mutant, so those tests fail with their fix reverted. The exceptions,
tests that no mutant of the table fails (they are regression pins, not killers; the claim is not made for them):
  ScanLimitsMatches.test_entries_beyond_the_listing_bound_are_not_read
  ScanLimitsMatches.test_record_resolution_survives_many_unrelated_files
  SubagentCap.test_under_the_cap_nothing_is_reported
  CommandText.test_auto_decide_step_4b_says_what_a_subagent_does_r3_a4_2
  FaultPointsAreDocumented.test_every_fault_point_in_the_option_pipeline_sources_is_in_design_section_10_2_r3_a1_8
  LockProtocol.test_holder_does_not_unlink_a_lock_that_is_no_longer_its_own_r4_ra_4
The linear-parser clause (R3-A2-7, K46) is killed by mutant D70 through BashParserBounds.test_hostile_commands_are_linear_r3_a2_7.

  R3-A2-3  `_scan` limits matches, not directory entries
  R3-A2-5  the hooks print UTF-8 whatever the stdout encoding (ascii, cp1252)
  R3-A2-6  more than SUB_FILES_MAX subagent transcripts: newest first, reported as feature subagent_cap
  R3-A2-7  the Bash write parser is linear on hostile input
  R3-A1-1  a validator fault is a hook error and an `error:validator` event
  R3-A1-2  python literal write targets resolve against the tracked cwd
  R3-A1-3  an event never carries an out-of-schema lineage_id or tier, nor an oversize n_options
  R3-A1-4  S4 sets escalated_to_user from the decision
  R3-A4-2  auto-decide Step 4b says what a subagent does when it cannot run the pipeline
  R3-A4-3  stop_hook_active: the chain flag bounds the effect (K45)
  R3-A1-8  every fault point of a hook source is documented in design section 10.2; the .subagents point allows with an error event
  R3-A1-9  S5 matches the third-person `would/will the user` forms

Run with: python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_scan_limits_and_texts.py -v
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
sys.path.insert(0, os.path.join(HERE, "fixtures"))

from _testkit_option_pipeline import HOOKS_DIR, LIB, REPO_ROOT, TB, HookRunner, write_transcript, valid_record, write_record, REF  # noqa


def open_faults(hr, hook):
    """The open-mode records of `hook` in the fault log of `hr` (the proof the fault happened, now that open mode prints nothing)."""
    try:
        with open(hr.err_log, encoding="utf-8") as fh:
            recs = [json.loads(ln) for ln in fh if ln.strip()]
    except FileNotFoundError:
        return []
    return [r for r in recs if r.get("hook") == hook and r.get("mode") == "open"]


class ScanLimitsMatches(unittest.TestCase):
    def test_non_matching_entries_do_not_use_up_the_limit_r3_a2_3(self):
        # rule: K32 K46
        with tempfile.TemporaryDirectory() as d:
            for i in range(60):                                       # 60 entries that do not match, listed before the match on most file systems
                open(os.path.join(d, "aaa-%03d.txt" % i), "w").close()
            for i in range(3):
                open(os.path.join(d, "zz-%d.json" % i), "w").close()
            got = sorted(os.path.basename(x) for x in LIB._scan(d, lambda n: n.endswith(".json"), 2))
            self.assertEqual(len(got), 2)                              # the limit counts matches
            got = sorted(os.path.basename(x) for x in LIB._scan(d, lambda n: n.endswith(".json"), 50))
            self.assertEqual(got, ["zz-0.json", "zz-1.json", "zz-2.json"])

    def test_entries_beyond_the_listing_bound_are_not_read(self):
        with tempfile.TemporaryDirectory() as d:
            for i in range(LIB.RECORD_SCAN_ENTRIES + 20):
                open(os.path.join(d, "n-%05d" % i), "w").close()
            self.assertEqual(len(list(LIB._scan(d, lambda n: True, 10 ** 9))), LIB.RECORD_SCAN_ENTRIES)

    def test_record_resolution_survives_many_unrelated_files(self):
        with tempfile.TemporaryDirectory() as root:
            d = os.path.join(root, "records")
            os.makedirs(d)
            for i in range(LIB.RECORD_SCAN_PIPELINE_REF + 30):
                open(os.path.join(d, "x-%03d.txt" % i), "w").close()
            write_record(root, valid_record("pr-abc-1", "sess-a"))
            self.assertTrue(LIB.resolve_pipeline_ref(root, "pr-abc-1", "sess-a"))


class Utf8Output(unittest.TestCase):
    """The hooks print non-ASCII text (lessons, quoted sentences, hook errors) as UTF-8 even when the platform stdout is ascii or cp1252."""
    TEXT = "café → 日本"

    def raw(self, hook, payload, base, enc, headless=True):
        env = {"PATH": os.environ.get("PATH", ""), "CLAUDE_PROJECT_DIR": base, "PYTHONIOENCODING": enc,
               "LAIATH_HOOK_ERROR_LOG": os.path.join(base, "hook-errors.jsonl"), "PYTHONDONTWRITEBYTECODE": "1"}
        env.pop("PYTHONUTF8", None)
        if headless:
            env["LAIATH_HEADLESS_GOAL"] = "1"
        p = subprocess.run([sys.executable, os.path.join(HOOKS_DIR, hook)], input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                           capture_output=True, timeout=60, env=env)
        return p.returncode, p.stdout, p.stderr

    def test_conduct_hook_lessons_are_utf8_under_ascii_and_cp1252_r3_a2_5(self):
        # rule: K31
        for enc in ("ascii", "cp1252", "utf-8"):
            with tempfile.TemporaryDirectory() as base:
                hr = HookRunner(base, hook="option-pipeline-conduct.py")
                os.makedirs(hr.root)
                blk = {"v": 1, "id": "d-first", "subject": "pick the cache key", "lesson": self.TEXT, "revisit_trigger": "",
                       "tier": {"level": "T0"}, "chosen": "a", "alternatives": []}
                with open(os.path.join(hr.root, "ledger.jsonl"), "w", encoding="utf-8") as fh:
                    fh.write(json.dumps({"v": 1, "ts": "2026-10-20T00:00:00Z", "session_id": "sess-u", "lineage": "ld-" + "a" * 16,
                                         "decision": blk}, ensure_ascii=False) + "\n")
                rc, out, err = self.raw("option-pipeline-conduct.py",
                                        {"hook_event_name": "SessionStart", "session_id": "sess-u", "source": "startup"}, base, enc)
                self.assertEqual(rc, 0, (enc, err))
                self.assertEqual(err, b"", enc)
                ctx = json.loads(out.decode("utf-8"))["hookSpecificOutput"]["additionalContext"]
                self.assertIn(self.TEXT, ctx, enc)

    def test_stop_hook_quoted_non_ascii_sentence_under_ascii_stdout_r3_a2_5(self):
        for enc in ("ascii", "cp1252"):
            with tempfile.TemporaryDirectory() as base:
                msg = "Done with the work. Should I use the café → 日本 layout?"
                # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
                rc, out, err = self.raw("stop-gate.py",
                                        {"hook_event_name": "Stop", "session_id": "sess-u", "stop_hook_active": False,
                                         "transcript_path": None, "last_assistant_message": msg}, base, enc)
                self.assertEqual(rc, 0, (enc, err))
                self.assertEqual(err, b"", enc)
                o = json.loads(out.decode("utf-8"))
                self.assertEqual(o["decision"], "block", enc)
                self.assertIn("日本", o["reason"], enc)

    def test_auq_hook_non_ascii_question_under_ascii_stdout_r3_a2_5(self):
        ti = {"questions": [{"question": "Which layout %s do we pick?" % self.TEXT, "header": "Layout",
                             "options": [{"label": "A", "description": "x"}, {"label": "B", "description": "y"}], "multiSelect": False}]}
        for enc in ("ascii", "cp1252"):
            with tempfile.TemporaryDirectory() as base:
                rc, out, err = self.raw("option-pipeline-auq.py", {"hook_event_name": "PreToolUse", "tool_name": "AskUserQuestion",
                                                                   "session_id": "sess-u", "tool_input": ti}, base, enc)
                self.assertEqual(rc, 0, (enc, err))
                self.assertEqual(err, b"", enc)
                o = json.loads(out.decode("utf-8"))
                self.assertEqual(o["hookSpecificOutput"]["permissionDecision"], "deny", enc)

    def test_gate_hooks_reconfigure_stdout_as_well(self):
        # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
        for name in ("option-pipeline-auq.py", "stop-gate.py", "option-pipeline-conduct.py"):
            with open(os.path.join(HOOKS_DIR, name), encoding="utf-8") as fh:
                src = fh.read()
            self.assertIn("reconfigure(encoding=\"utf-8\"", src, name)


class SubagentCap(unittest.TestCase):
    def make(self, base, n):
        tp = os.path.join(base, "sess.jsonl")
        write_transcript(tp, [])
        d = os.path.join(base, "sess", "subagents")
        os.makedirs(d)
        now = time.time()
        for i in range(n):
            p = os.path.join(d, "agent-%04d.jsonl" % i)
            write_transcript(p, [TB._entry("assistant", [{"type": "tool_use", "id": "w%d" % i, "name": "Write",
                                                          "input": {"file_path": "/work/proj/f%d.txt" % i}}], i)])
            os.utime(p, (now - (n - i), now - (n - i)))              # higher index = newer
        return tp

    def test_newest_files_are_read_and_the_rest_reported_r3_a2_6(self):
        # rule: K31 K46
        with tempfile.TemporaryDirectory() as base:
            n = LIB.SUB_FILES_MAX + 5
            tp = self.make(base, n)
            sub = LIB.read_subagents(tp, {}, "/work/proj")
            self.assertEqual(sub["capped"], 5)
            self.assertEqual(len(sub["offsets"]), LIB.SUB_FILES_MAX)
            self.assertIn("agent-%04d.jsonl" % (n - 1), sub["offsets"])            # the newest is read
            self.assertNotIn("agent-0000.jsonl", sub["offsets"])                    # the oldest is the one dropped

    def test_under_the_cap_nothing_is_reported(self):
        with tempfile.TemporaryDirectory() as base:
            tp = self.make(base, 5)
            self.assertEqual(LIB.read_subagents(tp, {}, "/work/proj")["capped"], 0)

    def test_stop_hook_emits_the_subagent_cap_feature_r3_a2_6(self):
        with tempfile.TemporaryDirectory() as base:
            tp = self.make(base, LIB.SUB_FILES_MAX + 3)
            hr = HookRunner(base)
            payload = {"hook_event_name": "Stop", "session_id": "sess-cap", "transcript_path": tp, "stop_hook_active": False,
                       "last_assistant_message": "Done."}
            hr.run(payload, True)
            feats = [f for e in hr.events() for f in e.get("matched_features", [])]
            self.assertIn("subagent_cap:3", feats)


class BashParserBounds(unittest.TestCase):
    def test_hostile_commands_are_linear_r3_a2_7(self):
        # rule: K34 K46
        # A step bound, not a clock: the executed line events inside the library are counted, so the result is the same on
        # every host. Input 4n may cost at most 4 times the lines of input n plus a constant of 200 lines (every family
        # measures 3.9 to 4.0 times; a quadratic parser gives about 16 times and mutant D70 fails here).
        families = {
            "py-c-writes": lambda n: "python3 -c \"" + "open('a','w'); " * n + "\"",
            "quotes": lambda n: "echo " + "'" * (n * 8),
            "heredocs": lambda n: "cat <<E\n" * n,
            "py-heredoc": lambda n: "python3 - <<'E'\n" + "open(p, 'w')\n" * n + "E",
            "long-word": lambda n: "a" * (n * 20),
            "cd-chain": lambda n: "cd x; " * (n * 4),
            "parens": lambda n: "python3 -c \"" + "(" * (n * 8) + "\"",
            "subst": lambda n: "x=" + "$(" * n,
        }

        def lines(c):                      # deterministic: executed line events inside the library, not a clock (R4-RB-9)
            code_file = LIB.__file__
            n = [0]

            def tracer(frame, event, arg):
                if frame.f_code.co_filename != code_file:
                    return None
                def local(fr, ev, ar):
                    if ev == "line":
                        n[0] += 1
                    return local
                return local
            sys.settrace(tracer)
            try:
                LIB.bash_writes(c, "/work/proj")
            finally:
                sys.settrace(None)
            return n[0]

        for name, make in families.items():
            small_c, big_c = make(1000), make(4000)
            small, big = lines(small_c), lines(big_c)
            self.assertLessEqual(big, 4 * small + 200, "%s: %d lines at n, %d at 4n" % (name, small, big))

    def test_cd_chain_followed_by_a_write_is_linear_r4_ra_1(self):
        # rule: K34 K44
        # The tracked cwd of a `cd a;` chain is capped, so os.path.normpath never sees a growing path
        seen = []
        real = LIB.posixpath.normpath
        LIB.posixpath.normpath = lambda x: (seen.append(len(x)), real(x))[1]
        try:
            for n in (2000, 8000):
                del seen[:]
                LIB.bash_writes("cd a;" * n + "echo x > f", "/work/proj")
                self.assertLessEqual(sum(seen), 40 * 5 * n, (n, sum(seen)))
        finally:
            LIB.posixpath.normpath = real

    def test_python_literal_targets_resolve_against_the_tracked_cwd_r3_a1_2(self):
        # rule: K34
        paths = lambda c: sorted(p for p, _ in LIB.bash_writes(c, "/work/proj")[0])
        self.assertEqual(paths("cd sub && python3 -c \"open('f.txt','w').write('x')\""), ["/work/proj/sub/f.txt"])
        self.assertEqual(paths("cd sub\npython3 - <<'EOF'\nopen('g.txt','w')\nEOF"), ["/work/proj/sub/g.txt"])
        self.assertEqual(paths("cd a && cd b && python3 -c \"open('f','w')\"; cd /x && python3 -c \"open('h','w')\""),
                         ["/work/proj/a/b/f", "/x/h"])
        self.assertEqual(paths("python3 -c \"open('f.txt','w')\""), ["/work/proj/f.txt"])


class EventClamps(unittest.TestCase):
    def test_make_event_never_carries_an_out_of_schema_value_r3_a1_3(self):
        # rule: K46
        ev = LIB.make_event("sess-a", "Stop", "S3", "allow", "none", lineage_id="not-a-lineage", tier="T9", n_options=10 ** 9)
        self.assertIsNone(ev["lineage_id"])
        self.assertIsNone(ev["tier"])
        self.assertLessEqual(ev["n_options"], 64)
        self.assertEqual(LIB.check_event(ev), [])
        ev = LIB.make_event("sess-a", "Stop", "S3", "allow", "none", lineage_id="ld-" + "a" * 16, tier="T1", n_options=2)
        self.assertEqual((ev["lineage_id"], ev["tier"], ev["n_options"]), ("ld-" + "a" * 16, "T1", 2))

    def test_stop_hook_event_from_a_block_with_a_hostile_lineage_and_tier_stays_valid_r3_a1_3(self):
        with tempfile.TemporaryDirectory() as base:
            hr = HookRunner(base)
            blk = {"v": 1, "id": "d-hostile", "subject": "s", "lineage_id": "x" * 500, "tier": {"level": "T7" * 80}}
            text = "Done.\n\n```decision-json\n" + json.dumps(blk) + "\n```"
            tr = [TB._entry("user", "Go.", 0), TB._entry("assistant", [{"type": "text", "text": text}], 1)]
            tp = os.path.join(base, "t.jsonl")
            write_transcript(tp, tr)
            hr.run({"hook_event_name": "Stop", "session_id": "sess-h", "transcript_path": tp, "stop_hook_active": False,
                    "last_assistant_message": text}, True)
            evs = hr.events()
            self.assertTrue(evs)
            for e in evs:
                self.assertEqual(LIB.check_event(e), [], e)
                self.assertIn(e["tier"], (None, "T0", "T1", "T2"))


class ValidatorFaultAndEscalation(unittest.TestCase):
    def test_validator_fault_is_a_hook_error_and_an_event_r3_a1_1(self):
        # rule: F10
        with tempfile.TemporaryDirectory() as base:
            hr = HookRunner(base)
            b = TB.build("I1", "valid")
            payload = dict(b["payload"])
            payload["stop_hook_active"] = False
            payload["transcript_path"] = hr.transcript(b["transcript"])
            write_ref = __import__("_testkit_option_pipeline").write_ref_records
            write_ref(hr.root, b, payload["session_id"])
            # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
            rc, out, err = hr.run(payload, True, {"LAIATH_HOOK_FAULT": "stop-gate.validator"})
            self.assertEqual(rc, 0)
            # HOOK-CHANGE-TRIAGE hook-message-contract: stop-gate.py sends the validator-fault HOOK-ERROR text to _hook_errors.record_note, not stdout;
            # failure was "HOOK-ERROR stop-gate not found in systemMessage ''"; verdict: TEST-WRONG;
            # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode HOOK-ERROR deny prints), stop-gate.py:313-318; action: test edited (stdout silent; the error event below stays).
            self.assertIsNone(out)
            outs = [e["outcome"] for e in hr.events()]
            self.assertIn("error:validator", outs)
            for e in hr.events():
                self.assertEqual(LIB.check_event(e), [], e)

    def test_s4_sets_escalated_to_user_from_the_decision_r3_a1_4(self):
        # rule: K31 K46
        for flag in (True, False):
            with tempfile.TemporaryDirectory() as base:
                hr = HookRunner(base)
                b = TB.build("I1", "valid")
                blk = dict(b["decision_blocks"][0], lesson="prefer renaming in place when callers are few", escalated_to_user=flag,
                           **({"user_only_reason": "credential"} if flag else {}))
                text = "Done.\n\n```decision-json\n" + json.dumps(blk) + "\n```"
                tr = list(b["transcript"])
                tr[-1] = dict(tr[-1], message={"role": "assistant", "content": [{"type": "text", "text": text}]})
                payload = dict(b["payload"], last_assistant_message=text, stop_hook_active=False,
                               transcript_path=hr.transcript(tr))
                __import__("_testkit_option_pipeline").write_ref_records(hr.root, b, payload["session_id"])
                hr.run(payload, True)
                s4 = [e for e in hr.events() if e["stage"] == "S4" and not str(e.get("outcome") or "").startswith("ledger:")]   # witness events apart
                self.assertEqual(len(s4), 1)
                self.assertIs(s4[0]["escalated_to_user"], flag)


class CommandText(unittest.TestCase):
    def test_auto_decide_step_4b_says_what_a_subagent_does_r3_a4_2(self):
        # rule: K43
        with open(os.path.join(REPO_ROOT, ".claude", "commands", "laiath", "auto-decide.md"), encoding="utf-8") as fh:
            flat = " ".join(fh.read().split())
        i = flat.index("4b")
        seg = flat[i:i + 3000]
        self.assertIn("subagent", seg)
        self.assertIn("A subagent cannot run it", seg)
        self.assertIn("returns the option set", seg)
        self.assertIn("to its parent", seg)


class StopHookActiveChain(unittest.TestCase):
    def test_a_second_stop_with_stop_hook_active_is_still_checked_but_bounded_k45(self):
        # rule: K45
        with tempfile.TemporaryDirectory() as base:
            hr = HookRunner(base)
            p = {"hook_event_name": "Stop", "session_id": "sess-k45", "stop_hook_active": False, "transcript_path": None,
                 "last_assistant_message": "Which approach should I take for the cache?"}
            rc, out, err = hr.run(p, True)
            self.assertEqual(out["decision"], "block")
            p2 = dict(p, stop_hook_active=True)                                     # the platform re-stops after our block
            rc, out2, err = hr.run(p2, True)
            self.assertIsNone(out2)                                                 # one re-stop per block: the chain flag releases it
            st = hr.state("sess-k45")
            self.assertLessEqual(st["session"]["stop_blocks"], LIB.STOP_SESSION_CAP)


class FaultPointsAreDocumented(unittest.TestCase):
    def test_every_fault_point_in_the_option_pipeline_sources_is_in_design_section_10_2_r3_a1_8(self):
        import glob
        import re
        doc_paths = [os.path.join(REPO_ROOT, "docs", "harness", "option-pipeline-v2.md")] + sorted(
            glob.glob(os.path.join(REPO_ROOT, "docs", "harness", "modules", "option-pipeline-v2-*.md"))
        )
        design = "\n\n".join(open(p, encoding="utf-8").read() for p in doc_paths)
        start = design.index("additional fault points let tests inject faults")
        sec = design[start:design.index("\n", start)]
        found = set()
        for name in ("option-pipeline-auq.py", "stop-gate.py", "option-pipeline-conduct.py", "_option_pipeline.py"):
            with open(os.path.join(HOOKS_DIR, name), encoding="utf-8") as fh:
                src = fh.read()
            found.update("NAME." + m for m in re.findall(r'fault_point\(NAME \+ "\.([a-z]+)"\)', src))
            # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the validator fault point of the Stop hook is `stop-gate.validator`; failure was "6 not greater than or equal to 7"; verdict: TEST-WRONG; evidence: _option_pipeline.py fault_point("stop-gate.validator"); action: pattern accepts the new id, count and doc check kept.
            found.update(re.findall(r'fault_point\("((?:option-pipeline-[a-z]+|stop-gate)\.[a-z]+)"\)', src))
        self.assertGreaterEqual(len(found), 7, found)          # .state .lock .transcript .subagents .text .ledger and the validator
        for f in sorted(found):
            self.assertIn("`%s`" % f if f.startswith("NAME") else "`%s`" % f, sec, "fault point %s is not documented in section 10.2" % f)

    def test_the_subagents_fault_point_allows_with_an_error_event_r3_a1_8(self):
        with tempfile.TemporaryDirectory() as base:
            hr = HookRunner(base)
            tp = os.path.join(base, "t.jsonl")
            with open(tp, "w") as fh:
                fh.write(json.dumps({"type": "user", "message": {"role": "user", "content": "hi"}, "uuid": "u1"}) + "\n")
            p = {"hook_event_name": "Stop", "session_id": "sess-subf", "stop_hook_active": False, "transcript_path": tp,
                 "last_assistant_message": "Which approach should I take for the cache?"}
            # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
            rc, out, err = hr.run(p, True, {"LAIATH_HOOK_FAULT": "stop-gate.subagents"})
            self.assertEqual(rc, 0)
            # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
            # failure was "TypeError: NoneType is not subscriptable (out["systemMessage"])"; verdict: TEST-WRONG;
            # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
            self.assertIsNone(out)
            self.assertEqual(len(open_faults(hr, "stop-gate")), 1)
            self.assertTrue(open_faults(hr, "stop-gate")[0]["injected"])
            ev = [e for e in hr.events() if e.get("stage") == "S3"]
            self.assertEqual(ev[0]["released_by"], "error")


class S5ThirdPerson(unittest.TestCase):
    def test_would_and_will_the_user_questions_are_blocked_headless_r3_a1_9(self):
        # rule: P5.5-rule
        for i, q in enumerate(("Would the user prefer the cache in memory or on disk?", "Will the user accept a breaking rename here?")):
            with tempfile.TemporaryDirectory() as base:
                hr = HookRunner(base)
                p = {"hook_event_name": "Stop", "session_id": "sess-s5-%d" % i, "stop_hook_active": False, "transcript_path": None,
                     "last_assistant_message": "Notes done.\n" + q}
                rc, out, err = hr.run(p, True)
                self.assertEqual((out or {}).get("decision"), "block", q)
                self.assertIsNotNone(REF.s5_match(q), q)


class LockProtocol(unittest.TestCase):
    """Atomic stale-lock break, release only of our own lock, and a monotonic stamp against clock steps."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="oplock")
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        os.makedirs(os.path.join(self.tmp, "gate"))
        self.path = LIB.lock_path(self.tmp, "s1")

    def _age(self, path, secs):
        t = time.time() - secs
        os.utime(path, (t, t))

    def test_stale_lock_is_broken_and_a_fresh_replacement_is_put_back_r4_ra_4(self):
        # rule: K42 P7.3-lock-break
        open(self.path, "w").close()
        self._age(self.path, 60)
        real_rename = os.rename
        fresh = []

        def swap(a, b):                    # another hook breaks the stale lock and takes a new one before our rename
            if a == self.path and not fresh:
                os.unlink(a)
                fd = os.open(a, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, LIB._lock_token_line())
                os.close(fd)
                fresh.append(os.lstat(a).st_ino)
            return real_rename(a, b)
        os.rename = swap
        try:
            self.assertIsNone(LIB._break_stale_lock(self.path))
        finally:
            os.rename = real_rename
        self.assertTrue(os.path.exists(self.path), "the live lock was deleted")
        self.assertEqual(os.lstat(self.path).st_ino, fresh[0])
        self.assertEqual([f for f in os.listdir(os.path.join(self.tmp, "gate")) if ".x" in f], [])

    def test_stale_lock_without_interference_is_broken_r3_a2_1(self):
        # rule: K42
        open(self.path, "w").close()
        self._age(self.path, 60)
        self.assertGreaterEqual(LIB._break_stale_lock(self.path), 59)
        self.assertFalse(os.path.exists(self.path))
        os.mkdir(self.path)
        self._age(self.path, 60)
        self.assertIsNotNone(LIB._break_stale_lock(self.path))
        self.assertFalse(os.path.exists(self.path))

    def test_holder_does_not_unlink_a_lock_that_is_no_longer_its_own_r4_ra_4(self):
        # rule: K42
        with LIB.locked(self.tmp, "s1"):
            os.unlink(self.path)                          # broken as stale by someone, then taken again
            with open(self.path, "w") as f:
                f.write("other\n")
            other = os.lstat(self.path).st_ino
        self.assertTrue(os.path.exists(self.path))
        self.assertEqual(os.lstat(self.path).st_ino, other)

    def _spy_rename(self):
        real, seen = os.rename, []

        def spy(a, b):
            seen.append(a)
            return real(a, b)
        os.rename = spy
        self.addCleanup(lambda: setattr(os, "rename", real))
        return seen

    def test_release_never_moves_a_foreign_lock_aside_r4_ra_4(self):
        # rule: K42
        seen = self._spy_rename()
        with LIB.locked(self.tmp, "s1"):
            keep = os.open(self.path, os.O_RDONLY)        # an open handle stops the file system from giving the old inode number to the new file
            self.addCleanup(os.close, keep)
            os.unlink(self.path)
            with open(self.path, "w") as f:
                f.write("other\n")
        self.assertNotIn(self.path, seen, "the holder touched a lock that is not its own")

    def test_a_busy_breaker_mutex_means_no_break_r4_ra_4(self):
        # rule: K42
        open(self.path, "w").close()
        self._age(self.path, 60)
        open(self.path + ".brk", "w").close()                 # another breaker is working
        seen = self._spy_rename()
        self.assertIsNone(LIB._break_stale_lock(self.path))
        self.assertTrue(os.path.exists(self.path))
        self.assertNotIn(self.path, seen)
        self._age(self.path + ".brk", 60)                     # a breaker that crashed: its mutex is broken, the next call breaks
        self.assertIsNone(LIB._break_stale_lock(self.path))
        self.assertFalse(os.path.exists(self.path + ".brk"))
        self.assertIsNotNone(LIB._break_stale_lock(self.path))
        self.assertFalse(os.path.exists(self.path))

    def test_the_lock_is_examined_again_under_the_breaker_mutex_r4_ra_4(self):
        # rule: K42
        open(self.path, "w").close()
        self._age(self.path, 60)
        real_open, seen = os.open, self._spy_rename()

        def swap(p, flags, *a):
            fd = real_open(p, flags, *a)
            if p == self.path + ".brk":                         # another breaker finished and a live lock was taken
                os.unlink(self.path)
                f = real_open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(f, LIB._lock_token_line())
                os.close(f)
            return fd
        os.open = swap
        try:
            self.assertIsNone(LIB._break_stale_lock(self.path))
        finally:
            os.open = real_open
        self.assertTrue(os.path.exists(self.path))
        self.assertNotIn(self.path, seen, "a lock that was no longer stale was moved aside")
        self.assertFalse(os.path.exists(self.path + ".brk"))

    def test_a_backwards_clock_step_does_not_make_a_live_lock_look_stale_r4_ra_4(self):
        # rule: K42 P7.3-lock-clock
        with LIB.locked(self.tmp, "s1"):
            t = time.time() + 3600                        # wall clock stepped back one hour: the lock is dated in the future
            os.utime(self.path, (t, t))
            self.assertIsNone(LIB._break_stale_lock(self.path))
            self.assertTrue(os.path.exists(self.path))
            t = time.time() - 3600                        # or forward
            os.utime(self.path, (t, t))
            self.assertIsNone(LIB._break_stale_lock(self.path))

    def test_forged_and_expired_locks_are_still_broken_r4_ra_4(self):
        # rule: K42
        t = time.time() + 3600
        for body in (b"", b"junk", ("%d aa %d\n" % (os.getpid(), time.monotonic_ns() - 60 * 10**9)).encode(),
                     ("%d aa %d\n" % (os.getpid(), time.monotonic_ns() + 3600 * 10**9)).encode()):
            with open(self.path, "wb") as f:
                f.write(body)
            os.utime(self.path, (t, t))
            self.assertIsNotNone(LIB._break_stale_lock(self.path), body)
            self.assertFalse(os.path.exists(self.path))

    def test_concurrent_holders_exclude_each_other_and_a_stale_lock_is_broken_once_r4_ra_4(self):
        # rule: K42
        import threading
        open(self.path, "w").close()
        self._age(self.path, 60)                          # a stale lock every thread races to break
        state = {"in": 0, "max": 0, "count": 0, "breaks": 0, "err": []}
        guard = threading.Lock()
        n_threads, rounds = 8, 25

        def work():
            for _ in range(rounds):
                try:
                    with LIB.locked(self.tmp, "s1", timeout_ms=20000,
                                    on_break=lambda a: state.__setitem__("breaks", state["breaks"] + 1)):
                        with guard:
                            state["in"] += 1
                            state["max"] = max(state["max"], state["in"])
                        v = state["count"]
                        time.sleep(0.0005)
                        state["count"] = v + 1
                        with guard:
                            state["in"] -= 1
                except Exception as e:                    # noqa: BLE001
                    state["err"].append(repr(e))
        ts = [threading.Thread(target=work) for _ in range(n_threads)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        self.assertEqual(state["err"], [])
        self.assertEqual(state["max"], 1, "two holders were inside the critical section")
        self.assertEqual(state["count"], n_threads * rounds)
        self.assertEqual(state["breaks"], 1, "the stale lock was broken more than once")
        self.assertFalse(os.path.exists(self.path))

    def test_concurrent_processes_exclude_each_other_r4_ra_4(self):
        # rule: K42
        counter = os.path.join(self.tmp, "counter")
        with open(counter, "w") as f:
            f.write("0")
        open(self.path, "w").close()
        self._age(self.path, 60)
        code = (
            "import sys, time, importlib.util\n"
            "spec = importlib.util.spec_from_file_location('lib', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            "for _ in range(15):\n"
            "    with m.locked(sys.argv[2], 's1', timeout_ms=30000):\n"
            "        v = int(open(sys.argv[3]).read()); time.sleep(0.001); open(sys.argv[3], 'w').write(str(v + 1))\n")
        procs = [subprocess.Popen([sys.executable, "-c", code, os.path.join(HOOKS_DIR, "_option_pipeline.py"), self.tmp, counter])
                 for _ in range(4)]
        for pr in procs:
            self.assertEqual(pr.wait(120), 0)
        self.assertEqual(int(open(counter).read()), 60)
        self.assertFalse(os.path.exists(self.path))


class ProtectedPathBash(unittest.TestCase):
    """K44 through the real hook (the exhaustive matrix is `tests/test_protected_path_gate.py`)."""

    def verdict(self, cmd):
        env = dict(os.environ, CLAUDE_PROJECT_DIR="/work/laiath")
        env.pop("LAIATH_HEADLESS_GOAL", None)
        p = subprocess.run([sys.executable, os.path.join(HOOKS_DIR, "protected-path-gate.py")],
                           input=json.dumps({"tool_name": "Bash", "agent_type": "implement", "tool_input": {"command": cmd}}).encode(),
                           capture_output=True, timeout=30, env=env)
        out = p.stdout.decode().strip()
        return json.loads(out).get("hookSpecificOutput", {}).get("permissionDecision") if out else None

    def test_writers_on_hook_owned_state_are_denied_and_reads_that_name_a_writer_are_not_r3_a2_1_r3_a2_2(self):
        # rule: K44
        o = ".laiath/.option-pipeline"
        for cmd in ("touch %s/gate/s.lock" % o, "mkdir %s/gate/s.lock" % o, "install -m 644 x %s/gate/s.json" % o,
                    "rsync -a x/ %s/gate/" % o, "cd %s/records && touch ../gate/s.lock" % o):
            self.assertEqual(self.verdict(cmd), "deny", cmd)
        for cmd in ("grep -c cp %s/ledger.jsonl" % o, "grep -n mkdir %s/events.jsonl" % o, "touch %s/records/a.json" % o):
            self.assertNotEqual(self.verdict(cmd), "deny", cmd)


if __name__ == "__main__":
    unittest.main()
