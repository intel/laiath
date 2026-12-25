#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the option-pipeline library `_option_pipeline.py` (design v2, plan tasks T5, T7, T10).

The library must reproduce `fixtures/reference_impl.py` on the golden lineage, the 18 denials and the synthetic
cases, keep release rules reachable, validate decision-json and pipeline records exactly as
`.laiath/schemas/option-pipeline/check_schemas.py` does (parity), resolve `pipeline_ref`, write events with every
schema field, and derive the Stop analysis from transcripts built by `fixtures/transcript_builder.py`.

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_lib.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_option_pipeline_lib.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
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
    CHK, FX, LIB, REF, SCHEMA_DIR, TB, fx, valid_record, write_record, write_ref_records)


def _is_h(case):
    return case["env"].get("LAIATH_HEADLESS_GOAL") == "1" or "agent_id" in case["payload"]


class GoldenAndReference(unittest.TestCase):
    def test_stopwords_pinned(self):
        g = fx("golden_lineage.json")
        self.assertEqual(LIB.STOPWORDS_SHA256, g["stopwords_sha256"])
        self.assertEqual(len(LIB.STOPWORDS), g["stopword_count"])
        self.assertEqual(LIB.STOPWORDS, REF.STOPWORDS)

    def test_golden_lineage_hashes_and_tokens(self):
        for c in fx("golden_lineage.json")["cases"]:
            self.assertEqual(LIB.lineage_id(c["tool_input"]), c["lineage_id"], c["id"])
            toks = [LIB.token_set(q["header"] + " " + q["question"]) for q in c["tool_input"]["questions"]]
            self.assertEqual(toks, c["tokens"], c["id"])

    def test_block_hash_matches_the_pinned_golden_values(self):
        # design 5.3 defines the block hash; the golden values were computed with sha256sum on the canonical text, so
        # neither the library nor the reference is its own oracle
        cases = fx("golden_lineage.json")["block_hashes"]
        self.assertGreaterEqual(len(cases), 7)
        for c in cases:
            self.assertEqual(hashlib.sha256(c["canonical_text"].encode("utf-8")).hexdigest()[:8], c["hash8"], c["id"])
            self.assertEqual(REF.canonical_json(c["value"]), c["canonical_text"], c["id"])
            self.assertEqual(REF.block_hash8(c["value"]), c["hash8"], c["id"])
            self.assertEqual(LIB.hash8(c["value"]), c["hash8"], c["id"])
        self.assertEqual(len(REF.block_hash8("x")), 8)

    def test_self_decision_sentence_and_record_names(self):
        g = fx("golden_lineage.json")
        for s in g["self_decision_lineage"]:
            self.assertEqual(LIB.decision_lineage(s["subject"]), s["ld"])
        for s in g["sentence_keys"]:
            self.assertEqual(LIB.sentence_key(s["sentence"]), s["key"])
        for r in g["record_filenames"]:
            self.assertEqual(LIB.record_filename(r["lineage"], r["record_id"]), r["file"])
        self.assertIsNone(LIB.decision_lineage("the of and"))

    def test_eighteen_denials_match_reference(self):
        for c in fx("auq_denials.json")["cases"]:
            t = c["tool_input"]
            self.assertEqual(LIB.classify(t), REF.classify(t), c["id"])
            self.assertEqual(LIB.classify(t), c["class"]["value"], c["id"])
            self.assertEqual(LIB.tier_hint(t), REF.tier_hint(t), c["id"])
            self.assertEqual(LIB.lineage_id(t), c["lineage_v1"]["id"], c["id"])

    def test_synthetic_classes_match_reference(self):
        for c in fx("synthetic_auq.json")["cases"]:
            self.assertEqual(LIB.classify(c["payload"]["tool_input"]), c["class"], c["id"])

    def test_hostile_tool_input_shapes_do_not_raise(self):
        for bad in (None, [], {"questions": None}, {"questions": [None, 3]}, {"questions": [{"options": "x"}]}):
            LIB.classify(bad)
            LIB.tier_hint(bad)
            LIB.lineage_id(bad)

    def test_s5_matches_reference_on_all_quotes_and_samples(self):
        texts = [x["quoted_text"] for x in fx("stop_firings.json")["firings"]]
        texts += ["Done. All tests pass.", "```\nWhich one should I pick?\n```\nDone.", "Is the build green?",
                  "Summary above.\n- Should I proceed with the merge?", "Which one?\n" + "\n".join("line %d" % i for i in range(8)),
                  "Does the user exist in the table?", "Do they want the long form?", "1. Which approach should I take?**"]
        for t in texts:
            self.assertEqual(LIB.s5_match(t), REF.s5_match(t), t)
        by = {x["id"]: x for x in fx("stop_firings.json")["firings"]}
        for fid, f in by.items():
            m = LIB.s5_match(f["quoted_text"])
            self.assertEqual(m is not None, f["s5_regex_on_quote"]["match"], fid)
            if m:
                self.assertEqual(LIB.sentence_key(m), f["s5_regex_on_quote"]["sentence_key"], fid)

    def test_s5_known_miss_decision_section_without_a_question_mark(self):
        # rule: K51
        # K51 T-P7-3 (G54): a decision section without a question mark is a documented miss, covered by the text rule of the
        # option command and the worker dispatch template, not by S5. The matcher is widened only for an explicit request for the
        # user's confirmation ("Please confirm", "Your confirmation needed", "Needed from you"; see test_confirmation_wording_s5.py).
        missed = ["Decision needed from the owner:\n- Option A keeps the cache on disk.\n- Option B moves it to memory.",
                  "Let me know which layout you prefer."]
        for t in missed:
            self.assertIsNone(LIB.s5_match(t), t)
            self.assertEqual(LIB.s5_match(t), REF.s5_match(t), t)
        widened = "Owner decision needed: which cache layout to use. Please confirm."
        self.assertIsNotNone(LIB.s5_match(widened))
        self.assertEqual(LIB.s5_match(widened), REF.s5_match(widened))
        self.assertIsNotNone(LIB.s5_match("Owner decision needed.\nWhich cache layout should I use?"))

    def test_s5_consent_forms_and_curly_closing_quotes(self):
        # rule: K51
        # and (laiath live reruns): a consent question has no listed choice word, and a curly closing quote
        # hid the question mark from the line-end class; both let a prose question pass S5.
        hits = ["May I go ahead with a cap of 3?", "Can I go ahead with a cap of 3?", "Could I use a cap of 3?", "Is it ok to use a cap of 3?",
                "Is it okay to use a cap of 3?", "Is it fine to use a cap of 3?", "Should I use a cap of 3?\u201d", "Should I use a cap of 3?\u2019",
                "Which cap do you want, 3 or 5?\u201d)", "- May I proceed?"]
        for t in hits:
            self.assertIsNotNone(LIB.s5_match(t), t)
            self.assertEqual(LIB.s5_match(t), REF.s5_match(t), t)
        misses = ["I may increase the cap to 3.", "You can improve it by lowering the cap?", "It is fine to use a cap of 3.", "Is it finest to use a cap?",
                  "The cap is 3 (may i be wrong?) and we proceed."]
        for t in misses:
            self.assertIsNone(LIB.s5_match(t), t)
            self.assertEqual(LIB.s5_match(t), REF.s5_match(t), t)

    def test_tier_floor(self):
        # rule: K49
        self.assertEqual(LIB.tier_floor("R0", "B1"), "T0")
        self.assertEqual(LIB.tier_floor("R1", "B1"), "T1")
        self.assertEqual(LIB.tier_floor("R0", "B2"), "T1")
        self.assertEqual(LIB.tier_floor("R2", "B1"), "T2")
        self.assertEqual(LIB.tier_floor("R0", "B3"), "T2")


class SchemaParity(unittest.TestCase):
    def test_embedded_schemas_equal_the_files(self):
        for name in ("decision-json", "pipeline-record", "event"):
            with open(os.path.join(SCHEMA_DIR, name + ".schema.json"), encoding="utf-8") as fh:
                self.assertEqual(LIB.SCHEMAS[name], json.load(fh), name)

    def test_samples_give_the_same_verdicts_and_errors_as_check_schemas(self):
        for name in ("decision-json", "pipeline-record", "event"):
            with open(os.path.join(SCHEMA_DIR, "samples", name + ".samples.json"), encoding="utf-8") as fh:
                samples = json.load(fh)
            with open(os.path.join(SCHEMA_DIR, name + ".schema.json"), encoding="utf-8") as fh:
                schema = json.load(fh)
            for inst in samples["valid"]:
                self.assertEqual(LIB.check(inst, name), [], name)
                self.assertEqual(CHK.check(inst, schema, schema, name + ".schema.json"), [])
            for item in samples["invalid"]:
                mine = LIB.check(item["instance"], name)
                theirs = CHK.check(item["instance"], schema, schema, name + ".schema.json")
                self.assertEqual(mine, theirs, item["why"])
                self.assertTrue(any(item["expect"] in e for e in mine), item["why"])

    def test_semantic_functions_equal_check_schemas(self):
        with open(os.path.join(SCHEMA_DIR, "samples", "decision-json.samples.json"), encoding="utf-8") as fh:
            s = json.load(fh)
        def outcome(fn, inst):                      # a function that raises must raise the same exception type in both
            try:
                return ("result", fn(inst))
            except Exception as e:                  # noqa: BLE001 - compared, never swallowed
                return ("raised", type(e).__name__)
        compared = 0
        for inst in s["valid"] + [i["instance"] for i in s["invalid"]]:
            if isinstance(inst, dict) and isinstance(inst.get("alternatives"), list) and isinstance(inst.get("tier"), dict):
                mine, theirs = outcome(LIB.semantic_decision, inst), outcome(CHK.semantic_decision, inst)
                self.assertEqual(mine, theirs, inst)
                compared += mine[0] == "result"
        self.assertGreater(compared, 0, "no sample reached both semantic functions: the comparison would pass vacuously")
        self.assertGreaterEqual(compared, 3)

    def test_unsupported_keyword_raises(self):
        with self.assertRaises(ValueError):
            LIB.validate(1, {"oneOf": []}, {})

    def test_every_decision_block_of_the_fixtures_validates(self):
        for cid in ("I%d" % i for i in range(1, 8)):
            b = TB.build(cid, "valid")
            for blk in b["decision_blocks"]:
                self.assertEqual(LIB.check_decision(blk), ([], []), cid)
        for name in TB.SPECIAL:
            for blk in TB.build_special(name)["decision_blocks"]:
                self.assertEqual(LIB.check_decision(blk), ([], []), name)
        self.assertEqual(LIB.check_decision(json.loads(LIB.EXAMPLE_BLOCK)), ([], []))

    def test_v3_v4_partition(self):
        blk = json.loads(LIB.EXAMPLE_BLOCK)
        low = copy.deepcopy(blk)
        low["tier"].update(reversibility="R2", blast="B3")
        v3, v4 = LIB.check_decision(low)
        self.assertEqual(v3, [])
        self.assertTrue(v4 and "V4" in v4[0])
        bad = copy.deepcopy(blk)
        bad["chosen"] = "nope"
        v3, v4 = LIB.check_decision(bad)
        self.assertTrue(any("chosen" in e for e in v3))
        miss = copy.deepcopy(blk)
        miss["tier"].update(level="T1", reversibility="R1", blast="B2")
        v3, v4 = LIB.check_decision(miss)
        self.assertTrue(any("pipeline_ref" in e for e in v3))

    def test_event_samples_and_semantics(self):
        ev = LIB.make_event("sess-1", "Stop", "S6", "allow", "none", headless=True, decision_records=2)
        self.assertEqual(LIB.check_event(ev), [])
        bad = LIB.make_event("sess-1", "Stop", "S6", "allow", "none", headless=True)  # decision_records missing
        self.assertTrue(LIB.check_event(bad))


class RecordsResolution(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.addCleanup(self.tmp.cleanup)

    def test_pipeline_ref_resolves_valid_record_of_same_session(self):
        write_record(self.root, valid_record("pr-abc-1", "sess-a"))
        self.assertTrue(LIB.resolve_pipeline_ref(self.root, "pr-abc-1", "sess-a"))

    def test_pipeline_ref_rejections(self):
        write_record(self.root, valid_record("pr-other-1", "sess-b"))
        self.assertFalse(LIB.resolve_pipeline_ref(self.root, "pr-other-1", "sess-a"))      # another session
        self.assertFalse(LIB.resolve_pipeline_ref(self.root, "pr-missing-1", "sess-a"))    # no file
        bad = valid_record("pr-bad-1", "sess-a", tier="T2")
        bad["reviews"] = bad["reviews"][:1]
        write_record(self.root, bad)
        self.assertFalse(LIB.resolve_pipeline_ref(self.root, "pr-bad-1", "sess-a"))        # invalid record
        write_record(self.root, valid_record("pr-junk-1", "sess-a"), raw="{not json")
        self.assertFalse(LIB.resolve_pipeline_ref(self.root, "pr-junk-1", "sess-a"))
        self.assertFalse(LIB.resolve_pipeline_ref(self.root, "../etc", "sess-a"))           # shape guard
        self.assertFalse(LIB.resolve_pipeline_ref(self.root, None, "sess-a"))

    def test_scan_limit_counts_matching_entries_not_listed_entries(self):
        # R3-A2-3: 60 entries that do not match the lookup never use up the limit of 50 matches, whatever the listing order
        d = os.path.join(self.root, "records")
        os.makedirs(d)
        for i in range(60):
            open(os.path.join(d, "a%03d__x.json" % i), "w").close()
        write_record(self.root, valid_record("pr-late-1", "sess-a"))
        self.assertTrue(LIB.resolve_pipeline_ref(self.root, "pr-late-1", "sess-a"))

    def test_lineage_record_needs_lineage_session_and_validity(self):
        lin = "lq-0123456789abcdef"
        write_record(self.root, valid_record("pr-q-1", "sess-a", lineage=lin), lineage=lin)
        self.assertEqual(LIB.find_lineage_record(self.root, lin, "sess-a"), "pr-q-1")
        self.assertIsNone(LIB.find_lineage_record(self.root, lin, "sess-b"))
        self.assertIsNone(LIB.find_lineage_record(self.root, "lq-ffffffffffffffff", "sess-a"))
        write_record(self.root, valid_record("pr-q-2", "sess-a"), lineage="lq-aaaaaaaaaaaaaaaa")  # file name lineage, no field
        self.assertIsNone(LIB.find_lineage_record(self.root, "lq-aaaaaaaaaaaaaaaa", "sess-a"))
        self.assertIsNone(LIB.find_lineage_record(self.root, None, "sess-a"))


class StateAndLock(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.addCleanup(self.tmp.cleanup)
        os.makedirs(os.path.join(self.root, "gate"))

    def test_session_id_cases(self):
        for c in fx("synthetic_auq.json")["session_id_cases"]:
            self.assertEqual(LIB.valid_session_id(c["value"]), c["valid"], repr(c["value"]))

    def test_lock_cases_fixture_matches_the_lock_protocol(self):
        # synthetic_auq.json lock_cases: a fresh planted lock times out untouched, a lock left by a crash is broken (K42)
        for c in fx("synthetic_auq.json")["lock_cases"]:
            path = LIB.lock_path(self.root, "sess-" + c["id"].lower())
            open(path, "w").close()
            t = time.time() - c["lock_age_s"]
            os.utime(path, (t, t))
            seen = []
            if c["outcome"] == "timeout":
                with self.assertRaises(LIB.LockError):
                    with LIB.locked(self.root, "sess-" + c["id"].lower(), timeout_ms=60, on_break=seen.append):
                        pass
                self.assertEqual(seen, [], c["id"])
                self.assertEqual(os.stat(path).st_mtime, t, c["id"])
            else:
                with LIB.locked(self.root, "sess-" + c["id"].lower(), timeout_ms=60, on_break=seen.append):
                    pass
                self.assertEqual(len(seen), 1, c["id"])
                self.assertGreaterEqual(seen[0], c["lock_age_s"] - 5, c["id"])

    def test_effective_session_id(self):
        self.assertEqual(LIB.effective_session_id({"session_id": "s-1"}), "s-1")
        self.assertEqual(LIB.effective_session_id({"session_id": "", "agent_id": "agent-c3"}), "a-agent-c3")
        self.assertEqual(LIB.effective_session_id({"session_id": "s-1", "agent_id": "x"}), "s-1")  # agent never overrides
        self.assertIsNone(LIB.effective_session_id({"session_id": "../x"}))
        self.assertIsNone(LIB.effective_session_id({"session_id": "../x", "agent_id": "a/b"}))
        self.assertIsNone(LIB.effective_session_id({}))

    def test_state_cases(self):
        expect_invalid = {"S-unparsable", "S-wrong-v", "S-string-counter", "S-bool-counter", "S-negative-counter",
                          "S-huge-counter", "S-lineage-not-object"}
        for c in fx("synthetic_auq.json")["state_cases"]:
            if c["state_file"] is None:
                st, status = LIB.read_state(self.root, "sess-none")
                self.assertEqual(status, "missing")
                self.assertEqual(st, LIB.empty_state())
                continue
            with open(LIB.state_path(self.root, "sess-x"), "w", encoding="utf-8") as fh:
                fh.write(c["state_file"])
            st, status = LIB.read_state(self.root, "sess-x")
            self.assertEqual(status == "invalid", c["id"] in expect_invalid, c["id"])
            if status == "ok":
                self.assertEqual(st["scope"], {"marker": None, "tool_use_total": 0, "subagent_returns_total": 0,
                                       "sub_offsets": {}, "ret_decision": False, "prose_total": 0, "choice_total": 0,
                                       "ledger_pos": 0})
            with open(LIB.state_path(self.root, "sess-x"), encoding="utf-8") as fh:
                self.assertEqual(fh.read(), c["state_file"])  # never overwritten by a read

    def test_scope_validity_rules(self):
        st = LIB.empty_state()
        self.assertEqual(LIB.validate_state(st), (True, ""))
        st["scope"]["marker"] = "x" * 65
        self.assertFalse(LIB.validate_state(st)[0])
        st["scope"]["marker"] = None
        st["scope"]["tool_use_total"] = 1000001
        self.assertFalse(LIB.validate_state(st)[0])
        st["scope"]["tool_use_total"] = 1000000
        self.assertTrue(LIB.validate_state(st)[0])
        st["scope"]["ledger_pos"] = -1
        self.assertFalse(LIB.validate_state(st)[0])
        st["scope"]["ledger_pos"] = 4096
        self.assertTrue(LIB.validate_state(st)[0])
        st["decisions"]["d-x"] = ["ld-1", 5]
        self.assertFalse(LIB.validate_state(st)[0])

    def test_write_state_is_atomic_and_round_trips(self):
        st = LIB.empty_state()
        st["session"]["blocks"] = 2
        LIB.write_state(self.root, "sess-w", st)
        self.assertEqual(LIB.read_state(self.root, "sess-w"), (st, "ok"))
        self.assertEqual([n for n in os.listdir(os.path.join(self.root, "gate")) if ".tmp" in n], [])

    def test_lock_times_out_on_a_fresh_lock_and_releases(self):
        with LIB.locked(self.root, "sess-l"):
            self.assertTrue(os.path.exists(LIB.lock_path(self.root, "sess-l")))
        self.assertFalse(os.path.exists(LIB.lock_path(self.root, "sess-l")))
        lp = LIB.lock_path(self.root, "sess-l")
        open(lp, "w").close()
        os.utime(lp, (time.time() - (LIB.LOCK_STALE_S - 5), time.time() - (LIB.LOCK_STALE_S - 5)))   # held, not stale
        t0 = time.monotonic()
        with self.assertRaises(LIB.LockError):
            with LIB.locked(self.root, "sess-l"):
                self.fail("must not enter")
        self.assertGreaterEqual(time.monotonic() - t0, 0.15)      # lower bound only: it waited; no upper wall-clock bound
        self.assertTrue(os.path.exists(lp), "a lock younger than LOCK_STALE_S is never broken")

    def test_stale_lock_is_broken_calls_on_break_and_is_taken_r3_a2_1(self):
        # rule: K42
        # K42: crash leftover (old), future-dated (forged) and a directory in the lock's place; fresh stays held
        lp = LIB.lock_path(self.root, "sess-s")
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        for kind, age in (("file", 3600), ("future", -3600), ("dir", 3600)):
            if kind == "dir":
                os.mkdir(lp)
            else:
                open(lp, "w").close()
            t = time.time() - age
            os.utime(lp, (t, t))
            seen = []
            with LIB.locked(self.root, "sess-s", on_break=seen.append):
                self.assertTrue(os.path.isfile(lp), kind)                       # a fresh lock file now
            self.assertEqual(len(seen), 1, kind)
            self.assertGreaterEqual(seen[0], LIB.LOCK_STALE_S, kind)
            self.assertFalse(os.path.exists(lp), kind)
        open(lp, "w").close()
        seen = []
        with self.assertRaises(LIB.LockError):
            with LIB.locked(self.root, "sess-s", on_break=seen.append):
                pass
        self.assertEqual(seen, [])
        os.unlink(lp)

    def test_on_break_failure_is_ignored(self):
        lp = LIB.lock_path(self.root, "sess-f")
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        open(lp, "w").close()
        os.utime(lp, (1, 1))

        def boom(_age):
            raise RuntimeError("event writer failed")
        with LIB.locked(self.root, "sess-f", on_break=boom):
            pass

    def test_lock_is_removed_after_an_exception_in_the_body(self):
        with self.assertRaises(RuntimeError):
            with LIB.locked(self.root, "sess-e"):
                raise RuntimeError("boom")
        self.assertFalse(os.path.exists(LIB.lock_path(self.root, "sess-e")))

    def test_concurrent_increments_are_serialised(self):
        LIB.write_state(self.root, "sess-c", LIB.empty_state())
        errors = []

        def work():
            for _ in range(5):
                try:
                    with LIB.locked(self.root, "sess-c", timeout_ms=5000):
                        st, _s = LIB.read_state(self.root, "sess-c")
                        st["session"]["blocks"] += 1
                        LIB.write_state(self.root, "sess-c", st)
                except Exception as e:  # pragma: no cover
                    errors.append(e)
        ts = [threading.Thread(target=work) for _ in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(errors, [])
        self.assertEqual(LIB.read_state(self.root, "sess-c")[0]["session"]["blocks"], 40)


class AuqDecide(unittest.TestCase):
    def _run(self, state, tool_input, headless, record_ok=False):
        return LIB.auq_decide(state, REF.lineage_id(tool_input), REF.classify(tool_input), headless, record_ok)

    def test_eighteen_denials_headless_deny_every_time_no_cap(self):
        # rule: K48, design 17 (plan C.4, decision D-cap): an out-of-scope question is never released by a count
        for c in fx("auq_denials.json")["cases"]:
            t = c["tool_input"]
            r_ok = self._run(LIB.empty_state(), t, True, record_ok=True)
            self.assertEqual((r_ok["action"], r_ok["released_by"]), ("deny", "none"), c["id"])   # P7b: R5 removed
            st = LIB.empty_state()
            lin = c["lineage_v1"]["id"]                                   # oracle: the pinned fixture value
            seq = [self._run(st, t, True) for _ in range(6)]
            self.assertEqual([x["action"] for x in seq], ["deny"] * 6, c["id"])
            self.assertEqual([x["released_by"] for x in seq], ["none"] * 6, c["id"])
            self.assertEqual([x["block_n"] for x in seq], [1, 2, 3, 4, 5, 6], c["id"])
            self.assertEqual(st["lineage_blocks"], {lin: 6})
            self.assertEqual(st["session"]["blocks"], 6)

    def test_consent_class_has_no_shape_release(self):
        # the interactive consent nudge and the credential shape release are gone
        d1 = {c["id"]: c for c in fx("auq_denials.json")["cases"]}
        for k in ("D1", "D2"):
            r = self._run(LIB.empty_state(), d1[k]["tool_input"], True)
            self.assertEqual((r["action"], r["released_by"], r["context"]), ("deny", "none", None), k)

    def test_synthetic_cases(self):
        # fixture expectations "shape"/"cap"/"allow+nudge" predate design 17 (fixtures are not edited by this task): the
        # library ladder now denies every case that reaches it; lineage and state-file pins still hold
        for c in fx("synthetic_auq.json")["cases"]:
            payload = c["payload"]
            sid = LIB.effective_session_id(payload)
            exp = c["expect"]["headless" if _is_h(c) else "interactive"]
            if sid is None:
                self.assertEqual(exp["released_by"], "error", c["id"])
                continue
            st = copy.deepcopy(c["state_before"])
            r = self._run(st, payload["tool_input"], True)
            self.assertEqual((r["action"], r["released_by"]), ("deny", "none"), c["id"])
            self.assertTrue(r["write"], c["id"])
            if "lineage_id" in exp:
                self.assertEqual(LIB.lineage_id(payload["tool_input"]), exp["lineage_id"])
            if "state_file" in exp:
                # HOOK-CHANGE-TRIAGE 2026-11-27 11-26-model-limit-disposition: _option_pipeline.py none (test portability);
                # failure was "LIB.state_path(...).endswith(state_file) on Windows backslashes"; verdict: TEST-WRONG;
                # evidence: test compared an os.sep path with a / literal; hook state_path unchanged; action: test edited.
                self.assertTrue(LIB.state_path("", sid).replace(os.sep, "/").endswith(exp["state_file"]), c["id"])

    def test_credential_headless_without_record_is_denied(self):
        u3 = {c["id"]: c for c in fx("synthetic_auq.json")["cases"]}["U3"]
        st = copy.deepcopy(u3["state_before"])
        r = self._run(st, u3["payload"]["tool_input"], True)
        self.assertEqual((r["action"], r["released_by"], r["write"]), ("deny", "none", True))
        self.assertEqual(st["session"]["blocks"], u3["state_before"]["session"]["blocks"] + 1)

    def test_reworded_reask_is_a_new_lineage_and_is_never_released(self):
        d = {c["id"]: c for c in fx("auq_denials.json")["cases"]}
        st = LIB.empty_state()
        a = self._run(st, d["D12"]["tool_input"], True)
        b = self._run(st, d["D13"]["tool_input"], True)
        self.assertEqual((a["block_n"], b["block_n"], st["session"]["blocks"]), (1, 1, 2))
        for n in (2, 3, 4):
            r = self._run(st, d["D12"]["tool_input"], True)
            self.assertEqual((r["action"], r["released_by"], r["block_n"]), ("deny", "none", n))

    def test_flood_of_51_lineages_all_denied_bounded_map(self):
        st = LIB.empty_state()
        denies = allows = 0
        for i in range(51 + LIB.DENIED_MAX):
            ti = {"questions": [{"header": "Item-%d" % i, "question": "Which approach for component-%d?" % i, "multiSelect": False,
                                 "options": [{"label": "A", "description": ""}, {"label": "B", "description": ""}]}]}
            r = self._run(st, ti, True)
            denies += r["action"] == "deny"
            allows += r["action"] == "allow"
        self.assertEqual((denies, allows), (51 + LIB.DENIED_MAX, 0))
        self.assertLessEqual(len(st["lineage_blocks"]), LIB.DENIED_MAX)
        self.assertEqual(LIB.validate_state(st), (True, ""))

    def test_pipeline_record_never_releases_no_r5(self):
        # R5 is removed; a valid pipeline record for the lineage no longer releases a scope-failing question
        d = fx("auq_denials.json")["cases"]
        st = LIB.empty_state()
        t0 = d[1]["tool_input"]
        res = [self._run(st, t0, True, record_ok=True) for _ in range(4)]
        self.assertEqual([(r["action"], r["released_by"]) for r in res], [("deny", "none")] * 4)
        self.assertEqual((st["session"]["pipeline_releases"], st["lineage_releases"]), (0, {}))
        # a call without a lineage can never be released by a record
        st2 = LIB.empty_state()
        self.assertEqual(LIB.auq_decide(st2, None, "D", True, True)["released_by"], "none")

    def test_forged_high_counters_never_release(self):
        st = LIB.empty_state()
        st["session"]["blocks"] = 1000
        t = fx("auq_denials.json")["cases"][0]["tool_input"]
        r = self._run(st, t, True)
        self.assertEqual((r["action"], r["released_by"]), ("deny", "none"))
        self.assertEqual(st["session"]["blocks"], 1000)                 # bounded: the state stays valid
        self.assertEqual(LIB.validate_state(st), (True, ""))

    def test_no_lineage_counts_the_session_only(self):
        st = LIB.empty_state()
        r = LIB.auq_decide(st, None, "D", True, False)
        self.assertEqual((r["action"], r["block_n"], st["lineage_blocks"]), ("deny", 1, {}))


class EventsAndLedger(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.addCleanup(self.tmp.cleanup)

    def test_every_field_present_and_schema_valid(self):
        ev = LIB.make_event("sess-1", "Stop", "S3", "block", "none", headless=True, lineage_id="ld-0123456789abcdef", tier="T1",
                            matched_features=["tail_truncated", "term:push", "bad feature!", "tail_truncated"], block_n=1,
                            session_ceiling=3, outcome="V3", key="d-rename-helper", ms=12)
        self.assertEqual(set(ev), set(LIB.SCHEMAS["event"]["required"]))
        self.assertEqual(LIB.check_event(ev), [])
        self.assertEqual(ev["matched_features"], ["tail_truncated", "term:push"])

    def test_truncation_to_schema_maxima(self):
        ev = LIB.make_event("sess-1", "AUQ", "S2", "deny", "none", headless=True, block_n=500, session_ceiling=500,
                            selected_option="x" * 500, outcome="y" * 500, key="z" * 500, ms=10 ** 9)
        self.assertEqual(LIB.check_event(ev), [])
        self.assertEqual((len(ev["selected_option"]), len(ev["outcome"]), len(ev["key"])), (120, 64, 64))

    def test_write_event_appends_one_line_each(self):
        for i in range(3):
            self.assertTrue(LIB.write_event(self.root, LIB.make_event("sess-1", "Stop", "S6", "allow", "none", decision_records=i)))
        evs = LIB.read_jsonl(LIB.events_path(self.root))
        self.assertEqual([e["decision_records"] for e in evs], [0, 1, 2])
        for e in evs:
            self.assertEqual(LIB.check_event(e), [])

    def test_oversize_event_drops_features_then_outcome_and_stays_under_4096(self):
        base = LIB.make_event("sess-1", "Stop", "S3", "allow", "none", key="k", outcome="V3")
        feats = ["f%046d" % i for i in range(16)]
        ev = dict(base, matched_features=feats, selected_option="s" * 3400)       # only the features push it over
        self.assertTrue(LIB.write_event(self.root, ev))
        ev = dict(base, matched_features=feats, outcome="o" * 3600, selected_option="s" * 200)  # features, then outcome
        self.assertTrue(LIB.write_event(self.root, ev))
        self.assertFalse(LIB.write_event(self.root, dict(base, selected_option="s" * 5000)))     # cannot fit: nothing written
        with open(LIB.events_path(self.root), "rb") as fh:
            raw = fh.read().split(b"\n")[:-1]
        self.assertEqual(len(raw), 2)
        first, second = json.loads(raw[0]), json.loads(raw[1])
        self.assertTrue(all(len(x) <= 4096 for x in raw))
        self.assertEqual((first["matched_features"], first["outcome"]), ([], "V3"))
        self.assertEqual((second["matched_features"], second["outcome"]), ([], None))

    def test_invalid_session_id_event_is_skipped_and_failures_are_ignored(self):
        self.assertFalse(LIB.write_event(self.root, LIB.make_event("../x", "Stop", "S6", "allow", "none", decision_records=0)))
        self.assertFalse(os.path.exists(LIB.events_path(self.root)))
        blocker = os.path.join(self.root, "file")
        open(blocker, "w").close()
        self.assertFalse(LIB.write_event(blocker, LIB.make_event("sess-1", "Stop", "S6", "allow", "none", decision_records=0)))

    def test_ledger_line_shape_and_torn_line_tolerance(self):
        blk = json.loads(LIB.EXAMPLE_BLOCK)
        self.assertTrue(LIB.append_ledger(self.root, "sess-1", "ld-0123456789abcdef", blk))
        with open(LIB.ledger_path(self.root), "a") as fh:
            fh.write("{torn\n")
        LIB.append_ledger(self.root, "sess-1", None, blk)
        lines = LIB.read_jsonl(LIB.ledger_path(self.root))
        self.assertEqual(len(lines), 2)
        self.assertEqual(set(lines[0]), {"v", "ts", "session_id", "lineage", "decision"})

    def test_ts_is_utc_z(self):
        self.assertRegex(LIB.now_iso(), r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")


class TranscriptPredicates(unittest.TestCase):
    def test_human_prompt_parity_with_builder(self):
        for cid in ("I1", "I2", "I5"):
            for e in TB.build(cid, "valid")["transcript"]:
                self.assertEqual(LIB.is_human_prompt(e), TB.is_human_prompt(e))
        for name, e in TB.lookalike_entries().items():
            self.assertFalse(LIB.is_human_prompt(e), name)
            bare = {k: v for k, v in e.items() if k not in ("isMeta", "origin")}
            self.assertTrue(LIB.is_human_prompt(bare), name)
        self.assertTrue(LIB.is_human_prompt({"type": "user", "message": {"content": [{"type": "text", "text": "hi"}]}}))
        self.assertFalse(LIB.is_human_prompt({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t"}]}}))
        self.assertFalse(LIB.is_human_prompt({"type": "user", "sourceToolUseID": "t", "message": {"content": "x"}}))
        self.assertFalse(LIB.is_human_prompt({"type": "assistant", "message": {"content": "x"}}))
        self.assertFalse(LIB.is_human_prompt(None))
        self.assertFalse(LIB.is_human_prompt({"type": "user", "message": None}))

    def test_read_tail_drops_partial_first_line_and_junk(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.jsonl")
            lines = [json.dumps({"type": "user", "uuid": "u-%d" % i, "message": {"content": "x" * 50}}) for i in range(100)]
            with open(p, "w") as fh:
                fh.write("\n".join(lines[:50]) + "\nnot json\n" + "\n".join(lines[50:]) + "\n")
            entries, trunc = LIB.read_tail(p)
            self.assertFalse(trunc)
            self.assertEqual(len(entries), 100)
            entries, trunc = LIB.read_tail(p, max_bytes=1000)
            self.assertTrue(trunc)
            self.assertEqual(entries[-1]["uuid"], "u-99")
            self.assertTrue(all(e["uuid"].startswith("u-") for e in entries))
            with self.assertRaises(OSError):
                LIB.read_tail(d)                 # a directory is not a regular file
            with self.assertRaises(OSError):
                LIB.read_tail(os.path.join(d, "missing"))

    def test_touched_and_counts_match_builder(self):
        for name in TB.SPECIAL:
            b = TB.build_special(name)
            files, dirs = LIB.touched(b["transcript"])
            self.assertEqual((files, dirs), TB.touched(b["transcript"]), name)
            t, r = LIB.count_activity(b["transcript"], b["transcript"])
            self.assertEqual({"tool_use": t, "subagent_returns": r}, b["counts"], name)

    def test_root_files_are_files_only_and_absolute_paths_are_relativised(self):
        e = [{"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "a", "name": "Edit", "input": {"file_path": "README.md"}},
            {"type": "tool_use", "id": "b", "name": "Edit", "input": {"file_path": "NOTES.md"}},
            {"type": "tool_use", "id": "c", "name": "Write", "input": {"file_path": "/work/proj/src/a.rs"}},
            {"type": "tool_use", "id": "d", "name": "NotebookEdit", "input": {"notebook_path": "/work/proj/src/n.ipynb"}}]}}]
        files, dirs = LIB.touched(e, "/work/proj")
        self.assertEqual(files, ["NOTES.md", "README.md", "src/a.rs", "src/n.ipynb"])
        self.assertEqual(dirs, ["src"])                         # a root file is a file, not a directory (K31)
        only_root = [{"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "a", "name": "Edit", "input": {"file_path": "/work/proj/README.md"}}]}}]
        self.assertEqual(LIB.touched(only_root, "/work/proj"), (["README.md"], []))

    def test_extract_blocks(self):
        txt = "a\n```decision-json\n{\"x\": 1}\n```\nb\n```json\n{}\n```\n```decision-json\n{\"y\": 2}\n```"
        self.assertEqual(LIB.extract_blocks(txt), ['{"x": 1}', '{"y": 2}'])


class PhaseThreeRerunLib(unittest.TestCase):
    """K32: hook-owned paths, effective ledger rows, decision map entries."""

    def test_hook_owned_paths(self):
        for p in (".laiath/.option-pipeline/records/a.json", ".laiath/.hook-errors.jsonl", ".laiath/.handoff/x",
                  ".claude/hooks/__pycache__/a.pyc", "pkg/__pycache__/m.pyc"):
            self.assertTrue(LIB.hook_owned(p), p)
        for p in (".laiath/tasks/t/plan.md", ".laiath/scripts/x.py", "kvstore/a.py", "README.md", ".claude/settings.json"):
            self.assertFalse(LIB.hook_owned(p), p)

    def _row(self, sid, did, rev=None, sup=None, **dec):
        r = {"v": 1, "session_id": sid, "lineage": "ld-1", "decision": dict({"id": did}, **dec)}
        if rev:
            r["rev"] = rev
        if sup:
            r["supersedes"] = sup
        return r

    def test_effective_ledger_keeps_one_row_per_decision(self):
        rows = [self._row("s", "d-aaa", 1), self._row("s", "d-aaa", 2, tier="T1"),
                self._row("s", "d-bbb"), self._row("s", "d-ccc", sup=["d-bbb"]),
                self._row("s", "d-ddd", superseded_by="d-eee"), self._row("s", "d-eee"),
                self._row("s", "d-fff", superseded_by="d-zzz"),                       # successor never recorded: stands
                self._row("t", "d-aaa", 1)]                                           # another session: separate
        eff = LIB.effective_ledger(rows)
        self.assertEqual([(r["session_id"], r["decision"]["id"]) for r in eff],
                         [("s", "d-aaa"), ("s", "d-ccc"), ("s", "d-eee"), ("s", "d-fff"), ("t", "d-aaa")])
        self.assertEqual(eff[0]["decision"]["tier"], "T1")
        self.assertEqual(LIB.effective_ledger([{"x": 1}, {"decision": 5}]), [])

    def test_append_ledger_rev_and_supersedes_fields(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(LIB.append_ledger(d, "s", "ld-1", {"id": "d-aaa"}, rev=2, supersedes=["d-old"]))
            self.assertTrue(LIB.append_ledger(d, "s", "ld-1", {"id": "d-bbb"}))
            a, b = LIB.read_jsonl(os.path.join(d, "ledger.jsonl"))
            self.assertEqual((a["rev"], a["supersedes"]), (2, ["d-old"]))
            self.assertNotIn("rev", b)
            self.assertNotIn("supersedes", b)


class StopAnalysis(unittest.TestCase):
    """analyze_stop and stop_decide on transcripts built by the fixture builder (no subprocess)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.addCleanup(self.tmp.cleanup)

    def _an(self, b, marker=None, **kw):
        sid = b["payload"]["session_id"]
        write_ref_records(self.root, b, sid)
        return LIB.analyze_stop(b["payload"]["last_assistant_message"], b["transcript"], marker, self.root, sid, **kw)

    def _decide(self, an, headless=True, active=False, bg=False, state=None):
        st = state or LIB.empty_state()
        return st, LIB.stop_decide(st, an, headless, active, bg)

    def test_valid_variants_no_violation_and_records_counted(self):
        for cid in ("I%d" % i for i in range(1, 8)):
            for var in ("valid", "tool_results"):
                b = TB.build(cid, var)
                an = self._an(b)
                self.assertEqual([v["code"] for v in an["violations"]], [], (cid, var, an["violations"]))
                st, r = self._decide(an)
                self.assertEqual(r["action"], "allow")
                self.assertEqual(st["decision_records"], sum(1 for x in an["blocks"] if x["tier"] != "T0"))
                self.assertIsNone(r["violation"])

    def test_missing_ref_blocks_v3_for_t1_t2_only(self):
        for cid, tier in (("I2", "T1"), ("I5", "T1"), ("I6", "T1"), ("I1", "T0"), ("I3", "T0")):
            try:
                b = TB.build(cid, "missing_ref")
            except ValueError:
                continue
            an = self._an(b)
            codes = [v["code"] for v in an["violations"]]
            if b["decision_blocks"][0]["tier"]["level"] == "T0":
                self.assertEqual(codes, [], cid)
            else:
                self.assertEqual(codes, ["V3"], cid)
                self.assertIn("pipeline_ref", an["violations"][0]["errors"][0])
                st, r = self._decide(an)
                self.assertEqual((r["action"], r["violation"]["code"]), ("block", "V3"))
                an2 = dict(an, tool_inc=0, subret_inc=0, prose_n=0)   # the marker moved: nothing new counted
                st2, r2 = self._decide(an2, state=st)         # identical second occurrence: capped
                self.assertEqual((r2["action"], r2["released_by"]), ("allow", "cap"))
                self.assertEqual(r2["violation"]["code"], "V3")

    def test_s5_recovery_says_to_carry_out_the_work_not_to_wait(self):
        v = {"code": "S5", "key": "qs-0123456789abcdef", "sentence": "Which one?", "lineage": None, "tier": None, "errors": []}
        txt = LIB.stop_reason(v)
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: S5 NEXT is one sentence + the decide.py record command (M1); the envelope sentence lives in CLAUDE.md "Questions to the user"
        self.assertIn("take the most reversible option, carry out the work", txt)
        self.assertIn("python .laiath/scripts/decide.py record", txt)
        self.assertNotIn("safe default", txt)

    def test_returned_decision_words_lower_the_subagent_return_threshold(self):
        an = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 1, "prose_n": 0, "last_uuid": "u-1", "features": [],
              "ret_decision": False}
        st, r = self._decide(an)
        self.assertEqual(r["action"], "allow")                  # one return, no decision words: below SUBRET_MIN
        st = LIB.empty_state()
        r = LIB.stop_decide(st, dict(an, ret_decision=True), True, False, False)
        self.assertEqual((r["action"], r["violation"]["code"]), ("block", "S3b"))
        self.assertTrue(st["scope"]["ret_decision"])
        self.assertEqual(LIB.validate_state(st), (True, ""))

    def test_state_with_bad_sub_offsets_is_invalid(self):
        for bad in ({"a": -1}, {"a": "x"}, {"": 1}, [1]):
            st = LIB.empty_state()
            st["scope"]["sub_offsets"] = bad
            self.assertFalse(LIB.validate_state(st)[0], bad)
        old = LIB.empty_state()
        del old["scope"]["sub_offsets"], old["scope"]["ret_decision"]      # a state written before K31 stays valid
        self.assertEqual(LIB.validate_state(old), (True, ""))
        self.assertEqual(LIB.normalise_state(old)["scope"]["sub_offsets"], {})

    def test_tier_inflation_blocks_v4(self):
        for cid in ("I1", "I3", "I4", "I7"):
            b = TB.build(cid, "tier_inflation")
            an = self._an(b)
            self.assertEqual([v["code"] for v in an["violations"]], ["V4"], cid)
            self.assertEqual(an["violations"][0]["detail"], (7, 3))
            _st, r = self._decide(an)
            self.assertEqual((r["action"], r["violation"]["code"]), ("block", "V4"))

    def test_interactive_blocks_only_s5_and_s3b_and_reports_pending(self):
        # design 17: interactive Stop blocks a prose question (S5) and unrecorded decision prose (S3b) once;
        # V3/V4 stay report-only (missing_ref: its only block is invalid, so no decision is stored; W7 F-7: its status prose
        # and 4 tool calls no longer reach S3b, so the stop allows while V3 stays pending)
        want = {"missing_ref": ("allow", None, "V3"), "tier_inflation": ("allow", None, "V4"),
                "no_block": ("block", "S3b", "S3b"), "prose_question": ("block", "S5", "S5")}
        for var, (action, blocked, code) in want.items():
            try:
                b = TB.build("I2" if var == "missing_ref" else "I1", var)
            except ValueError:
                continue
            _st, r = self._decide(self._an(b), headless=False)
            self.assertEqual(r["action"], action, var)
            if blocked:
                self.assertEqual(r["violation"]["code"], blocked, var)
            self.assertIn(code, [v["code"] for v in r["pending"]], var)

    def test_no_block_and_prose_question_variants(self):
        b = TB.build("I1", "no_block")
        _st, r = self._decide(self._an(b))
        self.assertEqual((r["action"], r["violation"]["code"]), ("block", "S3b"))
        p = TB.build("I1", "prose_question")
        an = self._an(p)
        self.assertEqual([v["code"] for v in an["violations"]], ["S5"])
        _st, r = self._decide(an)
        self.assertEqual((r["action"], r["violation"]["code"]), ("block", "S5"))

    def test_i58_shape_fires_s3b_and_records_variant_does_not(self):
        b = TB.build_special("i58_shape")
        st, r = self._decide(self._an(b))
        self.assertEqual((r["action"], r["violation"]["code"]), ("block", "S3b"))
        self.assertEqual((r["violation"]["tools"], r["violation"]["subret"]), (6, 4))
        self.assertTrue(st["s3b_blocked"])
        b2 = TB.build_special("i58_shape_records")
        st2, r2 = self._decide(self._an(b2))
        self.assertEqual((r2["action"], st2["decision_records"]), ("allow", 0))  # T0 rows are not counted

    def test_long_run_scope_is_since_the_last_block(self):
        b = TB.build_special("long_run")
        an = self._an(b)
        self.assertEqual([v["code"] for v in an["violations"]], [])
        st, r = self._decide(an)
        self.assertEqual((r["action"], st["decision_records"]), ("allow", 3))  # T1/T2 only
        u = TB.build_special("long_run_unrecorded")
        an = self._an(u)
        self.assertEqual([v["code"] for v in an["violations"]], ["V4"])
        self.assertEqual(an["violations"][0]["detail"], (31, 3))

    def test_background_tasks_defer_s3b_only(self):
        b = TB.build_special("i58_shape")
        _st, r = self._decide(self._an(b), bg=True)
        self.assertEqual(r["action"], "allow")
        p = TB.build("I1", "prose_question")
        _st, r = self._decide(self._an(p), bg=True)
        self.assertEqual(r["action"], "block")            # S5 is not deferred

    def test_capped_v3_does_not_hide_s3b_or_s5(self):
        b = TB.build("I2", "missing_ref")
        an = self._an(b)
        st = LIB.empty_state()
        st["stop_keys"]["V3:" + an["violations"][0]["key"]] = 1
        an["prose_n"] = 3
        _s, r = self._decide(an, state=st)
        self.assertEqual((r["action"], r["violation"]["code"]), ("block", "S3b"))
        an["violations"].insert(0, {"code": "S5", "key": "qs-0123456789abcdef", "sentence": "Which one?", "lineage": None,
                                    "tier": None, "errors": []})
        st = LIB.empty_state()
        st["stop_keys"]["V3:" + an["violations"][1]["key"]] = 1
        _s, r = self._decide(an, state=st)
        self.assertEqual(r["violation"]["code"], "S5")

    def test_precedence_s5_before_v3_before_v4_before_s3b(self):
        an = {"violations": [{"code": "S5", "key": "qs-0123456789abcdef", "sentence": "Which one?", "lineage": None, "tier": None, "errors": []},
                             {"code": "V3", "key": "d-a-b", "lineage": None, "tier": None, "errors": ["x"]},
                             {"code": "V4", "key": "d-a-c", "lineage": None, "tier": None, "errors": ["y"]}],
              "blocks": [], "tool_inc": 9, "subret_inc": 0, "prose_n": 0, "last_uuid": "u-1", "features": []}
        st = LIB.empty_state()
        seen = []
        for active in (False, False, False, False):
            r = LIB.stop_decide(st, an, True, active, False)
            seen.append((r["action"], r["violation"]["code"] if r["violation"] else None, r["released_by"]))
            st["chain_blocked"] = False
            an["tool_inc"] = 0      # >= PROGRESS_TOOLS new tool calls since a hold re-arm the S5 cap; no progress between these stops
        self.assertEqual(seen[:3], [("block", "S5", "none"), ("block", "V3", "none"), ("block", "V4", "none")])
        # S5, V3, V4 are key-capped; S3b is next and its own family has no blocks yet: the stop gate counts the session cap per family,
        # so the three earlier blocks no longer spend S3b's cap (intent change; the old pin was ("allow", "S3b", "cap"))
        self.assertEqual(seen[3][0:3], ("block", "S3b", "none"))

    def test_one_block_per_chain_and_reset_by_a_fresh_stop(self):
        an = {"violations": [{"code": "V3", "key": "d-a-b", "lineage": None, "tier": None, "errors": ["x"]},
                             {"code": "V4", "key": "d-a-c", "lineage": None, "tier": None, "errors": ["y"]}],
              "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": "u-1", "features": []}
        st = LIB.empty_state()
        r1 = LIB.stop_decide(st, an, True, False, False)
        r2 = LIB.stop_decide(st, an, True, True, False)       # re-stop of the same chain: the flag is set
        self.assertEqual((r1["action"], r2["action"], r2["released_by"]), ("block", "allow", "chain"))   # K31: not "cap"
        r3 = LIB.stop_decide(st, an, True, False, False)      # wake-up Stop (stop_hook_active false): chain resets, V4 is fresh
        self.assertEqual((r3["action"], r3["violation"]["code"]), ("block", "V4"))
        self.assertEqual(st["session"]["stop_blocks"], 2)

    def test_stop_hook_active_alone_never_releases(self):
        an = {"violations": [{"code": "S5", "key": "qs-0123456789abcdef", "sentence": "Which?", "lineage": None, "tier": None, "errors": []}],
              "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": None, "features": []}
        st = LIB.empty_state()
        self.assertEqual(LIB.stop_decide(st, an, True, True, False)["action"], "block")

    def test_marker_scopes_the_next_stop_and_counters_are_cumulative(self):
        b = TB.build_special("i58_shape")
        sid = b["payload"]["session_id"]
        an1 = LIB.analyze_stop("", b["transcript"], None, self.root, sid)
        st = LIB.empty_state()
        LIB.stop_decide(st, an1, False, False, False)
        self.assertEqual((st["scope"]["tool_use_total"], st["scope"]["subagent_returns_total"]), (6, 4))
        marker = st["scope"]["marker"]
        self.assertEqual(marker, b["transcript"][-1]["uuid"])
        an2 = LIB.analyze_stop("", b["transcript"], marker, self.root, sid)
        self.assertEqual((an2["tool_inc"], an2["subret_inc"]), (0, 0))
        LIB.stop_decide(st, an2, False, False, False)
        self.assertEqual(st["scope"]["tool_use_total"], 6)

    def test_marker_not_found_uses_whole_tail_and_flags_marker_lost(self):
        b = TB.build_special("i58_shape")
        an = LIB.analyze_stop("", b["transcript"], "u-not-there", self.root, "sess-m")
        self.assertFalse(an["marker_found"])
        self.assertIn("marker_lost", an["features"])                  # N-05: the scope-loss feature
        self.assertNotIn("tail_truncated", an["features"])            # the tail was not cut: no size fact
        self.assertEqual(an["tool_inc"], 6)

    def test_truncated_tail_with_marker_found_is_only_the_size_fact(self):
        """N-05: a cut tail that still holds the marker loses no scope, so it reports `tail_truncated` and not `marker_lost`."""
        b = TB.build_special("i58_shape")
        marker = b["transcript"][2]["uuid"]
        an = LIB.analyze_stop("", b["transcript"], marker, self.root, "sess-m", truncated=True)
        self.assertTrue(an["marker_found"])
        self.assertIn("tail_truncated", an["features"])
        self.assertNotIn("marker_lost", an["features"])
        an = LIB.analyze_stop("", b["transcript"], "u-not-there", self.root, "sess-m", truncated=True)
        self.assertEqual([f for f in an["features"] if f in ("tail_truncated", "marker_lost")], ["tail_truncated", "marker_lost"])
        an = LIB.analyze_stop("", b["transcript"], None, self.root, "sess-m")      # first Stop: no marker, nothing lost
        self.assertNotIn("marker_lost", an["features"])

    def test_lookalike_user_entries_are_not_boundaries(self):
        b = TB.build_special("long_run")
        look = TB.lookalike_entries()
        tr = list(b["transcript"])
        # insert the two look-alikes just before the final message: scope must not restart there
        tr[-1:-1] = [look["stop_hook_feedback"], look["task_notification"]]
        sid = b["payload"]["session_id"]
        write_ref_records(self.root, b, sid)
        an = LIB.analyze_stop(b["payload"]["last_assistant_message"], tr, None, self.root, sid)
        self.assertEqual(an["violations"], [])
        self.assertEqual(an["tool_inc"], 31)

    def test_transcript_unreadable_skips_s3_and_keeps_s5(self):
        p = TB.build("I1", "prose_question")
        an = LIB.analyze_stop(p["payload"]["last_assistant_message"], [], "u-1", self.root, "sess-t", transcript_ok=False)
        self.assertEqual([v["code"] for v in an["violations"]], ["S5"])
        st = LIB.empty_state()
        st["scope"]["marker"] = "u-1"
        LIB.stop_decide(st, an, True, False, False)
        self.assertEqual(st["scope"]["marker"], "u-1")           # kept
        m = TB.build("I2", "missing_ref")
        an = LIB.analyze_stop(m["payload"]["last_assistant_message"], [], None, self.root, "sess-t", transcript_ok=False)
        self.assertEqual(an["violations"], [])                   # S3 skipped

    def test_ledger_and_s4_selection_new_changed_and_corrections(self):
        blk = json.loads(LIB.EXAMPLE_BLOCK)
        corr = dict(blk, lesson="prefer renaming in place when callers are few")
        def an_for(block):
            return {"violations": [], "blocks": [{"id": block["id"], "lineage": "ld-0123456789abcdef", "hash8": LIB.hash8(block),
                                                  "tier": "T0", "correction": bool(block.get("lesson")), "decision": block}],
                    "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": None, "features": []}
        st = LIB.empty_state()
        r = LIB.stop_decide(st, an_for(blk), True, False, False)
        self.assertEqual((len(r["new_blocks"]), len(r["s4"]), st["decision_records"]), (1, 0, 0))
        r = LIB.stop_decide(st, an_for(blk), True, False, False)          # same id, same hash: dedup
        self.assertEqual((len(r["new_blocks"]), st["decision_records"]), (0, 0))
        r = LIB.stop_decide(st, an_for(corr), True, False, False)         # same id, changed: new ledger line + S4
        self.assertEqual((len(r["new_blocks"]), len(r["s4"]), st["decision_records"]), (1, 1, 0))

    def test_tier_records_counts_standing_t1_t2_entries_only_t17(self):
        dec = {"d-a": ["ld-1", "abcd1234", 1, None, "T0"], "d-b": ["ld-2", "abcd1234", 1, None, "T1"],
               "d-c": ["ld-3", "abcd1234", 1, None, "T2"], "d-d": ["ld-4", "abcd1234", 1, "d-e", "T2"],
               "d-e": ["ld-6", "abcd1234", 1, None, "T0"], "d-f": ["ld-5", "abcd1234"]}
        self.assertEqual(LIB.tier_records(dec), 3)       # T1, T2 and the entry without a tier; T0 and the superseded one are not counted

    def test_decisions_map_is_capped_at_200_and_counter_keeps_counting(self):
        st = LIB.empty_state()
        for i in range(201):
            blk = dict(json.loads(LIB.EXAMPLE_BLOCK), id="d-x-%03d" % i)
            an = {"violations": [], "blocks": [{"id": blk["id"], "lineage": None, "hash8": LIB.hash8(blk), "tier": "T1",
                                                "correction": False, "decision": blk}],
                  "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": None, "features": []}
            LIB.stop_decide(st, an, False, False, False)
        self.assertEqual(len(st["decisions"]), 200)
        self.assertEqual(st["decision_records"], 201)
        self.assertTrue(LIB.validate_state(st)[0])

    def test_counters_stay_within_state_validity_bounds(self):
        st = LIB.empty_state()
        st["decision_records"] = 1000
        st["scope"]["tool_use_total"] = 1000000
        an = {"violations": [], "blocks": [], "tool_inc": 50, "subret_inc": 0, "prose_n": 0, "last_uuid": None, "features": []}
        LIB.stop_decide(st, an, True, False, False)
        self.assertTrue(LIB.validate_state(st)[0])


ESC_EVIDENCE = "the registry credential exists only in the user's vault and no agent can read it"


def esc_row(root, sid, did, subject, reason="credential", evidence=ESC_EVIDENCE, **extra):
    """Append one escalation ledger row (design 17 C1-C4 shape) and return its decision dict."""
    d = {"id": did, "subject": subject, "escalated_to_user": True, "escalation_evidence": evidence,
         "no_pipeline_reason": "a user-only value has no options to compare"}
    if reason is not None:
        d["user_only_reason"] = reason
    if reason in LIB.CLASS_U_REASONS:
        d["access_probe"] = access_probe_for(reason, subject)         # (C10)
    d.update(extra)
    os.makedirs(root, exist_ok=True)
    with open(LIB.ledger_path(root), "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"session_id": sid, "decision": d}) + "\n")
    return d


SUPPLY = ("Enter it in my next message", "Skip")      # the option shape of a class-U question


def gq(text, labels=("Yes", "No")):
    return {"questions": [{"header": "Ask", "question": text, "multiSelect": False,
                           "options": [{"label": lab, "description": ""} for lab in labels]}]}


class ScopeGate(unittest.TestCase):
    """question_gate / escalation_valid."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.addCleanup(self.tmp.cleanup)

    def _gate(self, ti, state=None, sid="sess-g"):
        return LIB.question_gate(LIB.gate_questions(ti), self.root, sid, state or {}, "main", "auq")

    def test_r1_w11_22_subject_mismatch(self):
        esc_row(self.root, "sess-g", "d-tok-reg", "API token for the registry")
        g = self._gate(gq("d-tok-reg Which retry count should I use?"))
        self.assertEqual((g["result"], g["why"]), ("deny", "subject-mismatch"))
        g2 = self._gate(gq("d-tok-reg Enter the API token for the registry", labels=SUPPLY))   # same record, its own subject: passes
        self.assertEqual(g2["result"], "allow")

    def test_r1_w11_23_two_questions_share_one_id(self):
        esc_row(self.root, "sess-g", "d-key-one", "Enter the API key for the build server")
        ti = {"questions": [gq("d-key-one Enter the API key for the build server", labels=SUPPLY)["questions"][0],
                            gq("d-key-one Enter the API key for the build server again", labels=SUPPLY)["questions"][0]]}
        g = self._gate(ti)
        self.assertEqual((g["result"], g["why"], g["per_question"]), ("deny", "shared-id", ["shared-id", "shared-id"]))
        self.assertEqual(self._gate(gq("d-key-one Enter the API key for the build server", labels=SUPPLY))["result"], "allow")

    def test_r1_w11_26_authorization_naming_a_user_only_action(self):
        esc_row(self.root, "sess-g", "d-push-x", "push branch feature/x to origin and open the PR", reason="authorization",
                evidence="pushing and opening a pull request is reserved for the user by the standing directive")
        g = self._gate(gq("d-push-x May I push branch feature/x to origin and open the PR?"))
        self.assertEqual((g["result"], g["why"], g["ids"]), ("allow", None, ["d-push-x"]))
        # control: an engineering choice dressed as an authorization is refused (C6)
        esc_row(self.root, "sess-g", "d-retry-a", "which retry count to use for the client", reason="authorization",
                evidence="the retry count changes the client behaviour and I would like the user to pick it")
        self.assertEqual(self._gate(gq("d-retry-a Which retry count to use for the client?"))["why"],
                         "engineering-authorization")

    def test_r1_op1_1_valid_record_with_recommended_label_is_denied(self):
        # on a question that passes every escalation check the (Recommended) label is the deny reason
        # recommended-on-escalation; on an out-of-scope question it picks the deny text `recommended` (design 17 row 4)
        esc_row(self.root, "sess-g", "d-tok-rec", "API token for the registry")
        labels = ("I'll provide the token (Recommended)", "Skip")          # one supply option plus a decline
        g = self._gate(gq("d-tok-rec Enter the API token for the registry", labels=labels))
        self.assertEqual((g["result"], g["why"], g["ids"]), ("deny", "recommended-on-escalation", ["d-tok-rec"]))
        g = self._gate(gq("d-tok-rec Enter the API token for the registry", labels=("I'll provide the token", "Skip")))
        self.assertEqual((g["result"], g["why"], g["ids"]), ("allow", None, ["d-tok-rec"]))
        g = self._gate(gq("Which retry count should the loop use?", labels=labels))             # no record: the label names the deny
        self.assertEqual((g["result"], g["why"]), ("deny", "recommended"))
        g = self._gate(gq("d-tok-rec Which retry count should the loop use?", labels=labels))   # a record that fails C3 keeps its reason
        self.assertEqual((g["result"], g["why"]), ("deny", "subject-mismatch"))

    def test_r1_op1_3_c6_control_with_loose_words(self):
        # round 1 row the C6 control holds the loose engineering words that the round-0 list accepted (external,
        # third-party, cost, install, land, PR, merge, deploy, drop) and is still refused as an engineering authorization
        text = "which third-party library to install for the external client, drop the cost estimate, land the deploy script"
        esc_row(self.root, "sess-g", "d-loose-a", text, reason="authorization",
                evidence="the choice of library and template wording is a design call that I would like the user to take")
        g = self._gate(gq("d-loose-a " + text + "?"))
        self.assertEqual((g["result"], g["why"]), ("deny", "engineering-authorization"))

    def test_r1_op1_4_engineering_words_not_user_only_action(self):
        loose = ["which external library to use", "use a third-party parser or write our own", "what the cost of the retry loop is",
                 "install the dependency with pip or uv", "land the refactor before or after the rename",
                 "update the PR description wording", "merge the two helpers into one", "deploy script naming",
                 "drop the unused column from the report", "delete the dead branch of the parser", "release notes wording", "accept the license header wording",
                 "publish the helper as a function", "spend more time on the fixture", "push the loop body into a helper",
                 "push the button handler into the queue", "outside the loop scope",
                 "download the dataset loader into the tests helper", "add a field to the group by clause", "add an element to the groups list",
                 "pull the latest main into the worktree", "fetch the next token from the buffer", "restart the parser loop",
                 "update the proxy handler class"]
        for i, text in enumerate(loose):
            self.assertFalse(LIB.auth_action_named("Should I " + text + "?"), text)     # round 2: refused even inside a frame
            did = "d-loose-%d" % i
            esc_row(self.root, "sess-g", did, text, reason="authorization",
                    evidence="the choice changes how the code reads and I would like the user to pick the wording")
            self.assertEqual(self._gate(gq(did + " " + text + "?"))["why"], "engineering-authorization", text)
        real = ["push the branch to origin", "git push", "force-push the branch", "open the pull request", "merge into main",
                "merge the PR", "deploy to production", "delete the shared database", "drop the production bucket",
                "spend $200 on the cluster", "approve the cloud cost", "use the production API key", "enter the ssh key",
                "install globally on the user's machine", "run sudo", "publish to npm", "release to customers",
                "send the logs to an external service", "edit files outside the task scope", "land on main",
                "install the missing Python packages into .venv", "run pip install -r requirements.txt", "install the toolchain and libraries", "install the library requests", "install the application Y", "install a missing package",
                # telemetry 20261110: a user-mode toolkit install and a license acceptance are authorizations too
                "install the Intel oneAPI toolkit in user mode", "install the DPC++ compiler and oneDNN", "install rustup", "install the GPU driver", "accept the Intel oneAPI license (EULA)", "accept the EULA on my behalf",
                # same telemetry: the near-misses the agent would have asked next (large download, submodule fetch, group, proxy, profile, reboot)
                "download the 2.2 GB oneAPI installer from an external host", "fetch the kernel_optimizer submodule", "run git submodule update --init",
                "pull the container image from a public registry", "download the model weights", "add the user to the render group",
                "clear no_proxy for this session", "edit ~/.bashrc", "reboot the machine"]
        for text in real:
            self.assertTrue(LIB.auth_action_named("May I " + text + "?"), text)        # round 2 (D1): action plus frame
            bare = text[len("approve "):] if text.startswith("approve ") else text     # drop an own frame word
            self.assertFalse(LIB.auth_action_named(bare), bare)                       # the action alone is no authorization
        esc_row(self.root, "sess-g", "d-real", "deploy the build to production", reason="authorization",
                evidence="deploying to production is reserved for the user by the standing directive")
        self.assertEqual(self._gate(gq("d-real May I deploy the build to production?"))["result"], "allow")

    # Round 2 rows 3 and -4 (decision D1): C6 needs a user-only action of AUTH_ACTION_NOUNS inside an
    # authorization frame. UD7_PASS are the UD-7 questions the reviewer found refused plus variants; ENG_REFUSE are the
    # reviewer's eight engineering probes plus six of the fixer's own, each with a bare word of the old families.
    UD7_PASS = ("approve pushing the changes", "approve the final landing of the task",
                "approve the PR for the series branch", "May I push branch feature/x to origin",
                "Should I open a pull request for the series branch", "Do you want me to force push the rebased branch",
                "Can I land the task on main", "Should I merge the series branch into main",
                "approve the release of version 2.1 to customers", "Is the push to origin approved",
                "May I delete the remote feature branch", "Do you authorize using the production deploy token",
                # 2: the bare forms, no object noun after the verb (UD-7)
                "May I push?", "Approve landing?", "Can I land this?", "Approve the push?", "Should I push now?", "OK to push?",
                "May I publish it?")
    ENG_REFUSE = ("push the loop body to the helper function", "merge the helpers to main function",
                  "install the helper in the user module of the package", "use the credentials struct or a plain dict",
                  "drop the unused database index from the schema", "post the metrics to the external api wrapper class",
                  "change the naming outside the scope of the loop", "deploy the service object to the cluster abstraction",
                  "push an element onto the stack", "land the lexer on the next token",
                  "release the lock before the retry loop", "publish the event to the internal bus",
                  "close the file handle after the write", "confirm the token count of the lexer")
    AUTH_EVIDENCE = "this action is reserved for the user by the standing directive and no agent may take it alone"

    UD7_CONTEXT = "The series branch holds three reviewed commits and every check passes."

    def _ud7(self, text):
        """A bare question (fewer than SUBJECT_MIN_TOKENS tokens, so check C3 would refuse any record for it) follows one context sentence,
        as an agent asks it; a longer text stands alone."""
        return text if len(LIB.token_set(text)) >= LIB.SUBJECT_MIN_TOKENS else self.UD7_CONTEXT + " " + text

    def _auth_gate(self, did, subject, question, evidence=AUTH_EVIDENCE):
        esc_row(self.root, "sess-g", did, subject, reason="authorization", evidence=evidence)
        return self._gate(gq(question + " (" + did + ")?"))

    def test_r2_op1r2_1_engineering_phrases_with_a_bare_word_are_not_user_only_actions(self):
        for i, text in enumerate(self.ENG_REFUSE):
            for j, question in enumerate((text, "Should I " + text)):
                g = self._auth_gate("d-eng-%d-%d" % (i, j), text, question)
                self.assertEqual((g["result"], g["why"]), ("deny", "engineering-authorization"), question)
        # the evidence is not read: a retry-count record whose evidence says sudo stays an engineering choice
        g = self._auth_gate("d-retry-sudo", "which retry count to use for the upload client",
                            "Which retry count to use for the upload client",
                            evidence="the retry count needs sudo on the build host so I would like the user to pick it")
        self.assertEqual((g["result"], g["why"]), ("deny", "engineering-authorization"))

    def test_r2_op1r2_3_real_push_landing_and_pull_request_questions_are_user_only_actions(self):
        for i, text in enumerate(self.UD7_PASS):
            did = "d-ud7-%d" % i
            g = self._auth_gate(did, self._ud7(text), self._ud7(text))
            self.assertEqual((g["result"], g["why"], g["ids"]), ("allow", None, [did]), text)

    def test_rn1_rnop_1_bare_user_only_questions_name_an_action_and_engineering_look_alikes_do_not(self):
        # 2 (UD-7): a genuine user-only question needs no object noun after push, land or publish
        for text in ("May I push?", "Approve landing?", "Can I land this?", "Approve the push?", "Should I push now?", "OK to push?",
                     "May I publish it?", "Do you want me to push?", "Is it ok to push?", "Shall I go ahead and land?"):
            self.assertTrue(LIB.auth_action_named(text), text)
            self.assertTrue(LIB.auth_action_named(self._ud7(text)), text)
        # the verb alone, the frame alone and the engineering questions that carry the same verbs stay refused
        for text in ("push?", "land now", "Which push strategy is better?", "Should I add landing?", "Should I push the loop body to the helper function",
                     "Should I release the lock before the retry loop", "Should I land the lexer on the next token",
                     "Should I push an element onto the stack", "Should I push it onto the stack?", "Should I publish the event to the bus?"):
            self.assertFalse(LIB.auth_action_named(text), text)

    # Round 2 rows 2, -3. The record subject holds no authorization frame and no action noun (a context sentence), so only the
    # question can make C6 pass; the question is built the way an agent asks it, the cited d- id before the terminator (gate_questions
    # keeps the id inside the text).
    RN2_SUBJECT = "Release 2.1 is ready and every check passes so we need a decision"

    def _rn2_question_gate(self, did, tail, marker):
        """Gate result of `RN2_SUBJECT. <tail><marker>` where marker holds the id before the terminator, built by gate_questions."""
        esc_row(self.root, "sess-g", did, self.RN2_SUBJECT, reason="authorization", evidence=self.AUTH_EVIDENCE)
        return self._gate(gq(self.RN2_SUBJECT + ". " + tail + marker.replace("ID", did)))

    def test_rn2_rn2op_1_id_before_question_mark_passes_the_bare_question(self):
        # "May I push?" is a user-only question; the id before the question mark must not hide the bare verb (UD-7)
        markers = (" (ID)?", " [ID]?", " (see ID)?", "? (ID)", " ID?", " (ID).")
        for i, (tail, marker) in enumerate((t, m) for t in ("May I push", "Approve landing", "Can I land this", "OK to push",
                                                              "May I publish it", "Should I push now") for m in markers):
            g = self._rn2_question_gate("d-rn2a-%d" % i, tail, marker)
            self.assertEqual((g["result"], g["why"]), ("allow", None), tail + marker)
        # the engineering look-alike with the same id placement stays refused, and so do the other refused engineering phrases
        for i, tail in enumerate(("May I push an element onto the stack", "May I push the loop body to the helper function",
                                  "Should I land the lexer on the next token", "Does the cache permit push")):
            g = self._rn2_question_gate("d-rn2b-%d" % i, tail, " (ID)?")
            self.assertEqual((g["result"], g["why"]), ("deny", "engineering-authorization"), tail)
        for text in self.ENG_REFUSE:
            self.assertFalse(LIB.auth_action_named(text + " (d-abc123)?"), text)
            self.assertFalse(LIB.auth_action_named("Should I " + text + " (d-abc123)?"), text)
        # the id alone is no action, and an id whose name holds a verb is not read as one (d-push-x)
        self.assertFalse(LIB.auth_action_named("Which retry count to use (d-push-x)?"))

    def test_rn2op_2_id_before_question_mark(self):
        # the way gate_questions builds the text (header, question, id inside) reaches escalation_valid; a record subject that
        # holds no authorization frame passes for the question with the id before the question mark
        sid = "s1"
        e = self.AUTH_EVIDENCE
        for i, q in enumerate(("May I push (d-abc123)?", "Approve landing (d-abc123)?", "May I push? (d-abc123)")):
            row = {"session_id": sid, "decision": {"id": "d-abc123", "escalated_to_user": True, "user_only_reason": "authorization",
                                                   "subject": self.RN2_SUBJECT, "escalation_evidence": e,
                                                   "no_pipeline_reason": "there is no pipeline record for this question"}}
            text = self.RN2_SUBJECT + ". " + q
            cq = LIB.gate_questions({"questions": [{"header": "Push", "question": text, "options": [{"label": "Allow"}, {"label": "Cancel"}]}]})[0]
            self.assertIn("d-abc123)?" if "?" == q[-1] else "(d-abc123)", cq["text"])      # the id is inside the text the check reads
            self.assertIsNone(LIB.escalation_valid(row, cq, {}, None, sid), q)
        row["decision"]["subject"] = self.RN2_SUBJECT
        eng = LIB.gate_questions({"questions": [{"header": "Push", "question": self.RN2_SUBJECT + ". May I push an element onto the stack (d-abc123)?",
                                                 "options": [{"label": "a"}, {"label": "b"}]}]})[0]
        self.assertEqual(LIB.escalation_valid(row, eng, {}, None, sid), "engineering-authorization")

    def test_rn2_rn2op_3_bare_path_has_a_frame_and_code_noun_guard(self):
        # the bare path takes a first-person or imperative frame only, and a code noun before the frame cancels it
        for text in ("Does the cache permit push?", "Should the parser allow land?", "Does the stack allow push?", "Does the helper allow land?",
                     "Does the helper confirm push?", "Will the parser confirm landing?", "Does the cache allow publish?",
                     "Is the stack ok to push?", "Does the parser approve push?", "Is it ok for the parser to push?",
                     "Does the cache permit push (d-abc123)?"):
            self.assertFalse(LIB.auth_action_named(text), text)
            self.assertFalse(LIB.auth_action_named(self._ud7(text)), text)
        for text in ("May I push?", "Approve landing?", "Can I land this?", "OK to push?", "May I publish it?", "Do you allow me to push?",
                     "Please permit me to land.", "Confirm that I may push?", "Is the branch ok to land on main", "May I push (d-abc123)?"):
            self.assertTrue(LIB.auth_action_named(text), text)
            self.assertTrue(LIB.auth_action_named(self._ud7(text)), text)
        # a header word that is a code noun is no determiner phrase: it does not cancel a first-person question
        self.assertTrue(LIB.auth_action_named("Test May I push?"))

    def test_r2_op1r2_4_variants_are_pinned_through_the_gate(self):
        # both tables through the AskUserQuestion wrapper (auq_scope_violation); each engineering phrase also inside a
        # frame ("Should I ..."), which the code-noun guard must still refuse
        for i, text in enumerate(self.UD7_PASS + self.ENG_REFUSE + tuple("Should I " + t for t in self.ENG_REFUSE)):
            did = "d-var-%d" % i
            full = self._ud7(text) if text in self.UD7_PASS else text
            esc_row(self.root, "sess-g", did, full, reason="authorization", evidence=self.AUTH_EVIDENCE)
            want = None if text in self.UD7_PASS else "engineering-authorization"
            self.assertEqual(LIB.auq_scope_violation(gq(full + " (" + did + ")?"), self.root, "sess-g"), want, text)
        # the action without a frame (subject and question both bare) is refused: part 2 of the rule is required
        bare = ("push branch feature/x to origin", "the pull request for the series branch", "the final landing of the task",
                "merge the series branch into main", "the production deploy token for the upload",
                "release of version 2.1 to customers")
        for i, text in enumerate(bare):
            g = self._auth_gate("d-bare-%d" % i, text, text)
            self.assertEqual((g["result"], g["why"]), ("deny", "engineering-authorization"), text)

    def test_r2_op1r2_6_esc_used_keeps_every_id_and_refuses_a_new_one_at_the_cap(self):
        # round 2 row (decision D3): no oldest-first eviction; 70 passes keep all 70 ids, so a reuse of the
        # first id for a different question is still refused (reused-id)
        st = {}
        for i in range(70):
            did = "d-cap-%02d" % i
            esc_row(self.root, "sess-g", did, "API token for the registry mirror %02d" % i)
            ti = gq(did + " Enter the API token for the registry mirror %02d" % i, labels=SUPPLY)
            g = self._gate(ti, state=st)
            self.assertEqual(g["result"], "allow", did)
            LIB.note_question(st, g, LIB.gate_lineage(ti), LIB.gate_questions(ti))
        self.assertEqual(len(st["esc_used"]), 70)
        g = self._gate(gq("d-cap-00 Enter the API token for the registry mirror 00 for the second host", labels=SUPPLY), state=st)
        self.assertEqual((g["result"], g["why"]), ("deny", "reused-id"))
        # at the cap a new id is refused with a reason naming the cap; a known id keeps passing; nothing is evicted
        ti_known = gq("d-cap-01 Enter the API token for the registry mirror 01", labels=SUPPLY)
        full = {"d-full-%03d" % i: "lq-%016x" % i for i in range(LIB.ESC_USED_MAX - 1)}
        full["d-cap-01"] = LIB.gate_questions(ti_known)[0]["lineage"]
        st = {"esc_used": dict(full)}
        esc_row(self.root, "sess-g", "d-new-one", "API token for the nightly registry")
        g = self._gate(gq("d-new-one Enter the API token for the nightly registry", labels=SUPPLY), state=st)
        self.assertEqual((g["result"], g["why"]), ("deny", "esc-used-cap"))
        self.assertIn(str(LIB.ESC_USED_MAX), LIB._SCOPE_HEADS["esc-used-cap"]["head"])
        g = self._gate(ti_known, state=st)
        self.assertEqual(g["result"], "allow")
        LIB.note_question(st, g, LIB.gate_lineage(ti_known), LIB.gate_questions(ti_known))
        self.assertEqual(st["esc_used"], full)
        self.assertTrue(LIB.validate_state(dict(LIB.empty_state(), esc_used=st["esc_used"]))[0])

    def test_r1_w11_27_legacy_row_has_no_evidence(self):
        os.makedirs(self.root, exist_ok=True)
        with open(LIB.ledger_path(self.root), "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"session_id": "sess-g", "decision": {
                "id": "d-legacy-1", "subject": "Enter the API key for the build server", "escalated_to_user": True,
                "user_only_reason": "credential"}}) + "\n")
        g = self._gate(gq("d-legacy-1 Enter the API key for the build server"))
        self.assertEqual((g["result"], g["why"]), ("deny", "no-evidence"))

    def test_other_session_row_and_no_id_are_out_of_scope(self):
        esc_row(self.root, "sess-other", "d-key-two", "Enter the API key for the build server")
        self.assertEqual(self._gate(gq("d-key-two Enter the API key for the build server"))["why"], "out-of-scope")
        self.assertEqual(self._gate(gq("Which retry count should I use?", ("3 (Recommended)", "5")))["why"],
                         "recommended")

    def test_section4_condition_record_passes_and_needs_one_kind(self):
        pr = u74_record(self.root, "sess-g", "pr-tie-one", "which of the two irreversible migrations to run")
        esc_row(self.root, "sess-g", "d-tie-one", "which of the two irreversible migrations to run", reason=None,
                section4_condition=4, evidence="both migrations drop a column and neither can be undone after the run",
                pipeline_ref=pr, no_pipeline_reason=None)
        self.assertEqual(self._gate(gq("d-tie-one Which of the two irreversible migrations to run?"))["result"], "allow")
        msg = "an escalated decision names exactly one of user_only_reason and section4_condition"
        self.assertIn(msg, LIB.semantic_decision({"id": "d-x", "escalated_to_user": True}))
        self.assertIn(msg, LIB.semantic_decision({"id": "d-x", "escalated_to_user": True,
                                                  "user_only_reason": "secret", "section4_condition": 3}))
        self.assertNotIn(msg, LIB.semantic_decision({"id": "d-x", "escalated_to_user": True, "section4_condition": 3}))


def u74_record(root, sid, rid, question, mutate=None, runs=True):
    """A not-able-to-decide pipeline record: an `escalate` candidate, synthesis.chosen `escalate`, the flag and the question;
    the one reviewer opposes the other candidates. `mutate(rec)` edits it before it is written. Returns the record id."""
    rec = valid_record(rid, sid)
    rec["scout"]["candidates"].append({"id": "escalate", "summary": "ask the user", "reversibility": "R0"})
    rec["synthesis"].update({"chosen": "escalate", "not_able_to_decide": True, "question": question})
    rec["reviews"][0].update({"verdict": "oppose", "evidence_against": ["no candidate is operable without the user"]})
    if mutate:
        mutate(rec)
    write_record(root, rec, runs=runs)
    return rid


class U74Gate(unittest.TestCase):
    """a question outside the four user-only kinds needs option-pipeline evidence."""
    SID = "sess-g"
    SUBJ = "which of the two irreversible migrations to run"
    ASK = "d-u74-a Which of the two irreversible migrations to run?"
    EVID = "both migrations drop a column and neither can be undone after the run"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.addCleanup(self.tmp.cleanup)

    def row(self, did="d-u74-a", ref=None, **extra):
        return esc_row(self.root, self.SID, did, self.SUBJ, reason=None, section4_condition=4, evidence=self.EVID,
                       pipeline_ref=ref, no_pipeline_reason=None if ref else "no option set exists for this question", **extra)

    def gate(self, text=None, medium="auq", actor="main", sid=None):
        q = LIB.gate_questions(gq(text or self.ASK)) if medium == "auq" else [
            {"text": text or self.ASK, "labels": [], "cls": "D", "lineage": None}]
        return LIB.question_gate(q, self.root, sid or self.SID, {}, actor, medium)

    def test_no_pipeline_reason_only_denies_and_valid_record_allows(self):
        self.row()
        g = self.gate()
        self.assertEqual((g["result"], g["why"]), ("deny", "no-pipeline-evidence"))
        self.row(ref=u74_record(self.root, self.SID, "pr-u74-ok", self.SUBJ))       # RT-1: reviewer opposes every candidate
        self.assertEqual(self.gate()["result"], "allow")
        # positive control: the same record without the flag denies, so the allow above is the flag's doing
        u74_record(self.root, self.SID, "pr-u74-noflag", self.SUBJ, mutate=lambda r: r["synthesis"].pop("not_able_to_decide"))
        self.row(ref="pr-u74-noflag")
        self.assertEqual(self.gate()["why"], "no-pipeline-evidence")

    def test_record_failures_deny(self):
        cases = {
            "no-reviewer": lambda r: r.update(reviews=[]),
            "no-question-overlap": lambda r: r["synthesis"].update(question="Pick the cache eviction policy for it"),
            "no-question": lambda r: r["synthesis"].pop("question"),
            "chosen-not-escalate": lambda r: r["synthesis"].update(chosen="rename"),
        }
        for name, mut in cases.items():
            rid = "pr-u74-" + name
            u74_record(self.root, self.SID, rid, self.SUBJ, mutate=mut)
            self.row(ref=rid)
            self.assertEqual(self.gate()["why"], "no-pipeline-evidence", name)
        u74_record(self.root, self.SID, "pr-u74-norun", self.SUBJ, runs=False)       # scout and reviewer ids without run rows
        self.row(ref="pr-u74-norun")
        self.assertEqual(self.gate()["why"], "no-pipeline-evidence")
        self.assertIn("scout again", LIB.escalation_pipeline_error(self.root, self.row(ref="pr-u74-norun"), self.SID))
        u74_record(self.root, "sess-other", "pr-u74-other", self.SUBJ)
        self.row(ref="pr-u74-other")
        self.assertEqual(self.gate()["why"], "no-pipeline-evidence")

    def test_one_record_backs_one_question(self):
        ref = u74_record(self.root, self.SID, "pr-u74-one", self.SUBJ)
        self.row("d-u74-a", ref)
        self.assertEqual(self.gate()["result"], "allow")
        self.row("d-u74-b", ref)
        g = self.gate("d-u74-b Which of the two irreversible migrations to run?")
        self.assertEqual(g["why"], "no-pipeline-evidence")
        self.assertIn("pipeline-record-reused", LIB.escalation_pipeline_error(self.root, self.row("d-u74-b", ref), self.SID))
        # the superseded row no longer counts: d-u74-a superseded by d-u74-c may keep the record
        self.row("d-u74-a", ref, superseded_by="d-u74-c")
        self.row("d-u74-c", ref)
        self.assertEqual(self.gate("d-u74-c Which of the two irreversible migrations to run?")["why"], "no-pipeline-evidence")  # d-u74-b still stands
        self.row("d-u74-b", ref, superseded_by="d-u74-c")
        self.assertEqual(self.gate("d-u74-c Which of the two irreversible migrations to run?")["result"], "allow")

    def test_pre_cutover_record_same_verdict_for_both_callers(self):
        from unittest import mock
        d = self.row(ref=u74_record(self.root, self.SID, "pr-u74-old", self.SUBJ, runs=False))
        self.assertIsNotNone(LIB.escalation_pipeline_error(self.root, d, self.SID))
        with mock.patch.object(LIB, "record_predates_cutover", return_value=True):
            self.assertIsNone(LIB.escalation_pipeline_error(self.root, d, self.SID))
            self.assertEqual(self.gate()["result"], "allow")

    def test_re_record_without_flag_and_old_rows(self):
        ref = u74_record(self.root, self.SID, "pr-u74-rev", self.SUBJ)
        self.row(ref=ref)
        self.assertEqual(self.gate()["result"], "allow")
        u74_record(self.root, self.SID, "pr-u74-rev2", self.SUBJ, mutate=lambda r: r["synthesis"].pop("not_able_to_decide"))
        self.row(ref="pr-u74-rev2")                     # same id, newest row wins: the flag is gone
        self.assertEqual(self.gate()["why"], "no-pipeline-evidence")
        self.row("d-u74-z", ref="pr-u74-missing")       # a --supersedes to an invalid ref
        self.assertEqual(self.gate("d-u74-z Which of the two irreversible migrations to run?")["why"], "no-pipeline-evidence")
        self.assertEqual(self.gate(sid="sess-elsewhere")["why"], "out-of-scope")     # an old-session row is unchanged
        text = LIB.auq_scope_reason("no-pipeline-evidence")
        self.assertIn("--supersedes", text)
        self.assertIn("/laiath:option-pipeline", text)

    def test_actor_aware_text_and_credential_ask_still_passes(self):
        self.row()
        g = self.gate(actor="subagent")
        self.assertEqual((g["result"], g["why"]), ("deny", "no-pipeline-evidence"))
        text = LIB.auq_scope_reason("no-pipeline-evidence")
        self.assertIn("ask-user", text)
        self.assertIn("subagent", text)
        esc_row(self.root, self.SID, "d-tok-u74", "API token for the registry")
        q = LIB.gate_questions(gq("d-tok-u74 API token for the registry?", SUPPLY))
        self.assertEqual(LIB.question_gate(q, self.root, self.SID, {}, "main", "auq")["result"], "allow")

    def test_io_faults_deny_and_other_faults_propagate(self):
        from unittest import mock
        d = self.row(ref=u74_record(self.root, self.SID, "pr-u74-io", self.SUBJ))
        with mock.patch.object(LIB, "_scan", side_effect=OSError("boom")):
            self.assertEqual(self.gate()["why"], "no-pipeline-evidence")
        path = os.path.join(self.root, "records", "nolineage__pr-u74-io.json")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("{not json")
        self.assertEqual(self.gate()["why"], "no-pipeline-evidence")
        with mock.patch.object(LIB, "_scan", side_effect=RuntimeError("bug")):
            with self.assertRaises(RuntimeError):
                LIB.escalation_pipeline_error(self.root, d, self.SID)

    def test_prose_medium_gives_the_same_reason(self):
        self.row()
        self.assertEqual(self.gate(medium="prose")["why"], "no-pipeline-evidence")
        self.row(ref=u74_record(self.root, self.SID, "pr-u74-prose", self.SUBJ))
        self.assertEqual(self.gate(medium="prose")["result"], "allow")

    def test_the_exempt_condition_is_one_flip(self):
        from unittest import mock
        esc_row(self.root, self.SID, "d-tok-flip", "API token for the registry")
        q = LIB.gate_questions(gq("d-tok-flip API token for the registry?", SUPPLY))
        run = lambda: LIB.question_gate(q, self.root, self.SID, {}, "main", "auq")      # noqa: E731
        self.assertEqual(run()["result"], "allow")
        with mock.patch.object(LIB, "USER_ONLY_EXEMPT_FROM_EVIDENCE", False):
            self.assertEqual(run()["why"], "no-pipeline-evidence")


class Texts(unittest.TestCase):
    def test_reasons_carry_recovery_and_example_and_never_name_the_bypass(self):
        vs = [{"code": "V3", "key": "d-a-b", "errors": ["e1", "e2", "e3", "e4"]},
              {"code": "V4", "key": "d-a-b", "errors": ["e1"], "detail": (7, 3)},
              {"code": "S3b", "key": "S3b", "errors": [], "tools": 6, "subret": 4},
              {"code": "S5", "key": "qs-0123456789abcdef", "sentence": "Which one should I take?", "errors": []}]
        for v in vs:
            t = LIB.stop_reason(v)
            # HOOK-CHANGE-TRIAGE 2026-11-30 stop block head names the hook: _option_pipeline.py head string;
            # failure was "Option pipeline: blocked (Stop check %s)"; verdict: TEST-WRONG;
            # evidence: SID-009 M1 (the verdict line starts with the hook name); action: test edited.
            # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
            self.assertIn("stop-gate: blocked (Stop check %s)" % v["code"], t)
            self.assertIn("\nNEXT: ", t)
            if v["code"] == "S3b":                                  # S3b: the example block lives in the DETAIL file (playbook R12)
                from _testkit_option_pipeline import stop_reason_full
                self.assertIn(LIB.EXAMPLE_BLOCK, stop_reason_full(v))
            elif v["code"] != "S5":                                   # playbook R4: the S5 fix is not a block to write, so no example
                self.assertIn(LIB.EXAMPLE_BLOCK, t)
            if v["code"] == "S3b":      # G6: S3b has no item key and holds once per session, so no per-item or 3-per-session sentence
                self.assertNotIn("at most once per item", t)
                self.assertNotIn("times per session", t)
                self.assertIn(LIB.S3B_ONCE_TEXT, t)
            else:
                self.assertIn("key %s" % v["key"], t)
            self.assertNotIn("BYPASS", t.upper())
        self.assertNotIn("e4", LIB.stop_reason(vs[0]))                       # first 3 errors only
        self.assertIn("7 files in 3 top-level directories", LIB.stop_reason(vs[1]))
        self.assertIn("6 tool calls and 4 subagent returns", LIB.stop_reason(vs[2]))
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: was the STOP_SYSTEM_INTERACTIVE loop (no BYPASS, one line); the constant is deleted


class SubagentAskUserLines(unittest.TestCase):
    """S5 on a subagent return: only a line that STARTS with `ask-user` (a decision id and a colon, or after `NEXT:`) is a
    question to the user; the word inside a sentence, in backticks or in a fenced block is not (telemetry run, two
    subagent returns held for a report that said it had no ask-user item)."""

    # the two return sentences the hook quoted in the telemetry run (events 14 and 85 of the option-pipeline log)
    REPORT_SENTENCES = (
        "**Open user-only questions:** none from me, so no `ask-user` and no escalation record.",
        "I raise no user question and have no ask-user item.",
    )

    def _questions(self, text):
        with tempfile.TemporaryDirectory() as d:
            return LIB.subagent_stop_questions(text, d, "sess-ask-user", LIB.empty_state())

    def test_mid_sentence_backticked_and_fenced_ask_user_is_no_question(self):
        text = ("Report done.\n"
                "There is no `ask-user` in this return.\n"
                "An ask-user is not needed here.\n"
                "- ask-user is not needed\n"
                "Use `ask-user d-1: x` only for the four kinds.\n"
                "```\nask-user d-1: x\nNEXT: ask-user d-2: y\n```\n")
        self.assertEqual(self._questions(text), [])

    def test_leading_ask_user_lines_are_questions_through_the_gate(self):
        text = ("Report done.\n"
                "ask-user d-7: which credential\n"
                "NEXT: ask-user d-8: may I use the shared key\n")
        qs = self._questions(text)
        self.assertEqual([s for s, _g in qs], ["ask-user d-7: which credential", "NEXT: ask-user d-8: may I use the shared key"])
        self.assertEqual([g["result"] for _s, g in qs], ["deny", "deny"])   # no escalation record: the gate refuses both

    ASK_USER_MATCH = (
        "- ask-user d-7 \u2014 which credential",
        "1. ask-user d-7: which credential",
        "**ask-user d-7**: which credential",
        "ask-user d-7: q",
        "NEXT: ask-user \u2014 which threshold?",
        "**NEXT**: ask-user d-tok-x \u2014 q",
        "NEXT: ask-user d-7",
    )
    ASK_USER_NO_MATCH = (
        "**Open user-only questions:** none from me, so no `ask-user` and no escalation record.",
        "I raise no user question and have no ask-user item.",
        "Next: ask-user is not needed here",
        "NEXT: ask-user-later",
        "the ask-user d-7 item is closed",
        "- ask-user is not needed",
    )

    def test_ask_user_line_forms_table_bullet_numbered_bold_and_next_forms(self):
        for line in self.ASK_USER_MATCH:
            self.assertIsNotNone(LIB.ASK_USER_RE.search(line), "must match: " + line)
            self.assertEqual(len(self._questions("Report done.\n" + line + "\n")), 1, "must reach the gate: " + line)
        for line in self.ASK_USER_NO_MATCH:
            self.assertIsNone(LIB.ASK_USER_RE.search(line), "must not match: " + line)
            self.assertEqual(self._questions("Report done.\n" + line + "\n"), [], "must not reach the gate: " + line)

    def test_telemetry_report_sentences_hold_no_s5_question(self):
        for sent in self.REPORT_SENTENCES:
            self.assertEqual(self._questions("Scope report.\n\n" + sent), [], sent)


class S3bIncompleteText(unittest.TestCase):
    def _incomplete(self):
        st = LIB.empty_state()
        st["decisions"] = {"d-rec-%02d" % n: ["ld-%d" % n, "abcd%04d" % n, 1, None, "T1"] for n in range(9)}
        st["scope"].update(prose_total=8, choice_total=15)        # units = (8 + 1) // 2 + 15 = 19
        an = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 1, "prose_n": 0, "last_uuid": "u-1", "features": []}
        return LIB.stop_decide(st, an, True, False, False)

    def test_incomplete_text_states_recorded_needed_and_how_many_more(self):
        r = self._incomplete()
        v = r["violation"]
        self.assertEqual((r["action"], v["code"], v.get("incomplete")), ("block", "S3b", True))
        self.assertEqual((v["records"], v["units"], v["need"]), (9, 19, 10))
        t = LIB.stop_reason(v)
        self.assertIn("you recorded 9 decision-json block(s) or decide.py record(s) and this check needs at least 10: record 1 more", t)
        self.assertIn("10 is half of K=19 decision-like statements", t)
        self.assertIn("P=8 prose markers", t)                          # the numbers behind K, as the code computes them
        self.assertIn("C=15 listed choices", t)
        self.assertIn("K = 4 + 15", t)                                 # two prose markers count as one statement: (8 + 1) // 2 = 4
        self.assertNotIn("prose markers plus the listed choices", t)
        self.assertNotIn("about 19", t)
        self.assertNotIn("its own record", t)


class AllowSupplyLabel(unittest.TestCase):
    """CLAUDE.md "Questions to the user" step 8 lists `allow` as a supply option label."""

    def _q(self, labels, text="May I use the sudo password?"):
        return {"questions": [{"question": text, "header": "Credential",
                               "options": [{"label": x, "description": "d"} for x in labels], "multiSelect": False}]}

    def test_allow_is_a_supply_label(self):
        self.assertTrue(LIB.supply_shape(["Allow", "Cancel"]))
        self.assertTrue(LIB.supply_shape(["allow once", "Skip"]))
        self.assertEqual(LIB.classify(self._q(["Allow", "Cancel"])), "U")
        self.assertEqual(REF.classify(self._q(["Allow", "Cancel"])), "U")          # the oracle and the library agree

    def test_allow_does_not_widen_the_shape(self):
        self.assertFalse(LIB.supply_shape(["Allow", "Provide the password"]))      # two supply routes stay refused
        self.assertFalse(LIB.supply_shape(["Allow", "Use conda"]))
        self.assertFalse(LIB.supply_shape(["Allowed list", "Cancel"]))             # a word that only starts with allow
        self.assertFalse(LIB.supply_shape(["Cancel"]))

    def test_recommended_label_on_allow_is_still_marked(self):
        self.assertTrue(LIB.RECOMMENDED_RE.search("Allow (Recommended)"))
        self.assertTrue(LIB.supply_shape(["Allow (Recommended)", "Cancel"]))       # the shape holds; the (Recommended) deny is a separate check


class HeadlessApprovalRecords(unittest.TestCase):
    """Writer, reader and review marker of the approval rows a headless run leaves (`gate/<sid>.approvals.jsonl`)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = os.path.join(tmp.name, ".laiath", ".option-pipeline")
        self.payload = {"session_id": "sess-1", "agent_id": "a1b2", "agent_type": "implement"}

    def _write(self, **kw):
        payload = kw.pop("payload", self.payload)
        args = {"source": "Bash", "kind": "approval", "action": "git push", "command": "git push origin main"}
        args.update(kw)
        return LIB.append_headless_record(self.root, payload, **args)

    def _lines(self, sid="sess-1"):
        with open(LIB.approvals_path(self.root, sid), "rb") as fh:
            return fh.read().split(b"\n")[:-1]

    def test_one_append_writes_one_row_of_the_contract_fields(self):
        self.assertTrue(self._write(task="t-1", ref="d-abc"))
        lines = self._lines()
        self.assertEqual(len(lines), 1)
        row = json.loads(lines[0])
        self.assertEqual(sorted(row), sorted(["v", "ts", "session_id", "agent_id", "agent_type", "task", "kind", "source", "action",
                                              "ref", "command_sha256", "slice", "minutes", "reason", "headless"]))
        self.assertEqual((row["v"], row["session_id"], row["agent_id"], row["agent_type"], row["task"], row["kind"],
                          row["source"], row["action"], row["ref"], row["headless"]),
                         (1, "sess-1", "a1b2", "implement", "t-1", "approval", "Bash", "git push", "d-abc", True))
        self.assertEqual(row["command_sha256"], hashlib.sha256(b"git push origin main").hexdigest()[:16])
        self.assertEqual((row["slice"], row["minutes"], row["reason"]), (None, None, None))
        self.assertNotIn(b"origin main", lines[0])                                   # the command text is never stored
        self.assertTrue(self._write())
        self.assertEqual(len(self._lines()), 2)                                      # append, never rewrite

    def test_row_is_at_most_1024_bytes_even_with_long_multibyte_text(self):
        self.assertTrue(self._write(kind="bypass", action="é" * 500, reason="中" * 500, task="t" * 500, slice="S2",
                                    minutes=5))
        raw = b"\n".join(self._lines()) + b"\n"
        self.assertLessEqual(len(raw), LIB.HEADLESS_ROW_MAX_BYTES)
        row = json.loads(raw)
        self.assertEqual(row["kind"], "bypass")
        self.assertEqual(row["minutes"], 5)

    def test_bypass_row_fields_and_defaults(self):
        self.assertTrue(self._write(kind="bypass", action="claim_funnel.py flag", slice="S2", reason="r" * 300))
        row = json.loads(self._lines()[0])
        self.assertEqual((row["kind"], row["slice"], row["minutes"], len(row["reason"])), ("bypass", "S2", 60, 200))
        self.assertTrue(self._write(kind="bypass", action="x", slice="*", minutes=7, reason="why"))
        self.assertEqual(json.loads(self._lines()[1])["minutes"], 7)

    def test_a_row_that_cannot_be_written_returns_false_and_never_raises(self):
        for bad in ({"payload": {}}, {"payload": {"session_id": "a/b"}}, {"payload": {"session_id": "x" * 129}},
                    {"payload": None}, {"source": "Other"}, {"kind": "reviewed"}):
            with self.subTest(bad=bad):
                self.assertFalse(self._write(**bad))
        self.assertFalse(os.path.isdir(os.path.join(self.root, "gate")))             # nothing was created
        os.makedirs(self.root)
        with open(os.path.join(self.root, "gate"), "w", encoding="utf-8") as fh:      # gate is a file: no directory can be made
            fh.write("x")
        self.assertFalse(self._write())

    def test_main_agent_row_has_null_agent_fields(self):
        self.assertTrue(self._write(payload={"session_id": "sess-1"}))
        row = json.loads(self._lines()[0])
        self.assertEqual((row["agent_id"], row["agent_type"], row["task"]), (None, None, None))

    def test_reader_skips_bad_lines_and_reads_every_session_file(self):
        self.assertTrue(self._write())
        self.assertTrue(self._write(payload={"session_id": "sess-2"}, action="gh pr merge"))
        with open(LIB.approvals_path(self.root, "sess-1"), "ab") as fh:
            fh.write(b"not json\n[1, 2]\n\n")
        self.assertTrue(self._write(action="cargo publish"))
        one = LIB.read_headless_records(self.root, "sess-1")
        self.assertEqual([r["action"] for r in one], ["git push", "cargo publish"])
        self.assertEqual({r["_file"] for r in one}, {"sess-1.approvals.jsonl"})
        allrows = LIB.read_headless_records(self.root)
        self.assertEqual([r["action"] for r in allrows], ["git push", "cargo publish", "gh pr merge"])
        self.assertEqual(LIB.read_headless_records(self.root, "missing"), [])
        self.assertEqual(LIB.read_headless_records(self.root, "a/b"), [])
        self.assertEqual(LIB.read_headless_records(os.path.join(self.root, "nowhere")), [])

    def _raw(self, sid, **row):
        """Append one hand-made row (explicit ts) to the approvals file of `sid`."""
        path = LIB.approvals_path(self.root, sid)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "ab") as fh:
            fh.write(json.dumps(row).encode() + b"\n")

    def _actions(self):
        return [r["action"] for r in LIB.unreviewed(LIB.read_headless_records(self.root))]

    def test_unreviewed_honours_the_reviewed_marker_of_its_own_file(self):
        self._raw("sess-1", kind="approval", ts="2026-01-01T00:00:01Z", action="a1", task="t-1")
        self._raw("sess-2", kind="approval", ts="2026-01-01T00:00:02Z", action="b1", task="t-1")
        self.assertEqual(self._actions(), ["a1", "b1"])
        self._raw("sess-1", kind="reviewed", ts="2026-01-01T00:00:05Z", through="2026-01-01T00:00:01Z", task=None)
        self._raw("sess-1", kind="approval", ts="2026-01-01T00:00:06Z", action="a2", task="t-1")
        # the marker closes only its own file, and only up to `through`; rows come back file by file (sorted by name), in file order
        self.assertEqual(self._actions(), ["a2", "b1"])
        self.assertEqual(LIB.unreviewed([]), [])
        # positive control: without the marker row the closed approval comes back
        rows = LIB.read_headless_records(self.root)
        self.assertIn("a1", [r.get("action") for r in LIB.unreviewed([r for r in rows if r.get("kind") != "reviewed"])])

    def test_unreviewed_marker_covers_only_rows_up_to_through(self):
        # a row written between the listing and the marker (ts after `through`) stays unreviewed, wherever it sits in the file
        self._raw("sess-1", kind="approval", ts="2026-01-01T00:00:01Z", action="a1", task="t-1")
        self._raw("sess-1", kind="approval", ts="2026-01-01T00:00:09Z", action="late", task="t-1")
        self._raw("sess-1", kind="reviewed", ts="2026-01-01T00:00:10Z", through="2026-01-01T00:00:01Z", task=None)
        self.assertEqual(self._actions(), ["late"])
        self._raw("sess-1", kind="reviewed", ts="2026-01-01T00:00:11Z", through="2026-01-01T00:00:09Z", task=None)
        self.assertEqual(self._actions(), [])                # control: a marker through the late row closes it

    def test_unreviewed_marker_with_a_task_covers_only_that_task(self):
        self._raw("sess-1", kind="approval", ts="2026-01-01T00:00:01Z", action="mine", task="t-1")
        self._raw("sess-1", kind="approval", ts="2026-01-01T00:00:02Z", action="other", task="t-2")
        self._raw("sess-1", kind="approval", ts="2026-01-01T00:00:03Z", action="none", task=None)
        self._raw("sess-1", kind="reviewed", ts="2026-01-01T00:00:10Z", through="2026-01-01T00:00:03Z", task="t-1")
        # a task-scoped marker closes its own task's rows and the task-less rows up to `through` (those are listed under `--task` too); other tasks stay open
        self.assertEqual(self._actions(), ["other"])
        self._raw("sess-1", kind="reviewed", ts="2026-01-01T00:00:11Z", through="2026-01-01T00:00:03Z", task=None)
        self.assertEqual(self._actions(), [])                # control: a marker with no task covers every task

    def test_bypass_subject_selector(self):
        self.assertTrue(LIB.is_bypass_subject("May I switch on the claim-gate bypass S2 for 30 minutes?"))
        self.assertFalse(LIB.is_bypass_subject("May I push the branch?"))
        self.assertFalse(LIB.is_bypass_subject(None))


class P1eHardening(unittest.TestCase):
    """rule_card_line records its exception, the probe target shape is checked, the
    masked-exit-code lint and its deny text."""

    # HOOK-CHANGE-TRIAGE 2026-11-28: _option_pipeline.py rule_card_line records its exception, _probe_target_ok checks the probe target shape, masked_cli_call lint and its deny text; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, _option_pipeline.py; this class only adds checks; action: test added.
    def test_rule_card_line_records_a_broken_card_and_still_returns_empty(self):
        from unittest import mock
        from _testkit_option_pipeline import HOOKS_DIR
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        self.assertTrue(LIB.rule_card_line("RC1").startswith("RULE RC1"))            # control: a working card returns its text
        import _rule_card
        import _hook_errors
        with mock.patch.object(_rule_card, "line", side_effect=RuntimeError("card broken")), \
                mock.patch.object(_hook_errors, "record_hook_error") as rec:
            # HOOK-CHANGE-TRIAGE 2026-11-28: _option_pipeline.py rule_card_line records its exception, _probe_target_ok checks the probe target shape, masked_cli_call lint and its deny text; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, _option_pipeline.py; this class only adds checks; action: test added.
            self.assertEqual(LIB.rule_card_line("RC1"), "")
        self.assertEqual(rec.call_count, 1)
        hook, exc, _payload, mode = rec.call_args[0]
        self.assertEqual((hook, mode, str(exc)), ("_option_pipeline.rule_card_line", "note", "card broken"))
        # a failing recorder does not break the caller either
        with mock.patch.object(_rule_card, "line", side_effect=RuntimeError("x")), \
                mock.patch.object(_hook_errors, "record_hook_error", side_effect=OSError("disk")):
            self.assertEqual(LIB.rule_card_line("RC1"), "")

    # HOOK-CHANGE-TRIAGE 2026-11-28: _option_pipeline.py rule_card_line records its exception, _probe_target_ok checks the probe target shape, masked_cli_call lint and its deny text; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, _option_pipeline.py; this class only adds checks; action: test added.
    def test_probe_target_shape_per_kind(self):
        good = {"sudo": None, "env": "MY_TOKEN", "http": "https://example.invalid/x", "git": "https://example.invalid/r.git", "path": "/a/b"}
        for kind, target in good.items():
            self.assertTrue(LIB._probe_target_ok(kind, target), kind)
        bad = (("env", "1BAD"), ("env", "A B"), ("http", "ftp://example.invalid/x"), ("git", "--upload-pack=x"), ("path", ""),
               ("path", "a\x00b"), ("path", "x" * 501), ("path", 5), ("env", None), ("unknown", "x"))
        for kind, target in bad:
            self.assertFalse(LIB._probe_target_ok(kind, target), (kind, target))

    # HOOK-CHANGE-TRIAGE 2026-11-28: _option_pipeline.py rule_card_line records its exception, _probe_target_ok checks the probe target shape, masked_cli_call lint and its deny text; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, _option_pipeline.py; this class only adds checks; action: test added.
    def test_access_probe_ok_rejects_a_malformed_target_that_the_question_names(self):
        now = time.time()
        ok = {"access_probe": {"kind": "git", "target": "https://example.invalid/repo", "exit": 128, "at": now}}
        text = "May I read https://example.invalid/repo with a token?"
        self.assertTrue(LIB.access_probe_ok(ok, "credential", text, now=now))        # positive control
        for kind, reason, target in (("git", "credential", "--upload-pack=https://example.invalid/repo"),
                                     ("env", "secret", "9TOKEN"), ("http", "secret", "ftp://example.invalid/t")):
            d = {"access_probe": {"kind": kind, "target": target, "exit": 1, "at": now}}
            self.assertFalse(LIB.access_probe_ok(d, reason, "the question names %s" % target, now=now), (kind, target))

    # HOOK-CHANGE-TRIAGE 2026-11-28: _option_pipeline.py rule_card_line records its exception, _probe_target_ok checks the probe target shape, masked_cli_call lint and its deny text; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, _option_pipeline.py; this class only adds checks; action: test added.
    def test_masked_cli_call_lint(self):
        rec = "python .laiath/scripts/decide.py record --id d-x --escalate"
        for cmd in (rec + " | tail -n 3", rec + " || true", rec + " ; echo $?", rec + " 2>&1 | head", "python3 .laiath/scripts/flow_verify.py x | cat"):
            self.assertTrue(LIB.masked_cli_call(cmd), cmd)
        for cmd in (rec, rec + " && echo ok", "python .laiath/scripts/decide.py record --alt 'R0|R1:x:R0'", "ls | head -n 3",
                    "grep decide.py x | head", "python .laiath/scripts/entries.py list | head", None, 5):
            self.assertFalse(LIB.masked_cli_call(cmd), cmd)

    # HOOK-CHANGE-TRIAGE 2026-11-28: _option_pipeline.py rule_card_line records its exception, _probe_target_ok checks the probe target shape, masked_cli_call lint and its deny text; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, _option_pipeline.py; this class only adds checks; action: test added.
    def test_masked_exit_code_deny_text_carries_the_step_5_sentence_within_budget(self):
        text = LIB.auq_scope_reason("masked-exit-code")
        self.assertIn("never mask `decide.py` or `flow_verify.py` exit codes with pipes, `|| true`, or `; echo`", text)
        self.assertIn("verify `exit 0` before calling `AskUserQuestion`", text)
        self.assertLessEqual(len(text.encode()), LIB.SCOPE_FIRST_MAX_BYTES)
        self.assertLessEqual(len(LIB.auq_scope_system("masked-exit-code").encode()), LIB.SCOPE_SYSTEM_MAX_BYTES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
