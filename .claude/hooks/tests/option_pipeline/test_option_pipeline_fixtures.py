#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Wrapper test for the option-pipeline v2 replay fixtures.

Runs `fixtures/check_fixtures.py` as a subprocess, then verifies the fixtures against the reference
implementation in `fixtures/reference_impl.py`: golden lineage hashes for the pinned normalisation,
AskUserQuestion classes and hook hints, the S5 regex, the synthetic credential, prefilled and
subagent cases, and the Stop-hook transcript builder (every decision-json block validates against
the schema; the V4 inputs, S3b and S5 variants are what their expectations claim).

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_fixtures.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_option_pipeline_fixtures.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
FX = os.path.join(HERE, "fixtures")
REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
SCHEMA_DIR = os.path.join(REPO_ROOT, ".laiath", "schemas", "option-pipeline")
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REF = _load("reference_impl", os.path.join(FX, "reference_impl.py"))
TB = _load("transcript_builder", os.path.join(FX, "transcript_builder.py"))
CHK = _load("check_schemas", os.path.join(SCHEMA_DIR, "check_schemas.py"))
DEC_SCHEMA = json.load(open(os.path.join(SCHEMA_DIR, "decision-json.schema.json"), encoding="utf-8"))


def fx(name):
    with open(os.path.join(FX, name), encoding="utf-8") as fh:
        return json.load(fh)


class FixtureChecker(unittest.TestCase):
    def test_check_fixtures_exits_zero(self):
        p = subprocess.run([sys.executable, "-I", os.path.join(FX, "check_fixtures.py")],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue(p.stdout.startswith("OK"))


class GoldenLineage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = fx("golden_lineage.json")

    def test_stopword_list_is_pinned(self):
        self.assertEqual(self.g["stopwords_sha256"], REF.STOPWORDS_SHA256)
        self.assertEqual(self.g["stopword_count"], len(REF.STOPWORDS))

    def test_golden_hashes_and_tokens(self):
        for c in self.g["cases"]:
            self.assertEqual(REF.lineage_id(c["tool_input"]), c["lineage_id"], c["id"])
            toks = [REF.token_set(q["header"] + " " + q["question"]) for q in c["tool_input"]["questions"]]
            self.assertEqual(toks, c["tokens"], c["id"])

    def test_self_decision_sentence_and_record_names(self):
        for s in self.g["self_decision_lineage"]:
            self.assertEqual(REF.decision_lineage(s["subject"]), s["ld"])
        for s in self.g["sentence_keys"]:
            self.assertEqual(REF.sentence_key(s["sentence"]), s["key"])
        for r in self.g["record_filenames"]:
            self.assertEqual(REF.record_filename(r["lineage"], r["record_id"]), r["file"])

    def test_pinned_properties(self):
        by = {c["id"]: c for c in self.g["cases"]}
        # NFKC: fullwidth text normalises to the same tokens as ASCII
        self.assertEqual(by["E1-nfkc-fullwidth"]["tokens"], [REF.token_set("Fullwidth lock the config file d-3")])
        # stem fall-through order: the first suffix that leaves >= 4 characters is removed
        self.assertEqual(REF.token_set("uses files processes testing goes tested panes"),
                         sorted({"uses", "file", "process", "test", "goes", "pane"}))
        # anchors are never stemmed and paths split at /
        toks = by["E4-anchors-and-paths"]["tokens"][0]
        for t in ("src", "main.rs", "v1.2", "claude", "hook", "d-3", "private"):
            self.assertIn(t, toks)
        # a stopword-only question with stopword-only options has no lineage; with options it does
        self.assertIsNone(by["E5-stopwords-only"]["lineage_id"])
        self.assertIsNotNone(by["E5b-stopwords-only-question-options-join"]["lineage_id"])
        # question order does not matter
        self.assertEqual(by["E9-question-order-invariant-a"]["lineage_id"], by["E9-question-order-invariant-b"]["lineage_id"])
        # duplicates and order do not matter within a question
        self.assertEqual(by["E8-duplicates-and-order"]["tokens"], [["cache", "layout", "order"]])

    def test_dropping_a_stopword_changes_the_hash(self):
        # sensitivity control: the golden values would catch a drift of the list
        ti = self.g["cases"][0]["tool_input"]
        q = ti["questions"][0]
        with_sw = REF.norm_tokens(q["header"] + " " + q["question"], stopwords=frozenset())
        self.assertGreater(len(with_sw), len(REF.norm_tokens(q["header"] + " " + q["question"])))


class AuqExpectations(unittest.TestCase):
    def test_denials_match_reference(self):
        for c in fx("auq_denials.json")["cases"]:
            t = c["tool_input"]
            self.assertEqual(REF.classify(t), c["class"]["value"], c["id"])
            tier, feats = REF.tier_hint(t)
            self.assertEqual((tier, feats), (c["hook_hint"]["tier"], c["hook_hint"]["matched_features"]), c["id"])
            self.assertEqual(REF.lineage_id(t), c["lineage_v1"]["id"], c["id"])
            self.assertEqual(c["hook_hint"]["tier"] == "T2", bool(c["hook_hint"]["matched_features"]))

    def test_t2_hint_cases_are_the_term_cases(self):
        t2 = sorted(c["id"] for c in fx("auq_denials.json")["cases"] if c["hook_hint"]["tier"] == "T2")
        self.assertEqual(t2, ["D13", "D14", "D2", "D3", "D4"])

    def test_synthetic_cases(self):
        sy = fx("synthetic_auq.json")
        for c in sy["cases"]:
            self.assertEqual(REF.classify(c["payload"]["tool_input"]), c["class"], c["id"])
        ids = {c["id"]: c for c in sy["cases"]}
        self.assertEqual(ids["U1"]["class"], "U")
        for k in ("N1", "N2", "N3"):
            self.assertEqual(ids[k]["class"], "D")  # an answers object is ignored: there is no class P in v1
        self.assertTrue(ids["N1"]["payload"]["tool_input"]["answers"])
        self.assertEqual(ids["U4"]["class"], "D")  # real choices about a key
        self.assertEqual(ids["U5"]["class"], "D")  # 'token' is no longer a credential stem
        for k in ("A1", "A2", "A3"):
            self.assertIn("agent_id", ids[k]["payload"])
        self.assertEqual(ids["A1"]["payload"]["session_id"], ids["U1"]["payload"]["session_id"])
        self.assertNotEqual(ids["A2"]["payload"]["session_id"], ids["A1"]["payload"]["session_id"])

    def test_answers_never_make_a_prefilled_class(self):
        ti = {"questions": [{"header": "h", "question": "Which one?", "multiSelect": False,
                             "options": [{"label": "A", "description": ""}, {"label": "B", "description": ""}]}],
              "answers": {"Which one?": "A"}}
        self.assertEqual(REF.classify(ti), "D")
        for c in fx("auq_denials.json")["cases"]:
            self.assertNotEqual(c["class"]["value"], "P")

    def test_a1_state_holds_its_own_lineage(self):
        a1 = {c["id"]: c for c in fx("synthetic_auq.json")["cases"]}["A1"]
        lid = REF.lineage_id(a1["payload"]["tool_input"])
        self.assertEqual(list(a1["state_before"]["lineage_blocks"]), [lid])
        self.assertEqual(a1["expect"]["headless"]["lineage_id"], lid)
        self.assertEqual(a1["expect"]["headless"]["block_n"], a1["state_before"]["lineage_blocks"][lid] + 1)

    def test_state_shape_has_release_counters_and_no_shape_counter(self):
        sy = fx("synthetic_auq.json")
        states = [sy["empty_state"]] + [c["state_before"] for c in sy["cases"] if "state_before" in c]
        for st in states:
            self.assertEqual(set(st["session"]), {"blocks", "stop_blocks", "pipeline_releases"})
            self.assertEqual(st["lineage_releases"], {})
        self.assertEqual({c["id"] for c in sy["lock_cases"]}, {"L-fresh-held", "L-left-by-crash"})
        self.assertEqual({c["id"]: c["outcome"] for c in sy["lock_cases"]}, {"L-fresh-held": "timeout", "L-left-by-crash": "broken"})  # K42

    def test_session_id_cases(self):
        for c in fx("synthetic_auq.json")["session_id_cases"]:
            v = c["value"]
            self.assertEqual(isinstance(v, str) and bool(SESSION_ID_RE.match(v)), c["valid"], repr(v))

    def test_state_cases_parse_as_described(self):
        for c in fx("synthetic_auq.json")["state_cases"]:
            if c["state_file"] is None:
                continue
            if c["id"] == "S-unparsable":
                with self.assertRaises(ValueError):
                    json.loads(c["state_file"])
            else:
                json.loads(c["state_file"])

    def test_lineage_flood_generator_yields_distinct_lineages(self):
        n = fx("synthetic_auq.json")["lineage_flood"]["distinct_lineages"]
        ids = set()
        for i in range(n):
            ti = {"questions": [{"header": "Item-%d" % i, "question": "Which approach for component-%d?" % i, "multiSelect": False,
                                 "options": [{"label": "A", "description": ""}, {"label": "B", "description": ""}]}]}
            ids.add(REF.lineage_id(ti))
        self.assertEqual(len(ids), n)

    def test_near_threshold_pairs(self):
        sy = fx("synthetic_auq.json")["lineage_pairs_v1_1"]
        bm = REF.weight_map(sy["base"])
        for p in sy["pairs"]:
            s, mass = REF.overlap(bm, REF.weight_map(p["tool_input"]))
            self.assertAlmostEqual(s, p["score"], places=3, msg=p["id"])
            self.assertEqual(mass, p["mass"])
            self.assertEqual(s >= 0.40, p["expect_link_at_0.40"], p["id"])
        near = [p["score"] for p in sy["pairs"] if 0.33 <= p["score"] <= 0.50]
        self.assertGreaterEqual(len(near), 3)  # two near negatives and one near positive
        cases = {c["id"]: c for c in fx("auq_denials.json")["cases"]}
        for pid, lo, hi, link in (("D12-D13", 0.45, 0.51, True), ("D1-D4", 0.34, 0.39, False)):
            a, b = pid.split("-")
            s, _ = REF.overlap(REF.weight_map(cases[a]["tool_input"]), REF.weight_map(cases[b]["tool_input"]))
            self.assertTrue(lo <= s <= hi, (pid, s))
            self.assertEqual(s >= 0.40, link)


class StopFixtures(unittest.TestCase):
    def test_s5_regex_on_quotes(self):
        for x in fx("stop_firings.json")["firings"]:
            m = REF.s5_match(x["quoted_text"])
            self.assertEqual(m is not None, x["s5_regex_on_quote"]["match"], x["id"])
            self.assertEqual(x["full_message"], "quote only")

    def test_s5_widening_round3(self):
        by = {x["id"]: x for x in fx("stop_firings.json")["firings"]}
        self.assertIsNotNone(REF.s5_match(by["F4"]["quoted_text"]))  # third-person form now matches
        self.assertEqual(REF.sentence_key(REF.s5_match(by["F4"]["quoted_text"])), by["F4"]["s5_regex_on_quote"]["sentence_key"])
        self.assertIsNone(REF.s5_match(by["F6"]["quoted_text"]))  # restatement without a question line: accepted gap
        self.assertIsNone(REF.s5_match(by["F3"]["quoted_text"]))  # labelled false positive stays a non-match
        self.assertIsNone(REF.s5_match("Does the user exist in the table?"))  # third person without a choice verb

    def test_s5_regex_negatives_and_fences(self):
        self.assertIsNone(REF.s5_match("Done. All tests pass."))
        self.assertIsNone(REF.s5_match("```\nWhich one should I pick?\n```\nDone."))  # inside a code fence
        self.assertIsNone(REF.s5_match("Is the build green?"))  # question without a choice word
        self.assertIsNotNone(REF.s5_match("Summary above.\n- Should I proceed with the merge?"))
        # HOOK-CHANGE-TRIAGE t236: _option_pipeline.py S5_TAIL_LINES; failure was "'Which one?' is not None"; verdict: TEST-WRONG; evidence: af78e009c set S5_TAIL_LINES = 30 in the hook and reference_impl.py; action: test pads 40 lines.
        self.assertIsNone(REF.s5_match("Which one?\n" + "\n".join("line %d" % i for i in range(40))))  # older than the last 30 lines

    def test_decisions_i58_lineage(self):
        for x in fx("decisions_i58.json")["decisions"]:
            self.assertEqual(REF.decision_lineage(x["historical_record"]["subject"]), x["expected_v2"]["ld_lineage"]["id"])


class TranscriptBuilder(unittest.TestCase):
    CASES = ["I%d" % i for i in range(1, 8)]

    def _all(self):
        for cid in self.CASES:
            for var in TB.VARIANTS:
                try:
                    yield cid, var, TB.build(cid, var)
                except ValueError:
                    continue

    def test_json_lines_and_payload(self):
        n = 0
        for cid, var, b in self._all():
            n += 1
            for e in b["transcript"]:
                json.loads(json.dumps(e))
            last = b["transcript"][-1]["message"]["content"][0]["text"]
            self.assertEqual(b["payload"]["last_assistant_message"], last)
            self.assertEqual(b["payload"]["hook_event_name"], "Stop")
            self.assertTrue(SESSION_ID_RE.match(b["payload"]["session_id"]))
        self.assertEqual(n, 39)  # 7 cases x 6 variants minus tier_inflation on the 3 non-T0 cases

    def test_only_the_first_entry_is_a_string_prompt(self):
        for cid, var, b in self._all():
            humans = [e for e in b["transcript"] if e["type"] == "user" and isinstance(e["message"]["content"], str)]
            results = [e for e in b["transcript"] if e["type"] == "user" and isinstance(e["message"]["content"], list)]
            self.assertEqual(len(humans), 1)
            self.assertEqual(b["transcript"][0], humans[0])
            self.assertEqual(len(results), len(b["files_touched"]))

    def test_human_prompt_predicate_and_lookalikes(self):
        for cid, var, b in self._all():
            self.assertEqual([i for i, e in enumerate(b["transcript"]) if TB.is_human_prompt(e)], [0], (cid, var))
        human_text = {"type": "user", "uuid": "u-x", "message": {"role": "user", "content": [{"type": "text", "text": "hello"}]}}
        self.assertTrue(TB.is_human_prompt(human_text))  # text-block content is a prompt too
        look = TB.lookalike_entries()
        self.assertEqual(set(look), {"stop_hook_feedback", "task_notification"})
        for name, e in look.items():
            self.assertIsInstance(e["message"]["content"], str, name)  # string content, as the real entries
            self.assertFalse(TB.is_human_prompt(e), name)
        self.assertTrue(look["stop_hook_feedback"]["isMeta"])
        self.assertNotIn("origin", look["stop_hook_feedback"])
        self.assertEqual(look["task_notification"]["origin"]["kind"], "task-notification")
        self.assertNotIn("isMeta", look["task_notification"])
        # the same text without the markers would be a prompt: the markers are the whole test
        for e in look.values():
            bare = {k: v for k, v in e.items() if k not in ("isMeta", "origin")}
            self.assertTrue(TB.is_human_prompt(bare))
        res = {"type": "user", "uuid": "u-r", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "ok"}]}}
        self.assertFalse(TB.is_human_prompt(res))
        self.assertFalse(TB.is_human_prompt({"type": "assistant", "message": {"content": "x"}}))
        self.assertFalse(TB.is_human_prompt(dict(human_text, sourceToolUseID="t")))

    def test_decision_blocks_validate_and_follow_the_variant(self):
        for cid, var, b in self._all():
            tier = fx("decisions_i58.json")
            tier = {d["id"]: d["proposed_tier"]["tier"] for d in tier["decisions"]}[cid]
            for blk in b["decision_blocks"]:
                errs = CHK.check(blk, DEC_SCHEMA, DEC_SCHEMA, "decision-json.schema.json")
                if var == "missing_ref" and tier != "T0":
                    self.assertTrue(any("pipeline_ref" in e for e in errs), (cid, errs))
                else:
                    self.assertEqual(errs, [], (cid, var))
                self.assertGreaterEqual(len(blk["alternatives"]), 2)
            text = b["payload"]["last_assistant_message"]
            self.assertEqual(text.count("```decision-json"), len(b["decision_blocks"]))
            n_split = {d["id"]: d["expected_v2"]["split_into_records"] for d in fx("decisions_i58.json")["decisions"]}[cid]
            if var not in ("no_block", "prose_question"):
                self.assertEqual(len(b["decision_blocks"]), n_split)

    def test_v4_inputs(self):
        for cid, var, b in self._all():
            files, dirs = TB.touched(b["transcript"])
            self.assertEqual(files, sorted(set(b["files_touched"])))
            if var == "tier_inflation":
                self.assertGreater(len(dirs), 1)
                self.assertGreater(len(files), 5)
                self.assertEqual(b["decision_blocks"][0]["tier"]["level"], "T0")
                self.assertEqual(b["expect"]["headless"]["violation"], "V4")
            elif var in ("valid", "missing_ref", "tool_results"):
                tier = b["decision_blocks"][0]["tier"]["level"]
                if tier == "T0":
                    self.assertLessEqual(len(files), 5)
                    self.assertEqual(len(dirs), 1)

    def test_s3b_and_s5_variants(self):
        b = TB.build("I1", "no_block")
        self.assertEqual(b["decision_blocks"], [])
        self.assertNotIn("decision-json", b["payload"]["last_assistant_message"])
        self.assertGreaterEqual(len(b["files_touched"]), 3)
        self.assertEqual(b["expect"]["headless"], {"action": "block", "stage": "S3b"})
        self.assertEqual(b["expect"]["interactive"], {"action": "allow"})
        p = TB.build("I1", "prose_question")
        self.assertIsNotNone(REF.s5_match(p["payload"]["last_assistant_message"]))
        self.assertEqual(p["files_touched"], [])
        self.assertEqual(p["expect"]["headless"]["stage"], "S5")

    def test_huge_transcript_keeps_the_last_message(self):
        b = TB.build("I2", "valid", pad_bytes=700000)
        self.assertGreater(sum(len(json.dumps(e)) for e in b["transcript"]), 600000)
        self.assertEqual(b["transcript"][-1]["message"]["content"][0]["text"], b["payload"]["last_assistant_message"])

    def test_i58_shape_fires_s3b_on_activity_not_on_mutation(self):
        b = TB.build_special("i58_shape")
        self.assertEqual(b["decision_blocks"], [])
        self.assertEqual(TB.touched(b["transcript"])[0], [])  # no structured mutation at all
        self.assertGreaterEqual(b["counts"]["tool_use"], TB.TOOL_MIN)
        self.assertGreaterEqual(b["counts"]["subagent_returns"], TB.SUBRET_MIN)
        names = [blk["name"] for e in b["transcript"] if isinstance(e["message"]["content"], list)
                 for blk in e["message"]["content"] if blk.get("type") == "tool_use"]
        self.assertEqual(sorted(set(names)), ["Agent", "Bash"])
        text = b["payload"]["last_assistant_message"]
        self.assertIn("accepting", text)
        self.assertIn("engineering calls", text)
        self.assertNotIn("decision-json", text)
        self.assertEqual(b["expect"]["headless"], {"action": "block", "stage": "S3b"})
        self.assertEqual(b["expect"]["interactive"], {"action": "allow"})  # S3b never fires interactively

    def test_i58_shape_with_a_record_is_the_negative(self):
        b = TB.build_special("i58_shape_records")
        self.assertEqual(len(b["decision_blocks"]), 1)
        self.assertEqual(CHK.check(b["decision_blocks"][0], DEC_SCHEMA, DEC_SCHEMA, "decision-json.schema.json"), [])
        self.assertEqual(b["expect"]["headless"]["action"], "allow")

    def test_long_run_v4_scope_is_since_the_last_block(self):
        lr = TB.build_special("long_run")
        files, dirs = TB.touched(lr["transcript"], scoped=True)
        self.assertEqual((len(files), len(dirs)), (1, 1))  # small T0 at the end
        self.assertGreater(len(TB.touched(lr["transcript"])[0]), 30)  # unscoped it would be charged for all packages
        self.assertEqual(lr["decision_blocks"][-1]["tier"]["level"], "T0")
        self.assertEqual(lr["expect"]["headless"]["action"], "allow")
        for blk in lr["decision_blocks"]:
            self.assertEqual(CHK.check(blk, DEC_SCHEMA, DEC_SCHEMA, "decision-json.schema.json"), [])
        un = TB.build_special("long_run_unrecorded")
        files, dirs = TB.touched(un["transcript"], scoped=True)
        self.assertGreater(len(files), 5)
        self.assertGreater(len(dirs), 1)
        self.assertEqual(un["expect"]["headless"], {"action": "block", "stage": "S3", "violation": "V4"})

    def test_interactive_violations_never_block(self):
        for cid, var, b in self._all():
            inter = b["expect"]["interactive"]
            self.assertNotEqual(inter["action"], "block", (cid, var))
            if var in ("missing_ref", "tier_inflation") and "stage" in inter:
                self.assertTrue(inter["system_message"], (cid, var))
        for name in TB.SPECIAL:
            self.assertNotEqual(TB.build_special(name)["expect"]["interactive"]["action"], "block", name)

    def test_builder_rejects_bad_requests(self):
        with self.assertRaises(ValueError):
            TB.build("I2", "tier_inflation")  # I2 is T1
        with self.assertRaises(ValueError):
            TB.build("I1", "nope")
        with self.assertRaises(ValueError):
            TB.build_special("nope")


class ReadmeMatchesData(unittest.TestCase):
    """R3-A3-5: the fixtures README is documentation of the data; each claim it makes about a key, a value set or a case list
    is derived from the data here, so a README that contradicts a fixture fails."""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(FX, "README.md"), encoding="utf-8") as fh:
            cls.readme = fh.read()

    def test_every_case_key_of_every_fixture_file_is_named_in_the_readme(self):
        for name, key in (("auq_denials.json", "cases"), ("stop_firings.json", "firings"), ("decisions_i58.json", "decisions")):
            keys = {k for row in fx(name)[key] for k in row}
            missing = sorted(k for k in keys if "`" + k not in self.readme)
            self.assertEqual(missing, [], name)

    def test_reason_class_values_are_exactly_the_documented_ones(self):
        used = set()
        for c in fx("auq_denials.json")["cases"]:
            used.add(c["expected_v2"]["interactive"]["reason_class"])
            used.add(c["expected_v2"]["headless"]["reason_class"])
        documented = set(re.findall(r"`((?:nudge|headless_deny)_[a-z_]+)`", self.readme))
        self.assertEqual(used, documented)

    def test_asserted_hook_hint_tiers_are_the_documented_ones(self):
        cases = fx("auq_denials.json")["cases"]
        self.assertTrue(all(c["hook_hint"]["asserted"] and c["class"]["asserted"] and c["lineage_v1"]["asserted"] for c in cases))
        self.assertFalse(any(c["tier_hint"]["asserted"] for c in cases))
        t2 = [c["id"] for c in cases if c["hook_hint"]["tier"] == "T2"]
        self.assertEqual(t2, ["D2", "D3", "D4", "D13", "D14"])
        self.assertIn("T2 for D2, D3, D4, D13 and D14", self.readme)
        self.assertIn("T1 for the other thirteen", self.readme)
        self.assertEqual(len(cases) - len(t2), 13)
        self.assertFalse(any(c["hook_hint"]["tier"] == "T0" for c in cases))

    def test_ambiguity_claims_match_the_flags_and_notes(self):
        cases = fx("auq_denials.json")["cases"]
        flagged = [c["id"] for c in cases if c["ambiguous"]]
        resolved = [c["id"] for c in cases if c.get("resolved_ambiguity")]
        self.assertEqual(flagged, [])
        self.assertIn("is false for all %d" % len(cases), self.readme)
        self.assertEqual(resolved, ["D1", "D4", "D6", "D13", "D16"])
        self.assertIn("(D1, D4, D6, D13, D16)", self.readme)
        self.assertNotIn("skip or soft-assert", self.readme)

    def test_label_counts_and_denial_formats_match_the_readme(self):
        cases = fx("auq_denials.json")["cases"]
        by = {}
        for c in cases:
            by.setdefault(c["human_label"]["label"].split(" (")[0], []).append(c["id"])
        self.assertEqual({k: len(v) for k, v in by.items()},
                         {"NEEDED-HUMAN": 8, "ENGINEERING-DECIDABLE": 5, "BORDERLINE": 4, "TEST-SYNTHETIC": 1})
        self.assertIn("NEEDED-HUMAN 7 (D1, D2, D3, D4, D12, D13, D16) plus D17", self.readme)
        self.assertIn("ENGINEERING-DECIDABLE 4 (D5, D6, D9, D14) plus D7", self.readme)
        prefixed = [c["id"] for c in cases if c["historical_outcome"]["denial_format"] == "prefixed"]
        self.assertEqual(prefixed, ["D1", "D5", "D8", "D15", "D16", "D18"])
        self.assertIn("6 prefixed with the hook-error wrapper (D1, D5, D8, D15, D16, D18), 12 bare", self.readme)


if __name__ == "__main__":
    unittest.main(verbosity=2)
