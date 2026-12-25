#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
claim_funnel.py views of one claim and of a claims file:

  usage        `--help`, `-h` and `help` print the usage text (the subcommands and what each reads), never the metrics dump
  check-yaml   `check-yaml <dir|file>` reads the file(s) with the stdlib reader the step gate uses and names the line of every entry it cannot read
  status       `status <claim id>` prints the end time of each open dispatch hold of the claim (`hold_until`) and the cause of an ended one
  replay       `replay --rewrite <corpus> [--explain]` writes the regenerated expect fields to a copy and prints old against new per field;
               `replay --derive <sibling> --payload <file> --out <entry>` builds a new entry from a sibling and a new payload

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_funnel_views.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_funnel_views.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
from test_claim_author_decision import Led, OWNER  # noqa: E402

sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import claim_funnel as CF  # noqa: E402


class _Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = CF.main(list(argv))
        return code, out.getvalue(), err.getvalue()


class TestUsage(_Base):
    def test_help_prints_usage_and_not_the_metrics_dump(self):
        for flag in ("--help", "-h", "help"):
            with self.subTest(flag=flag):
                code, out, _err = self.cli(flag, "--root", self.root)
                self.assertEqual(code, 0)
                self.assertIn("usage", out.lower())
                for sub in ("states", "status", "check-yaml", "report"):
                    self.assertIn(sub, out)
                self.assertNotIn("by_state", out)

    def test_help_after_a_subcommand_is_usage_too(self):
        code, out, _err = self.cli("status", "--help", "--root", self.root)
        self.assertEqual(code, 0)
        self.assertIn("check-yaml", out)
        self.assertNotIn("by_state", out)

    def test_no_argument_still_prints_the_report(self):
        code, out, _err = self.cli("--root", self.root)
        self.assertEqual(code, 0)
        self.assertIn("by_state", out)


class TestCheckYaml(_Base):
    def write(self, body):
        cdir = os.path.join(self.root, "claims")
        os.makedirs(cdir, exist_ok=True)
        path = os.path.join(cdir, "plan-test.yaml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(body)
        return path

    def test_a_readable_file_exits_0_and_counts_its_claims(self):
        path = self.write('claims:\n  - claim: "first"\n    label: a\n  - claim: second one\n    label: b\n')
        code, out, _err = self.cli("check-yaml", path)
        self.assertEqual(code, 0)
        self.assertIn("2 claim(s) read", out)

    def test_an_unreadable_entry_is_reported_with_its_line(self):
        path = self.write('claims:\n  - claim: "ok"\n    label: a\n  - label: b\n    claim: "never closes\n  - claim: fine\n')
        code, out, _err = self.cli("check-yaml", path)
        self.assertEqual(code, 1)
        self.assertIn("line 5", out)
        self.assertNotIn("line 2", out)

    def test_each_unreadable_entry_names_its_own_line(self):
        path = self.write('claims:\n  - claim: *alias\n  - claim: "fine"\n  - claim: !tag text\n')
        code, out, _err = self.cli("check-yaml", path)
        self.assertEqual(code, 1)
        self.assertIn("line 2", out)
        self.assertIn("line 4", out)

    def test_a_file_with_no_claim_is_a_problem(self):
        code, out, _err = self.cli("check-yaml", self.write("claims: []\n"))
        self.assertEqual(code, 1)
        self.assertIn("no claim", out)

    def test_a_missing_file_or_a_missing_argument_is_a_usage_error(self):
        self.assertEqual(self.cli("check-yaml", os.path.join(self.root, "nosuch.yaml"))[0], 2)
        self.assertEqual(self.cli("check-yaml")[0], 2)

    def test_check_yaml_validates_schema_fields_amendments_labels_and_root_arg(self):
        src_file = os.path.join(self.root, "mod.py")
        with open(src_file, "w", encoding="utf-8") as fh:
            fh.write("\n".join(f"line {i}" for i in range(1, 30)) + "\n")

        # Bad enum `code_fact` + `claim_id` without `amendment.reason` + `label: c1` -> exit 1
        bad_schema = self.write(
            "claims:\n"
            "  - claim: buffer bounds check rejects negative stride\n"
            "    label: c1\n"
            "    claim_kind: code_fact\n"
            "    criticality: routine\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: implement\n"
            "    claim_id: c17\n"
            "    evidence:\n"
            "      - mod.py:5\n"
        )
        code, out, _err = self.cli("check-yaml", bad_schema, "--root", self.root)
        self.assertEqual(code, 1)
        self.assertIn("claim_kind", out)
        self.assertIn("label_is_claim_id", out)
        self.assertIn("amend_no_reason", out)

        # Valid full entry with nested 4-space amendment + `--root` -> exit 0
        good_amend = self.write(
            "claims:\n"
            "  - claim: buffer bounds check rejects negative stride before launch\n"
            "    label: stride-bounds\n"
            "    claim_kind: design_premise\n"
            "    criticality: routine\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: implement\n"
            "    claim_id: c17\n"
            "    amendment:\n"
            "      reason: narrowed assertion to pre-launch check\n"
            "      addresses:\n"
            "        - f1\n"
            "    evidence:\n"
            "      - mod.py:5\n"
        )
        code2, out2, err2 = self.cli("check-yaml", "--root", self.root, good_amend)
        self.assertEqual(code2, 0, (out2, err2))
        self.assertIn("1 claim(s) read", out2)

        # `--strict` rejects bare step-gate YAML lacking registration fields
        bare = self.write('claims:\n  - claim: "first"\n    label: a\n')
        code3, out3, _err3 = self.cli("check-yaml", "--strict", bare)
        self.assertEqual(code3, 1)
        self.assertIn("missing", out3)

        # Ledger-stamped `claim_id` + `supersedes` + `reason_pass_wrong` passes `check-yaml` both unchanged and amended,
        # while an un-registered `claim_id: c99` + `supersedes: c1` without amendment is still rejected as exclusive!
        ev_hash = S.evidence_hashes(["mod.py:5"], self.root)
        now_s = time.time()
        L.append(self.root, "s-stamp", "declared", "c1", "s-stamp:main", {
            "label": "old-mod", "text": "old mod claim", "claim_kind": "design_premise",
            "critical": False, "irrev": False, "downstream": "implement",
            "evidence": ["mod.py:5"], "evidence_hash": ev_hash,
        }, at=now_s - 20)
        L.append(self.root, "s-stamp", "dispatched", "c1", "s-stamp:main", {"round": 1}, at=now_s - 19)
        for st in ("r0", "r1", "r2"):
            L.append(self.root, "s-stamp", "verdict", "c1", "s-stamp:main", {"round": 1, "seat": st, "verdict": "CONFIRM", "prompt_ok": True, "revision": 1}, at=now_s - 18)
        L.append(self.root, "s-stamp", "declared", "c2", "s-stamp:main", {
            "label": "new-mod", "text": "new mod claim superseding c1", "claim_kind": "design_premise",
            "critical": False, "irrev": False, "downstream": "implement",
            "supersedes": "c1", "reason": "old mod claim missed edge case",
            "evidence": ["mod.py:5"], "evidence_hash": ev_hash,
        }, at=now_s - 10)
        stamped_sup = self.write(
            "claims:\n"
            "  - claim: new mod claim superseding c1\n"
            "    label: new-mod\n"
            "    claim_id: c2\n"
            "    claim_kind: design_premise\n"
            "    criticality: routine\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: implement\n"
            "    supersedes: c1\n"
            "    reason_pass_wrong: old mod claim missed edge case\n"
            "    evidence:\n"
            "      - mod.py:5\n"
        )
        code4, out4, err4 = self.cli("check-yaml", "--root", self.root, stamped_sup)
        self.assertEqual(code4, 0, (out4, err4))

        forged_sup = self.write(
            "claims:\n"
            "  - claim: forged claim\n"
            "    label: forged\n"
            "    claim_id: c99\n"
            "    claim_kind: design_premise\n"
            "    criticality: routine\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: implement\n"
            "    supersedes: c1\n"
            "    reason_pass_wrong: old mod claim missed edge case\n"
            "    evidence:\n"
            "      - mod.py:5\n"
        )
        code5, out5, _err5 = self.cli("check-yaml", "--root", self.root, forged_sup)
        self.assertEqual(code5, 1)
        self.assertIn("exclusive", out5)

        # `- label:`-first YAML with invalid `claim_kind` is caught even without `--strict`
        label_first_bad = self.write(
            "claims:\n"
            "  - label: stride-bounds\n"
            "    claim: buffer bounds check rejects negative stride\n"
            "    claim_kind: code_fact\n"
            "    criticality: routine\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: implement\n"
            "    evidence:\n"
            "      - mod.py:5\n"
        )
        code6, out6, _err6 = self.cli("check-yaml", "--root", self.root, label_first_bad)
        self.assertEqual(code6, 1)
        self.assertIn("claim_kind", out6)

        # Mixed `- claim:` + `- label:` valid batch passes `check-yaml` with 2 claims read
        mixed_valid = self.write(
            "claims:\n"
            "  - claim: first valid premise\n"
            "    label: first-valid\n"
            "    claim_kind: design_premise\n"
            "    criticality: routine\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: implement\n"
            "    evidence:\n"
            "      - mod.py:5\n"
            "  - label: second-valid\n"
            "    claim: second valid premise\n"
            "    claim_kind: verification_result\n"
            "    criticality: critical\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: check\n"
            "    evidence:\n"
            "      - mod.py:5\n"
        )
        code7, out7, err7 = self.cli("check-yaml", "--root", self.root, mixed_valid)
        self.assertEqual(code7, 0, (out7, err7))
        self.assertIn("2 claim(s) read", out7)

        # Unreadable scalar `evidence:` on a single entry fails closed even without `--strict`
        bad_ev = self.write(
            "claims:\n"
            "  - claim: single entry with scalar evidence\n"
            "    label: bad-ev\n"
            "    evidence: mod.py:5\n"
        )
        code8, out8, _err8 = self.cli("check-yaml", "--root", self.root, bad_ev)
        self.assertEqual(code8, 1)
        self.assertIn("evidence list cannot be read", out8)

    # HOOK-CHANGE-TRIAGE 2026-11-29 funnel-refusal-construct-hint claim_funnel.py: the full reader's claim text and evidence refusals name the construct and its file line;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: the new test below is coverage for the refusal text of _parse_full_yaml_entries; action: test added, no old assertion changed.
    def test_full_reader_refusals_name_the_construct_and_its_line(self):
        plain = "; write it in the plain form: "

        def one(text):
            entries, probs, _saw = CF._parse_full_yaml_entries(text)
            self.assertEqual(entries, [], text)
            self.assertEqual(len(probs), 1, probs)
            return probs[0]

        # HOOK-CHANGE-TRIAGE 2026-11-29 funnel-refusal-construct-hint: failure was "none (new coverage)"; verdict: ADDED; evidence: same new test as the mark above, no old assertion changed; action: comment-only mark for the assertions below
        p = one("- label: x\n  claim: |\n    first\n    second\n")
        self.assertTrue(p.startswith("entry 1: the claim text cannot be read; "), p)
        self.assertIn("block scalar indicator '|' at line 2" + plain, p)
        # the funnel reader accepts an inline `evidence: [..]` list (unchanged); a flow list inside the block form is refused
        p = one('- label: x\n  claim: "t"\n  evidence:\n    - [a.py:1]\n')
        self.assertTrue(p.startswith("entry 1: the evidence list cannot be read; "), p)
        self.assertIn("flow list value '[' at line 4" + plain, p)
        p = one('- label: x\n  claim: "a\u2028b"\n')
        self.assertTrue(p.startswith("entry 1: the claim text cannot be read; "), p)
        self.assertIn("U+2028 character at line 2" + plain, p)
        # HOOK-CHANGE-TRIAGE 2026-11-29 funnel-refusal-construct-hint: failure was "none (new coverage)"; verdict: ADDED; evidence: same new test as the mark above, no old assertion changed; action: comment-only mark for the assertions below
        p = one("- [a, b]\n")
        self.assertTrue(p.startswith("entry 1: the claim entry cannot be read; "), p)
        self.assertIn("flow list value '[' at line 1" + plain, p)
        # positive control: no named construct on the lines, so the text is byte-identical to the old refusal
        self.assertEqual(one('- label: x\n  claim: "t"\n  evidence: mod.py:5\n'), "entry 1: the evidence list cannot be read")
        self.assertEqual(one("- label: x\n"), "entry 1: the claim text cannot be read")

    def test_owners_subcommand_prints_rounds_used_and_json_and_usage_mentions_transcript(self):
        base = time.time() - 30
        other = "s1:a2"
        led = Led()
        led.registered("c1", at=100.0, owner=other, downstream="plan")
        led.add("hold_opened_author", "c1", 101.0, other)
        led.passed("c3", at=base, owner=OWNER, downstream="plan")
        led.fail("c8", 2, base + 5, OWNER, critical=True, downstream="plan")
        for r in led.rows:
            L.append(self.root, "s1", r["kind"], None if r["kind"] == "declared" else r["claim_id"], r["owner"], r["data"], at=r["at"])
        folded = CF.F.fold(L.read_rows(self.root, "s1")[0], time.time())
        self.assertEqual({k: c.state for k, c in folded.claims.items()}, {"c1": "ORPHANED", "c3": "PASS", "c8": "FAIL"})

        code, out, err = self.cli("owners", "--session", "s1", "--root", self.root)
        self.assertEqual(code, 0, err)
        self.assertIn(OWNER, out)
        self.assertIn(f"/{S.const('C4_rounds_per_owner')}", out)

        code_j, out_j, err_j = self.cli("owners", "--session", "s1", "--root", self.root, "--json")
        self.assertEqual(code_j, 0, err_j)
        by_owner = {r["owner"]: r for r in json.loads(out_j)}
        self.assertGreaterEqual(by_owner[OWNER]["rounds_used"], 1)
        self.assertEqual(by_owner[OWNER]["claims_total"], 2)
        self.assertEqual(by_owner[OWNER]["claims_pass"], 1)
        self.assertEqual(by_owner[OWNER]["claims_open"], 1)
        self.assertEqual(by_owner[other]["claims_total"], 1)
        self.assertEqual(by_owner[other]["claims_pass"], 0)
        self.assertEqual(by_owner[other]["claims_open"], 1)  # ORPHANED (c1) counts as open (not in F.CLOSED)

        code_h, out_h, _ = self.cli("--help")
        self.assertEqual(code_h, 0)
        self.assertIn("owners", out_h)
        self.assertIn("--transcript", out_h)


class TestRoundsView(_Base):
    """`rounds <task>` prints the audit rounds opened for the claims of one task, so the round count is command output."""

    def test_rounds_counts_lifetime_rounds_of_the_named_task_only(self):
        base = time.time() - 30
        led = Led()
        led.passed("c1", at=base, task=".laiath/tasks/t-a")
        led.passed("c2", at=base + 5, task=".laiath/tasks/t-a")
        led.passed("c3", at=base + 10, task=".laiath/tasks/t-b")
        for r in led.rows:
            L.append(self.root, "s1", r["kind"], r["claim_id"], r["owner"], r["data"], at=r["at"])
        code, out, err = self.cli("rounds", "t-a", "--session", "s1", "--root", self.root)
        self.assertEqual(code, 0, err)
        self.assertIn("total .laiath/tasks/t-a claims=2 rounds=2 PASS=2", out)
        self.assertNotIn("t-b", out)
        code_j, out_j, _ = self.cli("rounds", ".laiath/tasks/t-b", "--session", "s1", "--root", self.root, "--json")
        self.assertEqual(code_j, 0)
        self.assertEqual(json.loads(out_j)["total"]["rounds"], 1)

    def test_rounds_needs_exactly_one_task_and_is_in_the_usage(self):
        code, _out, err = self.cli("rounds", "--root", self.root)
        self.assertEqual(code, 2)
        self.assertIn("usage", err)
        self.assertIn("rounds <task>", self.cli("--help")[1])


class TestStatusHoldEnd(_Base):
    def ledger(self, base):
        led = Led()
        led.fail("c1", 2, base, OWNER, critical=True, downstream="plan")
        led.add("hold_opened_step", "c1", base + 10, OWNER, type="plan", source="deny")
        for r in led.rows:
            L.append(self.root, "s1", r["kind"], None if r["kind"] == "declared" else r["claim_id"], r["owner"], r["data"], at=r["at"])

    def test_an_open_hold_prints_the_time_it_ends_by(self):
        base = time.time() - 30
        self.ledger(base)
        code, out, _err = self.cli("status", "c1", "--session", "s1", "--root", self.root)
        self.assertEqual(code, 0)
        want = f"  hold plan open opened {CF._utc(base + 10)} hold_until {CF._utc(base + 10 + S.const('T3_hold_step_s'))}"
        self.assertIn(want, out.splitlines())

    def test_an_ended_hold_prints_its_cause(self):
        base = 1000.0
        self.ledger(base)
        lines = CF.status(self.root, "c1", "s1", now=base + 10 + S.const("T3_hold_step_s") + 5)
        self.assertTrue(any(ln.startswith("  hold plan released cause t3") for ln in lines), lines)
        self.assertFalse(any("hold_until" in ln for ln in lines), lines)


FIXTURE_CORPUS = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "replay")
# one entry of four replay kinds, each with one expectation made stale by the test (field, stale value)
STALE = {
    "free-id-unknown.json": ("decision", "allow"),
    "hold-artifact-missing.json": ("reason", "an old reason text"),
    "step-allow-dropped-hold-closed.json": ("text", "an old step text"),
    "stop-decision-fix-full.json": ("notes", "an old note"),
}
UNTOUCHED = "record-r01-confirm.json"


class _CorpusBase(_Base):
    """A corpus of the STALE entries (one expectation each made stale) plus one untouched entry."""

    def setUp(self):
        super().setUp()
        self.corpus = os.path.join(self.root, "corpus")
        os.makedirs(self.corpus)
        self.orig = {}
        for n, (field, stale) in STALE.items():
            with open(os.path.join(FIXTURE_CORPUS, n), encoding="utf-8") as f:
                e = json.load(f)
            self.orig[n] = copy.deepcopy(e)
            self.assertNotEqual(e["expect"].get(field), stale)
            e["expect"][field] = stale
            with open(os.path.join(self.corpus, n), "w", encoding="utf-8") as f:
                json.dump(e, f, indent=1)
        shutil.copy(os.path.join(FIXTURE_CORPUS, UNTOUCHED), self.corpus)
        self.assertEqual(len(CF.replay(self.corpus)["mismatches"]), len(STALE))      # the stale corpus really mismatches

    def read(self, d, n):
        with open(os.path.join(d, n), encoding="utf-8") as f:
            return json.load(f)


class TestReplayRewrite(_CorpusBase):
    """`replay --rewrite <corpus> [--explain]` regenerates the expect fields into a copy and prints old against new per field."""

    def test_explain_prints_old_against_new_for_each_stale_field(self):
        out_dir = os.path.join(self.root, "copy")
        code, out, err = self.cli("replay", "--rewrite", self.corpus, "--out", out_dir, "--explain")
        self.assertEqual(code, 0, err)
        lines = out.splitlines()
        for n, (field, stale) in STALE.items():
            want = f"{n} {field}: {json.dumps(stale)} -> {json.dumps(self.orig[n]['expect'][field], sort_keys=True)}"
            self.assertIn(want, lines)
        self.assertEqual(len([ln for ln in lines if " -> " in ln and ln.split(" ", 1)[0] in STALE]), len(STALE), lines)
        self.assertFalse(any(ln.startswith(UNTOUCHED) for ln in lines), lines)
        summary = json.loads("\n".join(lines[lines.index("{"):]))
        self.assertEqual(sorted(summary["changed"]), sorted(STALE))
        self.assertEqual(summary["unchanged"], 1)
        self.assertEqual(summary["failed"], [])

    def test_the_copy_replays_clean_and_the_corpus_is_untouched(self):
        out_dir = os.path.join(self.root, "copy")
        code, _out, err = self.cli("replay", "--rewrite", self.corpus, "--out", out_dir)
        self.assertEqual(code, 0, err)
        self.assertEqual(CF.replay(out_dir)["mismatches"], [])
        for n, (field, stale) in STALE.items():
            self.assertEqual(self.read(self.corpus, n)["expect"][field], stale)          # never in place without --in-place
            self.assertEqual(self.read(out_dir, n)["expect"], self.orig[n]["expect"])
        with open(os.path.join(FIXTURE_CORPUS, UNTOUCHED), "rb") as a, open(os.path.join(out_dir, UNTOUCHED), "rb") as b:
            self.assertEqual(a.read(), b.read())                                          # an unchanged entry is copied byte for byte

    def test_default_copy_and_in_place(self):
        code, _out, err = self.cli("replay", "--rewrite", self.corpus)
        self.assertEqual(code, 0, err)
        self.assertEqual(CF.replay(self.corpus + "-rewritten")["mismatches"], [])
        self.assertEqual(len(CF.replay(self.corpus)["mismatches"]), len(STALE))
        self.assertEqual(self.cli("replay", "--rewrite", self.corpus, "--out", self.corpus)[0], 2)   # the corpus itself needs --in-place
        code, _out, err = self.cli("replay", "--rewrite", self.corpus, "--in-place")
        self.assertEqual(code, 0, err)
        self.assertEqual(CF.replay(self.corpus)["mismatches"], [])

    def test_an_entry_that_cannot_run_is_reported_and_copied_unchanged(self):
        with open(os.path.join(self.corpus, "zz-broken.json"), "w", encoding="utf-8") as f:
            f.write('{"kind": "nosuch", "payload": {}, "expect": {}}\n')
        out_dir = os.path.join(self.root, "copy")
        code, out, _err = self.cli("replay", "--rewrite", self.corpus, "--out", out_dir)
        self.assertEqual(code, 1)
        self.assertIn("zz-broken.json", out)
        with open(os.path.join(out_dir, "zz-broken.json"), encoding="utf-8") as f:
            self.assertEqual(f.read(), '{"kind": "nosuch", "payload": {}, "expect": {}}\n')

    def test_usage_errors(self):
        self.assertEqual(self.cli("replay", "--rewrite")[0], 2)
        self.assertEqual(self.cli("replay", "--rewrite", os.path.join(self.root, "nosuch"))[0], 2)
        self.assertEqual(self.cli("replay", "--rewrite", self.corpus, "--in-place", "--out", self.root)[0], 2)


class TestReplayDerive(_CorpusBase):
    """`replay --derive <sibling> --payload <file> --out <entry>` builds a new entry whose expect is the decision for the new payload."""

    def test_usage_errors(self):
        self.assertEqual(self.cli("replay", "--derive", os.path.join(self.corpus, UNTOUCHED))[0], 2)

    def test_derive_recomputes_the_expectation_for_the_new_payload(self):
        n = "hold-artifact-missing.json"
        payload = os.path.join(self.root, "payload.json")
        with open(payload, "w", encoding="utf-8") as f:
            json.dump(self.orig[n]["payload"], f)
        new = os.path.join(self.root, "derived-entry.json")
        code, out, err = self.cli("replay", "--derive", os.path.join(self.corpus, n), "--payload", payload, "--out", new, "--explain")
        self.assertEqual(code, 0, err)
        want = f"derived-entry reason: {json.dumps(STALE[n][1])} -> {json.dumps(self.orig[n]['expect']['reason'])}"
        self.assertIn(want, out.splitlines())
        got = self.read(self.root, "derived-entry.json")
        self.assertEqual(got["expect"], self.orig[n]["expect"])
        self.assertEqual(got["payload"], self.orig[n]["payload"])
        self.assertEqual(CF._replay_one(got), [])
        self.assertEqual(self.cli("replay", "--derive", os.path.join(self.corpus, n), "--payload", payload, "--out", new)[0], 2)  # never overwrites

    def test_derive_with_a_changed_payload_replays_clean(self):
        n = "hold-artifact-missing.json"
        p = copy.deepcopy(self.orig[n]["payload"])
        p["report"] = "a different report text"
        payload = os.path.join(self.root, "payload.json")
        with open(payload, "w", encoding="utf-8") as f:
            json.dump(p, f)
        new = os.path.join(self.root, "derived-two.json")
        code, _out, err = self.cli("replay", "--derive", os.path.join(self.corpus, n), "--payload", payload, "--out", new)
        self.assertEqual(code, 0, err)
        got = self.read(self.root, "derived-two.json")
        self.assertEqual(got["payload"], p)
        self.assertEqual(CF._replay_one(got), [])


if __name__ == "__main__":
    unittest.main()
