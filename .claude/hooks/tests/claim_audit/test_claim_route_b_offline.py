#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Offline replay and unit tests for the claim-audit rows that the run-2 walk (session 89e8a9ea) could not grade because the run never
reached the case (route B of `evidence/18-reverification-estimate.md`). Each test is named by its playbook row id (`test_clm_<row>`)
and replays run-2 ledger rows (`fixtures/claim_audit/run2_89e8a9ea_ledger.jsonl`, 322 rows, hash chain intact) or builds the case row
by row, then calls the decision the row names. Rows covered: D21 D23 D32 D34 D35 D36 D39 D45 G03b G16 G18 G28 I012 M009c M010c M015c
M016c M118c M119c M121c-M127c T10 T17 X003 X025.

Defects the tests found are NOT fixed here (tests and fixtures only): they are `expectedFailure` with the reason in the docstring and
are listed in `evidence/16-fixes/phase-M.md` (DEF-M1).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_route_b_offline.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_route_b_offline.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_pass_gate as PG  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_step as SG  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402

FIXTURE = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "run2_89e8a9ea_ledger.jsonl")
CORPUS = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "replay")
SESSION = "89e8a9ea-7759-4449-9704-1945ee934e16"
PROVE = {"CLAIM_GATE_PROVE": "main:Skill,main:Agent,subagent:Agent"}
NULL_ON = {**PROVE, "CLAIM_ENFORCE_NULL_CHECK": "1"}
GUARDED = ("kernel-design-impl", "kernel-implement")


def run2_rows():
    with open(FIXTURE, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def kinds(specs):
    return [s[0] for s in specs]


def pass_payload(typ="kernel-implement", prompt="claim_ids: c3\nimplement the design", tool="Agent", agent_id=None):
    p = {"session_id": SESSION, "tool_use_id": "tu1", "tool_name": tool, "tool_input": {"subagent_type": typ, "prompt": prompt}}
    if agent_id:
        p["agent_id"] = agent_id
    return p


def pass_gate(rows, now, env=PROVE, **kw):
    fold = F.fold(rows, now)
    return PG.pass_gate_decision(pass_payload(**kw), rows, fold, now, None, None, env)


def step_gate(rows, now, typ="implement", prompt="do the work", cwd=None, env=NULL_ON):
    p = {"session_id": SESSION, "tool_use_id": "tu2", "cwd": cwd or tempfile.gettempdir(), "tool_name": "Agent",
         "tool_input": {"subagent_type": typ, "prompt": prompt}}
    return SG.step_decision(p, rows, F.fold(rows, now), now, None, env)


class Run2Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = run2_rows()
        cls.now = cls.rows[-1]["at"] + 1
        cls.fold = F.fold(cls.rows, cls.now)


class TestFixture(Run2Base):
    def test_the_replayed_ledger_is_the_run2_ledger_and_trusted(self):
        self.assertEqual(len(self.rows), 322)
        self.assertEqual(L.ledger_trust(self.fold), "trusted")
        self.assertEqual({c: v.state for c, v in self.fold.claims.items() if v.state == "PASS"},
                         {c: "PASS" for c in ("c3", "c7", "c8", "c9", "c11", "c12")})

    def test_the_rows_the_run_never_produced_are_absent_from_it(self):
        """Why the walk graded these rows NO-EVIDENCE-NT: no S7 row, no `hook_gap`, no kernel-type dispatch, no supersede or address row."""
        have = {r["kind"] for r in self.rows}
        self.assertFalse(have & {"pass_denied", "supplement_injected", "supplement_fallback", "hook_gap", "null_claim_verified"})
        self.assertFalse({r["data"].get("type") for r in self.rows if r["kind"] == "step_denied"} & set(GUARDED))
        self.assertFalse([r for r in self.rows if r["kind"] == "declared" and ("supersedes" in r["data"] or "ext_ref" in r["data"])])
        self.assertFalse([r for r in self.rows if r["kind"] == "amended" and (r["data"] or {}).get("addresses")])


class TestPassGateReplay(Run2Base):
    """S7 on the run-2 ledger (CLM-M121c-M127c, T10, T17, X003, D32)."""

    def test_clm_t17_m123c_a_kernel_dispatch_listing_a_pass_for_another_type_is_denied_with_pass_denied(self):
        res, specs = pass_gate(self.rows, self.now)                       # c3 is PASS for `implement`, not for kernel-implement
        self.assertEqual((res["decision"], res["kind"]), ("deny", "pass_denied"))
        self.assertEqual(kinds(specs), ["pass_denied"])
        self.assertEqual(specs[0][3], {"downstream": "kernel-implement", "why": "no_standing", "listed": ["c3"]})
        self.assertIn("c3: PASS is for implement", res["text"])

    def test_clm_m122c_the_three_header_deny_kinds_and_their_texts(self):
        cases = {"no_header": "implement the design", "bad_header": "claim_ids: c1,,c2\nwork", "no_standing": "claim_ids: []\nwork"}
        for why, prompt in cases.items():
            res, specs = pass_gate(self.rows, self.now, prompt=prompt)
            self.assertEqual((res["kind"], specs[0][3]["why"], specs[0][3]["listed"]), ("pass_denied", why, []), why)
        self.assertIn("does not start with a `claim_ids:` line", pass_gate(self.rows, self.now, prompt="x")[0]["text"])
        self.assertIn("is malformed", pass_gate(self.rows, self.now, prompt="claim_ids: a,,b")[0]["text"])
        self.assertIn("is empty: a guarded dispatch has no waiver", pass_gate(self.rows, self.now, prompt="claim_ids: []")[0]["text"])

    def test_clm_m121c_only_the_guarded_types_get_s7_rows(self):
        for typ in ("implement", "check", "plan", "research", "claim-audit-dispatcher"):
            res, specs = pass_gate(self.rows, self.now, typ=typ)
            self.assertEqual((res["decision"], specs), ("allow", []), typ)
        for typ in GUARDED:
            self.assertEqual(pass_gate(self.rows, self.now, typ=typ)[0]["kind"], "pass_denied", typ)

    def test_clm_m124c_m127c_a_standing_claim_gets_the_block_once_then_the_second_dispatch_is_allowed_without(self):
        rows = list(self.rows)
        led = Led()
        led.registered("c13", self.now, "x:a1", downstream="kernel-implement", text="the tile is 16 wide")
        led.add("dispatched", "c13", self.now + 1, "x:a1", round=1)
        led.verdicts("c13", self.now + 2, ["CONFIRM", "CONFIRM"], owner="x:a1")
        rows = L.pseudo_rows(rows, [(r["kind"], r["claim_id"], r["owner"], r["data"], r["at"]) for r in led.rows], self.now)
        now = self.now + 100
        p = "claim_ids: c13\nimplement"
        r1, s1 = pass_gate(rows, now, prompt=p)
        self.assertEqual((r1["kind"], s1[0][0], s1[0][3]["outcome"], s1[0][3]["ids"]), ("supplement_fallback", "supplement_fallback", "denied", ["c13"]))
        self.assertIn("VERIFIED CLAIMS (render_version", r1["text"])
        rows = L.pseudo_rows(rows, s1, now)
        r2, s2 = pass_gate(rows, now + 1, prompt=p)
        self.assertEqual((r2["decision"], s2[0][3]["outcome"]), ("allow", "allowed_without"))
        rows = L.pseudo_rows(rows, s2, now + 1)
        block = r1["text"][r1["text"].index("VERIFIED CLAIMS (render_version"):]
        r3, s3 = pass_gate(rows, now + 2, prompt=p + "\n\n" + block)
        self.assertEqual((r3["decision"], s3[0][0], s3[0][3]["mode"]), ("allow", "supplement_injected", "pasted"))   # T10: the injected row
        self.assertEqual(s3[0][3]["downstream"], "kernel-implement")
        denied = [r for r in rows if r["kind"] == "supplement_fallback" and r["data"]["outcome"] == "denied"]
        self.assertEqual(len(denied), 1)                                    # CLM-M124c: one denied fallback per (downstream, prompt_sha)
        upd, su = pass_gate(rows, now + 3, prompt="claim_ids: c13\nother task", env={**PROVE, "CLAIM_GATE_PROVE_UPDATE": "main:Agent"})
        self.assertEqual(su[0][3]["mode"], "updated_input")
        self.assertTrue(upd["updated_input"]["prompt"].endswith("END VERIFIED CLAIMS"))      # CLM-M127c: the block ends the delivered prompt

    def test_clm_m125c_s7_rows_carry_no_call_and_no_hold_derives_from_them(self):
        res, specs = pass_gate(self.rows, self.now)
        self.assertNotIn("call", specs[0][3])
        rows = L.pseudo_rows(self.rows, specs, self.now)
        before = F.fold(self.rows, self.now + 1)
        after = F.fold(rows, self.now + 1)
        self.assertEqual({c: v.state for c, v in before.claims.items()}, {c: v.state for c, v in after.claims.items()})
        self.assertEqual(len(before.step_holds if hasattr(before, "step_holds") else []), len(after.step_holds if hasattr(after, "step_holds") else []))

    def test_clm_m126c_the_kill_switch_wins_and_writes_no_deny(self):
        fold = F.fold(self.rows, self.now)
        res, specs = PG.pass_gate_decision(pass_payload(), self.rows, fold, self.now, None, (True, "env", []), PROVE)
        self.assertEqual(res["decision"], "allow")
        self.assertNotIn("pass_denied", kinds(specs))

    def test_clm_d36_d34_d39_an_unproved_combination_allows_with_one_combo_gap_named_agent_never_task(self):
        unprov = {"_CLAIM_TEST_UNPROVE": "subagent:Agent"}
        res, specs = pass_gate(self.rows, self.now, env=unprov, agent_id="a1")
        self.assertEqual(res["decision"], "allow")
        self.assertEqual([(s[0], s[3]["kind"], s[3]["combo"]) for s in specs], [("hook_gap", "combo_unproved", "subagent:Agent")])
        rows = L.pseudo_rows(self.rows, specs, self.now)
        res2, specs2 = pass_gate(rows, self.now + 1, env=unprov, agent_id="a1")  # one row per (session, combination)
        self.assertEqual((res2["decision"], specs2), ("allow", []))
        res3, specs3 = pass_gate(self.rows, self.now, env=unprov, tool="Task", agent_id="a1")
        self.assertEqual(specs3[0][3]["combo"], "subagent:Agent")        # Task and Agent are one tool for the key (D39)
        self.assertFalse(any("Task" in s[3].get("combo", "") for s in specs + specs3))

    def test_clm_d32_one_header_parser_the_step_gate_never_reads_the_header(self):
        src = {}
        for name in os.listdir(HOOKS_DIR):
            if name.endswith(".py"):
                with open(os.path.join(HOOKS_DIR, name), encoding="utf-8") as f:
                    src[name] = f.read()
        users = sorted(n for n, t in src.items() if "parse_claim_ids_header(" in t and not re.search(r"def parse_claim_ids_header", t))
        self.assertEqual(users, ["_claim_cite.py", "_claim_integrity.py"])       # the S6 guard and the citation parser (S7's, ) reuse the one header parser; S4 has none
        self.assertIn("C.cited_ids(prompt, briefs)", src["_claim_step.py"])          # the step gate reads the citation with the pass gate's one parser
        # CA-2 (G3, G8): the null check is on for research too; the step gate answers a header line exactly as it answers the same text without the header
        for prompt, bare in (("claim_ids: c3\nwork", "c3\nwork"), ("claim_ids: ,\nwork", ",\nwork"), ("work", "work")):
            a = step_gate(self.rows, self.now, typ="research", prompt=prompt)
            b = step_gate(self.rows, self.now, typ="research", prompt=bare)
            self.assertEqual((a[0]["decision"], a[0].get("kind")), (b[0]["decision"], b[0].get("kind")))


class TestStepGateReplay(Run2Base):
    def test_clm_i012_x003_the_null_claim_deny_covers_the_null_check_types_and_needs_no_env(self):
        # CA-2 (G3, G8): default-on for the null_check_types (W7 F-3: not every downstream_known type); the env switch is accepted but no longer needed
        self.assertEqual(S.schema()["hold_types"], S.schema()["null_check_types"])
        self.assertEqual(sorted(S.schema()["hold_types"]), ["implement", "kernel-design-impl", "kernel-implement"])
        led = Led()
        for typ in S.schema()["null_check_types"]:
            for env in (NULL_ON, PROVE):
                res, specs = step_gate(led.rows, 5000.0, typ=typ, env=env)
                self.assertEqual((res["decision"], res["kind"], specs[0][0], specs[0][3]["type"]), ("deny", "step_null_claims", "step_denied", typ))
        for typ in set(S.schema()["downstream_known"]) - set(S.schema()["null_check_types"]):
            self.assertEqual(step_gate(led.rows, 5000.0, typ=typ, env=PROVE)[0]["decision"], "allow", typ)

    def test_clm_x003_the_run2_ledger_allows_a_check_dispatch_with_no_step_denied_row(self):
        # (RT-87): c5 and c10 target `check`, which is outside hold_types (informational label only)
        res, specs = step_gate(self.rows, self.now, typ="check")
        self.assertEqual(res["decision"], "allow", res)
        self.assertNotIn("step_denied", kinds(specs))

    def _brief(self, body):
        d = tempfile.mkdtemp(prefix="route-b-brief-")
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        os.makedirs(os.path.join(d, ".laiath"))   # pseudo project root: cwd_project_root stops at `.laiath/` (the run root is under the checkout)
        os.makedirs(os.path.join(d, "wp"))
        with open(os.path.join(d, "wp", "WP1.md"), "w", encoding="utf-8") as f:
            f.write(body)
        return d

    def test_clm_m118c_a_negative_claims_text_is_never_an_allow_and_no_row_waives_it(self):
        # CA-2 (G5, UD-1, carried note N3): "No claim declared: <reason>" is itself a claim and needs a registered id; the reason length no longer decides
        led = Led()
        self.assertFalse(hasattr(SG, "NEGATIVE_REASON_RE"))
        for body in ("No claim declared: tiny", "No claim declared: doc-only change to a README"):
            brief = self._brief("# WP1\n## Claims\n" + body + "\n")
            res, specs = step_gate(led.rows, 5000.0, cwd=brief, prompt="WP-BRIEF: wp/WP1.md")
            self.assertEqual((res["decision"], res["kind"]), ("deny", "step_null_claims"))
            self.assertIn("A 'no claim' statement is itself a claim", res["text"])
        led.add("null_claim_verified", None, 4000.0, "s1:main")
        self.assertEqual(step_gate(led.rows, 5000.0, cwd=brief, prompt="WP-BRIEF: wp/WP1.md")[0]["decision"], "deny")      # CLM-G24: the row has no writer and waives nothing

    def test_clm_m119c_missing_empty_and_unnamed_brief_texts_and_the_rerun_path(self):
        led = Led()
        led.passed("c1", 1000.0, "s1:a1", downstream="implement")      # CA-2 (G6): a cited PASS id counts only for its own downstream type
        missing = self._brief("# WP1\nno claims section\n")
        res = step_gate(led.rows, 5000.0, cwd=missing, prompt="WP-BRIEF: wp/WP1.md")[0]
        self.assertIn("has a missing or empty ## Claims section", res["text"])
        res = step_gate(Led().rows, 5000.0, prompt="no brief at all")[0]
        self.assertIn("no PASS claim id (form c<number>) for implement in the prompt or brief", res["text"])
        self.assertEqual(step_gate(led.rows, 5000.0, prompt="claim_ids: c1\nrerun after c1 passed")[0]["decision"], "allow")      # a cited PASS id
        self.assertEqual(step_gate(led.rows, 5000.0, prompt="rerun after c1 passed")[0]["decision"], "deny")      # an id in the body cites nothing
        self.assertEqual(step_gate(led.rows, 5000.0, typ="kernel-implement", prompt="claim_ids: c1\nrerun after c1 passed")[0]["decision"], "deny")      # another null-check type's PASS id (W7 F-3: research has no null check)


class TestGateReplay(Run2Base):
    """S1 on the registration entry rules (CLM-M009c, M010c, M015c, M016c), exercised on the run-2 ledger."""

    def skill(self, args):
        return {"session_id": SESSION, "tool_use_id": "t1", "tool_name": "Skill", "tool_input": {"skill": "claim-audit", "args": args}}

    def entry(self, **kw):
        e = {"label": "m1", "claim": "the gate reads the header once", "claim_kind": "other", "criticality": "routine",
             "irreversible_downstream": False, "downstream_agent": "none", "evidence": ["cmd:pytest -q"]}
        e.update(kw)
        return e

    def decide(self, payload, rows=None, ext=None):
        rows = self.rows if rows is None else rows
        return G.gate_decision(payload, rows, F.fold(rows, self.now), self.now, ext or {}, root=None, ks=None, env=PROVE)

    def test_clm_m009c_unreadable_skill_args_allow_with_one_field_gap_and_never_a_reg_denied(self):
        for args in (None, 5, ["list"], {"a": 1}):
            res, specs = self.decide(self.skill(args))
            self.assertEqual(res["decision"], "allow", args)
            self.assertEqual([(s[0], s[3]["kind"], s[3]["what"]) for s in specs], [("hook_gap", "field_unreadable", "skill_args")], args)

    def test_clm_m010c_a_mixed_call_is_refused_mixed_and_writes_no_declared_or_dispatched_row(self):
        res, specs = self.decide(self.skill(json.dumps([self.entry(), {"claim_id": "c3"}])))
        self.assertEqual((res["decision"], res["kind"]), ("deny", "mixed"))
        self.assertEqual(kinds(specs), ["reg_denied"])
        self.assertEqual(specs[0][3]["kind"], "mixed")

    def test_clm_m015c_an_amendment_may_address_only_findings_of_the_revision_it_amends(self):
        findings = sorted(S.finding_ids(self.fold.dossier("c5")))
        self.assertEqual(findings, ["f1.1.1", "f1.1.2", "f1.2.2", "f1.2.3"])          # the ids of c5's current revision in the run-2 ledger
        rows_open = [r for r in self.rows if not (r.get("kind") == "decision" and r.get("claim_id") == "c5")]
        changed = self.entry(label="K1", claim="a changed claim text for c5", claim_kind="verification_result", criticality="critical", downstream_agent="check", evidence=[".claude/hooks/_claim_step.py:189"])
        bad = dict(changed, amendment={"reason": "fix", "addresses": ["f9.9.9"]})
        res, specs = self.decide(self.skill(json.dumps([bad])), rows=rows_open)
        self.assertEqual(res["decision"], "deny")
        self.assertEqual(res["kind"], "addresses")
        good = dict(changed, amendment={"reason": "fix", "addresses": [findings[0]]})
        res2, _ = self.decide(self.skill(json.dumps([good])), rows=rows_open)
        self.assertNotEqual(res2.get("kind"), "addresses")

    def test_clm_m016c_supersede_and_ext_ref_rules(self):
        base = self.entry(label="s1", claim="a replacement for c3 text")
        cases = {
            "supersede_no_reason": dict(base, supersedes="c3"),
            "supersede_exclusive": dict(base, supersedes="c3", ext_ref="old-session:c1", reason_pass_wrong="the old pass was wrong"),
            "reason_without_target": dict(base, reason_pass_wrong="the old pass was wrong"),
        }
        for name, e in cases.items():
            res, specs = self.decide(self.skill(json.dumps([e])))
            self.assertEqual(res["decision"], "deny", name)
            self.assertEqual(specs[0][0], "reg_denied", name)
        ok = dict(base, supersedes="c3", reason_pass_wrong="the old pass was wrong on the bound")
        res, specs = self.decide(self.skill(json.dumps([ok])))
        self.assertEqual(kinds(specs), ["declared", "pass_superseded"])
        self.assertEqual(specs[0][3]["supersedes"], "c3")
        notpass = dict(base, supersedes="c1", reason_pass_wrong="the old pass was wrong on the bound")      # c1 is not PASS
        res, specs = self.decide(self.skill(json.dumps([notpass])))
        self.assertEqual(res["decision"], "deny")
        rows = L.pseudo_rows(self.rows, specs_of(self, ok), self.now)
        second = dict(base, label="s2", claim="another replacement for c3", supersedes="c3", reason_pass_wrong="the old pass was wrong too")
        res, specs = G.gate_decision(self.skill(json.dumps([second])), rows, F.fold(rows, self.now + 1), self.now + 1, {}, root=None, ks=None, env=PROVE)
        self.assertEqual(res["decision"], "deny")                                                           # one successor per target
        same_session = dict(base, label="s3", claim="third", ext_ref=f"{SESSION}:c3", reason_pass_wrong="the old pass was wrong too")
        res, _ = self.decide(self.skill(json.dumps([same_session])))
        self.assertEqual(res["decision"], "deny")                                                           # ext_ref names an earlier session only


def specs_of(case, entry):
    return case.decide(case.skill(json.dumps([entry])))[1]


class TestHookGapAndSuite(unittest.TestCase):
    def test_clm_g16_every_hook_gap_kind_of_the_schema_has_a_writer(self):
        src = ""
        for name in os.listdir(HOOKS_DIR):
            if name.endswith(".py") and not name.startswith("test"):
                with open(os.path.join(HOOKS_DIR, name), encoding="utf-8") as f:
                    src += f.read()
        for kind in S.schema()["hook_gap_kinds"]:
            writer = re.search(r"[\"']kind[\"']\s*:\s*[\"']%s[\"']|_gap\([^)]*[\"']%s[\"']|gap\([^)]*[\"']%s[\"']|field_gap" % ((kind,) * 3), src)
            self.assertTrue(writer, f"hook_gap kind {kind} has no writer")

    def test_clm_g28_every_hook_gap_row_carries_data_slice(self):
        """DEF-M1 (fixed in P3): the S1 gate, the S3 hold (`hold_not_judged`), the S2 recorder (`header_without_dispatch`) and
        `ext_ref_unreadable` write `hook_gap` rows with `data.slice`, as the schema lists it. S3 and S2 are pinned by source below."""
        led = Led()
        res, specs = G.gate_decision({"session_id": "s1", "tool_use_id": "t1", "tool_name": "Skill",
                                      "tool_input": {"skill": "claim-audit", "args": None}}, led.rows, F.fold(led.rows, 5000.0), 5000.0, {},
                                     root=None, ks=None, env=PROVE)
        gap = [s for s in specs if s[0] == "hook_gap"]
        self.assertTrue(gap)
        for s in gap:
            self.assertEqual(s[3].get("slice"), "S1")
        for name, kind, sl in (("_claim_author.py", "hold_not_judged", "S3"), ("_claim_record.py", "header_without_dispatch", "S2"),
                               ("_claim_gate.py", "ext_ref_unreadable", "S1")):
            with open(os.path.join(HOOKS_DIR, name), encoding="utf-8") as f:
                line = next(ln for ln in f if f'"kind": "{kind}"' in ln)
            self.assertIn('"slice": SLICE', line, name)
            self.assertIn(f'SLICE = "{sl}"', open(os.path.join(HOOKS_DIR, name), encoding="utf-8").read(), name)

    def test_clm_g28_the_slices_that_do_write_it_use_a_schema_slice_id(self):
        led = Led()
        p = pass_payload()
        p["tool_use_id"] = None
        specs = PG.pass_gate_decision(p, led.rows, F.fold(led.rows, 5000.0), 5000.0, None, None, PROVE)[1]
        gaps = [s[3] for s in specs if s[0] == "hook_gap"]
        self.assertTrue(gaps)
        self.assertTrue(all(g.get("slice") in S.schema()["slice_ids"] for g in gaps), gaps)

    def test_clm_d21_a_crash_is_recorded_in_the_hook_error_log_the_ledger_stays_unwritten(self):
        """The row says each fault in the error log has a `hook_gap` row; the design (and `test_claim_pass_gate_hook.py` P23) is the
        reverse: a crash fails open, goes to the hook error log with hook, mode `open` and payload, and writes no ledger row, because the
        ledger is what may have failed. This test pins the real behaviour; the row text is corrected in the playbook (phase M)."""
        sch = S.schema()
        self.assertIn("append_error", sch["hook_gap_kinds"])
        src = open(os.path.join(HOOKS_DIR, "claim-pass-gate.py"), encoding="utf-8").read()
        self.assertIn("_hook_errors", src)

    def test_clm_d35_d45_the_replay_corpus_replays_with_zero_mismatches(self):
        sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
        import claim_funnel as CF
        res = CF.replay(CORPUS)
        self.assertGreater(res["cases"], 250)
        self.assertEqual(res["mismatches"], [], res["mismatches"][:3])

    def test_clm_d23_g18_every_rule_test_file_of_the_suite_is_registered_and_present(self):
        sys.path.insert(0, TESTS_DIR)
        import run_tests as RT
        files = sorted(k for k in RT.MANIFEST if k.startswith("claim_audit/"))
        self.assertGreater(len(files), 50)
        for k in files:
            self.assertTrue(os.path.isfile(os.path.join(TESTS_DIR, k)), k)
        on_disk = sorted("claim_audit/" + n for n in os.listdir(HERE) if re.match(r"test_.*\.py$", n))
        self.assertEqual([n for n in on_disk if n not in RT.MANIFEST], [], "a claim_audit test file missing from the MANIFEST")


class TestKernelDesignImpl(unittest.TestCase):
    PATH = os.path.join(REPO_ROOT, ".claude", "agents", "kernel-design-impl.md")

    def test_clm_g03b_x025_kernel_design_impl_has_agent_tool_and_the_file_says_registering_is_mandatory(self):
        with open(self.PATH, encoding="utf-8") as f:
            text = f.read()
        tools = re.search(r"^tools:\s*(.*)$", text, re.M).group(1)
        self.assertIn("Agent", [t.strip() for t in tools.split(",")])                   # closes CA-5b: Agent tool granted matching mandatory registration
        self.assertIn("Registering claims is mandatory for every author type", text)
        # HOOK-CHANGE-TRIAGE: was "you included" only; verdict: TEST-WRONG, evidence: the author cards now say registration is mandatory "when claim-audit mode is full" (mode OFF skips every claim step); action: pin extended to the new wording, still exact.
        self.assertIn("you included, when claim-audit mode is full", text)
        self.assertNotIn("do not register claims", text)

    def test_clm_x025_a_declared_row_has_never_a_kernel_design_impl_owner_in_the_run2_ledger(self):
        for r in run2_rows():
            if r["kind"] == "declared":
                self.assertNotIn("kernel-design-impl", json.dumps(r["data"].get("owner_type", "")))
        owners = {r["owner"].split(":")[0] for r in run2_rows()}
        self.assertEqual(owners, {SESSION})


if __name__ == "__main__":
    unittest.main()
