#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Claim schema: severity table, criticality floor, entry-guard shape, event-owner matrix and constants,
and the generated-text drift guard for the claim-audit agent prompts.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_schema_and_text.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_schema_and_text.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_schema as S  # noqa: E402

REPO = REPO_ROOT
GEN = os.path.join(REPO, ".laiath", "scripts", "gen_claim_text.py")


def f(scope, impact, cost):
    return {"scope": scope, "impact": impact, "cost": cost}


class TestSeverity(unittest.TestCase):
    def test_table(self):
        cases = [
            (f("wording", "irreversible", "L"), 1),
            (f("premise", "irreversible", "S"), 2), (f("core", "irreversible", "M"), 3), (f("core", "irreversible", "L"), 3),
            (f("core", "part", "L"), 1), (f("core", "part", "S"), 2), (f("premise", "part", "M"), 2),
            (f("core", "doc", "S"), 2), (f("core", "doc", "M"), 1),
            (f("core", "none", "S"), 1),
        ]
        for finding, want in cases:
            self.assertEqual(S.severity([finding]), want, finding)

    def test_no_findings_depends_on_criticality_or_irreversible(self):
        self.assertEqual(S.severity([]), 1)
        self.assertEqual(S.severity([], critical=True), 2)
        self.assertEqual(S.severity([], irreversible_downstream=True), 2)

    def test_two_findings_take_higher_scope_and_impact_lower_cost(self):
        self.assertEqual(S.severity([f("wording", "none", "L"), f("core", "irreversible", "S")]), 2)   # core, irreversible, cost S
        self.assertEqual(S.severity([f("core", "part", "S"), f("core", "part", "L")]), 2)             # lower cost S -> 2

    def test_median_of_three(self):
        three = [f("wording", "none", "L"), f("core", "irreversible", "M"), f("core", "irreversible", "S")]
        self.assertEqual(S.severity(three), 3)          # scope core, impact irreversible, cost median M
        self.assertEqual(S.severity([f("core", "irreversible", "M")] * 3), 3)


class TestCriticalityAndGuard(unittest.TestCase):
    def test_floor(self):
        self.assertTrue(S.is_critical(True, "other", None))
        self.assertTrue(S.is_critical(False, "root_cause", None))
        self.assertTrue(S.is_critical(False, "other", "kernel-implement"))
        self.assertFalse(S.is_critical(False, "other", "implement"))

    def good(self, **kw):
        c = {"claim": "X holds", "label": "x", "claim_kind": "other", "criticality": "routine",
             "irreversible_downstream": False, "downstream_agent": "none", "evidence": ["cmd:pytest -q"]}
        c.update(kw)
        return c

    def test_valid_and_invalid_shapes(self):
        self.assertEqual(S.validate_claim(self.good()), [])
        for bad in ({"claim": ""}, {"claim": "<claim text>"}, {"claim_kind": "x"}, {"criticality": "high"},
                    {"irreversible_downstream": "no"}, {"evidence": []}, {"evidence": [" "]}):
            self.assertNotEqual(S.validate_claim(self.good(**bad)), [], bad)
        miss = self.good()
        del miss["evidence"]
        self.assertEqual(S.validate_claim(miss), ["missing evidence"])

    def test_label_is_required_and_downstream_must_be_known(self):
        miss = self.good()
        del miss["label"]
        self.assertEqual(S.validate_claim(miss), ["label: missing"])
        self.assertNotEqual(S.validate_claim(self.good(label=" ")), [])
        self.assertNotEqual(S.validate_claim(self.good(downstream_agent="nobody")), [])
        self.assertEqual(S.validate_claim(self.good(downstream_agent="kernel-implement")), [])

    def test_supersedes_and_ext_ref_rules(self):
        ok = self.good(supersedes="c1", reason_pass_wrong="missed X")
        self.assertEqual(S.validate_claim(ok), [])
        self.assertNotEqual(S.validate_claim(self.good(supersedes="c1")), [])                       # no reason
        self.assertNotEqual(S.validate_claim(self.good(supersedes="c1", ext_ref="s:c2", reason_pass_wrong="r")), [])
        self.assertNotEqual(S.validate_claim(self.good(reason_pass_wrong="r")), [])
        self.assertEqual(S.validate_claim(self.good(ext_ref="sess9:c4", reason_pass_wrong="r")), [])
        self.assertNotEqual(S.validate_claim(self.good(ext_ref="nocolon", reason_pass_wrong="r")), [])

    def test_evidence_path_check_with_a_root(self):
        self.assertNotEqual(S.validate_claim(self.good(evidence=["no/such/file.py:3"]), root=REPO), [])
        self.assertEqual(S.validate_claim(self.good(evidence=[".claude/hooks/claim_schema.json:3"]), root=REPO), [])
        self.assertEqual(S.validate_claim(self.good(evidence=["cmd:true"]), root=REPO), [])
        # CA-1 (G10): forward-looking target/future/planned evidence paths that are not yet on disk support no claim:
        self.assertNotEqual(S.validate_claim(self.good(evidence=["target:new_module.py:10"]), root=REPO), [])
        self.assertNotEqual(S.validate_claim(self.good(evidence=["future:crates/api/src/new.rs"]), root=REPO), [])
        self.assertNotEqual(S.validate_claim(self.good(evidence=["planned:docs/new.md"]), root=REPO), [])
        self.assertEqual(S.validate_claim(self.good(evidence=["target:.claude/hooks/claim_schema.json:3"]), root=REPO), [])   # it exists: admitted

    def test_amendment_trigger_and_guard(self):
        cur = {"text": "X holds", "evidence": ["cmd:pytest -q"], "reason": "", "claim_kind": "other",
               "criticality": "routine", "irreversible_downstream": False, "downstream_agent": "none",
               "opened_ever": False}
        same = self.good(claim="  X   holds ")
        self.assertEqual(S.classify_redeclaration(same, cur), "same")                    # whitespace is not a change
        meta = self.good(criticality="critical")
        self.assertEqual(S.classify_redeclaration(meta, cur), "amend_no_reason")
        self.assertEqual(S.classify_redeclaration(self.good(criticality="critical", amendment={"reason": "why"}), cur), "amend")
        self.assertEqual(S.validate_amendment(self.good(criticality="critical", amendment={"reason": "why"}), cur), [])
        low = dict(cur, criticality="critical")
        self.assertTrue(any("floor_lowered" in p for p in
                            S.validate_amendment(self.good(claim="new", amendment={"reason": "why"}), low)))
        opened = dict(cur, opened_ever=True)
        self.assertTrue(any("fixed after" in p for p in S.validate_amendment(
            self.good(claim_kind="root_cause", amendment={"reason": "why"}), opened)))
        # an amendment block on identical content is not an amendment: one outcome, `same` (the id is returned)
        self.assertEqual(S.classify_redeclaration(self.good(amendment={"reason": "why"}), cur), "same")
        self.assertEqual(S.classify_redeclaration(self.good(amendment={}), cur), "same")
        self.assertFalse(any("changes nothing" in p for p in S.validate_amendment(self.good(), cur)))

    def test_evidence_paths_are_confined_to_the_repo_root(self):
        for bad in ("/etc/hostname", "../outside.txt", "a/../../b.txt:3", "/abs/x:1"):
            self.assertTrue(any("outside the repo root" in p for p in S._evidence_problems([bad], REPO)), bad)
            self.assertTrue(any("outside the repo root" in p for p in S._evidence_problems([bad])), bad)   # lexical, no root
        self.assertEqual(S._evidence_problems([".claude/hooks/claim_schema.json:3"], REPO), [])
        self.assertEqual(S.evidence_hashes(["/etc/hostname", "../x"], REPO), {})
        import tempfile
        with tempfile.TemporaryDirectory() as td:                            # a symlink that leaves the root
            outside = os.path.join(td, "outside")
            root = os.path.join(td, "root")
            os.makedirs(outside)
            os.makedirs(root)
            with open(os.path.join(outside, "secret.txt"), "w") as f:
                f.write("x")
            try:
                os.symlink(outside, os.path.join(root, "link"))
            except OSError:
                return
            self.assertTrue(any("outside the repo root" in p for p in S._evidence_problems(["link/secret.txt"], root)))
            self.assertEqual(S.evidence_hashes(["link/secret.txt"], root), {})

    def test_evidence_a_seat_cannot_read_is_refused_at_registration(self):
        # HOOK-CHANGE-TRIAGE 2026-11-29 evidence-refusals: _claim_schema.py _evidence_problems refuses oversize, unreadable and past-EOF evidence;
        # failure was "none (new coverage)"; verdict: ADDED; evidence: .claude/hooks/_claim_schema.py _unreadable_evidence_problem; action: hook fixed.
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "three.txt"), "w") as fh:
                fh.write("a\nb\nc\n")
            with open(os.path.join(root, "big.txt"), "w") as fh:
                fh.write("x\n" * 40)
            os.makedirs(os.path.join(root, "adir"))
            # HOOK-CHANGE-TRIAGE 2026-11-29 evidence-refusals _claim_schema.py: past-EOF line and no-suffix path cases of _evidence_problems;
            # failure was "none (new coverage)"; verdict: ADDED;
            # evidence: _claim_schema.py _unreadable_evidence_problem (.claude/hooks/_claim_schema.py:316); action: test added.
            # past-EOF line: refused; the control (same path, a valid line) and a path with no suffix pass
            self.assertTrue(any("past the end" in p for p in S._evidence_problems(["three.txt:4"], root)))
            self.assertTrue(any("past the end" in p for p in S._evidence_problems(["three.txt:99"], root)))
            self.assertEqual(S._evidence_problems(["three.txt:3"], root), [])
            self.assertEqual(S._evidence_problems(["three.txt:1"], root), [])
            self.assertEqual(S._evidence_problems(["three.txt"], root), [])
            self.assertEqual(S._evidence_problems(["target:three.txt:3"], root), [])
            self.assertTrue(any("past the end" in p for p in S._evidence_problems(["target:three.txt:4"], root)))
            # HOOK-CHANGE-TRIAGE 2026-11-29 evidence-refusals _claim_schema.py: directory and cmd: evidence cases of _evidence_problems;
            # failure was "none (new coverage)"; verdict: ADDED;
            # evidence: _claim_schema.py _unreadable_evidence_problem (.claude/hooks/_claim_schema.py:316); action: test added.
            # a directory: accepted with no suffix, refused with one
            self.assertEqual(S._evidence_problems(["adir"], root), [])
            self.assertTrue(any("not readable" in p for p in S._evidence_problems(["adir:1"], root)))
            # the refusal is an `entry` problem like the existing path problems
            bad = S._evidence_problems(["three.txt:4"], root)[0]
            self.assertEqual(S.problem_kind(bad), "entry")
            # cmd: items are never read
            self.assertEqual(S._evidence_problems(["cmd:cat three.txt:99"], root), [])
            # HOOK-CHANGE-TRIAGE 2026-11-29 evidence-refusals _claim_schema.py: oversize evidence cases under a lowered EVIDENCE_READ_MAX_BYTES;
            # failure was "none (new coverage)"; verdict: ADDED;
            # evidence: _claim_schema.py EVIDENCE_READ_MAX_BYTES (.claude/hooks/_claim_schema.py:389); action: test added.
            # oversize: EVIDENCE_READ_MAX_BYTES monkeypatched small (80-byte big.txt, 6-byte three.txt)
            old = S.EVIDENCE_READ_MAX_BYTES
            S.EVIDENCE_READ_MAX_BYTES = 10
            try:
                self.assertTrue(any("too large" in p for p in S._evidence_problems(["big.txt"], root)))
                self.assertTrue(any("too large" in p for p in S._evidence_problems(["big.txt:2"], root)))
                self.assertEqual(S._evidence_problems(["three.txt:2"], root), [])        # control: under the cap
                self.assertEqual(S._evidence_problems(["cmd:cat big.txt"], root), [])
            finally:
                S.EVIDENCE_READ_MAX_BYTES = old
            # HOOK-CHANGE-TRIAGE 2026-11-29 evidence-refusals _claim_schema.py: control after the oversize bound is restored;
            # failure was "none (new coverage)"; verdict: ADDED;
            # evidence: _claim_schema.py EVIDENCE_READ_MAX_BYTES (.claude/hooks/_claim_schema.py:389); action: test added.
            self.assertEqual(S._evidence_problems(["big.txt:2"], root), [])              # control: restored cap accepts it
            # unreadable file (chmod 000); root can read anything, so the case is skipped with the reason printed
            locked = os.path.join(root, "locked.txt")
            with open(locked, "w") as fh:
                fh.write("a\nb\n")
            os.chmod(locked, 0)
            try:
                if hasattr(os, "geteuid") and os.geteuid() == 0:
                    print("SKIP unreadable-evidence case: running as root, chmod 000 does not block the read")
                else:
                    # HOOK-CHANGE-TRIAGE 2026-11-29 evidence-refusals _claim_schema.py: unreadable (chmod 000) evidence file cases, skipped as root;
                    # failure was "none (new coverage)"; verdict: ADDED;
                    # evidence: _claim_schema.py _unreadable_evidence_problem (.claude/hooks/_claim_schema.py:316); action: test added.
                    self.assertTrue(any("not readable" in p for p in S._evidence_problems(["locked.txt:1"], root)))
                    self.assertTrue(any("not readable" in p for p in S._evidence_problems(["locked.txt"], root)))
                    os.chmod(locked, 0o644)
                    self.assertEqual(S._evidence_problems(["locked.txt:1"], root), [])   # control: readable again
            finally:
                os.chmod(locked, 0o644)

    def test_r54_batch_problems_refuse_a_twin_within_one_batch(self):
        a = self.good(label="a", claim="X holds", evidence=["cmd:t"])
        twin = self.good(label="b", claim="  X   holds", evidence=["cmd:t"])
        self.assertEqual(S.batch_problems([a, self.good(label="c", claim="Y")]), [])
        self.assertEqual([S.problem_kind(p) for p in S.batch_problems([a, twin])], ["duplicate"])
        self.assertEqual([S.problem_kind(p) for p in S.batch_problems([a, dict(a, claim="Z")])], ["label"])
        self.assertEqual([S.problem_kind(p) for p in S.batch_problems(
            [dict(a, claim_id="c1"), dict(twin, label="q", claim="W", claim_id="c1")])], ["label"])
        succ = self.good(label="s", claim="X holds", evidence=["cmd:t"], supersedes="c9", reason_pass_wrong="r")
        self.assertEqual([S.problem_kind(p) for p in S.batch_problems([a, succ])], ["duplicate"])   # successors too

    def test_entry_to_data_is_the_only_mapping(self):
        e = self.good(claim="X holds", criticality="critical", irreversible_downstream=True, downstream_agent="none",
                      supersedes="c1", reason_pass_wrong="missed X")
        d = S.entry_to_data(e, "declared", {"a.py": "ab12"})
        self.assertEqual((d["text"], d["critical"], d["irrev"], d["downstream"], d["reason"], d["supersedes"]),
                         ("X holds", True, True, "none", "missed X", "c1"))      # `none` stays a value
        self.assertEqual(d["evidence_hash"], {"a.py": "ab12"})
        a = S.entry_to_data(self.good(amendment={"reason": "r", "addresses": ["f1"]}), "amended")
        self.assertEqual((a["reason"], a["addresses"]), ("r", ["f1"]))
        with self.assertRaises(ValueError):
            S.entry_to_data(e, "other")
        allowed = {k for v in S.schema()["event_data"].values() for k in v}
        self.assertLessEqual(set(d) | set(a), allowed)                    # every produced key is listed in the schema

    def test_event_data_covers_every_s1_event_the_fold_reads(self):
        ev = S.schema()["events"]
        for kind in S.schema()["event_data"]:
            self.assertIn(kind, ev, kind)
        self.assertEqual(ev["rev_exhausted"], "claim-dispatch-gate:S1")
        self.assertEqual(S.schema()["deny_delivery_proved"], ["main:Skill", "main:Agent", "main:Bash", "main:Write", "main:Edit", "main:MultiEdit", "main:NotebookEdit", "subagent:Agent", "subagent:Bash", "subagent:Write", "subagent:Edit", "subagent:MultiEdit", "subagent:NotebookEdit"])


class TestSchemaContent(unittest.TestCase):
    def test_constants_match_the_plan_inventory(self):
        c = S.schema()["constants"]
        self.assertEqual((c["T1_idle_s"], c["T2_round_s"], c["T3_hold_step_s"], c["T4_author_wait_s"]), (1800, 600, 1800, 1320))
        self.assertEqual((c["C1_author_blocks"], c["C2_validation_denies"], c["C3_main_blocks"], c["C4_rounds_per_owner"],
                          c["C5_lineage_cap"], c["seat_cap"], c["batch_cap"]), (3, 3, 3, 8, 2, 3, 3))
        self.assertEqual((c["C7_amend_cap"], c["max_revisions"]), (3, 4))
        self.assertEqual(c["max_revisions"], 1 + c["C7_amend_cap"])
        self.assertEqual(c["C9_rounds_lifetime"], 24)
        self.assertIn("C6_exec_blocks_per_decision", S.schema()["reserved_constants"])
        self.assertEqual((c["supplement_max_chars"], c["supplement_text_max_chars"], c["supplement_item_max_chars"]),
                         (6000, 1200, 400))
        self.assertEqual((c["evidence_max_items"], c["render_max_findings"], c["render_cut_mark"]), (8, 6, " [cut, see ledger]"))
        self.assertEqual(c["T4_author_wait_s"], 2 * c["T2_round_s"] + 120)
        self.assertEqual(c["kill_switch_max_ahead_s"], 4 * 3600)
        self.assertEqual(c["hook_timeouts_s"], {"claim-write-observer": 5, "claim-dispatch-gate": 15, "claim-verdict-recorder": 15,
                                               "claim-author-hold": 500, "claim-step-gate": 15, "claim-pass-gate": 15,
                                               "claim-main-stop": 20, "claim-handback-gate": 15,
                                               "claim-author-register-gate": 15, "audit-recursion-guard": 15})
        self.assertIsInstance(c["C10_handback_denies"], int)
        self.assertEqual(c["C10_handback_denies"], 2)
        self.assertLess(c["in_hook_wait_s"], c["hook_timeouts_s"]["claim-author-hold"] - 10 + 1)

    def test_constants_version_pins_the_constants_and_the_guarded_set(self):
        """Plan 6.1: the fold derives timers, caps and `critical` from these values at read time and stamps none in rows, so
        a change is a deploy boundary: bump `constants_version` and add its hash here (the replay corpora run in that PR)."""
        sch = S.schema()
        # versions 1 to 3 hashed the constants and the guarded set only; version 4 (round 14) also hashes the finding enums, version 5 (round 20) the new `quorum` constant
        # (`S.constants_pin`), whose order decides severity; version 6 (S5) the two Stop constants `stop_reason_max_chars` and `ladder_notice_claims_max`; version 7 (CA-3) the author-hold ceiling `C8_author_hold_ceiling`; version 8 (CA-4) the chain-break fail-open bound `chain_break_failopen_max`; version 9 the citation cap `cite_cap`; version 10 adds `C9_rounds_lifetime`; version 11 adds `C10_handback_denies`; version 12 adds `T5_bg_hold_s`; version 13 adds `T_bind_s`, `T6_dispatcher_wall_s`, `T6_idle_s`; version 15 raises `in_hook_wait_s` 90 to 420; version 16 adds `claim-author-register-gate` and `audit-recursion-guard` to `hook_timeouts_s`; version 17 lowers in_hook_wait_s 420 to 240; the earlier hashes stay as history
        pinned = {1: "3ced5c97", 2: "c10ad403", 3: "5219baab", 4: "df03fba9", 5: "b1d9ba89", 6: "489a630d", 7: "5d7f3a23", 8: "128bbc61", 9: "27533d93", 10: "cbc20c9c", 11: "d77897bd", 12: "c4784272", 13: "bdebd72a", 14: "f4bb9920", 15: "49ae0487", 16: "9c2d5309", 17: "89664497"}
        self.assertEqual(S.constants_pin(), pinned[sch["constants_version"]])

    def test_one_vocabulary_of_unmatched_gap_and_fold_problem_names(self):
        sch = S.schema()
        # S1 writes the launch kinds and `launcher`; the S2 recorder writes `unmatched_s2_kinds`
        self.assertEqual(sch["unmatched_kinds"], ["launch_" + k for k in sch["launch_denied_kinds"]]
                         + ["launcher"] + sch["unmatched_s2_kinds"])
        self.assertEqual(sch["events"]["unmatched"], "claim-dispatch-gate:S1")
        self.assertIn("append_error", sch["hook_gap_kinds"])
        self.assertIn("combo_unproved", sch["hook_gap_kinds"])
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(os.path.dirname(os.path.dirname(here)), "_claim_fold.py"), encoding="utf-8") as f:
            src = f.read()
        written = set(re.findall(r'f"(\w+):seq', src)) | {"malformed_row", "unknown_version", "no_upcaster"}   # from `usable`
        self.assertEqual(written, set(sch["fold_problems"]))

    def test_one_vocabulary_of_ledger_problem_names(self):
        """`read_rows` names the ledger problems that become `hook_gap.problem` strings; the one list
        `ledger_problems` of the schema file holds them (each is written `<name>` or `<name>:<detail>`)."""
        with open(os.path.join(HOOKS_DIR, "_claim_ledger.py"), encoding="utf-8") as fh:
            src = fh.read()
        body = src.split("def read_rows", 1)[1].split("# ---- writing", 1)[0]
        written = set(re.findall(r'(?:problems\.append\(|return rows, \[)f?"(\w+)', body))
        self.assertEqual(written, set(S.schema()["ledger_problems"]))

    def test_every_event_of_the_built_slice_has_a_writer_in_built_code(self):
        """an event whose owner slice is the BUILT slice S0 is written by S0 code (the ledger library, the
        observer hook, or `kill-switch-notice.py`, which appends `audit_mode` through `L.transact`); a lazy row nobody
        writes belongs to the slice that ships its writer."""
        # HOOK-CHANGE-TRIAGE: failure was "Regex didn't match: '[\"\']audit_mode[\"\']' not found" in _claim_ledger.py and claim-write-observer.py; verdict: TEST-WRONG;
        # evidence: kill-switch-notice.py main() builds the `audit_mode` spec and appends it with L.transact, and the schema `events` table keeps it under `library:S0`;
        # action: the writer file list of this check gains kill-switch-notice.py.
        texts = []
        for name in ("_claim_ledger.py", "claim-write-observer.py", "kill-switch-notice.py"):
            with open(os.path.join(HOOKS_DIR, name), encoding="utf-8") as fh:
                texts.append(fh.read())
        code = "\n".join(texts)
        for kind, owner in S.schema()["events"].items():
            if owner.endswith(":S0"):
                self.assertRegex(code, r'["\']%s["\']' % kind, f"event {kind} is owned by S0 but no S0 code writes it")

    def test_no_source_names_a_plan_version(self):
        """A docstring that cites `plan v<n>` goes stale at the next plan revision (round 11, A5-5): cite sections only."""
        hooks = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        root = os.path.dirname(os.path.dirname(hooks))
        files = [os.path.join(hooks, n) for n in os.listdir(hooks) if n.startswith("_claim_") and n.endswith(".py")]
        files += [os.path.join(root, ".laiath", "scripts", "claim_funnel.py")]
        td = os.path.join(hooks, "tests", "claim_audit")
        files += [os.path.join(td, n) for n in os.listdir(td) if n.endswith(".py")]
        for fn in files:
            with open(fn, encoding="utf-8") as f:
                self.assertIsNone(re.search(r"plan v\d|claim_model\.py v\d", f.read()), fn)

    def test_every_deny_kind_has_one_cause_and_one_fix_sentence(self):
        """Plan section 5.2 (R9-C2-1, R10-C2-2): deny message line 2 is the cause and line 3 the fix, one sentence each,
        per kind, from the schema file; no kind is left to the implementer and no text spans lines or names a section."""
        sch = S.schema()
        kinds = (set(sch["reg_denied_kinds"]) | set(sch["launch_denied_kinds"]) | set(sch["other_deny_kinds"])
                 | set(sch["step_deny_kinds"]) | set(sch["pass_deny_kinds"]) | set(sch["guard_deny_kinds"]) | set(sch["handback_deny_kinds"])   # the handback kind is the seventh list; S4, S7 and S6: the step, pass-gate and guard kinds are the fourth, fifth and sixth list
                 | set(sch["deny_text_variants"]))                                                                  # F-18: a kind worded by cause (`supersedes`)
        self.assertEqual(set(sch["deny_text"]), kinds)
        for kind, pair in sch["deny_text"].items():
            self.assertEqual(len(pair), 2, kind)
            for sentence in pair:
                self.assertTrue(sentence.strip() and "\n" not in sentence and sentence.endswith("."), (kind, sentence))
                self.assertLessEqual(len(sentence), 240, (kind, sentence))
                self.assertNotRegex(sentence, r"section|plan|R\d\d", kind)

    def test_t2_is_shorter_than_t1_so_a_pending_claim_never_idles(self):
        # The model asserts it (PENDING is left by T2 first, R03): the fold branch for an idle PENDING claim is dead
        # exactly while this holds, so there is no never-audited rest cause.
        self.assertLess(S.const("T2_round_s") * 2, S.const("T1_idle_s"))

    def test_every_event_has_one_owner_slice(self):
        ev = S.schema()["events"]
        # HOOK-CHANGE-TRIAGE: failure was "55 != 54"; verdict: TEST-WRONG; evidence: claim_schema.json `events` gained `audit_mode` (library:S0) with the claim-audit mode switch, which this pin did not count;
        # action: expected count raised to 55.
        self.assertEqual(len(ev), 55)       # adds `dispatcher_bound`; adds `handback_denied`; S6 adds `guard_denied`; CA-3 adds `author_released_unverified`; adds `withdrawn`, `pass_pinned`, `handback_noted`; the mode switch adds `audit_mode`
        for kind, owner in ev.items():
            self.assertRegex(owner, r"^[a-z-]+:(S-1|S[0-7])$", kind)
        self.assertEqual(ev["child_launched"], "claim-write-observer:S0")

    def test_registered_observer_is_the_only_s0_hook(self):
        owners = {o.split(":")[0] for o in S.schema()["events"].values() if o.endswith(":S0")}
        self.assertEqual(owners, {"claim-write-observer", "library"})

    def test_enums_cover_findings_and_decisions(self):
        e = S.schema()["enums"]
        self.assertEqual(e["finding_scope"], ["wording", "premise", "core"])
        self.assertEqual(e["finding_impact"], ["none", "doc", "part", "irreversible"])
        self.assertEqual(e["decision_option"], ["fix-full", "fix-staged", "contain", "defer", "hold-step", "re-audit", "refute"])
        self.assertEqual(e["disposition_action"], ["corrected", "acknowledged", "refuted"])

    def test_c6_read_nowhere(self):
        sch = S.schema()
        self.assertIn("C6_exec_blocks_per_decision", sch["reserved_constants"])
        self.assertIn("C6_exec_blocks_per_decision", sch["constants"])
        r = subprocess.run(
            ["git", "grep", "-l", "C6_exec_blocks_per_decision", "--", ".",
             ":!.claude/hooks/claim_schema.json",
             ":!.claude/hooks/tests/claim_audit/test_claim_schema_and_text.py",
             ":!.laiath/tasks",
             ":!docs/harness/"],
            cwd=REPO, capture_output=True, text=True, timeout=30,
        )
        self.assertIn(r.returncode, (0, 1), r.stderr)
        self.assertEqual(r.stdout.strip(), "", r.stdout)

    def test_max_revisions_is_one_plus_c7(self):
        sch = S.schema()
        c = sch["constants"]
        self.assertEqual(c["max_revisions"], 1 + c["C7_amend_cap"])
        self.assertEqual(c["C9_rounds_lifetime"], 24)
        # HOOK-CHANGE-TRIAGE schema-constants: constants_version is 17 with C9_rounds_lifetime 24 and schema_version 2;
        # failure was "the constants_version pin was stale"; verdict: BOTH;
        # evidence: the constants version and the timeout map of the claim schema are pinned together; version 17 changes in_hook_wait_s 420 to 240.
        self.assertEqual(sch["constants_version"], 17)
        self.assertEqual(sch["schema_version"], 2)

    def test_the_author_wait_stays_below_the_prompt_cache_lifetime(self):
        """The in-stop wait is a latency choice: the platform prompt cache of an agent lives about 300 s, so a wait
        under that lifetime wakes the author on a warm cache when the round ends."""
        # HOOK-CHANGE-TRIAGE 2026-12-01 schema-constants: claim_schema.json in_hook_wait_s lowered 420 to 240;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: the platform prompt-cache lifetime of about 300 s is the source of the bound; action: test edited.
        c = S.schema()["constants"]
        self.assertLess(c["in_hook_wait_s"], 300)
        self.assertLess(c["in_hook_wait_s"], c["T4_author_wait_s"])
        self.assertEqual(c["in_hook_wait_s"] % c["poll_s"], 0)

    def test_v22_text_keys_present(self):
        sch = S.schema()
        f13c = sch["text"]["step_f13c"].format(slice="S4")
        f13c_h = sch["text"]["step_f13c_headless"].format(slice="S4")
        self.assertIn("ask the user for the kill switch", f13c)
        self.assertNotIn("claim_funnel.py flag", f13c)
        self.assertIn("claim_funnel.py flag S4 --minutes N --reason", f13c_h)
        self.assertNotIn("ask the user", f13c_h)
        self.assertLessEqual(len(f13c_h.encode("utf-8")), 400)
        self.assertEqual(set(sch["author_agents"]), {
            "red-team", "check", "kernel-design-impl", "plan", "debug",
            "kernel-perf-optimization", "profiling", "scope", "research",
        })
        self.assertNotIn("author_" + "no_agent", sch)
        for key in ("author-register", "author-handoff-next", "author-handed", "author-last-stop", "refuted"):
            val = sch["text"].get(key)
            self.assertTrue(val, key)
        self.assertEqual(
            sch["text"]["author-last-stop"],
            "this is your last held stop; a hook will mark your return to main NOT RELIABLE with the state of each claim; state the same in your report",
        )
        for key in ("author-handoff-next", "author-handed"):
            self.assertIn("{route}", sch["text"][key])
            self.assertIn("{ids}", sch["text"][key])
            self.assertIn("re-audit owner: main", sch["text"][key])
        for key in ("not_material", "amend_pending", "amend_decided", "closed", "lifetime_cap", "step_wait", "round_cap", "rev_exhausted"):
            self.assertIn(key, sch["deny_text"])
            if key in ("not_material", "amend_pending", "amend_decided", "lifetime_cap"):
                self.assertIn(key, sch["reg_denied_kinds"])
        self.assertIn("REFUTED", sch["deny_text"]["closed"][0])
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json round_cap cause says 'open audit rounds';
        # failure was "'open audit debt' not found in "a claim in the call would exceed the owner's cap"; verdict: TEST-WRONG;
        # evidence: claim_schema.json:round_cap; action: test edited.
        self.assertIn("open audit rounds", sch["deny_text"]["round_cap"][0])
        self.assertIn("withdraw", sch["deny_text"]["round_cap"][1])
        self.assertIn("refute", sch["deny_text"]["round_cap"][1])
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json rev_exhausted names no route (R5);
        # failure was "'R5' not found in 'the claim has used its 3 amendments and cannot be amended aga"; verdict: TEST-WRONG;
        # action: test edited.
        self.assertIn("re-audit owner: main", sch["deny_text"]["rev_exhausted"][0])
        self.assertIn("by-id dispatch prompt", sch["deny_text"]["step_wait"][1])
        self.assertIn("hold_until", sch["deny_text"]["step_wait"][1])
        self.assertIn("python3 .laiath/scripts/claim_funnel.py ids <task>", sch["deny_text"]["entry"][0])
        self.assertIn("CLAIMS-YAML:", sch["deny_text"]["entry"][1])
        self.assertIn("python3 .laiath/scripts/claim_funnel.py ids <task>", sch["deny_text"]["no_eligible"][1])
        self.assertIn("python3 .laiath/scripts/claim_funnel.py ids <task>", sch["deny_text"]["duplicate"][1])
        for k in ("registered", "unchanged", "amended", "superseded"):
            self.assertNotIn("id map", sch["deny_text"][k][1])
        self.assertIn("CLAIMS-YAML:", sch["deny_text"]["not_registered"][1])
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: the author round-open and round-idle texts no longer carry route R2 or the hand-off owner; the seconds placeholder stays.
        self.assertIn("{seconds}", sch["author_block_text"]["author-round-open"][0])
        self.assertNotIn("R2", " ".join(sch["author_block_text"]["author-round-open"] + sch["author_block_text"]["author-round-idle"]))
        self.assertNotIn("no Agent tool", " ".join(sch["author_block_text"]["author-no-claim"]))
        self.assertNotIn("main thread registers", " ".join(sch["author_block_text"]["author-no-claim"]))
        self.assertIn("claim_funnel.py ids <task>", sch["author_block_text"]["author-foreign-id"][1])
        self.assertNotIn("claims-id-" + "map.json", sch["author_block_text"]["author-foreign-id"][1])
        self.assertNotIn("no Agent tool", " ".join(sch["block_text"]["register"]))
        self.assertIn("CLAIMS-YAML:", sch["block_text"]["register"][1])
        self.assertIn("A refute record also needs a non-blank reason on its refute option and carries no contain or ref key.", sch["ladder_text"]["record_shape"][0])
        self.assertTrue(sch["ladder_text"]["containment_required"][0].startswith("contain, defer or refute on a blocking claim"))
        self.assertTrue(sch["handback_header"].startswith("[claim-result] agent <id>:"))
        self.assertIn("<agent>", sch["noclaim_release"])

    def test_claim_fields_optional_has_withdraw_not_succeeds(self):
        opt = S.schema()["claim_fields"]["optional"]
        self.assertIn("withdraw", opt)
        self.assertNotIn("succeeds", opt)
        sample = {"claim": "X holds", "label": "x", "claim_kind": "other", "criticality": "routine",
                  "irreversible_downstream": False, "downstream_agent": "none", "evidence": ["cmd:pytest -q"],
                  "succeeds": "c1"}
        self.assertTrue(any("unknown field succeeds" in p for p in S.validate_claim(sample)))

    def test_handback_markers_equal_render_defaults(self):
        import _claim_render as R
        self.assertEqual(S.schema()["handback_markers"], R.HANDBACK_MARKERS)

    def test_event_data_covers_new_row_kinds(self):
        sch = S.schema()
        ed = sch["event_data"]
        ev = sch["events"]
        for kind in ("withdrawn", "pass_pinned", "handback_noted"):
            self.assertIn(kind, ed)
            self.assertIn(kind, ev)
        self.assertIn("task", ed["declared"])
        self.assertEqual(set(ed["withdrawn"]), {"reason"})
        self.assertEqual(set(ed["handback_noted"]), {"owner", "state"})


class TestCallerScope(unittest.TestCase):
    def test_r60_caller_scoped_enforcement(self):
        self.assertTrue(S.combo_proved("main", "Skill"))                    # probe 6; CA-1 (G1) adds `main:Agent` and `main:Bash`; `subagent:Agent` proved for direct author registration
        self.assertTrue(S.combo_proved("main", "Agent"))
        self.assertTrue(S.combo_proved("subagent", "Agent"))
        self.assertFalse(S.combo_proved("subagent", "Agent", {"_CLAIM_TEST_UNPROVE": "subagent:Agent"}))
        for caller, tool in (("main", "Task"), ("subagent", "Skill")):
            self.assertFalse(S.combo_proved(caller, tool), (caller, tool))
        self.assertEqual(S.schema()["deny_delivery_proved"], ["main:Skill", "main:Agent", "main:Bash", "main:Write", "main:Edit", "main:MultiEdit", "main:NotebookEdit", "subagent:Agent", "subagent:Bash", "subagent:Write", "subagent:Edit", "subagent:MultiEdit", "subagent:NotebookEdit"])


class TestGeneratedText(unittest.TestCase):
    def test_no_drift_between_schema_and_agent_prompts(self):
        r = subprocess.run([sys.executable, GEN, "--check"], capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_blocks_present_in_both_prompts(self):
        for rel, names in ((".claude/agents/claim-reviewer.md", {"header-format", "verdict-values", "finding-format"}),
                           (".claude/agents/claim-audit-dispatcher.md", {"header-format", "quorum-rule", "batch-rule", "launch-denies", "author-register"})):
            with open(os.path.join(REPO, rel), encoding="utf-8") as fh:
                got = set(re.findall(r"<!-- claim-schema:begin ([a-z-]+) -->", fh.read()))
            self.assertEqual(got, names, rel)

    def test_author_return_text_states_hold_ceiling(self):
        """L11b: the `author-return` text names the author-hold ceiling `C8_author_hold_ceiling`, not the retired
        3-block count `C1_author_blocks`; the schema, the resolved text and every generated agent block carry it."""
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as fh:
            raw_last = json.load(fh)["text"]["author-return"][-1]
        self.assertIn("{const:C8_author_hold_ceiling}", raw_last)
        self.assertNotIn("C1_author_blocks", raw_last)
        last = S.schema()["text"]["author-return"][-1]
        ceiling = S.const("C8_author_hold_ceiling")
        self.assertIn(f"for at most {ceiling} stop attempts of yours", last)
        self.assertNotRegex(last, r"at most " + str(S.const("C1_author_blocks")) + r" times")
        self.assertIn("goes to the main thread", last)
        for name in S.schema()["author_agents"]:
            with open(os.path.join(REPO, ".claude", "agents", name + ".md"), encoding="utf-8") as fh:
                text = fh.read()
            self.assertIn(last, text, name)
            self.assertNotIn("not closed by your dispositions, at most", text, name)

    def test_header_format_is_the_exact_hook_match_shape(self):
        with open(os.path.join(REPO, ".claude/agents/claim-reviewer.md"), encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("claim_ids: <id1>,<id2>,...\nround: <1|2>\n\n--- claim <id1> revision <n> ---\nclaim:", text)

    def test_a_drifted_block_is_detected(self):
        sys.path.insert(0, os.path.join(REPO, ".laiath", "scripts"))
        import gen_claim_text as G
        text = "<!-- claim-schema:begin verdict-values -->\nSTALE\n<!-- claim-schema:end verdict-values -->"
        new, missing = G.process(text, S.schema()["text"])
        self.assertNotEqual(new, text)
        self.assertEqual(missing, [])
        self.assertEqual(G.process(new, S.schema()["text"])[0], new)         # generation is a fixed point
        _, missing = G.process("<!-- claim-schema:begin nope -->\nx\n<!-- claim-schema:end nope -->", S.schema()["text"])
        self.assertEqual(missing, ["nope"])

    def test_reviewer_and_dispatcher_prompts_do_not_write_state(self):
        for rel in (".claude/agents/claim-reviewer.md", ".claude/agents/claim-audit-dispatcher.md"):
            with open(os.path.join(REPO, rel), encoding="utf-8") as fh:
                text = fh.read()
            head = text.split("---", 2)[1]
            self.assertNotRegex(head, r"tools:.*\b(Write|Edit)\b", rel)
            self.assertNotIn(".claim-audit-state", text)
            self.assertNotIn(".claim-verdicts", text)


class TestRound13EntryStorageAndText(unittest.TestCase):
    """Round 13, classes K2 (supersedes shape), K4 (numbers of generated sentences), K7 (entry and storage)."""

    def good(self, **kw):
        c = {"claim": "X holds", "label": "x", "claim_kind": "other", "criticality": "routine",
             "irreversible_downstream": False, "downstream_agent": "none", "evidence": ["cmd:pytest -q"]}
        c.update(kw)
        return c

    def test_k2_supersedes_must_be_a_non_blank_string(self):
        for bad in (["c1"], 5, {"a": 1}, " ", "", None, True):
            problems = S.validate_claim(self.good(supersedes=bad, reason_pass_wrong="r"))
            self.assertTrue(problems, bad)
            self.assertEqual({S.problem_kind(p) for p in problems}, {"entry"}, (bad, problems))
        self.assertEqual(S.validate_claim(self.good(supersedes="c1", reason_pass_wrong="r")), [])

    def test_k7_an_absent_label_is_kind_label_like_a_blank_one(self):
        miss = self.good()
        del miss["label"]
        problems = S.validate_claim(miss)
        self.assertEqual([S.problem_kind(p) for p in problems], ["label"], problems)
        self.assertEqual([S.problem_kind(p) for p in S.validate_claim(self.good(label=" "))], ["label"])
        two = dict(miss)
        del two["claim"]
        self.assertEqual({S.problem_kind(p) for p in S.validate_claim(two)} - {"label"}, {"entry"})

    def test_k7_batch_labels_are_compared_after_the_storage_normalisation(self):
        a, b = self.good(label="a  b", claim="X"), self.good(label="a b", claim="Y")
        self.assertEqual(S.entry_to_data(a, "declared")["label"], S.entry_to_data(b, "declared")["label"])
        self.assertEqual([S.problem_kind(p) for p in S.batch_problems([a, b])], ["label"])
        self.assertEqual(S.batch_problems([a, self.good(label="a c", claim="Y")]), [])

    def test_k7_entry_to_data_always_emits_the_evidence_hash(self):
        """An amendment that replaces path evidence with `cmd:` items carries an EMPTY map (the key is present), so the fold
        replaces the old hashes whole instead of keeping them for paths no longer in the evidence."""
        for kind in ("declared", "amended"):
            e = self.good(amendment={"reason": "r"})
            self.assertEqual(S.entry_to_data(e, kind)["evidence_hash"], {}, kind)
            self.assertEqual(S.entry_to_data(e, kind, {})["evidence_hash"], {}, kind)
            self.assertEqual(S.entry_to_data(e, kind, {"a.py": "h"})["evidence_hash"], {"a.py": "h"}, kind)

    def test_k7_every_row_an_observer_hook_writes_has_an_event_data_entry(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("claim_write_observer", os.path.join(HOOKS_DIR, "claim-write-observer.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ed = S.schema()["event_data"]
        seen = {}
        for payload in ({"tool_name": "Agent", "tool_input": {"subagent_type": "x"}, "tool_use_id": "toolu_1"},      # the rows carry the tool-use id when the payload has one
                        {"tool_name": "Task", "tool_input": {}},
                        {"tool_name": "Bash", "tool_input": {"command": "cat .laiath/.claim-ledger/x"}, "tool_use_id": "toolu_2"},
                        {"tool_name": "Write", "tool_input": {"file_path": ".laiath/.claim-gates-off"}, "tool_use_id": "toolu_3"}):
            kind, data = mod.classify(payload)
            seen.setdefault(kind, set()).update(data)
        self.assertEqual(set(seen), {"child_launched", "agent_write_attempt"})
        for kind, keys in seen.items():
            self.assertIn(kind, ed, kind)
            self.assertEqual(set(ed[kind]), keys, kind)

    def _variant(self, **const):
        import tempfile
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as fh:
            sch = json.load(fh)
        sch["constants"].update(const)
        td = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, td, True)
        path = os.path.join(td, "claim_schema.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(sch, fh)
        return S.schema(path)

    def test_k4_generated_sentences_take_their_numbers_from_the_constants(self):
        """The deny sentences and the quorum rule are generated from the schema: a changed constant changes the sentence
        (round 13: they used to carry literal copies that no test tied to the constants)."""
        base = S.schema()
        c = base["constants"]
        flat = lambda sch: " ".join(" ".join(v) for v in sch["deny_text"].values()) + " " + " ".join(sch["text"]["quorum-rule"]) + " " + " ".join(sch["text"]["batch-rule"])
        want = [str(c[k]) for k in ("batch_cap", "seat_cap", "C7_amend_cap", "supplement_text_max_chars",
                                    "supplement_item_max_chars", "evidence_max_items")]
        text = flat(base)
        for w in want:
            self.assertIn(w, text, w)
        bumped = self._variant(batch_cap=7, seat_cap=9, C7_amend_cap=11, C4_rounds_per_owner=15,
                               C9_rounds_lifetime=31, T1_idle_s=2100, T3_hold_step_s=2400,
                               supplement_text_max_chars=1301, supplement_item_max_chars=411, evidence_max_items=13)
        self.assertIn("batch cap of 7", bumped["deny_text"]["batch"][0])
        self.assertIn("between 1 and 7 entries", bumped["deny_text"]["batch"][1])
        self.assertIn("used its 11 amendments", bumped["deny_text"]["rev_exhausted"][0])
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json round_cap cause says 'open audit rounds'; the cap number still comes from C4_rounds_per_owner;
        # failure was "'cap of 15 open audit debt' not found in "a claim in the call would exceed the o"; verdict: TEST-WRONG;
        # evidence: claim_schema.json:round_cap; action: test edited.
        self.assertIn("cap of 15 open audit rounds", bumped["deny_text"]["round_cap"][0])
        self.assertIn("lifetime cap of 31 charged rounds", bumped["deny_text"]["lifetime_cap"][0])
        self.assertIn("2400s", bumped["deny_text"]["step_wait"][1])
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json step_wait fix keeps one hold bound (T3_hold_step_s); the second bound sentence is gone;
        # failure was "'2100s' not found in 'for a REGISTERED blocker send the by-id dispatch prompt be"; verdict: TEST-WRONG;
        # evidence: SID-009 M2; the 2400s pin on the line above is kept; action: test edited.
        # HOOK-CHANGE-TRIAGE 2026-12-24: claim_schema.json seat_cap deny names the adaptive allowance; the cap number is still seat_cap;
        # failure was "'has 9 vote launches' not found"; verdict: TEST-WRONG; evidence: claim_schema.json:seat_cap; action: test edited.
        self.assertIn("at most 9)", bumped["deny_text"]["seat_cap"][0])
        self.assertIn("claim at most 1301 characters", bumped["deny_text"]["entry"][1])
        self.assertIn("reason 411", bumped["deny_text"]["entry"][1])
        self.assertIn("at most 13 evidence items", bumped["deny_text"]["entry"][1])
        # HOOK-CHANGE-TRIAGE 2026-12-24: quorum-rule round-complete sentence names the seats the gate allowed; verdict: TEST-WRONG;
        # evidence: claim_schema.json:quorum-rule; action: test edited.
        self.assertIn("up to 9) have answered", bumped["text"]["quorum-rule"][1])
        self.assertIn("(9 fresh seats", bumped["text"]["quorum-rule"][3])    # [2] is the count-as-recorded sentence (CA-3 G23)
        self.assertIn("between 1 and 7 objects", bumped["text"]["batch-rule"][0])             # R19-B-3: generated, not a literal
        self.assertIn("More than 7 objects", bumped["text"]["batch-rule"][1])
        reg_text = "\n".join(bumped["text"]["author-register"])
        self.assertIn("`batch_cap` (7)", reg_text)
        self.assertIn("`C9_rounds_lifetime` = 31", reg_text)
        self.assertNotIn("${", flat(base))
        self.assertNotRegex(flat(base), r"\{const:")

    def test_k4_the_schema_file_holds_no_literal_copy_of_a_constant_in_its_sentences(self):
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as fh:
            raw = json.load(fh)
        sentences = [x for v in raw["deny_text"].values() for x in v] + raw["text"]["quorum-rule"] + raw["text"]["batch-rule"]
        for sentence in sentences:
            self.assertNotRegex(re.sub(r"\{const:\w+\}|between 1 and|[Rr]ound [12]|step 1 of 2|\bpython3\b|\bR[1-8]\b", "", sentence), r"\d", sentence)
        for sentence in sentences:
            for name in re.findall(r"\{const:(\w+)\}", sentence):
                self.assertIn(name, raw["constants"], name)

    def test_k4_numbers_in_the_agent_prompt_prose_outside_the_generated_blocks_match_the_constants(self):
        """The prompts state the seat count in prose outside the generated blocks: each stated number is `seat_cap`."""
        seats = str(S.const("seat_cap"))
        found = 0
        for rel in (".claude/agents/claim-reviewer.md", ".claude/agents/claim-audit-dispatcher.md"):
            with open(os.path.join(REPO, rel), encoding="utf-8") as fh:
                text = fh.read()
            for m in re.finditer(r"(?:\((\d+) seats per round|exactly (\d+) seats|(\d+) fresh seats)", text):
                found += 1
                self.assertEqual(next(g for g in m.groups() if g), seats, (rel, m.group(0)))
        # HOOK-CHANGE-TRIAGE 2026-12-24 adaptive-seats: the prompts now name `seat_cap` instead of a literal 3 (two seats first, up to the cap), so fewer numeric mentions remain;
        # failure was "found 1, need >= 3"; verdict: TEST-WRONG; evidence: claim-reviewer.md:9 and claim-audit-dispatcher.md:254 state `seat_cap`; action: test edited.
        self.assertGreaterEqual(found, 1)
        for rel in (".claude/agents/claim-reviewer.md", ".claude/agents/claim-audit-dispatcher.md"):
            with open(os.path.join(REPO, rel), encoding="utf-8") as fh:
                self.assertIn("`seat_cap`", fh.read(), rel)

    def test_k4_an_unknown_placeholder_is_refused_at_load(self):
        import tempfile
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as fh:
            sch = json.load(fh)
        sch["deny_text"]["batch"][0] = "cap {const:no_such_constant}."
        td = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, td, True)
        path = os.path.join(td, "s.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(sch, fh)
        with self.assertRaises(KeyError):
            S.schema(path)

    def test_k4_the_reviewer_block_cap_is_a_schema_constant_under_the_constants_version(self):
        import _claim_render as R
        self.assertEqual(R.BLOCK_CAP, S.const("reviewer_block_max_chars"))
        with open(os.path.join(HOOKS_DIR, "_claim_render.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotRegex(src, r"BLOCK_CAP\s*=\s*\d")
        self.assertIn("reviewer_block_max_chars", S.schema()["constants"])


    def test_u73_deny_text_constants_exist(self):
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as fh:
            sch = json.load(fh)                   # the raw file: `S.schema()` resolves the placeholders, so it never shows one
        consts = sch["constants"]
        seen = 0
        for kind, val in sch["deny_text"].items():
            for sent in ([val] if isinstance(val, str) else val):
                for name in re.findall(r"\{const:(\w+)\}", sent):
                    seen += 1
                    self.assertIn(name, consts, f"deny_text.{kind} names missing constant {name}")
        self.assertGreaterEqual(seen, 1)
        self.assertIsInstance(consts["C10_handback_denies"], int)
        self.assertGreaterEqual(consts["C10_handback_denies"], 1)


class TestRound14SchemaAndShapes(unittest.TestCase):
    """Round 14: M2 (present ext_ref), M3 (labels), M4 (`call` and hook_gap `what`), M5 (deny text coverage), M7 (pin)."""

    def good(self, **kw):
        c = {"claim": "X holds", "label": "x", "claim_kind": "other", "criticality": "routine",
             "irreversible_downstream": False, "downstream_agent": "none", "evidence": ["cmd:pytest -q"]}
        c.update(kw)
        return c

    def test_m2_a_present_ext_ref_that_is_not_a_well_formed_string_is_refused(self):
        for bad in ("", " ", None, 0, 5, False, [], ["a:b"], {}):         # not a non-blank string: a field fault, kind entry
            for extra in ({}, {"reason_pass_wrong": "r"}):
                kinds = {S.problem_kind(p) for p in S.validate_claim(self.good(ext_ref=bad, **extra))}
                self.assertIn("entry", kinds, (bad, extra))
                self.assertNotIn("ext_ref", kinds, (bad, extra))
        for bad in ("nocolon", "a:b:c", "a b:c"):                           # a string of the wrong form: kind ext_ref
            kinds = {S.problem_kind(p) for p in S.validate_claim(self.good(ext_ref=bad, reason_pass_wrong="r"))}
            self.assertEqual(kinds, {"ext_ref"}, bad)
        self.assertEqual(S.validate_claim(self.good(ext_ref="s2:c1", reason_pass_wrong="r")), [])
        for bad in ("", None, 0, [], False):                       # a present, falsy `reason_pass_wrong` with no target: refused
            self.assertTrue(S.validate_claim(self.good(reason_pass_wrong=bad)), bad)
        self.assertIn("ext_ref", {S.problem_kind(p) for p in S.validate_claim(
            self.good(ext_ref="s2:c1", reason_pass_wrong="r"), session="s2")})

    def test_m3_a_label_with_a_newline_is_collapsed_to_one_line_not_refused(self):
        self.assertEqual(S.validate_claim(self.good(label="a\nb")), [])
        self.assertEqual(S.entry_to_data(self.good(label="  a\n\tb  "), "declared")["label"], "a b")
        self.assertEqual([S.problem_kind(p) for p in S.batch_problems([self.good(label="a\nb"), self.good(label="a b", claim="Y")])],
                         ["label"])
        self.assertEqual([S.problem_kind(p) for p in S.validate_claim(self.good(label="\n \t"))], ["label"])    # blank stays refused

    def test_m4_every_refusal_and_launch_row_carries_the_call_and_only_those(self):
        ed = S.schema()["event_data"]
        carries = {k for k, v in ed.items() if "call" in v}
        self.assertEqual(carries, {"reviewer_launched", "unmatched", "reg_denied", "launch_denied", "lineage_cap", "bypass"})   # bypass: one row per call (DEF-R3A-9)

    def test_m4_hook_gap_kinds_name_their_data_fields(self):
        sch = S.schema()
        need = sch["hook_gap_fields"]
        self.assertEqual(set(need), set(sch["hook_gap_kinds"]))
        for kind, fields in need.items():
            self.assertTrue(fields and set(fields) <= set(sch["event_data"]["hook_gap"]), (kind, fields))
        for kind in ("field_unreadable", "ext_ref_unreadable", "header_without_dispatch"):
            self.assertIn("what", need[kind], kind)
        self.assertIn("what", sch["event_data"]["hook_gap"])
        self.assertEqual(need["combo_unproved"], ["combo"])
        self.assertEqual(need["append_error"], ["attempted", "error"])

    def test_m5_every_deny_the_gate_can_send_has_a_cause_and_a_fix_sentence(self):
        sch = S.schema()
        other = sch["other_deny_kinds"]
        self.assertEqual(other, ["registered", "amended", "superseded", "unchanged", "lineage_cap", "chain_break_denied"])   # CA-4 (G32) adds `chain_break_denied`; R17-C-1: `unchanged` is a
        self.assertIn("not_registered", sch["reg_denied_kinds"])                  # no-op reply; `not_registered` writes a counted row
        self.assertFalse(set(other) & (set(sch["reg_denied_kinds"]) | set(sch["launch_denied_kinds"])))
        self.assertEqual(set(sch["deny_text"]),
                         set(sch["reg_denied_kinds"]) | set(sch["launch_denied_kinds"]) | set(sch["step_deny_kinds"]) | set(sch["pass_deny_kinds"]) | set(sch["guard_deny_kinds"]) | set(sch["handback_deny_kinds"]) | set(other)
                         | set(sch["deny_text_variants"]))
        for kind in other:
            self.assertEqual(len(sch["deny_text"][kind]), 2, kind)
        self.assertIn(str(S.const("C5_lineage_cap")), sch["deny_text"]["lineage_cap"][0])

    def test_m7_the_constants_pin_covers_the_finding_enums_and_their_order(self):
        self.assertTrue(hasattr(S, "constants_pin"), "the pin has one definition in _claim_schema")
        base = S.constants_pin()
        for key in ("finding_scope", "finding_impact", "finding_cost"):
            sch = json.loads(json.dumps(S.schema()))
            sch["enums"][key] = list(reversed(sch["enums"][key]))
            self.assertNotEqual(S.constants_pin(sch), base, key)
        sch = json.loads(json.dumps(S.schema()))
        sch["constants"]["batch_cap"] += 1
        self.assertNotEqual(S.constants_pin(sch), base)
        sch = json.loads(json.dumps(S.schema()))
        sch["guarded_downstream_set"] = sch["guarded_downstream_set"][:1]
        self.assertNotEqual(S.constants_pin(sch), base)
        self.assertEqual(S.constants_pin(), base)


class TestSchemaVersion2(unittest.TestCase):
    """Slice S2 bumps `schema_version` 1 to 2 once, with an identity upcaster ( option C): a version 1 ledger means the
    same after the bump, and a reader that predates it skips a version 2 row as `unknown_version`."""

    ROWS = [{"seq": 1, "at": 0, "kind": "declared", "claim_id": "c1", "owner": "s:a",
             "data": {"text": "X holds", "evidence": ["cmd:t"], "claim_kind": "other", "label": "l1"}},
            {"seq": 2, "at": 1, "kind": "dispatched", "claim_id": "c1", "owner": "s:a", "data": {"round": 1}},
            {"seq": 3, "at": 2, "kind": "verdict", "claim_id": "c1", "owner": "s:a",
             "data": {"round": 1, "revision": 1, "seat": "r1", "verdict": "CONFIRM", "prompt_ok": True}},
            {"seq": 4, "at": 3, "kind": "verdict", "claim_id": "c1", "owner": "s:a",
             "data": {"round": 1, "revision": 1, "seat": "r2", "verdict": "CONFIRM", "prompt_ok": True}}]

    def _fold(self, version):
        import _claim_fold as F
        f = F.fold([dict(r, v=version) for r in self.ROWS], 10)
        c = f.claims.get("c1")
        return (None if c is None else (c.state, c.cause, c.round, c.quorate, sorted(c.seats.items()))), f.problems

    def test_schema_v2_identity_upcaster(self):
        self.assertEqual(S.schema()["schema_version"], 2)
        self.assertIn(1, S.UPCASTERS)
        row = {"v": 1, "seq": 1, "kind": "verdict", "data": {"verdict": "CONFIRM", "x": [1, {"y": 2}]}}
        out, problem = S.upcast(dict(row))
        self.assertEqual((problem, out["v"], out["data"], out["kind"]), (None, 2, row["data"], "verdict"))
        v1, p1 = self._fold(1)
        v2, p2 = self._fold(2)
        self.assertEqual((v1, p1), (v2, p2))
        self.assertEqual(v1[:2], ("PASS", "quorum"))

    def test_a_reader_that_predates_the_bump_skips_version_2_rows(self):
        sch = S.schema()
        saved_version, saved_up = sch["schema_version"], dict(S.UPCASTERS)
        try:
            sch["schema_version"] = 1
            S.UPCASTERS.clear()
            state, problems = self._fold(2)
            self.assertIsNone(state)                                       # nothing of a version 2 ledger is read
            self.assertTrue(problems and all(p.startswith("unknown_version:") for p in problems), problems)
            self.assertEqual(self._fold(1)[1], [])                       # its own version still folds
        finally:
            sch["schema_version"] = saved_version
            S.UPCASTERS.clear()
            S.UPCASTERS.update(saved_up)
        self.assertEqual(S.schema()["schema_version"], 2)

    def test_every_s2_event_kind_has_an_event_data_entry_or_a_reason(self):
        sch = S.schema()
        own = {k for k, who in sch["events"].items() if who.endswith(":S2")}
        self.assertEqual(own, {"verdict", "round_complete", "closed_quorum", "late_quorum", "orphaned", "no_seat", "reconciled"})
        for kind in own:
            self.assertIn(kind, sch["event_data"], kind)
        self.assertIn("model", sch["event_data"]["verdict"])
        self.assertEqual(sch["events"]["unmatched"], "claim-dispatch-gate:S1")      # S2 writes its kinds under S1's owner entry
        self.assertEqual(sch["unmatched_s2_kinds"], ["revision", "unknown_id"])
        self.assertEqual(sch["events"]["hook_gap"], "library:S0")


class TestDeliveryProofKeys(unittest.TestCase):
    """K1 and K2: every proof list grows only after a canary case (`docs/harness/claim-update-canary.md`)."""

    def test_update_keys_split(self):
        reg = {"CLAIM_GATE_PROVE_REG_UPDATE": "main:Skill"}
        self.assertFalse(S.updated_input_proved("main", "Agent", reg))
        self.assertTrue(S.registration_update_proved("main", "Skill", reg))
        self.assertTrue(S.registration_update_proved("main", "Agent", {}))
        self.assertTrue(S.registration_update_proved("subagent", "Agent", {}))
        self.assertFalse(S.registration_update_proved("main", "Agent", {"_CLAIM_TEST_UNPROVE_REG_UPDATE": "main:Agent"}))
        self.assertFalse(S.registration_update_proved("main", "Skill", {"CLAIM_GATE_PROVE_UPDATE": "main:Skill"}))
        self.assertEqual((S.schema()["registration_update_proved"], S.schema()["updated_input_proved"]),
                         (["main:Agent", "subagent:Agent"], []))

    def test_subagent_agent_proved_with_dict_only_test_unprove(self):
        self.assertTrue(S.combo_proved("subagent", "Agent", {}))
        self.assertFalse(S.combo_proved("subagent", "Agent", {"_CLAIM_TEST_UNPROVE": "subagent:Agent"}))
        self.assertIn("subagent:Agent", S.schema()["deny_delivery_proved"])

    def test_blocks_dir_is_inside_the_ledger_directory(self):
        self.assertEqual(S.blocks_dir_rel("s 1/x"), ".laiath/.claim-ledger/blocks/s_1_x")

    def test_canary_runbook_names_both_cases(self):
        with open(os.path.join(REPO, "docs", "harness", "claim-update-canary.md"), encoding="utf-8") as fh:
            text = fh.read()
        for want in ("CLAIM_GATE_PROVE_REG_UPDATE=main:Agent", "registration_update_proved", "CLAIM_GATE_PROVE=subagent:Agent",
                     "deny_delivery_proved", "never in `.claude/settings.json`"):
            self.assertIn(want, text)

    def test_r6_5_author_round_idle_names_the_prompt_the_reply_gives(self):
        """the author-round-idle fix sentence describes the registration reply's prompt as the registered and amended texts do."""
        fix = S.schema()["author_block_text"]["author-round-idle"][1]
        self.assertIn("CLAIM-BLOCKS line", fix)
        self.assertNotIn("hook-built claim blocks)", fix)
        self.assertNotIn("next to your cl" + "aims.yaml", fix)

    def test_r6_6_pass_denied_names_both_citation_forms(self):
        """the pass_denied text names the header and the brief's `## Claims` and drops the one-remedy sentence."""
        head, fix = S.schema()["deny_text"]["pass_denied"]
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json pass_denied: the cause is one verdict; both citation forms moved to the fix line;
        # failure was "'## Claims' not found in 'the dispatch targets a guarded agent type and cites no"; verdict: TEST-WRONG;
        # evidence: RC18, claim_schema.json:pass_denied (header and `## Claims` both kept in the fix); action: test edited.
        self.assertIn("## Claims", fix)
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json pass_denied fix carries the cap number substituted from the constant, not the constant's name;
        # failure was "'cite_cap' not found in "register the claim with downstream_agent set to this ty"; verdict: TEST-WRONG;
        # evidence: claim_schema.json:pass_denied ({const:cite_cap}); action: test edited.
        self.assertIn(str(S.const("cite_cap")) + " ids", fix)
        self.assertNotIn("no other change allows this dispatch", fix)

    def test_r6_4_canary_case_3_matches_the_owner_of_updated_input_proved(self):
        """case 3 runs with `CLAIM_GATE_PROVE_UPDATE` for the combination it tests (main dispatches), proves BOTH guarded types as the
        owner text of `_claim_schema` requires, and adds only that combination; the variable table lists case 3."""
        with open(os.path.join(REPO, "docs", "harness", "claim-update-canary.md"), encoding="utf-8") as fh:
            text = fh.read()
        case3 = text.split("## Case 3", 1)[1].split("## Case 4", 1)[0]
        self.assertIn("CLAIM_GATE_PROVE_UPDATE=main:Agent", case3)
        self.assertIn("`kernel-implement`", case3)
        self.assertIn("`kernel-design-impl`", case3)
        self.assertIn('add `"main:Agent"` to `updated_input_proved`', case3)
        self.assertNotIn("subagent:Agent", case3)
        self.assertIn("| 3 |", text)
        self.assertIn("`CLAIM_GATE_PROVE_UPDATE=main:Agent` | `updated_input_proved` |", text)


class TestRoundRefusalTexts(unittest.TestCase):
    """round and prompt_mismatch deny texts and the dispatcher card state PENDING, no re-dispatch, no replacement seat."""

    def _dispatcher_card(self):
        with open(os.path.join(REPO, ".claude", "agents", "claim-audit-dispatcher.md"), encoding="utf-8") as fh:
            return fh.read()

    def test_round_text_says_do_not_dispatch_again(self):
        cause, fix = S.schema()["deny_text"]["round"]
        self.assertIn("no open round", cause)
        self.assertNotIn("dispatches it again", fix)
        self.assertIn("do not dispatch it again", fix)
        self.assertIn("launch no replacement seat", fix)
        self.assertIn("PENDING", fix)
        self.assertIn("NOT_AUDITED", fix)
        self.assertIn("refusal kind round", fix)

    def test_round_text_is_lint_clean(self):
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as fh:
            raw = json.load(fh)
        for kind in ("round", "prompt_mismatch"):
            pair = raw["deny_text"][kind]
            self.assertEqual(len(pair), 2, kind)
            for sentence in pair:
                self.assertTrue(sentence.strip() and "\n" not in sentence and sentence.endswith("."), (kind, sentence))
                self.assertLessEqual(len(sentence), 240, (kind, sentence))
                self.assertNotRegex(sentence, r"section|plan|R\d\d", (kind, sentence))
                self.assertNotRegex(
                    re.sub(r"\{const:\w+\}|between 1 and|[Rr]ound [12]|step 1 of 2|\bpython3\b|\bR[1-8]\b", "", sentence),
                    r"\d",
                    (kind, sentence),
                )

    def test_prompt_mismatch_text_says_send_exactly(self):
        _, fix = S.schema()["deny_text"]["prompt_mismatch"]
        self.assertIn("exact prompt below, unchanged", fix)
        self.assertIn("never correct a finding or a claim text", fix)

    def test_dispatcher_card_no_replacement_seat(self):
        text = self._dispatcher_card()
        denies = text.split("<!-- claim-schema:begin launch-denies -->", 1)[1].split(
            "<!-- claim-schema:end launch-denies -->", 1
        )[0]
        self.assertIn("do not dispatch it again", denies)
        self.assertIn("launch no replacement seat", denies)
        self.assertIn("PENDING", denies)
        self.assertIn("NOT_AUDITED", denies)
        self.assertIn("never correct a finding or a claim text", denies)
        step4 = text.split("## Step 4", 1)[1].split("## Step 5", 1)[0]
        self.assertIn("do not retry", step4)
        self.assertIn("NOT_AUDITED", step4)
        self.assertNotIn("replacement seat", step4)

    def test_card_has_no_dispatches_it_again(self):
        self.assertNotIn("dispatches it again", self._dispatcher_card())


if __name__ == "__main__":
    unittest.main(verbosity=2)
