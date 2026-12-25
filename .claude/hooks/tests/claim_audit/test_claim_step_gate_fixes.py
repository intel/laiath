#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
 step-gate fixes: per-batch `claims/*.yaml` and `claims/plan-*.yaml` readers via `_claim_register.task_claim_files`,
F-10 null list (DEFERRED, REFUTED with `refute_ref`, CORRECTED(corrected), CORRECTED(withdrawn) across files),
REFUTED hold release, `step_wait` by-id prompt and `hold_until`, filter-source deny suffixes (incl. taskless claims),
and stale-evidence pin (`pass_pinned`) on first allowed cited bound dispatch.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_step_gate_fixes.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_step_gate_fixes.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_step as SG  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402

T0 = 10_000.0
NOW = T0 + 100
MAIN = "s1:main"
OWNER = "s1:a1"
PROVE = {"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent"}


class StepFixesBase(unittest.TestCase):
    """Test-less harness base with temp repo helpers."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="step-gate-fixes-")
        os.makedirs(os.path.join(self.root, ".laiath", "tasks"), exist_ok=True)
        self.addCleanup(shutil.rmtree, self.root, True)

    def write(self, rel, content):
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    def yaml_file(self, task, filename, *texts):
        if not texts:
            body = "claims: []\n"
        else:
            body = "claims:\n" + "".join(
                f'  - claim: "{t}"\n    downstream_agent: "implement"\n' for t in texts
            )
        self.write(os.path.join(".laiath", "tasks", task, "claims", filename), body)

    def brief(self, task, name, body):
        self.write(os.path.join(".laiath", "tasks", task, "wp", name), body)
        return f"tasks/{task}/wp/{name}"

    def set_current_task(self, task_rel):
        self.write(os.path.join(".laiath", ".current-task"), task_rel + "\n")

    def call(self, led, prompt="do work", typ="implement", agent_id=None, now=NOW, fold=None):
        payload = {
            "session_id": "s1",
            "cwd": self.root,
            "tool_name": "Agent",
            "tool_use_id": "tu1",
            "tool_input": {"subagent_type": typ, "prompt": prompt},
        }
        if agent_id is not None:
            payload["agent_id"] = agent_id
        else:
            payload["agent_type"] = "main"
        f = fold if fold is not None else F.fold(led.rows, now)
        return SG.step_decision(payload, led.rows, f, now, ks=(False, "", []), env=PROVE, root=self.root)


class TestTaskSetsAndReaders(StepFixesBase):
    def test_null_reads_every_named_task(self):
        b1 = self.brief("t1", "01.md", "# WP1\n## Claims\nc1\n")
        b2 = self.brief("t2", "02.md", "# WP2\n## Claims\nc1\n")
        self.yaml_file("t1", "plan-a.yaml", "claim of task one")
        self.yaml_file("t2", "plan-b.yaml", "claim of task two")
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="claim of task one")
        res, _ = self.call(led, prompt=f"Execute {b1} and {b2}")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_null_claims"), res)
        self.assertIn("claim of task two", res["text"])

        led.passed("c2", T0 + 10, OWNER, downstream="implement", text="claim of task two")
        res, _ = self.call(led, prompt=f"Execute {b1} and {b2}")
        self.assertEqual(res["decision"], "allow", res)

        # Second named task with only a non-plan file -> null-denied for missing plan file
        self.brief("t3", "03.md", "# WP3\n## Claims\nc1\n")
        self.yaml_file("t3", "check-only.yaml", "check claim")
        res, _ = self.call(led, prompt=f"Execute {b1} and tasks/t3/wp/03.md")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_null_claims"), res)
        self.assertIn("claims/plan-*.yaml", res["text"])

    def test_stage_child_reads_parent_claims(self):
        self.yaml_file("parent1", "plan-p.yaml", "parent plan claim")
        self.write(os.path.join(".laiath", "tasks", "child", "task.json"), '{"parent": "parent1"}')
        self.set_current_task("tasks/child")

        # Row 1: child with no claims/ dir reads parent's plan files and ownership set
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="parent plan claim")
        led.passed("c9", T0 + 10, OWNER, downstream="implement", text="unrelated claim")
        self.assertEqual(self.call(led, prompt="claim_ids: c1\nwork")[0]["decision"], "allow")
        res_other, _ = self.call(led, prompt="claim_ids: c9\nwork")
        self.assertEqual((res_other["decision"], res_other.get("kind")), ("deny", "step_null_claims"))
        self.assertIn("not listed in this task's claim files (claims/*.yaml)", res_other["text"])

        # Row 2: child with only red-team and check files reads parent's plan files AND keeps own files in ownership set
        self.yaml_file("child", "red-team-1.yaml", "child red-team claim")
        self.yaml_file("child", "check-1.yaml", "child check claim")
        led2 = Led()
        led2.passed("c1", T0, OWNER, downstream="implement", text="parent plan claim")
        led2.passed("c2", T0 + 10, OWNER, downstream="implement", text="child check claim")
        self.assertEqual(self.call(led2, prompt="claim_ids: c2\nwork")[0]["decision"], "allow")
        # Child's red-team blocking claim holds implement even when parent's plan claim is PASS
        led2.fail("c3", 2, T0 + 20, OWNER, critical=True, downstream="implement", text="child red-team claim")
        res_blk, _ = self.call(led2, prompt="claim_ids: c2\nwork")
        self.assertEqual((res_blk["decision"], res_blk.get("kind")), ("deny", "step_hold"))

        # Row 3: child with its own plan file -> no fallback to parent
        self.yaml_file("child2", "plan-c.yaml", "child own plan claim")
        self.write(os.path.join(".laiath", "tasks", "child2", "task.json"), '{"parent": "parent1"}')
        self.set_current_task("tasks/child2")
        led3 = Led()
        led3.passed("c1", T0, OWNER, downstream="implement", text="parent plan claim")
        led3.passed("c4", T0 + 10, OWNER, downstream="implement", text="child own plan claim")
        self.assertEqual(self.call(led3, prompt="claim_ids: c4\nwork")[0]["decision"], "allow")
        res_no_fb, _ = self.call(led3, prompt="claim_ids: c1\nwork")
        self.assertEqual((res_no_fb["decision"], res_no_fb.get("kind")), ("deny", "step_null_claims"))
        self.assertIn("not listed in this task's claim files (claims/*.yaml)", res_no_fb["text"])

    def test_cited_pass_from_check_file_allows(self):
        b = self.brief("t1", "01.md", "# WP1\n## Claims\nc2\n")
        self.yaml_file("t1", "plan-a.yaml", "plan claim")
        self.yaml_file("t1", "check-a.yaml", "check verified claim", "unregistered check text")
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="plan claim")
        led.passed("c2", T0 + 10, OWNER, downstream="implement", text="check verified claim")
        res, _ = self.call(led, prompt=f"Execute {b}")
        self.assertEqual(res["decision"], "allow", res)

    def test_kernel_dispatch_without_plan_file_allows_cited_pass(self):
        b = self.brief("t1", "01.md", "# WP1\n## Claims\nc1\n")
        self.yaml_file("t1", "debug-1.yaml", "kernel root cause claim")
        led = Led()
        led.passed("c1", T0, OWNER, downstream="kernel-design-impl", text="kernel root cause claim")
        led.passed("c2", T0 + 10, OWNER, downstream="kernel-implement", text="kernel root cause claim")
        for typ, cid in (("kernel-design-impl", "c1"), ("kernel-implement", "c2")):
            with self.subTest(typ=typ):
                res, _ = self.call(led, prompt=f"claim_ids: {cid}\nExecute tasks/t1/wp/01.md", typ=typ)
                self.assertEqual(res["decision"], "allow", res)
        # Same task for implement -> null-denied naming claims/plan-*.yaml and migration command
        res_impl, _ = self.call(led, prompt=f"Execute {b}", typ="implement")
        self.assertEqual((res_impl["decision"], res_impl.get("kind")), ("deny", "step_null_claims"), res_impl)
        self.assertIn("claims/plan-*.yaml", res_impl["text"])
        self.assertIn("claim_files_migrate.py", res_impl["text"])


class TestNullListAndEndStates(StepFixesBase):
    def test_deferred_text_satisfies_null_list(self):
        b = self.brief("t1", "01.md", "# WP1\n## Claims\nc1\n")
        led_base = Led()
        led_base.passed("c1", T0, OWNER, downstream="implement", text="standing ticket")

        # DEFERRED satisfies null list
        self.yaml_file("t1", "plan-1.yaml", "deferred text", "standing ticket")
        led = Led()
        led.rows = list(led_base.rows)
        led.fail("c2", 2, T0 + 10, OWNER, downstream="implement", text="deferred text")
        led.add("decision", "c2", T0 + 20, MAIN, chosen="defer", winner="defer", accepted_risk=False,
                forced=False, containment="contained", revisit="later", downstream_type=None, options=[], rec_hash="a" * 16)
        self.assertEqual(self.call(led, prompt=f"Execute {b}")[0]["decision"], "allow")

        # Round 3 B3-1: CORRECTED(withdrawn) text dropped -> allowed; all texts withdrawn -> empty-file null deny
        self.yaml_file("t1", "plan-1.yaml", "withdrawn text", "standing ticket")
        led = Led()
        led.rows = list(led_base.rows)
        led.registered("c_wd", T0 + 10, OWNER, downstream="implement", text="withdrawn text")
        led.add("withdrawn", "c_wd", T0 + 15, OWNER, reason="no longer needed")
        self.assertEqual(self.call(led, prompt=f"Execute {b}")[0]["decision"], "allow")

        self.yaml_file("t1", "plan-1.yaml", "withdrawn text")
        res_all_wd, _ = self.call(led, prompt=f"Execute {b}")
        self.assertEqual((res_all_wd["decision"], res_all_wd.get("kind")), ("deny", "step_null_claims"))
        self.assertIn("holds no claim", res_all_wd["text"])

        # Round 4 B4-3: two plan files, one all-withdrawn and the other holding a PASS -> allowed; both withdrawn -> step_null_claims
        self.yaml_file("t1", "plan-1.yaml", "withdrawn text")
        self.yaml_file("t1", "plan-2.yaml", "standing ticket")
        self.assertEqual(self.call(led, prompt=f"Execute {b}")[0]["decision"], "allow")

        self.yaml_file("t1", "plan-2.yaml", "withdrawn two")
        led.registered("c_wd2", T0 + 20, OWNER, downstream="implement", text="withdrawn two")
        led.add("withdrawn", "c_wd2", T0 + 25, OWNER, reason="dropped too")
        res_both_wd, _ = self.call(led, prompt=f"Execute {b}")
        self.assertEqual((res_both_wd["decision"], res_both_wd.get("kind")), ("deny", "step_null_claims"))
        self.assertIn("holds no claim", res_both_wd["text"])

        # Round 5 B5-8: adding a new plan text clears all-withdrawn deny -> ordinary null-list gap to_dispatch, then PASS -> allow
        self.yaml_file("t1", "plan-3.yaml", "fresh plan claim", "standing ticket")
        res_new, _ = self.call(led, prompt=f"Execute {b}")
        self.assertEqual((res_new["decision"], res_new.get("kind")), ("deny", "step_null_claims"))
        self.assertIn("No audited claim for: fresh plan claim", res_new["text"])
        led.passed("c_new", T0 + 30, OWNER, downstream="implement", text="fresh plan claim")
        self.assertEqual(self.call(led, prompt=f"Execute {b}")[0]["decision"], "allow")

        # Two named tasks, one all-withdrawn -> step_null_claims naming that task, then new plan PASS -> allow
        b2 = self.brief("t2", "02.md", "# WP2\n## Claims\nc1\n")
        self.yaml_file("t2", "plan-a.yaml", "t2 withdrawn")
        led.registered("c_t2_wd", T0 + 40, OWNER, downstream="implement", text="t2 withdrawn")
        led.add("withdrawn", "c_t2_wd", T0 + 45, OWNER, reason="obsolete")
        res_2t, _ = self.call(led, prompt=f"Execute {b} and {b2}")
        self.assertEqual((res_2t["decision"], res_2t.get("kind")), ("deny", "step_null_claims"))
        self.assertIn("tasks/t2 holds no claim", res_2t["text"])
        self.yaml_file("t2", "plan-b.yaml", "t2 new claim")
        led.passed("c_t2_new", T0 + 50, OWNER, downstream="implement", text="t2 new claim")
        self.assertEqual(self.call(led, prompt=f"Execute {b} and {b2}")[0]["decision"], "allow")

        # Round 6 B6-4 (amended by ): withdraw-only plan file beside a PASS plan file allows; alone it denies naming that file
        self.yaml_file("t1", "plan-1.yaml", "standing ticket")
        self.yaml_file("t1", "plan-2.yaml", "standing ticket")
        self.yaml_file("t1", "plan-3.yaml", "standing ticket")
        self.write(
            os.path.join(".laiath", "tasks", "t1", "claims", "plan-wd-only.yaml"),
            'claims:\n  - claim_id: c_wd\n    label: wd-1\n    withdraw:\n      reason: "done"\n',
        )
        # beside plan files that hold a PASS claim, a withdraw-only plan file no longer denies the dispatch
        self.assertEqual(self.call(led, prompt=f"Execute {b}")[0]["decision"], "allow")
        # a withdraw-only file ALONE is still no claim -> deny naming that file
        for nm in ("plan-1.yaml", "plan-2.yaml", "plan-3.yaml"):
            os.remove(os.path.join(self.root, ".laiath", "tasks", "t1", "claims", nm))
        res_wd_only, _ = self.call(led, prompt=f"Execute {b}")
        self.assertEqual((res_wd_only["decision"], res_wd_only.get("kind")), ("deny", "step_null_claims"))
        self.assertIn("plan-wd-only.yaml holds no claim", res_wd_only["text"])
        os.remove(os.path.join(self.root, ".laiath", "tasks", "t1", "claims", "plan-wd-only.yaml"))

        # Plan file holding both a claim entry and its withdraw entry -> no per-file deny; across-files rule decides
        self.write(
            os.path.join(".laiath", "tasks", "t1", "claims", "plan-1.yaml"),
            'claims:\n  - claim: "withdrawn text"\n    downstream_agent: "implement"\n'
            '  - claim_id: c_wd\n    label: wd-1\n    withdraw:\n      reason: "done"\n',
        )
        self.yaml_file("t1", "plan-2.yaml", "standing ticket")
        self.yaml_file("t1", "plan-3.yaml", "standing ticket")
        self.assertEqual(self.call(led, prompt=f"Execute {b}")[0]["decision"], "allow")

        # Round 4 B4-2: CORRECTED(corrected) -> satisfied; CORRECTED(superseded) with non-PASS successor -> waits; superseded PASS -> satisfied by PASS successor
        self.yaml_file("t1", "plan-2.yaml", "standing ticket")
        self.yaml_file("t1", "plan-3.yaml", "standing ticket")
        self.yaml_file("t1", "plan-1.yaml", "grade2 corrected claim", "standing ticket")
        led_corr = Led()
        led_corr.rows = list(led_base.rows)
        led_corr.fail("c_g2", 2, T0 + 10, OWNER, critical=False, downstream="implement", text="grade2 corrected claim")
        led_corr.add("closed_disposition", "c_g2", T0 + 20, OWNER,
                     dispositions=[{"claim_id": "c_g2", "finding_id": "f1.1.1", "action": "corrected", "ref": "src/a.py"}], state="done")
        self.assertEqual(self.call(led_corr, prompt=f"Execute {b}")[0]["decision"], "allow")

        self.yaml_file("t1", "plan-1.yaml", "superseded claim", "standing ticket")
        led_sup = Led()
        led_sup.rows = list(led_base.rows)
        led_sup.fail("c_old", 2, T0 + 10, OWNER, critical=False, downstream="implement", text="superseded claim")
        led_sup.add("handed_to_main", "c_old", T0 + 15, MAIN, cause="main-stop", claims=["c_old"])
        led_sup.add("decision", "c_old", T0 + 20, MAIN, chosen="fix-full", winner="fix-full",
                    accepted_risk=False, forced=False, containment="", revisit="", downstream_type=None, options=[], rec_hash="b" * 16)
        led_sup.pending("c_succ", T0 + 25, MAIN, downstream="implement", text="fix text", succeeds="c_old")
        res_wait_sup, _ = self.call(led_sup, prompt=f"Execute {b}")
        self.assertEqual((res_wait_sup["decision"], res_wait_sup.get("kind")), ("deny", "step_null_claims"))
        self.assertIn("c_old (CORRECTED)", res_wait_sup["text"])

        # Superseded PASS text is satisfied by its PASS successor via predecessor walk
        self.yaml_file("t1", "plan-1.yaml", "old pass text", "standing ticket")
        led_sp = Led()
        led_sp.rows = list(led_base.rows)
        led_sp.passed("c_p1", T0 + 10, OWNER, downstream="implement", text="old pass text")
        led_sp.passed("c_p2", T0 + 20, OWNER, downstream="implement", text="new pass text",
                      supersedes="c_p1", reason="updated")
        self.assertEqual(self.call(led_sp, prompt=f"Execute {b}")[0]["decision"], "allow")

    def test_refuted_with_ref_satisfies_null_list(self):
        b = self.brief("t1", "01.md", "# WP1\n## Claims\nc1\n")
        self.yaml_file("t1", "plan-1.yaml", "standing ticket", "refuted claim text")
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="standing ticket")
        led.fail("c2", 2, T0 + 10, OWNER, downstream="implement", text="refuted claim text")
        f = F.fold(led.rows, NOW)
        f.claims["c2"].state = "REFUTED"
        f.claims["c2"].refute_ref = 0                                   # falsy integer index 0 must still satisfy
        self.assertEqual(self.call(led, prompt=f"Execute {b}", fold=f)[0]["decision"], "allow")

        # Without refute_ref -> must wait, not satisfy
        f.claims["c2"].refute_ref = None
        res_no_ref, _ = self.call(led, prompt=f"Execute {b}", fold=f)
        self.assertEqual((res_no_ref["decision"], res_no_ref.get("kind")), ("deny", "step_null_claims"))
        self.assertIn("c2 (REFUTED)", res_no_ref["text"])

    def test_null_list_refuted_by_ledger_row(self):
        b = self.brief("t1", "01.md", "# WP1\n## Claims\nc1\n")
        self.yaml_file("t1", "plan-1.yaml", "standing ticket", "main refuted claim", "author refuted claim")
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="standing ticket")
        # Non-blocking FAIL claim refuted by main decision row
        led.fail("c2", 2, T0 + 10, OWNER, critical=False, downstream="implement", text="main refuted claim")
        led.add("decision", "c2", T0 + 20, MAIN, chosen="refute", winner="refute",
                accepted_risk=False, forced=False, containment="", revisit="", downstream_type=None,
                options=[{"option": "refute", "risk": "LOW", "income": "FULL", "cost": "S",
                          "reversible": True, "reason": "false premise"}],
                rec_hash="c" * 16)
        # Non-blocking FAIL claim refuted by author closed_disposition row
        led.fail("c3", 2, T0 + 30, OWNER, critical=False, downstream="implement", text="author refuted claim")
        led.add("closed_disposition", "c3", T0 + 40, OWNER,
                dispositions=[{"claim_id": "c3", "finding_id": "f1.1.1", "action": "refuted"}], state="done")
        f = F.fold(led.rows, NOW)
        self.assertEqual(f.claims["c2"].state, "REFUTED")
        self.assertEqual(f.claims["c3"].state, "REFUTED")
        self.assertEqual(self.call(led, prompt=f"Execute {b}", fold=f)[0]["decision"], "allow")

    def test_refuted_releases_hold_like_closed(self):
        self.assertIn("REFUTED", F.CLOSED)
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="standing ticket")
        led.fail("c2", 3, T0 + 10, OWNER, critical=True, downstream="implement", text="blocking claim")
        led.add("hold_opened_step", "c2", T0 + 15, MAIN, type="implement", source="deny")
        # Release the step hold via T3? No, irrev=False releases, OR C3, OR close to REFUTED via decision after T3/rev_exhausted
        led.add("handed_to_main", "c2", T0 + 20, MAIN, cause="main-stop", claims=["c2"])
        led.add("decision", "c2", T0 + S.const("T3_hold_step_s") + 25, MAIN, chosen="refute", winner="refute",
                accepted_risk=False, forced=False, containment="contained", revisit="next release", downstream_type=None,
                options=[{"option": "refute", "risk": "LOW", "income": "FULL", "cost": "S",
                          "reversible": True, "reason": "premise refuted"}],
                rec_hash="d" * 16)
        now = T0 + S.const("T3_hold_step_s") + 30
        f = F.fold(led.rows, now)
        self.assertEqual(f.claims["c2"].state, "REFUTED")
        self.assertEqual(SG.step_blockers(f, "implement"), [])
        self.assertEqual(self.call(led, prompt="claim_ids: c1\nwork", now=now, fold=f)[0]["decision"], "allow")


class TestStepWaitAndFilterSource(StepFixesBase):
    def test_step_wait_prints_prompt_and_hold_until(self):
        # REGISTERED blocker: main and subagent share step_wait, print by-id dispatch prompt and hold_until
        led_reg = Led()
        led_reg.registered("c1", T0, OWNER, critical=True, downstream="implement")
        want_hu = SG._utc(NOW + S.const("T3_hold_step_s"))
        for caller in (None, "a1"):
            res, _ = self.call(led_reg, prompt="do work", agent_id=caller)
            self.assertEqual((res["decision"], res["kind"]), ("deny", "step_wait"))
            self.assertIn('[{"claim_id": "c1"}]', res["text"])
            self.assertIn("CLAIM-BLOCKS:", res["text"])
            self.assertIn(want_hu, res["text"])

        # PENDING blocker: prints "a round is running; it ends by <T2 time>" and hold_until
        led_pend = Led()
        led_pend.pending("c2", T0, OWNER, critical=True, downstream="implement")
        want_t2 = SG._utc(T0 + 1 + S.const("T2_round_s"))
        for caller in (None, "a1"):
            res, _ = self.call(led_pend, prompt="do work", agent_id=caller)
            self.assertEqual((res["decision"], res["kind"]), ("deny", "step_wait"))
            self.assertIn(f"a round is running; it ends by {want_t2}", res["text"])
            self.assertIn(want_hu, res["text"])

    def test_deny_names_filter_source(self):
        # 1. no claim file -> filter: none (no claim file): every claim of this session
        led_none = Led()
        res_none, _ = self.call(led_none, prompt="do work")
        self.assertIn("filter: none (no claim file): every claim of this session", res_none["text"])

        # 2. prompt names task -> filter: claims/*.yaml of <task>
        self.yaml_file("t_named", "plan-a.yaml", "plan claim")
        led_named = Led()
        led_named.passed("c1", T0, OWNER, downstream="implement", text="plan claim")
        res_named, _ = self.call(led_named, prompt="Execute tasks/t_named/wp/01.md")
        self.assertIn("filter: claims/*.yaml of tasks/t_named", res_named["text"])

        # 3. session pointer -> filter: <task> (session task pointer)
        self.yaml_file("t_cur", "plan-a.yaml", "own claim")
        self.set_current_task("tasks/t_cur")
        led_cur = Led()
        led_cur.fail("c2", 3, T0, OWNER, critical=True, downstream="implement", text="own claim")
        res_cur, _ = self.call(led_cur, prompt="claim_ids: c1\nwork")
        # HOOK-CHANGE-TRIAGE 2026-12-21: filter text names the session task pointer, not .current-task; failure was the old filter string no longer emitted; verdict: BOTH; evidence: .claude/hooks/_claim_step.py:412; action: assertion text updated with the commit.
        self.assertIn("filter: tasks/t_cur (session task pointer)", res_cur["text"])

        # 4. parent of child -> filter: <parent> (parent of <child>)
        self.yaml_file("par", "plan-p.yaml", "parent claim")
        self.write(os.path.join(".laiath", "tasks", "ch", "task.json"), '{"parent": "par"}')
        self.set_current_task("tasks/ch")
        led_par = Led()
        led_par.fail("c3", 3, T0, OWNER, critical=True, downstream="implement", text="parent claim")
        res_par, _ = self.call(led_par, prompt="claim_ids: c1\nwork")
        self.assertIn("filter: tasks/par (parent of tasks/ch)", res_par["text"])

        # 5. taskless claim (declared task == "") holds implement even when ownership set lacks its text; no-task-key row does not
        self.set_current_task("tasks/t_cur")
        led_tl = Led()
        led_tl.passed("c1", T0, OWNER, downstream="implement", text="own claim")
        led_tl.fail("c_nokey", 3, T0 + 5, OWNER, critical=True, downstream="implement", text="other task without key")
        res_nokey, _ = self.call(led_tl, prompt="claim_ids: c1\nwork")
        self.assertEqual(res_nokey["decision"], "allow", res_nokey)

        led_tl.fail("c_taskless", 3, T0 + 10, OWNER, critical=True, downstream="implement", text="session taskless claim", task="")
        res_tl, _ = self.call(led_tl, prompt="claim_ids: c1\nwork")
        self.assertEqual((res_tl["decision"], res_tl.get("kind")), ("deny", "step_hold"))
        self.assertIn("(taskless session claim: names no task)", res_tl["text"])
        # HOOK-CHANGE-TRIAGE 2026-12-21: filter text names the session task pointer, not .current-task; failure was the old filter string no longer emitted; verdict: BOTH; evidence: .claude/hooks/_claim_step.py:412; action: assertion text updated with the commit.
        self.assertIn("filter: tasks/t_cur (session task pointer)", res_tl["text"])


class TestStaleEvidenceAndPin(StepFixesBase):
    def _seed_with_file(self):
        self.write("src/a.py", "CAP = 4\n")
        eh = S.evidence_hashes(["src/a.py"], self.root)
        self.yaml_file("t1", "plan-a.yaml", "file backed claim")
        self.set_current_task("tasks/t1")
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="file backed claim",
                   evidence=["src/a.py"], evidence_hash=eh)
        return led

    def test_drift_before_pin_removes_standing(self):
        led = self._seed_with_file()
        self.write("src/a.py", "CAP = 8\n")
        res, _ = self.call(led, prompt="claim_ids: c1\nExecute tasks/t1/")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_null_claims"), res)
        self.assertIn("src/a.py", res["text"])

    def test_drift_after_pin_reported_only(self):
        led = self._seed_with_file()
        res1, specs1 = self.call(led, prompt="claim_ids: c1\nExecute tasks/t1/")
        self.assertEqual(res1["decision"], "allow", res1)
        self.assertEqual([(s[0], s[1]) for s in specs1], [("pass_pinned", "c1")])

        led.add("pass_pinned", "c1", NOW, MAIN)
        self.write("src/a.py", "CAP = 16\n")
        res2, specs2 = self.call(led, prompt="claim_ids: c1\nExecute tasks/t1/", now=NOW + 10)
        self.assertEqual(res2["decision"], "allow", res2)
        self.assertEqual(specs2, [])
        self.assertIn("src/a.py", " ".join(res2.get("notes") or ()))

    def test_pin_only_cited_bound_ids(self):
        self.write("src/a.py", "A = 1\n")
        self.write("src/b.py", "B = 2\n")
        self.write("src/c.py", "C = 3\n")
        eh_a = S.evidence_hashes(["src/a.py"], self.root)
        eh_b = S.evidence_hashes(["src/b.py"], self.root)
        eh_c = S.evidence_hashes(["src/c.py"], self.root)
        self.yaml_file("t1", "plan-a.yaml", "cited impl claim", "uncited impl claim")
        self.yaml_file("t1", "check-a.yaml", "cited check claim")
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="cited impl claim", evidence=["src/a.py"], evidence_hash=eh_a)
        led.passed("c2", T0 + 10, OWNER, downstream="implement", text="uncited impl claim", evidence=["src/b.py"], evidence_hash=eh_b)
        led.passed("c3", T0 + 20, OWNER, downstream="check", text="cited check claim", evidence=["src/c.py"], evidence_hash=eh_c)

        res, specs = self.call(led, prompt="claim_ids: c1, c3\nExecute tasks/t1/")
        self.assertEqual(res["decision"], "allow", res)
        self.assertEqual([(s[0], s[1]) for s in specs], [("pass_pinned", "c1")])

        # Re-dispatching once c1 is pinned writes no second pass_pinned row
        led.add("pass_pinned", "c1", NOW, MAIN)
        res2, specs2 = self.call(led, prompt="claim_ids: c1, c3\nExecute tasks/t1/", now=NOW + 10)
        self.assertEqual(res2["decision"], "allow", res2)
        self.assertEqual(specs2, [])


class TestCitationReasons(StepFixesBase):
    """A cited id that gives no standing is named with its reason, and so is a header that was not counted."""

    def _base(self):
        self.yaml_file("t1", "plan-a.yaml", "claim one")
        self.set_current_task("tasks/t1")
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="claim one")
        led.passed("c2", T0 + 10, OWNER, downstream="plan", text="claim two")
        led.registered("c3", T0 + 20, OWNER, downstream="implement", text="claim three")
        return led

    def test_header_not_first_line_is_named(self):
        led = self._base()
        res, _ = self.call(led, prompt="WP-BRIEF: x\nSUBTASK: t1\nclaim_ids: c1\nwork")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_null_claims"), res)
        flat = " ".join(res["text"].replace("DETAIL:", " ").split())
        self.assertIn("a `claim_ids:` line at prompt line 3 is not the first non-blank line, so it cites nothing", flat)
        self.assertIn("(its ids: c1 (", flat)
        self.assertIn("move it to line 1 (a claim_ids: header is line 1 of the dispatch prompt)", flat)   # same wording as the injected rule

    def test_header_reason_wrong_downstream(self):
        res, _ = self.call(self._base(), prompt="claim_ids: c2\nwork")
        self.assertEqual(res.get("kind"), "step_null_claims", res)
        self.assertIn("c2 (PASS is for plan)", res["text"])

    def test_header_reason_not_pass(self):
        res, _ = self.call(self._base(), prompt="claim_ids: c3\nwork")
        self.assertEqual(res.get("kind"), "step_null_claims", res)
        self.assertIn("c3 (state REGISTERED, not PASS)", res["text"])

    def test_header_reason_unknown(self):
        res, _ = self.call(self._base(), prompt="claim_ids: c99\nwork")
        self.assertEqual(res.get("kind"), "step_null_claims", res)
        self.assertIn("c99 (unknown to this session)", res["text"])

    def test_header_reason_superseded(self):
        led = self._base()
        led.passed("c4", T0 + 30, OWNER, downstream="implement", text="claim one", supersedes="c1", reason="x")
        fold = F.fold(led.rows, NOW)
        self.assertIsNotNone(fold.claims["c1"].pass_superseded_by, "fixture must supersede c1")
        res, _ = self.call(led, prompt="claim_ids: c1\nwork", fold=fold)
        self.assertEqual(res.get("kind"), "step_null_claims", res)
        self.assertIn("c1 (PASS superseded by c4)", res["text"])

    def test_header_ignored_in_covers_wp_task_is_named(self):
        self.write(os.path.join(".laiath", "tasks", "t1", "claims", "plan-a.yaml"),
                   'claims:\n  - claim: "bound claim"\n    downstream_agent: "implement"\n    covers_wp: "WP9"\n')
        self.set_current_task("tasks/t1")
        b = self.brief("t1", "WP1.md", "# WP1\n## Claims\nc1\n")
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="bound claim", covers_wp="WP9")
        res, _ = self.call(led, prompt=f"claim_ids: c1\nExecute {b}")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_null_claims"), res)
        self.assertIn("the `claim_ids:` header is not counted in a task whose claims carry covers_wp", res["text"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
