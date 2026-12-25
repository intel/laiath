#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`covers_wp` step-gate enforcement and `_claim_cite` WP key helpers.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_covers_gate.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_covers_gate.py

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
import _claim_cite as C  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_step as SG  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402

T0 = 10_000.0
NOW = T0 + 100
MAIN = "s1:main"
OWNER = "s1:plan"


class CoversGateBase(unittest.TestCase):
    """Test-less harness base with temp repo and ledger helpers."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="covers-gate-")
        os.makedirs(os.path.join(self.root, ".laiath", "tasks"), exist_ok=True)
        self.env = {
            "CLAIM_GATE_PROVE": "main:Agent,subagent:Agent",
            "CLAIM_AUDIT_SEAL_KEY_FILE": os.path.join(self.root, ".seal", "key"),
        }
        self.addCleanup(shutil.rmtree, self.root, True)

    def write(self, rel, content):
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    def yaml_file(self, task, filename, *items):
        """Write a claim YAML file; each item is `(text, downstream_agent)` or `(text, downstream_agent, covers_wp)`."""
        lines = ["claims:\n"]
        for item in items:
            if len(item) == 2:
                text, ds = item
                cov = None
            else:
                text, ds, cov = item
            lines.append(f'  - claim: "{text}"\n')
            lines.append(f'    downstream_agent: "{ds}"\n')
            if cov is not None:
                lines.append(f'    covers_wp: "{cov}"\n')
        self.write(os.path.join(".laiath", "tasks", task, "claims", filename), "".join(lines))

    def brief(self, task, rel_under_task, body):
        self.write(os.path.join(".laiath", "tasks", task, rel_under_task), body)
        return f"tasks/{task}/{rel_under_task}"

    def set_current_task(self, task_rel):
        self.write(os.path.join(".laiath", ".current-task"), task_rel + "\n")

    def call(self, led, prompt="do work", typ="implement", agent_id=None, now=NOW, fold=None, ks=None):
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
        return SG.step_decision(
            payload,
            led.rows,
            f,
            now,
            ks=ks if ks is not None else (False, "", []),
            env=self.env,
            root=self.root,
        )


class TestClaimCoversGate(CoversGateBase):
    def test_covers_gate_unbound_task_unchanged(self):
        b = self.brief("t1", "wp/WP-ANY.md", "# WP-ANY\n## Claims\nc1\n")
        self.yaml_file("t1", "plan-a.yaml", ("plan claim without covers", "implement"))
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="plan claim without covers")

        # Both header and brief work as before in an unbound task.
        self.assertEqual(self.call(led, prompt=f"claim_ids: c1\nExecute tasks/t1/")[0]["decision"], "allow")
        self.assertEqual(self.call(led, prompt=f"Execute {b}")[0]["decision"], "allow")

    def test_covers_gate_header_denied_when_bound(self):
        # Monotone: even a non-PASS claim with covers_wp in claims/main-*.yaml binds the task.
        self.set_current_task("tasks/t1")
        self.yaml_file("t1", "plan-a.yaml", ("standing unbound plan", "implement"))
        self.yaml_file("t1", "main-fix.yaml", ("bound registered claim", "implement", "WP1"))
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="standing unbound plan")
        led.registered("c2", T0 + 5, MAIN, downstream="implement", text="bound registered claim", covers_wp="WP1")

        res, _ = self.call(led, prompt="claim_ids: c1\nwork")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_null_claims"), res)
        self.assertIn(
            "dispatch to implement: the claim_ids line is not accepted in a task whose claims carry covers_wp; name the wp/ or fix/ brief",
            res["text"],
        )

        # Malformed header without a positive brief is also denied with the bound-header message.
        res_bad, _ = self.call(led, prompt="claim_ids: bad syntax\nwork")
        self.assertEqual((res_bad["decision"], res_bad.get("kind")), ("deny", "step_null_claims"), res_bad)
        self.assertIn("the claim_ids line is not accepted", res_bad["text"])

        # When a positive brief IS named alongside a header (even citing a wrong id), the header is ignored.
        self.yaml_file("t1", "main-fix2.yaml", ("bound passing claim", "implement", "WP1"))
        led.passed("c3", T0 + 10, MAIN, downstream="implement", text="bound passing claim", covers_wp="WP1")
        b = self.brief("t1", "wp/WP1.md", "# WP1\n## Claims\nc3\n")
        res_both, _ = self.call(led, prompt=f"claim_ids: c999\nExecute {b}")
        self.assertEqual(res_both["decision"], "allow", res_both)

    def test_covers_gate_brief_stem_match(self):
        b_hold = self.brief("t1", "wp/WP-HOLD.md", "# WP-HOLD\n## Claims\nc1\n")
        b_other = self.brief("t1", "wp/WP-OTHER.md", "# WP-OTHER\n## Claims\nc1\n")
        b_both = self.brief("t1", "wp/WP-OTHER2.md", "# WP-OTHER2\n## Claims\nc1\nc2\n")
        b_mixed_bad = self.brief("t1", "wp/WP-HOLD2.md", "# WP-HOLD2\n## Claims\nc1\nc3\n")
        self.yaml_file(
            "t1",
            "plan-a.yaml",
            ("covers hold", "implement", "WP-HOLD"),
            ("covers other", "implement", "WP-OTHER,WP-OTHER2"),
            ("failing claim", "implement", "WP-HOLD2"),
        )
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="covers hold", covers_wp="WP-HOLD")
        led.passed("c2", T0 + 10, OWNER, downstream="implement", text="covers other", covers_wp="WP-OTHER,WP-OTHER2")
        led.fail("c3", 2, T0 + 20, OWNER, critical=False, downstream="implement", text="failing claim", covers_wp="WP-HOLD2")
        led.add("closed_disposition", "c3", T0 + 25, OWNER,
                dispositions=[{"claim_id": "c3", "finding_id": "f1", "action": "refuted"}], state="done")

        # Matching brief stem allows.
        self.assertEqual(self.call(led, prompt=f"Execute {b_hold}")[0]["decision"], "allow")

        # Mismatched brief stem denies with WP keys and id covers_wp info.
        res_miss, _ = self.call(led, prompt=f"Execute {b_other}")
        self.assertEqual((res_miss["decision"], res_miss.get("kind")), ("deny", "step_null_claims"), res_miss)
        self.assertIn(f"brief '{b_other}' (WP keys WP-OTHER) has no standing id whose covers_wp matches; its ids: c1 (covers_wp WP-HOLD)", res_miss["text"])

        # Multi-brief prompt: if one positive brief is uncovered, dispatch is denied naming that brief.
        res_multi, _ = self.call(led, prompt=f"Execute {b_hold} and {b_other}")
        self.assertEqual((res_multi["decision"], res_multi.get("kind")), ("deny", "step_null_claims"), res_multi)
        self.assertIn(b_other, res_multi["text"])

        # Brief listing two standing ids where one matches -> allows.
        self.assertEqual(self.call(led, prompt=f"Execute {b_both}")[0]["decision"], "allow")

        # Existing "every listed id standing" rule still denies when any listed id is not standing.
        res_bad, _ = self.call(led, prompt=f"Execute {b_mixed_bad}")
        self.assertEqual((res_bad["decision"], res_bad.get("kind")), ("deny", "step_null_claims"), res_bad)
        self.assertIn("c3", res_bad["text"])

    def test_covers_gate_fix_brief_parent_wp_and_wildcard(self):
        # Unit checks on brief_wp_keys & covers helpers.
        self.assertEqual(
            C.brief_wp_keys("tasks/t1/wp/FIX3.md", "# FIX3\nParent-WP: WP2\n## Goal\nParent-WP: WP9\n"),
            ["FIX3", "WP2"],
        )
        self.assertEqual(
            C.brief_wp_keys("tasks/t1/wp/FIX3.md", "# FIX3\n## Goal\nParent-WP: WP2\n"),
            ["FIX3"],
        )
        self.assertTrue(C.covers(["FIX*"], ["FIX3"]))
        self.assertTrue(C.covers(["WP-BUILD-ULT*"], ["WP-BUILD-ULT-2"]))
        self.assertFalse(C.covers(["WP2"], ["FIX3"]))

        self.yaml_file(
            "t1",
            "plan-a.yaml",
            ("covers wp2", "implement", "WP2"),
            ("covers wp9", "implement", "WP9"),
            ("covers fix wild", "implement", "FIX*"),
        )
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="covers wp2", covers_wp="WP2")
        led.passed("c2", T0 + 10, OWNER, downstream="implement", text="covers wp9", covers_wp="WP9")
        led.passed("c3", T0 + 20, OWNER, downstream="implement", text="covers fix wild", covers_wp="FIX*")

        # Round 3 B3-10 rows:
        # 1. FIX brief with Parent-WP: WP2 and ## Claims naming c1 (covers WP2) -> allowed.
        b_ok = self.brief("t1", "wp/FIX3.md", "# FIX3\nParent-WP: WP2\n## Goal\nfix\n## Claims\nc1\n")
        self.assertEqual(self.call(led, prompt=f"Execute {b_ok}")[0]["decision"], "allow")

        # 2. Same brief with no ## Claims section -> denied.
        b_noclaim = self.brief("t1", "fix/FIX4.md", "# FIX4\nParent-WP: WP2\n## Goal\nfix\n")
        res_nc, _ = self.call(led, prompt=f"Execute {b_noclaim}")
        self.assertEqual((res_nc["decision"], res_nc.get("kind")), ("deny", "step_null_claims"), res_nc)

        # 3. ## Claims id whose covers_wp names neither WP2 nor FIX* -> denied.
        b_wrong = self.brief("t1", "fix/FIX5.md", "# FIX5\nParent-WP: WP2\n## Goal\nfix\n## Claims\nc2\n")
        res_wr, _ = self.call(led, prompt=f"Execute {b_wrong}")
        self.assertEqual((res_wr["decision"], res_wr.get("kind")), ("deny", "step_null_claims"), res_wr)
        self.assertIn("WP keys FIX5, WP2", res_wr["text"])
        self.assertIn("c2 (covers_wp WP9)", res_wr["text"])

        # 4. FIX brief without Parent-WP: line above ## and no FIX* token -> denied; with FIX* token -> allowed.
        b_nopar = self.brief("t1", "wp/FIX6.md", "# FIX6\n## Goal\nParent-WP: WP2\n## Claims\nc1\n")
        res_np, _ = self.call(led, prompt=f"Execute {b_nopar}")
        self.assertEqual((res_np["decision"], res_np.get("kind")), ("deny", "step_null_claims"), res_np)
        self.assertIn("WP keys FIX6)", res_np["text"])

        b_fixstar = self.brief("t1", "wp/FIX7.md", "# FIX7\n## Goal\nfix\n## Claims\nc3\n")
        self.assertEqual(self.call(led, prompt=f"Execute {b_fixstar}")[0]["decision"], "allow")

    def test_covers_gate_unbound_id_covers_nothing(self):
        # Part 1 (round 8 RT-89): forged invalid stored covers_wp (folded to "") does not bind the task; old path runs.
        b1 = self.brief("t_forged", "wp/WP1.md", "# WP1\n## Claims\nc1\n")
        self.yaml_file("t_forged", "plan-a.yaml", ("forged covers claim", "implement"))
        led_forged = Led()
        led_forged.passed("c1", T0, OWNER, downstream="implement", text="forged covers claim", covers_wp="*")
        f_forged = F.fold(led_forged.rows, NOW)
        self.assertEqual(f_forged.claims["c1"].decl["covers_wp"], "")
        self.assertEqual(self.call(led_forged, prompt="claim_ids: c1\nExecute tasks/t_forged/", fold=f_forged)[0]["decision"], "allow")
        self.assertEqual(self.call(led_forged, prompt=f"Execute {b1}", fold=f_forged)[0]["decision"], "allow")

        # Part 2: in a bound task, an unbound standing PASS id covers nothing.
        b_wp2 = self.brief("t_bound", "wp/WP2.md", "# WP2\n## Claims\nc2\n")
        b_wp1 = self.brief("t_bound", "wp/WP1.md", "# WP1\n## Claims\nc1\nc2\n")
        self.yaml_file(
            "t_bound",
            "plan-a.yaml",
            ("bound claim", "implement", "WP1"),
            ("unbound claim", "implement"),
        )
        led_bound = Led()
        led_bound.passed("c1", T0, OWNER, downstream="implement", text="bound claim", covers_wp="WP1")
        led_bound.passed("c2", T0 + 10, OWNER, downstream="implement", text="unbound claim")

        res_u, _ = self.call(led_bound, prompt=f"Execute {b_wp2}")
        self.assertEqual((res_u["decision"], res_u.get("kind")), ("deny", "step_null_claims"), res_u)
        self.assertIn("c2 (covers_wp none)", res_u["text"])

        self.assertEqual(self.call(led_bound, prompt=f"Execute {b_wp1}")[0]["decision"], "allow")

    def test_covers_gate_kernel_types_unchanged(self):
        self.yaml_file(
            "t1",
            "plan-a.yaml",
            ("bound implement claim", "implement", "WP1"),
            ("kernel design claim", "kernel-design-impl"),
            ("kernel impl claim", "kernel-implement"),
        )
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="bound implement claim", covers_wp="WP1")
        led.passed("c2", T0 + 10, OWNER, downstream="kernel-design-impl", text="kernel design claim")
        led.passed("c3", T0 + 20, OWNER, downstream="kernel-implement", text="kernel impl claim")

        for typ, cid in (("kernel-design-impl", "c2"), ("kernel-implement", "c3")):
            with self.subTest(typ=typ):
                res, _ = self.call(led, prompt=f"claim_ids: {cid}\nExecute tasks/t1/wp/WP-ANY.md", typ=typ)
                self.assertEqual(res["decision"], "allow", res)

    def test_covers_gate_kill_switch_allows(self):
        self.yaml_file("t1", "plan-a.yaml", ("bound claim", "implement", "WP1"))
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="bound claim", covers_wp="WP1")
        self.set_current_task("tasks/t1")

        # Without kill switch, header-only dispatch in a bound task is denied.
        self.assertEqual(self.call(led, prompt="claim_ids: c1\nwork")[0]["decision"], "deny")
        # With kill switch active, the same call is allowed.
        self.assertEqual(self.call(led, prompt="claim_ids: c1\nwork", ks=(True, "flag", []))[0]["decision"], "allow")

    def test_covers_gate_chain_break_fails_open(self):
        self.yaml_file("t1", "plan-a.yaml", ("bound claim", "implement", "WP1"))
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="bound claim", covers_wp="WP1")
        self.set_current_task("tasks/t1")

        f = F.fold(led.rows, NOW)
        f.ledger_problems = ["chain_break:seq1"]
        res, specs = self.call(led, prompt="claim_ids: c1\nwork", fold=f)
        self.assertEqual(res["decision"], "allow", res)
        self.assertTrue(any(s[0] == "hook_gap" and s[3].get("kind") == "chain_break_failopen" for s in specs), specs)

    def test_covers_gate_no_plan_file_null_deny_first(self):
        # Task has only a main-*.yaml claim with covers_wp and NO claims/plan-*.yaml.
        b = self.brief("t1", "wp/WP1.md", "# WP1\n## Claims\nc1\n")
        self.yaml_file("t1", "main-1.yaml", ("main covers claim", "implement", "WP1"))
        led = Led()
        led.passed("c1", T0, MAIN, downstream="implement", text="main covers claim", covers_wp="WP1")

        res, _ = self.call(led, prompt=f"Execute {b}")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_null_claims"), res)
        self.assertIn("has no plan claim file (claims/plan-*.yaml)", res["text"])
        self.assertIn("claim_files_migrate.py", res["text"])

    def test_covers_gate_stage_brief_needs_build_ult_token(self):
        b_stage = self.brief("t1", "wp/WP-BUILD-ULT.md", "# WP-BUILD-ULT\n## Claims\nc1\n")
        b_stage2 = self.brief("t1", "wp/WP-BUILD-ULT-2.md", "# WP-BUILD-ULT-2\n## Claims\nc1\n")
        self.yaml_file("t1", "plan-a.yaml", ("bound wp1 claim", "implement", "WP1"))
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="bound wp1 claim", covers_wp="WP1")

        res_deny, _ = self.call(led, prompt=f"Execute {b_stage}")
        self.assertEqual((res_deny["decision"], res_deny.get("kind")), ("deny", "step_null_claims"), res_deny)
        self.assertIn("WP keys WP-BUILD-ULT", res_deny["text"])

        # Adding a PASS claim with * allows both and stage briefs.
        self.yaml_file(
            "t1",
            "plan-a.yaml",
            ("bound wp1 claim", "implement", "WP1"),
            ("stage brief claim", "implement", "WP-BUILD-ULT*"),
        )
        led.passed("c2", T0 + 10, OWNER, downstream="implement", text="stage brief claim", covers_wp="WP-BUILD-ULT*")
        self.brief("t1", "wp/WP-BUILD-ULT.md", "# WP-BUILD-ULT\n## Claims\nc2\n")
        self.brief("t1", "wp/WP-BUILD-ULT-2.md", "# WP-BUILD-ULT-2\n## Claims\nc2\n")
        self.assertEqual(self.call(led, prompt=f"Execute {b_stage}")[0]["decision"], "allow")
        self.assertEqual(self.call(led, prompt=f"Execute {b_stage2}")[0]["decision"], "allow")

    def test_covers_gate_parent_wp_line_reads_dispatch_time_text(self):
        b_fix = self.brief("t1", "wp/FIX1.md", "# FIX1\n## Goal\nfix without header yet\n## Claims\nc1\n")
        self.yaml_file("t1", "plan-a.yaml", ("bound wp1 claim", "implement", "WP1"))
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="bound wp1 claim", covers_wp="WP1")
        f = F.fold(led.rows, NOW)

        res1, _ = self.call(led, prompt=f"Execute {b_fix}", fold=f)
        self.assertEqual((res1["decision"], res1.get("kind")), ("deny", "step_null_claims"), res1)
        self.assertIn("WP keys FIX1)", res1["text"])

        # Edit the brief on disk to add Parent-WP: WP1 above the first ## heading; same fold now allows.
        self.brief("t1", "wp/FIX1.md", "# FIX1\nParent-WP: WP1\n## Goal\nfix with header\n## Claims\nc1\n")
        res2, _ = self.call(led, prompt=f"Execute {b_fix}", fold=f)
        self.assertEqual(res2["decision"], "allow", res2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
