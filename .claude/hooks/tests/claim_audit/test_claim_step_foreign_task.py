#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
A claim another task owns does not hold a dispatch of a task that has no claim files (`claims/*.yaml`) yet.

Incident: a blocking claim registered by an agent of a finished task held dispatches for a newly created current task
(no claim YAML files yet), because `_own_claim_texts` was None for a task with no claim files and None meant
"every blocker of the session holds".

Fix (`_claim_step._foreign_filter`): with a current task and no `claims/*.yaml` filter, a task-bound blocker tied to
ANOTHER task (its text is in that task's `claims/*.yaml` or legacy claim file, or its owner's agent id ran there per
`subtasks.json` `agent_calls`) and not tied to the current task or its parent holds nothing. A blocker tied to no task,
explicitly taskless (`task == ""`), tied to the current task or its parent, or seen with no current task still holds.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_step_foreign_task.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_step as SG  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402

T0 = 10_000.0
NOW = T0 + 100
OLD_AGENT = "aold0001"
OLD_OWNER = "s1:" + OLD_AGENT
CUR_OWNER = "s1:cur0001"
PROVE = {"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent"}
TEXT = "case V03 needs an unchanged-path RA for --deselect"
LEGACY_TOP_LEVEL_CLAIM_FILE = "claims" + ".yaml"


def blocker(owner=OLD_OWNER, text=TEXT, task=None, downstream="kernel-design-impl"):
    """A root_cause claim for a hold_types downstream left REGISTERED (never dispatched): the blocking class of c47."""
    led = Led().registered("c47", T0, owner, claim_kind="root_cause", downstream=downstream, text=text, task=task)
    # Provide a standing PASS claim for the current task's kernel-design-impl dispatch so when the foreign blocker is filtered
    # out, the null check allows the dispatch.
    led.passed("c900", T0 + 1, CUR_OWNER, downstream=downstream, text="standing dispatch claim")
    return led


def call(led, root, typ="kernel-design-impl", prompt="claim_ids: c900\ndesign the kernel"):
    payload = {"session_id": "s1", "cwd": root, "tool_name": "Agent", "tool_use_id": "tu1",
               "tool_input": {"subagent_type": typ, "prompt": prompt}}
    return SG.step_decision(payload, led.rows, F.fold(led.rows, NOW), NOW, None, PROVE, root)


class Base(unittest.TestCase):
    def setUp(self):
        self.r = tempfile.mkdtemp(prefix="foreign-task-")
        self.addCleanup(shutil.rmtree, self.r, True)
        os.makedirs(os.path.join(self.r, ".laiath", "tasks"))

    def task(self, name, agents=(), claims=None, parent=None, base="tasks", claim_filename="plan-01.yaml"):
        d = os.path.join(self.r, ".laiath", base, name)
        os.makedirs(d, exist_ok=True)
        items = {"t1": {"id": "t1", "agent_calls": {a: 3 for a in agents}}}
        with open(os.path.join(d, "subtasks.json"), "w", encoding="utf-8") as f:
            json.dump({"items": items}, f)
        if claims is not None:
            cdir = os.path.join(d, "claims")
            os.makedirs(cdir, exist_ok=True)
            with open(os.path.join(cdir, claim_filename), "w", encoding="utf-8") as f:
                f.write("claims:\n" + "".join(f'  - claim: "{c}"\n' for c in claims))
        if parent:
            with open(os.path.join(d, "task.json"), "w", encoding="utf-8") as f:
                json.dump({"parent": parent}, f)

    def current(self, name):
        with open(os.path.join(self.r, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
            f.write(f".laiath/tasks/{name}\n")

    def decision(self, led, typ="kernel-design-impl", prompt="claim_ids: c900\ndesign the kernel"):
        res, specs = call(led, self.r, typ=typ, prompt=prompt)
        return res["decision"], [s[0] for s in specs]


class TestForeignBlockerReleased(Base):
    def test_precondition_the_claim_is_a_blocker(self):
        fold = F.fold(blocker().rows, NOW)
        self.assertEqual([c.claim_id for c in SG.step_blockers(fold, "kernel-design-impl")], ["c47"])

    def test_incident_owner_agent_ran_in_the_finished_task(self):
        self.task("old", agents=(OLD_AGENT,), claims=["another claim of old"])
        self.task("new")
        self.current("new")
        dec, kinds = self.decision(blocker())
        self.assertEqual(dec, "allow")
        self.assertNotIn("hold_opened_step", kinds)

    def test_text_is_in_another_tasks_per_batch_claims_yaml(self):
        self.task("old", claims=[TEXT])
        self.task("new")
        self.current("new")
        self.assertEqual(self.decision(blocker(owner="s1:main"))[0], "allow")

    def test_text_is_in_another_tasks_legacy_top_level_claim_file(self):
        self.task("old")
        with open(os.path.join(self.r, ".laiath", "tasks", "old", LEGACY_TOP_LEVEL_CLAIM_FILE), "w", encoding="utf-8") as f:
            f.write(f'claims:\n  - claim: "{TEXT}"\n')
        self.task("new")
        self.current("new")
        self.assertEqual(self.decision(blocker(owner="s1:main"))[0], "allow")

    def test_archived_task_counts_as_another_task(self):
        self.task("old", agents=(OLD_AGENT,), base="tasks/archive")
        self.task("new")
        self.current("new")
        self.assertEqual(self.decision(blocker())[0], "allow")

    def test_month_bucket_archived_task_counts_as_another_task(self):
        self.task("old", agents=(OLD_AGENT,), base="tasks/archive/2026-11")
        self.task("new")
        self.current("new")
        self.assertEqual(self.decision(blocker())[0], "allow")

    def test_implement_dispatch_with_foreign_blocker_reaches_null_check_not_hold(self):
        self.task("old", agents=(OLD_AGENT,), claims=[TEXT])
        self.task("new")
        self.current("new")
        res, specs = call(blocker(downstream="implement"), self.r, typ="implement", prompt="claim_ids: c900\nimplement the fix")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_null_claims"))
        self.assertNotIn("hold_opened_step", [s[0] for s in specs])


class TestOwnTaskStillHeld(Base):
    def test_claim_of_the_current_task_without_claims_files_holds(self):
        self.task("old", agents=(OLD_AGENT,))
        self.current("old")
        dec, kinds = self.decision(blocker())
        self.assertEqual(dec, "deny")
        self.assertIn("hold_opened_step", kinds)

    def test_taskless_session_claim_still_holds(self):
        self.task("old", agents=(OLD_AGENT,), claims=[TEXT])
        self.task("new")
        self.current("new")
        self.assertEqual(self.decision(blocker(task=""))[0], "deny")

    def test_claim_tied_to_both_tasks_holds(self):
        self.task("old", agents=(OLD_AGENT,))
        self.task("new", claims=None, agents=(OLD_AGENT,))
        self.current("new")
        self.assertEqual(self.decision(blocker())[0], "deny")

    def test_claim_tied_to_the_parent_task_holds(self):
        self.task("epic", agents=(OLD_AGENT,))
        self.task("old", agents=(OLD_AGENT,))
        self.task("child", parent="tasks/epic")
        self.current("child")
        self.assertEqual(self.decision(blocker())[0], "deny")

    def test_claim_tied_to_no_task_holds(self):
        self.task("old", agents=("someoneelse",), claims=["unrelated"])
        self.task("new")
        self.current("new")
        self.assertEqual(self.decision(blocker())[0], "deny")

    def test_no_current_task_every_blocker_holds(self):
        self.task("old", agents=(OLD_AGENT,), claims=[TEXT])
        self.assertEqual(self.decision(blocker())[0], "deny")

    def test_unreadable_current_task_pointer_holds(self):
        self.task("old", agents=(OLD_AGENT,))
        os.makedirs(os.path.join(self.r, ".laiath", ".current-task"))
        self.assertEqual(self.decision(blocker())[0], "deny")

    def test_current_task_with_claim_files_keeps_the_text_filter(self):
        self.task("old", agents=(OLD_AGENT,))
        self.task("new", claims=[TEXT])
        self.current("new")
        self.assertEqual(self.decision(blocker())[0], "deny")

    def test_corrupt_subtasks_of_another_task_ties_nothing(self):
        self.task("old")
        with open(os.path.join(self.r, ".laiath", "tasks", "old", "subtasks.json"), "w", encoding="utf-8") as f:
            f.write("{not json " + OLD_AGENT)
        self.task("new")
        self.current("new")
        self.assertEqual(self.decision(blocker())[0], "deny")


class TestScanBoundsAndFailClosed(Base):
    def test_current_task_past_the_scan_cap_still_ties_its_own_claim(self):
        # The current task sorts LAST in the newest-first scan, so a scan that read it inside the cap would drop it while
        # "zz-other" (same agent) stays in: the claim would then look foreign and be allowed.
        self.task("zz-other", agents=(OLD_AGENT,))
        self.task("00-cur", agents=(OLD_AGENT,))
        self.current("00-cur")
        orig = SG._TASKS_SCAN_CAP
        SG._TASKS_SCAN_CAP = 1
        self.addCleanup(setattr, SG, "_TASKS_SCAN_CAP", orig)
        for i in range(3):
            self.task(f"zy-filler{i}")
        self.assertEqual(self.decision(blocker())[0], "deny")

    def test_the_cap_drops_the_oldest_task_so_its_claim_holds(self):
        self.task("00-old", agents=(OLD_AGENT,))
        self.task("zy-filler")
        self.task("zz-new")
        self.current("zz-new")
        orig = SG._TASKS_SCAN_CAP
        SG._TASKS_SCAN_CAP = 1
        self.addCleanup(setattr, SG, "_TASKS_SCAN_CAP", orig)
        self.assertEqual(self.decision(blocker())[0], "deny")

    def test_unreadable_own_claims_entry_keeps_every_blocker(self):
        self.task("old", agents=(OLD_AGENT,))
        self.task("new")
        cdir = os.path.join(self.r, ".laiath", "tasks", "new", "claims")
        os.makedirs(cdir, exist_ok=True)
        with open(os.path.join(cdir, "plan-01.yaml"), "w", encoding="utf-8") as f:
            f.write("claims:\n  - claim: *alias\n")
        self.current("new")
        self.assertEqual(self.decision(blocker())[0], "deny")


class TestClaimTaskProvenanceAndEdgeCases(Base):
    def test_stamped_foreign_claim_task_filters_in_o1_without_scanning_other_dirs(self):
        self.task("new")
        self.current("new")
        led = blocker(task=".laiath/tasks/deleted-old")
        orig = SG._task_marks
        seen_dirs = []

        def spy(task_dir, root=None):
            seen_dirs.append(os.path.realpath(task_dir))
            return orig(task_dir, root=root)

        self.task("other-on-disk", agents=(OLD_AGENT,), claims=["other"])
        with mock.patch.object(SG, "_task_marks", side_effect=spy):
            dec, kinds = self.decision(led)
        self.assertEqual(dec, "allow")
        self.assertNotIn("hold_opened_step", kinds)
        self.assertEqual(seen_dirs, [os.path.realpath(os.path.join(self.r, ".laiath", "tasks", "new"))])

    def test_duplicate_boilerplate_text_does_not_falsely_release_own_blocker(self):
        no_claim_txt = "Nothing in this scope needs a claim"
        self.task("old", claims=[no_claim_txt])
        for has_empty in (False, True):
            with self.subTest(has_empty=has_empty):
                self.task("new", claims=[] if has_empty else None)
                self.current("new")
                led_own = blocker(owner="s1:main", text=no_claim_txt, task=".laiath/tasks/new")
                dec, kinds = self.decision(led_own)
                self.assertEqual(dec, "deny")
                self.assertIn("hold_opened_step", kinds)

                # Legacy c.task is None empty-evidence no-claim statement owned by main must stay held.
                led_legacy = Led().registered("c47", T0, "s1:main", claim_kind="other", critical=True,
                                              downstream="kernel-design-impl", text=no_claim_txt, evidence=[], task=None)
                led_legacy.passed("c900", T0 + 1, CUR_OWNER, downstream="kernel-design-impl", text="standing")
                dec_leg, _ = self.decision(led_legacy)
                self.assertEqual(dec_leg, "deny")

    def test_cross_task_duplicate_text_and_covers_wp_isolation_with_own_plan_file(self):
        shared = "shared premise across tasks"
        self.task("old", claims=[shared])
        self.task("new", claims=[shared])
        cdir = os.path.join(self.r, ".laiath", "tasks", "new", "claims")
        with open(os.path.join(cdir, "plan-01.yaml"), "w", encoding="utf-8") as f:
            f.write(f'claims:\n  - claim: "{shared}"\n    claim_id: c2\n    downstream_agent: "implement"\n')
        os.makedirs(os.path.join(self.r, ".laiath", "tasks", "new", "wp"), exist_ok=True)
        with open(os.path.join(self.r, ".laiath", "tasks", "new", "wp", "01.md"), "w", encoding="utf-8") as f:
            f.write("# WP1\n## Claims\nc2\n")
        self.current("new")

        # old FAIL blocker c1 has same text + task=".laiath/tasks/old"; new PASS c2 has task=".laiath/tasks/new" and covers nothing.
        led = Led()
        led.fail("c1", 3, T0, OLD_OWNER, critical=True, downstream="implement", text=shared, task=".laiath/tasks/old")
        led.passed("c2", T0 + 1, CUR_OWNER, downstream="implement", text=shared, task=".laiath/tasks/new")
        res_allow, _ = call(led, self.r, typ="implement", prompt="claim_ids: c2\nExecute tasks/new/wp/01.md")
        self.assertEqual(res_allow["decision"], "allow", res_allow)

        # If old PASS c3 carries covers_wp="WP1" with the same text, new stays unbound and header dispatch allows.
        led.rows = [r for r in led.rows if r["claim_id"] != "c1"]
        led.passed("c3", T0 + 2, OLD_OWNER, downstream="implement", text=shared, task=".laiath/tasks/old", covers_wp="WP1")
        res_hdr, _ = call(led, self.r, typ="implement", prompt="claim_ids: c2\nExecute tasks/new/")
        self.assertEqual(res_hdr["decision"], "allow", res_hdr)

        # Cross-task same-label reuse: when new/claims/main-01.yaml stamps claim_id: c1, c1 still holds new.
        with open(os.path.join(cdir, "main-01.yaml"), "w", encoding="utf-8") as f:
            f.write(f'claims:\n  - claim: "{shared}"\n    claim_id: c1\n    downstream_agent: "implement"\n')
        led_reused = Led()
        led_reused.fail("c1", 3, T0, OLD_OWNER, critical=True, downstream="implement", text=shared, task=".laiath/tasks/old")
        led_reused.passed("c2", T0 + 1, CUR_OWNER, downstream="implement", text=shared, task=".laiath/tasks/new")
        res_deny, _ = call(led_reused, self.r, typ="implement", prompt="Execute tasks/new/wp/01.md")
        self.assertEqual((res_deny["decision"], res_deny.get("kind")), ("deny", "step_hold"), res_deny)

    def test_malformed_claim_task_and_symlink_containment_fail_closed(self):
        self.task("old")
        self.task("new")
        self.current("new")
        for bad_task in ("../escape", "/etc/passwd", ".laiath/tasks", 123):
            with self.subTest(bad_task=bad_task):
                self.assertEqual(self.decision(blocker(owner="s1:main", task=bad_task))[0], "deny")

        ext_fd, ext_path = tempfile.mkstemp(prefix="ext-claim-", suffix=".yaml")
        self.addCleanup(os.unlink, ext_path)
        with os.fdopen(ext_fd, "w", encoding="utf-8") as f:
            f.write(f'claims:\n  - claim: "{TEXT}"\n')

        # Escaping symlink in old/claims/ is ignored by _task_marks -> legacy claim still holds.
        old_cdir = os.path.join(self.r, ".laiath", "tasks", "old", "claims")
        os.makedirs(old_cdir, exist_ok=True)
        os.symlink(ext_path, os.path.join(old_cdir, "plan-ext.yaml"))
        self.assertEqual(self.decision(blocker(owner="s1:main", task=None))[0], "deny")

        # Escaping symlink in new/claims/ sets bad=True -> fails closed even for foreign claim.
        new_cdir = os.path.join(self.r, ".laiath", "tasks", "new", "claims")
        os.makedirs(new_cdir, exist_ok=True)
        os.symlink(ext_path, os.path.join(new_cdir, "plan-ext.yaml"))
        self.assertEqual(self.decision(blocker(task=".laiath/tasks/old"))[0], "deny")

    def test_deny_names_accurate_foreign_filter_source(self):
        self.task("old")
        self.task("new")
        self.current("new")
        led = Led()
        led.registered("c47", T0, OLD_OWNER, claim_kind="root_cause", downstream="kernel-design-impl",
                       text="foreign claim", task=".laiath/tasks/old")
        led.registered("c48", T0 + 1, "s1:main", claim_kind="root_cause", downstream="kernel-design-impl",
                       text="own task claim", task=".laiath/tasks/new")
        res, _ = call(led, self.r, typ="kernel-design-impl", prompt="design the kernel")
        self.assertEqual(res["decision"], "deny")
        self.assertIn("c48", res["text"])
        self.assertNotIn("c47", res["text"])
        # HOOK-CHANGE-TRIAGE 2026-12-21: filter text names the session task pointer, not .current-task; failure was the old filter string no longer emitted; verdict: BOTH; evidence: .claude/hooks/_claim_step.py:412; action: assertion text updated with the commit.
        self.assertIn("filter: .laiath/tasks/new (session task pointer, no claim file; foreign-task claims excluded)", res["text"])
        self.assertNotIn("every claim of this session", res["text"])


if __name__ == "__main__":
    unittest.main()
