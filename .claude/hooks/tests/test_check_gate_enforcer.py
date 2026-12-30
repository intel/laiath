#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for check-gate-enforcer.py (R5). Run: python -m pytest <this file> -v"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE_PATH = os.path.join(HERE, "..", "check-gate-enforcer.py")

spec = importlib.util.spec_from_file_location("check_gate_enforcer", MODULE_PATH)
hook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hook)

HEAD = "ee479950aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
HEAD_TIME = datetime.fromisoformat("2026-10-01T12:00:00+00:00")


# HOOK-CHANGE-TRIAGE hook-message-contract: check-gate-enforcer.py moved the "then:" steps (plan.md,
# /wp/, subtasks.py add, --owner check, CHECK-MODE: gate, `plan`, `debug`) from `reason` into the hook-detail file the
# DETAIL line names, and dropped its user-only systemMessage; failures were "'CHECK-MODE: gate' not found in <reason>",
# "'plan.md' not found", "'`plan`' not found", KeyError systemMessage; verdict: TEST-WRONG (the agent still gets
# the steps through the DETAIL path, same R12 mechanism RECORD_HINT already used; only the field changed);
# evidence: SID-009 M2/M3, check-gate-enforcer.py:344-346; action: tests read the steps via detail_text(reason).


class T(unittest.TestCase):
    SKIP = False
    RU_SKIP = False

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.td = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self._orig = (hook._task_dir, hook._head, hook._head_time)
        hook._task_dir = lambda: self.td
        hook._head = lambda: HEAD
        hook._head_time = lambda: HEAD_TIME
        self.addCleanup(lambda: setattr(hook, "_task_dir", self._orig[0]))
        self.addCleanup(lambda: setattr(hook, "_head", self._orig[1]))
        self.addCleanup(lambda: setattr(hook, "_head_time", self._orig[2]))
        # the kept verdict branch is tested with the result-gate skip off; TSkip turns it on
        self._skip_orig = hook.RESULT_GATE_SKIPPED
        hook.RESULT_GATE_SKIPPED = self.SKIP
        self.addCleanup(lambda: setattr(hook, "RESULT_GATE_SKIPPED", self._skip_orig))
        # the kept repo-ult branch is tested with the repo-ult skip off; TRepoUltSkip turns it on
        ru = hook._repo_ult_mod()
        self._ru_orig = ru.REPO_ULT_SKIPPED
        ru.REPO_ULT_SKIPPED = self.RU_SKIP
        self.addCleanup(setattr, ru, "REPO_ULT_SKIPPED", self._ru_orig)
        # HOOK-CHANGE-TRIAGE box-state-isolation: valid_pause() scans the real .laiath/tasks/*/.validation-job*.json of the
        # box (a live detached validation job of any task counts as a pause), so the block tests failed (run_hook() None)
        # whenever a job was live; verdict: TEST-WRONG (hook is right to treat a live job as a pause); action: default
        # to "no pause" here, the pause tests re-patch it via _patched_pause.
        import _valid_pause
        _vp_orig = _valid_pause.valid_pause
        _valid_pause.valid_pause = lambda payload, role, **k: None
        self.addCleanup(lambda: setattr(_valid_pause, "valid_pause", _vp_orig))
        self.status(True, HEAD)
        self.items({})

    def status(self, ready, head, gate_clear=True):
        (self.td / "validation-status.json").write_text(
            json.dumps({"head_commit": head, "summary": {"gate_ready": ready, "gate_clear": gate_clear}}))

    def items(self, items):
        (self.td / "subtasks.json").write_text(json.dumps({"next_id": 9, "items": items}))

    def run_hook(self, headless=True):
        old_in, old_env = sys.stdin, os.environ.get("LAIATH_HEADLESS_GOAL")
        sys.stdin = io.StringIO(json.dumps({"hook_event_name": "Stop"}))
        if headless:
            os.environ["LAIATH_HEADLESS_GOAL"] = "1"
        else:
            os.environ.pop("LAIATH_HEADLESS_GOAL", None)
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                try:
                    hook.main()
                except SystemExit as e:
                    self.assertIn(e.code, (0, None))
        finally:
            sys.stdin = old_in
            if old_env is None:
                os.environ.pop("LAIATH_HEADLESS_GOAL", None)
            else:
                os.environ["LAIATH_HEADLESS_GOAL"] = old_env
        out = buf.getvalue().strip()
        return json.loads(out) if out else None

    def check_item(self, ended, evidence=f"auto: check a1 returned verdict=clear gate {HEAD[:12]}"):
        return {"t3": {"owner": "check", "status": "completed", "ended_at": ended, "evidence": evidence}}

    def record(self, verdict="clear", sha=HEAD, ts="2026-10-01T12:30:00Z", mode="gate"):
        with open(self.td / "check-verdicts.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": ts, "mode": mode, "sha": sha, "verdict": verdict,
                                "reason": "", "fix": [], "gate_clear": True, "dirty": False}) + "\n")

    def run_at(self, ts):
        with open(self.td / "validation-runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"case": "c", "timestamp": ts}) + "\n")

    def test_not_headless_allows(self):
        self.assertIsNone(self.run_hook(headless=False))

    def test_not_gate_ready_allows(self):
        self.status(False, HEAD)
        self.assertIsNone(self.run_hook())

    def test_gate_ready_no_check_blocks_names_head(self):
        out = self.run_hook()
        self.assertEqual(out["decision"], "block")
        # the full recovery text is in `reason` (the field Claude reads)
        self.assertIn(HEAD, out["reason"])
        self.assertIn("check", out["reason"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: the block reason now points at the detail file and the user-only systemMessage is gone;
        # failure was "'CHECK-MODE: gate' not found in out[reason]" and KeyError on out[systemMessage]; verdict: TEST-WRONG;
        # evidence: check-gate-enforcer.py:344-346 writes the then: steps to the detail file named in reason, and no systemMessage key is built; action: steps read through detail_text, systemMessage asserted absent.
        full = self.detail_text(out["reason"])
        self.assertIn("CHECK-MODE: gate", full)
        self.assertIn("subtasks.py add", full)
        self.assertIn("--owner check", full)
        # no user-only notice any more (SID-009 M3)
        self.assertNotIn("systemMessage", out)
        self.assertNotIn("hookSpecificOutput", out)

    def detail_text(self, reason):
        """The reason plus the content of the detail file its DETAIL line points to (playbook R12)."""
        m = re.search(r"see (\S+hook-detail/\S+\.md)", reason)
        if not m:
            return reason
        p = Path(m.group(1))
        return reason + (p if p.is_absolute() else Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")) / p).read_text(encoding="utf-8")

    def test_block_reason_names_plan_and_wp(self):
        r = self.detail_text(self.run_hook()["reason"])
        self.assertIn("plan.md", r)
        self.assertIn("/wp/", r)

    def test_no_record_reason_has_hint(self):
        self.assertIn(hook._verdict_mod().RECORD_HINT, self.detail_text(self.run_hook()["reason"]))

    def repo_ult(self, outcome, head=HEAD):
        with open(self.td / "repo-ult-runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"schema": "laiath.repo-ult/v1", "head": head, "kind": "full",
                                "outcome": outcome, "ts": "2026-10-01T12:20:00Z"}) + "\n")

    def test_repo_ult_missing_prefix_keeps_dispatch_text(self):
        r = self.run_hook()["reason"]
        self.assertTrue(r.split("\n")[1].startswith("NEXT: REPO-ULT:"), r)
        self.assertIn("`runner`", r)
        # HOOK-CHANGE-TRIAGE 2026-12-23: check-gate-enforcer.py REPO-ULT step names `executor` for jobs expected to take 4 min or more; the NEXT: REPO-ULT: prefix and `runner` token stay; verdict: ADDED; action: assertion added.
        self.assertNotIn("`executor`", r)
        # HOOK-CHANGE-TRIAGE 2026-11-28: check-gate-enforcer.py unchanged (the unified temp root moved self.td inside the checkout);
        # failure was "REPO-ULT: <absolute td> not found in reason"; verdict: TEST-WRONG;
        # evidence: check-gate-enforcer.py:189-193 _task_label renders task_dir relative to PROJECT_DIR when inside it; action: test edited.
        self.assertIn(f"REPO-ULT: {hook._task_label(self.td)}", r)
        # HOOK-CHANGE-TRIAGE hook-message-contract: the repo-ult block text keeps the verdict and NEXT in reason; the plan.md, wp and subtasks steps moved to the detail file;
        # failure was "'plan.md' not found in reason"; verdict: TEST-WRONG;
        # evidence: check-gate-enforcer.py:344-346 builds then_txt for the detail file, as RECORD_HINT already was; action: needles searched in detail_text(r).
        full = self.detail_text(r)
        for needle in ("plan.md", "/wp/", "subtasks.py add", "--owner check", "CHECK-MODE: gate"):
            self.assertIn(needle, full)
        self.assertIn(hook._verdict_mod().RECORD_HINT, full)

    def test_repo_ult_fail_and_not_green_name_debug(self):
        for outcome in ("fail", "not_green"):
            (self.td / ".check-gate-blocks.json").unlink(missing_ok=True)
            (self.td / "repo-ult-runs.jsonl").unlink(missing_ok=True)
            self.repo_ult(outcome)
            r = self.run_hook()["reason"]
            self.assertTrue(r.split("\n")[1].startswith(f"NEXT: REPO-ULT: {outcome}"), r[:160])
            self.assertIn("`debug`", r)
            # HOOK-CHANGE-TRIAGE hook-message-contract: the repo-ult fail and not-green outcomes name debug in reason; the CHECK-MODE: gate step is in the detail file;
            # failure was "'CHECK-MODE: gate' not found in reason"; verdict: TEST-WRONG;
            # evidence: check-gate-enforcer.py:344-346 puts every then: step in the detail file; action: assertion reads detail_text(r), debug stays on reason.
            self.assertIn("CHECK-MODE: gate", self.detail_text(r))

    def test_repo_ult_green_has_no_prefix(self):
        self.repo_ult("green")
        r = self.run_hook()["reason"]
        self.assertNotIn("REPO-ULT:", r)
        self.assertIn("CHECK-MODE: gate", r)

    def write_testset(self, task_type):
        (self.td / "validation-testset.yaml").write_text(f"task_type: [{task_type}]\ncases: []\n", encoding="utf-8")
        # HOOK-CHANGE-TRIAGE HG-020: the hook now reads lite from validation-status.json summary.lite (what
        # validation_status.py writes from this testset), not the YAML (no PyYAML under -I -S); action: the helper writes both.
        st = json.loads((self.td / "validation-status.json").read_text(encoding="utf-8"))
        st["summary"]["lite"] = task_type if task_type in ("FL", "DL") else None
        (self.td / "validation-status.json").write_text(json.dumps(st))

    def test_lite_testset_has_no_repo_ult_step(self):
        for tt in ("FL", "DL"):
            (self.td / ".check-gate-blocks.json").unlink(missing_ok=True)
            self.write_testset(tt)
            r = self.run_hook()["reason"]
            self.assertNotIn("REPO-ULT:", self.detail_text(r), tt)
            self.assertNotIn("repo-ult+", r, tt)
            self.assertIn("CHECK-MODE: gate", self.detail_text(r), tt)

    def test_heavy_testset_keeps_repo_ult_step(self):
        self.write_testset("FE")
        r = self.run_hook()["reason"]
        self.assertTrue(r.split("\n")[1].startswith("NEXT: REPO-ULT:"), r)

    def test_in_flight_clear_record_without_repo_ult_blocks(self):
        # gate_ready, clear verdict, gate_clear false (status not yet green), no repo-ult record
        self.status(True, HEAD, gate_clear=False)
        self.record()
        self.items(self.check_item("2026-10-01T12:30:00+00:00"))
        out = self.run_hook()
        self.assertEqual(out["decision"], "block")
        self.assertTrue(out["reason"].split("\n")[1].startswith("NEXT: REPO-ULT:"))

    def test_gate_results_line_alone_blocks(self):
        (self.td / "check-findings.md").write_text(f"## gate\ngate-results: {HEAD[:9]}\n")
        self.items(self.check_item("2026-10-01T12:30:00+00:00"))
        self.assertEqual(self.run_hook()["decision"], "block")

    def test_clear_record_and_gate_clear_allows(self):
        self.record()
        self.items(self.check_item("2026-10-01T12:30:00+00:00"))
        self.assertIsNone(self.run_hook())

    def test_clear_record_gate_clear_false_blocks(self):
        self.status(True, HEAD, gate_clear=False)
        self.record()  # raw JSON line the CLI would refuse
        self.items(self.check_item("2026-10-01T12:30:00+00:00"))
        self.assertEqual(self.run_hook()["decision"], "block")

    def test_not_clear_record_blocks(self):
        self.items(self.check_item("2026-10-01T12:30:00+00:00"))
        for v in ("not_clear",):
            self.record(v)
            out = self.run_hook()
            self.assertEqual(out["decision"], "block")
            self.assertIn("not_clear", out["reason"])

    def test_escalate_reason_names_plan(self):
        self.record("escalate")
        r = self.run_hook()["reason"]
        self.assertIn("escalate", r)
        # HOOK-CHANGE-TRIAGE hook-message-contract: the escalate verdict stays in reason, the plan step that follows it is in the detail file;
        # failure was "'`plan`' not found in reason"; verdict: TEST-WRONG;
        # evidence: check-gate-enforcer.py:344-346 moves the then: steps out of reason; action: the plan needle is read from detail_text(r), escalate stays on reason.
        self.assertIn("`plan`", self.detail_text(r))

    def test_record_for_other_sha_blocks(self):
        self.record(sha="1234567abc" + "0" * 30)
        self.items(self.check_item("2026-10-01T12:30:00+00:00"))
        self.assertEqual(self.run_hook()["decision"], "block")

    def test_clear_record_before_last_run_blocks(self):
        self.record(ts="2026-10-01T12:10:00Z")
        self.run_at("2026-10-01T12:20:00+00:00")
        self.items(self.check_item("2026-10-01T12:30:00+00:00"))
        self.assertEqual(self.run_hook()["decision"], "block")

    def test_check_item_before_last_run_blocks(self):
        self.record(ts="2026-10-01T12:30:00Z")
        self.run_at("2026-10-01T12:20:00+00:00")
        self.items(self.check_item("2026-10-01T12:10:00+00:00"))
        self.assertEqual(self.run_hook()["decision"], "block")
        self.items(self.check_item("2026-10-01T12:30:00+00:00"))
        (self.td / ".check-gate-blocks.json").unlink(missing_ok=True)
        self.assertIsNone(self.run_hook())

    def test_record_without_check_agent_blocks(self):
        self.record()
        self.assertEqual(self.run_hook()["decision"], "block")
        self.items(self.check_item("2026-10-01T12:30:00+00:00", evidence="manual"))
        (self.td / ".check-gate-blocks.json").unlink(missing_ok=True)
        self.assertEqual(self.run_hook()["decision"], "block")

    def test_record_before_new_commit_blocks(self):
        self.record(ts="2026-10-01T11:00:00Z")
        self.items(self.check_item("2026-10-01T12:30:00+00:00"))
        self.assertEqual(self.run_hook()["decision"], "block")

    def test_third_stop_same_head_allows(self):
        self.assertIsNotNone(self.run_hook())
        self.assertIsNotNone(self.run_hook())
        self.assertIsNone(self.run_hook())

    def test_exception_allows(self):
        def boom():
            raise RuntimeError("x")
        hook._head = boom
        # Own hook-error log: the shared pytest tmp log carries the rate-limit count across runs.
        herr_log = str(self.td / "hook-errors.jsonl")
        old_log = os.environ.get("LAIATH_HOOK_ERROR_LOG")
        os.environ["LAIATH_HOOK_ERROR_LOG"] = herr_log
        try:
            out = self.run_hook()
        finally:
            if old_log is None:
                os.environ.pop("LAIATH_HOOK_ERROR_LOG", None)
            else:
                os.environ["LAIATH_HOOK_ERROR_LOG"] = old_log
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "TypeError: 'NoneType' object is not iterable"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertIsNone(out, out)  # allows the Stop, nothing printed; the fault record is checked below
        with open(herr_log, encoding="utf-8") as f:
            recs = [json.loads(x) for x in f if x.strip()]
        self.assertEqual([(r["mode"], r["count"]) for r in recs], [("open", 1)])

    def _patched_pause(self, fn):
        sys.path.insert(0, HERE + "/..")
        import _valid_pause
        orig = _valid_pause.valid_pause
        _valid_pause.valid_pause = fn
        self.addCleanup(lambda: setattr(_valid_pause, "valid_pause", orig))

    def test_valid_pause_hit_is_silent_and_miss_keeps_block(self):
        sys.path.insert(0, HERE + "/..")
        import _valid_pause
        self.assertIsNotNone(self.run_hook())  # old block (positive control)
        self._patched_pause(lambda payload, role, **k: _valid_pause.Pause("live-agent", ("a1",), 0, "t"))
        self.assertIsNone(self.run_hook())
        self._patched_pause(lambda payload, role, **k: None)
        self.assertIsNotNone(self.run_hook())

    def test_exception_in_valid_pause_falls_through(self):
        def boom(*a, **k):
            raise RuntimeError("boom")
        self._patched_pause(boom)
        out = self.run_hook()
        self.assertEqual((out or {}).get("decision"), "block", out)

    def test_stale_status_head_allows(self):
        self.status(True, "0" * 40)
        self.assertIsNone(self.run_hook())

    def test_replay_newtest7_final_stop_blocks(self):
        # newtest7 final ledger: implement/debug/runner items only, no check; gate_ready at ee479950
        self.items({
            "t1": {"owner": "plan", "status": "completed", "ended_at": "2026-10-01T09:00:00+00:00"},
            "t2": {"owner": "implement", "status": "completed", "ended_at": "2026-10-01T10:00:00+00:00"},
            "t3": {"owner": "runner", "status": "completed", "ended_at": "2026-10-01T11:59:00+00:00"},
        })
        out = self.run_hook()
        self.assertEqual(out["decision"], "block")
        self.assertIn("ee479950", out["reason"])


PR_HEAD = "b" * 40
assert PR_HEAD != HEAD


class TSkip(T):
    """RESULT_GATE_SKIPPED = True: finish needs summary.gate_clear at HEAD only (no verdict, no gate-results)."""
    SKIP = True

    def skip_status(self, gate_clear, integrity=()):
        (self.td / "validation-status.json").write_text(json.dumps({
            "head_commit": HEAD, "integrity_pending": list(integrity),
            "summary": {"gate_ready": True, "gate_clear": gate_clear}}))

    def test_skip_gate_clear_no_verdict_allows(self):
        self.skip_status(True)
        self.assertIsNone(self.run_hook())

    def test_skip_repo_ult_missing_names_repo_ult(self):
        self.skip_status(False)
        r = self.run_hook()["reason"]
        self.assertTrue(r.split(chr(10))[1].startswith("NEXT: REPO-ULT:"), r)
        self.assertNotIn("CHECK-MODE: gate", self.detail_text(r))

    def test_skip_nothing_open_names_summary(self):
        self.skip_status(False)
        self.repo_ult("green")
        r = self.run_hook()["reason"]
        self.assertIn("validation_status.py summary", r)
        self.assertNotIn("CHECK-MODE: gate", r)

    def test_skip_block_text_has_no_check_wait(self):
        self.skip_status(False)
        self.assertNotIn("before check returns", self.run_hook()["reason"])

    def test_skip_block_is_bounded(self):
        # Skip mode never waits for a verdict: MAX_BLOCKS_PER_HEAD blocks, then the stop is allowed.
        self.skip_status(False)
        for _ in range(hook.MAX_BLOCKS_PER_HEAD):
            self.assertEqual(self.run_hook()["decision"], "block")
        self.assertIsNone(self.run_hook())


# TSkip extends T only for its helpers; drop T's verdict-branch tests (they assume SKIP False).
for _n in [n for n in dir(T) if n.startswith("test_") and n not in TSkip.__dict__]:
    setattr(TSkip, _n, None)


class TRepoUltSkip(TSkip):
    """repo_ult.REPO_ULT_SKIPPED = True: no REPO-ULT: step is ever named."""
    RU_SKIP = True

    def test_ru_skip_missing_record_names_no_repo_ult(self):
        self.skip_status(False)
        r = self.run_hook()["reason"]
        self.assertNotIn("REPO-ULT:", r)
        self.assertNotIn("repo-ult+", r)
        self.assertTrue(r.split(chr(10))[1].startswith("NEXT: run `python .laiath/scripts/validation_status.py summary"), r)

    def test_ru_skip_failed_record_names_no_repo_ult(self):
        self.skip_status(False)
        self.repo_ult("fail")
        r = self.run_hook()["reason"]
        self.assertNotIn("REPO-ULT:", r)
        self.assertNotIn("repo-ult+", r)
        self.assertTrue(r.split(chr(10))[1].startswith("NEXT: run `python .laiath/scripts/validation_status.py summary"), r)

    def test_ru_skip_gate_clear_allows(self):
        self.skip_status(True)
        self.assertIsNone(self.run_hook())


# TRepoUltSkip extends TSkip for its helpers; drop every inherited test.
for _n in [n for n in dir(TSkip) if n.startswith("test_") and n not in TRepoUltSkip.__dict__]:
    setattr(TRepoUltSkip, _n, None)


class TestPrReview(T):
    """pr-review done rule (C8 review-score.json); the task type is read from task.json by the real helper."""

    def setUp(self):
        super().setUp()
        self.set_type("pr-review")
        # validation-status says gate_ready True at HEAD: a pr-review task must ignore it
        self.status(True, HEAD)
        self.intake(PR_HEAD)

    def intake(self, h):
        (self.td / "pr-intake.json").write_text(json.dumps({"head_sha": h}))

    def set_type(self, t):
        (self.td / "task.json").write_text(json.dumps({"meta": {"task_type": t}}))

    def score(self, status, head=PR_HEAD, **kw):
        d = {"head_sha": head, "status": status}
        d.update(kw)
        (self.td / "review-score.json").write_text(json.dumps(d))

    def test_fix_max_rounds_rejects_zero(self):
        old = hook.PROJECT_DIR
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / ".laiath").mkdir()
            hook.PROJECT_DIR = Path(d)
            try:
                for val, want in ((0, 2), (-1, 2), (1, 1), (3, 3)):
                    (Path(d) / ".laiath" / "pr-review-policy.json").write_text(
                        json.dumps({"fix_round": {"max_rounds": val}}))
                    self.assertEqual(hook._fix_max_rounds(), want, val)
            finally:
                hook.PROJECT_DIR = old

    def test_not_scored_blocks_with_remedy(self):
        self.score("NOT-SCORED", not_scored=["tier0-not-run"], remedy=["run tier0 sweep"])
        out = self.run_hook()
        self.assertEqual(out["decision"], "block")
        self.assertIn("tier0-not-run", out["reason"])
        self.assertIn("run tier0 sweep", out["reason"])
        self.assertIn(PR_HEAD, out["reason"])

    def test_dict_remedy_rendered_reason_colon_remedy(self):
        self.score("NOT-SCORED", not_scored=["a"], remedy=[{"reason": "a", "remedy": "b"}])
        out = self.run_hook()
        self.assertEqual(out["decision"], "block")
        self.assertIn("a: b", out["reason"])
        self.assertNotIn("{'reason'", out["reason"])

    def test_no_intake_blocks(self):
        self.score("PASS")
        (self.td / "pr-intake.json").unlink()
        out = self.run_hook()
        self.assertEqual(out["decision"], "block")
        self.assertIn("pr-intake.json head_sha", out["reason"])

    def test_final_at_main_head_only_blocks(self):
        self.score("PASS", head=HEAD)
        self.assertEqual(self.run_hook()["decision"], "block")

    def test_no_score_file_blocks(self):
        self.assertEqual(self.run_hook()["decision"], "block")

    def test_old_incomplete_file_blocks(self):
        self.score("INCOMPLETE", incomplete=["harness-touched"], human_only=True)
        self.assertEqual(self.run_hook()["decision"], "block")

    def test_pass_at_head_allows(self):
        self.score("PASS")
        self.assertIsNone(self.run_hook())

    def fix(self, **kw):
        d = {"state": "open", "rounds": [], "publish": {"state": "pending", "attempts": 0}}
        d.update(kw)
        (self.td / "pr-fix.json").write_text(json.dumps(d))

    def blocked_text(self):
        out = self.run_hook()
        self.assertIsNotNone(out)
        self.assertEqual(out["decision"], "block")
        return out["reason"] + "\n" + self.detail_text(out["reason"])

    def test_pass_no_fix_file_done(self):
        self.score("PASS")
        self.assertIsNone(self.run_hook())

    def test_fail_no_fix_file_blocks_r7(self):
        self.score("FAIL")
        self.assertIn("R7 round 1", self.blocked_text())

    def test_fail_unproven_blocks_r7(self):
        self.score("FAIL", fail_basis="unproven")
        self.assertIn("pr_fix.py open", self.blocked_text())

    def test_fail_rounds_left_blocks(self):
        self.score("FAIL")
        self.fix(rounds=[{"n": 1}])
        self.assertIn("R7 round 2", self.blocked_text())

    def test_fail_exhausted_done(self):
        self.score("FAIL")
        self.fix(state="exhausted", rounds=[{"n": 1}, {"n": 2}])
        self.assertIsNone(self.run_hook())

    def test_fail_rounds_at_max_open_blocks_with_open(self):
        self.score("FAIL")
        self.fix(rounds=[{"n": 1}, {"n": 2}])
        txt = self.blocked_text()
        self.assertIn("pr_fix.py open", txt)
        self.assertNotIn("R7 round 3", txt)

    def test_pass_publish_pending_blocks(self):
        self.score("PASS")
        self.fix()
        self.assertIn("pr_fix.py publish", self.blocked_text())

    def test_pass_publish_failed_attempt1_retries(self):
        self.score("PASS")
        self.fix(publish={"state": "failed", "attempts": 1, "error": "push rejected"})
        self.assertIn("pr_fix.py publish", self.blocked_text())

    def test_pass_publish_failed_attempt2_done(self):
        self.score("PASS")
        self.fix(publish={"state": "failed", "attempts": 2, "error": "push rejected"})
        self.assertIsNone(self.run_hook())

    def test_pass_publish_pr_moved_done(self):
        self.score("PASS")
        self.fix(publish={"state": "failed", "attempts": 1, "error": "pr-moved MERGED abc"})
        self.assertIsNone(self.run_hook())

    def test_pass_publish_final_states_done(self):
        for st in ("pushed", "pr-opened", "declined"):
            self.score("PASS")
            self.fix(publish={"state": st, "attempts": 1})
            self.assertIsNone(self.run_hook(), st)

    def test_close_after_merge_waiting_done(self):
        self.score("PASS")
        self.fix(publish={"state": "pushed", "attempts": 1}, close_after_merge={"state": "waiting"})
        self.assertIsNone(self.run_hook())

    def test_bad_fix_json_blocks(self):
        self.score("PASS")
        (self.td / "pr-fix.json").write_text("{not json")
        self.assertIn("pr_fix.py open", self.blocked_text())

    def test_pass_at_old_head_blocks(self):
        self.score("PASS", head="0" * 40)
        self.assertEqual(self.run_hook()["decision"], "block")

    def test_not_headless_allows(self):
        self.score("NOT-SCORED", not_scored=["x"], remedy=["y"])
        self.assertIsNone(self.run_hook(headless=False))

    def test_fe_task_unchanged(self):
        # same files, non pr-review type: PASS score is ignored, the gate_ready path blocks as before
        self.set_type("feature-enable")
        self.score("PASS")
        out = self.run_hook()
        self.assertEqual(out["decision"], "block")
        # HOOK-CHANGE-TRIAGE hook-message-contract: the pr-review block carries CHECK-MODE: gate in the detail file, like every other check-gate-enforcer block;
        # failure was "'CHECK-MODE: gate' not found in out[reason]"; verdict: TEST-WRONG;
        # evidence: check-gate-enforcer.py:344-346 is the one place that builds the then: text for all task types; action: assertion reads detail_text(out[reason]).
        self.assertIn("CHECK-MODE: gate", self.detail_text(out["reason"]))


# TestPrReview reuses T's helpers only; T's own tests (FE-type rules) must not rerun under the pr-review type.
for _n in [n for n in dir(T) if n.startswith("test_") and n not in vars(TestPrReview)]:
    setattr(TestPrReview, _n, None)


class TestEnvLedger(unittest.TestCase):
    """_check_done_after resolves the ledger like task.py: $LAIATH_SUBTASKS_FILE wins, else task_dir/subtasks.json."""

    ENDED = "2026-10-01T12:30:00+00:00"
    SINCE = datetime.fromisoformat("2026-10-01T12:00:00+00:00")

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.td = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        old = os.environ.pop("LAIATH_SUBTASKS_FILE", None)

        def restore():
            if old is None:
                os.environ.pop("LAIATH_SUBTASKS_FILE", None)
            else:
                os.environ["LAIATH_SUBTASKS_FILE"] = old

        self.addCleanup(restore)

    def write_ledger(self, path, with_check):
        items = {}
        if with_check:
            items["t3"] = {"owner": "check", "status": "completed", "ended_at": self.ENDED,
                           "evidence": f"auto: check a1 returned verdict=clear gate {HEAD[:12]}"}
        Path(path).write_text(json.dumps({"next_id": 9, "items": items}))

    def done(self):
        return hook._check_done_after(self.td, self.SINCE, HEAD)

    def test_env_ledger_check_done(self):
        env_file = self.td / "env-subtasks.json"
        self.write_ledger(env_file, True)
        os.environ["LAIATH_SUBTASKS_FILE"] = str(env_file)
        self.assertTrue(self.done())

    def test_task_ledger_without_env(self):
        self.write_ledger(self.td / "subtasks.json", True)
        self.assertTrue(self.done())

    def test_env_ledger_wins_over_task_file(self):
        env_file = self.td / "env-subtasks.json"
        self.write_ledger(env_file, False)
        self.write_ledger(self.td / "subtasks.json", True)
        os.environ["LAIATH_SUBTASKS_FILE"] = str(env_file)
        self.assertFalse(self.done())

    def test_env_set_missing_file_no_fallback(self):
        self.write_ledger(self.td / "subtasks.json", True)
        os.environ["LAIATH_SUBTASKS_FILE"] = str(self.td / "no-such-subtasks.json")
        self.assertFalse(self.done())


class RegisteredInterpreter(unittest.TestCase):
    """HG-020: run the hook as .claude/settings.json registers it (`python -I -S`: no site-packages, so no PyYAML)
    on a scratch project; an FL / DL testset gets no repo-ult demand, a heavy one too while repo_ult.REPO_ULT_SKIPPED is True.
    The real module runs with RESULT_GATE_SKIPPED=True (not patchable here), so setup_task writes gate_clear False:
    the hook then blocks in both skip and non-skip modes."""

    def setUp(self):
        import shutil
        import subprocess
        self.sp = subprocess
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        real_scripts = Path(HERE).resolve().parents[2] / ".laiath" / "scripts"
        scripts = self.root / ".laiath" / "scripts"
        shutil.copytree(real_scripts / "common", scripts / "common", ignore=shutil.ignore_patterns("__pycache__"))
        for f in ("check_verdict.py", "repo_ult.py", "task_types.py", "task_base.py"):  # task_base: imported by check_verdict (task isolation)
            shutil.copy2(real_scripts / f, scripts / f)
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(git + ["commit", "-q", "--allow-empty", "-m", "x"], cwd=self.root, check=True)
        self.head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True,
                                   text=True, check=True).stdout.strip()
        self.td = self.root / ".laiath" / "tasks" / "t1"
        self.td.mkdir(parents=True)
        (self.root / ".laiath" / ".current-task").write_text(".laiath/tasks/t1", encoding="utf-8")
        (self.td / "subtasks.json").write_text(json.dumps({"next_id": 1, "items": {}}))

    def setup_task(self, task_type, lite):
        (self.td / "validation-testset.yaml").write_text(f"task_type: [{task_type}]\ncases: []\n", encoding="utf-8")
        (self.td / "validation-status.json").write_text(json.dumps(
            {"head_commit": self.head, "summary": {"gate_ready": True, "gate_clear": False, "lite": lite}}))
        (self.td / ".check-gate-blocks.json").unlink(missing_ok=True)

    def run_registered(self):
        # HOOK-CHANGE-TRIAGE 2026-12-22 task-isolation: verdict: TEST-WRONG (a session id in the env selects the session pointer; this temp repo binds the legacy .current-task)
        drop = ("LAIATH_SUBTASKS_FILE", "LAIATH_HOOK_DETAIL_INLINE", "CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")
        env = {k: v for k, v in os.environ.items() if k not in drop}
        env.update({"CLAUDE_PROJECT_DIR": str(self.root), "LAIATH_HEADLESS_GOAL": "1"})
        r = self.sp.run([sys.executable, "-I", "-S", os.path.abspath(MODULE_PATH)], cwd=self.root, env=env,
                        input=json.dumps({"hook_event_name": "Stop"}), capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def test_yaml_not_importable_under_registration(self):
        r = self.sp.run([sys.executable, "-I", "-S", "-c", "import yaml"], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)  # the premise of HG-020: a YAML-based lite check is always False here

    def test_lite_testset_no_repo_ult_demand(self):
        for tt in ("FL", "DL"):
            self.setup_task(tt, tt)
            out = self.run_registered()
            self.assertEqual(out["decision"], "block", tt)
            self.assertNotIn("REPO-ULT:", out["reason"], tt)
            self.assertNotIn("repo-ult+", out["reason"], tt)
            self.assertNotIn("CHECK-MODE: gate", out["reason"], tt)

    # HOOK-CHANGE-TRIAGE 2026-12-18 task 12-18-skip-repo-ult: repo-ult is skipped by default; verdict: TEST-WRONG
    def test_heavy_testset_no_repo_ult_while_skipped(self):
        self.setup_task("FE", None)
        out = self.run_registered()
        self.assertEqual(out["decision"], "block")
        self.assertNotIn("REPO-ULT:", out["reason"])
        self.assertNotIn("repo-ult+", out["reason"])


if __name__ == "__main__":
    unittest.main()
