#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Two concurrent sessions never see each other's current-task pointer (`.claude/hooks/_task_pointer.py`).

Run with:
    python3 .claude/hooks/tests/core_gates/test_task_pointer_isolation.py -v
"""
# HOOK-CHANGE-TRIAGE 2026-12-21: new test_task_pointer_isolation.py, no older assertion changed; verdict: ADDED;
# evidence: task 12-21-task-isolation-worktree plan.md API contract.
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
import importlib.util
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
HOOKS = os.path.dirname(os.path.dirname(HERE))
if HOOKS not in sys.path:
    sys.path.insert(0, HOOKS)

import _task_pointer as TP  # noqa: E402


def _load_session_start():
    spec = importlib.util.spec_from_file_location("session_start_under_test", os.path.join(HOOKS, "session-start.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Base(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.pop(k, None) for k in
                       ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID", "LAIATH_HEADLESS_GOAL")}
        # temp root under the checkout's .laiath/tmp (scratch rule)
        root = os.path.abspath(os.path.join(HOOKS, "..", "..", ".laiath", "tmp"))
        os.makedirs(root, exist_ok=True)
        self.td = tempfile.TemporaryDirectory(dir=root)
        self.root = self.td.name
        os.makedirs(os.path.join(self.root, ".laiath", ".sessions"))
        TP.set_payload(None)

    def tearDown(self):
        TP.set_payload(None)
        self.td.cleanup()
        for k, v in self._saved.items():
            if v is not None:
                os.environ[k] = v

    def put(self, sid, task):
        with open(os.path.join(self.root, ".laiath", ".sessions", TP._safe(sid) + ".task"), "w") as f:
            f.write(task)

    def legacy(self, task):
        with open(os.path.join(self.root, ".laiath", ".current-task"), "w") as f:
            f.write(task)


class TestResolution(Base):
    def test_two_sessions_resolve_own_task(self):
        self.put("A", ".laiath/tasks/taskA")
        self.put("B", ".laiath/tasks/taskB")
        # HOOK-CHANGE-TRIAGE 2026-12-21: session-scoped task pointer resolution; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_task_pointer.py; action: coverage added with the commit.
        self.assertEqual(TP.read_current_task(self.root, {"session_id": "A"}), ".laiath/tasks/taskA")
        self.assertEqual(TP.read_current_task(self.root, {"session_id": "B"}), ".laiath/tasks/taskB")

    def test_known_sid_never_inherits_legacy(self):
        self.legacy(".laiath/tasks/other")
        self.assertIsNone(TP.read_current_task(self.root, {"session_id": "C"}))
        # positive control: without a sid the legacy file is used
        self.assertEqual(TP.read_current_task(self.root, {}), ".laiath/tasks/other")

    def test_no_sid_reads_legacy(self):
        self.legacy(".laiath/tasks/x")
        # HOOK-CHANGE-TRIAGE 2026-12-21: session-scoped task pointer resolution; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_task_pointer.py; action: coverage added with the commit.
        self.assertEqual(TP.read_current_task(self.root), ".laiath/tasks/x")

    def test_env_single_value(self):
        self.put("E", ".laiath/tasks/env")
        os.environ["CLAUDE_CODE_SESSION_ID"] = "E"
        self.assertEqual(TP.read_current_task(self.root), ".laiath/tasks/env")
        os.environ["CLAUDE_SESSION_ID"] = "F"   # two distinct values: unknown sid
        self.assertIsNone(TP.session_id())

    def test_sidechain_uses_parent_sid(self):
        self.put("PARENT", ".laiath/tasks/p")
        pl = {"session_id": "child", "agent_transcript_path": "/x/PARENT/subagents/agent-1.jsonl"}
        # HOOK-CHANGE-TRIAGE 2026-12-21: session-scoped task pointer resolution; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_task_pointer.py; action: coverage added with the commit.
        self.assertEqual(TP.read_current_task(self.root, pl), ".laiath/tasks/p")

    def test_set_payload_for_deep_helpers(self):
        self.put("A", ".laiath/tasks/a")
        TP.set_payload({"session_id": "A"})
        self.assertEqual(TP.read_current_task(self.root), ".laiath/tasks/a")

    def test_headless_falls_back_to_legacy(self):
        self.legacy(".laiath/tasks/h")
        os.environ["LAIATH_HEADLESS_GOAL"] = "1"
        # HOOK-CHANGE-TRIAGE 2026-12-21: session-scoped task pointer resolution; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_task_pointer.py; action: coverage added with the commit.
        self.assertEqual(TP.read_current_task(self.root, {"session_id": "Z"}), ".laiath/tasks/h")

    def test_strict_absent_raises(self):
        with self.assertRaises(FileNotFoundError):
            TP.read_pointer_strict(self.root, {"session_id": "nope"})

    def test_safe_sid(self):
        self.assertEqual(TP._safe("a/b..c"), "a_b__c")


class TestSessionStart(Base):
    def test_startup_clears_only_own(self):
        self.put("A", ".laiath/tasks/a")
        self.put("B", ".laiath/tasks/b")
        self.legacy(".laiath/tasks/leg")
        ss = _load_session_start()
        ss._PAYLOAD = {"session_id": "B"}
        ss._clear_stale_current_task(__import__("pathlib").Path(self.root) / ".laiath", "startup")
        # HOOK-CHANGE-TRIAGE 2026-12-21: session-scoped task pointer resolution; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_task_pointer.py; action: coverage added with the commit.
        self.assertIsNone(TP.read_current_task(self.root, {"session_id": "B"}))
        self.assertEqual(TP.read_current_task(self.root, {"session_id": "A"}), ".laiath/tasks/a")
        self.assertEqual(TP.read_current_task(self.root, {}), ".laiath/tasks/leg")

    def test_compact_keeps_own(self):
        self.put("A", ".laiath/tasks/a")
        ss = _load_session_start()
        ss._PAYLOAD = {"session_id": "A"}
        ss._clear_stale_current_task(__import__("pathlib").Path(self.root) / ".laiath", "compact")
        # HOOK-CHANGE-TRIAGE 2026-12-21: session-scoped task pointer resolution; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_task_pointer.py; action: coverage added with the commit.
        self.assertEqual(TP.read_current_task(self.root, {"session_id": "A"}), ".laiath/tasks/a")

    def test_sweep_stale(self):
        self.put("old", ".laiath/tasks/o")
        self.put("new", ".laiath/tasks/n")
        old = os.path.join(self.root, ".laiath", ".sessions", "old.task")
        t = time.time() - 30 * 86400
        os.utime(old, (t, t))
        TP.sweep_stale(self.root)
        self.assertFalse(os.path.exists(old))
        self.assertIsNotNone(TP.read_current_task(self.root, {"session_id": "new"}))


    def test_sweep_stale_covers_audit_and_ralph_state(self):
        t = time.time() - 30 * 86400
        files = {}
        for d in (".audit-loop-state", ".ralph-state"):
            os.makedirs(os.path.join(self.root, ".laiath", d))
            for n in ("old", "new"):
                p = os.path.join(self.root, ".laiath", d, n + ".json")
                open(p, "w").write("{}")
                files[(d, n)] = p
            os.utime(files[(d, "old")], (t, t))
        TP.sweep_stale(self.root)
        # HOOK-CHANGE-TRIAGE 2026-12-21: sweep covers per-sid loop state; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_task_pointer.py sweep_stale; action: coverage added with the commit.
        for d in (".audit-loop-state", ".ralph-state"):
            self.assertFalse(os.path.exists(files[(d, "old")]))
            self.assertTrue(os.path.exists(files[(d, "new")]))


class TestHookHelpers(Base):
    def test_no_pointer_hint_lists_active_tasks_and_never_binds(self):
        # HOOK-CHANGE-TRIAGE 2026-12-21: new test for the SessionStart no-pointer hint; verdict: ADDED
        import json
        ss = _load_session_start()
        for name, st in (("open1", "in_progress"), ("done1", "completed")):
            d = os.path.join(self.root, ".laiath", "tasks", name)
            os.makedirs(d)
            with open(os.path.join(d, "task.json"), "w", encoding="utf-8") as f:
                json.dump({"status": st}, f)
        TP.set_payload({"session_id": "Z"})
        ss._PAYLOAD = {"session_id": "Z"}
        out = ss._get_task_status(Path(self.root, ".laiath"))
        # HOOK-CHANGE-TRIAGE 2026-12-21: session-scoped task pointer resolution; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_task_pointer.py; action: coverage added with the commit.
        self.assertIn("NO ACTIVE TASK", out)
        self.assertIn("task.py start", out)
        self.assertIn("open1", out)
        self.assertNotIn("done1", out)
        self.assertIsNone(TP.read_current_task(self.root, {"session_id": "Z"}))  # hint never binds

    def test_option_pipeline_active_task_dir(self):
        import _option_pipeline as L
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "a"))
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "b"))
        self.put("A", ".laiath/tasks/a")
        self.put("B", ".laiath/tasks/b")
        TP.set_payload({"session_id": "A"})
        # HOOK-CHANGE-TRIAGE 2026-12-21: session-scoped task pointer resolution; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_task_pointer.py; action: coverage added with the commit.
        self.assertTrue(L.active_task_dir(self.root).endswith(os.path.join("tasks", "a")))
        TP.set_payload({"session_id": "B"})
        self.assertTrue(L.active_task_dir(self.root).endswith(os.path.join("tasks", "b")))
        TP.set_payload({"session_id": "C"})
        self.assertIsNone(L.active_task_dir(self.root))

    def test_claim_step_pointer_text(self):
        import _claim_step as ST
        self.put("A", ".laiath/tasks/a")
        TP.set_payload({"session_id": "A"})
        # HOOK-CHANGE-TRIAGE 2026-12-21: session-scoped task pointer resolution; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_task_pointer.py; action: coverage added with the commit.
        self.assertEqual(ST._pointer_text(self.root), ".laiath/tasks/a")
        TP.set_payload({"session_id": "C"})
        with self.assertRaises(FileNotFoundError):
            ST._pointer_text(self.root)


class ResumeAndSid(Base):
    def _task(self, name, rows=(), wt=None):
        import json
        td = os.path.join(self.root, ".laiath", "tasks", name)
        os.makedirs(td, exist_ok=True)
        meta = {"worktree": wt} if wt else {}
        with open(os.path.join(td, "task.json"), "w") as f:
            json.dump({"name": name, "title": name, "status": "in_progress", "meta": meta}, f)
        if rows:
            with open(os.path.join(td, "session-log.jsonl"), "w") as f:
                f.write("".join(json.dumps(r) + "\n" for r in rows))
        return td

    def test_candidates_rank_same_cwd_first_and_flag_live_holder(self):
        now = time.time()
        iso = lambda t: time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(t))
        self._task("newer", [{"sid": "S1", "at": iso(now - 7200), "cwd": "/elsewhere"}])
        self._task("here", [{"sid": "S2", "at": iso(now - 86400), "cwd": self.root}])
        self._task("never-bound")  # no log, no worktree: not a candidate
        self.put("liveholder", ".laiath/tasks/newer")
        rows = TP.resume_candidates(self.root, cwd=self.root, my_sid="me", now=now)
        names = [r["task"] for r in rows]
        # HOOK-CHANGE-TRIAGE 2026-12-21: resume candidates / payload-vs-env sid; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_task_pointer.py; action: coverage added with the commit.
        self.assertEqual(names, ["here", "newer"])
        self.assertTrue(rows[0]["same_cwd"])
        self.assertTrue(rows[1]["live"] and rows[1]["last_sid"] == "liveholder")
        self.assertFalse(rows[0]["live"])
        self.assertIsNone(TP.read_current_task(self.root, {"session_id": "me"}))  # listing never binds

    def test_no_pointer_hint_names_resume_and_top3(self):
        ss = _load_session_start()
        now = time.time()
        for i in range(5):
            self._task("t%d" % i, [{"sid": "S%d" % i, "at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(now - 100 * i)),
                                    "cwd": "/x"}])
        ss._PAYLOAD = {"session_id": "fresh"}
        out = ss._no_pointer_hint(__import__("pathlib").Path(self.root) / ".laiath")
        # HOOK-CHANGE-TRIAGE 2026-12-21: resume candidates / payload-vs-env sid; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_task_pointer.py; action: coverage added with the commit.
        self.assertIn("task.py resume", out)
        self.assertEqual(out.count("- t"), 3)
        self.assertIsNone(TP.read_current_task(self.root, {"session_id": "fresh"}))

    def test_payload_sid_and_env_sid_resolve_same_file(self):
        self.put("same-sid", ".laiath/tasks/a")
        by_payload = TP.read_current_task(self.root, {"session_id": "same-sid"})
        os.environ["CLAUDE_CODE_SESSION_ID"] = "same-sid"
        try:
            by_env = TP.read_current_task(self.root, None)
            path_env = TP.pointer_path(self.root, None)
        finally:
            os.environ.pop("CLAUDE_CODE_SESSION_ID", None)
        path_payload = TP.pointer_path(self.root, {"session_id": "same-sid"})
        # HOOK-CHANGE-TRIAGE 2026-12-21: resume candidates / payload-vs-env sid; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_task_pointer.py; action: coverage added with the commit.
        self.assertEqual(by_payload, by_env)
        self.assertEqual(path_env, path_payload)

    def test_option_pipeline_set_payload_selects_session(self):
        import _option_pipeline as L
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "a"))
        self.put("A", ".laiath/tasks/a")
        with open(os.path.join(self.root, ".laiath", ".current-task"), "w") as f:
            f.write(".laiath/tasks/legacy")
        L.set_payload({"session_id": "A"})
        try:
            got = L._pointer_ref(self.root)
            other = L._pointer_ref(self.root, {"session_id": "B"})
        finally:
            L.set_payload(None)
        # HOOK-CHANGE-TRIAGE 2026-12-21: resume candidates / payload-vs-env sid; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/_task_pointer.py; action: coverage added with the commit.
        self.assertEqual(got, ".laiath/tasks/a")
        self.assertIsNone(other)  # a known sid never reads the legacy file


class WP12PayloadBinding(Base):
    """Second audit: every hook that reads the pointer resolves the payload's session, not another session's."""

    def _src(self, name):
        with open(os.path.join(HOOKS, name), encoding="utf-8") as f:
            return f.read()

    def _main_body(self, name):
        src = self._src(name)
        return src[src.index("\ndef main("):]

    def test_stop_gate_sets_payload_before_scan_denies(self):
        # HOOK-CHANGE-TRIAGE 2026-12-21: stop-gate resolved the pointer without the payload; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/stop-gate.py main.
        body = self._main_body("stop-gate.py")
        self.assertIn("L.set_payload(payload)", body)
        self.assertLess(body.index("L.set_payload(payload)"), body.index("_scan_denies(L, sid)"))

    def test_option_pipeline_auq_sets_payload_before_pointer_read(self):
        # HOOK-CHANGE-TRIAGE 2026-12-21: option-pipeline-auq read the pointer without the payload; verdict: ADDED; evidence: .claude/hooks/option-pipeline-auq.py main.
        src = self._src("option-pipeline-auq.py")
        body = self._main_body("option-pipeline-auq.py")
        self.assertIn("L.set_payload(payload)", body)
        self.assertLess(body.index("L.set_payload(payload)"), body.index("_headless_context("))
        self.assertIn("def _headless_context", src)

    def test_stop_gate_scan_denies_task_is_payload_session_task(self):
        import _option_pipeline as L
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "a"))
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "b"))
        self.put("A", ".laiath/tasks/a")
        self.put("B", ".laiath/tasks/b")
        self.legacy(".laiath/tasks/b")
        try:
            L.set_payload({"session_id": "A"})
            # HOOK-CHANGE-TRIAGE 2026-12-21: session-scoped task pointer resolution; verdict: ADDED; evidence: .claude/hooks/_option_pipeline.py set_payload.
            self.assertTrue(L.active_task_dir(self.root).endswith(os.path.join("tasks", "a")))
        finally:
            L.set_payload(None)

    def test_hook_errors_log_path_uses_payload_session(self):
        import _hook_errors as HE
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "a"))
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "b"))
        self.put("A", ".laiath/tasks/a")
        self.put("B", ".laiath/tasks/b")
        saved = {k: os.environ.pop(k, None) for k in ("LAIATH_HOOK_ERROR_LOG", "PYTEST_CURRENT_TEST", "CLAUDE_PROJECT_DIR")}
        os.environ["CLAUDE_PROJECT_DIR"] = self.root
        try:
            # HOOK-CHANGE-TRIAGE 2026-12-21: hook-errors log followed the global/env pointer; verdict: ADDED; evidence: .claude/hooks/_hook_errors.py log_path.
            p = HE.log_path({"session_id": "A"})
            self.assertTrue(p.replace("\\", "/").endswith(".laiath/tasks/a/hook-errors.jsonl"), p)
            p2 = HE.log_path({"session_id": "B"})
            self.assertTrue(p2.replace("\\", "/").endswith(".laiath/tasks/b/hook-errors.jsonl"), p2)
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None)
                if v is not None:
                    os.environ[k] = v

    def test_plan_write_gate_maps_primary_absolute_tasks_path(self):
        # HOOK-CHANGE-TRIAGE 2026-12-21: a write through the primary checkout's absolute tasks path hit escapes-root; verdict: ADDED; evidence: .claude/hooks/plan-write-gate.py _resolve_keep_tasks.
        spec = importlib.util.spec_from_file_location("pwg_under_test", os.path.join(HOOKS, "plan-write-gate.py"))
        pwg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pwg)
        primary = Path(self.root, "primary").resolve()
        (primary / ".laiath" / "tasks" / "t1").mkdir(parents=True)
        wt = Path(self.root, "wt").resolve()
        (wt / ".laiath").mkdir(parents=True)
        os.symlink(str(primary / ".laiath" / "tasks"), str(wt / ".laiath" / "tasks"))
        via_primary = primary / ".laiath" / "tasks" / "t1" / "plan.md"
        got = pwg._resolve_keep_tasks(via_primary, wt)
        # HOOK-CHANGE-TRIAGE 2026-12-21: assertions of the new primary-absolute-path test; verdict: ADDED; evidence: .claude/hooks/plan-write-gate.py _resolve_keep_tasks.
        self.assertEqual(got.relative_to(wt).as_posix(), ".laiath/tasks/t1/plan.md")
        # a path outside the tasks real target still resolves outside the worktree
        other = primary / "elsewhere.md"
        self.assertRaises(ValueError, lambda: pwg._resolve_keep_tasks(other, wt).relative_to(wt))


if __name__ == "__main__":
    unittest.main()
