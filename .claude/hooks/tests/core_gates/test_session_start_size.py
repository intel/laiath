#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Decoupled SessionStart & subagent context size budgets:
- session-start.py stays <= 8,500 chars / bytes with all operational blocks
- inject-workflow-context.py stays <= 8,500 chars (<= 9,500 B), emits <workflow> + <enable-flow> + <skill-index>
- inject-guidelines-context.py stays <= 6,000 chars, silent when no spec index exists
- .laiath/context-types.json has zero `full: true` entries and every rendered slice is <= 7,500 chars
- inject-subtasks-ledger.py caps open rows at 25 and total output at <= 6,000 chars
- inject-subagent-context.py uses existing fallback checklists and enforces 12K per-file / 32K total caps

Run with:
    python3 .claude/hooks/tests/core_gates/test_session_start_size.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_session_start_size.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

SESSION_MAX_CHARS = 8500
SESSION_MAX_BYTES = 8500
WORKFLOW_MAX_CHARS = 8500
WORKFLOW_MAX_BYTES = 9500
GUIDELINES_MAX_CHARS = 6000
SLICE_MAX_CHARS = 7500
# Growth of workflow.md or the startup slice must fail here before the size gate starts dropping sections.
# 1000 was the target; the startup slice plus enable-flow and skill-index leave about 400 today.
WORKFLOW_HEADROOM_CHARS = 400
DROPPED_MARK = "[inject-workflow-context] section dropped:"
SUBTASKS_MAX_CHARS = 6000
TASK = ".laiath/tasks/11-07-heavy"


def hook_path(root: str, name: str) -> str:
    """Path of hook `name` inside a project root built by `_tree` (shared by the digest tests)."""
    return os.path.join(root, ".claude", "hooks", name)


def _tree(tmp: str) -> str:
    """A project root holding decoupled hooks (from snapshot) and live `.laiath/` (no tasks)."""
    root = os.path.join(tmp, "proj")
    hooks_dst = os.path.join(root, ".claude", "hooks")
    os.makedirs(hooks_dst)
    for fname in (
        "_sidechain.py",
        "_agent_types.py",
        "session-start.py",
        "inject-workflow-context.py",
        "inject-workflow-digest.py",
        "inject-guidelines-context.py",
        "inject-subtasks-ledger.py",
        "inject-subagent-context.py",
        "claim_schema.json",
        # HOOK-CHANGE-TRIAGE 2026-12-21 test_session_start_size.py: the copied hooks import these for the session-scoped pointer; verdict: TEST-WRONG
        "_task_pointer.py",
        "_safe_io.py",
    ):
        src = os.path.join(HOOKS_DIR, fname)
        if os.path.isfile(src):
            shutil.copy2(src, hooks_dst)
    shutil.copytree(
        os.path.join(REPO_ROOT, ".laiath"),
        os.path.join(root, ".laiath"),
        ignore=shutil.ignore_patterns(
            "tasks", "__pycache__", "tests", "telemetry", "tmp",
            ".option-pipeline", ".claim-ledger", ".current-task", ".sessions",
        ),
    )
    os.makedirs(os.path.join(root, ".harness"))
    with open(os.path.join(root, ".harness", "INDEX.md"), "w", encoding="utf-8") as fh:
        fh.write("# Non-kernel skill index\n")
    with open(os.path.join(root, ".harness", "INDEX-kernel.md"), "w", encoding="utf-8") as fh:
        fh.write("# Kernel skill index\n")
    return root


def _run_hook(root: str, hook_name: str, source: str = "startup", path_prepend: str = "") -> str:
    env = os.environ.copy()
    if path_prepend:
        env["PATH"] = path_prepend + os.pathsep + env.get("PATH", "")
    for k in ("CLAUDE_NON_INTERACTIVE", "OPENCODE_NON_INTERACTIVE"):
        env.pop(k, None)
    env["LAIATH_HEADLESS_GOAL"] = "1"
    env["CLAUDE_PROJECT_DIR"] = root
    r = subprocess.run(
        [sys.executable, "-I", "-S", hook_path(root, hook_name)],
        input=json.dumps({"source": source}),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=root,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr
    if not r.stdout.strip():
        return ""
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]


def _heavy(root: str) -> None:
    d = os.path.join(root, TASK)
    os.makedirs(d)
    with open(os.path.join(d, "task.json"), "w", encoding="utf-8") as f:
        json.dump({"status": "in_progress", "meta": {"task_type": "model-enable"}}, f)
    with open(os.path.join(root, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
        f.write(TASK)


def _typed(root: str, task_type: str) -> None:
    d = os.path.join(root, TASK)
    os.makedirs(d)
    with open(os.path.join(d, "task.json"), "w", encoding="utf-8") as f:
        json.dump({"status": "in_progress", "meta": {"task_type": task_type}}, f)
    with open(os.path.join(root, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
        f.write(TASK)


def _block(ctx: str, tag: str) -> str:
    return ctx.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]


class SessionStartSize(unittest.TestCase):
    def test_no_task_start_fits_each_hook_budget_and_points_to_the_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp)
            op_ctx = _run_hook(root, "session-start.py")
            wf_ctx = _run_hook(root, "inject-workflow-context.py")
            digest = _run_hook(root, "inject-workflow-digest.py")
        self.assertLessEqual(len(op_ctx), SESSION_MAX_CHARS)
        self.assertLessEqual(len(op_ctx.encode("utf-8")), SESSION_MAX_BYTES)
        self.assertLessEqual(len(wf_ctx), WORKFLOW_MAX_CHARS)
        self.assertLessEqual(len(wf_ctx.encode("utf-8")), WORKFLOW_MAX_BYTES)
        # HOOK-CHANGE-TRIAGE 2026-12-22 dropping a section is a failure, not an accepted outcome; verdict: ADDED.
        self.assertNotIn(DROPPED_MARK, wf_ctx)
        self.assertLessEqual(len(wf_ctx), WORKFLOW_MAX_CHARS - WORKFLOW_HEADROOM_CHARS)
        wf = _block(wf_ctx, "workflow")
        self.assertIn("context_load.py more", wf)
        # HOOK-CHANGE-TRIAGE 2026-12-22 the digest block names the flow; the workflow block carries only the startup slice; verdict: TEST-WRONG.
        self.assertIn('context_load.py more "Task Development Flow"', digest)
        self.assertNotIn("### Task Development Flow", wf)
        self.assertIn("### Rule 1", wf)
        ef = _block(wf_ctx, "enable-flow")
        self.assertNotIn("section dropped", ef)
        self.assertIn("S1 platform profile", ef)
        self.assertIn("stage_io.py order --brief", ef)
        si = _block(wf_ctx, "skill-index")
        self.assertIn(".harness/INDEX.md", si)
        self.assertIn(".harness/INDEX-kernel.md", si)

    def test_heavy_task_start_fits_the_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp)
            _heavy(root)
            op_ctx = _run_hook(root, "session-start.py", "compact")
            wf_ctx = _run_hook(root, "inject-workflow-context.py", "compact")
        self.assertLessEqual(len(op_ctx), SESSION_MAX_CHARS)
        self.assertLessEqual(len(wf_ctx), WORKFLOW_MAX_CHARS)
        self.assertLessEqual(len(wf_ctx.encode("utf-8")), WORKFLOW_MAX_BYTES)
        # HOOK-CHANGE-TRIAGE 2026-12-22 dropping a section is a failure at a heavy start too; verdict: ADDED.
        self.assertNotIn(DROPPED_MARK, wf_ctx)
        self.assertLessEqual(len(wf_ctx), WORKFLOW_MAX_CHARS - WORKFLOW_HEADROOM_CHARS)
        self.assertIn("context_load.py more", _block(wf_ctx, "workflow"))
        self.assertIn("<enable-flow>", wf_ctx)

    def test_pr_review_task_start_fits_the_budget_and_renders_its_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp)
            _typed(root, "pr-review")
            wf_ctx = _run_hook(root, "inject-workflow-context.py", "compact")
        self.assertLessEqual(len(wf_ctx), WORKFLOW_MAX_CHARS)
        self.assertLessEqual(len(wf_ctx.encode("utf-8")), WORKFLOW_MAX_BYTES)
        wf = _block(wf_ctx, "workflow")
        self.assertIn("(pr-review task", wf)
        self.assertIn("## Workflow Overview", wf)
        self.assertIn("### Rule 1", wf)

    def test_all_context_types_omit_full_true_and_render_within_7500_chars(self):
        ct_path = os.path.join(REPO_ROOT, ".laiath", "context-types.json")
        with open(ct_path, encoding="utf-8") as fh:
            ct = json.load(fh)
        types = ct.get("types", {})
        self.assertGreaterEqual(len(types), 8)
        cl = os.path.join(REPO_ROOT, ".laiath", "scripts", "context_load.py")
        for name, cfg in types.items():
            self.assertFalse(cfg.get("full"), f"{name} still has full:true")
            r = subprocess.run(
                [sys.executable, cl, "render", name, "--state-dir", os.path.join(REPO_ROOT, ".laiath")],
                capture_output=True, text=True, encoding="utf-8", timeout=60,
            )
            self.assertEqual(r.returncode, 0, (name, r.stderr))
            self.assertLessEqual(len(r.stdout), SLICE_MAX_CHARS, (name, len(r.stdout)))

    def test_absent_spec_leaves_no_dead_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp)
            op_ctx = _run_hook(root, "session-start.py")
            gl_ctx = _run_hook(root, "inject-guidelines-context.py")
        self.assertNotIn("<instructions>", op_ctx)
        self.assertNotIn("<guidelines>", op_ctx)
        self.assertEqual(gl_ctx, "")
        ready = _block(op_ctx, "ready")
        self.assertNotIn("<instructions>", ready)
        self.assertNotIn("Step 4", ready)

    def test_present_spec_is_kept_and_oversized_guidelines_capped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp)
            os.makedirs(os.path.join(root, ".laiath", "spec", "backend"))
            with open(os.path.join(root, ".laiath", "spec", "backend", "index.md"), "w", encoding="utf-8") as f:
                f.write("SPEC-MARKER")
            op_ctx = _run_hook(root, "session-start.py")
            gl_ctx = _run_hook(root, "inject-guidelines-context.py")
            self.assertNotIn("<instructions>", op_ctx)
            self.assertIn("SPEC-MARKER", _block(gl_ctx, "guidelines"))
            self.assertLessEqual(len(gl_ctx), GUIDELINES_MAX_CHARS)

            # Oversized spec index falls back to pointer under 6,000 chars
            with open(os.path.join(root, ".laiath", "spec", "backend", "index.md"), "w", encoding="utf-8") as f:
                f.write("HUGE-SPEC-LINE\n" * 600)
            gl_big = _run_hook(root, "inject-guidelines-context.py")
            self.assertLessEqual(len(gl_big), GUIDELINES_MAX_CHARS)
            self.assertIn(".laiath/spec/backend/index.md", _block(gl_big, "guidelines"))

    def test_workflow_size_gate_drops_oversized_body_and_keeps_pointer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp)
            with open(os.path.join(root, ".laiath", "workflow.md"), "w", encoding="utf-8") as f:
                f.write("filler line of workflow text\n" * 2500)
            wf_ctx = _run_hook(root, "inject-workflow-context.py")
            op_ctx = _run_hook(root, "session-start.py")
        self.assertLessEqual(len(wf_ctx), WORKFLOW_MAX_CHARS)
        self.assertLessEqual(len(wf_ctx.encode("utf-8")), WORKFLOW_MAX_BYTES)
        wf = _block(wf_ctx, "workflow")
        self.assertNotIn("filler line", wf)
        self.assertIn("WORKFLOW_CONTEXT_MAX_CHARS", wf)
        self.assertRegex(wf, r"the joined context was \d+ chars, over WORKFLOW_CONTEXT_MAX_CHARS \(8500\)")
        self.assertIn("Read .laiath/workflow.md", wf)
        # HOOK-CHANGE-TRIAGE hook-message-contract: verdict: TEST-WRONG: "preflight-check" removed from the always-present tags: the block is absent when nothing is missing; evidence: session-start.py main.
        for tag in ("current-state", "task-status", "ready"):
            self.assertIn(f"<{tag}>", op_ctx)

    def test_ready_block_keeps_workflow_line_count_and_reread_guidance(self):
        with tempfile.TemporaryDirectory() as tmp:
            op_ctx = _run_hook(_tree(tmp), "session-start.py")
        ready = _block(op_ctx, "ready")
        # HOOK-CHANGE-TRIAGE hook-message-contract: verdict: TEST-WRONG: was "Context loaded (current state"; the ready line is now "Context is loaded (current state); do not re-read it."; evidence: session-start.py _ready_block.
        self.assertIn("Context is loaded (current state", ready)
        self.assertIn("workflow.md:", ready)
        self.assertIn("ends with </workflow>", ready)

    def test_subtasks_ledger_hook_caps_rows_and_chars(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp)
            items = {}
            for i in range(1, 45):
                sid = f"S-{i:02d}"
                items[sid] = {
                    "id": sid,
                    "title": f"Subtask item {i:02d} " + ("detail " * 18),
                    "status": "pending",
                    "parent": None,
                    "deps": [],
                    "notes": "",
                }
            ledger = os.path.join(tmp, "subtasks.json")
            with open(ledger, "w", encoding="utf-8") as fh:
                json.dump({"schema": "laiath.subtasks/v1", "order": list(items.keys()), "items": items}, fh)
            env = os.environ.copy()
            env["CLAUDE_PROJECT_DIR"] = root
            env["LAIATH_SUBTASKS_FILE"] = ledger
            r = subprocess.run(
                [sys.executable, "-I", "-S", os.path.join(root, ".claude", "hooks", "inject-subtasks-ledger.py")],
                input="{}", capture_output=True, text=True, encoding="utf-8", env=env, cwd=root, timeout=60,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            ctx = json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]
            self.assertLessEqual(len(ctx), SUBTASKS_MAX_CHARS)
            self.assertIn("more open subtasks; run python .laiath/scripts/subtasks.py summary", ctx)

    def test_inject_subagent_context_fallbacks_and_caps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp)
            os.makedirs(os.path.join(root, ".git"))
            cmd_dir = os.path.join(root, ".claude", "commands", "laiath")
            os.makedirs(cmd_dir)
            with open(os.path.join(cmd_dir, "finish-work.md"), "w", encoding="utf-8") as fh:
                fh.write("FINISH-WORK-CHECKLIST")
            with open(os.path.join(cmd_dir, "code-review.md"), "w", encoding="utf-8") as fh:
                fh.write("CODE-REVIEW-CHECKLIST")
            tdir = os.path.join(root, TASK)
            os.makedirs(tdir)
            with open(os.path.join(tdir, "task.json"), "w", encoding="utf-8") as fh:
                json.dump({"status": "in_progress"}, fh)
            with open(os.path.join(root, ".laiath", ".current-task"), "w", encoding="utf-8") as fh:
                fh.write(TASK)

            # 1) Check fallback loads finish-work.md + code-review.md (no missing check-cross-layer.md)
            payload_check = {
                "tool_name": "Agent",
                "cwd": root,
                "tool_input": {"subagent_type": "check", "prompt": "Verify changes"},
            }
            r1 = subprocess.run(
                [sys.executable, "-I", "-S", os.path.join(root, ".claude", "hooks", "inject-subagent-context.py")],
                input=json.dumps(payload_check), capture_output=True, text=True, encoding="utf-8", cwd=root, timeout=60,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            p1 = json.loads(r1.stdout)["hookSpecificOutput"]["updatedInput"]["prompt"]
            self.assertIn("FINISH-WORK-CHECKLIST", p1)
            self.assertIn("CODE-REVIEW-CHECKLIST", p1)
            self.assertNotIn("check-cross-layer.md", p1)

            # 2) Oversized files enforce 12,000-char per-file cap and 32,000-char total inline cap
            spec_rows = []
            for idx in range(4):
                rel = f"docs/spec_{idx}.md"
                full_p = os.path.join(root, rel)
                os.makedirs(os.path.dirname(full_p), exist_ok=True)
                with open(full_p, "w", encoding="utf-8") as fh:
                    fh.write(f"SPEC-{idx}-" + ("X" * 16000))
                spec_rows.append(json.dumps({"file": rel, "reason": "test"}))
            with open(os.path.join(tdir, "implement.jsonl"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(spec_rows) + "\n")
            payload_impl = {
                "tool_name": "Agent",
                "cwd": root,
                "tool_input": {"subagent_type": "implement", "prompt": "Build feature"},
            }
            r2 = subprocess.run(
                [sys.executable, "-I", "-S", os.path.join(root, ".claude", "hooks", "inject-subagent-context.py")],
                input=json.dumps(payload_impl), capture_output=True, text=True, encoding="utf-8", cwd=root, timeout=60,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            p2 = json.loads(r2.stdout)["hookSpecificOutput"]["updatedInput"]["prompt"]
            self.assertIn("[Truncated at 12,000 chars — Read docs/spec_0.md directly if needed]", p2)
            self.assertIn("Inline budget 32,000 chars reached — Read docs/spec_3.md", p2)
            # HOOK-CHANGE-TRIAGE 2026-12-22 the implement prompt header was reworded from "All the information you need" to an
            # advisory starting-set line; failure was the old split string; verdict: TEST-WRONG (the cap check is unchanged).
            ctx_body = p2.split("## Your Context\n\nA starting set of context has been prepared for you (search and load further repo docs as the task needs):\n\n", 1)[1].split("\n\n---\n\n## Your Task", 1)[0]
            self.assertLessEqual(len(ctx_body), 32000)


class SessionStartMachineNote(unittest.TestCase):
    """`<machine-notes>` appears only when the box's `tail` is uutils (a fake `tail` heads PATH)."""

    def _ctx(self, version_line: str) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp)
            bindir = os.path.join(tmp, "fakebin")
            os.makedirs(bindir)
            fake = os.path.join(bindir, "tail")
            with open(fake, "w", encoding="utf-8", newline="\n") as f:
                f.write("#!/bin/sh\necho '%s'\n" % version_line)
            os.chmod(fake, 0o755)
            return _run_hook(root, "session-start.py", path_prepend=bindir)

    @unittest.skipIf(os.name == "nt", "fake tail is a POSIX shell script")
    def test_uutils_tail_adds_the_machine_notes_block(self):
        ctx = self._ctx("tail (uutils coreutils) 0.8.0")
        block = _block(ctx, "machine-notes")
        self.assertIn("uutils", block)
        self.assertIn("tail -n N", block)

    @unittest.skipIf(os.name == "nt", "fake tail is a POSIX shell script")
    def test_gnu_tail_adds_no_machine_notes_block(self):
        self.assertNotIn("<machine-notes>", self._ctx("tail (GNU coreutils) 9.7"))


class SessionStartGrepNote(unittest.TestCase):
    # HOOK-CHANGE-TRIAGE hook-message-contract: verdict: TEST-WRONG: the <grep-note> block is dropped on purpose (CLAUDE.md environment bullet owns the ugrep rule); this pins its absence even with ugrep on PATH.

    @unittest.skipIf(os.name == "nt", "fake ugrep is a POSIX shell script")
    def test_ugrep_on_path_adds_no_grep_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp)
            bindir = os.path.join(tmp, "fakebin")
            os.makedirs(bindir)
            fake = os.path.join(bindir, "ugrep")
            with open(fake, "w", encoding="utf-8", newline="\n") as f:
                f.write("#!/bin/sh\nexit 0\n")
            os.chmod(fake, 0o755)
            ctx = _run_hook(root, "session-start.py", path_prepend=bindir)
        # HOOK-CHANGE-TRIAGE hook-message-contract: session-start.py no longer builds a <grep-note> block, even with a fake ugrep first on PATH;
        # failure was "<grep-note> expected when ugrep is on PATH"; verdict: TEST-WRONG;
        # evidence: the ugrep rule now lives in the CLAUDE.md environment bullet (search tips), so no hook output carries it; action: assertion inverted to NotIn.
        self.assertNotIn("<grep-note>", ctx)


if __name__ == "__main__":
    unittest.main()
