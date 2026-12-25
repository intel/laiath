#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Test the path-class taxonomy in task.py::_touched_files_for_task and
_is_metadata_path. Metadata (task.json, journal, runtime state) must be
excluded; implementation (.laiath/scripts, .claude/hooks, .laiath/workflow
.md, etc.) must be included.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Import the filter helpers directly.
TESTS_DIR = str(Path(__file__).resolve().parent.parent)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import REPO_ROOT  # noqa: E402

sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
from task import _is_metadata_path, _METADATA_PREFIXES  # type: ignore


def expect(cond: bool, msg: str) -> None:
    print(("PASS: " if cond else "FAIL: ") + msg)
    if not cond:
        sys.exit(1)


# Metadata paths (must be excluded)
METADATA_EXAMPLES = [
    ".laiath/tasks/04-18-foo/task.json",
    ".laiath/tasks/04-18-foo/prd.md",
    ".laiath/tasks/04-18-foo/acceptance.md",
    ".laiath/tasks/04-18-foo/plan.md",
    ".laiath/tasks/04-18-foo/implement.jsonl",
    ".laiath/tasks/04-18-foo/check.jsonl",
    ".laiath/tasks/archive/2026-04/foo/task.json",
    ".laiath/workspace/<dev>/knowledge-skill-usage-log.md",
    ".laiath/workspace/claude-agent/index.md",
    ".laiath/.current-task",
    ".laiath/.ralph-state.json",
    ".laiath/.step-audit-state.json",
    ".laiath/.audit-loop-state.json",
    ".claude/hooks/__pycache__/task.cpython-314.pyc",
]

# Implementation paths (must be included)
IMPL_EXAMPLES = [
    ".laiath/scripts/task.py",
    ".laiath/scripts/common/git_context.py",
    ".laiath/scripts/subtasks.py",
    ".laiath/workflow.md",
    ".laiath/docs/design/dynamic-test-selector.md",
    ".claude/commands/laiath/finish-work.md",
    ".laiath/docs/design/audit-loop-and-pipeline-polish.md",
    ".claude/hooks/audit-loop-enforcer.py",
    ".claude/hooks/stop-audit-enforcer.py",
    ".claude/hooks/post-task-done-audit-reminder.py",
    ".claude/commands/laiath/task-design-doc.md",
    ".claude/agents/task-done-audit.md",
    ".claude/settings.json",
    "laiath/crates/laiath-core/src/model/forward.rs",
    "laiath/crates/laiath-kernels/sycl/gpu_runtime.cpp",
    "docs/architecture/authoritative-architecture.md",
    "docs/architecture/capability-gates.md",
]


for p in METADATA_EXAMPLES:
    expect(_is_metadata_path(p), f"metadata excluded: {p}")

for p in IMPL_EXAMPLES:
    expect(not _is_metadata_path(p), f"implementation included: {p}")


# End-to-end smoke: build a tiny git repo, write a commit that touches both
# metadata and implementation paths, run design-scaffold, verify touched_files.
def run_e2e() -> None:
    root = tempfile.mkdtemp(prefix="touched-files-test-")
    try:
        def sh(*args: str, check: bool = True) -> subprocess.CompletedProcess:
            return subprocess.run(args, cwd=root, check=check, capture_output=True, text=True)

        sh("git", "init", "-q")
        sh("git", "config", "user.email", "test@example.com")
        sh("git", "config", "user.name", "Test")

        # Layout: a task dir, a harness file, an inference file, and a task.json.
        for rel in (
            ".laiath/tasks/04-18-mytask/task.json",
            ".laiath/scripts/task.py",
            "laiath/crates/foo/src/main.rs",
            ".claude/hooks/my-hook.py",
        ):
            full = Path(root) / rel
            full.parent.mkdir(parents=True, exist_ok=True)
            if rel.endswith("task.json"):
                full.write_text(
                    '{"id":"mytask","name":"mytask","title":"T","status":"completed",'
                    '"createdAt":"2026-04-18","children":[],"parent":null}',
                    encoding="utf-8",
                )
            else:
                full.write_text("# stub\n", encoding="utf-8")

        sh("git", "add", "-A")
        sh("git", "-c", "commit.gpgsign=false", "commit", "-m",
           "mytask: initial — touches metadata and impl",
           "--no-verify")

        task_py = os.path.join(REPO_ROOT, ".laiath", "scripts", "task.py")
        r = subprocess.run(
            [sys.executable, task_py, "design-scaffold", "mytask"],
            cwd=root, capture_output=True, text=True,
        )
        if r.returncode != 0:
            print(f"FAIL: e2e scaffold exit {r.returncode}: {r.stderr}", file=sys.stderr)
            sys.exit(1)

        import json as _json
        scaffold = _json.loads(r.stdout)
        touched = scaffold["touched_files"]

        expect(".laiath/scripts/task.py" in touched,
               "e2e: .laiath/scripts/ impl file included")
        expect(".claude/hooks/my-hook.py" in touched,
               "e2e: .claude/hooks/ impl file included")
        expect("laiath/crates/foo/src/main.rs" in touched,
               "e2e: laiath impl file included")
        expect(".laiath/tasks/04-18-mytask/task.json" not in touched,
               "e2e: task.json metadata EXCLUDED")

        expect(scaffold["is_harness_task"] is True,
               f"e2e: is_harness_task=True (got {scaffold['is_harness_task']}, "
               f"touched={touched})")
        # Current contract: design doc is always co-located with the task
        # (suggested_paths.design_doc); is_harness_task is informational only
        # and no longer routes to a separate long-form directory.
        paths = scaffold["suggested_paths"]
        expect("long_form" not in paths,
               f"e2e: legacy long_form key not emitted (got {sorted(paths)})")
        expect(scaffold["task_dir"] == ".laiath/tasks/04-18-mytask",
               f"e2e: task_dir resolved (got {scaffold['task_dir']})")
        expect(paths.get("design_doc") == ".laiath/tasks/04-18-mytask/design-doc.md",
               f"e2e: design_doc co-located with task (got {paths.get('design_doc')})")
        expect(scaffold["touched_files_empty"] is False,
               "e2e: touched_files_empty=False")

    finally:
        import shutil
        shutil.rmtree(root, ignore_errors=True)


run_e2e()
print("\nALL TESTS PASSED")
