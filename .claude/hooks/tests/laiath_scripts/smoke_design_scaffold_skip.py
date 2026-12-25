#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Quick regression test for SKIP_DESIGN_DOC gate in task.py design-scaffold."""
import os, json, shutil, subprocess, sys, tempfile

PY = sys.executable
TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import REPO_ROOT  # noqa: E402

TASK_PY = os.path.join(REPO_ROOT, ".laiath", "scripts", "task.py")


def run_case(desc_value: str, use_force: bool) -> tuple[int, str]:
    root = tempfile.mkdtemp(prefix="design-scaffold-test-")
    try:
        os.makedirs(os.path.join(root, ".laiath", "tasks", "dummy"))
        tj = {
            "id": "dummy", "name": "dummy", "title": "Test",
            "description": desc_value, "status": "completed",
            "children": [], "parent": None, "createdAt": "2026-04-18",
        }
        with open(os.path.join(root, ".laiath", "tasks", "dummy", "task.json"), "w") as f:
            json.dump(tj, f)
        subprocess.run(["git", "init", "-q"], cwd=root, check=False)
        args = [PY, TASK_PY, "design-scaffold", "dummy"]
        if use_force:
            args.append("--force")
        r = subprocess.run(args, cwd=root, capture_output=True, text=True)
        return r.returncode, r.stderr + r.stdout
    finally:
        shutil.rmtree(root, ignore_errors=True)


def expect(cond, msg):
    print(("PASS" if cond else "FAIL") + ": " + msg)
    if not cond:
        sys.exit(1)


rc, out = run_case("please SKIP_DESIGN_DOC here", use_force=False)
expect(rc == 1, "SKIP marker -> refuse (exit 1)")
expect("SKIP_DESIGN_DOC" in out, "refusal mentions marker")

rc, out = run_case("please SKIP_DESIGN_DOC here", use_force=True)
expect(rc == 0, "SKIP marker + --force -> proceed (exit 0)")
expect('"suggested_paths"' in out, "scaffold JSON emitted with --force")

rc, out = run_case("no marker here", use_force=False)
expect(rc == 0, "no marker -> proceed (exit 0)")

print("\nALL TESTS PASSED")
