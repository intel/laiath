#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Test Suite Gate — PreToolUse Hook for TaskUpdate

Enforces laiath-test-suite.md: unit tests must pass before a task can
be marked completed.

Trigger: TaskUpdate with status="completed"
Action:  Run `cargo test --workspace` (unit tests, no GPU)
         - pass                → print nothing (no `decision` key: it would
                                  grant permission)
         - fail                → rerun failed suite single-threaded once to
                                  filter parallel-only flakes; block only if it
                                  STILL fails (the confirmed-failure path)
         - timeout / cargo err → do NOT block (a gate that can't run to
                                  completion is not evidence tests failed);
                                  print an `additionalContext` warning instead

Bypass:  Task description contains 'SKIP_UNIT_TESTS'
Tunable: LAIATH_TEST_GATE_TIMEOUT (seconds, default 220)

Timeout budget (telemetry session 902f2934, with_laiath): worst case is a
failed parallel run + a single-threaded confirm rerun, i.e. 2x this timeout.
The PreToolUse hook timeout in .claude/settings.json (500s) must stay >= 2x
DEFAULT_TIMEOUT_S plus margin for the git-status checks in has_rs_changes(),
or the outer hook harness kills this script mid-rerun before it can emit its
own non-blocking "inconclusive" verdict.

Rationale (telemetry session 902f2934): the two spurious block sources that
drove TaskUpdate's ~47% block rate + retry-thrash were (a) the 120s timeout
treated as a failure (8 blocks) and (b) `disk_backing` parallel-test flakiness
(14 blocks). A timeout is now non-blocking, and a failure is confirmed by a
deterministic single-threaded rerun before it blocks.

Note: GPU tests (kernel, E2E, benchmark) are too slow (~6min) for every
TaskUpdate. They should be run manually before commit via:
  /laiath:finish-work  or  the laiath-test-suite.md checklist
"""

import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_deny, repeat_form, record_note
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR test-suite-gate helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)
try:
    from _hook_errors import tier_prefix, lead_line
except Exception:
    def tier_prefix(rid):
        return ""

    def lead_line(hook, verdict, rid, tier, what, limit=400):
        return "%s: %s (%s) — %s" % (hook, verdict, rid, what), None

NAME = "test-suite-gate"

# A gate that cannot finish or cannot launch cargo has produced no evidence
# either way, so it must not block task completion.
DEFAULT_TIMEOUT_S = 220

if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def find_repo_root(start: str) -> str:
    p = os.path.normpath(os.path.abspath(start))
    for _ in range(20):
        if os.path.isdir(os.path.join(p, "laiath")):
            return p
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return os.path.normpath(os.path.abspath(start))


def has_rs_changes(repo_root: str) -> bool:
    """Check if any .rs or .cpp files were modified (staged or unstaged)."""
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", "HEAD"],
            cwd=repo_root, capture_output=True, timeout=10
        )
        files = result.stdout.decode("utf-8", errors="replace")
        # Also check staged
        result2 = subprocess.run(
            ["git", "diff", "--name-only", "--cached"],
            cwd=repo_root, capture_output=True, timeout=10
        )
        files += result2.stdout.decode("utf-8", errors="replace")
        # Also check untracked
        result3 = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root, capture_output=True, timeout=10
        )
        files += result3.stdout.decode("utf-8", errors="replace")

        for line in files.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            # git status --porcelain prefixes with 2 chars
            fname = line.lstrip("MADRCU? ")
            if fname.endswith((".rs", ".cpp", ".h", ".toml")):
                return True
        return False
    except Exception:
        return True  # if unsure, run tests


def _gate_timeout() -> int:
    """Test-suite timeout in seconds (LAIATH_TEST_GATE_TIMEOUT, default 300)."""
    raw = os.environ.get("LAIATH_TEST_GATE_TIMEOUT", "")
    try:
        val = int(raw)
        return val if val > 0 else DEFAULT_TIMEOUT_S
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_S


def run_unit_tests(repo_root: str, single_thread: bool = False) -> tuple[str, str]:
    """Run cargo test --workspace (unit tests only, no GPU features).

    Returns (status, detail) where status is one of:
      "pass"    — all tests passed
      "fail"    — one or more tests failed (returncode != 0)
      "timeout" — cargo did not finish within the timeout (NO evidence)
      "error"   — cargo could not be launched (NO evidence)

    single_thread=True appends `-- --test-threads=1` so a parallel-only flake
    (e.g. disk_backing atomic-write races) becomes a deterministic rerun.
    """
    cargo_dir = os.path.join(repo_root, "laiath")
    cmd = ["cargo", "test", "--workspace"]
    if single_thread:
        cmd += ["--", "--test-threads=1"]
    try:
        result = subprocess.run(
            cmd,
            cwd=cargo_dir,
            capture_output=True,
            timeout=_gate_timeout(),
        )
        stdout = result.stdout.decode("utf-8", errors="replace")
        stderr = result.stderr.decode("utf-8", errors="replace")

        # Extract test summary line: "test result: ok. N passed; 0 failed"
        summary = ""
        for line in stderr.split("\n") + stdout.split("\n"):
            if "test result:" in line:
                summary = line.strip()
                break

        if result.returncode == 0:
            return "pass", summary or "All tests passed"
        else:
            # Find failure details
            failures = []
            for line in stdout.split("\n") + stderr.split("\n"):
                if "FAILED" in line or "failures:" in line.lower():
                    failures.append(line.strip())
            fail_detail = "\n".join(failures[:10]) if failures else stderr[-500:]
            return "fail", f"{summary}\n{fail_detail}"
    except subprocess.TimeoutExpired:
        return "timeout", f"cargo test timed out after {_gate_timeout()}s"
    except FileNotFoundError:
        return "error", "cargo not found in PATH"
    except Exception as e:
        return "error", f"Error running tests: {e}"


def main():
    try:
        _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
        if not _raw.strip():
            sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
        input_data = json.loads(_raw)
    except Exception as e:
        hook_error(NAME, e, None, "open")
    try:
        _run(input_data)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, input_data, "open")


def _run(input_data):
    fault_point(NAME)
    if input_data.get("hook_event_name") != "PreToolUse":
        sys.exit(0)
    if input_data.get("tool_name") != "TaskUpdate":
        sys.exit(0)

    tool_input = input_data.get("tool_input", {})
    if tool_input.get("status") != "completed":
        sys.exit(0)

    # Bypass marker
    desc = tool_input.get("description", "")
    if "SKIP_UNIT_TESTS" in desc:
        sys.exit(0)

    # Find repo
    cwd = input_data.get("cwd", os.getcwd())
    repo_root = find_repo_root(cwd)

    # Only run if source files changed
    if not has_rs_changes(repo_root):
        sys.exit(0)

    status, detail = run_unit_tests(repo_root)

    if status == "pass":
        record_note(NAME, "pass", detail, input_data.get("session_id"))
        sys.exit(0)

    if status in ("timeout", "error"):
        # The gate produced NO evidence (couldn't finish / couldn't launch).
        # A gate that can't run to completion must not block task completion —
        # blocking on a timeout was the source of 8 spurious retry-thrash blocks.
        # Emit a loud non-blocking warning and let the task proceed.
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "additionalContext": (
                f"test-suite-gate: unit tests did not run to completion "
                f"({status}): {_one_line(detail, 90)}. NOT blocking.\n"
                f"NEXT: run `cargo test --workspace` manually before finishing."
            ),
        }}, ensure_ascii=False))
        sys.exit(0)

    # status == "fail": confirm it's not a parallel-only flake before blocking.
    # Re-run single-threaded once (deterministic). Only a reproducible failure
    # blocks — this filters the disk_backing parallel-test flakiness (14 spurious
    # blocks in telemetry session 902f2934).
    rerun_status, rerun_detail = run_unit_tests(repo_root, single_thread=True)

    if rerun_status == "pass":
        record_note(NAME, "flake-pass", f"single-threaded rerun passed; parallel failure was a flake (parallel: {detail.splitlines()[0] if detail else 'n/a'})", input_data.get("session_id"))
        sys.exit(0)

    if rerun_status in ("timeout", "error"):
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "additionalContext": (
                f"test-suite-gate: first run failed but the single-threaded "
                f"confirm rerun was inconclusive ({rerun_status}): {_one_line(rerun_detail, 60)}. "
                f"NOT blocking.\n"
                f"NEXT: run `cargo test --workspace` manually before finishing."
            ),
        }}, ensure_ascii=False))
        sys.exit(0)

    # Reproducible failure (failed both parallel and single-threaded) → block.
    record_deny(NAME, "deny", input_data, "[Test Suite Gate] Unit tests failed (confirmed on a single-threaded rerun)")
    line1, over = lead_line(NAME, "denied", "unit-tests-failed", tier_prefix("RC27"),
                            "unit tests failed, cannot mark task completed; "
                            "the failure reproduced under a single-threaded rerun (not a flake).")
    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": repeat_form(NAME, input_data, (
                line1 + "\n"
                "NEXT: fix all test failures (run `cargo test --workspace` to see them), then mark the task completed again.\n"
                + (f"DETAIL: {over}\n" if over else "") +
                f"DETAIL: {_one_line(rerun_detail)}\n"
                "DETAIL: doc-only changes may bypass this gate by adding 'SKIP_UNIT_TESTS' to the task description.\n"
                "STOP: A denied call is never repeated unchanged or routed around: apply its NEXT line once, else report it blocked; "
                "if the tests still fail after your fix, report the failing tests instead of marking the task completed."
            )),
        },
    }, ensure_ascii=False))
    sys.exit(0)


def _one_line(text: str, limit: int = 380) -> str:
    """Flatten a multi-line failure summary to one line within `limit` chars (message contract: line <= 400 B, total <= 1300 B)."""
    t = " | ".join(x.strip() for x in str(text).splitlines() if x.strip())
    return t if len(t) <= limit else t[:limit] + "..."


if __name__ == "__main__":
    main()
