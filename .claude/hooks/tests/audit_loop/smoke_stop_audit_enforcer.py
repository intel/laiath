#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Smoke tests for stop-audit-enforcer.py. Run directly; exits non-zero on failure.

Run with:
    python3 .claude/hooks/tests/audit_loop/smoke_stop_audit_enforcer.py
    python3 .claude/hooks/tests/run_tests.py --file audit_loop/smoke_stop_audit_enforcer.py

No external dependencies -- stdlib only.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

HOOK = Path(HOOKS_DIR) / "stop-audit-enforcer.py"
PY = os.environ.get("PYTHON", sys.executable)


def _run(transcript_entries: list[dict], stop_hook_active: bool = False,
         env_extra: dict | None = None) -> tuple[int, str, str]:
    """Write a fake transcript JSONL, invoke the hook, return (rc, stdout, stderr)."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False, encoding="utf-8"
    ) as f:
        for e in transcript_entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
        transcript_path = f.name

    payload = {
        "hook_event_name": "Stop",
        "session_id": "test",
        "transcript_path": transcript_path,
        "cwd": str(Path(HERE).parent.parent),
        "stop_hook_active": stop_hook_active,
    }
    env = os.environ.copy()
    # Isolate from the caller: no headless / skip bypass, and an empty project dir so
    # `_research_task` never reads the checkout's `.current-task`.
    env.pop("LAIATH_HEADLESS_GOAL", None)
    env.pop("SKIP_DONE_AUDIT", None)
    project_dir = tempfile.mkdtemp()
    env["CLAUDE_PROJECT_DIR"] = project_dir
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [PY, str(HOOK)],
        input=json.dumps(payload),
        capture_output=True, text=True, env=env, encoding="utf-8",
    )
    shutil.rmtree(project_dir, ignore_errors=True)
    try:
        os.unlink(transcript_path)
    except OSError:
        pass
    return proc.returncode, proc.stdout, proc.stderr


def _assistant(text: str) -> dict:
    return {"type": "assistant", "message": {"role": "assistant",
            "content": [{"type": "text", "text": text}]}}


def _user(text: str) -> dict:
    return {"type": "user", "message": {"role": "user",
            "content": [{"type": "text", "text": text}]}}


def _tool_use_agent(subagent_type: str) -> dict:
    return {"type": "assistant", "message": {"role": "assistant",
            "content": [{"type": "tool_use", "name": "Agent",
                         "input": {"subagent_type": subagent_type,
                                   "description": "x", "prompt": "x"}}]}}


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS: {msg}")


def main() -> None:
    # Case 1: done-claim, no audit -> should BLOCK.
    rc, out, err = _run([
        _user("请检查并收尾"),
        _assistant("All P1-P5 implemented. Nothing to complete. The work has already shipped."),
    ])
    expect(rc == 0, "case1: hook exits 0 (block is via stdout JSON)")
    expect('"decision": "block"' in out or '"decision":"block"' in out,
           "case1: output contains block decision")
    expect("task-done-audit" in out, "case1: reason mentions task-done-audit")

    # Case 2: done-claim but audit was invoked recently -> do NOT block.
    rc, out, err = _run([
        _user("做 audit"),
        _tool_use_agent("task-done-audit"),
        _assistant("Verdict: PASS. Task is complete."),
    ])
    expect(rc == 0, "case2: rc==0")
    expect(out.strip() == "", f"case2: no block output (got: {out!r})")

    # Case 3: status question, no done-claim -> do NOT block.
    rc, out, err = _run([
        _user("what's the status?"),
        _assistant("Branch is post_phase_check. Working tree clean. See report at X."),
    ])
    expect(rc == 0, "case3: rc==0")
    expect(out.strip() == "", f"case3: no block (got: {out!r})")

    # Case 4: stop_hook_active=True (loop prevention) -> never block.
    rc, out, err = _run([
        _user("go"),
        _assistant("Nothing to complete. All done."),
    ], stop_hook_active=True)
    expect(rc == 0, "case4: rc==0")
    expect(out.strip() == "", f"case4: no block when stop_hook_active (got: {out!r})")

    # Case 5: user asks status question, agent truthfully says nothing to do -> SKIP.
    rc, out, err = _run([
        _user("just checking status SKIP_DONE_AUDIT"),
        _assistant("Nothing to complete. Already shipped."),
    ])
    expect(rc == 0, "case5: rc==0")
    expect(out.strip() == "", f"case5: SKIP_DONE_AUDIT bypass (got: {out!r})")

    # Case 6: env var bypass.
    rc, out, err = _run([
        _user("go"),
        _assistant("All done. Task finished."),
    ], env_extra={"SKIP_DONE_AUDIT": "1"})
    expect(rc == 0, "case6: rc==0")
    expect(out.strip() == "", f"case6: env bypass (got: {out!r})")

    # Case 7: Chinese done-claim, no audit -> BLOCK.
    rc, out, err = _run([
        _user("检查完成"),
        _assistant("已完成,没什么要做的。"),
    ])
    expect(rc == 0, "case7: rc==0")
    expect('"decision": "block"' in out or '"decision":"block"' in out,
           f"case7: Chinese done-claim blocks (got: {out!r})")

    # Case 8: assistant says "complete" but only as part of unrelated phrase.
    # "completely" / "completion of" should NOT trigger.
    rc, out, err = _run([
        _user("explain"),
        _assistant("This function completely replaces the old handler. "
                   "The completion of the form requires three fields."),
    ])
    expect(rc == 0, "case8: rc==0")
    expect(out.strip() == "", f"case8: 'completely'/'completion' should NOT trigger (got: {out!r})")

    # Case 9: audit-relay guard — assistant mentions task-done-audit literally,
    # so "verdict: PASS" in same reply is a relay not a claim. No block.
    rc, out, err = _run([
        _user("做完audit了吗"),
        _assistant("The task-done-audit subagent just ran. Verdict: PASS. "
                   "Three gaps were mentioned but all deferred."),
    ])
    expect(rc == 0, "case9: rc==0")
    expect(out.strip() == "",
           f"case9: task-done-audit mention in reply bypasses (got: {out!r})")

    # Cases 10-40: whole-task claims block, sub-step / in-progress / conditional replies pass.
    # (n, label, reply, expect_block)
    rows = [
        (10, "sub-step-build-ult", "Build+ULT 已完成，下一步 smoke。", False),
        (11, "sub-step-scope", "范围分析已完成，等待 plan 返回。", False),
        (12, "sub-step-t17", "t17 已完成，后台还有 2 个 implement 在跑。", False),
        (13, "subtask-and-future", "子任务已完成；等 WP 全部完成后再跑 smoke。", False),
        (14, "dropped-zh", "smoke 结束了，搞定了 lint，已经搞定 V01；日志已归档。", False),
        (15, "dropped-en", "check verdict: PASS. PR #12 already merged; WP2 already done, next: smoke.", False),
        (16, "whole-zh-1", "任务已完成。", True),
        (17, "whole-zh-next-step", "全部完成了，下一步可以创建 PR。", True),
        (18, "whole-zh-2", "所有工作已完成，任务已归档。", True),
        (19, "whole-en", "The task is complete. The work has already shipped.", True),
        (20, "whole-zh-le", "任务完成了", True),
        # Relay guard through its natural trigger: same claim with / without the literal.
        (21, "relay-guard-audit", "task-done-audit 返回 PASS，任务已完成。", False),
        (22, "relay-guard-control", "审计返回 PASS，任务已完成。", True),
        (23, "negated-mei", "还没全部完成，WP3 还在跑。", False),
        (24, "negated-wei", "尚未全部完成，等 runner 返回。", False),
        (25, "conditional-zai", "等 WP 全部完成再跑 smoke。", False),
        (26, "conditional-qian", "全部完成前不要 push。", False),
        (27, "conditional-task-le", "等任务完成了再跑 full。", False),
        (28, "counted-task", "3 个任务已完成，还有 2 个在后台跑。", False),
        (29, "qualified-task", "后台任务已完成，接下来派 check。", False),
        (30, "counted-all", "34 项全部完成，还剩 2 项。", False),
        (31, "en-named-substep", "WP1 implementation is complete; next: Build+ULT.", False),
        (32, "en-all-done-with", "All done with smoke, full is running in the background.", False),
        (33, "whole-zh-changes", "改动已全部完成。", True),
        (34, "whole-zh-work", "这次的工作已完成。", True),
        (35, "whole-zh-pr-work", "PR 已创建，工作已完成。", True),
        (36, "whole-zh-ledger", "账本 t1 到 t37 全部完成，t8 是取消的。", True),
        (37, "whole-zh-benci", "本次任务已完成。", True),
        (38, "whole-zh-cici", "此次任务已完成", True),
        (39, "whole-zh-dou", "任务都已完成", True),
        (40, "zh-audit-name", "任务完成审计在后台跑。", False),
    ]
    for n, label, reply, expect_block in rows:
        rc, out, err = _run([_user("go on"), _assistant(reply)])
        if expect_block:
            ok = rc == 0 and ('"decision": "block"' in out or '"decision":"block"' in out)
        else:
            ok = rc == 0 and out.strip() == ""
        expect(ok, f"case{n}: {label} {'block' if expect_block else 'no block'} (got: {out!r})")

    # Case 41: status-only turn with >=1 read-only tool call (Read/Grep/Glob) and 0 mutating/Bash/Agent calls -> no block.
    rc, out, err = _run([
        _user("what is the status of the current task?"),
        {"type": "assistant", "message": {"role": "assistant",
         "content": [{"type": "tool_use", "name": "Read", "input": {"file_path": "README.md"}}]}},
        _assistant("Status check: the task is complete and nothing to do remains."),
    ])
    expect(rc == 0 and out.strip() == "", f"case41: read-only status turn exempted (got: {out!r})")

    # Case 42 (guard): turn with Edit + Read and done-claim -> still BLOCKS.
    rc, out, err = _run([
        _user("finish the edit"),
        {"type": "assistant", "message": {"role": "assistant",
         "content": [{"type": "tool_use", "name": "Read", "input": {"file_path": "README.md"}},
                     {"type": "tool_use", "name": "Edit", "input": {"file_path": "README.md"}}]}},
        _assistant("The task is complete."),
    ])
    expect(rc == 0 and ('"decision": "block"' in out or '"decision":"block"' in out),
           f"case42: mutating turn still blocks (got: {out!r})")

    # Case 43 (guard): turn with Bash + Read and done-claim -> still BLOCKS.
    rc, out, err = _run([
        _user("run build"),
        {"type": "assistant", "message": {"role": "assistant",
         "content": [{"type": "tool_use", "name": "Read", "input": {"file_path": "README.md"}},
                     {"type": "tool_use", "name": "Bash", "input": {"command": "pytest"}}]}},
        _assistant("The task is complete."),
    ])
    expect(rc == 0 and ('"decision": "block"' in out or '"decision":"block"' in out),
           f"case43: Bash turn still blocks (got: {out!r})")

    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
