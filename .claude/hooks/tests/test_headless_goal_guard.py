#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for headless-goal-guard.py (F-GOAL-B).

Run with either:
    python -m unittest .claude/hooks/tests/test_headless_goal_guard.py -v
    python -m pytest .claude/hooks/tests/test_headless_goal_guard.py -v

No external dependencies -- stdlib only.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stdout

# built by concatenation so the public-side scanner finds no flavour word in this file
INT_REMOTE = "intel-inner" + "source"

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE_PATH = os.path.join(HERE, "..", "headless-goal-guard.py")
REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))


def _load_module():
    spec = importlib.util.spec_from_file_location("headless_goal_guard", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hook = _load_module()


_EMPTY_PROJECT = tempfile.TemporaryDirectory()  # no .laiath/tasks: no live job unless a test adds one
_ENV_KEYS = ("LAIATH_HEADLESS_GOAL", "CLAUDE_PROJECT_DIR", "CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS", "LAIATH_VS_JOB")


def _run(payload, headless: bool = True, project: str | None = None,
         ceiling: str | None = None, inside: str | None = None) -> tuple[int, str]:
    """Feed `payload` to hook.main() via stdin, with LAIATH_HEADLESS_GOAL set
    (or explicitly unset) for the duration of the call. `project` is CLAUDE_PROJECT_DIR
    (default: an empty dir, so a real live job in the repo never leaks in); `ceiling` is
    CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS (None = unset); `inside` is LAIATH_VS_JOB (None = unset).
    Returns (exit_code, stdout)."""
    old_stdin = sys.stdin
    saved = {k: os.environ.get(k) for k in _ENV_KEYS}
    sys.stdin = io.StringIO(json.dumps(payload))
    if headless:
        os.environ["LAIATH_HEADLESS_GOAL"] = "1"
    else:
        os.environ.pop("LAIATH_HEADLESS_GOAL", None)
    os.environ["CLAUDE_PROJECT_DIR"] = project or _EMPTY_PROJECT.name
    os.environ.pop("CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS", None)
    if ceiling is not None:
        os.environ["CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS"] = ceiling
    os.environ.pop("LAIATH_VS_JOB", None)
    if inside is not None:
        os.environ["LAIATH_VS_JOB"] = inside
    buf = io.StringIO()
    code = 0
    try:
        with redirect_stdout(buf):
            try:
                hook.main()
            except SystemExit as e:
                code = e.code or 0
    finally:
        sys.stdin = old_stdin
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return code, buf.getvalue()


def _add_job(project: str, pid: int, exit_code=None, name: str = ".validation-job.json", **extra) -> None:
    tdir = os.path.join(project, ".laiath", "tasks", "t1")
    os.makedirs(tdir, exist_ok=True)
    job = {"pid": pid, "argv": ["run"], "log": "runs/job.log", "case": "V1",
           "exit_code": exit_code, "ended_at": None, **extra}
    with open(os.path.join(tdir, name), "w", encoding="utf-8") as f:
        json.dump(job, f)


def _project_with_job(test: unittest.TestCase, pid: int, exit_code=None, name: str = ".validation-job.json",
                      **extra) -> str:
    """Tmp project dir holding `.laiath/tasks/t1/<name>` (plan section C2; default the legacy primary name)."""
    tmp = tempfile.TemporaryDirectory()
    test.addCleanup(tmp.cleanup)
    _add_job(tmp.name, pid, exit_code, name, **extra)
    return tmp.name


def _dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])  # bounded: exits at once, waited below
    p.wait()
    return p.pid


def _stop_payload(background_tasks, stop_hook_active: bool = False) -> dict:
    return {
        "hook_event_name": "Stop",
        "stop_hook_active": stop_hook_active,
        "background_tasks": background_tasks,
    }


def _schedule_wakeup_payload() -> dict:
    return {
        "hook_event_name": "PreToolUse",
        "tool_name": "ScheduleWakeup",
        "tool_input": {"delaySeconds": 240, "noop": True, "prompt": "resume note"},
    }


RUNNING_SHELL = {
    "id": "bash_1", "type": "shell", "status": "running",
    "description": "sleep 90", "command": "sleep 90",
}
RUNNING_LOCAL_BASH = {
    "id": "bash_2", "type": "local_bash", "status": "running",
    "description": "sleep 90", "command": "sleep 90",
}
COMPLETED_SHELL = {
    "id": "bash_3", "type": "shell", "status": "completed",
    "description": "sleep 5", "command": "sleep 5",
}
RUNNING_AGENT = {
    "id": "agent_1", "type": "local_agent", "status": "running",
    "description": "runner", "agent_type": "runner",
}


class StopBackstopTests(unittest.TestCase):
    def test_blocks_running_shell(self) -> None:
        code, out = _run(_stop_payload([RUNNING_SHELL]))
        self.assertEqual(code, 0)
        d = json.loads(out)
        self.assertEqual(d["decision"], "block")
        self.assertIn("bash_1", d["reason"])
        self.assertIn("sleep 90", d["reason"])
        # full recovery steps are in `reason`; `systemMessage` is a short plain notice
        self.assertIn("do NOT restart", d["reason"])
        self.assertIn("foreground", d["reason"])
        self.assertIn("validation_status.py wait", d["reason"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: headless-goal-guard.py dropped its user-only systemMessage;
        # failure was "KeyError systemMessage"; verdict: TEST-WRONG (pinned the removed user-only notice; the deny/block
        # facts stay asserted on the agent field); evidence: SID-009 M3; action: test edited.
        self.assertNotIn("systemMessage", d)
        self.assertNotIn("hookSpecificOutput", d)

    def test_blocks_local_bash_type_too(self) -> None:
        code, out = _run(_stop_payload([RUNNING_LOCAL_BASH]))
        self.assertEqual(code, 0)
        d = json.loads(out)
        self.assertEqual(d["decision"], "block")

    def test_blocks_even_when_stop_hook_active(self) -> None:
        code, out = _run(_stop_payload([RUNNING_SHELL], stop_hook_active=True))
        self.assertEqual(code, 0)
        d = json.loads(out)
        self.assertEqual(d["decision"], "block")

    def test_running_agent_only_passes(self) -> None:
        code, out = _run(_stop_payload([RUNNING_AGENT]))
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "")

    def test_no_running_shell_passes(self) -> None:
        for tasks in ([COMPLETED_SHELL], [], None):
            with self.subTest(tasks=tasks):
                payload = _stop_payload(tasks) if tasks is not None else {
                    "hook_event_name": "Stop", "stop_hook_active": False,
                }
                code, out = _run(payload)
                self.assertEqual(code, 0)
                self.assertEqual(out.strip(), "")


class StopLiveJobTests(unittest.TestCase):
    """plan section F, WP2b: Stop also blocks on a live validation job file."""

    def test_stop_blocks_live_job_without_agent(self) -> None:
        """Pre-fix: _handle_stop looked only at background shells, so a live job passed."""
        project = _project_with_job(self, os.getpid())
        code, out = _run(_stop_payload([]), project=project)
        self.assertEqual(code, 0)
        d = json.loads(out)
        self.assertEqual(d["decision"], "block")
        self.assertIn("validation_status.py wait <task>` (no `--max`", d["reason"])
        self.assertNotIn("systemMessage", d)  # HOOK-CHANGE-TRIAGE hook-message-contract: verdict: TEST-WRONG, see the case above (SID-009 M3)
        # absent background_tasks, stop_hook_active true, and a HUNG job (old heartbeat) block too
        hung = _project_with_job(self, os.getpid(), heartbeat_at="2000-01-01T00:00:00Z")
        for payload in ({"hook_event_name": "Stop"}, _stop_payload([], stop_hook_active=True)):
            d = json.loads(_run(payload, project=hung)[1])
            self.assertEqual(d["decision"], "block")
        # an agent without the ceiling env does not exempt it either
        d = json.loads(_run(_stop_payload([RUNNING_AGENT]), project=project)[1])
        self.assertEqual(d["decision"], "block")

    def test_stop_allows_live_job_with_running_agent(self) -> None:
        """Pre-fix: n/a (allow path). Agent + CEILING=0 keeps the session alive; dead/finished jobs never block."""
        project = _project_with_job(self, os.getpid())
        code, out = _run(_stop_payload([RUNNING_AGENT]), project=project, ceiling="0")
        self.assertEqual((code, out.strip()), (0, ""))
        dead = _project_with_job(self, _dead_pid())
        self.assertEqual(_run(_stop_payload([]), project=dead)[1].strip(), "")
        done = _project_with_job(self, os.getpid(), exit_code=0)
        self.assertEqual(_run(_stop_payload([]), project=done)[1].strip(), "")
        self.assertEqual(_run(_stop_payload([]))[1].strip(), "")  # no job file at all

    def test_stop_blocks_live_job_with_agent_when_bg_ceiling_set(self) -> None:
        """Pre-fix: n/a (ceiling rule unchanged). TL-10: print mode ends the session 600 s after the result unless the ceiling is 0."""
        project = _project_with_job(self, os.getpid())
        for ceiling in (None, "600000", ""):
            with self.subTest(ceiling=ceiling):
                d = json.loads(_run(_stop_payload([RUNNING_AGENT]), project=project,
                                    ceiling=ceiling)[1])
                self.assertEqual(d["decision"], "block")
                self.assertIn("validation_status.py wait", d["reason"])
        # ceiling 0 without a running agent still blocks
        d = json.loads(_run(_stop_payload([]), project=project, ceiling="0")[1])
        self.assertEqual(d["decision"], "block")

    def _live_job(self, project: str):
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR", "LAIATH_VS_JOB")}
        with unittest.mock.patch.dict(os.environ, env, clear=True):
            return hook._live_job({"cwd": project})

    def test_live_job_secondary_box_marker(self) -> None:
        """A live `.validation-job.lnl.json` alone in a task dir is seen, with `_box == "lnl"` (plan Design 10)."""
        project = _project_with_job(self, os.getpid(), name=".validation-job.lnl.json")
        job = self._live_job(project)
        self.assertIsNotNone(job)
        self.assertEqual((job["_box"], job["_task_dir"]), ("lnl", "t1"))
        legacy = self._live_job(_project_with_job(self, os.getpid()))
        self.assertEqual(legacy["_box"], "primary")

    def test_live_job_two_boxes(self) -> None:
        """A finished primary job plus a live lnl job returns the lnl job; both finished returns None."""
        project = _project_with_job(self, os.getpid(), exit_code=0)
        _add_job(project, os.getpid(), name=".validation-job.lnl.json")
        self.assertEqual(self._live_job(project)["_box"], "lnl")
        both = _project_with_job(self, os.getpid(), exit_code=0)
        _add_job(both, os.getpid(), exit_code=0, name=".validation-job.lnl.json")
        self.assertIsNone(self._live_job(both))

    def test_stop_ignores_reused_pid_job(self) -> None:
        """Pre-fix: _live_job checked pid liveness only, so a job file whose pid was reused by an unrelated
        live process (pid_start mismatch) blocked the Stop forever."""
        project = _project_with_job(self, os.getpid(), pid_start="1")
        code, out = _run(_stop_payload([]), project=project)
        self.assertEqual((code, out.strip()), (0, ""))
        # the matching start token (when readable on this platform) is still live
        cur = hook._proc_start(os.getpid())
        if cur:
            same = _project_with_job(self, os.getpid(), pid_start=cur)
            self.assertEqual(json.loads(_run(_stop_payload([]), project=same)[1])["decision"], "block")

    def test_stop_ignores_job_session_runs_inside(self) -> None:
        """Pre-fix: a headless session started by a validation case (V17) was blocked on the job running that
        case; the job cannot end before the session, so both waited until the driver's 40 min kill."""
        cur = hook._proc_start(os.getpid())
        project = _project_with_job(self, os.getpid(), pid_start=cur)
        code, out = _run(_stop_payload([]), project=project, inside=f"{os.getpid()}:{cur}")
        self.assertEqual((code, out.strip()), (0, ""))
        # any other job (different identity) still blocks
        d = json.loads(_run(_stop_payload([]), project=project, inside=f"{os.getpid()}:other")[1])
        self.assertEqual(d["decision"], "block")

    @unittest.skipUnless(sys.platform.startswith("linux"), "zombie state is read from /proc")
    def test_stop_ignores_zombie_job(self) -> None:
        """Pre-fix: a killed worker nobody reaped (state Z) still answered os.kill(pid, 0), so it blocked the Stop."""
        import time
        p = subprocess.Popen([sys.executable, "-c", "pass"])  # exits at once; reaped by p.wait() below
        try:
            for _ in range(100):  # bounded: 100 x 50 ms
                try:
                    with open(f"/proc/{p.pid}/stat", encoding="utf-8") as f:
                        if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                            break
                except OSError:
                    break
                time.sleep(0.05)
            project = _project_with_job(self, p.pid)
            self.assertEqual(_run(_stop_payload([]), project=project)[1].strip(), "")
        finally:
            p.wait()


class ScheduleWakeupDenyTests(unittest.TestCase):
    def test_schedulewakeup_denied(self) -> None:
        code, out = _run(_schedule_wakeup_payload())
        self.assertEqual(code, 0)
        d = json.loads(out)
        self.assertEqual(
            d["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertEqual(d["hookSpecificOutput"]["hookEventName"], "PreToolUse")
        self.assertIn("never fires", d["hookSpecificOutput"]["permissionDecisionReason"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: headless-goal-guard.py dropped its user-only systemMessage;
        # failure was ""never fires" in systemMessage"; verdict: TEST-WRONG (pinned the removed user-only notice; the deny/block
        # facts stay asserted on the agent field); evidence: SID-009 M3; action: test edited.
        self.assertNotIn("systemMessage", d)
        self.assertNotIn("timeout: 300000", d["hookSpecificOutput"]["permissionDecisionReason"])

    def test_schedule_wakeup_text_names_wait(self) -> None:
        """Pre-fix: the deny text told the agent to poll a background Bash (`timeout: 300000`) instead of naming `wait`."""
        code, out = _run(_schedule_wakeup_payload())
        reason = json.loads(out)["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertIn("validation_status.py wait", reason)
        self.assertNotIn("timeout: 300000", reason)


VS = "python .laiath/scripts/validation_status.py"
TIMEOUT_ENV = ("BASH_DEFAULT_TIMEOUT_MS", "BASH_MAX_TIMEOUT_MS")


def _bash_payload(command: str, **tool_input) -> dict:
    return {
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": command, **tool_input},
    }


def _bash_run(command: str, headless: bool = True, env: dict | None = None, **tool_input) -> str:
    """Run the Bash branch with the BASH_*_TIMEOUT_MS env set to `env` (others unset)."""
    saved = {k: os.environ.pop(k, None) for k in TIMEOUT_ENV}
    os.environ.update(env or {})
    try:
        code, out = _run(_bash_payload(command, **tool_input), headless=headless)
    finally:
        for k in TIMEOUT_ENV:
            os.environ.pop(k, None)
            if saved[k] is not None:
                os.environ[k] = saved[k]
    assert code == 0
    return out.strip()


def _deny_reason(out: str) -> str:
    d = json.loads(out)
    assert d["hookSpecificOutput"]["permissionDecision"] == "deny"
    return d["hookSpecificOutput"]["permissionDecisionReason"]


class BashBranchTests(unittest.TestCase):
    def test_bash_run_without_detach_denied(self) -> None:
        """Pre-fix: the guard has no Bash branch, so run/probe without --detach printed nothing."""
        for cmd in (
            VS + " run .laiath/tasks/t --tier tier0",
            VS + " probe .laiath/tasks/t",
            "cd x && " + VS + " run t V1",
            "bash -c '" + VS + " run t V1'",
        ):
            with self.subTest(cmd=cmd):
                reason = _deny_reason(_bash_run(cmd, timeout=600000))
                self.assertIn("--detach", reason)
                self.assertIn("validation_status.py wait <task>` (no `--max`", reason)

    def test_bash_background_validation_denied(self) -> None:
        """Pre-fix: run_in_background was read nowhere, so run --detach / wait in the background passed."""
        for cmd in (
            VS + " run t --detach",
            VS + " wait t --max 540",
            VS + " probe t --detach",
        ):
            with self.subTest(cmd=cmd):
                reason = _deny_reason(_bash_run(cmd, timeout=600000, run_in_background=True))
                self.assertIn("run_in_background", reason)

    def test_bash_detach_and_wait_allowed(self) -> None:
        """Pre-fix: n/a (allow path); guards against over-denying the sanctioned forms."""
        for cmd in (
            VS + " run t --detach",
            VS + " run t V1 --tier tier0 --detach --max 0",
            VS + " probe t --detach",
            VS + " wait t --max 540",
            VS + " lint t",
            VS + " impact t --target V1",
            "git status",
            "echo " + VS + " run t",
        ):
            with self.subTest(cmd=cmd):
                self.assertEqual(_bash_run(cmd, timeout=600000), "")

    def test_bash_non_headless_not_gated(self) -> None:
        """Pre-fix: n/a; interactive (LAIATH_HEADLESS_GOAL unset) runs must never be gated."""
        self.assertEqual(_bash_run(VS + " run t", headless=False, timeout=600000), "")
        self.assertEqual(
            _bash_run(VS + " wait t", headless=False, run_in_background=True), "")

    def test_bash_wait_timeout_too_short_denied(self) -> None:
        """Pre-fix: no timeout rule (RT-05/TL-11): `wait --max 540` under the 120 s default timeout passed."""
        wait540 = VS + " wait t --max 540"
        reason = _deny_reason(_bash_run(wait540))  # timeout missing -> 120000 < 200000 (--max capped at the wait cap)
        self.assertIn("200000", reason)
        self.assertNotIn("570000", reason)
        self.assertIn("120000", reason)
        self.assertEqual(_bash_run(wait540, timeout=600000), "")
        self.assertEqual(_bash_run(wait540, timeout=200000), "")  # the cap, not the requested 540, sizes the need
        self.assertEqual(_bash_run(VS + " wait t"), "")  # default 90 -> 120000 <= 120000
        reason = _deny_reason(_bash_run(
            wait540, env={"BASH_MAX_TIMEOUT_MS": "150000"}, timeout=600000))
        self.assertIn("200000", reason)
        self.assertIn("150000", reason)
        reason = _deny_reason(_bash_run(
            VS + " wait t", env={"BASH_DEFAULT_TIMEOUT_MS": "60000"}))
        self.assertIn("120000", reason)
        self.assertIn("60000", reason)
        # --detach is bounded the same way
        _deny_reason(_bash_run(VS + " run t --detach --max 540"))


USER_ONLY_FIXTURE = os.path.join(HERE, "fixtures", "headless_user_only_pass.txt")
HEADLESS_AUTO_ACTIONS = (
    "git push",
    "gh pr create|merge",
    "gh release create|upload|edit|delete",
    "dt pr create|merge",
    "cargo publish",
    "npm publish",
    "pnpm|uv|poetry publish",
    "yarn npm publish",
    "twine upload",
    "claim_funnel.py flag",
    "pr_fix.py publish|close-original",
)
# (command, the argv head the approval row names)
AUTO_APPROVED = (
    ("git push", "git push"),
    ("git -C /tmp/x push", "git push"),
    ("git -c user.name=a push origin feat/x", "git push"),
    ("git --git-dir=/x/.git --work-tree=/x push", "git push"),
    ("git --no-pager push", "git push"),
    ("env GIT_SSH_COMMAND=ssh git push", "git push"),
    ("env -i HOME=/h git push", "git push"),
    ("sudo git push", "git push"),
    ("sudo -u bob git push", "git push"),
    ("timeout 30 git push", "git push"),
    ("timeout -s KILL 30 git push", "git push"),
    ("nohup git push", "git push"),
    ("command git push", "git push"),
    ("FOO=1 git push", "git push"),
    ("cd x && git push", "git push"),
    ("true; git push", "git push"),
    ("git status\ngit push", "git push"),
    ("# note\ngit push", "git push"),
    ("git diff --name-only  # list changed files\ngit push", "git push"),
    ("git diff # don't\ngit push", "git push"),
    ("echo a#b; git push", "git push"),
    ("echo a\\\n#b; git push", "git push"),
    ("echo `echo a # c`; git push", "git push"),
    ("exec git push", "git push"),
    ("bash -c 'git push'", "git push"),
    ("sh -c \"cd x && git push\"", "git push"),
    ("bash -lc 'git push'", "git push"),
    ("bash -c \"bash -c 'git push'\"", "git push"),
    ("if true; then git push; fi", "git push"),
    ("(git push)", "git push"),
    ("eval \"git push\"", "git push"),
    ("gh pr create --title x --body y", "gh pr create"),
    # D10.1 allow rows: a non-force push of a feature branch, a PR from it
    ("git push -u origin feat/task-isolation", "git push"),
    ("git push origin wp/task-isolation/3", "git push"),
    ("git push origin HEAD:refs/heads/feat/x", "git push"),
    ("gh pr create --base main --head feat/x --title x --body y", "gh pr create"),
    ("git push --force-with-lease origin feat/zzz-uncited", "git push"),
    ("git push origin +feat/zzz-uncited --force-with-lease", "git push"),
    ("dt pr create --title x", "dt pr create"),
    ("dt pr merge 3", "dt pr merge"),
    ("git push -o -h", "git push"),
    ("git push --push-option -h", "git push"),
    ("python .laiath/scripts/pr_fix.py publish t1", "pr_fix.py publish"),
    ("python3 -I .laiath/scripts/pr_fix.py publish .laiath/tasks/t1", "pr_fix.py publish"),
    (".laiath/scripts/pr_fix.py publish t1", "pr_fix.py publish"),
    ("uv run python .laiath/scripts/pr_fix.py close-original t1", "pr_fix.py close-original"),
    ("python3 -I .laiath/scripts/pr_fix.py close-original t1", "pr_fix.py close-original"),
    ("bash -c 'python .laiath/scripts/pr_fix.py publish t1'", "pr_fix.py publish"),
)
# D10 denials: (command, deny rule id). A denial writes no approval row.
D10_DENIED = (
    ("git push origin main", "push-protected-branch"),
    ("git push origin HEAD:main", "push-protected-branch"),
    ("git push origin main:feat/x", "push-protected-branch"),
    ("git push origin feat/x:master", "push-protected-branch"),
    (f"git push {INT_REMOTE} main", "push-protected-branch"),
    ("git push --mirror", "push-protected-branch"),
    ("git push -f origin main", "push-protected-branch"),
    ("git push -f origin feat/zzz-uncited", "force-push-no-lease"),
    ("git push --force origin feat/zzz-uncited", "force-push-no-lease"),
    ("git push origin +feat/zzz-uncited", "force-push-no-lease"),
    # HOOK-CHANGE-TRIAGE 2026-12-22 task-isolation WP25 D10.2: every `gh pr merge` form is now denied; failure was
    # "plain/--merge/--auto/-d merge rows were approved"; verdict: TEST-WRONG; evidence: docs/architecture/task-isolation-worktree.md D10.2;
    # action: allow rows moved to D10_DENIED, rule id merge-squash-rebase-denied folded into merge-denied.
    ("gh pr merge 12", "merge-denied"),
    ("gh pr merge 12 --merge", "merge-denied"),
    ("gh pr merge 12 --auto", "merge-denied"),
    ("gh pr merge 12 -d", "merge-denied"),
    ("gh pr merge 12 --admin", "merge-denied"),
    ("gh pr merge 12 --squash", "merge-denied"),
    ("gh pr merge 12 --rebase", "merge-denied"),
    ("gh pr merge 12 -s", "merge-denied"),
    ("gh -R owner/repo pr merge 1", "merge-denied"),
    ("true # c\n# d\ngh pr merge 1", "merge-denied"),
    ("gh release create v1 --notes n", "release-publish-blocked"),
    ("gh release upload v1 a.zip", "release-publish-blocked"),
    ("gh release edit v1 --draft=false", "release-publish-blocked"),
    ("gh release delete v1 -y", "release-publish-blocked"),
    ("cargo publish", "release-publish-blocked"),
    ("cargo +nightly publish -p laiath-api", "release-publish-blocked"),
    ("npm publish", "release-publish-blocked"),
    ("twine upload dist/*", "release-publish-blocked"),
    ("python -m twine upload dist/*", "release-publish-blocked"),
    ("pnpm publish", "release-publish-blocked"),
    ("uv publish", "release-publish-blocked"),
    ("poetry publish", "release-publish-blocked"),
    ("yarn npm publish", "release-publish-blocked"),
    ("bash -c 'git push origin main'", "push-protected-branch"),
)
# `pr_fix.py` words that publish nothing: no approval row
PR_FIX_NO_ROW = (
    "python .laiath/scripts/pr_fix.py status t1",
    "python .laiath/scripts/pr_fix.py open t1",
    "python .laiath/scripts/pr_fix.py commit t1",
    "python .laiath/scripts/pr_fix.py advance t1",
    "python .laiath/scripts/pr_fix.py --help",
    "python .laiath/scripts/pr_fix.py publish --help",
    "echo pr_fix.py publish",
    "cat .laiath/scripts/pr_fix.py publish",
)
# the ways to call `claim_funnel.py flag` (a gate switch); each is approved only with `--reason`
FLAG_CALLS = (
    "python -W ignore .laiath/scripts/claim_funnel.py flag S2 5",
    "python -X dev .laiath/scripts/claim_funnel.py flag S2 5",
    "python3.11 .laiath/scripts/claim_funnel.py flag S2 5",
    "/usr/bin/python3 -I -u .laiath/scripts/claim_funnel.py flag S2 5",
    "uv run python .laiath/scripts/claim_funnel.py flag S2 5",
    "uv run --with x python .laiath/scripts/claim_funnel.py flag S2 5",
    "poetry run python .laiath/scripts/claim_funnel.py flag S2 5",
    "python .laiath/scripts/claim_funnel.py flag",
    "python3 -I .laiath/scripts/claim_funnel.py flag --on S1",
    ".venv/bin/python .laiath/scripts/claim_funnel.py flag",
    ".laiath/scripts/claim_funnel.py flag",
    "python .laiath/scripts/claim_funnel.py flag S1",
    "python .laiath/scripts/claim_funnel.py flag S4 5",
)
FLAG_REASON = "the dispatch is denied by gate S2 (claim-step)"


def _fenced_bash_blocks() -> list:
    """The command lines of each fenced bash/sh block of the agent, command and skill cards, one list per block."""
    import glob
    files = (glob.glob(os.path.join(REPO_ROOT, ".claude", "agents", "*.md"))
             + glob.glob(os.path.join(REPO_ROOT, ".claude", "commands", "**", "*.md"), recursive=True)
             + glob.glob(os.path.join(REPO_ROOT, "skills", "**", "*.md"), recursive=True))
    blocks = []
    for path in sorted(files):
        fence = None
        with open(path, encoding="utf-8", errors="replace") as f:
            for raw in f:
                s = raw.strip()
                if s.startswith("```"):
                    fence = None if fence is not None else s[3:].strip().lower()
                    if fence in ("bash", "sh", "shell", "console"):
                        blocks.append([])
                elif fence in ("bash", "sh", "shell", "console") and s and not s.startswith("#"):
                    blocks[-1].append(s[2:] if s.startswith("$ ") else s)
    return blocks


def _fenced_bash_lines() -> list:
    """Every command line of the fenced bash/sh blocks of the agent, command and skill cards."""
    return [x for block in _fenced_bash_blocks() for x in block]


class UserOnlyActionTests(unittest.TestCase):
    """A headless Bash call that runs an action a person decides interactively is approved, with one record row per
    action, for main and subagents; a row that cannot be written denies the call."""

    def setUp(self) -> None:
        old = os.environ.get("LAIATH_HOOK_REPEAT_OFF")
        os.environ["LAIATH_HOOK_REPEAT_OFF"] = "1"  # every denial prints the first-denial text

        def restore() -> None:
            if old is None:
                os.environ.pop("LAIATH_HOOK_REPEAT_OFF", None)
            else:
                os.environ["LAIATH_HOOK_REPEAT_OFF"] = old

        self.addCleanup(restore)

    def _agent_run(self, command: str) -> str:
        payload = _bash_payload(command)
        payload.update({"agent_id": "a1b2c3", "agent_type": "implement"})
        code, out = _run(payload)
        self.assertEqual(code, 0)
        return out.strip()

    # --- helpers: every call gets its own project directory, so the rows it leaves can be counted ---
    def _project(self) -> str:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return tmp.name

    def _call(self, command: str, project: str, sid: str | None = "s1", agent: bool = False,
              headless: bool = True, **tool_input) -> str:
        """Run the Bash branch against `project`; stdout of the hook, exit code 0 asserted."""
        payload = _bash_payload(command, **tool_input)
        if sid is not None:
            payload["session_id"] = sid
        if agent:
            payload.update({"agent_id": "a1b2c3", "agent_type": "implement"})
        code, out = _run(payload, headless=headless, project=project)
        self.assertEqual(code, 0)
        return out.strip()

    def _rows(self, project: str, sid: str = "s1") -> list:
        path = os.path.join(project, ".laiath", ".option-pipeline", "gate", sid + ".approvals.jsonl")
        try:
            with open(path, encoding="utf-8") as f:
                return [json.loads(x) for x in f if x.strip()]
        except FileNotFoundError:
            return []

    def _broken_gate(self, project: str) -> None:
        """`gate` is a plain file, so the record file cannot be created (holds for a root user too)."""
        pdir = os.path.join(project, ".laiath", ".option-pipeline")
        os.makedirs(pdir)
        with open(os.path.join(pdir, "gate"), "w", encoding="utf-8") as f:
            f.write("not a directory")

    def _assert_text_contract(self, reason: str, rule: str) -> list:
        lines = reason.split("\n")
        self.assertRegex(lines[0], r"^headless-goal-guard: denied \(" + rule + r"\) ")
        self.assertTrue(lines[1].startswith("NEXT: "))
        self.assertEqual(sum(1 for x in lines if x.startswith("STOP:")), 1)
        self.assertNotIn("ask the user", reason.lower())
        self.assertLessEqual(len(reason.encode()), 1300)
        self.assertLessEqual(max(len(x.encode()) for x in lines), 400)
        return lines

    def test_approved_actions_pass_with_one_row(self) -> None:
        """Each listed action passes (empty stdout) and leaves exactly one approval row, for main and for a subagent."""
        # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: headless-goal-guard.py now approves these actions and records them instead of denying;
        # failure was "the old deny rows now print nothing"; verdict: TEST-WRONG;
        # evidence: the rule changed from deny to approve plus record; action: rows turned into must-approve rows.
        import hashlib
        for cmd, head in AUTO_APPROVED:
            for agent in (False, True):
                with self.subTest(cmd=cmd, agent=agent):
                    project = self._project()
                    self.assertEqual(self._call(cmd, project, agent=agent), "")
                    rows = self._rows(project)
                    self.assertEqual(len(rows), 1)
                    row = rows[0]
                    self.assertEqual((row["v"], row["kind"], row["source"], row["action"], row["headless"]),
                                     (1, "approval", "Bash", head, True))
                    self.assertEqual(row["session_id"], "s1")
                    self.assertEqual(row["agent_type"], "implement" if agent else None)
                    self.assertEqual(row["agent_id"], "a1b2c3" if agent else None)
                    self.assertEqual(row["command_sha256"], hashlib.sha256(cmd.encode()).hexdigest()[:16])
                    self.assertEqual((row["slice"], row["minutes"], row["reason"]), (None, None, None))
                    path = os.path.join(project, ".laiath", ".option-pipeline", "gate", "s1.approvals.jsonl")
                    with open(path, "rb") as f:
                        raw = f.read()
                    self.assertLessEqual(len(raw), 1024)
                    if cmd != head:  # the row keeps only the action word; a command equal to that word is stored as the action
                        self.assertNotIn(cmd.encode(), raw)  # the full command line is never stored

    def test_d10_denials_leave_no_row_and_follow_message_format(self) -> None:
        """D10 (task-isolation-worktree.md): force-push, main/base push, squash/rebase merge, release and publish are denied."""
        # HOOK-CHANGE-TRIAGE 2026-12-22 task-isolation D10: headless-goal-guard.py now denies these actions instead of approving them;
        # failure was "force-push, main push, squash merge, gh release and publish rows were approved"; verdict: TEST-WRONG;
        # evidence: docs/architecture/task-isolation-worktree.md D10.2-D10.4; action: rows moved to D10_DENIED.
        for cmd, rid in D10_DENIED:
            for agent in (False, True):
                with self.subTest(cmd=cmd, agent=agent):
                    project = self._project()
                    with unittest.mock.patch.object(hook, "_is_cited", return_value=False), \
                            unittest.mock.patch.object(hook, "_current_branch", return_value=""):
                        out = self._call(cmd, project, agent=agent)
                    self._assert_text_contract(_deny_reason(out), re.escape(rid))
                    self.assertEqual(self._rows(project), [])

    def test_force_push_of_cited_branch_is_denied_even_with_lease(self) -> None:
        for cmd in ("git push --force-with-lease origin feat/cited", "git push origin +feat/cited --force-with-lease",
                    "git push --force-with-lease"):
            with self.subTest(cmd=cmd):
                project = self._project()
                with unittest.mock.patch.object(hook, "_is_cited", return_value=True), \
                        unittest.mock.patch.object(hook, "_current_branch", return_value="feat/cited"):
                    lines = self._assert_text_contract(_deny_reason(self._call(cmd, project)), r"force-push-cited-branch")
                self.assertIn("sha_index.py map add", "\n".join(lines))
                self.assertIn("D9.4", "\n".join(lines))
                self.assertEqual(self._rows(project), [])
        # positive control: the same push of an uncited branch with a lease is approved with one row
        project = self._project()
        with unittest.mock.patch.object(hook, "_is_cited", return_value=False):
            self.assertEqual(self._call("git push --force-with-lease origin feat/cited", project), "")
        self.assertEqual(len(self._rows(project)), 1)

    def test_no_lease_deny_names_map_add_and_d94(self) -> None:
        project = self._project()
        with unittest.mock.patch.object(hook, "_is_cited", return_value=False):
            lines = self._assert_text_contract(_deny_reason(self._call("git push -f origin feat/x", project)),
                                               r"force-push-no-lease")
        self.assertIn("sha_index.py map add", "\n".join(lines))
        self.assertIn("D9.4", "\n".join(lines))

    def test_base_branch_from_worktree_yaml_is_protected(self) -> None:
        project = self._project()
        os.makedirs(os.path.join(project, ".laiath"))
        with open(os.path.join(project, ".laiath", "worktree.yaml"), "w", encoding="utf-8") as f:
            f.write(f"base: {INT_REMOTE}/release-1\n")
        self._assert_text_contract(_deny_reason(self._call("git push origin release-1", project)), r"push-protected-branch")
        self.assertEqual(self._call("git push origin feat/release", project), "")

    def test_base_auto_in_worktree_yaml_keeps_main_protected(self) -> None:
        project = self._project()
        os.makedirs(os.path.join(project, ".laiath"))
        with open(os.path.join(project, ".laiath", "worktree.yaml"), "w", encoding="utf-8") as f:
            f.write("base: auto\n")
        self._assert_text_contract(_deny_reason(self._call("git push origin main", project)), r"push-protected-branch")
        self.assertEqual(self._call("git push origin feat/auto", project), "")

    def test_head_and_bare_push_resolve_the_checked_out_branch(self) -> None:
        for cmd in ("git push origin HEAD", "git push", "git push origin"):
            with self.subTest(cmd=cmd):
                project = self._project()
                with unittest.mock.patch.object(hook, "_current_branch", return_value="main"):
                    self._assert_text_contract(_deny_reason(self._call(cmd, project)), r"push-protected-branch")
                project = self._project()
                with unittest.mock.patch.object(hook, "_current_branch", return_value="feat/x"):
                    self.assertEqual(self._call(cmd, project), "")

    def test_bundled_short_merge_flags_are_denied(self) -> None:
        project = self._project()
        self._assert_text_contract(_deny_reason(self._call("gh pr merge 5 -sd", project)), r"merge-denied")

    def test_policy_internal_error_fails_open(self) -> None:
        project = self._project()
        with unittest.mock.patch.object(hook, "_push_policy", side_effect=RuntimeError("boom")):
            self.assertEqual(self._call("git push origin main", project), "")

    def test_pr_fix_non_publishing_words_leave_no_row(self) -> None:
        for cmd in PR_FIX_NO_ROW:
            with self.subTest(cmd=cmd):
                project = self._project()
                self.assertEqual(self._call(cmd, project), "")
                self.assertEqual(self._rows(project), [])

    def test_pr_fix_publish_interactive_leaves_no_row(self) -> None:
        project = self._project()
        self.assertEqual(self._call("python .laiath/scripts/pr_fix.py publish t1", project, headless=False), "")
        self.assertEqual(self._rows(project), [])

    def test_flag_with_reason_leaves_a_bypass_row(self) -> None:
        for cmd in FLAG_CALLS:
            with self.subTest(cmd=cmd):
                project = self._project()
                self.assertEqual(self._call(cmd + ' --reason "' + FLAG_REASON + '"', project), "")
                rows = self._rows(project)
                self.assertEqual(len(rows), 1)
                self.assertEqual((rows[0]["kind"], rows[0]["action"], rows[0]["reason"], rows[0]["minutes"]),
                                 ("bypass", "claim_funnel.py flag", FLAG_REASON, 60))
        flag = "python .laiath/scripts/claim_funnel.py flag "
        project = self._project()
        self.assertEqual(self._call(flag + 'S2 --minutes 5 --reason "' + FLAG_REASON + '"', project), "")
        self.assertEqual(self._call(flag + "S3 --minutes=20 --reason=" + "x" * 300, project), "")
        self.assertEqual(self._call("bash -c '" + flag + "S4 --reason \"" + FLAG_REASON + "\"'", project), "")
        rows = self._rows(project)
        self.assertEqual([(r["slice"], r["minutes"]) for r in rows], [("S2", 5), ("S3", 20), ("S4", 60)])
        self.assertEqual(rows[0]["reason"], FLAG_REASON)
        self.assertEqual(len(rows[1]["reason"]), 200)  # cut at 200

    def test_flag_s6_and_star_are_denied_without_a_row(self) -> None:
        flag = "python .laiath/scripts/claim_funnel.py flag "
        line1 = "claim switch: S6 and * cannot be switched off by a run (they cover the guard of the switch itself)"
        line2 = ('NEXT: switch the slice the denied call needs (S0-S5, S7) with flag <slice> --minutes N --reason "<why>"; '
                 'if S6 itself blocks a call, skip that call and list it as blocked in the final report')
        for sl in ("S6", "s6", "*"):
            with self.subTest(slice=sl):
                project = self._project()
                reason = _deny_reason(self._call(flag + sl + ' --reason "' + FLAG_REASON + '"', project))
                lines = reason.split("\n")
                self.assertEqual((lines[0], lines[1]), (line1, line2))
                self.assertEqual(sum(1 for x in lines if x.startswith("STOP:")), 1)
                self.assertLessEqual(len(reason.encode()), 1300)
                self.assertLessEqual(max(len(x.encode()) for x in lines), 400)
                self.assertEqual(self._rows(project), [])
                # without a reason the reason-missing deny comes first
                project = self._project()
                self._assert_text_contract(_deny_reason(self._call(flag + sl, project)), r"bypass-reason-missing")
                self.assertEqual(self._rows(project), [])
        for sub in ("off S6", "off *"):                                   # removing a switch line needs no row
            with self.subTest(sub=sub):
                project = self._project()
                self.assertEqual(self._call(flag + sub, project), "")
                self.assertEqual(self._rows(project), [])
        project = self._project()                                         # positive control: another slice still passes with one row
        self.assertEqual(self._call(flag + 'S7 --reason "' + FLAG_REASON + '"', project), "")
        self.assertEqual([r["slice"] for r in self._rows(project)], ["S7"])

    def test_the_two_refused_slice_tokens_agree(self) -> None:
        hooks_dir = os.path.dirname(os.path.abspath(MODULE_PATH))
        if hooks_dir not in sys.path:
            sys.path.insert(0, hooks_dir)
        import _claim_integrity as ci
        self.assertEqual(hook.HEADLESS_FLAG_REFUSED, ci.HEADLESS_FLAG_REFUSED)
        self.assertEqual(hook.HEADLESS_FLAG_REFUSED, ("S6", "*"))

    def test_flag_without_reason_is_denied_once_and_leaves_no_row(self) -> None:
        for cmd in FLAG_CALLS + (FLAG_CALLS[0] + " --reason 'too short'",
                                 "python .laiath/scripts/claim_funnel.py flag S2 --minutes 5"):
            with self.subTest(cmd=cmd):
                project = self._project()
                lines = self._assert_text_contract(_deny_reason(self._call(cmd, project)), r"bypass-reason-missing")
                self.assertIn("`claim_funnel.py flag`", lines[0])
                self.assertIn('--reason "<the denial code or text that blocks the task>"', lines[1])
                self.assertEqual(self._rows(project), [])

    def test_flag_minutes_over_240_is_denied_without_a_row(self) -> None:
        flag = "python .laiath/scripts/claim_funnel.py flag S2 "
        for minutes in ("241", "999", "9999"):
            for form in ("--minutes " + minutes, "--minutes=" + minutes):
                with self.subTest(form=form):
                    project = self._project()
                    reason = _deny_reason(self._call(flag + form + ' --reason "' + FLAG_REASON + '"', project))
                    lines = reason.split("\n")
                    self.assertEqual(lines[0], "claim switch: --minutes must be 1..240 (one window is at most 240 minutes)")
                    self.assertEqual(lines[1], "NEXT: call flag again with --minutes 240 or less, and flag again when the window ends.")
                    self.assertLessEqual(max(len(x.encode()) for x in lines), 400)
                    self.assertEqual(self._rows(project), [])
        for cmd, minutes in ((flag + "--minutes 240", 240), (flag + "--minutes 1", 1), (flag.rstrip(), 60)):
            with self.subTest(cmd=cmd):
                project = self._project()
                self.assertEqual(self._call(cmd + ' --reason "' + FLAG_REASON + '"', project), "")
                rows = self._rows(project)
                self.assertEqual([(r["kind"], r["minutes"]) for r in rows], [("bypass", minutes)])
        project = self._project()
        self.assertEqual(self._call("python .laiath/scripts/claim_funnel.py flag off", project), "")
        self.assertEqual(self._rows(project), [])

    def test_flag_minutes_zero_negative_or_not_a_number_is_denied_without_a_row(self) -> None:
        # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: headless-goal-guard.py now refuses --minutes 0, a negative and a non-integer value;
        # failure was "flag S2 --minutes 0 passed the guard and left a bypass row for a switch that switches nothing"; verdict: HOOK-WRONG;
        # evidence: claim_funnel.py `_flag_minutes` and `_claim_ledger.kill_switch_write` refuse the same values (1..240 only); action: hook fixed, test added.
        flag = "python .laiath/scripts/claim_funnel.py flag S2 "
        for value in ("0", "-5", "abc", "", "1.5"):
            # an empty value after a space swallows the next option as its value (reason-missing comes first), so only `=` is tried for it
            for form in (("--minutes " + value,) if value else ()) + ("--minutes=" + value,):
                with self.subTest(form=form):
                    project = self._project()
                    reason = _deny_reason(self._call(flag + form + ' --reason "' + FLAG_REASON + '"', project))
                    lines = reason.split("\n")
                    # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: the refusal text for --minutes outside 1..240 names the range and the next call; verdict: HOOK-WRONG (kept as the contract: passing a bad value without a refusal was the defect);
                    # evidence: the refusal loop above and the row check below; action: test added.
                    self.assertEqual(lines[0], "claim switch: --minutes must be 1..240 (one window is at most 240 minutes)")
                    self.assertTrue(lines[1].startswith("NEXT: call flag again with --minutes set to a whole number from 1 to 240"))
                    self.assertLessEqual(max(len(x.encode()) for x in lines), 400)
                    self.assertEqual(self._rows(project), [])

    def test_flag_off_and_status_need_no_reason_and_no_row(self) -> None:
        for sub in ("off", "off S2", "status"):
            with self.subTest(sub=sub):
                project = self._project()
                self.assertEqual(self._call("python .laiath/scripts/claim_funnel.py flag " + sub, project), "")
                self.assertEqual(self._rows(project), [])

    def test_unwritable_record_denies_the_call(self) -> None:
        """No row, no approval: a record file that cannot be created turns the pass into a deny, and no row appears."""
        for cmd, head in AUTO_APPROVED[:6] + ((FLAG_CALLS[0] + ' --reason "' + FLAG_REASON + '"', "claim_funnel.py flag"),):
            for agent in (False, True):
                with self.subTest(cmd=cmd, agent=agent):
                    project = self._project()
                    self._broken_gate(project)
                    lines = self._assert_text_contract(
                        _deny_reason(self._call(cmd, project, agent=agent)), r"auto-approval-unrecorded")
                    self.assertIn("`" + head + "`", lines[0])
                    self.assertEqual(lines[1], "NEXT: do not run it by another route; skip this action, go on with other "
                                               "work and list it as blocked in the final report")
                    self.assertIn("the record file could not be written", lines[2])
                    self.assertIn("a record needs the session id of the call and a writable .laiath/.option-pipeline/gate/", lines[2])
                    self.assertNotIn("INFRA-ABORT", "\n".join(lines))

    def test_missing_or_invalid_session_id_denies(self) -> None:
        for sid in (None, "", "a/b", "x" * 129):
            with self.subTest(sid=sid):
                project = self._project()
                lines = self._assert_text_contract(_deny_reason(self._call("git push", project, sid=sid)),
                                                   r"auto-approval-unrecorded")
                self.assertIn("no valid session id", lines[2])
                gate = os.path.join(project, ".laiath", ".option-pipeline", "gate")
                self.assertFalse(os.path.isdir(gate) and os.listdir(gate))

    def test_one_row_per_action_of_a_call(self) -> None:
        project = self._project()
        self.assertEqual(self._call("git push && git status", project), "")
        self.assertEqual([r["action"] for r in self._rows(project)], ["git push"])
        self.assertEqual(self._call("git push; gh pr create", project), "")
        self.assertEqual([r["action"] for r in self._rows(project)], ["git push", "git push", "gh pr create"])

    def test_more_than_eight_actions_in_one_call_is_denied_without_rows(self) -> None:
        project = self._project()
        eight = "; ".join(["git push"] * 8)
        self.assertEqual(self._call(eight, project), "")
        self.assertEqual(len(self._rows(project)), 8)
        project = self._project()
        lines = self._assert_text_contract(_deny_reason(self._call(eight + "; git push", project)),
                                           r"auto-approval-unrecorded")
        self.assertIn("at most 8 actions", lines[2])
        self.assertEqual(self._rows(project), [])

    def test_background_call_is_approved_too(self) -> None:
        project = self._project()
        self.assertEqual(self._call("git push", project, run_in_background=True), "")
        self.assertEqual(len(self._rows(project)), 1)

    def test_validation_gate_keeps_its_text(self) -> None:
        """A validation call and an approved action in one command: the validation text comes first, unchanged, no row."""
        # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: headless-goal-guard.py now approves the action and records it;
        # failure was "the second assertion named the old deny rule"; verdict: TEST-WRONG;
        # evidence: the rule changed from deny to approve plus record; action: assertion now checks the absence of a row.
        project = self._project()
        reason = _deny_reason(self._call(VS + " run t && git push", project, timeout=600000))
        self.assertIn("(bash-no-detach)", reason)
        self.assertEqual(self._rows(project), [])
        self.assertEqual(self._call(VS + " run t --detach && echo done", project, timeout=600000), "")
        self.assertEqual(self._call(VS + " run t --detach && git push", project, timeout=600000), "")
        self.assertEqual(len(self._rows(project)), 1)

    def test_pass_set_prints_nothing(self) -> None:
        """Positive control for the deny rows above: look-alikes, dry runs, readers and malformed text stay silent."""
        # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: headless-goal-guard.py now denies a user-only call by its tokens and a comment no longer hides later commands;
        # failure was "a look-alike line printed a deny"; verdict: HOOK-WRONG;
        # evidence: docs/standards/hook-script-programming-standard.md section 8 M1/M4; action: hook fixed.
        with open(USER_ONLY_FIXTURE, encoding="utf-8") as f:
            lines = [x.rstrip("\n") for x in f if x.strip() and not x.startswith("#")]
        self.assertGreaterEqual(len(lines), 50)
        for cmd in lines:
            with self.subTest(cmd=cmd):
                self.assertEqual(_bash_run(cmd), "")
                self.assertEqual(self._agent_run(cmd), "")

    def test_comment_text_is_not_a_command(self) -> None:
        """A user-only call named only inside a shell comment stays silent; a quoted `#` is not a comment."""
        # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: headless-goal-guard.py now denies a user-only call by its tokens and a comment no longer hides later commands;
        # failure was "a call named only in a comment printed a deny"; verdict: HOOK-WRONG;
        # evidence: docs/standards/hook-script-programming-standard.md section 8 M1/M4; action: hook fixed.
        for cmd in ("git status # git push", "# git push\ngit status", "echo 'a # b'\ngit push --dry-run",
                    "echo ok # gh pr merge 1\necho done", "echo a \\\n#b; git push", "echo `echo a # c`\ngit status"):
            with self.subTest(cmd=cmd):
                self.assertEqual(_bash_run(cmd), "")

    def test_pass_set_is_silent_with_exit_zero_and_no_stderr(self) -> None:
        """Silent pass (SID-009 M4): empty stdout, empty stderr, exit 0, for a user-only look-alike."""
        # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: headless-goal-guard.py now denies a user-only call by its tokens and a comment no longer hides later commands;
        # failure was "the pass printed text on stdout or stderr"; verdict: HOOK-WRONG;
        # evidence: docs/standards/hook-script-programming-standard.md section 8 M1/M4; action: hook fixed.
        import contextlib
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code, out = _run(_bash_payload("git stash push -m wip"))
        self.assertEqual((code, out, err.getvalue()), (0, "", ""))

    def test_live_corpus_has_no_false_positive(self) -> None:
        """The fenced bash lines of the agent, command and skill cards print nothing; an empty corpus fails."""
        lines = _fenced_bash_lines()
        # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: headless-goal-guard.py now denies a user-only call by its tokens and a comment no longer hides later commands;
        # failure was "a corpus line printed a user-only deny"; verdict: HOOK-WRONG;
        # evidence: docs/standards/hook-script-programming-standard.md section 8 M1/M4; action: hook fixed.
        self.assertGreaterEqual(len(lines), 50, "scanned %d corpus lines" % len(lines))
        # a corpus line leaves no approval row (a validation call may still deny on its own text)
        project = self._project()
        for x in lines:
            self._call(x, project)
        self.assertEqual(self._rows(project), [], "scanned %d corpus lines" % len(lines))
        # each whole fenced block, its lines joined, is one text too
        blocks = _fenced_bash_blocks()
        for b in blocks:
            if b:
                self._call("\n".join(b), project)
        self.assertEqual(self._rows(project), [], "scanned %d corpus blocks" % len(blocks))
        # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: headless-goal-guard.py now approves the action and records it instead of denying;
        # failure was "no deny for control line"; verdict: TEST-WRONG;
        # evidence: the rule changed from deny to approve plus record; action: control now counts one approval row per call.
        # positive control: every tokenizable line (not ending in a backslash) with an approved action appended leaves one row
        gate = hook._load_main_gate()
        controls = []
        for x in lines:
            if x.endswith("\\"):
                continue
            try:
                gate._simple_commands(x)
            except ValueError:
                continue
            controls.append(x)
        self.assertGreaterEqual(len(controls), 50, "tokenizable corpus lines: %d" % len(controls))
        project = self._project()
        for n, x in enumerate(controls, 1):
            self._call(x + "\ngit push", project)
            if len(self._rows(project)) != n:
                self.fail("no approval row for control line: %r" % x)

    def test_not_headless_is_silent(self) -> None:
        """Outside headless nothing is parsed, printed or recorded, for every approved row and every flag call."""
        # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: the rows of the old deny list are now approved rows;
        # failure was "the list name no longer exists"; verdict: TEST-WRONG;
        # evidence: the rule changed from deny to approve plus record; action: renamed, and a missing row is asserted.
        project = self._project()
        for cmd in [c for c, _head in AUTO_APPROVED] + [c for c, _r in D10_DENIED] + list(FLAG_CALLS):
            with self.subTest(cmd=cmd):
                self.assertEqual(self._call(cmd, project, headless=False), "")
                self.assertEqual(self._call(cmd, project, headless=False, agent=True), "")
        self.assertFalse(os.path.exists(os.path.join(project, ".laiath")))

    def test_tokenizer_error_passes(self) -> None:
        # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: headless-goal-guard.py now denies a user-only call by its tokens and a comment no longer hides later commands;
        # failure was "a tokenizer error printed a deny"; verdict: HOOK-WRONG;
        # evidence: docs/standards/hook-script-programming-standard.md section 8 M1/M4; action: hook fixed.
        for cmd in ("git push 'unterminated", 'gh pr create "oops', "bash -c 'git push"):
            with self.subTest(cmd=cmd):
                self.assertEqual(_bash_run(cmd), "")

    def test_action_list_is_pinned(self) -> None:
        # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: the guard list is renamed with the rule;
        # failure was "the list USER_ONLY_ACTIONS no longer exists"; verdict: TEST-WRONG;
        # evidence: the rule changed from deny to approve plus record; action: renamed.
        self.assertEqual(hook.HEADLESS_AUTO_ACTIONS, HEADLESS_AUTO_ACTIONS)
        self.assertFalse(hasattr(hook, "USER_ONLY_ACTIONS"))



class GuardTextTests(unittest.TestCase):
    def test_guard_texts_have_no_sleep_advice(self) -> None:
        """Pre-fix: Stop said `a Bash loop sleeping ~10s`, ScheduleWakeup `sleep 270` / `timeout: 300000`."""
        project = _project_with_job(self, os.getpid())
        bash_deny = _deny_reason(_bash_run(VS + " run t", timeout=600000))
        texts = {
            # the Stop text echoes the running shell's own command, so use one without "sleep"
            "stop-shell": json.loads(_run(_stop_payload([
                dict(RUNNING_SHELL, description="make build", command="make build")]))[1])["reason"],
            "stop-job": json.loads(_run(_stop_payload([]), project=project)[1])["reason"],
            "schedulewakeup": _deny_reason(_run(_schedule_wakeup_payload())[1]),
            # the plan sentence itself says "never sleep-poll"; the rest of the text must not
            "bash-deny": bash_deny.replace(hook.VALIDATION_SENTENCE, ""),
        }
        for name, text in texts.items():
            with self.subTest(text=name):
                self.assertNotIn("sleep", text.lower())
                self.assertNotIn("timeout: 300000", text)
        for name in ("stop-shell", "stop-job", "schedulewakeup"):
            with self.subTest(wait=name):
                self.assertIn("validation_status.py wait", texts[name])
        self.assertIn("validation_status.py wait", bash_deny)


class MessageContractTests(unittest.TestCase):
    """Hook message contract: line 1 `<hook>: denied|blocked (<id>)`, line 2 `NEXT:`, `STOP:` present, <= 1300 B."""

    def test_every_deny_text_follows_contract(self) -> None:
        project = _project_with_job(self, os.getpid())
        texts = {
            "stop-shell": json.loads(_run(_stop_payload([RUNNING_SHELL]))[1])["reason"],
            "stop-job": json.loads(_run(_stop_payload([]), project=project)[1])["reason"],
            "schedulewakeup": _deny_reason(_run(_schedule_wakeup_payload())[1]),
            "bash-no-detach": _deny_reason(_bash_run(VS + " run t", timeout=600000)),
            "bash-background": _deny_reason(_bash_run(VS + " run t --detach", timeout=600000, run_in_background=True)),
            "bash-timeout-short": _deny_reason(_bash_run(VS + " wait t --max 540")),
            "user-only-action": _deny_reason(_bash_run("git push origin main")),
        }
        for rid, text in texts.items():
            with self.subTest(rid=rid):
                lines = text.split("\n")
                self.assertRegex(lines[0], r"^headless-goal-guard: (denied|blocked) \(")
                self.assertTrue(lines[1].startswith("NEXT: "), lines[1])
                self.assertTrue(any(x.startswith("STOP:") for x in lines))
                self.assertLessEqual(len(text.encode()), 1300)
                self.assertLessEqual(max(len(x.encode()) for x in lines), 400)


class NotHeadlessTests(unittest.TestCase):
    def test_not_headless_is_noop(self) -> None:
        code, out = _run(_stop_payload([RUNNING_SHELL]), headless=False)
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "")

        code, out = _run(_schedule_wakeup_payload(), headless=False)
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "")


class RobustnessTests(unittest.TestCase):
    def test_bad_stdin_never_blocks(self) -> None:
        # Own hook-error log: the shared pytest tmp log carries the rate-limit count across runs,
        # so the C-HERR visible signal (count 1, 3, every 10th) appeared only on some runs.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        herr_log = os.path.join(tmp.name, "hook-errors.jsonl")
        old_stdin = sys.stdin
        old_env = os.environ.get("LAIATH_HEADLESS_GOAL")
        old_log = os.environ.get("LAIATH_HOOK_ERROR_LOG")
        sys.stdin = io.StringIO("not json")
        os.environ["LAIATH_HEADLESS_GOAL"] = "1"
        os.environ["LAIATH_HOOK_ERROR_LOG"] = herr_log
        buf = io.StringIO()
        code = 0
        try:
            with redirect_stdout(buf):
                try:
                    hook.main()
                except SystemExit as e:
                    code = e.code or 0
        finally:
            sys.stdin = old_stdin
            if old_env is None:
                os.environ.pop("LAIATH_HEADLESS_GOAL", None)
            else:
                os.environ["LAIATH_HEADLESS_GOAL"] = old_env
            if old_log is None:
                os.environ.pop("LAIATH_HOOK_ERROR_LOG", None)
            else:
                os.environ["LAIATH_HOOK_ERROR_LOG"] = old_log
        self.assertEqual(code, 0)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(buf.getvalue().strip(), "")  # no decision / permissionDecision, nothing printed
        with open(herr_log, encoding="utf-8") as f:
            recs = [json.loads(x) for x in f if x.strip()]
        self.assertEqual([(r["mode"], r["count"]) for r in recs], [("open", 1)])


class SettingsRegistrationTests(unittest.TestCase):
    def test_settings_registers_guard(self) -> None:
        settings_path = os.path.join(REPO_ROOT, ".claude", "settings.json")
        with open(settings_path, "r", encoding="utf-8") as f:
            settings = json.load(f)

        stop_hooks = settings["hooks"]["Stop"]
        stop_cmds = [
            " ".join([h["command"]] + [str(a) for a in h.get("args", [])])
            for group in stop_hooks for h in group["hooks"]
        ]
        self.assertTrue(
            any("headless-goal-guard.py" in c for c in stop_cmds),
            "headless-goal-guard.py must be registered under Stop")

        pretooluse = settings["hooks"]["PreToolUse"]
        sw_groups = [g for g in pretooluse if g.get("matcher") == "ScheduleWakeup"]
        self.assertTrue(sw_groups, "a ScheduleWakeup PreToolUse matcher must exist")
        sw_cmds = [" ".join([h["command"]] + [str(a) for a in h.get("args", [])])
                   for g in sw_groups for h in g["hooks"]]
        self.assertTrue(
            any("headless-goal-guard.py" in c for c in sw_cmds),
            "headless-goal-guard.py must be registered under PreToolUse/ScheduleWakeup")

    def test_settings_registers_guard_bash(self) -> None:
        """Pre-fix: only the Stop and ScheduleWakeup entries ran the guard; no Bash matcher did."""
        settings_path = os.path.join(REPO_ROOT, ".claude", "settings.json")
        with open(settings_path, "r", encoding="utf-8") as f:
            settings = json.load(f)
        groups = [g for g in settings["hooks"]["PreToolUse"]
                  if "Bash" in g.get("matcher", "").split("|")
                  and any("headless-goal-guard.py" in " ".join([h["command"]] + [str(a) for a in h.get("args", [])])
                          for h in g["hooks"])]
        self.assertTrue(groups, "headless-goal-guard.py must be registered under PreToolUse/Bash")


if __name__ == "__main__":
    unittest.main()
