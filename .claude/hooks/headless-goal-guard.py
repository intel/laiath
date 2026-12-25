#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Headless Goal Guard — Stop backstop + ScheduleWakeup deny for `/goal` under
`claude -p` (F-GOAL-B, task 09-28-harness-headless-completion).

No-op unless `LAIATH_HEADLESS_GOAL == "1"` (set by the headless stream-json
launcher, F-GOAL-A, for the resolve session and its subagents; also settable
by hand for a plain `claude -p` run).

Root cause (debug repro in .laiath/workspace/claude-agent/goal-headless-debug/):
a background Bash does NOT survive the end of a headless turn -- it is killed
~5s after `end_turn` -- and ScheduleWakeup's re-check scheduler is gated on
`!isNonInteractiveSession`, so it never re-fires under `-p`. Ending a turn (or
scheduling a wakeup) while a background shell is still running throws away the
shell's result with no way to observe it later. This hook is the LAIATH-side
backstop for that failure mode; the headless launcher's stream-json stdin-hold
(F-GOAL-A) is the primary fix.

Branches on `hook_event_name`:
  - **Stop**: reads `background_tasks` (2.1.280 shape, `bundle_snippets_2.1.280
    .txt:27-28`: `[{id, type, status, description, command, ...}]`). If any
    entry has `type` in ("shell", "local_bash") and `status == "running"`,
    blocks the Stop -- even when `stop_hook_active` is true, because an
    unblocked re-stop would let the shell be killed anyway. Background AGENTS
    alone are not blocked: an agent's completion wakes the session, so there is
    nothing to lose by ending the turn. WP2b: also blocks while a live (or HUNG)
    `.laiath/tasks/*/.validation-job.json` exists (`exit_code` null, pid alive),
    unless a background agent is running AND env
    `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS == "0"`.
  - **PreToolUse ScheduleWakeup**: always denied under headless -- the
    re-check scheduler that would consume it never fires in a non-interactive
    session, so every such call is wasted (harness-test #1490: 8 calls, 3
    errored).
  - **PreToolUse Bash** (WP2a): denies `validation_status.py run|probe` without
    `--detach`, `run|probe|wait` with `run_in_background: true`, and a `wait` /
    `--detach` call whose `(--max + 30) * 1000` exceeds the effective Bash timeout.
    A call that runs an action a person decides in an interactive session (`git push`, `gh pr create|merge`,
    `gh release create|upload|edit|delete`, `dt pr create|merge`, `cargo publish`, `npm publish`,
    `pnpm|uv|poetry publish`, `yarn npm publish`, `twine upload`, `claim_funnel.py flag`) is approved by the run
    itself, for the main agent and subagents alike: the action is found by tokenizing the command (wrappers stripped,
    `bash -c` strings followed), one record row per action is written (`_option_pipeline.append_headless_record`), and
    the call then passes silently. A row that cannot be written denies the call (`auto-approval-unrecorded`), and a
    `claim_funnel.py flag <slice>` call without `--reason <text of at least 15 characters>` is denied once
    (`bypass-reason-missing`); a call for slice `S6` or `*` is denied with no row (`HEADLESS_FLAG_REFUSED`: they
    cover the guard of the switch itself). Every other call passes silently.
    Policy D10 of docs/architecture/task-isolation-worktree.md narrows that approval: a force-push (`-f`, `--force`,
    `--force-with-lease`, `+refspec`) is denied when the pushed branch is cited by evidence (`sha_index.py --is-cited`) and
    otherwise unless it uses `--force-with-lease`; a push whose source or destination is `main`/`master`/the `worktree.yaml`
    base branch is denied; `gh pr merge --squash|--rebase` is denied; `gh release ...` and publish commands are denied
    and reported as blocked work. A denial writes no approval row.

On any exception, exits 0 and never blocks -- a buggy guard must not wedge a
headless run worse than the problem it is meant to catch.

Hook input (stdin JSON):
  Stop:        {"hook_event_name": "Stop", "stop_hook_active": bool,
                "background_tasks": [...]}
  PreToolUse:  {"hook_event_name": "PreToolUse", "tool_name": "ScheduleWakeup",
                "tool_input": {...}}
Hook output (stdout JSON, only when blocking/denying):
  Stop:        {"decision": "block", "reason": "<full recovery steps for the agent>"}
  PreToolUse:  {"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                       "permissionDecision": "deny",
                                       "permissionDecisionReason": "<full guidance for the agent>"}}
Allow/pass-through = exit 0 with no output.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    elif hasattr(sys.stdout, "detach"):
        sys.stdout = _io.TextIOWrapper(
            sys.stdout.detach(), encoding="utf-8", errors="replace"
        )

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_deny, repeat_form, system_cap
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR headless-goal-guard helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "headless-goal-guard"

RUNNING_SHELL_TYPES = ("shell", "local_bash")


def _is_headless() -> bool:
    return os.environ.get("LAIATH_HEADLESS_GOAL") == "1"


def _running_shell(tasks) -> dict | None:
    for t in tasks or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") in RUNNING_SHELL_TYPES and t.get("status") == "running":
            return t
    return None


def _running_agent(tasks) -> bool:
    for t in tasks or []:
        if isinstance(t, dict) and t.get("status") == "running" and "agent" in str(t.get("type")):
            return True
    return False


def _pid_alive(pid) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if sys.platform == "win32":
        import re
        import subprocess
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                           capture_output=True, text=True, timeout=5)
        return re.search(rf"\b{pid}\b", r.stdout or "") is not None
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _proc_start(pid: int) -> str:
    """Process start-time token (copy of validation_status._proc_start; this hook runs under `python -I -S`):
    Linux /proc/<pid>/stat field 22, Windows creation FILETIME; '' if unreadable."""
    if sys.platform.startswith("linux"):
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
                return f.read().rsplit(")", 1)[1].split()[19]
        except (OSError, IndexError):
            return ""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            vp = ctypes.c_void_p
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = vp
            k32.GetProcessTimes.argtypes = [vp] + [ctypes.POINTER(wintypes.FILETIME)] * 4
            k32.GetProcessTimes.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [vp]
            h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return ""
            try:
                created, ended, kern, user = (wintypes.FILETIME() for _ in range(4))
                if not k32.GetProcessTimes(h, ctypes.byref(created), ctypes.byref(ended),
                                           ctypes.byref(kern), ctypes.byref(user)):
                    return ""
                return str((created.dwHighDateTime << 32) | created.dwLowDateTime)
            finally:
                k32.CloseHandle(h)
        except (OSError, AttributeError, ImportError):
            return ""
    return ""


def _job_identity_alive(job: dict) -> bool:
    """Worker identity alive (same semantics as validation_status._job_pid_alive): pid alive, not a Linux
    zombie, and, when the job file has a non-empty `pid_start`, the pid's current start token equals it.
    An unreadable current token keeps the pid-alive answer."""
    pid = job.get("pid")
    if not _pid_alive(pid):
        return False
    if sys.platform.startswith("linux"):
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
                if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return False
        except (OSError, IndexError):
            return False
    want = str(job.get("pid_start") or "")
    cur = _proc_start(pid) if want else ""
    return not (want and cur and cur != want)


def _live_job(data: dict) -> dict | None:
    """First `<project>/.laiath/tasks/*/<sweep_state.job_glob()>` job file of any box (plan Design 10;
    legacy `.validation-job.json` = box `primary`, `.validation-job.<slug>.json` = box `<slug>`) that
    is live: `exit_code` null and worker identity alive (pid alive, not a zombie, same `pid_start`
    when recorded). A HUNG job (stale heartbeat) counts as live. The returned job carries `_task_dir`
    and `_box`. Read only."""
    import glob
    project = os.environ.get("CLAUDE_PROJECT_DIR") or data.get("cwd") or "."
    # The job this session runs inside (exported by the worker to its case tree) ends only after the session.
    inside = os.environ.get("LAIATH_VS_JOB", "")
    # The one shared pattern is sweep_state.job_glob(); the literal is only the fail-open fallback (DA-7).
    name_glob = ".validation-job*.json"
    try:
        sys.path.insert(0, os.path.join(project, ".laiath", "scripts"))
        import sweep_state
        name_glob = sweep_state.job_glob()
    except Exception:
        pass
    pattern = os.path.join(glob.escape(project), ".laiath", "tasks", "*", name_glob)
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path, encoding="utf-8") as f:
                job = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(job, dict) and inside == f"{job.get('pid')}:{job.get('pid_start') or ''}":
            continue
        if isinstance(job, dict) and job.get("exit_code") is None and _job_identity_alive(job):
            job["_task_dir"] = os.path.basename(os.path.dirname(path))
            stem = os.path.basename(path)[len(".validation-job"):-len(".json")].lstrip(".")
            job["_box"] = stem or "primary"
            return job
    return None


def _handle_stop(data: dict) -> None:
    tasks = data.get("background_tasks")
    task = _running_shell(tasks)
    if task is not None:
        short = (
            "[HEADLESS GOAL GUARD] Stop blocked: a background shell is still running."
        )
        cmd = str(task.get('command'))
        cmd = cmd if len(cmd) <= 200 else cmd[:200] + "..."
        reason = (
            f"headless-goal-guard: blocked (stop-shell-running) \u2014 background shell {task.get('id')} ({cmd}) is "
            "still running; it is killed once this headless session ends and /goal "
            "is not re-evaluated on its completion.\n"
            "NEXT: wait for it in the foreground: for a "
            "validation run call `validation_status.py wait <task>` (no "
            "`--max`); otherwise check its output file with a short "
            "foreground Bash call; then verify the goal.\n"
            "STOP: do NOT end the turn and do NOT restart it -- it keeps running."
        )
        # Blocks even when stop_hook_active is true: an unblocked re-stop would
        # still let the shell be killed -- see module docstring.
        record_deny(NAME, "block", data, short)
        print(json.dumps({
            "decision": "block",
            "reason": repeat_form(NAME, data, reason),
        }, ensure_ascii=False))
        return
    job = _live_job(data)
    if job is None:
        return
    # TL-10: with a running agent AND print-mode ceiling disabled (== "0") the agent keeps the
    # session alive; otherwise print mode ends the session ~600 s after the result.
    if _running_agent(tasks) and os.environ.get("CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS") == "0":
        return
    short = "[HEADLESS GOAL GUARD] Stop blocked: a validation job is still running."
    reason = (
        f"headless-goal-guard: blocked (stop-validation-job) \u2014 validation job (task {job.get('_task_dir')}, "
        f"pid {job.get('pid')}) is still running; it ends with this session.\n"
        "NEXT: keep calling "
        "`validation_status.py wait <task>` (no `--max`, never "
        "run_in_background) in this turn until `WAIT-DONE`.\n"
        "DETAIL: exit 9 = still running (call `wait` again), 10 = job lost or hung (report it).\n"
        "STOP: do NOT end the turn while the job runs; on exit 10 report the lost job."
    )
    record_deny(NAME, "block", data, short)
    print(json.dumps({
        "decision": "block",
        "reason": repeat_form(NAME, data, reason),
    }, ensure_ascii=False))


def _handle_schedule_wakeup(data=None) -> None:
    reason = (
        "headless-goal-guard: denied (schedulewakeup) \u2014 ScheduleWakeup never fires in headless mode; "
        "background Agent completions wake you.\n"
        "NEXT: for a validation run keep calling "
        "`validation_status.py wait <task>` (no `--max`); "
        "or end the turn when waiting only on a background Agent.\n"
        "STOP: do not retry ScheduleWakeup or poll by another route."
    )
    output = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": repeat_form(NAME, data, reason),
        },
    }
    record_deny(NAME, "deny", data, reason)
    print(json.dumps(output, ensure_ascii=False))


VALIDATION_SENTENCE = (
    "Validation runs: `validation_status.py run|probe ... --detach`, then repeat "
    "`validation_status.py wait <task>` (no `--max`; wait limits: see docs/harness/waiting-time-playbook.md) until "
    "`WAIT-DONE`; never run_in_background, never sleep-poll; exit 9 = still running "
    "(call `wait` again), 10 = job lost or hung (report it)."
)

DEFAULT_WAIT_MAX_S = 90  # value and source: docs/harness/waiting-time-playbook.md (C4); keep the mirror equal
WAIT_MARGIN_S = 30
WAIT_MAX_CAP_S = 170  # value and source: docs/harness/waiting-time-playbook.md (C5); keep the mirror equal (validation_status.WAIT_MAX_CAP)


def _load_main_gate():
    """Load the sibling headless-main-gate.py (hyphenated name: importlib by path)
    to reuse its shell tokenising instead of a second parser."""
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "headless-main-gate.py")
    spec = importlib.util.spec_from_file_location("headless_main_gate_for_guard", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _validation_calls(gate, text: str, depth: int = 0) -> list:
    """(subcommand, tokens-after-script) for every `validation_status.py <sub>` call in
    `text`, including ones inside a `bash -c '...'` string."""
    calls = []
    try:
        cmds = gate._simple_commands(text)
    except ValueError:
        return calls
    skip_heads = set(gate.READERS) | {"echo", "printf"}
    for toks in cmds:
        if not toks:
            continue
        names = [os.path.basename(t.replace("\\", "/")) for t in toks]
        for i, n in enumerate(names):
            if n == "validation_status.py" and names[0] not in skip_heads:
                after = toks[i + 1:]
                if {"-h", "--help"} & set(after):
                    continue
                rest = [t for t in after if not t.startswith("-")]
                if rest:
                    calls.append((rest[0], after))
        if depth < 3 and names[0] not in skip_heads:
            for t in toks[1:]:
                if "validation_status.py" in t and any(c.isspace() for c in t):
                    calls.extend(_validation_calls(gate, t, depth + 1))
    return calls


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, ""))
    except ValueError:
        return default


def _effective_timeout_ms(tool_input: dict) -> int:
    t = tool_input.get("timeout")
    if not isinstance(t, (int, float)) or isinstance(t, bool) or t <= 0:
        t = _env_int("BASH_DEFAULT_TIMEOUT_MS", 120000)
    return int(min(t, _env_int("BASH_MAX_TIMEOUT_MS", 600000)))


def _max_seconds(after: list) -> int:
    for i, t in enumerate(after):
        val = None
        if t == "--max" and i + 1 < len(after):
            val = after[i + 1]
        elif t.startswith("--max="):
            val = t[len("--max="):]
        if val is not None:
            try:
                return min(int(val), WAIT_MAX_CAP_S)
            except ValueError:
                return DEFAULT_WAIT_MAX_S
    return DEFAULT_WAIT_MAX_S


def _bash_msg(rid: str, what: str, nxt: str) -> str:
    return (f"headless-goal-guard: denied ({rid}) \u2014 {what}.\n"
            f"NEXT: {nxt}\n"
            f"DETAIL: {VALIDATION_SENTENCE}\n"
            "STOP: if the same call is denied again, report the blocked validation run; do not use another route.")


# Actions a person decides in an interactive session; a headless run approves them itself and records each one (see the
# docstring). `_user_only_call` finds them; the tuple is the human-readable list that tests pin.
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

# two-word actions: program -> {first word -> second words}; one-word actions: program -> subcommand
_USER_ONLY_PAIRS = {
    "gh": {"pr": {"create", "merge"}, "release": {"create", "upload", "edit", "delete"}},
    "dt": {"pr": {"create", "merge"}},
    "yarn": {"npm": {"publish"}},
}
_USER_ONLY_SUB = {"cargo": "publish", "npm": "publish", "twine": "upload",
                  "pnpm": "publish", "uv": "publish", "poetry": "publish"}
# programs that run another program: `claim_funnel.py` named after one of them is still run
_RUNNERS = {"uv", "uvx", "poetry", "pipenv", "pdm"}
# options that take a separate value, per program (the value is not a subcommand word)
_VALUE_OPTS = {
    "git": {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--config-env",
            "-o", "--push-option", "--receive-pack", "--exec", "--repo"},
    "gh": {"-R", "--repo", "--hostname"},
    "dt": {"-R", "--repo"},
    "cargo": {"-C", "-Z", "--config", "--color", "--manifest-path"},
    "npm": {"--prefix", "--workspace", "-w", "--registry", "--userconfig", "--cache", "--loglevel"},
    "twine": {"--config-file"},
    "pnpm": {"--dir", "-C", "--filter", "-F", "--registry"},
    "uv": {"--directory", "--project", "--config-file", "--index-url", "--publish-url", "--token", "--username", "-u"},
    "poetry": {"--directory", "-C", "--project", "-P"},
    "yarn": set(),
}
_SUDO_VALUE_OPTS = {"-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T", "-U"}
_ENV_VALUE_OPTS = {"-u", "-C", "-S"}
_TIMEOUT_VALUE_OPTS = {"-s", "-k"}
_SHELLS = {"bash", "sh", "zsh", "dash"}


def _skip_assignments(toks: list, i: int) -> int:
    import re
    while i < len(toks) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", toks[i]):
        i += 1
    return i


def _strip_wrappers(gate, toks: list) -> list:
    """`toks` without leading shell keywords, VAR=v words and the wrappers env, sudo, timeout, nohup, exec, command.
    [] when the call only looks a command up (`command -v`)."""
    import re
    i = 0
    while i < len(toks):
        i = _skip_assignments(toks, i)
        if i >= len(toks):
            break
        t = toks[i]
        name = os.path.basename(t.replace("\\", "/"))
        if t in gate.KEYWORDS or name in ("nohup", "exec"):
            i += 1
        elif name in ("env", "sudo"):
            valued = _ENV_VALUE_OPTS if name == "env" else _SUDO_VALUE_OPTS
            i += 1
            while i < len(toks) and toks[i].startswith("-") and toks[i] != "--":
                i += 2 if toks[i] in valued else 1
            if i < len(toks) and toks[i] == "--":
                i += 1
        elif name == "timeout":
            i += 1
            while i < len(toks) and toks[i].startswith("-"):
                i += 2 if toks[i] in _TIMEOUT_VALUE_OPTS else 1
            if i < len(toks) and re.match(r"^[0-9.]+[smhd]?$", toks[i]):
                i += 1
        elif name == "command":
            i += 1
            while i < len(toks) and toks[i].startswith("-"):
                if toks[i] in ("-v", "-V"):
                    return []
                i += 1
        else:
            break
    return toks[i:]


def _words(args: list, valued: set) -> list:
    """The non-option words of `args`, in order, skipping the value of an option in `valued`."""
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if a == "--":
            out.extend(args[i + 1:])
            break
        if a.startswith("-") and a != "-":
            i += 2 if a in valued else 1
            continue
        if a.startswith("+") and not out:
            i += 1  # cargo +toolchain
            continue
        out.append(a)
        i += 1
    return out


def _has_help(args: list, valued: set) -> bool:
    """True when `-h` or `--help` is a word of `args` and not the value of an option in `valued`."""
    i = 0
    while i < len(args):
        if args[i] in ("-h", "--help"):
            return True
        i += 2 if args[i] in valued else 1
    return False


def _is_dry_run(args: list) -> bool:
    for a in args:
        if a == "--dry-run" or (a.startswith("-") and not a.startswith("--") and "n" in a[1:]):
            return True
    return False


FLAG_HEAD = "claim_funnel.py flag"
MAX_HEADS = 8              # approval rows written for one call; a call with more actions is denied
FLAG_REASON_MIN = 15       # characters of `--reason` that a gate switch needs
FLAG_MINUTES_MAX = 240     # longest window of one gate switch (the funnel refuses more)
# A gate switch lasts at most one window per call: `--minutes N` (default 60, at most the funnel's 240-minute limit). A run that
# needs it longer calls `flag` again, and every call leaves its own row.
FLAG_VALUE_OPTS = {"--minutes", "--reason", "--root"}
# Slices a headless run may not switch off. Same two tokens as `HEADLESS_FLAG_REFUSED` of the claim-integrity guard library (this guard does not
# import that library; a test pins the equality): an honoured S6 or `*` switch lets every call but a mode write through the integrity guard.
HEADLESS_FLAG_REFUSED = ("S6", "*")


_HOOK_DIR = os.path.dirname(os.path.abspath(__file__))
_PUSH_VALUE_OPTS = {"-o", "--push-option", "--receive-pack", "--exec", "--repo"}
_PROTECTED_BRANCHES = {"main", "master"}


def _policy_msg(rid: str, what: str, nxt: str, detail: str) -> str:
    """Deny text of a D10 policy refusal: line 1 `denied (<rule id>)`, NEXT line, DETAIL, STOP (hooks-governance format)."""
    return (f"headless-goal-guard: denied ({rid}) \u2014 {what}.\n"
            f"NEXT: {nxt}\n"
            f"DETAIL: {detail}\n"
            "STOP: if the same call is denied again, report the action as blocked work; do not use another route "
            "(a script, a sub-shell or another tool).")


def _base_branches(project: str) -> set:
    """`main`, `master` and the base branch of the checkout, resolved by `.laiath/scripts/laiath_resolve.py` (env, `.laiath/worktree.yaml`
    `base: <remote>/<branch>`, or detection), full and short form. A project without the resolver reads `worktree.yaml` directly."""
    out = set(_PROTECTED_BRANCHES)
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "laiath_resolve", os.path.join(project, ".laiath", "scripts", "laiath_resolve.py"))
        if spec is None or spec.loader is None or not os.path.isfile(spec.origin):
            raise ImportError("no resolver")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        remote, branch = mod.base_remote(project), mod.base_branch(project)
        out.add(branch)
        out.add(f"{remote}/{branch}")
        return out
    except Exception:
        pass
    try:
        import re
        with open(os.path.join(project, ".laiath", "worktree.yaml"), encoding="utf-8") as f:
            for line in f:
                m = re.match(r"^base:\s*['\"]?([^\s'\"#]+)", line)
                if m:
                    if m.group(1) != "auto":
                        out.add(m.group(1))
                        out.add(m.group(1).split("/")[-1])
                    break
    except Exception:
        pass
    return out


def _norm_branch(ref: str) -> str:
    ref = ref.lstrip("+")
    return ref[len("refs/heads/"):] if ref.startswith("refs/heads/") else ref


def _current_branch(directory: str) -> str:
    """Branch checked out in `directory`; '' when unknown (not a repo, detached HEAD, git missing)."""
    try:
        r = subprocess.run(["git", "-C", directory, "symbolic-ref", "--short", "-q", "HEAD"],
                           capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def _is_cited(branch: str) -> bool:
    """True when `sha_index.py --is-cited <branch>` exits 1 (the branch carries a SHA that evidence cites); fail-open False."""
    script = os.path.join(_HOOK_DIR, "..", "..", ".laiath", "scripts", "sha_index.py")
    try:
        if not branch or not os.path.isfile(script):
            return False
        r = subprocess.run([sys.executable, script, "--is-cited", branch], capture_output=True, text=True, timeout=30)
        return r.returncode == 1
    except Exception:
        return False


def _push_policy(args: list, project: str, cwd: str) -> str | None:
    """Deny text for a `git push` that breaks D10 (`args` = the tokens after `push`), else None."""
    force = lease = sweep = False
    pos: list = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--":
            pos.extend(args[i + 1:])
            break
        if a.startswith("--"):
            name = a.split("=", 1)[0]
            if name == "--force":
                force = True
            elif name == "--force-with-lease":
                force = lease = True
            elif name in ("--all", "--mirror"):
                sweep = True
            elif name in _PUSH_VALUE_OPTS and "=" not in a:
                i += 1
        elif a.startswith("-") and a != "-":
            if a in _PUSH_VALUE_OPTS:
                i += 1
            elif "f" in a[1:]:
                force = True
        else:
            pos.append(a)
        i += 1
    protected = _base_branches(project)
    targets, plus = [], False
    for spec in pos[1:]:  # pos[0] is the remote
        if spec.startswith("+"):
            plus = True
        body = spec.lstrip("+")
        src, _, dst = body.partition(":")
        for ref in (src, dst if _ else src):
            ref = _norm_branch(ref)
            if ref:
                targets.append(ref)
    if len(pos) <= 1 or "HEAD" in targets:  # no refspec (push.default) or `HEAD`: the checked-out branch is what is pushed
        cur = _current_branch(cwd)
        targets = [t for t in targets if t != "HEAD"] + ([cur] if cur else [])
    if sweep or any(t in protected or t.split("/")[-1] in protected for t in targets):
        return _policy_msg(
            "push-protected-branch", "a push whose source or destination is main or the base branch",
            "push the task's own feat/<slug> or wp/<slug>/<n> branch and open a PR with `gh pr create`",
            "docs/architecture/task-isolation-worktree.md D10.4: every push and PR names the feature branch; "
            "landing on main or the base branch is a person's decision (blocked work).")
    if force or plus:
        branch = ""
        for spec in pos[1:]:
            _src, _c, dst = spec.lstrip("+").partition(":")
            branch = _norm_branch(dst if _c else _src)
            if branch and branch != "HEAD":
                break
            branch = ""
        branch = branch or _current_branch(cwd)
        if branch and _is_cited(branch):
            return _policy_msg(
                "force-push-cited-branch", f"a force-push of `{branch}`, whose commits evidence cites",
                "do not rewrite it; add a follow-up commit, or record the rebase with `sha_index.py map add <old> <new>` "
                "before any history rewrite",
                "D10.3 and D9.4: a force-push is refused on a branch whose commits any evidence cites "
                "(`sha_index.py --is-cited`); a person decides it (blocked work).")
        if not lease:
            return _policy_msg(
                "force-push-no-lease", "a force-push without --force-with-lease",
                "rebase, record each old/new pair with `sha_index.py map add <old> <new>`, then push with --force-with-lease",
                "D10.3 and D9.4: only `--force-with-lease` after a rebase recorded in the SHA map; "
                "otherwise report the push as blocked work.")
    return None


def _merge_policy(args: list) -> str | None:
    """Every `gh pr merge` form (plain, --merge, --squash, --rebase, --admin, --auto, bundled short flags) is denied."""
    return _policy_msg(
        "merge-denied", "`gh pr merge`",
        "do not merge; the merge stays with a person, so list it as blocked work in the final report",
        "D10.2: merge into a protected branch is a person's decision; a headless run does not approve any `gh pr merge` form.")


def _publish_msg(head: str) -> str:
    return _policy_msg(
        "release-publish-blocked", f"`{head}` is a release or publish action",
        "skip this action and list it as blocked work in the final report",
        "D10.2: `gh release` and publish commands are a person's decision; a headless run does not approve them.")


def _user_only_call(gate, text: str, depth: int = 0, flags: list | None = None, denies: list | None = None,
                    ctx: tuple = ("", "")) -> list:
    """The head (`git push`, `gh pr create`, `claim_funnel.py flag`, ...) of every action of HEADLESS_AUTO_ACTIONS called in
    `text`, including ones inside a `bash -c '...'` string. Tokens, never raw text; a tokenizer error gives [].
    When `flags` is a list, the tokens after the word `flag` of each FLAG_HEAD are appended to it, in head order.
    When `denies` is a list, the deny text of each D10 policy refusal found is appended to it; `ctx` = (project, cwd)."""
    heads = []
    try:
        cmds = gate._simple_commands(text)
    except ValueError:
        return heads
    for toks in cmds:
        toks = _strip_wrappers(gate, toks)
        if not toks:
            continue
        prog = os.path.basename(toks[0].replace("\\", "/"))
        args = toks[1:]
        if _has_help(args, _VALUE_OPTS.get(prog, set())):
            continue
        # `claim_funnel.py flag`, run directly or by an interpreter or runner (python -W ignore, uv run python, ...)
        names = [os.path.basename(t.replace("\\", "/")) for t in toks]
        for i, n in enumerate(names):
            if n != "claim_funnel.py":
                continue
            if i == 0 or names[0].startswith("python") or names[0] in _RUNNERS:
                w = _words(toks[i + 1:], set())
                # `flag status` only prints the state and `flag off` removes the kill-switch file: neither opens a gate
                if w and w[0] == "flag" and not (len(w) > 1 and w[1] in ("status", "off")):
                    heads.append(FLAG_HEAD)
                    if flags is not None:
                        rest = toks[i + 1:]
                        flags.append(rest[rest.index("flag") + 1:])
            break
        # `pr_fix.py publish|close-original` push and open or close PRs as subprocesses: same row as a Bash `git push`
        for i, n in enumerate(names):
            if n != "pr_fix.py":
                continue
            if i == 0 or names[0].startswith("python") or names[0] in _RUNNERS:
                w = _words(toks[i + 1:], set())
                if w and w[0] in ("publish", "close-original"):
                    heads.append(f"pr_fix.py {w[0]}")
            break
        if prog.startswith("python"):  # `python -m twine upload`: the module is the program
            for j in range(len(args) - 1):
                if args[j] == "-m" and args[j + 1] == "twine":
                    prog, args = "twine", args[j + 2:]
                    break
        if prog in _SHELLS and depth < 3:
            for j, a in enumerate(args):
                if a.startswith("-") and not a.startswith("--") and "c" in a[1:] and j + 1 < len(args):
                    heads.extend(_user_only_call(gate, args[j + 1], depth + 1, flags, denies, ctx))
                    break
        elif prog == "eval" and depth < 3:
            heads.extend(_user_only_call(gate, " ".join(args), depth + 1, flags, denies, ctx))
        elif prog == "git":
            w = _words(args, _VALUE_OPTS.get("git", set()))
            if w and w[0] == "push" and not _is_dry_run(args[args.index("push") + 1:]):
                heads.append("git push")
                if denies is not None:
                    msg = _push_policy(args[args.index("push") + 1:], *ctx)
                    if msg:
                        denies.append(msg)
        elif prog in _USER_ONLY_PAIRS:
            w = _words(args, _VALUE_OPTS.get(prog, set()))
            if (len(w) >= 2 and w[1] in _USER_ONLY_PAIRS[prog].get(w[0], ())
                    and (prog != "yarn" or "--dry-run" not in args)):
                heads.append(f"{prog} {w[0]} {w[1]}")
                if denies is not None:
                    if prog == "gh" and w[0] == "pr" and w[1] == "merge":
                        msg = _merge_policy(args)
                    elif (prog, w[0]) in (("gh", "release"), ("yarn", "npm")):
                        msg = _publish_msg(f"{prog} {w[0]} {w[1]}")
                    else:
                        msg = None
                    if msg:
                        denies.append(msg)
        elif prog in _USER_ONLY_SUB:
            w = _words(args, _VALUE_OPTS.get(prog, set()))
            if w and w[0] == _USER_ONLY_SUB[prog] and "--dry-run" not in args:  # a dry run publishes nothing
                heads.append(f"{prog} {w[0]}")
                if denies is not None:
                    denies.append(_publish_msg(f"{prog} {w[0]}"))
    return heads


def _unrecorded_msg(head: str, why: str) -> str:
    return (f"headless-goal-guard: denied (auto-approval-unrecorded) \u2014 `{head}` is approved in this run, "
            "but its record could not be written.\n"
            "NEXT: do not run it by another route; skip this action, go on with other work and list it as blocked "
            "in the final report\n"
            f"DETAIL: {why} (a record needs the session id of the call and a writable "
            ".laiath/.option-pipeline/gate/).\n"
            "STOP: if the same call is denied again, report the action as blocked; do not use another route "
            "(a script, a sub-shell or another tool).")


def _reason_missing_msg(head: str) -> str:
    return (f"headless-goal-guard: denied (bypass-reason-missing) \u2014 `{head}` is approved in this run, "
            f"but it needs `--reason` with at least {FLAG_REASON_MIN} characters.\n"
            "NEXT: run it again with --reason \"<the denial code or text that blocks the task>\"\n"
            "DETAIL: each call leaves one record row with the slice, the minutes (default 60) and the reason; "
            "`flag off` needs no reason.\n"
            "STOP: if the same call is denied again, report the action as blocked; do not use another route "
            "(a script, a sub-shell or another tool).")


def _refused_slice_msg() -> str:
    return ("claim switch: S6 and * cannot be switched off by a run (they cover the guard of the switch itself)\n"
            "NEXT: switch the slice the denied call needs (S0-S5, S7) with flag <slice> --minutes N --reason \"<why>\"; "
            "if S6 itself blocks a call, skip that call and list it as blocked in the final report\n"
            "STOP: if the same call is denied again, report the action as blocked; do not use another route "
            "(a script, a sub-shell or another tool).")


def _minutes_cap_msg() -> str:
    return ("claim switch: --minutes must be 1..240 (one window is at most 240 minutes)\n"
            "NEXT: call flag again with --minutes 240 or less, and flag again when the window ends.")


def _minutes_range_msg() -> str:
    return ("claim switch: --minutes must be 1..240 (one window is at most 240 minutes)\n"
            "NEXT: call flag again with --minutes set to a whole number from 1 to 240 (or leave it out for 60), "
            "and flag again when the window ends.")


def _flag_fields(after: list) -> dict:
    """slice, minutes and reason of a `claim_funnel.py flag` call, from the tokens after the word `flag`:
    `--minutes N`, `--reason R` (also `--opt=value`) and the first other word as the slice. `minutes_bad` is True when
    `--minutes` is given with a value that is not a whole number (the funnel refuses the same value)."""
    out = {"slice": None, "minutes": None, "reason": None, "minutes_bad": False}
    i = 0
    while i < len(after):
        t = after[i]
        name, eq, val = t.partition("=")
        if name in FLAG_VALUE_OPTS:
            if not eq:
                i += 1
                val = after[i] if i < len(after) else ""
            if name == "--minutes":
                try:
                    out["minutes"] = int(val)
                except ValueError:
                    out["minutes_bad"] = True
            elif name == "--reason":
                out["reason"] = val
        elif not t.startswith("-") and out["slice"] is None:
            out["slice"] = t
        i += 1
    return out


def _record_heads(heads: list, flags: list, command: str, data: dict) -> str | None:
    """Approve each head of a headless call by writing its record row first; the deny text when a row cannot be written.
    The row is written before the pass so an unrecorded action never runs. A crash of the guard itself still passes
    (`_bash_deny_reason` catches it), as for every other guard rule."""
    plan, nflag = [], 0
    for head in heads:
        fields = None
        if head == FLAG_HEAD:
            fields = _flag_fields(flags[nflag] if nflag < len(flags) else [])
            nflag += 1
            if len((fields["reason"] or "").strip()) < FLAG_REASON_MIN:
                return _reason_missing_msg(head)
            if (fields["slice"] or "").upper() in HEADLESS_FLAG_REFUSED:
                return _refused_slice_msg()
            if fields["minutes"] is not None and fields["minutes"] > FLAG_MINUTES_MAX:
                return _minutes_cap_msg()
            if fields["minutes_bad"] or (fields["minutes"] is not None and fields["minutes"] < 1):
                return _minutes_range_msg()
        plan.append((head, fields))
    if len(plan) > MAX_HEADS:
        return _unrecorded_msg(plan[MAX_HEADS][0], f"a call approves at most {MAX_HEADS} actions at once")
    try:
        import _option_pipeline as lib
        lib.set_payload(data)  # resolve THIS session's pointer, not the env/legacy one
        root = lib.pipeline_root(os.environ.get("CLAUDE_PROJECT_DIR") or data.get("cwd") or None)
        valid_sid = lib.valid_session_id(data.get("session_id"))
    except Exception:
        return _unrecorded_msg(plan[0][0], "the record library could not be loaded")
    if not valid_sid:
        return _unrecorded_msg(plan[0][0], "the call carries no valid session id")
    task = _current_task(os.environ.get("CLAUDE_PROJECT_DIR") or data.get("cwd") or ".")
    for head, fields in plan:
        if fields is None:
            ok = lib.append_headless_record(root, data, "Bash", "approval", head, command=command, task=task)
        else:
            ok = lib.append_headless_record(root, data, "Bash", "bypass", head, command=command, task=task,
                                            slice=fields["slice"], minutes=fields["minutes"],
                                            reason=(fields["reason"] or "").strip())
        if not ok:
            return _unrecorded_msg(head, "the record file could not be written")
    return None


def _current_task(project: str) -> str | None:
    """Name of the task this run works on (the library function, loaded when first needed)."""
    import _option_pipeline as lib
    return lib._current_task(project)


def _bash_deny_reason(tool_input: dict, data: dict | None = None) -> str | None:
    command = tool_input.get("command")
    if not isinstance(command, str):
        return None
    if "validation_status.py" in command:
        reason = _validation_deny_reason(tool_input, command)
        if reason is not None:
            return reason
    # Approve path: the validation rules above deny first; an approved action then passes only after its row is written, so an
    # unrecorded action never runs. An exception in this block passes the call (a guard crash never wedges a headless run).
    try:
        flags: list = []
        denies: list = []
        data_d = data if isinstance(data, dict) else {}
        project = os.environ.get("CLAUDE_PROJECT_DIR") or data_d.get("cwd") or "."
        heads = _user_only_call(_load_main_gate(), command, flags=flags, denies=denies,
                                ctx=(project, data_d.get("cwd") or project))
        if not heads:
            return None
        if denies:  # D10 policy refusal: no approval row is written
            return denies[0]
        return _record_heads(heads, flags, command, data if isinstance(data, dict) else {})
    except Exception:  # unknown shape: pass
        return None


def _validation_deny_reason(tool_input: dict, command: str) -> str | None:
    calls = [c for c in _validation_calls(_load_main_gate(), command)
             if c[0] in ("run", "probe", "wait")]
    background = tool_input.get("run_in_background") is True
    for sub, after in calls:
        detach = "--detach" in after
        if sub in ("run", "probe") and not detach:
            return _bash_msg("bash-no-detach", f"`validation_status.py {sub}` without --detach",
                             f"rerun it with --detach, then call `validation_status.py wait <task>` until `WAIT-DONE`")
        if background:
            return _bash_msg("bash-background", f"`validation_status.py {sub}` with run_in_background",
                             "rerun it in the foreground (with --detach for run|probe), then call "
                             "`validation_status.py wait <task>` until `WAIT-DONE`")
        if sub == "wait" or detach:
            mx = _max_seconds(after)
            eff = _effective_timeout_ms(tool_input)
            if (mx + WAIT_MARGIN_S) * 1000 > eff:
                return _bash_msg("bash-timeout-short",
                                 f"`validation_status.py {sub}` with --max {mx} needs a Bash timeout of at "
                                 f"least {(mx + WAIT_MARGIN_S) * 1000} ms, but the effective Bash timeout is {eff} ms",
                                 "rerun it with `timeout: 600000` on the Bash call, or a smaller --max")
    return None


def _handle_bash(data: dict) -> None:
    tool_input = data.get("tool_input")
    reason = _bash_deny_reason(tool_input if isinstance(tool_input, dict) else {}, data)
    if reason is None:
        return
    record_deny(NAME, "deny", data, reason)
    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": repeat_form(NAME, data, reason),
        },
    }, ensure_ascii=False))


def main() -> None:
    data = None
    try:
        fault_point(NAME)
        if not _is_headless():
            sys.exit(0)

        try:
            data = json.loads(sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read())
        except Exception as e:
            hook_error(NAME, e, None, "open")
        event = data.get("hook_event_name")

        if event == "Stop":
            _handle_stop(data)
            sys.exit(0)

        if event == "PreToolUse" and data.get("tool_name") == "ScheduleWakeup":
            _handle_schedule_wakeup(data)
            sys.exit(0)

        if event == "PreToolUse" and data.get("tool_name") == "Bash":
            _handle_bash(data)
            sys.exit(0)

        sys.exit(0)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, data, "open")  # never break a run on a guard bug


if __name__ == "__main__":
    main()
