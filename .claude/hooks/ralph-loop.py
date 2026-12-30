#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Ralph Loop - SubagentStop Hook for Check Agent Loop Control

Based on the Ralph Wiggum technique for autonomous agent loops.
Uses completion promises to control when the check agent can stop.

Mechanism:
- Intercepts when check subagent tries to stop (SubagentStop event)
- Blocks stopping until the check agent recorded a verdict in this run
  (check_verdict record; the agent's prose is never searched)
- Then, if verify commands are configured in worktree.yaml, runs them to verify
- Has max iterations as safety limit

State file: per session (and agent) `.laiath/.ralph-state/<safe-sid>[-<agent>].json` (legacy `.laiath/.ralph-state.json` only when there is no sid)
- Tracks current iteration count per session
- Resets when task changes
"""

# IMPORTANT: Suppress all warnings FIRST
import warnings
warnings.filterwarnings("ignore")

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import importlib.util
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import _handback
    from _hook_errors import fault_point, hook_error, repeat_form, system_cap
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR ralph-loop helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "ralph-loop"

# IMPORTANT: Force stdout to use UTF-8 on Windows
# This fixes UnicodeEncodeError when outputting non-ASCII characters
if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    elif hasattr(sys.stdout, "detach"):
        sys.stdout = _io.TextIOWrapper(sys.stdout.detach(), encoding="utf-8", errors="replace")  # type: ignore[union-attr]

# =============================================================================
# Configuration
# =============================================================================

MAX_ITERATIONS = 5  # Safety limit to prevent infinite loops
STATE_TIMEOUT_MINUTES = 30  # Reset state if older than this
STATE_FILE = ".laiath/.ralph-state.json"  # legacy, no-sid callers only
STATE_DIR = ".laiath/.ralph-state"
WORKTREE_YAML = ".laiath/worktree.yaml"
DIR_WORKFLOW = ".laiath"
FILE_CURRENT_TASK = ".current-task"  # legacy pointer file, used only without a session id; see _task_pointer.py

# Only control loop for check agent
TARGET_AGENT = "check"


def _live_children_now(payload):
    """Live non-audit children of the stopping agent (fail-open `[]`): a report judged while a child runs is premature."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import _subagent_live
        return _subagent_live.stop_live_ids(payload)
    except Exception:
        return []



def find_repo_root(start_path: str) -> str | None:
    """Find git repo root from start_path upwards"""
    current = Path(start_path).resolve()
    while current != current.parent:
        if (current / ".git").exists():
            return str(current)
        current = current.parent
    return None


def _tptr():
    if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _task_pointer
    return _task_pointer


_STATE_AGENT_ID = ""


def _state_path(repo_root: str) -> str:
    """Per-session (and per-agent when known) state file `.laiath/.ralph-state/<sid>[-<agent>].json`; no sid -> legacy file."""
    tp = _tptr()
    sid = tp.session_id()
    if sid:
        key = tp._safe(sid) + (("-" + tp._safe(_STATE_AGENT_ID)) if _STATE_AGENT_ID else "")
        return os.path.join(repo_root, STATE_DIR, key + ".json")
    return os.path.join(repo_root, STATE_FILE)


def get_current_task(repo_root: str) -> str | None:
    """Read current task directory path (this session's pointer)"""
    try:
        return _tptr().read_current_task(repo_root) or None
    except Exception:
        return None


def get_verify_commands(repo_root: str) -> list[str]:
    """
    Read verify commands from worktree.yaml.

    Returns list of commands to run, or empty list if not configured.
    Uses simple YAML parsing without external dependencies.
    """
    yaml_path = os.path.join(repo_root, WORKTREE_YAML)
    if not os.path.exists(yaml_path):
        return []

    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Simple YAML parsing for verify section
        # Look for "verify:" followed by list items
        lines = content.split("\n")
        in_verify_section = False
        commands = []

        for line in lines:
            stripped = line.strip()

            # Check for section start
            if stripped.startswith("verify:"):
                in_verify_section = True
                continue

            # Check for new section (not indented, ends with :)
            if (
                not line.startswith(" ")
                and not line.startswith("\t")
                and stripped.endswith(":")
                and stripped != ""
            ):
                in_verify_section = False
                continue

            # If in verify section, look for list items
            if in_verify_section:
                # Skip comments and empty lines
                if stripped.startswith("#") or stripped == "":
                    continue
                # Parse list item (- command)
                if stripped.startswith("- "):
                    cmd = stripped[2:].strip()
                    if cmd:
                        commands.append(cmd)

        return commands
    except Exception:
        return []


def run_verify_commands(repo_root: str, commands: list[str]) -> tuple[bool, str]:
    """
    Run verify commands and return (success, message).

    All commands must pass for success.
    """
    for cmd in commands:
        try:
            result = subprocess.run(
                cmd,
                shell=True,
                cwd=repo_root,
                capture_output=True,
                timeout=120,  # 2 minute timeout per command
            )
            if result.returncode != 0:
                stderr = result.stderr.decode("utf-8", errors="replace")
                stdout = result.stdout.decode("utf-8", errors="replace")
                error_output = stderr or stdout
                # Truncate long output
                if len(error_output) > 500:
                    error_output = error_output[:500] + "..."
                return False, f"Command failed: {cmd}\n{error_output}"
        except subprocess.TimeoutExpired:
            return False, f"Command timed out: {cmd}"
        except Exception as e:
            return False, f"Command error: {cmd} - {str(e)}"

    return True, "All verify commands passed"


def load_state(repo_root: str) -> dict:
    """Load Ralph Loop state from file"""
    state_path = _state_path(repo_root)
    if not os.path.exists(state_path):
        return {"task": None, "iteration": 0, "started_at": None}

    try:
        with open(state_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"task": None, "iteration": 0, "started_at": None}


def _sweep_stale_state(directory: str, keep: str, max_age_s: int = 24 * 3600, limit: int = 200) -> None:
    """Delete per-session state files (`*.json`, `*.json.tmp*`) older than 24 h in `directory`; never `keep` (the current file), bounded."""
    try:
        now = time.time()
        for n, name in enumerate(os.listdir(directory)):
            if n >= limit:
                break
            p = os.path.join(directory, name)
            if p == keep or not (name.endswith(".json") or ".json.tmp" in name):
                continue
            try:
                if os.path.isfile(p) and now - os.path.getmtime(p) > max_age_s:
                    os.remove(p)
            except OSError:
                pass
    except OSError:
        pass


def save_state(repo_root: str, state: dict) -> None:
    """Save Ralph Loop state to file"""
    state_path = _state_path(repo_root)
    try:
        # Ensure directory exists
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        tmp = state_path + ".tmp%d" % os.getpid()
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        os.replace(tmp, state_path)
        if os.path.basename(os.path.dirname(state_path)) == os.path.basename(STATE_DIR):   # never the legacy file's own dir
            _sweep_stale_state(os.path.dirname(state_path), state_path)
    except Exception:
        pass


def _gate():
    spec = importlib.util.spec_from_file_location(
        "implement_tests_gate", os.path.join(os.path.dirname(os.path.abspath(__file__)), "implement-tests-gate.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_CHECK_MODE_TOKEN_RE = re.compile(r"check[-_ ]?mode", re.I)
_TASK_DIR_LINE_RE = re.compile(r"^\s*Task dir:\s*(\S+)", re.M)
_TASK_PATH_RE = re.compile(r"\.laiath/tasks/([\w.-]*[\w])")


def resolve_task_dir(repo_root: str, prompt: str, fallback):
    """The task dir the dispatch names (`Task dir:` line first, then any `.laiath/tasks/<name>` path in the prompt)
    when it holds a task.json; else `fallback` (the current task)."""
    try:
        names = []
        m = _TASK_DIR_LINE_RE.search(prompt or "")
        if m:
            raw = m.group(1).strip()
            while raw.startswith("./"):
                raw = raw[2:]
            raw = raw.rstrip("/")
            if raw.startswith(".laiath/tasks/"):
                raw = raw[len(".laiath/tasks/"):]
            if raw:
                names.append(raw)
        names.extend(_TASK_PATH_RE.findall(prompt or ""))
        for name in names:
            if os.path.isfile(os.path.join(repo_root, ".laiath", "tasks", name, "task.json")):
                return f".laiath/tasks/{name}"
        return fallback
    except Exception:
        return fallback


def is_parent_coordination(repo_root: str, task_dir: str) -> bool:
    """True for a parent task (non-empty `children`) that has no validation-testset.yaml of its own."""
    try:
        d = os.path.join(repo_root, task_dir)
        with open(os.path.join(d, "task.json"), "r", encoding="utf-8") as f:
            data = json.load(f)
        children = data.get("children")
        return isinstance(children, list) and bool(children) and not os.path.isfile(os.path.join(d, "validation-testset.yaml"))
    except Exception:
        return False


def run_record(repo_root: str, task_dir: str, tpath: str | None):
    """(record or None, check_verdict module, prompt): the verdict this agent recorded in its run.

    No transcript, or no agent start in it, means no verdict (fail-closed)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".laiath", "scripts"))
    import check_verdict
    if not tpath or not os.path.isfile(tpath):
        return None, check_verdict, ""
    g = _gate()
    prompt = g._first_user_prompt(tpath)
    start = g._agent_start(tpath)
    if start is None:
        return None, check_verdict, prompt
    return check_verdict.latest(os.path.join(repo_root, task_dir), since=start), check_verdict, prompt


def _escalate_capped(check_verdict, repo_root: str, task_dir: str) -> bool:
    """True when a headless task is past the escalate cap, so no escalate verdict is offered."""
    try:
        return bool(check_verdict.headless_escalates_done(os.path.join(repo_root, task_dir)))
    except Exception:
        return False


def record_block_reason(check_verdict, task_dir: str, prompt: str, iteration: int, capped: bool = False) -> str:
    m = _handback.CHECK_MODE_RE.search(prompt)
    mode = m.group(1) if m else "review|gate"
    sm = re.search(r"CHECK-MODE:\s*(?:review|gate|pr-review)\s+([0-9a-fA-F]{7,40})", prompt)
    sha = sm.group(1) if sm else "<sha>"
    return "\n".join((
        f"ralph-loop: blocked (no-verdict) \u2014 no check verdict was recorded in this run (iteration {iteration}/{MAX_ITERATIONS}; "
        f"task dir {task_dir}; mode {mode}; sha {sha}).",
        f"NEXT: python .laiath/scripts/check_verdict.py record {task_dir} --mode {mode} --sha {sha} "
        f"--verdict {'clear|not_clear' if capped else 'clear|not_clear|escalate'} --reason \"<text>\"  (pick one verdict), then stop again.",
        "DETAIL: RECORD_HINT in .laiath/scripts/check_verdict.py lists the verdict options, the fix-loop-cap and the headless "
        "escalate rule; hooks read only the record, never handback text.",
        f"STOP: the stop is released after iteration {MAX_ITERATIONS}, or when your last message repeats unchanged; "
        "do not retry the same message, record the verdict or escalate.",
    ))


def verify_failed_reason(iteration: int, message: str) -> str:
    """Block text when the verify commands fail, in the hook message contract; the command output is cut to fit."""
    msg = str(message).strip()
    if len(msg.encode("utf-8")) > 600:
        msg = msg.encode("utf-8")[:600].decode("utf-8", "ignore") + " ...(cut)"
    return "\n".join((
        f"ralph-loop: blocked (verify-failed) \u2014 the verification commands failed (iteration {iteration}/{MAX_ITERATIONS}).",
        "NEXT: fix the failures shown in DETAIL, re-run the failing verify command yourself, then stop again.",
        f"STOP: after iteration {MAX_ITERATIONS} the stop is released; if the same failure repeats without progress, report it.",
        "DETAIL: " + msg,
    ))


def emit_allow_note(note: str) -> None:
    """Let the subagent stop.

    SID-009 §3.2: `block` is the ONLY valid top-level `decision` value for
    SubagentStop — there is no `allow`. Allowing a stop means emitting NO
    `decision` field at all. Any informational note must be nested under
    `hookSpecificOutput` (§3.3 / §C C-HK02), never at the top level.
    """
    output = {
        "hookSpecificOutput": {
            "hookEventName": "SubagentStop",
            "additionalContext": note,
        }
    }
    print(json.dumps(output, ensure_ascii=False))


def emit_block(notice: str, reason: str) -> None:
    """Prevent the subagent from stopping with a top-level `decision: "block"`. `reason` holds
    the full text of what the subagent must do next (it becomes the subagent's next
    instruction); `notice` is a one-sentence plain `systemMessage` for the user."""
    output = {"decision": "block", "reason": repeat_form(NAME, _PAYLOAD, reason), "systemMessage": system_cap(notice)}
    print(json.dumps(output, ensure_ascii=False))


def stop_attempt_fingerprint(agent_id: str, agent_output: str) -> str:
    """Identify one concrete stop attempt: which subagent, and what it last said.

    Two SubagentStop events with the same fingerprint mean the subagent made no
    observable progress between them, i.e. it is the same underlying stop
    attempt being re-delivered rather than a fresh one after real work.
    """
    digest = hashlib.sha256(agent_output.encode("utf-8", "replace")).hexdigest()
    return f"{agent_id}:{digest}"


def block_and_record(
    repo_root: str, state: dict, fingerprint: str, notice: str, reason: str
) -> None:
    """Block the stop and remember which stop attempt we blocked, so the same
    attempt is never blocked twice (see the loop-protection note in main())."""
    state["last_blocked_fingerprint"] = fingerprint
    save_state(repo_root, state)
    emit_block(notice, reason)


_PAYLOAD = None


def _valid_pause_hit(payload, role, kinds=None):
    """A valid pause (live agent, ...) means the stop is a wait, not a report: emit `valid_pause.hit`
    and return True. `kinds` limits the honoured kinds. Any failure returns False and the old check runs (fail open)."""
    try:
        import time
        from _valid_pause import valid_pause
        p = valid_pause(payload, role)
        if p is None or (kinds is not None and p.kind not in kinds):
            return False
        try:
            from _hook_errors import append_event
            sid = payload.get("session_id")
            append_event(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or "",
                         {"event_name": "valid_pause.hit", "timestamp": time.time(), "session_id": sid if isinstance(sid, str) else "",
                          "hook": NAME, "role": role, "kind": p.kind,
                          **(getattr(p, "extra", None) or {})})
        except Exception:
            pass
        return True
    except Exception:
        return False


def main():
    global _PAYLOAD
    try:
        _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
        if not _raw.strip():
            sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
        input_data = json.loads(_raw)
    except Exception as e:
        # If can't parse input, allow stop
        hook_error(NAME, e, None, "open")
    _PAYLOAD = input_data
    fault_point(NAME)

    # Get event info
    hook_event = input_data.get("hook_event_name", "")

    # Only handle SubagentStop event
    if hook_event != "SubagentStop":
        sys.exit(0)

    # Loop protection (SID-009 §3.3 / §5.2 gotcha #4 / §P loop-protection row)
    # is enforced below, once the state file is loaded — NOT as a blanket early
    # exit here. `stop_hook_active` is true on every SubagentStop inside a retry
    # chain this hook started, so exiting on it unconditionally would cap the
    # loop at a single block and make the MAX_ITERATIONS ceiling unreachable.
    stop_hook_active = bool(input_data.get("stop_hook_active"))

    # Get subagent info.
    # SID-009 §2.2: SubagentStop carries `agent_type` (no `subagent_type` / `prompt` field).
    agent_type = input_data.get("agent_type", "")
    agent_id = input_data.get("agent_id", "") or ""
    global _STATE_AGENT_ID
    _STATE_AGENT_ID = agent_id
    try:
        _tptr().set_payload(input_data)
    except Exception:
        pass
    agent_output = _handback.report_text(input_data)
    cwd = input_data.get("cwd", os.getcwd())

    # Only control check agent
    if agent_type != TARGET_AGENT:
        sys.exit(0)
    if _live_children_now(input_data):
        sys.exit(0)  # A live child or background task: its result is not in the report yet; subagent-live-hold owns the stop
    if _valid_pause_hit(input_data, "subagent", ("live-agent", "live-shell", "wait-line")):
        sys.exit(0)  # a live-only pause is not a final report (a delivered hand-back must not release the verdict check)

    # NOTE: there is no finish-phase bypass here. The `[finish]` marker lives in
    # the Agent *invocation prompt* (see inject-subagent-context.py), and
    # SubagentStop exposes no invocation-prompt field (SID-009 §2.2) to key off.

    # Find repo root
    repo_root = find_repo_root(cwd)
    if not repo_root:
        sys.exit(0)

    # Get current task
    task_dir = get_current_task(repo_root)
    try:
        _tp = input_data.get("agent_transcript_path")
        _first_prompt = _gate()._first_user_prompt(_tp) if _tp and os.path.isfile(_tp) else ""
    except Exception:
        _first_prompt = ""
    task_dir = resolve_task_dir(repo_root, _first_prompt or "", task_dir)
    if not task_dir:
        sys.exit(0)

    # Load state
    state = load_state(repo_root)

    # Reset state if task changed or state is too old
    should_reset = False
    if state.get("task") != task_dir:
        should_reset = True
    elif state.get("started_at"):
        try:
            started = datetime.fromisoformat(state["started_at"])
            if (datetime.now() - started).total_seconds() > STATE_TIMEOUT_MINUTES * 60:
                should_reset = True
        except (ValueError, TypeError):
            should_reset = True

    if should_reset:
        state = {
            "task": task_dir,
            "iteration": 0,
            "started_at": datetime.now().isoformat(),
            "last_blocked_fingerprint": "",
        }

    # Loop protection, narrowed (SID-009 §5.2 gotcha #4 / §P): never block the
    # SAME stop attempt twice. If Claude Code is re-running because a stop hook
    # blocked AND the subagent's last message is byte-identical to the one we
    # already blocked on, it made no progress — let it stop instead of feeding
    # the 8-consecutive-block cap. A different message means real work happened,
    # so the iteration counter below still governs (and its MAX_ITERATIONS=5
    # ceiling keeps total blocks under Claude Code's cap of 8 regardless).
    fingerprint = stop_attempt_fingerprint(agent_id, agent_output)
    if stop_hook_active and state.get("last_blocked_fingerprint") == fingerprint:
        sys.exit(0)

    # Increment iteration
    state["iteration"] = state.get("iteration", 0) + 1
    current_iteration = state["iteration"]

    # Save state
    save_state(repo_root, state)

    # Safety check: max iterations
    if current_iteration >= MAX_ITERATIONS:
        # Allow stop, reset state for next run
        state["iteration"] = 0
        state["last_blocked_fingerprint"] = ""
        save_state(repo_root, state)
        emit_allow_note(
            f"[RALPH LOOP] Max iterations ({MAX_ITERATIONS}) reached. "
            "No longer blocking, to prevent an infinite loop."
        )
        sys.exit(0)

    # Every check agent must have recorded a verdict in this run (before any verify command).
    record, check_verdict, prompt = run_record(
        repo_root, task_dir, input_data.get("agent_transcript_path"))
    # A verification-only check dispatch (non-empty prompt, no CHECK-MODE token of any spelling) has no mode or sha to record:
    # skip the verdict demand and still run the verify commands below. An empty prompt, or a prompt naming a
    # mistyped check-mode line (HB34), stays fail-closed so a real review/gate dispatch never escapes the demand.
    exempt = is_parent_coordination(repo_root, task_dir)
    if record is None and not exempt and not (prompt and not _CHECK_MODE_TOKEN_RE.search(prompt)):
        block_and_record(
            repo_root, state, fingerprint,
            f"[CHECK BLOCKED] The check agent has not recorded a verdict yet (iteration {current_iteration}/{MAX_ITERATIONS}).",
            record_block_reason(check_verdict, task_dir, prompt, current_iteration,
                                capped=_escalate_capped(check_verdict, repo_root, task_dir)))
        sys.exit(0)

    verify_commands = get_verify_commands(repo_root)

    if verify_commands:
        # Use programmatic verification
        passed, message = run_verify_commands(repo_root, verify_commands)

        if not passed:
            block_and_record(
                repo_root,
                state,
                fingerprint,
                f"[CHECK BLOCKED] The check verification failed (iteration {current_iteration}/{MAX_ITERATIONS}).",
                verify_failed_reason(current_iteration, message),
            )
            sys.exit(0)

    state["iteration"] = 0
    state["last_blocked_fingerprint"] = ""
    save_state(repo_root, state)
    sys.exit(0)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, _PAYLOAD if isinstance(_PAYLOAD, dict) else None, "open")
