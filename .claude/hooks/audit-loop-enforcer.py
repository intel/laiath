#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Audit Loop Enforcer — SubagentStop hook for task-done-audit.

When the task-done-audit subagent finishes with verdict CONDITIONAL or FAIL,
this hook injects `additionalContext` into the main agent's next turn
instructing it to: (a) fix the gaps the audit reported, and (b) re-invoke
Agent(subagent_type="task-done-audit") for verification. Loops until PASS
or max iterations reached.

Distinction from ralph-loop.py (which controls the `check` subagent):
- task-done-audit is READ-ONLY — cannot self-fix. We cannot use
  {"decision": "block"} because that would re-enter the audit subagent to
  "try again" on unchanged code, which accomplishes nothing.
- Instead we return `additionalContext` so the MAIN AGENT receives the
  iterate-fix-and-re-audit instruction on its next turn.

State file: per session `.laiath/.audit-loop-state/<safe-sid>.json` (legacy `.laiath/.audit-loop-state.json` only when there is no sid)
- Tracks {task, iteration, last_verdict, started_at} per audit loop.
- Resets when task changes OR state is older than STATE_TIMEOUT_MINUTES.

Trigger: SubagentStop + agent_type=="task-done-audit" (SID-009 §2.2)
Output:  hookSpecificOutput.additionalContext (SID-009 §3.3 — must be nested,
         never top-level). No decision:block — audit is read-only.

Bypass:
- env SKIP_AUDIT_LOOP=1 (whole session)
- the audit subagent's own last message (`last_assistant_message`) contains
  SKIP_AUDIT_LOOP (per-invocation). SubagentStop exposes no user-prompt field
  (SID-009 §2.2), so there is no prompt-based bypass.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error
    import _handback
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR audit-loop-enforcer helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "audit-loop-enforcer"

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


TARGET_AGENT = "task-done-audit"
MAX_AUDIT_ITERATIONS = 3
STATE_TIMEOUT_MINUTES = 60
STATE_FILE = ".laiath/.audit-loop-state.json"  # legacy, no-sid callers only
STATE_DIR = ".laiath/.audit-loop-state"

import _task_pointer as _tp


def _state_path(repo_root: str) -> str:
    """Per-session state file `.laiath/.audit-loop-state/<sid>.json`; no session id -> the legacy single file."""
    sid = _tp.session_id()
    if sid:
        return os.path.join(repo_root, STATE_DIR, _tp._safe(sid) + ".json")
    return os.path.join(repo_root, STATE_FILE)


# Verdict regex tolerates several forms the audit agent emits:
#   **Verdict:** PASS
#   Verdict: CONDITIONAL
#   **Verdict**: FAIL
# Case-insensitive. Captures the verdict token in group 1.
_VERDICT_RE = re.compile(
    r"(?:\*\*)?verdict(?:\*\*)?\s*:\s*\*?\*?\s*(PASS|CONDITIONAL|FAIL)\b",
    re.IGNORECASE,
)


def find_repo_root(start: str) -> str:
    p = os.path.normpath(os.path.abspath(start))
    for _ in range(20):
        if os.path.exists(os.path.join(p, ".git")):  # file in a git worktree
            return p
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return os.path.normpath(os.path.abspath(start))


def parse_verdict(agent_output: str) -> str | None:
    """Return 'PASS' / 'CONDITIONAL' / 'FAIL' or None if unparseable."""
    if not agent_output:
        return None
    m = _VERDICT_RE.search(agent_output)
    if not m:
        return None
    return m.group(1).upper()


def extract_gap_summary(agent_output: str) -> str:
    """Extract the '## 2. Gap List' section (or similar) for re-injection.

    Best-effort: grabs lines starting from a 'Gap' heading until the next
    top-level heading. Trimmed to ~2000 chars to bound context cost.
    """
    if not agent_output:
        return ""
    lines = agent_output.splitlines()
    out: list[str] = []
    in_section = False
    for line in lines:
        stripped = line.strip()
        if re.match(r"^#{1,3}\s*2\.\s*Gap\s*List\b", stripped, re.IGNORECASE):
            in_section = True
            out.append(line)
            continue
        if in_section:
            # Stop at next top-level section (## 3., ## Recommended, ## Architecture...)
            if re.match(r"^#{1,3}\s*(3\.|Recommended|Architecture|\d+\.|Refactor|Relevant)", stripped, re.IGNORECASE):
                break
            out.append(line)
    text = "\n".join(out).strip()
    if len(text) > 2000:
        text = text[:2000] + "\n... (truncated)"
    return text


def extract_recommended_actions(agent_output: str) -> str:
    """Extract the 'Recommended Actions' section (bounded). Best-effort."""
    if not agent_output:
        return ""
    lines = agent_output.splitlines()
    out: list[str] = []
    in_section = False
    for line in lines:
        stripped = line.strip()
        if re.match(r"^#{1,3}\s*Recommended\s*Actions", stripped, re.IGNORECASE):
            in_section = True
            out.append(line)
            continue
        if in_section:
            if re.match(r"^#{1,3}\s*(Relevant|\d+\.|##)", stripped):
                break
            out.append(line)
    text = "\n".join(out).strip()
    if len(text) > 2000:
        text = text[:2000] + "\n... (truncated)"
    return text


def load_state(repo_root: str) -> dict:
    path = _state_path(repo_root)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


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
    path = _state_path(repo_root)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp%d" % os.getpid()
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
        if os.path.basename(os.path.dirname(path)) == os.path.basename(STATE_DIR):   # never the legacy file's own dir
            _sweep_stale_state(os.path.dirname(path), path)
    except OSError:
        pass


def clear_state(repo_root: str) -> None:
    path = _state_path(repo_root)
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def read_current_task(repo_root: str) -> str:
    return _tp.read_current_task(repo_root) or ""


def _design_doc_reminder_block(repo_root: str, task_dir: str) -> str:
    """Inline the design-doc reminder previously fired by
    post-task-design-doc-reminder.py on PostToolUse:TaskUpdate.

    Checks SKIP_DESIGN_DOC markers on the task AND env var. Returns a
    ready-to-inject string for audit-loop-enforcer's PASS branch, or an
    empty-string-friendly placeholder when skipped.
    """
    # Global bypass
    if os.environ.get("SKIP_DESIGN_DOC", "") in ("1", "true", "True"):
        return (
            "[DESIGN DOC] Skipped per SKIP_DESIGN_DOC=1 env var. "
            "Proceed to report to user."
        )

    # Per-task bypass: read task.json and scan description/subject/title.
    if task_dir:
        task_json_path = os.path.join(repo_root, task_dir, "task.json")
        if os.path.isfile(task_json_path):
            try:
                with open(task_json_path, "r", encoding="utf-8") as f:
                    tj = json.load(f) or {}
                for field in ("description", "subject", "title"):
                    val = tj.get(field, "") or ""
                    if "SKIP_DESIGN_DOC" in val:
                        return (
                            f"[DESIGN DOC] Skipped — task.json.{field} "
                            "contains SKIP_DESIGN_DOC. Proceed to "
                            "report to user."
                        )
            except (OSError, json.JSONDecodeError):
                pass

    task_arg = os.path.basename(task_dir) if task_dir else "<task-name>"
    task_design_doc_path = (
        f"{task_dir}/design-doc.md" if task_dir
        else ".laiath/tasks/<task>/design-doc.md"
    )
    return (
        "[DESIGN DOC REQUIRED — next step]\n"
        f"Task: {task_dir or '(unknown — no task bound to this session; see `task.py current`)'}\n"
        "\n"
        "Audit PASSed. Now capture the design / implementation / status "
        "into the task workspace by invoking the skill:\n"
        "\n"
        "  Skill(skill=\"laiath:task-design-doc\", "
        f"args=\"{task_arg}\")\n"
        "\n"
        "The skill writes a single file co-located with the task:\n"
        f"  - {task_design_doc_path}   (HLD+LLD+SAS+Status, single workspace file)\n"
        "\n"
        "No K-NNN pointer is issued and no INDEX is updated — design docs "
        "live with the task per HLD §2.1 co-location.\n"
        "\n"
        "Cross-task wisdom: if this task produced an architecturally-reusable "
        "trade-off, promote it manually to the design-trade-off registry "
        "(per memory `feedback_k085_per_phase`). This is a separate, manual "
        "persistence step — not triggered by this skill.\n"
    )


def emit_context(note: str) -> None:
    """Emit non-blocking feedback to the main agent.

    SID-009 §3.3 (SubagentStop row) / §C C-HK02: `additionalContext` MUST be
    nested under `hookSpecificOutput` — at the top level it parses fine but is
    silently dropped. No `decision` key is emitted, so the subagent is allowed
    to stop (§3.2: `block` is the only valid `decision` value).
    """
    output = {
        "hookSpecificOutput": {
            "hookEventName": "SubagentStop",
            "additionalContext": note,
        }
    }
    print(json.dumps(output, ensure_ascii=False))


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
                          "hook": NAME, "role": role, "kind": p.kind, **(getattr(p, "extra", None) or {})})
        except Exception:
            pass
        return True
    except Exception:
        return False


def main() -> None:
    global _PAYLOAD
    # Global bypass
    if os.environ.get("SKIP_AUDIT_LOOP", "") in ("1", "true", "True"):
        sys.exit(0)

    try:
        _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
        if not _raw.strip():
            sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
        payload = json.loads(_raw)
        _tp.set_payload(payload)
    except Exception as e:
        hook_error(NAME, e, None, "open")
    _PAYLOAD = payload
    fault_point(NAME)

    if payload.get("hook_event_name") != "SubagentStop":
        sys.exit(0)

    # Loop protection (SID-009 §3.3 / §5.2 gotcha #4 / §P): if a stop hook is
    # already driving a re-run, do not re-enter the loop logic.
    if payload.get("stop_hook_active"):
        sys.exit(0)

    # SID-009 §2.2: SubagentStop carries `agent_type` and `last_assistant_message`
    # (there is no `subagent_type` / `agent_output` / `prompt` field on this event).
    if payload.get("agent_type") != TARGET_AGENT:
        sys.exit(0)

    if _valid_pause_hit(payload, "subagent", ("live-agent", "live-shell", "wait-line")):
        sys.exit(0)  # a live-only pause is not a final report (a delivered hand-back must not release the verdict check)

    agent_output = _handback.report_text(payload)

    # Per-turn bypass
    if "SKIP_AUDIT_LOOP" in agent_output:
        sys.exit(0)

    cwd = payload.get("cwd", os.getcwd())
    repo_root = find_repo_root(cwd)

    verdict = parse_verdict(agent_output)

    # On PASS (or unparseable — assume main agent handles), clear state.
    if verdict is None:
        # Unparseable: don't gate — main agent decides. Clear state so a
        # stale counter doesn't leak into a later audit.
        clear_state(repo_root)
        sys.exit(0)

    if verdict == "PASS":
        clear_state(repo_root)
        task_dir = read_current_task(repo_root)
        design_doc_block = _design_doc_reminder_block(repo_root, task_dir)
        emit_context(
            "[AUDIT LOOP] Verdict: PASS. Audit loop state cleared.\n"
            "\n"
            + design_doc_block
        )
        sys.exit(0)

    # CONDITIONAL or FAIL: determine whether to iterate.
    task_dir = read_current_task(repo_root)
    state = load_state(repo_root)

    # Reset state on task change or timeout.
    reset = False
    if state.get("task") != task_dir:
        reset = True
    else:
        started_at = state.get("started_at", "")
        if started_at:
            try:
                started = datetime.fromisoformat(started_at)
                if (datetime.now() - started).total_seconds() > STATE_TIMEOUT_MINUTES * 60:
                    reset = True
            except ValueError:
                reset = True
    if reset:
        state = {
            "task": task_dir,
            "iteration": 0,
            "started_at": datetime.now().isoformat(),
            "last_verdict": "",
        }

    state["iteration"] = state.get("iteration", 0) + 1
    state["last_verdict"] = verdict
    iteration = state["iteration"]
    save_state(repo_root, state)

    gap_summary = extract_gap_summary(agent_output)
    recommended = extract_recommended_actions(agent_output)

    if iteration >= MAX_AUDIT_ITERATIONS:
        # Max iterations: one next step (remediation subagent), no menu. Clear state so the next fresh task starts at 0.
        clear_state(repo_root)
        reason = (
            f"[AUDIT LOOP — MAX ITERATIONS REACHED]\n"
            f"Task: {task_dir or '(unknown)'}\n"
            f"Iteration: {iteration}/{MAX_AUDIT_ITERATIONS}\n"
            f"Latest verdict: {verdict}\n"
            "\n"
            "The audit loop has run the maximum number of iterations without "
            "reaching PASS. Do NOT silently iterate further. Next step:\n"
            "\n"
            "  Summarize the persistent gaps (the gap list from the latest "
            "audit, excerpted below) and dispatch a remediation subagent "
            "(`debug`) with that list to fix them. The counter is reset, so a "
            "fresh audit loop runs after the fix lands.\n"
            "\n"
            "Do NOT re-invoke task-done-audit before that fix lands. "
            "Do NOT declare the work done yourself.\n"
            "\n"
            "--- Latest Gap List ---\n"
            f"{gap_summary or '(could not extract gap list from audit output)'}\n"
            "\n"
            "--- Recommended Actions ---\n"
            f"{recommended or '(could not extract recommended actions)'}\n"
        )
    else:
        remaining = MAX_AUDIT_ITERATIONS - iteration
        reason = (
            f"[AUDIT LOOP — ITERATE]\n"
            f"Task: {task_dir or '(unknown)'}\n"
            f"Iteration: {iteration}/{MAX_AUDIT_ITERATIONS} "
            f"(remaining: {remaining})\n"
            f"Verdict: {verdict}\n"
            "\n"
            "The audit returned a non-PASS verdict. Auto-fix loop active. Do:\n"
            "\n"
            "  1. Review the gap list and recommended actions below.\n"
            "  2. Implement the concrete fixes (HIGH/MEDIUM gaps are "
            "     mandatory; a LOW gap follows CLAUDE.md §8 *LOW findings*: "
            "     it needs a true FIXED / REBUTTED / DEFERRED <class> "
            "     disposition in check-findings.md, the same standard check uses).\n"
            "  3. Typecheck to confirm the fixes compile; re-run the cases "
            "     `validation_status.py run <task> --stale --target <failing ids>` selects "
            "     (no testset: the relevant tests).\n"
            "  4. Re-invoke the audit subagent:\n"
            "\n"
            "         Agent(\n"
            "             subagent_type=\"task-done-audit\",\n"
            "             description=\"Re-audit after gap fixes (iteration "
            f"            {iteration + 1})\",\n"
            "             prompt=\"Re-audit the same task. The prior audit "
            "returned " + verdict + " with the gaps listed in the transcript. "
            "I have applied fixes; verify each fix and produce a fresh "
            "4-point report.\"\n"
            "         )\n"
            "\n"
            "Do NOT declare the work done until the audit returns PASS, or "
            "the max-iteration escalation path is reached.\n"
            "\n"
            "--- Gap List (from latest audit) ---\n"
            f"{gap_summary or '(could not extract gap list — re-read the audit output above)'}\n"
            "\n"
            "--- Recommended Actions ---\n"
            f"{recommended or '(could not extract — re-read the audit output above)'}\n"
        )

    emit_context(reason)
    sys.exit(0)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, _PAYLOAD if isinstance(_PAYLOAD, dict) else None, "open")
