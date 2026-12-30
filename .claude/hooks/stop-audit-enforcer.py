#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Stop Audit Enforcer — catches verbal "done" claims that bypass TaskUpdate/TodoWrite.

Problem this solves: `post-task-done-audit-reminder.py` and `post-step-done-audit-reminder.py`
only fire on `PostToolUse:TaskUpdate` and `PostToolUse:TodoWrite`. If the main agent
declares a task complete in natural-language output without calling either tool, no
audit hook triggers. This hook runs on `Stop` (end of main-agent turn) and enforces
the audit when a done-claim slipped through without an audit run.

Trigger:  Stop event
Action:   Reads the session transcript; finds in the CURRENT (final) assistant turn:
          (a) whole-task done-claim phrases in assistant text (task / all / all work
              + complete, or nothing left to do; a sub-step or in-progress report such
              as `Build+ULT 已完成` ("Build+ULT done") is not a claim),
          (b) whether a `task-done-audit` subagent was invoked in recent turns.
          If (a) and not (b) => returns {"decision": "block", "reason": ...} so
          Claude re-enters to run the audit. Otherwise exits 0.

Bypass:   env SKIP_DONE_AUDIT=1, OR stop_hook_active=True (loop-prevention), OR the
          user's last turn contains 'SKIP_DONE_AUDIT', OR headless (`LAIATH_HEADLESS_GOAL=1`;
          check + red-team cover PRD->case coverage there).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, repeat_form, system_cap
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR stop-audit-enforcer helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "stop-audit-enforcer"

if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


DONE_CLAIM_PATTERNS = [
    # Whole-task done claims only (task / all / all work + complete, or nothing left to do).
    # A sub-step or in-progress report (`Build+ULT 已完成`, `t17 已完成`, i.e. "done") is not a claim.
    # English (word-boundaried to avoid matching 'completely', 'finishing touches', etc.)
    r"\bnothing\s+to\s+(complete|finish|do|implement)\b(?!\s+with\b)",
    r"\b(task|work|everything)\s+(has|had|is|was)\s+already\s+(shipped|complete|completed|done|finished|landed|merged)\b",
    # named item = sub-step: skip a subject right after `<digit> ` (`WP1 task is done`)
    r"(?<!\d\s)\btask\s+is\s+(complete|completed|done|finished)\b",
    # named item = sub-step: skip a subject right after `<digit> ` (`WP1 implementation is complete`)
    r"(?<!\d\s)\b(work|implementation|feature)\s+is\s+(complete|completed|done|finished|shipped)\b",
    # condition: `All done with smoke, ...` is a sub-step report
    r"\ball\s+done\b(?!\s+with\b)",
    r"\ball\s+p\d+\s*.{0,5}\s*p\d+\s+(implemented|complete|completed|done)\b",
    # Chinese
    # named item = sub-step: 任务/工作 (task/work) only as clause subject or after 本/此/这/该/当前/整个/整体(次|个|项)(的) (this/that/current/whole + measure word); needs 已/全部 (already/all) before or 了 (aspect particle) after; skip a following 后/前/再/时 (after/before/again/when)
    r"(?:(?:^|(?<=[，。,.!！?？；;:：、\n*]))\s*|(?:本|此|这|该|当前|整个|整体)(?:次|个|项)?的?)(任务|工作)(都)?(?:(已经|已|全部)(完成|结束|搞定|归档)|(完成|结束|搞定)了)(?!\s*(后|之后|以后|前|之前|以前|再|时))",
    # named item = sub-step: skip a count word before 全部 (all) (`34 项`, "34 items"); negation: skip 没/未/没有 (not/not yet/have not) (`还没全部完成`, "not all done yet");
    # condition/future: skip a following 后/前/再/时 (after/before/again/when) (`全部完成后再...`, "after all done, then ...")
    r"(?<![没未项个条])(?<!没有)(全部|所有工作|所有任务)(都)?(已经|已)?(完成|搞定)(?!\s*(后|之后|以后|前|之前|以前|再|时))",
    r"收尾完成",
    r"没什么要做的",
    r"无需.{0,4}实现",
    r"无事可做",
]

AUDIT_INVOCATION_PATTERNS = [
    # Agent tool call with subagent_type="task-done-audit"
    r'"subagent_type"\s*:\s*"task-done-audit"',
    r"subagent_type\s*=\s*[\"']task-done-audit[\"']",
]

# How many recent transcript entries (in reverse) to scan for an audit invocation.
# Rationale: an audit run in the same turn that issues the done-claim must be nearby.
AUDIT_LOOKBACK_ENTRIES = 80


def _load_jsonl(path: str) -> list[dict]:
    if not path or not os.path.exists(path):
        return []
    out: list[dict] = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return out


def build_block_reason(done_hits) -> str:
    """Stop block text in the hook message contract (verdict, NEXT, STOP, DETAIL)."""
    return "\n".join((
        "stop-audit-enforcer: blocked (done-audit-missing) - your reply declares work complete but no `task-done-audit` "
        f"subagent ran in the recent transcript window (matched: {list(done_hits[:3])}).",
        'NEXT: run Agent(subagent_type="task-done-audit", description="Post-claim done audit", prompt="<audit prompt in DETAIL>"), '
        'then relay the verdict and headline findings to the user before stopping.',
        "DETAIL: prompt = Audit the work just declared complete; 5-point report: done-vs-spec, gaps, architecture compliance vs "
        "docs/architecture/authoritative-architecture.md, refactor intent alignment, claim-audit status (.claim-ledger claims PASS or closed); "
        "cite file:line; PASS/CONDITIONAL/FAIL with Recommended Actions.",
        "DETAIL: rule `feedback_post_task_check` (one subagent, not Task Force or Agent Teams).",
        "STOP: if blocked again after the audit ran, report the audit verdict; do not claim completion without it.",
    ))


def _extract_text_from_content(content) -> str:
    """Flatten a Claude message `content` field into a single searchable string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type", "")
            if btype == "text":
                pieces.append(block.get("text", "") or "")
            elif btype == "tool_use":
                # Serialize tool_use name + input so we can detect Agent(task-done-audit)
                name = block.get("name", "") or ""
                tool_input = block.get("input", {}) or {}
                try:
                    pieces.append(
                        f"<tool_use name={name}>{json.dumps(tool_input, ensure_ascii=False)}</tool_use>"
                    )
                except (TypeError, ValueError):
                    pieces.append(f"<tool_use name={name}>{tool_input}</tool_use>")
        return "\n".join(pieces)
    return str(content)


def _last_assistant_text(entries: list[dict]) -> str:
    """Return the most recent assistant message's text (final turn only)."""
    for entry in reversed(entries):
        # Claude Code transcript entries have shape like:
        # {"type": "assistant", "message": {"role": "assistant", "content": [...]}, ...}
        etype = entry.get("type", "")
        if etype != "assistant":
            continue
        msg = entry.get("message", {}) or {}
        role = msg.get("role", "")
        if role != "assistant":
            continue
        content = msg.get("content")
        text = _extract_text_from_content(content)
        if text:
            return text
    return ""


def _last_user_text(entries: list[dict]) -> str:
    """Return the most recent user message's text (to check for SKIP marker)."""
    for entry in reversed(entries):
        etype = entry.get("type", "")
        if etype != "user":
            continue
        msg = entry.get("message", {}) or {}
        content = msg.get("content")
        text = _extract_text_from_content(content)
        if text:
            return text
    return ""


def _recent_transcript_text(entries: list[dict], n: int = AUDIT_LOOKBACK_ENTRIES) -> str:
    """Concatenated text of the last N transcript entries (both roles)."""
    tail = entries[-n:] if len(entries) > n else entries
    pieces: list[str] = []
    for entry in tail:
        msg = entry.get("message", {}) or entry
        content = msg.get("content") if isinstance(msg, dict) else None
        pieces.append(_extract_text_from_content(content))
    return "\n".join(pieces)


def _is_readonly_status_turn(entries: list[dict]) -> bool:
    """Exempt a status-only reply when the transcript slice after the most recent `task-done-audit` invocation
    (or session start) executed >= 1 read-only inspection tool (`Read`, `Grep`, `Glob`) and 0 mutating, `Bash`, `Agent`/`Task`,
    or task-update tool calls."""
    last_audit_idx = -1
    for i, entry in enumerate(entries):
        msg = entry.get("message", {}) or entry
        content = msg.get("content") if isinstance(msg, dict) else None
        blob = _extract_text_from_content(content)
        if blob and _matches_any(blob, AUDIT_INVOCATION_PATTERNS):
            last_audit_idx = i
    window = entries[last_audit_idx + 1:]
    readonly_tools = {"Read", "Grep", "Glob"}
    readonly_count = 0
    for entry in window:
        if entry.get("type") != "assistant":
            continue
        msg = entry.get("message", {}) or {}
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            name = block.get("name", "") or ""
            if name in readonly_tools:
                readonly_count += 1
            else:
                return False
    return readonly_count >= 1


def _matches_any(text: str, patterns: list[str]) -> list[str]:
    """Return the list of pattern strings that matched (for reporting)."""
    if not text:
        return []
    hits: list[str] = []
    for pat in patterns:
        try:
            if re.search(pat, text, flags=re.IGNORECASE):
                hits.append(pat)
        except re.error:
            continue
    return hits


_PAYLOAD = None


def _research_task(payload) -> bool:
    try:
        root = (os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or os.getcwd())
        import _task_pointer
        _task_pointer.set_payload(payload)
        ptr = (_task_pointer.read_current_task(root, payload) or "").strip()
        if not ptr:
            return False
        p = Path(ptr)
        if p.is_absolute():
            task_dir = p
        elif ptr.startswith(".laiath/"):
            task_dir = Path(root) / ptr
        else:
            task_dir = Path(root) / ".laiath" / "tasks" / ptr
        data = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
        meta = data.get("meta")
        return isinstance(meta, dict) and meta.get("workflow") == "research"
    except Exception:
        return False


def _valid_pause_hit(payload, role):
    """A valid pause (kinds user-pause, live-agent, live-shell, validation-job, wait-line) means main waits, not reports:
    emit `valid_pause.hit` and return True. Any failure returns False and the old check runs (fail open)."""
    try:
        import time
        from _valid_pause import valid_pause
        p = valid_pause(payload, role)
        if p is None:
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
    if os.environ.get("LAIATH_HEADLESS_GOAL") == "1":
        sys.exit(0)
    # Global bypass
    if os.environ.get("SKIP_DONE_AUDIT", "") in ("1", "true", "True"):
        sys.exit(0)

    try:
        _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
        if not _raw.strip():
            sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
        payload = json.loads(_raw)
    except Exception as e:
        hook_error(NAME, e, None, "open")
    _PAYLOAD = payload
    fault_point(NAME)

    if payload.get("hook_event_name") != "Stop":
        sys.exit(0)
    if _valid_pause_hit(payload, "main"):
        sys.exit(0)  # a valid pause is not a final report
    if _research_task(payload):
        sys.exit(0)

    # Loop-prevention: if a previous Stop hook already blocked, don't block again.
    if payload.get("stop_hook_active"):
        sys.exit(0)

    transcript_path = payload.get("transcript_path", "") or ""
    entries = _load_jsonl(transcript_path)
    if not entries:
        sys.exit(0)

    assistant_text = _last_assistant_text(entries)
    if not assistant_text:
        sys.exit(0)

    # Per-turn bypass: user explicitly asked to skip in their last prompt
    user_text = _last_user_text(entries)
    if "SKIP_DONE_AUDIT" in user_text or "SKIP_DONE_AUDIT" in assistant_text:
        sys.exit(0)

    done_hits = _matches_any(assistant_text, DONE_CLAIM_PATTERNS)
    if not done_hits:
        sys.exit(0)
    bg = payload.get("background_tasks")
    if isinstance(bg, list) and any(not isinstance(b, dict) or b.get("status") in (None, "running") for b in bg):
        sys.exit(0)  # main ends its turn to wait on a live background task or agent: a done-claim text here is not a final report

    # Audit-relay guard: if the assistant's own reply mentions "task-done-audit"
    # (literal), it is relaying or discussing audit output, not issuing an
    # independent done-claim. This protects against the false-positive where a
    # long intervening turn scrolls the real `Agent(task-done-audit)` tool_use
    # past AUDIT_LOOKBACK_ENTRIES while the assistant is still summarizing the
    # audit's verdict.
    #
    # NOTE: this guard is intentionally liberal — a motivated agent could bypass
    # it by typing "task-done-audit" in a reply without ever invoking the
    # subagent. That is acceptable because (a) SKIP_DONE_AUDIT is the canonical
    # willing-actor bypass, (b) abuse requires deliberate string injection which
    # is more work than just using the documented bypass, and (c) blocking a
    # legitimate audit-result relay would be worse UX than allowing rare abuse.
    if "task-done-audit" in assistant_text.lower():
        sys.exit(0)

    recent_blob = _recent_transcript_text(entries)
    audit_hits = _matches_any(recent_blob, AUDIT_INVOCATION_PATTERNS)
    if audit_hits:
        # Audit already ran in the nearby window — trust it, don't double-block.
        sys.exit(0)

    if _is_readonly_status_turn(entries):
        sys.exit(0)

    reason = build_block_reason(done_hits)

    # Block the stop; Claude will receive `reason` as a new instruction and re-enter.
    print(json.dumps({"decision": "block", "reason": repeat_form(NAME, payload, reason)}, ensure_ascii=False))
    sys.exit(0)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, _PAYLOAD if isinstance(_PAYLOAD, dict) else None, "open")
