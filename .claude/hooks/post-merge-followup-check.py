#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Post-Merge Follow-up Check - PreToolUse Hook for Bash git commit

Scans staged commit messages for deferred-work markers (Deviation, Follow-up,
TODO, defer(red), "flag for follow-up") and blocks the commit if no tracker
reference (#NN, TODO(#NN)) is found within 80 characters of the marker.

Rationale: over the past three sprints of LAIATH work, ~5 deferred items
landed inside PR descriptions with markers like "Deviation" or "Follow-up"
but were never captured in any tracker. They became invisible within a week.
This hook blocks that failure mode at the commit boundary.

Hook input  (stdin JSON): { "tool_name": "Bash", "tool_input": { "command": "..." } }
Hook output (stdout JSON):
  - Pass:  sys.exit(0) (silent)
  - Block: { "systemMessage": "<one plain sentence for the user>",
             "hookSpecificOutput": { "hookEventName": "PreToolUse",
                                     "permissionDecision": "deny",
                                     "permissionDecisionReason": "<full fix instructions for the agent>" } }

Override escape hatch: include `override: no-tracker-check` anywhere in the
commit message to bypass. Overrides are logged to .claude/hook-overrides.log.

Fail-open policy: any internal parse error silently passes. Never block on
hook bugs.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Recognize `git commit` anywhere in the command (supports &&, ; prefixes).
COMMIT_CMD_RE = re.compile(r"(?:^|[\s;&|])git\s+commit\b")

# Parse -m "..." or -m '...' (quoted). Captures the message body.
# Non-greedy, supports escaped quotes.
DASH_M_DOUBLE = re.compile(r'-m\s+"((?:[^"\\]|\\.)*)"')
DASH_M_SINGLE = re.compile(r"-m\s+'((?:[^'\\]|\\.)*)'")
# Also handle -m<BODY> with no space (rare but valid).
DASH_M_EQUALS = re.compile(r'--message=(?:"((?:[^"\\]|\\.)*)"|\'((?:[^\'\\]|\\.)*)\')')

OVERRIDE_MARKER = "override: no-tracker-check"

# Deferred-work markers. Each entry: (pattern, label).
# Patterns are case-insensitive.
DEFERRED_MARKERS: list[tuple[re.Pattern[str], str]] = [
    # "Deviation" as a standalone word.
    (re.compile(r"\bdeviation\b", re.IGNORECASE), "Deviation"),
    # Follow-up variants: "follow-up", "followup", "follow up".
    (re.compile(r"\bfollow[- ]?up\b", re.IGNORECASE), "Follow-up"),
    # TODO (will only fire if no issue ref nearby — see scanner below).
    (re.compile(r"\bTODO\b"), "TODO"),
    # defer / deferred as standalone words.
    (re.compile(r"\bdefer(?:red)?\b", re.IGNORECASE), "Deferred"),
    # "flag for follow-up" style phrases.
    (re.compile(r"\bflag(?:ged)?\s+for\s+follow[- ]?up\b", re.IGNORECASE), "Flag-for-followup"),
]

# Tracker reference patterns. Any of these within ±80 chars counts as tracked.
TODO_SELF_REF = re.compile(r"TODO\s*\(\s*#\d{1,6}\s*\)")   # TODO(#81)
TRACKER_REFS = [
    re.compile(r"#\d{1,6}"),                    # #80, #12345
    re.compile(r"issue\s+#\d{1,6}", re.IGNORECASE),
    TODO_SELF_REF,
]

CONTEXT_WINDOW = 80  # characters on each side of marker

OVERRIDE_LOG_PATH = os.path.join(".claude", "hook-overrides.log")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class DeferredMarker:
    """Lightweight record for an unreferenced marker. Kept as a class so the
    spec's `list[DeferredMarker]` signature is literal."""

    __slots__ = ("line_no", "marker", "context")

    def __init__(self, line_no: int, marker: str, context: str) -> None:
        self.line_no = line_no
        self.marker = marker
        self.context = context

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"DeferredMarker(line={self.line_no}, marker={self.marker!r}, ctx={self.context!r})"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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


def _unescape(s: str) -> str:
    """Undo common shell backslash-escapes inside captured -m arguments."""
    return s.replace('\\"', '"').replace("\\'", "'").replace("\\\\", "\\").replace("\\n", "\n")


def extract_commit_message(tool_input: dict) -> str | None:
    """Parse the -m "..." argument(s) from a Bash tool input.

    Returns None if not a git commit command or no -m flag was found.
    Joins multiple -m occurrences with "\n\n" (git's own convention).
    """
    if not isinstance(tool_input, dict):
        return None

    command = tool_input.get("command", "")
    if not isinstance(command, str):
        return None

    if not COMMIT_CMD_RE.search(command):
        return None

    parts: list[str] = []
    for pat in (DASH_M_DOUBLE, DASH_M_SINGLE):
        for m in pat.finditer(command):
            parts.append(_unescape(m.group(1)))

    for m in DASH_M_EQUALS.finditer(command):
        body = m.group(1) if m.group(1) is not None else m.group(2)
        if body is not None:
            parts.append(_unescape(body))

    if not parts:
        return None

    return "\n\n".join(parts)


def _has_tracker_ref_nearby(text: str, start: int, end: int) -> bool:
    """True if any TRACKER_REFS pattern matches within ±CONTEXT_WINDOW chars."""
    window_start = max(0, start - CONTEXT_WINDOW)
    window_end = min(len(text), end + CONTEXT_WINDOW)
    window = text[window_start:window_end]
    return any(ref.search(window) for ref in TRACKER_REFS)


def scan_for_deferred_markers(message: str) -> list[DeferredMarker]:
    """Return list of DeferredMarker for each unreferenced marker in the message.

    A marker is "unreferenced" when no TRACKER_REFS pattern is present within
    CONTEXT_WINDOW characters on either side. Empty input yields an empty list.
    """
    if not message:
        return []

    # Special-case TODO: if it already matches TODO(#NN) form, it is itself
    # a tracker reference — skip the raw TODO marker at that position.
    todo_self_ref_spans: list[tuple[int, int]] = []
    for m in TODO_SELF_REF.finditer(message):  # TODO(#NN)
        todo_self_ref_spans.append(m.span())

    unreferenced: list[DeferredMarker] = []
    for pattern, label in DEFERRED_MARKERS:
        for m in pattern.finditer(message):
            span = m.span()
            # Skip TODOs that are themselves TODO(#NN).
            if label == "TODO" and any(s <= span[0] and span[1] <= e for s, e in todo_self_ref_spans):
                continue
            if _has_tracker_ref_nearby(message, span[0], span[1]):
                continue
            # Compute 1-indexed line number.
            line_no = message.count("\n", 0, span[0]) + 1
            # Context: the surrounding line, stripped.
            line_start = message.rfind("\n", 0, span[0]) + 1
            line_end = message.find("\n", span[1])
            if line_end == -1:
                line_end = len(message)
            context = message[line_start:line_end].strip()
            unreferenced.append(DeferredMarker(line_no, label, context))

    return unreferenced


def _has_staged_changes(repo_root: str) -> bool:
    """True if `git diff --cached --stat` reports any staged change.
    Fail-open: on any error, assume staged (so the hook still runs its scan)."""
    try:
        result = subprocess.run(
            ["git", "diff", "--cached", "--stat"],
            cwd=repo_root, capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0:
            return True  # fail-open
        return bool(result.stdout.strip())
    except Exception:
        return True


def _git_user(repo_root: str) -> str:
    try:
        result = subprocess.run(
            ["git", "config", "user.email"],
            cwd=repo_root, capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _log_override(repo_root: str, user: str) -> None:
    """Append an override event to .claude/hook-overrides.log. Fail-silent."""
    try:
        log_path = os.path.join(repo_root, OVERRIDE_LOG_PATH)
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{ts}\t{user}\toverride: no-tracker-check\n")
    except Exception:
        pass


def _build_block_reason(unreferenced: list[DeferredMarker]) -> str:
    """Deny text in the hook message contract; the pattern list is trimmed so the whole text stays within 1300 bytes."""
    head = (f"post-merge-followup-check: denied (untracked-deferral) \u2014 the commit message flags deferred work "
            f"({len(unreferenced)} marker(s)) but holds no tracker reference.")
    nxt = ("NEXT: re-run the commit with a tracker issue reference within "
           f"{CONTEXT_WINDOW} chars of each marker, e.g. 'Deviation #1 - see #80' or 'TODO(#81)' (file the issue first if none exists).")
    stop = ("STOP: use 'override: no-tracker-check' in the commit message only for a genuine one-time exception; "
            "if you cannot reference an issue, report the blocked commit.")
    lines = [f"DETAIL: line {m.line_no}: '{m.context[:150]}' (marker: {m.marker})" for m in unreferenced]
    shown = list(lines)
    while True:
        more = [f"DETAIL: (+{len(lines) - len(shown)} more markers not listed)"] if len(shown) < len(lines) else []
        text = "\n".join([head, nxt, stop] + shown + more)
        if len(text.encode("utf-8")) <= 1300 or len(shown) <= 1:
            return text
        shown.pop()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _record_deny(payload, reason: str) -> None:
    """Append the hook.deny telemetry line (_hook_errors.record_deny); a missing helper is ignored."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import _hook_errors
        _hook_errors.record_deny("post-merge-followup-check", "deny", payload, reason)
    except Exception:
        pass


def _herr_repeat(payload, text: str) -> str:
    """The first-denial text, or the repeat form (playbook R4) for a repeated denial; the text as it is when the helper is missing."""
    try:
        import _hook_errors
        return _hook_errors.repeat_form("post-merge-followup-check", payload, text)
    except Exception:
        return text


def _herr_system_cap(text: str) -> str:
    """The user systemMessage cut to 200 bytes (playbook R4)."""
    try:
        import _hook_errors
        return _hook_errors.system_cap(text)
    except Exception:
        return text[:200]


def main() -> None:
    # Fail-open on ANY unexpected error.
    try:
        try:
            input_data = json.loads(sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read())
        except Exception:
            sys.exit(0)

        if input_data.get("tool_name") != "Bash":
            sys.exit(0)

        tool_input = input_data.get("tool_input", {}) or {}
        command = tool_input.get("command", "") if isinstance(tool_input, dict) else ""

        # Fast-path: non-commit Bash calls — near-zero cost exit.
        if not isinstance(command, str) or not COMMIT_CMD_RE.search(command):
            sys.exit(0)

        message = extract_commit_message(tool_input)
        if message is None:
            # `git commit` without -m (uses $EDITOR); we can't intercept here.
            sys.exit(0)

        # Staged-state gate: if nothing staged, let git itself handle the error.
        # LAIATH_HOOK_SKIP_STAGED_CHECK lets tests exercise the scanner path
        # without needing a real staged diff.
        cwd = input_data.get("cwd", os.getcwd())
        repo_root = find_repo_root(cwd)
        if not os.environ.get("LAIATH_HOOK_SKIP_STAGED_CHECK"):
            if not _has_staged_changes(repo_root):
                sys.exit(0)

        # Override escape hatch.
        if OVERRIDE_MARKER.lower() in message.lower():
            _log_override(repo_root, _git_user(repo_root))
            sys.exit(0)

        unreferenced = scan_for_deferred_markers(message)
        if not unreferenced:
            sys.exit(0)

        user_notice = ("[COMMIT BLOCKED] Commit message contains unreferenced "
                       "TODO markers, so the commit was not run.")
        agent_recovery = _build_block_reason(unreferenced)
        output = {
            "systemMessage": _herr_system_cap(user_notice),
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": _herr_repeat(input_data, agent_recovery),
            },
        }
        _record_deny(input_data, user_notice)
        print(json.dumps(output, ensure_ascii=False))
        sys.exit(0)

    except Exception:
        # Fail open: never block because the hook itself broke.
        sys.exit(0)


# ---------------------------------------------------------------------------
# Inline smoke tests (run `python post-merge-followup-check.py --selftest`).
# ---------------------------------------------------------------------------

def _selftest() -> int:
    failures = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal failures
        status = "OK" if cond else "FAIL"
        print(f"[{status}] {name}" + (f" -- {detail}" if detail and not cond else ""))
        if not cond:
            failures += 1

    # Pass: message with Deviation + tracker ref.
    m1 = "feat: x\n\nDeviation #1 - see #80 for rationale"
    res1 = scan_for_deferred_markers(m1)
    check("deviation with #80 passes", len(res1) == 0, repr(res1))

    # Fail: message with Deviation, no ref.
    m2 = "feat: x\n\nDeviation: we skipped the validator step"
    res2 = scan_for_deferred_markers(m2)
    check("deviation without ref blocks", len(res2) == 1)

    # Skip: non-git command — extractor returns None.
    msg = extract_commit_message({"command": "ls -la"})
    check("non-commit bash skipped", msg is None)

    # TODO with nearby #NN passes.
    m3 = "chore: y\n\nTODO: refactor this — tracked in #42"
    res3 = scan_for_deferred_markers(m3)
    check("TODO with nearby #42 passes", len(res3) == 0, repr(res3))

    # TODO without ref blocks.
    m4 = "chore: y\n\nTODO: refactor this, no tracker at all"
    res4 = scan_for_deferred_markers(m4)
    check("TODO without ref blocks", len(res4) == 1)

    # Override marker detection.
    check(
        "override marker detected",
        OVERRIDE_MARKER.lower() in "feat: x\n\noverride: no-tracker-check\n".lower(),
    )

    # Empty message.
    check("empty message no markers", scan_for_deferred_markers("") == [])

    return failures


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        sys.exit(_selftest())
    main()
