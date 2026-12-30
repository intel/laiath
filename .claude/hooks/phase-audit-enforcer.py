#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Phase Audit Enforcer - skill and knowledge use made visible at phase end, computed from the transcript.

Purpose: the workflow wants skills (`.harness/INDEX.md`) and knowledge docs used proactively, and the gaps of one
phase carried into the next. The audit is COMPUTED from the session transcript (Skill and Read tool calls plus a
keyword match of the INDEX against the window) and injected as `additionalContext`; the agent writes nothing.

Events (one script):
  Stop              a real phase transition (a line-start phase-complete claim AND a transition tool call in the
                    current turn) writes a pending audit to `.laiath/tmp/s/<sid8>/phase-audit.json`, no block.
                    Blocks only: `(phase-audit-unavailable)` (real transition, transcript not computable) and
                    `(phase-audit-contradicts)` (a printed audit block names a skill or doc the transcript lacks).
  UserPromptSubmit  inject the pending audit once (interactive next turn).
  PostToolUse       inject the pending audit once (headless runs have no new prompt).
  A payload with `agent_id` (a subagent call) never consumes the pending file.

Bypass:   env SKIP_PHASE_AUDIT=1, `stop_hook_active`, valid pause, research task, live background task, or the
          text `SKIP_PHASE_AUDIT` in the current user or assistant turn.
Headless window: a transcript with no user text entry (headless) makes the whole window the current turn.
Sibling:  `stop-audit-enforcer.py` enforces `task-done-audit` on done-claims.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

NAME = "phase-audit-enforcer"

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WINDOW_CAP = 4 * 1024 * 1024
PENDING_MAX = 1500
STALE_PENDING_S = 24 * 3600
STALE_FILE_S = 7 * 24 * 3600
KNOWLEDGE_ROOTS = ("docs/", ".harness/", "skills/")
SHOWN_KNOWLEDGE = 12

# Line-start phase-completion claims only (prose such as "phase 2 passed" does not match).
_PREFIX = r"^[ \t#*>\-_`]*"
CLAIM_ALTERNATIVES = [
    r"phase\s+[\w.]+\s+(?:complete|completed|done|finished|closed)\b",
    r"(?:research|brainstorm|implement|implementation|check|finish|review)\s+phase\s+(?:complete|completed|closed|finished|done|clean)\b",
    r"task\s+force\s+(?:complete|completed|done|finished)\b",
    r"(?:研究|调研|头脑风暴|实现|实施|检查|审核|收尾|完成)\s*阶段\s*(?:完成|结束|收尾|通过)",
    r"Phase\s*\d+\s*(?:完成|结束|通过)",
    r"阶段\s*(?:完成|结束|收尾|通过|PASS|CLEAN)",
    r"Task\s*Force\s*(?:完成|结束|通过|PASS)",
]
CLAIM_PATTERNS = [_PREFIX + r"(?:" + a + r")" for a in CLAIM_ALTERNATIVES]

TRANSITION_BASH = re.compile(
    r"task\.py\s+(?:finish|stage)|stage_io\.py\s+next|subtasks\.py\s+set\s+\S+\s+completed"
    r"|check_verdict\.py\s+(?:record|resolve)|validation_status\.py\s+(?:promote|run)")
TRANSITION_AGENTS = ("plan", "check", "red-team", "research", "scope", "debug", "implement")

AUDIT_HEADER_PATTERN = r"##\s+Phase\s+.+?(?:\s*[—–-]\s*|\s+)Skill\s*/\s*Knowledge\s+Audit"
AUDIT_LINE_SKILLS = r"Skills\s+invoked\s*:"
AUDIT_LINE_KNOWLEDGE = r"Knowledge\s+cited\s*:"
INDEX_ROW = re.compile(r"^\|\s*(S-\d+)\s*\|\s*([^|]+?)\s*\|", re.MULTILINE)


# ---------------------------------------------------------------- transcript

def read_window(path, offset=0, cap=WINDOW_CAP):
    """(entries, size, truncated). The window starts at `offset` when 0 <= offset <= size, else 0, and is
    capped at the last `cap` bytes (first partial line dropped, truncated=True). Unreadable: ([], 0, False)."""
    try:
        if not path or not os.path.isfile(path):
            return [], 0, False
        size = os.path.getsize(path)
        start = offset if isinstance(offset, int) and 0 <= offset <= size else 0
        truncated = False
        if size - start > cap:
            start = size - cap
            truncated = True
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read(size - start)
        text = data.decode("utf-8", errors="replace")
        lines = text.split("\n")
        if truncated or (start > 0 and start != offset):
            lines = lines[1:]
        out = []
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            if isinstance(e, dict):
                out.append(e)
        return out, size, truncated
    except OSError:
        return [], 0, False


def _content_blocks(entry):
    msg = entry.get("message") or {}
    c = msg.get("content") if isinstance(msg, dict) else None
    return c if isinstance(c, list) else []


def _entry_text(entry):
    msg = entry.get("message") or {}
    c = msg.get("content") if isinstance(msg, dict) else None
    if isinstance(c, str):
        return c
    parts = []
    for b in _content_blocks(entry):
        if isinstance(b, dict) and b.get("type") == "text":
            parts.append(b.get("text", "") or "")
    return "\n".join(parts)


def _tool_uses(entries):
    for e in entries:
        if e.get("type") != "assistant":
            continue
        for b in _content_blocks(e):
            if isinstance(b, dict) and b.get("type") == "tool_use":
                inp = b.get("input")
                yield b.get("name", ""), inp if isinstance(inp, dict) else {}


def last_assistant_text(entries):
    for e in reversed(entries):
        if e.get("type") == "assistant":
            t = _entry_text(e)
            if t:
                return t
    return ""


def last_user_text(entries):
    for e in reversed(entries):
        if e.get("type") == "user":
            t = _entry_text(e)
            if t:
                return t
    return ""


def turn_start(entries):
    """Index after the last user entry that carries text. No user text entry (headless window) -> 0, so the
    whole window is the current turn."""
    for i in range(len(entries) - 1, -1, -1):
        if entries[i].get("type") == "user" and _entry_text(entries[i]):
            return i + 1
    return 0


# ---------------------------------------------------------------- trigger

def claim_hits(text):
    if not text:
        return []
    hits = []
    for pat in CLAIM_PATTERNS:
        try:
            m = re.search(pat, text, flags=re.IGNORECASE | re.MULTILINE)
        except re.error:
            continue
        if m:
            hits.append(m.group(0).strip(" \t#*>-_`"))
    return hits


def corroborated(entries):
    """A transition tool call (Bash command or Agent/Task dispatch) in the current turn."""
    for name, inp in _tool_uses(entries[turn_start(entries):]):
        if name == "Bash" and TRANSITION_BASH.search(str(inp.get("command", ""))):
            return True
        if name in ("Agent", "Task") and inp.get("subagent_type") in TRANSITION_AGENTS:
            return True
    return False


# ---------------------------------------------------------------- compute

def _rel(path, root):
    p = str(path).replace("\\", "/")
    r = str(root).replace("\\", "/").rstrip("/")
    if r and p.startswith(r + "/"):
        p = p[len(r) + 1:]
    return p


def compute_audit(entries, index_text, root):
    skills, reads, tool_calls = [], [], 0
    words = []
    for e in entries:
        t = _entry_text(e)
        if t:
            words.append(t)
    for name, inp in _tool_uses(entries):
        tool_calls += 1
        if name == "Skill" and isinstance(inp.get("skill"), str):
            if inp["skill"] not in skills:
                skills.append(inp["skill"])
        elif name == "Read" and isinstance(inp.get("file_path"), str):
            rp = _rel(inp["file_path"], root)
            if rp not in reads:
                reads.append(rp)
            words.append(rp)
        elif name == "Bash":
            words.append(str(inp.get("command", "")))
    knowledge = [p for p in reads if p.startswith(KNOWLEDGE_ROOTS)]
    skill_reads = [p for p in reads if p.endswith("SKILL.md") or p.startswith(".harness/skills")]
    missed = []
    if index_text:
        blob = "\n".join(words).lower()
        used = [s.lower() for s in skills] + [p.lower() for p in skill_reads]
        for m in INDEX_ROW.finditer(index_text):
            sid, name = m.group(1), m.group(2).strip()
            low = name.lower()
            if any(low in u or u in low for u in used if u):
                continue
            toks = {t for t in re.split(r"[^a-z0-9]+", low) if len(t) >= 4}
            if len(toks) >= 2 and sum(1 for t in toks if t in blob) >= 2:
                missed.append(f"{sid} {name}")
                if len(missed) >= 5:
                    break
    return {"skills": skills, "knowledge": knowledge, "skill_reads": skill_reads, "missed": missed,
            "truncated": False, "reads": reads, "tool_calls": tool_calls}


def build_pending(audit, truncated):
    label = "tail-truncated" if truncated else "full"
    kn = audit["knowledge"]
    kshow = ", ".join(kn[:SHOWN_KNOWLEDGE]) + (f" (+{len(kn) - SHOWN_KNOWLEDGE} more)" if len(kn) > SHOWN_KNOWLEDGE else "")
    lines = [
        f"PHASE-AUDIT (computed from the transcript, {audit['tool_calls']} tool calls, window {label})",
        "Skills invoked: " + (", ".join(audit["skills"]) or "none"),
        "Knowledge read: " + (kshow or "none"),
        "Missed candidates (keyword match on INDEX, not verified): " + (", ".join(audit["missed"]) or "none"),
        "Carry into the next phase: read the missed candidates that apply",
    ]
    return "\n".join(lines)[:PENDING_MAX]


# ---------------------------------------------------------------- printed block (R6)

def _has_audit_block(text):
    if not text:
        return False
    try:
        return bool(re.search(AUDIT_HEADER_PATTERN, text, flags=re.IGNORECASE)
                    and re.search(AUDIT_LINE_SKILLS, text, flags=re.IGNORECASE)
                    and re.search(AUDIT_LINE_KNOWLEDGE, text, flags=re.IGNORECASE))
    except re.error:
        return False


def _field_values(text, label_re):
    out = []
    for m in re.finditer(r"^[ \t\-*]*\**" + label_re + r"\**\s*(.*)$", text, flags=re.IGNORECASE | re.MULTILINE):
        for raw in re.split(r"[,;]", m.group(1)):
            v = raw.strip().strip("[]*` \t")
            v = re.split(r"\s+[—–-]\s+|—|–", v)[0].strip()
            v = re.sub(r"^S-\d+\s*:\s*", "", v).strip()
            if v and v.lower() not in ("none", "n/a", "-"):
                out.append(v)
    return out


def contradictions(text, audit):
    names = [n.lower() for n in audit["skills"] + audit["skill_reads"]]
    reads = audit["reads"]
    bad = []
    for v in _field_values(text, AUDIT_LINE_SKILLS):
        low = v.lower()
        if not any(low in n or n in low for n in names if n):
            bad.append(v)
    for v in _field_values(text, AUDIT_LINE_KNOWLEDGE):
        m = re.match(r"(?:docs/|\.harness/|skills/)[^\s:,;]*", v)
        if not m:
            continue
        p = m.group(0)
        if not any(p == r or r.endswith(p) or p.endswith(r) for r in reads):
            bad.append(p)
    return bad


def _short(items, n=5, width=300):
    s = ", ".join(items[:n]) or "none"
    return s if len(s) <= width else s[:width - 3] + "..."


def build_unavailable_reason(hits):
    return "\n".join((
        "phase-audit-enforcer: blocked (phase-audit-unavailable) - your reply claims a workflow phase is complete "
        f"but the transcript audit could not be computed (matched: {list(hits[:2])}).",
        "NEXT: print `## Phase <name> — Skill/Knowledge Audit` with `Skills invoked:` and `Knowledge cited:` from what you actually used, then stop again.",
        "STOP: if blocked again, report it; do not claim phase completion without the audit.",
    ))


def build_contradiction_reason(bad, audit):
    return "\n".join((
        "phase-audit-enforcer: blocked (phase-audit-contradicts) - your printed audit block names entries the transcript does not contain: "
        f"{_short(bad)}.",
        "NEXT: correct the `Skills invoked:` and `Knowledge cited:` lines to the computed lists, then stop again.",
        f"DETAIL: computed skills: {_short(audit['skills'] + audit['skill_reads'], 8)}.",
        f"DETAIL: computed knowledge: {_short(audit['knowledge'], 6)}.",
        "STOP: if blocked again, report it; do not claim phase completion with an audit the transcript does not support.",
    ))


# ---------------------------------------------------------------- state

def _sanitize(sid):
    return re.sub(r"[^A-Za-z0-9_-]", "", sid) if isinstance(sid, str) else ""


def _root(payload):
    return os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or os.getcwd()


def _legacy_state_path(root, sid):
    return Path(root) / ".laiath" / "tmp" / "phase-audit" / f"{_sanitize(sid)}.json"


def state_path(root, sid):
    """`<root>/.laiath/tmp/s/<sid8>/phase-audit.json`; a payload with no sid keys by `p<ppid>` (`_tmp_layout.session_key`)."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import _tmp_layout
    return _tmp_layout.session_dir(root, {"session_id": sid} if isinstance(sid, str) and sid else {}) / "phase-audit.json"


def read_state_path(root, sid):
    """Where to read: the session file, else the pre-session-dir file when only that exists (read-only fallback)."""
    new = state_path(root, sid)
    if new.is_file():
        return new
    old = _legacy_state_path(root, sid) if _sanitize(sid) else None
    return old if old is not None and old.is_file() else new


def load_state(path):
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_state(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    now = time.time()
    legacy = path.parents[2] / "phase-audit" if len(path.parents) > 2 else None
    for p in (legacy.glob("*.json") if legacy is not None and legacy.is_dir() else ()):  # stale pre-session-dir files
        try:
            if now - p.stat().st_mtime > STALE_FILE_S:
                p.unlink()
        except OSError:
            pass


def inject(payload, event):
    """UserPromptSubmit / PostToolUse: print the pending audit once. A subagent payload never consumes it."""
    if payload.get("agent_id"):
        return
    root = _root(payload)
    path = read_state_path(root, payload.get("session_id"))
    if not path.is_file():  # a stat only on the common path
        return
    data = load_state(path)
    path = state_path(root, payload.get("session_id"))
    pending = data.get("pending")
    if not pending:
        return
    data["pending"] = None
    try:
        save_state(path, data)
    except OSError:
        return
    ts = data.get("ts")
    if isinstance(ts, (int, float)) and time.time() - ts > STALE_PENDING_S:
        return  # stale: cleaned, not injected
    print(json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": str(pending)[:PENDING_MAX]}},
                     ensure_ascii=False))


# ---------------------------------------------------------------- Stop helpers

_PAYLOAD = None
_HE = None


def _research_task(payload):
    try:
        root = _root(payload)
        if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
    """A valid pause means main waits, not reports. Any failure returns False (fail open)."""
    try:
        from _valid_pause import valid_pause
        p = valid_pause(payload, role)
        if p is None:
            return False
        try:
            from _hook_errors import append_event
            sid = payload.get("session_id")
            append_event(_root(payload),
                         {"event_name": "valid_pause.hit", "timestamp": time.time(), "session_id": sid if isinstance(sid, str) else "",
                          "hook": NAME, "role": role, "kind": p.kind, **(getattr(p, "extra", None) or {})})
        except Exception:
            pass
        return True
    except Exception:
        return False


def _index_text(root):
    parts = []
    for n in ("INDEX.md", "INDEX-kernel.md"):
        try:
            parts.append((Path(root) / ".harness" / n).read_text(encoding="utf-8", errors="replace"))
        except OSError:
            pass
    return "\n".join(parts)


def _block(payload, reason):
    print(json.dumps({"decision": "block", "reason": _HE.repeat_form(NAME, payload, reason)}, ensure_ascii=False))
    sys.exit(0)


def stop(payload):
    if _valid_pause_hit(payload, "main-headless" if os.environ.get("LAIATH_HEADLESS_GOAL") == "1" else "main"):
        sys.exit(0)
    if _research_task(payload) or payload.get("stop_hook_active"):
        sys.exit(0)
    bg = payload.get("background_tasks")
    if isinstance(bg, list) and any(not isinstance(b, dict) or b.get("status") in (None, "running") for b in bg):
        sys.exit(0)

    root = _root(payload)
    spath = state_path(root, payload.get("session_id"))
    state = load_state(read_state_path(root, payload.get("session_id")))
    offset = state.get("offset") if isinstance(state.get("offset"), int) else 0
    entries, size, truncated = read_window(payload.get("transcript_path", "") or "", offset)

    text = last_assistant_text(entries)
    if not text and isinstance(payload.get("last_assistant_message"), str):
        text = payload["last_assistant_message"]
    if not text:
        sys.exit(0)
    if "SKIP_PHASE_AUDIT" in text or "SKIP_PHASE_AUDIT" in last_user_text(entries):
        sys.exit(0)

    hits = claim_hits(text)
    if not entries:  # transcript unreadable or empty: the claim alone counts (fail open on the corroboration)
        if hits:
            _block(payload, build_unavailable_reason(hits))
        sys.exit(0)

    audit = None
    if not truncated and _has_audit_block(text):
        audit = compute_audit(entries, "", root)
        bad = contradictions(text, audit)
        if bad:
            _block(payload, build_contradiction_reason(bad, audit))
    if hits and corroborated(entries):
        audit = compute_audit(entries, _index_text(root), root)
        audit["truncated"] = truncated
        save_state(spath, {"offset": size, "pending": build_pending(audit, truncated), "ts": time.time()})
    sys.exit(0)


def main():
    global _PAYLOAD, _HE
    if os.environ.get("SKIP_PHASE_AUDIT", "") in ("1", "true", "True"):
        sys.exit(0)
    try:
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            sys.exit(0)
    except SystemExit:
        raise
    except Exception:
        sys.exit(0)
    _PAYLOAD = payload
    event = payload.get("hook_event_name")
    if event in ("UserPromptSubmit", "PostToolUse"):
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import _hook_errors as _he_inj
            _he_inj.fault_point(NAME)
            inject(payload, event)
        except Exception as e:                      # open mode: record the internal fault, never block the turn
            try:
                _he_inj.hook_error(NAME, e, payload, "open")
            except Exception:
                pass
        sys.exit(0)
    if event != "Stop":
        sys.exit(0)

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import _hook_errors as _HE
    except Exception as e:
        print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(e).__name__}: {e}"}))
        sys.exit(0)
    _HE.fault_point(NAME)
    stop(payload)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import _hook_errors as _he
            _he.hook_error(NAME, e, _PAYLOAD if isinstance(_PAYLOAD, dict) else None, "open")
        except Exception:
            sys.exit(0)
