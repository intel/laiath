#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse hook (Write|Edit|MultiEdit): keep a credential literal out of task files and docs.

Scope: the target path (repo-relative, from CLAUDE_PROJECT_DIR) is under `.laiath/tasks/`, is a
`.md` file under `.laiath/`, or is under `docs/`. Other paths pass unchecked.
Checked text: Write `content`, Edit `new_string`, every MultiEdit `edits[].new_string`.

Deny when the text matches a high-confidence pattern (PATTERNS):
  - a label (password, passwd, pwd, sudo password, secret, token) followed by `is`, `=` or `:` and a
    value of 6 or more characters made only of letters, digits and the symbols `!@#$%^&*_+-.~`, holding
    at least one letter and one digit (a credential shape: not a plain number such as `17,760` or
    `0.02049`, not prose, not an identifier or a call), unless the value is a placeholder (starts
    with `<`, `$`, `{`, `[`, `(`, `*`, `/`, `~`, `./`, or is `x`/`X`/`.` repeated) or a typed numeric
    literal of code (`2usize`, `0x1fu32`, `1.5f32`);
  - a PEM private-key header;
  - a GitHub token (`ghp_`, `gho_`, `ghs_`, `ghu_`, `ghr_`, `github_pat_`) or an AWS key id (`AKIA`).
The deny text names the file and line, never the value, and says to refer to the secret by role.
It is a pattern guard, not a proof: it cannot know the user's literal, and an unlabelled bare
word passes. Every deny is recorded as one `hook.deny` telemetry line (_hook_errors.record_deny).
`findings(text)` is the shared scanner; `.laiath/scripts/archive_run.py --scan` loads it.
Fails open (exit 0, call proceeds) on any internal error, visibly and recorded via _hook_errors; the
record carries the error class name and traceback only: never the payload and never the error text,
because either can hold the literal this gate exists to keep out of the task folder.
"""

import json
import os
import re
import sys

NAME = "secret-literal-gate"

LABEL_RE = re.compile(r"(?i)(?<![\w-])(sudo\s+password|password|passwd|pwd|secret|token)\s*(?:\bis\b|=|:)\s*"
                      r"([\"']?)(\S+)")
PLACEHOLDER_RE = re.compile(r"^(?:[<${\[(*/~]|\./)|^(?:x+|X+|\.+)$")
SECRET_CHARS_RE = re.compile(r"[A-Za-z0-9!@#$%^&*_+\-.~]+")
SECRET_LETTER_RE = re.compile(r"[A-Za-z]")
SECRET_DIGIT_RE = re.compile(r"\d")
# A typed numeric literal (Rust `2usize`, `0x1fu32`, `1.5f32`) is code, not a credential.
_INT_SUFFIX = r"[iu](?:8|16|32|64|128|size)"
TYPED_NUMBER_RE = re.compile(r"(?:0x[0-9A-Fa-f_]+|0b[01_]+|0o[0-7_]+)" + _INT_SUFFIX
                             + r"|\d[\d_]*(?:\.\d[\d_]*)?(?:" + _INT_SUFFIX + r"|f(?:32|64))")
PATTERNS = (
    ("private key header", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")),
    ("GitHub token", re.compile(r"\b(?:gh[posur]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("AWS access key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
)
DENY_TEXT = (
    "secret-literal-gate: denied (secret-literal) \u2014 {path} line {line} looks like a credential ({kind}).\n"
    "NEXT: refer to a secret by its role, never its value (for example \"sudo credential supplied by the user in chat\") "
    "or write a placeholder such as <password>, then write again.\n"
    "STOP: A denied call is never repeated unchanged or routed around: apply its NEXT line once, else report it blocked; "
    "if the text is not a secret and a placeholder does not fit, report it, do not split or encode the value to get past the gate."
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_deny, repeat_form, system_cap, tier_prefix, lead_line
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)


def _render(path: str, line: int, kind: str) -> str:
    """The deny text with the RC26 rule card line first on line 1 (the path and kind to a DETAIL line when line 1 would pass 400 B)."""
    text = DENY_TEXT.format(path=path, line=line, kind=kind)
    tier = tier_prefix("RC26")
    if not tier:
        return text
    line1, over = lead_line(NAME, "denied", "secret-literal", tier, f"{path} line {line} looks like a credential ({kind}).")
    rest = text.partition("\n")[2]
    return line1 + "\n" + rest + (f"\nDETAIL: {over}" if over else "")


class GateInternalError(Exception):
    """Stand-in for an internal error: carries the class name and the traceback, never the text."""


def _scrubbed(e: BaseException) -> GateInternalError:
    x = GateInternalError(type(e).__name__)
    x.__traceback__ = e.__traceback__
    return x


def _labelled_secret(m) -> bool:
    value = m.group(3).rstrip(".,;:)}]\"'`")
    if len(value) < 6 or PLACEHOLDER_RE.search(value) or TYPED_NUMBER_RE.fullmatch(value):
        return False
    return bool(SECRET_CHARS_RE.fullmatch(value) and SECRET_LETTER_RE.search(value) and SECRET_DIGIT_RE.search(value))


def findings(text: str) -> list:
    """`[(line_number, pattern_name), ...]` for every line of `text` that holds a credential-looking
    literal. Never returns the matched value."""
    out = []
    for n, line in enumerate(str(text).splitlines(), 1):
        if any(_labelled_secret(m) for m in LABEL_RE.finditer(line)):
            out.append((n, "labelled credential"))
            continue
        for name, rx in PATTERNS:
            if rx.search(line):
                out.append((n, name))
                break
    return out


def _rel(path: str) -> str:
    root = os.path.abspath(os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())
    p = path.replace("\\", "/")
    if os.path.isabs(path):
        try:
            p = os.path.relpath(os.path.abspath(path), root).replace("\\", "/")
        except ValueError:
            return p
    while p.startswith("./"):
        p = p[2:]
    return p


def in_scope(rel: str) -> bool:
    if rel.startswith("../"):
        return False
    return (rel.startswith(".laiath/tasks/") or rel.startswith("docs/")
            or (rel.startswith(".laiath/") and rel.endswith(".md")))


def _texts(tool: str, ti: dict) -> list:
    if tool == "Write":
        return [ti.get("content")]
    if tool == "Edit":
        return [ti.get("new_string")]
    if tool == "MultiEdit":
        return [e.get("new_string") for e in (ti.get("edits") or []) if isinstance(e, dict)]
    return []


def _check(payload: dict) -> None:
    tool = payload.get("tool_name")
    if tool not in ("Write", "Edit", "MultiEdit"):
        return
    ti = payload.get("tool_input") or {}
    if not isinstance(ti, dict):
        return
    path = ti.get("file_path")
    if not isinstance(path, str) or not path:
        return
    rel = _rel(path)
    if not in_scope(rel):
        return
    for text in _texts(tool, ti):
        if not isinstance(text, str):
            continue
        hits = findings(text)
        if hits:
            line, kind = hits[0]
            reason = DENY_TEXT.format(path=rel, line=line, kind=kind)
            record_deny(NAME, "deny", payload, reason)
            print(json.dumps({
                "systemMessage": system_cap(f"[SECRET LITERAL] Blocked a write to {rel}: it looks like it holds a credential."),
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": repeat_form(NAME, payload, _render(rel, line, kind)),
                },
            }, ensure_ascii=False))
            return


def main() -> None:
    payload = None
    try:
        try:
            raw = (sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer")
                   else sys.stdin.read())
            if not raw.strip():
                sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
            payload = json.loads(raw)
        except Exception as e:
            hook_error(NAME, _scrubbed(e), None, "open")
        fault_point(NAME)
        if isinstance(payload, dict):
            _check(payload)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, _scrubbed(e), None, "open")


if __name__ == "__main__":
    main()
    sys.exit(0)
