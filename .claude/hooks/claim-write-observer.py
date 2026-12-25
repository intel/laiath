#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse hook (Agent, Task, Bash, Write, Edit, MultiEdit): claim-audit write observer, observe only.

Writes two ledger rows and never denies, never prints:
  child_launched       an Agent/Task call (owner = session:agent_id), so a `waiting` author return can name a
                       non-audit child (plan section 5; attempt-only, weakness W7)
  agent_write_attempt  a Bash command or Write/Edit target that names a claim path (`.claim-ledger`,
                       `.claim-gates-off`, `CLAIM_GATE_BYPASS`), so forged ledger lines and kill-switch files
                       leave a trace (weakness W6/W8). Its `mode` is `read` for a Bash command the guard library
                       (`_claim_integrity.ro_blocker`) judges read-only (`ls .claim-ledger`, `sed -n ...`, a quoted
                       `\\|` in a grep pattern) and `write` for everything else, so a reader of the ledger can tell a
                       read from a write attempt (CAND-08). A Bash row never holds the command text (a command may hold a
                       password or token): it holds `sha256` of the command, its `length` and the `programs` it runs (extra-6), each a plain
                       program name or the placeholder `?`. The `child_type` of a launch row is a plain agent name or `?` too; the prompt is never
                       stored, `tool` and `mode` are fixed words, and a Write/Edit row keeps the claim path it names (R1-srev-4).
Both rows carry the payload's `tool_use_id` when it is a non-blank string, so a launch row of a call that a sibling hook denied can be paired
with the deny row of the same call (NF-06, `_claim_author.denied_launches`).
Rows are written when the hook acts, not when the call succeeds. Fails open on any exception.
"""

import hashlib
import json
import os
import re
import sys

NAME = "claim-write-observer"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error
except Exception as _e:
    try:                                                 # N9: the gap record of this fail-open exit (the ledger library does not import the failed helper)
        import _claim_ledger as _L
        _L.import_gap(NAME, "helper-import", _e)
    except Exception:
        pass
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

CLAIM_MARKERS = (".claim-ledger", ".claim-gates-off", "CLAIM_GATE_BYPASS")


def _touches_claim_path(text) -> bool:
    return isinstance(text, str) and any(m in text for m in CLAIM_MARKERS)


def _mode(command) -> str:
    """`read` for a Bash command the guard library judges read-only (`_claim_integrity.ro_blocker` returns "": quote-aware split into commands, each one a read-only
    program or form, no redirection other than to /dev/null or `2>&1`, no backquote or substitution); else `write`. Conservative on purpose: whatever is not clearly a
    read, and any failure to judge, is `write`. The row is evidence only (CAND-08), the verdict decides nothing (W7 F-5d: the old quote-blind split of this file logged
    `sed -n`, a quoted `\\|` in a grep pattern and `git rev-parse` as `write`)."""
    if not isinstance(command, str):
        return "write"
    try:
        import _claim_integrity as I
        return "read" if I.ro_blocker(command) == "" else "write"
    except Exception:
        return "write"


PROGRAM_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.+-]{0,31}")      # a plain program name: at most 32 characters, a letter or `_` first
AGENT_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.:-]{0,63}")          # a plain agent type (`plan`, `general-purpose`, `plugin:agent`)
NAME_DIGITS_MAX = 6                  # more digits than this is a key or token, not a name (`x86_64-linux-gnu-gcc-12` has 6)
PLACEHOLDER = "?"                    # stored in place of a word that is not a plain name (R1-srev-4: a typed token never reaches a row)
PROGRAMS_MAX = 8


def _plain(word, pattern):
    """`word` when it is a plain name (`pattern` matches it whole and it has at most `NAME_DIGITS_MAX` digits), else `PLACEHOLDER`."""
    if isinstance(word, str) and pattern.fullmatch(word) and sum(ch.isdigit() for ch in word) <= NAME_DIGITS_MAX:
        return word
    return PLACEHOLDER


def _programs(command):
    """The program names of a Bash command, in order, without repeats, at most `PROGRAMS_MAX`: the command word of each segment of the guard library's quote-aware split
    (`_claim_integrity.split_command`, `_verb_index`: past `NAME=value` assignments and wrappers), as a basename that is a plain name (`_plain`: at most 32 characters of
    letters, digits and `_.+-`, a letter or `_` first, at most `NAME_DIGITS_MAX` digits); any other command word (a token typed on its own line or after `;`, R1-srev-4)
    is stored as `PLACEHOLDER`. A here-document body is cut off first (its lines are data, not commands), and an argument is never taken, so no value of the command
    reaches the row. [] when the split fails. Total."""
    try:
        import _claim_integrity as I
        text = command.split("<<", 1)[0] if "<<" in command else command
        out = []
        for seg in I.split_command(text) or []:
            v = I._verb_index(seg)
            if v is None:
                continue
            name = _plain(os.path.basename(seg[v]), PROGRAM_NAME)
            if name not in out:
                out.append(name)
        return out[:PROGRAMS_MAX]
    except Exception:
        return []


def _tool_use_id(payload):
    v = payload.get("tool_use_id")
    return v[:200] if isinstance(v, str) and v.strip() else None


def classify(payload):
    """Returns (kind, data) or None."""
    name = payload.get("tool_name")
    ti = payload.get("tool_input") or {}
    tuid = {"tool_use_id": _tool_use_id(payload)} if _tool_use_id(payload) else {}
    if name in ("Agent", "Task"):
        typ = ti.get("subagent_type") or ""
        return "child_launched", {"tool": name, "child_type": _plain(typ, AGENT_NAME) if typ else "", **tuid}
    if name == "Bash" and _touches_claim_path(ti.get("command")):
        cmd = ti["command"]
        return "agent_write_attempt", {"tool": name, "mode": _mode(cmd), "sha256": hashlib.sha256(cmd.encode("utf-8", "replace")).hexdigest(),
                                       "length": len(cmd), "programs": _programs(cmd), **tuid}
    if name in ("Write", "Edit", "MultiEdit"):
        target = ti.get("file_path") or ""
        if _touches_claim_path(target):
            return "agent_write_attempt", {"tool": name, "target": target[:200], "mode": "write", **tuid}
    return None


def _lost_records(payload):
    """A spool write that failed (the gaps file is a FIFO, full or unwritable) leaves a fail-open with no recorded gap: a
    visible HOOK-ERROR (R3-Y-3)."""
    mod = sys.modules.get("_claim_ledger")
    lost = mod.take_failures() if mod is not None else []
    if lost:
        hook_error(NAME, lost[0], payload if isinstance(payload, dict) else None, "open")


def main() -> None:
    payload = None
    try:
        fault_point(NAME)
        try:
            import _claim_stdin
            payload = _claim_stdin.read_payload(sys.stdin.buffer)
        except Exception as e:
            if type(e).__name__ == "EmptyPayload":
                return                                 # empty/blank stdin: no payload, a silent no-op
            hook_error(NAME, e, None, "open")
        if not isinstance(payload, dict):              # valid JSON but no object ([1], null, 5): a recorded outcome, never silent
            hook_error(NAME, ValueError("hook payload is not a JSON object: " + type(payload).__name__), None, "open")
            return
        hit = classify(payload)
        if hit is None:
            return
        import _claim_ledger as L
        session = payload.get("session_id")
        root = L.project_root(payload.get("cwd"))
        if L.claim_audit_off(root):                    # mode off: pass silently, before any ledger write or kill-switch
            return
        if not L.session_ok(session):                  # unprobed field: fail open, record the gap, no shared ledger
            L.unreadable(root, None, "session_id")
            _lost_records(payload)
            return
        if L.kill_switch(root, session, "S0")[0]:
            return
        L.append(root, session, hit[0], None, L.owner_key(session, payload.get("agent_id")), hit[1])
        _lost_records(payload)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


if __name__ == "__main__":
    main()
    sys.exit(0)
