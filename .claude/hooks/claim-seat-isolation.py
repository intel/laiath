#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse hook (Read, Glob, Grep, Bash, SendMessage): claim-reviewer seat isolation (registered in `.claude/settings.json`).

The independence of the three `claim-reviewer` seats is the point of the audit (`.claude/agents/claim-reviewer.md`): a seat must not see
another seat's transcript, output file or verdict, and nothing may resume a seat except its dispatcher. Two rules:

  R-SEAT-READ  a call made BY a claim-reviewer seat (subagent payload whose `agent_type`, or whose transcript `.meta.json` `agentType`,
               is `claim-reviewer`) is denied when a path field (Read `file_path`; Glob `pattern` and `path`; Grep `path` and `glob`) or
               the Bash `command` names protected state: any subagent transcript or meta file (`subagents/`, `agent-<id>.jsonl`,
               `agent-<id>.meta.json`), a background task output file (`tasks/<id>.output`), the claim ledger (`.claim-ledger`), the
               telemetry stores (`telemetry_local`, `.laiath/telemetry`, `events.ndjson`). A seat that issues SendMessage is denied outright
               (it has no such tool; the card lists Read, Glob, Grep, Bash).
  R-SEAT-RESUME a `SendMessage` from any caller (main, an author, any subagent) whose target is the type name `claim-reviewer`, or an
               agent id that resolves to that type (the transcript `.meta.json` next to the session, or `agent-types.<session>.json` in the
               ledger dir), is denied: a seat is launched only by `claim-audit-dispatcher` through Agent (audit-recursion-guard Step D) and a
               resume through SendMessage would be a second launch path.

Not enforceable here (stated, not claimed): the platform alone decides where a seat's `SubagentHandback` text is delivered (the tool takes
`message` only, no recipient), so a hook can neither redirect nor strip it; a Bash command that builds a protected path at run time
(string concatenation, `$(...)`, a glob that expands inside the shell) is not seen by a text scan.

Fails open (prints nothing) on any exception, a malformed payload or a tool other than the five. A deny is exit 0 with
`hookSpecificOutput.permissionDecision = "deny"`; an allow prints nothing. Stdlib plus the hooks folder (runs under `-I -S`).
"""

import json
import os
import re
import posixpath
import shlex
import sys

NAME = "claim-seat-isolation"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error
    import _sidechain
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

SEAT = "claim-reviewer"
TOOLS = ("Read", "Glob", "Grep", "Bash", "SendMessage")
PATH_FIELDS = {"Read": ("file_path", "path"), "Glob": ("pattern", "path"), "Grep": ("path", "glob"), "Bash": ("command",)}
SEND_TARGET_FIELDS = ("to", "target", "recipient")
PROTECTED = (
    ("subagent transcripts", re.compile(r"(?:^|[/\s'\"=])subagents(?:/|$|[\s'\"])")),
    ("subagent transcript or meta file", re.compile(r"agent-[A-Za-z0-9_-]+\.(?:jsonl|meta\.json)")),
    ("background task output", re.compile(r"/tasks/[A-Za-z0-9_.-]+\.output")),
    ("claim ledger", re.compile(r"\.claim-ledger")),
    ("telemetry store", re.compile(r"(?:^|[/\s'\"=])telemetry_local(?:/|$|[\s'\"])|\.laiath/telemetry(?:/|$|[\s'\"])|events\.ndjson")),
)


def _texts(tool, ti):
    out = []
    for f in PATH_FIELDS.get(tool, ()):
        v = ti.get(f)
        if isinstance(v, str):
            out.append(v)
    return out


GREP_HEADS = ("grep", "egrep", "fgrep", "rg", "ugrep", "ag")
GREP_VALUE_OPTS = ("-m", "-A", "-B", "-C", "-f", "--max-count", "--file", "--after-context", "--before-context", "--context", "-g", "--glob", "-t", "--type")
SEGMENT_BREAKS = (";", "&&", "||", "|", "&", "\n", "(", ")")


def _grep_pattern_index(seg):
    """Index in `seg` (one simple command, tokens) of a grep-family search pattern operand, else None."""
    i = 0
    if seg and seg[0] == "git":
        if len(seg) < 2 or seg[1] != "grep":
            return None
        i = 2
    elif seg and os.path.basename(seg[0]) in GREP_HEADS:
        i = 1
    else:
        return None
    while i < len(seg):
        t = seg[i]
        if t in ("-e", "--regexp") and i + 1 < len(seg):
            return i + 1
        if t.startswith("--regexp="):
            return None
        if t == "--":
            return i + 1 if i + 1 < len(seg) else None
        if t in GREP_VALUE_OPTS:
            i += 2
            continue
        if t.startswith("-") and len(t) > 1:
            i += 1
            continue
        return i
    return None


# GNU-grep-family heads whose attached `--exclude=` / `--exclude-dir=` value is a skip pattern. `git grep` has no such option, `rg` uses
# `-g '!x'` and `ag` uses `--ignore`, so those heads keep their base scan.
EXCLUDE_HEADS = ("grep", "egrep", "fgrep", "ugrep")


def _exclude_option_indices(seg):
    """Token indices in `seg` (one simple command) of an attached `--exclude=` / `--exclude-dir=` option, else an empty set.

    The attached value names what to SKIP, not what to read, so it is not a protected operand. Only these two attached forms in a
    grep-family segment are exempt: the walk stops at `--` (everything after is an operand), the value of an option that takes
    the next token (`GREP_VALUE_OPTS`, `-e`, `--regexp`) is never tested, and every path operand, `--exclude-from=`, `--file`
    value, separate-word form and non-grep head stays scanned. A value holding `$` or a backtick expands a command, which is a
    read, so it stays scanned."""
    if not seg or os.path.basename(seg[0]) not in EXCLUDE_HEADS:
        return set()
    out = set()
    i = 1
    while i < len(seg):
        t = seg[i]
        if t == "--":
            break
        if t in GREP_VALUE_OPTS or t in ("-e", "--regexp"):
            i += 2
            continue
        if (t.startswith("--exclude=") or t.startswith("--exclude-dir=")) and "$" not in t and "`" not in t:
            out.add(i)
        i += 1
    return out


def _bash_scan_text(cmd):
    """The Bash command text a seat's protected-state scan should see: the search pattern operand of a grep-family command
    (it names a literal to look for, no store is read) and a token under `hooks/tests/` (a test fixture dir, never the live
    store) are dropped; every path operand stays. Any tokenising problem returns the whole command (scan everything)."""
    try:
        lex = shlex.shlex(cmd, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        toks = list(lex)
    except Exception:
        return cmd
    segs, cur = [], []
    for t in toks:
        if t and set(t) <= set(";&|()"):
            segs.append(cur)
            cur = []
        else:
            cur.append(t)
    segs.append(cur)
    out = []
    for seg in segs:
        k = _grep_pattern_index(seg)
        exclude_indices = _exclude_option_indices(seg)
        for j, t in enumerate(seg):
            if j == k or j in exclude_indices or "hooks/tests/" in posixpath.normpath(t.replace("\\", "/")) + "/":
                continue
            out.append(t)
        out.append(";")
    return " ".join(out)


def protected_hit(tool, ti):
    """The label of the first protected state a seat's call names, else None. Pure."""
    for text in _texts(tool, ti):
        if tool == "Bash":
            text = _bash_scan_text(text)
        norm = text.replace("\\", "/")
        for label, rx in PROTECTED:
            if rx.search(norm):
                return label
    return None


def send_target(ti):
    return next((ti[f] for f in SEND_TARGET_FIELDS if isinstance(ti.get(f), str) and ti[f]), None)


def _agent_types(root, session):
    try:
        import _claim_ledger as L
        import _safe_io as IO
        data = json.loads(IO.read_text(os.path.join(L.ledger_dir(root), f"agent-types.{L._safe(session)}.json"), 64 * 1024))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def target_is_seat(payload, ti, root):
    """True when a SendMessage target is the seat type name or an agent id that resolves to it."""
    to = send_target(ti)
    if to is None:
        return False
    if to.strip().lower().rsplit(":", 1)[-1] == SEAT:
        return True
    ident = to[len("agent-"):] if to.startswith("agent-") else to
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,120}", ident):
        return False
    tp = payload.get("transcript_path")
    if isinstance(tp, str) and tp.endswith(".jsonl"):
        try:
            import _claim_ledger as L
            if L._meta_type(os.path.join(tp[:-len(".jsonl")], "subagents", "agent-%s.jsonl" % ident)) == SEAT:
                return True
        except Exception:
            pass
    session = payload.get("session_id")
    if root and isinstance(session, str) and session:
        types = _agent_types(root, session)
        if types.get(ident) == SEAT or types.get(to) == SEAT:
            return True
    return False


def decide(payload, root=None):
    """`None` to allow, else `(kind, what, next)` for a deny. Pure apart from the small meta / agent-types reads of R-SEAT-RESUME."""
    tool = payload.get("tool_name")
    if tool not in TOOLS:
        return None
    ti = payload.get("tool_input")
    ti = ti if isinstance(ti, dict) else {}
    is_sub, _aid, atype, _tp = _sidechain.resolve_sidechain(payload)
    if is_sub and atype == SEAT:
        if tool == "SendMessage":
            return ("seat_send", "a claim-reviewer seat sends no message; its report goes to its dispatcher through the hand-back only.",
                    "write your per-claim verdict sections as your final report and stop; message no agent.")
        hit = protected_hit(tool, ti)
        if hit:
            return ("seat_read", f"a claim-reviewer seat may not read {hit} (other seats' transcripts, outputs and verdicts stay hidden).",
                    "judge each claim from its own evidence pointers (repo files and cmd: lines) only; never open another seat's or the ledger's records.")
        return None
    if tool == "SendMessage" and target_is_seat(payload, ti, root):
        return ("seat_resume", "a claim-reviewer seat is resumed only by claim-audit-dispatcher; no other caller may message it.",
                "dispatch claim-audit-dispatcher with your claim batch instead of messaging a reviewer seat.")
    return None


def emit_deny(kind, what, nxt, payload):
    text = "\n".join((
        f"{NAME}: denied ({kind}) — {what}", f"NEXT: {nxt}",
        "STOP: a denied call is not retried through another tool or path; return your result to your caller."))
    try:
        import _hook_errors
        text = _hook_errors.repeat_form(NAME, payload, text)
        _hook_errors.record_deny(NAME, "deny", payload, text)
    except Exception:
        pass
    sys.stdout.write(json.dumps({
        "hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": text},
    }) + "\n")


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
            return
        if not isinstance(payload, dict):
            hook_error(NAME, ValueError("hook payload is not a JSON object"), None, "open")
            return
        root = None
        try:
            import _claim_ledger as L
            import _claim_step as ST
            root = L.project_root(ST.real_cwd(payload.get("cwd")))
        except Exception:
            root = None
        res = decide(payload, root)
        if res:
            emit_deny(res[0], res[1], res[2], payload)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


if __name__ == "__main__":
    main()
    sys.exit(0)
