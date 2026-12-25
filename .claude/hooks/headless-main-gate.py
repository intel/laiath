#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse hook: headless MAIN exploration/edit gate (steering, not a sandbox).

Active only when LAIATH_HEADLESS_GOAL=1 AND the caller is main (no agent_id).
Denies main's source reads/edits, cargo builds and GPU-exec calls so they get
routed to research / runner / executor / implement. Bash is tokenized with shlex (not
substring-matched) so bookkeeping commands that merely *mention* a source path
(subtasks.py --evidence "...radix.rs", git add laiath/crates/...) stay allowed.
Fails open (exit 0, call proceeds) on any exception or shlex error; an internal
hook error is visible + recorded via _hook_errors.
"""

import json
import os
import re
import shlex
import sys

NAME = "headless-main-gate"
_HOOKS_DIR = os.path.dirname(os.path.abspath(__file__))
if _HOOKS_DIR not in sys.path:  # the guard re-executes this file per call: no growth
    sys.path.insert(0, _HOOKS_DIR)
try:
    from _hook_errors import fault_point, hook_error, record_deny, repeat_form, system_cap
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

_STOP = "STOP: a denied call is not retried through another tool or path; dispatch the agent named in NEXT or report the blocked work."


def _msg(rid: str, what: str, nxt: str, detail: str = "", stop: str = _STOP) -> str:
    """Hook message contract (SID-009 M1): verdict, NEXT, optional DETAIL, STOP."""
    return "\n".join(x for x in (f"{NAME}: denied ({rid}) \u2014 {what}", f"NEXT: {nxt}",
                                  f"DETAIL: {detail}" if detail else "", stop) if x)


DENY_REASON = _msg(
    "main-orchestrates", "main is the orchestrator and does not read, search or run source or build paths itself.",
    "dispatch `research` (read/explore), `runner` (cargo/GPU runs; `executor` per the executor threshold, see docs/harness/waiting-time-playbook.md) or `implement`/`debug` (edits).",
    "allowed here: .laiath/scripts/*, git, task files, agent output files.")

SRC_EXTS = (".rs", ".py", ".sh", ".cpp", ".h", ".hpp", ".sycl", ".toml")
KEYWORDS = {"for", "in", "do", "done", "if", "then", "else", "elif", "fi",
            "while", "until", "[", "]", "[[", "]]", "{", "}", "!", "time"}
READERS = {"grep", "egrep", "rg", "sed", "awk", "cat", "head", "tail", "nl",
           "less", "wc", "diff", "find"}
SEPARATOR_CHARS = set(";&|()")


def _is_headless() -> bool:
    return os.environ.get("LAIATH_HEADLESS_GOAL") == "1"


def _norm(p: str, project_dir: str) -> str:
    p = (p or "").replace("\\", "/")
    pd = (project_dir or "").replace("\\", "/").rstrip("/")
    for pre in ("$CLAUDE_PROJECT_DIR", "${CLAUDE_PROJECT_DIR}"):
        if p == pre or p.startswith(pre + "/"):
            p = p[len(pre):]
            return p.lstrip("/")
    if pd and (p == pd or p.startswith(pd + "/")):
        return p[len(pd):].lstrip("/")
    while p.startswith("./"):
        p = p[2:]
    return p


def is_root(p: str, project_dir: str) -> bool:
    return _norm(p, project_dir) in ("", ".", "./")


def is_source(path: str, project_dir: str = "") -> bool:
    rel = _norm(path, project_dir)
    if not rel or rel == ".":
        return False
    segs = [s for s in rel.split("/") if s]
    if not segs:
        return False
    if segs[0] == "laiath":
        return True
    if any(a == "laiath" and b == "crates" for a, b in zip(segs, segs[1:])):
        return True
    if "scenarios" in segs or "workloads" in segs:
        return True
    if segs[-1].lower().endswith(SRC_EXTS):
        if rel.startswith(".laiath/scripts/") or "/.laiath/scripts/" in rel:
            return False
        return True
    return False


def _is_bookkeeping(path: str, project_dir: str) -> bool:
    rel = _norm(path, project_dir)
    return (
        rel.startswith(".laiath/tasks/")
        and rel.endswith((".md", ".yaml", ".json"))
        and not is_source(path, project_dir)
    )


_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n(.*?)\n\s*\2[ \t]*(?=\n|$)", re.S)


def _strip_heredocs(cmd: str) -> str:
    # Drop unquoted heredoc bodies (they are data, not commands).
    return _HEREDOC.sub(lambda m: cmd[m.start():m.start(3)].split("\n")[0], cmd)


def _newlines_to_semis(cmd: str) -> str:
    """Unquoted newlines become ` ; ` and an unquoted comment (a `#` that starts a word, up to its newline) is
    dropped here, so a comment never swallows the commands after its newline (shlex would read to the end)."""
    out, quote, esc, prev, pre, bt = [], "", False, "\n", "\n", False
    i, n = 0, len(cmd)
    while i < n:
        ch = cmd[i]
        i += 1
        if not esc and ch == "`" and quote != "'":
            bt = not bt  # inside a backtick substitution a comment ends at the closing backtick
        if esc:
            esc = False
            if ch == "\n" and not quote:
                # an escaped newline joins the lines: the word goes on, so `a\<nl>#b` is not a comment
                out.append(ch)
                prev = pre
                continue
        elif ch == "\\" and quote != "'":
            esc = True
            pre = prev
        elif quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == "#" and (prev.isspace() or prev in ";|&()<>"):
            while i < n and cmd[i] != "\n" and not (bt and cmd[i] == "`"):
                i += 1
            prev = " "
            continue
        elif ch == "\n":
            out.append(" ; ")
            prev = "\n"
            continue
        out.append(ch)
        prev = ch
    return "".join(out)


def _simple_commands(cmd: str) -> list:
    """Tokenize and split into simple commands. Raises ValueError on bad quoting."""
    cmd = _newlines_to_semis(_strip_heredocs(cmd))
    lex = shlex.shlex(cmd, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    lex.commenters = ""  # comments are dropped by _newlines_to_semis; shlex would also eat `a#b` and the rest of the line
    cmds, cur, skip = [], [], False
    for tok in lex:
        if tok and set(tok) <= SEPARATOR_CHARS:
            if cur:
                cmds.append(cur)
            cur, skip = [], False
            continue
        if any(c in tok for c in "<>") and set(tok) <= set("<>&;|()0123456789"):
            skip = True  # redirection operator: drop its target too
            continue
        if skip:
            skip = False
            continue
        cur.append(tok)
    if cur:
        cmds.append(cur)
    return cmds


def _opts_and_args(args: list):
    opts = [a for a in args if a.startswith("-") and a != "-"]
    pos = [a for a in args if not (a.startswith("-") and a != "-")]
    return opts, pos


def bash_verdict(cmd: str, project_dir: str = ""):
    """Return a deny reason string, or None to allow."""
    try:
        cmds = _simple_commands(cmd)
    except ValueError:
        return None
    cwd = ""
    for toks in cmds:
        i = 0
        while i < len(toks):
            t = toks[i]
            if t in KEYWORDS:
                i += 1
            elif re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", t):
                i += 1
            elif t == "env":
                i += 1
            elif t == "timeout":
                i += 1
                while i < len(toks) and toks[i].startswith("-"):
                    i += 1
                if i < len(toks) and re.match(r"^[0-9.]+[smhd]?$", toks[i]):
                    i += 1
            else:
                break
        toks = toks[i:]
        if not toks:
            continue
        prog = os.path.basename(toks[0].replace("\\", "/"))
        args = toks[1:]
        if prog == "cd":
            if args and args[0] not in ("-",):
                d = args[0]
                if not (d.startswith("/") or d.startswith("$") or d.startswith("~")) and cwd:
                    d = cwd.rstrip("/") + "/" + d
                cwd = d
            continue
        if prog == "cargo":
            return DENY_REASON
        if "LAIATH_GPU_EXEC" in toks[0] or prog == "remote_client_exec.sh":
            return DENY_REASON
        if prog in ("bash", "sh") and args and (
            os.path.basename(args[0]) == "remote_client_exec.sh"
        ):
            return DENY_REASON
        if prog not in READERS:
            continue
        opts, pos = _opts_and_args(args)

        def full(a: str) -> str:
            if cwd and not (a.startswith("/") or a.startswith("$") or a.startswith("~")):
                return cwd.rstrip("/") + "/" + a
            return a

        if prog == "sed" and any(
            o == "--in-place" or o.startswith("--in-place=") or re.match(r"^-[A-Za-z]*i", o)
            for o in opts
        ):
            files = pos[1:]
            if any(not _is_bookkeeping(full(f), project_dir) for f in files):
                return DENY_REASON
        if cwd and is_source(cwd, project_dir):
            return DENY_REASON
        if prog == "find":
            paths = []
            for a in args:
                if a.startswith("-") or a in ("!", "(", ")"):
                    break
                paths.append(a)
            if not paths or any(is_root(full(p), project_dir) for p in paths):
                if not cwd or is_root(cwd, project_dir):
                    return DENY_REASON
            for p in paths:
                if is_root(p, project_dir) or is_source(full(p), project_dir):
                    return DENY_REASON
            continue
        if prog in ("grep", "egrep", "rg"):
            paths = pos[1:]
            recursive = prog == "rg" or any(
                o in ("--recursive", "--dereference-recursive")
                or re.match(r"^-[A-Za-z]*[rR]", o)
                for o in opts
            )
            if recursive and any(is_root(p, project_dir) for p in paths):
                return DENY_REASON
            if prog == "grep" and recursive and not paths and (not cwd or is_root(cwd, project_dir)):
                return DENY_REASON
        for a in pos:
            if is_source(full(a), project_dir):
                return DENY_REASON
    return None


def sleep_verdict(cmd: str, timeout_ms=None):
    """Deny a Bash call whose summed `sleep` exceeds its timeout (default 120 s) - 30 s."""
    try:
        cmds = _simple_commands(cmd)
    except ValueError:
        return None
    total = 0.0
    for toks in cmds:
        i = 0
        while i < len(toks) and (
            toks[i] in KEYWORDS or toks[i] == "env" or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", toks[i])
        ):
            i += 1
        toks = toks[i:]
        if not toks or os.path.basename(toks[0]) != "sleep":
            continue
        for a in toks[1:]:
            m = re.match(r"^([0-9]+(?:\.[0-9]+)?)([smhd]?)$", a)
            if m:
                total += float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]
    n = int(total)
    if n <= 0:
        return None
    # 540 s: one call must stay under the Bash tool cap (600 s, after which a foreground call moves to the background); see docs/harness/waiting-time-playbook.md (C6, C8).
    if n > 540:
        return _msg("sleep-over-540", f"this command sleeps {n} s, more than one call may.",
                    "split it into calls of <= 540 s, each with the Bash `timeout` parameter set.")
    t = timeout_ms if isinstance(timeout_ms, (int, float)) and timeout_ms > 0 else 120000
    if t < (n + 30) * 1000:
        need = min(600000, (n + 60) * 1000)
        return _msg("sleep-timeout", f"this command sleeps {n} s but the Bash timeout is {int(t) // 1000} s "
                    "(default 120 s), so the call would be moved to the background at its timeout.",
                    f"re-issue the same command with the Bash `timeout` parameter = {need}.",
                    "a sleep is never a wait method; see docs/harness/waiting-time-playbook.md")
    return None


ROOT_SEARCH_REASON = _msg(
    "root-search", "Grep/Glob without `path` searches the repo root.",
    "repeat the search with an explicit non-root `path` (e.g. a .laiath/tasks/<task>/ file or dir).",
    "for genuine source exploration dispatch `research` instead.")


def _deny(reason: str = DENY_REASON, payload=None) -> None:
    reason = repeat_form(NAME, payload, reason)
    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }, ensure_ascii=False))


RECORD_REASON = _msg(
    "verdict-record", "recording a check verdict is the `check` agent's action, not main's.",
    "dispatch `check` (CHECK-MODE: review|gate); it runs check_verdict.py record.",
    "`check_verdict.py show` and reads are allowed.")
_VERDICT_FILE = "check-verdicts.jsonl"


ROUTE_REASON = _msg(
    "scope-route", "main never decides a scope-deferred item (R9).",
    "spawn `plan` to settle the item.",
    "scope.json / scope.seal.json are written by `scope` (and plan's append-only plan_decision), plan.md "
    "`Deferred decisions` rows by `plan`, and `scope_validate.py --seal` runs only in `scope`.")
_SCOPE_FILES = ("scope.json", "scope.seal.json")
_Q_ROW = re.compile(r"^\s*\|\s*Q\d+\s*\|", re.M)


PLAN_BASH_REASON = _msg(
    "plan-bash-edit", "main does not edit a task `plan.md` through Bash (`sed -i`, `cat >>`, `tee`, a redirect, `cp`/`mv`).",
    "spawn `plan` for design content; a coordination note in plan.md goes through the Write or Edit tool.",
    "reads (`cat`, `grep`, `sed -n`) of plan.md stay allowed.")
_PLAN_TARGET = re.compile(r"(?:^|/)plan\.md$")
_PLAN_DEST_CMDS = ("cp", "mv", "install", "ln", "truncate", "rsync")


def _plan_md_target(tok: str, cmd: str) -> bool:
    """A word naming a task plan.md: under a `tasks/` path, or bare `plan.md` in a command that names `.laiath/tasks/`."""
    t = tok.replace("\\", "/").strip("`")
    return bool(_PLAN_TARGET.search(t)) and ("/tasks/" in "/" + t or ".laiath/tasks/" in cmd)


def plan_bash_write(cmd: str) -> bool:
    """True when a Bash command writes a task plan.md: a `>`/`>>` redirect, `tee`, `sed -i`/`perl -i`, `dd of=`, or
    `cp`/`mv`/`install`/`ln`/`truncate`/`rsync` with the plan as its last operand. Quoted mentions and reads do not match."""
    text = _newlines_to_semis(_strip_heredocs(cmd))
    try:
        lex = shlex.shlex(text, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        lex.commenters = ""
        toks = list(lex)
    except ValueError:
        return False
    seg, want_target, skip_in = [], False, False
    segs = []
    for t in toks:
        if t and set(t) <= SEPARATOR_CHARS:
            segs.append(seg)
            seg, want_target, skip_in = [], False, False
            continue
        if t and set(t) <= set("<>&;|()0123456789") and ">" in t:
            if _is_redirect_out(t):
                want_target = True
            continue
        if t and set(t) <= set("<>&;|()0123456789"):
            skip_in = t == "<"                       # the word after `<` is read as input (`tee out.txt < plan.md` reads the plan)
            continue
        if skip_in:
            skip_in = False
            continue
        if want_target:
            want_target = False
            if _plan_md_target(t, cmd):
                return True
            continue
        seg.append(t)
    segs.append(seg)
    for seg in segs:
        names = [os.path.basename(t.replace("\\", "/")) for t in seg]
        plans = [t for t in seg if _plan_md_target(t, cmd)]
        if not plans:
            continue
        if "tee" in names:
            return True
        for i, n in enumerate(names):
            rest = seg[i + 1:]
            if n == "sed" and any(a == "--in-place" or a.startswith("--in-place=") or re.match(r"^-[A-Za-z]*i", a) for a in rest if a.startswith("-")):
                return True
            if n == "perl" and any(re.match(r"^-[A-Za-z]*i", a) for a in rest if a.startswith("-")):
                return True
            if n in _PLAN_DEST_CMDS and rest and _plan_md_target(rest[-1], cmd):
                return True
        if any(t.startswith("of=") and _plan_md_target(t[3:], cmd) for t in seg):
            return True
    return False


def _is_redirect_out(op: str) -> bool:
    """`>`, `>>`, `>|`, `2>`, `&>` write to the next word; `>&2`/`2>&1` (a descriptor duplication) does not."""
    return bool(re.fullmatch(r"[0-9]*>{1,2}\|?|&>{1,2}", op))


def record_bash_verdict(cmd: str):
    """C10: deny main's verdict-record writes through Bash."""
    if plan_bash_write(cmd):
        return PLAN_BASH_REASON
    cmd = _strip_heredocs(cmd)
    if re.search(r">>?\s*['\"]?[^\s'\"]*scope/scope(\.seal)?\.json", cmd):
        return ROUTE_REASON
    if re.search(r">>?\s*['\"]?[^\s'\"]*" + re.escape(_VERDICT_FILE), cmd):
        return RECORD_REASON
    try:
        cmds = _simple_commands(cmd)
    except ValueError:
        return None
    for toks in cmds:
        names = [os.path.basename(t.replace("\\", "/")) for t in toks]
        for i, n in enumerate(names):
            if n == "check_verdict.py" and "record" in toks[i + 1:]:
                return RECORD_REASON
            if n == "subtasks.py" and any("verdict=" in t for t in toks[i + 1:]):
                return RECORD_REASON
        if "tee" in names and any(n.endswith(_VERDICT_FILE) for n in names):
            return RECORD_REASON
        if "tee" in names and any(n in _SCOPE_FILES for n in names):
            return ROUTE_REASON
        for i, n in enumerate(names):
            if n == "scope_validate.py" and "--seal" in toks[i + 1:]:
                return ROUTE_REASON
    return None


RUN_REASON = _msg(
    "validation-run", "main never runs `validation_status.py run` or `repo-ult` (directly or via a script or `bash -c`).",
    "dispatch `runner` (or `executor` per the executor threshold, see docs/harness/waiting-time-playbook.md) (for `repo-ult` with a line `REPO-ULT: <task>`; for `run` with the `validation_status.py run` command).",
    "other subcommands (lint, impact, promote, summary) are allowed.")


_SHELLS = ("bash", "sh", "zsh", "dash", "ksh")
_OPT_ARG = ("-o", "+o", "-O", "+O", "--rcfile", "--init-file")
_STDIN_OPERANDS = ("-", "/dev/stdin", "/proc/self/fd/0")
_CFLAG = re.compile(r"^-[A-Za-z]*c[A-Za-z]*$")
_NOT_SHELL_CMD = READERS | {"echo", "printf", "git"}


def _file_text(path: str, project_dir: str):
    p = path if os.path.isabs(path) else os.path.join(project_dir or ".", path)
    try:
        if not os.path.isfile(p):
            return None
        with open(p, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    return "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))


def _run_in_named_files(raw: str, project_dir: str, depth: int) -> bool:
    """A stdin-fed shell runs whatever the raw text feeds it: scan every heredoc body, every word holding
    whitespace (inline text such as `echo '<cmd>' | bash`) and every existing file named anywhere in it."""
    for m in _HEREDOC.finditer(raw):
        if _run_in_text(m.group(3), project_dir, depth + 1):
            return True
    try:
        lex = shlex.shlex(_newlines_to_semis(_strip_heredocs(raw)), posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        lex.commenters = ""  # as in _simple_commands: `a#b` or `$#` must not hide the words after it
        # known limit: a command substitution inside a quoted word is scanned only as text, not run through the lexer again
        words = [w for w in lex if w and not set(w) <= set("<>&;|()0123456789")]
    except ValueError:
        return False
    for w in words:
        if re.search(r"\s", w) and _run_in_text(w, project_dir, depth + 1):
            return True
        text = _file_text(w.strip("`"), project_dir)
        if text is not None and _run_in_text(text, project_dir, depth + 1):
            return True
    return False


def _run_in_cmds(cmds, project_dir: str, depth: int = 0, raw: str = "") -> bool:
    for toks in cmds:
        names = [os.path.basename(t.replace("\\", "/")) for t in toks]
        for i, n in enumerate(names):
            if n == "validation_status.py" and names[0] not in READERS and names[0] not in ("echo", "printf"):
                rest = [t for t in toks[i + 1:] if not t.startswith("-")]
                if rest and rest[0] in ("run", "repo-ult") and not {"-h", "--help"} & set(toks[i + 1:]):
                    return True
        if depth >= 3 or not toks:
            continue
        if names[0] not in _NOT_SHELL_CMD and not (names[0] in ("which", "type") or (names[0] == "command" and toks[1:2] in (["-v"], ["-V"]))):
            sh = next((k for k, n in enumerate(names) if re.sub(r"\.exe$", "", n) in _SHELLS), None)
            if sh is not None:
                rest = toks[sh + 1:]
                i, cflag = 0, False
                while i < len(rest) and rest[i].startswith(("-", "+")) and rest[i] != "-":
                    t = rest[i]
                    i += 1
                    if t == "--":
                        break
                    if t in _OPT_ARG:
                        i += 1
                    elif _CFLAG.match(t):
                        cflag = True
                arg = rest[i] if i < len(rest) else None
                if cflag:
                    if arg is not None and _run_in_text(arg, project_dir, depth + 1):
                        return True
                    if arg is not None and ("$(" in arg or "`" in arg) and _run_in_named_files(arg, project_dir, depth):
                        return True
                    if "xargs" in names[:sh] and _run_in_named_files(raw, project_dir, depth):
                        return True
                elif arg is None or arg in _STDIN_OPERANDS:
                    if _run_in_named_files(raw, project_dir, depth):
                        return True
                else:
                    text = _file_text(arg, project_dir)
                    if text is not None and _run_in_text(text, project_dir, depth + 1):
                        return True
                continue
        k = 0
        while k < len(toks):
            t = toks[k]
            if t in KEYWORDS or t in ("env", "nohup") or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", t):
                k += 1
            elif t == "timeout":
                k += 1
                while k < len(toks) and toks[k].startswith("-"):
                    k += 1
                if k < len(toks) and re.match(r"^[0-9.]+[smhd]?$", toks[k]):
                    k += 1
            else:
                break
        toks, names = toks[k:], names[k:]
        if not toks:
            continue
        script = None
        if names[0] in ("source", ".") or toks[0].endswith(".sh"):
            script = toks[1] if names[0] in ("source", ".") and len(toks) > 1 else (
                toks[0] if toks[0].endswith(".sh") else None)
        if script:
            text = _file_text(script, project_dir)
            if text is not None and _run_in_text(text, project_dir, depth + 1):
                return True
    return False


def _run_in_text(text: str, project_dir: str, depth: int) -> bool:
    try:
        return _run_in_cmds(_simple_commands(text), project_dir, depth, text)
    except ValueError:
        return False


def run_verdict(cmd: str, project_dir: str = ""):
    """D22: deny main's `validation_status.py run` / `repo-ult` (direct, via script file, or bash -c)."""
    return RUN_REASON if _run_in_text(cmd, project_dir, 0) else None


def record_file_verdict(name: str, ti: dict):
    """C10: deny main's Write/Edit of the verdict file or an ESCALATION-RESOLVED plan.md."""
    p = (ti.get("file_path") or "").replace("\\", "/")
    base = os.path.basename(p)
    if name in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        p = (ti.get("file_path") or ti.get("notebook_path") or "").replace("\\", "/")
        base = os.path.basename(p)
        if base in _SCOPE_FILES and "/scope/" in "/" + p:
            return ROUTE_REASON
    if name in ("Write", "Edit", "MultiEdit") and base == _VERDICT_FILE:
        return RECORD_REASON
    if name in ("Write", "Edit", "MultiEdit") and base == "plan.md":
        texts = [ti.get("content"), ti.get("new_string")]
        texts += [e.get("new_string") for e in (ti.get("edits") or []) if isinstance(e, dict)]
        if any(isinstance(t, str) and _Q_ROW.search(t) for t in texts):
            return ROUTE_REASON
        if any(isinstance(t, str) and "ESCALATION-RESOLVED" in t for t in texts):
            return _msg("escalation-resolved", "ESCALATION-RESOLVED in plan.md is written by the `plan` agent, not main.",
                        "spawn `plan`.")
    return None


def _specific_deny(reason, name, ti):
    """The generic DENY_REASON, with the denied call quoted and the one agent to dispatch named."""
    if reason is not DENY_REASON:
        return reason
    if name == "Bash":
        cmd = " ".join((ti.get("command") or "").split())
        q = "Bash `%s`" % (cmd[:140] + (" ..." if len(cmd) > 140 else ""))
        agent = "runner` (a build/GPU run; `executor` per the executor threshold, see docs/harness/waiting-time-playbook.md) or `research` (reading/searching source)"
    elif name in ("Read", "Grep", "Glob"):
        q = "%s of `%s`" % (name, (ti.get("file_path") or ti.get("path") or "")[:200])
        agent = "research` (it reads and searches source for you)"
    else:
        q = "%s of `%s`" % (name, (ti.get("file_path") or ti.get("notebook_path") or "")[:200])
        agent = "implement` (new work) or `debug` (a fix); never edit source from main"
    return _msg("main-orchestrates", "main does not read, search, run or edit source or build paths itself; denied: " + q + ".",
                "dispatch `" + agent + ".",
                "allowed here: .laiath/scripts/*, git, task files, agent output files.")


def verdict(payload: dict):
    """Pure decision for a tool call; deny reason or None."""
    return _specific_deny(_verdict(payload), payload.get("tool_name"), payload.get("tool_input") or {})


def _verdict(payload: dict):
    project_dir = os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or ""
    name = payload.get("tool_name")
    ti = payload.get("tool_input") or {}
    if name == "Bash":
        cmd = ti.get("command") or ""
        return (bash_verdict(cmd, project_dir) or record_bash_verdict(cmd)
                or run_verdict(cmd, project_dir) or sleep_verdict(cmd, ti.get("timeout")))
    if name in ("Read", "Edit", "Write", "MultiEdit", "NotebookEdit"):
        p = ti.get("file_path") or ti.get("notebook_path") or ""
        if is_source(p, project_dir):
            return DENY_REASON
        return record_file_verdict(name, ti)
    if name in ("Grep", "Glob"):
        p = ti.get("path") or ""
        if not p or is_root(p, project_dir):
            return ROOT_SEARCH_REASON
        return DENY_REASON if is_source(p, project_dir) else None
    return None


def main() -> None:
    payload = None
    try:
        fault_point(NAME)
        try:
            _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
            if not _raw.strip():
                sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
            payload = json.loads(_raw)
        except Exception as e:
            hook_error(NAME, e, None, "open")
        if not isinstance(payload, dict) or not _is_headless() or payload.get("agent_id"):
            return
        reason = verdict(payload)
        if reason:
            record_deny(NAME, "deny", payload, reason)
            _deny(reason, payload)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


if __name__ == "__main__":
    main()
    sys.exit(0)
