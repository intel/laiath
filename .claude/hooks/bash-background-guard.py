#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Bash Background Guard - PreToolUse Hook for Bash (issue I-09).

A shell job started with `nohup`, `setsid`, `disown` or a bare `&` gives the
agent no completion wake-up: the agent reports "still running" for minutes and
`TaskStop` is disabled. The wake-up comes only from the Bash tool argument
`run_in_background: true` (or the Monitor tool). This hook denies a Bash call
that starts such a detached job without `run_in_background`.

Hook input  (stdin JSON): { "tool_name": "Bash", "tool_input": { "command": "...", "run_in_background": bool } }
Hook output: pass = silent exit 0; deny = PreToolUse deny JSON (reason names the fix).

Zero false positive by construction (hooks AGENTS.md section 2 item 7): the text is judged only after here-document
bodies, quoted strings, comments and backslash escapes are removed; `&&`, `&>`, `>&`, `<&`, `|&` and `2>&1` are never
a trailing `&`; `nohup`, `setsid` and `disown` count only as the command word of a segment (after `;`, `&&`, `||`,
`|`, `(`, a newline, and optional `VAR=value` words), never as an argument. A command beyond the parse window is judged
on its leading window only. An internal error passes (fail open) with a visible HOOK-ERROR signal (_hook_errors adoption pattern).
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_deny, repeat_form, system_cap, tier_prefix
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR bash-background-guard helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

PARSE_WINDOW = 20000
HOOK = "bash-background-guard"

_HEREDOC_RE = re.compile(r"<<-?[ \t]*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
_SEGMENT_SPLIT_RE = re.compile(r"&&|\|\||[;|&(\n{]")
_ENV_WORD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=\S*$")
# a bare `&`: not `&&`, not `&>` (redirect), not preceded by `>` `<` `|` `&` (`>&2`, `<&3`, `2>&1`, `|&`)
_BARE_AMP_RE = re.compile(r"(?<![&<>|])&(?![&>])")
_DETACH_WORDS = ("nohup", "setsid", "disown")
_SHELL_LOOP_KW_RE = re.compile(r"\b(?:while|until|for)\b")
_SLEEP_KW_RE = re.compile(r"\bsleep\b")
_PGREP_KW_RE = re.compile(r"\bpgrep\b")
_BRACKET_TRICK_RE = re.compile(r"\[[^\]]\]")
_UNESCAPED_DOLLAR_RE = re.compile(r"(?<!\\)\$")
_PGREP_VAL_SHORT = frozenset("uUGPgstdFOr")
_PGREP_VAL_LONG = frozenset({
    "--euid", "--uid", "--group", "--parent", "--pgroup",
    "--session", "--terminal", "--delimiter", "--pidfile",
    "--older", "--runstates", "--signal", "--ns", "--nslist", "--cgroup",
})
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$", re.DOTALL)
_CMD_PREFIX_KW = frozenset({"while", "until", "if", "elif", "else", "then", "do", "!"})


def _strip_heredocs(cmd: str) -> str:
    """Remove here-document bodies (the operator line stays, the body and the delimiter line go)."""
    out = cmd
    pos = 0
    while True:
        m = _HEREDOC_RE.search(out, pos)
        if not m:
            return out
        nl = out.find("\n", m.end())
        if nl == -1:
            return out
        end = re.compile(r"\n[ \t]*" + re.escape(m.group(2)) + r"[ \t]*(?:\n|$)").search(out, nl)
        if not end:
            out = out[: nl + 1]          # unterminated: the rest is body
            return out
        out = out[: nl + 1] + out[end.end():]
        pos = nl + 1


def _strip_quotes_and_comments(cmd: str) -> str:
    """Replace quoted strings by `""`, drop backslash escapes and `#` comments (a `#` that starts a word)."""
    out = []
    i, n = 0, len(cmd)
    word_start = True
    while i < n:
        c = cmd[i]
        if c == "\\":
            i += 2
            word_start = False
            out.append("x")
            continue
        if c == "'":
            j = cmd.find("'", i + 1)
            i = n if j == -1 else j + 1
            out.append('""')
            word_start = False
            continue
        if c == '"':
            j = i + 1
            while j < n and cmd[j] != '"':
                j += 2 if cmd[j] == "\\" else 1
            i = j + 1
            out.append('""')
            word_start = False
            continue
        if c == "#" and word_start:
            j = cmd.find("\n", i)
            i = n if j == -1 else j
            continue
        out.append(c)
        word_start = c in " \t\n;|&(){"
        i += 1
    return "".join(out)


def _strip_comments_keep_quotes(cmd: str) -> str:
    """Drop `#` comments (a `#` that starts a word) while keeping quoted string literals intact."""
    out = []
    i, n = 0, len(cmd)
    word_start = True
    while i < n:
        c = cmd[i]
        if c == "\\":
            out.append(cmd[i : i + 2])
            i += 2
            word_start = False
            continue
        if c == "'":
            j = cmd.find("'", i + 1)
            end = n if j == -1 else j + 1
            out.append(cmd[i:end])
            i = end
            word_start = False
            continue
        if c == '"':
            j = i + 1
            while j < n and cmd[j] != '"':
                j += 2 if cmd[j] == "\\" else 1
            end = min(n, j + 1)
            out.append(cmd[i:end])
            i = end
            word_start = False
            continue
        if c == "#" and word_start:
            j = cmd.find("\n", i)
            i = n if j == -1 else j
            continue
        out.append(c)
        word_start = c in " \t\n;|&(){"
        i += 1
    return "".join(out)


def _consume_cmd_sub(raw: str, start: int) -> int:
    """Advance past `$(...)` starting at `start` (where `raw[start:start+2] == '$('`)."""
    i, n, depth = start + 2, len(raw), 1
    while i < n and depth > 0:
        c = raw[i]
        if c == "\\":
            i += 2
            continue
        if c == "'":
            end = raw.find("'", i + 1)
            i = n if end == -1 else end + 1
            continue
        if c == '"':
            i += 1
            while i < n and raw[i] != '"':
                i += 2 if raw[i] == "\\" else 1
            i = min(n, i + 1)
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        i += 1
    return i


def _consume_redir_word(raw: str, k: int) -> int:
    """Skip horizontal whitespace after a target-taking redirection operator and advance past its target word."""
    n = len(raw)
    while k < n and raw[k] in " \t":
        k += 1
    while k < n and raw[k] not in " \t\r\n;|&(){}<>":
        if raw[k : k + 2] == "$(":
            k = _consume_cmd_sub(raw, k)
        elif raw[k] == "'":
            end = raw.find("'", k + 1)
            k = n if end == -1 else end + 1
        elif raw[k] == '"':
            k += 1
            while k < n and raw[k] != '"':
                if raw[k : k + 2] == "$(":
                    k = _consume_cmd_sub(raw, k)
                else:
                    k += 2 if raw[k] == "\\" else 1
            k = min(n, k + 1)
        elif raw[k] == "`":
            end = raw.find("`", k + 1)
            k = n if end == -1 else end + 1
        elif raw[k] == "\\":
            k = min(n, k + 2)
        else:
            k += 1
    return k


def _pgrep_segments(raw: str) -> list[list[tuple[str, bool, bool, bool]]]:
    """Tokenize comment/heredoc-stripped shell text into segments of `(val, has_expand, is_opt, is_redir)`."""
    segs: list[list[tuple[str, bool, bool, bool]]] = [[]]
    i, n = 0, len(raw)
    while i < n:
        c = raw[i]
        if c in " \t\r":
            i += 1
            continue
        if c in "\n;(){}":
            if segs[-1]:
                segs.append([])
            i += 1
            continue
        if raw[i : i + 2] in ("&&", "||", "|&"):
            if segs[-1]:
                segs.append([])
            i += 2
            continue
        if raw[i : i + 2] == "&>":
            k = _consume_redir_word(raw, i + (3 if raw[i : i + 3] == "&>>" else 2))
            segs[-1].append((raw[i:k], False, False, True))
            i = k
            continue
        if c in "|&":
            if segs[-1]:
                segs.append([])
            i += 1
            continue
        if raw[i : i + 2] in ("<(", ">("):
            end = _consume_cmd_sub(raw, i)
            segs[-1].append((raw[i:end], True, False, False))
            i = end
            continue
        j = i
        while j < n and raw[j].isdigit():
            j += 1
        if j < n and raw[j] in "<>":
            if raw[j : j + 3] in ("<<<", "<<-"):
                k = _consume_redir_word(raw, j + 3)
            elif raw[j : j + 2] in ("<&", ">&"):
                if raw[j + 2 : j + 3] == "-":
                    k = j + 3
                else:
                    k = _consume_redir_word(raw, j + 2)
            elif raw[j : j + 2] in ("<<", "<>", ">>", ">|"):
                k = _consume_redir_word(raw, j + 2)
            else:
                k = _consume_redir_word(raw, j + 1)
            segs[-1].append((raw[i:k], False, False, True))
            i = k
            continue
        is_opt = raw[i] == "-"
        has_expand = False
        parts: list[str] = []
        while i < n and raw[i] not in " \t\r\n;|&(){}><":
            ch = raw[i]
            if raw[i : i + 2] == "$(":
                end = _consume_cmd_sub(raw, i)
                parts.append(raw[i:end])
                has_expand = True
                i = end
            elif ch == "'":
                end = raw.find("'", i + 1)
                if end == -1:
                    parts.append(raw[i + 1 :])
                    i = n
                else:
                    parts.append(raw[i + 1 : end])
                    i = end + 1
            elif ch == '"':
                i += 1
                while i < n and raw[i] != '"':
                    if raw[i : i + 2] == "$(":
                        end = _consume_cmd_sub(raw, i)
                        parts.append(raw[i:end])
                        has_expand = True
                        i = end
                    elif raw[i] == "\\":
                        if i + 1 < n and raw[i + 1] in '"\\$`\n':
                            parts.append(raw[i + 1])
                            i += 2
                        else:
                            parts.append(raw[i : i + 2])
                            i += 2
                    elif raw[i] == "$":
                        if i + 1 < n and raw[i + 1] != '"':
                            has_expand = True
                        parts.append("$")
                        i += 1
                    elif raw[i] == "`":
                        has_expand = True
                        parts.append("`")
                        i += 1
                    else:
                        parts.append(raw[i])
                        i += 1
                if i < n and raw[i] == '"':
                    i += 1
            elif ch == "`":
                end = raw.find("`", i + 1)
                has_expand = True
                if end == -1:
                    parts.append(raw[i:])
                    i = n
                else:
                    parts.append(raw[i : end + 1])
                    i = end + 1
            elif ch == "\\" and i + 1 < n:
                parts.append(raw[i + 1])
                i += 2
            elif ch == "$":
                if i + 1 < n and raw[i + 1] not in " \t\r\n;|&(){}><":
                    has_expand = True
                parts.append("$")
                i += 1
            else:
                parts.append(ch)
                i += 1
        segs[-1].append(("".join(parts), has_expand, is_opt, False))
    return [s for s in segs if s]


def _pgrep_cmd_index(words: list[tuple[str, bool, bool]]) -> int | None:
    """Index of `pgrep` when it sits in command position of `words`, else `None`."""
    i, n = 0, len(words)
    while i < n:
        val, exp, is_opt = words[i]
        if not is_opt and not exp and val in _CMD_PREFIX_KW:
            i += 1
            continue
        if not is_opt and _ENV_ASSIGN_RE.match(val):
            i += 1
            continue
        if not is_opt and not exp and val in ("time", "nohup", "setsid"):
            i += 1
            while i < n and words[i][2]:
                tok = words[i][0]
                i += 1
                if tok == "--":
                    break
            continue
        if not is_opt and not exp and val == "command":
            i += 1
            while i < n and words[i][2]:
                tok = words[i][0]
                if tok == "--":
                    i += 1
                    break
                if not tok.startswith("--") and any(ch in tok[1:] for ch in "vV"):
                    return None
                i += 1
            continue
        if not is_opt and not exp and val == "env":
            i += 1
            while i < n:
                tv, _, topt = words[i]
                if tv == "--":
                    i += 1
                    break
                if topt:
                    i += 2 if (tv in ("-u", "-C", "-S", "--unset", "--chdir", "--split-string")) else 1
                    continue
                if _ENV_ASSIGN_RE.match(tv):
                    i += 1
                    continue
                break
            continue
        if not is_opt and not exp and val == "nice":
            i += 1
            while i < n and words[i][2]:
                tv = words[i][0]
                if tv == "--":
                    i += 1
                    break
                i += 2 if tv in ("-n", "--adjustment") else 1
            continue
        if not is_opt and not exp and val == "timeout":
            i += 1
            while i < n and words[i][2]:
                tv = words[i][0]
                if tv == "--":
                    i += 1
                    break
                i += 2 if tv in ("-k", "-s", "--kill-after", "--signal") else 1
            if i < n:
                i += 1
            continue
        break
    if i < n:
        w, w_exp, w_opt = words[i]
        if not w_exp and not w_opt and (w == "pgrep" or (w.startswith("/") and w.endswith("/pgrep"))):
            return i
    return None


_NESTED_SHELL_ARG_RE = re.compile(
    r"""(?:\bssh\b[^'"\n;|&]*?\s|\b(?:bash|sh)\b(?:\s+-[A-Za-z]+)*?\s+-[A-Za-z]*c\s+)(?:'([^']*)'|"((?:[^"\\]|\\.)*)")"""
)


def self_matching_pgrep_loop(command: str) -> str | None:
    """Pattern literal when `command` is a shell loop (`while`/`until`/`for`) + `sleep` + unescaped `pgrep -f` matching itself.

    Also looks one level into the quoted argument of `ssh <host> '...'` and `bash|sh -c '...'` (GAP-50v)."""
    found = _self_matching_pgrep_loop_in(command, command)
    if found is not None:
        return found
    try:
        m = _NESTED_SHELL_ARG_RE.search(_strip_heredocs(command[:PARSE_WINDOW]))
        inner = (m.group(1) if m.group(1) is not None else m.group(2)) if m else None
        if inner:
            return _self_matching_pgrep_loop_in(inner, command)
    except Exception:
        return None
    return None


def _self_matching_pgrep_loop_in(text: str, command: str) -> str | None:
    win = _strip_heredocs(text[:PARSE_WINDOW])
    clean = _strip_quotes_and_comments(win)
    if not (_SHELL_LOOP_KW_RE.search(clean) and _SLEEP_KW_RE.search(clean) and _PGREP_KW_RE.search(clean)):
        return None
    for seg in _pgrep_segments(_strip_comments_keep_quotes(win)):
        words = [(val, exp, is_opt) for val, exp, is_opt, is_redir in seg if not is_redir]
        idx = _pgrep_cmd_index(words)
        if idx is None:
            continue
        has_full = False
        has_exact = False
        has_noop = False
        end_opts = False
        missing_arg = False
        extra_pos = False
        p = idx + 1
        pat_tok: tuple[str, bool] | None = None
        while p < len(words):
            val, exp, is_opt = words[p]
            if not end_opts and is_opt and val == "--":
                end_opts = True
                p += 1
                continue
            if not end_opts and is_opt and val.startswith("--"):
                opt_name = val.split("=", 1)[0]
                if opt_name == "--full":
                    has_full = True
                elif opt_name in ("--exact", "--ignore-ancestors", "--inverse"):
                    has_exact = True
                elif opt_name in ("--help", "--version"):
                    has_noop = True
                if "=" not in val and opt_name in _PGREP_VAL_LONG:
                    if p + 1 >= len(words):
                        missing_arg = True
                    p += 2
                else:
                    p += 1
                continue
            if not end_opts and is_opt and val.startswith("-") and len(val) > 1:
                consume_next = False
                for k, fl_ch in enumerate(val[1:], start=1):
                    if fl_ch == "f":
                        has_full = True
                    elif fl_ch in ("x", "A", "v"):
                        has_exact = True
                    elif fl_ch in ("h", "V"):
                        has_noop = True
                    elif fl_ch in _PGREP_VAL_SHORT:
                        if k == len(val) - 1:
                            consume_next = True
                        break
                if consume_next and p + 1 >= len(words):
                    missing_arg = True
                p += 2 if consume_next else 1
                continue
            if pat_tok is None:
                pat_tok = (val, exp)
            else:
                extra_pos = True
            p += 1
        if not has_full or has_exact or has_noop or missing_arg or extra_pos or pat_tok is None:
            continue
        pat, pat_exp = pat_tok
        if (
            len(pat) < 2
            or pat_exp
            or pat.startswith("^")
            or _UNESCAPED_DOLLAR_RE.search(pat)
            or _BRACKET_TRICK_RE.search(pat)
        ):
            continue
        if pat in command:
            return pat[:80]
    return None


_LOOP_WHILE_UNTIL_RE = re.compile(r"\b(?:while|until)\b")
_LOOP_ANY_RE = re.compile(r"\b(?:while|until|for)\b")
_WHILE_READ_RE = re.compile(r"(?:while|until)\s+(?:IFS=\S*\s+)?read\b")
_SSH_WORD_RE = re.compile(r"(?<![\w./-])ssh(?![\w-])")
# any of these in the text counts as a bound on a polling loop: a deadline, a timeout, a counter or a for-seq, a break, a PID check
_LOOP_BOUND_RE = re.compile(
    r"\btimeout\b|\bdeadline\b|\bSECONDS\b|\bdate\b|\bbreak\b|\bkill\s+-0\b|\bpgrep\b|\bpidof\b|\(\(|\blet\b|\bexpr\b|\+\+|\+=|"
    r"-(?:lt|le|gt|ge)\b|\bseq\b|\bwait\b|\bmax_?(?:tries|iter|wait|polls?)\b|\bretries\b|\battempts?\b"
)


def unbounded_loop_form(command: str):
    """`unbounded-sleep-loop` or `ssh-no-connect-timeout` when `command` polls without a bound, else None.

    Zero false positive by construction: judged on the text after here-documents, quotes and comments are removed;
    any deadline, timeout, counter, for-seq, break, `wait` or `kill -0` anywhere in the text counts as a bound."""
    win = _strip_heredocs(command[:PARSE_WINDOW])
    clean = _strip_quotes_and_comments(win)

    def _body(rx):
        """Text from the first loop keyword matching `rx` to the last `done`, else to the end."""
        m = rx.search(clean)
        if not m:
            return None
        end = clean.rfind("done")
        return clean[m.start():end] if end > m.start() else clean[m.start():]

    wb = _body(_LOOP_WHILE_UNTIL_RE)
    # a `while read ...` loop is bounded by its input
    if wb and _SLEEP_KW_RE.search(wb) and not _WHILE_READ_RE.match(wb):
        if not _LOOP_BOUND_RE.search(_strip_comments_keep_quotes(win)):
            return "unbounded-sleep-loop"
    lb = _body(_LOOP_ANY_RE)
    if lb and _SSH_WORD_RE.search(lb, 4) and "connecttimeout" not in _strip_comments_keep_quotes(win).lower():
        return "ssh-no-connect-timeout"
    return None


def build_unbounded_deny_text(form: str) -> str:
    if form == "unbounded-sleep-loop":
        what = "a while/until loop that sleeps has no deadline, counter or timeout, so it can spin for the rest of the session."
        fix = ("add a deadline or counter (e.g. `for i in $(seq 1 30); do ...; sleep 5; done`, or `timeout 120 bash -c '...'`), "
               "or use validation_status.py --detach plus its `wait` subcommand, or end the turn and let run_in_background wake you.")
    else:
        what = "ssh inside a loop has no ConnectTimeout, so one dead host blocks every iteration."
        fix = "add `-o BatchMode=yes -o ConnectTimeout=10` to the ssh call, and bound the loop itself."
    head = f"{HOOK}: denied ({form}) \u2014 {_tier()}{what}"
    nxt = "NEXT: " + WAIT + fix
    stop = "STOP: " + NEVER + "adjust the command once or report the blocked work."
    return "\n".join([head, nxt, stop])


def detached_form(command: str):
    """The detach form found in `command` (`nohup`, `setsid`, `disown` or `trailing &`), else None."""
    cmd = command[:PARSE_WINDOW]
    clean = _strip_quotes_and_comments(_strip_heredocs(cmd))
    if _BARE_AMP_RE.search(clean):
        return "a trailing &"
    for seg in _SEGMENT_SPLIT_RE.split(clean):
        words = seg.split()
        while words and _ENV_WORD_RE.match(words[0]):
            words.pop(0)
        if words and words[0] in _DETACH_WORDS:
            return words[0]
    return None


_STDIN_SPLIT_RE = re.compile(r"\|&|&&|\|\||\||[;&(\n{]")
_STDIN_SPLIT_KEEP_RE = re.compile(r"(\|&|&&|\|\||\||[;&(\n{])")
_OUT_REDIR_ONLY_RE = re.compile(r"^\d*>>?\|?$")


def stdin_blocking_form(command: str):
    """`cat` or `read` text when a command word of `command` reads a stdin that never ends in a background shell, else None.

    Not flagged: `cat file`, a heredoc or `<` input redirect on the same command, a command fed by a pipe
    (`cmd | cat`), `read -t/-u`, and `read` anywhere in a text that has a `<` (e.g. `while read x; do ...; done < f`)."""
    clean = _strip_quotes_and_comments(_strip_heredocs(command[:PARSE_WINDOW]))
    clean = re.sub(r"\d*>&\d+", " ", clean)            # fd duplication (`2>&1`) is not a file operand
    clean = re.sub(r"<&", " < ", clean)
    clean = re.sub(r"&>|>&", " > ", clean)
    parts = _STDIN_SPLIT_KEEP_RE.split(clean)          # text, sep, text, sep, ...
    for i in range(0, len(parts), 2):
        seg = parts[i]
        piped = i >= 2 and parts[i - 1] in ("|", "|&")
        words = seg.split()
        while words and (_ENV_WORD_RE.match(words[0]) or words[0] in _CMD_PREFIX_KW):
            words.pop(0)
        if words and words[0] in ("timeout", "env"):    # wrapper: judge the wrapped command
            words.pop(0)
            while words and (words[0].startswith("-") or _ENV_WORD_RE.match(words[0])
                             or re.fullmatch(r"\d+(\.\d+)?[smhd]?", words[0])):
                words.pop(0)
        if not words or piped or words[0] not in ("cat", "read"):
            continue
        args = words[1:]
        if any("<" in a for a in args):
            continue
        if words[0] == "read":
            if "<" in clean or any(a in ("-t", "-u") or a.startswith(("-t", "-u")) for a in args if a.startswith("-")):
                continue
            return "read"
        has_file = False
        k = 0
        while k < len(args):
            a = args[k]
            if _OUT_REDIR_ONLY_RE.match(a):
                k += 2
                continue
            if ">" in a:
                k += 1
                continue
            if not a.startswith("-"):
                has_file = True
            k += 1
        if not has_file:
            return "cat"
    return None


WAIT = "Wait on background work by ending the turn; "
NEVER = "a denied call is never repeated unchanged or routed around: apply its NEXT line once, else report it blocked; "


def _tier() -> str:
    t = tier_prefix("RC3")
    return t + " " if t else ""


def build_deny_text(form: str, debug_agent: bool = False, subagent: bool = False) -> str:
    head = (f"{HOOK}: denied (detached-job) \u2014 {_tier()}the command starts a detached job with {form}, "
            "which gives no completion wake-up.")
    if debug_agent:
        # the debug agent type may not use run_in_background (build_debug_bg_deny_text), so name its allowed forms
        nxt = ("NEXT: " + WAIT + "the debug agent may not start background calls, so run the same command again in the foreground "
               "(the call returns when it ends), or start it with --detach where the tool offers it (validation_status.py run) "
               "and repeat its `wait` subcommand.")
        stop = ("STOP: " + NEVER + "TaskStop is disabled and run_in_background is barred for the debug agent, "
                "so report the blocked work if neither form fits.")
        return "\n".join([head, nxt, stop])
    alt = ("end your turn: the completion notification wakes you (wait limits: see docs/harness/waiting-time-playbook.md)" if subagent
           else "follow a log with the Monitor tool")
    nxt = ("NEXT: " + WAIT + "run the same command again without it and with the Bash tool argument run_in_background set to true "
           f"(its completion notifies you), or {alt}; a long command runs with run_in_background "
           "or --detach plus validation_status.py wait.")
    stop = ("STOP: " + NEVER + "TaskStop is disabled, so a detached job cannot be stopped later, "
            "and if the job must outlive this turn and neither tool fits, report the blocked work.")
    return "\n".join([head, nxt, stop])


def build_pgrep_deny_text(pat: str, debug_agent: bool = False) -> str:
    head = (f"{HOOK}: denied (self-matching-pgrep-loop) \u2014 {_tier()}pgrep -f {pat!r} inside a shell wait loop "
            "matches its own /bin/bash -c command line and hangs.")
    if debug_agent:
        # run_in_background and a self-poll wait loop are both barred for the debug agent (debug.md): a long run is a graph entry
        nxt = ("NEXT: " + WAIT + "bracket-escape the first character for a one-off check (e.g. pgrep -f '[c]argo ...'); run_in_background and "
               "wait loops are barred for the debug agent, so hand a long run to the execution agent (executor or runner: see docs/harness/waiting-time-playbook.md) as a debug-graph entry (WAITING ON EXPERIMENT).")
        stop = ("STOP: " + NEVER + "never poll pgrep -f inside while/until/for + sleep; "
                "adjust the command once or report the blocked work.")
        return "\n".join([head, nxt, stop])
    nxt = ("NEXT: " + WAIT + "track a specific PID ($! with kill -0 \"$PID\"), rely on run_in_background completion wake-up, "
           "or bracket-escape the first character (e.g. pgrep -f '[c]argo ...').")
    stop = ("STOP: " + NEVER + "never poll an unescaped pgrep -f literal inside while/until/for + sleep; "
            "adjust the wait command once or report the blocked work.")
    return "\n".join([head, nxt, stop])


def build_stdin_deny_text(form: str) -> str:
    head = (f"{HOOK}: denied (stdin-blocking-background) \u2014 {_tier()}the background command runs a bare `{form}` that reads stdin, "
            "and the stdin of a background shell never reaches end-of-file, so it waits forever.")
    nxt = ("NEXT: " + WAIT + "redirect stdin (`< /dev/null`), give `cat` a file argument, or feed it with a heredoc, then run the call again "
           "with run_in_background.")
    stop = "STOP: " + NEVER + "adjust the command once or report the blocked work."
    return "\n".join([head, nxt, stop])


def build_debug_bg_deny_text() -> str:
    head = (f"{HOOK}: denied (debug-run-in-background) \u2014 {_tier()}the debug agent type may not start a Bash call with "
            "run_in_background (forbids background debug commands; debug.md forbids it).")
    nxt = ("NEXT: " + WAIT + "run the command in the foreground within the foreground limit (see docs/harness/waiting-time-playbook.md; "
           "a longer foreground call is moved to the background and holds your stop), e.g. split a suite with --file/--hook; or start it with --detach "
           "where the tool offers it and wait with its `wait` subcommand.")
    stop = "STOP: " + NEVER + "do not retry this call with run_in_background; adjust the command once or report the blocked work."
    return "\n".join([head, nxt, stop])


def _is_debug_agent(payload) -> bool:
    """True when the call comes from a subagent of type `debug` (fail-open: any doubt is False)."""
    try:
        import _sidechain
        is_sub, _aid, atype, _tp = _sidechain.resolve_sidechain(payload)
        return bool(is_sub) and atype == "debug"
    except Exception:
        return False


def _is_subagent(payload) -> bool:
    """True when the call comes from any subagent (fail-open: any doubt is False)."""
    try:
        import _sidechain
        return bool(_sidechain.resolve_sidechain(payload)[0])
    except Exception:
        return False


def _background(tool_input) -> bool:
    v = tool_input.get("run_in_background") if isinstance(tool_input, dict) else None
    return v is True or (isinstance(v, str) and v.strip().lower() == "true")


def main() -> None:
    payload = None
    try:
        try:
            _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
            if not _raw.strip():
                sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
            payload = json.loads(_raw)
        except Exception as e:
            hook_error(HOOK, e, None, "open")
        tool_name = payload.get("tool_name") if isinstance(payload, dict) else None
        if tool_name not in ("Bash", "Monitor"):
            sys.exit(0)
        fault_point(HOOK)
        tool_input = payload.get("tool_input") or {}
        command = tool_input.get("command") if isinstance(tool_input, dict) else None
        if not isinstance(command, str):
            sys.exit(0)
        pgrep_pat = self_matching_pgrep_loop(command)
        if pgrep_pat is not None:
            text = build_pgrep_deny_text(pgrep_pat, _is_debug_agent(payload))
            notice = "[WAIT LOOP BLOCKED] Self-matching pgrep -f wait loop refused; track a PID or use [x]pattern."
            out = {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": repeat_form(HOOK, payload, text),
                },
            }
            record_deny(HOOK, "deny", payload, notice)
            print(json.dumps(out, ensure_ascii=False))
            sys.exit(0)
        loop_form = unbounded_loop_form(command)
        if loop_form is not None:
            text = build_unbounded_deny_text(loop_form)
            notice = "[WAIT LOOP BLOCKED] A polling loop without a bound was refused; add a deadline, counter or ConnectTimeout."
            out = {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": repeat_form(HOOK, payload, text),
                },
            }
            record_deny(HOOK, "deny", payload, notice)
            print(json.dumps(out, ensure_ascii=False))
            sys.exit(0)
        if tool_name == "Bash" and _background(tool_input) and _is_debug_agent(payload):
            text = build_debug_bg_deny_text()
            notice = "[BASH BLOCKED] The debug agent may not use run_in_background; run it in the foreground."
            out = {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": repeat_form(HOOK, payload, text),
                },
            }
            record_deny(HOOK, "deny", payload, notice)
            print(json.dumps(out, ensure_ascii=False))
            sys.exit(0)
        if tool_name == "Bash" and _background(tool_input):
            sform = stdin_blocking_form(command)
            if sform is not None:
                text = build_stdin_deny_text(sform)
                notice = "[BASH BLOCKED] A background command that waits on stdin was refused; redirect stdin or give it a file."
                out = {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": repeat_form(HOOK, payload, text),
                    },
                }
                record_deny(HOOK, "deny", payload, notice)
                print(json.dumps(out, ensure_ascii=False))
                sys.exit(0)
        if tool_name != "Bash" or _background(tool_input):
            sys.exit(0)
        form = detached_form(command)
        if form is None:
            sys.exit(0)
        text = build_deny_text(form, _is_debug_agent(payload), _is_subagent(payload))
        notice = "[BASH BLOCKED] A detached background job was refused; use the form named in the denial text."
        out = {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": repeat_form(HOOK, payload, text),
            },
        }
        record_deny(HOOK, "deny", payload, notice)
        print(json.dumps(out, ensure_ascii=False))
        sys.exit(0)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(HOOK, e, payload, "open")


if __name__ == "__main__":
    main()
