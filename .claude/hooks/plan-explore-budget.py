#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse (Bash|Read|Grep|Glob): bound level-1 `plan` exploration.

Denies read-only calls by a `plan` subagent after LIMIT of them while the current
task has neither plan.md nor plan-lite.md (PLAN-MODE: lite). Fails open on any error (visibly + recorded via _hook_errors).

A Bash call that explores nothing is neither counted nor denied: it matches EXEMPT_BASH_RE
(built-in bookkeeping scripts) or a pattern of a drop-in file
`<project>/.claude/hooks/budget-exempt.d/*.json` (`{"bash_regex": ["<regex>", ...]}`; each regex
is matched with re.fullmatch against the whole stripped command; an invalid file or pattern is
ignored and recorded as a hook-error note). A prior-art command is never exempt.

Over the budget on a GGUF task whose gguf-analysis.md is still owed, the deny text names that
file (analysis mode: write it and return) instead of plan.md.
"""
import glob
import json
import os
import re
import sys

NAME = "plan-explore-budget"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_deny, record_hook_error, repeat_form, system_cap, tier_prefix, lead_line
    from _agent_types import is_plan_type
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

LIMIT = 45
RC15_SENT = "A denied call is never repeated unchanged or routed around: apply its NEXT line once, else report it blocked"
RC29_RUN = "batch reads, never re-read a range, then write the plan"
DENY = (
    "plan-explore-budget: denied (plan-budget) \u2014 [PLAN BUDGET] 45 read-only calls before plan.md exists; level 1 locates, "
    "it does not map files.\n"
    "NEXT: write <task>/plan.md now (plan-lite.md under plan-lite or PLAN-MODE: lite): %s; "
    "put per-file facts in level-2 research via each brief's `## Facts (level 2)` section.\n"
    "STOP: %s; reads resume automatically once plan.md or plan-lite.md exists."
) % (RC29_RUN, RC15_SENT)
ANALYSIS_DENY = (
    "plan-explore-budget: denied (plan-budget-gguf) \u2014 [PLAN BUDGET] 45 read-only calls in GGUF-analysis mode.\n"
    "NEXT: write <task>/gguf-analysis.md now with what you have (omit a heading you cannot cover): %s, "
    "do not write plan.md, then return.\n"
    "STOP: %s; this deny is final, report what you have."
) % (RC29_RUN, RC15_SENT)
PRIOR_ART = (
    "plan-explore-budget: denied (plan-prior-art) \u2014 [PLAN PRIOR-ART] existing PRs/branches for the issue are not plan inputs "
    "(gh pr/search/api pulls, git fetch, git branch/log/show on other refs).\n"
    "NEXT: design the plan from prd.md and the base code only: %s; read the base tree or run `git show HEAD:<path>`, drop this command.\n"
    "STOP: %s; do not reach the same data by another route, report it if the plan needs it."
) % (RC29_RUN, RC15_SENT)
_LINE1_RE = re.compile(r"^(\S+): (\w+) \((\S+)\) \u2014 (.*)$")


def _tiered(text: str) -> str:
    """`text` with the RC29 rule card line first on line 1 (the value to a DETAIL line when line 1 would pass 400 B); unchanged when no line 1 shape or no card line."""
    first, sep, rest = text.partition("\n")
    m = _LINE1_RE.match(first)
    tier = tier_prefix("RC29") if m else ""
    if not tier:
        return text
    line1, over = lead_line(m.group(1), m.group(2), m.group(3), tier, m.group(4))
    return line1 + sep + rest + (f"\nDETAIL: {over}" if over else "")


PRIOR_ART_RE = re.compile(
    r"\bgh\s+(pr|search)\b|\bgh\s+api\b[^|;&]*\bpulls\b|"
    r"\bgit\s+(branch|log|show)\b[^|;&]*(\s--all\b|\s-a\b|\s-r\b|\s--remotes\b|origin/(?!main\b))|"
    r"\bgit\s+fetch\b"
)
_HEREDOC = re.compile(r"(?<!<)<<(?!<)-?[ \t]*(['\"]?)(\w+)\1[^\n]*\n(.*?)\n\s*\2[ \t]*(?=\n|$)", re.S)
_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SHELL_CMDS = frozenset({"sh", "bash", "zsh", "dash"})
_NO_QUOTE_STRIP_CMDS = _SHELL_CMDS | frozenset({"eval", "git", "gh", "env", "command", "exec"})
_ENV_ARG_FLAGS = frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string", "-P", "-a", "--argv0"})
_EXEC_ARG_FLAGS = frozenset({"-a"})
# A Bash call that reads nothing from the repo: a bookkeeping script of this repo with a
# named subcommand, an optional leading `cd X;`, an optional `2>&1` and an optional
# `| head -N` / `| head -n N` or `| tail -N` / `| tail -n N`. Quoted strings may hold `;` or `()`,
# while unquoted shell metacharacters, `$(...)` and backticks stay non-exempt.
_EXEMPT_ARG_TOKEN = r"""(?:[^\s|;&<>`$()\\"']|'[^'\r\n]*'|"(?:\\.|[^"\\`$\r\n])*")+"""
EXEMPT_BASH_RE = re.compile(
    r"(?:cd\s+[^\s;&|<>`$()\\\"']+\s*(?:;|&&)\s*)?"
    r"python3?\s+(?:-I\s+)?(?:\./)?(?:"
    # I-11: decide.py record|list|status writes or reads one decision-ledger row and explores nothing; the S5 and stop deny texts
    # tell the agent to run it, so it must stay callable after the budget is spent
    r"\.laiath/scripts/(?:gap_record\.py\s+(?:add|hook|scan-denies|check|close|block|plan|fold|--help)"
    r"|subtasks\.py\s+(?:add|set|edit|summary|show|progress|--help)"
    r"|decide\.py\s+(?:record|list|status)"
    r"|validation_status\.py\s+(?:lint|redteam))"
    r"|\.claude/hooks/implement-dispatch-gate\.py\s+--check-briefs"
    r")(?![\w-])(?:\s+" + _EXEMPT_ARG_TOKEN + r")*"
    r"(?:\s+2>&1)?(?:\s*\|\s*(?:head|tail)\s+(?:-n\s*\d+|-\d+))?"
)
_GGUF_PROMPT_RE = re.compile(r"(?m)^\s*GGUF-ANALYSIS\s*:")


def _scan_leading_tokens(seg: str) -> list:
    """Read leading shell words from `seg` as (raw_token, unquoted_token) pairs."""
    tokens = []
    i, n = 0, len(seg)
    while i < n:
        while i < n and seg[i].isspace():
            i += 1
        if i >= n:
            break
        raw_start = i
        buf = []
        while i < n and not seg[i].isspace():
            ch = seg[i]
            if ch == "\\":
                if i + 1 < n:
                    buf.append(seg[i + 1])
                    i += 2
                else:
                    i += 1
            elif ch == "'":
                i += 1
                while i < n and seg[i] != "'":
                    buf.append(seg[i])
                    i += 1
                if i < n:
                    i += 1
            elif ch == '"':
                i += 1
                while i < n and seg[i] != '"':
                    if seg[i] == "\\" and i + 1 < n:
                        buf.append(seg[i + 1])
                        i += 2
                    else:
                        buf.append(seg[i])
                        i += 1
                if i < n:
                    i += 1
            else:
                buf.append(ch)
                i += 1
        tokens.append((seg[raw_start:i], "".join(buf)))
        if len(tokens) >= 32:
            break
    return tokens


def _leading_command(seg: str) -> str:
    """Normalize leading VAR=val assignments, env/command/exec wrappers, and executable basename."""
    tokens = _scan_leading_tokens(seg)
    idx, n = 0, len(tokens)
    wrapper_fallback = ""
    while idx < n:
        raw, tok = tokens[idx]
        if _ASSIGN_RE.match(raw):
            idx += 1
            continue
        if raw == "{":
            idx += 1
            continue
        base = os.path.basename(tok)
        if base == "env":
            wrapper_fallback = "env"
            idx += 1
            while idx < n:
                _, f = tokens[idx]
                if f in _ENV_ARG_FLAGS:
                    idx += 2
                elif f.startswith("-") and f != "-":
                    idx += 1
                else:
                    break
            continue
        if base == "command":
            wrapper_fallback = "command"
            idx += 1
            while idx < n and tokens[idx][1].startswith("-") and tokens[idx][1] != "-":
                idx += 1
            continue
        if base == "exec":
            wrapper_fallback = "exec"
            idx += 1
            while idx < n:
                _, f = tokens[idx]
                if f in _EXEC_ARG_FLAGS:
                    idx += 2
                elif f.startswith("-") and f != "-":
                    idx += 1
                else:
                    break
            continue
        return base
    return wrapper_fallback


def _active_segment_prefix(prefix: str) -> str:
    """Return the segment owning the end of `prefix`, respecting quotes and nested $(...)."""
    seg_start = 0
    quote = ""
    quote_seg_start = 0
    stack = []
    i, n = 0, len(prefix)
    while i < n:
        ch = prefix[i]
        if quote == "'":
            if ch == "'":
                quote = ""
            i += 1
        elif quote == '"':
            if ch == "\\" and i + 1 < n:
                i += 2
            elif ch == '"':
                quote = ""
                i += 1
            elif ch == "$" and i + 1 < n and prefix[i + 1] == "(":
                stack.append(('"', quote_seg_start))
                quote = ""
                i += 2
                seg_start = i
            else:
                i += 1
        else:
            if ch == "\\" and i + 1 < n:
                i += 2
            elif ch in ("'", '"'):
                quote = ch
                quote_seg_start = seg_start
                i += 1
            elif ch == "$" and i + 1 < n and prefix[i + 1] == "(":
                stack.append(("", seg_start))
                i += 2
                seg_start = i
            elif ch == "(" :
                stack.append(("", seg_start))
                i += 1
                seg_start = i
            elif ch == ")" and stack:
                prev_q, prev_seg = stack.pop()
                quote = prev_q
                if prev_q:
                    quote_seg_start = prev_seg
                i += 1
                if not quote:
                    seg_start = i
            elif ch in ";\n|&`":
                if ch in "|&" and i + 1 < n and prefix[i + 1] == ch:
                    i += 2
                else:
                    i += 1
                seg_start = i
            else:
                i += 1
    return prefix[quote_seg_start if quote else seg_start:]


def _unquoted_pipe_segments(line: str) -> list:
    """Split `line` on unquoted `|` characters."""
    segs = []
    start = 0
    quote = ""
    i, n = 0, len(line)
    while i < n:
        ch = line[i]
        if quote == "'":
            if ch == "'":
                quote = ""
            i += 1
        elif quote == '"':
            if ch == "\\" and i + 1 < n:
                i += 2
            elif ch == '"':
                quote = ""
            i += 1
        else:
            if ch == "\\" and i + 1 < n:
                i += 2
            elif ch in ("'", '"'):
                quote = ch
                i += 1
            elif ch == "|":
                segs.append(line[start:i])
                if i + 1 < n and line[i + 1] == "|":
                    i += 2
                else:
                    i += 1
                start = i
            else:
                i += 1
    segs.append(line[start:])
    return segs


def _strip_non_shell_heredocs(cmd: str) -> str:
    """Drop heredoc bodies owned by non-shell commands while keeping operator lines."""
    parts = []
    last = 0
    for m in _HEREDOC.finditer(cmd):
        out_so_far = "".join(parts) + cmd[last:m.start()]
        owner_cmd = _leading_command(_active_segment_prefix(out_so_far))
        header = cmd[m.start():m.start(3)].split("\n")[0]
        pipes_to_shell = any(
            _leading_command(seg) in _SHELL_CMDS
            for seg in _unquoted_pipe_segments(header)[1:]
        )
        parts.append(cmd[last:m.start()])
        if owner_cmd in _SHELL_CMDS or pipes_to_shell:
            parts.append(m.group(0))
        else:
            parts.append(header)
        last = m.end()
    parts.append(cmd[last:])
    return "".join(parts)


def _find_backtick_end(s: str, start: int) -> int:
    """Return index right after closing backtick, or -1 if unclosed."""
    i, n = start, len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n:
            i += 2
        elif ch == "`":
            return i + 1
        else:
            i += 1
    return -1


def _find_cmd_subst_end(s: str, start: int) -> int:
    """Starting after `$(`, return index right after matching `)`, or -1 if unclosed."""
    depth = 1
    quote = ""
    i, n = start, len(s)
    while i < n:
        ch = s[i]
        if quote == "'":
            if ch == "'":
                quote = ""
            i += 1
        elif quote == '"':
            if ch == "\\" and i + 1 < n:
                i += 2
            elif ch == '"':
                quote = ""
                i += 1
            elif ch == "$" and i + 1 < n and s[i + 1] == "(":
                end = _find_cmd_subst_end(s, i + 2)
                if end < 0:
                    return -1
                i = end
            elif ch == "`":
                end = _find_backtick_end(s, i + 1)
                if end < 0:
                    return -1
                i = end
            else:
                i += 1
        else:
            if ch == "\\" and i + 1 < n:
                i += 2
            elif ch in ("'", '"'):
                quote = ch
                i += 1
            elif ch == "`":
                end = _find_backtick_end(s, i + 1)
                if end < 0:
                    return -1
                i = end
            elif ch == "(":
                depth += 1
                i += 1
            elif ch == ")":
                depth -= 1
                i += 1
                if depth == 0:
                    return i
            else:
                i += 1
    return -1


def _strip_segment_quotes(seg: str) -> str:
    """Strip single/double-quoted bodies in `seg`, preserving command substitutions inside double quotes."""
    out = []
    i, n = 0, len(seg)
    while i < n:
        ch = seg[i]
        if ch == "\\":
            if i + 1 < n:
                out.append(seg[i:i + 2])
                i += 2
            else:
                out.append(ch)
                i += 1
        elif ch == "'":
            end = seg.find("'", i + 1)
            if end < 0:
                out.append(seg[i:])
                break
            out.append("''")
            i = end + 1
        elif ch == '"':
            j = i + 1
            subst_parts = []
            closed = False
            while j < n:
                dc = seg[j]
                if dc == "\\" and j + 1 < n:
                    j += 2
                elif dc == '"':
                    closed = True
                    break
                elif dc == "$" and j + 1 < n and seg[j + 1] == "(":
                    end = _find_cmd_subst_end(seg, j + 2)
                    if end < 0:
                        break
                    subst_parts.append("$(" + _command_for_prior_art(seg[j + 2:end - 1]) + ")")
                    j = end
                elif dc == "`":
                    end = _find_backtick_end(seg, j + 1)
                    if end < 0:
                        break
                    subst_parts.append("`" + _command_for_prior_art(seg[j + 1:end - 1]) + "`")
                    j = end
                else:
                    j += 1
            if not closed:
                out.append(seg[i:])
                break
            out.append('"' + " ".join(subst_parts) + '"')
            i = j + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _command_for_prior_art(cmd: str) -> str:
    """Normalize command segments ahead of PRIOR_ART_RE without masking shell/git/gh/eval."""
    if not cmd:
        return ""
    text = _strip_non_shell_heredocs(cmd)
    out = []
    seg_start = 0
    i, n = 0, len(text)

    def _emit_segment(end_idx: int) -> None:
        seg = text[seg_start:end_idx]
        if _leading_command(seg) not in _NO_QUOTE_STRIP_CMDS:
            out.append(_strip_segment_quotes(seg))
        else:
            out.append(seg)

    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2 if i + 1 < n else 1
        elif ch == "'":
            end = text.find("'", i + 1)
            if end < 0:
                i = n
                break
            i = end + 1
        elif ch == '"':
            j = i + 1
            closed = False
            while j < n:
                dc = text[j]
                if dc == "\\" and j + 1 < n:
                    j += 2
                elif dc == '"':
                    closed = True
                    j += 1
                    break
                elif dc == "$" and j + 1 < n and text[j + 1] == "(":
                    end = _find_cmd_subst_end(text, j + 2)
                    if end < 0:
                        break
                    j = end
                elif dc == "`":
                    end = _find_backtick_end(text, j + 1)
                    if end < 0:
                        break
                    j = end
                else:
                    j += 1
            if not closed:
                i = n
                break
            i = j
        elif ch == "$" and i + 1 < n and text[i + 1] == "(":
            _emit_segment(i)
            out.append("$(")
            i += 2
            seg_start = i
        elif ch in ";\n|&()`":
            _emit_segment(i)
            if ch in "|&" and i + 1 < n and text[i + 1] == ch:
                sep_end = i + 2
            else:
                sep_end = i + 1
            out.append(text[i:sep_end])
            i = sep_end
            seg_start = sep_end
        else:
            i += 1
    _emit_segment(n)
    return "".join(out)


def _is_gguf_analysis_spawn(payload: dict) -> bool:
    """True when the plan subagent's initial user prompt carries a `GGUF-ANALYSIS:` directive."""
    tp = payload.get("agent_transcript_path")
    if not isinstance(tp, str) or not tp:
        return False
    try:
        import _safe_io
        raw, _ = _safe_io.read_head(tp, 65536)
        for line in raw.decode("utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict) or rec.get("type") != "user":
                continue
            msg = rec.get("message")
            content = msg.get("content") if isinstance(msg, dict) else rec.get("content")
            if isinstance(content, str):
                return bool(_GGUF_PROMPT_RE.search(content))
            if isinstance(content, list):
                txt = "\n".join(
                    str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text"
                )
                return bool(_GGUF_PROMPT_RE.search(txt))
            return False
    except Exception:
        return False
    return False


def _dropin_patterns(root: str) -> list:
    """Compiled `bash_regex` patterns of every budget-exempt.d/*.json; a bad file or pattern is skipped."""
    out = []
    for f in sorted(glob.glob(os.path.join(root, ".claude", "hooks", "budget-exempt.d", "*.json"))):
        try:
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
            pats = data["bash_regex"]
            if not isinstance(pats, list):
                raise ValueError("bash_regex must be a list")
        except Exception as e:
            record_hook_error(NAME, e, None, "note")
            continue
        for pat in pats:
            try:
                out.append(re.compile(pat))
            except Exception as e:
                record_hook_error(NAME, e, None, "note")
    return out


def _exempt_bash(root: str, command: str) -> bool:
    cmd = command.strip()
    if EXEMPT_BASH_RE.fullmatch(cmd):
        return True
    return any(r.fullmatch(cmd) for r in _dropin_patterns(root))


def main() -> None:
    p = None
    try:
        fault_point(NAME)
        try:
            _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
            if not _raw.strip():
                sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
            p = json.loads(_raw)
        except Exception as e:
            hook_error(NAME, e, None, "open")
        if not isinstance(p, dict) or not is_plan_type(p.get("agent_type")):
            return
        if p.get("tool_name") == "Bash" and PRIOR_ART_RE.search(
                _command_for_prior_art(str((p.get("tool_input") or {}).get("command", "")))):
            record_deny(NAME, "deny", p, PRIOR_ART)
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": repeat_form(NAME, p, PRIOR_ART),
            }}))
            return
        aid = p.get("agent_id")
        if not aid:
            return
        root = os.path.abspath(os.environ.get("CLAUDE_PROJECT_DIR") or p.get("cwd") or os.getcwd())
        os.chdir(root)
        if p.get("tool_name") == "Bash" and _exempt_bash(root, str((p.get("tool_input") or {}).get("command", ""))):
            return
        sys.path.insert(0, os.path.join(root, ".laiath", "scripts"))
        from pathlib import Path
        import os as _os, sys as _sys
        _d = _os.path.dirname(_os.path.abspath(__file__))
        if _d not in _sys.path:
            _sys.path.insert(0, _d)
        import _task_pointer as _tp
        task = _tp.current_task_path(root, p)
        if task is None or (Path(task) / "plan.md").exists() or (Path(task) / "plan-lite.md").exists():
            return
        gguf_spawn = _is_gguf_analysis_spawn(p)
        if gguf_spawn and (Path(task) / "gguf-analysis.md").exists():
            try:
                import scope_validate
                if not scope_validate.gguf_analysis_findings(task):
                    return
            except Exception as e:
                record_hook_error(NAME, e, p, "note")
        # Per-session counter dir: `_tmp_layout.session_dir` (hook-side twin of `laiath_tmp.session_dir`; the hook snapshot
        # carries too few `.laiath/scripts` files to import `laiath_tmp`). Outside `run/`, so the run sweep never resets a live
        # budget, and per session, so two sessions never share one counter.
        import _tmp_layout
        d = os.path.join(str(_tmp_layout.session_dir(root, p)), "plan-explore")
        os.makedirs(d, exist_ok=True)
        f = os.path.join(d, "".join(c for c in str(aid) if c.isalnum() or c in "-_") + ".json")
        n = 0
        try:
            with open(f, encoding="utf-8") as fh:
                n = int(json.load(fh).get("count", 0))
        except Exception:
            pass
        n += 1
        tmp = f"{f}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"count": n}, fh)
        os.replace(tmp, f)
        if n <= LIMIT:
            return
        reason = ANALYSIS_DENY if gguf_spawn else DENY
        if not gguf_spawn:
            try:
                import scope_validate
                if scope_validate.gguf_stage_required(task) and scope_validate.gguf_analysis_findings(task):
                    reason = ANALYSIS_DENY
            except Exception as e:
                record_hook_error(NAME, e, p, "note")
        record_deny(NAME, "deny", p, reason)
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": repeat_form(NAME, p, _tiered(reason)),
        }}))
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, p, "open")


if __name__ == "__main__":
    main()
