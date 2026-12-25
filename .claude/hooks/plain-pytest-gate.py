#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Plain Pytest Gate - PreToolUse Hook for Bash.

Plain pytest of the hook tests in `.claude/hooks/tests` bypasses the per-file runner `run_tests.py`: it loses the
parallel workers, the scrubbed environment, the source snapshot and the manifest check, and a file that needs its own
process can fail or hang. This hook denies a Bash command that runs pytest on those tests, for every agent and main,
and prints the replacement `run_tests.py` command, computed from the denied command, ready to run as printed.

Denied: `pytest`, `py.test`, `python -m pytest` (any interpreter path, env prefixes, `cd x &&` chains, `timeout N`,
`time`, `env`) that names a path under `.claude/hooks/tests`, or names no path while the working directory is the
repo root or inside the hook tests. Allowed: pytest on other trees (`.laiath/scripts/tests`, `laiath/**`,
`workloads/**`) and every command that runs `run_tests.py` (its `--pytest` flag included).

Hook input  (stdin JSON): { "tool_name": "Bash", "cwd": "...", "tool_input": { "command": "..." } }
Hook output: pass = silent exit 0; deny = PreToolUse deny JSON (the NEXT line holds the command to run).

Zero false positive by construction: only the command word of a segment counts (quoted text, here-documents and
arguments never do); a command that cannot be parsed passes. An internal error passes (fail open) with a visible
HOOK-ERROR signal (_hook_errors adoption pattern).
"""
from __future__ import annotations

import ast
import json
import os
import re
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_deny, repeat_form, tier_prefix
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR plain-pytest-gate helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

HOOK = "plain-pytest-gate"
PARSE_WINDOW = 20000
HOOKS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HOOKS_DIR))            # <root>/.claude/hooks/<this file>
TESTS_DIR = os.path.join(ROOT, ".claude", "hooks", "tests")
RUNNER = os.path.join(TESTS_DIR, "run_tests.py")

_HEREDOC_RE = re.compile(r"<<-?[ \t]*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
_ENV_WORD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_PYTHON_RE = re.compile(r"^python[0-9.]*(?:\.exe)?$")
_SEP = frozenset({"&&", "||", ";", "|", "&", "(", ")", "|&", ";;", "\x00"})
# pytest options that take a separate value word
_VALUE_OPTS = frozenset({
    "-k", "-m", "-n", "-p", "-W", "-c", "-o", "-r", "--workers", "--numprocesses", "--timeout", "--rootdir",
    "--maxfail", "--junitxml", "--ignore", "--ignore-glob", "--deselect", "--durations", "--basetemp", "--color",
    "--confcutdir", "--import-mode", "--log-level", "--tb", "--cache-clear-dir", "--override-ini", "--capture",
})
_WRAPPERS = frozenset({"env", "time", "command", "exec", "nice"})


def _strip_heredocs(cmd: str) -> str:
    out, pos = cmd, 0
    while True:
        m = _HEREDOC_RE.search(out, pos)
        if not m:
            return out
        nl = out.find("\n", m.end())
        if nl == -1:
            return out
        end = re.compile(r"\n[ \t]*" + re.escape(m.group(2)) + r"[ \t]*(?:\n|$)").search(out, nl)
        if not end:
            return out[: nl + 1]
        out = out[: nl + 1] + out[end.end():]
        pos = nl + 1


def _tokens(command: str):
    """Shell words with separators as their own tokens, or None when the command cannot be parsed."""
    text = _strip_heredocs(command[:PARSE_WINDOW]).replace("\n", " \x00 ")
    try:
        lex = shlex.shlex(text, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        lex.commenters = "#"
        return list(lex)
    except Exception:
        return None


def _segments(tokens):
    seg = []
    for t in tokens:
        if t in _SEP or (t and set(t) <= set("&|;()")):
            if seg:
                yield seg
            seg = []
        else:
            seg.append(t)
    if seg:
        yield seg


def _manifest_keys():
    """MANIFEST keys of run_tests.py read from its source (no import); None when unreadable."""
    try:
        with open(RUNNER, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "MANIFEST" for t in node.targets) \
                    and isinstance(node.value, ast.Dict):
                return {k.value for k in node.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    except Exception:
        pass
    return None


def _parse_pytest(seg):
    """(interpreter, env words, args) when the segment's command word runs pytest, else None."""
    words = list(seg)
    env = []
    i = 0
    while i < len(words):
        w = words[i]
        if _ENV_WORD_RE.match(w):
            env.append(w)
            i += 1
        elif os.path.basename(w) in _WRAPPERS:
            i += 1
        elif os.path.basename(w) == "timeout":
            i += 1
            while i < len(words) and words[i].startswith("-"):
                i += 1
            i += 1                                           # the duration word
        else:
            break
    if i >= len(words):
        return None
    cmd = words[i]
    base = os.path.basename(cmd)
    if base in ("pytest", "py.test"):
        return "python3", env, words[i + 1:]
    if _PYTHON_RE.match(base):
        rest = words[i + 1:]
        for j, w in enumerate(rest):
            if w == "-m" and j + 1 < len(rest):
                if rest[j + 1] == "pytest":
                    return (cmd if "/" in cmd else "python3"), env, rest[j + 2:]
                return None
            if w.startswith("-m") and w[2:] == "pytest":
                return (cmd if "/" in cmd else "python3"), env, rest[j + 1:]
            if not w.startswith("-"):
                return None                                  # a script word: not `python -m pytest`
        return None
    return None


def _classify(args):
    """Split pytest args into (paths, flags, k_expr, workers, timeout, dropped). A flag is (word, value-or-None)."""
    paths, dropped = [], []
    k_expr = workers = timeout = None
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--":
            paths.extend(args[i + 1:])
            break
        if a.startswith("-") and len(a) > 1:
            name, eq, val = a.partition("=") if a.startswith("--") else (a, "", "")
            nxt = None
            if not a.startswith("--") and len(a) > 2 and a[:2] in _VALUE_OPTS:
                name, val = a[:2], a[2:]                       # -n4, -kexpr, -pno:cacheprovider
            elif name in _VALUE_OPTS and not eq:
                if i + 1 < len(args):
                    val = args[i + 1]
                    i += 1
                else:
                    val = ""
            shown = " ".join(x for x in (name, val) if x)
            if name == "-k":
                k_expr = val
            elif name in ("-n", "--workers", "--numprocesses"):
                if val.isdigit():
                    workers = val
                else:
                    dropped.append(shown)
            elif name == "--timeout":
                if val.isdigit():
                    timeout = val
                else:
                    dropped.append(shown)
            else:
                dropped.append(shown)
            i += 1
            continue
        paths.append(a)
        i += 1
    return paths, k_expr, workers, timeout, dropped


def _under(abs_path, base):
    try:
        return os.path.commonpath([abs_path, base]) == base
    except ValueError:
        return False


def _in_repo(abs_path):
    return _under(abs_path, ROOT)


def _gather(command, payload_cwd):
    """The pytest runs of `command` aimed at the hook tests: a list of run dicts, [] when none."""
    toks = _tokens(command)
    if toks is None:
        return []
    cwd = os.path.abspath(payload_cwd) if payload_cwd else ROOT
    cd_words = []
    runs = []
    for seg in _segments(toks):
        if seg[0] == "cd" and len(seg) == 2:
            cd_words.append(seg[1])
            cwd = os.path.normpath(os.path.join(cwd, os.path.expanduser(seg[1])))
            continue
        parsed = _parse_pytest(seg)
        if parsed is None:
            continue
        interp, env, args = parsed
        paths, k_expr, workers, timeout, dropped = _classify(args)
        hook_paths, other_paths = [], []
        for p in paths:
            file_part = p.split("::", 1)[0]
            absp = os.path.normpath(os.path.join(cwd, file_part))
            if _under(absp, TESTS_DIR):
                hook_paths.append((p, absp))
            else:
                other_paths.append(p)
        if not hook_paths:
            if paths:
                continue                                       # pytest on other trees only: allowed
            if not (cwd == ROOT or _under(cwd, TESTS_DIR)):
                continue                                       # no path, cwd outside the hook tests: allowed
            hook_paths = [(".", cwd)]
        runs.append({"interp": interp, "env": env, "args": args, "cwd": cwd, "cd": list(cd_words),
                     "hook_paths": hook_paths, "other": other_paths, "k": k_expr, "workers": workers,
                     "timeout": timeout, "dropped": dropped, "paths": paths})
    return runs


def _q(words):
    return " ".join(shlex.quote(w) for w in words)


def _replacement(run, keys):
    """(command lines, notes) for one denied pytest run."""
    cwd = run["cwd"]
    script = os.path.relpath(RUNNER, cwd)
    # every leading `cd <dir> &&` and env word stays in front of the printed command
    prefix = [_q(["cd", d]) + " &&" for d in run["cd"]] + list(run["env"])
    head = prefix + [shlex.quote(run["interp"]), shlex.quote(script)]
    notes, files = [], []                                      # files: (key, [nodes])
    whole_dir = False
    for orig, absp in run["hook_paths"]:
        rel = os.path.relpath(absp, TESTS_DIR)
        node = orig.split("::", 1)[1] if "::" in orig else None
        if rel == "." or rel.startswith(".."):                  # the tests directory itself, or the repo root
            whole_dir = True
            continue
        known = True
        if keys is not None:
            known = rel in keys or any(k.startswith(rel.rstrip("/") + "/") for k in keys)
        if not known:
            notes.append(f"{rel} is not in the run_tests.py MANIFEST; list what it would select with "
                         + " ".join(head + ["--list", "--file", shlex.quote(rel)]))
        for f in files:
            if f[0] == rel:
                f[1].append(node)
                break
        else:
            files.append((rel, [node]))
    if run["dropped"]:
        notes.append("dropped, run_tests.py has no equivalent: " + ", ".join(run["dropped"]))
    extra = []
    if run["workers"]:
        extra += ["-j", run["workers"]]
    if run["timeout"]:
        extra += ["--timeout", run["timeout"]]
    cmds = []
    nodes_any = any(n for _f, ns in files for n in ns)
    if whole_dir and not files:
        if run["k"]:
            notes.append("--k needs exactly one --file, so the whole directory runs without it; name one test file to use --k")
        cmds.append(" ".join(head + [shlex.quote(x) for x in extra]))
    else:
        if whole_dir:
            notes.append("the whole-directory path also selected every file; the single run covers it")
            cmds.append(" ".join(head + [shlex.quote(x) for x in extra]))
        elif (nodes_any or run["k"]) and len(files) > 1:
            for rel, ns in files:
                cmds.append(" ".join(head + _file_args(rel, ns, run["k"]) + [shlex.quote(x) for x in extra]))
        else:
            fa = []
            for rel, ns in files:
                fa += _file_args(rel, ns, run["k"])
            cmds.append(" ".join(head + fa + [shlex.quote(x) for x in extra]))
    if run["other"]:
        orig = [w for w in run["args"] if w not in [p for p, _a in run["hook_paths"]]]
        other_head = prefix + ([run["interp"], "-m", "pytest"] if run["interp"] else ["pytest"])
        cmds.append(" ".join(other_head[:len(prefix)] + [shlex.quote(w) for w in other_head[len(prefix):]]
                             + [shlex.quote(w) for w in orig]))
        notes.append("the last command keeps the non-hook paths on plain pytest")
    return cmds, notes


def _file_args(rel, nodes, k_expr):
    out = ["--file", shlex.quote(rel)]
    for n in nodes:
        if not n:
            continue
        parts = n.split("::")
        if len(parts) == 1:
            out += ["--k", shlex.quote(parts[0])]
        else:
            out += ["--test", shlex.quote("::".join(parts[-2:]))]
    if k_expr:
        out += ["--k", shlex.quote(k_expr)]
    return out


NEVER = "a denied call is never repeated unchanged or routed around: apply its NEXT line once, else report it blocked; "


def build_deny_text(cmds, notes) -> str:
    t = tier_prefix("RC15")
    head = (f"{HOOK}: denied (plain-pytest) — {t + ' ' if t else ''}plain pytest of the hook tests bypasses the per-file "
            "runner run_tests.py (parallel workers, scrubbed environment, source snapshot, manifest check).")
    if len(cmds) == 1:
        nxt = "NEXT: run the replacement as printed, it keeps your selection: " + cmds[0]
    else:
        nxt = "NEXT: run each replacement as printed, one per line: " + " ; ".join(cmds)
    if notes:
        nxt += " | NOTE: " + "; ".join(notes) + "."
    stop = ("STOP: " + NEVER + "pytest on the hook tests is not allowed in any form; "
            "`python3 .claude/hooks/tests/run_tests.py --help` lists the other selectors.")
    return "\n".join([head, nxt, stop])


def main() -> None:
    payload = None
    try:
        try:
            _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
            if not _raw.strip():
                sys.exit(0)
            payload = json.loads(_raw)
        except Exception as e:
            hook_error(HOOK, e, None, "open")
        if not isinstance(payload, dict) or payload.get("tool_name") != "Bash":
            sys.exit(0)
        fault_point(HOOK)
        tool_input = payload.get("tool_input") or {}
        command = tool_input.get("command") if isinstance(tool_input, dict) else None
        if not isinstance(command, str) or "pytest" not in command and "py.test" not in command:
            sys.exit(0)
        cwd = payload.get("cwd")
        runs = _gather(command, cwd if isinstance(cwd, str) else None)
        if not runs:
            sys.exit(0)
        keys = _manifest_keys()
        cmds, notes = [], []
        for run in runs:
            c, n = _replacement(run, keys)
            cmds += c
            notes += n
        text = build_deny_text(cmds, notes)
        out = {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": repeat_form(HOOK, payload, text),
            },
        }
        record_deny(HOOK, "deny", payload, "[BASH BLOCKED] Plain pytest of the hook tests refused; run the replacement command named in the denial text.")
        print(json.dumps(out, ensure_ascii=False))
        sys.exit(0)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(HOOK, e, payload, "open")


if __name__ == "__main__":
    main()
