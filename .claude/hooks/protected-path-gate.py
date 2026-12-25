#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse hook: protected-path gate (harness round 6, plan 2.3 item 6 / 2.4 / 2.6).

Rule B (deny, all modes/agents) -- the ONLY deny rules:
  - Bash `validation_status.py integrity ... --accept` unless agent_type == "check".
  - Any write to testset-integrity.jsonl, hook-errors.jsonl, .hook-errors.jsonl or gate-denies.jsonl
    (Write/Edit/MultiEdit, or Bash). Bash is judged by the same explicit-write-form analysis as the option-pipeline state
    below, with a record name as the protected operand: a command is denied only when one simple command in it is an output
    redirect, `tee`, `sed -i`, `cp` / `install` / `rsync` / `ln` with a record as destination, `mv` / `rm` of a record,
    `truncate`, `touch`, `mkdir` or `dd of=` whose operand names a record. A read, an interpreter (`python -c`), a copy that
    has the record as its source and text that only mentions the record are allowed.
    Only the tool / the hook-error helper appends.
  - Deny log: every deny first appends one row (ts, hook, event, tool, agent_type, session_id, decision "deny", rule, token, reason) to
    `.laiath/telemetry/gate-denies.jsonl` (env `LAIATH_GATE_DENY_LOG` overrides the path; the log stops growing at 16 MiB). The row is
    best-effort, uses the standard library only and never lifts a deny. The deny text names the matching token (the operand word of the
    write form, or the target path) in backticks; `rule` is append_only_record, option_pipeline_state or integrity_accept.
  - Scratch location (rule `scratch_location`, Bash only, every agent type; `plan`/`scope` on a model-enable task are exempt as in
    plan-write-gate.py SCRATCH_ROOTS): the same explicit-write-form analysis with `/tmp`, `/var/tmp`, `/dev/shm` (and `c:/tmp`) as the protected
    root. Denied: an output redirect, `tee`, `touch`, `mkdir`, `truncate` (any operand), `cp` / `mv` / `install` / `rsync` / `ln` (destination
    only, the scratch root itself included: `cp -r a /tmp/`), `sed -i`, `dd of=` under it; a literal destination option of `git clone|init`
    (also `git -C DIR clone|init`), `curl -o`, `wget -O` / `-P`, `tar -x -C`, `cargo --target-dir`, `CARGO_TARGET_DIR=`, `pytest --basetemp`;
    `mktemp` with no `-p` / `--tmpdir` (the default temp location, unless `TMPDIR` is under `.laiath/tmp`) or
    with a path under it; `TMPDIR=` set to a literal outside `.laiath/tmp` (or `.cache/laiath-*`). Allowed: reads of /tmp, `rm` / `rmdir` of
    /tmp paths (the rule orders agents to remove what they create), text that mentions it, `mktemp -u` / `--help` / `--version`,
    `command -v mktemp`, a word that starts with an expansion, a single-quoted remote command (`ssh box '...'`). Not judged (documented
    limits): a path held in a variable or `$TMPDIR/x`, interpreter bodies, `eval` of a variable, `xargs` / `find -exec` operands.
    Not part of `_closed_scope`: an error fails open.
  - Any write to the option-pipeline hook-owned state (`.option-pipeline/gate/`, `.option-pipeline/events.jsonl`,
    `.option-pipeline/ledger.jsonl`; design docs/harness/option-pipeline-v2.md 7.7). Write/Edit/MultiEdit/NotebookEdit:
    those three names. Bash (K44, narrowed): allow by default. A command is denied only when one simple command in it is an
    explicit write form whose operand literally names owned state: an output redirect (`>`, `>>`, `2>`), `tee`, `sed -i`,
    `cp` / `mv` / `install` / `rsync` / `ln` with an owned destination, `rm` / `mv` of an owned path, `truncate`, `touch`,
    `mkdir`, `dd of=`, `find ... -delete` or `-exec rm` started in a directory that holds it, or `git clean -x`. The operand
    is resolved against the tracked working directory (payload `cwd`, `cd`, `pushd`; `..` and `.` applied; quotes, `$'..'`,
    brace, `~` and `$VAR` normalised by the scanner; Windows `\\` read as `/`), and a glob operand counts when it can stand
    for an owned name. The removal of an ancestor of the owned tree (`rm -rf .laiath`, the project directory or a directory
    above it) is denied too. Text that only mentions owned state is allowed: reads (`cat`, `grep`, `ls`, `jq`, `find`
    without a delete, interpreters and the audit script), joined commands, `cd` into owned directories, writes under
    `.option-pipeline/records/` and writes elsewhere whose text names owned state as data (`grep x events.jsonl > hits.txt`,
    `git commit -m '... rm events.jsonl ...'`, a heredoc body). Command substitutions, `sh -c` text, `eval` text and a script
    fed to a shell on standard input are judged as commands at the place they occur. Interpreter code (`python -c`, a python
    heredoc), `xargs`, `sudo` and `find -exec sh` are not parsed. Cost: ONE global work budget `_tick` is charged by every
    loop and recursion of the analysis (scanner, segment loop, shell-text recursion, glob matcher, working-directory
    copies; a static test walks the AST and fails for an uncharged loop) together with a monotonic deadline (DEADLINE_S from
    hook start) checked at the same point. A command longer than OPT_BASH_MAX, and one that exhausts the budget or the
    deadline, is judged by a bounded literal scan (`_literal_scan`: the same linear scanner under its own budget; it reads
    no glob, no `cd` and no `git clean`, so only an explicit write form whose operand literally names owned state, or the
    removal of a literal `.laiath`, is denied); a command that only names the state stays allowed, and so does one that
    also exhausts the literal budget (when the gate cannot decide, it allows). Residual (a guard rail, not a
    boundary): a program that builds the path at run time, a script file written first and run later, a symlink, an
    interpreter write.
Rule A (warn only, fails open): Write/Edit/MultiEdit/NotebookEdit on .claude/,
  .laiath/scripts/, .harness/ or any Cargo.toml/Cargo.lock -> allow, silent (a hook.note log line only).
No Bash write heuristic for rule A (the content-based diff flag records Bash writes).

Closed-scope rule (plan 2.6, contract C-SCOPE, no-lockout invariant): on an INTERNAL error this gate
denies only a call that the literal predicate `_closed_scope` positively identifies AND that is not
`_self_repair` (an edit of .claude/hooks/ or .claude/settings). Every other call fails open with a
visible HOOK-ERROR signal and a record. `_closed_scope` / `_self_repair` use only builtins, os/sys/json
and literals in their own body, and are defined before the helper import and every module constant, so
a broken import or constant can never turn the gate into a deny-all. The normal path (_check) is
unchanged and every normal deny must also satisfy `_closed_scope` (tested over a grid of working directories and wildcard
words, and by the differential oracle).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):      # R3-A2-5: ensure_ascii=False output must survive an ASCII or cp1252 stdout
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _option_owned(text):
    """True when the text names option-pipeline hook-owned state. `_closed_scope` repeats these literals inline (lint:
    that function may use only builtins, os, sys and json); a test keeps the two in step."""
    t = str(text).replace("\\", "/").lower()      # R5-SA-5: a case-insensitive file system (Windows, macOS) names the same directory
    return (".option-pipeline/gate/" in t or t.endswith(".option-pipeline/events.jsonl")
            or t.endswith(".option-pipeline/ledger.jsonl"))


def _closed_scope(payload):
    """True only for a call the gate positively identifies as rule B (C-SCOPE: literal-only)."""
    if os.environ.get("LAIATH_HOOK_FAULT") and "protected-path-gate.scope" in os.environ.get("LAIATH_HOOK_FAULT", "").split(","):
        raise RuntimeError("injected scope fault")
    ti = payload.get("tool_input")
    if not isinstance(ti, dict):
        ti = {}
    if payload.get("tool_name") == "Bash":
        cmd = str(ti.get("command") or "")
        if "validation_status.py" in cmd and "--accept" in cmd and payload.get("agent_type") != "check":
            return True
        if "check_verdict.py" in cmd:
            if " resolve" in cmd and payload.get("agent_type") != "plan":
                return True
            if " user-answer" in cmd and (payload.get("agent_type") or os.environ.get("LAIATH_HEADLESS_GOAL") == "1"):
                return True
            if " record" in cmd and payload.get("agent_type") != "check":
                return True
        if "testset-integrity.jsonl" in cmd.lower() or "hook-errors.jsonl" in cmd.lower() or "gate-denies.jsonl" in cmd.lower() or "escalations.jsonl" in cmd.lower() or "check-verdicts.jsonl" in cmd.lower() or "entries.jsonl" in cmd.lower() or ".entries" in cmd.lower():
            for tok in (">", "tee", "sed", "cp", "mv", "rm", "truncate", "dd", "touch", "mkdir", "install", "rsync", "ln", "shred", "unlink", "python", "py ", "py\t", "py.exe", "py<<"):
                if tok in cmd.lower():
                    return True
        lc = cmd.lower()                                   # R5-SA-5: owned names are matched without regard to case
        for tok in ("gate", "jsonl", "lock", "events", "ledger", ".laiath", "pipeline", "opt", ".l", ".o"):    # a name, or a piece of one
            if tok in lc:
                for ch in ('"', "'", "\\", "*", "?", "[", "{", "$", "`", "~", "("):   # quote, glob, brace, expansion or substitution
                    if ch in lc:
                        return True
                break
        if ".laiath" in lc:                               # K44: a glob, expansion or removal aimed at the .laiath tree
            for ch in ("*", "?", "[", "{", "$", "`", "~", "("):
                if ch in lc:
                    return True
            if "rm" in lc or "mv" in lc or "find" in lc or "shred" in lc or "unlink" in lc:
                return True
        cwdl = str(payload.get("cwd") or "").replace("\\", "/").lower()
        if ".laiath" in cwdl:                             # R6-TA-9: a wildcard or expansion in a directory under `.laiath` may stand for `.option-pipeline`
            for ch in ("*", "?", "[", "{", "$", "`", "~", "("):
                if ch in lc:
                    return True
        wild_base = False
        for w in lc.replace("\\", "/").split():            # R6-TA-9: `$X/*`, `*/*`, `~/*`: an unknown base with a wildcard child may stand for the owned directory
            if "/" in w and any(ch in w.split("/", 1)[0] for ch in ("*", "?", "[", "{", "$", "~", "`", "(")) and any(ch in w.split("/", 1)[1] for ch in ("*", "?", "[", "{")):
                wild_base = True
        if wild_base and (lc.strip().split(" ", 1)[0] not in ("cat", "ls", "grep", "rg", "head", "tail", "wc", "stat", "diff")
                          or any(ch in lc for ch in (">", ";", "|", "&", "\n", "`", "(", "<"))):
            return True
        if "cd" in lc and ("$" in lc or "`" in lc or "~" in lc) and ("*" in lc or "?" in lc or "[" in lc):      # R6-TA-9: an unresolved `cd` plus a wildcard word
            return True
        if "$'" in lc and "\\" in lc:                        # K44: an ANSI-C quoted word with escapes (hex or octal letters of a name)
            return True
        proj = str(os.environ.get("CLAUDE_PROJECT_DIR") or "").replace("\\", "/").lower()
        if "rm" in lc or "mv" in lc or "shred" in lc or "unlink" in lc or "find" in lc:      # K44: removal of a parent of the owned directory
            if ".." in lc or (proj and proj in lc.replace("\\", "/")) or ("find" in lc and ("-delete" in lc or "-exec" in lc or "-ok" in lc)):
                return True
            if "cd" in lc and ("$" in lc or "`" in lc or "*" in lc or "~" in lc or "(" in lc):
                return True
            for w in lc.replace("\\", "/").split():
                if proj and w.startswith("/") and (proj + "/").startswith(w.rstrip("/") + "/"):      # an absolute parent of the project
                    return True
            for w in lc.split():
                if w.strip("/;.") == "":                              # `.`, `./`, `./.`
                    return True
                if w[:1] == "." and ("*" in w or "?" in w or "[" in w or "{" in w):      # `.[t]rellis`, `.tre*`
                    return True
        if "git" in lc and ("clean" in lc or "stash" in lc) and "-" in lc:      # K44: removal of ignored files (`git clean -x`, `git stash -a`)
            return True
        if ".option-pipeline" in lc:                       # K44: the structural Bash rule's superset, literals only
            first = lc.strip().split(" ", 1)[0]
            simple = True
            for ch in (">", ";", "|", "&", "\n", "`", "$", "(", "<", ".."):
                if ch in lc:
                    simple = False
            if simple and first in ("cat", "ls", "grep", "rg", "head", "tail", "wc", "stat", "diff"):
                return False
            for part in lc.replace("\\", "/").split(".option-pipeline")[1:]:
                if not part.startswith("/records/") or ".." in lc:
                    return True
        # K44 (round 4): the rule also denies a relative owned name from an owned or unknown working directory
        own_cwd = ".option-pipeline" in str(payload.get("cwd") or "").replace("\\", "/").lower()
        bare = "events.jsonl" in lc or "ledger.jsonl" in lc
        dyn = "gate" in lc and "cd" in lc and ("$" in lc or "~" in lc or "`" in lc or "*" in lc or "-" in lc or "(" in lc)
        if own_cwd or bare or dyn:
            first = lc.strip().split(" ", 1)[0]
            simple = True
            for ch in (">", ";", "|", "&", "\n", "`", "$", "(", "<", ".."):
                if ch in lc:
                    simple = False
            if own_cwd or dyn or not (simple and first in ("cat", "ls", "grep", "rg", "head", "tail", "wc", "stat", "diff")):
                return True
        return False
    target = str(ti.get("file_path") or ti.get("notebook_path") or "")
    base = target.replace("\\", "/").rsplit("/", 1)[-1]
    if base in ("testset-integrity.jsonl", "hook-errors.jsonl", ".hook-errors.jsonl", "gate-denies.jsonl",
                "escalations.jsonl", "check-verdicts.jsonl"):
        return True
    tl = target.replace("\\", "/").lower()                  # entries register: `.laiath/.entries/*` and `.laiath/tasks/<t>/entries.jsonl`
    if ".laiath/.entries/" in tl or (base == "entries.jsonl" and ".laiath/tasks/" in tl):
        return True
    t = target.replace("\\", "/").lower()      # option-pipeline hook-owned state: same literals as `_option_owned` (C-SCOPE)
    return (".option-pipeline/gate/" in t or t.endswith(".option-pipeline/events.jsonl")
            or t.endswith(".option-pipeline/ledger.jsonl"))


def _self_repair(payload):
    """True when the call edits the harness hooks/settings (always allowed under an internal error)."""
    ti = payload.get("tool_input")
    if not isinstance(ti, dict):
        ti = {}
    text = str(ti.get("command") or "") + " " + str(ti.get("file_path") or "") + " " + str(ti.get("notebook_path") or "")
    text = text.replace("\\", "/")
    return ".claude/hooks/" in text or ".claude/settings" in text


def _bare_record(hook, exc_text, payload, mode):
    """Stdlib-only record for a helper-import failure. Returns the record-failed text or None."""
    try:
        path = os.environ.get("LAIATH_HOOK_ERROR_LOG")
        if not path and os.environ.get("LAIATH_HOOK_TEST_CHECKOUT"):
            root = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
            if os.path.realpath(root) == os.path.realpath(os.environ["LAIATH_HOOK_TEST_CHECKOUT"]):
                return None            # a hook run by the hook test suite never writes into the live log of the tree under test
        if not path:
            if os.environ.get("PYTEST_CURRENT_TEST"):
                path = os.path.join(tempfile.gettempdir(), "laiath-hook-errors-test.jsonl")
            else:
                root = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
                path = os.path.join(root, ".laiath", ".hook-errors.jsonl")
        pl = payload if isinstance(payload, dict) else {}
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z",
            "hook": hook,
            "event": pl.get("hook_event_name"),
            "tool": pl.get("tool_name"),
            "agent_type": pl.get("agent_type"),
            "mode": mode,
            "exc_type": "ImportError",
            "msg": str(exc_text)[:2000],
            "tb_sha": "import",
            "key": f"hook:{hook}:import",
            "count": 1,
            "injected": False,
            "payload": payload,
        }
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=True, default=str) + "\n")
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


import ast
import shlex

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_herr = None
_herr_text = ""
try:
    import _hook_errors as _herr
    from _hook_errors import fault_point, hook_error
except Exception as _e:
    _herr = None
    _herr_text = f"{type(_e).__name__}: {_e}"

NAME = "protected-path-gate"
PREFIXES = (".claude/", ".laiath/scripts/", ".harness/")
PROTECT_VERDICTS = True  # user decision Q6: check-verdicts.jsonl tool-only, only `check` records
JSONLS = ("testset-integrity.jsonl", "hook-errors.jsonl", ".hook-errors.jsonl", "gate-denies.jsonl", "escalations.jsonl")
if PROTECT_VERDICTS:
    JSONLS += ("check-verdicts.jsonl",)
RUN_RECORDS = ("oracle-runs.jsonl", "validation-runs.jsonl", "validation-pending.jsonl")  # run records: append-only
JSONLS += RUN_RECORDS
JSONL = "append-only jsonl (testset-integrity / hook-errors / gate-denies / escalations / verdicts / runs)"
JSONLS_LOW = tuple(j.lower() for j in JSONLS)
PY_TARGETS = JSONLS + ("entries.jsonl",)              # names a Python snippet is judged against: the append-only records and the user-entries register (parity with check-verdicts.jsonl)
PY_C_RE = re.compile(r"(?:\bpython[\d.]*|(?<![\w.-])py)(?:\.exe)?\b[^\n|;&]*\s-c\b")
PY_STDIN_RE = re.compile(r"(?:\bpython[\d.]*|(?<![\w.-])py)(?:\.exe)?\b[^\n|;&$`]*<<")
PY_VERB_RE = re.compile(r"^(?:.*/)?(?:python[\d.]*|py)(?:\.exe)?$")
PY_HD_TAG_RE = re.compile(r"<<-?\s*(['\"]?)(\w+)\1")
_OS_WRITE_FLAGS = frozenset(("O_WRONLY", "O_RDWR", "O_APPEND", "O_CREAT", "O_TRUNC"))
_SUBPROCESS_FUNCS = frozenset(("run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"))
_SHELL_APPEND_RE = re.compile(r">>|\btee\b|\b(?:cp|rsync)\b[^|;&\n]*\s-[A-Za-z]*a")     # `-a` alone is no append: `tee -a` already matches `tee`, `grep -a` / `rg -a` / `cat -a` read
_DYNAMIC_EXEC_FUNCS = frozenset(("exec", "eval", "compile", "__import__"))
_ASYNCIO_PROCS = frozenset(("create_subprocess_exec", "create_subprocess_shell"))   # judged like the `subprocess` calls
_GETATTR_SENSITIVE_ATTRS = frozenset((
    "open", "write_text", "write_bytes", "unlink", "touch", "remove", "truncate",
    "replace", "rename", "renames", "move", "copy", "copy2", "copyfile", "copytree",
    "copyfileobj", "system", "popen", "input", "FileInput", "exec", "eval", "compile", "__import__",
))
_PATH_CLASSES = frozenset(("Path", "PurePath", "PosixPath", "WindowsPath"))
HEREDOC_RE = re.compile(r"(<<-?\s*(['\"]?)(\w+)\2[^\n]*)\n.*?\n[ \t]*\3[ \t]*(?=\n|$)", re.S)
ECHO_ARGS_RE = re.compile(
    r"\b(?:echo|printf|cat)\b(?:\s+(?:-\S+|\"(?:[^\"\\]|\\.)*\"|'[^']*'|[^\s;&|<>\"']+))*"
)
QUOTED_RE = re.compile(r"\"(?:[^\"\\]|\\.)*\"|'[^']*'")
SEGMENT_SPLIT_RE = re.compile(r"&&|\|\||;|\||\n")
# the interpreter token (A12): any path prefix, python/py, or a shell variable expansion, quoted or not
_INTERP = r"(?:(?:\S*[/\\])?(?:python[\d.]*|py)(?:\.exe)?|\$\{?\w+\}?[\"']?)"
ACCEPT_RE = re.compile(
    r"(?:^|\s)[\"']?" + _INTERP + r"\s+(?:\S+\s+)*?\S*validation_status\.py\s+integrity\b.*--accept"
)
_CV = r"(?:^|\s)[\"']?" + _INTERP + r"\s+(?:\S+\s+)*?[\"']?\S*check_verdict\.py[\"']?\s+"
RESOLVE_RE = re.compile(_CV + r"resolve\b")
USER_ANSWER_RE = re.compile(_CV + r"user-answer\b")
RECORD_RE = re.compile(_CV + r"record\b")
OPT_DIR = ".option-pipeline"
OWNED_FILES = ("events.jsonl", "ledger.jsonl")
OWNED_NAMES = ("gate",) + OWNED_FILES      # the hook-owned children of `.option-pipeline/` (`records/` is agent-owned)
OPT_BASH_MAX = 65536                       # bytes of one command that get the full analysis; a longer one gets the literal scan only
STEP_FACTOR = 100                          # analysis budget: STEP_FACTOR * len(command) + STEP_BASE steps (a bug guard)
STEP_BASE = 4096
DEADLINE_S = 3.0                           # wall-clock bound of the whole analysis, from hook start (the hook timeout is 10 s)
LIT_STEP_FACTOR = 100                      # the literal scan of an over-cap or over-budget command has its own budget and deadline
LIT_STEP_BASE = 4096
LIT_DEADLINE_S = 6.0
WRAPPER_VERBS = frozenset(("time", "command", "nohup", "env", "nice", "exec", "builtin", "timeout", "sudo", "doas"))
KEYWORDS = frozenset(("{", "}", "!", "if", "then", "else", "elif", "do", "while", "until", "coproc", "function"))
FIND_EXEC = frozenset(("-exec", "-execdir", "-ok", "-okdir"))
OPT_OWNED_NOTE = "hook-owned option-pipeline state (gate/, events.jsonl, ledger.jsonl)"
_PLAIN = re.compile(r"[^\s'\"\\$`~{},;&|<>()]+")
_DQ_PLAIN = re.compile(r"[^\"\\$`]+")
_VARNAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9@*#?!$-]")
KID_DEPTH = 6                              # nesting depth of command substitutions that is scanned; deeper text is judged by substring
CWD_MAX = 256                              # components of the tracked working directory; a longer `cd` chain makes it unknown
_STEPS = [0]                               # steps of the analysis in progress (a deterministic cost counter, see tests)
_LIMIT = [0]
_DEADLINE = [float("inf")]                 # monotonic deadline of the analysis in progress (armed by `_arm`, disarmed after it)
_HOOK_START = [None]                       # monotonic time at hook start; `main` sets it, a test that calls the analysis does not
_T0 = time.monotonic()
_DOTGLOB = [False]                         # the command mentions `dotglob`: a wildcard may match a leading dot
_LITERAL = [False]                         # the literal scan is running: no glob, no `cd` tracking, no `git clean`, no bare `.` ancestor
_MATCH = [None]                            # the operand word of the write form that the last analysis judged a deny (the token the deny text and the deny row name)
_JSONL = [False]                           # the analysis judges the append-only records (`JSONLS`) instead of the option-pipeline state
_TMPLOC = [False]                          # the analysis judges scratch-location writes (/tmp, /var/tmp, /dev/shm, the default `mktemp` location, `TMPDIR=` outside `.laiath/tmp`) instead of the option-pipeline state
_TMP_OK = [False]                          # the default temp location is `.laiath/tmp`: a `TMPDIR=` under it in the command, or in the hook's environment


class _Budget(Exception):
    """The analysis exceeded its step budget (cannot happen on a linear pass; a guard against a future regression)."""


def _arm(limit, deadline_s=None):
    """Start an analysis: reset the one global work counter, set its limit and the monotonic deadline (from hook start when
    run as the hook, from now otherwise)."""
    _STEPS[0], _LIMIT[0] = 0, limit
    _DEADLINE[0] = (_HOOK_START[0] if _HOOK_START[0] is not None else time.monotonic()) + (DEADLINE_S if deadline_s is None else deadline_s)


def _tick(k):
    """THE charge point: every loop and recursion of the analysis charges its work here (or into `_Scan.steps`, which the scanner
    checks against the same limit and deadline). Raises `_Budget` when the work or the clock is exhausted."""
    _STEPS[0] += k
    if _STEPS[0] > _LIMIT[0] or time.monotonic() > _DEADLINE[0]:
        raise _Budget()


class _HomeWord(str):
    """A scanned word that started with an unquoted `~/` (its text is as for any other expansion: `*/...`); `_ancestor_of`
    reads its base as the user's home directory (K14: `~/.laiath` is per-user engine state, not the project's `.laiath`)."""
    __slots__ = ()


# ---- scanner: one pass, no regex backtracking, steps counted ----------------------------------------------------------
class _Scan:
    """One linear pass over a command line (quote-aware, heredoc-aware). `segs` is [(words, reds, rwords, pid)]: the words
    of a simple command (quotes removed, every expansion `$x`, `${x}`, `~`, `{a,b}` replaced by `*`), its output
    redirects as [(target, harmless)], its input redirect targets, and the id of the `;`/`&&`/`||`/newline-separated
    pipeline it belongs to. Pipes keep the pipeline id."""
    __slots__ = ("text", "segs", "words", "reds", "rwords", "pid", "buf", "intok", "braces", "pend", "hd_tags", "subst",
                 "compound", "unbalanced", "heredocs", "line_lo", "steps", "no_close", "kids", "opaque", "depth", "home")

    def __init__(self, text, depth=0):
        self.text = text
        self.kids, self.opaque, self.depth = [], [], depth
        self.segs, self.words, self.reds, self.rwords = [], [], [], []
        self.pid, self.buf, self.intok, self.braces, self.pend, self.hd_tags = 0, [], False, [], None, []
        self.subst = self.compound = self.unbalanced = self.home = False
        self.heredocs, self.line_lo, self.steps, self.no_close = [], 0, 0, False
        self._run()

    def end_word(self):
        if not self.intok:
            return
        self.intok = False
        self.braces = []
        t = "".join(self.buf).replace("\x01", "*")
        if self.home:                                   # K14: a word that starts with `~/` is based at the user's home directory
            t, self.home = _HomeWord(t), False
        self.buf = []
        p, self.pend = self.pend, None
        if p is None or p == "here":
            self.words.append(t)
        elif p == "w":
            self.reds.append((t, t == "/dev/null"))
        elif p == "dup":
            self.reds.append((t, t.isdigit() or t == "-"))
        elif p == "r":
            self.rwords.append(t)
        elif p == "hd":
            self.hd_tags.append(t)

    def end_seg(self, newpid):
        self.end_word()
        self.pend = None
        if self.words or self.reds or self.rwords:
            self.segs.append((self.words, self.reds, self.rwords, self.pid))
        self.words, self.reds, self.rwords = [], [], []
        if newpid:
            self.pid += 1

    def drop_fd(self):
        """`2>file`: a word made of digits right before a redirect is the descriptor, not an argument."""
        if self.intok and self.pend is None and "".join(self.buf).isdigit():
            self.buf, self.intok = [], False

    def add(self, s):
        self.buf.append(s)
        self.intok = True

    def dollar(self, i, in_dq):
        """Handle `$` at text[i]; returns the new index."""
        t, n = self.text, len(self.text)
        nxt = t[i + 1] if i + 1 < n else ""
        self.steps += 1
        if nxt == "(":
            return self.paren_sub(i + 1)
        if nxt == "{":
            j = -1 if self.no_close else t.find("}", i + 2)
            if j < 0:
                self.no_close = True
                self.steps += n - i
                self.add("\x01")
                return n
            self.steps += j - i
            body = t[i + 2:j]
            if "$(" in body or "`" in body or "<(" in body or ">(" in body:     # `${x:-$(cmd)}` runs the command
                self.sub(body)
            else:
                self.add("\x01")
            return j + 1
        if nxt == "'" and not in_dq:
            j, out = i + 2, []
            while j < n and t[j] != "'":
                if t[j] == "\\" and j + 1 < n:
                    j = _ansic_escape(t, j, out)
                else:
                    out.append(t[j])
                    j += 1
            self.steps += j - i
            if j >= n:
                self.unbalanced = True
            self.add("".join(out))
            return j + 1
        if nxt == '"' and not in_dq:
            return i + 1
        m = _VARNAME.match(t, i + 1)
        if m:
            self.steps += m.end() - i
            self.add("\x01")
            return m.end()
        self.add("$")
        return i + 1

    def sub(self, inner):
        """A command substitution (`$(..)`, backticks, `<(..)`, `${x:-$(..)}`): the word it sits in becomes a wildcard (the output
        is unknown at analysis time, R5-SA-3) and the inner text is scanned as commands of its own, judged where it occurs."""
        self.subst = True
        self.add("\x01")
        if self.depth >= KID_DEPTH:
            self.opaque.append(inner)
            return
        kid = _Scan(inner, self.depth + 1)
        self.steps += kid.steps
        self.kids.append((len(self.segs), kid))

    def paren_sub(self, i):
        """`(` at text[i] opens a substitution; returns the index after its closing parenthesis (end of text when unclosed)."""
        t, n = self.text, len(self.text)
        j, depth = i + 1, 1
        while j < n:
            c = t[j]
            if c == "\\":
                j += 2
                continue
            if c == "'":
                j = t.find("'", j + 1)
                j = n if j < 0 else j + 1
                continue
            if c == '"':
                j += 1
                while j < n and t[j] != '"':
                    j += 2 if t[j] == "\\" else 1
                j += 1
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        j = min(j, n)
        self.steps += j - i + 1
        if j >= n:
            self.unbalanced = True
        self.sub(t[i + 1:j])
        return min(j + 1, n)

    def back_sub(self, i):
        """Backtick at text[i]; returns the index after the closing backtick."""
        t, n = self.text, len(self.text)
        j = i + 1
        while j < n and t[j] != "`":
            j += 2 if t[j] == "\\" else 1
        j = min(j, n)
        self.steps += j - i + 1
        if j >= n:
            self.unbalanced = True
        self.sub(t[i + 1:j].replace("\\`", "`"))
        return min(j + 1, n)

    def consume_heredocs(self, i):
        t, n = self.text, len(self.text)
        for tag in self.hd_tags:
            lines = []
            while i < n:
                j = t.find("\n", i)
                ln, nxt = (t[i:], n) if j < 0 else (t[i:j], j + 1)
                self.steps += len(ln) + 1
                i = nxt
                if ln.strip() == tag:
                    break
                lines.append(ln)
            self.heredocs.append((self.line_lo, len(self.segs), "\n".join(lines)))
        self.hd_tags = []
        return i

    def _run(self):
        t, n, i = self.text, len(self.text), 0
        lim = _LIMIT[0]
        dl = _DEADLINE[0]
        while i < n:
            if self.steps + _STEPS[0] > lim or time.monotonic() > dl:
                raise _Budget()
            c = t[i]
            self.steps += 1
            if c in " \t\r":
                self.end_word()
                i += 1
            elif c == "\n":
                self.end_seg(True)
                i += 1
                if self.hd_tags:
                    i = self.consume_heredocs(i)
                self.line_lo = len(self.segs)
            elif c == "'":
                j = t.find("'", i + 1)
                if j < 0:
                    self.unbalanced = True
                    self.add(t[i + 1:])
                    self.steps += n - i
                    i = n
                else:
                    self.add(t[i + 1:j])
                    self.steps += j - i
                    i = j + 1
            elif c == '"':
                i = self.dq(i + 1)
            elif c == "\\":
                if i + 1 >= n:
                    self.add("\\")
                    i += 1
                elif t[i + 1] == "\n":
                    i += 2
                else:
                    self.add(t[i + 1])
                    i += 2
            elif c == "$":
                i = self.dollar(i, False)
            elif c == "`":
                i = self.back_sub(i)
            elif c == "~":
                if not self.intok and t[i + 1:i + 2] == "/":
                    self.home = True
                self.add("\x01" if not self.intok else "~")
                i += 1
            elif c == "{":
                self.braces.append([len(self.buf), False])
                self.add("{")
                i += 1
            elif c == ",":
                if self.braces:
                    self.braces[-1][1] = True
                self.add(",")
                i += 1
            elif c == "}":
                if self.braces:
                    pos, expands = self.braces.pop()
                    if expands:
                        del self.buf[pos:]
                        self.add("\x01")
                    else:
                        self.add("}")
                else:
                    self.add("}")
                i += 1
            elif c in ";&|<>()":
                i = self.operator(c, i)
            elif c == "#" and not self.intok:       # R2-R2-1, R2-R2-10: a comment word starts a comment to the end of the line: it is no operand and no redirect
                j = t.find("\n", i)
                j = n if j < 0 else j
                self.steps += j - i
                i = j
            else:
                m = _PLAIN.match(t, i)
                if m is None:                   # other white space
                    self.end_word()
                    i += 1
                    continue
                e = m.end()
                run = t[i:e]
                if self.braces and ".." in run:
                    self.braces[-1][1] = True
                self.add(run)
                self.steps += e - i
                i = e
        self.end_seg(True)

    def dq(self, j):
        """Inside double quotes from t[j]; returns the index after the closing quote."""
        t, n = self.text, len(self.text)
        self.intok = True
        while j < n:
            d = t[j]
            if d == '"':
                return j + 1
            if d == "\\" and j + 1 < n:
                e = t[j + 1]
                if e in '"\\$`':
                    self.buf.append(e)
                elif e != "\n":
                    self.buf.append("\\" + e)
                j += 2
                self.steps += 2
            elif d == "$":
                j = self.dollar(j, True)
            elif d == "`":
                j = self.back_sub(j)
            elif d == "\\":                    # a backslash at the very end of the text
                self.buf.append(d)
                j += 1
                self.steps += 1
            else:
                m = _DQ_PLAIN.match(t, j)
                self.buf.append(m.group(0))
                self.steps += m.end() - j
                j = m.end()
        self.unbalanced = True
        return n

    def operator(self, c, i):
        t, n = self.text, len(self.text)
        nxt = t[i + 1] if i + 1 < n else ""
        nxt2 = t[i + 2] if i + 2 < n else ""
        if c == ";":
            self.end_seg(True)
            return i + (2 if nxt and nxt in ";&" else 1)
        if c == "&":
            if nxt == "&":
                self.end_seg(True)
                return i + 2
            if nxt == ">":
                self.end_word()
                self.pend = "w"
                return i + (3 if nxt2 == ">" else 2)
            self.end_seg(True)
            self.compound = True
            return i + 1
        if c == "|":
            if nxt == "|":
                self.end_seg(True)
                return i + 2
            self.end_seg(False)
            return i + (2 if nxt == "&" else 1)
        if c in "()":
            self.end_seg(True)
            self.compound = True
            return i + 1
        self.drop_fd()
        self.end_word()
        if c == "<":
            if nxt == "<":
                if nxt2 == "<":
                    self.pend = "here"
                    return i + 3
                self.pend = "hd"
                return i + (3 if nxt2 == "-" else 2)
            if nxt == "(":
                return self.paren_sub(i + 1)
            self.pend = "w" if nxt == ">" else "r"
            return i + (2 if nxt and nxt in "&>" else 1)
        if nxt == "(":                      # c == ">"
            return self.paren_sub(i + 1)
        self.pend = "dup" if nxt == "&" else "w"
        return i + (2 if nxt and nxt in ">&|" else 1)


def _ansic_escape(t, j, out):
    """Decode one backslash escape of a `$'...'` string at t[j] (t[j] == backslash); appends to out, returns the new index."""
    e = t[j + 1]
    simple = {"n": "\n", "t": "\t", "r": "\r", "a": "\a", "b": "\b", "f": "\f", "v": "\v", "e": "\x1b", "\\": "\\",
              "'": "'", '"': '"', "?": "?"}
    if e in simple:
        out.append(simple[e])
        return j + 2
    digits = {"x": ("0123456789abcdefABCDEF", 2), "u": ("0123456789abcdefABCDEF", 4), "U": ("0123456789abcdefABCDEF", 8)}
    if e in digits:
        alpha, mx = digits[e]
        k = j + 2
        while k < len(t) and k < j + 2 + mx and t[k] in alpha:
            k += 1
        if k > j + 2:
            try:
                out.append(chr(int(t[j + 2:k], 16)))
            except (ValueError, OverflowError):
                out.append("?")
            return k
    if e in "01234567":
        k = j + 1
        while k < len(t) and k < j + 4 and t[k] in "01234567":
            k += 1
        out.append(chr(int(t[j + 1:k], 8) & 0xFF))
        return k
    out.append("\\" + e)
    return j + 2


# ---- paths: working directory tracking and ownership of a word --------------------------------------------------------
class _Cwd:
    """The working directory as a component stack (`opt` is the index of the first `.option-pipeline` component, -1 when
    none); `unk` means the directory is unknown (an expansion, `cd -`, a wildcard in a `cd` target)."""
    __slots__ = ("stack", "opt", "unk")

    def __init__(self):
        self.stack, self.opt, self.unk = [], -1, False


def _has_glob(c):
    return not _LITERAL[0] and ("*" in c or "?" in c or "[" in c)


def _pure_wild(c):
    return c != "" and c.strip("*?") == ""


def _class_has(body, ch):
    """True when the character is in a bracket body (`a-z0_`, the leading `!`/`^` already cut off). Range ends are compared by
    code point, a range is never expanded into a set (R5-SA-1: `[a-\\U0010FFFF]` is one comparison, not a million characters)."""
    k, n = 0, len(body)
    while k < n:
        if k + 2 < n and body[k + 1] == "-":
            if body[k] <= ch <= body[k + 2]:
                return True
            k += 3
        else:
            if body[k] == ch:
                return True
            k += 1
    return False


def _bracket(pat, i):
    """(body, negated, index after the closing bracket) of the bracket expression that starts at pat[i], or None when it is not closed
    (then `[` is an ordinary character)."""
    j, n = i + 1, len(pat)
    neg = j < n and pat[j] in "!^"
    if neg:
        j += 1
    k0 = j
    if j < n and pat[j] == "]":
        j += 1
    e = pat.find("]", j)
    if e < 0:
        return None
    return pat[k0:e], neg, e + 1


def _gmatch(pat, target, shell=False):
    """fnmatch of a pattern (`*`, `?`, `[set]`) against a short fixed target: O(len(pat) * len(target)), no regex, no set
    expansion; every step is charged to the analysis counter. `shell`: the pattern is expanded by the shell, where a leading
    wildcard does not match a leading dot (unless the command mentions `dotglob`); otherwise (`find -name`) it does."""
    _tick(len(pat) + 2)
    if shell and target[:1] == "." and pat[:1] in ("*", "?", "[") and not _DOTGLOB[0]:
        return False
    m = len(target)
    if pat.strip("*?") == "":               # only wildcards: decided by the length alone
        return m >= pat.count("?") if "*" in pat else m == len(pat)
    cur = {0}
    i, n = 0, len(pat)
    while i < n:
        c = pat[i]
        _tick(len(cur))
        if c == "*":
            lo = min(cur)
            cur = set(range(lo, m + 1))
            i += 1
        elif c == "?":
            cur = {k + 1 for k in cur if k < m}
            i += 1
        elif c == "[" and (br := _bracket(pat, i)) is not None:
            body, neg, i = br
            _tick((len(body) + 1) * len(cur))
            posix = "[:" in body or "[=" in body or "[." in body    # a POSIX class: any character may match (over-deny, never a miss)
            cur = {k + 1 for k in cur if k < m and (posix or _class_has(body, target[k]) != neg)}
        else:
            cur = {k + 1 for k in cur if k < m and target[k] == c}
            i += 1
        if not cur:
            return False
    return m in cur


def _opt_comp(c):
    return c == OPT_DIR or (_has_glob(c) and c.strip("*?[]") != "" and _gmatch(c, OPT_DIR))


def _cwd_copy(cwd):
    """A copy for a subshell (command substitution): the working directory change inside it does not reach the outer shell."""
    _tick(len(cwd.stack) + 1)
    n = _Cwd()
    n.stack, n.opt, n.unk = list(cwd.stack), cwd.opt, cwd.unk
    return n


def _cwd_push(cwd, comps):
    _tick(len(comps) + 1)
    for c in comps:
        if c == "" or c == ".":
            continue
        if c == "..":
            if cwd.stack:
                cwd.stack.pop()
                if cwd.opt >= len(cwd.stack):
                    cwd.opt = -1
            continue
        c = c.lower()                                       # R5-SA-5
        if len(cwd.stack) >= CWD_MAX:                       # a `cd` chain this deep is not a directory we can follow: unknown
            cwd.stack, cwd.opt, cwd.unk = [], -1, True
            continue
        cwd.stack.append(c)
        if cwd.opt < 0 and _opt_comp(c):
            cwd.opt = len(cwd.stack) - 1
        if _has_glob(c):
            cwd.unk = True


def _is_abs(w):
    return w.startswith("/") or (len(w) > 1 and w[1] == ":")


def _cwd_from(path):
    cwd = _Cwd()
    if path:
        p = str(path).replace("\\", "/")
        _cwd_push(cwd, p.split("/"))
    return cwd


def _cwd_cd(cwd, args):
    """Apply `cd`/`pushd` (arguments after the verb) to the tracked directory."""
    _tick(len(args) + 1)
    tgt = next((a for a in args if not a.startswith("-") or a == "-"), None)
    if tgt is None or tgt == "-":
        cwd.stack, cwd.opt, cwd.unk = [], -1, True
        return
    _tick(len(tgt) + 1)
    comps = tgt.replace("\\", "/").split("/")
    if _is_abs(tgt):
        cwd.stack, cwd.opt, cwd.unk = [], -1, False
    elif len(comps) > 1 and _pure_wild(comps[0]) or tgt in ("*", "**"):
        cwd.stack, cwd.opt, cwd.unk = [], -1, True
        comps = comps[1:]
    _cwd_push(cwd, comps)


# ---- the Bash rule (K44, narrowed): allow by default, deny one explicit write form whose operand literally names owned state ----
SHELLS = frozenset(("sh", "bash", "zsh", "dash", "ksh", "ash", "csh", "tcsh", "fish"))
REMOVERS = frozenset(("rm", "rmdir", "unlink", "shred"))       # a removal: the owned directory itself and its ancestors count too
WRITE_ALL = frozenset(("tee", "touch", "mkdir", "truncate"))   # every operand is written
COPIERS = frozenset(("cp", "install", "rsync", "ln"))          # the destination operand is written
NAME_PREDS = frozenset(("-name", "-iname", "-path", "-ipath", "-wholename", "-iwholename", "-regex", "-iregex"))
OWNED_SAMPLES = (".laiath", ".option-pipeline", "gate", "events.jsonl", "ledger.jsonl", "s1.lock", "s1.json", "s1.lock.brk",
                 "./.laiath/.option-pipeline/gate/s1.lock", "./.laiath/.option-pipeline/events.jsonl")


def _is_assign(w):
    k = w.find("=")
    return k > 0 and w[:k].isidentifier()


def _verb(words):
    """(index of the command word after assignments and wrappers, its basename) or (len(words), None)."""
    i, n = 0, len(words)
    while i < n:
        _tick(1)
        w = words[i]
        base = w.rsplit("/", 1)[-1]
        if _is_assign(w) or w in KEYWORDS:
            i += 1
        elif base in WRAPPER_VERBS:
            i += 1
            while i < n and (words[i].startswith("-") or _is_assign(words[i]) or words[i].replace(".", "", 1).rstrip("smhd").isdigit()):
                _tick(1)
                i += 1
        else:
            return i, base
    return n, None


def _project_comps():
    root = str(os.environ.get("CLAUDE_PROJECT_DIR") or "").replace("\\", "/").lower()
    _tick(len(root) + 1)
    return [c for c in root.split("/") if c not in ("", ".")]


def _resolve(w, cwd):
    """The components of a word resolved against the tracked working directory (`..` and `.` applied). A word whose first
    component is an expansion (`$VAR/x`, `~/x`, `*/x`) has an unknown base and is taken from its second component."""
    _tick(len(w) + 1)
    comps = w.lower().split("/")
    if _is_abs(w):
        res = []
    elif len(comps) > 1 and (_pure_wild(comps[0]) or comps[0][:1] == "~"):
        res, comps = [], comps[1:]
    else:
        res = list(cwd.stack)
    _tick(len(res) + len(comps) + 1)
    for c in comps:
        if c in ("", "."):
            continue
        if c == "..":
            if res:
                res.pop()
        else:
            res.append(c)
    return res


def _opt_comp_lit(c):
    """`.option-pipeline`, or a glob that starts with a literal and can stand for it (`.option-p*`); not a bare wildcard."""
    return c == OPT_DIR or (_has_glob(c) and not _pure_wild(c) and _gmatch(c, OPT_DIR, True))


def _entries_owned(w, cwd, removal):
    """True when a word resolves to the entries register: any file under `.laiath/.entries/` (the directory itself on a removal)
    or `.laiath/tasks/<task>/entries.jsonl`. A relative word from an unknown working directory is not judged (zero false positives)."""
    if cwd.unk and not _is_abs(w):
        return False
    res = _resolve(w, cwd)
    _tick(len(res) + 1)
    for k, c in enumerate(res):
        if c == ".laiath":
            rest = res[k + 1:]
            if rest[:1] == [".entries"]:
                return len(rest) > 1 or removal
            if len(rest) == 3 and rest[0] == "tasks" and rest[2] == "entries.jsonl":
                return True
    return False


def _owned_word(w, cwd, removal):
    """`_owned_path` of a word resolved against the tracked working directory. A relative word taken from an unknown working
    directory (`cd $X`, `cd -`, a wildcard, an over-deep chain) is not known to lie in another tree, so the prefix test is waived for it.
    In the append-only-record analysis (`_JSONL`) a word is owned when its last component is one of the record names."""
    if _JSONL[0]:
        _tick(len(w) + 1)
        return w.lower().replace("\\", "/").rsplit("/", 1)[-1] in JSONLS_LOW or _entries_owned(w, cwd, removal)
    return _owned_path(_resolve(w, cwd), removal, cwd.unk and not _is_abs(w))


def _owned_path(res, removal, unknown=False):
    """True when resolved components name hook-owned state: `gate`, `events.jsonl` or `ledger.jsonl` directly under
    `.option-pipeline` (or a glob that can stand for one of them); with `removal`, also `.option-pipeline` itself.
    `records/` and every other name stay writable. R3-R3-1: the `.option-pipeline` component counts only as the project's own
    `.laiath/.option-pipeline` (the same prefix test as `_ancestor`); the same name in another tree (`build/.option-pipeline`,
    `/work/other/.laiath/.option-pipeline`, `tests/fixtures/proj/.laiath/.option-pipeline`) is no owned state. `unknown` (a relative
    word from an unknown working directory) and an unset project directory waive the prefix test: a tree that cannot be named is not
    known to be another tree, so the word is judged as before."""
    _tick(len(res) + 1)
    proj = _project_comps()
    _tick(len(proj) + 1)
    for k, c in enumerate(res):
        if _opt_comp_lit(c):
            pre = res[:k]
            if not unknown and proj and pre not in ([".laiath"], proj + [".laiath"], ["$claude_project_dir", ".laiath"], ["${claude_project_dir}", ".laiath"]) \
                    and not (pre and _has_glob(pre[-1]) and pre[:-1] in ([], proj) and _gmatch(pre[-1], ".laiath", True)):    # as in `_ancestor`
                return False                                # `$CLAUDE_PROJECT_DIR` is the project directory by definition
            if k + 1 >= len(res):
                return removal
            first = res[k + 1]
            if first in OWNED_NAMES:
                return True
            return _has_glob(first) and any(_gmatch(first, n, True) for n in OWNED_NAMES)
    return False


def _ancestor(res, known=True):
    """True when a removal of these components removes the owned tree with it: `.laiath` (or a glob that is only it), the
    project directory or a directory above it."""
    _tick(len(res) + 1)
    if _LITERAL[0] and not res:                     # the literal scan: `.` and `..` do not literally name an ancestor
        return False
    proj = _project_comps()
    _tick(len(proj) + 1)
    if res in ([".laiath"], proj + [".laiath"]):      # R2-R2-9: the project's `.laiath` only; a `.laiath` elsewhere (`build/.laiath`, `/work/other/.laiath`) is no ancestor of the owned state
        return True
    if res and _has_glob(res[-1]) and res[:-1] in ([], proj) and _gmatch(res[-1], ".laiath", True):
        return True
    return known and bool(proj) and len(res) <= len(proj) and proj[:len(res)] == res


def _below_project(cwd):
    """True when the known working directory is a strict subdirectory of the project directory: only there is a relative `.laiath` another directory's own
    (`cd .claude/hooks/tests; rm -rf .laiath`); from the project root, an unrelated or unset directory it keeps naming the project tree."""
    proj = _project_comps()
    return bool(proj) and not cwd.unk and len(cwd.stack) > len(proj) and cwd.stack[:len(proj)] == proj


def _ancestor_of(o, cwd):
    """`_ancestor` of a word; a relative word taken from an unknown working directory is never the project directory or above
    (`cd $P && rm -rf .`) and neither is a word that starts with an expansion (`*/`, `$X/`, `~/`): only a literal `.laiath` still counts."""
    if _JSONL[0]:                                   # a record file has no ancestor directory that is protected state
        return False
    first = o.lower().split("/", 1)[0]
    unknown = (cwd.unk and not _is_abs(o)) or (not _is_abs(o) and "/" in o and (_pure_wild(first) or first[:1] == "~"))
    if not _is_abs(o) and o.lower().rstrip("/") in (".laiath", "./.laiath") and (_LITERAL[0] or cwd.unk or not _below_project(cwd)):    # the bare literal `.laiath` names the project tree from the project root; a tracked, known working directory resolves it (`cd .claude/hooks/tests; rm -rf .laiath` is that directory's own `.laiath`)
        _tick(len(o) + 1)
        return True
    res = _resolve(o, cwd)
    if isinstance(o, _HomeWord):                    # K14: `~/x` resolves against the home directory, so `~/.laiath` is no ancestor
        home = [c for c in os.path.expanduser("~").replace("\\", "/").lower().split("/") if c not in ("", ".")]
        _tick(len(home) + 1)
        return _ancestor(home + res, True)
    return _ancestor(res, not unknown)


def _find_may_hit(args):
    """False when every name or path predicate of the `find` expression cannot match any owned entry (`-name '*.pyc'`); True for an
    expression without name predicates (`find . -type f -delete`) or with one that can."""
    seen = False
    _tick(len(args) + 1)
    for k, a in enumerate(args):
        if a in NAME_PREDS and k + 1 < len(args):
            seen = True
            pat = args[k + 1].lower()
            if a.endswith("regex") or any(_gmatch(pat, smp) for smp in OWNED_SAMPLES):
                return True
    return not seen


def _find_deletes(args):
    """`find ... -delete`, or `-exec`/`-execdir`/`-ok`/`-okdir` running a remover."""
    _tick(len(args) + 1)
    for k, a in enumerate(args):
        if a == "-delete":
            return True
        if a in FIND_EXEC and k + 1 < len(args) and args[k + 1].rsplit("/", 1)[-1] in REMOVERS:
            return True
    return False


def _operands(args):
    _tick(len(args) + 1)
    if "--" in args:                                  # every word after `--` is an operand, whatever it starts with
        k = args.index("--")
        return [a for a in args[:k] if not a.startswith("-") or a == "-"] + list(args[k + 1:])
    return [a for a in args if not a.startswith("-") or a == "-"]


def _target_dirs(args):
    """The values of `-t DIR` and `--target-directory=DIR`."""
    _tick(len(args) + 1)
    out = []
    for k, a in enumerate(args):
        if a == "-t" and k + 1 < len(args):
            out.append(args[k + 1])
        elif a.startswith("--target-directory="):
            out.append(a.split("=", 1)[1])
    return out


def _in_place(args):
    """`sed -i`, `-i.bak`, `-ni`, `--in-place[=SUFFIX]`."""
    _tick(len(args) + 1)
    for a in args:
        if a.startswith("--in-place") or (a.startswith("-") and not a.startswith("--") and len(a) > 1
                                          and (a.startswith("-i") or a[1:].isalpha() and "i" in a[1:])):
            return True
    return False


def _sed_files(args):
    """The files `sed -i` rewrites (R2-R2-8): the operands without the script. The script is the first operand unless `-e`/`-f`/`--expression`/`--file` supplied one; the value of such an option,
    of `-l` and of `--line-length` is no file. After `--` every word is an operand."""
    _tick(len(args) + 1)
    ops, have, skip, k = [], False, False, 0
    while k < len(args):
        a = args[k]
        k += 1
        if skip:
            skip = False
        elif a == "--":
            ops.extend(args[k:])
            break
        elif a.startswith("--"):
            name, eq, _ = a.partition("=")
            if name in ("--expression", "--file"):
                have, skip = True, not eq
            elif name == "--line-length":
                skip = not eq
        elif a.startswith("-") and len(a) > 1:
            for j, ch in enumerate(a[1:], 1):
                if ch == "i":                       # `-i[SUFFIX]`: the rest of the cluster is the suffix
                    break
                if ch in "ef":
                    have, skip = True, j == len(a) - 1
                    break
                if ch == "l":
                    skip = j == len(a) - 1
                    break
        else:
            ops.append(a)
    return ops if have else ops[1:]


def _hit(reason, word):
    """The reason with the operand word that matched; the word is kept in `_MATCH` for the deny row."""
    word = str(word)[:200]
    _MATCH[0] = word
    return "%s (operand `%s`)" % (reason, word)


def _segment_writes(vname, args, reds, cwd, pre=()):
    """The reason when one simple command is an explicit write form whose operand literally names owned state, else None."""
    if _TMPLOC[0]:
        return _tmp_segment_writes(vname, args, reds, cwd, pre)
    for t, harmless in reds:
        if not harmless and _owned_word(t, cwd, False):
            return _hit("an output redirect writes it", t)
    if vname is None:
        return None
    ops = _operands(args)
    if vname in REMOVERS or vname == "mv":
        srcs = ops[:-1] if vname == "mv" and len(ops) > 1 and not _target_dirs(args) else ops
        for o in ops:
            if _owned_word(o, cwd, True):
                return _hit("`%s` removes or moves it" % vname, o)
        for o in srcs:
            if _ancestor_of(o, cwd):
                return _hit("`%s` removes or moves a directory that holds it" % vname, o)
    elif vname in WRITE_ALL or vname in COPIERS or (vname == "sed" and _in_place(args)):
        if vname in COPIERS:
            ops = _target_dirs(args) or ops[-1:]
        elif vname == "sed":
            ops = _sed_files(args)
        for o in ops:
            if _owned_word(o, cwd, False):
                return _hit("`%s` writes it" % vname, o)
    elif vname == "dd":
        for a in args:
            if a.startswith("of=") and _owned_word(a[3:], cwd, False):
                return _hit("`dd of=` writes it", a[3:])
    elif vname == "find":
        if _find_deletes(args) and _find_may_hit(args):
            starts = []
            for a in args:
                if a.startswith("-"):
                    break
                starts.append(a)
            for o in starts:
                if _owned_word(o, cwd, True) or _ancestor_of(o, cwd):
                    return _hit("`find` deletes in a directory that holds it", o)
    elif vname == "git" and "clean" in args and not _LITERAL[0] and not _JSONL[0]:      # `git clean` has no literal operand
        _tick(len(args) + 1)
        if any(a.startswith("-") and not a.startswith("--") and ("x" in a[1:] or "X" in a[1:]) for a in args) \
                and not any(a == "--dry-run" or (a.startswith("-") and not a.startswith("--") and "n" in a[1:]) for a in args):
            return _hit("`git clean -x` removes ignored files, which is where it lives", "git clean -x")
    return None


# ---- the scratch-location rule: Bash writes under /tmp, /var/tmp, /dev/shm, the default `mktemp` location, `TMPDIR=` outside `.laiath/tmp` ----
SCRATCH_DIRS = (("tmp",), ("var", "tmp"), ("dev", "shm"), ("c", "tmp"), ("c:", "tmp"))
ENV_SETTERS = frozenset(("export", "declare", "typeset", "readonly", "local"))
TMP_PRECHECK = tuple("/" + "/".join(d) for d in SCRATCH_DIRS) + ("mktemp", "tmpdir")   # a command with none of these cannot hold a scratch-location write
TMP_NEXT = "use d=$(mkdir -p .laiath/tmp && mktemp -d -p .laiath/tmp) or python3 .laiath/scripts/laiath_tmp.py"
TMP_NOTE = "scratch and temp files go under .laiath/tmp (never /tmp, /var/tmp, /dev/shm or the default mktemp location)"


def _scratch_word(w, cwd, base_ok=False):
    """True when a word names a path under a scratch root outside the project (`/tmp/x`, `/var/tmp/x`, `/dev/shm/x`, `c:/tmp/x`, or a
    relative word from a known working directory that is itself under one). The scratch root alone counts only with `base_ok`
    (`mktemp -p /tmp`). A word that starts with an expansion (`$d/tmp/x`, `~/tmp/x`) or a relative word from an unknown directory is
    not judged (zero false positives), nor is a path under the project directory."""
    _tick(len(w) + 1)
    if not _is_abs(w):
        first = w.split("/", 1)[0]
        if cwd.unk or not cwd.stack or _pure_wild(first) or first[:1] == "~" or "*" in first:
            return False
    res = _resolve(w, cwd)
    proj = _project_comps()
    _tick(len(res) + len(proj) + 1)
    if proj and res[:len(proj)] == proj:
        return False
    for d in SCRATCH_DIRS:
        if tuple(res[:len(d)]) == d:
            return base_ok or len(res) > len(d)
    return False


def _tmpdir_allowed(res):
    """True when resolved components of a `TMPDIR` value lie under `.laiath/tmp` or a `.cache/laiath-*` directory (the documented exceptions)."""
    _tick(len(res) + 1)
    for k, c in enumerate(res):
        if c == ".laiath" and res[k + 1:k + 2] == ["tmp"]:
            return True
        if c == ".cache" and res[k + 1:k + 2] and res[k + 1].startswith("laiath-"):
            return True
    return False


def _tmpdir_assign(words, cwd):
    """The reason when one of the words assigns `TMPDIR=` a literal value outside `.laiath/tmp` (an empty value and an expansion are not judged)."""
    _tick(len(words) + 1)
    for w in words:
        if w.startswith("TMPDIR="):
            v = w[7:]
            if v and "*" not in v and not _tmpdir_allowed(_resolve(v, cwd)):
                return _hit("`TMPDIR` is set outside .laiath/tmp", w)
    return None


def _target_assign(words, cwd):
    """The reason when one of the words assigns `CARGO_TARGET_DIR=` a literal path under a scratch root, else None."""
    _tick(len(words) + 1)
    for w in words:
        if w.startswith("CARGO_TARGET_DIR="):
            v = w[17:]
            if v and _scratch_word(v, cwd, True):
                return _hit("`CARGO_TARGET_DIR` points into a scratch root", w)
    return None


def _command_query(pre):
    """True when the wrapper words before the verb are `command -v` / `command -V` (a lookup that runs nothing)."""
    _tick(len(pre) + 1)
    for k, w in enumerate(pre):
        if w.rsplit("/", 1)[-1] == "command":
            for o in pre[k + 1:]:
                if o.startswith("-") and not o.startswith("--") and ("v" in o or "V" in o):
                    return True
    return False


def _positionals(args, valopts):
    """The words that are neither an option nor the value of an option of `valopts`; every word after `--` counts."""
    _tick(len(args) + 1)
    out, k, n = [], 0, len(args)
    while k < n:
        a = args[k]
        if a == "--":
            out.extend(args[k + 1:])
            break
        if a in valopts:
            k += 2
        else:
            if not a.startswith("-") or a == "-":
                out.append(a)
            k += 1
    return out


def _opt_values(args, longs, shorts, skip_shorts=""):
    """(option, value) pairs for the long options `--name VALUE` / `--name=VALUE` and the short letters `-oVALUE` / `-o VALUE` (also inside
    a cluster) named in `longs` / `shorts`; the value of a short letter of `skip_shorts` is consumed, not reported."""
    _tick(len(args) + 1)
    out, k, n = [], 0, len(args)
    while k < n:
        a = args[k]
        if a == "--":
            break
        if a.startswith("--"):
            name, eq, val = a.partition("=")
            if name in longs:
                if eq:
                    out.append((name, val))
                elif k + 1 < n:
                    out.append((name, args[k + 1]))
                    k += 1
        elif a.startswith("-") and len(a) > 1:
            for j, ch in enumerate(a[1:], 1):
                if ch in shorts or ch in skip_shorts:
                    val = a[j + 1:]
                    if not val and k + 1 < n:
                        val = args[k + 1]
                        k += 1
                    if ch in shorts and val:
                        out.append(("-" + ch, val))
                    break
        k += 1
    return out


GIT_GLOBAL_VAL = frozenset(("-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--config-env", "--attr-source"))
GIT_CLONE_VAL = frozenset(("--depth", "--branch", "-b", "--origin", "-o", "--reference", "--reference-if-able", "--jobs", "-j", "--filter",
                           "--template", "--config", "-c", "--separate-git-dir", "--upload-pack", "-u", "--shallow-since",
                           "--shallow-exclude", "--server-option", "--revision", "--bundle-uri", "--ref-format"))
GIT_INIT_VAL = frozenset(("--template", "-b", "--initial-branch", "--separate-git-dir", "--object-format", "--ref-format"))
CURL_VAL = "AbcCdDeEFHKmPQrtTuUwxXyYz"          # short curl options that take a value (the value of `-o` is the one judged)
WGET_VAL = "oaeitTwQUlARDIXB"
TAR_VAL = "fTXbLNVgFIK"


def _git_dests(args):
    """The (word, base_ok) destinations of `git [-C DIR] clone|init`: the `-C` directories and the last operand. Other subcommands write none."""
    _tick(len(args) + 1)
    cdirs, k, n = [], 0, len(args)
    while k < n and args[k].startswith("-"):
        if args[k] == "-C" and k + 1 < n:
            cdirs.append(args[k + 1])
        k += 2 if args[k] in GIT_GLOBAL_VAL else 1
    if k >= n or args[k] not in ("clone", "init"):
        return []
    pos = _positionals(args[k + 1:], GIT_CLONE_VAL if args[k] == "clone" else GIT_INIT_VAL)
    out = [(c, True) for c in cdirs]
    if pos and (args[k] == "init" or len(pos) > 1):
        out.append((pos[-1], True))
    return out


def _tar_extracts(args):
    """True when the tar command line extracts (`x` in a mode cluster, `--extract`, `--get`): only then `-C` names a directory written."""
    _tick(len(args) + 1)
    for k, a in enumerate(args):
        if a in ("--extract", "--get"):
            return True
        if a.startswith("--") or not (a.startswith("-") or (k == 0 and a.isalpha())):
            continue
        for ch in a.lstrip("-"):
            if ch == "x":
                return True
            if ch in TAR_VAL or ch == "C":
                break
    return False


def _tool_dests(vname, args):
    """The (word, base_ok) literal destinations that common agent commands name by option, else []: `git clone|init`, `curl -o`, `wget -O` / `-P`,
    `tar -x -C`, `cargo --target-dir`, `pytest --basetemp`. A path held in a variable or an interpreter body is not seen."""
    _tick(len(args) + 1)
    if vname == "git":
        return _git_dests(args)
    if vname == "curl":
        return [(v, False) for _o, v in _opt_values(args, ("--output",), "o", CURL_VAL)]
    if vname == "wget":
        return [(v, o in ("-P", "--directory-prefix")) for o, v in _opt_values(args, ("--output-document", "--directory-prefix"), "OP", WGET_VAL)]
    if vname == "tar" and _tar_extracts(args):
        return [(v, True) for _o, v in _opt_values(args, ("--directory",), "C", TAR_VAL)]
    if vname == "cargo":
        return [(v, True) for _o, v in _opt_values(args, ("--target-dir",), "")]
    if vname in ("pytest", "py.test") or (vname is not None and vname.startswith("python") and "pytest" in args):
        return [(v, True) for _o, v in _opt_values(args, ("--basetemp",), "")]
    return []


def _mktemp_writes(args, cwd):
    """The reason when `mktemp` would create its file or directory in a scratch root or in the default temp location, else None.
    `-u` (dry run), a `-p DIR` / `--tmpdir=DIR` outside the scratch roots and a template path outside them are allowed."""
    pdir, tmpdir_flag, tflag, dry, template = None, False, False, False, None
    k, n = 0, len(args)
    _tick(n + 1)
    while k < n:
        a = args[k]
        if a == "--":
            template = args[k + 1] if k + 1 < n else template
            break
        if a in ("--help", "--version"):
            return None
        if a == "--dry-run":
            dry = True
        elif a.startswith("--tmpdir="):
            pdir = a.split("=", 1)[1]
        elif a == "--tmpdir":
            tmpdir_flag = True
        elif a.startswith("-") and not a.startswith("--") and len(a) > 1:
            for j, ch in enumerate(a[1:], 1):
                if ch == "p":
                    rest = a[j + 1:]
                    if rest:
                        pdir = rest
                    elif k + 1 < n:
                        pdir = args[k + 1]
                        k += 1
                    break
                if ch == "u":
                    dry = True
                elif ch == "t":
                    tflag = True
        elif not a.startswith("-"):
            template = a
        k += 1
    if dry:
        return None
    if pdir is not None:
        return _hit("`mktemp` creates it under a scratch root", pdir) if _scratch_word(pdir, cwd, True) else None
    if template is not None and not tflag and not tmpdir_flag:
        return _hit("`mktemp` creates it under a scratch root", template) if _scratch_word(template, cwd) else None
    if _TMP_OK[0]:
        return None
    return _hit("`mktemp` without -p uses the default temp location", "mktemp")


def _tmp_segment_writes(vname, args, reds, cwd, pre):
    """The reason when one simple command writes under a scratch root or uses the default temp location, else None: an output
    redirect, `tee`/`touch`/`mkdir`/`truncate` (every operand), `cp`/`mv`/`install`/`rsync`/`ln` (the destination operand, the scratch root
    itself included: a copy out of /tmp is a read), `sed -i`, `dd of=`, a literal destination option of `git clone|init`, `curl`, `wget`,
    `tar -x`, `cargo`, `pytest` (`_tool_dests`), `mktemp`, and a `TMPDIR=` / `CARGO_TARGET_DIR=` assignment (also after `env` and `export`).
    `rm` is not judged: the rule bars creating files there and orders removing what was created."""
    _tick(len(reds) + len(args) + len(pre) + 1)
    for t, harmless in reds:
        if not harmless and _scratch_word(t, cwd):
            return _hit("an output redirect writes it", t)
    why = _tmpdir_assign(pre, cwd) or _target_assign(pre, cwd)
    if why or vname is None:
        return why
    if vname in ENV_SETTERS:
        return _tmpdir_assign(args, cwd) or _target_assign(args, cwd)
    if _command_query(pre):
        return None
    if vname == "mktemp":
        return _mktemp_writes(args, cwd)
    ops = _operands(args)
    base = False
    if vname in WRITE_ALL:
        targets = ops
    elif vname in COPIERS or vname == "mv":
        tdirs = _target_dirs(args)
        targets = tdirs or ops[-1:]
        base = bool(tdirs) or len(ops) > 1 or vname == "install"     # the destination is the directory written into (`cp a /tmp/`); `ln -s /tmp` has none
    elif vname == "sed" and _in_place(args):
        targets = _sed_files(args)
    elif vname == "dd":
        targets = [a[3:] for a in args if a.startswith("of=")]
    else:
        targets = []
    for o, ok in [(t, base) for t in targets] + _tool_dests(vname, args):
        if _scratch_word(o, cwd, ok):
            return _hit("`%s` writes it" % vname, o)
    return None


def _shell_script(args):
    """For a shell command line (arguments after the shell): ('c', script) for `-c script`, ('f', words) for operands (a script
    file or a here-string word) and ('stdin', None) when the shell reads its script from standard input."""
    _tick(len(args) + 1)
    for k, a in enumerate(args):
        if a == "--":
            rest = args[k + 1:]
            return ("f", rest) if rest else ("stdin", None)
        if a.startswith("-") and len(a) > 1 and not a.startswith("--") and "c" in a[1:]:
            return ("c", args[k + 1] if k + 1 < len(args) else "")
        if not a.startswith(("-", "+")):
            return ("f", args[k:])
    return ("stdin", None)


def _inner_shells(vname, args):
    """The argument lists of a shell this command starts (`sh -c ...`, `bash`) or of `eval`: their script text is judged as commands."""
    if vname in SHELLS:
        return [args]
    if vname == "eval":
        return [("-c", " ".join(args))]
    return []


def _script_writes(text, cwd, depth):
    """The reason when the text, run as shell commands in (a copy of) the working directory, holds an explicit write form."""
    if depth >= KID_DEPTH:
        return None
    kid = _Scan(text, depth + 1)
    _tick(kid.steps)
    return _judge_scan(kid, _cwd_copy(cwd), depth + 1)


def _judge_scan(sc, cwd, depth):
    """The reason when a command of one scanned text (the command line, or the body of a command substitution or of a shell
    script found in it) is an explicit write form naming owned state, else None. Substitutions and scripts are judged at the
    place they occur, with a copy of the working directory (they run in a subshell)."""
    stdin_sh, info, kids = [], [], {}
    _tick(len(sc.segs) + len(sc.kids) + 1)
    for at, kid in sc.kids:
        kids.setdefault(at, []).append(kid)
    for idx, (words, reds, rwords, pid) in enumerate(sc.segs):
        _tick(len(words) + len(reds) + len(rwords) + 1)
        for kid in kids.pop(idx, ()):
            why = _judge_scan(kid, _cwd_copy(cwd), depth + 1)
            if why:
                return why
        vi, vname = _verb(words)
        info.append((vi, vname))
        args = words[vi + 1:] if vname is not None else []
        if vname in ("cd", "pushd", "popd"):
            if _LITERAL[0]:                                     # the literal scan does not follow `cd`
                pass
            elif vname == "popd":
                cwd.stack, cwd.opt, cwd.unk = [], -1, True
            else:
                _cwd_cd(cwd, args)
            continue
        why = _segment_writes(vname, args, reds, cwd, words[:vi])
        if why:
            return why
        for sh_args in _inner_shells(vname, args):
            mode, payload = _shell_script(sh_args)
            if mode == "c":
                why = _script_writes(payload, cwd, depth)
            elif mode == "f":
                why = _script_writes(" ".join(payload), cwd, depth)      # a here-string or a script file name
            else:
                why = None
                if vname in SHELLS:
                    stdin_sh.append((idx, pid, _cwd_copy(cwd)))
            if why:
                return why
    for rest in kids.values():                  # a substitution whose segment was never added (a redirect word only)
        for kid in rest:
            why = _judge_scan(kid, _cwd_copy(cwd), depth + 1)
            if why:
                return why
    if stdin_sh:                                # `echo 'cmd' | sh` and `sh <<EOF ... EOF`: the text fed to the shell is the script
        feeds, bodies = {}, {}
        for (words, _r, _rw, p2), (vi2, vn2) in zip(sc.segs, info):
            _tick(len(words) + 1)
            if vn2 in ("echo", "printf", "cat"):
                feeds.setdefault(p2, []).extend(words[vi2 + 1:])
        for lo, hi, body in sc.heredocs:
            for at in range(lo, hi):
                _tick(1)
                bodies.setdefault(at, []).append(body)
        done = set()
        for idx, pid, scwd in stdin_sh:
            _tick(len(scwd.stack) + 2)
            ckey = (tuple(scwd.stack), scwd.opt, scwd.unk)         # the same text in the same directory is judged once
            feed = feeds.get(pid)
            if feed and (pid, ckey) not in done:
                done.add((pid, ckey))
                why = _script_writes(" ".join(feed), scwd, depth)
                if why:
                    return why
            for body in bodies.get(idx, ()):
                _tick(1)
                if (body, ckey) in done:
                    continue
                done.add((body, ckey))
                why = _script_writes(body, scwd, depth)
                if why:
                    return why
    return None


def _judge_variant(text, cwd_path):
    sc = _Scan(text)
    _tick(sc.steps)
    return _judge_scan(sc, _cwd_from(cwd_path), 0)


_BSL = re.compile(r"(?<=[^\s\\;&|<>()'\"`$])\\(?=[^\s\\;&|<>()'\"`$])")


def _winpath(cmd):
    """The command with each backslash that joins two path characters read as a slash (R2-R2-7): an escaped operator (`\\>`), a doubled backslash and a backslash at a word edge stay, so an escaped
    redirect character is never turned into a redirect."""
    return _BSL.sub("/", cmd)


def _literal_scan(cmd, cwd):
    """The reason when an over-cap or over-budget command holds an explicit write form whose operand literally names owned
    state (or removes a literal `.laiath`), else None. It is the same linear scanner and judge under their own budget
    (`LIT_STEP_FACTOR`, `LIT_STEP_BASE`, `LIT_DEADLINE_S`), with `_LITERAL` set: a glob never matches, `cd` is not followed
    and `git clean` is not judged. A command that exhausts this budget too is allowed (undecidable: when unclear, allow)."""
    _arm(LIT_STEP_FACTOR * len(cmd) + LIT_STEP_BASE, LIT_DEADLINE_S)
    _LITERAL[0] = True
    try:
        why = _judge_variant(cmd, cwd)
        alt = _winpath(cmd) if why is None and "\\" in cmd else cmd
        if why is None and alt != cmd:
            why = _judge_variant(alt, cwd)
        return why
    except _Budget:
        return None
    finally:
        _LITERAL[0] = False


def _opt_bash_analyse(cmd, cwd=None):
    """(reason or None, steps): reason when the Bash command is an explicit write form (output redirect, `tee`, `sed -i`, `cp`,
    `mv`, `rm`, `truncate`, `dd of=`, and the other writers `touch`, `mkdir`, `install`, `rsync`, `ln`, `find -delete`) whose
    operand literally names option-pipeline hook-owned state, or a removal of a directory that holds it (K44). Every other
    command is allowed, including commands that only read or mention the state. The work is charged to one global budget
    (`STEP_FACTOR * n + STEP_BASE` steps) and a monotonic deadline (`DEADLINE_S`); a command longer than OPT_BASH_MAX, and one
    that exhausts the budget or the deadline, is judged by `_literal_scan` instead (R1-R1-2)."""
    over = len(cmd) > OPT_BASH_MAX
    _arm(STEP_FACTOR * len(cmd) + STEP_BASE)
    try:
        _DOTGLOB[0] = "dotglob" in cmd.lower()
        why = None
        if not over:
            try:
                why = _judge_variant(cmd, cwd)
                alt = _winpath(cmd) if why is None and "\\" in cmd else cmd
                if why is None and alt != cmd:
                    why = _judge_variant(alt, cwd)      # Windows spellings: `a\.option-pipeline\gate`
            except _Budget:
                over = True
        if why is None and over:
            why = _literal_scan(cmd, cwd)
        return why, _STEPS[0]
    finally:
        _DEADLINE[0] = float("inf")
        _LITERAL[0] = False


def _opt_bash_violation(cmd, cwd=None):
    return _opt_bash_analyse(cmd, cwd)[0]


def _jsonl_bash_violation(cmd, cwd=None):
    """The reason when the Bash command is an explicit write form whose operand names an append-only record (`JSONLS`), else
    None: the same analysis as the option-pipeline rule, with a record name as the protected operand. A read, an interpreter, a
    copy that has the record as its source and text that only mentions the record are allowed."""
    _JSONL[0] = True
    try:
        return _opt_bash_analyse(cmd, cwd)[0]
    finally:
        _JSONL[0] = False


def _tmp_default_ok(cmd):
    """True when the default temp location is `.laiath/tmp`: the command sets `TMPDIR` under it, or the hook's own environment does."""
    env = str(os.environ.get("TMPDIR") or "").replace("\\", "/")
    if "/.laiath/tmp" in env or env.startswith(".laiath/tmp"):
        return True
    text = cmd.replace("\\", "/")
    k = text.find("TMPDIR=")
    while k >= 0:
        val = text[k + 7:k + 7 + 400].lstrip("\"'").split()
        if val and ".laiath/tmp" in val[0]:
            return True
        k = text.find("TMPDIR=", k + 7)
    return False


def _tmp_bash_violation(cmd, cwd=None):
    """The reason when the Bash command is an explicit write form under /tmp, /var/tmp or /dev/shm, a `mktemp` that uses the
    default temp location or a scratch root, or a `TMPDIR=` outside `.laiath/tmp`, else None. The same scanner and judge as the
    option-pipeline rule, with `_TMPLOC` set. A read of /tmp, text that only mentions it, an interpreter and a remote-box command
    (`ssh host '...'`) are allowed. An internal error fails open (this rule is not part of `_closed_scope`)."""
    low = cmd.lower()
    if not any(t in low for t in TMP_PRECHECK):
        return None
    _TMPLOC[0] = True
    _TMP_OK[0] = _tmp_default_ok(cmd)
    try:
        return _opt_bash_analyse(cmd, cwd)[0]
    finally:
        _TMPLOC[0] = False
        _TMP_OK[0] = False


def _scratch_exempt(payload):
    """True for `plan` and `scope` on a model-enable task: the documented scratch exception (plan-write-gate.py SCRATCH_ROOTS)."""
    if payload.get("agent_type") not in ("plan", "scope"):
        return False
    root = os.environ.get("CLAUDE_PROJECT_DIR") or ""
    try:
        import _task_pointer
        rel = (_task_pointer.read_current_task(root, payload) or "").strip()
        if not rel:
            return False
        data = json.loads(open(os.path.join(root, rel, "task.json"), encoding="utf-8").read())
        meta = data.get("meta") if isinstance(data, dict) else None
        return isinstance(meta, dict) and meta.get("task_type") == "model-enable"
    except (OSError, ValueError):
        return False


def _clean(cmd: str) -> str:
    """Drop text a command merely mentions: heredoc bodies and quoted echo/printf/cat args."""
    cmd = HEREDOC_RE.sub(lambda m: m.group(1), cmd)
    return ECHO_ARGS_RE.sub(lambda m: QUOTED_RE.sub('""', m.group(0)), cmd)


def _msys_to_windows(path_str: str) -> str:
    if sys.platform != "win32":
        return path_str
    if len(path_str) >= 3 and path_str[0] == "/" and path_str[2] == "/" and path_str[1].isalpha():
        return f"{path_str[1].upper()}:{path_str[2:]}"
    return path_str


def _emit(obj: dict) -> None:
    print(json.dumps(obj, ensure_ascii=False))
    sys.exit(0)


DENY_LOG_MAX = 16 * 1024 * 1024            # the deny log stops growing at this size (a refused row is not an error: the deny stands)
_CALL = [None]                             # the payload of the call being judged (the deny row names its tool, agent and session)


def _deny_log_path() -> str:
    p = os.environ.get("LAIATH_GATE_DENY_LOG")
    if p:
        return p
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return os.path.join(tempfile.gettempdir(), "laiath-gate-denies-test.jsonl")
    return os.path.join(os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd(), ".laiath", "telemetry", "gate-denies.jsonl")


_SECRET_RES = (
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*", re.S), "<redacted>"),
    (re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}"), "<redacted>"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}|\bhf_[A-Za-z0-9]{20,}|\bAKIA[0-9A-Z]{16}\b|\bxox[abprs]-[A-Za-z0-9-]{10,}"), "<redacted>"),
    (re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{12,}"), r"\1 <redacted>"),
    (re.compile(r"(?i)(\b(?:pass(?:word|wd)?|secret|token|api[_-]?key)[A-Za-z0-9_]*(?:\s*[=:]\s*|\s+))(?:\"[^\"]*\"|'[^']*'|[^\s;&|\"']+)"), r"\1<redacted>"),
    (re.compile(r"(?i)(://[^/\s:@]+:)[^@\s/]+@"), r"\1<redacted>@"),
)


def _redact(text: str) -> str:
    """The text with secret-looking spans replaced by `<redacted>` (key=value secrets, bearer/basic values, well-known token shapes, URL passwords, private keys)."""
    for rx, repl in _SECRET_RES:
        text = rx.sub(repl, text)
    return text


def _call_text(pl: dict) -> str:
    """The text the deny judged: the Bash command, else the target path of a file tool."""
    ti = pl.get("tool_input") if isinstance(pl.get("tool_input"), dict) else {}
    return str(ti.get("command") or ti.get("file_path") or ti.get("notebook_path") or "")


def _log_deny(reason: str, rule: str, token: str) -> None:
    """One row per deny, with the decision, the rule and the matching token, plus `cmd_sha256` (of the full judged text), `tool_input_head`
    (its first 200 characters, secrets redacted), `cwd` and `agent_id` so a deny can be classified without the transcript. Every deny writes
    its own row (an identical deny is a new row). Never raises: a row that cannot be written does not lift the deny."""
    try:
        pl = _CALL[0] if isinstance(_CALL[0], dict) else {}
        text = _call_text(pl)
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z", "hook": NAME, "event": pl.get("hook_event_name"),
               "tool": pl.get("tool_name"), "agent_type": pl.get("agent_type"), "session_id": pl.get("session_id"),
               "decision": "deny", "rule": rule, "token": token, "reason": reason[:2000],
               "cmd_sha256": hashlib.sha256(text.encode("utf-8", "replace")).hexdigest(), "tool_input_head": _redact(text[:4096])[:200],
               "cwd": pl.get("cwd") if isinstance(pl.get("cwd"), str) else os.getcwd(), "agent_id": pl.get("agent_id")}
        path = _deny_log_path()
        if os.path.isfile(path) and os.path.getsize(path) > DENY_LOG_MAX:
            return
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, (json.dumps(row, ensure_ascii=True, default=str) + "\n").encode("ascii"))
        finally:
            os.close(fd)
    except BaseException as e:  # noqa: BLE001 - never lift a deny
        if isinstance(e, SystemExit):
            raise


RC_BY_RULE = {"scratch_location": "RC30", "append_only_record": "RC20", "option_pipeline_state": "RC20"}
_DENY_STOP = "STOP: a denied write is not retried by another route (another path, a shell redirect, an interpreter one-liner); report the blocked work."


def _deny(reason: str, notice: str = "", rule: str = "", token: str = "", nxt: str = "", rid: str = "protected") -> None:
    """A deny: the full text for Claude in `permissionDecisionReason`; the option-pipeline denies also pass one plain sentence for the user
    in `systemMessage` (.claude/hooks/AGENTS.md convention, R6-TA-10). Every deny first writes one row to the deny log (`_log_deny`)
    and one `hook.deny` telemetry line (`_hook_errors.record_deny`)."""
    rule = rule or rid                       # a rid-only deny (resolve-plan-only, user-answer, verdict-check-only) names its rule too
    _log_deny(reason, rule, token)
    if _herr is not None:
        pl = _CALL[0] if isinstance(_CALL[0], dict) else {}
        _herr.record_deny(NAME, "deny", pl, reason, rule=rule, token=token, sha=hashlib.sha256(_call_text(pl).encode("utf-8", "replace")).hexdigest())
    tier = _herr.tier_prefix(RC_BY_RULE.get(rule)) if (_herr is not None and rule in RC_BY_RULE) else ""
    if _herr is not None:
        line1, overflow = _herr.lead_line(NAME, "denied", rule or rid, tier, reason)
    else:
        line1, overflow = f"protected-path-gate: denied ({rule or rid}) \u2014 {reason}", None
    text = (f"{line1}\nNEXT: {nxt or 'stop this write and report the blocked work to your parent or the user'}\n{_DENY_STOP}"
            + (f"\nDETAIL: {overflow}" if overflow else ""))
    out = {"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": text,
    }}
    if _herr is not None:                    # playbook R4: the repeat form of the same (reason id, lineage); the user sentence stays within 200 B
        hso = out["hookSpecificOutput"]
        hso["permissionDecisionReason"] = _herr.repeat_form(NAME, _CALL[0], hso["permissionDecisionReason"])
    if notice:
        out = {"systemMessage": _herr.system_cap(notice) if _herr is not None else notice[:200], **out}
    _emit(out)


def _warn(path: str) -> None:
    """Rule A: an allowed edit of a protected path prints nothing (silent pass path, M1); the note goes to the hook.note log only."""
    if _herr is not None:
        _herr.record_note(NAME, f"protected-edit:{path}", f"PROTECTED-EDIT {path}: allowed; recorded by validation_status integrity")


_PROSE_KEEP_BEFORE_RE = re.compile(r"(?:\s-[A-Za-z]*c|\beval|\bxargs\b[^\n]*|\bsource|\.)\s*$")


def _blank_prose(cmd: str) -> str:
    """Blank a quoted argument that is prose (it has whitespace) so a command name inside it is not read as a command. A quoted string is
    kept when it can run: the operand of `-c` / `eval` / `xargs`, or one that holds `$(` or a backtick; a quoted script path has no space."""
    def sub(m):
        t = m.group(0)
        if not re.search(r"\s", t) or "$(" in t or "`" in t or _PROSE_KEEP_BEFORE_RE.search(m.string[max(0, m.start() - 80):m.start()]):
            return t
        return t[0] + t[0]
    return QUOTED_RE.sub(sub, cmd)


def _is_accept(cmd: str) -> bool:
    return any(ACCEPT_RE.search(seg) for seg in SEGMENT_SPLIT_RE.split(_blank_prose(_clean(cmd))))


_HELP_WORD_RE = re.compile(r"(?:^|\s)(?:--help|-h)(?=\s|$)")     # an unquoted help flag word: a quoted `"--help"` has quote characters around it


def _runs(rx, cmd: str) -> bool:
    """True when a command segment runs the subcommand `rx` names (script name plus subcommand token). A segment whose argv after that
    token holds `--help` / `-h` only prints usage (read-only), so it is not a run (`check_verdict.py resolve --help`)."""
    for seg in SEGMENT_SPLIT_RE.split(_blank_prose(_clean(cmd))):
        m = rx.search(seg)
        if m and not _HELP_WORD_RE.search(seg[m.end():]):
            return True
    return False


def _rel(target: str) -> str:
    root = Path(_msys_to_windows(os.environ.get("CLAUDE_PROJECT_DIR", os.getcwd()))).resolve()
    p = Path(_msys_to_windows(target.strip()))
    abs_p = p if p.is_absolute() else root / p
    lex = Path(os.path.normpath(str(abs_p)))
    tasks = root / ".laiath" / "tasks"
    try:  # a worktree's .laiath/tasks symlink points outside root: judge it lexically
        lex.relative_to(tasks)
        abs_p.resolve().relative_to(tasks.resolve())  # a symlink planted below tasks must not leave it
        resolved = lex
    except ValueError:
        resolved = abs_p.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.as_posix()


def _match_target_str(val: str, targets: tuple[str, ...]) -> str | None:
    base = val.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].lower()
    for t in targets:
        tl = t.lower()
        if base == tl or (tl == "hook-errors.jsonl" and base == ".hook-errors.jsonl"):
            return t
    return None


PY_PIPE_RE = re.compile(r"\|[^\n|;&]*\b(?:python[\d.]*|py)(?:\.exe)?\b")
_TEXT_HD_CMDS = frozenset(("cat", "tee", "echo", "printf", "grep", "egrep", "fgrep", "sed", "awk", "diff", "wc", "sort", "head", "tail", "base64"))


def _hd_kind(line: str) -> str:
    """`py` = body is Python source; `text` = body is data for a plain text command; `other` = unknown consumer (a shell, xargs, a pipe), judged as before."""
    if PY_STDIN_RE.search(line) or PY_PIPE_RE.search(line):
        return "py"
    m = PY_HD_TAG_RE.search(line)
    if not m or "|" in line[m.end():]:
        return "other"
    seg = re.split(r"&&|\|\||[;&|(]", line[:m.start()])[-1].split()
    return "text" if seg and seg[0].rsplit("/", 1)[-1] in _TEXT_HD_CMDS else "other"


def _extract_py_heredocs(cmd: str) -> list[str]:
    """Bodies of the heredocs fed to a Python interpreter. The body of a heredoc fed to a plain text command (`cat <<'EOF'`) is text:
    it is skipped, so a `python3 - <<'EOF'` line inside it is no Python heredoc (outer heredoc body). A body fed to a pipe or a shell is never skipped by the fallback (`_has_untrusted_heredoc`)."""
    lines = cmd.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        is_py = _hd_kind(line) == "py"
        tags = [m.group(2) for m in PY_HD_TAG_RE.finditer(line)]
        i += 1
        for tag in tags:
            body: list[str] = []
            while i < len(lines) and lines[i].strip() != tag:
                body.append(lines[i])
                i += 1
            if i < len(lines):
                i += 1
            if is_py:
                out.append("\n".join(body))
    return out


def _strip_text_heredocs(cmd: str) -> str:
    """The command without the bodies of heredocs fed to a plain text command (`cat > f <<'EOF'`): that body is data, so a `python -c`
    sitting in it is no interpreter call. Bodies of Python, shell and unknown consumers stay."""
    lines = cmd.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        text = _hd_kind(line) == "text"
        out.append(line)
        i += 1
        for m in PY_HD_TAG_RE.finditer(line):
            body: list[str] = []
            while i < len(lines) and lines[i].strip() != m.group(2):
                body.append(lines[i])
                i += 1
            if i < len(lines):
                i += 1
            if not text:
                out.extend(body)
                out.append(m.group(2))
    return "\n".join(out)


def _has_untrusted_heredoc(cmd: str) -> bool:
    """True when some heredoc opener is neither Python nor a plain text command, or a `python ... <<` line has no tag (here-string forms)."""
    lines = cmd.splitlines()
    i = 0
    while i < len(lines):
        l = lines[i]
        i += 1
        if PY_STDIN_RE.search(l) and not PY_HD_TAG_RE.search(l):
            return True
        if PY_HD_TAG_RE.search(l) and _hd_kind(l) == "other":
            return True
        for m in PY_HD_TAG_RE.finditer(l):      # a heredoc body is data of its opener: an opener-looking line inside it is text, not a heredoc
            while i < len(lines) and lines[i].strip() != m.group(2):
                i += 1
            if i < len(lines):
                i += 1
    return False


def _extract_py_dash_c(cmd: str) -> list[str]:
    out: list[str] = []
    lines = cmd.splitlines()
    idx = 0
    while idx < len(lines):
        raw_line = lines[idx]
        if not PY_C_RE.search(raw_line):
            idx += 1
            continue
        try:
            lex = shlex.shlex(raw_line, posix=True, punctuation_chars=";&|()")
            lex.whitespace_split = True
            toks = list(lex)
            idx += 1
        except ValueError:
            try:
                lex = shlex.shlex("\n".join(lines[idx:]), posix=True, punctuation_chars=";&|()")
                lex.whitespace_split = True
                toks = list(lex)
                idx = len(lines)
            except ValueError:
                return []
        seps = {";", "&&", "||", "|", "&", "(", ")"}
        seg: list[str] = []
        for tok in [*toks, ";"]:
            if tok in seps:
                k = 0
                while k < len(seg) and ("=" in seg[k] and not seg[k].startswith("-") or seg[k] in WRAPPER_VERBS):
                    k += 1
                if k < len(seg) and PY_VERB_RE.match(seg[k]):
                    j = k + 1
                    while j < len(seg):
                        a = seg[j]
                        if a == "-c" or (a.startswith("-") and not a.startswith("--") and a.endswith("c")):
                            if j + 1 < len(seg):
                                out.append(seg[j + 1])
                            break
                        if not a.startswith("-"):
                            break
                        j += 1
                seg = []
            else:
                seg.append(tok)
    return out


def _kw_arg(call: ast.Call, name: str) -> ast.AST | None:
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def _mode_mutates(mode_node: ast.AST | None) -> bool:
    if mode_node is None:
        return False
    if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str):
        return any(ch in mode_node.value for ch in "awx+")
    return True


_OS_SAFE_FLAGS = frozenset(("O_RDONLY", "O_CLOEXEC", "O_NOFOLLOW", "O_BINARY", "O_TEXT"))


def _flags_mutate(
    flags_node: ast.AST | None,
    imports: dict[str, tuple[str, str]] | None = None,
    mod_aliases: dict[str, str] | None = None,
) -> bool:
    if flags_node is None:
        return False
    if isinstance(flags_node, ast.Constant):
        return not (isinstance(flags_node.value, int) and not isinstance(flags_node.value, bool) and flags_node.value == 0)
    if isinstance(flags_node, ast.Name):
        if imports and flags_node.id in imports:
            imp_mod, imp_orig = imports[flags_node.id]
            resolved = mod_aliases.get(imp_mod, imp_mod) if mod_aliases else imp_mod
            return not (resolved in ("os", "posix", "nt") and imp_orig in _OS_SAFE_FLAGS and imp_orig not in _OS_WRITE_FLAGS)
        return flags_node.id in _OS_WRITE_FLAGS or flags_node.id not in _OS_SAFE_FLAGS
    if isinstance(flags_node, ast.Attribute):
        if not isinstance(flags_node.value, ast.Name):
            return True
        base_mod = mod_aliases.get(flags_node.value.id, flags_node.value.id) if mod_aliases else flags_node.value.id
        if base_mod not in ("os", "posix", "nt"):
            return True
        return flags_node.attr in _OS_WRITE_FLAGS or flags_node.attr not in _OS_SAFE_FLAGS
    if isinstance(flags_node, ast.BinOp) and isinstance(flags_node.op, ast.BitOr):
        return _flags_mutate(flags_node.left, imports, mod_aliases) or _flags_mutate(flags_node.right, imports, mod_aliases)
    return True


def _inplace_mutates(inplace_node: ast.AST | None) -> bool:
    if inplace_node is None:
        return False
    if isinstance(inplace_node, ast.Constant):
        return bool(inplace_node.value)
    return True


def _snippet_target(code: str, targets: tuple[str, ...]) -> str | None:
    low = code.lower()
    for t in targets:
        if t.lower() in low:
            return "hook-errors.jsonl" if t.lower() == ".hook-errors.jsonl" else t
    return None


def _tree_target_hint(tree: ast.AST, targets: tuple[str, ...]) -> str | None:
    try:
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                hit = _match_target_str(node.value, targets)
                if hit:
                    return hit
                hit = _snippet_target(node.value, targets)
                if hit:
                    return hit
    except RecursionError:
        return None
    return None


def _const_str(node: ast.AST | None, cenv: dict[str, str] | None = None) -> str | None:
    """The folded string of a literal, a `+` chain of literals, or (with `cenv`, Name -> folded string of its last constant
    assignment) a Name bound to one: `a = '.../check-'; a + 'verdicts.jsonl'` folds to the whole record name."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and cenv is not None:
        return cenv.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _const_str(node.left, cenv)
        right = _const_str(node.right, cenv)
        if left is not None and right is not None:
            return left + right
    return None


def _ast_has_shell_append(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        s = _const_str(node)
        if s is None and isinstance(node, (ast.List, ast.Tuple)):
            parts = [_const_str(e) for e in node.elts]       # argv list: ['cp', '-a', src, dst]
            s = " ".join(parts) if all(x is not None for x in parts) else None
        if s is not None and _SHELL_APPEND_RE.search(s):
            return True
    return False


def _helper_safe_params(tree: ast.AST, targets: tuple[str, ...]) -> dict[int, set[str]]:
    """id(FunctionDef) -> its parameters that hold a safe path at every call site. A helper such as
    `def rep(f, o, n): Path(f).write_text(...)` writes a path that is a parameter; it is safe when the function name is used
    only as the callee of direct calls and every call passes that parameter a literal (or a name bound only to literals)
    that names no record. Starred or `**` call arguments, a missing argument, or any other use of the name keep it unsafe."""
    consts: dict[str, str] = {}
    unsafe: set[str] = set()
    defs: dict[str, ast.AST] = {}
    calls: dict[str, list[ast.Call]] = {}
    callee_ids: set[int] = set()
    literal_tgt: set[int] = set()     # the Name of `x = <literal>`: its one binding is judged by the literal
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            v = _const_str(node.value)
            name = node.targets[0].id
            literal_tgt.add(id(node.targets[0]))
            if v is None or _match_target_str(v, targets):
                unsafe.add(name)
            else:
                consts.setdefault(name, v)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            unsafe.add(node.name) if node.name in defs else defs.setdefault(node.name, node)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            calls.setdefault(node.func.id, []).append(node)
            callee_ids.add(id(node.func))
    for node in ast.walk(tree):         # any other binding (tuple unpack, for, with, walrus, augmented, del): not a known literal
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)) and id(node) not in literal_tgt:
            unsafe.add(node.id)
        elif isinstance(node, ast.arg):     # a parameter or lambda argument shadows a module-level literal of the same name
            unsafe.add(node.arg)
    for name in unsafe:
        consts.pop(name, None)
    for node in ast.walk(tree):                 # the function name read anywhere but as a direct callee: unknown callers
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in defs and id(node) not in callee_ids:
            unsafe.add(node.id)

    def safe_arg(arg: ast.AST | None) -> bool:
        v = _const_str(arg, consts) if arg is not None else None
        return v is not None and _match_target_str(v, targets) is None

    out: dict[int, set[str]] = {}
    for name, fdef in defs.items():
        sites = calls.get(name) or []
        if name in unsafe or not sites:
            continue
        a = fdef.args
        positional = [p.arg for p in a.posonlyargs + a.args]
        safe: set[str] = set()
        for i, pname in enumerate(positional + [p.arg for p in a.kwonlyargs]):
            ok = True
            for c in sites:
                if any(isinstance(x, ast.Starred) for x in c.args) or any(k.arg is None for k in c.keywords):
                    ok = False
                    break
                if i < len(positional) and i < len(c.args):
                    arg = c.args[i]
                else:
                    arg = next((k.value for k in c.keywords if k.arg == pname), None)
                if not safe_arg(arg):
                    ok = False
                    break
            if ok:
                safe.add(pname)
        if safe:
            out[id(fdef)] = safe
    return out


def _ast_mutates_target(tree: ast.AST, targets: tuple[str, ...], fallback: str | None = None) -> str | None:
    env: dict[str, str] = {}
    cenv: dict[str, str] = {}      # Name -> folded constant string of its last assignment (split-literal record names)
    aenv: dict[str, ast.AST] = {}  # Name -> List/Tuple/JoinedStr bound by its last assignment (argv held in a variable)
    safe_env: set[str] = set()
    safe_imports: set[int] = set()   # ids of `__import__("<const>")` calls used as a direct receiver
    imports: dict[str, tuple[str, str]] = {}
    mod_aliases: dict[str, str] = {}
    deny_tok = fallback or (targets[0] if targets else "protected.jsonl")

    def expr_target(node: ast.AST | None) -> str | None:
        if node is None:
            return None
        s = _const_str(node, cenv)
        if s is not None:
            return _match_target_str(s, targets)
        if isinstance(node, ast.JoinedStr):
            for part in reversed(node.values):
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    hit = _match_target_str(part.value, targets)
                    if hit:
                        return hit
            return None
        if isinstance(node, ast.Name):
            return env.get(node.id)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Add)):
            return expr_target(node.right) or expr_target(node.left)
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                mod_orig = imports.get(fn.id, ("", fn.id))
                if mod_orig[1] in ("Path", "PurePath", "PosixPath", "WindowsPath", "join", "abspath", "realpath", "expanduser", "fspath", "str"):
                    for arg in reversed(node.args):
                        hit = expr_target(arg)
                        if hit:
                            return hit
            elif isinstance(fn, ast.Attribute):
                if fn.attr == "with_name" and node.args:
                    return expr_target(node.args[0])
                if fn.attr == "joinpath":
                    for arg in reversed(node.args):
                        hit = expr_target(arg)
                        if hit:
                            return hit
                    return expr_target(fn.value)
                if fn.attr in ("Path", "PurePath", "PosixPath", "WindowsPath", "join", "abspath", "realpath", "expanduser", "fspath"):
                    for arg in reversed(node.args):
                        hit = expr_target(arg)
                        if hit:
                            return hit
                if fn.attr in ("resolve", "absolute", "expanduser", "as_posix"):
                    return expr_target(fn.value)
        return None

    def argv_text(node: ast.AST | None, depth: int = 0) -> str | None:
        """Extract one shell command line for a subprocess/os command operand (argv list, shell string, f-string), else None."""
        if node is None or depth > 2:
            return None
        s = _const_str(node, cenv)
        if s is not None:
            return s
        if isinstance(node, ast.Name):
            return argv_text(aenv.get(node.id), depth + 1) if node.id in aenv else None
        if isinstance(node, (ast.List, ast.Tuple)):
            words = []
            for elt in node.elts:
                w = None if isinstance(elt, ast.Starred) else _const_str(elt, cenv)
                if w is None and not isinstance(elt, ast.Starred):
                    w = expr_target(elt)
                words.append(shlex.quote(w if w is not None else "__dyn__"))
            return " ".join(words)
        if isinstance(node, ast.JoinedStr):
            parts = []
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    parts.append(part.value)
                elif isinstance(part, ast.FormattedValue):
                    parts.append(expr_target(part.value) or "__dyn__")
            return "".join(parts)
        return None

    def is_safe_path(node: ast.AST | None) -> bool:
        if node is None:
            return False
        s = _const_str(node, cenv)
        if s is not None:
            return _match_target_str(s, targets) is None
        if isinstance(node, ast.JoinedStr):
            if node.values and isinstance(node.values[-1], ast.Constant) and isinstance(node.values[-1].value, str):
                tail = node.values[-1].value
                if "/" in tail or "\\" in tail:
                    base = tail.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
                    return bool(base) and base not in (".", "..") and _match_target_str(base, targets) is None
                # no slash in the last constant part: that part ends the name, and every protected name ends in `.jsonl`, so a
                # tail that no protected name ends with cannot complete one (equality counts as an ending). A formatted last
                # part has no constant tail and stays unsafe. Base behaviour: this returned False, so an honest `f"{d}x.md"`
                # write took the fallback deny token.
                return bool(tail) and not any(t.lower().endswith(tail.lower()) for t in targets)
            return False
        if isinstance(node, ast.Name):
            return node.id in safe_env and node.id not in env
        if isinstance(node, ast.Attribute):
            if node.attr == "devnull":
                return True
            if node.attr in ("resolve", "absolute", "expanduser", "as_posix"):
                return is_safe_path(node.value)
            return False
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Add)):
            # `dir_name + 'plan.md'` joins a path exactly like `dir / 'plan.md'`; judge the right-hand base name the same way
            # (the left side must not itself name a record: expr_target resolves it)
            rs = _const_str(node.right, cenv)
            if rs is not None and isinstance(node.op, ast.Add) and _const_str(node.left, cenv) is None:
                # a right literal that is the tail of a record name (`x + 'verdicts.jsonl'`) completes it when the left side is
                # not resolvable: not a safe path
                rl = rs.replace("\\", "/").rsplit("/", 1)[-1].lower()
                if rl and any(t.lower().endswith(rl) and t.lower() != rl for t in targets):
                    return False
            if rs is not None and (isinstance(node.op, ast.Div) or expr_target(node.left) is None):
                base = rs.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
                return bool(base) and base not in (".", "..") and _match_target_str(base, targets) is None
            return False
        if isinstance(node, ast.Call):
            fn = node.func
            orig = ""
            if isinstance(fn, ast.Name):
                orig = imports.get(fn.id, ("", fn.id))[1]
            elif isinstance(fn, ast.Attribute):
                orig = fn.attr
            if orig in ("mktemp", "mkdtemp", "gettempdir") and isinstance(fn, ast.Attribute) and resolve_mod_name(fn.value) == "tempfile" \
                    and len(node.args) <= 2 and not any(k.arg in (None, "dir") for k in node.keywords):
                return True     # a random name in the system temp dir is no record (residual: a TMPDIR set inside the repo)
            if orig in ("Path", "PurePath", "PosixPath", "WindowsPath"):
                if len(node.args) == 1 and not node.keywords:
                    return is_safe_path(node.args[0])
                if len(node.args) >= 2 and not node.keywords:
                    ls = _const_str(node.args[-1], cenv)
                    if ls is not None:
                        base = ls.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
                        return bool(base) and base not in (".", "..") and _match_target_str(base, targets) is None
                return False
            if orig in ("str", "fspath", "abspath", "realpath", "expanduser"):
                return len(node.args) == 1 and not node.keywords and is_safe_path(node.args[0])
            if orig in ("join", "joinpath") and node.args:
                ls = _const_str(node.args[-1], cenv)
                if ls is not None:
                    base = ls.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
                    return bool(base) and base not in (".", "..") and _match_target_str(base, targets) is None
            if orig == "with_name" and node.args:
                ns = _const_str(node.args[0], cenv)
                return ns is not None and bool(ns) and _match_target_str(ns, targets) is None
            if orig == "with_suffix" and node.args and isinstance(fn, ast.Attribute):
                suf = _const_str(node.args[0], cenv)
                return suf is not None and not suf.lower().endswith(".jsonl") and is_safe_path(fn.value)
        return False

    def seq_target(node: ast.AST | None) -> str | None:
        if node is None:
            return None
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            for elt in node.elts:
                hit = expr_target(elt)
                if hit:
                    return hit
            return None
        return expr_target(node)

    def is_safe_seq(node: ast.AST | None) -> bool:
        if node is None:
            return False
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return bool(node.elts) and all(is_safe_path(elt) for elt in node.elts)
        return is_safe_path(node)

    def resolve_mod_name(node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            if node.id in imports:
                return imports[node.id][0]
            return mod_aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base = mod_aliases.get(node.value.id, node.value.id)
            return f"{base}.{node.attr}"
        return ""

    def is_sensitive_alias(val: ast.AST) -> bool:
        if isinstance(val, (ast.Tuple, ast.List, ast.Set)):
            return any(is_sensitive_alias(elt) for elt in val.elts)
        if isinstance(val, ast.Dict):
            return any(is_sensitive_alias(v) for v in val.values if v is not None)
        if isinstance(val, ast.IfExp):
            return is_sensitive_alias(val.body) or is_sensitive_alias(val.orelse)
        if isinstance(val, ast.Name):
            mod, orig = imports.get(val.id, ("", val.id))
            mod = mod_aliases.get(mod, mod)
            if orig in ("open", *_DYNAMIC_EXEC_FUNCS, "getattr") and mod in ("", "io", "builtins", "codecs", "_io", "os", "posix", "nt"):
                return True
            if mod in ("os", "posix", "nt") and orig in ("open", "remove", "unlink", "truncate", "replace", "rename", "renames", "system", "popen"):
                return True
            if mod == "shutil" and (orig == "move" or orig == "rmtree" or orig.startswith("copy")):
                return True
            if mod == "fileinput" and orig in ("input", "FileInput"):
                return True
            if mod == "subprocess" and orig in _SUBPROCESS_FUNCS:
                return True
            if mod == "asyncio" and orig in _ASYNCIO_PROCS:
                return True
            if mod == "importlib" and orig == "import_module":
                return True
            return False
        if isinstance(val, ast.Attribute):
            bmod = resolve_mod_name(val.value)
            if val.attr == "open" and (
                bmod in ("io", "builtins", "__builtins__", "codecs", "_io", "os", "posix", "nt", "pathlib", *_PATH_CLASSES)
                or expr_target(val.value) is not None
                or (isinstance(val.value, ast.Call) and not is_safe_path(val.value))
            ):
                return True
            if val.attr in ("write_text", "write_bytes", "unlink", "touch", "replace", "rename"):
                if expr_target(val.value) is not None or not is_safe_path(val.value):
                    return True
            if bmod in ("os", "posix", "nt") and val.attr in ("open", "remove", "unlink", "truncate", "replace", "rename", "renames", "system", "popen"):
                return True
            if bmod == "shutil" and (val.attr == "move" or val.attr == "rmtree" or val.attr.startswith("copy")):
                return True
            if bmod == "fileinput" and val.attr in ("input", "FileInput"):
                return True
            if bmod in ("builtins", "__builtins__") and val.attr in ("open", *_DYNAMIC_EXEC_FUNCS, "getattr"):
                return True
            if bmod == "subprocess" and val.attr in _SUBPROCESS_FUNCS:
                return True
            if bmod == "asyncio" and val.attr in _ASYNCIO_PROCS:
                return True
            if bmod == "importlib" and val.attr == "import_module":
                return True
        return False

    def track_path_class_alias(tgt_name: str, val: ast.AST) -> None:
        if isinstance(val, ast.Name):
            mod, orig = imports.get(val.id, ("", val.id))
            if orig in _PATH_CLASSES and mod in ("", "pathlib"):
                imports[tgt_name] = ("pathlib", orig)
        elif isinstance(val, ast.Attribute) and val.attr in _PATH_CLASSES and resolve_mod_name(val.value) == "pathlib":
            imports[tgt_name] = ("pathlib", val.attr)

    try:
        for stmt in ast.walk(tree):
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.name in ("io", "builtins", "codecs", "_io") and alias.asname and alias.asname != alias.name:
                        return deny_tok
                    bound = alias.asname if alias.asname else alias.name.split(".", 1)[0]
                    mod_aliases[bound] = alias.name if alias.asname else alias.name.split(".", 1)[0]
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                for alias in stmt.names:
                    if alias.name == "open" and stmt.module in ("io", "builtins", "codecs", "_io", "os", "posix", "nt") and alias.asname and alias.asname != "open":
                        return deny_tok
                    imports[alias.asname or alias.name] = (stmt.module, alias.name)
        has_shell_append = _ast_has_shell_append(tree)
        helper_params = _helper_safe_params(tree, targets)
    except RecursionError:
        return fallback or _tree_target_hint(tree, targets) or (targets[0] if targets else "protected.jsonl")

    def walk_node(node: ast.AST) -> str | None:
        if id(node) in helper_params:          # a helper whose path parameters are safe at every call site
            params = helper_params[id(node)]
            for p in params:
                env.pop(p, None)
                safe_env.add(p)
            try:
                for child in ast.iter_child_nodes(node):
                    hit = walk_node(child)
                    if hit:
                        return hit
                return None
            finally:
                for p in params:
                    safe_env.discard(p)
        if isinstance(node, ast.Assign):
            if is_sensitive_alias(node.value):
                return deny_tok
            cv = _const_str(node.value, cenv)
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    if cv is None:
                        cenv.pop(tgt.id, None)
                    else:
                        cenv[tgt.id] = cv
                    if isinstance(node.value, (ast.List, ast.Tuple, ast.JoinedStr)):
                        aenv[tgt.id] = node.value
                    else:
                        aenv.pop(tgt.id, None)
            tok = expr_target(node.value)
            safe = not tok and is_safe_path(node.value)
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    track_path_class_alias(tgt.id, node.value)
                    if tok:
                        env[tgt.id] = tok
                        safe_env.discard(tgt.id)
                    elif safe:
                        env.pop(tgt.id, None)
                        safe_env.add(tgt.id)
                    else:
                        env.pop(tgt.id, None)
                        safe_env.discard(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            if is_sensitive_alias(node.value):
                return deny_tok
            cv = _const_str(node.value, cenv)
            if cv is None:
                cenv.pop(node.target.id, None)
            else:
                cenv[node.target.id] = cv
            if isinstance(node.value, (ast.List, ast.Tuple, ast.JoinedStr)):
                aenv[node.target.id] = node.value
            else:
                aenv.pop(node.target.id, None)
            track_path_class_alias(node.target.id, node.value)
            tok = expr_target(node.value)
            if tok:
                env[node.target.id] = tok
                safe_env.discard(node.target.id)
            elif is_safe_path(node.value):
                env.pop(node.target.id, None)
                safe_env.add(node.target.id)
            else:
                env.pop(node.target.id, None)
                safe_env.discard(node.target.id)
        elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            if is_sensitive_alias(node.value):
                return deny_tok
            track_path_class_alias(node.target.id, node.value)
            tok = expr_target(node.value)
            if tok:
                env[node.target.id] = tok
                safe_env.discard(node.target.id)
            elif is_safe_path(node.value):
                env.pop(node.target.id, None)
                safe_env.add(node.target.id)
            else:
                env.pop(node.target.id, None)
                safe_env.discard(node.target.id)

        if isinstance(node, ast.Call):
            fn = node.func
            mod, attr, recv_cls = "", "", ""
            recv_tok: str | None = None
            if isinstance(fn, ast.Subscript):
                if isinstance(fn.slice, ast.Constant) and isinstance(fn.slice.value, str) and fn.slice.value in _GETATTR_SENSITIVE_ATTRS:
                    return deny_tok
            elif isinstance(fn, ast.Name):
                mod, attr = imports.get(fn.id, ("", fn.id))
                mod = mod_aliases.get(mod, mod)
            elif isinstance(fn, ast.Attribute):
                attr = fn.attr
                recv_tok = expr_target(fn.value)
                if isinstance(fn.value, ast.Name):
                    if fn.value.id in imports:
                        imp_mod, imp_orig = imports[fn.value.id]
                        mod = mod_aliases.get(imp_mod, imp_mod)
                        if imp_orig in _PATH_CLASSES:
                            recv_cls = imp_orig
                    else:
                        mod = mod_aliases.get(fn.value.id, fn.value.id)
                        if fn.value.id in _PATH_CLASSES:
                            recv_cls = fn.value.id
                elif isinstance(fn.value, ast.Attribute) and isinstance(fn.value.value, ast.Name):
                    base_mod = mod_aliases.get(fn.value.value.id, fn.value.value.id)
                    if base_mod == "pathlib" and fn.value.attr in _PATH_CLASSES:
                        mod = "pathlib"
                        recv_cls = fn.value.attr

            if isinstance(fn, ast.Attribute):
                # `__import__("os").path.exists(p)` is a plain import used as a receiver, not dynamic execution. Only a
                # constant module name that is the direct receiver (`.attr(...)`) or the `os.path` receiver is resolved; `x = __import__("os")`,
                # a computed name or a deeper chain stay denied below.
                recv = fn.value
                if isinstance(recv, ast.Attribute) and recv.attr == "path":
                    recv = recv.value
                    direct = False
                else:
                    direct = True
                if isinstance(recv, ast.Call) and (
                        (isinstance(recv.func, ast.Name) and recv.func.id == "__import__" and recv.func.id not in imports)
                        or (isinstance(recv.func, ast.Attribute) and recv.func.attr == "import_module"
                            and isinstance(recv.func.value, ast.Name) and mod_aliases.get(recv.func.value.id, recv.func.value.id) == "importlib")) \
                        and len(recv.args) == 1 and not recv.keywords \
                        and isinstance(recv.args[0], ast.Constant) and isinstance(recv.args[0].value, str) and recv.args[0].value:
                    safe_imports.add(id(recv))
                    if direct:
                        mod = mod_aliases.get(recv.args[0].value.split(".")[0], recv.args[0].value.split(".")[0])
            if attr in _DYNAMIC_EXEC_FUNCS and mod in ("", "builtins", "__builtins__") and id(node) not in safe_imports:
                return deny_tok
            if attr == "import_module" and mod == "importlib" and id(node) not in safe_imports:      # a computed module name or a module held in a variable: the module a call runs is not seen
                return deny_tok
            if attr == "getattr" and mod in ("", "builtins", "__builtins__"):
                if len(node.args) >= 2:
                    name_arg = node.args[1]
                    if isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str):
                        if name_arg.value in _GETATTR_SENSITIVE_ATTRS:
                            return deny_tok
                    else:
                        if expr_target(node.args[0]) or isinstance(node.args[0], ast.Call):
                            return deny_tok
                        if isinstance(node.args[0], ast.Name):
                            rmod = mod_aliases.get(node.args[0].id, imports.get(node.args[0].id, (node.args[0].id, ""))[0] or node.args[0].id)
                            if rmod in ("builtins", "__builtins__", "io", "_io", "codecs", "os", "posix", "nt", "shutil", "pathlib", "fileinput", "subprocess"):
                                return deny_tok
            proc_call = (mod == "subprocess" and attr in _SUBPROCESS_FUNCS) or (mod == "asyncio" and attr in _ASYNCIO_PROCS)
            if (proc_call or (mod in ("os", "posix", "nt") and attr in ("system", "popen"))) and has_shell_append:
                # an append written elsewhere in the snippet (a string that only mentions `>>`) is no write by this call: with the record
                # names as targets the call's own operand is judged below when it resolves to text; an unresolved operand stays denied
                _op = node.args[0] if node.args else _kw_arg(node, "command" if mod != "subprocess" else "args")
                if attr == "create_subprocess_exec":
                    _op = ast.List(elts=list(node.args), ctx=ast.Load())      # `create_subprocess_exec(prog, *args)` takes the argv as positional operands
                if not (targets[:len(JSONLS)] == JSONLS and argv_text(_op) is not None):
                    return deny_tok
            if targets[:len(JSONLS)] == JSONLS and (proc_call
                                                    or (mod in ("os", "posix", "nt") and (attr in ("system", "popen") or attr.startswith(("exec", "spawn"))))):
                # An explicit write form run through a subprocess/os call is judged by the shell-level judge on the folded text
                if attr == "create_subprocess_exec":
                    operand = ast.List(elts=list(node.args), ctx=ast.Load())
                elif attr.startswith(("exec", "spawn")):
                    operand = next((a for a in node.args if isinstance(a, (ast.List, ast.Tuple))), None)
                elif node.args:
                    operand = node.args[0]
                else:
                    operand = _kw_arg(node, "command" if mod != "subprocess" else "args")
                text = argv_text(operand)
                if text is not None:
                    reason = _jsonl_bash_violation(text)
                    _MATCH[0] = None
                    if reason:
                        return deny_tok
            if mod == "fileinput" and attr in ("input", "FileInput"):
                files_arg = node.args[0] if node.args else _kw_arg(node, "files")
                inplace_arg = node.args[1] if len(node.args) >= 2 else _kw_arg(node, "inplace")
                mode_arg = _kw_arg(node, "mode")
                if _inplace_mutates(inplace_arg) or _mode_mutates(mode_arg):
                    tok = seq_target(files_arg)
                    if tok:
                        return tok
                    if files_arg is None or not is_safe_seq(files_arg):
                        return deny_tok

            if recv_tok:
                if attr == "open":
                    mode_arg = node.args[0] if node.args else _kw_arg(node, "mode")
                    if _mode_mutates(mode_arg):
                        return recv_tok
                elif attr in ("write_text", "write_bytes", "unlink", "touch") or (attr in ("replace", "rename") and len(node.args) < 2):
                    return recv_tok
            elif recv_cls and mod in ("", "pathlib"):
                self_arg = node.args[0] if node.args else _kw_arg(node, "self")
                if attr == "open":
                    mode_arg = node.args[1] if len(node.args) >= 2 else _kw_arg(node, "mode")
                    if _mode_mutates(mode_arg):
                        tok = expr_target(self_arg)
                        if tok:
                            return tok
                        if self_arg is not None and not is_safe_path(self_arg):
                            return deny_tok
                elif attr in ("write_text", "write_bytes", "unlink", "touch"):
                    tok = expr_target(self_arg)
                    if tok:
                        return tok
                    if self_arg is not None and not is_safe_path(self_arg):
                        return deny_tok
                elif attr in ("replace", "rename"):
                    dst_arg = node.args[1] if len(node.args) >= 2 else _kw_arg(node, "target")
                    tok = expr_target(self_arg) or expr_target(dst_arg)
                    if tok:
                        return tok
                    if (self_arg is not None and not is_safe_path(self_arg)) or (dst_arg is not None and not is_safe_path(dst_arg)):
                        return deny_tok
            elif attr in ("write_text", "write_bytes") and isinstance(fn, ast.Attribute) and not is_safe_path(fn.value):
                return deny_tok
            elif attr == "open" and mod in ("", "io", "builtins", "__builtins__", "codecs", "_io"):
                file_arg = node.args[0] if node.args else _kw_arg(node, "file")
                mode_arg = node.args[1] if len(node.args) >= 2 else _kw_arg(node, "mode")
                if _mode_mutates(mode_arg):
                    tok = expr_target(file_arg)
                    if tok:
                        return tok
                    if file_arg is not None and not is_safe_path(file_arg):
                        return deny_tok
            elif attr == "open" and mod in ("os", "posix", "nt"):
                file_arg = node.args[0] if node.args else _kw_arg(node, "path")
                flags_arg = node.args[1] if len(node.args) >= 2 else _kw_arg(node, "flags")
                if _flags_mutate(flags_arg, imports, mod_aliases):
                    tok = expr_target(file_arg)
                    if tok:
                        return tok
                    if file_arg is not None and not is_safe_path(file_arg):
                        return deny_tok
            elif attr in ("remove", "unlink", "truncate") and mod in ("os", "posix", "nt", "pathlib"):
                file_arg = node.args[0] if node.args else _kw_arg(node, "path")
                tok = expr_target(file_arg)
                if tok:
                    return tok
                if file_arg is not None and not is_safe_path(file_arg):
                    return deny_tok
            elif attr == "rmtree" and mod == "shutil":
                file_arg = node.args[0] if node.args else _kw_arg(node, "path")
                tok = expr_target(file_arg)
                if tok:
                    return tok
                if file_arg is not None and not is_safe_path(file_arg):
                    return deny_tok
            elif attr in ("replace", "rename", "renames") and mod in ("os", "posix", "nt"):
                src_arg = node.args[0] if node.args else _kw_arg(node, "src")
                dst_arg = node.args[1] if len(node.args) >= 2 else _kw_arg(node, "dst")
                tok = expr_target(src_arg) or expr_target(dst_arg)
                if tok:
                    return tok
                if (src_arg is not None and not is_safe_path(src_arg)) or (dst_arg is not None and not is_safe_path(dst_arg)):
                    return deny_tok
            elif attr in ("replace", "rename") and len(node.args) < 2:      # `Path.replace(target)` takes one operand; `str.replace(old, new)` has two and writes no file
                dst_arg = node.args[0] if node.args else _kw_arg(node, "target")
                tok = expr_target(dst_arg)
                if tok:
                    return tok
                if dst_arg is not None and not is_safe_path(dst_arg):
                    return deny_tok
            elif attr == "move" and mod == "shutil":
                src_arg = node.args[0] if node.args else _kw_arg(node, "src")
                dst_arg = node.args[1] if len(node.args) >= 2 else _kw_arg(node, "dst")
                tok = expr_target(src_arg) or expr_target(dst_arg)
                if tok:
                    return tok
                if (src_arg is not None and not is_safe_path(src_arg)) or (dst_arg is not None and not is_safe_path(dst_arg)):
                    return deny_tok
            elif attr.startswith("copy") and mod == "shutil" and attr != "copyfileobj":
                dst_arg = node.args[1] if len(node.args) >= 2 else _kw_arg(node, "dst")
                tok = expr_target(dst_arg)
                if tok:
                    return tok
                if dst_arg is not None and not is_safe_path(dst_arg):
                    return deny_tok

        for child in ast.iter_child_nodes(node):
            hit = walk_node(child)
            if hit:
                return hit
        return None

    try:
        return walk_node(tree)
    except RecursionError:
        return fallback or _tree_target_hint(tree, targets) or (targets[0] if targets else "protected.jsonl")


def _regex_mutates_target(code: str, targets: tuple[str, ...]) -> str | None:
    low = code.lower()
    for t in targets:
        if t.lower() not in low:
            continue
        te = re.escape(t)
        pats = (
            r"\bopen\s*\([^)\n]*" + te + r"[^)\n]*,\s*['\"][^'\"]*[awx+]",
            r"\bopen\s*\([^)\n]*" + te + r"[^)\n]*,\s*mode\s*=\s*['\"][^'\"]*[awx+]",
            te + r"['\"]\s*\)\.open\s*\(\s*['\"][^'\"]*[awx+]",
            te + r"['\"]\s*\)\.open\s*\(\s*mode\s*=\s*['\"][^'\"]*[awx+]",
            te + r"['\"]\s*\)\.(?:write_text|write_bytes|unlink|touch)\s*\(",
            r"\bos\.(?:remove|unlink|truncate|replace|rename)\s*\([^)\n]*" + te,
            r"\bos\.open\s*\([^)\n]*" + te + r"[^)\n]*\bO_(?:WRONLY|RDWR|APPEND|CREAT|TRUNC)\b",
            r"\bshutil\.move\s*\([^)\n]*" + te,
            r"\bshutil\.copy\w*\s*\([^,\n]+,[^)\n]*" + te,
            r"\bfileinput\.(?:input|FileInput)\s*\([^)\n]*\binplace\b",
            r"\b(?:exec|eval|compile|__import__)\s*\(",
            r"\bgetattr\s*\([^)\n]*['\"]open['\"]",
            r"\b(?:subprocess\.\w+|os\.system|os\.popen)\s*\([^)\n]*(?:>>|\btee\b|\b(?:cp|rsync)\b[^)\n]*\s-[A-Za-z]*a)",
            r"\b(?:subprocess\.\w+|os\.system|os\.popen|os\.exec\w*|os\.spawn\w*)\s*\([^)\n]*(?:\b(?:sed\b[^)\n]*[\s'\"]-[A-Za-z.]*i|install|mv|ln|truncate)\b|\bdd\b[^)\n]*\bof=)[^)\n]*" + te,
        )
        if any(re.search(p, code, re.I) for p in pats):
            return "hook-errors.jsonl" if t.lower() == ".hook-errors.jsonl" else t
    return None


_PLAIN_NAME_CH = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")


def _jsonl_text_capable(code: str, targets: tuple[str, ...]) -> bool:
    """True when the `.jsonl` text of a Python snippet can stand for (a piece of) a record name, so the snippet goes to the AST judge.
    Not capable: every `.jsonl` sits in a string constant whose file name is a plain fixed name that is no tail of a record name
    (`.../0f3a-run.jsonl`, a transcript path being read), so it cannot name or complete a record. A name with a format or glob character
    before its plain tail (`'%s.jsonl'`), a bare `.jsonl`, a tail of a record name, text outside string constants and unparsable code stay capable.
    Residual: a record name rebuilt at run time from text this test cannot see (`exec` of read text, a name decoded from data) is not judged
    here, as for any script the snippet runs from a file."""
    low = code.lower()
    n_text = low.count(".jsonl")
    if n_text == 0:
        return False
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return True
    n_const = 0
    tails = [t.lower() for t in targets] + [".hook-errors.jsonl"]
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            continue
        v = node.value.lower()
        pos = v.find(".jsonl")
        while pos >= 0:
            n_const += 1
            k = pos
            while k > 0 and v[k - 1] in _PLAIN_NAME_CH:
                k -= 1
            tok = v[k:pos + 6]
            if (k > 0 and v[k - 1] not in "/\\ \t\n'\"=,:()[]") or any(t.endswith(tok) for t in tails):
                return True
            pos = v.find(".jsonl", pos + 6)
    return n_const != n_text


def _python_mutates_jsonl(cmd: str, targets: tuple[str, ...], *, heredoc: bool) -> str | None:
    low = cmd.lower()
    # a record name split across literals (`a + 'verdicts.jsonl'`) never shows the whole name: any `.jsonl` text goes to the AST judge
    if not any(t.lower() in low for t in targets) and ".jsonl" not in low:
        return None
    snippets = _extract_py_heredocs(cmd) if heredoc else _extract_py_dash_c(cmd)
    if not snippets:
        if heredoc and not _has_untrusted_heredoc(cmd):
            return None     # the only `python ... <<` text sits in another command's heredoc body: text, not a write
        return _regex_mutates_target(cmd, targets)
    for code in snippets:
        snippet_hit = _snippet_target(code, targets)
        if not snippet_hit and not _jsonl_text_capable(code, targets):
            continue
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            if snippet_hit:
                return snippet_hit
            continue
        hit = _ast_mutates_target(tree, targets, fallback=snippet_hit)
        if hit:
            return hit
    return None


_APPEND_ONLY_NXT = ("append through `python .laiath/scripts/validation_status.py` (its subcommands write the record); a Bash write to the file is never allowed.\n"
                    "DETAIL: a script that only edits another file and names the record in text (a helper whose path parameter is opened for write) "
                    "passes when every call gives the helper a literal path; or keep the record name out of the command, or use validation_status.py / decide.py record")


def _py_record_deny(matched: str) -> None:
    """Deny a Python snippet that writes a record the AST judge found: the entries register has its own writer, the others are append-only."""
    if matched.lower() == "entries.jsonl":
        _deny("the user-entries register (entries.jsonl, .laiath/.entries/) is written only by `entries.py`; Bash writes are denied (a Python snippet writes it; reading it is allowed)",
              rule="entries_state", token=matched,
              nxt="record or triage with `python .laiath/scripts/entries.py add|triage|set ...`; reading the file with cat, grep or Read stays allowed")
    _deny(f"{JSONL} is append-only via validation_status.py; Bash writes are denied",
          rule="append_only_record", token=matched,
          nxt=_APPEND_ONLY_NXT)


def _check(payload: dict) -> None:
    _CALL[0] = payload
    tool = payload.get("tool_name")
    ti = payload.get("tool_input") or {}
    if tool == "Bash":
        cmd = str(ti.get("command") or "")
        if _is_accept(cmd) and payload.get("agent_type") != "check":
            _deny("only the check agent may run `validation_status.py integrity --accept`",
                  rule="integrity_accept", token="validation_status.py integrity --accept",
                  nxt="do not run it; hand the integrity decision to the check agent (return it to your parent)")
        if _runs(RESOLVE_RE, cmd) and payload.get("agent_type") != "plan":
            _deny("only the plan agent resolves an escalate (check_verdict.py resolve)", rid="resolve-plan-only",
                  nxt="do not run check_verdict.py resolve; return the open escalate to your parent so the plan agent resolves it")
        if _runs(USER_ANSWER_RE, cmd) and (payload.get("agent_type") or os.environ.get("LAIATH_HEADLESS_GOAL") == "1"):
            _deny("a user answer is recorded by main in an interactive run only",
                  rid="user-answer",
                  nxt=("do not record a user answer; return the open escalate to your parent so the plan agent resolves it"
                       if payload.get("agent_type") else
                       "do not record a user answer; spawn the plan agent to resolve the escalate"))
        if PROTECT_VERDICTS and _runs(RECORD_RE, cmd) and payload.get("agent_type") != "check":
            _deny("only the check agent records a verdict (check_verdict.py record)", rid="verdict-check-only",
                  nxt="do not run check_verdict.py record; return your finding to your parent so the check agent records the verdict")
        matched_stdin = _python_mutates_jsonl(cmd, PY_TARGETS, heredoc=True) if (PY_STDIN_RE.search(cmd) or ("<<" in cmd and PY_PIPE_RE.search(cmd))) else None
        if matched_stdin:
            _py_record_deny(matched_stdin)
        cmd_c = _strip_text_heredocs(cmd)
        matched_c = _python_mutates_jsonl(cmd_c, PY_TARGETS, heredoc=False) if PY_C_RE.search(cmd_c) else None
        if matched_c:
            _py_record_deny(matched_c)
        if any(j in cmd.lower() for j in JSONLS_LOW) or "entries.jsonl" in cmd.lower() or ".entries" in cmd.lower():
            _MATCH[0] = None
            why = _jsonl_bash_violation(cmd, payload.get("cwd"))
            if why and "entries" in (_MATCH[0] or "").lower().replace("\\", "/") and not any((_MATCH[0] or "").lower().endswith(j) for j in JSONLS_LOW):
                _deny(f"the user-entries register (entries.jsonl, .laiath/.entries/) is written only by `entries.py`; Bash writes are denied ({why}; reading it is allowed)",
                      rule="entries_state", token=_MATCH[0] or "",
                      nxt="record or triage with `python .laiath/scripts/entries.py add|triage|set ...`; reading the file with cat, grep or Read stays allowed")
            if why:
                _deny(f"{JSONL} is append-only via validation_status.py; Bash writes are denied ({why}; reading it is allowed)",
                      rule="append_only_record", token=_MATCH[0] or "",
                      nxt="append through `python .laiath/scripts/validation_status.py`; reading the file with cat, grep or Read stays allowed")
        _MATCH[0] = None
        why = _opt_bash_violation(cmd, payload.get("cwd"))
        if why:
            _deny(f"{OPT_OWNED_NOTE}; Bash writes are denied ({why}; reading it is allowed)",
                  "Protected-path gate: a Bash command that writes the option-pipeline hook-owned state was blocked.",
                  rule="option_pipeline_state", token=_MATCH[0] or "",
                  nxt="record decisions with `python .laiath/scripts/decide.py record ...`; never write gate/, events.jsonl or ledger.jsonl by hand (reading is allowed)")
        _MATCH[0] = None
        why = None if _scratch_exempt(payload) else _tmp_bash_violation(cmd, payload.get("cwd"))
        if why:
            _deny(f"{TMP_NOTE}; this Bash write is denied ({why}; reading /tmp is allowed)",
                  rule="scratch_location", token=_MATCH[0] or "", nxt=TMP_NEXT)
        return
    target = ti.get("file_path") or ti.get("notebook_path")
    if not target:
        return
    target = str(target)
    if target.replace("\\", "/").rsplit("/", 1)[-1] in JSONLS:
        _deny(f"{JSONL} is append-only via validation_status.py; direct writes are denied (target `{target}`)",
              rule="append_only_record", token=target,
              nxt="append through `python .laiath/scripts/validation_status.py`; do not Write or Edit the file")
    tl = target.replace("\\", "/").lower()
    if ".laiath/.entries/" in tl or (tl.rsplit("/", 1)[-1] == "entries.jsonl" and ".laiath/tasks/" in tl):
        _deny(f"the user-entries register is written only by `entries.py`; direct writes are denied (target `{target}`)",
              rule="entries_state", token=target,
              nxt="record or triage with `python .laiath/scripts/entries.py add|triage|set ...`; do not Write or Edit the register")
    rel = _rel(target)
    if _option_owned(target) or _option_owned(rel):
        _deny(f"{OPT_OWNED_NOTE}; direct writes are denied (target `{target}`)",
              "Protected-path gate: a direct write to the option-pipeline hook-owned state was blocked.",
              rule="option_pipeline_state", token=target,
              nxt="record decisions with `python .laiath/scripts/decide.py record ...`; do not Write or Edit the hook-owned state")
    if rel.startswith(PREFIXES) or rel.rsplit("/", 1)[-1] in ("Cargo.toml", "Cargo.lock"):
        _warn(rel)


def main() -> None:
    _HOOK_START[0] = _T0                                  # the analysis deadline counts from the start of this process
    try:
        _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
        if not _raw.strip():
            sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
        payload = json.loads(_raw)
    except Exception as e:
        if _herr is not None:
            hook_error(NAME, e, None, "open")
        sys.exit(0)
    if not isinstance(payload, dict):
        sys.exit(0)
    try:
        cand = _closed_scope(payload)
    except Exception as e:
        if _herr is not None:
            hook_error(NAME, e, payload, "open")
        failed = _bare_record(NAME, f"{type(e).__name__}: {e}", payload, "open")
        txt = f"{type(e).__name__}: {e} gate NOT enforced for this call"
        if failed:
            txt += f" record-failed: {failed}"
        print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} {txt}"}))   # reached only when the helper import failed (hook_error exits otherwise)
        sys.exit(0)
    try:
        rep = _self_repair(payload)
    except Exception:
        rep = True
    closed = bool(cand) and not rep
    if _herr is None:
        failed = _bare_record(NAME, _herr_text, payload, "closed" if closed else "open")
        txt = f"HOOK-ERROR {NAME} helper-import {_herr_text}"
        if failed:
            txt += f" record-failed: {failed}"
        if closed:
            # Hook message contract (SID-009 M1): verdict, NEXT on line 2, STOP, DETAIL (the import error, cut to one line).
            detail = " ".join(txt.split()).encode("utf-8", "replace")[:300].decode("utf-8", "ignore")
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny",
                "permissionDecisionReason": "\n".join([
                    f"{NAME}: denied (helper-import) \u2014 HOOK-ERROR {NAME} helper-import failed, so this call is denied to be safe",
                    f"NEXT: stop and report this hook error to main; main dispatches debug (SUBTASK line) to fix .claude/hooks/{NAME}.py",
                    "STOP: a denied call is not retried unchanged or routed around (another tool, a shell redirect); report the hook error.",
                    "DETAIL: " + detail])}}, ensure_ascii=False))
        else:
            txt += " gate NOT enforced for this call"
            print(json.dumps({"systemMessage": txt, "hookSpecificOutput": {
                "hookEventName": "PreToolUse", "additionalContext": txt}}))
        sys.exit(0)
    try:
        fault_point(NAME)
        _check(payload)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload, "closed" if closed else "open")
    sys.exit(0)


if __name__ == "__main__":
    main()
