# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Decision function of `claim-integrity-guard` (claim-audit slice S6, registered and active in .claude/settings.json).

`guard_decision(payload, rows, fold, now, root=None, ks=None, env=None, target_type=None)` is the decide function of `_claim_ledger.transact` for a
PreToolUse call of `Write`, `Edit`, `MultiEdit`, `NotebookEdit`, `Bash` or `SendMessage`: pure over its arguments (the path rules read the
filesystem only to resolve symlinks), total over any payload and any ledger, and the one function `claim_funnel.py replay` calls on a corpus
entry of kind `integrity`. The hook file `claim-integrity-guard.py` is the shell. It returns `(result, specs)` as `_claim_gate.gate_decision`
does: `result` = `{decision: allow|deny, kind, text, system}`, `specs` = the (kind, claim_id, owner, data, at) rows of ONE append. The guard
changes no claim state and touches no counter (its rows are audit-only, neutral to C2, C3 and T1).

WHAT IT GUARDS (the schema block `integrity` names the markers and the key file)
  * the ledger directory `.laiath/.claim-ledger/`, the kill-switch file `.laiath/.claim-gates-off` and the directory of the seal key (in the seal-key override mode also the `sessions` folder beside the key file, which holds the fail-open counters, and for Bash the key file too): a write tool
    (`Write`, `Edit`, `MultiEdit`: `tool_input.file_path`; `NotebookEdit`: `notebook_path`) whose target resolves (`os.path.realpath` on both sides,
    symlinks followed, a relative path against the payload `cwd`) to one of them is denied (rules `ledger_path`, `kill_switch_file`, `seal_key`), and so is a write to a settings file of `.claude/` (`settings*.json`
    directly in `<project>/.claude/` or `~/.claude/`, rule `settings_file`) whose NEW text names `CLAIM_GATE_BYPASS` or `CLAUDE_GATE_BYPASS` (a settings `env` block can set it, R3-A-4; `Write` reads `content`,
    `Edit` `new_string`, `MultiEdit` every `edits[].new_string`; a hook registration or any other edit of those files is allowed); paths are compared without regard
    to case, as the Bash reader compares them (R3-B-2);
  * a Bash command that is an explicit write form whose operand literally names a protected string (`integrity.protected`: `.claim-ledger`, `.claim-gates-off`, `CLAUDE_GATE_BYPASS`-style names, the key directory; in the override mode the
    key file and its `sessions` counter folder, `_override_markers`), or that runs the funnel `flag` subcommand (`claim_funnel.py flag`: the script name directly followed by the subcommand, the writer of the kill-switch file), is
    denied (rule `bash_marker`); the one exception is a headless run (`LAIATH_HEADLESS_GOAL=1`), which may run exactly one simple command `python[3] [-I -S ..] <project>/.laiath/scripts/claim_funnel.py flag <slice>|off [<slice>]
    [--minutes N] [--reason R] [--root R]` (`_headless_flag_call`; its Bash guard leaves a record of each call; `S6` and `*` are not allowed there); every other spelling and every other marker stays denied there too. POLICY (the user's: a protection gate has the lowest priority and zero false positives): the deny reason is only an explicit write form: an output redirection (`>`, `>>`, `>|`, `&>`), `tee`, `sed -i`, `cp`,
    `mv`, `rm`, `truncate`, `dd of=`, and the accepted extra writers `touch`, `mkdir`, `install`, `rsync`, `ln`, `find -delete`; the operand is read with repeated slashes, `./`, `..`, case and `~` folded, symlinks resolved, the payload `cwd` and an earlier
    `cd` applied, and a glob or brace word counts when it carries the first six literal characters of the name (`.claim`); the text a shell runs from `bash -c '..'`, `sh -c` or `eval` is judged the same way; a `python -c` program that calls the kill-switch writer API (`claim_funnel.flag(..)`, `flag_off(..)`, `kill_switch_write(..)`) is the run of the writer (`_funnel_api_segment`). Everything else is allowed and
    recorded: a command that only names a marker (a commit message, a here-document body written to a note, a quoted argument, an interpreter program such as `python3 -c`, a reader, a checksum, an `echo`), an environment
    assignment of a bypass variable, a source operand of `cp`, `install`, `rsync` or `ln`, and the part of a command beyond its leading `PARSE_MAX` characters (the leading window is judged for the same forms; the rest is allowed and recorded, a size is no deny reason);
  * `SendMessage` to a guarded downstream type (the shell resolves the target type, `target_type`) and every Bash launch of a guarded type (`--agent <guarded type>`
    among the arguments of any program that is not inert) are denied unless the message, or an argument of that launch's own command, starts with a `claim_ids:` header (`parse_claim_ids_header`)
    that lists a claim with standing for that type (`standing_check`, the S7 predicate); a ledger that cannot be trusted (`ledger_trust`) lets each of these two calls through at most
`chain_break_failopen_max` times per session (one counted `chain_break_failopen` gap row each, `chain_break_gate`), and the next such call is a deny (`chain_break_denied`).
EVERY LIMIT IS A DECISION (DR-S6-15): a size cap, a nesting cap or a fault never ends in a silent allow, except that a marker scan that spends its work budget is allowed (undecidable: a protection gate allows what it cannot prove is an explicit write form). A path is cut down lexically (`.` and `..`
components) before its length is judged, and one that is still over `PATH_MAX` is a recorded gap; a Bash command over `PARSE_MAX` is judged for an explicit write form over its leading `PARSE_MAX` characters (the rest is allowed) and scanned flat for a launch, which is then judged with no standing; a launch nested deeper than `NESTING_MAX` shell levels is scanned flat the
same way; every scan is linear or charged to a work budget (`SCAN_BUDGET`; past it the scan ends and the command is allowed, R1-R1-1); the shell computes
the static verdict once and passes it in. The launch reader normalizes then judges (DR-S6-15). Text the quote scanner cannot close, a command over
`PARSE_MAX` and a nesting beyond `NESTING_MAX` are scanned flat and, when no launch is found, recorded as a gap on `command`; an unresolved `SendMessage` target, a payload cwd over
`PATH_MAX` and the `guard_denied` cap each write a gap row too (DR-S6-26).
THREAT MODEL (DR-S6-24): the guard is a TRIPWIRE for an agent that writes a protected name or a launch plainly or by accident, not a security boundary against one that evades it on
purpose (base64, variable assembly, `$'..'` escapes inside a name, an interpreter that builds the name, a recursive delete of an ancestor directory, a program that runs its
stdin, a symlink swapped after the check). Wrappers the reader knows are read (quotes, backslash-newline, case, repeated slashes and `./`, globs, braces, a `cd` into the parent of a protected name and its last
component named next, pipes and substitutions into a shell, any program that takes `--agent <guarded type>`); what it cannot read is allowed and recorded as a gap where the text says so, never a deny of a command that is no explicit write form. Enforcement against deliberate evasion is the activation PR (file permissions
or a sealed path check outside the reach of the shell).
ORDER of the checks: not in scope (G01); unusable session or clock (allow); the kill switch of S6 (G12, allow, `flag_off`); the target or command
is missing or unreadable (G05); the path or command verdict (G02, G06, G07 allow); a hit while the combination `<caller>:<tool>` is not proved (G04,
allow, one `hook_gap(combo_unproved)`); the denies G03, G08, G09, G10 with a `guard_denied` row. The seal detects what follows. Stdlib only.
"""
import ast
import fnmatch
import hashlib
import json
import os
import re

import _claim_gate as G
import _claim_ledger as L
import _claim_pass_gate as PG
import _claim_schema as S

SLICE = "S6"
WRITE_FIELDS = {"Write": "file_path", "Edit": "file_path", "MultiEdit": "file_path", "NotebookEdit": "notebook_path"}
TOOLS = tuple(WRITE_FIELDS) + ("Bash", "SendMessage")
SEND_TARGET_FIELDS = ("to", "target", "recipient")        # the SendMessage target field name is UNPROBED (canary C6-4): the first string of these
SEND_TEXT_FIELDS = ("message", "content", "prompt")       # and the message field likewise
TARGET_CLIP = 200
SETTINGS_GLOB = "settings*.json"  # the settings files of a `.claude` directory the write tools may not touch (R3-A-4): `settings.json`, `settings.local.json`
PATH_MAX = 4096                   # the longest path (after `.` and `..` are removed) that is resolved; a longer one is a recorded gap, the operating system refuses it too
PARSE_MAX = 262144                # a Bash command longer than this is not tokenized: its leading window is judged for a write form naming a marker (the rest is allowed), and it is scanned flat for a launch (no tokens, no standing)
NESTING_MAX = 3                   # shell levels (`bash -c`, `eval`, `ssh host '..'`, any quoted command text) read as commands; deeper text is scanned flat
GUARD_DENIED_CAP = 100            # `guard_denied` rows kept per session: later denies stand, add no row and write ONE `hook_gap(append_error, guard_denied)` (audit rows must not fill the ledger)
GLOB_WORD_MAX = 256               # a glob component longer than this is a hit (fnmatch is quadratic in it)
LITERAL = re.compile(r"[^*?]")
BRACKETS = re.compile(r"\[[^\]]*\]?")
ENV_NAME = re.compile(r"[A-Z0-9_]+")       # a marker that is an environment variable name is not a path: a glob cannot name it
BRACE_MAX = 64                    # variants of one word listed from its `{a,b}` brace expansions; past that the word counts as a hit on a protected name (DR-S6-26)
SCAN_BUDGET = 1000000             # work units one marker scan may spend: a literal comparison is 1, a new glob GLOB_COST, a brace group listed 1; past it the scan ends and the command is allowed (R1-R1-1)
GLOB_COST = 40                    # one `fnmatch` of a new glob costs about 35 microseconds, a literal comparison about one
OVER_BUDGET = "scan over budget"  # the marker name of the retired budget deny of `_marker_in` (no live path returns it: a spent budget is an allow, R1-R1-1)
TRUSTED_DIRS = ("", "/bin", "/usr/bin", "/usr/local/bin", "/sbin", "/usr/sbin")     # where a read-only program may live: a bare name or a system directory, never `/tmp/x/cat`
FUNNEL_READ = ("report", "replay", "supplement-check", "integrity")
PY_FLAGS_OK = ("-I", "-S", "-u", "-B", "-E", "-s")
FUNNEL_NAME = "claim_funnel"
FUNNEL_FLAG = re.compile(r"claim_funnel(?:\.py)?[ \t]+flag(?:_off)?(?![\w.-])")      # the script (or module) name directly followed by the subcommand word: the funnel takes it from its FIRST argument (DR-S6-28)
FLAG_ARG = re.compile(r"flag(?:_off)?(?![\w.-])")
FUNNEL_MODE = re.compile(r"claim_funnel(?:\.py)?[ \t]+mode(?![\w.-])")      # the mode writer (`claim_funnel.py mode <off|full|unset>`): its own marker label, so an honoured S6 kill switch keeps denying it (`mode_guarded`)
MODE_ARG = re.compile(r"mode(?![\w.-])")
FLAG_CALL = re.compile(r"\bflag(?:_off)?[ \t]*\(")                                 # the python API of the writer: `claim_funnel.flag(...)`, `c.flag_off(...)`
NOT_RO = re.compile(r"[>`]|\$\(|<\(")
ACTIVE = re.compile(r'\\[\s\S]|\'[^\']*\'|"(?:[^"\\]|\\[\s\S])*"')      # what the shell reads as quoted or escaped: a backslash pair, a single-quoted run, a double-quoted run
DQ_ACTIVE = re.compile(r"\$\(|`")                                                # what still runs inside double quotes
CWD_MARKERS = {"ledger_path": ".claim-ledger", "kill_switch_file": ".claim-gates-off", "seal_key": ".laiath/.claim-audit", "mode_file": ".claim-audit-mode"}      # the marker a `cwd` inside a protected place stands for (R4-K-2)
SLASHES = re.compile(r"/(?:\.?/)+")                                              # repeated slashes and `./` segments (R3-A-1)
GLOB_RE = re.compile(r"[*?\[]")
GLOBCH = re.compile(r"[*?\[{]")
CD_WORD = re.compile(r"(?:^|(?<=[\s;&|(]))(?:cd|pushd|-C|--directory|--chdir|--cwd|--work-tree)(?:=|[ \t]+(?:--[ \t]+)?)([^\s;&|()<>`]+)")      # a directory change and its word (R3-A-1)
HARMLESS_REDIR = re.compile(r"[0-9]?>{1,2}\s*/dev/null(?![\w./-])|[0-9]?>&[0-9](?![\w./-])")      # ends at a word end: `>/dev/nullfoo` and `>&1foo` write a file
PYTHON = re.compile(r"python[0-9.]*")
CLAUDE_NAMES = ("claude", "claude.exe", "claude.cmd", "claude-code")      # only to tell a prompt text from a command: an argument of the CLI itself is text, not a command (`claude -p 'run claude --agent x'`)
# Programs that only print, search or test their arguments: they cannot run one, so text among their arguments is no launch. Every other command word (a wrapper,
# an interpreter, `sed`, `awk`, `rg --pre`, `less`, `git -c`, an unknown program) is read fail closed (DR-S6-24): a `--agent <guarded type>` among its arguments is
# a launch whatever the program is called (`claude`, `claude.cmd`, `npx @anthropic-ai/claude-code`, `node cli.js`), and an argument holding whitespace and
# `--agent` is read as a command of its own.
INERT = ("echo", "printf", "cat", "grep", "egrep", "fgrep", "ls", "head", "tail", "wc", "stat", "which", "type", "test", "diff", "cmp", "true", "false")
# `git` is inert only for these subcommands (they run none of their arguments; a commit message may quote a launch) and never with `-c` (an alias can run text):
# `rebase -x`, `bisect run`, `submodule foreach`, `fetch --upload-pack`, `grep -O` are read like any other program.
GIT_TEXT = ("commit", "log", "status", "diff", "show", "add", "tag", "branch", "blame", "describe", "ls-files", "rev-parse", "stash", "notes", "restore", "switch",
            "checkout", "merge", "reset")
GIT_VALUE_OPTS = ("-C", "--git-dir", "--work-tree", "--namespace")
# Read-only: the programs of INERT (they print, search or test; a redirection is judged apart) and `cd`, which runs nothing; `git` only for the GIT_RO subcommands of GIT_TEXT
# (those that change the work tree, the index or a ref are not read-only) and never with `--output`; `rg` without an option that runs a program; `jq`; `sed` printing a line range.
RO_PROGRAMS = INERT + ("cd", "pushd", "popd")
# CAND-10: more programs that only read or wait (they are not INERT: that list also decides which launch text is skipped, and its members stay as they are). `sleep` and `cut` write
# nothing; `sort` and `uniq` write a file only through an output option or operand, so each has a form check (`_sort_ro`, `_uniq_ro`) like `sed`.
RO_EXTRA = ("sleep", "cut", "sort", "uniq", "tr", "fold")      # DEF-R3A-4: `tr` and `fold` filter stdin to stdout and write nothing
FIND_WRITE = ("-delete", "-exec", "-execdir", "-ok", "-okdir", "-fexec", "-fprint", "-fprint0", "-fprintf", "-fls")      # the `find` actions that remove a file, run a program or write a file
SORT_SHORT_OK = "bdfghiMnrRsuVzc"                  # `-o` (output), `-S`, `-T` (a value) and `--compress-program` (runs a program) are not read-only
SORT_LONG_OK = ("--ignore-leading-blanks", "--dictionary-order", "--ignore-case", "--general-numeric-sort", "--human-numeric-sort", "--ignore-nonprinting", "--month-sort",
                "--numeric-sort", "--random-sort", "--reverse", "--version-sort", "--stable", "--unique", "--zero-terminated", "--check", "--merge")
UNIQ_SHORT_OK = "cdiuDz"                           # `-f N`, `-s N`, `-w N` take a value (a separate value counts as an operand and ends the read-only form, fail closed)
UNIQ_LONG_OK = ("--count", "--repeated", "--unique", "--ignore-case", "--zero-terminated", "--all-repeated")
ASSIGN_WORD = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*=")      # the lookbehind keeps a search over a long run of name characters linear (the regex sweep)
# A plain assignment is read-only only for a name that cannot change what a later segment runs or reads (`PATH`, `IFS`, `ENV`, `HOME`, `CDPATH`, `SHELLOPTS`, `BASHOPTS`,
# `PROMPT_COMMAND`, `GLOBIGNORE`, `PS<n>`, and every `LD_*`, `BASH_*` and `CLAIM_*` name).
ASSIGN_BAD_NAMES = ("PATH", "IFS", "ENV", "HOME", "CDPATH", "SHELLOPTS", "BASHOPTS", "PROMPT_COMMAND", "GLOBIGNORE", "PS0", "PS1", "PS2", "PS3", "PS4")
ASSIGN_BAD_PREFIX = ("LD_", "BASH_", "CLAIM_")
GIT_RO = ("log", "status", "diff", "show", "blame", "describe", "ls-files", "rev-parse")
RG_EXEC = ("--pre", "--hostname-bin", "--search-zip")
SED_FLAGS_OK = ("-n", "-E", "-r", "--quiet", "--silent", "--regexp-extended", "--")
SED_PRINT = re.compile(r"(?:[0-9$]+(?:,[0-9$]+)?|/[A-Za-z0-9_ .:-]*/)p")
OVERSIZE_FIELD = dict(WRITE_FIELDS, Bash="command", SendMessage="send_target")      # the field a payload over the cap makes unreadable, by tool
PREFIX_FIELD = r'"%s"\s*:\s*"((?:[^"\\]|\\.){1,%d})"'
# Words that make a shell run text it is fed (`echo '..' | bash`, `bash <(echo ..)`, `eval`, `xargs`, `ssh host`). With one of them in a text, or with any command or
# process substitution in it, no program of that text is inert: the producer's output may be the command (DR-S6-25).
FEEDERS = ("sh", "bash", "dash", "zsh", "ksh", "ash", "csh", "tcsh", "fish", "rbash", "rksh", "ksh93", "mksh", "busybox", "eval", "source", "xargs", "parallel", "ssh")      # in any word position: `env bash`, `sudo -u x sh`
FEEDERS_CW = (".", "at", "batch")                # only as the command word (as an argument they are a directory, a word)
SUBST = re.compile(r"\$\(|`|<\(|>\(")
GLOB_CHARS = "*?["
BRACE_GROUP = re.compile(r"\{([^{}]*)\}")                  # linear: a brace group holds no brace (the form with the comma inside the pattern backtracked quadratically, R3-A-3)
WORD_SPLIT = re.compile(r"[\s;&|()<>`=:]+")
KEYWORDS = ("if", "then", "else", "elif", "fi", "while", "until", "do", "done", "for", "in", "case", "esac", "select", "function", "{", "}", "!", "[[", "coproc")
ASSIGN = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*\+?=")      # the lookbehind keeps a search over a long run of name characters linear (the repo's regex sweep)
UNQUOTE = {ord("'"): None, ord('"'): None, ord("\\"): None}    # quotes and backslashes of a word do not change what the shell runs
AGENT_FLAT = re.compile(r"--agent(?:=|\s+)([A-Za-z0-9_.-]+)")
AGENT_ID = re.compile(r"[A-Za-z0-9_.-]{1,128}")
AGENT_NAME = re.compile(r"[A-Za-z0-9_.-]+")        # the agent type named by an `--agent` value is its leading run of name characters (`kernel-implement/e` of a `sed s///e` text is that type)


def _clip(s):
    """One clipped line of text from outside (a path, a command): whitespace collapsed, so a deny text or a row never gains a line."""
    return " ".join(str(s).split())[:TARGET_CLIP]


def _tool(payload):
    t = payload.get("tool_name") if isinstance(payload, dict) else None
    return t if isinstance(t, str) and t in TOOLS else None


def classify(payload):
    """The tool of a call this hook decides (one of `TOOLS`), else None (G01: a tool outside the matcher, or a payload that is no object)."""
    return _tool(payload)


def _input(payload):
    ti = payload.get("tool_input") if isinstance(payload, dict) else None
    return ti if isinstance(ti, dict) else {}


def usable_cwd(payload):
    """The payload `cwd` when it is a string of at most `PATH_MAX` characters, else None: a longer one is no directory (the operating system refuses it) and is never walked
    (the walk of a forged 800 KB cwd took 24 s, R2-B-6). `static_verdict` records the gap."""
    c = payload.get("cwd") if isinstance(payload, dict) else None
    return c if isinstance(c, str) and len(c) <= PATH_MAX else None


def _under(path, base):
    return path == base or path.startswith(base.rstrip(os.sep) + os.sep)


def _real(path):
    try:
        return os.path.realpath(path)
    except (OSError, ValueError, RuntimeError):
        return None


def _override_places(env=None):
    """`(key_file, counter_folder)` of the seal-key override mode (`CLAIM_AUDIT_SEAL_KEY_FILE` set), else None: the per-run key file and the `sessions` folder beside it, which holds
    the fail-open counters (`failopen_counter_path`, R1-ca4-1, R2-ca4r2-1). The ONE owner of what the override mode guards beyond the schema markers: `protected` reads it for the
    write tools and `bash_verdict` (`_override_markers`) for Bash. Total."""
    kp = L.key_path(env)
    if kp and (os.environ if env is None else env).get(L.KEY_FILE_ENV):
        return kp, os.path.join(os.path.dirname(kp), L.SESSION_KEY_DIR)
    return None


def _override_markers(env=None):
    """The extra Bash markers of the override mode (R2-ca4r2-1): the key file and the counter folder, each as written (when absolute) and as its realpath, without the leading
    slash, so a `rm`, redirect, `mv`, `cp`, `tee`, `truncate`, here-document or interpreter one-liner that names either is read by the same scan as `.laiath/.claim-audit` (the
    default mode needs none: its key folder holds the counter folder and is named by a schema marker). Empty outside the override mode. Total.

    Residual limit (accepted design limit): the scan reads the text of the command and folds its `..` and `./..` segments lexically (`_dotdot`), so three spellings hold no marker and are not caught: a name the shell builds at run time from parts that no single word or assignment names whole (a shell variable assembled across assignments, `a=/x; b=run; rm $a/$b/key`, or a command substitution, `rm $(echo /x)/run/key`; a variable that holds the whole folder path, `d=/x/run/sessions; rm $d/s1.f`, is denied because its assignment names the path); a path through a symlink (a symbolic link), because the fold is lexical and the shell resolves a `..` that follows a link physically (`rm /x/other/link/../key`); and a relative `..` that leaves a folder entered by a `cd` in the command or by the payload `cwd` (`cd /x/run/sub && rm ../key`, or `cwd` `/x/run/sub` with `rm ../key`), because the `cd` scan and the `cwd` scan do not cancel the leading `..` of what follows. A text guard cannot close these offline; revisit when a live run shows a counter reset through such a form (pinned by `test_rn1_rnca_3_variable_form_is_the_accepted_limit`, `test_rn2_rn2ca_2_symlink_and_relative_dotdot_forms_are_the_accepted_limit`)."""
    places = _override_places(env)
    out = []
    for p in places or ():
        for form in (p, _real(p)):
            if isinstance(form, str) and os.path.isabs(form) and "\0" not in form:
                m = _normal(form).strip("/")
                if m and m not in out:
                    out.append(m)
    return out


def protected(root, env=None):
    """The guarded places as `(rule, realpath, is_directory)`: the ledger directory, the kill-switch file, the directory of the seal key (absent
    when the schema names no key file), the claim-audit mode file. Total."""
    out = []
    for rule, p, d in (("ledger_path", L.ledger_dir(root), True),
                       ("kill_switch_file", os.path.join(root, ".laiath", ".claim-gates-off"), False)):
        r = _real(p)
        if r:
            out.append((rule, r, d))
    kp = L.guarded_key_path(env, root)
    if kp:
        over = bool((os.environ if env is None else env).get(L.KEY_FILE_ENV))          # a per-run key file (`CLAIM_AUDIT_SEAL_KEY_FILE`): that file is guarded, not the run directory it sits in
        r = _real(kp if over else os.path.dirname(kp))
        if r:
            out.append(("seal_key", r, not over))
        if over:                                                                         # R1-ca4-1: the fail-open counter folder (`failopen_counter_path`) is the `sessions` folder beside that key file, outside the guarded file: guarded too, so n cannot be written by a model (Bash: `_override_markers`, R2-ca4r2-1)
            c = _real(_override_places(env)[1])
            if c:
                out.append(("seal_key", c, True))
    r = _real(os.path.join(root, ".laiath", L.MODE_FILE))                               # the claim-audit mode file (user-written; agents never write it)
    if r:
        out.append(("mode_file", r, False))
    return out


def settings_dirs(root, env=None):
    """The realpaths of the directories whose `settings*.json` files are guarded (`settings_file`): `<root>/.claude` and `$HOME/.claude` (a settings `env` block reaches the hook
    process, so a write of the kill-switch name there is a bypass, R3-A-4). A directory that cannot be resolved is left out. Total."""
    out = []
    home = (env if isinstance(env, dict) else os.environ).get("HOME")
    for base in (root, home):
        if isinstance(base, str) and base and "\0" not in base:
            r = _real(os.path.join(base, ".claude"))
            if r and r not in out:
                out.append(r)
    return out


def _forms(target, env):
    """The readings of a write target: itself, and a leading `~` expanded (the write tools may or may not expand it: both are guarded)."""
    out = [target]
    if target.startswith("~"):
        home = (env if isinstance(env, dict) else os.environ).get("HOME")
        if target[1:2] in ("", "/") and isinstance(home, str) and home:
            out.append(home + target[1:])
        try:
            e = os.path.expanduser(target)
        except (OSError, ValueError, RuntimeError, KeyError):
            e = target
        if e != target and e not in out:
            out.append(e)
    return out


def _resolved(joined):
    """The realpaths a write to the absolute-or-joined path `joined` may land on: the path as written when it is at most `PATH_MAX` long, and its
    lexical normal form (`.`, `..` and `//` collapsed, linear) when that is at most `PATH_MAX`, so padding with `./` or `x/../` is no way past the
    cap. An empty list when both are too long: such a path cannot name a file (the caller records the unreadable field)."""
    out = []
    if len(joined) <= PATH_MAX:
        r = _real(joined)
        if r:
            out.append(r)
    n = os.path.normpath(joined)
    if n != joined and len(n) <= PATH_MAX:
        r = _real(n)
        if r:
            out.append(r)
    return out


def path_state(target, cwd, root, env=None):
    """`(state, rule)` of a write to `target`: `("hit", rule)` when it resolves (`os.path.realpath`, symlinks followed, a relative path against `cwd`
    else `root`, a leading `~` read both ways, `_resolved` for the length cap, compared without regard to case) to the ledger directory or below, the kill-switch file, the key
    directory or below, or a `settings*.json` file of `settings_dirs` (rule `settings_file`); `("unreadable", None)` when `target` is no string, is empty, holds a NUL, or a reading of it stays over `PATH_MAX` after
    the lexical cut; else `("none", None)`. Total."""
    try:
        if not isinstance(target, str) or not target or "\0" in target:
            return "unreadable", None
        base = cwd if isinstance(cwd, str) and os.path.isabs(cwd) else root
        if not isinstance(base, str) or "\0" in base:
            return "unreadable", None
        places = [(rule, p.lower(), is_dir) for rule, p, is_dir in protected(root, env)]
        sdirs = [d.lower() for d in settings_dirs(root, env)]
        readable = True
        for form in _forms(target, env):
            got = _resolved(os.path.join(base, form))
            readable = readable and bool(got)
            for cand in got:
                cand = cand.lower()                    # the Bash reader compares without regard to case; so do these rules (R3-B-2)
                for rule, p, is_dir in places:
                    if _under(cand, p) if is_dir else cand == p:
                        return "hit", rule
                if os.path.dirname(cand) in sdirs and fnmatch.fnmatchcase(os.path.basename(cand), SETTINGS_GLOB):
                    return "hit", "settings_file"
        return ("none" if readable else "unreadable"), None
    except (TypeError, ValueError, AttributeError, OSError):
        return "unreadable", None


def path_hit(target, cwd, root, env=None):
    """The rule (`ledger_path`, `kill_switch_file`, `seal_key`, `settings_file`) a write to `target` breaks, else None (see `path_state`, which also tells an unreadable
    target from one that hits nothing). Total."""
    return path_state(target, cwd, root, env)[1]


def split_command(cmd):
    """The segments of a Bash command as token lists (quotes removed), or None for an unterminated quote (the shell cannot run it). A segment ends at an
    unquoted `;`, `&`, `|`, newline, parenthesis or backquote; an unquoted `#` at the start of a word starts a comment. Linear; the approximation of the shell
    grammar is stated above (no here-documents, no `$'...'` escapes, no expansion)."""
    if not isinstance(cmd, str):
        return None
    segs, cur, tok, has, q = [], [], [], False, None
    i, n = 0, len(cmd)

    def flush():
        nonlocal tok, has
        if tok or has:
            cur.append("".join(tok))
        tok, has = [], False

    while i < n:
        c = cmd[i]
        if q == "'":
            if c == "'":
                q = None
            else:
                tok.append(c)
        elif q == '"':
            if c == '"':
                q = None
            elif c == "\\" and i + 1 < n and cmd[i + 1] in '"\\$`\n':
                i += 1
                if cmd[i] != "\n":
                    tok.append(cmd[i])
            else:
                tok.append(c)
        elif c in "'\"":
            q, has = c, True
        elif c == "\\":
            if i + 1 < n:
                i += 1
                if cmd[i] != "\n":
                    tok.append(cmd[i])
                    has = True
        elif c in " \t\r":
            flush()
        elif c in ";&|\n()`":
            flush()
            if cur:
                segs.append(cur)
            cur = []
        elif c == "#" and not tok and not has:
            while i + 1 < n and cmd[i + 1] != "\n":
                i += 1
        else:
            tok.append(c)
            has = True
        i += 1
    if q is not None:
        return None
    flush()
    if cur:
        segs.append(cur)
    return segs


def _joined(text):
    """`text` with every backslash-newline continuation removed, as the shell joins the lines before it reads a word (`.claim-\\<newline>ledger` is `.claim-ledger`)."""
    return text.replace("\\\r\n", "").replace("\\\n", "")


def _plain(text):
    """`text` joined (`_joined`) and without quotes and backslashes: `.claim-"ledger"`, `.claim-l''edger` and `.claim-\\ledger` read as the marker the shell runs."""
    return _joined(text).translate(UNQUOTE)


class _Over(Exception):
    """The work budget of a marker scan is spent (`_Budget.spend`)."""


class _Budget:
    """A deterministic work counter, not a clock: `spend(n)` takes `n` units and raises `_Over` once more than the units given were taken (R3-A-3, R3-B-3). One unit is about a microsecond."""

    def __init__(self, units):
        self.left = units

    def spend(self, n=1):
        self.left -= n
        if self.left < 0:
            raise _Over()


def _normal(text):
    """`text` with repeated slashes and `./` segments collapsed (`.laiath//./.claim-audit` is `.laiath/.claim-audit`). Linear (R3-A-1, R3-B-1)."""
    return SLASHES.sub("/", text)


DOTDOT_WORD = re.compile(r"(?<![^\s;&|()<>`=:])[^\s;&|()<>`=:]*?\.\.[^\s;&|()<>`=:]*")      # a path word of a command (a run of characters no shell delimiter splits: `WORD_SPLIT` without `/`) that holds `..`; the lookbehind starts a try only at a word start, so the search is linear


def _dotdot(text):
    """`text` with every `..` segment of each path word resolved lexically (`/x/run/../run/key` is `/x/run/key`; `./..` spellings too, after `_normal` dropped the `.` segments). A word
    without a `..` segment stays as written; a relative word keeps the leading `..` it cannot cancel. Linear (one pass over the words, one over the segments of a word). R1-rnca-3."""
    def fold(m):
        w = m.group(0)
        absolute, out = w.startswith("/"), []
        for c in w.split("/"):
            if c == ".." and out and out[-1] != "..":
                out.pop()
            elif c == ".." and absolute:
                continue
            elif c not in ("", ".") or c == "..":
                out.append(c)
        return ("/" if absolute else "") + "/".join(out) if (absolute or out) else "."
    return DOTDOT_WORD.sub(fold, text) if ".." in text else text


def _fold_variants(variants):
    """`variants` (the words one brace expansion stands for) plus the `..`-folded spelling of each that holds a `..` segment: braces can build the segment (`/x/run/{sub/..,s/..}/key`), which `_dotdot` of the command text never saw. R2-rn2ca-1. Linear."""
    return list(dict.fromkeys(list(variants) + [_dotdot(v) for v in variants if ".." in v]))


def _comps(path):
    """The components of a path word as the shell resolves them lexically: none empty (`a//b`) and no `.`."""
    return [c for c in path.split("/") if c not in ("", ".")]


def _brace_group(w, budget):
    """The leftmost innermost `{..}` group of `w` that holds a comma, else None. One linear pass over the groups (`BRACE_GROUP`), each charged to `budget`."""
    for m in BRACE_GROUP.finditer(w):
        if budget is not None:
            budget.spend()
        if "," in m.group(1):
            return m
    return None


def _brace_variants(word, budget=None):
    """The words `word` stands for after comma brace expansion (`.claim-{ledger,x}` is two words; nested braces too), or None when there would be more than
    `BRACE_MAX` of them (the parts of a group are counted before any word is built from them). Linear in the length of the word for each variant; `budget` is charged."""
    todo, out = [word], []
    while todo:
        w = todo.pop()
        m = _brace_group(w, budget)
        if m is None:
            out.append(w)
        else:
            parts = m.group(1).split(",")
            if len(todo) + len(out) + len(parts) > BRACE_MAX:
                return None
            if budget is not None:
                budget.spend(len(parts) + len(w) // 1024)
            todo.extend(w[:m.start()] + part + w[m.end():] for part in parts)
    return list(dict.fromkeys(out))


def _part_match(part, comp, budget=None):
    """Does the path component `comp` as written (it may hold glob characters) name the literal `part` once the shell has expanded it? Case is not compared (a
    case-insensitive file system names `.CLAIM-LEDGER` the same); a glob starting with `*` or `?` does not match a leading dot, one starting with `.` or `[` may.
    Charged to `budget`: 1 unit, and `GLOB_COST` more for a glob that reaches `fnmatch`."""
    p, c = part.lower(), comp.lower()
    if budget is not None:
        budget.spend()
    if not GLOB_RE.search(c):
        return p == c
    if len(c) > GLOB_WORD_MAX:                         # `fnmatch` is quadratic in a run of `[`: a longer glob component is not matched and names nothing (zero false positives)
        return False
    if not LITERAL.search(BRACKETS.sub("", c)):         # `*`, `?`, `[a-z]*`: no literal character, so no protected name in particular is named (`rm -rf *`)
        return False
    if p.startswith(".") and not c.startswith((".", "[")):
        return False
    if budget is not None:
        budget.spend(GLOB_COST)
    return fnmatch.fnmatchcase(p, c)


NEUTRAL = {ord(c): "\x01" for c in "*?[{"}          # a glob or brace character that the shell reads as quoted text: it cannot expand, so it is turned into a placeholder
SHELL_NAMES = ("sh", "bash", "dash", "zsh", "ksh", "ash")
SCRIPT_VERBS = ("sed", "awk", "gawk", "mawk", "nawk", "grep", "egrep", "fgrep", "rg", "perl")    # the first operand is a script or a pattern (text), not a path
EVAL_OPTS = ("-c", "-e", "-m", "-p", "--eval", "--command")                                        # `python -c`, `node -e`, `python -m`, `perl -e`: the next word is program text
WRAPPERS = ("env", "command", "time", "nohup", "sudo", "exec", "nice", "builtin", "timeout")
SEG_SPLIT = re.compile(r"([;&|\n()`]+)")
HEREDOC_OP = re.compile(r"<<(-?)[ \t]*(?:'([^'\n]*)'|\"([^\"\n]*)\"|\\?([A-Za-z_][\w.-]*))")
PREFIX_NAME = ".claim"                                  # the prefix rule below applies to the protected names that start with it (`.claim-ledger`, `.claim-gates-off`); other names keep the plain glob match
PREFIX_LEN = 6                                          # a glob word counts only when it carries the first `PREFIX_LEN` literal characters of the protected name (`.claim`)


def _heredoc_free(text):
    """`text` without the bodies (and delimiter lines) of its here-documents: a body is data fed to a program, never a word the shell expands. The body of a here-document
    fed to a shell (`bash <<'EOF'`) is kept: that shell runs it. Linear (one pass over the lines)."""
    if "<<" not in text:
        return text
    out, pending = [], []
    for line in text.split("\n"):
        if pending:
            delim, dash, keep = pending[0]
            if (line.strip("\t") if dash else line) == delim:
                pending.pop(0)
                continue
            if keep:
                out.append(line)
            continue
        out.append(line)
        shell = any(re.search(r"(?:^|[\s;&|(/])%s(?![\w-])" % n, line.split("<<", 1)[0]) for n in SHELL_NAMES)
        for m in HEREDOC_OP.finditer(line):
            pending.append((m.group(2) or m.group(3) or m.group(4) or "", m.group(1) == "-", shell))
    return "\n".join(out)


HEREDOC_DATA_OP = re.compile(r"(?<!<)<<(?!<)(-?)[ \t]*(?:('[^'\n]*')|\"([^\"\n]*)\"|\\?([A-Za-z_][\w.-]*))")      # a here-document operator, never the `<<<` here-string; group 2 is a single-quoted delimiter
BODY_RUNS = re.compile(r"\$\(|`")                                                  # what an unquoted here-document body still runs (a quoted delimiter expands nothing)
LAUNCH_FEEDERS = re.compile(r"(?<![\w.-])(?:%s)(?![\w-])|(?:^|[\s;&|(])\.[ \t]" % "|".join(FEEDERS + tuple(w for w in FEEDERS_CW if w.isalpha())))      # a word that makes a shell run the text it is fed (`| bash`, `eval`, `. /dev/stdin`, `at`)
LAUNCH_DYNAMIC = re.compile(r"(?:^|[|;&(])[ \t]*(?:(?:env|sudo|exec|command|nohup|time|nice|setsid)[ \t]+(?:-\S*[ \t]+)*)*[\"']*(?:\$[\w{(]|[^\s;|&()<>]*[*?\[])")      # a command word read at run time (`$SHELL`, `${SHELL}`, `/bin/ba?h`), at the start of a line or after `|`, `;`, `&`, `(` and the wrappers
HEREDOC_OPS_MAX = 64                                                                # more here-document operators than this and the text is scanned flat (a cost bound)


def _heredoc_op_live(prefix, earlier=""):
    """Can the `<<` that follows `prefix` (the text of its line before it) be a here-document operator and not text: not in a comment, not inside a quoted run? `earlier` is the text of
    the kept lines before this one: a quote opened there and still open counts. An open double quote counts only when a command substitution is open in it (`"$(cat <<'EOF'`); an
    open single quote or an apostrophe is read as text (fail closed: the body stays scanned)."""
    if re.search(r"(?:^|\s)#", prefix):
        return False
    plain = re.sub(r"\\.", "", earlier + "\n" + prefix if earlier else prefix)
    if plain.count("'") % 2:
        return False
    if plain.count('"') % 2:
        tail = plain[plain.rindex('"'):]
        return tail.count("(") > tail.count(")") or tail.count("`") % 2 == 1
    return True


def _launch_view(text):
    """`text` for the launch scan with the here-document bodies that are data dropped: the body of a quoted-delimiter here-document, or of an unquoted one that holds no `$(` or
    backtick, is fed to a program as its input (a script for `python3 -`, a commit message, a file written by `cat >`) and is never a command line of this call, whatever it
    quotes (the marker scan drops it the same way, `_heredoc_free`). An unclosed body ends at the end of the text, as the shell reads it. The text is returned as it is
    (every body stays scanned) when a word outside the bodies makes a shell run what it is fed (`cat <<EOF | bash`, `bash <<'EOF'`, `eval`, `xargs`, `ssh`, `. /dev/stdin`, `at`; the
    words are read with quotes and backslashes removed, `ba"s"h`), when the line of an operator runs a command word read at run time (`$SHELL`, `/bin/ba?h`), and when a `<<` is
    not surely an operator the shell reads (a delimiter followed by a word character, a backslash before it, an open `((`, a quote left open on an earlier line).
    Cost: at most `HEREDOC_OPS_MAX` operators are read, else the text is scanned flat; the work is linear in the text for each of them.
    These classes stay unread: a program that runs its own stdin (`python3 - <<'EOF'` with `os.system(..)` in the body), a file written by a body and run later by path
    (`./x.sh`, `python3 p.py`), a shell reached through a name the text defines elsewhere (a function, an alias, a fifo: `f() { $SHELL; }` then `cat <<'EOF' | f`), a shell consumer
    placed on the line after the here-document terminator, and a quote or arithmetic opened over several lines with interleaved quote kinds (its parity is read as closed or live wrongly)."""
    if "<<" not in text:
        return text
    out, body, queue, cur, dropped, op_lines, nops = [], [], [], None, False, [], 0

    def end_body():
        nonlocal body, dropped
        if cur[2] or not BODY_RUNS.search("\n".join(body)):
            dropped = True
            op_lines.append(cur[3])
        else:
            out.extend(body)
        body = []

    for line in text.split("\n"):
        if cur is not None:
            if (line.strip("\t") if cur[1] else line) == cur[0]:
                end_body()
                cur = queue.pop(0) if queue else None
            else:
                body.append(line)
            continue
        out.append(line)
        for m in HEREDOC_DATA_OP.finditer(line):
            nops += 1
            if nops > HEREDOC_OPS_MAX:
                return text
            prefix = line[:m.start()]
            after = line[m.end():m.end() + 1]
            if (after and not after.isspace() and after not in ";|&()<>") or prefix.endswith("\\") or prefix.count("((") > prefix.count("))"):
                continue
            if _heredoc_op_live(prefix, "\n".join(out[:-1])):
                queue.append((m.group(3) or m.group(4) or (m.group(2) or "")[1:-1], m.group(1) == "-", m.group(2) is not None or m.group(3) is not None, line))
        if queue:
            cur = queue.pop(0)
    if cur is not None:
        end_body()
    if not dropped:
        return text
    view = "\n".join(out)
    if LAUNCH_FEEDERS.search(_plain(view)) or any(LAUNCH_DYNAMIC.search(ln) for ln in op_lines):
        return text
    return view


def _quoted_data(m):
    """The unquoted text of a quoted or escaped run with its glob and brace characters turned into placeholders (quoted text is data: it cannot expand). A double-quoted run
    that holds `$(` or a backquote keeps its text, since that part runs."""
    s = m.group(0)
    if s[0] == "\\":
        return s[1:].translate(NEUTRAL)
    if s[0] == "'":
        return s[1:-1].translate(NEUTRAL)
    body = s[1:-1]
    if "$(" in body or "`" in body:
        return body
    return re.sub(r"\\([\s\S])", r"\1", body).translate(NEUTRAL)


LEAD_WORDS = ("if", "then", "else", "elif", "while", "until", "do", "{", "!")      # shell keywords after which the same segment goes on with a command (`do rm x`, `then python3 f.py flag S2`)


def _verb_index(words):
    """Index of the command word of `words`: past the leading shell keywords of `LEAD_WORDS` (`for a in x; do <cmd>; done` and `if c; then <cmd>` put the command in the segment of `do` / `then`:
    without the skip the write forms and the writer runs were read as the program `do`, the loop form), assignments and the wrappers of `WRAPPERS` and their options; None when there is none."""
    i = 0
    while i < len(words):
        w = words[i]
        if w in LEAD_WORDS and all(x in LEAD_WORDS for x in words[:i]):
            i += 1
            continue
        if ASSIGN_WORD.match(w) or os.path.basename(w) in WRAPPERS or (i and words[i - 1] in WRAPPERS and w.startswith("-")):
            i += 1
            continue
        return i
    return None


def _skip_operands(text):
    """`text` with the program text that a command takes as an operand blanked: the script or pattern of `sed`, `awk`, `grep`, `rg`, `perl` (the first operand that is no option,
    and the word after `-e`) and the word after `-c`, `-e`, `-m` of an interpreter. Such a word is read by the program, not expanded by the shell as a path. Linear."""
    parts = SEG_SPLIT.split(text)
    for k in range(0, len(parts), 2):
        words = parts[k].split()
        v = _verb_index(words)
        if v is None:
            continue
        verb = os.path.basename(words[v]).lower()
        blank = set()
        if verb in SCRIPT_VERBS:
            first = next((j for j in range(v + 1, len(words)) if not words[j].startswith("-")), None)
            if first is not None:
                blank.add(first)
            blank.update(j + 1 for j in range(v + 1, len(words) - 1) if words[j] in ("-e", "--expression", "--regexp"))
        elif PYTHON.fullmatch(verb) or verb in ("node", "nodejs", "ruby"):
            blank.update(j + 1 for j in range(v + 1, len(words) - 1) if words[j] in EVAL_OPTS)
        if blank:
            parts[k] = " ".join("" if j in blank else w for j, w in enumerate(words))
    return "".join(parts)


def _nested_shell_text(text):
    """The texts a shell of `text` runs from a quoted argument (`bash -c '..'`, `sh -c ".."`, `eval '..'`), one per such command, unquoted. Empty when the text cannot be tokenized."""
    segs = split_command(text)
    out = []
    for seg in segs or ():
        v = _verb_index(seg)
        if v is None:
            continue
        verb = os.path.basename(seg[v])
        if verb == "eval":
            out.append(" ".join(seg[v + 1:]))
        elif verb in SHELL_NAMES:
            for j in range(v + 1, len(seg) - 1):
                if seg[j].startswith("-") and not seg[j].startswith("--") and "c" in seg[j]:
                    out.append(seg[j + 1])
                    break
    return out


def _find_delete_words(text):
    """For a `find` command that deletes or runs a program on what it matches (`-delete`, `-exec`, `-execdir`, `-ok`, `-okdir`), its words with the quotes removed and the glob characters kept
    (`find .laiath -name '.claim-l*' -delete` expands the pattern itself, whatever the quoting), as extra text for the glob scan, each segment on a line of its own; empty otherwise. Linear."""
    if "find" not in text:
        return ""
    plain = ACTIVE.sub(lambda m: m.group(0)[1:-1] if m.group(0)[0] in "'\"" else m.group(0)[1:], text)
    out = []
    for seg in SEG_SPLIT.split(plain)[::2]:
        words = seg.split()
        v = _verb_index(words)
        if v is not None and os.path.basename(words[v]) == "find" and any(w in ("-delete", "-exec", "-execdir", "-ok", "-okdir") for w in words[v + 1:]):
            out.append(" ".join(words[v:]))
    return "\n" + "\n".join(out) if out else ""


def _command_level(text, depth=0):
    """The text of `text` that the shell reads as command words, for the glob scan: here-document bodies dropped, quoted and escaped runs turned to data (their glob characters become
    placeholders, so a word glued to a quoted run keeps its literal part), the script or pattern operand of `sed`, `awk`, `grep`, `perl` and the program text of `python -c` / `node -e`
    blanked, and the text a shell runs from a quoted argument (`bash -c '..'`, `eval`) added as a command of its own, to `NESTING_MAX` levels (deeper text is added raw, so a glob in it still counts). A glob in
    quoted text, a script body, a regex, a here-document or a commit message is data and decides nothing (a literal name is still found by the literal test, which reads every text)."""
    free = _heredoc_free(text)
    nested = _nested_shell_text(free) if "-c" in free or "eval" in free else []
    level = _skip_operands(ACTIVE.sub(_quoted_data, free)) + _find_delete_words(free)
    if not nested:
        return level
    extra = [(_command_level(n, depth + 1) if depth + 1 < NESTING_MAX else n) for n in nested]
    return level + "\n" + "\n".join(extra)


def _glob_part_match(part, comp, budget):
    """`_part_match` for a word of the glob scan: a component that holds a glob character must also carry, as its literal start, the first `PREFIX_LEN` characters of `part`
    (`.claim` of `.claim-ledger`), so `.*`, `.c*` and `.[a-z]*` name nothing in particular (a build flag, a clean-up word) and are no hit. A component without a glob character is compared whole."""
    c = comp.lower()
    if part.lower().startswith(PREFIX_NAME) and GLOB_RE.search(c) and len(c) <= GLOB_WORD_MAX and not re.sub(r"\[([^\]\[!^])\]", r"\1", c).startswith(part.lower()[:PREFIX_LEN]):
        budget.spend()
        return False
    return _part_match(part, comp, budget)


def _glob_marker(plain, markers, budget, lead=False):
    """The marker that a glob or brace expansion in `plain` can name (`rm -rf .laiath/.claim-*`, `.claim-l?dger`, `.claim-{ledger,x}`, `.laiath//.claim-a*`), else None;
    then the funnel `flag` subcommand named by a glob (`_funnel_glob`). A word with more than `BRACE_MAX` brace variants is reported as `brace expansion over cap`: what cannot
    be listed names no path, so `_names_operand` counts it as no match. Every step is charged to `budget` (`_Over` when it is spent). Variable assembly and a recursive delete of an ancestor directory are
    not read (DR-S6-24). With `lead` (a relative word of the write-operand reading of `_names_operand`, R3-R3-2; a rooted word and one that still holds `..` keep the any-depth match) a one-name marker matches only as the leading component or right after a leading `.laiath`, and a marker that starts with `.laiath` (`.laiath/.claim-audit`) only as the leading components:
    the same name in another folder (`build/.claim-l?dger`, `tests/x/.laiath/.claim-a*`) is no protected path."""
    targets = [(m, m.split("/")) for m in markers if not ENV_NAME.fullmatch(m)]
    if not GLOBCH.search(plain):
        return None
    words = WORD_SPLIT.split(plain)
    budget.spend(len(words) // 8)
    for word in words:
        if not word or not GLOBCH.search(word):
            continue
        budget.spend()
        variants = _brace_variants(word, budget)
        if variants is None:
            return "brace expansion over cap"
        for v in _fold_variants(variants):
            comps = _comps(v)
            for name, parts in targets:
                k = len(parts)
                starts = range(len(comps) - k + 1)
                if lead and k == 1:
                    starts = [i for i in starts if i == 0 or (i == 1 and comps[0].lower() == ".laiath")]
                elif lead and parts[0] == ".laiath":                 # `.laiath/.claim-audit`: the project's own, so `tests/fixtures/proj/.laiath/.claim-*` is another tree (R3-R3-2)
                    starts = [i for i in starts if i == 0]
                if any(all(_glob_part_match(p, c, budget) for p, c in zip(parts, comps[i:i + k])) for i in starts):
                    return name
    return _funnel_glob(plain, budget) or _funnel_glob(plain, budget, MODE_ARG, "mode", "claim_funnel mode")


def _funnel_glob(plain, budget, arg=None, word="flag", label="claim_funnel flag"):
    """`claim_funnel flag` when a glob or brace word that names the funnel script (`claim_f*.py`, `claim_{funnel,x}.py`) is directly followed by the word `flag` or `flag_off`
    on one line, else None or the over-cap name (the funnel takes its subcommand from its first argument only)."""
    arg = arg or FLAG_ARG
    if word not in plain or not GLOBCH.search(plain):
        return None
    names = (FUNNEL_NAME + ".py", FUNNEL_NAME)
    for line in plain.split("\n"):
        if word not in line:
            continue
        words = line.split()
        budget.spend(len(words) // 8 + 1)
        for a, b in zip(words, words[1:]):
            if not arg.match(b) or not GLOBCH.search(a):
                continue
            budget.spend()
            variants = _brace_variants(a, budget)
            if variants is None:
                return "brace expansion over cap"
            for v in _fold_variants(variants):
                comps = _comps(v)
                if comps and any(_part_match(n, comps[-1], budget) for n in names):
                    return label
    return None


def _rest_names(text, start, parts, budget):
    """Does a word of `text[start:]` name `parts` (the last components of a protected name) as its leading components, glob and brace read as the shell does? True, False, or the
    over-cap name for a word with more than `BRACE_MAX` brace variants."""
    words = WORD_SPLIT.split(text[start:])
    budget.spend(len(words) // 8 + 1)
    for w in words:
        if not w:
            continue
        budget.spend()
        variants = _brace_variants(w, budget) if "{" in w else [w]
        if variants is None:
            return "brace expansion over cap"
        for v in _fold_variants(variants):
            comps = _comps(v)
            if len(comps) >= len(parts) and all(_part_match(p, c, budget) for p, c in zip(parts, comps)):
                return True
    return False


def _cd_marker(text, markers, budget):
    """The protected name of several components (`.laiath/.claim-audit`) that `text` reaches by a directory change into its parent (`cd .laiath && rm -rf .claim-audit`,
    `pushd`, `git -C`, `--directory`) followed by the remaining components, else None (R3-A-1, R3-B-1). Every protected name of two or more components is read; the first
    directory change that fits is the one the rest is searched after, so the cost is one pass for each name and split, not one for each directory change."""
    multi = [(m, [p for p in m.split("/") if p]) for m in markers if not ENV_NAME.fullmatch(m)]
    multi = [(m, parts) for m, parts in multi if len(parts) > 1]
    if not multi:
        return None
    done = set()
    for m in CD_WORD.finditer(text):
        budget.spend()
        comps = _comps(m.group(1))
        for mi, (name, parts) in enumerate(multi):
            for k in range(1, len(parts)):
                if (mi, k) in done or len(comps) < k:
                    continue
                if all(_part_match(p, c, budget) for p, c in zip(parts[:k], comps[-k:])):
                    done.add((mi, k))
                    found = _rest_names(text, m.end(), parts[k:], budget)
                    if found:
                        return name if found is True else found
    return None


def _cwd_marker(cwd, text, markers, budget, root=None, env=None):
    """The protected name that a command reaches because of the directory it RUNS in (R4-K-2): the shell keeps its working directory between Bash calls, so after one allowed `cd`
    into a protected place a later `rm s1.jsonl` names no marker. The payload `cwd` is read as a `cd` before the command: the marker of the place when `cwd` resolves into the
    ledger directory, the key directory or the kill-switch file's place (`path_state`), else a protected name of several components whose parent is the `cwd` (its last components
    equal the leading components of the name) and that the command names next (`_rest_names`). None for no usable `cwd`. Charged to `budget`."""
    if not isinstance(cwd, str) or not cwd or "\0" in cwd or len(cwd) > PATH_MAX or not os.path.isabs(cwd) or not isinstance(root, str) or not root:
        return None
    rule = path_state(".", cwd, root, env)[1]
    if rule in CWD_MARKERS:
        return CWD_MARKERS[rule]
    multi = [(m, [p for p in m.split("/") if p]) for m in markers if not ENV_NAME.fullmatch(m)]
    multi = [(m, parts) for m, parts in multi if len(parts) > 1]
    for form in dict.fromkeys((cwd, _real(cwd) or cwd)):
        comps = [c.lower() for c in _comps(form)]
        for name, parts in multi:
            for k in range(1, len(parts)):
                budget.spend()
                if len(comps) >= k and comps[-k:] == [p.lower() for p in parts[:k]]:
                    found = _rest_names(text, 0, parts[k:], budget)
                    if found:
                        return name if found is True else found
    return None


def _funnel_flag(text):
    """Does `text` hold the funnel script name directly followed by the word `flag` or `flag_off` (`claim_funnel.py flag S1`, `-m claim_funnel flag`), or name the funnel and
    call `flag(` or `flag_off(` (its python API)? The funnel takes its subcommand from its FIRST argument only, so a `flag` word elsewhere in a command that names the script
    (`-k flag` of its test file) is no writer (R3-B-5, DR-S6-28). Linear."""
    return FUNNEL_FLAG.search(text) is not None or (FUNNEL_NAME in text and FLAG_CALL.search(text) is not None)


def _trusted(token, names):
    """Is `token` one of `names`, as a bare name or in a system directory (not `/tmp/x/cat`, not `./python3`)?"""
    d, b = os.path.split(token)
    return d in TRUSTED_DIRS and (b in names if isinstance(names, tuple) else bool(names.fullmatch(b)))


def _is_funnel_script(token, root, cwd):
    """Is `token` the project's own `.laiath/scripts/claim_funnel.py` (realpath equal), not any file of that name? False without a root."""
    if not isinstance(root, str) or not root or not isinstance(token, str) or len(token) > PATH_MAX or "\0" in token:
        return False
    base = cwd if isinstance(cwd, str) and os.path.isabs(cwd) else root
    want = _real(os.path.join(root, ".laiath", "scripts", "claim_funnel.py"))
    have = _real(os.path.join(base, token))
    return want is not None and want == have


def _funnel_ro(seg, root=None, cwd=None):
    """Is `seg` (tokens) a run of the project's `claim_funnel.py` that only reads: `python[3] [-I -S -u -B -E -s] <path>/claim_funnel.py [read subcommand |
    options]`, python in a system directory or a bare name, the script the real one (`_is_funnel_script`). The funnel takes its subcommand from the FIRST
    argument only (`claim_funnel.main`), so `--root x flag` is a report; anything else (including an unknown first argument) is not read-only here."""
    if not seg or not _trusted(seg[0], PYTHON):
        return False
    i = 1
    while i < len(seg) and seg[i] in PY_FLAGS_OK:
        i += 1
    if i >= len(seg) or not _is_funnel_script(seg[i], root, cwd):
        return False
    rest = seg[i + 1:]
    return not rest or rest[0].startswith("--") or rest[0] in FUNNEL_READ


FLAG_SLICE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,15}|\*")      # a slice id (`S2`), `off`, or the star of every slice
# A headless run is not given these two: an honoured S6 or `*` switch lets every call but a mode write through the integrity guard, so a headless
# switch of them would need no further record for the switch file, the ledger or the seal key.
HEADLESS_FLAG_REFUSED = ("S6", "*")
FLAG_MINUTES = re.compile(r"[0-9]{1,4}")
FLAG_CMD_MAX = 4096                                              # a longer command is no call of the form below
FLAG_OPTIONS = ("--minutes", "--reason", "--root")


def _shell_plain(text):
    """Does the shell run `text` as one plain command line, nothing hidden in it? Outside quotes there is no `<`, `>`, `$`, backquote, `;`, `&`, `|`, parenthesis, brace or newline;
    inside double quotes no `$` and no backquote (a single-quoted run is text); a backslash makes the next character plain; every quote is closed. Linear."""
    quote, i, n = None, 0, len(text)
    while i < n:
        c = text[i]
        if quote == "'":
            if c == "'":
                quote = None
        elif quote == '"':
            if c == "\\":
                i += 1
            elif c == '"':
                quote = None
            elif c in "$`":
                return False
        elif c == "\\":
            i += 1
        elif c in "'\"":
            quote = c
        elif c in "<>$`;&|(){}\n\r":
            return False
        i += 1
    return quote is None


def _headless_flag_call(command, root, cwd):
    """Is `command` in a headless run (`LAIATH_HEADLESS_GOAL=1`) exactly ONE simple command `python[3] [-I -S -u -B -E -s] <this project's claim_funnel.py> flag <slice>|off [<slice>]`
    followed by nothing but `--minutes N`, `--reason R` and `--root R`? `<slice>` is S0-S5 or S7: `S6` and `*` (HEADLESS_FLAG_REFUSED) are not allowed, while `flag off S6` and `flag off *`
    only remove a line and pass. That is the one way a headless run switches a gate off. A pipe, a redirect, `&&`, `;`, a substitution, a prefix
    word (an environment assignment, `env`, `sudo`, `bash -c`), a glob spelling of the script, a second command or any other token is not that form. False outside a headless run
    and without a project root. Total."""
    try:
        if os.environ.get("LAIATH_HEADLESS_GOAL") != "1" or not isinstance(command, str) or len(command) > FLAG_CMD_MAX:
            return False
        text = _joined(command).strip()
        if not _shell_plain(text):
            return False
        segs = split_command(text)
        if not segs or len(segs) != 1 or len(segs[0]) < 4 or not _trusted(segs[0][0], PYTHON):
            return False
        seg = segs[0]
        i = 1
        while i < len(seg) and seg[i] in PY_FLAGS_OK:
            i += 1
        if i + 2 >= len(seg) or not _is_funnel_script(seg[i], root, cwd) or seg[i + 1] != "flag":
            return False
        rest = seg[i + 2:]
        if FLAG_SLICE.fullmatch(rest[0]) is None:
            return False
        if rest[0].upper() in HEADLESS_FLAG_REFUSED:
            return False
        j = 1
        if rest[0] == "off" and j < len(rest) and FLAG_SLICE.fullmatch(rest[j]):
            j += 1
        while j < len(rest):
            if rest[j] not in FLAG_OPTIONS or j + 1 >= len(rest):
                return False
            if rest[j] == "--minutes" and FLAG_MINUTES.fullmatch(rest[j + 1]) is None:
                return False
            if rest[j] == "--root" and (not rest[j + 1] or "\0" in rest[j + 1]):
                return False
            j += 2
        return True
    except (TypeError, ValueError, AttributeError, OSError):
        return False


def _git_ro(seg):
    """Is `seg` a `git` run of a `GIT_RO` subcommand that writes no file: `git` bare or in a system directory, no `-c`, and no `--output` option (R3-A-2)."""
    if not _trusted(seg[0], ("git",)) or any(t.startswith("--output") for t in seg):
        return False
    sub = _git_sub(seg, 0)
    if sub == "submodule":                      # `git submodule status` prints the state of the submodules; `foreach`, `update` and the others run or write
        rest = seg[seg.index("submodule") + 1:]
        return bool(rest) and rest[0] == "status"
    return sub in GIT_RO


def _sed_ro(seg):
    """Is `seg` a `sed` that only prints a line range or a plain pattern (`sed -n 1,5p f`, `sed -n /x/p f`): every option from `SED_FLAGS_OK` only and a script of `SED_PRINT`, which
    holds no `e`, `w` or `r`? EVERY argument is read, not the leading ones: GNU sed permutes its options, so `-i`, `--in-place` and `-e 'w f'` after the script and the file still
    apply (`sed -n 1p f -i`, R4-K-1); only after a `--` is a word that starts with `-` a file."""
    script, ended = None, False
    for t in seg[1:]:
        if not ended and t == "--":
            ended = True
        elif not ended and t.startswith("-") and t != "-":
            if t not in SED_FLAGS_OK:
                return False
        elif script is None:
            if SED_PRINT.fullmatch(t) is None:
                return False
            script = t
    return script is not None


def _reader_ro(seg):
    """`rg` (no option that runs a program or a decompressor), `jq`, or `sed` printing a range: programs that read their files and write only to the output."""
    if _trusted(seg[0], ("jq",)):
        return True
    if _trusted(seg[0], ("rg",)):
        return not any(t.startswith(RG_EXEC) or (t.startswith("-") and not t.startswith("--") and "z" in t) for t in seg[1:])
    return _trusted(seg[0], ("sed",)) and _sed_ro(seg)


def _long_opt_ok(t, allowed):
    """An exact long option of `allowed`, with no `=value` (an abbreviation such as `--out` is not exact, so it never passes)."""
    return t in allowed


def _sort_ro(seg):
    """Is `seg` a `sort` that writes nothing: only the exact options of `SORT_SHORT_OK` / `SORT_LONG_OK` (no `-o`, `--output`, `--compress-program`, no value option; a `-k` or `-t` is a
    value and so not read-only either) and file operands; a word after `--` is a file."""
    for t in seg[1:]:
        if t == "--":
            return True
        if t.startswith("--"):
            if not _long_opt_ok(t, SORT_LONG_OK):
                return False
        elif t.startswith("-") and len(t) > 1:
            if any(ch not in SORT_SHORT_OK for ch in t[1:]):
                return False
    return True


def _uniq_ro(seg):
    """Is `seg` a `uniq` with at most one operand (`uniq [IN [OUT]]`: a second operand is the output file) and only the options of `UNIQ_SHORT_OK` / `UNIQ_LONG_OK`."""
    ops = 0
    for i, t in enumerate(seg[1:]):
        if t == "--":
            ops += len(seg) - 2 - i
            break
        if t.startswith("--"):
            if not _long_opt_ok(t, UNIQ_LONG_OK):
                return False
        elif t.startswith("-") and len(t) > 1:
            if any(ch not in UNIQ_SHORT_OK for ch in t[1:]):
                return False
        else:
            ops += 1
    return ops <= 1


def _bad_assign(word):
    name = word.split("=", 1)[0].upper()
    return name in ASSIGN_BAD_NAMES or name.startswith(ASSIGN_BAD_PREFIX)


def _assign_ro(seg):
    """Is every word of `seg` a plain `NAME=value` assignment of a name outside `ASSIGN_BAD` (the command substitutions in a value are judged apart, `NOT_RO`)? The marker
    check stays on the whole text, so an assignment that names a protected string is still a marker command."""
    return bool(seg) and all(ASSIGN_WORD.match(w) and not _bad_assign(w) for w in seg)


def _extra_ro(seg):
    if _assign_ro(seg):
        return True
    if _trusted(seg[0], ("sleep", "cut", "tr", "fold", "pwd", "id", "whoami", "uname")):
        return True
    if _trusted(seg[0], ("date",)):                    # a print-only program: `date` prints the time (only its set forms `-s`, `--set` change it)
        return not any(t == "--set" or t.startswith("--set=") or (t.startswith("-s") and not t.startswith("--")) for t in seg[1:])
    if _trusted(seg[0], ("hostname",)):                # `hostname` prints the name; an operand that is no option sets it
        return not any(not t.startswith("-") for t in seg[1:])
    if _trusted(seg[0], ("find",)):                    # DEF-R3A-4: `find` that only lists (no deletion, program run or file-writing action)
        return not any(t in FIND_WRITE for t in seg[1:])
    return (_trusted(seg[0], ("sort",)) and _sort_ro(seg)) or (_trusted(seg[0], ("uniq",)) and _uniq_ro(seg))


def _segment_ro(seg, root=None, cwd=None):
    if not seg:
        return True
    if seg[0] == "for":                                # DEF-R3A-4: `for NAME in WORDS` runs nothing itself (a `$(..)` in the words is judged apart, `NOT_RO`); `do` and `done` likewise
        return len(seg) >= 3 and seg[2] == "in"
    if seg[0] == "done":
        return len(seg) == 1
    if seg[0] == "do":
        return _segment_ro(seg[1:], root, cwd)
    return _trusted(seg[0], RO_PROGRAMS) or _git_ro(seg) or _reader_ro(seg) or _extra_ro(seg) or _funnel_ro(seg, root, cwd)


def ro_blocker(command, root=None, cwd=None):
    """Which part of a Bash command that names a protected string is not a read-only program or form, in a few words (CAND-10). Since the zero-false-positive policy this is
    NOT a deny reason (the deny is an explicit write form naming the marker, `bash_verdict`); it is kept for the observer record and the detail text. "" when the command is
    read-only or the cause is not one of those. Total."""
    if not isinstance(command, str):
        return ""
    if len(command) > PARSE_MAX:
        return "the command is longer than %d characters" % PARSE_MAX
    clean = HARMLESS_REDIR.sub(" ", _joined(command))
    active = _active_text(clean)
    if active is None:
        return "an unterminated quote"
    m = NOT_RO.search(active)
    if m:
        return "a redirection, backquote, `$(` or process substitution (`%s`)" % m.group(0)
    segs = split_command(clean)
    if segs is None:
        return "an unterminated quote"
    bad = next((sg for sg in segs if not _segment_ro(sg, root, cwd)), None)
    if bad is None:
        return ""
    return "`%s` is not a read-only program or form" % _clip(" ".join(bad[:3]))


def _active_text(text):
    """`text` with what the shell reads as quoted or escaped taken out, except a `$(` or a backquote inside double quotes (they run there): a `>` inside quotes is text,
    not a redirection (R3-A-2). None when a quote is left open. Linear."""
    def keep(m):
        s = m.group(0)
        if s[0] == '"':
            return " " + " ".join(DQ_ACTIVE.findall(re.sub(r"\\[\s\S]", "", s)))
        return " "
    out = ACTIVE.sub(keep, text)
    return None if ("'" in out or '"' in out) else out


def _marker_in(command, markers, cwd=None, root=None, env=None):
    """The protected string `command` names (literally, as a glob or brace expansion, through a `cd`, or through the payload `cwd`), `claim_funnel flag`, `OVER_BUDGET` when the scan
    spent its work budget, else None. `command` has its continuations joined (`_joined`)."""
    plain = _plain(command)
    nplain = _normal(plain)
    folded = _dotdot(nplain)                           # R1-rnca-3, R2-rn2ca-1: the `..` and `./..` spellings of a protected path (`/x/run/../run/key`) read as the path they name, in EVERY scan below, not only the literal test
    texts = list(dict.fromkeys((command, plain, nplain, folded)))
    low = [t.lower() for t in texts]
    marker = next((m for m in markers if any(m.lower() in t for t in low)), None)
    if marker is None and any(_funnel_flag(t) for t in low):
        marker = "claim_funnel flag"
    if marker is None and any(FUNNEL_MODE.search(t) is not None for t in low):
        marker = "claim_funnel mode"
    level = _normal(_command_level(_joined(command)))  # the glob scan reads command words only: no quoted text, here-document body or script operand (it is data, not a glob the shell expands)
    levels = {nplain: level, folded: _dotdot(level)}
    for scan in dict.fromkeys((nplain, folded)):       # the text as written first (what every earlier round read, so a read is refused no more than before), then the `..`-folded text (`rm /x/run/sub/../ke?`); each scan has its own budget
        if marker is not None:
            break
        budget = _Budget(SCAN_BUDGET)
        try:
            marker = _glob_marker(levels[scan], markers, budget) or _cd_marker(scan, markers, budget) or _cwd_marker(cwd, scan, markers, budget, root, env)
        except _Over:                                  # the scan spent its work budget: undecidable, so the command is allowed (the retired marker name stays for old callers; R3-A-3, R3-B-3)
            return OVER_BUDGET
    return marker


GROUP_OPEN = re.compile(r"(?:^|[\s;&|])\{\s")                                  # a `{ cmd; }` group (a `{` word followed by a blank)
WRITE_ALL = ("rm", "touch", "mkdir", "mv", "tee", "truncate")      # explicit write forms whose every operand is written, moved or removed
WRITE_DEST = ("cp", "install", "rsync", "ln")                      # explicit write forms whose destination operand is written (the sources are read)
BYPASS_FILE_RULE = "settings_file"


def _operands(words):
    """The words of `words` that are no option (a word after `--` is an operand)."""
    out, literal = [], False
    for w in words:
        if literal or not (w.startswith("-") and len(w) > 1):
            out.append(w)
        elif w == "--":
            literal = True
    return out


def _segment_write(seg):
    """`(form, operand words)` when the segment is one of the explicit write forms (`rm`, `touch`, `mkdir`, `mv`, `tee`, `truncate`, `cp`, `install`, `rsync`, `ln` with the
    operands it writes, `sed -i`, `dd of=`, `find -delete`), else None. An interpreter, a commit message, a reader and every other program are no write form. Linear."""
    v = _verb_index(seg)
    if v is None:
        return None
    verb, rest = os.path.basename(seg[v]), _without_input_redirects(seg[v + 1:])
    ops = _operands(rest)
    if verb in WRITE_ALL:
        return verb, ops
    if verb in WRITE_DEST:
        dest = [rest[j + 1] for j, w in enumerate(rest[:-1]) if w in ("-t", "--target-directory")] + [w.split("=", 1)[1] for w in rest if w.startswith("--target-directory=")]
        return verb, dest or (ops[-1:] if len(ops) > 1 else [])
    opts = rest[:rest.index("--")] if "--" in rest else rest              # after a `--` every word is a file, `-i` included
    if verb == "sed" and any((w.startswith("-") and not w.startswith("--") and "i" in w[1:]) or w.startswith("--in-place") for w in opts):
        skip = {j + 1 for j, w in enumerate(rest[:-1]) if w in ("-e", "-f", "--expression", "--file")}
        files = [w for j, w in enumerate(rest) if j not in skip and not (w.startswith("-") and len(w) > 1)]
        return "sed -i", (files if skip or any(w.startswith("--expression=") or w.startswith("--file=") for w in rest) else files[1:])
    if verb == "dd":
        return "dd of=", [w[3:] for w in rest if w.startswith("of=")]
    if verb == "find" and "-delete" in rest:
        return "find -delete", _find_roots(rest) + _find_names(rest)
    return None


def _without_input_redirects(words):
    """`words` without the input redirections (`< f`, `<f`, `<< w`, `<<< w`): the word after them is read, never written (R2-R2-14). Linear."""
    out, skip = [], False
    for w in words:
        if skip:
            skip = False
        elif w in ("<", "<<", "<<<"):
            skip = True
        elif not w.startswith("<"):
            out.append(w)
    return out


def _find_names(words):
    """The `-name` / `-iname` values of a `find ... -delete` expression that is a plain conjunction (no `-prune`, `-o`, `-or`, `!`, `-not`, `(`): it deletes what that name matches under the
    starting points, so the value is read as an operand (`find .laiath -name '.claim-l*' -delete`). With any of those words the expression may skip the named entry: no value counts (R2-R2-12). Linear."""
    if any(w in ("-prune", "-o", "-or", "!", "-not", "(", "\\(") for w in words):
        return []
    return [words[j + 1] for j, w in enumerate(words[:-1]) if w in ("-name", "-iname")]


def _find_roots(words):
    """The starting points of a `find` command: the words before its first expression word (a word that starts with `-`, or is `!`, `(` or `)`), after the leading `-H`, `-L`, `-P`
    and `-D x` options. A predicate value (`-path ./x`, `-newer f`) is no deleted path (R2-R2-12). Linear."""
    out, i, n = [], 0, len(words)
    while i < n and words[i] in ("-H", "-L", "-P", "-D", "-O0", "-O1", "-O2", "-O3"):
        i += 2 if words[i] == "-D" else 1
    while i < n and not words[i].startswith("-") and words[i] not in ("!", "(", ")"):
        out.append(words[i])
        i += 1
    return out


def _read_word(text, i):
    """`(word, end)`: the shell word of `text` from `i` with its quotes and backslashes removed; it ends at an unquoted blank or one of `;&|()<>`. Linear."""
    n, out = len(text), []
    while i < n:
        c = text[i]
        if c == "\\":
            if i + 1 < n and text[i + 1] != "\n":
                out.append(text[i + 1])
            i += 2
        elif c in "'\"":
            j = i + 1
            while j < n and text[j] != c:
                if c == '"' and text[j] == "\\" and j + 1 < n:
                    j += 1
                out.append(text[j])
                j += 1
            i = j + 1
        elif c in " \t\r\n;&|()<>":
            break
        else:
            out.append(c)
            i += 1
    return "".join(out), i


def _redirect_targets(text):
    """The words an unquoted output redirection (`>`, `>>`, `>|`, `&>`, `>&file`) of `text` writes to, in order; `>&2`, `>&-` (a descriptor copy), `>(..)` and a `>` in quoted text or in a
    comment are none. Linear."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\":
            i += 2
        elif c in "'\"":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if (c == '"' and text[j] == "\\") else 1
            i = j + 1
        elif c == "#" and (i == 0 or text[i - 1] in " \t\n;&|()"):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif c == ">":
            if text[i + 1:i + 2] == "(":
                i += 2
                continue
            j, amp = i + 1, False
            if text[j:j + 1] in (">", "|"):
                j += 1
            elif text[j:j + 1] == "&":
                j, amp = j + 1, True
            while j < n and text[j] in " \t":
                j += 1
            word, j = _read_word(text, j)
            if word and not (amp and (word.isdigit() or word == "-")):
                out.append(word)
            i = max(j, i + 1)
        else:
            i += 1
    return out


def _names_operand(word, markers, vcwd, lex, root, env, bypass):
    """The protected string the operand `word` of an explicit write form literally names, else None: a relative word whose leading components are a one-name marker (`.claim-ledger`, `.laiath/.claim-ledger`;
    R3-R3-2: the same name deeper in a relative word, `tests/x/.laiath/.claim-ledger`, is another tree and names nothing) or a path whose components include a several-component marker
    (`.laiath/.claim-audit`; read with repeated slashes, `./`, `..` and case folded, and joined to the directory of an earlier `cd`, `lex`), a path that resolves into the ledger directory, the kill-switch file or the key
    directory against `vcwd` (`path_state`; a settings file only when the command also names a bypass variable, `bypass`), or a glob word that carries the protected prefix (`_glob_marker`). A word
    whose glob cannot be listed or whose scan spends its budget names nothing (undecidable: allowed). Total."""
    if not word or "\0" in word or len(word) > PATH_MAX:
        return None
    spellings = [word] + ([os.path.join(lex, word)] if lex else [])
    if "\\" in word:                                   # R2-R2-4: the Windows spelling `.laiath\.claim-ledger\s1.jsonl` reads like the slash one (the other gate reads it so)
        spellings.append(word.replace("\\", "/"))
    paths = [m for m in markers if not ENV_NAME.fullmatch(m)]
    for s in spellings:
        rooted = s.startswith(("/", "~")) or bool(re.match(r"[A-Za-z]:[\\/]", s))
        low = _dotdot(_normal(s)).lower()
        parts = [c for c in low.split("/") if c]
        for m in paths:
            if "/" not in m:
                # R2-R2-13, R3-R3-2: a one-name marker (`.claim-ledger`, `.claim-gates-off`) names a protected path by its text only as the project's own: a relative word that starts with it or with
                # `.laiath/` (the project's `.laiath`, read from the project directory or from an earlier `cd` into it); a rooted word and a word that reaches the name through another folder
                # (`tests/fixtures/proj/.laiath/.claim-ledger`, `build/.claim-ledger`) are judged by `path_state` alone (resolved against `vcwd`): the same name in another tree is no protected path.
                if rooted or not (parts[:1] == [m.lower()] or parts[:2] == [".laiath", m.lower()]):
                    continue
            if re.search(r"(?:^|/)%s(?:/|$)" % re.escape(m.lower()), low):
                return m
    state, rule = path_state(word, vcwd, root, env)
    if state == "hit":
        if rule in CWD_MARKERS:
            return CWD_MARKERS[rule]
        if rule == BYPASS_FILE_RULE and bypass:
            return bypass
    for s in spellings:
        if GLOBCH.search(s):
            try:
                rel = not (s.startswith(("/", "~")) or re.match(r"[A-Za-z]:[\\/]", s)) and ".." not in _dotdot(_normal(s)).split("/")     # R3-R3-2: only a relative word that is resolved lexically is read as the project's own
                m = _glob_marker(_dotdot(_normal(s)) if rel else _normal(s), markers, _Budget(SCAN_BUDGET), lead=rel)
            except _Over:
                m = None
            if m and m not in ("brace expansion over cap", "claim_funnel flag", "claim_funnel mode"):
                return m
    return None


def _funnel_flag_segment(seg):
    return _funnel_sub_segment(seg, FLAG_ARG, "flag", "claim_funnel flag")


def _funnel_mode_segment(seg, query_ok=True):
    """Is the segment a run of the mode writer: `claim_funnel[.py] mode ..` (read like `_funnel_flag_segment`)? The query form (`_mode_query`) is no run of the writer, unless
    `query_ok` is False (the command holds a backtick: its split leaves the substitution words in a segment of their own)."""
    return _funnel_sub_segment(seg, MODE_ARG, "mode", "claim_funnel mode", query_ok)


MODE_QUERY_WORD = re.compile(r"--[A-Za-z][\w-]*(?:=[\w./:@+-]*)?|[0-9]?>{1,2}(?:&[0-9]|/dev/null)?")      # an option word, and a fd redirection (`2>`, `>/dev/null`; a redirect target is judged by the redirect scan)
PLAIN_VALUE = re.compile(r"[\w./:@+-]+")
FD_DUP = re.compile(r"[0-9]*[<>]&[^\s;|&()<>]+")      # a fd redirection whose `&` is joined to its word (`2>&1`, `>&2`, `>&-`, `>&$x`, `>&file`)


def _mode_query(rest):
    """Are the words `rest` after `claim_funnel.py mode` the read-only query (HG-239)? The writer takes `mode off|full|unset`; with no such positional word it only prints the mode
    (`claim_funnel.py:2329-2337`). The query is allowed when every word is an option, the plain value of `--root`, or a redirection word; any other word (a positional value, a `$var`,
    a glob, a substitution) may be the value to write and keeps the deny."""
    i = 0
    while i < len(rest):
        w = rest[i]
        if w == "--root":
            if i + 1 >= len(rest) or not PLAIN_VALUE.fullmatch(rest[i + 1]):
                return False
            i += 2
            continue
        if not MODE_QUERY_WORD.fullmatch(w):
            return False
        i += 1
    return True


def _funnel_sub_segment(seg, arg, word, label, query_ok=True):
    """Is the segment a run of the kill-switch writer: `[python ..] claim_funnel[.py] flag|flag_off` (or `-m claim_funnel flag`), the script name directly followed by the subcommand, a name
    or the subcommand read through a glob or brace too? The python API inside `python -c` program text is judged by `_funnel_api_segment`, not here.
    The python option loop skips the argument word of `-X`, `-W` and `--check-hash-based-pycs` (`PY_OPT_WITH_ARG`)."""
    v = _verb_index(seg)
    if v is None:
        return False
    words = seg[v:]
    if PYTHON.fullmatch(os.path.basename(words[0])):
        j = 1
        while j < len(words) and words[j].startswith("-") and words[j] != "-m":
            j += 2 if words[j] in PY_OPT_WITH_ARG else 1
        if j < len(words) and words[j] == "-m":
            j += 1
        words = words[j:]
    if len(words) < 2:
        return False
    name, sub = os.path.basename(words[0]), words[1]
    if re.fullmatch(FUNNEL_NAME + r"(?:\.py)?", name) and arg.fullmatch(sub):
        return not (word == "mode" and query_ok and _mode_query(words[2:]))
    if GLOBCH.search(name):
        try:
            return _funnel_glob(" ".join(words[:2]), _Budget(SCAN_BUDGET), arg, word, label) == label
        except _Over:
            return False
    return False


FLAG_API_NAMES = frozenset(("flag", "flag_off"))          # the python API of the kill-switch writer in `claim_funnel` (`kill_switch_write` of `_claim_ledger` is judged by name alone)


def _python_program(seg):
    """The program text of the segment `python[3] [options] -c <program>` (an attached `-Ic` counts), else None."""
    v = _verb_index(seg)
    if v is None:
        return None
    words = seg[v:]
    if not PYTHON.fullmatch(os.path.basename(words[0])):
        return None
    j = 1
    while j < len(words) and words[j].startswith("-"):
        w = words[j]
        if w == "-c" or re.fullmatch(r"-[A-Za-z]+c", w):
            return words[j + 1] if j + 1 < len(words) else None
        j += 2 if w in PY_OPT_WITH_ARG else 1
    return None


def _funnel_api_segment(seg):
    """Is the segment a `python -c` program that CALLS the kill-switch writer API (`claim_funnel.flag(..)`, `c.flag_off(..)`, `from claim_funnel import flag; flag(..)`, `kill_switch_write(..)`)?
    A call of the parsed program counts, not a string that mentions the name (a program that only prints or reads it is allowed); a program that does not parse is read as text (`_funnel_flag`
    or a `kill_switch_write(` call). Residual: a name built at run time (`getattr`, `importlib` on a computed name) is not seen."""
    prog = _python_program(seg)
    if not prog or ("claim_funnel" not in prog and "kill_switch_write" not in prog):
        return False
    try:
        tree = ast.parse(prog)
    except (SyntaxError, ValueError, RecursionError):
        return _funnel_flag(prog) or re.search(r"\bkill_switch_write[ \t]*\(", prog) is not None
    try:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
                if name == "kill_switch_write" or (name in FLAG_API_NAMES and FUNNEL_NAME in prog):
                    return True
    except RecursionError:
        return True
    return False


APPROVAL_SCRIPT = "claim-bypass-approval.py"
GLOB_LITERAL_MIN = 6                                  # literal characters a glob word must keep to count as naming the approval script
PY_OPT_WITH_ARG = ("-X", "-W", "--check-hash-based-pycs")   # python options whose next word is their argument (attached `-Xutf8` starts with `-` already)


INERT_APPROVAL_RE = re.compile(
    r"""(?:^|(?<=[;&|(\n]))[ \t]*(?:echo|printf)[ \t]+(?:-n[ \t]+)?(['"])\{\}\1[ \t]*\|[ \t]*(?:python3?[ \t]+)?(?:-[IsSuEBq]+[ \t]+)*[^\s;&|<>'"$`()]*claim-bypass-approval\.py[ \t]*(?=$|[;&|\n])""")


def _approval_segment(seg):
    """Is the segment an executed run of the approval hook: `[python[3] [options]] <path>/claim-bypass-approval.py [args]` (any argument or stdin redirect)? Execution form only: a read
    of the file (`cat`, `grep`, `sed -n`), a commit message or a quoted mention has another command word. The python API of the approval hook (`-c` program text) is no write form (stated residual).
    The python option loop skips the argument word of `-X`, `-W` and `--check-hash-based-pycs` (`PY_OPT_WITH_ARG`); a glob name matching the script (`claim-bypass-appr*.py`) counts."""
    v = _verb_index(seg)
    if v is None:
        return False
    words = seg[v:]
    if PYTHON.fullmatch(os.path.basename(words[0])):
        j = 1
        while j < len(words) and words[j].startswith("-") and words[j] not in ("-c", "-m"):
            j += 2 if words[j] in PY_OPT_WITH_ARG else 1
        words = words[j:]
        if not words:
            return False
    name = os.path.basename(words[0])
    if name == APPROVAL_SCRIPT:
        return True
    # A glob word names the script only when it keeps >= GLOB_LITERAL_MIN literal characters of it: a bare `*` (the default arm `*) ..;;` of a shell `case`), `*.py` or `?*` fnmatch-match
    # the script name but name no script (Two debug status-poll loops were denied for the `*)` arm of a `case`).
    literal = len(GLOBCH.sub("", name))
    return bool(GLOBCH.search(name) and literal >= GLOB_LITERAL_MIN and fnmatch.fnmatchcase(APPROVAL_SCRIPT, name))


def _holds_key_dir(word, vcwd, root, env):
    """True when the operand `word` resolves to the directory that directly holds the seal key directory (`<root>/.laiath` for `<root>/.laiath/.claim-audit`): its removal removes the key. `~`, the project root
    and every other ancestor stay allowed (a recursive delete of the home or the project is no write form that names the key). Total."""
    try:
        if not word or "\0" in word or len(word) > PATH_MAX or not isinstance(vcwd, str):
            return False
        holders = [os.path.dirname(p.lower()) for rule, p, d in protected(root, env) if rule == "seal_key" and d]
        for form in _forms(word, env):
            for cand in _resolved(os.path.join(vcwd, form)):
                if cand.lower().rstrip("/") in holders:
                    return True
    except (TypeError, ValueError, AttributeError, OSError):
        pass
    return False


def _write_hit(command, markers, root, cwd, env, depth=0):
    """`(marker, form)` of the first explicit write form of `command` whose operand literally names a protected string, else None. The forms: an output redirection (`>`, `>>`, `&>`, `>|`, `tee`),
    `sed -i`, `cp`, `mv`, `rm`, `truncate`, `dd of=`, `touch`, `mkdir`, `install`, `rsync`, `ln`, `find -delete`, the run of the kill-switch writer `claim_funnel.py flag`, and the same forms inside
    the text of `bash -c '..'`, `sh -c`, `eval` (to `NESTING_MAX` levels). An operand is read as `_names_operand` reads it, against the payload `cwd` moved by each earlier `cd`/`pushd` of the command.
    The text of a command (a commit message, a heredoc body, a quoted argument, an interpreter program, an echo), a reader and a variable assembly are no form: they are allowed and the
    gate records nothing more (zero false positives). Linear in the command (the glob test of one operand is budgeted)."""
    text = _heredoc_free(command)
    if depth == 0 and len(text) > PARSE_MAX:             # R2-R2-3, R2-R2-15: the leading window is judged like any command, the rest is allowed (a size is no deny reason)
        text = text[:PARSE_MAX]
        cut = max(text.rfind(c) for c in " \t\r\n;&|")
        text = text[:cut] if cut > 0 else text
    bypass = next((n for n in BYPASS_NAMES if n in text), None)
    base = cwd if isinstance(cwd, str) and os.path.isabs(cwd) else root
    vcwd = base if isinstance(base, str) else None
    lex, track = "", not (any(c in text for c in "()`") or GROUP_OPEN.search(text))  # R2-R2-11: a subshell, a `{ ..; }` group or a substitution keeps its `cd` to itself; the lexical order of `cd` cannot be told: no tracking (a brace word `x{a,b}` is no group)
    segs = split_command(text)
    # `split_command` ends a segment at the `&` of `2>&1` and `&>`, which would leave the value of `claim_funnel.py mode 2>&1 off` in a segment of its own: read the mode
    # run once more over the text with a fd duplication cut out and `&>` read as `>`.
    mtext = FD_DUP.sub(" ", text.replace("&>>", ">").replace("&>", ">"))
    mode_hit = any(_funnel_mode_segment(s, "`" not in text) for s in split_command(mtext) or ())
    # `echo '{}' | python <path>/claim-bypass-approval.py` is the inert smoke check of the hook (an empty payload approves nothing: main() returns on it): when every run of the
    # approval hook in the command is of that exact form, none is a write form. One run of another form (an argument, a redirected stdin, a different payload) keeps all denied.
    n_approval = sum(1 for sg in segs or () if _verb_index(sg) is not None and _approval_segment(sg))
    rest = split_command(INERT_APPROVAL_RE.sub(" ", text))      # the command with the inert forms cut out (a quoted decoy of the form cuts out too and leaves the real run)
    inert_approval = n_approval > 0 and not any(_verb_index(sg) is not None and _approval_segment(sg) for sg in rest or ())
    for seg in segs or ():
        v = _verb_index(seg)
        if v is None:
            continue
        verb = os.path.basename(seg[v])
        if verb in ("cd", "pushd", "popd"):
            d = next(iter(_operands(seg[v + 1:])), None)
            if not track:
                pass
            elif verb == "popd" or not d or "$" in d or d == "-":      # back to an unknown place: the payload `cwd` again (undecidable moves are allowed)
                lex, vcwd = "", (base if isinstance(base, str) else None)
            else:
                d = os.path.expanduser(d)
                lex = os.path.normpath(os.path.join(lex, d)) if lex else os.path.normpath(d)
                vcwd = os.path.normpath(os.path.join(vcwd, d)) if vcwd else None
            continue
        if _funnel_flag_segment(seg) or _funnel_api_segment(seg):
            return "claim_funnel flag", "claim_funnel flag"
        if _funnel_mode_segment(seg, "`" not in text):
            return "claim_funnel mode", "claim_funnel mode"
        if not inert_approval and _approval_segment(seg):
            return "claim-bypass-approval", "claim-bypass-approval"
        got = _segment_write(seg)
        for w in got[1] if got else ():
            m = _names_operand(w, markers, vcwd, lex, root, env, bypass)
            if m:
                return m, got[0]
        if got and got[0] in ("rm", "mv"):               # R2-R2-6: removing the directory that holds the key directory (`rm -rf .laiath`) removes the key with it
            for w in got[1][:-1] if got[0] == "mv" else got[1]:
                if _holds_key_dir(w, vcwd, root, env):
                    return CWD_MARKERS["seal_key"], got[0]
    if mode_hit:
        return "claim_funnel mode", "claim_funnel mode"
    for w in _redirect_targets(text):                      # a redirect belongs to no tracked place: read against the payload `cwd` (R2-R2-11)
        m = _names_operand(w, markers, base if isinstance(base, str) else None, "", root, env, bypass)
        if m:
            return m, "redirect"
    if depth + 1 < NESTING_MAX:
        for nested in _nested_shell_text(text):
            got = _write_hit(nested, markers, root, cwd, env, depth + 1)
            if got:
                return got
    return None


def bash_verdict(command, root=None, cwd=None, env=None):
    """`{marker, ro}` of a Bash command: `marker` the protected string (or `claim_funnel flag`) that an explicit write form of the command literally names (`_write_hit`), else None; `ro` is
    `marker is None`: the command writes no protected path. Policy (the user's: a protection gate has the lowest priority and zero false positives): the deny reason is an explicit write form
    (output redirection, `tee`, `sed -i`, `cp`, `mv`, `rm`, `truncate`, `dd of=`, and the accepted extra writers `touch`, `mkdir`, `install`, `rsync`, `ln`, `find -delete`) whose operand literally
    names the protected path (read with repeated slashes, `./`, `..`, case, `~`, symlinks, the payload `cwd` and an earlier `cd`), or a run of `claim_funnel.py flag`. A command that only names a protected
    string (a commit message, a heredoc body, a quoted argument, an interpreter program, a reader, a checksum, an environment assignment of a bypass variable) is allowed. In a headless run
    (`LAIATH_HEADLESS_GOAL=1`) the run of `claim_funnel.py flag` is also allowed when the command is exactly that one simple command (`_headless_flag_call`); the other markers and spellings stay denied. A scan that spends its
    budget and a glob that cannot be listed are allowed; a command over `PARSE_MAX` is judged over its leading window and never denies by size. Total over any string."""
    if not isinstance(command, str):
        return {"marker": None, "ro": True}
    command = _joined(command)
    markers = [m for m in S.as_list(S.integrity().get("protected")) if isinstance(m, str) and m] + _override_markers(env)       # R2-ca4r2-1: the override mode's key file and counter folder read like the key folder
    hit = _write_hit(command, markers, root, cwd, env)
    if hit and hit[0] == "claim_funnel flag" and _headless_flag_call(command, root, cwd):      # the one headless exemption: no other marker and no other spelling of the writer is lifted
        hit = None
    return {"marker": hit[0] if hit else None, "ro": hit is None}


def _command_index(seg):
    """Index of the command word of a segment: past shell keywords (`then`, `do`, `{`, `!`...) and assignments; None when there is none."""
    i = 0
    while i < len(seg) and (seg[i] in KEYWORDS or ASSIGN.match(seg[i])):
        i += 1
    return i if i < len(seg) else None


def _agent_launches(rest, out):
    """Append `(type, rest)` for each guarded type named by `--agent <type>` or `--agent=<type>` in the arguments `rest` of one command (once per type:
    the header check below runs once per launch, so a line of repeated flags costs no more than one)."""
    guarded = S.schema()["guarded_downstream_set"]
    seen = set()
    for j, t in enumerate(rest):
        val = t[len("--agent="):] if t.startswith("--agent=") else (rest[j + 1] if t == "--agent" and j + 1 < len(rest) else None)
        m = AGENT_NAME.match(val) if isinstance(val, str) else None
        name = m.group(0) if m else None
        if name in guarded and name not in seen:
            seen.add(name)
            out.append((name, rest))


class _Found(list):
    """The launches of a command in order, each `(type, tokens)`. `unparsed` is True when some text of it could not be read as commands (an unclosable quote, a
    command over `PARSE_MAX`, text nested deeper than `NESTING_MAX`) and was scanned flat instead: the static verdict records that as a gap when no launch was found."""
    unparsed = False


def _flat_launches(text):
    """`(type, [])` for each guarded `--agent <type>` of a text read as one flat string (a command over `PARSE_MAX`, text nested deeper than `NESTING_MAX`, text the
    quote scanner cannot close; `text` is already plain): one per type and with no tokens, so no header and no standing can be found in it."""
    guarded = S.schema()["guarded_downstream_set"]
    found = dict.fromkeys(m.group(1) for m in AGENT_FLAT.finditer(text) if m.group(1) in guarded)
    return [(t, []) for t in found]


def _hot(text, segs):
    """Can a program of `text` hand its output to a shell as commands: any command or process substitution, or a word that makes a shell run text (`FEEDERS`: a pipe
    into `bash`, `eval`, `xargs`, `ssh`)? Then no program of the text is inert (R2-A-3, R2-B-4). A false `hot` only matters to a command that holds `--agent <guarded type>`."""
    if SUBST.search(text):
        return True
    for seg in segs:
        c = _command_index(seg)
        if c is not None and os.path.basename(seg[c]) in FEEDERS_CW:
            return True
        if any(os.path.basename(w) in FEEDERS for w in seg):
            return True
    return False


def _git_sub(seg, c):
    """The subcommand of the `git` segment `seg` (command word at `c`), None when there is none or a `-c`/`--config-env`/`--exec-path` comes before it (an alias or a config value can run text)."""
    i = c + 1
    while i < len(seg) and seg[i].startswith("-"):
        if seg[i].startswith(("-c", "--config-env", "--exec-path")):
            return None
        i += 2 if seg[i] in GIT_VALUE_OPTS else 1
    return seg[i] if i < len(seg) else None


def _git_text(seg, c):
    """Is the `git` segment `seg` (command word at `c`) a subcommand of `GIT_TEXT` with no `-c`/`--config-env`/`--exec-path` before it, so no argument of it is run?"""
    return _git_sub(seg, c) in GIT_TEXT


def _text_launches(text, depth, out, prose=False):
    """The launches in `text` read as a command at nesting `depth`. Text that cannot be read (an unclosable quote the shell may still run: a here-document body with an
    apostrophe, `$'..'`, `${x:-'}`; or nested deeper than `NESTING_MAX`) is scanned flat, never read as no launch, and marks `out.unparsed`."""
    text = _joined(text)
    segs = split_command(text) if depth <= NESTING_MAX else None
    if segs is None:
        out.unparsed = True
        out.extend(_flat_launches(_plain(text)))
        return
    hot = _hot(text, segs)
    for seg in segs:
        _seg_launches(seg, depth, out, hot, prose)


TEXT_OPTIONS = ("reason", "observed", "cause", "evidence", "escalation-evidence", "subject", "note", "notes", "text", "title", "why", "workaround", "lesson", "summary",
                "message", "msg", "description", "comment", "body", "excerpt", "intent", "instruction", "proposal", "revisit-trigger", "trigger", "no-pipeline-reason", "expected",
                "observation", "finding", "detail", "label")      # long options whose value is free text for the record a program writes (`decide.py --reason`, `gap_record.py --observed`), never a command


def _text_option_value(seg, k):
    """Is the word `seg[k]` the value of a long option of `TEXT_OPTIONS`, as `--reason "text"` or `--reason="text"` (HG-239)? Such a value is text a record keeps, not a command line:
    a program that ran it would name the option so (`--exec`, `--command`, `--pre`), and those names are not in the list, so they stay read as commands. `--agent` is never one."""
    t = seg[k]
    if t.startswith("--") and "=" in t:
        name = t[2:t.index("=")]
        value = t[t.index("=") + 1:]
    elif k > 0 and seg[k - 1].startswith("--") and "=" not in seg[k - 1]:
        name = seg[k - 1][2:]
        value = t
    else:
        return False
    if "$(" in value or "`" in value:      # a substitution in the value is run by the shell: it is a command line, not text
        return False
    return name in TEXT_OPTIONS and not any(ch.isspace() for ch in name)


PROSE_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*[:,.!?]*")      # a plain word of a sentence: no path, digit, glob, quote or expansion character
EXEC_WORDS = frozenset(FEEDERS + FEEDERS_CW + WRAPPERS + SHELL_NAMES + SCRIPT_VERBS + CLAUDE_NAMES + ("npx", "bunx", "bun", "deno"))      # words that run a program named in their arguments or text
INTERPRETERS = ("node", "nodejs", "ruby")                  # with python: they run program text when the line has an `EVAL_OPTS` word or `-` (stdin), else a script file whose arguments are data


def _is_runner(word):
    """Is the command word `word` a program that runs another program or text (a shell, a wrapper, `claude`, `xargs`, `ssh`, an interpreter)?"""
    base = os.path.basename(word).lower()
    return base in EXEC_WORDS or base in INTERPRETERS or PYTHON.fullmatch(base) is not None


def _runs_args(word, args=()):
    """Can the command word `word` with the arguments `args` run a program or a text it is handed: a runner, but an interpreter only when given program text (`EVAL_OPTS`, `-`)?"""
    if os.path.basename(word).lower() in INTERPRETERS or PYTHON.fullmatch(os.path.basename(word).lower()):
        return any(a in EVAL_OPTS or a == "-" for a in args)
    return _is_runner(word)


def _seg_launches(seg, depth, out, hot=True, prose=False):
    """The launches of one segment, normalized then judged by effect (DR-S6-24): past keywords and assignments the command word is found; an INERT command word
    (`echo`, `grep`, `cat`, `git commit`...; as a bare name or in a system directory, `_trusted`) launches nothing (its arguments are text) unless the text is `hot` (a substitution or a shell fed from a pipe: then nothing is
    inert); any other command word is a wrapper, an interpreter or an unknown program, so a `--agent <guarded type>` among its arguments launches with those arguments
    (`claude`, `claude.cmd`, `npx @anthropic-ai/claude-code`, `sudo -u root claude`, `env bash -lc ...`, `xargs claude`, `node cli.js`) and every argument that holds whitespace
    and `--agent` is read as a command of its own (`bash -c '..'`, `eval '..'`, `ssh host '..'`, one more level of nesting; not an argument of the CLI itself).
    Exception (`prose`): such an argument of a program that runs nothing it is handed (`_runs_args`) is data when its text reads as a sentence, its command word a plain word that is no runner
    (`_is_runner`: `subtasks.py add 'the guard denied claude --agent x'`); a command word that is `claude`, a shell, a wrapper, an interpreter, a path or a word with a digit or glob, a text that may
    reach a shell (`hot`) and any later command of the text keep the command reading. Unread: `tool 'stdbuf claude --agent x'` (a program that execs its text, named by a plain word)."""
    c = _command_index(seg)
    if c is None:
        return
    cw = os.path.basename(seg[c])
    if not hot and (_trusted(seg[c], INERT) or (_trusted(seg[c], ("git",)) and _git_text(seg, c))):      # one trust definition with the read-only side: a bare name or a system directory, never `./cat` (R4-K-3)
        return
    if not (prose and PROSE_WORD.fullmatch(seg[c]) and not _is_runner(seg[c])):      # the command word of a quoted sentence (`the guard denied claude --agent x`) is no program: its words are data
        _agent_launches(seg[c + 1:], out)
    if cw in CLAUDE_NAMES:
        return
    data = not hot and not _runs_args(seg[c], seg[c + 1:])           # a quoted word that holds whitespace is data to a program that runs nothing it is handed, unless a shell may run the text (`hot`)
    for k in range(c, len(seg)):                       # the command word too: `awk 'BEGIN{system("claude --agent x")}'` is a text whose one word holds the command
        t = seg[k]
        if "--agent" in t and any(ch.isspace() for ch in t) and not _text_option_value(seg, k):
            _text_launches(t, depth + 1, out, data)


def scan(command):
    """The `_Found` launches of a Bash command: `(type, tokens)` in order for every `--agent <guarded type>` of a command that is not inert, `tokens` the arguments of
    that launch's own command (where its `claim_ids:` prompt header may be; none of another command of the line). The reading is `_seg_launches` per segment of
    `split_command`, over the text with continuations, quotes and backslashes removed for the cheap exit (`--ag"ent"`). A command longer than `PARSE_MAX` and text that
    cannot be read are scanned flat (`_flat_launches`) and mark `unparsed`. Linear. Total."""
    out = _Found()
    if not isinstance(command, str):
        return out
    command = _launch_view(_joined(command))
    plain = _plain(command)
    if "--agent" not in plain:
        return out
    if len(command) > PARSE_MAX:
        out.unparsed = True
        out.extend(_flat_launches(plain))
        return out
    _text_launches(command, 0, out)
    return out


def launches(command):
    """The launches of `scan(command)` as a plain list."""
    return list(scan(command))


def launch_type(command):
    """`(type, tokens)` of the first launch of `launches(command)`, else `(None, [])`."""
    found = launches(command)
    return found[0] if found else (None, [])


def resolve_send_target(payload):
    """The downstream type a `SendMessage` goes to, else None: the target (first string of `to`, `target`, `recipient`) is a name of the schema list
    `guarded_downstream_set`, or an agent id whose `agent-<id>.meta.json` next to the session transcript (`<transcript_path minus .jsonl>/subagents/`)
    holds that `agentType`. The result is that type name (a type that is not guarded is a resolved target too), or None when the target cannot be resolved (no
    transcript path, an id with an unusable character such as a broadcast `*`, a meta file that is absent, unreadable, over the small-file cap or without an
    `agentType`): `static_verdict` records that as a gap, never as a silent allow. Reads at most one small file; total (UNPROBED payload shape, canary C6-4)."""
    ti = _input(payload)
    to = next((ti[f] for f in SEND_TARGET_FIELDS if isinstance(ti.get(f), str) and ti[f]), None)
    if to is None:
        return None
    guarded = S.schema()["guarded_downstream_set"]
    if to in guarded:
        return to
    tp = payload.get("transcript_path")
    ident = to[len("agent-"):] if to.startswith("agent-") else to
    if not (isinstance(tp, str) and tp.endswith(".jsonl") and AGENT_ID.fullmatch(ident) and ident not in (".", "..")):
        return None
    return L._meta_type(os.path.join(tp[:-len(".jsonl")], "subagents", "agent-%s.jsonl" % ident)) or None


def _message_text(payload):
    ti = _input(payload)
    for f in SEND_TEXT_FIELDS:
        v = ti.get(f)
        if isinstance(v, str):
            return v
        if isinstance(v, dict) and isinstance(v.get("content"), str):
            return v["content"]
    return ""


def static_verdict(payload, root, env=None, target_type=None):
    """What the hook can say before it opens any ledger: `{tool, kind, ...}` with `kind` one of
      none     nothing to decide (G01 out of scope, G02 a write that hits nothing, G06 a Bash command with no write form naming a marker and no launch, G07 a command that only
               names a marker, a SendMessage to no guarded type): the shell allows without touching a ledger;
      gap      the field is missing or unreadable (G05), or a limit was hit (text that cannot be read as commands, a SendMessage target that cannot be resolved,
               a payload cwd over `PATH_MAX`): `what` names the field;
      hit      a write to a guarded place (`rule`, `target`);
      marker   a Bash command that is an explicit write form naming a marker, or runs the funnel `flag` writer (`target` the marker);
      dispatch a guarded dispatch (`rule` `resume_unguarded` or `child_launch`, `typ`, `tokens`; `launches` lists every `(type, tokens)` launch of a
               Bash command, each judged on its own) that needs the ledger.
    Pure over its arguments (see `path_hit`); total. A payload `cwd` over `PATH_MAX` is no directory (the operating system refuses it too): it is not used (a relative target
    resolves against `root`); a verdict that would be `none` is then a recorded gap on the field the cwd served and any other carries `cwd_gap` for the same gap (R2-B-6)."""
    tool = classify(payload)
    if tool is None:
        return {"tool": None, "kind": "none"}
    cwd = payload.get("cwd")
    if not (isinstance(cwd, str) and len(cwd) > PATH_MAX):
        return _static(payload, root, env, target_type)
    v = _static(dict(payload, cwd=None), root, env, target_type)
    what = "command" if tool == "Bash" else WRITE_FIELDS.get(tool)
    if what is None:
        return v
    return {"tool": tool, "kind": "gap", "what": what} if v["kind"] == "none" else dict(v, cwd_gap=what)


BYPASS_NAMES = ("CLAIM_GATE_BYPASS", "CLAUDE_GATE_BYPASS", "LAIATH_CLAIM_AUDIT")
MODE_ENV = "LAIATH_CLAIM_AUDIT"
NEW_TEXT_FIELDS = {"Write": "content", "Edit": "new_string", "NotebookEdit": "new_source"}


JSON_ESCAPE = re.compile(r"\\(?:u[0-9a-fA-F]{4}|[\"\\/bfnrt])")


def _json_unescaped(text):
    """`text` with the escapes of a JSON text read (`CLAIM\\u005fGATE_BYPASS` is `CLAIM_GATE_BYPASS`, R1-R1-3), as a JSON reader of a settings file reads a key: `\\uXXXX` and the single-character
    escapes. A surrogate half that cannot be a character is kept as written (`text` itself stands when nothing can be decoded; the plain substring test already ran on it). Linear, total."""
    if "\\" not in text:
        return text
    try:
        return JSON_ESCAPE.sub(_unescape_one, text)
    except (ValueError, OverflowError):
        return text


def _unescape_one(m):
    t = m.group(0)
    if t[1] == "u":
        return chr(int(t[2:], 16))
    return {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}.get(t[1], t[1])


def _names_bypass(tool, ti):
    """Does the NEW text a write tool puts into a settings file name a gate-bypass variable (`CLAIM_GATE_BYPASS`, `CLAUDE_GATE_BYPASS`)? Write reads `content`, Edit `new_string`, MultiEdit
    every `edits[].new_string` (the old text may name it: that is a removal), NotebookEdit `new_source`. A text field that is missing or not a string cannot be read, so the write is
    treated as naming it (fail closed). Total."""
    if tool == "MultiEdit":
        edits = ti.get("edits")
        if not isinstance(edits, list):
            return True
        texts = [e.get("new_string") if isinstance(e, dict) else None for e in edits]
    else:
        texts = [ti.get(NEW_TEXT_FIELDS.get(tool, "content"))]
    return any(not isinstance(t, str) or any(n in t for n in BYPASS_NAMES) or any(n in _json_unescaped(t) for n in BYPASS_NAMES) for t in texts)


def _static(payload, root, env, target_type):
    """`static_verdict` of a payload whose `cwd` is already usable."""
    tool = classify(payload)
    ti = _input(payload)
    if tool in WRITE_FIELDS:
        field = WRITE_FIELDS[tool]
        v = ti.get(field)
        state, rule = path_state(v, payload.get("cwd"), root, env)
        if state == "unreadable":                      # a path that cannot name a file (no string, empty, NUL, over PATH_MAX after the lexical cut)
            return {"tool": tool, "kind": "gap", "what": field}
        if rule == "settings_file" and not _names_bypass(tool, ti):      # a settings file is denied only for the bypass variable in the new text; a hook registration goes through
            rule = None
        return {"tool": tool, "kind": "hit", "rule": rule, "target": _clip(v)} if rule else {"tool": tool, "kind": "none"}
    if tool == "Bash":
        cmd = ti.get("command")
        if not isinstance(cmd, str) or not cmd:
            return {"tool": tool, "kind": "gap", "what": "command"}
        cwd = payload.get("cwd")
        v = bash_verdict(cmd, root, cwd, env)
        if v["marker"] is not None and not v["ro"]:
            return {"tool": tool, "kind": "marker", "rule": "bash_marker", "target": _clip(v["marker"])}
        found = scan(cmd)
        if found:
            return {"tool": tool, "kind": "dispatch", "rule": "child_launch", "typ": found[0][0], "tokens": found[0][1], "launches": list(found)}
        return {"tool": tool, "kind": "gap", "what": "command"} if found.unparsed else {"tool": tool, "kind": "none"}
    if not any(isinstance(ti.get(f), str) and ti[f] for f in SEND_TARGET_FIELDS):
        return {"tool": tool, "kind": "gap", "what": "send_target"}
    if not isinstance(target_type, str):               # the target could not be resolved (a teammate name, a broadcast, an agent id without a readable meta file): recorded, not allowed silently
        return {"tool": tool, "kind": "gap", "what": "send_target"}
    if target_type not in S.schema()["guarded_downstream_set"]:
        return {"tool": tool, "kind": "none"}
    return {"tool": tool, "kind": "dispatch", "rule": "resume_unguarded", "typ": target_type, "tokens": [_message_text(payload)]}


def _has_standing(fold, typ, tokens):
    """Does one of `tokens` start with a `claim_ids:` header that lists a claim with standing for `typ`?"""
    for t in tokens:
        ids, problem = S.parse_claim_ids_header(t)
        if problem is None and ids and PG.standing_check(fold, typ, ids)[0]:
            return True
    return False


VERDICT_KINDS = ("none", "gap", "hit", "marker", "dispatch")


def _new_texts(tool, ti):
    """The new-text strings a write tool puts into a file (see `_names_bypass`); non-strings dropped. Total."""
    if tool == "MultiEdit":
        edits = ti.get("edits")
        texts = [e.get("new_string") if isinstance(e, dict) else None for e in edits] if isinstance(edits, list) else []
    else:
        texts = [ti.get(NEW_TEXT_FIELDS.get(tool, "content"))]
    return [t for t in texts if isinstance(t, str)]


def mode_guarded(payload, v):
    """Does the static verdict `v` write the claim-audit mode (the mode file, a `claim_funnel mode` run, a settings file naming `LAIATH_CLAIM_AUDIT`)? Such a write stays denied under an
    honoured S6 kill switch (the mode is no kill-switch slice). Pure, total."""
    try:
        if not isinstance(v, dict) or not isinstance(payload, dict):
            return False
        kind, rule, target = v.get("kind"), v.get("rule"), v.get("target")
        if kind == "hit" and rule == "mode_file":
            return True
        if kind == "marker" and target in (CWD_MARKERS["mode_file"], "claim_funnel mode", MODE_ENV):
            return True
        ti = _input(payload)
        if kind == "hit" and rule == "settings_file":
            return any(MODE_ENV in t or MODE_ENV in _json_unescaped(t) for t in _new_texts(v.get("tool"), ti))
        if kind == "marker" and target in BYPASS_NAMES:
            cmd = ti.get("command")
            return isinstance(cmd, str) and MODE_ENV in cmd
    except (TypeError, ValueError, AttributeError):
        return False
    return False


HEADLESS_FLAG_NOTE = '; switch a gate off with claim_funnel.py flag <slice> --minutes N --reason "<why>" (slice S0-S5 or S7: S6 and * cover this guard, a run cannot switch them); each call leaves a record'      # a headless run has one way to switch a gate off: the allowed call, one simple command

HEADLESS_EXIT_NOTE = "; if this call is not allowed for a run, skip it, list it as blocked in the final report and continue other work; do not repeat it"      # a headless run has no one to ask: the deny says what to do next


def _headless_exit(detail):
    """`detail` with the exit clause appended once when the run is headless (`LAIATH_HEADLESS_GOAL=1`); an interactive run keeps `detail` unchanged."""
    if os.environ.get("LAIATH_HEADLESS_GOAL") == "1" and HEADLESS_EXIT_NOTE not in detail:
        return detail + HEADLESS_EXIT_NOTE if detail else HEADLESS_EXIT_NOTE[2:]      # no detail yet: the clause alone, without its leading "; "
    return detail


def _marker_detail(payload, v):
    """The detail line of a `hit` or `marker` deny: the rule and target; for `bash_marker` also the first program or form of the command that is not read-only (CAND-10; a note, not the deny reason)."""
    detail = "rule %s: %s" % (v["rule"], v["target"])
    if v.get("rule") == "bash_marker":
        why = ro_blocker(_input(payload).get("command"))
        if why:
            detail += "; not read-only: " + why
        headless = os.environ.get("LAIATH_HEADLESS_GOAL") == "1"
        if v.get("target") == "claim-bypass-approval" and not headless:
            detail += ("; only the user's approve answer to a recorded bypass question, or the user's own `claim_funnel.py flag`, switches a gate off")
        elif headless and v.get("target") in ("claim-bypass-approval", "claim_funnel flag", CWD_MARKERS["kill_switch_file"]) + tuple(BYPASS_NAMES):
            detail += HEADLESS_FLAG_NOTE
        if v.get("target") in ("claim_funnel mode", CWD_MARKERS["mode_file"]):
            detail += ("; only the user sets the claim-audit mode (`claim_funnel.py mode <off|full|unset>` run by the user, or env `LAIATH_CLAIM_AUDIT` at launch)")
    return _headless_exit(detail)


_SECRET_RE = re.compile(r"(?i)(\b(?:token|secret|password|passwd|api[_-]?key|authorization|bearer)\b\s*[=:]?\s*)\S+|\b(?:ghp|gho|github_pat|sk|xox[abp])[-_][A-Za-z0-9_-]{8,}|\b[A-Za-z0-9+/_-]{40,}\b")
HEAD_MAX = 200


def _forensic_fields(payload):
    """`{cmd_sha256, tool_input_head}` of the hooked call: the sha256 of the full `command` (or `file_path`/`notebook_path`) and its first `HEAD_MAX` characters with a secret-shaped
    word replaced by `<redacted>`. Total; `{}` when the payload carries no such field."""
    try:
        ti = payload.get("tool_input") if isinstance(payload, dict) else None
        ti = ti if isinstance(ti, dict) else {}
        raw = next((ti[k] for k in ("command", "file_path", "notebook_path") if isinstance(ti.get(k), str) and ti[k]), None)
        if raw is None:
            return {}
        head = _SECRET_RE.sub(lambda m: (m.group(1) or "") + "<redacted>", raw[:HEAD_MAX])
        return {"cmd_sha256": hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest(), "tool_input_head": head}
    except (TypeError, ValueError, AttributeError):
        return {}


def _core_data(data):
    """The row data without the forensic fields: the identity two denies are compared by."""
    if not isinstance(data, dict):
        return data
    return {k: v for k, v in data.items() if k not in ("cmd_sha256", "tool_input_head")}


def guard_decision(payload, rows, fold, now, root=None, ks=None, env=None, target_type=None, verdict=None):
    """The decision of one hooked call (see the module text). `ks` is `kill_switch_eval(root, "S6")`, a triple `(off, source, wanted)` (None: no switch);
    `env` the environment `CLAIM_GATE_PROVE` is read from (None: the process environment); `target_type` the guarded type a `SendMessage` goes to (the
    shell resolves it with `resolve_send_target`, a corpus entry carries it); `verdict` the `static_verdict` the shell already computed (the scan is
    paid once; anything that is no verdict of this module is recomputed)."""
    root = root if isinstance(root, str) and root else os.getcwd()
    if classify(payload) is None or not L.session_ok(payload.get("session_id")) or not S.finite_number(now):
        return dict(G.ALLOW), []
    off, _why, wanted = ks if ks else (False, "", [])
    v = verdict if isinstance(verdict, dict) and verdict.get("kind") in VERDICT_KINDS and verdict.get("tool") == classify(payload) \
        else static_verdict(payload, root, env, target_type)
    if off and not mode_guarded(payload, v):           # an honoured kill switch wins (G12), except over a write of the claim-audit mode
        return dict(G.ALLOW), L.kill_switch_specs(rows, wanted)
    ctx = G.Ctx(payload, rows, fold, now, None, root, env, v["tool"])
    ctx.hook = "claim-integrity-guard"
    ctx.slice_id = SLICE
    ctx.extra.extend(L.kill_switch_specs(rows, wanted))
    if v.get("cwd_gap") in ("command", "file_path", "notebook_path"):      # the payload cwd was over PATH_MAX and was not used: say so once per session and field
        ctx.field_gap(v["cwd_gap"])
    kind = v["kind"]
    if kind == "none":
        return ctx.allow()
    if kind == "gap":
        ctx.field_gap(v["what"])                       # G05
        return ctx.allow()
    if kind == "dispatch":
        verdict, cb = L.chain_break_gate(fold, payload.get("session_id"), "guard", rows, root, env, SLICE)
        if verdict == "allow":                         # the rows may be forged: nothing rests on them (the S7 seam); bounded and recorded (DR-F2)
            return ctx.allow(cb)
        if verdict == "deny":                          # the bound `chain_break_failopen_max` is spent: a plain deny
            return ctx.deny("chain_break_denied", [d for d in (_headless_exit(""),) if d])      # a headless run is told what to do next here too
        if not S.combo_proved(ctx.caller, v["tool"], env):
            return ctx.unproved()
        lacking = next((typ for typ, toks in v.get("launches") or [(v["typ"], v["tokens"])] if not _has_standing(fold, typ, toks)), None)
        if lacking is None:
            return ctx.allow()
        detail = _headless_exit("no claim with standing for %s is listed in a `claim_ids:` header." % lacking)
        target = lacking
    else:                                              # hit, marker: no ledger state is read
        if not S.combo_proved(ctx.caller, v["tool"], env):
            return ctx.unproved()                      # G04
        detail = _marker_detail(payload, v)
        target = v["target"]
    data = {"tool": v["tool"], "target": _clip(target), "rule": v["rule"]}
    extra_fields = _forensic_fields(payload)             # cmd_sha256 and tool_input_head: they classify a deny later and never take part in the dedup below
    kept = [r for r in rows if isinstance(r, dict) and r.get("kind") == "guard_denied"]
    new = []
    if not any(_core_data(r.get("data")) == data and r.get("owner") == ctx.owner for r in kept):      # per owner: a subagent's deny is its own row (DEF-R3A-9)
        if len(kept) < GUARD_DENIED_CAP:
            new = [("guard_denied", None, ctx.owner, dict(data, **extra_fields), now)]
        elif not ctx.gap_seen("append_error", "attempted", "guard_denied"):      # the cap is a recorded outcome: one gap row says later denies are no rows
            ctx.extra.append(ctx._gap_row({"kind": "append_error", "attempted": "guard_denied", "error": "GuardDeniedCap"}))
    return ctx.finish({"decision": "deny", "kind": "guard_denied", "text": _guard_text(ctx.hook, v, detail)}, new)       # an identical earlier deny adds no row; past the cap one gap row; the deny itself always stands


def oversize_stub(prefix):
    """The payload of a hook call whose stdin was over the cap, as far as its first bytes tell (`session_id`, `cwd`, `tool_name`: the harness writes them before `tool_input`):
    `{session_id, cwd, tool_name}` with None for a field that cannot be read, or None when the tool is none this hook decides (nothing to record). Total (R3-B-4)."""
    text = prefix.decode("utf-8", errors="replace") if isinstance(prefix, (bytes, bytearray)) else ""
    got = {}
    for name, cap in (("session_id", 200), ("cwd", PATH_MAX), ("tool_name", 64)):
        m = re.search(PREFIX_FIELD % (name, cap), text)
        try:
            got[name] = json.loads('"%s"' % m.group(1)) if m else None
        except (ValueError, RecursionError):
            got[name] = None
    if got["tool_name"] is not None and got["tool_name"] not in TOOLS:
        return None
    return got


def oversize_decision(stub, rows, fold, now, root=None, env=None):
    """The decide function of the one append for a payload over the cap: allow (nothing can be judged) and one `hook_gap(field_unreadable)` on the field the tool is judged by
    (`OVERSIZE_FIELD`; `command` when the tool is unknown), once per session and field. A recorded limit, not a silent allow (R3-B-4, DR-S6-29)."""
    tool = stub.get("tool_name")
    ctx = G.Ctx(stub, rows, fold, now, None, root if isinstance(root, str) and root else os.getcwd(), env, tool if tool in TOOLS else "Bash")
    ctx.slice_id = SLICE
    ctx.field_gap(OVERSIZE_FIELD.get(tool, "command"))
    return ctx.allow()


def _guard_text(hook, v, detail):
    """The `guard_denied` text of verdict `v`: the generic `(cause, fix)` pair of `deny_text["guard_denied"]`, with the fix replaced by the rule's own NEXT
    (`guard_rule_next[v["rule"]]`) when it has one (`mode_file` has none). `detail` is the caller's DETAIL line; only `v["rule"]` is read (a dispatch verdict has no `target`)."""
    cause, fix = S.schema()["deny_text"]["guard_denied"]
    own = S.schema().get("guard_rule_next", {}).get(v.get("rule"))
    return S.contract_message(hook, "denied", "guard_denied", cause, own if isinstance(own, str) and own else fix, [detail])


def static_deny(payload, v, env=None):
    """The deny of a `hit` or `marker` verdict `v` without a ledger (G11: the path rules need no lock, so a lock timeout does not lift them), the same
    text `guard_decision` sends; None when `v` is no path or marker verdict or the combination `<caller>:<tool>` is not proved (nothing is enforced
    there, G04). Total."""
    if not isinstance(v, dict) or v.get("kind") not in ("hit", "marker") or not isinstance(payload, dict):
        return None
    caller = "subagent" if payload.get("agent_id") else "main"
    if not S.combo_proved(caller, v["tool"], env):
        return None
    return {"decision": "deny", "kind": "guard_denied",      # no user-only copy
            "text": _guard_text("claim-integrity-guard", v, _marker_detail(payload, v))}
