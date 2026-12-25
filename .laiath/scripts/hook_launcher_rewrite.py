#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Register Claude hooks in exec form so they run on Windows and Linux.

A hook entry in exec form is spawned directly, with no shell:

    {"type": "command", "command": "python",
     "args": ["-I", "-S", "${CLAUDE_PROJECT_DIR}/.claude/hooks/<hook>.py"],
     "timeout": <seconds>}

Shell strings (`sh -c '...' _ <flags> "<path>"` and a bare `python <flags> <path>`)
need a POSIX shell and fail on Windows, so write mode converts them to this form.
Flags keep their order, the path loses its surrounding quotes, `timeout` and every
other key of the file stay as they are.

Usage:
    python3 .laiath/scripts/hook_launcher_rewrite.py <settings file>
    python3 .laiath/scripts/hook_launcher_rewrite.py --check <settings file>
    python3 .laiath/scripts/hook_launcher_rewrite.py --host

Modes:
    <settings file>          Rewrite the file in place and print `rewritten: <n>`.
                             An entry already in exec form is left as it is; any
                             other shell-form command is printed to stderr as
                             `skipped: <cmd>` and left unchanged.
    --check <settings file>  Write nothing. Exit 1 and print one stderr line per
                             offending entry: every string-form command (no `args`
                             list; the line names a shell token such as `sh -c`,
                             `exec `, `/dev/null`, `command -v`, `"$@"`, `&&`, `||`,
                             `2>&1`, or a bare `python <flags> <rest>`, when one is
                             present), every exec-form entry whose `command` is
                             not exactly `python`, and every exec-form entry whose
                             `args` are not `-I -S` (or `-I`) followed by exactly one
                             hook path that starts with `${CLAUDE_PROJECT_DIR}` (a
                             relative path, empty args or `-c` code is a finding).
                             Exit 0 when none does.
    --host                   Resolve `python` on PATH with shutil.which and spawn
                             that file as `<path> -I -S -c pass` without a shell,
                             the way a hook runs. Print `host ok: python` and exit 0
                             on success; print `host check failed: <reason>` to
                             stderr and exit 1 when no `python` is on PATH, it
                             cannot be spawned, or it exits non-zero.

Host prerequisite: a `python` command on PATH. On Linux that is the project venv first on PATH
(`export PATH="$PWD/.venv/bin:$PATH"`).

Exit codes: 0 ok, 1 findings, 2 usage error (missing file, invalid JSON).
"""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

SHELL_TOKENS = ("sh -c", "exec ", "/dev/null", "command -v", '"$@"', "&&", "||", "2>&1")
OLD_LAUNCHER = (
    "sh -c 'command -v python >/dev/null && exec python \"$@\" || exec python3 \"$@\"' _ "
)
BARE_PREFIX = "python "
PROJECT_DIR_PREFIX = "${CLAUDE_PROJECT_DIR}"
FLAG_SETS = (["-I", "-S"], ["-I"])


def _entries(data):
    for groups in (data.get("hooks") or {}).values():
        for group in groups:
            for hook in group.get("hooks", []):
                if hook.get("type") == "command" and isinstance(
                    hook.get("command"), str
                ):
                    yield hook


def _is_exec(hook):
    return isinstance(hook.get("args"), list)


def _parse_shell(cmd):
    """Return the argument list of an old launcher or a bare python string, else None."""
    if cmd.startswith(OLD_LAUNCHER):
        rest = cmd[len(OLD_LAUNCHER):]
    elif cmd.startswith(BARE_PREFIX):
        rest = cmd[len(BARE_PREFIX):]
    else:
        return None
    try:
        args = shlex.split(rest)
    except ValueError:
        return None
    return args or None


def _exec_entry(hook, args):
    # Key order: type, command, args, timeout, then any other key in its old order.
    new = {"type": hook["type"], "command": "python", "args": args}
    if "timeout" in hook:
        new["timeout"] = hook["timeout"]
    for key, value in hook.items():
        if key not in new:
            new[key] = value
    return new


def _args_conform(args):
    if not all(isinstance(a, str) for a in args):
        return False
    *flags, path = args or [None]
    return (
        flags in FLAG_SETS
        and path is not None
        and path.startswith(PROJECT_DIR_PREFIX)
    )


def _check_entry(hook):
    """Return a finding string for one entry, or None.

    Only an exec-form entry whose `command` is exactly `python` passes: that is the one name
    that starts on both platforms. Its `args` must be the flags `-I -S` (or `-I` alone)
    followed by exactly one hook path that starts with `${CLAUDE_PROJECT_DIR}`. Every
    string-form command is a finding.
    """
    cmd = hook["command"]
    if _is_exec(hook):
        if cmd != "python":
            return f"exec-form command is not `python`: {cmd}"
        if not _args_conform(hook["args"]):
            return (
                "exec-form args are not `-I -S` (or `-I`) plus one hook path starting with "
                f"`{PROJECT_DIR_PREFIX}`: {json.dumps(hook['args'])}"
            )
        return None
    found = [t for t in SHELL_TOKENS if t in cmd]
    if found:
        return f"shell-form launcher ({', '.join(repr(t) for t in found)}): {cmd}"
    if cmd.startswith(BARE_PREFIX):
        return f"bare python launcher: {cmd}"
    return f"string-form command (no args list): {cmd}"


def _host():
    # Resolve against PATH, the way a hook launcher finds `python`, and spawn that file.
    exe = shutil.which("python", path=os.environ.get("PATH", ""))
    if exe is None:
        print("host check failed: no `python` on PATH", file=sys.stderr)
        return 1
    argv = [exe, "-I", "-S", "-c", "pass"]
    try:
        done = subprocess.run(argv, capture_output=True, text=True)
    except OSError as exc:
        print(f"host check failed: cannot spawn {exe}: {exc}", file=sys.stderr)
        return 1
    if done.returncode != 0:
        detail = done.stderr.strip() or f"exit {done.returncode}"
        print(f"host check failed: `{exe} -I -S -c pass` exited {done.returncode}: {detail}", file=sys.stderr)
        return 1
    print("host ok: python")
    return 0


def main(argv):
    args = argv[1:]
    if args == ["--host"]:
        return _host()
    check = False
    if args and args[0] == "--check":
        check = True
        args = args[1:]
    if len(args) != 1 or args[0].startswith("-"):
        print(__doc__, file=sys.stderr)
        return 2
    path = Path(args[0])
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        print(f"error: cannot read {path}: {exc}", file=sys.stderr)
        return 2

    if check:
        findings = 0
        for hook in _entries(data):
            finding = _check_entry(hook)
            if finding:
                findings += 1
                print(finding, file=sys.stderr)
        return 1 if findings else 0

    rewritten = 0
    for group_list in (data.get("hooks") or {}).values():
        for group in group_list:
            hooks = group.get("hooks", [])
            for i, hook in enumerate(hooks):
                if hook.get("type") != "command" or not isinstance(
                    hook.get("command"), str
                ):
                    continue
                if _is_exec(hook):
                    continue
                parsed = _parse_shell(hook["command"])
                if parsed is None:
                    print(f"skipped: {hook['command']}", file=sys.stderr)
                    continue
                hooks[i] = _exec_entry(hook, parsed)
                rewritten += 1

    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n")
    print(f"rewritten: {rewritten}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
