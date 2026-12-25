---
id: hook-path-convention
spec_id: hook-path-convention
type: convention
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# Claude Code Hook Path Convention

> Every hook in `.claude/settings.json` is registered in exec form: `"command": "python"`
> plus an `"args"` list whose last element is `${CLAUDE_PROJECT_DIR}/.claude/hooks/<hook>.py`.
> No shell runs, so the registration starts the same way on Windows and Linux and
> does not depend on Claude Code's working directory.

---

## Problem

Two failures come from registering a hook as a shell command string:

1. **Working directory.** When Claude Code's working directory is a subdirectory of
   the repo root (for example `laiath/`), a relative path such as
   `"command": "python .claude/hooks/session-start.py"` resolves to
   `laiath/.claude/hooks/session-start.py`, which does not exist, and every hook
   invocation fails with a file-not-found error.
2. **Platform.** A string command runs through `sh -c` on Linux and through Git Bash
   (or PowerShell when Git Bash is missing) on Windows. Shell syntax in the string
   (command substitution, `sh`, `exec`, `command -v`, `/dev/null`, `"$@"`, `&&`,
   `||`, `2>&1`) works in one shell and fails in another.

## Rule

**Register every hook in exec form.** `command` is exactly `python` (a bare name,
never a path or a variable: exec form has one fixed executable and no per-OS
field). `args` holds the interpreter flags and then the hook path, which starts
with `${CLAUDE_PROJECT_DIR}`; Claude Code expands that variable to the project
root, so the path is absolute in any working directory.

```json
{
  "type": "command",
  "command": "python",
  "args": ["-I", "-S", "${CLAUDE_PROJECT_DIR}/.claude/hooks/session-start.py"],
  "timeout": 10
}
```

- Flags: `-I -S` for every hook. A hook that imports a third-party package
  (currently PyYAML) uses `-I` only.
- No shell syntax anywhere in the entry: no command substitution, no pipes, no
  redirection, no `&&` or `||`.
- Host prerequisite: a `python` command on PATH (Windows: the standard installer;
  Linux: the project venv first on PATH, `export PATH="$PWD/.venv/bin:$PATH"`).

The full registration rule lives in `.claude/hooks/AGENTS.md` (section 2, item 2).

## Correct Template

```json
{
  "hooks": {
    "SessionStart": [
      {
        "matcher": "startup",
        "hooks": [
          {
            "type": "command",
            "command": "python",
            "args": ["-I", "-S", "${CLAUDE_PROJECT_DIR}/.claude/hooks/session-start.py"],
            "timeout": 10
          }
        ]
      }
    ],
    "PreToolUse": [
      {
        "matcher": "Bash",
        "hooks": [
          {
            "type": "command",
            "command": "python",
            "args": ["-I", "-S", "${CLAUDE_PROJECT_DIR}/.claude/hooks/pre-push-harness-check.py"],
            "timeout": 15
          }
        ]
      }
    ]
  }
}
```

## Exceptions

None. Absolute machine paths (for example `C:/some_checkout/.claude/hooks/...`)
are machine-specific and are not used in the shared settings file; the
`${CLAUDE_PROJECT_DIR}` prefix in `args` gives an absolute path on every machine.

## Enforcement

After adding or changing a registration in `.claude/settings.json` (including one
pulled from remote):

1. Run `python3 .laiath/scripts/hook_launcher_rewrite.py --check .claude/settings.json`.
   Exit 0 means every registration is in exec form with `command` `python` and `args`
   equal to `-I -S` (or `-I`) followed by exactly one hook path that starts with
   `${CLAUDE_PROJECT_DIR}`; exit 1 prints one line per string-form entry, other exec
   `command`, or exec entry whose `args` break that form (relative path, empty
   `args`, `-c` code).
2. To convert old string registrations, run
   `python3 .laiath/scripts/hook_launcher_rewrite.py .claude/settings.json`
   (it rewrites the file in place), then run the check again.
3. Run `python3 .laiath/scripts/hook_launcher_rewrite.py --host` once per machine
   to confirm `python` on PATH starts with `-I -S`.

---

## References

- Related: ~~K-026~~ (dev rules; deleted, no replacement)
