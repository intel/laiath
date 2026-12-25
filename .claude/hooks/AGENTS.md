---
directory: .claude/hooks/
role: hook-scripts-gateway
---

# .claude/hooks/ — Agent Warm-up Brief

> [!IMPORTANT]
> **CRITICAL-GATE — Hook Test Selection Invariant (P0).** When adding, editing or registering a hook in `.claude/hooks/`, run its covering tests in parallel before finishing: `python3 .claude/hooks/tests/run_tests.py --hook <hook>.py`; run the full suite when helpers or `settings.json` change.

> [!NOTE]
> **Verification Annex — Hook Test Selection Invariant.** **Satisfied state:** covering tests exit 0 on the final tree, every new or changed hook has a MANIFEST entry or an UNTESTED_HOOKS line, and its `settings.json` registration uses the right interpreter flags. **Scope:** edits under `.claude/hooks/` and hook entries in `.claude/settings.json`. **Exceptions:** README-only edits.

> [!NOTE]
> This folder brief is self-sufficient for an execution pass. Do NOT load `CHANGELOG.md`,
> `changelog-archive/`, or `provenance/` during normal execution. Load them only when:
> (a) explicitly asked to explain why a rule exists, or
> (b) performing a meta-review of the file's own amendment history.
> See companion governance contract `AGENTS.yaml` before modifying or auditing this file.

______________________________________________________________________

## § 0 — Directory Index

| Section                              | What it covers                                                          | Read when                         |
| :----------------------------------- | :---------------------------------------------------------------------- | :-------------------------------- |
| **§ 1 — Directory Role & Authority** | What lives here and what is authoritative                               | Entering this folder              |
| **§ 2 — Operational Invariants**     | Hook conventions, registration, protection gates, and which test command fits which scope | Adding, editing or testing a hook |
| **§ 3 — Self-Containment & Links**   | Link and reference rules for this brief                                 | Editing this brief                |
| **§ 4 — Detail Routing & Task Map**  | Where the hook inventory, test runner and test-writing guide live       | Navigating to detail              |
| **§Z — Closing Gate Digest**         | Verbatim restatement of opening Critical-Gate Core (EOF)                | Turn-0 recency check              |

______________________________________________________________________

## § 1 — Directory Role & Authority

`.claude/hooks/` holds the Claude Code hook scripts (one Python file per hook, plus shared helper modules such as `_hook_errors.py` and `_handback.py`) that gate or annotate tool calls, subagent stops and session events.

- **Scope Boundary:** hook sources and helpers live here; registrations live in `.claude/settings.json`; the test suite lives in `tests/`.
- **Authority Level:** this folder's `README.md` is the hook inventory; `tests/run_tests.py` and its `MANIFEST` are the single source of truth for which tests cover which hook.

______________________________________________________________________

## § 2 — Operational Invariants

1. **Conventions:** hooks use the standard library only, fail open on any unhandled exception, print nothing on the success path (`SID-009` `§8` M4), and a block never relies on `systemMessage` for recovery steps (M6b).
   A pass prints nothing: a printed JSON object is stored as a transcript attachment on every call, and a `decision` key on a PreToolUse pass changes permissions (`approve` grants it). `tests/core_gates/test_silent_pass.py` guards only the hooks it does not exempt (9 context injectors and the hooks it lists as having no neutral payload); the other hooks are covered by their own tests, so the guard is not proof that every registered hook is silent.
   A block puts the full actionable text where Claude reads it (`reason`, or `permissionDecisionReason` for a PreToolUse deny; M1) and one plain sentence of at most 200 B in `systemMessage` for the user (M3). A `PostToolUse` warning uses `additionalContext` (M6b).
2. **Registration (cross-platform):** a registered hook command must start on Windows and on Linux. Claude Code runs a string command through `sh -c` on Linux and through Git Bash (or PowerShell when Git Bash is missing) on Windows, so a string command may use no shell syntax: no `sh`, `exec`, `command -v`, `/dev/null`, `"$@"`, `&&`, `||` or `2>&1`.
   Register each hook in exec form (no shell on any platform): `"command": "python"`, `"args": ["-I", "-S", "${CLAUDE_PROJECT_DIR}/.claude/hooks/<hook>.py"]`, with `type` and `timeout` as before. The `command` is a bare name, never a path or a variable, because exec form has one fixed executable and no per-OS field. A hook that imports a third-party package (currently PyYAML) uses `"-I"` only, without `"-S"`.
   Host prerequisite: a `python` command on PATH (Windows: the standard installer; Linux: the project venv first on PATH (`export PATH="$PWD/.venv/bin:$PATH"`), so `python` has the harness packages); `python3 .laiath/scripts/hook_launcher_rewrite.py --host` checks it.
   After adding or changing a registration, run `python3 .laiath/scripts/hook_launcher_rewrite.py --check .claude/settings.json` (exit 0 = every registration is in exec form with `command` exactly `python` and `args` equal to `-I -S` (or `-I`) followed by exactly one hook path that starts with `${CLAUDE_PROJECT_DIR}`; any string command, any other exec `command`, or any exec entry with a relative path, empty `args` or `-c` code, exits 1).
   Under `-I -S` the script's own directory is not on `sys.path`; add it explicitly before importing sibling modules.
3. **Tests are mandatory:** a new or changed hook needs a test file under `tests/` with a `MANIFEST` entry, or an `UNTESTED_HOOKS` line with a reason.
4. **Select tests by scope:** run all commands from the repository root; the runner executes each test file in its own subprocess, in parallel.

| Scope of your change                              | Command                                                                       |
| :------------------------------------------------ | :---------------------------------------------------------------------------- |
| One hook or script                                | `python3 .claude/hooks/tests/run_tests.py --hook <hook>.py`                   |
| Several hooks                                     | repeat the flag: `--hook a.py --hook b.py`                                    |
| Uncommitted edits, any hook                       | `python3 .claude/hooks/tests/run_tests.py --changed`                          |
| Branch work since a ref                           | `python3 .claude/hooks/tests/run_tests.py --since <worktree.yaml base, <base-remote>/<base-branch>>`                |
| One test file                                     | `python3 .claude/hooks/tests/run_tests.py --file <area>/<file>.py`            |
| One test of a file                                | `python3 .claude/hooks/tests/run_tests.py --file <area>/<file>.py --test <Class>::<test>` (or `--k <expr>`) |
| Shared helper, `settings.json`, or cross-cutting  | `python3 .claude/hooks/tests/run_tests.py` (full run; `settings.json` alone is not mapped by `--changed`) |
| Preview the selection and time                    | add `--list` to any of the above                                              |

5. **Read the exit code:** `0` pass, `1` a test failed or timed out, `3` the hooks tree changed during the run so the verdict is withheld; exit 3 is not a failure, so re-run once the tree is quiet. A changed path that no `MANIFEST` entry covers makes `--hook`, `--changed` and `--since` fall back to a full run with a printed warning.
6. **Do not hand-run tests one by one** or with `python -m unittest .claude.hooks...`; those paths bypass the snapshot, the scrubbed environment and the parallel scheduling.
7. **Protection gates (zero false positive):** a protection gate is a hook that stops the agent from changing a protected file or record. This rule binds every protection gate in this folder, new or touched.
   1. **Priority:** build a protection gate after every process, quality and message gap of the same remediation is fixed; it is the lowest-priority item of that remediation.
   2. **Bash deny:** the text of a Bash command never denies a command that does not write a protected path. A Bash deny needs an explicit write form (output redirect, `tee`, `sed -i`, `cp`, `mv`, `rm`, `truncate`, `dd of=`, and the accepted extra write forms `touch`, `mkdir`, `install`, `rsync`, `ln`, `find -delete`) whose operand literally names the protected path, or the removal of an ancestor directory of protected state.
   3. **Never a deny reason:** a glob character inside quoted text, a script body, a regex, a here-document or a commit message; a read; a command joined to another with `;`, `&&` or `||`; an interpreter that appears in the command; a program missing from a read-only list.
   4. **Everything else:** observe and record the call; do not block it.
   5. **Proof before landing:** two unit tests pass. The replay test feeds every logged Bash call of the latest telemetry archives through the gate: every logged allow stays allow, and each logged deny is judged one by one. The battery test feeds honest commands that name the protected markers as text and expects allow for each. The test record states the number of calls replayed and the number denied.
   6. **A live false deny is a defect:** when a run shows a deny of an honest command, narrow the deny to item 2. Never add the command's program to an allow list.
   7. **Residual forms (allowed and recorded, never denied):** a write hidden in a command substitution inside double quotes; the part of a command beyond the parse-size window (the gate judges only the leading window, a command it cannot decide is allowed); a bypass variable name written JSON-escaped by a Bash command;
      in the claim-integrity gate, a recursive delete of `~` and a recursive delete of the project directory (the option-pipeline gate is different: it denies the removal of the project directory or of a directory above it, because that removal takes its owned state with it, item 7.2).
      A subshell, group or substitution switches off directory tracking, and a redirect target is judged against the call's own working directory only.
      Six more write spellings are allowed and recorded, deferred by a decision record to the next gate review (revisit by 2026-12-05): a copier target directory spelling (`cp -at DIR`, `cp -tDIR`, `--target-directory DIR`);
      `find -delete` whose only link to protected state is a `-path` or `-wholename` value; `find ~/.claude -delete`; `install -d` with one operand; a wrapper verb that takes a value (`timeout 5`, `nice -n 5`, `stdbuf -o0`); a doubled backslash Windows spelling in the option-pipeline gate.
      A protected name in another tree is no protected state: the option-pipeline gate counts `.option-pipeline` only as the project's own `.laiath/.option-pipeline`, and the claim-integrity gate counts a relative `.claim-ledger` or `.claim-gates-off` word only when it resolves into the project's `.laiath`. A later round adds one of these forms to the deny list only when telemetry shows an agent writing protected state through it.

8. **Temp paths:** hook code never writes under the system temp dir; the rule is in `.claude/rules/environment-and-shell.md` bullet "Temp & scratch (canonical rule; all OS)".

______________________________________________________________________

## § 3 — Self-Containment & Links

1. **Self-Contained Rules:** every rule a hook author needs is summarized here or in the files named in § 4; this brief never depends on files outside the repository.
2. **Relative Internal Links:** internal file links use repository-relative or folder-relative paths; absolute filesystem paths and file URIs are prohibited.

______________________________________________________________________

## § 4 — Detail Routing & Task Map

| If your task is...                           | Consult this file                              | Purpose                                              |
| :------------------------------------------- | :--------------------------------------------- | :--------------------------------------------------- |
| Find what a hook does or when it fires       | [README.md](README.md)                         | Hook inventory, trigger table, conventions           |
| Run, select or time hook tests               | [tests/AGENTS.md](tests/AGENTS.md)             | Runner flags, layout, manifest, exit codes           |
| Write a new hook test                        | [tests/WRITING_TESTS.md](tests/WRITING_TESTS.md) | Placement, naming, boilerplate, manifest entry       |
| Change which tests cover a hook              | `tests/run_tests.py`                           | `MANIFEST`, `UNTESTED_HOOKS`, budgets                |

______________________________________________________________________

## §Z — Closing Gate Digest

> [!IMPORTANT]
> **CRITICAL-GATE — Hook Test Selection Invariant (P0).** When adding, editing or registering a hook in `.claude/hooks/`, run its covering tests in parallel before finishing: `python3 .claude/hooks/tests/run_tests.py --hook <hook>.py`; run the full suite when helpers or `settings.json` change.
