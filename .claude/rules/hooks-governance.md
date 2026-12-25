---
paths:
  - ".claude/hooks/**"
  - ".claude/settings.json"
---

# Hooks Governance & Test Selection Rules

Authoritative detail lives in `.claude/hooks/AGENTS.md` (gateway invariants), `.claude/hooks/README.md` (hook inventory), `.claude/hooks/tests/AGENTS.md` (runner flags and manifest), and `.claude/hooks/tests/WRITING_TESTS.md` (authoring guide).

## 1. Hook Test Selection Invariant (P0)

- When adding, editing, or registering a hook in `.claude/hooks/`, run its covering tests before finishing:
  - Single hook: `python3 .claude/hooks/tests/run_tests.py --hook <hook>.py`
  - One test of one file: `python3 .claude/hooks/tests/run_tests.py --file <area>/<file>.py --test <Class>::<test>` (or `--k <expr>`; exactly one `--file`, not with `--hook`/`--changed`/`--since`; a selection that matches no test fails).
  - Uncommitted hook changes: `python3 .claude/hooks/tests/run_tests.py --changed`
  - Branch changes since `origin/main`: `python3 .claude/hooks/tests/run_tests.py --since <base>` (base from `.laiath/worktree.yaml`; `origin/main` outside a task worktree)
  - Shared helper (`_hook_errors.py`, `_option_pipeline.py`, `_claim_*.py`), `.claude/settings.json`, or cross-cutting edit: run the full suite `python3 .claude/hooks/tests/run_tests.py`.
- Read the runner exit code: `0` pass, `1` test failure or timeout, `3` hooks tree mutated during the run (verdict withheld; re-run once quiet).
- Never hand-run hook tests one by one with `python -m unittest .claude.hooks...`; that bypasses the isolated snapshot, scrubbed environment, and parallel scheduling.
- Every new or modified hook requires a test file under `.claude/hooks/tests/` with a `MANIFEST` entry in `tests/run_tests.py`, or an explicit `UNTESTED_HOOKS` entry with a reason.

## 2. Runtime, Output Channel & Size Invariants

- **Standard library only & fail-open:** hooks use Python stdlib only unless explicitly registered without `-S` (PyYAML), fail open on unhandled exceptions, and log internal faults via `_hook_errors.py`.
- **Silent pass path:** a passing hook prints nothing (`exit 0`, empty stdout). Printing a JSON object on pass creates a transcript attachment on every tool call, and a `decision` key on `PreToolUse` mutates permission state (`tests/core_gates/test_silent_pass.py` guards all registered hooks).
- **Model-visible channels (`docs/standards/hook-script-programming-standard.md` & `SID-010`):**
  - Blocks put full actionable recovery steps in `reason` (or `hookSpecificOutput.permissionDecisionReason` on `PreToolUse` deny) and one plain sentence in `systemMessage` for the user.
  - `PostToolUse` warnings or background disk-mutation notices that the model must act on MUST emit `hookSpecificOutput: {"hookEventName": "PostToolUse", "additionalContext": ...}` (`<= 4,000` chars), never `systemMessage` alone (`systemMessage` is user-UI-only and delivers `0` model tokens).
  - Every single hook output string (`additionalContext`, `stdout`, `initialUserMessage`) MUST stay `<= 8,500` characters (`<= 9,500` UTF-8 bytes) so it never crosses the `10,000`-character platform spill cliff (`docs/standards/context-injection-size-standard.md`, `SID-010` `C-CI01`). Decouple orthogonal concerns into separate sibling hook entries rather than packing unrelated blocks into one payload.

## 3. Cross-Platform `exec` Registration

- Every hook in `.claude/settings.json` must start cleanly on both Windows and Linux without a shell wrapper.
- Register hooks strictly in `exec` form: `"command": "python"`, `"args": ["-I", "-S", "${CLAUDE_PROJECT_DIR}/.claude/hooks/<hook>.py"]` (omit `"-S"` only when PyYAML is required). Never use `sh -c`, `exec`, `command -v`, `/dev/null`, `&&`, `||`, or `2>&1`.
- Under `-I -S`, the script's directory is not on `sys.path`; insert `os.path.dirname(os.path.abspath(__file__))` explicitly before importing sibling helper modules.
- After editing `.claude/settings.json`, verify registrations with `python3 .laiath/scripts/hook_launcher_rewrite.py --check .claude/settings.json` (`exit 0`).

## 4. Protection Gates (Zero False Positives)

- Build a protection gate only after process, quality, and message gaps of the same remediation are closed.
- A Bash protection gate denies only explicit write forms (`>`, `>>`, `tee`, `sed -i`, `cp`, `mv`, `rm`, `truncate`, `dd of=`, `touch`, `mkdir`, `install`, `rsync`, `ln`, `find -delete`) whose operand resolves to protected state inside this repository (or removes an owning ancestor directory). Never deny reads, quoted regexes/globs/heredocs/commit messages, or compound commands that merely mention a protected token.
- One named exception to "inside this repository": `protected-path-gate.py` also enforces the scratch rule (rule `scratch_location`, `.claude/rules/environment-and-shell.md` Temp & scratch) for every agent.
  - It judges the same explicit write forms against the system temp roots: shell writes under `/tmp`, `/var/tmp`, `/dev/shm`, the default `mktemp` location, and `TMPDIR` set outside `.laiath/tmp`; `rm` is allowed (cleanup is ordered).
  - It sits outside `_closed_scope` (an internal error fails open) and has its own battery `.claude/hooks/tests/test_protected_path_scratch.py`.
  - Limits (not judged): paths held in variables or `$TMPDIR/x`, interpreter bodies, `xargs` / `find -exec` operands, `eval` bodies.
- Prove every protection gate change with both the telemetry replay test and the honest-command battery test before landing (`.claude/hooks/tests/test_protected_path_gate.py`).

## 5. Claim-Audit Hook Gate Mechanism

- Before editing a claim-audit hook (`_claim_*.py`, `claim-*.py`, `audit-recursion-guard.py`, `claim_schema.json`), read docs/harness/claim-audit-hook-gate-mechanism.md (Consult rule).

## 6. Question Gates and Session Policy

- **Question gates:** a question deny gives a default: decide with the most reversible option and record it with `decide.py record`. No timeout exists; a plain-text question is judged by the Stop hook (S5). Enforcer: `option-pipeline-auq.py`, `stop-gate.py` (the Stop hook, id `stop-gate`).
- **Session policy without an enforcer:** resume after a stall or 429 is manual (SendMessage the live agent, else a new dispatch citing the old id; enforcer: none); a gateway-limit stop (an API limit ended the turn) is resumed by the platform or the user, no repo hook can start a turn after it and none is registered (enforcer: none); a checkpoint memo at about turn six of a long task is a convention (enforcer: none); `/goal` is a user command, not used by agents (enforcer: none).
