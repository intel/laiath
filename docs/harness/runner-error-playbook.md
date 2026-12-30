---
type: design
---
# Execution-agent error playbook (runner)

## 1. Purpose and status

Status: normative reference for `runner` (card: `.claude/agents/runner.md`). The routing rule stays in `docs/harness/executor-vs-runner.md`; this file only says what an execution agent does when a call fails.

Both agents are judgment-free: they run one named command and report raw output. They may not diagnose, fix, choose another target or declare a result stable. That leaves a failing call with exactly three honest outcomes: apply the one mechanical step this catalog names (at most once), stop and report, or hand back with `JOB-RUNNING`. A catalog row is therefore a recognition aid (signature, class), one allowed mechanical step, and a forbidden list. It never contains a diagnosis.

Evidence base: a profile of the 524 runner runs of one checkout over 30 days (method in section 6). About 38% of runs had a failed tool result and 5% had three or more. Of 275 failed results, 209 were hook denials; the rest were Python tracebacks, missing files or commands, test failures, one timeout and 29 unclassified. The catalog is ordered by how often a class occurred, not by severity. Waiting rule (cache TTL, wait caps, poll or end the turn): docs/harness/waiting-time-playbook.md.

## 2. Procedure for every failed call

1. Read the whole failure text. A hook denial carries a `NEXT:` line; a test run carries a `FAILED` line and a count such as `321/322 files passed`.
2. Match the signature in section 3. No match: report raw (step 5).
3. Apply the row's mechanical step once. Never repeat the identical call (rule RC15); a second failure of the same class is final.
4. A step that needs a choice (a different target, a fix, an install, a credential, a key, a deletion) is not an execution agent's step: stop.
5. Report: the command, the exit code, the log path, the verbatim failure lines, and one line `class: <row id>` (or `class: unmatched`). No verdict words.

## 3. Catalog

Rows are in observed order of frequency. "Step" is the only action the agent takes; "Never" is the pitfall the row exists to prevent.

| Id | Signature | Class | Step (at most once) | Never |
|---|---|---|---|---|
| E1 | `Hand-back refused: background task ... still runs`, `subagent-live-gate: denied (upward_background_live)`, RC23 | Hand-back sent while own background work is live | End the turn with an empty reply; the completion wakes the agent; hand back once after it. If the job outlasts the window, return `JOB-RUNNING <task> <log>` as the card says | Calling the hand-back again, polling, or sending the report through `SendMessage` to dodge the gate |
| E2 | `bash-background-guard: denied (self-matching-pgrep-loop)` or an unbounded `while`/`until` + `sleep` | A wait loop that matches itself or has no deadline | Use a captured PID (`kill -0 "$PID"`), a bracketed pattern (`pgrep -f '[c]argo ...'`), `run_in_background` and end the turn, or `validation_status.py wait` | `nohup`, a trailing `&`, an unbounded poll |
| E3 | `scope-deny:masked-exit-code`, a command ending in `\|\| true` or one that hides its status | Exit code hidden | Re-issue once with the status kept (`cmd; rc=$?; echo EXIT=$rc`, then report `$rc`) | Reporting EXIT=0 for a pipeline whose first stage failed |
| E4 | Non-zero exit, `Traceback`, `FAILED`, `AssertionError`, `N-1/N files passed` | The named command failed | Report exit code, log path and the verbatim failing lines. For a validation case, the card's one hand re-run rule applies only when the card allows it | Editing a file, retrying with other flags, calling it flaky, comparing with base: the caller does that |
| E5 | `WARNING: file(s) exceeded their runtime budget ... (warning only, not a failure)` | Informational timing line | Copy the line into the report | Counting it as a failure |
| E6 | Foreground call moved to the background, or output cut at the tool timeout (limits: playbook C6, C7) | Tool limit, not a result | Re-issue once detached (`--detach` then `wait`, or `run_in_background`); a call that ran about 600 s to the maximum foreground timeout is `INCONCLUSIVE timeout` | Reporting any result from a timed-out call; splitting the command into guessed shorter ones |
| E7 | `No such file or directory`, `command not found`, `ModuleNotFoundError`, `cargo` not on PATH | Missing path or tool | Registry row `P-ENV-MISSING-TOOL`. Use the documented location once: `.venv/bin/python` for harness commands, `. "$HOME/.cargo/env"` for cargo, `cd laiath` for cargo manifests. Harness scripts under `.laiath/scripts/` run without `-I` (a sibling `common` import fails with it). The `.venv` has no numpy, so a directory-wide pytest selection fails at collection: name the test file in the command | `pip install`, `apt`, `rustup`, `git submodule update` or any install (policy in `.claude/rules/environment-and-shell.md` section 1) |
| E8 | `EDQUOT`, `No space left on device`, `Disk quota used up`, a test write failing beside the command's output file | Disk or quota | Registry row `P-DISK-QUOTA`. One `df -h <dir>` of the failing directory, then report | Deleting files, clearing caches, moving the log elsewhere |
| E9 | `Permission denied (publickey)`, host key prompt, `REMOTE HOST IDENTIFICATION HAS CHANGED` (a changed key is a trust decision: report blocked, main asks the user), `sudo: a password is required`, `Connection refused`, `Could not resolve host` | Access or network | Report raw. Remote calls already use `-o BatchMode=yes -o ConnectTimeout=10` and `sudo -n` | `ssh-keyscan`, typing a password, a second route to the same host |
| E10 | `The tool use was rejected`, a denial naming authorization, push, merge or install | Declined action | Stop and report it as blocked work | Trying the same action through another tool or wrapper (rule RC15) |
| E11 | Another hook denial with a `NEXT:` line (a gate other than E1 to E3) | Hook rule | Read the whole text, follow the named remedy once | A reworded call that routes around the gate |
| E12 | `<tool_use_error>` such as `message must not be empty`, a string where an integer is required | Tool parameter | Correct the parameter once | Treating it as a command failure |
| E13 | `Source went quiet; re-checking for drift after the settle wait` from a test runner | Informational | Wait for the run to finish; report the final summary line | Interrupting the run |
| E14 | A GPU, server or device-reset symptom (TDR, `level_zero` missing, server not ready) | Device state | Registry row `P-DEVICE-NOT-READY` applies (`docs/harness/pitfall-registry.md`); server launch and probe follow `.claude/commands/laiath/start-laiath-api.md`, Agent launch rule | Restarting a server you did not start; killing a process you did not launch |
| E15 | The brief's command belongs to a sonnet-required class (`docs/harness/executor-vs-runner.md` section 4) and the prompt has no `RUNNER-CLASS:` line | Dispatched on the wrong model | Run nothing; hand back `MODEL-MISMATCH <class>` so main re-dispatches with sonnet | Starting the run on haiku and learning the limit from a failure |
| E16 | `validation_status.py run` refuses with `stale-probe-key` after a driver or probe-key edit | The recorded probe no longer matches the probe key | Run `validation_status.py probe <task>` once, then repeat the refused `run`; main dispatches `probe` before any GPU run that follows a driver edit | Using `--force`, or counting the refusal as a case failure |
| E17 | `BASE-STOP branch-changed`, or a run whose box synced no driver file (`never-ran: driver missing`) | The command ran from a checkout on another branch than the task's worktree | Chain the directory change in the same command (`cd <worktree> && <command>`); a `cd` in an earlier call does not persist | Continuing the run from the wrong checkout, or `task.py set-base-commit` (a main decision) |

## 4. Pitfalls seen in the profile

- The most common avoidable error is the hand-back sent while the agent's own background job is still live (E1: 31 of the 275 failed results). The fix is a turn ending with an empty reply, not a second attempt.
- A failing test is the normal output of a validation run, not an execution error: E4 reports it and stops. The 38% failure share is mostly this and hook denials, not broken commands.
- 97% of runs append an exit-code echo. That is correct when it prints the real status of the named command; it is wrong after a pipeline that ends in `tail` or `head` (E3, E4).
- Long jobs: 45% of runs exceed the executor threshold and 8% exceed 20 minutes; they stay with `runner` (`docs/harness/executor-vs-runner.md`). A runner that outlasts its duration threshold hands back with `JOB-RUNNING`.
- Environment setup, downloads and server start are under 3% of runs but fail most often. Their rows are E7, E8, E9 and E14; the agent only reports. Installing is a user action (E7) and a credential or key is never an agent's (E9).

## 5. Maintenance

- Add a row only with an observed signature (hook id and denial text, or error text) and an allowed step that needs no judgment. A step that needs a choice belongs to `debug` or main, not here.
- A harness defect that a row works around goes through `gap_record.py add` in the task that found it.
- A row whose signature is registry-eligible names its registry id from `docs/harness/pitfalls.yaml` (E7, E8, E14 do).
- The cards point here and carry no copy of the table.

## 6. Method of the profile

Local transcripts of this checkout's `runner` subagents for 30 days were parsed read-only: tool calls and results were de-duplicated by tool-use id; a failed result is `is_error`, `Exit code` other than 0, `Traceback` or a denial text; command class is a keyword match on the Bash commands. The figures are one developer's checkout and heuristic classes, so treat them as a shape, not a measurement of the team.
