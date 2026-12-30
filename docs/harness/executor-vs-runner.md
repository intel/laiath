---
type: design
---
# Executor vs runner: which execution agent main dispatches

# The execution agent: always runner

## 1. Purpose and status

Status: normative for the harness flow. Every execution run (GPU run, probe, test, benchmark, build, sweep, remote run) goes to `runner`, whatever its duration or mode. This holds in every task type, in lite mode and in the model-enable and feature-enable pipelines. The `executor` card is kept but is not dispatched for these runs: it skipped the post-GPU-run watchdog (TDR dump) check. The file name is kept so that existing pointers stay valid.

## 2. Routing key

There is none: duration, wait caps and tool limits never change the agent.

## 3. Duties of the execution agent

One named command, raw output by log path, no file edits, no verdicts. Card: `.claude/agents/runner.md`, including its post-GPU-run TDR dump check.

## 4. Models

`runner` defaults to haiku. Main decides the model at dispatch.

Sonnet-required classes: main passes `model: "sonnet"` and the prompt line `RUNNER-CLASS: <class>` (the class name below):

| Class | Commands | Why haiku is not enough |
|---|---|---|
| `env-setup` | `bootstrap_env.*`, `host_ready.py`, venv or toolchain steps, oneAPI or vcvars wrappers | highest failure rate in the usage profile; a failure has many look-alike causes and the correct step is to stop and report the exact missing item |
| `download` | model, weight or dataset fetches, `git clone` of a large repo | needs a `df -h` check before and a clean report of a partial file or quota error |
| `server-gpu` | starting or stopping `laiath-api`, readiness checks, device-reset (TDR) checks | readiness and reset signals are read, not matched |
| `remote-box` | `ssh`, `scp`, `ko_exec`, a command through `$LAIATH_GPU_EXEC` | auth, host-key and network failures must be reported, not worked around |
| `multi-command` | three or more chained commands in one dispatch, or any command whose recovery branch is not named in the brief | the agent would have to choose the next command |

Everything else (a named test or validation case, a build, `run_tests.py`, `pytest`, a git or `gh` read) stays on the haiku default. A dispatch that fits no class and is unfamiliar to main is a `multi-command` case: pass sonnet.

Failure handling is the catalog in `docs/harness/runner-error-playbook.md`: a class not listed there is reported raw, never improvised.

## 5. Continuation after `JOB-RUNNING <task> <log>`

When a runner returns `JOB-RUNNING <task> <log>`, its item is not complete: main registers a new `SUBTASK:` item and dispatches a continuation `runner` whose command is `validation_status.py wait <task>` (repeat until `WAIT-DONE`); main closes the original item with `subtasks.py set <tN> completed --evidence <WAIT-DONE line>`.

## 6. Dispatch lines

`FIX-VERIFY:`, `REPO-ULT:`, `AD-HOC-SWEEP:`, `HOST-READY:` and `SUBTASK:` lines go to `runner`.

## 8. The word "executor"

`executor` remains only as the claim role of the non-authoring agents (`claim_role: executor`); it is not an agent type to dispatch.

## 11. Waiting

Waiting rule (cache TTL, wait caps, poll or end the turn): docs/harness/waiting-time-playbook.md.

## 12. Scope is fixed at dispatch: main splits long executions out

A command expected to run at or above the long-run threshold (playbook C3) is never part of a subagent's task. Main splits it out before it dispatches `implement`, `debug` or `check`, registers its own item and runs it through `runner`.

- Dispatch prompt: one line `SCOPE: no command at or above the long-run threshold`, plus `DEFERRED-TO-MAIN: <ids>` when the brief names such a command.
- Brief rows: a ULT row at or above the threshold carries `deferred: main`; a `runner` item that main registers runs it. `implement-dispatch-gate.py` denies (`stage-long-row`) a Build+ULT stage brief with an undeferred row at or above it.
- Closing-report rule: a subagent that finds a step needing a long command does not start it; it ends its turn with a final report naming the command, its expected minutes and the output path.
