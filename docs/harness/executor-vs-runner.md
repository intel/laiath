---
type: design
---
# Executor vs runner: which execution agent main dispatches

## 1. Purpose and status

Status: normative for the harness flow. This is the one rule that decides which execution agent main dispatches for a named command; every other file points here instead of restating it.

Execution agent by expected duration: `executor` (haiku) for a run at or above the executor threshold (playbook C3), else `runner`; rule: `docs/harness/executor-vs-runner.md`.

Why two agents: the work is judgment-free, so the cheapest model is enough; a long run and a short run differ in how long the agent stays alive, which is why they are two cards.

## 2. Routing key

- The key is the expected duration of the named command: testset `cost: heavy` or `est_min`, a plan or work-package estimate, or a stage's recorded duration. At or above the executor threshold (playbook C3) goes to `executor`; less goes to `runner`.
- No command and no case list decides the route; only the expected duration does.
- Duration unknown -> `runner`.
- Wait caps and tool limits are never routing: they apply to either agent and move no run from one agent to the other.

## 3. What both agents share

- Both run one named command, nothing else: the same boundaries as the `runner` card (`.claude/agents/runner.md`).
- Raw output verbatim, by log path; no file edits, no verdicts, nothing declared fixed or stable.
- Both cards set `omitClaudeMd: true`; the hook rule card and the injected slice are their only copy of the rules.
- The same dispatch gates and dispatch lines apply (section 6).
- The same server-touching and device-reset (TDR) duties apply to both, and the same "PR review runs" section of the `runner` card applies to both.

## 4. Models

`runner` defaults to haiku (judgment-free, below the executor threshold); `executor` is always haiku. Main decides the runner model at dispatch, before the agent runs, by the class table below, so that a haiku runner is never left to discover mid-run that its task needs more care.

Sonnet-required classes: main passes `model: "sonnet"` and the prompt line `RUNNER-CLASS: <class>` (the class name below):

| Class | Commands | Why haiku is not enough |
|---|---|---|
| `env-setup` | `bootstrap_env.*`, `host_ready.py`, venv or toolchain steps, oneAPI or vcvars wrappers | highest failure rate in the usage profile; a failure has many look-alike causes and the correct step is to stop and report the exact missing item |
| `download` | model, weight or dataset fetches, `git clone` of a large repo | needs a `df -h` check before and a clean report of a partial file or quota error |
| `server-gpu` | starting or stopping `laiath-api`, readiness checks, device-reset (TDR) checks | readiness and reset signals are read, not matched |
| `remote-box` | `ssh`, `scp`, `ko_exec`, a command through `$LAIATH_GPU_EXEC` | auth, host-key and network failures must be reported, not worked around |
| `multi-command` | three or more chained commands in one dispatch, or any command whose recovery branch is not named in the brief | the agent would have to choose the next command |

Everything else (a named test or validation case, a build, `run_tests.py`, `pytest`, a git or `gh` read) stays on the haiku default. A dispatch that fits no class and is unfamiliar to main is a `multi-command` case: pass sonnet. The same classes under `executor` (haiku only) are allowed when the command is one fully named script with no recovery branch; otherwise split it into a sonnet `runner` step for the class and an `executor` step for the long wait.

Failure handling for both agents is the catalog in `docs/harness/runner-error-playbook.md`: a class not listed there is reported raw, never improvised.

The usage-profile figures behind the classes (share of runs, failure rates) are in section 4 of that playbook; they are one checkout's heuristic classes, so the table is a starting rule to revise from outcome data.

An old statement that the execution agent is "never haiku" or "sonnet, not haiku" is superseded by the sentence above.

## 5. Continuation after `JOB-RUNNING <task> <log>`

When an execution agent returns `JOB-RUNNING <task> <log>`, its item is not complete: main registers a new `SUBTASK:` item and dispatches a continuation `executor` whose command is `validation_status.py wait <task>` (repeat until `WAIT-DONE`); if that agent returns `JOB-RUNNING` again, main repeats; main closes the original item with `subtasks.py set <tN> completed --evidence <WAIT-DONE line>`.

This holds in interactive and headless runs alike. The detach and wait mechanics (why a job outlives its agent, the wait cap, exit codes 9 and 10) are in `docs/harness/long-validation-runs.md` section 3; they are not copied here.

## 6. Dispatch lines either agent accepts

The lines `FIX-VERIFY:`, `REPO-ULT:`, `AD-HOC-SWEEP:` and `HOST-READY:` are unchanged and valid for either agent, as is the `SUBTASK:` line every dispatch carries. `NEXT: runner REPO-ULT: <task>` stays valid; `NEXT: executor REPO-ULT: <task>` is also valid. Where a doc or test pins the old token, the executor form is appended beside it, never in place of it.

## 7. Mechanisms that name agent types, and executor's status

| mechanism | status for `executor` |
|---|---|
| dispatch gate (`implement-dispatch-gate.py`, head-run and tool checks) | accepted wherever `runner` is gated |
| injector and authoritative agent list (`inject-subagent-context.py`) | same injection as `runner` |
| debug-graph autoflip (`debug-graph-autoflip.py`) | an executor prompt naming `experiment <id> in <graph>` is flipped like a runner prompt |
| subtask owner kind (`subtasks.py` `_OWNER_KIND`) | `executor` -> `validate`, like `runner` |
| subtask autoclose and the `JOB-RUNNING` hold (`subtask-autoclose.py`) | a report that starts `JOB-RUNNING` is held, not completed |
| `claim_schema.json` `downstream_known` | lists `executor` (14 names) |
| `author_agents` | `executor` is NOT an author agent |
| context-size leaf list (`context_size_guard.py`, `REQUIRED_LEAF_OMIT_CLAUDE_MD`) | `executor` is a required leaf with `omitClaudeMd: true` (seven leaf agents) |
| `doc_resolve.py` known agents and `_doc-index.yaml` | `executor` is a known agent; the card and this doc are indexed |
| `gate_replay.py` agent-word pattern | `executor` is matched like `runner` |
| announced-action map (`AGENTS.md`, `ACTION_TOOL_MAP` in `_option_pipeline.py`) | the validation-run entry names `executor` (at or above the executor threshold) or `runner` |

## 8. The word "executor"

The agent `executor` and the claim role `executor` share a word. The claim role names the non-authoring agents `implement`, `runner`, `executor` and `kernel-implement` (they do not author claims); the agent is the haiku long-execution card `.claude/agents/executor.md`, which also holds that role. `docs/harness/claim-authoring-unified.md` points here for the distinction.

## 9. Known gaps

- The harness monitor attributes execution work by the agent type `runner`; an `executor` spawn is not credited by that attribution.
- The injection size of the `executor` card is not measured (see `docs/harness/hook-injection-methodology.md` for the method).

## 10. Where the pointer lives

`AGENTS.md`, `.laiath/workflow-digest.md`, `.claude/commands/laiath/rules-reminder.md`, `docs/_doc-index.yaml`, both cards (`.claude/agents/runner.md`, `.claude/agents/executor.md`), and the validation bullet of `CLAUDE.md`.

## 11. Waiting

Waiting rule (cache TTL, wait caps, poll or end the turn): docs/harness/waiting-time-playbook.md.

## 12. Scope is fixed at dispatch: main splits long executions out

A command expected to run at or above the executor threshold (playbook C3) is never part of a subagent's task. Main splits it out before it dispatches `implement`, `debug` or `check`, registers its own item and runs it through `executor`.

- Dispatch prompt: one line `SCOPE: no command at or above the executor threshold`, plus `DEFERRED-TO-MAIN: <ids>` when the brief names such a command. The dispatch gate does not require these lines yet.
- Brief rows: a ULT row at or above the executor threshold carries `deferred: main`; an `executor` item that main registers runs it, and main attaches the verdict to the stage (`subtasks.py set <tN> ... --evidence`), never the stage agent. `implement-dispatch-gate.py` denies (`stage-long-row`) a Build+ULT stage brief with an undeferred row at or above it; no row is exempt, so a long build row (U1 included) is deferred like any other.
- Closing-report rule: a subagent that finds a step needing a long command does not start it, does not message main, does not dispatch an agent and does not wait; it finishes the rest and ends its turn with a final report naming the command, its expected minutes and the output path. The three cards carry the same `## Scope: no long execution` section. Main decides and dispatches `executor`.
