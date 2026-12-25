---
description: "Loop-safe behavioral and harness-discipline self-check card for periodic recall during long sessions."
---

# Rules Reminder — Behavioral Guidelines & Harness Discipline

> A loop-safe self-check card. The rules below are **inlined on purpose** so this
> command re-anchors conduct WITHOUT reading CLAUDE.md, AGENTS.md, or any other
> file — keeping per-invocation context cost near zero.

**Slash command**: `/laiath:rules-reminder` — designed for periodic recall via
`/loop` during long autonomous / multi-step sessions:

```
/loop 30m /laiath:rules-reminder
```

---

## Hard rule for THIS command

**While emitting the one-line self-audit open no file** (not CLAUDE.md, AGENTS.md,
docs or code), use no web and no subagents. Read this card, self-audit, emit one
line, continue. This limits this card only and never limits research or doc loading for the task.

---

## A · Behavioral guidelines (CLAUDE.md)

1. **Think before coding.** Don't assume; surface tradeoffs; state assumptions explicitly. Present multiple interpretations rather than picking silently; push back when a simpler path exists; back claims with checked evidence (else say "needs investigation").
2. **Simplicity first.** Minimum code that solves the problem — no speculative features, no single-use abstractions, no unrequested config, no impossible-case error handling.
3. **Surgical changes.** Touch only what you must; clean up only orphans YOUR change created; don't reformat or refactor adjacent working code; every changed line traces to the request.
4. **Goal-driven execution.** Define verifiable success criteria, state a brief plan with a check per step, and loop until verified.
5. **Report every subagent result.** When a subagent result lands, tell the user at once what it returned (verdict, evidence path, next step); never hold a result back for a later summary.

---

## B · Harness key points (AGENTS.md)

- **Phases:** Brainstorm → Research → Design (`plan`: implementation plan + validation test set, S-591) → Implement → Review (`check` review with the design-alignment checklist, in parallel with tier0; `plan` re-spawned only on `contract-wrong`) → Validate (prep → tier0 → tier1 → tier2) → Check gate → Finish.
- **Main agent = orchestrator only.** Route work to subagents (`scope`, `plan`, `implement`, `check`, `debug`, `research`, `red-team`, `task-done-audit`, `runner`, `executor`). Execution agent by expected duration: `executor` (haiku) for a run at or above the executor threshold, else `runner`; rule: `docs/harness/executor-vs-runner.md`; Waiting rule (cache TTL, wait caps, poll or end the turn): docs/harness/waiting-time-playbook.md. All SYCL-ESIMD kernel design/impl → `kernel-design-impl` (`INDEX-kernel` only); root-cause diagnosis ALWAYS goes to `debug` (kernel or not).
- **Tiered routing.** `plan` / `debug` / `check` / `red-team` / `task-done-audit` / `kernel-design-impl` → **opus**; `research` / `implement` / `kernel-implement` → **sonnet**; `runner` → **haiku**; `runner` defaults to haiku (judgment-free, below the executor threshold); main passes `model: "sonnet"` up front for the sonnet-required classes of `docs/harness/executor-vs-runner.md` section 4 (environment setup, download, server or GPU start and stop, remote box, multi-command); `executor` is always haiku. Route by the **most-expensive decision** in a prompt, not its surface verb — split bundled retrieval (`research`, sonnet) from causal/design verdicts (`debug`/`plan`, opus). Tripwire verbs requiring opus: *characterize, analyze, classify, assess, explain why, root-cause, decide, recommend, design.*
- **Distrust the failure signal before asking "why did it fail".** A strong model fed a false premise produces confident-wrong hypotheses (e.g. a gate checking ELF `__llvm_covmap` on Windows PE `.lcovmap`). Verify the symptom against raw ground truth before theorizing about causes — a detector/test/gate can itself be wrong.
- **Feed `debug`/`kernel-design-impl` RAW evidence via file paths, never pre-digested summaries or pasted walls.** None of `runner`, `executor` or `main` may launder hypotheses ("suggests X", "may indicate Y") into handoffs. Write full logs/stderr/dumps to scratch files under `.laiath/tmp/` and pass the file path + brief orientation so recipients `Read`/`Grep` on demand without context bloat or tail truncation.
- **A dispatch prompt lists conflicts, it does not settle them.** A dispatch prompt lists each conflict between sources as an item for the agent to settle (the two statements, each with its file and line), never as a decided outcome such as "the scope file wins"; the agent that reads both sources decides and records the reason. A conflict main has already decided is stated once as a recorded decision with its record, not as an instruction to follow.
- **More GPU boxes:** a sweep on a task whose `gpu-target.json` lists `boxes` gets one execution agent per box (owner: validation-testset §8 Boxes and shared sweeps rule 7); a `MULTIBOX-IDLE` or `MULTIBOX-DISPATCH` line names the idle box's command.
- **Feature-enable close-out & validation test set.** `check` review audits the diff against WP briefs and `<task>/design-alignment.md` (`plan` re-spawns only on `contract-wrong`). Validation runs `prep → tier0 → tier1 → tier2`; `tier1`/`tier2` run only after `tier0` PASS at the same commit, and a task is not done until `tier1` and `tier2` PASS at HEAD.
- **Kernel gates & counters.** `kernel-implement` output requires `kernel-design-impl` opus diff-review + R2R `>= 2x`; escalate `kernel-implement` after 2 build-fix failures, and escalate kernel debug to `/laiath:task-force` after 2 failed fix→verify cycles (extended reference: `.claude/commands/laiath/references/rules-reminder-kernel-and-gpu.md`, do NOT open during `/loop`).
- **Credentials the user pastes:** never write user-pasted credentials/tokens into task files, briefs, prompts, command lines, or commits (`secret-literal-gate.py`); refer by role and ask the user to run the step.
- **Audit and fix-loop discipline:** maintain `<task>/findings-dispositions.md` and cite it in every `task-done-audit`, `red-team`, and fix dispatch (settled `fixed`/`rebutted`/`accepted` rows are not re-raised without contradicting `HEAD` or task-artifact `file:line` evidence). Require consequence sweep, self-review, and `sites touched` in every `plan` fix pass (single-agent fix appends directly to `<task>/findings-dispositions.md`; parallel per-group fix agents return rows for `main` to append once). Each round, check repeat findings and open-vs-closed trend (change approach if a finding repeats or a round opens more than it closes), and stop auditing when `HIGH=0, MED=0` (only `LOW` text nits remain).

### No-pause rule (CLAUDE.md step 19)

An in-scope next step is started in the same turn, and a pause is only for the four question kinds, a user-requested pause, or a named live background wait: make the tool call for the next step first, then write the prose report; a reply that announces a next step of yours ("Next I will run ...", "Now I will ...", "let me ...") without starting it is recorded and blocked as an `announced-step` stop event (start the step in the same turn, or end the last line with a live named background result you wait on). An announced wait names a live result (a running background task id or an agent id ListAgents shows); a line naming neither is an announced step, wait word or not. Waiting is a state, not a step: a closing line that says you are waiting on, or will wait for, a result names a live agent id or background command id that exists now (check ListAgents or the process list first), whether or not tool calls ran in the turn; with nothing live the line is an announced step, the Stop hook blocks it (S8), and the next action that needs no wait is taken in the same turn. The S8 block names the tool for the announced action on a TOOL line; the action-to-tool map is the `Announced-action map` in AGENTS.md.

### Hook denials

When a hook denies a tool call: (1) read the whole denial, not its first line; (2) open the owner file or
line the denial cites; (3) change the input once, as the denial says (the remedy it names), and retry; (4) only
then record a gap (`docs/harness/gap-recording-guidance.md` B1) or pause (`docs/harness/pause-rule-policy.md`).
If the denial names no remedy that applies, record and stop, never retry the same input: a repeat of an
input the hook already denied is a gate event with no state change and counts toward the pause policy.

### Task isolation

Before the first tracked edit: `task.py start` (bind), then `worktree_create.py`. Bind your session's own task first (`task.py start|resume`; `task.py current` prints it) and edit code only in that task's worktree (`meta.worktree`, branch `feat/<slug>`), never on `main`. Use no bare `git stash` (the stash stack is shared by all worktrees). Ignore the pointers, ledgers and artifacts of other tasks. Push of the feature branch and PR create need no authorization (`docs/architecture/task-isolation-worktree.md`); merge into a protected branch needs a person (`context_load.py more "Task isolation"`).

---

## C · Don't reinvent the wheel

**Before hand-rolling any procedure, assume a skill already exists — check
first.** This includes **kernel optimization / compute**, **build**, **starting
or stopping the server**, PR / issue, CI run, WL-test add, benchmark,
token-count, release-notes … nearly all have a laiath skill. Use
it (e.g. `dt-github`, not raw `gh`; `run-ci-local`, not an ad-hoc invocation;
`build-laiath-api` / `start-laiath-api` / `stop-laiath-api`, not bespoke
commands). All SYCL-ESIMD kernel design / optimization is itself owned by a
skill set — route it through the `kernel-design-impl` agent (`INDEX-kernel`),
do not hand-roll. Reinventing a flow a skill already encodes is the most common
avoidable mistake. Only hand-roll when no skill fits — and say so.

**For decisions, reach for `auto-decide`.** Route no-tradeoff / low-stakes
choices through the `auto-decide` skill instead of stalling or over-asking;
reserve explicit user questions for genuinely consequential forks (credentials,
business intent, destructive ops, scope expansion, hard arch conflicts).

---

## D · Git as memory (feature enable / optimize / debug)

Summarize intermediate steps into temporary local commits (`temp(...)` / `wip(...)`) for mid-flight diff/revert, **and fold or drop temp/wip commits before the first push (never push them); no squash on merge** (keep scratch artifacts under `.laiath/tmp/`).

---

## E · Resource hygiene (shared GPU)

**Stop the server the moment a run finishes or errors — never leave it idle.** The
box has ONE shared GPU; an idle `laiath-api` pins its weights + KV pool (tens of GB
of VRAM), so the next build / run / agent OOMs or silently falls back to a worse
path. Shut it down via `stop-laiath-api` (don't hand-roll a kill), and confirm no
`laiath-api.exe` lingers before launching the next.

**Never fan out two server-touching `runner`/`executor`/`kernel-design-impl` dispatches in
parallel — the box only fits ONE loaded `laiath-api` (~12-13GB each).**
Observed failure: two repro dispatches sent together both silently stalled
30+ min; `tasklist` found two orphaned `laiath-api.exe` (~27GB, zero GPU
activity). Serialize: confirm zero `laiath-api.exe` before each launch, run
one to completion + confirmed shutdown, then start the next — even when the
two repros are logically independent (e.g. two different models).

**Model for execution agents:** `runner` defaults to haiku (judgment-free, below the executor threshold); main may pass an explicit `model: "sonnet"` for a command whose output needs more care; `executor` is always haiku. Waiting rule (cache TTL, wait caps, poll or end the turn): docs/harness/waiting-time-playbook.md. The routing key is the expected duration (rule: `docs/harness/executor-vs-runner.md`); duration unknown -> `runner`.

**Every GPU-touching `runner`/`executor`/`kernel-design-impl` run must check for a fresh TDR
dump before returning its report** (mandatory hard boundary, baked into both
agents' frontmatter): `C:\Windows\LiveKernelReports\WATCHDOG\*.dmp` AND
`C:\ProgramData\Microsoft\Windows\WER\ReportQueue\Kernel_141_*` (WER migrates
dumps out of WATCHDOG before you look, so check both, not just the first).
`runner` and `executor` report the dump's existence + path ONLY. `kernel-design-impl`'s own
mechanical reproduce step (Issue-Debug workflow step 1) likewise reports
existence + path only, deferring interpretation to `debug` (step 2) — neither
runs the `gather-tdr-info` skill itself, even though the script
(`embargo/skills/debug/gather_tdr_info_skill/gather_tdr_info.py` (internal only)) does exist in-repo:
invoking it and interpreting its analysis is a diagnostic call, not mechanical
execution, so it stays scoped to the diagnostic-authority agents.
`debug`/`kernel-design-impl` (both carry the `Skill` tool) invoke
`gather-tdr-info` on the handed-off dump path before ranking hypotheses, and
still weigh its `analysis`/`root_cause_hypothesis` fields as input, not an
authoritative verdict.

---

## F · Prove the fix — don't declare "fixed" on one run (or zero)

Reproduce first, patch, then prove under the exact required config for `passes_needed` runs (1 default; 2 for `passes: 2` or uncertainty-set cases, or 1 confirming run after FAIL→PASS on the same code; `INCONCLUSIVE` never counts). **If verification run 1 fails, STOP immediately** (`FAIL-FINAL` until code changes; no tie-break run, no majority vote).

---

## G · Focus the debug on the goal — no attention drift

Spend effort ONLY on what moves the stated goal forward; do not drift into causal archaeology or tangential neighbor wins unless required to solve the target case.

---

## Output (keep it to one line)

After silently auditing your recent actions against A · B · C · D · E · F · G:

- **Drift found** → name it in one line + correct course this turn.
- **Clean** → `rules re-anchored · no drift` and continue.

Never let this card expand: no file reads, no tools, no fan-out.
