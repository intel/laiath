# Laiath Instructions

These instructions are for AI assistants working in this project.

<!-- rule-card:begin card -->
```text
RULE CARD (binding; TIER RC<n> [who] [enforcer]; a deny quotes the line by id)
CRITICAL-GATE RC1 [main] [stop-gate] A closing line that announces a step of yours starts it first with a tool call, and a closing line that says you wait names a live agent or task id.
CRITICAL-GATE RC2 [main] [stop-gate] Start an in-scope next step with a tool call in the same turn; pause only for a user-only question or a user-requested pause.
CRITICAL-GATE RC3 [all] [bash-background-guard] Wait on background work by ending the turn; never sleep-poll, nohup or a trailing &.
CRITICAL-GATE RC4 [main] [option-pipeline-dispatch] An option-scout prompt has one standalone line `MODE: T1` or `MODE: T2`.
CRITICAL-GATE RC5 [main] [option-pipeline-dispatch] An option-reviewer prompt carries a standalone line `DIRECTION: <dir>`; T1 uses `general`.
IMPORTANT RC6 [main] [decide] A pipeline record names scout.agent_id and every review agent_id exactly as the Agent results show them.
IMPORTANT RC7 [all] [stop-gate] Record every own choice with `python .laiath/scripts/decide.py record` before the report; only main records T1/T2.
CRITICAL-GATE RC8 [main] [option-pipeline-auq] Ask the user only a credential, secret, resource-access or authorization question; a section 4 one needs a pipeline record (scout, reviewer, not-able-to-decide); escalate record first (exit 0).
CRITICAL-GATE RC9 [main] [implement-dispatch-gate] Every implement dispatch carries one `WP-BRIEF:` line, and headless every subagent dispatch carries one `SUBTASK: tN` line.
CRITICAL-GATE RC10 [main] [headless-main-gate] Main edits no code; it dispatches the owning subagent.
CRITICAL-GATE RC11 [author] [claim-dispatch-gate] Register claims by writing `claims/<agent>-<slug>.yaml` (at most 3 entries) and one `CLAIMS-YAML:` dispatcher call.
CRITICAL-GATE RC12 [author] [claim-author-hold] While your own audit round is open, end the turn; never poll it.
CRITICAL-GATE RC13 [sub] [claim-handback-gate] Call SubagentHandback once, last, after your claim round has a verdict and no child or task runs; an early call is denied (C10 ceiling). After a deny, end the turn. If not granted, return plain text.
CRITICAL-GATE RC14 [main] [gap-file-write-gate] Record a harness gap with `gap_record.py add`, never by editing harness-gaps.md.
CRITICAL RC15 [all] [_option_pipeline] A denied call is never repeated unchanged or routed around: apply its NEXT line once, else report it blocked.
CRITICAL-GATE RC16 [sub] [agent-message-topology-gate] Main may message its children, a subagent its own; a message or hand-back to your dispatcher is held while a child, background task or unmet stop criterion is live; siblings, level-skipping denied.
CRITICAL-GATE RC17 [main] [stop-gate] A `Do you want X or Y` choice, a `Pending owner decisions:` list or an item "held for your approval" in a reply is a decision: record it or route it through /laiath:option-pipeline first.
CRITICAL-GATE RC18 [all] [_claim_step] A `claim_ids:` header is line 1 of the dispatch prompt; a cited id counts only as a PASS whose downstream_agent is that type.
CRITICAL-GATE RC19 [sub] [_claim_author] A Stop block that says end your turn with an EMPTY reply: give no text or one word, no report, no poll; the completion wakes you.
CRITICAL-GATE RC20 [all] [protected-path-gate] A Bash write (>, tee, cp, mv, rm) to a validation record or option-pipeline state is denied: append through validation_status.py or decide.py record; reading is allowed.
CRITICAL-GATE RC21 [main] [_entry_capture] Every typed user prompt is captured as a row; triage each with `entries.py triage` before you end the turn.
CRITICAL-GATE RC22 [main, sub] [stop-gate] Every Stop and SubagentStop gate first looks for a valid pause; with none, stop is denied. Rewording a held closing is not a pause.
CRITICAL-GATE RC23 [sub] [subagent-live-gate] While your own child or background task runs, send no hand-back or upward message: end your turn with an EMPTY reply and wait; a second hand-back after a delivered one is denied.
CRITICAL-GATE RC24 [sub] [implement-tests-gate] Report every cited testset case id and every stage ULT row on its own line with PASS, NOT-MINE or GPU-DEFERRED; an implement runs no test, lint or sweep itself.
CRITICAL-GATE RC25 [sub] [plan-write-gate] A plan agent writes only `.md`, `.yaml` or `.yml` files under `.laiath/tasks/` (design docs go in the task dir), never code, hooks, settings, task.json or *.jsonl.
CRITICAL-GATE RC26 [all] [secret-literal-gate] Write no credential literal (password, token, key) into task files or docs; refer to a secret by its role, never its value.
CRITICAL-GATE RC27 [main] [test-suite-gate] Mark a task completed only after `cargo test --workspace` passes; a confirmed unit-test failure blocks the TaskUpdate.
CRITICAL-GATE RC28 [main] [kernel-validation-gate] Mark a task completed only when every SYCL kernel `.cpp` changed on the branch has a test in `pytorch_reference_test.rs`.
CRITICAL-GATE RC29 [sub] [plan-explore-budget] A plan agent makes at most 45 read-only calls (Read, Grep, Glob, Bash) before plan.md or plan-lite.md exists: batch reads, never re-read a range, then write the plan.
CRITICAL-GATE RC30 [all] [protected-path-gate] Write temp and scratch files only under `.laiath/tmp/`, never `/tmp`, `/var/tmp`, `/dev/shm`, the default `mktemp` location or a `TMPDIR` outside it.
```
<!-- rule-card:end card -->

**Announced-action map** (S8 `TOOL` line; `<id>: <phrase> -> <tool>`, equals `ACTION_TOOL_MAP` in `.claude/hooks/_option_pipeline.py`):
idle-pending: announced idle-pending step -> nothing waits: dispatch the next item with `Agent`, or `entries.py set <id> blocked --reason "<class>: <why>" --evidence <ptr>`
resume-agent: announced resume-agent step -> `SendMessage` to the live agent id (new `SUBTASK: t<N>` item registered first)
dispatch-agent: announced dispatch-agent step -> `Agent` with a repo `subagent_type`; register one `SUBTASK: t<N>` first with `subtasks.py add --owner <agent>`
record-decision: announced record-decision step -> `decide.py record` (T1/T2 through `/laiath:option-pipeline` first)
record-gap: announced record-gap step -> `gap_record.py add|close|block`, never an edit of harness-gaps.md
triage-entry: announced triage-entry step -> `entries.py triage <pid> --entry I<n>` or `entries.py set <id> <status> --evidence <ptr>`
register-work: announced register-work step -> `subtasks.py add --owner <agent> --brief <wp>` or `subtasks.py set <tN> <status>`
task-lifecycle: announced task-lifecycle step -> `task.py create|start|finish`
commit: announced commit step -> `git commit` by pathspec once the work is reviewed
ask-user: announced ask-user step -> `decide.py record --escalate ...` (exit 0), then `AskUserQuestion` in a later turn
edit-code: announced edit-code step -> dispatch the owning agent: `implement` on `wp/WP<n>.md` or `debug` for a failure (main edits no code)
build-ult: announced build-ult step -> `Agent` `implement` on the stage brief `wp/WP-BUILD-ULT*.md`
validation-run: announced validation-run step -> `Agent` `executor` for a run at or above the executor threshold, else `runner`, for `validation_status.py run|probe|wait <task>`
read-search: announced read-search step -> `Read`, `Grep` or `Glob` (or `git grep -n`) in this turn
wait: announced wait step -> end the turn with an empty reply, or state the result plus a live agent or task id
retry-later: announced retry-later step -> `subtasks.py add` with a note and end the turn, or retry now with `Agent`

Every session start, the `SessionStart` hook (`.claude/hooks/session-start.py`)
automatically injects developer identity, git status, session-bound task context,
`.laiath/workflow-digest.md` (all workflow principles, one line each, always), the
type slice of `.laiath/workflow.md` and the `.laiath/spec/` guideline indexes when
any exist (any section: `python .laiath/scripts/context_load.py more "<heading>"`) — no manual command needed.
Read and follow what it injects.

Use the files in `.laiath/` to learn:
- Development workflow (`workflow.md`)
- Developer workspace (`workspace/`)

Other key points:
- **Temp & scratch**: every temp file, directory and worktree goes under `.laiath/tmp/` (tests and tools: `.laiath/tmp/run/`, printed by `python3 .laiath/scripts/laiath_tmp.py`), never `/tmp`;
  the canonical rule and its named exceptions are `.claude/rules/environment-and-shell.md` ("Temp & scratch (canonical rule)").
- **Phases**: Brainstorm → Research → (only on a GGUF task: the task input names a `.gguf` file, or scope marks an ME / own-weights task; `plan` agent in GGUF-analysis mode) GGUF analysis → Scope (`scope` agent, opus: `<task>/scope/scope.json`, `laiath.scope/v2`, written before design; plan L1 is gated on it) → Design (`plan`: implementation plan + validation test set, S-591, and claim formulation in `<task>/claims/<agent>-<slug>.yaml`, `claims/plan-<slug>.yaml` for `plan`)
  → Claim Audit Verification (`CLAIMS-YAML:` registration calls to `claim-audit-dispatcher` of at most 3 claim entries each (`batch_cap` in `.claude/hooks/claim_schema.json`), several calls for more claims, with `claim-step-gate`; author-hold escalation to `AWAITING_MAIN` requires subagent remediation)
  → Implement → Review (`check` review with the design-alignment checklist, in parallel with tier0; `plan` re-spawned only on `contract-wrong`; a re-plan that rewrites the approach or revises the design on user feedback goes through the pre-implement plan review again) → Validate (prep -> tier0 -> tier1 -> tier2) → Check gate → Finish.
  Research-only tasks (`meta.workflow: "research"`) follow the research flow (`/laiath:research-flow`: Frame → Read → Synthesize → Check → Review → Promote) instead, with no scope, plan, testset or implement. A `pr-review` task (external PR review before merge) follows its own fixed review pipeline R0..R6 (`/laiath:pr-review`: intake, PR scope, impact, test design, static review, run, red-team, score), report only: it never posts to GitHub.
- **Claim gate kill-switch**: Interactively, agents never write `.laiath/.claim-gates-off` or set `CLAIM_GATE_BYPASS`: only the user switches a gate off, by running
  `claim_funnel.py flag` or by choosing the approve option of an AskUserQuestion bypass question, whose answer the `claim-bypass-approval` hook writes (one slice, 4 hours at most). On a gate defect, fix first, bypass last: route the defect, record it with `gap_record.py add`,
  write the checkpoint memo, then ask the user for a bypass as a `decide.py record --escalate --user-only-reason authorization` record whose subject is `May I switch on the claim-gate bypass S<n> for <N> minutes ...` (S<n> one of S1-S5, S7; question text carrying the same slice and minutes; options `Allow` and `Cancel`, single select; the hook also accepts `Approve`/`Yes` with a decline word) with the
  evidence: denial text and code, `claim_funnel.py status <id>` with `hold_until`, defect class and source line, slice and shortest expiry, what
  stays unguarded.
  In a headless run (`LAIATH_HEADLESS_GOAL=1`) no person is present to answer: when a gate blocks execution only for that reason, the agent switches it off itself with `python .laiath/scripts/claim_funnel.py flag <slice> --minutes N --reason "<denial code or text>"` (for any slice except S6 and `*`;
  if S6 itself blocks a call, skip that call and list it as blocked in the final report); each call leaves a record row for the final report, and one call lasts at most the 240-minute window (default 60 minutes). Direct file writes, `CLAIM_GATE_BYPASS` and `claim_funnel.py mode` stay user-only in every run.
- **Task isolation**: before the first tracked edit run `task.py start` then `worktree_create.py`, edit code only in the task's worktree (`python .laiath/scripts/context_load.py more "Task isolation"`; `.laiath/workflow.md` "Task isolation"); each session binds its own task pointer `.laiath/.sessions/<sid>.task` (`task.py create|start|resume`); `.laiath/tasks` is a symlink to the primary checkout's artifacts; purge needs user approval.
- Phase transitions gate write-tool access on skill / knowledge references.
- **Skills**: `.harness/INDEX.md` indexes all non-kernel skills. SYCL-ESIMD
  kernel-developing skills are split into `.harness/INDEX-kernel.md` (entry
  `skills/optimization/kernel_optimizer/skills/kernel/kernel-developing/SKILL.md`) and are owned by the
  `kernel-design-impl` agent — all SYCL kernel DESIGN/IMPLEMENTATION must be
  routed there. Diagnosis/root-cause work is different: it always goes to
  `debug` regardless of whether the bug happens to live in SYCL kernel source
  — see the `debug` entry below and `.claude/hooks/kernel-routing-gate.py`
  (which deliberately does not gate `debug`).
- **Knowledge Base**: K-articles live under `docs/architecture/`,
  `docs/harness/`, and `docs/features/`.
- **Authoritative architecture**:
  `docs/architecture/authoritative-architecture.md`.
- **Governance**: `docs/LAIATH_manifesto.md`.
- **Main Agent**: The main agent should only be the rigorous agent orchestrator. The subagents should be used for related tasks.
  **Debug-graph hand-off duty**: when `debug` returns `WAITING ON EXPERIMENT <id> — <graph path>`, the main agent flips that entry's `status` to `"running"` in the JSON file, schedules the execution agent against the graph path + id, then — once it returns — either
  (a) writes the returned raw output path into the entry's `raw_data_path` and flips `status` to `"done"`, or (b) if the execution agent instead reports it could not complete (ambiguous target, or the command errored before producing output), flips `status` to `"failed"` and fills `failure_reason` with a short summary of its report;
  the `debug-graph-autoflip` SubagentStop hook does that flip itself when the runner or executor prompt names `experiment <id> in <graph>`, and main does it by hand only when the hook skipped (entry still `running`);
  either way it then executes the return's `NEXT:` line as written (normally `resume-debug`: SendMessage the live `debug` with a new `SUBTASK:` item, else a new `debug` with the graph path, so it resumes), never a step of its own choosing. (Full field schema: `.claude/agents/debug.md`'s `debug-graph.json Schema` section.)
  **Kernel-debug handoff duty**: when `debug` reports a SYCL kernel root cause deferred to `kernel-design-impl` with a `kernel-debug-handoff.json` path, the main agent passes that FILE PATH to `kernel-design-impl` in the dispatch prompt — never a re-typed/summarized version of `debug`'s findings — so `kernel-design-impl` reads primary evidence directly.
  **`kernel-perf-optimization` hand-off duty**: `kernel-perf-optimization` never calls `Workflow()` itself (the harness never grants subagents that tool regardless of frontmatter) — it stops after writing its launch arguments (contract, workflow_dir, run_id, and `exec_target` when targeting a remote box) to a file and reporting "ready to launch" with that file's path.
  The main agent then: (a) confirms the user has explicitly asked to run the `kernel_optimizer` workflow before calling `Workflow()` — a standing rule for every future run, except in a perf session (`meta.session: perf`) where main launches it once the `run` answer is recorded, with no separate request; (b) launches it with the saved launch-args file, noting the "Transcript dir" and "Run ID" from the launch result immediately;
  (c) once the workflow finishes, pulls the remote run directory back via `skills/optimization/kernel_optimizer/tools/ko_exec.sh get` (only if `exec_target` was used) and collects agent transcripts via `workflow/copy_agent_transcripts.sh`;
  (d) re-spawns `kernel-perf-optimization` with the result so it interprets `final_status` and runs its own review gate (mirroring the debug-graph hand-off duty earlier in this same bullet, and the design-alignment duty described in the Subagent Category bullet below).
- **Subagent Category**: `implement`, `check`, `debug`, `research`, `red-team`, `task-done-audit`, `scope` (opus: up-front scope/research stage before `plan`; writes only `<task>/scope/*.{json,md}` and `<task>/claims/scope-<slug>.yaml`; decides which issue components are in scope and records reference-engine findings; never designs or sets acceptance criteria), `plan`, `kernel-design-impl`, `kernel-implement`, `runner`, `executor`, `profiling`, `kernel-perf-optimization`
  (`debug` = opus diagnose+fix in ONE pass (reproduce → confirm root-cause direction → minimal patch → verify with the case's `passes_needed` recorded runs: 1 by default, 2 only for `passes: 2` or after a same-code FAIL); there is no separate read-only diagnostician — root-cause and fix live in the same strong-model agent so the direction and the patch cannot drift apart.
  Its FIRST question must be "is the failure signal itself trustworthy?" (verify the symptom against raw ground truth before theorizing a cause; a gate/test/assertion is itself code that can be wrong),
  and whoever ran the repro (`main`/`runner`/`executor`) must hand it the UNPROCESSED artifacts via scratch temp files (full logs, exact stderr+exit codes, objdump/section dumps, raw output), never a pre-digested interpretation that propagates the reproducer's or the failing tool's own false premise.
  **`debug` owns ALL diagnosis/root-cause work, no matter what layer the bug lives in — including SYCL-ESIMD kernel bugs.** Do not route a kernel-adjacent bug around `debug` to `kernel-design-impl` just because it might end up being a kernel issue:
  `debug` has the most debug-specific knowledge (the debug decision tree, the reproduce/rank/confirm workflow) and skipping it for kernel-shaped symptoms wastes a diagnosis pass and tokens without any offsetting benefit — the boundary that matters is DESIGN/IMPLEMENTATION authorship of SYCL kernel source, not who is allowed to diagnose it.
  SYCL-ESIMD kernel root causes are the one exception to "diagnose AND fix": `debug` may READ/diagnose (including adding temporary Rust-side diagnostic instrumentation, e.g. hash taps, to localize the bug) but the actual kernel source FIX/DESIGN belongs to `kernel-design-impl` — `debug` hands off a confirmed, ranked diagnosis rather than editing `.sycl`/`.cpp` kernel files itself.
  The dispatch-time gate (`.claude/hooks/kernel-routing-gate.py`) enforces this only for `implement`/`check` (which must never author kernel source) and deliberately does NOT gate `debug`.
  `plan` = design/ADR (opus); writes its own task-scoped documents only (`<task>/plan.md`, `<task>/design-alignment.md`, `<task>/validation-testset.yaml`, `<task>/wp/*.md`, and `<task>/claims/plan-<slug>.yaml` per S-591 — allowlist enforced by the `plan-write-gate` hook, never code/hooks/settings/bookkeeping), hands implementation work to the writer agents.
  **Design-alignment duty**: after `implement` finishes a `plan`-designed change, `check` review (`CHECK-MODE: review <sha>`) audits the diff against the plan, answering the per-task `Design-alignment checklist` in `<task>/design-alignment.md` (`DA-<n>` rows written by `plan`); `plan` is re-spawned only when `check` reports `contract-wrong` or a post-review commit changes a plan §contract.
  `kernel-design-impl` = opus, sole authority for ALL SYCL kernel DESIGN/IMPLEMENTATION (not root-cause diagnosis — that's `debug`'s) AND for its own mechanical kernel build/test/profile-run (no separate kernel-build agent).
  `kernel-implement` = sonnet, mechanical ESIMD translation of a fully-specified `kernel-design-impl` design doc — never makes a design call itself, and the main agent owns the fix-attempt counter across its spawns, escalating to `kernel-design-impl` after 2 failed build/compile-fix attempts on the same failure or immediately for any correctness/race/OOB/determinism issue;
  `runner` defaults to haiku (main passes `model: "sonnet"` up front for the sonnet-required classes of `docs/harness/executor-vs-runner.md` section 4 (environment setup, download, server or GPU start and stop, remote box, multi-command));
  `executor` is always haiku (long runs); rule: `docs/harness/executor-vs-runner.md`; Waiting rule (cache TTL, wait caps, poll or end the turn): docs/harness/waiting-time-playbook.md. Both run build/test/benchmark/CI judgment-free for `implement`/`debug`/`check`, non-kernel — never choose an ambiguous target or declare a result stable.
  **MAIN AGENT RULE**: sonnet-written kernel source from `kernel-implement` is NOT accepted until `kernel-design-impl` (opus) has diff-reviewed it (race/OOB focus) AND the R2R determinism harness has passed ≥2x — a green build/test result alone does not close the task.
  Two formal kernel workflows (defined in `kernel-design-impl.md`): Feature-Enable = `kernel-design-impl` (design+doc) → `kernel-implement` (translate) → `kernel-design-impl` (build/test, then review+R2R≥2x);
  Issue-Debug = `kernel-design-impl` (reproduce) → `debug` (root-cause diagnosis, read-only for kernel source; may hand off ranked hypotheses + confirming experiments, and may test fixes via env-gated host-side instrumentation) → `kernel-design-impl` (fix design/impl from `debug`'s confirmed diagnosis, then verify≥2x, then accept/R2R); `kernel-implement` is NOT used in Issue-Debug.
  Kernel hard-bug escalation: ≥2 failed fix-verify cycles or an unranked root cause → escalate to `/laiath:task-force` debug type with `kernel-design-impl` participating; main agent owns the counter.
  **`profiling`** (sonnet) and **`kernel-perf-optimization`** (opus) are a distinct, separate pair scoped ONLY to the performance-optimization loop on an already quality/functional-ready feature — never route a kernel-enablement, new-model, or new-feature task to either of them, and never route a correctness/quality bug to them (that stays `debug`'s).
  Exception: an epic perf child whose quality child completed (`meta.session: perf`), or a path-mode task whose cursor is a perf session (`task_types.session_of == perf`), counts as already quality/functional-ready, so `profiling` and `kernel-perf-optimization` may be dispatched there; an epic quality child, enablement and new-model bring-up stay excluded.
  The answer is recorded with `epic.py perf-followup <child>` (path mode: `epic.py perf-followup <task>`); a `run` answer authorises dispatching `kernel-perf-optimization`, and in a perf session main launches `Workflow()` without a separate user request (elsewhere the explicit request is still required; hand-off duty above).
  `profiling` measures (LAIATH host trace + vtune-lite (formerly unitrace), `skills/optimization/trace_skill/`) and produces a ranked kernel/host-overhead hotspot table; it is read-only and does not decide or write an optimization.
  `kernel-perf-optimization` takes ONE hotspot `profiling` (or the user) already named and drives the in-tree `skills/optimization/kernel_optimizer` (its own internal design/impl/verify/integration pipeline) to optimize it — it has no hotspot-finding capability of its own, which is why `profiling` must run first.
  A `kernel_optimizer` `integrated` result is NOT sufficient acceptance by itself: `kernel-design-impl` still must diff-review the integrated kernel (race/OOB focus) and the R2R harness must pass ≥2x, exactly as it gates `kernel-implement`'s output, before the main agent commits.)
- The inference engine implementation is in `laiath/`.
