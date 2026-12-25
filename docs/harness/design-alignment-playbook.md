# Design-Alignment Playbook (agent-driven)

Use this playbook when a design change (a workflow rule, an isolation model, a commit or merge policy, a naming scheme) must reach every statement in the repo. It covers the whole loop an agent team runs without hand-holding: propose the new design, investigate the old design, research, implement, verify, and correct the whole repo until it agrees with the new design.

**Pass criterion.** Every statement in the repo that touches the new design agrees with it: instructions, agent cards, commands and skills, hook code and hook messages, tool scripts, product code, comments, tests, templates, examples and docs. No stale or conflicting statement remains, except a listed, reasoned exception. The new design is reachable from the first turn of a session. "Done" is proven by the exit gate (section 7), never by the author's belief.

Companion: `docs/harness/design-alignment-lessons.md` (user corrections, pitfalls and harness mechanics learned in the first runs; each item says what to do). Worked examples: `docs/architecture/task-isolation-worktree.md` (task isolation) and the commit-as-provenance policy in that doc.

## 1. Operating principles

1. **The user states intent once.** After that, every in-scope step is started by the agents in the same turn. A pause is allowed only for a credential, a secret, resource access or an authorization a person must give (merge into a protected branch, release, force-push, purge, install); an own-branch push and PR create are free (see `docs/architecture/task-isolation-worktree.md`), for a pause the user asked for, or for a live named background result. An open item is never a reason to stop and ask.
2. **Evidence, not belief.** A claim of "aligned", "fixed" or "verified" names the command, the file:line or the commit that shows it. An unchecked item says "needs investigation".
3. **The whole repo is the scope, the task is the boundary.** Search every statement kind (section 5), not one file name. Do not read or touch another task's state; ignore pointers and records that do not belong to this task.
4. **Prefer a safe fallback to a switch.** Where the old and new behaviour must coexist, design a fallback that keeps a user working (for example resume), not an on/off flag, unless the user asks for a flag.
5. **Reachability is part of the design.** A rule an agent cannot see from the first turn does not exist. The new design gets a short pointer in a startup-injected file.
6. **History is evidence.** Work is committed in clusters, each a unit that can be reviewed and rolled back alone; evidence names the commit it covers (section 6).
7. **Open and deferred items are tracked, not parked.** Each has an owner, a class and a reason; deferred items are re-worked when budget allows ("do not defer what you can still fix").
8. **Health is measured against the base.** The repo stays healthy when every failing test also fails on a clean checkout of the base, and is named as such.
9. **Main orchestrates.** Main edits no code, scripts, hooks or tests; it edits docs and task documents, dispatches repo agents, records decisions and commits clusters.

## 2. Roles and dispatch contracts

Every dispatch carries: the goal, the input files to load, the output path (one the agent's write gate allows), the temp root (`.laiath/tmp/`), the write allow-list, `SUBTASK: t<N>` (and `WP-BRIEF:` for `implement`, `CHECK-MODE:` for `check`), and the line "decide and record, never relay a question".

| Role | Does | Allowed output path | Never |
|---|---|---|---|
| main | triage, design doc, ledger, dispatch, decisions, cluster commits | `docs/**`, task docs | edit code, scripts, hooks, tests |
| `research` (sonnet), one per bullet | investigate old design | `<task>/scope/research-<name>.md` only | edit anything else |
| `plan` | WP briefs from the ledger, testset | `<task>/plan.md`, `wp/*.md`, `design-alignment.md` | write code |
| `implement` | apply one WP of code, script, hook, comment corrections | files named in the WP `## Files` | run tests, commit |
| `debug` | root-cause and fix a failing test or gate | files its fix needs | classify a failure without raw evidence |
| `check` | review a pinned diff; independent closure sweep | `check-findings.md`, `wp/FIX<n>.md` | commit |
| `runner` | run named commands, report raw output | none | judge results, edit files |
| `executor` | run a named command at or above the executor threshold, report raw output | none | judge results, edit files |

Research agents write only `scope/research-*.md`; a dispatch that names another path is refused (seen in the first run, three of four agents). Facts only: an agent that cannot write returns its full report and main saves it.

## 3. The autonomous loop

The team runs a state machine. Main advances it; each state has an entry, an owner, an artifact and an exit. State lives in files so it survives context compaction and session resume: `entries.jsonl` (user requests), `subtasks.json` (dispatches), `alignment-ledger.md` (findings), `decide.py` records (decisions), `harness-gaps.md`, the design doc, the git log.

| State | Owner | Artifact | Exit condition |
|---|---|---|---|
| S0 Intake | main | entry row triaged, `prd.md` goal and pass criterion | every typed prompt has an entry |
| S1 Design | main (+ `plan` for large) | design doc with numbered bullets | each bullet is a checkable rule; open decisions listed |
| S2 Decide | main | `decide.py` records (T1 via option pipeline) | no open decision on a bullet |
| S3 Investigate | `research` x n (parallel) | `scope/research-<bullet>.md` | one report per bullet with file:line evidence |
| S4 Ledger | main | `alignment-ledger.md` | every finding has id, kind, owner, status |
| S5 Plan work | `plan` / main | WP briefs with disjoint `## Files` | each ledger row maps to a WP or a docs edit |
| S6 Correct | `implement` x n, main for docs | diffs, cluster commits | rows set to fixed with commit evidence |
| S7 Verify | `runner`/`executor`, `debug`, `check` | test logs, verdicts | exit gate (section 7) holds |
| S8 Closure sweep | fresh `research` x n | second reports | no new conflict row |
| S9 Close | main | final report, gaps closed, entries closed | all entries closed or blocked with reason |

**Self-management rules for main, every turn:**
1. Read the entry, subtask and ledger status (`entries.py status`, `subtasks.py summary`). Triage every new user prompt first (`entries.py triage`).
2. Pick the next ready item. Start it with a tool call in this turn (dispatch, edit, command). Independent items start together.
3. On a hand-back: relay nothing to the user; classify it, record decisions, update the ledger, set subtask and entry status with evidence, then take the next step.
4. A hand-back that asks a question is decided and recorded by main (T0 at once; T1 or T2 through the option pipeline). Only the four user-only kinds go to the user, after an escalation record.
5. End the turn only on a live named background agent or task id, with an empty or short reply. With nothing live, take the next action instead.
6. After a context compaction, rebuild state from the files above, not from memory; re-run the status commands before acting.
7. Report to the user when something is worth telling (a decision, a failure, a result), briefly and with evidence; do not wait for a reply to continue.

## 4. Phase details

**S1 Design.** One numbered bullet per rule: statement in one sentence; why; the mechanism that enforces it (hook, script, text only); invariants; what it replaces; the compatibility matrix (epics, resume, headless, parallel sub-worktrees, existing task types); the lifecycle end states (create, use, resume, destroy, keep or purge); the rollout mode (default on, fallback, env or file switch). Adjacent capabilities the user may need next (parallelism, destroy, resume) are designed before implementation, not after.

**S3 Investigate (per-bullet research brief).** Input: the new rule, the design doc, the statement kinds, the output path. Output: (1) the old design with file:line evidence; (2) a table `file:line | quoted text | kind | conflict | proposed replacement`; (3) statements that already agree; (4) mechanisms that block or silently undo the rule; (5) missing mechanisms; (6) open decisions with options. Search by behaviour (the verbs, flows, conduct and principles), not only by the changed name.

**S4 Ledger.** One row per finding: id, bullets, `file:line`, kind, action, owner agent, WP, status (open, fixed, rebutted, deferred with class), evidence (commit or test). Duplicates across bullets collapse into one row.

**S6 Correct.** Rules for every edit: correct the source of a statement, then sweep for copies in the same WP; keep startup files within their caps (`CLAUDE.md` under 200 lines; entry files under the content cap); a changed hook-test assertion carries a `# HOOK-CHANGE-TRIAGE <date>:` comment with a verdict inside the lint window; new source files carry the license header; update tests that pin old wording in the same change; keep each file's line endings. Group WPs by disjoint file sets so they can run in parallel sub-worktrees, then merge `--no-ff` into the task branch.

**S7 Verify.** (a) Stale-term manifest: per bullet, regexes of old phrasing plus an allowlist of contexts where they are correct; `git grep -n` over `.claude/`, `.laiath/`, `skills/`, `docs/`, `tools/`, `laiath/`, templates and tests; zero hits outside the allowlist. (b) Targeted tests for each touched script and hook (venv python), then the hook suite `run_tests.py --changed`; every failure is compared with a clean worktree of the base: pre-existing failures are listed by name, branch-caused ones go to `debug`. (c) Lints that read the repo (tmp-location, hook provenance, context caps) run before review. (d) `check` reviews each pinned diff; each LOW finding ends with FIXED, REBUTTED or DEFERRED with a class.

**S8 Closure sweep.** A fresh `research` agent per bullet, given only the rule and the statement kinds (not the ledger), repeats S3 on the corrected repo. Any new conflict row returns to S4.

## 5. Statement kinds to cover

| Kind | Where |
|---|---|
| Entry instructions | `CLAUDE.md`, `AGENTS.md`, `.claude/rules/*`, `.laiath/workflow.md` |
| Agent cards | `.claude/agents/*.md` |
| Commands and skills | `.claude/commands/**`, `skills/**`, `.harness/INDEX*.md`, state machine and flow files |
| Hooks | `.claude/hooks/*.py` logic, deny and notice texts, `settings.json` |
| Tool scripts | `.laiath/scripts/*.py`, `tools/**` |
| Product code | `laiath/**`, `workloads/**` where it embeds the rule |
| Comments and docstrings | next to the code above |
| Tests | assertions and fixtures that encode the old behaviour; doc-contract tests that quote text |
| Docs | `docs/architecture`, `docs/harness`, `docs/features`, `docs/setup`, README files |
| Templates and examples | task and PRD templates, example commands in docs, onboarding text |
| Derived text | monitor views and flow definitions, telemetry labels, injected context |

A bullet is investigated only when each kind is checked or marked not applicable with the directories searched.

## 6. Evidence and provenance

- **Cluster commits.** One commit per cluster: an implement stage, a verified fix, a closed review-finding group, a group of test fixes, a docs batch. Only main commits, on the task's feature branch, message `type(scope): description`, path-limited. Never one all-in-one commit at the end, never latest-state-only.
- **No squash.** Sub-worktree branches merge `--no-ff` into the parent. A PR from the feature branch lands without squash. WIP commits are folded into their cluster or dropped before sharing and are never pushed.
- **Evidence names its commit.** A test run, a review verdict, a decision record and a ledger row cite the SHA (or pin) they cover. A rebase invalidates records keyed by SHA (check verdicts, gate-clear, repo-ult rows, base commit, epic ancestor checks): re-point or re-run them and record the old-to-new map; rebases are rare and happen only before merge. Validation case records are content-keyed and survive while the old objects exist.
- **Rollback.** A cluster is reverted with `git revert` of its commit or merge. Purging branches or archives needs a user-approved record.
- The open decisions on this policy (merge landing mode, rebase and re-pointing, WIP handling, commit trailers, epic stage-exit commit) are decided and recorded with `decide.py` before the shared text changes.

## 7. Exit gate

All must hold; a failed item returns to S4.
1. Every ledger row is closed, or deferred with a class and a reason that is not "no time".
2. The stale-term manifest has zero hits outside the allowlist.
3. The closure sweep found no new conflict row.
4. Targeted tests pass; `--changed` shows only the named pre-existing failures.
5. Every edited hook or test with a changed assertion has its triage comment, and the provenance lint passes at the new HEAD.
6. The new rule is reachable from the startup-injected files and the injection caps pass.
7. Each correction is in a cluster commit that names its ledger rows; evidence names its commit.
8. Known gaps are written in the design doc ("Known gaps"), not left in chat; harness gaps are closed or blocked through `gap_record.py`.
9. Nothing is pushed, merged or purged without a recorded authorization.
10. The final report lists: bullets, counts per kind corrected, exceptions, tests run, pre-existing failures, open gaps with reasons, and decisions the user may want to revisit.

## 8. Tooling status

Plain files and `git grep -n` carry S4 and S7 today. Open work: a script that reads the stale-term manifest and fails on a hit outside the allowlist; a lint test that runs it for the standing manifests; a helper that creates the ledger from the research tables; an entry in `.harness/INDEX.md` for this playbook.
