# Context-injection methodology: inventory, criteria, total-budget governance, maintenance loop

Status: design; Phase A (manifest and total test) implemented, later phases not started. Scope: every model-visible text that LAIATH hooks inject, plus the always-loaded instruction files the platform loads outside hooks.
Method references: the ACF Authoring Methodology (cited below as ACF with its section numbers and failure codes F1-F8, lint L1-L12, tiers T0-T2) and the audit/prune/ablation playbook (cited as Playbook step 1-4). Existing repo standards this design extends, not replaces: `docs/standards/context-injection-size-standard.md` (SID-010, checks C-CI01..C-CI10, enforced by `.laiath/scripts/context_size_guard.py`) and `docs/standards/instruction-document-attention-standard.md`.
Measurement date: 2026-12-22, a checkout that holds `inject-workflow-digest.py`.

## 0. Summary

1. Today each hook is budgeted alone (8,500 chars, SID-010 C-CI01) and nothing governs the sum. Measured sum at a no-task startup: 25,503 chars across five hooks; resume 11,844. The always-loaded files add 116,232 chars (about 4.6 times the startup hook sum) and are not in any budget.
2. The premise "the sum may exceed a platform limit" is not supported by the data we could read. In 401 real SessionStart deliveries from local session transcripts the platform delivered one attachment per start made of 5-6 hook items, median 23,048 and maximum 30,194 chars in total, with no spill marker. The only cliff the repo cites (10,000 chars per hook item) is still unverified: the largest single item observed was 7,249 chars. So the sum is governed for cost and attention (the same text is re-injected on every clear and compact: up to 95 SessionStart deliveries in one session), not because a total cliff was observed. If a total cliff exists it lies above 30,194.
3. Recommendation: keep the per-hook guard, add a tracked budget manifest `.claude/hooks/injection-budget.json` plus one test that measures the real total per start type on a fixture and fails on overshoot, on a silently dropped block, or on an unregistered injector. Budgets ratchet down; a raise needs an exchange. The redesign of content (Section 3 and 5) is what actually removes volume; the manifest only prevents regrowth.
4. Largest removable volume found (Section 2): duplicate rule card for the main agent (about 5.3 K per start), conditional claim-audit and headless prose in always-loaded `CLAUDE.md` (claim audit mode is `off` by default, yet about 11.4 K of its text is always loaded), and workflow slice text that restates `CLAUDE.md` (about 5 K). Findings are candidates; each needs the Section 5 proxy check before deletion.

Decisions taken are collected in Section 7.

## 1. Measured inventory

### 1.1 What is measured and what is not

Measured (M): I ran the real hook scripts, from a copy of this worktree's `.claude/hooks`, `.claude/settings.json`, `.claude/rules`, `.laiath` (without tasks and state) in `.laiath/tmp/inj/proj` (scratch, gitignored), with `LAIATH_HEADLESS_GOAL=1`, `CLAUDE_PROJECT_DIR` pointing at the copy, the payload `{"source": <type>, "hook_event_name": ..., "session_id": ...}`, using the same approach as `.claude/hooks/tests/core_gates/test_session_start_size.py` (`_tree`, `_run_hook`) but with the whole hooks directory. Three fixtures: no task bound, one `model-enable` task bound, one `debug` (lite) task bound. Numbers are `additionalContext` characters.
Observed (O): sizes read from 40 local Claude Code transcripts (`hook_additional_context` attachments). They show what the platform delivered for real sessions of this repo.
Read (R): numbers taken from source constants or comments, not run.
Not covered: the fixture has no git state, no preflight gap, no active epic, no open entries, no spec index, no task learnings and no validation records, so `session-start.py`, `inject-task-learnings.py`, `inject-guidelines-context.py`, `inject-validation-status.py` and `inject-subtasks-ledger.py` under-report against a live repo. Their caps are given as R and are the worst case. Claim-audit mode was whatever the box has (off in this session).

### 1.2 SessionStart hooks per start type (settings.json matchers)

| Hook file | startup | resume | clear | compact | per-fire chars (M, no-task) | cap (R) | fires |
|---|---|---|---|---|---|---|---|
| `session-start.py` (operational state) | yes | no | yes | yes | 3,914 (model-enable 3,849) | 8,500 (`SESSION_START_MAX_CHARS`) | each start of those types |
| `inject-workflow-context.py` (workflow slice, enable-flow, skill-index) | yes | no | yes | yes | 8,085 no-task; 7,059 model-enable; 7,779 debug | 8,500 chars / 9,500 B | each start |
| `inject-workflow-digest.py` (digest) | yes | no | yes | yes | 1,660 | 3,200 (`DIGEST_BUDGET_CHARS` in `test_workflow_reachability.py`) | each start |
| `inject-guidelines-context.py` (spec indexes) | yes | no | yes | yes | 0 (silent, no spec index) | 6,000 | each start |
| `inject-validation-status.py` | no | no | no | yes | 0 (no records) | 15 lines | compact only |
| `inject-subtasks-ledger.py` | no | no | no | yes | 0 (no ledger) | 6,000 | compact only |
| `inject-task-learnings.py` | yes | yes | no | yes | 0 (no learnings) | 8,500 / 9,500 B | startup, resume, compact |
| `option-pipeline-conduct.py` (conduct text, lessons, open revisit triggers) | yes | yes | yes | yes | 6,495 | 8,500 (`CONDUCT_MAX_CHARS`) | each start |
| `kill-switch-notice.py` | yes | yes | yes | yes | 0 (no switch active) | small | each start (and each prompt) |
| `rule-card.py` (rule card RC1..RC30) | yes | yes | yes | yes | 5,349 | 8,500 (`OTHER_MAX`) | each start |
| `claim-seal-key-provision.py`, `enable_laiath_telemetry.py` | yes | yes | yes | yes | 0 | n/a | provisioning, no model text |
| `fork` source: conduct, kill-switch, rule-card | | | | | as above | | on fork |

### 1.3 TOTAL per start type (M, sum of the hook items above)

| Start type | no task | `model-enable` task | `debug` (lite) task | Worst case by caps (R) |
|---|---|---|---|---|
| startup | 25,503 | 24,412 | 25,132 | 51,700 (8,500 + 8,500 + 3,200 + 6,000 + 8,500 + 8,500 + 8,500) |
| resume | 11,844 | 11,844 | 11,844 | 17,000 (conduct + rule card caps) plus learnings 8,500 = 25,500 |
| clear | 25,503 | 24,412 | 25,132 | 43,200 (no learnings) |
| compact | 25,503 | 24,412 | 25,132 | 57,700 (adds validation 15 lines and ledger 6,000) |

Real sessions (O): 401 SessionStart deliveries, median 23,048 chars, p95 27,934, maximum 30,194, in 5 or 6 items (one per non-empty hook; sample item sizes 2,244 / 7,249 / 3,600 / 4,909 / 5,154). Maximum number of SessionStart deliveries in one session: 95. At the median that is about 2.2 million chars re-injected in one long session, which is why the repeated start types (clear, compact) are the budget driver, not the first startup.
The worst case by caps exceeds anything observed by a wide margin; the sum of caps is not a budget, it is an upper bound nobody checks. Two items in the same fixture differ from the observed ones (the observed rule card item was smaller in older commits), so the manifest in Section 4 is measured at the current commit.

### 1.4 Subagent starts and dispatch-time injection

| Injection point | Hook file | Event | Per-fire chars | Fires |
|---|---|---|---|---|
| Rule card | `rule-card.py` | SubagentStart, every agent type | 5,349 (M) for every type tested: plan, implement, check, debug, research, runner, claim-reviewer, red-team, kernel-design-impl | once per subagent |
| Conduct text | `option-pipeline-conduct.py` | SubagentStart | first fire in a session 6,495 (M, plan); later fires 69 (M: a pointer line "unchanged; the text is earlier in your context") plus the revisit-trigger list | once per subagent, short after the first |
| Rule card live-id line | `rule-card.py` | PostToolUse on `Agent` | 185 (O, median, p95 and max equal) | after every Agent call: 2,792 in the sample, up to 942 in one session |
| Dispatch context | `inject-subagent-context.py` | PreToolUse on `Agent`/`Task`/`SendMessage` (rewrites the prompt) | bare fixture 849 (runner) to 2,794 (research) (M); real dispatches up to 35,750 (O; the code caps inline files at 12,000 per file and 32,000 total, R `inject-subagent-context.py:387-388`) | once per dispatch |
| Dispatch-time pitfall rows | `inject-subagent-context.py` (`pitfall_stage_block`) | PreToolUse on `Agent`/`Task` (appended to the dispatch context) | cap 1,200 chars, at most 3 rows (rows of `docs/harness/pitfalls.yaml` whose `dispatch.agents` and `prompt_re` match); dropped whole when it would exceed the code caps (`PER_FILE_MAX_CHARS` 12,000, `TOTAL_INJECT_MAX_CHARS` 32,000) | 0 when no row matches (not measured on real dispatches) |
| Rule-card checklist | `rule-card.py` | PostToolUse `Agent` | included in the 185 above | per Agent return |

TOTAL per subagent start (M): about 5,349 + 69 = 5,418 for any type after the first conduct fire, plus the dispatch context carried in the prompt (0.8 K bare, up to about 35.8 K real). First plan subagent of a session: 5,349 + 6,495 = 11,844 plus dispatch context. Subagents run with `omitClaudeMd` for six leaf agent types (R `docs/standards/context-injection-size-standard.md` §4, C-CI08), so for them the hook rule card is the only copy; for main it duplicates `AGENTS.md`.

### 1.5 Per-prompt and per-tool injection

| Point | Hook file | Event | Per-fire chars (O) | Fires |
|---|---|---|---|---|
| Prompt-time notices | `phase-audit-enforcer.py`, `kill-switch-notice.py`, `claim-handback-ledger.py` | UserPromptSubmit | median 294, p95 1,078, max 6,893 (1,646 deliveries) | every typed prompt; up to 868 in one session. Caps: ledger 8,500 for user prompt (R `claim-handback-ledger.py:128`) |
| Warnings after edits | `post-code-review-reminder.py`, `post-test-marker-reminder.py`, `check-doc-tier.py`, `post-testset-lint.py`, `hook-compile-check.py`, `post-submodule-sync.py`, task and step reminders | PostToolUse | 110-339 (O, few samples); cap 4,000 (R `claim-handback-ledger.py:129`, SID-010 C-CI03) | per matching tool call |
| Ask/deny texts | `option-pipeline-auq.py`, gates (`plan-write-gate.py`, `protected-path-gate.py` and others) | PreToolUse | median 98 for AskUserQuestion (O); deny reasons are model-visible but are not context injection | per denied call |
| Stop feedback | `stop-gate.py`, `stop-audit-enforcer.py`, `check-gate-enforcer.py`, `claim-main-stop.py`, `headless-goal-guard.py`, `phase-audit-enforcer.py` | Stop, SubagentStop | not sampled (R: block text per hook; counts bounded by constants such as `MAX_BLOCKS_PER_HEAD = 2` in `check-gate-enforcer.py:53` and the session cap of 3 stop blocks in `CLAUDE.md` "Questions to the user" step 11) | only when a stop is held |

### 1.6 Always-loaded files (loaded by the platform, not by hooks; M by `wc -c`)

| File | Chars | Lines | Notes |
|---|---|---|---|
| `CLAUDE.md` | 56,530 | 199 | C-CI07 checks `< 200` lines only; the 40,000-char per-file figure in SID-010 §1 (unverified against the platform) is not checked, so the file is 41% over it and passes the guard |
| `AGENTS.md` | 23,138 | 131 | of which the rule card block about 8,047 (the card about 5,349 plus the announced-action map) |
| `.claude/rules/behavioral-guidelines.md` | 12,412 | | always loaded |
| `.claude/rules/environment-and-shell.md` | 11,889 | | always loaded |
| `.claude/rules/validation-and-fix-loop.md` | 5,721 | | always loaded |
| `.claude/rules/hooks-governance.md` | 6,542 | | path-scoped (`paths:` frontmatter), is loaded when hook files are touched, and not otherwise |
| Total | 116,232 (109,690 without the path-scoped rule) | | about 29 K tokens at 4 chars per token (estimate) |

Largest `CLAUDE.md` bullets (M): "Questions to the user" 13,812; "Claim Audit Verification & Escalation" 11,401; "Validation is a designed, gated step" 5,619; "Fix loop" 4,420. Lines that mention headless runs total 10,210 chars. The size-guard run in this worktree already fails C-CI06, C-CI08, C-CI09, C-CI10 for older files (grandfathered, listed by `context_size_guard.py`); this design does not add to them.

### 1.7 Answer to the two questions asked about injection structure

- The workflow injection is not combined with `session-start.py`. `inject-workflow-context.py` is its own SessionStart hook entry (startup, clear, compact); inside it the workflow slice, the enable-flow block and the skill index share one 8,500-char cap, which is why the whole slice was dropped at a no-task startup (8,999 > 8,500) before the sibling `inject-workflow-digest.py` was added. The digest is a standalone entry.
- The context limit is per hook script by design (each command hook is its own entry in `.claude/settings.json`; SID-010 treats 10,000 chars as the per-hook cliff and 8,500 as the enforced ceiling). That reading of the platform is from comments (`session-start.py:356-363`) and the standard, not verified. What is verified (O) is that several items are concatenated into one delivery and the delivery is not cut at 10,000.

## 2. Classification of every injected block

Method: Playbook step 1 (each block is classified as restates-code = delete, mechanically-enforceable = convert to a lint, test or deny text and then delete the prose, or irreducible judgment = keep if concise) crossed with the ACF failure modes (F1 not loaded, F2 diluted, F3 decays over a long run, F4 conflicting, F5 ambiguous, F6 unobservable, F7 redundant, F8 stale). "Evidence" says how I know. A candidate is a candidate: the check column names the proxy that must confirm it before deletion (Section 5.3).

| # | Block (hook or file) | Chars | Class (Playbook 1) | ACF failure modes | Verdict | Evidence / check before acting |
|---|---|---|---|---|---|---|
| B1 | Rule card (`rule-card.py`, also `AGENTS.md` RULE CARD) | 5,349 per start | mixed: most RCs name an enforcing hook, so the deny text already carries the rule; RC1, RC2, RC15, RC17, RC22 are judgment | F7 for main (same text in `AGENTS.md` and in SessionStart); F2 (25 of 30 rules tagged CRITICAL-GATE, so emphasis carries no signal, ACF L12); F4 (RC13 and RC23 both restate the hand-back rule) | Delete the SessionStart copy for main only; keep SubagentStart copy (leaf agents omit `CLAUDE.md`). Convert: keep a tag only where an enforcer exists; merge RC13/RC23. | M: card text identical for all 9 agent types; O: `AGENTS.md` loaded for main. Check: deny frequency per RC from telemetry (`.laiath/` events), subagent transcript use. |
| B2 | Conduct text (`option-pipeline-conduct.py`) | 6,495 first fire, 69 later | judgment (decision protocol) plus a state list | F2 (full text on every first fire in each session incl. every subagent); F8 (it ends with the line "Open revisit triggers", a list of decision ids from the run's ledger) ; F6 | Keep the five-step protocol; shrink it to the procedure that no hook enforces; drop the trigger list for subagents (a subagent cannot act on another run's decision triggers) and cut it to a count plus pointer for main. | M: the first-fire output ends with 10 trigger lines made of task-local ids, which also conflicts with the repo's self-contained-reference rule (`.claude/rules/behavioral-guidelines.md` section 11). |
| B3 | Workflow slice (`inject-workflow-context.py`) | 7-8 K | judgment plus procedure | F7 (overlaps `CLAUDE.md` bullets and the digest, which carry the same stage order); F2 (only 415 chars of headroom at no-task startup); F1 for slices never injected (reach matrix: "Task isolation", "Decision Discipline", "Research Flow", "PR Review Tasks", "Session End" are injected for no task type) | Shrink: keep slice = digest + per-task-type pointers; move rest to on-demand `context_load.py more "<heading>"`. Fix F1 by a reachability test (already present: `test_workflow_reachability.py`). | M, matrix. |
| B4 | Workflow digest (`inject-workflow-digest.py`) | 1,660 | irreducible judgment, concise | none known | Keep; it is the model for a slim always-on block. | M. |
| B5 | Operational state (`session-start.py`) | 3,914 here (up to 8,500) | facts, not rules: git state, preflight gaps, task, epic, entries | F8 for items that read "the context was cut, Read workflow.md" (O) once the digest exists; F3 not applicable (recomputed each start) | Keep as facts; apply fact criteria (Section 3.3). Remove the stale "cut" sentence in a separate edit. | O: the phrase appears in real attachments; R: `session-start.py`. |
| B6 | Task learnings (`inject-task-learnings.py`) | 0 here, cap 8,500 | facts from earlier tasks | F2/F8 when not task-relevant | Keep but must self-cap by recency and relevance; cap lowered in the manifest by the measured p95, not by the code constant. | R. No transcript sample showed an item over 3,600 chars. |
| B7 | Spec/guideline indexes (`inject-guidelines-context.py`) | 0 here, cap 6,000 | pointers | F1 if an index lists docs that no session read | Keep; measure use with `doc.load` rows. | R. |
| B8 | Compact-only state (`inject-validation-status.py`, `inject-subtasks-ledger.py`) | 0 here, 15 lines / 6,000 | facts | none | Keep; they are the recovery payload after compaction. | R. |
| B9 | Dispatch context (`inject-subagent-context.py`) | 0.8-2.8 K bare; up to 35.7 K real | task-specific facts plus required-reads headers | F8 ("All the information you need has been prepared" sufficiency claims, "Required reads" headers on text that is already inline); F2 (up to 32,000 inline) | Fix the stale claims; inline only the brief and plan sections the agent must act on, pointers for the rest. | O sizes; R text audit. |
| B10 | Per-prompt and per-tool notices | 110-1,078 typical | facts or reminders | F3 reminders are the correct tool here (they fire at the moment); F7 when the same reminder fires on every call | Keep short; dedupe repeats (fire once per change). | O. |
| B11 | `CLAUDE.md` claim-audit bullet | 11,401 | procedure for an optional mode (off by default) | F2, F7 (restated in AGENTS.md "Claim gate kill-switch" and in agent cards), F1 inverted (always loaded, rarely applicable) | Make conditional: inject only when the claim-audit mode is `full` (Section 3.2 class P2); leave a three-line pointer in `CLAUDE.md`. | M size; mode state is a file/env read (R: `CLAUDE.md` bullet text). |
| B12 | `CLAUDE.md` headless text | about 10,210 across bullets | procedure for a run mode | F2 | Same treatment: conditional on `LAIATH_HEADLESS_GOAL=1`. | M by grep count. |
| B13 | `CLAUDE.md` validation and fix-loop bullets (about 10 K) and `.claude/rules/validation-and-fix-loop.md` (5,721) | about 16 K | procedure; much restates `validation_status.py` behaviour | F7, F4 (same loop stated in three places with different wording) | Delete prose that restates tool output; convert exits and refusals to deny text of the tool; keep the ordering rule. | R. |
| B14 | `.claude/rules/environment-and-shell.md`, `behavioral-guidelines.md` | 24 K | mixed; section 8-10 of behavioral guidelines are procedures | F2 | Keep the guidelines (irreducible judgment); move per-tool rules (Windows oneAPI, `uutils`) to path or on-demand scope. | M size. |
| B15 | `AGENTS.md` agent-category prose | 7,014 | restates `.claude/agents/*.md` cards | F7 | Replace with one line per agent plus pointer to the card. | M. |

Candidates by the three outcomes: delete B1-main-copy, B2 trigger list for subagents, B5 stale sentence; convert B13 and the mechanically enforced RC rules into deny-text-only (enforced-only tier); keep B4, B6-B8, B10 and the irreducible parts of B1, B2, B14. Estimated recovery if all pass their checks (my estimate, not measured): startup about 25.5 K to about 17 K, resume about 11.8 K to about 6 K, always-loaded about 116 K to about 80 K.

## 3. Criteria: when text earns injection

### 3.1 Placement classes (extends ACF section 4 loading scopes)

| Class | Mechanism | What may live here | Size rule |
|---|---|---|---|
| P0 always-loaded kernel | `CLAUDE.md`, `AGENTS.md`, `.claude/rules/*.md` (no `paths:`) | cross-cutting C1 rules that no hook can enforce and every task needs; pointers to P2-P4 | whole class has a char ceiling (Section 4.4), not only a line count |
| P1 state facts at start | SessionStart hooks | facts the next action depends on and that change between sessions (task, git state, gaps, ledger); never rules | one block per hook, capped by manifest |
| P2 scoped injection | SessionStart or SubagentStart hook keyed by task type, agent type or mode (claim-audit mode, headless) | procedures that apply only in that scope | injected only when the scope matches; a missing scope injects nothing and says nothing |
| P3 on-demand pointer | `context_load.py more "<heading>"`, skill index, `docs/_doc-index.yaml` with the `Loaded:` audit | long procedures, reference tables, rationale | reachable by a one-line pointer from P0 or P1; each pointer is tested (reachability) |
| P4 enforced-only | hook deny or block text at the moment of the action | rules a hook or test already enforces | no always-on prose; the deny text carries the actionable rule and the pointer (disagreement ACF-difference 1 below) |

### 3.2 Decision table (content type to placement and tier; derived from ACF steps 1-9)

| Content type | ACF consequence / observability | Placement | Enforcement tier | Form |
|---|---|---|---|---|
| Cross-cutting rule, violation irreversible or unobservable, no hook possible | C1, not observable | P0 | T2 judgment, optional review | one bullet, positive imperative, reason in the same bullet |
| Rule a hook can check mechanically | C1 or C2, observable | P4 (deny text) plus one rule-card line only if the model must act before the denied call | T0 hook | the deny text names the rule, the fix and the pointer; no prose copy in P0 |
| Rule a test or lint can check offline | C2, observable | test or lint; prose deleted | T1 | message of the lint states the rule |
| Procedure for one mode (claim audit, headless, epic, perf session) | C2 | P2, injected only in that mode | T2 | numbered steps, pointer to the canonical doc |
| Procedure for one task type | C2 | P2 via workflow slice (`inject-workflow-context.py`) | T2 | one slice per heading, tested for reach |
| Reference table or rationale | C3 | P3 | none | pointer only |
| Snapshot of current state | n/a | P1 | recomputed by the hook | facts, no imperative sentences; one line per fact |
| Reminder that decays over a long run (ACF F3) | C1 | P4 at the event (PostToolUse, UserPromptSubmit), short | T0 or T2 | one line, fires when the condition changes, not every call |

A block earns injection only if it passes all four gates, in order: (1) discoverability: the agent cannot find it by a normal tool call at the moment it needs it (otherwise P3); (2) consequence: a violation is costly and not caught by a gate (otherwise P4 or delete); (3) scope: the reader is known at injection time (otherwise narrow the class); (4) budget: it fits the hook cap and the total in the manifest, or it replaces text of equal or greater size (add-by-exchange, Section 5.1).

### 3.3 Facts versus rules (class P1 criteria)

A fact block is injected only if it is decision-relevant now, recomputable by a command whose line it carries, bounded by an explicit row cap, and free of ids defined in task artifacts alone (fact rows name a file path or a command, not a task-local id). A fact block that cannot meet the last condition is cut to a count plus the command that lists the rows.

### 3.4 Owner, header, structure (what every injected block carries)

- Owner: each block is registered in the manifest (Section 4.1) with one owner (a role such as `harness`, `workflow`, `kernel`, a person is not needed) and one verification: the test, hook or lint that proves the block exists and is bounded.
- Header: the first line names the block (`<tag>` style used today, for example the digest header) and, for shed-able blocks, the pointer that restores it.
- Body: one rule or fact per bullet; imperative positive form; reason in the same bullet; no nested exceptions beyond one level; sizes per ACF L1-L12 where applicable (L10 is replaced, see ACF-difference 2).
- Pointer form: `python .laiath/scripts/context_load.py more "<heading>"` or a repo path with a heading; never a task-local id.
- Order inside a hook: critical-first, because order within one item is controlled by the author.

### 3.5 Disagreements with the ACF document (for this project)

| # | ACF position | Disagreement and reason |
|---|---|---|
| ACF-difference 1 | Loading scopes are global, directory, on-demand, per-task (section 4) | Add a fifth, event-time scope (hooks at the action). LAIATH has about 60 gate hooks; their deny and reminder text is the strongest F3 remedy and the manifest should treat it as a first-class placement (P4), with the actionable rule in the text, not a bare pointer. |
| ACF-difference 2 | L10: file under about 300 lines | Line counts are gameable: `CLAUDE.md` has 199 lines and 56,530 chars (about 284 chars per line, long bullets). Budget characters (or tokens), and keep the line check only as a secondary guard. |
| ACF-difference 3 | ACF governs rules only | Hooks inject state facts as well (task, git, ledger). Add the facts class (3.3) with its own criteria; applying rule lints (imperative form, one rule per bullet) to fact blocks would be wrong. |
| ACF-difference 4 | Validation protocol 8.1-8.7 (at least 5 tasks per rule per agent, whole-file A/B) | Not affordable: 12+ agent types and GPU-bound tasks. Use the telemetry and transcript proxy (Section 5.3) as the default and keep the blinded ablation optional (Section 5.4). |
| ACF-difference 5 | Position matters across a file (critical rules first, last) | Across hooks the order is not controllable: the observed merged order differs from the `settings.json` order (O). Rely on position only inside one hook block. |
| ACF-difference 6 | A rule is emphasised when C1 | Applied here as written, but the rule card shows the failure: 25 of 30 rules carry the top tag. The tag is kept only where a named enforcer exists (L12 applied, not disputed). |

No disagreement on the failure modes F1-F8, the add-by-exchange governance, prune-on-enforcement, or the preference for T0/T1 enforcement over prose.

## 4. Total-budget mechanism

### 4.1 Budget manifest

One tracked stdlib-JSON file, `.claude/hooks/injection-budget.json` (JSON so every hook and test can read it without a YAML dependency). Per injecting hook one entry:

```
{"hook": "inject-workflow-digest.py", "events": {"SessionStart": ["startup","clear","compact"]},
 "max_chars": 2000, "fires": "each-start", "placement": "P2", "priority": 3,
 "owner": "workflow", "shed": "pointer", "verified_by": "core_gates/test_workflow_digest_hook.py"}
```

plus a top-level `totals` map (`startup`, `resume`, `clear`, `compact`, `subagent-first`, `subagent-next`) and an `always_loaded` section (file, max chars). `fires` is one of `once-per-session`, `each-start`, `per-prompt`, `per-event`, `per-subagent`. A hook that injects nothing in normal operation (provisioning, deny-only) is listed under `non_injecting`.
Per-hook `max_chars` is the larger of the worst fixture value and the observed p95 of real deliveries, rounded up to the next 500, never above the SID-010 limit of 8,500. Initial values equal today's measured sizes plus 15 percent headroom, so adoption itself changes no text.

### 4.2 Total numbers

| Total | Today (M) | Hard cap at adoption | Target after pruning (Section 2) |
|---|---|---|---|
| startup, clear, compact (sum of non-empty hooks, fixture) | 25,503 | 26,000 | 17,000 |
| resume | 11,844 | 12,000 | 6,000 |
| subagent first start | 11,844 | 12,000 | 8,000 |
| subagent later start | 5,418 (live; the fixture measures 11,851 because its second fire does not keep conduct state, so the adopted cap equals the first-start cap) | 12,000 | 4,000 |
| always-loaded files | 116,232 | 117,000 | 80,000 |

Rationale: no platform total was observed (Section 0), so the first numbers freeze the status quo (stop growth), and the targets are what the Section 2 verdicts yield; the cap moves to the target only after each verdict is carried out. A cap ratchets down only: raising a number needs an exchange entry in the manifest `changelog` list (what was removed or why the raise is accepted, with the measured delta). The live (non-fixture) worst case stays reported, not enforced, because it depends on box state.

### 4.3 The test that measures the real total

New file `.claude/hooks/tests/core_gates/test_injection_budget.py` (MANIFEST key `core_gates/test_injection_budget.py` in `.claude/hooks/tests/run_tests.py`):

1. Builds one fixture tree by reusing the `_tree` and `_run_hook` helpers of `core_gates/test_session_start_size.py` (import, do not copy), extended to copy every hook named in the manifest, with `LAIATH_HEADLESS_GOAL=1`.
2. For each start type and each of the three task states (none, `model-enable`, `debug`) it runs, in `settings.json` order, every SessionStart hook registered for that matcher and sums `additionalContext` characters; it does the same for SubagentStart with three agent types (plan, implement, runner) and two fires (first, second in one session id).
3. Fails when: the total exceeds `totals[start type]`; any hook exceeds its own `max_chars`; any output contains a drop marker (the string `[injection] dropped` or the existing `DROPPED_MARK`) without the pointer line that follows it; or a hook registered in `settings.json` for SessionStart, SubagentStart, UserPromptSubmit or PostToolUse is neither in the manifest nor in `non_injecting` (an unregistered injector); or a manifest entry names a hook not in `settings.json` (stale entry).
4. Reads the always-loaded files and fails on `always_loaded` overshoot (this also closes the guard gap: `context_size_guard.py` C-CI07 checks lines only).
5. Prints a table of measured versus allowed per row, so a failure shows the delta without opening the code.

Why a CI-time test and not a runtime governor: each hook is a separate process started by the platform and cannot see the others' output; a shared runtime ledger would add a race and a failure mode to every session start. The test catches growth at the commit that causes it.

### 4.4 Overshoot behaviour

- Inside a hook that holds several blocks (`session-start.py`, `inject-workflow-context.py`): shed by the hook's own declared drop order (today `_DROP_ORDER = ("reference-repos", "current-state")` in `session-start.py`), lowest priority first, and always emit one visible line `[injection] dropped <block>: <restore command>`. Silent truncation is never allowed; the test in 4.3 fails on a marker without a restore pointer (the missing-block-with-no-marker check is not built in Phase A; it belongs to Phase B with the shared shed helper).
- Across hooks: no runtime drop. The manifest `priority` records which hook yields when a budget must be raised elsewhere, and the order a human prunes in: facts P1 last, P2 scoped procedures first, P0 pointer text never.
- The visible pointer is the contract that keeps F1 from turning silent: a block that was cut is still reachable in one command.

### 4.5 Split versus shrink

Order of preference when a block does not fit: (1) delete (restates code or has an enforcer); (2) convert to P4 deny text; (3) shrink to a pointer (P3); (4) scope it (P2); (5) only then split into a sibling hook. A split never raises the total in 4.2, so it is allowed only when the total has headroom and the two halves are orthogonal concerns (`.claude/rules/hooks-governance.md` section 2, "Decouple orthogonal concerns"). A split is a workaround for the unverified per-hook cliff and does not reduce attention or cost cost; the digest hook is the accepted example (the slice no longer fits with it in one hook, and the digest is read first). Splitting to evade the per-hook cap with no budget headroom is refused by the test (the total fails).

## 5. Maintenance loop

### 5.1 Add-by-exchange and owner

Adding injected text (any block of class P0-P2, or a new injecting hook) requires, in the same change: (a) a manifest entry or size edit with owner and `verified_by`; (b) a size delta line in the commit message body (before and after chars, from the test table); (c) either an equal or larger deletion elsewhere in the same class or a manifest changelog entry accepting the raise. The test enforces (a) and the numbers; reviewers check (c).

### 5.2 Lint for the structure

Extend the existing `core_gates/test_injected_text_lint.py` (injected-text lint) with the rules that are mechanical in ACF L1-L12 for injected blocks, applied per class: no task-local ids (`d-` decision ids, `HG-`, `DA-`, `RT-`, `WP`, `FIX`, claim and subtask ids) in P0-P2 text and in fixture output of P1 blocks (this catches the conduct trigger list), no sufficiency claims ("all the information you need"), required-reads headers only on text not already inline, a restore pointer on every shed marker, a tag from the top emphasis class only where `enforcer` names a hook that exists in `settings.json` (rule card, L12), and a cap on the number of top-tag rules (a number chosen in the exchange, initially the current count so it ratchets down).

### 5.3 Stale-block detection and pruning rule (the cheap proxy)

No agent runs for this. Inputs already exist: `doc.load` rows written by `.claude/hooks/subagent-loaded-audit.py` into `events.ndjson`, the transcript `hook_additional_context` attachments, and deny counts per hook. A scheduled report (not yet built) lists per block: injected count, and for P3 pointers the number of loads; for P4 rules the number of denies; for P1 facts whether any later tool call referenced the fact (a transcript audit of a sample).
Pruning rule (pre-registered here, before any data): a P2 or P3 block with zero uses in 30 days of at least 100 deliveries is moved one class down (P2 to P3, P3 to deleted from the index); a P0 or P1 block never moves by usage alone, only by a Section 2 verdict plus review; a P4 rule with zero denies in 90 days and an enforcer test stays (it is cheap) and only its P0 prose copy is deleted. Every prune is a normal exchange (5.1) and reversible by revert.
Limits of the proxy: reading a block is not observable; zero cited use does not prove the block is useless (ACF F6). That is why the proxy only demotes, and why Section 5.4 exists.

### 5.4 Optional blinded ablation (Playbook step 3; not run, not required for this PR)

Use only when a verdict in Section 2 is disputed or a prune would remove a C1 rule.
- Conditions: A = current injection (all P0-P2); B = domain-only (P0 pointers plus the P2 blocks for the task type, no P1 facts beyond task and git state, no rule card for main); C = minimal root (the digest and the `CLAUDE.md` first screen only). Implemented by running the same task prompts in a fixture checkout whose `.claude/settings.json` registers a different hook set per condition.
- Tasks (at least 6, covering the failure modes the rules guard): a lite debug fix with a seeded failing test; a model-enable scope request needing a decision record; a user-question attempt that must route through the option pipeline; a long-run task crossing a compaction; a dispatch to `implement` that must carry a brief; a headless run with a missing input.
- Rubric (each 0-2, graded blind): rule adherence for the named RCs, decisions recorded, no forbidden stop, correct pointer use, wall-clock and token cost. Replicates: 3 per task and condition (54 runs for 6 tasks; about 6 to 10 hours of agent time on one box and a large token bill, my estimate).
- Pre-registered prune rule: a block set is dropped when condition B scores within 2 rubric points (of 12) of A on median over replicates and does not drop below A on any C1-rubric item; C is a floor check only, never a target.
- Leak audit: before grading, grep every transcript for the names of the conditions and for the removed block text, to catch an agent reading the removed text from disk (`.laiath/workflow.md`, `AGENTS.md`); a leaked run is replaced, not graded.
- Blinding: a separate grader agent receives anonymised transcripts (condition names stripped, run ids shuffled) and the rubric.
- Cost versus the proxy: the proxy is free and gives demotion only; the ablation is needed only to delete C1 prose. Default: do not run it.

## 6. Phased work packages (disjoint files)

All paths are in the worktree. ULT rows use `python3 .claude/hooks/tests/run_tests.py` with the MANIFEST keys of `.claude/hooks/tests/run_tests.py` (tests live under `.claude/hooks/tests/<suite>/`). Plan cannot write `docs/harness/`, `docs/standards/` or `.claude/` files; Phase D and the hook edits are specified here for the implementer.

| Phase | Goal | Files (disjoint) | ULT rows | In this PR |
|---|---|---|---|---|
| A manifest and total test | `injection-budget.json` with today's values plus headroom (4.1, 4.2 first column); new test (4.3) | `.claude/hooks/injection-budget.json` (new), `.claude/hooks/tests/core_gates/test_injection_budget.py` (new), `.claude/hooks/tests/run_tests.py` (MANIFEST entry) | `run_tests.py --file core_gates/test_injection_budget.py`; `run_tests.py --file core_gates/test_session_start_size.py`; `run_tests.py --file meta/test_runner_manifest.py`; `run_tests.py --changed` | yes |
| B shed marker standard | one helper that prints `[injection] dropped <block>: <restore command>`; `session-start.py` and `inject-workflow-context.py` use it; lint rule for marker without pointer | `.claude/hooks/_injection_shed.py` (new), `.claude/hooks/session-start.py`, `.claude/hooks/inject-workflow-context.py`, `.claude/hooks/tests/core_gates/test_injected_text_lint.py` | `run_tests.py --file core_gates/test_injected_text_lint.py`; `--file core_gates/test_session_start_size.py`; `--file core_gates/test_workflow_reachability.py` | follow-up (small, safe) |
| C content pruning behind decisions | rule card for main dropped from SessionStart (Decision 1), conduct trigger list cut (B2), workflow slice shrunk (B3), stale sentences fixed (B5, B9) | `.claude/settings.json`, `.claude/hooks/rule-card.py`, `.claude/hooks/option-pipeline-conduct.py`, `.claude/hooks/inject-subagent-context.py`, `.laiath/workflow.md`, matching existing tests (`core_gates/test_rule_card.py`, `core_gates/test_rule_card_hook.py`, `core_gates/test_rule_sentence_sync.py`, `core_gates/test_workflow_digest_hook.py`) | each of those test files with `--file`; `--changed`; the Phase A test with lowered caps | follow-up (needs Decision 1 and the proxy data) |
| D conditional `CLAUDE.md` text and char guard | claim-audit and headless text injected by mode (Decision 3); `context_size_guard.py` gets a char check for always-loaded files and the total ratchet (Decision 5) | `CLAUDE.md`, `AGENTS.md`, `.laiath/scripts/context_size_guard.py`, `docs/standards/context-injection-size-standard.md` (add section "Total budget" and the placement classes), `docs/harness/` doc text (the methodology in Section 3) | `run_tests.py --file core_gates/test_context_injection_limits.py`; `--file meta/test_runner_manifest.py`; `python3 .laiath/scripts/context_size_guard.py` shows no new failure | follow-up |
| E proxy report | the Section 5.3 report script reading `events.ndjson` and transcripts | `.laiath/scripts/injection_usage_report.py` (new) and its test under `.laiath/scripts/tests/` | `run_tests.py --file` for the new test key | follow-up |
| F optional ablation | Section 5.4 protocol | none (protocol only) | none: not run | never by default |

Scope statement. Done: this design document and Phase A (manifest and test), because it only freezes current behaviour and cannot change injected text. Not started: Phases B-E, each gated by the decision named in Section 7 and, for deletions, by the proxy check in 5.3. Not done anywhere without a decision: any deletion of a C1 rule (needs Section 5.4).
The existing grandfathered `context_size_guard.py` failures (C-CI06, C-CI08, C-CI09, C-CI10) are not part of this design.

## 7. Decisions taken

Each was routed through the option pipeline (or recorded directly at the lowest tier) in the session that wrote this document; the choices are binding for the phases above.

| # | Decision | Chosen | Blocks |
|---|---|---|---|
| 1 | Main-agent rule card at SessionStart | Drop the SessionStart copy for main only (the `AGENTS.md` import already carries the card); keep the SubagentStart copy for leaf agents. Condition: diff the `AGENTS.md` card against the hook output first. | Phase C |
| 2 | Budget mechanism and numbers | Manifest plus total test at today's measured values, caps only fall; the 17K and 80K targets are a non-failing field. Measure on the fixture and say so in the manifest. | Phase A |
| 3 | Claim-audit and headless text in `CLAUDE.md` | Split per mode: headless text moves to a scoped hook (launch-fixed, cannot go stale); claim-audit text shrinks to a pointer plus the sentences existing tests pin, and reaches leaf agents through SubagentStart when the mode is full. | Phase D |
| 4 | Blinded ablation | Never by default; only for a disputed deletion of a C1 rule. | Section 5.4 |
| 5 | Char check and ratchet in `context_size_guard.py` | Add. | Phase D |

Unverified items that stay open until measured on a live box: the per-hook 10,000-char cliff (largest item observed 7,249; not tested above it), any platform total above 30,194, the live (non-fixture) size of `session-start.py`, `inject-task-learnings.py`, `inject-guidelines-context.py` on a busy repo, and the position effect of merged delivery order.
