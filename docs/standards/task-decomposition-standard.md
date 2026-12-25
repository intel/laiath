---
standard_id: SID-007
name: task-decomposition-standard
description: >
  Governs how an orchestrator evaluates a task's complexity, decides whether it needs one
  dispatch or many, splits it into phases, assigns each phase's model tier per AGENTS.md's
  Tiered model routing directive and Subagent Category list, and schedules those phases in
  series or parallel. Companion to `dispatch-block-standard.md` and
  `dispatch-context-scoping-standard.md`.
load_conditions: >-
  Applies to `.claude/agents/**/*.md`, `skills/**/*.md`, `.harness/skills/definitions/**/*.md`,
  and `docs/standards/**/*.md`.
---

# Task Decomposition Standard

> [!IMPORTANT]
> This file governs *how a task is decomposed before any dispatch happens* — whether it needs one
> dispatch or many (§ 1), how it splits into phases (§ 2), and how those phases are scheduled in
> series or parallel (§ 3). It does not govern dispatch-block syntax or the two-header markdown
> contract for non-phase dispatches — see `dispatch-block-standard.md` for that. It does not
> govern the output-contract shape a dispatched phase's sub-agent response must take — see
> `dispatch-context-scoping-standard.md` for that. Nor does it govern which model tier a given phase
> should use — see AGENTS.md's Tiered model routing directive and Subagent Category list, which this
> file's § 2 hands off to. Where this file's phase-planning could be read as conflicting with any
> companion standard's own text, resolve toward the more specific rule: this file for
> *whether and how many phases exist, and how they're scheduled*, AGENTS.md for
> *which tier once a phase exists*, `dispatch-block-standard.md` for
> *the two-header envelope for any dispatch this file does not otherwise scope*, and
> `dispatch-context-scoping-standard.md` for
> *the shape a dispatched sub-agent's response itself must take*.

______________________________________________________________________

## § 0 — Document Index

| Section                                             | What it covers                                                                                                               | Read when                                                               |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| **§ 1 — Task Complexity Evaluation**                | Three signals for deciding whether a task needs one dispatch or many                                                         | Before planning any task that may need more than one sub-agent dispatch |
| **§ 2 — Phase Splitting and Model-Tier Assignment** | How to name phases and hand off tier selection to AGENTS.md's Tiered model routing directive and Subagent Category list                                              | After complexity evaluation, before authoring any dispatch              |
| **§ 3 — Series vs. Parallel Phase Scheduling**      | The dependency test deciding parallel vs. serial execution, and the required shape for the evaluation write-up itself (§3.1) | Once phases are identified, before dispatching any of them              |
| **§C — Compliance Checklist**                       | Machine-walkable checks for this standard's own rules                                                                        | After using this standard to plan a multi-phase task                    |
| **§P — Prohibited Patterns**                        | Patterns that are never permitted when applying this standard                                                                | Before planning any phase split or schedule                             |
| **§R — Remediation Map**                            | Check-ID → symptom → fix for this file's own `§C`                                                                            | When a `§C` check fails                                                 |
| **§F — Code of Conduct**                            | Prescriptive sequence for planning a multi-phase task                                                                        | Starting any task with more than one dispatch                           |
| **§E — Examples**                                   | A placeholder-audit worked example, a different-domain worked example, and a compliant-versus-non-compliant write-up pair    | When `§C` or `§P` examples are needed                                   |
| **§V — Changelog**                                  | Version history                                                                                                              | Tracking changes                                                        |

______________________________________________________________________

## § 1 — Task Complexity Evaluation

Before deciding whether a task needs one dispatch or many, evaluate it against three signals. None
of these produce a numeric score by themselves — this is a qualitative decision procedure, not a
formula, since reasoning depth and context footprint are judgment calls an orchestrator makes before
any dispatch exists to measure them against.

**Reasoning-loop depth.** Count how many sequential read-decide-verify cycles the task is likely to
require end to end. A task answerable in one pass (read the target, produce one verdict) is
low-depth. A task requiring an initial pass, a corroborating spot-check against that pass's own
output, and a reconciliation step if they disagree (the audit-and-verify pattern § E.1 follows) is
multi-loop — multi-loop tasks are the ones most likely to need phase separation (§ 2) rather than
a single dispatch trying to hold every loop's context at once.

**Context-window footprint.** Estimate how much reference material plus target content one unit of
work requires — not the whole task's total footprint, but the footprint of the single largest
dispatch the task would need if left undivided. A footprint that would force one sub-agent to hold
several independent targets' full content at once, rather than one target plus a small shared
reference package, signals that the task needs splitting into narrower phases (§ 2), each scoped to
a smaller footprint.

**Cluster independence.** Determine whether the task's units of work are mutually independent (N
buckets, N files, N checks whose outcomes do not depend on each other) or require holistic,
cross-cutting judgment that cannot be cleanly separated (a single coherent design decision, a
free-reasoning pass over a whole document's narrative flow). Independent clusters are the strongest
signal for parallel phase scheduling (§ 3); a task with no clean cluster boundary usually stays as
one phase, even if it is otherwise complex.

A task scoring low on all three signals does not need this standard at all — dispatch it as a
single sub-agent per `dispatch-context-scoping-standard.md` §6-§7, or
`dispatch-block-standard.md`'s default two-header contract if it is not itself a family
self-reconstruction dispatch — and stop here. A task scoring high on any one signal is a candidate
for the phase-splitting procedure in § 2.

______________________________________________________________________

## § 2 — Phase Splitting and Model-Tier Assignment

Where § 1 identifies a task as a phase-splitting candidate, break it into an ordered or clustered
set of phases along the boundaries § 1 already found: one phase per independent cluster, or one
phase per reasoning loop that has its own distinct, checkable output. Each phase should be nameable
in one short phrase (e.g. "bucket audit," "spot-check," "reconcile") — a phase whose name requires
"and" to describe is usually two phases.

**Model-tier assignment is a separate decision, made per phase, not per task.** Once a phase exists,
assign its sub-agent's model tier per AGENTS.md's Tiered model routing directive and Subagent
Category list — this standard does not redefine tier semantics or scoring; it only determines that a
phase exists and needs a tier decided. As a starting heuristic: a phase that is mechanical,
well-defined, and low-judgment (a single bucket's grep-and-classify pass) maps to a mechanical
execution category such as `implement`, `runner` or `executor`; a phase requiring holistic judgment, cross-file
reasoning, or free-form assessment (a free-reasoning pass, a reconciliation step, a spot-check
adjudication) maps to a judgment-heavy category such as `plan`, `debug`, `check`, or `red-team` — the
heuristic is not a substitute for checking AGENTS.md's own categorical routing.

**Further splitting within a phase, if ever needed, is a narrower, later decision than this
standard's own phase-splitting.** This standard's phase-splitting happens first and decides whether
phases exist at all, independent of tier. If a phase's internal checks still carry materially
different complexity after this standard's own splitting is done, splitting that single dispatch
further into separate `Agent()` calls per AGENTS.md's tiering — routing each split call to the model
tier its own complexity warrants — is a narrower, later decision, made only within one of this
standard's already-identified phases, never in place of the phase-splitting itself.

______________________________________________________________________

## § 3 — Series vs. Parallel Phase Scheduling

Apply one test per pair of phases: does this phase's dispatch require another phase's
not-yet-produced output as an input? If no, the two phases are independent and may be dispatched in
parallel — a single message with one `Agent` tool call per phase, since neither phase's prompt
needs to embed content the other phase has not yet produced. If yes, the dependent phase must be
dispatched strictly after the phase it depends on completes, with that phase's output (in the shape
`dispatch-context-scoping-standard.md` requires) supplied as the dependent phase's input.

A phase whose only relationship to another phase is that they both examine the same broader task,
with no data dependency between their inputs and outputs, is independent and should be parallelized
— do not serialize phases out of caution alone; unnecessary serialization defeats the reason to
decompose the task at all.

A reconciliation, aggregation, or spot-check phase is, by definition, dependent on every phase whose
output it reconciles, aggregates, or checks — these phases are always serial, gated on the
completion of everything they consume.

### 3.1 — Required Shape for the Evaluation Write-Up

`C-TD01` requires that § 1's three-signal evaluation be confirmed before a single-phase or
multi-phase decision is made, but confirming that the evaluation happened is not the same as stating
what it found. Whenever a task's § 1–§ 3 evaluation is written up — in a plan, a dispatch
prompt, or a session note — the write-up must name three things, not a one-line pass-or-fail
verdict with no reasoning shown:

- **Which signal(s) were checked, and how.** Name which of reasoning-loop depth, context-window
  footprint, or cluster independence was actually evaluated, and state what was counted, measured,
  or compared to reach that evaluation — not merely that "the signals were checked."
- **The resulting decision.** State whether the task was scored single-phase or multi-phase, and
  which signal(s) drove that decision.
- **The scheduling rationale, if multi-phase.** State how the resulting phases were scheduled per
  § 3 — which pairs were parallelized, which were serialized, and the data-dependency test result
  that produced each choice.

A write-up reading only "evaluated; multi-phase, proceed" satisfies no more of this file's own
intent than skipping the evaluation outright — it is unverifiable after the fact, and a reviewer
cannot tell whether the three signals were genuinely weighed or the multi-phase decision was made
first and the evaluation backfilled to justify it. See § E.3 for a compliant-versus-non-compliant
pair.

______________________________________________________________________

## §C — Compliance Checklist

| Check-ID | Applies-when | Check | Correct state |
| --- | --- | --- | --- |
| C-TD01 | A task is being planned that may need more than one dispatch | Confirm § 1's three signals (reasoning-loop depth, context-window footprint, cluster independence) were evaluated first | Evaluated; a multi-phase decision traces to at least one signal scoring high |
| C-TD02 | A task was split into phases | Confirm each phase is nameable in one short phrase without "and" | Each phase name is a single, coherent unit of work |
| C-TD03 | A phase exists | Confirm its model tier was assigned per AGENTS.md's Tiered model routing directive and Subagent Category list, not guessed | Tier traces to a named Subagent Category and AGENTS.md's tiering, or a stated hard-floor override |
| C-TD04 | Two or more phases exist | Confirm each pair was tested for a data dependency before scheduling | Independent pairs parallelized; dependent pairs serialized, gated on dependency completion |
| C-TD05 | A task's § 1–§ 3 evaluation is written up (plan, dispatch prompt, or note) | Confirm the write-up names which signal(s) were checked and how, the resulting decision, and (if multi-phase) the scheduling rationale (§ 3.1) | All three elements present; not a bare pass-or-fail verdict with no reasoning shown |

______________________________________________________________________

## §P — Prohibited Patterns

| Pattern | Reason | Correct alternative |
| --- | --- | --- |
| Dispatching a multi-loop, multi-cluster task as one undivided sub-agent call | Forces one sub-agent to hold every loop's and cluster's context at once, reintroducing context-rot risk | Evaluate per § 1; split into phases per § 2 |
| Guessing a phase's model tier instead of using AGENTS.md's Tiered model routing and Subagent Category list | Produces an unverifiable, vibes-based tier assignment | Assign per AGENTS.md's Tiered model routing and Subagent Category list (§ 2); cite category or override |
| Serializing two phases with no data dependency between them | Defeats decomposition — adds latency with no correctness benefit | Test for a data dependency per § 3; parallelize if none exists |
| A § 1–§ 3 evaluation write-up stating only a pass-or-fail verdict with no signal-by-signal reasoning | Indistinguishable from an unchecked decision; defeats `C-TD01` auditability | Name which signal(s) were checked and how, the decision, and any scheduling rationale (§ 3.1) |

______________________________________________________________________

## §R — Remediation Map

| Check-ID | Symptom | Fix | Fix-owner |
| --- | --- | --- | --- |
| C-TD01 | A multi-phase or single-dispatch decision was made with no recorded § 1 evaluation | Evaluate the three signals; record which one(s) drove the decision | orchestrator-author |
| C-TD02 | A phase's name requires "and" to describe | Split it into two named phases | orchestrator-author |
| C-TD03 | A phase's model tier was assigned without checking AGENTS.md's routing | Check § 2 against AGENTS.md's Tiered model routing and Subagent Category list; fix tier | orchestrator-author |
| C-TD04 | Two phases were serialized with no data dependency, or parallelized despite one | Re-test the dependency; correct the scheduling | orchestrator-author |
| C-TD05 | A write-up states only a pass-or-fail verdict with no signal-by-signal reasoning | Rewrite to name checked signal(s), the decision, and any scheduling rationale (§ 3.1) | orchestrator-author |

______________________________________________________________________

## §F — Code of Conduct

1. **Evaluate task complexity per § 1.** Score reasoning-loop depth, context-window footprint, and
   cluster independence. If all three are low, stop here — dispatch a single sub-agent per
   `dispatch-context-scoping-standard.md` §6-§7 or `dispatch-block-standard.md`'s default
   contract.

2. **Split into phases per § 2**, where § 1 found a phase-splitting candidate. Name each phase in
   one short phrase.

3. **Assign each phase's model tier** per § 2, using AGENTS.md's Tiered model routing directive and
   Subagent Category list — do not guess, and do not assume every phase shares one tier.

4. **Test every phase pair for a data dependency, per § 3.** Parallelize independent phases into a
   single dispatch message; serialize dependent phases, gated on their dependency's completion.

5. **Write up the evaluation and scheduling decision per § 3.1** — name which signal(s) drove
   the decision and, if multi-phase, the scheduling rationale for every phase pair.

6. **Run this standard's own `§C` in full** against the completed decomposition plan before
   authoring any dispatch prompt.

______________________________________________________________________

## §E — Examples

### E.1 — Placeholder-audit dispatch, using this standard's own base example

This standard's own worked example: a 14-bucket placeholder audit. § 1: high
cluster independence (14 largely-independent buckets), moderate reasoning-loop depth (a bucket pass,
then a spot-check pass, then a reconciliation step). § 2: bucket-audit phases are mechanical and
low-judgment (a lower tier); the free-reasoning pass and reconciliation phase require holistic
judgment (a higher tier). § 3: all 14 bucket phases are mutually independent — parallel, single
message, 14 calls; spot-check is dependent on every bucket's output — serial, gated on their
completion; reconciliation is dependent on spot-check — serial, gated on it.

**Compliant write-up (§3.1):** "Checked cluster independence (14 buckets, no cross-bucket data
dependency) and reasoning-loop depth (bucket pass, then spot-check, then reconciliation — three
loops); both scored high, so multi-phase. Scheduling: the 14 bucket phases are parallelized (no
data dependency between them); spot-check is serialized after all 14 buckets complete;
reconciliation is serialized after spot-check." This names the signals checked, the decision, and
the scheduling rationale — not a bare "multi-phase, proceed" verdict.

### E.2 — A different-domain example: a multi-file refactor

A task to rename a widely-used function across 20 files. § 1: high cluster independence (each
file's rename is independent), low reasoning-loop depth (one pass per file, no spot-check needed for
a mechanical rename). § 2: each file's rename phase is mechanical — low tier; a final phase
confirming the build still passes requires broader judgment — a higher tier. § 3: all 20 rename
phases are independent — parallel; the build-confirmation phase depends on every rename completing
— serial.

**Compliant write-up (§3.1):** the write-up does not stop at "independent, parallelize" — it
names cluster independence as the driving signal (20 files, no shared state) and reasoning-loop
depth as low (mechanical, no spot-check phase needed), and states the scheduling rationale (20
parallel rename phases; one serial build-confirmation phase gated on all 20 completing). This is not
the placeholder-audit standard in disguise — the same evaluation-and-write-up discipline applies
to an unrelated task domain without borrowing any audit-specific vocabulary.

### E.3 — Evaluation write-up: compliant vs. non-compliant

**Before (fails `C-TD05`):**

> "Evaluated; multi-phase, proceed."

This is a bare verdict with no reasoning shown — a reviewer cannot tell which signal drove the
decision, whether cluster independence or reasoning-loop depth was even considered, or how the
resulting phases were scheduled. It is unverifiable after the fact.

**After (satisfies `C-TD05`, per § 3.1):**

> "Checked cluster independence (6 independent target files, no shared state) and reasoning-loop
> depth (one pass per file, no spot-check needed) — cluster independence scored high, so
> multi-phase. Scheduling: all 6 file phases parallelized, since no phase's dispatch requires
> another's not-yet-produced output."

**Violation avoided:** the "after" version names the signal checked (cluster independence), how it
was checked (6 independent target files, no shared state), the resulting decision (multi-phase), and
the scheduling rationale (parallelized, per the § 3 data-dependency test) — all three elements
§ 3.1 requires.

______________________________________________________________________

## §V — Changelog

| Version | Date | Changes |
| --- | --- | --- |
| 0.0 | 2026-09-14 | Migrated and adapted for LAIATH: resolved layout paths, redirected model-tier citations from `model-selection-standard.md` to AGENTS.md's Tiered model routing and Subagent Category list, and fixed companion citations. |
