---
standard_id: SID-006
name: dispatch-context-scoping-standard
description: >
  Governs how to construct a well-formed sub-agent dispatch for any delegated task: what enters the
  sub-agent's context — the four Context Package Classes (§6), the Scoped-Dispatch Pattern (§7),
  and its Context Manifest (§7.1) — and the shape of what it must return — the JSON-only
  sub-agent output contract (§8), its cross-dispatch schema-consistency rule (§8.1), and its
  quantifiable-fields requirement (§8.2). Mandates that audit and reconstruction work itself be
  dispatched rather than performed in the orchestrator's own accumulating thread. Companion to
  `task-decomposition-standard.md` and `docs/playbooks/instruction-standards-bootstrap.md`, which
  now owns the audit-scope-compilation procedure formerly at this file's own §3.3.
load_conditions: >-
  Applies to `.claude/agents/**/*.md`,
  `skills/**/*.md`, `.harness/skills/definitions/**/*.md`,
  `docs/lang/**/*.md`, and `docs/standards/**/*.md`.
---

# Dispatch Context Scoping Standard

> **CRITICAL-GATE — Audit and reconstruction work is dispatched, not orchestrator-resident.**
> Before performing any compliance audit or reconstruction pass over a target file, dispatch a
> sub-agent scoped to that one file or named section, per §6-§7, rather than reading the target's
> full content into the orchestrator's own thread and checking it there. The orchestrator carries
> forward only the condensed finding each dispatch returns, never the raw target text, from one
> step or file to the next. A single-line, already-located mechanical correction (e.g. a typo named
> by file and line) may be applied directly without a dispatch; anything requiring the orchestrator
> to read and reason over a target file's substantive content does not qualify for this exception,
> and a task does not get grandfathered into the exception once it grows past this scope — stop
> and switch to dispatch instead. Satisfied-state signal: for every audited or reconstructed file,
> the orchestrator's own transcript shows either a recorded dispatch (a context manifest per §7.1
> plus a returned condensed finding, with the manifest reflecting a SID-007 §1 complexity
> evaluation wherever the task plausibly needed phase-splitting) or a named single-line mechanical
> fix — never a raw excerpt of a target file's substantive content read and reasoned over directly
> by the orchestrator.

> **CRITICAL-GATE — Default-exclude context assembly.** Before assembling context for any
> dispatched sub-agent, include only Task-Scoped and Shared-Minimal content (§6) for that agent's
> specific task; every other artifact — other tasks' rule text, the full changelog, provenance
> files, sibling sub-agents' transcripts — is excluded by default and may be included only with a
> recorded justification (§7). No exceptions, no deferral. Satisfied-state signal: every dispatch
> has a recorded context manifest (§7.1) listing exactly what was included, with a one-line
> justification for anything beyond Task-Scoped and Shared-Minimal.

> **CRITICAL-GATE — Sub-agent output is JSON-only, schema-consistent, and quantifiable.** Every
> sub-agent dispatched under a phase this standard defines returns its entire response as a single
> JSON object conforming to a schema the dispatch prompt embeds — never a markdown-header
> response, and never a hybrid of the two; mixing a structural markdown envelope with a JSON payload
> leaves an orchestrator with two independent, potentially-conflicting validation mechanisms instead
> of one. Every sub-agent dispatched for the same phase, regardless of which specific sub-task it
> covers, uses the identical input and output schema — a divergent, improvised schema between
> parallel dispatches for the same phase has already produced inconsistent verdicts for the same
> input shape in this workspace's own history. Every schema carries explicit count fields for
> anything a sub-agent could under-count or omit (e.g. `scope_count`, `verified_count`,
> `violation_count`); a zero result is a stated `0`, never an omitted field or a missing row. No
> exceptions, no deferral. Satisfied-state signal: every phase's dispatch prompt embeds the exact
> JSON schema(s) required (§8), every response the orchestrator receives parses as JSON with no
> markdown header lines, every parallel same-phase response validates against one identical schema,
> and every count field the schema requires is present with a real integer, never omitted.

> [!IMPORTANT]
> This file governs how a well-formed sub-agent dispatch is constructed: both
> *how much and which content* enters that agent's context (§6-§7.1) and
> *the shape of what it must return* (§8-§8.2). It also requires that audit-or-reconstruction work
> itself be dispatched. It does not sequence `instruction-document-attention-standard.md` (SID-004)
> and `context-scoping-and-compaction-standard.md` (SID-005) for restructuring or authoring an
> in-scope instruction file, and it does not itself define how a compliance audit's full content
> scope is compiled — both of those procedures now live at
> `docs/playbooks/instruction-standards-bootstrap.md`, a plain-markdown playbook with no
> compliance schema of its own. Where this file's condensed wording and a cited standard's wording
> could be read as disagreeing, the cited standard's wording is authoritative.

______________________________________________________________________

## §0 — Document Index

| Section | What it covers | Read when |
| --- | --- | --- |
| **§3.3 — Determining Full Audit Scope Before Dispatch** *(moved)* | Stub — content relocated to `docs/playbooks/instruction-standards-bootstrap.md` §3.3 | Before authoring any compliance-audit dispatch prompt |
| **§6 — Context Package Classes** | Four-tier classification of content by whether a dispatched agent needs it | Before writing any sub-agent's prompt-context bundle |
| **§7 — The Scoped-Dispatch Pattern** | Assembling, justifying, and return-contracting sub-agent context + Context Manifest (§7.1) | Authoring or auditing any orchestrator → worker dispatch |
| **§8 — Sub-agent Output Contract** | Single-JSON-object response matching embedded schema (Class 1 metadata-only or Class 2 full report) | Authoring any dispatch prompt's required return format |
| **§8.1 — Schema Consistency Across Parallel Dispatches** | Identical schema and verbatim verdict rule across parallel same-phase dispatches | Authoring two or more parallel same-phase dispatch prompts |
| **§8.2 — Quantifiable Fields Requirement** | Explicit integer count fields and array-to-count reconciliation | Designing any dispatch response schema |
| **§C — Compliance Checklist** | Machine-walkable checks for dispatch-scoping, output-contract, and audit-mandate rules | After assembling any dispatch or audit-or-reconstruction pass |
| **§P — Prohibited Patterns** | Patterns never permitted when applying this standard | Before any dispatch or audit-or-reconstruction pass |
| **§R — Remediation Map** | Check-ID → symptom → fix for this file's own §C | When a §C check fails |
| **§F — Code of Conduct** | Prescriptive sequence for assembling a dispatch or dispatching an audit/reconstruction | Starting either kind of task |
| **§E — Examples** | Before-and-after pairs for scoped-dispatch, output-contract, and audit-dispatch rules | When §C or §P examples are needed |
| **§Z — Closing Gate Digest** | Verbatim restatement of this file's three Critical-Gate clusters | Final check before treating this file as current |
| **§V — Changelog** | Version history | Tracking changes |

______________________________________________________________________

## §3.3 — Determining Full Audit Scope Before Dispatch *(moved)*

This section's content — the four-step pipeline for compiling a target file's full
compliance-audit scope, the fixed five-dimension baseline, and the two failure modes it exists to
prevent — moved to `docs/playbooks/instruction-standards-bootstrap.md` §3.3, per
`standard-spec.md` §1.1's single-topic, single-abstraction-level rule: compiling an audit's scope
is a distinct topic from this file's own dispatch-construction mechanics (§6-§8.2), even though
both concern dispatch. See that file for the current, authoritative procedure; nothing in this
section survives here.

This file's own `§C` checks (`C-BS24`-`C-BS26`) still enforce this axis, but narrowly: they confirm
a compiled-scope record exists and is well-formed before a compliance-audit dispatch is authored,
not the procedure that produces that record — which `§C` now requires to be run by a dispatched
sub-agent, not the orchestrator itself, since the underlying five-dimension compilation and
`§P`-vs-`§C` comparison require reading full standard content.

______________________________________________________________________

## §6 — Context Package Classes

Before writing any sub-agent dispatch prompt, classify every candidate piece of content into exactly
one of four classes. This classification — not "give the agent everything, it can figure out
what's relevant" — drives what gets assembled. This governs *any* dispatch to a sub-agent, worker,
or delegated task, independent of whether SID-004 or SID-005 restructuring is involved at all.

| Class | Definition | Included in dispatch? |
| --- | --- | --- |
| **Task-Scoped** | The complete rule text for the *one* unit of work this agent executes (one bucket, file, or check) — nothing more or less | Always, in full |
| **Shared-Minimal** | Minimal content every dispatched agent needs (the file's GATE rules, a marker/term glossary, required return format) | Always, kept small — re-audit if it grows past a short block |
| **Orchestrator-Resident** | Content coordinating *across* tasks (full bucket checklist, cross-bucket reconciliation, aggregation/reporting format) | Never — stays with the orchestrator |
| **Excluded-by-default** | Everything else: other tasks' rule text, changelog, provenance, sibling transcripts, prior audit rounds' full reports | Never, unless specific justification is recorded (§7.1) |

A section is Task-Scoped only for the dispatch it was written for — the same bucket text is
Orchestrator-Resident (as one line in a checklist) when the orchestrator is deciding *which* bucket
to dispatch next, and Task-Scoped (in full) once a worker is actually executing it. Re-classify per
dispatch; do not assume a fixed class per section independent of who is reading it and why.

**Why scoping this narrowly matters more as a task's phrasing gets fuzzier.** An orchestrator
handing a sub-agent the *entire* instruction document so that agent can execute *one* task within it
puts every rule belonging to every other task into competition for attention against the one rule
that actually matters for this dispatch — per Anthropic's published guidance on sub-agent
architectures, the correct pattern is a sub-agent with a clean, task-scoped context that returns a
condensed result, not a sub-agent that inherits the full document and self-filters. Chroma's
context-rot research sharpens *why* self-filtering cannot be trusted to compensate for unscoped
context: as "needle-question similarity" (the semantic closeness between the relevant content and
how the task is phrased) decreases, model performance on long input degrades more sharply — real
dispatch instructions rarely quote the target content's exact wording, so this is the common case,
not the exception. The same research's "haystack structure" finding is the sharper, counterintuitive
argument against relying on good organization instead of narrow scoping: models perform *worse*, not
better, at finding a relevant item when the surrounding distractor content is coherently structured
than when it is unstructured — a well-organized-but-unscoped document is not a safe substitute for
not including the distractor content at all. (This finding describes a retrieval task over a
distractor corpus; it does not contradict SID-004's ordering algorithm, which governs a single agent
executing one coherent document as instructions, not searching it for a needle.) Source:
`https://www.trychroma.com/research/context-rot`.

> [!IMPORTANT]
> Do not classify by "the agent is smart enough to ignore irrelevant parts." Context rot is not a
> comprehension failure the model can reason its way past — extra tokens degrade attention on the
> relevant tokens even when the model could, if asked directly, correctly identify which parts were
> irrelevant. The fix is not including them, not trusting selective attention to work under load.

______________________________________________________________________

## §7 — The Scoped-Dispatch Pattern

A sub-agent's context is not "a copy of the parent document with a task pointer added." It is an
assembled package, built fresh per dispatch.

Before building any dispatch prompt, evaluate whether the task needs phase-splitting per
`task-decomposition-standard.md` (SID-007) §1-§3; if it does, follow this standard's own §8 for
the sub-agent's output contract instead of an ad hoc prose return.

**Requirements for a dispatch prompt:**

- States the task identity and the Task-Scoped rule text in full — verbatim from the source
  section, never paraphrased or summarized down, since summarization is itself a lossy compaction
  step that should happen at rule-authoring time (SID-005 §4), not be improvised per dispatch.
- Carries the Shared-Minimal block (§6), and nothing else from Orchestrator-Resident or
  Excluded-by-default classes, unless §7.1 below is satisfied.
- States the required return format and its token budget explicitly (a condensed finding, not a raw
  transcript) — this is what makes the sub-agent pattern actually save context downstream: a
  worker that explores extensively but returns a 1,000–2,000 token distillation keeps the
  orchestrator's own context from inheriting the worker's full working set.
- States the dispatch-depth boundary if the project uses one (e.g. "you may not dispatch a further
  sub-agent"), since an unbounded fan-out defeats the scoping benefit by re-introducing the same
  unscoped-context problem one level down.
- Is itself as short as the task allows — a Task-Scoped block that has grown to cover several
  loosely-related checks is a signal the task itself should be split into separate dispatches, not
  that the context package should grow to match.

### §7.1 — The Context Manifest and Justified Inclusion

Every dispatch that includes anything outside Task-Scoped and Shared-Minimal records a manifest:

```markdown
## Dispatch: Bucket-7-audit-2026-09-04
Included: Bucket 7 (Task-Scoped, full), GATE + marker glossary (Shared-Minimal)
Excluded: Buckets 1–6, 8–14; CHANGELOG.md; provenance/
Justified inclusion: none this dispatch
```

A justified inclusion needs a reason that is specific to *this* task, not a generic "might be
useful": e.g. "Bucket 12's exemption test is a documented precondition for Bucket 1 sub-check 4 —
both included as Task-Scoped for this dispatch" is a justification; "included the changelog in case
it's relevant" is not, and fails §C's inclusion-justification check.

______________________________________________________________________

## §8 — Sub-agent Output Contract

Every sub-agent dispatched for a phase this standard governs returns its entire response as a single
JSON object conforming to a schema the dispatch prompt embeds in full. No markdown header lines (no
`## Task Output`, no `## Execution Summary`) are produced for this dispatch type — this is the
JSON-contract dispatch type `dispatch-block-standard.md` names as an explicit exception to its own
two-header contract; do not layer this standard's JSON inside that file's sentinel-token value or
`## Execution Summary` body. A markdown envelope wrapping a JSON payload gives an orchestrator two
independent validation mechanisms — string-match on headers, schema-match on content — instead
of one, and a sub-agent can satisfy either mechanism while failing the other with no clear signal
which failure occurred; a single JSON object validated against one schema has exactly one way to be
correct.

Classify every phase's output into exactly one of two classes before authoring its dispatch prompt.

**Class 1 — Metadata-only.** The phase's output is an intermediate result consumed only by the
next phase's sub-agent; the orchestrator itself does not need to read or act on its substance, only
route it forward. The sub-agent's JSON response to the orchestrator is:

```json
{
  "phase": "<phase-name>",
  "task_id": "<sub-task-identifier>",
  "status": "<task-appropriate enum value>",
  "summary": "<one to two lines, human-readable>",
  "counts": {
    "scope_count": 0,
    "verified_count": 0,
    "violation_count": 0
  },
  "detail_ref": "<path to the full report file>"
}
```

The full report at `detail_ref` is itself JSON, using a second, separately-required schema — this
is the input the next phase's sub-agent receives. For a compliance-audit-style phase, the top level
also carries an `entries[]` array, one entry per audit dimension the phase covers:

```json
{
  "task_id": "<sub-task-identifier>",
  "phase": "<phase-name>",
  "items": [
    {
      "id": "<item identifier>",
      "status": "<task-appropriate enum value>",
      "evidence": "<finding-specific detail>"
    }
  ],
  "totals": {
    "scope_count": 0,
    "verified_count": 0,
    "violation_count": 0
  },
  "entries": [
    {
      "source_standard": "<which standard governs this dimension>",
      "source_section": "<its specific section>",
      "candidate_count": 0,
      "passed_count": 0,
      "findings": [
        {
          "file": "<path>",
          "location": "<function name, section name, or line — never a bare line number alone>",
          "summary": "<one to two lines>"
        }
      ]
    }
  ]
}
```

The dispatch prompt for a Class 1 phase must embed both schemas in full — the
orchestrator-feedback schema above, and the next-phase input schema — plus the task's own detail
and any reference material's file paths. A sub-agent given only one schema has no way to know the
shape its own written report file must take. `entries[]` is required specifically for
compliance-audit-style phases (the kind `§3.3`-derived dispatches produce); other phase types may
omit `entries[]` if not applicable, but must still carry `items[]` and `totals` as before.

**Class 2 — Full report.** The phase's output is critical to the orchestrator's own decision about
what to dispatch next, and the orchestrator itself must read and act on it. The sub-agent's JSON
response is the same envelope as Class 1, except `detail` replaces `detail_ref` and carries the full
structured result inline — again with `entries[]` required for compliance-audit-style phases:

```json
{
  "phase": "<phase-name>",
  "task_id": "<sub-task-identifier>",
  "status": "<task-appropriate enum value>",
  "summary": "<one to two lines, human-readable>",
  "counts": {
    "scope_count": 0,
    "verified_count": 0,
    "violation_count": 0
  },
  "detail": {
    "items": [],
    "entries": [
      {
        "source_standard": "<which standard governs this dimension>",
        "source_section": "<its specific section>",
        "candidate_count": 0,
        "passed_count": 0,
        "findings": [
          {
            "file": "<path>",
            "location": "<function name, section name, or line — never a bare line number alone>",
            "summary": "<one to two lines>"
          }
        ]
      }
    ]
  }
}
```

The dispatch prompt for a Class 2 phase embeds one schema only — this envelope — since there is
no separate next-phase input file to define; the orchestrator itself consumes `detail` directly. A
response carrying both `detail` and `detail_ref`, or neither, fails this standard's `§C`.

**Choosing the class.** If the orchestrator's only role after receiving a phase's output is to pass
it, unread in substance, to the next phase, classify Class 1. If the orchestrator must read the
output to decide what happens next — whether to retry, escalate, change the remaining plan, or
stop — classify Class 2.

### §8.1 — Schema Consistency Across Parallel Dispatches

Every sub-agent dispatched for the same phase — even when each covers a different specific
sub-task (a different bucket, file, or target) — uses the identical input schema and the identical
output schema, including the identical enum values for `status` and the identical definition of what
counts as `scope_count`, `verified_count`, and `violation_count` for that phase. State the phase's
verdict rule identically, verbatim, in every parallel dispatch's prompt — this workspace has
already observed the failure mode a restated-per-prompt verdict rule produces: the same
empty-population input shape was scored `PASS` by one parallel sub-agent and `N-A` by another in the
same pass, because the rule was paraphrased slightly differently in each prompt instead of copied
verbatim.

### §8.2 — Quantifiable Fields Requirement

Every schema this standard governs carries explicit integer count fields for anything a sub-agent
could under-count or silently omit — `scope_count`, `verified_count`, and `violation_count` are
the default set; a task-specific schema may rename or add to these, but must keep the discipline: a
number in a JSON field is far harder for a sub-agent to bypass or drop than a claim buried in prose.
A zero result is a stated `0` in the relevant count field, never an omitted field, an omitted array
entry, or an omitted row in a downstream table — an explicit zero is checkable; an absence is not.
Any array whose length should equal a count field (e.g. `items[]` against `totals.scope_count`, or
`entries[].findings[]` against a dimension's `candidate_count`) must actually reconcile; a mismatch
is itself a compliance failure, not a rounding artifact to ignore.

______________________________________________________________________

## §C — Compliance Checklist

> [!NOTE]
> This is this standard's own generic, reusable self-compliance checklist. It does not check
> instruction-file restructuring mechanics (merged execution sequence, canonical template,
> self-reconstruction order), nor the audit-scope-compilation procedure itself (the five-dimension
> baseline compilation and its `§P`-vs-`§C` residual check) — both now live at
> `docs/playbooks/instruction-standards-bootstrap.md` §3.1-§3.3, a plain-markdown playbook with
> no `§C` of its own; this file's own `C-BS24`-`C-BS26` check only that the resulting record exists
> and is well-formed. Verify the playbook's procedural output by running `standard-spec.md`'s and
> the relevant target standard's own `§C` against the reconstructed file.

### Dispatch scoping

| Check-ID | Applies-when | Check | Correct state |
| --- | --- | --- | --- |
| C-BS16 | Any sub-agent dispatch exists | Confirm a context manifest (§7.1) was recorded for each dispatch | Manifest present listing Included, Excluded, and Justified-inclusion |
| C-BS17 | Dispatch includes content beyond Task-Scoped and Shared-Minimal | Read the recorded justification | Justification is task-specific, not generic ("might be useful" fails) |
| C-BS18 | Any dispatch exists | Confirm Orchestrator-Resident content (checklist, cross-task reconciliation) is absent from worker context | Absent — worker context holds only its Task-Scoped section plus Shared-Minimal |
| C-BS19 | Any dispatch exists | Confirm the dispatch prompt states a return-format token budget | Stated explicitly; not left to worker discretion |
| C-BS20 | Sub-agents may dispatch further sub-agents | Confirm a stated dispatch-depth boundary exists | Boundary stated (e.g. "one level deep only") |

### Audit dispatch

| Check-ID | Applies-when | Check | Correct state |
| --- | --- | --- | --- |
| C-BS21 | Compliance audit or reconstruction over a target file | Confirm work ran via a dispatched sub-agent (§6–§7) or qualifies for the single-line mechanical-fix exception | Dispatched with §7.1 manifest + condensed finding, or single-line fix; zero orchestrator full-file reads |
| C-BS22 | Multi-step audit or reconstruction spans >1 dispatch | Confirm orchestrator carries forward only prior steps' condensed findings, never raw target-file text | Zero raw file content accumulated across steps; condensed findings only |
| C-BS23 | Audit-dispatch task plausibly needing `SID-007` §1 phase-splitting | Confirm §7.1 manifest reflects the `SID-007` §1 evaluation and response uses §8 JSON-only output (Class 1 or 2) | Manifest records evaluation; response is JSON-only matching §8 class |
| C-BS24 | Standalone audit/reconstruction of one root authority (`standard-spec.md`, `markdown.md`, `INDEX.md`) | Confirm governing-pattern check (`instruction-standards-bootstrap.md` §3.3 step 01) and §6–§7 single-file dispatch (not §3.1 order) | Decision recorded per §3.3 step 01; dispatched per §6–§7; cross-checks carry §7.1 justification |
| C-BS25 | Authoring any compliance-audit dispatch for a target file | Confirm a dispatched sub-agent produced the `instruction-standards-bootstrap.md` §3.3 five-dimension compiled-scope record upfront | Upfront sub-agent compiled scope predates first dispatch; no reactive catches or orchestrator-derived scope |
| C-BS26 | Every dimension of compiled scope (playbook §3.3 step 02) | Confirm sub-agent recorded a one-line narrowing/full-`§C` reason plus a `§P`-vs-`§C` residual check per dimension before dispatch | Sub-agent recorded both per dimension before dispatch; orchestrator only verifies record completeness |

### Sub-agent output contract

| Check-ID | Applies-when | Check | Correct state |
| --- | --- | --- | --- |
| C-BS27 | Sub-agent dispatch under a §8-governed phase | Confirm response is a single JSON object with zero markdown header lines (`## Task Output`, `## Execution Summary`) or hybrid envelope | Parses as pure JSON; zero markdown header lines |
| C-BS28 | Phase classified Class 1 (metadata-only, §8) | Confirm dispatch prompt embeds both schemas in full (orchestrator-feedback envelope + next-phase input schema) | Both schemas embedded in full; neither assumed |
| C-BS29 | Phase classified Class 2 (full report, §8) | Confirm dispatch prompt embeds only the `detail`-inline envelope schema, and response uses `detail` (not `detail_ref`) | One schema embedded; response carries inline `detail`, no `detail_ref` |
| C-BS30 | Any response under §8 output contract | Confirm response carries exactly one of `detail` or `detail_ref`, never both or neither | Exactly one present matching declared class (Class 1 `detail_ref`, Class 2 `detail`) |
| C-BS31 | ≥2 parallel sub-agents dispatched for the same phase | Confirm every prompt states identical input/output schemas (`status` enums, count fields) and verbatim verdict rule | Byte-identical schema and verdict wording across all parallel same-phase prompts |
| C-BS32 | Any schema authored under §8 | Confirm schema carries explicit integer count fields for anything a sub-agent could under-count or omit | Count fields present per §8.2; no count left to prose alone |
| C-BS33 | Any response under §8 output contract | Confirm zero results are stated `0` integers, never omitted fields, array entries, or downstream rows | All count fields carry real integers including `0` |
| C-BS34 | Schema has an array paired with a count field (`items[]`/`scope_count`, `findings[]`/`candidate_count`) | Confirm actual array length reconciles with its paired count field | Array length matches count field exactly; mismatch is a compliance failure |

### Self-referential compliance (this file's own)

| Check-ID | Applies-when | Check | Correct state |
| --- | --- | --- | --- |
| C-BS12 | Always | Confirm the three Critical-Gate clusters ("Audit and reconstruction work...", "Default-exclude...", "Sub-agent output...") open right after H1 before `[!IMPORTANT]` | Present in opening position, in relative order, unchanged |
| C-BS13 | Always | Confirm `§Z`'s three entries match the three opening Critical-Gate blocks character-for-character | Character-identical; editing one without the other fails |
| C-BS14 | Always | Confirm `§0`'s index accurately lists every current section with no stale or missing rows | Index matches actual heading list |

______________________________________________________________________

## §P — Prohibited Patterns

| Pattern | Reason | Correct alternative |
| --- | --- | --- |
| Dispatching a sub-agent with the entire parent document "for full context" | Competing rules degrade attention on the worker's actual target | Assemble a Task-Scoped + Shared-Minimal package per §6–§7 |
| Sub-agent returning its full raw transcript instead of a condensed finding | Pushes worker exploration cost back into orchestrator context | State and enforce a return-format token budget (§7, C-BS19) |
| Orchestrator reads full target files and runs audits/reconstructions in its own thread | Accumulates context and raises missed-finding risk across turns | Dispatch one sub-agent per file/section (§6–§7); aggregate condensed findings |
| Running `instruction-standards-bootstrap.md` §3.1 six-step order on one standalone root authority | §3.1 governs family reconstruction; single root-authority audit is one dispatch | Dispatch per §6–§7; include other root authorities only via §7.1 justification |
| Compiling audit scope reactively round-by-round after external catches | Reproduces "self-consistent but wrong" audits and shifts discovery to reviewers | Dispatch `instruction-standards-bootstrap.md` §3.3 upfront + `SID-007` §1–§3 |
| Treating target metadata (`load_conditions`, frontmatter) as full compliance scope | Auditee metadata may be stale or incomplete | Compile fixed baseline via sub-agent (`instruction-standards-bootstrap.md` §3.3); treat metadata as extras-only |
| Orchestrator performs §3.3 five-dimension compilation or `§P`-vs-`§C` comparison itself | Requires reading full standard text in orchestrator thread, violating opening gate | Dispatch sub-agent for §3.3; orchestrator only verifies resulting record (C-BS25, C-BS26) |
| Narrowing a compiled-scope dimension without written reason or `§P`-vs-`§C` residual check | Unrecorded narrowing is indistinguishable from an unreasoned omission | Sub-agent records one-line reason + `§P`-vs-`§C` residual check per dimension before dispatch (§3.3 step 02) |
| Sub-agent response contains markdown headers or markdown-wrapped JSON | Creates two conflicting validation mechanisms (header match vs schema match) | Return a single pure JSON object matching the embedded schema (§8) |
| Class 1 dispatch prompt embeds only one of the two required schemas | Worker cannot know the required report-file schema | Embed both orchestrator-feedback and next-phase input schemas in full (§8) |
| Class 2 dispatch prompt embeds >1 schema or response uses `detail_ref` | Class 2 has no next-phase file; orchestrator consumes `detail` inline | Embed only the inline-`detail` envelope schema for Class 2 (§8) |
| Sub-agent response carries both `detail` and `detail_ref`, or neither | Response class is ambiguous or self-contradictory | Carry exactly one matching the declared class (§8) |
| Parallel same-phase prompts paraphrase the verdict rule per prompt | Slight paraphrases caused divergent `PASS` vs `N-A` scores on empty inputs | Copy the verdict rule and schemas verbatim across parallel prompts (§8.1) |
| Schema omits explicit integer count fields for droppable items | Prose claims are far easier to omit than JSON integer fields | Add explicit integer count fields per §8.2 |
| Representing zero results by omitting fields, entries, or rows instead of `0` | Absence is indistinguishable from oversight; `0` is checkable | State every count field explicitly, including `0` (§8.2) |
| Ignoring a mismatch between array length and its paired count field | Indicates miscounted totals or truncated arrays | Reconcile every array-to-count pair before returning; treat mismatch as failure (§8.2) |

______________________________________________________________________

## §R — Remediation Map

| Check-ID | Symptom | Fix | Fix-owner |
| --- | --- | --- | --- |
| C-BS16 | No manifest recorded for a dispatch | Add a §7.1 manifest before treating dispatch as compliant | orchestrator-author |
| C-BS17 | Justification for extra content is generic | Rewrite with task-specific reason or remove extra content | orchestrator-author |
| C-BS18 | Worker context contains Orchestrator-Resident material | Strip it; keep only Task-Scoped + Shared-Minimal | orchestrator-author |
| C-BS19 | No stated return-format budget | Add explicit token-and-format budget to dispatch prompt | orchestrator-author |
| C-BS20 | No dispatch-depth boundary where sub-dispatch is possible | Add one-line boundary statement to Shared-Minimal | orchestrator-author |
| C-BS21 | Audit/reconstruction ran in orchestrator thread without qualifying single-line exception | Restart remaining work as scoped sub-agent dispatches; drop raw text from orchestrator | orchestrator-author |
| C-BS22 | Orchestrator context holds raw full-file text across steps | Discard raw text; carry forward condensed findings only | orchestrator-author |
| C-BS23 | Manifest omits `SID-007` §1 evaluation or response violates §8 JSON-only contract | Run `SID-007` §1 evaluation and re-dispatch with §8 Class 1/2 JSON contract | orchestrator-author |
| C-BS24 | Standalone root-authority task ran §3.1 order without §3.3 step 01 check or §7.1 manifest | Re-run §3.3 step 01; re-scope as single §6–§7 dispatch with §7.1 justified inclusions | orchestrator-author |
| C-BS25 | Dispatch authored before upfront sub-agent §3.3 compiled-scope record existed | Dispatch sub-agent for `instruction-standards-bootstrap.md` §3.3 + `SID-007` §1–§3, then re-author dispatch | orchestrator-author |
| C-BS26 | Missing per-dimension narrowing/full-`§C` reason or `§P`-vs-`§C` check, or derived in orchestrator | Dispatch sub-agent for playbook §3.3 step 02 to record both per dimension; orchestrator verifies record | orchestrator-author / sub-agent |
| C-BS27 | Response contains markdown headers or markdown-wrapped JSON | Re-dispatch requiring pure JSON matching embedded schema | orchestrator-author |
| C-BS28 | Class 1 dispatch prompt omits one of the two schemas | Embed both orchestrator-feedback and next-phase schemas in full | orchestrator-author |
| C-BS29 | Class 2 prompt embeds >1 schema or response uses `detail_ref` | Embed only inline-`detail` envelope schema and re-dispatch if needed | orchestrator-author |
| C-BS30 | Response carries both `detail` and `detail_ref`, or neither | Reject and re-dispatch requiring exactly one matching class | orchestrator-author |
| C-BS31 | Parallel same-phase prompts diverge in schema, enums, or verdict wording | Copy canonical schema and verdict rule verbatim into all parallel prompts and re-dispatch | orchestrator-author |
| C-BS32 | Schema lacks integer count fields for droppable items | Add explicit integer count fields per §8.2 | orchestrator-author |
| C-BS33 | Zero result represented by omission instead of `0` | Re-request response with every applicable count field stated explicitly (`0` included) | orchestrator-author |
| C-BS34 | Array length does not match paired count field | Reconcile array and count field before accepting response | orchestrator-author |
| C-BS12 | Critical-Gate cluster moved out of opening position or added mid-document | Move back immediately after frontmatter and H1 title | standard-author |
| C-BS13 | `§Z` wording diverges from any opening Critical-Gate block | Copy all three opening Critical-Gate blocks verbatim into `§Z` | standard-author |
| C-BS14 | `§0` index is stale (missing or extra rows vs. headings) | Regenerate index from current heading list | standard-author |

______________________________________________________________________

## §F — Code of Conduct

Prescriptive sequence for using this standard, whether assembling a single dispatch or dispatching
an audit-or-reconstruction task. Per the opening Audit-dispatch Critical-Gate, every step below that
requires reading and evaluating a target file's substantive content is carried out by a dispatched
sub-agent, not the orchestrator directly — the orchestrator's own role is to launch each dispatch,
pass forward condensed findings, and aggregate the result.

1. **If the task is a compliance audit or reconstruction pass over a target file**, dispatch a
   sub-agent to run `docs/playbooks/instruction-standards-bootstrap.md` §3.3's procedure first:
   determine the governing dispatch pattern (consulting that same playbook if the target is a
   SID-004–SID-006 family file), compile the full audit scope in writing from the fixed
   five-dimension baseline, run `task-decomposition-standard.md` (SID-007) §1–§3 against that
   scope, then return the resulting plan for step 02. Otherwise, skip directly to step 02.

2. **Classify every candidate piece of content per §6** (Task-Scoped, Shared-Minimal,
   Orchestrator-Resident, or Excluded-by-default) for the dispatch(es) the plan requires.

3. **Build each dispatch prompt per §7's requirements**, embedding the Task-Scoped rule text in
   full, the Shared-Minimal block, the return-format token budget, and any dispatch-depth boundary.
   Where phase-splitting applies, use this standard's own §8 JSON-only output-contract shape for
   the dispatch response, not a prose return.

4. **Record a context manifest for every dispatch, per §7.1**, naming any justified inclusion with
   a task-specific reason.

5. **On receiving each dispatch's response**, carry forward only its condensed finding — never
   the target file's raw content — to any subsequent dispatch in the same task.

6. **Run this standard's own `§C` in full** against the completed dispatch plan before closing out
   the task.

______________________________________________________________________

## §E — Examples

### E.1 — Unscoped vs. scoped sub-agent dispatch

**Before:** An orchestrator dispatches a Bucket-7 verification pass by handing the sub-agent the
entire 2,560-line playbook plus the instruction "focus on Bucket 7." The sub-agent's context now
contains thirteen buckets of competing rule text, the full changelog table, and the appendix case
studies — none of which it needs to execute Bucket 7, all of which reduce its attention on Bucket
7 itself.

**After:**

```markdown
## Dispatch: Bucket-7-verification-2026-09-04
Task-Scoped: Bucket 7 full text (steps 1–4, sub-checks a–c)
Shared-Minimal: §0 GATE rules 1–7, §3.0 quotation/marker reference
Excluded: Buckets 1–6, 8–14; §2/§2.1 report schema (orchestrator aggregates); CHANGELOG.md; provenance/
Return format: JSON findings object, ≤1,500 tokens, per §2.1's per-bucket schema only
```

**Violation in the "before" version:** fails C-BS16 (no manifest), C-BS18 (Orchestrator-Resident and
Excluded-by-default content present in worker context with no justification), and C-BS19 (no stated
return budget — the sub-agent has no signal to keep its response condensed).

### E.2 — Self-reconstruction without dispatch vs. with dispatch

**Before:** An orchestrator asked to audit `standard-spec.md`, `markdown.md`, `INDEX.md`, and
`dispatch-context-scoping-standard.md` all reads each one, in full, into its own single
continuously-growing thread, cross-referencing findings across all four as it goes. The thread
compacts twice before the audit finishes, and the compaction boundary falls in the middle of an
unfinished finding.

**After:** The orchestrator dispatches four sub-agents in
`docs/playbooks/instruction-standards-bootstrap.md` §3.1's order — one per step — each
receiving only its own target file plus the prior steps' condensed findings as justified-inclusion
context. The orchestrator's own thread holds four short findings, never four files' raw content at
once, and never compacts.

**Violation in the "before" version:** fails C-BS21 (no dispatch recorded for any of the four
files) and C-BS22 (all four files' raw content accumulated in the orchestrator's own context at
once).

### E.3 — Class confusion in a sub-agent's JSON response

**Before:** A phase whose output the orchestrator must read and act on (a Class 2 case — the
orchestrator decides whether to retry or escalate based on the result) is dispatched with a prompt
that embeds both the Class 1 orchestrator-feedback envelope and the Class 1 next-phase input schema,
"to be safe." The sub-agent, following the prompt literally, returns a `detail_ref` pointing at a
report file the orchestrator never actually reads — the decision the orchestrator needed to make
now depends on content it never received inline.

**After:** The orchestrator classifies the phase Class 2 per §8's decision rule (its own role is to
act on the result, not merely route it forward), embeds only the Class 2 envelope schema in the
dispatch prompt, and the sub-agent returns `detail` inline with the full structured result — plus
`entries[]` since this is a compliance-audit-style phase.

**Violation in the "before" version:** fails C-BS29 (a Class 2 phase's dispatch prompt embedded more
than one schema) and C-BS30 (the response carried `detail_ref` instead of `detail`, leaving the
orchestrator with no inline content to act on).

______________________________________________________________________

## §Z — Closing Gate Digest

> **CRITICAL-GATE — Audit and reconstruction work is dispatched, not orchestrator-resident.**
> Before performing any compliance audit or reconstruction pass over a target file, dispatch a
> sub-agent scoped to that one file or named section, per §6-§7, rather than reading the target's
> full content into the orchestrator's own thread and checking it there. The orchestrator carries
> forward only the condensed finding each dispatch returns, never the raw target text, from one
> step or file to the next. A single-line, already-located mechanical correction (e.g. a typo named
> by file and line) may be applied directly without a dispatch; anything requiring the orchestrator
> to read and reason over a target file's substantive content does not qualify for this exception,
> and a task does not get grandfathered into the exception once it grows past this scope — stop
> and switch to dispatch instead. Satisfied-state signal: for every audited or reconstructed file,
> the orchestrator's own transcript shows either a recorded dispatch (a context manifest per §7.1
> plus a returned condensed finding, with the manifest reflecting a SID-007 §1 complexity
> evaluation wherever the task plausibly needed phase-splitting) or a named single-line mechanical
> fix — never a raw excerpt of a target file's substantive content read and reasoned over directly
> by the orchestrator.

> **CRITICAL-GATE — Default-exclude context assembly.** Before assembling context for any
> dispatched sub-agent, include only Task-Scoped and Shared-Minimal content (§6) for that agent's
> specific task; every other artifact — other tasks' rule text, the full changelog, provenance
> files, sibling sub-agents' transcripts — is excluded by default and may be included only with a
> recorded justification (§7). No exceptions, no deferral. Satisfied-state signal: every dispatch
> has a recorded context manifest (§7.1) listing exactly what was included, with a one-line
> justification for anything beyond Task-Scoped and Shared-Minimal.

> **CRITICAL-GATE — Sub-agent output is JSON-only, schema-consistent, and quantifiable.** Every
> sub-agent dispatched under a phase this standard defines returns its entire response as a single
> JSON object conforming to a schema the dispatch prompt embeds — never a markdown-header
> response, and never a hybrid of the two; mixing a structural markdown envelope with a JSON payload
> leaves an orchestrator with two independent, potentially-conflicting validation mechanisms instead
> of one. Every sub-agent dispatched for the same phase, regardless of which specific sub-task it
> covers, uses the identical input and output schema — a divergent, improvised schema between
> parallel dispatches for the same phase has already produced inconsistent verdicts for the same
> input shape in this workspace's own history. Every schema carries explicit count fields for
> anything a sub-agent could under-count or omit (e.g. `scope_count`, `verified_count`,
> `violation_count`); a zero result is a stated `0`, never an omitted field or a missing row. No
> exceptions, no deferral. Satisfied-state signal: every phase's dispatch prompt embeds the exact
> JSON schema(s) required (§8), every response the orchestrator receives parses as JSON with no
> markdown header lines, every parallel same-phase response validates against one identical schema,
> and every count field the schema requires is present with a real integer, never omitted.

______________________________________________________________________

## §V — Changelog

| Version | Date | Changes |
| --- | --- | --- |
| 0.0 | 2026-09-14 | Migrated and adapted for LAIATH: resolved layout paths (`docs/standards`, `docs/lang`, `docs/playbooks`, `.claude/agents`, `skills/`, `.harness/skills/definitions`), fixed companion citations, and created the `changelog-archive/` layout. |
