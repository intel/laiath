# Instruction Standards Bootstrap (Playbook)

This is the procedural playbook and manual for auditing, reconstructing, or authoring *any* markdown
file containing instructions an agent loads — not merely a file governed by
`instruction-document-attention-standard.md` (SID-004) and
`context-scoping-and-compaction-standard.md` (SID-005) together. The merged SID-004-and-SID-005
reconstruction procedure below (`§1`–`§2`) is one specific, narrower case within that broader
identity, not the whole of it: every file this family's own standards govern is in scope, but so is
every other agent-loaded instruction markdown file, standard or not — a role file, an
agent-definition file, a skill file, or any other file an agent reads as instructions rather than as
data. The general-purpose dispatch-context-curation rules live in the standard
`dispatch-context-scoping-standard.md` (`SID-006`); this file holds only the procedure. This file is plain markdown —
no YAML frontmatter, no `§C`, `§P`, `§R`, `§F`, `§E`, `§Z`, or `§V` compliance apparatus —
because it is not a true standard under `standard-spec.md` and is not tracked by `INDEX.md` (whose
scope glob is `docs/standards/**/*.md` and does not reach `docs/playbooks/`,
this file's own directory — no placeholder alias is registered for it, so this literal
repo-relative path is used throughout instead).

Three mechanics this playbook used to define now live elsewhere, and are cited by name throughout:

- **Dispatch-context-curation mechanics** — what content to include in a sub-agent's context, the
  four Context Package Classes, the Scoped-Dispatch Pattern, and the Context Manifest — live in
  `dispatch-context-scoping-standard.md` (SID-006), at
  `docs/standards/dispatch-context-scoping-standard.md`. Cite that file's own
  `§6`, `§7`, and `§7.1` for those mechanics; they are no longer defined in this playbook.
- **The sub-agent JSON-only output contract** — Class 1 versus Class 2 responses, cross-dispatch
  schema consistency, and the quantifiable-fields requirement — also live in
  `dispatch-context-scoping-standard.md` (SID-006), at that file's own `§8`, `§8.1`, and `§8.2`.
- **Task-decomposition and phase-splitting mechanics** — whether a task needs to be split into
  phases, and how those phases are scheduled — live in `task-decomposition-standard.md` (SID-007),
  at `docs/standards/task-decomposition-standard.md`.

This playbook has no formal compliance checklist of its own. Verify the result of following it by
running `standard-spec.md`'s own `§C` and the target standard's own `§C` (SID-004's, SID-005's, or
`dispatch-context-scoping-standard.md`'s, whichever governs the file you reconstructed) against the
reconstructed file — not against this playbook, which has no `§C` to run.

> [!IMPORTANT]
> **This playbook is a subordinate lookup, not a standalone entry point.** Its own scope now reaches
> every agent-loaded instruction markdown file, not only files this family's own standards govern
> (see the opening paragraph above) — but the merged SID-004-and-SID-005 procedure below still
> needs its own gate: for a target file in the SID-004, SID-005, and SID-006 family, the choice
> between `§3.1` and `§3.2` below is made by this playbook's own `§3.3` step 01, not by opening
> `§3.1` or `§3.2` directly. Run `§3.3`'s full four-step pipeline first: (1) determine the
> governing dispatch pattern (the step that consults `§3.1` or `§3.2` below), (2) compile the
> fixed five-dimension audit scope in writing, (3) run `task-decomposition-standard.md` (SID-007)
> `§1–§3` against that compiled scope, (4) dispatch per the resulting plan with a Context
> Manifest (`dispatch-context-scoping-standard.md`'s own `§7.1`). Skipping straight to `§3.1` or
> `§3.2` without running `§3.3` first is the exact failure mode this four-step pipeline exists to
> prevent.

## Document Index

| Section                                                           | What it covers                                                                                                                                                                       | Read when                                                                                                                                                                   |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **§1 — Merged Execution Sequence**                                | The twelve-step procedure to run when both SID-004 and SID-005 apply to one target file                                                                                              | Restructuring or authoring any file both standards govern                                                                                                                   |
| **§2 — Canonical Full-File Template**                             | A minimal file shape satisfying both standards at once                                                                                                                               | Authoring a new standard or reference file from scratch                                                                                                                     |
| **§3 — When This File Is Not Enough**                             | The trigger table for loading a full standard, or a specific section of one, in addition to this playbook                                                                            | This playbook's one-line summary leaves a step's outcome ambiguous                                                                                                          |
| **§3.1 — Self-Reconstruction Order**                              | The required load-and-check order — root authorities first, then SID-004, then SID-005, then the SID-006 files last                                                                  | Reconstructing, auditing, or authoring any file in this SID-004, SID-005, and SID-006 family itself                                                                         |
| **§3.2 — Auditing or Reconstructing a Root Authority Standalone** | Clarifies that a standalone audit or reconstruction of `standard-spec.md`, `markdown.md`, or `INDEX.md` alone follows the general Scoped-Dispatch Pattern, not §3.1's six-step order | The target file is one of the three root authorities, and the task is not a full SID-004, SID-005, and SID-006 family reconstruction                                        |
| **§3.3 — Determining Full Audit Scope Before Dispatch**           | The fixed five-dimension audit-scope baseline and the four-step compile-then-dispatch pipeline to run before authoring any compliance-audit dispatch prompt, for any target file     | Authoring any compliance-audit dispatch prompt, before the prompt is written, for a target file governed by this family or any other agent-loaded instruction markdown file |
| **§4 — Source vs. Deployed Artifact**                             | The three conditions under which a named deploy step may strip `§V` from a deployed copy, and why that never applies to the source file                                              | Confirming whether a `§V`-stripping build step is a sanctioned carve-out or a silent-removal violation                                                                      |
| **§5 — Non-Governance Note**                                      | Why `CHANGELOG.md`, `changelog-archive/`, and `provenance/` files are exempt from SID-004's position-classing and Anchor-Gate requirements                                           | Deciding whether a log or archive file needs a Critical-Gate block or Closing Gate Digest                                                                                   |

______________________________________________________________________

## § 1 — Merged Execution Sequence

Run in this order whenever both standards apply to the same target file. Step references cite the
source standard's own section and step numbers — consult the full standard only if a step's
outcome is ambiguous from this summary alone.

01. **Inventory** every section of the target file, and every existing or planned sub-agent dispatch
    pattern that reads from it (SID-004 §F.01 and SID-005 §F.01, merged into one inventory pass).
02. **Classify by position** per SID-004 §2 (Critical-Gate, Structural, or Reference-Detail).
    **Bridging rule (new, not in either full standard):** any cluster classified Critical-Gate is,
    by definition, Shared-Minimal per `dispatch-context-scoping-standard.md` §6 for every dispatch
    that touches this file — it cannot be Excluded-by-default or left out of an extraction's
    destination, since a sub-agent that never receives the GATE cannot comply with it. This is why
    Critical-Gate content and Shared-Minimal content are drawn from the same set in practice, even
    though SID-004 and that standard's §6 define them on different axes (position vs. dispatch
    scope).
03. **Classify by dispatch scope** per `dispatch-context-scoping-standard.md` §6 (Task-Scoped,
    Orchestrator-Resident, or Excluded-by-default) for every section *not* covered by the bridging
    rule in step 02 — i.e. every Structural and Reference-Detail section, evaluated once per
    distinct dispatch that would read it.
04. **Run the extraction decision procedure** (SID-004 §5) on Reference-Detail sections. For any
    section accepted for extraction that feeds a sub-agent dispatch, choose the destination using
    SID-005 §5's layout (`CHANGELOG.md`, `changelog-archive/`, `provenance/`, or a
    dispatch-specific fragment file) rather than an arbitrary destination.
05. **Rewrite Critical-Gate sections** per SID-004 §3 (Anchor-Gate pattern: imperative first,
    exceptions after, one literal satisfied-state signal).
06. **Rebuild sub-agent dispatch prompts** per `dispatch-context-scoping-standard.md` §7, recording
    a context manifest (that standard's §7.1) for each.
07. **Run the three-state distillation workflow** (SID-005 §4) over the file's existing changelog
    and incident history: raw capture → rule fold → changelog compression.
08. **Reorder** the file per SID-004 §4: Critical-Gate → Structural → Domain →
    Reference-Detail → Closing Gate Digest → `§V` stub.
09. **Split the changelog** into an active file and an archive per SID-005 §5. `§V` is never
    deleted — reduce it to exactly one content row plus the archive-pointer row (§2, below), per
    SID-004 C-AT11 and C-AT18 and SID-005 §6's fixed row-count rule (C-CD10, C-CD17).
10. **If a build pipeline produces a deployed artifact from this source file**, apply the carve-out
    in §4 below — do not treat the strip as a §5 extraction requiring its own new pointer.
11. **Run both full standards' `§C` checklists in full** against the source file. This is the one
    point in the sequence where loading the full standards is required, not optional — a checklist
    walk needs the complete check tables, not this playbook's summary.
12. **Record the change** in the source file's `§V`-referenced changelog, using SID-005 §4 State
    3's compressed format.

______________________________________________________________________

## § 2 — Canonical Full-File Template

A minimal file satisfying both standards simultaneously. Copy this shape; do not derive the
ordering from the fragments in either standard's `§E` independently — those illustrate individual
rules, this shows the assembled whole. The frontmatter block below reflects `standard-spec.md`
(SID-META) v3.0's four-field schema — `standard_id`, `name`, `description`, and `load_conditions`,
no other key permitted; version and status tracking live solely in the file's own `§V` top row and
its `INDEX.md` row, never in frontmatter.

```markdown
---
standard_id: <SID-NNN, next unassigned sequential — check INDEX.md; omit entirely if this file is not under version-lifecycle tracking>
name: <file-name, kebab-case, matches filename stem>
description: <one or two sentences: what this file governs and when it applies>
load_conditions: >
  Read when <trigger condition>. Applies to `<glob pattern>` and `<glob pattern>`.
---

# <Title>

> **CRITICAL-GATE — <cluster-1-name>.** <trigger + imperative in the first sentence>. <exceptions
> after the imperative, never before>. Satisfied-state signal: <literal, greppable condition>.

> **CRITICAL-GATE — <cluster-2-name>.** <same shape, if a second independent cluster exists>.

[!IMPORTANT] <scope note distinguishing this file from its companions, if needed>

______________________________________________________________________

## § 0 — Document Index
| Section | What it covers | Read when |

## § 1 — <Structural: definitions, roles, glossary the rest depends on>

## § 2 — <Domain section 1, in dependency order>
## § 3 — <Domain section 2>
...

## §N — <Reference-Detail sections not extracted per SID-004 §5>

## §C — Compliance Checklist
## §P — Prohibited Patterns
## §R — Remediation Map
## §F — Code of Conduct
## §E — Examples

______________________________________________________________________

## §Z — Closing Gate Digest
> <verbatim restatement of cluster-1>
> <verbatim restatement of cluster-2>

______________________________________________________________________

## §V — Changelog
| Version | Date | Changes |
| --- | --- | --- |
| 1.0 | <YYYY-MM-DD> | Initial standard. |
```

Per `standard-spec.md` §F step 01: assign `standard_id` by checking `INDEX.md` for the highest
existing `SID-NNN` and incrementing by one — never reuse a provisional or guessed number. This
canonical template's own history is the cautionary example: three files in this family were
originally authored with guessed IDs (`SID-000`, `SID-001`, and `SID-002`) that collided with real,
already-assigned IDs in the target repo's `INDEX.md`, and had to be renumbered to `SID-004`,
`SID-005`, and `SID-006` after the real index was actually checked.

Note what this template does **not** show inline: any dispatch-time content. A sub-agent's context
manifest (`dispatch-context-scoping-standard.md` §7.1) is authored per dispatch, not baked into the
source file's own template.

______________________________________________________________________

## § 3 — When This File Is Not Enough (load the full standard)

This playbook is sufficient for a normal cold-start refactor or authoring dispatch. Load the
indicated full standard, in addition to this file, only when:

| Trigger                                                                                                                                                                                           | Load                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| A `§C` check must actually be run (step 11)                                                                                                                                                       | Both SID-004 §C and SID-005 §C, in full                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| A step's outcome is ambiguous from this file's one-line summary                                                                                                                                   | The specific `§`-section of the standard that step cites                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Authoring a rationale, commit message, or review note that needs to cite *why* a rule exists, not just *what* it requires                                                                         | SID-004 §1 and/or SID-005 §1                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| A `§C` check fails and needs its `§R` remediation text                                                                                                                                            | The failing standard's `§R`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Reviewing or disputing a prior classification decision                                                                                                                                            | The relevant standard's worked `§E` examples                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| **The target file is one of this family's own standards** (`dispatch-context-scoping-standard.md`, `instruction-document-attention-standard.md`, or `context-scoping-and-compaction-standard.md`) | **Always the full standards, plus fresh re-fetched copies of `standard-spec.md`, `markdown.md`, and `INDEX.md` — never reconstruct one of these three files using only the family's own files as reference.** Self-consistency between these three is not the same as correctness against the external authorities they answer to; every prior round of fixes in this family's own history was caught only by checking against one of those three externals, never by re-reading the family's own files harder. See §3.1 for the required order. |

Loading a full standard for one of these reasons does not require loading the other full standard as
well — keep the same default-exclude discipline `dispatch-context-scoping-standard.md` §6 applies
everywhere else.

### §3.1 — Self-Reconstruction Order (this family's own files)

When the task is reconstructing, auditing, or authoring any file in this SID-004, SID-005, and
SID-006 family itself, load and check in this order — root authorities first, then the family in
dependency order. Do not reorder: each step's output is a precondition the next step needs to
check against, and skipping ahead reproduces the exact "self-consistent but wrong" failure mode
this row exists to prevent.

Per the Audit-dispatch Critical-Gate in `dispatch-context-scoping-standard.md`, each numbered step
below is its own dispatched sub-agent, not a continuation of the orchestrator's own thread. The
orchestrator launches step 01's dispatch, receives its condensed finding, then launches step 02's
dispatch carrying forward only that finding — not step 01's raw file text — as
justified-inclusion context, and so on through step 06. The orchestrator never holds more than one
step's full target-file content at a time, and never accumulates all six steps' worth of raw content
across the pass; this is the concrete mechanism that gate's satisfied-state signal is checking for.
Per `dispatch-context-scoping-standard.md` (SID-006) §8, each step's dispatch response takes that
standard's JSON-only output-contract shape — Class 1 (metadata-only) or Class 2 (full report), per
SID-006 §8's own decision rule for which class a given step's finding belongs to — not an ad hoc
prose finding.

1. **`standard-spec.md` (SID-META)** — re-fetch fresh, not from memory or an earlier turn's
   summary. It is the root: frontmatter schema (§1) and required-section list (§2) for every
   other check below.
2. **`markdown.md`** — re-fetch fresh. Authoritative for `§V` and `§Z` heading exactness, the
   pipe-table body requirement (C-CL03), final-section position, and the real deploy-strip
   mechanism. Governs a cross-cutting concern both SID-004 and SID-005 reference; check it before
   either.
3. **`INDEX.md`** — re-fetch fresh. Confirms current `SID-NNN` assignments (avoid re-deriving a
   number from this family's own frontmatter, which is exactly how the original SID-000, SID-001,
   and SID-002 collision happened) and each file's registered `Version` and `Status`, which must
   match the file's own frontmatter after reconstruction.
4. **`instruction-document-attention-standard.md` (SID-004)** — reconstruct or audit first among
   the three: it has no dependency on SID-005 or SID-006.
5. **`context-scoping-and-compaction-standard.md` (SID-005)** — depends on SID-004's
   position-class vocabulary (the bridging rule in §1, step 02); reconstruct only after SID-004 is
   confirmed correct against steps 01–03, or it will inherit whatever was wrong upstream.
6. **This playbook (`instruction-standards-bootstrap.md`)**
   **and `dispatch-context-scoping-standard.md` (SID-006)** — both depend on the current state of
   SID-004 and SID-005; check last. Re-verify this playbook's own `§1` merged execution sequence
   and `§2` canonical template still correctly cite SID-004's and SID-005's *current* section
   numbers, and separately run `dispatch-context-scoping-standard.md`'s own `§C` in full against
   its own text — do not treat either as correct merely because it agrees with the other.

Each step's dispatch runs that file's own `§C` in full (or, for this playbook, an informal citation
check per above, since this playbook carries no `§C` of its own) against the fresh, current content
of steps 01–03 — supplied to it as Task-Scoped or justified-inclusion context, not re-derived
from memory — before the orchestrator launches the next step's dispatch. A `§C` pass that only
checks internal consistency between SID-004, SID-005, and SID-006 without re-verifying against the
three externals is not a real self-review, regardless of how many checks it reports as passing.

### §3.2 — Auditing or Reconstructing a Root Authority Standalone

`§3.1`'s six-step order governs one specific task shape: reconstructing this family — SID-004,
SID-005, and SID-006 — end-to-end, or reconstructing one family member individually. It is not
triggered merely because a target file happens to be one of the three root authorities `§3.1` also
lists as steps 01–03.

Auditing or reconstructing `standard-spec.md`, `markdown.md`, or `INDEX.md` **as a standalone task**
— not as part of a full family reconstruction — is governed by the general Scoped-Dispatch
Pattern (`dispatch-context-scoping-standard.md` §6–§7) like any other single-file audit
dispatch, under that standard's Audit-dispatch Critical-Gate (C-BS21).

Before dispatching, run each of the following, in order — itemized here (not just cited as one
bundled "§6–§7" reference) so that loading this `§3.2` section alone, per this playbook's own
Just-In-Time discipline, is still sufficient on its own to not miss a required step:

1. Run this playbook's own `§3.3`, below — compile the fixed five-dimension audit scope in
   writing, before authoring any dispatch prompt.
2. `task-decomposition-standard.md` (SID-007) §1–§3 — evaluate the compiled scope for
   phase-splitting (a single-file standalone audit typically needs none, but the evaluation
   itself is not optional and must still be run).
3. `dispatch-context-scoping-standard.md` §6 — classify the dispatch's content into its four
   Context Package Classes.
4. `dispatch-context-scoping-standard.md` §7 and §7.1 — build the dispatch prompt and record
   its Context Manifest.

Dispatch one sub-agent scoped to that one file; do not invoke this playbook's §3.1 six-step
sequence for it.

When auditing one root authority standalone, the other root authorities and `INDEX.md` may still be
pulled into that dispatch's context as **justified inclusion**
(`dispatch-context-scoping-standard.md` §7.1) for cross-checks — e.g. confirming
`standard-spec.md`'s frontmatter matches its own `INDEX.md` row. This is ordinary justified
inclusion, recorded with a task-specific reason; it is not a requirement to run all three root
authorities as a sequence, and it does not convert the dispatch into a `§3.1` pass.

### §3.3 — Determining Full Audit Scope Before Dispatch

This playbook's §3.1 and §3.2 say which dispatch pattern governs a given audit or reconstruction
task for a file in the SID-004, SID-005, and SID-006 family. Neither says how an orchestrator
determines the *full content-audit scope* — which standards a target file's content must actually
be checked against for real compliance — before authoring a dispatch prompt. This is not specific
to root-authority audits or to the family's own files: the same scope-gap failure mode applies to
auditing any true standard's content — indeed, to auditing any agent-loaded instruction markdown
file at all, matching this playbook's own broadened identity above.

**Two failure modes this section exists to prevent, both now closed the same way.** The original
failure mode: an orchestrator dispatches an audit using only the target's own `§C`, without first
checking what else the target must satisfy — the gap then surfaces reactively, caught by an
external prompt, one missed standard at a time, across several rounds, instead of being compiled
once, upfront. The compounding failure mode: the fix once written here told the orchestrator to
read that scope from the target's own frontmatter `companion_standards` field — but as of
`standard-spec.md` (SID-META) v3.0, that field no longer exists anywhere in this repo's frontmatter
schema at all; every standard's frontmatter is now exactly four keys — `standard_id`, `name`,
`description`, and `load_conditions` — none of which is a structured companion-standards list.
Reading a target's own metadata for its audit scope was already fragile (the auditee
self-reporting what it must be checked against) even when the field existed; now the field is
simply gone, so that instruction cannot be followed at all.

**The fix: declare a fixed baseline, sourced from the governing framework itself —**
**not from anything read off the target.** Determining a compliance audit's full scope for any true
standard does not depend on reading the target's frontmatter or inferring its self-declared scope.
Instead, the following five dimensions apply to auditing *any* true standard, because the framework
that governs standards declares them as universal, not because any given target says so:

1. The target's own `§C` — self-schema compliance, per `standard-spec.md` §2's required-section
   list.
2. `INDEX.md`'s True Standards row cross-check — Standard-ID and Status match. Per
   `standard-spec.md` v3.0, version no longer lives in frontmatter; it lives in the target's own
   `§V` top row. The cross-check is therefore: the target's `§V` top-row version equals
   `INDEX.md`'s Version column for that row.
3. `markdown.md`'s `§C` — syntax and typesetting — universal for any standard per
   `standard-spec.md`'s own `[!IMPORTANT]` note, not target-specific.
4. `instruction-document-attention-standard.md`'s `§C` — positional and Critical-Gate placement
   rules — likewise universal per that same governing note.
5. `context-scoping-and-compaction-standard.md`'s `§V`-compaction checks (fixed-row-count rule,
   pointer wording) — universal because every standard's own `§V` falls under that standard's
   scope.

This baseline is declared by the governing framework — `standard-spec.md`'s own `[!IMPORTANT]`
note plus `context-scoping-and-compaction-standard.md`'s own scope — not derived from the target's
own metadata. It applies even if the target's `load_conditions` prose (frontmatter's only remaining
free-text field) omits some or all of these five standards, and even if that prose is incomplete or
wrong: the baseline does not depend on the target correctly describing itself.
`dispatch-context-scoping-standard.md` (SID-006) is generally **not** part of this baseline for an
arbitrary standard's own authored content — it governs dispatch mechanics (how an audit is
performed, and the sub-agent output contract), not a content-schema dimension every standard's
substance must comply with. Check it only reflexively, when the target being audited is
`dispatch-context-scoping-standard.md` itself.

**Only after the fixed baseline is covered**, an orchestrator MAY also read the target's
`load_conditions` prose for any genuinely additional, target-specific scope beyond the five
universal dimensions above (e.g. a niche companion standard named there that isn't one of the
five). This is a secondary, catch-extras step — never the primary source of scope, and never a
substitute for compiling the fixed baseline first.

For a quick file-and-section lookup, rather than a restatement of the procedure above, one row per
dimension:

| File / Section                                                      | Role                                                                                            |
| ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| Target file                                                         | Target — the file being audited                                                                 |
| `standard-spec.md` §2 and §C                                        | Fixed-baseline dimension 1 — required-section list and self-schema compliance                   |
| `INDEX.md`                                                          | Cross-check dimension 2 — Standard-ID and Status match against the target's own `§V` top row    |
| `markdown.md` §C                                                    | Fixed-baseline dimension 3 — syntax and typesetting, universal for any standard                 |
| `instruction-document-attention-standard.md` §C                     | Fixed-baseline dimension 4 — positional and Critical-Gate placement, universal for any standard |
| `context-scoping-and-compaction-standard.md`'s §V-compaction checks | Fixed-baseline dimension 5 (named subset) — fixed-row-count rule and pointer wording            |
| `task-decomposition-standard.md` §1–§3                              | Process reference — phase-splitting and scheduling decision, run against the compiled scope     |

Run this four-step pipeline before authoring **any** compliance-audit dispatch prompt, for any
target file, regardless of which pattern ultimately governs the dispatch itself:

1. **Determine the governing dispatch pattern.** If the target is a file in the SID-004,
   SID-005, and SID-006 family itself, decide whether this playbook's §3.1 six-step order
   applies (full-family or single-family-member reconstruction), its §3.2 applies (a standalone
   root-authority audit), or `dispatch-context-scoping-standard.md`'s general §6–§7
   Scoped-Dispatch Pattern applies (any other target).

2. **Compile the full audit-content scope, in writing, before authoring any dispatch prompt.**
   Start from the fixed five-dimension baseline above — declared by the governing framework, not
   read off the target's own metadata — and list it explicitly. Only then, as a secondary check,
   read the target's `load_conditions` prose for any genuinely additional target-specific scope.
   Assemble the result into one explicit, named list — the compiled scope. This is a distinct,
   recorded step, not an implicit assumption folded into the dispatch prompt's wording; the list
   exists before step 03 runs, not discovered mid-dispatch or filled in round by round after an
   external prompt catches each miss.

   **Record the residual-risk reasoning alongside the list, not only if later asked.** For any of
   the five dimensions given to the dispatch as less than that standard's full `§C` (e.g. a named
   subset of checks, such as only the `§V`-compaction rows of dimension 05, rather than the whole
   file), write down the one-line reason the narrower slice is still sufficient for this target —
   before the dispatch prompt is authored, not produced after an external question forces it.
   Separately, check whether any dimension's governing standard has a `§P` (Prohibited Patterns)
   row with no matching `§C` check-ID — `§P` is not guaranteed to be a strict subset of `§C`'s
   content, and a pattern that exists only in `§P` will silently escape a dispatch scoped to `§C`
   alone. Record either "no such row applies to this target" (with the specific row(s) considered)
   or the row and how it is covered.
   **This orphan-row comparison must be performed by a dispatched sub-agent,**
   **never by the orchestrator directly, whenever it requires reading full standard content.** The
   orchestrator's own role is limited to confirming, per `dispatch-context-scoping-standard.md`'s
   own retained enforcement checks, that the resulting record exists and is well-formed. An
   orchestrator that skips this and is later shown a scope gap by an external reviewer has
   reproduced the exact failure this step exists to prevent — the absence of a recorded
   justification is itself the defect, independent of whether a gap actually existed.

3. **Run `task-decomposition-standard.md` (SID-007) §1–§3 against the compiled scope**, not
   against a single standard at a time, to decide phase-splitting and series-vs-parallel
   scheduling. A scope of several independent standard checks against one target is a textbook
   cluster-independence case for either one broader dispatch or several parallel ones — not a
   scope discovered and dispatched one standard per round.

4. **Dispatch per the resulting plan**, per `dispatch-context-scoping-standard.md`'s §6–§7 (or
   this playbook's §3.1 six-step order, if step 01 selected it), covering the full compiled scope
   in the same pass. A dispatch that closes one standard, is told by an external prompt that
   another was missed, then closes that one too, repeated across several rounds, is exactly the
   pattern this section exists to prevent — the compiled list from step 02 is what makes
   single-pass coverage possible.

______________________________________________________________________

## § 4 — Source vs. Deployed Artifact (the `§V`-stripping carve-out)

Both SID-004 (C-AT11 and C-AT18) and SID-005 (C-CD10) require `§V — Changelog` to survive as a
real pipe table (`markdown.md` C-CL03) — with old rows rolled into a single archive-pointer row,
never bare prose — in every in-scope **source** file. This is unchanged and remains binding.

**This is a distinct case, not a violation:** `markdown.md` §13 confirms this workspace already
runs exactly this mechanism in production — the `git ai-setup-skills` deploy filter strips
everything from `## §V — Changelog` to end-of-file when producing a deployed-runtime artifact
from a source file, for consumption by the actual executing agent. This is sanctioned, not merely
tolerated, provided all three hold:

1. **The source file retains the full compliant table.** The strip happens only in `git ai-setup-skills`'s derivation step, never in the authored source file itself.
2. **The strip is the named, existing `git ai-setup-skills` mechanism**, not an ad hoc or improvised
   edit reproducing similar behavior. If a project has no such deploy step, there is no carve-out
   — §V stays present, table and all, in every copy of the file.
3. **The Closing Gate Digest becomes the deployed file's literal final content** once the table is
   stripped — this is the *more* attention-favorable outcome (maximal recency-weighting on the
   digest), so the carve-out is preferred practice for the deployed artifact, not a compromise.

**What this carve-out is not:** a license to strip `§V` from a file with no real, named deploy
mechanism, or to strip it from the *source* file itself. Absence of `§V` in a file with no
traceable `git ai-setup-skills` (or equivalent, named) derivation step is still a silent-removal
violation under SID-004 C-AT11 and C-AT18 and SID-005 C-CD10 — the burden is on demonstrating the
mechanism, not on the reviewer to assume good faith.

______________________________________________________________________

## § 5 — Non-Governance Note: Log and Archive Files Are Exempt

`CHANGELOG.md`, `changelog-archive/**`, and `provenance/**` files are **data artifacts**, not
agent-facing instruction files. Neither SID-004's position-classing (`§2`, Critical-Gate,
Structural, or Reference-Detail) nor its Anchor-Gate and Closing-Gate-Digest requirements
(`§3`–`§4`) apply to them, despite SID-005 §5 listing them in its own `scope.files` glob (that
scope entry exists so SID-005's *naming and frontmatter* rules apply to them — §5 of SID-005 —
not so SID-004's placement rules do). Do not add a Critical-Gate block, a Closing Gate Digest, or a
`§V` section to a changelog or provenance file; these files are read, never executed as
instructions.

______________________________________________________________________

## Examples

### Cold-start dispatch: loading the full standards vs. loading this playbook

**Before:** A dispatch tasked with restructuring `role.md` against both SID-004 and SID-005 is given
both full standard files in the sub-agent's context, in addition to the target file — tens of
thousands of tokens of shared rule text for what turns out to be a straightforward two-section
reorder.

**After:** The dispatch is given only this playbook as Shared-Minimal context, per §1. The
sub-agent completes the reorder using §1's merged sequence and §2's template without needing
either full standard, since no step's outcome was ambiguous and no `§C` failure needed a `§R`
lookup.

This is the pattern §3's trigger table exists to enforce: load a full standard only per a named
trigger, never by default "just in case."

### Self-reconstruction order violation

**Before:** A task to correct `context-scoping-and-compaction-standard.md`'s frontmatter is
performed by reading only SID-004 and this playbook for context, without re-fetching
`standard-spec.md` fresh — the correction reproduces a `standard_id` field-name error that
`standard-spec.md` §1 would have caught immediately.

**After:** Per §3.1, `standard-spec.md`, `markdown.md`, and `INDEX.md` are re-fetched fresh first,
then SID-004 is confirmed correct, then SID-005 is reconstructed against all three externals plus
SID-004's current state.

The "before" version reproduces the exact "self-consistent but wrong" failure mode §3.1 exists to
prevent — the family's own files were used as the sole reference for a family-file
self-reconstruction, instead of checking against the three external root authorities.
