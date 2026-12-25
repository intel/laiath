---
standard_id: SID-008
name: playbook-spec
description: >
  Meta-standard governing authorship and required shape of a Playbook — a procedural execution aid
  for a bounded class of task that carries no normative content or compliance apparatus of its
  own — as distinct from a true standard under `standard-spec.md`.
load_conditions: >-
  Read when authoring, auditing, or registering any file under `docs/playbooks/`. Applies to
  `docs/playbooks/**/*.md`. Companion to `standard-spec.md`,
  `instruction-document-attention-standard.md` (SID-004),
  `context-scoping-and-compaction-standard.md` (SID-005), and `markdown.md`. See
  `docs/playbooks/INDEX.md` for the parallel playbook registry this file's §2.7 requires every
  playbook to register in.
---

# Playbook Specification — Meta-Standard

> **CRITICAL-GATE — No independent normative content in a playbook.** Before writing any rule,
> requirement, or "must" statement into a file under `docs/playbooks/`, confirm that rule
> already exists, in substance, in some standard under `docs/standards/` —
> if it does not, the playbook has no authority to state it, and the content belongs in a
> standard, not a playbook. A playbook only indexes and sequences rules that already live in
> standards; it never invents one of its own. Satisfied-state signal: every normative statement in
> the playbook carries a citation to the standard section it is sequencing, and grep for an
> uncited "must," "never," or "always" sentence with no nearby standard-file citation returns zero
> matches.

> [!IMPORTANT]
> This document governs playbooks — procedural execution aids — as a document *kind* distinct from
> a true standard. `standard-spec.md` governs standards; this file governs playbooks and does not
> import that schema for them, since a playbook is deliberately schema-free per §1, below.
> `instruction-document-attention-standard.md` (SID-004) and
> `context-scoping-and-compaction-standard.md` (SID-005) still govern how any agent-loaded
> instruction file is positioned and compacted — this file's own Critical-Gate placement and §V
> table follow both, since `playbook-spec.md` itself is a true standard in their scope. A
> playbook's execution-steps sequencing (§2.5, below) is adjacent territory to what those two
> standards govern for instruction files generally, but this file does not re-derive their
> mechanics — it only requires a playbook to cite the relevant section number, never to restate
> it. `markdown.md` governs syntax and typesetting for this file and for every playbook file in
> scope. This file is self-sufficient for a normal authoring or review pass — do NOT load
> `CHANGELOG.md` or `docs/standards/changelog-archive/` during such a pass. Load them only when (a)
> explicitly asked to explain why a rule exists, or (b) performing a meta-review of this file's
> own amendment history.

> [!NOTE]
> Every playbook this standard governs must be registered in `docs/playbooks/INDEX.md` — see
> §2.7.

______________________________________________________________________

## § 0 — Document Index

| Section                         | What it covers                                                   | Read when                             |
| -------------------------------- | ------------------------------------------------------------------ | --------------------------------------- |
| **§ 1 — What a Playbook Is**    | The core distinction between a Playbook and a Standard, and why a playbook may never invent normative content | Before authoring or auditing any playbook |
| **§ 2 — Required Structure of a Compliant Playbook** | The seven required elements every playbook must have, each derived from a real requirement this repo already hit | Authoring a new playbook, or auditing an existing one for compliance |
| **§C — Compliance Checklist**   | Machine-walkable checks for auditing a target playbook's quality, plus this file's own self-referential checks | After drafting or revising a playbook, before it is treated as complete |
| **§P — Prohibited Patterns**    | Patterns a playbook must never contain                            | Before any edit to a playbook file    |
| **§R — Remediation Map**        | Check-ID → target file → correct content → fix-owner              | When a §C check fails                 |
| **§F — Code of Conduct**        | Prescriptive sequence for authoring a new playbook from scratch   | Starting a new playbook               |
| **§E — Examples**               | Before-and-after pairs drawn from `instruction-standards-bootstrap.md`'s real amendment history | When §C or §P examples are needed |
| **§Z — Closing Gate Digest**    | Verbatim restatement of this file's Critical-Gate cluster         | Final check before treating this file as current |
| **§V — Changelog**              | Version history                                                   | Tracking changes                      |

______________________________________________________________________

## § 1 — What a Playbook Is

A Standard answers "what must be true of this content" — it asserts normative rules, checkable
via `§C`, and is a "true standard" under `standard-spec.md`. A Playbook answers a different
question: "what do I do, in what order, using what" — it is a procedural execution aid for a
bounded *class of task*, not a class of content. This is a difference of kind, not of formality:
a playbook cannot be made into a standard merely by adding a `§C` section to it, and a standard
cannot be made into a playbook merely by adding numbered steps to it.

**A playbook must never invent normative content of its own.** If a rule does not already exist in
some standard, the playbook has no authority to state it — a playbook only indexes and sequences
rules that already live in standards. A playbook carries no compliance apparatus of its own: no
`§C`, `§P`, `§R`, `§F`, `§E`, `§Z`, or `§V`, no YAML frontmatter, and no entry in
`docs/standards/INDEX.md`. Its correctness is entirely parasitic on whether
the standards it cites are followed correctly — a playbook that perfectly sequences a wrong or
outdated citation is not compliant merely because its own sequencing logic is sound.

This is not a new invention — it is a formalization of a fact
`docs/playbooks/instruction-standards-bootstrap.md` already states about itself: "This file is
plain markdown — no YAML frontmatter, no `§C`, `§P`, `§R`, `§F`, `§E`, `§Z`, or `§V`
compliance apparatus — because it is not a true standard under `standard-spec.md` and is not
tracked by `INDEX.md`." This standard generalizes that one-off self-description into a rule
every playbook must satisfy, not a fact peculiar to that one file.

______________________________________________________________________

## § 2 — Required Structure of a Compliant Playbook

Every compliant playbook must have all seven of the following elements. Each is derived from a
real requirement this repo's own playbook already needed in practice, not from abstract design.

### 2.1 — Opening Scope and Identity Statement

A playbook opens with a statement declaring the class of task it serves. That statement must be
stated broadly enough to cover **everything the playbook actually contains** — never narrower.

**Named anti-pattern: Scope-Drift.** A playbook's stated identity is narrower than its actual
content — for example, a playbook that describes itself only as covering one specific merged
procedure, while its later sections already reach a broader class of file than that procedure
alone implies. This repo's own playbook was once caught in exactly this state and had to broaden
its opening identity statement to match content it already carried; see §E.1 for the real
before-and-after text.

### 2.2 — Document Index

A playbook must carry a `§0`-style Document Index for discoverability, matching `markdown.md`
§2.4's general document-index convention, even though the playbook has no formal compliance
apparatus of its own. The index exists for the same reason a standard's `§0` exists: a reader
scanning headings alone must understand the playbook's skeleton before reading any body text.

### 2.3 — Required-Reference-Materials Manifest

For every distinct task-pattern the playbook serves, the playbook must carry an explicit, written
list of which standards or files govern correctness for that pattern, at what specific section
granularity. **"Read the whole file" is never the default** — a manifest entry names a section
number, not a bare file reference, unless a whole-file read is itself the deliberate, justified
requirement (see the worked exception in §E below).

This is the generalized form of what `instruction-standards-bootstrap.md` calls its
"five-dimension audit-scope baseline" (that file's own §3.3): a fixed, per-pattern list of exactly
which governing files and sections apply, compiled once in writing before any dispatch, rather
than discovered reactively one missed standard at a time. A playbook that has no such manifest —
or that only ever says "consult the relevant standards" with no named sections — fails this
standard's `§C` check `C-PB03`.

### 2.4 — JIT-Loading Trigger Table

A playbook must carry a trigger table stating: if a step's outcome is ambiguous from the
playbook's own one-line summary, load the specific section of the cited standard that resolves
it — never the whole standard by default. `instruction-standards-bootstrap.md` §3 ("When This
File Is Not Enough") is the worked precedent for this table's shape: one row per trigger, each
row naming exactly what to load, never a blanket "load the full standard" default.

### 2.5 — Execution-Steps Sequence

A playbook must carry an ordered procedure that cites the section numbers of the standards it
sequences rather than restating their content — the anti-restatement, just-in-time principle this
standard shares with `instruction-document-attention-standard.md`'s own extraction discipline
(SID-004 §5) and `context-scoping-and-compaction-standard.md`'s hot-path-purity principle
(SID-005 §4). `instruction-standards-bootstrap.md` §1's twelve-step merged sequence is the worked
precedent: each step cites a source standard's own section and step number, consulting the full
standard only if a step's outcome is ambiguous from the playbook's own summary alone.

**Task-pattern branching.** A playbook must not assume one linear procedure fits every invocation
of its task class if the task genuinely forks. Where it does, the execution-steps sequence must
branch explicitly by task-pattern rather than silently picking one path. This repo's own playbook
branches between "full family reconstruction" (`instruction-standards-bootstrap.md` §3.1) and
"standalone root-authority audit" (that file's own §3.2) — two genuinely different task shapes
that would otherwise be forced through one linear sequence built for only one of them.

### 2.6 — No-Normative-Content and Compliance-Apparatus-Exemption Declarations

Every playbook must state, in its own words, that it is not a true standard and why —
mirroring `instruction-standards-bootstrap.md`'s own opening disclaimer. Both declarations are
required:
- **No independent normative content.** The playbook states plainly that it invents no rule of its
  own — every rule it states traces to a cited standard.
- **Compliance-apparatus exemption.** The playbook states plainly that it carries no `§C`, `§P`,
  `§R`, `§F`, `§E`, `§Z`, or `§V`, no YAML frontmatter, and no
  `docs/standards/INDEX.md` entry, and names this standard
  (`playbook-spec.md`, SID-008) as the source of that exemption.

### 2.7 — Registration Pointer

Every playbook must point to `docs/playbooks/INDEX.md` and, in the same commit that creates or
substantively changes the playbook, be registered there. Registration is the only index obligation
a playbook carries — it is never added to `docs/standards/INDEX.md`, which
tracks only true standards.

______________________________________________________________________

## §C — Compliance Checklist

Run the first table against any target playbook file under `docs/playbooks/`. Run the second
table against this file (`playbook-spec.md`) itself.

### Target-playbook quality

| Check-ID | Applies-when                                    | Check                                                                                                          | Correct state                                                                                         |
| -------- | ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| C-PB01   | Always (any file under `docs/playbooks/`)     | Compare the opening scope and identity statement against every section the playbook actually contains           | Identity statement covers every task-pattern and content area actually present; no scope-drift (§2.1) |
| C-PB02   | Always                                           | Confirm a `§0`-style Document Index exists, listing every section with a "read when" column                     | Present, matching `markdown.md` §2.4's convention (§2.2)                                               |
| C-PB03   | Always                                           | For each task-pattern the playbook serves, confirm a required-reference-materials manifest names specific standard sections, not whole files by default | Manifest present per pattern; whole-file references are the justified exception, not the default (§2.3) |
| C-PB04   | Always                                           | Confirm a JIT-loading trigger table exists, naming a specific section to load per ambiguity trigger              | Present; no row defaults to "load the whole standard" (§2.4)                                           |
| C-PB05   | Always                                           | Confirm the execution-steps sequence cites standard section numbers rather than restating their content         | Every step cites a section; no paragraph of restated standard rule text appears (§2.5)                |
| C-PB06   | Any standard's content appears inline            | Confirm the inline text is a citation, not a restatement of the standard's own rule wording                     | Citation only; a restated rule is moved to the source standard or replaced with a citation (§2.5)      |
| C-PB07   | Always                                           | Scan every normative sentence ("must," "never," "always," or an imperative instruction) for a nearby standard-file citation | Every such sentence traces to a cited standard; zero uncited invented rules found (§1)                 |
| C-PB08   | The playbook's task class genuinely forks        | Confirm the execution-steps sequence branches explicitly by task-pattern rather than assuming one linear path    | Explicit branching present, naming each pattern (§2.5)                                                 |
| C-PB09   | Always                                           | Confirm no YAML frontmatter and no `§C`, `§P`, `§R`, `§F`, `§E`, `§Z`, or `§V` heading appears anywhere in the file | None present — a playbook carries no compliance apparatus (§1)                                         |
| C-PB10   | Always                                           | Confirm both declarations of §2.6 appear in the playbook's own words                                             | Both present, naming `playbook-spec.md` (SID-008) as the exemption's source (§2.6)                     |
| C-PB11   | Always                                           | Confirm the playbook appears as a row in `docs/playbooks/INDEX.md`                                             | Row present, added in the same commit that created or changed the playbook (§2.7)                      |

### Self-referential compliance (this file's own file)

| Check-ID | Applies-when      | Check                                                                                             | Correct state                                                             |
| -------- | ----------------- | ---------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| C-PBS01  | playbook-spec.md  | Confirm this file carries YAML frontmatter with `standard_id: SID-008`, `name`, `description`, and `load_conditions` | Present, exactly the four-field schema per `standard-spec.md` §1            |
| C-PBS02  | playbook-spec.md  | Confirm this file contains `§ 0`, `§ 1`, `§ 2`, `§C`, `§P`, `§R`, `§F`, `§E`, `§Z`, and `§V`          | All present, in that order                                                  |
| C-PBS03  | playbook-spec.md  | Confirm the "No independent normative content in a playbook" Critical-Gate is the first substantive content after the H1 title | Present in opening position, before the `[!IMPORTANT]` scope note           |
| C-PBS04  | playbook-spec.md  | Compare `§Z`'s entry against the opening Critical-Gate block character-for-character                | Identical — not paraphrased, not summarized                                 |

______________________________________________________________________

## §P — Prohibited Patterns

| Pattern                                                                                        | Reason                                                                                                          | Correct alternative                                                                                    |
| ------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| A playbook's opening identity statement is narrower than its actual content (Scope-Drift)        | A reader routing by the stated identity alone will miss content the playbook actually covers                    | Broaden the identity statement to cover every task-pattern and content area actually present (§2.1)      |
| A playbook with no required-reference-materials manifest, or one that says only "consult the relevant standards" | Leaves audit scope to be discovered reactively, one missed standard at a time, instead of compiled once in writing | Add a per-task-pattern manifest naming specific sections, not whole files by default (§2.3)               |
| A playbook with no JIT-loading trigger table, or one whose only row says "load the full standard" | Defeats the point of a lightweight playbook — every ambiguity forces a full-standard read                       | Add named triggers, each pointing to the specific section that resolves it (§2.4)                          |
| A playbook restates a standard's rule text inline instead of citing its section number           | Duplicated content drifts from its source the next time the source standard is revised                          | Replace the restated text with a section-number citation (§2.5)                                            |
| A normative sentence ("must," "never," "always") appears in a playbook with no traceable standard citation | The playbook has invented normative content it has no authority to state                                        | Remove the sentence, or trace it to a cited standard and add the citation; if no standard states it, propose the rule as a standard amendment instead (§1) |
| A playbook assumes one linear procedure when its task class genuinely forks into distinct patterns | Forces a task shape the sequence was never built for through steps designed for a different shape                | Add explicit task-pattern branching naming each distinct path (§2.5, §2.6)                                |
| A playbook carries YAML frontmatter, or a `§C`, `§P`, `§R`, `§F`, `§E`, `§Z`, or `§V` section     | A playbook is not a true standard; adding compliance apparatus misrepresents it as one                           | Remove the apparatus; state the §2.6 exemption declarations in prose instead (§1, §2.6)                    |
| A playbook is registered in `docs/standards/INDEX.md`                       | That index tracks only true standards; a playbook has no `standard_id` and no version-status lifecycle          | Register only in `docs/playbooks/INDEX.md` (§2.7)                                                        |
| A new playbook is created without a row added to `docs/playbooks/INDEX.md` in the same commit  | The playbook registry goes stale the moment a new playbook exists but isn't listed                               | Add the row in the same commit that creates the playbook (§2.7)                                            |

______________________________________________________________________

## §R — Remediation Map

| Check-ID | Failing file                                                                              | Correct content                                                                                                   | Fix-owner       |
| -------- | ------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- | --------------- |
| C-PB01   | Any playbook whose identity statement omits a task-pattern or content area it actually contains | Rewrite the opening statement to cover every section the file actually contains                                    | playbook-author |
| C-PB02   | Any playbook missing a `§0`-style Document Index                                          | Add a Document Index table, one row per section, with a "read when" column                                        | playbook-author |
| C-PB03   | Any playbook missing a required-reference-materials manifest, or defaulting to whole-file references | Add a per-task-pattern manifest naming specific sections; reserve whole-file references for a named, justified case | playbook-author |
| C-PB04   | Any playbook missing a JIT-loading trigger table, or defaulting every row to a full-standard load | Add named ambiguity triggers, each pointing to the exact section that resolves it                                  | playbook-author |
| C-PB05   | Any playbook's execution-steps sequence restates content instead of citing a section       | Replace the restated content with a section-number citation to the source standard                                 | playbook-author |
| C-PB06   | Any inline restatement of a cited standard's own rule wording                              | Delete the restatement; replace with a citation                                                                     | playbook-author |
| C-PB07   | Any normative sentence with no traceable standard citation                                | Remove the sentence, add the missing citation if the rule does exist in a standard, or escalate as a proposed standard amendment | playbook-author |
| C-PB08   | Any playbook whose task class forks but whose sequence stays linear                        | Add explicit task-pattern branches, naming each distinct path and its own steps                                    | playbook-author |
| C-PB09   | Any playbook carrying YAML frontmatter or any `§C`, `§P`, `§R`, `§F`, `§E`, `§Z`, or `§V` section | Delete the frontmatter and the section(s); fold any genuinely load-bearing content into prose per §2.6              | playbook-author |
| C-PB10   | Any playbook missing one or both §2.6 declarations                                        | Add the missing declaration(s), naming `playbook-spec.md` (SID-008)                                                | playbook-author |
| C-PB11   | Any playbook absent from `docs/playbooks/INDEX.md`                                       | Add the row in the same commit                                                                                      | playbook-author |
| C-PBS01  | playbook-spec.md missing frontmatter, or missing `standard_id: SID-008`, or carrying a fifth key | Restore the four-field schema exactly                                                                               | standard-author |
| C-PBS02  | playbook-spec.md missing one of its required sections                                     | Add the missing section per this file's own §2                                                                     | standard-author |
| C-PBS03  | This file's Critical-Gate cluster moved out of opening position                            | Move it back to immediately after the H1 title, before the `[!IMPORTANT]` note                                     | standard-author |
| C-PBS04  | `§Z` wording diverges from the opening Critical-Gate block                                 | Make `§Z` a verbatim copy of the opening block's current wording                                                    | standard-author |

______________________________________________________________________

## §F — Code of Conduct

Prescriptive sequence for authoring a new playbook from scratch:
01. **Identify the task-class.** State, in one or two sentences, the bounded class of task this
    playbook will serve. Write this broadly enough to cover every task-pattern you expect to
    include — narrow it later only if content ends up not needing the full breadth, never widen
    the label after the fact to cover content you already wrote without checking it against this
    step first.

02. **Inventory every governing authority.** List every standard whose rules bear on this
    task-class, before writing any procedure content.

03. **Extract only the specific relevant section(s) per authority, never whole files.** For each
    standard from step 02, name the exact section number(s) that matter to this task-class — this
    becomes the raw material for step 04's manifest.

04. **Compile the required-reference-materials manifest (§2.3).** Organize step 03's output by
    task-pattern, in writing, before drafting the execution-steps sequence.

05. **Design task-pattern branches if the task genuinely forks (§2.5).** Decide whether one linear
    sequence covers every invocation of this task-class, or whether distinct patterns need their
    own branch.

06. **Write the execution-steps sequence, citing sections, not restating them (§2.5).** Each step
    names a source standard's own section number for its rule; the playbook adds only ordering and
    branching, never rule text.

07. **Write the JIT-loading trigger table (§2.4).** For each step where a summary alone might be
    ambiguous, add a row naming the exact section to load if that ambiguity arises.

08. **State the no-normative-content and no-compliance-apparatus declarations explicitly (§2.6).**
    Write both declarations in the playbook's own words, naming this standard as their source.

09. **Self-audit against this standard's own `§C` — target-playbook table.** Run every check-ID
    against the drafted playbook before treating it as complete.

10. **Register in `docs/playbooks/INDEX.md` (§2.7).** Add the row in the same commit that creates
    the playbook.

______________________________________________________________________

## §E — Examples

Both examples below are drawn from `docs/playbooks/instruction-standards-bootstrap.md`'s own
real amendment history, re-read fresh for this standard rather than reconstructed from memory.

### E.1 — Scope-Drift found and fixed (§2.1)

**Before (the failure this standard names Scope-Drift):** the playbook's stated identity covered
only the merged SID-004-and-SID-005 reconstruction procedure — one specific, narrow task shape.

**After (the file's current, corrected opening):**

```markdown
This is the procedural playbook and manual for auditing, reconstructing, or authoring *any*
markdown file containing instructions an agent loads — not merely a file governed by
`instruction-document-attention-standard.md` (SID-004) and
`context-scoping-and-compaction-standard.md` (SID-005) together. The merged SID-004-and-SID-005
reconstruction procedure below (`§1`–`§2`) is one specific, narrower case within that broader
identity, not the whole of it.
```

**Violation in the "before" state:** the stated identity was narrower than the content the file
already needed to cover — a scope-drift failure per `C-PB01`. **Fix:** the identity statement was
broadened to name the full class of file the playbook actually serves, with the merged procedure
explicitly demoted to "one specific, narrower case within that broader identity."

### E.2 — Citing a section instead of restating it (§2.5)

**Correct pattern, already present in the file:**

```markdown
Dispatch-context-curation mechanics — what content to include in a sub-agent's context, the
four Context Package Classes, the Scoped-Dispatch Pattern, and the Context Manifest — live in
`dispatch-context-scoping-standard.md` (SID-006), at
`docs/standards/dispatch-context-scoping-standard.md`. Cite that file's own
`§6`, `§7`, and `§7.1` for those mechanics; they are no longer defined in this playbook.
```

This is `C-PB05` and `C-PB06`'s correct state: the playbook names the exact section numbers
(`§6`, `§7`, `§7.1`) that carry the Context Package Classes and Scoped-Dispatch Pattern
mechanics, rather than re-describing what those four classes are or how that pattern works. A
violating version would instead paraphrase the four Context Package Classes inline — duplicating
content that drifts the next time `dispatch-context-scoping-standard.md` itself is revised.

______________________________________________________________________

## §Z — Closing Gate Digest

> **CRITICAL-GATE — No independent normative content in a playbook.** Before writing any rule,
> requirement, or "must" statement into a file under `docs/playbooks/`, confirm that rule
> already exists, in substance, in some standard under `docs/standards/` —
> if it does not, the playbook has no authority to state it, and the content belongs in a
> standard, not a playbook. A playbook only indexes and sequences rules that already live in
> standards; it never invents one of its own. Satisfied-state signal: every normative statement in
> the playbook carries a citation to the standard section it is sequencing, and grep for an
> uncited "must," "never," or "always" sentence with no nearby standard-file citation returns zero
> matches.

______________________________________________________________________

## §V — Changelog

| Version | Date | Changes |
| --- | --- | --- |
| 0.0 | 2026-09-14 | Initial LAIATH version: `prompts/playbook/` literal paths resolved to `docs/playbooks/`, other path aliases resolved to LAIATH's real layout, and dangling companion-standard citations fixed or removed. |
