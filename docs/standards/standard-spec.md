---
standard_id: SID-META
name: standard-spec
description: >
  Governs authorship, structure, and compliance for standards and standard fragments, including
  this file's own four-field YAML frontmatter schema, required section list, and index-update
  obligation.
load_conditions: >-
  Read when authoring a new standard or standard fragment; when auditing an existing standard
  file for §C compliance; or before any change to a standard's frontmatter, required-section
  list, or version or status tracking. Applies to
  `docs/standards/**/*.md`, `.claude/agents/**/*.md`, `skills/**/*.md`, and
  `.harness/skills/definitions/**/*.md`. Companion standards to cross-check: `INDEX.md`,
  `markdown.md`, `instruction-document-attention-standard.md`,
  `context-scoping-and-compaction-standard.md`, `dispatch-context-scoping-standard.md`, and
  `docs/playbooks/instruction-standards-bootstrap.md`.
---

# Standard Specification — Meta-Standard

______________________________________________________________________

> **CRITICAL-GATE — Standard-ID assignment is INDEX.md-sourced, never guessed.** Before writing a
> `standard_id` into any true standard's frontmatter — whether authoring a new standard or
> correcting an existing one — read `INDEX.md`'s current True Standards table, take the highest
> assigned `SID-NNN`, and use the next sequential integer; never a provisional, memorized, or
> invented value. Update `INDEX.md`'s own row for this file in the same commit as any change to
> its `standard_id`, `version`, or `status`. This repo has already paid for the alternative once:
> three files in a companion standards family were each originally authored with a guessed ID that
> collided with an already-assigned real ID, and had to be renumbered only after `INDEX.md` was
> actually checked. Satisfied-state signal: every `standard_id` value in the corpus has exactly one
> owning file, that file's frontmatter `standard_id`, `version`, and `status` match its row in
> `INDEX.md`'s True Standards table character-for-character, and no `SID-NNN` was ever assigned
> without first reading `INDEX.md`'s current state.

> [!IMPORTANT]
> This document governs *which* sections and frontmatter fields a standard must contain, and their
> schema. `instruction-document-attention-standard.md` governs *where within the file* those
> sections sit so an LLM agent reading the file doesn't structurally bypass one. `markdown.md`
> governs the syntax and typesetting of the content itself. Apply all three: a standard with every
> required section, correctly positioned, but malformed table syntax still fails `markdown.md`;
> correct syntax in the wrong position still fails the attention standard; correct position and
> syntax with a missing required section still fails this file. This file is self-sufficient for a
> normal authoring or review pass — do NOT load `CHANGELOG.md` or `docs/standards/changelog-archive/` during such a pass. Load them only when (a)
> explicitly asked to explain why a rule exists, or (b) performing a meta-review of this file's own
> amendment history.

______________________________________________________________________

## § 0 — Document Index

| Section                           | What it covers                                                                                                                           | Read when                                        |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| **§ 1 — YAML Frontmatter Schema** | Required and optional fields for the header block, and the single-topic, single-abstraction-level rule `description` must satisfy (§1.1) | Authoring any new standard or fragment           |
| **§ 2 — Required Sections**       | Mandatory section list for every true standard                                                                                           | Authoring or reviewing a standard                |
| **§C — Compliance Checklist**     | Machine-walkable checks for auditing any standard                                                                                        | Wrap-up quality scan; peer review                |
| **§P — Prohibited Patterns**      | Patterns that are never permitted in standards                                                                                           | Before any standard edit                         |
| **§R — Remediation Map**          | Check-ID → file → correct content → fix-owner                                                                                            | When a §C check fails                            |
| **§F — Code of Conduct**          | Prescriptive sequence for authoring a new standard                                                                                       | Starting a new standard                          |
| **§E — Examples**                 | Before-and-after examples for correct and incorrect patterns                                                                             | When §C and §P examples are needed               |
| **§Z — Closing Gate Digest**      | Verbatim restatement of this file's Critical-Gate cluster                                                                                | Final check before treating this file as current |
| **§V — Changelog**                | Version history                                                                                                                          | Tracking changes                                 |

______________________________________________________________________

## § 1 — YAML Frontmatter Schema

Every true standard (not a fragment) MUST open with YAML frontmatter, and that frontmatter MUST
contain **only** the following four top-level keys. No fifth key — of any name, for any reason —
is permitted. This is the complete vocabulary; there is no "optional extra field" escape hatch:

- **`name`** — required. Kebab-case; matches the filename stem exactly.
- **`description`** — required. One or two sentences stating what this file governs and when it
  applies, including the file's single topic and its single level of abstraction (high-level
  policy versus low-level mechanics) — see §1.1. This is now the sole descriptive-field name —
  `role` is retired; do not use it, and do not tolerate both `role` and `description` on the same
  file.
- **`standard_id`** — optional. Present only if this file has a real, `INDEX.md`-registered
  `SID-NNN`. Omit entirely for a file with no assigned ID — most of the corpus has none, and that
  is the normal, unremarkable case, not a gap to fill.
- **`load_conditions`** — optional. Prose describing when an agent should read this file, and
  which file-glob patterns it applies to if that is meaningful. This is prose, not structured
  YAML — a sentence or short paragraph, not a `files:`, `triggers:`, or `binds:` block.

```yaml
---
name: <kebab-case-name matching filename stem>
description: <one or two sentences: what this governs and when it applies>
---
```

```yaml
---
standard_id: SID-NNN
name: <kebab-case-name matching filename stem>
description: <one or two sentences: what this governs and when it applies>
load_conditions: >
  Read when <trigger condition>. Applies to `<glob pattern>` and `<glob pattern>`.
---
```

A file may omit both `standard_id` and `load_conditions` — the first example above is a
completely valid, complete frontmatter block on its own. Every fragment (not a true standard) was
previously opened with a `FRAGMENT-HEADER` block, but the fragment header system is now retired
and fully deprecated.

**No other top-level frontmatter key is permitted.** `version`, `status`, `supersedes`,
`superseded_by`, structured `scope` (`scope.files`, `scope.triggers`, `scope.binds`), `owned_by`,
`review_trigger`, and `companion_standards` — all previously permitted by an earlier revision of
this schema — are now forbidden, full stop, regardless of what a prior version of this file once
allowed. Any of these appearing in a standard's frontmatter is a `§C` violation. Glob or
applicability information that `scope.files`, `scope.triggers`, or `scope.binds` used to carry
structurally is now expressed as prose inside `load_conditions` instead — see §E.6.

**Field rules:**

| Field             | Required | Rule                                                                                                                                                                      |
| ----------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `name`            | yes      | Kebab-case; matches filename stem exactly                                                                                                                                 |
| `description`     | yes      | One or two sentences stating governance scope and applicability; the sole descriptive-field name — `role` is retired                                                      |
| `standard_id`     | no       | Include only if this file is under version-lifecycle tracking in `INDEX.md`; sequential `SID-NNN`, assigned at creation, never reused; omit entirely if no ID is assigned |
| `load_conditions` | no       | Prose only — when to read this file and, if meaningful, which glob patterns it applies to; never structured YAML sub-keys                                                 |

### 1.1 — Single Topic, Single Level of Abstraction Per File

A standard's `description` is not only a search-friendly summary — it is a normative declaration
of the file's single topic and its single level of abstraction (high-level policy versus
low-level mechanics). A standard governs exactly one topic, at exactly one level of abstraction.
Mixing two unrelated topics into one file, or mixing high-level policy content with low-level
mechanics content into one file, is itself a violation of this standard — not a stylistic
preference — and requires a split (into two or more files, each with its own `description`) or a
merge (folding the mismatched content into an existing standard that already governs that same
topic and level).

Once `description` is written, it becomes the operative test for every section that follows it:
each section's heading and content is audited against whether it actually matches the declared
topic and abstraction level, not against whether it merely seems relevant to standards authorship
in general. A section whose content diverges — a second, unrelated topic cluster, or a sudden
drop from policy into mechanics, or the reverse — belongs in a different file, not this one. See
`§C` check `C-T01` for the machine-walkable form of this test.

**Version and status no longer live in frontmatter at all.** This is a deliberate design change,
not an oversight:

- The single source of truth for a file's **current version** is the top content row of its own
  `§V — Changelog` table.
- The single source of truth for a file's **current status** (Active, Draft, or Deprecated) is its row
  in `INDEX.md`'s True Standards table.
- `INDEX.md`'s own Version column for a given file is read FROM that file's own `§V` top row, not
  from a frontmatter field — since frontmatter no longer carries one.

Frontmatter `version` and `INDEX.md`'s tracked version have drifted out of sync multiple times in
this repo's own recent history, precisely because they were two independently-maintained copies of
the same fact. Removing the frontmatter copy removes
the possibility of that drift: there is now exactly one place a version number can be wrong.

______________________________________________________________________

## § 2 — Required Sections

Every true standard MUST contain these sections in order:

| Section                          | Purpose                                                            | Skippable?        |
| -------------------------------- | ------------------------------------------------------------------ | ----------------- |
| `## § 0 — Document Index`        | Table listing every section with description and "read when"       | No                |
| `## § 1 … § N` — domain sections | The substantive rules for this standard's scope                    | No (at least one) |
| `## §C — Compliance Checklist`   | Machine-walkable checks with check IDs                             | No                |
| `## §P — Prohibited Patterns`    | Table of forbidden patterns with reason and correct alternative    | No                |
| `## §R — Remediation Map`        | Table mapping check-ID → target file → correct content → fix-owner | No                |
| `## §F — Code of Conduct`        | Prescriptive numbered sequence for applying this standard          | No                |
| `## §E — Examples`               | Concrete before-and-after pairs for key rules                      | No                |
| `## §V — Changelog`              | Version history table                                              | No                |

Fragment files are exempt from §C, §P, §R, §F, §E, and §V — they contain only the injected
content.

Any standard whose opening content (immediately after the frontmatter and title) includes a
Critical-Gate block MUST also carry a `## §Z — Closing Gate Digest` section, positioned per its own
placement rules, containing a verbatim restatement of that opening block. A standard with no
Critical-Gate cluster is exempt from `§Z`; `standard-spec.md` itself is not a special case of this
rule but its first instance — see C-M02 and C-M04.

______________________________________________________________________

## §C — Compliance Checklist

Run this checklist against any standard file in `docs/standards/` to verify
compliance.

### Header block

| Check-ID | Applies-when | Grep pattern | Correct pattern |
| --- | --- | --- | --- |
| C-H01 | Always (true standard) | YAML frontmatter delimiter | Frontmatter present as first block |
| C-H02 | Always (true standard) | `name:` | `name` matches filename stem exactly |
| C-H03 | Always (true standard) | `description:` | Non-empty, one or two sentences |
| C-H04 | File declares `standard_id` | `standard_id:` | Value is a real `SID-NNN` with a matching row in `INDEX.md`'s True Standards table |
| C-H05 | File declares `load_conditions` | `load_conditions:` | Prose (string or block scalar), not a nested mapping or list of sub-keys |
| C-H06 | **Always (true standard)** | Any top-level key not in `{name, description, standard_id, load_conditions}` | No such key present (hard prohibition preventing ad hoc schema re-accumulation) |

Checks retired by the 2026-09-09 four-field schema change (see §V) and why: `C-H03`
(`version:` or `status:` no longer exist in frontmatter — version lives in `§V`, status lives in
`INDEX.md`), the old `C-H04` (`status:` — same reason), `C-H05`–`C-H08` as previously defined
(`scope.files`, `review_trigger`, `scope.triggers`, and `scope.binds` are all forbidden keys now covered
by the blanket prohibition `C-H06` above), and `C-H09` and `C-H10` (`supersedes` and `superseded_by` are
forbidden keys, likewise covered by `C-H06`). These check IDs have been reassigned above to the
new four-field checks; do not conflate the old and new meaning of a given ID when reading historic
`§V` or `CHANGELOG.md` entries that cite the old numbering.

### Required sections

| Check-ID | Applies-when  | Check                    | Correct state                                                         |
| -------- | ------------- | ------------------------ | --------------------------------------------------------------------- |
| C-S01    | True standard | `## § 0` section present | Document Index table with all sections listed                         |
| C-S02    | True standard | `## §C` section present  | Compliance Checklist with check IDs                                   |
| C-S03    | True standard | `## §P` section present  | Prohibited Patterns table with Reason and Correct-alternative columns |
| C-S04    | True standard | `## §R` section present  | Remediation Map table with check-ID, file, correct-content, fix-owner |
| C-S05    | True standard | `## §F` section present  | Code of Conduct with numbered steps                                   |
| C-S06    | True standard | `## §E` section present  | At least one before-and-after example pair                            |
| C-S07    | True standard | `## §V` section present  | Changelog table with Version, Date, Changes columns                   |

### Topic and abstraction-level integrity

| Check-ID | Applies-when | Check | Correct state |
| --- | --- | --- | --- |
| C-T01 | True standard | Read `description` (§1.1); scan every section for an unrelated subject cluster or a mix of high-level policy and low-level mechanics | Every section matches the declared `description` and abstraction level; no unrelated topic cluster or policy-and-mechanics mix |

### Index registration

| Check-ID | Applies-when | Check | Correct state |
| --- | --- | --- | --- |
| C-I01 | File lives under `docs/standards/` | File appears in `docs/standards/INDEX.md` table | Row present with correct type (standard, fragment, or no-header) |
| C-I02 | True standard | `standard_id` in INDEX.md matches frontmatter | IDs match exactly |

### Self-referential compliance (meta-standard only)

| Check-ID | Applies-when | Check | Correct state |
| --- | --- | --- | --- |
| C-M01 | standard-spec.md | standard-spec.md itself has YAML frontmatter | SID-META present |
| C-M02 | standard-spec.md | standard-spec.md contains all required sections | §0, §C, §P, §R, §F, §E, §Z, and §V all present |
| C-M03 | standard-spec.md | This file's Critical-Gate cluster remains the first substantive content after frontmatter | Present in opening position, unchanged in relative order |
| C-M04 | standard-spec.md | `§Z`'s entry is a verbatim match to the opening Critical-Gate block | Character-identical; a wording edit to one without the other fails this check |

______________________________________________________________________

## §P — Prohibited Patterns

| Pattern | Reason | Correct alternative |
| --- | --- | --- |
| Standard without YAML frontmatter | Cannot be machine-walked by compliance scan | Add frontmatter before publishing |
| **Any frontmatter key outside `name`, `description`, `standard_id`, or `load_conditions`** | Primary schema prohibition — prevents ad hoc optional-field bloat | Delete the key; fold load-bearing info into `description` or `load_conditions` prose |
| `role:` used instead of `description:` | `role` is retired; tolerating both re-creates two-names-for-one-concept ambiguity | Rename to `description:` |
| `version:` or `status:` present in frontmatter | Version and status live solely in `§V`'s top row and `INDEX.md`'s row respectively | Delete the field; bump `§V`'s top row and update the `INDEX.md` row instead |
| Structured `scope:` block (`scope.files`, `scope.triggers`, or `scope.binds`) | Structural YAML sub-keys are forbidden; only prose in `load_conditions` is permitted | Rewrite the glob, trigger, and role information as a `load_conditions` sentence |
| `standard_id` value reused across files | Causes silent collision in compliance scan | Assign unique sequential SID-NNN, next after the highest in `INDEX.md` |
| Required section (§C, §P, §R, §F, §E, or §V) omitted | Standard cannot govern without checklist or remediation path | Add all required sections |
| Sections span two or more unrelated topics, or mix high-level policy with low-level mechanics | Violates §1.1's single-topic, single-abstraction-level rule and defeats `C-T01` | Split into separate files by topic and level, or merge into an existing matching standard; update `INDEX.md` |
| Standard created without updating `INDEX.md` | Index becomes stale; compliance scan blind to new standard | Update INDEX.md in same commit |
| Standard retired without updating its `INDEX.md` row to Deprecated | Dead standard remains active in scans (status lives only in `INDEX.md`) | Update the `INDEX.md` row; retire from the True Standards table |
| Prose-only section without machine-walkable check IDs | Cannot be verified by automated scan | Convert to §C table with check IDs |
| `load_conditions:` written as a nested YAML mapping or list instead of prose | Reintroduces structured sub-keys through a different field name | Rewrite as a plain sentence or block-scalar paragraph |

______________________________________________________________________

## §R — Remediation Map

| Check-ID | Failing file | Correct content | Fix-owner |
| --- | --- | --- | --- |
| C-H01 | Any `docs/standards/*.md` without YAML frontmatter | Add the YAML frontmatter block as first lines | standard-author |
| C-H02 | Any true standard missing `name`, or `name` not matching filename stem | Add or fix `name:` | standard-author |
| C-H03 | Any true standard missing `description` | Add `description:` — one or two sentences | standard-author |
| C-H04 | File declares `standard_id` with no matching `INDEX.md` row, or a guessed/invented value | Read `INDEX.md`'s highest `SID-NNN`, assign next sequential value, update `INDEX.md` in same commit | standard-author |
| C-H05 | File declares `load_conditions` as a nested mapping or list instead of prose | Rewrite as plain prose | standard-author |
| C-H06 | Any frontmatter key outside `name`, `description`, `standard_id`, or `load_conditions` (`role`, `version`, `status`, `supersedes`, `superseded_by`, `scope`, `owned_by`, `review_trigger`, `companion_standards`) | Delete the key; fold real information into `description` or `load_conditions` prose | standard-author |
| C-S02 | Any true standard missing `§C` | Add `## §C — Compliance Checklist` section with check-ID table | standard-author |
| C-S03 | Any true standard missing `§P` | Add `## §P — Prohibited Patterns` table | standard-author |
| C-S04 | Any true standard missing `§R` | Add `## §R — Remediation Map` table | standard-author |
| C-S05 | Any true standard missing `§F` | Add `## §F — Code of Conduct` numbered sequence | standard-author |
| C-S06 | Any true standard missing `§E` | Add `## §E — Examples` with at least one before-and-after pair | standard-author |
| C-S07 | Any true standard missing `§V` | Add `## §V — Changelog` table | standard-author |
| C-T01 | True standard with a topically unrelated section cluster or mixed policy and mechanics | Split or move mismatched sections, narrow `description`, and update `INDEX.md` in same commit | standard-author |
| C-I01 | Any standard absent from `INDEX.md` | Add row to appropriate INDEX.md table | standard-author |
| C-I02 | Standard-ID mismatch between file and INDEX.md | Correct whichever is wrong; verify against SID assignment log | standard-author |
| C-M01 | standard-spec.md missing frontmatter, missing `SID-META`, or carrying a fifth key | Restore frontmatter with `standard_id: SID-META`, `name`, `description`, and `load_conditions` | standard-author |
| C-M02 | standard-spec.md missing one of §0, §C, §P, §R, §F, §E, §Z, or §V | Add the missing section per its own §2 requirement | standard-author |
| C-M03 | This file's Critical-Gate cluster moved out of opening position | Move it back to opening position, immediately after frontmatter | standard-author |
| C-M04 | `§Z` wording diverges from the opening Critical-Gate block | Make `§Z` a verbatim copy of the opening block's current wording | standard-author |

______________________________________________________________________

## §F — Code of Conduct

Prescriptive sequence for authoring a new standard from scratch:

01. **Decide whether this standard needs a `standard_id`.** If yes, check `INDEX.md` for the
    highest existing SID-NNN, increment by 1, and reserve that ID before writing any content. If
    no, omit `standard_id` entirely — this is the normal case for most of the corpus.

02. **Write the YAML frontmatter.** Exactly `name` and `description`, plus `standard_id` if
    reserved in step 01, plus `load_conditions` if there is real, checkable applicability
    information to state. No other key. Track this standard's initial status as `Draft` in
    `INDEX.md` (not in frontmatter) until it passes §C compliance.

03. **Write §0 — Document Index.** List every section you plan to write with a one-line
    description and "Read when" column. This serves as the authoring checklist.

04. **Write domain sections (§1 … §N).** Each section must contain substantive rules, not prose
    paraphrases of other documents. Rules must be specific enough to produce a binary
    pass-or-fail result against §C.

05. **Write §C — Compliance Checklist.** For every rule in §1…§N, derive at least one check-ID
    row. Grep pattern must be a string that can be mechanically verified. Do not write a check
    you cannot grep for.

06. **Write §P — Prohibited Patterns.** For every §C check that guards against a wrong pattern,
    add a row here naming the pattern, reason, and correct alternative.

07. **Write §R — Remediation Map.** For every §C check-ID, add a row naming the failing file
    pattern, the correct content to add, and who owns the fix.

08. **Write §F — Code of Conduct.** Write the prescriptive numbered sequence for applying this
    standard. Each step must cite a section it enforces.

09. **Write §E — Examples.** Provide at least one before-and-after pair for the most commonly
    violated rule.

10. **Write §V — Changelog.** Add the initial version row:
    `| 1.0 | YYYY-MM-DD | Initial standard. |`

11. **Self-review against §C.** Run every check in this standard's §C against the new file,
    including C-H06's blanket key-name prohibition. Every check must pass before `INDEX.md`'s row
    for this file is changed from Draft to Active.

12. **Update INDEX.md.** Add a row for the new standard in the correct table, with the version
    number matching this file's own `§V` top row. Set Status to Active. Commit both files
    together.

______________________________________________________________________

## §E — Examples

### E.1 — Correct minimal YAML frontmatter (no `standard_id`)

```yaml
---
name: example-standard
description: >
  Governs an example topic, used here purely to illustrate the minimal frontmatter shape.
---
```

This is the correct shape for a file with no assigned `SID-NNN`: just `name` and `description`.
Nothing else is added.

### E.2 — Incorrect (missing required fields)

Old comment-based metadata is no longer valid because it uses deprecated HTML syntax.

**Violation:** Uses old comment-based metadata instead of YAML frontmatter. Fails C-H01. Fix:
replace it with a complete YAML frontmatter block per §1.

### E.3 — Correct §C check-ID row

```markdown
| C-H01 | Always (true standard) | YAML frontmatter delimiter | Frontmatter present as first block |
```

### E.4 — Incorrect §C row (no grep pattern)

```markdown
| C-H01 | Always | Has a header | Present |
```

**Violation:** "Has a header" is not a grep pattern; "Present" is not a machine-verifiable
correct state. Fix: provide the exact string to grep and the expected structural state.

### E.5 — Index update obligation

Correct: adding `dispatch-block-standard.md` to the INDEX.md table **in the same commit** that
creates or modifies the standard.

Incorrect: creating a standard in one commit and updating INDEX.md in a later commit, or not
updating INDEX.md at all.

### E.6 — Before and after: heavy frontmatter reduced to the four-field shape

**Before** (an illustrative standard with an invented name, `example-io-standard`; no such file exists here — the heavy schema is now entirely
forbidden):

```yaml
---
name: example-io-standard
standard_id: SID-001
version: 1.3
status: active
role: "Governs session and invoke artifact I/O, including paths, writes, scripts, checks, and remediation."
scope:
  files:
    - ".claude/agents/**/*.md"
    - "skills/**/*.md"
    - ".harness/skills/definitions/**/*.md"
---
```

**After** (correct four-field shape — `version` and `status` moved to `§V` and `INDEX.md`, `role`
renamed to `description`, `scope.files` folded into `load_conditions` prose):

```yaml
---
standard_id: SID-001
name: example-io-standard
description: >
  Governs session and invoke artifact I/O, including paths, writes, scripts, checks, and
  remediation.
load_conditions: >
  Read when authoring or reviewing session or invoke I/O logic. Applies to
  `.claude/agents/**/*.md`, `skills/**/*.md`, and `.harness/skills/definitions/**/*.md`.
---
```

### E.7 — Violation: an extra, disallowed key

```yaml
---
name: example-standard
description: "Governs something."
owned_by: standard-author
---
```

**Violation:** `owned_by` is not one of `name`, `description`, `standard_id`, or `load_conditions`.
Fails C-H06 regardless of how useful the field seems — the fix is to delete it, folding the
maintainer information into `description` prose only if it is genuinely load-bearing, e.g.
`description: "Governs something; maintained by standard-author."`

______________________________________________________________________

## §Z — Closing Gate Digest

> **CRITICAL-GATE — Standard-ID assignment is INDEX.md-sourced, never guessed.** Before writing a
> `standard_id` into any true standard's frontmatter — whether authoring a new standard or
> correcting an existing one — read `INDEX.md`'s current True Standards table, take the highest
> assigned `SID-NNN`, and use the next sequential integer; never a provisional, memorized, or
> invented value. Update `INDEX.md`'s own row for this file in the same commit as any change to
> its `standard_id`, `version`, or `status`. This repo has already paid for the alternative once:
> three files in a companion standards family were each originally authored with a guessed ID that
> collided with an already-assigned real ID, and had to be renumbered only after `INDEX.md` was
> actually checked. Satisfied-state signal: every `standard_id` value in the corpus has exactly one
> owning file, that file's frontmatter `standard_id`, `version`, and `status` match its row in
> `INDEX.md`'s True Standards table character-for-character, and no `SID-NNN` was ever assigned
> without first reading `INDEX.md`'s current state.

______________________________________________________________________

## §V — Changelog

| Version | Date | Changes |
| --- | --- | --- |
| 0.0 | 2026-09-14 | Migrated and adapted for LAIATH: resolved layout paths (`docs/standards`, `docs/lang`, `docs/playbooks`, `.claude/agents`, `skills/`, `.harness/skills/definitions`), fixed companion citations, and created the `changelog-archive/` layout. |
