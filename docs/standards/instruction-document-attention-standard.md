---
standard_id: SID-004
name: instruction-document-attention-standard
description: >
  Governs section placement and salience management in LLM-consumed instruction documents
  (CLAUDE.md, role.md, appendix.md, and equivalent agent-facing files) so that critical or
  foundational directives cannot be structurally bypassed. Companion to
  `dispatch-context-scoping-standard.md`, `context-scoping-and-compaction-standard.md`,
  `markdown.md`, `standard-spec.md`, and `docs/playbooks/instruction-standards-bootstrap.md`.
load_conditions: >-
  Applies to `.claude/agents/**/*.md`, `skills/**/*.md`, `.harness/skills/definitions/**/*.md`,
  `docs/lang/**/*.md`, and `docs/standards/**/*.md`.
---

# Instruction Document Attention Standard

> **CRITICAL-GATE — Full-coverage classification.** When applying this standard to any file
> (including this one): classify every section by the § 2 two-condition test alone, never by section
> title or apparent importance, and if a cluster passes that test it MUST have a verbatim entry in
> that file's Closing Gate Digest (§3.1) — a cluster covered only by opening-position placement, with
> no digest entry, has not actually been reinforced. Satisfied-state signal: every section carries a
> recorded § 2 class, and the Closing Gate Digest contains one entry per Critical-Gate cluster with no
> omissions (verify with `§C` checks C-AT06 and C-AT02a).

> [!IMPORTANT]
> `markdown.md` governs syntax and typesetting. `standard-spec.md` governs which sections a standard
> must contain. Neither governs *where* content sits relative to how an LLM allocates attention
> across a long context. This standard fills that gap: it applies whenever the reader of the file is
> an LLM agent executing instructions, not a human browsing reference material. This file is
> self-sufficient for a normal authoring or review pass — do NOT load `CHANGELOG.md` or `docs/standards/changelog-archive/` during such a pass. Load them only when (a)
> explicitly asked to explain why a rule exists, or (b) performing a meta-review of this file's own
> amendment history.

______________________________________________________________________

## § 0 — Document Index

| Section                                   | What it covers                                                                                    | Read when                                                                                                 |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| **§ 1 — Why Position Governs Compliance** | The attention-decay model this standard is built on, and why it predicts bypass                   | Before restructuring any instruction file                                                                 |
| **§ 2 — Position Classes**                | Three-tier classification of content by required position                                         | Classifying each section of a file before reordering                                                      |
| **§ 3 — The Anchor-Gate Pattern**         | How to phrase and place a non-bypassable gate instruction                                         | Authoring any Tier-A / must-not-skip rule                                                                 |
| **§ 4 — Section Ordering Algorithm**      | Deterministic procedure for ordering sections once classified                                     | Reordering an existing file or drafting a new one                                                         |
| **§ 5 — Extraction Decision Procedure**   | When and where to move content out of a file, without hardcoding a destination                    | Trimming a file down to its per-turn-necessary content                                                    |
| **§ 6 — Salience Density Limits**         | Why uniform severity tagging defeats its own purpose, and the fix                                 | Any file using severity or tier tags on more than a few rules                                             |
| **§C — Compliance Checklist**             | Machine-walkable checks for this standard's own placement rules, plus self-referential compliance | After applying § 2–§ 6 to a re-authored file. Not the applied per-file clearance list — see §C's own note |
| **§P — Prohibited Patterns**              | Placement patterns that are never permitted                                                       | Before any edit to an in-scope file                                                                       |
| **§R — Remediation Map**                  | Check-ID → symptom → fix                                                                          | When a §C check fails                                                                                     |
| **§F — Code of Conduct**                  | Prescriptive sequence for restructuring an existing instruction file                              | Starting a restructure                                                                                    |
| **§E — Examples**                         | Before-and-after using a real buried-gate case                                                    | When §C or §P examples are needed                                                                         |
| **§Z — Closing Gate Digest**              | Verbatim restatement of this standard's own Critical-Gate cluster (self-applied per §3.1)         | Final check before treating this standard as current                                                      |
| **§V — Changelog**                        | Version history                                                                                   | Tracking changes                                                                                          |

______________________________________________________________________

## § 1 — Why Position Governs Compliance

An LLM does not weight every token in its context window equally. Content near the start and end
of a context window is attended to more reliably than content in the middle — the "lost in the
middle" effect. This is not a comprehension failure; the model *can* parse mid-document content
correctly when asked to. The failure mode is different: under normal task execution, mid-document
content is *deprioritized relative to competing signals*, and a rule that is never re-surfaced by
position tends to lose the competition against whatever is currently salient (the active task, a
tool result, a recent error).

This has a direct consequence for instruction-file design: **a rule's textual presence in the file
is not the same as its behavioral presence in the agent's working attention.** A rule stated once,
in the middle of a document, competing with a dozen similarly-formatted rules, is textually present
but not reliably behaviorally present. This is a structural property of the document, not a defect
in the agent.

**Design principle:** any rule whose violation is costly (a security gate, a state-reload
requirement, a hard constraint) must not depend on mid-document placement alone to survive. It
needs either edge placement, restated reinforcement, or both.

______________________________________________________________________

## § 2 — Position Classes

Before reordering any file, classify every section into exactly one of three classes. This
classification — not topical grouping — drives placement.

| Class                | Definition                                                                                                                                                                                            | Required placement                                                                 |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| **Critical-Gate**    | A rule whose bypass is high-cost and where the failure mode is silent (the agent proceeds without noticing it skipped something)                                                                      | Opening position, restated at closing position (§ 3)                               |
| **Structural**       | Content the reader needs in order to correctly interpret everything that follows (role definitions, term definitions, severity-tag legends)                                                           | Immediately after Critical-Gate content, before any domain rule that depends on it |
| **Reference-Detail** | Content consulted occasionally, or only once a Critical-Gate or Structural section has already routed the reader to it (path-resolution mechanics, ID-scheme internals, edge-case exception handling) | Middle of the document, or extracted per § 5                                       |

A section is Critical-Gate only if **both** conditions hold: (a) skipping it produces incorrect
behavior that is not self-evidently wrong to the agent in the moment, and (b) no downstream hook
or mechanism catches the omission. If a hook backstops the rule, mid-document placement is lower
risk — the classification exists specifically to protect rules that have no other safety net.

Apply this test per **rule-cluster**, not per individual sentence. A set of related axioms that
are always invoked together (e.g. four foundational reasoning principles that all govern how the
agent interprets every rule below them) is one Critical-Gate cluster, not four separate ones — they
share one opening block and one entry in the closing digest (§ 3). A file's Role Declaration and its
Load-and-state-reload rule are typically *separate* clusters even though both are Critical-Gate, because
they gate different things and can be checked independently.

> [!IMPORTANT]
> Do not classify by section title or by how the document currently groups content — classify by
> the two-condition test. A document's "principles" section and its "load rule" section are not
> automatically the only Critical-Gate content; a role-boundary statement ("only the orchestrator
> calls X", "dispatch is one level deep") usually passes the same test, since violating it is
> silent (nothing errors) and often has no hook that can see the precondition from inside the
> violating call.

> [!NOTE]
> There is no fixed cap on Critical-Gate cluster count. What must stay small is the closing digest
> (§ 3) relative to the file — if classification produces so many clusters that the digest becomes a
> second full copy of the document, the clusters are too finely split; merge related ones per the
> rule-cluster guidance above rather than dropping any from the digest.

> [!NOTE]
> This classification applies only to agent-facing instruction files. `CHANGELOG.md`,
> `changelog-archive/**`, and `provenance/**` files (per `context-scoping-and-compaction-standard.md`
> § 5) are data artifacts, not instructions — they are read for reference, never executed. Do not
> apply Position Classes, the Anchor-Gate pattern (§ 3), or the Closing Gate Digest requirement (§ 4)
> to them; see `docs/playbooks/instruction-standards-bootstrap.md` §5.

______________________________________________________________________

## § 3 — The Anchor-Gate Pattern

A Critical-Gate rule is authored differently from a Structural or Reference rule. It is not
prose to be understood; it is a checkable condition to be executed.

**Requirements for a Critical-Gate instruction:**

- States the trigger condition and the required action in the first sentence, before any exception
  or caveat.
- Uses an imperative mood ("Read X now"), not a descriptive mood ("X should be read").
- Defines one literal, greppable satisfied-state signal (an exact string, a file's presence, a
  specific tool-call outcome) that both the agent and a reviewing process can check without
  interpretation.
- Carries its exception-handling and edge-case mechanics in a **separate**, lower-position block —
  never inline before the imperative. A reader who stops after the first sentence must already have
  the complete, correct instruction.
- Is restated **verbatim** — same wording, same satisfied-state signal — at the closing position of
  the document (§ 2, § 4), as part of the Closing Gate Digest below. Verbatim restatement lets the
  agent pattern-match "have I already satisfied this" against two positions instead of one, and
  gives the rule a presence in the recency-weighted zone as well as the primacy-weighted zone.

### 3.1 — The Closing Gate Digest

The closing restatement is **one consolidated section, not one rule's worked example repeated
elsewhere in the file.** Every cluster classified Critical-Gate in § 2 gets an entry in this single
digest — a file with three Critical-Gate clusters produces one digest section containing three
verbatim entries, not three scattered restatement blocks or a digest that covers only the most
obviously procedural one (a state-reload check, say) while leaving foundational reasoning axioms or
role-scope boundaries unrepresented.

**Rule:** if a cluster passed the § 2 two-condition test, it is in the digest. There is no informal
tier below "Critical-Gate but doesn't need restating" — a cluster that does not need restating did
not actually pass the test and should be reclassified Structural.

**Digest entry format**, one block per cluster, in the same order the clusters first appear earlier
in the file:

```markdown
## §Z — Closing Gate Digest

> <verbatim core sentence of Critical-Gate cluster 1>

> <verbatim core sentence of Critical-Gate cluster 2>

> <verbatim core sentence of Critical-Gate cluster 3>
```

Each entry may compress a cluster's supporting elaboration (rationale, worked examples) out of the
digest — only the checkable core sentence and its satisfied-state signal need to survive verbatim —
but it may not compress *which clusters appear*. Omitting a cluster from the digest because it reads
as "principles" or "context" rather than a discrete action item is the exact failure this section
exists to prevent: foundational reasoning axioms are exactly the kind of content that has no hook
backstop and therefore benefits most from edge-position reinforcement, not less.

______________________________________________________________________

## § 4 — Section Ordering Algorithm

Apply this order once every section has a class from § 2:

1. All Critical-Gate sections, each as a short, self-contained block per § 3. If there is more than
   one, order them by execution sequence (what must happen first), not by topic.

2. Structural sections needed to interpret anything below (role and term definitions).

3. Domain-Reasoning sections in dependency order — a section that assumes vocabulary or roles from
   an earlier section comes after it, never before.

4. Reference-Detail sections that were not extracted per § 5.

5. The Closing Gate Digest (§3.1), as the final substantive section before any changelog. It must
   contain one entry for **every** cluster placed in step 1 — a digest that restates only the
   procedurally obvious gate (a reload check) while dropping foundational-principle or
   role-boundary clusters fails §C's C-AT02 for those clusters just as surely as if they had never
   been restated at all.

6. Changelog, per `markdown.md` §13, remains the true final section — the Closing Gate Digest sits
   immediately before it, not after it, since a changelog is documentation about the file, not an
   instruction to execute. **A `§V` heading is required in every in-scope file regardless of where
   the changelog's actual content lives.** `context-scoping-and-compaction-standard.md` § 5–§ 6
   permits — and for files with a growing amendment history, requires — extracting the changelog's
   *content* to a standalone `CHANGELOG.md` and `changelog-archive/` system for hot-path token cost
   reasons. That extraction is a § 5 content move like any other and is bound by the same C-AT11
   pointer requirement: `§V` itself is never deleted, and never collapsed to bare prose — it stays
   a real pipe table per `markdown.md` §13 and C-CL03, just a compressed one whose oldest rows are
   replaced by a single archive-pointer row (see § 5 step 3, below). A file with no `§V` heading at all, on the theory that the content moved, has
   performed a silent removal, not a compliant extraction.

   > [!NOTE]
   > This rule governs **source** files. A documented, deterministic build step that strips `§V`
   > when producing a deployed-runtime artifact from a source file is a distinct, sanctioned case —
   > see `docs/playbooks/instruction-standards-bootstrap.md` §4 for the exact conditions. It does not relax this
   > rule for the source file itself, which always keeps the full stub.

This produces the same "sandwich" for every file: gate → context → detail → gate.

______________________________________________________________________

## § 5 — Extraction Decision Procedure

Where extracted content should land depends on the project's actual file architecture, not a fixed
rule — a workspace with a single `role.md` companion file has different options than one with a
tiered standards, agents, and pitfalls hierarchy. What is fixed is the **decision procedure** for whether
a section should move at all, and what must be left behind if it does.

For each Reference-Detail section, ask in order:

1. **Per-turn test.** Does every dispatched reader of this file need this content on *every* turn,
   regardless of task? If no, it is a candidate for extraction — continue. If yes, it stays.

2. **Destination test.** Does another file in the project already own this domain (a role-dispatch
   file, a standards file, a per-agent rule fragment)? If yes, that file is the destination. If no
   such file exists yet, extraction is not automatically correct — creating a new file to hold one
   section can itself become a new mid-document burial site. Weigh against leaving it in place.

3. **Pointer requirement.** If content moves, the original location keeps a one-line pointer
   (topic + destination path), not silence. A reader scanning the original file must still learn
   that the content exists and where it went — removal without a pointer creates a discoverability
   gap, not a simplification.

   > [!NOTE]
   > For `§V — Changelog` specifically: `markdown.md` §13 is authoritative for the heading string,
   > final-section position, and pipe-table body requirement (checks `C-CL01`–`C-CL03`) — this
   > standard does not re-derive those mechanics, only adds when and how to extract *old* entries out
   > of that table. `§V` must remain a real pipe table (Version, Date, and Changes) even when its content is
   > substantially externalized per `context-scoping-and-compaction-standard.md` § 5–§ 6 — a bare
   > pointer sentence with no table fails `C-CL03`. The compliant compressed form keeps recent-active
   > rows in place and replaces only the *older* rows with one explanatory row:
   >
   > ```markdown
   > ## §V — Changelog
   > | Version | Date | Changes |
   > | --- | --- | --- |
   > | 2.3 | 2026-09-01 | <most recent entry, in full> |
   > | 2.2 | 2026-08-15 | <next most recent entry, in full> |
   > | — | — | Earlier versions archived — see `changelog-archive/` for full history and `provenance/` for incident detail. |
   > ```

4. **Re-classification on arrival.** Content does not necessarily keep its class after moving. A
   Reference-Detail section extracted into a dispatch-mechanics file may become that file's own
   Critical-Gate section if it is the first thing a dispatched reader must act on. Re-run § 2
   classification in the destination file rather than assuming the source classification carries
   over.

> [!CAUTION]
> Extraction that removes a rule's only textual trace from the file the agent actually reads at
> the relevant moment does not reduce bypass risk — it relocates the bypass. Only extract content
> the reader does not need to act on *from this file, at this point in execution*.

______________________________________________________________________

## § 6 — Salience Density Limits

A severity or tier tag works by contrast: it tells the reader "this one is different from the
surrounding text." If most rules in a document carry the same tag, the tag stops conveying
information — every rule reads as equally urgent, which is functionally identical to no rule
reading as urgent, since nothing stands out as the one to check first.

Rules:

- A severity or tier tag is reserved for content that is genuinely higher-stakes than its
  neighbors — not applied by default to every normative sentence.
- If more than roughly a third of a document's rules carry the top severity tag, treat that as a
  signal to re-audit: either most of those rules are not actually top-severity, or the document is
  trying to do more than a single file should.
- Elaboration that exists to justify or score a rule (a "Done-or-Failure" rubric, worked examples,
  detailed exception tables) is not part of the rule's Critical-Gate presentation — see § 5's
  per-turn test. The bare rule stays where classified; its elaboration is a Reference-Detail
  candidate.

______________________________________________________________________

## §C — Compliance Checklist

> [!NOTE]
> This section is the standard's own **generic, reusable** self-compliance checklist — required by
> `standard-spec.md` §2 for any true standard, and applicable to *any* file this standard governs.
> It is not a substitute for an **applied, instance-specific clearance checklist** for one particular
> file (e.g. `<file>-attention-clearance-checklist.md`), which instantiates these check-IDs against
> that file's actual, named Critical-Gate clusters with concrete pass-or-fail rows. Produce the applied
> checklist as its own file — do not fold it into this section.

Run this checklist against any in-scope file **after** applying § 2–§ 6. This is the post-restructure
clearance list: every check must pass before the restructured file replaces the original.

### Critical-Gate placement

| Check-ID | Applies-when | Check | Correct state |
| --- | --- | --- | --- |
| C-AT01 | File has ≥1 Critical-Gate section | Locate the first Critical-Gate section's heading position in the file | First substantive content after frontmatter and title, before § 0 index if one exists |
| C-AT02 | File has ≥1 Critical-Gate section | Search Closing Gate Digest for a verbatim match of each Critical-Gate cluster's core imperative against the § 2 list | Match found for **every** cluster on the list — not just the most procedural one |
| C-AT02a | File has ≥2 Critical-Gate sections | List which clusters have a digest entry versus which were classified but omitted | Zero omitted — a partial digest covering only procedural checks fails even if C-AT02 passes for covered clusters |
| C-AT03 | File has ≥1 Critical-Gate section | Compare the opening-position and closing-position wording of each restated rule character-for-character | Identical — not paraphrased, not summarized |
| C-AT04 | File has ≥1 Critical-Gate section | Read the first sentence of each Critical-Gate block in isolation, without reading further | The imperative + trigger condition is fully understandable from that sentence alone |
| C-AT05 | File has ≥1 Critical-Gate section | Check whether any exception, caveat, or edge-case clause appears before the first imperative sentence of the block | None — exceptions and caveats appear only after the core imperative |

### Position-class integrity

| Check-ID | Applies-when | Check | Correct state |
| --- | --- | --- | --- |
| C-AT06 | Always | Confirm a § 2 class (Critical-Gate, Structural, or Reference-Detail) was explicitly assigned to each section | Every section has exactly one class recorded (in authoring notes or commit message) |
| C-AT07 | Always | Walk the file top to bottom; confirm order is Critical-Gate → Structural → Domain → Reference-Detail → restated Critical-Gate | No Reference-Detail section appears before a Structural section it does not depend on |
| C-AT08 | Always | Confirm a § 2 rule-cluster justification is recorded for each Critical-Gate section (related axioms count as one cluster) | Each Critical-Gate has a two-condition-test justification; over-split clusters are flagged and merged |

### Salience density

| Check-ID | Applies-when | Check | Correct state |
| --- | --- | --- | --- |
| C-AT09 | File uses any severity or tier tag | Count rules carrying the top-severity tag ÷ total tagged rules | ≤ ~33%; if higher, re-audit per § 6 |
| C-AT10 | Any rule has an elaboration block (rubric, worked example, exception table) | Confirm the elaboration is separable from the bare rule without losing the rule's meaning | Bare rule reads completely on its own; elaboration is Reference-Detail-classed |

### Extraction integrity

| Check-ID | Applies-when | Check | Correct state |
| --- | --- | --- | --- |
| C-AT11 | Any content extracted per § 5 | Confirm a one-line pointer (topic + destination) remains at the original location | Pointer present, not silent removal |
| C-AT12 | Any content extracted per § 5 | Confirm § 5's per-turn test was applied and recorded (why this content is not needed every turn) | Justification present in commit message or authoring note |
| C-AT13 | Any content extracted per § 5 | Re-run § 2 classification on the extracted content in its destination file | Destination-file class recorded; not silently assumed unchanged from source |
| C-AT18 | Changelog externalized per `context-scoping-and-compaction-standard.md` | Confirm `§V — Changelog` still exists as a real pipe table (`markdown.md` C-CL03) with older rows replaced by one archive-pointer row | `§V` present as the true final section and compliant table; not deleted or collapsed to prose |

### Self-referential compliance (this standard's own file)

| Check-ID | Applies-when | Check | Correct state |
| --- | --- | --- | --- |
| C-AT14 | Always | Confirm this file has one Critical-Gate cluster ("Full-coverage classification") as an opening Anchor-Gate block per § 3 before `[!IMPORTANT]` | Present as the first substantive content after the H1 title |
| C-AT15 | Always | Confirm `§Z — Closing Gate Digest` sits immediately before `§V — Changelog` and matches the C-AT14 opening block character-for-character | Present, positioned correctly, verbatim match |
| C-AT16 | Always | Cross-check numeric/categorical claims in `§C`/`§R` against `§ 1`–`§ 6` for contradictions introduced by prior revisions | No contradiction found (guards the v1.1 C-AT08 failure class) |
| C-AT17 | Always | Confirm every row in `§ 0 — Document Index` accurately describes the current body text of its section | No stale index description (guards the pre-v1.2 §C row failure class) |

______________________________________________________________________

## §P — Prohibited Patterns

| Pattern | Reason | Correct alternative |
| --- | --- | --- |
| Critical-Gate rule stated only once, mid-document | No edge-position presence; competes for attention against neighboring rules with no reinforcement | Apply the Anchor-Gate pattern (§ 3): opening position + verbatim closing restatement |
| Exception or caveat clauses preceding the core imperative in a gate rule | A reader extracting the first sentence gets an incomplete or wrong instruction | Core imperative first; exceptions in a separate, lower-priority clause afterward |
| Every rule in a file tagged with the same top-severity marker | Tag loses contrast; nothing reads as more urgent than anything else | Reserve top severity for genuinely higher-stakes rules per § 6 |
| Restating a gate rule at the end with different wording than the opening statement | Breaks literal pattern-matching against the satisfied-state signal; reads as a weaker rule | Restate verbatim, character-for-character, per C-AT03 |
| Extracting content to another file with no pointer left behind | Creates a silent discoverability gap; the original file's reader never learns the content exists | Leave a one-line pointer (topic + destination) per § 5 step 3 |
| Assigning a fixed destination file for extracted content regardless of project layout | Different projects have different layouts; a hardcoded destination may not exist or be wrong | Apply the § 5 decision procedure; let the destination be architecture-dependent |
| A Critical-Gate rule with no literal, greppable satisfied-state signal | Neither the agent nor a reviewer can mechanically check whether it was satisfied | Define an exact string, file, or tool-outcome signal per § 3 |

______________________________________________________________________

## §R — Remediation Map

| Check-ID | Symptom | Fix | Fix-owner |
| --- | --- | --- | --- |
| C-AT01 | Critical-Gate section is not the first substantive content | Move it immediately after frontmatter and title, ahead of any index or structural section | document-author |
| C-AT02 | No verbatim restatement found in final 20% of file | Add a Closing Gate Digest (§3.1) restating the exact imperative + signal before `§V` | document-author |
| C-AT02a | Digest exists but omits one or more classified Critical-Gate clusters | Add each missing cluster's verbatim core sentence as its own digest entry | document-author |
| C-AT03 | Opening and closing wording differ | Replace the closing restatement with an exact copy of the opening imperative sentence | document-author |
| C-AT04 | First sentence alone is not fully actionable | Rewrite so trigger + imperative + signal fit in the first sentence; move caveats down | document-author |
| C-AT05 | Exception clause precedes the core imperative | Reorder: imperative first, exceptions in a clearly separated follow-on clause | document-author |
| C-AT08 | Critical-Gate has no recorded § 2 justification, or one cluster is over-split | Record the § 2 test justification per cluster; merge sections invoked together per § 2 | document-author |
| C-AT09 | Top-severity tag exceeds ~33% of tagged rules | Re-audit tag assignments per § 6; demote Structural or Reference-Detail rules | document-author |
| C-AT10 | Elaboration block is not separable from the bare rule | Split into a bare-rule sentence (kept in place) and a Reference-Detail elaboration block | document-author |
| C-AT11 | Content removed with no pointer left behind | Add a one-line "see `<destination>` for `<topic>`" note at the original location | document-author |
| C-AT13 | Extracted content's class in the destination file was not re-evaluated | Re-run § 2 classification in the destination file | document-author |
| C-AT18 | `§V` heading deleted entirely, or collapsed to bare prose with no table | Restore `§V` as a real pipe table (`markdown.md` C-CL03) with one archive-pointer row | document-author |
| C-AT14 | No opening Anchor-Gate block for this standard's own Critical-Gate cluster | Add the "Full-coverage classification" block right after H1, before any scope note | standard-author |
| C-AT15 | No `§Z — Closing Gate Digest`, or its entry doesn't match the opening block | Add or correct `§Z` immediately before `§V` with a verbatim copy of the C-AT14 block | standard-author |
| C-AT16 | A `§C`/`§R` row contradicts current `§ 1`–`§ 6` text (e.g. stale cluster cap) | Align the `§C`/`§R` row and domain section in the direction of reviewed intent | standard-author |
| C-AT17 | A `§ 0` index row describes prior wording rather than current body text | Rewrite the index row's description to match current body text | standard-author |

______________________________________________________________________

## §F — Code of Conduct

Prescriptive sequence for restructuring an existing instruction file against this standard:

01. **Inventory every section.** List each current section by heading, one row per section, before
    changing anything.

02. **Classify per § 2.** For each row, assign Critical-Gate, Structural, or Reference-Detail. Apply
    the two-condition test for Critical-Gate explicitly — do not classify by gut feel.

03. **Run the extraction decision procedure (§ 5) on every Reference-Detail row.** Record the
    per-turn-test answer and, if extracting, the destination-test answer. Do not extract anything
    that fails the per-turn test in the "needed every turn" direction.

04. **Rewrite each Critical-Gate section per § 3.** Core imperative first sentence, exceptions after,
    one literal satisfied-state signal, imperative mood.

05. **Reorder per § 4.** Gate sections first, then Structural, then Domain, then remaining
    Reference-Detail, then the verbatim Critical-Gate restatement, then the changelog.

06. **Add the closing restatement.** Copy each Critical-Gate opening block's core sentence verbatim
    into the closing block. Do not paraphrase.

07. **Audit salience density per § 6.** Count tag usage; demote over-tagged rules; separate rule text
    from elaboration or rubric content.

08. **Leave pointers for anything extracted.** One line per extraction, at the original location.

09. **Run §C in full.** Every check must pass before the restructured file replaces the original.

10. **Run the companion `markdown.md` §C as well.** This standard governs placement; `markdown.md`
    still governs syntax and typesetting on the same file.

11. **Record the change in §V — Changelog**, per `markdown.md` §13, including which sections were
    reclassified, reordered, or extracted and to where.

______________________________________________________________________

## §E — Examples

### E.1 — Buried gates vs. Anchor-Gate pattern with full digest

A file may have several distinct Critical-Gate clusters — a state-reload check, foundational
reasoning axioms, and a role-dispatch boundary are three *different* clusters, each independently
passing the § 2 test. All three belong in the digest; none is more "the gate" than the others.

**Before (three Critical-Gate clusters, each buried mid-document, none restated):**

```markdown
## § 1 — Role Declaration
This workspace runs a two-role system, and dispatch is one level deep only...
### Load Rule (Tier A)
- Main conversation thread → load `role.md` before the first tool call of the
  session... [several sentences of caveats] ...Output `[ORCHESTRATOR-REFRESH]
  role.md reloaded post-compaction.` to confirm.

## § 2 — Baseline Principles (World View)
> Category-solving over instance-patching. A pointed-at instance is evidence of a category...
> Input-context-first RCA. All agents in this workspace are input-context-based...
[two more principles, no restatement anywhere later in the file]
```

**After (three clusters, each opened per § 3, all three collected in one Closing Gate Digest):**

```markdown
# CLAUDE.md

> BEFORE ANY TOOL CALL: if `[ORCHESTRATOR-REFRESH] role.md reloaded post-compaction.` is not
> already visible in context, Read `role.md` now, then emit that exact string.
> No exceptions, no deferral.

> Dispatch is one level deep only: only the orchestrator calls `Agent()`; a subagent never
> dispatches another subagent.

> Before any fix, output the category name and at least one other scanned instance of the same
> category — a fix that patches only the cited example without scanning for other instances is
> incomplete. [remaining three World View axioms follow the same opening pattern]

...

## §Z — Closing Gate Digest

> BEFORE ANY TOOL CALL: if `[ORCHESTRATOR-REFRESH] role.md reloaded post-compaction.` is not
> already visible in context, Read `role.md` now, then emit that exact string.
> No exceptions, no deferral.

> Dispatch is one level deep only: only the orchestrator calls `Agent()`; a subagent never
> dispatches another subagent.

> Before any fix, output the category name and at least one other scanned instance of the same
> category.

> [remaining World View axiom restatements, one per cluster]

## §V — Changelog
```

**Violation in the "before" version:** fails C-AT01 (none at opening position), C-AT02 and C-AT02a (no
digest at all — all three clusters omitted, not just one), and C-AT05 (compaction-restore caveat
precedes the Load Rule's core imperative).

### E.1b — Partial digest (the failure this standard specifically targets)

**Before:** a restructure adds a Closing Gate Digest, but it contains only the Load Rule
restatement — the World View axioms and the role-dispatch boundary were classified Critical-Gate
in § 2 but treated as "already covered by being near the top" and left out of the digest.

**Violation:** passes C-AT02 for the Load Rule cluster in isolation, but fails C-AT02a — a
per-cluster audit shows two classified clusters have no digest entry. This is not a lesser version
of full compliance; per §3.1, a cluster that passed the two-condition test but was excluded from
the digest was never actually reinforced, regardless of how obviously "important" its section
looked earlier in the file. Fix: add the missing entries per C-AT02a's remediation.

### E.2 — Salience density

**Before:** 11 of 14 rules in a file tagged `(Tier A)`.

**After:** Re-audit per § 6 finds 4 rules are genuinely no-hook-backstop, silent-failure gates;
the remaining 7 are demoted to untagged normative statements or a lower-severity tag defined by
the file's own glossary. Fails C-AT09 before the fix (11/14 ≈ 79%), passes after (4/14 ≈ 29%).

### E.3 — Extraction with a pointer

**Before:** A path-resolution mechanics section is deleted from `CLAUDE.md` and moved to `role.md`,
with no trace left.

**After:**

```markdown
### §0.3 — Session/Skill Identifiers
See `role.md` §0 for path-resolution mechanics (session/invoke directory construction, the
`--query target_dir` resolver). This file states only the identifiers themselves.
```

**Violation in the "before" version:** fails C-AT11 — silent removal with no pointer.

______________________________________________________________________

## §Z — Closing Gate Digest

> **CRITICAL-GATE — Full-coverage classification.** When applying this standard to any file
> (including this one): classify every section by the § 2 two-condition test alone, never by section
> title or apparent importance, and if a cluster passes that test it MUST have a verbatim entry in
> that file's Closing Gate Digest (§3.1) — a cluster covered only by opening-position placement, with
> no digest entry, has not actually been reinforced. Satisfied-state signal: every section carries a
> recorded § 2 class, and the Closing Gate Digest contains one entry per Critical-Gate cluster with no
> omissions (verify with `§C` checks C-AT06 and C-AT02a).

______________________________________________________________________

## §V — Changelog

| Version | Date | Changes |
| --- | --- | --- |
| 0.0 | 2026-09-14 | Migrated and adapted for LAIATH: resolved layout paths (`docs/standards`, `docs/lang`, `docs/playbooks`, `.claude/agents`, `skills/`, `.harness/skills/definitions`), fixed companion citations, and created the `changelog-archive/` layout. |
