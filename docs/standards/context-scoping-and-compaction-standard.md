---
standard_id: SID-005
name: context-scoping-and-compaction-standard
description: >
  Governs how an instruction or changelog document is periodically compacted and distilled over
  its lifetime, so that a document's own accumulated history does not degrade step-execution
  fidelity on its active rules. Dispatch-scoping is governed separately by
  `dispatch-context-scoping-standard.md` (SID-006) §6-§7; companion to that file,
  `instruction-document-attention-standard.md`, and `standard-spec.md`.
load_conditions: >-
  Applies to `.claude/agents/**/*.md`, `skills/**/*.md`, `.harness/skills/definitions/**/*.md`,
  `docs/lang/**/*.md`, `docs/standards/**/*.md`, `docs/standards/CHANGELOG.md`,
  `docs/standards/changelog-archive/**/*.md`,
  `docs/lang/CHANGELOG.md`, and `docs/lang/changelog-archive/**/*.md`.
---

# Context Scoping and Compaction Standard

> **CRITICAL-GATE — Hot-path purity through compaction.** Before adding any incident narrative, war
> story, or amendment story to a live instruction file, distill it to its rule form (§ 4) and place
> only the rule — with a one-line citation, never the story — in the file's governing section. The
> narrative itself is written to `provenance/` and never to the instruction file's own body. This
> does **not** authorize deleting the `§V — Changelog` heading, or collapsing it to bare prose:
> `instruction-document-attention-standard.md` § 4 and C-AT11 require `§V` to remain the file's true
> final section, and `markdown.md` §13 and C-CL03 require its body to stay a real pipe table — compaction
> keeps recent-active rows in that table and replaces only older rows with a single archive-pointer
> row (§ 6, below); it never removes the table itself or the narrative-bearing rows' successors. No
> exceptions, no deferral. Satisfied-state signal: the instruction file's body contains zero
> multi-sentence incident narratives anywhere, `§V` is present as the true final section, its body is
> a compliant pipe table (not prose), and any row older than the active window is replaced by exactly
> one archive-pointer row rather than being deleted without a trace.

> [!IMPORTANT]
> `instruction-document-attention-standard.md` governs *where within one file* content sits so an
> agent reading that single file doesn't bypass it. This standard governs a third, distinct axis:
> *how a single file's own accumulated history* is compacted and distilled over its lifetime (§ 4–§ 6).
> A different axis again — *how much of which files* enter a dispatched sub-agent's context at a given
> moment — is governed by `dispatch-context-scoping-standard.md` (SID-006) §6–§7, not this file; see the
> stub at this file's own § 2–§ 3 below. Apply whichever axes are relevant: a perfectly positioned rule
> inside a file a sub-agent should never have been given in full is still a context-engineering
> failure, just not the one the attention standard catches — and a well-scoped dispatch of a file whose
> own changelog has grown unbounded is still paying an avoidable cost this standard's § 4–§ 6 exist to
> prevent.

______________________________________________________________________

## § 0 — Document Index

| Section                                          | What it covers                                                                  | Read when                                                         |
| ------------------------------------------------ | ------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| **§ 1 — Why Document Lifetime Governs Fidelity** | The context-rot rationale applied to a file's own accumulated history over time | Before designing a long-lived instruction file's changelog system |
| **§ 2 — Context Package Classes** *(moved)*      | Stub — content relocated to `dispatch-context-scoping-standard.md` §6           | Classifying content for a dispatched sub-agent                    |
| **§ 3 — The Scoped-Dispatch Pattern** *(moved)*  | Stub — content relocated to `dispatch-context-scoping-standard.md` §7           | Assembling or auditing an orchestrator → worker dispatch          |
| **§ 4 — The Three-State Distillation Workflow**  | Raw capture → rule folding → changelog compression, with triggers               | Whenever an incident, amendment, or finding needs to be recorded  |
| **§ 5 — File Layout and Naming Rules**           | Where changelog, provenance, and archive files live and how they're named       | Setting up or restructuring a document's changelog system         |
| **§ 6 — Archive Triggers and Loading Policy**    | When to freeze a changelog to archive, and the explicit non-load rule           | Maintaining a file over multiple amendment cycles                 |
| **§C — Compliance Checklist**                    | Machine-walkable checks for this standard's document-lifetime axis              | After restructuring a changelog system                            |
| **§P — Prohibited Patterns**                     | Compaction patterns that are never permitted                                    | Before any changelog edit                                         |
| **§R — Remediation Map**                         | Check-ID → symptom → fix                                                        | When a §C check fails                                             |
| **§F — Code of Conduct**                         | Prescriptive sequence for retrofitting an existing changelog system             | Starting a restructure                                            |
| **§E — Examples**                                | Before-and-after using the audit-playbook case this standard was distilled from | When §C or §P examples are needed                                 |
| **§Z — Closing Gate Digest**                     | Verbatim restatement of this standard's one remaining Critical-Gate cluster     | Final check before treating this standard as current              |
| **§V — Changelog**                               | Version history                                                                 | Tracking changes                                                  |

______________________________________________________________________

## § 1 — Why Document Lifetime Governs Fidelity

`instruction-document-attention-standard.md` § 1 establishes the core mechanism: an LLM's attention
budget is finite, and content competes for it — position in a single document is one axis that
determines who wins that competition. This standard's own axis produces the same failure mode (a rule
that is textually present but not behaviorally present) through a different mechanism:

**Document lifetime.** A living instruction file that folds every resolved incident's full
narrative into its own body doesn't stay the same size — it accumulates. Every amendment pass makes
the *next* read of that file more expensive and more rot-prone, including for the ordinary case where
no incident history is relevant at all. This is context rot applied to a document's own history
rather than to a single session: the fix is the same principle Anthropic's engineering guidance
applies to long-horizon agent sessions — periodic **compaction** — distill what's load-bearing,
discard or archive the rest, keep working memory tight. A rule justified by an incident needs to
survive; the story of how the incident happened does not need to survive in the hot path.

**The shared principle underneath this axis and the dispatch-scoping axis
(`dispatch-context-scoping-standard.md` §6–§7):** *the smallest sufficient context wins.* Neither axis
is solved by better writing within the content that's included — both are solved by not including
content that isn't needed for the task or read at hand. This is why this file's remaining
Critical-Gate cluster above is phrased as **default-exclude**, not default-include-with-review: the
burden of proof is on including something, not on excluding it.

______________________________________________________________________

## § 2 — Context Package Classes *(moved)*

This section's content — the four-tier classification of dispatch content (Task-Scoped,
Shared-Minimal, Orchestrator-Resident, Excluded-by-default) — moved to
`dispatch-context-scoping-standard.md` (SID-006) §6, per the 2026-09-09 dispatch-scoping-and-compaction
split. See that file for the current, authoritative text; nothing in this section survives here.

______________________________________________________________________

## § 3 — The Scoped-Dispatch Pattern *(moved)*

This section's content — dispatch-prompt requirements and the Context Manifest (formerly §3.1) —
moved to `dispatch-context-scoping-standard.md` (SID-006) §7, per the same split. See that file for the
current, authoritative text.

______________________________________________________________________

## § 4 — The Three-State Distillation Workflow

Every finding, incident, or amendment moves through three states in order. No state is optional, and
no state substitutes for another — a finding that skips straight to changelog compression without a
rule fold has been lost, not distilled.

**State 1 — Raw capture.** Written the day of the incident, in full detail, to `provenance/` (§ 5).
This is evidence, not working memory — write everything relevant (what was observed, which command
surfaced it, why it was ambiguous), and do not compress this copy later. If a rule is ever disputed,
this is the ground truth that gets re-read; compressing it destroys the thing that made it useful as
a ground truth.

**State 2 — Rule folding.** Extract only the decision content — the actual disambiguating test,
exemption, or boundary — and write it directly into the governing section of the live instruction
file. This is the only state whose output belongs in the hot path. If a finding does not produce a
rule that changes future agent behavior (e.g. it was agent error, not an instruction gap), it stops
here with no folded rule — that outcome is itself worth one line in the changelog (§ 4, State 3)
distinguishing "instruction gap, folded" from "agent error, no change," so future readers don't
re-investigate a closed non-issue.

**State 3 — Changelog compression.** Once folded, the *active* changelog entry shrinks to one line: a
date, the stable finding ID, a one-sentence description, and two pointers — to the rule (`file#anchor`)
and to the full story (`provenance/<filename>`). The paragraph-form narrative that may have existed
in an intermediate draft does not persist in the active changelog; its only permanent home is the
provenance file from State 1.

```markdown
2026-09-03 | M3 | Bucket 14 step 1 — BRE vs ERE `+` literal bug in import-alias grep.
            Rule: PLAYBOOK.md#bucket-14-step-1 · Story: provenance/2026-09-03--M3--bre-import-alias.md
```

**Trigger for running this workflow:** any finding that would otherwise be appended as prose to a
live instruction file — i.e., every amendment. There is no size or severity threshold below which
State 2/3 can be skipped in favor of leaving prose in place; the workflow is the same whether the
finding is a one-line typo fix or a ten-finding amendment pass. What varies is only how much State 1
detail is warranted, never whether States 2–3 run.

______________________________________________________________________

## § 5 — File Layout and Naming Rules

```
<project>/
  PLAYBOOK.md              ← hot path: gate rules + domain sections + Closing Gate Digest +
                              compact §V table (recent rows + one archive-pointer row).
                              Self-sufficient for a normal execution pass. No incident prose.
  CHANGELOG.md              ← active, compressed entries only (§ 4 State 3). Cold path.
  changelog-archive/
    2026-Q1.md
    2026-Q2.md
    2026-Q3.md
  provenance/
    2026-09-03--M3--bre-import-alias.md         ← State 1 raw capture, one file per finding
    2026-09-03--N4--registry-fallback-example.md
```

**Naming rule for `provenance/` and `changelog-archive/` entries:**
`YYYY-MM-DD--<stable-id>--<slug>.md`

- ISO date prefix gives chronological sort and greppable date-range filtering for free.
- `<stable-id>` is the same short anchor used in the changelog table (`M3`, `N4`, `Gap1`) — keep it
  stable across any future renumbering of the sections it touches, so a citation in `PLAYBOOK.md`
  never dangles even if bucket numbers change later.
- `<slug>` is kebab-case, five words or fewer, human-readable — enough to identify the file from a
  directory listing without opening it.
- One incident is one file. Do not batch multiple findings into a single provenance file even if
  they were resolved in the same amendment pass — batching defeats the point of addressable,
  independently-citable evidence.

**Frontmatter on each provenance file** (enables programmatic filtering without re-reading prose):

```yaml
---
finding_id: M3
date: 2026-09-03
classification: reference-detail   # or critical-gate, per instruction-document-attention-standard.md § 2
buckets_touched: [14]
status: distilled                  # distilled | pending-fold | agent-error-no-change
rule_location: PLAYBOOK.md#bucket-14-step-1
---
```

______________________________________________________________________

## § 6 — Archive Triggers and Loading Policy

**Archive trigger — calendar-based is the default.** Freeze the active `CHANGELOG.md` to
`changelog-archive/<year>-<quarter>.md` on a fixed calendar cadence (quarterly) rather than a size
threshold. Amendment-pass sizes vary too much (a two-line digest fix versus a ten-finding pass) for a
line-count trigger to be a reliable signal; a calendar trigger requires no judgment call and cannot
be gamed by deferring a large pass to stay under a threshold. A project may add a size-based
secondary trigger (e.g. "archive early if the active file exceeds 500 lines") without removing the
calendar default.

**Loading policy — must be stated explicitly in the instruction file's own GATE, not left implicit.**

```markdown
PLAYBOOK.md is self-sufficient for a normal execution pass. Do NOT load CHANGELOG.md,
changelog-archive/, or provenance/ during execution. Load them only when:
 (a) explicitly asked to explain why a rule exists, or
 (b) performing a meta-review of the file's own amendment history.
```

This sentence is load-bearing, not decorative: without an explicit non-load instruction, a
sufficiently thorough agent will read the changelog anyway "to be careful," reintroducing the exact
context cost the compaction workflow exists to avoid. Absence of this instruction is itself a §C
failure (C-CD05), not a neutral omission.

**In-file citation form.** Wherever a rule exists because of a folded incident, the rule carries a
short pointer, never a restated narrative:

```markdown
Bucket 14 step 1: use `.\+` (BRE), not `.+` — see CHANGELOG M3.
```

An agent that wants the full story fetches it deliberately (§ 6 loading policy exception (a) or (b)); an
agent doing a normal pass never pays for it.

**The `§V` heading itself is not optional, and its body may never become bare prose, even when its
content is substantially externalized.** `instruction-document-attention-standard.md` § 4 step 06 and
C-AT11 require every in-scope file to retain a `§V — Changelog` section as its true final section —
deleting the heading on the theory that "the changelog lives in `CHANGELOG.md` now" is a silent
removal, not a compliant extraction. Separately, `markdown.md` §13 and C-CL03 require `§V`'s body to be
an actual pipe table (Version, Date, Changes) — this is the authoritative source for that
requirement, and this standard does not override it. The externalization this standard calls for
moves *old* rows out of the table; it never removes the table or the section. The correct compacted
in-file `§V` keeps its most recent rows and replaces everything older with one archive-pointer row:

```markdown
## §V — Changelog
| Version | Date | Changes |
| --- | --- | --- |
| 2.3 | 2026-09-01 | <most recent entry, in full> |
| — | — | Earlier versions archived — see `changelog-archive/` for full history and `provenance/` for incident detail. |
```

**The active-row window is fixed at exactly one content row, not a per-file judgment call.** Keep
only the single most recent version's entry inline, immediately followed by the archive-pointer
row — never a second or third content row "for context." The moment a new version lands, the
previously-kept row moves out: to `CHANGELOG.md` for the active, compressed log, and later to
`changelog-archive/` once its quarter closes. A fixed count of one is both simpler to author
correctly and, unlike a size-based "keep enough for useful context" guideline, mechanically
checkable by a §C audit (C-CD17, below).

**A distinct pointer wording is required when nothing has reached `changelog-archive/` yet.** The
canonical sentence above ("Earlier versions archived — see `changelog-archive/`...") asserts that
`changelog-archive/` actually holds the referenced history. Writing that sentence while
`changelog-archive/` is still empty — because the current quarter hasn't closed and everything
extracted so far lives only in the active `CHANGELOG.md` — is a factually false pointer, not a
compliant shortcut: a reader who follows it finds nothing. Use this second canonical form instead,
and switch to the first form only once a quarter-close actually populates `changelog-archive/`:

```markdown
## §V — Changelog
| Version | Date | Changes |
| --- | --- | --- |
| 2.3 | 2026-09-01 | <most recent entry, in full> |
| — | — | Earlier versions extracted — see `CHANGELOG.md` for the active, compressed log and `provenance/` for incident detail. No quarter has closed yet, so nothing has moved to `changelog-archive/`. |
```

A file's pointer row always names the destination that actually holds the content, never both, and
never a destination that is still empty — once the calendar trigger fires and at least one quarter's
entries move to `changelog-archive/`, switch the pointer row back to the first (archived) form.

**Row order and row count are both fixed, not a per-file style choice.** Both examples above list
exactly one content row — the single most recent version only — followed by the archive-pointer row
as the table's final row; that shape is the rule, not an artifact of the example's wording. Do not
reorder to oldest-first-with-the-pointer-first, and do not keep a second or later version's row
inline "for context" or on the theory that either matches a file's pre-existing convention — no
per-file exception exists for row order or row count. Any version other than the single most recent
one belongs in `CHANGELOG.md` and `changelog-archive/`, never inline in the source file's own `§V`.

> [!NOTE]
> This governs **source** files. `markdown.md` §13 confirms this workspace already has exactly this
> mechanism in production: the `git ai-setup-skills` deploy filter strips everything from `## §V — Changelog` to end-of-file when producing deployed-runtime artifacts. That strip is the sanctioned
> deployed-artifact case, not a violation of the rule above — see
> `docs/playbooks/instruction-standards-bootstrap.md` §4 for the exact conditions. It does not
> change what the source file must contain.

______________________________________________________________________

## §C — Compliance Checklist

> [!NOTE]
> This is the standard's generic, reusable self-compliance checklist, scoped to the document-lifetime
> axis only — dispatch-scoping checks moved to `dispatch-context-scoping-standard.md` §C (C-BS16–20). An
> applied, instance-specific clearance checklist for one particular project's changelog system (e.g.
> `audit-playbook-context-clearance-checklist.md`) is a separate companion document, per the same
> convention `instruction-document-attention-standard.md` §C uses — do not fold it in here.

### Distillation workflow

| Check-ID | Applies-when                                                  | Check                                                                                          | Correct state                                                            |
| -------- | ------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| C-CD01   | Any finding or incident is recorded                           | Confirm a State 1 raw-capture file exists in `provenance/` before any rule was folded          | File exists, dated at or before the fold                                 |
| C-CD02   | A rule exists in the live instruction file citing an incident | Confirm the file body contains only the distilled rule + citation, not the narrative           | Narrative absent from hot path; citation points to `provenance/`         |
| C-CD03   | Active `CHANGELOG.md` has an entry                            | Confirm the entry is one line: date, ID, one-sentence description, rule pointer, story pointer | Matches the compressed format (§ 4 State 3); no paragraph-length entries |
| C-CD04   | A finding produced no rule change                             | Confirm the changelog records it as `agent-error-no-change`, not silently dropped              | Recorded, so future readers don't re-investigate a closed non-issue      |

### Loading policy

| Check-ID | Applies-when                                                        | Check                                                                 | Correct state                                                                 |
| -------- | ------------------------------------------------------------------- | --------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| C-CD05   | Instruction file has any `CHANGELOG.md` or `provenance/` companions | Confirm the GATE contains an explicit non-load instruction (§ 6)      | Present, with the two stated exceptions, (a) and (b)                          |
| C-CD06   | Active changelog exists                                             | Confirm an archive trigger (calendar or size) is defined and followed | Trigger defined; active file's last-archive date is within one cadence period |

### File layout and naming

| Check-ID | Applies-when | Check | Correct state |
| --- | --- | --- | --- |
| C-CD07 | Any `provenance/` or `changelog-archive/` file exists | Confirm filename matches `YYYY-MM-DD--<stable-id>--<slug>.md` | Matches; stable-id matches the changelog table's own ID for that finding |
| C-CD08 | Any `provenance/` file exists | Confirm frontmatter includes `finding_id`, `date`, `classification`, `status`, `rule_location` | All five fields present |
| C-CD09 | A finding's governing section was later renumbered | Confirm the `stable-id` used in citations was not changed to match | Stable-id unchanged; only `rule_location` updates |
| C-CD10 | Changelog content externalized per § 5–§ 6 | Confirm `§V — Changelog` stays the true final section as a pipe table (`markdown.md` C-CL03) with one archive-pointer row | `§V` present per `instruction-document-attention-standard.md` C-AT11 and C-AT18; not deleted or bare prose |
| C-CD15 | `§V`'s pointer row references `changelog-archive/` | Confirm `changelog-archive/` holds an entry for this file before claiming content is "archived" there | Says "archived — see `changelog-archive/`" only when populated; else uses the "extracted — see `CHANGELOG.md`..." wording (§ 6) |
| C-CD16 | `§V` has been compacted (archive-pointer row present) | Confirm kept rows are newest-first and the archive-pointer row is the table's last row | Newest-first order, pointer row last — prior file ordering conventions are not an exception (§ 6) |
| C-CD17 | `§V` has any archive-pointer row present | Count the content rows preceding the archive-pointer row | Exactly one (the single most recent version); keeping a second or older version inline is a violation (§ 6) |

### Self-referential (applied to this standard's own file)

> [!NOTE]
> Mirrors `instruction-document-attention-standard.md`'s C-AT14–17 self-check convention — a
> standard that requires other files to practice a discipline should be checkable against the same
> discipline itself.

| Check-ID | Applies-when | Check | Correct state |
| --- | --- | --- | --- |
| C-CD11 | Always, on any edit to this file | Confirm Critical-Gate clusters remain the first content after frontmatter, before `§ 0` | Present in opening position, unchanged in relative order |
| C-CD12 | Always, on any edit to this file | Confirm `§Z` entries are a verbatim match to the opening Critical-Gate blocks | Character-identical; a wording edit to one without the other fails this check |
| C-CD13 | Always, on any edit to this file | Confirm `§ 0`'s index accurately lists every current section, with no stale or missing rows | Index matches the actual heading list |
| C-CD14 | Always, on any edit to this file | Confirm this file's `§V` is the full table unless externalized per its own § 5–§ 6 | Full table while short; if externalized, follows C-CD10 on itself |

______________________________________________________________________

## §P — Prohibited Patterns

| Pattern | Reason | Correct alternative |
| --- | --- | --- |
| Appending an incident's full narrative directly to the live instruction file's body | Hot path grows every amendment cycle even though most reads need none of the history | Run the three-state distillation workflow (§ 4): rule stays, story moves to `provenance/` |
| A changelog entry longer than a few lines living in the *active* `CHANGELOG.md` | Active file is read more often than archived history; long entries defeat compression | Compress to the one-line format (§ 4 State 3); full detail lives only in `provenance/` |
| Extracting incident detail with no non-load instruction in the file's own GATE | Careful agents read the changelog anyway "to be safe," reintroducing hot-path cost | State the explicit non-load policy and its two exceptions (§ 6) |
| Batching several findings into one provenance file | Removes independent addressability; a citation cannot point at one incident | One incident, one file, per the § 5 naming rule |
| A size- or severity-based archive trigger with no fixed cadence | Judgment calls get inconsistently applied and can be gamed by deferring passes | Default to a calendar-based trigger (§ 6); size may be secondary |
| Deleting the `§V — Changelog` heading entirely once its content is externalized | Violates `instruction-document-attention-standard.md` C-AT11 (silent removal) | Keep `§V` as the true final section with recent rows and one archive-pointer row (§ 6) |
| Collapsing `§V`'s body to a bare pointer sentence with no table | Violates `markdown.md` C-CL03, which requires a real pipe table | Keep a compliant table; only row count shrinks, never the table itself (§ 6) |
| Letting `§V`'s active table grow unboundedly instead of rolling old rows out | Reintroduces the hot-path cost extraction was meant to remove | Cap the active window; replace older rows with one archive-pointer row (§ 6) |
| Pointer row says "archived — see `changelog-archive/`" while `changelog-archive/` is empty | Sends readers to an empty destination — a false pointer is worse than none | Use "extracted — see `CHANGELOG.md`... no quarter has closed yet" (§ 6) until archived |
| Reordering `§V`'s kept rows oldest-first or putting the archive-pointer row first | Row order is fixed (§ 6); a non-final pointer row breaks chronological reading | Keep rows newest-first; archive-pointer row is always last (§ 6) |
| Keeping a second or older version's row inline "for context" before the pointer row | Row count is fixed at one content row (§ 6) so it stays mechanically checkable | Move all but the newest version to `CHANGELOG.md` and `changelog-archive/` (§ 6) |

______________________________________________________________________

## §R — Remediation Map

| Check-ID | Symptom | Fix | Fix-owner |
| --- | --- | --- | --- |
| C-CD01 | Rule folded with no corresponding provenance file | Backfill a State 1 file from records, dated to the incident or flagged reconstructed | document-author |
| C-CD02 | Live file contains multi-sentence incident narrative | Move narrative to `provenance/`; replace in-place with a one-line rule + citation | document-author |
| C-CD03 | Changelog entry is paragraph-length | Compress to the one-line format; move retained detail to `provenance/` | document-author |
| C-CD04 | A closed non-issue has no changelog trace | Add an `agent-error-no-change` line so it isn't re-investigated | document-author |
| C-CD05 | GATE has no non-load instruction | Add the § 6 non-load block, with both stated exceptions | document-author |
| C-CD06 | No archive trigger defined, or active file exceeds one cadence period unarchived | Define a calendar trigger; archive the overdue period now | document-author |
| C-CD07 | Provenance or archive filename doesn't match the naming rule | Rename to `YYYY-MM-DD--<stable-id>--<slug>.md` | document-author |
| C-CD08 | Missing frontmatter field on a provenance file | Add the missing field(s) | document-author |
| C-CD09 | Stable-id changed to track a renumbered section | Revert the id; update only `rule_location` | document-author |
| C-CD10 | `§V` heading deleted, or re-expanded with full changelog content after externalization | Restore `§V` as final pipe table keeping newest row + one archive-pointer row (§ 6) | document-author |
| C-CD15 | Pointer row claims content is "archived" when `changelog-archive/` is empty | Rewrite pointer row to "extracted — see `CHANGELOG.md`..." (§ 6) until archived | document-author |
| C-CD16 | `§V`'s kept rows are oldest-first, or the archive-pointer row is not last | Reorder newest-first with archive-pointer row last (§ 6) | document-author |
| C-CD17 | `§V` has two or more content rows before the archive-pointer row | Move all but the newest version to `CHANGELOG.md` and `provenance/` (§ 6) | document-author |
| C-CD11 | Critical-Gate cluster moved out of opening position or added mid-document | Move it back to opening position, immediately after frontmatter | standard-author |
| C-CD12 | `§Z` wording diverges from the opening block | Make `§Z` a verbatim copy of the opening block's current wording | standard-author |
| C-CD13 | `§ 0` index is stale (missing or extra rows vs. actual headings) | Regenerate the index from the current heading list | standard-author |
| C-CD14 | This file's `§V` was externalized without applying C-CD10 and § 6 to itself | Apply § 5–§ 6 to this file's changelog, including the stub-and-pointer rule | standard-author |

______________________________________________________________________

## §F — Code of Conduct

Prescriptive sequence for retrofitting an existing instruction file's changelog system against this
standard. (For retrofitting a dispatch pattern instead, see `dispatch-context-scoping-standard.md` §F.)

1. **Inventory the instruction file's existing changelog and amendment history.** List every entry,
   noting which are already rule-only and which still carry incident narrative.

2. **Run the three-state distillation workflow (§ 4) backward over narrative entries**: for each,
   confirm or create the State 1 provenance file, confirm the State 2 rule is present in the
   governing section, and rewrite the changelog entry to the State 3 compressed format.

3. **Split the changelog into active + archive per § 5**, applying the naming rule to every
   provenance or archive file created in step 2. **Do not delete `§V — Changelog` from the source
   file** — replace its content with the one-line pointer stub (§ 6) so the heading remains the
   file's true final section per `instruction-document-attention-standard.md` § 4 and C-AT11.

4. **Add the § 6 non-load policy** to the instruction file's GATE if not already present.

5. **Rewrite in-file citations** wherever a rule references an incident, to the pointer form (§ 6),
   removing any restated story from the hot path.

6. **Run §C in full.** Every check must pass before the retrofitted changelog system replaces the
   original.

7. **Run the companion `instruction-document-attention-standard.md` §C as well** on the same
   instruction file — this standard governs document lifetime; the attention standard still governs
   position within the file.

8. **Record the change in `§V — Changelog`**, per `markdown.md` §13, including which incidents were
   distilled and to where.

______________________________________________________________________

## §E — Examples

### E.1 — Changelog compaction, drawn from a real amendment pattern

**Before**, live in `PLAYBOOK.md`'s own changelog section:

> "Post-fix verification catch (dispatcher-side, same day): two defects in this day's own
> amendments, both found by re-running the amended playbook against a freshly fixed file — the
> Bucket 14 import-alias alternative was written `.+` (ERE) inside an otherwise-BRE pattern presented
> as plain `grep`, where `+` is a literal and the alternative silently matched nothing; corrected to
> `.\+` with an explicit BRE note and an observed-miss war story. [...]"

This is State-1-quality detail sitting directly in the hot path — every future read of `PLAYBOOK.md`
pays for it, whether or not that read has any reason to care about this specific historical bug.

**After:**

`provenance/2026-09-03--M3--bre-import-alias.md` (State 1, full detail, unchanged from above, moved
verbatim into its own file with frontmatter added).

`PLAYBOOK.md`, Bucket 14 step 1 (State 2, the folded rule, already in the governing section):

```markdown
Use `.\+` (BRE), not `.+` — see CHANGELOG M3.
```

`CHANGELOG.md` (State 3, compressed):

```markdown
2026-09-03 | M3 | Bucket 14 import-alias grep — BRE `.+` literal bug, corrected to `.\+`.
            Rule: PLAYBOOK.md#bucket-14-step-1 · Story: provenance/2026-09-03--M3--bre-import-alias.md
```

**Violation in the "before" version:** fails C-CD02 (narrative in hot path) and C-CD03 (changelog
entry far exceeds the one-line compressed format).

### E.2 — Missing non-load policy

**Before:** `PLAYBOOK.md`'s GATE lists its rules but never states whether `CHANGELOG.md` or
`provenance/` should be read during a normal pass. An unusually thorough agent, wanting to "be
careful," opens the full changelog before starting, reintroducing the exact cost the split was meant
to avoid.

**After:** GATE gains the § 6 block verbatim, stating the file is self-sufficient and naming the two
narrow exceptions under which the changelog and provenance are loaded.

**Violation in the "before" version:** fails C-CD05.

### E.3 — §V heading survives externalization, and stays a real table

**Before (over-correction — fails both standards):** In the course of splitting `PLAYBOOK.md`'s
changelog out to `CHANGELOG.md`, the `## §V — Changelog` heading is deleted from `PLAYBOOK.md`
entirely, on the reasoning that "the content moved, so the section is gone."

**Also before (a second over-correction, discovered against the real `markdown.md` §13):** `§V` is
kept, but its body is collapsed to a bare pointer sentence with no table at all — this satisfies the
instinct to keep the hot path small, but fails `markdown.md` C-CL03, which requires `§V`'s body to
remain an actual pipe table regardless of how much content is externalized.

**Also before (an under-correction):** `§V` is kept as a table, but the full compressed changelog
table (every State-3 entry, going back to v1.0) is copied into it rather than into `CHANGELOG.md`, so
the in-file section still grows every amendment cycle.

**Also before (a fourth, subtler under-correction):** `§V` is kept as a table with only the two most
recent versions inline, followed by a correctly-worded archive-pointer row — this looks compliant at
a glance (order is right, the pointer is honest) but keeps two content rows instead of one.

**After (correct — satisfies all four constraints):**

```markdown
## §V — Changelog
| Version | Date | Changes |
| --- | --- | --- |
| 2.3 | 2026-09-01 | <most recent entry, in full> |
| — | — | Earlier versions archived — see `changelog-archive/` for full history and `provenance/` for incident detail. |
```

**Violations:** the first "before" fails `instruction-document-attention-standard.md` C-AT11 and this
standard's C-CD10 (silent removal). The second "before" fails `markdown.md` C-CL03 (no table) even
though it correctly kept the heading. The third "before" fails C-CD10 by a different route (the
heading and table both survived, but the content they exist to shrink is still physically present)
and undermines C-CD05 and § 6's non-load policy, since the very content that policy tells agents not to
load by default is sitting directly in the hot-path file it's supposed to be absent from. The fourth
"before" fails C-CD17 — row count is fixed at exactly one, not a size a reader might find merely
reasonable.

______________________________________________________________________

## §Z — Closing Gate Digest

> **CRITICAL-GATE — Hot-path purity through compaction.** Before adding any incident narrative, war
> story, or amendment story to a live instruction file, distill it to its rule form (§ 4) and place
> only the rule — with a one-line citation, never the story — in the file's governing section. The
> narrative itself is written to `provenance/` and never to the instruction file's own body. This
> does **not** authorize deleting the `§V — Changelog` heading, or collapsing it to bare prose:
> `instruction-document-attention-standard.md` § 4 and C-AT11 require `§V` to remain the file's true
> final section, and `markdown.md` §13 and C-CL03 require its body to stay a real pipe table — compaction
> keeps recent-active rows in that table and replaces only older rows with a single archive-pointer
> row (§ 6, below); it never removes the table itself or the narrative-bearing rows' successors. No
> exceptions, no deferral. Satisfied-state signal: the instruction file's body contains zero
> multi-sentence incident narratives anywhere, `§V` is present as the true final section, its body is
> a compliant pipe table (not prose), and any row older than the active window is replaced by exactly
> one archive-pointer row rather than being deleted without a trace.

______________________________________________________________________

## §V — Changelog

| Version | Date | Changes |
| --- | --- | --- |
| 0.0 | 2026-09-14 | Migrated and adapted for LAIATH: resolved layout paths, expanded `load_conditions` changelog globs to `docs/standards/` + `docs/lang/`, fixed companion citations, and created the `changelog-archive/` layout. |
