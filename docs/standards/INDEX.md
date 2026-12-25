---
standard_id: SID-000
name: index
description: "Master index of standards and fragments in docs/standards/."
load_conditions: "Applies to `docs/standards/**/*.md`."
---

# Standards Index

> **CRITICAL-GATE — Index update obligation.** Whenever a standard or fragment file in
> `docs/standards/` is created, renamed, merged, or retired, update this
> file's table in the same commit — an index update deferred to a follow-up commit is
> functionally identical to never updating it, since no other mechanism re-checks this file's
> currency. Satisfied-state signal: every standard or fragment `.md` file physically present in
> `docs/standards/` (not `CHANGELOG.md` and not `changelog-archive/`, which are logs, not standards) has exactly one row in either the True Standards or
> Retired or Superseded table below, with Standard-ID, Version, and Status matching that file's own
> frontmatter — a row for a file absent from the directory, or a present file with no row,
> both fail this signal.

______________________________________________________________________

## True Standards (YAML frontmatter)

These files carry YAML frontmatter and define
authoritative rules for a scope of files or behaviors.

| File | Standard-ID | Version | Status | Role / Scope summary |
| --- | --- | --- | --- | --- |
| `dispatch-block-standard.md` | — | 0.0 | Active | Fragment with no `standard_id` in its frontmatter. Rules for subagent dispatch blocks embedded in parent skill templates (syntax and verification protocol only); see `task-decomposition-standard.md` (SID-007) for phase decomposition |
| `task-decomposition-standard.md` | SID-007 | 0.0 | Draft | Governs task complexity evaluation, phase splitting (citing AGENTS.md's Tiered model routing and Subagent Category list), and series-vs-parallel phase scheduling; JSON output contract lives at SID-006 §8 |
| `INDEX.md` *(this file)* | SID-000 | 0.2 | Active | Master index of all standards and fragments; must be updated on any addition or change |
| `instruction-document-attention-standard.md` | SID-004 | 0.0 | Draft | Governs section placement within an instruction file — Critical-Gate, Structural, and Reference-Detail classes, Anchor-Gate pattern, section ordering, and extraction rules |
| `context-scoping-and-compaction-standard.md` | SID-005 | 0.0 | Draft | Governs how a live instruction file's changelog is compacted and distilled over time — Three-State Distillation Workflow, archive triggers, and loading policy |
| `dispatch-context-scoping-standard.md` | SID-006 | 0.0 | Draft | Governs sub-agent dispatch construction — Context Package Classes, Scoped-Dispatch Pattern, Context Manifest, JSON-only output contract, and dispatched audit mandate (bootstrap playbook owns §3.3) |
| `standard-spec.md` | SID-META | 0.0 | Active | **Meta-standard.** Governs all standards including itself — four-field YAML frontmatter (`standard_id`/`name`/`description`/`load_conditions`), required sections, index obligation, compliance checklist |
| `playbook-spec.md` | SID-008 | 0.0 | Active | Meta-standard governing authorship and required shape of a Playbook (procedural execution aid with no independent normative content or compliance apparatus; registered in `docs/playbooks/INDEX.md`) |
| `hook-script-programming-standard.md` | SID-009 | 0.1 | Active | Governs the official-product-level JSON input/output schema, exit-code semantics, and output-routing contract for Claude Code hook scripts, plus the LAIATH hook message contract (`§8`, M1-M7, `C-HK16`..`C-HK23`), with Hard/Soft enforcement tags on `§C` and `§P` |
| `context-injection-size-standard.md` | SID-010 | 1.1 | Active | Governs hard platform truncation cliffs, soft attention budgets, and mechanical regression checks (`C-CI01`..`C-CI10`, `context_size_guard.py`) across hooks, `CLAUDE.md`, rules, skills, agents, and docs |

______________________________________________________________________

## Fragment Injectors (FRAGMENT-HEADER) [RETIRED]

All fragment injectors have been retired and consolidated into appendices.

______________________________________________________________________

## No-Header Files (pending retrofit)

All no-header files have been retrofitted and migrated to the True Standards table.

______________________________________________________________________

## Retired / Superseded

No LAIATH-local retirements have occurred yet as of 2026-09-14 (this corpus's LAIATH version
lineage starts fresh at 0.0 this date).

| File | Retired in session | Notes |
| ---- | ------------------- | ----- |

______________________________________________________________________

## §Z — Closing Gate Digest

> **CRITICAL-GATE — Index update obligation.** Whenever a standard or fragment file in
> `docs/standards/` is created, renamed, merged, or retired, update this
> file's table in the same commit — an index update deferred to a follow-up commit is
> functionally identical to never updating it, since no other mechanism re-checks this file's
> currency. Satisfied-state signal: every standard or fragment `.md` file physically present in
> `docs/standards/` (not `CHANGELOG.md` and not `changelog-archive/`, which are logs, not standards) has exactly one row in either the True Standards or
> Retired or Superseded table below, with Standard-ID, Version, and Status matching that file's own
> frontmatter — a row for a file absent from the directory, or a present file with no row,
> both fail this signal.

______________________________________________________________________

## §V — Changelog

| Version | Date | Changes |
| --- | --- | --- |
| 0.2 | 2026-11-25 | Bumped `SID-009` to `0.1` (new `§8` Hook Message Contract, `C-HK16`..`C-HK23`) and `SID-010` to `1.1` (`C-CI01`/`C-CI03` cite `SID-009` `§8` for message budgets; `E.2` no longer duplicates a sentence across fields). |
| 0.1 | 2026-11-14 | Registered `context-injection-size-standard.md` (`SID-010`, Version `1.0`, `Active`) and compacted table cell widths below 500 chars/line. |
| 0.0 | 2026-09-14 | Migrated for LAIATH: removed 9 orphaned companion rows, kept `dispatch-block-standard.md`, reset versions to `0.0`. |
