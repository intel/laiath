---
standard_id: SID-010
name: context-injection-size-standard
description: >
  Governs hard platform truncation cliffs, soft attention-hygiene budgets, and mechanical
  regression gates across every context-injection channel in the LAIATH harness (hooks, workflow
  slices, CLAUDE.md, modular rules, skills, commands, subagents, and reference documents).
load_conditions: >-
  Read when authoring, modifying, or reviewing `.claude/hooks/**/*.py`, `.claude/settings.json`,
  `.laiath/context-types.json`, `CLAUDE.md`, `AGENTS.md`, `.laiath/workflow.md`,
  `.claude/rules/**/*.md`, `.claude/agents/**/*.md`, `.claude/commands/**/*.md`, `skills/**/*.md`,
  or `docs/**/*.md`. Companion to `hook-script-programming-standard.md` (SID-009),
  `instruction-document-attention-standard.md` (SID-004), and
  `dispatch-context-scoping-standard.md` (SID-006).
---

# Context Injection Size Standard

> **CRITICAL-GATE — Hard platform cliffs and mechanical size budgets.** Before adding or modifying
> any hook script, skill, command, subagent definition, rule fragment, or reference document, run
> `python3 .laiath/scripts/context_size_guard.py` and verify every channel stays below its
> enforced hard ceiling: <= 8,500 chars per hook output, <= 7,500 chars per workflow task-type
> slice, <= 4,000 chars per PostToolUse additionalContext, <= 1,024 chars per skill description
> (+ when_to_use), <= 200 chars per command description, <= 600 chars per subagent description,
> < 500 chars per line on non-exempt instruction files, < 200 lines on root CLAUDE.md, <= 32,000
> chars per rule fragment, <= 18,000 chars and < 500 lines per skill/command entry file, and
> <= 90,000 bytes per reference doc. Satisfied-state signal:
> `python3 .laiath/scripts/context_size_guard.py` exits 0 with zero violations across checks
> C-CI01 through C-CI10.

> [!IMPORTANT]
> `hook-script-programming-standard.md` (SID-009) describes the official Claude Code hook JSON
> schema, exit codes, and output routing. This standard defines the **LAIATH-specific quantitative
> size limits, decoupling rules, and automated regression checks** that prevent silent truncation,
> middle-dropping, or tool-read failure across every context channel. This file is self-sufficient
> for a normal authoring or review pass — do NOT load `CHANGELOG.md` or `docs/standards/changelog-archive/` during such a pass. Load
> them only when (a) explicitly asked to explain why a rule exists, or (b) performing a meta-review
> of this file's own amendment history.

______________________________________________________________________

## § 0 — Document Index

| Section | What it covers | Read when |
| --- | --- | --- |
| **§ 1 — Channel Taxonomy & Hard Platform Cliffs** | Runtime cliffs vs LAIATH safety margins across all context channels | Sizing any prompt, hook, skill, agent, rule, or doc |
| **§ 2 — Hook Output & Slicing Budgets** | Single-hook caps, SessionStart decoupling, workflow slices, PostToolUse JSON, path integrity | Authoring or editing `.claude/hooks/*.py` or `.laiath/context-types.json` |
| **§ 3 — Skill, Command & Subagent Metadata Budgets** | Frontmatter description caps and leaf-subagent `omitClaudeMd: true` rules | Authoring or editing skills, slash commands, or `.claude/agents/*.md` |
| **§ 4 — Always-Loaded Instruction Kernel & Modular Rules** | Root `CLAUDE.md` line budget and `.claude/rules/*.md` path-scoped fragments | Modifying `CLAUDE.md`, `AGENTS.md`, or `.claude/rules/*.md` |
| **§ 5 — Line-Length & On-Demand File Size Ceilings** | `< 500`-char line rule, skill entry caps, `<= 90,000` B doc cap, and `SID-009` exemption | Editing instruction files, skill entry points, or `docs/**/*.md` |
| **§ 6 — Mechanical Verification Gate** | CLI contract for `.laiath/scripts/context_size_guard.py` and unit-test suite | Running pre-commit checks or extending regression coverage |
| **§C — Compliance Checklist** | Machine-walkable checks `C-CI01`..`C-CI10` and self-checks `C-CIS01`..`C-CIS04` | Auditing repository compliance |
| **§P — Prohibited Patterns** | Anti-patterns that trigger truncation, silent drops, or attention rot | Before introducing new context surfaces |
| **§R — Remediation Map** | Check-ID -> symptom -> concrete fix -> fix-owner | Resolving any `context_size_guard.py` failure |
| **§F — Code of Conduct** | Prescriptive sequence for adding or modifying context-bearing artifacts | Starting any harness or documentation change |
| **§E — Examples** | Concrete before-and-after pairs for hooks, PostToolUse JSON, and modular skills | Applying § 2–§ 5 in practice |
| **§Z — Closing Gate Digest** | Verbatim restatement of the opening Critical-Gate cluster | Final check before committing changes |
| **§V — Changelog** | Version history | Tracking standard revisions |

______________________________________________________________________

## § 1 — Channel Taxonomy & Hard Platform Cliffs

Claude Code enforces hard runtime limits that silently drop, middle-truncate, or reject oversized
payloads. LAIATH enforces stricter safety margins below every cliff so runtime variance never
crosses a platform boundary:

| Channel | Runtime Hard Cliff | Failure Mode When Exceeded | LAIATH Enforced Ceiling | Check-ID |
| --- | --- | --- | --- | --- |
| Single hook output (`stdout` / `additionalContext`) | `10,000` chars per hook | Replaced by preview + saved-file notice; middle rules lost | `<= 8,500` chars (`<= 9,500` UTF-8 B); platform guard, not a message budget (`SID-009` `§8` M2) | `C-CI01` |
| Workflow task-type slice (`context_load.py`) | `10,000` chars (inside hook wrapper) | Wrapper + slice exceeds `10,000`-char hook cliff | `<= 7,500` chars; zero `"full": true` | `C-CI02` |
| `PostToolUse` model-facing warning | Exit-0 plain `stdout` or `systemMessage`-only JSON dropped | Model never sees `PostToolUse` warnings lacking `additionalContext` | `hookSpecificOutput.additionalContext` `<= 4,000` chars + `Write\|Edit\|MultiEdit` | `C-CI03` |
| Skill `description` (+ `when_to_use`) | `1,536` chars (`MAX_LISTING_DESC_CHARS`) | Truncated in skill catalog; `~15,500`-char pool budget | `<= 1,024` chars (`100%` frontmatter presence) | `C-CI05` |
| Slash-command `description` (`.claude/commands/laiath/*.md`) | Catalog pool crowding | Crowds sibling skills out of catalog listing | `<= 200` chars (`100%` frontmatter presence) | `C-CI05` |
| Instruction / standard physical line length | `500` chars (`Grep` `MAX_LINE_LENGTH`) | `Grep` truncates line tail; anchor checks miss text | `< 500` chars/line (`SID-009` exempt) | `C-CI06` |
| Root `CLAUDE.md` + `.claude/rules/**/*.md` | `40,000` chars per instruction file | Truncation warning and high every-turn attention tax | `CLAUDE.md` `< 200` lines; each rule `<= 32,000` chars | `C-CI07` |
| Subagent `description` + leaf `CLAUDE.md` inheritance | Agent-listing bloat + prompt overhead | Every leaf worker pays full orchestrator `CLAUDE.md` tax | `description <= 600` chars; 6 leaf agents `omitClaudeMd: true` | `C-CI08` |
| Skill / command entry body (`SKILL.md`, command `.md`) | High single-turn load + attention decay | Bloats worker context with unused reference prose | `<= 18,000` chars and `< 500` lines | `C-CI09` |
| Reference docs (`docs/**/*.md`, `harness-monitor`) | `25,000` tokens (`Read` tool limit) | `Read` fails without manual `offset`/`limit` paging | `<= 90,000` bytes per `.md` file | `C-CI10` |

______________________________________________________________________

## § 2 — Hook Output & Slicing Budgets

1. **Per-hook output ceiling (`C-CI01`).** Every hook script in `.claude/hooks/` MUST emit at most
   `8,500` characters (`9,500` UTF-8 bytes) per invocation on both plain `stdout` and JSON
   `hookSpecificOutput.additionalContext`, leaving a `>= 1,500`-char safety margin below the
   `10,000`-char per-hook cap. This is a platform guard only; the message length budgets (400/1300/850 B) and the 200 B `systemMessage` limit are `SID-009` `§8` M2 and M3.
2. **Single-concern `SessionStart` decoupling (`C-CI01`).** Because the `10,000`-char cap is
   applied **per individual hook command** rather than across the event total, `SessionStart` MUST
   remain split into single-concern hooks (`session-start.py` for preflight + task state,
   `inject-workflow-context.py` for task-type workflow slice, `inject-guidelines-context.py` for
   guidelines index, `option-pipeline-conduct.py` for conduct + capped lessons, and
   `inject-subtasks-ledger.py` for capped subtasks summary). Never merge unrelated `SessionStart`
   injectors back into a single monolithic script. These five are the main injectors, not the full set: `tests/core_gates/test_silent_pass.py` exempts 9 context injectors, each a declared M4 class 1 output (`SID-009` `§8`).
3. **Bounded dynamic collections (`C-CI01`).** Any hook that renders dynamic task or lesson lists
   MUST enforce an explicit item and character cap (e.g., last `<= 10` lessons plus `<= 10` open
   revisit triggers within `LESSONS_MAX = 3000` chars in `option-pipeline-conduct.py`; `<= 25`
   rendered subtasks with overflow count in `inject-subtasks-ledger.py`).
4. **Heading-sliced workflow context (`C-CI02`).** `.laiath/context-types.json` MUST NOT contain
   `"full": true` on any task type. Every configured task type (`model-enable`, `feature-enable`,
   `debug`, `doc`, `experiment`, `general`, `pr-review`, `untyped`) MUST slice `.laiath/workflow.md`
   by explicit headings via `context_load.py` and render `<= 7,500` chars.
5. **`PostToolUse` structured `additionalContext` (`C-CI03`).** On exit `0`, Claude Code drops both
   plain `stdout` and JSON `{"systemMessage": ...}` payloads lacking
   `hookSpecificOutput.additionalContext` from `PostToolUse` hooks (the `HI-05` silent-drop defect).
   Any `PostToolUse` hook intended to reach the model (such as `check-doc-tier.py`) MUST emit valid
   JSON containing `{"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": "..."}}`
   with `additionalContext <= 4,000` chars (a model-facing warning is not duplicated into `systemMessage`, `SID-009` `§8` M5), and
   `.claude/settings.json` MUST register all mutating file tools (`Write`, `Edit`, `MultiEdit`) in
   its matcher.
6. **Zero broken static paths (`C-CI04`).** Every static repository-relative path literal referenced
   in `.claude/hooks/*.py` (including `inject-subagent-context.py` fallback paths) and
   `.laiath/context-types.json` MUST resolve to an existing file or directory on disk.

______________________________________________________________________

## § 3 — Skill, Command & Subagent Metadata Budgets

1. **Mandatory frontmatter descriptions (`C-CI05`).** `100%` of `skills/**/SKILL.md` (and
   `skill.md`) files, any standalone `skills/**/*.md` entry file carrying YAML metadata (`name`,
   `description`, or `when_to_use`, excluding `references/`, `modules/`, `docs/`, `tests/`, and
   `fixtures/`), and `.claude/commands/laiath/*.md` files MUST carry YAML frontmatter with a
   non-empty single-line or folded `description`. Relying on body-paragraph fallback is prohibited.
2. **Catalog description ceilings (`C-CI05`).** Combined `description` plus `when_to_use` length
   MUST be `<= 1,024` chars per skill (`1,536`-char runtime cap) and `<= 200` chars per
   `.claude/commands/laiath/*.md` slash command so the aggregate catalog stays below the
   `~15,500`-char listing budget.
3. **Subagent description ceiling (`C-CI08`).** Every `.claude/agents/*.md` frontmatter
   `description` MUST be `<= 600` chars and state routing triggers concisely without embedding
   multi-paragraph examples in metadata.
4. **Leaf subagent `omitClaudeMd: true` (`C-CI08`).** Narrow leaf subagents that execute bounded
   mechanical or single-rubric tasks without orchestrating the full harness pipeline MUST declare
   `omitClaudeMd: true` in `.claude/agents/<name>.md` frontmatter. The seven required leaf agents are:
   `claim-reviewer`, `claim-audit-dispatcher`, `option-scout`, `option-reviewer`, `runner`, `executor`,
   and `kernel-implement`. Any essential safety rule those leaf agents need MUST live in their own
   `.claude/agents/<name>.md` prompt or `inject-subagent-context.py` slice.

______________________________________________________________________

## § 4 — Always-Loaded Instruction Kernel & Modular Rules

1. **Root `CLAUDE.md` < 200 lines (`C-CI07`).** Root `CLAUDE.md` is loaded on every orchestrator
   turn and inherited by non-leaf subagents. It MUST remain `< 200` lines and hold only standing
   orchestration invariants, gate pointers, and one-line summaries pointing to `.claude/rules/`.
2. **Modular `.claude/rules/*.md` fragments (`C-CI07`).** Detailed operational rules belong in
   `.claude/rules/*.md`, with each fragment `<= 32,000` chars (`40,000`-char runtime ceiling).
   Domain-specific rule files (such as `.claude/rules/hooks-governance.md`) SHOULD declare `paths:`
   YAML frontmatter globs (e.g., `[".claude/hooks/**", ".claude/settings.json"]`) so Claude Code
   loads them on demand only when matching paths are touched.

______________________________________________________________________

## § 5 — Line-Length & On-Demand File Size Ceilings

1. **`< 500` chars per physical line (`C-CI06`).** Ripgrep/Grep tool output truncates lines at
   `500` characters (`MAX_LINE_LENGTH = 500`). Every line in `CLAUDE.md`, `AGENTS.md`,
   `.laiath/workflow.md`, `.claude/hooks/AGENTS.md`, `.claude/rules/**/*.md`,
   `.claude/agents/**/*.md`, and prescriptive `docs/standards/*.md` MUST be strictly `< 500`
   characters (authoring target: `<= 470` chars/line).
   - **Explicit descriptive-reference exemption:** `docs/standards/hook-script-programming-standard.md`
     (`SID-009`) is an official-product descriptive specification whose wide schema reference tables
     are read via `Read` rather than line-grepped as prescriptive harness rules; it is the sole file
     exempt from `C-CI06`.
2. **Skill and command entry-file ceiling (`C-CI09`).** Every skill or command entry file
   (`skills/**/SKILL.md`, `skills/**/skill.md`, standalone `skills/**/*.md` entry files with no
   ancestor `SKILL.md`/`skill.md`, and `.claude/commands/**/*.md`, excluding `README.md`,
   `CLAUDE.md`, `AGENTS.md`, and non-entry directories such as `references/`, `modules/`, `tests/`,
   `fixtures/`, `vtune-lite/`, `archive/`, `docs/`, `workflow/`, `branches/`, `examples/`, `prompts/`,
   `templates/`, `scripts/`, and `tools/`) MUST be `<= 18,000` characters and `< 500` lines.
   Extract deep schemas, worked examples, and subcommand tables into sibling `references/` or
   `modules/` files loaded only when needed.
3. **Reference document `Read` ceiling (`C-CI10`).** Every `.md` file under `docs/` and
   `skills/governance/harness-monitor/` MUST be `<= 90,000` bytes (`~22,500` tokens, safely below
   the `25,000`-token `Read` cliff). Split growing ledgers, case catalogs, or architecture manuals
   into indexed topic shards before any file exceeds `90,000` bytes.

______________________________________________________________________

## § 6 — Mechanical Verification Gate

Compliance with `C-CI01` through `C-CI10` is mechanically enforced by:

- **Guard CLI:** `python3 .laiath/scripts/context_size_guard.py [--root <repo-root>] [--json]`
  - Runs using Python 3 standard library only (`exit 0` when all 10 checks pass; `exit 1` with
    check-ID, offending path/line, measured value, and ceiling when any check fails).
- **Regression Test Suite:** `.claude/hooks/tests/core_gates/test_context_injection_limits.py`
  - Registered in `.claude/hooks/tests/run_tests.py` `MANIFEST` covering
    `.laiath/scripts/context_size_guard.py` and `.claude/hooks/check-doc-tier.py`.
  - Verifies both live-repository compliance (`exit 0`) and synthetic negative fixtures proving
    every check `C-CI01`..`C-CI10` fails (`exit 1`) when its threshold is breached.

______________________________________________________________________

## §C — Compliance Checklist

Run `python3 .laiath/scripts/context_size_guard.py` for `C-CI01`..`C-CI10`, then verify self-checks
`C-CIS01`..`C-CIS04` when editing this file.

### Repository context-injection checks

| Check-ID | Applies-when | Grep / Command pattern | Correct state |
| --- | --- | --- | --- |
| C-CI01 | Any `.claude/hooks/*.py` hook | `python3 .laiath/scripts/context_size_guard.py` (`C-CI01`) | Static max-char caps + dynamic hook outputs `<= 8,500` chars (`<= 9,500` UTF-8 B) |
| C-CI02 | `.laiath/context-types.json` or `.laiath/workflow.md` | `python3 .laiath/scripts/context_size_guard.py` (`C-CI02`) | Zero `"full": true`; every task-type slice via `context_load.py` `<= 7,500` chars |
| C-CI03 | `PostToolUse` model-facing hooks + `.claude/settings.json` | `hookSpecificOutput` and `Write\|Edit\|MultiEdit` (`C-CI03`) | Valid `PostToolUse` `additionalContext <= 4,000` chars; `Write`, `Edit`, `MultiEdit` matched |
| C-CI04 | Static repo file literals in hooks & `context-types.json` | `python3 .laiath/scripts/context_size_guard.py` (`C-CI04`) | `100%` of referenced repo-relative paths exist on disk |
| C-CI05 | `skills/**/SKILL.md`, frontmatter `skills/**/*.md`, `.claude/commands/laiath/*.md` | `^description:` frontmatter scan (`C-CI05`) | `100%` `description` present; `<= 1,024` chars (skills) and `<= 200` chars (commands) |
| C-CI06 | Instruction, `.claude/agents/**/*.md`, `.claude/rules/**/*.md`, non-exempt standards | Line length scan (`C-CI06`, `SID-009` exempt) | `0` lines `>= 500` chars across all non-exempt governed files |
| C-CI07 | `CLAUDE.md` and `.claude/rules/**/*.md` | Line and char scan (`C-CI07`) | `CLAUDE.md < 200` lines; every `.claude/rules/**/*.md <= 32,000` chars |
| C-CI08 | `.claude/agents/*.md` frontmatter | `description:` and `omitClaudeMd: true` (`C-CI08`) | `description <= 600` chars; all 6 designated leaf agents set `omitClaudeMd: true` |
| C-CI09 | Skill and command entry files (excl. `references/`, `modules/`) | Entry-file size scan (`C-CI09`) | Every entry file `<= 18,000` chars and `< 500` lines |
| C-CI10 | `docs/**/*.md` and `skills/governance/harness-monitor/**/*.md` | Byte-size scan (`C-CI10`) | Every `.md` file `<= 90,000` bytes |

### Self-referential compliance (this file)

| Check-ID | Applies-when | Grep / Check pattern | Correct state |
| --- | --- | --- | --- |
| C-CIS01 | Edit to `context-injection-size-standard.md` | YAML frontmatter keys | Exactly `{standard_id, name, description, load_conditions}` (`SID-010` in `INDEX.md`) |
| C-CIS02 | Edit to `context-injection-size-standard.md` | Heading order `§ 0`..`§ 6`, `§C`, `§P`, `§R`, `§F`, `§E`, `§Z`, `§V` | All required sections present in canonical `standard-spec.md` order |
| C-CIS03 | Edit to `context-injection-size-standard.md` | Opening `CRITICAL-GATE` vs `§Z` block | Opening block first after H1; `§Z` character-for-character identical |
| C-CIS04 | Edit to `context-injection-size-standard.md` | Line length and byte size of this file | `0` lines `>= 500` chars and file size `<= 90,000` bytes |

______________________________________________________________________

## §P — Prohibited Patterns

| Pattern | Reason | Correct alternative |
| --- | --- | --- |
| Merging multiple `SessionStart` context injectors into one hook script | Crosses the `10,000`-char per-hook cliff and middle-truncates instructions | Keep single-concern `SessionStart` hooks, each capped `<= 8,500` chars (§ 2) |
| Setting `"full": true` in `.laiath/context-types.json` | Injects all of `.laiath/workflow.md`, exceeding the `10,000`-char hook cap | Slice by task-relevant headings in `.laiath/context-types.json` (`<= 7,500` chars, § 2) |
| Printing plain `stdout` or `systemMessage`-only JSON on exit `0` in `PostToolUse` | Claude Code drops exit-0 plain `stdout` and `systemMessage` without `additionalContext` (`HI-05`) | Emit JSON `hookSpecificOutput.additionalContext` (`<= 4,000` chars, § 2) |
| Omitting `Edit` or `MultiEdit` from a file-validating `PostToolUse` matcher | In-place edits bypass validation that only watches `Write` | Register `Write\|Edit\|MultiEdit` in `.claude/settings.json` (§ 2) |
| Omitting `description` frontmatter or writing `> 1,024`-char skill descriptions | Missing descriptions fall back to body text; long ones truncate at `1,536` chars | Write concise YAML `description` (`<= 1,024` chars skill, `<= 200` chars command, § 3) |
| Allowing leaf worker subagents to inherit full root `CLAUDE.md` | Wastes tokens on orchestrator-only gates and dilutes worker attention | Set `omitClaudeMd: true` on leaf agents and keep worker rules self-contained (§ 3) |
| Appending detailed domain procedures directly into root `CLAUDE.md` | Pushes `CLAUDE.md` past `200` lines and taxes every turn | Keep a 1–2 line summary in `CLAUDE.md` and place details in `.claude/rules/*.md` (§ 4) |
| Writing `>= 500`-char lines in governed instruction or standard files | `Grep` truncates at col `500`, hiding rules and breaking text-anchor checks | Wrap prose and tighten GFM pipe-table cells to `< 500` chars/line (§ 5) |
| Growing a skill `SKILL.md` past `18,000` chars or a `docs/*.md` file past `90,000` B | Bloats skill loads or triggers `Read` `25,000`-token failures | Extract deep tables/examples to `references/` or split docs into indexed shards (§ 5) |

______________________________________________________________________

## §R — Remediation Map

| Check-ID | Failing file | Correct content | Fix-owner |
| --- | --- | --- | --- |
| C-CI01 | `.claude/hooks/<hook>.py` exceeding `8,500` chars | Cap rendered items, trim wrapper prose, or split into a separate single-concern hook | harness-author |
| C-CI02 | `.laiath/context-types.json` or `.laiath/workflow.md` slice `> 7,500` chars | Remove `"full": true`, narrow heading list, or extract reference prose from `workflow.md` | harness-author |
| C-CI03 | `PostToolUse` hook or `.claude/settings.json` matcher | Emit `hookSpecificOutput.additionalContext` (`<= 4,000` chars) and match `Write\|Edit\|MultiEdit` | harness-author |
| C-CI04 | `.claude/hooks/*.py` or `.laiath/context-types.json` dangling path | Update path literal to current on-disk file or remove retired file reference | harness-author |
| C-CI05 | `skills/**/SKILL.md` or `.claude/commands/laiath/*.md` frontmatter | Add `description:` frontmatter and trim to `<= 1,024` chars (skill) or `<= 200` chars (command) | skill-author |
| C-CI06 | Non-exempt instruction, rule, agent, or standard file with line `>= 500` chars | Wrap prose lines and compact verbose GFM table cells below `500` chars | document-author |
| C-CI07 | `CLAUDE.md` `>= 200` lines or `.claude/rules/*.md` `> 32,000` chars | Extract procedural detail from `CLAUDE.md` into `.claude/rules/*.md` or split large rule file | harness-author |
| C-CI08 | `.claude/agents/*.md` `description > 600` chars or missing `omitClaudeMd: true` | Trim `description` to `<= 600` chars and add `omitClaudeMd: true` on the 6 leaf agents | harness-author |
| C-CI09 | Skill or command entry file `> 18,000` chars or `>= 500` lines | Move schemas, examples, and subcommand catalogs to `references/` or `modules/` | skill-author |
| C-CI10 | `docs/**/*.md` or `harness-monitor` `.md` file `> 90,000` bytes | Split into indexed companion files (`<= 90,000` B each) and leave section pointers | document-author |
| C-CIS01 | `context-injection-size-standard.md` frontmatter or `INDEX.md` row | Restore four-field frontmatter (`SID-010`) and sync `docs/standards/INDEX.md` | standard-author |
| C-CIS02 | `context-injection-size-standard.md` missing required section | Restore missing section in `standard-spec.md` § 2 order | standard-author |
| C-CIS03 | `context-injection-size-standard.md` `§Z` drift | Copy opening `CRITICAL-GATE` block verbatim into `§Z` | standard-author |
| C-CIS04 | `context-injection-size-standard.md` line `>= 500` chars or `> 90,000` B | Wrap offending line below `500` chars or condense examples | standard-author |

______________________________________________________________________

## §F — Code of Conduct

01. **Classify the target channel (§ 1).** Identify whether your change touches a hook output,
    workflow slice, `CLAUDE.md`, `.claude/rules/`, skill/command metadata, subagent definition,
    skill entry body, or `docs/` reference file, and note its ceiling in § 1.
02. **Design hooks for bounded single-concern output (§ 2).** Keep each `SessionStart` hook focused
    on one concern (`<= 8,500` chars), cap dynamic lists, slice `workflow.md` (`<= 7,500` chars),
    and use `hookSpecificOutput.additionalContext` (`<= 4,000` chars) for `PostToolUse` warnings.
03. **Verify path literals (§ 2).** Confirm every repo-relative path referenced in hook scripts and
    `.laiath/context-types.json` exists on disk.
04. **Tighten frontmatter metadata (§ 3).** Ensure `description` exists and fits `<= 1,024` chars
    (skills), `<= 200` chars (slash commands), and `<= 600` chars (subagents), and keep
    `omitClaudeMd: true` on the seven leaf subagents.
05. **Preserve the lean `CLAUDE.md` kernel (§ 4).** Keep root `CLAUDE.md < 200` lines; place domain
    details in `.claude/rules/*.md` (`<= 32,000` chars) with `paths:` globs where path-specific.
06. **Enforce line and file ceilings (§ 5).** Keep every line `< 500` chars (except `SID-009`),
    every skill/command entry `<= 18,000` chars and `< 500` lines, and every `docs/` `.md` file
    `<= 90,000` bytes via progressive disclosure (`references/`, topic shards).
07. **Run the mechanical guard and hook test suite (§ 6).** Execute
    `python3 .laiath/scripts/context_size_guard.py` and `.claude/hooks/tests/run_tests.py` before
    committing; resolve any `C-CI01`..`C-CI10` violation immediately.
08. **Sync `docs/standards/INDEX.md` on standard edits (`standard-spec.md` § 1).** Update `§V` and
    `INDEX.md` in the same commit whenever this standard's version or status changes.

______________________________________________________________________

## §E — Examples

### E.1 — Monolithic vs. decoupled `SessionStart` hook (`C-CI01`, `C-CI02`)

**Before (violates `C-CI01` and `C-CI02`):** `session-start.py` concatenates preflight status,
`get_context.py`, full `workflow.md` (`"full": true`), and guidelines into one `33,000`-char `stdout`
payload. Claude Code truncates it at `10,000` chars, dropping workflow rules silently.

**After (compliant):** `session-start.py` emits only preflight + `<current-state>` (`<= 8,500`
chars); `inject-workflow-context.py` emits the task-type heading slice (`<= 7,500` chars); and
`inject-guidelines-context.py` emits the guidelines index (`<= 6,000` chars,
`GUIDELINES_CONTEXT_MAX_CHARS = 6000`).

### E.2 — `PostToolUse` plain stdout or `systemMessage`-only JSON vs. `additionalContext` (`C-CI03`)

**Before (violates `C-CI03`):** `check-doc-tier.py` matches only `Write|Edit` (omitting `MultiEdit`)
and exits `0` after printing plain `stdout` or `{"systemMessage": "..."}` without
`hookSpecificOutput.additionalContext`. `MultiEdit` calls and model-facing warnings are dropped.

**After (compliant):** `.claude/settings.json` matches `Write|Edit|MultiEdit`, and
`check-doc-tier.py` prints:

```json
{
  "hookSpecificOutput": {
    "hookEventName": "PostToolUse",
    "additionalContext": "check-doc-tier: warning (no-frontmatter) - docs/harness/foo.md has no frontmatter.\nNEXT: add the four-field YAML frontmatter to docs/harness/foo.md."
  }
}
```

### E.3 — Oversized `SKILL.md` vs. progressive disclosure (`C-CI05`, `C-CI09`)

**Before (violates `C-CI05` and `C-CI09`):** `SKILL.md` has a `1,900`-char `description` (truncated
at `1,536` chars in the catalog) and a `720`-line (`31,000`-char) body embedding all CLI examples.

**After (compliant):** `description` is `240` chars naming trigger conditions; `SKILL.md` is `190`
lines (`7,800` chars) covering workflow decisions and linking to `references/cli-subcommands.md` for
detailed flag tables.

______________________________________________________________________

## §Z — Closing Gate Digest

> **CRITICAL-GATE — Hard platform cliffs and mechanical size budgets.** Before adding or modifying
> any hook script, skill, command, subagent definition, rule fragment, or reference document, run
> `python3 .laiath/scripts/context_size_guard.py` and verify every channel stays below its
> enforced hard ceiling: <= 8,500 chars per hook output, <= 7,500 chars per workflow task-type
> slice, <= 4,000 chars per PostToolUse additionalContext, <= 1,024 chars per skill description
> (+ when_to_use), <= 200 chars per command description, <= 600 chars per subagent description,
> < 500 chars per line on non-exempt instruction files, < 200 lines on root CLAUDE.md, <= 32,000
> chars per rule fragment, <= 18,000 chars and < 500 lines per skill/command entry file, and
> <= 90,000 bytes per reference doc. Satisfied-state signal:
> `python3 .laiath/scripts/context_size_guard.py` exits 0 with zero violations across checks
> C-CI01 through C-CI10.

______________________________________________________________________

### Total budget

The per-output limits above do not bound the sum of everything injected at one start. The tracked manifest
`.claude/hooks/injection-budget.json` freezes that sum per start type (startup, resume, clear, compact,
subagent-first, subagent-next), each injecting hook's own `max_chars`, and the always-loaded files. The test
`.claude/hooks/tests/core_gates/test_injection_budget.py` measures the fixture, prints measured versus allowed,
and fails on growth, an unregistered injector, a stale entry, or a drop marker with no restore pointer.
A raise needs a new `changelog` entry in the manifest. Design and targets:
`docs/harness/hook-injection-methodology.md` section 4.

______________________________________________________________________

## §V — Changelog

| Version | Date | Changes |
| --- | --- | --- |
| 1.1 | 2026-11-25 | `C-CI01` states the 8,500-char cap is a platform guard (message budgets and the 200 B `systemMessage` limit are `SID-009` `§8`); `§2` names the 9 exempt injectors; `C-CI03` and `E.2` no longer duplicate a sentence into `systemMessage`. |
| 1.0 | 2026-11-14 | Initial standard defining hard platform cliffs, channel budgets, and mechanical guard checks C-CI01..C-CI10 across hooks, workflow slices, CLAUDE.md, modular rules, skills, commands, subagents, and docs. |
