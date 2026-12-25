---
name: dispatch-block-standard
description: Canonical standard for sub-agent dispatch prompts and verification protocols.
load_conditions: "Read when writing or reviewing Agent dispatch blocks in skills or .harness/skills/definitions/*.md."
---

# Sub-agent Dispatch Standard

> **CRITICAL-GATE — Two-part Output Contract.** Every sub-agent dispatch must produce exactly two
> sections at the end of its response. This contract is non-negotiable — verification (§ 4) checks
> for exact header strings.
>
> **Named exception — JSON-contract dispatch.** A dispatch of the JSON-contract type defined by
> `dispatch-context-scoping-standard.md` (SID-006) is exempt from this two-header contract: its
> entire response is instead a single JSON object conforming to the schema that standard's `§ 8`
> requires the dispatch prompt to embed — no `## Task Output` or `## Execution Summary` header
> lines are produced for this dispatch type. This is an additive, named exception, not a
> replacement — every other dispatch type remains bound by the two-header contract stated above.
> See § 9 for this type's own specialization rules and § 4.5 for its verification-protocol note.
>
> Satisfied-state signal: the response contains `## Task Output` and `## Execution Summary` as
> standalone header lines with `issues: none` (or a stated non-`none` value) immediately following
> `## Execution Summary` — or, for a JSON-contract dispatch, the entire response parses as valid
> JSON and validates against the schema its dispatch prompt embedded, per § 4.1 and § 4.5.

This document defines the required structure for every `Agent(...)` dispatch block in a
Claude Code skill. It is the canonical reference for sub-agent dispatch blocks and supersedes
any inline guidance in individual skill files.

______________________________________________________________________

## 1 — Mandatory Prompt Elements

Every Agent dispatch prompt must include all of the following elements. Omitting any
one element causes silent failures — wrong binary paths, files written to the wrong
directory, compound-command parse errors, or missing context.

### 1.2 — Binary-path double-quote rule

Include verbatim in the dispatch prompt:

```
Binary-path rule: always double-quote the full path: "<path>/python.exe" — never bare.
```

### 1.3 — No-compound-command rule

Include verbatim in the dispatch prompt:

```
Command rule: run each command as a separate action. Never chain with &&, ;, or ||.
```

### 1.4 — Session dir path

Intermediate and output files must be written to a dedicated scratch/temp location for the
current task, never to the workspace root or a user's home directory. If a dispatch has a
concrete per-session or per-invocation scratch directory available, include its full path in
the dispatch prompt with an explicit scoping note (e.g. "all temp and output files must go to
`<scratch_dir>`; never write to workspace root or user profile").

> The scratch convention is in `.claude/rules/environment-and-shell.md` "Temp & scratch (canonical rule)".

### 1.5 — Temp file rule

Include explicitly in the dispatch prompt:

```
Temp file rule: all intermediate scripts and scratch files must be written to the task's scratch/temp location, never to the workspace root.
```

______________________________________________________________________

## 2 — Execution Steps

List execution steps as a numbered sequence. Each step
must be a single, atomic action — no compound commands. Steps must be numbered `01.`, `02.`,
etc. for unambiguous ordering.

**Step format:**

```markdown
01. Read `<file>` — extract `<field>`.
02. Run:
    `<python> "<script>" --arg1 val1 --arg2 val2`
03. Read `<output_file>`. Count <N>. Store as `<var>`.
04. Output the result block (see § 3).
```

**Prohibited in steps:**

- `cd <path> && <command>` — use command-native path flags or absolute paths instead
- `<cmd1> ; <cmd2>` or `<cmd1> || <cmd2>` — separate tool calls only
- Bare binary names (`python`, `cspell`) — always use full absolute paths
- Writing any file outside the task's scratch/temp location — all intermediate output must be
  scoped

______________________________________________________________________

## 3 — Two-part Output Contract

Every sub-agent dispatch must produce exactly two sections at the end of its response.
This contract is non-negotiable — verification (§ 4) checks for exact header strings.

**Named exception — JSON-contract dispatch.** A dispatch of the JSON-contract type defined by
`dispatch-context-scoping-standard.md` (SID-006) is exempt from this two-header contract: its
entire response is instead a single JSON object conforming to the schema that standard's `§8`
requires the dispatch prompt to embed — no `## Task Output` or `## Execution Summary` header
lines are produced for this dispatch type. This is an additive, named exception, not a
replacement — every other dispatch type remains bound by the two-header contract stated above.
See § 9 for this type's own specialization rules and § 4.5 for its verification-protocol note.

### Required output format

```
## Task Output
<SENTINEL_TOKEN>:<value>

## Execution Summary
issues: none
tooling-gaps: none
unexpected-state: none
```

**Sentinel tokens by agent type:**

| Agent type                   | Sentinel token        | Value                           |
| ---------------------------- | --------------------- | -------------------------------- |
| Search / conversation-search | `SEARCH_DONE`         | `ok` or excerpt count            |
| Audit / conversation-audit   | `AUDIT_DONE`          | `ok` or finding count            |
| Refresh / pre-commit         | `REFRESH_DONE`        | `ok`                             |
| Verdict (yes/no reviewer)    | `Verdict`             | `YES` or `NO`                    |
| Classification (haiku)       | `CLASSIFICATION_DONE` | `<N> results written`            |

**Rules:**

- `## Task Output` must appear as a standalone header line — sentinel tokens appearing
  elsewhere in the response body do NOT satisfy the contract.
- `## Execution Summary` must appear as a standalone header line.
- The `issues:` field must read `none` for a clean run. Any non-`none` value triggers
  the B.1 HALT protocol in the calling skill (see § 4).
- `tooling-gaps:` and `unexpected-state:` fields are required even when `none`.

### Embedding the contract in the dispatch prompt

Include verbatim at the end of the dispatch prompt:

```markdown
## Output format (required)

At the end of your response, output exactly:

## Task Output
<SENTINEL_TOKEN>:<value>

## Execution Summary
issues: none
tooling-gaps: none
unexpected-state: none

If any step fails, set issues: <description> instead of none. Do not omit either header.
```

______________________________________________________________________

## 4 — Verification Protocol (Parent Skill Obligations)

After every Agent dispatch returns, the calling skill (main conversation) must execute
the following checks before advancing to the next workflow step.

### 4.1 — Header string verification (B.1)

Verify by exact string match:

1. The response contains `## Execution Summary` as a standalone header line.
2. The line immediately following `## Execution Summary` contains `issues: none`.

**Do not verify by:**

- Searching for the sentinel token anywhere in the response body
- Checking for the sentinel token before `## Task Output`
- Checking for issues: in running prose

If either check fails, record the failure through this repository's own event/logging
mechanism, then **HALT**. Re-dispatch the agent and verify again before proceeding.

### 4.2 — Sentinel value verification (B.2)

Extract the sentinel value from `## Task Output`. Verify it is plausible — confirm the value
is non-empty and non-error, and, where the sentinel asserts a filesystem or count claim,
confirm that claim independently (see § 4.3) before trusting it.

### 4.3 — Filesystem claim verification

Before reporting any filesystem state (file existence, directory contents, file counts)
based on sub-agent output, verify directly in the main conversation using Read, Glob, or
Grep. Sub-agent output is an assertion, not verified truth — main conversation must confirm
independently before propagating the claim to the user.

### 4.5 — JSON-contract verification (JSON-contract dispatch type only)

For a dispatch of the JSON-contract type (§ 3's named exception; § 9), verification is not the
header string-match in § 4.1. Instead confirm:

1. The response parses as valid JSON.
2. The parsed JSON validates against the schema the dispatch prompt embedded, per
   `dispatch-context-scoping-standard.md` § 8.

If either check fails, treat it exactly as a § 4.1 failure — record the failure, then
**HALT**. Re-dispatch the agent and verify again before proceeding.

______________________________________________________________________

## 5 — Error and Gap Handling

### 5.2 — Script exits non-zero

If any script call in an Agent step exits non-zero:

1. Capture the error output.
2. Set `issues: <error summary>` in `## Execution Summary` — do not set `issues: none`.
3. The calling skill's B.1 check will catch this and HALT.

### 5.3 — Empty output file

If an expected output file (e.g. `candidates.yaml`, `search-excerpts.json`) is missing or
empty after the script runs:

1. Treat as a non-zero exit condition — do not silently proceed.
2. Set `issues: <file> empty or absent` in `## Execution Summary`.

### 5.4 — Unexpected filesystem state

If the sub-agent finds an unexpected condition (wrong schema version, stale artifact from
a prior session, directory missing):

1. Set `unexpected-state: <description>` in `## Execution Summary`.
2. The calling skill reads this field and decides whether to HALT or proceed.

______________________________________________________________________

## 7 — Haiku Sub-agent Specialization

Haiku sub-agents (model=<tier>) have no memory of the parent session. The dispatch prompt
must be entirely self-contained — include every required value explicitly, with no references
to "the current session", "the conversation above", or "what we discussed". Provide all IDs,
paths, and data inline.

```markdown
## Context
<All context the agent needs — no references to "the current session" or "prior conversation">
```

______________________________________________________________________

## 8 — Utility Agent Specialization

Utility agents (path resolution, single-purpose lookups) have a simplified contract:

- Output one short status line instead of a full verbatim transcript.
- The calling skill should output a brief acknowledgement of the result before any further
  action that depends on it.
- Do not print full verbatim output for utility agents — it inflates context unnecessarily.

______________________________________________________________________

## 9 — JSON-Contract Dispatch Specialization

JSON-contract dispatches — the phase-dispatch type `task-decomposition-standard.md` (SID-007)
defines — replace this file's default two-header contract entirely. This is the named exception
§ 3 states, not a variant of it.

- No `## Task Output` or `## Execution Summary` header lines are produced. The entire response
  is a single JSON object.
- The dispatch prompt must embed the exact JSON schema(s) the response must conform to, per
  `dispatch-context-scoping-standard.md` § 8. This file is not the authority for that schema's
  shape and does not duplicate it here.
- Verification is schema validation, not header string-match — see § 4.5.
- Two response shapes exist under this contract — Class 1 (metadata-only, carries `detail_ref`)
  and Class 2 (full report, carries `detail` inline) — both defined in
  `dispatch-context-scoping-standard.md` § 8; this file does not redefine which class applies to
  a given dispatch.

______________________________________________________________________

## 10 — Closing Gate Digest

> **CRITICAL-GATE — Two-part Output Contract.** Every sub-agent dispatch must produce exactly two
> sections at the end of its response. This contract is non-negotiable — verification (§ 4) checks
> for exact header strings.
>
> **Named exception — JSON-contract dispatch.** A dispatch of the JSON-contract type defined by
> `dispatch-context-scoping-standard.md` (SID-006) is exempt from this two-header contract: its
> entire response is instead a single JSON object conforming to the schema that standard's `§ 8`
> requires the dispatch prompt to embed — no `## Task Output` or `## Execution Summary` header
> lines are produced for this dispatch type. This is an additive, named exception, not a
> replacement — every other dispatch type remains bound by the two-header contract stated above.
> See § 9 for this type's own specialization rules and § 4.5 for its verification-protocol note.
>
> Satisfied-state signal: the response contains `## Task Output` and `## Execution Summary` as
> standalone header lines with `issues: none` (or a stated non-`none` value) immediately following
> `## Execution Summary` — or, for a JSON-contract dispatch, the entire response parses as valid
> JSON and validates against the schema its dispatch prompt embedded, per § 4.1 and § 4.5.

______________________________________________________________________

## 11 — Quality Checklist

Before shipping any Agent dispatch block in a skill file, verify:

- [ ] Binary-path double-quote rule included
- [ ] No-compound-command rule included
- [ ] Scratch/temp location included with a temp-file scoping note (per § 1.4/§ 1.5, or a
  note that no such convention exists yet)
- [ ] Execution steps are numbered (`01.`, `02.`, …) and single-action
- [ ] No `cd && <command>` patterns in any step
- [ ] No bare binary names (`python`, `cspell`) — full absolute paths only
- [ ] Two-part output contract (`## Task Output` + `## Execution Summary`) embedded in prompt
- [ ] Sentinel token defined in the table above (§ 3) or declared inline
- [ ] Calling skill verifies exact header strings (not sentinel token anywhere in body)
- [ ] Haiku agents: prompt is fully self-contained (no session references)

______________________________________________________________________

## §V — Changelog

| Version | Date | Changes |
| --- | --- | --- |
| 0.0 | 2026-09-14 | Migrated and adapted for LAIATH: removed source-project runtime-specific sections (§1.1, §4.4, §5.1, §6, parts of §7–§8), kept the two-header output contract and JSON-contract specialization (§3, §4.1, §4.5, §9), and resolved path aliases and `skill-markdown.md` references. First §V entry. |
