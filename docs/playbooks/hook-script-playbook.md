# Hook Script Playbook

This is the procedural playbook for programming a new Claude Code hook script, for auditing an
existing one, and for the standalone-reasoning or diagnostic sub-task either task may require —
for example, determining why a hook's `systemMessage` never reached the transcript, or why a
`PreToolUse` hook's JSON output had no effect on a tool call. That diagnostic case is a bounded
variant of the audit branch below (see "Pattern B — Audit an Existing Hook Script" under the
Execution-Steps Sequence), scoped to whichever specific sections of the governing standard bear on
the question at hand — it is not a third, separate top-level branch alongside authoring and
auditing.

This playbook invents no rule of its own. The sole normative source for hook-script mechanics —
the JSON input and output schema, exit-code semantics, output routing, and `settings.json`
registration — is `hook-script-programming-standard.md` (SID-009), at
`docs/standards/hook-script-programming-standard.md`. This file only cites
SID-009's own numbered sections, sequenced for the two task-patterns above, and does not restate
their content. Because the actual authoring, auditing, or diagnostic work is always carried out by
a dispatched sub-agent rather than performed in an orchestrator's own accumulating thread — per
`dispatch-context-scoping-standard.md` (SID-006), at
`docs/standards/dispatch-context-scoping-standard.md`, whose own opening
Critical-Gate states plainly, "Audit and reconstruction work is dispatched, not
orchestrator-resident" (that file's line 21, restated verbatim in its own `§Z`), with the matching
`§C` row `C-BS21` — this playbook also cites SID-006's own dispatch-construction mechanics
(`§6`, `§7`, `§7.1`, `§8`) and, for any task spanning multiple hook scripts or events at once,
`task-decomposition-standard.md` (SID-007), at
`docs/standards/task-decomposition-standard.md`, `§1`–`§3`.

This file is plain markdown — no YAML frontmatter, no `§C`, `§P`, `§R`, `§F`, `§E`, `§Z`, or `§V`
compliance apparatus — because it is a playbook, not a true standard under `standard-spec.md`. See
the Declarations section below for the full statement of why, per `playbook-spec.md` (SID-008).

______________________________________________________________________

## Document Index

| Section | What it covers | Read when |
| --- | --- | --- |
| **Document Index** | This table | Getting oriented in this file |
| **Required-Reference-Materials Manifest** | Per task-pattern (authoring a new script, or auditing an existing one), exactly which SID-009, SID-006, and SID-007 sections apply | Before starting either task-pattern, to compile scope in writing up front |
| **JIT-Loading Trigger Table** | Which exact section to load when a step's outcome is ambiguous from this file's own summary | A step's one-line summary does not resolve the actual question at hand |
| **Execution-Steps Sequence** | The ordered, dispatched procedure for authoring a new hook script or auditing an existing one, including the diagnostic variant | Actually carrying out either task-pattern |
| **Declarations** | This file's no-normative-content and no-compliance-apparatus statements | Confirming this file's own status as a playbook, not a standard |
| **Registration Pointer** | Where this playbook is registered | Confirming or updating the playbook registry |

______________________________________________________________________

## Required-Reference-Materials Manifest

### Pattern A — Author a New Hook Script

| File / Section | Role |
| --- | --- |
| SID-009 §1, §1.1 | Identify the governing hook event(s) and confirm matcher applicability for the new script |
| SID-009 §2.1, §2.2, §2.3 | Confirm the exact JSON input fields (common, per-event, and per-tool `tool_input`) the script must read |
| SID-009 §3.1, §3.2, §3.3 | Confirm the exact JSON output fields the script may emit for the chosen event, and the `decision`/`reason` pattern where applicable |
| SID-009 §4.1–§4.8 | Choose the correct exit code for each branch, using the Decision Tree (§4.8) as the mechanical check |
| SID-009 §5.1, §5.2 | Confirm the chosen output shape actually reaches the intended destination (debug log, transcript, model context, or user) and avoid the documented gotchas |
| SID-009 §6.1–§6.7 | Register the new hook correctly in `settings.json` (nesting, matcher syntax, handler fields, exec-vs-shell form, timeouts, merge behavior) |
| SID-009 §C, §F | Self-audit checklist and authoring sequence precedent, run by the dispatched sub-agent before returning |
| SID-006 §6, §7, §7.1 | Classify and scope the dispatch that performs the authoring; record its Context Manifest |
| SID-006 C-BS21 (Critical-Gate) | Confirms the authoring work itself must be dispatched, never orchestrator-resident |
| SID-006 §8 | The JSON-only output-contract shape the dispatched sub-agent's response must take |
| SID-007 §1–§3 | Run only if the authoring task spans more than one hook script or event at once, to decide phase-splitting and scheduling |

### Pattern B — Audit an Existing Hook Script (Including the Diagnostic Variant)

| File / Section | Role |
| --- | --- |
| SID-009 §C (in full) | The compliance checklist for a full audit — JSON output structure, exit-code usage, event and schema selection, and `settings.json` registration subsections |
| SID-009 §P, §R | Prohibited-pattern check, and the fix for any failing `§C` row |
| SID-009 §7 | Check before relying on any behavior this standard itself flags as ambiguous or version-gated |
| SID-009 §4.1–§4.8 (narrowed) | For a diagnostic question about blocking or exit-code behavior specifically — narrower than the full `§C` pass |
| SID-009 §5.1, §5.2 (narrowed) | For a diagnostic question about where a hook's output did or did not surface — narrower than the full `§C` pass |
| SID-006 §6, §7, §7.1 | Classify and scope the dispatch that performs the audit or diagnostic reasoning; record its Context Manifest |
| SID-006 C-BS21 (Critical-Gate) | Confirms the audit — full or diagnostic — must be dispatched, never performed by reading the target script into the orchestrator's own thread |
| SID-006 §8 | The JSON-only output-contract shape the dispatched sub-agent's finding must take |
| SID-007 §1–§3 | Run when the audit covers more than one hook script or event at once, to decide phase-splitting and series-vs-parallel scheduling |

A diagnostic sub-task never defaults to the full SID-009 `§C` pass — narrow the manifest to only
the sections named by the specific question (typically SID-009 §4 for exit-code or blocking
questions, §5 for routing or delivery questions, or §6 for registration questions), per
`playbook-spec.md` §2.3's rule that "read the whole file" is never the default.

______________________________________________________________________

## JIT-Loading Trigger Table

| Trigger | Load |
| --- | --- |
| Unsure which JSON input field a given event supports | SID-009 §2.2 (per-event input fields) |
| Unsure which fields a given tool's `tool_input` carries | SID-009 §2.3 |
| Unsure which JSON output or decision field a given event accepts | SID-009 §3.3 |
| Unsure what a given exit code actually does for a given event | SID-009 §4.5 (Exit-2-per-Event) or §4.8 (Consolidated Decision Tree) |
| Content is not reaching the debug log, transcript, model context, or user as expected | SID-009 §5.1 (Routing by Scenario) and §5.2 (Documented Gotchas) |
| Unsure of matcher syntax, nesting, or nesting-level placement of a field | SID-009 §6.1, §6.2, or §1.1, as the specific question names |
| Unsure whether a documented behavior is version-gated or ambiguous | SID-009 §7 |
| A `§C` check fails and needs its fix | SID-009 §R |
| A worked correct-vs-incorrect script or registration pair is needed | SID-009 §E |
| Unsure whether a multi-script or multi-event task needs phase-splitting | SID-007 §1 |
| Unsure how to scope what a dispatched sub-agent should receive | SID-006 §6, §7, and §7.1 |
| Unsure how a dispatched sub-agent must format its returned finding | SID-006 §8 |

No row above defaults to "load the whole standard" — each names the exact section that resolves
the ambiguity, per `playbook-spec.md` §2.4.

______________________________________________________________________

## Execution-Steps Sequence

Per SID-006's own Audit-dispatch Critical-Gate and its `§C` row `C-BS21`, every step below that
requires reading or writing a hook script's substantive content is carried out by a dispatched
sub-agent, never by the orchestrator holding this playbook directly — the orchestrator's own role
is to launch each dispatch, record its Context Manifest (SID-006 §7.1), and carry forward only the
condensed finding each dispatch returns, never a raw script excerpt, from one step to the next.
This repo's extended practice applies that same dispatch requirement to authoring, not only to
auditing, matching how `instruction-standards-bootstrap.md` §3.1 requires each of its own
reconstruction steps to be its own dispatched sub-agent rather than a continuation of the
orchestrator's thread.

### Pattern A — Author a New Hook Script

1. **Identify the governing event(s).** Consult SID-009 §1 and §1.1 to determine which hook event
   the new script should register under and whether that event supports a matcher.
2. **Evaluate complexity.** If the task covers more than one hook script or event at once, run
   `task-decomposition-standard.md` (SID-007) §1–§3 to decide whether the authoring work needs
   phase-splitting and how any resulting phases should be scheduled.
3. **Classify and scope the dispatch.** Classify the relevant SID-009 sections (from the Pattern-A
   manifest above) per SID-006 §6, assemble the dispatch prompt per §7, and record its Context
   Manifest per §7.1 before the dispatch is launched.
4. **Dispatch the authoring work.** Per SID-006's Audit-dispatch Critical-Gate and `C-BS21`, a
   sub-agent — not the orchestrator — writes the input handling (SID-009 §2.1–§2.3), output
   shape (§3.1–§3.3), exit-code selection using the Decision Tree (§4.8), and the `settings.json`
   registration entry (§6.1–§6.7).
5. **Self-audit before returning.** The dispatched sub-agent runs SID-009 §C in full against its
   own output, following §F's authoring sequence, before returning its response in the JSON-only
   shape SID-006 §8 requires.
6. **Verify independently.** A post-authoring re-check of the finished script is itself a
   compliance audit over a target file, so SID-006 `C-BS21` requires it to be dispatched exactly
   like step 04's authoring dispatch. Dispatch a second, separately-launched sub-agent — not the
   one that wrote the script — to re-run SID-009 §C against the finished script and its
   `settings.json` entry, mirroring `instruction-standards-bootstrap.md` §3.1's per-step
   independent-dispatch pattern. Any failing check is fixed per SID-009 §R, then re-verified by a
   further independent dispatch.
7. **Carry forward only condensed findings.** The orchestrator retains each dispatch's condensed
   result only, per SID-006's opening Critical-Gate — never the raw script content itself.

### Pattern B — Audit an Existing Hook Script (Including the Diagnostic Variant)

1. **Determine the question's scope.** Decide whether the task is a full compliance audit (SID-009
   §C in full) or a bounded diagnostic question (for example, "why didn't this hook's
   `systemMessage` reach the transcript"). A diagnostic question narrows the reference-materials
   manifest to the specific SID-009 sections that bear on it — typically §4 for exit-code or
   blocking questions, §5 for routing or delivery questions, or §6 for registration questions —
   per the Required-Reference-Materials Manifest above; it does not default to the full `§C` pass.
2. **Evaluate complexity.** If the audit covers more than one hook script or event at once, run
   SID-007 §1–§3 to decide phase-splitting and series-versus-parallel scheduling before
   dispatching.
3. **Classify and scope the dispatch.** Classify the target script's content and the sections
   identified in step 01 per SID-006 §6, assemble the dispatch prompt per §7, and record its
   Context Manifest per §7.1.
4. **Dispatch the audit or diagnostic reasoning.** Per SID-006's Audit-dispatch Critical-Gate and
   `C-BS21`, a sub-agent — not the orchestrator — reads the target script and its `settings.json`
   entry and runs the scoped set of SID-009 checks named in step 01 (full `§C`, or the named
   subset for a diagnostic), checking `§P` for any prohibited pattern with no matching `§C` row.
5. **Apply any fix via SID-009 §R.** For each failing check, apply the remediation `§R` names.
6. **Verify independently.** A post-fix re-check of the target script is itself a compliance
   audit over that file, so SID-006 `C-BS21` requires it to be dispatched exactly like step 04's
   audit dispatch. Dispatch a second, separately-launched sub-agent — not the one that performed
   the audit or applied the fix — to re-confirm the same scoped checks pass, mirroring
   `instruction-standards-bootstrap.md` §3.1's per-step independent-dispatch pattern. Every
   dispatch in this step returns its finding in the JSON-only shape SID-006 §8 requires.
7. **Carry forward only condensed findings.** The orchestrator retains each dispatch's condensed
   result only, per SID-006's opening Critical-Gate — never the raw script content itself.

______________________________________________________________________

## Rule ids cited in hook comments

Hook comments cite `playbook R<n>`; each id resolves to one row here, and the row names the owner of the rule. The table states no rule of its own: the owner text in `hook-script-programming-standard.md` (SID-009) `§8` is the only wording.

| id | what the comment means | owner |
|---|---|---|
| R4 | the byte budgets of a hook message: first text, repeat form, user sentence | SID-009 `§8` M2 (length), M3 (200 B `systemMessage`) |
| R6 | the terminal `STOP:` line on a message whose retry would loop | SID-009 `§8` M1 (`STOP:` line) |
| R12 | the long detail of a message goes to a detail file the `DETAIL:` line names | SID-009 `§8` M1 (`DETAIL:` line), M2 (budgets that force it) |

______________________________________________________________________

## Declarations

**No independent normative content.** This playbook invents no rule of its own. Every JSON schema
requirement, exit-code rule, output-routing rule, and `settings.json` rule sequenced above is a
citation to a numbered section of `hook-script-programming-standard.md` (SID-009); every
dispatch-mechanics rule cited above traces to `dispatch-context-scoping-standard.md` (SID-006) or
`task-decomposition-standard.md` (SID-007). Nowhere above does this file state a hook-script rule
that is not already, in substance, stated in one of those three files.

**Compliance-apparatus exemption.** This playbook carries no YAML frontmatter and no `§C`, `§P`,
`§R`, `§F`, `§E`, `§Z`, or `§V` section. It is not a true standard under `standard-spec.md`, and
it carries no entry in `docs/standards/INDEX.md`. `playbook-spec.md`
(SID-008) §1 and §2.6 are the source of this exemption: a playbook is a procedural execution aid
for a bounded class of task, not a normative content-schema, and it carries no compliance
apparatus of its own.

______________________________________________________________________

## Registration Pointer

This playbook is registered in `docs/playbooks/INDEX.md`, in the same commit that creates this
file, per `playbook-spec.md` (SID-008) §2.7.
