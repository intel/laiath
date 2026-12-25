---
name: laiath-output-contract-template
description: Use when authoring or updating any LAIATH SKILL that produces a finding, review, or triage result. Defines the fixed output-contract stanza that must appear at the end of every such SKILL.
---

# LAIATH Output Contract Template Skill

Meta-SKILL defining the fixed output stanza every LAIATH check/review/triage
SKILL must use. The contract is the last thing the agent emits, regardless
of what came before.

The purpose is uniform diagnosis output. A developer reading three different
triage reports should see the same seven fields in the same order, so
scanning is O(1) and comparison across reports is trivial.

---

## When to use

- Authoring a new SKILL under `skills/laiath-*.md` that produces a
  diagnosis, review, or recommendation.
- Updating an existing SKILL that emits ad-hoc prose conclusions. Retrofit
  the contract at the end.
- Reviewing SKILL output in a PR and noticing the closing section is not
  the seven-field stanza.

Do NOT use for SKILLs that only produce structured data (benchmark JSON,
test counts, CSV dumps). Those have their own implicit contract (the
schema of the data). The contract is for human-readable triage.

---

## The Output Contract

Every diagnosis/triage/review SKILL ends with, verbatim:

```markdown
## Output contract

- **Problem class**: [category — kernel correctness / perf regression /
  API contract break / KV cache coherence / memory budget / tokenizer
  mismatch / fairness violation / evidence quality / fallback taint /
  flag drift / other]
- **What was checked**: [bulleted list of concrete checks performed, each
  with `file:line` or `<artifact>:<anchor>` reference]
- **Strongest signal**: [the single most diagnostic finding — quoted log
  line, failing assertion, or VTune row — with its location]
- **Current best hypothesis**: [1 sentence, with confidence label —
  `low` / `medium` / `high`]
- **Ruled out**: [bulleted list of hypotheses considered and rejected,
  each with a one-phrase reason. `N/A` permitted only when the finding
  was unambiguous and no alternative was plausible.]
- **Next step**: [one concrete action (file to edit, command to run,
  person to ping), whose]
- **Production risk**: None / Low / Medium / High, with one-sentence
  justification
```

The contract is the last content of the SKILL's output. Nothing follows it
except a trailing newline.

---

## Rules

1. **Every field is mandatory.** An omitted field is a contract violation.
2. **`N/A` is allowed only for "Ruled out".** If a diagnosis is
   unambiguous and no alternative was considered, `N/A` is honest. Using
   `N/A` elsewhere indicates the SKILL skipped a required check.
3. **No new fields.** Subclassing the template is discouraged. Additive
   prose (full repro, extended logs, code fragments) goes ABOVE the
   contract, not inside it.
4. **The contract appears last.** Always. Even if the SKILL produces a
   long report with multiple sections, the stanza is the final block.
5. **Problem class is a closed vocabulary.** Invent new classes only when
   the existing list is inadequate; then propose the addition in this
   SKILL so other SKILLs can use it.
6. **Strongest signal is a quote, not a paraphrase.** Copy the actual log
   line, assertion, or VTune row. Anchor to the file or artifact.
7. **Production risk is one of four words.** `None`, `Low`, `Medium`,
   `High`. Not `N/A`, not `Unknown`, not `TBD`. If risk is genuinely
   unknown, the diagnosis is incomplete and should not emit a contract.

---

## When NOT to use

- Pure data producers (e.g., a SKILL that dumps VTune CSV, a SKILL that
  emits test counts). These have structured output, not diagnosis.
- Tutorial SKILLs (e.g., `laiath-sycl-kernel-dev.md`) that teach a pattern
  rather than produce a finding.
- Build-step SKILLs that just run `cargo build` and return pass/fail.

If the SKILL's output is "here is my conclusion about X and what to do
next", it needs the contract. If the output is "here is the data", it does
not.

---

## Which existing LAIATH SKILLs should retrofit the contract

Existing SKILLs and laiath commands that produce diagnosis and must
retrofit:

- `.claude/commands/laiath/code-review.md` — diff review before merge.

New SKILLs in this batch that already bake in the contract:

- `skills/governance/laiath-evidence-standard.md`
- `skills/governance/laiath-prod-incident-triage.md`
- `skills/test/laiath-fair-benchmark.md`
- `skills/test/laiath-fallback-gate.md`
- `skills/test/laiath-help-flag-validator.md`

---

## Output contract

- **Problem class**: meta — output-format audit
- **What was checked**: [list of SKILLs or commands reviewed for contract
  presence, e.g., `skills/governance/laiath-evidence-standard.md:168-180`]
- **Strongest signal**: [either the SKILL that violates the contract most
  clearly, or the most load-bearing SKILL that correctly implements it]
- **Current best hypothesis**: [1 sentence — e.g., "3 SKILLs need
  retrofit; 7 already conform", with confidence]
- **Ruled out**: [SKILLs reviewed and confirmed not needing the contract
  (pure data producers, tutorials), with why]
- **Next step**: [one concrete edit — e.g., "append contract stanza to
  `code-review.md` at end of file"], whose
- **Production risk**: None / Low / Medium / High, with one-sentence
  justification (contract drift is almost always Low production risk —
  readers still get the finding, just inconsistently formatted)
