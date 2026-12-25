---
type: reference
---
# Claim entry example

One worked claim entry for a claim batch; see the canonical specification in
[docs/harness/claim-authoring-unified.md](claim-authoring-unified.md). Every author (including `plan` and
`main`) writes 1 to 3 entries per batch to `.laiath/tasks/<task>/claims/<agent>-<slug>.yaml` (where
`<agent>` is your own agent type, or `main` for the main thread) and calls
`Agent(subagent_type="claim-audit-dispatcher", description="claim-audit batch",
prompt="CLAIMS-YAML: .laiath/tasks/<task>/claims/<agent>-<slug>.yaml")`. The old "T4" tag meant the per-batch claim file
(used in earlier harness notes). The hook assigns `claim_id`, atomically stamps
`claim_id: c<n>` into the YAML file, and rewrites `updatedInput.prompt` in one call without a step-1
deny — so a new entry carries no `claim_id` field and the author never invents one. After registration,
read the stamped `claim_id` from your YAML file, from the `additionalContext` `label -> c<n>` lines,
or with `python .laiath/scripts/claim_funnel.py ids <task>`.

Here is the YAML form (`.laiath/tasks/<task>/claims/<agent>-<slug>.yaml`, one-line scalars + `evidence` list, keys in any order):

```yaml
claims:
  - label: "tier0 sweep green at abc1234"
    claim: "The tier0 sweep passed at commit abc1234: 12 of 12 cases PASS, so the tokenizer change does not regress the chat template cases."
    claim_kind: verification_result
    criticality: routine
    irreversible_downstream: false
    downstream_agent: check
    evidence:
      - "cmd: python3 .laiath/scripts/validation_status.py run .laiath/tasks/example --tier tier0"
      - ".laiath/scripts/validation_status.py"
```

The underlying entry schema as one bare JSON array (no wrapper object, no surrounding prose inside the array; authors still write the YAML file above and register via `CLAIMS-YAML:`).
Here it holds one entry:

```json
[
  {
    "claim": "The tier0 sweep passed at commit abc1234: 12 of 12 cases PASS, so the tokenizer change does not regress the chat template cases.",
    "label": "tier0 sweep green at abc1234",
    "claim_kind": "verification_result",
    "criticality": "routine",
    "irreversible_downstream": false,
    "downstream_agent": "check",
    "evidence": [
      "cmd: python3 .laiath/scripts/validation_status.py run .laiath/tasks/example --tier tier0",
      ".laiath/scripts/validation_status.py"
    ]
  }
]
```

## Fields

Required fields: `claim`, `label`, `claim_kind`, `criticality`, `irreversible_downstream`,
`downstream_agent` and `evidence`. Optional fields: `claim_id`, `supersedes`, `ext_ref`,
`reason_pass_wrong`, `amendment`, `withdraw`, and `covers_wp` (only with `downstream_agent: implement`).

- `claim_kind` is one of `root_cause`, `design_premise`, `verification_result` or `other`.
- `criticality` is `critical` or `routine`.
- `irreversible_downstream` is `true` or `false`.
- `downstream_agent: none` is the value for a claim with no downstream agent; `null` or an absent field is
  refused at registration (`_claim_schema.py` accepts only `none` or a `downstream_known` value).
- The same claim text with another `downstream_agent` is a separate claim; re-sending your own identical
  entry (or main re-sending it) returns its id instead of a `duplicate` refusal.
- `evidence` is a list of strings; each item either starts with `cmd:` followed by the command that was run,
  or names a path in the repo that exists, optionally followed by `:<line>`. An item that is neither is
  rejected, and a path that does not exist yet supports no claim. Evidence is a repo-relative path; a
  reference checkout outside the repo is cited by its repo path, or copied under the task dir.
- A `cmd:` evidence item that searches task-folder files (`.laiath/tasks/<task>/wp/`, `claims/`, `scope/`) uses
  `grep -rn`, because those paths are untracked and `git grep` returns empty output there by design; an empty
  result is not proof of absence.
- `amendment` (when revising an existing claim): an amendment entry MUST still carry all 7 required fields
  (`claim`, `label` matching the existing claim, `claim_kind`, `criticality`, `irreversible_downstream`,
  `downstream_agent`, `evidence`) plus `claim_id` (e.g. `"c1"`) and `amendment`. Write `amendment` as a block
  mapping: `amendment:` then an indented `reason: "<non-blank why>"` and an optional `addresses:` list of finding ids.
  A one-line flow mapping `amendment: {reason: "...", addresses: [f1]}` is read like its block form
  (the `amendment`/`withdraw` flow-mapping branch of `_claim_register.py`, which calls `_parse_inline_map`); a nested or unclosed flow mapping is refused. Partial objects carrying only changed fields are rejected (`entry`).

- A `cmd:` evidence item must not name `.laiath/.claim-ledger` or task output paths: the reviewer seat cannot read them. Cite a repo file instead.
- Except for `amendment` and `withdraw`, a field value is a one-line scalar or a block structure; a flow mapping value (`{`) is refused (`_claim_register.py:315`). Write a mapping as a block mapping: the key, then indented `key: value` lines.

## Caps

- `claim` is at most 1200 characters and does not start with `<`.
- `label` is at most 400 characters and does not look like a bare id (`c` plus digits).
- Each evidence item is at most 400 characters, and an entry holds at most 8 evidence items.
- A batch holds at most 3 claims per batch.

The caps and the evidence grammar come from `.claude/hooks/_claim_schema.py` (`_evidence_problems`)
and `.claude/hooks/claim_schema.json`; when they change, this file changes to match.
