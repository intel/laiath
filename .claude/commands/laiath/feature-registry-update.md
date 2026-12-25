---
description: "Interactive or autonomous editor and validator for docs/features/feature-registry.yaml."
---

# feature-registry-update — LAIATH Feature Registry Editor

Edit `docs/features/feature-registry.yaml`. Two modes:

- **Interactive row mode** (`--row <feature_id>` OR no flags) — walk the
  user through one feature row's fields, then validate + render.
- **Autonomous evidence mode** (`--autofill`) — scan the codebase and
  propose `evidence.{code_refs, tests, metrics, log_markers, benchmarks,
  model_docs}` updates for EVERY row with missing fields, surface a
  per-row diff, accept user approval, then validate + render.

This skill ONLY edits the registry yaml and re-runs the audit pipeline.
It does NOT author feature spec docs (`docs/features/<slug>.md`) — the
audit-doc-template should be used for that directly.

## Invocation

```
/laiath:feature-registry-update                          # interactive new-row dialog
/laiath:feature-registry-update --row <feature_id>       # interactive edit existing row
/laiath:feature-registry-update --autofill               # scan + propose evidence updates for all rows
/laiath:feature-registry-update --autofill --apply       # accept all proposals without per-row confirm (use with care)
```

## Mode 1 — Interactive row edit

### Step 1 — Detect operation

If `--row <id>` was passed, load that row. Otherwise, ask:
"Add a new row, or edit an existing one?"

For "edit": list existing `feature_id` values and prompt for selection.

### Step 2 — Walk fields

For a new row, ask one-at-a-time:

1. `feature_id` (kebab-case)
2. `feature_name` (human readable)
3. `category`: `performance` | `memory`
4. `claimed_delivery_level`: `proposed` | `specified` | `implemented` |
   `verified` | `benchmarked` | `production-ready` | `deprecated`
5. `owner` (GitHub handle, prefixed `@`)
6. `tracking_issue` (integer or null)
7. `spec` path (suggest `docs/features/<feature_id>.md`; allow null with
   warning that R1 will FAIL above `proposed`)
8. `next_gate` (one sentence)
9. Evidence — ask if user wants to supply now or skip (skipped → autofill
   mode can run later).

For an existing row, show the current values and ask which fields to
update.

Validate each field against the schema as you go. Refuse invalid enum
values.

### Step 3 — Write yaml

Insert the new row alphabetically by `feature_id` within the row's
`category` group, OR amend the existing row in-place. Preserve the
surrounding yaml formatting (2-space indent, double-quoted dates,
'single-quoted' GitHub handles).

### Step 4 — Validate

```bash
python .laiath/scripts/validate_feature_registry.py --check
```

Surface the validator exit code.

### Step 5 — Hand-off

Print the diff of the changed registry row.

---

## Mode 2 — Autonomous evidence autofill

This mode scans the codebase to fill `evidence.*` arrays on rows where
they are currently empty. It does NOT change `claimed_delivery_level`,
`audit_status`, `owner`, `spec`, or `next_gate` — those require human
judgment.

### Step 1 — Inventory

Parse `docs/features/feature-registry.yaml`. For each row, collect:

- `feature_id`
- `feature_name`
- `spec` path (if non-null)
- Current `evidence.*` arrays
- `status_by_scope[].scope.model/quant/workload` if populated (used as
  search hints)

### Step 2 — Per-row evidence mining

For each row, search the repo using `feature_id` and `feature_name`
keywords. Use the following targeted sources for each evidence kind:

**code_refs**

```bash
# Primary: laiath crate sources matching the feature
Grep pattern "<feature_id_keywords>" --type rust --path "laiath/crates/laiath-*/src/"
# Also try kernel sources for perf features
Grep pattern "<keywords>" --type rust --path "laiath/crates/laiath-kernels/src/"
```

For each candidate file, also try to find a representative line range
(struct definition, primary function). Format candidates as
`path:line_start-line_end`.

**tests**

```bash
# Integration tests
Glob pattern "laiath/crates/laiath-*/tests/*<feature_id_keywords>*.rs"
# Module tests
Grep pattern "fn test_<feature_id_keywords>" --type rust
```

**metrics**

```bash
# Prometheus / counter / gauge symbol references
Grep pattern "<feature_id_keywords>" --path "laiath/crates/laiath-api/src/metrics.rs"
```

**log_markers**

Read the spec doc (if any) and look for fenced `markers:` blocks or
`§5 markers` patterns. Cross-reference any markers found against
kernel-marker patterns under `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md`.

**benchmarks**

```bash
# Measured: latest wl-status run that touches the feature
Glob pattern "history/wl-status/runs/*.json"
# Roofline: dedicated reports under docs/models/<model>/roofline/
Glob pattern "docs/models/*/roofline/*<feature_id_keywords>*.md"
```

**model_docs**

```bash
# Per-model requirement docs that cite the feature
Grep pattern "<feature_id>|<feature_name>" --path "docs/models/" --type md
```

### Step 3 — Propose per-row diff

For each row with ≥1 candidate found, render a diff:

```
=== feature_id: <id> ===
proposed evidence updates:
  code_refs (was: []):
    + laiath/crates/laiath-engine-base/src/<...>:NN-MM
    + laiath/crates/laiath-kernels/src/<...>:NN
  tests (was: []):
    + laiath/crates/laiath-engine-base/tests/<...>.rs
  log_markers (was: []):
    + <marker-id> (sourced from docs/features/<spec>.md §5)
  benchmarks (was: []):
    + history/wl-status/runs/2026-05-19-<...>.json    # confidence=measured
```

For rows with no candidates found, surface as `no-evidence-candidates`
and remind user to author the spec doc or fill manually.

### Step 4 — Accept

If `--apply` was passed, apply all proposals automatically.

Otherwise, walk row-by-row and ask `accept | modify | skip` per row.
For `modify`, allow user to pick a subset of the proposed entries.

### Step 5 — Edit yaml

Apply accepted updates to `docs/features/feature-registry.yaml`. For
arrays that were previously empty, replace `[]` with the new array
(2-space indent). For arrays that had entries, append (do not replace)
to avoid losing prior manual entries.

### Step 6 — Validate

```bash
python .laiath/scripts/validate_feature_registry.py --check
```

Surface before/after PASS/FAIL/UNV deltas. The goal is FAIL → PASS
migrations as missing evidence gets filled.

### Step 7 — Hand-off summary

Print:

```
Autofill summary
  rows scanned:        23
  rows with candidates: N
  rows updated:         M
  evidence entries added:
    code_refs:    P
    tests:        Q
    log_markers:  R
    benchmarks:   S
  audit delta: PASS X -> X', FAIL Y -> Y', UNV Z -> Z'
```

Suggest manual review of any row where the autofill picked obviously
wrong candidates (e.g. unrelated grep hit on the feature name).

---

## When to use this skill

- **Interactive mode**: when adding a new feature or correcting one
  row's metadata.
- **Autofill mode**: after a code refactor that moved file paths, after
  shipping new tests, or when the registry's evidence arrays have drifted
  out of date with the codebase.

## Safety

- Always run validator + render after edits. Surface FAIL findings to
  the user before claiming success.
- Never silently overwrite manually-authored evidence entries — append
  only.
- Never modify `claimed_delivery_level` / `audit_status` / `owner` /
  `spec` automatically. Those are human-judgment fields.
- Refuse to run if the working tree has uncommitted changes to
  `docs/features/feature-registry.yaml` (avoid clobbering in-progress
  manual edits). Prompt the user to commit or stash first.
