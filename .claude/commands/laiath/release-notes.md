---
description: Orchestrate release-notes-wl-analyze and render release_notes.md from per-WL validation JSONs and templates.
---

# Release Notes Generator

Chained-pipeline skill that produces release-ready LAIATH release notes
in two steps:

1. Run the existing `release-notes-wl-analyze` skill against a user-specified directory of
   per-WL validation JSON files to produce `workload_validation_report.md`.
2. Render `release_notes.md` by filling `release-notes-template.md`
   with values extracted from `workload_validation_report.md`.

This skill does NOT re-implement `release-notes-wl-analyze`. It orchestrates it and
transforms its output.

---

## Multi-case WL JSON handling

**As of 2026-05-19**, a single workload (e.g. WL-02) may produce multiple
`WL-02-<case>.json` files (one per pytest case). Both this skill and the
sibling `release-notes-wl-analyze` skill must extract the bare WL prefix from compound
stems before keying any per-WL aggregation:

1. **Helper.** Given a stem like `WL-NN` or `WL-NN-<case>`, return
   `WL-NN`. (Take the stem, split on `-`, join the first 2 components —
   e.g. `WL-02-radix-progression` → `WL-02`.) Call this `wl_prefix(stem)`
   throughout this skill.
2. **Aggregate per WL-prefix.** Multiple cases collapse into one entry
   keyed by `WL-NN`. Each section below documents its own aggregation
   rule (collapse vs fan-out, plus per-column reduction function).
3. **Legacy compatibility.** A bare `WL-NN.json` (no case suffix) is a
   single-element group; the aggregation reduces to the input value.
4. **Cross-WL feature evidence (M1..M6).** Aggregate across **all cases
   of all relevant WLs** — see R-F1 in `.claude/commands/laiath/references/release-notes-step2-rules.md` for the per-feature OR / SUM
   contract.

This rule applies wherever this skill enumerates `WL-{01..08}.json`,
keys per-WL data on a bare `WL-NN`, or checks WL-ID membership.

---

## Usage

```
/laiath:release-notes --json-dir <path> [--out-dir <path>]
```

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--json-dir` | yes | — | Directory containing `_session.json` and per-WL validation logs (legacy `WL-NN.json` and/or 2026-05-19+ multi-case `WL-NN-<case>.json`) |
| `--out-dir` | no | `docs/` | Directory where `workload_validation_report.md` and `release_notes.md` are written |

---

## Step 0: Preflight — audit dependency manifest `[AI]`

Before invoking `release-notes-wl-analyze` (Step 1), run the dependency audit to
confirm none of the upstream docs / templates / schemas this skill
reads from have drifted out of sync since the last release-notes run.

```bash
python .laiath/scripts/audit_release_notes_deps.py
```

Exit code:
- `0` — all dependencies in sync. Proceed to Step 1.
- `1` — at least one dependency check failed. Read the printed FAIL
  rows, decide whether to update the upstream source or to update
  `docs/harness/release-notes-skill-deps.md` to match the new shape, then re-run preflight. **Do not skip
  to Step 1 on FAIL** — a missing template placeholder or a
  schema-field rename will silently produce a broken release-notes
  artifact. The audit catches the drift before it lands in the
  externally-visible release artifact.
- `2` — manifest itself is malformed (missing, unparseable, marker
  mismatch). Repair `docs/harness/release-notes-skill-deps.md` before continuing.

See `docs/harness/release-notes-skill-deps.md` for the
full dependency manifest and audit-marker grammar.

---

## Step 1: Invoke release-notes-wl-analyze `[AI]`

Inputs:
- JSON dir: `<json-dir>` (must contain `_session.json`; per-WL files
  are optional — `WL-NN.json` legacy single-case form and/or
  `WL-NN-<case>.json` 2026-05-19+ multi-case form, see degrade rule
  below)
- Template: `.claude/commands/laiath/wl-report-template.md`

Action:
1. **Input scan.** Enumerate `<json-dir>` **recursively** (ci-reports reorg:
   WL JSON may nest under `<json-dir>/WL/<os>/<report_model>/<report_group>/`
   instead of living flat at `<json-dir>` root — a permanently-archived
   pre-reorg build stays flat, so scanning must match BOTH shapes in the
   same pass, never branch on which is present) and record:
   - `has_session` — whether `_session.json` exists (always flat at
     `<json-dir>` root, unaffected by the reorg).
   - `wl_files` — the list of stems matching `WL-*.json` anywhere under
     `<json-dir>` (excluding `_session`).
   - `present_wl_prefixes` — `{wl_prefix(stem) for stem in wl_files}`
     (de-duplicated; multi-case files collapse to one prefix).
   - `missing_wls` — the sorted list of canonical
     `{WL-01, …, WL-08}` IDs that are NOT in `present_wl_prefixes`
     (e.g., `["WL-05"]`). A WL is considered present if **any** of
     its case files is present.
2. Run the wl-report analysis (the `wl-report` skill is retired; its logic now lives in `.claude/commands/laiath/release-notes-wl-analyze.md`)
   with the JSON files from `<json-dir>` and the template above.
3. Capture the resulting report and write it to
   `<out-dir>/workload_validation_report.md` (renamed from wl-report's default
   `report-{date}.md`).
4. **Inject missing-WL warning into WVR (post-process).** If
   `missing_wls` from sub-step 1 is non-empty, re-open the just-
   written `workload_validation_report.md`, locate the first line
   that begins with `# ` (the H1 title — typically
   `# LAIATH Workload Validation Report`), and insert the warning
   line as a NEW line immediately after it (with one blank line
   preserved before the next section if one was already there).
   Write the file back. See **warning-line spec** below for the
   exact literal. If `missing_wls` is empty, skip this sub-step
   entirely.

**Missing-file rule (REQ-WL-1.1):**

- `_session.json` is REQUIRED. If `has_session` is false (Step 1
  sub-step 1), abort Step 1 with a clear error — the report cannot
  render without session metadata (date, hardware, model, quant,
  git provenance).
- Per-WL files (any of `WL-NN.json` or `WL-NN-<case>.json`) are
  OPTIONAL. A missing per-WL **prefix** (no case files for that WL
  at all) does NOT abort the run. Apply **Shape E** (see Step 2.6
  R-1 in `.claude/commands/laiath/references/release-notes-step2-rules.md`) for each missing WL prefix: every data cell on that row →
  `—`, consistent with wl-report's own PENDING/BLOCKED behavior
  (retired `wl-report` Step 2: *"For PENDING/BLOCKED WLs, all fields
  are null/empty — use `—` in tables"*).

**Warning-line spec (REQ-WL-1.2):** Emit ONE warning line at the
top of `workload_validation_report.md` (immediately below the H1
title, per Action sub-step 4) when `missing_wls` is non-empty. The
line is a literal markdown blockquote — emit it VERBATIM, with NO
surrounding backticks. Exact byte sequence (single ID example):

```text
> ⚠️ Missing per-WL JSONs this run: WL-05
```

Multi-ID example (when two or more WLs are missing) — comma + single
space between IDs, IDs in ascending lexicographic order:

```text
> ⚠️ Missing per-WL JSONs this run: WL-03, WL-06
```

Constraints:

- Leading `>` followed by exactly one space, then `⚠️`, then exactly
  one space, then the literal text `Missing per-WL JSONs this run:`,
  then exactly one space, then the comma-separated WL IDs.
- Do NOT wrap the line in backticks (would render as inline code).
- Do NOT add the warning line to `release_notes.md` — release notes
  are the externally-visible customer artifact and the warning
  belongs in the operator-facing WVR only.
- If `missing_wls` is empty, do NOT emit the warning line at all
  (the WVR's first content line stays the H1 title).

---

## Step 2: Render release_notes.md `[AI]`

1. Read `<out-dir>/workload_validation_report.md` produced in Step 1.
2. Read `.claude/commands/laiath/release-notes-template.md`.
3. Read the LAIATH-source-clone `README.md` (the top-level project
   README — same source clone the orchestrator passes via
   `--add-dir`/`--laiath-source-dir`). Extract two contiguous sections
   verbatim into placeholder values:

   - **`{{WHAT_IT_IS}}`** — body of the README's `## What LAIATH is`
     section. Slice from the line *after* the `## What LAIATH is`
     header up to (but not including) the next H2 (`## ...`) header.
     Preserve all paragraphs, blank lines, bold/italic spans, and
     inline code as-is. Do NOT include the `## What LAIATH is` line
     itself — the template already carries its own `## What it is`
     heading and the placeholder fills only the body. Strip a single
     trailing blank line if present.
   - **`{{INFERENCE_ENGINE_ARCH}}`** — body of the README's
     `## The first engine` section, sliced the same way (after that
     H2, before the next H2). The body includes the ASCII engine
     diagram fenced code block and the bullet list that follows.
     Preserve fenced code blocks and table syntax verbatim. Do NOT
     include the `## The first engine` line — the template already
     carries `### Inference engine` as the heading.

   If `README.md` cannot be read, or either H2 header is missing,
   abort Step 2 with a clear error naming the missing header. Do NOT
   silently substitute placeholder text — a stale or empty
   `## What LAIATH is` / `### Inference engine` body would mislead
   readers of the archived release notes.

   **R-WLI1 — brand-neutral scrub for `{{WHAT_IT_IS}}`.** The README
   serves multiple audiences (internal docs, contributors, AI agents)
   and carries the in-repo brand name `Laiath` plus mixed-case
   capability nouns (`SKILLs library`, `Knowledge Base`, `Claude Code
   lifecycle hooks`). Release notes go to a wider audience for whom
   those terms read as internal jargon. Before substituting
   `{{WHAT_IT_IS}}` into the template, apply these exact string
   replacements **in order** on the sliced body:

   1. `The harness is **Laiath** — a 5-phase state machine` →
      `The harness is a 5-phase state machine`
   2. `a SKILLs library, a Knowledge Base, and Claude Code lifecycle hooks` →
      `a skills library, a knowledge base, and AI-assistant lifecycle hooks`

   These two literal substitutions cover the two paragraphs the
   README's `## What LAIATH is` section currently carries that surface
   internal naming. If either source phrase is absent from the slice
   (README edited to drop the brand naturally), the substitution is a
   no-op — the rule never aborts the run. If new brand-sensitive
   phrases appear in the README and need scrubbing for release notes,
   add new entries here rather than rewriting the README, which serves
   other audiences. The `{{INFERENCE_ENGINE_ARCH}}` slice is NOT
   scrubbed — Architecture is a dev-facing section where internal
   terms are appropriate.

4. Extract the following from `workload_validation_report.md`. All
   per-WL values are read from the WVR's per-WL-prefix row (one row
   per `WL-NN`, already aggregated across cases by wl-report per its
   Step 3 / Step 4 rules). Where the table below names a JSON path
   like `root.tps_max`, that means "the aggregated value for this WL
   prefix" — for legacy single-case WLs this is the bare per-WL JSON
   field; for multi-case WLs this is wl-report's reduction across
   cases (median for tps_median, max for tps_max / TTFT, OR for
   boolean runtime flags, SUM for cumulative counters).

| Release-notes field | Source in workload_validation_report.md |
|---|---|
| Date / `As of` | session.captured_at |
| Branch | session.git_branch |
| Hardware row | session.baseline.hw (device + memory) |
| Model row | session.baseline.model_id |
| Quantization row | session.baseline.quant |
| WL-NN Measured · median tps | per-WL JSON `root.tps_median` → `root.analysis.tps_median` → `—` |
| WL-NN Measured · max tps | per-WL JSON `root.tps_max` → `—` if absent or null |
| WL-NN Measured · util % | computed as `round(tps_max / analysis.roofline_ceiling_tps * 100)` against the **measured-anchored** ceiling (the authoritative one for utilization comparisons); renders `—%` if either input is null, missing, or zero |
| WL-NN Measured · TTFT (TTFT-targeted WLs only) | per-WL JSON `root.ttft_cold_ms` + `root.ttft_warm_ms` → render cold/warm/ratio; `—` if either absent |
| WL-NN Roofline column | renders TWO values: (a) **measured** ceiling = `analysis.roofline_ceiling_tps`; (b) **peak** ceiling = `analysis.roofline_ceiling_peak_tps` (informational, computed by harness as `measured × peak_bw / measured_bw`). Format: `{measured} measured · {peak} peak` (unit `tok/s` lives in the column header, not in the cell). Both `—` if `analysis` block or fields absent. |
| WL-NN Target metric column | derived per **R-9 / R-10 / R-12** (`release-notes-step2-rules.md`; tps clause replaced with `≥ {pct}% of measured roofline` when roofline exists; pct = 80 AR / 70 speculative minus 1 per extra session, max -10, of the tier-penalized roofline per S-311; otherwise unchanged from template). |
| WL-NN State column | derived per **R-11 / R-12** (`release-notes-step2-rules.md`; `Enabled` if `tps_actual ≥ 0.8 × ceiling` when R-10 applies; otherwise `Enabled` if `root.reason` is absent/empty, else `Not enabled — <root.reason>`). Final text is icon-prefixed per **R-I1** (`✅` / `❌` / `⏳`). |
| M1–M6 / A1–A5 State | derived from per-WL `analysis.runtime_features.*` per **R-F1** (`release-notes-step2-rules.md`), with M-column acceptance tests preserved as the gate dimension and icon-prefixed per **R-I1** (`✅` / `⚠️` / `❌` / `⏳`). |
| `{{HW_VALUE}}` | `session.baseline.hw` (verbatim) |
| `{{BW_VALUE}}` | `{bw_achievable} GB/s achievable / {bw_peak} GB/s peak` (first non-null `analysis.roofline_bw_measured_gbps` / `roofline_bw_peak_gbps` across the per-WL JSONs). If either is null/missing across all WLs, render `—` for the whole cell — do NOT half-render. |
| `{{MODEL_VALUE}}` | `session.baseline.model_id` |
| `{{QUANT_VALUE}}` | `session.baseline.quant` |
| `{{WL_STATUS_SUMMARY}}` | computed per **R-S1** (`release-notes-step2-rules.md`) — categorized bullets sourced from WVR Failure Analysis + per-WL final State cells |
| `{{M_FEATURES_SUMMARY}}` | computed per **R-S2** (`release-notes-step2-rules.md`) from final M1–M6 State cells |
| `{{A_FEATURES_SUMMARY}}` | computed per **R-S3** (`release-notes-step2-rules.md`) from final A1–A5 State cells |
| `{{WL_TPS_TREND_CHART}}` | computed per **R-H1** (`release-notes-step2-rules.md`) — pure-ASCII line chart inside an untagged fenced code block across dated run records under `<ci-reports-dir>/wl-history/runs/` |
| `{{WL_TPS_TREND_LEGEND}}` | computed per **R-H2** (`release-notes-step2-rules.md`) — markdown table with one row per tps-targeted WL plus an Average summary row |
| `{{TPS_ROOFLINE_MAX_PCT}}` | computed per **R-A1** (`release-notes-step2-rules.md`) — integer percent, max across all WLs with both `tps_max` and `analysis.roofline_ceiling_tps` non-null |
| `{{ENABLED_SCENARIOS_COUNT}}` + `{{ENABLED_SCENARIOS_LIST}}` | computed per **R-A2** (`release-notes-step2-rules.md`) — count and 2-space-indented bulleted list of Enabled WLs |
| `{{ENABLED_FEATURES_COUNT}}` + `{{ENABLED_FEATURES_LIST}}` | computed per **R-A3** (`release-notes-step2-rules.md`) — count and 2-space-indented bulleted list of Enabled M-features |
| `{{MODEL_DEPLOYMENT_SUMMARY}}` | computed per **R-A4** (`release-notes-step2-rules.md`) — architecture + quant + footprint + hardware class looked up by `session.baseline.model_id` |
| `{{MODELS_SUPPORTED}}` | static content sourced from the README `## Supported hardware & models` table — list of `Model (Architecture, Quantization, Context)` entries |

5. Substitute into the template:
   - Replace `{{WHAT_IT_IS}}` (post-R-WLI1 scrub) and
     `{{INFERENCE_ENGINE_ARCH}}` (no scrub) with the slices from
     Step 2.3.
   - Replace the Announcement-section placeholders
     `{{TPS_ROOFLINE_MAX_PCT}}`, `{{ENABLED_SCENARIOS_COUNT}}`,
     `{{ENABLED_SCENARIOS_LIST}}`, `{{ENABLED_FEATURES_COUNT}}`,
     `{{ENABLED_FEATURES_LIST}}`, `{{MODEL_DEPLOYMENT_SUMMARY}}`,
     and `{{MODELS_SUPPORTED}}` with values per R-A1..R-A4.
   - Fill the per-WL Measured / Roofline / State columns and
     M1–M6 / A1–A5 State cells from the WVR-derived data.
   - Preserve the template's section structure
     (Announcement / What LAIATH is / Status / Metrics / Architecture).
     The Architecture section carries three subsections in order:
     5-phase workflow → Self-auditing state report →
     Evidence Capture.
   - Leave any field that has no data as `—`.
   - Do NOT copy percentages or numbers from sources outside the JSON
     dir or the README slices.

6–8. **Detailed cell, summary, announcement, and metrics rules (`R-1..R-12`, `R-I1`, `R-F1`, `R-S1..R-S3`, `R-A1..R-A4`, `R-H1..R-H2`):** read `.claude/commands/laiath/references/release-notes-step2-rules.md` in full and apply sub-steps 6, 7, and 8 verbatim.

9. Write the result to `<out-dir>/release_notes.md`.

---

## Step 3: Report `[AI]`

Print to terminal:
- Path to `workload_validation_report.md`
- Path to `release_notes.md`
- WL roll-up: `X Enabled / Y Not enabled / Z Pending`
- Any feature row still blank (likely missing acceptance-test data)

---

## Data source reference

See [docs/harness/release-notes-skill-deps.md](../../../docs/harness/release-notes-skill-deps.md)
for the full dependency manifest (sibling skills, runtime data inputs,
knowledge / baseline docs, feature acceptance-test mappings) and the
automated drift-detection audit at
`.laiath/scripts/audit_release_notes_deps.py`.
