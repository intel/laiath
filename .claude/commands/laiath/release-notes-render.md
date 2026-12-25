---
description: "Step 4 of release-notes pipeline: render release_notes.md and status.md from WVR, per-WL JSONs, plans, and README slices."
---

# Release-notes Renderer (Step 4)

> Part of the release-notes pipeline (PRD #390).
> Parallel suite under `.claude/commands/laiath/release-notes-*.md`.
> The legacy `/laiath:release-notes` entrypoint is NOT touched.
> `.claude/commands/laiath/release-notes-template.md` and `release-notes-status-template.md` are **UNCHANGED**; this skill substitutes their placeholders.

This skill is step 4 of 4. Detailed per-WL metric selection, roofline anchors, `{{TC_RELEASE_HIGHLIGHTS}}` framing rules, worked examples, and WL-08 v1.0.0 fallback placeholders live in `.claude/commands/laiath/references/release-notes-render-rules.md`.

---

## Usage and Preconditions

Invoked by `/laiath:release-notes-pipeline` (CLI flag `--laiath-source-dir DIR`, default `.`) or standalone:

```
Inputs:
  <run>/workload_validation_report.md     (required)
  <run>/runs/WL-*.json                    (required, >= 1 file; ordered by plans/_index.json or lexical sort)
  <run>/runs/_session.json                (required)
  (optional) <run>/plans/_index.json + <run>/plans/<wl_id>.plan.json
  <laiath-source-dir>/README.md
  .claude/commands/laiath/release-notes-template.md         (UNCHANGED)
  .claude/commands/laiath/release-notes-status-template.md  (UNCHANGED)

Outputs:
  <run>/release_notes.md   (human-facing announcement; links relatively to status.md)
  <run>/status.md          (workload status table + M1-M6 / A1-A5 feature tables)
```

---

## Cross-read per-WL fields

From `<run>/runs/<wl_id>.json`:
- `tps_max`, `tps_median`, `tps_min`, `tps_per_iter`, `ttft_median_ms`, `ttft_max_ms`, `reason`
- `ttft_cold_ms`, `ttft_warm_ms`, `ttft_ratio` (cache-shape); `per_session_tps` (concurrency-shape)
- `ttft_turn1_median_ms`, `ttft_turnN_median_ms`, `turns_design`, `per_iter_turns` (multi-turn WLs)
- `paired_boost_synth[]` (`{sub_case, result: {criterion_text, kind: "paired_mode_boost", actual, threshold, status}}` — prefer `result.actual` over recomputing boost ratios)
- `analysis.{roofline_ceiling_tps, roofline_ceiling_peak_tps, roofline_utilization_anchor_tps, roofline_utilization_pct, tps_threshold, tps_vs_threshold, feature_gates.*, runtime_features.*, memory_peak_gb}`

From `<run>/plans/<wl_id>.plan.json`:
- `tc_release.{title, purpose, reported_metric, pass_criteria_table}` and `memory_footprint`.

---

## README slices, Trend suppression, and A1-A5 rows

| Placeholder | `<laiath-source-dir>/README.md` anchor | Slice rule |
|---|---|---|
| `{{WHAT_IT_IS}}` | `## What LAIATH is` | Section body up to next `## `; apply R-WLI1 brand-neutral scrub (`Laiath` -> `"harness"`, `"SKILLs library"` -> `"skills library"`). |
| `{{INFERENCE_ENGINE_ARCH}}` | `## The first engine` | Section body up to next `## `; NOT scrubbed (dev-facing). |
| `{{MODELS_SUPPORTED}}` | `## Supported hardware & models` | One-line summary; fallback: `_session.json.baseline.model_id + " " + baseline.quant` verbatim. |

Missing README slices log to stderr and fall back to `-`.

- **Trend-chart suppression:** `{{WL_TPS_TREND_CHART}}` renders verbatim as `_Trend chart suppressed: fewer than 2 dated runs available under <ci-reports-dir>/wl-history/runs/ for the current model + hw._` and `{{WL_TPS_TREND_LEGEND}}` renders as empty string.
- **A1-A5 rows:** Every A-table A1-A5 cell renders as `⏳ -` (`U+23F3` hourglass + `-` per R-I1).
- **Core placeholders:** `{{TPS_ROOFLINE_MAX_PCT}}` (R-A1), `{{ENABLED_SCENARIOS_COUNT}}` / `{{ENABLED_SCENARIOS_LIST}}` (R-A2), `{{ENABLED_FEATURES_COUNT}}` / `{{ENABLED_FEATURES_LIST}}` (R-A3), `{{MODEL_DEPLOYMENT_SUMMARY}}` (R-A4), and `{{MODEL_VALUE}}` / `{{QUANT_VALUE}}` / `{{HW_VALUE}}` / `{{BW_VALUE}}` from `_session.json.baseline.*` (`105 / 135` GB/s).
- **Highlights & WL-08 headline placeholders:** Read `.claude/commands/laiath/references/release-notes-render-rules.md` for `{{TC_RELEASE_HIGHLIGHTS}}` rules (3–7 theme bullets, workload/feature human names, achievement framing with zero pass/fail tokens, MTP-on `@105` roofline denominator) and WL-08 v1.0.0 placeholder mappings.

---

## Acceptance test

- `<run>/release_notes.md` and `<run>/status.md` have zero unreplaced `{{...}}` tokens and carry the verbatim trend-chart suppression sentence.
- `{{TC_RELEASE_HIGHLIGHTS}}` renders 1–7 `- **<headline>** — <prose>.` bullets with `>= 1` numeric citation per bullet, human workload/feature names, no pass/fail tokens, and (in WL-08-only mode) both the radix hit/miss boost ratio (`N.NN×`) and B=2 decode TPS (system + per-session).
