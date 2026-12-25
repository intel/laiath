---
description: "Step 1 of release-notes pipeline: parse workloads/def/wl-*.md into per-WL plans, JSON skeletons, and session manifest."
---

# Release-notes Case Generator (Step 1)

> Part of the release-notes pipeline (PRD #390).
> Parallel suite under `.claude/commands/laiath/release-notes-*.md`.
> The legacy `/laiath:release-notes` entrypoint is NOT touched.

This skill is step 1 of 4. It discovers `workloads/def/wl-*.md`, parses MD-derivable metadata and `TC-release` test cases, and writes per-run scaffolding into `<out-root>/<YYYYMMDD-HHMMSS>/`. Detailed MD cell parsers, WL-04/06/07/08 overrides, MTP-aware prompt synthesis, and pass-criteria classification live in `.claude/commands/laiath/references/release-notes-wl-case-gen-templates.md`.

---

## Usage

```bash
python skills/release-notes/scripts/case_gen.py \
  [--out-root .run/release-notes] \
  [--server-url http://localhost:8080] \
  [--iters 3] \
  [--run-id YYYYMMDD-HHMMSS]
```

| Argument | Required | Default | Description |
|---|---|---|---|
| `--out-root` | no | `.run/release-notes` | Root for the per-run timestamped folder. |
| `--server-url` | no | -- | Recorded into `_session.json.server.base_url`; not contacted in step 1. |
| `--iters` | no | `3` | Default iter count (`iters_override=1` auto-set when `input_tokens_design >= 16384` or `concurrency_design >= 4`). |
| `--run-id` | no | wall-clock `YYYYMMDD-HHMMSS` | Override run-id (for tests). |

---

## Inputs, WL Discovery, and Outputs

- **Sole input:** `sorted(glob.glob('workloads/def/wl-*.md'))` (sibling `.json` files under `workloads/def/` are ignored).
- **Discovery & skip list:** Normalizes frontmatter `wl_id` (or filename) to `WL-NN`. Excludes `_SKIP_WL_IDS` (`{"WL-01","WL-02","WL-03","WL-04","WL-05","WL-06","WL-07","WL-11"}` — default pipeline surfaces the WL-08 2×32K full-stack release headline; skips are logged to `case-gen.log`). Empty surviving `_index.json` is a hard abort.

| Output path | Contents |
|---|---|
| `<run>/plans/_index.json` | `{wl_id, md_path, plan_path, run_json_path, target_api}` per discovered WL. |
| `<run>/plans/<wl_id>.plan.json` | `target_api` (`"anthropic"` iff `wl_name` matches `\bcoding\b`, else `"openai"`), `endpoint_path`, `messages[]`, `system` (Anthropic only), `max_tokens`, `temperature`, `iters`, `shape`, `cache_profile`, `concurrency_design`, `memory_footprint`, `capacity_blocked`, `capacity_blocked_reason`, `tc_release`, `advanced_features[]`, `engine_config`, and `test_cases[]` (`TC-release` only). |
| `<run>/runs/<wl_id>.json` | Full Section 4 skeleton (`analysis.*` populated, runtime fields null/0/false/[], or `status: "BLOCKED"` when `memory_footprint.headroom_gb < 0`). |
| `<run>/runs/_session.json` | Session manifest (`baseline.quant` = primary quant across discovered WLs, `Q4_K_M` tie-breaker). |
| `<run>/logs/case-gen.log` | Parse warnings, skip-list entries, and dropped non-`TC-release` TC counts. |

---

## Key Rules Summary

- **Macro filter:** Only `tc_id.casefold() == "tc-release"` lands in `plan["test_cases"]` (retired keys `required_features`, `deferred_test_cases`, `skipped_test_cases` are omitted).
- **Roofline scaling:** `roofline_ceiling_peak_tps` = 135 GB/s MD AR-baseline value; `roofline_ceiling_tps = round(peak * 105 / 135, 1)` (0 sentinel if absent).
- **Sub-case expansion & overrides:** Full cartesian expansion over `input_tokens`, `output_tokens`, `temperature`, except Round 5 per-WL overrides (WL-04 AR skip, WL-06 sequenced cold/cache_hit, WL-07 4×8K hit/miss, WL-08 2×32K hit/miss + `"Turbo Quant"` injection) documented in `.claude/commands/laiath/references/release-notes-wl-case-gen-templates.md`.

---

## Acceptance test

1. Every `<run>/runs/<wl_id>.json` deserializes with full `analysis.*` skeleton and scaled `roofline_ceiling_tps`.
2. Every `<run>/plans/<wl_id>.plan.json` has `<= 1` `TC-release` entry in `test_cases[]`, valid `criteria[]` and `sub_cases[]`, Anthropic `system` lifted out of `messages[]` (and absent on OpenAI WLs), mirrored `memory_footprint` and `tc_release`, and zero legacy `required_features` / `deferred_test_cases` / `skipped_test_cases` keys or probe-placeholder prompts.
