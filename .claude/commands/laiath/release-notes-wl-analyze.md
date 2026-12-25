---
description: "Step 3 release-notes pipeline analyzer for workload metrics and KV/state reuse diagnostics."
---

# Release-notes WL Analyzer (Step 3)

> **⚠️ ABI v0.7 cleanup (2026-05-30).** Any references below to
> `tier3_*` "legacy SSD-tier counters", `m1_stored_tiers`, or
> `session_key()` as cache-related diagnostic points are OBSOLETE.
> The session-level USM↔SSD tier cache was removed; only `m1_hit_tier`,
> `m1_state_tier` and `m2_radix_*` survive on the wire. `m1_hit_tier` = source tier of the reused KV entry; `m1_state_tier` = source tier of the reused aux state (GDN snapshot / Gemma4 SWA window). Tier codes 0/4/5/6: 0 or None = no reuse, 4 = GPU, 5 = host RAM, 6 = NVMe (1-3 reserved); both are nonzero only on real reuse. "No such state" vs "not reused": `mem_gdn_state_mb > 0` or arch gemma4.
> This skill needs a sweep to drop the dead diagnostics.

> Part of the release-notes pipeline (PRD #390).
> Parallel suite under `.claude/commands/laiath/release-notes-*.md`.
> The legacy `/laiath:release-notes` entrypoint is NOT touched.

> **Parity anchor (historical).** This skill inlines the analysis logic
> that originally lived in `.claude/commands/laiath/wl-report.md`
> (Steps 1-6); that source skill has since been removed as its logic was
> fully absorbed here. See PRD #390 for the original rationale (isolation
> of the retired skill).

This skill is step 3 of 4. It reads `<run>/runs/_session.json` and the
glob `<run>/runs/WL-*.json` (excluding `_session.json`), inlines the
wl-report Steps 1-6 analysis logic against those JSONs, and writes
`<run>/workload_validation_report.md`.

---

## Usage

The skill is invoked by the orchestrator
(`/laiath:release-notes-pipeline`). For ad-hoc invocation:

```
Inputs:
  <run>/runs/_session.json
  <run>/runs/WL-*.json
  .claude/commands/laiath/wl-report-template.md
  (optional) <run>/plans/_index.json  -- canonical ordering

Outputs:
  <run>/workload_validation_report.md
```

---

## Step 1: Parse session and environment `[AI]`

Read `<run>/runs/_session.json` (NOT `<ci-reports-dir>/wl-history/runs/_session.json`):

- `server.model_id` -> `{{MODEL_ID}}`
- `baseline.quant` -> `{{QUANT}}`
- `baseline.hw` -> parse into `{{GPU_NAME}}` and `{{GPU_MEM_MB}}`. Format
  is typically `"Intel Arc (Panther Lake, 32 GB UMA)"`. Extract device
  name before the parenthesis; extract memory number from inside.
- `git_sha`, `git_branch` -> `{{GIT_SHA}}`, `{{GIT_BRANCH}}`
- `captured_at` -> `{{DATE}}`

Fill the build command from `laiath/README.md` or the current Cargo
feature set.

**`model_id` divergence policy (plan Section 5 R2-03)**: when
`server.model_id` (step-2 fill from the `/v1/models` probe) differs
from `baseline.model_id` (step-1 MD-derived), prefer `server.model_id`
for `{{MODEL_ID}}` and surface the divergence in a footnote.

---

## Step 2: Parse WL result JSONs `[AI]`

Iterate `<run>/runs/WL-*.json` (the dynamic glob result, NOT a
hard-coded `WL-{01..10}` literal loop). If `<run>/plans/_index.json`
is present, use it for canonical WL ordering; otherwise lexical-sort
the glob.

For each per-WL JSON, extract:

```
status              := root.status (PASS | FAIL | PENDING | BLOCKED)
                       -- step-2 emits PASS / FAIL / PENDING after a
                       successful (or partially-successful) dispatch.
                       BLOCKED is set by step-1 (case-gen capacity
                       gate, see release-notes-wl-case-gen.md
                       § Capacity-blocked guard) and propagated by
                       step-2's short-circuit when
                       `plan.capacity_blocked == True`. `XFAIL` is a
                       reserved label not currently emitted. Derive
                       verdict from numeric fields if status is
                       absent.

                       BLOCKED WLs carry root.failures[] entries of
                       type `capacity_blocked` with target_gb,
                       uma_capacity_gb, and headroom_gb. The Failure
                       Analysis section (Step 5 below) MUST surface
                       BLOCKED rows with the MD's "NOT_VIABLE"
                       prediction directly — no per-iter telemetry
                       to summarize because no iter ran.
tps_median          := root.tps_median
tps_per_iter        := root.tps_per_iter  -- Round 5+ raw per-iter decode_tps list (List[float]); the renderer drops [0] (cold-start) and takes max() for the warmed-up peak. Analyzers can ignore it -- the median/min/max derived from this list already live at root.tps_*.
ttft_median_ms      := root.ttft_median_ms
ttft_max_ms         := root.ttft_max_ms
turns_completed     := root.turns_completed
failures            := root.failures[]
sub_case_results    := root.sub_case_results[]
paired_boost_synth  := root.paired_boost_synth[]   -- Round 6+ synthetic
                       criterion results emitted by the runner's
                       paired-mode boost analyzer when a TC-Release
                       headline is shaped as cross-arm boost (WL-07
                       hit/miss), multi-turn radix benefit (WL-04
                       cold→warm turn1 ratio), or cache-shape benefit
                       (WL-03 / WL-06 cold/warm ttft ratio). Each
                       entry is `{sub_case, result: {criterion_text,
                       kind: "paired_mode_boost", actual, threshold,
                       status: pass|fail}}`. Analyzers MAY surface
                       these alongside per-sub_case criteria_results
                       in the Capability Matrix; the runner has
                       already updated criteria_summary +
                       sub_case_status to reflect them.
```

The `failures[]` array carries three failure types beyond the legacy
`iter_error` / `outer_exception` / `build_flag_missing` /
`capacity_blocked` set, all introduced by the Required-feature gate
in `release-notes-wl-run.md` § Required-feature gate:

- `feature_required_but_inactive` — `f["feature"]` (single feature
  name); engine has the codepath but didn't fire on this run.
- `feature_required_but_unimplemented` — `f["feature"]`; engine has
  no codepath today (e.g. WL-06 sparse attention).
- `feature_combination_unsupported` — `f["features"]` (list of two
  feature names); engine architectural conflict (today only
  MTP+Grammar via `state.rs:1037`'s `!needs_grammar` gate).

Analyzers building the Failure Analysis section (Step 5) SHOULD
distinguish these from `iter_error` (transport failure) when
suggesting remediation — `_unimplemented` says "spec mismatch",
`_combination_unsupported` says "architectural conflict",
`_inactive` says "config / wiring problem".

`pass_criteria_table.rows[]` (mirrored at `analysis.tc_release` from
step 1) MAY carry a `skip_run: true` annotation (Round 5+) indicating
a static-target reference row with no live measurement. Analyzers
should treat these rows as informational only -- they do NOT carry
a `sub_case_results[]` entry and the renderer reads their target
value verbatim from the table cell.

From `root.analysis`:

```
canonical_quant     := analysis.canonical_quant
model_actual        := analysis.model_actual
tps_threshold       := analysis.tps_threshold  -- step-1 MD-derived (plan Section 3.3 / Section 6); NOT _session.json.baseline.wl_thresholds (which we omit)
roofline_ceiling    := analysis.roofline_ceiling_tps
roofline_util_pct   := analysis.roofline_utilization_pct
```

From `root.analysis.runtime_features` (or `_raw_metrics.features`):

```
m1_hit_tier             := runtime_features.m1_hit_tier       (null/0 | 4 | 5 | 6)
m1_stored_tiers         := runtime_features.m1_stored_tiers   ([] | [2,3])
m3_batched_gpu          := runtime_features.m3_batched_gpu    (bool)
m5_mtp_drafted          := runtime_features.m5_mtp_drafted    (null | u32)
m5_mtp_accepted         := runtime_features.m5_mtp_accepted   (null | u32)
m6_grammar_active       := runtime_features.m6_grammar_active (bool)
m6_grammar_constrained  := runtime_features.m6_grammar_constrained (u32)
```

**Aggregation semantics**: `runtime_features` is the SUM/OR/UNION/MAX
fold of every iter's per-iter `laiath_metrics.features` block, NOT
the last iter's snapshot (see `release-notes-wl-run.md`
§ Cross-iter feature aggregation for the per-key rules). For a 3-iter
WL where iter 0 is a tier-1/2 cache MISS (MTP fires) and iter 1+ are
cache HITs (MTP slot released, counters return 0), `m5_mtp_drafted`
is the SUM across all three iters — preserving the cold-iter
telemetry the previous "last wins" merge would have wiped.

From `root.analysis._raw_metrics`:

```
actual_prefill_tokens := _raw_metrics.actual_prefill_tokens
prompt_tokens         := _raw_metrics.prompt_tokens
```

For Shape-E (step-2 never reached) or PENDING / BLOCKED WLs, all
fields are null/empty -- use `-` in tables.

---

## Step 3: Build Capability Matrix rows `[AI]`

For each WL, construct one row of the Capability Matrix table.

**Quality column** -- derived from `sub_case_results`:

- All sub-cases pass: `OK N/N sub-cases pass`
- Some fail with known reasons: describe the failure concisely
- PENDING / BLOCKED: `? PENDING` or `? BLOCKED`

**Performance column** -- compare `tps_median` against `tps_threshold`:

- `tps >= threshold`: `OK {tps} tok/s >= {threshold} floor ({util}% roofline)`
- `tps < threshold`: `FAIL {tps} < {threshold} floor ({util}% roofline)`
- For TTFT targets: compare `ttft_max_ms` against the baseline ceiling.

**Key Metrics column** -- the primary metric from Performance Target
Derivation:

- AR baseline / single-turn: `{tps} tok/s decode`
- RAG / cache-hit: `{tps} tok/s decode, warm-prefix TTFT {Y}ms`
- Coding (WL-04): `{tps} tok/s, TTFT max {X}ms, tool-call S1/S3/S4 status`
- Cache-hit latency (WL-06): `cache-hit TTFT {Y}ms (vs {X}ms cold, {ratio}x speedup)`
- Concurrency (WL-07): per-session tok/s breakdown at N=concurrency

**Active Features column** -- from `runtime_features`:

- M1: `M1 KV Cache` if stored or hit; `(ssd-hit)` suffix when
  `m1_hit_tier` is 6 (NVMe source tier)
- M6: `M6 Grammar (active, N constrained)` when `m6_grammar_active`
- Others only if non-default (`m3=true`, `m5 != null`)
- `(none)` if nothing fires

**Outlook column** -- which features would help the WL pass; format
`+MX Short Name: reason`. Reference the Performance Target Derivation
table for what's needed.

---

## Step 4: Build Feature Trace rows `[AI]`

For each WL, construct one row of the Feature Trace table.

**M1 KV Cache** -- combine hit and store into one cell. Cache hierarchy
on Intel iGPU with USM is Tier 1 = USM (DDR, no CPU/GPU copy) +
Tier 2 = SSD spillover. `m1_hit_tier` = source tier of the reused KV entry; `m1_state_tier` = source tier of the reused aux state (GDN snapshot / Gemma4 SWA window). Tier codes 0/4/5/6: 0 or None = no reuse, 4 = GPU, 5 = host RAM, 6 = NVMe (1-3 reserved); both are nonzero only on real reuse. "No such state" vs "not reused": `mem_gdn_state_mb > 0` or arch gemma4. Legacy `tier3_*` field names are obsolete:

- miss + stored: `miss->stored[1,2]`
- ssd hit + stored: `ssd-hit->stored[1,2]`
- miss + not stored: `miss, not stored`
- no data: `(no data)`

**M2 Prefix** -- `actual_prefill_tokens / prompt_tokens (%)`:

- Equal: `N/N (100%)` (no prefix reuse)
- Less: `M/N (X%)` (partial reuse)

**M3 Batch** -- direct bool from `m3_batched_gpu`.

**M5 MTP** -- from `m5_mtp_drafted`:

- null: `null` (MTP disabled)
- 0: `0/0` (MTP active but no drafts)
- N/M: `N drafted, M accepted (X%)`

**M6 Grammar** -- combine active + constrained:

- false: `false`
- true + 0: `active, 0 constrained`
- true + N: `active, N constrained`

---

## Step 5: Failure Analysis -- deep debug `[AI]`

**This is the most important step.** For each WL with failures, generate
a detailed analysis section. Do NOT write generic descriptions. Read
the actual code paths, trace data flow from request to failure point,
identify file:line, and distinguish between code bug, missing feature,
model precision limit, and test fixture issue.

The no-data fallback (`"(no data)"`) handles Shape-E skeletons that
never received step-2 runtime fields. PENDING / BLOCKED WLs and
Shape-E rows render as `-` per the wl-report rule (retired skill).

Required analysis structure per failed WL:

```markdown
#### WL-XX: {one-line symptom}

**Symptom:** {what the test reported}

**Observed data:**
- {extract from JSON: prompt_tokens, completion_tokens, tps, ttft, finish_reason}
- {per-sub-case breakdown if multi-sub-case}

**Code trace:** (read the actual code)
1. {which runner ran this WL}
2. {what API request was sent} (messages, tools, tool_choice, max_tokens)
3. {what the server received} (engine.rs: which code path)
4. {where the failure happened} (specific line in engine.rs or runner)

**Root cause:** {one of}
- BUG: {description} @ {file:line} -- needs fix
- MISSING_FEATURE: {MX} not implemented -- {what would change}
- MODEL_PRECISION: Q4_0 limitation @ {context} -- verified by {evidence}
- FIXTURE: test definition issue -- {what is wrong in the JSON}

**Action:** {concrete next step: fix code, change fixture, re-run with different config}
```

Code paths to check follow the same matrix as the retired wl-report skill:

- **Empty response (completion_tokens=0)**: engine.rs sample() / NaN
  sanitization at 1696-1699; `seen_think_end` state; cache hit path;
  anti_cache prefix in single_turn.py.
- **Tool calls not produced**: `tool_choice` value; `build_grammar_session()`
  at 1806-1892; Router at 1625-1642; `QwenXmlToolCallParser::feed()`.
- **finish_reason=length**: `max_tokens`; thinking-token budget; grammar loop.
- **Performance below threshold**: M1 cache hit + SSD latency; M3
  serialization; prefill cost; decode_tps vs roofline_ceiling_tps.
- **Cache-related failures**: `m1_stored_tiers` empty; `session_key()`
  hash; cache hit rejection at 590 / 597+; F16 roundtrip at
  cache.rs:410.

---

## Step 6: Assemble report `[AI]`

1. Read `.claude/commands/laiath/wl-report-template.md` (UNCHANGED;
   single source of placeholder names).
2. Replace all `{{PLACEHOLDER}}` tokens with computed values.
3. Write output to `<run>/workload_validation_report.md`.
4. Print summary to terminal:
   - Total WLs: X PASS / Y FAIL / Z PENDING / W BLOCKED
   - Bugs found: list of BUG-type root causes
   - Missing features blocking WLs: list of MX features
   - Report path

---

## Data source reference

| Data | Source File | Key Fields |
|------|-----------|------------|
| Session info | `<run>/runs/_session.json` (pipeline's own; NOT `<ci-reports-dir>/wl-history/...`) | model_id, baseline, git_sha |
| WL results | `<run>/runs/WL-*.json` (dynamic glob) | status, tps, ttft, runtime_features, failures |
| Threshold | `<run>/runs/<wl_id>.json` `analysis.tps_threshold` (step-1 MD-derived) | NOT `_session.json.baseline.wl_thresholds` |
| Workload definitions | `workloads/def/wl-NN-*.md` | Step 1 already consumed; not re-read here |
| Feature detection | `laiath/crates/laiath-api/src/engine.rs` | `FeatureTrace` struct |
| Grammar build | `laiath/crates/laiath-engine/src/state.rs` | `build_grammar_session()` |
| Tool call parsing | `laiath/crates/laiath-api/src/tool_parser/qwen_xml.rs` | `QwenXmlToolCallParser` |
| Chat template | `laiath/crates/laiath-model/src/chat_template.rs`, `jinja_render.rs` | chat-template render (search by symbol `apply_chatml`) |

---

## Acceptance test

For an input WVR generated against an equivalent set of WL JSONs in
`<ci-reports-dir>/wl-history/runs/`, the `<run>/workload_validation_report.md`
produced here is structurally identical (same H1/H2 layout, same R-table
rows for the same WLs) to the now-retired `wl-report.md` skill's output,
modulo the actual numbers. Shape-E skeletons (step-2 never reached) render
as `-`-heavy rows without aborting.
