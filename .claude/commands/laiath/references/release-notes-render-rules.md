# Release-notes Renderer — Highlight Rules, Metric Pins, and Placeholders

Reference companion for `.claude/commands/laiath/release-notes-render.md`.

---

## Per-WL metric field selection (Round 5 revision)

Each WL's release headline draws from a FIXED per-WL measured field. The runner writes a top-level `tps_per_iter: list[float]` carrying raw per-iter `decode_tps` values across every `sub_case` in submission order (`None` dropped). The "warmed-up peak" convention drops the FIRST entry (cold iter 1) and takes `max(tps_per_iter[1:])`.

| WL | Field read from `<run>/runs/<wl_id>.json` | Rationale |
|---|---|---|
| WL-01 | `max(tps_per_iter[1:])` (fall back to `tps_max` when `< 2` entries). | Peak headline; cold single-turn. |
| WL-02 | `max(tps_per_iter[1:])` (warmed-up peak). | Peak headline; sustained multi-turn chat. |
| WL-03 | `max(tps_per_iter[1:])` (warmed-up peak). | Peak headline; RAG short context. |
| WL-04 | `max(tps_per_iter[1:])` of MTP measured iters; AR target from `plan.tc_release.pass_criteria_table.rows` where `Mode == "AR baseline"` (`skip_run: true`). | MTP boost ratio = `measured_MTP_warmed_peak_tps / target_AR_tps`. |
| WL-05 | `analysis.memory_peak_gb` (fallback: summed `mem_peak_host_rss_mb + mem_peak_device_mb + mem_peak_kv_mb + mem_gdn_state_mb` in GB). | Long-document summarization is memory-bound. |
| WL-06 | `sub_case-1` `ttft_cold_ms` + `sub_case-2` `ttft_warm_ms` (`sub_case_results[]`); ratio = `cold / warm`. | Single-decode-step TTFT collapse is the release signal. |
| WL-07 | `hit_arm` and `miss_arm` `tps_median` (system, B=4 batched); boost = `hit / miss`. | System throughput under batch-4 concurrency. |
| WL-08 | `hit_arm` and `miss_arm` `tps_median` (system, B=2 batched, 32K input); boost = `hit / miss`; per-session TPS = `system / 2`. Both boost ratio AND decode TPS (system + per-session) are release-headline metrics. | Long-context release headline: 2 concurrent sessions × 32K input + 512 output exercising Turbo Quant + Radix + Continuous Batching + Chunked Prefill + MTP k=2. |

For per-sub_case warmed-peak selection (WL-04, WL-06, WL-07), use `max(sub_case_results[i].iters[1:].decode_tps)`.

---

## Roofline reference selection (per-WL)

When rendering a decode-TPS percentage in announce bullets, Status-table Measured column, or M-feature State cells, the denominator MUST be `analysis.roofline_utilization_anchor_tps` (headline-metric roofline), NOT the AR-only ceiling (`analysis.roofline_utilization_pct` is already computed against that anchor):

| WL category | Anchor (`roofline_utilization_anchor_tps`) | Notes |
|---|---|---|
| MTP-enabled decode-TPS (WL-01..WL-04) | MTP-on roofline (e.g. WL-01: **60.6 tok/s @105**, WL-04: **55.1 MTP-on @105** even if runtime grammar gates MTP off — inline-note the gate) | Show AR-only roofline alongside in parens (e.g. `(38.9 AR-only @105)`). |
| Memory / TTFT headline (WL-05, WL-06) | Matches `roofline_ceiling_tps` (31.3 @105 / 38.9 @105) | Decode % is informational. |
| Radix-boost headline (WL-07) | **82.1 B=4 MTP-on @105** (system TPS) / **36.5 single-session AR** (per-session) | Boost ratio is BW-independent. |
| Long-context radix-boost headline (WL-08) | **56.2 B=2 MTP-on @105** system / **28.1 B=2 MTP-on @105** per-session (read verbatim from WL-08 MD `100% @ 105 (sys)` column, NOT 80% target) | Boost ratio is BW-independent; decode TPS % uses B=2 MTP roofline. |

Fallback chain if `roofline_utilization_anchor_tps` is absent: parse `"100% roofline reference = N tok/s @105"` from `tc_release.reported_metric[0]` -> `roofline_ceiling_tps` (with inline note).

---

## `{{TC_RELEASE_HIGHLIGHTS}}` generation rules and worked examples

1. **Aggregate across ALL WLs (3–7 bullets total, grouped by theme, NOT one per WL).** Theme order: (1) Decode throughput / MTP speedup, (2) Cache / radix, (3) Memory / capacity, (4) Parallelism / batching, (5) Other roofline highlights.
   - **WL-08-only mode (default `_SKIP_WL_IDS`):** emit 3–5 bullets drawn from WL-08:
     - **Total throughput boost (radix hit / miss)** — quote `hit_arm.tps_median / miss_arm.tps_median` with `"1.39× target boost at 2×32K shared-prefix"` verbatim from `tc_release.reported_metric`.
     - **Decode-time TPS at B=2 MTP long context** — quote `XX.X tok/s system / YY.Y tok/s per-session` as `N% of the 56.2 tok/s @105 GB/s B=2 MTP-on roofline`.
     - **Chunked-prefill + radix make 2×32K viable on 28 GiB UMA** — cite `memory_footprint.headroom_gb` and radix prefill wall numbers (`17,124 → 18,210 ms prefill wall`).
     - **Full feature stack co-running on one Intel iGPU** — Turbo Quant + Radix Attention + Continuous Batching + Chunked Prefill + MTP k=2 within the 28 GiB UMA budget.
2. **Cite >= 1 concrete number per bullet** (prefer measured; if PENDING, quote target verbatim from `tc_release.reported_metric` and prefix headline with `Target:`).
3. **Fuse `purpose` + `reported_metric` + measured into one sentence.** Compute cross-sub-case ratios from `scenario_results[]` / `sub_case_results[]` (or prefer `root.paired_boost_synth[].result.actual` when present).
4. **Cite WLs by NAME, never ID:** WL-01 `"Simple Q&A"`, WL-02 `"Conversational Assistant"`, WL-03 `"RAG Short Context"`, WL-04 `"Coding Assistant"`, WL-05 `"Document Summarization"`, WL-06 `"Cache Hit Latency"`, WL-07 `"Parallel Sessions"`, WL-08 `"Parallel Sessions 32K"`.
5. **Use feature NAMES, never M-codes:** `"speculative decoding (MTP)"` (not M5), `"radix prefix cache"` (not M2), `"grammar-constrained decoding"` (not M6), `"continuous batching"` (not M3), `"two-tier KV cache"` (not M1).
6. **Achievement framing only — zero pass/fail language.** Never include `"missed"`, `"fail"`, `"below target"`, `"gap to target"`, `"TC-Release target"`, `"❌"`, or `"⚠️"`.
7. **Bullet format:** `- **<headline phrase>** — <prose with numbers>.` (continuous `- ` list, no surrounding headings, single trailing newline).
8. **Fallbacks:** skip WLs missing `tc_release`; if `< 3` WLs have `tc_release` (outside WL-08-only single-headline mode), emit `- **TC-Release highlights pending** — _<N> of 7 WLs have populated TC-Release blocks; awaiting workload-doc refresh._`.

### Style anchor example

```markdown
- **Speculative decoding lifts Coding Assistant to 98% of the MTP roofline** — Coding Assistant (8K input, 500+ output, multi-turn) achieved **43.2 tok/s** decode at ctx_avg=8442 with speculative decoding (MTP k=2) enabled, **98% of the 44.1 tok/s MTP-on roofline at 105 GB/s**, a **1.47× lift** over the 29.4 tok/s autoregressive baseline. Reference: 100% MTP-on roofline = 55.1 tok/s @135 GB/s peak.
- **Chunked prefill makes 32K-context document summarization viable on a 28 GiB UMA part** — With chunked prefill at T_chunk=512, Document Summarization (32,768 input / 512 output) holds peak memory to **24.84 GiB on the 28 GiB SKU**, leaving 3.16 GiB headroom — a **11.66 GiB saving** vs the 36.50 GiB peak a full-prefill scheduler would require.
```

---

## WL-08 headline-grade measured placeholders (v1.0.0 baseline fallbacks)

Substituted from `<run>/runs/WL-08.json` (falling back to the published v1.0.0 baseline default when `WL-08.json` is absent or null):

- `{{HIT_ARM_BATCH_TPS}}` -- `scenario_results["hit_arm"].end_to_end_batch_tps` (`N.N`, default `114.8`).
- `{{MISS_ARM_BATCH_TPS}}` -- `scenario_results["miss_arm"].end_to_end_batch_tps` (`N.N`, default `79.8`).
- `{{HIT_ARM_WALL_TIME}}` -- `hit_arm.batch_wall_ms` as `M min S s` (default `9 min 4 s`).
- `{{MISS_ARM_WALL_TIME}}` -- `miss_arm.batch_wall_ms` as `M min S s` (default `13 min 8 s`).
- `{{WALL_TIME_SAVED}}` -- `miss_arm.batch_wall_ms - hit_arm.batch_wall_ms` as `M min S s` (default `4 min 4 s`).
- `{{TOKENS_PER_ARM}}` -- `miss_arm.batch_prompt_tokens + batch_completion_tokens` with thousands comma (default `66,560`).
- `{{HEADLINE_BOOST_RATIO}}` -- `hit_arm.end_to_end_batch_tps / miss_arm.end_to_end_batch_tps` (`N.N`, default `1.4`).
- `{{MTP_DRAFTED}}` / `{{MTP_ACCEPTED}}` -- `analysis.runtime_features.m5_mtp_drafted` / `m5_mtp_accepted` SUM (defaults `812` / `622`; null fallback: literal `(per-iter counters not surfaced on this build)`).
- `{{MTP_ACCEPTANCE_RATE}}` -- `100 * m5_mtp_accepted / m5_mtp_drafted` (`N.N`, default `76.6`).
- `{{DECODE_SYSTEM_TPS}}` -- `sum(scenario_results["miss_arm"].per_session_tps)` (`N.N`, default `42.4`).
- `{{DECODE_PER_SESSION_TPS}}` -- `DECODE_SYSTEM_TPS / 2` (`N.N`, default `21.2`).
- `{{ROOFLINE_SYSTEM_TPS}}` -- B=2 MTP-on roofline @105 (`N.N`, default `56.2`).
- `{{PER_SESSION_ISOLATION}}` -- `min(miss_arm.per_session_tps) / max(miss_arm.per_session_tps)` (`N.NNN`, default `0.971`).
- `{{PER_SESSION_TPS_RANGE}}` -- `f"{min:.2f} / {max:.2f}"` on `miss_arm.per_session_tps` (default `20.90 / 21.52`).
- `{{PAGED_KV_POOL_GIB}}` -- `plan.memory_footprint.paged_kv_pool_gib` (`N.N`, default `4.2`).
