# Release Notes — Step 2 Row, Summary, Announcement, and Metrics Rules

Extracted reference rules for `.claude/commands/laiath/release-notes.md` Step 2 sub-steps 6–8.

6. **WL row format rules** — apply per WL **prefix** to fill the
   `Measured` and `Roofline` cells. Each rule is independent and
   degrades gracefully to `—` (per-cell), never aborts the row.

   **Aggregation rule for the §2 Capability Matrix (Rule A — collapse):**
   one row per WL prefix, regardless of case count. When the source
   wl-report row aggregates multiple cases, this skill consumes the
   aggregated value directly (no further reduction). For reference,
   wl-report's per-column aggregation is:
   - `tps_median` = median across cases
   - `tps_max` = max across cases
   - `ttft_cold_ms / ttft_warm_ms / ttft_median_ms` = max across cases
     (worst-case latency gates the row)
   - `roofline_ceiling_tps` / `roofline_ceiling_peak_tps` = first
     non-null across cases (a property of the WL × hardware, case-
     invariant)
   - `status` / verdict = AND across cases (any FAIL → row FAIL)

   Per-case detail is NOT surfaced in §2; it appears in the WVR's
   Failure Analysis section (Rule B — fan-out, one subsection per
   failing case) per wl-report Step 5. The release notes themselves
   are the executive-summary surface; per-case visibility lives in
   the operator-facing WVR.

   - **R-1 Defensive `.get()` per cell.** For each sub-cell of
     `Measured` and for `Roofline`, look up the source field on the
     per-WL JSON; if absent, null, or NaN, render `—` (or `—%` for
     the util sub-cell). The skill must handle all five observed
     JSON shapes without crashing:
     - Shape A (full triple: `root.tps_median`, `root.tps_max`,
       `analysis.roofline_ceiling_tps` — e.g., WL-01, WL-02, WL-04):
       render every sub-cell normally.
     - Shape B (root `tps_median` only, no `tps_max`; `analysis`
       block intact — e.g., WL-03, WL-06, WL-07): max → `—`,
       util → `—%`, Roofline → ceiling value as usual.
     - Shape C (BLOCKED stub with only `{status, reason}` keys —
       e.g., WL-05): every sub-cell → `—`; Roofline → `—`. The
       existing `State` cell renders the BLOCKED reason.
     - Shape D (flat, no `analysis` block — e.g., WL-08): tps cells
       render from root; Roofline → `—`; util → `—%`.
     - Shape E (per-WL JSON file absent from `<json-dir>` entirely
       — e.g., when an active WL's run was skipped because
       its server profile was not built for that run): every sub-cell
       of `Measured` → `—`; `Roofline` → `—`; `State` → `—` (the
       row renders from the template's pre-filled placeholders
       as-is). Missing per-WL files do NOT abort Step 1 — see the
       missing-file rule there for the operator-warning line that
       lists the affected WL IDs at the top of WVR.

   - **R-2 `tps_median` resolution chain.** Order: `root.tps_median`
     → `root.analysis.tps_median` → `—`. Render `—` if both levels
     are absent or null. (In the current corpus, root-level is
     typically present in WL-01/02/03/04/06/07/08 and absent only
     in WL-05.)

   - **R-3 `tps_max` resolution.** Source: `root.tps_max`. If absent
     or null, render `— max`. Do NOT fall back to `tps_min` or any
     other field.

   - **R-4 Utilization %.** Compute as
     `round(tps_max / analysis.roofline_ceiling_tps * 100)`. The
     denominator is the **measured-anchored** ceiling (the
     achievable physics, not the theoretical peak) — this is the
     primary `roofline_ceiling_tps` field, NOT
     `roofline_ceiling_peak_tps`. If `tps_max` OR
     `analysis.roofline_ceiling_tps` is null, missing, OR zero,
     render `—%`. Never divide by zero. The literal parenthesized
     fragment is `(<N>% of measured ceil)` — the explicit
     `measured` token disambiguates from the peak-anchored ceiling
     also rendered in the Roofline column (per R-5), and from the
     median-based `roofline_utilization_pct` in
     `workload_validation_report.md`'s Capability Matrix.

   - **R-5 Roofline ceiling cell.** Source: BOTH
     `analysis.roofline_ceiling_tps` (measured-anchored, primary)
     AND `analysis.roofline_ceiling_peak_tps` (peak-anchored,
     informational). Each is a 1-decimal number; the unit `tok/s`
     lives in the column header `Roofline (tok/s)` (per the
     template), NOT in the cell. Format the cell as a single
     line: `{measured} measured · {peak} peak` (e.g.,
     `46.8 measured · 60.2 peak`). The `measured` value is
     anchored to the achievable BW on the run's hardware
     (`session.baseline.hardware_bandwidth_gbps`); the `peak`
     value is anchored to the theoretical spec
     (`session.baseline.hardware_bandwidth_gbps_peak`). If
     `analysis.roofline_ceiling_tps` is null/missing, render `—`
     (single em-dash, no `· peak` half) — the absence of the
     measured value invalidates the peak rendering too. If ONLY
     the peak field is null (measured present, peak absent — older
     harness pre-`hardware_bandwidth_gbps_peak`), render
     `{measured} measured` without the `· peak` half. A footnote
     below the WL status table (in the template) explains the
     meaning of each.

   - **R-6 TTFT field for TTFT-targeted WLs.** Detection: the WL's
     Target metric column contains the literal string `TTFT` or
     `ttft_warm`.
     Two sub-cases:
     - **R-6a (cold/warm ratio):** Target contains `ttft_warm` (e.g.,
       WL-03). Read both `root.ttft_cold_ms` and `root.ttft_warm_ms`.
       Compute ratio as `ttft_warm / ttft_cold`. Render as:
       `TTFT cold {cold}ms → warm {warm}ms (ratio={ratio:.2f})`.
       Example: `TTFT cold 16591ms → warm 2012ms (ratio=0.12)`.
       If either field is absent or null, render `TTFT — ms`.
     - **R-6b (absolute warm TTFT):** Target contains `TTFT` but NOT
       `ttft_warm` (e.g., WL-06). Resolution chain:
       `root.ttft_warm_ms` → `root.ttft_median_ms` → `—`. Render as
       integer milliseconds: `TTFT {value} ms`.
       If resolution yields null, render `TTFT — ms`.

   - **R-7 Number formatting.** tps values use 1 decimal place
     (`21.8`, `55.0`). The `tok/s` unit lives in the column
     headers (`Measured (tok/s; TTFT in ms)` and
     `Roofline (tok/s)`) — do NOT repeat `tok/s` in cells. TTFT
     uses integer milliseconds with the `ms` suffix inline
     (`TTFT 162 ms`, `TTFT cold 88ms → warm 12ms`) because the
     `Measured` column carries mixed units (tok/s for throughput,
     ms for TTFT) and the row needs to self-disambiguate.
     Utilization uses integer percent (`40%`).

   - **R-8 Measured cell layout.**
     - Tps-only-targeted WLs (Target metric contains neither `TTFT`
       nor `ttft_warm`): single-line format
       `{median} med · {max} max ({util}% of measured ceil)`.
     - TTFT-targeted WLs (Target metric contains `TTFT` or
       `ttft_warm`): two-line format using a literal `<br>` inside
       the table cell:
       - Line 1: per R-6a or R-6b depending on sub-case.
       - Line 2: `{median} med · {max} max ({util}% of measured ceil)`
         (same fragment as the tps-only path; same `—` fallbacks
         apply per R-2/R-3/R-4).
     - `<br>` must appear ONLY inside `Measured` cells (never in
       table headers or other columns).
     - For BLOCKED / PENDING rows (Shape C, or rows with no
       run data at all): the entire `Measured` cell is `—` (single
       em-dash, no `<br>`), and `Roofline` is `—`.

   - **R-9 Tps-clause detection in Target metric.** A WL's Target
     metric carries a "tps clause" when the template text matches any
     of: literal `tok/s`, literal `tokens/second`, literal `Decode ≥`,
     or `× WL-NN baseline` (relative-tps form, e.g.
     `1.4 × WL-04 baseline`). Multi-clause targets (tps + TTFT, tps +
     tool-call, tps + cache-hit behavior) are detected as carrying a
     tps clause if any one sub-clause matches.

   - **R-10 Target-metric override (target pct of the penalized roofline).** If a WL has a
     tps clause (R-9) AND `analysis.roofline_ceiling_tps` is non-null,
     compute `tps_floor = round(pct / 100 * eta * analysis.roofline_ceiling_tps, 1)` with the S-311
     target rule (`skills/llm-roofline-analyzer/references/achievable-roofline-penalty.md`, same constants as
     `.laiath/scripts/roofline_basis.py` v2):
     - `pct = 75` for an autoregressive WL, `65` when the WL runs MTP / DSpark / any speculative verify,
       minus 1 per extra concurrent session (at most minus 10);
     - `eta` = `analysis.roofline_eta` when the analysis carries the tier efficiency, else `1.0` (on the 105 GB/s
       release target the WL ideal TPOT is >= 10 ms, so the tier penalty is <= ~1%).

     Then replace the tps clause in the Target metric cell:
     - Absolute tps form (`Decode ≥ N tok/s`, `Decode ≥ N tokens/second`)
       → `Decode ≥ {pct}% of measured roofline (≥ {tps_floor} tok/s)`.
     - Per-session form (`Per-session decode ≥ ...`) → `Per-session
       decode ≥ {pct}% of measured roofline (≥ {tps_floor} tok/s)`.
     - Relative-baseline form (`Decode ≥ K × WL-NN baseline`) → same as
       absolute form; the baseline reference is dropped because the
       roofline is now the universal anchor.
     - Non-tps sub-clauses in the same target (e.g. `cache hit from
       turn 2`, `S1 + S3 tool-call tests pass`, `ttft_warm/ttft_cold
       < 0.20`) are preserved verbatim in their original position.

   - **R-11 State recomputation under R-10.** When R-10 substitutes a
     new tps floor, the State cell is computed against that floor
     (verdict fields like `status` are no longer persisted — see
     2026-05-16 strip):
     - `tps_actual = root.tps_max if non-null else root.tps_median`
       (the same precedence the Measured cell already uses for `util%`).
     - `Enabled` if `tps_actual ≥ tps_floor`.
     - Otherwise: `Not enabled — tps_{max|median} {actual:.1f} < {tps_floor:.1f} floor ({util}% < {pct}%)`.
       The `({util}% < {pct}%)` fragment is appended only when `tps_max` was
       used (so `util%` is a real number); when falling back to
       `tps_median`, omit that parenthesized fragment.
     - Non-tps sub-clauses (tool-call PASS, TTFT-ratio, cache-hit
       behavior) are NOT re-evaluated by the skill — they remain in the
       Target metric cell as informational. Operators who want to AND
       those in for an overall pass/fail decision edit the State cell
       manually with the same `Not enabled — <reason>` syntax.

   - **R-12 Pass-through when R-10 does not apply.** If the Target
     metric has no tps clause (e.g. WL-06 `TTFT < 25 ms`, WL-08
     `m1_hit_tier != null + actual_prefill_tokens = 0` (`m1_hit_tier` / `m1_state_tier` tier codes 0/4/5/6 (0 = no reuse, 4 = GPU, 5 = host RAM, 6 = NVMe; 1-3 reserved)), WL-05
     `Runs without OOM on 32 GB unified memory`) OR
     `analysis.roofline_ceiling_tps` is null/missing (Shape D, Shape C,
     Shape E), keep the Target metric column verbatim from the
     template. The State column derives from observational signals
     (verdict fields are no longer persisted):
     - `Not enabled — <reason>` when `root.reason` is present and
       non-empty (e.g. BLOCKED stubs carry the gating reason).
     - `Enabled` when `root.reason` is absent AND key metrics
       (`tps_median` or `ttft_warm_ms`) are present and non-null.
     - `—` (pending) when the WL payload is missing entirely (Shape E).

7. **Section summary bullets** — compute and substitute three summary
   blocks after the per-row State cells in step 5 have been finalized
   (the bullets depend on the post-R-11 and post-R-F1 State values).
   Each block is a markdown bullet list rendered directly into the
   template placeholder; no enclosing backticks.

   - **R-I1 State-column icon prefix (visual cue).** Every State
     cell in the WL row table, M-table, and A-table is prefixed
     with a single icon glyph + one ASCII space, ahead of the
     existing English status text. The prefix is a four-way cue
     for fast visual scanning; the textual status is preserved
     verbatim after the icon.

     | Glyph | Cell case | Detection rule |
     |---|---|---|
     | `✅` | Clean Enabled | State text starts with `Enabled` AND does NOT contain `gate gap:` AND does NOT contain `low accept rate` |
     | `⚠️` | Enabled with caveat | State text starts with `Enabled` AND contains `gate gap:` OR `low accept rate` |
     | `❌` | Not enabled / fail | State text starts with `Not enabled` |
     | `⏳` | Pending / awaiting data | State text is exactly `—` (single em-dash) |

     Rendering: emit the icon, then exactly one ASCII space, then
     the existing status text — e.g.
     `| M5 | … | ✅ Enabled |`, `| M5 | … | ⚠️ Enabled — 91.9% MTP accept; gate gap: …|`,
     `| WL-05 | … | ❌ Not enabled — OOM at 32K context … |`,
     `| WL-06 | … | ⏳ — |`.

     Scope: **table cells only**. The R-S1 / R-S2 / R-S3 summary
     bullets carry their own narrative phrasing and do NOT need
     icon prefixes — the table icons are the navigational cue.
     The A-table A1–A5 cells in the current corpus are all `—`,
     so every A-row renders `⏳ —` until Stage 2 acceptance tests
     begin firing.

     Compatibility with R-F1 / R-11 / R-12: this rule operates on
     the **final** State text after all upstream rules have set
     it. Apply the icon as the **last step** before writing the
     cell, so it never gets stripped or duplicated by later
     transformations.

   - **R-F1 Runtime-feature-driven M-state derivation.** Each
     M-feature's State cell is computed from the **runtime feature
     trace** in the per-WL JSONs (`analysis.runtime_features.*` —
     mirrored at `_raw_metrics.features.*`), with the M-table
     acceptance test surfaced as the **gate** sub-clause. Runtime
     evidence is the authoritative signal for "Enabled"; gate
     pass/fail is a perf dimension that may render as a parenthesized
     caveat.

     **Aggregation rule for M-feature evidence (cross-WL, cross-case):**
     a feature is considered "active" if **any** case of **any**
     relevant WL reports the runtime signal. Concretely, for a
     boolean flag `f`, evaluate `OR over { case.analysis.runtime_features.f
     | case in all_cases_of_any_relevant_WL }`. For cumulative
     counters (`m5_mtp_drafted`, `m5_mtp_accepted`), SUM across all
     cases of all relevant WLs. The "Reading WL(s)" column below is
     the WL-prefix scope; case fan-out under each prefix is implicit.

     **Per-M runtime-signal contract** (which WL JSON to read, which
     field on `analysis.runtime_features` is the canonical signal):

     | M-ID | Primary runtime signal | Reading WL(s) |
     |---|---|---|
     | M1 | `m1_hit_tier != null` on at least one case of any WL | any WL (typically WL-08 NVMe restore + WL-01/06 GPU hits; `m1_hit_tier` / `m1_state_tier` tier codes 0/4/5/6 (0 = no reuse, 4 = GPU, 5 = host RAM, 6 = NVMe; 1-3 reserved)) |
     | M2 | `actual_prefill_tokens < prompt_tokens` on at least one case of any WL | any WL |
     | M3 | `m3_batched_gpu == true` on at least one case of WL-07 | WL-07 |
     | M5 | `m5_mtp_drafted > 0` AND `m5_mtp_accepted > 0` after SUM across all cases of any MTP-using WL | WL-02, WL-03, WL-04, WL-05, WL-06 |
     | M6 | `m6_grammar_active == true` on at least one case of WL-04 | WL-04 |

     **State cell template** (per M-feature):
     - If runtime signal is met → `Enabled{ — {accept_rate or activity_detail}{; gate gap: <reason>}}`
     - If runtime signal is NOT met → `Not enabled — <reason from WVR Failure Analysis or per-WL `root.reason`>`

     **M5 special — perf nuance from drafted/accepted ratio**
     (acts on `analysis.runtime_features.m5_mtp_drafted` and
     `m5_mtp_accepted` aggregated across **all cases of all per-WL
     JSONs** that report non-null values; primarily WL-04 cases in
     the current corpus since it's the largest MTP-using thesis
     workload):

     1. Aggregate counters across all cases of all relevant WLs:
        - `m5_drafted = Σ case.analysis.runtime_features.m5_mtp_drafted`
        - `m5_accepted = Σ case.analysis.runtime_features.m5_mtp_accepted`
        - `m5_accept_rate = m5_accepted / m5_drafted` if `m5_drafted > 0` else `None`
        - The sum spans every per-case JSON in `<json-dir>` whose
          `wl_prefix(stem)` is in M5's reading scope (WL-02/03/04/05/06).
     2. Gate check — read WL-04's `analysis.tps_vs_threshold` (or
        compute `tps_median / WL-01-tps_median × 1.0`) and compare to
        the 1.5× floor in the M-table.
     3. Compose State cell:
        - `m5_drafted == 0` → `Not enabled — MTP path not exercised at runtime (m5_mtp_drafted = 0 across all WLs)`.
        - `m5_drafted > 0` AND `m5_accept_rate >= 0.6` AND **gate met** → `Enabled — {accept_rate:.1%} MTP accept, speedup gate met`.
        - `m5_drafted > 0` AND `m5_accept_rate >= 0.6` AND **gate NOT met** → `Enabled — {accept_rate:.1%} MTP accept; gate gap: speedup {actual}× < {floor}× ({short_reason from WVR Failure Analysis})`.
          - Example: WL-04 drafted=360, accepted=331, accept=91.9%, speedup=1.27, floor=1.5, WVR reason "kernel-fusion pending" → `Enabled — 91.9% MTP accept; gate gap: speedup 1.27× < 1.5× (kernel-fusion pending)`.
        - `m5_drafted > 0` AND `m5_accept_rate < 0.6` → `Enabled — but low accept rate {accept_rate:.1%} (drafted {m5_drafted}, accepted {m5_accepted}) drags perf; gate gap: speedup {actual}× < {floor}×`. A low accept rate means draft tokens are being computed and discarded — the verify-overhead penalty outpaces the speedup, so perf may DROP below the autoregressive baseline. Flag this explicitly.

     **Single-signal M-features (M3, M4, M6)** — boolean runtime
     flag is the whole story:
     - `Enabled` if the flag is `true` on its reading WL.
     - `Not enabled — <reason>` otherwise, with reason sourced from
       the WVR Failure Analysis subsection for the gating WL or, if
       absent, from the M-table row's pre-existing reason text.

     **M1 / M2** — derived from cumulative evidence across all WLs
     (any single-WL hit suffices for Enabled). Reasons for
     Not-enabled are rare for M1/M2 once production-flight; if they
     ever flip, source the reason from WVR.

   - **Compatibility note (R-S2 bullets):** R-S2 reads the
     post-R-F1 State cells to bucket M-features into Enabled vs
     remaining. An "Enabled — gate gap: …" cell counts as Enabled
     for the count headline but its gate-gap clause is surfaced
     inline in the Enabled bullet (parenthesized after the feature
     short name). The "remaining" bullet only contains features
     whose State starts with `Not enabled`.

   - **R-S1 `{{WL_STATUS_SUMMARY}}`** — release-notes-prose style:
     1 mandatory total bullet, plus 0–2 failure-reason bullets that
     bold feature-enable callouts. Run config (hardware / model /
     quant / bandwidth) lives in the `Current data-collection target`
     table above; do NOT repeat those fields.

     **Step 1 — bucket each WL.** Categorize each WL by its final
     post-R-11 State cell:
     - **enabled** — State = `Enabled` exactly.
     - **perf_gap** — State starts with `Not enabled — tps_max`,
       `Not enabled — tps_median`, or `Not enabled — speedup_vs_ar`
       (throughput / speedup floor not met; functional path passes).
     - **function_gap** — State starts with `Not enabled — ` AND
       does NOT match the perf_gap predicate (e.g. WL-05
       `Not enabled — OOM at 32K context …`).
     - **pending** — State = `—` (per-WL JSON absent: Shape E).

     **Step 2 — feature attribution per WL** (perf_gap +
     function_gap buckets). Resolve a single M-feature ID using
     this precedence chain:
     1. **State cell scan.** First literal `\bM[1-6]\b` token in
        the WL's State cell. Example: WL-05 → `M1`.
     2. **WVR Failure Analysis fallback.** If the State cell has
        no `M[1-6]`, scan `workload_validation_report.md` →
        `## 3. Experiment Details` → `### Failure Analysis` for
        the matching `#### WL-NN: …` heading, then take the
        first `M[1-6]` that follows a `MISSING_FEATURE:` token in
        that subsection's body. Example: WL-04 → `M5`,
        WL-07 → `M3`.
     3. **No attribution.** Bare WL ID, no feature callout.

     **Step 3 — emit bullets.** Bullets are rendered for **human
     reading**: substitute workload short names and feature short
     names from the lookup tables below in place of WL-NN and M-ID
     tokens. The IDs are used only as internal lookup keys; they do
     NOT appear in the rendered output.

     **Bullet 1 — Total (always emitted):**
     `- **Total: {n_pass} pass / {n_fail} fail / {n_pending} pending** out of {n_total} workloads (failures: {n_perf} perf gap, {n_func} function gap)`

     Conditional clauses:
     - Drop `/ {n_pending} pending` if `n_pending == 0`.
     - Drop `(failures: …)` entirely if `n_fail == 0`.
     - Within the parens: drop `{n_perf} perf gap` if `n_perf == 0`
       and drop `{n_func} function gap` if `n_func == 0` (along
       with the surrounding `, `).
     - `n_total` = number of WLs in the per-WL table (10 for the
       current canonical set).

     **Bullet 2 — Perf gap (emit only if `n_perf > 0`):**

     Split perf-gap WLs into two groups:
     - `perf_no_attr` — perf-gap WLs whose attribution chain
       yielded no `M[1-6]` (baseline-kernel headroom; usually
       single-turn Q&A / multi-turn chat / RAG-style rows).
     - `perf_attr` — perf-gap WLs with an M-feature attribution.

     Render:
     `- **Perf gap** — {no_attr_clause}; {attr_clauses}`

     where:
     - `no_attr_clause` (omit including the trailing `; ` if
       `perf_no_attr` is empty):
       `{names_no_attr} sit at {util_range}% of the measured roofline on baseline kernels`
       - `names_no_attr` = comma + space joined **workload short
         names** (R-S1 workload lookup below), e.g.
         `simple Q&A, multi-turn chat, and RAG short context`.
         Use the Oxford comma when 3+ items.
       - `util_range` = `min%–max%` of the per-WL utilization
         values, sourced from the parenthesized `({N}% of measured ceil)`
         already rendered in the Measured cell (R-4 / R-8). For
         WLs whose Measured cell shows `—%`, fall back to
         `round(tps_median / analysis.roofline_ceiling_tps * 100)`
         (same denominator as R-4). Collapse to single value
         `{N}%` if min == max.
     - `attr_clauses` = `;` + space joined per-WL clauses, one
       per `perf_attr` WL in ascending WL-ID order. The clause
       template **branches on the attributed M-feature's
       post-R-F1 State**:
       - **Branch A — M-feature is `Not enabled`** (e.g. M3 in
         the current corpus): the WL gap is "fix by enabling the
         feature".
         `{wl_name} lands at {tps_actual} tok/s vs a {tps_floor} floor — **enable {feature_short}{ (gating_subfeature)} to close the gap**{ (extra)}`
       - **Branch B — M-feature is `Enabled` with a gate-gap
         caveat** (e.g. M5 with non-zero `m5_mtp_drafted` but
         speedup below the 1.3× floor): the feature is already
         on at runtime, so the action is on the **specific
         gating subfeature**, not on enabling the M-feature.
         `{wl_name} lands at {tps_actual} tok/s vs a {tps_floor} floor ({feature_short} active{; activity_detail}) — **{gating_subfeature} to be landed to close the gap**{ (extra)}`
         - `activity_detail` = a short runtime-state phrase, e.g.
           `91.9% MTP accept` for M5 (pulled from R-F1's
           `m5_accept_rate`). Omit the `; activity_detail`
           half if no concise detail is available.
         - `gating_subfeature` is **required** in Branch B —
           the WVR Failure Analysis subsection MUST name the
           specific gating piece (e.g. `MTP kernel fusion` for
           M5). If absent, fall back to Branch A wording.
       - **Branch C — M-feature is `Enabled — low accept rate`
         (perf may drop)**: surface the perf-drop concern.
         `{wl_name} lands at {tps_actual} tok/s vs a {tps_floor} floor ({feature_short} active but low accept rate {N}% — perf may drop) — **{remedy_action}**{ (extra)}`
         - `remedy_action` is typically the same `{gating_subfeature} to be landed`
           phrasing, OR a more specific corrective action
           sourced from the WVR Failure Analysis subsection
           (e.g. `tune MTP draft length to recover accept rate`).
       - **Common fields** (apply to all branches):
         - `wl_name` = workload short name (R-S1 lookup).
         - `feature_short` = M-feature short name (R-S2 lookup).
         - `tps_actual` = `root.tps_max` if non-null else
           `root.tps_median` (matches R-11's `tps_actual`).
         - `tps_floor` = R-10's computed
           `round(0.8 * analysis.roofline_ceiling_tps, 1)`.
         - `extra` (optional, append in parens at the end) —
           substantive context from the WVR Failure Analysis
           body for that WL beyond what's already captured.
           Omit when redundant or empty. **Never** include a
           code-line completion percentage here (`scheduler
           routing 90% complete`, `90% of N kernels landed`,
           etc.) — completion measured by code-line counting
           carries no signal about runtime enablement, and the
           same prohibition applies to `reason_short` in R-S2.
           If the only candidate `extra` is a code-line percent,
           drop the parens entirely.

     **Bullet 3 — Function gap (emit only if `n_func > 0`):**

     `- **Function gap** — {clauses}`

     - `clauses` = `;` + space joined per-WL clauses, one per
       function-gap WL. Each clause:
       `{wl_name} {short_failure} — **enable {feature_short} to unblock**{ (blocker_note)}`
       - `wl_name` = workload short name (R-S1 lookup).
       - `short_failure` = a 3–6 word description of the
         functional failure, derived from the State cell after
         the `Not enabled — ` prefix (drop any `Mx=N%` prefix).
         Example: WL-05 State
         `Not enabled — OOM at 32K context on 32 GB UMA`
         → `OOMs at 32K context`.
       - `blocker_note` (optional, append in parens) — if the
         WVR Failure Analysis subsection for this WL or the
         M-table row reason mentions a blocker (model
         unsupported, depends on upstream, etc.), render it as
         `blocked: {note}`. Otherwise omit the parens.
       - For WLs in function_gap WITHOUT an M-feature
         attribution, render the bare-name form:
         `{wl_name} — {short_failure}`.

     **Workload short-name lookup table** (canonical short names
     used in R-S1 bullets — derived from the `Workload` column of
     the per-WL row table, lowercased and stripped of
     parenthetical qualifiers):

     | WL-ID | Workload short name |
     |---|---|
     | WL-01 | simple Q&A |
     | WL-02 | multi-turn chat |
     | WL-03 | RAG short context |
     | WL-04 | coding assistant |
     | WL-05 | long-document summarization |
     | WL-06 | cache hit latency |
     | WL-07 | parallel sessions |
     | WL-08 | SSD-tier cache validation |

     **Feature short-name lookup table** (canonical short names
     used in R-S1 / R-S2 callouts — keep in sync with the
     `Feature` column of the M-table in the template):

     | M-ID | Short name |
     |---|---|
     | M1 | KV cache |
     | M2 | prefix-tree reuse |
     | M3 | continuous batching + chunked prefill |
     | M4 | sparse attention |
     | M5 | speculative decoding |
     | M6 | grammar-constrained decoding |

     M3 deliberately carries both sub-features in its short name
     because the runtime trace (`analysis.runtime_features.m3_batched_gpu`)
     does not distinguish continuous batching from chunked prefill —
     emitting only one half in the bullets would under-report the
     remaining work. When the trace splits into independent flags
     (`m3_continuous_batching` / `m3_chunked_prefill`), split this
     row into two entries.

     **Edge case — all Enabled.** If `n_pass == n_total` (every WL
     in the table passes), emit a single bullet:
     `- **All {n_total} workloads Enabled** — Stage 1 Alpha workload gate met`
     and skip Bullets 2–3.

   - **R-S2 `{{M_FEATURES_SUMMARY}}`** — release-notes-prose style,
     1–2 bullets summarizing M1–M6. Bullets render **feature short
     names only** (no `Mx` IDs in the rendered output); the M-ID
     is used solely as the lookup key against R-S1's feature
     short-name table.

     **Counting rule** — `n_m_enabled` counts M-features whose
     post-R-F1 State cell starts with `Enabled` (with or without a
     trailing gate-gap clause). `n_m_not_enabled` counts those
     starting with `Not enabled`. An "Enabled — gate gap: …" cell
     counts as Enabled for the headline but surfaces its caveat
     inline.

     - **Bullet 1 (emit if `n_m_enabled > 0`):**
       `- **{n_m_enabled} of 6 Stage 1 Alpha features Enabled** — {enabled_clause}`
       - `enabled_clause` = comma + space joined per-feature
         clauses in ascending M-ID order. Use the Oxford comma
         when 3+ items. Each clause:
         - Clean Enabled (no gate gap, no perf caveat): bare
           feature short name → `KV cache`.
         - Enabled with gate gap (from R-F1 M5 special, or
           equivalent for other features): `{feature_short} ({gate_gap_short})`
           where `gate_gap_short` is a 3–8 word paraphrase of the
           "gate gap: …" clause from the State cell (drop the
           `gate gap: ` prefix; keep the metric and one-line
           reason). Example for current run M5 State
           `Enabled — 91.9% MTP accept; gate gap: speedup 1.27× < 1.3× (kernel-fusion pending)`
           → `speculative decoding (speedup 1.27× < 1.3× gate, kernel-fusion pending)`.
         - Enabled with low-accept-rate perf warning (R-F1 M5
           degraded case): `{feature_short} (low accept rate {N}% — perf may drop)`.
     - **Bullet 2 (emit if `n_m_not_enabled > 0`):**
       `- **{n_m_not_enabled} features remaining** — {remaining_clauses}`
       - `remaining_clauses` = comma + space joined per-feature
         clauses, each `**{feature_short}**{ (reason_short)}` in
         ascending M-ID order. `reason_short` is a compact
         paraphrase of the M-row's State cell reason (drop the
         leading `Not enabled — ` prefix; drop any `Mx=N%` /
         `speedup_vs_ar …` / other code-line completion-percent
         prefix; truncate at the first `;` or use first 4–8
         words). **Never emit a code-line completion percentage
         in `reason_short`** (`90% complete`, `90% incomplete`,
         `N% scaffolded`, etc.) — completion measured by
         code-line counting carries no signal about runtime
         enablement. If the only available reason text is a
         code-line percent OR a perf-gap detail already rendered
         in the R-S1 perf-gap bullet, OMIT the parenthetical and
         render the bare bold feature name. Examples:
         - M3 State `Not enabled — per-session 7.4 tok/s < WL-01 baseline 32.8 tok/s`
           → `**continuous batching**` (bare name — the perf-gap
           detail is already in the R-S1 perf-gap bullet, so no
           parenthetical is added here).
         - M4 State `Not enabled — model not supported (Qwen GDN has no sparse attention)`
           → `**sparse attention** (blocked on Qwen GDN model support)`.
       - Bold the feature short name in each clause; the
         parenthesized reason is plain text.
       - The bullet header drops the historical
         "…for the Alpha gate" phrasing because under R-F1 the
         gate is a separate dimension from runtime enablement.
     - **All-enabled fallback.** If `n_m_enabled == 6` AND every
       Enabled cell is clean (no gate-gap clauses), replace both
       bullets with single bullet
       `- **Stage 1 Alpha feature gate met** — all 6 features Enabled`.
     - **All-enabled-with-gate-gap fallback.** If `n_m_enabled == 6`
       BUT one or more cells carry a gate-gap caveat, still emit
       Bullet 1 normally (do NOT collapse to the all-enabled
       headline — the gate-gap clauses are load-bearing).
     - Pending M-rows (State = `—`) surface as a 3rd bullet
       `- **Pending** — {n_m_pending}/6 ({m_pending_short_names})`
       ONLY when `n_m_pending > 0`. Use feature short names, not
       M-IDs.

   - **R-S3 `{{A_FEATURES_SUMMARY}}`** — release-notes-prose style,
     1 bullet summarizing A1–A5 (Stage 2 features are not required
     for the Stage 1 Alpha gate; most runs surface 0/5 Enabled):
     - Default form (when `n_a_enabled == 0`):
       `- **0 of 5 Stage 2 features Enabled** — Stage 2 features are not required for the Stage 1 Alpha gate`
     - Mixed form (when `0 < n_a_enabled < 5`):
       `- **{n_a_enabled} of 5 Stage 2 features Enabled** — {a_enabled_clause}; {n_a_remaining} remaining`
       - `a_enabled_clause` = comma + space joined per-A clauses,
         each `Ax ({short_name from the A-table Feature column})`.
       - `n_a_remaining = 5 - n_a_enabled`.
     - All-enabled form (when `n_a_enabled == 5`):
       `- **All 5 Stage 2 features Enabled** — Stage 2 gate met`.

   - **R-A1 `{{TPS_ROOFLINE_MAX_PCT}}`** — single integer percent
     used in the Announcement headline. For each WL **prefix** with
     both non-null aggregated `tps_max` (max across cases) AND
     non-null `analysis.roofline_ceiling_tps` (first non-null across
     cases), compute
     `util = round(tps_max / analysis.roofline_ceiling_tps * 100)`;
     emit the maximum across all qualifying WL prefixes. Membership
     in `TPS_TARGETED_WLS` is checked on the bare prefix — never on
     a per-case stem.
     - The headline reads: `**up to {{TPS_ROOFLINE_MAX_PCT}}% of the tps roofline achieved**`.
     - "Up to" is intentional: it's the run's best, not an average.
       Single-cell anchor keeps the announcement honest while the
       per-WL Status table below carries the full distribution.
     - The denominator is the **measured-anchored** ceiling
       (`roofline_ceiling_tps`), NOT `roofline_ceiling_peak_tps` —
       same denominator as R-4.
     - If no WL qualifies (every WL is Shape B/C/D/E or has null
       roofline), render `—` for the integer. The template's
       surrounding `%` literal will then read `—%` which is the
       intended fallback.

   - **R-A2 Enabled scenarios (`{{ENABLED_SCENARIOS_COUNT}}`
     + `{{ENABLED_SCENARIOS_LIST}}`).** Count and bullet list of WL
     **prefixes** (one entry per `WL-NN`, never per case) whose
     final post-R-11/R-12 State cell starts with `Enabled` (with or
     without an icon prefix from R-I1 — match on the substring
     `Enabled` immediately following the icon space, OR at the
     start of the cell if no icon was applied).
     - `{{ENABLED_SCENARIOS_COUNT}}` = integer count.
     - `{{ENABLED_SCENARIOS_LIST}}` = markdown sub-bullet block,
       one `  - <Title-case workload name>` per enabled WL, in
       ascending WL-ID order, joined by `\n`. The 2-space indent
       (no tab) is required so the bullet nests under the
       "**N scenarios enabled** —" parent in the template.
     - Workload names come from the **R-A2 Title-case workload
       lookup** below. This is the same set of short names as
       R-S1's lookup, with the first character capitalized for
       use as a stand-alone bullet entry.
     - If `{{ENABLED_SCENARIOS_COUNT}}` is 0, render the count
       as `0` and the list as the single line `  - (none — see the Status table below for per-scenario reasons)`.

     **R-A2 Title-case workload lookup table:**

     | WL-ID | Title-case workload name |
     |---|---|
     | WL-01 | Single-turn Q&A |
     | WL-02 | Multi-turn conversation |
     | WL-03 | Code autocomplete |
     | WL-04 | Interactive coding agent |
     | WL-05 | Production trace replay |
     | WL-06 | Long-document summarization |
     | WL-07 | Speculative-decoded coding |
     | WL-08 | Exact-prompt cache hit |
     | WL-09 | Multi-session concurrency |
     | WL-10 | Session recovery after restart |

   - **R-A3 Enabled features (`{{ENABLED_FEATURES_COUNT}}`
     + `{{ENABLED_FEATURES_LIST}}`).** Count and bullet list of
     M-features whose post-R-F1 State cell starts with `Enabled`
     (icon-aware, same substring rule as R-A2).
     - `Enabled — gate gap: …` and `Enabled — but low accept
       rate …` BOTH count toward Enabled (the feature is
       running at runtime; the caveat is a perf-dimension note).
     - Bullet block format identical to R-A2: 2-space-indent,
       one `  - <Title-case feature name>` per enabled M-feature.
       Ordering is **clean-Enabled features first (ascending
       M-ID), then caveated-Enabled features (ascending M-ID)**
       — front-loading the cleanest claims and pushing the
       perf-caveated ones to the end of the announcement bullet.
       Example for a run with M1/M2 clean + M5 caveated + M6
       clean: order is M1, M2, M6, M5.
     - Feature names come from the **R-A3 Title-case feature
       lookup** below. These are richer than R-S2's short names
       (which optimize for inline prose); R-A3's names match the
       Status section's M-table `Feature` column with the
       parenthetical detail in place.
     - When an enabled feature carries a perf caveat, the
       bullet is still the bare Title-case name — no caveat
       appended. The Status section's M-table is where the
       caveat surfaces inline. The Announcement is a roll-up.

     **R-A3 Title-case feature lookup table:**

     | M-ID | Title-case feature name (Announcement) |
     |---|---|
     | M1 | 2-tier KV cache (USM + SSD) |
     | M2 | Prefix-tree KV reuse |
     | M3 | Continuous batching + chunked prefill |
     | M4 | Sparse attention |
     | M5 | Speculative decoding (multi-token-prediction draft-verify path) |
     | M6 | Grammar-constrained decoding |

   - **R-A4 `{{MODEL_DEPLOYMENT_SUMMARY}}`.** Short narrative of
     the model architecture + quantization + footprint + hardware
     class, keyed by `session.baseline.model_id`. Used in the
     Announcement headline immediately after the model name:
     `First inference engine delivered for {{MODEL_VALUE}} on resource-constrained Intel client platforms — {{MODEL_DEPLOYMENT_SUMMARY}}; **up to {{TPS_ROOFLINE_MAX_PCT}}% of the tps roofline achieved**`.
     - Lookup is by exact match on `session.baseline.model_id`.
     - If no row matches, render `—` and continue — the
       headline will read `... Intel client platforms — —; ...`
       which is ugly but flags the gap for operator action
       (add the model to the lookup table below).
     - The lookup table is maintained inline in this skill —
       not in a separate JSON — because each entry's narrative
       is hand-curated and rarely changes.

     **R-A4 model-deployment lookup table:**

     | Model ID (session.baseline.model_id) | Narrative |
     |---|---|
     | `Qwen3.5-35B-A3B` | `a 35B-parameter MoE (3B active per token, 256 experts / 8 active + Hybrid GDN/FA) deployed at Q4_K_M GGUF (~20.5 GB) on a 32 GB UMA Intel iGPU` |
     | `Qwen3.6-35B-A3B` | `a 35B-parameter MoE (3B active per token, 256 experts / 8 active + Hybrid GDN/FA) deployed at Q4_K_M GGUF (~20.5 GB) on a 32 GB UMA Intel iGPU` |

     The narrative includes the quant + footprint + hardware
     class verbatim. If the run uses a different quant
     (e.g. Q5_K_M) than the lookup's, the operator must add a
     new row or accept that the rendered narrative will be
     wrong. Future improvement: parameterize narrative by
     `(model_id, quant)` tuple and synthesize hardware class
     from `session.baseline.hw`.

8. **Metrics section** — two rules populate the
   `## Metrics` section that sits between Status and Architecture.
   The section carries a single time-series trend chart of
   per-workload `tps_median` across every tracked CI run in
   `<ci-reports-dir>/wl-history/runs/`, followed by a
   legend table that spells out which line is which (Mermaid
   `xychart-beta` doesn't render per-line labels). The section
   was named `Harness Metrics` in earlier template versions; it
   is now just `Metrics` because the chart spans across runs, not
   the harness itself. `docs/harness/release-notes-skill-deps.md`'s drift audit anchors on the new
   section name.

   **New input source.** Both rules read every file matching
   `<ci-reports-dir>/wl-history/runs/*-<model_slug>-<hw_slug>.json`
   where `<model_slug>` and `<hw_slug>` derive from the current
   `_session.json`'s `server.model_id` and `server.hw` (use the
   same `make_model_slug` / `make_hw_slug` rules as
   `synthesize_wl_status.py`). Sort the matching files
   chronologically by the date prefix in the filename
   (`YYYY-MM-DD-...`), ascending.

   Each rolled-up run file carries a `results` object whose keys are
   either bare WL prefixes (`results["WL-04"]`) or per-case stems
   (`results["WL-04-radix-progression"]`) depending on producer
   version. To compute the per-WL value for date D, group the keys
   in `results` by `wl_prefix(key)` and aggregate per the rule below;
   missing per-WL groups (no key with that prefix) become `null`.

   - **R-H1 `{{WL_TPS_TREND_CHART}}`** — pure-ASCII line chart
     inside an untagged fenced code block (no ` ```mermaid `
     fence). Renders in every markdown viewer (GitHub web,
     vscode preview, marked-rs, plain text, PDF export); no JS
     or extension required. Mermaid was rejected — both
     multi-`line` and single-`line` `xychart-beta` produced
     "Invalid Mermaid Codes" errors in real-world viewers,
     so plain text is the only reliable surface.

     **Workload set per date.** For each dated run file:
     1. Group `results` keys by `wl_prefix(key)`.
     2. For each group, compute `wl_tps_median = mean(case.tps_median
        for case in group if case.tps_median is non-null)` — the
        per-WL collapsed value for that date. (Trend chart =
        comparison-over-time visual; per-case overlay would clutter
        the line, so cases collapse to one number per WL prefix.)
     3. Include the WL on this date if ALL of:
        a. `wl_prefix(key) in TPS_TARGETED_WLS` — the synthesizer's
           tps-targeted set (`WL-01, WL-02, WL-03, WL-04, WL-05,
           WL-06, WL-07`). Membership check operates on the bare
           prefix, never on a per-case stem.
        b. `wl_tps_median` is non-null.

     `avg_for_date = sum(included wl_tps_median) / count(included)`.

     **Chart geometry.**
     - Y-axis grid: 6 tick rows at `0, 10, 20, 30, 40, 50`.
       The upper bound is fixed at 50 when
       `max(avg_for_date) ≤ 50` (covers the current corpus).
       If any future `avg_for_date > 50`, scale the upper
       bound to `ceil(max(avg_for_date) × 1.2 / 10) × 10` and
       relabel the 6 ticks proportionally.
     - Y-axis tick column: right-aligned 2-digit number + one
       space + `┤` for the rows that fall on a labeled tick,
       `└` for the y=0 row.
     - Marker glyph: `●` (U+25CF) at the row whose tick value
       is closest to `avg_for_date`. Two consecutive markers
       are joined by `━` (U+2501) repeated to span the gap
       between their x-positions.
     - X-axis labels: `MM-DD` (year omitted; the section
       intro already names the model + platform). Spaced 4
       characters apart so the connecting `━━` between
       markers fits cleanly.

     **Block format** (substitute the bracketed values into the
     fixed scaffolding):

     ````text
     Decode tok/s — avg across tps-targeted workloads ({hw_short})

       50 ┤
       40 ┤
       30 ┤  {marker_row}     {trend_annotation}
       20 ┤
       10 ┤
        0 └──{tick_underline}─→  date
          {x_axis_labels}
     ````

     Where:
     - `hw_short` = `Panther Lake {N} GB` when
       `session.baseline.hw` contains both `Panther Lake` and
       `GB`; else `session.baseline.hw` verbatim.
     - `marker_row` = `●` markers placed at x-positions
       corresponding to each date, joined by `━` runs. With
       2 dates this is `●━━●`. With 5 dates this is
       `●━━●━━●━━●━━●`. With markers at different y-tick
       rows, the row layout shifts so that each marker
       appears on its own row's `┤` — this is the
       general case below.
     - For the **multi-row case** (markers at different
       y-tick rows), construct the chart in 6 rows from
       `y=50` down to `y=0`. On each row, emit one column
       per date: `●` if the date's marker maps to that row,
       a space otherwise. Connect adjacent `●` glyphs
       diagonally with `╲` (down-right slope) or `╱`
       (up-right slope) as needed; emit `─` for horizontal
       connections at the same row.
     - `trend_annotation` (single-row case): trailing text
       `{first_avg:.2f} → {latest_avg:.2f}  (Δ {sign}{delta:.2f})`
       where `sign` is the proper Unicode minus `−` (U+2212)
       for negative deltas, `+` for non-negative. With N>2
       dates, replace with
       `first {first:.2f} → latest {latest:.2f}  (Δ {sign}{delta:.2f} over {N} runs)`.
     - `tick_underline` = `┴` for each date column position,
       padded with `─` between; e.g. with 2 dates spaced 4
       characters apart, render `┴───┴`.
     - `x_axis_labels` = `MM-DD` strings extracted from the
       dated run filenames, padded to align with the marker
       columns; with 2 dates the literal is
       `05-13 05-14` (single space between, occupying the
       same 4-character columns as the markers above).

     **Insufficient-data fallback.** If fewer than 2 matching
     dated run files exist, OR if no WLs pass the inclusion
     rule on any date, replace the entire chart block with the
     plain-text fallback
     `_Trend chart suppressed: fewer than 2 dated runs available under <ci-reports-dir>/wl-history/runs/ for the current model + hw._`
     The legend table (R-H2) is then also suppressed.

   - **R-H2 `{{WL_TPS_TREND_LEGEND}}`** — markdown table giving
     the per-WL day-over-day values that feed the average plotted
     by R-H1. Renders the full breakdown the single-line chart
     above abstracts away.

     **Columns.** `Workload | <date_1> | <date_2> | … | <date_N> | Δ`
     — one column per dated run file (same order as the x-axis
     in R-H1), plus a trailing Δ column = latest − first. All
     data columns are right-aligned (`---:`).

     **Header** (one date column per matching run):
     `| Workload | <date_1> | <date_2> | … | <date_N> | Δ |`
     `|---|---:|---:|…|---:|---:|`

     **Rows.** One row per WL **prefix** passing R-H1's inclusion
     rule (cases collapsed to one row, same Rule A as R-H1), in
     ascending WL-ID order:
     - `Workload` cell = `WL-NN {workload_short_name}` (R-S1
       lookup).
     - Each date cell = `wl_tps_median` for that WL prefix on that
       date (R-H1 step 2 — mean across cases), formatted as
       `{:.2f}`, or `—` if absent.
     - `Δ` cell = `latest − first` with explicit sign and
       2-decimal precision (`+0.12`, `−0.27`). Use the proper
       minus glyph `−` (U+2212), NOT ASCII hyphen-minus. Render
       `—` when either endpoint is `—`.

     **Trailing average row** (always emitted, immediately after
     the last WL row): one bold-formatted summary row
     `| **Average** | **{avg_1:.2f}** | **{avg_2:.2f}** | … | **{delta:.2f}** |`
     using the same averages plotted by R-H1, so the line in the
     chart can be cross-checked against the table.

     If R-H1 emitted the insufficient-data fallback, R-H2 emits
     the empty string (no header, no table).
