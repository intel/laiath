# Release-notes WL Runner — Telemetry Shims, Gates, and Criteria Evaluation

Reference companion for `.claude/commands/laiath/release-notes-wl-run.md`.

---

## Health probes, streaming clients, and telemetry shims

- **`--server-url` normalization:** `u = server_url.rstrip("/"); u if u.endswith("/v1") else u + "/v1"` (idempotent).
- **Two-stage health probe:**
  - **Stage A (Liveness):** `GET <normalized_base>/models` — non-2xx aborts step 2 with `connectivity_failure`.
  - **Stage B (Anthropic route check, when any `_index.json` row has `target_api == "anthropic"`):** `POST <normalized_base>/messages` with `model="_probe_"`. `404` marks Anthropic WLs `status: "FAIL"` with `{type: "build_flag_missing", endpoint: "/v1/messages"}` and continues with OpenAI WLs; `400/422` proceeds; `401/403/5xx` logs warning and proceeds; connection error/timeout aborts with `connectivity_failure`.
- **Streaming clients & Anthropic tools/system handling:** Uses `openai_client.stream_once(...)` and `anthropic_client.stream_messages_once(...)` (`system=plan.get("system")` on Anthropic WLs only; requests with `tools` / `tool_choice` auto-route through `_messages_once_with_tools`, synthesizing a `message_delta` carrying `laiath_metrics` including `server_ttft_ms`).
- **Features-block & prefill shims (`runner.py`):** Re-reads final SSE chunk (`ChatResult.raw_chunks[-1]` or `MessagesResult.raw_events`) to extract `laiath_metrics.features` and `laiath_metrics.actual_prefill_tokens` (`None` when absent). Tier codes for `m1_hit_tier` / `m1_state_tier`: `0`/`None` = no reuse, `4` = GPU, `5` = host RAM, `6` = NVMe.
- **Cross-iter feature aggregation (`runner.py::aggregate_features`):**
  - `m5_mtp_drafted`, `m5_mtp_accepted`, `m6_grammar_constrained`: **SUM** across all iters/sub_cases (preserves cold-iter MTP telemetry when warm iters take FULL-SKIP).
  - `m3_batched_gpu`, `m6_grammar_active`: **OR**.
  - `m1_stored_tiers`: sorted deduplicated **UNION**.
  - `m1_hit_tier`, `m1_state_tier`: **MAX** of non-null values (`None` when none observed).
- **Zero-vs-None `decode_tps` & first-token `decode_ms`:** Flips `decode_tps = 0.0` to `None` when `decode_tps == 0.0 and (decode_ms or 0) == 0 and (content_tokens or 0) == 0`. Engine-side `decode_ms` is pinned from first decode-token emission (`t_first_decode_token`) to finalize so multi-session serialized-prefill wait never poisons per-session `decode_tps`.

---

## Execution shapes, Required-feature gate, and Paired-mode boost

- **Capacity-blocked short-circuit:** When `plan["capacity_blocked"] == True`, writes `status: "BLOCKED"`, `reason`, `failures[{type: "capacity_blocked", ...}]`, and `iters` before any HTTP probe or client import.
- **Cache-shape (`cache` / `warm_prefix`):** iter 1 = cold (`ttft_cold_ms`), iter 2+ = warm (`ttft_warm_ms` median, `ttft_ratio = round(cold / warm, 3)`).
- **Cold-start iter uniqueness:** When `cache_profile == "cold_start"`, prepends `[run N]` on iter[1+] user messages to prevent engine FULL-SKIP from releasing MTP scratch.
- **Concurrency-shape (`concurrency_design > 1`):** `ThreadPoolExecutor` fan-out populating `per_session_tps`, `sessions_completed`, `isolation_check` (`min/max >= 0.70`).
- **Multi-turn (`turns_design >= 2`):** Drives turns `1..N` inside one iter; final turn is headline measurement; records `per_iter_turns`, `ttft_turn1_median_ms`, `ttft_turnN_median_ms`.
- **Round 5 `sub_case` fields & `--only-sub-case` incremental merge:** Supports `sequence_order`, `shared_prefix_with`, `restart_server_before`, `prompt_text`, `prompts`, `arm`, `name`, `concurrency`. With `--only-sub-case <NAME>`, overwrites only the matching `sub_case_results[]` entry in `<run>/runs/<wl_id>.json` and recomputes WL-level aggregates across all surviving arms.
- **Required-feature gate:** Cross-checks `plan.engine_config.advanced_features` against `runtime_features`:
  - `MTP`/`Speculative` with `m5_mtp_drafted == 0` -> `feature_required_but_inactive`
  - `Continuous Batching`/`Batched` with `m3_batched_gpu == false` -> `feature_required_but_inactive`
  - `Grammar`/`M6` with `m6_grammar_active == false` -> `feature_required_but_inactive`
  - `Radix`/`Prefix` (warm profiles only) with `m1_hit_tier == 0` -> `feature_required_but_inactive`
  - `MTP + Grammar` both Required and `m6_grammar_active && !m5_mtp_drafted` -> single `feature_combination_unsupported` entry (`features: ["M5 MTP", "M6 Grammar"]`).
- **Paired-mode boost analyzer (`paired_boost_synth[]`):** Synthesizes post-sub_case `kind="paired_mode_boost"` criteria for (1) cross-arm boost (`hit_arm.tps_median / miss_arm.tps_median >= md_target * 0.90`), (2) multi-turn radix benefit (`>= 1.5x`), (3) cache-shape benefit (`ttft_cold_ms / ttft_warm_ms >= 1.5x`), and (4) TC-Release headline TPS (`max(sub_case.tps_max) >= md_target * 0.90`).

---

## Criteria evaluation and WL status aggregation

| Criterion `kind` | Evaluation summary |
|---|---|
| `tps_gate` / `ttft_gate` | `scope == "q5"` -> SKIP (`quant_not_loaded`); else compare `tps_median` / `ttft_median_ms` (`ttft_max_ms` if `"max"` in text) via `op`. |
| `acceptance_rate` | `m5_mtp_accepted / m5_mtp_drafted` vs `threshold` (SKIP `mtp_did_not_fire` if `drafted == 0` or `mtp_metrics_not_reported` if `None`). |
| `memory_peak` / `memory_delta` | Sum of 4 `mem_*_mb` fields (in GB for peak; last-iter minus first-iter MB for delta, scoped to `kv` / `gdn` / all) vs `threshold`. |
| `radix_cache_hit_rate` | `m2_radix_matched_tokens / (matched + replayed) * 100` vs `threshold` (`0` when `!m2_radix_hit`). |
| `e2e_latency_budget` / `output_token_count` | `mean(prefill_ms) + mean(decode_ms)` (`s` or `ms`) / `mean(completion_tokens)` vs `threshold`. |
| `boolean_error` | `No OOM`/`No errors`/`0 errors` -> PASS iff zero iter errors; `finish_reason: stop`/`Ends on stop` -> PASS iff last iter `stop`/`end_turn`; else SKIP `server_metric_not_exposed`. |
| `stability` | `stdev / mean * 100` on `iter_decode_tps` or `iter_ttft_ms` (SKIP `insufficient_iters_for_variance` if `< 2` iters, `not_implemented` for monotonic). |
| Non-evaluable (`speedup`, `manual_eval`, `reference_table_row`, `expert_union_size`, `feature_marker_present`, `percent_diff`, `r_squared_linearity`, `unknown`) | SKIP with typed reason (`requires_paired_mode_control`, `requires_external_eval`, `informational_table_row`, etc.). |

WL `status`: transport/HTTP error or `failed > 0` or Required-feature gate -> `FAIL`; `passed > 0 and failed == 0` -> `PASS`; `passed == 0 and failed == 0` -> `PENDING` (`tps_vs_threshold = f"{'+' if delta >= 0 else ''}{delta:.1f}"`).
