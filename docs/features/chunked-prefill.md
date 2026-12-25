---
feature_id: chunked-prefill
feature_name: Chunked Prefill Interleaving
status: DONE
last_reviewed: 2026-10-26
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
type: feature_spec
---

# Feature: Chunked Prefill Interleaving

Code anchors are given as file and symbol names (line numbers are not pinned, as they drift). Paths are under `laiath/crates/`.
`scheduler.rs` = `laiath-runtime/src/scheduler.rs`; `state.rs` = `laiath-engine/src/state.rs`;
`lib.rs` = `laiath-engine-base/src/lib.rs`; `arches.rs` = `laiath-model/src/arches.rs`;
`prefill.rs` (Qwen) = `laiath-engine-base/src/model/forward/qwen/prefill.rs`.
See also: `scheduler.md` (scheduler policy, driver loop, admission, bypass paths).
Classification: IMPLEMENTED (chunking, per-arch default size, interleave with decode). The adaptive EWMA shrink exists but is switched OFF by default (section 3.3). One scheduler counter is declared but never incremented (section 7).

## 1. Summary

- A cold prompt is split by the scheduler into slices of `prefill_chunk_size` tokens. Each scheduler tick issues at most ONE slice per `Prefilling` request; the engine driver runs decode / verify / draft work first, then the slices, sequentially (`scheduler.rs`, `state.rs`). Chunked prefill therefore interleaves with decode at tick granularity, not inside a forward pass; prefill and decode are never fused into one forward.
- Chunk size: per-arch default `qwen35moe` 4096, `qwen35` (dense) 4096, `qwen4exp` 4096, `gemma4` 2048, `minicpm5` 2048, anything else 512 (`arches.rs`). Overrides, in increasing priority: env `LAIATH_PREFILL_CHUNK_SIZE` (CLI `--prefill-chunk-size N`, N=0 means default, translates to that env if unset), then two forced clamps (section 6).
- Chunk 1 runs `prefill_with_cache` (start_pos 0); chunks 2..N run `prefill_from_pos` with `start_pos = session.pos`. GDN recurrent state and conv tail are carried in the session's GPU cache across chunks; FA layers write the chunk's K/V into the paged pool and attend over `[0, start_pos+new_len)`.
- Adaptive EWMA shrink (shrink the next chunk so its projected time fits `max_decode_latency_ms`) is implemented in the scheduler, but the engine sets the budget to `u64::MAX/2` at init, so the configured chunk is issued verbatim unless `LAIATH_MAX_DECODE_LATENCY_MS` is set (`lib.rs`).
- A warm radix hit does NOT chunk across ticks: the whole suffix is replayed inside ONE `run_prefill_chunk` call (a loop over `chunk_size` windows) and the scheduler is advanced by the full prompt length (`state.rs`). Decode is not interleaved during that replay.

## 2. Scope

| Phase / path | Chunked across ticks? | Entry point | Notes |
|---|---|---|---|
| Cold prefill, paged KV (shipped config) | Yes | `run_prefill_chunk` (`state.rs`): chunk 1 `prefill_with_cache`, chunk 2+ `prefill_from_pos` | |
| Cold prefill, non-paged fallback, multi-chunk | Yes | `state.rs`: chunk 1 `prefill_from_pos` at start_pos 0, then `prefill_from_pos` for chunk 2+ | a prompt that fits one chunk takes plain `prefill` |
| Warm radix hit (suffix replay) | No (one tick) | `state.rs` loop over `suffix.chunks(chunk_size)` | `ensure_paged_block_capacity` per window |
| Full radix hit (`token_ids` empty) | n/a | `run_first_decode_after_cache_hit` (`state.rs`); on no logits, cold replay via `reset_prefill_for_replay` (`scheduler.rs`) | |
| MTP head prefill | No (one driver call, after the last main chunk) | `step_spec_mtp_prefill` (`state.rs`), internal chunk loop sized by `LAIATH_PREFILL_CHUNK_SIZE` else arch default (`mtp_qwen.rs`) | gated on scheduler state `AwaitMtpPrefill` (`state.rs`) |
| Gemma 4 with `LAIATH_GEMMA4_FULLSEQ_MOE=1` | No (scheduler chunk widened to `max_ctx`) | `prefill_fullseq_moe_gemma4` (`gemma4/prefill.rs`) | attention still chunked internally at `effective_prefill_chunk_size()` |
| Library path `generate_cached` (bench binaries, not the server) | Own loop | `model/generate.rs` | reads `LAIATH_PREFILL_CHUNK_SIZE`, default 512 (not the arch default) |

## 3. Mechanism

### 3.1 Scheduler tick

`Scheduler::schedule_step` (`scheduler.rs`) builds one action list with a shared `budget = max_batch_size` (sourced from `--max-concurrent`, `lib.rs`; one action costs one slot):

1. `Decode` for every `Decoding` request, `SpecVerify`, `SpecDraft`.
2. Step 2: for every `Prefilling` request, ids sorted ascending (arrival order), emit `Prefill { req_id, token_ids: next_prefill_chunk(..) }`, one slot each. An empty chunk (`None`, prompt already consumed) is emitted as an empty `Prefill`, which the driver treats as a full-cache-hit completion (`state.rs`).
3. Step 3: while budget remains and the queue is non-empty and `can_admit`, pop a request, set it `Prefilling`, record queue wait, and emit its first chunk in the same tick. A capacity refusal bumps `rejected_capacity` (and `pool_exhaustion_events` when the pool is empty) and stops admission for the tick. `can_admit`: free-block ratio > `reserved_ratio` (0.1, `lib.rs`), bypassed when no request is active and a radix tree exists.

Decode-class actions are added first and consume budget first; if `max_batch_size` is exhausted by them, no prefill chunk is emitted that tick (`if budget == 0 { break }`).

`next_prefill_chunk`: slice `prompt_tokens[done..done+effective]`, `done = prefilled_tokens`; `effective` per 3.3. `on_prefill_complete` adds the tokens and, when `prefilled_tokens >= prompt_tokens.len()`, moves the request to `Decoding` (or `Speculating(AwaitMtpPrefill)` if `speculative`).

### 3.2 Engine side, one chunk (`run_prefill_chunk`, `state.rs`)

- Increments `slot.prefill_chunk_count`; records `chunk_start`.
- Paged path (`use_paged`):
  - Chunk 1 (no `gpu_cache` yet, or radix-hit failure fallback): builds `GpuSessionCache`, allocates paged blocks for the chunk, calls `prefill_with_cache`.
  - Chunk 2+: `ensure_paged_block_capacity(last_token_pos)` then `prefill_from_pos(.., start_pos, ..)`.
  - Optional per-chunk radix skip (only with `LAIATH_RADIX_MIDFLIGHT_SHARE=1`, section 5): if another session already published KV covering this chunk and a GDN snapshot exists at exactly `chunk_end`, share the blocks, fork GDN, set `session.pos = chunk_end` and return an empty result without a forward. Never skips the final chunk.
- `prefill_from_pos_qwen` (`prefill.rs`): positions `[start_pos, start_pos+new_len)` (M-RoPE table sliced per axis when present); reuses `gc.chunked_scratch` when its capacity >= `new_len`; per layer: GDN layers call `gdn_forward` with the carried state and `use_conv_history = start_pos > 0`; FA layers compute Q/K/V for the new tokens only, write K/V to the pool and attend over `[0, total_seq_k)`; FFN via `ffn_forward(.., new_len, ..)`. After the layers: final norm + LM head on the LAST row and D2H of all normed hidden rows, unless `LAIATH_SKIP_LM_HEAD` is set; only `laiath-bench` sets it (`laiath-bench/src/int4_pure.rs`), the engine never does, so in the server every chunk (not only the final one) runs the LM head. `session.pos = total_seq_k`.
- Gemma 4 chunk 2+: `prefill_from_pos_gemma4` (`gemma4/prefill.rs`), same `chunked_scratch` reuse; chunk 1: `prefill_with_cache_gemma4`. Both reject `pending_vits` (images) with an error (`prefill.rs`).
- After the forward: MTP slots append this chunk's `all_hidden_states` to `ms.all_hidden_states` (`state.rs`); DFlash2 slots ingest the chunk's captured target hidden rows; a GDN snapshot is captured at the chunk end for every chunk where `pos` advanced (labelled with the honest position `cur`); then `on_prefill_complete(req_id, n_prefilled)` and `on_prefill_chunk_timing(req_id, chunk_elapsed_ms)`, and a `tracing` event `prefill_chunk_wall`.
- Driver outcome classification (`state.rs`): `Advance` (chunk ran; if the request is `Completed` it is finalized; then `try_publish_mid_prefill_radix_entry`), `Defer` (typed `PoolExhausted` and < 5 s since the first defer, `PREFILL_DEFER_BUDGET`: request stays `Prefilling`, the same chunk is re-emitted next tick), `Fatal` (any other error, or the defer budget elapsed: request finishes `CapacityExhausted`/`Error`, chunked scratch and prefill pipeline released). `t_first_defer` is set once per no-progress window: consecutive defers keep it, an `Advance` clears it (`anchor_after_advance`).
- Cancellation is checked before each prefill action (`state.rs`); a cancelled request is finalized without running the chunk.

### 3.3 Chunk size and adaptive shrink

`next_prefill_chunk` (`scheduler.rs`): `configured = prefill_chunk_size`; if `ms_per_token_ewma` is `Some(x > 0)`: `effective = min(configured, max(floor(max_decode_latency_ms / x), MIN_PREFILL_CHUNK_TOKENS))`; else `configured`. `MIN_PREFILL_CHUNK_TOKENS = 128`. When `effective < configured`, `prefill_chunks_clamped_by_budget` is incremented.

`on_prefill_chunk_timing`: pooled across all requests (one EWMA per scheduler, not per request). Sample = `elapsed_ms / min(prefilled_tokens, prefill_chunk_size)` (an estimate: after the first chunk `prefilled_tokens` already includes earlier chunks, so the divisor is the configured size even for a short tail chunk). The first valid sample is discarded as JIT warm-up; later samples are capped at 2.0 ms/token; EWMA with alpha 0.3.

Engine defaults (`lib.rs`): `set_max_decode_latency_ms(u64::MAX / 2)` first (so `budget / x` is huge and the clamp never fires), then the arch default chunk, then the `LAIATH_PREFILL_CHUNK_SIZE` override (only if it parses to n > 0), then `LAIATH_MAX_DECODE_LATENCY_MS` (n > 0), which re-enables shrink. The scheduler constructor's own defaults (4096 chunk read from `LAIATH_PREFILL_CHUNK`, 100 ms budget, `scheduler.rs`) are overwritten by the engine: `LAIATH_PREFILL_CHUNK` has no effect in the server because `set_prefill_chunk_size(arch_default)` always follows (`lib.rs`).

## 4. Eligibility and fallback

| Decision | Predicate | Site |
|---|---|---|
| Request is chunked | `prompt_tokens.len() > effective chunk`; a shorter prompt is one chunk (single `run_prefill_chunk`) | `scheduler.rs` |
| Chunk 2+ takes the continuation path | `slot.gpu_cache.is_some() && slot.session.pos > 0` | `state.rs` (the paged and the non-paged prefill branches) |
| Per-chunk radix skip | not final chunk, `!radix_disabled`, no SWA rank, `!radix_match_gdn_depleted`, `LAIATH_RADIX_MIDFLIGHT_SHARE=1`, matched node resident (tier != OnDisk, non-empty `block_refs`), `matched >= chunk_end`, block table compatible, GDN snapshot exactly at `chunk_end` | `state.rs` |
| Prefill-time refusal on pool exhaustion | `Defer` for up to 5 s, then `Fatal` | `state.rs` |
| Image requests | Qwen chunks carry the overlapping part of each image via `pending_vits_for_images`; Gemma 4 errors on any image | `state.rs`, `prefill.rs` |

## 5. Interactions

| Feature | Interaction | Site |
|---|---|---|
| Continuous batching | Decode / verify / draft actions precede prefill in the tick; prefill chunks of several requests run one after another, scratch reused per chunk. Not fused. See `continuous-batching.md` | `scheduler.rs`, `state.rs` |
| Radix cache | Reuse boundary is derived at the chunk cadence: `step = (chunk_size / page_size) * page_size`; a prompt with no boundary < `prompt_len` (single chunk) falls to cold prefill | `derive_fa_snap_pos`, `state.rs` |
| Radix publish | Default: one publish when prefill completes. `--radix-midflight-share` / `LAIATH_RADIX_MIDFLIGHT_SHARE=1`: publish after every chunk (for genuinely concurrent siblings) | `state.rs`; flag `laiath-api.rs:radix_midflight_share` |
| GDN snapshots | Captured after every advancing chunk via `capture_snapshot_at_chunk_end` | `state.rs` |
| MTP | Per-chunk hidden states accumulated; MTP head prefill runs once after the final chunk | `state.rs` |
| DFlash2 | Chunk hidden rows ingested per chunk; the scheduler chunk is clamped to the DFlash scratch `chunk_t` (no-op today, same source) | `state.rs`, `lib.rs` |
| DSpark | Ctx-ingest slab sized to the same resolved chunk (env else arch default) | `lib.rs` |
| Gemma 4 SWA ring | Ring size S derived from the effective chunk (`c_eff`); SWA sessions never take the per-chunk radix skip | `lib.rs`, `state.rs` |
| Gemma 4 full-seq MoE | `LAIATH_GEMMA4_FULLSEQ_MOE=1` widens the scheduler chunk to `max_ctx` (cold, non-MTP, no radix hit only) | `lib.rs`, `qwen/prefill.rs` |

## 6. Config

| Knob | Default | Read at | Effect |
|---|---|---|---|
| `--prefill-chunk-size N` | 0 = auto | `laiath-api.rs:prefill_chunk_size` | sets `LAIATH_PREFILL_CHUNK_SIZE=N` when that env is unset and N != 0 |
| `LAIATH_PREFILL_CHUNK_SIZE` | unset = arch default | `lib.rs` (also read independently, `mtp_qwen.rs`, `gemma4/mod.rs`) | scheduler chunk; sizing of DSpark/DFlash2 slabs, MTP prefill chunk, Gemma 4 SWA ring |
| `LAIATH_MAX_DECODE_LATENCY_MS` | unset = shrink disabled | `lib.rs` | finite budget re-enables EWMA shrink (floor 128 tokens); env only, no CLI flag found |
| `LAIATH_GEMMA4_FULLSEQ_MOE` | off | `gemma4/mod.rs` | see section 5 |
| `LAIATH_RADIX_MIDFLIGHT_SHARE` / `--radix-midflight-share` | off | `state.rs`, `laiath-api.rs:radix_midflight_share` | per-chunk publish + skip |
| `LAIATH_PREFILL_CHUNK` | 4096 | `Scheduler::new` only (`scheduler.rs`) | overwritten by the engine; no effect in the server (`laiath-bench/src/int4_pure.rs` reads it separately) |

Forced clamps on the scheduler chunk after the env: Gemma 4 full-seq MoE -> `max_ctx` (`lib.rs`); DFlash2 pool -> `min(chunk, pool chunk_t)`. The resolved value is printed at startup: `[prefill] effective prefill_chunk_size = N (max_concurrent=M)` (`lib.rs`), and a `prefill_chunk_size_set` tracing event records the source (`arch_default`, env, or clamp).

Memory note (from the CLI help, `laiath-api.rs:prefill_chunk_size`, not re-measured here): per-session prefill scratch scales with chunk size and concurrent sessions' scratch sums; 4096 x 4 sessions on Qwen 8K inputs can exhaust the device, and a smaller chunk (e.g. 256) bounds it.

## 7. Observability

| Signal | Where | Notes |
|---|---|---|
| `prefill_chunk_wall` tracing event (`req_id`, `was_radix_replay`, `chunk_tokens`, `n_prefilled`, `chunk_elapsed_ms`, `wall_ns`) | emitted `state.rs` | consumed by `MetricsLayer` (`laiath-api/src/metrics_layer.rs`) |
| `/v1/metrics` `prefill_normal_chunk_events_total`, `prefill_normal_chunk_tokens_total`, `prefill_radix_replay_events_total`, `prefill_radix_replay_tokens_total` (label `process`) | `laiath-api/src/handlers/metrics.rs`; `metrics.rs` | one event per `prefill_chunk_wall` |
| `/v1/metrics` `laiath_prefill_duration_us_total`, `laiath_prefill_milliseconds`, `laiath_prefill_seconds` | `handlers/metrics.rs` | per-request prefill duration, not per chunk |
| Feature trace `prefill_chunk_count` (per request; `> 1` = chunked, `1` = single chunk or warm replay) | `state.rs`; ABI `laiath-engine-abi/src/lib.rs`; `laiath-api/src/engine.rs` | |
| Startup line `[prefill] effective prefill_chunk_size = ...` and event `prefill_chunk_size_set` | `lib.rs` | |
| `SchedulerMetrics.prefill_chunks_clamped_by_budget` | `scheduler.rs` | incremented, but not exported by any `/v1/metrics` emitter (`git grep` over `laiath-api/src`: no match) |
| `SchedulerMetrics.chunked_prefill_iterations` | `scheduler.rs` | declared and returned by `snapshot()`/`Debug`, never incremented (asserted to stay 0 in `laiath-core/tests/scheduler_concurrent_chunking_test.rs`) |

## 8. Limits

- Interleaving granularity is one chunk per tick; with the default 4096 / 2048 chunk and the EWMA shrink off, a long chunk delays decode by that chunk's wall time. No latency bound is enforced unless `LAIATH_MAX_DECODE_LATENCY_MS` is set.
- When enabled, the shrink floor is 128 tokens and samples are capped at 2.0 ms/token, so a 100 ms budget gives `floor(100/2.0) = 50 < 128`: at the cap the chunk collapses to the 128 floor (the engine comment at `lib.rs` cites this as the reason shrink is off by default).
- The EWMA is one scheduler-wide value; the timing divisor is approximate (section 3.3).
- A warm radix hit replays its whole suffix in a single tick (not interleaved).
- Every chunk, not only the last, runs the final norm, LM head and an all-rows hidden D2H in the server (`LAIATH_SKIP_LM_HEAD` is bench-only).
- Gemma 4 does not accept image inputs on any prefill entry.
- KV blocks are allocated chunk by chunk, so pool exhaustion shows up mid-prefill as `Defer` then `Fatal`.
- UNVERIFIED: memory headroom or TTFT/ITL deltas of chunked vs atomic prefill. No committed measurement artifact was found.

## 9. Tests

| Test | What it checks |
|---|---|
| `laiath-runtime/src/scheduler.rs` `test_chunked_prefill` | 50 tokens at chunk 20 -> 20+20+10 |
| `scheduler.rs` `test_chunked_prefill_interleave_with_decode` | decode actions precede later chunks |
| `scheduler.rs` `test_prefill_chunk_full_size_without_timing_data`, `test_prefill_chunk_clamped_by_latency_budget`, `test_prefill_chunk_floor_respected_under_extreme_timing` | adaptive clamp and floor |
| `laiath-core/tests/scheduler_concurrent_chunking_test.rs` (`three_request_mixed_length_interleaving`, `chunk_size_parameterized`) | multi-request chunk counts, decode priority, action ordering |
| `laiath-core/tests/gdn_chunk_continuity_matrix_test.rs` (sycl + `LAIATH_TEST_GGUF`) | Next 16 greedy tokens after a chunked prefill equal those after a single-shot prefill, across chunk sizes 32/128/512 and six split positions (near-tie rule: a divergence only passes if the single-shot top-1/top-2 logit margin there is < 3.5 after at least 4 matched steps; 3.5 = 2x the measured 1.65 max logit deviation between chunked and single-shot). State bytes are not compared: prefill state depends on the prefill call length (per-expert MoE arm at 65+ tokens), so chunked and single-shot state differ even when correct |
| `laiath-engine-base/tests/gdn_lifecycle_audit_test.rs` (`test_chunked_prefill_*`) | snapshot allocation at chunk boundaries |
| `laiath-engine-base/tests/gemma4_config_test.rs` `gemma4_e2e_chunked_prefill_decode` (sycl) | Gemma 4 chunk 1 + `prefill_from_pos_gemma4` + decode |
| `laiath-engine/src/state.rs` unit tests `deadline_passed_*`, `classify_chunk_outcome_four_quadrant` | defer / fatal classification |

### Non-aligned radix reuse

The copy-on-write tail defect for non-aligned radix reuse, its fix (one shared COW tail block) and the diagnostic `LAIATH_RADIX_TAIL_DIAG=1` are described in `radix-attention.md`. The adaptive prefill clamp is off by default, so non-aligned snapshots are reached only with `LAIATH_MAX_DECODE_LATENCY_MS` or an explicit odd `--prefill-chunk-size`.
