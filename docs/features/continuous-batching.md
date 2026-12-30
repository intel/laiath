---
feature_id: continuous-batching
feature_name: Continuous Batching
status: DONE
last_reviewed: 2026-10-26
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
type: feature_spec
---

# Feature: Continuous Batching

Code anchors are given as file and symbol names (line numbers are not pinned, as they drift). Paths are under `laiath/crates/`.
`state.rs` = `laiath-engine/src/state.rs`; `scheduler.rs` = `laiath-runtime/src/scheduler.rs`;
`lib.rs` = `laiath-engine-base/src/lib.rs`;
`batched_decode.rs` (Qwen) = `laiath-engine-base/src/model/forward/qwen/batched_decode.rs`;
`verify.rs` (Qwen) = `laiath-engine-base/src/model/forward/qwen/verify.rs`.
See also: `scheduler.md` (scheduler policy, driver loop, admission, bypass paths).

## 1. Summary

- Continuous batching is a decode-side feature. Prefill is never batched across sessions and never batched with decode: each scheduler tick runs the decode / verify / draft work first, then one prefill chunk per Prefilling request, sequentially (`state.rs`). Chunked prefill therefore interleaves with decode at tick granularity (`scheduler.rs`).
- Plain autoregressive (AR) decode batches N sessions x 1 token (`batched_decode_n_sessions_lp_qwen`, `batched_decode_n_sessions_gemma4`), only for greedy, grammar-free sessions, N >= 2.
- Speculative decode batches N sessions x M tokens (M = k+1 seed+draft tokens) in ONE forward pass: `batched_verify_n_sessions_m_qwen` (Qwen MTP, DFlash2), `batched_verify_n_m_gemma4` (Gemma 4 MTP). Draft steps are also run over N sessions.
- "One forward pass" is not "one kernel launch per op". Per layer: GDN conv/recurrence, projections, norms, MoE (when its fused path is eligible), LM head and argmax are single launches over all rows; FA KV-write is a host for-loop over sessions; FA SDP is one launch only for eligible bf16-paged shapes and a per-session loop otherwise (section 3).
- On AR, sampled (temperature > 0) and grammar sessions always decode solo; a sampled request served by an MTP or DFlash2 scheduler arm shares the batched verify and draws from its own rows (`speculative-request-kind-routing.md`).

## 2. Scope

| Phase | Batched across sessions? | Entry point | Notes |
|---|---|---|---|
| Cold / chunked prefill | No | `run_prefill_chunk` per action (`state.rs`) | one chunk per Prefilling request per tick, executed sequentially after decode work |
| Full radix hit, first decode | No | `run_first_decode_after_cache_hit` (`state.rs`) | per session |
| AR decode, greedy, no grammar, >= 2 sessions | Yes, N x 1 | `state.rs` | falls back to per-session `run_decode_step` on any failure |
| AR decode, temperature > 0 or grammar | No | `run_decode_step` (`state.rs`) | |
| AR decode, Gemma 4 row wanting logprobs | No | `state.rs` | Qwen logprob rows stay in the batch |
| Qwen MTP verify, >= 2 eligible sessions, same M | Yes, N x M | `step_spec_verify_batched` (`state.rs`) | called from `state.rs` (verify actions) and the chained path (verify chained after draft) |
| Qwen MTP draft, >= 2 sessions | Yes, per draft step | `step_spec_draft_batched` (`state.rs`) -> `batched_mtp_draft_step_n_sessions` (`mtp_qwen.rs`) | the loop over k steps is sequential |
| Gemma 4 MTP draft / verify | Yes, >= 2 sessions | `state.rs` | |
| DFlash2 draft / verify | Yes, in groups of `dflash2_verify_cobatch_width` | `state.rs` | |
| DSpark | No (single session) | `lib.rs` | `max_concurrent` is clamped |
| MTP-head prefill (`AwaitMtpPrefill`) | No | `state.rs` | per session |
| Qwen4Moe AR decode and MTP verify, N sessions | Yes, own host | `qwen4moe_batched.rs` | see `qwen4moe-batched-decode.md` |

## 3. Mechanism

### 3.1 Tick structure

`driver_loop` (`state.rs`) runs on the thread `laiath-engine-driver` (command channel `sync_channel(64)`, `state.rs`). Each tick: drain commands into `handle_open`; `schedule_step`; then in this order: decode batch, spec verify and draft (Gemma 4 MTP and DFlash2 take their own arms), prefill actions, MTP-head prefill sweep, `finalize` for every id in `to_complete`. Non-MTP sessions decode in the AR batch; MTP sessions go through verify/draft batches in the same tick; a session is in exactly one of them.

### 3.2 Qwen AR decode, N sessions x 1 token (`batched_decode_n_sessions_lp_qwen`, `batched_decode.rs`)

Scratch buffers live on `gpu_caches[0]` (the first eligible session) and are reallocated when `multi_seq_len != n` (`batched_decode.rs`). Positions are per session, `pos + mrope_position_delta`.

| Stage | Single launch over N rows, or loop | Site |
|---|---|---|
| token embedding | host `embed_lookup` of N tokens + one H2D | `batched_decode.rs` |
| attn_norm, post-attn norm (fused add+norm), final norm | single launch at M=N | |
| GDN QKV / gate / alpha / beta projections | one multi-M matvec launch each | |
| GDN conv1d+silu+split, recurrence, rms_norm+swiglu | one launch each for all N sessions; per-session state reached through a device pointer array built once per call (one H2D) | `gdn.rs`; kernels `bf16_gdn_kernels.cpp` (conv) (recurrence, grid = `batch_n * n_heads`); pointer bundle `batched_decode.rs` |
| GDN output projection | one multi-M launch | |
| FA Q/K/V projection | one launch at M=N (`fa_forward_kv_only_batched`) | |
| FA KV write | host for-loop over sessions, K and V launch per session (OSCAR: two compress launches per session) | |
| FA SDP | ONE batched-tail launch (`cascade_tail_phase1_nsess_and_merge`) when every session is bf16-paged, `page_size == 64`, head_dim 256 with (16,2) or (24,4) heads, and `cascade_part_regions >= n`; adds `cascade_shared_prefix_sdp` when sessions share a radix prefix and 2 <= n <= 8. Otherwise a per-session loop of `fa_decode_sdp_with_paging`. TQ-paged and OSCAR sessions are always per-session | shape check `attention_qwen.rs` |
| FA output projection | one launch at M=N | |
| MoE / dense FFN | `ffn_forward(..., n)` -> `moe_forward_qwen` at `seq_len = N` (3.5) | `layer_dispatch.rs` |
| LM head | one DPAS GEMM if Q4_0 SOA; else one `quant_matvec_bf16in_kq_m` if 2 <= n <= 15; else a per-row loop | |
| next token | one `laiath_argmax_f32_m` over [N, vocab] when all EOS-mask flags agree, per-row launches otherwise; with any logprob row, `laiath_logprobs_topk_rows`; then one D2H of N i32 | |

Failure of any kernel returns `Err`; the driver then runs each session through `run_decode_step` (`state.rs`).

### 3.3 Gemma 4 AR decode (`batched_decode_n_sessions_gemma4`, `laiath-engine-base/src/model/forward/gemma4/batched_decode.rs`)

Norms, dense MLP, MoE (`moe_forward_gemma4`), final norm, LM head (`quant_matvec_batched_soa_kq`), logit softcap and argmax run at M=N rows. Attention (`gemma4_attn_paged_batched_n`): Q/K/V projection, Q/K/V norm and RoPE at M=N; KV write and `fa_decode_sdp_with_paging` (seq_q = 1) are a host for-loop over sessions; output projection at M=N unless `LAIATH_GEMMA4_BATCHED_OPROJ=0`, which uses a per-session loop.

### 3.4 N sessions x M tokens verify

Qwen (`batched_verify_n_sessions_m_qwen`, `verify.rs`): one forward over `M_total = N*M` rows; all sessions must have the same M; per-row positions `pos+j`.

| Stage | Single launch, or loop | Site |
|---|---|---|
| GDN conv1d + recurrence | one launch each covering all sessions AND all their tokens: `laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify` (`bf16_gdn_kernels.cpp`) and `laiath_esimd_gated_delta_net_bf16_batch_n_m_verify`. Grid = `batch_n * n_heads`; the loop over a session's M tokens is INSIDE the kernel (`for t_local < m_b`). Per-token state snapshots go to `GdnPertokPool` for rollback | `verify.rs` |
| FA Q/K/V projection, output projection | one launch at `M_total` | |
| FA KV write | host for-loop over sessions (TQ branch additionally loops over the M tokens) | |
| FA SDP | (a) shared-prefix cascade (one shared call + one batched tail) when `2 <= n <= 8`, `1 <= m <= 4`, shared prefix > 0, all bf16-paged, shape ok, sessions share one KV backing; else (b) one batched-tail DPAS launch for all N sessions when all bf16-paged and shape ok; else (c) per-session `fa_decode_sdp_with_paging` loop (TQ-paged sessions always take (c)) | |
| MoE / dense FFN | `ffn_forward(..., m_total)` (3.5) | |
| LM head | DPAS GEMM, or `quant_matvec_bf16in_kq_m` in chunks of `MAX_M_PER_DISPATCH` (32, `verify.rs`) rows, or per-row fallback | |
| argmax | host loop over sessions, one `laiath_argmax_f32_m` launch per session over its M rows (per-session EOS mask) | |

After the forward, accept/reject, GDN rollback (`rollback_gdn_to_committed`) and MTP-KV rollback are per session on the host (`state.rs`).

Gemma 4 (`batched_verify_n_sessions_m_gemma4`, `gemma4/verify.rs`): `m == 1` delegates to `batched_decode_n_sessions_gemma4`; `m > 1` runs `batched_verify_n_m_gemma4` (`gemma4/batched_decode.rs`). Non-attention stages run at `M_total` rows (one LM-head matvec + one argmax launch). Attention is a per-session loop: each session runs the complete `gemma4_attn_paged_io` block (own QKV projection, norms, RoPE, KV write, SDP, output projection) at `seq_q = M`, so for M > 1 the attention projections are not batched across sessions.

### 3.5 MoE / FFN at M rows (Qwen)

`moe_forward_qwen` (`laiath-engine-base/src/model/layers/moe_qwen.rs`) takes the row count as `seq_len`. It uses fused M-batched kernels (token x expert-slot grid) when `seq_len > 1`, `bf16_io_ok`, `LAIATH_BATCHED_MOE_FUSED_M != 0`, `n_used == 8` and a supported weight layout: Q4_0 routed+shared experts with 256 experts (`moe_qwen.rs`), or Q4_K/Q6_K layouts with 256, 192 or 144 experts. Otherwise it runs a per-token loop `for t in 0..seq_len`. Dense-FFN models call `dense_mlp_forward` with the row count (`layer_dispatch.rs`); UNVERIFIED: launch structure inside `dense_mlp_forward`.

### 3.6 Draft steps

- Qwen MTP (`batched_mtp_draft_step_n_sessions`, `mtp_qwen.rs`): the k draft steps run sequentially. Inside a step: the five Q4_0 head matvecs (FC, Q+gate, K, V, output) are one `_n_sessions` launch each; norms, RoPE and KV write are per-session loops; SDP is a batched shared-prefix cascade when `cascade_shared_len > 0`, `2 <= n <= 8`, page size 64, tail fits and sessions share one KV pool, else per session. MoE is one router matvec + top-k + `laiath_moe_fused_m` over N rows when `moe_fused_m_ok` followed by one batched LM head and one `laiath_argmax_f32_m`; otherwise MoE and LM head run per session. If the Q4_0 SOA fast path is missing, the whole step runs per session.
- Gemma 4 MTP (`batched_mtp_draft_step_gemma4_n_sessions`, `drafts/gemma4_mtp.rs`): per its doc comment every Q8_0 weight matvec runs once at m = N and only the cross-attention SDP is per session (not independently traced).
- DFlash2 (`dflash2_draft_step_batched`, `spec_decode/dflash2.rs`): one `dflash_forward_batched` per group, lm_head / selector projection / top-k batched at `m = n * drafts`, host candidate selection per session (from doc comments, not independently traced). DFlash2 verify calls `batched_verify_n_sessions_m_qwen` (`dflash2.rs`).

## 4. Eligibility and fallback

| Path | Conditions (all must hold) | Site | Otherwise |
|---|---|---|---|
| AR batch | action is `Decode`; slot not cancelled; `Sampling::Greedy` (`temperature <= 0`); no grammar; Gemma 4: not `want_logprobs`; `gpu_cache` present; >= 2 such sessions; `!cb_disabled`; `ensure_paged_block_capacity` OK for every member | `state.rs` | session goes to `run_decode_step`; if paged capacity fails for any member the whole batch runs sequentially |
| Qwen verify batch | >= 2 sessions in `spec_verify_actions` / chained list; not cancelled; `mtp_state` present; same `draft_tokens.len()+1` as the first session; no grammar; `gpu_cache` present; `!cb_disabled`; list truncated to 16 | `state.rs` | per-session `step_spec_verify`; also used when `step_spec_verify_batched` returns Err |
| Qwen draft batch | >= 2 live draft actions; `!cb_disabled`; `mtp_mode.permits_batching(n)` = `Concurrent { pool_size >= n }`; same k; each session has `mtp_state`, `gpu_cache`, `mtp_block_table_dev` | `state.rs`; `mtp_scratch_pool.rs` | per-session `step_spec_draft` |
| MTP admission | `LAIATH_MTP_SCHEDULER != 0`, `mtp_mode != Disabled`, no grammar, scratch pool present, no `engine.disable_mtp`, not OSCAR KV (unless `LAIATH_OSCAR_MTP=1` with `LAIATH_OSCAR_FUSED_DECODE=1`) | `state.rs`; `dropkv_gate.rs` | request decodes as AR |
| MTP mode | `Concurrent` when `max_concurrent >= 2` (or `LAIATH_MTP_MODE=concurrent`); `SingleLongCtx` when 1 (or `=single`); `Disabled` without MTP weights | `mtp_scratch_pool.rs` | `SingleLongCtx` never batches draft |
| Gemma 4 MTP | draft: >= 2 eligible and equal `spec_k`; verify: >= 2 eligible; admission needs a free Gemma 4 MTP pool slot (only at `max_concurrent >= 2`), no grammar, no `disable_mtp`, not OSCAR | `state.rs` | per-session path |
| DFlash2 | scheduler path only when `max_concurrent > 1` or `LAIATH_DFLASH2_FORCE_SCHEDULER`; no grammar; no `disable_mtp`; group width `dflash2_verify_cobatch_width` (default `min(max_concurrent, 4)`, hard cap 8) | `state.rs`; `lib.rs` | `max_concurrent == 1` takes the synchronous bypass (`state.rs`) |

Size limits: there is no explicit N cap at the AR call site; N is bounded by the scheduler budget `max_concurrent` (section 5). Kernel-level limits: cascade needs `n <= 8`; batched-tail needs `cascade_part_regions >= n` (`MAX_CASCADE_N = 16`, `model/utils.rs`); the Qwen AR `quant_matvec_bf16in_kq_m` LM-head path needs `n <= 15` (else per-row loop); Qwen TQ-paged AR decode supports only the 16/2/256 head shape and `chunk_num <= 64`, otherwise it returns Err and the batch falls back to sequential (`batched_decode.rs`).

Not part of any eligibility filter (the code does not test them): radix hit (shared prefixes are handled by the cascade path), vision (the M-RoPE delta is included in batched positions, `batched_decode.rs`, `verify.rs`).

## 5. Scheduler and lifecycle

- Scheduler: `Scheduler` (`scheduler.rs`), one instance behind `state.scheduler` (mutex). `max_batch_size` = `--max-concurrent` (`lib.rs`).
- Submit: `handle_open` builds a `RequestSlot` and calls `submit` (`state.rs`; `scheduler.rs`); requests wait in a FIFO `VecDeque`.
- `schedule_step` (`scheduler.rs`), `budget = max_batch_size`, each emitted action costs 1:
  1. `Decode` for every `Decoding` request, iterated in `HashMap` order (no sort).
  2. `SpecVerify` for `Speculating(ReadyToVerify)`, then `SpecDraft` for `ReadyToDraft`.
  3. one `Prefill` chunk for every `Prefilling` request, sorted ascending by `ReqId` (arrival order).
  4. admit from the queue front while `budget > 0` and `can_admit`; the admitted request becomes `Prefilling` and emits its first chunk in the same step.
  Admission therefore only happens while emitted actions are below `max_concurrent`, which bounds in-flight requests.
- `can_admit` (`scheduler.rs`): `Conservative { reserved_ratio }` is the only policy; admit when `free_blocks/total_blocks > reserved_ratio`, except that with no active request and a radix tree attached it always admits. The engine passes `reserved_ratio = 0.1` (`lib.rs`).
- Prefill chunk size: arch default (`qwen35moe` 4096, `qwen35` 4096, `gemma4` 2048, others 512; `laiath-model/src/arches.rs`), overridable (section 6). The EWMA-based shrink toward `max_decode_latency_ms` exists in `next_prefill_chunk` (`scheduler.rs`), but the engine sets the budget to `u64::MAX / 2` at init (`lib.rs`), so by default the full configured chunk is issued; a finite `LAIATH_MAX_DECODE_LATENCY_MS` re-enables it (`lib.rs`).
- Concurrent shared-prefix prefill: before running prefill actions the driver can defer a follower request for a tick while an earlier-seq peer with a long common prefix is still pending in the radix tree, and re-run the radix lookup once for the others (`state.rs`).
- Join: after the last prefill chunk, `on_prefill_complete` moves the request to `Decoding` (or `Speculating(AwaitMtpPrefill)` for MTP) (`scheduler.rs`); it joins the decode / verify / draft batches from the next `schedule_step`. The batch is rebuilt every tick; there is no batch barrier.
- Leave: `on_decode_complete` returns true on EOS / extra stop token / `max_new_tokens` (`scheduler.rs`; MTP: `on_spec_verify_complete`); the driver pushes the id to `to_complete` and `finalize` runs at the end of that tick (`state.rs`).
- Cancel: the per-request `cancel` flag is checked when its decode action, verify action, draft action (and again after a batched draft) or prefill action is dispatched; the session gets `Cancelled` and goes to `to_complete`.
- `finalize` (`state.rs`): removes the slot, `scheduler.remove`, releases the MTP / Gemma 4 MTP / DFlash2 pool handles; dropping the session's `GpuSessionCache` releases its GDN pool slot references and FA/MTP block references (`session_cache.rs`).
- Per-session resources in batched mode: each session owns its `GpuSessionCache`, created at its first cold prefill chunk from the shared paged block pool (`state.coord`) and the shared GDN state pool (`state.rs`). Batched kernels receive per-session pointers (GDN state/conv arrays, block tables). Block pool size = `max(max_concurrent * fa_blocks * cushion + 8, 64)`, cushion 2 at `max_concurrent <= 1` or with offload, else 3 (`LAIATH_POOL_CUSHION`) (`lib.rs`). `GdnStatePool` slots: `LAIATH_GDN_SNAPSHOT_SLOTS` (default 16, 12 under offload), reserved-live `max_concurrent + 1` (`LAIATH_GDN_RESERVED_LIVE`) (`lib.rs`).
- Idle: if a tick ran no GPU work but slots remain, the driver blocks in `recv_timeout(50 ms)` instead of spinning (`state.rs`).

## 6. Configuration

| Control | Default | Read at |
|---|---|---|
| `--max-concurrent` (`REngineConfig.max_concurrent`) | 4 | `laiath-api/src/bin/laiath-api.rs:max_concurrent; `laiath-engine-abi/src/lib.rs`; `lib.rs` |
| `--max-ctx` | 8192 | `laiath-api.rs:max_ctx` |
| `LAIATH_DISABLE_CB` (`1`/`true`/`TRUE`/`yes` disables every cross-session gate: AR, MTP verify, chained verify, MTP draft) | off | `lib.rs`; gates `state.rs` |
| `--prefill-chunk-size` / `LAIATH_PREFILL_CHUNK_SIZE` (0 = arch default) | per arch (section 5) | `laiath-api.rs:prefill_chunk_size`; `lib.rs` |
| `LAIATH_MAX_DECODE_LATENCY_MS` | unset = shrink disabled | `lib.rs` |
| `LAIATH_PREFILL_CHUNK` | read in `Scheduler::new` (4096) but overwritten by the engine with the arch default (`lib.rs`); no effect through the engine | `scheduler.rs` |
| `LAIATH_MTP_SCHEDULER=0` | scheduler MTP on | `dropkv_gate.rs`; `state.rs` |
| `LAIATH_MTP_MODE=concurrent` or `single` | by `max_concurrent` | `mtp_scratch_pool.rs` |
| `--no-mtp`, `--mtp-gguf`, per-request extra `engine.disable_mtp` | | `laiath-api.rs:no_mtp`; `state.rs` |
| `--dflash2-cobatch-width` / `LAIATH_DFLASH2_COBATCH_WIDTH` | `min(max_concurrent, 4)`, cap 8 | `laiath-api.rs:dflash2_cobatch_width`; `lib.rs` |
| `LAIATH_BATCHED_MOE_BF16` (`0` = f32 MoE path in batched AR/verify) | on | `batched_decode.rs`; `verify.rs` |
| `LAIATH_BATCHED_MOE_FUSED_M` (`0` disables fused M-batched MoE) | on | `moe_qwen.rs` |
| `LAIATH_CASCADE_SDP` (`0` disables the verify shared-prefix cascade) | on | `verify.rs` |
| `LAIATH_GEMMA4_BATCHED_OPROJ` (`0` = per-session o_proj in the Gemma 4 AR batch) | on | `gemma4/batched_decode.rs` |
| `LAIATH_EOS_MASK_MIN_TOKENS` (EOS masked for the first N generated tokens; values > 64 also suppress EOS stop in MTP verify and mask EOS in the draft argmax) | 4 | `state.rs`; `mtp_qwen.rs` |
| `--pool-cushion` / `LAIATH_POOL_CUSHION`, `--gdn-snapshot-slots` / `LAIATH_GDN_SNAPSHOT_SLOTS`, `LAIATH_GDN_RESERVED_LIVE` | section 5 | `laiath-api.rs:pool_cushion`; `lib.rs` |

## 7. Observability

Per-request feature trace (`RFeatureTrace`, `laiath-engine-abi/src/lib.rs`), filled at finalize (`state.rs`) and mapped to the API `FeatureTrace` (`laiath-api/src/engine.rs`):

| Field | Meaning / bump sites |
|---|---|
| `m3_decode_steps_total` | +1 per decode step of the slot: AR batched (`state.rs`), AR solo, MTP verify batched, MTP verify solo |
| `m3_batched_decode_steps` | +1 for an AR step run in the batched-N path; +1 for any MTP verify round with `verify_tokens.len() >= 2`, whether batched across sessions or single-session. A non-zero value therefore does not by itself prove cross-session batching when MTP is on |
| `m3_batched_draft_steps` | +1 per slot per Qwen batched draft dispatch, per Gemma 4 batched draft, and per Gemma 4 batched verify with n >= 2. UNVERIFIED: DFlash2 bump site |
| `m3_batched_gpu` | ABI field documented as always 0 (`abi lib.rs`); `state.rs` does not assign it. The API-side bool is computed as `m3_batched_decode_steps > 0` (`engine.rs`) |
| `prefill_chunk_count` | prefill chunks of the request |

Scheduler / server metrics:

- `/v1/metrics` (`laiath-api/src/server.rs`): gauges `laiath_queue_depth`, `laiath_running_requests`, `laiath_kv_used_blocks`, `laiath_kv_total_blocks`, histogram `laiath_queue_time_seconds` (`handlers/metrics.rs`), sourced from the engine `engine_scheduler_snapshot` verb. `laiath_scheduler_admitted_total`, `laiath_scheduler_rejected_total`, `laiath_scheduler_queue_depth_p95` are emitted (`handlers/metrics.rs`) but `record_scheduler_event` is only called from `laiath-api/tests/metrics_test.rs`, so they are not fed in production.
- `SchedulerMetrics` (`scheduler.rs`): `admitted`, `rejected_capacity`, `pool_exhaustion_events`, `prefill_chunks_clamped_by_budget`, queue-wait histogram, pool-utilization histogram (written). `rejected_budget` and `chunked_prefill_iterations` are declared and never incremented (no `fetch_add` under `laiath/`). `engine_debug_dump` exposes `active_count`, `queue_len`, `max_batch_size` and pool-utilization p50/p95/p99 (`laiath-engine/src/lib.rs`).
- Log events: tracing `decode_batch_wall` (`state.rs`), `mtp_batched_verify_wall`, `cb_disabled_gate_fired` with `path = ar_decode | mtp_verify | mtp_chain_verify`, `cb_disabled_engine_init` (`lib.rs`); `eprintln` `[laiath] LAIATH_DISABLE_CB=<bool>` at init (`lib.rs`). Env-gated: `LAIATH_TICK_PROFILE` prints `[TICK] total= sched= actions= (decode= prefill= draft= verify=)` (`state.rs`); `LAIATH_DRAFT_PREMISE_LOG` prints `[premise] cb_draft_ticks_total= cb_draft_ticks_ge_2=`; `LAIATH_CASCADE_DIAG` prints `[CASCADE_DIAG]` and `[VERIFY_ROUTE]`.

## 8. Limits

- Prefill is never cross-session batched (section 2).
- On the AR path, sampled (temperature > 0), grammar and (Gemma 4) logprob sessions decode solo; MTP admission also refuses grammar sessions. Since issue 375, the Qwen MTP, Gemma 4 MTP and DFlash2 scheduler arms serve sampled and logprobs requests in the batched verify; a request an arm cannot serve is routed to AR at admission with one `SPEC-ROUTE` or `DF2-ROUTE` line (`speculative-request-kind-routing.md`).
- `--dropkv-budget` is rejected at startup when `max_concurrent > 1` (`dropkv_gate.rs`).
- Gemma 4 with NVMe offload and `max_concurrent >= 2` is refused at init (`lib.rs`).
- DSpark is single-session; `max_concurrent` is clamped (`lib.rs`).
- DFlash2 co-batch width is capped at 8 (`lib.rs`).
- Qwen verify batch is capped at 16 sessions and needs equal M (`state.rs`); the shared-prefix cascade needs `2 <= n <= 8`, `m <= 4`.
- Batched SDP eligibility is all-or-nothing per batch: one non-bf16-paged session (for example TQ-paged) puts the whole batch on per-session SDP (`batched_decode.rs`, `verify.rs`).
- Batched MTP draft needs `MtpOperatingMode::Concurrent` (`max_concurrent >= 2`).
- Gemma 4 N x M verify (M > 1) does not batch attention projections across sessions (3.4).
- Order of decode / verify / draft actions inside a tick is `HashMap` order (`scheduler.rs`); there is no fairness policy beyond "every active session is emitted while budget lasts". Prefill chunks are ordered by `ReqId`.
- Cancel of a request still `Queued` is only observed once it is admitted and its first prefill action is dispatched (`state.rs`; the scheduler has no cancel API, `scheduler.md` section 7).
- UNVERIFIED (not traced): launch structure inside `dense_mlp_forward`; the DFlash2 draft `cb_batched_draft_steps` bump site.

## 9. Tests

- `laiath-core/tests/cb_batch_n_ud_equiv_test.rs` (N batched AR sessions vs solo), `cb_batch_n_m_verify_paged_equiv_test.rs`, `cb_batch_n_m_draft_paged_equiv_test.rs`
- `laiath-engine-base/tests/qwen_verify_parity.rs`, `gemma4_verify_parity.rs`
- `laiath-kernels/tests/gpu_gdn_batch_n_m_test.rs`, `gpu_conv1d_silu_batch_n_m_test.rs`
- `laiath-core/tests/scheduler_concurrent_chunking_test.rs`; scheduler unit tests in `scheduler.rs` (`mod tests`)

## 10. Hadamard-rotated models (Bonsai 27B)

The rotated batched route serves the Hadamard-rotated Ternary Bonsai 27B (PTQ1_0, type 143) for N >= 2 concurrent greedy sessions. Rotated models previously ran per session. `rot_batch_supported` (`forward/qwen/batched_rot.rs`) is true only for the qwen35 dense rotated layout (GDN hybrid, dense FFN); `can_fast` in `state.rs` admits `hadamard.is_none() || rot_batch_supported(..)`. Unrotated models are unchanged.

- **Route.** AR (N x 1), the MTP verify and the chained verify all call `batched_rot_n_m_qwen` (`batched_rot.rs`): one forward over `rows = sum M_s` session-major rows (row = cumsum[s] + j), inside `RowInvariantMultiM` + `DecodeOrderM`. The AR arm is `batched_decode_n_sessions_lp_qwen` (`batched_decode.rs`, `RotGdnIo::Ar`, updates the committed GDN state in place); the verify arm is in `verify.rs` (`RotGdnIo::Verify`, writes per-token state and conv rows into `GdnPertokPool`). Ragged M per session is allowed, k=0 sessions join as M=1 rows. Each row is bit-equal to the solo / N=1 rotated route, so no session influences another.
- **f32 activations.** Logits and hidden states come back as device f32 (`RotBatchOut { logits [rows, vocab], hidden [rows, n_embd], cumsum }`); the GDN state and conv rows of the verify are f32 (the f32 per-token pool, `GdnPertokPool`, per-slot `f32_rows_written` flag) so the per-session rollback restores `conv_f32` rows. The bf16 shadow buffers are synced as the N=1 route does.
- **Launch count.** Each op is one launch over all rows per layer (rotate, PTQ1_0 K1m, conv, GDN, FA, MLP, LM head). K1m splits only above 64 rows (`rot_rows_chunks`). With `LAIATH_ROT_CB_TALLY=1` the tally (`rot_cb_tally`) shows the launch counts are constant in N and M. N x M above the FA token cap (15) is still one batched path (LM head chunks).
- **Echo lines** (rotated models only, on stderr): `[LAIATH] rotated batched route site=<ar|draft|verify|chain> n=<N> m=<M>` on the first step of each new (site, n, m), and the cumulative `[LAIATH] rotated batched counts ar=.. draft=.. verify=.. chain=.. ragged=.. k0_rows=.. truncated=.. seq_fallback=.. draft_loop=..` at each request completion and server drain. The 12-10 line `MTP batched spec skipped: Hadamard-rotated model` is no longer printed.
- **VRAM budget.** need(N, M) = 6232818944 + row x N x (M+1) + kv + 1 GiB, with row = 156893184 B (48 GDN layers x (48 x 128 x 128 x 4 + 3 x 10240 x 4)) and kv = 536870912 B (128 blocks x 64 tokens), plus the MTP blk.64 KV (33554432 B) and the f32 logits / hidden scratch. N=4, M=3 needs about 10403824896 B against the ceiling 31700780544 B (half of RAM, WDDM shared memory on win-igfx-local). The engine applies no N cap.
- **Tests.** `laiath-core/tests/bonsai_cb_n_m_verify_equiv_test.rs`: `rot_cb_verify_n_m_equiv`, `rot_cb_verify_ragged_mixed_accept`, `rot_cb_verify_above_fa_cap`, `rot_cb_tally_constant_in_n_m`, `rot_cb_ar_join_leave`, `rot_cb_r2r_repeat`, `rot_cb_draft_rows_equal_solo`, `rot_cb_serving_entry_tally`.
