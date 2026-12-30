---
feature_id: scheduler
feature_name: Scheduler and Engine Driver Loop
status: DONE
last_reviewed: 2026-10-26
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
type: feature_spec
---

# Feature: Scheduler and Engine Driver Loop

Symbols and file names are cited without line numbers. Paths are under `laiath/crates/`.
Aliases: `sched.rs` = `laiath-runtime/src/scheduler.rs`; `state.rs` = `laiath-engine/src/state.rs`;
`eng lib.rs` = `laiath-engine/src/lib.rs`; `base lib.rs` = `laiath-engine-base/src/lib.rs`;
`abi lib.rs` = `laiath-engine-abi/src/lib.rs`; `api engine.rs` = `laiath-api/src/engine.rs`.
Audience: a developer enabling a new model or feature who needs to know what the scheduler decides, what the driver does around it, and what both assume. Kernel-level batching is in `continuous-batching.md`; chunk-size mechanics are in `chunked-prefill.md`; this doc does not repeat them.

## 1. Summary

- The "scheduler" is two things. `Scheduler` (`sched.rs`) is a small GPU-free policy object: a FIFO queue, a `HashMap<ReqId, SchedulerRequest>` of token ids and counters, and `schedule_step`, which returns a flat list of per-request actions. Everything else (tokenization, templating, radix lookup, KV/GDN/MTP resource handling, model calls, sampling, spec-decode rounds, cancel, finalize) is done by the engine driver loop, `driver_loop` (`state.rs`), on ONE thread named `laiath-engine-driver` (`state.rs`).
- `schedule_step` emits, in this order and sharing one budget (`max_batch_size` = `--max-concurrent`): `Decode` per `Decoding` request, `SpecVerify`, `SpecDraft`, one `Prefill` chunk per `Prefilling` request (sorted by `ReqId`), then admits queued requests (each admitted request's first chunk is emitted in the same call) (`sched.rs`). Every non-queued request gets exactly one action per tick (exception: a Qwen request waiting in `AwaitMtpPrefill` gets no scheduler action that tick; the driver's MTP-head prefill sweep handles it, `state.rs`); there is no token budget, no KV-aware admission beyond a free-block ratio. With priority scheduling on (the default only for Qwen3.6-35B-A3B; `--priority-scheduling` for other models) the queue is ordered by (priority, arrival), which is FIFO while every request has the default level, and a strictly higher-priority waiting request preempts a lower-priority running one (section 4.1.1); with `--priority-scheduling=false` the queue is FIFO and a running request is never displaced.
- The driver then executes the actions in a fixed order per tick: decode batch, spec verify/draft, prefill chunks (sequential), MTP-head prefill sweep, finalize (`state.rs`). Prefill is never batched with anything; decode/verify/draft are batched across sessions where eligible.
- Several paths bypass the scheduler entirely and run a whole request synchronously inside `handle_open`, blocking the driver thread (the bypasses listed "with the flag off" are the default for every model other than Qwen3.6-35B-A3B, whose priority default is off): Gemma 4 MTP standalone (no scheduler route: `max_concurrent == 1`, or the pool full with the flag off), Qwen4Moe MTP Solo at `max_concurrent == 1` with the flag off, DSpark, DFlash2 at `max_concurrent == 1` (with `--priority-scheduling` on only a Qwen4Moe target; a qwen35 target takes the scheduler slot), Inkling2 spec, and legacy Qwen MTP at pool size <= 1 when the request gets no scheduler MTP set (section 6.1; with `--priority-scheduling` on and a scheduler route, a request that would bypass runs on the scheduler instead, section 4.1.1 Bypass note).
- The model layer has no trait. The driver calls free functions in `laiath-engine-base/src/model/forward/{qwen,gemma4}`; arch dispatch happens inside the Qwen-named entry points (`is_gemma4(weights)`) and in explicit `is_gemma4` branches in the driver (section 8).

Classification: IMPLEMENTED. Known dead or stale pieces are listed in section 9 (for example `SchedulerOutput.completed` is never filled, `ThinkBudget` is never read).

## 2. Layer boundary

| Layer | Crate / file | Thread | Owns state | Calls |
|---|---|---|---|---|
| HTTP / protocol handlers | `laiath-api` (exe) | tokio workers; one `laiath-dll-dispatcher` thread drains the job channel and spawns a tokio task per request (`api engine.rs`) | per-request router, stop-sequence matching (`api engine.rs`), tool-call parsing, server metrics. No scheduler, no admission cap: `max_concurrent` is only passed to the engine and logged (`laiath-api.rs:max_concurrent`, `server.rs`) | `build_engine_request` (`api engine.rs`), `engine_open`, `engine_poll_event(handle, 200)` in a loop, `engine_cancel` when `tok_tx.is_closed()`, `engine_close` through `HandleGuard` (627, 888-913) |
| ABI | `laiath-engine-abi` (rlib shared by exe and cdylib) | n/a | types only: `REngineRequest` (`abi lib.rs`), `REngineConfig`, `ROutcome`, `RFeatureTrace`; `ENGINE_ABI_VERSION = "0.27.0"` | n/a |
| Engine entry (cdylib) | `laiath-engine` `eng lib.rs`, `handle.rs` | the caller's thread (an API tokio worker) | handle registry (`Mutex<HashMap>`), per-handle `mpsc` event channel and cancel `AtomicBool` (`handle.rs`) | `engine_open`: alloc req id, build channel, `driver::submit(Command)` (`eng lib.rs`); `engine_poll_event` -> `registry().poll` (`handle.rs`, holds the registry mutex across the wait); `engine_cancel` sets the flag (`handle.rs`); `engine_close` sets it too (`eng lib.rs`) |
| Engine driver | `laiath-engine` `state.rs`, thread `laiath-engine-driver` | the single driver thread, spawned lazily by the first `driver()` call (`state.rs`), command channel `sync_channel(64)` | `slots: HashMap<ReqId, RequestSlot>` (`RequestSlot` holds all per-request state), all per-request state: host `Session`, `GpuSessionCache`, sampling, grammar, radix match, MTP/DFlash2 state, event sender | `handle_open`, `schedule_step`, model forward functions, `finalize` |
| Scheduler | `laiath-runtime` `sched.rs` (deps: `laiath-cache`, `hdrhistogram` only, `Cargo.toml`) | called on the driver thread under `EngineState.scheduler: Arc<Mutex<Scheduler>>` (`base lib.rs`); snapshot verbs lock it from API threads (`eng lib.rs`) | `queue`, `requests`, chunk size, EWMA, counters (`sched.rs`) | reads `KVCacheCoordinator.pool()` and `radix_tree()` for utilization and `can_admit` (`sched.rs`) |
| Session / cache layer | `laiath-cache` (`KVCacheCoordinator` `cache.rs`, `BlockPool` `memory.rs`, `RadixTree` `radix.rs`, host `Session` `cache.rs`); `laiath-engine-base/src/model` (`GpuSessionCache` `session_cache.rs`, `GdnStatePool` `gdn_state_pool.rs`, `MtpScratchPool` `mtp_scratch_pool.rs`, Gemma 4 pool 343, DFlash2 pool) | driver thread; `state.coord` is an `Arc<Mutex<KVCacheCoordinator>>` (`base lib.rs`); the radix tree has its own internal locks | block pool, radix tree, GDN snapshot pool, per-session device block tables, MTP/DFlash2 scratch | allocation and refcounts, called from model-side helpers and driver |
| Model forward | `laiath-engine-base/src/model/forward/{qwen,gemma4}`, `model/mtp*.rs`, `drafts/`, `spec_decode/` | driver thread | `state.weights`, scratch buffers on `GpuSessionCache` | kernels |
| Kernels | `laiath-kernels` (SYCL / ESIMD) | work submitted from the driver thread to the in-order device queue | none visible here | n/a |

The engine is a `cdylib` plus `rlib` (`laiath-engine/Cargo.toml` `[lib]`), statically links `laiath-engine-base`, and must not link `laiath-api` (`eng lib.rs`). Without the `sycl` feature `engine_open` returns an error (`eng lib.rs`). `engine_init` builds the one process-wide `EngineState` (`state.rs`); a second `engine_init` with a different `gguf_path` is refused (`state.rs`).

### 2.1 ABI surface the scheduler path touches

- Exported verbs (`eng lib.rs`): `engine_id`, `engine_open`, `engine_poll_event`, `engine_cancel`, `engine_close`, `engine_init`, snapshots (`vram`, `tq_metrics`, `radix`, `offload`, `scheduler`, `debug_dump`), `engine_cache_control`, `engine_gpu_bw_profile`, `engine_set_log_callback`, sysman verbs.
- `REngineConfig` (`abi lib.rs`): `gguf_path`, `gguf_mtp_path`, `dspark_draft_path`, `dflash2_draft_path`, `gguf_mmproj_path`, `max_ctx`, `max_concurrent`, `extras` (untyped KV tail; the engine ignores unknown keys). `max_concurrent` becomes the scheduler `max_batch_size` and sizes the block pool and MTP/DFlash2 pools (`base lib.rs`).
- Per-request, the engine reads only these `REngineRequest` fields: `messages`, `tools`, `max_tokens`, `temperature`, `top_p`, `top_k`, `presence_penalty`, `frequency_penalty`, and `extras` (grep of `request.` / `req.` in `state.rs`). It does NOT read `session_id`, `stop`, `seed`, `deadline_ms`, `min_p`, `repeat_penalty`, `repeat_last_n`, `mirostat`, `tool_choice`, `response_format`, even though the ABI doc says the engine must honor `deadline_ms` (`abi lib.rs`). Structured output reaches the engine only as `grammar.*` extras (`api engine.rs`); stop strings are enforced on the API side (`api engine.rs`).
- Per-request `extras` read by `handle_open` (all string KVs; flags accept `1/true/yes/y`, `api engine.rs`): `engine.thinking`, `engine.thinking_budget`, `engine.max_tokens_explicit`, `engine.disable_mtp`, `engine.logprobs`, `engine.top_logprobs`, `engine.disable_radix`, `engine.cache_session`, `engine.radix_fullprompt_hit`, `engine.agent_type`, `engine.topology`, `engine.evict_policy`, `engine.radix_timing`, `grammar.kind`, `grammar.spec`, `grammar.parallel_tool_calls`, `grammar.named_function` (`state.rs`).
- Events back to the API: per-handle `mpsc` of `RPollOutcome`: `PrefillDone` (`state.rs`), `Content` / `Reasoning` / logprob token events (`emit_token_text`, `state.rs`), terminal `Done(ROutcome)`. The engine sends text, not token ids.

### 2.2 Where the scheduler ends and the model begins

The scheduler hands over only: for `Prefill`, a slice of `prompt_tokens` (`ScheduledAction::Prefill { req_id, token_ids }`, `sched.rs`); for `Decode`, `generated_tokens.last()` as `input_token` (`sched.rs`); for `SpecDraft` / `SpecVerify`, only `req_id` (the driver drops `draft_size`, `state.rs`). Everything the model needs besides that (positions, caches, block tables, hidden-state carry, draft tokens) lives in the driver's `RequestSlot`.

The driver calls into the model layer at these points (imports at `state.rs`):

| Driver site | Model function | Notes |
|---|---|---|
| `run_prefill_chunk` chunk 1 cold (`state.rs`) | `int4::prefill_with_cache` = `prefill_with_cache_qwen` (`forward/qwen/mod.rs`) | dispatches to `prefill_with_cache_gemma4` when `is_gemma4(weights)` (`qwen/prefill.rs`) |
| chunk 2+ and radix-hit replay | `int4::prefill_from_pos` = `prefill_from_pos_qwen` | Gemma 4 branch at `qwen/prefill.rs` |
| non-paged single-shot fallback | `prefill` | `qwen/prefill.rs` dispatches Gemma 4 |
| solo decode | `decode_step_fast`, `decode_step_fast_logprobs`, `decode_step` | `qwen/decode.rs` dispatches Gemma 4 |
| batched AR decode | `batched_decode_n_sessions_lp` (Qwen), `batched_decode_n_sessions_gemma4` | chosen by the driver's own `is_gemma4_arch` |
| Qwen MTP verify | `fast_batched_verify`, `batched_verify_n_sessions_m` (`step_spec_verify_batched`) | |
| Qwen MTP prefill / draft | `mtp::mtp_prefill_soa`, `mtp_draft_step_soa` / `mtp_draft_step_chained`, batched draft `step_spec_draft_batched` | |
| Gemma 4 MTP, DFlash2 | `step_spec_*_gemma4`, `dflash2_draft_step_batched` / `dflash2_verify_step_batched` (`step_dflash2_verify`) | |

So: everything up to and including building the prompt token ids, the radix key, the `GpuSessionCache` and the per-request spec state is driver; the first call that takes `weights` plus a token slice is model.

## 3. Before a forward

### 3.1 Per tick

1. Drain commands (`state.rs`): with no live slots the driver blocks in `rx.recv()` for one command; otherwise `try_recv` until empty. Each command goes through `handle_open` (3.2) before the tick runs, so N simultaneous arrivals are all admitted into `slots` and the scheduler queue first.
2. Lock `coord`, then `scheduler`, call `schedule_step(&coord)`.
3. Spin detector: 5000 consecutive ticks in which every emitted action is a deferred cold prefill logs `driver_spin_deadlock_dump` once.
4. Partition the actions into `decode_batch`, `prefill_actions`, `spec_draft_actions`, `spec_verify_actions`.
5. Deferred NVMe backup for slots that now decode, and one `always`-trigger backup per tick.
6. Execute in order: AR decode, then exactly one of the DFlash2 / Gemma 4 MTP / Qwen MTP spec arms, then prefill, then the AwaitMtpPrefill sweep, then `finalize` for `to_complete` sorted and deduped.
7. If the tick did no GPU work (no decode, draft, verify, executed prefill) and slots remain, block in `recv_timeout(50 ms)` instead of spinning (`ran_gpu_work`).

### 3.2 Per request: `handle_open` (`state.rs`), in order

Everything here runs on the driver thread, so CPU-heavy work (templating, image preprocessing, radix lookup with NVMe restore) stalls every other session's tick.

| # | Step |
|---|---|
| 1 | `build_chat_messages`; on error reject with `InvalidRequest` `Done` and return (no slot, nothing submitted to the scheduler) via `emit_admission_rejection` |
| 2 | Image gates: more than `MAX_IMAGES_PER_REQUEST` (10), arch without vision (`supports_vision`), no usable mmproj weights |
| 3 | Strip historical `<think>`, resolve `engine.thinking` (tri-state) and `engine.thinking_budget` |
| 4 | Tools to spaced-JSON strings for the template |
| 5 | Chat template render and tokenization to `prompt_ids` (`apply_chat_template_with_tools_checked`); error rejects |
| 6 | Radix on, no tools, no images, >= 2 messages: splice the cached token ids of `messages[..N-1]` (`conv_token_cache`) with the new last message |
| 7 | Vision: one `<|image_pad|>` run per image required; CPU `preprocess_image`; expand each placeholder to `n_merged` tokens; precompute the 3-axis M-RoPE table |
| 8 | `radix_persist_len` = prompt length without the generation-prompt scaffold |
| 9 | Admission guards: `prompt_len > max_ctx` rejects; explicit `max_tokens` that overflows `max_ctx` rejects, omitted `max_tokens` is clamped to `ctx_room` (min 1) (`classify_ctx_admission`); DFlash2 prompt >= attend ceiling rejects |
| 10 | Route: acquire a Qwen MTP pool slot or Gemma 4 MTP pool slot; else try the synchronous bypass arms (6.1); else log `mtp_not_used_ar_fallback` and continue as AR |
| 11 | Send `PrefillDone { prompt_tokens }` event; this happens before any prefill compute |
| 12 | Create the host `Session` (`new_paged` when any paged KV backing exists) and set `mrope_positions` |
| 13 | `Sampling::from_request` (`temperature <= 0` is greedy); `want_logprobs` (disabled when MTP is active); `</think>` token id; build the grammar session (`build_grammar_session`, failures silently downgrade to unconstrained) |
| 14 | DFlash2 scheduler slot: acquire pool slot and allocate the per-slot `thc_gpu` buffer (needs `max_concurrent > 1` or `LAIATH_DFLASH2_FORCE_SCHEDULER` / DFlash2 radix) |
| 15 | Radix: key view (image spans replaced by synthetic ids), `req_disable_radix`, `match_prefix_and_lock`, NVMe restore, `reserve_for_insert` when the match covers less than half, tier-4 `RCacheEvent`, replay `snap_pos` choice, full-prompt match dropped to cold unless `engine.radix_fullprompt_hit` |
| 16 | Cold-fallback: matched entry but no usable snapshot -> release the matched-chain lock now |
| 17 | Build `MtpSlotState` (Qwen MTP), set `is_speculative` and `draft_size` (`LAIATH_MTP_DRAFT_SIZE`, clamp 1..8, default 2, `state.rs`; DFlash2 uses `block_size`) |
| 18 | Insert `RequestSlot` with `gpu_cache: None` and `Scheduler::submit(SchedulerRequest{ state: Queued, .. })` |

What is NOT reserved at `handle_open`: KV blocks, GDN slots, and the `GpuSessionCache` itself. They are created at the first prefill chunk (`GpuSessionCache::from_session_with_paged` + `allocate_paged_blocks`, `state.rs`; later chunks call `ensure_paged_block_capacity`; GDN snapshot slots are taken at chunk ends by `capture_snapshot_at_chunk_end`; a live GDN slot is forked only on a radix hit, `session_cache.rs`). With the flag off, the Qwen MTP, Gemma 4 MTP and DFlash2 pool slots are reserved at `handle_open`, in arrival order and before scheduler admission. They are released only in `finalize`. A request beyond the pool size therefore runs as plain AR even if it is admitted to the scheduler first. With `--priority-scheduling` on, Qwen MTP and Gemma 4 MTP (with a pool) take their set at the first prefill action (`spec_take_deferred`), so a queued request holds no set; a failed take finishes the request `Error` (`spec_set_take_failed`), never plain AR. DFlash2 still takes its slot at open.

### 3.3 Admission, budget, cache-hit and defer logic around the first chunk

- `can_admit` (`sched.rs`) is the only admission gate: `free_blocks / total_blocks > reserved_ratio` (engine passes 0.1, `base lib.rs`), bypassed when no request is Prefilling/Decoding/Speculating and a radix tree is attached. It reads only the pool free count, and KV blocks are allocated later, so several requests admitted in one tick all pass the same check.
- Budget: `budget = max_batch_size` (`sched.rs`); one action costs 1. Because each in-flight request emits one action per tick, admission happens only while in-flight requests are fewer than `max_batch_size`. The one exception is `Speculating(AwaitMtpPrefill)`, which emits no action.
- Radix defer (follower waits for a leader), per tick before running prefill actions (`state.rs`), only for slots with a pending reservation, no chunk run yet and no `radix_snap_pos`: if `rt.peer_pending_lcp(prompt, .., self_seq, min_shared = prompt_len/2)` finds a pending peer with a smaller seq, the action is skipped this tick (the scheduler re-emits it next tick); otherwise the slot may re-run `match_prefix_and_lock` once (`radix_relookup_done` latch) and either adopt a warm-replay `snap_pos` and release its reservation or become the leader and keep the reservation.
- Cold first chunk, radix-hit branch, per-chunk skip: `run_prefill_chunk` (`state.rs`) chooses among cold paged, radix-hit (`from_radix_hit` + replay of `radix_insert_tokens[snap_pos..]` inside one call) and the per-chunk skip (only with `LAIATH_RADIX_MIDFLIGHT_SHARE=1`, never the final chunk). Details: `chunked-prefill.md`, `radix-attention.md`.
- Resource-exhaustion handling: a chunk that fails with typed `PoolExhausted` is deferred (request stays `Prefilling`, same chunk re-emitted) for up to `PREFILL_DEFER_BUDGET` = 5 s since the first defer with no chunk advanced in between (an Advance clears `t_first_defer`, `anchor_after_advance`) (`state.rs`); then or on any other error it is `Fatal`.

## 4. How scheduling is decided

### 4.1 `schedule_step` (`sched.rs`)

1. Sample pool utilization percent into a histogram.
2. `Decode` for every `Decoding` request, in `HashMap` iteration order (no sort); `input_token = generated_tokens.last().unwrap_or(0)`; budget -1 each.
3. If budget > 0: `SpecVerify` for every `Speculating(ReadyToVerify)` (HashMap order).
4. If budget > 0: `SpecDraft { draft_size }` for every `Speculating(ReadyToDraft)` (HashMap order).
5. For every `Prefilling` request, ids sorted ascending (arrival order), one `Prefill` chunk each via `next_prefill_chunk`; an exhausted prompt yields `Prefill { token_ids: [] }`; budget -1 each; stops when budget is 0.
6. While budget > 0 and the queue is non-empty: if `can_admit`, pop the queue front, set `Prefilling`, bump `admitted`, record queue wait, emit its first chunk, budget -1; else count `rejected_capacity` (and `pool_exhaustion_events` when the pool is empty) and stop.
7. Return `SchedulerOutput { actions, completed }`; `completed` is always empty.

Decode-class work is emitted first and consumes budget first; if it uses the whole budget no prefill chunk and no admission happens that tick. Fairness: the only explicit policy is arrival-order for prefill chunks (comment). Decode, verify and draft order is `HashMap` order, which matters only when active requests exceed the budget, which admission prevents (3.3).

Chunk size: `next_prefill_chunk` slices `prompt_tokens[done..done+effective]`; `effective = configured` unless the EWMA shrink is armed (engine disables it by default: `base lib.rs`; details in `chunked-prefill.md` 3.3). Slices are not aligned to anything, so a tail chunk can be any length >= 1.

What `schedule_step` does not do: count tokens, consider prompt length for admission, observe cancellation, know whether MTP/DFlash2 pool slots exist, or look at the radix tree beyond the idle bypass. It orders by priority and preempts a running request only when `--priority-scheduling` is on (section 4.1.1); with the flag off it neither orders by priority nor evicts running requests.

#### 4.1.1 Priority queue and preemption (`--priority-scheduling`)

Full spec: `priority-scheduling.md`. Summary of what the scheduler and driver do:

- **Flag and levels.** Priority scheduling is on by default only when the served model is Qwen3.6-35B-A3B and off by default for every other model (`prio_model_default`; `--priority-scheduling` turns it on and `--priority-scheduling=false` turns it off for any model, see `priority-scheduling.md` section 2.2) (`REngineConfig.priority_scheduling`, `Scheduler::set_priority_scheduling`; with `--multicard-devices` it is turned off automatically). Each request carries a level 0 (high), 1 (normal, the default) or 2 (low) from its `priority` field. With `--priority-scheduling=false` the queue is `push_back` FIFO exactly as before and `SchedulerOutput.preempted` is always empty.
- **Queue order.** With the flag on, `submit_prio` inserts by key `(level, ReqId)`; `ReqId` is the arrival key and is never re-issued. A prefill sub-group is never split and keeps its head-of-line rule.
- **Strict-higher rule and triggers.** At the top of `schedule_step` the head of the queue preempts only when its level is strictly lower in number than the victim's. Slot trigger: all `max_batch_size` slots busy. KV/state-pool trigger: `pick_kv_growth_victim` picks the victim (same-or-lower level, with the flag on; see priority-scheduling.md section 2.8); since S3 the driver hook is at the prefill `Defer` arm (`kv_trigger_fires`, typed `PoolExhausted` only). With the flag off (and with the flag on when no victim exists, or on the paths that keep M's outcome, priority-scheduling.md section 2.8), a decode that cannot grow KV ends `finish_reason: "error"` with a `kv pool exhausted during <step>` detail on every decode path except the DSpark, DSpine, Inkling2 and multicard paths, which keep their own failure outcome (generated text kept; `decode_error_detail` in `state.rs`); likewise a prefill that finds no block within 5 s ends 503 with a `kv pool exhausted:` detail (`prefill_fatal_detail`), and a prompt larger than the whole pool is rejected at open with 400 (not checked for DFlash2 slots, bypass-pools mode or a prompt DropKV will evict) (`prompt_never_fits`).
- **Lowest level.** With the flag on, while any non-Completed level-0/1 request exists (queued included), a queued level-2 request is not admitted; a Prefilling level-2 request is parked (`slot`); a running level-2 request is held in its slot (no rows, one batch slot charged) and logs `[laiath/prio] hold req=<id> level=2 on=1` / `on=0`; a KV refusal of a level-0/1 head parks one held request. Anchors: `higher_work_level` `scheduler.rs`, gate `scheduler.rs`, hold print `hold_events` `state.rs`. Full text: `priority-scheduling.md` 2.7.
- **Victims.** Decoding and Prefilling requests (a Prefilling victim only between chunks, which `schedule_step` guarantees because a chunk runs inside one tick); the worst level, then the latest arrival, is picked first, and a group head preempts all-or-nothing. Qwen4Moe `q4m` batch rows and q4m scheduler-MTP slots are victims since S3 (park settles and checkpoints the row, returns the q4m set; resume re-acquires it at the first prefill action). Speculative scheduler slots (Qwen MTP, Gemma 4 MTP, DFlash2, DSpine) are victims since S2: the park commits the emitted tokens, drops the drafts and releases the pool handle (see Park and resume). Never victims: prefill-group members (including q4m prefill-group rows, which keep the open-time acquire) and the bypass paths below.
- **Park and resume.** A victim is parked: `park_preempted` publishes its KV block refs and a GDN snapshot at the current position into the radix tree (a speculative victim publishes only when no KV lies past its committed tokens; private-KV engines and DFlash2 victims never publish, `publish_skip=` on the preempt line), releases the live slot, locks and the spec pool handle, keeps the `RequestSlot` and its generated tokens, and the scheduler re-queues it under its original `ReqId`. Resume re-runs the radix relookup on prompt ++ generated tokens; a refused GDN capture falls back to replay from the best earlier ladder snapshot or cold prefill. A speculative victim resumes through the normal admission path of its spec resource (`reacquire_spec_on_resume`: acquire the pool handle as a new request does, seed the draft state after the replay prefill). A QwenMtp, Gemma 4 MTP, Q4mSched or DSpine victim whose resume take fails finishes `Error` (`spec_set_take_failed`, a pool-sizing bug); only a DFlash2 victim continues as plain AR (log event=mtp_not_used_ar_fallback reason=pool_exhausted_or_concurrent). Decode victims resume by replay, not by exact state; already-streamed tokens are never re-sent.
- **Bypass note.** Requests that run synchronously inside `handle_open` (section 6.1: Gemma 4 MTP standalone at `max_concurrent 1`, Qwen4Moe MTP Solo at `max_concurrent == 1` with the flag off, Qwen4Moe DFlash2 N=1, DSpark, Inkling2 spec, legacy Qwen MTP at pool size <= 1 when the request gets no scheduler MTP set and the bypass is not skipped) are never victims, and while one runs the driver thread does not tick the scheduler, so a higher-priority request waits for it. With the flag on, a request skips a bypass when a scheduler route exists: legacy Qwen MTP bypasses only when the request has no scheduler MTP route (LAIATH_MTP_SCHEDULER=0, or no scheduler MTP pool); with the flag on, Qwen MTP and Gemma 4 MTP (with a pool) take their draft set at the first prefill action (`spec_take_deferred`), so a queued request holds no set; a failed take finishes the request `Error` (`spec_set_take_failed`), never plain AR; DFlash2 on a qwen35 target at `max_concurrent 1` takes the scheduler slot through the force-scheduler lever (`dflash2_force_scheduler`); Qwen4Moe MTP at `max_concurrent 1` takes `Q4mRoute::Scheduler` (set taken at the first prefill action, `q4m_sched_defer_at_open`). The scheduler-MTP, Gemma 4 and DFlash2 slot holders are victims in S2. Trade-off of every bypass that stays (DSpark, Qwen4Moe MTP Solo at `max_concurrent 1` with the flag off, Qwen4Moe DFlash2 N=1, Inkling2 spec, Gemma 4 standalone at `max_concurrent 1`, legacy Qwen MTP without a scheduler route): a higher-level request waits for the whole run, because the driver thread is blocked and the run is not preempted. With the flag off nothing changes except the `gemma4_mtp_accept` log line on Gemma 4 scheduler finalize.
- **Metrics.** `laiath_scheduler_preemptions_total{reason}`, `laiath_scheduler_request_preemptions`, `laiath_scheduler_resume_replayed_tokens_total`, `laiath_scheduler_resume_total{tier}`, `laiath_scheduler_snapshot_capture_refused_total`, `laiath_scheduler_queue_wait_by_priority_seconds{priority}`; log markers `[laiath/prio] preempt`, `[laiath/prio] resume` and `[laiath/prio] hold`.
 The preempt and resume counters count speculative victims too; there is no spec-specific metric.

### 4.2 Request state machine

States: `Queued`, `Prefilling`, `Decoding`, `Speculating(AwaitMtpPrefill | ReadyToDraft | ReadyToVerify)`, `Completed` (`sched.rs`). Slot-side the driver also keeps `SpecPhase` for Qwen MTP (`mtp_scratch_pool.rs`; includes an extra `ReadyToEmit`).

| Transition | Trigger (who) | Site |
|---|---|---|
| new -> Queued | `Scheduler::submit` from `handle_open` | `sched.rs`; `state.rs` |
| Queued -> Prefilling | `schedule_step` admission | `sched.rs` |
| Prefilling -> Prefilling | driver `on_prefill_complete(n)` with `prefilled < prompt_len`; a Defer changes nothing | `sched.rs`; `state.rs` |
| Prefilling -> Decoding | `on_prefill_complete` reaches `prompt_len`, `speculative == false` | `sched.rs` |
| Prefilling -> Speculating(AwaitMtpPrefill) | same, `speculative == true` | `sched.rs` |
| Decoding -> Completed | `on_decode_complete`: EOS (`eos_token_id` or `extra_stop_tokens`) or `generated_tokens.len() >= max_new_tokens` checked AFTER the push | `scheduler.rs:on_decode_complete` |
| AwaitMtpPrefill -> ReadyToDraft | `on_mtp_prefill_complete`: from the driver sweep (Qwen MTP) or inside `run_prefill_chunk` seeding (Gemma 4 MTP, DFlash2) | `sched.rs`; `state.rs` |
| ReadyToDraft -> ReadyToVerify | `on_spec_draft_complete` | `sched.rs` |
| ReadyToVerify -> ReadyToDraft or Completed | `on_spec_verify_complete(accepted+bonus tokens)`; EOS (`eos_token_id` only) or length cap completes | `sched.rs` |
| any -> Prefilling (restart) | `reset_prefill_for_replay` (full radix hit that produced no logits) | `sched.rs`; `state.rs` |
| Completed -> removed | `finalize` -> `Scheduler::remove` | `sched.rs`; `state.rs` |

Cancellation has no scheduler transition: the scheduler has no cancel API. The driver reads the slot's `cancel` flag and pushes the id to `to_complete` (section 7). The scheduler record stays in its old state until `finalize` removes it.

The request completes with exactly `max_new_tokens` generated tokens (`scheduler.rs:test_completion_reason_max_tokens`).

## 5. Multi-session scheduling

### 5.1 What is serialized and what is batched

| Work | Across sessions in one tick |
|---|---|
| `handle_open` of every pending command | serialized, before the tick |
| Greedy AR decode, >= 2 eligible sessions | one batched forward (`continuous-batching.md` section 3.2) |
| Sampled / grammar / Gemma 4 logprob AR decode, or a lone eligible session | sequential `run_decode_step` per session (`state.rs`) |
| Qwen MTP verify, draft; Gemma 4 MTP; DFlash2 | batched across eligible sessions, per-session fallback (`continuous-batching.md` section 4) |
| Prefill chunks | sequential, one chunk per Prefilling request, after all decode-class work |
| MTP-head prefill (`step_spec_mtp_prefill`) | sequential, per session, after prefill |
| `finalize` | sequential, ascending `ReqId` |

Prefill of A interleaves with decode of B only at tick granularity: B's token for this tick is produced first, then A's chunk runs to completion, then the next tick starts. A long chunk therefore sets B's inter-token latency for that tick (no latency bound unless `LAIATH_MAX_DECODE_LATENCY_MS` is set).

### 5.2 Worked example 1: two decoding sessions plus one prefilling (Qwen, greedy, no MTP, `max_concurrent` 4)

Per tick while the third request prefills in several chunks:
1. `schedule_step`: `Decode` x2 (budget 4 -> 2), `Prefill` for the third (budget -> 1); queue empty.
2. Driver: `eligible_batch` = 2 sessions -> `batched_decode_n_sessions_lp` -> one token each (`state.rs`); spec arms see empty lists; then `run_prefill_chunk` for the third request; `on_prefill_complete`.
3. On its final chunk, `run_prefill_chunk` moves it to `Decoding`, builds/keeps its `gpu_cache`, and samples its first token from the chunk logits in the same tick (`state.rs`, `sample_first_decode_token`, EOS suppressed for that token). From the next tick the batch has N = 3.
4. If one of the two decoding sessions has `temperature > 0` or a grammar, `eligible_batch` has 1 member, so both decode via `run_decode_step` one after the other.

### 5.3 Worked example 2: three MTP sessions (Qwen MTP, `max_concurrent` >= 3, greedy, steady state)

1. All three are `ReadyToDraft` after the previous verify. `schedule_step`: `SpecDraft` x3 (no `SpecVerify`).
2. Driver Qwen arm (`state.rs`): `spec_verify_actions` is empty; `live_draft_actions` = 3 and `mtp_mode.permits_batching(3)` (`Concurrent { pool_size >= 3 }`) -> `step_spec_draft_batched` (k draft steps, each batched) -> each session `on_spec_draft_complete` (`ReadyToVerify`) and is added to `chained_verify_eligible`.
3. In the same tick the chained verify runs: sessions with equal M, no grammar, `gpu_cache` present (cap 16) -> one `step_spec_verify_batched`; accept/reject, GDN and MTP-KV rollback and `on_spec_verify_complete` happen per session; each returns to `ReadyToDraft` or `Completed`. One tick = one draft round plus one verify round, `accepted + 1` tokens per session.
4. A new request arriving mid-stream is admitted when `budget` remains (3 actions used of 4): its prefill chunk runs after the verify. After its last chunk it is `Speculating(AwaitMtpPrefill)`; the sweep runs `step_spec_mtp_prefill` in the SAME tick, so it is `ReadyToDraft` for the next tick's draft batch. If `pool_size` is smaller than the draft batch size, `permits_batching` is false and drafts run per session.
5. Gemma 4 MTP and DFlash2 do not chain: verify then draft in one tick, and a session's fresh draft is verified next tick (`state.rs`).

### 5.4 Worked example 3: a cold peer and a warm follower (radix, same long prompt)

Case A, follower arrives while the peer's prefix is not yet published:
1. Both `handle_open` calls run before tick 1 (the drain loop). Each misses in the radix tree, and each registers a pending reservation with a seq number.
2. Tick 1: `schedule_step` emits `Prefill` for both. The driver's defer filter runs the leader (smaller seq: no smaller peer) and skips the follower. The leader's first chunk runs; the follower consumed no GPU time. A tick where every prefill is deferred does no GPU work and waits up to 50 ms for a command.
3. After each successful chunk `try_publish_mid_prefill_radix_entry` takes the leader's reservation. With default flags the publish gate returns `None` until prefill completes (`mid_prefill_publish_gate`; midflight publish is off unless `LAIATH_RADIX_MIDFLIGHT_SHARE=1`), so for a multi-chunk prompt the taken reservation is dropped after the first chunk and the follower stops deferring and cold-prefills in lockstep without sharing. For a prompt that fits one chunk the leader publishes at prefill end (which completes the reservation) and the follower's next-tick relookup hits. The dropped reservation releases the pending entry: an uncompleted `PrefixReservation` calls `finish_reservation` in its `Drop` impl (`laiath-cache/src/radix.rs`). Behaviour at runtime was read from the code only, not observed.
4. With `LAIATH_RADIX_MIDFLIGHT_SHARE=1` the leader publishes after every chunk, waking the follower to harvest a snapshot and warm-replay; later chunks of the follower can be skipped by the per-chunk skip.

Case B, follower arrives after the leader finalized: `handle_open` hits at admission and picks `radix_snap_pos`; the follower's first `Prefill` action runs `from_radix_hit` and replays the whole suffix inside ONE `run_prefill_chunk` call, then advances the scheduler by the full prompt length (`state.rs`). Other sessions' decode waits for that whole replay; the `token_ids` slice the scheduler passed is not used for the replay.

## 6. Speculative decoding in the scheduler

Kinds: Qwen MTP (embedded NextN head or `--mtp-gguf`), Gemma 4 MTP (frozen-KV head), DFlash2, DSpark. Per-feature mechanics are in `mtp-speculative-decoding.md`, `gemma4-mtp-speculative-decoding.md`, `dflash-speculative-decoding.md`.

| | Qwen MTP | Gemma 4 MTP | DFlash2 | DSpark |
|---|---|---|---|---|
| Goes through the scheduler | yes, when a pool slot was acquired | yes, when a pool slot was acquired (pool exists only at `max_concurrent >= 2`, `base lib.rs`) | yes at `max_concurrent > 1` or `LAIATH_DFLASH2_FORCE_SCHEDULER` / DFlash2 radix | never (bypass) |
| Admission | `LAIATH_MTP_SCHEDULER != 0`, `mtp_mode != Disabled`, no grammar, pool present, no `engine.disable_mtp`, not OSCAR (`state.rs`) | same minus pool/mode terms | no grammar, no `engine.disable_mtp` | `dspark_route_eligible`: loaded, no grammar, no `disable_mtp`, no images, `temperature <= 0` (`model/config.rs`) |
| Per-slot state owner | `RequestSlot.mtp_state: MtpSlotState` (`mtp_scratch_pool.rs`) | `mtp_gemma4_state` (built in `seed_gemma4_mtp_slot`, `state.rs`) | `dflash2_state`, `dflash2_thc_gpu`, pool handle (built in `seed_dflash2_slot`) | internal |
| Scheduler states used | all three `SpecState`s | skips AwaitMtpPrefill work: seeded inside `run_prefill_chunk` | same | none |
| Draft | `step_spec_draft` / `step_spec_draft_batched`; k = `LAIATH_MTP_DRAFT_SIZE` (default 2) | `LAIATH_GEMMA4_MTP_K` (1 or 2, default 2) | block-size draft (`block_size`) | n/a |
| Verify and rollback | driver computes accepted count, `rollback_gdn_to_committed`, MTP-KV `set_kv_pos` | `step_spec_verify_gemma4` / `gemma4_verify_round_m` | `dflash2_verify_step*` does accept/rollback/stop-scan itself (`state.rs`) | n/a |
| Chains draft and verify in one tick | yes | no | no | n/a |

What the scheduler decides: only which phase a speculating request is in and that it gets one action per tick. What the driver/model does: draft token production, verify forward, accepted-prefix computation, GDN/KV rollback, EOS stop scan, emitting tokens, telling the scheduler `on_*_complete`. The scheduler never sees draft tokens. Its own stop check in `on_spec_verify_complete` compares only `eos_token_id` (`sched.rs`), not `extra_stop_tokens`; Gemma 4 MTP verify does its own stop check with literal ids `eos`, `1` (`state.rs`).

Speculative decode is greedy: MTP prefill, verify and the Gemma 4 / DFlash2 step functions use `argmax` and never read `slot.sampling` (`state.rs`; no `sampling` / `temperature` reference in the Gemma 4 / DFlash2 step functions), and the admission predicates above have no temperature term (except DSpark). A `temperature > 0` request that lands on an MTP, Gemma 4 MTP or DFlash2 scheduler slot therefore decodes greedily. Qwen MTP also disables logprobs for the request (`want_logprobs = req_logprobs && !mtp_active`).

Pool-slot admission is first-come at `handle_open` (section 3.2). Exhaustion fallback: Qwen MTP -> legacy bypass if `pool_size() <= 1` else plain AR (flag off; with the flag on the set is taken at the first prefill action and a failed take finishes the request `Error`, `spec_set_take_failed`); Gemma 4 MTP -> standalone bypass at `max_concurrent 1`, with the flag on and a pool the deferred take applies and a failed take finishes `Error`; DFlash2 scheduler slot -> AR (`req_disable_radix` keeps radix off for such slots); DSpine pool slot: flag off a busy pool is `slot_busy` -> AR as today, flag on the index is taken at the first prefill action and a failed take finishes `Error` (`spec_set_take_failed`). A parked QwenMtp, Gemma 4 MTP, Q4mSched or DSpine victim whose resume take fails finishes `Error` (`spec_set_take_failed`); only a DFlash2 victim continues as AR (`pool_exhausted_or_concurrent`).

### 6.1 Scheduler bypass paths (synchronous, on the driver thread)

Each runs a complete request inside `handle_open`, then returns; `slots`/`Scheduler` never see the request and the driver cannot tick other sessions until it returns (`handle_open` `state.rs`). With `--priority-scheduling` on, each bypass below stays a bypass with the trade-off "a higher-level request waits for the whole run"; the paths that have a scheduler route are not listed because the flag skips their bypass (Gemma 4 MTP with a full pool, DFlash2 on a qwen35 target at `max_concurrent 1`, legacy Qwen MTP with a scheduler MTP route).

| Path | Condition (all) | Site |
|---|---|---|
| Gemma 4 MTP standalone | no Gemma 4 pool slot acquired, Gemma 4 MTP weights + `mtp_gemma4_scratch`, no grammar, no `disable_mtp`, not OSCAR; with the flag on only when there is no pool (`max_concurrent 1`); a full pool bypasses only with `--priority-scheduling=false`; with the flag on and a pool the set is taken at the first prefill action and a failed take finishes `Error` | `gemma4_standalone_taken` `state.rs` |
| Inkling2 spec | `inkling2_loop` target with a loaded draft, `Inkling2Route::Spec` | `run_inkling2_spec` `state.rs` |
| DSpark | `dspark_route_eligible` | `run_dspark_speculative_qwen` `state.rs` |
| Qwen4Moe DFlash2 N=1 | DFlash2 weights, `max_concurrent == 1`, Qwen4Moe target, a request kind DFlash2 serves (`dflash2_kind_reason` is `None`), no force-scheduler lever, no grammar, no `disable_mtp`, pool slot acquired; the qwen35 target stays on this bypass with the flag on (its solo route serves radix itself) | `run_dflash2_speculative_qwen` `state.rs` |
| Qwen4Moe MTP Solo | Qwen4Moe MTP weights, `max_concurrent == 1`, eligible greedy request (log `[q4m_mtp] route=mtp`), `--priority-scheduling` flag off; with the flag on the same request takes `Q4mRoute::Scheduler` (set taken at the first prefill action, deferred take; log `[q4m_mtp] route=sched`) and is not a bypass | `Q4mRoute::Solo` `state.rs`; flag-on `Q4mRoute::Scheduler` arm `state.rs` |
| Legacy Qwen MTP | no scheduler MTP slot, not (`--priority-scheduling` on and the request has a scheduler MTP route), MTP weights + `mtp_scratch`, no grammar, no `disable_mtp`, not OSCAR, `mtp_mode.pool_size() <= 1`, images within the cap | `legacy_mtp_bypass_taken` `state.rs` |

They publish a radix entry only at request end (log `mtp_legacy_bypass_entered`, `state.rs`) and cannot run DropKV. Cancel per path: legacy Qwen MTP reads `cancel` only after generation (`cancelled` `state.rs`), to gate the radix insert and the terminal outcome; DSpark checks it per emitted token (`on_token` `state.rs`: the callback returns false once `cancel` is set); the DFlash2 N=1 bypass loop ignores it (`cancel` `state.rs`: `let _ = &cancel;`, "no mid-generation cancel check inside the round loop"), which with the flag on affects only a Qwen4Moe or Qwen3.8-27B DFlash2 N=1 target; the Gemma 4 standalone loop checks it inside the round loop (`cancelled_now` `state.rs`) and again at the end (`cancelled` `state.rs`).

## 7. Completion, cancel, error and release

| Event | Where detected | What happens |
|---|---|---|
| EOS / length (AR) | `on_decode_complete` returns true; driver sets `finish_reason` Stop/Length and re-reads `req_state == Completed` | `to_complete` (`state.rs`) |
| EOS / length (spec) | `on_spec_verify_complete` | `to_complete` after `get_request(..).state == Completed` |
| Cancel | slot `cancel` flag, polled with `Acquire` when the request's decode, verify, draft, or prefill action is dispatched | `finish_reason = Cancelled`, `to_complete`. A request still `Queued` is only seen when it is admitted and its first prefill action arrives. A cancelled follower in the defer filter is skipped before its cancel check |
| Admission rejection | `handle_open` | `Done(InvalidRequest, error_detail)` and return; no slot, no scheduler entry |
| Decode / verify step error | `Err(())` from the step functions | `finish_reason = Error` with `error_detail` via `record_decode_error` or the call-site `Error` assignment; otherwise the slot default `CapacityExhausted` survives |
| Prefill Fatal | `classify_chunk_outcome` | `CapacityExhausted` (or an already-set `Error`), release chunked scratch and prefill pipeline, device-fault reset when `is_gpu_device_fault` |
| Defer | typed `PoolExhausted` within 5 s | request stays `Prefilling` |
| Driver thread panic | `run_driver` wraps `driver_loop` in `catch_unwind` and swallows the result | the thread ends; later `submit` fails with `driver thread closed` (`eng lib.rs`); open handles fail at `poll` with `worker channel closed before terminal event` (`handle.rs`) |

`finalize` (`state.rs`) releases, in order: slot removed from `slots` and `record_completed_req_id`; pending radix reservation completed; `Scheduler::remove` and the completion reason read first; Qwen MTP, Gemma 4 MTP and DFlash2 pool handles; radix match unlocked (unless already unlocked early) and, when not cancelled, `completion_tokens > 0` and DropKV allows it, the radix entry inserted with block refs and GDN snapshots (18789-19568; entry insert details are in `radix-attention.md`); pending GDN snapshots released; `finish_reason` overridden from the scheduler's `CompletionReason` and then by cancel; the `ROutcome` and `RFeatureTrace` built; utf-8 tail flushed as a final event; terminal `Done` sent. The `GpuSessionCache` is dropped when `slot` goes out of scope after `Done` is sent (except the DropKV path, which drops it first, 19816-19820). Its `Drop` releases the chunked scratch, GDN arenas, SWA ring slot, live and pending GDN slot refs, and FA/MTP block refs (`session_cache.rs`).

## 8. Scheduler-facing contract a model must satisfy today

Facts the code requires; the call-level contract of the forward functions is documented in [model-forward-contract.md](model-forward-contract.md).

Scheduler-side assumptions (`sched.rs`, `schedule_step`):
- The whole prompt is tokenized up front into `Vec<u32>`; one `eos_token_id` plus `extra_stop_tokens` (`state.tokenizer.extra_stop_tokens()`, `state.rs`).
- Each in-flight request advances by one action per tick; prefill progress is whatever the driver reports through `on_prefill_complete(n)`; the scheduler never measures it.
- All sessions share one `max_ctx`, one KV block pool and one scheduler `max_batch_size`.
- Chunk slices are not aligned: a model must accept any chunk length >= 1 (UNVERIFIED for very short tails; the floor comment at `sched.rs` says projections below 16 tokens take a different numeric path).

Driver-side requirements on the model layer:
- `ModelWeights` / config fields read by the driver: `config.arch`, `arch_tag`, `layer_types` (Gdn / FullAttention / ...), `n_kv_heads`, `head_dim`, `hidden_size`, `config.gdn_geometry()`, `is_gemma4()`, `supports_vision()` (`state.rs`); per-arch tables in `laiath-model/src/arches.rs` (`default_prefill_chunk_size`, `thinking_default_when_unset`, `supports_thinking`).
- Tokenizer: `apply_chat_template_with_tools_checked`, `apply_chat_template_checked`, `eos_token_id`, `extra_stop_tokens()`, `token_id("</think>")`, `arch()` (`state.rs`).
- Prefill functions must return a `ForwardResult` whose `logits` are the host f32 logits of the LAST position of the chunk (used for the first token on the final chunk, `state.rs`); MTP needs `all_hidden_states` for every chunk; Gemma 4 MTP needs `hidden_state`; DFlash2 needs the target-layer tap installed through `phase_state::set_extract_layers_gpu_bf16`.
- Prefill is called as chunk 1 `prefill_with_cache(session.pos == 0)` then `prefill_from_pos(start_pos = session.pos)`; the model advances `session.pos`. Both receive `pending_vits` (images) and an out-param for newly computed embeddings (`state.rs`). Gemma 4 rejects non-empty `pending_vits` (`qwen/prefill.rs`).
- Decode: `decode_step_fast` (greedy, device argmax, `mask_eos` for the first `LAIATH_EOS_MASK_MIN_TOKENS` tokens, default 4, `state.rs`), `decode_step_fast_logprobs`, `decode_step` (host logits for sampling or grammar). The driver substitutes the forced `</think>` id and feeds the scheduler the same token it emitted.
- Batched decode and verify entry points are selected by the driver per arch; there is no registration mechanism for a new arch's batched path. A new arch must add its branch in the driver (and the `is_gemma4`-style dispatch in the Qwen-named entry points) or fall back to the solo path.
- Session cache (`GpuSessionCache`, `GdnStatePool`) must support what the driver calls: paged block table creation and growth (`from_session_with_paged`, `allocate_paged_blocks`, `ensure_paged_block_capacity[_self]`), radix reuse (`from_radix_hit` incl. GDN fork or GDN-free derivation, `state.rs`), chunk-end snapshot capture (`capture_snapshot_at_chunk_end`), `release_chunked_scratch`, and for spec decode `rollback_gdn_to_committed` plus a per-token GDN pool (`GdnPertokPool`).
- Radix snapshot selection branches on the presence of GDN layers: no GDN layers (Gemma 4 style) derives replay boundaries from chunk cadence, GDN layers use stored snapshot positions (`state.rs`). A 1-token replay window is excluded for GDN models (`state.rs`).
- Spec-decode slots additionally need a scratch pool sized to `max_concurrent` created in `EngineState::from_config` (`base lib.rs`), and the `ReadyToDraft` seed (Gemma 4 / DFlash2) or the AwaitMtpPrefill sweep (Qwen MTP).

## 9. Config surface and observability

| Control | Default | Read at |
|---|---|---|
| `--max-concurrent` (`REngineConfig.max_concurrent`) | 4 | `laiath-api.rs:max_concurrent; `base lib.rs`; clamped for DSpark (`base lib.rs`) |
| `--max-ctx` | 8192 | `laiath-api.rs:max_ctx` |
| `LAIATH_PREFILL_CHUNK_SIZE` / `--prefill-chunk-size`; `LAIATH_MAX_DECODE_LATENCY_MS` | arch default; shrink off | `base lib.rs` (see `chunked-prefill.md`) |
| `LAIATH_DISABLE_CB` | off | `base lib.rs` (see `continuous-batching.md`) |
| `LAIATH_MTP_SCHEDULER` (0 disables scheduler MTP), `LAIATH_MTP_MODE`, `LAIATH_MTP_DRAFT_SIZE`, `LAIATH_GEMMA4_MTP_K`, `LAIATH_OSCAR_MTP` | on / by `max_concurrent` / 2 / 2 / off | `dropkv_gate.rs`; `mtp_scratch_pool.rs`; `state.rs` |
| `LAIATH_DFLASH2_FORCE_SCHEDULER`, `LAIATH_DFLASH2_RADIX` | `FORCE_SCHEDULER` off; `RADIX` unset = on for Qwen3.8-27B at any `--max-concurrent` when it fits device memory (else off; see the fit gate in dflash-speculative-decoding.md) and Qwen4Moe with a radix route, `0` off | `state.rs` |
| `LAIATH_RADIX_MIDFLIGHT_SHARE` | off | `state.rs` |
| `LAIATH_EOS_MASK_MIN_TOKENS` | 4 | `state.rs` |
| Hard-coded: admission `reserved_ratio` 0.1; defer budget 5 s; idle wait 50 ms; command channel 64; image cap 10; Qwen verify batch cap 16; spin dump after 5000 ticks; EWMA alpha 0.3, chunk floor 128, sample cap 2.0 ms/token | | `base lib.rs`; `state.rs`; `sched.rs` |

Observability that exists and is fed:
- `engine_scheduler_snapshot` (`eng lib.rs`): `queue_depth` = `queue_len()`, `running_requests` = `active_count - queue_len`, KV used/total blocks, queue-wait histogram (`SchedulerMetrics::record_queue_wait_ms` at admission, `sched.rs`), consumed by `/v1/metrics` (`laiath-api/src/handlers/metrics.rs`).
- `engine_debug_dump` scheduler block: `active_count`, `queue_len`, `stats()`, pool utilization p50/p95/p99 (`eng lib.rs`; histogram sampled each `schedule_step`, `sched.rs`).
- Per-request: `RFeatureTrace` (`state.rs`) incl. `prefill_chunk_count`, `m3_*` counters, `m5_*` MTP counters, `m2_radix_*` (field-by-field in `continuous-batching.md` section 7); `ROutcome` `prefill_ms`, `decode_ms` (active GPU time only), `ttft_ms`, `session_slot`.
- Driver events: `prefill_chunk_wall`, `radix_relookup_hit`, `radix_prefill_defer` (debug), `driver_spin_deadlock_dump`, `admission_rejected_*`, `mtp_not_used_ar_fallback`, `mtp_legacy_bypass_entered`, `decode_step_failed` (also `eprintln` because the code comment says the DLL has no subscriber), env-gated `LAIATH_TICK_PROFILE` line.

Declared but not fed: `SchedulerMetrics.admitted`, `rejected_capacity`, `pool_exhaustion_events`, `prefill_chunks_clamped_by_budget` are incremented but read by nothing outside `sched.rs` and tests (no production reader found by `git grep`); `rejected_budget` and `chunked_prefill_iterations` are never incremented; `laiath_scheduler_*` metrics rely on `record_scheduler_event`, which only tests call (`laiath-api/src/metrics.rs`).

Stale or dead items to know about: `SchedulerOutput.completed` always empty; `SchedulerRequest.think_budget` (`ThinkBudget`) is set to `Auto` and never read; `CapacityPolicy::default()` is 0.2 but the engine passes 0.1; `Scheduler::new` reads `LAIATH_PREFILL_CHUNK` but the engine overwrites it; comments in `sched.rs` mention `c3_admit_cold_prefill` / `admit_policy`, which do not exist in the tree (`git grep`).

## 10. Limits and unverified items

- One driver thread: every `handle_open` cost, every bypass request, every NVMe restore at admission and every prefill chunk delays all other sessions. Command submission blocks the API caller when 64 commands are queued (`state.rs`).
- No KV-aware admission; pool exhaustion shows up mid-prefill as Defer then Fatal.
- KV exhaustion while growing: with `--priority-scheduling` off the behaviour is M's (a prefill waits the 5 s `PREFILL_DEFER_BUDGET` then gets a 503 with detail; a decode ends `Error` with detail). With the flag on, a growth failure parks one running request instead (the KV growth park, "V"): see `docs/features/priority-scheduling.md` section 2.8.
- `handle.rs` holds the registry mutex while waiting for an event, so `engine_cancel` from another thread can wait for the pollers' deadline (the API polls with 200 ms, `api engine.rs`).
- UNVERIFIED: a Qwen MTP slot in `AwaitMtpPrefill` whose `all_hidden_states` is `None` and `mtp_kv_from_shared` false is not a sweep candidate (`state.rs`) and the scheduler emits no action for that state, so it would stall; no path producing this was found.
- UNVERIFIED: which path today emits an empty `Prefill` action (the driver treats it as a full-cache-hit completion, `state.rs`); the per-chunk skip never skips the final chunk.
- Engine `tracing` events reach the API log: the cdylib installs a local `ForwardingSubscriber` (`laiath-engine/src/log_bridge.rs`) that forwards every event through the `engine_set_log_callback` extern-C callback (`eng lib.rs`); the host re-emits them in `laiath-api::log_sink`, rewriting the target to `laiath_engine_bridge` and filtering by `RUST_LOG` on the real engine-side target. Spans are not forwarded.

## 11. Tests

- `laiath-runtime/src/scheduler.rs` `mod tests`: submit/decode priority, completion reason, replay reset, conservative capacity, idle-admission bypass, chunking and interleave, `test_deferred_prefill_age_fair_emission`, removal paths, chunk clamp, queue-wait metrics, speculative transitions.
- `laiath-core/tests/scheduler_concurrent_chunking_test.rs`: multi-request chunk ordering and decode priority.
- `laiath-engine/src/state.rs` unit tests: `classify_ctx_admission` (`ctx_admission_tests`), defer/fatal classification (`deadline_passed_*`, `classify_chunk_outcome_four_quadrant`, `ran_gpu_work_*`), publish gate rows, `pick_replay_snap_pos` rows.
- `laiath-engine/tests/per_request_extras.rs`: extras KV encoding and flag-parsing conventions (the helpers are local copies, not the engine's functions).
- `laiath-engine/tests/radix_reuse_observability.rs`: ignored-by-default scaffolding for the radix-hit observability contract (needs a GGUF).
