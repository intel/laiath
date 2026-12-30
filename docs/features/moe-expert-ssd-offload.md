---
feature_id: moe-expert-ssd-offload
feature_name: "MoE Expert SSD Offload (on-disk SOA expert store + host/tiered expert pool)"
status: DONE
last_reviewed: 2026-12-30
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
type: feature_spec
---

# Feature: MoE Expert SSD Offload

Symbols and file names are cited without line numbers. Paths are under `laiath/crates/`.
`ess` = `laiath-engine-base/src/model/expert_ssd_store.rs`; `pool` = `.../model/expert_host_pool.rs`;
`moe_qwen` = `.../model/layers/moe_qwen.rs`; `weights` = `.../model/weights.rs`; `lib.rs` = `laiath-engine-base/src/lib.rs`.
The dGPU 3-tier table mode, device-side substitution and next-layer prefetch are in
`docs/features/dgpu-smoe-3tier-table-mode.md`; CPU compute of host-tier experts is in
`docs/features/smoe-cpu-expert-compute.md`. This file covers everything common to both and the iGPU (host-pool) path.

## 1. Summary

- Opt-in (default off), with one exception: on a discrete GPU, a qwen4exp model whose weights plus headroom do not fit device
  memory turns offload on by itself (3.1). With offload on, the routed experts of a MoE model are not loaded into device memory. At first
  boot they are converted once from the GGUF into a per-layer on-disk SOA store; at run time each decode / MTP-verify
  MoE layer fetches only the experts the router selected.
- The routed-expert path is Qwen-style MoE (`moe_forward_streaming_qwen`) and Gemma 4 (`Gemma4SlotPool`). Gemma 4 has
  no substitution and no prefetch. Dense-FFN models refuse the feature at init.
- Two Qwen runtime shapes exist. iGPU / UMA (and any dGPU with `LAIATH_MOE_DGPU_TIERS=0`): a bounded host pool
  `HostSoaPool` of USM slots read by the GPU in place, LFRU eviction, optional predictive prefetch. dGPU (non-Gemma 4):
  a 3-tier pool (VRAM slab, pinned host tier, SSD), which with enough host memory runs as a device-resident table
  (see the dGPU doc).
- Apart from short Qwen4 chunks (section 3.6), prefill never uses the per-expert pool (the only callers of `moe_forward_streaming_qwen` are decode, verify and batched decode; `prefill_streaming_qwen` is not called by the engine): it assembles a whole-layer SOA image (from the SSD store, or from the tiers on
  a dGPU) and converts it into a reusable device arena (section 3.6).
- `--ssd-moe-enable` is a bundle: offload + SMOE substitution + prefill arena. Each part can be overridden by its env var.

## 2. Scope

| Platform / model | Decode / verify path | Prefill path |
|---|---|---|
| iGPU (UMA), Qwen MoE | `HostSoaPool` (USM slots), `moe_forward_streaming_qwen` | `PrefillPrefetchPool` layer image -> arena (or fresh arena if arena off) |
| dGPU, Qwen MoE | tiered `HostSoaPool` (+ device table when eligible) | device gather from tiers (`LAIATH_MOE_PREFILL_FROM_TIERS`, `LAIATH_MOE_DEVICE_GATHER`) |
| dGPU with `LAIATH_MOE_DGPU_TIERS=0` | legacy `HostSoaPool` (same as iGPU) | as iGPU |
| Gemma 4 (any platform) | `Gemma4SlotPool` per-layer slot arena + expert-id remap | not arena-eligible (`weights.rs`) |
| Dense-FFN (Qwen3.5/3.6 dense, `n_experts == 1`) | refused at init | n/a |
| Models loaded with `LAIATH_STREAM_WEIGHTS=1` (no SSD offload) | VRAM `ExpertCache` (see `docs/features/moe-expert-loading.md`) | full-layer reload |
| Qwen4Moe | own arm (section 12) | own staging (section 12) |
| qwen4exp | tiered pool with the GGUF shard mmaps as the cold tier, no SSD store | see 3.1 for the default-on case |
| MiniCPM5 | own AoS Q3_K offload arm; the generic decision is off | own arm |
| Inkling2Loop | generic offload refused at init (use `--expert-resident-gib`) | n/a |

## 3. Mechanism

### 3.1 Enable and resolve

CLI flags in `laiath-api/src/bin/laiath-api.rs` (the `--ssd-moe-enable` / SMOE flag group) are mapped to env by `smoe_env_writes`
(`laiath-api/src/smoe_cli.rs`; `--ssd-pool-stats` directly in `laiath-api.rs`) before the engine library loads; an env var already set always wins.

| Flag | Env written |
|---|---|
| `--ssd-moe-enable` | `LAIATH_MOE_SSD_ENABLE=1`, `LAIATH_SMOE_ENABLE=1`, `LAIATH_SMOE_PREFILL_ARENA=1` (each only if unset) |
| `--no-smoe-substitution` | `LAIATH_SMOE_ENABLE=0` (evaluated before the bundle, so it wins) |
| `--moe-prefetch`, `--moe-cpu-experts`, `--moe-cpu-experts-f32` | `LAIATH_MOE_TABLE_PREFETCH=1`, `LAIATH_MOE_CPU_EXPERTS=1`, `LAIATH_MOE_CPU_EXPERTS_NUMERICS=f32` |
| `--ssd-pool-stats` | `LAIATH_SSD_POOL_STATS=1` |

`EngineState::from_config` resolves once, before any reader runs (`lib.rs`) with
`resolve_offload` (`moe_offload_policy.rs`):

- `LAIATH_MOE_SSD_ENABLE`: `"1"` -> on; any other non-empty value -> off; unset or empty -> off (`parse_offload_request`), except
  on a dGPU when the weights do not fit (`source=default-dGPU reason=no_fit`; only qwen4exp computes the fit).
- dGPU: substitution = offload and `LAIATH_SMOE_ENABLE != "0"`; arena = offload and `LAIATH_SMOE_PREFILL_ARENA != "0"`.
- iGPU: substitution = `LAIATH_SMOE_ENABLE == "1"`; arena = `LAIATH_SMOE_PREFILL_ARENA == "1"`. So on an iGPU the env-only
  form `LAIATH_MOE_SSD_ENABLE=1` gives offload without substitution or arena; the CLI bundle sets both.
- Startup line: `[smoe] resolved offload=<0|1> source=<explicit|default-dGPU|default-iGPU> reason=<explicit|not_requested|no_fit> substitution=<0|1> prefill_arena=<0|1>`.

Processes that never install a decision (bench bins, unit tests) fall back to `== "1"` reads of the three vars
(`legacy_decision`).

### 3.2 On-disk store

- Location: `LAIATH_MOE_SSD_STORE_DIR`, else `<gguf dir>/<gguf stem>_expert_ssd`.
- First boot: if the store is not ready, the engine prints `[smoe] first-run: building SSD expert store at <dir> (~<GiB>, est ~<min> min, one-time)`
  and converts before weight load (`lib.rs`; skipped when `LAIATH_STREAM_WEIGHTS=1`, which converts in
  `preload_weights`). Conversion is serialized across processes by an advisory lock on
  `<dir>/.laiath_convert.lock` (poll 1 s, cap 30 min, `lib.rs`); a store that is ready when the lock is
  taken is not re-converted.
- Format: one file per MoE layer `l{layer:03}.combined_expt`. A 4096-byte header (44 bytes of fields:
  magic `EXPT`, layer, n_experts, gate/up/down dtype, gate/up/down record length, padded block length, CRC placeholder)
  followed by `n_experts` blocks of `padded_block_len` bytes. A block is `[gate SOA | up SOA | down SOA | zero pad]`
  with the padded length rounded up to 4096 bytes (`align_sector`).
- Records are SOA planes, except IQ4_XS (dtype 23), which has no SOA form and is stored as the expert's AOS bytes (the Qwen4
  IQ4_XS kernels read AOS). MiniCPM5 uses its own AoS Q3_K store. Supported dtypes in `append_soa_only`: 23 IQ4_XS, 12 Q4_K
  (d, dmin, scales, qs), 13 Q5_K (+qh), 14 Q6_K (ql, qh, scales, d), 7 Q5_1 (d, m, qh, qs), 8 Q8_0 (scales, values). Any other dtype is an
  error at conversion time.
- Gemma 4 fuses gate and up in one tensor `ffn_gate_up_exps`; its `Up` record has length 0.
- Readiness: `manifest.essd` holds format version (`FORMAT_VERSION = 2`), a 32-byte FNV tag over `n_layers`, `n_experts` and every
  layer's per-expert gate/up/down byte sizes and down dtype, and `n_layers` (`ess`). The manifest is written last, so a
  crashed conversion reconverts. The tag is a geometry tag only: it does not hash the weights, so a different checkpoint
  with identical geometry would reuse the existing store.
- The CRC is computed at write time and is not verified on read.
- Reads (`read_expert_combined_into`) are sector-aligned. Windows opens with `FILE_FLAG_NO_BUFFERING`.
  Linux opens with `O_DIRECT` only when the dGPU tier path set `STORE_DIRECT_IO` (`ess`),
  reading through a page-aligned bounce buffer. Otherwise a normal buffered read. Whole-layer prefill reads have their own
  `O_DIRECT` arm (section 12.3 (c)).
- `LAIATH_SSD_IO_THREADS` (default 4, max 16, `0` = legacy locked reads) sizes `SsdIoPool` (`ess`, `ssd_io_pool.rs`).

### 3.3 Weight load under offload

`ModelWeights::load` passes `skip_routed_experts = moe_ssd_enabled && (!gemma4 || down dtype is Q5_1)` per layer
(`weights`), so Qwen routed experts are never uploaded; only attention / norms / shared experts / router are
resident. A Gemma 4 layer whose down dtype is not Q5_1 (layer 29 in UD-Q4_K_M has Q8_0) stays fully resident
(`ess`).

### 3.4 Decode / MTP-verify dispatch (Qwen)

`decode.rs`, `verify.rs`, `batched_decode.rs`: `moe_streaming = expert_offload || moe_ssd_enabled`, so every layer
goes through `moe_forward_streaming_qwen`. A per-step `SsdPrefetchState` (prefetch worker + evict worker,
`moe_qwen`) is created when offload is on (`decode.rs`). Inside the function:

- `ssd_multi = ssd_mode && gate/up dtype == 12`. This is the only supported SSD route; with gate or up
  dtype other than Q4_K it returns an explicit error and never falls back to AOS. The multi-token
  route also errors if the shared expert cannot use the bf16 fused kernels.
- Phase 1: router matvec and top-k for all tokens. With legacy substitution on, a top-16 softmax kernel is
  used and the top-8 weights are renormalized to sum to 1 (`renorm_smoe_top_k_weights`); otherwise top-8.
- Phase 2: pointer collection per (token, expert). Table mode skips it (device table, dGPU doc). Otherwise
  the legacy pool is used: `unlocked_io` (claim under the pool lock, read on `SsdIoPool` threads with the lock released, publish)
  when `SsdIoPool::global` exists and the pool is non-tiered and non-table (see `unlocked_eligible` in the pool module);
  else a locked per-expert `get_or_fetch_all` loop. Then the optional predictive prefetch of layer L+1.
- Phase 3: the 13 plane-pointer arrays are copied into a device scratch (`ensure_scattered_ptr_scratch_bytes`,
  grown on demand behind a device sync), then one `*_scattered_m` gate+up+SwiGLU launch, one scattered down launch (dtype
  12/13/14/8) and one `laiath_moe_scattered_weighted_accum_bf16_m` into `moe_accum_bf16`. Shared expert follows
  (`moe_qwen`). The residual path then treats `moe_accum_bf16` as authoritative (`decode.rs`).
- The MTP head's MoE does not use the store; it uses the head's own resident tensors (see the comment in the weights module).

### 3.5 Legacy host pool (`HostSoaPool::new`)

- Capacity = `max(1, floor(n_layers * n_experts * LAIATH_MOE_SSD_POOL_FRACTION))` slots (default fraction 0.6), one flat pool
  shared by all layers. Each slot is one USM allocation of `max_block_len` (largest `padded_block_len` over layers); slots are
  allocated lazily on first use and reused (`take_never_used_slot`, `acquire_slot_for_write`).
  On the iGPU `raw_malloc_device` returns `malloc_shared`, so the kernels read the slot in place with no H2D copy.
- Slot states: `Free`, `Candidate` (prefetch wrote a prefix of the block), `Occupied`, `Pending` (claimed, SSD read in
  flight outside the lock).
- Eviction: score = `freq / (tick - lru_tick + 1)` (LFRU, default; `LAIATH_SSD_POOL_LFRU=0` -> pure LRU). Victims exclude non-Occupied
  slots, slots touched in the current batch (`batch_tick`) and prefill-pinned slots. A miss with no free slot scores
  `LAIATH_SSD_POOL_EVICT_BATCH` (default 1) victims synchronously. `LAIATH_SSD_POOL_FREE_RESERVE` (default 0) keeps an always-free
  reserve topped up by the evict thread in batches of `LAIATH_SSD_POOL_EVICT_THREAD_BATCH` (default 100); the evict thread is dispatched
  per token unless `LAIATH_SSD_POOL_EVICT_THREAD_ENABLE=0`.
- GPU safety: victims are chosen only after the router read of the previous layer has host-synchronized, and a slot touched in the
  current batch is never evicted (see the comment in the pool module and `begin_batch` in `moe_qwen`).
- Legacy SMOE substitution (`LAIATH_SMOE_ENABLE == "1"` on the legacy path): on a miss, scan the token's top-16 raw logits for a pool-resident
  expert with `alpha_miss = exp(L_miss - S_{k+1}) - 1 <= 0.35` and `alpha_sub = 1 - exp(-(S_{k+1} - L_sub)) <= 0.35`
  (`try_smoe_substitute`; the claim path passes `Some(0.35)`). Each substitution increments the legacy counter
  `laiath_moe_offload_smoe_subs`.
- Predictive prefetch (default off; `LAIATH_SSD_POOL_PREDICT_PREFETCH=1`): after layer L's own fetch, layer L's router input is multiplied by layer
  L+1's `gate_inp`, top-k taken, and the first `LAIATH_SSD_POOL_PREDICT_PREFETCH_P` (default 1) non-resident predictions are read by the
  worker into `Candidate` slots drawn from a dedicated range of `LAIATH_SSD_POOL_PREFETCH_RESERVE_SLOTS` (default 40) extra slots
  (`moe_qwen`). `LAIATH_SSD_POOL_PARTIAL_FRAC` (default 1.0) selects how much of the block is read first, snapped to
  a plane boundary. A prediction request is dropped if the previous one has not finished (`try_prefetch`).
  Unused candidates are reclaimed at the next round and at step end (`flush`). Prefill and the tiered pool never prefetch this way
  (tiered pool prints `[moe_tiers] igpu predictor prefetch disabled on tiered pool`).

### 3.6 Prefill under offload

- Qwen4 short chunks are the exception to the whole-layer image: they fetch only their routed experts from the pool (`docs/features/qwen4moe-offload-prefill-ondemand-experts.md`).
- Qwen layers alias the resident non-routed tensors and build only the routed experts (`load_layer_prefill`;
  `prefill_pipeline_fast_path_eligible`, `weights`: arena on, offload on, not gemma4, not fold mode, layer loaded skip-routed,
  and not (`seq_len < moe_group_gemm_min_seq_len` with non-fusable gate/up dtype)).
- Non-dGPU source: `PrefillPrefetchPool` (`expert_prefill_pool.rs`): one worker thread reads whole layers from the store
  (`read_layer_all_kinds_from_combined`), at most 2 layers resident, `take` errors (never panics) when the worker is gone or the record is
  unreadable after 8 enqueue attempts.
- Arena (`LAIATH_SMOE_PREFILL_ARENA`, `prefill_soa_arena.rs`): a double-buffered pinned host buffer + reusable `DeviceArena` per slot, one bulk copy per layer on the
  copy queue; a per-slot `pending` flag forces a `gpu.sync` before a slot that may still be read is rewritten. With the arena off the old
  per-layer fresh arena with synchronous plane copies is used. `LAIATH_SMOE_PREFILL_ZERO_COPY=1` (iGPU, legacy `prepare` path) writes straight into shared USM.
- dGPU source and device gather: `prepare_prefill_layer_gather` / `stage_prefill_layer_pipelined` (`weights`), described in the dGPU doc.
- Heat and warm start: prefill MoE routing tallies per (layer, expert) selection counts; right before the first decode token
  `warm_start_decode_pool_from_heat` (called from `laiath-engine/src/state.rs`) pre-seeds the legacy pool with each layer's hottest
  experts (up to its per-layer capacity), or on a table-mode pool calls `table_seed_from_heat` (dGPU doc).
- Prefill failure: a `ChunkClass::Fatal` chunk completes only that request and releases the arena pipeline with a device drain first
  (`release_prefill_soa_pipeline_drained`, `laiath-engine/src/state.rs`).

### 3.7 Gemma 4 slot pool

`Gemma4SlotPool` (`expert_slot_pool.rs`, accessor, wired in `moe_gemma4.rs`): per pooled layer a fixed arena of
`ceil(n_experts * fraction)` slots with the same plane layout as a resident layer, so the existing kernels are reused by remapping expert ids to slot ids in
place after the router. `ensure_resident` evicts by LFRU/LRU preferring slots not used by the same request, reads the block into a staging buffer and
copies planes into the slot arena. Only layers with Q5_1 down experts are pooled. No substitution, no prefetch, no hit/miss metrics unless
`LAIATH_SSD_POOL_STATS=1` (pool-local counters).

## 4. Eligibility, refusals and fallbacks

| Condition | Result | Site |
|---|---|---|
| Dense-FFN arch or `n_experts == 1` with `LAIATH_STREAM_WEIGHTS=1` or offload on | `ConfigUnsupported` error at init | `lib.rs` |
| Store missing | built at boot (first run is slow); lock wait > 30 min -> `WeightsLoad` error | `lib.rs` |
| Qwen3.x (`moe_forward_streaming_qwen`): gate or up dtype != Q4_K (12) | MoE call errors; no AOS fallback | |
| Expert dtype in the store not in {23,12,13,14,7,8} | conversion error | |
| Inkling2Loop with offload on | `ConfigUnsupported` error naming `--expert-resident-gib` | `lib.rs` |
| Qwen4Moe with `--max-concurrent` above 1, or per-row verify turned off | load error (section 12) | `mem_budget.rs` |
| dGPU, Gemma 4 | no tiers/table (`dgpu_tiered` requires `!is_gemma4`); uses the slot pool | `lib.rs` |
| dGPU tier budget does not fit | init error naming `LAIATH_MOE_SSD_POOL_FRACTION` or `LAIATH_MOE_HOST_TIER_MB` | `expert_tiers.rs` |
| `LAIATH_MOE_SSD_ENABLE` set to anything but `1` | off | `moe_offload_policy.rs` |

## 5. Lifecycle

- Resolve (boot) -> store build/reuse -> weights load (routed experts skipped) -> pool created lazily at first use (`with_decode_ssd_pool`,
  legacy) or eagerly before KV sizing on a dGPU (`init_decode_ssd_pool_tiered`).
- Per MoE layer call: router -> (legacy) claim / read / publish -> kernels. `begin_batch` advances `batch_tick` once per layer call.
- Per request: prefill (layer images) -> `warm_start_decode_pool_from_heat` -> decode / verify; the prefetch / evict workers live per step
  (`SsdPrefetchState` created in each decode step / verify round and flushed before drop, `decode.rs`, `verify.rs`).
- The pool is never dropped at process exit by laiath-api; `[ssd_pool_disk] DROP ...` appears only when it is dropped.

## 6. Interactions

- MTP and continuous batching: all three Qwen forward paths (decode, verify, batched decode) dispatch through the same function (`batched_decode.rs`,
  `verify.rs`). The shipped CI profile runs offload with MTP and `--max-concurrent 1` (`workloads/ci-profiles/Q4_K_M-RADIX-MTP-SMOE.json`);
  `...-SMOE-PRUNEDV2.json` is the Qwen3.6 pruned-v2 counterpart, and `...-SMOE-PRUNEDV2-MC2.json` runs it at `--max-concurrent 2`.
- Substitution makes output non-identical to the resident path once it fires (substituted expert is read, original routing weights are kept).
- KV sizing on a dGPU subtracts the VRAM slab and prefill-arena reserve (dGPU doc).
- Unverified: combining `LAIATH_STREAM_WEIGHTS=1` with offload. The engine skips store prep in that case and `preload_weights` converts
  (`lib.rs`); no test or doc evidence that this combination is exercised.

## 7. Config

| Knob | Default | Read at |
|---|---|---|
| `LAIATH_MOE_SSD_ENABLE` / `--ssd-moe-enable` | off (on for qwen4exp on a dGPU when the weights do not fit, 3.1) | `lib.rs` |
| `LAIATH_SMOE_ENABLE` / `--no-smoe-substitution` | per platform (3.1) | `moe_offload_policy.rs` |
| `LAIATH_SMOE_PREFILL_ARENA` | per platform (3.1) | same |
| `LAIATH_MOE_SSD_STORE_DIR` | `<gguf dir>/<stem>_expert_ssd` | |
| `LAIATH_MOE_SSD_POOL_FRACTION` | 0.6 | (legacy pool capacity; dGPU VRAM slab; Gemma 4 slots) |
| `LAIATH_SSD_POOL_LFRU` | on (`=0` -> LRU) | |
| `LAIATH_SSD_POOL_PREDICT_PREFETCH`, `_P` | off, 1 |, |
| `LAIATH_SSD_POOL_PARTIAL_FRAC` | 1.0 | |
| `LAIATH_SSD_POOL_PREFETCH_RESERVE_SLOTS` | 40 | |
| `LAIATH_SSD_POOL_FREE_RESERVE`, `_EVICT_BATCH`, `_EVICT_THREAD_BATCH`, `_EVICT_THREAD_ENABLE` | 0, 1, 100, on | |
| `LAIATH_SSD_IO_THREADS` | 4 (0 = locked path) | |
| `LAIATH_SMOE_PREFILL_ZERO_COPY` | off | `prefill_soa_arena.rs` |
| `LAIATH_MOE_DGPU_TIERS`, `_HOST_TIER_MB`, `_PREFILL_FROM_TIERS`, `_DEVICE_GATHER`, `_PREFILL_STAGING_SLOTS`, `_SLOT_TABLE`, `_KV_BONUS_MB`, `_TABLE_*` | see dGPU doc (host tier: 8192 MiB, 14217 for qwen4exp) | |
| Diagnostics: `LAIATH_SSD_POOL_STATS` / `--ssd-pool-stats`, `LAIATH_SSD_POOL_EVICT_TRACE`, `LAIATH_MOE_PREFILL_PROF`, `LAIATH_PREFILL_POOL_PROFILE`, `LAIATH_MOE_TIERS_VERIFY` | off |, |

## 8. Observability

- With `--ssd-moe-enable` the binary also prints `[smoe] offload=.. substitution=.. prefill-arena=..` on stdout.
- Prometheus gauges from the engine-resolved object (`laiath-api/src/handlers/metrics.rs`; payload built by
  `resolved_offload_metrics_json`, injected at `laiath-engine/src/lib.rs`): `laiath_moe_offload_enabled`, `_substitution`, `_prefill_arena`,
  `_info{source,reason}`, `_smoe_subs` (table counter, or legacy counter when offload is on), `_host_demand` (table mode only) `_decode_read_bytes` (per-expert store reads), `_prefill_read_bytes` (whole-layer prefill reads) and `_prefetch_*` (table mode only).
- Stream counter series, from the last published stderr counter lines (`moe_offload.stream`). They are cumulative since server start and update when a line prints (request end, and the periodic tier line), not mid-request. A group appears only after its line has printed.
  - Tiers: `laiath_moe_tier_lookups_total{source="vram|host|ssd"}`, `_ssd_rereads_total`, `_copy_bytes_total{dir="h2d|d2h"}`, `_demotions_total`, `_host_drops_total`, gauges `_occupancy{tier="vram|host"}`, `_distinct_cached`, `_accounting_ok`.
  - Paging (`[moe_tiers] paging` line): histogram `laiath_moe_page_ins_per_forward` (buckets `0|4|16|32|64|128|256|+Inf`), `laiath_moe_layer_page_ins_total{layer,source="host|ssd"}`, `laiath_moe_tier_ssd_read_seconds_total`, gauge `laiath_moe_page_ins_open_forward`.
  - CPU experts (see `docs/features/smoe-cpu-expert-compute.md`): `laiath_moe_cpu_*`.
  - Expert reuse: `laiath_moe_reuse_*`, `laiath_moe_hot_gate_promotions_total`.
  - Bubble: `laiath_moe_bubble_calls_total`, `_rows_total`, `_d2h_wait_seconds_total`, `_host_seconds_total`.
- `python3 tools/server/moe_metrics_recorder.py --launch --bin <laiath-api> --gguf <model> --server-arg=--ssd-moe-enable --server-log <log> --history <file.jsonl> --label <name> --check` runs a fixed request set, appends one snapshot to the history file and compares the series with the log.
- Feature trace: `ssd_expert_hits` / `ssd_expert_misses` (`laiath-engine-abi/src/lib.rs`) come from process-wide counters that move only when
  `--ssd-pool-stats` is on and only on per-layer fetch paths; `/v1` responses derive `expert_cache_hit_rate` from them
  (`laiath-api/src/engine.rs`).
- stderr lines: `[smoe] resolved`, `[smoe] first-run`, `[expert_ssd_store] ...`, `[ssd_pool] capacity=...`, `[ssd_io] threads=`, `[ssd_pool_disk] ...`, with stats on `[ssd_pool_*]`
  and `[ssd_io] unlocked_layers=...`; prefill `[moe_tiers] prefill_chunk`, `[prefill-pool]` under `LAIATH_PREFILL_POOL_PROFILE`.

## 9. Known limits

- Store reuse is keyed on geometry, not content (3.2); the CRC is not checked on read.
- `Gemma4SlotPool::ensure_resident` falls back to evicting slots that belong to the same request when a request names more distinct experts than slots
  (`expert_slot_pool.rs`). UNVERIFIED: whether a Gemma 4 prefill chunk can reach this and what the remap then returns (not traced).
- The predictive prefetch applies to the legacy pool only and is off by default; the code does not gate it on a measured hit rate. No committed benchmark artifact
  for hit rate or TPS exists in the tree, so none is quoted.
- Qwen3.x offload requires gate/up Q4_K and a bf16-capable shared expert (3.4). Qwen4Moe also takes IQ4_XS and Q5_K gate/up (section 12).

## 10. Tests (all exist)

- `laiath-engine-base/src/model/moe_offload_policy.rs` (`resolve_offload_matrix`, `parse_request_tristate`), `laiath-api/src/smoe_cli.rs` (`cli_smoe_*`),
  `laiath-api/tests/moe_offload_metrics_test.rs`.
- In-file unit tests: `expert_ssd_store.rs`, `expert_host_pool.rs` (pool states, claim/publish, tiers), `expert_tiers.rs`, `expert_table.rs`, `expert_slot_pool.rs`,
  `ssd_io_pool.rs`, `prefill_soa_arena.rs`, `expert_prefill_pool.rs`.
- Workload profiles using the feature: `workloads/ci-profiles/Q4_K_M-RADIX-MTP-SMOE*.json`.

## 11. Regression guards

Covers the iGPU MoE SSD offload and SMOE substitution (+ GPU top-16 router) rows. Guards are `cargo test` ULTs (design: `docs/harness/feature-regression-guard-design.md` section 9), each tagged `feature="moe-ssd-offload` / `smoe-substitution"` in its `#[laiath_test]` attribute (marker enum: `workloads/test_markers.yaml`). Tiers: L = CPU only, default features; G = needs the SYCL build and a GPU, no model weights; E = GPU + model.

**G/E run recipe** (from `laiath/`): put the oneAPI `bin` dirs on `PATH` (`/c/Program Files (x86)/Intel/oneAPI/2026.1/bin`, `.../compiler/2026.1/bin`, `.../ocloc/2026.1/bin`), `export LAIATH_TEST_GPU=1`, add `--offline --features sycl`, and end the test arguments with `--test-threads=1`. The tests share one device: in parallel they fail with `get_queue called with null active queue`, `AllocFailed` or `USM alloc failed`, and without `LAIATH_TEST_GPU=1` several of them print SKIP and return green. Run column = result on 2026-10-27 on an Arc 140V (integrated UMA) box at `55ebe6c05`; the dGPU branches could not run here.

| ID | Invariant | Guard (run from `laiath/`) | Tier | Run |
|---|---|---|---|---|
| MO-I1 | offload / substitution / prefill-arena decision matrix incl. the iGPU env-only row (offload without substitution or arena), request tristate, install conflicts, startup line, legacy SMOE gate | `cargo test -p laiath-engine-base --lib moe_offload_policy` | L | 8 passed (the module now has 9 tests) |
| MO-I2 | CLI bundle: `--ssd-moe-enable` sets offload + substitution + arena, `--no-smoe-substitution`, env precedence | `cargo test -p laiath-api --lib smoe_cli` | L | 11 passed (the module now has 10 `cli_smoe_*` tests; includes the CPU-expert and prefetch CLI rows, tagged for their own features) |
| MO-I3 | SSD expert store file format and reads | `cargo test -p laiath-engine-base --lib expert_ssd_store` | L | 10 passed, 2 ignored |
| MO-I4 | host pool claim/publish and tiers, legacy SMOE substitution (`legacy_smoe_subs_counted_on_substitute`, table-vs-legacy sequence parity), SSD IO pool, prefill pool + SOA arena | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-engine-base --lib -- --test-threads=1 expert_host_pool ssd_io_pool expert_prefill_pool prefill_soa_arena expert_ssd_store` | G | 87 passed, 2 ignored |
| MO-I4b | slot pool (Gemma 4 expert slots): round trip, eviction + refetch, cache hit is not a miss, input order | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-engine-base --lib -- --test-threads=1 expert_slot_pool` | G | 4 passed alone; also passes together with the MO-I4 group (91 passed, 2 ignored in one process, 3 runs plus slot-first). Fixed 2026-10-27: the hit/miss counters were gated on a process-wide flag (`ssd_pool_stats_enabled`, `expert_ssd_store.rs`) that the other pool tests pinned off; `ensure_resident` now counts under `cfg(test)` (`expert_slot_pool.rs`), production unchanged |
| MO-I5 | `/v1/metrics` offload gauges are rendered | `cargo test --offline --features sycl,http -p laiath-api --test moe_offload_metrics_test` | G | 4 passed (0 tests in the default build) |
| SS-I1 | table-mode substitution host reference follows the substitution rule | `cargo test -p laiath-engine-base --lib table_substitute_ref_matrix` | L | 1 passed |
| SS-I2 | GPU top-16 softmax router matches the CPU reference (tail, straddle, M = 81, SMOE-256 regression) | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-kernels --test gpu_top_k_softmax_batched_smoe_144_ult -- --test-threads=1` | G | 15 passed |
| SS-I3 | legacy host substitution and table-mode device substitution gates over all (smoe, table, streaming) combinations: legacy only when SMOE on and table off; device only when SMOE on, table on and decode/verify; prefill never substitutes | `cargo test -p laiath-engine-base --lib table_mode_smoe_gate` | L | 1 passed (existing test, tagged `smoe-substitution` here; a duplicate truth-table test added earlier was removed as redundant) |

**Run before you push, if you touch:**
- `moe_offload_policy.rs`, `smoe_cli.rs`, the offload init in `lib.rs`: MO-I1, MO-I2.
- `expert_ssd_store.rs`, `expert_host_pool.rs`, `ssd_io_pool.rs`, `expert_slot_pool.rs`, `expert_prefill_pool.rs`, `prefill_soa_arena.rs`: MO-I3, MO-I4, MO-I4b.
- `moe_qwen.rs`, `expert_host_pool.rs` (shared with the dGPU 3-tier and CPU-expert features): MO-I4 plus the guards in `dgpu-smoe-3tier-table-mode.md` and `smoe-cpu-expert-compute.md`.
- substitution or the top-16 router (`moe_qwen.rs` phase 1, `expert_table.rs`): SS-I1, SS-I2, SS-I3.

**Shared code hot spots:** `lib.rs` (init and budget order), `state.rs`, `moe_qwen.rs`, `expert_host_pool.rs`, `metrics.rs` (each cited by 3 or more of the MoE/KV tier docs).

**Known unguarded:**
- `Gemma4SlotPool::ensure_resident` remap (section 9) has the MO-I4b round-trip tests but nothing that names more distinct experts than slots; the Gemma 4 offload path has no validation profile.
- Unit tests can no longer cover the slot pool with SSD pool stats switched off (the `cfg(test)` fix above); the LFRU flag is cached once per process in the same way and was left alone because the eviction test does not depend on the evicted slot.
- End-to-end offload runs are validation-testset cases (`workloads/ci-profiles/Q4_K_M-RADIX-MTP-SMOE*.json`, `wl-14`, `wl-17`), not guards.

## 12. Qwen4-35B-A3B (Qwen4Moe)

Plain expert offload (no SMOE substitution) for `ModelArch::Qwen4Moe`, so the Q4_K_M model with the MTP head fits a 16 GiB PTL iGPU
Code: `forward/qwen4moe_moe_offload.rs` (decode and verify arm), `forward/qwen4moe_moe_stage.rs` (prefill staging),
`mem_budget.rs` (fit check, `q4m_offload_kv_reserve`), `laiath-kernels/src/qwen4moe.rs` (route and experts kernels over pointer records).

- **Enable.** `LAIATH_MOE_SSD_ENABLE=1`, or `--ssd-moe-enable --no-smoe-substitution`; both give offload without substitution.
  On a dGPU the env form prints `substitution=1` in `[smoe] resolved`, but the Qwen4 arm reads only `LAIATH_SMOE_ENABLE == "1"`,
  so it does not substitute.
- **Store bands.** The routed experts are converted once to the on-disk SOA store, one record `[gate][up][down]` per expert, in the GGUF's own dtypes
  (IQ4_XS gate/up kept verbatim, Q4_K, Q5_K gate/up; Q5_K and Q6_K down). No requantisation, so greedy output equals the resident path.
  The largest per-layer record set pads to 2,301,952 B per slot (layers 32-39).
- **Gate.** `Qwen4Offload::is_offloaded(il)` is true only for a layer in `weights.layers` whose routed views are empty. Block 40 (the MTP head), the PLE
  table handling and any resident layer keep the resident arms. The gate is per layer, never the process-global `moe_ssd_enabled` alone.
- **Decode and verify.** Per layer: route kernel (router and softmax top-k), one D2H of `topk_idx`, fetch of the records through the host pool, a pointer
  table of records, and an experts kernel reading planes at `record_base + plane_offset`. Decode m = 1 and verify m = 2..5 use the same arm.
- **Prefill.** One layer at a time is read whole from the store (double-buffered next-layer read) and written into a reusable device staging image in the
  resident layout (589,299,712 B); the unchanged resident prefill runs on it.
- **Platform of the sizing rules.** Pool sizing (C-POOL), the 120-slot floor and the prefill `m_cap` fallback below are the iGPU
  arm. On a dGPU Qwen4Moe uses the 3-tier pool (`docs/features/dgpu-smoe-3tier-table-mode.md`, section 3.1): the pool
  fraction sizes the VRAM slab and `LAIATH_MOE_HOST_TIER_MB` the host tier (section 12.5).
- **Pool sizing (C-POOL).** `LAIATH_MOE_SSD_POOL_FRACTION` wins when set. Otherwise
  `slots = floor((visible - resident - stage - kv_reserve - headroom) / slot_bytes)`, headroom `LAIATH_Q4M_OFFLOAD_HEADROOM_MB` (default 1024), and
  `kv_reserve` covers the FA KV pool, GDN snapshot pool, MTP KV and per-row verify snapshots. Fewer than 120 slots is a load error naming every term.
  The load line is `[q4m_offload] layers=40 mtp_resident=1 resident_bytes=... stage_bytes=... pool_slots=... slot_bytes=... visible=... headroom=... source=<auto|env> kv_reserve=...`.
  When the pool would fall below 120 slots at the 2048-row prefill chunk, the server lowers the chunk at load (steps of 256) and logs
  `mcap_fallback`; TTFT grows by about 2048/m on the staged prefill (MTP 32K on the 16 GiB box); the chunk change is checked against m 2048 by a
  full-vocab logits test (`prefill_logits_mcap_tolerance`). `speedup_mtp_over_ar` compares each arm at its own budget pool (the AR arm does not load
  the MTP head and has no verify scratch, so its pool is larger).
- **Limits.**
  - `--max-concurrent` above 1 is refused (`qwen4moe expert offload supports max_concurrent 1`).
  - `LAIATH_Q4M_VERIFY_PERROW_MOE=0` is refused under offload.
  - A verify with no row snapshots runs the staged prefill path (`qwen4moe_prefill.rs`): correct but slow.
  - This section's plain offload has no SMOE substitution (see `### 12.2 Qwen4 substitution` for the opt-in rule); predictive prefetch is not used; CPU expert compute is off by default (used by the runs in section 12.5).

### 12.1 Verification

Earlier plain-offload throughput numbers were measured before request working sets counted against the pool budget and are not kept here.

Equality evidence (validation runs):
- Resident versus offload on a 32 GiB box: `AB-EQUAL ... completion_tokens_equal=1`, `MTP-AB-EQUAL`, `MTP-ACCEPT equal off=62 on=62`.
- On a 16 GiB box: `MTP-EQ ok completion_tokens_equal=1`, MTP K=2 equals AR under offload.
- Pool size 690 versus 122 slots gives identical output (`POOL-EQ ok`).
- Boot with `STORE-CONTENT ok layers=40`.

### 12.2 Qwen4 substitution

A decode or MTP-verify miss is served from a pool-resident expert of the same token's own
candidate list, keeping the routing weights. Prefill never substitutes (SS-I3): `qwen4moe_moe_stage.rs` is untouched and `moe_offload` rejects m > 5.

- **Flag.** On with `--ssd-moe-enable` or `LAIATH_SMOE_ENABLE=1`; off with `--no-smoe-substitution`. Off runs the merged plain-offload statements unchanged
  (output equals plain offload; no-fire output equals plain offload by construction).
- **Rule (C-QUAL).** After the route kernel the arm copies `topk_idx` and `logits[m*256]` to the host. Per row, `smoe_top16`
  (`qwen4moe_moe_offload.rs`) builds a 16-entry list: slots 0..7 are the kernel's own top-8, slots 8..15 the 8 highest-logit experts outside it
  (ties to the lower index). The pool judges a miss row by row with `try_smoe_substitute_row(layer, e, Some(row), alpha)` (alpha 0.35, `rule=top16-row`);
  `None` keeps the Qwen3.6 behaviour. `fetch_layer_unlocked_resolved` returns the records and the resolved expert ids; when they differ from the routed ids the
  resolved ids are written to device `topk_idx` and the pointer table is built from them. `topk_wgt` is never written. MTP verify (m = 2..5) uses the same rule
  per row, so verify uses the same substituted experts decode would.
- **Startup line.** `[q4m_offload] smoe substitution=<0|1> alpha=0.35 rule=top16-row flag=LAIATH_SMOE_ENABLE`, printed after the `[q4m_offload] layers=` line.
- **Stats line.** `[ssd_pool_stats:<tag>] ... occupied_count=<n> smoe_subs=<n>`; metric `laiath_moe_offload_smoe_subs`. hit = 1 - expert_misses/expert_attempts;
  sub_rate = smoe_subs / expert_attempts.

Measured on a 16 GiB box, plain offload (off) versus substitution (on), same pool slots in both arms, AR greedy. TTFT is as logged (`ttft_ms`); memory left is `mem_available_min` over the run.
The 2K arms ran with `LAIATH_GDN_SNAPSHOT_SLOTS=16` pinned (`gdn=16`), hence 395 slots there; the other keys use the default 8 GDN slots (32K: rung 1).

| Key | pool slots | AR tok/s off / on | hit off / on | sub_rate | TTFT off / on (ms) | mem left off / on (B) |
|---|---|---|---|---|---|---|
| short (37 tok) | 646 | 13.52 / 20.65 | 0.6212 / 0.8344 | 0.2388 | 11665 / 12772 | 6666608640 / 6494265344 |
| 2K (1999 tok) | 395 (gdn 16) | 12.40 / 13.78 | 0.3383 / 0.6251 | 0.2430 | 12241 / 12396 | 6295195648 / 6096494592 |
| 8K (7999 tok) | 488 | 11.80 / 15.67 | 0.4955 / 0.7275 | 0.2638 | 14668 / 12474 | 6223384576 / 6134558720 |
| 32K (31999 tok) | 414 (rung 1, gdn 5) | 10.79 / 13.47 | 0.3760 / 0.6483 | 0.2551 | 12232 / 12330 | 6881124352 / 6726688768 |

32K runs: the pool is 414 slots on rung 1 (section 12.4).

Quality (C-QUAL; output equality is not required once substitution fires, `div_rank` <= 5 required):
- CMP lines (first_div_tok / agree / div_rank, `exact=0`): short 4 / 0.1172 / 2 , 2K 25 / 0.2344 / 2, 8K 19 / 0.1719 / 2, 32K 28 / 0.2734 / 2. Earlier figures came from pre-patch runs and are not carried here.
- Catalog quality leg: off arm `KL2B1 arm=off verdict=PASS kl_mean_ab=0.000261191`; on arm
  `rows_over_kl_max=0 kl_mean_ab=0.0140451 kl_mean_bound_info=0.019 subs=3580 pool_slots=646,646`; 0.019 is informational, not a pass rule.

Caveats on the numbers:
- Arm-order bias: the arms run one after the other; the second arm can read experts the first arm left in the OS page cache (the store uses buffered I/O),
  and hit and sub_rate come from cumulative stats while tok/s is a pass-2 figure. Treat the off/on gap as indicative, not exact.
- Stats-on tok/s: every GPU run sets `LAIATH_SSD_POOL_STATS=1`, which adds per-claim timing and miss-detail work on the measured path; production
  default has stats off, so absolute tok/s is lower than an uninstrumented run.
- MTP K=2 with substitution is covered by an AR-sub versus MTP-sub comparison (accept counts); MTP arms send no logprobs because the engine routes logprobs requests
  to plain decode. Its numbers are in section 12.4.

Tests: `try_smoe_substitute_row` and resolved-id host tests, plus layer-level tests.

### 12.3 Paging round (Qwen4, 16G PTL)

All numbers are copied from the final passing run logs and print `STREAM ok`.

**(a) Baseline** (cfg=base, pass=2 rows; `PAGING-SUMMARY ok`):

| key / mode | tok/s | TTFT ms | pool slots | pc_served | pgmajfault | pswpin | pswpout | avail_min_mb |
|---|---|---|---|---|---|---|---|---|
| short / ar | 15.99 | 12177 | 646 | 0.8112 | 3255 | 6995 | 2 | 6275 |
| 2K / ar (two servers) | 19.24 / 18.59 | 12297 / 12176 | 624 | 0.7439 / 0.7624 | 10868 / 7211 | 27574 / 12954 | 82 / 13 | 5429 / 5407 |
| 2K / mtp | 20.86 | 12774 | 291 | 0.8215 | 8741 | 15662 | 0 | 5333 |
| 8K / ar | 14.79 | 36247 | 488 | 0.7881 | 14118 | 27341 | 1371 | 5057 |

`SPREAD cfg=base key=2K mode=ar pct=3.42`. `hit` and `sub_rate` print `na` in the base cfg (stats off); the diag cfg (stats on) 2K AR prints
`hit=0.8228 sub_rate=0.2673` (pass 2). The GDN snapshot pool peak is not reported here: no peak line was extracted from that run; `KVSPLIT-SUM` prints the GDN pool
size (`gdn_pool=526909440` at 8 slots, `gdn_pool=1053818880` at 16). STEP split at 2K (cfg=diag): `route_wait_ms_tok=32.73 host_ms_tok=0.66 fetch_ms_tok=26.52
upload_ms_tok=38.88 enqueue_ms_tok=0.95 other_ms_tok=-44.81 d2h_logits_ms_tok=0.32 top16_ms_tok=0.34` (`other` is negative, so the timed parts overlap; indicative only).

**(b) Head versus prior**:

| key / mode | tok/s head / prior | ratio | dev MB/tok head / prior | eng MB/tok head / prior | TTFT head / prior (ms) | pool slots head / prior |
|---|---|---|---|---|---|---|
| 2K / ar | 18.62 / 15.16 | 1.23 | 24.40 / 35.60 | 98.36 / 226.92 | 12276 / 18039 | 624 / 395 |
| 2K / mtp | 19.57 / 18.40 | 1.06 | 44.22 / 42.57 | 220.79 / 288.86 | 12631 / 20136 | 291 / 148 |
| 8K / ar | 15.40 / 10.63 | 1.45 | 29.66 / 48.79 | 165.61 / 595.64 | 36311 / 52297 | 488 / 259 |

The 8K AR and 2K MTP rows are "single server per config". Pool-slot gain (`POOLGAIN`):
`pool_slots_new=646 pool_slots_old=418 gain=228` (`gdn_new=8 gdn_old=16 gdn_pool_delta=526909440 slot_bytes=2301952`).

2K AR ratio 1.228 with `PERF-BAR ok key=2K mode=ar ... spread_max_pct=2.46` and `SPREAD key=2K mode=ar head_pct=2.46 prior_pct=0.51`; the 1.05 tok/s bar
is not resolved on this box (ratio - spread_max_pct / 100 is read against one server per config, and the same 2K AR config printed 19.24 and 18.59 on two servers,
`SPREAD pct=3.42`), so this run does not by itself establish a 5% tok/s gain. `PERF-BAR eng_ratio=0.433` (bar 0.952) is the read-rate result, named as engine-requested expert
bytes per token (`eng_mb_tok`, page-cache hits included); the process device reads beside it (`dev_mb_tok` 24.40 head against 35.60 prior at 2K AR) are the SSD-read
figure, so the eng cut is not an SSD-read cut. `REUSE-MULTI ok cfg=head key=8K conversations=3 reused=4096 chunk=4096 ttft_ms=11806`: a conversation still
reuses its prefix after two other conversations.

**(c) Defaults and knobs.**
- `Q4M_OFFLOAD_GDN_SLOTS` is the constant 8 (`mem_budget.rs`; head `gdn_slots=8`, the prior config 16). The GDN cache region is the slot count minus
  `reserved_live` 2 (`gdn_state_pool.rs`) and an 8K conversation holds one slot, so the default keeps N - 2 = 6 distinct 8K prefixes cached.
  `LAIATH_GDN_SNAPSHOT_SLOTS` raises it (an env pin wins over the rung). Evidence that a conversation reuses its prefix after
  two others is the `REUSE-MULTI ok` line above.
- `LAIATH_Q4M_PREFILL_DIRECT_IO` (default 1 on Linux x86_64): O_DIRECT whole-layer store reads in prefill so decode-hot experts stay in the page cache.
- `LAIATH_Q4M_STEP_TIMING` (unset): per-call timing split `[q4m_step]` and GDN pool peak `[gdn_pool]`; source of the STEP line above.

**(d) Deferred.** Stage-image lending was evaluated and deferred; its only evidence is a `cfg=gdn4 key=2K pass=1 tok_s=0.87 pool_slots=738 pswpin=4383345` line.

### 12.4 Budget fix and MTP substitution

**(a) Request working set in the pool budget.** The budget now subtracts the request working set (the work term, derived from the sizing functions), so pools are
smaller than in earlier figures. Log lines: `[q4m_offload] work_split ...`, `[q4m_offload] kv_reserve_split fa_pool=.. gdn_slots=.. gdn_pool=.. mtp_kv=.. row_sets=..
mtp_sub=..`, and the load line now carries `work_bytes= m_cap= rung= cushion= gdn=`. Pool slots from the final logs: 2K plain AR 624, 2K MTP 291 (`mtp_sub=17039360`,
`row_sets=131727360`), 8K AR 488, 8K MTP 135, 32K MTP 128 on rung 1 . `PEAK` lines (plan 6854643712 B): 8K MTP and 32K MTP peak
169253952 and 168298256 B over the plan (`PEAK ok servers=10 over_max=169253952 bound=227540992`); the AR keys are under it.

**(b) Prefill m_cap fallback.** When the pool would drop below 120 slots at m 2048, the server takes the largest m in 2048 stepping -256 that keeps >= 120 slots.
32K MTP loads with `m_cap=1536` (`MCAP key=32K m_cap=1536 m0=2048 req=1536`) and its TTFT grows (`DIVERGE` `b_ttft_ms=195911` on a 20512-token prompt).
The test `prefill_logits_mcap_tolerance` compares full-vocab logits at smaller m with m 2048: KL 7.7e-4 at m=1024 and 2.9e-3 at m=512, against a control of 7.49,
argmax equal (values from that test's output).

**(c) 32K MTP rung R1.** Rung R1 (FA cushion 1, GDN 5 slots) is used only when rung R0 (cushion 2, GDN 8) misses 120 slots; the 32K AR keys also land on it
(`rung=1 cushion=1 gdn=5`, pool 414). `LAIATH_POOL_CUSHION` and `LAIATH_GDN_SNAPSHOT_SLOTS` pins win over the rung. Accepted risks:
- 32K MTP margin is 8 slots (`DIVERGE ... margin_slots=8`, `peak_over=168298256`).
- About 54.5 MiB of the plan is an unattributed remainder.
- GDN 5 slots keep fewer cached prefixes: a warm repeat of a ~20K prompt keeps no snapshot deeper than 12288 (`b_cached_tokens=0 a2_cached_tokens=0`);
  snapshot-capture skips are best-effort and logged as WARN (`snapshot_capture_skips=4`).
- The same line reads `DIVERGE ok ... http_err=0 pool_exhausted=0 need_evict=1`.

**(d) MTP with substitution** (`MTPSUB` lines):

| key | mtp on tok/s | mtp plain tok/s | AR on tok/s | speedup_mtp_over_ar | hit on / plain | sub_rate | drafted / accepted | pool AR / MTP |
|---|---|---|---|---|---|---|---|---|
| short | 20.93 | 14.00 | - | - | - | - | - | - / 317 |
| 2K | 19.58 | 14.91 | 17.41 | 1.12 | 0.6405 / 0.3847 | 0.2440 | 187 / 160 | 624 / 291 |
| 8K | 16.73 | 15.39 | 14.14 | 1.18 | 0.5176 / 0.3455 | 0.1878 | 194 / 155 | 488 / 135 |
| 32K | 16.45 | 15.23 | - | - | - | - | - | - / 128 |

Run-to-run noise: two earlier runs printed `speedup_mtp_over_ar` 1.30 and 0.97 at 2K, and 1.02 at 8K in both.
The 2K MTP-over-AR speedup ranges 0.97 to 1.30 across runs and is noise-dominated; the 1.12 is not a measured gain. The 8K figure is 1.18 in the final run and 1.02 in the
other two. 32K `b_ttft_ms` is 195911, 283036 and 196587 across the three runs, so 32K TTFT is a range, not a point.

**Caveats.** `eng_mb_tok` counts page-cache hits (section 12.3 (b)); this run does not by itself resolve a 5% tok/s gain at this box's noise, so any ratio is quoted with its
SPREAD; MTP-over-AR at 2K (0.97 to 1.30) is noise-dominated and 8K is 1.02 to 1.18. Stage-image lending is deferred.

### 12.5 Three-tier offload results on Arc Pro B50 and B70

Qwen4-35B-A3B Q4_K_M with its experts spread over VRAM, pinned host memory and the SSD store, with MTP drafting and CPU
expert compute (`docs/features/smoe-cpu-expert-compute.md`, sections 12 and 13) switched on. Table mode is off for this
model (`[moe_tiers] table off reason=dtype`), so experts are fetched layer by layer.

**Final results** (engine at commit `cbceca910`; each figure is the mean of 2 boots):

| | Arc Pro B50 (16 GB) | Arc Pro B70 (32 GB) |
|---|---|---|
| Decode speed, tok/s | 57.7 | 153.9 |
| Decode speed of the 2nd and 3rd request, tok/s | 61 | 213 |
| Baseline decode speed, tok/s | 26.5 | 34.6 |
| VRAM hit rate (baseline) | 92.9% (76.4%) | 99.5% (76.5%) |
| Bandwidth ceiling, tok/s | 72.8 | 183 |
| Roofline (measured / ceiling) | 79.3% | 84.0% |
| MTP draft accept rate | 95.4% | 96.4% |
| Experts computed on the CPU | 29.5% | none |
| SSD reads per token | 4.5 | 1.8 |
| Time to first token, s | 9.0 | 13.6 |

- **Baseline** differs from the final setting in four ways: CPU experts off, 8 GiB host tier, VRAM pool fraction 0.15 and
  no MTP. CPU experts alone moved the B50 from 26.5 to 29.0 tok/s and the B70 from 34.6 to 32.6; most of the gain comes
  from the larger host tier and VRAM pool and from MTP.
- **Decode speed** is total decode tokens over total decode time of 3 identical 4K requests (first token of each excluded).
  They follow one 32-token warm-up request on the same prompt, and the first measured request is still the slowest.
- **VRAM hit rate** is the share of GPU expert lookups served from VRAM. Experts computed on the CPU are not lookups.
- **Ceiling** is a bandwidth model: the time to read every weight byte of one token at the measured speed of where it
  sits, one source after another, at the measured accept rate. It charges no compute, copy or sync time. Measured
  VRAM / host memory / SSD speeds in GB/s: B50 177 / 90 / 6.0, B70 449 / 345 / 3.64.
  Dense weights (2.82 GB) are read once per pass and the MTP draft (0.57 GB) twice per pass (k = 2), expert bytes use
  the average expert size, and CPU-computed experts are charged at host memory speed.
- **B70 at its final setting is in effect two-tier on this prompt:** 8192 VRAM slots hold every expert the prompt
  touches, the host tier ends empty and the CPU computes nothing.

**Test hosts** (Ubuntu 26.04, oneAPI 2026.1.0):

| | B50 host | B70 host |
|---|---|---|
| CPU | Core i9-13900K | Xeon 6767P |
| Host memory | 31 GiB | 247 GiB |
| Host tier at the final setting (16 GiB requested) | 5092 slots, about 10.9 GiB (short of host memory) | 2080 slots, about 4.5 GiB (the experts left outside VRAM plus 32 spare) |

**Reproduce.** Build `laiath-api` in release mode with SYCL, then from the repository root:

```bash
export ONEAPI_DEVICE_SELECTOR=level_zero:0
export LAIATH_SMOE_ENABLE=0
export LAIATH_MOE_SSD_ENABLE=1
export LAIATH_MOE_HOST_TIER_MB=16384
export LAIATH_MOE_CPU_EXPERTS=force
export LAIATH_MOE_CPU_EXPERTS_CPUS=16-23      # B50 host: 8 E-cores. B70 host: 8-15
export LAIATH_MOE_SSD_POOL_FRACTION=0.21      # B50. B70: 0.8
export LD_LIBRARY_PATH=$PWD/laiath/target/release:$LD_LIBRARY_PATH

python3 tools/server/moe_metrics_recorder.py --launch \
  --bin laiath/target/release/laiath-api --gguf <Qwen4-35B-A3B-UD-Q4_K_M first shard> \
  --server-log server.log --history history.jsonl --label offload \
  --perf-case 4K --reps 3 \
  --server-arg=--max-ctx --server-arg=8192 \
  --server-arg=--max-concurrent --server-arg=1 \
  --server-arg=--ssd-moe-enable \
  --server-arg=--mtp-gguf --server-arg=<Qwen4-35B-A3B MTP head Q4_K GGUF>
```

The request is the `4K` case of `workloads/perf-sweep/prompts.json` (temperature 0, thinking off, radix off, up to 1024
output tokens). Read the GGUF files once before booting so they start in the page cache. `LAIATH_MOE_SSD_POOL_FRACTION`
is a fraction of all 10240 experts, not of VRAM, so set it for each card's memory. The `history.jsonl` row holds the
speed, hit rate, accept rate and per-tier lookup counts.
One call is one boot and one row; the table is the mean of two boots. The B70 runs also set `LAIATH_MOE_SSD_STORE_DIR`
to put the store on a local disk.
