---
feature_id: moe-expert-loading
feature_name: MoE Expert Cache Loading (VRAM LRU expert cache for streamed weights)
status: IN_PROGRESS
last_reviewed: 2026-10-26
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
type: feature_spec
---

# Feature: MoE expert cache loading (`ExpertCache`)

Symbols and file names are cited without line numbers. Paths are under `laiath/crates/laiath-engine-base/src/` unless prefixed.
`expert_cache.rs` = `model/expert_cache.rs`; `weights.rs` = `model/weights.rs`; `moe_qwen.rs` = `model/layers/moe_qwen.rs`.
Status IN_PROGRESS (partial): implemented and reachable from the server, but only through an env-only entry point, only for decode and MTP verify of layers that did not fit in VRAM,
and its Prometheus counters are never fed. The SSD-offload feature (`docs/features/moe-expert-ssd-offload.md`) does not use this cache's VRAM pool.

## 1. Summary

- Entry point: `LAIATH_STREAM_WEIGHTS=1` (env only; no CLI flag). The engine loads the global tensors, memory-maps the GGUF as a `WeightCache` and caches as many whole layers on the device as a modeled
  peak-memory budget allows (`cache_all_layers`); the remaining layers are "offloaded" (`lib.rs`, `weights.rs`).
- For an offloaded layer, decode and MTP verify keep a build-once resident "expert-skipped" layer (attention, GDN, norms, shared expert, router; SOA-converted) and serve the routed experts per token from `ExpertCache`
  (`decode.rs`, `verify.rs`). The cache is a flat LRU pool of per-expert slots in VRAM; a miss copies the expert from the host mmap.
- Opt-out: `LAIATH_DECODE_EXPERT_OFFLOAD=0` -> offloaded layers are reloaded and re-converted from the GGUF on every token (`weights.rs`; `load_layer` branch at `decode.rs`).
- Not used for: prefill (offloaded layers are fully reloaded; `prefill_streaming_qwen`, which takes an `ExpertCache`, is not called by the engine), batched decode of N sessions (its streaming branch is SSD-only, `batched_decode.rs`;
  non-SSD offloaded layers there take `load_layer`), Gemma 4.

## 2. Scope

| Item | Value |
|---|---|
| Models | Qwen MoE (Qwen3.5 / 3.6 families through `moe_forward_streaming_qwen`); dense-FFN models are refused when `LAIATH_STREAM_WEIGHTS=1` (`lib.rs`, `weights.rs`) |
| Phases | single-session decode (`decode.rs`), MTP verify (`verify.rs`) |
| Layers | only offloaded layers (`il >= weights.layers.len()`); resident layers keep their own SOA experts (`decode.rs`) |
| Requires | a retained `WeightCache` (`weights.rs` keeps it only when at least one layer is offloaded and expert offload is not disabled) |
| Gate/up dtype | the batched / gather-free route needs Q4_K (12) gate and up; other dtypes use the per-expert micro-dispatch route |

## 3. Mechanism

### 3.1 Layer residency (`cache_all_layers`, `weights.rs`)

- Budget: with expert offload on, `max_layers = min(n_layers, (safe_ceiling - fixed_overhead) / marginal_per_cached)` from `decode_peak_usm_model` (`weights.rs`):
  `safe_ceiling = 0.78 * device global memory` (or `LAIATH_SAFE_USM_MB`), `marginal_per_cached = max(layer0_size, LAIATH_MARGINAL_PER_CACHED_MB (645))`,
  `fixed_overhead = max(global arena + ExpertCache pool bytes, LAIATH_FIXED_OVERHEAD_MB (3967))`. With offload opt-out the budget is `(device memory - arena - layer0 - 4 GiB headroom) / layer0_size`.
- `LAIATH_MAX_CACHED_LAYERS=N` overrides the count. A residency past the modeled ceiling is refused at load time (over-commit guard, `weights.rs`) unless `LAIATH_ARENA_SHARED` is set,
  because the target UMA backend corrupts memory instead of failing.
- Layers loaded this way are SOA-converted (`convert_layers_q8_to_soa`, `lib.rs`).

### 3.2 Offloaded layer, per decode / verify step (`decode.rs`; `verify.rs`)

1. `build_decode_resident_layer(il)` (`weights.rs`) runs once per layer and stores the result in `decode_resident_layers`; it uploads only non-expert tensors and SOA-converts the attention / GDN projections.
2. The MoE call is `moe_forward_streaming_qwen` with the cache from `with_decode_expert_cache` (`weights.rs`).

### 3.3 `ExpertCache` (`expert_cache.rs`)

- Pool: `ExpertCache::new` allocates one device buffer of `n_slots = vram_budget / slot_bytes` slots, `vram_budget = LAIATH_DECODE_EXPERT_CACHE_MB` MiB (default 1024; `weights.rs`).
  Each slot stores the expert twice: an AOS region (`[gate|up|down]` raw quantised bytes, 256-aligned) and an SOA region (K-quant planes), so `slot_bytes = 2 * align256(gate + up + down)` where each term is the per-expert maximum over layers
  (`expert_byte_sizes`, `weights.rs`). Printed: `[expert_cache] Initialized: <n> slots x <KB> KB = <MB> MB VRAM`.
- Key / eviction: `(layer, expert)` -> slot via a `HashMap`; a miss takes the first slot with no key, else the slot with the smallest `lru_tick` (linear scan, `find_evict_slot`).
- Per token and layer (`moe_qwen.rs`, non-SSD branch): router matvec + top-k softmax, top-k indices D2H, `prefetch_async(layer, top_k)` (`expert_cache.rs`) uploads each missing expert (AOS region on the copy queue, then the
  SOA planes via `write_soa_planes`, which splits the host AOS bytes into planes on the CPU and issues synchronous H2D plane copies), then `sync_prefetch` (`depend_on_copies`) makes the compute queue wait for the copy queue.
  The experts are then computed in one of two routes:
  - micro-dispatch (default, `moe_qwen.rs`): per expert `get_expert` + gate matvec, up matvec, SwiGLU, down matvec, `scaled_add` into the f32 accumulator, dtype-aware via the AOS region;
  - gather-free batched route (`LAIATH_OSCAR_BATCHED_OFFLOAD_MOE=1` and gate/up Q4_K, `moe_qwen.rs`): per expert the fused gate+up+SwiGLU SOA kernel reads the slot's SOA planes in place, the down projection uses the SOA
    kernel for Q4_K / Q6_K and the AOS matvec otherwise. With this flag the gate/up AOS copies are skipped (`skip_aos_gate_up`, `expert_cache.rs`); the AOS down copy is always kept.
- Shared expert, bf16 residual sync and cross-layer fuse follow as in the resident path; for the non-SSD streaming branch `moe_accum` is re-synced to bf16 afterwards (`decode.rs`).
- Host source: `WeightCache` is a read-only mmap of the GGUF tensor region (`weights.rs`), so a miss first-touches page-cache pages and may read from disk through the OS; there is no separate SSD tier in this feature.
- Counters: `hits` / `misses` (`Arc<AtomicU64>`) are incremented only inside `get_expert`. Because `prefetch_async` fills the slots before `get_expert` runs, the counters record hits except when a prefetch evicts an expert of the same call
  (`n_slots < n_used`); they do not measure how many experts were uploaded. `LAIATH_PROFILE_MOE=1` prints per-layer upload/compute split (`moe_qwen.rs`) and `LAIATH_PROFILE_RELOAD=1` per-miss byte / read / aos / soa host time (`expert_cache.rs`).

### 3.4 Table / SSD modes do not use the pool

`with_decode_expert_cache` builds a zero-slot placeholder (`ExpertCache::new_unused`, `expert_cache.rs`) when the dGPU table is active or SSD offload is on (`weights.rs`); in those modes only its lazily allocated
pointer scratch is used (`moe_qwen.rs`).

## 4. Eligibility and fallback

| Condition | Behaviour |
|---|---|
| `LAIATH_STREAM_WEIGHTS` unset | all layers loaded resident (`ModelWeights::load`); this feature never runs |
| All layers fit (`uncached == 0`) | `WeightCache` is dropped, nothing is offloaded (`weights.rs`) |
| `LAIATH_DECODE_EXPERT_OFFLOAD=0` | offloaded layers fully reloaded per token; `WeightCache` dropped |
| No `WeightCache` | `moe_forward_streaming_qwen` errors `ExpertCache requires preloaded WeightCache` (`moe_qwen.rs`) |
| MTP verify | same path as decode (`verify.rs` for the second verify host) |
| Batched decode (N sessions), non-SSD offloaded layer | `load_layer` full reload per layer (`batched_decode.rs`) |
| `LAIATH_DEBUG_FOLD_LAYERS` active | fold mode bypasses the path (`fold_active`, `decode.rs`) |

## 5. Lifecycle

`decode_expert_cache` and `decode_resident_layers` live in `ModelWeights` behind mutexes (`weights.rs`). The cache is built lazily on first use and never shrunk or freed before process exit; its VRAM is counted in the
load-time budget (`weights.rs`) and tagged `ExpertCache` in the memory tracker (`memtrace.rs`). Drop frees the pool and scratch buffers (`expert_cache.rs`).

## 6. Interactions

- With SSD offload on, the cache is only a placeholder (section 3.4) and the SSD path never reads `WeightCache` for experts. Combining `LAIATH_STREAM_WEIGHTS=1` with SSD offload was not traced (UNVERIFIED).
- Prefix / radix, MTP: MTP verify uses the same offloaded-layer path (`verify.rs`); no refusal of any combination was found in code.
- Memory: `peak USM` modeling is calibrated for a 16.4 GB UMA iGPU (constants in `weights.rs`); other devices rely on the derived terms and the env overrides.

## 7. Config

| Knob | Default | Read at |
|---|---|---|
| `LAIATH_STREAM_WEIGHTS` | off | `lib.rs`, |
| `LAIATH_DECODE_EXPERT_OFFLOAD` | on (`=0` disables) | `weights.rs` |
| `LAIATH_DECODE_EXPERT_CACHE_MB` | 1024 | `weights.rs`, |
| `LAIATH_OSCAR_BATCHED_OFFLOAD_MOE` | off | `expert_cache.rs`, `moe_qwen.rs` (cached probe) |
| `LAIATH_MAX_CACHED_LAYERS`, `LAIATH_SAFE_USM_MB`, `LAIATH_MARGINAL_PER_CACHED_MB`, `LAIATH_FIXED_OVERHEAD_MB`, `LAIATH_ARENA_SHARED` | derived / unset | `weights.rs` |
| `LAIATH_PROFILE_MOE`, `LAIATH_PROFILE_RELOAD` | off | `moe_qwen.rs`, `expert_cache.rs` |
| Cargo feature `expert-cache-debug` | off | restores the `[expert_cache] hits=... hit_rate=...` stderr line in `report_stats` (`expert_cache.rs`) |

## 8. Observability

- `laiath_expert_cache_hits_total` / `laiath_expert_cache_misses_total` are declared and rendered (`laiath-api/src/handlers/metrics.rs`) from `ServerMetrics::record_expert_cache` (`laiath-api/src/metrics.rs`), but no
  production code calls `record_expert_cache` (searched `laiath-api/src`, `laiath-engine`): in the server they stay 0. The per-request `expert_cache_hit_rate` in API responses comes from the SSD-pool counters, not this cache
  (`laiath-api/src/engine.rs`).
- stderr: `[weights] GPU: ... expert_offload=<bool> ... ~N of M layers cached`, `[weights] retaining host WeightCache for decode expert-offload`, `[expert_cache] Initialized ...`, `[expert_cache] Coverage: ...`.

## 9. Known limits

- Entry is env-only; there is no CLI flag and no profile in `workloads/ci-profiles` that sets `LAIATH_STREAM_WEIGHTS`.
- Prefill and batched decode do not use the cache (section 1), so only single-session decode and MTP verify benefit.
- Slots store each expert twice (AOS + SOA), so the default 1 GiB pool holds roughly half as many experts as the raw sizes suggest.
- Dead or test-only code in `expert_cache.rs` (no callers outside the file or tests): `prefetch`, `upload_expert_async`, `soa_run` (device gather), `prefetch_async_ssd`, `upload_expert_copy_queue_ssd`.
- Prometheus counters are not wired (section 8). Hit/miss counters are not a miss-rate measurement (section 3.3).
- UNVERIFIED: ordering safety between a slot being overwritten by the copy queue and an earlier layer's kernel still reading the same slot (the code relies on `depend_on_copies` in one direction only); not traced here.
- UNVERIFIED: no benchmark artifact for the cache's speed exists in the tree, so no throughput or hit-rate number is stated.

## 10. Tests

- `laiath-engine-base/src/model/expert_cache.rs` in-file: `concurrent_hits_counter_is_atomic`, `cloned_counter_handles_share_state`, `soa_run_plane_stride_is_contiguous`.
- `laiath-core/tests/expert_cache_logic_test.rs`: a CPU-only mock of the slot / key / eviction logic (it does not exercise the real `ExpertCache`).
- `laiath-core/tests/streaming_moe_test.rs`: end-to-end top-1 check through `prefill_streaming` with an `ExpertCache`; GGUF path from `LAIATH_TEST_GGUF` (default: a hard-coded Windows path), skips when missing (Nightly, GPU).
- `laiath-bench/src/bin/decode_parity_sweep.rs`: decode parity binary for `LAIATH_DECODE_EXPERT_OFFLOAD` (run with `LAIATH_STREAM_WEIGHTS=1`); not a CI test.
