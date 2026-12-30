# laiath-engine-abi — Engine ABI Interface

> **KNOWN STALE (flagged 2026-09-16, not backfilled this pass):** this
> doc's header says v0.10, its version-table tail stops at 0.15.0
> marked "(this version)", and `ENGINE_ABI_VERSION` in code is actually
> `"0.22.0"` (added by Wave C's `engine_cache_control` field, see
> `docs/architecture/session-aware-cache-lifecycle.md`'s D14/C5
> section). This drift predates Wave C — none of the 0.16-0.22 bumps
> updated this file — and a full backfill (7 versions' worth of surface
> changes) is out of scope for Wave C's own task list. Treat
> `laiath-engine-abi/src/root.rs`'s own doc comment (the versioned
> `EngineRoot` field-addition log) and `laiath-engine-abi/src/lib.rs`'s
> `ENGINE_ABI_VERSION`/`VERSION_STRINGS` as the authoritative source of
> truth until this doc is refreshed.
>
> **0.25.0:** `RFeatureTrace` appends `m2_radix_kv_matched_tokens: u32` and
> `m1_state_tier: u8`; `m1_hit_tier` now means KV source tier (0/4/5/6).
>
> **0.26.0:** `RFeatureTrace` appends `m1_gdn_snapshot_policy: u8` (0 not reported,
> 1 GEOMETRIC, 2 RECENT, 3 UNIFORM_PREFIX) and `m1_gdn_snapshot_policy_src: u8`
> (0 not reported, 1 server_default, 2 evict_policy, 3 topology).
>
> **0.27.0:** `RFeatureTrace` drops `m4_triattention: u8` (experimental
> TriAttention feature removed; field was always 0). Breaking layout change.
>
> **0.28.0:** `RFeatureTrace` appends `hint_tier_requested_code: u8`,
> `hint_tier_applied_code: u8` (0 no hint, else tier + 1), `hint_p3_degraded_total: u64`,
> `pin_budget_bytes: u64`, `pinned_bytes: u64`; `RCacheControlVariant` appends
> `PlanHint { plan_id: RString, tier: u8, scope: u8 }` (scope 0 GLOBAL, 1 SESSION).
> `RPollOutcomeVariant` storage grew 48 -> 56 words (layout change): the API exe and
> the engine DLL must be rebuilt together; an older engine is refused.
>
> **0.29.0:** `RFeatureTrace` appends `tokenize_us: u64`, `tokenize_reused_tokens: u64`,
> `prompt_ids_hash: u64` (tokenize-reuse metrics; 0 from an older engine). Append-only.
>
> **0.32.0:** `RFeatureTrace` appends `prefill_forwards: u32` and `prefill_group_fwd_id: u64`
> (batched-prefill forward carrier; 0 from an older engine). Append-only. `RPollOutcomeVariant` storage grew 56 -> 64 words (layout change): rebuild the API exe and the engine DLL together.
>
> **0.33.0:** `RRoleVariant` appends `Developer` (OpenAI `developer` role). NonExhaustive append; an older engine sees an unknown role. No layout or vtable change.
>
> **0.34.0:** `EngineRoot` appends `engine_diagnostics_enabled` (the engine's `diagnostics` feature); vtable append, API exe and engine DLL rebuilt together.
>
> **0.35.0:** `RMessage` appends `reasoning_content: ROption<RString>` (prior-turn reasoning the client sent, verbatim string; `RNone` when absent, null, or folded into content by the minicpm5 api fold). Append-only; no vtable change.
>
> **0.36.0:** `RContentPartVariant` appends `VideoFrames { frames, fps, frames_indices, total_num_frames }`; NonExhaustive append, no layout or vtable change.
>
> **0.37.0:** `REngineRequest` appends `priority: u8`; `REngineConfig` appends `priority_scheduling: bool`; `RSchedulerSnapshot` appends preemption, resume and per-priority queue-wait metric fields. Layout change: rebuild API exe and engine DLL together.
>
> **0.38.0:** `RFeatureTrace` appends `route` and `route_reason` (qwen4moe speculation route and reason); layout change: rebuild API exe and engine DLL together.

Generated: 2026-06-01 (ABI v0.10 refresh — `RFeatureTrace` appends GPU frequency telemetry sourced from the new `laiath_kernels::sysman` Level Zero Sysman wrapper; hand-curated, cargo-public-api machine dump deferred until tooling available).

This document captures the **public binary interface** between `laiath-api.exe` and the engine cdylib (`laiath_engine.dll`). It is the abi_stable `RootModule` surface that crosses the FFI boundary.

> **Not the same as the HTTP-side surface.** The OpenAI-compat / Anthropic Messages endpoints (`/v1/chat/completions`, `/v1/messages`, `/v1/models`, `/health`) are documented elsewhere — they're laiath-api's CLIENT surface. THIS doc covers the api-side LOADER surface as it sees the engine.

> **Not the same as the engine-base internal surface.** The Rust types/fns the cdylib worker calls inside `laiath_engine_base::*` are documented at K-087 (engine-base-surface-contract — deleted, no replacement, issue #1177). THIS doc covers ONLY the abi_stable C-ABI surface that crosses cdylib boundaries.

## ABI version

```rust
pub const ENGINE_ABI_VERSION: &str = "0.38.0";
```

| Version | When | What changed |
|---|---|---|
| 0.38.0 | 2026-12-29 | **Minor (layout change):** `RFeatureTrace` appends `route: [u8; 16]` and `route_reason: [u8; 24]` (NUL-padded UTF-8 speculation route and reason of a qwen4moe request, zero = not reported); `RPollOutcomeVariant` storage grows 64 -> 72 words. Rebuild API exe and engine DLL together. |
| 0.37.0 | 2026-12-18 | **Minor (layout change):** `REngineRequest` appends `priority: u8`, `REngineConfig` appends `priority_scheduling: bool`, `RSchedulerSnapshot` appends preemption/resume/per-priority queue-wait metric fields before `_reserved`. Rebuild API exe and engine DLL together. |
| 0.36.0 | 2026-12-17 | **Minor (append-only):** `RContentPartVariant` appends `VideoFrames { frames, fps, frames_indices, total_num_frames }`; NonExhaustive append, no layout or vtable change. |
| 0.1.0 | δ-3 commit 1 (Phase γ initial release) | Initial 5-verb vtable: `engine_id`, `engine_open`, `engine_poll_event`, `engine_cancel`, `engine_close`. Initial `ROutcome` shape (no histograms / feature_trace / cache_events). |
| 0.2.0 | δ-3 commit 3.1 (`04fe4aee`, ADR-4=A) | Added `histograms: RVec<RHistogramBucket>`, `feature_trace: RFeatureTrace`, `cache_events: RVec<RCacheEvent>` to `ROutcome`. |
| 0.3.0 | δ-3 commit 4.1 (`55bc20c1`, ADR-1=A) | Appended `engine_init(REngineConfig)` to the vtable. |
| 0.3.1 | — | `ROutcome.actual_prefill_tokens` (oMLX-style accounting). |
| 0.4.0 | — | Appended `engine_recent_tier2_evicts()` to the vtable. *(removed in 0.7.0)* |
| 0.5.0 | — | Appended `engine_vram_snapshot()` to the vtable; new `RVramSnapshot` + `RVramTagEntry`. |
| 0.6.0 | — | `RVramTagEntry` + `RVramSnapshot` extended with cumulative alloc/free counters. |
| 0.7.0 | 2026-05-30 | **Major break:** drop session-level USM↔SSD tier cache. `REngineConfig` loses `kv_cache_dir` + `kv_tier2_mb`. `EngineRoot` loses `engine_recent_tier2_evicts`; `engine_vram_snapshot` becomes the new `last_prefix_field`. `EngineCloseStats` loses `tier3_writeback_bytes` (only `flushed_sessions` remains). `REvictRecord` removed entirely. Radix prefix cache is the only KV-reuse mechanism. `m1_hit_tier` keeps its u8 wire shape but emits only `0` (no hit) or `4` (radix hit); values 1..=3 are reserved/unused. |
| 0.7.1 | 2026-05-30 | **Additive (minor):** `RTokenEventVariant::ContentLogprob { text, token_id, logprob, top: RVec<RTopLogprob> }` + new `RTopLogprob { token, token_id, logprob }` (engine-detokenized `token`) for streaming logprobs / `top_logprobs` (#512). Emitted in place of `Content` for logprobs-enabled slots; no layout change to existing variants. Older API exes drop logprobs via the non-exhaustive default. |
| 0.7.2 | 2026-05-31 | **Additive (minor):** `bytes: RVec<u8>` field on `RTokenEventVariant::ContentLogprob` — this token's raw decoded bytes, so the api (no tokenizer) can carry OpenAI-faithful per-token `logprobs.content[].bytes` and reconstruct multi-token (byte-fallback) glyphs (#532 Item A). The engine now emits one `ContentLogprob` per content token (every token gets its own `logprob`/`top`/`bytes`); `text` may be `""` for a partial byte-fallback token. Field add only; no new variant; older API exes ignore the field. |
| 0.8.0 | 2026-05-31 | **Minor (append-only):** appended `engine_tq_metrics_snapshot() -> RResult<RTqMetricsSnapshot, EngineError>` to the vtable; `#[sabi(last_prefix_field)]` relocated from `engine_vram_snapshot` onto it. New `RTqMetricsSnapshot` struct (#527 — TurboQuant kernel counters: compress/decompress call/token/ns). Surfaced api-side at `/v1/metrics` → `laiath_tq_*`. No removals; handshake accepts. |
| 0.9.0 | 2026-05-31 | **Minor (append-only):** appended `engine_radix_snapshot() -> RResult<RRadixSnapshot, EngineError>` to the vtable; `#[sabi(last_prefix_field)]` relocated from `engine_tq_metrics_snapshot` onto it. New `RRadixSnapshot` struct (issue #520 — global radix prefix-cache stats: `prefix_match_hits/misses/partial`, `tree_nodes`, `tree_memory_bytes`, `kv_memory_saved_bytes`, `evictions`, `lock_ref_violations`, `active_references`, `pinned_nodes`, + trailing `_reserved`). Surfaced api-side at `/v1/stats` → `radix_cache`. No removals; api `dll.minor >= api.minor` handshake accepts. |
| **0.15.0** | **2026-06-17 (this version)** | **Minor (append-only):** appended `engine_gpu_bw_profile(window_ms: u32) -> RResult<RGpuBwProfile, EngineError>` to the vtable; `#[sabi(last_prefix_field)]` relocated from `engine_offload_snapshot` onto it. New `RGpuBwProfile` struct (`ok`, `read_gbps`/`write_gbps`, `read_bytes`/`write_bytes`, `reports`, `window_us`, `group: RString`, `error: ROption<RString>`). On-demand GPU memory-bandwidth profiling via the new `laiath_kernels::zet` Level Zero Tools/Metrics (OA/MDAPI) wrapper — reads the `MemoryProfile` group's `GPU_MEMORY_BYTE_{READ,WRITE}_RATE`, capturing the bandwidth `zes` (`zesMemoryGetBandwidth`) cannot on the LNL iGPU. The verb BLOCKS for ~`window_ms` (OA streamer is exclusive); the api calls it via `spawn_blocking` and surfaces it at `POST /v1/admin/gpu/bw-profile`. Validated on LNL: idle ≈ 1.9 GB/s, under decode ≈ 50 GB/s read. No removals; handshake accepts. |
| 0.14.0 | 2026-06-17 | **Minor (append-only):** `RFeatureTrace` appended six sysman MEMORY telemetry fields (`mem_sys_used_mb`, `mem_sys_total_mb`, `mem_bw_read_delta`, `mem_bw_write_delta`, `mem_bw_max_bytes_per_s`, `mem_bw_elapsed_us`) sourced from the new `laiath_kernels::sysman::memory_state` Level Zero Sysman wrapper (`zesDeviceEnumMemoryModules` / `zesMemoryGetProperties` / `zesMemoryGetState` / `zesMemoryGetBandwidth`; Windows-only). Same `LAIATH_SYSMAN` runtime gate / 50 ms `engine_mem_sampler` thread as the v0.10 frequency fields. State (free/used) is a high-water mark; bandwidth read/write counters are surfaced as a rollover-aware per-request delta (raw counter unit — the spec is ambiguous bytes-vs-32B-transactions, left to the consumer). Validated on LNL iGPU (2026-06-17): the shared UMA pool IS enumerated and reports state (used ≈ 0.86 GB / total ≈ 29.5 GB), but `zesMemoryGetBandwidth` is unsupported there so the four bandwidth fields stay 0; the two state fields populate. `RPollOutcomeVariant` NonExhaustive storage bumped 40 → 48 usize (RFeatureTrace +40B). No removals; existing `RFeatureTrace` field order through `m3_batched_draft_steps` is byte-for-byte unchanged. |
| 0.10.0 | 2026-06-01 | **Minor (append-only):** `RFeatureTrace` appended four GPU frequency telemetry fields (`peak_gpu_freq_mhz`, `min_gpu_freq_mhz`, `gpu_freq_throttle_mask`, `gpu_freq_buckets: [u32; 7]`) sourced from the new `laiath_kernels::sysman` Level Zero Sysman wrapper (Windows-only platform gate; non-Windows surfaces 0 fields). Default OFF; runtime opt-in only — set `LAIATH_SYSMAN=1` env var or call `POST /v1/admin/sysman/enable`. Sampled by the existing 50 ms `engine_mem_sampler` thread alongside `mem_peak_*`. `EngineRoot` gains two new verbs: `engine_sysman_set_enabled(enabled: bool) -> RResult<RSysmanStatus, EngineError>` (POST /v1/admin/sysman/{enable,disable}) and `engine_sysman_status() -> RResult<RSysmanStatus, EngineError>` (GET /v1/admin/sysman/status); `#[sabi(last_prefix_field)]` relocated from `engine_radix_snapshot` onto `engine_sysman_status`. New `RSysmanStatus` struct (`enabled` / `initialised`). Init is one-way (no `zesShutdown` in the L0 spec); disable just suppresses the `zesFrequencyGetState` call on each tick. `RPollOutcomeVariant` NonExhaustive storage budget bumped 28 → 32 usize to accommodate the larger `RFeatureTrace`. No removals; existing `RFeatureTrace` field order up to `sys_decode_tokens` is byte-for-byte unchanged. |

The api side enforces `dll.minor >= api.minor` automatically via `abi_stable::RootModule::load_from_file` handshake. Major bumps (e.g. 0.6 → 0.7) are refused at load time.

## EngineRoot vtable (the FFI boundary)

```rust
#[repr(C)]
#[derive(StableAbi)]
#[sabi(kind(Prefix(prefix_ref = EngineRootRef)))]
pub struct EngineRoot {
    pub engine_id:           extern "C" fn() -> RString,
    pub engine_open:         extern "C" fn(REngineRequest) -> RResult<REngineHandle, EngineError>,
    pub engine_poll_event:   extern "C" fn(REngineHandle, deadline_ms: u32) -> RResult<RPollOutcome, EngineError>,
    pub engine_cancel:       extern "C" fn(REngineHandle) -> RResult<(), EngineError>,
    pub engine_close:        extern "C" fn(REngineHandle) -> RResult<EngineCloseStats, EngineError>,
    pub engine_init:         extern "C" fn(REngineConfig) -> RResult<(), EngineError>,
    pub engine_vram_snapshot: extern "C" fn() -> RResult<RVramSnapshot, EngineError>,
    pub engine_tq_metrics_snapshot: extern "C" fn() -> RResult<RTqMetricsSnapshot, EngineError>,
    #[sabi(last_prefix_field)]
    pub engine_radix_snapshot: extern "C" fn() -> RResult<RRadixSnapshot, EngineError>,
}
```

### Lifecycle

```
RootModule::load_from_file(<dll>) -> EngineRootRef
    └─ engine_init(REngineConfig)            ← call ONCE per cdylib, post-load, pre-open
        └─ engine_open(REngineRequest)       ← per-request, returns REngineHandle (u64 alias)
            └─ engine_poll_event(handle, deadline_ms) ← repeat until terminal
                ├─ engine_cancel(handle)?     ← cooperative cancel, optional
                └─ engine_close(handle)       ← happy-path close
```

### Verb contracts

| Verb | Returns | Notes |
|---|---|---|
| `engine_id()` | engine identifier (`"laiath"`) | Cross-checked against `engines.toml` manifest key at api side. Mismatch ⇒ startup error (D-2). |
| `engine_init(config)` | `()` or `EngineError` | Called ONCE per loaded cdylib. Idempotent on same `gguf_path`; `EngineError { kind: ModelAlreadyInitialized }` on different path. Failure modes: `EngineInitFailed { message }` for GGUF-open / GPU-init / model-load / scheduler-construct errors. |
| `engine_open(req)` | `REngineHandle` (u64) | Engine-opaque handle. Consumed by matching `engine_close` (or implicitly invalidated by terminal poll outcome after `engine_cancel`). |
| `engine_poll_event(handle, deadline_ms)` | `RPollOutcome` or `EngineError` | `deadline_ms`: 0 = non-blocking, `u32::MAX` = wait forever, otherwise wait up to N ms. Terminal outcomes invalidate handle. |
| `engine_cancel(handle)` | `()` or `EngineError` | Cooperative. Engine MUST observe per-token. Idempotent. Per **DT-006**: cancel observation runs before any post-decode write site (e.g. radix entry insert at finalize). |
| `engine_close(handle)` | `EngineCloseStats` | Explicit close. Returns `EngineCloseStats { flushed_sessions }`. `Drop` on engine-side handle is a safety net but `engine_close` is the documented happy path. |
| `engine_vram_snapshot()` | `RVramSnapshot` or `EngineError` | Per-tag VRAM gauges + host-pinned counters from the engine cdylib's `vram_tracker`. The api side calls this verb (rather than reading its own `static TRACKER`) because `laiath-kernels` is statically linked into both binaries — see `docs/decision/design-tradeoff-registry.md` §DT-003. |

### Panic safety

Every engine implementation MUST wrap each `extern "C"` body in `catch_engine_panic`:

```rust
pub fn catch_engine_panic<R, F>(f: F) -> RResult<R, EngineError>
where F: FnOnce() -> R + UnwindSafe;
```

Panics that cross FFI are undefined behaviour; the helper turns them into `EngineError { kind: EngineInternal, .. }`.

## Request / response types

### `REngineRequest` — the per-request payload

```rust
pub struct REngineRequest {
    pub messages: RVec<RMessage>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub mirostat: RMirostat,
    pub tools: RVec<RToolSpec>,
    pub tool_choice: RToolChoice,
    pub response_format: RResponseFormat,
    pub seed: u64,
    pub stream: bool,
    pub extras: RVec<RKv>,
}
```

`extras` is the extension-point for ABI-stable additions that don't change the struct shape. Grammar specs ride here as RKv entries with keys `grammar.kind`, `grammar.spec`, `grammar.parallel_tool_calls`, `grammar.named_function`. Per-request opt-outs use `engine.disable_mtp` and `engine.disable_radix`.

### `REngineConfig` — the engine boot payload (v0.7)

```rust
pub struct REngineConfig {
    pub gguf_path: RString,
    pub gguf_mtp_path: ROption<RString>,
    pub max_ctx: u32,
    pub max_concurrent: u32,
    pub extras: RVec<RKv>,
}
```

`extras` carries optional config keys. Today the api passes `kv_cache_dtype` (e.g. `"turboquant_k3v4"`), `tq_min_context`, and `tq_skip_layers` through here. Engine MUST silently ignore unknown keys.

### `REngineHandle`

```rust
pub type REngineHandle = u64;
```

Engine-internal opaque handle.

## Streaming events

### `RPollOutcomeVariant` — what `engine_poll_event` returns

```rust
#[non_exhaustive]
pub enum RPollOutcomeVariant {
    Event(RTokenEvent),
    Done(ROutcome),
    Timeout,
}
pub type RPollOutcome = NonExhaustiveFor<RPollOutcomeVariant>;
```

### `RTokenEventVariant` — per-token / control events emitted via `Event(_)`

```rust
#[non_exhaustive]
pub enum RTokenEventVariant {
    PrefillDone { prompt_tokens: u32 },     // P-2: emit immediately after tokenization;
                                              //      api delays Anthropic message_start until this arrives.
    Reasoning(RString),                       // chain-of-thought delta (Qwen3 </think> rolling)
    Content(RString),                         // visible-content delta
    ContentLogprob {                          // v0.7.1: visible-content delta WITH logprobs (#512)
        text: RString, token_id: u32, logprob: f32, top: RVec<RTopLogprob>,
        bytes: RVec<u8>,                      // v0.7.2: this token's raw bytes (#532 Item A)
    },
    ToolCall(RToolCall),                      // initial tool-call frame
    ToolCallDelta(RToolCallDelta),            // partial argument streaming
}
pub type RTokenEvent = NonExhaustiveFor<RTokenEventVariant>;
```

### `ROutcome` — terminal payload via `Done(_)` (v0.3.1+ fields)

```rust
pub struct ROutcome {
    pub finish_reason: RFinishReason,
    pub completion_tokens: u32,
    pub prompt_tokens: u32,
    pub prefill_ms: u32,
    pub decode_ms: u32,
    pub ttft_ms: u32,
    pub histograms: RVec<RHistogramBucket>,
    pub feature_trace: RFeatureTrace,
    pub cache_events: RVec<RCacheEvent>,      // v0.7: only tier=4 (radix) events emitted.
    pub actual_prefill_tokens: u32,           // v0.3.1: prompt_tokens − radix_replayed_tokens
}
```

## Enum surfaces (NonExhaustive)

Every enum below is `#[non_exhaustive]` + `#[sabi(kind(WithNonExhaustive(_)))]`. Adding a variant in a future minor bump is ABI-compatible: older api code surfaces unknown variants as `Err(NonExhaustiveError)` rather than misinterpreting bytes.

| Variant enum | Public type alias | Variants (today) |
|---|---|---|
| `RRoleVariant` | `RRole` | `User`, `Assistant`, `System`, `Tool`, `Developer` (v0.33.0) |
| `RContentPartVariant` | `RContentPart` | `Text(RString)`, plus image/audio/tool-result variants currently text-collapsed driver-side |
| `RToolChoiceVariant` | `RToolChoice` | `Auto`, `None`, `Required`, `Function(RString)` |
| `RResponseFormatVariant` | `RResponseFormat` | `Text`, `JsonObject`, `JsonSchema(RString)`, `Grammar(RString)` |
| `RMirostatVariant` | `RMirostat` | `Off`, `V1 { tau, eta }`, `V2 { tau, eta }` |
| `RKvVariantVariant` | `RKvVariant` | `Bool(bool)`, `I64(i64)`, `F64(f64)`, `Str(RString)`, `Bytes(RVec<u8>)` |
| `RFinishReasonVariant` | `RFinishReason` | `Stop`, `Length`, `Cancelled`, `ToolCalls`, `Error`, `GrammarViolation`, `ContentFilter` |
| `RTokenEventVariant` | `RTokenEvent` | (see "Streaming events" above) |
| `RPollOutcomeVariant` | `RPollOutcome` | `Event(_)`, `Done(_)`, `Timeout` |
| `EngineErrorKindVariant` | `EngineErrorKind` | `InvalidHandle`, `EngineInternal`, `ModelAlreadyInitialized`, `EngineInitFailed`, `GrammarParseError`, ... |

## Supporting structs

```rust
pub struct RMessage           { pub role: RRole, pub content: RVec<RContentPart>, pub reasoning_content: ROption<RString>, ... }
pub struct RFunctionCall      { pub name: RString, pub arguments: RString }
pub struct RFunctionCallDelta { pub name: ROption<RString>, pub arguments_delta: RString }
pub struct RToolCall          { pub id: RString, pub function: RFunctionCall }
pub struct RToolCallDelta     { pub id: RString, pub function: RFunctionCallDelta }
pub struct RToolSpec          { pub name: RString, pub description: RString, pub parameters: RString }
pub struct RKv                { pub key: RString, pub value: RKvVariant }
pub struct RTopLogprob        { pub token: RString, pub token_id: u32, pub logprob: f32 }  // v0.7.1 (#512)

pub struct RHistogramBucket   { pub p: u8, pub label: RString, pub count: u32, pub mean_us: u32, ... }
pub struct RFeatureTrace {
    /// KV entry source tier, 0 none / 4 GPU / 5 host / 6 NVMe,
    /// nonzero only on radix reuse.
    pub m1_hit_tier: u8,
    pub m5_mtp_drafted: u32,
    pub m5_mtp_accepted: u32,
    pub m6_grammar_active: u8,
    pub m6_grammar_constrained: u32,
    pub m3_batched_decode_steps: u32,
    pub m3_decode_steps_total: u32,
    pub prefill_chunk_count: u32,
    pub m5_draft_ms_total: u32,
    pub m5_verify_ms_total: u32,
    pub m5_cycles: u32,
    pub m2_radix_hit: u8,
    pub m2_radix_matched_tokens: u32,
    pub m2_radix_replayed_tokens: u32,
    pub mem_peak_host_rss_mb: u32,
    pub mem_peak_device_mb: u32,
    pub mem_peak_kv_mb: u32,                  // currently always 0 — paged-pool occupancy
                                              // not yet exposed via a cheap atomic on BlockPool.
    pub mem_gdn_state_mb: u32,
    pub sys_decode_active_us: u64,
    pub sys_decode_tokens: u64,
    // v0.10 GPU frequency telemetry (sysman): peak_gpu_freq_mhz,
    // min_gpu_freq_mhz, gpu_freq_throttle_mask, gpu_freq_buckets: [u32; 7].
    // v0.11: m3_batched_draft_steps: u32.
    // v0.14 sysman MEMORY telemetry (zesMemoryGetState / GetBandwidth):
    pub mem_sys_used_mb: u32,                 // peak system-wide GPU used (cross-process)
    pub mem_sys_total_mb: u32,                // system-wide GPU total (constant)
    pub mem_bw_read_delta: u64,               // rollover-aware read-counter Δ over request
    pub mem_bw_write_delta: u64,              // rollover-aware write-counter Δ over request
    pub mem_bw_max_bytes_per_s: u64,          // last observed maxBandwidth (bytes/sec)
    pub mem_bw_elapsed_us: u64,               // µs spanned by the bandwidth deltas
    // (all v0.10/v0.14 sysman fields are 0 unless LAIATH_SYSMAN is on AND
    //  the device enumerates the relevant domain/module — Intel iGPU: off)
    pub reserved: [u32; 0],
    // v0.25.0 (appended last):
    pub m2_radix_kv_matched_tokens: u32,      // radix KV-entry matched_len (>= m2_radix_matched_tokens; reported even without snapshot reuse; 0 only if no entry matched)
    pub m1_state_tier: u8,                    // GDN snapshot / Gemma4 SWA window source tier, same codes as m1_hit_tier
    // v0.26.0 (appended last):
    pub m1_gdn_snapshot_policy: u8,           // 0 not reported, 1 GEOMETRIC, 2 RECENT, 3 UNIFORM_PREFIX
    pub m1_gdn_snapshot_policy_src: u8,       // 0 not reported, 1 server_default, 2 evict_policy, 3 topology
    // v0.28.0 (appended last):
    pub hint_tier_requested_code: u8,         // 0 no hint, else tier + 1
    pub hint_tier_applied_code: u8,           // 0 no hint, else tier + 1
    pub hint_p3_degraded_total: u64,
    pub pin_budget_bytes: u64,
    pub pinned_bytes: u64,
    // v0.29.0 (appended last):
    pub tokenize_us: u64,                     // rendered text -> token ids wall time, microseconds
    pub tokenize_reused_tokens: u64,          // prompt tokens taken from the tokenizer reuse table
    pub prompt_ids_hash: u64,                 // hash of the final prompt token ids; 0 = not computed
    // v0.32.0 (appended last):
    pub prefill_forwards: u32,                // prefill forward passes that served this request
    pub prefill_group_fwd_id: u64,            // batched-prefill group forward id; 0 = not in a group
    // v0.38.0 (appended last):
    pub route: [u8; 16],                      // qwen4moe speculation route (NUL-padded UTF-8); zero = not reported
    pub route_reason: [u8; 24],               // qwen4moe route reason (NUL-padded UTF-8); zero = not reported
}
pub struct RCacheEvent        { pub tier: u8, pub hit: u8, pub _pad: u16 }   // tier=4 only
pub struct EngineError        { pub kind: EngineErrorKind, pub message: RString, pub source: ROption<RString> }
pub struct EngineCloseStats   { pub flushed_sessions: u32 }
```

## Panic-safety helper

```rust
pub fn catch_engine_panic<R, F>(f: F) -> RResult<R, EngineError>
where F: FnOnce() -> R + UnwindSafe;
```

Wraps a closure, catching any `panic!` and converting to `RErr(EngineError { kind: EngineInternal, message: <panic msg>, .. })`. Every engine FFI export MUST use this — a panic crossing the FFI boundary is undefined behaviour.

## Stability guarantees

- **Within a minor version (e.g. v0.7.x)**: zero ABI changes. Patch bumps are bug-fix-only.
- **Minor bump (v0.x → v0.(x+1))**: ABI-compatible additions only. New variants on `#[non_exhaustive]` enums; new fields on prefix-typed structs APPENDED after `last_prefix_field`. Loaded older cdylibs continue to work via abi_stable's handshake.
- **Major bump (v0.x → v(x+1).0)**: breaking. Removing a field, reordering vtable verbs, changing `#[repr]`, etc. Engine cdylibs built for v0.x are refused at load time.

## References

- abi_stable docs: <https://docs.rs/abi_stable> — `RootModule`, `NonExhaustive`, `RVec`/`RString`/`RResult` layout guarantees.
- `docs/decision/design-tradeoff-registry.md` §DT-003: api.exe + every engine cdylib MUST share the same rustc + linker ABI; `rust-toolchain.toml` hard-pins to `1.88.0`.
- `docs/architecture/authoritative-architecture.md` §3.10: engine DLL boundary — closes G-2.
- K-087 (engine-base-surface-contract — deleted, no replacement, issue #1177): `laiath-engine-base` internal surface (the engine-side Rust types, not the FFI surface).

## Generation

This doc was hand-curated 2026-05-30 from `crates/laiath-engine-abi/src/{lib.rs, root.rs}` because `cargo-public-api` is not currently installed in the dev environment. To regenerate from the source after structural changes:

```bash
cargo install cargo-public-api      # one-time
cargo public-api -p laiath-engine-abi --all-features > crates/laiath-engine-abi/ENGINE_ABI_INTERFACE.machine.md
```

Then reconcile the machine dump with this hand-curated doc. The machine dump is exhaustive but not pedagogical; this doc trades exhaustiveness for readability.
