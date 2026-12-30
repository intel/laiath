// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `EngineRoot` — the `abi_stable::RootModule` that every
//! `laiath_engine_*.dll` exports.
//!
//! Authoritative references:
//! - `.laiath/tasks/05-02-api-engine-split/prd.md` D-1 (abi_stable strategy),
//!   D-5 (cancellation), D-6 (versioning policy), D-2 (DLL discovery /
//!   manifest key cross-check).
//! - `.laiath/tasks/05-02-api-engine-split/research-plan.md`
//!   §2.2 (NonExhaustive day-1 — ADR-2),
//!   §3.4 (`engine_poll_event` deadline_ms semantics + `engine_close`
//!   shape),
//!   §8 row 1 (every FFI export MUST go through `catch_engine_panic`).
//!
//! ## Why this is a `Prefix` type, not a `sabi_trait`
//!
//! Per D-1 and research-plan §3.4, the cross-FFI surface is pull-based
//! (no async-across-FFI). A `Prefix` type lets future minor ABI bumps
//! add new function-pointer fields after `last_prefix_field` without
//! breaking older binaries on either side of the boundary (D-6 minor
//! bump rule). Adding a method *before* `last_prefix_field` or
//! reordering existing fields is a major bump — that is by design.
//!
//! ## Type dependencies (defined by α-2 in `lib.rs`)
//!
//! `REngineRequest`, `RPollOutcome`, `EngineError`, `EngineCloseStats`
//! are owned by α-2. This module references them via `crate::*` and
//! will fail to compile until α-2 lands. That is the documented build
//! ordering — see the task brief and research-plan §3.4.

use std::panic::{catch_unwind, AssertUnwindSafe};

use abi_stable::{
    declare_root_module_statics,
    library::RootModule,
    sabi_types::VersionStrings,
    std_types::{ROption, RResult, RString},
    StableAbi,
};

// α-2 owns these definitions; we re-import them via `crate::*` so that
// when α-2 lands the file compiles without further edits. Per task
// brief: do NOT stub these; let the build break loudly until α-2 ships.
use crate::{
    EngineCloseStats, EngineError, RCacheControl, RCacheControlOutcome, RDebugDump, REngineConfig,
    REngineLogCallback, REngineRequest, RGpuBwProfile, ROffloadSnapshot, RPollOutcome,
    RRadixSnapshot, RSchedulerSnapshot, RSysmanStatus, RTqMetricsSnapshot, RVramSnapshot,
};

/// Engine-opaque session/request handle. The API exe must treat it as
/// a black-box `u64` cookie and only return it back to the engine that
/// produced it. Engines are free to interpret it (slab index, packed
/// pointer, …) — see research-plan §3.4 (handle opaqueness).
///
/// Why `u64` and not `*mut c_void`: keeps the FFI struct trivially
/// `StableAbi` without raw-pointer ABI hazards, and forbids the API
/// from accidentally dereferencing it. (D-1 — no shared-memory
/// hazards across the boundary.)
pub type REngineHandle = u64;

/// The exported root module of every `laiath_engine_*.dll`.
///
/// ## Field ordering & version policy (D-6, ADR-2)
///
/// The first five fields (`engine_id` through `engine_close`) are part
/// of v0.1 (initial release). Every minor bump since has appended a new
/// field immediately after whichever field currently carries
/// `#[sabi(last_prefix_field)]`, then moved that marker onto the new
/// field — see the version-by-version log further down this doc comment
/// (currently ending at 0.22.0 / `engine_cache_control`) for the
/// authoritative, kept-up-to-date history of where the marker has lived.
/// **Do not trust a specific field name in THIS paragraph as the current
/// marker location — check the `#[sabi(last_prefix_field)]` attribute
/// directly on the struct below, or the versioned log, instead**; this
/// paragraph previously named `engine_init` as the anchor long after the
/// marker had moved past it, which would have caused a silent *major*
/// ABI break (an append landing before the real `last_prefix_field`) had
/// a future change trusted this prose over the actual attribute.
/// Reordering or removing any existing field is always a *major* break,
/// regardless of where the marker currently sits.
///
/// ## Panic safety (research-plan §8 row 1)
///
/// Every engine implementation MUST wrap the body of each `extern "C"`
/// export in [`catch_engine_panic`]. A panic that crosses the FFI
/// boundary is undefined behaviour; this trait's contract is that
/// panics become `EngineError { kind: EngineInternal, .. }`.
#[repr(C)]
#[derive(StableAbi)]
#[sabi(kind(Prefix(prefix_ref = EngineRootRef)))]
#[sabi(missing_field(panic))]
pub struct EngineRoot {
    /// Returns the engine's identifier string, e.g. `"default"` or
    /// `"int4_pure"`. The API loader cross-checks this against the
    /// `engines.toml` manifest key (D-2 hardening: mismatch ⇒ startup
    /// error).
    pub engine_id: extern "C" fn() -> RString,

    /// Open a generation request. Returns an engine-opaque handle on
    /// success. The handle is consumed by the matching `engine_close`
    /// (or implicitly invalidated by `engine_cancel` followed by a
    /// terminal poll outcome — see research-plan §3.4).
    pub engine_open:
        extern "C" fn(req: REngineRequest) -> RResult<REngineHandle, EngineError>,

    /// Pull the next streaming event. `deadline_ms` is the caller-side
    /// budget per research-plan §3.4:
    ///
    /// - `0`         — non-blocking; return immediately with
    ///   `RPollOutcomeVariant::Timeout` if no event is ready.
    /// - `u32::MAX`  — wait forever (until an event or terminal state).
    /// - any other N — wait up to N milliseconds, then return
    ///   `RPollOutcomeVariant::Timeout` if still empty.
    ///
    /// Terminal outcomes (`RPollOutcomeVariant::Done(_)` or any
    /// `RErr(EngineError)`) invalidate the handle — subsequent polls
    /// MUST return `EngineError { kind: InvalidHandle, .. }`. Use of
    /// `InvalidHandle` (rather than a separate `HandleClosed`)
    /// intentionally conflates "never opened" and "already terminal":
    /// from the API's perspective both are programming errors and
    /// distinguishing them inside the FFI buys nothing. Recorded as a
    /// design-doc trade-off (see `design-doc.md` §LLD).
    pub engine_poll_event: extern "C" fn(
        handle: REngineHandle,
        deadline_ms: u32,
    ) -> RResult<RPollOutcome, EngineError>,

    /// Cooperative cancel (D-5). Engine MUST observe the flag at least
    /// once per generated token. Idempotent — calling twice is not an
    /// error. Per D-7 / DT-006, cancel observation runs *before* any
    /// post-decode write site (e.g. radix-tree entry insert at
    /// finalize) inside the engine's generation loop.
    pub engine_cancel:
        extern "C" fn(handle: REngineHandle) -> RResult<(), EngineError>,

    /// Explicit close: returns shutdown stats. `Drop` on the handle
    /// (engine-side) is a safety net but `engine_close` is the
    /// documented happy path — see research-plan §3.4. (Pre-v0.7 this
    /// also flushed a tier-3 SSD writeback queue; the tier cache was
    /// removed in ABI v0.7 so close is now a synchronous handle
    /// teardown only.)
    pub engine_close:
        extern "C" fn(handle: REngineHandle) -> RResult<EngineCloseStats, EngineError>,

    /// Initialize process-global engine state from `REngineConfig`.
    /// Called ONCE per loaded cdylib, after `RootModule::load_from_file`,
    /// BEFORE any `engine_open`. Subsequent calls with a different
    /// `gguf_path` return `EngineError { kind: ModelAlreadyInitialized,
    /// .. }`. Same-path repeat calls are idempotent. A construction
    /// failure (GGUF open, GPU init, model load, scheduler/cache
    /// construction) returns `EngineError { kind: EngineInitFailed,
    /// message: <reason>, .. }`.
    ///
    /// Lifecycle ordering: `engine_init` → `engine_open` → `engine_poll_event`
    /// → (`engine_cancel`?) → `engine_close`.
    ///
    /// Added in v0.3 (δ-3 commit 4.1, ADR-1=A).
    pub engine_init:
        extern "C" fn(config: REngineConfig) -> RResult<(), EngineError>,

    /// Snapshot of the engine-side `laiath_kernels::vram_tracker` state.
    /// Returns per-tag {current, peak, live_allocs} bytes plus host-pinned
    /// counters. The api MUST call this verb (rather than reading
    /// `vram_tracker::snapshot_by_tag()` directly) to get correct values:
    /// `laiath-kernels` is statically linked into both binaries, so the
    /// api-side `static TRACKER` is a separate instance from the
    /// engine-side one and is never written. See `RVramSnapshot` docs
    /// for the field semantics.
    ///
    /// Returns a zero-filled snapshot when `engine_init` has not yet
    /// completed (no engine state to snapshot from).
    ///
    /// Added in v0.5. Re-marked `last_prefix_field` in v0.7 after
    /// `engine_recent_tier2_evicts` was removed. Unmarked in v0.8
    /// (`engine_tq_metrics_snapshot` appended after).
    pub engine_vram_snapshot:
        extern "C" fn() -> RResult<RVramSnapshot, EngineError>,

    /// Snapshot of the engine-side TurboQuant kernel counters. Returns
    /// cumulative call/token counts from
    /// `laiath_kernels::turboquant::tq_metrics_snapshot()`. Same
    /// cross-cdylib motivation as `engine_vram_snapshot`: the api-side
    /// copy of `laiath-kernels` statics is never incremented.
    ///
    /// Returns a zero-filled snapshot when `engine_init` has not yet
    /// completed.
    ///
    /// Added in v0.8. Unmarked in v0.9 (`engine_radix_snapshot` appended
    /// after).
    pub engine_tq_metrics_snapshot:
        extern "C" fn() -> RResult<RTqMetricsSnapshot, EngineError>,

    /// Snapshot of the engine-side `laiath-cache::RadixTree` metrics
    /// (issue #520). The api MUST call this verb rather than reading the
    /// radix counters directly: `laiath-cache` is statically linked into
    /// the engine cdylib, so the api-side instance is a dead copy that is
    /// never written (same cross-cdylib trap as `engine_vram_snapshot`,
    /// DT-003). See `RRadixSnapshot` docs for field semantics and
    /// the caliber-A counting convention.
    ///
    /// Returns a zero-filled `RRadixSnapshot::default()` when the radix
    /// backend is Flat / radix-off (no tree to snapshot) or when
    /// `engine_init` has not yet completed. Never errors on a missing
    /// tree.
    ///
    /// Added in v0.9. Unmarked in v0.10 (`engine_sysman_set_enabled` /
    /// `engine_sysman_status` appended after).
    pub engine_radix_snapshot:
        extern "C" fn() -> RResult<RRadixSnapshot, EngineError>,

    /// Toggle the per-request GPU frequency sampler at runtime
    /// (`enabled` = true ⇒ sampler reads sysman, false ⇒ sampler
    /// skips sysman entirely; see the SYSMAN_ENABLED AtomicBool in
    /// `engine_mem_sampler.rs`). Returns the resulting state plus an
    /// `initialised` flag that's `true` once the
    /// `SysmanContext::new` lazy init has succeeded for this process
    /// (init is one-way: there is no `zesShutdown` in the L0 spec,
    /// so re-disable does NOT tear down the sysman session — it only
    /// suppresses sampling).
    ///
    /// Surfaced API-side at `POST /v1/admin/sysman/{enable,disable}`.
    /// Returns an `EngineError` only if the engine is closed/poisoned;
    /// non-Windows builds return `enabled=false, initialised=false`
    /// rather than erroring (the sysman wrapper is Windows-only).
    ///
    /// Added in v0.10.
    pub engine_sysman_set_enabled:
        extern "C" fn(enabled: bool) -> RResult<RSysmanStatus, EngineError>,

    /// Read-only `RSysmanStatus` for `GET /v1/admin/sysman/status`.
    /// Same return-shape contract as `engine_sysman_set_enabled` but
    /// does not mutate the toggle.
    ///
    /// Added in v0.10.
    pub engine_sysman_status:
        extern "C" fn() -> RResult<RSysmanStatus, EngineError>,

    /// Read-only NVMe offload counters snapshot for `GET /v1/stats`
    /// (`offload_stats` field) + offload e2e assertions. Same dead-copy
    /// caveat as `engine_radix_snapshot` (the AtomicU64s live in the engine
    /// cdylib's `DiskBackingStore`; the api-side struct is a transport copy).
    /// Returns a zero-filled `ROffloadSnapshot::default()` when offload is
    /// disabled (`offload_store == None`) or before `engine_init`. Never
    /// errors on a missing store.
    ///
    /// Added in v0.13.
    pub engine_offload_snapshot:
        extern "C" fn() -> RResult<ROffloadSnapshot, EngineError>,

    /// On-demand GPU memory-bandwidth profiling pass via the engine's
    /// `laiath_kernels::zet` Level Zero Tools/Metrics (OA/MDAPI) wrapper.
    /// `window_ms` is the sampling window; the call BLOCKS for ~that long
    /// (the OA streamer is opened, sampled, and closed inline) so the api
    /// MUST invoke it off the request hot-path (`spawn_blocking`).
    ///
    /// Captures the GPU memory bandwidth that `zes`
    /// (`zesMemoryGetBandwidth`) cannot expose on the LNL iGPU. The OA
    /// unit is system-exclusive, so concurrent calls (or a co-running
    /// unitrace `--metric-sampling` / VTune) make this return
    /// `ok=false`. Never errors at the FFI layer (failures land in
    /// `RGpuBwProfile.error`); only a closed/poisoned engine yields
    /// `EngineError`. Non-Windows / non-sycl builds return `ok=false`.
    ///
    /// Surfaced API-side at `POST /v1/admin/gpu/bw-profile`.
    ///
    /// Added in v0.15. `last_prefix_field` relocated to
    /// `engine_set_tracing_dispatch` in v0.18, then to
    /// `engine_set_log_callback` in v0.19 (the former was removed).
    pub engine_gpu_bw_profile:
        extern "C" fn(window_ms: u32) -> RResult<RGpuBwProfile, EngineError>,

    /// Register a plain-data log-forwarding callback so `tracing::
    /// info!/warn!/error!/debug!/trace!` calls made *inside* the engine
    /// cdylib (and its statically-linked `laiath-engine-base`/
    /// `laiath-model`/`laiath-cache` deps) reach the host process's own
    /// already-working subscriber, instead of being silently dropped.
    ///
    /// ## Why this exists
    ///
    /// `laiath-engine` builds as a `cdylib`. `tracing-core`'s global
    /// dispatcher is a `static` inside `tracing-core` itself; because the
    /// cdylib and the api exe each statically link their own copy of
    /// `tracing-core`, the api exe's `tracing_subscriber::registry()
    /// .try_init()` (in `laiath-api::logging::init_logging`) only
    /// initializes the exe's copy. Every tracing event macro invoked from
    /// code compiled into the engine cdylib was silently discarded —
    /// confirmed empirically (radix-cache `tracing::info!` events in
    /// `state.rs` never appeared in logs; `eprintln!` in the same call
    /// sites did).
    ///
    /// ## Why not transplant the host's `Dispatch` (v0.18's approach)
    ///
    /// v0.18 shipped `engine_set_tracing_dispatch`, which handed the
    /// host's live `tracing::Dispatch` handle across the FFI and called
    /// `tracing::dispatcher::set_global_default` with it on the engine
    /// side. This was proven UNSOUND: the transplanted `dyn Subscriber`
    /// fat pointer's vtable resolves against the host exe's own
    /// statically-linked `tracing-subscriber` image, which the cdylib's
    /// independently-linked copy cannot correctly dispatch through —
    /// live-verified to not actually forward events. That verb is REMOVED
    /// in this version.
    ///
    /// ## This version's approach
    ///
    /// The cdylib installs a LOCAL `Subscriber`
    /// (`laiath_engine::log_bridge::ForwardingSubscriber`, defined and
    /// compiled entirely inside the cdylib — sound, unlike transplanting
    /// one from the host) that forwards each event through this
    /// plain-data callback. The callback signature carries only
    /// `#[repr(C)]`/`StableAbi` value types (`RLogLevel`, `RStr`,
    /// `RSlice<RLogField>`) — no vtables, no cross-binary layout hazard,
    /// so no version handshake is needed (unlike v0.18's
    /// `tracing_core_version_ptr` guard).
    ///
    /// ## Calling discipline
    ///
    /// Called once, on the main thread, between `RootModule::
    /// load_from_file` and `engine_init` — before any engine thread
    /// could have emitted a tracing event. `#[sabi(missing_field(option))]`
    /// so an older engine cdylib built before this field existed doesn't
    /// panic the api exe at load time (graceful skip: engine-side tracing
    /// stays silently dropped, same as before this fix).
    ///
    /// Added in v0.19 (replaces v0.18's `engine_set_tracing_dispatch`).
    #[sabi(missing_field(option))]
    pub engine_set_log_callback:
        extern "C" fn(cb: REngineLogCallback) -> RResult<(), EngineError>,

    /// On-demand structured dump of engine-internal state that is otherwise
    /// unreachable except via `LAIATH_GDN_TRACE=1` `eprintln!` to stderr
    /// (requires foreknowledge + a server restart, not written to a file,
    /// not correlated to any specific request). `level` selects the dump
    /// depth: `0` = summary (scalars/pool occupancy only), `1` = full (also
    /// walks the radix tree for the GDN ladder + pending-reservation table
    /// — slower, and can fault cold pages back into resident memory, same
    /// documented effect as `/v1/stats`'s tree walk).
    ///
    /// Never blocks the driver: acquires the coordinator lock via a bounded
    /// `try_lock` retry; on contention returns an `RDebugDump` whose
    /// `payload_json` is `{"contended": true, ...lock-free sections
    /// filled in}` rather than stalling live requests.
    ///
    /// Surfaced API-side at `GET /v1/admin/debug/dump?level=summary|full`
    /// and via the periodic `--debug-dump-file` JSONL dumper.
    ///
    /// Added in v0.20.0.
    pub engine_debug_dump: extern "C" fn(level: u32) -> RResult<RDebugDump, EngineError>,

    /// Cache-session control verbs (Wave C — see
    /// `docs/architecture/session-aware-cache-lifecycle.md` D14). Dispatches
    /// on the five [`RCacheControlVariant`] verbs (`OpenCacheSession`,
    /// `SetSessionPriority`, `PinSession`, `DemoteSession`,
    /// `ReleaseSession`) — see that enum's doc comments for the payload
    /// shape, and [`RCacheControlOutcome`] for the verb-specific JSON report
    /// convention (same rationale as `RDebugDump::payload_json`: JSON, not a
    /// typed struct, because per-verb outcome shapes are inherently variable
    /// and would otherwise force an ABI bump per field).
    ///
    /// Added in v0.22.0.
    pub engine_cache_control:
        extern "C" fn(req: RCacheControl) -> RResult<RCacheControlOutcome, EngineError>,

    /// Live scheduler queue-depth / running-request-count / KV block-pool
    /// occupancy snapshot (issue #1470, MS6 metrics-parity). See
    /// `RSchedulerSnapshot` docs for field semantics.
    ///
    /// Returns a zero-filled `RSchedulerSnapshot::default()` when
    /// `engine_init` has not yet completed. Never errors on an empty
    /// scheduler (an idle engine correctly reports all zeros).
    ///
    /// Added in v0.23.0.
    pub engine_scheduler_snapshot:
        extern "C" fn() -> RResult<RSchedulerSnapshot, EngineError>,

    /// Whether this engine build reads debug-only environment variables
    /// (the engine's `diagnostics` feature). The engine cdylib carries its own
    /// copy of `laiath-diag`, so the server cannot infer this from its own
    /// features.
    ///
    /// Added in v0.34.0.
    #[sabi(last_prefix_field)]
    pub engine_diagnostics_enabled: extern "C" fn() -> RResult<bool, EngineError>,
}

impl RootModule for EngineRootRef {
    declare_root_module_statics! {EngineRootRef}

    /// Library file-name stem. On Windows the file pattern becomes
    /// `laiath_engine_<id>.dll`; on Linux `liblaiath_engine_<id>.so`.
    /// This matches PRD §"Locked Decisions / D-2" engines.toml schema.
    const BASE_NAME: &'static str = "laiath_engine";

    /// Human-readable name used in abi_stable error messages.
    const NAME: &'static str = "EngineRoot";

    /// Explicit ABI version, decoupled from `CARGO_PKG_VERSION`. The
    /// abi_stable loader enforces `major == major && dll.minor >= api.minor`
    /// (D-6 / ADR-2 policy). Bumped here in lockstep with the ROutcome /
    /// EngineRoot surface; see `lib.rs` § "v0.2 fields" docstring on
    /// `ROutcome` for the change log.
    ///
    /// Bump rules (research-plan.md §2.2):
    /// - Adding a new prefix field after `last_prefix_field`, or a new
    ///   `NonExhaustive` enum variant: minor bump.
    /// - Reordering / removing any field: major bump.
    ///
    /// History:
    /// - 0.1.0 — α-2 / α-3 initial surface.
    /// - 0.2.0 — δ-3 commit 3.1: `ROutcome` gains `histograms`,
    ///   `feature_trace`, `cache_events` (ADR-4=A).
    /// - 0.3.0 — δ-3 commit 4.1: `EngineRoot` gains `engine_init`
    ///   (`last_prefix_field` moved here from `engine_close`); new
    ///   `REngineConfig` struct; new `ModelAlreadyInitialized` /
    ///   `EngineInitFailed` `EngineErrorKind` variants (ADR-1=A).
    /// - 0.3.1 — `ROutcome` gains `actual_prefill_tokens` (oMLX-style
    ///   accounting: `prompt_tokens - radix_reused_prefix`). Radix fast
    ///   path sets it to `suffix_len`; cold prefill sets it to
    ///   `prompt_tokens`. Read by the api to surface prefix-reuse
    ///   activity for M2 feature detection.
    /// - 0.4.0 — `EngineRoot` gains `engine_recent_tier2_evicts`
    ///   (`last_prefix_field` moved here from `engine_init`). Lets the
    ///   api `/v1/stats` handler pull the engine's bounded eviction ring
    ///   on demand, replacing the previously-defined-but-unused
    ///   `record_tiered_cache_recent_evicts` mirror path. Required for
    ///   WL-06 cache-lifecycle's `evict_event_count_min` gate.
    /// - 0.5.0 — `EngineRoot` gains `engine_vram_snapshot`
    ///   (`last_prefix_field` moved here from `engine_recent_tier2_evicts`);
    ///   new `RVramSnapshot` + `RVramTagEntry` structs. Lets the api
    ///   `/v1/metrics` handler pull the engine cdylib's
    ///   `laiath_kernels::vram_tracker` state — required because the
    ///   tracker's `static TRACKER` is duplicated across the two cdylibs
    ///   (DT-003) and the api-side copy is never written.
    /// - 0.6.0 — `RVramTagEntry` extended with 4 cumulative fields
    ///   (`cum_alloc_bytes`, `cum_free_bytes`, `alloc_events`,
    ///   `free_events`); `RVramSnapshot` extended with 4 host_pinned
    ///   cumulative fields. Enables true alloc/free rate decomposition
    ///   on the monitor side (task 05-25-vram-surface-expansion).
    /// - 0.7.0 — Major break: drop session-level USM↔SSD tier cache.
    ///   `REngineConfig` loses `kv_cache_dir` + `kv_tier2_mb`; `EngineRoot`
    ///   loses `engine_recent_tier2_evicts`; `EngineCloseStats` loses
    ///   `tier3_writeback_bytes`; `REvictRecord` removed entirely.
    ///   Radix prefix cache is the only KV-reuse mechanism. The session-
    ///   level cache duplicated USM data into a host-RAM LRU on UMA
    ///   hardware (no PCIe boundary to amortise) and short-circuited the
    ///   paged radix path for warm prompts. `m1_hit_tier` keeps its u8
    ///   wire shape but values 1..=3 are now reserved/unused; only `0`
    ///   (no hit) and `4` (radix hit) are emitted.
    /// - 0.7.1 — Additive: `RTokenEventVariant::ContentLogprob` variant +
    ///   `RTopLogprob` for streaming logprobs / top_logprobs (#512). No
    ///   layout change to existing variants; older API exes drop logprobs
    ///   via the non-exhaustive default.
    /// - 0.7.2 — Additive: `bytes: RVec<u8>` field on
    ///   `RTokenEventVariant::ContentLogprob` for OpenAI-faithful per-token
    ///   logprobs across multi-token (byte-fallback) glyphs (#532 Item A).
    ///   Field add only; no new variant.
    /// - 0.8.0 — `EngineRoot` gains `engine_tq_metrics_snapshot`
    ///   (`last_prefix_field` moved here from `engine_vram_snapshot`);
    ///   new `RTqMetricsSnapshot` struct. Lets the api `/v1/metrics`
    ///   handler pull TurboQuant kernel counters from the engine cdylib
    ///   (same cross-cdylib static duplication issue as VRAM tracking).
    /// - 0.10.0 — `RFeatureTrace` appended four GPU frequency
    ///   telemetry fields (`peak_gpu_freq_mhz`, `min_gpu_freq_mhz`,
    ///   `gpu_freq_throttle_mask`, `gpu_freq_buckets: [u32; 7]`)
    ///   sourced from the new `laiath_kernels::sysman` Level Zero
    ///   Sysman wrapper (Windows-only platform gate). Default OFF;
    ///   runtime opt-in via `LAIATH_SYSMAN=1` env var or `POST
    ///   /v1/admin/sysman/enable`. `EngineRoot` gains
    ///   `engine_sysman_set_enabled` / `engine_sysman_status`
    ///   (last_prefix_field on `engine_sysman_status`); new
    ///   `RSysmanStatus` struct. No removed fields.
    /// - 0.9.0 — `EngineRoot` gains `engine_radix_snapshot`
    ///   (`last_prefix_field` moved here from `engine_tq_metrics_snapshot`);
    ///   new `RRadixSnapshot` struct. Lets the api `/v1/stats` handler
    ///   pull the engine cdylib's `laiath-cache::RadixTree` metrics
    ///   (issue #520 radix-metrics-expose) — required because the radix
    ///   counters live in the engine-side static instance that the api
    ///   never writes (DT-003).
    /// - 0.13.0 — `EngineRoot` gains `engine_offload_snapshot`
    ///   (`last_prefix_field` moved here from `engine_sysman_status`); new
    ///   `ROffloadSnapshot` struct. Same DT-003 rationale: the NVMe offload
    ///   counters live in the engine-side `DiskBackingStore`; the api pulls
    ///   them for `/v1/stats.offload_stats` + the offload e2e harness.
    /// - 0.14.0 — `RFeatureTrace` appended six sysman MEMORY telemetry
    ///   fields (`mem_sys_used_mb`, `mem_sys_total_mb`, `mem_bw_read_delta`,
    ///   `mem_bw_write_delta`, `mem_bw_max_bytes_per_s`, `mem_bw_elapsed_us`)
    ///   sourced from the new `laiath_kernels::sysman::memory_state` wrapper
    ///   (`zesMemoryGetState` / `zesMemoryGetBandwidth`; Windows-only, same
    ///   `LAIATH_SYSMAN` runtime gate as the v0.10 frequency fields).
    ///   `RPollOutcomeVariant` NonExhaustive storage bumped 40 → 48 usize.
    ///   No vtable change; no removed fields.
    /// - 0.15.0 — `EngineRoot` gains `engine_gpu_bw_profile`
    ///   (`last_prefix_field` moved here from `engine_offload_snapshot`); new
    ///   `RGpuBwProfile` struct. On-demand GPU memory-bandwidth profiling via
    ///   the new `laiath_kernels::zet` Level Zero Tools/Metrics (OA/MDAPI)
    ///   wrapper — reads the bandwidth `zes` cannot on LNL iGPU. Surfaced
    ///   API-side at `POST /v1/admin/gpu/bw-profile`. Additive verb.
    /// - 0.18.0 — `EngineRoot` gains `engine_set_tracing_dispatch`
    ///   (`last_prefix_field` moved here from `engine_gpu_bw_profile`).
    ///   Lets the api exe hand its `tracing::Dispatch` across the FFI so
    ///   `tracing::*!` events emitted inside the engine cdylib route to
    ///   the same subscriber instead of being silently dropped (both
    ///   binaries otherwise have their own uninitialized `tracing-core`
    ///   global dispatcher). Additive vtable verb, `Option`-accessor
    ///   (`#[sabi(missing_field(option))]`) so an older engine cdylib
    ///   built before this field existed doesn't panic the api exe.
    /// - 0.19.0 — MAJOR: `engine_set_tracing_dispatch` REMOVED (proven
    ///   unsound live — the transplanted `Dispatch`'s vtable resolved
    ///   against the wrong `tracing-subscriber` image) and replaced with
    ///   `engine_set_log_callback` (`last_prefix_field` moved here). The
    ///   engine cdylib now installs a LOCAL `Subscriber`
    ///   (`ForwardingSubscriber`) that forwards events as plain
    ///   `#[repr(C)]` data (`RLogLevel`/`RLogField`/`RSlice`) through this
    ///   callback to the host, which re-emits into its own subscriber.
    ///   This IS a field-removal (major-shape) break, but per this
    ///   crate's own documented convention (e.g. v0.13.0 / v0.17.0 above),
    ///   api.exe + engine.dll are always rebuilt in lockstep from one
    ///   `cargo build`, so no cross-version load of mismatched binaries
    ///   ever occurs — removing+replacing in the same lockstep build is
    ///   acceptable and does not require a deprecation window.
    /// - 0.20.0 — `EngineRoot` gains `engine_debug_dump` (`last_prefix_field`
    ///   moved here from `engine_set_log_callback`); new `RDebugDump` struct.
    ///   On-demand structured dump (radix tree shape, GDN snapshot ladder,
    ///   KV pool occupancy, scheduler state) that was previously stranded
    ///   behind `LAIATH_GDN_TRACE=1` `eprintln!` to stderr. `payload_json` is
    ///   a JSON string (not a typed struct) so future dump fields don't force
    ///   an ABI bump — see `lib.rs`'s `RDebugDump` doc comment. Surfaced
    ///   API-side at `GET /v1/admin/debug/dump?level=summary|full` and via a
    ///   periodic `--debug-dump-file` JSONL dumper. Additive vtable verb; no
    ///   removed/changed fields.
    /// - 0.21.0 — `RFeatureTrace` gains `decode_bytes_per_token` (ADR-007
    ///   §2.6): bytes the decode path must move to emit one token, used to
    ///   compute `decode_bw_util_pct` against the measured bandwidth
    ///   roofline. `0` = not computed (KV is not bf16). Additive struct
    ///   field placed before the zero-sized `reserved` marker; no
    ///   removed/changed fields.
    /// - 0.22.0 — `EngineRoot` gains `engine_cache_control` (`last_prefix_field`
    ///   moved here from `engine_debug_dump`); new `RCacheControl`
    ///   (`NonExhaustive`-wrapped `RCacheControlVariant`) + `RCacheControlOutcome`
    ///   types. Surfaces the D14 Wave C session-aware cache-lifecycle verbs
    ///   (`open_cache_session` / `set_session_priority` / `pin_session` /
    ///   `demote_session` / `release_session`) across the FFI boundary — see
    ///   `docs/architecture/session-aware-cache-lifecycle.md`. `payload_json`
    ///   on the outcome struct is a verb-specific JSON report, same rationale
    ///   as `RDebugDump::payload_json` (v0.20.0). Additive vtable verb; no
    ///   removed/changed fields.
    /// - **v0.25.0**: `RFeatureTrace` appends `m2_radix_kv_matched_tokens: u32`
    ///   and `m1_state_tier: u8` (see `ENGINE_ABI_VERSION` in lib.rs).
    ///   Append-only; no vtable change.
    /// - **v0.26.0**: `RFeatureTrace` appends `m1_gdn_snapshot_policy: u8`
    ///   and `m1_gdn_snapshot_policy_src: u8`. Append-only; no vtable change.
    /// - **v0.27.0**: `RFeatureTrace` drops `m4_triattention: u8` (TriAttention
    ///   feature removed). Breaking layout change; no vtable change.
    /// - **v0.28.0**: `RFeatureTrace` appends the hint tier codes and pin
    ///   counters; `RCacheControlVariant::PlanHint` appended. No vtable change.
    /// - **v0.29.0**: `RFeatureTrace` appends `tokenize_us`,
    ///   `tokenize_reused_tokens`, `prompt_ids_hash`. No vtable change.
    /// - **v0.30.0**: `REngineConfig` appends `dspine_draft_path`. No vtable change.
    /// - **v0.31.0**: `REngineConfig` appends `dspine_width`. No vtable change.
    /// - **v0.32.0**: `RFeatureTrace` appends `prefill_forwards: u32` and
    ///   `prefill_group_fwd_id: u64`. Append-only; no vtable change.
    /// - **v0.33.0**: `RRoleVariant` appends `Developer`. No vtable change.
    /// - **v0.34.0**: `EngineRoot` appends `engine_diagnostics_enabled` (the
    ///   engine's `diagnostics` feature); vtable append, API exe and engine DLL
    ///   rebuilt together.
    /// - **v0.35.0**: RMessage appends reasoning_content (prior-turn reasoning the client sent, verbatim).
    /// - **v0.36.0**: `RContentPartVariant` appends `VideoFrames`. No layout or vtable change.
    /// - **v0.37.0**: `REngineRequest` appends `priority`, `REngineConfig` appends
    ///   `priority_scheduling`, `RSchedulerSnapshot` appends preemption/priority metrics.
    ///   Layout change: API exe and engine DLL must be rebuilt together.
    /// - **v0.38.0**: `RFeatureTrace` appends `route` and `route_reason` (speculation route of a qwen4moe request);
    ///   `RPollOutcomeVariant` storage 64 -> 72 words. Layout change: rebuild API exe and engine DLL together.
    // NOTE: abi_stable `load_from_file` checks this version at load (see
    // laiath-api/src/engine_loader.rs). It is derived from `ENGINE_ABI_VERSION`
    // (lib.rs) so the two cannot differ.
    const VERSION_STRINGS: VersionStrings = VersionStrings::new(crate::ENGINE_ABI_VERSION);
}

/// Run `f` and convert any panic into an `EngineError` with kind
/// `EngineInternal`. This is the canonical wrapper that every engine
/// implementation MUST place at the top of every `extern "C"` export
/// body (research-plan §8 row 1, ADR-2).
///
/// Calling an FFI export *without* this wrapper is forbidden — a panic
/// that unwinds across `extern "C"` is undefined behaviour, and we
/// have no other way to signal "engine internal bug" to the API exe.
///
/// We use `AssertUnwindSafe` because the only state captured by `f` is
/// FFI-owned (engine-side) and any partially-mutated state is the
/// engine's responsibility to keep self-consistent across panics —
/// the same contract as any other Rust library that exposes
/// panic-as-error.
///
/// Note: this is *not* `extern_fn_panic_handling!` — that macro
/// **aborts** the process on panic. Per the brief, the engine must be
/// able to report an internal error and let the API recover, so we
/// catch instead.
pub fn catch_engine_panic<R, F>(f: F) -> RResult<R, EngineError>
where
    F: FnOnce() -> R,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(value) => RResult::ROk(value),
        Err(payload) => {
            // Recover the panic message if it was a `&str` or `String`;
            // otherwise stringify the `TypeId`-shaped placeholder.
            let msg: String = if let Some(s) = payload.downcast_ref::<&'static str>() {
                (*s).to_owned()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "engine panicked with non-string payload".to_owned()
            };
            RResult::RErr(EngineError {
                // Per α-2: `EngineError.kind` is an enum with at least
                // a variant signalling "engine bug / internal panic".
                // We use `EngineErrorKind::EngineInternal` per the task
                // brief; if α-2 named it differently this single line
                // is the only required edit.
                kind: crate::EngineErrorKindVariant::EngineInternal_NE(),
                message: RString::from(msg),
                source: ROption::RNone,
            })
        }
    }
}
