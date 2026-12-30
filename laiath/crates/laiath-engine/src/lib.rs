// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! LAIATH inference engine cdylib.
//!
//! Routes the worker thread through `laiath_engine_base::model::forward::int4::*`.
//! The plumbing (handle registry, cancel discipline, deadline-aware poll,
//! close + join) follows the standard engine cdylib patterns.
//!
//! ## Boundary discipline
//!
//! Links `laiath-engine-abi` (rlib, shared with api exe) and statically
//! links `laiath-engine-base` (rlib, NOT shared). MUST NOT link
//! `laiath-api`. `docs/architecture/authoritative-architecture.md` §3.10.

#![allow(improper_ctypes_definitions)]

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use abi_stable::{
    export_root_module,
    prefix_type::PrefixTypeTrait,
    sabi_extern_fn,
    std_types::{ROption, RResult, RString},
};

use laiath_engine_abi::{
    catch_engine_panic, EngineCloseStats, EngineError, EngineErrorKindVariant, EngineRoot,
    EngineRootRef, RCacheControl, RCacheControlOutcome, RDebugDump, REngineConfig, REngineHandle,
    REngineLogCallback, REngineRequest, RGpuBwProfile, ROffloadSnapshot, RPollOutcome,
    RRadixSnapshot, RSchedulerSnapshot, RSysmanStatus, RTqMetricsSnapshot, RVramSnapshot,
};
// `RVramTagEntry` is consumed only by the sycl-gated body of
// `engine_vram_snapshot`; keep its import behind the same cfg.
#[cfg(feature = "sycl")]
use laiath_engine_abi::RVramTagEntry;

#[export_root_module]
pub fn instantiate_root_module() -> EngineRootRef {
    EngineRoot {
        engine_id,
        engine_open,
        engine_poll_event,
        engine_cancel,
        engine_close,
        engine_init,
        engine_vram_snapshot,
        engine_tq_metrics_snapshot,
        engine_radix_snapshot,
        engine_sysman_set_enabled,
        engine_sysman_status,
        engine_offload_snapshot,
        engine_gpu_bw_profile,
        engine_set_log_callback,
        engine_debug_dump,
        engine_cache_control,
        engine_scheduler_snapshot,
        engine_diagnostics_enabled,
    }
    .leak_into_prefix()
}

/// Process-wall-clock reference point for `engine_debug_dump`'s
/// `meta.uptime_s`. Set once, from the first `engine_init` call — cheap
/// (a single `OnceLock::get_or_init`) and avoids threading a start-time
/// field through `EngineState`.
static ENGINE_START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// `req_id` of the most recently finalized request (`state::driver::
/// finalize`), for `engine_debug_dump`'s `meta.last_completed_request_id`.
/// `u64::MAX` is the "none yet" sentinel (no request has finalized since
/// process start). Cheap (a single atomic store per finalize); avoids
/// threading a field through the driver's local `slots` map, which is not
/// reachable from `EngineState` (see plan.md's "known gap" on the live
/// session->slot map).
static LAST_COMPLETED_REQ_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);

/// Called from `state::driver::finalize` once a request has actually been
/// removed from the driver's `slots` map (i.e. it genuinely finalized,
/// on any of the success/cancel/error paths).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn record_completed_req_id(req_id: u64) {
    LAST_COMPLETED_REQ_ID.store(req_id, std::sync::atomic::Ordering::Relaxed);
}

fn last_completed_req_id() -> Option<u64> {
    let v = LAST_COMPLETED_REQ_ID.load(std::sync::atomic::Ordering::Relaxed);
    if v == u64::MAX { None } else { Some(v) }
}

#[sabi_extern_fn]
fn engine_id() -> RString {
    RString::from("laiath")
}

// Cache-session registry (Wave C / C1). Engine-internal: no ABI surface
// yet, and a handle space distinct from `handle.rs`'s `REngineHandle`.
mod cache_session;
// plan_id -> placement-hint registry (pure bookkeeping).
mod plan_hints;

// Cache-session verbs (Wave C / C3). The deliberate seam between
// `cache_session`'s D9-clean registry and `laiath-cache`'s `RadixTree`
// primitives — see `docs/architecture/session-aware-cache-lifecycle.md`.
mod cache_session_verbs;
mod dropkv_gate;
#[cfg(test)]
mod eos_stop_scan;

// δ-1 mirrors γ-2's structural surface but with a dedicated handle
// registry namespaced to this cdylib. Each cdylib has its own
// process-global handle space; api side never confuses them because
// it always calls back through the same EngineRootRef it loaded.
// `pub` so integration tests under `tests/mem_sampler_smoke.rs` can
// import it. Outside of tests, the module is engine-internal; the
// stable surface is the ABI v0.4 `RFeatureTrace.mem_peak_*` fields.
pub mod engine_mem_sampler;
mod exit_quiesce;
mod handle;
pub mod log_bridge;
mod prefill_group;
mod prompt_hint;
mod state;
mod think_detect;
mod qwen4moe_encode;
mod tokenize_reuse;

use handle::registry;
#[cfg(feature = "sycl")]
use handle::Session;

/// Open a generation request.
///
/// Production path: `engine_init` must have been called first so that
/// `state::engine_state()` is `Some`. The driver thread
/// (`state::driver::driver()`) is responsible for real generation
/// routed through `forward::int4::*`. `engine_open` allocates a
/// request id, builds a per-handle event channel, registers the handle
/// in the global `Registry`, and submits a `Command::Open` to the
/// driver. No per-handle worker thread is spawned.
#[sabi_extern_fn]
fn engine_open(req: REngineRequest) -> RResult<REngineHandle, EngineError> {
    flatten(catch_engine_panic(|| -> Result<REngineHandle, EngineError> {
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel::<RPollOutcome>();

        // C4.3 production path: register with driver, no per-handle worker.
        #[cfg(feature = "sycl")]
        {
            use state::driver;
            if state::engine_state().is_none() {
                return Err(EngineError {
                    kind: EngineErrorKindVariant::EngineInternal_NE(),
                    message: RString::from("engine_init must be called before engine_open"),
                    source: ROption::RNone,
                });
            }
            let req_id = driver::alloc_req_id();
            // Declare the request's hint before it is queued: an amend that
            // reaches the API after this point overwrites it, and
            // `handle_open` applies whichever came last.
            let pending = state::parse_hint_extras(&req.extras).map(|h| {
                let t = plan_hints::pending_write(&h);
                (h.plan_id, t)
            });
            let cmd = driver::Command {
                req_id,
                request: req,
                cancel: cancel_flag.clone(),
                events: tx,
            };
            driver::submit(cmd).map_err(|()| {
                if let Some((plan_id, token)) = &pending {
                    plan_hints::pending_undo(plan_id, *token);
                }
                EngineError {
                    kind: EngineErrorKindVariant::EngineInternal_NE(),
                    message: RString::from("driver thread closed".to_string()),
                    source: ROption::RNone,
                }
            })?;

            let session = Session {
                cancel_flag,
                events: std::sync::Arc::new(std::sync::Mutex::new(rx)),
                stats: EngineCloseStats {
                    flushed_sessions: 0,
                },
                worker: None,
                req_id,
            };
            return Ok(registry().insert(session));
        }

        #[cfg(not(feature = "sycl"))]
        {
            let _ = (req, cancel_flag, tx, rx);
            Err(EngineError {
                kind: EngineErrorKindVariant::EngineInternal_NE(),
                message: RString::from("engine requires sycl feature"),
                source: ROption::RNone,
            })
        }
    }))
}

#[sabi_extern_fn]
fn engine_poll_event(
    handle: REngineHandle,
    deadline_ms: u32,
) -> RResult<RPollOutcome, EngineError> {
    flatten(catch_engine_panic(|| registry().poll(handle, deadline_ms)))
}

#[sabi_extern_fn]
fn engine_cancel(handle: REngineHandle) -> RResult<(), EngineError> {
    flatten(catch_engine_panic(|| registry().cancel(handle)))
}

#[sabi_extern_fn]
fn engine_close(handle: REngineHandle) -> RResult<EngineCloseStats, EngineError> {
    flatten(catch_engine_panic(|| -> Result<EngineCloseStats, EngineError> {
        let mut session = registry().take(handle)?;
        // A request closed before its terminal poll leaves no route record behind.
        let _ = handle::take_route(session.req_id);
        session
            .cancel_flag
            .store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(j) = session.worker.take() {
            let _ = j.join();
        }
        // dGPU expert table: one cumulative `[moe_tiers] table stats` line per finished request.
        #[cfg(feature = "sycl")]
        if let Some(s) = state::engine_state() {
            s.weights.log_table_stats_if_active();
        }
        Ok(session.stats)
    }))
}

/// Initialize the cdylib's process-global engine state. Uses the
/// `EngineState` definition from engine-base. The worker routes through
/// `laiath_engine_base::model::forward::int4::*`. See ADR-1=A v0.3
/// (δ-3 commit 4.1).
#[sabi_extern_fn]
fn engine_init(config: REngineConfig) -> RResult<(), EngineError> {
    ENGINE_START.get_or_init(std::time::Instant::now);
    flatten(catch_engine_panic(|| state::init(config)))
}

/// Snapshot the engine-side `laiath_kernels::vram_tracker` state. The
/// api side calls this verb to fill `/v1/metrics` per-tag VRAM gauges
/// because the tracker's `static TRACKER` lives in each cdylib's own
/// memory image (DT-003) and the api-side copy is never written.
///
/// Returns a zero-filled snapshot under `#[cfg(not(feature = "sycl"))]`
/// (no kernels = nothing to report). The sycl path is the only one that
/// records into the tracker, so any non-sycl build is intentionally
/// inert here.
///
/// Added in ABI v0.5.
#[sabi_extern_fn]
fn engine_vram_snapshot() -> RResult<RVramSnapshot, EngineError> {
    flatten(catch_engine_panic(|| -> Result<RVramSnapshot, EngineError> {
        #[cfg(feature = "sycl")]
        {
            use laiath_kernels::vram_tracker;
            let per_tag_basic = vram_tracker::snapshot_by_tag();
            let tag_cum_bytes = vram_tracker::cumulative_byte_totals_by_tag();
            let tag_events = vram_tracker::event_counts_by_tag();
            let mut entries = [RVramTagEntry::default(); 7];
            for i in 0..laiath_kernels::vram_tracker::TAG_COUNT {
                let (tag, current, peak, live) = per_tag_basic[i];
                let (_, cum_a, cum_f) = tag_cum_bytes[i];
                let (_, alloc_n, free_n) = tag_events[i];
                entries[i] = RVramTagEntry {
                    tag_index: tag as u8,
                    _pad: [0; 7],
                    current_bytes: current as u64,
                    peak_bytes: peak as u64,
                    live_allocs: live,
                    cum_alloc_bytes: cum_a as u64,
                    cum_free_bytes: cum_f as u64,
                    alloc_events: alloc_n as u64,
                    free_events: free_n as u64,
                };
            }
            let (total_current, total_peak) = vram_tracker::snapshot();
            let (host_cur, host_peak, host_live) = vram_tracker::host_pinned_snapshot();
            let (host_cum_alloc, host_cum_free, host_alloc_n, host_free_n) =
                vram_tracker::host_pinned_cumulative();
            Ok(RVramSnapshot {
                per_tag: entries,
                total_current_bytes: total_current as u64,
                total_peak_bytes: total_peak as u64,
                host_pinned_current_bytes: host_cur as u64,
                host_pinned_peak_bytes: host_peak as u64,
                host_pinned_live_allocs: host_live,
                host_pinned_cum_alloc_bytes: host_cum_alloc as u64,
                host_pinned_cum_free_bytes: host_cum_free as u64,
                host_pinned_alloc_events: host_alloc_n as u64,
                host_pinned_free_events: host_free_n as u64,
                _reserved: [0; 4],
            })
        }
        #[cfg(not(feature = "sycl"))]
        {
            Ok(RVramSnapshot::default())
        }
    }))
}

/// Snapshot the engine-side TurboQuant kernel counters. The api side
/// calls this verb to fill `/v1/metrics` `laiath_tq_*` counters because
/// `laiath-kernels` statics are duplicated across cdylibs (DT-003)
/// and the api-side copy is never incremented.
///
/// Returns a zero-filled snapshot under `#[cfg(not(feature = "sycl"))]`
/// (no kernels = nothing to report).
///
/// Added in ABI v0.8.
#[sabi_extern_fn]
fn engine_tq_metrics_snapshot() -> RResult<RTqMetricsSnapshot, EngineError> {
    flatten(catch_engine_panic(|| -> Result<RTqMetricsSnapshot, EngineError> {
        #[cfg(feature = "sycl")]
        {
            let (compress_calls, decompress_calls, compress_tokens, decompress_tokens, compress_ns, decompress_ns) =
                laiath_kernels::turboquant::tq_metrics_snapshot();
            Ok(RTqMetricsSnapshot {
                compress_calls,
                decompress_calls,
                compress_tokens,
                decompress_tokens,
                compress_ns,
                decompress_ns,
            })
        }
        #[cfg(not(feature = "sycl"))]
        {
            Ok(RTqMetricsSnapshot::default())
        }
    }))
}

/// Snapshot the engine-side `laiath-cache::RadixTree` metrics (issue
/// #520). The api side calls this verb to fill the `/v1/stats`
/// `radix_cache` block because the radix counters live in this cdylib's
/// own statically-linked `laiath-cache` instance (DT-003); the
/// api-side instance is never written.
///
/// Returns `RRadixSnapshot::default()` (all-zero) when the radix backend
/// is Flat / radix-off (no tree to snapshot) or when `engine_init` has
/// not yet completed. Never `unwrap`s — a missing tree is a normal,
/// non-error condition.
///
/// NOT sycl-gated at the verb level: the radix tree is a host-side data
/// structure independent of the GPU kernels, so the snapshot is available
/// in any build. Under `#[cfg(not(feature = "sycl"))]` there is no
/// `EngineState`, so the default snapshot is returned.
///
/// Added in ABI v0.9.
#[sabi_extern_fn]
fn engine_radix_snapshot() -> RResult<RRadixSnapshot, EngineError> {
    flatten(catch_engine_panic(|| -> Result<RRadixSnapshot, EngineError> {
        #[cfg(feature = "sycl")]
        {
            let Some(state) = state::engine_state() else {
                // engine_init not yet completed.
                return Ok(RRadixSnapshot::default());
            };
            let coord = state.coord.lock().map_err(|_| {
                error_internal("coord mutex poisoned in engine_radix_snapshot")
            })?;
            let Some(rt) = coord.radix_tree() else {
                // Flat backend / radix-off — no tree to snapshot.
                return Ok(RRadixSnapshot::default());
            };
            let m = rt.metrics();
            Ok(RRadixSnapshot {
                prefix_match_hits: m.prefix_match_hits,
                prefix_match_partial: m.prefix_match_partial,
                prefix_match_misses: m.prefix_match_misses,
                kv_memory_saved_bytes: m.kv_memory_saved,
                evictions: m.evictions,
                lock_ref_violations: m.lock_ref_violations,
                total_bytes: m.used_bytes as u64,
                kv_bytes: m.kv_bytes as u64,
                gdn_bytes: m.gdn_bytes as u64,
                tree_nodes: m.tree_nodes,
                active_references: m.active_references,
                pinned_nodes: m.pinned_nodes,
                _reserved: [0; 4],
            })
        }
        #[cfg(not(feature = "sycl"))]
        {
            Ok(RRadixSnapshot::default())
        }
    }))
}

/// Report whether this engine build reads debug-only environment variables
/// (its own copy of `laiath-diag` carries the `diagnostics` feature).
///
/// Added in ABI v0.34.
#[sabi_extern_fn]
fn engine_diagnostics_enabled() -> RResult<bool, EngineError> {
    flatten(catch_engine_panic(|| Ok(laiath_diag::ENABLED)))
}

/// Snapshot live scheduler queue-depth / running-request-count and KV
/// block-pool occupancy (issue #1470, MS6 metrics-parity). The api side
/// calls this verb because the scheduler and block pool live in this
/// cdylib's own statically-linked `laiath-runtime`/`laiath-cache` instances
/// (DT-003) — same cross-cdylib
/// motivation as `engine_radix_snapshot`.
///
/// Returns `RSchedulerSnapshot::default()` (all-zero) when `engine_init`
/// has not yet completed. Never errors on an idle/empty scheduler.
///
/// NOT sycl-gated at the verb level for the same reason as
/// `engine_radix_snapshot`: the scheduler and block pool are host-side data
/// structures independent of GPU kernels. Under `#[cfg(not(feature =
/// "sycl"))]` there is no `EngineState`, so the default snapshot is returned.
///
/// Added in ABI v0.23.
#[sabi_extern_fn]
fn engine_scheduler_snapshot() -> RResult<RSchedulerSnapshot, EngineError> {
    flatten(catch_engine_panic(|| -> Result<RSchedulerSnapshot, EngineError> {
        #[cfg(feature = "sycl")]
        {
            let Some(state) = state::engine_state() else {
                return Ok(RSchedulerSnapshot::default());
            };

            let (
                queue_depth,
                running_requests,
                queue_wait_bucket_counts,
                queue_wait_sum_ms,
                queue_wait_count,
                prio,
            ) = {
                let s = state
                    .scheduler
                    .lock()
                    .map_err(|_| error_internal("scheduler mutex poisoned in engine_scheduler_snapshot"))?;
                let queue_depth = s.queue_len() as u64;
                let running_requests = (s.active_count() - s.queue_len()) as u64;
                let mut bucket_counts = [0u64; laiath_engine_abi::SCHEDULER_QUEUE_WAIT_BUCKETS];
                for (dst, src) in bucket_counts.iter_mut().zip(s.metrics().queue_wait_bucket_counts()) {
                    *dst = src;
                }
                (
                    queue_depth,
                    running_requests,
                    bucket_counts,
                    s.metrics().queue_wait_sum_ms(),
                    s.metrics().queue_wait_count(),
                    {
                        let m = s.metrics();
                        (
                            m.preemptions_slot_total(),
                            m.preemptions_kv_total(),
                            m.request_preemptions_bucket_counts(),
                            m.resume_replayed_tokens_total(),
                            m.resume_tier_counts(),
                            m.snapshot_capture_refused_total(),
                            m.queue_wait_sum_ms_by_level(),
                            m.queue_wait_count_by_level(),
                            m.queue_wait_bucket_counts_by_level(),
                            m.request_preemptions_sum(),
                        )
                    },
                )
            };
            let (
                preemptions_slot_total,
                preemptions_kv_total,
                request_preemptions_bucket_counts,
                resume_replayed_tokens_total,
                resume_tier_counts,
                snapshot_capture_refused_total,
                queue_wait_by_priority_sum_ms,
                queue_wait_by_priority_count,
                queue_wait_by_level_buckets,
                request_preemptions_sum,
            ) = prio;
            let mut queue_wait_by_priority_bucket_counts =
                [[0u64; laiath_engine_abi::SCHEDULER_QUEUE_WAIT_BUCKETS]; 3];
            for (dst_level, src_level) in queue_wait_by_priority_bucket_counts
                .iter_mut()
                .zip(queue_wait_by_level_buckets.iter())
            {
                for (dst, src) in dst_level.iter_mut().zip(src_level.iter()) {
                    *dst = *src;
                }
            }

            let (kv_used_blocks, kv_total_blocks) = {
                let coord = state
                    .coord
                    .lock()
                    .map_err(|_| error_internal("coord mutex poisoned in engine_scheduler_snapshot"))?;
                let total = coord.pool().total_blocks() as u64;
                let free = coord.pool().free_count() as u64;
                (total.saturating_sub(free), total)
            };

            Ok(RSchedulerSnapshot {
                queue_depth,
                running_requests,
                kv_used_blocks,
                kv_total_blocks,
                queue_wait_bucket_counts,
                queue_wait_sum_ms,
                queue_wait_count,
                preemptions_slot_total,
                preemptions_kv_total,
                request_preemptions_bucket_counts,
                resume_replayed_tokens_total,
                resume_tier_counts,
                snapshot_capture_refused_total,
                queue_wait_by_priority_bucket_counts,
                queue_wait_by_priority_sum_ms,
                queue_wait_by_priority_count,
                request_preemptions_sum,
                _reserved: [0; 4],
            })
        }
        #[cfg(not(feature = "sycl"))]
        {
            Ok(RSchedulerSnapshot::default())
        }
    }))
}

/// NVMe offload counters snapshot. Returns `ROffloadSnapshot::default()`
/// (all-zero) when offload is disabled (`offload_store == None`) or before
/// `engine_init`. `DiskBackingStore` is internally synchronized, so no extra
/// lock is taken here (unlike `engine_radix_snapshot`'s coord lock).
#[sabi_extern_fn]
fn engine_offload_snapshot() -> RResult<ROffloadSnapshot, EngineError> {
    flatten(catch_engine_panic(|| -> Result<ROffloadSnapshot, EngineError> {
        #[cfg(feature = "sycl")]
        {
            let Some(state) = state::engine_state() else {
                return Ok(ROffloadSnapshot::default());
            };
            let Some(store) = state.offload_store.as_ref() else {
                // Offload disabled (LAIATH_NVME_OFFLOAD_DIR unset).
                return Ok(ROffloadSnapshot::default());
            };
            let s = store.stats();
            Ok(ROffloadSnapshot {
                spills: s.spills,
                spill_writes_ok: s.spill_writes_ok,
                restores_ok: s.restores_ok,
                restore_misses: s.restore_misses,
                unlinks: s.unlinks,
                live_on_disk: s.live_on_disk as u64,
                budget_evictions: s.budget_evictions,
                bytes_on_disk: s.bytes_on_disk,
                _reserved: [0; 4],
            })
        }
        #[cfg(not(feature = "sycl"))]
        {
            Ok(ROffloadSnapshot::default())
        }
    }))
}

/// JSON payload schema version for `engine_debug_dump`'s `payload_json`
/// (independent of `ENGINE_ABI_VERSION`). Bump when the JSON shape changes
/// in a way a consumer needs to detect.
const DEBUG_DUMP_SCHEMA_VERSION: u32 = 1;

/// JSON payload schema version for `engine_cache_control`'s
/// `RCacheControlOutcome::payload_json` (independent of `ENGINE_ABI_VERSION`).
/// Bump when a verb's outcome JSON shape changes in a way a consumer needs
/// to detect. `pub(crate)` so `cache_session_verbs::cache_control_dispatch`
/// (which builds every outcome) can read it.
pub(crate) const CACHE_CONTROL_SCHEMA_VERSION: u32 = 1;

/// Bounded `try_lock` retry count/backoff for `engine_debug_dump`'s
/// coordinator-lock acquisition. `gdn_node_dump`/`eviction_debug_stats` walk
/// the radix tree under `coord.lock()` (plus per-node `RwLock::read()`), and
/// the driver holds `coord` across prefill chunks — a *blocking* dump call
/// here would stall live requests. On repeated contention we give up and
/// return a `{"contended": true, ...}` payload with only the lock-free
/// sections filled in, rather than blocking the driver (prd.md §6).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
const DEBUG_DUMP_LOCK_RETRIES: u32 = 5;
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
const DEBUG_DUMP_LOCK_BACKOFF_MS: u64 = 2;

/// On-demand structured dump of engine-internal state (radix tree shape,
/// GDN snapshot ladder, KV pool occupancy, scheduler state) — the surface
/// that was previously stranded behind `LAIATH_GDN_TRACE=1` `eprintln!` to
/// stderr (state.rs:13361, gdn_state_pool.rs:497). `level == 0` ("summary")
/// returns scalars/pool-occupancy only; `level >= 1` ("full") also includes
/// the GDN ladder (`RadixTree::gdn_node_dump`) and the pending-reservation
/// table (`RadixTree::pending_snapshot`), which requires walking the whole
/// tree — slower, and can fault cold pages back into resident memory (the
/// same documented effect as `/v1/stats`'s tree walk).
///
/// Returns a well-formed `{"meta": {..., "engine_ready": false}}` payload
/// before `engine_init` has completed — never errors on "no engine state
/// yet" (mirrors `engine_radix_snapshot`'s convention).
///
/// Added in ABI v0.20.
#[sabi_extern_fn]
fn engine_debug_dump(level: u32) -> RResult<RDebugDump, EngineError> {
    flatten(catch_engine_panic(|| -> Result<RDebugDump, EngineError> {
        #[cfg_attr(not(feature = "sycl"), allow(unused_variables))]
        let full = level >= 1;
        let uptime_s = ENGINE_START
            .get()
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        // `null` (via `Option<u64>`) until the first request finalizes.
        #[cfg_attr(not(feature = "sycl"), allow(unused_variables))]
        let last_completed_request_id = last_completed_req_id();

        #[cfg(feature = "sycl")]
        {
            let Some(state) = state::engine_state() else {
                let payload = serde_json::json!({
                    "contended": false,
                    "meta": {
                        "schema_version": DEBUG_DUMP_SCHEMA_VERSION,
                        "uptime_s": uptime_s,
                        "level": level,
                        "engine_ready": false,
                    },
                });
                return Ok(RDebugDump {
                    schema_version: DEBUG_DUMP_SCHEMA_VERSION,
                    _pad: [0; 4],
                    payload_json: RString::from(payload.to_string()),
                    _reserved: [0; 4],
                });
            };

            // Bounded try_lock retry — see DEBUG_DUMP_LOCK_RETRIES doc.
            let mut coord_guard = None;
            for attempt in 0..DEBUG_DUMP_LOCK_RETRIES {
                match state.coord.try_lock() {
                    Ok(g) => {
                        coord_guard = Some(g);
                        break;
                    }
                    Err(std::sync::TryLockError::Poisoned(_)) => {
                        return Err(error_internal("coord mutex poisoned in engine_debug_dump"));
                    }
                    Err(std::sync::TryLockError::WouldBlock) => {
                        if attempt + 1 < DEBUG_DUMP_LOCK_RETRIES {
                            std::thread::sleep(std::time::Duration::from_millis(
                                DEBUG_DUMP_LOCK_BACKOFF_MS,
                            ));
                        }
                    }
                }
            }

            let (gdn_free, gdn_total, gdn_reserved_live, gdn_cache_cap, gdn_snapshot_bytes) = state
                .gdn_state_pool
                .as_ref()
                .map(|p| {
                    let (f, t) = p.free_slots();
                    (f, t, p.reserved_live(), p.cache_capacity(), p.snapshot_bytes())
                })
                .unwrap_or((0, 0, 0, 0, 0));

            let scheduler_json = {
                let s = state
                    .scheduler
                    .lock()
                    .map_err(|_| error_internal("scheduler mutex poisoned in engine_debug_dump"))?;
                let stats = s.stats();
                let (p50, p95, p99) = s.metrics().pool_utilization_snapshot();
                serde_json::json!({
                    "active_count": s.active_count(),
                    "queue_len": s.queue_len(),
                    "stats": {
                        "active": stats.active,
                        "queued": stats.queued,
                        "max_batch_size": stats.max_batch_size,
                    },
                    "pool_utilization_p50": p50,
                    "pool_utilization_p95": p95,
                    "pool_utilization_p99": p99,
                })
            };

            // Reuses the same `store.stats()` marshalling as
            // `engine_offload_snapshot`.
            let offload_json = match state.offload_store.as_ref().map(|store| store.stats()) {
                Some(s) => serde_json::json!({
                    "enabled": true,
                    "spills": s.spills,
                    "spill_writes_ok": s.spill_writes_ok,
                    "restores_ok": s.restores_ok,
                    "restore_misses": s.restore_misses,
                    "unlinks": s.unlinks,
                    "live_on_disk": s.live_on_disk,
                    "budget_evictions": s.budget_evictions,
                    "bytes_on_disk": s.bytes_on_disk,
                }),
                None => serde_json::json!({ "enabled": false }),
            };

            let payload = match coord_guard {
                None => {
                    // Contended after all retries: only lock-free sections
                    // filled in (kv_pool / radix require the coord lock).
                    serde_json::json!({
                        "contended": true,
                        "meta": {
                            "schema_version": DEBUG_DUMP_SCHEMA_VERSION,
                            "uptime_s": uptime_s,
                            "level": level,
                            "engine_ready": true,
                            "last_completed_request_id": last_completed_request_id,
                        },
                        "gdn": {
                            "pool": {
                                "free_slots": gdn_free,
                                "total_slots": gdn_total,
                                "reserved_live": gdn_reserved_live,
                                "cache_capacity": gdn_cache_cap,
                                "snapshot_bytes": gdn_snapshot_bytes,
                            },
                        },
                        "scheduler": scheduler_json,
                        "offload": offload_json,
                    })
                }
                Some(guard) => {
                    let kv_free = guard.pool().free_count();
                    let kv_total = guard.pool().total_blocks();
                    let rt = guard.radix_tree();

                    let radix_scalars = rt
                        .map(|t| {
                            let m = t.metrics();
                            serde_json::json!({
                                "prefix_match_hits": m.prefix_match_hits,
                                "prefix_match_partial": m.prefix_match_partial,
                                "prefix_match_misses": m.prefix_match_misses,
                                "kv_memory_saved_bytes": m.kv_memory_saved,
                                "evictions": m.evictions,
                                "lock_ref_violations": m.lock_ref_violations,
                                "total_bytes": m.used_bytes,
                                "kv_bytes": m.kv_bytes,
                                "gdn_bytes": m.gdn_bytes,
                                "tree_nodes": m.tree_nodes,
                                "active_references": m.active_references,
                                "pinned_nodes": m.pinned_nodes,
                            })
                        })
                        .unwrap_or_else(|| serde_json::json!({}));

                    let radix_shape = rt
                        .map(|t| {
                            let (entries, evictable, locked, fa_blocks) = t.eviction_debug_stats();
                            serde_json::json!({
                                "entry_bearing_nodes": entries,
                                "evictable_nodes": evictable,
                                "locked_nodes": locked,
                                "total_fa_blocks_held": fa_blocks,
                                "mamba_lru_len": t.mamba_lru_len(),
                            })
                        })
                        .unwrap_or_else(|| serde_json::json!({}));

                    let mut sections = serde_json::json!({
                        "contended": false,
                        "meta": {
                            "schema_version": DEBUG_DUMP_SCHEMA_VERSION,
                            "uptime_s": uptime_s,
                            "level": level,
                            "engine_ready": true,
                            "last_completed_request_id": last_completed_request_id,
                        },
                        "kv_pool": {
                            "free_count": kv_free,
                            "total_blocks": kv_total,
                        },
                        "radix": {
                            "scalars": radix_scalars,
                            "shape": radix_shape,
                        },
                        "gdn": {
                            "pool": {
                                "free_slots": gdn_free,
                                "total_slots": gdn_total,
                                "reserved_live": gdn_reserved_live,
                                "cache_capacity": gdn_cache_cap,
                                "snapshot_bytes": gdn_snapshot_bytes,
                            },
                        },
                        "scheduler": scheduler_json,
                        "offload": offload_json,
                    });

                    // `full` only: GDN ladder + pending-reservation table
                    // require the additional per-node tree walk (the part
                    // of the dump that can fault cold pages back in).
                    if full {
                        if let Some(t) = rt {
                            let ladder: Vec<serde_json::Value> = t
                                .gdn_node_dump()
                                .into_iter()
                                .map(|(token_len, is_leaf, n_slots, positions, in_mamba_lru)| {
                                    serde_json::json!({
                                        "token_len": token_len,
                                        "is_leaf": is_leaf,
                                        "n_gdn_slots": n_slots,
                                        "gdn_positions": positions,
                                        "in_mamba_lru": in_mamba_lru,
                                    })
                                })
                                .collect();
                            let pending: Vec<serde_json::Value> = t
                                .pending_snapshot()
                                .into_iter()
                                .map(|(prefix_len, first_tokens, seq)| {
                                    serde_json::json!({
                                        "prefix_len": prefix_len,
                                        "first_tokens": first_tokens,
                                        "seq": seq,
                                    })
                                })
                                .collect();
                            sections["gdn"]["ladder"] = serde_json::json!(ladder);
                            sections["pending_reservations"] = serde_json::json!(pending);
                        }
                    }

                    sections
                }
            };

            // WP-E2: engine-resolved offload decision (the api process's own
            // OnceLock copy never sees the install). Consumed by /v1/metrics.
            let mut payload = payload;
            payload["moe_offload"] =
                laiath_engine_base::model::expert_ssd_store::resolved_offload_metrics_json();

            Ok(RDebugDump {
                schema_version: DEBUG_DUMP_SCHEMA_VERSION,
                _pad: [0; 4],
                payload_json: RString::from(payload.to_string()),
                _reserved: [0; 4],
            })
        }
        #[cfg(not(feature = "sycl"))]
        {
            let payload = serde_json::json!({
                "contended": false,
                "meta": {
                    "schema_version": DEBUG_DUMP_SCHEMA_VERSION,
                    "uptime_s": uptime_s,
                    "level": level,
                    "engine_ready": false,
                },
            });
            Ok(RDebugDump {
                schema_version: DEBUG_DUMP_SCHEMA_VERSION,
                _pad: [0; 4],
                payload_json: RString::from(payload.to_string()),
                _reserved: [0; 4],
            })
        }
    }))
}

/// The `RCacheControlOutcome` returned before `engine_init` has completed
/// (no `EngineState` to dispatch against yet) — mirrors
/// `engine_debug_dump`'s "well-formed not-ready payload, never an error"
/// convention.
fn cache_control_not_ready() -> RCacheControlOutcome {
    RCacheControlOutcome {
        schema_version: CACHE_CONTROL_SCHEMA_VERSION,
        _pad: [0; 4],
        handle: 0,
        payload_json: RString::from(
            serde_json::json!({"verb": "unknown", "outcome": "not_ready"}).to_string(),
        ),
        _reserved: [0; 4],
    }
}

/// Cache-session control verbs (Wave C — see
/// `docs/architecture/session-aware-cache-lifecycle.md` D14): dispatches on
/// the five `RCacheControlVariant` verbs via `cache_session_verbs::
/// cache_control_dispatch`. Unlike `engine_debug_dump`'s bounded `try_lock`
/// retry, this takes a BLOCKING `coord.lock()`. This does NOT mean there is
/// no contention-stall risk -- the call CAN block for the duration of
/// whatever the driver thread is doing while holding `coord` (up to a full
/// prefill chunk), the same as any other blocking `coord` acquisition. What
/// justifies blocking here (rather than `engine_debug_dump`'s retry-then-give-up
/// pattern) is that ONCE acquired, this call's own critical section is tiny
/// and fast (an `Arc` clone + two integer reads, not a tree walk) -- so it
/// never makes the driver thread wait on IT. This is an admin verb, with the
/// same "may briefly stall behind driver work" posture as
/// `engine_gpu_bw_profile`.
///
/// Returns a well-formed "not ready" outcome before `engine_init` has
/// completed -- never errors on "no engine state yet" (mirrors
/// `engine_radix_snapshot`'s / `engine_debug_dump`'s convention).
///
/// Added in ABI v0.22.0.
#[sabi_extern_fn]
fn engine_cache_control(req: RCacheControl) -> RResult<RCacheControlOutcome, EngineError> {
    flatten(catch_engine_panic(
        || -> Result<RCacheControlOutcome, EngineError> {
            #[cfg(feature = "sycl")]
            {
                let Some(state) = state::engine_state() else {
                    return Ok(cache_control_not_ready());
                };
                let (rt, total_pool_bytes) = {
                    let coord = state.coord.lock().map_err(|_| {
                        error_internal("coord mutex poisoned in engine_cache_control")
                    })?;
                    let rt = coord.radix_tree().cloned();
                    let pool = coord.pool();
                    let kv_pool_bytes = (pool.total_blocks() * pool.block_size_bytes) as u64;
                    let gdn_pool_bytes = state
                        .gdn_state_pool
                        .as_ref()
                        .map_or(0u64, |p| p.num_slots() as u64 * p.snapshot_bytes() as u64);
                    let host_store_bytes = state
                        .host_blob_store
                        .as_ref()
                        .map_or(0u64, |h| h.budget_bytes() as u64);
                    let total_pool_bytes = cache_session_verbs::pin_budget_base_bytes(
                        kv_pool_bytes,
                        gdn_pool_bytes,
                        host_store_bytes,
                    ) as usize;
                    (rt, total_pool_bytes)
                }; // guard dropped here (D11 discipline) before any verb work.
                cache_session_verbs::cache_control_dispatch(
                    rt.as_ref(),
                    total_pool_bytes,
                    &req,
                    std::time::Instant::now(),
                )
            }
            #[cfg(not(feature = "sycl"))]
            {
                let _ = req;
                Ok(cache_control_not_ready())
            }
        },
    ))
}

/// On-demand GPU memory-bandwidth profiling pass via `laiath_kernels::zet`
/// (Level Zero Tools/Metrics OA/MDAPI). BLOCKS for ~`window_ms` while the
/// OA streamer samples; the api calls this off the hot-path. Failures
/// (no GPU, tools layer absent, OA unit busy, non-Windows) are reported
/// in-band via `RGpuBwProfile { ok: false, error: Some(..) }` rather than
/// as an `EngineError` — only a panic crossing the boundary becomes one.
///
/// Added in ABI v0.15.
#[sabi_extern_fn]
fn engine_gpu_bw_profile(window_ms: u32) -> RResult<RGpuBwProfile, EngineError> {
    flatten(catch_engine_panic(|| -> Result<RGpuBwProfile, EngineError> {
        // Clamp to a sane window: at least 10 ms (need ≥1 OA report),
        // at most 5 s (this blocks an engine thread).
        let ms = window_ms.clamp(10, 5_000);
        let window = std::time::Duration::from_millis(ms as u64);

        #[cfg(all(target_os = "windows", feature = "sycl"))]
        {
            match laiath_kernels::zet::profile_memory_bandwidth(window) {
                Ok(p) => Ok(RGpuBwProfile {
                    ok: true,
                    _pad: [0; 3],
                    reports: p.reports,
                    read_gbps: p.read_gbps,
                    write_gbps: p.write_gbps,
                    read_bytes: p.read_bytes.unwrap_or(0),
                    write_bytes: p.write_bytes.unwrap_or(0),
                    window_us: window.as_micros() as u64,
                    group: RString::from(p.group_name()),
                    error: ROption::RNone,
                    _reserved: [0; 2],
                }),
                Err(e) => Ok(RGpuBwProfile {
                    ok: false,
                    _pad: [0; 3],
                    reports: 0,
                    read_gbps: 0.0,
                    write_gbps: 0.0,
                    read_bytes: 0,
                    write_bytes: 0,
                    window_us: window.as_micros() as u64,
                    group: RString::new(),
                    error: ROption::RSome(RString::from(e.to_string())),
                    _reserved: [0; 2],
                }),
            }
        }
        #[cfg(not(all(target_os = "windows", feature = "sycl")))]
        {
            let _ = window;
            Ok(RGpuBwProfile {
                ok: false,
                _pad: [0; 3],
                reports: 0,
                read_gbps: 0.0,
                write_gbps: 0.0,
                read_bytes: 0,
                write_bytes: 0,
                window_us: 0,
                group: RString::new(),
                error: ROption::RSome(RString::from(
                    "gpu bw profiling requires a Windows + sycl build (laiath_kernels::zet)",
                )),
                _reserved: [0; 2],
            })
        }
    }))
}

/// Register the host's plain-data log-forwarding callback, then install
/// this cdylib's LOCAL `ForwardingSubscriber` as its global tracing
/// dispatcher, so `tracing::info!/warn!/error!/debug!/trace!` calls made
/// from code compiled into this cdylib reach the host's own subscriber
/// (see the doc comment on `EngineRoot::engine_set_log_callback` for the
/// full root-cause rationale, and `log_bridge` for the subscriber itself).
///
/// Replaces the v0.18 `engine_set_tracing_dispatch` verb (removed — proven
/// unsound live; see `EngineRoot::engine_set_log_callback` doc comment).
///
/// Added in ABI v0.19.
#[sabi_extern_fn]
fn engine_set_log_callback(cb: REngineLogCallback) -> RResult<(), EngineError> {
    flatten(catch_engine_panic(move || -> Result<(), EngineError> {
        log_bridge::set_callback(cb);
        log_bridge::install_subscriber();
        Ok(())
    }))
}

/// Toggle the per-request GPU frequency sampler. See ABI doc on
/// `EngineRoot::engine_sysman_set_enabled` for semantics. Always
/// succeeds (panics from inside the toggle would be the only path to
/// `EngineError`); a non-Windows build leaves `enabled` flipping the
/// AtomicBool but `initialised` will stay `false` because the sysman
/// wrapper is Windows-only.
///
/// Added in ABI v0.10.
#[sabi_extern_fn]
fn engine_sysman_set_enabled(enabled: bool) -> RResult<RSysmanStatus, EngineError> {
    flatten(catch_engine_panic(|| -> Result<RSysmanStatus, EngineError> {
        let s = if enabled {
            engine_mem_sampler::enable_sysman_sampling()
        } else {
            engine_mem_sampler::disable_sysman_sampling()
        };
        Ok(RSysmanStatus {
            enabled: s.enabled,
            initialised: s.initialised,
            _pad: [0; 6],
            _reserved: [0; 4],
        })
    }))
}

/// Read-only sysman toggle status. Added in ABI v0.10.
#[sabi_extern_fn]
fn engine_sysman_status() -> RResult<RSysmanStatus, EngineError> {
    flatten(catch_engine_panic(|| -> Result<RSysmanStatus, EngineError> {
        let s = engine_mem_sampler::sysman_toggle_status();
        Ok(RSysmanStatus {
            enabled: s.enabled,
            initialised: s.initialised,
            _pad: [0; 6],
            _reserved: [0; 4],
        })
    }))
}

fn flatten<T>(rr: RResult<Result<T, EngineError>, EngineError>) -> RResult<T, EngineError> {
    match rr {
        RResult::ROk(Ok(v)) => RResult::ROk(v),
        RResult::ROk(Err(e)) | RResult::RErr(e) => RResult::RErr(e),
    }
}

fn error_internal(msg: impl Into<String>) -> EngineError {
    EngineError {
        kind: EngineErrorKindVariant::EngineInternal_NE(),
        message: RString::from(msg.into()),
        source: ROption::RNone,
    }
}

pub(crate) struct ROptionExt;
impl ROptionExt {
    pub(crate) fn none<T>() -> ROption<T> {
        ROption::RNone
    }
}


#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}

#[cfg(test)]
mod cov_tests {
    // Coverage tests (qwen-path ULT coverage, WP12b2): the verbs and helpers
    // reachable without an initialised `EngineState`.
    use super::*;
    use abi_stable::nonexhaustive_enum::NonExhaustive;
    use laiath_engine_abi::RCacheControlVariant;

    /// True when no `EngineState` exists in this process (another test of the
    /// binary may have initialised it; none-state values are asserted only
    /// when this holds).
    fn no_engine_state() -> bool {
        #[cfg(feature = "sycl")]
        {
            state::engine_state().is_none()
        }
        #[cfg(not(feature = "sycl"))]
        {
            true
        }
    }

    fn ok_or_panic<T>(r: RResult<T, EngineError>) -> T {
        match r {
            RResult::ROk(v) => v,
            RResult::RErr(e) => panic!("expected ROk, got EngineError: {}", e.message),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn error_internal_builds_engine_internal_error() {
        let e = error_internal("boom");
        assert_eq!(e.message.as_str(), "boom");
        assert!(matches!(e.source, ROption::RNone));
        assert_eq!(e.kind, EngineErrorKindVariant::EngineInternal_NE());
        let e2 = error_internal(String::from("owned"));
        assert_eq!(e2.message.as_str(), "owned");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn flatten_maps_ok_and_err_rows() {
        match flatten::<i32>(RResult::ROk(Ok(5))) {
            RResult::ROk(v) => assert_eq!(v, 5),
            RResult::RErr(e) => panic!("unexpected err {}", e.message),
        }
        match flatten::<i32>(RResult::ROk(Err(error_internal("inner")))) {
            RResult::RErr(e) => assert_eq!(e.message.as_str(), "inner"),
            RResult::ROk(v) => panic!("unexpected ok {v}"),
        }
        match flatten::<i32>(RResult::RErr(error_internal("outer"))) {
            RResult::RErr(e) => assert_eq!(e.message.as_str(), "outer"),
            RResult::ROk(v) => panic!("unexpected ok {v}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn vram_snapshot_total_matches_tag_sum_bound() {
        let s = ok_or_panic(engine_vram_snapshot());
        assert_eq!(s.per_tag.len(), 7);
        assert!(s.total_peak_bytes >= s.total_current_bytes);
        assert!(s.host_pinned_peak_bytes >= s.host_pinned_current_bytes);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tq_metrics_snapshot_returns_ok_snapshot() {
        let a = ok_or_panic(engine_tq_metrics_snapshot());
        let b = ok_or_panic(engine_tq_metrics_snapshot());
        assert!(b.compress_calls >= a.compress_calls);
        assert!(b.decompress_calls >= a.decompress_calls);
        assert!(b.compress_tokens >= a.compress_tokens);
        assert!(b.decompress_tokens >= a.decompress_tokens);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn scheduler_and_radix_snapshots_default_without_engine_state() {
        let sched = ok_or_panic(engine_scheduler_snapshot());
        let radix = ok_or_panic(engine_radix_snapshot());
        if no_engine_state() {
            assert_eq!(format!("{sched:?}"), format!("{:?}", RSchedulerSnapshot::default()));
            assert_eq!(format!("{radix:?}"), format!("{:?}", RRadixSnapshot::default()));
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn debug_dump_not_ready_payload_has_uptime_and_level() {
        ENGINE_START.get_or_init(std::time::Instant::now);
        let prev = LAST_COMPLETED_REQ_ID.load(std::sync::atomic::Ordering::Relaxed);
        record_completed_req_id(42);
        assert_eq!(last_completed_req_id(), Some(42));

        let dump = ok_or_panic(engine_debug_dump(1));
        if no_engine_state() {
            let v: serde_json::Value = serde_json::from_str(dump.payload_json.as_str()).unwrap();
            assert_eq!(v["meta"]["engine_ready"], serde_json::json!(false));
            assert_eq!(v["meta"]["level"], serde_json::json!(1));
            assert!(v["meta"]["uptime_s"].as_f64().unwrap() >= 0.0);
        } else {
            assert!(!dump.payload_json.is_empty());
        }

        LAST_COMPLETED_REQ_ID.store(prev, std::sync::atomic::Ordering::Relaxed);
        if prev == u64::MAX {
            assert_eq!(last_completed_req_id(), None);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cache_control_without_state_reports_not_ready() {
        let req: RCacheControl = NonExhaustive::new(RCacheControlVariant::OpenCacheSession {
            priority: 0,
            pin_ttl_ms: ROption::RNone,
        });
        let out = ok_or_panic(engine_cache_control(req));
        if no_engine_state() {
            let v: serde_json::Value = serde_json::from_str(out.payload_json.as_str()).unwrap();
            assert_eq!(v["outcome"], serde_json::json!("not_ready"));
        }
        let nr = cache_control_not_ready();
        assert_eq!(nr.schema_version, CACHE_CONTROL_SCHEMA_VERSION);
        assert_eq!(nr.handle, 0);
        let v: serde_json::Value = serde_json::from_str(nr.payload_json.as_str()).unwrap();
        assert_eq!(v, serde_json::json!({"verb": "unknown", "outcome": "not_ready"}));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gpu_bw_profile_reports_in_band_error_off_windows() {
        let p = ok_or_panic(engine_gpu_bw_profile(1));
        #[cfg(not(all(target_os = "windows", feature = "sycl")))]
        {
            assert!(!p.ok);
            assert_eq!(p.window_us, 0);
            match &p.error {
                ROption::RSome(s) => assert!(s.as_str().contains("Windows + sycl"), "{s}"),
                ROption::RNone => panic!("expected an in-band error string"),
            }
        }
        #[cfg(all(target_os = "windows", feature = "sycl"))]
        {
            assert_eq!(p.window_us, 10_000);
        }
    }
}
