// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! HTTP handlers for the server-side metrics surface (issue #74).
//!
//! - `GET  /v1/metrics`              — Prometheus text format, hand-rolled
//!                                     (no `prometheus` crate dep).
//! - `GET  /v1/stats`                — dual-scope JSON snapshot.
//! - `POST /v1/stats/reset-session`  — zeroes session counters; alltime
//!                                     untouched. 204 on success.

use std::sync::atomic::{AtomicU64, Ordering};

use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Serialize;

use crate::host_rss;
use crate::metrics::{BucketHistogram, HistogramSnapshot, MetricsSnapshot, ServerMetrics};
use crate::state::AppState;


/// Process-lifetime peak host RSS in bytes (PR-6 of unified-memory-
/// tracking). The OS-level `peak_working_set_size` field is also
/// process-lifetime, but on Linux `/proc/self/statm` has no equivalent;
/// keeping the peak in-process keeps both platforms uniform. Bumped
/// monotonically inside `prometheus_metrics` on every scrape.
static PEAK_HOST_RSS: AtomicU64 = AtomicU64::new(0);

/// Global radix prefix-cache statistics (issue #520) surfaced in the
/// `/v1/stats` `radix_cache` block. Sourced SOLELY from the engine-side
/// `RadixTree` via the ABI v0.8 `engine_radix_snapshot` verb — NOT from
/// the api-side `cache_miss_count` (which remains an independent
/// per-request legacy proxy and is never summed with these counters,
/// ADR-1).
///
/// `prefix_match_*` use caliber A (count by ACTUAL KV reuse): a hit
/// reused ≥1 aligned block over the whole prompt; partial reused some
/// but not all; a miss is no match OR a hollow hit (0 blocks). #hits and
/// #partial are mutually exclusive ⇒ `hit_rate ≤ 1`.
///
/// `tree_nodes` / `active_references` / `pinned_nodes` are read-time
/// tree-walk gauges, independently sampled — NOT an atomic point-in-time
/// view (eventually-consistent observability).
#[derive(Debug, Serialize)]
pub struct RadixCacheStats {
    pub prefix_match_hits: u64,
    pub prefix_match_misses: u64,
    pub prefix_match_partial: u64,
    /// hits / (hits + misses), div-by-zero-guarded (0.0 when no matches).
    /// FULL-prompt reuse only — a partial-prefix reuse (the dominant mode
    /// for prefix caching, e.g. a shared image/system prefix with divergent
    /// user text) is NOT a full hit and is excluded from both numerator and
    /// denominator here. A workload that reuses heavily via partial matches
    /// therefore reads `hit_rate = 0` even while KV is actively reused — see
    /// `prefix_reuse_rate` for the reuse-inclusive figure.
    pub hit_rate: f64,
    /// (hits + partial) / (hits + partial + misses), div-by-zero-guarded
    /// (0.0 when no matches). The fraction of classified requests that reused
    /// ≥1 aligned KV block, counting BOTH full and partial reuse. Unlike
    /// `hit_rate` this reflects partial-prefix reuse, so it stays non-zero
    /// on prefix-cache workloads (shared image/system prefix) where full
    /// prompt hits are rare by design.
    pub prefix_reuse_rate: f64,
    pub tree_nodes: u64,
    pub tree_memory_bytes: u64,
    pub kv_memory_saved_bytes: u64,
    pub evictions: u64,
    pub lock_ref_violations: u64,
    pub active_references: u64,
    pub pinned_nodes: u64,
}

impl From<laiath_engine_abi::RRadixSnapshot> for RadixCacheStats {
    fn from(s: laiath_engine_abi::RRadixSnapshot) -> Self {
        let denom = s.prefix_match_hits + s.prefix_match_misses;
        let hit_rate = if denom > 0 {
            s.prefix_match_hits as f64 / denom as f64
        } else {
            0.0
        };
        // Reuse-inclusive rate: partial reuse DID reuse KV blocks, so count
        // it alongside full hits. `hit_rate`'s denom deliberately omits
        // partial; here we add it to both numerator and denominator.
        let reuse_denom = s.prefix_match_hits + s.prefix_match_partial + s.prefix_match_misses;
        let prefix_reuse_rate = if reuse_denom > 0 {
            (s.prefix_match_hits + s.prefix_match_partial) as f64 / reuse_denom as f64
        } else {
            0.0
        };
        RadixCacheStats {
            prefix_match_hits: s.prefix_match_hits,
            prefix_match_misses: s.prefix_match_misses,
            prefix_match_partial: s.prefix_match_partial,
            hit_rate,
            prefix_reuse_rate,
            tree_nodes: s.tree_nodes,
            tree_memory_bytes: s.total_bytes,
            kv_memory_saved_bytes: s.kv_memory_saved_bytes,
            evictions: s.evictions,
            lock_ref_violations: s.lock_ref_violations,
            active_references: s.active_references,
            pinned_nodes: s.pinned_nodes,
        }
    }
}

/// NVMe offload counters surfaced in `/v1/stats` (`offload_stats`). Sourced
/// from the engine `DiskBackingStore` snapshot (ABI v0.13); all-zero when
/// offload is disabled or the engine is not loaded. Lifetime totals.
#[derive(Debug, Serialize)]
pub struct OffloadStats {
    /// Spill requests enqueued (the spill path FIRED). Not durability.
    pub spills: u64,
    /// Spills durably written to disk by the writer thread (<= spills).
    pub spill_writes_ok: u64,
    /// Successful restores (read back from disk or served from pending).
    pub restores_ok: u64,
    /// Restore MISSES (unknown/evicted id → cold recompute, never wrong-feed).
    pub restore_misses: u64,
    /// Objects unlinked (disk_release or budget eviction).
    pub unlinks: u64,
    /// Objects currently live on disk (gauge).
    pub live_on_disk: u64,
    /// Objects evicted by the NVMe budget LRU.
    pub budget_evictions: u64,
    /// Total bytes durably on disk (gauge).
    pub bytes_on_disk: u64,
    /// true iff offload is enabled (any spill/restore activity possible).
    pub enabled: bool,
}

impl From<laiath_engine_abi::ROffloadSnapshot> for OffloadStats {
    fn from(s: laiath_engine_abi::ROffloadSnapshot) -> Self {
        // `enabled` is inferred: a disabled store returns the all-zero
        // default. Any non-zero counter OR live bytes ⇒ enabled. (A truly
        // idle-but-enabled store reads as disabled until its first spill —
        // acceptable for an observability gauge; the e2e drives a spill first.)
        let enabled = s.spills != 0
            || s.restores_ok != 0
            || s.restore_misses != 0
            || s.unlinks != 0
            || s.live_on_disk != 0
            || s.bytes_on_disk != 0;
        OffloadStats {
            spills: s.spills,
            spill_writes_ok: s.spill_writes_ok,
            restores_ok: s.restores_ok,
            restore_misses: s.restore_misses,
            unlinks: s.unlinks,
            live_on_disk: s.live_on_disk,
            budget_evictions: s.budget_evictions,
            bytes_on_disk: s.bytes_on_disk,
            enabled,
        }
    }
}

/// API-side puller for the engine offload snapshot across the cdylib ABI.
/// Mirrors `pull_engine_radix_snapshot`; returns the all-zero default when
/// the engine isn't loaded or the verb errors (endpoint stays available).
pub fn pull_engine_offload_snapshot(
    engine_root: Option<&laiath_engine_abi::EngineRootRef>,
) -> laiath_engine_abi::ROffloadSnapshot {
    let Some(root) = engine_root else {
        return laiath_engine_abi::ROffloadSnapshot::default();
    };
    let f = root.engine_offload_snapshot();
    match f() {
        abi_stable::std_types::RResult::ROk(snap) => snap,
        abi_stable::std_types::RResult::RErr(e) => {
            tracing::warn!(
                error = %e.message,
                "engine_offload_snapshot failed; /v1/stats offload_stats returning zero snapshot",
            );
            laiath_engine_abi::ROffloadSnapshot::default()
        }
    }
}

/// Sysman observability state surfaced in `/v1/stats`. Carries only
/// the runtime toggle status — per-request GPU frequency observations
/// (peak / min / histogram) live on `FeatureTrace.gpu_freq_*` instead.
/// A dedicated "live frequency snapshot" verb is left for a follow-up
/// if a use case lands that needs a true point-in-time reading
/// independent of an in-flight request.
#[derive(Debug, Serialize)]
pub struct SysmanStats {
    /// True when the sampler is reading sysman; false when disabled.
    pub enabled: bool,
    /// True iff `SysmanContext::new` has succeeded at least once during
    /// this process's lifetime. One-way — initialisation cannot be
    /// reversed (no `zesShutdown` in the L0 spec).
    pub initialised: bool,
}

/// Token-level prefill reuse surfaced in `/v1/stats` (`prefill`). Sourced
/// from the api-side `ServerMetrics` prefill counters — DELIBERATELY OUTSIDE
/// the engine-sourced `radix_cache` block so the ADR-1 "radix_cache is
/// solely engine-snapshot-sourced" invariant stays intact. This is the
/// intuitive "fraction of prompt tokens served from cache" figure that most
/// directly conveys the reuse win (e.g. ~0.83 when 83% of tokens replayed).
#[derive(Debug, Serialize)]
pub struct PrefillReuseStats {
    /// Tokens restored via warm-radix-hit single-shot replay (lifetime).
    pub radix_replay_tokens: u64,
    /// Tokens prefilled via normal (non-radix) chunking (lifetime).
    pub normal_chunk_tokens: u64,
    /// replay / (replay + normal), div-by-zero-guarded (0.0 when no prefill).
    /// The share of prompt tokens served from the prefix cache instead of
    /// being recomputed — unlike `radix_cache.hit_rate` this reflects partial
    /// reuse, so it stays high on prefix-cache workloads.
    pub token_reuse_rate: f64,
}

/// Dual-scope JSON body returned by `GET /v1/stats`.
#[derive(Debug, Serialize)]
pub struct StatsResponse {
    /// Maximum context length the server was started with (`--max-ctx`).
    /// Read by the agent framework sidecar to populate the registry's `max_context`
    /// field without requiring a separate config file entry.
    pub max_ctx: usize,
    pub session: MetricsSnapshot,
    pub alltime: MetricsSnapshot,
    pub histograms: HistogramSnapshot,
    /// Global radix prefix-cache stats (issue #520). Sourced from the
    /// engine `RadixTree` snapshot; defaults to all-zero when the engine
    /// is not loaded or the radix backend is Flat.
    pub radix_cache: RadixCacheStats,
    /// Token-level prefill reuse (api-side counters, outside `radix_cache`
    /// by design — see `PrefillReuseStats`). The intuitive reuse-win figure.
    pub prefill: PrefillReuseStats,
    /// Sysman observability toggle state (ABI v0.10). Always present;
    /// when sysman is unsupported in this build the fields are
    /// `false / false`.
    pub sysman: SysmanStats,
    /// NVMe offload counters (ABI v0.13). All-zero + `enabled:false` when
    /// offload is disabled. Lets the offload e2e assert spill/restore counts
    /// over the wire instead of grepping LAIATH_OFFLOAD_TIMING stderr.
    pub offload_stats: OffloadStats,
    /// N4 (Intel Agentic Inference Metrics Framework): system-wide
    /// tokens-per-second (`total_completion_tokens / total_generation_duration_us`),
    /// div-by-zero-guarded to `0.0`. Session-scoped.
    pub system_tps_session: f64,
    /// Same as `system_tps_session` but over the `alltime` scope.
    pub system_tps_alltime: f64,
    /// ISO-8601 UTC timestamp of the moment this snapshot was taken.
    pub saved_at: String,
}

/// `GET /v1/metrics` — Prometheus text exposition format.
///
/// Hand-formatted to avoid pulling in a `prometheus` crate dep. Emits
/// counter lines (`_total` suffix per Prometheus convention) for every
/// scalar on `MetricCounters`, plus three histograms (ttft/tpot/prefill)
/// with p50/p95/p99 buckets.
pub async fn prometheus_metrics(State(state): State<AppState>) -> Response {
    let session = state.metrics.snapshot_session();
    let alltime = state.metrics.snapshot_alltime();
    let hist = state.metrics.snapshot_histograms();

    let mut out = String::with_capacity(4096);

    // ------- MS6 parity (issue #1470): live scheduler / KV occupancy -----
    //
    // Sourced from the engine cdylib via `engine_scheduler_snapshot`
    // (ABI v0.23) — this data already existed inside
    // `laiath-runtime::Scheduler` / `laiath-cache::BlockPool` but had no
    // cross-cdylib path to this endpoint before issue #1470.
    let scheduler_snapshot = pull_engine_scheduler_snapshot(state.engine_root.as_ref());
    emit_gauge(&mut out, "laiath_queue_depth", "Requests currently waiting in the prefill queue.", scheduler_snapshot.queue_depth);
    emit_gauge(&mut out, "laiath_running_requests", "Requests currently prefilling/decoding/speculating.", scheduler_snapshot.running_requests);
    emit_gauge(&mut out, "laiath_kv_used_blocks", "KV block-pool blocks currently in use.", scheduler_snapshot.kv_used_blocks);
    emit_gauge(&mut out, "laiath_kv_total_blocks", "KV block-pool total capacity.", scheduler_snapshot.kv_total_blocks);
    let kv_usage = if scheduler_snapshot.kv_total_blocks > 0 {
        scheduler_snapshot.kv_used_blocks as f64 / scheduler_snapshot.kv_total_blocks as f64
    } else {
        0.0
    };
    emit_gauge_labelled_f64(&mut out, "laiath_kv_usage", "KV block-pool occupancy fraction (used / total blocks).", "pool", &[("main", kv_usage)]);
    {
        // Queue-wait histogram: bucket counts arrive as raw exclusive
        // per-bucket counts from the engine; convert to Prometheus's
        // cumulative form here (same convention as
        // `BucketHistogram::cumulative_counts_seconds`, duplicated because
        // this data crosses the ABI as a plain fixed-size array, not a
        // `BucketHistogram`).
        let mut running = 0u64;
        let cumulative: Vec<(f64, u64)> = crate::metrics::REQUEST_LATENCY_BUCKETS_MS
            .iter()
            .zip(scheduler_snapshot.queue_wait_bucket_counts.iter())
            .map(|(&boundary_ms, &count)| {
                running += count;
                (boundary_ms as f64 / 1000.0, running)
            })
            .collect();
        emit_histogram_cumulative(
            &mut out,
            "laiath_queue_time_seconds",
            "Time spent waiting in the prefill queue before admission.",
            &cumulative,
            scheduler_snapshot.queue_wait_sum_ms as f64 / 1000.0,
            scheduler_snapshot.queue_wait_count,
        );
    }
    emit_priority_scheduler_metrics(&mut out, &scheduler_snapshot);

    // Exact result cache of `POST /v1/decisions` (absent when the decisions gate is not Ready).
    if let crate::decisions::config::DecisionsGate::Ready(model) = &*state.decisions {
        emit_decisions_cache(&mut out, &model.cache);
    }

    // ------- Counters ----------------------------------------------------
    emit_counter(
        &mut out,
        "laiath_requests_total",
        "Total HTTP chat requests served",
        &[
            ("session", session.total_requests),
            ("alltime", alltime.total_requests),
        ],
    );
    emit_counter(
        &mut out,
        "laiath_prompt_tokens_total",
        "Total prompt tokens observed (including cached)",
        &[
            ("session", session.total_prompt_tokens),
            ("alltime", alltime.total_prompt_tokens),
        ],
    );
    emit_counter(
        &mut out,
        "laiath_completion_tokens_total",
        "Total generated completion tokens",
        &[
            ("session", session.total_completion_tokens),
            ("alltime", alltime.total_completion_tokens),
        ],
    );
    emit_counter(
        &mut out,
        "laiath_cached_tokens_total",
        "Prompt tokens reused from radix prefix cache (matched prefix length)",
        &[
            ("session", session.total_cached_tokens),
            ("alltime", alltime.total_cached_tokens),
        ],
    );
    emit_counter(
        &mut out,
        "laiath_prefill_duration_us_total",
        "Cumulative prefill phase duration in microseconds",
        &[
            ("session", session.total_prefill_duration_us),
            ("alltime", alltime.total_prefill_duration_us),
        ],
    );
    emit_counter(
        &mut out,
        "laiath_generation_duration_us_total",
        "Cumulative generation phase duration in microseconds",
        &[
            ("session", session.total_generation_duration_us),
            ("alltime", alltime.total_generation_duration_us),
        ],
    );
    emit_counter(
        &mut out,
        "laiath_expert_cache_hits_total",
        "Expert-cache (MoE VRAM LRU) hits",
        &[
            ("session", session.expert_cache_hits),
            ("alltime", alltime.expert_cache_hits),
        ],
    );
    emit_counter(
        &mut out,
        "laiath_expert_cache_misses_total",
        "Expert-cache (MoE VRAM LRU) misses",
        &[
            ("session", session.expert_cache_misses),
            ("alltime", alltime.expert_cache_misses),
        ],
    );
    emit_counter(
        &mut out,
        "laiath_kernel_fallbacks_total",
        "Kernel ESIMD→scalar fallbacks",
        &[
            ("session", session.kernel_fallbacks),
            ("alltime", alltime.kernel_fallbacks),
        ],
    );
    emit_counter(
        &mut out,
        "laiath_scheduler_admitted_total",
        "Requests admitted by the scheduler",
        &[
            ("session", session.scheduler_admitted),
            ("alltime", alltime.scheduler_admitted),
        ],
    );
    emit_counter(
        &mut out,
        "laiath_scheduler_rejected_total",
        "Requests rejected by the scheduler (capacity/budget)",
        &[
            ("session", session.scheduler_rejected),
            ("alltime", alltime.scheduler_rejected),
        ],
    );
    emit_counter(
        &mut out,
        "laiath_scheduler_queue_depth_p95",
        "Observed high-water-mark of scheduler queue depth",
        &[
            ("session", session.scheduler_queue_depth_p95),
            ("alltime", alltime.scheduler_queue_depth_p95),
        ],
    );
    // N6 (Intel Agentic Inference Metrics Framework): requests dispatched
    // to the engine but not completed successfully (engine error /
    // engine-dead / dispatch failure). See `ServerMetrics::record_request_failed`.
    emit_counter(
        &mut out,
        "laiath_requests_failed_total",
        "Requests admitted/dispatched to the engine that did not complete successfully",
        &[
            ("session", session.requests_failed),
            ("alltime", alltime.requests_failed),
        ],
    );

    // N4 (Intel Agentic Inference Metrics Framework): system-wide
    // tokens-per-second. Fixed by issue #1470: previously computed as
    // `total_completion_tokens / total_generation_duration_us`, which sums
    // each request's own private decode duration as the denominator —
    // under concurrency those durations overlap in real time but get summed
    // as if sequential, under-reporting true throughput by roughly the
    // average concurrency factor. Now a real windowed rate:
    // `delta(total_completion_tokens) / delta(wall_time)` since the last
    // scrape (see `ServerMetrics::system_tps_*_windowed`).
    emit_gauge_labelled_f64(
        &mut out,
        "laiath_system_tokens_per_second",
        "System-wide tokens-per-second (windowed: delta completion tokens / delta wall time since last scrape)",
        "scope",
        &[
            ("session", state.metrics.system_tps_session_windowed()),
            ("alltime", state.metrics.system_tps_alltime_windowed()),
        ],
    );

    // ------- F-09 K-086 KV-block audit counters (K-086 deleted, no replacement -- see issue #1177) --------------------------
    emit_kv_block_counters(&mut out, &state.metrics);

    // ------- decode-batching / prefill-radix-replay counters --------------
    emit_decode_batching_counters(&mut out, &state.metrics);

    // ------- Vision prefix-cache (issue #1417) S9 counters ----------------
    emit_vision_prefix_cache_counters(&mut out, &state.metrics);
    emit_capability_degraded_counters(&mut out, &state.metrics);

    // ------- TurboQuant kernel counters (issue #527) ---------------------
    emit_tq_counters(&mut out, state.engine_root.as_ref());

    // WP-E2 (RT-06): engine-resolved MoE offload decision, pulled across the
    // ABI. Never derived from this process's own (never-installed) flag getters.
    if let Some(mo) = pull_engine_moe_offload(state.engine_root.as_ref()) {
        emit_moe_offload(&mut out, &mo);
    }

    // MS6 parity (issue #1470): raw radix prefix-cache hit/miss/partial
    // counters on the Prometheus surface. Sourced from the same engine
    // `RadixTree` snapshot already pulled for the JSON `/v1/stats`
    // `radix_cache` block (ADR-1: engine-snapshot-sourced only). Mirrors
    // vLLM's `prefix_cache_hits`/`prefix_cache_queries` raw-counter approach
    // so any Prometheus consumer can derive a hit rate via `rate()`.
    let radix_snapshot = pull_engine_radix_snapshot(state.engine_root.as_ref());
    emit_counter(
        &mut out,
        "laiath_prefix_cache_hits_total",
        "Client requests whose admission-time prefix match reused the full matched prefix (radix tree).",
        &[("process", radix_snapshot.prefix_match_hits)],
    );
    emit_counter(
        &mut out,
        "laiath_prefix_cache_misses_total",
        "Client requests whose admission-time prefix match found no KV reuse (radix tree).",
        &[("process", radix_snapshot.prefix_match_misses)],
    );
    emit_counter(
        &mut out,
        "laiath_prefix_cache_partial_total",
        "Client requests whose admission-time prefix match reused some but not all of the prefix (radix tree).",
        &[("process", radix_snapshot.prefix_match_partial)],
    );

    emit_counter(
        &mut out,
        "laiath_cache_miss_count",
        "Cache misses (radix prefix cache did not match)",
        &[
            ("session", session.cache_miss_count),
            ("alltime", alltime.cache_miss_count),
        ],
    );

    // ------- VRAM gauges (K-084 (cache-observability — deleted, no replacement, issue #1177) §5) --------------------------------------
    // Tracked-allocations flavor — only counts USM allocations issued
    // through LAIATH FFI wrappers; does NOT see SYCL runtime / Level-Zero
    // driver scratch. See K-084 (cache-observability — deleted, no replacement, issue #1177) §5.1.
    //
    // CROSS-CDYLIB CORRECTNESS (ABI v0.5): `laiath-kernels::vram_tracker`
    // is statically linked into BOTH this api exe AND the engine cdylib;
    // each has a separate `static TRACKER` (DT-003). All real
    // allocations happen on the engine side, so reading the api-side
    // TRACKER directly returns zero. We pull the engine-side snapshot
    // via `engine_vram_snapshot` instead. Fallback is a zero snapshot
    // when `engine_root` is `None` (unit tests / pre-init) — that
    // matches the pre-wiring behavior so consumers see "no data" rather
    // than misleading numbers.
    #[cfg(feature = "sycl")]
    {
        let vram = pull_engine_vram_snapshot(state.engine_root.as_ref());
        emit_gauge(
            &mut out,
            "laiath_vram_bytes",
            "Currently tracked VRAM bytes allocated by LAIATH",
            vram.total_current_bytes,
        );
        emit_gauge(
            &mut out,
            "laiath_peak_vram_bytes",
            "Peak tracked VRAM bytes since process start (or last reset_peak)",
            vram.total_peak_bytes,
        );

        // K-084 (cache-observability — deleted, no replacement, issue #1177) §7: per-kind ESIMD fallback counters. Lazy-init on first
        // scrape so the OnceLock is populated before any C++ caller.
        // (These counters live in a different static, ALSO duplicated
        // across cdylibs — same caveat as VRAM. A future ABI v0.6 could
        // unify them; for now this surface mirrors the api-side state.)
        laiath_kernels::fallback::init();
        let (unsup, align, shape, total) = laiath_kernels::fallback::snapshot();
        emit_counter_labelled(
            &mut out,
            "laiath_kernel_fallbacks_kind_total",
            "Kernel ESIMD -> scalar fallbacks broken down by kind",
            "kind",
            &[
                ("esimd_unsupported", unsup),
                ("esimd_alignment", align),
                ("esimd_shape", shape),
            ],
        );
        emit_counter(
            &mut out,
            "laiath_kernel_fallback_events_total",
            "Total kernel fallback events (sum across kinds + unknown)",
            &[("process", total)],
        );

        // PR-6 of unified-memory-tracking: per-tag VRAM gauges. 18 lines
        // total = 6 tags × {current, peak, live_allocs}. Sourced from
        // the same engine snapshot we just pulled for the flat gauges.
        emit_per_tag_vram_gauges(&mut out, &vram);

        // ABI v0.6: per-tag cumulative bytes + events (24 lines = 4 families × 6 tags).
        emit_per_tag_vram_cumulative_bytes(&mut out, &vram);
        emit_per_tag_vram_cumulative_events(&mut out, &vram);
    }

    // ABI v0.6: host-pinned metrics — always-on (NOT sycl-gated).
    // host_pinned is tracked even on CPU-only builds (it's host RAM
    // tagged for GPU DMA). Pull a vram snapshot for the host_pinned
    // fields regardless of sycl gate.
    {
        #[cfg(feature = "sycl")]
        let vram_for_host = pull_engine_vram_snapshot(state.engine_root.as_ref());
        #[cfg(not(feature = "sycl"))]
        let vram_for_host = laiath_engine_abi::RVramSnapshot::default();
        emit_host_pinned_metrics(&mut out, &vram_for_host);
    }

    // PR-6 of unified-memory-tracking: host RSS gauges. Always emitted
    // (no sycl gate) so non-GPU/CI builds still surface the host-side
    // memory footprint. `read_host_rss_bytes()` returns `None` on
    // unsupported platforms, in which case the gauges are omitted.
    emit_host_rss_gauges(&mut out);

    // ABI v0.10: sysman observability toggle gauges. Two values:
    //   - `enabled` — runtime opt-in (POST /v1/admin/sysman/{enable,disable})
    //   - `initialised` — has SysmanContext::new ever succeeded?
    // Per-request frequency observations live on RFeatureTrace, not as
    // global gauges (Prometheus doesn't have a clean shape for "last
    // request's distribution"; the WL JSON / per-request log is a
    // better surface for histograms).
    let sysman_status =
        crate::handlers::sysman::pull_status_for_stats(state.engine_root.as_ref());
    emit_gauge(
        &mut out,
        "laiath_sysman_enabled",
        "Sysman frequency sampler runtime toggle (1=enabled, 0=disabled).",
        if sysman_status.enabled { 1 } else { 0 },
    );
    emit_gauge(
        &mut out,
        "laiath_sysman_initialised",
        "Sysman context init state (1=zesInit succeeded at least once, 0=not yet).",
        if sysman_status.initialised { 1 } else { 0 },
    );

    // Per-pool block-count gauges (PR-6 plan capability C-10):
    // DOCUMENTED GAP. The fa_block_pool / mtp_block_pool live INSIDE the
    // engine cdylib (`laiath-engine-base::shared_kv_backing`) and are
    // reached via the `SharedBlockPool` shape descriptor in
    // `laiath-cache`. `laiath-api`'s `AppState` does not own a reference
    // to those pools — the two-binary L5/L5e boundary means surfacing
    // them requires a new ABI verb (`engine_kv_block_counts() -> (live_fa,
    // peak_fa, live_mtp, peak_mtp)`). Arch-conflict matrix Row 7 chose
    // to defer this surface to a follow-on PR rather than expand the ABI
    // in PR-6. The `SharedBlockPool::live_blocks()` getter shipped in
    // PR-6 so the ABI verb can be added later without a producer-side
    // refactor.

    // ------- Summaries (p50/p95/p99 + count + sum) -----------------------
    //
    // Issue #75 follow-up: these were previously emitted as `# TYPE histogram`
    // with `_bucket{quantile="..."}` lines, but that's not valid Prometheus
    // exposition — `quantile=` labels belong to the `summary` type (histograms
    // require cumulative `le=` buckets). Relabelled as summaries so Grafana /
    // Prometheus-native scrapers parse them without rejection.
    //
    // `_sum` is derived from `p50 * sample_count` as a coarse approximation —
    // hdrhistogram's `mean()` would give a tighter value, but the extra lock
    // round-trip isn't worth it and Prometheus consumers typically only care
    // about `rate(_count)` anyway. `0` is emitted when the histogram is empty.
    emit_summary(
        &mut out,
        "laiath_ttft_milliseconds",
        "Time-to-first-token latency (ms)",
        hist.ttft_p50,
        hist.ttft_p95,
        hist.ttft_p99,
        hist.sample_count,
    );
    emit_summary(
        &mut out,
        "laiath_tpot_milliseconds",
        "Time-per-output-token latency (ms)",
        hist.tpot_p50,
        hist.tpot_p95,
        hist.tpot_p99,
        hist.sample_count,
    );
    emit_summary(
        &mut out,
        "laiath_prefill_milliseconds",
        "Prefill phase latency (ms)",
        hist.prefill_p50,
        hist.prefill_p95,
        hist.prefill_p99,
        hist.sample_count,
    );
    emit_summary(
        &mut out,
        "laiath_ttlt_milliseconds",
        "Time-to-last-token / end-to-end request latency (ms)",
        hist.ttlt_p50,
        hist.ttlt_p95,
        hist.ttlt_p99,
        hist.sample_count,
    );
    // ------- MS6 parity (issue #1470): real Prometheus histograms --------
    //
    // Additive to the `summary` (quantile=) metrics above, which remain for
    // existing consumers. These are genuine `histogram` type with cumulative
    // `_bucket{le=}` lines in seconds — matching vLLM's
    // `*_seconds_bucket` / SGLang's `*_seconds` histogram shape, so any
    // Prometheus-native tooling (recording rules, `histogram_quantile()`)
    // that expects real buckets rather than a pre-computed summary now
    // works against this surface. See `BucketHistogram` in `metrics.rs`.
    emit_histogram(&mut out, "laiath_prefill_seconds", "Prefill phase duration.", state.metrics.prefill_buckets());
    emit_histogram(
        &mut out,
        "laiath_request_latency_seconds",
        "End-to-end request latency (time-to-last-token: TTFT + decode wall time).",
        state.metrics.request_latency_buckets(),
    );
    if let Some(handles) = state.engine.get() {
        emit_histogram(&mut out, "laiath_ttft_seconds", "Time-to-first-token latency.", handles.engine_metrics.ttft_buckets());
        emit_histogram(&mut out, "laiath_itl_seconds", "Inter-token latency (decode wall time / output tokens).", handles.engine_metrics.itl_buckets());
    }

    emit_summary(
        &mut out,
        "laiath_tokens_per_second_per_request",
        "Per-request generation throughput (completion_tokens / decode wall time)",
        hist.tps_p50,
        hist.tps_p95,
        hist.tps_p99,
        hist.sample_count,
    );

    // Fake-result firewall marker (issue #155, feature prometheus-metrics-endpoint §3).
    // Carries run-specific byte count + counter totals so the regex cannot be
    // fabricated without actually serving a request against a live server.
    tracing::info!(
        target: "laiath::metrics",
        "served /v1/metrics content_length={} session_requests={} alltime_requests={}",
        out.len(), session.total_requests, alltime.total_requests,
    );

    let mut headers = HeaderMap::new();
    // Prometheus text format v0.0.4.
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    (StatusCode::OK, headers, out).into_response()
}

/// `GET /v1/stats` — dual-scope JSON.
pub async fn json_stats(State(state): State<AppState>) -> Json<StatsResponse> {
    // Issue #520: source the radix block SOLELY from the engine
    // snapshot (ADR-1 — never sum the api-side `cache_miss_count`).
    let radix_cache: RadixCacheStats =
        pull_engine_radix_snapshot(state.engine_root.as_ref()).into();
    let sysman_resp =
        crate::handlers::sysman::pull_status_for_stats(state.engine_root.as_ref());
    let offload_stats: OffloadStats =
        pull_engine_offload_snapshot(state.engine_root.as_ref()).into();
    // Token-level prefill reuse — api-side counters, OUTSIDE radix_cache
    // (ADR-1). replay / (replay + normal), div-by-zero-guarded.
    let radix_replay_tokens = state.metrics.prefill_radix_replay_tokens();
    let normal_chunk_tokens = state.metrics.prefill_normal_chunk_tokens();
    let prefill_denom = radix_replay_tokens + normal_chunk_tokens;
    let token_reuse_rate = if prefill_denom > 0 {
        radix_replay_tokens as f64 / prefill_denom as f64
    } else {
        0.0
    };
    let session_snapshot = state.metrics.snapshot_session();
    let alltime_snapshot = state.metrics.snapshot_alltime();
    // Issue #1470: windowed rate, not the old duration-summing computation
    // (see `ServerMetrics::system_tps_*_windowed` doc comment). Note this
    // shares its window state with the `/v1/metrics` Prometheus gauge, so
    // interleaved polling of both endpoints will each shrink the other's
    // window — acceptable for an observability gauge, unlike the previous
    // unconditional under-report.
    let system_tps_session = state.metrics.system_tps_session_windowed();
    let system_tps_alltime = state.metrics.system_tps_alltime_windowed();
    Json(StatsResponse {
        max_ctx: state.max_ctx,
        session: session_snapshot,
        alltime: alltime_snapshot,
        histograms: state.metrics.snapshot_histograms(),
        radix_cache,
        prefill: PrefillReuseStats {
            radix_replay_tokens,
            normal_chunk_tokens,
            token_reuse_rate,
        },
        sysman: SysmanStats {
            enabled: sysman_resp.enabled,
            initialised: sysman_resp.initialised,
        },
        offload_stats,
        system_tps_session,
        system_tps_alltime,
        saved_at: iso8601_utc_now(),
    })
}

/// `POST /v1/stats/reset-session` — zero session counters + histograms.
pub async fn reset_session_stats(State(state): State<AppState>) -> StatusCode {
    state.metrics.reset_session();
    StatusCode::NO_CONTENT
}

// ---------------------------------------------------------------------------
// Prometheus text helpers
// ---------------------------------------------------------------------------

/// Emit a Prometheus `gauge` metric (single unlabelled value).
/// `laiath_decisions_cache_*`: cumulative counters and current occupancy of the exact result cache.
fn emit_decisions_cache(out: &mut String, cache: &crate::decisions::cache::DecisionCache) {
    let st = &cache.stats();
    let counters: [(&str, &str, u64); 11] = [
        ("laiath_decisions_cache_hits_total", "Decision requests answered from the exact result cache (no engine job).", st.hits),
        ("laiath_decisions_cache_misses_total", "Cache-enabled decision requests that were not in the cache.", st.misses),
        ("laiath_decisions_cache_stores_total", "Decision answers stored in the exact result cache.", st.stores),
        ("laiath_decisions_cache_skipped_total", "Cache-enabled answers deliberately not stored (refusal, degraded answer, too large).", st.skipped),
        ("laiath_decisions_cache_evictions_total", "Entries pushed out by the entry or byte limit.", st.evictions),
        ("laiath_decisions_cache_expirations_total", "Entries dropped because their TTL ran out.", st.expirations),
        ("laiath_decisions_cache_flushed_total", "Entries removed by an explicit flush.", st.flushed),
        ("laiath_decisions_cache_coalesced_total", "Requests that waited for an identical in-flight request instead of computing (also counted as hits).", st.coalesced),
        ("laiath_decisions_cache_bypass_total", "Decision requests that did not use the cache (no cache object, or scope none).", st.bypass),
        ("laiath_decisions_cache_avoided_questions_total", "Questions answered from the cache that would otherwise have gone to the engine.", st.avoided_questions),
        ("laiath_decisions_cache_avoided_input_tokens_total", "Input tokens the engine did not have to process because of cache hits.", st.avoided_input_tokens),
    ];
    for (name, help, v) in counters {
        emit_counter(out, name, help, &[("process", v)]);
    }
    out.push_str("# HELP laiath_decisions_cache_degraded_total Requests that asked for the cache and were answered without it, by reason.\n");
    out.push_str("# TYPE laiath_decisions_cache_degraded_total counter\n");
    for (reason, v) in [("scope_unsupported", st.degraded_scope_unsupported), ("cache_disabled", st.degraded_cache_disabled), ("versions_missing", st.degraded_versions_missing)] {
        out.push_str(&format!("laiath_decisions_cache_degraded_total{{reason=\"{reason}\"}} {v}\n"));
    }
    for (name, help, h) in [
        ("laiath_decisions_cache_lookup_seconds", "Time of the first cache lookup of a cache-enabled request, hit or miss.", cache.lookup_latency()),
        ("laiath_decisions_cache_hit_seconds", "Time from arrival to a ready cached response, for requests answered from the cache.", cache.hit_latency()),
    ] {
        emit_histogram_cumulative(out, name, help, &h.cumulative_seconds(), h.sum_seconds(), h.count());
    }
    emit_gauge(out, "laiath_decisions_cache_entries", "Entries currently in the exact result cache.", st.entries);
    emit_gauge(out, "laiath_decisions_cache_bytes", "Bytes of stored answers currently in the exact result cache.", st.bytes);
}

fn emit_gauge(out: &mut String, name: &str, help: &str, value: u64) {
    out.push_str("# HELP ");
    out.push_str(name);
    out.push(' ');
    out.push_str(help);
    out.push('\n');
    out.push_str("# TYPE ");
    out.push_str(name);
    out.push_str(" gauge\n");
    out.push_str(name);
    out.push(' ');
    out.push_str(&value.to_string());
    out.push('\n');
}

/// Emit a Prometheus `gauge` family with a single custom label
/// (e.g. `tag=` or `pool=`). Used for per-tag VRAM gauges and
/// per-pool block-count gauges (PR-6 of unified-memory-tracking).
fn emit_gauge_labelled(
    out: &mut String,
    name: &str,
    help: &str,
    label_key: &str,
    values: &[(&str, u64)],
) {
    out.push_str("# HELP ");
    out.push_str(name);
    out.push(' ');
    out.push_str(help);
    out.push('\n');
    out.push_str("# TYPE ");
    out.push_str(name);
    out.push_str(" gauge\n");
    for (label_val, val) in values {
        out.push_str(name);
        out.push('{');
        out.push_str(label_key);
        out.push_str("=\"");
        out.push_str(label_val);
        out.push_str("\"} ");
        out.push_str(&val.to_string());
        out.push('\n');
    }
}

/// PR-5 of unified-memory-tracking: emit the three KV-block audit
/// counters (formerly documented at K-086, deleted with no replacement
/// during the H-KMA reorg -- see issue #1177) (`kv_block_alloc_total`, `kv_block_free_total`,
/// `kv_block_reclaim_total`).
///
/// These are aggregated from
/// `tracing::trace!(target = "laiath_cache::memory", event = ...)`
/// events by `MetricsLayer` (installed in `bin/laiath-api.rs` via
/// `init_logging(.., Some(metrics))`). Process-wide AtomicU64 counters —
/// no session/alltime split (the layer fires on every alloc/free
/// independent of request scope).
///
/// Extracted as a free function so the integration test can drive it
/// against a synthetic `ServerMetrics` without spinning up a full
/// `AppState`.
pub fn emit_kv_block_counters(out: &mut String, metrics: &ServerMetrics) {
    emit_counter(
        out,
        "kv_block_alloc_total",
        "Cumulative KV-pool block alloc events.",
        &[("process", metrics.kv_block_alloc_total())],
    );
    emit_counter(
        out,
        "kv_block_free_total",
        "Cumulative KV-pool block free events.",
        &[("process", metrics.kv_block_free_total())],
    );
    emit_counter(
        out,
        "kv_block_reclaim_total",
        "Cumulative KV blocks freed when ref_count_before == 1 (true reclaim).",
        &[("process", metrics.kv_block_reclaim_total())],
    );
}

/// Emit the decode-batching and prefill-radix-replay counters (see the
/// doc comments on `ServerMetrics::record_decode_batch` /
/// `record_prefill_chunk` in `metrics.rs` for what these mean and why they
/// exist — added after a multi-session concurrency investigation found
/// that request-level `decode_ms` timestamp overlap gives wrong answers to
/// "is decode actually batching across sessions").
///
/// `decode_mean_batch_size` is derived (`sum / total`) rather than stored,
/// so it is only meaningful once `decode_steps_total > 0`; reported as `0`
/// otherwise to avoid a division-by-zero NaN in the exposition text.
pub fn emit_decode_batching_counters(out: &mut String, metrics: &ServerMetrics) {
    let steps_total = metrics.decode_steps_total();
    let batch_size_sum = metrics.decode_batch_size_sum();
    let mean_batch_size = if steps_total > 0 {
        batch_size_sum as f64 / steps_total as f64
    } else {
        0.0
    };
    emit_counter(
        out,
        "decode_steps_total",
        "Cumulative decode/MTP-verify steps (one per batched_verify_n_sessions_m call).",
        &[("process", steps_total)],
    );
    emit_counter(
        out,
        "decode_steps_solo_total",
        "Subset of decode_steps_total where batch_size == 1 (genuinely unbatched decode).",
        &[("process", metrics.decode_steps_solo())],
    );
    out.push_str("# HELP decode_mean_batch_size decode_batch_size_sum / decode_steps_total \
                   since process start (>1 confirms real cross-session batching).\n");
    out.push_str("# TYPE decode_mean_batch_size gauge\n");
    out.push_str("decode_mean_batch_size{scope=\"process\"} ");
    out.push_str(&mean_batch_size.to_string());
    out.push('\n');
    emit_counter(
        out,
        "prefill_radix_replay_events_total",
        "Cumulative warm-radix-hit single-shot prefill replays.",
        &[("process", metrics.prefill_radix_replay_events())],
    );
    emit_counter(
        out,
        "prefill_radix_replay_tokens_total",
        "Cumulative tokens restored via warm-radix-hit single-shot replay.",
        &[("process", metrics.prefill_radix_replay_tokens())],
    );
    emit_counter(
        out,
        "prefill_normal_chunk_events_total",
        "Cumulative normal (non-radix) chunked-prefill events.",
        &[("process", metrics.prefill_normal_chunk_events())],
    );
    emit_counter(
        out,
        "prefill_normal_chunk_tokens_total",
        "Cumulative tokens prefilled via normal (non-radix) chunking.",
        &[("process", metrics.prefill_normal_chunk_tokens())],
    );
}

/// Issue #1417 S9: emit the vision prefix-cache observability counters
/// (see the doc comments on `ServerMetrics::record_vit_cache_lookup` /
/// `record_radix_image_guard_fired` for what these mean and why they
/// exist).
///
/// `vit_cache_hit_total` / `vit_cache_miss_total` are Track A's
/// process-level `VitOutputCache::get_or_reserve` consult outcome.
/// `radix_image_guard_fired_total` is Track B's S6 observability event —
/// the S10 R2R gate asserts it fires on turn 1 (an image's synthetic-id
/// segment first gets replayed) and then stops firing on later turns of
/// the same conversation.
pub fn emit_vision_prefix_cache_counters(out: &mut String, metrics: &ServerMetrics) {
    emit_counter(
        out,
        "vit_cache_hit_total",
        "Track-A process-level ViT-output-cache consults that hit.",
        &[("process", metrics.vit_cache_hit_total())],
    );
    emit_counter(
        out,
        "vit_cache_miss_total",
        "Track-A process-level ViT-output-cache consults that missed.",
        &[("process", metrics.vit_cache_miss_total())],
    );
    emit_counter(
        out,
        "radix_image_guard_fired_total",
        "Track-B S6 observability: a radix-hit replay window landed mid an \
         image's synthetic-id segment (expected to stop firing after turn 1).",
        &[("process", metrics.radix_image_guard_fired_total())],
    );
}

/// Capability degrade counter (plan C-9): one series per degraded id.
pub fn emit_capability_degraded_counters(out: &mut String, metrics: &ServerMetrics) {
    emit_counter_labelled(
        out,
        "laiath_capability_degraded_total",
        "Requests served through a correct but degraded fallback, per capability id.",
        "id",
        &metrics.capability_degraded_counts(),
    );
}

/// Issue #527: emit the four TurboQuant kernel counters via ABI snapshot.
///
/// Reads from the engine cdylib's `laiath_kernels::turboquant` statics via
/// the `engine_tq_metrics_snapshot` ABI verb. This resolves the cross-cdylib
/// static duplication that previously caused `/v1/metrics` to show zeros.
#[cfg(feature = "sycl")]
pub fn emit_tq_counters(out: &mut String, engine_root: Option<&laiath_engine_abi::EngineRootRef>) {
    let snap = pull_engine_tq_metrics(engine_root);
    emit_counter(
        out,
        "laiath_tq_compress_calls_total",
        "Cumulative TurboQuant compress kernel invocations (paged + flat).",
        &[("process", snap.compress_calls)],
    );
    emit_counter(
        out,
        "laiath_tq_decompress_calls_total",
        "Cumulative TurboQuant decompress/fused-SDP kernel invocations.",
        &[("process", snap.decompress_calls)],
    );
    emit_counter(
        out,
        "laiath_tq_compress_tokens_total",
        "Cumulative tokens compressed by TurboQuant (KV write path).",
        &[("process", snap.compress_tokens)],
    );
    emit_counter(
        out,
        "laiath_tq_decompress_tokens_total",
        "Cumulative tokens decompressed by TurboQuant (KV read path).",
        &[("process", snap.decompress_tokens)],
    );
    emit_counter(
        out,
        "laiath_tq_compress_ns_total",
        "Cumulative nanoseconds in TQ compress kernels (trace-gated; 0 unless LAIATH_TRACE_KERNELS=1).",
        &[("process", snap.compress_ns)],
    );
    emit_counter(
        out,
        "laiath_tq_decompress_ns_total",
        "Cumulative nanoseconds in TQ decompress kernels (trace-gated; 0 unless LAIATH_TRACE_KERNELS=1).",
        &[("process", snap.decompress_ns)],
    );
    // kv_format gauge: inferred from TQ kernel activity.
    let format_label = if snap.compress_calls > 0 { "turboquant_k3v4" } else { "bf16" };
    emit_gauge_labelled(
        out,
        "laiath_kv_format",
        "Active KV cache format (inferred from TQ kernel activity).",
        "format",
        &[(format_label, 1)],
    );
}

/// Non-sycl fallback: emit zero-valued TQ counters (no engine to query).
#[cfg(not(feature = "sycl"))]
pub fn emit_tq_counters(out: &mut String, _engine_root: Option<&laiath_engine_abi::EngineRootRef>) {
    emit_counter(out, "laiath_tq_compress_calls_total", "Cumulative TurboQuant compress kernel invocations (paged + flat).", &[("process", 0)]);
    emit_counter(out, "laiath_tq_decompress_calls_total", "Cumulative TurboQuant decompress/fused-SDP kernel invocations.", &[("process", 0)]);
    emit_counter(out, "laiath_tq_compress_tokens_total", "Cumulative tokens compressed by TurboQuant (KV write path).", &[("process", 0)]);
    emit_counter(out, "laiath_tq_decompress_tokens_total", "Cumulative tokens decompressed by TurboQuant (KV read path).", &[("process", 0)]);
    emit_counter(out, "laiath_tq_compress_ns_total", "Cumulative nanoseconds in TQ compress kernels (trace-gated; 0 unless LAIATH_TRACE_KERNELS=1).", &[("process", 0)]);
    emit_counter(out, "laiath_tq_decompress_ns_total", "Cumulative nanoseconds in TQ decompress kernels (trace-gated; 0 unless LAIATH_TRACE_KERNELS=1).", &[("process", 0)]);
    emit_gauge_labelled(out, "laiath_kv_format", "Active KV cache format (inferred from TQ kernel activity).", "format", &[("bf16", 1)]);
}

/// PR-6 of unified-memory-tracking: emit the 18 per-tag VRAM gauges
/// (`{current, peak, live_allocs}` × 6 tags).
///
/// Consumes a `RVramSnapshot` pulled from the engine via ABI v0.5
/// `engine_vram_snapshot` (see `pull_engine_vram_snapshot`). Per-tag
/// rows are in `Tag::ALL` declaration order — the same order the
/// engine-side `vram_tracker::snapshot_by_tag()` returns.
///
/// Extracted as a separate function so the integration test can drive
/// it without a full `AppState` — the test constructs an
/// `RVramSnapshot` literal directly.
#[cfg(feature = "sycl")]
pub fn emit_per_tag_vram_gauges(
    out: &mut String,
    snap: &laiath_engine_abi::RVramSnapshot,
) {
    use laiath_kernels::vram_tracker::Tag;
    // Build three label-value vecs (one per gauge family). Order is
    // pinned to Tag::ALL so the output is deterministic and Grafana
    // panels can rely on the row ordering.
    let mut current: Vec<(&str, u64)> = Vec::with_capacity(6);
    let mut peak: Vec<(&str, u64)> = Vec::with_capacity(6);
    let mut live: Vec<(&str, u64)> = Vec::with_capacity(6);
    for (i, entry) in snap.per_tag.iter().enumerate() {
        let label = Tag::ALL[i].as_str();
        current.push((label, entry.current_bytes));
        peak.push((label, entry.peak_bytes));
        live.push((label, entry.live_allocs));
    }
    emit_gauge_labelled(
        out,
        "laiath_vram_bytes_tagged",
        "Currently allocated USM bytes by tag.",
        "tag",
        &current,
    );
    emit_gauge_labelled(
        out,
        "laiath_peak_vram_bytes_tagged",
        "Peak USM bytes since process start (or last reset_peak) by tag.",
        "tag",
        &peak,
    );
    emit_gauge_labelled(
        out,
        "laiath_vram_live_allocs_tagged",
        "Live allocations count by tag.",
        "tag",
        &live,
    );
}

/// ABI v0.6: emit the 7 host-pinned metrics (always-on, NOT sycl-gated).
///
/// 3 gauges + 4 counters:
/// - `laiath_host_pinned_bytes`             gauge
/// - `laiath_peak_host_pinned_bytes`        gauge
/// - `laiath_host_pinned_live_allocs`       gauge
/// - `laiath_host_pinned_alloc_bytes_total` counter
/// - `laiath_host_pinned_free_bytes_total`  counter
/// - `laiath_host_pinned_alloc_events_total` counter
/// - `laiath_host_pinned_free_events_total`  counter
///
/// host_pinned is tracked regardless of the sycl feature (it's host RAM
/// tagged for GPU DMA, not GPU VRAM). The snapshot fields are populated by
/// the engine producer when sycl is active; the api falls back to zeros
/// when the engine is not loaded or not sycl-built — consistent with the
/// existing "no data" convention for unloaded engines.
pub fn emit_host_pinned_metrics(
    out: &mut String,
    snap: &laiath_engine_abi::RVramSnapshot,
) {
    emit_gauge(
        out,
        "laiath_host_pinned_bytes",
        "Currently tracked pinned-host bytes (sycl::malloc_host, GPU DMA mapped).",
        snap.host_pinned_current_bytes,
    );
    emit_gauge(
        out,
        "laiath_peak_host_pinned_bytes",
        "Peak tracked pinned-host bytes since process start (or last reset_peak).",
        snap.host_pinned_peak_bytes,
    );
    emit_gauge(
        out,
        "laiath_host_pinned_live_allocs",
        "Live pinned-host allocation count.",
        snap.host_pinned_live_allocs,
    );
    emit_counter(
        out,
        "laiath_host_pinned_alloc_bytes_total",
        "Lifetime cumulative pinned-host bytes allocated.",
        &[("process", snap.host_pinned_cum_alloc_bytes)],
    );
    emit_counter(
        out,
        "laiath_host_pinned_free_bytes_total",
        "Lifetime cumulative pinned-host bytes freed.",
        &[("process", snap.host_pinned_cum_free_bytes)],
    );
    emit_counter(
        out,
        "laiath_host_pinned_alloc_events_total",
        "Lifetime cumulative pinned-host alloc invocations.",
        &[("process", snap.host_pinned_alloc_events)],
    );
    emit_counter(
        out,
        "laiath_host_pinned_free_events_total",
        "Lifetime cumulative pinned-host free invocations.",
        &[("process", snap.host_pinned_free_events)],
    );
}

/// ABI v0.6: emit the 12 per-tag cumulative byte counter lines
/// (2 families × 6 tags, sycl-gated).
///
/// - `laiath_vram_alloc_bytes_total{tag=...}` counter
/// - `laiath_vram_free_bytes_total{tag=...}` counter
#[cfg(feature = "sycl")]
pub fn emit_per_tag_vram_cumulative_bytes(
    out: &mut String,
    snap: &laiath_engine_abi::RVramSnapshot,
) {
    use laiath_kernels::vram_tracker::Tag;
    let mut alloc_vals: Vec<(&str, u64)> = Vec::with_capacity(6);
    let mut free_vals: Vec<(&str, u64)> = Vec::with_capacity(6);
    for (i, entry) in snap.per_tag.iter().enumerate() {
        let label = Tag::ALL[i].as_str();
        alloc_vals.push((label, entry.cum_alloc_bytes));
        free_vals.push((label, entry.cum_free_bytes));
    }
    emit_counter_labelled(
        out,
        "laiath_vram_alloc_bytes_total",
        "Lifetime cumulative USM bytes allocated by tag.",
        "tag",
        &alloc_vals,
    );
    emit_counter_labelled(
        out,
        "laiath_vram_free_bytes_total",
        "Lifetime cumulative USM bytes freed by tag.",
        "tag",
        &free_vals,
    );
}

/// ABI v0.6: emit the 12 per-tag cumulative event counter lines
/// (2 families × 6 tags, sycl-gated).
///
/// - `laiath_vram_alloc_events_total{tag=...}` counter
/// - `laiath_vram_free_events_total{tag=...}` counter
#[cfg(feature = "sycl")]
pub fn emit_per_tag_vram_cumulative_events(
    out: &mut String,
    snap: &laiath_engine_abi::RVramSnapshot,
) {
    use laiath_kernels::vram_tracker::Tag;
    let mut alloc_vals: Vec<(&str, u64)> = Vec::with_capacity(6);
    let mut free_vals: Vec<(&str, u64)> = Vec::with_capacity(6);
    for (i, entry) in snap.per_tag.iter().enumerate() {
        let label = Tag::ALL[i].as_str();
        alloc_vals.push((label, entry.alloc_events));
        free_vals.push((label, entry.free_events));
    }
    emit_counter_labelled(
        out,
        "laiath_vram_alloc_events_total",
        "Lifetime cumulative alloc invocations by tag.",
        "tag",
        &alloc_vals,
    );
    emit_counter_labelled(
        out,
        "laiath_vram_free_events_total",
        "Lifetime cumulative free invocations by tag.",
        "tag",
        &free_vals,
    );
}

/// Pull the engine-side `vram_tracker` snapshot via the ABI v0.5
/// `engine_vram_snapshot` verb. Returns a default (zero-filled)
/// snapshot when the engine is not loaded (unit tests, in-process
/// fallback mode) — that matches the legacy "nothing recorded yet"
/// signal so downstream consumers don't get misleading numbers.
///
/// A failed ABI call (e.g. engine internal panic) is logged at WARN
/// and the default snapshot is returned; the metrics endpoint stays
/// available to scrapers.
#[cfg(feature = "sycl")]
pub fn pull_engine_vram_snapshot(
    engine_root: Option<&laiath_engine_abi::EngineRootRef>,
) -> laiath_engine_abi::RVramSnapshot {
    let Some(root) = engine_root else {
        return laiath_engine_abi::RVramSnapshot::default();
    };
    let f = root.engine_vram_snapshot();
    match f() {
        abi_stable::std_types::RResult::ROk(snap) => snap,
        abi_stable::std_types::RResult::RErr(e) => {
            tracing::warn!(
                error = %e.message,
                "engine_vram_snapshot failed; metrics surface returning zero snapshot",
            );
            laiath_engine_abi::RVramSnapshot::default()
        }
    }
}

/// Pull the engine-resolved `moe_offload` object from the engine's
/// `engine_debug_dump` JSON payload (no ABI layout change; the payload is
/// schemaless by design). `None` when the engine is not loaded, the call
/// fails, or the payload carries no `moe_offload` (e.g. before engine init).
pub fn pull_engine_moe_offload(
    engine_root: Option<&laiath_engine_abi::EngineRootRef>,
) -> Option<serde_json::Value> {
    let root = engine_root?;
    let f = root.engine_debug_dump();
    match f(0) {
        abi_stable::std_types::RResult::ROk(dump) => {
            let v: serde_json::Value = serde_json::from_str(dump.payload_json.as_str()).ok()?;
            v.get("moe_offload").cloned()
        }
        abi_stable::std_types::RResult::RErr(e) => {
            tracing::warn!(error = %e.message, "engine_debug_dump failed; moe_offload metrics omitted");
            None
        }
    }
}

/// Render the engine-resolved `moe_offload` object
/// (`enabled`, `source`, `reason`, `substitution`, `prefill_arena`, and the
/// optional `smoe_subs` / `host_demand` counters) as Prometheus gauges,
/// then the optional `stream` object through [`emit_moe_stream`].
pub fn emit_moe_offload(out: &mut String, mo: &serde_json::Value) {
    let flag = |k: &str| mo.get(k).and_then(|v| v.as_bool()).unwrap_or(false) as u64;
    let text = |k: &str| mo.get(k).and_then(|v| v.as_str()).unwrap_or("unknown").to_string();
    emit_gauge(
        out,
        "laiath_moe_offload_enabled",
        "Engine-resolved SSD/host MoE expert offload (1 = on)",
        flag("enabled"),
    );
    emit_gauge(
        out,
        "laiath_moe_offload_substitution",
        "Engine-resolved SMOE device substitution (1 = on)",
        flag("substitution"),
    );
    emit_gauge(
        out,
        "laiath_moe_offload_prefill_arena",
        "Engine-resolved SMOE prefill arena (1 = on)",
        flag("prefill_arena"),
    );
    let (source, reason) = (text("source"), text("reason"));
    out.push_str("# HELP laiath_moe_offload_info Engine-resolved offload decision source and reason\n");
    out.push_str("# TYPE laiath_moe_offload_info gauge\n");
    out.push_str(&format!(
        "laiath_moe_offload_info{{source=\"{source}\",reason=\"{reason}\"}} 1\n"
    ));
    for (key, help) in [
        ("smoe_subs", "SMOE substitutions returned by the engine"),
        ("host_demand", "Host-tier expert demand loads"),
        ("decode_read_bytes", "Bytes read from the expert store by per-expert reads (read_expert_combined_into: decode / verify misses, and dGPU tiered prefill misses)"),
        ("prefill_read_bytes", "Bytes read from the expert store by whole-layer prefill reads"),
    ] {
        if let Some(n) = mo.get(key).and_then(|v| v.as_u64()) {
            emit_gauge(out, &format!("laiath_moe_offload_{key}"), help, n);
        }
    }
    if let Some(pf) = mo.get("prefetch").filter(|p| p.is_object()) {
        emit_gauge(
            out,
            "laiath_moe_offload_prefetch_enabled",
            "dGPU table expert prefetch overlay live (1 = on)",
            pf.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false) as u64,
        );
        for (key, help) in [
            ("issued", "Prefetch stages issued"),
            ("useful", "Prefetched slots consumed by a host read"),
            ("late", "Prefetch matches still pending at read (lower bound)"),
            ("wasted", "Prefetched slots never consumed"),
            ("bytes", "Bytes staged by prefetch"),
        ] {
            let n = pf.get(key).and_then(|v| v.as_u64()).unwrap_or(0);
            emit_gauge(out, &format!("laiath_moe_offload_prefetch_{key}"), help, n);
        }
    }
    if let Some(st) = mo.get("stream").filter(|s| s.is_object()) {
        emit_moe_stream(out, st);
    }
}

/// `(stream group, family, type, help, [(line field, label set)])` of the
/// `stream` families whose samples are one scalar line field each.
type MoeStreamFamily = (&'static str, &'static str, &'static str, &'static str, &'static [(&'static str, &'static str)]);

const MOE_STREAM_FAMILIES: &[MoeStreamFamily] = &[
    ("tiers", "laiath_moe_tier_lookups_total", "counter", "Expert lookups by the tier that served them",
        &[("vram_hits", "source=\"vram\""), ("host_hits", "source=\"host\""), ("ssd_reads", "source=\"ssd\"")]),
    ("tiers", "laiath_moe_tier_ssd_rereads_total", "counter", "SSD reads of an expert already read before", &[("ssd_rereads", "")]),
    ("tiers", "laiath_moe_tier_copy_bytes_total", "counter", "Expert bytes copied between host and device",
        &[("h2d_bytes", "dir=\"h2d\""), ("d2h_bytes", "dir=\"d2h\"")]),
    ("tiers", "laiath_moe_tier_demotions_total", "counter", "Experts paged out of VRAM to the host tier", &[("demotions", "")]),
    ("tiers", "laiath_moe_tier_host_drops_total", "counter", "Experts dropped from the host tier", &[("host_drops", "")]),
    ("tiers", "laiath_moe_tier_occupancy", "gauge", "Experts held per tier",
        &[("vram_used", "tier=\"vram\""), ("host_used", "tier=\"host\"")]),
    ("tiers", "laiath_moe_tier_distinct_cached", "gauge", "Distinct experts cached in VRAM or host", &[("distinct_cached", "")]),
    ("tiers", "laiath_moe_tier_accounting_ok", "gauge", "Tier occupancy accounting check (1 = consistent)", &[("accounting_ok", "")]),
    ("paging", "laiath_moe_tier_ssd_read_seconds_total", "counter", "Time spent reading experts from SSD", &[("ssd_read_us", "")]),
    ("paging", "laiath_moe_page_ins_open_forward", "gauge", "Page-ins of the forward still open", &[("fwd_open", "")]),
    ("hot", "laiath_moe_reuse_episodes", "gauge", "Expert residency episodes by number of uses",
        &[
            ("b1", "state=\"closed\",uses=\"1\""), ("b2", "state=\"closed\",uses=\"2\""),
            ("b3", "state=\"closed\",uses=\"3\""), ("b4", "state=\"closed\",uses=\"4\""),
            ("b5_8", "state=\"closed\",uses=\"5_8\""), ("b9p", "state=\"closed\",uses=\"9p\""),
            ("o1", "state=\"open\",uses=\"1\""), ("o2", "state=\"open\",uses=\"2\""),
            ("o3", "state=\"open\",uses=\"3\""), ("o4", "state=\"open\",uses=\"4\""),
            ("o5_8", "state=\"open\",uses=\"5_8\""), ("o9p", "state=\"open\",uses=\"9p\""),
        ]),
    ("hot", "laiath_moe_reuse_gap_total", "counter", "Expert reuses by forward gap since the previous use",
        &[("gap1", "gap=\"1\""), ("gap2_4", "gap=\"2_4\""), ("gap5_16", "gap=\"5_16\""), ("gap17_64", "gap=\"17_64\""), ("gap65p", "gap=\"65p\"")]),
    ("hot", "laiath_moe_reuse_closed_total", "counter", "Closed residency episodes by the tier the expert came from",
        &[("closed_host", "from=\"host\""), ("closed_ssd", "from=\"ssd\"")]),
    ("hot", "laiath_moe_hot_gate_promotions_total", "counter", "Experts promoted by the hot gate", &[("gate_promotions", "")]),
    ("cpu", "laiath_moe_cpu_experts_total", "counter", "Experts computed by device",
        &[("experts_cpu", "device=\"cpu\""), ("experts_gpu", "device=\"gpu\"")]),
    ("cpu", "laiath_moe_cpu_windows_total", "counter", "CPU expert windows", &[("windows", "")]),
    ("cpu", "laiath_moe_cpu_combines_total", "counter", "CPU result combines", &[("combines", "")]),
    ("cpu", "laiath_moe_cpu_combine_skipped_total", "counter", "CPU result combines skipped", &[("combine_skipped", "")]),
    ("cpu", "laiath_moe_cpu_join_timeouts_total", "counter", "CPU worker join timeouts", &[("join_timeouts", "")]),
    ("cpu", "laiath_moe_cpu_abandoned_total", "counter", "CPU windows abandoned", &[("abandoned", "")]),
    ("cpu", "laiath_moe_cpu_us_per_expert_median", "gauge", "Median CPU microseconds per expert", &[("cpu_us_med", "")]),
    ("bubble", "laiath_moe_bubble_calls_total", "counter", "Host-side expert bubble calls", &[("calls", "")]),
    ("bubble", "laiath_moe_bubble_rows_total", "counter", "Rows handled by the expert bubble", &[("rows", "")]),
    ("bubble", "laiath_moe_bubble_d2h_wait_seconds_total", "counter", "Bubble time waiting for device-to-host data", &[("d2h_wait_us", "")]),
    ("bubble", "laiath_moe_bubble_host_seconds_total", "counter", "Bubble time on the host", &[("host_us", "")]),
];

/// One `stream` family; `samples` are `(label set, value)`. No samples, no family.
fn emit_moe_family(out: &mut String, name: &str, kind: &str, help: &str, samples: &[(String, String)]) {
    if samples.is_empty() {
        return;
    }
    out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} {kind}\n"));
    for (labels, value) in samples {
        if labels.is_empty() {
            out.push_str(&format!("{name} {value}\n"));
        } else {
            out.push_str(&format!("{name}{{{labels}}} {value}\n"));
        }
    }
}

/// A comma-list line field: an array, or a plain number for a one-item list.
fn moe_stream_list(group: &serde_json::Value, key: &str) -> Vec<u64> {
    match group.get(key) {
        Some(serde_json::Value::Array(a)) => a.iter().filter_map(|v| v.as_u64()).collect(),
        Some(v) => v.as_u64().into_iter().collect(),
        None => Vec::new(),
    }
}

/// Render `moe_offload.stream`: the engine's last published counter lines,
/// parsed into `tiers` / `paging` / `hot` / `cpu` / `bubble` objects. All
/// counters are cumulative since server start. A missing group or field, or a
/// non-numeric value (`na`, `none`, `off`), emits no sample. `*_us` fields of
/// `*_seconds_total` families are rendered in seconds.
pub fn emit_moe_stream(out: &mut String, st: &serde_json::Value) {
    for &(group, name, kind, help, fields) in MOE_STREAM_FAMILIES {
        let Some(g) = st.get(group) else { continue };
        let samples: Vec<(String, String)> = fields
            .iter()
            .filter_map(|&(field, labels)| {
                let v = g.get(field).filter(|v| v.is_number())?;
                let value = if name.ends_with("_seconds_total") {
                    (v.as_f64()? / 1e6).to_string()
                } else {
                    v.to_string()
                };
                Some((labels.to_string(), value))
            })
            .collect();
        emit_moe_family(out, name, kind, help, &samples);
    }
    if let Some(p) = st.get("paging") {
        emit_moe_page_in_histogram(out, p);
        let mut samples = Vec::new();
        for (field, source) in [("layer_host", "host"), ("layer_ssd", "ssd")] {
            for (layer, n) in moe_stream_list(p, field).into_iter().enumerate() {
                samples.push((format!("layer=\"{layer}\",source=\"{source}\""), n.to_string()));
            }
        }
        emit_moe_family(out, "laiath_moe_layer_page_ins_total", "counter", "Expert page-ins per layer by source", &samples);
    }
    // `rows_hist` is `rows:count,...`.
    if let Some(hist) = st.get("cpu").and_then(|c| c.get("rows_hist")).and_then(|v| v.as_str()) {
        let samples: Vec<(String, String)> = hist
            .split(',')
            .filter_map(|item| {
                let (rows, count) = item.split_once(':')?;
                let (rows, count) = (rows.parse::<u64>().ok()?, count.parse::<u64>().ok()?);
                Some((format!("rows=\"{rows}\""), count.to_string()))
            })
            .collect();
        emit_moe_family(out, "laiath_moe_cpu_rows_windows_total", "counter", "CPU expert windows by row count", &samples);
    }
}

/// `laiath_moe_page_ins_per_forward`: the engine's eight per-bucket counts of
/// closed forwards as a cumulative Prometheus histogram.
fn emit_moe_page_in_histogram(out: &mut String, paging: &serde_json::Value) {
    const LE: [&str; 8] = ["0", "4", "16", "32", "64", "128", "256", "+Inf"];
    let buckets = moe_stream_list(paging, "fwd_hist");
    let field = |k: &str| paging.get(k).and_then(|v| v.as_u64());
    let (Some(sum), Some(count)) = (field("fwd_page_ins"), field("fwds")) else { return };
    if buckets.len() != LE.len() {
        return;
    }
    let name = "laiath_moe_page_ins_per_forward";
    out.push_str(&format!("# HELP {name} Expert page-ins per closed forward\n# TYPE {name} histogram\n"));
    let mut cumulative = 0u64;
    for (le, n) in LE.iter().zip(buckets) {
        cumulative += n;
        out.push_str(&format!("{name}_bucket{{le=\"{le}\"}} {cumulative}\n"));
    }
    out.push_str(&format!("{name}_sum {sum}\n{name}_count {count}\n"));
}

/// Pull the engine-side TurboQuant kernel counters via the ABI v0.8
/// `engine_tq_metrics_snapshot` verb. Returns a default (zero-filled)
/// snapshot when the engine is not loaded or the ABI call fails.
#[cfg(feature = "sycl")]
fn pull_engine_tq_metrics(
    engine_root: Option<&laiath_engine_abi::EngineRootRef>,
) -> laiath_engine_abi::RTqMetricsSnapshot {
    let Some(root) = engine_root else {
        return laiath_engine_abi::RTqMetricsSnapshot::default();
    };
    let f = root.engine_tq_metrics_snapshot();
    match f() {
        abi_stable::std_types::RResult::ROk(snap) => snap,
        abi_stable::std_types::RResult::RErr(e) => {
            tracing::warn!(
                error = %e.message,
                "engine_tq_metrics_snapshot failed; returning zero",
            );
            laiath_engine_abi::RTqMetricsSnapshot::default()
        }
    }
}

/// Pull the engine-side `RadixTree` metrics snapshot via the ABI v0.9
/// `engine_radix_snapshot` verb (issue #520). Returns a default
/// (all-zero) snapshot when the engine is not loaded (unit tests /
/// pre-init) or the radix backend is Flat — matching the "no data"
/// convention so consumers see zeros rather than misleading numbers.
///
/// Deliberately NOT `#[cfg(feature = "sycl")]`-gated (T-03): the radix
/// tree is a host-side data structure independent of the GPU kernels, so
/// the verb is on `EngineRootRef` in any build and the `/v1/stats`
/// `radix_cache` block must be present in non-sycl CI too.
///
/// A failed ABI call is logged at WARN and the default snapshot returned.
pub fn pull_engine_radix_snapshot(
    engine_root: Option<&laiath_engine_abi::EngineRootRef>,
) -> laiath_engine_abi::RRadixSnapshot {
    let Some(root) = engine_root else {
        return laiath_engine_abi::RRadixSnapshot::default();
    };
    let f = root.engine_radix_snapshot();
    match f() {
        abi_stable::std_types::RResult::ROk(snap) => snap,
        abi_stable::std_types::RResult::RErr(e) => {
            tracing::warn!(
                error = %e.message,
                "engine_radix_snapshot failed; /v1/stats radix_cache returning zero snapshot",
            );
            laiath_engine_abi::RRadixSnapshot::default()
        }
    }
}

/// Pull the engine-side scheduler / KV block-pool occupancy snapshot via
/// the ABI v0.23 `engine_scheduler_snapshot` verb (issue #1470, MS6
/// metrics-parity). Returns a default (all-zero) snapshot when the engine
/// is not loaded (unit tests / pre-init) — matching the "no data"
/// convention used by every other `pull_engine_*_snapshot` helper here.
///
/// Deliberately NOT `#[cfg(feature = "sycl")]`-gated, same rationale as
/// `pull_engine_radix_snapshot`: the scheduler is a host-side data
/// structure independent of GPU kernels.
///
/// A failed ABI call is logged at WARN and the default snapshot returned.
pub fn pull_engine_scheduler_snapshot(
    engine_root: Option<&laiath_engine_abi::EngineRootRef>,
) -> laiath_engine_abi::RSchedulerSnapshot {
    let Some(root) = engine_root else {
        return laiath_engine_abi::RSchedulerSnapshot::default();
    };
    let f = root.engine_scheduler_snapshot();
    match f() {
        abi_stable::std_types::RResult::ROk(snap) => snap,
        abi_stable::std_types::RResult::RErr(e) => {
            tracing::warn!(
                error = %e.message,
                "engine_scheduler_snapshot failed; /v1/metrics scheduler gauges returning zero snapshot",
            );
            laiath_engine_abi::RSchedulerSnapshot::default()
        }
    }
}

/// PR-6 of unified-memory-tracking: emit `laiath_host_rss_bytes` +
/// `laiath_peak_host_rss_bytes` gauges. The peak is process-lifetime,
/// kept in the `PEAK_HOST_RSS` atomic so Linux (which has no native
/// `peak_working_set_size`) and Windows behave uniformly. When the
/// platform doesn't support RSS reads (`read_host_rss_bytes` returns
/// `None`), neither gauge is emitted — Prometheus scrapers treat the
/// missing series as "no data".
///
/// Extracted as a separate function so the integration test can
/// drive it without a full `AppState`.
pub fn emit_host_rss_gauges(out: &mut String) {
    if let Some(rss) = host_rss::read_host_rss_bytes() {
        let prev = PEAK_HOST_RSS.fetch_max(rss, Ordering::Relaxed);
        let peak = prev.max(rss);
        emit_gauge(
            out,
            "laiath_host_rss_bytes",
            "Process resident set size (host memory) in bytes.",
            rss,
        );
        emit_gauge(
            out,
            "laiath_peak_host_rss_bytes",
            "Peak process resident set size observed since process start.",
            peak,
        );
    }
}

/// Emit a Prometheus `counter` with a single custom label (e.g. `kind=`).
/// Used by metrics where the label is a closed, low-cardinality enum (K-084 (cache-observability — deleted, no replacement, issue #1177) §7.3).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn emit_counter_labelled(
    out: &mut String,
    name: &str,
    help: &str,
    label_key: &str,
    values: &[(&str, u64)],
) {
    out.push_str("# HELP ");
    out.push_str(name);
    out.push(' ');
    out.push_str(help);
    out.push('\n');
    out.push_str("# TYPE ");
    out.push_str(name);
    out.push_str(" counter\n");
    for (label_val, val) in values {
        out.push_str(name);
        out.push('{');
        out.push_str(label_key);
        out.push_str("=\"");
        out.push_str(label_val);
        out.push_str("\"} ");
        out.push_str(&val.to_string());
        out.push('\n');
    }
}

/// `f64`-valued sibling of `emit_gauge_labelled`, for windowed rates and
/// other gauges that aren't naturally integers (e.g. `laiath_system_tokens_per_second`).
fn emit_gauge_labelled_f64(
    out: &mut String,
    name: &str,
    help: &str,
    label_key: &str,
    values: &[(&str, f64)],
) {
    out.push_str("# HELP ");
    out.push_str(name);
    out.push(' ');
    out.push_str(help);
    out.push('\n');
    out.push_str("# TYPE ");
    out.push_str(name);
    out.push_str(" gauge\n");
    for (label_val, val) in values {
        out.push_str(name);
        out.push('{');
        out.push_str(label_key);
        out.push_str("=\"");
        out.push_str(label_val);
        out.push_str("\"} ");
        out.push_str(&val.to_string());
        out.push('\n');
    }
}

fn emit_counter(out: &mut String, name: &str, help: &str, scoped: &[(&str, u64)]) {
    out.push_str("# HELP ");
    out.push_str(name);
    out.push(' ');
    out.push_str(help);
    out.push('\n');
    out.push_str("# TYPE ");
    out.push_str(name);
    out.push_str(" counter\n");
    for (scope, val) in scoped {
        out.push_str(name);
        out.push_str("{scope=\"");
        out.push_str(scope);
        out.push_str("\"} ");
        out.push_str(&val.to_string());
        out.push('\n');
    }
}

/// Emit a real Prometheus `histogram` metric family from a `BucketHistogram`
/// (issue #1470 / MS6 parity): cumulative `_bucket{le=}` lines in ascending
/// boundary order, a final `_bucket{le="+Inf"}` equal to `_count`, `_count`,
/// and an exact `_sum` (unlike `emit_summary`'s `p50 * count` approximation —
/// `BucketHistogram` tracks the real sum directly).
fn emit_histogram(out: &mut String, name: &str, help: &str, hist: &BucketHistogram) {
    emit_histogram_cumulative(out, name, help, &hist.cumulative_counts_seconds(), hist.sum_seconds(), hist.count());
}

/// Same exposition as `emit_histogram`, but from raw `(le_seconds,
/// cumulative_count)` pairs rather than a `BucketHistogram` — used for
/// histograms sourced from an engine-side ABI snapshot (e.g. `queue_time`,
/// which is computed inside the engine cdylib's `SchedulerMetrics`, not a
/// `laiath-api`-owned `BucketHistogram`).
fn emit_histogram_cumulative(
    out: &mut String,
    name: &str,
    help: &str,
    cumulative_counts: &[(f64, u64)],
    sum_seconds: f64,
    count: u64,
) {
    out.push_str("# HELP ");
    out.push_str(name);
    out.push(' ');
    out.push_str(help);
    out.push('\n');
    out.push_str("# TYPE ");
    out.push_str(name);
    out.push_str(" histogram\n");
    for &(le, cumulative) in cumulative_counts {
        out.push_str(name);
        out.push_str("_bucket{le=\"");
        out.push_str(&le.to_string());
        out.push_str("\"} ");
        out.push_str(&cumulative.to_string());
        out.push('\n');
    }
    out.push_str(name);
    out.push_str("_bucket{le=\"+Inf\"} ");
    out.push_str(&count.to_string());
    out.push('\n');
    out.push_str(name);
    out.push_str("_sum ");
    out.push_str(&sum_seconds.to_string());
    out.push('\n');
    out.push_str(name);
    out.push_str("_count ");
    out.push_str(&count.to_string());
    out.push('\n');
}

/// Request priority scheduling metrics (plan.md section 6.2). Fed only from the
/// engine's `RSchedulerSnapshot`; never from a `ServerMetrics` recorder.
fn emit_priority_scheduler_metrics(out: &mut String, snap: &laiath_engine_abi::RSchedulerSnapshot) {
    emit_counter_labelled(
        out,
        "laiath_scheduler_preemptions_total",
        "Running requests preempted for a higher-priority request, by reason.",
        "reason",
        &[("slot", snap.preemptions_slot_total), ("kv", snap.preemptions_kv_total)],
    );

    // Per-request preemption count: exclusive buckets for 0,1,2,3,4,>=5.
    {
        let name = "laiath_scheduler_request_preemptions";
        let mut running = 0u64;
        let sum = snap.request_preemptions_sum;
        out.push_str(&format!("# HELP {name} Preemptions suffered per request, observed at request removal.\n"));
        out.push_str(&format!("# TYPE {name} histogram\n"));
        for (i, &c) in snap.request_preemptions_bucket_counts.iter().enumerate() {
            running += c;
            if i < 5 {
                out.push_str(&format!("{name}_bucket{{le=\"{i}\"}} {running}\n"));
            }
        }
        out.push_str(&format!("{name}_bucket{{le=\"+Inf\"}} {running}\n"));
        out.push_str(&format!("{name}_sum {sum}\n"));
        out.push_str(&format!("{name}_count {running}\n"));
    }

    out.push_str("# HELP laiath_scheduler_resume_replayed_tokens_total Tokens replayed when resuming preempted requests.\n");
    out.push_str("# TYPE laiath_scheduler_resume_replayed_tokens_total counter\n");
    out.push_str(&format!("laiath_scheduler_resume_replayed_tokens_total {}\n", snap.resume_replayed_tokens_total));

    emit_counter_labelled(
        out,
        "laiath_scheduler_resume_total",
        "Resumes of preempted requests, by restore tier.",
        "tier",
        &[
            ("device", snap.resume_tier_counts[0]),
            ("host", snap.resume_tier_counts[1]),
            ("disk", snap.resume_tier_counts[2]),
            ("recompute", snap.resume_tier_counts[3]),
        ],
    );

    out.push_str("# HELP laiath_scheduler_snapshot_capture_refused_total GDN snapshot captures refused at preemption.\n");
    out.push_str("# TYPE laiath_scheduler_snapshot_capture_refused_total counter\n");
    out.push_str(&format!("laiath_scheduler_snapshot_capture_refused_total {}\n", snap.snapshot_capture_refused_total));

    // Per-priority queue-wait histogram: one HELP/TYPE pair, three label sets.
    {
        let name = "laiath_scheduler_queue_wait_by_priority_seconds";
        out.push_str(&format!("# HELP {name} Time spent waiting in the prefill queue before admission, by priority level.\n"));
        out.push_str(&format!("# TYPE {name} histogram\n"));
        for level in 0..3usize {
            let mut running = 0u64;
            for (&boundary_ms, &count) in crate::metrics::REQUEST_LATENCY_BUCKETS_MS
                .iter()
                .zip(snap.queue_wait_by_priority_bucket_counts[level].iter())
            {
                running += count;
                out.push_str(&format!(
                    "{name}_bucket{{priority=\"{level}\",le=\"{}\"}} {running}\n",
                    boundary_ms as f64 / 1000.0
                ));
            }
            let count = snap.queue_wait_by_priority_count[level];
            out.push_str(&format!("{name}_bucket{{priority=\"{level}\",le=\"+Inf\"}} {count}\n"));
            out.push_str(&format!(
                "{name}_sum{{priority=\"{level}\"}} {}\n",
                snap.queue_wait_by_priority_sum_ms[level] as f64 / 1000.0
            ));
            out.push_str(&format!("{name}_count{{priority=\"{level}\"}} {count}\n"));
        }
    }
}

/// Emit a Prometheus `summary` metric family (p50/p95/p99 + `_count` + `_sum`).
///
/// Prometheus summary format:
/// ```text
/// # TYPE <name> summary
/// <name>{quantile="0.5"}  <p50>
/// <name>{quantile="0.95"} <p95>
/// <name>{quantile="0.99"} <p99>
/// <name>_count <sample_count>
/// <name>_sum   <p50 * sample_count>
/// ```
///
/// Note: `summary` (not `histogram`) is the correct type for `quantile=`
/// labels — histograms require cumulative `le=` buckets, which we don't
/// compute. `_sum` is approximated as `p50 * sample_count` since
/// hdrhistogram's exact mean would require an extra lock round-trip.
fn emit_summary(
    out: &mut String,
    name: &str,
    help: &str,
    p50: u64,
    p95: u64,
    p99: u64,
    sample_count: u64,
) {
    out.push_str("# HELP ");
    out.push_str(name);
    out.push(' ');
    out.push_str(help);
    out.push('\n');
    out.push_str("# TYPE ");
    out.push_str(name);
    out.push_str(" summary\n");
    for (q, v) in [("0.5", p50), ("0.95", p95), ("0.99", p99)] {
        out.push_str(name);
        out.push_str("{quantile=\"");
        out.push_str(q);
        out.push_str("\"} ");
        out.push_str(&v.to_string());
        out.push('\n');
    }
    out.push_str(name);
    out.push_str("_count ");
    out.push_str(&sample_count.to_string());
    out.push('\n');
    out.push_str(name);
    out.push_str("_sum ");
    // Coarse approximation: p50 * count. Empty histogram → 0.
    let sum = p50.saturating_mul(sample_count);
    out.push_str(&sum.to_string());
    out.push('\n');
}

fn iso8601_utc_now() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    format_iso8601_seconds(secs)
}

fn format_iso8601_seconds(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let (h, m, s) = ((sod / 3600) as u32, ((sod % 3600) / 60) as u32, (sod % 60) as u32);
    let (y, mo, d) = civil_from_days(days);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}Z")
}

fn civil_from_days(z: i64) -> (i32, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y as i32, m as u32, d as u32)
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use crate::decisions::config::{test_support::ready_gate, DecisionsGate};

    fn state_with(gate: DecisionsGate) -> AppState {
        use std::sync::{atomic::AtomicBool, Arc, OnceLock};
        AppState {
            engine: Arc::new(OnceLock::new()),
            ready: Arc::new(AtomicBool::new(false)),
            request_log: None,
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Arc::new(String::new()),
            model_aliases: Arc::new(Default::default()),
            virtual_profiles: Arc::new(Default::default()),
            metrics: Arc::new(ServerMetrics::new(None)),
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            response_store: Arc::new(crate::protocol::responses::store::ResponseStore::new()),
            decisions: Arc::new(gate),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    async fn scrape(state: AppState) -> String {
        let resp = prometheus_metrics(State(state)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    /// Every `# TYPE <name>` line must be directly preceded by `# HELP <name>`.
    fn assert_help_type_pairs(text: &str) -> usize {
        let lines: Vec<&str> = text.lines().collect();
        let mut families = 0;
        for (i, l) in lines.iter().enumerate() {
            if let Some(rest) = l.strip_prefix("# TYPE ") {
                let name = rest.split(' ').next().unwrap();
                assert!(i > 0, "TYPE without HELP: {l}");
                assert!(
                    lines[i - 1].starts_with(&format!("# HELP {name} ")),
                    "TYPE line {l:?} not preceded by its HELP line"
                );
                families += 1;
            }
        }
        families
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/metrics",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_metrics_emitted() {
        let mut snap = laiath_engine_abi::RSchedulerSnapshot::default();
        snap.preemptions_slot_total = 2;
        snap.preemptions_kv_total = 1;
        snap.request_preemptions_bucket_counts = [3, 1, 0, 0, 0, 0];
        snap.resume_replayed_tokens_total = 77;
        snap.resume_tier_counts = [1, 1, 1, 1];
        snap.snapshot_capture_refused_total = 1;
        snap.queue_wait_by_priority_bucket_counts[0][0] = 4;
        snap.queue_wait_by_priority_sum_ms = [8, 0, 0];
        snap.queue_wait_by_priority_count = [4, 0, 0];
        snap.request_preemptions_sum = 1;
        let mut out = String::new();
        emit_priority_scheduler_metrics(&mut out, &snap);
        assert!(out.contains("laiath_scheduler_preemptions_total{reason=\"slot\"} 2\n"), "{out}");
        assert!(out.contains("laiath_scheduler_preemptions_total{reason=\"kv\"} 1\n"));
        for t in ["device", "host", "disk", "recompute"] {
            assert!(out.contains(&format!("laiath_scheduler_resume_total{{tier=\"{t}\"}} 1\n")), "{t}");
        }
        assert!(out.contains("laiath_scheduler_resume_replayed_tokens_total 77\n"));
        assert!(out.contains("laiath_scheduler_snapshot_capture_refused_total 1\n"));
        assert!(out.contains("laiath_scheduler_request_preemptions_bucket{le=\"0\"} 3\n"));
        assert!(out.contains("laiath_scheduler_request_preemptions_bucket{le=\"+Inf\"} 4\n"));
        assert!(out.contains("laiath_scheduler_request_preemptions_sum 1\n"));
        let first_le = crate::metrics::REQUEST_LATENCY_BUCKETS_MS[0] as f64 / 1000.0;
        let last_le = *crate::metrics::REQUEST_LATENCY_BUCKETS_MS.last().unwrap() as f64 / 1000.0;
        assert!(out.contains(&format!(
            "laiath_scheduler_queue_wait_by_priority_seconds_bucket{{priority=\"0\",le=\"{first_le}\"}} 4\n"
        )), "{out}");
        assert!(out.contains(&format!(
            "laiath_scheduler_queue_wait_by_priority_seconds_bucket{{priority=\"0\",le=\"{last_le}\"}} 4\n"
        )));
        assert!(out.contains(&format!(
            "laiath_scheduler_queue_wait_by_priority_seconds_bucket{{priority=\"2\",le=\"{first_le}\"}} 0\n"
        )));
        assert!(out.contains("laiath_scheduler_queue_wait_by_priority_seconds_count{priority=\"0\"} 4\n"));
        assert!(out.contains("laiath_scheduler_queue_wait_by_priority_seconds_sum{priority=\"0\"} 0.008\n"));
        assert!(out.contains("laiath_scheduler_queue_wait_by_priority_seconds_count{priority=\"2\"} 0\n"));
        assert_eq!(assert_help_type_pairs(&out), 6);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/metrics",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn prometheus_renders_every_family() {
        let state = state_with(ready_gate());
        let m = state.metrics.clone();
        m.record_request_complete("m", 100, 20, 10, 5_000, 40_000, 120, 15);
        m.record_request_failed();
        m.record_cache_event(0, false);
        m.record_expert_cache(7, 3);
        m.record_scheduler_event(2, 1, 5);
        m.record_kernel_fallback();
        m.record_kv_block_alloc();
        m.record_kv_block_free(1);
        m.record_kv_block_free(2);
        m.record_decode_batch(1);
        m.record_decode_batch(4);
        m.record_prefill_chunk(true, 64);
        m.record_prefill_chunk(false, 128);
        m.record_vit_cache_lookup(true);
        m.record_vit_cache_lookup(false);
        m.record_radix_image_guard_fired();
        m.record_capability_degraded("cov_cap");

        let text = scrape(state).await;
        let families = assert_help_type_pairs(&text);
        assert!(families > 30, "expected many metric families, got {families}");
        assert!(text.contains("laiath_queue_depth 0\n"));
        assert!(text.contains("laiath_kv_usage{pool=\"main\"} 0\n"));
        assert!(text.contains("# TYPE laiath_queue_time_seconds histogram\n"));
        assert!(text.contains("laiath_queue_time_seconds_bucket{le=\"+Inf\"} 0\n"));
        assert!(text.contains("# TYPE laiath_requests_total counter\n"));
        assert!(text.contains("laiath_requests_total{scope=\"session\"} 1\n"));
        assert!(text.contains("laiath_requests_total{scope=\"alltime\"} 1\n"));
        assert!(text.contains("laiath_decisions_cache_entries "), "Ready gate emits decisions cache");
        assert!(text.contains("kv_block_alloc_total{scope=\"process\"} 1\n"));
        assert!(text.contains("kv_block_free_total{scope=\"process\"} 2\n"));
        assert!(text.contains("kv_block_reclaim_total{scope=\"process\"} 1\n"));
        assert!(text.contains("decode_steps_total{scope=\"process\"} 2\n"));
        assert!(text.contains("decode_steps_solo_total{scope=\"process\"} 1\n"));
        assert!(text.contains("decode_mean_batch_size{scope=\"process\"} 2.5\n"));
        assert!(text.contains("prefill_radix_replay_tokens_total{scope=\"process\"} 64\n"));
        assert!(text.contains("prefill_normal_chunk_tokens_total{scope=\"process\"} 128\n"));
        assert!(text.contains("vit_cache_hit_total{scope=\"process\"} 1\n"));
        assert!(text.contains("vit_cache_miss_total{scope=\"process\"} 1\n"));
        assert!(text.contains("radix_image_guard_fired_total{scope=\"process\"} 1\n"));
        assert!(text.contains("laiath_capability_degraded_total{id=\"cov_cap\"} 1\n"));
        assert!(text.contains("laiath_kv_format{format=\""));
        // A scrape with a non-Ready gate skips the decisions cache block.
        let again = scrape(state_with(DecisionsGate::Unavailable("off".into()))).await;
        assert!(!again.contains("laiath_decisions_cache_entries "), "non-Ready gate skips cache block");
        println!("METRICS_FAMILIES families={families}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/metrics",
        judgment="deterministic-assert",
    )]
    #[test]
    fn emit_helpers_format_labels() {
        let mut o = String::new();
        emit_gauge(&mut o, "g", "help g", 7);
        assert_eq!(o, "# HELP g help g\n# TYPE g gauge\ng 7\n");

        let mut o = String::new();
        emit_gauge_labelled(&mut o, "gl", "h", "tag", &[("a", 1), ("b", 2)]);
        assert_eq!(o, "# HELP gl h\n# TYPE gl gauge\ngl{tag=\"a\"} 1\ngl{tag=\"b\"} 2\n");

        let mut o = String::new();
        emit_counter_labelled(&mut o, "cl", "h", "kind", &[("x", 3)]);
        assert_eq!(o, "# HELP cl h\n# TYPE cl counter\ncl{kind=\"x\"} 3\n");

        let mut o = String::new();
        emit_gauge_labelled_f64(&mut o, "gf", "h", "pool", &[("main", 0.5)]);
        assert_eq!(o, "# HELP gf h\n# TYPE gf gauge\ngf{pool=\"main\"} 0.5\n");

        let mut o = String::new();
        emit_counter(&mut o, "c", "h", &[("session", 1), ("alltime", 2)]);
        assert_eq!(o, "# HELP c h\n# TYPE c counter\nc{scope=\"session\"} 1\nc{scope=\"alltime\"} 2\n");

        let mut o = String::new();
        emit_histogram_cumulative(&mut o, "h", "hh", &[(0.5, 1), (1.0, 3)], 1.5, 4);
        assert_eq!(
            o,
            "# HELP h hh\n# TYPE h histogram\nh_bucket{le=\"0.5\"} 1\nh_bucket{le=\"1\"} 3\n\
             h_bucket{le=\"+Inf\"} 4\nh_sum 1.5\nh_count 4\n"
        );

        let hist = BucketHistogram::new(&[10, 100]);
        hist.observe_ms(5);
        hist.observe_ms(50);
        let mut o = String::new();
        emit_histogram(&mut o, "bh", "h", &hist);
        assert!(o.contains("# TYPE bh histogram\n"));
        assert!(o.contains("bh_bucket{le=\"+Inf\"} 2\n"));
        assert!(o.contains("bh_count 2\n"));

        let mut o = String::new();
        emit_summary(&mut o, "s", "h", 10, 20, 30, 4);
        assert_eq!(
            o,
            "# HELP s h\n# TYPE s summary\ns{quantile=\"0.5\"} 10\ns{quantile=\"0.95\"} 20\n\
             s{quantile=\"0.99\"} 30\ns_count 4\ns_sum 40\n"
        );

        // Ad-hoc emit helpers over a fresh ServerMetrics: zero values, no NaN.
        let m = ServerMetrics::new(None);
        let mut o = String::new();
        emit_kv_block_counters(&mut o, &m);
        emit_decode_batching_counters(&mut o, &m);
        emit_vision_prefix_cache_counters(&mut o, &m);
        emit_capability_degraded_counters(&mut o, &m);
        emit_tq_counters(&mut o, None);
        assert!(o.contains("decode_mean_batch_size{scope=\"process\"} 0\n"));
        assert!(o.contains("laiath_tq_compress_calls_total{scope=\"process\"} 0\n"));
        assert!(!o.contains("NaN"));
        let mut o = String::new();
        emit_host_rss_gauges(&mut o);
        assert!(o.contains("# TYPE "));

        // Pure date helpers.
        assert_eq!(format_iso8601_seconds(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_iso8601_seconds(951_782_400 + 3_661), "2000-02-29T01:01:01Z");
        assert_eq!(format_iso8601_seconds(-1), "1969-12-31T23:59:59Z");
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        let now = iso8601_utc_now();
        assert_eq!(now.len(), 20);
        assert!(now.ends_with('Z'));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/metrics",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn prometheus_empty_state_renders_zeroes() {
        let text = scrape(state_with(DecisionsGate::Unavailable("off".into()))).await;
        assert!(assert_help_type_pairs(&text) > 30);
        assert!(text.contains("laiath_queue_depth 0\n"));
        assert!(text.contains("laiath_running_requests 0\n"));
        assert!(text.contains("laiath_kv_total_blocks 0\n"));
        assert!(text.contains("laiath_requests_total{scope=\"session\"} 0\n"));
        assert!(text.contains("laiath_requests_total{scope=\"alltime\"} 0\n"));
        assert!(!text.contains("NaN"));
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    use super::*;

    fn wp24b1_state() -> AppState {
        use std::sync::{atomic::AtomicBool, Arc, OnceLock};
        AppState {
            engine: Arc::new(OnceLock::new()),
            ready: Arc::new(AtomicBool::new(false)),
            request_log: None,
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Arc::new(String::new()),
            model_aliases: Arc::new(Default::default()),
            virtual_profiles: Arc::new(Default::default()),
            metrics: Arc::new(ServerMetrics::new(None)),
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            response_store: Arc::new(crate::protocol::responses::store::ResponseStore::new()),
            decisions: Arc::new(crate::decisions::config::DecisionsGate::Unavailable("x".into())),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    /// Covers `reset_session_stats`; oracle: ServerMetrics snapshots (same as `reset_session_preserves_alltime`).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/metrics",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp24b1_reset_session_stats_zeroes_session_keeps_alltime() {
        let state = wp24b1_state();
        state.metrics.record_request_complete("m1", 10, 5, 0, 100, 500, 10, 5);
        assert_eq!(state.metrics.snapshot_session().total_requests, 1);
        let status = reset_session_stats(State(state.clone())).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert_eq!(state.metrics.snapshot_session().total_requests, 0);
        assert_eq!(state.metrics.snapshot_alltime().total_requests, 1);
    }

    /// Covers `emit_moe_offload` with every optional branch present (flag/text/list closures, prefetch).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/metrics",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24b1_emit_moe_offload_full_payload() {
        let mo = serde_json::json!({
            "enabled": true, "substitution": true, "prefill_arena": false,
            "source": "auto", "reason": "vram",
            "smoe_subs": 7, "host_demand": 9,
            "decode_read_bytes": 11, "prefill_read_bytes": 13,
            "prefetch": {"enabled": true, "issued": 1, "useful": 2, "late": 3, "wasted": 4, "bytes": 5},
        });
        let mut out = String::new();
        emit_moe_offload(&mut out, &mo);
        assert!(out.contains("laiath_moe_offload_enabled 1\n"));
        assert!(out.contains("laiath_moe_offload_substitution 1\n"));
        assert!(out.contains("laiath_moe_offload_prefill_arena 0\n"));
        assert!(out.contains("laiath_moe_offload_info{source=\"auto\",reason=\"vram\"} 1\n"));
        assert!(out.contains("laiath_moe_offload_smoe_subs 7\n"));
        assert!(out.contains("laiath_moe_offload_host_demand 9\n"));
        assert!(out.contains("laiath_moe_offload_decode_read_bytes 11\n"));
        assert!(out.contains("laiath_moe_offload_prefill_read_bytes 13\n"));
        assert!(out.contains("laiath_moe_offload_prefetch_enabled 1\n"));
        assert!(out.contains("laiath_moe_offload_prefetch_issued 1\n"));
        assert!(out.contains("laiath_moe_offload_prefetch_bytes 5\n"));
    }

    /// Covers the default branches of `emit_moe_offload`: no counters, no prefetch object.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/metrics",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24b1_emit_moe_offload_defaults() {
        let mut out = String::new();
        emit_moe_offload(&mut out, &serde_json::json!({"prefetch": 3}));
        assert!(out.contains("laiath_moe_offload_enabled 0\n"));
        assert!(out.contains("laiath_moe_offload_info{source=\"unknown\",reason=\"unknown\"} 1\n"));
        assert!(!out.contains("smoe_subs"));
        assert!(!out.contains("prefetch"));
        // a prefetch object with no keys yields zeroed gauges
        let mut out2 = String::new();
        emit_moe_offload(&mut out2, &serde_json::json!({"prefetch": {}}));
        assert!(out2.contains("laiath_moe_offload_prefetch_enabled 0\n"));
        assert!(out2.contains("laiath_moe_offload_prefetch_wasted 0\n"));
    }

    /// Every `stream` group renders its families: values, labels, cumulative histogram, seconds.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/metrics",
        judgment="deterministic-assert",
    )]
    #[test]
    fn moe_stream_renders_every_family() {
        let mo = serde_json::json!({"stream": {
            "tiers": {"vram_hits": 100, "host_hits": 20, "ssd_reads": 10, "ssd_rereads": 3, "smoe_subs": 0,
                "h2d_bytes": 4096, "d2h_bytes": 2048, "demotions": 5, "host_drops": 2, "vram_used": 128,
                "host_used": 64, "distinct_cached": 192, "accounting_ok": 1},
            "paging": {"fwds": 8, "fwd_page_ins": 28, "fwd_open": 2, "fwd_hist": [1, 2, 3, 1, 0, 0, 0, 1],
                "ssd_read_us": 2500000, "layer_host": [12, 8], "layer_ssd": [4, 6]},
            "hot": {"b1": 11, "b9p": 12, "o1": 13, "o5_8": 14, "gap1": 15, "gap65p": 16,
                "closed_host": 17, "closed_ssd": 18, "promote_after": "off", "gate_promotions": 19},
            "cpu": {"windows": 6, "experts_cpu": 30, "experts_gpu": 40, "combines": 5, "combine_skipped": 1,
                "join_timeouts": 0, "abandoned": 0, "cpu_us_med": 812.5, "rows_hist": "1:4,3:2"},
            "bubble": {"calls": 7, "rows": 9, "d2h_wait_us": 1500000, "host_us": 250000},
        }});
        let mut out = String::new();
        emit_moe_offload(&mut out, &mo);
        for line in [
            "laiath_moe_tier_lookups_total{source=\"vram\"} 100",
            "laiath_moe_tier_lookups_total{source=\"host\"} 20",
            "laiath_moe_tier_lookups_total{source=\"ssd\"} 10",
            "laiath_moe_tier_ssd_rereads_total 3",
            "laiath_moe_tier_copy_bytes_total{dir=\"h2d\"} 4096",
            "laiath_moe_tier_copy_bytes_total{dir=\"d2h\"} 2048",
            "laiath_moe_tier_demotions_total 5",
            "laiath_moe_tier_host_drops_total 2",
            "laiath_moe_tier_occupancy{tier=\"vram\"} 128",
            "laiath_moe_tier_occupancy{tier=\"host\"} 64",
            "laiath_moe_tier_distinct_cached 192",
            "laiath_moe_tier_accounting_ok 1",
            "# TYPE laiath_moe_page_ins_per_forward histogram",
            "laiath_moe_page_ins_per_forward_bucket{le=\"0\"} 1",
            "laiath_moe_page_ins_per_forward_bucket{le=\"4\"} 3",
            "laiath_moe_page_ins_per_forward_bucket{le=\"16\"} 6",
            "laiath_moe_page_ins_per_forward_bucket{le=\"32\"} 7",
            "laiath_moe_page_ins_per_forward_bucket{le=\"256\"} 7",
            "laiath_moe_page_ins_per_forward_bucket{le=\"+Inf\"} 8",
            "laiath_moe_page_ins_per_forward_sum 28",
            "laiath_moe_page_ins_per_forward_count 8",
            "laiath_moe_page_ins_open_forward 2",
            "laiath_moe_layer_page_ins_total{layer=\"0\",source=\"host\"} 12",
            "laiath_moe_layer_page_ins_total{layer=\"1\",source=\"ssd\"} 6",
            "laiath_moe_tier_ssd_read_seconds_total 2.5",
            "laiath_moe_reuse_episodes{state=\"closed\",uses=\"1\"} 11",
            "laiath_moe_reuse_episodes{state=\"closed\",uses=\"9p\"} 12",
            "laiath_moe_reuse_episodes{state=\"open\",uses=\"1\"} 13",
            "laiath_moe_reuse_episodes{state=\"open\",uses=\"5_8\"} 14",
            "laiath_moe_reuse_gap_total{gap=\"1\"} 15",
            "laiath_moe_reuse_gap_total{gap=\"65p\"} 16",
            "laiath_moe_reuse_closed_total{from=\"host\"} 17",
            "laiath_moe_reuse_closed_total{from=\"ssd\"} 18",
            "laiath_moe_hot_gate_promotions_total 19",
            "laiath_moe_cpu_experts_total{device=\"cpu\"} 30",
            "laiath_moe_cpu_experts_total{device=\"gpu\"} 40",
            "laiath_moe_cpu_windows_total 6",
            "laiath_moe_cpu_combines_total 5",
            "laiath_moe_cpu_combine_skipped_total 1",
            "laiath_moe_cpu_join_timeouts_total 0",
            "laiath_moe_cpu_abandoned_total 0",
            "laiath_moe_cpu_us_per_expert_median 812.5",
            "laiath_moe_cpu_rows_windows_total{rows=\"1\"} 4",
            "laiath_moe_cpu_rows_windows_total{rows=\"3\"} 2",
            "laiath_moe_bubble_calls_total 7",
            "laiath_moe_bubble_rows_total 9",
            "laiath_moe_bubble_d2h_wait_seconds_total 1.5",
            "laiath_moe_bubble_host_seconds_total 0.25",
        ] {
            assert!(out.contains(&format!("{line}\n")), "missing {line} in:\n{out}");
        }
    }

    /// No `stream` key: nothing is added. Non-numeric values emit no sample.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/metrics",
        judgment="deterministic-assert",
    )]
    #[test]
    fn moe_stream_absent_or_non_numeric_adds_nothing() {
        let mut base = String::new();
        emit_moe_offload(&mut base, &serde_json::json!({"enabled": true}));
        assert!(!base.contains("laiath_moe_tier_"));
        for stream in [
            serde_json::json!({}),
            serde_json::json!(3),
            serde_json::json!({"cpu": {"cpu_us_med": "na", "rows_hist": "none"}}),
        ] {
            let mut out = String::new();
            emit_moe_offload(&mut out, &serde_json::json!({"enabled": true, "stream": stream}));
            assert_eq!(out, base);
        }
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;

    #[test]
    fn wp28l2_offload_stats_enabled_inferred_from_each_counter() {
        let idle = OffloadStats::from(laiath_engine_abi::ROffloadSnapshot::default());
        assert!(!idle.enabled);
        assert_eq!((idle.spills, idle.bytes_on_disk), (0, 0));
        // budget_evictions and spill_writes_ok alone do not enable
        let evict = laiath_engine_abi::ROffloadSnapshot { budget_evictions: 2, spill_writes_ok: 1, ..Default::default() };
        let s = OffloadStats::from(evict);
        assert!(!s.enabled);
        assert_eq!((s.budget_evictions, s.spill_writes_ok), (2, 1));
        let base = laiath_engine_abi::ROffloadSnapshot::default();
        let cases = [
            laiath_engine_abi::ROffloadSnapshot { spills: 1, ..base },
            laiath_engine_abi::ROffloadSnapshot { restores_ok: 1, ..base },
            laiath_engine_abi::ROffloadSnapshot { restore_misses: 1, ..base },
            laiath_engine_abi::ROffloadSnapshot { unlinks: 1, ..base },
            laiath_engine_abi::ROffloadSnapshot { live_on_disk: 1, ..base },
            laiath_engine_abi::ROffloadSnapshot { bytes_on_disk: 1, ..base },
        ];
        for c in cases {
            assert!(OffloadStats::from(c).enabled, "{c:?}");
        }
    }

    #[test]
    fn wp28l2_pull_engine_helpers_without_root_return_defaults() {
        let o = pull_engine_offload_snapshot(None);
        assert_eq!((o.spills, o.live_on_disk, o.bytes_on_disk), (0, 0, 0));
        let _ = pull_engine_radix_snapshot(None);
        let _ = pull_engine_scheduler_snapshot(None);
        assert!(pull_engine_moe_offload(None).is_none());
    }
}
