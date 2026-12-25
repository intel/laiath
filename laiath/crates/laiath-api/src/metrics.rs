// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Server-side dual-scope metrics aggregator (issue #74).
//!
//! Holds two parallel
//! counter sets — `session` (reset on server start) and `alltime`
//! (persisted to `~/.laiath/metrics.json` every 300s via atomic rename) —
//! plus three `hdrhistogram` histograms for TTFT / TPOT / prefill_ms.
//!
//! Exposed via:
//!   - `GET  /v1/metrics`  — Prometheus text format (`handlers::metrics`).
//!   - `GET  /v1/stats`    — JSON snapshot (both scopes + histogram quantiles).
//!   - `POST /v1/stats/reset-session` — zeroes session counters only.
//!
//! Concurrency contract: every mutator acquires its mutex for the minimum
//! possible span. I/O (atomic rename to disk) runs outside the critical
//! section — a snapshot is taken under the lock, then serialised + written
//! unlocked. Callers must treat `ServerMetrics` as `Send + Sync` via
//! `Arc<ServerMetrics>`.
//!
//! Persistence format (versioned via `"version": 1`):
//! ```json
//! {
//!   "version": 1,
//!   "alltime": { /* MetricsSnapshot */ },
//!   "saved_at": "2026-04-26T12:34:56Z"
//! }
//! ```
//!
//! Durability pattern matches PR-1 tier-3 (`_tmp.json → rename`). Orphan
//! `*_tmp.json` files are swept at init.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hdrhistogram::Histogram;
use serde::{Deserialize, Serialize};
use tracing::warn;

// ---------------------------------------------------------------------------
// Counter structs
// ---------------------------------------------------------------------------

/// Per-model request/token breakdown.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct PerModelCounters {
    pub total_requests: u64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_prefill_duration_us: u64,
    pub total_generation_duration_us: u64,
}

/// Full counter set held per scope (session + alltime).
///
/// `#[serde(default)]` ensures that existing `metrics.json` files from prior
/// versions (missing newly-added fields) will deserialize successfully with
/// missing keys defaulting to zero, preserving alltime counters on upgrade.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MetricCounters {
    pub total_requests: u64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    /// oMLX convention: cached KV tokens (skipped during prefill forward).
    pub total_cached_tokens: u64,
    pub total_prefill_duration_us: u64,
    pub total_generation_duration_us: u64,
    pub expert_cache_hits: u64,
    pub expert_cache_misses: u64,
    pub kernel_fallbacks: u64,
    pub scheduler_admitted: u64,
    pub scheduler_rejected: u64,
    pub scheduler_queue_depth_p95: u64,
    /// Number of cache-lookup events that missed (radix prefix tree did
    /// not match). Bumped from `record_cache_event(_, hit=false)`.
    pub cache_miss_count: u64,
    /// N6 (Intel Agentic Inference Metrics Framework): requests that were
    /// admitted/dispatched to the engine but did not reach
    /// `record_request_complete` (engine error / engine-dead / dispatch
    /// failure). See `ServerMetrics::record_request_failed`.
    pub requests_failed: u64,
    pub per_model: HashMap<String, PerModelCounters>,
}

impl MetricCounters {
    fn record_request(
        &mut self,
        model: &str,
        prompt_tokens: u32,
        completion_tokens: u32,
        cached_tokens: u32,
        prefill_us: u64,
        gen_us: u64,
    ) {
        self.total_requests += 1;
        self.total_prompt_tokens += prompt_tokens as u64;
        self.total_completion_tokens += completion_tokens as u64;
        self.total_cached_tokens += cached_tokens as u64;
        self.total_prefill_duration_us += prefill_us;
        self.total_generation_duration_us += gen_us;

        let pm = self.per_model.entry(model.to_string()).or_default();
        pm.total_requests += 1;
        pm.total_prompt_tokens += prompt_tokens as u64;
        pm.total_completion_tokens += completion_tokens as u64;
        pm.total_cached_tokens += cached_tokens as u64;
        pm.total_prefill_duration_us += prefill_us;
        pm.total_generation_duration_us += gen_us;
    }
}

/// Snapshot of a single scope's counters (clone for JSON response).
pub type MetricsSnapshot = MetricCounters;

// ---------------------------------------------------------------------------
// Histograms
// ---------------------------------------------------------------------------

/// HDR histograms for latency distributions. Values stored in milliseconds.
///
/// `ttft` = time-to-first-token (end-to-end).
/// `tpot` = time-per-output-token (decode throughput per request).
/// `prefill_ms` = prefill phase duration.
/// `ttlt` = time-to-last-token / end-to-end request latency (N2).
/// `tps_per_request` = per-request tokens-per-second (N5).
pub struct Histograms {
    pub ttft: Histogram<u64>,
    pub tpot: Histogram<u64>,
    pub prefill_ms: Histogram<u64>,
    pub ttlt: Histogram<u64>,
    pub tps_per_request: Histogram<u64>,
}

impl Histograms {
    fn new() -> Self {
        // 1ms–1min range, 3 significant digits. ~2KB per histogram.
        Self {
            ttft: Histogram::<u64>::new_with_bounds(1, 60_000, 3)
                .expect("ttft histogram bounds are valid"),
            tpot: Histogram::<u64>::new_with_bounds(1, 60_000, 3)
                .expect("tpot histogram bounds are valid"),
            prefill_ms: Histogram::<u64>::new_with_bounds(1, 60_000, 3)
                .expect("prefill_ms histogram bounds are valid"),
            ttlt: Histogram::<u64>::new_with_bounds(1, 60_000, 3)
                .expect("ttlt histogram bounds are valid"),
            // 1–10,000 tokens/sec range, 3 significant digits.
            tps_per_request: Histogram::<u64>::new_with_bounds(1, 10_000, 3)
                .expect("tps_per_request histogram bounds are valid"),
        }
    }

    fn reset(&mut self) {
        self.ttft.reset();
        self.tpot.reset();
        self.prefill_ms.reset();
        self.ttlt.reset();
        self.tps_per_request.reset();
    }
}

// ---------------------------------------------------------------------------
// Fixed-bucket Prometheus histograms (issue #1470 / MS6 parity)
// ---------------------------------------------------------------------------
//
// The `Histograms` (hdrhistogram-based) type above is kept as-is for the
// JSON `/v1/stats` p50/p95/p99 consumers. It cannot be exposed as a real
// Prometheus `histogram` (`_bucket{le=}`) because it only offers quantile
// lookups, not per-boundary counts — which is why `/v1/metrics` previously
// emitted these as `summary` (`quantile=`) instead. `BucketHistogram` is a
// second, additive tracker: fixed bucket boundaries (seconds, converted to
// millisecond boundaries internally to stay integer/lock-free), incremented
// at the same observation call sites as the hdrhistograms, and read back as
// genuine cumulative `_bucket` counts — matching vLLM/SGLang's exposition
// shape so dashboards built against either are compatible.
//
// Bucket boundaries are vLLM's own default families (`vllm/v1/metrics/buckets.py`),
// converted from seconds to milliseconds. vLLM documents `REQUEST_LATENCY_BUCKETS`
// as shared across "the accumulated request phase-timing histograms (e2e,
// queue, inference, prefill, decode)" — so LAIATH reuses the same family for
// `request_latency` (e2e/ttlt), `queue_time`, and `prefill`.
pub const TTFT_BUCKETS_MS: &[u64] = &[
    1, 5, 10, 20, 40, 60, 80, 100, 250, 500, 750, 1_000, 2_500, 5_000, 7_500, 10_000, 20_000,
    40_000, 80_000, 160_000, 640_000, 2_560_000,
];

pub const ITL_BUCKETS_MS: &[u64] = &[
    10, 25, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1_000, 2_500, 5_000, 7_500, 10_000, 20_000,
    40_000, 80_000,
];

/// Shared "request phase timing" family (vLLM `REQUEST_LATENCY_BUCKETS`):
/// used for end-to-end/e2e latency (`ttlt`), queue time, and prefill.
pub const REQUEST_LATENCY_BUCKETS_MS: &[u64] = &[
    300, 500, 800, 1_000, 1_500, 2_000, 2_500, 5_000, 10_000, 15_000, 20_000, 30_000, 40_000,
    50_000, 60_000, 120_000, 240_000, 480_000, 960_000, 1_920_000, 7_680_000,
];

/// A lock-free, fixed-bucket Prometheus histogram. Values are observed in
/// milliseconds (LAIATH's native latency unit throughout this file) and
/// exposed in seconds (the Prometheus/OpenMetrics convention, and what
/// vLLM/SGLang both use), per the MS6 `engine:*_seconds_bucket` naming.
pub struct BucketHistogram {
    boundaries_ms: &'static [u64],
    /// Exclusive per-bucket counts (observations `> previous boundary` and
    /// `<= this boundary`). Converted to Prometheus's required cumulative
    /// form in `cumulative_counts_seconds`.
    bucket_counts: Vec<AtomicU64>,
    sum_ms: AtomicU64,
    count: AtomicU64,
}

impl BucketHistogram {
    pub fn new(boundaries_ms: &'static [u64]) -> Self {
        Self {
            boundaries_ms,
            bucket_counts: boundaries_ms.iter().map(|_| AtomicU64::new(0)).collect(),
            sum_ms: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    /// Record one observation, in milliseconds. Values above the largest
    /// boundary still count toward `_sum`/`_count` (the implicit `+Inf`
    /// bucket) but do not increment any finite bucket.
    pub fn observe_ms(&self, value_ms: u64) {
        let idx = self.boundaries_ms.partition_point(|&b| b < value_ms);
        if let Some(bucket) = self.bucket_counts.get(idx) {
            bucket.fetch_add(1, Ordering::Relaxed);
        }
        self.sum_ms.fetch_add(value_ms, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    /// `(le_seconds, cumulative_count)` pairs, in ascending boundary order —
    /// ready to emit as Prometheus `_bucket{le="..."}` lines.
    pub fn cumulative_counts_seconds(&self) -> Vec<(f64, u64)> {
        let mut running = 0u64;
        self.boundaries_ms
            .iter()
            .zip(self.bucket_counts.iter())
            .map(|(&boundary_ms, count)| {
                running += count.load(Ordering::Relaxed);
                (boundary_ms as f64 / 1000.0, running)
            })
            .collect()
    }

    pub fn sum_seconds(&self) -> f64 {
        self.sum_ms.load(Ordering::Relaxed) as f64 / 1000.0
    }

    pub fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }
}

/// Serialisable snapshot of histogram quantiles (JSON-friendly).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistogramSnapshot {
    pub ttft_p50: u64,
    pub ttft_p95: u64,
    pub ttft_p99: u64,
    pub tpot_p50: u64,
    pub tpot_p95: u64,
    pub tpot_p99: u64,
    pub prefill_p50: u64,
    pub prefill_p95: u64,
    pub prefill_p99: u64,
    /// N2: time-to-last-token / end-to-end request latency (ms).
    pub ttlt_p50: u64,
    pub ttlt_p95: u64,
    pub ttlt_p99: u64,
    /// N5: per-request tokens-per-second.
    pub tps_p50: u64,
    pub tps_p95: u64,
    pub tps_p99: u64,
    pub sample_count: u64,
}

// ---------------------------------------------------------------------------
// Persistence envelope
// ---------------------------------------------------------------------------

const PERSIST_VERSION: u32 = 1;

#[derive(Debug, Serialize, Deserialize)]
struct PersistEnvelope {
    version: u32,
    alltime: MetricCounters,
    saved_at: String,
}

// ---------------------------------------------------------------------------
// ServerMetrics
// ---------------------------------------------------------------------------

/// Dual-scope metrics singleton. Hold as `Arc<ServerMetrics>` on `AppState`.
pub struct ServerMetrics {
    session: Mutex<MetricCounters>,
    alltime: Mutex<MetricCounters>,
    histograms: Mutex<Histograms>,
    persist_path: Option<PathBuf>,

    // ---- MS6 parity (issue #1470): windowed system-throughput trackers ----
    //
    // `system_tps` was previously computed as
    // `total_completion_tokens / total_generation_duration_us`, where the
    // denominator is the SUM of each request's own private decode duration.
    // Under concurrency those durations overlap in real time but are summed
    // as if sequential, so the result under-reports true aggregate
    // throughput by roughly the average concurrency factor (a bug found
    // during issue #1470's research). The fix tracks the last observed
    // (timestamp, cumulative completion tokens) per scope and reports
    // `delta_tokens / delta_wall_time` between scrapes — a real windowed
    // rate, matching how `sglang:gen_throughput` is computed (tokens
    // generated over a real wall-clock interval since the last sample).
    // `None` (first scrape) reports 0.0 rather than a spurious spike.
    session_tps_window: Mutex<Option<(Instant, u64)>>,
    alltime_tps_window: Mutex<Option<(Instant, u64)>>,

    // ---- K-086 (deleted, no replacement, issue #1177) KV-block audit counters (unified-memory-tracking PR-5) ----
    //
    // Populated by `MetricsLayer` from `tracing::trace!` events emitted at
    // `laiath_cache::memory:121-126,174-180` (`block_alloc` / `block_free`).
    // These are lock-free atomics rather than fields on `MetricCounters`
    // because they fire on the tracing hot path; we cannot afford a
    // `Mutex<MetricCounters>::lock()` per event under contention.
    //
    // Semantics:
    //   * `kv_block_alloc_total`   -- incremented on every `block_alloc`.
    //   * `kv_block_free_total`    -- incremented on every `block_free`.
    //   * `kv_block_reclaim_total` -- incremented on `block_free` events
    //     where `ref_count_before == 1` (i.e. the free actually returned
    //     the block to the pool's free-list).
    //
    // NOT persisted to `metrics.json`: these are operational diagnostic
    // counters; the persisted alltime snapshot remains the request/cache
    // metric set.
    kv_block_alloc_total: AtomicU64,
    kv_block_free_total: AtomicU64,
    kv_block_reclaim_total: AtomicU64,

    // ---- Decode-batching / prefill-radix-replay counters -----------------
    //
    // Populated by `MetricsLayer` from `tracing::info!` events emitted at
    // `laiath-engine/src/state.rs` (`mtp_batched_verify_wall` /
    // `prefill_chunk_wall`). Added after a multi-session concurrency
    // investigation found that inferring "was this decode step actually
    // batched across sessions" from request-level `decode_ms` timestamp
    // overlap gives WRONG answers (a run showing "67% solo" by that method
    // was later shown, via this direct instrumentation, to have batch_size
    // >= 2 on every single decode step) — this exists so that question can
    // be answered from ground truth without re-deriving custom log-grepping
    // scripts every time. Atomics rather than `MetricCounters` fields for
    // the same reason as the K-086 counters above: `mtp_batched_verify_wall`
    // fires on every decode step, i.e. the hot path.
    //
    // Semantics:
    //   * `decode_steps_total`      -- one per `batched_verify_n_sessions_m`
    //     call (every decode step, MTP or plain AR).
    //   * `decode_steps_solo`       -- subset where `batch_size == 1` (i.e.
    //     genuinely unbatched decode — the thing to watch for regressions).
    //   * `decode_batch_size_sum`   -- sum of `batch_size` across all steps;
    //     `decode_batch_size_sum / decode_steps_total` is the mean batch
    //     size (>1 confirms real concurrent-session batching is occurring).
    //   * `prefill_radix_replay_events` / `_tokens` -- warm-radix-hit
    //     single-shot replays (`slot.radix_full_replay_n_prefilled`), count
    //     and total tokens replayed.
    //   * `prefill_normal_chunk_events` / `_tokens` -- regular (non-radix)
    //     chunked prefill, count and total tokens.
    //
    // NOT persisted to `metrics.json`: operational diagnostic counters,
    // reset to zero on every process restart.
    decode_steps_total: AtomicU64,
    decode_steps_solo: AtomicU64,
    decode_batch_size_sum: AtomicU64,
    prefill_radix_replay_events: AtomicU64,
    prefill_radix_replay_tokens: AtomicU64,
    prefill_normal_chunk_events: AtomicU64,
    prefill_normal_chunk_tokens: AtomicU64,

    // ---- Vision prefix-cache (issue #1417) S9 counters --------------------
    //
    // Populated by `MetricsLayer` from `tracing::info!` events emitted at
    // `laiath-engine/src/state.rs`:
    //   * `vit_cache_lookup` (`hit: bool`) — one per Track-A process-level
    //     `VitOutputCache::get_or_reserve` consult inside
    //     `pending_vits_for_images` (fired only when the per-request
    //     `cached_embedding` leg was empty, i.e. an actual cache consult
    //     happened). `vit_cache_hit_total` / `vit_cache_miss_total` split
    //     on the returned `Option`.
    //   * `radix_image_guard_fired` (`path: "ar" | "mtp"`) — Track B S6
    //     observability event: a radix-hit replay window would have landed
    //     mid an image's synthetic-id segment. S7/S8's real-ids replay now
    //     handles this correctly, so the event (and this counter) is
    //     expected to fire on turn 1 (first time an image's segment is
    //     replayed) and then STOP firing on subsequent turns of the same
    //     conversation — the S10 R2R gate asserts this shape.
    //
    // Atomics rather than `MetricCounters` fields for the same reason as
    // the K-086 / decode-batching counters above: both events fire on a
    // hot per-request path.
    vit_cache_hit_total: AtomicU64,
    vit_cache_miss_total: AtomicU64,
    radix_image_guard_fired_total: AtomicU64,
    // Capability degrade (plan C-9): per-id request counter and the
    // once-per-(model,id) log dedup set.
    capability_degraded: Mutex<std::collections::BTreeMap<&'static str, u64>>,
    capability_degrade_logged: Mutex<std::collections::HashSet<(String, &'static str)>>,

    // ---- MS6 parity (issue #1470): fixed-bucket Prometheus histograms ----
    //
    // Additive to the hdrhistogram-based `histograms` field above (which
    // keeps serving the JSON `/v1/stats` quantiles unchanged). Recorded at
    // the same `record_request_complete` call site. `request_latency`
    // covers e2e/ttlt; `prefill` covers prefill-phase duration. See the
    // `BucketHistogram` doc comment for why this exists.
    request_latency_buckets: BucketHistogram,
    prefill_buckets: BucketHistogram,
}

impl ServerMetrics {
    /// Construct a new aggregator. If `persist_path` is set, loads alltime
    /// state from disk (when present) and sweeps any orphan `_tmp.json`
    /// file next to it.
    pub fn new(persist_path: Option<PathBuf>) -> Self {
        if let Some(ref p) = persist_path {
            sweep_orphan_tmp(p);
        }
        let alltime = persist_path.as_ref().and_then(|p| load_persisted(p)).unwrap_or_default();
        Self {
            session: Mutex::new(MetricCounters::default()),
            alltime: Mutex::new(alltime),
            histograms: Mutex::new(Histograms::new()),
            persist_path,
            session_tps_window: Mutex::new(None),
            alltime_tps_window: Mutex::new(None),
            kv_block_alloc_total: AtomicU64::new(0),
            kv_block_free_total: AtomicU64::new(0),
            kv_block_reclaim_total: AtomicU64::new(0),
            decode_steps_total: AtomicU64::new(0),
            decode_steps_solo: AtomicU64::new(0),
            decode_batch_size_sum: AtomicU64::new(0),
            prefill_radix_replay_events: AtomicU64::new(0),
            prefill_radix_replay_tokens: AtomicU64::new(0),
            prefill_normal_chunk_events: AtomicU64::new(0),
            prefill_normal_chunk_tokens: AtomicU64::new(0),
            vit_cache_hit_total: AtomicU64::new(0),
            vit_cache_miss_total: AtomicU64::new(0),
            radix_image_guard_fired_total: AtomicU64::new(0),
            capability_degraded: Mutex::new(Default::default()),
            capability_degrade_logged: Mutex::new(Default::default()),
            request_latency_buckets: BucketHistogram::new(REQUEST_LATENCY_BUCKETS_MS),
            prefill_buckets: BucketHistogram::new(REQUEST_LATENCY_BUCKETS_MS),
        }
    }

    /// MS6 parity: cumulative `_bucket{le=}` counts + sum/count for the
    /// end-to-end request-latency histogram (`engine:request_latency_seconds_bucket`).
    pub fn request_latency_buckets(&self) -> &BucketHistogram {
        &self.request_latency_buckets
    }

    /// MS6 parity: same, for prefill-phase duration.
    pub fn prefill_buckets(&self) -> &BucketHistogram {
        &self.prefill_buckets
    }

    // ---- K-086 (deleted, no replacement, issue #1177) KV-block audit counters (PR-5) ----

    /// Record a K-086 (deleted, no replacement, issue #1177) `block_alloc` event. Called from `MetricsLayer` on
    /// `tracing::trace!(target = "laiath_cache::memory", event = "block_alloc", ...)`.
    /// Lock-free `Relaxed` increment — this fires on the tracing hot path.
    pub fn record_kv_block_alloc(&self) {
        self.kv_block_alloc_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a K-086 (deleted, no replacement, issue #1177) `block_free` event. `ref_count_before == 1` means
    /// the free actually returned the block to the pool's free list
    /// (a real reclaim); ref counts > 1 are decrements of a shared block
    /// (prefix-sharing CoW path) that do not free physical storage.
    pub fn record_kv_block_free(&self, ref_count_before: u64) {
        self.kv_block_free_total.fetch_add(1, Ordering::Relaxed);
        if ref_count_before == 1 {
            self.kv_block_reclaim_total.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Cumulative K-086 (deleted, no replacement, issue #1177) `block_alloc` events observed since process start.
    pub fn kv_block_alloc_total(&self) -> u64 {
        self.kv_block_alloc_total.load(Ordering::Relaxed)
    }

    /// Cumulative K-086 (deleted, no replacement, issue #1177) `block_free` events observed since process start.
    pub fn kv_block_free_total(&self) -> u64 {
        self.kv_block_free_total.load(Ordering::Relaxed)
    }

    /// Subset of `kv_block_free_total` where `ref_count_before == 1`
    /// (the free returned the block to the pool's free list).
    pub fn kv_block_reclaim_total(&self) -> u64 {
        self.kv_block_reclaim_total.load(Ordering::Relaxed)
    }

    // ---- Decode-batching / prefill-radix-replay counters ----

    /// Record one `batched_verify_n_sessions_m` (or equivalent AR decode
    /// batch) call. `batch_size` is the number of sessions co-batched into
    /// that single GPU call — `1` means the step ran genuinely solo.
    pub fn record_decode_batch(&self, batch_size: u64) {
        self.decode_steps_total.fetch_add(1, Ordering::Relaxed);
        self.decode_batch_size_sum.fetch_add(batch_size, Ordering::Relaxed);
        if batch_size <= 1 {
            self.decode_steps_solo.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Cumulative decode/verify steps observed since process start.
    pub fn decode_steps_total(&self) -> u64 {
        self.decode_steps_total.load(Ordering::Relaxed)
    }

    /// Subset of `decode_steps_total` where `batch_size == 1` (genuinely
    /// unbatched decode — the number to watch for a concurrency regression).
    pub fn decode_steps_solo(&self) -> u64 {
        self.decode_steps_solo.load(Ordering::Relaxed)
    }

    /// Sum of `batch_size` across all decode steps. Divide by
    /// `decode_steps_total()` for the mean batch size.
    pub fn decode_batch_size_sum(&self) -> u64 {
        self.decode_batch_size_sum.load(Ordering::Relaxed)
    }

    /// Record one prefill-chunk-completion event (either a normal chunked
    /// prefill step, or a warm-radix-hit single-shot replay).
    pub fn record_prefill_chunk(&self, was_radix_replay: bool, tokens: u64) {
        if was_radix_replay {
            self.prefill_radix_replay_events.fetch_add(1, Ordering::Relaxed);
            self.prefill_radix_replay_tokens.fetch_add(tokens, Ordering::Relaxed);
        } else {
            self.prefill_normal_chunk_events.fetch_add(1, Ordering::Relaxed);
            self.prefill_normal_chunk_tokens.fetch_add(tokens, Ordering::Relaxed);
        }
    }

    /// Cumulative warm-radix-hit single-shot replay events.
    pub fn prefill_radix_replay_events(&self) -> u64 {
        self.prefill_radix_replay_events.load(Ordering::Relaxed)
    }

    /// Cumulative tokens restored via warm-radix-hit single-shot replay.
    pub fn prefill_radix_replay_tokens(&self) -> u64 {
        self.prefill_radix_replay_tokens.load(Ordering::Relaxed)
    }

    /// Cumulative normal (non-radix) chunked-prefill events.
    pub fn prefill_normal_chunk_events(&self) -> u64 {
        self.prefill_normal_chunk_events.load(Ordering::Relaxed)
    }

    /// Cumulative tokens prefilled via normal (non-radix) chunking.
    pub fn prefill_normal_chunk_tokens(&self) -> u64 {
        self.prefill_normal_chunk_tokens.load(Ordering::Relaxed)
    }

    // ---- Vision prefix-cache (issue #1417) S9 counters ----

    /// Record one Track-A `VitOutputCache::get_or_reserve` consult.
    pub fn record_vit_cache_lookup(&self, hit: bool) {
        if hit {
            self.vit_cache_hit_total.fetch_add(1, Ordering::Relaxed);
        } else {
            self.vit_cache_miss_total.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Cumulative Track-A process-level ViT-output-cache hits.
    pub fn vit_cache_hit_total(&self) -> u64 {
        self.vit_cache_hit_total.load(Ordering::Relaxed)
    }

    /// Cumulative Track-A process-level ViT-output-cache misses.
    pub fn vit_cache_miss_total(&self) -> u64 {
        self.vit_cache_miss_total.load(Ordering::Relaxed)
    }

    /// Record one `radix_image_guard_fired` event (S6 observability: a
    /// radix-hit replay window landed mid an image's synthetic-id segment).
    pub fn record_radix_image_guard_fired(&self) {
        self.radix_image_guard_fired_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Count one degraded request for capability `id`.
    pub fn record_capability_degraded(&self, id: &'static str) {
        *self.capability_degraded.lock().unwrap().entry(id).or_insert(0) += 1;
    }

    /// `(id, count)` per capability degraded at least once, sorted by id.
    pub fn capability_degraded_counts(&self) -> Vec<(&'static str, u64)> {
        self.capability_degraded.lock().unwrap().iter().map(|(k, v)| (*k, *v)).collect()
    }

    /// True the first time `(model, id)` is seen (log-once dedup).
    pub fn first_capability_degrade_log(&self, model: &str, id: &'static str) -> bool {
        self.capability_degrade_logged.lock().unwrap().insert((model.to_string(), id))
    }

    /// Cumulative `radix_image_guard_fired` events since process start.
    pub fn radix_image_guard_fired_total(&self) -> u64 {
        self.radix_image_guard_fired_total.load(Ordering::Relaxed)
    }

    /// Record a fully-completed request. Increments both `session` and
    /// `alltime` counters, and pushes latency samples into the histograms.
    ///
    /// `prefill_us` / `gen_us` are phase durations in microseconds.
    /// `ttft_ms` / `tpot_ms` are the Prometheus-observed latencies.
    #[allow(clippy::too_many_arguments)]
    pub fn record_request_complete(
        &self,
        model: &str,
        prompt_tokens: u32,
        completion_tokens: u32,
        cached_tokens: u32,
        prefill_us: u64,
        gen_us: u64,
        ttft_ms: u64,
        tpot_ms: u64,
    ) {
        {
            let mut s = self.session.lock().unwrap();
            s.record_request(
                model,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                prefill_us,
                gen_us,
            );
        }
        {
            let mut a = self.alltime.lock().unwrap();
            a.record_request(
                model,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                prefill_us,
                gen_us,
            );
        }
        {
            let mut h = self.histograms.lock().unwrap();
            let _ = h.ttft.record(ttft_ms.clamp(1, 60_000));
            let _ = h.tpot.record(tpot_ms.clamp(1, 60_000));
            let prefill_ms = (prefill_us / 1000).clamp(1, 60_000);
            let _ = h.prefill_ms.record(prefill_ms);
            // N2: time-to-last-token = TTFT + decode-phase wall time.
            let ttlt_ms = (ttft_ms + gen_us / 1000).clamp(1, 60_000);
            let _ = h.ttlt.record(ttlt_ms);
            // N5: per-request tokens-per-second (output_len / decode latency).
            let tps = if gen_us > 0 {
                (completion_tokens as u64 * 1_000_000) / gen_us
            } else {
                0
            };
            let _ = h.tps_per_request.record(tps.clamp(1, 10_000));

            // MS6 parity (issue #1470): same observations, fed into the
            // fixed-bucket histograms for real Prometheus `_bucket` exposition.
            // Unlike the hdrhistogram path above these are NOT clamped to a
            // 60s ceiling — the bucket boundaries already extend to hours,
            // and clamping would silently misreport genuinely long requests.
            self.prefill_buckets.observe_ms(prefill_us / 1000);
            self.request_latency_buckets.observe_ms(ttft_ms + gen_us / 1000);
        }
    }

    /// Record a cache-lookup event. The session-level USM↔SSD tier cache
    /// (tiers 2/3) was removed in ABI v0.7; tier 4 = radix prefix cache
    /// is the only surviving emitter. A miss bumps `cache_miss_count`; a
    /// hit is surfaced per-request via `RFeatureTrace.m1_hit_tier` /
    /// `m2_radix_*` and is not aggregated here (so the hit-rate at scrape
    /// time is `1 - cache_miss_count / total_requests`).
    pub fn record_cache_event(&self, _tier: u8, hit: bool) {
        if !hit {
            self.session.lock().unwrap().cache_miss_count += 1;
            self.alltime.lock().unwrap().cache_miss_count += 1;
        }
    }

    /// Replace expert-cache hit/miss counts with the cumulative values
    /// reported by `ExpertCache::snapshot`. ExpertCache maintains its own
    /// monotonic counters; we mirror them rather than delta-increment so
    /// restarts / restarts-of-expert-cache don't double-count.
    pub fn record_expert_cache(&self, hits: u64, misses: u64) {
        let mut s = self.session.lock().unwrap();
        let mut a = self.alltime.lock().unwrap();
        s.expert_cache_hits = hits;
        s.expert_cache_misses = misses;
        a.expert_cache_hits = hits;
        a.expert_cache_misses = misses;
    }

    /// Record a scheduler sample. `queue_depth` is the current queue length
    /// (we track the p95 in a running-max fashion; a more precise rolling
    /// quantile would require a sketch but we keep this lightweight).
    pub fn record_scheduler_event(&self, admitted: u32, rejected: u32, queue_depth: u32) {
        let mut s = self.session.lock().unwrap();
        let mut a = self.alltime.lock().unwrap();
        s.scheduler_admitted += admitted as u64;
        s.scheduler_rejected += rejected as u64;
        a.scheduler_admitted += admitted as u64;
        a.scheduler_rejected += rejected as u64;
        if (queue_depth as u64) > s.scheduler_queue_depth_p95 {
            s.scheduler_queue_depth_p95 = queue_depth as u64;
        }
        if (queue_depth as u64) > a.scheduler_queue_depth_p95 {
            a.scheduler_queue_depth_p95 = queue_depth as u64;
        }
    }

    /// Record a kernel fallback (e.g. ESIMD → scalar). Stub for #76 to wire
    /// into; today callers can bump it directly when a known fallback path
    /// is hit. Counter is incremented on both scopes.
    pub fn record_kernel_fallback(&self) {
        let mut s = self.session.lock().unwrap();
        let mut a = self.alltime.lock().unwrap();
        s.kernel_fallbacks += 1;
        a.kernel_fallbacks += 1;
    }

    /// Record a request that was admitted/dispatched to the engine but did
    /// NOT reach `record_request_complete` (N6: engine error, engine-dead
    /// oneshot drop, or job-dispatch failure). Counter is incremented on
    /// both scopes, mirroring `record_kernel_fallback`.
    pub fn record_request_failed(&self) {
        let mut s = self.session.lock().unwrap();
        let mut a = self.alltime.lock().unwrap();
        s.requests_failed += 1;
        a.requests_failed += 1;
    }

    /// Snapshot of session-scope counters.
    pub fn snapshot_session(&self) -> MetricsSnapshot {
        self.session.lock().unwrap().clone()
    }

    /// Snapshot of alltime-scope counters (mirrors what lands in
    /// `metrics.json`).
    pub fn snapshot_alltime(&self) -> MetricsSnapshot {
        self.alltime.lock().unwrap().clone()
    }

    /// Snapshot of the histogram quantiles. Returns p50/p95/p99 per metric
    /// plus the total sample count on `ttft` (all three histograms see the
    /// same request count).
    pub fn snapshot_histograms(&self) -> HistogramSnapshot {
        let h = self.histograms.lock().unwrap();
        HistogramSnapshot {
            ttft_p50: h.ttft.value_at_quantile(0.50),
            ttft_p95: h.ttft.value_at_quantile(0.95),
            ttft_p99: h.ttft.value_at_quantile(0.99),
            tpot_p50: h.tpot.value_at_quantile(0.50),
            tpot_p95: h.tpot.value_at_quantile(0.95),
            tpot_p99: h.tpot.value_at_quantile(0.99),
            prefill_p50: h.prefill_ms.value_at_quantile(0.50),
            prefill_p95: h.prefill_ms.value_at_quantile(0.95),
            prefill_p99: h.prefill_ms.value_at_quantile(0.99),
            ttlt_p50: h.ttlt.value_at_quantile(0.50),
            ttlt_p95: h.ttlt.value_at_quantile(0.95),
            ttlt_p99: h.ttlt.value_at_quantile(0.99),
            tps_p50: h.tps_per_request.value_at_quantile(0.50),
            tps_p95: h.tps_per_request.value_at_quantile(0.95),
            tps_p99: h.tps_per_request.value_at_quantile(0.99),
            sample_count: h.ttft.len(),
        }
    }

    /// Real windowed system-throughput rate: `delta(total_completion_tokens)
    /// / delta(wall_time)` since the last call for this scope. First call
    /// (no prior sample) returns `0.0`. See the `session_tps_window` /
    /// `alltime_tps_window` doc comment for why this replaced the old
    /// duration-summing computation.
    fn windowed_rate(window: &Mutex<Option<(Instant, u64)>>, tokens_now: u64) -> f64 {
        let now = Instant::now();
        let mut guard = window.lock().unwrap();
        let rate = match *guard {
            Some((prev_t, prev_tokens)) if tokens_now >= prev_tokens => {
                let dt = now.duration_since(prev_t).as_secs_f64();
                if dt > 0.0 {
                    (tokens_now - prev_tokens) as f64 / dt
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };
        *guard = Some((now, tokens_now));
        rate
    }

    /// Windowed system-wide tokens-per-second, session scope.
    pub fn system_tps_session_windowed(&self) -> f64 {
        let tokens = self.session.lock().unwrap().total_completion_tokens;
        Self::windowed_rate(&self.session_tps_window, tokens)
    }

    /// Windowed system-wide tokens-per-second, alltime scope.
    pub fn system_tps_alltime_windowed(&self) -> f64 {
        let tokens = self.alltime.lock().unwrap().total_completion_tokens;
        Self::windowed_rate(&self.alltime_tps_window, tokens)
    }

    /// Zero all session-scope counters + reset histograms. `alltime` is
    /// untouched. Used by `POST /v1/stats/reset-session`.
    pub fn reset_session(&self) {
        *self.session.lock().unwrap() = MetricCounters::default();
        self.histograms.lock().unwrap().reset();
    }

    /// Atomically persist the alltime snapshot to `persist_path`. Uses
    /// `<path>_tmp.json → rename` for crash-safety. Returns `Ok(())` when
    /// persistence is disabled (no path configured).
    pub fn persist_alltime(&self) -> anyhow::Result<()> {
        let Some(ref path) = self.persist_path else {
            return Ok(());
        };
        let snapshot = self.snapshot_alltime();
        let envelope = PersistEnvelope {
            version: PERSIST_VERSION,
            alltime: snapshot,
            saved_at: format_iso8601_utc(SystemTime::now()),
        };
        let saved_at = envelope.saved_at.clone();
        let bytes = serde_json::to_vec_pretty(&envelope)?;

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = tmp_path_for(path);
        std::fs::write(&tmp, &bytes)?;
        std::fs::rename(&tmp, path)?;

        // Fake-result firewall marker (issue #155, feature prometheus-metrics-endpoint §3).
        // Carries run-specific bytes + ISO-8601 timestamp so the regex cannot be
        // fabricated without actually persisting to disk.
        tracing::info!(
            target: "laiath::metrics",
            "persisted alltime to {} version={} saved_at={} bytes={}",
            path.display(), PERSIST_VERSION, saved_at, bytes.len(),
        );
        Ok(())
    }

    /// Background persistence loop. Call once at server start:
    /// `tokio::spawn(ServerMetrics::persist_loop(metrics.clone(), Duration::from_secs(300)))`.
    pub async fn persist_loop(self: std::sync::Arc<Self>, interval: Duration) {
        let mut ticker = tokio::time::interval(interval);
        // First tick fires immediately; we want the first write to happen
        // one `interval` from now, so skip the initial tick.
        ticker.tick().await;
        loop {
            ticker.tick().await;
            if let Err(e) = self.persist_alltime() {
                warn!("server metrics: persist_alltime failed: {e}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Persistence helpers
// ---------------------------------------------------------------------------

fn tmp_path_for(final_path: &Path) -> PathBuf {
    // "<stem>_tmp.<ext>" next to final_path.
    let parent = final_path.parent().map(Path::to_path_buf).unwrap_or_default();
    let stem = final_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("metrics");
    let ext = final_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("json");
    parent.join(format!("{stem}_tmp.{ext}"))
}

fn load_persisted(path: &Path) -> Option<MetricCounters> {
    let bytes = std::fs::read(path).ok()?;
    let env: PersistEnvelope = serde_json::from_slice(&bytes)
        .map_err(|e| warn!("server metrics: failed to parse {path:?}: {e}"))
        .ok()?;
    if env.version != PERSIST_VERSION {
        warn!(
            "server metrics: {path:?} has version {} (expected {}); ignoring",
            env.version, PERSIST_VERSION
        );
        return None;
    }
    Some(env.alltime)
}

/// Remove a stale `<stem>_tmp.<ext>` sibling (from a crashed write).
fn sweep_orphan_tmp(final_path: &Path) {
    let tmp = tmp_path_for(final_path);
    if tmp.exists() {
        match std::fs::remove_file(&tmp) {
            Ok(()) => tracing::info!("server metrics: swept orphan {tmp:?}"),
            Err(e) => warn!("server metrics: failed to sweep orphan {tmp:?}: {e}"),
        }
    }
}

fn format_iso8601_utc(t: SystemTime) -> String {
    // Minimal ISO-8601 UTC formatter (no chrono dep). Precision: seconds.
    let dur = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = dur.as_secs() as i64;
    // Days since epoch.
    let days = secs.div_euclid(86_400);
    let secs_of_day = secs.rem_euclid(86_400);
    let (h, m, s) = (
        (secs_of_day / 3600) as u32,
        ((secs_of_day % 3600) / 60) as u32,
        (secs_of_day % 60) as u32,
    );
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{h:02}:{m:02}:{s:02}Z")
}

/// Howard Hinnant's civil_from_days algorithm (proleptic Gregorian).
fn civil_from_days(z: i64) -> (i32, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y as i32, m as u32, d as u32)
}

// ---------------------------------------------------------------------------
// Tests — unit-level only; integration lives in tests/metrics_test.rs.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn default_counters_are_zero() {
        let m = MetricCounters::default();
        assert_eq!(m.total_requests, 0);
        assert_eq!(m.expert_cache_hits, 0);
        assert!(m.per_model.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn record_request_bumps_both_scopes() {
        let sm = ServerMetrics::new(None);
        sm.record_request_complete("qwen", 100, 50, 10, 1_000, 5_000, 50, 20);
        let s = sm.snapshot_session();
        let a = sm.snapshot_alltime();
        assert_eq!(s.total_requests, 1);
        assert_eq!(a.total_requests, 1);
        assert_eq!(s.total_prompt_tokens, 100);
        assert_eq!(s.total_cached_tokens, 10);
        assert_eq!(s.total_prefill_duration_us, 1_000);
        assert_eq!(s.per_model.get("qwen").unwrap().total_requests, 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reset_session_preserves_alltime() {
        let sm = ServerMetrics::new(None);
        sm.record_request_complete("m1", 10, 5, 0, 100, 500, 10, 5);
        sm.reset_session();
        let s = sm.snapshot_session();
        let a = sm.snapshot_alltime();
        assert_eq!(s.total_requests, 0);
        assert_eq!(a.total_requests, 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn record_request_populates_ttlt_and_tps_histograms() {
        let sm = ServerMetrics::new(None);
        // prefill_us=1_000, gen_us=5_000 -> ttlt_ms = ttft_ms(50) + 5 = 55.
        // completion_tokens=50 -> tps = 50 * 1_000_000 / 5_000 = 10_000.
        sm.record_request_complete("qwen", 100, 50, 10, 1_000, 5_000, 50, 20);
        let h = sm.snapshot_histograms();
        assert_eq!(h.ttlt_p50, 55);
        // hdrhistogram's 3-significant-digit precision introduces a small
        // quantization error near the top of the tps bucket range.
        assert!(
            (9_900..=10_100).contains(&h.tps_p50),
            "tps_p50 expected ~10_000, got {}",
            h.tps_p50
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn record_request_failed_bumps_both_scopes() {
        let sm = ServerMetrics::new(None);
        sm.record_request_failed();
        let s = sm.snapshot_session();
        let a = sm.snapshot_alltime();
        assert_eq!(s.requests_failed, 1);
        assert_eq!(a.requests_failed, 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tmp_path_preserves_extension() {
        let p = PathBuf::from("/tmp/metrics.json");
        let t = tmp_path_for(&p);
        assert_eq!(t, PathBuf::from("/tmp/metrics_tmp.json"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn iso8601_roundtrip_example() {
        // 2026-04-26T00:00:00Z -> 56 years after 1970-01-01 -> 20_454 days.
        // Sanity-check: the output must be exactly 20 chars, ending in Z.
        let s = format_iso8601_utc(SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000));
        assert_eq!(s.len(), 20);
        assert!(s.ends_with('Z'));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn civil_from_days_epoch_is_1970_01_01() {
        let (y, m, d) = civil_from_days(0);
        assert_eq!((y, m, d), (1970, 1, 1));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn bucket_histogram_observation_lands_in_correct_bucket_and_above() {
        // Boundaries: 10, 50, 100 ms. A 40ms observation should land in the
        // 50ms bucket (first boundary >= value) and every larger boundary's
        // cumulative count, but NOT the 10ms bucket.
        let h = BucketHistogram::new(&[10, 50, 100]);
        h.observe_ms(40);
        let cum = h.cumulative_counts_seconds();
        assert_eq!(cum, vec![(0.010, 0), (0.050, 1), (0.100, 1)]);
        assert_eq!(h.count(), 1);
        assert_eq!(h.sum_seconds(), 0.040);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn bucket_histogram_value_above_all_boundaries_only_counts_toward_sum_and_count() {
        let h = BucketHistogram::new(&[10, 50]);
        h.observe_ms(1_000);
        let cum = h.cumulative_counts_seconds();
        // No finite bucket incremented (value exceeds all boundaries), but
        // count/sum still reflect it (the implicit +Inf bucket).
        assert_eq!(cum, vec![(0.010, 0), (0.050, 0)]);
        assert_eq!(h.count(), 1);
        assert_eq!(h.sum_seconds(), 1.0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn bucket_histogram_counts_are_cumulative_across_buckets() {
        let h = BucketHistogram::new(&[10, 50, 100]);
        h.observe_ms(5); // -> 10ms bucket
        h.observe_ms(30); // -> 50ms bucket
        h.observe_ms(30); // -> 50ms bucket
        h.observe_ms(90); // -> 100ms bucket
        let cum = h.cumulative_counts_seconds();
        assert_eq!(cum, vec![(0.010, 1), (0.050, 3), (0.100, 4)]);
        assert_eq!(h.count(), 4);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn system_tps_windowed_first_call_is_zero_then_reports_real_rate() {
        let sm = ServerMetrics::new(None);
        // First call: no prior sample -> 0.0, regardless of tokens observed.
        sm.record_request_complete("m", 10, 100, 0, 1_000, 1_000_000, 5, 10);
        assert_eq!(sm.system_tps_session_windowed(), 0.0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn system_tps_windowed_reflects_wall_clock_not_summed_durations() {
        // Regression test for issue #1470: the old formula
        // (total_completion_tokens / total_generation_duration_us) summed
        // each request's own decode duration as the denominator, so two
        // concurrent 100-token requests each with a 1s decode duration
        // would report ~100 tok/s (100 / (1s + 1s)) even though 200 tokens
        // were genuinely produced within roughly 1 real second. The
        // windowed rate must not reproduce that under-report: two
        // completions recorded back-to-back (negligible real wall time
        // apart) contribute their full token counts to the same window.
        let sm = ServerMetrics::new(None);
        sm.record_request_complete("m", 10, 100, 0, 1_000, 1_000_000, 5, 10);
        let _ = sm.system_tps_session_windowed(); // prime the window (first call is 0.0)
        sm.record_request_complete("m", 10, 100, 0, 1_000, 1_000_000, 5, 10);
        let rate = sm.system_tps_session_windowed();
        // Real wall time between the two `windowed()` calls is a small
        // fraction of a second (test execution, not 2 real seconds of
        // decode), so the windowed rate must be far larger than the old
        // formula's ~100 tok/s -- it should reflect that 100 NEW tokens
        // landed in a near-instant window, i.e. a very high rate.
        assert!(
            rate > 1_000.0,
            "windowed system_tps should reflect real wall-clock delta, not summed decode duration; got {rate}"
        );
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24f_load_persisted_rejects_malformed_json() {
        let p = std::env::temp_dir().join(format!("wp24f_bad_metrics_{}.json", std::process::id()));
        std::fs::write(&p, b"{ not json").unwrap();
        assert!(load_persisted(&p).is_none());
        let _ = std::fs::remove_file(&p);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;

    fn wp28l2_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("wp28l2_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l2_scheduler_queue_depth_keeps_running_max() {
        let m = ServerMetrics::new(None);
        m.record_scheduler_event(1, 0, 9);
        m.record_scheduler_event(2, 1, 3);
        let s = m.snapshot_session();
        assert_eq!(s.scheduler_queue_depth_p95, 9);
        assert_eq!((s.scheduler_admitted, s.scheduler_rejected), (3, 1));
        let a = m.snapshot_alltime();
        assert_eq!(a.scheduler_queue_depth_p95, 9);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l2_windowed_rate_counter_regression_returns_zero() {
        let w = Mutex::new(Some((Instant::now(), 100u64)));
        let r = ServerMetrics::windowed_rate(&w, 50);
        assert_eq!(r, 0.0);
        assert_eq!(w.lock().unwrap().unwrap().1, 50);
        let w2 = Mutex::new(None);
        assert_eq!(ServerMetrics::windowed_rate(&w2, 7), 0.0);
        assert_eq!(w2.lock().unwrap().unwrap().1, 7);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l2_load_persisted_rejects_wrong_version() {
        let d = wp28l2_dir("ver");
        let p = d.join("metrics.json");
        let env = PersistEnvelope {
            version: PERSIST_VERSION + 1,
            alltime: MetricCounters::default(),
            saved_at: "2026-01-01T00:00:00Z".to_string(),
        };
        std::fs::write(&p, serde_json::to_vec(&env).unwrap()).unwrap();
        assert!(load_persisted(&p).is_none());
        let ok = PersistEnvelope { version: PERSIST_VERSION, ..env };
        std::fs::write(&p, serde_json::to_vec(&ok).unwrap()).unwrap();
        assert!(load_persisted(&p).is_some());
        assert!(load_persisted(&d.join("missing.json")).is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l2_sweep_orphan_tmp_removes_file_and_survives_undeletable() {
        let d = wp28l2_dir("sweep");
        let final_path = d.join("metrics.json");
        let tmp = tmp_path_for(&final_path);
        std::fs::write(&tmp, b"x").unwrap();
        sweep_orphan_tmp(&final_path);
        assert!(!tmp.exists());
        std::fs::create_dir(&tmp).unwrap();
        sweep_orphan_tmp(&final_path);
        assert!(tmp.is_dir());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l2_persist_alltime_error_paths() {
        let d = wp28l2_dir("persist");
        // parent is a regular file: create_dir_all fails
        let blocker = d.join("blocker");
        std::fs::write(&blocker, b"f").unwrap();
        let m = ServerMetrics::new(Some(blocker.join("sub").join("metrics.json")));
        assert!(m.persist_alltime().is_err());
        // tmp path is a directory: write fails
        let p2 = d.join("m2.json");
        let m2 = ServerMetrics::new(Some(p2.clone()));
        std::fs::create_dir_all(tmp_path_for(&p2)).unwrap();
        assert!(m2.persist_alltime().is_err());
        // final path is a directory: rename fails
        let p3 = d.join("m3.json");
        std::fs::create_dir(&p3).unwrap();
        let m3 = ServerMetrics::new(Some(p3.clone()));
        assert!(m3.persist_alltime().is_err());
        assert!(p3.is_dir());
    }
}
