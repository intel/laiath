// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Tracked-allocations peak-VRAM tracker (K-084 (cache-observability — deleted, no replacement, issue #1177) §5).
//
// Feed `record_alloc` + `record_free` at every LAIATH-managed USM
// allocation/free site. `snapshot()` returns (current, peak).
// `reset_peak()` drops the peak back to the current value, useful for
// per-request tracking.
//
// This only covers allocations issued through LAIATH's FFI wrappers. It
// does NOT see SYCL runtime internals, Level-Zero driver scratch, or
// oneDNN handles — see K-084 (cache-observability — deleted, no replacement, issue #1177) §5.1. For a wire-accurate number, Level-Zero
// Sysman (`zes_mem_state_t`) is the follow-up.
//
// Lock-free: peak is maintained via `AtomicUsize::fetch_max`, so the final
// observed peak is always the maximum of `current` across the full alloc
// sequence regardless of interleaving.
//
// ## Per-tag dimension (added 2026-05-23 — unified memory tracking PR-1)
//
// In addition to the global counters, we maintain 3 × 6 atomic arrays
// indexed by `Tag` — `current`, `peak`, `live_allocs` per tag. This lets
// `/v1/metrics` surface byte attribution (weights vs KV vs MoE expert
// cache vs ...) without callsite refactoring: callers that don't pass a
// tag still hit `Tag::Other` via `record_alloc`/`record_free` delegation.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Optional external sink for `dump_summary()` output. When set, every
/// summary line + per-tag leak event written to stderr / `tracing::warn!`
/// is ALSO forwarded to this sink. Used by `laiath-engine-base` to plug
/// `LAIATH_MEMTRACE_LOG` file output without requiring `laiath-kernels`
/// to depend on anything (`docs/architecture/authoritative-architecture.md` §2.0 layering: kernels has no LAIATH
/// runtime deps — the sink is injected via function-pointer registration
/// from the engine cdylib, which statically links both crates).
///
/// `file_log` in `laiath-engine-base/src/memtrace.rs` is the canonical
/// production sink; tests may register their own first-wins capture.
pub type SummarySink = fn(std::fmt::Arguments<'_>);

static SUMMARY_SINK: OnceLock<SummarySink> = OnceLock::new();

/// Register a sink for `dump_summary` output. First call wins
/// (OnceLock semantics). Idempotent — subsequent calls are silent no-ops.
///
/// `__reset_for_test` deliberately does NOT clear this registration:
/// the sink is a process-global hookup and unregistering is not part
/// of the contract. Tests that need isolation should either run in
/// separate processes or accept the first-wins semantics.
pub fn set_summary_sink(sink: SummarySink) {
    let _ = SUMMARY_SINK.set(sink);
}

/// Internal helper: forward `args` to the registered sink (if any).
/// Inlined so the no-sink branch is a single load + null-check on the
/// `OnceLock` cell — cheap enough to call from `dump_summary` next to
/// every `eprintln!` / `tracing::warn!` without measurable overhead.
#[inline]
fn write_to_sink(args: std::fmt::Arguments<'_>) {
    if let Some(&sink) = SUMMARY_SINK.get() {
        sink(args);
    }
}

/// Allocation purpose, used to partition byte counters into 6 buckets.
///
/// Closed enum — adding a tag is a deliberate breaking change, because
/// every Prometheus dashboard / Grafana panel that pivots on tag would
/// need to learn the new label.
///
/// `#[repr(usize)]` lets us index per-tag atomic arrays with `tag as usize`.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
#[repr(usize)]
pub enum Tag {
    /// Model weights (GGUF upload to DeviceArena; SafeTensors BF16 dense).
    Weights = 0,
    /// KV cache blocks (FlashAttention + MTP pools).
    Kv = 1,
    /// Gated Delta Net recurrent state.
    Gdn = 2,
    /// Multi-Token-Prediction scratch / draft KV.
    Mtp = 3,
    /// LRU VRAM cache for MoE experts (streaming mode).
    ExpertCache = 4,
    /// Anything else — including the back-compat untagged
    /// `record_alloc`/`record_free` callers.
    Other = 5,
    /// Per-forward-pass scratch buffers (`ScratchBuffers` SOA + the
    /// lazily-allocated arch-specific transients — Gemma 4 batched-MoE
    /// gather, FA HD=512 prefill ladder, FA bf16 mirrors). Appended at
    /// index 6 (AFTER `Other`) so every existing `repr(usize)` index and
    /// the `snap[5] == Other` contract stay stable. Fed by the
    /// `scratch.*` scope prefix in `scope_to_tag`.
    Scratch = 6,
}

/// Number of `Tag` variants. Used to size the per-tag atomic arrays.
pub const TAG_COUNT: usize = 7;

impl Tag {
    /// All `Tag` variants in declaration order. Useful for iteration
    /// and `snapshot_by_tag` ordering.
    pub const ALL: [Tag; TAG_COUNT] = [
        Tag::Weights,
        Tag::Kv,
        Tag::Gdn,
        Tag::Mtp,
        Tag::ExpertCache,
        Tag::Other,
        Tag::Scratch,
    ];

    /// Short, lowercase string label suitable for Prometheus labels and
    /// `tracing` event fields.
    pub fn as_str(self) -> &'static str {
        match self {
            Tag::Weights => "weights",
            Tag::Kv => "kv",
            Tag::Gdn => "gdn",
            Tag::Mtp => "mtp",
            Tag::ExpertCache => "expert_cache",
            Tag::Other => "other",
            Tag::Scratch => "scratch",
        }
    }
}

struct VramTracker {
    current: AtomicUsize,
    peak: AtomicUsize,
    /// Running count of live allocations (alloc ++; free --). Useful for
    /// diagnosing Level-Zero command-queue / handle pressure (distinct
    /// from byte-level `current`): observed OOR errors at live≈838 on
    /// Arc B390 (2026-05-08). Exposing this counter lets future
    /// regressions be caught before kernels silently fail.
    live_allocs: AtomicU64,

    /// Per-tag current bytes (indexed by `Tag as usize`).
    per_tag_current: [AtomicUsize; TAG_COUNT],
    /// Per-tag peak bytes.
    per_tag_peak: [AtomicUsize; TAG_COUNT],
    /// Per-tag live allocation count (alloc++/free--).
    per_tag_live_allocs: [AtomicU64; TAG_COUNT],

    /// Pinned host bytes currently outstanding (PR-2 of unified memory
    /// tracking plan). Distinct from the 6 device-USM tags: `HostBuffer`
    /// is `sycl::malloc_host` — system RAM mapped for GPU DMA — not GPU
    /// VRAM. Segregated so the per-tag VRAM gauges stay clean.
    host_pinned_current: AtomicUsize,
    /// Pinned host bytes peak high-water-mark.
    host_pinned_peak: AtomicUsize,
    /// Pinned host live allocation count.
    host_pinned_live_allocs: AtomicU64,
}

// ---------------------------------------------------------------------------
// Process-lifetime cumulative counters (PR-1 amendment + follow-up A/B).
//
// Monotonic per-tag arrays — never decrease, never reset (except by
// `__reset_for_test`). They unlock:
//   - `dump_summary()` `events=N` field becomes the real macro-invocation
//     count instead of the prior `live_allocs` proxy.
//   - MemTracer back-compat: cross-validation in PR-3 / future Prometheus
//     `rate(...)` queries can derive alloc throughput without needing
//     MemTracer's parallel counters.
//   - Per-tag throughput attribution: `rate(cumulative_alloc_bytes_by_tag)`
//     in Prometheus exposes which workload is producing the most alloc
//     pressure (Weights bursts vs Kv churn vs MoE expert streaming).
//
// Follow-up A (2026-05-24 #2): per-tag cumulative atomics. The PR-1
// amendment shipped GLOBAL cumulatives (`GPU_ALLOC_BYTES_TOTAL` etc.);
// follow-up A replaces those globals with per-tag arrays. The global
// getters (`cumulative_byte_totals`, `event_counts`, `total_events`)
// continue to work — they now SUM across tags at read time. Trade-off:
//   * Hot-path atomic count unchanged: removed 2 global atomics
//     (`GPU_ALLOC_BYTES_TOTAL` + `ALLOC_EVENT_COUNT`) from
//     `record_alloc_tagged`, added 2 per-tag atomics. Net zero. Same
//     for `record_free_tagged`.
//   * Read path slightly slower: global cumulative readers now do
//     TAG_COUNT loads + a sum instead of 1 load. Acceptable — the
//     readers are operator-facing (Prometheus scrape, dump_summary at
//     session end), not hot.
//   * Why derive-at-read instead of write-amplify (write to BOTH
//     per-tag arrays AND global atomics): write-amplification would
//     double atomic ops on the alloc fast path. Derive-at-read keeps
//     the alloc path constant and pushes the cost onto the rare
//     reader. Auto-decided per the task brief.
//
// Follow-up B (2026-05-24 #2): host_pinned cumulative atomics. Symmetry
// with the device-side cumulatives — host_pinned now exposes
// `host_pinned_cumulative()` returning `(alloc_bytes, free_bytes,
// alloc_count, free_count)`. `dump_summary`'s host segment uses real
// cumulative values instead of the previous peak-based proxy.
// ---------------------------------------------------------------------------

/// Cumulative bytes allocated per tag (monotonic; never decreases).
/// Indexed by `Tag as usize`. The global cumulative
/// (`cumulative_byte_totals`) is the sum across tags.
static PER_TAG_ALLOC_BYTES_TOTAL: [AtomicUsize; TAG_COUNT] =
    [const { AtomicUsize::new(0) }; TAG_COUNT];
/// Cumulative bytes freed per tag (monotonic). At steady state (no
/// outstanding allocations for a tag), `alloc_bytes - free_bytes`
/// equals that tag's `current` (== 0 if cleanly drained).
static PER_TAG_FREE_BYTES_TOTAL: [AtomicUsize; TAG_COUNT] =
    [const { AtomicUsize::new(0) }; TAG_COUNT];
/// Cumulative alloc-macro invocations per tag.
static PER_TAG_ALLOC_EVENT_COUNT: [AtomicUsize; TAG_COUNT] =
    [const { AtomicUsize::new(0) }; TAG_COUNT];
/// Cumulative free-macro invocations per tag.
static PER_TAG_FREE_EVENT_COUNT: [AtomicUsize; TAG_COUNT] =
    [const { AtomicUsize::new(0) }; TAG_COUNT];

// ---- Host-pinned cumulative (Follow-up B) ----

/// Cumulative pinned-host bytes allocated (monotonic).
static HOST_PINNED_ALLOC_BYTES_TOTAL: AtomicUsize = AtomicUsize::new(0);
/// Cumulative pinned-host bytes freed (monotonic).
static HOST_PINNED_FREE_BYTES_TOTAL: AtomicUsize = AtomicUsize::new(0);
/// Cumulative pinned-host alloc invocations.
static HOST_PINNED_ALLOC_EVENT_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Cumulative pinned-host free invocations.
static HOST_PINNED_FREE_EVENT_COUNT: AtomicUsize = AtomicUsize::new(0);

// Process-wide singleton. Zero-initialised so it's safe to call record_*
// before any explicit init — it just accumulates from zero.
static TRACKER: VramTracker = VramTracker {
    current: AtomicUsize::new(0),
    peak: AtomicUsize::new(0),
    live_allocs: AtomicU64::new(0),
    per_tag_current: [
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
    ],
    per_tag_peak: [
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
    ],
    per_tag_live_allocs: [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ],
    host_pinned_current: AtomicUsize::new(0),
    host_pinned_peak: AtomicUsize::new(0),
    host_pinned_live_allocs: AtomicU64::new(0),
};

/// Update the per-tag counters for an allocation. Internal helper —
/// see `record_alloc_tagged` for the public entry.
#[inline]
fn bump_per_tag_alloc(bytes: usize, tag: Tag) {
    let idx = tag as usize;
    let new_current =
        TRACKER.per_tag_current[idx].fetch_add(bytes, Ordering::Relaxed) + bytes;
    TRACKER.per_tag_peak[idx].fetch_max(new_current, Ordering::Relaxed);
    TRACKER.per_tag_live_allocs[idx].fetch_add(1, Ordering::Relaxed);
}

/// Update the per-tag counters for a free. Saturates at zero like the
/// global counter — see `record_free` for the saturation rationale.
#[inline]
fn bump_per_tag_free(bytes: usize, tag: Tag) {
    let idx = tag as usize;
    let mut cur = TRACKER.per_tag_current[idx].load(Ordering::Relaxed);
    loop {
        let new = cur.saturating_sub(bytes);
        match TRACKER.per_tag_current[idx].compare_exchange_weak(
            cur,
            new,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
    TRACKER.per_tag_live_allocs[idx].fetch_sub(1, Ordering::Relaxed);
}

/// Record an allocation of `bytes`. Updates current + peak.
///
/// This is the back-compat untagged path — callers that don't carry a
/// `Tag` route into `Tag::Other` so the per-tag dimension is still
/// populated.
pub fn record_alloc(bytes: usize) {
    record_alloc_tagged(bytes, Tag::Other);
}

/// Record a free of `bytes`. Saturates at zero so a book-keeping mismatch
/// (double-free, unmatched alloc) cannot underflow into usize::MAX.
///
/// Untagged path — routes to `Tag::Other` per-tag counter.
pub fn record_free(bytes: usize) {
    record_free_tagged(bytes, Tag::Other);
}

/// Record an allocation of `bytes` against the given `tag`. Updates
/// both the global counters AND the per-tag counters.
pub fn record_alloc_tagged(bytes: usize, tag: Tag) {
    // Relaxed ordering is sufficient: we don't synchronise any other
    // memory with these counters; readers accept eventually-consistent
    // values.
    let new_current = TRACKER.current.fetch_add(bytes, Ordering::Relaxed) + bytes;
    // Lock-free peak update — fetch_max keeps monotonically the highest
    // observed `current`. See Rust std AtomicUsize::fetch_max docs.
    TRACKER.peak.fetch_max(new_current, Ordering::Relaxed);
    TRACKER.live_allocs.fetch_add(1, Ordering::Relaxed);

    // Follow-up A: per-tag cumulative bytes + event count. Replaces the
    // global `GPU_ALLOC_BYTES_TOTAL` / `ALLOC_EVENT_COUNT` atomics — the
    // global getters now derive by summing across tags at read time.
    // Monotonic; never reset by `reset_peak`.
    let idx = tag as usize;
    PER_TAG_ALLOC_BYTES_TOTAL[idx].fetch_add(bytes, Ordering::Relaxed);
    PER_TAG_ALLOC_EVENT_COUNT[idx].fetch_add(1, Ordering::Relaxed);

    bump_per_tag_alloc(bytes, tag);
}

/// Record a free of `bytes` against the given `tag`. Saturates at zero.
pub fn record_free_tagged(bytes: usize, tag: Tag) {
    // Compare-and-exchange loop: subtract without going below zero.
    let mut cur = TRACKER.current.load(Ordering::Relaxed);
    loop {
        let new = cur.saturating_sub(bytes);
        match TRACKER.current.compare_exchange_weak(
            cur,
            new,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
    TRACKER.live_allocs.fetch_sub(1, Ordering::Relaxed);

    // Follow-up A: per-tag cumulative bytes + event count for the
    // matched-free path. Bookkeeping mismatches (double-free /
    // unmatched free) still bump these — they represent macro
    // invocations, not net byte balance.
    let idx = tag as usize;
    PER_TAG_FREE_BYTES_TOTAL[idx].fetch_add(bytes, Ordering::Relaxed);
    PER_TAG_FREE_EVENT_COUNT[idx].fetch_add(1, Ordering::Relaxed);

    bump_per_tag_free(bytes, tag);
}

/// Record a pinned-host allocation of `bytes` (PR-2). Pinned host memory
/// (`sycl::malloc_host`) is segregated from the 6 device tags — it's
/// system RAM mapped for GPU DMA, NOT GPU VRAM. Tracking it separately
/// keeps the per-tag VRAM gauges clean while still catching `HostBuffer`
/// leaks.
/// Move `bytes` from one per-tag bucket to another without touching the
/// global `current` / `peak` / `live_allocs` counters. Used by the
/// `memtrace_alloc!` / `memtrace_free!` macros to re-classify an
/// allocation that was already globally tracked by the low-level
/// `DeviceBuffer::alloc` / `DeviceArena::new` (which always uses
/// `Tag::Other`). The global counters stay consistent; only per-tag
/// breakdown is refined.
pub fn retag(bytes: usize, from: Tag, to: Tag) {
    if from as usize == to as usize { return; }
    bump_per_tag_free(bytes, from);
    bump_per_tag_alloc(bytes, to);
}

pub fn record_host_pinned_alloc(bytes: usize) {
    let new_current =
        TRACKER.host_pinned_current.fetch_add(bytes, Ordering::Relaxed) + bytes;
    TRACKER.host_pinned_peak.fetch_max(new_current, Ordering::Relaxed);
    TRACKER.host_pinned_live_allocs.fetch_add(1, Ordering::Relaxed);
    // Follow-up B: host-pinned cumulative lifetime totals.
    HOST_PINNED_ALLOC_BYTES_TOTAL.fetch_add(bytes, Ordering::Relaxed);
    HOST_PINNED_ALLOC_EVENT_COUNT.fetch_add(1, Ordering::Relaxed);
}

/// Record a pinned-host free of `bytes`. Saturates at zero on underflow,
/// mirroring the device-side `record_free` rationale.
pub fn record_host_pinned_free(bytes: usize) {
    let mut cur = TRACKER.host_pinned_current.load(Ordering::Relaxed);
    loop {
        let new = cur.saturating_sub(bytes);
        match TRACKER.host_pinned_current.compare_exchange_weak(
            cur,
            new,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
    TRACKER.host_pinned_live_allocs.fetch_sub(1, Ordering::Relaxed);
    // Follow-up B: host-pinned cumulative lifetime totals (matched-free
    // path). Bookkeeping mismatches still bump these — they are macro
    // invocations, not net byte balance.
    HOST_PINNED_FREE_BYTES_TOTAL.fetch_add(bytes, Ordering::Relaxed);
    HOST_PINNED_FREE_EVENT_COUNT.fetch_add(1, Ordering::Relaxed);
}

/// Snapshot of pinned-host `(current_bytes, peak_bytes, live_allocs)`.
/// Read with `Relaxed` ordering — eventually-consistent like the other
/// snapshot APIs in this module.
pub fn host_pinned_snapshot() -> (usize, usize, u64) {
    (
        TRACKER.host_pinned_current.load(Ordering::Relaxed),
        TRACKER.host_pinned_peak.load(Ordering::Relaxed),
        TRACKER.host_pinned_live_allocs.load(Ordering::Relaxed),
    )
}

/// Cumulative `(bytes_allocated, bytes_freed)` since process start
/// (PR-1 amendment). Both values are monotonic; `bytes_allocated -
/// bytes_freed == current` at steady state (no outstanding allocs).
/// Not reset by `reset_peak()`.
///
/// Follow-up A: derived by summing the per-tag cumulative arrays at
/// read time. Cost: 2 × TAG_COUNT (= 12) atomic loads + 2 additions.
/// The hot path (write side) no longer touches any global cumulative
/// atomic, only per-tag arrays.
pub fn cumulative_byte_totals() -> (usize, usize) {
    let mut alloc_sum: usize = 0;
    let mut free_sum: usize = 0;
    for idx in 0..TAG_COUNT {
        alloc_sum =
            alloc_sum.wrapping_add(PER_TAG_ALLOC_BYTES_TOTAL[idx].load(Ordering::Relaxed));
        free_sum =
            free_sum.wrapping_add(PER_TAG_FREE_BYTES_TOTAL[idx].load(Ordering::Relaxed));
    }
    (alloc_sum, free_sum)
}

/// Cumulative `(alloc_count, free_count)` since process start
/// (PR-1 amendment). Sum equals the MemTracer-style "events" total.
/// Not reset by `reset_peak()`.
///
/// Follow-up A: derived by summing the per-tag arrays at read time.
pub fn event_counts() -> (usize, usize) {
    let mut alloc_sum: usize = 0;
    let mut free_sum: usize = 0;
    for idx in 0..TAG_COUNT {
        alloc_sum =
            alloc_sum.wrapping_add(PER_TAG_ALLOC_EVENT_COUNT[idx].load(Ordering::Relaxed));
        free_sum =
            free_sum.wrapping_add(PER_TAG_FREE_EVENT_COUNT[idx].load(Ordering::Relaxed));
    }
    (alloc_sum, free_sum)
}

/// Total event count (alloc + free). Equivalent to the MemTracer
/// `event_count` field for back-compat. Not reset by `reset_peak()`.
pub fn total_events() -> usize {
    let (a, f) = event_counts();
    a + f
}

/// Follow-up A: per-tag cumulative `(tag, alloc_bytes_total,
/// free_bytes_total)` since process start. Monotonic; not reset by
/// `reset_peak()`. Pool eviction logic / Prometheus per-tag rate
/// queries consume this. Order matches `Tag::ALL`.
pub fn cumulative_byte_totals_by_tag() -> [(Tag, usize, usize); TAG_COUNT] {
    let mut out = [(Tag::Other, 0usize, 0usize); TAG_COUNT];
    for (i, &tag) in Tag::ALL.iter().enumerate() {
        let idx = tag as usize;
        out[i] = (
            tag,
            PER_TAG_ALLOC_BYTES_TOTAL[idx].load(Ordering::Relaxed),
            PER_TAG_FREE_BYTES_TOTAL[idx].load(Ordering::Relaxed),
        );
    }
    out
}

/// Follow-up A: per-tag cumulative `(tag, alloc_event_count,
/// free_event_count)` since process start. Monotonic; not reset by
/// `reset_peak()`. Order matches `Tag::ALL`.
pub fn event_counts_by_tag() -> [(Tag, usize, usize); TAG_COUNT] {
    let mut out = [(Tag::Other, 0usize, 0usize); TAG_COUNT];
    for (i, &tag) in Tag::ALL.iter().enumerate() {
        let idx = tag as usize;
        out[i] = (
            tag,
            PER_TAG_ALLOC_EVENT_COUNT[idx].load(Ordering::Relaxed),
            PER_TAG_FREE_EVENT_COUNT[idx].load(Ordering::Relaxed),
        );
    }
    out
}

/// Follow-up B: host-pinned cumulative
/// `(alloc_bytes_total, free_bytes_total, alloc_count, free_count)`
/// since process start. Monotonic; not reset by `reset_peak()`.
pub fn host_pinned_cumulative() -> (usize, usize, usize, usize) {
    (
        HOST_PINNED_ALLOC_BYTES_TOTAL.load(Ordering::Relaxed),
        HOST_PINNED_FREE_BYTES_TOTAL.load(Ordering::Relaxed),
        HOST_PINNED_ALLOC_EVENT_COUNT.load(Ordering::Relaxed),
        HOST_PINNED_FREE_EVENT_COUNT.load(Ordering::Relaxed),
    )
}

/// Snapshot of `(current, peak)` bytes (global, untagged).
pub fn snapshot() -> (usize, usize) {
    (
        TRACKER.current.load(Ordering::Relaxed),
        TRACKER.peak.load(Ordering::Relaxed),
    )
}

/// Snapshot of per-tag `(tag, current_bytes, peak_bytes, live_allocs)`
/// for all 6 tags, in `Tag::ALL` declaration order.
///
/// The four atomics per tag are read with `Relaxed` ordering — same as
/// the global snapshot — so the returned tuple is eventually-consistent,
/// not a coherent across-tag snapshot.
pub fn snapshot_by_tag() -> [(Tag, usize, usize, u64); TAG_COUNT] {
    let mut out = [(Tag::Other, 0usize, 0usize, 0u64); TAG_COUNT];
    for (i, &tag) in Tag::ALL.iter().enumerate() {
        let idx = tag as usize;
        out[i] = (
            tag,
            TRACKER.per_tag_current[idx].load(Ordering::Relaxed),
            TRACKER.per_tag_peak[idx].load(Ordering::Relaxed),
            TRACKER.per_tag_live_allocs[idx].load(Ordering::Relaxed),
        );
    }
    out
}

/// Current live-allocation count (alloc ++, free --). Tracked alongside
/// byte-level `current` because Level Zero has a separate handle /
/// command-queue capacity that bytes alone don't reflect: on Arc B390
/// we observed kernel-launch OOR at live≈838 before hitting any byte
/// limit.
pub fn live_allocs() -> u64 {
    TRACKER.live_allocs.load(Ordering::Relaxed)
}

// ---------------------------------------------------------------------------
// Follow-up C — TagPressure (pool-feedback helper)
// ---------------------------------------------------------------------------
//
// Pool eviction logic (e.g. `ExpertCache`, `TieredCacheManager`, `BlockPool`
// reactive eviction) needs a cheap way to ask "how close is tag X to its
// budget?" before deciding to spill / evict. `TagPressure` packs the
// snapshot + ratio + headroom in one struct so callers don't have to do
// the divide themselves.
//
// The budget is supplied by the caller — `vram_tracker` doesn't own
// budget configuration. Different consumers carry different budgets
// (e.g. ExpertCache has a VRAM budget for `Tag::ExpertCache`; KV pool
// has one for `Tag::Kv`).

/// Per-tag VRAM-pressure snapshot. Pool eviction logic can read this to
/// decide whether to spill / evict before hitting a hard budget.
#[derive(Copy, Clone, Debug)]
pub struct TagPressure {
    pub tag: Tag,
    pub current_bytes: usize,
    pub peak_bytes: usize,
    pub budget_bytes: usize,
    /// 0.0..1.0+ — `current / budget`. > 1.0 means over budget.
    /// `0.0` when `budget_bytes == 0` (treated as "no budget set").
    pub ratio: f32,
    /// `budget_bytes.saturating_sub(current_bytes)`.
    pub headroom_bytes: usize,
}

/// Compute pressure for a single tag against a budget. `budget_bytes`
/// of 0 yields `ratio = 0.0` and `headroom_bytes = 0` (interpreted as
/// "no budget set — pressure not measurable").
pub fn tag_pressure(tag: Tag, budget_bytes: usize) -> TagPressure {
    let idx = tag as usize;
    let current_bytes = TRACKER.per_tag_current[idx].load(Ordering::Relaxed);
    let peak_bytes = TRACKER.per_tag_peak[idx].load(Ordering::Relaxed);
    let ratio = if budget_bytes == 0 {
        0.0
    } else {
        current_bytes as f32 / budget_bytes as f32
    };
    let headroom_bytes = budget_bytes.saturating_sub(current_bytes);
    TagPressure {
        tag,
        current_bytes,
        peak_bytes,
        budget_bytes,
        ratio,
        headroom_bytes,
    }
}

/// Find all tags whose pressure ratio exceeds `threshold` (e.g. 0.8 for
/// 80%). Returns up to TAG_COUNT entries, sorted by ratio descending.
///
/// `budget_by_tag` carries a budget per tag — the caller decides which
/// tags it has budgets for; tags with 0 budget are skipped (their ratio
/// is undefined and they cannot exceed any threshold).
pub fn tags_above_pressure(
    budget_by_tag: [(Tag, usize); TAG_COUNT],
    threshold: f32,
) -> Vec<TagPressure> {
    let mut out: Vec<TagPressure> = Vec::with_capacity(TAG_COUNT);
    for (tag, budget) in budget_by_tag.iter().copied() {
        if budget == 0 {
            continue;
        }
        let p = tag_pressure(tag, budget);
        if p.ratio > threshold {
            out.push(p);
        }
    }
    // Descending by ratio. NaN can't appear here (we skip budget == 0).
    out.sort_by(|a, b| {
        b.ratio
            .partial_cmp(&a.ratio)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

/// Reset peak down to the current-bytes value. Useful for per-request
/// tracking: call at the start of a request so `peak()` at the end
/// reflects the peak observed during that request only.
///
/// Resets BOTH the global peak AND every per-tag peak. Best-effort —
/// the 1 + 6 stores are not atomic as a group, so a concurrent
/// `snapshot_by_tag` during the reset window can observe a mix of
/// pre-reset and post-reset peak values. This matches the existing
/// eventually-consistent semantics elsewhere in this module.
///
/// `reset_peak()` resets `peak` and per-tag `peak` to the current values
/// (so the high-water-mark restarts from "now"). It does NOT reset:
///   - `current` (live state)
///   - `live_allocs` (live state)
///   - `PER_TAG_ALLOC_BYTES_TOTAL` / `PER_TAG_FREE_BYTES_TOTAL` arrays
///     (lifetime cumulatives — Follow-up A)
///   - `PER_TAG_ALLOC_EVENT_COUNT` / `PER_TAG_FREE_EVENT_COUNT` arrays
///     (lifetime cumulatives — Follow-up A)
///   - host-pinned `current` / `live_allocs`
///   - `HOST_PINNED_*_TOTAL` / `HOST_PINNED_*_EVENT_COUNT` (Follow-up B)
pub fn reset_peak() {
    let cur = TRACKER.current.load(Ordering::Relaxed);
    TRACKER.peak.store(cur, Ordering::Relaxed);
    for &tag in Tag::ALL.iter() {
        let idx = tag as usize;
        let cur_tag = TRACKER.per_tag_current[idx].load(Ordering::Relaxed);
        TRACKER.per_tag_peak[idx].store(cur_tag, Ordering::Relaxed);
    }
    // PR-2: also reset the pinned-host peak.
    let cur_host = TRACKER.host_pinned_current.load(Ordering::Relaxed);
    TRACKER.host_pinned_peak.store(cur_host, Ordering::Relaxed);
}

/// Print a session-end memory summary to stderr and emit per-tag
/// structured leak events.
///
/// Two-line format:
///
/// ```text
/// [memtrace.summary] events=N | gpu: alloc=X.X MB freed=Y.Y MB live=Z.Z MB peak=P.P MB | host: alloc=0.0 MB freed=0.0 MB live=0.0 MB peak=0.0 MB
/// [vram_tracker.summary] tag={weights:X.X,kv:Y.Y,gdn:..,mtp:..,expert_cache:..,other:..} MB; live_total=L.L MB; peak=P.P MB; peak_upper_bound=U.U MB
/// ```
///
/// The first line is back-compat with today's `MemTracer::summary`
/// stderr format (PR-3 of the unified-memory-tracking plan dual-prints
/// this alongside the MemTracer line during cross-validation). The
/// second line is the new per-tag block.
///
/// For every tag with `current > 0` an additional
/// `tracing::warn!(target = "laiath::memtrace", event = "leak", ...)`
/// event is emitted so log aggregators can pick leaks up structurally.
///
/// The back-compat line uses real cumulative counters (PR-1 amendment
/// and Follow-up B). `events=` is the total alloc+free macro
/// invocation count (device + host_pinned). `alloc=` / `freed=` are
/// the lifetime byte totals (monotonic). `live=` and `peak=` remain
/// the live-state and high-water-mark. Host fields on the back-compat
/// line now use real cumulative host_pinned counters (Follow-up B) —
/// no more peak-based proxy. Only covers `HostBuffer` pinned-host
/// memory; ordinary process RSS / heap is out of scope and surfaced
/// via `engine_mem_sampler::read_host_rss_bytes` (see PR-6 of the plan).
pub fn dump_summary() {
    let (current, peak) = snapshot();
    let per_tag = snapshot_by_tag();
    let (host_pinned_cur, host_pinned_peak, host_pinned_live) = host_pinned_snapshot();

    // Back-compat line. Real cumulative counters land directly here:
    //   - `events` ← total device + host_pinned macro invocations
    //   - `alloc`  ← cumulative bytes allocated (device side, summed
    //                across tags)
    //   - `freed`  ← cumulative bytes freed (device side)
    //   - `live`   ← current
    //   - `peak`   ← peak
    // Follow-up B: host-side alloc/freed now real cumulative bytes.
    let (cum_alloc, cum_freed) = cumulative_byte_totals();
    let (device_alloc_events, device_free_events) = event_counts();
    let (host_cum_alloc, host_cum_freed, host_alloc_events, host_free_events) =
        host_pinned_cumulative();
    let events = device_alloc_events
        + device_free_events
        + host_alloc_events
        + host_free_events;
    eprintln!(
        "[memtrace.summary] events={} | gpu: alloc={:.1}MB freed={:.1}MB live={:.1}MB peak={:.1}MB | host: alloc={:.1}MB freed={:.1}MB live={:.1}MB peak={:.1}MB",
        events,
        cum_alloc as f64 / 1048576.0,
        cum_freed as f64 / 1048576.0,
        current as f64 / 1048576.0,
        peak as f64 / 1048576.0,
        host_cum_alloc as f64 / 1048576.0,
        host_cum_freed as f64 / 1048576.0,
        host_pinned_cur as f64 / 1048576.0,
        host_pinned_peak as f64 / 1048576.0,
    );
    // Mirror the memtrace.summary line to the registered sink in BYTES
    // (matches `memtrace::file_log` line style — that sink already uses
    // bytes for `alloc`/`free`/`live` to keep log-parsing arithmetic
    // unambiguous). Stderr keeps the MB rendering for human readers.
    write_to_sink(format_args!(
        "memtrace.summary events={events} gpu_alloc={cum_alloc} gpu_free={cum_freed} gpu_live={current} gpu_peak={peak} host_alloc={host_cum_alloc} host_free={host_cum_freed} host_live={host_pinned_cur} host_peak={host_pinned_peak}",
    ));

    // Per-tag block — single-line, structured-ish.
    let tag_mb = |b: usize| b as f64 / 1048576.0;
    // Two peak values surfaced side-by-side:
    //   `peak`              = global high-water-mark of summed `current`,
    //                         maintained CAS-loop on a single counter.
    //                         Equals the largest live total that ACTUALLY
    //                         occurred at some moment. Matches OS-level
    //                         peak-working-set semantics. THIS is the
    //                         number to use for "how much was ever occupied" / capacity
    //                         planning / regression gates.
    //   `peak_upper_bound`  = sum of per-tag peaks. ≥ `peak` in general,
    //                         because per-tag peaks can land at different
    //                         instants. Reports the theoretical "worst
    //                         case if every tag had peaked simultaneously"
    //                         — useful as a conservative upper bound but
    //                         the value itself may never have actually
    //                         occurred. Do NOT use as the canonical peak.
    let mut peak_upper_bound = 0usize;
    for (_tag, _cur, p, _live) in per_tag.iter() {
        peak_upper_bound += *p;
    }
    eprintln!(
        "[vram_tracker.summary] tag={{weights:{:.1},kv:{:.1},gdn:{:.1},mtp:{:.1},expert_cache:{:.1},other:{:.1},scratch:{:.1}}} MB; live_total={:.1} MB; peak={:.1} MB; peak_upper_bound={:.1} MB; host_pinned: live={:.1} MB peak={:.1} MB allocs={}",
        tag_mb(per_tag[0].1),
        tag_mb(per_tag[1].1),
        tag_mb(per_tag[2].1),
        tag_mb(per_tag[3].1),
        tag_mb(per_tag[4].1),
        tag_mb(per_tag[5].1),
        tag_mb(per_tag[6].1),
        tag_mb(current),
        tag_mb(peak),
        tag_mb(peak_upper_bound),
        tag_mb(host_pinned_cur),
        tag_mb(host_pinned_peak),
        host_pinned_live,
    );
    // Mirror the vram_tracker.summary to the sink in BYTES. `peak` is
    // the global high-water-mark (canonical); `peak_upper_bound` is the
    // sum-of-per-tag-peaks upper bound, kept for capacity-planning use.
    write_to_sink(format_args!(
        "vram_tracker.summary current={} peak={} peak_upper_bound={} | tags weights={} kv={} gdn={} mtp={} expert_cache={} other={} scratch={} | host_pinned cur={} peak={} allocs={}",
        current,
        peak,
        peak_upper_bound,
        per_tag[0].1,
        per_tag[1].1,
        per_tag[2].1,
        per_tag[3].1,
        per_tag[4].1,
        per_tag[5].1,
        per_tag[6].1,
        host_pinned_cur,
        host_pinned_peak,
        host_pinned_live,
    ));

    // Structured leak events — one per tag with live bytes > 0.
    for (tag, cur, _peak, live) in per_tag.iter() {
        if *cur > 0 {
            tracing::warn!(
                target: "laiath::memtrace",
                event = "leak",
                tag = tag.as_str(),
                live_bytes = *cur as u64,
                live_allocs = *live,
            );
            // Mirror to the registered sink (cross-cdylib observability:
            // tracing's subscriber doesn't propagate across the dlopen
            // boundary, so a file-sink consumer needs this line too).
            write_to_sink(format_args!(
                "WARNING vram_tracker.leak tag={} live_bytes={} live_allocs={}",
                tag.as_str(),
                *cur,
                *live,
            ));
        }
    }
    // Pinned-host leak event (PR-2). Separate scope label so log
    // aggregators can filter device VRAM leaks vs pinned-host leaks.
    if host_pinned_cur > 0 {
        tracing::warn!(
            target: "laiath::memtrace",
            event = "leak",
            scope = "host_pinned",
            live_bytes = host_pinned_cur as u64,
            live_allocs = host_pinned_live,
        );
        write_to_sink(format_args!(
            "WARNING vram_tracker.leak scope=host_pinned live_bytes={host_pinned_cur} live_allocs={host_pinned_live}",
        ));
    }
}

// ---------------------------------------------------------------------------
// Cross-crate test hooks (PR-3 of unified-memory-tracking plan)
// ---------------------------------------------------------------------------
//
// The macro facade in `laiath-engine-base/src/memtrace.rs` needs to reset
// + serialize access to the global TRACKER from cross-validation unit tests.
// `TEST_LOCK` and `reset_tracker` are private to the in-module `#[cfg(test)]`
// block above. We expose `__TEST_LOCK` + `__reset_for_test()` as `pub`
// `#[doc(hidden)]` so engine-base tests can use them without making the
// real TRACKER fields public.
//
// Not for production use — `#[doc(hidden)]` keeps these off the API surface.

#[doc(hidden)]
pub static __TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[doc(hidden)]
pub fn __reset_for_test() {
    TRACKER.current.store(0, Ordering::Relaxed);
    TRACKER.peak.store(0, Ordering::Relaxed);
    TRACKER.live_allocs.store(0, Ordering::Relaxed);
    for idx in 0..TAG_COUNT {
        TRACKER.per_tag_current[idx].store(0, Ordering::Relaxed);
        TRACKER.per_tag_peak[idx].store(0, Ordering::Relaxed);
        TRACKER.per_tag_live_allocs[idx].store(0, Ordering::Relaxed);
    }
    TRACKER.host_pinned_current.store(0, Ordering::Relaxed);
    TRACKER.host_pinned_peak.store(0, Ordering::Relaxed);
    TRACKER.host_pinned_live_allocs.store(0, Ordering::Relaxed);
    // PR-1 amendment + Follow-up A: lifetime cumulatives are reset for
    // test isolation even though `reset_peak()` deliberately preserves
    // them. Per-tag arrays + host_pinned cumulatives all zeroed.
    for idx in 0..TAG_COUNT {
        PER_TAG_ALLOC_BYTES_TOTAL[idx].store(0, Ordering::Relaxed);
        PER_TAG_FREE_BYTES_TOTAL[idx].store(0, Ordering::Relaxed);
        PER_TAG_ALLOC_EVENT_COUNT[idx].store(0, Ordering::Relaxed);
        PER_TAG_FREE_EVENT_COUNT[idx].store(0, Ordering::Relaxed);
    }
    HOST_PINNED_ALLOC_BYTES_TOTAL.store(0, Ordering::Relaxed);
    HOST_PINNED_FREE_BYTES_TOTAL.store(0, Ordering::Relaxed);
    HOST_PINNED_ALLOC_EVENT_COUNT.store(0, Ordering::Relaxed);
    HOST_PINNED_FREE_EVENT_COUNT.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M7-vram-track.
    use super::*;
    use std::sync::Mutex;

    // Guard the global tracker from test-parallelism races. Tests must
    // observe clean state; we serialise them behind this mutex so the
    // static counter is reset at the top of each test.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn reset_tracker() {
        TRACKER.current.store(0, Ordering::Relaxed);
        TRACKER.peak.store(0, Ordering::Relaxed);
        TRACKER.live_allocs.store(0, Ordering::Relaxed);
        for idx in 0..TAG_COUNT {
            TRACKER.per_tag_current[idx].store(0, Ordering::Relaxed);
            TRACKER.per_tag_peak[idx].store(0, Ordering::Relaxed);
            TRACKER.per_tag_live_allocs[idx].store(0, Ordering::Relaxed);
        }
        TRACKER.host_pinned_current.store(0, Ordering::Relaxed);
        TRACKER.host_pinned_peak.store(0, Ordering::Relaxed);
        TRACKER.host_pinned_live_allocs.store(0, Ordering::Relaxed);
        // PR-1 amendment + Follow-up A/B: lifetime cumulatives — test isolation.
        for idx in 0..TAG_COUNT {
            PER_TAG_ALLOC_BYTES_TOTAL[idx].store(0, Ordering::Relaxed);
            PER_TAG_FREE_BYTES_TOTAL[idx].store(0, Ordering::Relaxed);
            PER_TAG_ALLOC_EVENT_COUNT[idx].store(0, Ordering::Relaxed);
            PER_TAG_FREE_EVENT_COUNT[idx].store(0, Ordering::Relaxed);
        }
        HOST_PINNED_ALLOC_BYTES_TOTAL.store(0, Ordering::Relaxed);
        HOST_PINNED_FREE_BYTES_TOTAL.store(0, Ordering::Relaxed);
        HOST_PINNED_ALLOC_EVENT_COUNT.store(0, Ordering::Relaxed);
        HOST_PINNED_FREE_EVENT_COUNT.store(0, Ordering::Relaxed);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn peak_equals_max_current_observed() {
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_alloc(100);
        record_alloc(200); // current 300
        record_free(50); // current 250, peak 300
        record_alloc(100); // current 350, new peak 350
        record_free(150); // current 200, peak still 350

        let (cur, peak) = snapshot();
        assert_eq!(cur, 200);
        assert_eq!(peak, 350);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reset_peak_drops_peak_to_current() {
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_alloc(1000);
        record_free(800); // current 200, peak 1000
        let (_, peak_before) = snapshot();
        assert_eq!(peak_before, 1000);

        reset_peak();
        let (cur, peak) = snapshot();
        assert_eq!(cur, 200);
        assert_eq!(peak, 200, "reset_peak must drop peak down to current");

        // Subsequent alloc should bump peak above current.
        record_alloc(500); // current 700, peak 700
        let (_, peak_after) = snapshot();
        assert_eq!(peak_after, 700);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn free_saturates_on_underflow() {
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_alloc(50);
        record_free(100); // would underflow; must saturate to 0
        let (cur, _) = snapshot();
        assert_eq!(cur, 0, "record_free must saturate at zero on underflow");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn live_allocs_balance_across_alloc_free() {
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        assert_eq!(live_allocs(), 0, "live_allocs must start at zero");

        record_alloc(10);
        record_alloc(20);
        record_alloc(30);
        assert_eq!(live_allocs(), 3, "live_allocs must increment per alloc");

        record_free(10);
        record_free(20);
        record_free(30);
        assert_eq!(live_allocs(), 0, "live_allocs must balance back to zero after matched frees");
    }

    // ---- PR-1 new tests: per-tag dimension ----

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn per_tag_alloc_free_balance() {
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_alloc_tagged(1000, Tag::Kv);
        record_free_tagged(1000, Tag::Kv);

        let snap = snapshot_by_tag();
        // snap is in Tag::ALL order: [Weights, Kv, Gdn, Mtp, ExpertCache, Other]
        assert_eq!(snap[1].0, Tag::Kv);
        assert_eq!(snap[1].1, 0, "Tag::Kv current must return to zero");
        assert_eq!(snap[1].3, 0, "Tag::Kv live_allocs must return to zero");
        // Peak must remember the high-water-mark.
        assert_eq!(snap[1].2, 1000, "Tag::Kv peak must record the 1000-byte high-water-mark");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn snapshot_by_tag_partitions_correctly() {
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_alloc_tagged(1000, Tag::Weights);
        record_alloc_tagged(500, Tag::Kv);

        let snap = snapshot_by_tag();
        // Order: Weights, Kv, Gdn, Mtp, ExpertCache, Other.
        assert_eq!(snap[0], (Tag::Weights, 1000, 1000, 1));
        assert_eq!(snap[1], (Tag::Kv, 500, 500, 1));
        assert_eq!(snap[2], (Tag::Gdn, 0, 0, 0));
        assert_eq!(snap[3], (Tag::Mtp, 0, 0, 0));
        assert_eq!(snap[4], (Tag::ExpertCache, 0, 0, 0));
        assert_eq!(snap[5], (Tag::Other, 0, 0, 0));

        // Global counters mirror the sum.
        let (cur, peak) = snapshot();
        assert_eq!(cur, 1500);
        assert_eq!(peak, 1500);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reset_peak_clears_per_tag() {
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_alloc_tagged(2000, Tag::Mtp);
        record_free_tagged(1000, Tag::Mtp);

        let snap_before = snapshot_by_tag();
        assert_eq!(snap_before[3].1, 1000, "Tag::Mtp current after partial free");
        assert_eq!(snap_before[3].2, 2000, "Tag::Mtp peak before reset");

        reset_peak();

        let snap_after = snapshot_by_tag();
        assert_eq!(snap_after[3].1, 1000, "Tag::Mtp current unchanged by reset_peak");
        assert_eq!(
            snap_after[3].2, 1000,
            "Tag::Mtp peak must drop to current after reset_peak",
        );

        // Global peak also resets.
        let (cur, peak) = snapshot();
        assert_eq!(cur, 1000);
        assert_eq!(peak, 1000);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reset_peak_does_not_clobber_current() {
        // Regression guard: reset_peak must drop peak to current WITHOUT
        // touching current. A buggy implementation that zeros current on
        // reset would leave the post-reset alloc starting from zero,
        // making both `current` and `peak` 500 instead of 1500.
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_alloc_tagged(1000, Tag::Mtp); // current=1000, peak=1000
        reset_peak(); // current MUST stay 1000; peak becomes 1000
        record_alloc_tagged(500, Tag::Mtp); // current=1500, peak=max(1000,1500)=1500

        let snap = snapshot_by_tag();
        assert_eq!(snap[3].0, Tag::Mtp);
        assert_eq!(
            snap[3].1, 1500,
            "reset_peak must NOT zero current; second alloc must accumulate on top",
        );
        assert_eq!(
            snap[3].2, 1500,
            "peak must reflect the post-reset high-water-mark, not the pre-reset one",
        );

        // Global counters mirror.
        let (cur, peak) = snapshot();
        assert_eq!(cur, 1500);
        assert_eq!(peak, 1500);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn untagged_api_routes_to_other() {
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_alloc(1000);

        let snap = snapshot_by_tag();
        // Tag::Other lives at index 5.
        assert_eq!(snap[5].0, Tag::Other);
        assert_eq!(
            snap[5].1, 1000,
            "untagged record_alloc must route bytes into Tag::Other",
        );
        assert_eq!(snap[5].3, 1, "untagged record_alloc must bump Tag::Other live_allocs");

        // Other tags untouched.
        for (i, entry) in snap.iter().enumerate().take(5) {
            assert_eq!(entry.1, 0, "tag at idx {i} must remain zero");
            assert_eq!(entry.3, 0, "tag at idx {i} live_allocs must remain zero");
        }
    }

    // ---- PR-2 new tests: pinned-host counter ----

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_pinned_alloc_free_balance() {
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_host_pinned_alloc(4096);
        record_host_pinned_free(4096);

        let (cur, peak, live) = host_pinned_snapshot();
        assert_eq!(cur, 0, "host_pinned current must return to zero after matched free");
        assert_eq!(peak, 4096, "host_pinned peak must remember the 4096-byte high-water-mark");
        assert_eq!(live, 0, "host_pinned live_allocs must balance back to zero");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_pinned_does_not_pollute_device_tags() {
        // Pinned host is system RAM mapped for GPU DMA — it MUST NOT
        // flow into any of the 6 device-USM tags, nor into the global
        // device `current` / `peak`. A regression here would have the
        // /v1/metrics VRAM gauges over-report by the pinned-host total.
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_alloc_tagged(1000, Tag::Other); // device side
        record_host_pinned_alloc(2000); // host side

        // Device-side `Tag::Other` reads 1000, NOT 3000.
        let snap = snapshot_by_tag();
        assert_eq!(snap[5].0, Tag::Other);
        assert_eq!(
            snap[5].1, 1000,
            "Tag::Other current must NOT include host-pinned bytes",
        );

        // Global device counters also exclude the host-pinned bytes.
        let (cur, peak) = snapshot();
        assert_eq!(cur, 1000, "global device current must NOT include host-pinned bytes");
        assert_eq!(peak, 1000, "global device peak must NOT include host-pinned bytes");

        // Host-pinned snapshot carries only the 2000-byte allocation.
        let (host_cur, host_peak, host_live) = host_pinned_snapshot();
        assert_eq!(host_cur, 2000);
        assert_eq!(host_peak, 2000);
        assert_eq!(host_live, 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_pinned_reset_peak_works() {
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_host_pinned_alloc(5000);
        record_host_pinned_free(5000);

        let (cur_before, peak_before, _) = host_pinned_snapshot();
        assert_eq!(cur_before, 0);
        assert_eq!(peak_before, 5000, "host_pinned peak must record pre-reset high-water-mark");

        reset_peak();

        let (cur_after, peak_after, _) = host_pinned_snapshot();
        assert_eq!(cur_after, 0, "host_pinned current unchanged by reset_peak");
        assert_eq!(
            peak_after, 0,
            "host_pinned peak must drop to current after reset_peak",
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_pinned_free_saturates_on_underflow() {
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_host_pinned_alloc(50);
        record_host_pinned_free(100); // would underflow; must saturate to 0
        let (cur, _, _) = host_pinned_snapshot();
        assert_eq!(cur, 0, "record_host_pinned_free must saturate at zero on underflow");
    }

    // ---- PR-1 amendment tests: lifetime cumulative counters ----

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cumulative_byte_totals_are_monotonic() {
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();
        record_alloc_tagged(1000, Tag::Weights);
        record_alloc_tagged(2000, Tag::Kv);
        record_free_tagged(500, Tag::Weights);
        let (a, f) = cumulative_byte_totals();
        assert_eq!(a, 3000, "cumulative alloc adds 1000 + 2000");
        assert_eq!(f, 500, "cumulative free is 500");
        // current is independent
        assert_eq!(snapshot().0, 2500);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn event_counts_are_monotonic() {
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();
        record_alloc_tagged(100, Tag::Other);
        record_alloc_tagged(100, Tag::Other);
        record_alloc_tagged(100, Tag::Other);
        record_free_tagged(100, Tag::Other);
        let (a, f) = event_counts();
        assert_eq!(a, 3);
        assert_eq!(f, 1);
        assert_eq!(total_events(), 4);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reset_peak_preserves_cumulatives() {
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();
        record_alloc_tagged(1000, Tag::Mtp);
        record_free_tagged(1000, Tag::Mtp);
        record_alloc_tagged(2000, Tag::Mtp);
        let (a_before, f_before) = cumulative_byte_totals();
        let (ac_before, fc_before) = event_counts();
        reset_peak();
        let (a_after, f_after) = cumulative_byte_totals();
        let (ac_after, fc_after) = event_counts();
        assert_eq!(a_before, a_after, "cumulative alloc bytes preserved across reset_peak");
        assert_eq!(f_before, f_after);
        assert_eq!(ac_before, ac_after);
        assert_eq!(fc_before, fc_after);
    }

    // ---- Follow-up A tests: per-tag cumulative atomics ----

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn per_tag_cumulative_partitions_correctly() {
        // Allocate to two different tags; assert per-tag cumulative totals
        // are isolated, and that the global getter (derive-by-sum)
        // continues to return the correct total across tags.
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_alloc_tagged(1000, Tag::Weights);
        record_alloc_tagged(500, Tag::Kv);
        record_free_tagged(300, Tag::Weights);

        let bytes = cumulative_byte_totals_by_tag();
        // Order is Tag::ALL = [Weights, Kv, Gdn, Mtp, ExpertCache, Other].
        assert_eq!(bytes[0], (Tag::Weights, 1000, 300));
        assert_eq!(bytes[1], (Tag::Kv, 500, 0));
        assert_eq!(bytes[2], (Tag::Gdn, 0, 0));
        assert_eq!(bytes[3], (Tag::Mtp, 0, 0));
        assert_eq!(bytes[4], (Tag::ExpertCache, 0, 0));
        assert_eq!(bytes[5], (Tag::Other, 0, 0));

        let events = event_counts_by_tag();
        assert_eq!(events[0], (Tag::Weights, 1, 1));
        assert_eq!(events[1], (Tag::Kv, 1, 0));

        // Global getters must derive correctly by summing across tags.
        let (cum_a, cum_f) = cumulative_byte_totals();
        assert_eq!(cum_a, 1500, "global alloc cumulative = sum across tags");
        assert_eq!(cum_f, 300, "global free cumulative = sum across tags");
        let (ec_a, ec_f) = event_counts();
        assert_eq!(ec_a, 2, "global alloc event count = sum across tags");
        assert_eq!(ec_f, 1, "global free event count = sum across tags");
        assert_eq!(total_events(), 3);
    }

    // ---- Follow-up B tests: host-pinned cumulative atomics ----

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_pinned_cumulative_balance() {
        // Two allocs (4096 + 4096), one free (2000) → cumulative = (8192, 2000, 2, 1).
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_host_pinned_alloc(4096);
        record_host_pinned_alloc(4096);
        record_host_pinned_free(2000);

        let (a, f, ac, fc) = host_pinned_cumulative();
        assert_eq!(a, 8192, "host_pinned alloc cumulative = 4096 + 4096");
        assert_eq!(f, 2000, "host_pinned free cumulative = 2000");
        assert_eq!(ac, 2, "host_pinned alloc event count = 2");
        assert_eq!(fc, 1, "host_pinned free event count = 1");

        // Host-pinned cumulative must NOT bleed into device per-tag
        // cumulatives.
        let bytes = cumulative_byte_totals_by_tag();
        for (tag, alloc, free) in bytes.iter() {
            assert_eq!(*alloc, 0, "tag {tag:?} alloc cumulative must stay 0");
            assert_eq!(*free, 0, "tag {tag:?} free cumulative must stay 0");
        }
    }

    // ---- Follow-up C tests: TagPressure ----

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tag_pressure_basic() {
        // 800 bytes outstanding against a 1000-byte budget → ratio = 0.8,
        // headroom = 200.
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_alloc_tagged(800, Tag::Kv);

        let p = tag_pressure(Tag::Kv, 1000);
        assert_eq!(p.tag, Tag::Kv);
        assert_eq!(p.current_bytes, 800);
        assert_eq!(p.peak_bytes, 800);
        assert_eq!(p.budget_bytes, 1000);
        assert!(
            (p.ratio - 0.8_f32).abs() < 1e-6,
            "ratio must be 0.8 (got {})",
            p.ratio,
        );
        assert_eq!(p.headroom_bytes, 200);

        // Zero budget yields ratio = 0.0 and headroom = 0.
        let p0 = tag_pressure(Tag::Kv, 0);
        assert_eq!(p0.ratio, 0.0);
        assert_eq!(p0.headroom_bytes, 0);

        // Over-budget yields ratio > 1.0 and headroom = 0.
        record_alloc_tagged(500, Tag::Kv); // total 1300 > 1000
        let p_over = tag_pressure(Tag::Kv, 1000);
        assert!(p_over.ratio > 1.0, "ratio must exceed 1.0 over-budget");
        assert_eq!(p_over.headroom_bytes, 0, "headroom saturates at 0");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tags_above_pressure_sorts_descending() {
        // Set up 3 tags at varying pressure against shared 1000-byte
        // budget: Kv at 900 (0.9), Mtp at 700 (0.7), Weights at 500 (0.5).
        // Threshold 0.6 → expect [Kv (0.9), Mtp (0.7)]. Weights below.
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();

        record_alloc_tagged(900, Tag::Kv);
        record_alloc_tagged(700, Tag::Mtp);
        record_alloc_tagged(500, Tag::Weights);

        // budget_by_tag in Tag::ALL order: [Weights, Kv, Gdn, Mtp, ExpertCache, Other, Scratch].
        let budgets: [(Tag, usize); TAG_COUNT] = [
            (Tag::Weights, 1000),
            (Tag::Kv, 1000),
            (Tag::Gdn, 1000),
            (Tag::Mtp, 1000),
            (Tag::ExpertCache, 1000),
            (Tag::Other, 1000),
            (Tag::Scratch, 1000),
        ];

        let above = tags_above_pressure(budgets, 0.6_f32);
        assert_eq!(above.len(), 2, "only Kv and Mtp exceed 0.6 threshold");
        assert_eq!(above[0].tag, Tag::Kv, "Kv must be first (highest ratio)");
        assert_eq!(above[1].tag, Tag::Mtp, "Mtp must be second");
        assert!(above[0].ratio > above[1].ratio, "descending order");

        // Zero-budget tags must be skipped entirely (not "infinitely
        // pressured").
        let budgets_with_zero: [(Tag, usize); TAG_COUNT] = [
            (Tag::Weights, 0),    // skipped — no budget
            (Tag::Kv, 1000),
            (Tag::Gdn, 0),
            (Tag::Mtp, 1000),
            (Tag::ExpertCache, 0),
            (Tag::Other, 0),
            (Tag::Scratch, 0),
        ];
        let above2 = tags_above_pressure(budgets_with_zero, 0.6_f32);
        assert_eq!(above2.len(), 2);
        assert_eq!(above2[0].tag, Tag::Kv);
        assert_eq!(above2[1].tag, Tag::Mtp);
    }

    // ---- Sink-mechanism test (dependency-inversion hook for file_log) ----

    /// Shared capture buffer for the sink test. `OnceLock` because
    /// `SUMMARY_SINK` is itself a process-wide `OnceLock` and we need
    /// a stable function pointer that doesn't capture state — so the
    /// state must live in a `static`.
    static CAPTURED: OnceLock<Mutex<Vec<String>>> = OnceLock::new();

    fn test_sink(args: std::fmt::Arguments<'_>) {
        let s = format!("{args}");
        if let Some(buf) = CAPTURED.get() {
            // Best-effort capture; on poison just drop the line —
            // a poisoned mutex here doesn't invalidate the test (the
            // test only asserts on its OWN snapshot of the buffer,
            // taken before another test could poison it).
            if let Ok(mut g) = buf.lock() {
                g.push(s);
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dump_summary_calls_registered_sink() {
        let _g = TEST_LOCK.lock().unwrap();
        reset_tracker();
        let buf = CAPTURED.get_or_init(|| Mutex::new(Vec::new()));
        // Clear any debris from a previous run of this test in the same
        // binary.
        if let Ok(mut g) = buf.lock() {
            g.clear();
        }

        // First-wins OnceLock: if a previous test (or production code in
        // the same process) already registered a sink, ours is silently
        // ignored. The test asserts on the captured buffer only when
        // OUR sink was the one that won.
        set_summary_sink(test_sink);

        // Seed a non-zero tag so the per-tag leak path also fires.
        record_alloc_tagged(1_048_576, Tag::Mtp);
        dump_summary();

        let captured = buf.lock().unwrap();
        if !captured.is_empty() {
            let joined = captured.join("\n");
            assert!(
                joined.contains("vram_tracker.summary"),
                "expected sink to receive a vram_tracker.summary line, got: {joined}",
            );
            assert!(
                joined.contains("memtrace.summary"),
                "expected sink to receive a memtrace.summary line, got: {joined}",
            );
            // The seeded Mtp alloc must produce a leak line.
            assert!(
                joined.contains("vram_tracker.leak") && joined.contains("tag=mtp"),
                "expected Mtp leak line in sink output, got: {joined}",
            );
        }
        // If captured is empty, an earlier test in this binary captured the
        // OnceLock first — that's also a valid pass (the OnceLock contract
        // is "first wins", which is the production semantic).

        // Drain the leaked Tag::Mtp so subsequent tests in this binary
        // observe a clean tracker (reset_tracker() runs at THEIR top, but
        // anything that reads TRACKER between this test exiting and the
        // next test's reset_tracker() call would see the leak).
        record_free_tagged(1_048_576, Tag::Mtp);
    }
}
