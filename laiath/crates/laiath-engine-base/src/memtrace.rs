// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Memory tracing infrastructure for leak detection and peak analysis.
//!
//! ## PR-3 (unified-memory-tracking): four-path facade
//!
//! The `memtrace_alloc!` / `memtrace_free!` macros now ALWAYS:
//!
//! 1. Write to the always-on `laiath_kernels::vram_tracker` (tagged per
//!    `scope_to_tag(scope)` for device; segregated `host_pinned_*` for host).
//! 2. Append a line to the `LAIATH_MEMTRACE_LOG` file sink via `file_log`.
//!    No-op when the env var is unset. Critical for cross-cdylib
//!    observability: `tracing`'s subscriber doesn't propagate across the
//!    dlopen boundary, so the file sink is the only way to observe
//!    memtrace events emitted from inside the engine cdylib.
//! 3. Emit the `tracing::debug!(target = "laiath::memtrace", ...)` event
//!    for the in-binary `RUST_LOG=laiath::memtrace=debug` console path.
//!
//! AND, when built with `feature = "memtrace"`, ADDITIONALLY:
//!
//! 4. Update the legacy `MemTracer::TRACER` counters.
//!
//! Path 4 is preserved for cross-validation: at every `GpuSessionCache::Drop`
//! both `[memtrace.summary]` (legacy MemTracer) and `[vram_tracker.summary]`
//! (new per-tag block) are printed back-to-back to stderr so operators can
//! verify the invariants (see plan.md PR-3):
//!
//! - Invariant 1: `vram_tracker.live_total >= MemTracer.gpu_live`
//! - Invariant 2: per-session-drop deltas are within ~1 MB tolerance
//! - Invariant 3: per-tag attribution sanity (Weights / Kv / Mtp etc.)
//!
//! Paths 1-3 are unconditional (vram_tracker is always-on per K-084 (cache-observability — deleted, no replacement, issue #1177) §5;
//! `file_log` is a no-op when `LAIATH_MEMTRACE_LOG` is unset; the
//! `tracing::debug!` event has its own RUST_LOG filter). Path 4 is
//! `#[cfg]`-gated.
//!
//! ## Usage
//!
//! ```ignore
//! // At allocation site:
//! memtrace_alloc!(scope = "weights.layer_arena", bytes = total, device = "gpu");
//!
//! // At deallocation site:
//! memtrace_free!(scope = "weights.layer_arena", bytes = total, device = "gpu");
//!
//! // At session/engine boundaries:
//! crate::memtrace::summary();
//! laiath_kernels::vram_tracker::dump_summary();
//! ```
//!
//! ## Enabling the MemTracer side
//!
//! ```sh
//! cargo build --features memtrace
//! RUST_LOG=laiath::memtrace=debug ./laiath ...
//! ```

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Crash-survivable file sink. Used when `LAIATH_MEMTRACE_LOG=<path>`
/// is set in the environment — every `memtrace_alloc!` / `memtrace_free!`
/// call appends a line and `sync_data`s it. Bypasses `tracing`'s
/// subscriber, which doesn't propagate across the cdylib boundary
/// (cdylib's `tracing` static is independent from the api binary's),
/// so without this sink memtrace events emitted from inside the engine
/// cdylib are silently dropped.
fn file_sink() -> &'static Mutex<Option<File>> {
    static SINK: OnceLock<Mutex<Option<File>>> = OnceLock::new();
    SINK.get_or_init(|| {
        // Plain std::env::var: diag_env! is NotPresent without the `diagnostics` feature, which would leave release builds with no sink.
        let f = std::env::var("LAIATH_MEMTRACE_LOG").ok().and_then(|path| {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .ok()
                .inspect(|f| {
                    let mut w: &std::fs::File = f;
                    let _ = w.write_all(
                        format!(
                            "\n=== memtrace opened pid={} path={} ===\n",
                            std::process::id(),
                            path
                        )
                        .as_bytes(),
                    );
                })
        });
        // Auto-register `file_log` as the `vram_tracker` summary sink on
        // first file_sink() init (idempotent — OnceLock semantics on the
        // kernels side). Fires on the first `memtrace_alloc!` /
        // `memtrace_free!` macro invocation, so any subsequent
        // `vram_tracker::dump_summary()` will mirror its output into the
        // file sink. `file_log` is a no-op when LAIATH_MEMTRACE_LOG is
        // unset (the early-out `let Some(f) = guard.as_mut() else
        // { return };` below).
        laiath_kernels::vram_tracker::set_summary_sink(file_log);
        // Default-off host sampler (env LAIATH_MEMPROF_HZ); its thread blocks on this init until it completes.
        if f.is_some() {
            crate::host_sampler::start_if_enabled();
        }
        Mutex::new(f)
    })
}

/// Register `file_log` as `vram_tracker`'s summary sink. Idempotent
/// (OnceLock first-wins on the kernels side). Called automatically on
/// the first `memtrace_alloc!` / `memtrace_free!` macro invocation
/// (via the `file_sink()` lazy init). May also be called explicitly
/// at startup — `forward.rs::GpuSessionCache::Drop` does so just
/// before `vram_tracker::dump_summary()` to handle the case where a
/// session drops without any prior macro call having fired (e.g.
/// cold-start tests, empty-prompt drops).
pub fn install_summary_sink() {
    laiath_kernels::vram_tracker::set_summary_sink(file_log);
}

/// Append a single memtrace line and fsync. Best-effort; failures
/// silent. No-op when `LAIATH_MEMTRACE_LOG` is unset.
pub fn file_log(args: std::fmt::Arguments<'_>) {
    let mu = file_sink();
    let Ok(mut guard) = mu.lock() else { return };
    let Some(f) = guard.as_mut() else { return };
    let now_us = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_micros())
        .unwrap_or(0);
    let _ = writeln!(f, "[{now_us}] {args}");
    let _ = f.flush();
    let _ = f.sync_data();
}

/// Write a `[memprof.stage] name=<name>` marker line to the file sink (no-op when the sink is closed).
pub fn stage(name: &str) {
    file_log(format_args!("[memprof.stage] name={name}"));
}

// Re-export so callers can write `crate::memtrace::Tag::Weights` rather
// than `laiath_kernels::vram_tracker::Tag::Weights`. PR-3 facade depends
// on the laiath-kernels type — this re-export keeps the call-site nicer
// and gives the macro body a stable `$crate::memtrace::Tag` path.
pub use laiath_kernels::vram_tracker::Tag;

/// Process-global memory tracer. Singleton via static.
pub struct MemTracer {
    gpu_allocated: AtomicUsize,
    gpu_freed: AtomicUsize,
    gpu_live: AtomicUsize,
    gpu_peak: AtomicUsize,
    host_allocated: AtomicUsize,
    host_freed: AtomicUsize,
    host_live: AtomicUsize,
    host_peak: AtomicUsize,
    event_count: AtomicUsize,
}

/// Global singleton — zero-initialized at process start.
pub static TRACER: MemTracer = MemTracer::new();

impl MemTracer {
    const fn new() -> Self {
        Self {
            gpu_allocated: AtomicUsize::new(0),
            gpu_freed: AtomicUsize::new(0),
            gpu_live: AtomicUsize::new(0),
            gpu_peak: AtomicUsize::new(0),
            host_allocated: AtomicUsize::new(0),
            host_freed: AtomicUsize::new(0),
            host_live: AtomicUsize::new(0),
            host_peak: AtomicUsize::new(0),
            event_count: AtomicUsize::new(0),
        }
    }

    /// Record a GPU allocation. Updates live counter and peak.
    #[inline]
    pub fn gpu_alloc(&self, bytes: usize) {
        self.gpu_allocated.fetch_add(bytes, Ordering::Relaxed);
        let live = self.gpu_live.fetch_add(bytes, Ordering::Relaxed) + bytes;
        let mut peak = self.gpu_peak.load(Ordering::Relaxed);
        while live > peak {
            match self.gpu_peak.compare_exchange_weak(
                peak, live, Ordering::Relaxed, Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(observed) => peak = observed,
            }
        }
        self.event_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a GPU deallocation. Decrements live counter.
    #[inline]
    pub fn gpu_free(&self, bytes: usize) {
        self.gpu_freed.fetch_add(bytes, Ordering::Relaxed);
        self.gpu_live.fetch_sub(bytes, Ordering::Relaxed);
        self.event_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a host (CPU) allocation. Updates live counter and peak.
    #[inline]
    pub fn host_alloc(&self, bytes: usize) {
        self.host_allocated.fetch_add(bytes, Ordering::Relaxed);
        let live = self.host_live.fetch_add(bytes, Ordering::Relaxed) + bytes;
        let mut peak = self.host_peak.load(Ordering::Relaxed);
        while live > peak {
            match self.host_peak.compare_exchange_weak(
                peak, live, Ordering::Relaxed, Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(observed) => peak = observed,
            }
        }
        self.event_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a host (CPU) deallocation. Decrements live counter.
    #[inline]
    pub fn host_free(&self, bytes: usize) {
        self.host_freed.fetch_add(bytes, Ordering::Relaxed);
        self.host_live.fetch_sub(bytes, Ordering::Relaxed);
        self.event_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Current GPU bytes in flight.
    pub fn gpu_live_bytes(&self) -> usize {
        self.gpu_live.load(Ordering::Relaxed)
    }

    /// Current host bytes in flight.
    pub fn host_live_bytes(&self) -> usize {
        self.host_live.load(Ordering::Relaxed)
    }

    /// Print summary to stderr. Call at session end or engine drop.
    pub fn summary(&self) {
        let gpu_alloc = self.gpu_allocated.load(Ordering::Relaxed);
        let gpu_free = self.gpu_freed.load(Ordering::Relaxed);
        let gpu_live = self.gpu_live.load(Ordering::Relaxed);
        let gpu_peak = self.gpu_peak.load(Ordering::Relaxed);
        let host_alloc = self.host_allocated.load(Ordering::Relaxed);
        let host_free = self.host_freed.load(Ordering::Relaxed);
        let host_live = self.host_live.load(Ordering::Relaxed);
        let host_peak = self.host_peak.load(Ordering::Relaxed);
        let events = self.event_count.load(Ordering::Relaxed);

        eprintln!(
            "[memtrace.summary] events={} | gpu: alloc={:.1}MB freed={:.1}MB live={:.1}MB peak={:.1}MB | host: alloc={:.1}MB freed={:.1}MB live={:.1}MB peak={:.1}MB",
            events,
            gpu_alloc as f64 / 1048576.0,
            gpu_free as f64 / 1048576.0,
            gpu_live as f64 / 1048576.0,
            gpu_peak as f64 / 1048576.0,
            host_alloc as f64 / 1048576.0,
            host_free as f64 / 1048576.0,
            host_live as f64 / 1048576.0,
            host_peak as f64 / 1048576.0,
        );
        file_log(format_args!(
            "summary events={events} gpu_alloc={gpu_alloc} gpu_free={gpu_free} gpu_live={gpu_live} gpu_peak={gpu_peak} host_alloc={host_alloc} host_free={host_free} host_live={host_live} host_peak={host_peak}"
        ));

        if gpu_live > 0 {
            eprintln!(
                "[memtrace.WARNING] potential GPU leak: {:.1} MB still live",
                gpu_live as f64 / 1048576.0,
            );
            file_log(format_args!(
                "WARNING potential_gpu_leak={gpu_live} bytes"
            ));
        }
    }

    /// Reset all counters. Useful between test runs.
    pub fn reset(&self) {
        self.gpu_allocated.store(0, Ordering::Relaxed);
        self.gpu_freed.store(0, Ordering::Relaxed);
        self.gpu_live.store(0, Ordering::Relaxed);
        self.gpu_peak.store(0, Ordering::Relaxed);
        self.host_allocated.store(0, Ordering::Relaxed);
        self.host_freed.store(0, Ordering::Relaxed);
        self.host_live.store(0, Ordering::Relaxed);
        self.host_peak.store(0, Ordering::Relaxed);
        self.event_count.store(0, Ordering::Relaxed);
    }
}

/// Map a scope-string prefix to a `vram_tracker::Tag`.
///
/// Used by the `memtrace_alloc!` / `memtrace_free!` macro facade to attribute
/// every existing callsite into a per-tag bucket. Ordered prefix matching —
/// more specific prefixes BEFORE less specific (e.g. `session_cache.fa_`
/// matches before the `session_cache.` catch-all).
///
/// The current scope literals (grep `memtrace_alloc!` across `laiath-engine-base`)
/// are:
///
/// | Scope                                       | Tag             |
/// |---------------------------------------------|-----------------|
/// | `weights.layer_arena*` / `weights.global_*` | `Tag::Weights`  |
/// | `weights.output_packed_arena`               | `Tag::Weights`  |
/// | `expert_cache.init`                         | `Tag::ExpertCache` |
/// | `shared_kv_backing(_tq).init`               | `Tag::Kv`       |
/// | `session_cache.fa_*`                        | `Tag::Kv`       |
/// | `session_cache.mtp_*`                       | `Tag::Mtp`      |
/// | `session_cache.gdn_*`                       | `Tag::Gdn`      |
/// | `session_cache.*` (catch-all)               | `Tag::Kv`       |
/// | `gdn_state_pool.*`                          | `Tag::Gdn`      |
/// | `mtp.*`                                     | `Tag::Mtp`      |
/// | `scratch.*`                                 | `Tag::Scratch`  |
/// | anything else                               | `Tag::Other`    |
///
/// The catch-all assigns `session_cache.from_session` / `session_cache.drop`
/// to `Tag::Kv` because the session cache's dominant byte footprint is the
/// FA KV cache plus the bf16 KV shadow — GDN / MTP carve-outs
/// have their own `session_cache.gdn_*` / `session_cache.mtp_*` scopes.
///
/// Adding a new tagged callsite requires either choosing a scope literal
/// that already maps correctly, or extending this function (and the unit
/// tests below).
pub fn scope_to_tag(scope: &str) -> Tag {
    // Order matters: more specific prefixes first.
    if scope.starts_with("weights.") {
        return Tag::Weights;
    }
    if scope.starts_with("expert_cache.") {
        return Tag::ExpertCache;
    }
    if scope.starts_with("shared_kv_backing") {
        return Tag::Kv;
    }
    if scope.starts_with("session_cache.fa_") {
        return Tag::Kv;
    }
    if scope.starts_with("session_cache.mtp_") {
        return Tag::Mtp;
    }
    if scope.starts_with("session_cache.gdn_") {
        return Tag::Gdn;
    }
    if scope.starts_with("session_cache.") {
        // catch-all for from_session / drop — dominant footprint is KV.
        return Tag::Kv;
    }
    if scope.starts_with("gdn_state_pool.") {
        return Tag::Gdn;
    }
    if scope.starts_with("mtp.") {
        return Tag::Mtp;
    }
    if scope.starts_with("scratch.") {
        return Tag::Scratch;
    }
    Tag::Other
}

/// Record a GPU or host allocation event.
///
/// Four-path facade (PR-3, rebased onto file-sink branch):
///   1. Always: `vram_tracker::record_alloc_tagged` (per-tag GPU bucket) /
///      `vram_tracker::record_host_pinned_alloc` (pinned host bucket).
///   2. Always: `file_log(...)` cross-cdylib file sink — the tracing
///      subscriber doesn't propagate across the dlopen boundary, so this
///      is the only way to observe memtrace events emitted from inside
///      the engine cdylib. No-op when `LAIATH_MEMTRACE_LOG` is unset.
///   3. Always: `tracing::debug!(target = "laiath::memtrace", ...)` event —
///      in-binary `RUST_LOG=laiath::memtrace=debug` console.
///   4. When `feature = "memtrace"`: legacy `MemTracer::TRACER.gpu_alloc` /
///      `host_alloc` for cross-validation against vram_tracker.
///
/// ```ignore
/// memtrace_alloc!(scope = "weights.layer_arena", bytes = total, device = "gpu");
/// ```
#[macro_export]
macro_rules! memtrace_alloc {
    (scope = $scope:expr, bytes = $bytes:expr, device = "gpu" $(, $key:ident = $val:expr)*) => {{
        let _bytes: usize = $bytes;
        // Path 1: always-on vram_tracker — retag from Other (the default
        // tag assigned by the low-level DeviceBuffer/DeviceArena alloc) to
        // the scope-derived tag. This refines per-tag breakdown without
        // double-counting the global current/peak counters.
        let _tag = $crate::memtrace::scope_to_tag($scope);
        laiath_kernels::vram_tracker::retag(_bytes, laiath_kernels::vram_tracker::Tag::Other, _tag);
        // Path 2: always-on file sink (cross-cdylib observability via
        // LAIATH_MEMTRACE_LOG). The tracing subscriber doesn't propagate
        // across the dlopen boundary, so this sink is the only way to
        // observe memtrace events emitted from inside the engine cdylib.
        // `live=` reads the always-on vram_tracker bytes counter so the
        // value is meaningful even without the legacy `memtrace` feature.
        $crate::memtrace::file_log(format_args!(
            "alloc gpu scope={} bytes={} live={}",
            $scope, _bytes, laiath_kernels::vram_tracker::snapshot().0
        ));
        // Path 3: always-on tracing event (preserves in-binary
        // RUST_LOG=laiath::memtrace=debug console).
        tracing::debug!(
            target: "laiath::memtrace",
            scope = $scope,
            op = "alloc",
            bytes = _bytes as u64,
            device = "gpu",
            $($key = $val,)*
        );
        // Path 4: legacy MemTracer counter — gated.
        #[cfg(feature = "memtrace")]
        $crate::memtrace::TRACER.gpu_alloc(_bytes);
    }};
    (scope = $scope:expr, bytes = $bytes:expr, device = "cpu" $(, $key:ident = $val:expr)*) => {{
        let _bytes: usize = $bytes;
        // Path 1: always-on vram_tracker pinned-host counter. Host CPU
        // bytes are NOT a vram_tracker per-tag bucket (those are device
        // USM tags); use the segregated host_pinned counter introduced
        // in PR-2 of the unified-memory-tracking plan.
        laiath_kernels::vram_tracker::record_host_pinned_alloc(_bytes);
        // Path 2: always-on file sink — `live=` reads the always-on
        // host_pinned bytes counter (segregated from device tags).
        $crate::memtrace::file_log(format_args!(
            "alloc cpu scope={} bytes={} live={}",
            $scope, _bytes, laiath_kernels::vram_tracker::host_pinned_snapshot().0
        ));
        // Path 3: always-on tracing event.
        tracing::debug!(
            target: "laiath::memtrace",
            scope = $scope,
            op = "alloc",
            bytes = _bytes as u64,
            device = "cpu",
            $($key = $val,)*
        );
        // Path 4: legacy MemTracer host counter — gated.
        #[cfg(feature = "memtrace")]
        $crate::memtrace::TRACER.host_alloc(_bytes);
    }};
}

/// Record a GPU or host deallocation event. See `memtrace_alloc!` for the
/// four-path semantics; this is the symmetric counterpart.
///
/// ```ignore
/// memtrace_free!(scope = "weights.layer_arena", bytes = total, device = "gpu");
/// ```
#[macro_export]
macro_rules! memtrace_free {
    (scope = $scope:expr, bytes = $bytes:expr, device = "gpu" $(, $key:ident = $val:expr)*) => {{
        let _bytes: usize = $bytes;
        // Path 1: always-on vram_tracker — retag from the scope-derived
        // tag back to Other, so the subsequent underlying DeviceArena/Buffer Drop
        // (which calls record_free_tagged(Tag::Other)) finds the bytes in
        // the Other bucket. This is the inverse of memtrace_alloc!'s retag.
        let _tag = $crate::memtrace::scope_to_tag($scope);
        laiath_kernels::vram_tracker::retag(_bytes, _tag, laiath_kernels::vram_tracker::Tag::Other);
        // Path 2: always-on file sink (cross-cdylib observability via
        // LAIATH_MEMTRACE_LOG). `live=` reads the always-on vram_tracker
        // bytes counter; double-space after "free" preserves the
        // column alignment with "alloc" lines.
        $crate::memtrace::file_log(format_args!(
            "free  gpu scope={} bytes={} live={}",
            $scope, _bytes, laiath_kernels::vram_tracker::snapshot().0
        ));
        // Path 3: always-on tracing event.
        tracing::debug!(
            target: "laiath::memtrace",
            scope = $scope,
            op = "free",
            bytes = _bytes as u64,
            device = "gpu",
            $($key = $val,)*
        );
        // Path 4: legacy MemTracer counter — gated.
        #[cfg(feature = "memtrace")]
        $crate::memtrace::TRACER.gpu_free(_bytes);
    }};
    (scope = $scope:expr, bytes = $bytes:expr, device = "cpu" $(, $key:ident = $val:expr)*) => {{
        let _bytes: usize = $bytes;
        // Path 1: always-on vram_tracker pinned-host counter.
        laiath_kernels::vram_tracker::record_host_pinned_free(_bytes);
        // Path 2: always-on file sink — `live=` reads the always-on
        // host_pinned bytes counter (segregated from device tags).
        $crate::memtrace::file_log(format_args!(
            "free  cpu scope={} bytes={} live={}",
            $scope, _bytes, laiath_kernels::vram_tracker::host_pinned_snapshot().0
        ));
        // Path 3: always-on tracing event.
        tracing::debug!(
            target: "laiath::memtrace",
            scope = $scope,
            op = "free",
            bytes = _bytes as u64,
            device = "cpu",
            $($key = $val,)*
        );
        // Path 4: legacy MemTracer host counter — gated.
        #[cfg(feature = "memtrace")]
        $crate::memtrace::TRACER.host_free(_bytes);
    }};
}

/// Emit the memtrace summary. No-op without the `memtrace` feature.
///
/// Call sites (e.g. `GpuSessionCache::Drop` at `forward.rs:2286`) follow
/// this with `laiath_kernels::vram_tracker::dump_summary()` so both the
/// legacy `[memtrace.summary]` line AND the new `[vram_tracker.summary]`
/// per-tag block are visible side-by-side for cross-validation.
#[inline]
pub fn summary() {
    #[cfg(feature = "memtrace")]
    TRACER.summary();
}

#[cfg(test)]
mod tests {
    use super::*;
    use laiath_kernels::vram_tracker;

    // ---- scope_to_tag tests ----

    #[test]
    fn scope_to_tag_maps_weights_correctly() {
        assert_eq!(scope_to_tag("weights.layer_arena"), Tag::Weights);
        assert_eq!(scope_to_tag("weights.layer_arena_streaming"), Tag::Weights);
        assert_eq!(scope_to_tag("weights.global_arena"), Tag::Weights);
        assert_eq!(scope_to_tag("weights.output_packed_arena"), Tag::Weights);
    }

    #[test]
    fn scope_to_tag_maps_session_cache_correctly() {
        assert_eq!(scope_to_tag("session_cache.fa_block_tables_dev"), Tag::Kv);
        assert_eq!(scope_to_tag("session_cache.fa_kv_init"), Tag::Kv);
        assert_eq!(scope_to_tag("session_cache.mtp_block_table_dev"), Tag::Mtp);
        assert_eq!(scope_to_tag("session_cache.mtp_drop"), Tag::Mtp);
        assert_eq!(scope_to_tag("session_cache.gdn_init"), Tag::Gdn);
        assert_eq!(scope_to_tag("session_cache.gdn_pertok_bf16"), Tag::Gdn);
        assert_eq!(scope_to_tag("session_cache.gdn_drop"), Tag::Gdn);
        assert_eq!(scope_to_tag("session_cache.from_session"), Tag::Kv);
        assert_eq!(scope_to_tag("session_cache.drop"), Tag::Kv);
    }

    #[test]
    fn scope_to_tag_maps_specific_tags() {
        assert_eq!(scope_to_tag("expert_cache.init"), Tag::ExpertCache);
        assert_eq!(scope_to_tag("shared_kv_backing.init"), Tag::Kv);
        assert_eq!(scope_to_tag("shared_kv_backing_tq.init"), Tag::Kv);
        assert_eq!(scope_to_tag("gdn_state_pool.init"), Tag::Gdn);
        assert_eq!(scope_to_tag("mtp.bp_scratch"), Tag::Mtp);
        assert_eq!(scope_to_tag("scratch.alloc_soa"), Tag::Scratch);
        assert_eq!(scope_to_tag("scratch.gemma4_moe"), Tag::Scratch);
    }

    #[test]
    fn scope_to_tag_fallback_other() {
        assert_eq!(scope_to_tag("unknown.scope"), Tag::Other);
        assert_eq!(scope_to_tag(""), Tag::Other);
        assert_eq!(scope_to_tag("random_blob_no_dots"), Tag::Other);
    }

    // ---- macro facade tests ----

    #[test]
    fn memtrace_alloc_macro_writes_to_vram_tracker() {
        // Acquire cross-crate test lock + reset (PR-3 exposed these from
        // vram_tracker.rs as #[doc(hidden)] pub for cross-crate tests).
        let _g = vram_tracker::__TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        vram_tracker::__reset_for_test();

        memtrace_alloc!(scope = "weights.layer_arena", bytes = 2048, device = "gpu");
        let snap = vram_tracker::snapshot_by_tag();
        // Tag::Weights = index 0 (per Tag::ALL declaration order).
        assert_eq!(snap[0].0, Tag::Weights);
        assert_eq!(snap[0].1, 2048, "Tag::Weights current bytes should be 2048");
        assert_eq!(snap[0].3, 1, "Tag::Weights live_allocs should be 1");

        memtrace_free!(scope = "weights.layer_arena", bytes = 2048, device = "gpu");
        let snap = vram_tracker::snapshot_by_tag();
        assert_eq!(snap[0].1, 0, "Tag::Weights current bytes back to 0 after free");
        assert_eq!(snap[0].3, 0, "Tag::Weights live_allocs back to 0 after free");
    }

    #[test]
    fn memtrace_alloc_macro_attributes_to_correct_tag() {
        let _g = vram_tracker::__TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        vram_tracker::__reset_for_test();

        memtrace_alloc!(scope = "mtp.bp_scratch", bytes = 100, device = "gpu");
        memtrace_alloc!(scope = "gdn_state_pool.init", bytes = 200, device = "gpu");
        memtrace_alloc!(scope = "expert_cache.init", bytes = 400, device = "gpu");
        memtrace_alloc!(scope = "shared_kv_backing.init", bytes = 800, device = "gpu");

        let snap = vram_tracker::snapshot_by_tag();
        // Indices follow Tag::ALL declaration order:
        // [Weights=0, Kv=1, Gdn=2, Mtp=3, ExpertCache=4, Other=5]
        assert_eq!(snap[0].1, 0, "Weights: untouched");
        assert_eq!(snap[1].1, 800, "Kv: shared_kv_backing.init");
        assert_eq!(snap[2].1, 200, "Gdn: gdn_state_pool.init");
        assert_eq!(snap[3].1, 100, "Mtp: mtp.bp_scratch");
        assert_eq!(snap[4].1, 400, "ExpertCache: expert_cache.init");
        assert_eq!(snap[5].1, 0, "Other: untouched");

        // Clean up.
        memtrace_free!(scope = "mtp.bp_scratch", bytes = 100, device = "gpu");
        memtrace_free!(scope = "gdn_state_pool.init", bytes = 200, device = "gpu");
        memtrace_free!(scope = "expert_cache.init", bytes = 400, device = "gpu");
        memtrace_free!(scope = "shared_kv_backing.init", bytes = 800, device = "gpu");
    }

    #[test]
    fn memtrace_macro_cross_validation_invariant() {
        // Invariant 1 from plan PR-3:
        //   vram_tracker.live_total >= MemTracer.gpu_live (VT covers ⊇ MT)
        // At this unit-test level (only the macro fires; nothing else
        // bypasses), the two MUST be exactly equal when the memtrace
        // feature is enabled.
        //
        // NOTE: `memtrace_alloc!` is a re-tagger, not an allocator: it calls
        // `vram_tracker::retag(bytes, Other, X)` which moves bytes between
        // per-tag buckets but leaves the global current/peak alone. In the
        // real codepath the global counter was already bumped earlier by
        // `DeviceBuffer::alloc` → `record_alloc()` → `Tag::Other`. Mirror
        // that ordering here so the assertion exercises the same path.
        let _g = vram_tracker::__TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        vram_tracker::__reset_for_test();

        // Simulate the underlying DeviceBuffer::alloc that always precedes
        // the memtrace_alloc! retag (Tag::Other parking).
        vram_tracker::record_alloc(4096);
        vram_tracker::record_alloc(8192);
        memtrace_alloc!(scope = "mtp.bp_scratch", bytes = 4096, device = "gpu");
        memtrace_alloc!(scope = "weights.layer_arena", bytes = 8192, device = "gpu");

        let (vt_current, _) = vram_tracker::snapshot();
        assert_eq!(vt_current, 4096 + 8192);

        // When memtrace feature is on, MemTracer should match.
        #[cfg(feature = "memtrace")]
        {
            // The static TRACER is process-global; reset it under the
            // same test lock to avoid pollution from prior tests.
            TRACER.reset();
            // Re-record so MemTracer side reflects only this test.
            // Note: alloc events above already wrote to TRACER; reset wipes
            // them, so we re-run the two allocs here for clean comparison.
            vram_tracker::__reset_for_test();
            vram_tracker::record_alloc(4096);
            vram_tracker::record_alloc(8192);
            memtrace_alloc!(scope = "mtp.bp_scratch", bytes = 4096, device = "gpu");
            memtrace_alloc!(scope = "weights.layer_arena", bytes = 8192, device = "gpu");
            let (vt2, _) = vram_tracker::snapshot();
            let mt_live = TRACER.gpu_live_bytes();
            assert!(
                vt2 >= mt_live,
                "Invariant 1: vram_tracker.current ({vt2}) must be >= MemTracer.gpu_live ({mt_live})"
            );
            assert_eq!(
                vt2, mt_live,
                "PR-3 double-write: at unit-test scope (no bypass) VT and MT counts must be equal"
            );
            // Clean up MemTracer state for downstream tests.
            TRACER.reset();
        }

        // Clean up vram_tracker — symmetric to the seeded allocs above.
        memtrace_free!(scope = "mtp.bp_scratch", bytes = 4096, device = "gpu");
        memtrace_free!(scope = "weights.layer_arena", bytes = 8192, device = "gpu");
        vram_tracker::record_free(4096);
        vram_tracker::record_free(8192);
    }

    // ---- preserved MemTracer struct tests (gated to feature path) ----

    #[test]
    fn peak_tracks_live_not_cumulative() {
        let t = MemTracer::new();
        t.gpu_alloc(1000);
        t.gpu_alloc(2000);
        // peak should be 3000 (both live)
        assert_eq!(t.gpu_peak.load(Ordering::Relaxed), 3000);
        t.gpu_free(1000);
        // live = 2000, peak stays at 3000
        assert_eq!(t.gpu_live_bytes(), 2000);
        assert_eq!(t.gpu_peak.load(Ordering::Relaxed), 3000);
        t.gpu_alloc(500);
        // live = 2500, peak still 3000
        assert_eq!(t.gpu_live_bytes(), 2500);
        assert_eq!(t.gpu_peak.load(Ordering::Relaxed), 3000);
        t.gpu_alloc(1000);
        // live = 3500, peak updates to 3500
        assert_eq!(t.gpu_live_bytes(), 3500);
        assert_eq!(t.gpu_peak.load(Ordering::Relaxed), 3500);
    }

    #[test]
    fn alloc_free_balance() {
        let t = MemTracer::new();
        t.gpu_alloc(1024);
        t.gpu_alloc(2048);
        t.gpu_free(1024);
        t.gpu_free(2048);
        assert_eq!(t.gpu_live_bytes(), 0);
    }

    #[test]
    fn host_tracking() {
        let t = MemTracer::new();
        t.host_alloc(100);
        t.host_alloc(200);
        t.host_free(50);
        assert_eq!(t.host_live_bytes(), 250);
        assert_eq!(t.host_peak.load(Ordering::Relaxed), 300);
    }

    #[test]
    fn reset_clears_all() {
        let t = MemTracer::new();
        t.gpu_alloc(999);
        t.reset();
        assert_eq!(t.gpu_live_bytes(), 0);
        assert_eq!(t.gpu_peak.load(Ordering::Relaxed), 0);
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    /// `MemTracer::summary` on a LOCAL tracer (W2-GLOBAL): the leak-warning branch runs only
    /// when `gpu_live > 0`; counters are the fixed oracle. The OnceLock sink closures
    /// (@71 @77 @122) are RESIDUE (global init, env-gated file sink).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp22b1_summary_local_tracer_leak_and_clean() {
        let t = MemTracer::new();
        t.gpu_alloc(2 << 20);
        t.host_alloc(1 << 20);
        assert_eq!(t.gpu_live_bytes(), 2 << 20);
        t.summary(); // gpu_live > 0: leak warning branch
        t.gpu_free(2 << 20);
        t.host_free(1 << 20);
        assert_eq!(t.gpu_live_bytes(), 0);
        assert_eq!(t.host_live_bytes(), 0);
        t.summary(); // clean branch
    }
}
