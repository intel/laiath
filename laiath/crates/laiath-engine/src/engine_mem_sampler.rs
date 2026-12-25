// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Per-request memory + frequency telemetry sampler.
//!
//! `MemSampler::start()` spawns a background thread that wakes every
//! 50 ms, reads:
//!   - host RSS (Windows `GetProcessMemoryInfo` / Linux `/proc/self/statm`),
//!   - USM device-allocator high-water mark (`laiath_kernels::vram_snapshot`),
//!   - paged-pool KV occupancy (caller-supplied closure; currently a stub
//!     returning 0 until BlockPool exposes a cheap atomic counter),
//!   - GPU frequency state (Windows-only — Level Zero Sysman),
//!     gated at runtime by the `SYSMAN_ENABLED` AtomicBool. Default
//!     off; set by `LAIATH_SYSMAN=1` env var on first sampler start
//!     OR by `POST /v1/admin/sysman/enable`.
//!     and max-merges them into atomic counters. `SamplerHandle::peak()`
//!     signals the thread to stop, joins it, and returns the observed peak
//!     in megabytes / megahertz plus a 7-bucket frequency histogram.
//!
//! ## Sysman runtime toggle
//!
//! Sysman init is one-way per process (no `zesShutdown` in the L0
//! spec). The runtime toggle defaults to OFF. Three ways to flip:
//!   - `LAIATH_SYSMAN=1` env var at server start (auto-enable for CI)
//!   - `POST /v1/admin/sysman/enable` at any time
//!   - `POST /v1/admin/sysman/disable` to stop sampling
//!
//! With sysman disabled, the freq sampler path is one atomic-bool load
//! per 50 ms tick (no init, no FFI). Histogram buckets stay zeroed;
//! peak/min report 0 (the "no observation" sentinel).
//!
//! On the iGPU UMA target, host and device share one physical pool but
//! are tracked separately because the USM counter only sees engine-side
//! allocations; host RSS additionally covers the model-weight host
//! mirrors, Python interpreter, etc.
//!
//! Sampling discipline: 50 ms cadence — short requests (< 150 ms) may
//! capture only one or two samples, but that's acceptable for
//! canary-grade observability. The thread MUST exit on `peak()`; no
//! leaked threads.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU32, Ordering};
// `OnceLock` is referenced from the Windows-only sysman context cache.
// The non-Windows fallback at the bottom of the file does not use it.
#[cfg(target_os = "windows")]
use std::sync::OnceLock;
use std::thread::JoinHandle;
use std::time::Duration;

/// Per-bucket boundaries of the GPU frequency histogram (inclusive
/// lower bound). 7 buckets cover the LNL/PTL nominal envelope:
///
///   bucket 0: [0, 500)        ← deep idle / parked
///   bucket 1: [500, 800)      ← idle
///   bucket 2: [800, 1100)     ← light load, observed often on LNL
///   bucket 3: [1100, 1400)    ← mid-clock
///   bucket 4: [1400, 1700)    ← turbo lower
///   bucket 5: [1700, 2000)    ← turbo upper
///   bucket 6: [2000, ∞)       ← peak (LNL hits 2050)
///
/// Bucket layout is deliberately fixed (not configurable) so the
/// Prometheus surface stays cheap (no labels-per-bucket explosion;
/// just `bucket_0`..`bucket_6` gauges) and so historical comparisons
/// across runs are apples-to-apples. If a future dGPU's range demands
/// re-bucketing, file an issue rather than per-deploy tweaking.
pub const GPU_FREQ_BUCKET_LOWERS_MHZ: [u32; 7] = [0, 500, 800, 1100, 1400, 1700, 2000];

/// Map a frequency reading (MHz) to a bucket index 0..=6 using the
/// `GPU_FREQ_BUCKET_LOWERS_MHZ` boundaries. Only called from the
/// Windows-only `sample_gpu_freq`.
#[cfg(target_os = "windows")]
fn freq_bucket_index(mhz: u32) -> usize {
    // Linear scan over 7 entries — branch-predictable and faster than
    // a binary search at this size.
    let mut i = 0;
    while i + 1 < GPU_FREQ_BUCKET_LOWERS_MHZ.len()
        && mhz >= GPU_FREQ_BUCKET_LOWERS_MHZ[i + 1]
    {
        i += 1;
    }
    i
}

/// Peak memory + frequency observed during a request's lifetime.
/// Bytes are converted to megabytes (rounded down) at `peak()` time
/// so the engine doesn't have to do the conversion at the FFI boundary.
///
/// Frequency fields:
/// - `peak_gpu_freq_mhz` / `min_gpu_freq_mhz`: high/low watermarks of
///   the GPU domain's `actual` clock as reported by sysman during the
///   request. Both are 0 when sysman is disabled or no samples
///   landed — callers should treat 0 as "no observation".
/// - `gpu_freq_throttle_mask`: bitwise-OR of every observed
///   `throttleReasons` mask. Non-zero means at least one sample saw
///   a throttle reason; the bits decode per the L0 sysman spec.
/// - `gpu_freq_buckets`: histogram of how many 50 ms samples landed
///   in each bucket (see `GPU_FREQ_BUCKET_LOWERS_MHZ`). All zeros if
///   sysman was disabled the whole request. Sum × 50 ms ≈ request
///   wall time; useful for "what fraction of decode was at low
///   clock?" diagnostics.
#[derive(Debug, Clone, Copy, Default)]
pub struct MemPeak {
    pub host_rss_mb: u32,
    pub device_mb: u32,
    pub kv_mb: u32,
    pub peak_gpu_freq_mhz: u32,
    pub min_gpu_freq_mhz: u32,
    pub gpu_freq_throttle_mask: u32,
    pub gpu_freq_buckets: [u32; 7],
    /// Memory (sysman): peak system-wide GPU memory USED during the
    /// request, in MB (Σmodule.size − Σmodule.free, high-water mark).
    /// `0` when sysman is disabled, no module enumerated, or no sample
    /// landed. Populated on LNL iGPU (shared UMA pool). Distinct from
    /// `device_mb` (LAIATH's own USM tracker) — this is the cross-process
    /// view from `zesMemoryGetState`.
    pub mem_sys_used_mb: u32,
    /// Memory (sysman): system-wide GPU memory TOTAL in MB (Σmodule.size).
    /// Effectively constant per device; carried for accounting context
    /// (used / total). `0` == no observation.
    pub mem_sys_total_mb: u32,
    /// Memory bandwidth (sysman): rollover-aware Δ of the read counter
    /// summed across the request, in the counter's native unit (bytes OR
    /// 32-byte transactions — driver dependent; see
    /// `laiath_kernels::sysman::memory_state`). `0` when bandwidth is
    /// unavailable / sysman disabled.
    pub mem_bw_read_delta: u64,
    /// Memory bandwidth (sysman): rollover-aware Δ of the write counter,
    /// same unit/caveats as `mem_bw_read_delta`.
    pub mem_bw_write_delta: u64,
    /// Memory bandwidth (sysman): last observed `maxBandwidth` in
    /// bytes/sec. `0` == no observation.
    pub mem_bw_max_bytes_per_s: u64,
    /// Memory bandwidth (sysman): total microseconds spanned by the
    /// counter deltas (Σ of per-tick Δtimestamp). Pair with the read /
    /// write deltas to derive an average rate. `0` == no observation.
    pub mem_bw_elapsed_us: u64,
}

/// Shared state between the sampler thread and the handle.
struct Shared {
    stop: AtomicBool,
    /// All running peaks are tracked in bytes; converted to MB at peak() time.
    peak_host_rss: AtomicU64,
    peak_device: AtomicU64,
    peak_kv: AtomicU64,
    /// GPU domain `actual` frequency hi/lo watermarks (MHz, rounded
    /// down to u32). `min_gpu_freq` initialises to `u32::MAX` so the
    /// first sample wins; if no samples land, `peak()` clamps it back
    /// to 0 (== "no observation") rather than reporting MAX.
    peak_gpu_freq_mhz: AtomicU32,
    min_gpu_freq_mhz: AtomicU32,
    gpu_freq_throttle_mask: AtomicU32,
    /// Per-bucket sample counts; bucket boundaries fixed by
    /// `GPU_FREQ_BUCKET_LOWERS_MHZ`.
    gpu_freq_buckets: [AtomicU32; 7],
    /// Sysman memory-state watermarks (MB). `used` is a high-water mark
    /// (`fetch_max`); `total` is effectively constant (stored each tick).
    /// Both stay 0 when sysman is disabled / no module enumerated.
    mem_sys_used_mb: AtomicU32,
    mem_sys_total_mb: AtomicU32,
    /// Sysman memory-bandwidth accumulators. Read/write deltas and the
    /// elapsed-µs span are summed per tick (`fetch_add`) with rollover
    /// handling done before the add; `max_bytes_per_s` keeps the last
    /// observed value (`fetch_max`, since it's a near-constant cap).
    mem_bw_read_delta: AtomicU64,
    mem_bw_write_delta: AtomicU64,
    mem_bw_max_bytes_per_s: AtomicU64,
    mem_bw_elapsed_us: AtomicU64,
}

/// Owner-side handle. Drop-or-`peak()` to stop the thread.
pub struct SamplerHandle {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl SamplerHandle {
    /// Stop the sampler thread, join it, and return the peak observation.
    /// The handle is consumed — the thread is guaranteed joined on return.
    pub fn peak(mut self) -> MemPeak {
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            // Join failure (panicked sampler) is non-fatal — return whatever
            // peak we observed. Sampler panics shouldn't fail the request.
            let _ = t.join();
        }
        let raw_min = self.shared.min_gpu_freq_mhz.load(Ordering::Relaxed);
        // `u32::MAX` sentinel means no sample landed (sysman unavailable
        // or sampling raced past stop); report 0 to mean "no observation".
        let min_gpu_freq_mhz = if raw_min == u32::MAX { 0 } else { raw_min };
        let mut buckets = [0u32; 7];
        for (i, b) in self.shared.gpu_freq_buckets.iter().enumerate() {
            buckets[i] = b.load(Ordering::Relaxed);
        }
        MemPeak {
            host_rss_mb: bytes_to_mb(self.shared.peak_host_rss.load(Ordering::Relaxed)),
            device_mb: bytes_to_mb(self.shared.peak_device.load(Ordering::Relaxed)),
            kv_mb: bytes_to_mb(self.shared.peak_kv.load(Ordering::Relaxed)),
            peak_gpu_freq_mhz: self.shared.peak_gpu_freq_mhz.load(Ordering::Relaxed),
            min_gpu_freq_mhz,
            gpu_freq_throttle_mask: self.shared.gpu_freq_throttle_mask.load(Ordering::Relaxed),
            gpu_freq_buckets: buckets,
            mem_sys_used_mb: self.shared.mem_sys_used_mb.load(Ordering::Relaxed),
            mem_sys_total_mb: self.shared.mem_sys_total_mb.load(Ordering::Relaxed),
            mem_bw_read_delta: self.shared.mem_bw_read_delta.load(Ordering::Relaxed),
            mem_bw_write_delta: self.shared.mem_bw_write_delta.load(Ordering::Relaxed),
            mem_bw_max_bytes_per_s: self.shared.mem_bw_max_bytes_per_s.load(Ordering::Relaxed),
            mem_bw_elapsed_us: self.shared.mem_bw_elapsed_us.load(Ordering::Relaxed),
        }
    }
}

impl Drop for SamplerHandle {
    fn drop(&mut self) {
        // Defensive: if the caller never calls peak() (panic, early return)
        // make sure the sampler thread doesn't leak.
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

/// Builder for the sampler. Currently only the constant USM read +
/// host-RSS read are wired; tier-2 / paged-pool sampling is plumbed
/// via the `kv_bytes_provider` callback at start-time.
pub struct MemSampler;

impl MemSampler {
    /// Start a sampler with a tier-2 / paged-pool byte-count callback.
    /// The callback is invoked from the sampler thread every 50 ms; it
    /// MUST be cheap (atomic load or short Mutex acquire). Returning
    /// `None` is treated as "0 bytes" for that sample.
    pub fn start_with<F>(kv_bytes_provider: F) -> SamplerHandle
    where
        F: Fn() -> u64 + Send + 'static,
    {
        // Honor LAIATH_SYSMAN=1 the very first time a sampler starts.
        // Idempotent.
        maybe_boot_from_env();

        let shared = Arc::new(Shared {
            stop: AtomicBool::new(false),
            peak_host_rss: AtomicU64::new(0),
            peak_device: AtomicU64::new(0),
            peak_kv: AtomicU64::new(0),
            peak_gpu_freq_mhz: AtomicU32::new(0),
            min_gpu_freq_mhz: AtomicU32::new(u32::MAX),
            gpu_freq_throttle_mask: AtomicU32::new(0),
            gpu_freq_buckets: [
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
            ],
            mem_sys_used_mb: AtomicU32::new(0),
            mem_sys_total_mb: AtomicU32::new(0),
            mem_bw_read_delta: AtomicU64::new(0),
            mem_bw_write_delta: AtomicU64::new(0),
            mem_bw_max_bytes_per_s: AtomicU64::new(0),
            mem_bw_elapsed_us: AtomicU64::new(0),
        });
        let shared_thread = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("laiath-mem-sampler".into())
            .spawn(move || sampler_loop(shared_thread, kv_bytes_provider))
            .expect("sampler thread spawn failed");
        SamplerHandle {
            shared,
            thread: Some(thread),
        }
    }

    /// Start a sampler with no KV-byte source wired (kv stays at 0).
    /// Useful for unit tests that don't have an `EngineState`.
    pub fn start() -> SamplerHandle {
        Self::start_with(|| 0)
    }
}

/// Per-thread bandwidth-delta carry. The sysman memory bandwidth
/// counters are cumulative, so a per-tick delta needs the previous
/// reading — kept here, owned by the sampler loop (one per request's
/// sampler thread). `per_module[i]` is `(read_counter, write_counter,
/// timestamp_us)` from the previous successful bandwidth read of module
/// `i`. Empty until the first read. Defined platform-uniform so
/// `sample_once`'s signature doesn't need a cfg; only the Windows
/// `sample_gpu_mem` touches it.
#[derive(Default)]
struct MemBwPrev {
    // Read only by the Windows `sample_gpu_mem`; the non-Windows stub
    // ignores it. Suppress the off-Windows "never read" warning.
    #[cfg_attr(not(target_os = "windows"), allow(dead_code))]
    per_module: Vec<(u64, u64, u64)>,
}

fn sampler_loop<F: Fn() -> u64>(shared: Arc<Shared>, kv_bytes_provider: F) {
    // Bandwidth delta carry — lives for the sampler thread's lifetime.
    let mut mem_prev = MemBwPrev::default();
    // Take an initial sample immediately so very short requests still
    // record at least one observation. (The first memory-bandwidth read
    // only seeds `mem_prev`; deltas start accumulating from tick 2.)
    sample_once(&shared, &kv_bytes_provider, &mut mem_prev);
    while !shared.stop.load(Ordering::Relaxed) {
        // `park_timeout`, not `sleep`: `SamplerHandle::peak`/`drop` unpark the
        // thread, so stopping does not wait out the rest of the 50 ms period
        // (that wait sat on every request's finalize path). A spurious early
        // wake only takes an extra sample.
        std::thread::park_timeout(Duration::from_millis(50));
        sample_once(&shared, &kv_bytes_provider, &mut mem_prev);
    }
}

fn sample_once<F: Fn() -> u64>(
    shared: &Shared,
    kv_bytes_provider: &F,
    mem_prev: &mut MemBwPrev,
) {
    if let Some(rss) = read_host_rss_bytes() {
        shared.peak_host_rss.fetch_max(rss, Ordering::Relaxed);
    }
    if let Some(usm) = read_usm_current_bytes() {
        shared.peak_device.fetch_max(usm, Ordering::Relaxed);
    }
    let kv = kv_bytes_provider();
    shared.peak_kv.fetch_max(kv, Ordering::Relaxed);
    sample_gpu_freq(shared);
    sample_gpu_mem(shared, mem_prev);
}

// =====================================================================
// GPU frequency sampling — Level Zero Sysman.
//
// Runtime gating: `SYSMAN_ENABLED: AtomicBool` toggled by
//   - `LAIATH_SYSMAN=1` env var (auto-enable on first sampler start)
//   - `enable_sysman_sampling` / `disable_sysman_sampling` (from the
//     `engine_sysman_set_enabled` ABI verb / `/v1/admin/sysman` HTTP
//     endpoints).
// Default OFF.
//
// Platform gating: the FFI implementation lives in
// `laiath_kernels::sysman` which is `cfg(target_os = "windows")`
// (`LoadLibraryA` / `ze_loader.dll`). On non-Windows the
// `sample_gpu_freq` body is a no-op stub and the runtime toggle still
// compiles so the API surface is platform-uniform.
//
// Sysman handle lifecycle: `zesInit` has no spec-defined inverse, so
// once initialised the SysmanContext stays alive for the process. The
// runtime toggle bypasses the FFI call entirely instead of trying to
// "uninit" — disable means "don't sample", not "tear down".
// =====================================================================

/// Runtime toggle. Sampler thread checks this on every tick; flipping
/// to false makes `sample_gpu_freq` a no-op without joining/restarting
/// the sampler thread (which is shared with mem_peak sampling).
static SYSMAN_ENABLED: AtomicBool = AtomicBool::new(false);

/// Set to true the first time `SysmanContext::new` is attempted, so
/// `is_sysman_initialized()` can report whether the (process-lifetime)
/// init has happened. Distinct from `SYSMAN_ENABLED` because init is
/// one-way (see `zesInit` lifecycle note above).
static SYSMAN_INIT_ATTEMPTED: AtomicBool = AtomicBool::new(false);

/// Set to true iff `SysmanContext::new` succeeded. False until the
/// first successful init; never goes back to false.
static SYSMAN_INIT_OK: AtomicBool = AtomicBool::new(false);

/// Read the `LAIATH_SYSMAN` env var once at first sampler start and
/// pre-set `SYSMAN_ENABLED` if it's `"1"` / `"true"` / `"yes"` /
/// `"on"`. Idempotent — only the first call has effect.
fn maybe_boot_from_env() {
    static BOOTED: std::sync::Once = std::sync::Once::new();
    BOOTED.call_once(|| {
        if let Ok(v) = std::env::var("LAIATH_SYSMAN") {
            let v = v.trim().to_ascii_lowercase();
            if matches!(v.as_str(), "1" | "true" | "yes" | "on") {
                SYSMAN_ENABLED.store(true, Ordering::Relaxed);
                tracing::info!(
                    target: "laiath::sysman",
                    "sysman sampling enabled at boot via LAIATH_SYSMAN={v}"
                );
            }
        }
    });
}

/// Public API for the runtime toggle. Returns the new state. Triggers
/// a lazy `SysmanContext::new` on first enable; subsequent enables are
/// cheap atomic stores.
pub fn enable_sysman_sampling() -> SysmanToggleStatus {
    SYSMAN_ENABLED.store(true, Ordering::Relaxed);
    // Force the lazy init NOW so the very next sampler tick has a
    // valid context (rather than missing the first ~50 ms of samples
    // while OnceLock initialises). Safe to call repeatedly.
    let initialised = sysman_context().is_some();
    SysmanToggleStatus {
        enabled: true,
        initialised,
    }
}

/// Public API for the runtime toggle. Returns the new state. Does
/// NOT tear down the sysman context (handles outlive the process —
/// see the lifecycle note above); future enables are immediate.
pub fn disable_sysman_sampling() -> SysmanToggleStatus {
    SYSMAN_ENABLED.store(false, Ordering::Relaxed);
    SysmanToggleStatus {
        enabled: false,
        initialised: SYSMAN_INIT_OK.load(Ordering::Relaxed),
    }
}

/// Read-only status snapshot.
pub fn sysman_toggle_status() -> SysmanToggleStatus {
    SysmanToggleStatus {
        enabled: SYSMAN_ENABLED.load(Ordering::Relaxed),
        initialised: SYSMAN_INIT_OK.load(Ordering::Relaxed),
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SysmanToggleStatus {
    pub enabled: bool,
    pub initialised: bool,
}

/// Get-or-init the process-wide sysman context (Windows only). We
/// initialise lazily so a failed init (driver missing in dev
/// container, hardware doesn't expose Sysman) doesn't fail anything
/// else; subsequent calls just see `None` and skip frequency sampling.
#[cfg(target_os = "windows")]
fn sysman_context() -> Option<&'static laiath_kernels::sysman::SysmanContext> {
    static CTX: OnceLock<Option<laiath_kernels::sysman::SysmanContext>> = OnceLock::new();
    CTX.get_or_init(|| {
        SYSMAN_INIT_ATTEMPTED.store(true, Ordering::Relaxed);
        match laiath_kernels::sysman::SysmanContext::new() {
            Ok(c) => {
                SYSMAN_INIT_OK.store(true, Ordering::Relaxed);
                Some(c)
            }
            Err(e) => {
                tracing::debug!(target: "laiath::sysman", "sysman init failed: {e}");
                None
            }
        }
    })
    .as_ref()
}

#[cfg(not(target_os = "windows"))]
fn sysman_context() -> Option<&'static ()> {
    SYSMAN_INIT_ATTEMPTED.store(true, Ordering::Relaxed);
    None
}

#[cfg(target_os = "windows")]
fn sample_gpu_freq(shared: &Shared) {
    if !SYSMAN_ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let Some(ctx) = sysman_context() else {
        return;
    };
    let snap = ctx.snapshot();
    let Some(freq) = snap.frequency else { return };
    let Some(gpu) = freq.gpu() else { return };
    if !gpu.actual_mhz.is_finite() || gpu.actual_mhz <= 0.0 {
        return;
    }
    let mhz = gpu.actual_mhz as u32;
    shared.peak_gpu_freq_mhz.fetch_max(mhz, Ordering::Relaxed);
    // fetch_min stable since Rust 1.45.
    shared.min_gpu_freq_mhz.fetch_min(mhz, Ordering::Relaxed);
    if gpu.throttle_reasons != 0 {
        shared
            .gpu_freq_throttle_mask
            .fetch_or(gpu.throttle_reasons, Ordering::Relaxed);
    }
    let bucket = freq_bucket_index(mhz);
    shared.gpu_freq_buckets[bucket].fetch_add(1, Ordering::Relaxed);
}

#[cfg(not(target_os = "windows"))]
fn sample_gpu_freq(_shared: &Shared) {
    // sysman wrapper is Windows-only (Level Zero Sysman ships as
    // ze_loader.dll). The runtime toggle public API still compiles
    // so callers don't need to cfg-guard their own code; it just
    // never has effect off-Windows.
}

/// Rollover-aware delta between two cumulative counter readings. The
/// sysman bandwidth counter is documented to wrap at 32 bits (the upper
/// bits of the u64 are unused by the driver), so a `cur < prev` is
/// treated as a single 2^32 wrap rather than a backwards jump. A
/// straight monotonic increase is just `cur - prev`.
#[cfg(target_os = "windows")]
fn counter_delta(prev: u64, cur: u64) -> u64 {
    if cur >= prev {
        cur - prev
    } else {
        // 32-bit rollover (per the zes_mem_bandwidth_t spec note).
        (1u64 << 32).wrapping_sub(prev).wrapping_add(cur)
    }
}

/// Sample sysman memory state (free/used) + bandwidth (raw cumulative
/// counters → rollover-aware per-tick delta). Gated by the same
/// `SYSMAN_ENABLED` toggle as frequency. No-op when the device has no
/// enumerable memory module (the common Intel-iGPU case — see
/// `laiath_kernels::sysman::memory_state`).
#[cfg(target_os = "windows")]
fn sample_gpu_mem(shared: &Shared, mem_prev: &mut MemBwPrev) {
    if !SYSMAN_ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let Some(ctx) = sysman_context() else {
        return;
    };
    let snap = ctx.snapshot();
    let Some(mem) = snap.memory_state else { return };

    // --- state: used / total high-water marks (MB) ---
    if let Some(used) = mem.used_bytes() {
        shared
            .mem_sys_used_mb
            .fetch_max(bytes_to_mb(used), Ordering::Relaxed);
    }
    if let Some(total) = mem.total_bytes {
        // total is effectively constant; store rather than max so a
        // late-arriving accurate value isn't clamped low. fetch_max is
        // equally fine — use it for symmetry with `used`.
        shared
            .mem_sys_total_mb
            .fetch_max(bytes_to_mb(total), Ordering::Relaxed);
    }

    // --- bandwidth: rollover-aware deltas vs the previous tick ---
    // Resize the carry to match the enumerated module count (first call
    // or a driver that changed its module list mid-flight).
    if mem_prev.per_module.len() != mem.modules.len() {
        mem_prev.per_module = vec![(0u64, 0u64, 0u64); mem.modules.len()];
        // First sizing seeds below; deltas start next tick.
    }
    let mut max_bw_seen: u64 = 0;
    for (i, m) in mem.modules.iter().enumerate() {
        let Some(bw) = m.bandwidth else { continue };
        max_bw_seen = max_bw_seen.max(bw.max_bandwidth);
        let (prev_r, prev_w, prev_ts) = mem_prev.per_module[i];
        // Only accumulate once we have a prior reading for this module
        // (prev_ts != 0 means seeded). Guards against a bogus first delta
        // off the zero-seed.
        if prev_ts != 0 && bw.timestamp_us > prev_ts {
            let d_read = counter_delta(prev_r, bw.read_counter);
            let d_write = counter_delta(prev_w, bw.write_counter);
            let d_ts = bw.timestamp_us - prev_ts;
            shared.mem_bw_read_delta.fetch_add(d_read, Ordering::Relaxed);
            shared
                .mem_bw_write_delta
                .fetch_add(d_write, Ordering::Relaxed);
            shared.mem_bw_elapsed_us.fetch_add(d_ts, Ordering::Relaxed);
        }
        mem_prev.per_module[i] = (bw.read_counter, bw.write_counter, bw.timestamp_us);
    }
    if max_bw_seen != 0 {
        shared
            .mem_bw_max_bytes_per_s
            .fetch_max(max_bw_seen, Ordering::Relaxed);
    }
}

#[cfg(not(target_os = "windows"))]
fn sample_gpu_mem(_shared: &Shared, _mem_prev: &mut MemBwPrev) {
    // sysman memory wrapper is Windows-only, same as frequency.
}

fn bytes_to_mb(b: u64) -> u32 {
    // Saturate at u32::MAX MB (= ~4 PB) which we'll never reach.
    let mb = b / (1024 * 1024);
    if mb > u32::MAX as u64 {
        u32::MAX
    } else {
        mb as u32
    }
}

// =====================================================================
// USM / device sampling
// =====================================================================

/// Read the current process-wide USM byte count (engine's tracked
/// allocator). Returns `Some(bytes)` when the tracker is reachable,
/// `None` when the tracker isn't compiled in (no-op fallback). The
/// `current` value (not `peak`) is what we sample — the sampler thread
/// computes its own per-request high-water mark via `fetch_max`, which
/// only reflects bytes-in-use during *this* request's lifetime, whereas
/// the tracker's `peak` is process-lifetime.
fn read_usm_current_bytes() -> Option<u64> {
    let (current, _peak) = laiath_kernels::vram_snapshot();
    Some(current as u64)
}

// =====================================================================
// Host RSS sampling
// =====================================================================

/// Read the current process working-set / RSS in bytes. Returns `None`
/// when the OS query fails or the platform isn't supported.
#[cfg(target_os = "windows")]
fn read_host_rss_bytes() -> Option<u64> {
    // FFI shim — we don't pull in `windows-sys` because it is not yet a
    // direct workspace dep (only transitive, and adding it would expand
    // every downstream crate's compile graph). The function we need is
    // tiny: `GetProcessMemoryInfo(GetCurrentProcess(), &mut counters,
    // sizeof(counters))`.
    use std::mem::MaybeUninit;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetProcessMemoryInfo(
            handle: *mut std::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
    }

    unsafe {
        let mut counters = MaybeUninit::<ProcessMemoryCounters>::zeroed();
        let cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        let ok = GetProcessMemoryInfo(GetCurrentProcess(), counters.as_mut_ptr(), cb);
        if ok == 0 {
            return None;
        }
        // Use the *current* working_set_size, not peak_working_set_size:
        // the latter is process-lifetime and never resets per-request.
        Some(counters.assume_init().working_set_size as u64)
    }
}

#[cfg(target_os = "linux")]
fn read_host_rss_bytes() -> Option<u64> {
    // `/proc/self/statm` field 2 = resident pages. Multiply by
    // sysconf(_SC_PAGESIZE) (typically 4096). Stays kernel-free —
    // no extra deps.
    let s = std::fs::read_to_string("/proc/self/statm").ok()?;
    let mut iter = s.split_whitespace();
    let _size = iter.next()?;
    let resident: u64 = iter.next()?.parse().ok()?;
    // SAFETY: sysconf is a C standard library call with no preconditions.
    let page = unsafe { libc_sysconf_pagesize() };
    Some(resident.saturating_mul(page))
}

#[cfg(target_os = "linux")]
fn libc_sysconf_pagesize() -> u64 {
    // Bypass libc dep with a tiny extern. `_SC_PAGESIZE = 30` on glibc.
    unsafe extern "C" {
        fn sysconf(name: i32) -> isize;
    }
    const SC_PAGESIZE: i32 = 30;
    let r = unsafe { sysconf(SC_PAGESIZE) };
    if r > 0 { r as u64 } else { 4096 }
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn read_host_rss_bytes() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Stopping the sampler must not wait out the 50 ms sampling period:
    /// `peak()` runs on every request's finalize path, so a wait there is added
    /// straight onto request latency (it quantised 1-token requests to a 50 ms grid).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn peak_does_not_wait_for_the_sampling_period() {
        // Let the thread take its initial sample and go to sleep.
        let h = MemSampler::start();
        std::thread::sleep(Duration::from_millis(10));
        let t = Instant::now();
        let _ = h.peak();
        let waited = t.elapsed();
        assert!(
            waited < Duration::from_millis(30),
            "peak() took {waited:?}; the stop must interrupt the 50 ms wait"
        );
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    /// `disable_sysman_sampling` clears the enable flag and reports the init flag
    /// as `sysman_toggle_status()` does (fixed by construction). Flag restored.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp25b_disable_sysman_sampling_clears_flag() {
        let prev = SYSMAN_ENABLED.load(Ordering::Relaxed);
        SYSMAN_ENABLED.store(true, Ordering::Relaxed);
        let s = disable_sysman_sampling();
        assert!(!s.enabled);
        assert!(!SYSMAN_ENABLED.load(Ordering::Relaxed));
        assert_eq!(s.initialised, SYSMAN_INIT_OK.load(Ordering::Relaxed));
        let st = sysman_toggle_status();
        assert!(!st.enabled);
        SYSMAN_ENABLED.store(prev, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;

    fn wp28o_shared() -> Arc<Shared> {
        Arc::new(Shared {
            stop: AtomicBool::new(false),
            peak_host_rss: AtomicU64::new(0),
            peak_device: AtomicU64::new(0),
            peak_kv: AtomicU64::new(0),
            peak_gpu_freq_mhz: AtomicU32::new(0),
            min_gpu_freq_mhz: AtomicU32::new(u32::MAX),
            gpu_freq_throttle_mask: AtomicU32::new(0),
            gpu_freq_buckets: [
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
            ],
            mem_sys_used_mb: AtomicU32::new(0),
            mem_sys_total_mb: AtomicU32::new(0),
            mem_bw_read_delta: AtomicU64::new(0),
            mem_bw_write_delta: AtomicU64::new(0),
            mem_bw_max_bytes_per_s: AtomicU64::new(0),
            mem_bw_elapsed_us: AtomicU64::new(0),
        })
    }

    /// `peak()` on a handle with no thread and a recorded min frequency reports
    /// the stored values (the sentinel clamp is skipped) and the histogram.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28o_peak_without_thread_reports_stored_values() {
        let shared = wp28o_shared();
        shared.min_gpu_freq_mhz.store(1234, Ordering::Relaxed);
        shared.peak_gpu_freq_mhz.store(2050, Ordering::Relaxed);
        shared.gpu_freq_buckets[3].store(9, Ordering::Relaxed);
        shared.peak_kv.store(5 * 1024 * 1024, Ordering::Relaxed);
        let h = SamplerHandle { shared, thread: None };
        let p = h.peak();
        assert_eq!(p.min_gpu_freq_mhz, 1234);
        assert_eq!(p.peak_gpu_freq_mhz, 2050);
        assert_eq!(p.gpu_freq_buckets[3], 9);
        assert_eq!(p.kv_mb, 5);
        // Dropping a handle that has no thread must not panic and sets stop.
        let shared2 = wp28o_shared();
        drop(SamplerHandle { shared: Arc::clone(&shared2), thread: None });
        assert!(shared2.stop.load(Ordering::Relaxed));
        // Sentinel min maps to 0 (no observation).
        let h = SamplerHandle { shared: wp28o_shared(), thread: None };
        assert_eq!(h.peak().min_gpu_freq_mhz, 0);
    }

    /// `sample_once` folds the provider's byte count into `peak_kv` as a max.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28o_sample_once_updates_kv_peak() {
        let shared = wp28o_shared();
        let mut prev = MemBwPrev::default();
        sample_once(&shared, &|| 3 * 1024 * 1024u64, &mut prev);
        assert_eq!(shared.peak_kv.load(Ordering::Relaxed), 3 * 1024 * 1024);
        sample_once(&shared, &|| 1u64, &mut prev);
        assert_eq!(shared.peak_kv.load(Ordering::Relaxed), 3 * 1024 * 1024);
    }

    // RESIDUE engine_mem_sampler.rs maybe_boot_from_env@374 reads LAIATH_SYSMAN inside a process-global std::sync::Once nobody can reset
}
