// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Host-side bounded LRU pool of on-disk SOA expert records.
//!
//! Single flat pool: `n_layers * n_experts * pool_fraction` slots, each
//! holding one expert's complete gate+up+down SOA data in a single USM
//! buffer (64-byte aligned).  Unified LRU across all layers.  GPU kernel
//! reads USM pointers directly — zero H2D copy.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};

use laiath_kernels::gpu::{
    raw_malloc_device, raw_free_tracked, raw_malloc_device_only, raw_copy_swap,
    raw_memcpy_h2d_copy_queue_tiers, raw_copy_queue_wait_tiers, host_available_memory_bytes, HostBuffer,
};
use super::expert_shard_source::ShardSource;
use super::expert_ssd_store::{self, CombinedHeader};
use super::expert_tiers::{HostAlloc, HostTier, PinSet, TierBudget, TierIo, PIN_RINGS};
use super::expert_table::{
    expert_plane_offsets, needs_regrow, resolve_ptrs_bytes, table_init_decision, KeyState, Loc, TableCounters,
    TableIo, TableMaint, TableMaintCfg, TableMode,
};

/// Cumulative wall-clock time (ns) + call count spent inside
/// `score_occupied_for_evict` on the SYNCHRONOUS fallback path only
/// (`acquire_slot_for_write`'s miss branch) — answers "is the O(capacity)
/// LFRU scan actually a hot-path cost worth moving to a background thread?"
/// Deliberately excludes the background evict-thread's own calls (those are
/// already off the hot path by construction; only the sync path's cost is
/// in question). No-op cost when nobody reads these (just two atomic adds).
static FALLBACK_SCORE_NANOS: AtomicU64 = AtomicU64::new(0);
static FALLBACK_SCORE_CALLS: AtomicU64 = AtomicU64::new(0);
pub fn fallback_score_stats() -> (u64, u64) {
    (FALLBACK_SCORE_NANOS.load(Ordering::Relaxed), FALLBACK_SCORE_CALLS.load(Ordering::Relaxed))
}

/// Cumulative wall-clock time (ns) + call count spent WAITING to acquire, and
/// separately spent HOLDING (i.e. blocking every other caller of),
/// `ModelWeights::decode_ssd_pool`'s mutex in `with_decode_ssd_pool` — split
/// three ways by caller: the main decode/verify thread, the predictive-prefetch
/// worker thread, and the evict worker thread (tagged via
/// `mark_current_thread_as_ssd_bg`/`mark_current_thread_as_ssd_evict`).
///
/// Answers the lock-contention hypothesis directly: if predictive prefetch's
/// own SSD read (held under this same lock — see `moe_qwen.rs`'s prefetch
/// worker) routinely blocks the main thread's real fetch, `MAIN_LOCK_WAIT_*`
/// should show non-trivial wait time that grows when prefetch is on, AND
/// `PREFETCH_LOCK_HOLD_*` should show the prefetch thread's SSD reads eating
/// a comparable amount of wall clock while holding the lock — the hold-time
/// side is the direct cause of the wait-time side, not an independent
/// coincidence (a backpressure drop-rate stat alone can't distinguish "no
/// contention" from "main's own wait keeps prefetch's `done` flag always
/// true by the time the next attempt runs" — see `moe_qwen::try_prefetch`).
/// Four atomic adds per call when `LAIATH_SSD_POOL_STATS=1`, zero cost
/// otherwise (the `Instant::now()` calls are skipped entirely — see
/// `with_decode_ssd_pool`).
static MAIN_LOCK_WAIT_NANOS: AtomicU64 = AtomicU64::new(0);
static MAIN_LOCK_WAIT_CALLS: AtomicU64 = AtomicU64::new(0);
static MAIN_LOCK_HOLD_NANOS: AtomicU64 = AtomicU64::new(0);
static MAIN_LOCK_HOLD_CALLS: AtomicU64 = AtomicU64::new(0);
static PREFETCH_LOCK_WAIT_NANOS: AtomicU64 = AtomicU64::new(0);
static PREFETCH_LOCK_WAIT_CALLS: AtomicU64 = AtomicU64::new(0);
static PREFETCH_LOCK_HOLD_NANOS: AtomicU64 = AtomicU64::new(0);
static PREFETCH_LOCK_HOLD_CALLS: AtomicU64 = AtomicU64::new(0);
static EVICT_LOCK_WAIT_NANOS: AtomicU64 = AtomicU64::new(0);
static EVICT_LOCK_WAIT_CALLS: AtomicU64 = AtomicU64::new(0);
static EVICT_LOCK_HOLD_NANOS: AtomicU64 = AtomicU64::new(0);
static EVICT_LOCK_HOLD_CALLS: AtomicU64 = AtomicU64::new(0);

pub fn record_main_lock_wait(nanos: u64) {
    MAIN_LOCK_WAIT_NANOS.fetch_add(nanos, Ordering::Relaxed);
    MAIN_LOCK_WAIT_CALLS.fetch_add(1, Ordering::Relaxed);
}
pub fn record_main_lock_hold(nanos: u64) {
    MAIN_LOCK_HOLD_NANOS.fetch_add(nanos, Ordering::Relaxed);
    MAIN_LOCK_HOLD_CALLS.fetch_add(1, Ordering::Relaxed);
}
pub fn record_prefetch_lock_wait(nanos: u64) {
    PREFETCH_LOCK_WAIT_NANOS.fetch_add(nanos, Ordering::Relaxed);
    PREFETCH_LOCK_WAIT_CALLS.fetch_add(1, Ordering::Relaxed);
}
pub fn record_prefetch_lock_hold(nanos: u64) {
    PREFETCH_LOCK_HOLD_NANOS.fetch_add(nanos, Ordering::Relaxed);
    PREFETCH_LOCK_HOLD_CALLS.fetch_add(1, Ordering::Relaxed);
}
pub fn record_evict_lock_wait(nanos: u64) {
    EVICT_LOCK_WAIT_NANOS.fetch_add(nanos, Ordering::Relaxed);
    EVICT_LOCK_WAIT_CALLS.fetch_add(1, Ordering::Relaxed);
}
pub fn record_evict_lock_hold(nanos: u64) {
    EVICT_LOCK_HOLD_NANOS.fetch_add(nanos, Ordering::Relaxed);
    EVICT_LOCK_HOLD_CALLS.fetch_add(1, Ordering::Relaxed);
}
/// `(wait_nanos, wait_calls, hold_nanos, hold_calls)` for main / prefetch / evict.
pub fn lock_wait_stats() -> ((u64, u64, u64, u64), (u64, u64, u64, u64), (u64, u64, u64, u64)) {
    (
        (
            MAIN_LOCK_WAIT_NANOS.load(Ordering::Relaxed), MAIN_LOCK_WAIT_CALLS.load(Ordering::Relaxed),
            MAIN_LOCK_HOLD_NANOS.load(Ordering::Relaxed), MAIN_LOCK_HOLD_CALLS.load(Ordering::Relaxed),
        ),
        (
            PREFETCH_LOCK_WAIT_NANOS.load(Ordering::Relaxed), PREFETCH_LOCK_WAIT_CALLS.load(Ordering::Relaxed),
            PREFETCH_LOCK_HOLD_NANOS.load(Ordering::Relaxed), PREFETCH_LOCK_HOLD_CALLS.load(Ordering::Relaxed),
        ),
        (
            EVICT_LOCK_WAIT_NANOS.load(Ordering::Relaxed), EVICT_LOCK_WAIT_CALLS.load(Ordering::Relaxed),
            EVICT_LOCK_HOLD_NANOS.load(Ordering::Relaxed), EVICT_LOCK_HOLD_CALLS.load(Ordering::Relaxed),
        ),
    )
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum SsdThreadKind { Main, Prefetch, Evict }

thread_local! {
    /// Set once, at the top of the SSD prefetch/evict worker threads'
    /// closures (`moe_qwen.rs`'s `SsdPrefetchState::new`) — lets
    /// `with_decode_ssd_pool` attribute lock-wait/hold time to the right
    /// bucket without threading a parameter through every call site.
    static SSD_THREAD_KIND: std::cell::Cell<SsdThreadKind> = std::cell::Cell::new(SsdThreadKind::Main);
}
pub fn mark_current_thread_as_ssd_bg() {
    SSD_THREAD_KIND.with(|c| c.set(SsdThreadKind::Prefetch));
}
pub fn mark_current_thread_as_ssd_evict() {
    SSD_THREAD_KIND.with(|c| c.set(SsdThreadKind::Evict));
}
/// Kept for any external caller still asking "is this a background thread at
/// all" (true for both prefetch and evict workers).
pub fn current_thread_is_ssd_bg() -> bool {
    SSD_THREAD_KIND.with(|c| c.get() != SsdThreadKind::Main)
}
pub fn current_thread_is_ssd_evict() -> bool {
    SSD_THREAD_KIND.with(|c| c.get() == SsdThreadKind::Evict)
}
pub fn current_thread_is_ssd_prefetch() -> bool {
    SSD_THREAD_KIND.with(|c| c.get() == SsdThreadKind::Prefetch)
}

/// Per-read-kind wall-clock time (ns) + call count, split by WHICH disk read
/// actually happened: a single full-block read (no prefetch involved, or
/// prefetch's own first-stage gate+up read), vs. the real-path completion
/// read that finishes a `Candidate` slot's missing tail (down plane) after a
/// prefetch guess was right. This directly tests the "two separate reads
/// cost more than one combined read" hypothesis (per-syscall/seek overhead
/// doubled for the same total bytes) — if `FULL_MISS_READ` avg_us is NOT
/// roughly >= `PREFETCH_FIRST_READ` avg_us + `CANDIDATE_COMPLETE_READ` avg_us
/// scaled by their respective fractions, the split-read path has a real
/// per-read fixed-cost tax that a single combined read doesn't pay. Three
/// atomic-pair updates, all gated behind `LAIATH_SSD_POOL_STATS=1` — zero
/// cost otherwise (same pattern as the lock-wait/hold stats above).
static FULL_MISS_READ_NANOS: AtomicU64 = AtomicU64::new(0);
static FULL_MISS_READ_CALLS: AtomicU64 = AtomicU64::new(0);
static CANDIDATE_COMPLETE_READ_NANOS: AtomicU64 = AtomicU64::new(0);
static CANDIDATE_COMPLETE_READ_CALLS: AtomicU64 = AtomicU64::new(0);
static PREFETCH_FIRST_READ_NANOS: AtomicU64 = AtomicU64::new(0);
static PREFETCH_FIRST_READ_CALLS: AtomicU64 = AtomicU64::new(0);

fn record_full_miss_read(nanos: u64) {
    FULL_MISS_READ_NANOS.fetch_add(nanos, Ordering::Relaxed);
    FULL_MISS_READ_CALLS.fetch_add(1, Ordering::Relaxed);
}
fn record_candidate_complete_read(nanos: u64) {
    CANDIDATE_COMPLETE_READ_NANOS.fetch_add(nanos, Ordering::Relaxed);
    CANDIDATE_COMPLETE_READ_CALLS.fetch_add(1, Ordering::Relaxed);
}
fn record_prefetch_first_read(nanos: u64) {
    PREFETCH_FIRST_READ_NANOS.fetch_add(nanos, Ordering::Relaxed);
    PREFETCH_FIRST_READ_CALLS.fetch_add(1, Ordering::Relaxed);
}
/// `(full_miss, candidate_complete, prefetch_first)`, each `(nanos, calls)`.
pub fn read_kind_stats() -> ((u64, u64), (u64, u64), (u64, u64)) {
    (
        (FULL_MISS_READ_NANOS.load(Ordering::Relaxed), FULL_MISS_READ_CALLS.load(Ordering::Relaxed)),
        (CANDIDATE_COMPLETE_READ_NANOS.load(Ordering::Relaxed), CANDIDATE_COMPLETE_READ_CALLS.load(Ordering::Relaxed)),
        (PREFETCH_FIRST_READ_NANOS.load(Ordering::Relaxed), PREFETCH_FIRST_READ_CALLS.load(Ordering::Relaxed)),
    )
}

/// Global expert hit/miss accumulators for the SSD pool. Updated inside
/// `HostSoaPool::record_fetch` and `HostSoaPool::stash_stats_from_drop`;
/// read by the engine at request-finalize time to populate
/// `RFeatureTrace::ssd_expert_{hits,misses}`. Zero when the pool is
/// disabled or stats are off.
static SSD_EXPERT_HITS: AtomicU64 = AtomicU64::new(0);
static SSD_EXPERT_MISSES: AtomicU64 = AtomicU64::new(0);

/// Snapshot the global SSD expert hit/miss counters for surfacing in
/// per-request feature traces.
pub fn ssd_expert_stats_snapshot() -> (u64, u64) {
    (
        SSD_EXPERT_HITS.load(Ordering::Relaxed),
        SSD_EXPERT_MISSES.load(Ordering::Relaxed),
    )
}


/// One expert's combined block (gate+up+down SOA in one USM buffer).
/// Plane pointers are computed from `data + offsets`.
#[derive(Clone)]
pub struct CombinedExpertData {
    pub gate_dtype: u32,
    pub up_dtype: u32,
    pub down_dtype: u32,
    /// USM pointer — valid from both CPU and GPU.
    pub data: *const u8,
    /// Byte sizes of each kind within `data`.
    pub gate_len: usize,
    pub up_len: usize,
    pub down_len: usize,
}

/// Which read a `ReadJob` performs (selects the read-kind counter in `publish`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ReadKind {
    FullMiss,
    CandidateComplete,
    PrefetchFirst,
}

/// `*mut u8` into a Pending slot's USM buffer, movable to an IO thread.
#[derive(Copy, Clone, Debug)]
pub struct SendPtr(pub *mut u8);
// SAFETY: the pointee is a USM slot buffer exclusively owned by one Pending
// job until `publish`; USM pointers are valid from any host thread.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// One SSD read to run outside the pool lock into a Pending slot.
#[derive(Clone, Debug)]
pub struct ReadJob {
    pub slot: usize,
    pub layer: usize,
    pub expert_idx: usize,
    /// Byte range of the combined block to read (`0..block_len` or `boundary..block_len`).
    pub range: std::ops::Range<usize>,
    /// Slot buffer + `range.start`.
    pub dst: SendPtr,
    /// Bytes available at `dst` (`max_block_len - range.start`): the destination
    /// slice for `read_expert_combined_into` (sector-padded reads need headroom).
    pub dst_cap: usize,
    pub kind: ReadKind,
    /// Claim time, `Some` only when `LAIATH_SSD_POOL_STATS=1` (read-kind nanos).
    pub claimed_at: Option<std::time::Instant>,
}

/// Result of `claim_layer`.
pub struct LayerClaim {
    /// Per wanted (t,k) entry, the effective expert (after SMOE substitution).
    pub resolved: Vec<usize>,
    /// Reads to run outside the lock (deduplicated, one per Pending slot).
    pub jobs: Vec<ReadJob>,
    /// Effective experts Pending from an earlier claim (another claimer's read).
    pub foreign: Vec<usize>,
    /// Pool generation observed at claim time (see `HostSoaPool::generation`).
    pub generation: u64,
}

/// Tri-state slot lifecycle: `Free` (idle, in `free_list`) -> `Candidate`
/// (predictive-prefetch wrote only part of the block) -> `Occupied` (full
/// gate+up+down resident, safe for the GPU kernel to read). See the plan
/// doc's state-machine diagram.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SlotState {
    Free,
    Candidate,
    Occupied,
    /// A slot claimed by `claim_layer` whose SSD read is in flight outside
    /// the pool lock. Registered in `key_to_slot`, never evictable/reclaimable,
    /// never read by a kernel. `publish` turns it `Occupied` (or rolls it back).
    Pending,
}

/// Bitset of which SOA planes are currently resident in a slot's USM buffer.
/// Only meaningful while `state == Candidate` (an `Occupied` slot always has
/// all three bits set).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct PlaneMask(u8);

impl PlaneMask {
    const GATE: u8 = 1;
    const UP: u8 = 2;
    const DOWN: u8 = 4;
    const ALL: u8 = Self::GATE | Self::UP | Self::DOWN;

    fn none() -> Self { PlaneMask(0) }
    fn all() -> Self { PlaneMask(Self::ALL) }
}

struct PoolSlot {
    layer: usize,
    expert_idx: usize,
    lru_tick: u64,
    batch_tick: u64,
    /// Access count, used only by the LFRU eviction score
    /// (`LAIATH_SSD_POOL_LFRU=1`) — incremented on every hit, set to 1 on
    /// insert. Unused (stays 1) when LFRU is off.
    freq: u64,
    /// Single USM allocation holding gate+up+down SOA (64B aligned).
    data: *mut u8,
    data_len: usize,
    combined: CombinedExpertData,
    state: SlotState,
    loaded_planes: PlaneMask,
    /// `false` for slots carved from the dGPU tier slab (freed once by `DgpuTiers::drop`).
    owned: bool,
    /// Meaningful only while `state == Pending`: the state the slot was in
    /// before the claim (`Free` = full miss, `Candidate` = completing a
    /// partial prefetch).
    pending_from: SlotState,
}

impl Drop for PoolSlot {
    fn drop(&mut self) {
        if self.owned && !self.data.is_null() && self.data_len > 0 {
            // Every owned slot is allocated by `raw_malloc_device` (records `data_len` as Tag::Other), so the
            // free must be the tracked one: a bare `laiath_gpu_free` left the VRAM tracker counting every
            // dropped slot (issue 312 WP-MEM1: +~810 MB of tracker `current`/peak per decode_ext grow/shrink cycle).
            raw_free_tracked(self.data, self.data_len);
        }
    }
}

// ---------------------------------------------------------------------------
// dGPU 3-tier (task 10-08-dgpu-smoe-3tier, WP2): VRAM slab -> pinned host tier
// -> SSD. Reachable only through `HostSoaPool.tiers = Some(..)`, which is built
// only by `HostSoaPool::new_tiered` (dGPU + SSD offload). `None` = today's path.
// ---------------------------------------------------------------------------

/// `LAIATH_MOE_TIERS_VERIFY=1` (test-only): hash-verify every VRAM slot filled in
/// the previous batch against the bytes it was copied from.
pub(crate) fn tiers_verify_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| laiath_diag::diag_env!("LAIATH_MOE_TIERS_VERIFY").as_deref() == Ok("1"))
}

/// `LAIATH_MOE_TIERS_SLOW_COPY_MB=<n>` (test-only): queue an n-MB dummy tagged
/// copy before each tier H2D, widening any missing copy->compute dependency.
fn tiers_slow_copy_mb() -> usize {
    static F: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        std::env::var("LAIATH_MOE_TIERS_SLOW_COPY_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    })
}

fn hash_bytes(p: *const u8, n: usize) -> u64 {
    // SAFETY: caller passes a readable host range of `n` bytes.
    let s = unsafe { std::slice::from_raw_parts(p, n) };
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for c in s.chunks(8) {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0x0000_0100_0000_01b3);
        h ^= h >> 29;
    }
    h
}

struct SlowCopy {
    host: HostBuffer,
    dev: *mut u8,
    bytes: usize,
}

impl Drop for SlowCopy {
    fn drop(&mut self) {
        if !self.dev.is_null() {
            raw_free_tracked(self.dev, self.bytes);
        }
    }
}

/// Real `TierIo`: tier copies go on the TAGGED copy-queue list
/// (`raw_memcpy_h2d_copy_queue_tiers` / `raw_copy_swap`); the wait is the tier-only
/// host wait (`raw_copy_queue_wait_tiers`, NOT the legacy whole-queue wait).
pub struct SyclTierIo {
    slow: Option<SlowCopy>,
    /// Demotion d2hs issued on the tier copy queue (KR18 null-`host_in` sentinel), WP18b.
    demote_d2h: u64,
    /// Demotion d2hs that fell back to the blocking `raw_memcpy_d2h` (sentinel rc != 0), WP18b.
    demote_blocking: u64,
}

impl SyclTierIo {
    pub fn new() -> Self {
        let mb = tiers_slow_copy_mb();
        let slow = if mb > 0 {
            let bytes = mb << 20;
            match (HostBuffer::new(bytes), raw_malloc_device_only(bytes)) {
                (Ok(host), dev) if !dev.is_null() => Some(SlowCopy { host, dev, bytes }),
                _ => {
                    eprintln!("[moe_tiers] SLOW_COPY_MB={mb}: dummy buffer alloc failed, knob ignored");
                    None
                }
            }
        } else {
            None
        };
        SyclTierIo { slow, demote_d2h: 0, demote_blocking: 0 }
    }

    fn dummy_copy(&self) {
        if let Some(s) = &self.slow {
            let _ = raw_memcpy_h2d_copy_queue_tiers(s.dev, s.host.as_ptr(), s.bytes);
        }
    }
}

impl TierIo for SyclTierIo {
    fn h2d(&mut self, dev: *mut u8, host: *const u8, n: usize) -> anyhow::Result<()> {
        self.dummy_copy();
        let rc = raw_memcpy_h2d_copy_queue_tiers(dev, host, n);
        anyhow::ensure!(rc == 0, "tier h2d copy failed (rc={rc})");
        Ok(())
    }
    fn swap(&mut self, dev: *mut u8, host_out: *mut u8, host_in: *const u8, n: usize) -> anyhow::Result<()> {
        self.dummy_copy();
        let rc = raw_copy_swap(dev, host_out, host_in, n);
        anyhow::ensure!(rc == 0, "tier copy_swap failed (rc={rc})");
        Ok(())
    }
    fn wait_copies(&mut self) -> anyhow::Result<()> {
        let rc = raw_copy_queue_wait_tiers();
        anyhow::ensure!(rc == 0, "tier copy wait failed (rc={rc})");
        Ok(())
    }
}

/// Real `HostAlloc`: pinned `HostBuffer` chunks kept alive for the tier's lifetime.
pub struct PinnedHostAlloc {
    bufs: Vec<HostBuffer>,
}

// Memprof tag for the host expert pool. `HostBuffer` already counts these bytes in the
// vram_tracker host_pinned bucket, so only the file-sink line is written here (the
// `memtrace_alloc!(device = "cpu")` macro would count them twice). Tag = ExpertCache.
impl Drop for PinnedHostAlloc {
    fn drop(&mut self) {
        let bytes: usize = self.bufs.iter().map(|b| b.size()).sum();
        if bytes > 0 {
            crate::memtrace::file_log(format_args!(
                "free  cpu scope=host_expert_pool tag=ExpertCache bytes={bytes} live={}",
                laiath_kernels::vram_tracker::host_pinned_snapshot().0
            ));
        }
    }
}

impl PinnedHostAlloc {
    pub fn new() -> Self {
        PinnedHostAlloc { bufs: Vec::new() }
    }
}

impl HostAlloc for PinnedHostAlloc {
    fn alloc_chunk(&mut self, bytes: usize) -> Option<*mut u8> {
        match HostBuffer::new(bytes) {
            Ok(b) => {
                let p = b.as_mut_ptr();
                crate::memtrace::file_log(format_args!(
                    "alloc cpu scope=host_expert_pool tag=ExpertCache bytes={bytes} live={}",
                    laiath_kernels::vram_tracker::host_pinned_snapshot().0
                ));
                self.bufs.push(b);
                Some(p)
            }
            Err(_) => None,
        }
    }
    fn mem_available(&self) -> Option<u64> {
        host_available_memory_bytes()
    }
}

/// Result of `HostSoaPool::fetch_split_for_cpu` (contract C-SPLIT).
pub struct CpuSplit {
    /// `recs[i]` is `None` iff flat entry `i` is in `cpu` (computed on the host, no promotion).
    pub recs: Vec<Option<CombinedExpertData>>,
    /// `(flat index, pinned host-slot pointer)` per CPU-served entry; repeated experts share one pin.
    pub cpu: Vec<(usize, *const u8)>,
}

/// Counters of the stream-mode (qwen4moe) CPU split: host-tier hits served by the CPU, and the
/// per-forward policy feed state.
#[derive(Default)]
struct CpuStreamState {
    /// Host-tier hits served by the CPU in place (counted as host reads by the policy).
    host_cpu_reads: u64,
    last_layer: Option<usize>,
    prev_host: u64,
    prev_vram: u64,
    steps: u64,
    /// Round-H hot-use dump (C-H-DUMP): CPU-served uses of each key (`layer * n_experts + e`) in its
    /// current episode, u16 saturating. Empty until the first split call (a pool without a CPU
    /// runtime never allocates it).
    use_count: Vec<u16>,
    /// `steps` value of each key's latest CPU-served use.
    last_step: Vec<u64>,
    /// Closed episodes by use count: b1 b2 b3 b4 b5_8 b9p.
    closed_b: [u64; 6],
    /// Reuse gaps (steps between consecutive uses in one episode): gap1 gap2_4 gap5_16 gap17_64 gap65p.
    gap_b: [u64; 5],
    closed_host: u64,
    closed_ssd: u64,
    /// Hotness gate N (C-H-GATE): None = off (a CPU-served key is never promoted by pass 1).
    promote_after: Option<u16>,
    /// Pass-1 keys classified "promote" by the gate.
    gate_promotions: u64,
    /// Test observation: the `(d_host, d_vram)` pairs fed to `policy_evaluate`.
    #[cfg(test)]
    fed: Vec<(u64, u64)>,
}

impl CpuStreamState {
    fn use_bucket(c: u16) -> usize {
        match c {
            0 | 1 => 0,
            2 => 1,
            3 => 2,
            4 => 3,
            5..=8 => 4,
            _ => 5,
        }
    }

    /// One CPU-served use of key index `idx`: counts it and records the reuse gap.
    fn note_use(&mut self, idx: usize) {
        if idx >= self.use_count.len() {
            return;
        }
        if self.use_count[idx] > 0 {
            let g = self.steps.saturating_sub(self.last_step[idx]);
            let b = match g {
                0 | 1 => 0,
                2..=4 => 1,
                5..=16 => 2,
                17..=64 => 3,
                _ => 4,
            };
            self.gap_b[b] += 1;
        }
        self.use_count[idx] = self.use_count[idx].saturating_add(1);
        self.last_step[idx] = self.steps;
    }

    /// Closes the episode of key index `idx` (a VRAM insert or a prefill host-tier re-entry).
    /// No-op without a per-key vector or when the key has no CPU-served use.
    fn close_episode(&mut self, idx: usize, from_host: bool) {
        let Some(c) = self.use_count.get(idx).copied() else { return };
        if c == 0 {
            return;
        }
        self.closed_b[Self::use_bucket(c)] += 1;
        if from_host {
            self.closed_host += 1;
        } else {
            self.closed_ssd += 1;
        }
        self.use_count[idx] = 0;
        self.last_step[idx] = 0;
    }

    /// `[moe_cpu] hot ...` line (C-H-DUMP). `promote_after` is the pool's gate N (`off` when unset), `gate_promotions` the pass-1 promote count.
    fn hot_line(&self) -> String {
        let mut o = [0u64; 6];
        let mut open = 0u64;
        for &c in &self.use_count {
            if c > 0 {
                o[Self::use_bucket(c)] += 1;
                open += 1;
            }
        }
        let b = &self.closed_b;
        let g = &self.gap_b;
        format!(
            "[moe_cpu] hot episodes={} b1={} b2={} b3={} b4={} b5_8={} b9p={} o1={} o2={} o3={} o4={} o5_8={} o9p={} \
             open={} closed_host={} closed_ssd={} gap1={} gap2_4={} gap5_16={} gap17_64={} gap65p={} \
             promote_after={} gate_promotions={}",
            self.closed_host + self.closed_ssd + open,
            b[0], b[1], b[2], b[3], b[4], b[5],
            o[0], o[1], o[2], o[3], o[4], o[5],
            open, self.closed_host, self.closed_ssd,
            g[0], g[1], g[2], g[3], g[4],
            self.promote_after.map_or_else(|| "off".to_string(), |n| n.to_string()),
            self.gate_promotions,
        )
    }
}

/// Upper page-in count (inclusive) of each closed-forward histogram bucket but the last, which is unbounded.
const PAGING_HIST_EDGES: [u64; 7] = [0, 4, 16, 32, 64, 128, 256];

/// Paging shape of a streaming tiered pool: page-ins (VRAM misses filled by `fetch_tiered`) per forward and
/// per layer, and the time spent in SSD reads. Cumulative since the pool was built.
struct PagingStats {
    fwds: u64,
    fwd_page_ins: u64,
    fwd_open: u64,
    fwd_hist: [u64; PAGING_HIST_EDGES.len() + 1],
    last_layer: Option<usize>,
    ssd_read_ns: u64,
    layer_host: Vec<u64>,
    layer_ssd: Vec<u64>,
}

impl PagingStats {
    fn new(n_layers: usize) -> Self {
        PagingStats {
            fwds: 0, fwd_page_ins: 0, fwd_open: 0, fwd_hist: [0; PAGING_HIST_EDGES.len() + 1],
            last_layer: None, ssd_read_ns: 0, layer_host: vec![0; n_layers], layer_ssd: vec![0; n_layers],
        }
    }

    /// A lookup for `layer` arrives: a strictly lower layer than the previous one closes the open forward.
    fn note_layer(&mut self, layer: usize) {
        if self.last_layer.is_some_and(|l| layer < l) {
            let bucket = PAGING_HIST_EDGES.iter().position(|&edge| self.fwd_open <= edge);
            self.fwd_hist[bucket.unwrap_or(PAGING_HIST_EDGES.len())] += 1;
            self.fwds += 1;
            self.fwd_page_ins += self.fwd_open;
            self.fwd_open = 0;
        }
        self.last_layer = Some(layer);
    }

    fn on_page_in(&mut self, layer: usize, host_hit: bool) {
        self.fwd_open += 1;
        if host_hit {
            self.layer_host[layer] += 1;
        } else {
            self.layer_ssd[layer] += 1;
        }
    }

    /// `[moe_tiers] paging ...` line.
    fn line(&self) -> String {
        let list = |v: &[u64]| v.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
        format!(
            "[moe_tiers] paging fwds={} fwd_page_ins={} fwd_open={} fwd_hist={} ssd_read_us={} layer_host={} layer_ssd={}",
            self.fwds, self.fwd_page_ins, self.fwd_open, list(&self.fwd_hist), self.ssd_read_ns / 1000,
            list(&self.layer_host), list(&self.layer_ssd),
        )
    }
}

/// Tier state of a tiered `HostSoaPool` (plan §3.2/§3.3).
pub struct DgpuTiers {
    paging: PagingStats,
    slab: *mut u8,
    slab_bytes: usize,
    free_slab: bool,
    /// `ManuallyDrop`: after a prefetch drain timeout the pinned store is leaked, never freed (`Drop`).
    host: std::mem::ManuallyDrop<HostTier>,
    io: Box<dyn TierIo>,
    /// Keys read from SSD at least once (for `ssd_rereads`).
    seen: HashSet<(usize, usize)>,
    /// Keys demoted VRAM->host in the current batch: their D2H may be in flight, so a
    /// host-hit on one of them must wait first (same-slot rule, plan §3.5 step 8).
    demoted_batch: HashSet<(usize, usize)>,
    /// Test accessor (C-TEST): `demoted_batch` as it stood when the last `tiers_begin_batch` cleared it.
    #[cfg(test)]
    demoted_last: Vec<(usize, usize)>,
    sync_waits: u64,
    pending_error: Option<String>,
    verify: bool,
    verify_pending: Vec<(*const u8, usize, usize, usize)>, // (dev, block_len, layer, expert)
    verified: u64,
    verify_mismatch: u64,
    evict_scans: u64,
    /// VRAM slot indices pinned by an in-flight prefill assembly (WP5): never victims.
    prefill_pins: PinSet,
}

/// Where one routed expert of a layer can be read from for a prefill image (WP5).
#[derive(Debug, Clone, Copy)]
pub enum ExpertSource {
    /// Device slab slot (combined block at the pointer); read with an async D2H.
    Vram(*const u8),
    /// Pinned host-tier slot (combined block at the pointer); read with a CPU memcpy.
    Host(*const u8),
    /// Not resident: read from the SSD store.
    Ssd,
}

impl Drop for DgpuTiers {
    fn drop(&mut self) {
        let _ = self.io.wait_copies();
        // A timed-out drain leaves the worker free to read the pinned host store: keep it (leak) instead of freeing it.
        if super::expert_prefetch::free_allowed(&super::expert_prefetch::drain_stats()) {
            // SAFETY: `host` is dropped exactly once, here, and never used afterwards.
            unsafe { std::mem::ManuallyDrop::drop(&mut self.host) };
        } else {
            eprintln!("[moe_tiers] prefetch drain timed out: pinned host store leaked");
        }
        if self.free_slab && !self.slab.is_null() {
            raw_free_tracked(self.slab, self.slab_bytes);
        }
    }
}

/// Adapter so `HostTier::begin_batch` does not wait a second time.
struct AlreadyWaited<'a>(&'a mut dyn TierIo);

impl TierIo for AlreadyWaited<'_> {
    fn h2d(&mut self, dev: *mut u8, host: *const u8, n: usize) -> anyhow::Result<()> {
        self.0.h2d(dev, host, n)
    }
    fn swap(&mut self, dev: *mut u8, host_out: *mut u8, host_in: *const u8, n: usize) -> anyhow::Result<()> {
        self.0.swap(dev, host_out, host_in, n)
    }
    fn wait_copies(&mut self) -> anyhow::Result<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Device-resident expert table (task 10-10-dgpu-smoe-perf, plan §3.4/§3.5, WP-Db).
// Reachable only through `HostSoaPool.table = Some(..)`, built by `HostSoaPool::init_table`
// on a tiered pool. `None` = the per-layer streaming path of 10-08, byte-identical.
// ---------------------------------------------------------------------------

/// Per-layer resolve data derived from the SSD store header: plane offsets inside the
/// combined `[gate|up|down]` record (== the legacy push arithmetic), plane count, down dtype.
#[derive(Clone, Copy)]
struct LayerPlanes {
    offs: [u64; 13],
    n_planes: usize,
    down_dtype: u32,
}

/// Inputs of `HostSoaPool::init_table` (decided by the caller, see weights.rs).
pub struct TableInitOpts {
    /// `LAIATH_MOE_SLOT_TABLE != 0`.
    pub env_enabled: bool,
    /// Every layer's loaded MoE weights are on the `ssd_multi` dtype path (gate/up dtype 12).
    pub weights_dtype_ok: bool,
    /// `none` | `resident` | `table` (logged); anything else -> `reason=mtp`.
    pub mtp_moe: &'static str,
    /// WP-M's `host_budget_ok` result (`reason=host_budget` when false).
    pub host_budget_ok: bool,
    pub coverage_full: bool,
    /// Host-tier slots to claim for the table (`TierBudget::host_slots_max`).
    pub host_slots: usize,
    /// Table maintenance interval in steps (caller: weights.rs).
    pub maint_every: usize,
}

/// Device pointer arrays (plane-major, `ptrs + p * n_total`) for one resolved call.
pub struct TableResolved {
    pub planes: [*const *const u8; 13],
    pub down_dtype: u32,
}

/// Shared SMOE alpha: table mode, the Qwen3.6 legacy literal call site and the Qwen4 arm.
pub(crate) const TABLE_SMOE_MAX_ALPHA: f32 = 0.35;

/// Device `(logits, idx, wgt)` row of the predictor ring handed to the dual router kernels (WP-F2h).
pub type PredRow = (*mut f32, *mut i32, *mut f32);

/// State of the device-resident expert table. Device buffers are `malloc_device`-only.
pub struct DeviceTable {
    n_layers: usize,
    n_experts: usize,
    n_vram: usize,
    /// `table[L*E]` u64: device-accessible base of every expert's record (VRAM slot or pinned host slot).
    table: *mut u64,
    /// `hits[L*E]` u32 monotonic (host diffs snapshots).
    hits: *mut u32,
    /// Resolve output `ptrs[13 * ptrs_cap]` u64; grow-only, regrown behind a device drain.
    ptrs: *mut u64,
    ptrs_cap: usize,
    slab: *mut u8,
    s: usize,
    /// Host-tier slots claimed for the table (pinned, 4096-aligned, `s` bytes each).
    host_ptrs: Vec<*mut u8>,
    layer_planes: Vec<LayerPlanes>,
    maint: TableMaint,
    maint_every: u64,
    vram_pins: PinSet,
    host_pins: PinSet,
    /// Host slots pinned per prefill ring (to hand to `TableMaint::on_unpin` on release).
    ring_host: [Vec<usize>; PIN_RINGS],
    last_layer: Option<usize>,
    copy: SyclTierIo,
    verify: bool,
    prev_hits: Vec<u32>,
    /// WP-S1q40 (diag only): private previous copy of `hits` for the per-round diff; empty until the baseline.
    round_prev: Vec<u32>,
    /// WP-S1q40 (diag only): per-layer (promo, demo) totals at the last `swaps_by_layer` window line.
    win_last_swaps: (Vec<u64>, Vec<u64>),
    vram_reads: u64,
    host_reads: u64,
    /// WP-S1q35a: host-tier reads per layer in the current scan window (len n_layers, allocated once; reset when
    /// the `host_reads_window` line prints).
    host_reads_layer: Vec<u64>,
    /// Maintenance step of the last `host_reads_window` line.
    win_last_step: u64,
    /// (promotions, demotions) counters at the last window line (WP-S1q35e).
    win_last_moves: (u64, u64),
    /// Table init time (`t_us` of the window line).
    t_init: std::time::Instant,
    shadow_checks: u64,
    shadow_mismatch: u64,
    maint_us: Vec<u32>,
    /// Host microseconds blocked inside one `table_maintain` on `device_sync` / `wait_tier` / blocking D2H (window of 1024).
    maint_block_us: Vec<u32>,
    last_logged_step: u64,
    /// Cumulative prefill heat already fed to `TableMaint::seed_heat` (the weights' heatmap is monotonic).
    seed_heat_seen: Vec<u64>,
    /// The single VRAM slab `[vram_lo, vram_hi)`: a table pointer inside is VRAM-resident, anything else is host.
    vram_lo: u64,
    vram_hi: u64,
    /// Device u32 counters `[subs[n_layers] | host_demand[n_layers]]` written by the smoe resolve.
    cnt: *mut u32,
    prev_cnt: Vec<u32>,
    subs_total: u64,
    host_demand_total: u64,
    /// WP-0 predictor (plan §3.2) and probe state (§4.1); `probe` is `Some` only under `LAIATH_MOE_PREFETCH_PROBE=1`.
    predictor: super::expert_prefetch::Predictor,
    probe: Option<super::expert_prefetch::ProbeAcc>,
    probe_last: Option<std::time::Instant>,
    /// Device `(pred_idx, pred_wgt)` of the last `table_prefetch_predict` launch (valid until the next regrow).
    pred_last: Option<(*const i32, *const f32)>,
    /// RT-89 route counters (WP-F2h): printed beside the table stats line.
    pred_stats: super::expert_prefetch::PredRouteStats,
    /// WP-H overlay (plan §3.4): `Some` iff prefetch is on and its allocations succeeded. Never mutates `table` (DA-1).
    overlay: Option<super::expert_prefetch::PrefetchOverlay>,
    /// Verify-mode counters (`LAIATH_MOE_TIERS_VERIFY`): patch-pointer readback `[checked, repointed, mismatch]`
    /// and READY-slot byte compare `[checked, mismatch]`.
    pf_patch_verify: [u64; 3],
    pf_slot_verify: [u64; 2],
    /// Device-side slot-vs-source hash compare (plan §13.1, `prefetch verify dev`): `[checked, mismatch]`.
    pf_dev_verify: [u64; 2],
    /// `LAIATH_MOE_PF_DIAG` / `LAIATH_MOE_PF_ABLATE` (plan §17.4 WP-P1; read once at init, no-ops when unset).
    pf_diag: bool,
    pf_ablate: super::expert_prefetch::PfAblate,
    /// DIAG only: staged tokens (layer-1 stage `n_tok` sum), requests folded, snapshot at the previous request end.
    pf_diag_tokens: u64,
    pf_diag_req: u64,
    pf_diag_prev: super::expert_prefetch::PfReqSnap,
    /// WP-S1q78: overlapped-maintenance pending state and counters (never set while the knob is off).
    mp: MaintPending,
    /// WP-S1q78: hits snapshot taken by `pre` for the next `post` (`None`: `post` reads the device itself).
    hits_snapshot: Option<Vec<u32>>,
    /// WP-S1q78: host microseconds `pre` took (added to the post time for `maint_us`).
    pre_us: u64,
    /// WP-S1q35f: `LAIATH_Q4E_SMOE=1` latched at table activation (the boot label and tests read it; the call
    /// sites read `expert_ssd_store::q4e_smoe_enabled()`).
    q4e_smoe: bool,
    /// Test-only hooks (V27, plan.md 35.11.5); none exist outside `cfg(test)`.
    #[cfg(test)]
    smoe_check: Option<SmoeCheck>,
    #[cfg(test)]
    freeze_residency: bool,
    #[cfg(test)]
    max_alpha_override: Option<f32>,
    /// WP-S1q35c (V26): per-pool prefetch off switch (makes `table_prefetch_live()` false) and the ring_t12
    /// accumulator `(k, count)` filled inside `table_prefetch_patch`.
    #[cfg(test)]
    pf_suspend: bool,
    #[cfg(test)]
    pf_ring_t12: Option<(usize, u64)>,
}

/// Test-only accumulator of [`DeviceTable::table_smoe_check_observe`] (plan.md 35.11.5).
#[cfg(test)]
#[derive(Debug, Default, Clone)]
pub struct SmoeCheck {
    /// Per layer: the router row stride the call site must pass (set by the test from `q4e_router_rows_for_test`).
    pub expect_rr: Vec<usize>,
    pub calls: u64,
    pub entries: u64,
    pub mism: u64,
    pub subs_t12: u64,
    pub stride_mism: u64,
}

/// Pure recompute of one resolve call (plan.md 35.11.5): `idx[m*k]` top-k, `p0[m*k]` resolved plane-0 pointers,
/// `row` the layer's table row, `logits` the router rows laid out at `expect_rr`. The expected substitute e* comes
/// from `table_substitute_ref(.., expect_rr)` (never the passed stride). Returns `(mism, subs_t12, stride_mism)`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn smoe_check_entries(
    idx: &[i32], p0: &[u64], row: &[u64], logits: &[f32], passed_stride: usize, expect_rr: usize, m: usize,
    ne: usize, k: usize, lo: u64, hi: u64, alpha: f32, off0: u64,
) -> (u64, u64, u64) {
    let r = super::expert_table::table_substitute_ref(logits, idx, ne, k, row, lo, hi, alpha, expect_rr);
    let (mut mism, mut subs_t12) = (0u64, 0u64);
    for (i, &x) in idx.iter().enumerate() {
        if x < 0 || x as usize >= ne {
            continue;
        }
        let e = match r.subst[i] {
            Some(c) => {
                if i >= k {
                    subs_t12 += 1;
                }
                c
            }
            None => x as usize,
        };
        if p0[i] != row[e].wrapping_add(off0) {
            mism += 1;
        }
    }
    let stride_mism = u64::from(m > 1 && passed_stride != expect_rr);
    (mism, subs_t12, stride_mism)
}

impl Drop for DeviceTable {
    fn drop(&mut self) {
        // In-flight kernels may still read the table / ptrs: drain before freeing. A pending stage reads the
        // table, the predictor buffers and the pinned host slots and writes the overlay (DA-3 site 4): drain
        // the side queue before the host-tier pinned store (owned by the tiers) is freed.
        // SAFETY: plain FFI sync.
        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        let drained = super::expert_prefetch::drain_timed() == 0;
        let _ = raw_copy_queue_wait_tiers();
        if !drained {
            return; // a timed-out drain: the worker may still read the table / ptrs (plan 13.3): never free
        }
        if !self.table.is_null() {
            raw_free_tracked(self.table as *mut u8, self.n_layers * self.n_experts * 8);
        }
        if !self.hits.is_null() {
            raw_free_tracked(self.hits as *mut u8, self.n_layers * self.n_experts * 4);
        }
        if !self.ptrs.is_null() {
            raw_free_tracked(self.ptrs as *mut u8, resolve_ptrs_bytes(self.ptrs_cap));
        }
        if !self.cnt.is_null() {
            raw_free_tracked(self.cnt as *mut u8, self.n_layers * 2 * 4);
        }
    }
}

fn table_loc_ptr(slab: *mut u8, s: usize, host_ptrs: &[*mut u8], loc: Loc) -> *mut u8 {
    match loc {
        // SAFETY: `d` is a slab slot index (< n_vram), the slab holds n_vram * s bytes.
        Loc::Vram(d) => unsafe { slab.add(d * s) },
        Loc::Host(h) => host_ptrs[h],
    }
}

impl DeviceTable {
    /// One key's current table mapping as a device-accessible address (tests).
    #[cfg(test)]
    fn source_ptr(&self, key: usize) -> *mut u8 {
        table_loc_ptr(self.slab, self.s, &self.host_ptrs, self.maint.source_of(key))
    }

    /// `accounting_ok`: every key maps to a distinct in-range slot (VRAM slots among keys in a
    /// VRAM state, host slots among all host-side slots incl. demotion targets).
    fn accounting_ok(&self) -> bool {
        let mut v = HashSet::new();
        let mut h = HashSet::new();
        let (nv, nh) = (self.n_vram, self.host_ptrs.len());
        for k in 0..self.maint.n_keys() {
            let ok = match self.maint.key_state(k) {
                KeyState::Vram(d) => d < nv && v.insert(d),
                KeyState::Host(x) => x < nh && h.insert(x),
                KeyState::Demoting { slot, host_out } => d_ok(slot, nv, &mut v) && d_ok(host_out, nh, &mut h),
                KeyState::Promoting { host, slot } => d_ok(slot, nv, &mut v) && d_ok(host, nh, &mut h),
            };
            if !ok {
                return false;
            }
        }
        true
    }

    /// `[moe_tiers] table stats ...` (plan §3.7).
    fn stats_line(&self) -> String {
        let c: TableCounters = self.maint.counters();
        // DA-5: folded request-end totals (stale between folds by design: only a drained fold reads `pf`).
        let pf = self.overlay.as_ref().map_or([0u64; 4], |o| o.totals());
        let med = {
            let mut v = self.maint_us.clone();
            v.sort_unstable();
            v.get(v.len() / 2).copied().unwrap_or(0)
        };
        let med_block = {
            let mut v = self.maint_block_us.clone();
            v.sort_unstable();
            v.get(v.len() / 2).copied().unwrap_or(0)
        };
        let mut line = format!(
            "[moe_tiers] table stats steps={} promotions={} demotions={} deferred_pinned={} maint_errors={} \
             vram_reads={} host_reads={} smoe_subs={} host_demand={} verify_mismatch={} shadow_checks={} shadow_mismatch={} maint_us_med={} maint_block_us={} accounting_ok={} \
             pf_issued={} pf_useful={} pf_late={} pf_wasted={} pf_bytes={} pf_skipped={}{} demote_d2h={} demote_blocking={}{}",
            c.steps, c.promotions, c.demotions, c.deferred_pinned, c.maint_errors, self.vram_reads, self.host_reads,
            self.subs_total, self.host_demand_total, c.verify_mismatch, self.shadow_checks, self.shadow_mismatch, med, med_block, self.accounting_ok() as u8,
            pf[0], pf[1], pf[2], pf[3], pf[0] * self.s as u64,
            self.overlay.as_ref().map_or(0, |o| o.skipped()), super::expert_prefetch::drain_stats().fields(),
            self.copy.demote_d2h, self.copy.demote_blocking,
            // WP-S1q44 (diag only): median host us per maintenance phase; `sel` = victim selection inside A.
            if laiath_diag::ENABLED {
                let p = self.maint.phase_us_med();
                use std::sync::atomic::Ordering::Relaxed;
                format!(
                    " maint_phase_us a={} b={} c={} sel={}{}", p[0], p[1], p[2], p[3],
                    barrier_stats_suffix(BARRIER_NS_SUM.load(Relaxed), BARRIER_WAITS_SUM.load(Relaxed))
                )
            } else {
                String::new()
            },
        );
        // WP-S1q78 (knob on only): positive-control counters at the very end of the line.
        if maint_overlap_on() {
            line.push_str(&self.mp.fields());
        }
        // WP-S1q82: scan stop reasons, promotion balance, demotion split, byte estimates; always the last suffix.
        line.push_str(&tier_counter_fields(&c, self.maint.inflight(), self.s as u64, self.host_reads, pf[0]));
        line
    }
}

/// WP-S1q82 stats suffix (leading space). `pcie_est_kb_step` is an upper-bound estimate: one full slot read per
/// host lookup plus every promotion, demotion and prefetch issue, per maintenance step.
fn tier_counter_fields(c: &TableCounters, inflight: u64, slot_bytes: u64, host_reads: u64, pf_issued: u64) -> String {
    format!(
        " scans={} scan_idle={} stop_free_host={} stop_pm={} stop_score={} stop_no_victim={} scan_full={} \
         promo_started={} promo_free_slot={} seed_started={} promo_aborted={} b_orphan={} promo_inflight={} \
         demo_scan={} demo_seed={} promo_bytes={} demo_bytes={} pcie_est_kb_step={}",
        c.scans, c.scan_idle, c.stop_free_host, c.stop_pm, c.stop_score, c.stop_no_victim, c.scan_full,
        c.promo_started, c.promo_free_slot, c.seed_started, c.promo_aborted, c.b_orphan, inflight,
        c.demo_scan, c.demo_seed, c.promotions * slot_bytes, c.demotions * slot_bytes,
        (host_reads + c.promotions + c.demotions + pf_issued) * slot_bytes / 1024 / c.steps.max(1),
    )
}

impl DeviceTable {
    /// Request-end fold (plan §3.8): drain the side queue, fold the device `pf[4]` into the totals + the process
    /// metrics, and (verify mode) compare every READY slot of any generation (`pf_verify_candidates`, plan §10.2) with its key's bytes.
    fn prefetch_fold(&mut self, files: &HashMap<usize, (File, CombinedHeader)>) {
        let Some(ov) = self.overlay.as_mut() else { return };
        match ov.fold_counters() {
            Some(d) => {
                expert_ssd_store::add_table_prefetch_counts(d, d[0] * self.s as u64);
                expert_ssd_store::set_table_prefetch_skipped(ov.skipped());
                // DIAG (DA-25): fold thread, after the drain inside `fold_counters`; read-only worker counters.
                if self.pf_diag {
                    let w = laiath_kernels::gpu::prefetch_test::stats();
                    let cur = super::expert_prefetch::PfReqSnap {
                        tokens: self.pf_diag_tokens,
                        forwards: ov.forwards(),
                        queued: w.queued,
                        shed: w.shed,
                        done: w.done,
                        copies: w.copies,
                        pf: ov.totals(),
                    };
                    self.pf_diag_req += 1;
                    if let Some(l) = super::expert_prefetch::pf_req_line(true, self.pf_diag_req, &cur.since(&self.pf_diag_prev)) {
                        eprintln!("{l}");
                    }
                    self.pf_diag_prev = cur;
                }
            }
            None => {
                eprintln!("[moe_tiers] prefetch fold: overlay readback failed");
                return;
            }
        }
        if !self.verify {
            return;
        }
        let Some(st) = ov.read_state() else { return };
        let ne = self.n_experts;
        for (j, key) in super::expert_prefetch::pf_verify_candidates(&st.tags) {
            let Some((_, hdr)) = files.get(&(key / ne)) else { continue };
            let n = hdr.padded_block_len as usize;
            let (Some(slot), true) = (ov.read_slot(j), key < self.maint.n_keys()) else { continue };
            let mut want = vec![0u8; n];
            let ok = match self.maint.source_of(key) {
                Loc::Vram(d) => {
                    // SAFETY: slab slot `d` holds `s >= n` bytes.
                    laiath_kernels::gpu::raw_memcpy_d2h(want.as_mut_ptr(), unsafe { self.slab.add(d * self.s) } as *const u8, n) == 0
                }
                Loc::Host(h) => {
                    // SAFETY: pinned host slot of `s >= n` bytes, CPU-readable.
                    unsafe { std::ptr::copy_nonoverlapping(self.host_ptrs[h] as *const u8, want.as_mut_ptr(), n) };
                    true
                }
            };
            if !ok {
                continue;
            }
            self.pf_slot_verify[0] += 1;
            if slot[..n] != want[..] {
                self.pf_slot_verify[1] += 1;
            }
        }
    }

    /// DA-4 patch-pointer readback after `patch` of `layer`: every pointer inside the ring must be the READY slot of
    /// (generation, key_base + topk_idx[i], parity layer % 2) with all planes at `slot + offs[p]`.
    fn patch_verify(&mut self, layer: usize, n_total: usize, topk_idx: *const i32, offs: &[u64]) {
        let Some(ov) = self.overlay.as_ref() else { return };
        let Some(st) = ov.read_state() else { return }; // drains the side queue and syncs the main queue
        let np = offs.len();
        let mut ptrs = vec![0u64; np * n_total];
        let mut idx = vec![0i32; n_total];
        if laiath_kernels::gpu::raw_memcpy_d2h(ptrs.as_mut_ptr() as *mut u8, self.ptrs as *const u8, np * n_total * 8) != 0
            || laiath_kernels::gpu::raw_memcpy_d2h(idx.as_mut_ptr() as *mut u8, topk_idx as *const u8, n_total * 4) != 0
        {
            return;
        }
        let (p, sb) = (ov.p(), ov.slot_bytes() as u64);
        let (base, end) = (ov.slots_ptr() as u64, ov.slots_ptr() as u64 + 2 * p as u64 * sb);
        let key_base = (layer * self.n_experts) as u32;
        let (mut checked, mut repointed, mut mismatch) = (0u64, 0u64, 0u64);
        let mut pairs: Vec<(u64, u64)> = Vec::new(); // (slot pointer, source pointer) per repointed entry
        for i in 0..n_total {
            checked += 1;
            let p0 = ptrs[i];
            if p0 < base || p0 >= end {
                continue;
            }
            repointed += 1;
            let j = ((p0 - base) / sb) as usize;
            let want_tag = super::expert_prefetch::tag_encode(ov.generation(), key_base.wrapping_add(idx[i] as u32), true);
            let planes_ok = (0..np).all(|pl| ptrs[pl * n_total + i] == base + j as u64 * sb + offs[pl]);
            if st.tags[j] != want_tag || j / p != layer % 2 || idx[i] < 0 || !planes_ok {
                mismatch += 1;
            } else {
                let key = (key_base as usize).wrapping_add(idx[i] as usize);
                if key < self.maint.n_keys() {
                    let src = table_loc_ptr(self.slab, self.s, &self.host_ptrs, self.maint.source_of(key));
                    pairs.push((base + j as u64 * sb, src as u64));
                }
            }
        }
        self.pf_patch_verify[0] += checked;
        self.pf_patch_verify[1] += repointed;
        self.pf_patch_verify[2] += mismatch;
        if let Some((c, m)) = self.dev_hash_compare(&pairs, sb as usize) {
            self.pf_dev_verify[0] += c;
            self.pf_dev_verify[1] += m;
        }
    }

    /// Plan §13.1 verify-dev: hash each repointed slot and its source key's bytes with the same device kernel on the
    /// MAIN queue (`ptrs` in host USM, `out` in DEVICE USM) and compare. `(checked, mismatch)`; `None` = FFI error.
    fn dev_hash_compare(&self, pairs: &[(u64, u64)], bytes: usize) -> Option<(u64, u64)> {
        use laiath_kernels::gpu::{raw_free_tracked, raw_malloc_device_only, raw_memcpy_d2h, raw_moe_prefetch_hash_slots, HostBuffer};
        let n = pairs.len();
        if n == 0 || bytes == 0 || bytes % 8 != 0 {
            return Some((0, 0));
        }
        let ptrs = HostBuffer::new(2 * n * 8).ok()?;
        for (k, &(a, b)) in pairs.iter().enumerate() {
            // SAFETY: `ptrs` owns 2n u64 of host USM.
            unsafe {
                *(ptrs.as_mut_ptr() as *mut u64).add(k) = a;
                *(ptrs.as_mut_ptr() as *mut u64).add(n + k) = b;
            }
        }
        let out = raw_malloc_device_only(2 * n * 8);
        if out.is_null() {
            return None;
        }
        let mut h = vec![0u64; 2 * n];
        // SAFETY: plain FFI sync (the hash kernel runs on the main queue).
        let ok = raw_moe_prefetch_hash_slots(ptrs.as_ptr() as *const u64, 2 * n, bytes, out as *mut u64) == 0
            && unsafe { laiath_kernels::gpu::laiath_gpu_sync() } == 0
            && raw_memcpy_d2h(h.as_mut_ptr() as *mut u8, out as *const u8, 2 * n * 8) == 0;
        raw_free_tracked(out, 2 * n * 8);
        ok.then(|| (n as u64, (0..n).filter(|&k| h[k] == 0 || h[k] != h[n + k]).count() as u64))
    }
}

fn d_ok(slot: usize, n: usize, seen: &mut HashSet<usize>) -> bool {
    slot < n && seen.insert(slot)
}

/// Wrapping hit-counter delta per key, split into VRAM / host reads and, for host keys, per layer
/// (`host_layer[k / n_experts]`, skipped when the slice is too short). Updates `prev` to `cur`.
fn account_hits(
    prev: &mut [u32], cur: &[u32], is_vram: &[bool], n_experts: usize, vram: &mut u64, host: &mut u64,
    host_layer: &mut [u64],
) {
    for k in 0..cur.len() {
        let d = cur[k].wrapping_sub(prev[k]) as u64;
        if d > 0 {
            if is_vram.get(k).copied().unwrap_or(false) {
                *vram += d;
            } else {
                *host += d;
                if let Some(l) = host_layer.get_mut(k / n_experts.max(1)) {
                    *l += d;
                }
            }
        }
        prev[k] = cur[k];
    }
}

/// WP-S1q42 (diag only): `table_maintain` timing is armed (set once per request by the MTP loop).
static TIER_TIMING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// WP-S1q42 (diag only): nanoseconds spent in `table_maintain` since the last `take_tier_ms`.
static TIER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// WP-S1q42 (diag only): start timing `table_maintain` (no effect without the `diagnostics` feature).
pub(crate) fn arm_tier_timing() {
    TIER_TIMING.store(laiath_diag::ENABLED, std::sync::atomic::Ordering::Relaxed);
}

/// WP-S1q42 (diag only): milliseconds in `table_maintain` since the previous call; resets the counter.
pub(crate) fn take_tier_ms() -> f64 {
    TIER_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6
}

/// WP-S1q78 (diag only): nanoseconds spent in the overlapped maintenance `post` since the last `take_tier_post_ms`.
static TIER_POST_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// WP-S1q78 (diag only): milliseconds in `table_maintain_post` since the previous call; resets the counter.
pub(crate) fn take_tier_post_ms() -> f64 {
    TIER_POST_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6
}

/// WP-S1q78: `LAIATH_Q4E_MAINT_OVERLAP` (read once; default on; `0` = off): the qwen4exp MTP verify runs
/// the table maintenance as `pre` (verify drained point) + `post` (after the next draft chain is submitted).
pub(crate) fn maint_overlap_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LAIATH_Q4E_MAINT_OVERLAP").ok().as_deref() != Some("0"))
}

/// WP-S1q91 (plan 45): reason the overlapped maintenance runs the serial step instead, or None.
fn maint_overlap_fallback(cpu: bool, smoe: bool, prefetch: bool) -> Option<&'static str> {
    if cpu {
        Some("cpu_experts")
    } else if smoe {
        Some("q4e_smoe")
    } else if prefetch {
        Some("table_prefetch")
    } else {
        None
    }
}

/// How a pending `post` was consumed (WP-S1q78 contract 7b counters).
#[derive(Clone, Copy, PartialEq, Debug)]
enum PostKind {
    /// `post(drained = true)` after the draft chain was submitted.
    Drained,
    /// Serial flush (`drained = false`) found outside `do_drafts`.
    Flush,
    /// `post(drained = false)` on the draft error path.
    Err,
}

/// WP-S1q78: pending-post state of the overlapped maintenance. Every `pre` is consumed exactly once, so after the
/// pending post of a run is consumed `posts + flushes + errs == pres`.
#[derive(Default, Debug)]
struct MaintPending {
    pending: bool,
    pres: u64,
    posts: u64,
    flushes: u64,
    errs: u64,
}

impl MaintPending {
    /// A `pre` ran: its `post` is now owed.
    fn pre(&mut self) {
        self.pending = true;
        self.pres += 1;
    }

    /// Consume the owed post: false (and nothing counted) when none is pending.
    fn consume(&mut self, kind: PostKind) -> bool {
        if !self.pending {
            return false;
        }
        self.pending = false;
        match kind {
            PostKind::Drained => self.posts += 1,
            PostKind::Flush => self.flushes += 1,
            PostKind::Err => self.errs += 1,
        }
        true
    }

    fn fields(&self) -> String {
        format!(
            " maint_pres={} maint_posts={} maint_post_flush={} maint_post_err={}",
            self.pres, self.posts, self.flushes, self.errs
        )
    }
}

/// WP-S1q45 (diag only): host ns inside `tier_copies_barrier` and the calls that found tier copies pending, per
/// round (taken by the round line) and cumulative (stats line). Nested in `ms_verify`, not additive.
static BARRIER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BARRIER_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BARRIER_NS_SUM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BARRIER_WAITS_SUM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// WP-S1q45 (diag only): the barrier stamp is on (same gate as the `table_maintain` timing).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn barrier_timing_on() -> bool {
    laiath_diag::ENABLED && TIER_TIMING.load(std::sync::atomic::Ordering::Relaxed)
}

/// WP-S1q45 (diag only): add one barrier call (`ns` host time, `pending` = tier copies were pending at the call).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn record_barrier(ns: u64, pending: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    BARRIER_NS.fetch_add(ns, Relaxed);
    BARRIER_NS_SUM.fetch_add(ns, Relaxed);
    if pending {
        BARRIER_WAITS.fetch_add(1, Relaxed);
        BARRIER_WAITS_SUM.fetch_add(1, Relaxed);
    }
}

/// WP-S1q45 (diag only): `(ms, waits)` of the barrier since the previous call; resets the per-round counters.
pub(crate) fn take_barrier() -> (f64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (BARRIER_NS.swap(0, Relaxed) as f64 / 1e6, BARRIER_WAITS.swap(0, Relaxed))
}

/// WP-S1q45 (diag only): ` barrier_us_sum=<n> barrier_waits=<n>` (cumulative; appended to the stats line).
pub(crate) fn barrier_stats_suffix(ns_sum: u64, waits: u64) -> String {
    format!(" barrier_us_sum={} barrier_waits={}", ns_sum / 1000, waits)
}

/// Per-layer split of one MTP round's table reads (WP-S1q40, diag only): entries, VRAM-hit entries, host-miss
/// entries and distinct missed experts.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RoundHits {
    pub ent: Vec<u32>,
    pub hit: Vec<u32>,
    pub miss: Vec<u32>,
    pub dmiss: Vec<u32>,
    /// WP-S1q46: distinct experts touched (nonzero delta, resident or not) per layer.
    pub uniq: Vec<u32>,
}

/// Wrapping hit-counter delta `cur - prev` per key, classified by `is_vram(key)` and grouped by layer
/// (`key / n_experts`); updates `prev` to `cur`. Pure host function.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn classify_round_hits(
    prev: &mut [u32], cur: &[u32], n_layers: usize, n_experts: usize, is_vram: impl Fn(usize) -> bool,
) -> RoundHits {
    let mut r = RoundHits {
        ent: vec![0; n_layers],
        hit: vec![0; n_layers],
        miss: vec![0; n_layers],
        dmiss: vec![0; n_layers],
        uniq: vec![0; n_layers],
    };
    for k in 0..cur.len().min(prev.len()) {
        let d = cur[k].wrapping_sub(prev[k]);
        prev[k] = cur[k];
        if d == 0 {
            continue;
        }
        let l = k / n_experts.max(1);
        if l >= n_layers {
            continue;
        }
        r.ent[l] += d;
        r.uniq[l] += 1;
        if is_vram(k) {
            r.hit[l] += d;
        } else {
            r.miss[l] += d;
            r.dmiss[l] += 1;
        }
    }
    r
}

/// `[q4e_round] r=<n> T=<t> acc=<a> commit=<c> ent=[..] hit=[..] miss=[..] dmiss=[..] uniq=[..]` (WP-S1q40, uniq WP-S1q46).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn round_hits_line(round: usize, t: usize, acc: usize, commit: usize, h: &RoundHits) -> String {
    let arr = |v: &[u32]| format!("[{}]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    format!(
        "[q4e_round] r={round} T={t} acc={acc} commit={commit} ent={} hit={} miss={} dmiss={} uniq={}",
        arr(&h.ent), arr(&h.hit), arr(&h.miss), arr(&h.dmiss), arr(&h.uniq)
    )
}

/// `[moe_tiers] swaps_by_layer <label> promo=[..] demo=[..]` from per-layer deltas (WP-S1q40, diag only).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
fn swaps_by_layer_line(label: &str, last: &mut (Vec<u64>, Vec<u64>), cur: (&[u64], &[u64])) -> String {
    let delta = |l: &mut Vec<u64>, c: &[u64]| -> String {
        l.resize(c.len(), 0);
        let s: Vec<String> = c.iter().zip(l.iter_mut()).map(|(n, p)| {
            let d = n.wrapping_sub(*p);
            *p = *n;
            d.to_string()
        }).collect();
        s.join(",")
    };
    let p = delta(&mut last.0, cur.0);
    let d = delta(&mut last.1, cur.1);
    format!("[moe_tiers] swaps_by_layer {label} promo=[{p}] demo=[{d}]")
}

/// `[moe_tiers] host_reads_window ...` line (WP-S1q35a, DA-106); zeroes the window.
/// `moves` = (promotions, demotions) since the previous window line (WP-S1q35e).
fn host_reads_window_line(
    step: u64,
    t_us: u64,
    trace_ns: u64,
    window_steps: u64,
    moves: (u64, u64),
    window: &mut [u64],
) -> String {
    let sum: u64 = window.iter().sum();
    let by_layer: Vec<String> = window.iter().map(|v| v.to_string()).collect();
    window.iter_mut().for_each(|v| *v = 0);
    format!(
        "[moe_tiers] host_reads_window step={step} t_us={t_us} trace_ns={trace_ns} window_steps={window_steps} \
         promo={} demo={} host={sum} by_layer={}",
        moves.0,
        moves.1,
        by_layer.join(",")
    )
}

/// (promotions, demotions) deltas since `last`; updates `last` to the current counters (WP-S1q35e).
fn window_moves(last: &mut (u64, u64), promotions: u64, demotions: u64) -> (u64, u64) {
    let d = (promotions.wrapping_sub(last.0), demotions.wrapping_sub(last.1));
    *last = (promotions, demotions);
    d
}

/// Real `TableIo`: tier H2D on the tagged copy list (shared `SyclTierIo` so the slow-copy test knob
/// applies), blocking D2H after a device sync (no tagged D2H FFI exists), ordered `table_apply`.
struct SyclTableIo<'a> {
    table: *mut u64,
    hits: *mut u32,
    slab: *mut u8,
    s: usize,
    host_ptrs: &'a [*mut u8],
    n_experts: usize,
    copy: &'a mut SyclTierIo,
    verify: bool,
    files: &'a mut HashMap<usize, (File, CombinedHeader)>,
    /// qwen4exp `ColdSource::Shard` (`files` empty): `verify` reads the reference bytes from here.
    shard: Option<&'a ShardSource>,
    prev_hits: &'a mut Vec<u32>,
    /// Per-key "was VRAM-resident before this step" (empty when no scan is due).
    is_vram: Vec<bool>,
    vram_reads: u64,
    host_reads: u64,
    /// Per-layer split of `host_reads` (WP-S1q35a), borrowed from `DeviceTable::host_reads_layer`; may be empty.
    host_layer: &'a mut [u64],
    /// Tagged tier H2Ds submitted through this io (drain decision, CPU-expert plan §3.5).
    h2d_submitted: u64,
    /// Host microseconds spent blocked in `device_sync`, `wait_tier` and the blocking D2Hs (`maint_block_us`).
    blocked_us: u64,
    /// WP-S1q78: hits copied by `pre` at the verify drained point; `read_hits` copies it instead of a D2H.
    hits_snapshot: Option<Vec<u32>>,
    /// WP-S1q78: the in-order queue was already drained by the verify argmax readback: `device_sync` skips only
    /// `laiath_gpu_sync` (the prefetch drain and the `blocked_us` stamp stay).
    drained: bool,
}

impl TableIo for SyclTableIo<'_> {
    fn d2h_tier(&mut self, slot: usize, host: usize) -> anyhow::Result<()> {
        let src = table_loc_ptr(self.slab, self.s, self.host_ptrs, Loc::Vram(slot));
        // WP18b / DA-41: tier-tagged d2h on the tier copy queue (KR18: null `host_in` = d2h only), no host wait.
        // Retire rule: the demoted host slot is not read before phase B, whose `wait_tier` waits for every
        // tier-tagged event (this d2h included); the `Demoting` state keeps the slot off the free list until then,
        // and any h2d into the VRAM source slot is issued after that wait.
        let rc = laiath_kernels::gpu::raw_copy_swap(src as *mut u8, self.host_ptrs[host], std::ptr::null(), self.s);
        if rc == 0 {
            self.copy.demote_d2h += 1;
            return Ok(());
        }
        // Fallback: the blocking d2h (today's behaviour).
        let t = std::time::Instant::now();
        let rc = laiath_kernels::gpu::raw_memcpy_d2h(self.host_ptrs[host], src, self.s);
        self.blocked_us += t.elapsed().as_micros() as u64;
        self.copy.demote_blocking += 1;
        anyhow::ensure!(rc == 0, "table d2h failed (rc={rc})");
        Ok(())
    }
    fn h2d_tier(&mut self, host: usize, slot: usize) -> anyhow::Result<()> {
        let dst = table_loc_ptr(self.slab, self.s, self.host_ptrs, Loc::Vram(slot));
        self.h2d_submitted += 1;
        self.copy.h2d(dst, self.host_ptrs[host], self.s)
    }
    fn wait_tier(&mut self) -> anyhow::Result<()> {
        let t = std::time::Instant::now();
        let r = self.copy.wait_copies();
        self.blocked_us += t.elapsed().as_micros() as u64;
        r
    }
    fn device_sync(&mut self) {
        // DA-3 site 2: host-slot reuse (`release_host` / `d2h_tier` into a freed host slot) and table applies follow
        // this sync; a pending prefetch stage may still read the old host slot / table: drain the side queue too.
        let t = std::time::Instant::now();
        if !self.drained {
            // SAFETY: plain FFI sync.
            unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        }
        let _ = super::expert_prefetch::drain_timed();
        self.blocked_us += t.elapsed().as_micros() as u64;
    }
    fn apply(&mut self, updates: &[(usize, Loc)]) -> anyhow::Result<()> {
        for chunk in updates.chunks(512) {
            let idx: Vec<i32> = chunk.iter().map(|&(k, _)| k as i32).collect();
            let val: Vec<u64> = chunk
                .iter()
                .map(|&(_, l)| table_loc_ptr(self.slab, self.s, self.host_ptrs, l) as u64)
                .collect();
            let rc = laiath_kernels::gpu::raw_moe_table_apply(self.table, &idx, &val);
            anyhow::ensure!(rc == 0, "table apply failed (rc={rc})");
        }
        Ok(())
    }
    fn read_hits(&mut self, out: &mut [u32]) -> anyhow::Result<()> {
        if let Some(s) = self.hits_snapshot.take().filter(|s| s.len() == out.len()) {
            out.copy_from_slice(&s);
        } else {
            let rc =
                laiath_kernels::gpu::raw_memcpy_d2h(out.as_mut_ptr() as *mut u8, self.hits as *const u8, out.len() * 4);
            anyhow::ensure!(rc == 0, "table hits d2h failed (rc={rc})");
        }
        account_hits(
            self.prev_hits, out, &self.is_vram, self.n_experts, &mut self.vram_reads, &mut self.host_reads,
            self.host_layer,
        );
        Ok(())
    }
    fn verify(&mut self, key: usize, slot: usize) -> anyhow::Result<bool> {
        if !self.verify {
            return Ok(true);
        }
        let (layer, e) = (key / self.n_experts, key % self.n_experts);
        let mut scratch = vec![0u8; self.s + 4096];
        let off = (4096 - scratch.as_ptr() as usize % 4096) % 4096;
        let n = if let Some(src) = self.shard {
            src.read_expert(layer, e, &mut scratch[off..off + self.s])?
        } else {
            let (f, hdr) = self.files.get_mut(&layer).ok_or_else(|| anyhow::anyhow!("verify: layer {layer} not open"))?;
            let hdr = *hdr;
            let n = hdr.padded_block_len as usize;
            expert_ssd_store::read_expert_combined_into(f, &hdr, e, 0..n, &mut scratch[off..off + self.s])?;
            n
        };
        let want = hash_bytes(scratch[off..].as_ptr(), n);
        let mut buf = vec![0u8; n];
        let src = table_loc_ptr(self.slab, self.s, self.host_ptrs, Loc::Vram(slot));
        let rc = laiath_kernels::gpu::raw_memcpy_d2h(buf.as_mut_ptr(), src, n);
        anyhow::ensure!(rc == 0, "table verify d2h failed (rc={rc})");
        Ok(hash_bytes(buf.as_ptr(), n) == want)
    }
}

/// Expert read half of the init fill. `shard = Some` (qwen4exp `ColdSource::Shard`, `files` empty) reads
/// through `ShardSource::read_expert`; else from the SSD store files. Returns the bytes read.
#[allow(clippy::too_many_arguments)]
fn fill_experts(
    files: &mut HashMap<usize, (File, CombinedHeader)>,
    shard: Option<&ShardSource>,
    placement: &[Loc],
    n_layers: usize,
    n_experts: usize,
    s: usize,
    slab: *mut u8,
    host_ptrs: &[*mut u8],
) -> anyhow::Result<u64> {
    let mut scratch = vec![0u8; s + 4096];
    let off = (4096 - scratch.as_ptr() as usize % 4096) % 4096;
    let mut ssd_bytes = 0u64;
    for layer in 0..n_layers {
        let (mut f, hdr, n) = match shard {
            Some(src) => {
                let lay = src
                    .layout(layer)
                    .ok_or_else(|| anyhow::anyhow!("table fill: layer {layer} has no routed experts"))?;
                (None, None, lay.block_len())
            }
            None => {
                let (f, hdr) =
                    files.get_mut(&layer).ok_or_else(|| anyhow::anyhow!("table fill: layer {layer} not open"))?;
                let hdr = *hdr;
                (Some(f), Some(hdr), hdr.padded_block_len as usize)
            }
        };
        for e in 0..n_experts {
            let mut read = |dst: &mut [u8]| -> anyhow::Result<()> {
                match (shard, f.as_deref_mut(), hdr.as_ref()) {
                    (Some(src), _, _) => src.read_expert(layer, e, dst).map(|_| ()),
                    (None, Some(f), Some(hdr)) => expert_ssd_store::read_expert_combined_into(f, hdr, e, 0..n, dst),
                    _ => unreachable!(),
                }
            };
            match placement[layer * n_experts + e] {
                Loc::Host(h) => {
                    // SAFETY: a claimed host-tier slot: `s` bytes, 4096-aligned, exclusively ours.
                    let dst = unsafe { std::slice::from_raw_parts_mut(host_ptrs[h], s) };
                    read(dst)?;
                }
                Loc::Vram(d) => {
                    read(&mut scratch[off..off + s])?;
                    let dst = table_loc_ptr(slab, s, host_ptrs, Loc::Vram(d));
                    let rc = laiath_kernels::gpu::raw_memcpy_h2d(dst, scratch[off..].as_ptr(), n);
                    anyhow::ensure!(rc == 0, "table fill h2d failed (rc={rc}) layer={layer} expert={e}");
                }
            }
            ssd_bytes += n as u64;
        }
    }
    Ok(ssd_bytes)
}

/// Init fill (plan §3.4): read every expert from the SSD store into its initial location
/// (`Loc::Host` -> straight into the pinned host slot, `Loc::Vram` -> bounce scratch -> sync H2D),
/// then write the device table and zero the hit counters. Returns the SSD bytes read.
#[allow(clippy::too_many_arguments)]
fn fill_table(
    files: &mut HashMap<usize, (File, CombinedHeader)>,
    shard: Option<&ShardSource>,
    placement: &[Loc],
    n_layers: usize,
    n_experts: usize,
    s: usize,
    slab: *mut u8,
    host_ptrs: &[*mut u8],
    table: *mut u64,
    hits: *mut u32,
) -> anyhow::Result<u64> {
    let ssd_bytes = fill_experts(files, shard, placement, n_layers, n_experts, s, slab, host_ptrs)?;
    let vals: Vec<u64> = placement.iter().map(|&l| table_loc_ptr(slab, s, host_ptrs, l) as u64).collect();
    let rc = laiath_kernels::gpu::raw_memcpy_h2d(table as *mut u8, vals.as_ptr() as *const u8, vals.len() * 8);
    anyhow::ensure!(rc == 0, "table fill: table upload failed (rc={rc})");
    let zeros = vec![0u32; vals.len()];
    let rc = laiath_kernels::gpu::raw_memcpy_h2d(hits as *mut u8, zeros.as_ptr() as *const u8, zeros.len() * 4);
    anyhow::ensure!(rc == 0, "table fill: hits zero failed (rc={rc})");
    Ok(ssd_bytes)
}

/// Scan every layer's combined-file header: per-layer open handles + the global max
/// `padded_block_len` (= slot size `S`).
fn scan_store_headers(
    store_dir: &std::path::Path, n_layers: usize,
) -> (HashMap<usize, (File, CombinedHeader)>, usize) {
    let mut open_files = HashMap::new();
    let mut max_block_len = 0usize;
    for layer in 0..n_layers {
        if let Ok((f, hdr)) = expert_ssd_store::open_combined(store_dir, layer) {
            max_block_len = max_block_len.max(hdr.padded_block_len as usize);
            open_files.insert(layer, (f, hdr));
        }
    }
    (open_files, max_block_len)
}

/// Slot size `S` of an on-disk store (max `padded_block_len` over all layers); used to
/// size the VRAM slab before `HostSoaPool::new_tiered`.
pub fn store_slot_bytes(store_dir: &std::path::Path, n_layers: usize) -> usize {
    scan_store_headers(store_dir, n_layers).1
}

/// Expert-level/call-level hit-miss counters (§`LAIATH_SSD_POOL_STATS`).
///
/// Expert-level: one increment per `get_or_fetch_all` call (denominator =
/// total expert fetch attempts across all layers/tokens, i.e. roughly
/// `decode_tokens * n_moe_layers * top_k`). Call-level: one increment per
/// `begin_batch` cycle — a "call" is one layer's top-k expert selection for
/// one decode token; a call counts as a miss if ANY of its expert fetches
/// missed (denominator = `decode_tokens * n_moe_layers`).
struct PoolStats {
    expert_attempts: u64,
    expert_misses: u64,
    /// Weighted expert-level miss accounting: a full miss adds 1.0, a
    /// partial hit against a `Candidate` slot (missing only the down plane)
    /// adds `missing_bytes / padded_block_len` instead of a flat 1.0. Kept
    /// alongside (not replacing) `expert_misses`, which stays a binary
    /// per-plan "call miss continues to count as a miss" counter.
    weighted_misses: f64,
    call_attempts: u64,
    call_misses: u64,
    /// Whether the in-flight call (since the last `begin_batch`) has had at
    /// least one fetch yet — lets `begin_batch` know whether to finalize it.
    cur_call_active: bool,
    cur_call_miss: bool,
    /// Number of times `acquire_slot_for_write`'s synchronous fallback evict
    /// (free_list AND never-used slots both exhausted) has fired. Each
    /// trigger evicts `ssd_pool_evict_batch()` slots off ONE scoring
    /// snapshot to serve the single miss that triggered it — a high count
    /// here means the pool is chronically running dry, not a one-off.
    fallback_evict_triggers: u64,
    /// Number of times the dedicated evict-thread's `try_evict` request
    /// actually ran `refill_free_reserve()` (not dropped by backpressure).
    evict_thread_invoked: u64,
    /// Number of times `try_evict` was dropped because the previous evict
    /// request hadn't finished yet (backpressure skip).
    evict_thread_skipped: u64,
    log_every: u64,
    // ── SMOE miss-detail accumulator ──────────────────────────────
    cur_topk_indices: Vec<usize>,
    cur_topk_weights: Vec<f32>,
    cur_top64_indices: Vec<usize>,
    cur_top64_weights: Vec<f32>,
    cur_topk_tokens: usize,
    miss_total: u64,
    miss_sum_score: f64,
    miss_sum_rank: f64,
    miss_sum_norm_score: f64,
    miss_sum_num_tokens: f64,
    miss_rank_hist: [u64; 8],
    // ── SMOE substitute scan (top-9..64) ─────────────────────────
    sub_scan_total: u64,
    sub_scan_with_sub: u64,
    sub_rank_hist: [u64; 4],
    /// L_miss-L_sub histogram. Paper-equivalent: ln((1+α)/(1-α)).
    /// [≤0.10, ≤0.25, ≤0.51(α=.25), ≤0.73(α=.35), ≤1.0, ≤1.10(α=.50), ≤1.5, ≤2.0, ≤2.5, ≤3.0, >3.0]
    sub_alpha_hist: [u64; 8],
    sub_alpha_miss_hist: [u64; 8],
    sub_alpha_sub_hist: [u64; 8],
    /// Per-rank substitute count (any α)
    sub_qualify_by_rank: [u64; 8],
    /// Per-rank substitute count for α ≤ 0.25
    sub_qualify_a25_by_rank: [u64; 8],
    /// Current miss expert's rank (for per-rank substitute tracking)
    cur_miss_rank: usize,
}

impl PoolStats {
    fn new() -> Self {
        Self {
            expert_attempts: 0, expert_misses: 0, weighted_misses: 0.0,
            call_attempts: 0, call_misses: 0,
            cur_call_active: false, cur_call_miss: false,
            fallback_evict_triggers: 0, evict_thread_invoked: 0, evict_thread_skipped: 0,
            log_every: 500,
            cur_topk_indices: Vec::new(), cur_topk_weights: Vec::new(),
            cur_top64_indices: Vec::new(), cur_top64_weights: Vec::new(),
            cur_topk_tokens: 1,
            miss_total: 0, miss_sum_score: 0.0, miss_sum_rank: 0.0,
            miss_sum_norm_score: 0.0, miss_sum_num_tokens: 0.0,
            miss_rank_hist: [0; 8],
            sub_scan_total: 0, sub_scan_with_sub: 0,
            sub_rank_hist: [0; 4],
            sub_alpha_hist: [0; 8],
            sub_alpha_miss_hist: [0; 8],
            sub_alpha_sub_hist: [0; 8],
            sub_qualify_by_rank: [0; 8],
            sub_qualify_a25_by_rank: [0; 8],
            cur_miss_rank: 0,
        }
    }

    /// Finalize the call that's ending (called right before `batch_tick`
    /// advances, i.e. at the start of the NEXT `begin_batch`).
    fn finalize_call(&mut self) {
        if self.cur_call_active {
            self.call_attempts += 1;
            if self.cur_call_miss { self.call_misses += 1; }
        }
        self.cur_call_active = false;
        self.cur_call_miss = false;
    }

    /// `hit`: fully `Occupied` slot found, no read needed at all.
    /// `weight`: fraction of the block that was missing (0.0 for a full
    /// hit, 1.0 for a full miss, in-between for a partial-`Candidate` hit).
    /// `expert_idx`: the expert index, for SMOE miss-detail lookup.
    fn record_fetch(&mut self, hit: bool, weight: f64, expert_idx: usize) {
        self.expert_attempts += 1;
        self.cur_call_active = true;
        if !hit {
            self.expert_misses += 1;
            SSD_EXPERT_MISSES.fetch_add(1, Ordering::Relaxed);
            self.cur_call_miss = true;
            // ── SMOE miss-detail ────────────────────────────
            self.miss_total += 1;
            let (rank, score, norm_score, n_tokens) = self.lookup_miss_detail(expert_idx);
            if score.is_finite() { self.miss_sum_score += score as f64; }
            self.miss_sum_rank += rank as f64;
            if norm_score.is_finite() { self.miss_sum_norm_score += norm_score as f64; }
            self.miss_sum_num_tokens += n_tokens as f64;
            if rank >= 1 && rank <= 8 {
                self.miss_rank_hist[(rank - 1) as usize] += 1;
            }
            self.cur_miss_rank = rank;
        } else {
            SSD_EXPERT_HITS.fetch_add(1, Ordering::Relaxed);
        }
        self.weighted_misses += weight;
    }

    /// Look up expert_idx in current topk context. Returns (rank, score, norm_score, n_tokens).
    fn lookup_miss_detail(&self, expert_idx: usize) -> (usize, f32, f32, usize) {
        let n_used = self.cur_topk_indices.len() / self.cur_topk_tokens.max(1);
        if n_used == 0 || self.cur_topk_indices.is_empty() {
            return (0, 0.0, 0.0, 0);
        }
        let mut positions = Vec::new();
        let mut scores = Vec::new();
        let mut max_score: f32 = 0.0;
        for t in 0..self.cur_topk_tokens {
            let start = t * n_used;
            let end = start + n_used;
            let mut token_max: f32 = 0.0;
            for i in start..end.min(self.cur_topk_indices.len()) {
                let w = self.cur_topk_weights.get(i).copied().unwrap_or(0.0);
                if w > token_max { token_max = w; }
                if self.cur_topk_indices[i] == expert_idx {
                    positions.push(i - start);
                    scores.push(w);
                }
            }
            if token_max > max_score { max_score = token_max; }
        }
        if positions.is_empty() { return (0, 0.0, 0.0, 0); }
        let best_pos = *positions.iter().min().unwrap_or(&0);
        let rank = best_pos + 1;
        let total_score: f32 = scores.iter().sum();
        let norm_score = if max_score > 0.0 { total_score / max_score } else { 0.0 };
        (rank, total_score, norm_score, positions.len())
    }

    fn record_substitute_scan(&mut self, found: bool, sub_rank: usize, alpha_miss: f32, alpha_sub: f32) {
        self.sub_scan_total += 1;
        if found {
            self.sub_scan_with_sub += 1;
            if sub_rank <= 12 { self.sub_rank_hist[0] += 1; }
            else if sub_rank <= 16 { self.sub_rank_hist[1] += 1; }
            else if sub_rank <= 24 { self.sub_rank_hist[2] += 1; }
            else { self.sub_rank_hist[3] += 1; }
            fn bucket8(h: &mut [u64; 8], a: f32) {
                if !a.is_finite() || a < 0.0 { return; }
                if      a <= 0.15 { h[0] += 1; } else if a <= 0.25 { h[1] += 1; }
                else if a <= 0.35 { h[2] += 1; } else if a <= 0.50 { h[3] += 1; }
                else if a <= 0.75 { h[4] += 1; } else if a <= 1.00 { h[5] += 1; }
                else if a <= 2.00 { h[6] += 1; } else              { h[7] += 1; }
            }
            let eff = alpha_miss.max(alpha_sub);
            bucket8(&mut self.sub_alpha_hist, eff);
            bucket8(&mut self.sub_alpha_miss_hist, alpha_miss);
            bucket8(&mut self.sub_alpha_sub_hist, alpha_sub);
            // Per-rank tracking
            let r = self.cur_miss_rank;
            if r >= 1 && r <= 8 {
                self.sub_qualify_by_rank[(r-1) as usize] += 1;
                if eff <= 0.25 { self.sub_qualify_a25_by_rank[(r-1) as usize] += 1; }
            }
        }
    }

    fn log_line(&self, tag: &str, free_list_len: usize, prefetch_free_list_len: usize, occupied_count: usize, smoe_subs: u64) {
        let expert_rate = if self.expert_attempts > 0 {
            self.expert_misses as f64 / self.expert_attempts as f64
        } else { 0.0 };
        let weighted_rate = if self.expert_attempts > 0 {
            self.weighted_misses / self.expert_attempts as f64
        } else { 0.0 };
        let call_rate = if self.call_attempts > 0 {
            self.call_misses as f64 / self.call_attempts as f64
        } else { 0.0 };
        eprintln!(
            "[ssd_pool_stats:{tag}] expert_attempts={} expert_misses={} expert_miss_rate={:.4} weighted_misses={:.2} weighted_miss_rate={:.4} | call_attempts={} call_misses={} call_miss_rate={:.4} | fallback_evict_triggers={} evict_thread_invoked={} evict_thread_skipped={} | free_list_len={} prefetch_free_list_len={} occupied_count={} smoe_subs={}",
            self.expert_attempts, self.expert_misses, expert_rate,
            self.weighted_misses, weighted_rate,
            self.call_attempts, self.call_misses, call_rate,
            self.fallback_evict_triggers, self.evict_thread_invoked, self.evict_thread_skipped,
            free_list_len, prefetch_free_list_len, occupied_count, smoe_subs,
        );
        // ── SMOE miss-detail ──────────────────────────────
        if self.miss_total > 0 {
            let avg_score = self.miss_sum_score / self.miss_total as f64;
            let avg_rank = self.miss_sum_rank / self.miss_total as f64;
            let avg_norm = self.miss_sum_norm_score / self.miss_total as f64;
            let avg_tokens = self.miss_sum_num_tokens / self.miss_total as f64;
            eprintln!(
                "[ssd_pool_miss_detail:{tag}] miss_total={} avg_score={:.6} avg_rank={:.2} avg_norm_score={:.4} avg_tokens_per_miss={:.2} rank_hist=r1:{} r2:{} r3:{} r4:{} r5:{} r6:{} r7:{} r8:{}",
                self.miss_total, avg_score, avg_rank, avg_norm, avg_tokens,
                self.miss_rank_hist[0], self.miss_rank_hist[1],
                self.miss_rank_hist[2], self.miss_rank_hist[3],
                self.miss_rank_hist[4], self.miss_rank_hist[5],
                self.miss_rank_hist[6], self.miss_rank_hist[7],
            );
        }
        if self.sub_scan_total > 0 {
            let pct = self.sub_scan_with_sub as f64 / self.sub_scan_total as f64 * 100.0;
            eprintln!(
                "[ssd_pool_sub_scan:{tag}] misses_scanned={} with_sub={} ({:.1}%) | sub_rank_9_12={} 13_16={} 17_24={} 25_64={}",
                self.sub_scan_total, self.sub_scan_with_sub, pct,
                self.sub_rank_hist[0], self.sub_rank_hist[1],
                self.sub_rank_hist[2], self.sub_rank_hist[3],
            );
            let cumul = |h: &[u64; 8]| -> Vec<f64> {
                let mut c = Vec::with_capacity(8);
                let mut s: u64 = 0;
                for i in 0..8 { s += h[i]; c.push(if self.sub_scan_with_sub > 0 { s as f64 / self.sub_scan_with_sub as f64 * 100.0 } else { 0.0 }); }
                c
            };
            let c_eff = cumul(&self.sub_alpha_hist);
            let c_miss = cumul(&self.sub_alpha_miss_hist);
            let c_sub = cumul(&self.sub_alpha_sub_hist);
            eprintln!(
                "[ssd_pool_alpha_eff:{tag}] effective α cumul%: ≤.15={:.1} ≤.25={:.1} ≤.35={:.1} ≤.50={:.1} ≤.75={:.1} ≤1.0={:.1} ≤2.0={:.1} >2.0={:.1} (subs={})",
                c_eff[0],c_eff[1],c_eff[2],c_eff[3],c_eff[4],c_eff[5],c_eff[6],c_eff[7],self.sub_scan_with_sub);
            eprintln!(
                "[ssd_pool_alpha_miss:{tag}] α_miss (low-score?) cumul%: ≤.15={:.1} ≤.25={:.1} ≤.35={:.1} ≤.50={:.1} ≤.75={:.1} ≤1.0={:.1} ≤2.0={:.1} >2.0={:.1}",
                c_miss[0],c_miss[1],c_miss[2],c_miss[3],c_miss[4],c_miss[5],c_miss[6],c_miss[7]);
            eprintln!(
                "[ssd_pool_alpha_sub:{tag}] α_sub (close enough?) cumul%: ≤.15={:.1} ≤.25={:.1} ≤.35={:.1} ≤.50={:.1} ≤.75={:.1} ≤1.0={:.1} ≤2.0={:.1} >2.0={:.1}",
                c_sub[0],c_sub[1],c_sub[2],c_sub[3],c_sub[4],c_sub[5],c_sub[6],c_sub[7]);
            let rank_sub = self.sub_qualify_by_rank;
            let rank_a25 = self.sub_qualify_a25_by_rank;
            let rank_miss = self.miss_rank_hist;
            let rank_pct = |qual: u64, total: u64| if total > 0 { qual as f64 / total as f64 * 100.0 } else { 0.0 };
            eprintln!(
                "[ssd_pool_sub_by_rank:{tag}] per-rank sub coverage (any α / α≤.25): r1:{}/{}={:.0}%/{:.0}% r2:{}/{}={:.0}%/{:.0}% r3:{}/{}={:.0}%/{:.0}% r4:{}/{}={:.0}%/{:.0}% r5:{}/{}={:.0}%/{:.0}% r6:{}/{}={:.0}%/{:.0}% r7:{}/{}={:.0}%/{:.0}% r8:{}/{}={:.0}%/{:.0}%",
                rank_sub[0],rank_miss[0],rank_pct(rank_sub[0],rank_miss[0]),rank_pct(rank_a25[0],rank_miss[0]),
                rank_sub[1],rank_miss[1],rank_pct(rank_sub[1],rank_miss[1]),rank_pct(rank_a25[1],rank_miss[1]),
                rank_sub[2],rank_miss[2],rank_pct(rank_sub[2],rank_miss[2]),rank_pct(rank_a25[2],rank_miss[2]),
                rank_sub[3],rank_miss[3],rank_pct(rank_sub[3],rank_miss[3]),rank_pct(rank_a25[3],rank_miss[3]),
                rank_sub[4],rank_miss[4],rank_pct(rank_sub[4],rank_miss[4]),rank_pct(rank_a25[4],rank_miss[4]),
                rank_sub[5],rank_miss[5],rank_pct(rank_sub[5],rank_miss[5]),rank_pct(rank_a25[5],rank_miss[5]),
                rank_sub[6],rank_miss[6],rank_pct(rank_sub[6],rank_miss[6]),rank_pct(rank_a25[6],rank_miss[6]),
                rank_sub[7],rank_miss[7],rank_pct(rank_sub[7],rank_miss[7]),rank_pct(rank_a25[7],rank_miss[7]),
            );
        }
    }
}

/// Where the tiered pool's cold read comes from: the combined SSD store directory (legacy), or the
/// shard mmaps of a split GGUF (qwen4exp: no store is built). The tiered pool is one type; its
/// constructor is extended by this source argument rather than duplicated (plan §6.2 C-TIER, WP8c).
pub enum ColdSource {
    Store(PathBuf),
    Shard(Arc<ShardSource>),
}

impl From<PathBuf> for ColdSource {
    fn from(p: PathBuf) -> Self {
        ColdSource::Store(p)
    }
}

/// Per-layer record layout the tiered fetch needs: ggml dtype ids, per-plane bytes, and the bytes of
/// one expert block (Store: `padded_block_len`; Shard: gate+up+down back to back).
struct TierLayout {
    gate_dtype: u32, up_dtype: u32, down_dtype: u32,
    gate_len: usize, up_len: usize, down_len: usize,
    block_len: usize,
}

pub struct HostSoaPool {
    cold: ColdSource,
    n_layers: usize,
    n_experts: usize,
    capacity: usize,
    /// Number of `capacity` slots permanently carved out as the always-Free
    /// reserve (see `expert_ssd_store::ssd_pool_free_reserve`). Effective
    /// usable (`Occupied`-eligible) capacity is `capacity - reserve`.
    reserve: usize,
    /// Largest `padded_block_len` across all `n_layers` (down projection
    /// dtype varies per layer — Q5_K/Q6_K — while gate/up are always Q4_K,
    /// so `padded_block_len` is not uniform). Every slot is allocated at
    /// this size on its first real `raw_malloc_device` so the
    /// `data_len >= block_len` reuse check in `acquire_slot_for_write`
    /// holds for every layer forever after, eliminating the
    /// malloc_shared/free churn that cross-layer LRU eviction would
    /// otherwise trigger on every dtype-boundary crossing (see plan doc
    /// §1.1 addendum).
    max_block_len: usize,
    slots: Vec<Option<PoolSlot>>,
    key_to_slot: HashMap<(usize, usize), usize>,
    /// Slot indices currently `Free` (already zero-initialized `Some(PoolSlot)`
    /// with `state == Free`, or `None` on first use). Pop = O(1) slot for the
    /// decode-path miss/prefetch; push = evict thread's/reclaim's return path.
    /// A short-lived lock covering only pop/push, never the SSD read itself.
    free_list: Mutex<VecDeque<usize>>,
    /// Extra slots beyond `capacity`, dedicated exclusively to predictive
    /// prefetch — see `expert_ssd_store::ssd_pool_prefetch_reserve_slots`.
    /// Indices `[capacity, capacity + prefetch_reserve_capacity)`. Never
    /// touched by the main real-miss path (`take_free_slot`/
    /// `acquire_slot_for_write`'s fallback), so a wrong prefetch guess only
    /// ever churns this dedicated range.
    prefetch_reserve_capacity: usize,
    prefetch_free_list: Mutex<VecDeque<usize>>,
    /// Decode-time extension (issue 312, WP-MEM1): number of slots at the tail of the base range
    /// `[capacity - decode_ext, capacity)` that `grow_decode_ext` appended. The tail does not exist
    /// (`slots.len() == capacity`) until grown, so it is invisible to `take_never_used_slot` and the
    /// eviction scans; `shrink_decode_ext` removes it again. 0 = no extension (every other pool).
    decode_ext: usize,
    tick: u64,
    batch_tick: u64,
    hits: u64,
    misses: u64,
    /// Per-layer open file handle + cached header, kept open for the
    /// pool's lifetime instead of re-opening on every miss (see
    /// `expert_ssd_store::open_combined`'s doc comment).
    open_files: HashMap<usize, (std::fs::File, expert_ssd_store::CombinedHeader)>,
    /// `None` when `LAIATH_SSD_POOL_STATS` is off — zero extra bookkeeping.
    stats: Option<PoolStats>,
    /// SMOE context (live regardless of stats, when smoe_enabled)
    smoe_topk_idx: Vec<usize>,
    smoe_topk_wgt: Vec<f32>,
    smoe_top16_idx: Vec<usize>,
    smoe_top16_raw: Vec<f32>,
    smoe_n_tok: usize,
    /// `(layer, expert_idx)` pairs currently sitting in a `Candidate` slot
    /// from the most recent predictive-prefetch round, not yet reclaimed.
    /// Lives on the pool (not on `SsdPrefetchState`'s worker-thread-local
    /// stack) because `SsdPrefetchState` itself is torn down and recreated
    /// every decode step/verify-round — tracking this on the worker's local
    /// variable would leak the LAST prefetch of each step forever, since
    /// there is no "next" prefetch within that worker instance to trigger
    /// the reclaim. The pool outlives every `SsdPrefetchState`, so the next
    /// step's freshly spawned worker can find and reclaim the previous
    /// step's orphaned candidate here.
    pending_candidates: Vec<(usize, usize)>,
    /// Always-on fetch counter for periodic disk-I/O logging (no PoolStats needed).
    total_fetches: u64,
    /// Device-resident expert table (plan 10-10 §3.4); `Some` only after `init_table` succeeded on a
    /// tiered pool. Declared before `tiers` so it drops (and drains the device) first.
    table: Option<DeviceTable>,
    /// `Some` only on a dGPU 3-tier pool (`new_tiered`); `None` = legacy/iGPU path.
    tiers: Option<DgpuTiers>,
    /// SMOE substitutions that returned a substitute (`try_smoe_substitute` takes `&self`).
    smoe_subs: AtomicU64,
    /// Generation counter + Condvar: bumped by `publish` / claim rollback so a
    /// waiter on a foreign Pending slot can wake and re-resolve.
    gen_cv: Arc<(Mutex<u64>, Condvar)>,
    /// First-stage read fraction of a prefetch claim (the global default at construction; tests pin it).
    pub(crate) partial_frac: f64,
    /// Table mode: requested entries outside the VRAM slab (device counter, folded in at `table_maintain`).
    host_demand: AtomicU64,
    /// CPU-expert window guard / policy (plan §3.5). Set once at table activation; `None` = path never built.
    /// Lock order: this pool's lock -> `CpuExpert` (idle check, policy feed) only.
    cpu: Option<Arc<super::cpu_expert::CpuExpert>>,
    /// Stream-mode CPU split bookkeeping (`fetch_split_for_cpu`, `cpu_stream_boundary`).
    cpu_stream: CpuStreamState,
    /// The last `table_maintain` step submitted a tier H2D that was not drained (diag=nodrain contention A/B).
    tier_copy_in_flight: bool,
}

// SAFETY: `PoolSlot`/`CombinedExpertData` hold raw USM pointers
// (`sycl::malloc_shared` on this UMA iGPU — valid from any host thread, not
// just the allocating one). All access to `HostSoaPool` already goes through
// `ModelWeights::with_decode_ssd_pool`'s `Mutex`, so cross-thread access
// (the predictive-prefetch background thread) is already serialized; this
// mirrors the existing `unsafe impl<T: Copy> Send for DeviceView<T>` in
// `laiath-kernels/src/gpu.rs` for the same USM-pointer-is-Send reasoning.
unsafe impl Send for HostSoaPool {}

impl Drop for HostSoaPool {
    fn drop(&mut self) {
        if self.tiers.is_some() {
            self.log_tier_stats();
        }
        if let Some(dt) = &self.table {
            eprintln!("{}", dt.stats_line());
        }
        let mb = super::expert_ssd_store::disk_bytes_read() as f64 / (1024.0 * 1024.0);
        let n  = super::expert_ssd_store::disk_read_count();
        eprintln!(
            "[ssd_pool_disk] DROP total_disk_read={:.1}_MB total_disk_reads={}",
            mb, n
        );
    }
}

impl HostSoaPool {
    pub fn new(store_dir: PathBuf, n_layers: usize, n_experts: usize, pool_fraction: f64) -> Self {
        let total = n_layers * n_experts;
        let capacity = ((total as f64) * pool_fraction).floor() as usize;
        let capacity = capacity.max(1);
        let reserve = expert_ssd_store::ssd_pool_free_reserve().min(capacity / 10);
        let prefetch_reserve_capacity = if expert_ssd_store::ssd_pool_predict_prefetch_enabled() {
            expert_ssd_store::ssd_pool_prefetch_reserve_slots()
        } else {
            0
        };
        let total_slots = capacity + prefetch_reserve_capacity;
        let stats = if expert_ssd_store::ssd_pool_stats_enabled() {
            Some(PoolStats::new())
        } else {
            None
        };

        // Scan every layer's combined-file header (44 bytes each, cheap) to
        // find the global max padded_block_len — down's dtype (Q5_K/Q6_K)
        // varies per layer while gate/up are always Q4_K, so block_len is
        // not uniform across layers. See the `max_block_len` field doc.
        // Keep the opened file handles around in `open_files` so this scan
        // doubles as the warm-up for the existing per-layer file cache
        // instead of throwing the open handles away.
        let mut open_files = HashMap::new();
        let mut max_block_len = 0usize;
        for layer in 0..n_layers {
            if let Ok((f, hdr)) = expert_ssd_store::open_combined(&store_dir, layer) {
                max_block_len = max_block_len.max(hdr.padded_block_len as usize);
                open_files.insert(layer, (f, hdr));
            }
        }

        eprintln!(
            "[ssd_pool] capacity={} slots (total={} = n_layers={} x n_experts={}, fraction={:.3}), per_layer_capacity={}, free_reserve={}, usable_capacity={}, prefetch_reserve_capacity={}, max_block_len={} bytes, est_total_usm={:.1} MB, stats_enabled={}",
            capacity, total, n_layers, n_experts, pool_fraction,
            capacity / n_layers.max(1), reserve, capacity - reserve, prefetch_reserve_capacity,
            max_block_len, (total_slots * max_block_len) as f64 / (1024.0 * 1024.0), stats.is_some(),
        );
        let free_list: VecDeque<usize> = (0..reserve).collect();
        let prefetch_free_list: VecDeque<usize> = (capacity..total_slots).collect();
        Self {
            cold: ColdSource::Store(store_dir), n_layers, n_experts, capacity, reserve, max_block_len,
            slots: (0..total_slots).map(|_| None).collect(),
            key_to_slot: HashMap::with_capacity(total_slots),
            free_list: Mutex::new(free_list),
            prefetch_reserve_capacity,
            prefetch_free_list: Mutex::new(prefetch_free_list),
            decode_ext: 0,
            tick: 0, batch_tick: 0, hits: 0, misses: 0,
            open_files,
            stats,
            pending_candidates: Vec::new(),
            total_fetches: 0,
            smoe_topk_idx: Vec::new(),
            smoe_topk_wgt: Vec::new(),
            smoe_top16_idx: Vec::new(),
            smoe_top16_raw: Vec::new(),
            smoe_n_tok: 1,
            table: None,
            tiers: None,
            smoe_subs: AtomicU64::new(0),
            gen_cv: Arc::new((Mutex::new(0), Condvar::new())),
            partial_frac: expert_ssd_store::ssd_pool_partial_frac(),
            host_demand: AtomicU64::new(0),
            cpu: None,
            cpu_stream: CpuStreamState::default(),
            tier_copy_in_flight: false,
        }
    }

    /// dGPU 3-tier constructor (plan §3.2). `slab` = one `raw_malloc_device_only(N1 * S)`
    /// allocation, owned by the returned pool (freed in `DgpuTiers::drop`); on `Err` the
    /// caller still owns it. Capacity = `budget.vram_slots`; reserve and prefetch reserve 0.
    pub fn new_tiered(
        store_dir: PathBuf, n_layers: usize, n_experts: usize, budget: &TierBudget,
        slab: *mut u8, io: Box<dyn TierIo>, alloc: Box<dyn HostAlloc>,
    ) -> anyhow::Result<Self> {
        Self::new_tiered_inner(store_dir, n_layers, n_experts, budget, slab, io, alloc, true)
    }

    /// dGPU 3-tier constructor over the shard mmaps of a split GGUF (qwen4exp): same pool, the cold
    /// read is `ShardSource::read_expert`, no combined store exists. Slot size = `source.slot_bytes()`.
    pub fn new_tiered_shard(
        source: Arc<ShardSource>, n_layers: usize, n_experts: usize, budget: &TierBudget,
        slab: *mut u8, io: Box<dyn TierIo>, alloc: Box<dyn HostAlloc>,
    ) -> anyhow::Result<Self> {
        Self::new_tiered_inner(ColdSource::Shard(source), n_layers, n_experts, budget, slab, io, alloc, true)
    }

    /// `free_slab = false` lets tests hand in a non-USM slab. `cold` is a `PathBuf` (store) or a
    /// `ColdSource`.
    pub(crate) fn new_tiered_inner(
        cold: impl Into<ColdSource>, n_layers: usize, n_experts: usize, budget: &TierBudget,
        slab: *mut u8, io: Box<dyn TierIo>, alloc: Box<dyn HostAlloc>, free_slab: bool,
    ) -> anyhow::Result<Self> {
        let cold: ColdSource = cold.into();
        let capacity = budget.vram_slots;
        anyhow::ensure!(capacity > 0, "new_tiered: vram_slots must be > 0");
        anyhow::ensure!(!slab.is_null(), "new_tiered: null slab");
        let (open_files, max_block_len) = match &cold {
            ColdSource::Store(dir) => {
                let (files, len) = scan_store_headers(dir, n_layers);
                anyhow::ensure!(len > 0, "new_tiered: no combined expert files under {}", dir.display());
                (files, len)
            }
            ColdSource::Shard(src) => {
                anyhow::ensure!(src.slot_bytes() > 0, "new_tiered: shard source has no routed expert tensors");
                (HashMap::new(), src.slot_bytes())
            }
        };
        if free_slab {
            debug_assert!(slab as usize % 4096 == 0, "slab not 4096-aligned: {slab:p}");
        }
        let total = n_layers * n_experts;
        let stats = if expert_ssd_store::ssd_pool_stats_enabled() { Some(PoolStats::new()) } else { None };
        let min_host = (n_experts + 1).min(budget.host_slots_max);
        let host = HostTier::new(
            max_block_len, budget.host_slots_max, min_host,
            expert_ssd_store::ssd_pool_lfru_enabled(), alloc,
        )?;
        if expert_ssd_store::ssd_pool_predict_prefetch_enabled() {
            eprintln!("[moe_tiers] igpu predictor prefetch disabled on tiered pool");
        }
        eprintln!(
            "[ssd_pool] capacity={} slots (total={} = n_layers={} x n_experts={}, tiered), per_layer_capacity={}, free_reserve=0, usable_capacity={}, prefetch_reserve_capacity=0, max_block_len={} bytes, stats_enabled={}",
            capacity, total, n_layers, n_experts, capacity / n_layers.max(1), capacity, max_block_len, stats.is_some(),
        );
        let slots: Vec<Option<PoolSlot>> = (0..capacity).map(|i| {
            // SAFETY: slab holds `capacity * max_block_len` bytes.
            let data = unsafe { slab.add(i * max_block_len) };
            Some(PoolSlot {
                layer: 0, expert_idx: 0, lru_tick: 0, batch_tick: 0, freq: 1,
                data, data_len: max_block_len,
                combined: CombinedExpertData {
                    gate_dtype: 0, up_dtype: 0, down_dtype: 0, data, gate_len: 0, up_len: 0, down_len: 0,
                },
                state: SlotState::Free, loaded_planes: PlaneMask::none(), owned: false,
                pending_from: SlotState::Free,
            })
        }).collect();
        let verify = tiers_verify_enabled();
        Ok(Self {
            cold, n_layers, n_experts, capacity, reserve: 0, max_block_len,
            slots,
            key_to_slot: HashMap::with_capacity(capacity),
            free_list: Mutex::new((0..capacity).collect()),
            prefetch_reserve_capacity: 0,
            prefetch_free_list: Mutex::new(VecDeque::new()),
            decode_ext: 0,
            tick: 0, batch_tick: 0, hits: 0, misses: 0,
            open_files,
            stats,
            pending_candidates: Vec::new(),
            total_fetches: 0,
            smoe_topk_idx: Vec::new(),
            smoe_topk_wgt: Vec::new(),
            smoe_top16_idx: Vec::new(),
            smoe_top16_raw: Vec::new(),
            smoe_n_tok: 1,
            table: None,
            tiers: Some(DgpuTiers {
                slab, slab_bytes: capacity * max_block_len, free_slab, host: std::mem::ManuallyDrop::new(host), io,
                seen: HashSet::new(), demoted_batch: HashSet::new(),
                #[cfg(test)]
                demoted_last: Vec::new(),
                sync_waits: 0, pending_error: None,
                verify, verify_pending: Vec::new(), verified: 0, verify_mismatch: 0, evict_scans: 0,
                prefill_pins: PinSet::default(),
                paging: PagingStats::new(n_layers),
            }),
            smoe_subs: AtomicU64::new(0),
            gen_cv: Arc::new((Mutex::new(0), Condvar::new())),
            partial_frac: expert_ssd_store::ssd_pool_partial_frac(),
            host_demand: AtomicU64::new(0),
            cpu: None,
            cpu_stream: CpuStreamState::default(),
            tier_copy_in_flight: false,
        })
    }

    /// Set the current token's top-k and top-64 context for SMOE miss-detail
    /// tracking and substitute scanning. `n_tokens` = 1 for AR, 2 for MTP k=2.
    pub fn set_topk_context(&mut self, top_indices: &[usize], top_weights: &[f32],
                             top16_idx: &[usize], top16_raw: &[f32], n_tokens: usize) {
        // Pool-level SMOE fields (always live)
        self.smoe_topk_idx.clear(); self.smoe_topk_idx.extend_from_slice(top_indices);
        self.smoe_topk_wgt.clear(); self.smoe_topk_wgt.extend_from_slice(top_weights);
        self.smoe_top16_idx.clear(); self.smoe_top16_idx.extend_from_slice(top16_idx);
        self.smoe_top16_raw.clear(); self.smoe_top16_raw.extend_from_slice(top16_raw);
        self.smoe_n_tok = n_tokens.max(1);
        // Also mirror to stats if enabled (for debug output)
        if let Some(stats) = self.stats.as_mut() {
            stats.cur_topk_indices.clear();
            stats.cur_topk_indices.extend_from_slice(top_indices);
            stats.cur_topk_weights.clear();
            stats.cur_topk_weights.extend_from_slice(top_weights);
            stats.cur_top64_indices.clear();
            stats.cur_top64_indices.extend_from_slice(top16_idx);
            stats.cur_top64_weights.clear();
            stats.cur_top64_weights.extend_from_slice(top16_raw);
            stats.cur_topk_tokens = n_tokens.max(1);
        }
    }

    /// Scan top-9..64 for pool-resident experts that could substitute for
    /// `miss_expert_idx`. Paper's Algorithm 1, using raw logits (pre-softmax):
    ///   Constraint 1: L_miss - S_{k+1} ≤ ln(1+α) → α_miss = e^{diff} - 1
    ///   Constraint 2: S_{k+1} - L_sub  ≤ -ln(1-α) → α_sub = 1 - e^{-diff}
    /// Returns (sub_rank, alpha_miss, alpha_sub). Effective α = max(α_miss, α_sub).
    fn scan_substitute(&self, layer: usize, miss_expert_idx: usize) -> Option<(usize, f32, f32)> {
        let stats = self.stats.as_ref()?;
        if stats.cur_top64_indices.is_empty() { return None; }
        let n_used = stats.cur_topk_indices.len() / stats.cur_topk_tokens.max(1);
        if n_used == 0 { return None; }
        let stride = if stats.cur_top64_indices.len() > stats.cur_topk_tokens * 16 { 64usize } else { 16usize };
        // Find miss expert's raw logit and which token it belongs to
        let mut miss_raw: f32 = f32::NEG_INFINITY;
        let mut miss_token: usize = 0;
        for i in 0..stats.cur_top64_indices.len() {
            if stats.cur_top64_indices[i] == miss_expert_idx {
                miss_raw = stats.cur_top64_weights.get(i).copied().unwrap_or(f32::NEG_INFINITY);
                miss_token = i / stride;
                break;
            }
        }
        if !miss_raw.is_finite() { return None; }
        // S_{k+1} from the same token
        let kplus1_idx = miss_token * stride + n_used;
        let s_kplus1 = stats.cur_top64_weights.get(kplus1_idx).copied().unwrap_or(f32::NEG_INFINITY);
        if !s_kplus1.is_finite() { return None; }
        // α_miss: miss is low-score?
        let logit_diff_miss = (miss_raw - s_kplus1).max(0.0);
        let alpha_miss = if s_kplus1 > 0.0 || s_kplus1 < 0.0 {
            (logit_diff_miss.exp()) - 1.0
        } else { 1e9 };
        // Scan ranks 9..64 for pool residents
        for i in (miss_token * stride + n_used)..((miss_token + 1) * stride).min(stats.cur_top64_indices.len()) {
            let offset = i % stride;
            if offset < n_used { continue; }
            let e = stats.cur_top64_indices[i];
            if self.key_to_slot.contains_key(&(layer, e)) {
                let sub_logit = stats.cur_top64_weights.get(i).copied().unwrap_or(f32::NEG_INFINITY);
                if !sub_logit.is_finite() { continue; }
                let rank = offset + 1;
                // α_sub: sub close enough?
                let logit_diff_sub = (s_kplus1 - sub_logit).max(0.0);
                let alpha_sub = if s_kplus1 > 0.0 || s_kplus1 < 0.0 {
                    1.0 - (-logit_diff_sub).exp()
                } else { 1e9 };
                return Some((rank, alpha_miss, alpha_sub));
            }
        }
        None
    }

    /// SMOE substitution: if `expert_idx` misses, scan top-16 for a pool-resident
    /// substitute with paper-consistent α ≤ max_alpha. Returns the substitute's
    /// expert index if found, or None to fall through to SSD fetch.
    pub fn try_smoe_substitute(&self, layer: usize, expert_idx: usize, max_alpha: f32) -> Option<usize> {
        self.try_smoe_substitute_row(layer, expert_idx, None, max_alpha)
    }

    /// Row-aware SMOE substitution: `row = Some(t)` restricts the miss lookup to token row
    /// `t`'s 16 top-k entries (absent id or `t >= smoe_n_tok` -> None); `None` keeps the
    /// whole-buffer first-occurrence scan.
    pub fn try_smoe_substitute_row(
        &self, layer: usize, expert_idx: usize, row: Option<usize>, max_alpha: f32,
    ) -> Option<usize> {
        if self.table.is_some() {
            return None; // table mode: every expert is device-addressable (plan §3.4)
        }
        if self.key_to_slot.contains_key(&(layer, expert_idx)) {
            return None;
        }
        if self.smoe_top16_idx.is_empty() { return None; }
        let n_used = self.smoe_topk_idx.len() / self.smoe_n_tok.max(1);
        if n_used == 0 { return None; }
        let stride = 16usize;

        // Find miss expert's raw logit in top-16
        let mut miss_raw: f32 = f32::NEG_INFINITY;
        let mut miss_token: usize = 0;
        let (scan_lo, scan_hi) = match row {
            Some(t) => {
                if t >= self.smoe_n_tok { return None; }
                (t * stride, ((t + 1) * stride).min(self.smoe_top16_idx.len()))
            }
            None => (0, self.smoe_top16_idx.len()),
        };
        for i in scan_lo..scan_hi {
            if self.smoe_top16_idx[i] == expert_idx {
                miss_raw = self.smoe_top16_raw.get(i).copied().unwrap_or(f32::NEG_INFINITY);
                miss_token = i / stride;
                break;
            }
        }
        if !miss_raw.is_finite() { return None; }

        let kplus1_idx = miss_token * stride + n_used;
        let s_kplus1 = self.smoe_top16_raw.get(kplus1_idx).copied().unwrap_or(f32::NEG_INFINITY);
        if !s_kplus1.is_finite() { return None; }

        let logit_diff_miss = (miss_raw - s_kplus1).max(0.0);
        let alpha_miss = if s_kplus1.abs() > 0.0 { logit_diff_miss.exp() - 1.0 } else { 1e9 };
        if alpha_miss > max_alpha { return None; }

        let start = miss_token * stride + n_used;
        let end = ((miss_token + 1) * stride).min(self.smoe_top16_idx.len());
        for i in start..end {
            let offset = i % stride;
            if offset < n_used { continue; }
            let sub_idx = self.smoe_top16_idx[i];
            if self.key_to_slot.contains_key(&(layer, sub_idx)) {
                let sub_logit = self.smoe_top16_raw.get(i).copied().unwrap_or(f32::NEG_INFINITY);
                if !sub_logit.is_finite() { continue; }
                let logit_diff_sub = (s_kplus1 - sub_logit).max(0.0);
                let alpha_sub = if s_kplus1.abs() > 0.0 { 1.0 - (-logit_diff_sub).exp() } else { 1e9 };
                if alpha_sub <= max_alpha {
                    self.smoe_subs.fetch_add(1, Ordering::Relaxed);
                    expert_ssd_store::add_legacy_smoe_sub();
                    return Some(sub_idx);
                }
            }
        }
        None
    }

    pub fn begin_batch(&mut self) {
        if let Some(stats) = self.stats.as_mut() {
            stats.finalize_call();
        }
        if self.tiers.is_some() {
            self.tiers_begin_batch();
        }
        self.batch_tick += 1;
        self.total_fetches += 1;
        if self.tiers.is_some() && self.total_fetches % 500 == 0 {
            self.log_tier_stats();
        }
        if let Some(stats) = self.stats.as_ref() {
            if stats.call_attempts > 0 && stats.call_attempts % stats.log_every == 0 {
                let free_len = self.free_list.lock().unwrap().len();
                let prefetch_free_len = self.prefetch_free_list.lock().unwrap().len();
                let occ = self.slots.iter().filter(|s| matches!(s, Some(sl) if sl.state == SlotState::Occupied)).count();
                stats.log_line("running", free_len, prefetch_free_len, occ, self.smoe_subs.load(Ordering::Relaxed));
                let (ns, calls) = fallback_score_stats();
                if calls > 0 {
                    eprintln!(
                        "[ssd_pool_fallback_timing] calls={} total_us={:.1} avg_us={:.3}",
                        calls, ns as f64 / 1000.0, (ns as f64 / calls as f64) / 1000.0
                    );
                }
                let (main, prefetch, evict) = lock_wait_stats();
                let (main_wait_ns, main_wait_calls, main_hold_ns, main_hold_calls) = main;
                let (pf_wait_ns, pf_wait_calls, pf_hold_ns, pf_hold_calls) = prefetch;
                let (ev_wait_ns, ev_wait_calls, ev_hold_ns, ev_hold_calls) = evict;
                let avg_us = |ns: u64, calls: u64| if calls > 0 { (ns as f64 / calls as f64) / 1000.0 } else { 0.0 };
                if main_wait_calls > 0 || pf_wait_calls > 0 || ev_wait_calls > 0 {
                    eprintln!(
                        "[ssd_pool_lock_wait] main: calls={} total_us={:.1} avg_us={:.3} | prefetch: calls={} total_us={:.1} avg_us={:.3} | evict: calls={} total_us={:.1} avg_us={:.3}",
                        main_wait_calls, main_wait_ns as f64 / 1000.0, avg_us(main_wait_ns, main_wait_calls),
                        pf_wait_calls, pf_wait_ns as f64 / 1000.0, avg_us(pf_wait_ns, pf_wait_calls),
                        ev_wait_calls, ev_wait_ns as f64 / 1000.0, avg_us(ev_wait_ns, ev_wait_calls),
                    );
                    eprintln!(
                        "[ssd_pool_lock_hold] main: calls={} total_us={:.1} avg_us={:.3} | prefetch: calls={} total_us={:.1} avg_us={:.3} | evict: calls={} total_us={:.1} avg_us={:.3}",
                        main_hold_calls, main_hold_ns as f64 / 1000.0, avg_us(main_hold_ns, main_hold_calls),
                        pf_hold_calls, pf_hold_ns as f64 / 1000.0, avg_us(pf_hold_ns, pf_hold_calls),
                        ev_hold_calls, ev_hold_ns as f64 / 1000.0, avg_us(ev_hold_ns, ev_hold_calls),
                    );
                }
                if let Some(line) = super::ssd_io_pool::stats_line() {
                    eprintln!("{line}");
                }
                let (pf_attempts, pf_dropped) = super::layers::moe_qwen::prefetch_backpressure_stats();
                if pf_attempts > 0 {
                    eprintln!(
                        "[ssd_pool_prefetch_backpressure] attempts={} dropped={} drop_rate={:.3}",
                        pf_attempts, pf_dropped, pf_dropped as f64 / pf_attempts as f64
                    );
                }
                let (full_miss, candidate_complete, prefetch_first) = read_kind_stats();
                let (fm_ns, fm_calls) = full_miss;
                let (cc_ns, cc_calls) = candidate_complete;
                let (pf1_ns, pf1_calls) = prefetch_first;
                if fm_calls > 0 || cc_calls > 0 || pf1_calls > 0 {
                    eprintln!(
                        "[ssd_pool_read_kind] full_miss: calls={} total_us={:.1} avg_us={:.3} | candidate_complete: calls={} total_us={:.1} avg_us={:.3} | prefetch_first: calls={} total_us={:.1} avg_us={:.3} | split_sum_avg_us={:.3}",
                        fm_calls, fm_ns as f64 / 1000.0, avg_us(fm_ns, fm_calls),
                        cc_calls, cc_ns as f64 / 1000.0, avg_us(cc_ns, cc_calls),
                        pf1_calls, pf1_ns as f64 / 1000.0, avg_us(pf1_ns, pf1_calls),
                        avg_us(cc_ns, cc_calls) + avg_us(pf1_ns, pf1_calls),
                    );
                    let (r1_ns, r1_n) = (PREFETCH_ROUND1_NANOS.load(Ordering::Relaxed), PREFETCH_ROUND1_CALLS.load(Ordering::Relaxed));
                    let (r2_ns, r2_n) = (PREFETCH_ROUND2_NANOS.load(Ordering::Relaxed), PREFETCH_ROUND2_CALLS.load(Ordering::Relaxed));
                    let (in_ns, in_n) = (
                        super::ssd_io_pool::PREFETCH_INLINE_NANOS.load(Ordering::Relaxed),
                        super::ssd_io_pool::PREFETCH_INLINE_CALLS.load(Ordering::Relaxed),
                    );
                    eprintln!(
                        "[ssd_pool_prefetch_round] r1={} r1_avg_us={:.3} r2={} r2_avg_us={:.3} r2_inline_avg_us={:.3}",
                        r1_n, avg_us(r1_ns, r1_n), r2_n, avg_us(r2_ns, r2_n), avg_us(in_ns, in_n),
                    );
                }
            }
        }
        // Always-on periodic disk-I/O log (independent of PoolStats).
        if self.total_fetches % 12000 == 0 {
            let mb = super::expert_ssd_store::disk_bytes_read() as f64 / (1024.0 * 1024.0);
            let n  = super::expert_ssd_store::disk_read_count();
            eprintln!(
                "[ssd_pool_disk] fetches={} disk_read={:.1}_MB disk_reads={}",
                self.total_fetches, mb, n
            );
        }
    }

    /// Print the cumulative `[moe_tiers] table stats ...` line now (table mode only). Called at
    /// every request end (engine_close): laiath-api never drops the pool on SIGTERM, so the
    /// Drop-time line of plan 10-10 §3.7 never reaches the log otherwise.
    pub fn log_table_stats(&self) {
        for l in self.table_stats_lines() {
            eprintln!("{l}");
        }
        if let (Some(path), Some(dt)) = (expert_ssd_store::table_profile_save_path(), self.table.as_ref()) {
            let (nl, ne) = (self.n_layers, self.n_experts);
            let steps = dt.maint.counters().steps;
            let counts = dt.maint.decode_hits();
            let bytes = super::expert_table::encode_table_profile(nl, ne, steps, &counts);
            let tmp = format!("{path}.tmp");
            match std::fs::write(&tmp, &bytes).and_then(|_| std::fs::rename(&tmp, path)) {
                Ok(()) => eprintln!(
                    "[moe_tiers] table profile saved path={path} keys={} steps={steps} hits={}",
                    counts.len(),
                    counts.iter().sum::<u64>()
                ),
                Err(e) => eprintln!("[moe_tiers] table profile save failed: {e}"),
            }
        }
    }

    /// The stats / probe / verify lines from host totals only (DA-9: no GPU/FFI call; callable from any thread).
    /// The device `pf` totals they show are those of the last `table_prefetch_request_end` fold.
    pub fn table_stats_lines(&self) -> Vec<String> {
        let mut v = Vec::new();
        if let Some(dt) = self.table.as_ref() {
            v.push(dt.stats_line());
            v.push(dt.pred_stats.line());
            if let Some(p) = &dt.probe {
                v.push(p.line());
                v.extend(p.rule_lines());
            }
            if dt.verify && dt.overlay.is_some() {
                v.push(format!("[moe_tiers] prefetch verify checked={} mismatch={}", dt.pf_slot_verify[0], dt.pf_slot_verify[1]));
                v.push(format!(
                    "[moe_tiers] prefetch patch verify checked={} repointed={} mismatch={}",
                    dt.pf_patch_verify[0], dt.pf_patch_verify[1], dt.pf_patch_verify[2]
                ));
                v.push(format!("[moe_tiers] prefetch verify dev checked={} mismatch={}", dt.pf_dev_verify[0], dt.pf_dev_verify[1]));
            }
        }
        v
    }

    /// Request-end fold (plan §10.1, DA-3 site 3): runs on the DRIVER thread (`finalize`), the only thread allowed to
    /// drain / sync / read device state. No print; the next `log_table_stats` shows the folded totals.
    pub fn table_prefetch_request_end(&mut self) {
        let files = &self.open_files;
        if let Some(dt) = self.table.as_mut() {
            dt.prefetch_fold(files);
        }
    }

    /// Force-flush the in-flight call (last one before the pool is dropped
    /// would otherwise never be counted) and print the final cumulative
    /// stats line. Safe to call multiple times.
    pub fn finalize_and_log_stats(&mut self) {
        let free_len = self.free_list.lock().unwrap().len();
        let prefetch_free_len = self.prefetch_free_list.lock().unwrap().len();
        let occ = self.slots.iter().filter(|s| matches!(s, Some(sl) if sl.state == SlotState::Occupied)).count();
        let smoe_subs = self.smoe_subs.load(Ordering::Relaxed);
        if let Some(stats) = self.stats.as_mut() {
            stats.finalize_call();
            stats.log_line("final", free_len, prefetch_free_len, occ, smoe_subs);
        }
        if let Some(dt) = &self.table {
            eprintln!("{}", dt.stats_line());
        }
    }

    /// Hot-path helper: pop a slot index off `free_list` in O(1). Used by
    /// the decode-path real miss and the prefetch worker. Returns `None` if
    /// the reserve is currently exhausted (evict thread hasn't refilled it
    /// yet) — callers fall back to `score_occupied_for_evict` (real miss) or
    /// give up for this round (prefetch, per the plan).
    fn take_free_slot(&self) -> Option<usize> {
        self.free_list.lock().unwrap().pop_front()
    }

    /// Prefetch-only counterpart of `take_free_slot` — pops from the
    /// dedicated `prefetch_free_list` (`[capacity, capacity +
    /// prefetch_reserve_capacity)`), never the main `free_list`. Returns
    /// `None` if that dedicated pool is currently fully Candidate/Occupied
    /// (caller falls back to a single-victim evict restricted to that same
    /// range — see `get_or_fetch_partial`).
    fn take_prefetch_free_slot(&self) -> Option<usize> {
        self.prefetch_free_list.lock().unwrap().pop_front()
    }

    /// Push a slot index back onto `free_list` (evict thread reclaiming an
    /// `Occupied` slot, or a guessed-wrong `Candidate` reclaim).
    fn push_free_slot(&self, idx: usize) {
        self.free_list.lock().unwrap().push_back(idx);
    }

    /// Decode-time pool extension (issue 312 WP-MEM1): append up to `n` empty slots to the base
    /// range, capped so the pool never holds more slots than experts. Returns the number added.
    /// Refused (returns 0) on a tiered pool, when a prefetch reserve exists (its range sits at
    /// `capacity..`), or when an extension is already active. The same experts are loaded; only the
    /// number of resident slots differs, so a decode-time SMOE substitution may pick a different
    /// resident expert than a run without the extension (function class unchanged, not bit-identical).
    /// Slots are allocated lazily on first use, so growing reserves no USM by itself.
    pub fn grow_decode_ext(&mut self, n: usize) -> usize {
        if n == 0 || self.tiers.is_some() || self.prefetch_reserve_capacity > 0 || self.decode_ext > 0 {
            return 0;
        }
        let total = self.n_layers * self.n_experts;
        let n = n.min(total.saturating_sub(self.capacity));
        if n == 0 {
            return 0;
        }
        debug_assert_eq!(self.slots.len(), self.capacity);
        for _ in 0..n {
            self.slots.push(None);
        }
        self.capacity += n;
        self.decode_ext = n;
        n
    }

    /// Undo `grow_decode_ext`: drop every tail slot (frees its USM), remove its `key_to_slot` entry
    /// and free-list index, and restore `capacity`. Caller contract: the device is idle (`gpu.sync()`)
    /// and the call runs under the pool mutex. Slot ownership: a `Pending` slot is owned by an
    /// in-flight SSD read job outside the lock, so the shrink refuses (returns 0, pool unchanged)
    /// while any tail slot is `Pending`; the caller retries at the next prefill. Returns slots removed.
    pub fn shrink_decode_ext(&mut self) -> usize {
        let n = self.decode_ext;
        if n == 0 {
            return 0;
        }
        let new_cap = self.capacity - n;
        if self.slots[new_cap..self.capacity].iter().flatten().any(|s| s.state == SlotState::Pending) {
            return 0;
        }
        for i in new_cap..self.capacity {
            if let Some(s) = self.slots[i].take() {
                if self.key_to_slot.get(&(s.layer, s.expert_idx)) == Some(&i) {
                    self.key_to_slot.remove(&(s.layer, s.expert_idx));
                }
                // `s` drops here: `PoolSlot::drop` frees an owned USM buffer.
            }
        }
        self.slots.truncate(new_cap);
        self.free_list.lock().unwrap().retain(|&i| i < new_cap);
        self.capacity = new_cap;
        self.decode_ext = 0;
        n
    }

    /// Active decode-extension slot count (0 when not grown).
    pub fn decode_ext_slots(&self) -> usize {
        self.decode_ext
    }

    /// Bytes of one slot (`max_block_len`), used to convert freed scratch bytes into slots.
    pub fn slot_len_bytes(&self) -> usize {
        self.max_block_len
    }

    /// A slot that has never been written to (`self.slots[i].is_none()`) is
    /// implicitly `Free` but was never pushed onto `free_list` (there was no
    /// data to reclaim) — `HostSoaPool::new` only seeds `free_list` with the
    /// reserved indices. Used as the first fallback when `take_free_slot`
    /// finds the reserve empty, before resorting to evicting a real
    /// `Occupied` entry.
    fn take_never_used_slot(&self) -> Option<usize> {
        // Restricted to the base range only — the prefetch-dedicated slots
        // at [capacity, capacity+prefetch_reserve_capacity) start out
        // `None` too, but must never leak into the real-miss path (that
        // would defeat the dual-track separation for the pool's entire
        // lifetime, not just the cold-start window).
        self.slots[..self.capacity].iter().position(|s| s.is_none())
    }

    /// Cold-path scorer: among `Occupied` slots not touched in the current
    /// batch, return up to `n` slot indices with the lowest LFRU/LRU score
    /// (worst-first) — the ones the evict thread (or the synchronous
    /// fallback-evict path) should transfer back to `Free`. Never returns a
    /// `Free`/`Candidate` slot or a `None` (never-yet-used) slot — those are
    /// handled by `take_free_slot` already, not by scoring.
    /// `range` restricts the scan to a slot-index window — the main
    /// real-miss fallback and the background evict thread pass
    /// `0..self.capacity` (base pool only); the prefetch-dedicated fallback
    /// passes `self.capacity..self.slots.len()` (its own reserve only) so
    /// the two eviction domains never touch each other's slots.
    fn score_occupied_for_evict(&self, n: usize, range: std::ops::Range<usize>) -> Vec<usize> {
        let score_of = |e: &PoolSlot| -> f64 {
            if expert_ssd_store::ssd_pool_lfru_enabled() {
                let age = self.tick.saturating_sub(e.lru_tick) + 1;
                e.freq as f64 / age as f64
            } else {
                // Pure LRU: older lru_tick = lower score = evicted first.
                -(e.lru_tick as f64)
            }
        };
        let prefill_pins = self.tiers.as_ref().map(|t| &t.prefill_pins);
        if n == 1 {
            // Fast path: single-pass min, no Vec allocation or O(n log n)
            // sort. Production default is `ssd_pool_evict_batch() == 1`
            // (batch eviction found to trade victim quality for scan
            // frequency — see `ssd_pool_free_reserve` doc comment), so this
            // is the hot path on every real miss; byte-identical victim
            // choice to the general path below (first-encountered wins ties
            // in both).
            let mut best: Option<(usize, f64)> = None;
            for i in range.clone() {
                let Some(e) = self.slots[i].as_ref() else { continue };
                if e.state != SlotState::Occupied { continue; }
                if e.batch_tick == self.batch_tick { continue; }
                if prefill_pins.map_or(false, |p| p.is_pinned(i)) { continue; }
                let score = score_of(e);
                if best.map_or(true, |(_, bs)| score < bs) {
                    best = Some((i, score));
                }
            }
            return best.into_iter().map(|(i, _)| i).collect();
        }
        let mut candidates: Vec<(usize, f64)> = range.clone()
            .filter_map(|i| {
                let e = self.slots[i].as_ref()?;
                if e.state != SlotState::Occupied { return None; }
                if e.batch_tick == self.batch_tick { return None; } // touched this batch, skip
                if prefill_pins.map_or(false, |p| p.is_pinned(i)) { return None; } // pinned by a prefill assembly
                Some((i, score_of(e)))
            })
            .collect();
        candidates.sort_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap());
        candidates.truncate(n);
        candidates.into_iter().map(|(i, _)| i).collect()
    }

    /// Emit a `[ssd_pool_evict_trace]` line for `idx` (if
    /// `LAIATH_SSD_POOL_EVICT_TRACE=1`) BEFORE its `key_to_slot`/state gets
    /// mutated by the caller — used to correlate evicted (layer, expert)
    /// pairs against the miss trace for the batch-vs-reactive investigation.
    fn trace_evict(&self, idx: usize, source: &str) {
        if !expert_ssd_store::ssd_pool_evict_trace_enabled() { return; }
        if let Some(s) = self.slots[idx].as_ref() {
            let age = self.tick.saturating_sub(s.lru_tick) + 1;
            let score = s.freq as f64 / age as f64;
            eprintln!(
                "[ssd_pool_evict_trace] tick={} batch_tick={} layer={} expert={} freq={} lru_tick={} age={} score={:.4} source={}",
                self.tick, self.batch_tick, s.layer, s.expert_idx, s.freq, s.lru_tick, age, score, source
            );
        }
    }

    /// Emit a `[ssd_pool_miss_trace]` line for a real (non-prefetch) miss —
    /// paired with `trace_evict` to reconstruct, per (layer, expert) key, the
    /// gap between "this expert got evicted" and "this expert was needed
    /// again", without having to log every hit (O(expert_attempts) volume).
    fn trace_miss(&self, layer: usize, expert_idx: usize) {
        if !expert_ssd_store::ssd_pool_evict_trace_enabled() { return; }
        eprintln!(
            "[ssd_pool_miss_trace] tick={} batch_tick={} layer={} expert={}",
            self.tick, self.batch_tick, layer, expert_idx
        );
    }

    /// Transfer a slot to `Free`: remove its `key_to_slot` entry, mark it
    /// `Free` in place (USM buffer kept, not zeroed/freed — next writer
    /// overwrites it), and push its index onto `free_list`. Used by both the
    /// evict thread's batch reclaim and the guessed-wrong `Candidate`
    /// reclaim path.
    fn reclaim_slot_to_free(&mut self, idx: usize) {
        if let Some(s) = self.slots[idx].as_mut() {
            self.key_to_slot.remove(&(s.layer, s.expert_idx));
            s.state = SlotState::Free;
            s.loaded_planes = PlaneMask::none();
        }
        // Dual-track free lists: a slot's origin (base vs prefetch-dedicated)
        // is fixed by its index for the pool's lifetime, so reclaiming it
        // must return it to the SAME list it came from — otherwise the
        // dedicated prefetch reserve would leak into (or borrow from) the
        // main pool over time, defeating the "prefetch can't pollute the
        // main pool" separation.
        if idx >= self.capacity {
            self.prefetch_free_list.lock().unwrap().push_back(idx);
        } else {
            self.push_free_slot(idx);
        }
    }

    /// Tiered pool slot size `S` (bytes of one combined expert block slot).
    pub fn tier_slot_bytes(&self) -> usize {
        self.max_block_len
    }

    /// Prefill (plan §3.6b step 1): classify every expert of `layer` as VRAM-resident,
    /// host-resident or SSD, and PIN each resident slot under prefill ring `ring`
    /// (`0..PIN_RINGS`; the VRAM victim scan and host victim choice skip pinned slots of
    /// BOTH rings; a pinned host slot promoted by decode is held back until the ring's
    /// `release_prefill_pins`). Waits once for outstanding tier copies so host slots whose
    /// demotion D2H was in flight hold valid bytes. Does not touch ticks/freq (prefill must
    /// not perturb decode's eviction order). Errors if the pool is not tiered.
    pub fn snapshot_layer_sources(&mut self, layer: usize, ring: usize) -> Result<Vec<ExpertSource>, anyhow::Error> {
        if let Some(dt) = self.table.as_mut() {
            // Table mode (plan §3.5 "Prefill interaction"): the CURRENT table mapping of every key, pinned.
            // Every expert is VRAM- or host-resident, so there is no `Ssd` source and no copy to wait for
            // (a demoting key is still served from its VRAM slot; a promoting key from its host slot).
            anyhow::ensure!(ring < PIN_RINGS, "snapshot_layer_sources: ring {ring} >= {PIN_RINGS}");
            anyhow::ensure!(layer < dt.n_layers, "snapshot_layer_sources: layer {layer} >= {}", dt.n_layers);
            let mut out = Vec::with_capacity(dt.n_experts);
            for e in 0..dt.n_experts {
                let key = layer * dt.n_experts + e;
                let loc = dt.maint.source_of(key);
                let p = table_loc_ptr(dt.slab, dt.s, &dt.host_ptrs, loc) as *const u8;
                match loc {
                    Loc::Vram(d) => {
                        dt.vram_pins.pin_ring(ring, d);
                        out.push(ExpertSource::Vram(p));
                    }
                    Loc::Host(h) => {
                        dt.host_pins.pin_ring(ring, h);
                        dt.ring_host[ring].push(h);
                        out.push(ExpertSource::Host(p));
                    }
                }
            }
            return Ok(out);
        }
        let t = self.tiers.as_mut().ok_or_else(|| anyhow::anyhow!("snapshot_layer_sources: pool is not tiered"))?;
        anyhow::ensure!(ring < PIN_RINGS, "snapshot_layer_sources: ring {ring} >= {PIN_RINGS}");
        // Prefill is serialized per engine (laiath-engine state.rs) and a ring is released
        // before it is re-snapshotted: this ring may not still hold pins.
        debug_assert!(
            t.prefill_pins.ring_is_empty(ring) && t.host.ring_pins_empty(ring),
            "snapshot_layer_sources: ring {ring} pins not empty at snapshot start (ring not released)"
        );
        t.io.wait_copies()?;
        t.demoted_batch.clear();
        let mut out = Vec::with_capacity(self.n_experts);
        for e in 0..self.n_experts {
            let key = (layer, e);
            if let Some(&si) = self.key_to_slot.get(&key) {
                t.prefill_pins.pin_ring(ring, si);
                out.push(ExpertSource::Vram(self.slots[si].as_ref().unwrap().data as *const u8));
            } else if let Some(p) = t.host.lookup(key) {
                t.host.pin_key_ring(ring, key);
                out.push(ExpertSource::Host(p as *const u8));
            } else {
                out.push(ExpertSource::Ssd);
            }
        }
        Ok(out)
    }

    /// Prefill (plan §3.6b step 3): unpin everything ring `ring` pinned in
    /// `snapshot_layer_sources` (the other ring's pins stay) and insert the SSD-read
    /// experts `(expert_idx, block ptr of >= S bytes)` of `layer`
    /// into FREE host-tier slots only (never evicts; Q7). Keys that became VRAM- or
    /// host-resident meanwhile are skipped. Returns the number inserted. Safe to call
    /// with an empty list (error path: just unpin).
    pub fn release_prefill_pins(&mut self, layer: usize, ring: usize, ssd_read: &[(usize, *const u8)]) -> usize {
        let cpu_busy = self.table.is_some()
            && self.cpu.as_ref().map_or(false, |c| c.maint_check() == super::cpu_expert::MaintDecision::DeferBusy);
        if let Some(dt) = self.table.as_mut() {
            // Table mode: unpin the ring; a host slot whose free was deferred behind this pin is released
            // unless the other ring still pins it. No SSD reads exist (every expert is resident).
            if ring >= PIN_RINGS {
                return 0;
            }
            dt.vram_pins.unpin_ring(ring);
            dt.host_pins.unpin_ring(ring);
            if cpu_busy {
                // A CPU window is armed: no free-list change (`on_unpin`); `ring_host[ring]` is kept so the next
                // release of this ring performs it (plan §3.5 idle rule).
                return 0;
            }
            for h in std::mem::take(&mut dt.ring_host[ring]) {
                if !dt.host_pins.is_pinned(h) {
                    dt.maint.on_unpin(Loc::Host(h));
                }
            }
            debug_assert!(ssd_read.is_empty(), "table mode has no SSD-read experts (layer {layer})");
            return 0;
        }
        let Some(t) = self.tiers.as_mut() else { return 0 };
        if ring >= PIN_RINGS {
            return 0;
        }
        t.prefill_pins.unpin_ring(ring);
        t.host.release_ring_pins(ring);
        let mut inserted = 0;
        for &(e, src) in ssd_read {
            if self.key_to_slot.contains_key(&(layer, e)) {
                continue;
            }
            // SAFETY: `src` comes from the caller's SSD read buffers (slot_bytes long, outside
            // tier memory), per this function's existing contract.
            if unsafe { t.host.insert_if_free((layer, e), src) } {
                inserted += 1;
                // C-H-DUMP (RT-156): a prefill host-tier re-entry closes the key's episode as an SSD read.
                self.cpu_stream.close_episode(layer * self.n_experts + e, false);
            }
        }
        inserted
    }

    // -----------------------------------------------------------------------
    // Device-resident expert table (plan 10-10 §3.4/§3.5, WP-Db)
    // -----------------------------------------------------------------------

    /// True when the pool runs in table mode (every expert VRAM- or host-resident, no per-layer fetch).
    pub fn has_table(&self) -> bool {
        self.table.is_some()
    }

    /// qwen4exp 3-plane table: device pointer of the key->slot-pointer table (`layer * n_experts + e`,
    /// u64 per key) and the byte offsets of gate/up/down inside a slot of `layer`. `None` when the table
    /// is off, `layer` is out of range, or the layer has not 3 planes.
    pub fn table_planes_dev(&self, layer: usize) -> Option<(u64, [u64; 3])> {
        let t = self.table.as_ref()?;
        let lp = t.layer_planes.get(layer)?;
        (lp.n_planes == 3).then(|| (t.table as u64, [lp.offs[0], lp.offs[1], lp.offs[2]]))
    }

    /// Per-layer plane offsets from the SSD store headers; `Err` when any layer is missing from the store
    /// or off the `ssd_multi` dtype path (gate/up dtype 12, down in {12,13,14,8}).
    fn table_layer_planes(&self) -> anyhow::Result<Vec<LayerPlanes>> {
        let mut v = Vec::with_capacity(self.n_layers);
        if let ColdSource::Shard(src) = &self.cold {
            // qwen4exp: native AOS gate|up|down record, three planes (dtype gate is the caller's).
            for l in 0..self.n_layers {
                let lay = src.layout(l).ok_or_else(|| anyhow::anyhow!("layer {l} has no routed expert tensors"))?;
                anyhow::ensure!(lay.block_len() <= self.max_block_len, "layer {l}: block > slot size");
                let (offs, n_planes) = super::expert_table::qwen4exp_plane_offsets(lay.lens[0], lay.lens[1]);
                v.push(LayerPlanes { offs, n_planes, down_dtype: lay.dtypes[2] });
            }
            return Ok(v);
        }
        for l in 0..self.n_layers {
            let (_, hdr) = self
                .open_files
                .get(&l)
                .ok_or_else(|| anyhow::anyhow!("layer {l} is not in the SSD store"))?;
            anyhow::ensure!(hdr.gate_dtype == 12 && hdr.up_dtype == 12, "layer {l}: gate/up dtype != 12");
            anyhow::ensure!(matches!(hdr.down_dtype, 12 | 13 | 14 | 8), "layer {l}: down dtype {}", hdr.down_dtype);
            anyhow::ensure!(hdr.n_experts as usize == self.n_experts, "layer {l}: n_experts mismatch");
            anyhow::ensure!(hdr.padded_block_len as usize <= self.max_block_len, "layer {l}: block > slot size");
            let (offs, n_planes) = expert_plane_offsets(
                hdr.gate_record_len as usize,
                hdr.up_record_len as usize,
                hdr.down_record_len as usize,
                hdr.down_dtype,
            )?;
            v.push(LayerPlanes { offs, n_planes, down_dtype: hdr.down_dtype });
        }
        Ok(v)
    }

    /// Activate the device-resident expert table (plan §3.4 "Activation"): preconditions, init fill, log.
    /// On any `Off` the pool stays on today's per-layer path (`[moe_tiers] table off reason=<..>`).
    pub fn init_table(&mut self, o: &TableInitOpts) -> TableMode {
        let mode = self.init_table_inner(o);
        if let TableMode::Off(r) = mode {
            eprintln!("[moe_tiers] table off reason={r}");
        }
        mode
    }

    fn init_table_inner(&mut self, o: &TableInitOpts) -> TableMode {
        if self.tiers.is_none() {
            return TableMode::Off("coverage");
        }
        if !o.env_enabled {
            return TableMode::Off("env");
        }
        let planes = match self.table_layer_planes() {
            Ok(p) if o.weights_dtype_ok => p,
            Ok(_) => return TableMode::Off("dtype"),
            Err(e) => {
                eprintln!("[moe_tiers] table precondition: {e:#}");
                return TableMode::Off("dtype");
            }
        };
        if !matches!(o.mtp_moe, "none" | "resident" | "table") {
            return TableMode::Off("mtp");
        }
        if !o.host_budget_ok {
            return TableMode::Off("host_budget");
        }
        let mut built: Option<DeviceTable> = None;
        let mode = table_init_decision(true, o.coverage_full, || match self.build_table(o, planes) {
            Ok(t) => {
                built = Some(t);
                Ok(())
            }
            Err(e) => {
                eprintln!("[moe_tiers] table fill error: {e:#}");
                Err(e)
            }
        });
        if mode == TableMode::On {
            self.table = built;
        }
        mode
    }

    /// Claim host slots, allocate the device table, fill every expert (SSD -> VRAM slot / host slot).
    fn build_table(&mut self, o: &TableInitOpts, layer_planes: Vec<LayerPlanes>) -> anyhow::Result<DeviceTable> {
        let t0 = std::time::Instant::now();
        let (nl, ne, s) = (self.n_layers, self.n_experts, self.max_block_len);
        let keys = nl * ne;
        let n_vram = self.capacity.min(keys);
        let n_host_keys = keys - n_vram;
        let (slab, verify) = {
            let t = self.tiers.as_ref().unwrap();
            (t.slab, t.verify)
        };
        // 1. claim host slots (pinned, aligned) from the host tier; they stay `Staging` (owned by the table).
        let mut host_ptrs: Vec<*mut u8> = Vec::new();
        {
            let t = self.tiers.as_mut().unwrap();
            for _ in 0..o.host_slots {
                match t.host.take_staging(&mut *t.io) {
                    Ok(p) => host_ptrs.push(p),
                    Err(_) => break,
                }
            }
        }
        let mut table: *mut u64 = std::ptr::null_mut();
        let mut hits: *mut u32 = std::ptr::null_mut();
        let mut cnt: *mut u32 = std::ptr::null_mut();
        let res: anyhow::Result<(TableMaint, u64)> = (|| {
            anyhow::ensure!(
                host_ptrs.len() >= n_host_keys,
                "host tier claimed {} slots < {} needed (coverage)",
                host_ptrs.len(),
                n_host_keys
            );
            let cfg = TableMaintCfg {
                promote_max: expert_ssd_store::table_promote_max(),
                maint_every: o.maint_every as u64,
                lfru: expert_ssd_store::ssd_pool_lfru_enabled(),
            };
            let maint = match expert_ssd_store::table_profile_path() {
                None => TableMaint::try_new(nl, ne, n_vram, host_ptrs.len(), cfg)?,
                Some(p) => match super::expert_table::load_table_profile(std::path::Path::new(p), nl, ne) {
                    Ok((counts, steps)) => {
                        let m = TableMaint::try_new_profiled(nl, ne, n_vram, host_ptrs.len(), cfg, Some((&counts, steps)))?;
                        eprintln!(
                            "[moe_tiers] table profile path={p} keys={} steps={steps} hits={} vram_keys={n_vram} changed={}",
                            counts.len(),
                            counts.iter().sum::<u64>(),
                            m.profile_changed()
                        );
                        m
                    }
                    Err(e) => {
                        eprintln!("[moe_tiers] table profile ignored: {e}");
                        TableMaint::try_new(nl, ne, n_vram, host_ptrs.len(), cfg)?
                    }
                },
            };
            table = raw_malloc_device_only(keys * 8) as *mut u64;
            hits = raw_malloc_device_only(keys * 4) as *mut u32;
            cnt = raw_malloc_device_only(nl * 2 * 4) as *mut u32;
            anyhow::ensure!(!table.is_null() && !hits.is_null() && !cnt.is_null(), "device table alloc failed");
            let zeros = vec![0u32; nl * 2];
            let rc = laiath_kernels::gpu::raw_memcpy_h2d(cnt as *mut u8, zeros.as_ptr() as *const u8, nl * 2 * 4);
            anyhow::ensure!(rc == 0, "table counters zero failed (rc={rc})");
            let shard = match &self.cold {
                ColdSource::Shard(src) => Some(src.as_ref()),
                ColdSource::Store(_) => None,
            };
            let ssd_bytes = fill_table(
                &mut self.open_files, shard, &maint.initial_placement(), nl, ne, s, slab, &host_ptrs, table, hits,
            )?;
            Ok((maint, ssd_bytes))
        })();
        let (maint, ssd_bytes) = match res {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: plain FFI sync; nothing of this table is referenced by a kernel yet, but the
                // fill's H2D copies may still be in flight.
                unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
                if !table.is_null() {
                    raw_free_tracked(table as *mut u8, keys * 8);
                }
                if !hits.is_null() {
                    raw_free_tracked(hits as *mut u8, keys * 4);
                }
                if !cnt.is_null() {
                    raw_free_tracked(cnt as *mut u8, nl * 2 * 4);
                }
                let t = self.tiers.as_mut().unwrap();
                for p in host_ptrs {
                    let _ = t.host.release_staging(p);
                }
                return Err(e);
            }
        };
        // WP-H (plan §3.3/§3.7): the staging ring + overlay words; an allocation failure serves without prefetch.
        let (overlay, pf_source) = if expert_ssd_store::table_prefetch_enabled() {
            match super::expert_prefetch::PrefetchOverlay::try_new(super::expert_prefetch::PREFETCH_P, s) {
                Ok(ov) => (Some(ov), expert_ssd_store::table_prefetch_source()),
                Err(e) if e.downcast_ref::<super::expert_prefetch::NoCopyEngine>().is_some() => {
                    eprintln!("[moe_tiers] table prefetch off reason=no_copy_engine");
                    (None, "no_copy_engine")
                }
                Err(e) => {
                    eprintln!("[moe_tiers] prefetch overlay: {e:#}");
                    (None, "alloc")
                }
            }
        } else {
            (None, expert_ssd_store::table_prefetch_source())
        };
        let dt = DeviceTable {
            n_layers: nl,
            n_experts: ne,
            n_vram,
            table,
            hits,
            ptrs: std::ptr::null_mut(),
            ptrs_cap: 0,
            slab,
            s,
            host_ptrs,
            layer_planes,
            maint,
            maint_every: o.maint_every as u64,
            vram_pins: PinSet::default(),
            host_pins: PinSet::default(),
            ring_host: Default::default(),
            last_layer: None,
            copy: SyclTierIo::new(),
            verify,
            prev_hits: vec![0; keys],
            round_prev: Vec::new(),
            win_last_swaps: (Vec::new(), Vec::new()),
            vram_reads: 0,
            host_reads: 0,
            host_reads_layer: vec![0; nl],
            win_last_step: 0,
            win_last_moves: (0, 0),
            t_init: t0,
            shadow_checks: 0,
            shadow_mismatch: 0,
            maint_us: Vec::new(),
            maint_block_us: Vec::new(),
            last_logged_step: 0,
            seed_heat_seen: vec![0; keys],
            vram_lo: slab as u64,
            vram_hi: slab as u64 + (self.capacity * s) as u64,
            cnt,
            prev_cnt: vec![0; nl * 2],
            subs_total: 0,
            host_demand_total: 0,
            predictor: super::expert_prefetch::Predictor::new(),
            probe: expert_ssd_store::table_prefetch_probe().then(super::expert_prefetch::ProbeAcc::new),
            probe_last: None,
            pred_last: None,
            pred_stats: Default::default(),
            overlay,
            pf_patch_verify: [0; 3],
            pf_slot_verify: [0; 2],
            pf_dev_verify: [0; 2],
            pf_diag: expert_ssd_store::table_pf_diag(),
            pf_ablate: expert_ssd_store::table_pf_ablate().0,
            pf_diag_tokens: 0,
            pf_diag_req: 0,
            pf_diag_prev: Default::default(),
            mp: MaintPending::default(),
            hits_snapshot: None,
            pre_us: 0,
            q4e_smoe: false,
            #[cfg(test)]
            smoe_check: None,
            #[cfg(test)]
            freeze_residency: false,
            #[cfg(test)]
            max_alpha_override: None,
            #[cfg(test)]
            pf_suspend: false,
            #[cfg(test)]
            pf_ring_t12: None,
        };
        eprintln!(
            "[moe_tiers] table init entries={keys} vram={n_vram} host={n_host_keys} ssd_bytes={ssd_bytes} fill_ms={} table_bytes={} mtp_moe={}",
            t0.elapsed().as_millis(),
            keys * 12,
            o.mtp_moe,
        );
        // plan §3.8 / DA-5: one init line for both states (`slots=2P` even when off).
        expert_ssd_store::set_table_prefetch_enabled(dt.overlay.is_some());
        let (copy, tier_engine) = dt.overlay.as_ref().map_or(("none", "none"), |o| ("bcs", o.tier_engine()));
        eprintln!(
            "[moe_tiers] table prefetch {} p={} slots={} slot_bytes={s} source={pf_source} copy={copy} tier_engine={tier_engine}",
            if dt.overlay.is_some() { "on" } else { "off" },
            super::expert_prefetch::PREFETCH_P,
            2 * super::expert_prefetch::PREFETCH_P,
        );
        if dt.overlay.is_some() {
            eprintln!("[moe_tiers] table prefetch diag={}", dt.pf_diag as u8);
            eprintln!("{}", super::expert_prefetch::pf_ablate_echo(dt.pf_ablate, expert_ssd_store::table_pf_ablate().1.as_deref()));
        }
        Ok(dt)
    }

    /// Maintenance (plan §3.5): called under the pool lock at the first streamed MoE layer of every
    /// decode/verify forward (`layer_idx` <= the previous call's layer marks a new forward).
    pub fn table_maintain(&mut self, layer_idx: usize) -> anyhow::Result<()> {
        // WP-S1q78: a post still owed by an earlier overlapped `pre` (an earlier request, or a non-MTP forward) runs
        // serially first. Never pending (and no work) while the knob is off.
        if maint_overlap_on() {
            self.table_maintain_flush()?;
        }
        // WP-S1q42 (diag only): host time of the maintenance step, read by the MTP round line. No clock read unless
        // `arm_tier_timing` ran (a diagnostics build with `LAIATH_Q4E_ROUND_HITS=1`).
        if !(laiath_diag::ENABLED && TIER_TIMING.load(std::sync::atomic::Ordering::Relaxed)) {
            return self.table_maintain_step(layer_idx);
        }
        let t0 = std::time::Instant::now();
        let r = self.table_maintain_step(layer_idx);
        TIER_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        r
    }

    fn table_maintain_step(&mut self, layer_idx: usize) -> anyhow::Result<()> {
        let cpu = self.cpu.clone();
        let Some(dt) = self.table.as_mut() else { return Ok(()) };
        let new_forward = dt.last_layer.map_or(true, |l| layer_idx <= l);
        dt.last_layer = Some(layer_idx);
        if !new_forward {
            return Ok(());
        }
        // Plan §3.4: older overlay tags stop matching from this forward on.
        if let Some(ov) = dt.overlay.as_mut() {
            ov.new_forward();
        }
        // Idle rule (plan §3.5, DA-3): while a CPU window is armed no `maint.*` / free-list / table-pointer change.
        if let Some(c) = &cpu {
            if c.maint_check() == super::cpu_expert::MaintDecision::DeferBusy {
                return Ok(());
            }
        }
        let state_before = cpu.as_ref().map_or(false, |c| c.policy_latched());
        let t0 = std::time::Instant::now();
        let keys = dt.maint.n_keys();
        let scan_due = (dt.maint.counters().steps + 1) % dt.maint_every.max(1) == 0;
        #[cfg(test)]
        let frozen = dt.freeze_residency;
        #[cfg(test)]
        let want_vram = scan_due || frozen;
        #[cfg(not(test))]
        let want_vram = scan_due;
        let is_vram: Vec<bool> = if want_vram {
            (0..keys).map(|k| matches!(dt.maint.source_of(k), Loc::Vram(_))).collect()
        } else {
            Vec::new()
        };
        let syncs_before = dt.maint.counters().syncs;
        let DeviceTable {
            maint, vram_pins, host_pins, host_ptrs, copy, prev_hits, table, hits, slab, s, n_experts, verify,
            vram_reads, host_reads, shadow_checks, shadow_mismatch, maint_us, maint_block_us, last_logged_step,
            cnt, prev_cnt, subs_total, host_demand_total, n_layers, host_reads_layer, win_last_step, win_last_moves, t_init,
            win_last_swaps, ..
        } = dt;
        let (vp, hp) = (&*vram_pins, &*host_pins);
        let pins = |loc: Loc| match loc {
            Loc::Vram(d) => vp.is_pinned(d),
            Loc::Host(h) => hp.is_pinned(h),
        };
        let mut io = SyclTableIo {
            table: *table,
            hits: *hits,
            slab: *slab,
            s: *s,
            host_ptrs: host_ptrs.as_slice(),
            n_experts: *n_experts,
            copy,
            verify: *verify,
            files: &mut self.open_files,
            shard: match &self.cold {
                ColdSource::Shard(src) => Some(src.as_ref()),
                ColdSource::Store(_) => None,
            },
            prev_hits,
            is_vram,
            vram_reads: 0,
            host_reads: 0,
            host_layer: host_reads_layer.as_mut_slice(),
            h2d_submitted: 0,
            blocked_us: 0,
            hits_snapshot: None,
            drained: false,
        };
        // WP-S1q35f (test only): a frozen residency still syncs, scans the hit counters and folds them
        // (host_reads / vram_reads advance) but applies no promotion or demotion (V27 reads a fixed residency).
        #[cfg(test)]
        let r = if frozen {
            io.device_sync();
            let mut cur = vec![0u32; keys];
            let _ = io.read_hits(&mut cur);
            Ok(())
        } else {
            maint.step(&mut io, &pins)
        };
        #[cfg(not(test))]
        let r = maint.step(&mut io, &pins);
        let blocked_us = io.blocked_us;
        *vram_reads += io.vram_reads;
        *host_reads += io.host_reads;
        let submitted_h2d = io.h2d_submitted > 0;
        let did_sync = maint.counters().syncs > syncs_before;
        #[cfg(test)]
        let did_sync = did_sync || frozen;
        // Policy feed (plan §3.4): scan steps only; q from the read_hits deltas of this interval (phase A).
        if did_sync && scan_due {
            if let Some(c) = &cpu {
                // A change is latched here and applied at the forward boundary below.
                let _ = c.policy_evaluate(io.host_reads, io.vram_reads);
            }
        }
        if did_sync {
            // The step's device sync ordered every earlier resolve: fold the per-layer smoe counters in.
            let mut now = vec![0u32; *n_layers * 2];
            let rc = laiath_kernels::gpu::raw_memcpy_d2h(now.as_mut_ptr() as *mut u8, *cnt as *const u8, now.len() * 4);
            if rc == 0 {
                let (mut ds, mut dh) = (0u64, 0u64);
                for (i, (n, p)) in now.iter().zip(prev_cnt.iter_mut()).enumerate() {
                    let d = n.wrapping_sub(*p) as u64;
                    if i < *n_layers {
                        ds += d
                    } else {
                        dh += d
                    }
                    *p = *n;
                }
                *subs_total += ds;
                *host_demand_total += dh;
                self.smoe_subs.fetch_add(ds, Ordering::Relaxed);
                self.host_demand.fetch_add(dh, Ordering::Relaxed);
                expert_ssd_store::add_table_smoe_counts(ds, dh);
            }
        }
        if *verify && did_sync {
            // RT-02 shadow check: the device table (after the step's applies, in-order queue) must equal
            // the host state machine's mapping for every key.
            let mut got = vec![0u64; keys];
            let rc = laiath_kernels::gpu::raw_memcpy_d2h(got.as_mut_ptr() as *mut u8, *table as *const u8, keys * 8);
            if rc == 0 {
                *shadow_checks += 1;
                for k in 0..keys {
                    let want = table_loc_ptr(*slab, *s, host_ptrs.as_slice(), maint.source_of(k)) as u64;
                    if got[k] != want {
                        *shadow_mismatch += 1;
                    }
                }
            }
        }
        if did_sync {
            if maint_us.len() >= 1024 {
                maint_us.remove(0);
            }
            maint_us.push(t0.elapsed().as_micros().min(u32::MAX as u128) as u32);
            if maint_block_us.len() >= 1024 {
                maint_block_us.remove(0);
            }
            maint_block_us.push(blocked_us.min(u32::MAX as u64) as u32);
        }
        let steps = maint.counters().steps;
        let log_now = steps % 500 == 0 && steps != *last_logged_step;
        if log_now {
            *last_logged_step = steps;
        }
        if scan_due && expert_ssd_store::ssd_pool_stats_enabled() {
            let t_us = t_init.elapsed().as_micros().min(u64::MAX as u128) as u64;
            let trace_ns = laiath_kernels::trace::now_ns();
            let cn = maint.counters();
            let moves = window_moves(win_last_moves, cn.promotions, cn.demotions);
            eprintln!(
                "{}",
                host_reads_window_line(steps, t_us, trace_ns, steps - *win_last_step, moves, host_reads_layer.as_mut_slice())
            );
            *win_last_step = steps;
            if laiath_diag::ENABLED {
                eprintln!("{}", swaps_by_layer_line(&format!("step={steps}"), win_last_swaps, maint.layer_swaps()));
            }
        }
        if log_now {
            eprintln!("{}", self.table.as_ref().unwrap().stats_line());
        }
        if let Some(c) = &cpu {
            // Drain (plan §3.5, D19/D20): the step's async promotee H2Ds must not overlap this forward's CPU windows.
            let state_latched = c.policy_latched();
            let drain = super::cpu_expert::drain_decision(submitted_h2d, state_before, state_latched, c.diag());
            if drain {
                let rc = raw_copy_queue_wait_tiers();
                c.record_drain();
                if rc != 0 {
                    c.latch_off("drain_failed");
                }
            }
            // nodrain A/B: windows of this forward start while the tier copies are still in flight.
            self.tier_copy_in_flight = submitted_h2d && !drain;
            if self.tier_copy_in_flight && state_latched {
                c.record_maint_overlap();
            }
            let (steps, folds) = (self.table.as_ref().map_or(0, |t| t.maint.counters().steps), self.table.as_ref().map_or(0, |t| t.maint.counters().syncs));
            if let Some(line) = c.forward_boundary(folds, steps) {
                eprintln!("{line}");
            }
        }
        r
    }

    /// WP-S1q78: first half of the overlapped maintenance, at the verify drained point (qwen4exp MTP verify only,
    /// knob on). Does what `table_maintain_step` does before `maint.step` and keeps the in-order-queue D2Hs (hits
    /// snapshot, smoe counters) here: in `post` they would wait behind the draft chain. The rest runs in
    /// [`Self::table_maintain_post`]. With CPU experts armed, q4e SMOE latched or the table prefetch overlay armed
    /// (`maint_overlap_fallback`) it runs the serial step instead.
    pub fn table_maintain_pre(&mut self, layer_idx: usize) -> anyhow::Result<()> {
        self.table_maintain_flush()?;
        if !(laiath_diag::ENABLED && TIER_TIMING.load(std::sync::atomic::Ordering::Relaxed)) {
            return self.table_maintain_pre_inner(layer_idx);
        }
        let t0 = std::time::Instant::now();
        let r = self.table_maintain_pre_inner(layer_idx);
        TIER_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        r
    }

    fn table_maintain_pre_inner(&mut self, layer_idx: usize) -> anyhow::Result<()> {
        let (smoe, prefetch) = self.table.as_ref().map_or((false, false), |dt| (dt.q4e_smoe, dt.overlay.is_some()));
        if let Some(reason) = maint_overlap_fallback(self.cpu.is_some(), smoe, prefetch) {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                eprintln!("q4e maint_overlap fallback reason={reason}");
            }
            return self.table_maintain_step(layer_idx);
        }
        let Some(dt) = self.table.as_mut() else { return Ok(()) };
        let new_forward = dt.last_layer.map_or(true, |l| layer_idx <= l);
        dt.last_layer = Some(layer_idx);
        if !new_forward {
            return Ok(());
        }
        if let Some(ov) = dt.overlay.as_mut() {
            ov.new_forward();
        }
        let t0 = std::time::Instant::now();
        dt.hits_snapshot = None;
        if dt.maint.will_run() {
            let keys = dt.maint.n_keys();
            let scan_due = (dt.maint.counters().steps + 1) % dt.maint_every.max(1) == 0;
            if scan_due {
                // A failed copy leaves no snapshot: `post` then reads the device itself and `step` handles the error.
                let mut snap = vec![0u32; keys];
                let rc = laiath_kernels::gpu::raw_memcpy_d2h(snap.as_mut_ptr() as *mut u8, dt.hits as *const u8, keys * 4);
                if rc == 0 {
                    dt.hits_snapshot = Some(snap);
                }
            }
            // Same fold as `table_maintain_step` (`did_sync` branch): the applies that precede it there do not write
            // the counters, so the values equal the serial ones.
            let n_layers = dt.n_layers;
            let mut now = vec![0u32; n_layers * 2];
            let rc = laiath_kernels::gpu::raw_memcpy_d2h(now.as_mut_ptr() as *mut u8, dt.cnt as *const u8, now.len() * 4);
            if rc == 0 {
                let (mut ds, mut dh) = (0u64, 0u64);
                for (i, (n, p)) in now.iter().zip(dt.prev_cnt.iter_mut()).enumerate() {
                    let d = n.wrapping_sub(*p) as u64;
                    if i < n_layers {
                        ds += d
                    } else {
                        dh += d
                    }
                    *p = *n;
                }
                dt.subs_total += ds;
                dt.host_demand_total += dh;
                self.smoe_subs.fetch_add(ds, Ordering::Relaxed);
                self.host_demand.fetch_add(dh, Ordering::Relaxed);
                expert_ssd_store::add_table_smoe_counts(ds, dh);
            }
        }
        dt.pre_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
        dt.mp.pre();
        Ok(())
    }

    /// WP-S1q78: second half of the overlapped maintenance, after the next draft chain was submitted and before its
    /// readback. `drained == true`: the queue was retired by the verify argmax readback, so the step's sync is skipped
    /// (the prefetch drain stays). `drained == false` is today's `device_sync`. No-op when no post is pending.
    pub fn table_maintain_post(&mut self, drained: bool) -> anyhow::Result<()> {
        self.table_maintain_post_kind(if drained { PostKind::Drained } else { PostKind::Flush })
    }

    /// WP-S1q78 contract 6: run a pending post serially (full `device_sync`), counted in `maint_post_flush`.
    pub fn table_maintain_flush(&mut self) -> anyhow::Result<()> {
        self.table_maintain_post_kind(PostKind::Flush)
    }

    /// WP-S1q78 contract 5: a draft error right after its `laiath_gpu_sync`: run the pending post with a full
    /// `device_sync`, counted in `maint_post_err`. There is no discard path.
    pub fn table_maintain_post_err(&mut self) -> anyhow::Result<()> {
        self.table_maintain_post_kind(PostKind::Err)
    }

    /// Test accessor: a `pre` ran and its post is still owed.
    #[cfg(test)]
    pub(crate) fn maint_post_pending(&self) -> bool {
        self.table.as_ref().map_or(false, |t| t.mp.pending)
    }

    /// Test accessor: `(maint_pres, maint_posts, maint_post_flush, maint_post_err)`.
    #[cfg(test)]
    pub(crate) fn maint_post_counts(&self) -> (u64, u64, u64, u64) {
        self.table.as_ref().map_or((0, 0, 0, 0), |t| (t.mp.pres, t.mp.posts, t.mp.flushes, t.mp.errs))
    }

    /// Test accessor: maintenance steps counted by `TableMaint` (one per `maint.step`).
    #[cfg(test)]
    pub(crate) fn maint_steps(&self) -> u64 {
        self.table.as_ref().map_or(0, |t| t.maint.counters().steps)
    }

    fn table_maintain_post_kind(&mut self, kind: PostKind) -> anyhow::Result<()> {
        let Some(dt) = self.table.as_mut() else { return Ok(()) };
        if !dt.mp.consume(kind) {
            return Ok(());
        }
        let timed = laiath_diag::ENABLED && TIER_TIMING.load(std::sync::atomic::Ordering::Relaxed);
        let t0 = timed.then(std::time::Instant::now);
        let r = self.table_maintain_post_inner(kind == PostKind::Drained);
        if let Some(t0) = t0 {
            TIER_POST_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        r
    }

    /// The part of `table_maintain_step` from `is_vram` on, for a CPU-expert-free pool (`pre` falls back to the
    /// serial step otherwise): `SyclTableIo` carries the `pre` hits snapshot and the `drained` flag; the smoe counter
    /// fold already ran in `pre`.
    fn table_maintain_post_inner(&mut self, drained: bool) -> anyhow::Result<()> {
        let Some(dt) = self.table.as_mut() else { return Ok(()) };
        let t0 = std::time::Instant::now();
        let pre_us = dt.pre_us;
        let hits_snapshot = dt.hits_snapshot.take();
        let keys = dt.maint.n_keys();
        let scan_due = (dt.maint.counters().steps + 1) % dt.maint_every.max(1) == 0;
        let is_vram: Vec<bool> = if scan_due {
            (0..keys).map(|k| matches!(dt.maint.source_of(k), Loc::Vram(_))).collect()
        } else {
            Vec::new()
        };
        let syncs_before = dt.maint.counters().syncs;
        let DeviceTable {
            maint, vram_pins, host_pins, host_ptrs, copy, prev_hits, table, hits, slab, s, n_experts, verify,
            vram_reads, host_reads, shadow_checks, shadow_mismatch, maint_us, maint_block_us, last_logged_step,
            t_init, host_reads_layer, win_last_step, win_last_moves, win_last_swaps, ..
        } = dt;
        let (vp, hp) = (&*vram_pins, &*host_pins);
        let pins = |loc: Loc| match loc {
            Loc::Vram(d) => vp.is_pinned(d),
            Loc::Host(h) => hp.is_pinned(h),
        };
        let mut io = SyclTableIo {
            table: *table,
            hits: *hits,
            slab: *slab,
            s: *s,
            host_ptrs: host_ptrs.as_slice(),
            n_experts: *n_experts,
            copy,
            verify: *verify,
            files: &mut self.open_files,
            shard: match &self.cold {
                ColdSource::Shard(src) => Some(src.as_ref()),
                ColdSource::Store(_) => None,
            },
            prev_hits,
            is_vram,
            vram_reads: 0,
            host_reads: 0,
            host_layer: host_reads_layer.as_mut_slice(),
            h2d_submitted: 0,
            blocked_us: 0,
            hits_snapshot,
            drained,
        };
        let r = maint.step(&mut io, &pins);
        let blocked_us = io.blocked_us;
        *vram_reads += io.vram_reads;
        *host_reads += io.host_reads;
        let did_sync = maint.counters().syncs > syncs_before;
        if *verify && did_sync {
            // RT-02 shadow check (blocks behind the draft chain: diag only, allowed).
            let mut got = vec![0u64; keys];
            let rc = laiath_kernels::gpu::raw_memcpy_d2h(got.as_mut_ptr() as *mut u8, *table as *const u8, keys * 8);
            if rc == 0 {
                *shadow_checks += 1;
                for k in 0..keys {
                    let want = table_loc_ptr(*slab, *s, host_ptrs.as_slice(), maint.source_of(k)) as u64;
                    if got[k] != want {
                        *shadow_mismatch += 1;
                    }
                }
            }
        }
        if did_sync {
            if maint_us.len() >= 1024 {
                maint_us.remove(0);
            }
            let total_us = pre_us.saturating_add(t0.elapsed().as_micros().min(u64::MAX as u128) as u64);
            maint_us.push(total_us.min(u32::MAX as u64) as u32);
            if maint_block_us.len() >= 1024 {
                maint_block_us.remove(0);
            }
            maint_block_us.push(blocked_us.min(u32::MAX as u64) as u32);
        }
        let steps = maint.counters().steps;
        let log_now = steps % 500 == 0 && steps != *last_logged_step;
        if log_now {
            *last_logged_step = steps;
        }
        if scan_due && expert_ssd_store::ssd_pool_stats_enabled() {
            let t_us = t_init.elapsed().as_micros().min(u64::MAX as u128) as u64;
            let trace_ns = laiath_kernels::trace::now_ns();
            let cn = maint.counters();
            let moves = window_moves(win_last_moves, cn.promotions, cn.demotions);
            eprintln!(
                "{}",
                host_reads_window_line(steps, t_us, trace_ns, steps - *win_last_step, moves, host_reads_layer.as_mut_slice())
            );
            *win_last_step = steps;
            if laiath_diag::ENABLED {
                eprintln!("{}", swaps_by_layer_line(&format!("step={steps}"), win_last_swaps, maint.layer_swaps()));
            }
        }
        if log_now {
            eprintln!("{}", self.table.as_ref().unwrap().stats_line());
        }
        r
    }

    /// Plan §C3 / WP-E2a `begin`: `(vram_lo, vram_hi, ring_lo, ring_hi)` of the device table. The ring is the prefetch
    /// overlay's staging ring (`2P x slot_bytes`), `0/0` when prefetch is off; all zero without a table.
    pub fn cpu_export_ranges(&self) -> (u64, u64, u64, u64) {
        let Some(dt) = self.table.as_ref() else { return (0, 0, 0, 0) };
        let (ring_lo, ring_hi) = match dt.overlay.as_ref() {
            Some(ov) => {
                let lo = ov.slots_ptr() as u64;
                (lo, lo + (2 * ov.p() * ov.slot_bytes()) as u64)
            }
            None => (0, 0),
        };
        (dt.vram_lo, dt.vram_hi, ring_lo, ring_hi)
    }

    /// Install the CPU-expert guard/policy (once, at table activation).
    pub fn set_cpu_expert(&mut self, cpu: Arc<super::cpu_expert::CpuExpert>) {
        self.cpu = Some(cpu);
    }

    /// WP-S1q35f: latch `LAIATH_Q4E_SMOE=1` into the table state (once, at table activation).
    pub fn set_q4e_smoe(&mut self, on: bool) {
        if let Some(dt) = self.table.as_mut() {
            dt.q4e_smoe = on;
        }
    }

    /// The latched q4e SMOE flag (false without a table).
    pub fn q4e_smoe(&self) -> bool {
        self.table.as_ref().is_some_and(|dt| dt.q4e_smoe)
    }

    /// Test only: install the V27 stride-check accumulator (`expect_rr[L]` per layer, set by the test).
    #[cfg(test)]
    pub fn set_smoe_check_for_test(&mut self, expect_rr: Vec<usize>) {
        if let Some(dt) = self.table.as_mut() {
            dt.smoe_check = Some(SmoeCheck { expect_rr, ..Default::default() });
        }
    }

    /// Test only: the accumulator so far.
    #[cfg(test)]
    pub fn smoe_check_for_test(&self) -> Option<SmoeCheck> {
        self.table.as_ref().and_then(|dt| dt.smoe_check.clone())
    }

    /// Test only: freeze residency (maintenance syncs and folds, applies no promotion or demotion).
    #[cfg(test)]
    pub fn set_freeze_residency_for_test(&mut self, on: bool) {
        if let Some(dt) = self.table.as_mut() {
            dt.freeze_residency = on;
        }
    }

    /// WP-S1q35c: the table is present, its prefetch overlay is live and (cfg(test) only) not suspended. Read by the
    /// q4e MoE arms only when the prefetch flag is on (DA-105).
    pub(crate) fn table_prefetch_live(&self) -> bool {
        let Some(dt) = self.table.as_ref() else { return false };
        #[cfg(test)]
        {
            if dt.pf_suspend {
                return false;
            }
        }
        dt.overlay.as_ref().is_some_and(|o| o.live())
    }

    /// Test only (V26): per-pool prefetch off switch; true makes `table_prefetch_live()` false (no predict/stage/patch).
    #[cfg(test)]
    pub fn set_table_prefetch_suspend_for_test(&mut self, on: bool) {
        if let Some(dt) = self.table.as_mut() {
            dt.pf_suspend = on;
        }
    }

    /// Test only (V26): fold the overlay counters, then the cumulative `[issued, useful, late, wasted]`
    /// (`[0; 4]` without an overlay).
    #[cfg(test)]
    pub fn table_pf_totals_for_test(&mut self) -> [u64; 4] {
        let Some(ov) = self.table.as_mut().and_then(|dt| dt.overlay.as_mut()) else { return [0; 4] };
        let _ = ov.fold_counters();
        ov.totals()
    }

    /// Test only (V26): `Some(k)` starts the ring_t12 accumulator (count 0), `None` turns it off.
    #[cfg(test)]
    pub fn set_table_pf_ring_t12_for_test(&mut self, k: Option<usize>) {
        if let Some(dt) = self.table.as_mut() {
            dt.pf_ring_t12 = k.map(|k| (k, 0));
        }
    }

    /// Test only (V26): the table exists and holds a prefetch overlay (for the `Q35B-INIT` line).
    #[cfg(test)]
    pub fn table_prefetch_overlay_present_for_test(&self) -> bool {
        self.table.as_ref().is_some_and(|dt| dt.overlay.is_some())
    }

    /// Test only (V26): the ring_t12 count so far (0 when off).
    #[cfg(test)]
    pub fn table_pf_ring_t12_for_test(&self) -> u64 {
        self.table.as_ref().and_then(|dt| dt.pf_ring_t12).map_or(0, |(_, n)| n)
    }

    /// Test only: override the SMOE alpha read at the resolve literal.
    #[cfg(test)]
    pub fn set_max_alpha_for_test(&mut self, alpha: Option<f32>) {
        if let Some(dt) = self.table.as_mut() {
            dt.max_alpha_override = alpha;
        }
    }

    /// Test only: sync and fold the per-layer smoe counters now (what `table_maintain_step` does when it syncs).
    #[cfg(test)]
    pub fn table_fold_counters_for_test(&mut self) {
        let Some(dt) = self.table.as_mut() else { return };
        // SAFETY: plain FFI sync.
        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        let nl = dt.n_layers;
        let mut now = vec![0u32; nl * 2];
        if laiath_kernels::gpu::raw_memcpy_d2h(now.as_mut_ptr() as *mut u8, dt.cnt as *const u8, now.len() * 4) != 0 {
            return;
        }
        let (mut ds, mut dh) = (0u64, 0u64);
        for (i, (n, p)) in now.iter().zip(dt.prev_cnt.iter_mut()).enumerate() {
            let d = n.wrapping_sub(*p) as u64;
            if i < nl {
                ds += d
            } else {
                dh += d
            }
            *p = *n;
        }
        dt.subs_total += ds;
        dt.host_demand_total += dh;
        self.smoe_subs.fetch_add(ds, Ordering::Relaxed);
        self.host_demand.fetch_add(dh, Ordering::Relaxed);
        expert_ssd_store::add_table_smoe_counts(ds, dh);
    }

    /// Test only (V27): called right after a `table_resolve(.., Some(..))`. Syncs, reads back this call's `topk_idx`,
    /// plane-0 pointers, the layer's table row and the router logits, recomputes the expected substitution at the
    /// layer's `expect_rr` and accumulates mismatches (see [`smoe_check_entries`]). No-op unless the accumulator is set.
    #[cfg(test)]
    pub fn table_smoe_check_observe(
        &mut self, layer: usize, n_total: usize, k: usize, topk_idx: *const i32, logits: *const f32, stride: usize,
    ) {
        let Some(dt) = self.table.as_mut() else { return };
        let Some(chk) = dt.smoe_check.as_mut() else { return };
        // SAFETY: plain FFI sync.
        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        let (ne, m) = (dt.n_experts, n_total / k.max(1));
        let rr = match chk.expect_rr.get(layer).copied() {
            Some(r) if r > 0 => r,
            _ => ne,
        };
        let mut idx = vec![0i32; n_total];
        let mut p0 = vec![0u64; n_total];
        let mut row = vec![0u64; ne];
        let mut lg = vec![0f32; m * rr.max(stride).max(ne)];
        let ok = laiath_kernels::gpu::raw_memcpy_d2h(idx.as_mut_ptr() as *mut u8, topk_idx as *const u8, n_total * 4) == 0
            && laiath_kernels::gpu::raw_memcpy_d2h(p0.as_mut_ptr() as *mut u8, dt.ptrs as *const u8, n_total * 8) == 0
            && laiath_kernels::gpu::raw_memcpy_d2h(
                row.as_mut_ptr() as *mut u8, dt.table.wrapping_add(layer * ne) as *const u8, ne * 8,
            ) == 0
            && laiath_kernels::gpu::raw_memcpy_d2h(lg.as_mut_ptr() as *mut u8, logits as *const u8, lg.len() * 4) == 0;
        if !ok {
            return;
        }
        let off0 = dt.layer_planes[layer].offs[0];
        let alpha = dt.max_alpha_override.unwrap_or(TABLE_SMOE_MAX_ALPHA);
        let (mism, subs_t12, stride_mism) = smoe_check_entries(
            &idx, &p0, &row, &lg, stride, rr, m, ne, k, dt.vram_lo, dt.vram_hi, alpha, off0,
        );
        let Some(chk) = dt.smoe_check.as_mut() else { return };
        chk.calls += 1;
        chk.entries += n_total as u64;
        chk.mism += mism;
        chk.subs_t12 += subs_t12;
        chk.stride_mism += stride_mism;
    }

    /// The last maintenance step left a tier H2D in flight (only with diag=nodrain or the policy off).
    pub fn tier_copy_in_flight(&self) -> bool {
        self.tier_copy_in_flight
    }

    /// Prefill-heat seeding (10-10 P4), called once at the end of a prefill (before the first decode
    /// token): feed the heat added since the previous call (`heat_total` is the cumulative per-key
    /// prefill selection count) to `TableMaint::seed_heat`, then run back-to-back seeding maintenance
    /// points (each: one device sync, C -> B -> A, pins honoured) until the queue and its B/C phases
    /// are done. Returns `(queued, promoted)`.
    pub fn table_seed_from_heat(&mut self, heat_total: &[u64], prior_hits: u64, max_swaps: usize) -> anyhow::Result<(usize, u64)> {
        if self.table.is_some() {
            // Idle rule (plan §3.5, RT-8): no table-pointer / host-slot change while a CPU window is armed. The heat
            // is not consumed (`seed_heat_seen` untouched), so the next call picks it up.
            if let Some(c) = &self.cpu {
                if c.maint_check() == super::cpu_expert::MaintDecision::DeferBusy {
                    return Ok((0, 0));
                }
            }
        }
        let Some(dt) = self.table.as_mut() else { return Ok((0, 0)) };
        // A profiled boot placement is the converged tier: the prefill-heat seed would overwrite it.
        if dt.maint.profiled() {
            return Ok((0, 0));
        }
        anyhow::ensure!(heat_total.len() == dt.maint.n_keys(), "table seed: heat len {} != {}", heat_total.len(), dt.maint.n_keys());
        let t0 = std::time::Instant::now();
        let delta: Vec<u64> = heat_total.iter().zip(dt.seed_heat_seen.iter()).map(|(a, b)| a.saturating_sub(*b)).collect();
        dt.seed_heat_seen.copy_from_slice(heat_total);
        let heated = delta.iter().filter(|&&h| h > 0).count();
        let c0 = dt.maint.counters();
        let queued = dt.maint.seed_heat(&delta, prior_hits, max_swaps);
        let mut sw0 = if laiath_diag::ENABLED {
            let (p, d) = dt.maint.layer_swaps();
            (p.to_vec(), d.to_vec())
        } else {
            (Vec::new(), Vec::new())
        };
        let DeviceTable {
            maint, vram_pins, host_pins, host_ptrs, copy, prev_hits, table, hits, slab, s, n_experts, verify, ..
        } = dt;
        let (vp, hp) = (&*vram_pins, &*host_pins);
        let pins = |loc: Loc| match loc {
            Loc::Vram(d) => vp.is_pinned(d),
            Loc::Host(h) => hp.is_pinned(h),
        };
        let mut io = SyclTableIo {
            table: *table,
            hits: *hits,
            slab: *slab,
            s: *s,
            host_ptrs: host_ptrs.as_slice(),
            n_experts: *n_experts,
            copy,
            verify: *verify,
            files: &mut self.open_files,
            shard: match &self.cold {
                ColdSource::Shard(src) => Some(src.as_ref()),
                ColdSource::Store(_) => None,
            },
            prev_hits,
            is_vram: Vec::new(),
            vram_reads: 0,
            host_reads: 0,
            host_layer: &mut [],
            h2d_submitted: 0,
            blocked_us: 0,
            hits_snapshot: None,
            drained: false,
        };
        // Bound: every two points complete >= 1 promotion unless an IO error rolls one back.
        let limit = 4 * queued + 8;
        let mut points = 0usize;
        let mut r = Ok(());
        while points < limit {
            match maint.seed_point(&mut io, &pins) {
                Ok(true) => points += 1,
                Ok(false) => break,
                Err(e) => {
                    r = Err(e);
                    break;
                }
            }
        }
        let c1 = maint.counters();
        let promoted = c1.promotions - c0.promotions;
        if heated > 0 {
            eprintln!(
                "[moe_tiers] table seed heated={heated} queued={queued} promoted={promoted} demoted={} points={points} maint_errors={} ms={}",
                c1.demotions - c0.demotions,
                c1.maint_errors - c0.maint_errors,
                t0.elapsed().as_millis(),
            );
            if laiath_diag::ENABLED {
                eprintln!("{}", swaps_by_layer_line("seed", &mut sw0, maint.layer_swaps()));
            }
        }
        r.map(|_| (queued, promoted))
    }

    /// WP-S1q40 (diag only; callers gate on `LAIATH_Q4E_ROUND_HITS`): copy the device `hits` array as the baseline
    /// of the per-round diff (called once per request, before the first MTP round).
    pub fn table_round_hits_baseline(&mut self) {
        let Some(dt) = self.table.as_mut() else { return };
        let keys = dt.n_layers * dt.n_experts;
        let mut cur = vec![0u32; keys];
        let rc = laiath_kernels::gpu::raw_memcpy_d2h(cur.as_mut_ptr() as *mut u8, dt.hits as *const u8, keys * 4);
        dt.round_prev = if rc == 0 { cur } else { Vec::new() };
    }

    /// WP-S1q40 (diag only; callers gate on `LAIATH_Q4E_ROUND_HITS`): one blocking D2H of `hits` (48 x 512 u32),
    /// diffed against the private previous copy and classified by the current `maint.source_of(k)`. `None` when the
    /// table is off, no baseline was taken or the copy failed. The caller has already synced the queue.
    pub fn table_round_hits(&mut self) -> Option<RoundHits> {
        let dt = self.table.as_mut()?;
        let (nl, ne) = (dt.n_layers, dt.n_experts);
        let keys = nl * ne;
        if dt.round_prev.len() != keys {
            return None;
        }
        let mut cur = vec![0u32; keys];
        let rc = laiath_kernels::gpu::raw_memcpy_d2h(cur.as_mut_ptr() as *mut u8, dt.hits as *const u8, keys * 4);
        if rc != 0 {
            return None;
        }
        let maint = &dt.maint;
        Some(classify_round_hits(&mut dt.round_prev, &cur, nl, ne, |k| matches!(maint.source_of(k), Loc::Vram(_))))
    }

    /// Resolve this call's top-k expert indices (device `topk_idx[n_total]`) into the 13 plane pointer
    /// arrays of the `*_scattered_m` kernels (plan §3.4). `ptrs` is grow-only per call (RT-14), regrown
    /// behind a device drain.
    /// `smoe` = `Some((router_logits, n_used, logits_stride))` runs the substitution variant of the resolve
    /// (decode/verify steps with substitution resolved on; `router_logits` = device f32 rows of
    /// `logits_stride` floats, the first `n_experts` of each are the router logits; stride 0 = `n_experts`);
    /// `None` is the base resolve (prefill, substitution off).
    pub fn table_resolve(
        &mut self, layer_idx: usize, topk_idx: *const i32, n_total: usize, smoe: Option<(*const f32, usize, usize)>,
    ) -> anyhow::Result<TableResolved> {
        let dt = self.table.as_mut().ok_or_else(|| anyhow::anyhow!("table_resolve: table mode is not active"))?;
        anyhow::ensure!(layer_idx < dt.n_layers, "table_resolve: layer {layer_idx} >= {}", dt.n_layers);
        anyhow::ensure!(n_total > 0, "table_resolve: n_total == 0");
        if dt.ptrs.is_null() || needs_regrow(resolve_ptrs_bytes(dt.ptrs_cap), n_total) {
            // An earlier layer's kernels read the old buffer asynchronously: drain before freeing.
            // SAFETY: plain FFI sync.
            unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
            if !dt.ptrs.is_null() {
                raw_free_tracked(dt.ptrs as *mut u8, resolve_ptrs_bytes(dt.ptrs_cap));
                dt.ptrs = std::ptr::null_mut();
                dt.ptrs_cap = 0;
            }
            let cap = n_total.max(64);
            let p = raw_malloc_device_only(resolve_ptrs_bytes(cap)) as *mut u64;
            anyhow::ensure!(!p.is_null(), "table_resolve: ptrs alloc of {} B failed", resolve_ptrs_bytes(cap));
            dt.ptrs = p;
            dt.ptrs_cap = cap;
        }
        let lp = dt.layer_planes[layer_idx];
        let rc = match smoe {
            None => laiath_kernels::gpu::raw_moe_resolve_layer_expert_ptrs(
                dt.table, dt.hits, dt.n_layers, dt.n_experts, layer_idx, topk_idx, n_total,
                &lp.offs[..lp.n_planes], dt.ptrs, dt.ptrs_cap,
            ),
            Some((router_logits, n_used, logits_stride)) => {
                // Test only: V27 overrides the alpha; the product reads `TABLE_SMOE_MAX_ALPHA` (RT-463).
                #[cfg(test)]
                let max_alpha = dt.max_alpha_override.unwrap_or(TABLE_SMOE_MAX_ALPHA);
                #[cfg(not(test))]
                let max_alpha = TABLE_SMOE_MAX_ALPHA;
                let sub = laiath_kernels::gpu::SmoeSubst {
                    router_logits,
                    n_experts: dt.n_experts,
                    n_used,
                    logits_stride,
                    vram_lo: dt.vram_lo,
                    vram_hi: dt.vram_hi,
                    max_alpha,
                    subs: dt.cnt,
                    host_demand: dt.cnt.wrapping_add(dt.n_layers),
                };
                laiath_kernels::gpu::raw_moe_resolve_layer_expert_ptrs_smoe(
                    dt.table, dt.hits, dt.n_layers, layer_idx, topk_idx, n_total,
                    &lp.offs[..lp.n_planes], dt.ptrs, dt.ptrs_cap, &sub,
                )
            }
        };
        anyhow::ensure!(rc == 0, "table resolve failed (rc={rc}) layer={layer_idx} n_total={n_total}");
        let mut planes: [*const *const u8; 13] = [std::ptr::null(); 13];
        for (p, slot) in planes.iter_mut().enumerate().take(lp.n_planes) {
            // SAFETY: `ptrs` holds 13 * ptrs_cap u64 and n_total <= ptrs_cap.
            *slot = unsafe { dt.ptrs.add(p * n_total) } as *const *const u8;
        }
        Ok(TableResolved { planes, down_dtype: lp.down_dtype })
    }

    /// Plan §3.2 predictor: enqueue layer `layer + 1`'s router math on the main queue (see
    /// `expert_prefetch::Predictor::launch`). Never writes `router_logits` / `moe_g_topk_*` (DA-8). Returns false
    /// when the table is off or the launch failed (the probe then skips this layer).
    #[allow(clippy::too_many_arguments)]
    pub fn table_prefetch_predict(
        &mut self, next_gate_inp: *const f32, router_in_f32: *const f32, router_in_bf16: Option<*const u16>,
        seq_len: usize, n_experts: usize, hidden: usize, n_used: usize,
    ) -> bool {
        let Some(dt) = self.table.as_mut() else { return false };
        if dt.probe.is_none() && !dt.overlay.as_ref().is_some_and(|o| o.live()) {
            return false; // prefetch off (or disabled by a stage error) and no probe: nothing consumes the prediction
        }
        // SAFETY: device pointers owned by the caller's scratch buffers / model weights.
        match unsafe { dt.predictor.launch(next_gate_inp, router_in_f32, router_in_bf16, seq_len, n_experts, hidden, n_used) } {
            Ok(p) => {
                dt.pred_last = Some(p);
                true
            }
            Err(e) => {
                dt.pred_last = None;
                match dt.overlay.as_mut() {
                    // live overlay: latch prefetch off once (prints the stage-error line once per process)
                    Some(ov) if ov.live() => ov.latch_off("pred_launch"),
                    Some(_) => {}
                    None => eprintln!("[moe_tiers] prefetch predictor launch failed: {e}"),
                }
                false
            }
        }
    }

    /// WP-F2h route decision for one table-mode k=8 router call whose layer has a layer+1 target (`wanted` =
    /// `predictor_wanted`). Counts the step (RT-89) and returns the route; `None` when the pool consumes no prediction
    /// (RT-100: table off, overlay latched off or no probe).
    pub fn table_pred_route(&mut self, wanted: bool, seq_len: usize, has_bf16: bool) -> super::expert_prefetch::PredRoute {
        let Some(dt) = self.table.as_mut() else { return super::expert_prefetch::PredRoute::None };
        let live = dt.probe.is_some() || dt.overlay.as_ref().is_some_and(|o| o.live());
        let route = super::expert_prefetch::pred_route(seq_len, has_bf16, wanted, live);
        if wanted {
            dt.pred_stats.count_step(route);
        }
        route
    }

    /// Predictor ring row for the dual router kernels: device `(logits, idx, wgt)`. `Ok(None)` = no table.
    pub fn table_pred_handout(&mut self, seq_len: usize, n_experts: usize, n_used: usize) -> anyhow::Result<Option<PredRow>> {
        let Some(dt) = self.table.as_mut() else { return Ok(None) };
        dt.predictor.handout(seq_len, n_experts, n_used).map(Some)
    }

    /// Record the dual attempt of `layer` (RT-92): on `Dual` the row becomes `pred_last` for the stage / probe; on
    /// `Fallback` `pred_last` is None, one log line is printed and the overlay is latched off like a stage error.
    pub fn table_pred_commit(&mut self, layer: usize, route: super::expert_prefetch::PredRoute, outcome: &super::expert_prefetch::DualOutcome<PredRow>) -> bool {
        let Some(dt) = self.table.as_mut() else { return false };
        let (row, latch) = dt.pred_stats.apply(route, outcome);
        dt.pred_last = row.map(|(_, i, w)| (i as *const i32, w as *const f32));
        if let super::expert_prefetch::DualOutcome::Fallback { reason, detail } = outcome {
            eprintln!("[moe_tiers] pred fallback reason={reason} layer={layer} {detail}");
        }
        if latch {
            if let Some(ov) = dt.overlay.as_mut() {
                ov.latch_off("pred_route");
            }
        }
        row.is_some()
    }

    /// Plan §3.4 stage of layer `layer + 1` from the last `table_prefetch_predict` launch (side queue; never blocks the
    /// host). Gated by `stage_wanted` (prefill, layer 0 target, last layer, disabled overlay: no stage). A stage FFI
    /// error disables prefetch for the process (`table prefetch off reason=stage_error`); the table is untouched.
    pub fn table_prefetch_stage(&mut self, layer: usize, n_tok: usize, n_used: usize, is_streaming_step: bool) -> bool {
        let Some(dt) = self.table.as_mut() else { return false };
        let (Some(ov), Some((pi, pw))) = (dt.overlay.as_mut(), dt.pred_last) else { return false };
        let target = layer + 1;
        if !super::expert_prefetch::stage_wanted(is_streaming_step, true, target, dt.n_layers, ov.live(), n_tok, n_used) {
            return false;
        }
        if dt.pf_diag && target == 1 {
            dt.pf_diag_tokens += n_tok as u64;
        }
        if dt.pf_ablate.skips_stage() {
            return false; // ablate=pred: the predictor launched, nothing is staged
        }
        ov.stage(dt.table.wrapping_add(target * dt.n_experts) as *const u64, pi, pw, n_tok, n_used, target, dt.n_experts, dt.vram_lo, dt.vram_hi, super::expert_prefetch::PREFETCH_MIN_WGT)
    }

    /// Plan §3.4 patch: right after the resolve (and the probe readback) of `layer`, re-point host reads whose key is
    /// staged READY. Main queue, in order; touches only the resolved `ptrs` (DA-4). Under `LAIATH_MOE_TIERS_VERIFY`
    /// every `PATCH_VERIFY_EVERY`-th forward is read back and checked.
    pub fn table_prefetch_patch(&mut self, layer: usize, n_total: usize, topk_idx: *const i32, is_streaming_step: bool) {
        let Some(dt) = self.table.as_mut() else { return };
        let Some(ov) = dt.overlay.as_mut() else { return };
        if dt.ptrs.is_null() || layer >= dt.n_layers || !super::expert_prefetch::patch_wanted(is_streaming_step, true, layer, ov.live()) {
            return;
        }
        if dt.pf_ablate.skips_patch() {
            return; // ablate=pred|nopatch: nothing is re-pointed
        }
        let lp = dt.layer_planes[layer];
        let offs = &lp.offs[..lp.n_planes];
        if !ov.patch(dt.ptrs, n_total, dt.ptrs_cap, topk_idx, offs, layer, dt.n_experts, dt.vram_lo, dt.vram_hi) {
            return;
        }
        #[cfg(test)]
        {
            if let Some((k, _)) = dt.pf_ring_t12 {
                // SAFETY: plain FFI sync first (RT-q35c-2), then the d2h of plane 0 (n_total u64).
                unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
                let mut p0 = vec![0u64; n_total];
                if laiath_kernels::gpu::raw_memcpy_d2h(p0.as_mut_ptr() as *mut u8, dt.ptrs as *const u8, n_total * 8) == 0 {
                    let (lo, hi) = ov.ring_range();
                    let c = super::expert_prefetch::ring_t12_count(&p0, k, lo, hi) as u64;
                    if let Some((_, n)) = dt.pf_ring_t12.as_mut() {
                        *n += c;
                    }
                }
            }
        }
        if dt.verify && ov.forwards() % super::expert_prefetch::PATCH_VERIFY_EVERY == 0 {
            dt.patch_verify(layer, n_total, topk_idx, offs);
        }
    }

    /// WP-0 probe (plan §4.1), called right after `table_resolve(layer)`: sync, read back this layer's
    /// `topk_idx`, the resolved plane-0 pointers and (when `predicted`) the predicted experts of layer + 1,
    /// and feed the accumulator. No-op unless `LAIATH_MOE_PREFETCH_PROBE=1`.
    pub fn table_probe_observe(&mut self, layer: usize, n_total: usize, n_used: usize, topk_idx: *const i32, predicted: bool) {
        let Some(dt) = self.table.as_mut() else { return };
        if dt.probe.is_none() {
            return;
        }
        // SAFETY: plain FFI sync (the probe's per-layer sync is its documented cost).
        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        let now = std::time::Instant::now();
        let dt_us = dt.probe_last.map(|t| now.duration_since(t).as_micros().min(u32::MAX as u128) as u32);
        let mut idx = vec![0i32; n_total];
        let mut p0 = vec![0u64; n_total];
        let ok = laiath_kernels::gpu::raw_memcpy_d2h(idx.as_mut_ptr() as *mut u8, topk_idx as *const u8, n_total * 4) == 0
            && laiath_kernels::gpu::raw_memcpy_d2h(p0.as_mut_ptr() as *mut u8, dt.ptrs as *const u8, n_total * 8) == 0;
        if !ok {
            dt.probe_last = None;
            return;
        }
        let ne = dt.n_experts;
        let (lo, hi) = (dt.vram_lo, dt.vram_hi);
        let host_keys: Vec<usize> = idx
            .iter()
            .zip(p0.iter())
            .filter(|&(_, &p)| p < lo || p >= hi)
            .map(|(&e, _)| layer * ne + e as usize)
            .collect();
        let mut ranked = None;
        let mut rule_sets = None;
        if let (true, Some((pi, pw))) = (predicted, dt.pred_last) {
            if layer + 1 < dt.n_layers {
                let k = (n_total / n_used.max(1)) * n_used;
                let mut pidx = vec![0i32; k];
                let mut pwgt = vec![0f32; k];
                let mut row = vec![0u64; ne];
                let mut plog = vec![0f32; (k / n_used.max(1)) * ne];
                let ok = laiath_kernels::gpu::raw_memcpy_d2h(plog.as_mut_ptr() as *mut u8, dt.predictor.logits_ptr() as *const u8, plog.len() * 4) == 0
                    && laiath_kernels::gpu::raw_memcpy_d2h(pidx.as_mut_ptr() as *mut u8, pi as *const u8, k * 4) == 0
                    && laiath_kernels::gpu::raw_memcpy_d2h(pwgt.as_mut_ptr() as *mut u8, pw as *const u8, k * 4) == 0
                    && laiath_kernels::gpu::raw_memcpy_d2h(
                        row.as_mut_ptr() as *mut u8,
                        dt.table.wrapping_add((layer + 1) * ne) as *const u8,
                        ne * 8,
                    ) == 0;
                if ok {
                    let is_host = |e: usize| row[e] < lo || row[e] >= hi;
                    let layer_host_keys = (0..ne).filter(|&e| is_host(e)).count();
                    ranked = Some((super::expert_prefetch::rank_union_host(&pidx, &pwgt, layer + 1, ne, &is_host), layer_host_keys));
                    rule_sets = Some(super::expert_prefetch::probe_rule_sets(
                        &row, &pidx, &pwgt, &plog, layer + 1, ne, n_used, lo, hi, TABLE_SMOE_MAX_ALPHA,
                    ));
                }
            }
        }
        if let Some(p) = dt.probe.as_mut() {
            p.observe(layer, &host_keys, dt_us, ranked);
            if let Some(sets) = rule_sets {
                p.set_rules(layer, sets);
            }
        }
        dt.probe_last = Some(std::time::Instant::now());
    }

    /// Test/diagnostic: the device table read back (`L*E` base addresses).
    #[cfg(test)]
    fn table_read_back(&self) -> Vec<u64> {
        let dt = self.table.as_ref().unwrap();
        let keys = dt.n_layers * dt.n_experts;
        let mut got = vec![0u64; keys];
        let rc = laiath_kernels::gpu::raw_memcpy_d2h(got.as_mut_ptr() as *mut u8, dt.table as *const u8, keys * 8);
        assert_eq!(rc, 0);
        got
    }

    pub fn contains(&self, layer: usize, expert_idx: usize) -> bool {
        self.key_to_slot.contains_key(&(layer, expert_idx))
    }

    /// Tiered `begin_batch` prologue (audit constraint 2): wait for ALL outstanding tier
    /// copies every batch (also on the `warm_seed` path, else the tier event list grows),
    /// optionally hash-verify last batch's fills, then recycle pending host slots.
    fn tiers_begin_batch(&mut self) {
        let max_block_len = self.max_block_len;
        let r: anyhow::Result<()> = (|| {
            {
                let t = self.tiers.as_mut().unwrap();
                t.io.wait_copies()?;
                #[cfg(test)]
                {
                    t.demoted_last = t.demoted_batch.iter().copied().collect();
                    t.demoted_last.sort_unstable();
                }
                t.demoted_batch.clear();
            }
            let pending = std::mem::take(&mut self.tiers.as_mut().unwrap().verify_pending);
            // Expected bytes come from the SSD record (not the host source), so a
            // wrong host-tier slot is caught too.
            let mut scratch = vec![0u8; if pending.is_empty() { 0 } else { max_block_len + 4096 }];
            for (dev, n, layer, expert) in pending {
                let off = (4096 - scratch.as_ptr() as usize % 4096) % 4096;
                if let ColdSource::Shard(src) = &self.cold {
                    src.read_expert(layer, expert, &mut scratch[off..off + max_block_len])?;
                } else {
                    let hdr = self.open_layer_file(layer)?;
                    let (f, _) = self.open_files.get_mut(&layer).unwrap();
                    expert_ssd_store::read_expert_combined_into(f, &hdr, expert, 0..n, &mut scratch[off..off + max_block_len])?;
                }
                let want = hash_bytes(scratch[off..].as_ptr(), n);
                let mut buf = vec![0u8; n];
                let rc = laiath_kernels::gpu::raw_memcpy_d2h(buf.as_mut_ptr(), dev, n);
                anyhow::ensure!(rc == 0, "verify d2h failed (rc={rc})");
                let t = self.tiers.as_mut().unwrap();
                t.verified += 1;
                if hash_bytes(buf.as_ptr(), n) != want {
                    t.verify_mismatch += 1;
                    eprintln!("[moe_tiers] verify MISMATCH slot_ptr={:p} bytes={}", dev, n);
                }
            }
            let t = self.tiers.as_mut().unwrap();
            t.host.begin_batch(&mut AlreadyWaited(&mut *t.io))
        })();
        if let Err(e) = r {
            self.tiers.as_mut().unwrap().pending_error = Some(format!("{e:#}"));
        }
    }

    /// Request-end `[moe_tiers] stats` line of a streaming (non-table) tiered pool (engine_close,
    /// `log_table_stats_if_active`): laiath-api never drops the pool, so the Drop-time line never
    /// reaches the log and a request under 500 batches otherwise prints none. No-op in table mode.
    pub(crate) fn log_stream_tier_stats(&mut self) {
        if self.table.is_none() {
            self.log_tier_stats();
            if let Some(t) = self.tiers.as_ref() {
                let line = t.paging.line();
                eprintln!("{line}");
                expert_ssd_store::publish_stream_line("paging", &line);
            }
            if self.cpu.is_some() && self.tiers.is_some() {
                let line = self.cpu_stream.hot_line();
                eprintln!("{line}");
                expert_ssd_store::publish_stream_line("hot", &line);
            }
            super::forward::qwen4moe_moe_offload::print_bubble();
        }
    }

    /// `[moe_tiers] stats ...` line (plan §3.10), plus the `verify` line when the knob is on.
    fn log_tier_stats(&mut self) {
        let subs = self.smoe_subs.load(Ordering::Relaxed);
        let host_demand = self.host_demand.load(Ordering::Relaxed);
        let vram_used = self.key_to_slot.len() as u64;
        let Some(t) = self.tiers.as_mut() else { return };
        let host_used = t.host.used() as u64;
        let key_to_slot = &self.key_to_slot;
        let host_only = t.host.keys().filter(|k| !key_to_slot.contains_key(k)).count() as u64;
        t.host.counters.smoe_subs = subs;
        t.host.counters.host_demand = host_demand;
        t.host.counters.set_occupancy(vram_used, host_used, vram_used + host_only);
        let line = t.host.counters.log_line();
        eprintln!("{line}");
        expert_ssd_store::publish_stream_line("tiers", &line);
        if t.verify {
            eprintln!("[moe_tiers] verify verify_mismatch={} verified={}", t.verify_mismatch, t.verified);
        }
    }

    /// Split fetch for the stream-mode CPU path (contract C-SPLIT). Called after `begin_batch`, like
    /// `fetch_records`, so every earlier tier copy has been waited. Pass 1: a host-tier hit that is not
    /// VRAM-resident is served by the CPU in place (no promotion, no H2D): its host slot is pinned on
    /// the CPU ring until `release_cpu_pins`, so a later miss of this batch can neither demote into nor
    /// stage over it. Pass 2: every other entry goes through `fetch_tiered` exactly as `get_or_fetch_all`
    /// does. On an error the CPU pins are released before returning.
    pub fn fetch_split_for_cpu(&mut self, layer: usize, flat: &[usize]) -> Result<CpuSplit, anyhow::Error> {
        anyhow::ensure!(
            self.tiers.is_some() && self.table.is_none(),
            "fetch_split_for_cpu: needs a streaming (non-table) tiered pool"
        );
        if let Some(msg) = self.tiers.as_mut().unwrap().pending_error.take() {
            return Err(anyhow::anyhow!("tier copy wait failed in begin_batch: {msg}"));
        }
        self.tiers.as_mut().unwrap().paging.note_layer(layer);
        let mut cpu: Vec<(usize, *const u8)> = Vec::new();
        if self.cpu_stream.use_count.is_empty() {
            let n = self.n_layers * self.n_experts;
            self.cpu_stream.use_count = vec![0u16; n];
            self.cpu_stream.last_step = vec![0u64; n];
        }
        // Pass 1: classify per distinct expert (a repeated expert shares one pin and one pointer).
        let mut by_expert: HashMap<usize, *const u8> = HashMap::new();
        for (i, &e) in flat.iter().enumerate() {
            debug_assert!(layer < self.n_layers && e < self.n_experts);
            let ptr = match by_expert.get(&e) {
                Some(&p) => p,
                None => {
                    let key = (layer, e);
                    let mut p: *const u8 = std::ptr::null();
                    if !self.key_to_slot.contains_key(&key) {
                        let t = self.tiers.as_mut().unwrap();
                        if t.host.lookup(key).is_some() {
                            // Hotness gate (C-H-GATE): the Nth use of a host-residency episode is
                            // classified "promote" (null ptr, no pin); pass 2's fetch_tiered promotes it.
                            let idx = layer * self.n_experts + e;
                            let promote = self.cpu_stream.promote_after.is_some_and(|n| {
                                self.cpu_stream.use_count[idx] as u32 + 1 >= n as u32
                            });
                            if promote {
                                self.cpu_stream.gate_promotions += 1;
                            } else {
                                if t.demoted_batch.contains(&key) {
                                    // its D2H (this batch) may still be in flight: one host wait, then all are done
                                    if let Err(err) = t.io.wait_copies() {
                                        t.host.release_cpu_pins();
                                        return Err(err);
                                    }
                                    t.demoted_batch.clear();
                                    t.sync_waits += 1;
                                }
                                let ok = t.host.pin_key_cpu(key);
                                debug_assert!(ok, "host hit must be pinnable");
                                p = t.host.lookup(key).unwrap() as *const u8;
                                self.cpu_stream.note_use(idx);
                            }
                        }
                    }
                    by_expert.insert(e, p);
                    p
                }
            };
            if !ptr.is_null() {
                cpu.push((i, ptr));
            }
        }
        self.cpu_stream.host_cpu_reads += cpu.len() as u64;
        // Pass 2: everything not on the CPU through the unchanged tiered fetch.
        let mut recs: Vec<Option<CombinedExpertData>> = Vec::with_capacity(flat.len());
        let mut next_cpu = 0usize;
        for (i, &e) in flat.iter().enumerate() {
            if next_cpu < cpu.len() && cpu[next_cpu].0 == i {
                next_cpu += 1;
                recs.push(None);
                continue;
            }
            match self.fetch_tiered(layer, e, true) {
                Ok(rec) => recs.push(Some(rec.clone())),
                Err(err) => {
                    self.tiers.as_mut().unwrap().host.release_cpu_pins();
                    return Err(err);
                }
            }
        }
        Ok(CpuSplit { recs, cpu })
    }

    /// Sets the hotness-gate N (C-H-GATE); `None` = off. Plain store; 2..=64 when set.
    pub(crate) fn set_promote_after(&mut self, n: Option<u16>) {
        debug_assert!(n.map_or(true, |v| (2..=64).contains(&v)));
        self.cpu_stream.promote_after = n;
    }

    pub(crate) fn promote_after(&self) -> Option<u16> {
        self.cpu_stream.promote_after
    }

    pub(crate) fn gate_promotions(&self) -> u64 {
        self.cpu_stream.gate_promotions
    }

    /// C-TEST: CPU-served use count of `key` in its current host-residency episode (0 when unallocated).
    #[cfg(test)]
    pub(crate) fn hot_count(&self, key: (usize, usize)) -> u16 {
        self.cpu_stream.use_count.get(key.0 * self.n_experts + key.1).copied().unwrap_or(0)
    }

    /// Unpin the CPU-window ring after the join (never the prefill rings).
    pub fn release_cpu_pins(&mut self) {
        if let Some(t) = self.tiers.as_mut() {
            t.host.release_cpu_pins();
        }
    }

    /// Stream-mode policy feed: called for every offloaded layer while a CPU runtime exists. On a new
    /// forward (layer <= last layer) feeds the host / VRAM read deltas (host reads include the
    /// CPU-served hits) to `policy_evaluate`, then `forward_boundary`; prints its line when Some.
    pub fn cpu_stream_boundary(&mut self, layer: usize) {
        let Some(cpu) = self.cpu.clone() else { return };
        let Some(t) = self.tiers.as_ref() else { return };
        let st = &mut self.cpu_stream;
        let new_forward = st.last_layer.is_some_and(|l| layer <= l);
        st.last_layer = Some(layer);
        if !new_forward {
            return;
        }
        let host_total = t.host.counters.host_hits + st.host_cpu_reads;
        let vram_total = t.host.counters.vram_hits;
        let d_host = host_total.saturating_sub(st.prev_host);
        let d_vram = vram_total.saturating_sub(st.prev_vram);
        st.prev_host = host_total;
        st.prev_vram = vram_total;
        st.steps += 1;
        #[cfg(test)]
        st.fed.push((d_host, d_vram));
        let _ = cpu.policy_evaluate(d_host, d_vram);
        if let Some(line) = cpu.forward_boundary(0, st.steps) {
            eprintln!("{line}");
        }
    }

    /// C-TEST: host slots currently pinned by the CPU ring.
    #[cfg(test)]
    pub(crate) fn cpu_pin_count(&self) -> usize {
        self.tiers.as_ref().map_or(0, |t| t.host.cpu_pin_count())
    }

    /// C-TEST: the keys demoted VRAM->host in the batch that the last `begin_batch` closed
    /// (a copy of `demoted_batch` taken just before it is cleared), sorted.
    #[cfg(test)]
    pub(crate) fn demoted_keys_last_batch(&self) -> Vec<(usize, usize)> {
        self.tiers.as_ref().map_or(Vec::new(), |t| t.demoted_last.clone())
    }

    /// C-TEST: host-tier slot pointer of `key` (`HostTier::lookup`).
    #[cfg(test)]
    pub(crate) fn host_slot_ptr(&self, key: (usize, usize)) -> Option<*const u8> {
        self.tiers.as_ref().and_then(|t| t.host.lookup(key)).map(|p| p as *const u8)
    }

    /// Tiered fetch (plan §3.5), main thread, under the pool Mutex. Fallible steps (SSD
    /// read, victim choice) run before any tier state is mutated.
    fn fetch_tiered(
        &mut self, layer: usize, expert_idx: usize, record_stats: bool,
    ) -> Result<&CombinedExpertData, anyhow::Error> {
        debug_assert!(layer < self.n_layers && expert_idx < self.n_experts);
        if let Some(t) = self.tiers.as_mut() {
            t.paging.note_layer(layer);
        }
        if self.table.is_some() {
            // Table mode owns every VRAM slab slot and host slot: a per-layer fetch would corrupt them.
            return Err(anyhow::anyhow!(
                "table mode: per-layer expert fetch is unavailable (layer {layer} expert {expert_idx}); \
                 every MoE entry point must use the device table (LAIATH_MOE_SLOT_TABLE=0 restores the streaming path)"
            ));
        }
        if let Some(msg) = self.tiers.as_mut().unwrap().pending_error.take() {
            return Err(anyhow::anyhow!("tier copy wait failed in begin_batch: {msg}"));
        }
        let key = (layer, expert_idx);
        let tick = self.tick + 1;

        // 1. VRAM hit
        if let Some(&si) = self.key_to_slot.get(&key) {
            self.tick = tick;
            let e = self.slots[si].as_mut().unwrap();
            debug_assert!(e.state == SlotState::Occupied, "Candidate must be unreachable when tiered");
            e.lru_tick = tick; e.batch_tick = self.batch_tick;
            e.freq += 1;
            self.hits += 1;
            if record_stats {
                if let Some(stats) = self.stats.as_mut() { stats.record_fetch(true, 0.0, expert_idx); }
            }
            self.tiers.as_mut().unwrap().host.counters.vram_hits += 1;
            return Ok(&self.slots[si].as_ref().unwrap().combined);
        }

        let lay = self.tier_layout(layer)?;
        let block_len = lay.block_len;
        let s = self.max_block_len;
        anyhow::ensure!(block_len <= s, "tiered fetch: block_len {block_len} > slot size {s}");

        // 2. source: host hit, else SSD read into a pinned host staging slot
        let host_hit = self.tiers.as_ref().unwrap().host.lookup(key).is_some();
        let h: *mut u8;
        let mut staged = false;
        {
            let t = self.tiers.as_mut().unwrap();
            if host_hit {
                if t.demoted_batch.contains(&key) {
                    // its D2H (this batch) may still be in flight: one host wait, then all are done
                    t.io.wait_copies()?;
                    t.demoted_batch.clear();
                    t.sync_waits += 1;
                }
                h = t.host.lookup(key).unwrap();
            } else {
                let p = t.host.take_staging(&mut *t.io)?;
                // SAFETY: `p` is a staging host slot of `s` bytes (4096-aligned), exclusively ours.
                let dst = unsafe { std::slice::from_raw_parts_mut(p, s) };
                let read_t0 = std::time::Instant::now();
                let read = match &self.cold {
                    ColdSource::Shard(src) => src.read_expert(layer, expert_idx, dst).map(|_| ()),
                    ColdSource::Store(_) => {
                        let hdr = self.open_files.get(&layer).unwrap().1;
                        let (f, _) = self.open_files.get_mut(&layer).unwrap();
                        expert_ssd_store::read_expert_combined_into(f, &hdr, expert_idx, 0..block_len, dst)
                    }
                };
                if let Err(e) = read {
                    let _ = t.host.release_staging(p);
                    return Err(e);
                }
                let read_ns = read_t0.elapsed().as_nanos() as u64;
                t.paging.ssd_read_ns += read_ns;
                if expert_ssd_store::ssd_pool_stats_enabled() { record_full_miss_read(read_ns); }
                h = p;
                staged = true;
            }
        }

        // 3. destination: free VRAM slot, else LFRU/LRU victim not touched this batch
        let (di, victim): (usize, Option<(usize, usize, u64)>) = match self.take_free_slot() {
            Some(i) => (i, None),
            None => {
                if let Some(stats) = self.stats.as_mut() { stats.fallback_evict_triggers += 1; }
                let t0 = std::time::Instant::now();
                let victims = self.score_occupied_for_evict(1, 0..self.capacity);
                FALLBACK_SCORE_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                FALLBACK_SCORE_CALLS.fetch_add(1, Ordering::Relaxed);
                self.tiers.as_mut().unwrap().evict_scans += 1;
                match victims.first() {
                    None => {
                        if staged {
                            let _ = self.tiers.as_mut().unwrap().host.release_staging(h);
                        }
                        return Err(anyhow::anyhow!(
                            "HostSoaPool: capacity {} too small (free_list and evict-batch both exhausted)",
                            self.capacity
                        ));
                    }
                    Some(&v) => {
                        self.trace_evict(v, "fallback");
                        let sl = self.slots[v].as_ref().unwrap();
                        (v, Some((sl.layer, sl.expert_idx, sl.freq)))
                    }
                }
            }
        };

        // 4. commit (no failure before here leaves tier state changed, except a dropped host victim)
        self.tick = tick;
        self.misses += 1;
        self.trace_miss(layer, expert_idx);
        if record_stats {
            if let Some(stats) = self.stats.as_mut() { stats.record_fetch(false, 1.0, expert_idx); }
            if let Some((sub_rank, alpha_miss, alpha_sub)) = self.scan_substitute(layer, expert_idx) {
                if let Some(stats) = self.stats.as_mut() {
                    stats.record_substitute_scan(true, sub_rank, alpha_miss, alpha_sub);
                }
            } else if let Some(stats) = self.stats.as_mut() {
                stats.record_substitute_scan(false, 0, 0.0, 0.0);
            }
        }
        let dev = self.slots[di].as_ref().unwrap().data;
        {
            let t = self.tiers.as_mut().unwrap();
            if host_hit {
                t.host.take_for_promotion(key);
            } else {
                t.host.counters.ssd_reads += 1;
                if !t.seen.insert(key) {
                    t.host.counters.ssd_rereads += 1;
                }
            }
            t.paging.on_page_in(layer, host_hit);
            if t.verify {
                t.verify_pending.push((dev as *const u8, block_len, layer, expert_idx));
            }
            if let Some((vl, ve, vf)) = victim {
                let h_out = t.host.insert_demoted((vl, ve), vf, &mut *t.io)?;
                anyhow::ensure!(
                    h_out != h,
                    "host tier too small: demotion target aliases the promotion source (raise LAIATH_MOE_HOST_TIER_MB)"
                );
                t.demoted_batch.insert((vl, ve));
                t.io.swap(dev, h_out, h, s)?;
                t.host.counters.d2h_bytes += s as u64;
            } else {
                t.io.h2d(dev, h, s)?;
            }
            t.host.counters.h2d_bytes += s as u64;
            if staged {
                t.host.release_staging(h)?;
            }
        }
        if let Some((vl, ve, _)) = victim {
            self.key_to_slot.remove(&(vl, ve));
        }
        let sl = self.slots[di].as_mut().unwrap();
        sl.layer = layer;
        sl.expert_idx = expert_idx;
        sl.state = SlotState::Occupied;
        sl.loaded_planes = PlaneMask::all();
        sl.lru_tick = tick;
        sl.batch_tick = self.batch_tick;
        sl.freq = 1;
        sl.combined = CombinedExpertData {
            gate_dtype: lay.gate_dtype, up_dtype: lay.up_dtype, down_dtype: lay.down_dtype,
            data: dev,
            gate_len: lay.gate_len,
            up_len: lay.up_len,
            down_len: lay.down_len,
        };
        self.key_to_slot.insert(key, di);
        // C-H-DUMP: the VRAM insert closes the key's CPU-use episode (skipped without a per-key vector).
        self.cpu_stream.close_episode(layer * self.n_experts + expert_idx, host_hit);
        Ok(&self.slots[di].as_ref().unwrap().combined)
    }

    /// Fetch all 3 kinds (gate+up+down) for one expert in a single disk read.
    /// Returns CombinedExpertData with all plane pointers.
    pub fn get_or_fetch_all(
        &mut self, layer: usize, expert_idx: usize,
    ) -> Result<&CombinedExpertData, anyhow::Error> {
        self.get_or_fetch_all_impl(layer, expert_idx, true)
    }

    /// Acquire a slot to write into for `layer`/`expert_idx`, handling the
    /// USM-buffer reuse-vs-fresh-malloc decision and `key_to_slot`/eviction
    /// bookkeeping — but WITHOUT reading anything off disk yet. Returns the
    /// slot index plus the destination pointer+capacity to read into.
    /// Ordering matters here vs. the old code: the malloc/reuse decision
    /// must happen BEFORE the read (P0 reads directly into the destination
    /// USM pointer, so a destination must exist first).
    fn acquire_slot_for_write(
        &mut self, layer: usize, expert_idx: usize, block_len: usize,
    ) -> Result<usize, anyhow::Error> {
        let si = match self.take_free_slot().or_else(|| self.take_never_used_slot()) {
            Some(si) => si,
            None => {
                // Real miss, reserve exhausted, no never-used slot left:
                // synchronous fallback evict. `ssd_pool_evict_batch()`
                // defaults to 1 (precise on-demand, matching the
                // pre-refactor `find_evict_slot()`) — see its doc comment
                // for why a larger batch off one scoring snapshot was found
                // to over-evict.
                if let Some(stats) = self.stats.as_mut() { stats.fallback_evict_triggers += 1; }
                let batch = expert_ssd_store::ssd_pool_evict_batch();
                let t0 = std::time::Instant::now();
                let victims = self.score_occupied_for_evict(batch.max(1), 0..self.capacity);
                FALLBACK_SCORE_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                FALLBACK_SCORE_CALLS.fetch_add(1, Ordering::Relaxed);
                if victims.is_empty() {
                    return Err(anyhow::anyhow!(
                        "HostSoaPool: capacity {} too small (free_list and evict-batch both exhausted)",
                        self.capacity
                    ));
                }
                self.trace_evict(victims[0], "fallback");
                for v in &victims[1..] {
                    self.trace_evict(*v, "fallback");
                    self.reclaim_slot_to_free(*v);
                }
                // Take the first victim directly rather than round-tripping
                // it through free_list.
                let si = victims[0];
                if let Some(s) = self.slots[si].as_mut() {
                    self.key_to_slot.remove(&(s.layer, s.expert_idx));
                }
                si
            }
        };

        // Can we reuse the old slot's USM buffer to avoid free+malloc? Every
        // slot is allocated at the uniform `max_block_len` on its first real
        // malloc (see `max_block_len` field doc / plan §1.1 addendum), so
        // this reuse check is trivially true for every layer forever after.
        let reuse_ptr = self.slots[si].as_ref()
            .and_then(|s| if s.data_len >= block_len { Some(s.data) } else { None });

        let ptr = if let Some(old_ptr) = reuse_ptr {
            let old = self.slots[si].take().unwrap();
            std::mem::forget(old); // skip laiath_gpu_free — buffer reused below
            old_ptr
        } else {
            if self.slots[si].is_some() {
                let _old = self.slots[si].take(); // free via Drop
            }
            let p = raw_malloc_device(self.max_block_len);
            if p.is_null() {
                return Err(anyhow::anyhow!("USM alloc failed ({} bytes)", self.max_block_len));
            }
            p
        };

        self.slots[si] = Some(PoolSlot {
            layer, expert_idx, lru_tick: self.tick, batch_tick: self.batch_tick, freq: 1,
            data: ptr, data_len: self.max_block_len,
            combined: CombinedExpertData {
                gate_dtype: 0, up_dtype: 0, down_dtype: 0,
                data: ptr, gate_len: 0, up_len: 0, down_len: 0,
            },
            state: SlotState::Free, // caller sets the real state once data is read
            loaded_planes: PlaneMask::none(),
            owned: true,
            pending_from: SlotState::Free,
        });
        Ok(si)
    }

    /// Store directory of a `ColdSource::Store` pool; empty for a shard-source pool (no store exists).
    fn store_dir(&self) -> &std::path::Path {
        match &self.cold {
            ColdSource::Store(d) => d,
            ColdSource::Shard(_) => std::path::Path::new(""),
        }
    }

    fn open_layer_file(&mut self, layer: usize) -> Result<CombinedHeader, anyhow::Error> {
        if !self.open_files.contains_key(&layer) {
            anyhow::ensure!(
                matches!(self.cold, ColdSource::Store(_)),
                "open_layer_file: layer {layer}: a shard-source pool has no combined store"
            );
            let opened = expert_ssd_store::open_combined(self.store_dir(), layer)?;
            self.open_files.insert(layer, opened);
        }
        Ok(self.open_files.get(&layer).unwrap().1)
    }

    /// Per-layer layout of one expert block for the tiered fetch: Store from the combined header,
    /// Shard from `ShardSource::layout` (native GGUF AOS bytes, gate|up|down back to back).
    fn tier_layout(&mut self, layer: usize) -> Result<TierLayout, anyhow::Error> {
        if let ColdSource::Shard(src) = &self.cold {
            let l = src
                .layout(layer)
                .ok_or_else(|| anyhow::anyhow!("shard source: layer {layer} has no routed expert tensors"))?;
            return Ok(TierLayout {
                gate_dtype: l.dtypes[0], up_dtype: l.dtypes[1], down_dtype: l.dtypes[2],
                gate_len: l.lens[0], up_len: l.lens[1], down_len: l.lens[2],
                block_len: l.block_len(),
            });
        }
        let hdr = self.open_layer_file(layer)?;
        Ok(TierLayout {
            gate_dtype: hdr.gate_dtype, up_dtype: hdr.up_dtype, down_dtype: hdr.down_dtype,
            gate_len: hdr.gate_record_len as usize, up_len: hdr.up_record_len as usize,
            down_len: hdr.down_record_len as usize,
            block_len: hdr.padded_block_len as usize,
        })
    }

    fn get_or_fetch_all_impl(
        &mut self, layer: usize, expert_idx: usize, record_stats: bool,
    ) -> Result<&CombinedExpertData, anyhow::Error> {
        if self.tiers.is_some() {
            return self.fetch_tiered(layer, expert_idx, record_stats);
        }
        debug_assert!(layer < self.n_layers && expert_idx < self.n_experts);
        self.tick += 1;
        let tick = self.tick;
        let key = (layer, expert_idx);

        let si = if let Some(&si) = self.key_to_slot.get(&key) {
            let slot_state = self.slots[si].as_ref().unwrap().state;
            match slot_state {
                SlotState::Occupied => {
                    let e = self.slots[si].as_mut().unwrap();
                    e.lru_tick = tick; e.batch_tick = self.batch_tick;
                    e.freq += 1;
                    self.hits += 1;
                    if record_stats {
                        if let Some(stats) = self.stats.as_mut() { stats.record_fetch(true, 0.0, expert_idx); }
                    }
                    si
                }
                SlotState::Candidate => {
                    // Partial hit: candidate had gate+up (or some prefix),
                    // read the remaining bytes to complete it. When
                    // partial_frac snaps to `padded_block_len` (true 1.0),
                    // `missing == 0` and we skip the read entirely —
                    // this is the clean "prefetch already read the whole
                    // block, just promote Candidate→Occupied" path.
                    let hdr = self.open_layer_file(layer)?;
                    let block_len = hdr.padded_block_len as usize;
                    let boundary = expert_ssd_store::partial_read_boundary(
                        &hdr, self.partial_frac,
                    );
                    let missing = block_len.saturating_sub(boundary);
                    let weight = missing as f64 / block_len as f64;

                    let ptr = self.slots[si].as_ref().unwrap().data;
                    if missing > 0 {
                        let (f, _) = self.open_files.get_mut(&layer).unwrap();
                        // SAFETY: this slot is exclusively owned by this call —
                        // it is registered in key_to_slot and not on free_list,
                        // so no other thread can be reading/writing its bytes
                        // concurrently (mirrors the `unsafe impl Send` reasoning
                        // above: cross-thread access is already serialized by
                        // the outer `with_decode_ssd_pool` Mutex).
                        // Slice spans to max_block_len so FILE_FLAG_NO_BUFFERING
                        // sector-padded reads (up to align_sector(missing)) never
                        // exceed the USM buffer.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(ptr.add(boundary), self.max_block_len.saturating_sub(boundary))
                        };
                        let read_t0 = if expert_ssd_store::ssd_pool_stats_enabled() { Some(std::time::Instant::now()) } else { None };
                        expert_ssd_store::read_expert_combined_into(f, &hdr, expert_idx, boundary..block_len, dst)?;
                        if let Some(read_t0) = read_t0 { record_candidate_complete_read(read_t0.elapsed().as_nanos() as u64); }
                    }

                    let e = self.slots[si].as_mut().unwrap();
                    e.state = SlotState::Occupied;
                    e.loaded_planes = PlaneMask::all();
                    e.combined = CombinedExpertData {
                        gate_dtype: hdr.gate_dtype, up_dtype: hdr.up_dtype, down_dtype: hdr.down_dtype,
                        data: ptr,
                        gate_len: hdr.gate_record_len as usize,
                        up_len: hdr.up_record_len as usize,
                        down_len: hdr.down_record_len as usize,
                    };
                    e.lru_tick = tick; e.batch_tick = self.batch_tick;
                    e.freq += 1;
                    self.misses += 1; // "call miss continues to count" per the plan
                    if record_stats {
                        if let Some(stats) = self.stats.as_mut() { stats.record_fetch(false, weight, expert_idx); }
                    }
                    si
                }
                SlotState::Pending => {
                    // DA-5: never block under the pool lock on an in-flight read.
                    return Err(anyhow::anyhow!("pending slot in locked path"));
                }
                SlotState::Free => unreachable!("Free slot must not be registered in key_to_slot"),
            }
        } else {
            self.misses += 1;
            self.trace_miss(layer, expert_idx);
            if record_stats {
                if let Some(stats) = self.stats.as_mut() { stats.record_fetch(false, 1.0, expert_idx); }
                // SMOE substitute scan (paper α)
                if let Some((sub_rank, alpha_miss, alpha_sub)) = self.scan_substitute(layer, expert_idx) {
                    if let Some(stats) = self.stats.as_mut() {
                        stats.record_substitute_scan(true, sub_rank, alpha_miss, alpha_sub);
                    }
                } else {
                    if let Some(stats) = self.stats.as_mut() {
                        stats.record_substitute_scan(false, 0, 0.0, 0.0);
                    }
                }
            }

            let hdr = self.open_layer_file(layer)?;
            let block_len = hdr.padded_block_len as usize;

            let si = self.acquire_slot_for_write(layer, expert_idx, block_len)?;
            let ptr = self.slots[si].as_ref().unwrap().data;
            let (f, _) = self.open_files.get_mut(&layer).unwrap();
            // SAFETY: `ptr` was just returned by `acquire_slot_for_write`,
            // which only hands back a slot that is either freshly allocated
            // or was exclusively popped off `free_list` — no other thread
            // holds a reference to these bytes yet (see the Send SAFETY
            // comment on `HostSoaPool` above for the cross-thread ordering
            // guarantee provided by the outer Mutex).
            // Full block read — block_len ≤ max_block_len, both sector-aligned.
            let dst = unsafe { std::slice::from_raw_parts_mut(ptr, self.max_block_len) };
            let read_t0 = if expert_ssd_store::ssd_pool_stats_enabled() { Some(std::time::Instant::now()) } else { None };
            expert_ssd_store::read_expert_combined_into(f, &hdr, expert_idx, 0..block_len, dst)?;
            if let Some(read_t0) = read_t0 { record_full_miss_read(read_t0.elapsed().as_nanos() as u64); }

            let e = self.slots[si].as_mut().unwrap();
            e.state = SlotState::Occupied;
            e.loaded_planes = PlaneMask::all();
            e.lru_tick = tick; e.batch_tick = self.batch_tick;
            e.combined = CombinedExpertData {
                gate_dtype: hdr.gate_dtype, up_dtype: hdr.up_dtype, down_dtype: hdr.down_dtype,
                data: ptr,
                gate_len: hdr.gate_record_len as usize,
                up_len: hdr.up_record_len as usize,
                down_len: hdr.down_record_len as usize,
            };
            self.key_to_slot.insert(key, si);
            si
        };
        Ok(&self.slots[si].as_ref().unwrap().combined)
    }

    /// Sharded-prefetch entry point: read only the first
    /// `self.partial_frac` portion (snapped to a plane boundary) of
    /// `expert_idx`'s block into a fresh `Candidate` slot. Used ONLY by the
    /// background predictive-prefetch worker (`SsdPrefetchState`) — never
    /// records into `PoolStats` (speculative work must not pollute the real
    /// hit/miss rate).
    /// Draws from the dedicated `prefetch_free_list`, never the main
    /// `free_list`; if that dedicated reserve is fully Candidate/Occupied
    /// (or `ssd_pool_prefetch_reserve_slots()` is configured to 0 — the
    /// "shared pool, no dedicated reserve" A/B leg), falls back to a
    /// single-victim evict. The scan range depends on whether a dedicated
    /// reserve exists at all: `prefetch_reserve_capacity > 0` restricts the
    /// scan to that SAME dedicated range so a wrong guess can only ever
    /// cost churn inside the reserve, never the base pool; with
    /// `prefetch_reserve_capacity == 0` there is no separate range to fall
    /// back to, so it evicts directly out of the base pool
    /// (`0..capacity`) — the same range/victim the real-miss fallback
    /// would pick, i.e. prefetch shares eviction cost with the main pool.
    /// Gives up for this round (`Ok(None)`) only if the chosen range has
    /// nothing `Occupied` to evict yet.
    pub fn get_or_fetch_partial(&mut self, layer: usize, expert_idx: usize) -> Result<Option<usize>, anyhow::Error> {
        debug_assert!(layer < self.n_layers && expert_idx < self.n_experts);
        // Prefetch is forced off on a tiered pool (slot memory is device-only: a CPU write would fault).
        debug_assert!(self.tiers.is_none(), "get_or_fetch_partial must be unreachable when tiered");
        if self.tiers.is_some() {
            return Ok(None);
        }
        let key = (layer, expert_idx);
        if self.key_to_slot.contains_key(&key) {
            return Ok(None); // already Candidate or Occupied, nothing to do
        }
        let si = match self.take_prefetch_free_slot() {
            Some(si) => si,
            None => {
                let range = if self.prefetch_reserve_capacity > 0 {
                    self.capacity..(self.capacity + self.prefetch_reserve_capacity)
                } else {
                    0..self.capacity
                };
                let victims = self.score_occupied_for_evict(1, range);
                let Some(&si) = victims.first() else {
                    return Ok(None); // nothing evictable in range right now: give up this round
                };
                self.trace_evict(si, "prefetch_evict");
                if let Some(s) = self.slots[si].as_mut() {
                    self.key_to_slot.remove(&(s.layer, s.expert_idx));
                }
                si
            }
        };

        let hdr = self.open_layer_file(layer)?;
        let boundary = expert_ssd_store::partial_read_boundary(
            &hdr, self.partial_frac,
        );
        let block_len = hdr.padded_block_len as usize;

        // Reuse-vs-fresh-malloc, same as acquire_slot_for_write, but the
        // slot came straight from free_list here so there's no key removal.
        // Allocate at the uniform max_block_len (not this fetch's block_len)
        // so a later promotion to Occupied never needs a resize — see the
        // `max_block_len` field doc / plan §1.1 addendum.
        let reuse_ptr = self.slots[si].as_ref()
            .and_then(|s| if s.data_len >= block_len { Some(s.data) } else { None });
        let ptr = if let Some(old_ptr) = reuse_ptr {
            let old = self.slots[si].take().unwrap();
            std::mem::forget(old);
            old_ptr
        } else {
            if self.slots[si].is_some() {
                let _old = self.slots[si].take();
            }
            let p = raw_malloc_device(self.max_block_len);
            if p.is_null() {
                return Err(anyhow::anyhow!("USM alloc failed ({} bytes)", self.max_block_len));
            }
            p
        };

        let (f, _) = self.open_files.get_mut(&layer).unwrap();
        // SAFETY: `ptr` came from `take_free_slot()` (exclusively owned,
        // not yet registered in `key_to_slot`) or a fresh malloc — no other
        // thread can be touching these bytes; cross-thread access to the
        // pool overall is already serialized by the outer Mutex (see the
        // `unsafe impl Send for HostSoaPool` comment above).
        // Slice spans to max_block_len for sector-padded read headroom.
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr, self.max_block_len) };
        let read_t0 = if expert_ssd_store::ssd_pool_stats_enabled() { Some(std::time::Instant::now()) } else { None };
        expert_ssd_store::read_expert_combined_into(f, &hdr, expert_idx, 0..boundary, dst)?;
        super::ssd_io_pool::record_locked_prefetch_read();
        if let Some(read_t0) = read_t0 { record_prefetch_first_read(read_t0.elapsed().as_nanos() as u64); }

        let loaded_planes = if boundary >= hdr.padded_block_len as usize {
            PlaneMask::all()
        } else if boundary >= (hdr.gate_record_len + hdr.up_record_len) as usize {
            PlaneMask(PlaneMask::GATE | PlaneMask::UP)
        } else if boundary >= hdr.gate_record_len as usize {
            PlaneMask(PlaneMask::GATE)
        } else {
            PlaneMask::none()
        };

        self.tick += 1;
        self.slots[si] = Some(PoolSlot {
            layer, expert_idx, lru_tick: self.tick, batch_tick: self.batch_tick, freq: 1,
            data: ptr, data_len: self.max_block_len,
            combined: CombinedExpertData {
                gate_dtype: hdr.gate_dtype, up_dtype: hdr.up_dtype, down_dtype: hdr.down_dtype,
                data: ptr,
                gate_len: hdr.gate_record_len as usize,
                up_len: hdr.up_record_len as usize,
                down_len: hdr.down_record_len as usize,
            },
            state: SlotState::Candidate,
            loaded_planes,
            owned: true,
            pending_from: SlotState::Free,
        });
        self.key_to_slot.insert(key, si);
        self.track_pending_candidate(layer, expert_idx);
        Ok(Some(si))
    }

    /// Reclaim a previously-issued `Candidate` slot that was never promoted
    /// to `Occupied` (the predicted next-layer expert wasn't actually
    /// selected by the real top-k) back to `Free`. No-op if the slot has
    /// since been promoted to `Occupied` or already reclaimed. Called by the
    /// prefetch worker at the start of each new `try_prefetch` round, per
    /// the plan's "handling of wrong guesses" section.
    pub fn reclaim_if_still_candidate(&mut self, layer: usize, expert_idx: usize) {
        if let Some(&si) = self.key_to_slot.get(&(layer, expert_idx)) {
            if self.slots[si].as_ref().map(|s| s.state) == Some(SlotState::Candidate) {
                self.reclaim_slot_to_free(si);
            }
        }
    }

    /// Reclaim every `(layer, expert_idx)` in `pending_candidates` (see that
    /// field's doc comment) that is still sitting in a `Candidate` slot, then
    /// clear the list. Pool-owned rather than worker-thread-local so a
    /// `Candidate` issued by the last prefetch of a step survives the
    /// `SsdPrefetchState` teardown/recreate boundary instead of leaking —
    /// the next step's worker (or this call, wherever it's driven from) will
    /// still find and reclaim it here.
    pub fn reclaim_pending_candidates(&mut self) {
        let pending = std::mem::take(&mut self.pending_candidates);
        for (layer, e) in pending {
            self.reclaim_if_still_candidate(layer, e);
        }
    }

    /// Record that `(layer, expert_idx)` was just issued as a `Candidate`
    /// slot by a prefetch round, so a later `reclaim_pending_candidates`
    /// call can clean it up if it was never promoted to `Occupied`.
    fn track_pending_candidate(&mut self, layer: usize, expert_idx: usize) {
        self.pending_candidates.push((layer, expert_idx));
    }

    /// Evict-thread entry point: if `free_list` is below `reserve`, score
    /// and reclaim enough `Occupied` slots to refill it. Capped at
    /// `ssd_pool_evict_thread_batch()` per call (default 100) so a large
    /// deficit (e.g. right after startup) is closed over several thread
    /// invocations instead of one big evict off a single stale scoring
    /// snapshot. Returns the number of slots actually reclaimed (may be less
    /// than needed if there aren't enough eligible `Occupied` slots this batch).
    pub fn refill_free_reserve(&mut self) -> usize {
        let deficit = {
            let free_len = self.free_list.lock().unwrap().len();
            self.reserve.saturating_sub(free_len)
        };
        if deficit == 0 { return 0; }
        let batch = expert_ssd_store::ssd_pool_evict_thread_batch().max(1);
        let victims = self.score_occupied_for_evict(deficit.min(batch), 0..self.capacity);
        let n = victims.len();
        for v in victims {
            self.trace_evict(v, "evict_thread");
            self.reclaim_slot_to_free(v);
        }
        n
    }

    // ------------------------------------------------------------------
    // Unlocked-read primitives (task 10-14-ssd-pool-unlocked-read, C1):
    // claim (locked) -> read (unlocked, `ReadJob`s) -> publish (locked).
    // ------------------------------------------------------------------

    /// True when `claim_layer` may be used (non-tiered, non-table pool).
    pub fn unlocked_eligible(&self) -> bool {
        self.tiers.is_none() && self.table.is_none()
    }

    /// Store directory + header of an opened layer (for IO-thread reads).
    pub fn layer_store_info(&self, layer: usize) -> Option<(PathBuf, CombinedHeader)> {
        self.open_files.get(&layer).map(|(_, h)| (self.store_dir().to_path_buf(), *h))
    }

    /// Shared generation counter + Condvar; bumped by `publish` and claim rollback.
    pub fn generation(&self) -> Arc<(Mutex<u64>, Condvar)> {
        self.gen_cv.clone()
    }

    fn current_generation(&self) -> u64 {
        *self.gen_cv.0.lock().unwrap()
    }

    fn bump_generation(&self) {
        *self.gen_cv.0.lock().unwrap() += 1;
        self.gen_cv.1.notify_all();
    }

    fn combined_from_hdr(hdr: &CombinedHeader, ptr: *mut u8) -> CombinedExpertData {
        CombinedExpertData {
            gate_dtype: hdr.gate_dtype, up_dtype: hdr.up_dtype, down_dtype: hdr.down_dtype,
            data: ptr,
            gate_len: hdr.gate_record_len as usize,
            up_len: hdr.up_record_len as usize,
            down_len: hdr.down_record_len as usize,
        }
    }

    /// Resolve every `wanted` (flattened (t,k), legacy order) entry of `layer`
    /// under the caller's pool lock, doing per entry exactly the bookkeeping
    /// `get_or_fetch_all_impl` does (C1-A) but leaving the SSD reads to the
    /// returned `ReadJob`s. Slots needing a read become `Pending`.
    ///
    /// GPU-safety invariant (plan.md section 3, DA-1): a victim chosen here (via
    /// `acquire_slot_for_write`) is never read by a still-running kernel,
    /// because `score_occupied_for_evict` skips every slot whose `batch_tick`
    /// equals the current one and every non-Occupied slot, and `begin_batch`
    /// (which advances `batch_tick`) only runs after a host-blocking read of
    /// the previous layer's router output that retires all earlier kernels on
    /// the single in-order queue. Pending slots carry the current `batch_tick`
    /// and are not Occupied, so they are never victims either.
    ///
    /// On `Err` every slot this call made Pending is rolled back (C1-R).
    pub fn claim_layer(
        &mut self, layer: usize, wanted: &[usize], smoe_max_alpha: Option<f32>,
        row_k: Option<usize>,
    ) -> Result<LayerClaim, anyhow::Error> {
        if !self.unlocked_eligible() {
            return Err(anyhow::anyhow!("claim_layer: tiered/table pool is not unlocked-eligible"));
        }
        let mut claim = LayerClaim {
            resolved: Vec::with_capacity(wanted.len()),
            jobs: Vec::new(),
            foreign: Vec::new(),
            generation: self.current_generation(),
        };
        let mut made: Vec<usize> = Vec::new();
        for (i, &e) in wanted.iter().enumerate() {
            let row = row_k.map(|k| i / k.max(1));
            match self.claim_one(layer, e, smoe_max_alpha, row, &mut claim, &mut made) {
                Ok(eff) => claim.resolved.push(eff),
                Err(err) => {
                    for si in made {
                        self.reclaim_slot_to_free(si);
                    }
                    self.bump_generation();
                    return Err(err);
                }
            }
        }
        Ok(claim)
    }

    fn claim_one(
        &mut self, layer: usize, expert_idx: usize, smoe_max_alpha: Option<f32>,
        row: Option<usize>, claim: &mut LayerClaim, made: &mut Vec<usize>,
    ) -> Result<usize, anyhow::Error> {
        debug_assert!(layer < self.n_layers && expert_idx < self.n_experts);
        let expert_idx = match smoe_max_alpha {
            Some(a) => self.try_smoe_substitute_row(layer, expert_idx, row, a).unwrap_or(expert_idx),
            None => expert_idx,
        };
        self.tick += 1;
        let tick = self.tick;
        let key = (layer, expert_idx);
        let claimed_at = if expert_ssd_store::ssd_pool_stats_enabled() { Some(std::time::Instant::now()) } else { None };

        if let Some(&si) = self.key_to_slot.get(&key) {
            let state = self.slots[si].as_ref().unwrap().state;
            match state {
                SlotState::Occupied => self.touch_hit(si, tick, expert_idx),
                SlotState::Pending if made.contains(&si) => self.touch_hit(si, tick, expert_idx),
                SlotState::Pending => claim.foreign.push(expert_idx),
                SlotState::Candidate => {
                    let hdr = self.open_layer_file(layer)?;
                    let block_len = hdr.padded_block_len as usize;
                    let boundary = expert_ssd_store::partial_read_boundary(
                        &hdr, self.partial_frac,
                    );
                    let missing = block_len.saturating_sub(boundary);
                    let weight = missing as f64 / block_len as f64;
                    let ptr = self.slots[si].as_ref().unwrap().data;
                    let batch_tick = self.batch_tick;
                    let e = self.slots[si].as_mut().unwrap();
                    e.lru_tick = tick; e.batch_tick = batch_tick;
                    e.freq += 1;
                    if missing > 0 {
                        e.state = SlotState::Pending;
                        e.pending_from = SlotState::Candidate;
                        made.push(si);
                        claim.jobs.push(ReadJob {
                            slot: si, layer, expert_idx, range: boundary..block_len,
                            dst: SendPtr(unsafe { ptr.add(boundary) }),
                            dst_cap: self.max_block_len.saturating_sub(boundary),
                            kind: ReadKind::CandidateComplete, claimed_at,
                        });
                    } else {
                        e.state = SlotState::Occupied;
                        e.loaded_planes = PlaneMask::all();
                        e.combined = Self::combined_from_hdr(&hdr, ptr);
                    }
                    self.misses += 1;
                    if let Some(stats) = self.stats.as_mut() { stats.record_fetch(false, weight, expert_idx); }
                }
                SlotState::Free => unreachable!("Free slot must not be registered in key_to_slot"),
            }
        } else {
            self.misses += 1;
            self.trace_miss(layer, expert_idx);
            if self.stats.is_some() {
                let scan = self.scan_substitute(layer, expert_idx);
                if let Some(stats) = self.stats.as_mut() {
                    stats.record_fetch(false, 1.0, expert_idx);
                    match scan {
                        Some((sub_rank, alpha_miss, alpha_sub)) =>
                            stats.record_substitute_scan(true, sub_rank, alpha_miss, alpha_sub),
                        None => stats.record_substitute_scan(false, 0, 0.0, 0.0),
                    }
                }
            }
            let hdr = self.open_layer_file(layer)?;
            let block_len = hdr.padded_block_len as usize;
            let si = self.acquire_slot_for_write(layer, expert_idx, block_len)?;
            let e = self.slots[si].as_mut().unwrap();
            e.state = SlotState::Pending;
            e.pending_from = SlotState::Free;
            let ptr = e.data;
            self.key_to_slot.insert(key, si);
            made.push(si);
            claim.jobs.push(ReadJob {
                slot: si, layer, expert_idx, range: 0..block_len,
                dst: SendPtr(ptr), dst_cap: self.max_block_len,
                kind: ReadKind::FullMiss, claimed_at,
            });
        }
        Ok(expert_idx)
    }

    /// Occupied-hit bookkeeping, identical to the `get_or_fetch_all_impl` hit arm.
    fn touch_hit(&mut self, si: usize, tick: u64, expert_idx: usize) {
        let batch_tick = self.batch_tick;
        let e = self.slots[si].as_mut().unwrap();
        e.lru_tick = tick; e.batch_tick = batch_tick;
        e.freq += 1;
        self.hits += 1;
        if let Some(stats) = self.stats.as_mut() { stats.record_fetch(true, 0.0, expert_idx); }
    }

    /// Finish every claimed job after its (unlocked) read: Ok -> Occupied with
    /// all planes + read-kind counter; Err -> `reclaim_slot_to_free` (key
    /// removed). Bumps the generation once and returns the first Err after all
    /// jobs are handled.
    pub fn publish(&mut self, jobs: &[ReadJob], results: &[Result<(), anyhow::Error>]) -> Result<(), anyhow::Error> {
        debug_assert_eq!(jobs.len(), results.len());
        let mut first_err: Option<anyhow::Error> = None;
        for (job, res) in jobs.iter().zip(results.iter()) {
            let is_pending = matches!(self.slots[job.slot].as_ref(), Some(s) if s.state == SlotState::Pending);
            let hdr = self.open_files.get(&job.layer).map(|(_, h)| *h);
            match (res, hdr) {
                (Ok(()), Some(hdr)) if is_pending => {
                    let e = self.slots[job.slot].as_mut().unwrap();
                    let ptr = e.data;
                    e.state = SlotState::Occupied;
                    e.loaded_planes = PlaneMask::all();
                    e.combined = Self::combined_from_hdr(&hdr, ptr);
                    if let Some(t0) = job.claimed_at {
                        let nanos = t0.elapsed().as_nanos() as u64;
                        match job.kind {
                            ReadKind::FullMiss => record_full_miss_read(nanos),
                            ReadKind::CandidateComplete => record_candidate_complete_read(nanos),
                            ReadKind::PrefetchFirst => record_prefetch_first_read(nanos),
                        }
                    }
                }
                (res, _) => {
                    if first_err.is_none() {
                        first_err = Some(match res {
                            Err(e) => anyhow::anyhow!("{e:#}"),
                            Ok(()) => anyhow::anyhow!("publish: slot {} not Pending or layer {} header missing", job.slot, job.layer),
                        });
                    }
                    if is_pending {
                        self.reclaim_slot_to_free(job.slot);
                    }
                }
            }
        }
        self.bump_generation();
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Occupied-only lookup with NO bookkeeping (no tick/freq/hit change), so the
    /// unlocked collect step leaves LRU/eviction state exactly as the claim did.
    pub fn peek_ready(&self, layer: usize, expert_idx: usize) -> Option<CombinedExpertData> {
        let &si = self.key_to_slot.get(&(layer, expert_idx))?;
        let s = self.slots[si].as_ref()?;
        if s.state != SlotState::Occupied {
            return None;
        }
        Some(s.combined.clone())
    }

    /// Occupied-only lookup (touches like a hit); `None` for absent, Candidate or Pending.
    pub fn lookup_ready(&mut self, layer: usize, expert_idx: usize) -> Option<CombinedExpertData> {
        let &si = self.key_to_slot.get(&(layer, expert_idx))?;
        if self.slots[si].as_ref()?.state != SlotState::Occupied {
            return None;
        }
        self.tick += 1;
        let tick = self.tick;
        self.touch_hit(si, tick, expert_idx);
        Some(self.slots[si].as_ref().unwrap().combined.clone())
    }

    /// WP2 prefetch claim (locked): pick the slot exactly as `get_or_fetch_partial`
    /// does (`take_prefetch_free_slot`, else its range-evict), register the key as
    /// `Pending` and return the `0..boundary` read to run with NO lock held.
    /// `None` when tiered, the key is already present (Occupied / Candidate /
    /// Pending), the layer file cannot be opened, or no slot is available.
    ///
    /// GPU-safety (plan.md section 3 rule 3, DA-1): a range-evict victim is
    /// Occupied with `batch_tick < current` (`score_occupied_for_evict` skips the
    /// current tick), so no running kernel reads it, whichever thread claims.
    pub fn claim_partial(&mut self, layer: usize, expert_idx: usize) -> Option<ReadJob> {
        debug_assert!(layer < self.n_layers && expert_idx < self.n_experts);
        if self.tiers.is_some() {
            return None;
        }
        let key = (layer, expert_idx);
        if self.key_to_slot.contains_key(&key) {
            return None;
        }
        let hdr = self.open_layer_file(layer).ok()?;
        let si = match self.take_prefetch_free_slot() {
            Some(si) => si,
            None => {
                let range = if self.prefetch_reserve_capacity > 0 {
                    self.capacity..(self.capacity + self.prefetch_reserve_capacity)
                } else {
                    0..self.capacity
                };
                let victims = self.score_occupied_for_evict(1, range);
                let &si = victims.first()?;
                self.trace_evict(si, "prefetch_evict");
                if let Some(s) = self.slots[si].as_mut() {
                    self.key_to_slot.remove(&(s.layer, s.expert_idx));
                }
                si
            }
        };
        let boundary = expert_ssd_store::partial_read_boundary(&hdr, self.partial_frac);
        let block_len = hdr.padded_block_len as usize;
        let reuse_ptr = self.slots[si].as_ref()
            .and_then(|s| if s.data_len >= block_len { Some(s.data) } else { None });
        let ptr = if let Some(old_ptr) = reuse_ptr {
            let old = self.slots[si].take().unwrap();
            std::mem::forget(old); // buffer reused below
            old_ptr
        } else {
            if self.slots[si].is_some() {
                let _old = self.slots[si].take();
            }
            let p = raw_malloc_device(self.max_block_len);
            if p.is_null() {
                self.reclaim_slot_to_free(si);
                return None;
            }
            p
        };
        self.tick += 1;
        self.slots[si] = Some(PoolSlot {
            layer, expert_idx, lru_tick: self.tick, batch_tick: self.batch_tick, freq: 1,
            data: ptr, data_len: self.max_block_len,
            combined: Self::combined_from_hdr(&hdr, ptr),
            state: SlotState::Pending,
            loaded_planes: PlaneMask::none(),
            owned: true,
            pending_from: SlotState::Free,
        });
        self.key_to_slot.insert(key, si);
        let now = PREFETCH_INFLIGHT.fetch_add(1, Ordering::Relaxed) + 1;
        PREFETCH_INFLIGHT_MAX.fetch_max(now, Ordering::Relaxed);
        Some(ReadJob {
            slot: si, layer, expert_idx, range: 0..boundary,
            dst: SendPtr(ptr), dst_cap: self.max_block_len,
            kind: ReadKind::PrefetchFirst,
            claimed_at: if expert_ssd_store::ssd_pool_stats_enabled() { Some(std::time::Instant::now()) } else { None },
        })
    }

    /// WP2 prefetch publish (locked): `Ok` -> the slot becomes a `Candidate`
    /// holding the planes below `range.end`, tracked for reclaim; `Err` -> the slot
    /// returns to its origin free list and the key is removed. Bumps the
    /// generation either way (wakes a main-path waiter on this Pending key).
    pub fn publish_candidate(&mut self, job: &ReadJob, res: Result<(), anyhow::Error>) -> Result<(), anyhow::Error> {
        PREFETCH_INFLIGHT.fetch_sub(1, Ordering::Relaxed);
        let is_pending = matches!(self.slots[job.slot].as_ref(), Some(s) if s.state == SlotState::Pending);
        let hdr = self.open_files.get(&job.layer).map(|(_, h)| *h);
        let out = match (res, hdr) {
            (Ok(()), Some(hdr)) if is_pending => {
                let boundary = job.range.end;
                let loaded_planes = if boundary >= hdr.padded_block_len as usize {
                    PlaneMask::all()
                } else if boundary >= (hdr.gate_record_len + hdr.up_record_len) as usize {
                    PlaneMask(PlaneMask::GATE | PlaneMask::UP)
                } else if boundary >= hdr.gate_record_len as usize {
                    PlaneMask(PlaneMask::GATE)
                } else {
                    PlaneMask::none()
                };
                let e = self.slots[job.slot].as_mut().unwrap();
                e.state = SlotState::Candidate;
                e.loaded_planes = loaded_planes;
                e.combined = Self::combined_from_hdr(&hdr, e.data);
                self.track_pending_candidate(job.layer, job.expert_idx);
                if let Some(t0) = job.claimed_at {
                    record_prefetch_first_read(t0.elapsed().as_nanos() as u64);
                }
                Ok(())
            }
            (res, _) => {
                if is_pending {
                    self.reclaim_slot_to_free(job.slot);
                }
                match res {
                    Err(e) => Err(e),
                    Ok(()) => Err(anyhow::anyhow!("publish_candidate: slot {} not Pending or layer {} header missing", job.slot, job.layer)),
                }
            }
        };
        self.bump_generation();
        out
    }

    /// Record that the dedicated evict thread's `try_evict` request actually
    /// ran `refill_free_reserve()` (not dropped by backpressure). No-op when
    /// `LAIATH_SSD_POOL_STATS` is off.
    pub fn record_evict_thread_invoked(&mut self) {
        if let Some(stats) = self.stats.as_mut() { stats.evict_thread_invoked += 1; }
    }

    /// Record that `try_evict` was dropped because the previous evict
    /// request hadn't finished yet (backpressure skip). No-op when
    /// `LAIATH_SSD_POOL_STATS` is off.
    pub fn record_evict_thread_skipped(&mut self) {
        if let Some(stats) = self.stats.as_mut() { stats.evict_thread_skipped += 1; }
    }

    pub fn warm_seed(&mut self, layer: usize, hottest: &[usize]) -> Result<(), anyhow::Error> {
        self.begin_batch();
        for &expert_idx in hottest {
            self.get_or_fetch_all(layer, expert_idx)?;
        }
        Ok(())
    }

    /// Per-layer fair share of the pool's total capacity — used by
    /// `warm_start_decode_pool_from_heat` to bound how many experts a
    /// single layer's warm-seed may insert. The pool is one flat LRU
    /// across all layers (`self.capacity` is the *base* slot count, i.e.
    /// excluding the separate `prefetch_reserve_capacity` — warm-seeding is
    /// unrelated to prefetch, so only the base pool's fair share matters
    /// here), so without dividing by `n_layers` a per-layer top-K of "all
    /// experts this layer touched" (up to `n_experts`, always << capacity)
    /// is not actually bounded — warm-seeding layer N+1 evicts layer N's
    /// just-seeded entries before decode ever reads them.
    pub fn capacity(&self, _layer: usize) -> usize { self.capacity / self.n_layers.max(1) }
    pub fn snapshot(&self) -> (u64, u64) { (self.hits, self.misses) }
}

/// Prefetch reads currently between claim and publish, and its high-water mark
/// (V04 `prefetch_unlocked_inflight_le_p`; R14: <= min(P, IO threads)).
static PREFETCH_INFLIGHT: AtomicU64 = AtomicU64::new(0);
pub static PREFETCH_INFLIGHT_MAX: AtomicU64 = AtomicU64::new(0);
/// Prefetch `read_batch` wall, 1-job rounds / >= 2-job rounds (ns, calls).
static PREFETCH_ROUND1_NANOS: AtomicU64 = AtomicU64::new(0);
static PREFETCH_ROUND1_CALLS: AtomicU64 = AtomicU64::new(0);
static PREFETCH_ROUND2_NANOS: AtomicU64 = AtomicU64::new(0);
static PREFETCH_ROUND2_CALLS: AtomicU64 = AtomicU64::new(0);

/// WP2/R14 prefetch worker body (unlocked form): one round = ONE claim lock for
/// up to `min(p, io.threads())` predicted experts of `layer` that are not yet in
/// the pool, ONE `read_batch` with no lock held (job 0 inline, the rest in
/// parallel on the shared IO pool), then ONE publish lock making each a
/// `Candidate`. `with_pool` is the same accessor shape `fetch_layer_unlocked`
/// takes. A failed read rolls back only that expert.
pub fn prefetch_layer_unlocked<W>(
    with_pool: W, io: &super::ssd_io_pool::SsdIoPool, layer: usize, candidates: &[usize], p: usize,
) where
    W: Fn(&mut dyn FnMut(&mut HostSoaPool) -> Result<(), anyhow::Error>) -> Result<(), anyhow::Error>,
{
    let p = p.min(io.threads());
    // Phase 1: one lock, claim every predicted-missing expert (up to p).
    let mut jobs: Vec<ReadJob> = Vec::new();
    let mut files: Option<super::ssd_io_pool::LayerFiles> = None;
    let r = with_pool(&mut |pool| {
        jobs.clear();
        files = None;
        let mut count = 0usize;
        for &e in candidates {
            if count >= p { break; }
            if pool.contains(layer, e) { continue; }
            count += 1; // legacy parity: a present-check miss counts even when no slot was available
            if let Some(job) = pool.claim_partial(layer, e) {
                jobs.push(job);
            }
        }
        if jobs.is_empty() { return Ok(()); }
        match pool.layer_store_info(layer) {
            Some((dir, hdr)) => files = Some(super::ssd_io_pool::LayerFiles { dir, hdrs: HashMap::from([(layer, hdr)]) }),
            None => {
                // Unreachable (claim_partial opened the layer file); never leave a Pending slot behind.
                for job in jobs.drain(..) {
                    let _ = pool.publish_candidate(&job, Err(anyhow::anyhow!("no store info for layer {layer}")));
                }
            }
        }
        Ok(())
    });
    if r.is_err() || jobs.is_empty() { return; }
    let Some(files) = files else { return };
    // Phase 2: one read_batch, no lock (job 0 inline, the rest on the IO pool in parallel).
    let round_t0 = std::time::Instant::now();
    let mut results = io.read_batch(&jobs, &files).into_iter();
    let round_ns = round_t0.elapsed().as_nanos() as u64;
    if jobs.len() == 1 {
        PREFETCH_ROUND1_NANOS.fetch_add(round_ns, Ordering::Relaxed);
        PREFETCH_ROUND1_CALLS.fetch_add(1, Ordering::Relaxed);
    } else {
        PREFETCH_ROUND2_NANOS.fetch_add(round_ns, Ordering::Relaxed);
        PREFETCH_ROUND2_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    // Phase 3: one lock, publish every job in order.
    let _ = with_pool(&mut |pool| {
        for job in &jobs {
            let res = results.next().unwrap_or_else(|| Err(anyhow::anyhow!("prefetch read_batch returned no result")));
            let _ = pool.publish_candidate(job, res);
        }
        Ok(())
    });
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::model::expert_ssd_store::{self, write_expert_record_file_for_test};

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tier_counter_fields_reserved_keys() {
        let c = TableCounters {
            steps: 4, promotions: 3, demotions: 2, scans: 10, scan_idle: 1, stop_free_host: 2, stop_pm: 3,
            stop_score: 1, stop_no_victim: 1, scan_full: 2, promo_started: 5, promo_free_slot: 1, seed_started: 2,
            promo_aborted: 1, b_orphan: 1, demo_scan: 1, demo_seed: 1, ..Default::default()
        };
        let s = tier_counter_fields(&c, 1, 2048, 100, 10);
        assert!(s.starts_with(" scans=10 scan_idle=1 stop_free_host=2 stop_pm=3 stop_score=1 stop_no_victim=1 scan_full=2 "));
        // promo_bytes = 3*2048, demo_bytes = 2*2048, pcie = (100+3+2+10)*2048/1024/4 = 57
        assert!(s.ends_with(
            " promo_started=5 promo_free_slot=1 seed_started=2 promo_aborted=1 b_orphan=1 promo_inflight=1 \
             demo_scan=1 demo_seed=1 promo_bytes=6144 demo_bytes=4096 pcie_est_kb_step=57"
        ));
        // steps == 0 divides by 1
        let z = tier_counter_fields(&TableCounters::default(), 0, 1024, 1, 0);
        assert!(z.ends_with(" pcie_est_kb_step=1"));
        // no new key equals or ends with an existing stats key; appended after them, first-match keeps old values
        let reserved = "steps promotions demotions deferred_pinned maint_errors vram_reads host_reads smoe_subs host_demand \
            verify_mismatch shadow_checks shadow_mismatch maint_us_med maint_block_us accounting_ok pf_issued pf_useful \
            pf_late pf_wasted pf_bytes pf_skipped pf_drain_n pf_drain_us_max pf_drain_timeouts demote_d2h demote_blocking \
            a b c sel maint_pres \
            maint_posts maint_post_flush maint_post_err barrier_us_sum barrier_waits";
        for tok in s.split_whitespace() {
            let key = tok.split('=').next().unwrap();
            for r in reserved.split_whitespace() {
                assert!(key != r && !key.ends_with(r), "key {key} equals or ends with reserved {r}");
            }
        }
        let line = format!("[moe_tiers] table stats steps=4 promotions=3 demotions=2 host_reads=100{s}");
        let first = |k: &str| {
            let p = line.find(&format!(" {k}=")).unwrap() + k.len() + 2;
            line[p..].split_whitespace().next().unwrap().to_string()
        };
        assert_eq!((first("promotions").as_str(), first("host_reads").as_str()), ("3", "100"));
    }

    /// WP-S1q78 C5/C6/C7b: pending-post transitions of the overlapped maintenance (pure state, no GPU).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn maint_post_pending_transitions() {
        let mut p = MaintPending::default();
        // checks `consume()` with nothing pending counts nothing; the knob-off guarantee is the single gated
        // call site in qwen4exp_verify.rs (`maint_pre && knob`)
        assert!(!p.consume(PostKind::Drained) && !p.consume(PostKind::Flush) && !p.consume(PostKind::Err));
        assert_eq!((p.pres, p.posts, p.flushes, p.errs), (0, 0, 0, 0));
        // pre sets, post(drained) consumes once
        p.pre();
        assert!(p.pending);
        assert!(p.consume(PostKind::Drained));
        assert!(!p.pending && !p.consume(PostKind::Drained), "a post is consumed exactly once");
        // a draft error runs post(drained = false) and counts maint_post_err
        p.pre();
        assert!(p.consume(PostKind::Err));
        // a serial flush
        p.pre();
        assert!(p.consume(PostKind::Flush));
        assert_eq!((p.pres, p.posts, p.flushes, p.errs), (3, 1, 1, 1));
        assert_eq!(p.posts + p.flushes + p.errs, p.pres, "every pre consumed exactly once");
        assert_eq!(p.fields(), " maint_pres=3 maint_posts=1 maint_post_flush=1 maint_post_err=1");
        // positive control: a pre whose post is never consumed breaks the invariant
        p.pre();
        assert_ne!(p.posts + p.flushes + p.errs, p.pres);
    }

    /// WP-S1q91 (plan 45 C6): fallback reason per flag, first true wins (pure, no GPU).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn maint_overlap_fallback_reasons() {
        assert_eq!(maint_overlap_fallback(false, false, false), None);
        assert_eq!(maint_overlap_fallback(true, false, false), Some("cpu_experts"));
        assert_eq!(maint_overlap_fallback(false, true, false), Some("q4e_smoe"));
        assert_eq!(maint_overlap_fallback(false, false, true), Some("table_prefetch"));
        assert_eq!(maint_overlap_fallback(true, true, true), Some("cpu_experts"));
        assert_eq!(maint_overlap_fallback(false, true, true), Some("q4e_smoe"));
    }

    fn synth_q4k(seed: u8, n_blocks: usize) -> Vec<u8> {
        (0..n_blocks * 144).map(|i| seed.wrapping_add(i as u8)).collect()
    }

    fn make_perkind_files(dir: &std::path::Path, layer: usize, n_experts: usize) {
        for kind in [expert_ssd_store::ExpertKind::Gate,
                     expert_ssd_store::ExpertKind::Up,
                     expert_ssd_store::ExpertKind::Down] {
            let experts: Vec<Vec<u8>> = (0..n_experts)
                .map(|i| synth_q4k((layer * 10 + i) as u8, 2)).collect();
            write_expert_record_file_for_test(dir, layer, kind, 12, &experts).unwrap();
        }
    }

    pub(crate) fn test_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("hp_comb_{}_{}", std::process::id(), name));
        let _ = std::fs::remove_dir_all(&dir); dir
    }

    /// The legacy pool allocates via `raw_malloc_device`, which returns null unless the SYCL
    /// queue exists; with `LAIATH_TEST_GPU=1` the legacy tests bring up a `GpuDevice` first
    /// (without it they fail with "USM alloc failed", as at base).
    pub(crate) fn legacy_gpu() -> Option<laiath_kernels::gpu::GpuDevice> {
        if std::env::var("LAIATH_TEST_GPU").ok().as_deref() == Some("1") {
            laiath_kernels::gpu::GpuDevice::init().ok()
        } else {
            None
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn combined_fetch_round_trips() {
        let _gpu = legacy_gpu();
        let dir = test_dir("rt");
        make_perkind_files(&dir, 0, 4);
        expert_ssd_store::convert_layer_to_combined(&dir, 0).unwrap();
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 1.0);
        pool.begin_batch();
        for e in 0..4 {
            let c = pool.get_or_fetch_all(0, e).unwrap();
            assert!(c.gate_len > 0 && c.up_len > 0 && c.down_len > 0);
            assert_eq!(c.gate_dtype, 12);
        }
        assert_eq!(pool.snapshot(), (0, 4));
        // Second fetch should be hits
        pool.begin_batch();
        pool.get_or_fetch_all(0, 0).unwrap();
        assert_eq!(pool.snapshot(), (1, 4));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cross_layer_lru() {
        let _gpu = legacy_gpu();
        let dir = test_dir("xlru");
        make_perkind_files(&dir, 0, 3); make_perkind_files(&dir, 1, 3);
        expert_ssd_store::convert_layer_to_combined(&dir, 0).unwrap();
        expert_ssd_store::convert_layer_to_combined(&dir, 1).unwrap();
        let mut pool = HostSoaPool::new(dir.clone(), 2, 3, 0.5); // capacity = 3
        pool.begin_batch();
        pool.get_or_fetch_all(0, 0).unwrap();
        pool.get_or_fetch_all(0, 1).unwrap();
        pool.get_or_fetch_all(0, 2).unwrap();
        pool.begin_batch();
        pool.get_or_fetch_all(1, 0).unwrap(); // evicts layer0/0
        pool.begin_batch();
        let (_, mb) = pool.snapshot();
        pool.get_or_fetch_all(0, 0).unwrap(); // should be a miss
        assert_eq!(pool.snapshot().1, mb + 1, "evicted entry should miss");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn oversized_batch_errors() {
        let _gpu = legacy_gpu();
        let dir = test_dir("os"); make_perkind_files(&dir, 0, 4);
        expert_ssd_store::convert_layer_to_combined(&dir, 0).unwrap();
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 0.5); // capacity = 2, reserve = 0
        pool.begin_batch();
        pool.get_or_fetch_all(0, 0).unwrap();
        pool.get_or_fetch_all(0, 1).unwrap();
        // Both slots are Occupied and touched in this batch (batch_tick ==
        // current), so score_occupied_for_evict finds nothing eligible and
        // acquire_slot_for_write returns an error instead of panicking.
        match pool.get_or_fetch_all(0, 2) {
            Err(err) => assert!(err.to_string().contains("capacity"), "unexpected error: {err}"),
            Ok(_) => panic!("expected an error, got Ok"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn candidate_promotes_to_occupied_on_real_hit() {
        let _gpu = legacy_gpu();
        let dir = test_dir("cand");
        make_perkind_files(&dir, 0, 4);
        expert_ssd_store::convert_layer_to_combined(&dir, 0).unwrap();
        // get_or_fetch_partial draws only from `prefetch_free_list`, which is empty unless
        // LAIATH_SSD_POOL_PREDICT_PREFETCH=1 (OnceLock env) -- give the test pool prefetch
        // reserve slots directly.
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 4.0);
        add_prefetch_reserve(&mut pool, 2);
        pool.begin_batch();
        let si = pool.get_or_fetch_partial(0, 1).unwrap();
        assert!(si.is_some(), "expected a free slot for the partial prefetch");
        assert!(pool.contains(0, 1));
        let c = pool.get_or_fetch_all(0, 1).unwrap();
        assert!(c.gate_len > 0 && c.up_len > 0 && c.down_len > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn candidate_reclaimed_to_free_when_guessed_wrong() {
        let _gpu = legacy_gpu();
        let dir = test_dir("reclaim");
        make_perkind_files(&dir, 0, 4);
        expert_ssd_store::convert_layer_to_combined(&dir, 0).unwrap();
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 4.0); // capacity=16, free reserve 0
        add_prefetch_reserve(&mut pool, 2); // see candidate_promotes_to_occupied_on_real_hit
        pool.begin_batch();
        let si = pool.get_or_fetch_partial(0, 2).unwrap();
        assert!(si.is_some());
        assert!(pool.contains(0, 2));
        pool.reclaim_if_still_candidate(0, 2);
        assert!(!pool.contains(0, 2), "guessed-wrong candidate must be reclaimed");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ------------------------------------------------------------------
    // Unlocked-read Pending-state tests (task 10-14-ssd-pool-unlocked-read, WP1a).
    // Every test needs the SYCL queue (legacy pools allocate via `raw_malloc_device`);
    // without `LAIATH_TEST_GPU=1` it prints `SKIP: <test> needs GPU` and returns.
    // ------------------------------------------------------------------

    pub(crate) fn pending_gpu(name: &str) -> Option<laiath_kernels::gpu::GpuDevice> {
        let g = legacy_gpu();
        if g.is_none() {
            println!("SKIP: {name} needs GPU");
        }
        g
    }

    /// Single-layer prand store whose records are 256 Q4_K blocks (36864 B = 9 sectors): the
    /// partial-prefetch boundary (end of gate / gate+up) is then sector-aligned and a Candidate
    /// has missing bytes (the 288 B tiny store snaps to the full block, i.e. 0 missing).
    pub(crate) fn make_big_store(name: &str, n_experts: usize) -> std::path::PathBuf {
        let dir = test_dir(name);
        for (k, kind) in [expert_ssd_store::ExpertKind::Gate,
                          expert_ssd_store::ExpertKind::Up,
                          expert_ssd_store::ExpertKind::Down].into_iter().enumerate() {
            let experts: Vec<Vec<u8>> = (0..n_experts)
                .map(|e| prand((e * 3 + k + 1) as u64, 256 * 144)).collect();
            write_expert_record_file_for_test(&dir, 0, kind, 12, &experts).unwrap();
        }
        expert_ssd_store::convert_layer_to_combined(&dir, 0).unwrap();
        dir
    }

    /// Test-only: give a legacy test pool `n` prefetch-reserve slots (production sets this from
    /// `LAIATH_SSD_POOL_PREDICT_PREFETCH=1`, a OnceLock env, so tests cannot set it).
    pub(crate) fn add_prefetch_reserve(pool: &mut HostSoaPool, n: usize) {
        let cap = pool.capacity;
        pool.prefetch_reserve_capacity = n;
        for _ in 0..n {
            pool.slots.push(None);
        }
        *pool.prefetch_free_list.lock().unwrap() = (cap..cap + n).collect();
    }

    /// Synchronous stand-in for the IO threads: run every claimed read.
    fn run_jobs(pool: &HostSoaPool, jobs: &[ReadJob]) -> Vec<Result<(), anyhow::Error>> {
        jobs.iter().map(|j| -> Result<(), anyhow::Error> {
            let (mut f, hdr) = expert_ssd_store::open_combined(pool.store_dir(), j.layer)?;
            // SAFETY: the slot is Pending (exclusively owned by this job) and `dst_cap` bytes are valid.
            let dst = unsafe { std::slice::from_raw_parts_mut(j.dst.0, j.dst_cap) };
            expert_ssd_store::read_expert_combined_into(&mut f, &hdr, j.expert_idx, j.range.clone(), dst)
        }).collect()
    }

    fn slot_state(pool: &HostSoaPool, layer: usize, e: usize) -> SlotState {
        pool.slots[pool.key_to_slot[&(layer, e)]].as_ref().unwrap().state
    }

    fn slot_bytes(pool: &HostSoaPool, layer: usize, e: usize) -> Vec<u8> {
        let s = pool.slots[pool.key_to_slot[&(layer, e)]].as_ref().unwrap();
        let n = pool.open_files[&layer].1.padded_block_len as usize;
        unsafe { std::slice::from_raw_parts(s.data, n) }.to_vec()
    }

    fn claim_run_publish(pool: &mut HostSoaPool, layer: usize, wanted: &[usize], smoe: Option<f32>) -> LayerClaim {
        let c = pool.claim_layer(layer, wanted, smoe, None).unwrap();
        let res = run_jobs(pool, &c.jobs);
        pool.publish(&c.jobs, &res).unwrap();
        c
    }

    /// Sorted `(layer, expert) -> slot` map, for cross-module twin tests.
    pub(crate) fn key_map(p: &HostSoaPool) -> Vec<((usize, usize), usize)> {
        let mut keys: Vec<((usize, usize), usize)> = p.key_to_slot.iter().map(|(k, v)| (*k, *v)).collect();
        keys.sort();
        keys
    }

    fn gen_value(pool: &HostSoaPool) -> u64 {
        *pool.generation().0.lock().unwrap()
    }

    // ---- WP2: prefetch_unlocked_* ------------------------------------------------

    fn pf_mutex_pool(m: &Mutex<HostSoaPool>)
        -> impl Fn(&mut dyn FnMut(&mut HostSoaPool) -> Result<(), anyhow::Error>) -> Result<(), anyhow::Error> + '_
    {
        move |f: &mut dyn FnMut(&mut HostSoaPool) -> Result<(), anyhow::Error>| {
            let mut g = m.lock().unwrap();
            f(&mut g)
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_unlocked_claim_publish_candidate() {
        let Some(_gpu) = pending_gpu("prefetch_unlocked_claim_publish_candidate") else { return };
        let dir = make_big_store("pfu_cp", 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 4.0);
        pool.partial_frac = 0.667;
        add_prefetch_reserve(&mut pool, 2);
        pool.begin_batch();
        let hdr = pool.open_layer_file(0).unwrap();
        let boundary = expert_ssd_store::partial_read_boundary(&hdr, pool.partial_frac);
        assert!(boundary > 0 && boundary < hdr.padded_block_len as usize, "need a real partial read");

        let mut job = pool.claim_partial(0, 3).expect("reserve slot");
        assert_eq!(job.range, 0..boundary);
        assert_eq!(job.kind, ReadKind::PrefetchFirst);
        assert!(job.slot >= pool.capacity, "slot comes from the prefetch reserve");
        assert_eq!(slot_state(&pool, 0, 3), SlotState::Pending);
        assert!(pool.pending_candidates.is_empty(), "tracked only at publish");
        assert!(pool.claim_partial(0, 3).is_none(), "key already Pending");

        let g0 = gen_value(&pool);
        let res = run_jobs(&pool, std::slice::from_ref(&job));
        job.claimed_at = Some(std::time::Instant::now()); // force the read-kind record regardless of the stats env
        let k0 = read_kind_stats();
        pool.publish_candidate(&job, res.into_iter().next().unwrap()).unwrap();
        let k1 = read_kind_stats();
        assert_eq!(slot_state(&pool, 0, 3), SlotState::Candidate);
        assert_eq!(pool.pending_candidates, vec![(0, 3)]);
        assert_eq!(k1.2 .1 - k0.2 .1, 1, "record_prefetch_first_read exactly once");
        assert!(gen_value(&pool) > g0, "generation bumped");
        let s = pool.slots[job.slot].as_ref().unwrap();
        assert_ne!(s.loaded_planes.0, 0);
        assert_eq!(&slot_bytes(&pool, 0, 3)[..boundary], &expected_block(&dir, 0, 3)[..boundary]);
        assert!(pool.claim_partial(0, 3).is_none(), "key already Candidate");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_unlocked_main_waits_no_double_read() {
        use crate::model::ssd_io_pool::{fetch_layer_unlocked, SsdIoPool, LayerFiles, IO_READS, PREFETCH_IO_READS};
        use std::sync::atomic::Ordering as O;
        let Some(_gpu) = pending_gpu("prefetch_unlocked_main_waits_no_double_read") else { return };
        let dir = make_big_store("pfu_wait", 6);
        let mut p = HostSoaPool::new(dir.clone(), 1, 6, 4.0);
        p.partial_frac = 0.667;
        add_prefetch_reserve(&mut p, 2);
        p.begin_batch();
        let (_, hdr) = { p.open_layer_file(0).unwrap(); p.layer_store_info(0).unwrap() };
        let n = hdr.padded_block_len as usize;
        let pool = Arc::new(Mutex::new(p));
        let io = Arc::new(SsdIoPool::new(2));

        // Prefetch side: claim and hold the key Pending (no lock kept).
        let (job, files) = {
            let mut g = pool.lock().unwrap();
            let job = g.claim_partial(0, 3).expect("claim");
            let (dir2, hdr) = g.layer_store_info(0).unwrap();
            (job, LayerFiles { dir: dir2, hdrs: HashMap::from([(0, hdr)]) })
        };
        let io0 = IO_READS.load(O::Relaxed);
        let pio0 = PREFETCH_IO_READS.load(O::Relaxed);

        // Main side: wants the same key while it is Pending.
        let (tx, rx) = std::sync::mpsc::channel();
        let (pool2, io2) = (pool.clone(), io.clone());
        let main = std::thread::spawn(move || {
            let r = fetch_layer_unlocked(pf_mutex_pool(&pool2), &io2, 0, &[3], None);
            assert!(tx.send(()).is_ok(), "send failed: receiver dropped");
            r.map(|v| unsafe { std::slice::from_raw_parts(v[0].data, n) }.to_vec())
        });
        assert!(rx.recv_timeout(std::time::Duration::from_millis(300)).is_err(), "main must wait on the Pending key");
        assert_eq!(IO_READS.load(O::Relaxed), io0, "main issued no read of its own while waiting");

        // Prefetch finishes: read (unlocked) then publish -> main wakes and completes the Candidate.
        let res = io.read_batch(std::slice::from_ref(&job), &files).into_iter().next().unwrap();
        res.as_ref().unwrap();
        pool.lock().unwrap().publish_candidate(&job, res).unwrap();
        rx.recv_timeout(std::time::Duration::from_secs(10)).expect("main completes after publish");
        let bytes = main.join().unwrap_or_else(|_| panic!("joined thread panicked")).unwrap();
        assert_eq!(bytes, expected_block(&dir, 0, 3), "completed block equals the on-disk block");
        assert_eq!(PREFETCH_IO_READS.load(O::Relaxed) - pio0, 1, "one prefetch read");
        assert_eq!(IO_READS.load(O::Relaxed) - io0, 1, "main read only the missing tail once (no double read)");

        // Phase 2 (RT-09): the Candidate is reclaimed between publish and main's re-resolve.
        // Main must re-read the whole block exactly once and no slot may leak.
        let (job, files) = {
            let mut g = pool.lock().unwrap();
            let job = g.claim_partial(0, 4).expect("claim");
            let (dir2, hdr) = g.layer_store_info(0).unwrap();
            (job, LayerFiles { dir: dir2, hdrs: HashMap::from([(0, hdr)]) })
        };
        let res = io.read_batch(std::slice::from_ref(&job), &files).into_iter().next().unwrap();
        res.as_ref().unwrap();
        let io1 = IO_READS.load(O::Relaxed);
        let (tx, rx) = std::sync::mpsc::channel();
        let (pool2, io2) = (pool.clone(), io.clone());
        let main = std::thread::spawn(move || {
            let r = fetch_layer_unlocked(pf_mutex_pool(&pool2), &io2, 0, &[4], None);
            assert!(tx.send(()).is_ok(), "send failed: receiver dropped");
            r.map(|v| unsafe { std::slice::from_raw_parts(v[0].data, n) }.to_vec())
        });
        assert!(rx.recv_timeout(std::time::Duration::from_millis(300)).is_err(), "main must wait on the Pending key (phase 2)");
        {
            let mut g = pool.lock().unwrap();
            g.publish_candidate(&job, res).unwrap();
            g.reclaim_pending_candidates();
        }
        rx.recv_timeout(std::time::Duration::from_secs(10)).expect("main completes after publish+reclaim");
        let bytes = main.join().unwrap_or_else(|_| panic!("joined thread panicked")).unwrap();
        assert_eq!(bytes, expected_block(&dir, 0, 4), "re-read block equals the on-disk block");
        assert_eq!(IO_READS.load(O::Relaxed) - io1, 1, "main re-read exactly once after the reclaim");
        {
            let g = pool.lock().unwrap();
            assert!(g.slots.iter().flatten().all(|s| s.state != SlotState::Pending), "no Pending slot left");
            let mut accounted: Vec<usize> = g.prefetch_free_list.lock().unwrap().iter().copied().collect();
            accounted.extend((g.capacity..g.capacity + g.prefetch_reserve_capacity)
                .filter(|&si| matches!(g.slots[si].as_ref(), Some(s) if s.state == SlotState::Occupied)));
            accounted.sort();
            assert_eq!(accounted, (g.capacity..g.capacity + g.prefetch_reserve_capacity).collect::<Vec<_>>(),
                "every reserve slot is free or Occupied (no leak)");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_unlocked_rollback_on_error() {
        use crate::model::ssd_io_pool::{fetch_layer_unlocked, SsdIoPool};
        let Some(_gpu) = pending_gpu("prefetch_unlocked_rollback_on_error") else { return };
        let dir = make_big_store("pfu_rb", 4);
        let mut p = HostSoaPool::new(dir.clone(), 1, 4, 4.0);
        add_prefetch_reserve(&mut p, 2);
        p.begin_batch();
        let reserve_before: Vec<usize> = { let mut v: Vec<usize> = p.prefetch_free_list.lock().unwrap().iter().copied().collect(); v.sort(); v };
        let job = p.claim_partial(0, 2).expect("claim");
        assert_eq!(p.prefetch_free_list.lock().unwrap().len(), reserve_before.len() - 1);
        let g0 = gen_value(&p);
        assert!(p.publish_candidate(&job, Err(anyhow::anyhow!("injected"))).is_err());
        assert!(!p.contains(0, 2), "key removed");
        let mut after: Vec<usize> = p.prefetch_free_list.lock().unwrap().iter().copied().collect();
        after.sort();
        assert_eq!(after, reserve_before, "slot back on prefetch_free_list");
        assert!(gen_value(&p) > g0);
        assert!(p.pending_candidates.is_empty(), "failed read is not tracked");

        // Main then treats the key as a plain miss and does not hang.
        let pool = Mutex::new(p);
        let io = SsdIoPool::new(2);
        let t0 = std::time::Instant::now();
        let v = fetch_layer_unlocked(pf_mutex_pool(&pool), &io, 0, &[2], None).unwrap();
        assert_eq!(v.len(), 1);
        assert!(t0.elapsed() < std::time::Duration::from_secs(2));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_unlocked_inflight_le_p() {
        use crate::model::ssd_io_pool::{SsdIoPool, PREFETCH_IO_READS, PREFETCH_READ_BATCHES};
        use std::sync::atomic::Ordering as O;
        let Some(_gpu) = pending_gpu("prefetch_unlocked_inflight_le_p") else { return };
        let dir = make_big_store("pfu_inflight", 8);
        let mut p = HostSoaPool::new(dir.clone(), 1, 8, 4.0);
        add_prefetch_reserve(&mut p, 4);
        p.begin_batch();
        let pool = Mutex::new(p);
        let io = SsdIoPool::new(4);
        PREFETCH_INFLIGHT.store(0, O::SeqCst);
        PREFETCH_INFLIGHT_MAX.store(0, O::SeqCst);
        let pio0 = PREFETCH_IO_READS.load(O::Relaxed);
        let rb0 = PREFETCH_READ_BATCHES.load(O::Relaxed);
        prefetch_layer_unlocked(pf_mutex_pool(&pool), &io, 0, &[1, 2, 3, 4, 5], 4);
        assert_eq!(PREFETCH_IO_READS.load(O::Relaxed) - pio0, 4, "P=4 burst reads 4 experts");
        assert_eq!(PREFETCH_READ_BATCHES.load(O::Relaxed) - rb0, 1, "one read_batch for the P=4 burst");
        assert_eq!(PREFETCH_INFLIGHT_MAX.load(O::SeqCst), 4, "inflight max == min(P, IO threads)");
        let g = pool.lock().unwrap();
        for e in 1..=4 { assert_eq!(slot_state(&g, 0, e), SlotState::Candidate, "expert {e}"); }
        assert!(!g.contains(0, 5), "P=4 stops after four claims");
        drop(g);

        // Negative self-check: two claims before any publish push the mark to 2 (so >1 would fail above).
        PREFETCH_INFLIGHT_MAX.store(0, O::SeqCst);
        {
            let mut g = pool.lock().unwrap();
            g.reclaim_pending_candidates(); // free the four Candidate reserve slots
            let j6 =g.claim_partial(0, 6);
            let j7 = g.claim_partial(0, 7);
            assert!(j6.is_some() && j7.is_some(), "both claims need a slot");
            assert_eq!(PREFETCH_INFLIGHT_MAX.load(O::SeqCst), 2, "two unpublished claims count as 2 in flight");
            for j in [j6.unwrap(), j7.unwrap()] {
                assert!(g.publish_candidate(&j, Err(anyhow::anyhow!("rollback"))).is_err());
            }
            assert!(!g.contains(0, 6) && !g.contains(0, 7), "rolled back");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- WP-P2 (R14): prefetch_batch_* --------------------------------------------

    fn no_pending(g: &HostSoaPool) -> bool {
        g.slots.iter().flatten().all(|s| s.state != SlotState::Pending)
    }

    fn free_sorted(g: &HostSoaPool) -> Vec<usize> {
        let mut v: Vec<usize> = g.prefetch_free_list.lock().unwrap().iter().copied().collect();
        v.sort();
        v
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_batch_inflight_eq_p() {
        use crate::model::ssd_io_pool::{SsdIoPool, PREFETCH_IO_READS, PREFETCH_READ_BATCHES};
        use std::sync::atomic::Ordering as O;
        let Some(_gpu) = pending_gpu("prefetch_batch_inflight_eq_p") else { return };
        let dir = make_big_store("pfb_eqp", 8);
        let mut p = HostSoaPool::new(dir.clone(), 1, 8, 4.0);
        add_prefetch_reserve(&mut p, 4);
        p.begin_batch();
        let boundary = {
            let hdr = p.open_layer_file(0).unwrap();
            expert_ssd_store::partial_read_boundary(&hdr, p.partial_frac)
        };
        let pool = Mutex::new(p);
        let io = SsdIoPool::new(4);
        let calls = std::cell::Cell::new(0usize);
        let counting = |f: &mut dyn FnMut(&mut HostSoaPool) -> Result<(), anyhow::Error>| {
            calls.set(calls.get() + 1);
            pf_mutex_pool(&pool)(f)
        };
        PREFETCH_INFLIGHT.store(0, O::SeqCst);
        PREFETCH_INFLIGHT_MAX.store(0, O::SeqCst);
        let pio0 = PREFETCH_IO_READS.load(O::Relaxed);
        let rb0 = PREFETCH_READ_BATCHES.load(O::Relaxed);
        prefetch_layer_unlocked(&counting, &io, 0, &[1, 2, 3], 2);
        assert_eq!(PREFETCH_READ_BATCHES.load(O::Relaxed) - rb0, 1, "one read_batch for the whole round");
        assert_eq!(PREFETCH_INFLIGHT_MAX.load(O::SeqCst), 2, "both claims in flight together");
        assert_eq!(PREFETCH_IO_READS.load(O::Relaxed) - pio0, 2, "exactly 2 prefetch reads");
        assert_eq!(calls.get(), 2, "claim + publish");
        {
            let g = pool.lock().unwrap();
            for e in 1..=2 {
                assert_eq!(slot_state(&g, 0, e), SlotState::Candidate, "expert {e}");
                assert_eq!(&slot_bytes(&g, 0, e)[..boundary], &expected_block(&dir, 0, e)[..boundary]);
            }
            assert!(!g.contains(0, 3), "P=2 stops after two claims");
        }
        let _ = std::fs::remove_dir_all(&dir);

        // P=4 with only 2 IO threads clamps to 2 reads.
        let dir = make_big_store("pfb_eqp_clamp", 8);
        let mut p = HostSoaPool::new(dir.clone(), 1, 8, 4.0);
        add_prefetch_reserve(&mut p, 4);
        p.begin_batch();
        let pool = Mutex::new(p);
        let io = SsdIoPool::new(2);
        PREFETCH_INFLIGHT_MAX.store(0, O::SeqCst);
        let pio0 = PREFETCH_IO_READS.load(O::Relaxed);
        let rb0 = PREFETCH_READ_BATCHES.load(O::Relaxed);
        prefetch_layer_unlocked(pf_mutex_pool(&pool), &io, 0, &[1, 2, 3, 4], 4);
        assert_eq!(PREFETCH_IO_READS.load(O::Relaxed) - pio0, 2, "P=4, IO=2 reads 2");
        assert_eq!(PREFETCH_READ_BATCHES.load(O::Relaxed) - rb0, 1, "one read_batch for the clamped round");
        assert_eq!(PREFETCH_INFLIGHT_MAX.load(O::SeqCst), 2);
        {
            let g = pool.lock().unwrap();
            assert!(g.contains(0, 1) && g.contains(0, 2) && !g.contains(0, 3) && !g.contains(0, 4));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_batch_partial_rollback() {
        use crate::model::ssd_io_pool::SsdIoPool;
        let Some(_gpu) = pending_gpu("prefetch_batch_partial_rollback") else { return };
        let dir = make_big_store("pfb_rb", 6);
        // Cut the last expert's block short: its read fails, the other succeeds.
        let path = expert_ssd_store::combined_file_path(&dir, 0);
        let (_f, hdr) = expert_ssd_store::open_combined(&dir, 0).unwrap();
        drop(_f);
        let block = hdr.padded_block_len as u64;
        std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(4096 + 5 * block + 4096).unwrap();

        let mut p = HostSoaPool::new(dir.clone(), 1, 6, 4.0);
        add_prefetch_reserve(&mut p, 2);
        p.begin_batch();
        let reserve_before = free_sorted(&p);
        let g0 = gen_value(&p);
        let pool = Mutex::new(p);
        let io = SsdIoPool::new(4);
        prefetch_layer_unlocked(pf_mutex_pool(&pool), &io, 0, &[0, 5], 2);
        let g = pool.lock().unwrap();
        assert_eq!(slot_state(&g, 0, 0), SlotState::Candidate, "good job publishes");
        assert!(!g.contains(0, 5), "failed key removed");
        assert_eq!(g.pending_candidates, vec![(0, 0)], "only the good job is tracked");
        assert_eq!(free_sorted(&g).len(), reserve_before.len() - 1, "failed slot back on prefetch_free_list");
        assert!(no_pending(&g), "no Pending left");
        assert!(gen_value(&g) > g0, "generation bumped");
        drop(g);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_batch_reserve_short() {
        use crate::model::ssd_io_pool::{SsdIoPool, PREFETCH_IO_READS};
        use std::sync::atomic::Ordering as O;
        let Some(_gpu) = pending_gpu("prefetch_batch_reserve_short") else { return };
        let dir = make_big_store("pfb_short", 4);
        let mut p = HostSoaPool::new(dir.clone(), 1, 4, 4.0);
        add_prefetch_reserve(&mut p, 1);
        p.begin_batch();
        let pool = Mutex::new(p);
        let io = SsdIoPool::new(4);
        PREFETCH_INFLIGHT.store(0, O::SeqCst);
        PREFETCH_INFLIGHT_MAX.store(0, O::SeqCst);
        let pio0 = PREFETCH_IO_READS.load(O::Relaxed);
        prefetch_layer_unlocked(pf_mutex_pool(&pool), &io, 0, &[1, 2], 2);
        assert_eq!(PREFETCH_INFLIGHT_MAX.load(O::SeqCst), 1, "one claim");
        assert_eq!(PREFETCH_IO_READS.load(O::Relaxed) - pio0, 1, "one read");
        let g = pool.lock().unwrap();
        assert_eq!(slot_state(&g, 0, 1), SlotState::Candidate);
        assert!(!g.contains(0, 2), "second key absent (no slot)");
        assert!(no_pending(&g));
        drop(g);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_batch_main_waits_no_double_read() {
        use crate::model::ssd_io_pool::{fetch_layer_unlocked, SsdIoPool, IO_READS, PREFETCH_IO_READS};
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as O};
        let Some(_gpu) = pending_gpu("prefetch_batch_main_waits_no_double_read") else { return };
        let dir = make_big_store("pfb_wait", 6);
        let mut p = HostSoaPool::new(dir.clone(), 1, 6, 4.0);
        p.partial_frac = 0.667;
        add_prefetch_reserve(&mut p, 2);
        p.begin_batch();
        let hdr = p.open_layer_file(0).unwrap();
        let n = hdr.padded_block_len as usize;
        let boundary = expert_ssd_store::partial_read_boundary(&hdr, p.partial_frac);
        let tails = if boundary < n { 2 } else { 0 };
        assert_eq!(tails, 2, "pinned 0.667 must leave a real tail");
        let pool = Arc::new(Mutex::new(p));
        let io = Arc::new(SsdIoPool::new(2));

        // Duplicate candidates claim once.
        let pio0 = PREFETCH_IO_READS.load(O::Relaxed);
        prefetch_layer_unlocked(pf_mutex_pool(&pool), &io, 0, &[3, 3], 2);
        assert_eq!(PREFETCH_IO_READS.load(O::Relaxed) - pio0, 1, "duplicate candidate claimed once");
        pool.lock().unwrap().reclaim_pending_candidates();
        assert!(!pool.lock().unwrap().contains(0, 3));

        // Gate the publish lock.
        let calls = Arc::new(AtomicUsize::new(0));
        let reached = Arc::new(AtomicBool::new(false));
        let gate = Arc::new(AtomicBool::new(false));
        let pio_before = PREFETCH_IO_READS.load(O::Relaxed);
        let pf = {
            let (pool, io, calls, reached, gate) = (pool.clone(), io.clone(), calls.clone(), reached.clone(), gate.clone());
            let dir = dir.clone();
            std::thread::spawn(move || {
                let gated = |f: &mut dyn FnMut(&mut HostSoaPool) -> Result<(), anyhow::Error>| {
                    if calls.fetch_add(1, O::SeqCst) + 1 == 2 {
                        {
                            let g = pool.lock().unwrap();
                            for e in 1..=2 {
                                assert_eq!(slot_state(&g, 0, e), SlotState::Pending, "expert {e} Pending before publish");
                                assert_eq!(&slot_bytes(&g, 0, e)[..boundary], &expected_block(&dir, 0, e)[..boundary], "expert {e} bytes read before publish");
                            }
                            assert_eq!(PREFETCH_IO_READS.load(O::Relaxed) - pio_before, 2, "both reads done before publish");
                        }
                        reached.store(true, O::SeqCst);
                        while !gate.load(O::SeqCst) { std::thread::sleep(std::time::Duration::from_millis(1)); }
                    }
                    pf_mutex_pool(&pool)(f)
                };
                prefetch_layer_unlocked(&gated, &io, 0, &[1, 2], 2);
            })
        };
        let t0 = std::time::Instant::now();
        while !reached.load(O::SeqCst) {
            assert!(t0.elapsed() < std::time::Duration::from_secs(10), "publish never reached");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let io0 = IO_READS.load(O::Relaxed);
        let (tx, rx) = std::sync::mpsc::channel();
        let (pool2, io2) = (pool.clone(), io.clone());
        let main = std::thread::spawn(move || {
            let r = fetch_layer_unlocked(pf_mutex_pool(&pool2), &io2, 0, &[1, 2], None);
            assert!(tx.send(()).is_ok(), "send failed: receiver dropped");
            r.map(|v| v.iter().map(|c| unsafe { std::slice::from_raw_parts(c.data, n) }.to_vec()).collect::<Vec<_>>())
        });
        assert!(rx.recv_timeout(std::time::Duration::from_millis(300)).is_err(), "main must wait on the batch-Pending keys");
        assert_eq!(IO_READS.load(O::Relaxed), io0, "main issued no read while gated");
        gate.store(true, O::SeqCst);
        assert!(pf.join().is_ok(), "joined thread panicked");
        rx.recv_timeout(std::time::Duration::from_secs(10)).expect("main completes after publish");
        let bytes = main.join().unwrap_or_else(|_| panic!("joined thread panicked")).unwrap();
        assert_eq!(bytes[0], expected_block(&dir, 0, 1));
        assert_eq!(bytes[1], expected_block(&dir, 0, 2));
        assert_eq!(IO_READS.load(O::Relaxed) - io0, tails, "main read only the missing tails");
        assert!(no_pending(&pool.lock().unwrap()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_batch_matches_legacy() {
        use crate::model::ssd_io_pool::SsdIoPool;
        let Some(_gpu) = pending_gpu("prefetch_batch_matches_legacy") else { return };
        let dir = make_big_store("pfb_twin", 8);
        let cands = [1usize, 2, 2, 3, 4];
        let p = 2usize;
        let mut a = HostSoaPool::new(dir.clone(), 1, 8, 4.0);
        add_prefetch_reserve(&mut a, 2);
        let mut b = HostSoaPool::new(dir.clone(), 1, 8, 4.0);
        add_prefetch_reserve(&mut b, 2);
        for pl in [&mut a, &mut b] {
            pl.begin_batch();
            pl.get_or_fetch_all(0, 1).unwrap(); // resident entry
        }
        // Legacy: the moe_qwen.rs IO=0 worker loop.
        let mut count = 0usize;
        for &e in &cands {
            if count >= p { break; }
            if !a.contains(0, e) {
                a.get_or_fetch_partial(0, e).unwrap();
                count += 1;
            }
        }
        let b = Mutex::new(b);
        let io = SsdIoPool::new(4);
        prefetch_layer_unlocked(pf_mutex_pool(&b), &io, 0, &cands, p);
        let b = b.into_inner().unwrap();
        assert_eq!(key_map(&a), key_map(&b), "key_to_slot differs");
        for ((layer, e), _) in key_map(&a) {
            let (sa, sb) = (a.slots[a.key_to_slot[&(layer, e)]].as_ref().unwrap(), b.slots[b.key_to_slot[&(layer, e)]].as_ref().unwrap());
            assert_eq!(sa.state, sb.state, "state of {e}");
            assert_eq!(sa.loaded_planes.0, sb.loaded_planes.0, "planes of {e}");
            let (na, nb) = (slot_bytes(&a, layer, e), slot_bytes(&b, layer, e));
            let loaded = if sa.state == SlotState::Candidate {
                let hdr = a.open_files[&layer].1;
                expert_ssd_store::partial_read_boundary(&hdr, a.partial_frac)
            } else { na.len() };
            assert_eq!(&na[..loaded], &nb[..loaded], "bytes of {e}");
        }
        assert_eq!(a.pending_candidates, b.pending_candidates, "pending_candidates");
        assert_eq!(free_sorted(&a), free_sorted(&b), "prefetch_free_list");
        assert!(a.pending_candidates.len() == 2, "two candidates claimed (resident + duplicate skipped)");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pending_transition_table() {
        let Some(_gpu) = pending_gpu("pending_transition_table") else { return };
        let dir = make_big_store("pend_tt", 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 4.0);
        pool.partial_frac = 0.667;
        add_prefetch_reserve(&mut pool, 2);
        pool.begin_batch();
        let hdr = pool.open_layer_file(0).unwrap();
        let block = hdr.padded_block_len as usize;

        // Free -> Pending -> Occupied.
        let c = pool.claim_layer(0, &[1], None, None).unwrap();
        assert_eq!(c.resolved, vec![1]);
        assert_eq!(c.jobs.len(), 1);
        assert!(c.foreign.is_empty());
        let si = pool.key_to_slot[&(0, 1)];
        assert_eq!(c.jobs[0].slot, si);
        assert_eq!(c.jobs[0].kind, ReadKind::FullMiss);
        assert_eq!(c.jobs[0].range, 0..block);
        assert_eq!(pool.slots[si].as_ref().unwrap().state, SlotState::Pending);
        assert_eq!(pool.slots[si].as_ref().unwrap().pending_from, SlotState::Free);
        assert!(pool.lookup_ready(0, 1).is_none(), "Pending is not ready");
        assert_eq!(pool.snapshot(), (0, 1));
        let res = run_jobs(&pool, &c.jobs);
        pool.publish(&c.jobs, &res).unwrap();
        let s = pool.slots[si].as_ref().unwrap();
        assert_eq!(s.state, SlotState::Occupied);
        assert_eq!(s.loaded_planes, PlaneMask::all());
        assert_eq!(slot_bytes(&pool, 0, 1), expected_block(&dir, 0, 1));
        assert!(pool.lookup_ready(0, 1).is_some());

        // Occupied hit: no job, counted as a hit.
        let (h0, m0) = pool.snapshot();
        let c = pool.claim_layer(0, &[1], None, None).unwrap();
        assert!(c.jobs.is_empty() && c.foreign.is_empty());
        assert_eq!(pool.snapshot(), (h0 + 1, m0));

        // Candidate with missing bytes -> Pending (boundary..block) -> Occupied.
        pool.get_or_fetch_partial(0, 2).unwrap().expect("prefetch reserve slot");
        let ci = pool.key_to_slot[&(0, 2)];
        assert!(ci >= pool.capacity);
        assert_eq!(pool.slots[ci].as_ref().unwrap().state, SlotState::Candidate);
        let boundary = expert_ssd_store::partial_read_boundary(&hdr, pool.partial_frac);
        assert!(boundary > 0 && boundary < block, "boundary {boundary} of {block}");
        let (h0, m0) = pool.snapshot();
        let c = pool.claim_layer(0, &[2], None, None).unwrap();
        assert_eq!(c.jobs.len(), 1);
        assert_eq!(c.jobs[0].slot, ci);
        assert_eq!(c.jobs[0].kind, ReadKind::CandidateComplete);
        assert_eq!(c.jobs[0].range, boundary..block);
        assert_eq!(c.jobs[0].dst.0 as usize, pool.slots[ci].as_ref().unwrap().data as usize + boundary);
        assert_eq!(pool.slots[ci].as_ref().unwrap().state, SlotState::Pending);
        assert_eq!(pool.slots[ci].as_ref().unwrap().pending_from, SlotState::Candidate);
        assert_eq!(pool.snapshot(), (h0, m0 + 1));
        let res = run_jobs(&pool, &c.jobs);
        pool.publish(&c.jobs, &res).unwrap();
        assert_eq!(slot_state(&pool, 0, 2), SlotState::Occupied);
        assert_eq!(slot_bytes(&pool, 0, 2), expected_block(&dir, 0, 2));
        let _ = std::fs::remove_dir_all(&dir);

        // Candidate with 0 missing bytes (tiny store: boundary snaps to the full block) promotes
        // directly, without a job.
        let dir = make_prand_store("pend_tt0", 1, 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 4.0);
        add_prefetch_reserve(&mut pool, 1);
        pool.begin_batch();
        pool.get_or_fetch_partial(0, 3).unwrap().expect("prefetch reserve slot");
        assert_eq!(slot_state(&pool, 0, 3), SlotState::Candidate);
        let c = pool.claim_layer(0, &[3], None, None).unwrap();
        assert!(c.jobs.is_empty());
        assert_eq!(slot_state(&pool, 0, 3), SlotState::Occupied);
        assert_eq!(pool.snapshot(), (0, 1));
        assert_eq!(slot_bytes(&pool, 0, 3), expected_block(&dir, 0, 3));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pending_not_evicted_or_reclaimed() {
        let Some(_gpu) = pending_gpu("pending_not_evicted_or_reclaimed") else { return };
        let dir = make_prand_store("pend_ev", 1, 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 0.5); // capacity = 2
        assert_eq!(pool.capacity, 2);
        add_prefetch_reserve(&mut pool, 1);
        let cap = pool.capacity;
        pool.begin_batch();
        let c = pool.claim_layer(0, &[0, 1], None, None).unwrap();
        assert!(pool.score_occupied_for_evict(2, 0..cap).is_empty(), "Pending is not evictable");
        let res = run_jobs(&pool, &c.jobs);
        pool.publish(&c.jobs, &res).unwrap();
        assert!(pool.score_occupied_for_evict(2, 0..cap).is_empty(), "current-batch Occupied is not evictable");

        pool.begin_batch();
        let old1 = pool.key_to_slot[&(0, 1)];
        assert_eq!(pool.score_occupied_for_evict(2, 0..cap).len(), 2);
        let c = pool.claim_layer(0, &[2], None, None).unwrap(); // evicts the LRU slot (expert 0)
        assert_eq!(c.jobs.len(), 1);
        let pend = c.jobs[0].slot;
        assert_eq!(pool.slots[pend].as_ref().unwrap().state, SlotState::Pending);
        assert_eq!(pool.score_occupied_for_evict(1, 0..cap), vec![old1]);
        assert_eq!(pool.score_occupied_for_evict(2, 0..cap), vec![old1], "Pending never scored");

        pool.reclaim_if_still_candidate(0, 2);
        assert_eq!(slot_state(&pool, 0, 2), SlotState::Pending);
        pool.pending_candidates.push((0, 2));
        pool.reclaim_pending_candidates();
        assert_eq!(slot_state(&pool, 0, 2), SlotState::Pending);
        pool.reserve = 2; // free_list is empty -> deficit 2
        assert_eq!(pool.refill_free_reserve(), 1, "only the old Occupied slot is reclaimed");
        assert_eq!(slot_state(&pool, 0, 2), SlotState::Pending);
        assert!(pool.key_to_slot.contains_key(&(0, 2)));
        assert!(!pool.key_to_slot.contains_key(&(0, 1)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn decode_ext_grow_places_inserts_in_tail_shrink_drops_them() {
        let Some(_gpu) = pending_gpu("decode_ext_grow_places_inserts_in_tail_shrink_drops_them") else { return };
        let dir = make_prand_store("dext", 1, 6);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 6, 0.5); // capacity = 3
        let base = pool.capacity;
        assert_eq!(base, 3);
        pool.begin_batch();
        for e in 0..3 { pool.get_or_fetch_all(0, e).unwrap(); }
        assert!(pool.key_to_slot.values().all(|&i| i < base), "base fills the base range");
        // Grow is capped at the expert count (6 - 3 = 3 more slots even if 10 are asked).
        assert_eq!(pool.grow_decode_ext(10), 3);
        assert_eq!(pool.capacity, 6);
        assert_eq!(pool.decode_ext_slots(), 3);
        assert_eq!(pool.grow_decode_ext(1), 0, "second grow refused while active");
        pool.begin_batch();
        for e in 3..6 { pool.get_or_fetch_all(0, e).unwrap(); }
        assert!(pool.key_to_slot.len() == 6, "all six resident, no eviction after grow");
        let tail: Vec<usize> = (3..6).map(|e| pool.key_to_slot[&(0, e)]).collect();
        assert!(tail.iter().all(|&i| i >= base), "new inserts land in the ext range: {tail:?}");
        // Shrink drops the tail experts and keeps the base ones.
        assert_eq!(pool.shrink_decode_ext(), 3);
        assert_eq!(pool.capacity, base);
        assert_eq!(pool.slots.len(), base);
        assert_eq!(pool.decode_ext_slots(), 0);
        assert_eq!(pool.key_to_slot.len(), 3);
        for e in 0..3 { assert!(pool.key_to_slot.contains_key(&(0, e)), "base expert {e} kept"); }
        for e in 3..6 { assert!(!pool.key_to_slot.contains_key(&(0, e)), "tail expert {e} dropped"); }
        assert!(pool.key_to_slot.values().all(|&i| i < pool.capacity));
        assert!(pool.free_list.lock().unwrap().iter().all(|&i| i < pool.capacity));
        assert_eq!(pool.shrink_decode_ext(), 0, "shrink with nothing grown is a no-op");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn decode_ext_refused_with_prefetch_reserve_and_shrink_keeps_maps_consistent() {
        let Some(_gpu) = pending_gpu("decode_ext_refused_with_prefetch_reserve_and_shrink_keeps_maps_consistent") else { return };
        let dir = make_prand_store("dext_ref", 1, 6);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 6, 0.5); // capacity = 3
        add_prefetch_reserve(&mut pool, 1);
        assert_eq!(pool.grow_decode_ext(2), 0, "refused while a prefetch reserve exists");
        assert_eq!(pool.capacity, 3);
        assert_eq!(pool.slots.len(), 4, "reserve slot untouched");
        let _ = std::fs::remove_dir_all(&dir);

        // Shrink with an occupied tail and a populated free list stays consistent.
        let dir = make_prand_store("dext_cons", 1, 6);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 6, 0.5);
        assert_eq!(pool.grow_decode_ext(3), 3);
        pool.begin_batch();
        for e in 0..6 { pool.get_or_fetch_all(0, e).unwrap(); }
        // Put the tail slots on the free list as an evict thread would.
        for i in 3..6 { pool.reclaim_slot_to_free(i); }
        assert_eq!(pool.shrink_decode_ext(), 3);
        assert_eq!(pool.capacity, 3);
        assert!(pool.free_list.lock().unwrap().iter().all(|&i| i < 3), "no tail index left in the free list");
        assert!(pool.key_to_slot.values().all(|&i| i < 3));
        // A Pending tail slot blocks the shrink and leaves the pool unchanged.
        assert_eq!(pool.grow_decode_ext(3), 3);
        pool.begin_batch();
        let c = pool.claim_layer(0, &[5], None, None).unwrap();
        let pend = c.jobs[0].slot;
        if pend >= 3 {
            assert_eq!(pool.shrink_decode_ext(), 0, "Pending tail slot refuses the shrink");
            assert_eq!(pool.capacity, 6);
        }
        let res = run_jobs(&pool, &c.jobs);
        pool.publish(&c.jobs, &res).unwrap();
        assert_eq!(pool.shrink_decode_ext(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pending_rollback_to_origin_list() {
        let Some(_gpu) = pending_gpu("pending_rollback_to_origin_list") else { return };
        let dir = make_big_store("pend_rb", 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 4.0);
        pool.partial_frac = 0.667;
        add_prefetch_reserve(&mut pool, 2);
        pool.begin_batch();
        pool.get_or_fetch_partial(0, 2).unwrap().expect("prefetch reserve slot");
        let c = pool.claim_layer(0, &[1, 2], None, None).unwrap();
        assert_eq!(c.jobs.len(), 2);
        let base_idx = c.jobs[0].slot;
        let res_idx = c.jobs[1].slot;
        assert_eq!(c.jobs[0].kind, ReadKind::FullMiss);
        assert_eq!(c.jobs[1].kind, ReadKind::CandidateComplete);
        assert!(base_idx < pool.capacity && res_idx >= pool.capacity);
        let counters = read_kind_stats();
        let g0 = gen_value(&pool);
        let results = vec![Err(anyhow::anyhow!("boom1")), Err(anyhow::anyhow!("boom2"))];
        let err = pool.publish(&c.jobs, &results).unwrap_err();
        assert!(err.to_string().contains("boom1"), "first Err returned: {err}");
        assert_eq!(gen_value(&pool), g0 + 1, "generation bumped once");
        assert!(!pool.contains(0, 1) && !pool.contains(0, 2));
        assert_eq!(pool.slots[base_idx].as_ref().unwrap().state, SlotState::Free);
        assert_eq!(pool.slots[res_idx].as_ref().unwrap().state, SlotState::Free);
        assert!(pool.free_list.lock().unwrap().contains(&base_idx));
        assert!(!pool.free_list.lock().unwrap().contains(&res_idx));
        assert!(pool.prefetch_free_list.lock().unwrap().contains(&res_idx));
        assert!(!pool.prefetch_free_list.lock().unwrap().contains(&base_idx));
        assert_eq!(read_kind_stats(), counters, "a failed job records no read");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pending_claim_rolls_back_mid_failure() {
        let Some(_gpu) = pending_gpu("pending_claim_rolls_back_mid_failure") else { return };
        let dir = make_prand_store("pend_mid", 1, 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 0.5); // capacity = 2
        pool.begin_batch();
        let g0 = gen_value(&pool);
        // Third expert has no slot: both are Pending (current batch) -> "capacity too small".
        let err = pool.claim_layer(0, &[0, 1, 2], None, None).err().expect("claim must fail");
        assert!(err.to_string().contains("capacity"), "unexpected error: {err}");
        assert_eq!(gen_value(&pool), g0 + 1, "generation bumped once by the rollback");
        assert!(pool.key_to_slot.is_empty());
        assert!(pool.slots.iter().flatten().all(|s| s.state != SlotState::Pending));
        assert_eq!(pool.free_list.lock().unwrap().len(), 2);
        // A later claim completes.
        pool.begin_batch();
        let t0 = std::time::Instant::now();
        claim_run_publish(&mut pool, 0, &[0, 1], None);
        assert!(t0.elapsed() < std::time::Duration::from_secs(2));
        assert_eq!(slot_state(&pool, 0, 0), SlotState::Occupied);
        assert_eq!(slot_state(&pool, 0, 1), SlotState::Occupied);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pending_waiter_wakes_on_publish() {
        let Some(_gpu) = pending_gpu("pending_waiter_wakes_on_publish") else { return };
        let dir = make_prand_store("pend_wait", 1, 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 4.0);
        pool.begin_batch();
        let gen_cv = pool.generation();
        let pool = Arc::new(Mutex::new(pool));

        // Waiter on a foreign Pending slot: wakes on publish (hit, no job of its own) ...
        // ... and on rollback (re-claims the expert as a miss).
        for (expert, ok) in [(1usize, true), (2usize, false)] {
            let c = pool.lock().unwrap().claim_layer(0, &[expert], None, None).unwrap();
            assert_eq!(c.jobs.len(), 1);
            let (tx, rx) = std::sync::mpsc::channel();
            let (p2, gen2) = (pool.clone(), gen_cv.clone());
            let waiter = std::thread::spawn(move || {
                let claim = p2.lock().unwrap().claim_layer(0, &[expert], None, None).unwrap();
                assert!(tx.send(()).is_ok(), "send failed: receiver dropped");
                assert_eq!(claim.foreign, vec![expert]);
                assert!(claim.jobs.is_empty());
                let (m, cv) = &*gen2;
                let g = m.lock().unwrap();
                let (g, to) = cv.wait_timeout_while(g, std::time::Duration::from_secs(10), |v| *v == claim.generation).unwrap();
                assert!(!to.timed_out(), "waiter was not woken");
                drop(g);
                let mut jobs = 0;
                let mut p = p2.lock().unwrap();
                if p.lookup_ready(0, expert).is_none() {
                    // Rolled back: claim it as a normal miss and read it ourselves.
                    let c = p.claim_layer(0, &[expert], None, None).unwrap();
                    jobs = c.jobs.len();
                    let res = run_jobs(&p, &c.jobs);
                    p.publish(&c.jobs, &res).unwrap();
                }
                jobs
            });
            rx.recv().unwrap_or_else(|_| panic!("channel closed")); // the waiter has claimed (saw the foreign Pending slot)
            {
                let mut p = pool.lock().unwrap();
                if ok {
                    let res = run_jobs(&p, &c.jobs);
                    p.publish(&c.jobs, &res).unwrap();
                } else {
                    let res = vec![Err(anyhow::anyhow!("injected"))];
                    assert!(p.publish(&c.jobs, &res).is_err());
                }
            }
            let waiter_jobs = match waiter.join() { Ok(v) => v, Err(_) => panic!("joined thread panicked") };
            assert_eq!(waiter_jobs, if ok { 0 } else { 1 }, "expert {expert}: no double read on publish, one re-claim on rollback");
            assert_eq!(slot_state(&pool.lock().unwrap(), 0, expert), SlotState::Occupied);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pending_claim_dedupes_across_tokens() {
        let Some(_gpu) = pending_gpu("pending_claim_dedupes_across_tokens") else { return };
        let dir = make_prand_store("pend_dd", 1, 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 4.0);
        pool.begin_batch();
        let before = read_kind_stats();
        let wanted = [1usize, 2, 1, 2, 3, 1];
        let c = pool.claim_layer(0, &wanted, None, None).unwrap();
        assert_eq!(c.resolved, wanted.to_vec());
        assert_eq!(c.jobs.len(), 3, "one job per unique expert");
        assert!(c.foreign.is_empty());
        let mut slots: Vec<usize> = c.jobs.iter().map(|j| j.slot).collect();
        slots.sort();
        slots.dedup();
        assert_eq!(slots.len(), 3);
        assert_eq!(pool.snapshot(), (3, 3), "duplicates are hits, unique experts misses");
        let res = run_jobs(&pool, &c.jobs);
        pool.publish(&c.jobs, &res).unwrap();
        let after = read_kind_stats();
        if expert_ssd_store::ssd_pool_stats_enabled() {
            assert_eq!(after.0 .1 - before.0 .1, 3, "full_miss_read count = unique misses");
        } else {
            assert_eq!(after, before, "read-kind counters only count when LAIATH_SSD_POOL_STATS=1");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pending_locked_path_rejects() {
        let Some(_gpu) = pending_gpu("pending_locked_path_rejects") else { return };
        let dir = make_prand_store("pend_lk", 1, 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 4.0);
        pool.begin_batch();
        let c = pool.claim_layer(0, &[1], None, None).unwrap();
        match pool.get_or_fetch_all(0, 1) {
            Err(e) => assert!(e.to_string().contains("pending slot in locked path"), "unexpected error: {e}"),
            Ok(_) => panic!("locked path must reject a Pending slot"),
        }
        let res = run_jobs(&pool, &c.jobs);
        pool.publish(&c.jobs, &res).unwrap();
        assert!(pool.get_or_fetch_all(0, 1).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    type SlotSnap = Option<(usize, usize, SlotState, u64, u64, u64, u8)>;
    type PoolSnap = (Vec<SlotSnap>, Vec<((usize, usize), usize)>, (u64, u64, u64, u64), Vec<usize>, u64);

    fn pool_snap(p: &HostSoaPool) -> PoolSnap {
        let slots = p.slots.iter().map(|s| s.as_ref().map(|s| (
            s.layer, s.expert_idx, s.state, s.lru_tick, s.batch_tick, s.freq, s.loaded_planes.0,
        ))).collect();
        let mut keys: Vec<((usize, usize), usize)> = p.key_to_slot.iter().map(|(k, v)| (*k, *v)).collect();
        keys.sort();
        let free: Vec<usize> = p.free_list.lock().unwrap().iter().copied().collect();
        (slots, keys, (p.tick, p.batch_tick, p.hits, p.misses), free, p.smoe_subs.load(Ordering::Relaxed))
    }

    pub(crate) type StatsSnap = (u64, u64, u64, u64, u64, u64, [u64; 8], u64, u64, [u64; 4], [u64; 8], [u64; 8]);

    /// Install PoolStats (normally env-gated by `LAIATH_SSD_POOL_STATS=1`) so `record_fetch` runs.
    pub(crate) fn enable_stats(p: &mut HostSoaPool) {
        p.stats = Some(PoolStats::new());
    }

    /// Exact PoolStats counters (`weighted_misses` as f64 bits) for legacy-vs-claim twins.
    pub(crate) fn stats_snap(p: &HostSoaPool) -> StatsSnap {
        let s = p.stats.as_ref().expect("enable_stats first");
        (
            s.expert_attempts, s.expert_misses, s.weighted_misses.to_bits(),
            s.call_attempts, s.call_misses,
            s.miss_total, s.miss_rank_hist,
            s.sub_scan_total, s.sub_scan_with_sub, s.sub_rank_hist,
            s.sub_alpha_hist, s.sub_qualify_by_rank,
        )
    }

    /// Drive 6 steps x 3 layers (2 tokens, top-2 each, 16-expert top-16 context) through either
    /// the legacy `try_smoe_substitute` + `get_or_fetch_all` loop or `claim_layer` + a synchronous
    /// read + `publish`; returns per-layer (resolved experts, full pool snapshot) + read-kind deltas.
    fn drive_smoe_sequence(
        dir: &std::path::Path, claim_mode: bool, smoe: bool,
    ) -> (Vec<(Vec<usize>, PoolSnap, StatsSnap)>, (u64, u64, u64), (u64, u64)) {
        let mut pool = HostSoaPool::new(dir.to_path_buf(), 3, 16, 0.17); // capacity 8
        enable_stats(&mut pool);
        assert_eq!(pool.capacity, 8);
        let k0 = read_kind_stats();
        let g0 = ssd_expert_stats_snapshot();
        let mut rng = 0x1234_5678_9ABC_DEF1u64;
        let mut next = move || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
        let mut out = Vec::new();
        for _step in 0..6 {
            for layer in 0..3 {
                let (mut topk, mut wgt, mut t16, mut raw) = (vec![], vec![], vec![], vec![]);
                for _tok in 0..2 {
                    let mut perm: Vec<usize> = (0..16).collect();
                    for i in (1..16).rev() {
                        perm.swap(i, (next() % (i as u64 + 1)) as usize);
                    }
                    topk.extend_from_slice(&perm[..2]);
                    wgt.extend_from_slice(&[0.6f32, 0.4]);
                    t16.extend_from_slice(&perm);
                    raw.extend((0..16).map(|i| 5.0f32 - 0.18 * i as f32));
                }
                pool.begin_batch();
                pool.set_topk_context(&topk, &wgt, &t16, &raw, 2);
                let alpha = if smoe { Some(0.35f32) } else { None };
                let resolved: Vec<usize> = if claim_mode {
                    claim_run_publish(&mut pool, layer, &topk, alpha).resolved
                } else {
                    topk.iter().map(|&e| {
                        let eff = alpha.and_then(|a| pool.try_smoe_substitute(layer, e, a)).unwrap_or(e);
                        pool.get_or_fetch_all(layer, eff).unwrap();
                        eff
                    }).collect()
                };
                out.push((resolved, pool_snap(&pool), stats_snap(&pool)));
            }
        }
        let k1 = read_kind_stats();
        let g1 = ssd_expert_stats_snapshot();
        let d = |a: (u64, u64), b: (u64, u64)| b.1 - a.1; // call counts only; nanos are wall-time
        (out, (d(k0.0, k1.0), d(k0.1, k1.1), d(k0.2, k1.2)), (g1.0 - g0.0, g1.1 - g0.1))
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pending_claim_smoe_order_matches_legacy() {
        let Some(_gpu) = pending_gpu("pending_claim_smoe_order_matches_legacy") else { return };
        let dir = make_prand_store("pend_smoe", 3, 16);
        for smoe in [false, true] {
            let (legacy, lc, lg) = drive_smoe_sequence(&dir, false, smoe);
            let (claimed, cc, cg) = drive_smoe_sequence(&dir, true, smoe);
            assert_eq!(legacy.len(), claimed.len());
            for (i, (l, c)) in legacy.iter().zip(claimed.iter()).enumerate() {
                assert_eq!(l.0, c.0, "smoe={smoe} layer-step {i}: resolved experts differ");
                assert_eq!(l.1, c.1, "smoe={smoe} layer-step {i}: pool state differs");
                assert_eq!(l.2, c.2, "smoe={smoe} layer-step {i}: PoolStats differ");
            }
            assert_eq!(lc, cc, "smoe={smoe}: read-kind call counters differ");
            if expert_ssd_store::ssd_pool_stats_enabled() {
                assert!(lc.0 > 0, "smoe={smoe}: full_miss read calls must be > 0");
            } else {
                assert_eq!(lc, (0, 0, 0), "read-kind counters only count when LAIATH_SSD_POOL_STATS=1");
            }
            assert_eq!(lg, cg, "smoe={smoe}: global SSD_EXPERT hits/misses deltas differ");
            if !smoe {
                assert!(legacy.last().unwrap().2 .1 > 0, "expert_misses must be > 0");
            }
            let last = &legacy.last().unwrap().1;
            if smoe {
                assert!(last.4 > 0, "SMOE substitutions must occur in the sequence");
            }
            assert!(last.2 .3 > 8, "evictions must occur (misses {} <= capacity)", last.2 .3);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ------------------------------------------------------------------
    // dGPU 3-tier tests (task 10-08-dgpu-smoe-3tier, WP2).
    //
    // Each behaviour has a `*_mock` twin that runs everywhere (mock `TierIo`
    // over plain host memory) and a GPU twin named exactly like the V02
    // evidence line (real device-only slab + pinned host tier). The GPU twins
    // skip unless `LAIATH_TEST_GPU=1` and print `GPU_RAN=<test>` when they run.
    // ------------------------------------------------------------------

    use crate::model::expert_tiers::{HostAlloc, TierBudget, TierIo};
    use std::cell::RefCell;
    use std::rc::Rc;

    const TS: usize = 4096; // tiny-store slot size: padded_block_len of 3 x 288 B records

    pub(crate) fn prand(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut v = Vec::with_capacity(n + 8);
        while v.len() < n {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            v.extend_from_slice(&s.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes());
        }
        v.truncate(n);
        v
    }

    /// Distinct pseudo-random record bytes per (layer, expert, kind) (RT-19).
    pub(crate) fn make_prand_store(name: &str, n_layers: usize, n_experts: usize) -> std::path::PathBuf {
        let dir = test_dir(name);
        for layer in 0..n_layers {
            for (k, kind) in [expert_ssd_store::ExpertKind::Gate,
                              expert_ssd_store::ExpertKind::Up,
                              expert_ssd_store::ExpertKind::Down].into_iter().enumerate() {
                let experts: Vec<Vec<u8>> = (0..n_experts)
                    .map(|e| prand(((layer * 100_003 + e) * 3 + k + 1) as u64, 2 * 144)).collect();
                write_expert_record_file_for_test(&dir, layer, kind, 12, &experts).unwrap();
            }
            expert_ssd_store::convert_layer_to_combined(&dir, layer).unwrap();
        }
        dir
    }

    /// First `padded_block_len` bytes of an expert as the SSD reader returns them.
    pub(crate) fn expected_block(dir: &std::path::Path, layer: usize, e: usize) -> Vec<u8> {
        let (mut f, hdr) = expert_ssd_store::open_combined(dir, layer).unwrap();
        let n = hdr.padded_block_len as usize;
        let mut raw = vec![0u8; n + 4096];
        let off = (4096 - raw.as_ptr() as usize % 4096) % 4096;
        expert_ssd_store::read_expert_combined_into(&mut f, &hdr, e, 0..n, &mut raw[off..off + n]).unwrap();
        raw[off..off + n].to_vec()
    }

    fn budget(n1: usize, n2: usize) -> TierBudget {
        TierBudget { vram_slots: n1, host_slots_max: n2, host_budget_bytes: n2 * TS,
                     host_shrunk: false, coverage_full: false, kv_budget: 0 }
    }

    struct MockIo { waits: Rc<RefCell<usize>> }
    impl TierIo for MockIo {
        fn h2d(&mut self, dev: *mut u8, host: *const u8, n: usize) -> anyhow::Result<()> {
            unsafe { std::ptr::copy_nonoverlapping(host, dev, n) };
            Ok(())
        }
        fn swap(&mut self, dev: *mut u8, host_out: *mut u8, host_in: *const u8, n: usize) -> anyhow::Result<()> {
            unsafe {
                std::ptr::copy_nonoverlapping(dev as *const u8, host_out, n);
                std::ptr::copy_nonoverlapping(host_in, dev, n);
            }
            Ok(())
        }
        fn wait_copies(&mut self) -> anyhow::Result<()> {
            *self.waits.borrow_mut() += 1;
            Ok(())
        }
    }

    struct VecAlloc(Vec<Vec<u8>>);
    impl HostAlloc for VecAlloc {
        fn alloc_chunk(&mut self, bytes: usize) -> Option<*mut u8> {
            let mut v = vec![0u8; bytes];
            let p = v.as_mut_ptr();
            self.0.push(v);
            Some(p)
        }
        fn mem_available(&self) -> Option<u64> { None }
    }

    /// Mock slab (host memory) or real device-only slab + pinned host tier.
    struct Env {
        gpu: bool,
        _mock_mem: Vec<u8>,
        slab: *mut u8,
        waits: Rc<RefCell<usize>>,
    }

    impl Env {
        fn new(gpu: bool, n1: usize) -> Env {
            let waits = Rc::new(RefCell::new(0));
            if gpu {
                let slab = laiath_kernels::gpu::raw_malloc_device_only(n1 * TS);
                assert!(!slab.is_null(), "raw_malloc_device_only failed");
                Env { gpu, _mock_mem: Vec::new(), slab, waits }
            } else {
                let mut mem = vec![0u8; n1 * TS + 4096];
                let slab = mem.as_mut_ptr();
                Env { gpu, _mock_mem: mem, slab, waits }
            }
        }

        fn pool(&self, dir: &std::path::Path, n_layers: usize, n_experts: usize, b: &TierBudget) -> HostSoaPool {
            if self.gpu {
                HostSoaPool::new_tiered(
                    dir.to_path_buf(), n_layers, n_experts, b, self.slab,
                    Box::new(SyclTierIo::new()), Box::new(PinnedHostAlloc::new()),
                ).unwrap()
            } else {
                HostSoaPool::new_tiered_inner(
                    dir.to_path_buf(), n_layers, n_experts, b, self.slab,
                    Box::new(MockIo { waits: self.waits.clone() }), Box::new(VecAlloc(Vec::new())), false,
                ).unwrap()
            }
        }

        /// Device bytes of `p` once outstanding tier copies are done.
        fn read_dev(&self, p: *const u8, n: usize) -> Vec<u8> {
            if self.gpu {
                assert_eq!(laiath_kernels::gpu::raw_copy_queue_wait_tiers(), 0);
                let mut v = vec![0u8; n];
                assert_eq!(laiath_kernels::gpu::raw_memcpy_d2h(v.as_mut_ptr(), p, n), 0);
                v
            } else {
                unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
            }
        }
    }

    fn gpu_enabled(test: &str) -> Option<laiath_kernels::gpu::GpuDevice> {
        if std::env::var("LAIATH_TEST_GPU").ok().as_deref() != Some("1") {
            eprintln!("[expert_host_pool] {test}: skipping GPU test (set LAIATH_TEST_GPU=1)");
            return None;
        }
        match laiath_kernels::gpu::GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN={test}");
                Some(g)
            }
            Err(e) => panic!("{test}: LAIATH_TEST_GPU=1 but GPU init failed: {e:?}"),
        }
    }

    /// One fetch in its own batch; verifies the device bytes equal the SSD record.
    fn fetch_check(env: &Env, pool: &mut HostSoaPool, dir: &std::path::Path, k: (usize, usize)) {
        pool.begin_batch();
        let (p, n) = {
            let c = pool.get_or_fetch_all(k.0, k.1).unwrap();
            (c.data as *const u8, c.gate_len + c.up_len + c.down_len)
        };
        let want = expected_block(dir, k.0, k.1);
        assert!(n <= want.len());
        assert_eq!(env.read_dev(p, want.len()), want, "device bytes != store bytes for {k:?}");
    }

    fn tier_counters(pool: &mut HostSoaPool) -> crate::model::expert_tiers::TierCounters {
        pool.log_tier_stats();
        pool.tiers.as_ref().unwrap().host.counters.clone()
    }

    fn run_fetch_sequence(gpu: bool, name: &str) {
        let (n_layers, n_experts, n1, n2) = (2usize, 8usize, 3usize, 4usize);
        let dir = make_prand_store(name, n_layers, n_experts);
        let env = Env::new(gpu, n1);
        let mut pool = env.pool(&dir, n_layers, n_experts, &budget(n1, n2));
        let s = TS as u64;

        // (a) SSD fills into free VRAM slots
        for e in 0..3 { fetch_check(&env, &mut pool, &dir, (0, e)); }
        let c = tier_counters(&mut pool);
        assert_eq!((c.ssd_reads, c.vram_hits, c.demotions), (3, 0, 0));
        // (b) VRAM hit
        fetch_check(&env, &mut pool, &dir, (0, 0));
        assert_eq!(tier_counters(&mut pool).vram_hits, 1);
        // (c) SSD fill with demotion of a VRAM victim to the host tier
        fetch_check(&env, &mut pool, &dir, (0, 3));
        let c = tier_counters(&mut pool);
        assert_eq!((c.ssd_reads, c.demotions), (4, 1));
        assert_eq!(pool.tiers.as_ref().unwrap().host.used(), 1);
        let demoted: (usize, usize) = *pool.tiers.as_ref().unwrap().host.keys().next().unwrap();
        assert!(!pool.contains(demoted.0, demoted.1));
        // (d) host hit: promotion, victim demoted in turn
        fetch_check(&env, &mut pool, &dir, demoted);
        let c = tier_counters(&mut pool);
        assert_eq!((c.host_hits, c.ssd_reads, c.demotions), (1, 4, 2));
        assert!(pool.contains(demoted.0, demoted.1));
        // (e) churn through all 16 experts twice: forces host drops (N2 = 4) and SSD re-reads
        for _ in 0..2 {
            for l in 0..n_layers { for e in 0..n_experts { fetch_check(&env, &mut pool, &dir, (l, e)); } }
        }
        let c = tier_counters(&mut pool);
        assert!(c.host_drops > 0, "host tier never dropped: {}", c.log_line());
        assert!(c.ssd_rereads > 0, "no SSD re-read after a host drop: {}", c.log_line());
        assert!(c.host_hits > 1 && c.vram_hits > 1, "{}", c.log_line());
        // conservation (plan §3.8)
        assert!(c.accounting_ok, "{}", c.log_line());
        assert_eq!(c.h2d_bytes, s * (c.host_hits + c.ssd_reads), "{}", c.log_line());
        assert_eq!(c.d2h_bytes, s * c.demotions, "{}", c.log_line());
        assert!(pool.tiers.as_ref().unwrap().host.used() <= n2);
        assert!(pool.key_to_slot.len() <= n1);
        // free_list never grows on a tiered pool and slab slots are never freed individually
        assert!(pool.slots.iter().all(|s| s.as_ref().map_or(true, |s| !s.owned)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Request-end stats line of a streaming tiered pool (weights.rs `log_table_stats_if_active`) refreshes the
    /// same counters as the periodic line, with no 500-batch tick reached (V12: a short MTP request printed none).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stream_tier_stats_request_end_mock() {
        let (n_layers, n_experts, n1, n2) = (2usize, 8usize, 3usize, 4usize);
        let dir = make_prand_store("tier_req_end_mock", n_layers, n_experts);
        let env = Env::new(false, n1);
        let mut pool = env.pool(&dir, n_layers, n_experts, &budget(n1, n2));
        for e in 0..4 { fetch_check(&env, &mut pool, &dir, (0, e)); }
        assert!(pool.table.is_none() && pool.total_fetches < 500);
        pool.log_stream_tier_stats();
        let c = pool.tiers.as_ref().unwrap().host.counters.clone();
        assert_eq!((c.ssd_reads, c.demotions, c.vram_used, c.host_used), (4, 1, 3, 1), "{}", c.log_line());
        assert!(c.accounting_ok, "{}", c.log_line());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tiered_pool_fetch_vram_host_ssd_mock() {
        run_fetch_sequence(false, "tier_seq_mock");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tiered_pool_fetch_vram_host_ssd() {
        let Some(_g) = gpu_enabled("tiered_pool_fetch_vram_host_ssd") else { return };
        run_fetch_sequence(true, "tier_seq_gpu");
    }

    /// WP5 U3: a Shard pool (`open_files` empty) reports 3 planes per layer from `ShardSource::layout` and
    /// the table fill reads every expert bit-equal to `ShardSource::read_expert` (host placements only).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_shard_source_3plane_fill() {
        use crate::model::expert_shard_source::tests::fixture_two_layers;
        let (dir, p1) = fixture_two_layers("table_shard3");
        let gguf = crate::model::gguf::GgufFile::open(&p1).unwrap();
        let (n_layers, n_experts) = (2usize, 4usize);
        let src = Arc::new(ShardSource::open(&gguf, n_layers, n_experts).unwrap());
        let env = Env::new(false, 2);
        let mut pool = HostSoaPool::new_tiered_inner(
            ColdSource::Shard(src.clone()), n_layers, n_experts, &budget(2, 8), env.slab,
            Box::new(MockIo { waits: env.waits.clone() }), Box::new(VecAlloc(Vec::new())), false,
        ).unwrap();
        assert!(pool.open_files.is_empty());
        let planes = pool.table_layer_planes().unwrap();
        assert_eq!(planes.len(), n_layers);
        for (l, lp) in planes.iter().enumerate() {
            let lay = src.layout(l).unwrap();
            assert_eq!(lp.n_planes, 3);
            assert_eq!(lp.offs[..3], [0u64, lay.lens[0] as u64, (lay.lens[0] + lay.lens[1]) as u64]);
        }
        let s = pool.max_block_len;
        let mut bufs: Vec<Vec<u8>> = (0..n_layers * n_experts).map(|_| vec![0xEEu8; s]).collect();
        let host_ptrs: Vec<*mut u8> = bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
        let placement: Vec<Loc> = (0..n_layers * n_experts).map(Loc::Host).collect();
        let mut none = HashMap::new();
        let got = fill_experts(&mut none, Some(src.as_ref()), &placement, n_layers, n_experts, s, std::ptr::null_mut(), &host_ptrs)
            .unwrap();
        let mut want_total = 0u64;
        for l in 0..n_layers {
            let n = src.layout(l).unwrap().block_len();
            for e in 0..n_experts {
                let mut want = vec![0u8; s];
                assert_eq!(src.read_expert(l, e, &mut want).unwrap(), n);
                assert_eq!(&bufs[l * n_experts + e][..n], &want[..n], "expert ({l},{e})");
                want_total += n as u64;
            }
        }
        assert_eq!(got, want_total);
        // positive control: the fill errors without a shard source and an empty file map
        assert!(fill_experts(&mut none, None, &placement, n_layers, n_experts, s, std::ptr::null_mut(), &host_ptrs).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// RT-9: `cpu_stream_boundary` feeds `policy_evaluate` the per-forward host (host hits + CPU-served reads) and
    /// VRAM deltas, once per new forward; a pool without a CPU runtime feeds nothing.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpu_stream_boundary_feeds_host_and_cpu_reads() {
        use crate::model::cpu_expert::{CpuDiag, CpuExpert, DoneProbe};
        use crate::model::expert_shard_source::tests::fixture_two_layers;
        struct DoneZero;
        impl DoneProbe for DoneZero {
            fn done_seq(&self, _parity: usize) -> u32 { 0 }
        }
        let (dir, p1) = fixture_two_layers("cpu_stream_boundary");
        let gguf = crate::model::gguf::GgufFile::open(&p1).unwrap();
        let (n_layers, n_experts) = (2usize, 4usize);
        let src = Arc::new(ShardSource::open(&gguf, n_layers, n_experts).unwrap());
        let env = Env::new(false, 2);
        let mk = || HostSoaPool::new_tiered_inner(
            ColdSource::Shard(src.clone()), n_layers, n_experts, &budget(2, 8), env.slab,
            Box::new(MockIo { waits: env.waits.clone() }), Box::new(VecAlloc(Vec::new())), false,
        ).unwrap();
        let bump = |pool: &mut HostSoaPool, host: u64, cpu: u64, vram: u64| {
            let t = pool.tiers.as_mut().unwrap();
            t.host.counters.host_hits += host;
            t.host.counters.vram_hits += vram;
            pool.cpu_stream.host_cpu_reads += cpu;
        };
        let mut pool = mk();
        pool.set_cpu_expert(Arc::new(CpuExpert::new(Arc::new(DoneZero), false, CpuDiag::None)));
        // first forward (layers 8, 9): no previous layer / increasing layers -> nothing fed
        pool.cpu_stream_boundary(8);
        pool.cpu_stream_boundary(9);
        assert!(pool.cpu_stream.fed.is_empty());
        // forward 1 reads, then forward 2 starts (layer 8 <= last 9): feeds host_hits + cpu reads, and vram hits
        bump(&mut pool, 5, 2, 3);
        pool.cpu_stream_boundary(8);
        assert_eq!(pool.cpu_stream.fed, vec![(7, 3)]);
        // a second forward feeds only the new deltas
        bump(&mut pool, 1, 4, 6);
        pool.cpu_stream_boundary(9);
        assert_eq!(pool.cpu_stream.fed.len(), 1, "an increasing layer is not a new forward");
        pool.cpu_stream_boundary(8);
        assert_eq!(pool.cpu_stream.fed, vec![(7, 3), (5, 6)]);
        // a pool without a CPU runtime feeds nothing
        let mut plain = mk();
        plain.cpu_stream_boundary(8);
        plain.cpu_stream_boundary(9);
        bump(&mut plain, 5, 2, 3);
        plain.cpu_stream_boundary(8);
        assert!(plain.cpu_stream.fed.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Test helper (reused by the gate WP): moves `keys` (at most `vram_slots` of them) of `layer` from the
    /// SSD into VRAM, then demotes them to the host tier by fetching two `fillers` in a later batch. Asserts
    /// each key is host-resident and not VRAM-resident.
    pub(crate) fn demote_to_host(pool: &mut HostSoaPool, layer: usize, keys: &[usize], fillers: &[usize]) {
        pool.begin_batch();
        for &e in keys {
            pool.get_or_fetch_all(layer, e).unwrap();
        }
        pool.begin_batch();
        for &e in fillers {
            pool.get_or_fetch_all(layer, e).unwrap();
        }
        pool.begin_batch();
        for &e in keys {
            assert!(pool.host_slot_ptr((layer, e)).is_some() && !pool.contains(layer, e), "key {e} not demoted to host");
        }
    }

    /// One CPU split of `flat` in its own batch (the CPU pins are released afterwards).
    fn split_once(pool: &mut HostSoaPool, flat: &[usize]) {
        pool.begin_batch();
        let sp = pool.fetch_split_for_cpu(0, flat).unwrap();
        assert!(sp.cpu.len() >= 1);
        pool.release_cpu_pins();
    }

    /// Engine order of one CPU split (begin_batch, fetch_split_for_cpu, release_cpu_pins); returns the split.
    fn split_call(pool: &mut HostSoaPool, flat: &[usize]) -> CpuSplit {
        pool.begin_batch();
        let sp = pool.fetch_split_for_cpu(0, flat).unwrap();
        pool.release_cpu_pins();
        sp
    }

    /// Precondition of a gate row: `k` is host-resident and not VRAM-resident.
    fn assert_host_only(pool: &HostSoaPool, k: usize) {
        assert!(pool.host_slot_ptr((0, k)).is_some() && !pool.contains(0, k), "key {k} not host-only");
    }

    /// Demotes filler pairs (bounded: 3 pairs) until `k` has left both tiers (host tier of 2 slots).
    fn drop_from_host(pool: &mut HostSoaPool, k: usize) {
        let mut reached = false;
        for pair in [[2usize, 3], [4, 5], [2, 3]] {
            pool.begin_batch();
            for e in pair {
                pool.get_or_fetch_all(0, e).unwrap();
            }
            pool.begin_batch();
            if pool.host_slot_ptr((0, k)).is_none() && !pool.contains(0, k) {
                reached = true;
                break;
            }
        }
        assert!(reached, "key {k} never left the host tier");
    }

    /// C-H-GATE: the Nth CPU-eligible use of a host-residency episode promotes the key.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hot_gate_promotes_on_nth_cpu_hit() {
        let dir = make_prand_store("hot_gate_promotes_on_nth", 1, 8);
        let env = Env::new(false, 2);
        let mut pool = env.pool(&dir, 1, 8, &budget(2, 8));
        const K: usize = 1;
        demote_to_host(&mut pool, 0, &[K], &[6, 7]);
        pool.set_promote_after(Some(3));
        for want in [1usize, 1, 0] {
            assert_host_only(&pool, K);
            assert_eq!(split_call(&mut pool, &[K]).cpu.len(), want);
        }
        assert!(pool.contains(0, K));
        assert_eq!(pool.gate_promotions(), 1);
        assert_eq!(pool.hot_count((0, K)), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Gate off (None): a CPU-served key is never promoted.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hot_gate_off_never_promotes() {
        let dir = make_prand_store("hot_gate_off", 1, 8);
        let env = Env::new(false, 2);
        let mut pool = env.pool(&dir, 1, 8, &budget(2, 8));
        const K: usize = 1;
        demote_to_host(&mut pool, 0, &[K], &[6, 7]);
        assert_eq!(pool.promote_after(), None);
        for _ in 0..5 {
            assert_host_only(&pool, K);
            assert_eq!(split_call(&mut pool, &[K]).cpu.len(), 1);
            assert!(!pool.contains(0, K));
        }
        assert_eq!(pool.gate_promotions(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A VRAM insert (the gate promotion) zeroes the count: the next episode starts at 0.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hot_gate_resets_on_vram_insert() {
        let dir = make_prand_store("hot_gate_resets_vram", 1, 8);
        let env = Env::new(false, 2);
        let mut pool = env.pool(&dir, 1, 8, &budget(2, 8));
        const K: usize = 1;
        demote_to_host(&mut pool, 0, &[K], &[6, 7]);
        pool.set_promote_after(Some(2));
        assert_host_only(&pool, K);
        assert_eq!(split_call(&mut pool, &[K]).cpu.len(), 1);
        assert_host_only(&pool, K);
        assert_eq!(split_call(&mut pool, &[K]).cpu.len(), 0);
        assert!(pool.contains(0, K));
        demote_to_host(&mut pool, 0, &[K], &[2, 3]);
        assert_eq!(split_call(&mut pool, &[K]).cpu.len(), 1);
        assert_eq!(pool.hot_count((0, K)), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An SSD read into VRAM zeroes the count too.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hot_gate_resets_on_ssd_insert() {
        let dir = make_prand_store("hot_gate_resets_ssd", 1, 8);
        let env = Env::new(false, 2);
        let mut pool = env.pool(&dir, 1, 8, &budget(2, 2));
        const K: usize = 1;
        demote_to_host(&mut pool, 0, &[K], &[6, 7]);
        pool.set_promote_after(Some(3));
        assert_eq!(split_call(&mut pool, &[K]).cpu.len(), 1);
        drop_from_host(&mut pool, K);
        pool.begin_batch();
        pool.get_or_fetch_all(0, K).unwrap();
        assert!(pool.contains(0, K));
        demote_to_host(&mut pool, 0, &[K], &[6, 7]);
        for want in [1usize, 1, 0] {
            assert_host_only(&pool, K);
            assert_eq!(split_call(&mut pool, &[K]).cpu.len(), want);
        }
        assert!(pool.contains(0, K));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// RT-156: a prefill host-tier re-entry zeroes the count.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hot_gate_resets_on_host_reentry() {
        let dir = make_prand_store("hot_gate_resets_reentry", 1, 8);
        let env = Env::new(false, 2);
        let mut pool = env.pool(&dir, 1, 8, &budget(2, 2));
        const K: usize = 1;
        demote_to_host(&mut pool, 0, &[K], &[6, 7]);
        pool.set_promote_after(Some(2));
        assert_eq!(split_call(&mut pool, &[K]).cpu.len(), 1);
        assert_eq!(pool.hot_count((0, K)), 1);
        drop_from_host(&mut pool, K);
        let other = (0..8usize)
            .find(|&e| e != K && pool.host_slot_ptr((0, e)).is_some() && !pool.contains(0, e))
            .expect("a host-resident key");
        pool.begin_batch();
        pool.get_or_fetch_all(0, other).unwrap();
        pool.begin_batch();
        let buf = vec![0u8; TS];
        assert_eq!(pool.release_prefill_pins(0, 0, &[(K, buf.as_ptr())]), 1);
        assert_host_only(&pool, K);
        assert_eq!(pool.hot_count((0, K)), 0);
        let before = pool.gate_promotions();
        assert_eq!(split_call(&mut pool, &[K]).cpu.len(), 1);
        assert_eq!(pool.gate_promotions(), before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// DA-49: one decision per distinct key per call; a key in 3 rows counts 1 and shares one pointer.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hot_gate_one_decision_per_call_rows() {
        let dir = make_prand_store("hot_gate_one_decision", 1, 8);
        let env = Env::new(false, 2);
        let mut pool = env.pool(&dir, 1, 8, &budget(2, 8));
        const K: usize = 1;
        demote_to_host(&mut pool, 0, &[K], &[6, 7]);
        pool.set_promote_after(Some(3));
        assert_host_only(&pool, K);
        let sp = split_call(&mut pool, &[K, K, K]);
        assert_eq!(sp.cpu.len(), 3);
        assert!(sp.cpu.iter().all(|&(_, p)| p == sp.cpu[0].1));
        assert_eq!(pool.hot_count((0, K)), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A promoted key leaves the CPU pins of the other keys of the call untouched.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hot_gate_promote_keeps_cpu_pins() {
        let dir = make_prand_store("hot_gate_keeps_pins", 1, 8);
        let env = Env::new(false, 2);
        let mut pool = env.pool(&dir, 1, 8, &budget(2, 8));
        const A: usize = 1;
        const B: usize = 2;
        demote_to_host(&mut pool, 0, &[A, B], &[6, 7]);
        pool.set_promote_after(Some(2));
        assert_host_only(&pool, B);
        assert_eq!(split_call(&mut pool, &[B]).cpu.len(), 1);
        assert_host_only(&pool, A);
        assert_host_only(&pool, B);
        pool.begin_batch();
        let sp = pool.fetch_split_for_cpu(0, &[A, B]).unwrap();
        assert_eq!(sp.cpu.len(), 1);
        assert!(pool.contains(0, B));
        assert_eq!(pool.cpu_pin_count(), 1);
        assert!(pool.host_slot_ptr((0, A)).is_some());
        pool.release_cpu_pins();
        assert_eq!(pool.cpu_pin_count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// RT-160: the setter refuses N = 1 (debug builds).
    #[cfg(debug_assertions)]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[should_panic]
    fn hot_gate_setter_range() {
        let dir = make_prand_store("hot_gate_setter_range", 1, 8);
        let env = Env::new(false, 2);
        let mut pool = env.pool(&dir, 1, 8, &budget(2, 8));
        pool.set_promote_after(Some(1));
    }

    /// C-H-DUMP: closed / open episodes, closing cause, gaps and the exact printed line.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hot_dump_line_format() {
        let dir = make_prand_store("hot_dump_line_format", 1, 8);
        let env = Env::new(false, 2);
        let mut pool = env.pool(&dir, 1, 8, &budget(2, 8));
        demote_to_host(&mut pool, 0, &[1, 2], &[6, 7]);
        pool.cpu_stream.steps = 10;
        split_once(&mut pool, &[1, 2]);
        pool.cpu_stream.steps = 11;
        split_once(&mut pool, &[1]);
        pool.cpu_stream.steps = 20;
        split_once(&mut pool, &[1]);
        // key 1 (3 uses) closes from the host tier; key 2 (1 use) stays open
        pool.begin_batch();
        pool.get_or_fetch_all(0, 1).unwrap();
        let line = pool.cpu_stream.hot_line();
        eprintln!("{line}");
        assert_eq!(
            line,
            "[moe_cpu] hot episodes=2 b1=0 b2=0 b3=1 b4=0 b5_8=0 b9p=0 o1=1 o2=0 o3=0 o4=0 o5_8=0 o9p=0 \
             open=1 closed_host=1 closed_ssd=0 gap1=1 gap2_4=0 gap5_16=1 gap17_64=0 gap65p=0 \
             promote_after=off gate_promotions=0"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Open-count buckets are a snapshot by current count; a key served once then closed lands in b1.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hot_dump_open_buckets() {
        let dir = make_prand_store("hot_dump_open_buckets", 1, 8);
        let env = Env::new(false, 2);
        let mut pool = env.pool(&dir, 1, 8, &budget(2, 8));
        demote_to_host(&mut pool, 0, &[1, 2], &[6, 7]);
        pool.cpu_stream.steps = 1;
        split_once(&mut pool, &[1, 2]);
        for s in 2..=5u64 {
            pool.cpu_stream.steps = s;
            split_once(&mut pool, &[1]);
        }
        pool.begin_batch();
        pool.get_or_fetch_all(0, 2).unwrap();
        let line = pool.cpu_stream.hot_line();
        eprintln!("{line}");
        assert!(line.contains(" episodes=2 "), "{line}");
        assert!(line.contains(" b1=1 "), "{line}");
        assert!(line.contains(" o5_8=1 "), "{line}");
        assert!(line.contains(" open=1 closed_host=1 closed_ssd=0 "), "{line}");
        assert!(line.contains(" gap1=4 "), "{line}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A pool without a CPU runtime never allocates the per-key vector; a host promotion neither panics nor counts.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hot_dump_no_cpu_runtime() {
        let dir = make_prand_store("hot_dump_no_cpu_runtime", 1, 8);
        let env = Env::new(false, 2);
        let mut pool = env.pool(&dir, 1, 8, &budget(2, 8));
        demote_to_host(&mut pool, 0, &[1], &[6, 7]);
        pool.begin_batch();
        pool.get_or_fetch_all(0, 1).unwrap();
        assert!(pool.contains(0, 1));
        assert!(pool.cpu_stream.use_count.is_empty() && pool.cpu_stream.last_step.is_empty());
        assert!(pool.cpu_stream.hot_line().contains(" episodes=0 "));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// RT-156: a prefill host-tier re-entry of a CPU-served key closes its episode as an SSD read.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hot_dump_prefill_reentry_closes() {
        let dir = make_prand_store("hot_dump_prefill_reentry", 1, 8);
        let env = Env::new(false, 2);
        let mut pool = env.pool(&dir, 1, 8, &budget(2, 2));
        const K: usize = 1;
        demote_to_host(&mut pool, 0, &[K], &[6, 7]);
        pool.cpu_stream.steps = 1;
        split_once(&mut pool, &[K]);
        // demote filler pairs until K has left both tiers (bounded: 3 pairs)
        let mut reached = false;
        for pair in [[2usize, 3], [4, 5], [2, 3]] {
            pool.begin_batch();
            for e in pair {
                pool.get_or_fetch_all(0, e).unwrap();
            }
            pool.begin_batch();
            if pool.host_slot_ptr((0, K)).is_none() && !pool.contains(0, K) {
                reached = true;
                break;
            }
        }
        assert!(reached, "K never left the host tier");
        // one host-source promotion of another host key, then begin_batch frees a slot
        let other = (0..8usize)
            .find(|&e| e != K && pool.host_slot_ptr((0, e)).is_some() && !pool.contains(0, e))
            .expect("a host-resident key");
        pool.begin_batch();
        pool.get_or_fetch_all(0, other).unwrap();
        pool.begin_batch();
        let buf = vec![0u8; TS];
        assert_eq!(pool.release_prefill_pins(0, 0, &[(K, buf.as_ptr())]), 1);
        let line = pool.cpu_stream.hot_line();
        eprintln!("{line}");
        assert!(line.contains(" episodes=1 "), "{line}");
        assert!(line.contains(" b1=1 "), "{line}");
        assert!(line.contains(" open=0 closed_host=0 closed_ssd=1 "), "{line}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// D19: the tiered pool over a `ColdSource::Shard` (2 layers x 4 experts, per-layer dtypes F32 / F16,
    /// layer 1 in shard 2): miss reads equal `ShardSource::read_expert`, `CombinedExpertData` follows the
    /// layout, `ssd_reads` counts the shard reads, host hits return the same bytes, `init_table` is Off.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tiered_shard_source_fetch() {
        use crate::model::expert_shard_source::tests::{expected_expert, fixture_two_layers};
        let (dir, p1) = fixture_two_layers("tiered");
        let gguf = crate::model::gguf::GgufFile::open(&p1).unwrap();
        let (n_layers, n_experts, n1, n2) = (2usize, 4usize, 2usize, 4usize);
        let src = Arc::new(ShardSource::open(&gguf, n_layers, n_experts).unwrap());
        assert_eq!(src.slot_bytes(), TS);
        let env = Env::new(false, n1);
        let mut pool = HostSoaPool::new_tiered_inner(
            ColdSource::Shard(src.clone()), n_layers, n_experts, &budget(n1, n2), env.slab,
            Box::new(MockIo { waits: env.waits.clone() }), Box::new(VecAlloc(Vec::new())), false,
        ).unwrap();
        assert!(pool.open_files.is_empty());
        let per = |l: usize| if l == 0 { [16usize; 3] } else { [8usize; 3] };
        let dtype = |l: usize| if l == 0 { 0u32 } else { 1u32 };
        // one fetch in its own batch; checks bytes against read_expert and the layout of the result
        let check = |pool: &mut HostSoaPool, (l, e): (usize, usize)| {
            pool.begin_batch();
            let (p, n, dts, lens) = {
                let c = pool.get_or_fetch_all(l, e).unwrap();
                (c.data as *const u8, c.gate_len + c.up_len + c.down_len,
                 [c.gate_dtype, c.up_dtype, c.down_dtype], [c.gate_len, c.up_len, c.down_len])
            };
            let lay = src.layout(l).unwrap();
            assert_eq!(dts, lay.dtypes, "dtypes of ({l},{e})");
            assert_eq!(dts, [dtype(l); 3]);
            assert_eq!(lens, lay.lens, "lens of ({l},{e})");
            assert_eq!(lens, per(l));
            assert_eq!(n, lay.block_len());
            let mut want = vec![0u8; src.slot_bytes()];
            let got_n = src.read_expert(l, e, &mut want).unwrap();
            assert_eq!(got_n, n);
            assert_eq!(&want[..n], &expected_expert(&gguf, l, e, per(l))[..], "read_expert vs file");
            assert_eq!(env.read_dev(p, n), &want[..n], "slot bytes of ({l},{e}) != read_expert bytes");
        };
        check(&mut pool, (0, 1));
        check(&mut pool, (1, 3));
        let c = tier_counters(&mut pool);
        assert_eq!((c.ssd_reads, c.host_hits, c.vram_hits), (2, 0, 0), "{}", c.log_line());
        // VRAM is full (n1 = 2): the next miss demotes a victim to the host tier
        check(&mut pool, (0, 2));
        let c = tier_counters(&mut pool);
        assert_eq!((c.ssd_reads, c.demotions), (3, 1), "{}", c.log_line());
        let demoted: (usize, usize) = *pool.tiers.as_ref().unwrap().host.keys().next().unwrap();
        assert!(!pool.contains(demoted.0, demoted.1));
        // re-fetch the demoted expert: host hit, same bytes, no new shard read
        check(&mut pool, demoted);
        let c = tier_counters(&mut pool);
        assert_eq!((c.host_hits, c.ssd_reads), (1, 3), "{}", c.log_line());
        let mode = pool.init_table(&table_opts(n2));
        assert!(matches!(mode, TableMode::Off(_)), "init_table on a shard pool must be Off");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn run_read_error_rollback(gpu: bool, name: &str) {
        let (n_layers, n_experts) = (2usize, 8usize);
        let dir = make_prand_store(name, n_layers, n_experts);
        // truncate layer 1 so experts >= 3 cannot be read in full
        let path = expert_ssd_store::combined_file_path(&dir, 1);
        let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(4096 + 3 * TS as u64 + 100).unwrap();
        drop(f);
        let env = Env::new(gpu, 3);
        let mut pool = env.pool(&dir, n_layers, n_experts, &budget(3, 4));
        fetch_check(&env, &mut pool, &dir, (0, 0));
        pool.begin_batch();
        let snap = |pool: &mut HostSoaPool| {
            let line = tier_counters(pool).log_line();
            let free = pool.free_list.lock().unwrap().len();
            (pool.key_to_slot.len(), pool.tiers.as_ref().unwrap().host.used(), free,
             pool.hits, pool.misses, pool.tick, line)
        };
        let before = snap(&mut pool);
        assert!(pool.get_or_fetch_all(1, 7).is_err(), "truncated read must fail");
        let after = snap(&mut pool);
        assert_eq!(before, after, "failed fetch must leave slot/host maps and counters unchanged");
        assert!(!pool.contains(1, 7));
        // the pool still works afterwards
        fetch_check(&env, &mut pool, &dir, (0, 1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tiered_ssd_read_error_rolls_back_slots_mock() {
        run_read_error_rollback(false, "tier_err_mock");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tiered_ssd_read_error_rolls_back_slots() {
        let Some(_g) = gpu_enabled("tiered_ssd_read_error_rolls_back_slots") else { return };
        run_read_error_rollback(true, "tier_err_gpu");
    }

    /// Demote a key to the host tier, optionally corrupt its host slot, promote it back and
    /// return `verify_mismatch` after the next `begin_batch` (verify reads the SSD record).
    fn run_verify_host_slot(flip: bool, name: &str) -> u64 {
        let (n_layers, n_experts, n1, n2) = (2usize, 8usize, 3usize, 4usize);
        let dir = make_prand_store(name, n_layers, n_experts);
        let env = Env::new(true, n1);
        let mut pool = env.pool(&dir, n_layers, n_experts, &budget(n1, n2));
        pool.tiers.as_mut().unwrap().verify = true;
        for e in 0..4 { fetch_check(&env, &mut pool, &dir, (0, e)); } // 4th fill demotes one
        let k: (usize, usize) = *pool.tiers.as_ref().unwrap().host.keys().next().unwrap();
        if flip {
            let p = pool.tiers.as_ref().unwrap().host.lookup(k).unwrap();
            // SAFETY: `p` is the pinned host slot of K (>= 1 byte), no copy in flight.
            unsafe { *p ^= 0xFF };
        }
        if flip {
            // Host-hit promotion of the corrupted slot: device bytes now differ from the
            // store by design, so no byte check here -- verify must flag it instead.
            pool.begin_batch();
            pool.get_or_fetch_all(k.0, k.1).unwrap();
        } else {
            fetch_check(&env, &mut pool, &dir, k); // host-hit promotion
        }
        pool.begin_batch(); // runs the verify step
        let t = pool.tiers.as_ref().unwrap();
        assert!(t.pending_error.is_none(), "{:?}", t.pending_error);
        assert!(t.verified >= 5, "verified={}", t.verified);
        let m = t.verify_mismatch;
        let _ = std::fs::remove_dir_all(&dir);
        m
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tiered_verify_catches_corrupt_host_slot() {
        let Some(_g) = gpu_enabled("tiered_verify_catches_corrupt_host_slot") else { return };
        assert_eq!(run_verify_host_slot(false, "tier_vfy_ok"), 0);
        assert_eq!(run_verify_host_slot(true, "tier_vfy_flip"), 1);
    }

    fn run_evict_scan(gpu: bool, name: &str) {
        const N1: usize = 6144;
        let (n_layers, n_experts) = (2usize, 3200usize); // 6400 experts > N1
        let dir = make_prand_store(name, n_layers, n_experts);
        let env = Env::new(gpu, N1);
        let mut pool = env.pool(&dir, n_layers, n_experts, &budget(N1, 300));
        assert_eq!(pool.capacity, N1);
        // fill the VRAM tier (no eviction yet), 128 fetches per batch
        let keys: Vec<(usize, usize)> = (0..n_layers).flat_map(|l| (0..n_experts).map(move |e| (l, e))).collect();
        for chunk in keys[..N1].chunks(128) {
            pool.begin_batch();
            for &(l, e) in chunk { pool.get_or_fetch_all(l, e).unwrap(); }
        }
        assert_eq!(pool.tiers.as_ref().unwrap().evict_scans, 0);
        // one batch of misses: every miss scans exactly the N1 base slots once
        pool.begin_batch();
        let cur = pool.batch_tick;
        let batch = &keys[N1..];
        for &(l, e) in batch {
            pool.get_or_fetch_all(l, e).unwrap();
            // the victim was never a slot touched in the current batch
            let si = *pool.key_to_slot.get(&(l, e)).unwrap();
            assert_eq!(pool.slots[si].as_ref().unwrap().batch_tick, cur);
        }
        assert_eq!(pool.tiers.as_ref().unwrap().evict_scans as usize, batch.len());
        assert_eq!(pool.capacity, N1, "scan range is 0..N1");
        for &(l, e) in batch {
            assert!(pool.contains(l, e), "key fetched this batch was evicted within the batch");
        }
        let c = tier_counters(&mut pool);
        assert_eq!(c.demotions as usize, batch.len());
        assert!(c.accounting_ok, "{}", c.log_line());
        // WP5 extension: slots pinned by a prefill snapshot are never victims of the scan
        let src = pool.snapshot_layer_sources(1, 0).unwrap();
        let pinned: Vec<(usize, usize)> = src.iter().enumerate()
            .filter(|(_, s)| matches!(s, ExpertSource::Vram(_))).map(|(e, _)| (1, e)).collect();
        assert!(!pinned.is_empty());
        let host_keys: Vec<(usize, usize)> = pool.tiers.as_ref().unwrap().host.keys().take(64).copied().collect();
        for &(l, e) in &host_keys {
            pool.begin_batch();
            pool.get_or_fetch_all(l, e).unwrap();
            for k in &pinned {
                assert!(pool.contains(k.0, k.1), "pinned VRAM key {k:?} was chosen as a victim");
            }
        }
        pool.release_prefill_pins(1, 0, &[]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tiered_evict_scan_visits_n1_mock() {
        run_evict_scan(false, "tier_scan_mock");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tiered_evict_scan_visits_n1() {
        let Some(_g) = gpu_enabled("tiered_evict_scan_visits_n1") else { return };
        run_evict_scan(true, "tier_scan_gpu");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ptr_scratch_fits_mtp_batch() {
        // The scattered-kernel pointer scratch is sized per batch (moe_qwen.rs Phase 3,
        // `ensure_scattered_ptr_scratch_bytes`): 13 plane arrays x (tokens x 8 experts) x 8 B.
        // mc=1 K=2 verify (3 tokens) fits the 4 KiB minimum; mc=2 K=2 (6 tokens, V16) needs
        // 4992 B -> 8 KiB (the fixed 4 KiB scratch overflowed here: GPU NULL+offset faults).
        use super::super::expert_cache::{scattered_ptr_scratch_bytes as need, scattered_ptr_scratch_capacity as cap};
        let n_used = 8usize;
        assert_eq!(need(3 * n_used), 2496);
        assert_eq!(cap(need(3 * n_used)), 4096);
        assert_eq!(need(6 * n_used), 4992);
        assert!(need(6 * n_used) > 4096, "mc=2 K=2 does not fit the old fixed 4 KiB scratch");
        assert_eq!(cap(need(6 * n_used)), 8192);
        for mc in 1..=4usize {
            for k in 1..=3usize {
                let n_total = mc * (k + 1) * n_used;
                let c = cap(need(n_total));
                assert!(c >= 13 * n_total * 8 && c % 4096 == 0, "mc={mc} K={k}: cap {c}");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn legacy_smoe_subs_counted_on_substitute() {
        let (n_layers, n_experts) = (1usize, 8usize);
        let dir = make_prand_store("tier_smoe_cnt", n_layers, n_experts);
        let env = Env::new(false, 2);
        let mut pool = env.pool(&dir, n_layers, n_experts, &budget(2, 5));
        let top16_idx: Vec<usize> = vec![5, 1, 2, 3, 0, 4, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109];
        let top16_raw: Vec<f32> = (0..16).map(|i| 5.0 - 0.05 * i as f32).collect();
        pool.set_topk_context(&[5, 1], &[0.6, 0.4], &top16_idx, &top16_raw, 1);
        pool.begin_batch();
        pool.get_or_fetch_all(0, 2).unwrap();
        pool.get_or_fetch_all(0, 0).unwrap();
        pool.begin_batch();
        pool.get_or_fetch_all(0, 6).unwrap();
        pool.get_or_fetch_all(0, 7).unwrap();
        let p0 = pool.smoe_subs.load(Ordering::Relaxed);
        assert_eq!(pool.try_smoe_substitute(0, 5, 0.35), None);
        let nosub = pool.smoe_subs.load(Ordering::Relaxed) - p0;
        pool.begin_batch();
        pool.get_or_fetch_all(0, 2).unwrap();
        let g0 = expert_ssd_store::legacy_smoe_subs_total();
        assert_eq!(pool.try_smoe_substitute(0, 5, 0.35), Some(2));
        let pd = pool.smoe_subs.load(Ordering::Relaxed) - p0;
        let gd = expert_ssd_store::legacy_smoe_subs_total() - g0;
        assert_eq!(nosub, 0);
        assert_eq!(pd, 1);
        assert!(gd >= 1);
        println!("LEGACY_SMOE_COUNT pool_delta={pd} nosub_pool_delta={nosub} global_delta_ge1=1 ok");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn smoe_substitute_requires_vram_resident() {
        let (n_layers, n_experts) = (1usize, 8usize);
        let dir = make_prand_store("tier_smoe", n_layers, n_experts);
        let env = Env::new(false, 2);
        let mut pool = env.pool(&dir, n_layers, n_experts, &budget(2, 5));
        // token 0: top-2 = {5, 1}; ranked top-16 = 5,1,2,3,0,... with close raw logits
        // (6 and 7 are VRAM-resident below, so they are kept out of the candidate list;
        // ids >= n_experts are filler)
        let top16_idx: Vec<usize> = vec![5, 1, 2, 3, 0, 4, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109];
        let top16_raw: Vec<f32> = (0..16).map(|i| 5.0 - 0.05 * i as f32).collect();
        pool.set_topk_context(&[5, 1], &[0.6, 0.4], &top16_idx, &top16_raw, 1);
        // expert 2 and 0 fetched, then pushed out of VRAM into the host tier
        pool.begin_batch();
        pool.get_or_fetch_all(0, 2).unwrap();
        pool.get_or_fetch_all(0, 0).unwrap();
        pool.begin_batch();
        pool.get_or_fetch_all(0, 6).unwrap();
        pool.get_or_fetch_all(0, 7).unwrap();
        assert!(!pool.contains(0, 2) && !pool.contains(0, 0));
        assert!(pool.tiers.as_ref().unwrap().host.lookup((0, 2)).is_some());
        assert_eq!(pool.try_smoe_substitute(0, 5, 0.35), None, "host-only candidate must not substitute");
        assert_eq!(pool.smoe_subs.load(Ordering::Relaxed), 0);
        // bring expert 2 back into VRAM
        pool.begin_batch();
        pool.get_or_fetch_all(0, 2).unwrap();
        assert!(pool.contains(0, 2));
        assert_eq!(pool.try_smoe_substitute(0, 5, 0.35), Some(2));
        assert_eq!(pool.smoe_subs.load(Ordering::Relaxed), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn smoe_substitute_row_aware() {
        let (n_layers, n_experts) = (1usize, 32usize);
        let dir = make_prand_store("smoe_row", n_layers, n_experts);
        let env = Env::new(false, 2);
        let mut pool = env.pool(&dir, n_layers, n_experts, &budget(2, 5));
        let filler = |n: usize| -> Vec<usize> { (0..n).map(|i| 100 + i).collect() };
        // 3 rows x 16. Expert 5 is in the top-8 of rows 0 and 2 (different ranks), ranks 9.. start
        // with 20 (row 0) and 21 (row 2). Row 1 holds expert 6 with an out-of-bound miss logit.
        let mut t16: Vec<usize> = vec![];
        let mut raw: Vec<f32> = vec![];
        let mut r0 = vec![5, 1, 2, 3, 4, 6, 7, 8, 20]; r0.extend(filler(7)); t16.extend(r0);
        let mut r1 = vec![6, 1, 2, 3, 4, 7, 8, 9, 20]; r1.extend(filler(7)); t16.extend(r1);
        let mut r2 = vec![1, 2, 3, 5, 4, 6, 7, 8, 21]; r2.extend(filler(7)); t16.extend(r2);
        for t in 0..3 {
            for i in 0..16 {
                let v = if t == 1 && i == 0 { 9.0 } else { 5.0 - 0.02 * i as f32 };
                raw.push(v);
            }
        }
        let top_idx: Vec<usize> = (0..3).flat_map(|t| t16[t * 16..t * 16 + 8].to_vec()).collect();
        pool.set_topk_context(&top_idx, &vec![0.125f32; 24], &t16, &raw, 3);
        pool.begin_batch();
        pool.get_or_fetch_all(0, 20).unwrap();
        pool.get_or_fetch_all(0, 21).unwrap();
        assert!(pool.contains(0, 20) && pool.contains(0, 21));
        assert_eq!(pool.try_smoe_substitute_row(0, 5, Some(0), 0.35), Some(20));
        assert_eq!(pool.try_smoe_substitute_row(0, 5, Some(2), 0.35), Some(21));
        assert_eq!(pool.try_smoe_substitute_row(0, 6, Some(1), 0.35), None, "miss logit beyond the alpha bound");
        assert_eq!(pool.try_smoe_substitute_row(0, 5, Some(1), 0.35), None, "expert absent from row 1");
        assert_eq!(pool.try_smoe_substitute_row(0, 5, Some(3), 0.35), None, "row beyond smoe_n_tok");
        assert_eq!(pool.smoe_subs.load(Ordering::Relaxed), 2);
        assert_eq!(pool.try_smoe_substitute_row(0, 5, None, 0.35), Some(20), "None keeps first occurrence (row 0)");
        assert_eq!(pool.try_smoe_substitute(0, 5, 0.35), Some(20));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn locked_fallback_substitute_not_reread() {
        let Some(_gpu) = pending_gpu("locked_fallback_substitute_not_reread") else { return };
        let dir = make_prand_store("lock_fb_sub", 3, 16);
        let (k, wanted) = (2usize, [1usize, 2, 3, 4]);
        // 2 rows x 16, k = 2: candidates 10 (row 0) and 11 (row 1) at rank 3; expert 4 has a miss
        // logit far above the bound, so it is the one entry that is not substituted.
        let mut t16: Vec<usize> = vec![1, 2, 10]; t16.extend((0..13).map(|i| 100 + i));
        t16.extend([3, 4, 11]); t16.extend((0..13).map(|i| 100 + i));
        let mut raw: Vec<f32> = (0..32).map(|i| 5.0 - 0.02 * (i % 16) as f32).collect();
        raw[17] = 9.0;
        let warm = |pool: &mut HostSoaPool| {
            pool.begin_batch();
            pool.get_or_fetch_all(0, 10).unwrap();
            pool.get_or_fetch_all(0, 11).unwrap();
            pool.set_topk_context(&wanted, &[0.5f32; 4], &t16, &raw, 2);
        };
        // A: the locked fallback (per-entry row substitute, then get_or_fetch_all on that id).
        let mut a = HostSoaPool::new(dir.clone(), 3, 16, 0.17);
        warm(&mut a);
        let (slot10, slot11) = (a.key_to_slot[&(0, 10)], a.key_to_slot[&(0, 11)]);
        let bytes10 = slot_bytes(&a, 0, 10);
        let misses0 = a.misses;
        let resolved_a: Vec<usize> = wanted.iter().enumerate().map(|(i, &e)| {
            let eff = a.try_smoe_substitute_row(0, e, Some(i / k), 0.35).unwrap_or(e);
            a.get_or_fetch_all(0, eff).unwrap();
            eff
        }).collect();
        assert_eq!(resolved_a, vec![10, 10, 11, 4]);
        assert_eq!(a.misses - misses0, 1, "only the non-substituted entry is a miss");
        assert_eq!((a.key_to_slot[&(0, 10)], a.key_to_slot[&(0, 11)]), (slot10, slot11), "substitutes not re-read");
        assert_eq!(slot_bytes(&a, 0, 10), bytes10);
        // B: claim_layer with row_k on a fresh pool with the same pre-warm set.
        let mut b = HostSoaPool::new(dir.clone(), 3, 16, 0.17);
        warm(&mut b);
        let c = b.claim_layer(0, &wanted, Some(0.35), Some(k)).unwrap();
        assert_eq!(c.resolved, resolved_a);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn non_tiered_pool_identical() {
        // golden = what `HostSoaPool::new` produced at base 42aa65dfd for (2 layers, 8 experts, 0.5):
        // capacity floor(16*0.5)=8, reserve min(env default 0, 8/10)=0, no prefetch reserve,
        // all slots lazily `None`, nothing on the free list, no tier state.
        let dir = make_prand_store("tier_legacy", 2, 8);
        let pool = HostSoaPool::new(dir.clone(), 2, 8, 0.5);
        let golden = "capacity=8 reserve=0 prefetch_reserve=0 slots=8 slots_some=0 max_block_len=4096 \
                      free_list=0 prefetch_free_list=0 key_to_slot=0 tick=0 batch_tick=0 hits=0 misses=0 \
                      total_fetches=0 open_files=2 tiered=false smoe_subs=0 per_layer_capacity=4";
        let got = format!(
            "capacity={} reserve={} prefetch_reserve={} slots={} slots_some={} max_block_len={} free_list={} \
             prefetch_free_list={} key_to_slot={} tick={} batch_tick={} hits={} misses={} total_fetches={} \
             open_files={} tiered={} smoe_subs={} per_layer_capacity={}",
            pool.capacity, pool.reserve, pool.prefetch_reserve_capacity, pool.slots.len(),
            pool.slots.iter().filter(|s| s.is_some()).count(), pool.max_block_len,
            pool.free_list.lock().unwrap().len(), pool.prefetch_free_list.lock().unwrap().len(),
            pool.key_to_slot.len(), pool.tick, pool.batch_tick, pool.hits, pool.misses, pool.total_fetches,
            pool.open_files.len(), pool.tiers.is_some(), pool.smoe_subs.load(Ordering::Relaxed),
            pool.capacity(0),
        );
        assert_eq!(got, golden);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- WP5: prefill from tiers (pins, image bytes, never-evict, iGPU unchanged) ----

    /// Layer image via the production assembly: real D2H on the GPU leg, memcpy on the mock leg
    /// (mock "VRAM" is host memory).
    fn assemble(gpu: bool, dir: &std::path::Path, layer: usize, n_experts: usize,
                src: &[ExpertSource]) -> crate::model::expert_prefill_pool::TierAssembly {
        use crate::model::expert_prefill_pool::{assemble_layer_from_tiers, assemble_layer_from_tiers_gpu, TierImageIo};
        if gpu {
            return assemble_layer_from_tiers_gpu(dir, layer, n_experts, src, TS).unwrap();
        }
        let mut bounce = vec![0u8; 4 * TS];
        let mut d2h = |h: *mut u8, d: *const u8, n: usize| -> anyhow::Result<()> {
            unsafe { std::ptr::copy_nonoverlapping(d, h, n) };
            Ok(())
        };
        let mut wait = || -> anyhow::Result<()> { Ok(()) };
        let mut io = TierImageIo { d2h: &mut d2h, wait: &mut wait, bounce: bounce.as_mut_ptr(), bounce_stride: TS, bounce_slots: 4 };
        assemble_layer_from_tiers(dir, layer, n_experts, src, TS, &mut io).unwrap()
    }

    fn run_prefill_from_tiers(gpu: bool, name: &str) {
        let (n_layers, n_experts) = (2usize, 12usize);
        let dir = make_prand_store(name, n_layers, n_experts);
        let env = Env::new(gpu, 4);
        let mut pool = env.pool(&dir, n_layers, n_experts, &budget(4, 6));
        // layer 0 experts 0..8, one batch each: VRAM keeps 4..8, host holds the demoted 0..4
        for e in 0..8 { fetch_check(&env, &mut pool, &dir, (0, e)); }
        assert_eq!(pool.tiers.as_ref().unwrap().host.used(), 4);
        let src = pool.snapshot_layer_sources(0, 0).unwrap();
        for e in 0..n_experts {
            match (e, &src[e]) {
                (0..=3, ExpertSource::Host(_)) | (4..=7, ExpertSource::Vram(_)) | (8..=11, ExpertSource::Ssd) => {}
                (e, s) => panic!("expert {e}: unexpected source {s:?}"),
            }
        }
        let asm = assemble(gpu, &dir, 0, n_experts, &src);
        assert_eq!((asm.n_vram, asm.n_host, asm.n_ssd), (4, 4, 4));
        let (g, u, d) = expert_ssd_store::read_layer_all_kinds_from_combined(&dir, 0, false).unwrap();
        assert!(asm.soa.gate == g && asm.soa.up == u && asm.soa.down == d, "image != SSD-only image");

        // all 4 VRAM slots are pinned: a miss that needs a VRAM victim must fail, not evict one
        pool.begin_batch();
        assert!(pool.get_or_fetch_all(1, 0).is_err(), "pinned VRAM slots were evicted");
        for e in 4..8 { assert!(pool.contains(0, e), "pinned VRAM key (0,{e}) lost"); }
        // unpin + insert-if-free: host tier has max 6 slots, 4 used -> exactly 2 inserted, nothing evicted
        pool.begin_batch(); // recycle the staging slot the failed fetch released
        let inserted = pool.release_prefill_pins(0, 0, &asm.ssd_read);
        assert_eq!(inserted, 2);
        let host = &pool.tiers.as_ref().unwrap().host;
        assert_eq!(host.used(), 6);
        for e in 0..4 { assert!(host.lookup((0, e)).is_some(), "host key (0,{e}) evicted by prefill insert"); }
        assert_eq!(host.lookup((0, 8)).is_some() as usize + host.lookup((0, 9)).is_some() as usize, 2);
        // pins are gone: the same miss now succeeds
        pool.begin_batch();
        pool.get_or_fetch_all(1, 0).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tiered_prefill_from_tiers_bytes_equal_mock() {
        run_prefill_from_tiers(false, "tier_pf_mock");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tiered_prefill_from_tiers_bytes_equal() {
        let Some(_g) = gpu_enabled("tiered_prefill_from_tiers_bytes_equal") else { return };
        run_prefill_from_tiers(true, "tier_pf_gpu");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn igpu_prefill_source_unchanged() {
        // Non-tiered (iGPU / legacy) pool: no tier state, the prefill tier API is inert, and the
        // prefill input stays the PrefillPrefetchPool SSD image (what `prepare` consumes today).
        let dir = make_prand_store("tier_igpu_pf", 2, 8);
        let mut pool = HostSoaPool::new(dir.clone(), 2, 8, 0.5);
        assert!(pool.tiers.is_none());
        assert!(pool.snapshot_layer_sources(0, 0).is_err());
        assert_eq!(pool.release_prefill_pins(0, 0, &[]), 0);
        let pf = crate::model::expert_prefill_pool::PrefillPrefetchPool::new(dir.clone(), 2);
        pf.request(0);
        let img = pf.take(0).unwrap();
        let (g, u, d) = expert_ssd_store::read_layer_all_kinds_from_combined(&dir, 0, false).unwrap();
        assert!(img.gate == g && img.up == u && img.down == d);
        // the legacy pool is untouched by any of the above
        assert_eq!(pool.key_to_slot.len(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- WP-P: device gather (plan 10-10 §3.3). GPU tests FAIL (never skip) without a device (RT-26). ----

    fn gpu_required(test: &str) -> laiath_kernels::gpu::GpuDevice {
        match laiath_kernels::gpu::GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN={test}");
                g
            }
            Err(e) => panic!("{test}: GPU init failed (device gather tests never skip): {e:?}"),
        }
    }

    const G_INTER: usize = 256;
    const G_HIDDEN: usize = 256;
    const G_DT: (u32, u32, u32) = (12, 13, 14); // gate Q4_K, up Q5_K, down Q6_K

    fn aos_len(dt: u32, nrows: usize, ncols: usize) -> usize {
        match dt {
            12 => nrows * ncols / 256 * 144,
            13 => nrows * ncols / 256 * 176,
            14 => nrows * ncols / 256 * 210,
            8 => nrows * ncols / 32 * 34,
            _ => panic!("dtype {dt}"),
        }
    }

    /// Combined store with production-shaped (Q4_K/Q5_K/Q6_K) per-expert records.
    fn make_gather_store(name: &str, n_layers: usize, n_experts: usize) -> std::path::PathBuf {
        let dir = test_dir(name);
        for layer in 0..n_layers {
            for (k, (kind, dt, nr, nc)) in [
                (expert_ssd_store::ExpertKind::Gate, G_DT.0, G_INTER, G_HIDDEN),
                (expert_ssd_store::ExpertKind::Up, G_DT.1, G_INTER, G_HIDDEN),
                (expert_ssd_store::ExpertKind::Down, G_DT.2, G_HIDDEN, G_INTER),
            ].into_iter().enumerate() {
                let experts: Vec<Vec<u8>> = (0..n_experts)
                    .map(|e| prand(((layer * 100_003 + e) * 3 + k + 1) as u64, aos_len(dt, nr, nc))).collect();
                write_expert_record_file_for_test(&dir, layer, kind, dt, &experts).unwrap();
            }
            expert_ssd_store::convert_layer_to_combined(&dir, layer).unwrap();
        }
        dir
    }

    /// Real tiered pool (device slab + pinned host tier) over `dir`; returns the slot bytes S.
    fn gather_pool(dir: &std::path::Path, n_layers: usize, n_experts: usize, n1: usize, n2: usize)
        -> (HostSoaPool, usize)
    {
        let s = expert_ssd_store::open_combined(dir, 0).unwrap().1.padded_block_len as usize;
        let slab = laiath_kernels::gpu::raw_malloc_device_only(n1 * s);
        assert!(!slab.is_null(), "raw_malloc_device_only failed");
        let b = TierBudget { vram_slots: n1, host_slots_max: n2, host_budget_bytes: n2 * s,
                             host_shrunk: false, coverage_full: false, kv_budget: 0 };
        let pool = HostSoaPool::new_tiered(
            dir.to_path_buf(), n_layers, n_experts, &b, slab,
            Box::new(SyclTierIo::new()), Box::new(PinnedHostAlloc::new()),
        ).unwrap();
        (pool, s)
    }

    fn gather_pipeline(gpu: &laiath_kernels::gpu::GpuDevice, n_experts: usize)
        -> super::super::prefill_soa_arena::PrefillSoaPipeline
    {
        use super::super::prefill_soa_arena::{exact_layer_capacity_bytes, PrefillSoaPipeline};
        let cap = exact_layer_capacity_bytes(G_DT.0, G_DT.1, G_DT.2, n_experts, G_INTER, G_HIDDEN).unwrap();
        PrefillSoaPipeline::new_with_ssd_slack(gpu, cap, n_experts * 4160 + 4096).unwrap()
    }

    /// Expected plane-major layer image straight from the SSD store (independent of the tiers).
    fn legacy_image(dir: &std::path::Path, layer: usize, n_experts: usize) -> Vec<u8> {
        use super::super::prefill_soa_arena::host_image_for_test;
        let (g, u, d) = expert_ssd_store::read_layer_all_kinds_from_combined(dir, layer, false).unwrap();
        host_image_for_test(G_DT, n_experts, G_INTER, G_HIDDEN, &g, &u, &d)
    }

    fn arena_bytes(rep: &super::super::prefill_soa_arena::GatherReport) -> Vec<u8> {
        let mut v = vec![0u8; rep.total_bytes];
        assert_eq!(laiath_kernels::gpu::raw_memcpy_d2h(v.as_mut_ptr(), rep.arena_base as *const u8, rep.total_bytes), 0);
        v
    }

    /// Fill layer 0 so VRAM holds experts `n_experts-6-?..`: (n_experts=16, n1=6, n2=8): after
    /// fetching 0..10 VRAM = 4..10, host = 0..4, SSD = 10..16 (10 non-VRAM).
    fn warm_layer0(pool: &mut HostSoaPool, n_fetch: usize) {
        for e in 0..n_fetch {
            pool.begin_batch();
            pool.get_or_fetch_all(0, e).unwrap();
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn expert_gather_device_bytes_equal() {
        let _g = gpu_required("expert_gather_device_bytes_equal");
        let n = 16usize;
        let dir = make_gather_store("gather_bytes", 1, n);
        let (mut pool, s) = gather_pool(&dir, 1, n, 6, 8);
        warm_layer0(&mut pool, 10);
        let mut moe = super::super::prefill_soa_arena::test_moe(G_DT);
        let mut p = gather_pipeline(&_g, n);
        let want = legacy_image(&dir, 0, n);
        // 128: all host staged; 4: STG < non-VRAM (10) -> overflow zero-copy; 2; 0: pure zero-copy
        for (it, stg) in [128usize, 4, 2, 0].into_iter().enumerate() {
            p.set_staging_slots_for_test(Some(stg));
            let ring = p.peek_ring();
            let src = pool.snapshot_layer_sources(0, ring).unwrap();
            let rep = p.prepare_from_tiers(0, &mut moe, n, G_INTER, G_HIDDEN, &dir, &src, s).unwrap();
            // sources shift between iterations (release_prefill_pins inserts SSD reads into free
            // host slots): derive the expectation from this snapshot.
            let n_ssd = src.iter().filter(|x| matches!(x, ExpertSource::Ssd)).count();
            let n_vram = src.iter().filter(|x| matches!(x, ExpertSource::Vram(_))).count();
            let nonv = n - n_vram;
            if it == 0 {
                assert_eq!((n_vram, nonv, n_ssd), (6, 10, 6), "first snapshot shape");
            }
            assert_eq!((rep.vram, rep.ssd), (n_vram, n_ssd), "stg={stg}");
            assert_eq!(rep.staged, stg.min(nonv), "stg={stg}");
            assert_eq!(rep.zerocopy, nonv - stg.min(nonv), "stg={stg}");
            assert_eq!(rep.gather_bytes, (n as u64) * rep.planes_bytes);
            assert_eq!(rep.h2d_bytes, rep.staged as u64 * rep.planes_bytes, "no full-layer H2D");
            let hold = p.take_ring(ring).expect("ring hold");
            let got = arena_bytes(&rep);
            assert_eq!(got.len(), want.len());
            assert!(got == want, "stg={stg}: device arena != legacy host image");
            pool.release_prefill_pins(hold.layer, ring, &hold.ssd_read());
            let t = pool.tiers.as_ref().unwrap();
            assert!(t.prefill_pins.is_empty() && t.host.pins_empty(), "pins left after release");
        }
        drop(p);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn expert_gather_staging_reuse_waits_event() {
        let _g = gpu_required("expert_gather_staging_reuse_waits_event");
        let n = 16usize;
        let dir = make_gather_store("gather_reuse", 2, n);
        let (mut pool, s) = gather_pool(&dir, 2, n, 6, 8);
        warm_layer0(&mut pool, 10);
        let mut moe = super::super::prefill_soa_arena::test_moe(G_DT);
        let mut p = gather_pipeline(&_g, n);
        p.set_staging_slots_for_test(Some(128));
        let live0 = laiath_kernels::gpu::kernel_events_live();
        let r0 = p.peek_ring();
        let src0 = pool.snapshot_layer_sources(0, r0).unwrap();
        let rep0 = p.prepare_from_tiers(0, &mut moe, n, G_INTER, G_HIDDEN, &dir, &src0, s).unwrap();
        assert_eq!(laiath_kernels::gpu::kernel_events_live(), live0 + 1, "gather event live on ring 0");
        // layer 1 on the OTHER ring: ring 0's event untouched (no full fence)
        let r1 = p.peek_ring();
        assert_ne!(r0, r1);
        let src1 = pool.snapshot_layer_sources(1, r1).unwrap();
        let rep1 = p.prepare_from_tiers(1, &mut moe, n, G_INTER, G_HIDDEN, &dir, &src1, s).unwrap();
        assert_eq!(laiath_kernels::gpu::kernel_events_live(), live0 + 2);
        // ring 0 is next again but still owned: reuse without take_ring is refused (the ring
        // event must be waited first) and does not advance the ring
        assert_eq!(p.peek_ring(), r0);
        let refused = p.prepare_from_tiers(1, &mut moe, n, G_INTER, G_HIDDEN, &dir, &src1, s);
        assert!(refused.is_err(), "ring reuse before take_ring must be refused");
        assert_eq!(p.peek_ring(), r0, "refused prepare must not advance the ring");
        let h0 = p.take_ring(r0).expect("ring 0 hold");
        assert_eq!(laiath_kernels::gpu::kernel_events_live(), live0 + 1, "take_ring waits+releases exactly ring 0's event");
        pool.release_prefill_pins(h0.layer, r0, &h0.ssd_read());
        assert!(arena_bytes(&rep0) == legacy_image(&dir, 0, n), "layer 0 image");
        // ring 0 reused for layer 1 content again: staging overwritten after the wait, bytes still exact
        let src2 = pool.snapshot_layer_sources(1, r0).unwrap();
        let rep2 = p.prepare_from_tiers(1, &mut moe, n, G_INTER, G_HIDDEN, &dir, &src2, s).unwrap();
        let h1 = p.take_ring(r1).expect("ring 1 hold");
        pool.release_prefill_pins(h1.layer, r1, &h1.ssd_read());
        assert!(arena_bytes(&rep1) == legacy_image(&dir, 1, n), "layer 1 image (ring 1)");
        let h2 = p.take_ring(r0).expect("ring 0 hold (second use)");
        pool.release_prefill_pins(h2.layer, r0, &h2.ssd_read());
        assert!(arena_bytes(&rep2) == legacy_image(&dir, 1, n), "layer 1 image (ring 0 reused)");
        assert_eq!(laiath_kernels::gpu::kernel_events_live(), live0, "no event leaked");
        drop(p);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn expert_gather_error_releases_pins() {
        // RT-05: ring 0 holds layer 0's pins; ring 1's gather submit fails (injected rc != 0).
        // The Err path (as weights.rs does it) takes ring 1 and releases ITS pins only; then the
        // pipeline is dropped mid-prefill (take_all_rings) and everything is released.
        let _g = gpu_required("expert_gather_error_releases_pins");
        let n = 16usize;
        let dir = make_gather_store("gather_err", 2, n);
        let (mut pool, s) = gather_pool(&dir, 2, n, 6, 8);
        warm_layer0(&mut pool, 10);
        let used_before = pool.tiers.as_ref().unwrap().host.used();
        let mut moe = super::super::prefill_soa_arena::test_moe(G_DT);
        let mut p = gather_pipeline(&_g, n);
        p.set_staging_slots_for_test(Some(4));
        let live0 = laiath_kernels::gpu::kernel_events_live();
        let r0 = p.peek_ring();
        let src0 = pool.snapshot_layer_sources(0, r0).unwrap();
        p.prepare_from_tiers(0, &mut moe, n, G_INTER, G_HIDDEN, &dir, &src0, s).unwrap();
        {
            let t = pool.tiers.as_ref().unwrap();
            assert!(!t.prefill_pins.ring_is_empty(r0) && !t.host.ring_pins_empty(r0));
        }
        let r1 = p.peek_ring();
        p.inject_gather_error(Some(r1));
        let src1 = pool.snapshot_layer_sources(1, r1).unwrap();
        // FIX-A: the error is injected AFTER staged H2D copies were submitted (STG 4 and layer 1
        // has non-VRAM sources) -> the Err exit must drain the copy queue before returning.
        let nonv1 = src1.iter().filter(|x| !matches!(x, ExpertSource::Vram(_))).count();
        assert!(nonv1 >= 1, "layer 1 must stage at least one expert before the injected error");
        let drains0 = p.err_copy_drains_for_test();
        let err = p.prepare_from_tiers(1, &mut moe, n, G_INTER, G_HIDDEN, &dir, &src1, s);
        assert!(err.is_err(), "injected gather rc != 0 must propagate");
        assert_eq!(p.err_copy_drains_for_test(), drains0 + 1, "Err after a staged H2D must wait the copy queue");
        // weights.rs error exit
        let hold = p.take_ring(r1);
        assert!(hold.is_some(), "ring 1 owes its SSD reads / pins after the failed gather");
        let ssd = hold.as_ref().map(|h| h.ssd_read()).unwrap_or_default();
        pool.release_prefill_pins(1, r1, &ssd);
        {
            let t = pool.tiers.as_ref().unwrap();
            assert!(t.prefill_pins.ring_is_empty(r1) && t.host.ring_pins_empty(r1), "ring 1 pins released");
            assert!(!t.prefill_pins.ring_is_empty(r0) && !t.host.ring_pins_empty(r0), "ring 0 pins must survive");
        }
        // drop the pipeline mid-prefill: both rings released, no event leaked, no pins left
        let holds = p.take_all_rings();
        assert_eq!(holds.len(), 1);
        for (ring, h) in &holds {
            pool.release_prefill_pins(h.layer, *ring, &h.ssd_read());
        }
        drop(p);
        let t = pool.tiers.as_ref().unwrap();
        assert!(t.prefill_pins.is_empty() && t.host.pins_empty(), "all pins released");
        assert_eq!(laiath_kernels::gpu::kernel_events_live(), live0, "no gather event leaked");
        // accounting conserved: host tier never evicted, only free slots filled by SSD reads
        assert!(t.host.used() >= used_before);
        // a VRAM slot of layer 0 is evictable again (a fetch needing a victim succeeds)
        pool.begin_batch();
        pool.get_or_fetch_all(1, 0).expect("pinned VRAM slots must be evictable after release");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn expert_gather_stage_ahead() {
        // Task 10-10 Step 0: the staged H2D of layer i is submitted one layer before its gather
        // (`stage_from_tiers`), the gather launched later (`gather_staged`). A staged ring that
        // is never gathered must still hand its pins back only after its copies retired, and a
        // gather for the wrong layer is refused without losing the staged state.
        let _g = gpu_required("expert_gather_stage_ahead");
        let n = 16usize;
        let dir = make_gather_store("gather_stage_ahead", 2, n);
        let (mut pool, s) = gather_pool(&dir, 2, n, 6, 8);
        warm_layer0(&mut pool, 10);
        let moe0 = super::super::prefill_soa_arena::test_moe(G_DT);
        let mut moe = super::super::prefill_soa_arena::test_moe(G_DT);
        let mut p = gather_pipeline(&_g, n);
        p.set_staging_slots_for_test(Some(4));
        let live0 = laiath_kernels::gpu::kernel_events_live();
        // (a) staged, never gathered: take_ring returns the pins (after waiting the copies)
        let r0 = p.peek_ring();
        let src = pool.snapshot_layer_sources(0, r0).unwrap();
        p.stage_from_tiers(0, &moe0, n, G_INTER, G_HIDDEN, &dir, &src, s).unwrap();
        assert_eq!(p.staged_layer(), Some(0));
        assert_eq!(p.peek_ring(), r0, "staging does not advance the ring");
        assert!(p.gather_staged(1, &mut moe, n, G_INTER, G_HIDDEN, &dir).is_err(), "gather of another layer refused");
        assert_eq!(p.staged_layer(), Some(0), "refused gather keeps the staged state");
        let hold = p.take_ring(r0).expect("staged ring owes its pins");
        assert_eq!(p.staged_layer(), None, "take_ring clears the staged state");
        pool.release_prefill_pins(hold.layer, r0, &hold.ssd_read());
        {
            let t = pool.tiers.as_ref().unwrap();
            assert!(t.prefill_pins.is_empty() && t.host.pins_empty(), "pins released");
        }
        // (b) stage layer 0, stage nothing else, gather it later: bytes exact
        let src = pool.snapshot_layer_sources(0, r0).unwrap();
        p.stage_from_tiers(0, &moe0, n, G_INTER, G_HIDDEN, &dir, &src, s).unwrap();
        let rep = p.gather_staged(0, &mut moe, n, G_INTER, G_HIDDEN, &dir).unwrap();
        assert_eq!(rep.ring, r0);
        assert_ne!(p.peek_ring(), r0, "gather advances the ring");
        // (c) stage layer 1 on the other ring while layer 0's gather is live, then gather it
        let r1 = p.peek_ring();
        let src1 = pool.snapshot_layer_sources(1, r1).unwrap();
        p.stage_from_tiers(1, &moe0, n, G_INTER, G_HIDDEN, &dir, &src1, s).unwrap();
        let rep1 = p.gather_staged(1, &mut moe, n, G_INTER, G_HIDDEN, &dir).unwrap();
        for (ring, h) in p.take_all_rings() {
            pool.release_prefill_pins(h.layer, ring, &h.ssd_read());
        }
        assert!(arena_bytes(&rep) == legacy_image(&dir, 0, n), "layer 0 image (staged ahead)");
        assert!(arena_bytes(&rep1) == legacy_image(&dir, 1, n), "layer 1 image (staged ahead)");
        assert_eq!(laiath_kernels::gpu::kernel_events_live(), live0, "no gather event leaked");
        let t = pool.tiers.as_ref().unwrap();
        assert!(t.prefill_pins.is_empty() && t.host.pins_empty(), "all pins released");
        drop(p);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ------------------------------------------------------------------
    // Device-resident expert table tests (task 10-10-dgpu-smoe-perf, WP-Db). Real device only:
    // `gpu_required` panics without one (RT-26). Stores use all-dtype-12 records (gate/up 2 blocks).
    // ------------------------------------------------------------------

    /// Store with per-kind dtypes (gate/up `gt`, down `dt`), 2 blocks per record, distinct bytes.
    fn make_dt_store(name: &str, n_layers: usize, n_experts: usize, gt: u32, dt: u32) -> std::path::PathBuf {
        let blk = |d: u32| match d { 12 => 144, 13 => 176, 14 => 210, 8 => 34, _ => panic!("dtype {d}") };
        let dir = test_dir(name);
        for layer in 0..n_layers {
            for (k, (kind, d)) in [
                (expert_ssd_store::ExpertKind::Gate, gt),
                (expert_ssd_store::ExpertKind::Up, gt),
                (expert_ssd_store::ExpertKind::Down, dt),
            ].into_iter().enumerate() {
                let experts: Vec<Vec<u8>> = (0..n_experts)
                    .map(|e| prand(((layer * 100_003 + e) * 3 + k + 1) as u64, 2 * blk(d))).collect();
                write_expert_record_file_for_test(&dir, layer, kind, d, &experts).unwrap();
            }
            expert_ssd_store::convert_layer_to_combined(&dir, layer).unwrap();
        }
        dir
    }

    fn table_opts(host_slots: usize) -> TableInitOpts {
        TableInitOpts {
            env_enabled: true, weights_dtype_ok: true, mtp_moe: "resident", host_budget_ok: true,
            coverage_full: true, host_slots, maint_every: 4,
        }
    }

    /// Tiered pool over `dir` with `n1` VRAM slots and `spare` extra host slots; table NOT yet initialised.
    fn table_pool(dir: &std::path::Path, n_layers: usize, n_experts: usize, n1: usize, spare: usize)
        -> (HostSoaPool, usize, usize)
    {
        let s = expert_ssd_store::open_combined(dir, 0).unwrap().1.padded_block_len as usize;
        let slab = laiath_kernels::gpu::raw_malloc_device_only(n1 * s);
        assert!(!slab.is_null(), "raw_malloc_device_only failed");
        let n2 = n_layers * n_experts - n1 + spare;
        let b = TierBudget { vram_slots: n1, host_slots_max: n2, host_budget_bytes: n2 * s,
                             host_shrunk: false, coverage_full: true, kv_budget: 0 };
        let pool = HostSoaPool::new_tiered(
            dir.to_path_buf(), n_layers, n_experts, &b, slab,
            Box::new(SyclTierIo::new()), Box::new(PinnedHostAlloc::new()),
        ).unwrap();
        (pool, s, n2)
    }

    fn read_ptr(p: *const u8, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        assert_eq!(laiath_kernels::gpu::raw_copy_queue_wait_tiers(), 0);
        assert_eq!(laiath_kernels::gpu::raw_memcpy_d2h(v.as_mut_ptr(), p, n), 0);
        v
    }

    fn dev_i32(v: &[i32]) -> *mut u8 {
        let p = laiath_kernels::gpu::raw_malloc_device_only(v.len() * 4);
        assert!(!p.is_null());
        assert_eq!(laiath_kernels::gpu::raw_memcpy_h2d(p, v.as_ptr() as *const u8, v.len() * 4), 0);
        p
    }

    /// Device bytes at the current table mapping of `key` == the SSD record.
    fn assert_key_bytes(pool: &HostSoaPool, dir: &std::path::Path, key: usize, ne: usize) {
        let dt = pool.table.as_ref().unwrap();
        let want = expected_block(dir, key / ne, key % ne);
        let p = dt.source_ptr(key) as *const u8;
        assert_eq!(read_ptr(p, want.len()), want, "key {key}: bytes at {:?} != SSD record", dt.maint.source_of(key));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_fill_covers_all_experts() {
        let _g = gpu_required("table_fill_covers_all_experts");
        // production shape: 40 layers x 256 experts, 6144 VRAM slots, host = remainder + 32 spare
        let (nl, ne, n1) = (40usize, 256usize, 6144usize);
        let dir = make_dt_store("tbl_fill", nl, ne, 12, 12);
        let (mut pool, _s, n2) = table_pool(&dir, nl, ne, n1, 32);
        assert_eq!(pool.init_table(&table_opts(n2)), TableMode::On);
        let tab = pool.table_read_back();
        assert_eq!(tab.len(), 10240);
        assert!(tab.iter().all(|&p| p != 0), "every table entry must be non-null");
        let mut uniq: Vec<u64> = tab.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), 10240, "entries must be distinct slots");
        // table entry == the host state machine's mapping, for every key
        let dt = pool.table.as_ref().unwrap();
        for k in (0..10240).step_by(7) {
            assert_eq!(tab[k], dt.source_ptr(k) as u64, "key {k}");
        }
        // bytes of 8 pseudo-random keys == the SSD record (both VRAM- and host-resident ones)
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..8 {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            assert_key_bytes(&pool, &dir, (x % 10240) as usize, ne);
        }
        // deterministic coverage of both tiers regardless of the draw
        assert_key_bytes(&pool, &dir, 0, ne); // layer 0 expert 0: VRAM
        assert_key_bytes(&pool, &dir, 255, ne); // layer 0 expert 255: host
        assert!(pool.table.as_ref().unwrap().accounting_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// DA-9 / plan §10.1: the stats lines read no device state; only `table_prefetch_request_end` (driver thread)
    /// drains and folds `pf`. Named `expert_prefetch_*` so V10's `--lib expert_prefetch` filter selects it.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn expert_prefetch_fold_request_end_only() {
        use super::super::expert_prefetch::{PrefetchOverlay, PREFETCH_P};
        let _g = gpu_required("expert_prefetch_fold_request_end_only");
        let (nl, ne, n1) = (3usize, 16usize, 16usize);
        let dir = make_dt_store("pf_fold_end", nl, ne, 12, 12);
        let (mut pool, s, n2) = table_pool(&dir, nl, ne, n1, 4);
        assert_eq!(pool.init_table(&table_opts(n2)), TableMode::On);
        {
            let dt = pool.table.as_mut().unwrap();
            dt.overlay = Some(PrefetchOverlay::try_new(PREFETCH_P, s).expect("overlay"));
            dt.verify = true;
        }
        // predictions: experts 0..8 of one token (layers 1 and 2 are host-resident: nothing is VRAM-dropped)
        let pidx = dev_i32(&(0..8).collect::<Vec<i32>>());
        let pwgt = laiath_kernels::gpu::raw_malloc_device_only(8 * 4);
        assert!(!pwgt.is_null());
        assert_eq!(laiath_kernels::gpu::raw_memcpy_h2d(pwgt, [1.0f32; 8].as_ptr() as *const u8, 8 * 4), 0);
        let stage = |pool: &mut HostSoaPool, target: usize| {
            let dt = pool.table.as_mut().unwrap();
            let ov = dt.overlay.as_mut().unwrap();
            assert!(ov.stage(
                dt.table.wrapping_add(target * ne) as *const u64, pidx as *const i32, pwgt as *const f32, 1, 8, target, ne,
                dt.vram_lo, dt.vram_hi, 0.0,
            ));
        };
        stage(&mut pool, 2);
        PrefetchOverlay::drain();
        for _ in 0..2 {
            pool.table.as_mut().unwrap().overlay.as_mut().unwrap().new_forward(); // READY slots of g stay, at g-2
        }
        stage(&mut pool, 1);
        PrefetchOverlay::drain();

        let pf = pool.table.as_ref().unwrap().overlay.as_ref().unwrap().read_state().expect("readback").pf;
        assert!(pf[0] > 0, "no stage issued: {pf:?}");
        // before the fold: the stats lines are host-only and show the pre-fold totals
        let pre = pool.table_stats_lines();
        assert!(pre[0].contains("pf_issued=0 "), "{}", pre[0]);
        assert!(pre.iter().any(|l| l.contains("prefetch verify checked=0 mismatch=0")), "{pre:?}");
        pool.table_prefetch_request_end();
        let post = pool.table_stats_lines();
        assert!(post[0].contains(&format!("pf_issued={} ", pf[0])), "{} want issued {}", post[0], pf[0]);
        assert_eq!(pool.table.as_ref().unwrap().overlay.as_ref().unwrap().totals()[0], pf[0] as u64);
        let v = pool.table.as_ref().unwrap().pf_slot_verify;
        assert!(v[0] > 0 && v[1] == 0, "slot verify checked/mismatch = {v:?}");
        assert_eq!(pool.table_stats_lines(), post);
        assert_eq!(pool.table_stats_lines(), post);
        drop(pool);
        for (p, b) in [(pidx, 8 * 4), (pwgt, 8 * 4)] {
            laiath_kernels::gpu::raw_free_tracked(p, b);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The legacy pointer arithmetic (moe_qwen.rs ssd_multi pool-fetch loop), kept here verbatim as the oracle.
    fn legacy_planes(base: u64, gl: usize, ul: usize, dl: usize, down_dtype: u32) -> Vec<u64> {
        let mut v = Vec::new();
        let nb = gl / 144; let (d, dm, sc) = (nb * 2, nb * 2, nb * 12);
        v.extend([base, base + d as u64, base + (d + dm) as u64, base + (d + dm + sc) as u64]);
        let ub = base + gl as u64;
        let nb = ul / 144; let (d, dm, sc) = (nb * 2, nb * 2, nb * 12);
        v.extend([ub, ub + d as u64, ub + (d + dm) as u64, ub + (d + dm + sc) as u64]);
        let db = base + (gl + ul) as u64;
        match down_dtype {
            12 => { let nb = dl / 144; let (a, b, c) = (nb * 2, nb * 2, nb * 12);
                    v.extend([db, db + a as u64, db + (a + b) as u64, db + (a + b + c) as u64]); }
            13 => { let nb = dl / 176; let (a, b, c, qh) = (nb * 2, nb * 2, nb * 12, nb * 32);
                    v.extend([db, db + a as u64, db + (a + b) as u64, db + (a + b + c) as u64, db + (a + b + c + qh) as u64]); }
            _ => panic!("dtype"),
        }
        v
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_decode_ptrs_match_host_path() {
        let _g = gpu_required("table_decode_ptrs_match_host_path");
        // down dtype 13 exercises the full 13 plane arrays; 3 layers so the layer row offset matters.
        let (nl, ne, n1) = (3usize, 16usize, 20usize);
        let dir = make_dt_store("tbl_ptrs", nl, ne, 12, 13);
        let (mut pool, _s, n2) = table_pool(&dir, nl, ne, n1, 4);
        assert_eq!(pool.init_table(&table_opts(n2)), TableMode::On);
        let tab = pool.table_read_back();
        for layer in [0usize, 2] {
            let hdr = pool.open_files.get(&layer).unwrap().1;
            let (gl, ul, dl) = (hdr.gate_record_len as usize, hdr.up_record_len as usize, hdr.down_record_len as usize);
            let keys: Vec<i32> = vec![3, 7, 12, 3, 0, 15, 9, 9];
            let nt = keys.len();
            let tk = dev_i32(&keys);
            let r = pool.table_resolve(layer, tk as *const i32, nt, None).unwrap();
            assert_eq!(r.down_dtype, 13);
            assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() }, 0);
            for (i, &e) in keys.iter().enumerate() {
                let base = tab[layer * ne + e as usize];
                let want = legacy_planes(base, gl, ul, dl, 13);
                assert_eq!(want.len(), 13);
                for (p, w) in want.iter().enumerate() {
                    let got = read_ptr(unsafe { r.planes[p].add(i) } as *const u8, 8);
                    assert_eq!(u64::from_le_bytes(got.try_into().unwrap()), *w, "layer {layer} slot {i} plane {p}");
                }
            }
            laiath_kernels::gpu::raw_free_tracked(tk, nt * 4);
        }
        // hits: layer 0 expert 3 / 9 were counted (2 calls x 2 and 2)
        {
            let dt = pool.table.as_ref().unwrap();
            let mut h = vec![0u32; nl * ne];
            assert_eq!(laiath_kernels::gpu::raw_memcpy_d2h(h.as_mut_ptr() as *mut u8, dt.hits as *const u8, h.len() * 4), 0);
            assert_eq!(h[3], 2, "layer 0 expert 3 hit twice");
            assert_eq!(h[9], 2, "layer 0 expert 9 hit twice");
            assert_eq!(h[2 * ne + 3], 2, "layer 2 expert 3 hit twice");
            assert_eq!(h.iter().map(|&x| x as u64).sum::<u64>(), 16);
        }
        // grow-only ptrs: a larger call regrows (behind a drain), a smaller one keeps the buffer
        let big: Vec<i32> = (0..100).map(|i| (i % 16) as i32).collect();
        let tk = dev_i32(&big);
        let cap0 = pool.table.as_ref().unwrap().ptrs_cap;
        let r = pool.table_resolve(1, tk as *const i32, big.len(), None).unwrap();
        let cap1 = pool.table.as_ref().unwrap().ptrs_cap;
        assert!(cap1 >= 100 && cap1 > cap0, "regrow {cap0} -> {cap1}");
        assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() }, 0);
        let last = read_ptr(unsafe { r.planes[12].add(99) } as *const u8, 8);
        let hdr = pool.open_files.get(&1).unwrap().1;
        let want = legacy_planes(tab[ne + 99 % 16], hdr.gate_record_len as usize, hdr.up_record_len as usize,
                                 hdr.down_record_len as usize, 13)[12];
        assert_eq!(u64::from_le_bytes(last.try_into().unwrap()), want);
        let _ = pool.table_resolve(1, tk as *const i32, 4, None).unwrap();
        assert_eq!(pool.table.as_ref().unwrap().ptrs_cap, cap1, "grow-only: a smaller call must not shrink");
        // layer guard (RT-28): layer >= L is rejected without a submit
        assert!(pool.table_resolve(nl, tk as *const i32, 4, None).is_err());
        assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() }, 0);
        laiath_kernels::gpu::raw_free_tracked(tk, big.len() * 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 10-16 WP-S: the pool's smoe resolve (VRAM slab range, pinned host pointers, per-layer counters)
    /// == `expert_table::table_substitute_ref`, hits count the expert READ (`subst[i]` when substituted,
    /// else the requested one; plan 2.3a O2), subs <= host_demand.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_smoe_resolve_matches_ref() {
        let _g = gpu_required("table_smoe_resolve_matches_ref");
        let (nl, ne, n1, n_used) = (3usize, 16usize, 20usize, 2usize);
        let dir = make_dt_store("tbl_smoe", nl, ne, 12, 13);
        let (mut pool, _s, n2) = table_pool(&dir, nl, ne, n1, 4);
        assert_eq!(pool.init_table(&table_opts(n2)), TableMode::On);
        let tab = pool.table_read_back();
        let (lo, hi) = {
            let dt = pool.table.as_ref().unwrap();
            (dt.vram_lo, dt.vram_hi)
        };
        let n_vram_entries = tab.iter().filter(|&&v| v >= lo && v < hi).count();
        assert_eq!(n_vram_entries, n1, "table pointers inside the slab == VRAM slots");
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let (mut want_subs, mut want_hd) = (vec![0u32; nl], vec![0u32; nl]);
        let mut want_hits = vec![0u32; nl * ne];
        let mut fired = 0u32;
        for it in 0..24usize {
            let layer = it % nl;
            let n_tok = [1usize, 3, 4][it % 3];
            // quantised logits -> ties; spread so some alpha tests pass and some fail
            let q = [0.05f32, 0.2, 0.5][(it / 3) % 3];
            let logits: Vec<f32> = (0..n_tok * ne).map(|_| (next() % 40) as f32 * q * 0.25 - 2.0).collect();
            let topk: Vec<i32> = (0..n_tok * n_used)
                .map(|i| {
                    // bias toward host-resident experts (ids >= 7 in every layer) so substitution fires
                    let e = if i % 2 == 0 { 7 + (next() % 9) as i32 } else { (next() % 16) as i32 };
                    e
                })
                .collect();
            let row = &tab[layer * ne..(layer + 1) * ne];
            let r = crate::model::expert_table::table_substitute_ref(&logits, &topk, ne, n_used, row, lo, hi, 0.35, 0);
            want_subs[layer] += r.subs;
            want_hd[layer] += r.host_demand;
            fired += r.subs;
            for (i, &e) in topk.iter().enumerate() {
                want_hits[layer * ne + r.subst[i].unwrap_or(e as usize)] += 1;
            }
            let tk = dev_i32(&topk);
            let lg = laiath_kernels::gpu::raw_malloc_device_only(logits.len() * 4);
            assert!(!lg.is_null());
            assert_eq!(laiath_kernels::gpu::raw_memcpy_h2d(lg, logits.as_ptr() as *const u8, logits.len() * 4), 0);
            let res = pool
                .table_resolve(layer, tk as *const i32, topk.len(), Some((lg as *const f32, n_used, 0)))
                .unwrap();
            assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() }, 0);
            let hdr = pool.open_files.get(&layer).unwrap().1;
            let (gl, ul, dl) = (hdr.gate_record_len as usize, hdr.up_record_len as usize, hdr.down_record_len as usize);
            for (i, &e) in topk.iter().enumerate() {
                let src = r.subst[i].unwrap_or(e as usize);
                let want = legacy_planes(row[src], gl, ul, dl, 13);
                for p in [0usize, 5, 12] {
                    let got = read_ptr(unsafe { res.planes[p].add(i) } as *const u8, 8);
                    assert_eq!(
                        u64::from_le_bytes(got.try_into().unwrap()), want[p],
                        "it {it} layer {layer} entry {i} (req {e}, subst {:?}) plane {p}", r.subst[i]
                    );
                }
            }
            laiath_kernels::gpu::raw_free_tracked(tk, topk.len() * 4);
            laiath_kernels::gpu::raw_free_tracked(lg, logits.len() * 4);
        }
        assert!(fired > 0, "substitutions must fire in the random sweep");
        let dt = pool.table.as_ref().unwrap();
        let mut cnt = vec![0u32; nl * 2];
        assert_eq!(laiath_kernels::gpu::raw_memcpy_d2h(cnt.as_mut_ptr() as *mut u8, dt.cnt as *const u8, cnt.len() * 4), 0);
        assert_eq!(&cnt[..nl], &want_subs[..], "per-layer subs");
        assert_eq!(&cnt[nl..], &want_hd[..], "per-layer host_demand");
        assert!(want_subs.iter().sum::<u32>() <= want_hd.iter().sum::<u32>());
        let mut h = vec![0u32; nl * ne];
        assert_eq!(laiath_kernels::gpu::raw_memcpy_d2h(h.as_mut_ptr() as *mut u8, dt.hits as *const u8, h.len() * 4), 0);
        assert_eq!(h, want_hits, "hits count the expert read (substituted-in, else requested)");
        // the base resolve (prefill / substitution off) never touches the counters
        let before = cnt.clone();
        let keys = [8i32, 9, 10, 11];
        let tk = dev_i32(&keys);
        pool.table_resolve(0, tk as *const i32, keys.len(), None).unwrap();
        assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() }, 0);
        let dt = pool.table.as_ref().unwrap();
        assert_eq!(laiath_kernels::gpu::raw_memcpy_d2h(cnt.as_mut_ptr() as *mut u8, dt.cnt as *const u8, cnt.len() * 4), 0);
        assert_eq!(cnt, before, "base resolve leaves the smoe counters alone");
        laiath_kernels::gpu::raw_free_tracked(tk, keys.len() * 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Resolve `keys` (expert ids of `layer`) and run one maintenance step (a new forward: layer 0 <= last).
    fn table_step(pool: &mut HostSoaPool, tk: *const i32, n: usize) {
        pool.table_resolve(0, tk, n, None).unwrap();
        pool.table_maintain(0).unwrap();
    }

    /// V19 / debug-graph-5 H3: `LAIATH_MOE_TIERS_VERIFY` on a qwen4exp `ColdSource::Shard` pool (no store
    /// files) verifies promoted slots through `ShardSource::read_expert`: promotions land, no maint error.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_shard_promotion_verified() {
        use crate::model::expert_shard_source::tests::fixture_two_layers;
        let _g = gpu_required("table_shard_promotion_verified");
        let (dir, p1) = fixture_two_layers("table_shard_verify");
        let gguf = crate::model::gguf::GgufFile::open(&p1).unwrap();
        let (nl, ne, n1) = (2usize, 4usize, 4usize); // layer 0: experts 0..2 VRAM, 2..4 host
        let src = Arc::new(ShardSource::open(&gguf, nl, ne).unwrap());
        let s = src.slot_bytes();
        let slab = laiath_kernels::gpu::raw_malloc_device_only(n1 * s);
        assert!(!slab.is_null(), "raw_malloc_device_only failed");
        let n2 = nl * ne - n1 + 2;
        let b = TierBudget { vram_slots: n1, host_slots_max: n2, host_budget_bytes: n2 * s,
                             host_shrunk: false, coverage_full: true, kv_budget: 0 };
        let mut pool = HostSoaPool::new_tiered_shard(
            src, nl, ne, &b, slab, Box::new(SyclTierIo::new()), Box::new(PinnedHostAlloc::new()),
        ).unwrap();
        assert!(pool.open_files.is_empty());
        assert_eq!(pool.init_table(&table_opts(n2)), TableMode::On);
        pool.table.as_mut().unwrap().verify = true;
        let hot: Vec<i32> = vec![2, 3, 2, 3];
        let tk = dev_i32(&hot);
        let every = pool.table.as_ref().unwrap().maint_every as usize;
        let mut rounds = 0;
        while pool.table.as_ref().unwrap().maint.counters().promotions == 0 {
            table_step(&mut pool, tk as *const i32, hot.len());
            rounds += 1;
            let c = pool.table.as_ref().unwrap().maint.counters();
            assert_eq!(c.maint_errors, 0, "verify on a shard pool must not error: {c:?}");
            assert!(rounds <= 3 * every + 6, "no promotion after {rounds} maintenance steps: {c:?}");
        }
        for _ in 0..(every + 4) {
            table_step(&mut pool, tk as *const i32, hot.len());
        }
        let c = pool.table.as_ref().unwrap().maint.counters();
        assert!(c.promotions > 0, "{c:?}");
        assert_eq!((c.maint_errors, c.verify_mismatch), (0, 0), "{c:?}");
        assert!(pool.table.as_ref().unwrap().accounting_ok());
        laiath_kernels::gpu::raw_free_tracked(tk, hot.len() * 4);
        drop(pool);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_promotion_bytes_verified() {
        let _g = gpu_required("table_promotion_bytes_verified");
        let (nl, ne, n1) = (2usize, 16usize, 8usize); // layer 0: experts 0..4 VRAM, 4..16 host; layer 1: 0..4 VRAM
        let dir = make_dt_store("tbl_promo", nl, ne, 12, 12);
        let (mut pool, _s, n2) = table_pool(&dir, nl, ne, n1, 8);
        assert_eq!(pool.init_table(&table_opts(n2)), TableMode::On);
        pool.table.as_mut().unwrap().verify = true; // hash-verify promoted slots + RT-02 shadow check
        let hot: Vec<i32> = vec![12, 13, 14, 15, 12, 13, 14, 15];
        let tk = dev_i32(&hot);
        let every = pool.table.as_ref().unwrap().maint_every as usize;
        let before: Vec<KeyState> = (0..nl * ne).map(|k| pool.table.as_ref().unwrap().maint.key_state(k)).collect();
        let mut rounds = 0;
        while pool.table.as_ref().unwrap().maint.counters().promotions == 0 {
            table_step(&mut pool, tk as *const i32, hot.len());
            rounds += 1;
            assert!(rounds <= 3 * every + 6, "no promotion after {rounds} maintenance steps");
        }
        // finish any in-flight promotions
        for _ in 0..(every + 4) {
            table_step(&mut pool, tk as *const i32, hot.len());
        }
        let c = pool.table.as_ref().unwrap().maint.counters();
        assert!(c.promotions > 0 && c.demotions >= c.promotions, "{c:?}");
        assert_eq!((c.maint_errors, c.verify_mismatch), (0, 0), "{c:?}");
        let dt = pool.table.as_ref().unwrap();
        assert!(dt.shadow_checks > 0 && dt.shadow_mismatch == 0, "shadow {}/{}", dt.shadow_mismatch, dt.shadow_checks);
        assert!(dt.accounting_ok());
        // every hot key that moved is now VRAM-resident with the SSD record's bytes; every demoted
        // victim sits in a host slot holding its record (a freed host slot may be reused as a later
        // demotion target, so distinctness is what `accounting_ok` proves).
        let (mut moved_up, mut moved_down) = (0, 0);
        for k in 0..nl * ne {
            let now = dt.maint.key_state(k);
            if now == before[k] {
                continue;
            }
            match (before[k], now) {
                (KeyState::Host(_), KeyState::Vram(_)) => moved_up += 1,
                (KeyState::Vram(_), KeyState::Host(_)) => moved_down += 1,
                _ => {}
            }
            assert_key_bytes(&pool, &dir, k, ne);
        }
        assert!(moved_up > 0 && moved_down > 0, "up {moved_up} down {moved_down}");
        // the table read back on the device == the host mapping for every key
        let tab = pool.table_read_back();
        for k in 0..nl * ne {
            assert_eq!(tab[k], pool.table.as_ref().unwrap().source_ptr(k) as u64, "key {k}");
        }
        laiath_kernels::gpu::raw_free_tracked(tk, hot.len() * 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// FIX12: a frozen residency keeps scanning and folding (host_reads advances) but applies nothing.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_freeze_scans_applies_none() {
        let _g = gpu_required("table_freeze_scans_applies_none");
        let (nl, ne, n1) = (2usize, 16usize, 8usize);
        let dir = make_dt_store("tbl_freeze", nl, ne, 12, 12);
        let (mut pool, _s, n2) = table_pool(&dir, nl, ne, n1, 8);
        assert_eq!(pool.init_table(&table_opts(n2)), TableMode::On);
        let hot: Vec<i32> = vec![12, 13, 14, 15, 12, 13, 14, 15];
        let tk = dev_i32(&hot);
        let every = pool.table.as_ref().unwrap().maint_every as usize;
        let steps = 3 * every + 6;
        pool.set_freeze_residency_for_test(true);
        let tab0 = pool.table_read_back();
        let c0 = pool.table.as_ref().unwrap().maint.counters();
        let (p0, d0) = (c0.promotions, c0.demotions);
        let h0 = pool.table.as_ref().unwrap().host_reads;
        for _ in 0..steps {
            table_step(&mut pool, tk as *const i32, hot.len());
        }
        let c1 = pool.table.as_ref().unwrap().maint.counters();
        assert_eq!((c1.promotions, c1.demotions), (p0, d0), "frozen: no moves {c1:?}");
        assert_eq!(pool.table_read_back(), tab0, "frozen: table bytes unchanged");
        let delta = pool.table.as_ref().unwrap().host_reads - h0;
        assert!(delta >= (8 * steps) as u64, "frozen scan must fold host reads: delta {delta} < {}", 8 * steps);
        pool.set_freeze_residency_for_test(false);
        let mut rounds = 0;
        while pool.table.as_ref().unwrap().maint.counters().promotions == p0 {
            table_step(&mut pool, tk as *const i32, hot.len());
            rounds += 1;
            assert!(rounds <= steps, "no promotion after unfreeze ({rounds} steps)");
        }
        let after = pool.table.as_ref().unwrap().maint.counters().promotions;
        println!("RAN table_freeze_scans_applies_none host_reads={delta} promotions={after}");
        laiath_kernels::gpu::raw_free_tracked(tk, hot.len() * 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// WP12 goal 2 on device: maintenance entered at the drained point (all earlier device work synced) issues
    /// its copies without the host waiting; after `depend_on_copies_tiers` + sync every key's slot holds its
    /// record's bytes and the device table equals the host mapping.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_async_swap_bytes_equal() {
        let _g = gpu_required("table_async_swap_bytes_equal");
        let (nl, ne, n1) = (2usize, 16usize, 8usize);
        let dir = make_dt_store("tbl_async_swap", nl, ne, 12, 12);
        let (mut pool, _s, n2) = table_pool(&dir, nl, ne, n1, 8);
        assert_eq!(pool.init_table(&table_opts(n2)), TableMode::On);
        let hot: Vec<i32> = vec![12, 13, 14, 15, 12, 13, 14, 15];
        let tk = dev_i32(&hot);
        for round in 0..16 {
            // resolve = the round's reader work; the drained-point entry follows a device sync
            pool.table_resolve(0, tk as *const i32, hot.len(), None).unwrap();
            assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() }, 0, "round {round}");
            pool.table_maintain(0).unwrap();
            assert_eq!(laiath_kernels::gpu::depend_on_copies_tiers(), 0, "round {round}");
        }
        assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() }, 0);
        assert_eq!(laiath_kernels::gpu::raw_copy_queue_wait_tiers(), 0);
        let c = pool.table.as_ref().unwrap().maint.counters();
        assert!(c.promotions > 0 && c.demotions > 0, "{c:?}");
        assert_eq!(c.maint_errors, 0, "{c:?}");
        assert!(pool.table.as_ref().unwrap().accounting_ok());
        for k in 0..nl * ne {
            assert_key_bytes(&pool, &dir, k, ne);
        }
        let tab = pool.table_read_back();
        for k in 0..nl * ne {
            assert_eq!(tab[k], pool.table.as_ref().unwrap().source_ptr(k) as u64, "key {k}");
        }
        laiath_kernels::gpu::raw_free_tracked(tk, hot.len() * 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// WP18b / DA-41: demotion d2hs go on the tier copy queue (no blocking fallback) and the host slots hold the
    /// source bytes as soon as phase B's wait has retired them.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_demote_async_bytes_equal() {
        let _g = gpu_required("table_demote_async_bytes_equal");
        let (nl, ne, n1) = (2usize, 16usize, 8usize);
        let dir = make_dt_store("tbl_demote_async", nl, ne, 12, 12);
        let (mut pool, _s, n2) = table_pool(&dir, nl, ne, n1, 8);
        assert_eq!(pool.init_table(&table_opts(n2)), TableMode::On);
        let hot: Vec<i32> = vec![12, 13, 14, 15, 12, 13, 14, 15];
        let tk = dev_i32(&hot);
        for round in 0..16 {
            pool.table_resolve(0, tk as *const i32, hot.len(), None).unwrap();
            assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() }, 0, "round {round}");
            pool.table_maintain(0).unwrap();
        }
        // one more drained entry runs phase B (its wait retires the last d2h); the host slots are read at once
        assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() }, 0);
        pool.table_maintain(0).unwrap();
        let dt = pool.table.as_ref().unwrap();
        let c = dt.maint.counters();
        assert!(c.demotions > 0 && c.maint_errors == 0, "{c:?}");
        assert!(dt.copy.demote_d2h >= c.demotions, "demote_d2h={} demotions={}", dt.copy.demote_d2h, c.demotions);
        assert_eq!(dt.copy.demote_blocking, 0, "blocking fallback taken");
        assert!(dt.stats_line().contains(&format!(" demote_d2h={} demote_blocking=0", dt.copy.demote_d2h)));
        for k in 0..nl * ne {
            if matches!(dt.maint.key_state(k), KeyState::Host(_)) {
                assert_key_bytes(&pool, &dir, k, ne);
            }
        }
        laiath_kernels::gpu::raw_free_tracked(tk, hot.len() * 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_seed_from_heat_bytes_verified() {
        let _g = gpu_required("table_seed_from_heat_bytes_verified");
        let (nl, ne, n1) = (2usize, 16usize, 8usize); // id-order split: experts 0..4 of each layer in VRAM
        let dir = make_dt_store("tbl_seed", nl, ne, 12, 12);
        let (mut pool, _s, n2) = table_pool(&dir, nl, ne, n1, 2); // 2 spare host slots: several A/B/C rounds
        assert_eq!(pool.init_table(&table_opts(n2)), TableMode::On);
        pool.table.as_mut().unwrap().verify = true; // hash-verify promoted slots
        // prefill heat: layer 0 experts 12..16 and layer 1 experts 13..16 hot (7 host keys), the 7 other
        // VRAM keys cold, VRAM key 1 a little heat (it must be kept: 7 cold victims suffice)
        let mut heat = vec![0u64; nl * ne];
        for e in 12..16 {
            heat[e] = 50 + e as u64;
        }
        for e in 13..16 {
            heat[ne + e] = 80;
        }
        heat[1] = 1;
        let (queued, promoted) = pool.table_seed_from_heat(&heat, 512, 4096).unwrap();
        assert_eq!((queued, promoted), (7, 7));
        let dt = pool.table.as_ref().unwrap();
        assert!(!dt.maint.seed_pending(), "seeding drained at the end-of-prefill point");
        for k in (12..16).chain(ne + 13..ne + 16) {
            assert!(matches!(dt.maint.key_state(k), KeyState::Vram(_)), "hot key {k} not VRAM-resident");
        }
        assert!(matches!(dt.maint.key_state(1), KeyState::Vram(_)), "heated VRAM key 1 must not be the victim");
        let c = dt.maint.counters();
        assert_eq!((c.maint_errors, c.verify_mismatch, c.steps), (0, 0, 0), "{c:?}");
        assert!(dt.accounting_ok());
        for k in 0..nl * ne {
            assert_key_bytes(&pool, &dir, k, ne);
        }
        let tab = pool.table_read_back();
        for k in 0..nl * ne {
            assert_eq!(tab[k], pool.table.as_ref().unwrap().source_ptr(k) as u64, "key {k}");
        }
        // only the heat added since the last call counts: the same cumulative totals seed nothing
        assert_eq!(pool.table_seed_from_heat(&heat, 512, 4096).unwrap(), (0, 0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_pins_block_phase_b() {
        let _g = gpu_required("prefill_pins_block_phase_b");
        let (nl, ne, n1) = (2usize, 16usize, 8usize);
        let dir = make_dt_store("tbl_pins", nl, ne, 12, 12);
        let (mut pool, s, n2) = table_pool(&dir, nl, ne, n1, 8);
        assert_eq!(pool.init_table(&table_opts(n2)), TableMode::On);
        pool.table.as_mut().unwrap().verify = true;
        let hot: Vec<i32> = vec![12, 13, 14, 15, 12, 13, 14, 15];
        let tk = dev_i32(&hot);
        // drive until phase A issued a demotion (some key is Demoting); B has not run yet
        let find_demoting = |pool: &HostSoaPool| -> Option<(usize, usize)> {
            let dt = pool.table.as_ref().unwrap();
            (0..nl * ne).find_map(|k| match dt.maint.key_state(k) {
                KeyState::Demoting { slot, .. } => Some((k, slot)),
                _ => None,
            })
        };
        let mut rounds = 0;
        let (victim, slot) = loop {
            table_step(&mut pool, tk as *const i32, hot.len());
            if let Some(v) = find_demoting(&pool) {
                break v;
            }
            rounds += 1;
            assert!(rounds < 40, "phase A never started");
        };
        let vlayer = victim / ne;
        let vptr = pool.table.as_ref().unwrap().source_ptr(victim);
        assert_eq!(vptr as usize, pool.table.as_ref().unwrap().slab as usize + slot * s, "demoting key is still served from its slot");
        // a prefill snapshot pins the victim's slot (ring 0)
        let src = pool.snapshot_layer_sources(vlayer, 0).unwrap();
        assert!(src.iter().all(|x| !matches!(x, ExpertSource::Ssd)), "table mode has no SSD source");
        let d0 = pool.table.as_ref().unwrap().maint.counters().deferred_pinned;
        // maintenance steps while pinned: B is deferred, the table keeps mapping the victim to its slot
        for _ in 0..3 {
            table_step(&mut pool, tk as *const i32, hot.len());
        }
        {
            let dt = pool.table.as_ref().unwrap();
            let c = dt.maint.counters();
            assert!(c.deferred_pinned > d0, "phase B must defer on a pinned slot: {c:?}");
            assert!(matches!(dt.maint.key_state(victim), KeyState::Demoting { slot: sl, .. } if sl == slot), "victim must stay Demoting");
            let tab = pool.table_read_back();
            assert_eq!(tab[victim], vptr as u64, "device table still maps the victim to the pinned slot");
        }
        // the pinned slot's bytes are untouched (no H2D into it)
        assert_key_bytes(&pool, &dir, victim, ne);
        // release the ring: B and C proceed, victim ends on host with its record's bytes
        assert_eq!(pool.release_prefill_pins(vlayer, 0, &[]), 0);
        for _ in 0..(pool.table.as_ref().unwrap().maint_every as usize + 4) {
            table_step(&mut pool, tk as *const i32, hot.len());
        }
        let dt = pool.table.as_ref().unwrap();
        assert!(matches!(dt.maint.key_state(victim), KeyState::Host(_)), "victim demoted after the unpin: {:?}", dt.maint.key_state(victim));
        let c = dt.maint.counters();
        assert_eq!((c.maint_errors, c.verify_mismatch), (0, 0), "{c:?}");
        assert!(dt.shadow_checks > 0 && dt.shadow_mismatch == 0);
        assert!(dt.accounting_ok());
        assert_key_bytes(&pool, &dir, victim, ne);
        laiath_kernels::gpu::raw_free_tracked(tk, hot.len() * 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_mode_all_moe_entry_points() {
        let _g = gpu_required("table_mode_all_moe_entry_points");
        let (nl, ne, n1) = (2usize, 16usize, 10usize);
        // --- preconditions: every `Off` reason, each leaves the legacy streaming path serving ---
        let dir = make_dt_store("tbl_entry", nl, ne, 12, 14);
        let off = |tweak: &dyn Fn(&mut TableInitOpts), want: &'static str| {
            let (mut pool, _s, n2) = table_pool(&dir, nl, ne, n1, 4);
            let mut o = table_opts(n2);
            tweak(&mut o);
            assert_eq!(pool.init_table(&o), TableMode::Off(want));
            assert!(!pool.has_table());
            // legacy per-layer path still works after `table off`
            pool.begin_batch();
            let c = pool.get_or_fetch_all(0, 3).expect("legacy fetch after table off");
            assert!(c.gate_len > 0);
        };
        off(&|o| o.env_enabled = false, "env");
        off(&|o| o.weights_dtype_ok = false, "dtype");
        off(&|o| o.mtp_moe = "unsupported", "mtp");
        off(&|o| o.host_budget_ok = false, "host_budget");
        off(&|o| o.coverage_full = false, "coverage");
        // a store whose gate dtype is not 12 is off the `ssd_multi` path -> reason=dtype
        let dir14 = make_dt_store("tbl_entry14", nl, ne, 14, 12);
        {
            let (mut pool, _s, n2) = table_pool(&dir14, nl, ne, n1, 4);
            assert_eq!(pool.init_table(&table_opts(n2)), TableMode::Off("dtype"));
        }
        // --- table mode: no MoE entry point may reach a no-op / corrupting pool path ---
        let (mut pool, s, n2) = table_pool(&dir, nl, ne, n1, 4);
        assert_eq!(pool.init_table(&table_opts(n2)), TableMode::On);
        assert!(pool.has_table());
        pool.begin_batch();
        let e = pool.get_or_fetch_all(0, 3);
        assert!(e.is_err() && format!("{:#}", e.err().unwrap()).contains("table mode"), "per-layer fetch must error in table mode");
        assert!(pool.try_smoe_substitute(0, 3, 0.35).is_none(), "SMOE substitution is off in table mode");
        // the prefill snapshot reads the table mapping and pins it; bytes behind each pointer == SSD record
        let src = pool.snapshot_layer_sources(1, 1).unwrap();
        assert_eq!(src.len(), ne);
        for (e, x) in src.iter().enumerate() {
            let want = expected_block(&dir, 1, e);
            let p = match x { ExpertSource::Vram(p) | ExpertSource::Host(p) => *p, ExpertSource::Ssd => panic!("Ssd source in table mode") };
            assert_eq!(read_ptr(p, want.len()), want, "layer 1 expert {e}");
        }
        assert!(s >= 4096);
        assert_eq!(pool.release_prefill_pins(1, 1, &[]), 0);
        // a second snapshot on the same ring after the release is clean (no stale pins)
        let _ = pool.snapshot_layer_sources(1, 1).unwrap();
        pool.release_prefill_pins(1, 1, &[]);
        // the table path covers layer indices < L only (RT-28)
        let tk = dev_i32(&[0, 1, 2, 3]);
        assert!(pool.table_resolve(nl, tk as *const i32, 4, None).is_err());
        laiath_kernels::gpu::raw_free_tracked(tk, 16);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir14);
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use super::tests::{add_prefetch_reserve, expected_block, make_big_store, make_prand_store, pending_gpu};
    use std::cell::RefCell;
    use std::rc::Rc;

    const TS: usize = 4096;

    /// Like `pending_gpu`, but under `LAIATH_TEST_GPU=1` a missing device panics instead of skipping.
    fn cov_gpu(name: &str) -> Option<laiath_kernels::gpu::GpuDevice> {
        let g = pending_gpu(name);
        if g.is_none() && std::env::var("LAIATH_TEST_GPU").ok().as_deref() == Some("1") {
            panic!("{name}: no GPU device; cov tests never skip when LAIATH_TEST_GPU=1");
        }
        g
    }

    fn budget(n1: usize, n2: usize) -> TierBudget {
        TierBudget { vram_slots: n1, host_slots_max: n2, host_budget_bytes: n2 * TS,
                     host_shrunk: false, coverage_full: false, kv_budget: 0 }
    }

    struct MockIo { waits: Rc<RefCell<usize>> }
    impl TierIo for MockIo {
        fn h2d(&mut self, dev: *mut u8, host: *const u8, n: usize) -> anyhow::Result<()> {
            unsafe { std::ptr::copy_nonoverlapping(host, dev, n) };
            Ok(())
        }
        fn swap(&mut self, dev: *mut u8, host_out: *mut u8, host_in: *const u8, n: usize) -> anyhow::Result<()> {
            unsafe {
                std::ptr::copy_nonoverlapping(dev as *const u8, host_out, n);
                std::ptr::copy_nonoverlapping(host_in, dev, n);
            }
            Ok(())
        }
        fn wait_copies(&mut self) -> anyhow::Result<()> {
            *self.waits.borrow_mut() += 1;
            Ok(())
        }
    }

    struct VecAlloc(Vec<Vec<u8>>);
    impl HostAlloc for VecAlloc {
        fn alloc_chunk(&mut self, bytes: usize) -> Option<*mut u8> {
            let mut v = vec![0u8; bytes];
            let p = v.as_mut_ptr();
            self.0.push(v);
            Some(p)
        }
        fn mem_available(&self) -> Option<u64> { None }
    }

    /// Host-memory mock tiered pool (no GPU): n1 VRAM slots, n2 host slots.
    fn mock_pool(dir: &std::path::Path, n_layers: usize, n_experts: usize, n1: usize, n2: usize,
                 mem: &mut Vec<u8>) -> HostSoaPool {
        *mem = vec![0u8; n1 * TS + 4096];
        HostSoaPool::new_tiered_inner(
            dir.to_path_buf(), n_layers, n_experts, &budget(n1, n2), mem.as_mut_ptr(),
            Box::new(MockIo { waits: Rc::new(RefCell::new(0)) }), Box::new(VecAlloc(Vec::new())), false,
        ).unwrap()
    }

    fn counters(pool: &mut HostSoaPool) -> crate::model::expert_tiers::TierCounters {
        pool.log_tier_stats();
        pool.tiers.as_ref().unwrap().host.counters.clone()
    }

    fn run_jobs(pool: &HostSoaPool, jobs: &[ReadJob]) -> Vec<Result<(), anyhow::Error>> {
        jobs.iter().map(|j| -> Result<(), anyhow::Error> {
            let (mut f, hdr) = expert_ssd_store::open_combined(pool.store_dir(), j.layer)?;
            // SAFETY: the slot is Pending (exclusively owned by this job) and `dst_cap` bytes are valid.
            let dst = unsafe { std::slice::from_raw_parts_mut(j.dst.0, j.dst_cap) };
            expert_ssd_store::read_expert_combined_into(&mut f, &hdr, j.expert_idx, j.range.clone(), dst)
        }).collect()
    }

    fn slot_state(pool: &HostSoaPool, layer: usize, e: usize) -> SlotState {
        pool.slots[pool.key_to_slot[&(layer, e)]].as_ref().unwrap().state
    }

    fn slot_bytes(pool: &HostSoaPool, layer: usize, e: usize) -> Vec<u8> {
        let s = pool.slots[pool.key_to_slot[&(layer, e)]].as_ref().unwrap();
        let n = pool.open_files[&layer].1.padded_block_len as usize;
        unsafe { std::slice::from_raw_parts(s.data, n) }.to_vec()
    }

    fn fetched_bytes(c: &CombinedExpertData, n: usize) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(c.data as *const u8, n) }.to_vec()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fetch_tiered_hits_and_misses() {
        let dir = make_prand_store("cov_ft", 2, 8);
        let mut mem = Vec::new();
        let mut pool = mock_pool(&dir, 2, 8, 3, 4, &mut mem);
        for e in 0..3 {
            pool.begin_batch();
            let want = expected_block(&dir, 0, e);
            let c = pool.fetch_tiered(0, e, true).unwrap();
            assert_eq!(fetched_bytes(c, want.len()), want, "miss returns the SSD record");
        }
        let c = counters(&mut pool);
        assert_eq!((c.ssd_reads, c.vram_hits, c.demotions), (3, 0, 0));
        pool.begin_batch();
        pool.fetch_tiered(0, 0, true).unwrap();
        assert_eq!(counters(&mut pool).vram_hits, 1, "second fetch is a VRAM hit");
        // a fourth distinct expert demotes a VRAM victim to the host tier
        pool.begin_batch();
        let want = expected_block(&dir, 1, 5);
        let c = pool.fetch_tiered(1, 5, false).unwrap();
        assert_eq!(fetched_bytes(c, want.len()), want);
        let c = counters(&mut pool);
        assert_eq!((c.ssd_reads, c.demotions), (4, 1));
        assert_eq!(pool.tiers.as_ref().unwrap().host.used(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stream_metrics_paging_invariants() {
        let dir = make_prand_store("stream_metrics_paging", 2, 8);
        let mut mem = Vec::new();
        let mut pool = mock_pool(&dir, 2, 8, 3, 4, &mut mem);
        for _forward in 0..2 {
            for layer in 0..2 {
                for e in 0..3 {
                    pool.begin_batch();
                    pool.fetch_tiered(layer, e, true).unwrap();
                }
            }
        }
        let c = counters(&mut pool);
        assert!(c.host_hits > 0 && c.ssd_reads > 0, "both sources must be exercised: {}", c.log_line());
        let line = pool.tiers.as_ref().unwrap().paging.line();
        let v = expert_ssd_store::parse_kv_line(&line);
        let num = |k: &str| v[k].as_u64().unwrap();
        let sum = |k: &str| v[k].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).sum::<u64>();
        assert_eq!(sum("layer_host"), c.host_hits, "{line}");
        assert_eq!(sum("layer_ssd"), c.ssd_reads, "{line}");
        assert_eq!(num("fwd_page_ins") + num("fwd_open"), c.host_hits + c.ssd_reads, "{line}");
        assert_eq!(num("fwds"), 1, "the second forward closes the first: {line}");
        assert_eq!(sum("fwd_hist"), num("fwds"), "{line}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stream_metrics_paging_buckets() {
        let mut p = PagingStats::new(2);
        for page_ins in [0u64, 1, 4, 5, 16, 17, 32, 33, 64, 65, 128, 129, 256, 257] {
            p.note_layer(0);
            for _ in 0..page_ins {
                p.on_page_in(1, false);
            }
            p.note_layer(1);
        }
        p.note_layer(0);
        assert_eq!(p.fwd_hist, [1, 2, 2, 2, 2, 2, 2, 1]);
        assert_eq!((p.fwds, p.fwd_open), (14, 0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stream_metrics_published_after_log() {
        let dir = make_prand_store("stream_metrics_publish", 2, 8);
        let mut mem = Vec::new();
        let mut pool = mock_pool(&dir, 2, 8, 3, 4, &mut mem);
        for e in 0..5 {
            pool.begin_batch();
            pool.fetch_tiered(0, e, true).unwrap();
        }
        // The store is process-wide and other pool tests publish into it: retry a bounded number of times.
        let mut got = None;
        for _attempt in 0..100 {
            pool.log_stream_tier_stats();
            got = expert_ssd_store::resolved_offload_metrics_json()["stream"]["tiers"]["ssd_reads"].as_u64();
            if got == Some(5) {
                break;
            }
        }
        assert_eq!(pool.tiers.as_ref().unwrap().host.counters.ssd_reads, 5);
        assert_eq!(got, Some(5));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn get_or_fetch_all_batches() {
        let dir = make_prand_store("cov_gofa", 2, 8);
        let mut mem = Vec::new();
        let mut pool = mock_pool(&dir, 2, 8, 3, 4, &mut mem);
        // churn all 16 experts twice through get_or_fetch_all (tiered dispatch)
        for _ in 0..2 {
            for l in 0..2 {
                for e in 0..8 {
                    pool.begin_batch();
                    let want = expected_block(&dir, l, e);
                    let c = pool.get_or_fetch_all(l, e).unwrap();
                    assert_eq!(fetched_bytes(c, want.len()), want, "bytes for ({l},{e})");
                }
            }
        }
        // a sequential scan over 16 keys never re-touches a host-resident key: fetch one now (host hit)
        let demoted: (usize, usize) = *pool.tiers.as_ref().unwrap().host.keys().next().unwrap();
        assert!(!pool.contains(demoted.0, demoted.1));
        pool.begin_batch();
        let want = expected_block(&dir, demoted.0, demoted.1);
        let c = pool.get_or_fetch_all(demoted.0, demoted.1).unwrap();
        assert_eq!(fetched_bytes(c, want.len()), want, "host-hit bytes for {demoted:?}");
        let c = counters(&mut pool);
        assert!(c.host_drops > 0 && c.host_hits > 0, "{}", c.log_line());
        assert!(c.accounting_ok, "{}", c.log_line());
        assert!(pool.key_to_slot.len() <= 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn claim_one_evicts_coldest() {
        let Some(_gpu) = cov_gpu("claim_one_evicts_coldest") else { return };
        let dir = make_prand_store("cov_c1", 1, 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 0.5); // capacity = 2
        assert_eq!(pool.capacity, 2);
        pool.begin_batch();
        let c = pool.claim_layer(0, &[0, 1], None, None).unwrap();
        assert_eq!(c.jobs.len(), 2);
        assert!(c.jobs.iter().all(|j| j.kind == ReadKind::FullMiss));
        assert_eq!(c.resolved, vec![0, 1]);
        let res = run_jobs(&pool, &c.jobs);
        pool.publish(&c.jobs, &res).unwrap();
        // expert 1 is touched again (hit), so expert 0 is the coldest
        pool.begin_batch();
        let c = pool.claim_layer(0, &[1], None, None).unwrap();
        assert!(c.jobs.is_empty() && c.foreign.is_empty());
        // a duplicate want inside one claim re-uses the Pending slot it just made
        pool.begin_batch();
        let c = pool.claim_layer(0, &[2, 2], None, None).unwrap();
        assert_eq!(c.jobs.len(), 1);
        assert_eq!(c.resolved, vec![2, 2]);
        assert!(pool.key_to_slot.contains_key(&(0, 1)), "touched expert stays");
        assert!(!pool.key_to_slot.contains_key(&(0, 0)), "coldest expert evicted");
        assert_eq!(slot_state(&pool, 0, 2), SlotState::Pending);
        let res = run_jobs(&pool, &c.jobs);
        pool.publish(&c.jobs, &res).unwrap();
        assert_eq!(slot_state(&pool, 0, 2), SlotState::Occupied);
        assert_eq!(slot_bytes(&pool, 0, 2), expected_block(&dir, 0, 2));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn begin_batch_publish_cycle() {
        let Some(_gpu) = cov_gpu("begin_batch_publish_cycle") else { return };
        let dir = make_big_store("cov_bb", 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 4.0);
        pool.partial_frac = 0.667;
        add_prefetch_reserve(&mut pool, 2);
        let b0 = pool.batch_tick;
        pool.begin_batch();
        assert_eq!(pool.batch_tick, b0 + 1);
        let c = pool.claim_layer(0, &[0], None, None).unwrap();
        let res = run_jobs(&pool, &c.jobs);
        pool.publish(&c.jobs, &res).unwrap();
        assert_eq!(slot_state(&pool, 0, 0), SlotState::Occupied);
        assert_eq!(slot_bytes(&pool, 0, 0), expected_block(&dir, 0, 0));
        assert_eq!(pool.snapshot(), (0, 1));
        pool.begin_batch();
        assert!(pool.claim_layer(0, &[0], None, None).unwrap().jobs.is_empty());
        assert_eq!(pool.snapshot(), (1, 1));

        // a failed read is rolled back: key removed, first error returned
        pool.begin_batch();
        let c = pool.claim_layer(0, &[2], None, None).unwrap();
        let errs = vec![Err(anyhow::anyhow!("injected read failure"))];
        assert!(pool.publish(&c.jobs, &errs).is_err());
        assert!(!pool.key_to_slot.contains_key(&(0, 2)));

        // partial prefetch -> Candidate -> complete read on the real hit
        let mut job = pool.claim_partial(0, 3).expect("reserve slot");
        assert_eq!(job.kind, ReadKind::PrefetchFirst);
        let res = run_jobs(&pool, std::slice::from_ref(&job));
        job.claimed_at = Some(std::time::Instant::now());
        pool.publish_candidate(&job, res.into_iter().next().unwrap()).unwrap();
        assert_eq!(slot_state(&pool, 0, 3), SlotState::Candidate);
        pool.begin_batch();
        let c = pool.claim_layer(0, &[3], None, None).unwrap();
        assert_eq!(c.jobs.len(), 1);
        assert_eq!(c.jobs[0].kind, ReadKind::CandidateComplete);
        let res = run_jobs(&pool, &c.jobs);
        pool.publish(&c.jobs, &res).unwrap();
        assert_eq!(slot_state(&pool, 0, 3), SlotState::Occupied);
        assert_eq!(slot_bytes(&pool, 0, 3), expected_block(&dir, 0, 3));
        // SMoE substitution without a top-k context is a no-op
        assert!(pool.try_smoe_substitute(0, 1, 0.5).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod cov_tests_w2a {
    use super::*;
    use super::tests::make_prand_store;

    /// WP-S1q35f U2 (RT-441, RT-461): the pure stride-check recompute behind `table_smoe_check_observe`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier,smoe-substitution", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn smoe_check_entries_table() {
        let (ne, k, lo, hi, alpha, off0) = (4usize, 2usize, 0x1000u64, 0x2000u64, 0.35f32, 0x40u64);
        let row = [0x1100u64, 0x500, 0x1200, 0x1300]; // e1 host-resident, the others VRAM
        let idx = [0i32, 2, 0, 1]; // token 0: both VRAM; token 1 requests the host expert 1
        let rr = ne + 1;
        // Router rows at stride n+1 (the last float of a row is the shared-gate logit).
        let mut lg5 = vec![0f32; 2 * rr];
        lg5[..rr].copy_from_slice(&[1.0, 0.5, 0.4, 0.1, 99.0]);
        lg5[rr..].copy_from_slice(&[3.0, 2.0, 1.9, 0.1, 99.0]);
        // Correct resolve: token 1's request of expert 1 is substituted by expert 2.
        let good = [row[0] + off0, row[2] + off0, row[0] + off0, row[2] + off0];
        let r = smoe_check_entries(&idx, &good, &row, &lg5, rr, rr, 2, ne, k, lo, hi, alpha, off0);
        assert_eq!(r.0, 0, "pointers match the recompute");
        assert_eq!(r.2, 0, "stride matches");
        assert!(r.1 >= 1, "a token >= 1 entry was substituted");
        // Wrong call site: stride n, so token 1 reads a shifted row and does not substitute.
        let bad = [row[0] + off0, row[2] + off0, row[0] + off0, row[1] + off0];
        let r = smoe_check_entries(&idx, &bad, &row, &lg5, ne, rr, 2, ne, k, lo, hi, alpha, off0);
        assert!(r.2 > 0, "stride mismatch counted");
        assert!(r.0 > 0, "pointer mismatch counted");
        // Router without a shared-gate row: expect n, passed n.
        let mut lg4 = vec![0f32; 2 * ne];
        lg4[..ne].copy_from_slice(&[1.0, 0.5, 0.4, 0.1]);
        lg4[ne..].copy_from_slice(&[3.0, 2.0, 1.9, 0.1]);
        let r = smoe_check_entries(&idx, &good, &row, &lg4, ne, ne, 2, ne, k, lo, hi, alpha, off0);
        assert_eq!((r.0, r.2), (0, 0));
        // m = 1: the stride is unused at t = 0, so a differing passed stride is not counted.
        let r = smoe_check_entries(&idx[..2], &good[..2], &row, &lg5, ne, rr, 1, ne, k, lo, hi, alpha, off0);
        assert_eq!(r, (0, 0, 0));
    }

    /// Records every call so the `AlreadyWaited` adapter's forwarding is observable.
    struct RecIo { log: Vec<String> }
    impl TierIo for RecIo {
        fn h2d(&mut self, _dev: *mut u8, _host: *const u8, n: usize) -> anyhow::Result<()> {
            self.log.push(format!("h2d {n}"));
            Ok(())
        }
        fn swap(&mut self, _dev: *mut u8, _out: *mut u8, _in: *const u8, n: usize) -> anyhow::Result<()> {
            self.log.push(format!("swap {n}"));
            Ok(())
        }
        fn wait_copies(&mut self) -> anyhow::Result<()> {
            self.log.push("wait".to_string());
            Ok(())
        }
    }

    fn w2a_gpu(name: &str) -> laiath_kernels::gpu::GpuDevice {
        laiath_kernels::gpu::GpuDevice::init()
            .unwrap_or_else(|e| panic!("{name}: GPU init failed (cov tests never skip): {e:?}"))
    }

    fn test_nonexistent_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("hp_w2a_{}_{}", std::process::id(), name))
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20a1_lock_and_read_counters_accumulate() {
        // Deltas, not absolutes: the statics are process-wide (oracle: value fixed by construction = +1 call, +nanos).
        let before = lock_wait_stats();
        record_prefetch_lock_wait(300);
        record_prefetch_lock_hold(700);
        let after = lock_wait_stats();
        assert_eq!(after.1 .0 - before.1 .0, 300);
        assert_eq!(after.1 .1 - before.1 .1, 1);
        assert_eq!(after.1 .2 - before.1 .2, 700);
        assert_eq!(after.1 .3 - before.1 .3, 1);
        let (fb_before, _) = fallback_score_stats();
        assert!(fallback_score_stats().0 >= fb_before);
        let rb = read_kind_stats();
        record_full_miss_read(11);
        record_candidate_complete_read(13);
        let ra = read_kind_stats();
        assert_eq!((ra.0 .0 - rb.0 .0, ra.0 .1 - rb.0 .1), (11, 1));
        assert_eq!((ra.1 .0 - rb.1 .0, ra.1 .1 - rb.1 .1), (13, 1));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20a1_ssd_thread_kind_is_per_thread() {
        // Fresh threads: the thread-local starts at Main and flips only on the marking thread.
        let (bg0, bg1, ev1) = std::thread::spawn(|| {
            let bg0 = current_thread_is_ssd_bg();
            mark_current_thread_as_ssd_bg();
            (bg0, current_thread_is_ssd_bg(), current_thread_is_ssd_evict())
        }).join().unwrap_or_else(|_| panic!("joined thread panicked"));
        assert!(!bg0 && bg1 && !ev1);
        let evict_bg = std::thread::spawn(|| {
            mark_current_thread_as_ssd_evict();
            (current_thread_is_ssd_bg(), current_thread_is_ssd_evict())
        }).join().unwrap_or_else(|_| panic!("joined thread panicked"));
        assert_eq!(evict_bg, (true, true));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20a1_already_waited_forwards_copies_but_skips_wait() {
        let mut rec = RecIo { log: Vec::new() };
        {
            let mut aw = AlreadyWaited(&mut rec);
            aw.h2d(std::ptr::null_mut(), std::ptr::null(), 5).unwrap();
            aw.swap(std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null(), 7).unwrap();
            aw.wait_copies().unwrap();
        }
        // the wait is NOT forwarded (the adapter exists so begin_batch does not wait twice)
        assert_eq!(rec.log, vec!["h2d 5".to_string(), "swap 7".to_string()]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20a1_slow_copy_drop_and_h2d_roundtrip() {
        let _g = w2a_gpu("wp20a1_slow_copy_drop_and_h2d_roundtrip");
        let n = 64usize;
        let host = HostBuffer::new(n).unwrap();
        let dev = raw_malloc_device_only(n);
        assert!(!dev.is_null());
        let src: Vec<u8> = (0..n as u8).collect();
        // SAFETY: `host` owns n bytes.
        unsafe { host.write(0, &src) };
        // dummy_copy path (slow knob) + real h2d, then read the destination back
        let mut io = SyclTierIo { slow: Some(SlowCopy { host, dev, bytes: n }), demote_d2h: 0, demote_blocking: 0 };
        let dst = raw_malloc_device_only(n);
        assert!(!dst.is_null());
        io.h2d(dst, src.as_ptr(), n).unwrap();
        io.wait_copies().unwrap();
        let mut back = vec![0u8; n];
        assert_eq!(laiath_kernels::gpu::raw_memcpy_d2h(back.as_mut_ptr(), dst as *const u8, n), 0);
        assert_eq!(back, src);
        raw_free_tracked(dst, n);
        drop(io); // SlowCopy::drop frees `dev` (non-null branch)
        // null `dev` branch: drop must not free
        let sc = SlowCopy { host: HostBuffer::new(8).unwrap(), dev: std::ptr::null_mut(), bytes: 8 };
        drop(sc);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20a1_table_verify_and_fill_missing_layer_errors() {
        let mut files: HashMap<usize, (File, CombinedHeader)> = HashMap::new();
        let mut prev: Vec<u32> = Vec::new();
        let mut copy = SyclTierIo { slow: None, demote_d2h: 0, demote_blocking: 0 };
        let hp: Vec<*mut u8> = Vec::new();
        let mut io = SyclTableIo {
            table: std::ptr::null_mut(), hits: std::ptr::null_mut(), slab: std::ptr::null_mut(), s: 0,
            host_ptrs: &hp, n_experts: 4, copy: &mut copy, verify: true, files: &mut files,
            prev_hits: &mut prev, is_vram: Vec::new(), vram_reads: 0, host_reads: 0, host_layer: &mut [],
            h2d_submitted: 0, blocked_us: 0, shard: None, hits_snapshot: None, drained: false,
        };
        // key 5 / n_experts 4 -> layer 1, absent from the (empty) file map
        let e = io.verify(5, 0).unwrap_err();
        assert!(e.to_string().contains("verify: layer 1 not open"), "{e}");
        io.verify = false;
        assert!(io.verify(5, 0).unwrap());
        drop(io);
        let e = fill_table(
            &mut files, None, &[], 1, 1, 0, std::ptr::null_mut(), &[], std::ptr::null_mut(), std::ptr::null_mut(),
        ).unwrap_err();
        assert!(e.to_string().contains("table fill: layer 0 not open"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_reads_by_layer() {
        // 3 layers x 4 experts; keys 0..12. VRAM keys: 1 (layer 0), 6 (layer 1), 9 (layer 2).
        let mut is_vram = vec![false; 12];
        for k in [1usize, 6, 9] {
            is_vram[k] = true;
        }
        let mut prev = vec![0u32; 12];
        prev[10] = u32::MAX - 1; // wrapping counter on a host key of layer 2
        let (mut vram, mut host) = (0u64, 0u64);
        let mut by_layer = [0u64; 3];
        // call 1
        let mut cur = vec![0u32; 12];
        cur[0] = 3; // host L0
        cur[1] = 5; // vram L0
        cur[5] = 2; // host L1
        cur[6] = 7; // vram L1
        cur[8] = 1; // host L2
        cur[10] = 2; // host L2, wraps: (2 - (MAX-1)) = 4
        account_hits(&mut prev, &cur, &is_vram, 4, &mut vram, &mut host, &mut by_layer);
        assert_eq!(by_layer, [3, 2, 1 + 4]);
        assert_eq!((vram, host), (12, 10));
        // call 2
        let mut cur2 = cur.clone();
        cur2[0] += 1; // host L0
        cur2[2] += 6; // host L0
        cur2[9] += 2; // vram L2
        cur2[7] += 4; // host L1
        account_hits(&mut prev, &cur2, &is_vram, 4, &mut vram, &mut host, &mut by_layer);
        assert_eq!(by_layer, [3 + 7, 2 + 4, 5]);
        assert_eq!(by_layer.iter().sum::<u64>(), host);
        assert_eq!((vram, host), (14, 21));
        // old formula on the same data
        let (mut ov, mut oh) = (0u64, 0u64);
        let mut p = vec![0u32; 12];
        p[10] = u32::MAX - 1;
        for c in [&cur, &cur2] {
            for k in 0..12 {
                let d = c[k].wrapping_sub(p[k]) as u64;
                if d > 0 {
                    if is_vram[k] { ov += d } else { oh += d }
                }
                p[k] = c[k];
            }
        }
        assert_eq!((ov, oh), (vram, host));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_reads_window_line() {
        let mut w = [4u64, 0, 9];
        // `super::`: this test fn shares the formatter's name and shadows it inside the module.
        let line = super::host_reads_window_line(1500, 123456, 987654321, 100, (3, 1), &mut w);
        assert_eq!(
            line,
            "[moe_tiers] host_reads_window step=1500 t_us=123456 trace_ns=987654321 window_steps=100 promo=3 demo=1 \
             host=13 by_layer=4,0,9"
        );
        assert_eq!(w, [0, 0, 0]);
        let line2 = super::host_reads_window_line(1600, 223456, 987754321, 100, (0, 0), &mut w);
        assert!(line2.ends_with("promo=0 demo=0 host=0 by_layer=0,0,0"), "{line2}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4e_round_hits_classifier() {
        // 2 layers x 4 experts; VRAM keys: 0, 1 (layer 0) and 4 (layer 1).
        let is_vram = |k: usize| matches!(k, 0 | 1 | 4);
        let mut prev = vec![0u32; 8];
        prev[2] = u32::MAX; // 3 - u32::MAX wraps to a delta of 4
        let cur = [2u32, 0, 3, 0, 1, 0, 5, 5];
        let h = classify_round_hits(&mut prev, &cur, 2, 4, is_vram);
        assert_eq!(h.ent, vec![2 + 4, 1 + 10]);
        assert_eq!(h.hit, vec![2, 1]);
        assert_eq!(h.miss, vec![4, 10]);
        assert_eq!(h.dmiss, vec![1, 2]);
        // uniq = distinct keys with nonzero delta (resident + non-resident), not the sum of deltas
        assert_eq!(h.uniq, vec![2, 3]);
        assert_ne!(h.uniq, h.ent, "positive control: uniq computed as ent would differ");
        assert_eq!(prev, cur.to_vec(), "prev advanced to cur");
        // second round with no change: all zero
        let h2 = classify_round_hits(&mut prev, &cur, 2, 4, is_vram);
        assert_eq!(h2, RoundHits { ent: vec![0, 0], hit: vec![0, 0], miss: vec![0, 0], dmiss: vec![0, 0], uniq: vec![0, 0] });
        // positive control: inverted residency flips hit and miss, so the assertions above are not vacuous
        let mut p2 = vec![0u32; 8];
        p2[2] = u32::MAX; // same baseline as `prev` above, so key 2 carries the same wrapped delta of 4
        let m = classify_round_hits(&mut p2, &cur, 2, 4, |k| !is_vram(k));
        assert_ne!(m.hit, h.hit);
        assert_eq!(m.hit, h.miss);
        assert_eq!(
            round_hits_line(3, 4, 2, 3, &h),
            "[q4e_round] r=3 T=4 acc=2 commit=3 ent=[6,11] hit=[2,1] miss=[4,10] dmiss=[1,2] uniq=[2,3]"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4e_round_hits_swap_line() {
        let mut last = (vec![0u64; 2], vec![0u64; 2]);
        let l = swaps_by_layer_line("seed", &mut last, (&[3, 0], &[1, 2]));
        assert_eq!(l, "[moe_tiers] swaps_by_layer seed promo=[3,0] demo=[1,2]");
        let l2 = swaps_by_layer_line("step=8", &mut last, (&[4, 0], &[1, 5]));
        assert_eq!(l2, "[moe_tiers] swaps_by_layer step=8 promo=[1,0] demo=[0,3]");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_reads_window_moves() {
        let mut last = (0u64, 0u64);
        let mut w = [0u64; 2];
        let m1 = window_moves(&mut last, 3, 1);
        let l1 = super::host_reads_window_line(100, 1, 2, 100, m1, &mut w);
        assert!(l1.contains("promo=3 demo=1 "), "{l1}");
        let m2 = window_moves(&mut last, 5, 1);
        let l2 = super::host_reads_window_line(200, 3, 4, 100, m2, &mut w);
        assert!(l2.contains("promo=2 demo=0 "), "{l2}");
        assert_eq!(last, (5, 1));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20a1_pool_stats_logging_and_missing_layer_planes() {
        let dir = test_nonexistent_dir("stats");
        let mut pool = HostSoaPool::new(dir, 1, 4, 1.0);
        // table_layer_planes: no layer file was opened -> the closure's error
        let e = pool.table_layer_planes().err().expect("missing layer must error");
        assert!(e.to_string().contains("layer 0 is not in the SSD store"), "{e}");
        // begin_batch logging branch: log_every=1 with one finished call, lock-wait stats non-zero
        record_main_lock_wait(1000);
        let mut st = PoolStats::new();
        st.log_every = 1;
        st.call_attempts = 1;
        pool.stats = Some(st);
        pool.begin_batch();
        assert_eq!(pool.total_fetches, 1);
        assert_eq!(pool.stats.as_ref().unwrap().call_attempts, 1);
        // finalize_and_log_stats folds the in-flight call into call_attempts
        pool.stats.as_mut().unwrap().cur_call_active = true;
        pool.finalize_and_log_stats();
        let st = pool.stats.as_ref().unwrap();
        assert_eq!((st.call_attempts, st.cur_call_active), (2, false));
        assert_eq!(pool.free_list.lock().unwrap().len(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20a1_score_occupied_batch_returns_oldest_occupied() {
        let _g = w2a_gpu("wp20a1_score_occupied_batch_returns_oldest_occupied");
        let dir = make_prand_store("w2a_score", 1, 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 1.0);
        pool.begin_batch();
        for e in 0..4 {
            pool.get_or_fetch_all(0, e).unwrap();
        }
        pool.begin_batch(); // advance batch_tick so nothing counts as "touched this batch"
        let victims = pool.score_occupied_for_evict(2, 0..pool.capacity);
        assert_eq!(victims.len(), 2);
        assert_ne!(victims[0], victims[1]);
        for &v in &victims {
            assert_eq!(pool.slots[v].as_ref().unwrap().state, SlotState::Occupied);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20a1_dev_hash_compare_and_patch_verify_no_overlay() {
        let _g = w2a_gpu("wp20a1_dev_hash_compare_and_patch_verify_no_overlay");
        let (nl, ne, n1) = (2usize, 8usize, 8usize);
        let dir = make_prand_store("w2a_dh", nl, ne);
        let s = expert_ssd_store::open_combined(&dir, 0).unwrap().1.padded_block_len as usize;
        let slab = raw_malloc_device_only(n1 * s);
        assert!(!slab.is_null());
        let n2 = nl * ne - n1 + 4;
        let b = TierBudget { vram_slots: n1, host_slots_max: n2, host_budget_bytes: n2 * s,
                             host_shrunk: false, coverage_full: true, kv_budget: 0 };
        let mut pool = HostSoaPool::new_tiered(
            dir.clone(), nl, ne, &b, slab, Box::new(SyclTierIo::new()), Box::new(PinnedHostAlloc::new()),
        ).unwrap();
        let opts = TableInitOpts {
            env_enabled: true, weights_dtype_ok: true, mtp_moe: "resident", host_budget_ok: true,
            coverage_full: true, host_slots: n2, maint_every: 4,
        };
        assert_eq!(pool.init_table(&opts), TableMode::On);
        let dt = pool.table.as_mut().unwrap();

        // patch_verify without an overlay returns before touching any counter
        dt.patch_verify(0, 1, std::ptr::null(), &[0]);
        assert_eq!(dt.pf_patch_verify, [0; 3]);

        // dev_hash_compare: early outs, then equal and unequal host-USM pairs
        assert_eq!(dt.dev_hash_compare(&[], 64), Some((0, 0)));
        assert_eq!(dt.dev_hash_compare(&[(1, 2)], 12), Some((0, 0)));
        let a = HostBuffer::new(64).unwrap();
        let c = HostBuffer::new(64).unwrap();
        let bytes: Vec<u8> = (1..=64u8).collect();
        // SAFETY: both buffers own 64 bytes.
        unsafe { a.write(0, &bytes); c.write(0, &bytes) };
        let pairs = [(a.as_ptr() as u64, c.as_ptr() as u64)];
        assert_eq!(dt.dev_hash_compare(&pairs, 64), Some((1, 0)));
        // SAFETY: `c` owns 64 bytes.
        unsafe { c.write(0, &[0xEEu8; 64]) };
        assert_eq!(dt.dev_hash_compare(&pairs, 64), Some((1, 1)));
        drop(pool);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod cov_tests_w2b {
    use super::*;
    use super::tests::make_prand_store;
    use super::super::cpu_expert::{CpuDiag, CpuExpert, DoneProbe};
    use super::super::expert_prefetch::{DualOutcome, PredRoute, PrefetchOverlay, ProbeAcc, PREFETCH_P};

    /// Probe that never reports a window done: with no armed window the CPU pool is idle (`armed == 0`).
    struct NeverDone;
    impl DoneProbe for NeverDone {
        fn done_seq(&self, _parity: usize) -> u32 {
            0
        }
    }

    fn w2b_gpu(name: &str) -> laiath_kernels::gpu::GpuDevice {
        laiath_kernels::gpu::GpuDevice::init()
            .unwrap_or_else(|e| panic!("{name}: GPU init failed (cov tests never skip): {e:?}"))
    }

    fn w2b_dev(bytes: &[u8]) -> *mut u8 {
        let p = laiath_kernels::gpu::raw_malloc_device_only(bytes.len());
        assert!(!p.is_null());
        assert_eq!(laiath_kernels::gpu::raw_memcpy_h2d(p, bytes.as_ptr(), bytes.len()), 0);
        p
    }

    fn w2b_i32(v: &[i32]) -> *mut u8 {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        w2b_dev(&b)
    }

    fn w2b_f32(v: &[f32]) -> *mut u8 {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        w2b_dev(&b)
    }

    /// Overwrite the device bytes at `dst`.
    fn w2b_put(dst: *mut u8, bytes: &[u8]) {
        assert_eq!(laiath_kernels::gpu::raw_memcpy_h2d(dst, bytes.as_ptr(), bytes.len()), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20a2_no_table_prefetch_entry_points_are_inert() {
        let dir = std::env::temp_dir().join(format!("hp_w2b_{}_notable", std::process::id()));
        let mut pool = HostSoaPool::new(dir, 1, 4, 1.0);
        // every table entry point returns its documented "no table" value (value fixed by construction)
        assert_eq!(pool.cpu_export_ranges(), (0, 0, 0, 0));
        assert!(!pool.tier_copy_in_flight());
        assert!(!pool.table_prefetch_predict(std::ptr::null(), std::ptr::null(), None, 1, 4, 8, 2));
        assert_eq!(pool.table_pred_route(true, 1, true), PredRoute::None);
        assert!(pool.table_pred_handout(1, 4, 2).unwrap().is_none());
        let fb = DualOutcome::<PredRow>::Fallback { reason: "handout", detail: "none".to_string() };
        assert!(!pool.table_pred_commit(0, PredRoute::DualBf16in, &fb));
        assert!(!pool.table_prefetch_stage(0, 1, 2, true));
        pool.table_prefetch_patch(1, 2, std::ptr::null(), true);
        pool.table_probe_observe(0, 2, 2, std::ptr::null(), false);
        // set_cpu_expert installs the guard even without a table
        pool.set_cpu_expert(Arc::new(CpuExpert::new(Arc::new(NeverDone), false, CpuDiag::None)));
        assert!(pool.cpu.is_some());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20a2_evict_skip_counter_and_warm_seed() {
        let _g = w2b_gpu("wp20a2_evict_skip_counter_and_warm_seed");
        let dir = make_prand_store("w2b_warm", 1, 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 4.0);
        // stats off: the recorder is a no-op
        pool.record_evict_thread_skipped();
        assert!(pool.stats.is_none());
        pool.stats = Some(PoolStats::new());
        pool.record_evict_thread_skipped();
        pool.record_evict_thread_skipped();
        assert_eq!(pool.stats.as_ref().unwrap().evict_thread_skipped, 2);
        // warm_seed fetches every hottest expert into the pool
        pool.warm_seed(0, &[1, 3]).unwrap();
        assert!(pool.contains(0, 1) && pool.contains(0, 3) && !pool.contains(0, 0));
        // a layer with no store file errors out of the fetch loop
        assert!(pool.warm_seed(5, &[0]).is_err(), "missing layer must error");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20a2_partial_fetch_reuses_freed_prefetch_slot() {
        let _g = w2b_gpu("wp20a2_partial_fetch_reuses_freed_prefetch_slot");
        let dir = make_prand_store("w2b_reuse", 1, 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 4.0);
        super::tests::add_prefetch_reserve(&mut pool, 1);
        pool.begin_batch();
        let si = pool.get_or_fetch_partial(0, 2).unwrap().expect("reserve slot");
        let old_ptr = pool.slots[si].as_ref().unwrap().data;
        // hand the slot back to the reserve with its buffer still attached (as a discarded candidate leaves it)
        pool.key_to_slot.remove(&(0, 2));
        pool.prefetch_free_list.lock().unwrap().push_back(si);
        let si2 = pool.get_or_fetch_partial(0, 3).unwrap().expect("reused reserve slot");
        assert_eq!(si2, si);
        // reuse branch: the buffer is kept, only the key changes
        assert_eq!(pool.slots[si2].as_ref().unwrap().data, old_ptr);
        assert_eq!(pool.slots[si2].as_ref().unwrap().expert_idx, 3);
        assert!(pool.key_to_slot.contains_key(&(0, 3)) && !pool.key_to_slot.contains_key(&(0, 2)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20a2_table_pipeline_maintain_predict_stage_patch_probe() {
        let _g = w2b_gpu("wp20a2_table_pipeline_maintain_predict_stage_patch_probe");
        let (nl, ne, n1, hidden) = (3usize, 16usize, 16usize, 256usize);
        let dir = make_prand_store("w2b_pipe", nl, ne);
        let s = expert_ssd_store::open_combined(&dir, 0).unwrap().1.padded_block_len as usize;
        let slab = raw_malloc_device_only(n1 * s);
        assert!(!slab.is_null());
        let n2 = nl * ne - n1 + 4;
        let b = TierBudget { vram_slots: n1, host_slots_max: n2, host_budget_bytes: n2 * s,
                             host_shrunk: false, coverage_full: true, kv_budget: 0 };
        let mut pool = HostSoaPool::new_tiered(
            dir.clone(), nl, ne, &b, slab, Box::new(SyclTierIo::new()), Box::new(PinnedHostAlloc::new()),
        ).unwrap();
        let opts = TableInitOpts {
            env_enabled: true, weights_dtype_ok: true, mtp_moe: "resident", host_budget_ok: true,
            coverage_full: true, host_slots: n2, maint_every: 4,
        };
        assert_eq!(pool.init_table(&opts), TableMode::On);
        // local overlay + probe instance (no process global is touched: same shape as expert_prefetch_fold_request_end_only)
        pool.table.as_mut().unwrap().overlay = Some(PrefetchOverlay::try_new(PREFETCH_P, s).expect("overlay"));
        {
            let dt = pool.table.as_ref().unwrap();
            let (lo, hi, rlo, rhi) = pool.cpu_export_ranges();
            assert_eq!((lo, hi), (dt.vram_lo, dt.vram_hi));
            assert!(hi > lo);
            assert_eq!(rhi - rlo, (2 * PREFETCH_P * s) as u64, "staging ring spans 2P slots");
        }

        // maintenance with the CPU-expert guard installed (idle: no window armed)
        pool.set_cpu_expert(Arc::new(CpuExpert::new(Arc::new(NeverDone), false, CpuDiag::None)));
        let hot = w2b_i32(&[0, 1]);
        pool.table_resolve(0, hot as *const i32, 2, None).unwrap();
        pool.table_maintain(0).unwrap();
        assert!(!pool.tier_copy_in_flight(), "no maintenance H2D was submitted");
        assert_eq!(pool.table.as_ref().unwrap().last_layer, Some(0));

        // predictor launch with a live overlay and no probe; zero inputs -> zero logits
        // The predictor top-k kernel serves the router shapes only (n in {144,192,256}, k=8:
        // laiath_top_k_softmax_batched), so the predictor call uses n=256, k=8, independent of the pool's ne.
        let (pred_ne, pred_k) = (256usize, 8usize);
        let gate_inp = w2b_f32(&vec![0.0f32; pred_ne * hidden]);
        let router_in = w2b_f32(&vec![0.0f32; hidden]);
        assert!(pool.table_prefetch_predict(gate_inp as *const f32, router_in as *const f32, None, 1, pred_ne, hidden, pred_k));
        assert!(pool.table.as_ref().unwrap().pred_last.is_some());

        // route decisions (pure fn pred_route is the oracle)
        assert_eq!(pool.table_pred_route(true, 1, true), PredRoute::DualBf16in);
        assert_eq!(pool.table_pred_route(true, 1, false), PredRoute::Legacy);
        assert_eq!(pool.table_pred_route(true, 4, true), PredRoute::DualBatched);
        assert_eq!(pool.table_pred_route(false, 1, true), PredRoute::None);

        // hand-out a predictor row, write host-resident predictions (layer 1 experts 8, 9), commit it as Dual
        let row = pool.table_pred_handout(1, ne, 2).unwrap().expect("table is on");
        assert!(!row.0.is_null() && !row.1.is_null() && !row.2.is_null());
        w2b_put(row.0 as *mut u8, &vec![0u8; ne * 4]);
        w2b_put(row.1 as *mut u8, &[8i32, 9].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        w2b_put(row.2 as *mut u8, &[0.5f32, 0.5].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        assert!(pool.table_pred_commit(0, PredRoute::DualBf16in, &DualOutcome::Dual(row)));
        assert_eq!(pool.table.as_ref().unwrap().pred_last, Some((row.1 as *const i32, row.2 as *const f32)));

        // stage layer 1 from that prediction, then resolve layer 1 and patch the staged keys in
        assert!(pool.table_prefetch_stage(0, 1, 2, true));
        assert_eq!(PrefetchOverlay::drain(), 0);
        let tk = w2b_i32(&[8, 9]);
        pool.table_resolve(1, tk as *const i32, 2, None).unwrap();
        let read_p0 = |pool: &HostSoaPool| {
            let dt = pool.table.as_ref().unwrap();
            let mut v = vec![0u64; 2];
            assert_eq!(laiath_kernels::gpu::raw_memcpy_d2h(v.as_mut_ptr() as *mut u8, dt.ptrs as *const u8, 16), 0);
            v
        };
        let before = read_p0(&pool);
        pool.table_prefetch_patch(1, 2, tk as *const i32, true);
        assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() }, 0);
        let after = read_p0(&pool);
        let (_, _, rlo, rhi) = pool.cpu_export_ranges();
        assert!(after.iter().any(|&p| p >= rlo && p < rhi), "staged host keys must be re-pointed into the ring: {before:x?} -> {after:x?}");

        // probe: the second observe sees a previous timestamp (dt_us) and the predicted next-layer rows
        pool.table.as_mut().unwrap().probe = Some(ProbeAcc::new());
        pool.table_probe_observe(1, 2, 2, tk as *const i32, true);
        assert!(pool.table.as_ref().unwrap().probe_last.is_some());
        pool.table_probe_observe(1, 2, 2, tk as *const i32, true);
        assert!(pool.table.as_ref().unwrap().probe_last.is_some());

        // a fallback outcome clears pred_last and latches the overlay off
        let fb = DualOutcome::<PredRow>::Fallback { reason: "handout", detail: "injected".to_string() };
        assert!(!pool.table_pred_commit(1, PredRoute::DualBf16in, &fb));
        let dt = pool.table.as_ref().unwrap();
        assert!(dt.pred_last.is_none());
        assert!(!dt.overlay.as_ref().unwrap().live());
        assert!(!pool.table_prefetch_stage(0, 1, 2, true));

        drop(pool);
        for (p, n) in [(hot, 8), (tk, 8), (gate_inp, ne * hidden * 4), (router_in, hidden * 4)] {
            laiath_kernels::gpu::raw_free_tracked(p, n);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// WP-S1q91 (plan 45 C7): the serial-fallback guard is wired in `table_maintain_pre_inner`. Control arm (no flag)
    /// takes the overlapped `pre` (pending post); the SMOE and prefetch-overlay arms run the serial step (no `pre`).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn maint_overlap_guard_wiring() {
        let _g = w2b_gpu("maint_overlap_guard_wiring");
        let (nl, ne, n1) = (3usize, 16usize, 16usize);
        for arm in ["control", "smoe", "prefetch"] {
            let dir = make_prand_store(&format!("w2b_guard_{arm}"), nl, ne);
            let s = expert_ssd_store::open_combined(&dir, 0).unwrap().1.padded_block_len as usize;
            let slab = raw_malloc_device_only(n1 * s);
            assert!(!slab.is_null());
            let n2 = nl * ne - n1 + 4;
            let b = TierBudget { vram_slots: n1, host_slots_max: n2, host_budget_bytes: n2 * s,
                                 host_shrunk: false, coverage_full: true, kv_budget: 0 };
            let mut pool = HostSoaPool::new_tiered(
                dir.clone(), nl, ne, &b, slab, Box::new(SyclTierIo::new()), Box::new(PinnedHostAlloc::new()),
            ).unwrap();
            let opts = TableInitOpts {
                env_enabled: true, weights_dtype_ok: true, mtp_moe: "resident", host_budget_ok: true,
                coverage_full: true, host_slots: n2, maint_every: 4,
            };
            assert_eq!(pool.init_table(&opts), TableMode::On);
            match arm {
                "smoe" => pool.set_q4e_smoe(true),
                "prefetch" => {
                    pool.table.as_mut().unwrap().overlay =
                        Some(PrefetchOverlay::try_new(PREFETCH_P, s).expect("overlay"));
                }
                _ => {}
            }
            pool.table_maintain_pre(0).unwrap();
            if arm == "control" {
                assert_eq!(pool.maint_post_counts().0, 1, "control: no flag runs the overlapped pre");
                assert!(pool.maint_post_pending(), "control: a post is owed after pre");
                pool.table_maintain_flush().unwrap();
                assert!(!pool.maint_post_pending(), "control: flush consumes the pending post");
            } else {
                assert_eq!(pool.maint_post_counts(), (0, 0, 0, 0), "{arm}: guard must take the serial step");
                assert!(!pool.maint_post_pending(), "{arm}: no pending post on the serial step");
            }
            drop(pool);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;
    use super::tests::{add_prefetch_reserve, expected_block, make_prand_store};
    use super::super::expert_prefetch::{DualOutcome, PredRoute, PrefetchOverlay, ProbeAcc, PREFETCH_P};

    fn w3d_gpu(name: &str) -> laiath_kernels::gpu::GpuDevice {
        laiath_kernels::gpu::GpuDevice::init()
            .unwrap_or_else(|e| panic!("{name}: GPU init failed (cov tests never skip): {e:?}"))
    }

    fn w3d_nodir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("hp_w3d_{}_{}", std::process::id(), name))
    }

    fn w3d_close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-5 * b.abs().max(1.0)
    }

    fn w3d_dev(bytes: &[u8]) -> *mut u8 {
        let p = laiath_kernels::gpu::raw_malloc_device_only(bytes.len());
        assert!(!p.is_null());
        assert_eq!(laiath_kernels::gpu::raw_memcpy_h2d(p, bytes.as_ptr(), bytes.len()), 0);
        p
    }

    fn w3d_i32(v: &[i32]) -> *mut u8 {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        w3d_dev(&b)
    }

    fn w3d_f32(v: &[f32]) -> *mut u8 {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        w3d_dev(&b)
    }

    /// Read the first padded block of the slot holding `(layer, e)` back from the device.
    fn w3d_read_slot(pool: &HostSoaPool, layer: usize, e: usize) -> Vec<u8> {
        let si = pool.key_to_slot[&(layer, e)];
        let slot = pool.slots[si].as_ref().unwrap();
        let n = pool.open_files[&layer].1.padded_block_len as usize;
        let mut v = vec![0u8; n];
        assert_eq!(laiath_kernels::gpu::raw_memcpy_d2h(v.as_mut_ptr(), slot.data as *const u8, n), 0);
        v
    }

    /// Host-side read of a non-tiered (shared USM) slot. A device readback (`w3d_read_slot`) would migrate the shared
    /// pages to VRAM on a dGPU, and a later `read()` into the reused slot then fails with EFAULT.
    fn w3d_read_shared_slot(pool: &HostSoaPool, layer: usize, e: usize) -> Vec<u8> {
        let si = pool.key_to_slot[&(layer, e)];
        let slot = pool.slots[si].as_ref().unwrap();
        let n = pool.open_files[&layer].1.padded_block_len as usize;
        assert!(n <= slot.data_len);
        // SAFETY: the slot owns `data_len` bytes of shared USM; this test is the only user of the pool.
        unsafe { std::slice::from_raw_parts(slot.data as *const u8, n) }.to_vec()
    }

    /// Tiered pool over a fresh pseudo-random store: `n1` VRAM slots, `nl*ne - n1 + 4` host slots.
    fn w3d_tiered(name: &str, nl: usize, ne: usize, n1: usize) -> (HostSoaPool, PathBuf, usize) {
        let dir = make_prand_store(name, nl, ne);
        let s = expert_ssd_store::open_combined(&dir, 0).unwrap().1.padded_block_len as usize;
        let slab = raw_malloc_device_only(n1 * s);
        assert!(!slab.is_null());
        let n2 = nl * ne - n1 + 4;
        let b = TierBudget { vram_slots: n1, host_slots_max: n2, host_budget_bytes: n2 * s,
                             host_shrunk: false, coverage_full: true, kv_budget: 0 };
        let pool = HostSoaPool::new_tiered(
            dir.clone(), nl, ne, &b, slab, Box::new(SyclTierIo::new()), Box::new(PinnedHostAlloc::new()),
        ).unwrap();
        (pool, dir, s)
    }

    fn w3d_opts(host_slots: usize) -> TableInitOpts {
        TableInitOpts {
            env_enabled: true, weights_dtype_ok: true, mtp_moe: "resident", host_budget_ok: true,
            coverage_full: true, host_slots, maint_every: 4,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28d_substitute_scan_histograms_bucket_each_alpha_and_rank() {
        let mut st = PoolStats::new();
        st.cur_miss_rank = 3;
        // (rank, alpha) with alpha_miss == alpha_sub == alpha: one bucket per band, ranks in all four bands
        for (rank, a) in [(12usize, 0.1f32), (16, 0.2), (24, 0.3), (30, 0.4), (5, 0.6), (5, 0.9), (5, 1.5), (5, 5.0)] {
            st.record_substitute_scan(true, rank, a, a);
        }
        assert_eq!((st.sub_scan_total, st.sub_scan_with_sub), (8, 8));
        assert_eq!(st.sub_rank_hist, [5, 1, 1, 1]);
        assert_eq!(st.sub_alpha_hist, [1; 8]);
        assert_eq!(st.sub_alpha_miss_hist, [1; 8]);
        assert_eq!(st.sub_alpha_sub_hist, [1; 8]);
        assert_eq!(st.sub_qualify_by_rank[2], 8);
        assert_eq!(st.sub_qualify_a25_by_rank[2], 2, "only 0.1 and 0.2 are <= 0.25");
        // non-finite and negative alphas are ignored by the buckets but the scan is still counted
        st.record_substitute_scan(true, 1, f32::NAN, -1.0);
        assert_eq!(st.sub_alpha_hist, [1; 8]);
        assert_eq!(st.sub_alpha_miss_hist, [1; 8]);
        assert_eq!(st.sub_alpha_sub_hist, [1; 8]);
        assert_eq!((st.sub_scan_total, st.sub_scan_with_sub), (9, 9));
        assert_eq!(st.sub_qualify_by_rank[2], 9);
        // ranks outside 1..=8 are not tracked per rank; a not-found scan only bumps the total
        st.cur_miss_rank = 9;
        st.record_substitute_scan(true, 1, 0.1, 0.1);
        st.cur_miss_rank = 0;
        st.record_substitute_scan(true, 1, 0.1, 0.1);
        st.record_substitute_scan(false, 0, 0.0, 0.0);
        assert_eq!(st.sub_qualify_by_rank.iter().sum::<u64>(), 9);
        assert_eq!((st.sub_scan_total, st.sub_scan_with_sub), (12, 11));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28d_scan_substitute_none_and_found_arms() {
        let mut pool = HostSoaPool::new(w3d_nodir("scan"), 1, 8, 1.0);
        pool.stats = None;
        assert!(pool.scan_substitute(0, 0).is_none(), "no stats -> no scan");
        pool.stats = Some(PoolStats::new());
        let idx16: Vec<usize> = (0..16).collect();
        let raw16: Vec<f32> = (0..16).map(|i| 8.0 - 0.5 * i as f32).collect();
        // empty top-64 context
        pool.set_topk_context(&[0, 1], &[0.5, 0.5], &[], &[], 1);
        assert!(pool.scan_substitute(0, 0).is_none());
        // n_used == 0 (no top-k indices)
        pool.set_topk_context(&[], &[], &idx16, &raw16, 1);
        assert!(pool.scan_substitute(0, 0).is_none());
        // miss expert absent from the top-64 list
        pool.set_topk_context(&[0, 1], &[0.5, 0.5], &idx16, &raw16, 1);
        assert!(pool.scan_substitute(0, 100).is_none());
        // non-finite miss logit
        let mut raw = raw16.clone();
        raw[0] = f32::NAN;
        pool.set_topk_context(&[0, 1], &[0.5, 0.5], &idx16, &raw, 1);
        assert!(pool.scan_substitute(0, 0).is_none());
        // non-finite S_{k+1}
        let mut raw = raw16.clone();
        raw[2] = f32::INFINITY;
        pool.set_topk_context(&[0, 1], &[0.5, 0.5], &idx16, &raw, 1);
        assert!(pool.scan_substitute(0, 0).is_none());
        // found: expert 5 (rank 6) is pool-resident; alphas follow the paper formulas
        pool.key_to_slot.insert((0, 5), 0);
        pool.set_topk_context(&[0, 1], &[0.5, 0.5], &idx16, &raw16, 1);
        let (rank, am, asub) = pool.scan_substitute(0, 0).expect("resident substitute");
        assert_eq!(rank, 6);
        assert!(w3d_close(am, 1.0f32.exp() - 1.0), "alpha_miss {am}");
        assert!(w3d_close(asub, 1.0 - (-1.5f32).exp()), "alpha_sub {asub}");
        // S_{k+1} == 0 -> both alphas saturate at 1e9
        let mut raw = raw16.clone();
        raw[2] = 0.0;
        pool.set_topk_context(&[0, 1], &[0.5, 0.5], &idx16, &raw, 1);
        assert_eq!(pool.scan_substitute(0, 0), Some((6, 1e9, 1e9)));
        // non-finite substitute logit is skipped and nothing else is resident
        let mut raw = raw16.clone();
        raw[5] = f32::NAN;
        pool.set_topk_context(&[0, 1], &[0.5, 0.5], &idx16, &raw, 1);
        assert!(pool.scan_substitute(0, 0).is_none());
        // wide context (> 16 per token): stride 64, token 0
        let idx70: Vec<usize> = (0..70).collect();
        let raw70: Vec<f32> = (0..70).map(|i| 10.0 - 0.1 * i as f32).collect();
        pool.key_to_slot.clear();
        pool.key_to_slot.insert((0, 40), 0);
        pool.set_topk_context(&[0, 1], &[0.5, 0.5], &idx70, &raw70, 1);
        let (rank, am, asub) = pool.scan_substitute(0, 0).expect("stride-64 substitute");
        assert_eq!(rank, 41);
        assert!(w3d_close(am, (raw70[0] - raw70[2]).exp() - 1.0));
        assert!(w3d_close(asub, 1.0 - (-(raw70[2] - raw70[40])).exp()));
        // stride 64, token 1 (miss at flat index 66; the scan window is cut at the list end)
        pool.key_to_slot.clear();
        pool.key_to_slot.insert((0, 68), 0);
        let (rank, am, asub) = pool.scan_substitute(0, 66).expect("token-1 substitute");
        assert_eq!(rank, 68 % 64 + 1);
        assert_eq!(am, 0.0, "the miss is its own S_k+1 -> zero logit gap");
        assert!(w3d_close(asub, 1.0 - (-(raw70[66] - raw70[68])).exp()));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28d_begin_batch_periodic_logs_and_counters() {
        let mut pool = HostSoaPool::new(w3d_nodir("bb"), 1, 4, 1.0);
        let mut st = PoolStats::new();
        st.log_every = 1;
        st.call_attempts = 1;
        pool.stats = Some(st);
        // make every optional log section non-empty (process-wide counters only grow: no absolute asserts)
        FALLBACK_SCORE_NANOS.fetch_add(2000, Ordering::Relaxed);
        FALLBACK_SCORE_CALLS.fetch_add(2, Ordering::Relaxed);
        record_main_lock_wait(500);
        record_prefetch_lock_wait(500);
        record_full_miss_read(7);
        record_candidate_complete_read(9);
        record_prefetch_first_read(11);
        assert!(fallback_score_stats().1 >= 2);
        // 11999 -> 12000 also takes the always-on periodic disk-I/O log
        pool.total_fetches = 11999;
        pool.begin_batch();
        assert_eq!((pool.total_fetches, pool.batch_tick), (12000, 1));
        let st = pool.stats.as_ref().unwrap();
        assert_eq!(st.call_attempts, 1);
        // a stats period that does not divide call_attempts logs nothing and changes nothing
        pool.stats.as_mut().unwrap().log_every = 3;
        pool.begin_batch();
        assert_eq!((pool.total_fetches, pool.batch_tick), (12001, 2));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28d_partial_arms_missing_store_and_nothing_evictable() {
        // no store: with a free prefetch slot the layer open fails; claim_partial returns None
        let mut pool = HostSoaPool::new(w3d_nodir("part_nostore"), 1, 4, 1.0);
        add_prefetch_reserve(&mut pool, 1);
        assert!(pool.get_or_fetch_partial(0, 1).is_err(), "missing layer file must error");
        assert!(pool.claim_partial(0, 1).is_none());
        // reserve configured but empty and nothing Occupied in the reserve range: give up this round
        pool.prefetch_free_list.lock().unwrap().clear();
        assert!(pool.get_or_fetch_partial(0, 2).unwrap().is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28d_partial_and_claim_partial_evict_from_main_pool() {
        let _g = w3d_gpu("wp28d_partial_and_claim_partial_evict_from_main_pool");
        let dir = make_prand_store("w3d_part", 1, 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 0.5); // capacity 2
        // no prefetch reserve: partial fetches evict from the main range
        pool.prefetch_reserve_capacity = 0;
        pool.prefetch_free_list.lock().unwrap().clear();
        pool.begin_batch();
        pool.get_or_fetch_all(0, 0).unwrap();
        pool.get_or_fetch_all(0, 1).unwrap();
        pool.begin_batch(); // both are now older than this batch
        let si = pool.get_or_fetch_partial(0, 2).unwrap().expect("evicted an occupied slot");
        assert_eq!(pool.slots[si].as_ref().unwrap().state, SlotState::Candidate);
        assert!(pool.contains(0, 2));
        assert_eq!(pool.key_to_slot.len(), 2, "one of the two residents was evicted");
        // present key: nothing to do on either entry point
        assert!(pool.get_or_fetch_partial(0, 2).unwrap().is_none());
        assert!(pool.claim_partial(0, 2).is_none());
        // claim_partial evicts the other resident and hands out a Pending prefetch read job
        let job = pool.claim_partial(0, 3).expect("claim evicts the second resident");
        assert_eq!((job.layer, job.expert_idx, job.range.start), (0, 3, 0));
        assert!(matches!(job.kind, ReadKind::PrefetchFirst));
        assert_eq!(pool.slots[job.slot].as_ref().unwrap().state, SlotState::Pending);
        // only a Candidate and a Pending slot remain: nothing evictable
        assert!(pool.claim_partial(0, 0).is_none());
        assert!(pool.get_or_fetch_partial(0, 0).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28d_fetch_all_candidate_promotion_stats_and_pending() {
        let _g = w3d_gpu("wp28d_fetch_all_candidate_promotion_stats_and_pending");
        let dir = make_prand_store("w3d_cand", 1, 4);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 4, 1.0);
        add_prefetch_reserve(&mut pool, 1);
        pool.begin_batch();
        // partial_frac < 1: promotion reads the missing tail
        pool.partial_frac = 0.667;
        let si = pool.get_or_fetch_partial(0, 1).unwrap().expect("reserve slot");
        assert_eq!(pool.slots[si].as_ref().unwrap().state, SlotState::Candidate);
        pool.get_or_fetch_all(0, 1).unwrap();
        assert_eq!(pool.slots[si].as_ref().unwrap().state, SlotState::Occupied);
        assert_eq!(w3d_read_shared_slot(&pool, 0, 1), expected_block(&dir, 0, 1));
        // partial_frac == 1: the candidate already holds the whole block, promotion skips the read
        pool.begin_batch();
        pool.partial_frac = 1.0;
        let si2 = pool.get_or_fetch_partial(0, 2).unwrap().expect("reserve slot reused after eviction");
        assert_eq!(pool.slots[si2].as_ref().unwrap().state, SlotState::Candidate);
        pool.get_or_fetch_all(0, 2).unwrap();
        assert_eq!(pool.slots[si2].as_ref().unwrap().state, SlotState::Occupied);
        assert_eq!(w3d_read_shared_slot(&pool, 0, 2), expected_block(&dir, 0, 2));
        // miss with stats and a resident substitute: expert 3 misses, expert 2 (top-16 rank 3) is resident
        pool.stats = Some(PoolStats::new());
        pool.set_topk_context(&[3], &[1.0], &[3, 0, 2, 1], &[2.0, 1.5, 1.0, 0.5], 1);
        pool.get_or_fetch_all(0, 3).unwrap();
        let st = pool.stats.as_ref().unwrap();
        assert_eq!((st.sub_scan_total, st.sub_scan_with_sub), (1, 1));
        assert_eq!(st.sub_rank_hist, [1, 0, 0, 0]);
        // miss without a substitute context only bumps the scan total
        pool.set_topk_context(&[], &[], &[], &[], 1);
        pool.get_or_fetch_all(0, 0).unwrap();
        let st = pool.stats.as_ref().unwrap();
        assert_eq!((st.sub_scan_total, st.sub_scan_with_sub), (2, 1));
        // a Pending slot is never waited on under the pool lock
        let pi = pool.key_to_slot[&(0, 2)];
        pool.slots[pi].as_mut().unwrap().state = SlotState::Pending;
        let e = pool.get_or_fetch_all(0, 2).err().expect("pending slot must error");
        assert!(e.to_string().contains("pending slot in locked path"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28d_fetch_tiered_pending_error_exhaustion_and_host_promotion() {
        let _g = w3d_gpu("wp28d_fetch_tiered_pending_error_exhaustion_and_host_promotion");
        let (mut pool, dir, _s) = w3d_tiered("w3d_tier", 1, 8, 2);
        pool.stats = Some(PoolStats::new());
        // a failed tier-copy wait is reported by the next fetch, once
        pool.tiers.as_mut().unwrap().pending_error = Some("boom".to_string());
        let e = pool.get_or_fetch_all(0, 0).err().expect("pending tier error surfaces");
        assert!(e.to_string().contains("tier copy wait failed in begin_batch: boom"), "{e}");
        assert!(pool.tiers.as_ref().unwrap().pending_error.is_none());
        pool.begin_batch();
        pool.get_or_fetch_all(0, 0).unwrap();
        pool.get_or_fetch_all(0, 1).unwrap();
        // both VRAM slots were touched this batch: no victim exists
        let e = pool.get_or_fetch_all(0, 2).err().expect("capacity exhausted");
        assert!(e.to_string().contains("too small"), "{e}");
        assert_eq!(pool.stats.as_ref().unwrap().fallback_evict_triggers, 1);
        assert_eq!(pool.tiers.as_ref().unwrap().evict_scans, 1);
        // next batch: expert 2 evicts one of the older residents into the host tier
        pool.begin_batch();
        pool.get_or_fetch_all(0, 2).unwrap();
        assert_eq!(pool.stats.as_ref().unwrap().fallback_evict_triggers, 2);
        let v = if pool.contains(0, 0) { 1 } else { 0 };
        assert!(!pool.contains(0, v) && pool.contains(0, 2));
        // the demoted expert comes back from the host tier; its demotion D2H of this batch is waited on once
        pool.get_or_fetch_all(0, v).unwrap();
        assert_eq!(pool.tiers.as_ref().unwrap().sync_waits, 1);
        assert_eq!(pool.tiers.as_ref().unwrap().host.counters.ssd_reads, 3);
        // the 500th batch logs the tier stats
        pool.total_fetches = 499;
        pool.begin_batch();
        assert_eq!(pool.total_fetches, 500);
        for e in [v, 2] {
            assert_eq!(w3d_read_slot(&pool, 0, e), expected_block(&dir, 0, e), "expert {e} bytes");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28d_init_table_off_reasons_and_failed_fill_recovers() {
        let _g = w3d_gpu("wp28d_init_table_off_reasons_and_failed_fill_recovers");
        // an untiered pool never builds a table
        let mut plain = HostSoaPool::new(w3d_nodir("table_plain"), 1, 4, 1.0);
        assert_eq!(plain.init_table(&w3d_opts(0)), TableMode::Off("coverage"));
        let (nl, ne, n1) = (3usize, 16usize, 16usize);
        let (mut pool, dir, _s) = w3d_tiered("w3d_off", nl, ne, n1);
        let n2 = nl * ne - n1 + 4;
        let mut o = w3d_opts(n2);
        o.env_enabled = false;
        assert_eq!(pool.init_table(&o), TableMode::Off("env"));
        let mut o = w3d_opts(n2);
        o.weights_dtype_ok = false;
        assert_eq!(pool.init_table(&o), TableMode::Off("dtype"));
        let mut o = w3d_opts(n2);
        o.mtp_moe = "bogus";
        assert_eq!(pool.init_table(&o), TableMode::Off("mtp"));
        let mut o = w3d_opts(n2);
        o.host_budget_ok = false;
        assert_eq!(pool.init_table(&o), TableMode::Off("host_budget"));
        let mut o = w3d_opts(n2);
        o.coverage_full = false;
        assert_ne!(pool.init_table(&o), TableMode::On);
        assert!(pool.table.is_none());
        // too few host slots claimed: the fill errors out, device buffers are released, the pool stays table-less
        assert_ne!(pool.init_table(&w3d_opts(0)), TableMode::On);
        assert!(pool.table.is_none());
        // ... and the same pool can still activate the table afterwards (the failed attempt released its staging slots)
        assert_eq!(pool.init_table(&w3d_opts(n2)), TableMode::On);
        assert!(pool.table.is_some());
        drop(pool);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28d_table_seed_maintain_and_fetch_guard() {
        let _g = w3d_gpu("wp28d_table_seed_maintain_and_fetch_guard");
        let (nl, ne, n1) = (3usize, 16usize, 16usize);
        let (mut pool, dir, _s) = w3d_tiered("w3d_seed", nl, ne, n1);
        let n2 = nl * ne - n1 + 4;
        assert_eq!(pool.init_table(&w3d_opts(n2)), TableMode::On);
        let keys = nl * ne;
        // a heat vector of the wrong length is rejected before anything is consumed
        let e = pool.table_seed_from_heat(&[0u64; 3], 0, 4).err().expect("length mismatch");
        assert!(e.to_string().contains(&format!("table seed: heat len 3 != {keys}")), "{e}");
        // heat on host-resident keys is consumed (seed_heat_seen) and seeds maintenance
        let mut heat = vec![0u64; keys];
        for h in &mut heat[20..28] {
            *h = 7;
        }
        pool.table_seed_from_heat(&heat, 0, 4).unwrap();
        assert_eq!(pool.table.as_ref().unwrap().seed_heat_seen, heat);
        // the same cumulative heat again adds no delta: nothing is queued
        let (queued, _) = pool.table_seed_from_heat(&heat, 0, 4).unwrap();
        assert_eq!(queued, 0);
        // maintenance: the first call of a forward steps, a later layer of the same forward does not
        let hot = w3d_i32(&[0, 1]);
        pool.table_resolve(0, hot as *const i32, 2, None).unwrap();
        {
            let dt = pool.table.as_mut().unwrap();
            dt.maint_every = 1; // every step is a scan step
            dt.verify = true; // shadow check after each synced step
        }
        pool.table_maintain(0).unwrap();
        let steps = pool.table.as_ref().unwrap().maint.counters().steps;
        pool.table_maintain(1).unwrap();
        assert_eq!(pool.table.as_ref().unwrap().maint.counters().steps, steps, "same forward: no step");
        assert_eq!(pool.table.as_ref().unwrap().last_layer, Some(1));
        pool.table_maintain(0).unwrap(); // layer index went back: a new forward
        assert!(pool.table.as_ref().unwrap().maint.counters().steps > steps);
        assert_eq!(pool.table.as_ref().unwrap().shadow_mismatch, 0, "device table equals the host state machine");
        // table mode owns every slot: the per-layer fetch is refused
        let e = pool.get_or_fetch_all(0, 3).err().expect("table mode refuses per-layer fetch");
        assert!(e.to_string().contains("table mode: per-layer expert fetch is unavailable"), "{e}");
        drop(pool);
        laiath_kernels::gpu::raw_free_tracked(hot, 8);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28d_table_prefetch_patch_verify_fold_and_probe_arms() {
        let _g = w3d_gpu("wp28d_table_prefetch_patch_verify_fold_and_probe_arms");
        let (nl, ne, n1, hidden) = (3usize, 16usize, 16usize, 256usize);
        let (mut pool, dir, s) = w3d_tiered("w3d_pf", nl, ne, n1);
        let n2 = nl * ne - n1 + 4;
        assert_eq!(pool.init_table(&w3d_opts(n2)), TableMode::On);
        pool.table.as_mut().unwrap().overlay = Some(PrefetchOverlay::try_new(PREFETCH_P, s).expect("overlay"));
        let hot = w3d_i32(&[0, 1]);
        pool.table_resolve(0, hot as *const i32, 2, None).unwrap();
        // predictor launch, hand-out and Dual commit of layer 0 (same recipe as the wave-2 pipeline test)
        let (pred_ne, pred_k) = (256usize, 8usize);
        let gate_inp = w3d_f32(&vec![0.0f32; pred_ne * hidden]);
        let router_in = w3d_f32(&vec![0.0f32; hidden]);
        assert!(pool.table_prefetch_predict(gate_inp as *const f32, router_in as *const f32, None, 1, pred_ne, hidden, pred_k));
        let row = pool.table_pred_handout(1, ne, 2).unwrap().expect("table is on");
        let put = |dst: *mut u8, b: &[u8]| assert_eq!(laiath_kernels::gpu::raw_memcpy_h2d(dst, b.as_ptr(), b.len()), 0);
        put(row.0 as *mut u8, &vec![0u8; ne * 4]);
        put(row.1 as *mut u8, &[8i32, 9].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        put(row.2 as *mut u8, &[0.5f32, 0.5].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        assert!(pool.table_pred_commit(0, PredRoute::DualBf16in, &DualOutcome::Dual(row)));
        assert!(pool.table_prefetch_stage(0, 1, 2, true));
        // DA-3: the side-queue staging must land (slots READY) before the main-queue patch reads the tags
        assert_eq!(PrefetchOverlay::drain(), 0);
        let tk = w3d_i32(&[8, 9]);
        pool.table_resolve(1, tk as *const i32, 2, None).unwrap();
        pool.table_prefetch_patch(1, 2, tk as *const i32, true);
        assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() }, 0);

        // DA-4 readback of the patched pointers: all n_total entries are checked, the staged ones are inside the ring
        let (offs, before) = {
            let dt = pool.table.as_ref().unwrap();
            let lp = dt.layer_planes[1];
            (lp.offs[..lp.n_planes].to_vec(), dt.pf_patch_verify)
        };
        pool.table.as_mut().unwrap().patch_verify(1, 2, tk as *const i32, &offs);
        let after = pool.table.as_ref().unwrap().pf_patch_verify;
        assert_eq!(after[0] - before[0], 2, "checked");
        assert!(after[1] - before[1] >= 1, "repointed");
        assert_eq!(after[2] - before[2], 0, "mismatch");

        // request-end fold: no overlay returns early; an empty file map skips every verify candidate; the real map verifies slots
        let files = std::mem::take(&mut pool.open_files);
        {
            let dt = pool.table.as_mut().unwrap();
            let ov = dt.overlay.take();
            let snap = dt.pf_slot_verify;
            dt.prefetch_fold(&files);
            assert_eq!(dt.pf_slot_verify, snap);
            dt.overlay = ov;
            dt.verify = true;
            dt.pf_diag = true;
            dt.prefetch_fold(&HashMap::new());
            assert_eq!(dt.pf_slot_verify, snap, "no layer file -> no candidate verified");
            dt.prefetch_fold(&files);
            assert_eq!(dt.pf_slot_verify[1], 0, "every verified READY slot equals its key's bytes");
        }
        pool.open_files = files;

        // probe: predicted rows are only read back when a layer + 1 exists
        pool.table.as_mut().unwrap().probe = Some(ProbeAcc::new());
        pool.table_probe_observe(2, 2, 2, tk as *const i32, true);
        assert!(pool.table.as_ref().unwrap().probe_last.is_some());
        pool.table_probe_observe(0, 2, 2, tk as *const i32, false);
        assert!(pool.table.as_ref().unwrap().probe_last.is_some());

        drop(pool);
        for (p, n) in [(hot, 8), (tk, 8), (gate_inp, pred_ne * hidden * 4), (router_in, hidden * 4)] {
            laiath_kernels::gpu::raw_free_tracked(p, n);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
