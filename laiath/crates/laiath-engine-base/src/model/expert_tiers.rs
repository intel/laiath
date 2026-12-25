// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Pure (sycl-free) logic of the dGPU 3-tier SMoE expert offload
//! (VRAM slot pool -> pinned host tier -> SSD). Task `10-08-dgpu-smoe-3tier`, WP1.
//! For split GGUF models (qwen4exp) the SSD tier is the shard mmap read by
//! `expert_shard_source::ShardTierIo` (WP8b); `TierCounters::ssd_reads` counts those shard reads.
//!
//! Everything here is unit-testable without a GPU: the budget formulas
//! (`dgpu_tier_budget`, `dgpu_kv_pool_blocks`), the exclusive host tier
//! (`HostTier`: slot map, LFRU/LRU victim choice, pending lists, chunked growth,
//! drain on exhaustion), the `TierIo` / `HostAlloc` abstractions and the
//! `TierCounters` accounting. No `laiath_kernels::gpu` item may be imported.
//!
//! Policy (plan §3.3): exclusive victim cache. Each cached expert lives in
//! exactly one of {VRAM, HOST}; SSD is canonical.

use std::collections::{HashMap, HashSet};

/// `(layer, expert_idx)`.
pub type Key = (usize, usize);

/// Reserve kept free for the OS / other tenants (plan §3.3 `rsv`).
pub const OS_RESERVE_BYTES: usize = 4 << 30;
/// Host tier grows lazily in chunks of this many slots.
pub const CHUNK_SLOTS: usize = 64;
/// Staging headroom slots in the N2 formula (>= max fetches per batch, RT-01).
pub const STG: usize = 32;
/// Pinned chunks are over-allocated by this much so slot 0 can be aligned up.
const ALIGN: usize = 4096;

// ---------------------------------------------------------------------------
// Abstractions over the copy engine / host allocator
// ---------------------------------------------------------------------------

/// Copy engine used by the host tier. Real impl wraps the WP3 FFI; tests use a mock.
pub trait TierIo {
    fn h2d(&mut self, dev: *mut u8, host: *const u8, n: usize) -> anyhow::Result<()>;
    /// D2H `dev -> host_out`, then H2D `host_in -> dev`, ordered.
    fn swap(
        &mut self,
        dev: *mut u8,
        host_out: *mut u8,
        host_in: *const u8,
        n: usize,
    ) -> anyhow::Result<()>;
    /// Blocking wait on all outstanding tier copies.
    fn wait_copies(&mut self) -> anyhow::Result<()>;
}

/// Pinned-host allocator + memory probe.
pub trait HostAlloc {
    fn alloc_chunk(&mut self, bytes: usize) -> Option<*mut u8>;
    fn mem_available(&self) -> Option<u64>;
}

// ---------------------------------------------------------------------------
// Budget (plan §3.2 / §3.3 / §3.8)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TierBudgetInputs {
    pub slot_bytes: usize,
    pub total_experts: usize,
    pub n_experts_per_layer: usize,
    pub pool_fraction: f64,
    pub host_request_bytes: usize,
    pub mem_available: Option<u64>,
    pub host_kv_bytes: usize,
    pub prefill_host_bytes: usize,
    pub os_reserve_bytes: usize,
    pub device_cap: u64,
    /// Live device bytes EXCLUDING the VRAM slab (the slab `N1*S` is subtracted here).
    pub weights_live: u64,
    pub prefill_arena_reserve: u64,
    pub kv_headroom: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierBudget {
    pub vram_slots: usize,
    pub host_slots_max: usize,
    /// `H` after shrinking (request 0: `N2_min * S`).
    pub host_budget_bytes: usize,
    pub host_shrunk: bool,
    pub coverage_full: bool,
    pub kv_budget: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TierBudgetError {
    VramPoolTooLarge { needed: u64, device_cap: u64 },
    HostBelowMin { host_slots: usize, min_slots: usize },
}

impl std::fmt::Display for TierBudgetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TierBudgetError::VramPoolTooLarge { needed, device_cap } => write!(
                f,
                "moe tiers: VRAM slot pool + weights + prefill arena + KV headroom = {needed} B exceeds device capacity {device_cap} B; lower LAIATH_MOE_SSD_POOL_FRACTION"
            ),
            TierBudgetError::HostBelowMin { host_slots, min_slots } => write!(
                f,
                "moe tiers: host tier fits only {host_slots} slots (< minimum {min_slots}); raise LAIATH_MOE_HOST_TIER_MB or free host MemAvailable"
            ),
        }
    }
}

impl std::error::Error for TierBudgetError {}

/// `LAIATH_MOE_TABLE_SPARE_HOST`: spare host slots of the expert table (None = unset/unparsable = `STG`).
/// Clamped to 0..=2048.
pub fn parse_table_spare_host(v: Option<&str>) -> Option<usize> {
    v.and_then(|s| s.trim().parse::<usize>().ok()).map(|n| n.min(2048))
}

/// Host-slot count of the table for `spare` spare slots: `min(h/s, n_total - n1 + spare)`.
/// Returns `(slots, clamped)`; `clamped` is true when the host byte budget cannot hold `spare` spare slots.
pub fn table_host_slot_count(h: usize, s: usize, n_total: usize, n1: usize, spare: usize) -> (usize, bool) {
    let want = n_total.saturating_sub(n1) + spare;
    let fit = h / s.max(1);
    (fit.min(want), fit < want)
}

pub fn dgpu_tier_budget(i: &TierBudgetInputs) -> Result<TierBudget, TierBudgetError> {
    let env = parse_table_spare_host(std::env::var("LAIATH_MOE_TABLE_SPARE_HOST").ok().as_deref());
    let b = dgpu_tier_budget_spare(i, env.unwrap_or(STG))?;
    if let Some(n) = env {
        let (_, clamp) = table_host_slot_count(
            b.host_budget_bytes,
            i.slot_bytes,
            i.total_experts,
            b.vram_slots,
            n,
        );
        eprintln!(
            "[moe_tiers] table spare_host={n} (default {STG}) host_slots={} clamp={}",
            b.host_slots_max,
            if clamp { "yes" } else { "no" }
        );
    }
    Ok(b)
}

pub fn dgpu_tier_budget_spare(i: &TierBudgetInputs, spare: usize) -> Result<TierBudget, TierBudgetError> {
    let s = i.slot_bytes.max(1);
    let n_total = i.total_experts;
    let n1 = (((n_total as f64) * i.pool_fraction).floor() as usize).max(1);
    let slab = n1 as u64 * s as u64;

    let fixed = slab + i.weights_live + i.prefill_arena_reserve + i.kv_headroom;
    if fixed > i.device_cap {
        return Err(TierBudgetError::VramPoolTooLarge { needed: fixed, device_cap: i.device_cap });
    }
    let kv_budget = i.device_cap - fixed;

    let n2_min = i.n_experts_per_layer + 1;
    let remainder_plus_stg = n_total.saturating_sub(n1) + spare;

    let (h, host_shrunk, n2) = if i.host_request_bytes == 0 {
        (n2_min * s, false, n2_min)
    } else {
        let h = match i.mem_available {
            None => i.host_request_bytes,
            Some(avail) => {
                let sub = i.host_kv_bytes as u64 + i.prefill_host_bytes as u64 + i.os_reserve_bytes as u64;
                let cap_m = avail.saturating_sub(sub) as usize;
                i.host_request_bytes.min(cap_m)
            }
        };
        let n2 = (h / s).min(remainder_plus_stg);
        if n2 < n2_min {
            return Err(TierBudgetError::HostBelowMin { host_slots: n2, min_slots: n2_min });
        }
        (h, h < i.host_request_bytes, n2)
    };
    let n2 = n2.min(remainder_plus_stg.max(n2_min));

    Ok(TierBudget {
        vram_slots: n1,
        host_slots_max: n2,
        host_budget_bytes: h,
        host_shrunk,
        coverage_full: n2 >= remainder_plus_stg,
        kv_budget,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvBound {
    Lower,
    Fill,
    Bonus,
    Upper,
}

impl KvBound {
    pub fn as_str(&self) -> &'static str {
        match self {
            KvBound::Lower => "lower",
            KvBound::Fill => "fill",
            KvBound::Bonus => "bonus",
            KvBound::Upper => "upper",
        }
    }
}

#[derive(Debug, Clone)]
pub struct KvFillInputs {
    pub kv_budget: u64,
    pub gdn_pool_bytes: u64,
    pub fa_per_block_bytes: u64,
    pub lower_blocks: u64,
    pub max_ctx: usize,
    pub page_size: usize,
    pub max_concurrent: usize,
    /// GDN snapshot slots usable beyond the live reservation, i.e. the caller
    /// passes `gdn_slots - reserved_live` (plan §3.8: `upper = (mc + (gdn_slots -
    /// reserved)) * ctx_blocks + 8`).
    pub gdn_snapshot_slots: usize,
    /// Bounded headroom bonus above `lower_blocks` (plan 10-10 §3.2,
    /// `LAIATH_MOE_KV_BONUS_MB << 20`); 0 = exactly resident-equivalent.
    pub bonus_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvFill {
    pub pool_blocks: u64,
    pub fill: u64,
    pub upper: u64,
    pub bonus_blocks: u64,
    pub bound: KvBound,
}

pub fn dgpu_kv_pool_blocks(i: &KvFillInputs) -> KvFill {
    let ctx_blocks = i.max_ctx.div_ceil(i.page_size.max(1)) as u64;
    let fill = i.kv_budget.saturating_sub(i.gdn_pool_bytes) / i.fa_per_block_bytes.max(1);
    let upper = (i.max_concurrent as u64 + i.gdn_snapshot_slots as u64) * ctx_blocks + 8;
    let bonus_blocks = i.bonus_bytes / i.fa_per_block_bytes.max(1);
    // cap = min(upper, lower + bonus); never shrink below `lower`.
    let bonus_cap = i.lower_blocks.saturating_add(bonus_blocks);
    let (pool_blocks, bound) = if fill < i.lower_blocks {
        (i.lower_blocks, KvBound::Lower)
    } else if fill > upper.max(i.lower_blocks) || fill > bonus_cap {
        if bonus_cap < upper {
            (bonus_cap, KvBound::Bonus)
        } else {
            (upper.max(i.lower_blocks), KvBound::Upper)
        }
    } else {
        (fill, KvBound::Fill)
    };
    KvFill { pool_blocks, fill, upper, bonus_blocks, bound }
}

// ---------------------------------------------------------------------------
// Host pinned budget (plan 10-10 §3.4 (c), RT-11)
// ---------------------------------------------------------------------------

/// Headroom kept below the TTM host-wide pinned limit.
pub const TTM_MARGIN_BYTES: u64 = 1 << 30;

#[derive(Debug, Clone)]
pub struct HostBudgetInputs {
    /// Host-tier slots requested (N2).
    pub n2: usize,
    /// Slot size S.
    pub slot_bytes: u64,
    /// Pinned ring HostBuffers (`2 * L_img`).
    pub ring_bytes: u64,
    /// Host KV tier (2 GiB when built).
    pub kv_h_bytes: u64,
    /// `pages_limit * 4096`; `None` = unreadable (term skipped).
    pub ttm_limit: Option<u64>,
    pub mem_available: Option<u64>,
    pub os_reserve: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostBudget {
    pub pinned_total: u64,
    pub ok: bool,
    /// Largest N2 that satisfies both terms (== `n2` when ok).
    pub fit_n2: usize,
}

pub fn host_budget_ok(i: &HostBudgetInputs) -> HostBudget {
    let s = i.slot_bytes.max(1);
    let fixed = i.ring_bytes + i.kv_h_bytes;
    let pinned_total = i.n2 as u64 * s + fixed;
    let mut cap = u64::MAX;
    if let Some(t) = i.ttm_limit {
        cap = cap.min(t.saturating_sub(TTM_MARGIN_BYTES));
    }
    if let Some(m) = i.mem_available {
        cap = cap.min(m.saturating_sub(i.os_reserve));
    }
    let ok = pinned_total <= cap;
    let fit_n2 = if ok { i.n2 } else { (cap.saturating_sub(fixed) / s) as usize };
    HostBudget { pinned_total, ok, fit_n2 }
}

/// `/sys/module/ttm/parameters/pages_limit` * 4096 (None if unreadable / non-Linux).
pub fn read_ttm_limit_bytes() -> Option<u64> {
    let t = std::fs::read_to_string("/sys/module/ttm/parameters/pages_limit").ok()?;
    t.trim().parse::<u64>().ok().map(|p| p * 4096)
}

// ---------------------------------------------------------------------------
// Env parse fns (plan 10-10 §3.8; getters live in expert_ssd_store.rs)
// ---------------------------------------------------------------------------

pub fn parse_moe_kv_bonus_mb(v: Option<&str>) -> u64 {
    v.and_then(|s| s.trim().parse().ok()).unwrap_or(1024)
}
pub fn parse_flag_default_on(v: Option<&str>) -> bool {
    v != Some("0")
}
pub fn parse_prefill_staging_slots(v: Option<&str>) -> usize {
    v.and_then(|s| s.trim().parse().ok()).unwrap_or(128)
}
pub fn parse_table_promote_max(v: Option<&str>) -> usize {
    v.and_then(|s| s.trim().parse().ok()).unwrap_or(32)
}
/// Default table maintenance interval. 2 only where measured (d-t839): qwen4exp MTP with maintenance overlap on,
/// NP3 / T833 natural prompt +0.96 % (7372 slots, n 16) / +0.24 % (14708, n 8), T826S periodic +3.95 % / +1.35 %,
/// lossless. ME 2 costs ~4x maintenance host time (95 -> 392-433 us), hidden only by the overlap; 4 elsewhere.
pub fn table_maint_default(is_q4e: bool, overlap: bool) -> usize {
    if is_q4e && overlap { 2 } else { 4 }
}
pub fn parse_table_maint_every(v: Option<&str>, default: usize) -> usize {
    v.and_then(|s| s.trim().parse::<usize>().ok()).filter(|&n| n >= 1).unwrap_or(default)
}
pub fn parse_table_seed_max(v: Option<&str>) -> usize {
    v.and_then(|s| s.trim().parse().ok()).unwrap_or(4096)
}

// ---------------------------------------------------------------------------
// Pins and victim choice
// ---------------------------------------------------------------------------

/// Number of prefill rings (arena slots) that can hold pins at once.
pub const PIN_RINGS: usize = 2;

/// Extra ring (index `PIN_RINGS`, after the prefill rings) holding the host slots a CPU-expert
/// window reads in place; released only by `HostTier::release_cpu_pins`.
pub const CPU_PIN_RING: usize = PIN_RINGS;

/// Slot indices pinned by in-flight prefill assemblies; victim scans skip them.
/// Pins are keyed by ring (`0..PIN_RINGS`, the prefill arena slot): two layers'
/// gathers are live at once and each releases only its own pins. `pin` /
/// `unpin_all` keep the single-ring API (ring 0 / all rings). Ring `CPU_PIN_RING`
/// is the CPU-window ring (host tier only).
#[derive(Debug, Default, Clone)]
pub struct PinSet {
    rings: [HashSet<usize>; PIN_RINGS + 1],
}

impl PinSet {
    pub fn pin(&mut self, i: usize) {
        self.pin_ring(0, i);
    }
    pub fn pin_ring(&mut self, ring: usize, i: usize) {
        self.rings[ring].insert(i);
    }
    pub fn unpin_ring(&mut self, ring: usize) {
        self.rings[ring].clear();
    }
    pub fn unpin_all(&mut self) {
        for r in self.rings.iter_mut() {
            r.clear();
        }
    }
    /// Pinned by any ring.
    pub fn is_pinned(&self, i: usize) -> bool {
        self.rings.iter().any(|r| r.contains(&i))
    }
    pub fn is_empty(&self) -> bool {
        self.rings.iter().all(|r| r.is_empty())
    }
    pub fn ring_is_empty(&self, ring: usize) -> bool {
        self.rings[ring].is_empty()
    }
    pub fn ring_len(&self, ring: usize) -> usize {
        self.rings[ring].len()
    }
}

/// LFRU score (copied from `expert_host_pool.rs:931-939`): lowest score is the victim.
fn evict_score(lfru: bool, tick: u64, freq: u64, lru_tick: u64) -> f64 {
    if lfru {
        let age = tick.saturating_sub(lru_tick) + 1;
        freq as f64 / age as f64
    } else {
        // pure LRU: older tick = lower score = evicted first. NOTE: the original
        // (`expert_host_pool.rs:937`) uses `-(lru_tick)`, which picks the MOST recent.
        lru_tick as f64
    }
}

/// Per-slot metadata for the reference VRAM victim scan.
#[derive(Debug, Clone, Copy, Default)]
pub struct VictimMeta {
    pub occupied: bool,
    pub freq: u64,
    pub lru_tick: u64,
    pub batch_tick: u64,
}

/// Reference VRAM victim scan: skips unoccupied slots, slots touched in the
/// current batch and pinned slots; lowest score wins, first-encountered on ties.
pub fn pick_vram_victim(
    slots: &[VictimMeta],
    tick: u64,
    current_batch: u64,
    pins: &PinSet,
    lfru: bool,
) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (i, m) in slots.iter().enumerate() {
        if !m.occupied || m.batch_tick == current_batch || pins.is_pinned(i) {
            continue;
        }
        let sc = evict_score(lfru, tick, m.freq, m.lru_tick);
        if best.is_none_or(|(_, b)| sc < b) {
            best = Some((i, sc));
        }
    }
    best.map(|(i, _)| i)
}

// ---------------------------------------------------------------------------
// Counters
// ---------------------------------------------------------------------------

/// Fields of the `[moe_tiers] stats` line (plan §3.10).
#[derive(Debug, Default, Clone)]
pub struct TierCounters {
    pub vram_hits: u64,
    pub host_hits: u64,
    pub ssd_reads: u64,
    pub ssd_rereads: u64,
    pub smoe_subs: u64,
    /// Table mode: requested entries resident outside the VRAM slab (denominator of `smoe_subs`).
    pub host_demand: u64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub demotions: u64,
    pub host_drops: u64,
    pub vram_used: u64,
    pub host_used: u64,
    pub distinct_cached: u64,
    pub accounting_ok: bool,
    pub drains: u64,
}

impl TierCounters {
    /// Conservation: every cached key is in exactly one tier.
    pub fn accounting_ok(&self, vram_used: u64, host_used: u64, distinct: u64) -> bool {
        vram_used + host_used == distinct
    }

    /// Record occupancy and refresh `accounting_ok`.
    pub fn set_occupancy(&mut self, vram_used: u64, host_used: u64, distinct: u64) {
        self.vram_used = vram_used;
        self.host_used = host_used;
        self.distinct_cached = distinct;
        self.accounting_ok = self.accounting_ok(vram_used, host_used, distinct);
    }

    pub fn log_line(&self) -> String {
        format!(
            "[moe_tiers] stats vram_hits={} host_hits={} ssd_reads={} ssd_rereads={} smoe_subs={} host_demand={} h2d_bytes={} d2h_bytes={} demotions={} host_drops={} vram_used={} host_used={} distinct_cached={} accounting_ok={} drains={}",
            self.vram_hits,
            self.host_hits,
            self.ssd_reads,
            self.ssd_rereads,
            self.smoe_subs,
            self.host_demand,
            self.h2d_bytes,
            self.d2h_bytes,
            self.demotions,
            self.host_drops,
            self.vram_used,
            self.host_used,
            self.distinct_cached,
            self.accounting_ok as u8,
            self.drains,
        )
    }
}

// ---------------------------------------------------------------------------
// Host tier
// ---------------------------------------------------------------------------

#[cfg(test)]
thread_local! {
    /// Set by the mock `TierIo` while one of its methods runs (reentrancy proof, plan §3.9).
    static IN_IO: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline]
fn reentry_guard() {
    #[cfg(test)]
    IN_IO.with(|f| assert!(!f.get(), "HostTier method entered while a TierIo call is active"));
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum St {
    Free,
    Valid,
    /// Demoted this/previous batch; D2H possibly in flight. In the map, not a victim.
    PendingValid,
    /// Promoted away or released; H2D/D2H may still read it. Recycled at `begin_batch`.
    PendingFree,
    /// Promoted while pinned by a prefill assembly; recycled at `release_pins`.
    ReleaseAfterUnpin,
    /// Handed to the caller (SSD read target / demotion target not yet registered).
    Staging,
}

#[derive(Debug)]
struct Slot {
    ptr: *mut u8,
    key: Option<Key>,
    freq: u64,
    lru_tick: u64,
    state: St,
}

pub struct HostTier {
    slot_bytes: usize,
    max_slots: usize,
    lfru: bool,
    alloc: Box<dyn HostAlloc>,
    slots: Vec<Slot>,
    ptr_to_idx: HashMap<usize, usize>,
    map: HashMap<Key, usize>,
    free: Vec<usize>,
    pending_free: Vec<usize>,
    pending_valid: Vec<usize>,
    release_after_unpin: Vec<usize>,
    tick: u64,
    growth_capped: bool,
    pressure_reserve: u64,
    pins: PinSet,
    track_drops: bool,
    dropped: Vec<Key>,
    pub counters: TierCounters,
}

impl HostTier {
    /// Eagerly allocates chunks until `min_slots` exist (failure -> `Err`); the
    /// rest grows lazily in `CHUNK_SLOTS` chunks up to `max_slots`.
    pub fn new(
        slot_bytes: usize,
        max_slots: usize,
        min_slots: usize,
        lfru: bool,
        alloc: Box<dyn HostAlloc>,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(slot_bytes > 0, "host tier: slot_bytes must be > 0");
        anyhow::ensure!(
            min_slots <= max_slots,
            "host tier: min_slots {min_slots} > max_slots {max_slots}"
        );
        let mut t = HostTier {
            slot_bytes,
            max_slots,
            lfru,
            alloc,
            slots: Vec::new(),
            ptr_to_idx: HashMap::new(),
            map: HashMap::new(),
            free: Vec::new(),
            pending_free: Vec::new(),
            pending_valid: Vec::new(),
            release_after_unpin: Vec::new(),
            tick: 0,
            growth_capped: false,
            pressure_reserve: OS_RESERVE_BYTES as u64,
            pins: PinSet::default(),
            track_drops: false,
            dropped: Vec::new(),
            counters: TierCounters::default(),
        };
        while t.slots.len() < min_slots {
            let n = CHUNK_SLOTS.min(t.max_slots - t.slots.len());
            anyhow::ensure!(
                t.alloc_chunk_slots(n),
                "host tier: pinned allocation failed for the minimum {min_slots} slots (have {}); raise LAIATH_MOE_HOST_TIER_MB headroom / free host memory",
                t.slots.len()
            );
        }
        Ok(t)
    }

    /// Host memory kept free when growing (default `OS_RESERVE_BYTES`).
    pub fn set_pressure_reserve(&mut self, bytes: u64) {
        self.pressure_reserve = bytes;
    }
    pub fn set_track_drops(&mut self, on: bool) {
        self.track_drops = on;
    }
    /// Keys dropped from the host tier since the last call (only when tracking).
    pub fn take_dropped(&mut self) -> Vec<Key> {
        std::mem::take(&mut self.dropped)
    }
    pub fn slots_allocated(&self) -> usize {
        self.slots.len()
    }
    pub fn growth_capped(&self) -> bool {
        self.growth_capped
    }
    /// Keys currently resident in the host tier (valid + pending-valid).
    pub fn used(&self) -> usize {
        self.map.len()
    }
    pub fn keys(&self) -> impl Iterator<Item = &Key> {
        self.map.keys()
    }
    pub fn slot_index_of_key(&self, key: Key) -> Option<usize> {
        self.map.get(&key).copied()
    }
    pub fn slot_index_of_ptr(&self, p: *const u8) -> Option<usize> {
        self.ptr_to_idx.get(&(p as usize)).copied()
    }
    /// True when no host slot is pinned (prefill serialization check).
    pub fn pins_empty(&self) -> bool {
        self.pins.is_empty()
    }
    /// Pin the host slot holding `key` (prefill assembly); it is never a victim
    /// and, if promoted meanwhile, is held back until `release_pins`.
    pub fn pin_key(&mut self, key: Key) -> bool {
        self.pin_key_ring(0, key)
    }
    /// `pin_key` under prefill ring `ring`; released by `release_ring_pins(ring)`.
    pub fn pin_key_ring(&mut self, ring: usize, key: Key) -> bool {
        reentry_guard();
        match self.map.get(&key) {
            Some(&i) => {
                self.pins.pin_ring(ring, i);
                true
            }
            None => false,
        }
    }
    /// True when no host slot is pinned by `ring`.
    pub fn ring_pins_empty(&self, ring: usize) -> bool {
        self.pins.ring_is_empty(ring)
    }

    fn alloc_chunk_slots(&mut self, n: usize) -> bool {
        if n == 0 {
            return false;
        }
        let bytes = n * self.slot_bytes + ALIGN;
        let Some(raw) = self.alloc.alloc_chunk(bytes) else {
            return false;
        };
        let base = (raw as usize + ALIGN - 1) & !(ALIGN - 1);
        for j in 0..n {
            let ptr = (base + j * self.slot_bytes) as *mut u8;
            let idx = self.slots.len();
            self.slots.push(Slot { ptr, key: None, freq: 0, lru_tick: 0, state: St::Free });
            self.ptr_to_idx.insert(ptr as usize, idx);
            self.free.push(idx);
        }
        // pop() yields the lowest index first
        let len = self.free.len();
        self.free[len - n..].reverse();
        true
    }

    /// Lazy chunk growth; sticky cap on pressure / allocation failure.
    fn grow(&mut self) -> bool {
        if self.growth_capped || self.slots.len() >= self.max_slots {
            return false;
        }
        let n = CHUNK_SLOTS.min(self.max_slots - self.slots.len());
        let bytes = (n * self.slot_bytes + ALIGN) as u64;
        let pressured = self
            .alloc
            .mem_available()
            .is_some_and(|avail| avail.saturating_sub(bytes) < self.pressure_reserve);
        if pressured || !self.alloc_chunk_slots(n) {
            self.growth_capped = true;
            eprintln!("[moe_tiers] host_tier_growth_capped slots={}", self.slots.len());
            return false;
        }
        true
    }

    fn pick_victim(&self) -> Option<usize> {
        let mut best: Option<(usize, f64)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if s.state != St::Valid || self.pins.is_pinned(i) {
                continue;
            }
            let sc = evict_score(self.lfru, self.tick, s.freq, s.lru_tick);
            if best.is_none_or(|(_, b)| sc < b) {
                best = Some((i, sc));
            }
        }
        best.map(|(i, _)| i)
    }

    fn recycle(&mut self) {
        for i in std::mem::take(&mut self.pending_free) {
            if self.slots[i].state == St::PendingFree {
                self.slots[i].state = St::Free;
                self.free.push(i);
            }
        }
        for i in std::mem::take(&mut self.pending_valid) {
            if self.slots[i].state == St::PendingValid {
                self.slots[i].state = St::Valid;
            }
        }
    }

    fn take_staging_inner(&mut self, io: &mut dyn TierIo) -> anyhow::Result<*mut u8> {
        for attempt in 0..2 {
            if let Some(i) = self.free.pop() {
                self.slots[i].state = St::Staging;
                return Ok(self.slots[i].ptr);
            }
            if self.grow() {
                continue;
            }
            if let Some(v) = self.pick_victim() {
                let key = self.slots[v].key.take().expect("valid slot has a key");
                self.map.remove(&key);
                self.counters.host_drops += 1;
                if self.track_drops {
                    self.dropped.push(key);
                }
                self.slots[v].state = St::Staging;
                return Ok(self.slots[v].ptr);
            }
            if attempt == 0 && (!self.pending_free.is_empty() || !self.pending_valid.is_empty()) {
                io.wait_copies()?;
                self.recycle();
                self.counters.drains += 1;
                continue;
            }
            break;
        }
        anyhow::bail!(
            "host tier exhausted: no free, droppable or recyclable slot ({} slots)",
            self.slots.len()
        )
    }

    pub fn lookup(&self, key: Key) -> Option<*mut u8> {
        reentry_guard();
        self.map.get(&key).map(|&i| self.slots[i].ptr)
    }

    /// Removes `key`; its slot becomes pending-free (recycled at `begin_batch`).
    pub fn take_for_promotion(&mut self, key: Key) -> Option<*mut u8> {
        reentry_guard();
        self.promote(key, &PinSet::default())
    }

    /// Like `take_for_promotion`, but a pinned slot (either `pins`, indexed by host
    /// slot, or the tier's own `pin_key` pins) is held in `release_after_unpin`.
    pub fn take_for_promotion_pinned_aware(&mut self, key: Key, pins: &PinSet) -> Option<*mut u8> {
        reentry_guard();
        self.promote(key, pins)
    }

    fn promote(&mut self, key: Key, pins: &PinSet) -> Option<*mut u8> {
        let i = self.map.remove(&key)?;
        let pinned = pins.is_pinned(i) || self.pins.is_pinned(i);
        let s = &mut self.slots[i];
        s.key = None;
        self.counters.host_hits += 1;
        if pinned {
            s.state = St::ReleaseAfterUnpin;
            self.release_after_unpin.push(i);
        } else {
            s.state = St::PendingFree;
            self.pending_free.push(i);
        }
        Some(s.ptr)
    }

    /// Recycle `release_after_unpin` slots (via pending-free) and clear all pins.
    pub fn release_pins(&mut self, pins: &mut PinSet) {
        reentry_guard();
        for i in std::mem::take(&mut self.release_after_unpin) {
            if self.slots[i].state == St::ReleaseAfterUnpin {
                self.slots[i].state = St::PendingFree;
                self.pending_free.push(i);
            }
        }
        self.pins.unpin_all();
        pins.unpin_all();
    }

    /// Unpin ring `ring` only; a slot promoted while pinned is recycled once NO ring
    /// still pins it (the other ring's pins keep it held back).
    pub fn release_ring_pins(&mut self, ring: usize) {
        reentry_guard();
        self.pins.unpin_ring(ring);
        let held = std::mem::take(&mut self.release_after_unpin);
        for i in held {
            if self.slots[i].state != St::ReleaseAfterUnpin {
                continue;
            }
            if self.pins.is_pinned(i) {
                self.release_after_unpin.push(i);
            } else {
                self.slots[i].state = St::PendingFree;
                self.pending_free.push(i);
            }
        }
    }

    /// Pin the host slot holding `key` on the CPU-window ring (never a staging or demotion victim).
    pub fn pin_key_cpu(&mut self, key: Key) -> bool {
        self.pin_key_ring(CPU_PIN_RING, key)
    }

    /// Number of host slots pinned by the CPU-window ring.
    pub fn cpu_pin_count(&self) -> usize {
        self.pins.ring_len(CPU_PIN_RING)
    }

    /// Unpin the CPU-window ring only (never the prefill rings); a slot promoted while pinned is
    /// recycled once no other ring still pins it.
    pub fn release_cpu_pins(&mut self) {
        self.release_ring_pins(CPU_PIN_RING);
    }

    /// A host slot to read from SSD into / to receive a demotion: free, else a
    /// dropped LRU/LFRU victim, else drain pending copies. The slot is `Staging`
    /// until `release_staging` (SSD-read source) or `insert_demoted`.
    pub fn take_staging(&mut self, io: &mut dyn TierIo) -> anyhow::Result<*mut u8> {
        reentry_guard();
        self.take_staging_inner(io)
    }

    /// Return a staging slot that was only a copy source (exclusive policy: the
    /// expert goes to VRAM, not the host tier). Becomes pending-free.
    pub fn release_staging(&mut self, p: *mut u8) -> anyhow::Result<()> {
        reentry_guard();
        let i = self
            .slot_index_of_ptr(p)
            .ok_or_else(|| anyhow::anyhow!("release_staging: unknown host slot"))?;
        anyhow::ensure!(self.slots[i].state == St::Staging, "release_staging: slot not in staging");
        self.slots[i].state = St::PendingFree;
        self.pending_free.push(i);
        Ok(())
    }

    /// Register a demoted VRAM victim; returns the host slot to D2H into
    /// (pending-valid until `begin_batch`). `freq` is carried from the VRAM slot.
    pub fn insert_demoted(
        &mut self,
        key: Key,
        freq: u64,
        io: &mut dyn TierIo,
    ) -> anyhow::Result<*mut u8> {
        reentry_guard();
        anyhow::ensure!(!self.map.contains_key(&key), "insert_demoted: key {key:?} already host-resident");
        let ptr = self.take_staging_inner(io)?;
        let i = self.ptr_to_idx[&(ptr as usize)];
        self.tick += 1;
        let s = &mut self.slots[i];
        s.key = Some(key);
        s.freq = freq;
        s.lru_tick = self.tick;
        s.state = St::PendingValid;
        self.pending_valid.push(i);
        self.map.insert(key, i);
        self.counters.demotions += 1;
        Ok(ptr)
    }

    /// Wait for outstanding tier copies and recycle pending slots.
    pub fn begin_batch(&mut self, io: &mut dyn TierIo) -> anyhow::Result<()> {
        reentry_guard();
        if !self.pending_free.is_empty() || !self.pending_valid.is_empty() {
            io.wait_copies()?;
            self.recycle();
        }
        Ok(())
    }

    /// Prefill (Q7): copy `slot_bytes` from `src` into a FREE slot; never evicts.
    /// No-op (false) if the key is already host-resident or no free slot exists.
    ///
    /// # Safety
    /// `src` must be valid for reads of `slot_bytes` bytes and must not overlap tier memory.
    pub unsafe fn insert_if_free(&mut self, key: Key, src: *const u8) -> bool {
        reentry_guard();
        if self.map.contains_key(&key) {
            return false;
        }
        let i = match self.free.pop() {
            Some(i) => i,
            None => {
                if !self.grow() {
                    return false;
                }
                match self.free.pop() {
                    Some(i) => i,
                    None => return false,
                }
            }
        };
        // SAFETY: slot memory is `slot_bytes` long; caller guarantees `src` is too
        // and does not overlap tier memory.
        unsafe { std::ptr::copy_nonoverlapping(src, self.slots[i].ptr, self.slot_bytes) };
        self.tick += 1;
        let s = &mut self.slots[i];
        s.key = Some(key);
        s.freq = 1;
        s.lru_tick = self.tick;
        s.state = St::Valid;
        self.map.insert(key, i);
        true
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    const S_PROD: usize = 2_040_000;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_spare_host_slot_count() {
        // T-ON numbers: n_total 24576, n1 14708, h/s 9920 (h = 9920 * 1511424).
        let s = 1_511_424usize;
        let h = 9920 * s;
        assert_eq!(table_host_slot_count(h, s, 24576, 14708, STG), (9900, false));
        // n = 128 wants 9996 but h/s = 9920 clamps it.
        assert_eq!(table_host_slot_count(h, s, 24576, 14708, 128), (9920, true));
        // a bigger budget (LAIATH_MOE_HOST_TIER_MB raised) holds 128 spare.
        assert_eq!(table_host_slot_count(10_000 * s, s, 24576, 14708, 128), (9996, false));
        // n = 0 -> exactly the keys, no clamp.
        assert_eq!(table_host_slot_count(h, s, 24576, 14708, 0), (9868, false));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_spare_parse_clamp() {
        assert_eq!(parse_table_spare_host(None), None);
        assert_eq!(parse_table_spare_host(Some("x")), None);
        assert_eq!(parse_table_spare_host(Some(" 128 ")), Some(128));
        assert_eq!(parse_table_spare_host(Some("99999")), Some(2048));
    }

    struct Xorshift(u64);
    impl Xorshift {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    #[derive(Default)]
    struct IoLog {
        waits: usize,
        h2d: usize,
        swaps: usize,
    }

    struct MockIo {
        log: Rc<RefCell<IoLog>>,
    }
    impl MockIo {
        fn new() -> (Self, Rc<RefCell<IoLog>>) {
            let log = Rc::new(RefCell::new(IoLog::default()));
            (MockIo { log: log.clone() }, log)
        }
        fn active<R>(&self, f: impl FnOnce() -> R) -> R {
            IN_IO.with(|c| c.set(true));
            let r = f();
            IN_IO.with(|c| c.set(false));
            r
        }
    }
    impl TierIo for MockIo {
        fn h2d(&mut self, _d: *mut u8, _h: *const u8, _n: usize) -> anyhow::Result<()> {
            self.active(|| self.log.borrow_mut().h2d += 1);
            Ok(())
        }
        fn swap(&mut self, _d: *mut u8, _o: *mut u8, _i: *const u8, _n: usize) -> anyhow::Result<()> {
            self.active(|| self.log.borrow_mut().swaps += 1);
            Ok(())
        }
        fn wait_copies(&mut self) -> anyhow::Result<()> {
            self.active(|| self.log.borrow_mut().waits += 1);
            Ok(())
        }
    }

    /// Fake allocator: hands out unbacked, deliberately misaligned addresses (never dereferenced).
    struct FakeAlloc {
        next: usize,
        calls: Rc<Cell<usize>>,
        fail_at: Option<usize>,
        avail: Rc<Cell<Option<u64>>>,
    }
    impl FakeAlloc {
        #[allow(clippy::type_complexity)] // test fake returns its two shared probes
        fn new() -> (Self, Rc<Cell<usize>>, Rc<Cell<Option<u64>>>) {
            let calls = Rc::new(Cell::new(0));
            let avail = Rc::new(Cell::new(None));
            (
                FakeAlloc { next: 0x1000_0001, calls: calls.clone(), fail_at: None, avail: avail.clone() },
                calls,
                avail,
            )
        }
    }
    impl HostAlloc for FakeAlloc {
        fn alloc_chunk(&mut self, bytes: usize) -> Option<*mut u8> {
            let n = self.calls.get();
            self.calls.set(n + 1);
            if self.fail_at == Some(n) {
                return None;
            }
            let p = self.next;
            self.next += bytes + 8192;
            Some(p as *mut u8)
        }
        fn mem_available(&self) -> Option<u64> {
            self.avail.get()
        }
    }

    /// Real-memory allocator for tests that copy bytes.
    struct VecAlloc(Vec<Vec<u8>>);
    impl HostAlloc for VecAlloc {
        fn alloc_chunk(&mut self, bytes: usize) -> Option<*mut u8> {
            let mut v = vec![0u8; bytes];
            let p = v.as_mut_ptr();
            self.0.push(v);
            Some(p)
        }
        fn mem_available(&self) -> Option<u64> {
            None
        }
    }

    fn fake_tier(s: usize, max: usize, min: usize, lfru: bool) -> HostTier {
        let (a, _, _) = FakeAlloc::new();
        HostTier::new(s, max, min, lfru, Box::new(a)).unwrap()
    }

    // ---- reference pool built on HostTier, mirroring plan §3.5 ----------

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Tier {
        Vram,
        Host,
        Absent,
    }

    struct Sim {
        s: usize,
        lfru: bool,
        vmeta: Vec<VictimMeta>,
        vkey: Vec<Option<Key>>,
        vfree: Vec<usize>,
        vmap: HashMap<Key, usize>,
        host: HostTier,
        io: MockIo,
        log: Rc<RefCell<IoLog>>,
        c: TierCounters,
        seen: HashSet<Key>,
        cached: HashSet<Key>,
        tick: u64,
        batch: u64,
        pins: PinSet,
    }

    impl Sim {
        fn new(n1: usize, host_max: usize, host_min: usize, s: usize, lfru: bool) -> Self {
            let (io, log) = MockIo::new();
            let mut host = fake_tier(s, host_max, host_min, lfru);
            host.set_track_drops(true);
            Sim {
                s,
                lfru,
                vmeta: vec![VictimMeta::default(); n1],
                vkey: vec![None; n1],
                vfree: (0..n1).rev().collect(),
                vmap: HashMap::new(),
                host,
                io,
                log,
                c: TierCounters::default(),
                seen: HashSet::new(),
                cached: HashSet::new(),
                tick: 0,
                batch: 1,
                pins: PinSet::default(),
            }
        }

        fn begin_batch(&mut self) {
            self.host.begin_batch(&mut self.io).unwrap();
            self.batch += 1;
        }

        fn tier_of(&self, k: Key) -> Tier {
            let v = self.vmap.contains_key(&k);
            let h = self.host.lookup(k).is_some();
            assert!(!(v && h), "key {k:?} in two tiers");
            if v {
                Tier::Vram
            } else if h {
                Tier::Host
            } else {
                Tier::Absent
            }
        }

        fn fetch(&mut self, k: Key) {
            self.tick += 1;
            if let Some(&i) = self.vmap.get(&k) {
                self.c.vram_hits += 1;
                let m = &mut self.vmeta[i];
                m.freq += 1;
                m.lru_tick = self.tick;
                m.batch_tick = self.batch;
                return;
            }
            // destination
            let (d, victim) = if let Some(d) = self.vfree.pop() {
                (d, None)
            } else {
                let v = pick_vram_victim(&self.vmeta, self.tick, self.batch, &self.pins, self.lfru)
                    .expect("no VRAM victim");
                (v, Some((self.vkey[v].unwrap(), self.vmeta[v].freq)))
            };
            // source
            let (h, from_ssd) = match self.host.take_for_promotion(k) {
                Some(h) => (h, false),
                None => {
                    let s = self.host.take_staging(&mut self.io).unwrap();
                    self.c.ssd_reads += 1;
                    if !self.seen.insert(k) {
                        self.c.ssd_rereads += 1;
                    }
                    (s, true)
                }
            };
            let dev = d as *mut u8;
            if let Some((vk, vf)) = victim {
                let h_out = self.host.insert_demoted(vk, vf, &mut self.io).unwrap();
                self.io.swap(dev, h_out, h, self.s).unwrap();
                self.c.d2h_bytes += self.s as u64;
                self.vmap.remove(&vk);
            } else {
                self.io.h2d(dev, h, self.s).unwrap();
            }
            self.c.h2d_bytes += self.s as u64;
            if from_ssd {
                self.host.release_staging(h).unwrap();
            }
            self.vkey[d] = Some(k);
            self.vmap.insert(k, d);
            self.vmeta[d] = VictimMeta { occupied: true, freq: 1, lru_tick: self.tick, batch_tick: self.batch };
            self.cached.insert(k);
            for dk in self.host.take_dropped() {
                self.cached.remove(&dk);
            }
        }

        fn insert_if_free(&mut self, k: Key, buf: &[u8]) -> bool {
            if self.vmap.contains_key(&k) {
                return false;
            }
            // SAFETY: `buf` is a slice of `slot_bytes` bytes in tests and does not overlap tier memory.
            unsafe { self.host.insert_if_free(k, buf.as_ptr()) }
        }

        fn check_conserved(&mut self) {
            self.c.set_occupancy(self.vmap.len() as u64, self.host.used() as u64, self.cached.len() as u64);
            assert!(self.c.accounting_ok, "{}", self.c.log_line());
            for k in self.host.keys() {
                assert!(!self.vmap.contains_key(k), "key {k:?} in two tiers");
            }
        }
    }

    // ---- test 1 --------------------------------------------------------

    const KA: Key = (0, 0);
    const KB: Key = (0, 1);
    const KC: Key = (0, 2);
    const KD: Key = (0, 3);
    const KE: Key = (0, 4);
    const KF: Key = (0, 5);
    const ALL: [Key; 6] = [KA, KB, KC, KD, KE, KF];

    enum Op {
        Fetch(Key),
        Begin,
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tier_transition_matrix() {
        use Op::*;
        use Tier::{Absent as X, Host as H, Vram as V};
        // LRU, 2 VRAM slots, 4 host slots. Expected = tier of [a,b,c,d,e,f] after each step.
        let steps: Vec<(Op, [Tier; 6], &str)> = vec![
            (Fetch(KA), [V, X, X, X, X, X], "absent -> vram (ssd miss)"),
            (Fetch(KB), [V, V, X, X, X, X], "second ssd miss"),
            (Fetch(KA), [V, V, X, X, X, X], "fetch-hit"),
            (Begin, [V, V, X, X, X, X], "begin_batch no-op"),
            (Fetch(KC), [V, H, V, X, X, X], "ssd miss, LRU b demoted vram->host"),
            (Begin, [V, H, V, X, X, X], "pending-valid becomes valid"),
            (Fetch(KB), [H, V, V, X, X, X], "fetch-miss-host: promote b, demote a"),
            (Begin, [H, V, V, X, X, X], ""),
            (Fetch(KA), [V, V, H, X, X, X], "re-promote a (just demoted), demote c"),
            (Fetch(KB), [V, V, H, X, X, X], "same-batch hit"),
            (Begin, [V, V, H, X, X, X], ""),
            (Fetch(KD), [H, V, H, V, X, X], "ssd miss; a (just promoted) re-demoted"),
            (Begin, [H, V, H, V, X, X], ""),
            (Fetch(KE), [H, H, H, V, V, X], "b demoted, host holds 3 valid + 1 free"),
            (Begin, [H, H, H, V, V, X], ""),
            (Fetch(KF), [H, H, X, H, V, V], "host full: oldest host key c is dropped (host-drop)"),
        ];
        let mut sim = Sim::new(2, 4, 4, 1, false);
        for (n, (op, expect, why)) in steps.iter().enumerate() {
            match op {
                Fetch(k) => sim.fetch(*k),
                Begin => sim.begin_batch(),
            }
            let got: Vec<Tier> = ALL.iter().map(|k| sim.tier_of(*k)).collect();
            assert_eq!(&got[..], &expect[..], "step {n}: {why}");
            sim.check_conserved();
        }
        assert_eq!(sim.host.counters.host_drops, 1);
        assert_eq!(sim.c.ssd_rereads, 0);

        // second leg: a dropped key fetched again is an SSD re-read
        sim.begin_batch();
        sim.fetch(KC);
        assert_eq!(sim.c.ssd_rereads, 1);
        sim.check_conserved();

        // (a) RT-01: pinned host slot promoted by decode is not recycled until release_pins
        {
            let (mut io, _log) = MockIo::new();
            let mut t = fake_tier(4096, 4, 4, false);
            let p = t.insert_demoted((1, 1), 1, &mut io).unwrap();
            t.begin_batch(&mut io).unwrap();
            assert!(t.pin_key((1, 1)));
            let pins = PinSet::default();
            let got = t.take_for_promotion_pinned_aware((1, 1), &pins).unwrap();
            assert_eq!(got, p);
            t.begin_batch(&mut io).unwrap();
            for _ in 0..3 {
                assert_ne!(t.take_staging(&mut io).unwrap(), p, "pinned slot recycled early");
            }
            assert!(t.take_staging(&mut io).is_err(), "held slot must not be reusable");
            // hand the three staging slots back, then release the pins
            let mut ps = PinSet::default();
            t.release_pins(&mut ps);
            t.begin_batch(&mut io).unwrap();
            let mut seen = false;
            for _ in 0..1 {
                seen |= t.take_staging(&mut io).unwrap() == p;
            }
            assert!(seen, "slot must be reusable after release_pins + begin_batch");
        }

        // (b) insert_if_free on an already resident key (host or VRAM) is a no-op
        {
            let mut sim = Sim::new(2, 4, 4, 4096, false);
            let buf = vec![7u8; 4096];
            sim.fetch(KA); // vram resident
            assert!(!sim.insert_if_free(KA, &buf), "VRAM-resident key must be skipped");
            sim.fetch(KB);
            sim.begin_batch();
            sim.fetch(KC); // a demoted to host
            sim.begin_batch();
            let used = sim.host.used();
            assert_eq!(sim.tier_of(KA), Tier::Host);
            assert!(!sim.insert_if_free(KA, &buf), "host-resident key must be a no-op");
            assert_eq!(sim.host.used(), used);
            assert_eq!(sim.host.counters.host_drops, 0);
        }

        // (c) coverage_full corner: total 8 keys, N1=4, host = (8-4) + STG(3) = 7, STG >= fetches per batch (3); one SSD
        // miss needs staging + h_out and must never force a re-read.
        {
            let mut sim = Sim::new(4, 7, 7, 1, true);
            let mut rng = Xorshift(0x9E37_79B9_7F4A_7C15);
            for n in 0..600 {
                if n % 3 == 0 {
                    sim.begin_batch();
                }
                sim.fetch((0, rng.below(8)));
            }
            assert_eq!(sim.c.ssd_rereads, 0, "{}", sim.c.log_line());
            sim.check_conserved();
        }
    }

    // ---- test 2 --------------------------------------------------------

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tier_accounting_conserved() {
        for &(n1, n2) in &[(6144usize, 4096usize), (1024, 512)] {
            let mut sim = Sim::new(n1, n2, 257, S_PROD, true);
            let mut rng = Xorshift(0x1234_5678_9ABC_DEF1);
            for op in 0..10_000usize {
                if op % 8 == 0 {
                    sim.begin_batch();
                }
                let flat = rng.below(40 * 256);
                sim.fetch((flat / 256, flat % 256));
                if op % 500 == 0 {
                    sim.check_conserved();
                }
            }
            sim.check_conserved();
            let s = S_PROD as u64;
            let h2d = sim.log.borrow().h2d as u64 + sim.log.borrow().swaps as u64;
            // every fill is one H2D (plain or swap); promotions + ssd fills
            assert_eq!(sim.c.h2d_bytes, s * h2d);
            assert_eq!(sim.c.h2d_bytes, s * (sim.host.counters.host_hits + sim.c.ssd_reads));
            assert_eq!(sim.c.d2h_bytes, s * sim.host.counters.demotions);
            assert_eq!(sim.log.borrow().swaps as u64, sim.host.counters.demotions);
            assert!(sim.host.counters.demotions > 0);
            if n2 == 512 {
                assert!(sim.host.counters.host_drops > 0, "tight host tier must drop");
            }
            assert!(sim.host.slots_allocated() <= n2);
        }
    }

    // ---- test 3 / 4 ----------------------------------------------------

    const GIB: u64 = 1 << 30;

    fn b70(s: usize) -> TierBudgetInputs {
        TierBudgetInputs {
            slot_bytes: s,
            total_experts: 40 * 256,
            n_experts_per_layer: 256,
            pool_fraction: 0.6,
            host_request_bytes: 8192 << 20,
            mem_available: Some(27 * GIB),
            host_kv_bytes: (2 * GIB) as usize,
            prefill_host_bytes: (2.1 * GIB as f64) as usize,
            os_reserve_bytes: OS_RESERVE_BYTES,
            device_cap: 34_359_738_368,
            weights_live: 3_000_000_000,
            prefill_arena_reserve: 1_040_000_000,
            kv_headroom: 4_831_838_208,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn budget_formula_table() {
        // (name, inputs, vram_slots, host_slots_max, host_shrunk, coverage_full)
        let mut shrunk = b70(S_PROD);
        shrunk.mem_available = Some(12 * GIB);
        let mut zero = b70(S_PROD);
        zero.host_request_bytes = 0;
        let rows: Vec<(&str, TierBudgetInputs, usize, usize, bool, bool)> = vec![
            ("b70_default", b70(S_PROD), 6144, 4096 + STG, false, true),
            ("s_2_04_mib", b70(2_139_095), 6144, 4015, false, false),
            ("budget_host_shrunk_to_mem_available", shrunk, 6144, 0, true, false),
            ("request_zero_clamps_up", zero, 6144, 257, false, false),
        ];
        for (name, inp, n1, n2, shrunk, cov) in rows {
            let b = dgpu_tier_budget(&inp).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(b.vram_slots, n1, "{name}");
            if name == "budget_host_shrunk_to_mem_available" {
                // H = 12 - 2 - 2.1 - 4 = 3.9 GiB
                let want = (12 * GIB - 2 * GIB - inp.prefill_host_bytes as u64 - 4 * GIB) as usize;
                assert_eq!(b.host_budget_bytes, want, "{name}");
                assert_eq!(b.host_slots_max, want / S_PROD, "{name}");
            } else {
                assert_eq!(b.host_slots_max, n2, "{name}");
            }
            assert_eq!(b.host_shrunk, shrunk, "{name}");
            assert_eq!(b.coverage_full, cov, "{name}");
        }
        // kv_budget_counts_slab_and_arena
        let b = dgpu_tier_budget(&b70(S_PROD)).unwrap();
        assert_eq!(b.kv_budget, 12_954_140_160);
        assert_eq!(b70(S_PROD).host_request_bytes, 8_589_934_592);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn budget_failure_modes() {
        // budget_rejects_oversized_vram_pool: fraction 1.0 on a 32 GiB cap
        let mut big = b70(S_PROD);
        big.pool_fraction = 1.0;
        big.device_cap = 32 * GIB;
        big.weights_live = 9_000_000_000;
        assert!(matches!(dgpu_tier_budget(&big), Err(TierBudgetError::VramPoolTooLarge { .. })));
        assert!(dgpu_tier_budget(&big).unwrap_err().to_string().contains("LAIATH_MOE_SSD_POOL_FRACTION"));

        // budget_host_below_min_is_error: avail leaves < 257 slots
        let mut low = b70(S_PROD);
        low.mem_available = Some(8 * GIB);
        let e = dgpu_tier_budget(&low).unwrap_err();
        assert!(matches!(e, TierBudgetError::HostBelowMin { min_slots: 257, .. }));
        assert!(e.to_string().contains("LAIATH_MOE_HOST_TIER_MB"));

        // budget_no_probe_uses_request
        let mut none = b70(S_PROD);
        none.mem_available = None;
        let b = dgpu_tier_budget(&none).unwrap();
        assert_eq!(b.host_budget_bytes, 8_589_934_592);
        assert!(!b.host_shrunk);
    }

    // ---- test 7 / 8 ----------------------------------------------------

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_ring_pins_two_layers() {
        // Two prefill rings (layer N in ring 0, layer N+1 in ring 1) pin independently:
        // releasing ring 0 leaves ring 1's slots protected, and a slot promoted while
        // pinned is only recycled once no ring pins it any more.
        let (mut io, _log) = MockIo::new();
        let mut t = fake_tier(4096, 8, 8, false);
        for e in 0..4 {
            t.insert_demoted((0, e), 1, &mut io).unwrap();
            t.insert_demoted((1, e), 1, &mut io).unwrap();
        }
        t.begin_batch(&mut io).unwrap();
        for e in 0..4 {
            assert!(t.pin_key_ring(0, (0, e)));
            assert!(t.pin_key_ring(1, (1, e)));
        }
        assert!(!t.ring_pins_empty(0) && !t.ring_pins_empty(1));
        let p0 = t.lookup((0, 0)).unwrap();
        let p1 = t.lookup((1, 0)).unwrap();
        // both layers' slots promoted by decode while pinned: held back, not recycled
        assert_eq!(t.take_for_promotion_pinned_aware((0, 0), &PinSet::default()).unwrap(), p0);
        assert_eq!(t.take_for_promotion_pinned_aware((1, 0), &PinSet::default()).unwrap(), p1);
        t.release_ring_pins(0);
        assert!(t.ring_pins_empty(0) && !t.ring_pins_empty(1), "ring 1 pins must survive ring 0 release");
        t.begin_batch(&mut io).unwrap();
        let mut got = Vec::new();
        while let Ok(p) = t.take_staging(&mut io) {
            got.push(p);
        }
        assert!(got.contains(&p0), "ring 0's held slot must be reusable after its release");
        assert!(!got.contains(&p1), "ring 1's held slot recycled while still pinned");
        t.release_ring_pins(1);
        assert!(t.pins_empty());
        t.begin_batch(&mut io).unwrap();
        assert_eq!(t.take_staging(&mut io).unwrap(), p1);
        // PinSet semantics: any-ring is_pinned, per-ring unpin
        let mut ps = PinSet::default();
        ps.pin_ring(0, 3);
        ps.pin_ring(1, 3);
        ps.pin_ring(1, 4);
        ps.unpin_ring(0);
        assert!(ps.is_pinned(3) && ps.is_pinned(4) && ps.ring_is_empty(0) && !ps.is_empty());
        ps.unpin_ring(1);
        assert!(ps.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_pinned_slot_never_evicted() {
        for lfru in [true, false] {
            // VRAM reference scan: slots 0..256 hold layer 0 and are all pinned.
            let n1 = 6144;
            let mut meta: Vec<VictimMeta> = (0..n1)
                .map(|i| VictimMeta { occupied: true, freq: 1, lru_tick: if i < 256 { 0 } else { 10 + i as u64 }, batch_tick: 0 })
                .collect();
            let mut pins = PinSet::default();
            for i in 0..256 {
                pins.pin(i);
            }
            for n in 0..24u64 {
                let v = pick_vram_victim(&meta, 100 + n, 1, &pins, lfru).unwrap();
                assert!(v >= 256, "pinned VRAM slot {v} chosen (lfru={lfru})");
                meta[v].lru_tick = 100 + n;
            }

            // Host tier: 4096 full slots, layer 0's 256 pinned (they are the oldest).
            let (mut io, _) = MockIo::new();
            let mut t = fake_tier(S_PROD, 4096, 257, lfru);
            t.set_track_drops(true);
            for l in 0..16 {
                for e in 0..256 {
                    // exact slot count: the first pass fills the tier without drops
                    t.insert_demoted((l, e), 1, &mut io).unwrap();
                }
            }
            t.begin_batch(&mut io).unwrap();
            assert_eq!(t.used(), 4096);
            let mut pinned_ptrs = HashSet::new();
            for e in 0..256 {
                assert!(t.pin_key((0, e)));
                pinned_ptrs.insert(t.lookup((0, e)).unwrap() as usize);
            }
            for _ in 0..24 {
                let p = t.take_staging(&mut io).unwrap();
                assert!(!pinned_ptrs.contains(&(p as usize)), "pinned host slot chosen");
            }
            assert!(t.take_dropped().iter().all(|k| k.0 != 0), "layer 0 key dropped while pinned");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_insert_never_evicts() {
        let s = 8192usize;
        let (io_unused, _) = MockIo::new();
        drop(io_unused);
        let mut t = HostTier::new(s, 6, 6, true, Box::new(VecAlloc(Vec::new()))).unwrap();
        let src: Vec<u8> = (0..s).map(|i| (i % 251) as u8).collect();
        // k = 6 free slots: exactly 6 succeed, the 7th does not
        for e in 0..6 {
            assert!(unsafe { t.insert_if_free((0, e), src.as_ptr()) }, "free slot {e}");
        }
        let keys_before: Vec<Key> = {
            let mut k: Vec<Key> = t.keys().copied().collect();
            k.sort();
            k
        };
        // full: returns false, changes nothing, no victim
        assert!(!unsafe { t.insert_if_free((9, 9), src.as_ptr()) });
        let mut keys_after: Vec<Key> = t.keys().copied().collect();
        keys_after.sort();
        assert_eq!(keys_before, keys_after);
        assert_eq!(t.counters.host_drops, 0);
        // bytes landed intact
        let p = t.lookup((0, 3)).unwrap();
        let got = unsafe { std::slice::from_raw_parts(p, s) };
        assert_eq!(got, &src[..]);
        assert_eq!(t.slot_index_of_ptr(p).map(|_| ()), Some(()));
        assert_eq!(p as usize % 4096, 0, "slot sector aligned");
        // partially filled tier: k free slots -> exactly k inserts
        let mut t2 = HostTier::new(s, 10, 10, true, Box::new(VecAlloc(Vec::new()))).unwrap();
        let k = 3;
        for e in 0..(10 - k) {
            assert!(unsafe { t2.insert_if_free((1, e), src.as_ptr()) });
        }
        let ok = (0..10).filter(|e| unsafe { t2.insert_if_free((2, *e), src.as_ptr()) }).count();
        assert_eq!(ok, k);
        assert_eq!(t2.counters.host_drops, 0);
    }

    // ---- test 9 --------------------------------------------------------

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_pool_fill_formula_table() {
        let base = KvFillInputs {
            kv_budget: 12 * GIB,
            gdn_pool_bytes: 0,
            fa_per_block_bytes: 2_621_440,
            lower_blocks: 520,
            max_ctx: 32768,
            page_size: 64,
            max_concurrent: 1,
            gdn_snapshot_slots: 7,
            // huge bonus: legacy fill-to-upper behaviour, rows below unchanged
            bonus_bytes: u64::MAX,
        };
        // bound=upper (B70-like): fill 4915 > upper (1+7)*512+8 = 4104
        let r = dgpu_kv_pool_blocks(&base);
        assert_eq!((r.fill, r.upper, r.pool_blocks, r.bound), (4915, 4104, 4104, KvBound::Upper));
        // bound=fill: kv_budget between lower and upper
        let mut i = base.clone();
        i.kv_budget = 3_000_000_000;
        let r = dgpu_kv_pool_blocks(&i);
        assert_eq!((r.fill, r.pool_blocks, r.bound), (1144, 1144, KvBound::Fill));
        // bound=lower: fill < lower keeps lower, never shrinks
        i.kv_budget = 100_000_000;
        let r = dgpu_kv_pool_blocks(&i);
        assert_eq!((r.fill, r.pool_blocks, r.bound), (38, 520, KvBound::Lower));
        // gdn_pool subtraction: 3e9 budget minus 1e9 pool
        i.kv_budget = 3_000_000_000;
        i.gdn_pool_bytes = 1_000_000_000;
        let r = dgpu_kv_pool_blocks(&i);
        assert_eq!((r.fill, r.pool_blocks, r.bound), (762, 762, KvBound::Fill));
        // defaults (16 slots, reserved 2, mc 1 -> net 14): max_ctx 4096 -> upper 968; 37888 -> fill
        let mut d = base.clone();
        d.max_ctx = 4096;
        d.gdn_snapshot_slots = 14;
        d.lower_blocks = 72;
        assert_eq!(dgpu_kv_pool_blocks(&d).pool_blocks, 968);
        assert_eq!(dgpu_kv_pool_blocks(&d).bound, KvBound::Upper);
        let mut d = base.clone();
        d.max_ctx = 37888;
        d.gdn_snapshot_slots = 14;
        d.kv_budget = 12_840_000_000;
        d.gdn_pool_bytes = 2_390_000_000;
        d.lower_blocks = 600;
        let r = dgpu_kv_pool_blocks(&d);
        assert_eq!((r.upper, r.bound), (15 * 592 + 8, KvBound::Fill));
        assert_eq!(r.pool_blocks, r.fill);
        // mc=2 row: upper = (2 + 7) * 512 + 8
        let mut m = base.clone();
        m.max_concurrent = 2;
        assert_eq!(dgpu_kv_pool_blocks(&m).upper, 9 * 512 + 8);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_pool_fill_bonus_table() {
        // B70 32K AR (plan 10-10 §3.2)
        let base = KvFillInputs {
            kv_budget: 12 * GIB,
            gdn_pool_bytes: 0,
            fa_per_block_bytes: 1_310_720,
            lower_blocks: 1096,
            max_ctx: 32768,
            page_size: 64,
            max_concurrent: 1,
            gdn_snapshot_slots: 7,
            bonus_bytes: GIB,
        };
        let r = dgpu_kv_pool_blocks(&base);
        assert_eq!((r.bonus_blocks, r.pool_blocks, r.bound), (819, 1915, KvBound::Bonus));
        // bonus 0 -> exactly lower
        let mut i = base.clone();
        i.bonus_bytes = 0;
        let r = dgpu_kv_pool_blocks(&i);
        assert_eq!((r.pool_blocks, r.bound), (1096, KvBound::Bonus));
        // huge bonus -> old fill/upper result (upper 4104 < fill 9830)
        i.bonus_bytes = u64::MAX;
        let r = dgpu_kv_pool_blocks(&i);
        assert_eq!((r.pool_blocks, r.bound), (4104, KvBound::Upper));
        // fill below cap -> fill
        i.bonus_bytes = 100 * GIB;
        i.kv_budget = 3_000_000_000;
        let r = dgpu_kv_pool_blocks(&i);
        assert_eq!((r.fill, r.pool_blocks, r.bound), (2288, 2288, KvBound::Fill));
        // fill < lower -> lower
        i.bonus_bytes = GIB;
        i.kv_budget = 100_000_000;
        let r = dgpu_kv_pool_blocks(&i);
        assert_eq!((r.pool_blocks, r.bound), (1096, KvBound::Lower));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_budget_table() {
        const S: u64 = 2_040_000;
        let ring = 1_040_000_000u64; // 2 * L_img ~ 0.97 GiB
        let kv_h = 2 * GIB;
        let mk = |n2: usize| HostBudgetInputs {
            n2,
            slot_bytes: S,
            ring_bytes: ring,
            kv_h_bytes: kv_h,
            ttm_limit: Some(16_170_000_000), // 15.06 GiB
            mem_available: Some(40 * GIB),
            os_reserve: 2 * GIB,
        };
        // B70 default pool 0.6: N2 4128 -> ~10.8 GiB ok
        let b = host_budget_ok(&mk(4128));
        assert!(b.ok);
        assert_eq!(b.pinned_total, 4128 * S + ring + kv_h);
        assert!(b.pinned_total < 11 * GIB);
        // pool 0.45: N2 5664 -> ~13.7 GiB ok
        let b = host_budget_ok(&mk(5664));
        assert!(b.ok, "{b:?}");
        // pool 0.3: N2 6700 -> ~15.6 GiB, over ttm - 1 GiB -> shrunk to fit
        let b = host_budget_ok(&mk(6700));
        assert!(!b.ok);
        assert!(b.fit_n2 < 6700 && b.fit_n2 > 5664);
        let fit = host_budget_ok(&mk(b.fit_n2));
        assert!(fit.ok);
        assert!(!host_budget_ok(&mk(b.fit_n2 + 1)).ok);
        // ttm unreadable -> term skipped
        let mut i = mk(6700);
        i.ttm_limit = None;
        assert!(host_budget_ok(&i).ok);
        // MemAvailable bound
        i.mem_available = Some(12 * GIB);
        assert!(!host_budget_ok(&i).ok);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn expert_tiers_env_defaults_perf() {
        assert_eq!(parse_moe_kv_bonus_mb(None), 1024);
        assert_eq!(parse_moe_kv_bonus_mb(Some("0")), 0);
        assert_eq!(parse_moe_kv_bonus_mb(Some("junk")), 1024);
        assert!(parse_flag_default_on(None));
        assert!(!parse_flag_default_on(Some("0")));
        assert!(parse_flag_default_on(Some("1")));
        assert_eq!(parse_prefill_staging_slots(None), 128);
        assert_eq!(parse_prefill_staging_slots(Some("0")), 0);
        assert_eq!(parse_table_promote_max(None), 32);
        assert_eq!(parse_table_promote_max(Some("8")), 8);
        assert_eq!(parse_table_maint_every(None, 2), 2);
        assert_eq!(parse_table_maint_every(Some("0"), 2), 2);
        assert_eq!(parse_table_maint_every(None, 4), 4);
        assert_eq!(parse_table_maint_every(Some("4"), 2), 4);
        assert_eq!(parse_table_maint_every(Some("2"), 4), 2);
        assert_eq!(table_maint_default(true, true), 2);
        assert_eq!(table_maint_default(true, false), 4);
        assert_eq!(table_maint_default(false, true), 4);
        assert_eq!(parse_table_seed_max(None), 4096);
        assert_eq!(parse_table_seed_max(Some("0")), 0);
    }

    // ---- test 5 --------------------------------------------------------

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_tier_growth_capped_on_alloc_failure() {
        // row 1: allocation fails at chunk 2 -> stop growing at 128 slots, keep serving
        {
            let (mut a, calls, _avail) = FakeAlloc::new();
            a.fail_at = Some(2);
            let (mut io, _) = MockIo::new();
            let mut t = HostTier::new(4096, 256, 64, true, Box::new(a)).unwrap();
            assert_eq!(t.slots_allocated(), 64);
            for e in 0..400 {
                t.insert_demoted((0, e), 1, &mut io).unwrap();
                if e % 40 == 0 {
                    t.begin_batch(&mut io).unwrap();
                }
            }
            assert_eq!(t.slots_allocated(), 128);
            assert!(t.growth_capped());
            assert_eq!(calls.get(), 3, "no allocation attempts after the failure");
            assert!(t.counters.host_drops > 0);
        }
        // row 2: MemAvailable drops below the reserve -> capped without allocating
        {
            let (a, calls, avail) = FakeAlloc::new();
            let (mut io, _) = MockIo::new();
            let mut t = HostTier::new(4096, 256, 64, false, Box::new(a)).unwrap();
            t.set_pressure_reserve(1 << 20);
            avail.set(Some(10 << 20));
            for e in 0..64 {
                t.take_staging(&mut io).unwrap();
                let _ = e;
            }
            t.take_staging(&mut io).unwrap(); // chunk 1 allowed (10 MiB - 256 KiB >= 1 MiB)
            assert_eq!(t.slots_allocated(), 128);
            avail.set(Some((1 << 20) + 100_000));
            for _ in 0..63 {
                t.take_staging(&mut io).unwrap();
            }
            let before = calls.get();
            assert!(t.take_staging(&mut io).is_err());
            assert!(t.growth_capped());
            assert_eq!(calls.get(), before, "pressure check must precede the allocation");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pending_exhaustion_drains_not_fails() {
        let (mut io, log) = MockIo::new();
        let mut t = fake_tier(4096, 4, 4, true);
        for e in 0..4 {
            t.insert_demoted((0, e), 1, &mut io).unwrap(); // all slots pending-valid
        }
        assert_eq!(log.borrow().waits, 0);
        let p = t.take_staging(&mut io).unwrap();
        assert!(!p.is_null());
        assert_eq!(log.borrow().waits, 1, "wait_copies exactly once");
        assert_eq!(t.counters.drains, 1);
        assert_eq!(t.counters.host_drops, 1);
        assert_eq!(t.used(), 3);
    }

    // ---- test 6 --------------------------------------------------------

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tier_io_not_reentrant() {
        // Every HostTier method runs against a mock whose calls set IN_IO; the guard in
        // HostTier's public methods panics if one is entered while a TierIo call is
        // active, so completing the mixed workload proves no public method re-enters
        // (take_staging/insert_demoted/begin_batch only reach TierIo via private helpers).
        let mut sim = Sim::new(8, 16, 16, 4096, true);
        let mut rng = Xorshift(77);
        for n in 0..500 {
            if n % 4 == 0 {
                sim.begin_batch();
            }
            sim.fetch((0, rng.below(24)));
        }
        sim.check_conserved();
        assert!(!IN_IO.with(|f| f.get()));
        // the guard itself works
        let t = fake_tier(4096, 4, 4, true);
        IN_IO.with(|f| f.set(true));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| t.lookup((0, 0))));
        IN_IO.with(|f| f.set(false));
        assert!(r.is_err(), "reentry guard must trip");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn counters_log_line_shape() {
        let mut c = TierCounters::default();
        c.set_occupancy(3, 2, 5);
        assert!(c.log_line().starts_with("[moe_tiers] stats vram_hits=0 "));
        assert!(c.log_line().ends_with("accounting_ok=1 drains=0"));
        c.set_occupancy(3, 2, 6);
        assert!(c.log_line().contains("accounting_ok=0"));
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    struct NopIo;
    impl TierIo for NopIo {
        fn h2d(&mut self, _d: *mut u8, _h: *const u8, _n: usize) -> anyhow::Result<()> {
            Ok(())
        }
        fn swap(&mut self, _d: *mut u8, _o: *mut u8, _i: *const u8, _n: usize) -> anyhow::Result<()> {
            Ok(())
        }
        fn wait_copies(&mut self) -> anyhow::Result<()> {
            Ok(())
        }
    }

    // Same shape as `tests::VecAlloc` (real memory, never dereferenced here).
    struct VecAlloc(Vec<Vec<u8>>);
    impl HostAlloc for VecAlloc {
        fn alloc_chunk(&mut self, bytes: usize) -> Option<*mut u8> {
            let mut v = vec![0u8; bytes];
            let p = v.as_mut_ptr();
            self.0.push(v);
            Some(p)
        }
        fn mem_available(&self) -> Option<u64> {
            None
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20b2_slot_index_of_key_and_release_staging_errors() {
        let mut io = NopIo;
        let mut t = HostTier::new(64, 8, 8, true, Box::new(VecAlloc(Vec::new()))).unwrap();
        assert_eq!(t.slot_index_of_key((1, 2)), None);
        let p = t.insert_demoted((1, 2), 1, &mut io).unwrap();
        let idx = t.slot_index_of_ptr(p).unwrap();
        assert_eq!(t.slot_index_of_key((1, 2)), Some(idx));
        assert_eq!(t.slot_index_of_key((9, 9)), None);
        // release_staging: unknown pointer -> the ok_or_else closure
        let mut stray = 0u8;
        let e = t.release_staging(&mut stray as *mut u8).unwrap_err();
        assert!(e.to_string().contains("unknown host slot"), "got: {e}");
        // known slot that is pending-valid, not staging
        let e = t.release_staging(p).unwrap_err();
        assert!(e.to_string().contains("not in staging"), "got: {e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpu_ring_pin_is_never_a_victim_and_survives_prefill_ring_release() {
        let mut io = NopIo;
        let mut t = HostTier::new(64, 3, 3, true, Box::new(VecAlloc(Vec::new()))).unwrap();
        for e in 0..3 {
            t.insert_demoted((0, e), 1, &mut io).unwrap();
        }
        t.begin_batch(&mut io).unwrap();
        let pinned_ptr = t.lookup((0, 0)).unwrap();
        assert!(t.pin_key_cpu((0, 0)));
        assert_eq!(t.cpu_pin_count(), 1);
        // The tier is full: every staging / demotion takes a victim and never the pinned slot.
        for round in 0..6usize {
            let p = t.take_staging(&mut io).unwrap();
            assert_ne!(p, pinned_ptr, "take_staging returned the CPU-pinned slot (round {round})");
            t.release_staging(p).unwrap();
            t.begin_batch(&mut io).unwrap();
            let q = t.insert_demoted((1, round), 1, &mut io).unwrap();
            assert_ne!(q, pinned_ptr, "insert_demoted took the CPU-pinned slot (round {round})");
            t.begin_batch(&mut io).unwrap();
            assert_eq!(t.lookup((0, 0)), Some(pinned_ptr), "pinned key dropped (round {round})");
        }
        // Prefill rings 0 and 1 release without touching the CPU ring.
        t.release_ring_pins(0);
        t.release_ring_pins(1);
        assert_eq!(t.cpu_pin_count(), 1);
        assert!(!t.ring_pins_empty(CPU_PIN_RING));
        // Promoted while pinned: held back through the prefill-ring releases, recycled by release_cpu_pins.
        let idx = t.slot_index_of_key((0, 0)).unwrap();
        assert_eq!(t.take_for_promotion((0, 0)), Some(pinned_ptr));
        assert_eq!(t.slots[idx].state, St::ReleaseAfterUnpin);
        t.release_ring_pins(0);
        t.release_ring_pins(1);
        assert_eq!(t.slots[idx].state, St::ReleaseAfterUnpin, "prefill-ring release recycled a CPU-pinned slot");
        assert!(t.release_after_unpin.contains(&idx));
        t.release_cpu_pins();
        assert_eq!(t.cpu_pin_count(), 0);
        assert_eq!(t.slots[idx].state, St::PendingFree);
        assert!(t.pending_free.contains(&idx));
        assert!(!t.release_after_unpin.contains(&idx));
    }
}
