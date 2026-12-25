// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Expert Cache — LRU VRAM cache for MoE expert weights.
//
// Flash-MoE style: instead of loading all experts per layer, cache individual
// expert weight triplets (gate/up/down) in VRAM with LRU eviction.
// On cache miss, load from the CPU-side WeightCache (host memory tier).
//
// Memory hierarchy:
//   1. VRAM cache (fast, limited ~5GB on BMG)
//   2. CPU WeightCache (host memory, always present)
//   3. GGUF file (SSD, fallback — not implemented here; WeightCache must be loaded)

#[cfg(feature = "sycl")]
use std::collections::HashMap;
#[cfg(feature = "sycl")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "sycl")]
use std::sync::Arc;
#[cfg(feature = "sycl")]
use std::sync::OnceLock;

/// `LAIATH_PROFILE_RELOAD=1` per-layer reload profiler (Task 1, #5 reload-
/// hiding). Read once and cached; when unset the whole probe is zero-cost (no
/// timers, no allocs). Records, per `prefetch_async` call, the missed-expert
/// byte count + the read/aos/soa host-time split so we can decide whether the
/// device-idle reload gap is fetch-bound or resident-but-stalling.
#[cfg(feature = "sycl")]
fn profile_reload_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| laiath_diag::diag_env!("LAIATH_PROFILE_RELOAD").is_ok())
}

/// `LAIATH_OSCAR_BATCHED_OFFLOAD_MOE==1` — the gather-free batched-offload MoE
/// path (Task 2, #5 reload-hiding). Read once and cached; mirrors the
/// `batched_offload_moe_enabled()` helper in `layers/moe.rs` (same env var,
/// same `== "1"` match) so the cache skips exactly the AOS gate+up copies the
/// consuming loop never reads. When unset, the micro-dispatch loop needs the
/// full AOS region, so the copies are kept.
#[cfg(feature = "sycl")]
fn batched_offload_moe_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("LAIATH_OSCAR_BATCHED_OFFLOAD_MOE").as_deref() == Ok("1"))
}

/// Per-miss host-time + byte accumulator for the `LAIATH_PROFILE_RELOAD` probe.
/// Only constructed when the flag is on; threaded into the upload path so the
/// timed sections (`read_expert_host`, the AOS H2D copies, `write_soa_planes`)
/// add their wall time to the matching field. Times are host-side (the copy-
/// queue H2D is async; the SOA split is host CPU) — labelled as such in output.
#[cfg(feature = "sycl")]
#[derive(Default)]
struct ReloadAccum {
    bytes: usize,
    read_ns: u128,
    aos_ns: u128,
    soa_ns: u128,
}

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{GpuError, HostBuffer};

#[cfg(feature = "sycl")]
use super::gguf::GgufFile;
#[cfg(feature = "sycl")]
use super::weights::WeightCache;

/// Key identifying a specific expert in the model.
#[cfg(feature = "sycl")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ExpertKey {
    layer: u32,
    expert: u32,
}

/// Device pointers to an expert's three weight matrices in VRAM.
#[cfg(feature = "sycl")]
#[derive(Debug, Clone, Copy)]
pub struct ExpertPtrs {
    pub gate: *const u8,  // Q4_K gate projection
    pub up: *const u8,    // Q4_K up projection
    pub down: *const u8,  // Q5_K down projection
}

/// Per-plane device base pointers + per-expert plane strides for a contiguous
/// run of `n` routed experts, gathered into the cache's SOA scratch (#5
/// batched-offload-MoE).
///
/// Each `*_d`/`*_qs`/etc. pointer is the base of plane-0 (expert 0) of a
/// contiguous `[n experts × per-expert-plane-bytes]` array in the gather
/// scratch. The matching `*_stride` is the per-expert byte size of that plane,
/// so expert `e`'s plane data lives at `base + e*stride`.
///
/// IMPORTANT for Task 2: the batched kernel `laiath_moe_fused_q4km_m` does NOT
/// consume these strides directly — it re-derives each expert's block offset
/// internally as `(eidx*nrows + row)*blocks_per_row` from `intermediate`/
/// `hidden_size`. Because this run is gathered contiguously with
/// `expert_indices = [0,1,..,n-1]`, that internal stride equals our per-expert
/// plane stride by construction. The strides here exist for the pointer-
/// arithmetic guard + so callers can sanity-check the layout.
///
/// Gate/up are always Q4_K (dtype 12) for Qwen3.6 UD-Q4_K_M. The down plane
/// set varies per layer: `down_dtype` tells the caller which down fields are
/// populated (12=Q4_K → d/dmin/scales/qs; 13=Q5_K → +qh; 14=Q6_K → ql/qh/
/// scales/d; 8=Q8_0 → scales/values). Unused down fields are null.
#[cfg(feature = "sycl")]
#[derive(Debug, Clone, Copy)]
pub struct SoaExpertRun {
    // Gate (Q4_K) planes — d/dmin/scales/qs.
    pub gate_d: *const u8,
    pub gate_dmin: *const u8,
    pub gate_scales: *const u8,
    pub gate_qs: *const u8,
    // Up (Q4_K) planes — d/dmin/scales/qs.
    pub up_d: *const u8,
    pub up_dmin: *const u8,
    pub up_scales: *const u8,
    pub up_qs: *const u8,
    // Down planes. Which fields are non-null depends on `down_dtype`:
    //   12 (Q4_K): down_d, down_dmin, down_scales, down_qs
    //   13 (Q5_K): down_d, down_dmin, down_scales, down_qh, down_qs
    //   14 (Q6_K): down_ql, down_qh, down_scales, down_d
    //    8 (Q8_0): down_scales (fp16), down_qs (i8 values)
    pub down_d: *const u8,
    pub down_dmin: *const u8,
    pub down_scales: *const u8,
    pub down_qh: *const u8,
    pub down_qs: *const u8,
    pub down_ql: *const u8,
    /// ggml dtype code of the down projection (8/12/13/14).
    pub down_dtype: u32,
    /// Per-expert byte size of one gate/up plane *element kind*. Distinct
    /// strides per plane kind (d=2B/blk, dmin=2B/blk, scales=12B/blk, qs=128
    /// B/blk × blocks_per_expert). Exposed as the four gate/up plane strides:
    pub gate_d_stride: usize,
    pub gate_dmin_stride: usize,
    pub gate_scales_stride: usize,
    pub gate_qs_stride: usize,
    pub up_d_stride: usize,
    pub up_dmin_stride: usize,
    pub up_scales_stride: usize,
    pub up_qs_stride: usize,
    /// Per-expert byte sizes of the down planes (interpretation per down_dtype).
    pub down_d_stride: usize,
    pub down_dmin_stride: usize,
    pub down_scales_stride: usize,
    pub down_qh_stride: usize,
    pub down_qs_stride: usize,
    pub down_ql_stride: usize,
    /// Number of experts in this run (== expert_ids.len()).
    pub n: usize,
}

/// Per-slot metadata in the VRAM cache.
#[cfg(feature = "sycl")]
struct CacheSlot {
    key: Option<ExpertKey>,
    lru_tick: u64,
    /// SOA plane layout written into this slot's SOA region at upload time
    /// (#5). `None` until the slot is first filled. Per-projection dtype +
    /// per-plane byte sizes vary per layer (down is Q4_K/Q5_K/Q6_K/Q8_0),
    /// so each slot records its own layout for the gather.
    soa: Option<SoaSlotLayout>,
}

/// Per-slot SOA plane geometry, recorded when the slot is filled (#5).
///
/// Offsets are relative to the slot's SOA region base (`pool + slot*slot_bytes
/// + soa_off`). Plane sizes are per-expert byte sizes for THIS expert's actual
/// dtype. The down planes are interpreted per `down_dtype` (see [`SoaExpertRun`]).
#[cfg(feature = "sycl")]
#[derive(Clone, Copy)]
struct SoaSlotLayout {
    // gate (Q4_K): d, dmin, scales, qs
    gate_d_off: usize, gate_dmin_off: usize, gate_scales_off: usize, gate_qs_off: usize,
    gate_d_sz: usize, gate_dmin_sz: usize, gate_scales_sz: usize, gate_qs_sz: usize,
    // up (Q4_K): d, dmin, scales, qs
    up_d_off: usize, up_dmin_off: usize, up_scales_off: usize, up_qs_off: usize,
    up_d_sz: usize, up_dmin_sz: usize, up_scales_sz: usize, up_qs_sz: usize,
    // down (dtype-dependent). For Q4_K/Q5_K: d,dmin,scales,(qh),qs.
    // For Q6_K: ql,qh,scales,d. For Q8_0: scales,qs(=values).
    down_dtype: u32,
    down_a_off: usize, down_b_off: usize, down_c_off: usize, down_d_off: usize, down_e_off: usize,
    down_a_sz: usize, down_b_sz: usize, down_c_sz: usize, down_d_sz: usize, down_e_sz: usize,
}

/// Configuration for the expert cache.
#[cfg(feature = "sycl")]
pub struct ExpertCacheConfig {
    /// Maximum VRAM bytes to use for expert caching.
    pub vram_budget: usize,
    /// Per-expert byte sizes (derived from model geometry).
    pub gate_exp_bytes: usize,
    pub up_exp_bytes: usize,
    pub down_exp_bytes: usize,
    /// Model dimensions.
    pub n_experts: usize,
    pub n_layers: usize,
}

/// Minimum size of the scattered-kernel pointer scratch (one token's arrays fit easily).
pub const SCATTERED_PTR_SCRATCH_MIN: usize = 4096;
/// Plane pointer arrays a scattered `_m` MoE call uploads at most (gate 4 + up 4 + down <= 5).
pub const SCATTERED_PTR_ARRAYS: usize = 13;

/// Bytes the scattered pointer scratch needs for `n_total` = tokens x experts slots
/// (`SCATTERED_PTR_ARRAYS` arrays of `n_total` 8-byte pointers).
pub fn scattered_ptr_scratch_bytes(n_total: usize) -> usize {
    SCATTERED_PTR_ARRAYS * n_total * 8
}

/// Allocation size for a request of `bytes`: at least `SCATTERED_PTR_SCRATCH_MIN`, 4 KiB multiple.
pub fn scattered_ptr_scratch_capacity(bytes: usize) -> usize {
    bytes.max(SCATTERED_PTR_SCRATCH_MIN).div_ceil(4096) * 4096
}

/// LRU cache of MoE expert weights in VRAM.
///
/// Owns a contiguous VRAM allocation divided into fixed-size slots.
/// When an expert is requested and not cached, the LRU slot is evicted
/// and the new expert's weights are uploaded from host memory.
///
/// # SOA slot layout (#5 batched-offload-MoE)
///
/// Each slot stores the expert TWICE, at fixed per-slot offsets:
///
///   `[ AOS region (gate|up|down raw quant bytes) | SOA region ]`
///
/// * The **AOS region** (offset 0, `aos_bytes`) is the legacy `[gate|up|down]`
///   packed-quant layout consumed by [`ExpertCache::get_expert`] /
///   [`ExpertPtrs`] — the per-expert micro-dispatch path, left untouched.
/// * The **SOA region** (offset `soa_off`, `soa_bytes`) holds the SAME expert's
///   gate/up/down already split into K-quant planes (`d|dmin|scales|qs[|qh]`,
///   or `ql|qh|scales|d` for Q6_K, or `scales|values` for Q8_0), in block-major
///   order — exactly the layout the batched kernel
///   `laiath_moe_fused_q4km_m` reads. **The AOS→SOA split runs ONCE here, at
///   cache-miss upload time** (see [`ExpertCache::write_soa_planes`]); it is
///   never re-done per token. This is the load-bearing decision: a per-token
///   split would force a device→host→device round-trip (the regression that
///   sank OSCAR level-2 and R97n batched-dequant).
///
/// Storing both regions costs ~2× slot bytes; acceptable per the plan's memory
/// note (the cache is LRU; fewer slots fit but coverage degrades gracefully).
///
/// Because LRU scatters an arbitrary run of N experts across non-consecutive
/// slots, the slots themselves do NOT give the batched kernel a uniform stride.
/// So [`ExpertCache::soa_run`] performs a cheap **device→device gather**: it
/// copies the N active experts' SOA planes out of their (scattered) slots into
/// a contiguous per-plane scratch (`gather_ptr`), then returns plane bases into
/// that scratch with `expert_indices = [0..n)`. This is N×(few) device-to-device
/// memcpys — far cheaper than the 40 micro-dispatches it replaces, and with no
/// host round-trip. (Design "layout B" of the plan; "layout A" — striding the
/// LRU slots directly — fails because the run's experts are not consecutive.)
#[cfg(feature = "sycl")]
pub struct ExpertCache {
    /// Base device pointer for the cache pool (owned, freed on drop).
    pool_ptr: *mut u8,
    /// Pinned host buffer for staging async copies.
    staging: HostBuffer,
    /// Per-slot metadata.
    slots: Vec<CacheSlot>,
    /// Map from expert key to slot index.
    key_to_slot: HashMap<ExpertKey, usize>,
    /// LRU tick counter.
    tick: u64,
    /// Per-expert weight sizes.
    gate_exp_bytes: usize,
    up_exp_bytes: usize,
    down_exp_bytes: usize,
    /// Number of experts per layer — used to derive each tensor's true
    /// per-expert stride from its total byte size (dtype varies per layer).
    n_experts: usize,
    /// Aligned slot size (AOS region + SOA region).
    slot_bytes: usize,
    /// Per-slot offset of the SOA region (== the 256-aligned AOS region size;
    /// SOA region begins right after the legacy AOS [gate|up|down] region).
    soa_off: usize,
    n_slots: usize,
    /// Device→device gather scratch for the batched path (#5). Sized for
    /// `gather_capacity` experts worth of one full SOA region. Lazily allocated
    /// on the first `soa_run` call (so the legacy path pays nothing). Holds the
    /// N active experts' SOA planes laid out contiguously per plane.
    gather_ptr: *mut u8,
    gather_capacity: usize,
    /// Small device scratch for scattered-kernel pointer arrays (up to 13 plane
    /// arrays × tokens × experts × 8 bytes/ptr). Lazily allocated on first
    /// scattered kernel call, 4096 B minimum, grown (never shrunk) by
    /// `ensure_scattered_ptr_scratch_bytes` when a multi-token batch needs more
    /// (mc=2 MTP K=2 verify = 6 tokens x 8 experts x 12 arrays x 8 B = 4608 B).
    /// The pointer arrays MUST reside in device memory because the GPU kernel
    /// reads them asynchronously — host-stack Vecs would be freed before the
    /// kernel executes.
    scattered_ptr_scratch: *mut u8,
    scattered_ptr_capacity: usize,
    /// Cumulative cache-hit count. Held as `Arc<AtomicU64>` so the
    /// [`ServerMetrics`] aggregator (issue #75) can clone a reader handle
    /// without locking the cache itself; increments stay `Relaxed` because
    /// the engine task is the sole writer.
    pub hits: Arc<AtomicU64>,
    /// Cumulative cache-miss count. Same rationale as [`Self::hits`].
    pub misses: Arc<AtomicU64>,
    /// `true` iff the gather-free batched-offload MoE path is active
    /// (`LAIATH_OSCAR_BATCHED_OFFLOAD_MOE==1`). On that path the gate+up
    /// projections are served exclusively from the SOA planes
    /// (`soa_slot_planes` + the fused `gate_up_swiglu_q4k_soa_fused` kernel),
    /// so the AOS gate+up copies into VRAM are never read → skipped here to
    /// drop ~2/3 of the per-miss AOS H2D copy (Task 2, #5 reload-hiding).
    /// The AOS **down** copy is KEPT unconditionally: the gather-free down step
    /// reads SOA only for dtype 12/14 and falls back to the AOS `ptrs.down` for
    /// Q5_K(13)/Q8_0(8), which dominate Qwen3.6 UD layers.
    skip_aos_gate_up: bool,
}

/// Compute the per-plane base offsets in the SOA gather scratch (#5).
///
/// Pure (GPU-free) so the pointer-arithmetic contract the batched kernel
/// relies on can be unit-tested without a device. Given each plane kind's
/// per-expert byte size and the run length `n`, returns the byte offset of
/// plane `i`'s expert-0 data. Each plane is laid out as `n` contiguous
/// per-expert chunks, so expert `e`'s plane data is at
/// `offset[i] + e * plane_sizes[i]` — exactly what `soa_run` returns as
/// `base + e*stride` and what the kernel re-derives internally.
#[cfg(feature = "sycl")]
pub(crate) fn soa_scratch_plane_offsets<const K: usize>(
    plane_sizes: &[usize; K],
    n: usize,
) -> [usize; K] {
    let mut offs = [0usize; K];
    let mut acc = 0usize;
    let mut i = 0;
    while i < K {
        offs[i] = acc;
        acc += plane_sizes[i] * n;
        i += 1;
    }
    offs
}

#[cfg(feature = "sycl")]
impl ExpertCache {
    /// Create a new expert cache with the given VRAM budget.
    pub fn new(config: &ExpertCacheConfig) -> Result<Self, GpuError> {
        // Slot layout: [AOS region (gate|up|down)] then [SOA region], each 256-
        // aligned for GPU access patterns. The SOA region holds the same expert
        // split into K-quant planes (#5). The split of one packed K-quant block
        // into planes is byte-for-byte size-preserving (Q4_K 144B -> 2+2+12+128;
        // Q5_K 176B -> 2+2+12+32+128; Q6_K 210B -> 128+64+16+2; Q8_0 34B ->
        // 2+32), so the SOA region needs at most the AOS region's bytes. Reserve
        // the same size, 256-aligned, for plane-start alignment headroom.
        let raw_slot = config.gate_exp_bytes + config.up_exp_bytes + config.down_exp_bytes;
        let aos_bytes = (raw_slot + 255) & !255;
        let soa_off = aos_bytes; // SOA region begins right after the AOS region
        let soa_bytes = (raw_slot + 255) & !255;
        let slot_bytes = aos_bytes + soa_bytes; // store both AOS + SOA per slot

        let n_slots = config.vram_budget / slot_bytes;
        if n_slots == 0 {
            return Err(GpuError::AllocFailed(config.vram_budget));
        }

        let pool_size = n_slots * slot_bytes;
        let pool_ptr = laiath_kernels::gpu::raw_malloc_device(pool_size);
        if pool_ptr.is_null() {
            return Err(GpuError::AllocFailed(pool_size));
        }

        let staging = HostBuffer::new(raw_slot)?;
        let slots = (0..n_slots).map(|_| CacheSlot { key: None, lru_tick: 0, soa: None }).collect();

        eprintln!("[expert_cache] Initialized: {} slots x {:.1} KB = {:.1} MB VRAM",
            n_slots, slot_bytes as f64 / 1024.0, pool_size as f64 / 1024.0 / 1024.0);
        eprintln!("[expert_cache] Coverage: {:.0}% of {} total expert instances",
            100.0 * n_slots as f64 / (config.n_experts * config.n_layers) as f64,
            config.n_experts * config.n_layers);
        memtrace_alloc!(scope = "expert_cache.init", bytes = pool_size, device = "gpu");

        Ok(Self {
            pool_ptr,
            staging,
            slots,
            key_to_slot: HashMap::with_capacity(n_slots),
            tick: 0,
            gate_exp_bytes: config.gate_exp_bytes,
            up_exp_bytes: config.up_exp_bytes,
            down_exp_bytes: config.down_exp_bytes,
            n_experts: config.n_experts,
            slot_bytes,
            soa_off,
            n_slots,
            gather_ptr: std::ptr::null_mut(),
            gather_capacity: 0,
            scattered_ptr_scratch: std::ptr::null_mut(),
            scattered_ptr_capacity: 0,
            hits: Arc::new(AtomicU64::new(0)),
            misses: Arc::new(AtomicU64::new(0)),
            skip_aos_gate_up: batched_offload_moe_enabled(),
        })
    }

    /// Zero-slot placeholder for table mode (task 10-10-dgpu-smoe-perf, plan §3.4): no VRAM pool, no
    /// slots; every lookup misses and `get_expert` must never be called (the table branch of the
    /// streaming MoE does not touch the cache).
    pub fn new_unused() -> Result<Self, GpuError> {
        Ok(Self {
            pool_ptr: std::ptr::null_mut(),
            staging: HostBuffer::new(4096)?,
            slots: Vec::new(),
            key_to_slot: HashMap::new(),
            tick: 0,
            gate_exp_bytes: 0,
            up_exp_bytes: 0,
            down_exp_bytes: 0,
            n_experts: 0,
            slot_bytes: 0,
            soa_off: 0,
            n_slots: 0,
            gather_ptr: std::ptr::null_mut(),
            gather_capacity: 0,
            scattered_ptr_scratch: std::ptr::null_mut(),
            scattered_ptr_capacity: 0,
            hits: Arc::new(AtomicU64::new(0)),
            misses: Arc::new(AtomicU64::new(0)),
            skip_aos_gate_up: false,
        })
    }

    /// Get device pointers for an expert, loading from host if not cached.
    pub fn get_expert(
        &mut self,
        layer: usize,
        expert_idx: usize,
        weight_cache: &WeightCache,
        gguf: &GgufFile,
    ) -> Result<ExpertPtrs, anyhow::Error> {
        let key = ExpertKey { layer: layer as u32, expert: expert_idx as u32 };
        self.tick += 1;
        let t0 = std::time::Instant::now();

        // Cache hit?
        if let Some(&slot_idx) = self.key_to_slot.get(&key) {
            self.slots[slot_idx].lru_tick = self.tick;
            self.hits.fetch_add(1, Ordering::Relaxed);
            // K-086 (deleted, no replacement, issue #1177) `expert_load` event — DEBUG. `source=hot_cache` for
            // in-VRAM hits. Latency is ~0 here but we still emit for
            // parity so consumers can build a unified time-series.
            tracing::debug!(
                event = "expert_load",
                expert_id = expert_idx as u32,
                layer_idx = layer as u32,
                latency_us = t0.elapsed().as_micros() as u64,
                source = "hot_cache",
            );
            return Ok(self.slot_ptrs(slot_idx));
        }

        // Cache miss.
        self.misses.fetch_add(1, Ordering::Relaxed);
        let slot_idx = self.find_evict_slot();

        // Evict old occupant.
        if let Some(old_key) = self.slots[slot_idx].key.take() {
            // K-086 (deleted, no replacement, issue #1177) `expert_evict` event — DEBUG. `reason=capacity`:
            // the cache was full so the LRU slot had to make room.
            // LRU rank is derivable from the current tick minus the
            // evictee's tick; we report the absolute tick so post-hoc
            // rank-order reconstruction is trivial.
            let lru_rank = self.slots[slot_idx].lru_tick;
            tracing::debug!(
                event = "expert_evict",
                expert_id = old_key.expert,
                layer_idx = old_key.layer,
                lru_rank = lru_rank,
                reason = "capacity",
            );
            self.key_to_slot.remove(&old_key);
        }

        // Load from host -> VRAM (synchronous).
        let soa = self.upload_expert_sync(layer, expert_idx, slot_idx, weight_cache, gguf)?;

        self.slots[slot_idx].key = Some(key);
        self.slots[slot_idx].lru_tick = self.tick;
        self.slots[slot_idx].soa = Some(soa);
        self.key_to_slot.insert(key, slot_idx);

        // K-086 (deleted, no replacement, issue #1177) `expert_load` event — DEBUG. `source=mmap_warm`: the
        // WeightCache is mmap-backed off the GGUF file, so a miss
        // reads from page-cache-warm host memory (no cold SSD
        // read). True cold-SSD path (`source=cold_ssd`) would require
        // a tier-3 expert store which doesn't exist yet in LAIATH —
        // flagged as a follow-up in K-086 (deleted, no replacement, issue #1177).
        tracing::debug!(
            event = "expert_load",
            expert_id = expert_idx as u32,
            layer_idx = layer as u32,
            latency_us = t0.elapsed().as_micros() as u64,
            source = "mmap_warm",
        );

        Ok(self.slot_ptrs(slot_idx))
    }

    /// Prefetch experts for a future layer. Uses async H2D to overlap with compute.
    /// Returns number of cache misses that triggered uploads.
    pub fn prefetch(
        &mut self,
        layer: usize,
        expert_indices: &[usize],
        weight_cache: &WeightCache,
        gguf: &GgufFile,
    ) -> Result<usize, anyhow::Error> {
        let mut uploaded = 0;
        for &expert_idx in expert_indices {
            let key = ExpertKey { layer: layer as u32, expert: expert_idx as u32 };
            if let Some(&slot_idx) = self.key_to_slot.get(&key) {
                self.tick += 1;
                self.slots[slot_idx].lru_tick = self.tick;
                continue;
            }

            self.tick += 1;
            let slot_idx = self.find_evict_slot();
            if let Some(old_key) = self.slots[slot_idx].key.take() {
                self.key_to_slot.remove(&old_key);
            }

            let soa = self.upload_expert_async(layer, expert_idx, slot_idx, weight_cache, gguf)?;

            self.slots[slot_idx].key = Some(key);
            self.slots[slot_idx].lru_tick = self.tick;
            self.slots[slot_idx].soa = Some(soa);
            self.key_to_slot.insert(key, slot_idx);
            uploaded += 1;
        }
        Ok(uploaded)
    }

    /// Prefetch experts using the dedicated copy queue (true async, overlaps with compute).
    /// Must call `sync_prefetch()` before reading the prefetched data.
    pub fn prefetch_async(
        &mut self,
        layer: usize,
        expert_indices: &[usize],
        weight_cache: &WeightCache,
        gguf: &GgufFile,
    ) -> Result<usize, anyhow::Error> {
        // LAIATH_PROFILE_RELOAD (Task 1): when on, accumulate this call's missed-
        // expert bytes + read/aos/soa host-time split and emit one [RELOAD] line.
        let prof = profile_reload_enabled();
        let mut accum = if prof { Some(ReloadAccum::default()) } else { None };

        let mut uploaded = 0;
        for &expert_idx in expert_indices {
            let key = ExpertKey { layer: layer as u32, expert: expert_idx as u32 };
            if let Some(&slot_idx) = self.key_to_slot.get(&key) {
                self.tick += 1;
                self.slots[slot_idx].lru_tick = self.tick;
                continue;
            }

            self.tick += 1;
            let slot_idx = self.find_evict_slot();
            if let Some(old_key) = self.slots[slot_idx].key.take() {
                self.key_to_slot.remove(&old_key);
            }

            let soa = self.upload_expert_copy_queue(
                layer, expert_idx, slot_idx, weight_cache, gguf, accum.as_mut(),
            )?;

            self.slots[slot_idx].key = Some(key);
            self.slots[slot_idx].lru_tick = self.tick;
            self.slots[slot_idx].soa = Some(soa);
            self.key_to_slot.insert(key, slot_idx);
            uploaded += 1;
        }

        if let Some(a) = accum {
            eprintln!(
                "[RELOAD] layer={} n_req={} misses={} bytes={} read_ms={:.3} aos_ms={:.3} soa_ms={:.3}",
                layer,
                expert_indices.len(),
                uploaded,
                a.bytes,
                a.read_ns as f64 / 1.0e6,
                a.aos_ns as f64 / 1.0e6,
                a.soa_ns as f64 / 1.0e6,
            );
        }
        Ok(uploaded)
    }

    /// Insert a barrier on the compute queue that depends on all pending copy events.
    pub fn sync_prefetch(&self) {
        laiath_kernels::gpu::depend_on_copies();
    }

    /// Log cache hit/miss statistics.
    ///
    /// Behind the `expert-cache-debug` feature flag: when disabled the
    /// eprintln! is silent (issue #74 — the `ServerMetrics` aggregator
    /// replaces the old stderr firehose). The `snapshot()` accessor below
    /// is the structured replacement used by the engine task.
    pub fn report_stats(&self) {
        #[cfg(feature = "expert-cache-debug")]
        {
            let hits = self.hits.load(Ordering::Relaxed);
            let misses = self.misses.load(Ordering::Relaxed);
            let total = hits + misses;
            if total > 0 {
                eprintln!("[expert_cache] hits={}, misses={}, hit_rate={:.1}%, slots={}/{}",
                    hits, misses,
                    100.0 * hits as f64 / total as f64,
                    self.key_to_slot.len(), self.n_slots);
            }
        }
    }

    /// Structured snapshot of cumulative cache statistics (issue #74).
    /// Returns `(hits, misses)` — the ServerMetrics aggregator mirrors these
    /// cumulative counts rather than delta-incrementing.
    pub fn snapshot(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }

    /// Shared reader handle to the cumulative hit counter (issue #75).
    /// The [`ServerMetrics`] aggregator clones this Arc once at engine
    /// start and polls it from the engine task without touching the cache.
    pub fn hits_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.hits)
    }

    /// Shared reader handle to the cumulative miss counter (issue #75).
    /// Paired with [`Self::hits_counter`].
    pub fn misses_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.misses)
    }

    pub fn reset_stats(&mut self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
    }

    // ---- internal ----

    fn slot_ptrs(&self, slot_idx: usize) -> ExpertPtrs {
        let base = unsafe { self.pool_ptr.add(slot_idx * self.slot_bytes) };
        ExpertPtrs {
            gate: base as *const u8,
            up: unsafe { base.add(self.gate_exp_bytes) as *const u8 },
            down: unsafe { base.add(self.gate_exp_bytes + self.up_exp_bytes) as *const u8 },
        }
    }

    fn find_evict_slot(&self) -> usize {
        // Prefer free slots first.
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.key.is_none() {
                return i;
            }
        }
        // Evict LRU.
        self.slots.iter().enumerate()
            .min_by_key(|(_, s)| s.lru_tick)
            .map(|(i, _)| i)
            .expect("ExpertCache invariant: n_slots > 0")
    }

    fn upload_expert_sync(
        &self,
        layer: usize,
        expert_idx: usize,
        slot_idx: usize,
        weight_cache: &WeightCache,
        gguf: &GgufFile,
    ) -> Result<SoaSlotLayout, anyhow::Error> {
        // E' AOS-never-invoked guard: this function always issues an AOS H2D
        // copy (at least for down). Under MoE SSD-offload every call site
        // must route through `*_ssd` variants instead (see moe_qwen.rs's
        // `ssd_mode` branch, which never calls `get_expert`/this function) —
        // reaching here while SSD-offload is ON means a call site regressed.
        debug_assert!(
            !super::expert_ssd_store::moe_ssd_enabled(),
            "upload_expert_sync (AOS path) must never run under MoE SSD-offload"
        );
        let (gate_host, up_host, down_host) = self.read_expert_host(layer, expert_idx, weight_cache, gguf)?;
        let ptrs = self.slot_ptrs(slot_idx);

        let copy_h2d = |dst: *const u8, src: &[u8]| -> Result<(), GpuError> {
            let rc = laiath_kernels::gpu::raw_memcpy_h2d(dst as *mut u8, src.as_ptr(), src.len());
            if rc != 0 { Err(GpuError::MemcpyFailed { h2d: true, bytes: src.len() }) }
            else { Ok(()) }
        };

        // Legacy AOS region (offset 0). On the gather-free path the gate+up are
        // served from SOA → their AOS copies are never read, so skip them
        // (Task 2, #5). KEEP the AOS down copy: gather-free down reads it for
        // Q5_K(13)/Q8_0(8). When the micro-dispatch loop is active, all three
        // are read → copy all three.
        if !self.skip_aos_gate_up {
            copy_h2d(ptrs.gate, gate_host)?;
            copy_h2d(ptrs.up, up_host)?;
        }
        copy_h2d(ptrs.down, down_host)?;

        // SOA region (#5): split once here, on this cache-miss upload.
        self.write_soa_planes(slot_idx, gate_host, up_host, down_host, gguf, layer)
    }

    fn upload_expert_async(
        &self,
        layer: usize,
        expert_idx: usize,
        slot_idx: usize,
        weight_cache: &WeightCache,
        gguf: &GgufFile,
    ) -> Result<SoaSlotLayout, anyhow::Error> {
        // E' AOS-never-invoked guard — see `upload_expert_sync`'s comment.
        debug_assert!(
            !super::expert_ssd_store::moe_ssd_enabled(),
            "upload_expert_async (AOS path) must never run under MoE SSD-offload"
        );
        let (gate_host, up_host, down_host) = self.read_expert_host(layer, expert_idx, weight_cache, gguf)?;

        if self.skip_aos_gate_up {
            // Gather-free path: gate+up AOS are never read (served from SOA), so
            // stage + copy ONLY the AOS down region (Task 2, #5). It must land at
            // the same offset `slot_ptrs().down` points to: gate_exp_bytes +
            // up_exp_bytes within the slot.
            debug_assert!(down_host.len() <= self.staging.size());
            unsafe { self.staging.write(0, down_host); }
            let dst = unsafe {
                self.pool_ptr.add(slot_idx * self.slot_bytes
                    + self.gate_exp_bytes + self.up_exp_bytes)
            };
            self.staging.async_copy_to_device(dst, 0, down_host.len())?;
        } else {
            let total = gate_host.len() + up_host.len() + down_host.len();
            debug_assert!(total <= self.staging.size());

            unsafe {
                self.staging.write(0, gate_host);
                self.staging.write(gate_host.len(), up_host);
                self.staging.write(gate_host.len() + up_host.len(), down_host);
            }

            // Single async copy of the AOS region for the whole expert slot.
            let dst = unsafe { self.pool_ptr.add(slot_idx * self.slot_bytes) };
            self.staging.async_copy_to_device(dst, 0, total)?;
        }

        // SOA region (#5): split once here (host-side split + H2D copies).
        self.write_soa_planes(slot_idx, gate_host, up_host, down_host, gguf, layer)
    }

    fn upload_expert_copy_queue(
        &self,
        layer: usize,
        expert_idx: usize,
        slot_idx: usize,
        weight_cache: &WeightCache,
        gguf: &GgufFile,
        // LAIATH_PROFILE_RELOAD: when Some, this miss's read/aos/soa host-times
        // + byte count are added in. None = zero-cost (no Instant calls).
        mut accum: Option<&mut ReloadAccum>,
    ) -> Result<SoaSlotLayout, anyhow::Error> {
        // E' AOS-never-invoked guard — see `upload_expert_sync`'s comment.
        // (SSD-offload's prefetch path calls `upload_expert_copy_queue_ssd`
        // instead — see `prefetch_async_ssd`.)
        debug_assert!(
            !super::expert_ssd_store::moe_ssd_enabled(),
            "upload_expert_copy_queue (AOS path) must never run under MoE SSD-offload"
        );
        // (a) read_expert_host slice-touch (FIRST TOUCH = SSD/page-fault proxy).
        let t_read = accum.as_ref().map(|_| std::time::Instant::now());
        let (gate_host, up_host, down_host) = self.read_expert_host(layer, expert_idx, weight_cache, gguf)?;
        if let (Some(a), Some(t)) = (accum.as_deref_mut(), t_read) {
            a.read_ns += t.elapsed().as_nanos();
            a.bytes += gate_host.len() + up_host.len() + down_host.len();
        }
        let ptrs = self.slot_ptrs(slot_idx);

        // Direct copy from WeightCache host memory to VRAM on the copy queue.
        let copy = |dst: *const u8, src: &[u8]| -> Result<(), GpuError> {
            let rc = laiath_kernels::gpu::raw_memcpy_h2d_copy_queue(dst as *mut u8, src.as_ptr(), src.len());
            if rc != 0 { Err(GpuError::MemcpyFailed { h2d: true, bytes: src.len() }) }
            else { Ok(()) }
        };

        // (b) Legacy AOS region. On the gather-free path skip gate+up (served
        // from SOA, never read); KEEP down (read by Q5_K/Q8_0 down). Time the
        // AOS H2D copies that actually run.
        let t_aos = accum.as_ref().map(|_| std::time::Instant::now());
        if !self.skip_aos_gate_up {
            copy(ptrs.gate, gate_host)?;
            copy(ptrs.up, up_host)?;
        }
        copy(ptrs.down, down_host)?;
        if let (Some(a), Some(t)) = (accum.as_deref_mut(), t_aos) {
            a.aos_ns += t.elapsed().as_nanos();
        }

        // (c) SOA region (#5): split once here, on this prefetch upload.
        let t_soa = accum.as_ref().map(|_| std::time::Instant::now());
        let layout = self.write_soa_planes(slot_idx, gate_host, up_host, down_host, gguf, layer);
        if let (Some(a), Some(t)) = (accum.as_deref_mut(), t_soa) {
            a.soa_ns += t.elapsed().as_nanos();
        }
        layout
    }

    /// Same as [`Self::prefetch_async`] but sources expert bytes from the
    /// on-disk-backed [`HostSoaPool`](super::expert_host_pool::HostSoaPool)
    /// instead of `WeightCache` — the MoE SSD-offload path
    /// (`LAIATH_MOE_SSD_ENABLE=1`, `docs/features/moe-expert-ssd-offload.md`).
    /// `WeightCache` is never touched for experts on this path, so host RSS
    /// stays bounded to the pool's capacity rather than the full mmap.
    pub fn prefetch_async_ssd(
        &mut self,
        layer: usize,
        expert_indices: &[usize],
        pool: &mut super::expert_host_pool::HostSoaPool,
        gguf: &GgufFile,
    ) -> Result<usize, anyhow::Error> {
        pool.begin_batch();
        let mut uploaded = 0;
        for &expert_idx in expert_indices {
            let key = ExpertKey { layer: layer as u32, expert: expert_idx as u32 };
            if let Some(&slot_idx) = self.key_to_slot.get(&key) {
                self.tick += 1;
                self.slots[slot_idx].lru_tick = self.tick;
                continue;
            }

            self.tick += 1;
            let slot_idx = self.find_evict_slot();
            if let Some(old_key) = self.slots[slot_idx].key.take() {
                self.key_to_slot.remove(&old_key);
            }

            let soa = self.upload_expert_copy_queue_ssd(layer, expert_idx, slot_idx, pool, gguf)?;

            self.slots[slot_idx].key = Some(key);
            self.slots[slot_idx].lru_tick = self.tick;
            self.slots[slot_idx].soa = Some(soa);
            self.key_to_slot.insert(key, slot_idx);
            uploaded += 1;
        }
        Ok(uploaded)
    }

    /// SSD-pool-sourced upload: each of gate/up/down's on-disk record holds
    /// ONLY pre-split SOA planes (same order `write_soa_planes` computes; see
    /// `expert_ssd_store::append_soa_only`) — no raw AOS bytes anywhere on
    /// this path. This does a single bulk memcpy per type into the SOA
    /// region — no re-split, no shuffle, and (per the "never AOS when SSD
    /// offload is ON" requirement) NO H2D copy into the slot's AOS region at
    /// all; `skip_aos_gate_up`/gate-up's old conditional copy and down's
    /// unconditional copy are both gone. Plane offsets/sizes within the SOA
    /// region are derived by pure arithmetic from the record length (no data
    /// touched), mirroring `write_soa_planes`'s layout exactly so `soa_run`'s
    /// gather sees an identical geometry either way.
    fn upload_expert_copy_queue_ssd(
        &self, layer: usize, expert_idx: usize, slot_idx: usize,
        pool: &mut super::expert_host_pool::HostSoaPool,
        _gguf: &GgufFile,
    ) -> Result<SoaSlotLayout, anyhow::Error> {
        let soa_base = unsafe { self.pool_ptr.add(slot_idx * self.slot_bytes + self.soa_off) };
        let copy = |dst: *const u8, src: *const u8, len: usize| -> Result<(), GpuError> {
            let rc = laiath_kernels::gpu::raw_memcpy_h2d_copy_queue(dst as *mut u8, src, len);
            if rc != 0 { Err(GpuError::MemcpyFailed { h2d: true, bytes: len }) } else { Ok(()) }
        };

        let e = pool.get_or_fetch_all(layer, expert_idx)?;
        // Gate Q4_K planes
        let nb = e.gate_len / 144; let (gd, gdm, gsc, gqs) = (nb*2, nb*2, nb*12, nb*128);
        copy(soa_base, e.data, e.gate_len)?;
        let gate_d_off = 0usize; let gate_dmin_off = gd; let gate_scales_off = gd + gdm;
        let gate_qs_off = gd + gdm + gsc;
        let gate_soa_len = e.gate_len;

        // Up Q4_K planes — after gate
        let up_base = gate_soa_len;
        let up_ptr = unsafe { e.data.add(e.gate_len) };
        let nb = e.up_len / 144; let (ud, udm, usc, uqs) = (nb*2, nb*2, nb*12, nb*128);
        copy(unsafe { soa_base.add(up_base) }, up_ptr, e.up_len)?;
        let up_d_off = up_base; let up_dmin_off = up_base + ud;
        let up_scales_off = up_base + ud + udm; let up_qs_off = up_base + ud + udm + usc;
        let up_soa_len = e.up_len;

        // Down planes — after up
        let down_base = up_base + up_soa_len;
        let down_ptr = unsafe { e.data.add(e.gate_len + e.up_len) };
        copy(unsafe { soa_base.add(down_base) }, down_ptr, e.down_len)?;
        let down_dtype = e.down_dtype;
        let (da, db, dc, dd, de, da_sz, db_sz, dc_sz, dd_sz, de_sz) = match e.down_dtype {
            12 => { let nb = e.down_len / 144; let (a,b,c,d) = (nb*2,nb*2,nb*12,nb*128);
                    (down_base, down_base+a, down_base+a+b, down_base+a+b+c, 0usize, a,b,c,d,0usize) }
            13 => { let nb = e.down_len / 176; let (a,b,c,d,e) = (nb*2,nb*2,nb*12,nb*32,nb*128);
                    (down_base, down_base+a, down_base+a+b, down_base+a+b+c, down_base+a+b+c+d, a,b,c,d,e) }
            14 => { let nb = e.down_len / 210; let (a,b,c,d) = (nb*128,nb*64,nb*16,nb*2);
                    (down_base, down_base+a, down_base+a+b, down_base+a+b+c, 0usize, a,b,c,d,0usize) }
            8  => { let nb = e.down_len / 34;
                    (down_base, down_base+nb*2, 0usize, 0usize, 0usize, nb*2, nb*32, 0usize, 0usize, 0usize) }
            _ => return Err(anyhow::anyhow!("unsupported down dtype {}", e.down_dtype)),
        };

        let layout = SoaSlotLayout {
            gate_d_off, gate_dmin_off, gate_scales_off, gate_qs_off,
            gate_d_sz: gd, gate_dmin_sz: gdm, gate_scales_sz: gsc, gate_qs_sz: gqs,
            up_d_off, up_dmin_off, up_scales_off, up_qs_off,
            up_d_sz: ud, up_dmin_sz: udm, up_scales_sz: usc, up_qs_sz: uqs,
            down_dtype,
            down_a_off: da, down_b_off: db, down_c_off: dc, down_d_off: dd, down_e_off: de,
            down_a_sz: da_sz, down_b_sz: db_sz, down_c_sz: dc_sz, down_d_sz: dd_sz, down_e_sz: de_sz,
        };
        debug_assert!(
            de + de_sz <= self.slot_bytes - self.soa_off,
            "SOA planes overflow the slot's SOA region"
        );
        Ok(layout)
    }

    /// Read expert weight slices from the CPU WeightCache (zero-copy on host side).
    fn read_expert_host<'a>(
        &self,
        layer: usize,
        expert_idx: usize,
        weight_cache: &'a WeightCache,
        gguf: &GgufFile,
    ) -> Result<(&'a [u8], &'a [u8], &'a [u8]), anyhow::Error> {
        use anyhow::Context;

        let gate_name = format!("blk.{layer}.ffn_gate_exps.weight");
        let up_name = format!("blk.{layer}.ffn_up_exps.weight");
        let down_name = format!("blk.{layer}.ffn_down_exps.weight");

        let gate_info = &gguf.tensors[
            *gguf.tensor_map.get(gate_name.as_str())
                .with_context(|| format!("tensor not found: {gate_name}"))?
        ];
        let up_info = &gguf.tensors[
            *gguf.tensor_map.get(up_name.as_str())
                .with_context(|| format!("tensor not found: {up_name}"))?
        ];
        let down_info = &gguf.tensors[
            *gguf.tensor_map.get(down_name.as_str())
                .with_context(|| format!("tensor not found: {down_name}"))?
        ];

        // Per-expert stride MUST come from each tensor's ACTUAL dtype, not the
        // fixed slot reservation (`self.*_exp_bytes`, which is the max across
        // layers). The down projection in particular is Q5_K on most layers but
        // Q6_K on some (UD quants); striding all of them at the Q5_K size reads
        // the wrong bytes for Q6_K layers and yields NaN expert outputs (#528).
        // The slot reservation is >= every actual size, so the copy fits.
        let per_expert = |info: &super::gguf::TensorInfo| -> usize {
            super::weight_util::tensor_byte_size(info) / self.n_experts.max(1)
        };
        let gate_bytes = per_expert(gate_info);
        let up_bytes = per_expert(up_info);
        let down_bytes = per_expert(down_info);
        debug_assert!(gate_bytes <= self.gate_exp_bytes, "gate expert overflows slot reservation");
        debug_assert!(up_bytes <= self.up_exp_bytes, "up expert overflows slot reservation");
        debug_assert!(down_bytes <= self.down_exp_bytes, "down expert overflows slot reservation");

        // `slice_tensor` reads the tensor's owning shard (an expert tensor of a split GGUF may sit in
        // shard 2+); the per-expert range is cut from the whole-tensor slice.
        let gate_slice = &weight_cache.slice_tensor(gate_info, gate_bytes * self.n_experts.max(1))
            [expert_idx * gate_bytes..(expert_idx + 1) * gate_bytes];
        let up_slice = &weight_cache.slice_tensor(up_info, up_bytes * self.n_experts.max(1))
            [expert_idx * up_bytes..(expert_idx + 1) * up_bytes];
        let down_slice = &weight_cache.slice_tensor(down_info, down_bytes * self.n_experts.max(1))
            [expert_idx * down_bytes..(expert_idx + 1) * down_bytes];

        Ok((gate_slice, up_slice, down_slice))
    }

    /// Split this expert's packed gate/up/down K-quant bytes into SOA planes
    /// (block-major) and copy them into the slot's SOA region at fixed offsets
    /// (#5). Runs ONCE per cache miss — never per token. Returns the recorded
    /// per-plane offsets+sizes so [`Self::soa_run`] can gather later.
    ///
    /// This is the *upload-time* SOA conversion the plan mandates: the host
    /// already holds the packed bytes (`*_host`, from the mmap'd WeightCache),
    /// so the split + H2D copy happen here with NO device→host→device round-
    /// trip. Steady-state cache hits never touch this path.
    fn write_soa_planes(
        &self,
        slot_idx: usize,
        gate_host: &[u8],
        up_host: &[u8],
        down_host: &[u8],
        gguf: &GgufFile,
        layer: usize,
    ) -> Result<SoaSlotLayout, anyhow::Error> {
        use super::weights::{split_q4k_to_soa, split_q5k_to_soa, split_q6k_to_soa};

        let soa_base = unsafe { self.pool_ptr.add(slot_idx * self.slot_bytes + self.soa_off) };
        let copy_h2d = |off: usize, src: &[u8]| -> Result<(), GpuError> {
            let dst = unsafe { soa_base.add(off) };
            let rc = laiath_kernels::gpu::raw_memcpy_h2d(dst, src.as_ptr(), src.len());
            if rc != 0 { Err(GpuError::MemcpyFailed { h2d: true, bytes: src.len() }) }
            else { Ok(()) }
        };

        // Gate + up are Q4_K (dtype 12) for Qwen3.6 UD-Q4_K_M. Split host bytes
        // into d/dmin/scales/qs and pack contiguously into the SOA region.
        let (gd, gdmin, gsc, gqs) = split_q4k_to_soa(gate_host);
        let mut off = 0usize;
        let gate_d_off = off;      off += gd.len();
        let gate_dmin_off = off;   off += gdmin.len();
        let gate_scales_off = off; off += gsc.len();
        let gate_qs_off = off;     off += gqs.len();
        copy_h2d(gate_d_off, &gd)?;
        copy_h2d(gate_dmin_off, &gdmin)?;
        copy_h2d(gate_scales_off, &gsc)?;
        copy_h2d(gate_qs_off, &gqs)?;

        let (ud, udmin, usc, uqs) = split_q4k_to_soa(up_host);
        let up_d_off = off;      off += ud.len();
        let up_dmin_off = off;   off += udmin.len();
        let up_scales_off = off; off += usc.len();
        let up_qs_off = off;     off += uqs.len();
        copy_h2d(up_d_off, &ud)?;
        copy_h2d(up_dmin_off, &udmin)?;
        copy_h2d(up_scales_off, &usc)?;
        copy_h2d(up_qs_off, &uqs)?;

        // Down dtype varies per layer (Q4_K/Q5_K/Q6_K/Q8_0). Generic slots
        // (down_a..down_e) hold the dtype's plane set in its native order:
        //   Q4_K(12): a=d, b=dmin, c=scales, d=qs            (e unused)
        //   Q5_K(13): a=d, b=dmin, c=scales, d=qh, e=qs
        //   Q6_K(14): a=ql, b=qh, c=scales, d=d              (e unused)
        //   Q8_0(8):  a=scales(fp16), b=values(i8)           (c..e unused)
        let down_name = format!("blk.{layer}.ffn_down_exps.weight");
        let down_dtype = super::weight_util::tensor_dtype(gguf, &down_name);
        let down_base = off;
        let (down_a_off, down_a_sz,
             down_b_off, down_b_sz,
             down_c_off, down_c_sz,
             down_d_off, down_d_sz,
             down_e_off, down_e_sz);
        match down_dtype {
            12 => {
                let (d, dmin, sc, qs) = split_q4k_to_soa(down_host);
                down_a_off = down_base;              down_a_sz = d.len();
                down_b_off = down_a_off + down_a_sz; down_b_sz = dmin.len();
                down_c_off = down_b_off + down_b_sz; down_c_sz = sc.len();
                down_d_off = down_c_off + down_c_sz; down_d_sz = qs.len();
                down_e_off = down_d_off + down_d_sz; down_e_sz = 0;
                copy_h2d(down_a_off, &d)?;
                copy_h2d(down_b_off, &dmin)?;
                copy_h2d(down_c_off, &sc)?;
                copy_h2d(down_d_off, &qs)?;
            }
            13 => {
                let (d, dmin, sc, qh, qs) = split_q5k_to_soa(down_host);
                down_a_off = down_base;              down_a_sz = d.len();
                down_b_off = down_a_off + down_a_sz; down_b_sz = dmin.len();
                down_c_off = down_b_off + down_b_sz; down_c_sz = sc.len();
                down_d_off = down_c_off + down_c_sz; down_d_sz = qh.len();
                down_e_off = down_d_off + down_d_sz; down_e_sz = qs.len();
                copy_h2d(down_a_off, &d)?;
                copy_h2d(down_b_off, &dmin)?;
                copy_h2d(down_c_off, &sc)?;
                copy_h2d(down_d_off, &qh)?;
                copy_h2d(down_e_off, &qs)?;
            }
            14 => {
                let (ql, qh, sc, d) = split_q6k_to_soa(down_host);
                down_a_off = down_base;              down_a_sz = ql.len();
                down_b_off = down_a_off + down_a_sz; down_b_sz = qh.len();
                down_c_off = down_b_off + down_b_sz; down_c_sz = sc.len();
                down_d_off = down_c_off + down_c_sz; down_d_sz = d.len();
                down_e_off = down_d_off + down_d_sz; down_e_sz = 0;
                copy_h2d(down_a_off, &ql)?;
                copy_h2d(down_b_off, &qh)?;
                copy_h2d(down_c_off, &sc)?;
                copy_h2d(down_d_off, &d)?;
            }
            8 => {
                // Q8_0: 34 B/block -> scales(fp16, 2B) + values(i8, 32B).
                const Q8_BLOCK: usize = 34;
                let n_blocks = down_host.len() / Q8_BLOCK;
                debug_assert_eq!(down_host.len(), n_blocks * Q8_BLOCK, "Q8_0 down: size not 34-multiple");
                let mut scales = Vec::with_capacity(n_blocks * 2);
                let mut values = Vec::with_capacity(n_blocks * 32);
                for blk in 0..n_blocks {
                    let src = &down_host[blk * Q8_BLOCK..(blk + 1) * Q8_BLOCK];
                    scales.extend_from_slice(&src[0..2]);
                    values.extend_from_slice(&src[2..34]);
                }
                down_a_off = down_base;              down_a_sz = scales.len();
                down_b_off = down_a_off + down_a_sz; down_b_sz = values.len();
                down_c_off = down_b_off + down_b_sz; down_c_sz = 0;
                down_d_off = down_c_off;             down_d_sz = 0;
                down_e_off = down_d_off;             down_e_sz = 0;
                copy_h2d(down_a_off, &scales)?;
                copy_h2d(down_b_off, &values)?;
            }
            other => {
                return Err(anyhow::anyhow!(
                    "ExpertCache SOA: unsupported down dtype {other} on layer {layer}"
                ));
            }
        }

        let layout = SoaSlotLayout {
            gate_d_off, gate_dmin_off, gate_scales_off, gate_qs_off,
            gate_d_sz: gd.len(), gate_dmin_sz: gdmin.len(),
            gate_scales_sz: gsc.len(), gate_qs_sz: gqs.len(),
            up_d_off, up_dmin_off, up_scales_off, up_qs_off,
            up_d_sz: ud.len(), up_dmin_sz: udmin.len(),
            up_scales_sz: usc.len(), up_qs_sz: uqs.len(),
            down_dtype,
            down_a_off, down_b_off, down_c_off, down_d_off, down_e_off,
            down_a_sz, down_b_sz, down_c_sz, down_d_sz, down_e_sz,
        };
        debug_assert!(
            down_e_off + down_e_sz <= self.slot_bytes - self.soa_off,
            "SOA planes overflow the slot's SOA region"
        );
        Ok(layout)
    }

    /// Gather the `expert_ids` (assumed all resident — call after prefetch +
    /// sync) into a contiguous per-plane scratch and return per-plane base
    /// pointers + per-expert strides for the batched kernel (#5, layout B).
    ///
    /// The scratch is laid out plane-by-plane: for each plane kind, all N
    /// experts' bytes are contiguous (`base + e*stride`). `expert_indices`
    /// passed to the kernel are therefore simply `[0,1,..,n-1]`.
    ///
    /// All experts in the run MUST share the same down dtype + plane sizes
    /// (true within a single layer — every expert of one layer is the same
    /// dtype). Panics in debug if a slot is missing or sizes mismatch.
    pub fn soa_run(&mut self, expert_ids: &[u32]) -> SoaExpertRun {
        let n = expert_ids.len();
        assert!(n > 0, "soa_run: empty expert run");

        // Resolve every expert's slot + its recorded SOA layout. The layout is
        // identical across a layer's experts; use the first as the template.
        // The caller addresses experts by id for the current layer; we map id
        // -> the most-recently-touched matching slot (just prefetched).
        let key0 = self.find_layer_key(expert_ids[0]);
        let slot0 = *self.key_to_slot.get(&key0)
            .expect("soa_run: expert 0 not resident (prefetch first)");
        let tmpl = self.slots[slot0].soa.expect("soa_run: slot 0 has no SOA layout");

        // Per-expert byte size of each plane kind (the gather stride).
        let g_d = tmpl.gate_d_sz;
        let g_dmin = tmpl.gate_dmin_sz;
        let g_sc = tmpl.gate_scales_sz;
        let g_qs = tmpl.gate_qs_sz;
        let u_d = tmpl.up_d_sz;
        let u_dmin = tmpl.up_dmin_sz;
        let u_sc = tmpl.up_scales_sz;
        let u_qs = tmpl.up_qs_sz;
        let d_a = tmpl.down_a_sz;
        let d_b = tmpl.down_b_sz;
        let d_c = tmpl.down_c_sz;
        let d_d = tmpl.down_d_sz;
        let d_e = tmpl.down_e_sz;

        // Per-expert total of all planes; scratch holds N experts' worth.
        let per_expert: usize = g_d + g_dmin + g_sc + g_qs
            + u_d + u_dmin + u_sc + u_qs
            + d_a + d_b + d_c + d_d + d_e;
        self.ensure_gather_capacity(per_expert * n);

        // Plane-contiguous layout in the scratch: lay each plane kind for ALL
        // experts before the next plane kind, so `base + e*stride` works.
        // Offsets computed by the pure (GPU-free, unit-tested) helper.
        let plane_sizes = [g_d, g_dmin, g_sc, g_qs,
                           u_d, u_dmin, u_sc, u_qs,
                           d_a, d_b, d_c, d_d, d_e];
        let offs = soa_scratch_plane_offsets(&plane_sizes, n);
        let [gate_d_o, gate_dmin_o, gate_scales_o, gate_qs_o,
             up_d_o, up_dmin_o, up_scales_o, up_qs_o,
             down_a_o, down_b_o, down_c_o, down_d_o, down_e_o] = offs;

        // Device→device copy each expert's planes from its slot into scratch.
        let gptr = self.gather_ptr;
        for (e, &eid) in expert_ids.iter().enumerate() {
            let key = self.find_layer_key(eid);
            let slot = *self.key_to_slot.get(&key)
                .expect("soa_run: expert not resident (prefetch first)");
            let sl = self.slots[slot].soa.expect("soa_run: slot has no SOA layout");
            debug_assert_eq!(sl.down_dtype, tmpl.down_dtype, "soa_run: mixed down dtype in run");
            let src_base = unsafe { self.pool_ptr.add(slot * self.slot_bytes + self.soa_off) };

            // (src_off_in_slot, dst_plane_off_in_scratch, per_expert_size)
            let copies: [(usize, usize, usize); 13] = [
                (sl.gate_d_off,     gate_d_o,      g_d),
                (sl.gate_dmin_off,  gate_dmin_o,   g_dmin),
                (sl.gate_scales_off,gate_scales_o, g_sc),
                (sl.gate_qs_off,    gate_qs_o,     g_qs),
                (sl.up_d_off,       up_d_o,        u_d),
                (sl.up_dmin_off,    up_dmin_o,     u_dmin),
                (sl.up_scales_off,  up_scales_o,   u_sc),
                (sl.up_qs_off,      up_qs_o,       u_qs),
                (sl.down_a_off,     down_a_o,      d_a),
                (sl.down_b_off,     down_b_o,      d_b),
                (sl.down_c_off,     down_c_o,      d_c),
                (sl.down_d_off,     down_d_o,      d_d),
                (sl.down_e_off,     down_e_o,      d_e),
            ];
            for &(src_off, dst_plane_off, sz) in copies.iter() {
                if sz == 0 { continue; }
                let src = unsafe { src_base.add(src_off) };
                let dst = unsafe { gptr.add(dst_plane_off + e * sz) };
                // Async: the in-order main queue serializes these copies before
                // the gather scratch is read by the batched kernel that follows
                // on the same queue, so a per-copy drain is wasted. Issuing all
                // ~104 (planes×experts) copies async and letting the next kernel
                // imply the single drain removes the ~2.7 ms of per-copy submit
                // latency that made the batched path slower than micro-dispatch.
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(dst, src, sz as i64)
                };
                debug_assert_eq!(rc, 0, "soa_run: d2d gather copy failed");
            }
        }

        // Map generic down planes back to the named SoaExpertRun fields per dtype.
        let p = |off: usize, sz: usize| -> *const u8 {
            if sz == 0 { std::ptr::null() } else { unsafe { gptr.add(off) as *const u8 } }
        };
        let (down_d, down_dmin, down_scales, down_qh, down_qs, down_ql);
        let (down_d_st, down_dmin_st, down_scales_st, down_qh_st, down_qs_st, down_ql_st);
        match tmpl.down_dtype {
            12 => {
                // a=d, b=dmin, c=scales, d=qs
                down_d = p(down_a_o, d_a); down_d_st = d_a;
                down_dmin = p(down_b_o, d_b); down_dmin_st = d_b;
                down_scales = p(down_c_o, d_c); down_scales_st = d_c;
                down_qs = p(down_d_o, d_d); down_qs_st = d_d;
                down_qh = std::ptr::null(); down_qh_st = 0;
                down_ql = std::ptr::null(); down_ql_st = 0;
            }
            13 => {
                // a=d, b=dmin, c=scales, d=qh, e=qs
                down_d = p(down_a_o, d_a); down_d_st = d_a;
                down_dmin = p(down_b_o, d_b); down_dmin_st = d_b;
                down_scales = p(down_c_o, d_c); down_scales_st = d_c;
                down_qh = p(down_d_o, d_d); down_qh_st = d_d;
                down_qs = p(down_e_o, d_e); down_qs_st = d_e;
                down_ql = std::ptr::null(); down_ql_st = 0;
            }
            14 => {
                // a=ql, b=qh, c=scales, d=d
                down_ql = p(down_a_o, d_a); down_ql_st = d_a;
                down_qh = p(down_b_o, d_b); down_qh_st = d_b;
                down_scales = p(down_c_o, d_c); down_scales_st = d_c;
                down_d = p(down_d_o, d_d); down_d_st = d_d;
                down_dmin = std::ptr::null(); down_dmin_st = 0;
                down_qs = std::ptr::null(); down_qs_st = 0;
            }
            8 => {
                // a=scales, b=values(->qs)
                down_scales = p(down_a_o, d_a); down_scales_st = d_a;
                down_qs = p(down_b_o, d_b); down_qs_st = d_b;
                down_d = std::ptr::null(); down_d_st = 0;
                down_dmin = std::ptr::null(); down_dmin_st = 0;
                down_qh = std::ptr::null(); down_qh_st = 0;
                down_ql = std::ptr::null(); down_ql_st = 0;
            }
            _ => unreachable!("write_soa_planes rejects other down dtypes"),
        }

        SoaExpertRun {
            gate_d: p(gate_d_o, g_d), gate_dmin: p(gate_dmin_o, g_dmin),
            gate_scales: p(gate_scales_o, g_sc), gate_qs: p(gate_qs_o, g_qs),
            up_d: p(up_d_o, u_d), up_dmin: p(up_dmin_o, u_dmin),
            up_scales: p(up_scales_o, u_sc), up_qs: p(up_qs_o, u_qs),
            down_d, down_dmin, down_scales, down_qh, down_qs, down_ql,
            down_dtype: tmpl.down_dtype,
            gate_d_stride: g_d, gate_dmin_stride: g_dmin,
            gate_scales_stride: g_sc, gate_qs_stride: g_qs,
            up_d_stride: u_d, up_dmin_stride: u_dmin,
            up_scales_stride: u_sc, up_qs_stride: u_qs,
            down_d_stride: down_d_st, down_dmin_stride: down_dmin_st,
            down_scales_stride: down_scales_st, down_qh_stride: down_qh_st,
            down_qs_stride: down_qs_st, down_ql_stride: down_ql_st,
            n,
        }
    }

    /// Gather-FREE single-expert SOA planes: return in-place plane base
    /// pointers for ONE resident expert's slot (#5 follow-up). No device copy —
    /// the pointers address the expert's SOA region directly inside its cache
    /// slot. The caller dispatches the fused gate+up+swiglu / down kernels with
    /// `n_batch=1` and `expert_indices=[0]`, so the kernel's internal
    /// `eidx*rows*blocks` offset is 0 and it reads straight from these bases.
    ///
    /// This is the bandwidth-floor escape: the per-token plane *gather* moves
    /// 13.5 MB read+write (2.08 ms floor on B390 UMA, > the 0.87 ms baseline
    /// compute), so any gather-based batch is a net loss. Reading the slot in
    /// place costs zero extra bandwidth. Returns `n=1`; strides equal the plane
    /// sizes (unused by the kernel at n_batch=1, kept for the layout guard).
    pub fn soa_slot_planes(&self, layer: usize, expert_id: u32) -> SoaExpertRun {
        // O(1) lookup via the (layer,expert) key — the caller knows the layer,
        // so no linear slot scan (find_layer_key) is needed on this hot path.
        let key = ExpertKey { layer: layer as u32, expert: expert_id };
        let slot = *self.key_to_slot.get(&key)
            .expect("soa_slot_planes: expert not resident (prefetch first)");
        let sl = self.slots[slot].soa.expect("soa_slot_planes: slot has no SOA layout");
        let base = unsafe { self.pool_ptr.add(slot * self.slot_bytes + self.soa_off) };
        let p = |off: usize, sz: usize| -> *const u8 {
            if sz == 0 { std::ptr::null() } else { unsafe { base.add(off) as *const u8 } }
        };

        // Down planes mapped per dtype, mirroring soa_run's tail.
        let (down_d, down_dmin, down_scales, down_qh, down_qs, down_ql);
        let (down_d_st, down_dmin_st, down_scales_st, down_qh_st, down_qs_st, down_ql_st);
        match sl.down_dtype {
            12 => {
                down_d = p(sl.down_a_off, sl.down_a_sz); down_d_st = sl.down_a_sz;
                down_dmin = p(sl.down_b_off, sl.down_b_sz); down_dmin_st = sl.down_b_sz;
                down_scales = p(sl.down_c_off, sl.down_c_sz); down_scales_st = sl.down_c_sz;
                down_qs = p(sl.down_d_off, sl.down_d_sz); down_qs_st = sl.down_d_sz;
                down_qh = std::ptr::null(); down_qh_st = 0;
                down_ql = std::ptr::null(); down_ql_st = 0;
            }
            13 => {
                down_d = p(sl.down_a_off, sl.down_a_sz); down_d_st = sl.down_a_sz;
                down_dmin = p(sl.down_b_off, sl.down_b_sz); down_dmin_st = sl.down_b_sz;
                down_scales = p(sl.down_c_off, sl.down_c_sz); down_scales_st = sl.down_c_sz;
                down_qh = p(sl.down_d_off, sl.down_d_sz); down_qh_st = sl.down_d_sz;
                down_qs = p(sl.down_e_off, sl.down_e_sz); down_qs_st = sl.down_e_sz;
                down_ql = std::ptr::null(); down_ql_st = 0;
            }
            14 => {
                down_ql = p(sl.down_a_off, sl.down_a_sz); down_ql_st = sl.down_a_sz;
                down_qh = p(sl.down_b_off, sl.down_b_sz); down_qh_st = sl.down_b_sz;
                down_scales = p(sl.down_c_off, sl.down_c_sz); down_scales_st = sl.down_c_sz;
                down_d = p(sl.down_d_off, sl.down_d_sz); down_d_st = sl.down_d_sz;
                down_dmin = std::ptr::null(); down_dmin_st = 0;
                down_qs = std::ptr::null(); down_qs_st = 0;
            }
            8 => {
                down_scales = p(sl.down_a_off, sl.down_a_sz); down_scales_st = sl.down_a_sz;
                down_qs = p(sl.down_b_off, sl.down_b_sz); down_qs_st = sl.down_b_sz;
                down_d = std::ptr::null(); down_d_st = 0;
                down_dmin = std::ptr::null(); down_dmin_st = 0;
                down_qh = std::ptr::null(); down_qh_st = 0;
                down_ql = std::ptr::null(); down_ql_st = 0;
            }
            _ => unreachable!("write_soa_planes rejects other down dtypes"),
        }

        SoaExpertRun {
            gate_d: p(sl.gate_d_off, sl.gate_d_sz), gate_dmin: p(sl.gate_dmin_off, sl.gate_dmin_sz),
            gate_scales: p(sl.gate_scales_off, sl.gate_scales_sz), gate_qs: p(sl.gate_qs_off, sl.gate_qs_sz),
            up_d: p(sl.up_d_off, sl.up_d_sz), up_dmin: p(sl.up_dmin_off, sl.up_dmin_sz),
            up_scales: p(sl.up_scales_off, sl.up_scales_sz), up_qs: p(sl.up_qs_off, sl.up_qs_sz),
            down_d, down_dmin, down_scales, down_qh, down_qs, down_ql,
            down_dtype: sl.down_dtype,
            gate_d_stride: sl.gate_d_sz, gate_dmin_stride: sl.gate_dmin_sz,
            gate_scales_stride: sl.gate_scales_sz, gate_qs_stride: sl.gate_qs_sz,
            up_d_stride: sl.up_d_sz, up_dmin_stride: sl.up_dmin_sz,
            up_scales_stride: sl.up_scales_sz, up_qs_stride: sl.up_qs_sz,
            down_d_stride: down_d_st, down_dmin_stride: down_dmin_st,
            down_scales_stride: down_scales_st, down_qh_stride: down_qh_st,
            down_qs_stride: down_qs_st, down_ql_stride: down_ql_st,
            n: 1,
        }
    }

    /// Find the cache key for `expert` in the layer most recently populated.
    /// soa_run is called right after prefetch of one layer's experts, so the
    /// resident slot for `expert` belongs to that layer. We scan slots for the
    /// matching expert id with the highest lru_tick (the just-prefetched one).
    fn find_layer_key(&self, expert: u32) -> ExpertKey {
        let mut best: Option<(u64, ExpertKey)> = None;
        for slot in self.slots.iter() {
            if let Some(k) = slot.key {
                if k.expert == expert {
                    if best.map(|(t, _)| slot.lru_tick > t).unwrap_or(true) {
                        best = Some((slot.lru_tick, k));
                    }
                }
            }
        }
        best.map(|(_, k)| k).unwrap_or(ExpertKey { layer: u32::MAX, expert })
    }

    /// Ensure the scattered pointer-array scratch is allocated (one-time, tiny):
    /// enough for one token's pointer arrays (`ensure_scattered_ptr_scratch_bytes`
    /// for multi-token batches).
    pub fn ensure_scattered_ptr_scratch(&mut self) -> *mut u8 {
        self.ensure_scattered_ptr_scratch_bytes(SCATTERED_PTR_SCRATCH_MIN, || {})
    }

    /// Ensure the scattered pointer-array scratch holds at least `bytes`.
    /// Grow-only; `drain` runs before an old, too-small buffer is freed (callers
    /// pass a device sync: a kernel of an earlier batch may still read it).
    pub fn ensure_scattered_ptr_scratch_bytes(&mut self, bytes: usize, drain: impl FnOnce()) -> *mut u8 {
        let want = scattered_ptr_scratch_capacity(bytes);
        if !self.scattered_ptr_scratch.is_null() && self.scattered_ptr_capacity >= want {
            return self.scattered_ptr_scratch;
        }
        if !self.scattered_ptr_scratch.is_null() {
            drain();
            laiath_kernels::gpu::raw_free_tracked(self.scattered_ptr_scratch, self.scattered_ptr_capacity);
            self.scattered_ptr_scratch = std::ptr::null_mut();
            self.scattered_ptr_capacity = 0;
        }
        let ptr = laiath_kernels::gpu::raw_malloc_device(want);
        assert!(!ptr.is_null(), "scattered_ptr_scratch alloc failed ({want} B)");
        memtrace_alloc!(scope = "expert_cache.scattered_ptrs", bytes = want, device = "gpu");
        self.scattered_ptr_scratch = ptr;
        self.scattered_ptr_capacity = want;
        ptr
    }

    /// Lazily (re)allocate the device→device gather scratch to hold `bytes`.
    fn ensure_gather_capacity(&mut self, bytes: usize) {
        if self.gather_capacity >= bytes && !self.gather_ptr.is_null() {
            return;
        }
        if !self.gather_ptr.is_null() {
            laiath_kernels::gpu::raw_free_tracked(self.gather_ptr, self.gather_capacity);
        }
        // Round up to 256 for alignment headroom.
        let cap = (bytes + 255) & !255;
        let ptr = laiath_kernels::gpu::raw_malloc_device(cap);
        assert!(!ptr.is_null(), "soa_run: gather scratch alloc failed ({cap} bytes)");
        memtrace_alloc!(scope = "expert_cache.gather", bytes = cap, device = "gpu");
        self.gather_ptr = ptr;
        self.gather_capacity = cap;
    }
}

#[cfg(feature = "sycl")]
impl Drop for ExpertCache {
    fn drop(&mut self) {
        // K-084 (cache-observability — deleted, no replacement, issue #1177) §5: pair the raw_malloc_device in new() with the tracker-
        // aware free so the VRAM tracker stays balanced.
        let pool_size = self.n_slots * self.slot_bytes;
        if !self.pool_ptr.is_null() {
            laiath_kernels::gpu::raw_free_tracked(self.pool_ptr, pool_size);
        }
        // #5: free the SOA gather scratch if it was ever allocated.
        if !self.gather_ptr.is_null() {
            laiath_kernels::gpu::raw_free_tracked(self.gather_ptr, self.gather_capacity);
        }
        if !self.scattered_ptr_scratch.is_null() {
            laiath_kernels::gpu::raw_free_tracked(self.scattered_ptr_scratch, self.scattered_ptr_capacity);
        }
    }
}

#[cfg(feature = "sycl")]
unsafe impl Send for ExpertCache {}

// ---------------------------------------------------------------------------
// Tests — counter-handle semantics only; full ExpertCache::new() requires a
// GPU so the integration lives in `tests/streaming_moe_test.rs`.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
    // (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

    use std::sync::atomic::{AtomicU64, Ordering};
    #[cfg(feature = "sycl")]
    use super::ExpertCache;
    use std::sync::Arc;

    /// Issue #75 contract: handles cloned from the cache's counters must
    /// race-free aggregate increments from multiple writers. The engine
    /// task reads via such a cloned handle while forward-pass threads
    /// bump the writer handle.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn concurrent_hits_counter_is_atomic() {
        let counter: Arc<AtomicU64> = Arc::new(AtomicU64::new(0));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let c = Arc::clone(&counter);
                std::thread::spawn(move || {
                    for _ in 0..1000 {
                        c.fetch_add(1, Ordering::Relaxed);
                    }
                })
            })
            .collect();
        for h in handles {
            assert!(h.join().is_ok(), "joined thread panicked");
        }
        assert_eq!(counter.load(Ordering::Relaxed), 8000);
    }

    /// Cloning a counter handle must share state — a sibling handle
    /// observes writes made through any other handle.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cloned_counter_handles_share_state() {
        let a: Arc<AtomicU64> = Arc::new(AtomicU64::new(0));
        let b = Arc::clone(&a);
        a.fetch_add(3, Ordering::Relaxed);
        b.fetch_add(4, Ordering::Relaxed);
        assert_eq!(a.load(Ordering::Relaxed), 7);
        assert_eq!(b.load(Ordering::Relaxed), 7);
    }

    /// #5 batched-offload-MoE: the SOA gather scratch must lay out each plane
    /// as `n` contiguous per-expert chunks so the batched kernel can address
    /// expert `e`'s plane data at `base + e*stride`. This guards the pointer
    /// arithmetic of `soa_run` without needing a GPU (it tests the pure offset
    /// helper that `soa_run` uses to place the device→device gather copies).
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn soa_run_plane_stride_is_contiguous() {
        use super::soa_scratch_plane_offsets;
        // Qwen3.6 Q4_K gate/up per-expert plane sizes (intermediate=512,
        // hidden=2048 -> blocks_per_expert = 512 * (2048/256) = 4096):
        //   d=2B/blk -> 8192, dmin=2B -> 8192, scales=12B -> 49152, qs=128B -> 524288.
        // Down (Q4_K, hidden=2048 rows, intermediate=512 cols -> 2048*2 = 4096 blk):
        //   same sizes. Use representative non-equal sizes to catch mis-striding.
        let plane_sizes: [usize; 13] = [
            8192, 8192, 49152, 524288,        // gate d/dmin/scales/qs
            8192, 8192, 49152, 524288,        // up   d/dmin/scales/qs
            8192, 8192, 49152, 524288, 0,     // down d/dmin/scales/qs (Q4_K, e unused)
        ];
        let n = 8usize;
        let offs = soa_scratch_plane_offsets(&plane_sizes, n);

        // Plane 0 starts at 0; each subsequent plane base = prev base + size*n.
        assert_eq!(offs[0], 0, "plane 0 must start at scratch base");
        let mut expected = 0usize;
        for i in 0..13 {
            assert_eq!(offs[i], expected, "plane {i} base offset mismatch");
            expected += plane_sizes[i] * n;
        }

        // The load-bearing guard: for a 2+-expert run, expert 1's data of a
        // given plane is exactly expert 0's base + stride (== per-expert size).
        // Check the gate_qs plane (index 3) — the largest, most error-prone.
        let gate_qs_base = offs[3];
        let stride = plane_sizes[3];
        let expert0 = gate_qs_base;            // base + 0*stride
        let expert1 = gate_qs_base + stride;   // base + 1*stride
        assert_eq!(expert1 - expert0, stride, "expert 1 must be one stride past expert 0");
        // And expert 1 must NOT collide with the next plane (gate uses [0..4],
        // up starts at offs[4]); the whole gate_qs plane spans n strides.
        assert_eq!(offs[4], gate_qs_base + stride * n,
            "up_d plane must begin right after all {n} gate_qs experts");
    }

    /// D9: `read_expert_host` reads the shard that owns the expert tensor (layer 1 of the fixture lives
    /// in shard 2, F16 planes, 8 B per expert per plane).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[cfg(feature = "sycl")]
    #[test]
    fn read_expert_host_reads_owning_shard() {
        use super::super::expert_shard_source::tests::{expected_expert, fixture_two_layers};
        use super::super::gguf::GgufFile;
        use super::super::weights::WeightCache;
        const N_EXP: usize = 4;
        const PER: usize = 8;
        let (dir, p1) = fixture_two_layers("rehost");
        let gguf = GgufFile::open(&p1).unwrap();
        assert_eq!(gguf.shards.len(), 2);
        let wc = WeightCache::load(&gguf).unwrap();
        // `new_unused` allocates a USM host staging buffer, which needs the SYCL queue: bring up the
        // device first (declared before `cache`, so it drops after it). No skip path.
        let _gpu = laiath_kernels::gpu::GpuDevice::init().expect("read_expert_host_reads_owning_shard: GPU init failed");
        let mut cache = ExpertCache::new_unused().unwrap();
        cache.n_experts = N_EXP;
        cache.gate_exp_bytes = PER;
        cache.up_exp_bytes = PER;
        cache.down_exp_bytes = PER;
        let (g, u, d) = cache.read_expert_host(1, 2, &wc, &gguf).unwrap();
        let want = expected_expert(&gguf, 1, 2, [PER; 3]);
        let got: Vec<u8> = [g, u, d].concat();
        assert_eq!(got, want, "layer 1 expert 2 must come from shard 2");
        // the old shard-0 `slice` form would have read different bytes
        let info = gguf.tensor_info("blk.1.ffn_gate_exps.weight").unwrap();
        assert_eq!(info.shard, 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::*;
    use crate::model::gguf::TensorInfo;
    use crate::model::weight_util::tensor_byte_size;
    use crate::model::weights::split_q4k_to_soa;
    use laiath_kernels::gpu::{raw_memcpy_d2h, GpuDevice};
    use std::path::PathBuf;

    const GATE_B: usize = 144; // one Q4_K block per expert
    const DOWN_MAX_B: usize = 210; // Q6_K block (largest down dtype used)
    const N_EXP: usize = 2;

    /// Synthetic GGUF + mmap'd WeightCache over a temp file: per layer, gate/up are
    /// Q4_K and down has `down_dtype`, `N_EXP` experts each.
    struct CovFx {
        gguf: GgufFile,
        wc: WeightCache,
        bytes: Vec<u8>,
        /// per layer: [gate_off, up_off, down_off] relative to data_offset (0).
        offs: Vec<[usize; 3]>,
        down_b: usize,
        path: PathBuf,
    }

    impl Drop for CovFx {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn cov_info(name: String, dtype: u32, n_elements: u64, offset: u64) -> TensorInfo {
        TensorInfo { name, n_dims: 1, dims: vec![n_elements], dtype, offset, n_elements, shard: 0 }
    }

    fn cov_fx(tag: &str, layers: usize, down_dtype: u32, down_elems: u64) -> CovFx {
        let mut tensors: Vec<TensorInfo> = Vec::new();
        let mut tensor_map = HashMap::new();
        let mut offs = Vec::new();
        let mut cursor = 0usize;
        let gu_elems = 256 * N_EXP as u64;
        for l in 0..layers {
            let mut row = [0usize; 3];
            for (i, (kind, dtype, elems)) in
                [("gate", 12u32, gu_elems), ("up", 12, gu_elems), ("down", down_dtype, down_elems)]
                    .into_iter()
                    .enumerate()
            {
                let name = format!("blk.{l}.ffn_{kind}_exps.weight");
                let info = cov_info(name.clone(), dtype, elems, cursor as u64);
                row[i] = cursor;
                cursor += tensor_byte_size(&info);
                tensor_map.insert(name, tensors.len());
                tensors.push(info);
            }
            offs.push(row);
        }
        let bytes: Vec<u8> = (0..cursor).map(|i| ((i * 13 + 5) % 251) as u8).collect();
        let path = std::env::temp_dir().join(format!("lao_cov_expert_cache_{}_{}.bin", tag, std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let down_b = tensor_byte_size(&tensors[2]) / N_EXP;
        let gguf = GgufFile {
            path: path.clone(),
            version: 3,
            metadata: HashMap::new(),
            tensors,
            tensor_map,
            data_offset: 0,
            alignment: 32,
            shards: vec![crate::model::gguf::GgufShard { path: path.clone(), data_offset: 0 }],
        };
        let wc = WeightCache::load(&gguf).unwrap();
        CovFx { gguf, wc, bytes, offs, down_b, path }
    }

    fn cov_cfg(slots: usize) -> ExpertCacheConfig {
        // raw slot = 144+144+210 = 498 -> aos 512 + soa 512 = 1024 B per slot.
        ExpertCacheConfig {
            vram_budget: slots * 1024,
            gate_exp_bytes: GATE_B,
            up_exp_bytes: GATE_B,
            down_exp_bytes: DOWN_MAX_B,
            n_experts: N_EXP,
            n_layers: 2,
        }
    }

    fn cov_d2h(p: *const u8, n: usize) -> Vec<u8> {
        let mut b = vec![0u8; n];
        assert_eq!(raw_memcpy_d2h(b.as_mut_ptr(), p, n), 0, "d2h copy failed");
        b
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn scattered_ptr_scratch_sizing_table() {
        assert_eq!(scattered_ptr_scratch_bytes(0), 0);
        assert_eq!(scattered_ptr_scratch_bytes(1), 104);
        assert_eq!(scattered_ptr_scratch_bytes(48), 13 * 48 * 8);
        // (request bytes, expected capacity): 4096 floor, 4 KiB rounding up.
        for (req, cap) in [(0usize, 4096usize), (1, 4096), (4096, 4096), (4097, 8192), (8192, 8192), (8193, 12288)] {
            assert_eq!(scattered_ptr_scratch_capacity(req), cap, "capacity({req})");
        }
        assert_eq!(scattered_ptr_scratch_capacity(scattered_ptr_scratch_bytes(48)), 8192);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn soa_scratch_plane_offsets_n1_and_k3() {
        assert_eq!(soa_scratch_plane_offsets::<3>(&[10, 20, 30], 1), [0, 10, 30]);
        assert_eq!(soa_scratch_plane_offsets::<3>(&[10, 20, 30], 3), [0, 30, 90]);
        assert_eq!(soa_scratch_plane_offsets::<3>(&[10, 0, 30], 2), [0, 20, 20]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn profile_reload_and_batched_offload_flags_default_false() {
        assert_eq!(profile_reload_enabled(), laiath_diag::diag_env!("LAIATH_PROFILE_RELOAD").is_ok());
        assert_eq!(
            batched_offload_moe_enabled(),
            std::env::var("LAIATH_OSCAR_BATCHED_OFFLOAD_MOE").as_deref() == Ok("1")
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn new_budget_too_small_errs() {
        // Budget below one slot (1024 B) fails before any device allocation.
        for budget in [0usize, 1023] {
            let mut cfg = cov_cfg(1);
            cfg.vram_budget = budget;
            match ExpertCache::new(&cfg) {
                Err(GpuError::AllocFailed(b)) => assert_eq!(b, budget),
                Err(_) => panic!("expected AllocFailed({budget})"),
                Ok(_) => panic!("budget {budget} must not allocate a slot"),
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn new_unused_zero_slots_counters_and_scratch() {
        let _gpu = GpuDevice::init().expect("GpuDevice::init() failed: test requires a real GPU");
        let mut c = ExpertCache::new_unused().expect("new_unused");
        assert_eq!(c.n_slots, 0);
        assert_eq!(c.snapshot(), (0, 0));
        c.report_stats();

        // Counter handles share state with the cache; reset_stats zeroes them.
        let (h, m) = (c.hits_counter(), c.misses_counter());
        h.fetch_add(3, Ordering::Relaxed);
        m.fetch_add(5, Ordering::Relaxed);
        assert_eq!(c.snapshot(), (3, 5));
        c.reset_stats();
        assert_eq!((h.load(Ordering::Relaxed), m.load(Ordering::Relaxed)), (0, 0));

        // Scattered pointer scratch: first alloc (no drain), reuse, grow with drain once.
        let p0 = c.ensure_scattered_ptr_scratch();
        assert!(!p0.is_null());
        assert_eq!(c.scattered_ptr_capacity, SCATTERED_PTR_SCRATCH_MIN);
        assert_eq!(c.ensure_scattered_ptr_scratch(), p0, "reuse must keep the same buffer");
        let drained = std::cell::Cell::new(0u32);
        let p1 = c.ensure_scattered_ptr_scratch_bytes(8192, || drained.set(drained.get() + 1));
        assert!(!p1.is_null());
        assert_eq!(drained.get(), 1, "growing a live scratch drains exactly once");
        assert_eq!(c.scattered_ptr_capacity, 8192);
        let p2 = c.ensure_scattered_ptr_scratch_bytes(100, || drained.set(drained.get() + 1));
        assert_eq!(p2, p1);
        assert_eq!(drained.get(), 1, "a fitting request must not drain");

        // Gather scratch: first alloc rounds to 256, fitting request is a no-op, growth reallocs.
        c.ensure_gather_capacity(1000);
        assert!(!c.gather_ptr.is_null());
        assert_eq!(c.gather_capacity, 1024);
        let g0 = c.gather_ptr;
        c.ensure_gather_capacity(500);
        assert_eq!((c.gather_ptr, c.gather_capacity), (g0, 1024));
        c.ensure_gather_capacity(5000);
        assert_eq!(c.gather_capacity, 5120);
        assert!(!c.gather_ptr.is_null());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cache_new_slots_ptrs_and_evict_order() {
        let _gpu = GpuDevice::init().expect("GpuDevice::init() failed: test requires a real GPU");
        let mut c = ExpertCache::new(&cov_cfg(3)).expect("new");
        assert_eq!((c.n_slots, c.slot_bytes, c.soa_off), (3, 1024, 512));
        assert_eq!(c.slots.len(), 3);

        let p0 = c.slot_ptrs(0);
        let p2 = c.slot_ptrs(2);
        assert!(!p0.gate.is_null());
        assert_eq!(p0.up as usize - p0.gate as usize, GATE_B);
        assert_eq!(p0.down as usize - p0.up as usize, GATE_B);
        assert_eq!(p2.gate as usize - p0.gate as usize, 2 * 1024);

        // Free slots are taken first, in index order.
        assert_eq!(c.find_evict_slot(), 0);
        c.slots[0].key = Some(ExpertKey { layer: 0, expert: 0 });
        c.slots[0].lru_tick = 5;
        assert_eq!(c.find_evict_slot(), 1);
        c.slots[1].key = Some(ExpertKey { layer: 0, expert: 1 });
        c.slots[1].lru_tick = 3;
        assert_eq!(c.find_evict_slot(), 2);
        c.slots[2].key = Some(ExpertKey { layer: 1, expert: 0 });
        c.slots[2].lru_tick = 9;
        // All full: the smallest lru_tick is evicted.
        assert_eq!(c.find_evict_slot(), 1);
        c.slots[1].lru_tick = 10;
        assert_eq!(c.find_evict_slot(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_and_get_expert_hit_miss_counts() {
        let _gpu = GpuDevice::init().expect("GpuDevice::init() failed: test requires a real GPU");
        let fx = cov_fx("prefetch", 2, 13, 512);
        let mut c = ExpertCache::new(&cov_cfg(3)).expect("new");

        // prefetch does not touch the hit/miss counters; a repeat is all hits.
        assert_eq!(c.prefetch(0, &[0, 1], &fx.wc, &fx.gguf).unwrap(), 2);
        assert_eq!(c.snapshot(), (0, 0));
        assert_eq!(c.prefetch(0, &[0, 1], &fx.wc, &fx.gguf).unwrap(), 0);

        // Resident experts are hits.
        c.get_expert(0, 0, &fx.wc, &fx.gguf).unwrap();
        c.get_expert(0, 1, &fx.wc, &fx.gguf).unwrap();
        assert_eq!(c.snapshot(), (2, 0));

        // Copy-queue prefetch of the third slot, then a repeat (hit branch).
        assert_eq!(c.prefetch_async(1, &[0], &fx.wc, &fx.gguf).unwrap(), 1);
        assert_eq!(c.prefetch_async(1, &[0], &fx.wc, &fx.gguf).unwrap(), 0);
        c.sync_prefetch();

        // Cache full: a miss evicts the LRU occupant (layer 0 expert 0) and uploads synchronously.
        let ptrs = c.get_expert(1, 1, &fx.wc, &fx.gguf).unwrap();
        assert_eq!(c.snapshot(), (2, 1));
        assert!(!c.key_to_slot.contains_key(&ExpertKey { layer: 0, expert: 0 }));
        assert!(c.key_to_slot.contains_key(&ExpertKey { layer: 1, expert: 1 }));
        if !c.skip_aos_gate_up {
            let off = fx.offs[1][0] + GATE_B;
            assert_eq!(cov_d2h(ptrs.gate, GATE_B), fx.bytes[off..off + GATE_B], "gate bytes of (1,1)");
        }
        let doff = fx.offs[1][2] + fx.down_b;
        assert_eq!(cov_d2h(ptrs.down, fx.down_b), fx.bytes[doff..doff + fx.down_b], "down bytes of (1,1)");

        // The evicted expert now misses again.
        c.get_expert(0, 0, &fx.wc, &fx.gguf).unwrap();
        assert_eq!(c.snapshot(), (2, 2));
        c.report_stats();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn read_expert_host_missing_tensor_errs() {
        let _gpu = GpuDevice::init().expect("GpuDevice::init() failed: test requires a real GPU");
        let c = ExpertCache::new(&cov_cfg(1)).expect("new");
        let fx = cov_fx("missing", 1, 12, 512);

        // Success path: slices at the per-expert offsets of expert 1.
        let (g, u, d) = c.read_expert_host(0, 1, &fx.wc, &fx.gguf).unwrap();
        assert_eq!(g, &fx.bytes[fx.offs[0][0] + GATE_B..fx.offs[0][0] + 2 * GATE_B]);
        assert_eq!(u, &fx.bytes[fx.offs[0][1] + GATE_B..fx.offs[0][1] + 2 * GATE_B]);
        assert_eq!(d, &fx.bytes[fx.offs[0][2] + fx.down_b..fx.offs[0][2] + 2 * fx.down_b]);

        // Each of gate/up/down missing in turn names the missing tensor.
        for (keep, missing) in [(0usize, "ffn_gate_exps"), (1, "ffn_up_exps"), (2, "ffn_down_exps")] {
            let mut gguf = GgufFile {
                path: fx.gguf.path.clone(),
                version: 3,
                metadata: HashMap::new(),
                tensors: fx.gguf.tensors.clone(),
                tensor_map: HashMap::new(),
                data_offset: 0,
                alignment: 32,
                shards: fx.gguf.shards.clone(),
            };
            for (i, t) in fx.gguf.tensors.iter().enumerate().take(keep) {
                gguf.tensor_map.insert(t.name.clone(), i);
            }
            let err = c.read_expert_host(0, 0, &fx.wc, &gguf).unwrap_err();
            let msg = format!("{err:#}");
            assert!(msg.contains("tensor not found") && msg.contains(missing), "keep={keep}: {msg}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn soa_run_gathers_resident_experts() {
        let _gpu = GpuDevice::init().expect("GpuDevice::init() failed: test requires a real GPU");
        // (down dtype, total down elements, expected [d, dmin, scales, qh, qs, ql] strides)
        let cases: [(u32, u64, [usize; 6]); 4] = [
            (12, 512, [2, 2, 12, 0, 128, 0]),
            (13, 512, [2, 2, 12, 32, 128, 0]),
            (14, 512, [2, 0, 16, 64, 0, 128]),
            (8, 64, [0, 0, 2, 0, 32, 0]),
        ];
        for (dtype, elems, st) in cases {
            let fx = cov_fx(&format!("soa{dtype}"), 1, dtype, elems);
            let mut c = ExpertCache::new(&cov_cfg(3)).expect("new");
            c.get_expert(0, 0, &fx.wc, &fx.gguf).unwrap();
            c.get_expert(0, 1, &fx.wc, &fx.gguf).unwrap();

            let run = c.soa_run(&[0, 1]);
            assert_eq!((run.n, run.down_dtype), (2, dtype));
            assert_eq!(
                [run.gate_d_stride, run.gate_dmin_stride, run.gate_scales_stride, run.gate_qs_stride],
                [2, 2, 12, 128]
            );
            assert_eq!(
                [run.up_d_stride, run.up_dmin_stride, run.up_scales_stride, run.up_qs_stride],
                [2, 2, 12, 128]
            );
            let got = [
                run.down_d_stride, run.down_dmin_stride, run.down_scales_stride,
                run.down_qh_stride, run.down_qs_stride, run.down_ql_stride,
            ];
            assert_eq!(got, st, "down strides for dtype {dtype}");
            let ptrs = [run.down_d, run.down_dmin, run.down_scales, run.down_qh, run.down_qs, run.down_ql];
            for (i, p) in ptrs.iter().enumerate() {
                assert_eq!(p.is_null(), st[i] == 0, "down plane {i} null-ness for dtype {dtype}");
            }
            assert!(!run.gate_d.is_null() && !run.up_qs.is_null());
            // Planes are contiguous per kind: gate_dmin starts after n gate_d chunks.
            assert_eq!(run.gate_dmin as usize - run.gate_d as usize, 2 * run.gate_d_stride);

            // Gathered gate qs plane == the two experts' split qs bytes, back to back.
            let mut want = Vec::new();
            for e in 0..N_EXP {
                let o = fx.offs[0][0] + e * GATE_B;
                want.extend_from_slice(&split_q4k_to_soa(&fx.bytes[o..o + GATE_B]).3);
            }
            assert_eq!(cov_d2h(run.gate_qs, want.len()), want, "gathered gate qs, dtype {dtype}");

            // Gather-free single-expert view addresses the slot in place.
            let one = c.soa_slot_planes(0, 1);
            assert_eq!((one.n, one.down_dtype), (1, dtype));
            assert_eq!(one.gate_qs_stride, 128);
            let o = fx.offs[0][0] + GATE_B;
            assert_eq!(cov_d2h(one.gate_qs, 128), split_q4k_to_soa(&fx.bytes[o..o + GATE_B]).3);
            let got1 = [
                one.down_d_stride, one.down_dmin_stride, one.down_scales_stride,
                one.down_qh_stride, one.down_qs_stride, one.down_ql_stride,
            ];
            assert_eq!(got1, st, "slot-plane down strides for dtype {dtype}");

            // find_layer_key picks the resident layer; an absent expert maps to the MAX sentinel.
            assert_eq!(c.find_layer_key(1).layer, 0);
            assert_eq!(c.find_layer_key(7).layer, u32::MAX);
        }

        // Unsupported down dtype (F32) is rejected by write_soa_planes during the upload.
        let fx = cov_fx("soa_bad", 1, 0, 16);
        let mut c = ExpertCache::new(&cov_cfg(3)).expect("new");
        let err = c.get_expert(0, 0, &fx.wc, &fx.gguf).unwrap_err();
        assert!(format!("{err:#}").contains("unsupported down dtype 0"), "{err:#}");
    }
}
