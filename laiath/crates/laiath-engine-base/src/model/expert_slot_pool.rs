// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gemma4 MoE SSD-offload pool (issue #1172, Step 3 of 5): slot-window +
//! expert-id remap.
//!
//! Peer of `expert_host_pool::HostSoaPool` (Qwen's design), but built on a
//! fixed-size per-layer arena of "slots" instead of scattered per-expert USM
//! pointer arrays. Every existing Gemma4 MoE kernel already takes a
//! plane-base-pointer + `expert_id` and computes its per-expert byte offset
//! as `expert_id * per_expert_stride` (see `layers/moe_gemma4.rs`) — so a
//! `Q4kSoaExperts`/`Q5_1SoaExperts` arena allocated with `n_experts =
//! n_slots` has EXACTLY the same per-plane stride math as a real
//! fully-resident layer's arena, and those kernels can be handed a slot id
//! in place of the real expert id completely unmodified (that call-site
//! wiring is a later task, not this one — see `Gemma4SlotPool::planes`).
//!
//! Layer 29's down experts ship as Q8_0 (not Q5_1) and MUST stay fully
//! resident (never pooled) per the design plan — this pool only ever builds
//! a slot arena for a layer whose on-disk combined-store down dtype is
//! Q5_1. Any other layer (Q8_0-down, or no combined file at all — a
//! non-MoE/dense layer) has no `LayerSlots`; `ensure_resident`/`planes`
//! return an explicit error if called on such a layer index.
//!
//! Reads go through `expert_ssd_store::read_expert_combined_into`, which
//! already increments the process-wide `DISK_BYTES_READ`/`DISK_READ_COUNT`
//! counters — no separate Gemma4-specific disk-byte counter is added here
//! (see the report note on this choice).
//!
//! NOT YET WIRED into any MoE forward call site — that is a later task.
//! This module only needs to compile and be structurally correct today.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use laiath_kernels::gpu::{laiath_gpu_free, laiath_gpu_malloc_host, raw_memcpy_h2d, DeviceView, GpuDevice};

use super::expert_ssd_store::{self, CombinedHeader};
use super::weights::{Q4kSoaExperts, Q5_1SoaExperts};

/// `CombinedHeader::down_dtype` tag for Q5_1 (see `expert_ssd_store.rs`'s
/// local `const Q5_1: u32 = 7`, mirrored here since that constant is
/// private to `weights.rs`'s conversion code).
const DOWN_DTYPE_Q5_1: u32 = 7;

/// Q4_K quant block geometry (see `Q4kSoaExperts::convert_moe_q4k_to_soa`).
const Q4K_QK_K: usize = 256;
/// Q5_1 quant block geometry (see `Q5_1SoaExperts::convert_moe_q5_1_to_soa`).
const Q5_1_QK: usize = 32;

/// Per-expert byte length of each of a Q4_K SOA arena's 4 planes, in the
/// `d, dmin, scales, qs` order `expert_ssd_store::append_soa_only`'s
/// dtype-12 arm writes (and `Q4kSoaExperts`'s field order matches).
fn q4k_plane_lens(nrows: usize, ncols: usize) -> [usize; 4] {
    let blocks_per_row = ncols / Q4K_QK_K;
    let blocks = nrows * blocks_per_row;
    [blocks * 2, blocks * 2, blocks * 12, blocks * 128]
}

/// Per-expert byte length of each of a Q5_1 SOA arena's 4 planes, in the
/// `d, m, qh, qs` order `append_soa_only`'s dtype-7 arm writes (and
/// `Q5_1SoaExperts`'s field order matches).
fn q5_1_plane_lens(nrows: usize, ncols: usize) -> [usize; 4] {
    let blocks_per_row = ncols / Q5_1_QK;
    let blocks = nrows * blocks_per_row;
    [blocks * 2, blocks * 2, blocks * 4, blocks * 16]
}

/// LFRU/LRU eviction score — higher is "keep", lower is "evict first".
/// Mirrors `expert_host_pool::HostSoaPool::score_occupied_for_evict`'s
/// scoring exactly (freq/age when LFRU is on, else `-lru_tick` for pure
/// LRU), just as a free function instead of a closure over `&self`.
fn slot_score(lru_tick: u64, freq: u64, now: u64, lfru_on: bool) -> f64 {
    if lfru_on {
        let age = now.saturating_sub(lru_tick) + 1;
        freq as f64 / age as f64
    } else {
        -(lru_tick as f64)
    }
}

/// Copy one expert's Q4_K SOA record (`d, dmin, scales, qs`, contiguous at
/// `src`) into slot `slot` of `arena`'s four planes.
///
/// SAFETY: `src` must point to at least `plane_len.iter().sum()` readable
/// bytes, and `slot < arena.n_experts` (so `slot * plane_len[i]` stays
/// within each plane's allocated capacity).
unsafe fn write_q4k_slot(
    arena: &Q4kSoaExperts, slot: usize, src: *const u8, plane_len: &[usize; 4],
) -> Result<(), anyhow::Error> {
    let planes: [&DeviceView<u8>; 4] = [&arena.d, &arena.dmin, &arena.scales, &arena.qs];
    let mut off = 0usize;
    for (view, &len) in planes.iter().zip(plane_len.iter()) {
        let dst = view.as_mut_ptr().add(slot * len);
        let rc = raw_memcpy_h2d(dst, src.add(off), len);
        if rc != 0 {
            return Err(anyhow::anyhow!("Gemma4SlotPool: gate_up H2D copy failed (rc={rc})"));
        }
        off += len;
    }
    Ok(())
}

/// Copy one expert's Q5_1 SOA record (`d, m, qh, qs`, contiguous at `src`)
/// into slot `slot` of `arena`'s four planes. Same SAFETY contract as
/// `write_q4k_slot`.
unsafe fn write_q5_1_slot(
    arena: &Q5_1SoaExperts, slot: usize, src: *const u8, plane_len: &[usize; 4],
) -> Result<(), anyhow::Error> {
    let planes: [&DeviceView<u8>; 4] = [&arena.d, &arena.m, &arena.qh, &arena.qs];
    let mut off = 0usize;
    for (view, &len) in planes.iter().zip(plane_len.iter()) {
        let dst = view.as_mut_ptr().add(slot * len);
        let rc = raw_memcpy_h2d(dst, src.add(off), len);
        if rc != 0 {
            return Err(anyhow::anyhow!("Gemma4SlotPool: down H2D copy failed (rc={rc})"));
        }
        off += len;
    }
    Ok(())
}

/// One layer's fixed-size slot arena + expert-id -> slot-id remap table.
struct LayerSlots {
    n_slots: usize,
    gate_up: Q4kSoaExperts,
    down: Q5_1SoaExperts,
    /// Per-expert plane byte lengths for `gate_up` (`d, dmin, scales, qs`).
    gu_plane_len: [usize; 4],
    /// Per-expert plane byte lengths for `down` (`d, m, qh, qs`).
    down_plane_len: [usize; 4],
    header: CombinedHeader,
    file: File,
    /// expert_id -> slot_id, only for currently-resident experts.
    slot_of: HashMap<usize, usize>,
    /// slot_id -> Option<expert_id>.
    occupant: Vec<Option<usize>>,
    lru_tick: Vec<u64>,
    freq: Vec<u64>,
}

/// Gemma4 slot-window MoE SSD-offload pool. See module doc comment.
pub struct Gemma4SlotPool {
    /// `layers[i] == None` for a layer with no slot arena — either it has
    /// no combined store file at all, or its down dtype isn't Q5_1 (Q8_0
    /// layer 29, which must stay fully resident per the design plan).
    layers: Vec<Option<LayerSlots>>,
    /// Sector-aligned scratch buffer for one padded on-disk block, reused
    /// across every layer/expert fetch. Sized to the largest
    /// `padded_block_len` across all pooled layers.
    staging: *mut u8,
    staging_len: usize,
    /// Monotonic tick shared across all layers, used for LRU/LFRU aging
    /// (mirrors `HostSoaPool`'s unified `tick`).
    tick: u64,
    hits: u64,
    misses: u64,
}

// SAFETY: `staging` and every `LayerSlots`' `DeviceView`s hold USM pointers
// (valid from any host thread) or arena-owned device views whose parent
// `DeviceArena` is itself `unsafe impl Send`. All access to `Gemma4SlotPool`
// goes through `ModelWeights::with_gemma4_slot_pool`'s `Mutex`, so
// cross-thread access is already serialized — mirrors the identical
// reasoning on `HostSoaPool`/`DeviceView` in `expert_host_pool.rs`/`gpu.rs`.
unsafe impl Send for Gemma4SlotPool {}

impl Drop for Gemma4SlotPool {
    fn drop(&mut self) {
        if !self.staging.is_null() {
            unsafe { laiath_gpu_free(self.staging) };
        }
    }
}

impl Gemma4SlotPool {
    /// `store_dir`: the on-disk combined-expert store directory (see
    /// `expert_ssd_store::moe_ssd_store_dir`). `hidden`/`intermediate` are
    /// `ModelWeights::hidden_size`/`intermediate_size` — passed explicitly
    /// rather than re-derived from a `GgufFile` (see the report's
    /// trade-offs section for why this signature differs from the task
    /// prompt's sketch).
    pub fn new(
        store_dir: &Path,
        n_layers: usize,
        n_experts: usize,
        hidden: usize,
        intermediate: usize,
        gpu: &GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        let fraction = expert_ssd_store::moe_ssd_pool_fraction();
        let n_slots = ((n_experts as f64 * fraction).ceil() as usize).clamp(1, n_experts.max(1));
        let fused_nrows = 2 * intermediate;

        let mut layers = Vec::with_capacity(n_layers);
        let mut max_padded = 0usize;
        for layer in 0..n_layers {
            let (file, header) = match expert_ssd_store::open_combined(store_dir, layer) {
                Ok(v) => v,
                // No combined store file for this layer (e.g. a non-MoE
                // dense layer in a hybrid arch) — nothing to pool.
                Err(_) => { layers.push(None); continue; }
            };
            if header.down_dtype != DOWN_DTYPE_Q5_1 {
                // Layer 29 (Q8_0 down) or any other non-Q5_1 layer: stays
                // fully resident outside this pool by design.
                layers.push(None);
                continue;
            }
            max_padded = max_padded.max(header.padded_block_len as usize);

            let gate_up = Q4kSoaExperts::alloc_slots(n_slots, fused_nrows, hidden, gpu)?;
            let down = Q5_1SoaExperts::alloc_slots(n_slots, hidden, intermediate, gpu)?;
            let gu_plane_len = q4k_plane_lens(fused_nrows, hidden);
            let down_plane_len = q5_1_plane_lens(hidden, intermediate);

            layers.push(Some(LayerSlots {
                n_slots, gate_up, down, gu_plane_len, down_plane_len, header, file,
                slot_of: HashMap::with_capacity(n_slots),
                occupant: vec![None; n_slots],
                lru_tick: vec![0; n_slots],
                freq: vec![0; n_slots],
            }));
        }

        // Host USM: the file read writes it from the CPU. `raw_malloc_device` is shared USM
        // (unbound) or device USM (bound context); on a dGPU a read(2) into it fails with
        // EFAULT (os error 14), and device USM is never host-dereferenceable.
        let staging = if max_padded > 0 {
            // SAFETY: plain FFI allocation; null is handled below, freed by `laiath_gpu_free` in Drop.
            let p = unsafe { laiath_gpu_malloc_host(max_padded as i64) };
            if p.is_null() {
                return Err(anyhow::anyhow!(
                    "Gemma4SlotPool: staging host USM alloc failed ({max_padded} bytes)"
                ));
            }
            p
        } else {
            std::ptr::null_mut()
        };

        let pooled_layers = layers.iter().filter(|l| l.is_some()).count();
        eprintln!(
            "[gemma4_slot_pool] n_slots={n_slots} (n_experts={n_experts}, fraction={fraction:.3}) \
             pooled_layers={pooled_layers}/{n_layers} staging_bytes={max_padded}",
        );

        Ok(Self { layers, staging, staging_len: max_padded, tick: 0, hits: 0, misses: 0 })
    }

    /// For the given layer and a slice of expert ids requested this step,
    /// ensure each is resident in some slot (evicting via LFRU — or pure
    /// LRU when `ssd_pool_lfru_enabled()` is false — among slots not
    /// occupied by another id in this SAME request if the pool is full and
    /// misses occurred), and return one slot id per input expert id, in the
    /// same order as the input slice. Duplicate ids in `expert_ids` resolve
    /// to the same slot id without a second fetch.
    pub fn ensure_resident(&mut self, layer: usize, expert_ids: &[usize]) -> Result<Vec<i32>, anyhow::Error> {
        let Some(ls) = self.layers.get_mut(layer).and_then(|l| l.as_mut()) else {
            return Err(anyhow::anyhow!(
                "Gemma4SlotPool: layer {layer} has no slot arena (fully resident / non-Q5_1 layer)"
            ));
        };
        // Unit-test builds always count: `ssd_pool_stats_enabled()` is a
        // process-wide OnceLock pinned by whichever test in the lib binary
        // reads it first (expert_host_pool/ssd_io_pool tests read it with the
        // env unset), so this file's counter asserts cannot rely on it.
        // `cfg!(test)` is false in every non-test build: production unchanged.
        let stats_on = cfg!(test) || expert_ssd_store::ssd_pool_stats_enabled();
        let lfru_on = expert_ssd_store::ssd_pool_lfru_enabled();
        let request_set: std::collections::HashSet<usize> = expert_ids.iter().copied().collect();

        let mut out = Vec::with_capacity(expert_ids.len());
        for &eid in expert_ids {
            self.tick += 1;
            let tick = self.tick;

            if let Some(&slot) = ls.slot_of.get(&eid) {
                ls.lru_tick[slot] = tick;
                ls.freq[slot] += 1;
                if stats_on { self.hits += 1; }
                out.push(slot as i32);
                continue;
            }
            if stats_on { self.misses += 1; }

            // Destination slot: an unoccupied one first, else evict.
            let slot = if let Some(free) = ls.occupant.iter().position(|o| o.is_none()) {
                free
            } else {
                let pick_victim = |exclude_request: bool| -> Option<usize> {
                    (0..ls.n_slots)
                        .filter(|&s| {
                            let occ = ls.occupant[s];
                            match occ {
                                None => false,
                                Some(o) => !exclude_request || !request_set.contains(&o),
                            }
                        })
                        .min_by(|&a, &b| {
                            slot_score(ls.lru_tick[a], ls.freq[a], tick, lfru_on)
                                .partial_cmp(&slot_score(ls.lru_tick[b], ls.freq[b], tick, lfru_on))
                                .unwrap()
                        })
                };
                // Prefer a victim not needed elsewhere in this same request;
                // if every occupied slot IS in this request (request wider
                // than n_slots — shouldn't happen in practice since n_slots
                // is sized well above top_k, but handled defensively), fall
                // back to evicting the globally-worst slot so the call
                // still makes progress instead of failing outright.
                match pick_victim(true).or_else(|| pick_victim(false)) {
                    Some(v) => v,
                    None => {
                        return Err(anyhow::anyhow!(
                            "Gemma4SlotPool: layer {layer} has zero slots to evict"
                        ));
                    }
                }
            };

            if let Some(old_expert) = ls.occupant[slot].take() {
                ls.slot_of.remove(&old_expert);
            }

            // Read this expert's combined block into the sector-aligned
            // staging buffer, then split gate_up/down planes out of it.
            let block_len = ls.header.padded_block_len as usize;
            debug_assert!(self.staging_len >= block_len);
            let dst = unsafe { std::slice::from_raw_parts_mut(self.staging, self.staging_len) };
            expert_ssd_store::read_expert_combined_into(&mut ls.file, &ls.header, eid, 0..block_len, dst)?;

            let gate_up_off = 0usize;
            let down_off = ls.header.gate_record_len as usize + ls.header.up_record_len as usize;
            unsafe {
                write_q4k_slot(&ls.gate_up, slot, self.staging.add(gate_up_off), &ls.gu_plane_len)?;
                write_q5_1_slot(&ls.down, slot, self.staging.add(down_off), &ls.down_plane_len)?;
            }

            ls.occupant[slot] = Some(eid);
            ls.slot_of.insert(eid, slot);
            ls.lru_tick[slot] = tick;
            ls.freq[slot] = 1;

            out.push(slot as i32);
        }
        Ok(out)
    }

    /// Returns references to this layer's slot-arena SOA structs, for a
    /// caller (a later task's kernel call-site wiring) to pass to the
    /// existing Gemma4 MoE kernels using slot ids in place of expert ids.
    pub fn planes(&self, layer: usize) -> Result<(&Q4kSoaExperts, &Q5_1SoaExperts), anyhow::Error> {
        let ls = self.layers.get(layer).and_then(|l| l.as_ref()).ok_or_else(|| {
            anyhow::anyhow!("Gemma4SlotPool: layer {layer} has no slot arena (fully resident / non-Q5_1 layer)")
        })?;
        Ok((&ls.gate_up, &ls.down))
    }

    /// `(hits, misses)` — mirrors `HostSoaPool::snapshot`'s shape/units
    /// (only non-zero when `ssd_pool_stats_enabled()` was on at the time of
    /// the fetches; zero bookkeeping cost otherwise).
    pub fn snapshot(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }
}

// ---------------------------------------------------------------------------
// MiniCPM5 Q3_K AoS offload pool (S1 quality WP2, plan.md §C-POOL / §C-COUNT).
// ---------------------------------------------------------------------------

/// Slots per MoE block = floor(fraction x n_experts); Err unless
/// `top_k <= slots < n_experts` (a row always fits; the pool is a real subset).
pub fn mc5_slots_per_block(fraction: f64, n_experts: usize, top_k: usize) -> Result<usize, anyhow::Error> {
    // 1e-9 guards f64 products like 0.6 * 160 landing just below the integer.
    let slots = (fraction * n_experts as f64 + 1e-9).floor();
    if !slots.is_finite() || slots < top_k as f64 || slots > (n_experts as f64 - 1.0) {
        anyhow::bail!(
            "mc5 offload: fraction {fraction} gives {slots} slots per block, need {top_k}..={} (LAIATH_MOE_SSD_POOL_FRACTION)",
            n_experts - 1
        );
    }
    Ok(slots as usize)
}

/// Device alloc / async H2D copy / queue wait seam so the pool runs without a GPU in tests.
pub trait Mc5Backend {
    fn alloc(&mut self, bytes: usize) -> Result<*mut u8, anyhow::Error>;
    fn free(&mut self, ptr: *mut u8, bytes: usize);
    /// Enqueue a copy without waiting; the host `src` must stay alive until `wait`.
    fn copy_async(&mut self, dst: *mut u8, src: *const u8, bytes: usize) -> i32;
    /// Block until every copy enqueued so far has completed.
    fn wait(&mut self) -> i32;
}

/// Production backend: USM device memory and the tier copy queue.
pub struct Mc5DeviceBackend;

impl Mc5Backend for Mc5DeviceBackend {
    fn alloc(&mut self, bytes: usize) -> Result<*mut u8, anyhow::Error> {
        let p = laiath_kernels::gpu::raw_malloc_device(bytes);
        if p.is_null() {
            anyhow::bail!("Mc5AosSlotPool: device alloc of {bytes} B failed");
        }
        Ok(p)
    }
    fn free(&mut self, ptr: *mut u8, bytes: usize) {
        laiath_kernels::gpu::raw_free_tracked(ptr, bytes);
    }
    fn copy_async(&mut self, dst: *mut u8, src: *const u8, bytes: usize) -> i32 {
        laiath_kernels::gpu::raw_memcpy_h2d_copy_queue_tiers(dst, src, bytes)
    }
    fn wait(&mut self) -> i32 {
        laiath_kernels::gpu::raw_copy_queue_wait_tiers()
    }
}

/// Whole `.aos` store in host memory, one `Vec<u8>` payload per MoE block (read once at load).
pub struct Mc5HostAos {
    layers: Vec<Option<Vec<u8>>>,
    mat_bytes: usize,
    n_experts: usize,
}

impl Mc5HostAos {
    /// Read `l{L:03}.aos` for each layer in `moe_layers` (WP1 reader validates header and length).
    pub fn load(dir: &Path, n_layers: usize, moe_layers: &[usize]) -> Result<Self, anyhow::Error> {
        let mut layers: Vec<Option<Vec<u8>>> = (0..n_layers).map(|_| None).collect();
        for &l in moe_layers {
            let path = expert_ssd_store::aos_q3k_file_path(dir, l);
            let h = expert_ssd_store::read_aos_q3k_header(&path)?;
            if h.n_experts as usize != expert_ssd_store::MC5_AOS_N_EXPERTS
                || h.record_bytes as usize != expert_ssd_store::MC5_AOS_RECORD_BYTES
            {
                anyhow::bail!("Mc5HostAos: {} geometry {}x{} unexpected", path.display(), h.n_experts, h.record_bytes);
            }
            layers[l] = Some(expert_ssd_store::read_aos_q3k_layer(dir, l)?);
        }
        Ok(Self {
            layers,
            mat_bytes: expert_ssd_store::MC5_AOS_MAT_BYTES,
            n_experts: expert_ssd_store::MC5_AOS_N_EXPERTS,
        })
    }

    /// Build from in-memory payloads (tests): each is `n_experts * 3 * mat_bytes` bytes.
    pub fn from_layers(layers: Vec<Option<Vec<u8>>>, mat_bytes: usize, n_experts: usize) -> Self {
        Self { layers, mat_bytes, n_experts }
    }

    pub fn n_experts(&self) -> usize { self.n_experts }
    pub fn mat_bytes(&self) -> usize { self.mat_bytes }
    pub fn record_bytes(&self) -> usize { 3 * self.mat_bytes }
    pub fn has_layer(&self, layer: usize) -> bool { self.layers.get(layer).is_some_and(|l| l.is_some()) }

    /// Pointer to matrix `plane` (0 gate, 1 up, 2 down) of expert `e` of `layer`.
    fn mat_ptr(&self, layer: usize, e: usize, plane: usize) -> Result<*const u8, anyhow::Error> {
        let buf = self
            .layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .ok_or_else(|| anyhow::anyhow!("Mc5HostAos: layer {layer} not loaded"))?;
        if e >= self.n_experts {
            anyhow::bail!("Mc5HostAos: expert {e} >= {}", self.n_experts);
        }
        Ok(unsafe { buf.as_ptr().add(e * self.record_bytes() + plane * self.mat_bytes) })
    }
}

/// Prefetch / offload counters (plan.md §C-COUNT). Rates are ratios of the sums.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Mc5PoolStats {
    pub issued: u64,
    pub useful: u64,
    pub wasted: u64,
    pub wasted_bytes: u64,
    pub hit_num: u64,
    pub hit_den: u64,
    pub cov_num: u64,
    pub cov_den: u64,
    pub stall_ms: f64,
    // plan.md §C-POOL: row/verify/chunk/eviction counters and decode-phase hit/coverage.
    pub blocks: u64,
    pub rows: u64,
    pub verify_blocks: u64,
    pub verify_rows: u64,
    pub verify_chunks: u64,
    pub evictions: u64,
    pub verify_issued: u64,
    /// Sum over verify-forward MoE layer calls of the distinct routed experts (plan.md §15.1).
    pub verify_experts: u64,
    pub dec_hit_num: u64,
    pub dec_hit_den: u64,
    pub dec_cov_num: u64,
    pub dec_cov_den: u64,
}

impl Mc5PoolStats {
    pub fn hit(&self) -> f64 { if self.hit_den == 0 { 0.0 } else { self.hit_num as f64 / self.hit_den as f64 } }
    pub fn coverage(&self) -> f64 { if self.cov_den == 0 { 0.0 } else { self.cov_num as f64 / self.cov_den as f64 } }
}

struct Mc5BlockSlots {
    n_slots: usize,
    planes: [*mut u8; 3],
    slot_of: HashMap<usize, usize>,
    occupant: Vec<Option<usize>>,
    lru_tick: Vec<u64>,
    freq: Vec<u64>,
    in_flight: Vec<bool>,
}

struct Mc5Pf {
    pred: Vec<usize>,
    issued: Vec<usize>,
}

/// Per MoE block three device planes (gate, up, down) of `n_slots x mat_bytes`; slot s of a plane
/// starts at `plane + s * mat_bytes`, so the AoS kernels take slot ids as expert ids.
pub struct Mc5AosSlotPool {
    host: std::sync::Arc<Mc5HostAos>,
    backend: Box<dyn Mc5Backend>,
    blocks: Vec<Option<Mc5BlockSlots>>,
    tick: u64,
    lfru: bool,
    scored: bool,
    pf: Vec<Option<Mc5Pf>>,
    stats: Mc5PoolStats,
    folded: bool,
}

// Access is serialized by the owner's Mutex, like `Gemma4SlotPool`; raw pointers are device USM.
unsafe impl Send for Mc5AosSlotPool {}

impl Drop for Mc5AosSlotPool {
    fn drop(&mut self) {
        let bytes_of = |b: &Mc5BlockSlots, mat: usize| b.n_slots * mat;
        let mat = self.host.mat_bytes;
        for b in self.blocks.iter().flatten() {
            for &p in &b.planes {
                self.backend.free(p, bytes_of(b, mat));
            }
        }
    }
}

impl Mc5AosSlotPool {
    /// `moe_layers` get `n_slots` slots each; `lfru` selects the eviction score (see `slot_score`).
    pub fn new(
        host: std::sync::Arc<Mc5HostAos>, mut backend: Box<dyn Mc5Backend>, n_layers: usize,
        moe_layers: &[usize], n_slots: usize, lfru: bool,
    ) -> Result<Self, anyhow::Error> {
        if n_slots == 0 || n_slots > host.n_experts {
            anyhow::bail!("Mc5AosSlotPool: n_slots {n_slots} out of range");
        }
        let plane_bytes = n_slots * host.mat_bytes;
        let mut blocks: Vec<Option<Mc5BlockSlots>> = (0..n_layers).map(|_| None).collect();
        for &l in moe_layers {
            let mut planes = [std::ptr::null_mut::<u8>(); 3];
            for i in 0..3 {
                planes[i] = match backend.alloc(plane_bytes) {
                    Ok(p) => p,
                    Err(e) => {
                        for p in planes.iter().take(i) { backend.free(*p, plane_bytes); }
                        for b in blocks.iter().flatten() {
                            for &p in &b.planes { backend.free(p, plane_bytes); }
                        }
                        return Err(e);
                    }
                };
            }
            blocks[l] = Some(Mc5BlockSlots {
                n_slots,
                planes,
                slot_of: HashMap::new(),
                occupant: vec![None; n_slots],
                lru_tick: vec![0; n_slots],
                freq: vec![0; n_slots],
                in_flight: vec![false; n_slots],
            });
        }
        let pf = (0..n_layers).map(|_| None).collect();
        Ok(Self { host, backend, blocks, tick: 0, lfru, scored: true, pf, stats: Mc5PoolStats::default(), folded: false })
    }

    /// Base pointers (gate, up, down) of `layer`'s slot arena; n_experts for the kernels = `n_slots`.
    pub fn planes(&self, layer: usize) -> Result<[*mut u8; 3], anyhow::Error> {
        Ok(self.block(layer)?.planes)
    }

    pub fn n_slots(&self, layer: usize) -> Result<usize, anyhow::Error> { Ok(self.block(layer)?.n_slots) }

    pub fn stats(&self) -> Mc5PoolStats { self.stats }

    /// Count one block / `rows` rows through the pool; `verify_chunks` is Some(chunks) inside a verify forward.
    pub fn note_block(&mut self, rows: u64, verify_chunks: Option<u64>) {
        self.stats.blocks += 1;
        self.stats.rows += rows;
        if let Some(c) = verify_chunks {
            self.stats.verify_blocks += 1;
            self.stats.verify_rows += rows;
            self.stats.verify_chunks += c;
        }
    }

    /// Prefetch ids issued on the verify route (called by the verify prefetch hook).
    pub fn note_verify_issued(&mut self, n: u64) { self.stats.verify_issued += n; }

    /// Distinct routed experts of one MoE layer call in a verify forward (called once per such call).
    pub fn note_verify_experts(&mut self, n: u64) { self.stats.verify_experts += n; }

    /// Number of MoE layers with a slot arena.
    pub fn moe_layers(&self) -> u64 { self.blocks.iter().flatten().count() as u64 }

    /// Whether the following blocks count into the §C-COUNT counters (false for a sequence's first decode row).
    pub fn set_scored(&mut self, scored: bool) { self.scored = scored; }

    /// Slot ids for `ids`, same order (DA-3); -1 for an id that is not resident.
    pub fn remap(&self, layer: usize, ids: &[usize]) -> Vec<i32> {
        match self.block(layer) {
            Ok(b) => crate::model::expert_prefetch::mc5_remap_slots(&b.slot_of, ids),
            Err(_) => vec![-1; ids.len()],
        }
    }

    /// Settle block `layer`'s prefetch bookkeeping against the router's real top-k and measure the
    /// ready-at-block-start hit. Call once at the start of the block's MoE, before `ensure_resident`.
    pub fn record_block_start(&mut self, layer: usize, real: &[usize], decode_phase: bool) {
        let pf = self.pf.get_mut(layer).and_then(|p| p.take());
        if !self.scored {
            return;
        }
        let Some(b) = self.blocks.get(layer).and_then(|b| b.as_ref()) else { return };
        let ready = real
            .iter()
            .filter(|e| b.slot_of.get(e).is_some_and(|&s| !b.in_flight[s]))
            .count() as u64;
        self.stats.hit_num += ready;
        self.stats.hit_den += real.len() as u64;
        self.stats.cov_den += real.len() as u64;
        if decode_phase {
            self.stats.dec_hit_num += ready;
            self.stats.dec_hit_den += real.len() as u64;
            self.stats.dec_cov_den += real.len() as u64;
        }
        if let Some(pf) = pf {
            let cov = real.iter().filter(|e| pf.pred.contains(e)).count() as u64;
            self.stats.cov_num += cov;
            if decode_phase {
                self.stats.dec_cov_num += cov;
            }
            let useful = pf.issued.iter().filter(|e| real.contains(e)).count() as u64;
            let wasted = pf.issued.len() as u64 - useful;
            self.stats.issued += pf.issued.len() as u64;
            self.stats.useful += useful;
            self.stats.wasted += wasted;
            self.stats.wasted_bytes += wasted * self.host.record_bytes() as u64;
        }
    }

    /// Enqueue copies for predicted ids that are neither resident nor in flight; never waits and
    /// never evicts an in-flight slot or one holding an id of this call. Best effort when full.
    pub fn prefetch(&mut self, layer: usize, ids: &[usize]) -> Result<(), anyhow::Error> {
        let protect: std::collections::HashSet<usize> = ids.iter().copied().collect();
        let mut issued = Vec::new();
        for &e in ids {
            if self.block(layer)?.slot_of.contains_key(&e) || issued.contains(&e) {
                continue;
            }
            self.tick += 1;
            let Some(slot) = self.pick_slot(layer, &protect)? else { break };
            self.assign_and_copy(layer, e, slot)?;
            issued.push(e);
        }
        self.pf[layer] = Some(Mc5Pf { pred: ids.to_vec(), issued });
        Ok(())
    }

    /// Make every id resident (waits on in-flight copies of requested ids, copies the rest) and
    /// return slot ids in the order of `ids`. Err when the distinct ids exceed `n_slots`.
    pub fn ensure_resident(&mut self, layer: usize, ids: &[usize]) -> Result<Vec<i32>, anyhow::Error> {
        let n_slots = self.block(layer)?.n_slots;
        let protect: std::collections::HashSet<usize> = ids.iter().copied().collect();
        if protect.len() > n_slots {
            anyhow::bail!("Mc5AosSlotPool: request of {} distinct experts exceeds {n_slots} slots", protect.len());
        }
        let t0 = std::time::Instant::now();
        let mut waited = false;
        for &e in ids {
            self.tick += 1;
            let tick = self.tick;
            if let Some(&s) = self.block(layer)?.slot_of.get(&e) {
                let b = self.blocks[layer].as_mut().unwrap();
                b.lru_tick[s] = tick;
                b.freq[s] += 1;
                continue;
            }
            let slot = match self.pick_slot(layer, &protect)? {
                Some(s) => s,
                None => {
                    // Only in-flight slots outside the request are left: drain the queue, retry.
                    self.wait_all()?;
                    waited = true;
                    self.pick_slot(layer, &protect)?
                        .ok_or_else(|| anyhow::anyhow!("Mc5AosSlotPool: no victim slot for expert {e}"))?
                }
            };
            if self.block(layer)?.occupant[slot].is_some() {
                self.stats.evictions += 1;
            }
            self.assign_and_copy(layer, e, slot)?;
        }
        let b = self.block(layer)?;
        if ids.iter().any(|e| b.slot_of.get(e).is_some_and(|&s| b.in_flight[s])) {
            self.wait_all()?;
            waited = true;
        }
        if waited {
            self.stats.stall_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        Ok(self.remap(layer, ids))
    }

    /// Fold the counters into the process-wide table-prefetch totals (once).
    pub fn fold_into_table_counts(&mut self, prefetch_on: bool) {
        if self.folded {
            return;
        }
        self.folded = true;
        expert_ssd_store::set_table_prefetch_enabled(prefetch_on);
        expert_ssd_store::add_table_prefetch_counts(
            [self.stats.issued, self.stats.useful, 0, self.stats.wasted],
            self.stats.wasted_bytes,
        );
    }

    fn block(&self, layer: usize) -> Result<&Mc5BlockSlots, anyhow::Error> {
        self.blocks
            .get(layer)
            .and_then(|b| b.as_ref())
            .ok_or_else(|| anyhow::anyhow!("Mc5AosSlotPool: layer {layer} has no slot arena"))
    }

    fn wait_all(&mut self) -> Result<(), anyhow::Error> {
        let rc = self.backend.wait();
        if rc != 0 {
            anyhow::bail!("Mc5AosSlotPool: copy queue wait failed (rc={rc})");
        }
        // The wait covers every enqueued copy of every block.
        for b in self.blocks.iter_mut().flatten() {
            b.in_flight.iter_mut().for_each(|f| *f = false);
        }
        Ok(())
    }

    /// Free slot first, else min-score slot whose occupant is not in `protect` and not in flight.
    fn pick_slot(
        &self, layer: usize, protect: &std::collections::HashSet<usize>,
    ) -> Result<Option<usize>, anyhow::Error> {
        let b = self.block(layer)?;
        if let Some(s) = b.occupant.iter().position(|o| o.is_none()) {
            return Ok(Some(s));
        }
        let now = self.tick;
        Ok((0..b.n_slots)
            .filter(|&s| !b.in_flight[s] && b.occupant[s].is_some_and(|o| !protect.contains(&o)))
            .min_by(|&a, &c| {
                // Lowest score evicted first. `slot_score`'s non-LFRU branch (-lru_tick) would
                // evict the most recent slot, so plain LRU uses the tick itself (oldest first).
                let sc = |s: usize| {
                    if self.lfru { slot_score(b.lru_tick[s], b.freq[s], now, true) } else { b.lru_tick[s] as f64 }
                };
                sc(a).partial_cmp(&sc(c)).unwrap_or(std::cmp::Ordering::Equal)
            }))
    }

    /// Bookkeeping for expert `e` taking `slot`, plus the three async plane copies.
    fn assign_and_copy(&mut self, layer: usize, e: usize, slot: usize) -> Result<(), anyhow::Error> {
        let mat = self.host.mat_bytes;
        let tick = self.tick;
        let planes = {
            let b = self.blocks[layer].as_mut().unwrap();
            if let Some(old) = b.occupant[slot].take() {
                b.slot_of.remove(&old);
            }
            b.occupant[slot] = Some(e);
            b.slot_of.insert(e, slot);
            b.lru_tick[slot] = tick;
            b.freq[slot] = 1;
            b.in_flight[slot] = true;
            b.planes
        };
        for (p, &base) in planes.iter().enumerate() {
            let src = self.host.mat_ptr(layer, e, p)?;
            let rc = self.backend.copy_async(unsafe { base.add(slot * mat) }, src, mat);
            if rc != 0 {
                // Leave the slot unoccupied so a failed copy is never read as resident.
                let b = self.blocks[layer].as_mut().unwrap();
                b.occupant[slot] = None;
                b.slot_of.remove(&e);
                b.in_flight[slot] = false;
                anyhow::bail!("Mc5AosSlotPool: H2D copy failed (rc={rc})");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::expert_ssd_store::write_combined_record_file_for_test;
    use crate::model::weights::{split_q4k_to_soa, split_q5_1_to_soa};
    use laiath_kernels::gpu::raw_memcpy_d2h;

    // ---- MiniCPM5 pool tests: host-only fake copy queue (no GPU) ----
    const MC5_MAT: usize = 4;
    const MC5_NE: usize = 10;

    #[derive(Default)]
    struct FakeLog {
        copies: usize,
        waits: usize,
    }
    struct FakeBackend {
        log: std::rc::Rc<std::cell::RefCell<FakeLog>>,
        mem: Vec<Vec<u8>>,
    }
    impl Mc5Backend for FakeBackend {
        fn alloc(&mut self, bytes: usize) -> Result<*mut u8, anyhow::Error> {
            self.mem.push(vec![0u8; bytes]);
            Ok(self.mem.last_mut().unwrap().as_mut_ptr())
        }
        fn free(&mut self, _ptr: *mut u8, _bytes: usize) {}
        fn copy_async(&mut self, dst: *mut u8, src: *const u8, bytes: usize) -> i32 {
            unsafe { std::ptr::copy_nonoverlapping(src, dst, bytes) };
            self.log.borrow_mut().copies += 1;
            0
        }
        fn wait(&mut self) -> i32 {
            self.log.borrow_mut().waits += 1;
            0
        }
    }

    /// Layer 1 is the only MoE block; expert e plane p bytes all equal `e*3+p+1`.
    fn mc5_pool(n_slots: usize) -> (Mc5AosSlotPool, std::rc::Rc<std::cell::RefCell<FakeLog>>) {
        let mut payload = Vec::new();
        for e in 0..MC5_NE {
            for p in 0..3 {
                payload.extend(std::iter::repeat((e * 3 + p + 1) as u8).take(MC5_MAT));
            }
        }
        let host = std::sync::Arc::new(Mc5HostAos::from_layers(vec![None, Some(payload)], MC5_MAT, MC5_NE));
        let log = std::rc::Rc::new(std::cell::RefCell::new(FakeLog::default()));
        let be = FakeBackend { log: log.clone(), mem: Vec::new() };
        let pool = Mc5AosSlotPool::new(host, Box::new(be), 2, &[1], n_slots, false).unwrap();
        (pool, log)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_slots_from_fraction_bounds() {
        assert_eq!(mc5_slots_per_block(0.3, 160, 16).unwrap(), 48);
        assert_eq!(mc5_slots_per_block(0.6, 160, 16).unwrap(), 96);
        assert!(mc5_slots_per_block(0.05, 160, 16).is_err()); // 8 < 16
        assert!(mc5_slots_per_block(1.0, 160, 16).is_err()); // 160 > 159
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_pool_lru_prefers_victim_outside_request() {
        let (mut pool, _log) = mc5_pool(3);
        pool.ensure_resident(1, &[0, 1, 2]).unwrap(); // 0 is the LRU
        // Request {0, 5}: 0 is requested so the victim must be 1 (next LRU), never 0.
        pool.ensure_resident(1, &[0, 5]).unwrap();
        let s = pool.remap(1, &[0, 1, 2, 5]);
        assert!(s[0] >= 0, "requested resident id kept");
        assert_eq!(s[1], -1, "LRU outside the request evicted");
        assert!(s[2] >= 0 && s[3] >= 0);
        // Distinct request wider than the slots is an Err, never an eviction of a requested id.
        assert!(pool.ensure_resident(1, &[0, 1, 2, 3]).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_pool_remap_ids_to_slots() {
        let (mut pool, _log) = mc5_pool(4);
        let ids = [7usize, 2, 9, 2];
        let slots = pool.ensure_resident(1, &ids).unwrap();
        assert_eq!(slots, pool.remap(1, &ids));
        assert_eq!(slots[1], slots[3], "duplicate ids share a slot");
        let planes = pool.planes(1).unwrap();
        for (i, &e) in ids.iter().enumerate() {
            for p in 0..3 {
                let got = unsafe { *planes[p].add(slots[i] as usize * MC5_MAT) };
                assert_eq!(got, (e * 3 + p + 1) as u8, "expert {e} plane {p} at order position {i}");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_prefetch_counters_issued_useful_wasted() {
        let (mut pool, _log) = mc5_pool(6);
        pool.ensure_resident(1, &[0]).unwrap(); // 0 resident: not issued
        pool.prefetch(1, &[0, 1, 2, 3]).unwrap(); // issued 1,2,3
        pool.record_block_start(1, &[0, 1, 2, 9], true); // R: useful 1,2; wasted 3
        let s = pool.stats();
        assert_eq!((s.issued, s.useful, s.wasted), (3, 2, 1));
        assert_eq!(s.wasted_bytes, 1 * 3 * MC5_MAT as u64);
        assert_eq!((s.cov_num, s.cov_den), (3, 4)); // R n P = {0,1,2}
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_coverage_ready_at_block_start() {
        let (mut pool, _log) = mc5_pool(6);
        pool.ensure_resident(1, &[0]).unwrap(); // copy completed (waited)
        pool.prefetch(1, &[1]).unwrap(); // in flight at block start
        pool.record_block_start(1, &[0, 1], true);
        let s = pool.stats();
        assert_eq!((s.hit_num, s.hit_den), (1, 2), "in-flight copy is not ready");
        assert_eq!((s.cov_num, s.cov_den), (1, 2));
        // First decode row of a sequence is excluded.
        pool.set_scored(false);
        pool.record_block_start(1, &[0, 1], true);
        assert_eq!(pool.stats().hit_den, 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_pool_inflight_not_victim() {
        let (mut pool, _log) = mc5_pool(2);
        pool.prefetch(1, &[3, 4]).unwrap(); // both slots in flight
        // A prefetch of other ids finds no victim and issues nothing.
        pool.prefetch(1, &[5, 6]).unwrap();
        let s = pool.remap(1, &[3, 4, 5, 6]);
        assert!(s[0] >= 0 && s[1] >= 0 && s[2] == -1 && s[3] == -1, "in-flight slots kept: {s:?}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_ensure_waits_inflight() {
        let (mut pool, log) = mc5_pool(4);
        pool.prefetch(1, &[3]).unwrap();
        assert_eq!((log.borrow().copies, log.borrow().waits), (3, 0));
        let slots = pool.ensure_resident(1, &[3]).unwrap();
        assert_eq!((log.borrow().copies, log.borrow().waits), (3, 1), "waits, no re-copy");
        assert_eq!(slots, pool.remap(1, &[3]));
        // Now complete: a second ensure neither copies nor waits.
        pool.ensure_resident(1, &[3]).unwrap();
        assert_eq!((log.borrow().copies, log.borrow().waits), (3, 1));
    }

    // `ssd_pool_stats_enabled()`/`ssd_pool_lfru_enabled()` cache their env-var
    // read in a process-wide `OnceLock` (see `expert_ssd_store.rs`) — the
    // FIRST call anywhere in this test binary wins for the rest of the run,
    // and other modules' tests (expert_host_pool, ssd_io_pool) read both
    // flags with the vars unset, so this `Once`-gated set only takes effect
    // when this file's tests run first. The hit/miss counters are therefore
    // forced on under `cfg(test)` in `ensure_resident` instead. LFRU is disabled (pure-LRU scoring) not because
    // any test asserts a *specific* eviction victim (this file's eviction
    // test deliberately avoids depending on the scorer's exact tie-breaking/
    // recency semantics — see that test's comment) but simply so the
    // process-wide cached value is pinned to a single known setting.
    static ENV_ONCE: std::sync::Once = std::sync::Once::new();
    fn init_env_once() {
        ENV_ONCE.call_once(|| unsafe {
            std::env::set_var("LAIATH_SSD_POOL_STATS", "1");
            std::env::set_var("LAIATH_SSD_POOL_LFRU", "0");
        });
    }

    // Toy Gemma4-shaped dims, NOT real model sizes — chosen only to satisfy
    // `Q4kSoaExperts`/`Q5_1SoaExperts`'s block-alignment asserts
    // (`ncols % 256 == 0` for the Q4_K gate_up arena, `ncols % 32 == 0` for
    // the Q5_1 down arena) while keeping per-expert byte counts tiny.
    const HIDDEN: usize = 256; // Q4_K QK_K (256) exactly 1 block/row
    const INTERMEDIATE: usize = 32; // Q5_1 QK (32) exactly 1 block/row
    const FUSED_NROWS: usize = 2 * INTERMEDIATE; // gate_up fused rows
    const GATE_UP_AOS_BYTES: usize = FUSED_NROWS * 144; // 144 B/Q4_K block, 1 block/row
    const DOWN_AOS_BYTES: usize = HIDDEN * 24; // 24 B/Q5_1 block, 1 block/row

    /// Distinct, recognizable per-expert byte pattern (not a uniform fill —
    /// every byte also carries a within-expert index so a mis-split/
    /// mis-offset bug inside the pool's H2D copy would be caught, not just a
    /// wrong-expert bug).
    fn synth_gate_up_expert(seed: u8) -> Vec<u8> {
        (0..GATE_UP_AOS_BYTES).map(|i| seed.wrapping_add(i as u8)).collect()
    }
    fn synth_down_expert(seed: u8) -> Vec<u8> {
        (0..DOWN_AOS_BYTES).map(|i| seed.wrapping_add(0x40).wrapping_add(i as u8)).collect()
    }

    fn test_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("gemma4_slot_pool_test_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// Build a synthetic single-layer combined store with `n_experts`
    /// distinctly-tagged experts and open a `Gemma4SlotPool` against it.
    /// `n_slots` is whatever `Gemma4SlotPool::new` derives from `n_experts`
    /// and the process-wide pool fraction (default 0.6, never overridden by
    /// this file — see `init_env_once`'s doc comment for the equivalent
    /// env-var-determinism reasoning, which also applies to
    /// `LAIATH_MOE_SSD_POOL_FRACTION`'s `OnceLock` even though this file
    /// never sets it itself).
    /// NOTE the returned `GpuDevice` MUST be kept alive (bound in the caller,
    /// not dropped) for as long as the returned `Gemma4SlotPool` is used:
    /// `GpuDevice` is an RAII handle whose `Drop` shuts down the process-wide
    /// SYCL queue (`gpu.rs`'s "Init on creation, shutdown on drop" doc
    /// comment) that `Gemma4SlotPool::ensure_resident`'s H2D copies depend
    /// on — dropping it early (e.g. by not binding this fn's 5th return
    /// value) makes every subsequent `raw_memcpy_h2d` fail with rc=-1
    /// (`g_queue` null in `gpu_runtime.cpp`), which is exactly what this
    /// comment is here to prevent a future edit from reintroducing.
    fn build_pool(name: &str, n_experts: usize) -> (Gemma4SlotPool, Vec<Vec<u8>>, Vec<Vec<u8>>, std::path::PathBuf, GpuDevice) {
        init_env_once();
        let dir = test_dir(name);
        let gate_up_aos: Vec<Vec<u8>> = (0..n_experts)
            .map(|e| synth_gate_up_expert((e as u8).wrapping_mul(31).wrapping_add(1)))
            .collect();
        let down_aos: Vec<Vec<u8>> = (0..n_experts)
            .map(|e| synth_down_expert((e as u8).wrapping_mul(31).wrapping_add(1)))
            .collect();
        write_combined_record_file_for_test(&dir, 0, n_experts, 12, &gate_up_aos, 7, &down_aos).unwrap();

        let gpu = GpuDevice::init().expect(
            "GpuDevice::init() failed — this test requires real Intel GPU hardware/oneAPI \
             runtime (no CPU/mock GpuDevice fixture exists in this crate; grepped for one)",
        );
        let pool = Gemma4SlotPool::new(&dir, 1, n_experts, HIDDEN, INTERMEDIATE, &gpu).unwrap();
        (pool, gate_up_aos, down_aos, dir, gpu)
    }

    fn read_slot_plane(view: &DeviceView<u8>, slot: usize, plane_len: usize) -> Vec<u8> {
        let mut buf = vec![0u8; plane_len];
        let rc = unsafe {
            raw_memcpy_d2h(buf.as_mut_ptr(), view.as_ptr().add(slot * plane_len), plane_len)
        };
        assert_eq!(rc, 0, "device-to-host copy failed (rc={rc})");
        buf
    }

    /// Read slot `slot`'s bytes back off the GPU for every gate_up/down
    /// plane and assert they exactly match the source AOS for expert `eid`,
    /// split the same way `append_soa_only`'s dtype-12/7 arms do.
    fn assert_slot_matches_expert(
        pool: &Gemma4SlotPool,
        layer: usize,
        slot: i32,
        gate_up_aos: &[Vec<u8>],
        down_aos: &[Vec<u8>],
        eid: usize,
    ) {
        let (gu, down) = pool.planes(layer).unwrap();
        let slot = slot as usize;

        let (exp_d, exp_dmin, exp_sc, exp_qs) = split_q4k_to_soa(&gate_up_aos[eid]);
        let gu_lens = q4k_plane_lens(gu.nrows, gu.ncols);
        assert_eq!(read_slot_plane(&gu.d, slot, gu_lens[0]), exp_d, "gate_up d plane, expert {eid}");
        assert_eq!(read_slot_plane(&gu.dmin, slot, gu_lens[1]), exp_dmin, "gate_up dmin plane, expert {eid}");
        assert_eq!(read_slot_plane(&gu.scales, slot, gu_lens[2]), exp_sc, "gate_up scales plane, expert {eid}");
        assert_eq!(read_slot_plane(&gu.qs, slot, gu_lens[3]), exp_qs, "gate_up qs plane, expert {eid}");

        let (exp_dd, exp_m, exp_qh, exp_dqs) = split_q5_1_to_soa(&down_aos[eid]);
        let down_lens = q5_1_plane_lens(down.nrows, down.ncols);
        assert_eq!(read_slot_plane(&down.d, slot, down_lens[0]), exp_dd, "down d plane, expert {eid}");
        assert_eq!(read_slot_plane(&down.m, slot, down_lens[1]), exp_m, "down m plane, expert {eid}");
        assert_eq!(read_slot_plane(&down.qh, slot, down_lens[2]), exp_qh, "down qh plane, expert {eid}");
        assert_eq!(read_slot_plane(&down.qs, slot, down_lens[3]), exp_dqs, "down qs plane, expert {eid}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn round_trip_bytes_match_source() {
        let n_experts = 5; // n_slots = ceil(5*0.6) = 3
        let (mut pool, gate_up_aos, down_aos, dir, _gpu) = build_pool("roundtrip", n_experts);
        let ids = [2usize, 0usize]; // fewer distinct experts than capacity
        let slots = pool.ensure_resident(0, &ids).unwrap();
        for (i, &eid) in ids.iter().enumerate() {
            assert_slot_matches_expert(&pool, 0, slots[i], &gate_up_aos, &down_aos, eid);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ensure_resident_preserves_input_order() {
        let n_experts = 5; // n_slots = 3
        let (mut pool, _gu, _down, dir, _gpu) = build_pool("order", n_experts);
        let ids = [3usize, 1usize, 4usize]; // exactly fills capacity, no eviction
        let slots = pool.ensure_resident(0, &ids).unwrap();
        assert_eq!(slots.len(), ids.len());

        // Distinct experts -> distinct slot ids (order isn't just "same slot
        // for everything"), AND each position's slot must be individually
        // re-resolvable (a single-element re-request for expert `ids[i]`
        // must return exactly `slots[i]`) proving the returned vec really is
        // positional per input id, not sorted/grouped by slot id.
        let mut seen = std::collections::HashSet::new();
        for &s in &slots {
            assert!(seen.insert(s), "distinct experts must not share a slot");
        }
        for (i, &eid) in ids.iter().enumerate() {
            let again = pool.ensure_resident(0, &[eid]).unwrap();
            assert_eq!(again[0], slots[i], "expert {eid} must resolve to its original positional slot {}", slots[i]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cache_hit_returns_same_slot_and_is_not_a_miss() {
        let n_experts = 5;
        let (mut pool, _gu, _down, dir, _gpu) = build_pool("hit", n_experts);
        let before = pool.snapshot();
        let s1 = pool.ensure_resident(0, &[2]).unwrap();
        let after_first = pool.snapshot();
        assert_eq!(after_first.1, before.1 + 1, "first request for a never-seen expert must be a miss");

        let s2 = pool.ensure_resident(0, &[2]).unwrap();
        let after_second = pool.snapshot();
        assert_eq!(s1[0], s2[0], "repeated request for the same expert must return the same slot id");
        assert_eq!(after_second.0, after_first.0 + 1, "second request for an already-resident expert must count as a hit");
        assert_eq!(after_second.1, after_first.1, "second request must NOT count as an additional miss");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn eviction_then_refetch_returns_correct_bytes() {
        let n_experts = 8; // n_slots = ceil(8*0.6) = 5
        let (mut pool, gate_up_aos, down_aos, dir, _gpu) = build_pool("evict", n_experts);
        let (_h0, m0) = pool.snapshot();

        // Round 1: fill all 5 slots with 5 distinct experts.
        let r1_ids = [0usize, 1, 2, 3, 4];
        let r1 = pool.ensure_resident(0, &r1_ids).unwrap();
        for (i, &eid) in r1_ids.iter().enumerate() {
            assert_slot_matches_expert(&pool, 0, r1[i], &gate_up_aos, &down_aos, eid);
        }
        let (_h1, m1) = pool.snapshot();
        assert_eq!(m1, m0 + 5, "5 distinct first-time fetches must all be misses");

        // Round 2: request 3 MORE distinct experts not yet resident. The
        // pool is already full (5/5), so this must not error and must force
        // eviction of some of round 1's experts (doesn't matter which — see
        // round 3 below).
        let r2_ids = [5usize, 6, 7];
        let r2 = pool.ensure_resident(0, &r2_ids).unwrap();
        for (i, &eid) in r2_ids.iter().enumerate() {
            assert_slot_matches_expert(&pool, 0, r2[i], &gate_up_aos, &down_aos, eid);
        }
        let (_h2, m2) = pool.snapshot();
        assert_eq!(m2, m1 + 3, "3 newly-requested experts must all be misses");

        // Round 3: re-request every expert 0..8 individually. Whichever ones
        // survived round 2 come back as cache hits; whichever were evicted
        // must be transparently refetched from disk (a miss) with CORRECT
        // byte content — this is the actual "eviction + refill correctness"
        // proof, independent of which slots the scorer chose to evict.
        for eid in 0..n_experts {
            let slots = pool.ensure_resident(0, &[eid]).unwrap();
            assert_slot_matches_expert(&pool, 0, slots[0], &gate_up_aos, &down_aos, eid);
        }
        let (_h3, m3) = pool.snapshot();
        assert!(m3 > m2,
            "pool capacity (5) < total distinct experts touched (8), so at least one of \
             round 1's experts must have been evicted by round 2 and required a real re-fetch \
             (an additional miss) in round 3 (m2={m2}, m3={m3})");

        let _ = std::fs::remove_dir_all(&dir);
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
    fn wp22d1_slot_score_lfru_and_lru() {
        // LFRU: freq / (now - tick + 1); fixed by the formula.
        assert_eq!(slot_score(10, 6, 13, true), 6.0 / 4.0);
        // saturating age: now < tick gives age 1.
        assert_eq!(slot_score(10, 5, 3, true), 5.0);
        // pure LRU: -tick, freq/now ignored.
        assert_eq!(slot_score(7, 100, 50, false), -7.0);
        assert!(slot_score(3, 0, 0, false) > slot_score(9, 0, 0, false), "older tick is evicted first");
    }
}
