// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Inkling-2 routed-expert offload: slot pool, wave split, slot-fill fence and the pre-flight guard.
//!
//! Follows `Mc5AosSlotPool` (`expert_slot_pool.rs`) with these differences (plan.md section 5):
//! - two planes per MoE layer (fused gate_up, down), each `n_slots x mat_bytes`, one allocation per plane
//!   that never exceeds the runtime `max_mem_alloc_size` (C-ALLOC);
//! - a per-slot F32 scale array per NVFP4 plane, written on slot fill (`slot_scale[s] = scale[expert]`,
//!   C-SLOTSCALE);
//! - expert bytes are copied straight from the GGUF mmap through [`Inkling2HostSource`] (C-HOSTMAP);
//! - `split_waves` splits one MoE call into waves of at most `n_slots` distinct experts (C-WAVE);
//! - `Inkling2SlotBackend` fills on the in-order compute queue (copy-after-compute, RT-115).
//!
//! The backend trait is local (not `Mc5Backend`) because `expert_slot_pool` is gated on `sycl` while
//! the guard and pool tests here are host-only; the production backend implements both traits.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use anyhow::{bail, Result};

/// Plane index of the fused gate_up expert tensor.
pub const PLANE_GATE_UP: usize = 0;
/// Plane index of the down expert tensor.
pub const PLANE_DOWN: usize = 1;
const N_PLANES: usize = 2;
/// A decode step routes 8 distinct experts; fewer slots than this per layer is refused at load.
pub const MIN_SLOTS: usize = 8;
/// Default `--expert-pool-margin-mib` (PROXY; V06 records the measured slack).
pub const DEFAULT_MARGIN_MIB: u64 = 512;

// ---------------------------------------------------------------------------
// Pure budget arithmetic and the pre-flight guard
// ---------------------------------------------------------------------------

/// The RA-3 terms other than `resident` (all bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocTerms {
    pub dense: u64,
    pub kv: u64,
    pub conv: u64,
    pub scratch: u64,
    pub margin: u64,
}

impl AllocTerms {
    /// `dense + kv + conv + scratch + margin` (generic pools are 0, C-POOLSKIP).
    pub fn fixed(&self) -> u64 {
        self.dense
            .saturating_add(self.kv)
            .saturating_add(self.conv)
            .saturating_add(self.scratch)
            .saturating_add(self.margin)
    }

    /// `dense + kv + conv`: the terms already allocated when the guard runs (the engine KV backing and
    /// the conv pool are allocated before `init_inkling2_pool`), so already missing from MemAvailable
    /// on UMA; [`uma_limit`] adds this back, else `kv` and `conv` are counted twice.
    pub fn allocated(&self) -> u64 {
        self.dense.saturating_add(self.kv).saturating_add(self.conv)
    }
}

/// `--expert-resident-gib`: `auto` or a forced budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResidentKnob {
    Auto,
    Gib(f64),
}

impl ResidentKnob {
    /// `None` and `"auto"` give `Auto`; a positive number gives `Gib`.
    pub fn parse(s: Option<&str>) -> Result<Self> {
        match s.map(str::trim) {
            None | Some("") | Some("auto") => Ok(Self::Auto),
            Some(v) => match v.parse::<f64>() {
                Ok(g) if g.is_finite() && g > 0.0 => Ok(Self::Gib(g)),
                _ => bail!("--expert-resident-gib: '{v}' is neither 'auto' nor a positive number"),
            },
        }
    }
}

fn refused(need: u64, limit: &str) -> String {
    format!("INKLING2-OFFLOAD-REFUSED need={need} limit={limit}")
}

/// RA-3 inequality: `fixed + resident <= limit`. Err carries the `INKLING2-OFFLOAD-REFUSED` text.
/// Equality is accepted; `limit == None` (unknown) is refused, never guessed.
pub fn guard(t: &AllocTerms, resident: u64, limit: Option<u64>) -> Result<(), String> {
    let need = t.fixed().saturating_add(resident);
    match limit {
        None => Err(refused(need, "unknown")),
        Some(l) if need > l => Err(refused(need, &l.to_string())),
        Some(_) => Ok(()),
    }
}

/// Resident budget in bytes for a knob. `Auto` solves the inequality for `resident`
/// (`limit - fixed`) and refuses when the limit is unknown or below the fixed terms; `Gib` is a
/// forced budget that must itself pass [`guard`] when the limit is known.
pub fn solve_resident(t: &AllocTerms, knob: ResidentKnob, limit: Option<u64>) -> Result<u64, String> {
    match knob {
        ResidentKnob::Auto => match limit {
            None => Err(refused(t.fixed(), "unknown")),
            Some(l) if t.fixed() > l => Err(refused(t.fixed(), &l.to_string())),
            Some(l) => Ok(l - t.fixed()),
        },
        ResidentKnob::Gib(g) => {
            let r = (g * (1u64 << 30) as f64) as u64;
            if limit.is_some() {
                guard(t, r, limit)?;
            }
            Ok(r)
        }
    }
}

/// Pool limit: the TTM limit capped by host `MemAvailable` minus the OS reserve. Mirrors the rule of
/// `expert_tiers::host_budget_ok` (cap = min(TTM, MemAvailable - os_reserve)) with two differences:
/// `dense` is added back to the MemAvailable term (it is already allocated, so already missing from
/// MemAvailable on UMA, while [`AllocTerms::fixed`] counts it again; the caller passes
/// [`AllocTerms::allocated`], which also holds the pre-allocated KV backing and conv pool), and no `TTM_MARGIN_BYTES` is
/// taken from the TTM term (the pool carries its own `margin` term). `ttm == None` stays `None`;
/// `mem_available == None` skips the MemAvailable term.
pub fn uma_limit(ttm: Option<u64>, dense: u64, mem_available: Option<u64>, os_reserve: u64) -> Option<u64> {
    let t = ttm?;
    match mem_available {
        None => Some(t),
        Some(m) => Some(t.min(dense.saturating_add(m.saturating_sub(os_reserve)))),
    }
}

/// `INKLING2-LIMIT ttm=<b|unknown> mem_available=<b|unknown> os_reserve=<b> dense=<b> limit=<b|unknown>`.
pub fn limit_line(
    ttm: Option<u64>, mem_available: Option<u64>, os_reserve: u64, dense: u64, limit: Option<u64>,
) -> String {
    let f = |v: Option<u64>| v.map_or_else(|| "unknown".to_string(), |x| x.to_string());
    format!(
        "INKLING2-LIMIT ttm={} mem_available={} os_reserve={} dense={} limit={}",
        f(ttm),
        f(mem_available),
        os_reserve,
        dense,
        f(limit)
    )
}

/// Refuse a config with fewer than [`MIN_SLOTS`] slots per layer: `need` = 8 slots of the layer,
/// `limit` = the bytes of the slots that fit.
pub fn guard_min_slots(n_slots: usize, slot_bytes_layer: u64) -> Result<(), String> {
    if n_slots < MIN_SLOTS {
        return Err(refused(
            MIN_SLOTS as u64 * slot_bytes_layer,
            &(n_slots as u64 * slot_bytes_layer).to_string(),
        ));
    }
    Ok(())
}

/// Largest slot count whose plane allocation (`n * mat_bytes`) stays within `max_alloc`.
pub fn plane_slot_cap(mat_bytes: u64, max_alloc: u64) -> usize {
    if mat_bytes == 0 { usize::MAX } else { (max_alloc / mat_bytes) as usize }
}

/// Uniform slot count for every MoE layer: `resident / sum(per-layer slot bytes)`, capped at the
/// expert count and at the per-plane max-alloc cap.
pub fn slots_for_budget(resident: u64, slot_bytes_all_layers: u64, n_experts: usize, plane_cap: usize) -> usize {
    if slot_bytes_all_layers == 0 {
        return 0;
    }
    ((resident / slot_bytes_all_layers) as usize).min(n_experts).min(plane_cap)
}

/// Splits the expert-sorted ids of one MoE call into consecutive ranges of at most `n_slots`
/// distinct ids (C-WAVE). One range when the distinct count fits; empty input gives no range.
pub fn split_waves(sorted_expert_ids: &[usize], n_slots: usize) -> Vec<Range<usize>> {
    let cap = n_slots.max(1);
    let mut out = Vec::new();
    let mut start = 0;
    let mut distinct = 0;
    for i in 0..sorted_expert_ids.len() {
        let new_id = i == start || sorted_expert_ids[i] != sorted_expert_ids[i - 1];
        if new_id {
            if distinct == cap {
                out.push(start..i);
                start = i;
                distinct = 0;
            }
            distinct += 1;
        }
    }
    if start < sorted_expert_ids.len() {
        out.push(start..sorted_expert_ids.len());
    }
    out
}

/// `RssAnon` of `/proc/self/status` in bytes (0 when unreadable): the RA-11 host memory figure.
pub fn read_rss_anon_bytes() -> u64 {
    let Ok(s) = std::fs::read_to_string("/proc/self/status") else { return 0 };
    s.lines()
        .find_map(|l| l.strip_prefix("RssAnon:"))
        .and_then(|r| r.split_whitespace().next()?.parse::<u64>().ok())
        .map(|kb| kb * 1024)
        .unwrap_or(0)
}

/// The `INKLING2-ALLOC` tally line (every RA-3 term; `resident` = the budget the knob solved).
pub fn alloc_line(t: &AllocTerms, resident: u64, limit: Option<u64>, host_anon: u64) -> String {
    let total = t.fixed().saturating_add(resident);
    let (lim, fits) = match limit {
        Some(l) => (l.to_string(), (total <= l) as u8),
        None => ("unknown".to_string(), 0),
    };
    format!(
        "INKLING2-ALLOC dense={} resident={} kv={} conv={} scratch={} margin={} total={} limit={} fits={} host_anon={}",
        t.dense, resident, t.kv, t.conv, t.scratch, t.margin, total, lim, fits, host_anon
    )
}

/// `INKLING2-DEVICE tracked=<b> peak=<b> limit=<b|unknown>`.
pub fn device_line(tracked: usize, peak: usize, limit: Option<u64>) -> String {
    match limit {
        Some(l) => format!("INKLING2-DEVICE tracked={tracked} peak={peak} limit={l}"),
        None => format!("INKLING2-DEVICE tracked={tracked} peak={peak} limit=unknown"),
    }
}

/// Result of [`plan_offload`].
#[derive(Debug, Clone, PartialEq)]
pub struct OffloadPlan {
    pub n_slots: usize,
    /// The resident budget the knob solved (the `resident=` field of INKLING2-ALLOC).
    pub resident_budget: u64,
    pub alloc_line: String,
}

/// Pre-flight: solve the knob, derive `n_slots`, apply both guards. Err = the refusal text; the
/// caller prints it and fails the load before any device allocation.
pub fn plan_offload(
    t: &AllocTerms, knob: ResidentKnob, limit: Option<u64>, host: &dyn Inkling2HostSource, max_alloc: u64,
    host_anon: u64,
) -> Result<OffloadPlan, String> {
    let resident = solve_resident(t, knob, limit)?;
    let layers = host.layers();
    let mut all = 0u64;
    let mut max_layer = 0u64;
    let mut cap = usize::MAX;
    for &l in &layers {
        let mut lb = 0u64;
        for p in 0..N_PLANES {
            let m = host.mat_bytes(l, p) as u64;
            lb += m;
            cap = cap.min(plane_slot_cap(m, max_alloc));
        }
        all += lb;
        max_layer = max_layer.max(lb);
    }
    let n_slots = slots_for_budget(resident, all, host.n_experts(), cap);
    guard_min_slots(n_slots, max_layer)?;
    Ok(OffloadPlan { n_slots, resident_budget: resident, alloc_line: alloc_line(t, resident, limit, host_anon) })
}

// ---------------------------------------------------------------------------
// Seams
// ---------------------------------------------------------------------------

/// Device alloc / H2D copy seam so the pool runs without a GPU in tests.
pub trait Inkling2Backend {
    fn alloc(&mut self, bytes: usize) -> Result<*mut u8>;
    fn free(&mut self, ptr: *mut u8, bytes: usize);
    /// Copy `bytes` from host `src` to device `dst`. After it returns, any kernel enqueued before
    /// the call has finished reading and the copy is visible (in-order contract); `src` may be
    /// released once `wait` returned.
    fn copy_async(&mut self, dst: *mut u8, src: *const u8, bytes: usize) -> i32;
    fn wait(&mut self) -> i32;
}

/// Where expert bytes and scales come from (production: GGUF mmap, `weights.rs`).
pub trait Inkling2HostSource {
    fn n_experts(&self) -> usize;
    /// Layers that own expert planes.
    fn layers(&self) -> Vec<usize>;
    /// Bytes of one expert of `plane` (`PLANE_GATE_UP` / `PLANE_DOWN`) of `layer`.
    fn mat_bytes(&self, layer: usize, plane: usize) -> usize;
    /// Pointer to the `mat_bytes` bytes of expert `e` (valid for the source's lifetime).
    fn mat_ptr(&self, layer: usize, plane: usize, e: usize) -> Result<*const u8>;
    /// Per-expert F32 scale of that plane; `None` when the plane has no scale (layers 20-23).
    fn scale(&self, layer: usize, plane: usize, e: usize) -> Option<f32>;
}

/// Production backend. Existing `Mc5DeviceBackend` was considered and rejected: its copy goes on the
/// out-of-order `g_copy_queue` and orders only compute-after-copy, not copy-after-compute (a slot
/// could be overwritten while a wave-w kernel still reads it, RT-115). `raw_memcpy_h2d` is a blocking
/// `g_queue->memcpy(..).wait()` on the in-order compute queue: it starts after every earlier kernel
/// and returns when the copy is done, so `wait` is a no-op.
#[cfg(feature = "sycl")]
pub struct Inkling2SlotBackend;

#[cfg(feature = "sycl")]
impl Inkling2Backend for Inkling2SlotBackend {
    fn alloc(&mut self, bytes: usize) -> Result<*mut u8> {
        let p = laiath_kernels::gpu::raw_malloc_device(bytes);
        if p.is_null() {
            bail!("Inkling2SlotPool: device alloc of {bytes} B failed");
        }
        Ok(p)
    }
    fn free(&mut self, ptr: *mut u8, bytes: usize) {
        laiath_kernels::gpu::raw_free_tracked(ptr, bytes);
    }
    fn copy_async(&mut self, dst: *mut u8, src: *const u8, bytes: usize) -> i32 {
        laiath_kernels::gpu::raw_memcpy_h2d(dst, src, bytes)
    }
    fn wait(&mut self) -> i32 {
        0
    }
}

#[cfg(feature = "sycl")]
impl crate::model::expert_slot_pool::Mc5Backend for Inkling2SlotBackend {
    fn alloc(&mut self, bytes: usize) -> Result<*mut u8, anyhow::Error> {
        Inkling2Backend::alloc(self, bytes)
    }
    fn free(&mut self, ptr: *mut u8, bytes: usize) {
        Inkling2Backend::free(self, ptr, bytes)
    }
    fn copy_async(&mut self, dst: *mut u8, src: *const u8, bytes: usize) -> i32 {
        Inkling2Backend::copy_async(self, dst, src, bytes)
    }
    fn wait(&mut self) -> i32 {
        0
    }
}

// ---------------------------------------------------------------------------
// Pool
// ---------------------------------------------------------------------------

/// Cumulative counters (EXPERT-POOL line).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Inkling2PoolStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Cumulative waves (one per `ensure_resident` call).
    pub waves: u64,
    /// Cumulative MoE calls with more than one wave (`note_moe_call`).
    pub multiwave: u64,
}

struct PlaneSlots {
    base: *mut u8,
    mat: usize,
    /// Device `f32 [n_slots]` (null when the plane has no scale).
    scale_dev: *mut u8,
    /// Host mirror the scale copies read from (never resized, so its addresses stay valid).
    scale_host: Vec<f32>,
}

struct LayerSlots {
    n_slots: usize,
    planes: [PlaneSlots; N_PLANES],
    slot_of: HashMap<usize, usize>,
    occupant: Vec<Option<usize>>,
    lru_tick: Vec<u64>,
}

/// Per MoE layer two device planes of `n_slots x mat_bytes`; slot `s` of a plane starts at
/// `base + s * mat`, so the expert kernels take slot ids as expert ids.
pub struct Inkling2SlotPool {
    host: Arc<dyn Inkling2HostSource>,
    backend: Box<dyn Inkling2Backend>,
    layers: Vec<Option<LayerSlots>>,
    tick: u64,
    stats: Inkling2PoolStats,
    slot_ids: *mut u8,
    slot_ids_cap: usize,
}

// Access is serialized by the owner; raw pointers are device USM.
unsafe impl Send for Inkling2SlotPool {}

impl Drop for Inkling2SlotPool {
    fn drop(&mut self) {
        for ls in self.layers.iter().flatten() {
            for p in &ls.planes {
                if !p.base.is_null() {
                    self.backend.free(p.base, ls.n_slots * p.mat);
                }
                if !p.scale_dev.is_null() {
                    self.backend.free(p.scale_dev, ls.n_slots * 4);
                }
            }
        }
        if !self.slot_ids.is_null() {
            self.backend.free(self.slot_ids, self.slot_ids_cap * 4);
        }
    }
}

impl Inkling2SlotPool {
    /// Allocate `n_slots` slots on every layer of `host.layers()`, `n_layers` = layer index bound.
    /// Every plane allocation must be <= `max_alloc` (C-ALLOC). `max_pairs` sizes the device slot-id
    /// buffer (routed (token, k) pairs of one call).
    pub fn new(
        host: Arc<dyn Inkling2HostSource>, backend: Box<dyn Inkling2Backend>, n_layers: usize, n_slots: usize,
        max_alloc: u64, max_pairs: usize,
    ) -> Result<Self> {
        if n_slots == 0 || n_slots > host.n_experts() {
            bail!("Inkling2SlotPool: n_slots {n_slots} out of range 1..={}", host.n_experts());
        }
        let mut pool = Self {
            host: host.clone(),
            backend,
            layers: (0..n_layers).map(|_| None).collect(),
            tick: 0,
            stats: Inkling2PoolStats::default(),
            slot_ids: std::ptr::null_mut(),
            slot_ids_cap: 0,
        };
        for l in host.layers() {
            let mk = |p: usize| PlaneSlots {
                base: std::ptr::null_mut(),
                mat: host.mat_bytes(l, p),
                scale_dev: std::ptr::null_mut(),
                scale_host: if host.scale(l, p, 0).is_some() { vec![1.0; n_slots] } else { Vec::new() },
            };
            if l >= n_layers {
                bail!("Inkling2SlotPool: layer {l} >= n_layers {n_layers}");
            }
            // Insert with null pointers first: Drop frees only what was allocated.
            pool.layers[l] = Some(LayerSlots {
                n_slots,
                planes: [mk(PLANE_GATE_UP), mk(PLANE_DOWN)],
                slot_of: HashMap::new(),
                occupant: vec![None; n_slots],
                lru_tick: vec![0; n_slots],
            });
            for p in 0..N_PLANES {
                let (mat, has_scale) = {
                    let pl = &pool.layers[l].as_ref().unwrap().planes[p];
                    (pl.mat, !pl.scale_host.is_empty())
                };
                let bytes = n_slots * mat;
                if bytes as u64 > max_alloc {
                    bail!("Inkling2SlotPool: layer {l} plane {p} needs {bytes} B > max alloc {max_alloc}");
                }
                let base = pool.backend.alloc(bytes)?;
                pool.layers[l].as_mut().unwrap().planes[p].base = base;
                if has_scale {
                    let sc = pool.backend.alloc(n_slots * 4)?;
                    pool.layers[l].as_mut().unwrap().planes[p].scale_dev = sc;
                }
            }
        }
        if max_pairs > 0 {
            pool.slot_ids = pool.backend.alloc(max_pairs * 4)?;
            pool.slot_ids_cap = max_pairs;
        }
        Ok(pool)
    }

    fn layer_mut(&mut self, layer: usize) -> Result<&mut LayerSlots> {
        self.layers
            .get_mut(layer)
            .and_then(|b| b.as_mut())
            .ok_or_else(|| anyhow::anyhow!("Inkling2SlotPool: layer {layer} has no slot arena"))
    }

    fn layer(&self, layer: usize) -> Result<&LayerSlots> {
        self.layers
            .get(layer)
            .and_then(|b| b.as_ref())
            .ok_or_else(|| anyhow::anyhow!("Inkling2SlotPool: layer {layer} has no slot arena"))
    }

    pub fn n_slots(&self, layer: usize) -> Result<usize> {
        Ok(self.layer(layer)?.n_slots)
    }

    /// Slot pool base of `plane` (the kernels' `weight_base`).
    pub fn plane_base(&self, layer: usize, plane: usize) -> Result<*mut u8> {
        Ok(self.layer(layer)?.planes[plane].base)
    }

    /// Per-slot byte stride of `plane` (the kernels' `expert_stride`).
    pub fn plane_stride(&self, layer: usize, plane: usize) -> Result<usize> {
        Ok(self.layer(layer)?.planes[plane].mat)
    }

    /// Device `f32 [n_slots]` slot-scale array of `plane`; null when the plane has no scale.
    pub fn slot_scale(&self, layer: usize, plane: usize) -> Result<*const f32> {
        Ok(self.layer(layer)?.planes[plane].scale_dev as *const f32)
    }

    pub fn stats(&self) -> Inkling2PoolStats {
        self.stats
    }

    /// Bytes of every slot plane and scale array (the EXPERT-POOL `resident_bytes`).
    pub fn resident_bytes(&self) -> u64 {
        self.layers
            .iter()
            .flatten()
            .map(|ls| {
                ls.planes
                    .iter()
                    .map(|p| (ls.n_slots * p.mat) as u64 + if p.scale_dev.is_null() { 0 } else { ls.n_slots as u64 * 4 })
                    .sum::<u64>()
            })
            .sum()
    }

    /// Count one finished MoE call with `n_waves` waves (`multiwave` += 1 when `n_waves > 1`).
    pub fn note_moe_call(&mut self, n_waves: usize) {
        if n_waves > 1 {
            self.stats.multiwave += 1;
        }
    }

    /// Slot ids for `ids` in order, -1 when absent.
    pub fn remap(&self, layer: usize, ids: &[usize]) -> Vec<i32> {
        match self.layer(layer) {
            Ok(b) => ids.iter().map(|e| b.slot_of.get(e).map(|&s| s as i32).unwrap_or(-1)).collect(),
            Err(_) => vec![-1; ids.len()],
        }
    }

    /// Make every id of one wave resident (LRU fill on miss, protecting only this wave's ids) and
    /// return slot ids in the order of `ids`. Err only when the distinct ids exceed `n_slots`, which
    /// `split_waves` rules out. Counts one wave.
    pub fn ensure_resident(&mut self, layer: usize, ids: &[usize]) -> Result<Vec<i32>> {
        let n_slots = self.layer(layer)?.n_slots;
        let protect: HashSet<usize> = ids.iter().copied().collect();
        if protect.len() > n_slots {
            bail!("Inkling2SlotPool: wave of {} distinct experts exceeds {n_slots} slots", protect.len());
        }
        self.stats.waves += 1;
        for &e in ids {
            self.tick += 1;
            let tick = self.tick;
            if let Some(&s) = self.layer(layer)?.slot_of.get(&e) {
                self.layer_mut(layer)?.lru_tick[s] = tick;
                self.stats.hits += 1;
                continue;
            }
            self.stats.misses += 1;
            let slot = self
                .pick_slot(layer, &protect)?
                .ok_or_else(|| anyhow::anyhow!("Inkling2SlotPool: no victim slot for expert {e}"))?;
            if self.layer(layer)?.occupant[slot].is_some() {
                self.stats.evictions += 1;
            }
            self.fill(layer, e, slot)?;
        }
        let rc = self.backend.wait();
        if rc != 0 {
            bail!("Inkling2SlotPool: backend wait failed (rc={rc})");
        }
        Ok(self.remap(layer, ids))
    }

    /// Copy `slot_ids` (i32, one per routed pair) into the pool's device slot-id buffer and return
    /// its pointer for the by-id kernels.
    pub fn upload_slot_ids(&mut self, slot_ids: &[i32]) -> Result<*const i32> {
        if slot_ids.len() > self.slot_ids_cap {
            bail!("Inkling2SlotPool: {} slot ids exceed buffer of {}", slot_ids.len(), self.slot_ids_cap);
        }
        let rc = self.backend.copy_async(self.slot_ids, slot_ids.as_ptr() as *const u8, slot_ids.len() * 4);
        if rc != 0 {
            bail!("Inkling2SlotPool: slot id upload failed (rc={rc})");
        }
        let rc = self.backend.wait();
        if rc != 0 {
            bail!("Inkling2SlotPool: backend wait failed (rc={rc})");
        }
        Ok(self.slot_ids as *const i32)
    }

    /// Free slot first, else the least recently used slot whose occupant is not in `protect`.
    fn pick_slot(&self, layer: usize, protect: &HashSet<usize>) -> Result<Option<usize>> {
        let b = self.layer(layer)?;
        if let Some(s) = b.occupant.iter().position(|o| o.is_none()) {
            return Ok(Some(s));
        }
        Ok((0..b.n_slots)
            .filter(|&s| b.occupant[s].is_some_and(|o| !protect.contains(&o)))
            .min_by_key(|&s| b.lru_tick[s]))
    }

    /// Bookkeeping for expert `e` taking `slot`, then the plane copies and the scale writes.
    fn fill(&mut self, layer: usize, e: usize, slot: usize) -> Result<()> {
        let tick = self.tick;
        {
            let b = self.layer_mut(layer)?;
            if let Some(old) = b.occupant[slot].take() {
                b.slot_of.remove(&old);
            }
            b.occupant[slot] = Some(e);
            b.slot_of.insert(e, slot);
            b.lru_tick[slot] = tick;
        }
        let mut rc = 0;
        for p in 0..N_PLANES {
            let (base, mat, scale_dev) = {
                let pl = &self.layer(layer)?.planes[p];
                (pl.base, pl.mat, pl.scale_dev)
            };
            let src = self.host.mat_ptr(layer, p, e)?;
            rc = self.backend.copy_async(unsafe { base.add(slot * mat) }, src, mat);
            if rc == 0 && !scale_dev.is_null() {
                let v = self.host.scale(layer, p, e).unwrap_or(1.0);
                let b = self.layer_mut(layer)?;
                b.planes[p].scale_host[slot] = v;
                let src = &b.planes[p].scale_host[slot] as *const f32 as *const u8;
                rc = self.backend.copy_async(unsafe { scale_dev.add(slot * 4) }, src, 4);
            }
            if rc != 0 {
                break;
            }
        }
        if rc != 0 {
            // Leave the slot unoccupied so a failed copy is never read as resident.
            let b = self.layer_mut(layer)?;
            b.occupant[slot] = None;
            b.slot_of.remove(&e);
            bail!("Inkling2SlotPool: H2D copy failed (rc={rc})");
        }
        Ok(())
    }

    /// `EXPERT-POOL ...` line (cumulative counters).
    pub fn pool_line(&self, limit: Option<u64>) -> String {
        let n_layers = self.layers.iter().flatten().count();
        let slots = self.layers.iter().flatten().map(|l| l.n_slots).next().unwrap_or(0);
        let lim = limit.map(|l| l.to_string()).unwrap_or_else(|| "unknown".into());
        let s = self.stats;
        format!(
            "EXPERT-POOL layers={n_layers} slots={slots} resident_bytes={} limit_bytes={lim} hits={} misses={} waves={} multiwave={}",
            self.resident_bytes(), s.hits, s.misses, s.waves, s.multiwave
        )
    }

    /// Print `EXPERT-POOL` and `INKLING2-DEVICE` (after load and after each finished request).
    pub fn log_state(&self) {
        let limit = crate::model::expert_tiers::read_ttm_limit_bytes();
        let (tracked, peak) = laiath_kernels::vram_tracker::snapshot();
        for line in [self.pool_line(limit), device_line(tracked, peak, limit)] {
            tracing::info!("{line}");
            eprintln!("{line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    const RA3_LIMIT: u64 = 16_296_116_224;
    fn ra3_terms() -> AllocTerms {
        AllocTerms { dense: 1_900_000_000, kv: 2_399_141_888, conv: 3_833_856, scratch: 671_088_640, margin: 536_870_912 }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn guard_refuses_over_limit() {
        let t = ra3_terms();
        assert_eq!(t.fixed(), 5_510_935_296);
        let e = guard(&t, 10_785_180_929, Some(RA3_LIMIT)).unwrap_err();
        assert_eq!(e, format!("INKLING2-OFFLOAD-REFUSED need={} limit={RA3_LIMIT}", RA3_LIMIT + 1));
        let e = guard(&t, 1, None).unwrap_err();
        assert!(e.ends_with("limit=unknown"), "{e}");
        assert_eq!(solve_resident(&t, ResidentKnob::Auto, None).unwrap_err(), "INKLING2-OFFLOAD-REFUSED need=5510935296 limit=unknown");
        assert!(solve_resident(&t, ResidentKnob::Gib(11.0), Some(RA3_LIMIT)).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn uma_limit_caps_by_mem_available() {
        const RES: u64 = 4 << 30;
        let ttm = 30_064_771_072u64;
        let t = AllocTerms {
            dense: 2_512_159_776,
            kv: 1_610_612_736,
            conv: 3_833_856,
            scratch: 10_733_027_328,
            margin: 536_870_912,
        };
        // (a) mem term wins
        let l = uma_limit(Some(ttm), t.dense, Some(27_000_000_000), RES);
        assert_eq!(l, Some(25_217_192_480));
        assert_eq!(solve_resident(&t, ResidentKnob::Auto, l).unwrap(), 25_217_192_480 - t.fixed());
        // (b) TTM wins
        assert_eq!(uma_limit(Some(ttm), t.dense, Some(40_000_000_000), RES), Some(ttm));
        // (c) 12-09 plan unchanged
        assert_eq!(uma_limit(Some(16_296_116_224), t.dense, Some(40_000_000_000), RES), Some(16_296_116_224));
        // (d) mem unknown -> ttm
        assert_eq!(uma_limit(Some(ttm), t.dense, None, RES), Some(ttm));
        // (e) ttm unknown -> None
        assert_eq!(uma_limit(None, t.dense, Some(27_000_000_000), RES), None);
        // (f) mem below reserve -> dense, Auto refuses
        let l = uma_limit(Some(ttm), t.dense, Some(1 << 30), RES);
        assert_eq!(l, Some(t.dense));
        let err = solve_resident(&t, ResidentKnob::Auto, l).unwrap_err();
        assert!(err.contains("INKLING2-OFFLOAD-REFUSED") && err.ends_with(&format!("limit={}", t.dense)), "{err}");
        // (g) unknown fields
        assert_eq!(
            limit_line(None, None, RES, 7, None),
            "INKLING2-LIMIT ttm=unknown mem_available=unknown os_reserve=4294967296 dense=7 limit=unknown"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn uma_limit_adds_back_preallocated_kv_and_conv() {
        // Terms of the box1 V07b refusal (s2q runs/V07b-20261216T074440Z, server s1 at chunk 8192): the
        // KV backing and conv pool are allocated before the guard, so MemAvailable already lacks them.
        const RES: u64 = 4 << 30;
        let ttm = 30_064_771_072u64;
        let mem = 20_737_699_840u64;
        let t = AllocTerms {
            dense: 2_512_159_776,
            kv: 6_325_010_432,
            conv: 76_677_120,
            scratch: 10_733_027_328,
            margin: 536_870_912,
        };
        assert_eq!(t.allocated(), 8_913_847_328);
        let l = uma_limit(Some(ttm), t.allocated(), Some(mem), RES);
        assert_eq!(l, Some(25_356_579_872));
        assert_eq!(solve_resident(&t, ResidentKnob::Auto, l).unwrap(), 25_356_579_872 - t.fixed());
        // Positive control: adding back dense alone counts kv + conv twice and refuses the same load.
        let l_dense = uma_limit(Some(ttm), t.dense, Some(mem), RES);
        assert_eq!(l_dense, Some(18_954_892_320));
        assert!(solve_resident(&t, ResidentKnob::Auto, l_dense).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn guard_accepts_at_equality() {
        let t = ra3_terms();
        assert!(guard(&t, 10_785_180_928, Some(RA3_LIMIT)).is_ok());
        assert_eq!(solve_resident(&t, ResidentKnob::Auto, Some(RA3_LIMIT)).unwrap(), 10_785_180_928);
        let line = alloc_line(&t, 10_785_180_928, Some(RA3_LIMIT), 7);
        assert!(line.contains("total=16296116224 limit=16296116224 fits=1 host_anon=7"), "{line}");
        assert_eq!(ResidentKnob::parse(Some("auto")).unwrap(), ResidentKnob::Auto);
        assert_eq!(ResidentKnob::parse(Some("2")).unwrap(), ResidentKnob::Gib(2.0));
        assert!(ResidentKnob::parse(Some("-1")).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn planes_split_under_max_alloc() {
        // Plane allocation n*mat never exceeds max alloc: the cap clamps n_slots.
        let (mat, max_alloc) = (2_985_984u64, 4_294_967_296u64);
        let cap = plane_slot_cap(mat, max_alloc);
        assert!(cap as u64 * mat <= max_alloc && (cap as u64 + 1) * mat > max_alloc);
        assert_eq!(slots_for_budget(u64::MAX / 2, 1, 128, cap), cap.min(128));
        assert_eq!(slots_for_budget(1000, 100, 128, 5), 5);
        assert_eq!(slots_for_budget(1000, 100, 128, usize::MAX), 10);
        // The pool refuses a plane above max alloc.
        let host = Arc::new(TestHost::new());
        let r = Inkling2SlotPool::new(host, Box::new(FakeBackend::new(None)), 2, 4, 15, 0);
        assert!(r.is_err());
    }

    // ---- host-only fakes ----
    const NE: usize = 40;
    struct TestHost {
        // [layer][plane] -> NE * mat bytes
        mats: Vec<Vec<Vec<u8>>>,
    }
    impl TestHost {
        fn new() -> Self {
            // layer 0: NVFP4-like with scales (mat 4 and 2); layer 1: no scale (mat 4 and 2).
            let mk = |mat: usize, tag: u8| (0..NE).flat_map(|e| vec![tag.wrapping_add(e as u8); mat]).collect::<Vec<u8>>();
            Self { mats: vec![vec![mk(4, 10), mk(2, 100)], vec![mk(4, 50), mk(2, 150)]] }
        }
    }
    impl Inkling2HostSource for TestHost {
        fn n_experts(&self) -> usize { NE }
        fn layers(&self) -> Vec<usize> { vec![0, 1] }
        fn mat_bytes(&self, _l: usize, p: usize) -> usize { if p == 0 { 4 } else { 2 } }
        fn mat_ptr(&self, l: usize, p: usize, e: usize) -> Result<*const u8> {
            let m = self.mat_bytes(l, p);
            Ok(self.mats[l][p][e * m..(e + 1) * m].as_ptr())
        }
        fn scale(&self, l: usize, p: usize, e: usize) -> Option<f32> {
            if l == 0 { Some(e as f32 * 0.5 + p as f32) } else { None }
        }
    }

    #[derive(Default)]
    struct Sim {
        pending: Vec<usize>,
        violations: u32,
        copies: u32,
    }

    /// Host-memory backend; `sim` = Some models an in-order queue with `fence` retiring pending reads.
    struct FakeBackend {
        sim: Option<(Arc<Mutex<Sim>>, bool)>,
    }
    impl FakeBackend {
        fn new(sim: Option<(Arc<Mutex<Sim>>, bool)>) -> Self { Self { sim } }
    }
    impl Inkling2Backend for FakeBackend {
        fn alloc(&mut self, bytes: usize) -> Result<*mut u8> {
            let b = vec![0u8; bytes].into_boxed_slice();
            Ok(Box::into_raw(b) as *mut u8)
        }
        fn free(&mut self, ptr: *mut u8, bytes: usize) {
            unsafe { drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, bytes))) };
        }
        fn copy_async(&mut self, dst: *mut u8, src: *const u8, bytes: usize) -> i32 {
            if let Some((sim, fence)) = &self.sim {
                let mut s = sim.lock().unwrap();
                if *fence {
                    s.pending.clear(); // in-order queue: earlier kernels finish before this copy
                }
                let (d0, d1) = (dst as usize, dst as usize + bytes);
                if s.pending.iter().any(|&a| a >= d0 && a < d1) {
                    s.violations += 1;
                }
                s.copies += 1;
            }
            unsafe { std::ptr::copy_nonoverlapping(src, dst, bytes) };
            0
        }
        fn wait(&mut self) -> i32 { 0 }
    }

    fn read(p: *mut u8, n: usize) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(p, n).to_vec() }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn slot_fill_lru_and_scale() {
        let mut pool = Inkling2SlotPool::new(Arc::new(TestHost::new()), Box::new(FakeBackend::new(None)), 2, 3, u64::MAX, 8).unwrap();
        let s = pool.ensure_resident(0, &[5, 6, 7]).unwrap();
        assert_eq!(s, vec![0, 1, 2]);
        assert_eq!(pool.stats().misses, 3);
        // slot_scale[s] == scale[expert] for both planes; slot bytes == the expert's bytes.
        for (i, &e) in [5usize, 6, 7].iter().enumerate() {
            for p in 0..2 {
                let sc = unsafe { *pool.slot_scale(0, p).unwrap().add(i) };
                assert_eq!(sc, e as f32 * 0.5 + p as f32);
            }
            assert_eq!(read(unsafe { pool.plane_base(0, 0).unwrap().add(i * 4) }, 4), vec![10 + e as u8; 4]);
            assert_eq!(read(unsafe { pool.plane_base(0, 1).unwrap().add(i * 2) }, 2), vec![100 + e as u8; 2]);
        }
        assert!(pool.slot_scale(1, 0).unwrap().is_null());
        // Touch 5 and 7, then 9 must evict 6 (least recently used) and rewrite its scale.
        pool.ensure_resident(0, &[5, 7]).unwrap();
        assert_eq!(pool.stats().hits, 2);
        let s = pool.ensure_resident(0, &[9]).unwrap();
        assert_eq!(s, vec![1]);
        assert_eq!(pool.remap(0, &[6, 9]), vec![-1, 1]);
        assert_eq!(pool.stats().evictions, 1);
        assert_eq!(unsafe { *pool.slot_scale(0, 0).unwrap().add(1) }, 9.0 * 0.5);
        let ids = pool.upload_slot_ids(&[2, 0, 1]).unwrap();
        assert_eq!(read(ids as *mut u8, 12), [2i32, 0, 1].iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<u8>>());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wave_split_never_errs() {
        let r = split_waves(&(0..30).collect::<Vec<_>>(), 19);
        assert_eq!(r, vec![0..19, 19..30]);
        assert_eq!(split_waves(&(0..8).collect::<Vec<_>>(), 19), vec![0..8]);
        assert_eq!(split_waves(&[], 19), Vec::<Range<usize>>::new());
        // duplicates (same expert, several chunks) never straddle a wave boundary
        assert_eq!(split_waves(&[1, 1, 2, 2, 3], 2), vec![0..4, 4..5]);
        let ids: Vec<usize> = (0..30).collect();
        let mut pool = Inkling2SlotPool::new(Arc::new(TestHost::new()), Box::new(FakeBackend::new(None)), 2, 19, u64::MAX, 0).unwrap();
        let waves = split_waves(&ids, 19);
        for w in &waves {
            let slots = pool.ensure_resident(0, &ids[w.clone()]).unwrap();
            assert_eq!(slots.len(), w.len());
            assert!(slots.iter().all(|&s| s >= 0 && (s as usize) < 19));
            let b = pool.layer(0).unwrap();
            for (&e, &s) in ids[w.clone()].iter().zip(&slots) {
                assert_eq!(b.occupant[s as usize], Some(e));
            }
        }
        pool.note_moe_call(waves.len());
        let st = pool.stats();
        assert_eq!((st.waves, st.multiwave), (2, 1));
        // 8 ids at 19 slots: one wave, not multiwave.
        let w8 = split_waves(&(0..8).collect::<Vec<_>>(), 19);
        pool.note_moe_call(w8.len());
        assert_eq!(pool.stats().multiwave, 1);
        // Guard: 7 slots refused (need > limit text), 8 accepted.
        let e = guard_min_slots(7, 100).unwrap_err();
        assert_eq!(e, "INKLING2-OFFLOAD-REFUSED need=800 limit=700");
        assert!(guard_min_slots(8, 100).is_ok());
        let line = pool.pool_line(Some(RA3_LIMIT));
        assert!(line.starts_with("EXPERT-POOL layers=2 slots=19 resident_bytes="), "{line}");
        assert!(line.ends_with("waves=2 multiwave=1"), "{line}");
        assert_eq!(device_line(1, 2, None), "INKLING2-DEVICE tracked=1 peak=2 limit=unknown");
    }

    fn run_two_waves(fence: bool) -> (u32, u32) {
        let sim = Arc::new(Mutex::new(Sim::default()));
        let mut pool = Inkling2SlotPool::new(
            Arc::new(TestHost::new()), Box::new(FakeBackend::new(Some((sim.clone(), fence)))), 2, 19, u64::MAX, 0,
        )
        .unwrap();
        let ids: Vec<usize> = (0..30).collect();
        for w in split_waves(&ids, 19) {
            let slots = pool.ensure_resident(0, &ids[w]).unwrap();
            // Mock compute of this wave: a pending read on every slot it uses (not retired until a fence).
            let base = pool.plane_base(0, 0).unwrap() as usize;
            let mut s = sim.lock().unwrap();
            for sl in slots {
                s.pending.push(base + sl as usize * 4);
            }
        }
        let s = sim.lock().unwrap();
        (s.violations, s.copies)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn slot_fill_after_last_reader() {
        let (v, copies) = run_two_waves(true);
        assert_eq!(v, 0, "fenced backend wrote a slot with an unretired read");
        assert!(copies >= 30 * 2);
        // Positive control: the same flow without the in-order fence is detected.
        let (v, _) = run_two_waves(false);
        assert!(v > 0, "check failed to detect the unfenced backend");
    }
}
