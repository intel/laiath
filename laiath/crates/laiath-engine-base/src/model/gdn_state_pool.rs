// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! GdnStatePool — SGLang `MambaPool`-equivalent, per-layer GPU tensor sliced
//! by slot id. Used by the index-based RadixTree (task #5 C.3b/C.3c) to hold
//! GDN recurrent + conv1d state such that Session / radix-node ownership is
//! expressed as `Option<GdnSlotId>` rather than ownership of a `DeviceBuffer`.
//!
//! # Shape
//!
//! Per GDN layer `il`: one `DeviceBuffer<f32>` of shape `[num_slots,
//! state_elems_per_layer]`. Slot id `s` for layer `il` resolves to
//! `gdn_states[il].as_mut_ptr().add(s * state_elems_per_layer)`.
//!
//! Same layout for `gdn_conv_states`.
//!
//! No slot-0 sentinel: absence is represented at call sites by
//! `Option<GdnSlotId>` (see `laiath_cache::GdnSlotId` docs). The null pointer
//! + `has_initial_state=0` path in the Fix A `laiath_conv1d_depthwise_with_state`
//! kernel handles "no prior state" correctly (zero-pad left context).
//!
//! # Refcount
//!
//! `AtomicU32` per slot, same Acquire/Release CAS semantics as `BlockPool`
//! (task #3, C.3a). `alloc()` grabs a slot from the free list and sets
//! refcount to 1. `inc_ref()` increments. `dec_ref()` CAS-decrements and
//! returns the slot to the free list on transition to 0.
//!
//! Ownership discipline (set by task #5 design):
//!   - A live `GpuSessionCache` holding `Some(slot)` contributes +1.
//!   - Each radix `TreeNode` referencing `slot` contributes +1.
//!   - A slot whose refcount reaches 0 is immediately recyclable.
//!
//! # Zero-slot pool
//!
//! `GdnStatePool::new(gpu, weights, num_slots=0)` returns a valid pool with
//! zero backing allocation and an always-empty free list. `alloc()` always
//! returns `None`. This is the code path taken when prefix caching is
//! disabled (e.g. `LAIATH_GDN_SNAPSHOT_SLOTS=0`) or when the model has no
//! GDN layers — no special-casing at the caller level.
//!
//! # Concurrency
//!
//! `alloc()` and `dec_ref`'s free-list push are behind a `Mutex<Vec<u32>>`
//! (cheap, taken only at slot alloc/free boundaries). Refcount arithmetic
//! is lock-free atomic. GPU memcpys are ordered by the process-wide in-order
//! SYCL queue — no explicit fences needed between save-and-use.

#![cfg(feature = "sycl")]

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

use laiath_cache::{GdnSlotId, LayerType};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

use crate::model::weights::ModelWeights;

/// W5 — intent of a slot allocation, used to enforce the physical
/// `live`/`cache` partition (`scenario-simulation §1.2`).
///
/// The pool is a single free-list with a `reserved_live` floor:
/// - `Live` allocations (a working slot for an active session: `fork_from`
///   on a radix hit, or `write_host_into_slot` restore-for-immediate-use)
///   may consume ANY free slot, including the reserved floor.
/// - `Cache` allocations (a retained snapshot published to the radix tree
///   via `capture_from_buffers`) may only consume slots ABOVE the floor —
///   they refuse to dip into the last `reserved_live` slots.
///
/// This guarantees an active session's `Live` alloc never has to evict a
/// retained `Cache` snapshot (the live↔cache thrash, defect 5): cache can
/// never grow into the live reserve, so the reserve is always available.
/// It does NOT eliminate cache-working-set-exceeds-cache-capacity thrash —
/// that needs a bigger cache or accepts misses.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum AllocKind {
    /// Working slot for an active session — may use the live reserve.
    Live,
    /// Retained snapshot for the radix cache — may not touch the reserve.
    Cache,
}

/// Pool of GPU-resident GDN state slots.
pub struct GdnStatePool {
    /// Per-GDN-layer backing buffer of shape `[num_slots, state_elems_per_layer]`.
    /// `len() == num_gdn_layers` when `num_slots > 0`; empty otherwise.
    gdn_states: Vec<DeviceBuffer<f32>>,
    /// Per-GDN-layer backing buffer of shape `[num_slots, conv_elems_per_layer]`.
    gdn_conv_states: Vec<DeviceBuffer<f32>>,

    /// Single owning USM allocation backing ALL `gdn_states` entries (H1 fix:
    /// kernels capture raw USM pointers, so L0 marks "indirect access to all
    /// USM" and makes every live allocation resident at each submit — one
    /// arena instead of `num_gdn_layers` separate buffers keeps the per-submit
    /// resident COUNT under the driver cap). Each `gdn_states[il]` is a
    /// non-owning `borrow_bytes` alias into this buffer. `None` for the
    /// zero-alloc shell.
    _gdn_state_arena: Option<DeviceBuffer<f32>>,
    /// Companion arena for `gdn_conv_states` (see `_gdn_state_arena`).
    _gdn_conv_arena: Option<DeviceBuffer<f32>>,

    /// `[num_slots]` — refcount per slot. Empty when `num_slots == 0`.
    ref_counts: Vec<AtomicU32>,
    /// Stack of free slot ids. LIFO so allocations are cache-locality-friendly
    /// under rapid alloc/free churn.
    free_list: Mutex<Vec<u32>>,

    /// Per-layer state sizes (f32 elements).
    state_elems_per_layer: usize,
    conv_elems_per_layer: usize,
    /// Number of slots (== 0 iff pool is disabled).
    num_slots: u32,
    /// Number of GDN layers the pool is sized for.
    num_gdn_layers: usize,
    /// W5 — live/cache partition floor. `Cache` allocations refuse to drop
    /// `free_list.len()` below this many slots; `Live` allocations ignore it.
    /// 0 (the default) reproduces the pre-W5 flat-pool behavior exactly.
    reserved_live: u32,
    /// Configured `--max-concurrent` (>= 1); input of the default boundary cap
    /// (C-S1PCAP, plan.md 16.13). 1 until `with_max_concurrent` sets it.
    max_concurrent: u32,
    /// C-CLAMP: in-flight warm turns + last logged `k_warm` (pure type in
    /// ungated `session_cache.rs`).
    warm_counter: crate::model::session_cache::WarmCounter,
    /// qwen4exp PLE conv-state slab (C-PLE): one arena `[num_slots, ple_elems]` f32 beside the
    /// GDN arenas (H1 arena rule). `None` when `ple_elems == 0` (every other arch).
    _ple_arena: Option<DeviceBuffer<f32>>,
    /// f32 elements per slot of the PLE slab (0 = no slab).
    ple_elems: usize,
    /// Per-slot PLE token history (`ngram_size - 1` = 2 tokens, oldest first); host side,
    /// empty when `ple_elems == 0`.
    ple_history: Mutex<Vec<[u32; 2]>>,
    /// High-water mark of slots in use (`num_slots - min free-list length`), updated where a slot is taken.
    in_use_peak: AtomicU32,
}

/// `LAIATH_Q4M_STEP_TIMING=1` (read once): print `[gdn_pool] in_use_peak=` when the peak grows.
fn step_timing_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        laiath_diag::diag_env!("LAIATH_Q4M_STEP_TIMING").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    })
}

/// qwen4exp PLE conv channels / kernel (plan.md §6.2 C-PLE). Local copies: the pool must not
/// depend on `arch/qwen4exp_ple.rs`.
const QWEN4EXP_PLE_CONV_CHANNELS: usize = 10240;
const QWEN4EXP_PLE_CONV_KERNEL: usize = 4;
/// C-PLE: `ngram_size` = 3, so the conv state holds `(conv_kernel - 1) * ngram_size` = 9 columns.
const QWEN4EXP_PLE_NGRAM_SIZE: usize = 3;
/// f32 elements of one PLE conv-state slot: `[10240, 9]` = 92160.
pub(crate) const QWEN4EXP_PLE_STATE_ELEMS: usize =
    QWEN4EXP_PLE_CONV_CHANNELS * (QWEN4EXP_PLE_CONV_KERNEL - 1) * QWEN4EXP_PLE_NGRAM_SIZE;
/// C-PLE: history length = `ngram_size - 1` tokens.
pub(crate) const QWEN4EXP_PLE_HISTORY: usize = QWEN4EXP_PLE_NGRAM_SIZE - 1;

/// Live PLE state handed to `capture_with_ple_evict`: the device conv buffer plus the host history.
pub struct PleLive<'a> {
    pub conv: &'a DeviceBuffer<f32>,
    pub history: [u32; 2],
}

// SAFETY: `GdnStatePool` contains `Vec<DeviceBuffer<f32>>` whose
// inner `*mut u8` / `*mut T` fields are not auto-Send/Sync. The pool is
// owned via `Arc<GdnStatePool>` by EngineState and accessed from the
// inference worker thread + `fork_from` / `dec_ref` callers under the
// same SYCL-queue serialization guarantee documented for EngineState
// at `lib.rs:145`: the underlying `sycl::queue` is API-thread-safe
// (SYCL 2020 spec), `ref_counts` is atomic, and `free_list` is
// mutex-guarded. Manual Send+Sync is required to wire the pool into
// `Arc` ownership across threads for radix release hooks (S6).
unsafe impl Send for GdnStatePool {}
unsafe impl Sync for GdnStatePool {}

impl GdnStatePool {
    /// Build a pool sized for `weights`'s GDN layers with `num_slots` slots.
    /// When `num_slots == 0` the pool is a valid shell with zero GPU
    /// allocation — `alloc()` will always return `None`.
    pub fn new(
        gpu: &GpuDevice,
        weights: &ModelWeights,
        num_slots: u32,
    ) -> Result<Self, anyhow::Error> {
        let num_gdn_layers = weights
            .layer_types
            .iter()
            .filter(|lt| matches!(lt, LayerType::Gdn))
            .count();

        // Models without GDN layers (e.g. Gemma 4 — pure FA + SWA) don't
        // populate `config.gdn`; calling `weights.config.gdn()` would panic.
        // Return a zero-alloc shell early so the engine init path stays
        // generic across architectures.
        if num_gdn_layers == 0 || num_slots == 0 {
            return Self::with_geometry(gpu, num_gdn_layers, 0, 0, 0, 0);
        }

        // ADR-2 — pull GDN shape via ModelConfig helpers (`state_size()`,
        // `qkv_dim()`); no 32/128/8192/4 literals in new code (G-NEW-F).
        let gdn_cfg = weights.config.gdn();
        let state_elems_per_layer = gdn_cfg.state_size();
        let conv_pad = gdn_cfg.conv_kernel - 1;
        let conv_elems_per_layer = gdn_cfg.qkv_dim() * conv_pad;
        // qwen4exp carries the PLE conv-state slab in every slot; a failed slab alloc is an Err
        // (never a GDN-only pool).
        let ple_elems = if matches!(
            weights.config.arch_tag(),
            crate::model::config::ModelArch::Qwen4Exp
        ) {
            QWEN4EXP_PLE_STATE_ELEMS
        } else if matches!(
            weights.config.arch_tag(),
            crate::model::config::ModelArch::Qwen4Moe
        ) {
            weights
                .qwen4moe
                .as_ref()
                .map(|g| crate::model::arch::qwen4moe_ple::ple_state_elems(&g.ple_params))
                .unwrap_or(0)
        } else {
            0
        };
        Self::with_geometry(
            gpu,
            num_gdn_layers,
            state_elems_per_layer,
            conv_elems_per_layer,
            num_slots,
            ple_elems,
        )
    }

    /// Build a pool from explicit geometry (no weights). `ple_elems == 0` = no PLE slab.
    /// `num_gdn_layers == 0 || num_slots == 0` returns the zero-alloc shell.
    pub fn with_geometry(
        gpu: &GpuDevice,
        num_gdn_layers: usize,
        state_elems_per_layer: usize,
        conv_elems_per_layer: usize,
        num_slots: u32,
        ple_elems: usize,
    ) -> Result<Self, anyhow::Error> {
        if num_gdn_layers == 0 || num_slots == 0 {
            return Ok(Self {
                gdn_states: Vec::new(),
                gdn_conv_states: Vec::new(),
                _gdn_state_arena: None,
                _gdn_conv_arena: None,
                ref_counts: Vec::new(),
                free_list: Mutex::new(Vec::new()),
                state_elems_per_layer: 0,
                conv_elems_per_layer: 0,
                num_slots: 0,
                num_gdn_layers,
                reserved_live: 0,
                max_concurrent: 1,
                warm_counter: Default::default(),
                _ple_arena: None,
                ple_elems: 0,
                ple_history: Mutex::new(Vec::new()),
                in_use_peak: AtomicU32::new(0),
            });
        }

        // Non-zero path: ONE arena per state/conv, sliced into per-layer
        // non-owning aliases (H1 fix — few large allocs, not many small ones,
        // so the per-submit L0 resident-allocation count stays under the
        // driver cap; see `_gdn_state_arena`). Layout is unchanged:
        // `[num_gdn_layers, num_slots, elems_per_layer]`, so the existing
        // `gdn_state_ptr` layer-stride math is identical.
        let total_state_elems = (num_slots as usize) * state_elems_per_layer;
        let total_conv_elems = (num_slots as usize) * conv_elems_per_layer;

        // N3 (#369): `state_elems_per_layer == 0` (Inkling-2: conv-only pool) allocates NO state
        // arena and no per-layer state aliases (`gpu.alloc(0)` is `AllocFailed`); every state
        // accessor on such a pool is a null / zero-byte no-op.
        let state_arena = if state_elems_per_layer > 0 {
            Some(gpu.alloc::<f32>(num_gdn_layers * total_state_elems)?)
        } else {
            None
        };
        let conv_arena = gpu.alloc::<f32>(num_gdn_layers * total_conv_elems)?;
        let mut gdn_states = Vec::with_capacity(num_gdn_layers);
        let mut gdn_conv_states = Vec::with_capacity(num_gdn_layers);
        for il in 0..num_gdn_layers {
            if let Some(arena) = state_arena.as_ref() {
                gdn_states.push(DeviceBuffer::<f32>::borrow_bytes(
                    arena,
                    il * total_state_elems * std::mem::size_of::<f32>(),
                    total_state_elems,
                ));
            }
            gdn_conv_states.push(DeviceBuffer::<f32>::borrow_bytes(
                &conv_arena,
                il * total_conv_elems * std::mem::size_of::<f32>(),
                total_conv_elems,
            ));
        }

        // Free list: highest slot id first so the first `alloc()` call
        // returns slot 0 (aids debugging — slot 0 is the typical "first
        // session" slot).
        let free_list: Vec<u32> = (0..num_slots).rev().collect();
        let ref_counts: Vec<AtomicU32> =
            (0..num_slots).map(|_| AtomicU32::new(0)).collect();

        let ple_arena = if ple_elems > 0 {
            Some(gpu.alloc::<f32>((num_slots as usize) * ple_elems)?)
        } else {
            None
        };
        let ple_history = if ple_elems > 0 {
            vec![[0u32; 2]; num_slots as usize]
        } else {
            Vec::new()
        };

        let _f32_bytes: usize = (num_gdn_layers * (total_state_elems + total_conv_elems)
            + (num_slots as usize) * ple_elems) * 4;
        memtrace_alloc!(scope = "gdn_state_pool.init", bytes = _f32_bytes, device = "gpu");

        Ok(Self {
            gdn_states,
            gdn_conv_states,
            _gdn_state_arena: state_arena,
            _gdn_conv_arena: Some(conv_arena),
            ref_counts,
            free_list: Mutex::new(free_list),
            state_elems_per_layer,
            conv_elems_per_layer,
            num_slots,
            num_gdn_layers,
            reserved_live: 0,
            max_concurrent: 1,
            warm_counter: Default::default(),
            _ple_arena: ple_arena,
            ple_elems,
            ple_history: Mutex::new(ple_history),
            in_use_peak: AtomicU32::new(0),
        })
    }

    /// W5 — set the live/cache reserve floor (builder-style; call once at
    /// engine init after `new`). Clamped to `< num_slots` so the cache region
    /// is never empty (a 0-cache pool could never retain a snapshot). A value
    /// of 0 disables the partition (flat-pool behavior).
    pub fn with_reserved_live(mut self, reserved_live: u32) -> Self {
        use crate::model::gdn_reserve::{clamp_reserved_live, reserve_warning, ReserveWarn};
        let clamped = clamp_reserved_live(self.num_slots, reserved_live);
        // Operator signal (fix): when the requested live reserve is clamped
        // because it would otherwise leave too little cache, the cache region
        // collapses (down to 1 slot at the limit) and prefix reuse is
        // effectively defeated. This happens at high concurrency
        // (reserve = max_concurrent+4 ≥ num_slots). Warn rather than silently
        // degrade — the fix is to raise LAIATH_GDN_SNAPSHOT_SLOTS. The warning
        // CLASSIFICATION is the GPU-free `reserve_warning` (unit-tested in
        // `gdn_reserve`); here we only render the chosen variant.
        let cache_slots = self.num_slots.saturating_sub(clamped);
        match reserve_warning(self.num_slots, reserved_live, clamped) {
            ReserveWarn::Clamped => tracing::warn!(
                event = "gdn_reserve_clamped",
                requested = reserved_live,
                clamped,
                num_slots = self.num_slots,
                cache_slots,
                "GDN live reserve clamped to num_slots-1; cache region is \
                 small ({cache_slots} slot(s)) and prefix reuse may be \
                 starved — raise LAIATH_GDN_SNAPSHOT_SLOTS"
            ),
            ReserveWarn::CacheSmall => tracing::warn!(
                event = "gdn_cache_region_small",
                reserved_live = clamped,
                num_slots = self.num_slots,
                cache_slots,
                "GDN cache region is only {cache_slots} slot(s) after the \
                 live reserve — prefix reuse may thrash; consider raising \
                 LAIATH_GDN_SNAPSHOT_SLOTS"
            ),
            ReserveWarn::None => {}
        }
        self.reserved_live = clamped;
        self
    }

    /// W5 — the live/cache reserve floor (for diagnostics / tests).
    #[inline]
    pub fn reserved_live(&self) -> u32 { self.reserved_live }

    /// Configured `--max-concurrent` (C-S1PCAP): divisor of the default
    /// boundary cap. Stores `n.max(1)`.
    pub fn with_max_concurrent(mut self, n: u32) -> Self {
        self.max_concurrent = n.max(1);
        self
    }

    /// Configured `--max-concurrent` (>= 1) for the default boundary cap.
    #[inline]
    pub fn max_concurrent(&self) -> u32 { self.max_concurrent }

    /// C-CLAMP warm-turn counter owned by this pool.
    pub fn warm_counter(&self) -> &crate::model::session_cache::WarmCounter {
        &self.warm_counter
    }

    /// W5 — the usable cache region: slots a `Cache` alloc can actually
    /// consume (`num_slots - reserved_live`). This is the PHYSICAL ceiling on
    /// retained boundary snapshots per radix entry — `cache_alloc_allowed`
    /// refuses to drop the free count to or below `reserved_live`. The
    /// boundary-snapshot eviction ladder must size itself by THIS value, not by
    /// a fixed `BOUNDARY_CAP`: when the region is smaller than the cap (e.g.
    /// GDN=8, max_concurrent=1 → reserved_live=5 → region=3 < cap 4) the ladder
    /// would never reach its trigger count and freeze on the first few prefill
    /// chunks, capping long-shared-prefix reuse far below the prompt length.
    #[inline]
    pub fn cache_capacity(&self) -> u32 { self.num_slots.saturating_sub(self.reserved_live) }

    /// High-water mark of slots in use since construction.
    #[inline]
    pub fn in_use_peak(&self) -> u32 { self.in_use_peak.load(Ordering::Relaxed) }

    /// Number of slot capacity.
    #[inline]
    pub fn num_slots(&self) -> u32 { self.num_slots }

    /// Number of GDN layers this pool is sized for.
    #[inline]
    pub fn num_gdn_layers(&self) -> usize { self.num_gdn_layers }

    /// f32 elements per slot per layer for `gdn_state`.
    #[inline]
    pub fn state_elems_per_layer(&self) -> usize { self.state_elems_per_layer }

    /// f32 elements per slot per layer for `gdn_conv_state`.
    #[inline]
    pub fn conv_elems_per_layer(&self) -> usize { self.conv_elems_per_layer }

    /// S2 (C.3b): SGLang `MambaPool::fork_from` equivalent. Allocate a new
    /// slot and deep-copy every per-layer state tensor from `src` into it,
    /// so the returned handle owns a fully-independent snapshot.
    ///
    /// Used by the int4-pure radix insert path: at session finalize we
    /// need the radix entry to OWN its GDN state (so the session can
    /// drop freely and re-allocate). `fork_from` returns a fresh slot
    /// with refcount=1, pre-populated with `src`'s f32 state + conv
    /// state. Returns `None` iff the pool is exhausted.
    ///
    /// Failure semantics: partial d2d memcpys are not rolled back — a
    /// failed memcpy returns the new slot via `dec_ref` and propagates
    /// the error. Since Arc<GdnStatePool> is process-global and d2d
    /// on UMA is an in-order queue op, observing "torn" state in a
    /// subsequent reader requires concurrent writes to the new slot,
    /// which this path does not do (the radix entry is the only owner
    /// until S3 lookup hands it out).
    pub fn fork_from(&self, src: GdnSlotId) -> Result<GdnSlotId, anyhow::Error> {
        self.fork_from_with_evict(src, None)
    }

    /// FR-4 reactive variant — callers provide the `RadixTree` so pool
    /// exhaustion triggers LRU eviction before the error surfaces.
    /// Passing `None` reproduces the pre-FR-4 `Err(PoolExhausted)`
    /// semantics.
    pub fn fork_from_with_evict(
        &self,
        src: GdnSlotId,
        tree: Option<&laiath_cache::radix::RadixTree>,
    ) -> Result<GdnSlotId, anyhow::Error> {
        self.fork_from_with_evict_kind(src, AllocKind::Live, tree)
    }

    /// `fork_from_with_evict` with an explicit allocation kind: a retained radix snapshot of a
    /// live slot is `Cache` (must not consume the live reserve), a restore into a session is
    /// `Live` (#369 WP7: Inkling-2 conv capture / restore).
    pub fn fork_from_with_evict_kind(
        &self,
        src: GdnSlotId,
        kind: AllocKind,
        tree: Option<&laiath_cache::radix::RadixTree>,
    ) -> Result<GdnSlotId, anyhow::Error> {
        debug_assert!(
            (src.0 as usize) < self.ref_counts.len(),
            "GdnStatePool::fork_from: src slot {} out of range ({})",
            src.0, self.ref_counts.len()
        );
        debug_assert!(
            self.ref_counts[src.0 as usize].load(Ordering::Acquire) > 0,
            "GdnStatePool::fork_from: src slot {} refcount 0", src.0
        );
        let dst = self.alloc_with_evict_kind(kind, tree).ok_or_else(|| {
            anyhow::anyhow!("GdnStatePool::fork_from: pool exhausted (num_slots={})",
                self.num_slots)
        })?;
        // Per-layer d2d copy via laiath_gpu_memcpy_h2d (UMA: device and
        // host are the same address space, the raw memcpy works for both
        // directions on Arc B390 / PTL).
        let state_bytes =
            (self.state_elems_per_layer * std::mem::size_of::<f32>()) as i64;
        let conv_bytes =
            (self.conv_elems_per_layer * std::mem::size_of::<f32>()) as i64;
        let trace = laiath_diag::diag_env!("LAIATH_LAYER_TRACE").ok().as_deref() == Some("1");
        let tag = laiath_diag::diag_env!("LAIATH_LAYER_TRACE_TAG").unwrap_or_else(|_| "?".to_string());
        for il in 0..self.num_gdn_layers {
            let src_p = self.gdn_state_ptr(il, src);
            let dst_p = self.gdn_state_ptr(il, dst);
            if trace && il < 3 {
                let mut h = vec![0f32; 4];
                let _ = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                    h.as_mut_ptr() as *mut u8, src_p as *const u8, 16) };
                eprintln!("[trace/{tag}/fork/L{il}/state] src_slot={} dst_slot={} SRC first4={:.4},{:.4},{:.4},{:.4}",
                    src.0, dst.0, h[0], h[1], h[2], h[3]);
            }
            let rc = if state_bytes == 0 { 0 } else { unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d_async(
                    dst_p as *mut u8, src_p as *const u8, state_bytes,
                )
            } };
            if rc != 0 {
                let _ = self.dec_ref(dst);
                return Err(anyhow::anyhow!("fork_from: gdn_state d2d rc={} layer={}", rc, il));
            }
            if trace && il < 3 {
                let mut h = vec![0f32; 4];
                let _ = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                    h.as_mut_ptr() as *mut u8, dst_p as *const u8, 16) };
                eprintln!("[trace/{tag}/fork/L{il}/state] src_slot={} dst_slot={} DST first4={:.4},{:.4},{:.4},{:.4}",
                    src.0, dst.0, h[0], h[1], h[2], h[3]);
            }
            let src_p = self.gdn_conv_state_ptr(il, src);
            let dst_p = self.gdn_conv_state_ptr(il, dst);
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d_async(
                    dst_p as *mut u8, src_p as *const u8, conv_bytes,
                )
            };
            if rc != 0 {
                let _ = self.dec_ref(dst);
                return Err(anyhow::anyhow!("fork_from: conv_state d2d rc={} layer={}", rc, il));
            }
        }
        if self.ple_elems > 0 {
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d_async(
                    self.ple_state_ptr(dst) as *mut u8,
                    self.ple_state_ptr(src) as *const u8,
                    (self.ple_elems * std::mem::size_of::<f32>()) as i64,
                )
            };
            if rc != 0 {
                let _ = self.dec_ref(dst);
                return Err(anyhow::anyhow!("fork_from: ple_state d2d rc={}", rc));
            }
            let h = self.ple_history(src);
            self.set_ple_history(dst, h);
        }
        Ok(dst)
    }

    /// Phase 2.6-f — capture a snapshot from session-owned GDN state
    /// buffers. Allocates a fresh slot (refcount=1) and d2d-copies every
    /// layer's recurrent + conv state from the provided DeviceBuffers.
    ///
    /// Used by the engine driver at finalize time to publish the session's
    /// final GDN state into the snapshot pool, so the radix `PrefixEntry`
    /// can own a `(session.pos, slot)` pair that future radix-hit consumers
    /// can `fork_from`.
    ///
    /// `gdn_states` and `gdn_conv_states` are the per-layer buffers from
    /// `GpuSessionCache.gdn_states` / `.gdn_conv_states`. Their lengths
    /// MUST equal `self.num_gdn_layers` (panics otherwise in debug).
    pub fn capture_from_buffers(
        &self,
        gdn_states: &[DeviceBuffer<f32>],
        gdn_conv_states: &[DeviceBuffer<f32>],
    ) -> Result<GdnSlotId, anyhow::Error> {
        self.capture_from_buffers_with_evict(gdn_states, gdn_conv_states, None)
    }

    /// FR-4 reactive variant — see `fork_from_with_evict`.
    ///
    /// GDN-only capture: returns Err on a pool with a PLE slab (a qwen4exp snapshot must carry
    /// the PLE state, DA-14); use `capture_with_ple_evict` there.
    pub fn capture_from_buffers_with_evict(
        &self,
        gdn_states: &[DeviceBuffer<f32>],
        gdn_conv_states: &[DeviceBuffer<f32>],
        tree: Option<&laiath_cache::radix::RadixTree>,
    ) -> Result<GdnSlotId, anyhow::Error> {
        self.capture_with_ple_evict(gdn_states, gdn_conv_states, None, tree)
    }

    /// PLE-aware capture (DA-14): the GDN state/conv AND, on a slab pool, the PLE conv state and
    /// token history, both or neither. `ple` must be `Some` exactly when the pool has a slab.
    pub fn capture_with_ple_evict(
        &self,
        gdn_states: &[DeviceBuffer<f32>],
        gdn_conv_states: &[DeviceBuffer<f32>],
        ple: Option<PleLive<'_>>,
        tree: Option<&laiath_cache::radix::RadixTree>,
    ) -> Result<GdnSlotId, anyhow::Error> {
        match (&ple, self.ple_elems > 0) {
            (None, true) => anyhow::bail!(
                "capture: pool has a PLE slab but no live PLE state was given (GDN-only snapshot refused)"
            ),
            (Some(_), false) => anyhow::bail!("capture: live PLE state given but the pool has no PLE slab"),
            (Some(p), true) if p.conv.len() < self.ple_elems => anyhow::bail!(
                "capture: PLE conv buffer len {} < slab slot {}", p.conv.len(), self.ple_elems
            ),
            _ => {}
        }
        if gdn_states.len() != self.num_gdn_layers
            || gdn_conv_states.len() != self.num_gdn_layers
        {
            anyhow::bail!(
                "capture_from_buffers: layer-count mismatch ({}, {}) vs pool {}",
                gdn_states.len(), gdn_conv_states.len(), self.num_gdn_layers
            );
        }
        // W5 — a retained snapshot is a `Cache` allocation: it must not
        // consume the live reserve, so an active session's working/fork/
        // restore slot is always available.
        let dst = self.alloc_with_evict_kind(AllocKind::Cache, tree).ok_or_else(|| {
            anyhow::anyhow!("capture_from_buffers: pool exhausted (num_slots={})", self.num_slots)
        })?;
        let state_bytes = (self.state_elems_per_layer * std::mem::size_of::<f32>()) as i64;
        let conv_bytes = (self.conv_elems_per_layer * std::mem::size_of::<f32>()) as i64;
        let trace = laiath_diag::diag_env!("LAIATH_LAYER_TRACE").ok().as_deref() == Some("1");
        let tag = laiath_diag::diag_env!("LAIATH_LAYER_TRACE_TAG").unwrap_or_else(|_| "?".to_string());
        for il in 0..self.num_gdn_layers {
            // f32 recurrent state.
            let src_p = gdn_states[il].as_ptr();
            let dst_p = self.gdn_state_ptr(il, dst);
            if trace && il < 3 {
                let mut h = vec![0f32; 4];
                let _ = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                    h.as_mut_ptr() as *mut u8, src_p as *const u8, 16) };
                eprintln!("[trace/{tag}/capture/L{il}/state] slot={} SRC first4={:.4},{:.4},{:.4},{:.4}",
                    dst.0, h[0], h[1], h[2], h[3]);
            }
            let rc = if state_bytes == 0 { 0 } else { unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d_async(
                    dst_p as *mut u8, src_p as *const u8, state_bytes,
                )
            } };
            if rc != 0 {
                let _ = self.dec_ref(dst);
                return Err(anyhow::anyhow!(
                    "capture_from_buffers: state d2d rc={} layer={}", rc, il
                ));
            }
            if trace && il < 3 {
                let mut h = vec![0f32; 4];
                let _ = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                    h.as_mut_ptr() as *mut u8, dst_p as *const u8, 16) };
                eprintln!("[trace/{tag}/capture/L{il}/state] slot={} DST first4={:.4},{:.4},{:.4},{:.4}",
                    dst.0, h[0], h[1], h[2], h[3]);
            }
            // f32 conv state.
            let src_p = gdn_conv_states[il].as_ptr();
            let dst_p = self.gdn_conv_state_ptr(il, dst);
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d_async(
                    dst_p as *mut u8, src_p as *const u8, conv_bytes,
                )
            };
            if rc != 0 {
                let _ = self.dec_ref(dst);
                return Err(anyhow::anyhow!(
                    "capture_from_buffers: conv d2d rc={} layer={}", rc, il
                ));
            }
        }
        if let Some(p) = ple {
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d_async(
                    self.ple_state_ptr(dst) as *mut u8,
                    p.conv.as_ptr() as *const u8,
                    (self.ple_elems * std::mem::size_of::<f32>()) as i64,
                )
            };
            if rc != 0 {
                let _ = self.dec_ref(dst);
                return Err(anyhow::anyhow!("capture_from_buffers: ple_state d2d rc={}", rc));
            }
            self.set_ple_history(dst, p.history);
        }
        Ok(dst)
    }

    /// #494-diag — observability: number of currently-free slots and total
    /// slots. Returns `(free, total)`. Cheap snapshot under the free-list lock;
    /// used by the driver's prefill-failure dump to distinguish GDN-slot
    /// exhaustion from FA-block exhaustion at the failure moment.
    pub fn free_slots(&self) -> (usize, usize) {
        let free = self.free_list.lock().map(|fl| fl.len()).unwrap_or(0);
        (free, self.num_slots as usize)
    }

    /// GDN-pool observability (`LAIATH_GDN_TRACE=1`). Emits a one-line
    /// snapshot of pool occupancy to stderr — reliable under DLL-path mode
    /// where engine `tracing` events don't reach the API log. `phase` labels
    /// the call site (e.g. `alloc_exhausted`); `extra` carries call-specific
    /// context. Read-only; no behavior change. Cheap (one lock, one format)
    /// and no-op when the env is unset.
    ///
    /// Also appends the same snapshot as one JSON line to
    /// `LAIATH_DEBUG_DUMP_FILE` when that env var is set (soak-observability
    /// task, `.laiath/tasks/07-30-soak-stress-observability/prd.md` §5.4)
    /// — secondary coverage for engine-error paths that never surface as a
    /// completed HTTP turn, so the primary harness-driven per-turn dump pull
    /// (`GET /v1/admin/debug/dump`) has something to fall back on. Gated
    /// independently of `LAIATH_GDN_TRACE` (fires even when that trace is
    /// off, as long as `--debug-dump-file` is configured).
    pub fn trace_state(&self, phase: &str, extra: &str) {
        let (free, total) = self.free_slots();
        if laiath_diag::diag_env!("LAIATH_GDN_TRACE").ok().as_deref() == Some("1") {
            eprintln!(
                "[laiath/gdn] {phase} free={free}/{total} reserved_live={} cache_cap={} {extra}",
                self.reserved_live,
                self.cache_capacity(),
            );
        }
        Self::append_debug_dump_line(phase, free, total, self.reserved_live, self.cache_capacity(), extra);
    }

    /// Best-effort JSONL append to `LAIATH_DEBUG_DUMP_FILE` (see
    /// `trace_state` doc comment). No-op when the env var is unset. Never
    /// panics — a failure to open/write the file must not affect the
    /// engine-error path that called `trace_state`. Mirrors the JSONL-
    /// append-writer contract used by `laiath-api::request_log::
    /// RequestLogger::log` (one JSON object per line, best-effort flush),
    /// duplicated here rather than depending on `laiath-api` (this crate
    /// sits below it in the dependency graph).
    fn append_debug_dump_line(
        phase: &str,
        free: usize,
        total: usize,
        reserved_live: u32,
        cache_cap: u32,
        extra: &str,
    ) {
        let Ok(path) = laiath_diag::diag_env!("LAIATH_DEBUG_DUMP_FILE") else {
            return;
        };
        if path.is_empty() {
            return;
        }
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let line = serde_json::json!({
            "ts": ts,
            "type": "engine_error_dump",
            "phase": phase,
            "gdn_pool": {
                "free_slots": free,
                "total_slots": total,
                "reserved_live": reserved_live,
                "cache_capacity": cache_cap,
            },
            "extra": extra,
        });
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            let _ = writeln!(f, "{line}");
        }
    }

    /// Allocate a slot. Returns `None` iff the pool is exhausted or was
    /// constructed with `num_slots=0`. Initial refcount is 1.
    ///
    /// Equivalent to `alloc_kind(AllocKind::Live)`: the bare primitive may
    /// use the live reserve. Production retained-snapshot captures call
    /// `alloc_kind(AllocKind::Cache)` (via `*_with_evict`) instead.
    pub fn alloc(&self) -> Option<GdnSlotId> {
        self.alloc_kind(AllocKind::Live)
    }

    /// W5 — allocate a slot respecting the live/cache partition. `Cache`
    /// requests refuse to drop the free count below `reserved_live`; `Live`
    /// requests may consume any free slot. The reserve check is performed
    /// under the free-list lock so it is atomic with the pop (a concurrent
    /// `Live` alloc cannot slip a slot out between the check and the pop).
    pub fn alloc_kind(&self, kind: AllocKind) -> Option<GdnSlotId> {
        let id = {
            let mut fl = self.free_list.lock().ok()?;
            // Cache must not dip into the live reserve. The floor decision is
            // the GPU-free `cache_alloc_allowed` (unit-tested in `gdn_reserve`).
            if kind == AllocKind::Cache
                && !crate::model::gdn_reserve::cache_alloc_allowed(fl.len(), self.reserved_live)
            {
                return None;
            }
            let id = fl.pop()?;
            let in_use = self.num_slots - fl.len() as u32;
            if in_use > self.in_use_peak.load(Ordering::Relaxed) {
                self.in_use_peak.store(in_use, Ordering::Relaxed);
                if step_timing_enabled() {
                    eprintln!("[gdn_pool] in_use_peak={in_use} slots={}", self.num_slots);
                }
            }
            id
        };
        let prev = self.ref_counts[id as usize].fetch_add(1, Ordering::AcqRel);
        debug_assert_eq!(prev, 0, "GdnStatePool::alloc popped slot {} with refcount {}", id, prev);
        Some(GdnSlotId(id))
    }

    /// FR-4 reactive alloc wrapper (2026-05-13).
    ///
    /// Tries `self.alloc()`. On exhaustion, calls
    /// `tree.evict_one_lru(ResourceKind::GdnSlots)` in an outer loop
    /// until a slot is freed or the tree has no more evictable leaves.
    ///
    /// # Lock discipline
    ///
    /// This wrapper calls the hook-firing `evict_one_lru` (NOT the
    /// inline variant) because all GDN alloc call sites — `fork_from`
    /// at `forward.rs:from_radix_hit`, `capture_from_buffers` at
    /// `forward.rs:capture_snapshot_if_crossed` and `generate.rs`
    /// finalize — execute OUTSIDE the `Mutex<KVCacheCoordinator>`
    /// guard. The tree's `gdn_release_hook` (installed by lib.rs)
    /// returns our slots via `self.dec_ref`, and the tree's
    /// `block_release_hook` frees FA blocks through its own fresh
    /// `coord.lock()` acquisition — no re-entrancy conflict on this
    /// side. See researcher-alpha Q3 for the lock-layout trace.
    ///
    /// Returns `None` when the pool is structurally empty
    /// (`num_slots=0`) or when no evictable leaf holds any GDN slot.
    /// Callers treat `None` as "best-effort skip this snapshot" (see
    /// `capture_snapshot_if_crossed` error-swallow branch), so
    /// operations continue even under sustained pressure.
    pub fn alloc_with_evict(
        &self,
        tree: Option<&laiath_cache::radix::RadixTree>,
    ) -> Option<GdnSlotId> {
        // Default to `Live` — preserves pre-W5 behavior for any caller that
        // hasn't been classified. Cache captures call the `_kind` variant.
        self.alloc_with_evict_kind(AllocKind::Live, tree)
    }

    /// W5 — `alloc_with_evict` honoring the live/cache partition. A `Cache`
    /// request that is blocked only by the reserve floor (not true
    /// exhaustion) still drives `evict_one_lru(GdnSlots)`, since evicting a
    /// COLDER cache snapshot frees a slot above the floor for this warmer one.
    pub fn alloc_with_evict_kind(
        &self,
        kind: AllocKind,
        tree: Option<&laiath_cache::radix::RadixTree>,
    ) -> Option<GdnSlotId> {
        if let Some(id) = self.alloc_kind(kind) {
            return Some(id);
        }
        let Some(tree) = tree else {
            // No tree to evict against — this is a hard miss. Surface it so
            // "GDN pool exhausted" is visible instead of a silent best-effort skip.
            self.trace_state("alloc_exhausted_no_tree", &format!("kind={kind:?}"));
            return None;
        };
        // Issue #494 (Option A): hard iteration cap. Each successful
        // `evict_one_lru(GdnSlots)` makes monotonic progress — it either
        // removes a leaf or permanently empties one internal node's
        // `gdn_slot_ids` (Option B `strip_gdn_from_node`), so the candidate
        // set strictly shrinks and the loop is naturally bounded by the
        // number of GDN-bearing evictable nodes. The cap is a regression
        // backstop: if a future refcount-accounting bug ever broke that
        // monotonicity, this fails fast (returns None → caller treats the
        // snapshot as best-effort skipped) instead of the O(N^2) livelock
        // this issue is about. `num_slots` is a safe ceiling — there can be
        // at most that many distinct slots to reclaim, and the radix tree
        // node count is bounded by served traffic; 64x gives ample headroom
        // for trees far larger than the pool while still terminating.
        let max_iters = (self.num_slots as usize).saturating_mul(64).max(1024);
        let mut iters = 0usize;
        loop {
            let progress = tree.evict_one_lru(
                laiath_cache::radix::ResourceKind::GdnSlots,
            );
            // Regardless of progress signal, try alloc — the hook has
            // returned slots to our free list via `dec_ref`. Retry with the
            // SAME kind so a `Cache` request still honors the reserve floor.
            if let Some(id) = self.alloc_kind(kind) {
                return Some(id);
            }
            if !progress {
                // Eviction made no progress and alloc still fails: the pool is
                // full AND every GDN-bearing radix node is locked/pinned
                // (single-session multi-turn: the active turn locks its whole
                // matched ancestor chain). This is the true-exhaustion signal.
                self.trace_state(
                    "alloc_exhausted_evict_stalled",
                    &format!("kind={kind:?} evict_iters={iters}"),
                );
                return None;
            }
            iters += 1;
            if iters >= max_iters {
                tracing::error!(
                    event = "gdn_alloc_with_evict_iter_cap",
                    iters,
                    num_slots = self.num_slots,
                    "alloc_with_evict hit iteration cap without reclaiming a \
                     slot — suspected GDN refcount leak; failing fast to avoid \
                     livelock (issue #494)"
                );
                return None;
            }
        }
    }

    /// Increment refcount. Caller is responsible for passing a valid slot id
    /// (one previously obtained from `alloc`).
    /// `#[track_caller]` so the `prev > 0` assertion below names the OWNER
    /// call site (the radix inherit / reuse paths) instead of this function —
    /// issue #1468's original report lost that frame to a truncated backtrace.
    #[track_caller]
    pub fn inc_ref(&self, slot: GdnSlotId) {
        debug_assert!(
            (slot.0 as usize) < self.ref_counts.len(),
            "GdnStatePool::inc_ref: slot {} out of range ({})", slot.0, self.ref_counts.len()
        );
        let prev = self.ref_counts[slot.0 as usize].fetch_add(1, Ordering::Release);
        debug_assert!(
            prev > 0,
            "GdnStatePool::inc_ref on unallocated slot {} (caller={})",
            slot.0, std::panic::Location::caller()
        );
    }

    /// Decrement refcount. Returns `true` iff the slot transitioned to 0 and
    /// was returned to the free list.
    pub fn dec_ref(&self, slot: GdnSlotId) -> bool {
        debug_assert!(
            (slot.0 as usize) < self.ref_counts.len(),
            "GdnStatePool::dec_ref: slot {} out of range ({})", slot.0, self.ref_counts.len()
        );
        let rc = &self.ref_counts[slot.0 as usize];
        let mut cur = rc.load(Ordering::Acquire);
        loop {
            debug_assert!(cur > 0, "GdnStatePool::dec_ref on slot {} with refcount 0", slot.0);
            match rc.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    if cur == 1 {
                        if let Ok(mut fl) = self.free_list.lock() {
                            fl.push(slot.0);
                        }
                        return true;
                    }
                    return false;
                }
                Err(observed) => cur = observed,
            }
        }
    }

    /// Current refcount (for testing / diagnostics).
    pub fn ref_count(&self, slot: GdnSlotId) -> u32 {
        if (slot.0 as usize) >= self.ref_counts.len() {
            return 0;
        }
        self.ref_counts[slot.0 as usize].load(Ordering::Acquire)
    }

    /// NVMe offload (pool-redesign §6.2 / §7.2). Copy a slot's full 30-layer
    /// state+conv (62.8 MB f32) OUT to a host byte buffer, laid out
    /// contiguously as `[layer0 state | layer0 conv | layer1 state | ...]`.
    /// This is the spill producer: the L4 disk store wraps the returned bytes
    /// in an object header and writes them async. UMA: GPU and host share the
    /// address space, so `laiath_gpu_memcpy_d2h` is the right primitive.
    ///
    /// The byte order is the contract restore (`write_host_into_slot`) reads
    /// back — bit-exact because it's a pure f32 copy, no recompute (§7.2).
    pub fn copy_slot_to_host(&self, slot: GdnSlotId) -> Result<Vec<u8>, anyhow::Error> {
        let n = self.snapshot_bytes();
        let mut out: Vec<u8> = Vec::with_capacity(n);
        self.copy_slot_to_host_into(slot, &mut out.spare_capacity_mut()[..n])?;
        // SAFETY: `copy_slot_to_host_into` returned Ok, so it wrote all `n` bytes.
        unsafe { out.set_len(n) };
        Ok(out)
    }

    /// Same layout as `copy_slot_to_host`, written into a caller buffer (e.g. a
    /// pinned store buffer) so the spill needs no intermediate `Vec`.
    /// `dst.len()` must equal `snapshot_bytes()`. `dst` may be uninitialised;
    /// on `Ok` every byte of it has been written.
    pub fn copy_slot_to_host_into(
        &self,
        slot: GdnSlotId,
        dst: &mut [std::mem::MaybeUninit<u8>],
    ) -> Result<(), anyhow::Error> {
        // Write `src` into `dst[at..at + src.len()]` (bounds-checked by the slice index).
        fn put(dst: &mut [std::mem::MaybeUninit<u8>], at: usize, src: &[u8]) {
            for (d, s) in dst[at..at + src.len()].iter_mut().zip(src) {
                d.write(*s);
            }
        }
        debug_assert!(
            (slot.0 as usize) < self.ref_counts.len(),
            "copy_slot_to_host_into: slot {} out of range ({})",
            slot.0, self.ref_counts.len()
        );
        anyhow::ensure!(
            dst.len() == self.snapshot_bytes(),
            "copy_slot_to_host_into: dst len {} != snapshot_bytes {}",
            dst.len(), self.snapshot_bytes()
        );
        let out = dst;
        let state_bytes = self.state_elems_per_layer * std::mem::size_of::<f32>();
        let conv_bytes = self.conv_elems_per_layer * std::mem::size_of::<f32>();
        let per_layer = state_bytes + conv_bytes;
        let gdn_total = self.num_gdn_layers * per_layer;
        if self.ple_elems > 0 {
            // PLE slab (f32 LE) then the 2 history u32 (LE), after the per-layer blob.
            let ple_bytes = self.ple_elems * std::mem::size_of::<f32>();
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                    out[gdn_total..].as_mut_ptr() as *mut u8,
                    self.ple_state_ptr(slot) as *const u8,
                    ple_bytes as i64,
                )
            };
            if rc != 0 {
                anyhow::bail!("copy_slot_to_host: ple d2h rc={}", rc);
            }
            let h = self.ple_history(slot);
            put(out, gdn_total + ple_bytes, &h[0].to_le_bytes());
            put(out, gdn_total + ple_bytes + 4, &h[1].to_le_bytes());
        }
        for il in 0..self.num_gdn_layers {
            let base = il * per_layer;
            let src_state = self.gdn_state_ptr(il, slot);
            let rc = if state_bytes == 0 { 0 } else { unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                    out[base..].as_mut_ptr() as *mut u8,
                    src_state as *const u8,
                    state_bytes as i64,
                )
            } };
            if rc != 0 {
                anyhow::bail!("copy_slot_to_host: state d2h rc={} layer={}", rc, il);
            }
            let src_conv = self.gdn_conv_state_ptr(il, slot);
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                    out[base + state_bytes..].as_mut_ptr() as *mut u8,
                    src_conv as *const u8,
                    conv_bytes as i64,
                )
            };
            if rc != 0 {
                anyhow::bail!("copy_slot_to_host: conv d2h rc={} layer={}", rc, il);
            }
        }
        Ok(())
    }

    /// Byte length one full snapshot occupies (the exact size
    /// `copy_slot_to_host` returns / `write_host_into_slot` expects). Lets the
    /// caller validate a restored payload's length before the copy.
    pub fn snapshot_bytes(&self) -> usize {
        let state_bytes = self.state_elems_per_layer * std::mem::size_of::<f32>();
        let conv_bytes = self.conv_elems_per_layer * std::mem::size_of::<f32>();
        let ple = if self.ple_elems > 0 { self.ple_elems * std::mem::size_of::<f32>() + 8 } else { 0 };
        self.num_gdn_layers * (state_bytes + conv_bytes) + ple
    }

    /// NVMe offload restore (pool-redesign §7.2). Allocate a fresh slot and
    /// write a host byte buffer (as produced by `copy_slot_to_host`) back INTO
    /// it, layer by layer. Returns the new resident `GdnSlotId` (refcount 1).
    /// `host` MUST be exactly `snapshot_bytes()` long. Pure f32 d2h→h2d copy,
    /// so the restored slot is byte-identical to the spilled one (§7.2 — no
    /// replay, no bit-exact hazard).
    pub fn write_host_into_slot(
        &self,
        host: &[u8],
        tree: Option<&laiath_cache::radix::RadixTree>,
    ) -> Result<GdnSlotId, anyhow::Error> {
        let expect = self.snapshot_bytes();
        if host.len() != expect {
            anyhow::bail!(
                "write_host_into_slot: payload len {} != expected {}",
                host.len(), expect
            );
        }
        let dst = self.alloc_with_evict(tree).ok_or_else(|| {
            anyhow::anyhow!("write_host_into_slot: pool exhausted (num_slots={})", self.num_slots)
        })?;
        let state_bytes = self.state_elems_per_layer * std::mem::size_of::<f32>();
        let conv_bytes = self.conv_elems_per_layer * std::mem::size_of::<f32>();
        let per_layer = state_bytes + conv_bytes;
        for il in 0..self.num_gdn_layers {
            let base = il * per_layer;
            let dst_state = self.gdn_state_ptr(il, dst);
            let rc = if state_bytes == 0 { 0 } else { unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d_async(
                    dst_state as *mut u8,
                    host[base..].as_ptr(),
                    state_bytes as i64,
                )
            } };
            if rc != 0 {
                let _ = self.dec_ref(dst);
                anyhow::bail!("write_host_into_slot: state h2d rc={} layer={}", rc, il);
            }
            let dst_conv = self.gdn_conv_state_ptr(il, dst);
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d_async(
                    dst_conv as *mut u8,
                    host[base + state_bytes..].as_ptr(),
                    conv_bytes as i64,
                )
            };
            if rc != 0 {
                let _ = self.dec_ref(dst);
                anyhow::bail!("write_host_into_slot: conv h2d rc={} layer={}", rc, il);
            }
        }
        if self.ple_elems > 0 {
            let gdn_total = self.num_gdn_layers * per_layer;
            let ple_bytes = self.ple_elems * std::mem::size_of::<f32>();
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d_async(
                    self.ple_state_ptr(dst) as *mut u8,
                    host[gdn_total..].as_ptr(),
                    ple_bytes as i64,
                )
            };
            if rc != 0 {
                let _ = self.dec_ref(dst);
                anyhow::bail!("write_host_into_slot: ple h2d rc={}", rc);
            }
            let rd = |o: usize| {
                u32::from_le_bytes([host[o], host[o + 1], host[o + 2], host[o + 3]])
            };
            let o = gdn_total + ple_bytes;
            self.set_ple_history(dst, [rd(o), rd(o + 4)]);
        }
        Ok(dst)
    }

    /// Device pointer to the PLE conv-state slab slot, f32 (`ple_elems` floats). Only valid on a
    /// pool built with a PLE slab.
    #[inline]
    pub fn ple_state_ptr(&self, slot: GdnSlotId) -> *mut f32 {
        let base = self._ple_arena.as_ref().expect("pool has no PLE slab").as_mut_ptr();
        unsafe { base.add((slot.0 as usize) * self.ple_elems) }
    }

    /// PLE token history stored with `slot` (oldest first). `[0, 0]` on a pool without a slab.
    pub fn ple_history(&self, slot: GdnSlotId) -> [u32; 2] {
        self.ple_history
            .lock()
            .ok()
            .and_then(|h| h.get(slot.0 as usize).copied())
            .unwrap_or([0, 0])
    }

    fn set_ple_history(&self, slot: GdnSlotId, h: [u32; 2]) {
        if let Ok(mut v) = self.ple_history.lock() {
            if let Some(e) = v.get_mut(slot.0 as usize) {
                *e = h;
            }
        }
    }

    /// f32 elements per slot of the PLE slab (0 = this pool has none).
    #[inline]
    pub fn ple_elems(&self) -> usize { self.ple_elems }

    /// Device pointer to `gdn_states[il][slot, :]`, f32.
    #[inline]
    pub fn gdn_state_ptr(&self, il: usize, slot: GdnSlotId) -> *mut f32 {
        if self.state_elems_per_layer == 0 {
            return std::ptr::null_mut();
        }
        debug_assert!(il < self.gdn_states.len(), "layer {} out of range", il);
        let base = self.gdn_states[il].as_mut_ptr();
        let off = (slot.0 as usize) * self.state_elems_per_layer;
        unsafe { base.add(off) }
    }

    /// Device pointer to `gdn_conv_states[il][slot, :]`, f32.
    #[inline]
    pub fn gdn_conv_state_ptr(&self, il: usize, slot: GdnSlotId) -> *mut f32 {
        debug_assert!(il < self.gdn_conv_states.len(), "layer {} out of range", il);
        let base = self.gdn_conv_states[il].as_mut_ptr();
        let off = (slot.0 as usize) * self.conv_elems_per_layer;
        unsafe { base.add(off) }
    }

    /// Zero the conv state of `slot` in every layer (sequence start of a live slot; the conv
    /// state must start finite). Synchronous: the host zero vector is dropped on return.
    pub fn zero_conv_slot(&self, slot: GdnSlotId) -> Result<(), anyhow::Error> {
        let zeros = vec![0u8; self.conv_elems_per_layer * std::mem::size_of::<f32>()];
        if zeros.is_empty() {
            return Ok(());
        }
        for il in 0..self.num_gdn_layers {
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                    self.gdn_conv_state_ptr(il, slot) as *mut u8,
                    zeros.as_ptr(),
                    zeros.len() as i64,
                )
            };
            if rc != 0 {
                anyhow::bail!("zero_conv_slot: h2d rc={} layer={}", rc, il);
            }
        }
        Ok(())
    }
}

/// Read `LAIATH_GDN_SNAPSHOT_SLOTS` env (default 16). 0 disables the pool.
///
/// Default raised from 8 to 16 alongside the geometric-bucket snapshot
/// eviction policy (per-entry cap = 4 retained snapshots). At 8 slots a
/// single warmup entry that captures the 4 boundary snaps + its
/// finalize snap consumes 5/8 — leaving only 3 free for concurrent
/// `from_radix_hit` forks, which starves WL-07's B=4 hit-arm batch
/// (4 forks needed). 16 leaves >8 free slots after the warmup snaps,
/// covering B=4 forks + their replay captures without contention.
pub fn env_num_slots() -> u32 {
    std::env::var("LAIATH_GDN_SNAPSHOT_SLOTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16)
}

impl crate::model::session_cache::GdnSlotRefs for GdnStatePool {
    fn inc_ref(&self, s: GdnSlotId) {
        GdnStatePool::inc_ref(self, s)
    }
    fn dec_ref(&self, s: GdnSlotId) -> bool {
        GdnStatePool::dec_ref(self, s)
    }
    fn ref_count(&self, s: GdnSlotId) -> u32 {
        GdnStatePool::ref_count(self, s)
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    /// GPU-free pool: the same fields `new` fills for the zero-slot shell, but
    /// with a real free list / refcount table. `layers == 0` keeps every
    /// per-layer copy loop empty, so no device buffer is ever indexed.
    fn bare_pool(num_slots: u32, layers: usize, reserved_live: u32) -> GdnStatePool {
        GdnStatePool {
            gdn_states: Vec::new(),
            gdn_conv_states: Vec::new(),
            _gdn_state_arena: None,
            _gdn_conv_arena: None,
            _ple_arena: None,
            ple_elems: 0,
            ple_history: Mutex::new(Vec::new()),
            ref_counts: (0..num_slots).map(|_| AtomicU32::new(0)).collect(),
            free_list: Mutex::new((0..num_slots).rev().collect()),
            state_elems_per_layer: 0,
            conv_elems_per_layer: 0,
            num_slots,
            num_gdn_layers: layers,
            reserved_live,
            max_concurrent: 1,
            warm_counter: Default::default(),
            in_use_peak: AtomicU32::new(0),
        }
    }

    #[test]
    fn wp21c_getters_report_fixed_fields() {
        let p = bare_pool(4, 3, 2);
        assert_eq!(p.reserved_live(), 2);
        assert_eq!(p.num_gdn_layers(), 3);
        assert_eq!(p.num_slots(), 4);
        assert_eq!(p.cache_capacity(), 2);
    }

    #[test]
    fn wp21c_alloc_pops_lowest_slot_first_then_exhausts() {
        let p = bare_pool(2, 0, 0);
        let a = p.alloc().expect("slot 0");
        let b = p.alloc().expect("slot 1");
        assert_eq!((a.0, b.0), (0, 1), "free list is reversed so slot 0 pops first");
        assert_eq!(p.ref_count(a), 1);
        assert!(p.alloc().is_none(), "pool exhausted");
        assert_eq!(p.free_slots(), (0, 2));
    }

    #[test]
    fn wp21c_fork_from_allocates_new_slot_and_errors_when_exhausted() {
        let p = bare_pool(2, 0, 0);
        let src = p.alloc().unwrap();
        let dst = p.fork_from(src).ok().expect("one free slot left");
        assert_ne!(dst.0, src.0);
        assert_eq!(p.ref_count(dst), 1);
        let err = p.fork_from(src).err().expect("pool is full").to_string();
        assert!(err.contains("pool exhausted (num_slots=2)"), "{err}");
    }

    #[test]
    fn wp21c_capture_from_buffers_alloc_exhaust_and_layer_mismatch() {
        let p = bare_pool(2, 0, 0);
        let a = p.capture_from_buffers(&[], &[]).ok().expect("first capture");
        let b = p.capture_from_buffers(&[], &[]).ok().expect("second capture");
        assert_ne!(a.0, b.0);
        assert_eq!((p.ref_count(a), p.ref_count(b)), (1, 1));
        let err = p.capture_from_buffers(&[], &[]).err().expect("exhausted").to_string();
        assert!(err.contains("pool exhausted (num_slots=2)"), "{err}");

        // Pool sized for 1 GDN layer, caller passes 0 buffers.
        let q = bare_pool(2, 1, 0);
        let err = q.capture_from_buffers(&[], &[]).err().expect("mismatch").to_string();
        assert!(err.contains("layer-count mismatch (0, 0) vs pool 1"), "{err}");
    }

    #[test]
    fn wp21c_write_host_into_slot_len_check_and_exhaust() {
        let p = bare_pool(1, 0, 0);
        assert_eq!(p.snapshot_bytes(), 0);
        let err = p.write_host_into_slot(&[1u8], None).err().expect("len mismatch").to_string();
        assert!(err.contains("payload len 1 != expected 0"), "{err}");
        let slot = p.write_host_into_slot(&[], None).ok().expect("one free slot");
        assert_eq!(p.ref_count(slot), 1);
        let err = p.write_host_into_slot(&[], None).err().expect("exhausted").to_string();
        assert!(err.contains("pool exhausted (num_slots=1)"), "{err}");
    }

    #[test]
    fn wp21c_env_num_slots_parses_default_and_garbage() {
        const NAME: &str = "LAIATH_GDN_SNAPSHOT_SLOTS";
        let prev = std::env::var(NAME).ok();
        unsafe { std::env::remove_var(NAME) };
        assert_eq!(env_num_slots(), 16);
        unsafe { std::env::set_var(NAME, "7") };
        assert_eq!(env_num_slots(), 7);
        unsafe { std::env::set_var(NAME, "0") };
        assert_eq!(env_num_slots(), 0);
        unsafe { std::env::set_var(NAME, "bogus") };
        assert_eq!(env_num_slots(), 16, "unparsable value falls back to the default");
        match prev {
            Some(v) => unsafe { std::env::set_var(NAME, v) },
            None => unsafe { std::env::remove_var(NAME) },
        }
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;
    use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree, ResourceKind};
    use std::sync::Arc;

    /// Counts events of one level while it is the thread-local default subscriber.
    struct Wp28f2Counter(Arc<std::sync::atomic::AtomicUsize>, tracing::Level);

    impl tracing::Subscriber for Wp28f2Counter {
        fn enabled(&self, _m: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _a: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _s: &tracing::span::Id, _v: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _s: &tracing::span::Id, _f: &tracing::span::Id) {}
        fn event(&self, e: &tracing::Event<'_>) {
            if *e.metadata().level() == self.1 {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        fn enter(&self, _s: &tracing::span::Id) {}
        fn exit(&self, _s: &tracing::span::Id) {}
    }

    /// GPU-free pool (same shape as the `cov_tests` one): `layers == 0` keeps every
    /// per-layer copy loop empty, so no device buffer is ever indexed.
    fn bare_pool(num_slots: u32, layers: usize, reserved_live: u32) -> GdnStatePool {
        GdnStatePool {
            gdn_states: Vec::new(),
            gdn_conv_states: Vec::new(),
            _gdn_state_arena: None,
            _gdn_conv_arena: None,
            _ple_arena: None,
            ple_elems: 0,
            ple_history: Mutex::new(Vec::new()),
            ref_counts: (0..num_slots).map(|_| AtomicU32::new(0)).collect(),
            free_list: Mutex::new((0..num_slots).rev().collect()),
            state_elems_per_layer: 0,
            conv_elems_per_layer: 0,
            num_slots,
            num_gdn_layers: layers,
            reserved_live,
            max_concurrent: 1,
            warm_counter: Default::default(),
            in_use_peak: AtomicU32::new(0),
        }
    }

    const STATE: usize = 4;
    const CONV: usize = 2;

    /// Real device-backed pool: arenas filled with `100 + idx` (state) and `1000 + idx`
    /// (conv) in the `[layer][slot][elem]` layout `gdn_state_ptr` strides over.
    fn gpu_pool(gpu: &GpuDevice, layers: usize, num_slots: u32, reserved_live: u32) -> GdnStatePool {
        let total_state = num_slots as usize * STATE;
        let total_conv = num_slots as usize * CONV;
        let state_arena = gpu.alloc::<f32>(layers * total_state).unwrap();
        let conv_arena = gpu.alloc::<f32>(layers * total_conv).unwrap();
        let s_host: Vec<f32> = (0..layers * total_state).map(|i| 100.0 + i as f32).collect();
        let c_host: Vec<f32> = (0..layers * total_conv).map(|i| 1000.0 + i as f32).collect();
        state_arena.copy_from_host(&s_host).unwrap();
        conv_arena.copy_from_host(&c_host).unwrap();
        let mut gdn_states = Vec::new();
        let mut gdn_conv_states = Vec::new();
        for il in 0..layers {
            gdn_states.push(DeviceBuffer::<f32>::borrow_bytes(
                &state_arena, il * total_state * 4, total_state));
            gdn_conv_states.push(DeviceBuffer::<f32>::borrow_bytes(
                &conv_arena, il * total_conv * 4, total_conv));
        }
        GdnStatePool {
            gdn_states,
            gdn_conv_states,
            _gdn_state_arena: Some(state_arena),
            _gdn_conv_arena: Some(conv_arena),
            _ple_arena: None,
            ple_elems: 0,
            ple_history: Mutex::new(Vec::new()),
            ref_counts: (0..num_slots).map(|_| AtomicU32::new(0)).collect(),
            free_list: Mutex::new((0..num_slots).rev().collect()),
            state_elems_per_layer: STATE,
            conv_elems_per_layer: CONV,
            num_slots,
            num_gdn_layers: layers,
            reserved_live,
            max_concurrent: 1,
            warm_counter: Default::default(),
            in_use_peak: AtomicU32::new(0),
        }
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_ne_bytes()).collect()
    }

    /// Bytes `copy_slot_to_host(slot)` must return for a pool built by `gpu_pool`.
    fn fresh_slot_bytes(layers: usize, num_slots: u32, slot: usize) -> Vec<u8> {
        let total_state = num_slots as usize * STATE;
        let total_conv = num_slots as usize * CONV;
        let mut out = Vec::new();
        for il in 0..layers {
            let s: Vec<f32> = (0..STATE)
                .map(|i| 100.0 + (il * total_state + slot * STATE + i) as f32).collect();
            let c: Vec<f32> = (0..CONV)
                .map(|i| 1000.0 + (il * total_conv + slot * CONV + i) as f32).collect();
            out.extend(f32_bytes(&s));
            out.extend(f32_bytes(&c));
        }
        out
    }

    fn gdn_entry(token_len: usize, slots: &[u32]) -> PrefixEntry {
        PrefixEntry {
            token_len,
            meta: PrefixMeta { gdn_bytes: slots.len() * 90, ..Default::default() },
            block_refs: Vec::new(),
            gdn_slot_ids: slots.iter().map(|s| (256usize, GdnSlotId(*s))).collect(),
            page_size: 64,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        }
    }

    /// Tree whose GDN release hook returns the evicted entry's slots to `pool` (as lib.rs does).
    fn tree_releasing_into(pool: &Arc<GdnStatePool>) -> RadixTree {
        let tree = RadixTree::new();
        let p = Arc::clone(pool);
        tree.set_gdn_release_hook(Some(Box::new(move |slots: &[GdnSlotId]| {
            for s in slots {
                p.dec_ref(*s);
            }
        })));
        tree
    }

    /// Set (or remove) an env var and return its previous value (restore with the same fn).
    fn swap_diag_env_var(name: &str, val: Option<&str>) -> Option<String> {
        let prev = laiath_diag::diag_env_var(name).ok();
        // SAFETY: tests run with --test-threads=1; the caller restores the value in the same test.
        unsafe {
            match val {
                Some(v) => std::env::set_var(name, v),
                None => std::env::remove_var(name),
            }
        }
        prev
    }

    /// `with_reserved_live`: a request >= num_slots is clamped to num_slots-1 (Clamped warn);
    /// an honored reserve leaving <= 2 cache slots warns CacheSmall; a healthy region and a
    /// zero-slot pool warn nothing.
    #[test]
    fn wp28f2_with_reserved_live_warns_by_arm() {
        let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sub = Wp28f2Counter(hits.clone(), tracing::Level::WARN);
        let (clamped, small, healthy, zero) = tracing::subscriber::with_default(sub, || {
            let a = bare_pool(8, 0, 0).with_reserved_live(100);
            let n1 = hits.load(Ordering::SeqCst);
            let b = bare_pool(8, 0, 0).with_reserved_live(6);
            let n2 = hits.load(Ordering::SeqCst);
            let c = bare_pool(8, 0, 0).with_reserved_live(2);
            let n3 = hits.load(Ordering::SeqCst);
            let d = bare_pool(0, 0, 0).with_reserved_live(5);
            let n4 = hits.load(Ordering::SeqCst);
            (
                (a.reserved_live(), a.cache_capacity(), n1),
                (b.reserved_live(), b.cache_capacity(), n2),
                (c.reserved_live(), c.cache_capacity(), n3),
                (d.reserved_live(), d.cache_capacity(), n4),
            )
        });
        assert_eq!(clamped, (7, 1, 1), "clamped to 7, one Clamped WARN");
        assert_eq!(small, (6, 2, 2), "6 honored, cache region 2 -> one CacheSmall WARN");
        assert_eq!(healthy, (2, 6, 2), "healthy region adds no WARN");
        assert_eq!(zero, (0, 0, 2), "zero-slot pool clamps to 0 and adds no WARN");
    }

    /// `trace_state` + `append_debug_dump_line`: the dump line carries the pool counters;
    /// an unset or empty `LAIATH_DEBUG_DUMP_FILE` writes nothing and an unopenable path is swallowed.
    #[test]
    fn wp28f2_trace_state_dump_file_branches() {
        let path = std::env::temp_dir().join(format!("wp28f2_dump_{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let p = bare_pool(3, 0, 1);
        let _held = p.alloc().expect("slot 0");
        let prev_trace = swap_diag_env_var("LAIATH_GDN_TRACE", Some("1"));
        let prev_dump = swap_diag_env_var("LAIATH_DEBUG_DUMP_FILE", Some(path.to_str().unwrap()));
        p.trace_state("wp28f2_phase", "k=v");
        swap_diag_env_var("LAIATH_DEBUG_DUMP_FILE", Some(""));
        p.trace_state("wp28f2_empty", "");
        swap_diag_env_var("LAIATH_DEBUG_DUMP_FILE", None);
        p.trace_state("wp28f2_unset", "");
        swap_diag_env_var("LAIATH_DEBUG_DUMP_FILE", Some(std::env::temp_dir().to_str().unwrap()));
        p.trace_state("wp28f2_dir", "");
        swap_diag_env_var("LAIATH_GDN_TRACE", None);
        p.trace_state("wp28f2_notrace", "");
        swap_diag_env_var("LAIATH_GDN_TRACE", prev_trace.as_deref());
        swap_diag_env_var("LAIATH_DEBUG_DUMP_FILE", prev_dump.as_deref());

        let text = std::fs::read_to_string(&path).expect("dump file written by the first call");
        let _ = std::fs::remove_file(&path);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 1, "only the call with a real path writes: {text}");
        let v: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(v["type"], "engine_error_dump");
        assert_eq!(v["phase"], "wp28f2_phase");
        assert_eq!(v["extra"], "k=v");
        assert_eq!(v["gdn_pool"]["free_slots"], 2);
        assert_eq!(v["gdn_pool"]["total_slots"], 3);
        assert_eq!(v["gdn_pool"]["reserved_live"], 1);
        assert_eq!(v["gdn_pool"]["cache_capacity"], 2);
    }

    /// refcount arithmetic: inc_ref/dec_ref keep the slot out of the free list until the last
    /// holder drops it; an out-of-range slot reads refcount 0.
    #[test]
    fn wp28f2_ref_counting_returns_slot_on_last_dec() {
        let p = bare_pool(2, 0, 0);
        let s = p.alloc().unwrap();
        p.inc_ref(s);
        assert_eq!(p.ref_count(s), 2);
        assert!(!p.dec_ref(s), "shared slot stays allocated");
        assert_eq!(p.free_slots(), (1, 2));
        assert!(p.dec_ref(s), "last holder frees the slot");
        assert_eq!(p.free_slots(), (2, 2));
        assert_eq!(p.ref_count(GdnSlotId(99)), 0);
    }

    /// `alloc_with_evict_kind` with a tree: an empty tree stalls (None); an eviction whose release
    /// hook frees the slot lets the retry succeed (Live), including a Cache request blocked only
    /// by the reserve floor.
    #[test]
    fn wp28f2_alloc_with_evict_kind_stall_and_reclaim() {
        let empty = RadixTree::new();
        let p = bare_pool(1, 0, 0);
        let _a = p.alloc().unwrap();
        assert!(p.alloc_with_evict_kind(AllocKind::Live, Some(&empty)).is_none(),
            "no evictable leaf: eviction makes no progress");

        let pool = Arc::new(bare_pool(2, 0, 0));
        let a = pool.alloc().unwrap();
        let _b = pool.alloc().unwrap();
        let tree = tree_releasing_into(&pool);
        tree.insert(&[1, 2, 3], gdn_entry(3, &[a.0]));
        let got = pool.alloc_with_evict_kind(AllocKind::Live, Some(&tree)).expect("evicted slot reused");
        assert_eq!(got.0, a.0);
        assert_eq!(pool.ref_count(got), 1);

        let cpool = Arc::new(bare_pool(3, 0, 2));
        let x = cpool.alloc_kind(AllocKind::Cache).expect("free 3 > floor 2");
        assert!(cpool.alloc_kind(AllocKind::Cache).is_none(), "free 2 is not above floor 2");
        let ctree = tree_releasing_into(&cpool);
        ctree.insert(&[9, 8, 7], gdn_entry(3, &[x.0]));
        let y = cpool.alloc_with_evict_kind(AllocKind::Cache, Some(&ctree)).expect("cold snapshot evicted");
        assert_eq!(y.0, x.0);
        assert_eq!(cpool.free_slots(), (2, 3));
    }

    /// Iteration cap: evictions keep making progress (each leaf is removed) but the release hook
    /// never frees a slot, so after max_iters = max(num_slots*64, 1024) the loop fails fast with None
    /// and one ERROR event, leaving the remaining leaves in the tree.
    #[test]
    fn wp28f2_alloc_with_evict_kind_iteration_cap_fails_fast() {
        let p = bare_pool(1, 0, 0);
        let _a = p.alloc().unwrap();
        let tree = RadixTree::new();
        for i in 0..1100u32 {
            tree.insert(&[i + 1, 7], gdn_entry(2, &[0]));
        }
        let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sub = Wp28f2Counter(hits.clone(), tracing::Level::ERROR);
        let got = tracing::subscriber::with_default(sub, || p.alloc_with_evict_kind(AllocKind::Live, Some(&tree)));
        assert!(got.is_none());
        assert_eq!(hits.load(Ordering::SeqCst), 1, "one iter-cap ERROR event");
        assert!(tree.evict_one_lru(ResourceKind::GdnSlots), "capped loop left leaves behind");
    }

    /// `fork_from_with_evict` on a real device pool: the new slot is a byte-exact copy of the source
    /// (with and without the layer trace env), and an exhausted pool reclaims a tree-held slot first.
    #[test]
    fn wp28f2_fork_from_with_evict_copies_state_and_reclaims() {
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        let pool = Arc::new(gpu_pool(&gpu, 2, 2, 0));
        let src = pool.alloc().unwrap();
        let want = fresh_slot_bytes(2, 2, src.0 as usize);
        assert_eq!(pool.copy_slot_to_host(src).unwrap(), want);

        let prev_t = swap_diag_env_var("LAIATH_LAYER_TRACE", Some("1"));
        let prev_g = swap_diag_env_var("LAIATH_LAYER_TRACE_TAG", Some("wp28f2"));
        let traced = pool.fork_from(src).expect("one free slot");
        swap_diag_env_var("LAIATH_LAYER_TRACE", prev_t.as_deref());
        swap_diag_env_var("LAIATH_LAYER_TRACE_TAG", prev_g.as_deref());
        assert_ne!(traced.0, src.0);
        assert_eq!(pool.copy_slot_to_host(traced).unwrap(), want, "trace branch copies the same bytes");

        // Pool is now full: slot `traced` is held only by a radix entry; fork must evict it.
        let tree = tree_releasing_into(&pool);
        tree.insert(&[4, 5, 6], gdn_entry(3, &[traced.0]));
        let forked = pool.fork_from_with_evict(src, Some(&tree)).expect("evicts the held slot");
        assert_eq!(forked.0, traced.0);
        assert_eq!(pool.ref_count(forked), 1);
        assert_eq!(pool.copy_slot_to_host(forked).unwrap(), want);
    }

    /// `capture_from_buffers_with_evict` on a real device pool: the per-layer session buffers land in
    /// `[l0 state | l0 conv | l1 state | l1 conv]` order (with and without the layer trace env), and a
    /// Cache capture blocked by the reserve floor evicts the tree-held snapshot first.
    #[test]
    fn wp28f2_capture_from_buffers_with_evict_layout_and_reclaim() {
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        let pool = Arc::new(gpu_pool(&gpu, 2, 2, 1));
        let mut states = Vec::new();
        let mut convs = Vec::new();
        let mut want = Vec::new();
        for il in 0..2usize {
            let s: Vec<f32> = (0..STATE).map(|i| 5000.0 + (il * 10 + i) as f32).collect();
            let c: Vec<f32> = (0..CONV).map(|i| 7000.0 + (il * 10 + i) as f32).collect();
            let sb = gpu.alloc::<f32>(STATE).unwrap();
            let cb = gpu.alloc::<f32>(CONV).unwrap();
            sb.copy_from_host(&s).unwrap();
            cb.copy_from_host(&c).unwrap();
            want.extend(f32_bytes(&s));
            want.extend(f32_bytes(&c));
            states.push(sb);
            convs.push(cb);
        }
        let prev_t = swap_diag_env_var("LAIATH_LAYER_TRACE", Some("1"));
        let prev_g = swap_diag_env_var("LAIATH_LAYER_TRACE_TAG", Some("wp28f2"));
        let first = pool.capture_from_buffers(&states, &convs).expect("free 2 > floor 1");
        swap_diag_env_var("LAIATH_LAYER_TRACE", prev_t.as_deref());
        swap_diag_env_var("LAIATH_LAYER_TRACE_TAG", prev_g.as_deref());
        assert_eq!(pool.copy_slot_to_host(first).unwrap(), want);

        // free is now 1 == floor: a Cache capture is blocked until the tree evicts `first`.
        assert!(pool.alloc_kind(AllocKind::Cache).is_none());
        let tree = tree_releasing_into(&pool);
        tree.insert(&[1, 1, 2], gdn_entry(3, &[first.0]));
        let second = pool.capture_from_buffers_with_evict(&states, &convs, Some(&tree)).expect("evicts first");
        assert_eq!(second.0, first.0);
        assert_eq!(pool.copy_slot_to_host(second).unwrap(), want);
    }

    /// `copy_slot_to_host` / `write_host_into_slot` round trip on a real device pool: a restored payload
    /// is byte-identical, also when the only slot must first be reclaimed from a tree entry.
    #[test]
    fn wp28f2_write_host_into_slot_roundtrip_with_evict() {
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        let pool = Arc::new(gpu_pool(&gpu, 2, 1, 0));
        assert_eq!(pool.snapshot_bytes(), 2 * (STATE + CONV) * 4);
        let held = pool.alloc().unwrap();
        let payload: Vec<u8> = (0..pool.snapshot_bytes() as u32).map(|i| (i * 7 + 3) as u8).collect();

        let tree = tree_releasing_into(&pool);
        tree.insert(&[3, 3, 3], gdn_entry(3, &[held.0]));
        let slot = pool.write_host_into_slot(&payload, Some(&tree)).expect("evicts the held slot");
        assert_eq!(slot.0, held.0);
        assert_eq!(pool.copy_slot_to_host(slot).unwrap(), payload);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(n: usize, seed: f32) -> Vec<f32> {
        (0..n).map(|i| seed + i as f32 * 0.5).collect()
    }

    fn d2h(p: *const f32, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        let rc = unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h(v.as_mut_ptr() as *mut u8, p as *const u8, (n * 4) as i64)
        };
        assert_eq!(rc, 0);
        v
    }

    /// R30: the in-use peak is a high-water mark: alloc 3, free 2, alloc 1 -> peak 3.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn in_use_peak_tracks_high_water() {
        let gpu = GpuDevice::init().expect("GPU init");
        let pool = GdnStatePool::with_geometry(&gpu, 1, 8, 8, 4, 0).expect("pool");
        assert_eq!(pool.in_use_peak(), 0);
        let a = pool.alloc().expect("a");
        let b = pool.alloc().expect("b");
        let c = pool.alloc().expect("c");
        assert_eq!(pool.in_use_peak(), 3);
        pool.dec_ref(a);
        pool.dec_ref(b);
        assert_eq!(pool.in_use_peak(), 3);
        let _d = pool.alloc().expect("d");
        assert_eq!(pool.in_use_peak(), 3);
        let _ = c;
    }

    /// N3 (#369 WP7): the Inkling-2 conv-only geometry (48 layers x 19968 f32, state 0) allocates no
    /// state arena, one slot is 3,833,856 B, and a fork / spill-restore copies the conv state.
    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="Pre-Checkin,CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling_conv_geometry_state0() {
        const L: usize = 48;
        const C: usize = 19968;
        let gpu = GpuDevice::init().expect("GPU init");
        let pool = GdnStatePool::with_geometry(&gpu, L, 0, C, 4, 0).expect("state-0 pool");
        assert!(pool._gdn_state_arena.is_none(), "state 0 allocates no state arena");
        assert!(pool.gdn_states.is_empty(), "state 0 builds no per-layer state aliases");
        assert_eq!(pool.state_elems_per_layer(), 0);
        assert_eq!(pool.snapshot_bytes(), 3_833_856, "one slot = 48 x 19968 f32");
        assert_eq!(pool.snapshot_bytes(), L * C * 4);
        assert!(pool.gdn_state_ptr(0, GdnSlotId(0)).is_null());

        let live = pool.alloc().expect("live slot");
        for l in 0..L {
            let b = pattern(C, 1.0 + l as f32);
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                    pool.gdn_conv_state_ptr(l, live) as *mut u8, b.as_ptr() as *const u8, (C * 4) as i64)
            };
            assert_eq!(rc, 0);
        }
        // Fork as a Cache snapshot copies every layer's conv.
        let snap = pool.fork_from_with_evict_kind(live, AllocKind::Cache, None).expect("fork");
        assert_ne!(snap.0, live.0);
        for l in [0usize, 17, 47] {
            assert_eq!(d2h(pool.gdn_conv_state_ptr(l, snap), C), pattern(C, 1.0 + l as f32), "fork layer {l}");
        }
        // Zeroing the live slot leaves the snapshot intact (negative control: live reads zero).
        pool.zero_conv_slot(live).expect("zero");
        assert!(d2h(pool.gdn_conv_state_ptr(5, live), C).iter().all(|&x| x == 0.0), "live zeroed");
        assert_eq!(d2h(pool.gdn_conv_state_ptr(5, snap), C), pattern(C, 6.0), "snapshot untouched");
        // Spill / restore round trip.
        let host = pool.copy_slot_to_host(snap).expect("spill");
        assert_eq!(host.len(), 3_833_856);
        let back = pool.write_host_into_slot(&host, None).expect("restore");
        assert_eq!(d2h(pool.gdn_conv_state_ptr(47, back), C), pattern(C, 48.0), "restore layer 47");
    }

    /// D8: capture -> fork -> spill/restore of a slot carry GDN state + PLE conv state + history.
    /// No skip path: needs a device (card0 via `--gpu`).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_slot_capture_fork_restore() {
        const L: usize = 2;
        const S: usize = 64;
        const C: usize = 32;
        const P: usize = QWEN4EXP_PLE_STATE_ELEMS;
        let gpu = GpuDevice::init().expect("GPU init");
        let pool = GdnStatePool::with_geometry(&gpu, L, S, C, 4, P).expect("pool");
        assert_eq!(pool.ple_elems(), P);

        let st_pat: Vec<Vec<f32>> = (0..L).map(|l| pattern(S, 1.0 + l as f32)).collect();
        let cv_pat: Vec<Vec<f32>> = (0..L).map(|l| pattern(C, 100.0 + l as f32)).collect();
        let ple_pat = pattern(P, 1000.0);
        let mut states = Vec::new();
        let mut convs = Vec::new();
        for l in 0..L {
            let b = gpu.alloc::<f32>(S).expect("alloc");
            b.copy_from_host(&st_pat[l]).expect("h2d");
            states.push(b);
            let b = gpu.alloc::<f32>(C).expect("alloc");
            b.copy_from_host(&cv_pat[l]).expect("h2d");
            convs.push(b);
        }
        let ple_live = gpu.alloc::<f32>(P).expect("alloc");
        ple_live.copy_from_host(&ple_pat).expect("h2d");

        // GDN-only capture on a slab pool is refused.
        assert!(pool.capture_from_buffers_with_evict(&states, &convs, None).is_err());

        let a = pool
            .capture_with_ple_evict(&states, &convs, Some(PleLive { conv: &ple_live, history: [7, 9] }), None)
            .expect("capture");
        let b = pool.fork_from_with_evict(a, None).expect("fork");

        // Overwrite the live buffers; the snapshots must be unaffected.
        for l in 0..L {
            states[l].copy_from_host(&vec![-1.0; S]).unwrap();
            convs[l].copy_from_host(&vec![-1.0; C]).unwrap();
        }
        ple_live.copy_from_host(&vec![-1.0; P]).unwrap();

        let check = |slot: GdnSlotId| {
            for l in 0..L {
                assert_eq!(d2h(pool.gdn_state_ptr(l, slot), S), st_pat[l]);
                assert_eq!(d2h(pool.gdn_conv_state_ptr(l, slot), C), cv_pat[l]);
            }
            assert_eq!(d2h(pool.ple_state_ptr(slot), P), ple_pat);
            assert_eq!(pool.ple_history(slot), [7, 9]);
        };
        check(b);

        let blob = pool.copy_slot_to_host(b).expect("spill");
        assert_eq!(blob.len(), pool.snapshot_bytes());
        let c = pool.write_host_into_slot(&blob, None).expect("restore");
        check(c);
    }
}
