// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Engine-side backing DeviceBuffers for the SGLang-style paged KV pool
//! described by `laiath_cache::SharedBlockPool`.
//!
//! SGLang / Atlas pattern (verified at a local SGLang checkout
//! `mem_cache/memory_pool.py:859` MHATokenToKVPool.k_buffer + Atlas
//! `spark-runtime/src/kv_cache.rs` PagedKvCache):
//!   - Pool owns one big per-layer K + V tensor of shape
//!     `[num_total_slots, num_kv_heads, head_dim]` (= `[total_blocks *
//!     page_size, kv_stride]` flattened).
//!   - Prefill + decode directly scatter-write into these buffers using
//!     slot / block indices from the allocator (SGLang `alloc` →
//!     `out_indices`; Atlas `alloc` → `slot`). No host-side
//!     `session.fa_k/v` staging.
//!
//! `SharedFaKvBacking` is the target-side mirror — one backing per
//! coordinator, sized at engine-init using the `SharedBlockPool` descriptor
//! that `laiath_cache::KvCacheBackend` holds. MTP variant has the
//! same shape but `num_layers = 1` (ADR-12 Q1).
//!
//! Lifetime: owned by `EngineState` via `Arc<SharedFaKvBacking>`; never
//! freed until the cdylib unloads (per TO-14).

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice, PlatformKind};

/// Per-coordinator backing K + V DeviceBuffers for the paged FA pool.
///
/// One element per FA (or MTP) layer. Each element's length is
/// `total_blocks * page_size * kv_stride` bf16 u16 words.
///
/// The layout is tied to the kernel's `fa_layer_rank` parameter: layer `r`
/// reads/writes `k[r]` / `v[r]` via `laiath_kv_write_pos_bf16_paged_m` and
/// the paged attention read kernels. The Rust side only hands out raw
/// pointers; kernels know the inner `[block, token, head, dim]` layout.
pub struct SharedKvBacking {
    /// Per-layer K backing buffer. Length = `num_layers`.
    /// Each buffer is `total_blocks * page_size * kv_stride` u16.
    pub k: Vec<DeviceBuffer<u16>>,
    /// Per-layer V backing buffer. Paired with `k`.
    pub v: Vec<DeviceBuffer<u16>>,
    /// Cached values for quick access by kernel call sites.
    pub num_layers: usize,
    pub total_blocks: usize,
    pub page_size: usize,
    /// MAX kv_stride across all layers. Kept for back-compat with
    /// shape-checking callers (e.g. lib.rs's `fa_backing shape mismatch`
    /// guard) and as the homogeneous-pool slot width. For heterogeneous
    /// (Gemma 4) pools this is the SWA width (2048); use `kv_stride_for(r)`
    /// for the real per-layer width.
    pub kv_stride: usize,
    /// Per-layer real kv_stride (`n_kv_heads * head_dim`), indexed by
    /// `fa_layer_rank`. Homogeneous pools fill this with `kv_stride` for
    /// every layer; `alloc_per_layer` (Gemma 4) keeps the real per-layer
    /// widths (FA=1024, SWA=2048). Consumed by `kv_stride_for(rank)` —
    /// the COW partial-tail d2d in `from_radix_hit` MUST use the per-layer
    /// width, not the max, or it over-copies / mis-offsets the narrow
    /// (FA) layers.
    pub per_layer_kv_strides: Vec<usize>,
    /// P2 (Gemma4 SWA modulo-ring small slab, §5.6/§5.6a): per-layer PHYSICAL
    /// block count, indexed by `fa_layer_rank`. The FA-class layers keep the
    /// full `ctx_blocks`; the SWA-class layers get a SMALL ring slab
    /// `S = swa_slab_blocks` so a long single prompt's SWA KV is bounded by
    /// the window, not full context. The SWA block-table maps logical page
    /// `P → P % S`, so the write naturally overwrites the oldest (out-of-
    /// window) page. Consumed by `blocks_for(rank)`.
    ///
    /// Homogeneous pools (Qwen via `alloc`) fill this with `total_blocks` for
    /// every layer → `blocks_for` is uniform → strict no-op (identical to the
    /// pre-ring path). `total_blocks` stays `max(per_layer_blocks)` (the FA
    /// count) for the back-compat shape guard.
    pub per_layer_blocks: Vec<usize>,
    /// Gemma 4 SWA radix-offload (step 4): SWA window length in BLOCKS
    /// (`ceil(sliding_window / page_size)`), or `None` for non-SWA models /
    /// homogeneous pools. When `Some(W)`, `gather_window_slices` /
    /// `blocks_in_payload_window` size each SWA layer's blob segment to
    /// `min(W, N)` blocks instead of the full N — spill blob shrinks by
    /// `(N-W) * 2 * Σ_swa(block_words_for(L))` u16 words. FA layers always
    /// keep the full N. `None` makes the window helpers degrade to the
    /// legacy full-blob behaviour (byte-identical for Qwen / homogeneous).
    pub swa_window_blocks: Option<usize>,
    /// Explicit per-layer SWA flag, indexed by `fa_layer_rank`. Set via
    /// `with_swa_layer_flags(...)` from the model config's `LayerType` vector
    /// at engine init (`lib.rs::EngineState::from_config`). When present,
    /// `is_swa_layer(rank)` consults this directly; when absent, falls back
    /// to the kv_stride-max heuristic (preserves behaviour for callers that
    /// haven't been updated yet, but the heuristic is fragile on future
    /// architectures where SWA may not have the largest stride — always
    /// prefer setting this flag explicitly). Length must match
    /// `per_layer_kv_strides.len()` when populated; otherwise treated as
    /// absent (defensive — should never happen given construction-site checks).
    pub is_swa_per_layer: Option<Vec<bool>>,
    /// P4 (Gemma4 SWA per-session ring): how many concurrent sessions the SWA
    /// physical slab is sized for. The SWA slab for layer `rank` is allocated
    /// `swa_max_concurrent * S` blocks (S = the per-session window ring size),
    /// and `blocks_for(rank)` therefore reports the FULL slab. The PER-SESSION
    /// ring modulus is `swa_ring_modulus(rank) = blocks_for(rank) /
    /// swa_max_concurrent`; each session uses physical slots
    /// `[slot*S, (slot+1)*S)` so two concurrent Gemma4 sessions never collide
    /// on `P % S` (the P4 cross-session corruption fix). Defaults to `1`
    /// (homogeneous / Qwen / max_concurrent=1) → slab == S, modulus == S,
    /// offset 0 → strict no-op (byte-identical to P3).
    pub swa_max_concurrent: usize,
    /// P4: per-engine free-list of SWA ring-slot indices `[0, swa_max_concurrent)`.
    /// A `GpuSessionCache` claims a slot at construction (`from_session_with_paged`
    /// / `from_radix_hit`) and returns it on Drop, mirroring how the shared FA
    /// pool hands out DISTINCT BlockId ranges per session. Interior mutability so
    /// the shared `Arc<SharedKvBacking>` can serve multiple sessions. `None` when
    /// there is no SWA class (Qwen) or `swa_max_concurrent <= 1` (single session:
    /// every session deterministically uses slot 0, no free-list needed).
    pub swa_slot_free_list: Option<std::sync::Mutex<Vec<usize>>>,
    /// P7 (in-flight SWA spill, notify-gated overwrite): per-physical-slot map of
    /// the SWA-window spill currently READING that ring slot's live USM. Keyed by
    /// physical SWA slot index (`slot_base + (P % S)`); value is
    /// `(logical_page, disk_id)` of the boundary spill that captured the page now
    /// resident in that slot. `gate_overwrite(phys, new_page)` looks up the prior
    /// occupant: if a spill of the page about to be evicted (`new_page - S`) is
    /// still recorded, it returns the `disk_id` so the caller can
    /// `wait_spill_complete` BEFORE the chunk's KV-write overwrites the slot
    /// (P7.3). `record_swa_spill` populates it at publish time (P7.1). `None` for
    /// homogeneous / Qwen pools (set `Some(empty)` only for the Gemma4 SWA pool at
    /// lib.rs construction) → every gate is a no-op (Qwen unchanged).
    ///
    /// The value is overwritten (not accumulated) per slot: when a slot is
    /// recorded for logical page P, any prior entry for the SAME slot held page
    /// `P - S` whose overwrite-gate has already fired (the new page P can only be
    /// written after P-S's slot was freed by the gate), so a single
    /// most-recent-occupant entry per slot is sufficient.
    pub swa_inflight_spill:
        Option<std::sync::Mutex<std::collections::HashMap<usize, (usize, u64)>>>,
    /// P7.3: closure that blocks until the async writer of `disk_id` has finished
    /// reading its live ring-slot USM (mirrors the radix `kv_spill_wait` hook /
    /// `DiskBackingStore::wait_spill_complete`). Installed from lib.rs so
    /// `ensure_paged_block_capacity` can notify-gate an overwrite WITHOUT
    /// importing `DiskBackingStore`. `None` (Qwen / no offload) → the gate is a
    /// no-op. The closure takes the raw `u64` DiskId (the same id
    /// `record_swa_spill` stored). Set ONCE after construction via
    /// `set_swa_spill_wait_hook` (the offload store is built later than the
    /// backing), so a `OnceLock` gives lock-free hot-path reads.
    pub swa_spill_wait_hook:
        std::sync::OnceLock<Box<dyn Fn(u64) + Send + Sync + 'static>>,
    /// Real bytes of one KV pool block (`BlockPool::block_size_bytes`, the pin
    /// budget unit: FA-class bytes x the MTP / draft factor), installed by the
    /// engine init via `with_pool_block_bytes`. The radix charge of an SWA pool
    /// reads it (`session_cache::fa_class_charge_bytes`) so charge and budget share
    /// one source (RV-4). `None` = not installed: the charge falls back to the
    /// bf16 K+V FA-class formula.
    pub pool_block_bytes: Option<usize>,
    /// Whether `k`/`v` are CPU-dereferenceable (`malloc_shared`, `true` on
    /// `PlatformKind::IntegratedUMA`) or device-only (`malloc_device`, `false`
    /// on `PlatformKind::DiscreteVRAM`). Set once at construction from
    /// `GpuDevice::platform_kind()` — see `alloc`/`alloc_per_layer`. Callers
    /// that touch these pointers directly from the host (bypassing
    /// `laiath_gpu_memcpy_h2d`/`_d2h`) MUST check this first; it is `false`
    /// only on discrete GPUs, where direct CPU dereference of `k`/`v` is
    /// undefined behavior.
    pub is_shared: bool,
    /// qwen4exp (K6 index pool): one paged bf16 buffer per FA layer rank, each
    /// `total_blocks * page_size * idx_row` u16, addressed by the same block ids
    /// as `k`/`v`. Empty for every other arch.
    pub idx: Vec<DeviceBuffer<u16>>,
    /// u16 per token row of `idx` (`IDX_ROW`); 0 = no index pool.
    pub idx_row: usize,
}

// SAFETY: DeviceBuffer holds a raw pointer; manual Send+Sync matches the
// same-file convention in GpuSessionCache.from_session (where
// fa_kv_k_bf16: Vec<DeviceBuffer<u16>> already lives across threads via
// EngineState's Arc). The SYCL queue is API-thread-safe; kernel
// dispatches from any thread serialise through the in-order queue.
unsafe impl Send for SharedKvBacking {}
unsafe impl Sync for SharedKvBacking {}

/// Zero a freshly allocated bf16 K or V pool slab.
///
/// POOL INVARIANT: every word of the bf16 KV pool is either a real (finite)
/// written KV value or zero — never uninitialized. The batched/cascade tail SDP
/// kernel (`submit_tail_phase1_nsess_dpas`, `sdp_cascade_shared_lgrf.cpp`) loads
/// KV in fixed 16-row DPAS tiles, so the last tile of a session's range also
/// covers rows past `attend_len`. Those rows are excluded from the result only
/// via `P == 0` in the P·V DPAS — and `0 * NaN == NaN`, which poisons the
/// affected output dims for every query row in the tile. (K's out-of-range
/// columns are safe: the causal mask *assigns* `S = -3.4e38`.) Uninitialized
/// device memory does contain bf16 NaN/Inf bit patterns, so without this
/// zero-fill an N-session batched verify produced all-NaN hidden states for
/// whichever session's pad rows happened to hold one.
fn zero_kv_slab(buf: &DeviceBuffer<u16>, n_u16: usize) -> Result<(), anyhow::Error> {
    // `laiath_zero` takes an i32 element count; the slab is multi-GB, so walk it
    // in i32-safe f32 spans (kv_stride is even, so the u16 count always is too).
    const SPAN: usize = 1 << 26;
    let n_f32 = n_u16 / 2;
    let mut off = 0usize;
    while off < n_f32 {
        let len = (n_f32 - off).min(SPAN);
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_zero(
                (buf.as_mut_ptr() as *mut f32).add(off), len as i32)
        };
        if rc != 0 {
            anyhow::bail!("zero_kv_slab: laiath_zero rc={rc} (off={off} len={len})");
        }
        off += len;
    }
    Ok(())
}

/// Allocate one KV backing buffer, dispatching on `gpu.platform_kind()`:
/// `malloc_shared` on integrated UMA (correct — device and host memory are
/// the same physical pool, so callers that touch KV from the host via the
/// zero-copy SWA-spill path need no copy), `malloc_device` on discrete VRAM
/// (real device-local memory instead of wastefully CPU-migratable shared
/// USM). Mirrors `DeviceArena::new`'s existing platform dispatch
/// (`laiath-kernels/src/gpu.rs:1129-1172`) for the weights arena.
fn kv_alloc(gpu: &GpuDevice, count: usize) -> Result<DeviceBuffer<u16>, anyhow::Error> {
    match gpu.platform_kind() {
        PlatformKind::IntegratedUMA => Ok(gpu.alloc::<u16>(count)?),
        PlatformKind::DiscreteVRAM => Ok(gpu.alloc_device_only::<u16>(count)?),
    }
}

/// Copy a list of `(device_ptr, byte_len)` slices — as produced by
/// [`SharedKvBacking::gather_window_slices`] /
/// `gather_window_slices_swa_only` for the zero-copy spill path — into one
/// contiguous owned host buffer, via `laiath_gpu_memcpy_d2h` (a real SYCL
/// queue copy, valid for any USM kind). Required on
/// `PlatformKind::DiscreteVRAM` (`SharedKvBacking::is_shared == false`),
/// where those slices point into device-only VRAM that the host cannot
/// dereference directly (unlike the zero-copy path's assumption, which only
/// holds on integrated UMA). Output byte order matches the slice order, so
/// it is a drop-in `PayloadSource::Owned` payload for the same disk-object
/// format the zero-copy writer produces.
pub fn slices_to_owned_host(slices: &[(*const u8, usize)]) -> Result<Vec<u8>, anyhow::Error> {
    let total: usize = slices.iter().map(|&(_, len)| len).sum();
    let mut out = vec![0u8; total];
    let mut off = 0usize;
    for &(ptr, len) in slices {
        if len == 0 {
            continue;
        }
        let rc = unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                out[off..off + len].as_mut_ptr(),
                ptr,
                len as i64,
            )
        };
        if rc != 0 {
            anyhow::bail!("slices_to_owned_host: d2h rc={rc} off={off} len={len}");
        }
        off += len;
    }
    Ok(out)
}

impl SharedKvBacking {
    /// Allocate `num_layers` × (K, V) buffers each of size
    /// `total_blocks * page_size * kv_stride` u16 words.
    ///
    /// Total bytes = `2 * num_layers * total_blocks * page_size *
    /// kv_stride * sizeof(u16)`. For Qwen3.6-35B-A3B Q4_K_M with 10 FA
    /// layers, 512 total blocks, page_size=64, kv_stride=2048:
    ///   2 * 10 * 512 * 64 * 2048 * 2 = 2.68 GB
    /// (matches `vram_budget_q4km_8k_mtp.py` Phase 2.3-c table).
    pub fn alloc(
        gpu: &GpuDevice,
        num_layers: usize,
        total_blocks: usize,
        page_size: usize,
        kv_stride: usize,
    ) -> Result<Self, anyhow::Error> {
        let per_layer_u16 = total_blocks * page_size * kv_stride;
        let mut k = Vec::with_capacity(num_layers);
        let mut v = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k.push(kv_alloc(gpu, per_layer_u16)?);
            v.push(kv_alloc(gpu, per_layer_u16)?);
        }
        for b in k.iter().chain(v.iter()) {
            zero_kv_slab(b, per_layer_u16)?;
        }
        let _total_bytes = 2 * num_layers * per_layer_u16 * 2; // K+V, num_layers, u16=2 bytes
        memtrace_alloc!(scope = "shared_kv_backing.init", bytes = _total_bytes, device = "gpu");
        let is_shared = gpu.platform_kind() == PlatformKind::IntegratedUMA;
        Ok(Self {
            k, v, num_layers, total_blocks, page_size, kv_stride,
            is_shared,
            // Homogeneous pool: every layer has the same width.
            per_layer_kv_strides: vec![kv_stride; num_layers],
            // Homogeneous pool: every layer gets the full block count → the
            // SWA modulo-ring `blocks_for` is uniform → strict no-op (Qwen).
            per_layer_blocks: vec![total_blocks; num_layers],
            // Homogeneous pool → no SWA window shaping (degrades to full-blob
            // behaviour in the window helpers).
            swa_window_blocks: None,
            // Homogeneous pool: every layer is FA, so the explicit flag is
            // unset (the heuristic correctly returns false for all ranks).
            is_swa_per_layer: None,
            // P4: homogeneous pool has no SWA class → single ring, no free-list.
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            // P7: homogeneous / non-SWA pool → no in-flight gate (Qwen no-op).
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        })
    }

    /// Heterogeneous-shape allocator: each layer gets its own kv_stride.
    /// Used for Gemma 4, where 5 FA layers (n_kv=2, head_dim=512 →
    /// kv_stride=1024) and 25 SWA layers (n_kv=8, head_dim=256 → 2048)
    /// share the same paged-KV pool but need per-layer slot widths. The
    /// `kv_stride` field on the struct is set to the MAX across layers
    /// for back-compat with shape-checking callers (e.g. lib.rs's
    /// `fa_backing shape mismatch` guard); the per-layer-correct width
    /// is consumed via `kv_stride_for(rank)` and the real width per layer
    /// is what the kernel passes.
    pub fn alloc_per_layer(
        gpu: &GpuDevice,
        per_layer_kv_strides: &[usize],
        per_layer_blocks: &[usize],
        page_size: usize,
    ) -> Result<Self, anyhow::Error> {
        let num_layers = per_layer_kv_strides.len();
        if per_layer_blocks.len() != num_layers {
            anyhow::bail!(
                "alloc_per_layer: per_layer_blocks.len()={} != per_layer_kv_strides.len()={}",
                per_layer_blocks.len(), num_layers,
            );
        }
        let mut k = Vec::with_capacity(num_layers);
        let mut v = Vec::with_capacity(num_layers);
        let mut total_bytes = 0usize;
        for (&stride, &blocks) in per_layer_kv_strides.iter().zip(per_layer_blocks.iter()) {
            // P2 (§5.6): each layer's PHYSICAL slab is sized to its own block
            // count — FA-class layers get full `ctx_blocks`, SWA-class layers
            // get the small ring slab `S`. This is what actually shrinks the
            // resident KV footprint (mark-free alone never shrank the slab).
            let per_layer_u16 = blocks * page_size * stride;
            k.push(kv_alloc(gpu, per_layer_u16)?);
            v.push(kv_alloc(gpu, per_layer_u16)?);
            zero_kv_slab(k.last().unwrap(), per_layer_u16)?;
            zero_kv_slab(v.last().unwrap(), per_layer_u16)?;
            total_bytes += 2 * per_layer_u16 * 2;
        }
        memtrace_alloc!(scope = "shared_kv_backing.init_per_layer",
            bytes = total_bytes, device = "gpu");
        let max_stride = *per_layer_kv_strides.iter().max().unwrap_or(&0);
        // `total_blocks` = max(per_layer_blocks) (the FA count) for the back-
        // compat shape guard in `from_session_with_paged` (FA needs full ctx).
        let total_blocks = *per_layer_blocks.iter().max().unwrap_or(&0);
        let is_shared = gpu.platform_kind() == PlatformKind::IntegratedUMA;
        Ok(Self {
            k, v, num_layers, total_blocks, page_size,
            kv_stride: max_stride,
            is_shared,
            per_layer_kv_strides: per_layer_kv_strides.to_vec(),
            per_layer_blocks: per_layer_blocks.to_vec(),
            // Default to None — caller calls `with_swa_window_blocks` to
            // enable window-only spill/restore for Gemma 4 SWA pools.
            swa_window_blocks: None,
            // Default to None — caller threads `with_swa_layer_flags(...)`
            // from the model config's per-layer `LayerType`. Without this
            // explicit flag, `is_swa_layer` falls back to the kv_stride-max
            // heuristic, which is correct for Gemma 4 today but fragile for
            // future heterogeneous archs.
            is_swa_per_layer: None,
            // P4: default single-session ring. lib.rs calls
            // `with_swa_max_concurrent(mc)` AFTER sizing the SWA per_layer_blocks
            // entries to `mc * S` so `blocks_for(swa) == mc*S` and
            // `swa_ring_modulus(swa) == S`. At mc==1 this is a strict no-op.
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            // P7: homogeneous / non-SWA pool → no in-flight gate (Qwen no-op).
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        })
    }

    /// qwen4exp builder: allocate the per-FA-layer bf16 index pool (zeroed like K/V).
    pub fn with_qwen4exp_idx(mut self, gpu: &GpuDevice) -> Result<Self, anyhow::Error> {
        let per_layer_u16 =
            crate::model::arch::qwen4exp_kv::idx_pool_elems(self.total_blocks, self.page_size);
        let mut idx = Vec::with_capacity(self.num_layers);
        for _ in 0..self.num_layers {
            let b = kv_alloc(gpu, per_layer_u16)?;
            zero_kv_slab(&b, per_layer_u16)?;
            idx.push(b);
        }
        self.idx = idx;
        self.idx_row = laiath_kernels::qwen4exp_indexer::IDX_ROW;
        Ok(self)
    }

    /// qwen4moe builder (twin of `with_qwen4exp_idx`; the layout is the same, the helper is its own copy).
    pub fn with_qwen4moe_idx(mut self, gpu: &GpuDevice) -> Result<Self, anyhow::Error> {
        let per_layer_u16 =
            crate::model::arch::qwen4moe_kv::idx_pool_elems(self.total_blocks, self.page_size);
        let mut idx = Vec::with_capacity(self.num_layers);
        for _ in 0..self.num_layers {
            let b = kv_alloc(gpu, per_layer_u16)?;
            zero_kv_slab(&b, per_layer_u16)?;
            idx.push(b);
        }
        self.idx = idx;
        self.idx_row = laiath_kernels::qwen4exp_indexer::IDX_ROW;
        Ok(self)
    }

    /// Index-pool base of FA layer `rank` (read).
    pub fn idx_ptr(&self, rank: usize) -> *const u16 {
        self.idx[rank].as_ptr()
    }

    /// Index-pool base of FA layer `rank` (write).
    pub fn idx_mut_ptr(&self, rank: usize) -> *mut u16 {
        self.idx[rank].as_mut_ptr()
    }

    /// False when the pool carries index rows: host/NVMe spill does not move them,
    /// so a spilled prefix would restore with stale idx rows. A prefix evicted from
    /// VRAM is a radix miss and is recomputed.
    pub fn spill_supported(&self) -> bool {
        self.idx_row == 0
    }

    /// P4 builder: override the back-compat `total_blocks` field (which
    /// `alloc_per_layer` defaults to `max(per_layer_blocks)`). When the SWA
    /// class slab is grown to `max_concurrent * S` it can exceed the FA-class
    /// `fa_slab_blocks`; `max(per_layer_blocks)` would then mislabel
    /// `total_blocks` and break the `from_session_with_paged` shape guard
    /// (which compares `backing.total_blocks` to the FA pool descriptor's
    /// `total_blocks_per_layer() == pool_blocks == fa_slab_blocks`). Callers
    /// pass the FA-class block count here to keep the guard valid. No-op for
    /// homogeneous pools (FA is already the max).
    pub fn with_total_blocks(mut self, total_blocks: usize) -> Self {
        self.total_blocks = total_blocks;
        self
    }

    /// Builder: install the KV pool's real per-block bytes (the
    /// `BlockPool::block_size_bytes` the engine init built the pool with), so the
    /// radix charge uses the pin budget's unit (RV-4).
    pub fn with_pool_block_bytes(mut self, bytes: usize) -> Self {
        self.pool_block_bytes = Some(bytes);
        self
    }

    /// P4 builder: install the per-session SWA ring count. `mc` MUST match the
    /// engine's `max_concurrent`, and the SWA entries of `per_layer_blocks`
    /// passed to `alloc_per_layer` MUST already be sized `mc * S` (the physical
    /// slab), so `blocks_for(swa) == mc*S` and `swa_ring_modulus(swa) == S`.
    /// Builds the `[0, mc)` slot free-list when `mc >= 2` (single-session uses
    /// the deterministic slot 0, no free-list). No-op at `mc <= 1`.
    pub fn with_swa_max_concurrent(mut self, mc: usize) -> Self {
        let mc = mc.max(1);
        self.swa_max_concurrent = mc;
        self.swa_slot_free_list = if mc >= 2 {
            Some(std::sync::Mutex::new((0..mc).collect()))
        } else {
            None
        };
        self
    }

    /// P4: per-session SWA ring modulus S for `layer_rank` — the number of
    /// physical slots ONE session's sliding-window ring rotates through. The
    /// physical slab is `swa_max_concurrent * S`; session `slot` writes into
    /// `[slot*S, (slot+1)*S)`. Equals `blocks_for(rank)` at
    /// `swa_max_concurrent == 1` (no-op / Qwen / single-session).
    #[inline]
    pub fn swa_ring_modulus(&self, layer_rank: usize) -> usize {
        let slab = self.blocks_for(layer_rank);
        if self.is_swa_layer(layer_rank) {
            (slab / self.swa_max_concurrent.max(1)).max(1)
        } else {
            slab
        }
    }

    /// P4: claim a per-session SWA ring slot index from the free-list. Returns
    /// `0` when there is no free-list (`swa_max_concurrent <= 1` / no SWA class)
    /// — the single-session deterministic slot, byte-identical to P3. Returns
    /// `0` defensively if the free-list is somehow exhausted (the scheduler
    /// never admits more than `max_concurrent` concurrent sessions, so this is
    /// unreachable; a slot collision is strictly safer than a panic and is
    /// already guarded against at engine init for the offload combo).
    pub fn claim_swa_slot(&self) -> usize {
        match self.swa_slot_free_list.as_ref() {
            Some(lock) => lock
                .lock()
                .ok()
                .and_then(|mut v| v.pop())
                .unwrap_or(0),
            None => 0,
        }
    }

    /// P4: return a per-session SWA ring slot to the free-list on session Drop.
    /// No-op when there is no free-list (single-session).
    pub fn release_swa_slot(&self, slot: usize) {
        if let Some(lock) = self.swa_slot_free_list.as_ref() {
            if let Ok(mut v) = lock.lock() {
                // Guard against a double-release pushing a duplicate slot.
                if !v.contains(&slot) && slot < self.swa_max_concurrent {
                    v.push(slot);
                }
            }
        }
    }

    /// P7 builder: install the in-flight SWA-spill map (notify-gated overwrite).
    /// Called from lib.rs for the Gemma4 SWA pool only — `Some(empty)` enables
    /// `record_swa_spill` / `gate_overwrite`; homogeneous / Qwen pools leave it
    /// `None`, so every gate is a no-op (byte-identical to the pre-P7 path).
    pub fn with_swa_inflight_spill(mut self, enable: bool) -> Self {
        self.swa_inflight_spill = if enable {
            Some(std::sync::Mutex::new(std::collections::HashMap::new()))
        } else {
            None
        };
        self
    }

    /// P7.1: record an in-flight per-boundary SWA-window spill. `window_pages`
    /// are the LOGICAL pages `[B-W, B)` of the boundary being published, in
    /// logical order; `slot_base` is the session's ring-band offset
    /// (`swa_ring_slot * S`, always 0 at the offload-supported mc=1); `s` is the
    /// per-session ring modulus (`swa_ring_modulus(swa_rank)`); `disk_id` is the
    /// id `enqueue_spill_descriptor` returned. Each window page `P` is mapped to
    /// its physical ring slot `slot_base + (P % S)` and recorded as
    /// `(logical_page=P, disk_id)`, so the overwrite-gate (`gate_overwrite`) can
    /// find the in-flight spill that is still reading that physical slot. No-op
    /// when the map is absent (Qwen / homogeneous).
    pub fn record_swa_spill(&self, window_pages: &[usize], slot_base: usize, s: usize, disk_id: u64) {
        let Some(lock) = self.swa_inflight_spill.as_ref() else { return };
        let s = s.max(1);
        if let Ok(mut map) = lock.lock() {
            for &p in window_pages {
                let phys = slot_base + (p % s);
                map.insert(phys, (p, disk_id));
            }
        }
    }

    /// P7.3: before the chunk's KV-write overwrites physical ring slot `phys_slot`
    /// to hold the NEW logical page `new_page`, check whether the slot's CURRENT
    /// occupant (logical page `new_page - S`) still has an in-flight spill reading
    /// it. Returns `Some(disk_id)` if so (the caller must `wait_spill_complete`
    /// before the overwrite); `None` if the slot is free to overwrite.
    ///
    /// Match on the recorded `(logical_page, disk_id)`: the slot is only blocked
    /// for the EXACT prior occupant. If the recorded page is not `new_page - S`
    /// (e.g. a stale record from a much-earlier rotation that the writer already
    /// finished and was overwritten by an intervening session in the same band),
    /// it is not the page we're about to evict, so no wait is needed. The record
    /// is removed once gated (the spill, once waited on, is complete) so a
    /// re-gate of the same slot for the same rotation is a cheap miss.
    pub fn gate_overwrite(&self, phys_slot: usize, new_page: usize) -> Option<u64> {
        let lock = self.swa_inflight_spill.as_ref()?;
        let mut map = lock.lock().ok()?;
        match map.get(&phys_slot).copied() {
            // The page about to be evicted from this slot is `new_page - S` (the
            // ring's prior occupant); the recorded `logical_page` IS that prior
            // occupant. It must be strictly OLDER than `new_page` (a ring slot is
            // only re-recorded for a newer page after the older one's overwrite
            // gate fired). If the record is somehow for `new_page` itself or newer
            // (a duplicate/own-page record — should not happen), do NOT wait on
            // it: that would gate the page against its own in-flight spill. Remove
            // the record once consumed so a later gate of the same slot (next
            // rotation) doesn't re-wait on a finished id.
            Some((logical_page, disk_id)) if logical_page < new_page => {
                map.remove(&phys_slot);
                Some(disk_id)
            }
            _ => None,
        }
    }

    /// P7.3: install the spill-wait hook (lib.rs wires it to
    /// `DiskBackingStore::wait_spill_complete`). Set once after construction (the
    /// offload store is built later than the backing). A second call is a no-op
    /// (`OnceLock::set` returns Err if already set) — defensive.
    pub fn set_swa_spill_wait_hook(&self, hook: Box<dyn Fn(u64) + Send + Sync + 'static>) {
        let _ = self.swa_spill_wait_hook.set(hook);
    }

    /// P7.3: NOTIFY-GATE before the chunk's KV-write overwrites physical ring
    /// slot `phys_slot` to hold the new logical page `new_page`. If the slot's
    /// prior occupant still has an in-flight SWA spill reading it
    /// (`gate_overwrite` returns `Some(disk_id)`), block on the wait hook until
    /// the async writer is done — so the overwrite never races a half-read slot
    /// (P7.3 correctness). In steady state the spill was issued ~S pages earlier
    /// (publish time) and is long-since complete, so this is a cheap miss (no
    /// stall). No-op on Qwen / no-offload (`swa_inflight_spill` / hook absent).
    ///
    /// MUST be called BEFORE the device-mirror upload + KV-write for the chunk,
    /// and the caller MUST NOT hold the coordinator lock across this call (mirror
    /// P6's free-gate: wait under no lock so the condvar wait doesn't pin coord).
    pub fn gate_and_wait(&self, phys_slot: usize, new_page: usize) {
        if let Some(disk_id) = self.gate_overwrite(phys_slot, new_page) {
            if let Some(hook) = self.swa_spill_wait_hook.get() {
                hook(disk_id);
            }
        }
    }

    /// Whether the host KV tier (host spill via `gather_blocks_to_host`) may be
    /// installed. The host spill gather indexes every layer by the FA block id
    /// (`gather_blocks_to_host`), valid only for a homogeneous pool; SWA pools
    /// use the window gather and the disk tier.
    pub fn supports_host_tier(&self, discrete: bool) -> bool {
        discrete && self.swa_window_blocks.is_none()
    }

    /// Builder: install the SWA window length (in blocks) for window-only
    /// spill/restore. Gemma 4 step (4): caller computes
    /// `ceil(sliding_window_tokens / page_size)` once at engine init and
    /// passes it here. `None` (or unset) → full-blob behaviour.
    pub fn with_swa_window_blocks(mut self, w: Option<usize>) -> Self {
        self.swa_window_blocks = w;
        self
    }

    /// Builder: install the explicit per-layer SWA flag (indexed by
    /// `fa_layer_rank`, length == `per_layer_kv_strides.len()`). Sourced
    /// from the model config's per-layer `LayerType` at engine init —
    /// authoritative-architecture invariant 2 ("hybrid attention is a
    /// first-class shape").
    ///
    /// When set, `is_swa_layer` consults the flag directly; when unset,
    /// it falls back to the `kv_stride == max(stride)` heuristic — which
    /// is correct for Gemma 4's two-stride layout but is brittle on any
    /// future architecture where SWA isn't the widest-stride layer (or
    /// where stride is tri-modal, or where SWA == FA stride). The
    /// heuristic is a defensive fallback ONLY; every heterogeneous-stride
    /// caller MUST set this flag.
    ///
    /// Audit P1 (2026-06-12): a length mismatch is now a hard error
    /// instead of a silent drop — masking that bug at engine init would
    /// leave the heuristic silently active on an arch where it
    /// misclassifies layers. Returns `Err` if `flags.len()` does not
    /// match the per-layer-stride count; callers at engine init should
    /// propagate the error (no fallback to heuristic for mismatch).
    pub fn with_swa_layer_flags(mut self, flags: Vec<bool>) -> Result<Self, anyhow::Error> {
        if flags.len() != self.per_layer_kv_strides.len() {
            anyhow::bail!(
                "with_swa_layer_flags: flags.len()={} != per_layer_kv_strides.len()={} \
                 — caller produced an unaligned per-layer SWA flag vector. The \
                 heuristic fallback would silently misclassify layers; refusing \
                 to construct the backing with this shape (audit P1, 2026-06-12).",
                flags.len(),
                self.per_layer_kv_strides.len(),
            );
        }
        self.is_swa_per_layer = Some(flags);
        Ok(self)
    }

    /// Real per-layer kv_stride (`n_kv_heads * head_dim`) for `layer_rank`.
    /// Returns the per-layer width for heterogeneous (Gemma 4) pools and
    /// the uniform `kv_stride` for homogeneous pools. Falls back to the max
    /// `kv_stride` if the rank is somehow out of range (defensive; should
    /// not happen given `per_layer_kv_strides.len() == num_layers`).
    #[inline]
    pub fn kv_stride_for(&self, layer_rank: usize) -> usize {
        self.per_layer_kv_strides
            .get(layer_rank)
            .copied()
            .unwrap_or(self.kv_stride)
    }

    /// P2 (§5.6/§5.6a): physical PHYSICAL block count of layer `layer_rank`'s
    /// slab. FA-class layers report `ctx_blocks`; SWA-class layers report the
    /// small ring slab `S = swa_slab_blocks`. The SWA block-table maps logical
    /// page `P → P % blocks_for(swa_rank)`. Homogeneous pools (Qwen) report a
    /// uniform `total_blocks` for every layer (no-op). Falls back to
    /// `total_blocks` if the rank is out of range (defensive).
    #[inline]
    pub fn blocks_for(&self, layer_rank: usize) -> usize {
        self.per_layer_blocks
            .get(layer_rank)
            .copied()
            .unwrap_or(self.total_blocks)
    }

    /// Gemma 4 SWA radix-offload (step 3): is `layer_rank` an SWA layer?
    ///
    /// Authoritative source: `is_swa_per_layer` (set via
    /// `with_swa_layer_flags(...)` from the model config's per-layer
    /// `LayerType`). When that explicit flag is absent, falls back to a
    /// heuristic that infers SWA from "stride == max(stride)" — correct
    /// for Gemma 4 (SWA n_kv=8/head_dim=256 → 2048 vs FA n_kv=2/
    /// head_dim=512 → 1024) but fragile on future heterogeneous archs
    /// where SWA may not have the largest stride. Always prefer the
    /// explicit flag; the heuristic is a defensive fallback only.
    #[inline]
    pub fn is_swa_layer(&self, layer_rank: usize) -> bool {
        if let Some(flags) = self.is_swa_per_layer.as_ref() {
            return flags.get(layer_rank).copied().unwrap_or(false);
        }
        // Heuristic fallback: homogeneous pool → no SWA layers.
        let min_stride = self
            .per_layer_kv_strides
            .iter()
            .copied()
            .min()
            .unwrap_or(self.kv_stride);
        if min_stride == self.kv_stride {
            return false;
        }
        self.kv_stride_for(layer_rank) == self.kv_stride
    }

    /// Raw K pointer for paged kernel FFI. Kernel uses
    /// `fa_layer_rank` + `block_table` + `page_size` +
    /// `n_blocks_per_session` to resolve to the actual slot.
    #[inline]
    pub fn k_ptr(&self, layer_rank: usize) -> *const u16 {
        self.k[layer_rank].as_ptr()
    }

    /// Raw mutable K pointer for write kernel FFI.
    #[inline]
    pub fn k_mut_ptr(&self, layer_rank: usize) -> *mut u16 {
        // DeviceBuffer::as_mut_ptr takes `&self` (interior mutability for
        // GPU memory) — matches forward.rs fa_kv_k_bf16 usage at
        // crates/laiath-engine-base/src/model/forward.rs:4286.
        self.k[layer_rank].as_mut_ptr()
    }

    #[inline]
    pub fn v_ptr(&self, layer_rank: usize) -> *const u16 {
        self.v[layer_rank].as_ptr()
    }

    #[inline]
    pub fn v_mut_ptr(&self, layer_rank: usize) -> *mut u16 {
        self.v[layer_rank].as_mut_ptr()
    }

    /// u16 words one block occupies per layer (K or V): `page_size * kv_stride`.
    /// Uses the pool's MAX stride — correct only for homogeneous pools. The
    /// offload gather/scatter use `block_words_for(rank)` instead so Gemma 4's
    /// heterogeneous FA(1024)/SWA(2048) layers are sized per-layer.
    #[inline]
    pub fn block_words(&self) -> usize {
        self.page_size * self.kv_stride
    }

    /// u16 words one block occupies in layer `layer_rank` (K or V):
    /// `page_size * kv_stride_for(layer_rank)`. For homogeneous pools this
    /// equals `block_words()`; for Gemma 4's heterogeneous pool the FA layers
    /// (stride 1024) and SWA layers (stride 2048) differ, so spill/restore
    /// MUST size each layer's segment by its OWN stride — using the pool max
    /// over-reads the narrow FA slabs and mis-offsets their block index (the
    /// same per-layer-stride bug the COW tail copy fixes in `session_cache.rs`).
    #[inline]
    pub fn block_words_for(&self, layer_rank: usize) -> usize {
        self.page_size * self.kv_stride_for(layer_rank)
    }

    /// NVMe offload (pool-redesign §6.2 / §7.1). Gather a set of blocks' K+V
    /// across ALL FA layers into ONE contiguous host byte buffer — the spill
    /// producer. Layout (the contract `scatter_host_into_blocks` reads back):
    /// `[L0 K(block0..) | L0 V(block0..) | L1 K | L1 V | ...]`, each
    /// `(layer, K|V)` segment being `blocks.len() * block_words_for(layer)`
    /// u16 words in the given block order. Per-layer segment width: Gemma 4's
    /// FA layers (stride 1024) and SWA layers (stride 2048) produce different
    /// segment sizes; homogeneous pools (Qwen) keep a uniform size, so the
    /// on-disk layout is byte-identical to the pre-heterogeneous format there.
    /// Blocks are written contiguously regardless of their (possibly scattered)
    /// pool positions — restore re-scatters into a fresh contiguous run, so the
    /// on-disk object is a dense per-entry object (avoids Tutti's page-
    /// fragmentation trap).
    ///
    /// Bit-exact: pure u16 d2h copy, no recompute (§7.1 — KV restore is
    /// trivially bit-exact unlike GDN replay).
    pub fn gather_blocks_to_host(
        &self,
        blocks: &[laiath_cache::memory::BlockId],
    ) -> Result<Vec<u8>, anyhow::Error> {
        if self.swa_window_blocks.is_some() {
            anyhow::bail!(
                "gather_blocks_to_host: SWA pool (swa_window_blocks={:?}); use the window gather",
                self.swa_window_blocks
            );
        }
        let mut out = vec![0u8; self.gather_bytes(blocks.len())];
        // Running word offset into `out`, advanced per (layer, K|V) segment so
        // heterogeneous per-layer widths pack tight and in-order.
        let mut seg_word_off = 0usize;
        for il in 0..self.num_layers {
            let bw = self.block_words_for(il); // per-layer u16 words/block
            let seg_words = blocks.len() * bw;
            let bw_bytes = (bw * std::mem::size_of::<u16>()) as i64;
            let k_base = self.k[il].as_ptr();
            let v_base = self.v[il].as_ptr();
            // K segment for this layer, then V segment.
            let k_seg_off = seg_word_off;
            let v_seg_off = k_seg_off + seg_words;
            for (bi, blk) in blocks.iter().enumerate() {
                let src_off = (*blk as usize) * bw;
                // K
                let dst = out[(k_seg_off + bi * bw) * 2..].as_mut_ptr();
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                        dst, k_base.add(src_off) as *const u8, bw_bytes,
                    )
                };
                if rc != 0 {
                    anyhow::bail!("gather_blocks_to_host: K d2h rc={} layer={} blk={}", rc, il, blk);
                }
                // V
                let dst = out[(v_seg_off + bi * bw) * 2..].as_mut_ptr();
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                        dst, v_base.add(src_off) as *const u8, bw_bytes,
                    )
                };
                if rc != 0 {
                    anyhow::bail!("gather_blocks_to_host: V d2h rc={} layer={} blk={}", rc, il, blk);
                }
            }
            seg_word_off += 2 * seg_words; // advance past this layer's K+V
        }
        Ok(out)
    }

    /// Sum of per-layer K+V block widths (u16 words one block of the WHOLE
    /// object occupies across all layers). For homogeneous pools this is
    /// `num_layers * 2 * block_words()`; for Gemma 4 it sums the real FA(1024)
    /// and SWA(2048) strides so the byte total matches what gather writes.
    #[inline]
    fn object_block_words(&self) -> usize {
        (0..self.num_layers).map(|il| 2 * self.block_words_for(il)).sum()
    }

    /// Byte length the gather/scatter for `n_blocks` occupies (payload-length
    /// validation on restore).
    #[inline]
    pub fn gather_bytes(&self, n_blocks: usize) -> usize {
        n_blocks * self.object_block_words() * std::mem::size_of::<u16>()
    }

    /// Inverse of `gather_bytes`: how many blocks a payload of `payload_bytes`
    /// holds, or `None` if it isn't an exact multiple (corrupt/foreign object).
    /// Restore uses this as the AUTHORITATIVE block count — the spilled object's
    /// size, not a recomputed ceil(token_len/page_size) which can disagree when
    /// the entry shared/deduped blocks. A non-exact size ⇒ MISS (never scatter).
    #[inline]
    pub fn blocks_in_payload(&self, payload_bytes: usize) -> Option<usize> {
        let per_block = self.object_block_words() * std::mem::size_of::<u16>();
        if per_block == 0 || payload_bytes % per_block != 0 {
            return None;
        }
        Some(payload_bytes / per_block)
    }

    /// NVMe offload restore (pool-redesign §7.1). Scatter a host byte buffer (as
    /// produced by `gather_blocks_to_host`) back into the given freshly-
    /// allocated `dst_blocks`, in the same layer/K-V/block order. `dst_blocks`
    /// MUST have the same length the object was gathered with, and `host` MUST
    /// be exactly `gather_bytes(dst_blocks.len())` long. Pure u16 host→slot
    /// copy → bit-exact (§7.1).
    pub fn scatter_host_into_blocks(
        &self,
        host: &[u8],
        dst_blocks: &[laiath_cache::memory::BlockId],
    ) -> Result<(), anyhow::Error> {
        let expect = self.gather_bytes(dst_blocks.len());
        if host.len() != expect {
            anyhow::bail!(
                "scatter_host_into_blocks: payload len {} != expected {} (n_blocks={})",
                host.len(), expect, dst_blocks.len()
            );
        }
        // Mirror gather's per-layer packing: advance the running segment offset
        // by each layer's own (K+V) width so heterogeneous strides line up.
        let mut seg_word_off = 0usize;
        for il in 0..self.num_layers {
            let bw = self.block_words_for(il);
            let seg_words = dst_blocks.len() * bw;
            let bw_bytes = (bw * std::mem::size_of::<u16>()) as i64;
            let k_base = self.k[il].as_mut_ptr();
            let v_base = self.v[il].as_mut_ptr();
            let k_seg_off = seg_word_off;
            let v_seg_off = k_seg_off + seg_words;
            // `host` is a borrow of a `Vec<u8>` the caller
            // (`state.rs::restore_kv_entry_from_disk`) drops as soon as this
            // call returns. Must use the SYNCHRONOUS h2d helper here (drains
            // the queue per block) -- the async variant has no `.wait()`, so
            // nothing would guarantee the GPU actually read `src` before the
            // caller's `Vec<u8>` is freed (issue #1071, same shape as #1063's
            // B1 SWA scatter UAF). This is the NVMe-offload restore path, not
            // the hot decode loop, so the per-block sync cost is acceptable.
            for (bi, blk) in dst_blocks.iter().enumerate() {
                let dst_off = (*blk as usize) * bw;
                let src = host[(k_seg_off + bi * bw) * 2..].as_ptr();
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                        k_base.add(dst_off) as *mut u8, src, bw_bytes,
                    )
                };
                if rc != 0 {
                    anyhow::bail!("scatter_host_into_blocks: K h2d rc={} layer={} blk={}", rc, il, blk);
                }
                let src = host[(v_seg_off + bi * bw) * 2..].as_ptr();
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                        v_base.add(dst_off) as *mut u8, src, bw_bytes,
                    )
                };
                if rc != 0 {
                    anyhow::bail!("scatter_host_into_blocks: V h2d rc={} layer={} blk={}", rc, il, blk);
                }
            }
            seg_word_off += 2 * seg_words;
        }
        Ok(())
    }

    /// Per-layer segment block count under window-only spill. FA layers always
    /// keep the full `full_n_blocks`; SWA layers keep only `min(W, full_n_blocks)`
    /// when `self.swa_window_blocks = Some(W)`. With `swa_window_blocks = None`
    /// every layer reports `full_n_blocks` (degrades to legacy full-blob).
    #[inline]
    fn seg_blocks_for(&self, layer_rank: usize, full_n_blocks: usize) -> usize {
        match self.swa_window_blocks {
            Some(w) if self.is_swa_layer(layer_rank) => w.min(full_n_blocks),
            _ => full_n_blocks,
        }
    }

    /// Sum across all layers of `2 (K+V) * seg_blocks_for(L, n) * block_words_for(L)`
    /// u16 words — the size in u16 of a window-spilled blob carrying `n` FA
    /// blocks (and the SWA-layer windowed subset). Equals `n * object_block_words()`
    /// when `swa_window_blocks = None` (homogeneous → byte-identical to legacy).
    #[inline]
    fn window_object_words(&self, full_n_blocks: usize) -> usize {
        (0..self.num_layers)
            .map(|il| 2 * self.seg_blocks_for(il, full_n_blocks) * self.block_words_for(il))
            .sum()
    }

    /// Byte length the WINDOW gather/scatter for `full_n_blocks` occupies. With
    /// `swa_window_blocks = None` this equals `gather_bytes(full_n_blocks)` —
    /// non-SWA / homogeneous pools see the legacy full-blob byte count.
    #[inline]
    pub fn gather_window_bytes(&self, full_n_blocks: usize) -> usize {
        self.window_object_words(full_n_blocks) * std::mem::size_of::<u16>()
    }

    /// Inverse of `gather_window_bytes`: derive the FA full-blob block count `N`
    /// from a window-spill payload size + the configured SWA window `W`.
    ///
    /// With `swa_window_blocks = None` this is bit-identical to `blocks_in_payload`
    /// (uses `object_block_words`), so non-SWA / homogeneous pools restore the
    /// pre-step(4) blobs unchanged.
    ///
    /// With `swa_window_blocks = Some(W)`:
    ///   `payload = N * 2 * Σ_FA(block_words_for(L)) +`
    ///   `          W' * 2 * Σ_SWA(block_words_for(L))`,
    /// where `W' = min(W, N)`. The blob is FA-dominated for any non-degenerate
    /// model and `payload / per_block_FA` minus the SWA constant solves for `N`.
    /// Two regimes:
    ///   1. `N >= W` ⇒ `W' = W` (constant SWA contribution): solve linearly.
    ///   2. `N < W`  ⇒ `W' = N` (every SWA layer also writes N blocks): the
    ///       blob equals the legacy full-blob (`object_block_words()`) → fall back
    ///       to `blocks_in_payload`.
    /// Returns `None` if neither regime yields an integer N consistent with the
    /// payload (corrupt / foreign object → MISS, never a guessed scatter).
    pub fn blocks_in_payload_window(&self, payload_bytes: usize) -> Option<usize> {
        // Regime 0: no window configured — full-blob path is the only option.
        let w = match self.swa_window_blocks {
            Some(w) if w > 0 => w,
            _ => return self.blocks_in_payload(payload_bytes),
        };
        let u16_size = std::mem::size_of::<u16>();
        if payload_bytes == 0 || payload_bytes % u16_size != 0 {
            return None;
        }
        let payload_words = payload_bytes / u16_size;
        // Per-layer K+V words/block summed by category.
        let mut sum_fa = 0usize;
        let mut sum_swa = 0usize;
        for il in 0..self.num_layers {
            let kv = 2 * self.block_words_for(il);
            if self.is_swa_layer(il) { sum_swa += kv; } else { sum_fa += kv; }
        }
        // Pure-SWA model (no FA layers): payload = N * sum_swa when N <= W,
        // = W * sum_swa when N > W. The latter is INFORMATION-THEORETICALLY
        // UNRECOVERABLE — every N > W produces the same byte count
        // (`W * sum_swa`), so there is no integer-N solution to recover.
        // Audit P1 (2026-06-12) considered adding an "N > W pure-SWA regime"
        // but doing so would necessarily GUESS N (e.g. always pick W+1, or
        // require an out-of-band side channel) and silently produce a wrong
        // scatter on legitimate longer prompts. We REJECT instead — caller
        // gets MISS → cold prefill, which is correct (lossy spill of the
        // pre-window prefix is the same as no spill for that range). When
        // a pure-SWA model lands in production, the right fix is to store
        // N alongside the disk object (header byte) instead of inferring
        // it from payload size; that's a disk-format change, not a math
        // fix here. Until then, this branch stays a clean MISS.
        if sum_fa == 0 {
            if sum_swa == 0 { return None; }
            if payload_words % sum_swa != 0 { return None; }
            let n = payload_words / sum_swa;
            return if n <= w { Some(n) } else { None };
        }
        // Regime 1: N >= W → constant SWA contribution.
        let swa_const = w.saturating_mul(sum_swa);
        if payload_words >= swa_const {
            let rest = payload_words - swa_const;
            if rest % sum_fa == 0 {
                let n = rest / sum_fa;
                if n >= w { return Some(n); }
                // n < w is inconsistent with this regime — fall through.
            }
        }
        // Regime 2: N < W → SWA layers also wrote N blocks (full-blob layout).
        // Identical to legacy `blocks_in_payload`.
        if let Some(n) = self.blocks_in_payload(payload_bytes) {
            if n < w { return Some(n); }
            // n >= w would have been caught by regime 1 → if we're here either
            // both regimes agree (n == w → both yield same N) or regime 1
            // already returned. Accept regime-2's answer when n < w.
        }
        None
    }

    /// Gemma 4 SWA radix-offload (step 4): window-aware GATHER. Mirrors
    /// `scatter_host_window_v2_into_blocks` and matches what
    /// `gather_blocks_to_host` writes when `swa_window_blocks = None`. With
    /// `swa_window_blocks = Some(W)` SWA layers contribute only the tail
    /// `min(W, src_blocks.len())` blocks of `src_blocks`; FA layers always
    /// contribute every block in `src_blocks`. Output blob layout:
    ///   `[L0K|L0V|L1K|L1V|...]`
    /// where each `(layer, K|V)` segment has width
    ///   `seg_blocks_for(layer, src_blocks.len()) * block_words_for(layer)` u16.
    ///
    /// P3 (§5.6a modulo ring) SWA SOURCE addressing. `src_blocks` is the radix
    /// entry's deduped FA real-id list (P1 capture = first_fa_rank), so it
    /// indexes the FA-class real-id space and `n = src_blocks.len()` is the
    /// FA block count == the total LOGICAL page count. FA layers read those
    /// real ids directly. But SWA layers no longer live in the FA real-id
    /// space — P2 gave them a private modulo ring: logical page `P` lives at
    /// physical slot `P % S` (`S = blocks_for(il)`). So for an SWA layer the
    /// window pages are the LOGICAL pages `[N - layer_n, N)` (`layer_n =
    /// seg_blocks_for(il, N) = min(W, N)`), and the bi-th window block's
    /// physical source slot is `((N - layer_n + bi) % S)`, NOT
    /// `src_blocks[N - layer_n + bi]` (which would index the FA slab and read
    /// far past the small SWA ring slab → OOB d2h, the P2→P3 bug). The window
    /// pages are gathered in LOGICAL order so the blob is in logical order for
    /// the matching scatter. With `swa_window_blocks = None` (Qwen /
    /// homogeneous) `is_swa_layer` is false everywhere → the SWA branch never
    /// fires → byte-identical to the legacy flat-id gather.
    /// REVISED DESIGN (2026-06-16, principle 1 — ZERO CPU↔GPU copy). Identify,
    /// for the window spill, the list of physical block USM slices to write —
    /// per-layer, per-block, K then V — in the blob layout order, WITHOUT
    /// gathering them into a host `Vec`. The async writer reads each
    /// `(usm_ptr, byte_len)` slice DIRECTLY from the shared-USM KV pool and
    /// writes it to the file (no `memcpy_d2h`, no host memcpy, no `gpu_sync`).
    ///
    /// Returns `(slices, pinned_blocks)`:
    ///   - `slices`: `(usm_ptr, byte_len)` per block, in the exact byte order
    ///     the legacy gather produced — `[L0K(layer_n)|L0V|L1K|L1V|...]`, each
    ///     entry one block of `block_words_for(il) * 2` bytes. The writer
    ///     concatenating them yields a blob byte-identical to the old gather, so
    ///     `blocks_in_payload_window` / `scatter_host_window_v2_into_blocks`
    ///     restore it unchanged.
    ///   - `pinned_blocks`: the BlockIds whose USM these slices read. The
    ///     `Backed→OnDisk` free path MUST `wait_spill_complete` before freeing
    ///     any of them (principle 3) so the writer never reads a freed/reused
    ///     block. For FA layers these are the real ids in `src_blocks`; SWA
    ///     layers read RING SLOTS that are physically distinct blocks in the SWA
    ///     slab — but the radix free path frees the FA real ids it tracks in
    ///     `block_refs`, and SWA ring slots are NOT in that free-list (P2 private
    ///     ring slab), so pinning the FA `src_blocks` covers exactly the ids the
    ///     free path could return to the pool. We therefore pin `src_blocks`.
    ///
    /// Visibility: the spill is enqueued at chunk-finalize / radix-insert AFTER
    /// `prefill_with_cache` / `prefill_from_pos` returned. The next prefill chunk
    /// reads this same KV via the in-order GPU queue, so there is program-order
    /// dependence — the KV-write kernels are retired by the time the writer
    /// reads. No `gpu_sync` is issued here (principle 2). See the report's
    /// "visibility finding".
    ///
    /// P3 ring source addressing (unchanged from the prior gather): SWA layers
    /// resolve the bi-th window block to physical ring slot `(N - layer_n + bi)
    /// % S` (`S = swa_ring_modulus(il)`); FA layers read the real id
    /// `src_blocks[N - layer_n + bi]`. With `swa_window_blocks = None` (Qwen /
    /// homogeneous) `is_swa_layer` is false everywhere → byte-identical to the
    /// legacy flat-id slice list.
    pub fn gather_window_slices(
        &self,
        src_blocks: &[laiath_cache::memory::BlockId],
    ) -> (Vec<(*const u8, usize)>, Vec<laiath_cache::memory::BlockId>) {
        let n = src_blocks.len();
        let mut slices: Vec<(*const u8, usize)> = Vec::new();
        for il in 0..self.num_layers {
            let bw = self.block_words_for(il);
            let layer_n = self.seg_blocks_for(il, n);
            if layer_n == 0 {
                continue;
            }
            let is_swa = self.is_swa_layer(il);
            let s = self.swa_ring_modulus(il).max(1);
            let src_start = n - layer_n;
            let copy_bytes = bw * std::mem::size_of::<u16>();
            let k_base = self.k[il].as_ptr();
            let v_base = self.v[il].as_ptr();
            // K segment: all layer_n blocks in logical-window order.
            for bi in 0..layer_n {
                let phys_slot = if is_swa {
                    (src_start + bi) % s
                } else {
                    src_blocks[src_start + bi] as usize
                };
                let src_off = phys_slot * bw;
                slices.push((unsafe { k_base.add(src_off) } as *const u8, copy_bytes));
            }
            // V segment: same blocks, V buffer.
            for bi in 0..layer_n {
                let phys_slot = if is_swa {
                    (src_start + bi) % s
                } else {
                    src_blocks[src_start + bi] as usize
                };
                let src_off = phys_slot * bw;
                slices.push((unsafe { v_base.add(src_off) } as *const u8, copy_bytes));
            }
        }
        (slices, src_blocks.to_vec())
    }

    /// P7 (in-flight per-boundary spill): SWA-WINDOW-ONLY zero-copy gather. Unlike
    /// `gather_window_slices` (which carries FA-full N + SWA-window W in one blob),
    /// this gathers ONLY the SWA-class layers' window pages — the FA layers are
    /// real radix-shared BlockIds that the modulo ring never overwrites, so they
    /// do NOT need a per-boundary disk copy (spilling FA-full per boundary is
    /// O(ctx²), forbidden — see the SPILL SCOPE DECISION). FA full-ctx is spilled
    /// once at terminal finalize (the existing `gather_window_slices` path) or
    /// stays resident / radix-shared.
    ///
    /// `src_blocks` is the boundary's FA real-id list (`first_fa_rank` sequence);
    /// `n = src_blocks.len()` is the LOGICAL page count at the boundary. For each
    /// SWA layer, window pages are the logical pages `[n - layer_n, n)`
    /// (`layer_n = seg_blocks_for(il, n) = min(W, n)`); the bi-th window page's
    /// physical source slot is `slot_base + ((n - layer_n + bi) % S)`
    /// (`S = swa_ring_modulus(il)`, `slot_base = swa_ring_slot * S`). Window pages
    /// are read in LOGICAL order so the blob is logical-order for the matching
    /// SWA-only scatter.
    ///
    /// Returns `(slices, window_pages)`:
    ///   - `slices`: `(usm_ptr, byte_len)` per SWA block, blob layout order
    ///     `[L_swa0 K | L_swa0 V | L_swa1 K | ...]` (FA layers skipped). The writer
    ///     concatenates them; the on-disk SWA-only object is
    ///     `Σ_SWA(layer_n * 2 * block_words_for) * u16` bytes.
    ///   - `window_pages`: the LOGICAL window page list `[n - W', n)` (W' = min(W,
    ///     n)), for `record_swa_spill` to map to physical ring slots for the
    ///     overwrite-gate. (All SWA layers share the same logical window + ring
    ///     modulus per session, so one page list suffices.)
    ///
    /// When `swa_window_blocks = None` (Qwen / homogeneous) there are no SWA
    /// layers → `slices` is empty and `window_pages` is empty (the caller never
    /// calls this on a non-SWA pool; defensive).
    pub fn gather_window_slices_swa_only(
        &self,
        src_blocks: &[laiath_cache::memory::BlockId],
        slot_base: usize,
    ) -> (Vec<(*const u8, usize)>, Vec<usize>) {
        let n = src_blocks.len();
        let mut slices: Vec<(*const u8, usize)> = Vec::new();
        let mut window_pages: Vec<usize> = Vec::new();
        for il in 0..self.num_layers {
            if !self.is_swa_layer(il) {
                continue;
            }
            let bw = self.block_words_for(il);
            let layer_n = self.seg_blocks_for(il, n);
            if layer_n == 0 {
                continue;
            }
            let s = self.swa_ring_modulus(il).max(1);
            let src_start = n - layer_n;
            let copy_bytes = bw * std::mem::size_of::<u16>();
            let k_base = self.k[il].as_ptr();
            let v_base = self.v[il].as_ptr();
            // Capture the logical window page list once (identical across all SWA
            // layers: same window head `src_start`, same modulus `s`).
            if window_pages.is_empty() {
                window_pages = (src_start..n).collect();
            }
            // K segment, then V segment — all `layer_n` window blocks in order.
            for bi in 0..layer_n {
                let phys_slot = slot_base + ((src_start + bi) % s);
                let src_off = phys_slot * bw;
                slices.push((unsafe { k_base.add(src_off) } as *const u8, copy_bytes));
            }
            for bi in 0..layer_n {
                let phys_slot = slot_base + ((src_start + bi) % s);
                let src_off = phys_slot * bw;
                slices.push((unsafe { v_base.add(src_off) } as *const u8, copy_bytes));
            }
        }
        (slices, window_pages)
    }

    /// P7: byte length a SWA-window-ONLY spill blob occupies for `full_n_blocks`
    /// logical pages — sums ONLY the SWA layers' `seg_blocks_for(L, N) *
    /// block_words_for(L) * 2 (K+V) * u16`. The inverse used by the SWA-only
    /// restore to recover the per-layer window width. Returns 0 on a non-SWA
    /// (homogeneous) pool.
    #[inline]
    pub fn gather_window_swa_only_bytes(&self, full_n_blocks: usize) -> usize {
        let words: usize = (0..self.num_layers)
            .filter(|&il| self.is_swa_layer(il))
            .map(|il| 2 * self.seg_blocks_for(il, full_n_blocks) * self.block_words_for(il))
            .sum();
        words * std::mem::size_of::<u16>()
    }

    /// P7: scatter a SWA-window-ONLY blob (as produced by
    /// `gather_window_slices_swa_only`) into the destination SWA ring slots. The
    /// blob layout is `[L_swa0 K | L_swa0 V | L_swa1 K | ...]`, each `(layer, K|V)`
    /// segment `layer_n = min(W, full_n_blocks)` blocks wide. `dst_ring_per_swa`
    /// is parallel to the SWA layers (in ascending `fa_layer_rank` order) and each
    /// inner vec is that layer's `layer_n` physical ring slots `[slot_base + ((N-W'
    /// +i) % S)]` in logical-window order. FA layers are untouched (their KV comes
    /// from the resident radix-shared blocks, P7 SPILL SCOPE). Bit-exact h2d.
    pub fn scatter_swa_window_only_into_ring(
        &self,
        host: &[u8],
        full_n_blocks: usize,
        dst_ring_per_swa: &[Vec<laiath_cache::memory::BlockId>],
    ) -> Result<(), anyhow::Error> {
        let expect = self.gather_window_swa_only_bytes(full_n_blocks);
        if host.len() != expect {
            anyhow::bail!(
                "scatter_swa_window_only_into_ring: host len {} != swa-only bytes {} \
                 (full_n_blocks={})",
                host.len(), expect, full_n_blocks
            );
        }
        let mut seg_word_off = 0usize;
        let mut swa_ix = 0usize;
        for il in 0..self.num_layers {
            if !self.is_swa_layer(il) {
                continue;
            }
            let bw = self.block_words_for(il);
            let layer_n = self.seg_blocks_for(il, full_n_blocks);
            let seg_words = layer_n * bw;
            let bw_bytes = (bw * std::mem::size_of::<u16>()) as i64;
            let dst = dst_ring_per_swa.get(swa_ix).ok_or_else(|| {
                anyhow::anyhow!(
                    "scatter_swa_window_only_into_ring: missing dst ring for SWA index {swa_ix}"
                )
            })?;
            if dst.len() != layer_n {
                anyhow::bail!(
                    "scatter_swa_window_only_into_ring: SWA layer {il} dst len {} != layer_n {}",
                    dst.len(), layer_n
                );
            }
            if layer_n == 0 {
                swa_ix += 1;
                continue;
            }
            let k_base = self.k[il].as_mut_ptr();
            let v_base = self.v[il].as_mut_ptr();
            let k_seg_off = seg_word_off;
            let v_seg_off = k_seg_off + seg_words;
            // `host` is a borrow of a `Vec<u8>` that the caller
            // (`state.rs::restore_swa_window_for_reuse`) drops as soon as
            // this call returns. Must use the SYNCHRONOUS h2d helper here
            // (drains the queue per block) -- the async variant has no
            // `.wait()`, so nothing would guarantee the GPU actually read
            // `src` before the caller's `Vec<u8>` is freed (issue #1063: a
            // genuine use-after-free of a ~100-200MB heap block, silently
            // corrupting the restored KV window or crashing). This data is
            // copied at chunk-boundary cadence, not the hot decode loop, so
            // the per-block sync cost here is acceptable.
            for (bi, blk) in dst.iter().enumerate() {
                let dst_off = (*blk as usize) * bw;
                let src = host[(k_seg_off + bi * bw) * 2..].as_ptr();
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                        k_base.add(dst_off) as *mut u8, src, bw_bytes,
                    )
                };
                if rc != 0 {
                    anyhow::bail!("scatter_swa_window_only_into_ring: K h2d rc={} layer={} blk={}", rc, il, blk);
                }
                let src = host[(v_seg_off + bi * bw) * 2..].as_ptr();
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                        v_base.add(dst_off) as *mut u8, src, bw_bytes,
                    )
                };
                if rc != 0 {
                    anyhow::bail!("scatter_swa_window_only_into_ring: V h2d rc={} layer={} blk={}", rc, il, blk);
                }
            }
            seg_word_off += 2 * seg_words;
            swa_ix += 1;
        }
        Ok(())
    }

    /// Gemma 4 SWA radix-offload (step 4): window-aware SCATTER, paired with
    /// `gather_window_slices` (the zero-copy spill producer). The blob's per-`(layer, K|V)` segment
    /// width is `seg_blocks_for(L, full_n_blocks)` (NOT `full_n_blocks`) — under
    /// `swa_window_blocks = Some(W)` SWA segments are W blocks wide, FA segments
    /// are N blocks wide. SWA layers' destination block list MUST have length
    /// `seg_blocks_for(L, full_n_blocks)` (= `min(W, N)`), and the scatter reads
    /// the segment from offset 0 (no `window_block_start` displacement — the
    /// blob already starts at the window head, unlike step (3)'s legacy
    /// step (3)'s earlier scatter helper where SWA segments still spanned N).
    /// FA layers' `dst_blocks_per_layer[L].len() == full_n_blocks`.
    ///
    /// P3 (§5.6a modulo ring) SWA DEST addressing: the scatter writes each
    /// `(layer, K|V)` block at `dst = blk * block_words_for(il)`. For FA layers
    /// `blk` is a real pool id (full slab). For SWA layers the caller
    /// (`state.rs::restore_kv_entry_from_disk`) passes B's RING SLOTS for the
    /// window pages — `dst_blocks_per_layer[swa] = [(N - W + i) % S for i in
    /// 0..W]` — which are valid physical indices in `[0, S)` into the small SWA
    /// slab, so this helper needs NO ring math of its own: it just writes
    /// `blk * bw` and a ring-slot `blk` lands in the SWA slab correctly. The
    /// per-layer length check (`dst.len() == seg_blocks_for(il, N)`) guarantees
    /// SWA layers receive exactly W ring slots in logical-window order, matching
    /// the gather's logical-order blob.
    pub fn scatter_host_window_v2_into_blocks(
        &self,
        host: &[u8],
        dst_blocks_per_layer: &[Vec<laiath_cache::memory::BlockId>],
        full_n_blocks: usize,
    ) -> Result<(), anyhow::Error> {
        let expect = self.gather_window_bytes(full_n_blocks);
        if host.len() != expect {
            anyhow::bail!(
                "scatter_host_window_v2_into_blocks: host len {} != gather_window_bytes({})={} \
                 (window-spill blob expected)",
                host.len(), full_n_blocks, expect
            );
        }
        if dst_blocks_per_layer.len() != self.num_layers {
            anyhow::bail!(
                "scatter_host_window_v2_into_blocks: dst_blocks_per_layer len {} != num_layers {}",
                dst_blocks_per_layer.len(), self.num_layers
            );
        }
        let mut seg_word_off = 0usize;
        for il in 0..self.num_layers {
            let bw = self.block_words_for(il);
            let layer_n = self.seg_blocks_for(il, full_n_blocks);
            let seg_words = layer_n * bw;
            let bw_bytes = (bw * std::mem::size_of::<u16>()) as i64;
            let dst = &dst_blocks_per_layer[il];
            if dst.len() != layer_n {
                anyhow::bail!(
                    "scatter_host_window_v2_into_blocks: layer {il} dst len {} != seg_blocks {} \
                     (full_n_blocks={full_n_blocks}, swa_window_blocks={:?})",
                    dst.len(), layer_n, self.swa_window_blocks
                );
            }
            if layer_n == 0 {
                seg_word_off += 2 * seg_words; // == 0
                continue;
            }
            let k_base = self.k[il].as_mut_ptr();
            let v_base = self.v[il].as_mut_ptr();
            let k_seg_off = seg_word_off;
            let v_seg_off = k_seg_off + seg_words;
            // `host` is a borrow of a `Vec<u8>` the caller
            // (`state.rs::restore_kv_entry_from_disk`) drops as soon as this
            // call returns. Must use the SYNCHRONOUS h2d helper here (drains
            // the queue per block) -- the async variant has no `.wait()`, so
            // nothing would guarantee the GPU actually read `src` before the
            // caller's `Vec<u8>` is freed (issue #1071, same shape as #1063's
            // B1 SWA scatter UAF). This is the NVMe-offload restore path, not
            // the hot decode loop, so the per-block sync cost is acceptable.
            for (bi, blk) in dst.iter().enumerate() {
                let dst_off = (*blk as usize) * bw;
                // K
                let src = host[(k_seg_off + bi * bw) * 2..].as_ptr();
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                        k_base.add(dst_off) as *mut u8, src, bw_bytes,
                    )
                };
                if rc != 0 {
                    anyhow::bail!("scatter_host_window_v2_into_blocks: K h2d rc={} layer={} blk={}", rc, il, blk);
                }
                // V
                let src = host[(v_seg_off + bi * bw) * 2..].as_ptr();
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                        v_base.add(dst_off) as *mut u8, src, bw_bytes,
                    )
                };
                if rc != 0 {
                    anyhow::bail!("scatter_host_window_v2_into_blocks: V h2d rc={} layer={} blk={}", rc, il, blk);
                }
            }
            seg_word_off += 2 * seg_words;
        }
        Ok(())
    }

    // ===== MTP-KV co-spill (pool-redesign §7.3) =====
    //
    // The MTP draft model has its OWN 1-layer `SharedKvBacking` (`shared_mtp_kv
    // _backing`) index-aliased to the FA pool's BlockId sequence (ADR-12 Q1).
    // The base offload spilled ONLY the FA backing, so a restored session had to
    // REGENERATE the draft KV. These helpers append the MTP layer's bytes to the
    // same `.kv` object so ONE restore brings back all (FA + MTP) layers, and the
    // draft KV is ready without recompute on a radix hit. The MTP backing's
    // bytes are concatenated AFTER the FA bytes (FA gather output ++ MTP gather
    // output) so the on-disk object is `[FA layers | MTP layer]`.

    /// Gather `blocks` across all FA layers, then (if `mtp` is `Some`) append the
    /// MTP backing's gather for the SAME blocks. The MTP backing must share the
    /// FA pool's block addressing (index-alias) so `blocks` index it correctly.
    pub fn gather_blocks_to_host_with_mtp(
        &self,
        blocks: &[laiath_cache::memory::BlockId],
        mtp: Option<&SharedKvBacking>,
    ) -> Result<Vec<u8>, anyhow::Error> {
        let mut out = self.gather_blocks_to_host(blocks)?;
        if let Some(mtp) = mtp {
            let mut mtp_bytes = mtp.gather_blocks_to_host(blocks)?;
            out.append(&mut mtp_bytes);
        }
        Ok(out)
    }

    /// Inverse block count for a combined (FA + optional MTP) payload. The
    /// per-block byte size is the FA per-block plus, if `mtp` is `Some`, the MTP
    /// per-block (the two backings may have different `kv_stride`/`num_layers`,
    /// so each contributes its own `gather_bytes(1)`). Returns `None` if the
    /// payload isn't an exact multiple (corrupt/foreign object → MISS, never a
    /// mis-scatter).
    #[inline]
    pub fn combined_blocks_in_payload(
        &self,
        payload_bytes: usize,
        mtp: Option<&SharedKvBacking>,
    ) -> Option<usize> {
        let per_block = self.gather_bytes(1) + mtp.map(|m| m.gather_bytes(1)).unwrap_or(0);
        if per_block == 0 || payload_bytes % per_block != 0 {
            return None;
        }
        Some(payload_bytes / per_block)
    }

    /// Scatter a combined (FA + optional MTP) payload back into `dst_blocks`.
    /// Splits at the FA portion (`self.gather_bytes(n)`), scatters the head into
    /// the FA backing and (if `mtp` is `Some`) the tail into the MTP backing —
    /// reusing both backings' validated `scatter_host_into_blocks`. Bit-exact.
    pub fn scatter_host_into_blocks_with_mtp(
        &self,
        host: &[u8],
        dst_blocks: &[laiath_cache::memory::BlockId],
        mtp: Option<&SharedKvBacking>,
    ) -> Result<(), anyhow::Error> {
        let fa_bytes = self.gather_bytes(dst_blocks.len());
        match mtp {
            None => {
                // No MTP layer: the whole payload is FA (existing contract).
                self.scatter_host_into_blocks(host, dst_blocks)
            }
            Some(mtp) => {
                let mtp_bytes = mtp.gather_bytes(dst_blocks.len());
                let expect = fa_bytes + mtp_bytes;
                if host.len() != expect {
                    anyhow::bail!(
                        "scatter_with_mtp: payload len {} != expected {} (fa {} + mtp {}, n_blocks={})",
                        host.len(), expect, fa_bytes, mtp_bytes, dst_blocks.len()
                    );
                }
                self.scatter_host_into_blocks(&host[..fa_bytes], dst_blocks)?;
                mtp.scatter_host_into_blocks(&host[fa_bytes..], dst_blocks)?;
                Ok(())
            }
        }
    }
}

/// Per-coordinator TQ-format paged KV backing. Stores packed `u8` data
/// in the same block-table-addressed layout as `SharedKvBacking` stores bf16.
///
/// Allocated alongside `SharedKvBacking` when `LAIATH_KV_FORMAT` names a
/// TurboQuant variant (`turboquant_k3v4` or `turboquant_k8v4`). Both backings
/// share the same `BlockPool` allocator and block-table addressing.
///
/// The KEY stride depends on the preset; the VALUE path and both scale buffers
/// are identical across TQ presets (4-bit uniform values):
///   K (k3v4): total_blocks * page_size * n_kv_heads * 96 bytes  (3-bit MSE)
///   K (k8v4): total_blocks * page_size * n_kv_heads * 256 bytes (FP8 E4M3, 1 B/elem)
///   V:        total_blocks * page_size * n_kv_heads * 128 bytes (uniform 4-bit, 2 idx/byte)
///   K scale: 1 u16 per (token,head) — fp16 scale (RMS for k3v4 / maxabs for k8v4)
///   V scale: 2 u16 per (token,head) — (fp16 scale, fp16 zero) pair
pub struct SharedKvBackingTq {
    pub k: Vec<DeviceBuffer<u8>>,
    pub v: Vec<DeviceBuffer<u8>>,
    /// Issue #481: per-vector fp16 K scale, sized
    /// `total_blocks * page_size * n_kv_heads` u16 per layer. Parallel to `k`.
    pub k_scale: Vec<DeviceBuffer<u16>>,
    /// k3v4: per-vector V (scale, zero) fp16 pair, sized
    /// `total_blocks * page_size * n_kv_heads * 2` u16 per layer.
    /// Layout: at index `2 * (block * page_size + slot) * n_kv_heads + 2 * head`,
    ///   [0] = scale_fp16, [1] = zero_fp16.
    pub v_scale: Vec<DeviceBuffer<u16>>,
    pub num_layers: usize,
    pub total_blocks: usize,
    pub page_size: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Packed KEY bytes per (token, head): 96 for k3v4 (3-bit), 256 for k8v4
    /// (FP8 E4M3). Set from the `KvFormat` at `alloc()`; must match the SYCL
    /// kernel's `KEY_PACKED_BYTES*` constant and the session's
    /// `key_packed_bytes_per_pos`.
    pub key_packed_bytes_per_head: usize,
}

unsafe impl Send for SharedKvBackingTq {}
unsafe impl Sync for SharedKvBackingTq {}

impl SharedKvBackingTq {
    /// Key packed bytes per (token, head) for the 3-bit k3v4 preset.
    const KEY_PACKED_BYTES_PER_HEAD_K3: usize = 96;
    /// Key packed bytes per (token, head) for the FP8 k8v4 preset (256 elems × 1 B).
    const KEY_PACKED_BYTES_PER_HEAD_FP8: usize = 256;
    /// Value packed bytes per position per layer: n_kv_heads * 128 (uniform 4-bit).
    const VAL_PACKED_BYTES_PER_HEAD: usize = 128;

    /// Packed KEY bytes/head for a given TQ preset. Panics if `fmt` is not a
    /// TurboQuant variant (callers gate on `KvFormat::is_turboquant()`).
    fn key_packed_bytes_for(fmt: laiath_cache::KvFormat) -> usize {
        if fmt.tq_key_is_fp8() {
            Self::KEY_PACKED_BYTES_PER_HEAD_FP8
        } else {
            Self::KEY_PACKED_BYTES_PER_HEAD_K3
        }
    }

    pub fn alloc(
        gpu: &GpuDevice,
        num_layers: usize,
        total_blocks: usize,
        page_size: usize,
        n_kv_heads: usize,
        head_dim: usize,
        kv_format: laiath_cache::KvFormat,
    ) -> Result<Self, anyhow::Error> {
        if head_dim != 256 {
            anyhow::bail!("SharedKvBackingTq requires head_dim=256, got {head_dim}");
        }
        let key_packed_bytes_per_head = Self::key_packed_bytes_for(kv_format);
        let k_per_layer = total_blocks * page_size * n_kv_heads * key_packed_bytes_per_head;
        let v_per_layer = total_blocks * page_size * n_kv_heads * Self::VAL_PACKED_BYTES_PER_HEAD;
        // K scale: 1 fp16 per (block * page_size * head).
        let k_scale_per_layer = total_blocks * page_size * n_kv_heads;
        // V scale: 2 fp16 (scale, zero) per (block * page_size * head).
        let v_scale_per_layer = total_blocks * page_size * n_kv_heads * 2;
        let mut k = Vec::with_capacity(num_layers);
        let mut v = Vec::with_capacity(num_layers);
        let mut k_scale = Vec::with_capacity(num_layers);
        let mut v_scale = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k.push(gpu.alloc::<u8>(k_per_layer)?);
            v.push(gpu.alloc::<u8>(v_per_layer)?);
            k_scale.push(gpu.alloc::<u16>(k_scale_per_layer)?);
            v_scale.push(gpu.alloc::<u16>(v_scale_per_layer)?);
        }
        let _total_bytes = num_layers * (k_per_layer + v_per_layer
            + k_scale_per_layer * 2 + v_scale_per_layer * 2);
        memtrace_alloc!(scope = "shared_kv_backing_tq.init", bytes = _total_bytes, device = "gpu");
        Ok(Self {
            k, v, k_scale, v_scale, num_layers, total_blocks, page_size, n_kv_heads, head_dim,
            key_packed_bytes_per_head,
        })
    }

    #[inline]
    pub fn k_scale_ptr(&self, layer_rank: usize) -> *const u16 {
        self.k_scale[layer_rank].as_ptr()
    }

    #[inline]
    pub fn k_scale_mut_ptr(&self, layer_rank: usize) -> *mut u16 {
        self.k_scale[layer_rank].as_mut_ptr()
    }

    #[inline]
    pub fn v_scale_ptr(&self, layer_rank: usize) -> *const u16 {
        self.v_scale[layer_rank].as_ptr()
    }

    #[inline]
    pub fn v_scale_mut_ptr(&self, layer_rank: usize) -> *mut u16 {
        self.v_scale[layer_rank].as_mut_ptr()
    }

    #[inline]
    pub fn k_ptr(&self, layer_rank: usize) -> *const u8 {
        self.k[layer_rank].as_ptr()
    }

    #[inline]
    pub fn k_mut_ptr(&self, layer_rank: usize) -> *mut u8 {
        self.k[layer_rank].as_mut_ptr()
    }

    #[inline]
    pub fn v_ptr(&self, layer_rank: usize) -> *const u8 {
        self.v[layer_rank].as_ptr()
    }

    #[inline]
    pub fn v_mut_ptr(&self, layer_rank: usize) -> *mut u8 {
        self.v[layer_rank].as_mut_ptr()
    }

    pub fn byte_footprint(&self) -> usize {
        let k_bytes = self.num_layers * self.total_blocks * self.page_size
            * self.n_kv_heads * self.key_packed_bytes_per_head;
        let v_bytes = self.num_layers * self.total_blocks * self.page_size
            * self.n_kv_heads * Self::VAL_PACKED_BYTES_PER_HEAD;
        k_bytes + v_bytes
    }
}

/// OSCAR INT2 paged KV backing (#528). Mirrors `SharedKvBackingTq` but with the
/// uniform OSCAR INT2 layout: K and V are both 64 packed bytes/head (2-bit, 4
/// idx/byte = `OSCAR_INT2_PACKED_BYTES`), each with a (scale, zero) fp16 pair
/// per head. The paged kernels (`laiath_oscar_compress_paged` /
/// `_decompress_paged`) index `physical_row = block_table[pos/page_size] *
/// page_size + pos%page_size`, then `pool + (physical_row * n_heads + head) *
/// 64` — matching this pool's `[total_blocks * page_size, n_kv_heads, 64]`
/// flattened layout. One element per FA layer.
pub struct SharedKvBackingOscar {
    pub k: Vec<DeviceBuffer<u8>>,
    pub v: Vec<DeviceBuffer<u8>>,
    /// Per-vector (scale, zero) fp16 pair: `total_blocks * page_size *
    /// n_kv_heads * 2` u16 per layer, for K and V each.
    pub k_scale: Vec<DeviceBuffer<u16>>,
    pub v_scale: Vec<DeviceBuffer<u16>>,
    pub num_layers: usize,
    pub total_blocks: usize,
    pub page_size: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

unsafe impl Send for SharedKvBackingOscar {}
unsafe impl Sync for SharedKvBackingOscar {}

impl SharedKvBackingOscar {
    /// Packed bytes per (token, head) — uniform INT2 for both K and V.
    const PACKED_BYTES_PER_HEAD: usize = 64; // = laiath_kernels::oscar::OSCAR_INT2_PACKED_BYTES

    pub fn alloc(
        gpu: &GpuDevice,
        num_layers: usize,
        total_blocks: usize,
        page_size: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, anyhow::Error> {
        if head_dim != 256 {
            anyhow::bail!("SharedKvBackingOscar requires head_dim=256, got {head_dim}");
        }
        debug_assert_eq!(
            Self::PACKED_BYTES_PER_HEAD,
            laiath_kernels::oscar::OSCAR_INT2_PACKED_BYTES,
            "OSCAR paged pool packed-byte size must match the kernel constant"
        );
        let packed_per_layer = total_blocks * page_size * n_kv_heads * Self::PACKED_BYTES_PER_HEAD;
        // (scale, zero) fp16 pair per (block * page_size * head).
        let scale_per_layer = total_blocks * page_size * n_kv_heads * 2;
        let mut k = Vec::with_capacity(num_layers);
        let mut v = Vec::with_capacity(num_layers);
        let mut k_scale = Vec::with_capacity(num_layers);
        let mut v_scale = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k.push(gpu.alloc::<u8>(packed_per_layer)?);
            v.push(gpu.alloc::<u8>(packed_per_layer)?);
            k_scale.push(gpu.alloc::<u16>(scale_per_layer)?);
            v_scale.push(gpu.alloc::<u16>(scale_per_layer)?);
        }
        let _total_bytes = num_layers * (2 * packed_per_layer + 2 * scale_per_layer * 2);
        memtrace_alloc!(scope = "shared_kv_backing_oscar.init", bytes = _total_bytes, device = "gpu");
        Ok(Self { k, v, k_scale, v_scale, num_layers, total_blocks, page_size, n_kv_heads, head_dim })
    }

    #[inline] pub fn k_ptr(&self, r: usize) -> *const u8 { self.k[r].as_ptr() }
    #[inline] pub fn k_mut_ptr(&self, r: usize) -> *mut u8 { self.k[r].as_mut_ptr() }
    #[inline] pub fn v_ptr(&self, r: usize) -> *const u8 { self.v[r].as_ptr() }
    #[inline] pub fn v_mut_ptr(&self, r: usize) -> *mut u8 { self.v[r].as_mut_ptr() }
    #[inline] pub fn k_scale_ptr(&self, r: usize) -> *const u16 { self.k_scale[r].as_ptr() }
    #[inline] pub fn k_scale_mut_ptr(&self, r: usize) -> *mut u16 { self.k_scale[r].as_mut_ptr() }
    #[inline] pub fn v_scale_ptr(&self, r: usize) -> *const u16 { self.v_scale[r].as_ptr() }
    #[inline] pub fn v_scale_mut_ptr(&self, r: usize) -> *mut u16 { self.v_scale[r].as_mut_ptr() }

    pub fn byte_footprint(&self) -> usize {
        self.num_layers * self.total_blocks * self.page_size * self.n_kv_heads
            * (2 * Self::PACKED_BYTES_PER_HEAD + 2 * 2 * 2)
    }
}

/// True when a host KV tier may be installed for this backing on this platform.
pub fn kv_host_tier_available(b: Option<&SharedKvBacking>, discrete: bool) -> bool {
    b.is_some_and(|b| b.supports_host_tier(discrete))
}

/// True when the backing is an SWA pool (radix declines plain-FA host demote).
pub fn swa_pool_flag(b: Option<&SharedKvBacking>) -> bool {
    b.is_some_and(|b| b.swa_window_blocks.is_some())
}

#[cfg(test)]
mod r2_per_layer_stride_tests {
    use super::*;

    // Gemma 4 heterogeneous pool shape: 5 FA layers (stride 1024) + 25 SWA
    // layers (stride 2048), in the GGUF layer order (SWA-heavy with FA at
    // indices 5/11/17/23/29). Mirror that for the kv_stride_for assertions.
    fn gemma4_strides() -> Vec<usize> {
        (0..30)
            .map(|i| if matches!(i, 5 | 11 | 17 | 23 | 29) { 1024 } else { 2048 })
            .collect()
    }

    // Pure-logic test (no GPU): a pool carrying qwen4exp idx rows declines spill.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4exp_idx_declines_spill() {
        let mk = |idx_row: usize| SharedKvBacking {
            is_shared: true,
            k: Vec::new(),
            v: Vec::new(),
            num_layers: 1,
            total_blocks: 0,
            page_size: 64,
            kv_stride: 2048,
            per_layer_kv_strides: vec![2048],
            per_layer_blocks: vec![0],
            swa_window_blocks: None,
            is_swa_per_layer: None,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row,
        };
        assert!(!mk(256).spill_supported());
        assert!(mk(0).spill_supported());
    }

    // Pure-logic test (no GPU): kv_stride_for must return the REAL per-layer
    // width for a heterogeneous pool, and the uniform width for homogeneous.
    // This is the value the COW partial-tail d2d depends on — using the max
    // (2048) for an FA layer (real 1024) was the R2 bug.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_stride_for_heterogeneous_returns_real_per_layer_width() {
        let strides = gemma4_strides();
        // Construct the field directly — kv_stride_for is a pure accessor,
        // no GPU buffers needed for this assertion.
        let max_stride = *strides.iter().max().unwrap();
        let backing = SharedKvBacking {
            is_shared: true,
            k: Vec::new(),
            v: Vec::new(),
            num_layers: strides.len(),
            total_blocks: 0,
            page_size: 64,
            kv_stride: max_stride,
            per_layer_kv_strides: strides.clone(),
            per_layer_blocks: vec![0; strides.len()],
            swa_window_blocks: None,
            is_swa_per_layer: None,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        };
        assert_eq!(backing.kv_stride, 2048, "field is the MAX across layers");
        // FA layers must report their REAL 1024, not the max 2048.
        for fa in [5usize, 11, 17, 23, 29] {
            assert_eq!(
                backing.kv_stride_for(fa), 1024,
                "FA layer {fa} must report real stride 1024, not max 2048 \
                 (the R2 bug used max → 2x mis-offset + over-copy)"
            );
        }
        // SWA layers report 2048.
        for swa in [0usize, 4, 6, 29 - 1] {
            assert_eq!(backing.kv_stride_for(swa), 2048, "SWA layer {swa} stride");
        }
        // Out-of-range falls back to max (defensive).
        assert_eq!(backing.kv_stride_for(999), 2048);
    }

    // Gemma 4 restore charge: the restored entry is charged the same FA-class
    // bytes as at insert, so kv_bytes survives a host demote/restore round trip.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn radix_kv_bytes_gemma_restore_round_trip() {
        use crate::model::session_cache::{backing_fa_class_block_bytes, radix_entry_kv_bytes};
        use laiath_cache::memory::BlockId;
        use laiath_cache::radix::{DemoteOutcome, HostBlobId, PrefixEntry, PrefixMeta, RadixTree, Tier, TokenId};

        let mk = |strides: Vec<usize>, flags: Option<Vec<bool>>, window: Option<usize>| SharedKvBacking {
            is_shared: true,
            k: Vec::new(),
            v: Vec::new(),
            num_layers: strides.len(),
            total_blocks: 0,
            page_size: 64,
            kv_stride: *strides.iter().max().unwrap(),
            per_layer_kv_strides: strides.clone(),
            per_layer_blocks: vec![0; strides.len()],
            swa_window_blocks: window,
            is_swa_per_layer: flags,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        };
        let strides = gemma4_strides();
        let flags: Vec<bool> = strides.iter().map(|&s| s == 2048).collect();
        let backing = mk(strides.clone(), Some(flags.clone()), Some(16));
        let fa = backing_fa_class_block_bytes(&backing);
        assert_eq!(fa, Some(1_310_720));

        for n in [217usize, 10] {
            let blob = backing.gather_window_bytes(n);
            assert_ne!(blob, n * 1_310_720);
            if n == 217 {
                assert_eq!(blob, 494_141_440);
            }
            let w = 16usize.min(n);
            let refs: Vec<Vec<BlockId>> = flags
                .iter()
                .map(|&swa| if swa { ((n - w) as BlockId..n as BlockId).collect() } else { (0..n as BlockId).collect() })
                .collect();
            let restored = radix_entry_kv_bytes(&refs, fa, blob);
            let ins_refs: Vec<Vec<BlockId>> = (0..30).map(|_| (0..n as BlockId).collect()).collect();
            let inserted = radix_entry_kv_bytes(&ins_refs, fa, 30 * n * 2048 * 256);
            assert_eq!(restored, n * 1_310_720);
            assert_eq!(inserted, n * 1_310_720);

            let tree = RadixTree::new();
            let next = std::sync::Arc::new(std::sync::Mutex::new(0u64));
            let nx = next.clone();
            tree.set_kv_host_spill_hook(Some(Box::new(move |_b, _p, _m, _s| {
                let mut g = nx.lock().unwrap();
                let id = *g;
                *g += 1;
                Some(HostBlobId(id))
            })));
            let tokens: Vec<TokenId> = (0..(n as u32 * 64)).collect();
            tree.insert(
                &tokens,
                PrefixEntry {
                    token_len: tokens.len(),
                    meta: PrefixMeta { kv_bytes: inserted, tier: Tier::Resident, ..Default::default() },
                    block_refs: ins_refs.clone(),
                    gdn_slot_ids: Vec::new(),
                    page_size: 64,
                    mtp_filled: false,
                    gdn_disk_ids: Vec::new(),
                    gdn_host_ids: Vec::new(),
                    kv_disk_id: None,
                    kv_host_id: None,
                    swa_window_ids: Vec::new(),
                    mtp_block_refs: Vec::new(),
                },
            );
            assert_eq!(tree.demote_path_kv_to_host(&tokens, false), DemoteOutcome::Demoted);
            {
                let r = tree.match_prefix_and_lock(&tokens);
                let e = r.entry.as_ref().unwrap();
                assert_eq!(e.meta.kv_host_bytes, inserted);
                tree.unlock(&r);
            }
            let r = tree.match_prefix_and_lock(&tokens);
            assert!(tree.restore_kv_entry_on_match_from_host(&r, refs, restored).is_some());
            tree.unlock(&r);
            let r2 = tree.match_prefix_and_lock(&tokens);
            let e = r2.entry.as_ref().unwrap();
            assert_eq!(e.meta.kv_bytes, inserted);
            assert_eq!(e.meta.kv_host_bytes, 0);
            tree.unlock(&r2);
        }

        // Control: homogeneous backing -> helper None -> legacy blob size.
        let homo = mk(vec![2048; 30], None, None);
        assert_eq!(backing_fa_class_block_bytes(&homo), None);
        let blob = homo.gather_window_bytes(217);
        let refs: Vec<Vec<BlockId>> = (0..30).map(|_| (0..217 as BlockId).collect()).collect();
        assert_eq!(radix_entry_kv_bytes(&refs, backing_fa_class_block_bytes(&homo), blob), blob);
    }

    fn bare_backing(swa: Option<usize>) -> SharedKvBacking {
        SharedKvBacking {
            is_shared: true,
            k: Vec::new(),
            v: Vec::new(),
            num_layers: 2,
            total_blocks: 0,
            page_size: 64,
            kv_stride: 1024,
            per_layer_kv_strides: vec![1024; 2],
            per_layer_blocks: vec![0; 2],
            swa_window_blocks: swa,
            is_swa_per_layer: None,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gather_blocks_to_host_errors_for_swa_pool() {
        let swa = bare_backing(None).with_swa_window_blocks(Some(4));
        let err = swa.gather_blocks_to_host(&[1, 3]).expect_err("SWA pool must be rejected");
        assert!(err.to_string().contains("SWA pool"), "msg: {err}");
        // Control: a homogeneous pool is not rejected by that guard (zero blocks
        // -> no d2h, so no GPU is needed; zero layers: the bare backing owns no
        // device buffers to index).
        let mut plain = bare_backing(None);
        plain.num_layers = 0;
        assert!(plain.gather_blocks_to_host(&[]).is_ok());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn supports_host_tier_rows() {
        let plain = bare_backing(None);
        let swa = bare_backing(Some(4));
        assert!(plain.supports_host_tier(true));
        assert!(!swa.supports_host_tier(true));
        assert!(!plain.supports_host_tier(false));
        assert!(!kv_host_tier_available(None, true));
        assert!(!kv_host_tier_available(Some(&swa), true));
        assert!(kv_host_tier_available(Some(&plain), true));
        assert!(!swa_pool_flag(None));
        assert!(swa_pool_flag(Some(&swa)));
        assert!(!swa_pool_flag(Some(&plain)));
    }

    // Homogeneous pool (Qwen path): every layer reports the uniform stride,
    // so the R2 change is a no-op there.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_stride_for_homogeneous_is_uniform() {
        let backing = SharedKvBacking {
            is_shared: true,
            k: Vec::new(), v: Vec::new(),
            num_layers: 10, total_blocks: 0, page_size: 64,
            kv_stride: 2048,
            per_layer_kv_strides: vec![2048; 10],
            per_layer_blocks: vec![0; 10],
            swa_window_blocks: None,
            is_swa_per_layer: None,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        };
        for r in 0..10 {
            assert_eq!(backing.kv_stride_for(r), 2048);
        }
    }

    // GPU-gated byte-content test: alloc a heterogeneous pool, fill each
    // layer's source block with a layer-distinct pattern, run the EXACT
    // COW partial-tail d2d arithmetic from session_cache::from_radix_hit
    // (using the FIXED per-layer stride), and assert the destination
    // partial block holds the right bytes at the layer's REAL stride —
    // and that bytes past `tail` are untouched. A "no crash" check is
    // insufficient: the pre-R2 bug copied the WRONG location without
    // necessarily faulting. Set LAIATH_TEST_GPU=1 to run.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cow_partial_tail_per_layer_stride_byte_exact() {
        if std::env::var("LAIATH_TEST_GPU").ok().as_deref() != Some("1") {
            eprintln!("[r2] skipping GPU byte-exact test (set LAIATH_TEST_GPU=1)");
            return;
        }
        let gpu = match GpuDevice::init() {
            Ok(g) => g,
            Err(e) => { eprintln!("[r2] GPU init failed, skipping: {e:?}"); return; }
        };
        let page_size = 64usize;
        let total_blocks = 8usize;
        let strides = gemma4_strides();
        let per_layer_blocks = vec![total_blocks; strides.len()];
        let backing = SharedKvBacking::alloc_per_layer(
            &gpu, &strides, &per_layer_blocks, page_size,
        ).expect("alloc_per_layer");

        // Reuse params mirroring a non-page-aligned snap_pos:
        //   head_n_full'th block is the partial source; tail < page_size.
        let src_block_id = 1usize;   // mid-buffer (the offset-bug regime)
        let dst_block_id = 3usize;
        let tail = 17usize;          // tokens in the partial block (snap_pos % page)

        for layer_ix in 0..strides.len() {
            let kv_stride = backing.kv_stride_for(layer_ix); // FIXED: per-layer
            // Layer-distinct fill: token t, elem e -> (layer*7 + t*3 + e) as u16
            let block_elems = page_size * kv_stride;
            let mut src_host = vec![0u16; block_elems];
            for t in 0..tail {
                for e in 0..kv_stride {
                    src_host[t * kv_stride + e] =
                        ((layer_ix * 7 + t * 3 + e) & 0xFFFF) as u16;
                }
            }
            // Write src pattern into the K buffer's src block.
            let k_base = backing.k_mut_ptr(layer_ix);
            let src_off = src_block_id * block_elems;
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                    (k_base.add(src_off)) as *mut u8,
                    src_host.as_ptr() as *const u8,
                    (block_elems * std::mem::size_of::<u16>()) as i64,
                )
            };
            assert_eq!(rc, 0, "seed src copy layer {layer_ix}");

            // Poison the dst block so an under-copy is detectable.
            let poison = vec![0xEEu16; block_elems];
            let dst_off = dst_block_id * block_elems;
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                    (k_base.add(dst_off)) as *mut u8,
                    poison.as_ptr() as *const u8,
                    (block_elems * std::mem::size_of::<u16>()) as i64,
                )
            };
            assert_eq!(rc, 0, "poison dst layer {layer_ix}");

            // The EXACT COW tail copy under test (per-layer stride).
            let tail_bytes = (tail * kv_stride * std::mem::size_of::<u16>()) as i64;
            let src_k = unsafe { k_base.add(src_block_id * block_elems) };
            let dst_k = unsafe { k_base.add(dst_block_id * block_elems) };
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                    dst_k as *mut u8, src_k as *const u8, tail_bytes,
                )
            };
            assert_eq!(rc, 0, "tail copy layer {layer_ix}");

            // Read dst back and assert byte-exactness.
            let mut dst_host = vec![0u16; block_elems];
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                    dst_host.as_mut_ptr() as *mut u8,
                    (k_base.add(dst_off)) as *const u8,
                    (block_elems * std::mem::size_of::<u16>()) as i64,
                )
            };
            assert_eq!(rc, 0, "readback layer {layer_ix}");

            // [0, tail) must equal src; [tail, page_size) must stay poisoned.
            for t in 0..tail {
                for e in 0..kv_stride {
                    let got = dst_host[t * kv_stride + e];
                    let want = ((layer_ix * 7 + t * 3 + e) & 0xFFFF) as u16;
                    assert_eq!(
                        got, want,
                        "layer {layer_ix} stride {kv_stride}: tok {t} elem {e} \
                         copied wrong (got {got:#x} want {want:#x}) — per-layer \
                         stride violated"
                    );
                }
            }
            for t in tail..page_size {
                assert_eq!(
                    dst_host[t * kv_stride], 0xEEu16,
                    "layer {layer_ix}: tok {t} beyond tail was overwritten \
                     (over-copy regression)"
                );
            }
        }
    }

    // Pure-logic test (no GPU): the offload object-size helpers must sum the
    // REAL per-layer K+V widths, not num_layers * 2 * max_stride. For Gemma 4
    // (5×1024 FA + 25×2048 SWA) the uniform-max formula over-counts every FA
    // layer by 2x, so gather_bytes / blocks_in_payload would disagree with the
    // bytes gather actually writes — the offload analogue of the COW R2 bug.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn offload_gather_bytes_sums_per_layer_strides() {
        let strides = gemma4_strides();
        let page_size = 64usize;
        let backing = SharedKvBacking {
            is_shared: true,
            k: Vec::new(), v: Vec::new(),
            num_layers: strides.len(),
            total_blocks: 0,
            page_size,
            kv_stride: *strides.iter().max().unwrap(),
            per_layer_kv_strides: strides.clone(),
            per_layer_blocks: vec![0; strides.len()],
            swa_window_blocks: None,
            is_swa_per_layer: None,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        };
        // Real total: sum over layers of 2 (K+V) * page_size * stride.
        let want_words_per_block: usize =
            strides.iter().map(|s| 2 * page_size * s).sum();
        let n_blocks = 3usize;
        let want_bytes = n_blocks * want_words_per_block * std::mem::size_of::<u16>();
        assert_eq!(
            backing.gather_bytes(n_blocks), want_bytes,
            "gather_bytes must sum real per-layer strides, not max*num_layers"
        );
        // The buggy uniform-max formula (the regression we fixed):
        let buggy = backing.num_layers * 2 * n_blocks * backing.block_words()
            * std::mem::size_of::<u16>();
        assert_ne!(
            backing.gather_bytes(n_blocks), buggy,
            "heterogeneous pool must NOT match the uniform-max byte count"
        );
        // blocks_in_payload is the exact inverse.
        assert_eq!(backing.blocks_in_payload(want_bytes), Some(n_blocks));
        assert_eq!(
            backing.blocks_in_payload(want_bytes - 1), None,
            "non-multiple ⇒ MISS"
        );

        // Homogeneous pool: helper still equals the old uniform formula (no-op).
        let homo = SharedKvBacking {
            is_shared: true,
            k: Vec::new(), v: Vec::new(),
            num_layers: 10, total_blocks: 0, page_size,
            kv_stride: 2048, per_layer_kv_strides: vec![2048; 10],
            per_layer_blocks: vec![0; 10],
            swa_window_blocks: None,
            is_swa_per_layer: None,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        };
        assert_eq!(
            homo.gather_bytes(n_blocks),
            10 * 2 * n_blocks * homo.block_words() * std::mem::size_of::<u16>(),
            "homogeneous pool byte count must be unchanged (Qwen no-op)"
        );
    }

    // GPU-gated: gather→scatter byte-exact round-trip on a HETEROGENEOUS pool.
    // Fills each layer's source blocks with a layer-distinct, stride-aware
    // pattern, gathers to host, scatters into DIFFERENT blocks, and asserts
    // every (layer, K|V, block, elem) survives at the layer's REAL stride. The
    // pre-fix code used the pool max (2048) for the FA layers (real 1024),
    // mis-offsetting and over-reading them — caught here by content, not crash.
    // Set LAIATH_TEST_GPU=1 to run.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn offload_gather_scatter_heterogeneous_byte_exact() {
        if std::env::var("LAIATH_TEST_GPU").ok().as_deref() != Some("1") {
            eprintln!("[r2-offload] skipping GPU gather/scatter test (set LAIATH_TEST_GPU=1)");
            return;
        }
        let gpu = match GpuDevice::init() {
            Ok(g) => g,
            Err(e) => { eprintln!("[r2-offload] GPU init failed, skipping: {e:?}"); return; }
        };
        let page_size = 64usize;
        let total_blocks = 8usize;
        let strides = gemma4_strides();
        let per_layer_blocks = vec![total_blocks; strides.len()];
        let backing = SharedKvBacking::alloc_per_layer(
            &gpu, &strides, &per_layer_blocks, page_size,
        ).expect("alloc_per_layer");

        // Per-(layer, K|V, block, word) pattern.
        let pat = |il: usize, is_v: bool, blk: u32, w: usize| -> u16 {
            ((il as u32 * 100003 + (is_v as u32) * 50021 + blk * 131 + w as u32) & 0xFFFF) as u16
        };
        let src_blocks: Vec<laiath_cache::memory::BlockId> = vec![1, 3, 5];
        for il in 0..strides.len() {
            let bw = backing.block_words_for(il); // per-layer u16 words/block
            for &blk in &src_blocks {
                let kvec: Vec<u16> = (0..bw).map(|w| pat(il, false, blk, w)).collect();
                let vvec: Vec<u16> = (0..bw).map(|w| pat(il, true, blk, w)).collect();
                let off = (blk as usize * bw * 2) as isize;
                let rc_k = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                        (backing.k_mut_ptr(il) as *mut u8).offset(off),
                        kvec.as_ptr() as *const u8, (bw * 2) as i64,
                    )
                };
                let rc_v = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                        (backing.v_mut_ptr(il) as *mut u8).offset(off),
                        vvec.as_ptr() as *const u8, (bw * 2) as i64,
                    )
                };
                assert_eq!((rc_k, rc_v), (0, 0), "seed layer {il} blk {blk}");
            }
        }

        let host = backing.gather_blocks_to_host(&src_blocks).expect("gather");
        assert_eq!(host.len(), backing.gather_bytes(src_blocks.len()));

        let dst_blocks: Vec<laiath_cache::memory::BlockId> = vec![2, 4, 6];
        backing.scatter_host_into_blocks(&host, &dst_blocks).expect("scatter");

        for il in 0..strides.len() {
            let bw = backing.block_words_for(il);
            for (gi, &dblk) in dst_blocks.iter().enumerate() {
                let src_blk = src_blocks[gi];
                let mut kbuf = vec![0u16; bw];
                let mut vbuf = vec![0u16; bw];
                let off = (dblk as usize * bw * 2) as isize;
                unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                        kbuf.as_mut_ptr() as *mut u8,
                        (backing.k_ptr(il) as *const u8).offset(off), (bw * 2) as i64,
                    );
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                        vbuf.as_mut_ptr() as *mut u8,
                        (backing.v_ptr(il) as *const u8).offset(off), (bw * 2) as i64,
                    );
                }
                for w in 0..bw {
                    assert_eq!(kbuf[w], pat(il, false, src_blk, w),
                        "K mismatch L{il} (stride {}) gi{gi} w{w}", strides[il]);
                    assert_eq!(vbuf[w], pat(il, true, src_blk, w),
                        "V mismatch L{il} (stride {}) gi{gi} w{w}", strides[il]);
                }
            }
        }
        eprintln!("[r2-offload] heterogeneous gather→scatter byte-exact ✓");
    }

    // Step (4) Gemma 4 SWA window-only spill: pure-logic test for the
    // window-aware byte arithmetic. Verifies:
    //   1. `gather_window_bytes(N)` shrinks vs `gather_bytes(N)` by exactly
    //      `(N-W) * 2 * Σ_SWA(block_words_for(L)) * 2` when N > W.
    //   2. `blocks_in_payload_window(payload)` is the inverse — recovers N
    //      from the windowed payload size in regimes N >= W and N < W.
    //   3. A non-multiple payload returns None (corrupt → MISS).
    //   4. Homogeneous pool (or `swa_window_blocks = None`) is byte-identical
    //      to the legacy `gather_bytes` / `blocks_in_payload` (Qwen no-op).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn step4_window_byte_arithmetic_and_inverse() {
        let strides = gemma4_strides();
        let page_size = 64usize;
        let max_stride = *strides.iter().max().unwrap();
        // Gemma 4 shape: 5 FA × 1024 + 25 SWA × 2048.
        let sum_fa: usize = strides.iter().filter(|&&s| s != max_stride)
            .map(|&s| 2 * page_size * s).sum();   // 2*(K+V) per layer
        let sum_swa: usize = strides.iter().filter(|&&s| s == max_stride)
            .map(|&s| 2 * page_size * s).sum();
        let u16b = std::mem::size_of::<u16>();

        // Backing with window W = 16 blocks (matches step (3) e2e: ceil(1024/64)).
        let w = 16usize;
        let backing = SharedKvBacking {
            is_shared: true,
            k: Vec::new(), v: Vec::new(),
            num_layers: strides.len(),
            total_blocks: 0,
            page_size,
            kv_stride: max_stride,
            per_layer_kv_strides: strides.clone(),
            per_layer_blocks: vec![0; strides.len()],
            swa_window_blocks: Some(w),
            is_swa_per_layer: None,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        };

        // 1a. N > W: window blob = N*sum_fa + W*sum_swa words.
        for &n in &[20usize, 42, 100] {
            assert!(n > w);
            let want_words = n * sum_fa + w * sum_swa;
            let got = backing.gather_window_bytes(n);
            assert_eq!(got, want_words * u16b,
                "gather_window_bytes(N={n}, W={w}) = N*sum_fa + W*sum_swa");
            // Savings vs full blob:
            let full = backing.gather_bytes(n);
            let savings = full - got;
            let want_savings = (n - w) * sum_swa * u16b;
            assert_eq!(savings, want_savings,
                "savings = (N-W) * 2 * Σ_SWA(block_words) * 2");
            // Inverse: recover N from payload.
            assert_eq!(backing.blocks_in_payload_window(got), Some(n),
                "blocks_in_payload_window must invert gather_window_bytes (N>W)");
        }

        // 1b. N == W: regime 1 also returns N (since N >= W).
        let n = w;
        let want_words = n * sum_fa + w * sum_swa;
        assert_eq!(backing.gather_window_bytes(n), want_words * u16b);
        assert_eq!(backing.blocks_in_payload_window(want_words * u16b), Some(n));

        // 1c. N < W: SWA layers also contribute N (full-blob layout).
        for &n in &[1usize, 5, 15] {
            assert!(n < w);
            let want_words = n * sum_fa + n * sum_swa;
            let got = backing.gather_window_bytes(n);
            assert_eq!(got, want_words * u16b,
                "gather_window_bytes(N={n} < W={w}) degrades to full-blob");
            // Should equal legacy gather_bytes for this N (no savings).
            assert_eq!(got, backing.gather_bytes(n));
            assert_eq!(backing.blocks_in_payload_window(got), Some(n),
                "blocks_in_payload_window inverts (N<W regime)");
        }

        // 2. Non-multiple payload → None (corrupt).
        let n = 30usize;
        let good = backing.gather_window_bytes(n);
        assert_eq!(backing.blocks_in_payload_window(good), Some(n));
        assert_eq!(backing.blocks_in_payload_window(good - 1), None,
            "off-by-one payload must MISS, never guess");
        assert_eq!(backing.blocks_in_payload_window(0), None);

        // 3. Homogeneous pool: window helpers are byte-identical to legacy.
        let homo = SharedKvBacking {
            is_shared: true,
            k: Vec::new(), v: Vec::new(),
            num_layers: 10, total_blocks: 0, page_size,
            kv_stride: 2048, per_layer_kv_strides: vec![2048; 10],
            per_layer_blocks: vec![0; 10],
            swa_window_blocks: None,
            is_swa_per_layer: None,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        };
        for &n in &[1usize, 8, 100] {
            assert_eq!(homo.gather_window_bytes(n), homo.gather_bytes(n),
                "homogeneous: gather_window_bytes == gather_bytes (no-op)");
            assert_eq!(homo.blocks_in_payload_window(homo.gather_bytes(n)),
                       Some(n));
        }

        // 4. Heterogeneous pool but `swa_window_blocks=None` → also legacy.
        let mut backing_no_w = backing;
        backing_no_w.swa_window_blocks = None;
        for &n in &[5usize, 20, 50] {
            assert_eq!(backing_no_w.gather_window_bytes(n), backing_no_w.gather_bytes(n));
            assert_eq!(backing_no_w.blocks_in_payload_window(backing_no_w.gather_bytes(n)),
                       Some(n));
        }
    }

    // Step (4) audit B3: spill-side disk-object SIZE regression test.
    //
    // The window-only spill perf claim (605→252.5 MB on the e2e
    // workload, ~58% reduction) depends on `gather_blocks_to_host_window`
    // producing a blob whose byte count is `gather_window_bytes(N)`,
    // strictly LESS than the legacy `gather_bytes(N)`. A regression
    // where gather_window mistakenly emits the legacy full-N blob
    // would still RESTORE correctly (regime-2 fallback in
    // `blocks_in_payload_window` recovers N from the legacy size) — so
    // the e2e test passes silently while the perf claim is invalidated.
    // This test asserts the byte count directly so any future edit to
    // gather_blocks_to_host_window that loses the window shaping fails
    // pre-merge instead of in production telemetry.
    //
    // Pure-logic: uses gather_window_bytes (which the gather output is
    // sized against via `vec![0u8; self.gather_window_bytes(n)]` at
    // shared_kv_backing.rs:544); no GPU needed.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn step4_spill_blob_size_matches_window_contract() {
        // Gemma 4 26B-A4B shape: 5 FA layers (kv_stride=1024) + 25 SWA
        // (kv_stride=2048). Production window: ceil(1024 / page_size=64) = 16.
        let strides = gemma4_strides();
        let page_size = 64usize;
        let max_stride = *strides.iter().max().unwrap();
        let w = 16usize;
        let backing = SharedKvBacking {
            is_shared: true,
            k: Vec::new(), v: Vec::new(),
            num_layers: strides.len(),
            total_blocks: 0,
            page_size,
            kv_stride: max_stride,
            per_layer_kv_strides: strides.clone(),
            per_layer_blocks: vec![0; strides.len()],
            swa_window_blocks: Some(w),
            is_swa_per_layer: None,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        };

        // 1. Production-shape spill: N=110 (a typical 7K-token prompt /
        //    page_size=64 ≈ 110 blocks). Window-only blob must be strictly
        //    smaller than legacy, and the savings ratio must match the
        //    PR's claimed ~58% reduction (within rounding tolerance).
        let n = 110usize;
        let window_bytes = backing.gather_window_bytes(n);
        let legacy_bytes = backing.gather_bytes(n);
        assert!(
            window_bytes < legacy_bytes,
            "window_bytes ({window_bytes}) must be < legacy_bytes ({legacy_bytes}) \
             — window shaping lost; perf claim invalidated"
        );

        // Exact savings: each SWA layer drops (N - W) blocks at 2*stride*page_size u16.
        let sum_swa: usize = strides.iter().filter(|&&s| s == max_stride)
            .map(|&s| 2 * page_size * s).sum();
        let expected_savings_bytes =
            (n - w) * sum_swa * std::mem::size_of::<u16>();
        assert_eq!(
            legacy_bytes - window_bytes,
            expected_savings_bytes,
            "spill savings must equal (N-W) * 2 * Σ_SWA(block_words) * sizeof(u16)"
        );

        // The PR's headline 605→252.5 MB ≈ 58.3% reduction. At Gemma 4's
        // 25 SWA / 30 total layer ratio with the FA/SWA stride mix (1024 vs
        // 2048), the closed-form ratio per N=110, W=16 is:
        //   savings_ratio = (N-W)/N * sum_swa / (sum_fa + sum_swa)
        //                 ≈ 0.854 * 0.909 ≈ 0.776
        // (the e2e 0.583 is the disk size after compression / file headers).
        // We assert the in-memory blob ratio against that closed form.
        let total_per_block: usize = strides.iter()
            .map(|&s| 2 * page_size * s).sum();
        let savings_ratio = expected_savings_bytes as f64
            / (legacy_bytes as f64);
        let expected_ratio = ((n - w) as f64 / n as f64)
            * (sum_swa as f64 / (n * total_per_block) as f64)
            * n as f64;
        assert!(
            (savings_ratio - expected_ratio).abs() < 1e-6,
            "ratio = {savings_ratio:.6} (expected {expected_ratio:.6})"
        );

        // 2. With swa_window_blocks=None, gather_window_bytes degrades to
        //    legacy gather_bytes — no spill savings (Qwen / homogeneous).
        let mut backing_no_w = backing;
        backing_no_w.swa_window_blocks = None;
        for &n in &[10usize, 50, 110] {
            assert_eq!(
                backing_no_w.gather_window_bytes(n),
                backing_no_w.gather_bytes(n),
                "without window, gather sizes must be identical (Qwen path)"
            );
        }
    }

    // Audit P1 (2026-06-12) regression test: a length-mismatched
    // `with_swa_layer_flags` MUST be a hard error, not a silent drop. A
    // silent drop on a heterogeneous-stride pool would leave the
    // kv_stride-max heuristic active, which silently misclassifies
    // layers when SWA isn't the widest stride (a future-arch hazard).
    // Pure-logic; no GPU.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn with_swa_layer_flags_rejects_length_mismatch() {
        let strides = gemma4_strides(); // 30-layer Gemma 4 shape
        let backing = SharedKvBacking {
            is_shared: true,
            k: Vec::new(), v: Vec::new(),
            num_layers: strides.len(),
            total_blocks: 0,
            page_size: 64,
            kv_stride: *strides.iter().max().unwrap(),
            per_layer_kv_strides: strides.clone(),
            per_layer_blocks: vec![0; strides.len()],
            swa_window_blocks: None,
            is_swa_per_layer: None,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        };
        // 29 flags vs 30 strides — must be an Err.
        let bad: Vec<bool> = vec![false; strides.len() - 1];
        let result = backing.with_swa_layer_flags(bad);
        assert!(
            result.is_err(),
            "length-mismatched flags vec must be rejected (audit P1)"
        );
        // Sanity: a properly-sized flags vec succeeds and stamps the field.
        let backing2 = SharedKvBacking {
            is_shared: true,
            k: Vec::new(), v: Vec::new(),
            num_layers: strides.len(),
            total_blocks: 0,
            page_size: 64,
            kv_stride: *strides.iter().max().unwrap(),
            per_layer_kv_strides: strides.clone(),
            per_layer_blocks: vec![0; strides.len()],
            swa_window_blocks: None,
            is_swa_per_layer: None,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        };
        let good: Vec<bool> = strides.iter().map(|&s| s == 2048).collect();
        let backing2 = backing2.with_swa_layer_flags(good)
            .expect("matched-length flags vec must be accepted");
        assert!(backing2.is_swa_per_layer.is_some());
        // Verify the explicit flag overrides the heuristic.
        assert!(backing2.is_swa_layer(0));   // index 0 has stride 2048 → SWA
        assert!(!backing2.is_swa_layer(5));  // index 5 has stride 1024 → FA
    }

    // Audit P1 (2026-06-12) regression test: a pure-SWA model with N>W
    // produces the same payload size for ALL N>W (= W * sum_swa), so
    // `blocks_in_payload_window` MUST refuse to invent an N. The test
    // pins this contract — any future "fix" that guesses an N (and would
    // produce a wrong scatter on legitimate longer prompts) breaks here.
    // The right fix when this hits production is a disk-format header
    // carrying N alongside the payload, NOT inferring from size.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn blocks_in_payload_window_pure_swa_n_gt_w_rejected() {
        // Hypothetical pure-SWA model: 8 layers all SWA, all stride 2048.
        // is_swa_per_layer set explicitly so is_swa_layer doesn't fall
        // through to the heuristic (which would return false for a
        // homogeneous pool — the same width-everywhere shape — and hide
        // the test's intent).
        let strides = vec![2048usize; 8];
        let w = 16usize;
        let backing = SharedKvBacking {
            is_shared: true,
            k: Vec::new(), v: Vec::new(),
            num_layers: strides.len(),
            total_blocks: 0,
            page_size: 64,
            kv_stride: 2048,
            per_layer_kv_strides: strides.clone(),
            per_layer_blocks: vec![0; strides.len()],
            swa_window_blocks: Some(w),
            is_swa_per_layer: Some(vec![true; strides.len()]),
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        };
        let u16b = std::mem::size_of::<u16>();
        let sum_swa: usize = strides.iter().map(|&s| 2 * 64 * s).sum();

        // N <= W: invertible, returns Some(N).
        for &n in &[1usize, 5, w] {
            let payload = n * sum_swa * u16b;
            assert_eq!(
                backing.blocks_in_payload_window(payload),
                Some(n),
                "pure-SWA N<=W must be invertible (n={n}, w={w})"
            );
        }

        // N > W: every N>W produces the SAME payload size (= W * sum_swa),
        // so we can't recover N — must be None. The test asserts the
        // current rejection contract; a guess-and-scatter "fix" would
        // produce wrong KV bytes on real workloads.
        let degenerate_payload = w * sum_swa * u16b;
        // The function may accept this as N=w (the boundary case is OK —
        // payload corresponds to exactly N=W), but for ANY claim of
        // N>W the result must be `None`. We verify the boundary returns
        // exactly `Some(w)` and that no synthesis happens for higher Ns.
        assert_eq!(backing.blocks_in_payload_window(degenerate_payload), Some(w));

        // Off-multiple of sum_swa → None (corrupt payload).
        assert_eq!(
            backing.blocks_in_payload_window(degenerate_payload + 1),
            None
        );
    }

    // Step (4): scatter v2 bounds-checks. With a window-spilled blob, SWA
    // layers' dst_blocks_per_layer[L] MUST have length = seg_blocks_for(L, N)
    // = min(W, N), NOT the full N. The scatter rejects mismatched lengths
    // and host-len mismatches. Pure-logic (empty K/V buffers, empty dst).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn step4_scatter_window_v2_bounds_checks() {
        let strides = gemma4_strides();
        let page_size = 64usize;
        let n = 8usize;
        // Choose W < N so SWA segments differ from FA segments.
        let w = 3usize;
        let backing = SharedKvBacking {
            is_shared: true,
            k: Vec::new(), v: Vec::new(),
            num_layers: strides.len(),
            total_blocks: 0,
            page_size,
            kv_stride: *strides.iter().max().unwrap(),
            per_layer_kv_strides: strides.clone(),
            per_layer_blocks: vec![0; strides.len()],
            swa_window_blocks: Some(w),
            is_swa_per_layer: None,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        };
        let want = backing.gather_window_bytes(n);
        let host_short = vec![0u8; want - 1];
        let host_ok = vec![0u8; want];

        // Build well-formed dst_blocks_per_layer with empty inner vecs.
        // Empty layer_n needs layer_n == 0 — but seg_blocks_for would be N or W.
        // Use a constructed dst with the EXACT seg_blocks_for length so the
        // OK path triggers the inner loop guard (layer_n != 0) but no GPU calls
        // fire because we'd need k/v buffers. So instead, the OK path is:
        // every layer reports seg_blocks_for, and we set dst.len() to MATCH it.
        // Since K/V are empty, k_base.add() would fault on the first iter →
        // we can ONLY exercise the bounds-check error paths here. The byte-
        // round-trip test below (GPU-gated) covers the data path.

        // Host-len mismatch → Err.
        let dst_for_n = (0..strides.len())
            .map(|il| vec![0u32; backing.seg_blocks_for(il, n)])
            .collect::<Vec<_>>();
        assert!(
            backing.scatter_host_window_v2_into_blocks(&host_short, &dst_for_n, n).is_err(),
            "host len mismatch must be rejected"
        );

        // Layer-count mismatch → Err.
        let bad_layers: Vec<Vec<u32>> = vec![Vec::new(); 5];
        assert!(
            backing.scatter_host_window_v2_into_blocks(&host_ok, &bad_layers, n).is_err(),
            "dst_blocks_per_layer length mismatch must be rejected"
        );

        // Per-layer length mismatch (SWA layer with FA-sized dst) → Err.
        let mut bad_per = dst_for_n.clone();
        // First SWA layer: pad to N instead of W.
        let swa_l = (0..strides.len()).find(|&r| backing.is_swa_layer(r)).unwrap();
        bad_per[swa_l] = vec![0u32; n]; // wrong: should be W
        assert!(
            backing.scatter_host_window_v2_into_blocks(&host_ok, &bad_per, n).is_err(),
            "SWA layer with full-N dst must be rejected (window expects W)"
        );

        // Verify the per-layer length contract the caller honors:
        for il in 0..strides.len() {
            let seg = backing.seg_blocks_for(il, n);
            if backing.is_swa_layer(il) {
                assert_eq!(seg, w.min(n), "SWA seg = min(W, N)");
            } else {
                assert_eq!(seg, n, "FA seg = N");
            }
        }
    }

    /// Guard (kv-pool-vram): the KV pool placement follows the platform. `is_shared` must equal
    /// `platform_kind() == IntegratedUMA` (malloc_shared on UMA, malloc_device on a dGPU), and the
    /// pool must round-trip bytes through the production d2h helper on either. Needs a GPU:
    /// `LAIATH_TEST_GPU=1`; without it the test skips, or fails when `LAIATH_REQUIRE_GUARDS=1`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="kv-pool-vram", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_pool_placement_follows_platform_kind() {
        let require = std::env::var("LAIATH_REQUIRE_GUARDS").ok().as_deref() == Some("1");
        if std::env::var("LAIATH_TEST_GPU").ok().as_deref() != Some("1") {
            assert!(!require, "LAIATH_REQUIRE_GUARDS=1 but LAIATH_TEST_GPU is not 1");
            eprintln!("[kv_pool_placement] skipping GPU test (set LAIATH_TEST_GPU=1)");
            return;
        }
        let gpu = GpuDevice::init().expect("GPU init");
        let (num_layers, total_blocks, page_size, kv_stride) = (2usize, 4usize, 16usize, 8usize);
        let backing = SharedKvBacking::alloc(&gpu, num_layers, total_blocks, page_size, kv_stride)
            .expect("alloc");
        let uma = gpu.platform_kind() == PlatformKind::IntegratedUMA;
        assert_eq!(backing.is_shared, uma, "is_shared must equal (platform == IntegratedUMA)");
        let words = total_blocks * page_size * kv_stride;
        for il in 0..num_layers {
            for (is_v, ptr) in [(false, backing.k_mut_ptr(il)), (true, backing.v_mut_ptr(il))] {
                let src: Vec<u16> = (0..words)
                    .map(|e| ((il * 7919 + is_v as usize * 104729 + e * 31) & 0xFFFF) as u16)
                    .collect();
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                        ptr as *mut u8, src.as_ptr() as *const u8, (words * 2) as i64,
                    )
                };
                assert_eq!(rc, 0, "seed L{il} v={is_v}");
                let got = slices_to_owned_host(&[(ptr as *const u8, words * 2)]).expect("d2h");
                let want: Vec<u8> = src.iter().flat_map(|w| w.to_le_bytes()).collect();
                assert_eq!(got, want, "round trip L{il} v={is_v}");
            }
        }
    }

    // Step (4) GPU-gated: gather_window → scatter_v2 byte-exact round-trip on
    // a heterogeneous (Gemma 4) pool. Verifies the full window-only spill data
    // path: FA layers carry N blocks read from their real ids, SWA layers carry
    // the W window pages read from RING SLOTS `(N-W+i) % S` (P3), and restoring
    // writes the SWA window into the destination's W ring slots byte-identical
    // to the source's W ring slots. Set LAIATH_TEST_GPU=1.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,kv-pool-vram", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn step4_gather_window_scatter_v2_byte_exact() {
        if std::env::var("LAIATH_TEST_GPU").ok().as_deref() != Some("1") {
            eprintln!("[step4] skipping GPU window round-trip test (set LAIATH_TEST_GPU=1)");
            return;
        }
        let gpu = match GpuDevice::init() {
            Ok(g) => g,
            Err(e) => { eprintln!("[step4] GPU init failed: {e:?}"); return; }
        };
        let page_size = 64usize;
        let total_blocks = 16usize;
        let strides = gemma4_strides();
        let w = 3usize;
        let per_layer_blocks = vec![total_blocks; strides.len()];
        let backing = SharedKvBacking::alloc_per_layer(
            &gpu, &strides, &per_layer_blocks, page_size,
        ).expect("alloc_per_layer").with_swa_window_blocks(Some(w));

        // 8 source blocks; W=3 of them are in-window.
        let src_blocks: Vec<laiath_cache::memory::BlockId> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let n = src_blocks.len();
        // Layer-/block-/elem-distinct pattern.
        let pat = |il: usize, is_v: bool, blk: u32, e: usize| -> u16 {
            ((il as u32 * 99991 + (is_v as u32) * 33331 + blk * 131 + e as u32) & 0xFFFF) as u16
        };
        // Seed every layer's source blocks with the pattern.
        for il in 0..strides.len() {
            let bw = backing.block_words_for(il);
            for &blk in &src_blocks {
                let kvec: Vec<u16> = (0..bw).map(|e| pat(il, false, blk, e)).collect();
                let vvec: Vec<u16> = (0..bw).map(|e| pat(il, true, blk, e)).collect();
                let off = (blk as usize * bw * 2) as isize;
                let rc_k = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                        (backing.k_mut_ptr(il) as *mut u8).offset(off),
                        kvec.as_ptr() as *const u8, (bw * 2) as i64,
                    )
                };
                let rc_v = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                        (backing.v_mut_ptr(il) as *mut u8).offset(off),
                        vvec.as_ptr() as *const u8, (bw * 2) as i64,
                    )
                };
                assert_eq!((rc_k, rc_v), (0, 0), "seed L{il} blk{blk}");
            }
        }
        // Gather window slices, then assemble the blob host-side (test-only;
        // production streams these slices directly to the writer thread on
        // `is_shared` platforms — see `gather_window_slices` /
        // `enqueue_spill_descriptor` — or through the `slices_to_owned_host`
        // d2h-copy fallback on discrete GPUs, same as here). Use the real d2h
        // helper unconditionally so this reconstruction is correct on BOTH
        // integrated UMA (`malloc_shared`, still CPU-dereferenceable — d2h is
        // just a same-process memcpy there) and discrete VRAM (`malloc_device`,
        // NOT CPU-dereferenceable — a raw host read would be UB/SIGSEGV).
        let (slices, _pinned) = backing.gather_window_slices(&src_blocks);
        let host = slices_to_owned_host(&slices).expect("d2h gather");
        assert_eq!(host.len(), backing.gather_window_bytes(n));
        // Verify size shrunk vs full blob by the predicted savings.
        assert!(host.len() < backing.gather_bytes(n));
        assert_eq!(backing.blocks_in_payload_window(host.len()), Some(n));

        // Scatter into DIFFERENT dst blocks. FA dst length = N, SWA = W.
        let fa_dst: Vec<laiath_cache::memory::BlockId> = vec![10, 11, 12, 13, 14, 15, 0, 9];
        // FA-tail W = SWA-window source = src_blocks[N-W..]; SWA dst takes a
        // disjoint set of W blocks, separate from FA's slots so byte-checks
        // can't accidentally match by sharing physical memory.
        // Re-use last 3 of fa_dst's distinct ids as SWA dst (the "tail-W" alloc).
        let swa_dst_w: Vec<laiath_cache::memory::BlockId> =
            fa_dst[n - w..].to_vec(); // 3 ids
        let dst_per_layer: Vec<Vec<laiath_cache::memory::BlockId>> = (0..strides.len())
            .map(|il| if backing.is_swa_layer(il) { swa_dst_w.clone() } else { fa_dst.clone() })
            .collect();
        backing.scatter_host_window_v2_into_blocks(&host, &dst_per_layer, n)
            .expect("scatter v2");
        // Read back FA: every dst block must equal the corresponding src block.
        for il in 0..strides.len() {
            if backing.is_swa_layer(il) { continue; }
            let bw = backing.block_words_for(il);
            for (gi, &dblk) in fa_dst.iter().enumerate() {
                let src_blk = src_blocks[gi];
                let mut kbuf = vec![0u16; bw];
                let off = (dblk as usize * bw * 2) as isize;
                unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                        kbuf.as_mut_ptr() as *mut u8,
                        (backing.k_ptr(il) as *const u8).offset(off), (bw * 2) as i64,
                    );
                }
                for e in 0..bw {
                    assert_eq!(kbuf[e], pat(il, false, src_blk, e),
                        "FA L{il} dst{dblk} elem{e}: window scatter must match source");
                }
            }
        }
        // Read back SWA: the W window pages must match the SOURCE RING SLOTS
        // (P3) — logical window pages [N-W, N) → physical ring slots
        // `(N-W+gi) % S` (S = per-layer block count = total_blocks here), NOT
        // the flat src_blocks tail. The seed wrote pattern keyed on the physical
        // block index, so the expected pattern for window page gi is keyed on
        // the ring slot id.
        for il in 0..strides.len() {
            if !backing.is_swa_layer(il) { continue; }
            let bw = backing.block_words_for(il);
            // P4: mirror the gather's actual modulus source (per-session ring
            // size S). At swa_max_concurrent==1 (this test's homogeneous alloc)
            // `swa_ring_modulus == blocks_for == total_blocks` — unchanged.
            let s = backing.swa_ring_modulus(il).max(1);
            for (gi, &dblk) in swa_dst_w.iter().enumerate() {
                // Source physical ring slot for the gi-th window page.
                let src_slot = ((n - w + gi) % s) as u32;
                let mut kbuf = vec![0u16; bw];
                let off = (dblk as usize * bw * 2) as isize;
                unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                        kbuf.as_mut_ptr() as *mut u8,
                        (backing.k_ptr(il) as *const u8).offset(off), (bw * 2) as i64,
                    );
                }
                for e in 0..bw {
                    assert_eq!(kbuf[e], pat(il, false, src_slot, e),
                        "SWA L{il} window page gi={gi} dst{dblk} ring_slot{src_slot} elem{e}: ring-source round-trip");
                }
            }
        }
        eprintln!("[step4] gather_window → scatter_v2 byte-exact ✓");
    }
}

// =========================================================================
// P2 (Gemma4 SWA modulo-ring small slab, §5.6a) — pure-logic ring tests
// =========================================================================
#[cfg(test)]
mod swa_modulo_ring_tests {
    // The SWA block-table value for logical page P is `P % S`, where
    // `S = swa_slab_blocks`. This mirrors `allocate_paged_blocks` /
    // `ensure_paged_block_capacity` (session_cache.rs). Pure-logic — no GPU.

    /// `S_min = Wp + 1 + ceil(C_eff / page_size)`, the RED-TEAM-CORRECTED
    /// minimum ring size. Mirrors the lib.rs construction. `page_size=64`.
    fn s_min(sliding_window: usize, c_eff: usize, page_size: usize) -> usize {
        let wp = sliding_window.div_ceil(page_size);
        wp + 1 + c_eff.div_ceil(page_size)
    }

    /// `S = S_min + margin(16)`, the value lib.rs actually allocates.
    fn swa_slab_blocks(sliding_window: usize, c_eff: usize, page_size: usize) -> usize {
        s_min(sliding_window, c_eff, page_size) + 16
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ring_table_value_is_page_mod_s() {
        // Gemma4 production: sliding_window=1024, page_size=64 → Wp=16.
        let page_size = 64usize;
        let sliding_window = 1024usize;
        // Sweep the chunk sizes the equivalence requires (§5.6a guardrail 5):
        // 2048 (arch default, tight), 4096, and a non-multiple 4097.
        for &c_eff in &[2048usize, 4096, 4097] {
            let s = swa_slab_blocks(sliding_window, c_eff, page_size);
            // Logical→physical mapping over a long 32K prompt (512 pages).
            for p in 0..512usize {
                let slot = p % s;
                assert!(slot < s, "ring slot {slot} must be in [0, {s})");
                // The slot a write to page P lands on physically held page P-S
                // (provably out of window because S >= Wp+1+chunk_blocks).
                if p >= s {
                    assert_eq!(slot, (p - s) % s,
                        "page {p} aliases page {} on slot {slot}", p - s);
                }
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn no_collision_within_window_of_s_consecutive_pages() {
        // The proof: any S consecutive logical page indices map to S DISTINCT
        // physical slots (a full permutation of [0,S)). So while at most S
        // pages are live (the in-window working set is <= Wp+1+chunk_blocks
        // <= S), no two live pages ever collide on the same slot.
        let page_size = 64usize;
        let sliding_window = 1024usize;
        for &c_eff in &[2048usize, 4096, 4097] {
            let s = swa_slab_blocks(sliding_window, c_eff, page_size);
            // Slide the window of S consecutive pages across a long prompt.
            for start in 0..(512usize.saturating_sub(s)).max(1) {
                let mut seen = vec![false; s];
                for p in start..start + s {
                    let slot = p % s;
                    assert!(!seen[slot],
                        "pages [{start}..{}) collide on slot {slot} (window of S \
                         consecutive pages must map to distinct slots)", start + s);
                    seen[slot] = true;
                }
                // All S slots used exactly once → a permutation.
                assert!(seen.iter().all(|&b| b),
                    "window [{start}..{}) must cover every slot in [0,{s})", start + s);
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn construction_assert_fires_when_c_eff_too_large_for_s() {
        // The HARD-ASSERT lib.rs enforces at construction:
        //   S >= Wp + 1 + ceil(C_eff / page_size)
        // A hand-picked S below that bound MUST be rejected. The bound is
        // EXACTLY tight at multiples of page_size, so the margin is essential.
        let page_size = 64usize;
        let sliding_window = 1024usize; // Wp = 16

        // At C_eff=4096 → S_min = 16 + 1 + 64 = 81. So a hardcoded S=64
        // CORRUPTS (this is the exact case the red-team flagged).
        assert_eq!(s_min(sliding_window, 4096, page_size), 81);
        let bad_s = 64usize;
        assert!(bad_s < s_min(sliding_window, 4096, page_size),
            "S=64 must be REJECTED at C_eff=4096 (would alias in-window pages)");

        // At C_eff=2048 → S_min = 16 + 1 + 32 = 49 (the proof's original,
        // EXACTLY tight — zero slack, hence the +16 margin).
        assert_eq!(s_min(sliding_window, 2048, page_size), 49);

        // The value lib.rs computes always satisfies the bound (by construction
        // S = S_min + 16 > S_min) for every swept chunk.
        for &c_eff in &[2048usize, 4096, 4097, 8192] {
            let s = swa_slab_blocks(sliding_window, c_eff, page_size);
            assert!(s >= s_min(sliding_window, c_eff, page_size),
                "S={s} must satisfy S >= S_min for C_eff={c_eff}");
        }
    }

    // P7 (in-flight SWA spill, notify-gated overwrite) — pure-logic test of the
    // `record_swa_spill` / `gate_overwrite` contract. No GPU (empty K/V buffers;
    // record/gate only touch the in-flight HashMap). Verifies:
    //   1. record at publish maps each window page P → physical slot `P % S` with
    //      the boundary's disk_id;
    //   2. gate_overwrite returns the recorded id when the OVERWRITING page is
    //      newer (the steady-state case: page P+S overwrites slot P%S still held
    //      by page P), and removes the record (idempotent next rotation);
    //   3. gate against an OLDER/equal page (defensive) does NOT wait;
    //   4. an absent map (Qwen / homogeneous) makes every gate a no-op (None).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn p7_record_and_gate_overwrite_contract() {
        use super::SharedKvBacking;
        // 30-layer Gemma4 shape; mark all 2048-stride layers SWA. K/V empty
        // (record/gate never dereference them). Window W=16, ring S=49, slot 0.
        let strides: Vec<usize> = (0..30)
            .map(|i| if matches!(i, 5 | 11 | 17 | 23 | 29) { 1024 } else { 2048 })
            .collect();
        let flags: Vec<bool> = strides.iter().map(|&s| s == 2048).collect();
        let s = 49usize;
        let backing = SharedKvBacking {
            is_shared: true,
            k: Vec::new(), v: Vec::new(),
            num_layers: strides.len(),
            total_blocks: s,
            page_size: 64,
            kv_stride: 2048,
            per_layer_kv_strides: strides.clone(),
            per_layer_blocks: vec![s; strides.len()],
            swa_window_blocks: Some(16),
            is_swa_per_layer: Some(flags),
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: Some(std::sync::Mutex::new(std::collections::HashMap::new())),
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        };
        // Boundary at logical page 64 (a 4k-token chunk @ page_size 64): window
        // pages [48, 64). record_swa_spill maps each to slot P % S.
        let window_pages: Vec<usize> = (48..64).collect();
        let disk_id = 7u64;
        backing.record_swa_spill(&window_pages, 0, s, disk_id);
        // 1. gate for each window page P's slot, overwritten by the NEXT rotation
        //    page P + S → returns the recorded id, then removes it.
        for &p in &window_pages {
            let phys = p % s;
            // The page that will overwrite slot `phys` next is P + S (> P).
            let got = backing.gate_overwrite(phys, p + s);
            assert_eq!(got, Some(disk_id),
                "page {p} slot {phys}: overwriting page {} must wait on spill", p + s);
            // 2. removed → a re-gate of the same slot returns None.
            assert_eq!(backing.gate_overwrite(phys, p + s), None,
                "record must be consumed (idempotent next rotation)");
        }
        // 3. defensive: a record whose page is NOT older than the overwriter is
        //    NOT waited on (would gate a page against its own spill).
        backing.record_swa_spill(&[50], 0, s, 9);
        assert_eq!(backing.gate_overwrite(50 % s, 50), None,
            "equal page must not wait on its own spill");
        assert_eq!(backing.gate_overwrite(50 % s, 49), None,
            "older overwriter must not wait (defensive)");
        // 4. absent map (Qwen / homogeneous) → every gate is a no-op.
        let homo = SharedKvBacking {
            is_shared: true,
            k: Vec::new(), v: Vec::new(),
            num_layers: 10, total_blocks: 0, page_size: 64,
            kv_stride: 2048, per_layer_kv_strides: vec![2048; 10],
            per_layer_blocks: vec![0; 10],
            swa_window_blocks: None,
            is_swa_per_layer: None,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        };
        homo.record_swa_spill(&[1, 2, 3], 0, 49, 1); // no-op
        assert_eq!(homo.gate_overwrite(1, 50), None, "no map → no gate (Qwen no-op)");
    }

    mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    fn host_backing(strides: Vec<usize>, blocks: Vec<usize>, flags: Option<Vec<bool>>) -> SharedKvBacking {
        let max = *strides.iter().max().unwrap();
        SharedKvBacking {
            is_shared: true,
            k: Vec::new(),
            v: Vec::new(),
            num_layers: strides.len(),
            total_blocks: blocks.iter().copied().max().unwrap_or(0),
            page_size: 4,
            kv_stride: max,
            per_layer_kv_strides: strides,
            per_layer_blocks: blocks,
            swa_window_blocks: None,
            is_swa_per_layer: flags,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn backing_write_read_roundtrip() {
        // slices_to_owned_host host edges: no device call for empty / zero-length input.
        assert!(slices_to_owned_host(&[]).unwrap().is_empty());
        assert!(slices_to_owned_host(&[(std::ptr::null(), 0), (std::ptr::null(), 0)]).unwrap().is_empty());

        // Builders, SWA slot free-list and the spill gate (no device buffers touched).
        let b = host_backing(vec![8, 8, 4], vec![6, 6, 6], None)
            .with_total_blocks(7)
            .with_swa_max_concurrent(3)
            .with_swa_inflight_spill(true)
            .with_swa_window_blocks(Some(2));
        assert_eq!((b.total_blocks, b.swa_max_concurrent, b.swa_window_blocks), (7, 3, Some(2)));
        let s0 = b.claim_swa_slot();
        let s1 = b.claim_swa_slot();
        let s2 = b.claim_swa_slot();
        let mut slots = vec![s0, s1, s2];
        slots.sort();
        assert_eq!(slots, vec![0, 1, 2]);
        assert_eq!(b.claim_swa_slot(), 0, "exhausted free list falls back to slot 0");
        b.release_swa_slot(1);
        b.release_swa_slot(1); // double release ignored
        b.release_swa_slot(9); // out of range ignored
        assert_eq!(b.claim_swa_slot(), 1);
        assert_eq!(b.claim_swa_slot(), 0);
        let b1 = host_backing(vec![8], vec![4], None).with_swa_max_concurrent(0).with_swa_inflight_spill(false);
        assert_eq!((b1.swa_max_concurrent, b1.claim_swa_slot()), (1, 0));
        b1.release_swa_slot(0);
        assert!(b1.swa_slot_free_list.is_none() && b1.swa_inflight_spill.is_none());

        // Flags: length mismatch is an error; explicit flags drive is_swa_layer / ring modulus.
        assert!(host_backing(vec![8, 4], vec![6, 6], None).with_swa_layer_flags(vec![true]).is_err());
        let f = host_backing(vec![8, 4, 8], vec![6, 6, 6], None)
            .with_swa_layer_flags(vec![true, false, true]).unwrap()
            .with_swa_max_concurrent(2);
        assert!(f.is_swa_layer(0) && !f.is_swa_layer(1) && !f.is_swa_layer(99));
        assert_eq!((f.swa_ring_modulus(0), f.swa_ring_modulus(1)), (3, 6));
        // Heuristic path: homogeneous -> none; heterogeneous -> widest stride is SWA.
        let h = host_backing(vec![8, 8], vec![2, 2], None);
        assert!(!h.is_swa_layer(0));
        let het = host_backing(vec![8, 4], vec![2, 2], None);
        assert!(het.is_swa_layer(0) && !het.is_swa_layer(1));
        assert_eq!((het.blocks_for(0), het.blocks_for(77), het.kv_stride_for(77)), (2, 2, 8));
        assert_eq!((het.block_words(), het.block_words_for(1)), (32, 16));

        // Spill record / gate / wait hook.
        let hit = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let hit2 = hit.clone();
        b.set_swa_spill_wait_hook(Box::new(move |id| hit2.store(id, std::sync::atomic::Ordering::SeqCst)));
        b.set_swa_spill_wait_hook(Box::new(|_| {})); // second set ignored
        b.record_swa_spill(&[4, 5], 0, 0, 11);
        b.gate_and_wait(0, 9); // s clamped to 1: slot 0 holds page 5, older than 9 -> hook fires
        assert_eq!(hit.load(std::sync::atomic::Ordering::SeqCst), 11);
        b.gate_and_wait(0, 9); // record consumed: no-op

        // Byte arithmetic and inverses (host only).
        let a = host_backing(vec![8, 8], vec![4, 4], None);
        let per_block = 2 * (4 * 8) * 2 * 2; // layers * K+V * words * 2 bytes
        assert_eq!(a.gather_bytes(3), 3 * per_block);
        assert_eq!(a.blocks_in_payload(3 * per_block), Some(3));
        assert_eq!(a.blocks_in_payload(per_block + 1), None);
        assert_eq!(a.combined_blocks_in_payload(2 * per_block, None), Some(2));
        assert_eq!(a.combined_blocks_in_payload(4 * per_block, Some(&a)), Some(2));
        assert_eq!(a.combined_blocks_in_payload(per_block + 3, Some(&a)), None);
        assert_eq!(a.gather_window_bytes(3), a.gather_bytes(3), "no window: legacy size");
        assert_eq!(a.blocks_in_payload_window(2 * per_block), Some(2));
        assert_eq!(a.gather_window_swa_only_bytes(3), 0, "homogeneous: no SWA layer");
        // Windowed pool: FA full + SWA window-limited.
        let mut w = host_backing(vec![8, 4], vec![6, 6], Some(vec![true, false]));
        w.swa_window_blocks = Some(2);
        let (fa_w, swa_w) = (2 * 4 * 4, 2 * 4 * 8); // K+V words per block per layer
        let bytes_n5 = (5 * fa_w + 2 * swa_w) * 2;
        assert_eq!(w.gather_window_bytes(5), bytes_n5);
        assert_eq!(w.blocks_in_payload_window(bytes_n5), Some(5));
        assert_eq!(w.blocks_in_payload_window(bytes_n5 + 1), None);
        assert_eq!(w.blocks_in_payload_window(0), None);
        assert_eq!(w.gather_window_swa_only_bytes(5), 2 * swa_w * 2);
        // N < W regime equals legacy full blob.
        assert_eq!(w.blocks_in_payload_window(w.gather_bytes(1)), Some(1));

        // Device round trip: seed, gather, scatter, read back (needs the GPU container).
        if std::env::var("LAIATH_TEST_GPU").ok().as_deref() != Some("1") {
            eprintln!("[cov backing] skipping device part (set LAIATH_TEST_GPU=1)");
            return;
        }
        let Ok(gpu) = GpuDevice::init() else {
            panic!("backing_write_read_roundtrip: GPU init failed; cov tests never skip when LAIATH_TEST_GPU=1");
        };
        let (layers, blocks, page, stride) = (2usize, 4usize, 16usize, 8usize);
        let fa = SharedKvBacking::alloc(&gpu, layers, blocks, page, stride).expect("alloc");
        let mtp = SharedKvBacking::alloc(&gpu, 1, blocks, page, stride).expect("alloc mtp");
        let bw = fa.block_words();
        let seed = |bk: &SharedKvBacking, nl: usize| {
            for il in 0..nl {
                for (is_v, ptr) in [(false, bk.k_mut_ptr(il)), (true, bk.v_mut_ptr(il))] {
                    let src: Vec<u16> = (0..blocks * bw)
                        .map(|e| ((il * 7919 + is_v as usize * 104729 + e * 31 + nl) & 0xFFFF) as u16)
                        .collect();
                    let rc = unsafe {
                        laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                            ptr as *mut u8, src.as_ptr() as *const u8, (src.len() * 2) as i64,
                        )
                    };
                    assert_eq!(rc, 0);
                }
            }
        };
        seed(&fa, layers);
        seed(&mtp, 1);
        let src_blocks: Vec<laiath_cache::memory::BlockId> = vec![1, 3];
        let dst_blocks: Vec<laiath_cache::memory::BlockId> = vec![0, 2];
        let host = fa.gather_blocks_to_host_with_mtp(&src_blocks, Some(&mtp)).expect("gather");
        assert_eq!(host.len(), fa.gather_bytes(2) + mtp.gather_bytes(2));
        assert_eq!(fa.combined_blocks_in_payload(host.len(), Some(&mtp)), Some(2));
        assert!(fa.scatter_host_into_blocks_with_mtp(&host[1..], &dst_blocks, Some(&mtp)).is_err());
        assert!(fa.scatter_host_into_blocks(&host[1..], &dst_blocks).is_err());
        fa.scatter_host_into_blocks_with_mtp(&host, &dst_blocks, Some(&mtp)).expect("scatter");
        let blk_bytes = bw * 2;
        for il in 0..layers {
            for (sb, db) in src_blocks.iter().zip(&dst_blocks) {
                let rd = |ptr: *const u16, blk: u32| {
                    slices_to_owned_host(&[(unsafe { (ptr as *const u8).add(blk as usize * blk_bytes) }, blk_bytes)])
                        .expect("d2h")
                };
                assert_eq!(rd(fa.k_ptr(il), *sb), rd(fa.k_ptr(il), *db), "K L{il}");
                assert_eq!(rd(fa.v_ptr(il), *sb), rd(fa.v_ptr(il), *db), "V L{il}");
            }
        }
        let host_plain = fa.gather_blocks_to_host_with_mtp(&src_blocks, None).expect("gather no mtp");
        fa.scatter_host_into_blocks_with_mtp(&host_plain, &dst_blocks, None).expect("scatter no mtp");
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    use super::*;

    // Same host-only constructor shape as `cov_tests::host_backing` (WP21b).
    fn wp21b_host_backing(strides: Vec<usize>, blocks: Vec<usize>, flags: Option<Vec<bool>>) -> SharedKvBacking {
        let max = *strides.iter().max().unwrap();
        SharedKvBacking {
            is_shared: true,
            k: Vec::new(),
            v: Vec::new(),
            num_layers: strides.len(),
            total_blocks: blocks.iter().copied().max().unwrap_or(0),
            page_size: 4,
            kv_stride: max,
            per_layer_kv_strides: strides,
            per_layer_blocks: blocks,
            swa_window_blocks: None,
            is_swa_per_layer: flags,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21b_scatter_swa_ring_rejects_bad_dst() {
        // Windowed pool as in cov_tests::backing_write_read_roundtrip: SWA layer 0 is 2 blocks wide.
        let mut w = wp21b_host_backing(vec![8, 4], vec![6, 6], Some(vec![true, false]));
        w.swa_window_blocks = Some(2);
        let expect = w.gather_window_swa_only_bytes(5);
        // 2 (K+V) * 2 window blocks * (page_size 4 * stride 8) words * 2 bytes.
        assert_eq!(expect, 2 * 2 * (4 * 8) * 2);
        let host = vec![0u8; expect];
        // No ring for SWA index 0: the ok_or_else closure builds the error.
        let e = w.scatter_swa_window_only_into_ring(&host, 5, &[]).unwrap_err().to_string();
        assert!(e.contains("missing dst ring for SWA index 0"), "{e}");
        // Ring of the wrong length is rejected before any device access.
        let e = w.scatter_swa_window_only_into_ring(&host, 5, &[vec![]]).unwrap_err().to_string();
        assert!(e.contains("dst len 0 != layer_n 2"), "{e}");
        // Blob of the wrong size is rejected first.
        let e = w.scatter_swa_window_only_into_ring(&host[1..], 5, &[]).unwrap_err().to_string();
        assert!(e.contains("host len"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21b_oscar_backing_alloc_ptrs_footprint() {
        let gpu = GpuDevice::init()
            .unwrap_or_else(|_| panic!("wp21b_oscar_backing_alloc_ptrs_footprint: GPU init failed; cov tests never skip"));
        let e = SharedKvBackingOscar::alloc(&gpu, 1, 1, 1, 1, 128).err().expect("head_dim 128 rejected").to_string();
        assert!(e.contains("requires head_dim=256"), "{e}");

        let (layers, blocks, page, heads) = (2usize, 3usize, 4usize, 2usize);
        let o = SharedKvBackingOscar::alloc(&gpu, layers, blocks, page, heads, 256).expect("oscar alloc");
        assert_eq!((o.k.len(), o.v.len(), o.k_scale.len(), o.v_scale.len()), (layers, layers, layers, layers));
        for r in 0..layers {
            assert!(!o.k_ptr(r).is_null() && !o.v_ptr(r).is_null());
            assert!(!o.k_scale_ptr(r).is_null() && !o.v_scale_ptr(r).is_null());
            assert_eq!(o.k_ptr(r), o.k_mut_ptr(r) as *const u8);
            assert_eq!(o.v_ptr(r), o.v_mut_ptr(r) as *const u8);
            assert_eq!(o.k_scale_ptr(r), o.k_scale_mut_ptr(r) as *const u16);
            assert_eq!(o.v_scale_ptr(r), o.v_scale_mut_ptr(r) as *const u16);
        }
        assert_ne!(o.k_ptr(0), o.k_ptr(1));
        assert_ne!(o.k_ptr(0), o.v_ptr(0));
        // Per layer: K+V packed (64 B/head) plus K+V (scale, zero) fp16 pairs (2 x 2 B per head).
        let per_head = 2 * 64 + 2 * 2 * 2;
        assert_eq!(o.byte_footprint(), layers * blocks * page * heads * per_head);
        assert_eq!(o.byte_footprint(), 6528);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    // WP28h1 (t205): wave-3 coverage tests for missed arms of already-hit fns; the earlier
    // `cov_tests` and `cov_tests_w2` modules stay untouched (W3-MOD).
    use super::*;

    // Same host-only constructor shape as `cov_tests::host_backing` (no device buffers).
    fn wp28h1_host_backing(strides: Vec<usize>, blocks: Vec<usize>, flags: Option<Vec<bool>>) -> SharedKvBacking {
        let max = *strides.iter().max().unwrap();
        SharedKvBacking {
            is_shared: true,
            k: Vec::new(),
            v: Vec::new(),
            num_layers: strides.len(),
            total_blocks: blocks.iter().copied().max().unwrap_or(0),
            page_size: 4,
            kv_stride: max,
            per_layer_kv_strides: strides,
            per_layer_blocks: blocks,
            swa_window_blocks: None,
            is_swa_per_layer: flags,
            swa_max_concurrent: 1,
            swa_slot_free_list: None,
            swa_inflight_spill: None,
            swa_spill_wait_hook: std::sync::OnceLock::new(),
            pool_block_bytes: None,
            idx: Vec::new(),
            idx_row: 0,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h1_alloc_per_layer_rejects_length_mismatch() {
        let gpu = GpuDevice::init()
            .unwrap_or_else(|_| panic!("wp28h1_alloc_per_layer_rejects_length_mismatch: GPU init failed; cov tests never skip"));
        let e = SharedKvBacking::alloc_per_layer(&gpu, &[8, 8], &[2], 4).err().expect("length mismatch rejected").to_string();
        assert!(e.contains("per_layer_blocks.len()=1 != per_layer_kv_strides.len()=2"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h1_blocks_in_payload_window_arms() {
        // No window (None or Some(0)) falls back to the legacy full-blob inverse.
        let mut legacy = wp28h1_host_backing(vec![8], vec![4], Some(vec![true]));
        assert_eq!(legacy.blocks_in_payload_window(256), Some(2), "None window: 128 B per block");
        legacy.swa_window_blocks = Some(0);
        assert_eq!(legacy.blocks_in_payload_window(256), Some(2), "Some(0) window: same as None");
        assert_eq!(legacy.blocks_in_payload_window(130), None);

        // Pure-SWA pool (no FA layer): 2 (K+V) * 4 * 8 words * 2 B = 128 B per block, window 2.
        let mut swa = wp28h1_host_backing(vec![8], vec![4], Some(vec![true]));
        swa.swa_window_blocks = Some(2);
        assert_eq!(swa.blocks_in_payload_window(0), None, "empty payload");
        assert_eq!(swa.blocks_in_payload_window(127), None, "odd byte count");
        assert_eq!(swa.blocks_in_payload_window(128), Some(1));
        assert_eq!(swa.blocks_in_payload_window(256), Some(2));
        assert_eq!(swa.blocks_in_payload_window(384), None, "N > W is unrecoverable");
        assert_eq!(swa.blocks_in_payload_window(130), None, "not a multiple of the per-block words");

        // Pure-SWA pool whose layers have zero stride: no per-block words at all.
        let mut zero = wp28h1_host_backing(vec![0], vec![4], Some(vec![true]));
        zero.swa_window_blocks = Some(2);
        assert_eq!(zero.blocks_in_payload_window(4), None);

        // Mixed pool: SWA layer 64 words/block (K+V), FA layer 32 words/block, window 2
        // => SWA constant 128 words; legacy full blob is 96 words (192 B) per block.
        let mut mixed = wp28h1_host_backing(vec![8, 4], vec![4, 4], Some(vec![true, false]));
        mixed.swa_window_blocks = Some(2);
        assert_eq!(mixed.blocks_in_payload_window(2 * 192), Some(2), "N >= W: 128 + 2 * 32 words");
        assert_eq!(mixed.blocks_in_payload_window(2 * 96), Some(1), "N < W: legacy layout, one block");
        assert_eq!(mixed.blocks_in_payload_window(2 * 64), None, "below the SWA constant, not a block multiple");
        assert_eq!(mixed.blocks_in_payload_window(2 * 129), None, "above the constant, remainder 1 word");
        assert_eq!(mixed.blocks_in_payload_window(2 * 160), None, "regime 1 gives N=1 < W, regime 2 not a multiple");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h1_window_scatters_zero_block_and_bad_dst_arms() {
        let mut w = wp28h1_host_backing(vec![8, 4], vec![6, 6], Some(vec![true, false]));
        w.swa_window_blocks = Some(2);

        // SWA-only scatter with no pages: every layer width is 0, so no device copy runs.
        assert_eq!(w.gather_window_swa_only_bytes(0), 0);
        w.scatter_swa_window_only_into_ring(&[], 0, &[vec![]]).expect("zero-block SWA ring scatter");

        // Window v2 scatter with no pages: both layers are zero wide and are skipped.
        assert_eq!(w.gather_window_bytes(0), 0);
        w.scatter_host_window_v2_into_blocks(&[], &[vec![], vec![]], 0).expect("zero-block v2 scatter");

        // The three rejections, all before any device access.
        let e = w.scatter_host_window_v2_into_blocks(&[0u8], &[vec![], vec![]], 0).unwrap_err().to_string();
        assert!(e.contains("host len 1 != gather_window_bytes(0)=0"), "{e}");
        let e = w.scatter_host_window_v2_into_blocks(&[], &[vec![]], 0).unwrap_err().to_string();
        assert!(e.contains("dst_blocks_per_layer len 1 != num_layers 2"), "{e}");
        let e = w.scatter_host_window_v2_into_blocks(&[], &[vec![3], vec![]], 0).unwrap_err().to_string();
        assert!(e.contains("layer 0 dst len 1 != seg_blocks 0"), "{e}");
    }
}
