// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ADR-018 Change B — `GdnPertokPool`: pool the per-token GDN/conv state
//! rollback snapshots by in-flight slot instead of by session.
//!
//! Moves `gdn_states_pertok_f32` / `gdn_conv_states_pertok_bf16` (and the
//! conditional bf16 state snapshot) out of `GpuSessionCache` into a
//! driver-owned pool sized `slots * m_cap` rows per GDN layer, instead of
//! one full-size copy per session. See
//! `018-dflash2-cb-n4-memory-gap.md` (removed) §4 "Change B".
//!
//! `slots` is the size of the LARGEST co-batch group that can ever be built
//! in a single round — **not** the engine's `max_concurrent`, and not a
//! persistent per-session identity. Slot lifetime is intra-round-only:
//! written by a batched-verify kernel launch, then read exactly once
//! immediately after by `rollback_gdn_to_committed`, in the same call, on
//! the same in-order GPU queue; it is never read across a round boundary or
//! by a different session's call. MTP's co-batched
//! `batched_verify_n_sessions_m_qwen` writes all co-batched sessions'
//! snapshots in one launch, so `slots` must cover the MTP scratch-pool size
//! when MTP is active. DFlash2 sizes `slots` to its co-batch round width
//! (`dflash2_round_slots` in `lib.rs`, capped at `max_concurrent`) and
//! assigns slots by POSITION within the current co-batch group, reused
//! every group — ADR-017 §9 Gate G3-c already ran N=4 sessions sharing GDN
//! slot 0 across in-order rounds and got byte-identical output vs. solo,
//! which is the existing empirical proof this reuse is safe. Getting this
//! wrong for MTP (whose own convention requires cross-round slot stability,
//! see `model/forward/qwen/verify.rs`) is silent cross-session GDN-state
//! corruption, not a missed optimization — see the ADR's §8 risk 3a.
//!
//! Safety rests on the same two properties `MtpScratchPool` already
//! depends on: a single driver thread, and one in-order SYCL queue (so a
//! slot's snapshot write can't overtake its own rollback read). Unlike
//! `MtpScratchPool`, this pool has no `acquire`/`release` double-hold guard
//! of its own — the actual safety mechanism is the call-site distinctness
//! `assert!` in `verify.rs` (`batched_verify_n_sessions_m_qwen`'s pairwise-
//! distinct-`slots` check plus both entry points' `slot < pool.slots()`
//! bound check), which covers the one call pattern that exists today (a
//! single batched call's slots are asserted distinct). ADR-018 §4/§8 risk 2
//! originally proposed pool-owned `acquire`/`release` as a second, broader
//! guard (also catching a solo call's slot overlapping a concurrently-held
//! batched round's slot); that was never wired into `state.rs`'s
//! `step_spec_verify`/`step_spec_verify_batched` and was removed as dead
//! code per CLAUDE.md §2 rather than left unwired.

#![cfg(feature = "sycl")]

use std::sync::atomic::{AtomicBool, Ordering};

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

use crate::{memtrace_alloc, memtrace_free};

/// Driver-owned pool of per-token GDN/conv rollback snapshots, sized
/// `slots * m_cap` rows per GDN layer instead of one copy per session.
pub struct GdnPertokPool {
    /// Number of sessions whose verify may be simultaneously in flight.
    slots: usize,
    /// M the per-token state scratch is sized for (grows monotonically).
    m_cap: usize,
    /// Per-GDN-layer f32 state slot count (== `gdn_states[i].len()` on any
    /// session — invariant across sessions for a given loaded model).
    state_sz: Vec<usize>,
    /// Per-GDN-layer conv slot count (== `gdn_conv_states[i].len()`).
    conv_sz: Vec<usize>,
    /// #819 parity f32 per-token GDN state snapshots
    /// [slots, M_cap, n_heads, s_v, s_k] per GDN layer. Populated whenever
    /// the f32-carrier verify kernel is active (the common case).
    pub state_f32: Vec<DeviceBuffer<f32>>,
    /// C-PCONV: f32 per-token conv1d state rows [slots, M_cap, conv_sz] per GDN
    /// layer, written directly by the rotated batched verify entry
    /// (`gdn_forward_batched_decode_rot`). Allocated with `state_f32`.
    pub conv_f32: Vec<DeviceBuffer<f32>>,
    /// Per-token conv1d state snapshots [slots, M_cap, channels, 3] per
    /// GDN layer. Always allocated once GDN layers exist — the conv
    /// snapshot is unconditionally written/read regardless of carrier.
    pub conv_bf16: Vec<DeviceBuffer<u16>>,
    /// Legacy bf16-carrier per-token state snapshots. EMPTY unless the f32
    /// carrier is unavailable (ADR-018 Change A: `LAIATH_GDN_VERIFY_F32STATE=0`
    /// or `(s_k, s_v) != (128, 128)`).
    pub state_bf16: Vec<DeviceBuffer<u16>>,
    /// Bytes currently attributed to `Tag::Gdn` by this pool's allocations
    /// (for the symmetric `memtrace_free!` on regrow).
    memtrace_bytes: usize,
    /// RT-38: set by the rotated verify after its last GDN layer returned Ok;
    /// rollback restores conv from `conv_f32` when it is set. C-POOLF: one flag
    /// per slot, so N sessions each restore their own conv_f32 rows. Atomics so
    /// the `&self` rollback can take it.
    f32_rows_written: Vec<AtomicBool>,
}

/// Bytes `GdnPertokPool::ensure_cap` allocates for one GDN layer at `slots` x `m` rows:
/// bf16 state rows (only for the legacy bf16 verify: f32 state off or a state shape other than
/// 128x128), bf16 conv rows, and with the f32 verify the f32 state and f32 conv rows.
pub(crate) fn pertok_layer_bytes(
    slots: usize,
    m: usize,
    state_sz: usize,
    conv_sz: usize,
    f32state_verify: bool,
    s_k: usize,
    s_v: usize,
) -> usize {
    let mut bytes: usize = 0;
    if !f32state_verify || (s_k, s_v) != (128, 128) {
        bytes += slots * m * state_sz * std::mem::size_of::<u16>();
    }
    bytes += slots * m * conv_sz * std::mem::size_of::<u16>();
    if f32state_verify {
        bytes += slots * m * state_sz * std::mem::size_of::<f32>();
        bytes += slots * m * conv_sz * std::mem::size_of::<f32>();
    }
    bytes
}

/// The safe device budget `ensure_cap` refuses above: `LAIATH_SAFE_USM_MB` (whole MiB) when it
/// parses, else 0.95 x device global memory.
pub(crate) fn safe_usm_budget_bytes(safe_usm_mb: Option<&str>, global_mem_bytes: usize) -> usize {
    safe_usm_mb
        .and_then(|v| v.parse::<usize>().ok())
        .map(|mb| mb * 1024 * 1024)
        .unwrap_or((global_mem_bytes as f64 * 0.95) as usize)
}

impl GdnPertokPool {
    /// Create an empty pool sized for `slots` simultaneously in-flight
    /// sessions. Buffers are allocated lazily on the first `ensure_cap`
    /// call (mirrors the old per-session `ensure_gdn_pertok_cap` laziness).
    pub fn new(slots: usize) -> Self {
        assert!(slots >= 1, "GdnPertokPool: slots must be >= 1");
        Self {
            slots,
            m_cap: 0,
            state_sz: Vec::new(),
            conv_sz: Vec::new(),
            state_f32: Vec::new(),
            conv_f32: Vec::new(),
            conv_bf16: Vec::new(),
            state_bf16: Vec::new(),
            memtrace_bytes: 0,
            f32_rows_written: (0..slots).map(|_| AtomicBool::new(false)).collect(),
        }
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn m_cap(&self) -> usize {
        self.m_cap
    }

    /// Number of GDN layers the pool is currently sized for (0 until the
    /// first `ensure_cap`, or permanently 0 for a GDN-less model).
    pub fn n_gdn(&self) -> usize {
        self.state_sz.len()
    }

    /// Ensure the per-token GDN + conv state scratch is sized for at least
    /// `m` tokens across all `self.slots` slots. `gdn_states_ref` /
    /// `gdn_conv_states_ref` are any live session's `gdn_states` /
    /// `gdn_conv_states` buffers — used ONLY to read per-layer sizes
    /// (`n_heads*s_v*s_k`, `channels*3`), which are invariant across
    /// sessions for a given loaded model.
    ///
    /// Preserves ADR-018 Change A's allocation condition VERBATIM: the
    /// legacy bf16 per-token state snapshot is allocated only when the
    /// f32-carrier verify is unavailable (`LAIATH_GDN_VERIFY_F32STATE=0`,
    /// read fresh here as before, or `(s_k, s_v) != (128, 128)`).
    pub fn ensure_cap(
        &mut self,
        gpu: &GpuDevice,
        gdn_states_ref: &[DeviceBuffer<f32>],
        gdn_conv_states_ref: &[DeviceBuffer<f32>],
        m: usize,
        s_k: usize,
        s_v: usize,
    ) -> Result<(), anyhow::Error> {
        if m <= self.m_cap {
            return Ok(());
        }
        // `n_gdn` is derived from `gdn_states_ref.len()` (the f32 carrier), not
        // `gdn_states_bf16.len()` — the two only agree while `bf16_act::is_enabled()`
        // is hardcoded `true` (`bf16_act.rs:43-45`); if that ever becomes
        // configurable, this derivation needs revisiting.
        let n_gdn = gdn_states_ref.len();
        if n_gdn == 0 {
            return Ok(());
        }

        // Discount the previous pertok bytes from Tag::Gdn before the
        // Vec::clear below drops those DeviceBuffers (low-level free hits
        // Tag::Other without a symmetric memtrace_free!).
        if self.memtrace_bytes > 0 {
            memtrace_free!(scope = "session_cache.gdn_pertok_bf16", bytes = self.memtrace_bytes, device = "gpu");
        }
        self.state_bf16.clear();
        self.conv_bf16.clear();
        self.state_f32.clear();
        self.conv_f32.clear();
        // The f32 conv rows are gone: a pending flag no longer points at data.
        for f in &self.f32_rows_written {
            f.store(false, Ordering::Relaxed);
        }
        self.state_sz.clear();
        self.conv_sz.clear();

        // #819 parity: f32 per-token GDN state snapshots (for the
        // f32-carrier verify kernel). Enabled by default; opt out with
        // LAIATH_GDN_VERIFY_F32STATE=0 (falls back to the legacy bf16
        // verify) — same env var, read fresh here, as the pre-Change-B
        // `session_cache.rs::ensure_gdn_pertok_cap`.
        let f32state_verify = std::env::var("LAIATH_GDN_VERIFY_F32STATE").ok().as_deref() != Some("0");

        // Pre-allocation feasibility guard: compute the total intended byte
        // size of what the per-layer loop below is about to `gpu.alloc`
        // (mirroring that loop's own per-buffer arithmetic) BEFORE any
        // `gpu.alloc` call runs, and refuse loudly rather than letting an
        // oversized `--max-concurrent`/`--dflash2-cobatch-width` combination
        // walk into a device-level OOM/fault mid-allocation. Same
        // `LAIATH_SAFE_USM_MB` / 0.95-fraction convention as `state.rs`'s
        // DFlash2 pre-flight over-commit guard (ADR-016 Change 6,
        // ~state.rs:7364-7367).
        let mut intended_bytes: usize = 0;
        for gdn_idx in 0..n_gdn {
            let state_sz = gdn_states_ref[gdn_idx].len();
            let conv_sz = gdn_conv_states_ref[gdn_idx].len();
            intended_bytes += pertok_layer_bytes(self.slots, m, state_sz, conv_sz, f32state_verify, s_k, s_v);
        }
        let (current_usage_bytes, _peak_bytes) = laiath_kernels::vram_tracker::snapshot();
        let global_mem_bytes = gpu.global_mem_size() as usize;
        let safe_budget_bytes =
            safe_usm_budget_bytes(std::env::var("LAIATH_SAFE_USM_MB").ok().as_deref(), global_mem_bytes);
        if current_usage_bytes + intended_bytes > safe_budget_bytes {
            return Err(anyhow::anyhow!(
                "GdnPertokPool::ensure_cap: refusing to allocate {:.1} MB of GDN per-token \
                 rollback-snapshot scratch ({} slots x {m} tokens) on top of {:.1} MB already \
                 live — would exceed the safe device budget of {:.1} MB. Reduce \
                 --max-concurrent and/or --dflash2-cobatch-width (or the equivalent \
                 LAIATH_DFLASH2_COBATCH_WIDTH env override) so fewer sessions/rounds are \
                 co-batched simultaneously.",
                intended_bytes as f64 / (1024.0 * 1024.0),
                self.slots,
                current_usage_bytes as f64 / (1024.0 * 1024.0),
                safe_budget_bytes as f64 / (1024.0 * 1024.0),
            ));
        }

        let mut mt_state_total: usize = 0;
        let mut mt_conv_total: usize = 0;
        let mut mt_state_f32_total: usize = 0;
        let mut mt_conv_f32_total: usize = 0;
        for gdn_idx in 0..n_gdn {
            let state_sz = gdn_states_ref[gdn_idx].len();
            let conv_sz = gdn_conv_states_ref[gdn_idx].len();
            self.state_sz.push(state_sz);
            self.conv_sz.push(conv_sz);
            // ADR-018 Change A (verbatim): the bf16 per-token state
            // snapshot is only ever written by the legacy bf16-carrier
            // verify kernel, reached only when the f32-carrier verify is
            // unavailable (opted out, or unsupported for this shape).
            if !f32state_verify || (s_k, s_v) != (128, 128) {
                self.state_bf16.push(gpu.alloc::<u16>(self.slots * m * state_sz)?);
                mt_state_total += self.slots * m * state_sz;
            }
            self.conv_bf16.push(gpu.alloc::<u16>(self.slots * m * conv_sz)?);
            mt_conv_total += self.slots * m * conv_sz;
            if f32state_verify {
                self.state_f32.push(gpu.alloc::<f32>(self.slots * m * state_sz)?);
                mt_state_f32_total += self.slots * m * state_sz;
                self.conv_f32.push(gpu.alloc::<f32>(self.slots * m * conv_sz)?);
                mt_conv_f32_total += self.slots * m * conv_sz;
            }
        }
        let mt_new_pertok: usize = (mt_state_total + mt_conv_total) * 2 + (mt_state_f32_total + mt_conv_f32_total) * 4;
        memtrace_alloc!(scope = "session_cache.gdn_pertok_bf16", bytes = mt_new_pertok, device = "gpu");
        self.memtrace_bytes = mt_new_pertok;
        self.m_cap = m;
        Ok(())
    }

    /// `true` iff the f32-carrier per-token snapshot is populated and
    /// covers `n_gdn_ref` GDN layers (mirrors the pre-Change-B
    /// `gdn_states_pertok_f32.len() == gdn_states.len()` check).
    pub fn use_f32_state(&self, n_gdn_ref: usize) -> bool {
        !self.state_f32.is_empty()
            && self.state_f32.len() == n_gdn_ref
            && self.conv_f32.len() == n_gdn_ref
    }

    /// Mark that the rotated verify wrote the f32 conv/state rows of `slot`.
    pub fn mark_f32_rows_written(&self, slot: usize) {
        self.f32_rows_written[slot].store(true, Ordering::Relaxed);
    }

    /// Return and clear the flag of `slot` (C-POOLF: per-slot, RT-38).
    pub fn take_f32_rows_written(&self, slot: usize) -> bool {
        self.f32_rows_written[slot].swap(false, Ordering::Relaxed)
    }

    /// `true` iff the legacy bf16 per-token state snapshot is populated
    /// and covers `n_gdn_ref` GDN layers.
    pub fn bf16_state_present(&self, n_gdn_ref: usize) -> bool {
        self.state_bf16.len() == n_gdn_ref
    }

    fn row_offset(&self, slot: usize, layer_sz: usize) -> usize {
        debug_assert!(slot < self.slots, "GdnPertokPool: slot {slot} >= slots {}", self.slots);
        slot * self.m_cap * layer_sz
    }

    /// Base pointer (element 0 of `slot`'s region) into the f32 per-token
    /// state snapshot for GDN layer `gdn_idx`.
    pub fn state_f32_ptr(&self, gdn_idx: usize, slot: usize) -> *const f32 {
        unsafe {
            self.state_f32[gdn_idx]
                .as_ptr()
                .add(self.row_offset(slot, self.state_sz[gdn_idx]))
        }
    }

    pub fn state_f32_mut_ptr(&self, gdn_idx: usize, slot: usize) -> *mut f32 {
        unsafe {
            self.state_f32[gdn_idx]
                .as_mut_ptr()
                .add(self.row_offset(slot, self.state_sz[gdn_idx]))
        }
    }

    /// Base pointer into the f32 per-token conv rows (row stride conv_sz) for
    /// GDN layer `gdn_idx` (C-PCONV).
    pub fn conv_f32_mut_ptr(&self, gdn_idx: usize, slot: usize) -> *mut f32 {
        unsafe {
            self.conv_f32[gdn_idx]
                .as_mut_ptr()
                .add(self.row_offset(slot, self.conv_sz[gdn_idx]))
        }
    }

    pub fn conv_f32_ptr(&self, gdn_idx: usize, slot: usize) -> *const f32 {
        self.conv_f32_mut_ptr(gdn_idx, slot) as *const f32
    }

    /// Base pointer into the legacy bf16 per-token state snapshot for GDN
    /// layer `gdn_idx`. Callers must check `bf16_state_present` first.
    pub fn state_bf16_ptr(&self, gdn_idx: usize, slot: usize) -> *const u16 {
        unsafe {
            self.state_bf16[gdn_idx]
                .as_ptr()
                .add(self.row_offset(slot, self.state_sz[gdn_idx]))
        }
    }

    pub fn state_bf16_mut_ptr(&self, gdn_idx: usize, slot: usize) -> *mut u16 {
        unsafe {
            self.state_bf16[gdn_idx]
                .as_mut_ptr()
                .add(self.row_offset(slot, self.state_sz[gdn_idx]))
        }
    }

    /// Base pointer into the conv1d per-token snapshot for GDN layer
    /// `gdn_idx`.
    pub fn conv_bf16_ptr(&self, gdn_idx: usize, slot: usize) -> *const u16 {
        unsafe {
            self.conv_bf16[gdn_idx]
                .as_ptr()
                .add(self.row_offset(slot, self.conv_sz[gdn_idx]))
        }
    }

    pub fn conv_bf16_mut_ptr(&self, gdn_idx: usize, slot: usize) -> *mut u16 {
        unsafe {
            self.conv_bf16[gdn_idx]
                .as_mut_ptr()
                .add(self.row_offset(slot, self.conv_sz[gdn_idx]))
        }
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    /// Set `LAIATH_GDN_VERIFY_F32STATE=0` and `LAIATH_SAFE_USM_MB=safe_mb`, run `f`, then
    /// restore both env vars in the same call (W2-GLOBAL).
    fn wp22b1_with_env<R>(safe_mb: &str, f: impl FnOnce() -> R) -> R {
        let old_f = std::env::var("LAIATH_GDN_VERIFY_F32STATE").ok();
        let old_s = std::env::var("LAIATH_SAFE_USM_MB").ok();
        unsafe { std::env::set_var("LAIATH_GDN_VERIFY_F32STATE", "0") };
        unsafe { std::env::set_var("LAIATH_SAFE_USM_MB", safe_mb) };
        let r = f();
        match old_f {
            Some(v) => unsafe { std::env::set_var("LAIATH_GDN_VERIFY_F32STATE", v) },
            None => unsafe { std::env::remove_var("LAIATH_GDN_VERIFY_F32STATE") },
        }
        match old_s {
            Some(v) => unsafe { std::env::set_var("LAIATH_SAFE_USM_MB", v) },
            None => unsafe { std::env::remove_var("LAIATH_SAFE_USM_MB") },
        }
        r
    }

    /// C-POOLF: the f32-rows-written flag is per slot (CPU only, no device call).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_pertok_pool_f32_flag_per_slot() {
        let pool = GdnPertokPool::new(4);
        pool.mark_f32_rows_written(0);
        pool.mark_f32_rows_written(2);
        assert!(pool.take_f32_rows_written(2));
        assert!(pool.take_f32_rows_written(0));
        assert!(!pool.take_f32_rows_written(1));
        assert!(!pool.take_f32_rows_written(0), "take clears the flag");
        pool.mark_f32_rows_written(3);
        assert!(!pool.take_f32_rows_written(2), "other slots are untouched");
        assert!(pool.take_f32_rows_written(3));
    }

    /// Legacy bf16 carrier: `ensure_cap` parses the numeric `LAIATH_SAFE_USM_MB` (closures
    /// @186 @187) and allocates `state_bf16`; `state_bf16_ptr` / `state_bf16_mut_ptr`
    /// (@272 @280) return `base + slot * m_cap * state_sz` by construction.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp22b1_pertok_pool_bf16_state_ptrs() {
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        let states = [gpu.alloc::<f32>(64).unwrap(), gpu.alloc::<f32>(32).unwrap()];
        let convs = [gpu.alloc::<f32>(12).unwrap(), gpu.alloc::<f32>(12).unwrap()];
        let mut pool = GdnPertokPool::new(2);
        wp22b1_with_env("1000000", || {
            pool.ensure_cap(&gpu, &states, &convs, 3, 128, 128).unwrap();
        });
        assert_eq!(pool.m_cap(), 3);
        assert_eq!(pool.n_gdn(), 2);
        assert!(pool.bf16_state_present(2));
        assert!(!pool.use_f32_state(2), "f32 carrier opted out");
        for (g, sz) in [(0usize, 64usize), (1, 32)] {
            for slot in 0..2usize {
                let want = unsafe { pool.state_bf16[g].as_ptr().add(slot * 3 * sz) };
                assert_eq!(pool.state_bf16_ptr(g, slot), want, "g={g} slot={slot}");
                assert_eq!(pool.state_bf16_mut_ptr(g, slot) as *const u16, want, "mut g={g} slot={slot}");
            }
        }
    }

    /// The shared per-token byte formula and safe budget that `ensure_cap` and the DFlash2 radix
    /// fit check both use (pure, no device).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pertok_bytes_and_budget_rows() {
        assert_eq!(pertok_layer_bytes(2, 8, 786432, 30720, true, 128, 128), 53_280_768);
        assert_eq!(
            pertok_layer_bytes(2, 8, 786432, 30720, false, 128, 128),
            16 * (786432 * 2 + 30720 * 2)
        );
        assert_eq!(pertok_layer_bytes(1, 1, 10, 3, true, 64, 128), 10 * 2 + 3 * 2 + 10 * 4 + 3 * 4);
        assert_eq!(safe_usm_budget_bytes(Some("100"), 1 << 30), 100 << 20);
        assert_eq!(safe_usm_budget_bytes(None, 1000), 950);
        assert_eq!(safe_usm_budget_bytes(Some("x"), 1000), 950);
    }

    /// A zero `LAIATH_SAFE_USM_MB` budget makes `ensure_cap` refuse before any alloc.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp22b1_pertok_pool_zero_budget_refuses() {
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        let states = [gpu.alloc::<f32>(16).unwrap()];
        let convs = [gpu.alloc::<f32>(6).unwrap()];
        let mut pool = GdnPertokPool::new(1);
        let r = wp22b1_with_env("0", || pool.ensure_cap(&gpu, &states, &convs, 2, 128, 128));
        let e = r.unwrap_err().to_string();
        assert!(e.contains("refusing to allocate"), "{e}");
        assert_eq!(pool.m_cap(), 0);
        assert_eq!(pool.n_gdn(), 0);
    }
}
