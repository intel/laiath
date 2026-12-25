// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Multi-card (2xB70 TP+EP) Level Zero peer-push FFI (KD1; plan.md section 2, contracts C-CTX / C-PEER).
//!
//! Source: `sycl/mc_peer.cpp`, `sycl/mc_device_ctx.h`, exported by the `laiath_mc_kernels` library this crate's
//! build script links (`cargo:rustc-link-lib=dylib=laiath_mc_kernels`). Push only: a cross-card copy runs on the SOURCE card's
//! comm list into a receive buffer allocated on the peer; nothing reads peer memory (DA-5).
//! Sync mode M2 (`WaitMode::Host`) is the default; M1 (`WaitMode::Device`) is valid only on a box whose V03
//! probe printed `m1=yes` (not on a box where it printed m1=no).
//!
//! Error codes (`Err(i32)`): -1 bad argument / no shared context, -2 Level Zero loader symbols missing,
//! -3 push-only violation, -4 Level Zero / SYCL failure, -6 host wait timeout (30 s), -7 coll_id >= n_ev.
//! Not used by the single-card path.

use core::ffi::c_void;

pub const ERR_ARG: i32 = -1;
pub const ERR_API: i32 = -2;
pub const ERR_PUSH_ONLY: i32 = -3;
pub const ERR_RUNTIME: i32 = -4;
pub const ERR_TIMEOUT: i32 = -6;
pub const ERR_OVERFLOW: i32 = -7;
/// `ZE_EVENT_POOL_FLAG_HOST_VISIBLE`.
pub const POOL_FLAG_HOST_VISIBLE: u32 = 1;

pub mod raw {
    use core::ffi::c_void;
    unsafe extern "C" {
        // C-CTX
        pub fn laiath_mc_shared_ze_context(l0_idx: *const i32, n: i32) -> *mut c_void;
        pub fn laiath_mc_shared_destroy(shared: *mut c_void);
        pub fn laiath_mc_ctx_create(l0_idx: i32, shared: *mut c_void, rc: *mut i32) -> *mut c_void;
        pub fn laiath_mc_ctx_bind(ctx: *mut c_void) -> i32;
        pub fn laiath_mc_ctx_bound() -> *mut c_void;
        pub fn laiath_mc_ctx_destroy(ctx: *mut c_void);
        pub fn laiath_mc_pending_copies(ctx: *mut c_void) -> i32;
        // C-PEER
        pub fn laiath_mc_can_access_peer(l0_a: i32, l0_b: i32, out: *mut i32) -> i32;
        pub fn laiath_mc_rx_alloc(ctx: *mut c_void, bytes: usize) -> *mut c_void;
        pub fn laiath_mc_free(ctx: *mut c_void, p: *mut c_void);
        pub fn laiath_mc_events_init(shared: *mut c_void, n_ev: i32) -> i32;
        pub fn laiath_mc_events_pool_flags(shared: *mut c_void, flags: *mut u32) -> i32;
        pub fn laiath_mc_push(
            src_ctx: *mut c_void,
            dst_peer: *mut c_void,
            src: *const c_void,
            bytes: usize,
            rank: i32,
            coll_id: i32,
        ) -> i32;
        pub fn laiath_mc_wait_coll(ctx: *mut c_void, rank: i32, coll_id: i32, mode: i32) -> i32;
        pub fn laiath_mc_drain(ctx: *mut c_void, rank: i32, last_coll_id: i32) -> i32;
        pub fn laiath_mc_events_release(n_coll: i32) -> i32;
        pub fn laiath_mc_events_reset(n_coll: i32) -> i32;
        pub fn laiath_mc_add_f32(
            ctx: *mut c_void,
            out: *mut f32,
            rank0_operand: *const f32,
            rank1_operand: *const f32,
            n: usize,
        ) -> i32;
        pub fn laiath_mc_copy_d2d(ctx: *mut c_void, dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn laiath_mc_ptr_device(p: *const c_void, l0_idx: *mut i32) -> i32;
    }
}

fn rc(r: i32) -> Result<(), i32> {
    if r == 0 { Ok(()) } else { Err(r) }
}

/// Collective sync mode for [`DeviceCtx::wait_coll`] (C-PEER `mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitMode {
    /// M1: the next compute submission depends on the events device-side (only where V03 printed `m1=yes`).
    Device = 0,
    /// M2: the calling thread host-waits both events (30 s bound), the S1 default.
    Host = 1,
}

/// Shared multi-device context + event pool (one per multi-card runtime). Destroy every [`DeviceCtx`] first.
pub struct SharedCtx(*mut c_void);
// The handle is an immutable shared object after events_init; the C side is thread-safe for the calls used.
unsafe impl Send for SharedCtx {}
unsafe impl Sync for SharedCtx {}

impl SharedCtx {
    /// `l0_idx[r]` = Level Zero GPU index of rank r; a repeated index is Loopback (both ranks on one card).
    pub fn new(l0_idx: &[i32]) -> Result<Self, i32> {
        let p = unsafe { raw::laiath_mc_shared_ze_context(l0_idx.as_ptr(), l0_idx.len() as i32) };
        if p.is_null() { Err(ERR_RUNTIME) } else { Ok(Self(p)) }
    }
    pub fn as_ptr(&self) -> *mut c_void {
        self.0
    }
    /// `n_ev` events per rank (N_ev = 80 * ceil(max_ctx / m_cap) + 1, plan 2.3).
    pub fn events_init(&self, n_ev: i32) -> Result<(), i32> {
        rc(unsafe { raw::laiath_mc_events_init(self.0, n_ev) })
    }
    pub fn pool_flags(&self) -> Result<u32, i32> {
        let mut f = 0u32;
        rc(unsafe { raw::laiath_mc_events_pool_flags(self.0, &mut f) }).map(|_| f)
    }
}

impl Drop for SharedCtx {
    fn drop(&mut self) {
        unsafe { raw::laiath_mc_shared_destroy(self.0) }
    }
}

/// Per-card context (compute queue + comm list). Create and use it on its card's worker thread.
pub struct DeviceCtx(*mut c_void);
// Moved into its worker thread once; never used from two threads at a time.
unsafe impl Send for DeviceCtx {}

impl DeviceCtx {
    pub fn new(l0_idx: i32, shared: &SharedCtx) -> Result<Self, i32> {
        let mut r = 0i32;
        let p = unsafe { raw::laiath_mc_ctx_create(l0_idx, shared.0, &mut r) };
        if p.is_null() { Err(if r != 0 { r } else { ERR_RUNTIME }) } else { Ok(Self(p)) }
    }
    pub fn as_ptr(&self) -> *mut c_void {
        self.0
    }
    /// Binds this context to the calling thread (KD2 routes the runtime accessors through it).
    pub fn bind(&self) -> Result<(), i32> {
        rc(unsafe { raw::laiath_mc_ctx_bind(self.0) })
    }
    pub fn pending_copies(&self) -> i32 {
        unsafe { raw::laiath_mc_pending_copies(self.0) }
    }
    /// Device buffer on this card (receive buffers and partials). Free with [`DeviceCtx::free`].
    pub fn rx_alloc(&self, bytes: usize) -> Result<*mut c_void, i32> {
        let p = unsafe { raw::laiath_mc_rx_alloc(self.0, bytes) };
        if p.is_null() { Err(ERR_RUNTIME) } else { Ok(p) }
    }
    /// # Safety
    /// `p` came from [`DeviceCtx::rx_alloc`] of a context on the same shared context and is no longer used.
    pub unsafe fn free(&self, p: *mut c_void) {
        unsafe { raw::laiath_mc_free(self.0, p) }
    }
    /// Push `bytes` from `src` (this card) into `dst_peer` (the peer rank's card); signals E[rank][coll_id].
    /// # Safety
    /// Both pointers address at least `bytes` of USM memory that stays alive until the push completed.
    pub unsafe fn push(
        &self,
        dst_peer: *mut c_void,
        src: *const c_void,
        bytes: usize,
        rank: i32,
        coll_id: i32,
    ) -> Result<(), i32> {
        rc(unsafe { raw::laiath_mc_push(self.0, dst_peer, src, bytes, rank, coll_id) })
    }
    /// The next compute submission (the reduce) depends on E[peer][coll_id] and E[rank][coll_id].
    pub fn wait_coll(&self, rank: i32, coll_id: i32, mode: WaitMode) -> Result<(), i32> {
        rc(unsafe { raw::laiath_mc_wait_coll(self.0, rank, coll_id, mode as i32) })
    }
    /// Call-end drain; `last_coll_id < 0` = no push in this call (queue wait only).
    pub fn drain(&self, rank: i32, last_coll_id: i32) -> Result<(), i32> {
        rc(unsafe { raw::laiath_mc_drain(self.0, rank, last_coll_id) })
    }
    /// `out = rank0_operand + rank1_operand` (fixed operand order, DA-1); `out` may alias either operand.
    /// # Safety
    /// All three pointers address `n` f32 of device memory of this card.
    pub unsafe fn add_f32(&self, out: *mut f32, rank0_operand: *const f32, rank1_operand: *const f32, n: usize) -> Result<(), i32> {
        rc(unsafe { raw::laiath_mc_add_f32(self.0, out, rank0_operand, rank1_operand, n) })
    }
    /// Local copy on this card; a host pointer on either side makes it blocking.
    /// # Safety
    /// Both pointers address at least `bytes` bytes.
    pub unsafe fn copy_d2d(&self, dst: *mut c_void, src: *const c_void, bytes: usize) -> Result<(), i32> {
        rc(unsafe { raw::laiath_mc_copy_d2d(self.0, dst, src, bytes) })
    }
}

impl Drop for DeviceCtx {
    fn drop(&mut self) {
        unsafe { raw::laiath_mc_ctx_destroy(self.0) }
    }
}

/// Context bound to the calling thread (null when none; single-card threads always see null).
pub fn ctx_bound() -> *mut c_void {
    unsafe { raw::laiath_mc_ctx_bound() }
}

/// Unbinds the calling thread's context.
pub fn ctx_unbind() -> Result<(), i32> {
    rc(unsafe { raw::laiath_mc_ctx_bind(core::ptr::null_mut()) })
}

/// `zeDeviceCanAccessPeer(l0_a -> l0_b)`.
pub fn can_access_peer(l0_a: i32, l0_b: i32) -> Result<bool, i32> {
    let mut out = 0i32;
    rc(unsafe { raw::laiath_mc_can_access_peer(l0_a, l0_b, &mut out) }).map(|_| out != 0)
}

/// Worker-error release: host-signal every unsignalled E[*][k], k < n_coll (plan 2.3g).
pub fn events_release(n_coll: i32) -> Result<(), i32> {
    rc(unsafe { raw::laiath_mc_events_release(n_coll) })
}

/// Reset E[*][k], k < n_coll; only after both ranks drained (plan 2.3f).
pub fn events_reset(n_coll: i32) -> Result<(), i32> {
    rc(unsafe { raw::laiath_mc_events_reset(n_coll) })
}

/// Owner device (Level Zero GPU index) of a USM pointer (RT-37).
pub fn ptr_device(p: *const c_void) -> Result<i32, i32> {
    let mut d = -1i32;
    rc(unsafe { raw::laiath_mc_ptr_device(p, &mut d) }).map(|_| d)
}
