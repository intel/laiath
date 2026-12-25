// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Generic per-thread execution context FFI (task 12-11-multicard-2xb70-enable, plan 18.4 K4, KDLL-1b2).
//!
//! Source: `sycl/exec_ctx.h` and the `// BEGIN laiath_exec_ctx C API` block of `sycl/gpu_runtime.cpp`. A context
//! wraps a caller's in-order `sycl::queue` (passed as `*mut c_void`, e.g. from `laiath_get_active_queue_ptr`);
//! bound on a thread, it routes the gpu_runtime entry points (queue, allocations, staging, scratch) to itself.
//! Device allocations made under a bound context count into its `alloc_bytes` (K7), never into the process USM
//! tracker. Not used by the single-card path.

use core::ffi::{c_char, c_void};

pub mod raw {
    use core::ffi::{c_char, c_void};
    unsafe extern "C" {
        pub fn laiath_exec_ctx_create(queue: *mut c_void, context: *mut c_void, device: *mut c_void) -> *mut c_void;
        pub fn laiath_exec_ctx_bind(ctx: *mut c_void) -> i32;
        pub fn laiath_exec_ctx_bound() -> *mut c_void;
        pub fn laiath_exec_ctx_queue(ctx: *mut c_void) -> *mut c_void;
        pub fn laiath_exec_ctx_flush_pending(ctx: *mut c_void) -> i32;
        pub fn laiath_exec_ctx_pending_copies(ctx: *mut c_void) -> i32;
        pub fn laiath_exec_ctx_scratch(key: *const c_char, bytes: usize, fresh: *mut i32) -> *mut c_void;
        pub fn laiath_exec_ctx_alloc_bytes(ctx: *mut c_void) -> i64;
        pub fn laiath_exec_ctx_release(ctx: *mut c_void);
        /// Live bytes of the process USM tracker (single-card accounting; test read).
        pub fn laiath_gpu_usm_trace_total() -> i64;
    }
}

/// Owned execution context; released (queue drained, owned USM freed) on drop.
///
/// Owned by the thread that creates it: not `Send` / not `Sync`, because `laiath_exec_ctx_release` unbinds only the
/// calling thread's slot. Bind and drop on the creating thread.
///
/// ```compile_fail
/// fn need_send<T: Send>() {}
/// need_send::<laiath_kernels::exec_ctx::ExecCtx>();
/// ```
pub struct ExecCtx(*mut c_void);

impl ExecCtx {
    /// Context on `queue` (a `sycl::queue*`, must be in-order); context / device are the queue's own.
    ///
    /// # Safety
    /// `queue` must point at a live `sycl::queue` for the duration of this call.
    pub unsafe fn from_queue(queue: *mut c_void) -> Option<Self> {
        let p = unsafe { raw::laiath_exec_ctx_create(queue, core::ptr::null_mut(), core::ptr::null_mut()) };
        if p.is_null() { None } else { Some(Self(p)) }
    }

    pub fn as_ptr(&self) -> *mut c_void {
        self.0
    }

    /// Binds this context to the calling thread.
    pub fn bind(&self) -> Result<(), i32> {
        match unsafe { raw::laiath_exec_ctx_bind(self.0) } {
            0 => Ok(()),
            rc => Err(rc),
        }
    }

    /// The context's compute queue (`sycl::queue*`).
    pub fn queue(&self) -> *mut c_void {
        unsafe { raw::laiath_exec_ctx_queue(self.0) }
    }

    pub fn flush_pending(&self) -> Result<(), i32> {
        match unsafe { raw::laiath_exec_ctx_flush_pending(self.0) } {
            0 => Ok(()),
            rc => Err(rc),
        }
    }

    pub fn pending_copies(&self) -> i32 {
        unsafe { raw::laiath_exec_ctx_pending_copies(self.0) }
    }

    /// Live device USM bytes allocated under this context (K7).
    pub fn alloc_bytes(&self) -> i64 {
        unsafe { raw::laiath_exec_ctx_alloc_bytes(self.0) }
    }
}

impl Drop for ExecCtx {
    fn drop(&mut self) {
        unsafe { raw::laiath_exec_ctx_release(self.0) }
    }
}

/// The calling thread's bound context (null when none).
pub fn bound() -> *mut c_void {
    unsafe { raw::laiath_exec_ctx_bound() }
}

/// Unbinds the calling thread's context.
pub fn unbind() -> Result<(), i32> {
    match unsafe { raw::laiath_exec_ctx_bind(core::ptr::null_mut()) } {
        0 => Ok(()),
        rc => Err(rc),
    }
}

/// Named device scratch of the bound context: (pointer, freshly allocated). Aborts when no context is bound.
///
/// # Safety
/// `key` must be a NUL-terminated string.
pub unsafe fn scratch(key: *const c_char, bytes: usize) -> (*mut c_void, bool) {
    let mut fresh = 0i32;
    let p = unsafe { raw::laiath_exec_ctx_scratch(key, bytes, &mut fresh) };
    (p, fresh != 0)
}

/// Live bytes of the process USM tracker (`g_usm_tracker`, single-card accounting).
pub fn usm_trace_total() -> i64 {
    unsafe { raw::laiath_gpu_usm_trace_total() }
}
