// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KDLL-1b2 ULT (task 12-11-multicard-2xb70-enable, plan 18.3 K7, DA-32): per-context allocation accounting of the
//! generic execution context (`sycl/exec_ctx.h`, C API in `sycl/gpu_runtime.cpp`). One GPU (single card, local).
//!
//! U1  `cargo test -p laiath-kernels --features sycl --release --test exec_ctx_bound -- exec_ctx_alloc_counts_per_ctx --exact --nocapture`
//! U1b `LAIATH_USM_TRACE=1 cargo test -p laiath-kernels --features sycl --release --test exec_ctx_bound -- exec_ctx_unbound_alloc_moves_tracker --exact --nocapture`
//!
//! Positive controls: U1b shows the tracker moves by exactly the allocated bytes on the unbound path, so U1's
//! "tracker unchanged" is not a tracker that never counts; U1 shows the context counter moves by exactly the bytes
//! of each bound allocation and free.

#![cfg(feature = "sycl")]

use core::ffi::c_void;
use laiath_kernels::exec_ctx::{self, ExecCtx};
use laiath_kernels::gpu::GpuDevice;

unsafe extern "C" {
    fn laiath_gpu_malloc_device(bytes: i64) -> *mut u8;
    fn laiath_gpu_malloc_device_only(bytes: i64) -> *mut u8;
    fn laiath_gpu_free(ptr: *mut u8);
    // sycl/gpu_runtime_int4.cpp: &get_queue() (the single-card active queue when no context is bound).
    fn laiath_get_active_queue_ptr() -> *mut c_void;
}

// Both tests init the GPU and read the process-global USM tracker; serialise them.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

const A: i64 = 1 << 20;
const B: i64 = 4096 + 12;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn exec_ctx_alloc_counts_per_ctx() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _gpu = GpuDevice::init().expect("GpuDevice::init");
    assert!(exec_ctx::bound().is_null(), "no context bound at start");
    let t0 = exec_ctx::usm_trace_total();

    let ctx = unsafe { ExecCtx::from_queue(laiath_get_active_queue_ptr()) }.expect("laiath_exec_ctx_create");
    assert!(!ctx.queue().is_null());
    assert_eq!(ctx.alloc_bytes(), 0);
    ctx.bind().expect("bind");
    assert_eq!(exec_ctx::bound(), ctx.as_ptr(), "bound slot");

    let p1 = unsafe { laiath_gpu_malloc_device_only(A) };
    let p2 = unsafe { laiath_gpu_malloc_device(B) };
    assert!(!p1.is_null() && !p2.is_null(), "bound allocations");
    assert_eq!(ctx.alloc_bytes(), A + B, "ctx alloc_bytes after two bound allocations");
    assert_eq!(exec_ctx::usm_trace_total(), t0, "bound allocations entered g_usm_tracker");

    unsafe { laiath_gpu_free(p1) };
    assert_eq!(ctx.alloc_bytes(), B, "ctx alloc_bytes after the first free");
    unsafe { laiath_gpu_free(p2) };
    assert_eq!(ctx.alloc_bytes(), 0, "ctx alloc_bytes back to 0");
    assert_eq!(exec_ctx::usm_trace_total(), t0, "bound frees moved g_usm_tracker");

    // Release path: a pointer still owned at release is freed by the context, tracker untouched.
    let p3 = unsafe { laiath_gpu_malloc_device_only(A) };
    assert!(!p3.is_null());
    assert_eq!(ctx.alloc_bytes(), A);
    exec_ctx::unbind().expect("unbind");
    assert!(exec_ctx::bound().is_null());
    drop(ctx);
    assert_eq!(exec_ctx::usm_trace_total(), t0, "context release moved g_usm_tracker");
    println!("KDLL-1b2 U1 exec_ctx_alloc_counts_per_ctx PASS a={A} b={B} tracker_total={t0}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn exec_ctx_unbound_alloc_moves_tracker() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _gpu = GpuDevice::init().expect("GpuDevice::init");
    assert!(exec_ctx::bound().is_null(), "single-card thread sees a bound context");
    let t0 = exec_ctx::usm_trace_total();
    let p = unsafe { laiath_gpu_malloc_device_only(A) };
    assert!(!p.is_null());
    let t1 = exec_ctx::usm_trace_total();
    assert_eq!(t1, t0 + A, "unbound malloc_device_only must count into g_usm_tracker");
    unsafe { laiath_gpu_free(p) };
    let t2 = exec_ctx::usm_trace_total();
    assert_eq!(t2, t0, "unbound free must leave g_usm_tracker");
    println!("KDLL-1b2 U1b exec_ctx_unbound_alloc_moves_tracker PASS before={t0} after_alloc={t1} after_free={t2}");
}
