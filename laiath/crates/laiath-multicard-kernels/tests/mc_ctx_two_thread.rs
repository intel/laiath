// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD2 ULT U1 (KD2a part): per-card DeviceContext routing of the gpu_runtime.cpp entry points from two worker
//! threads on 2 x B70 (task 12-11-multicard-2xb70-enable, plan.md section 3 S1 / S6, RT-25, RT-37, RT-46, RT-55,
//! RT-56 revised: bound allocations are device USM, KD2c), plus the single-card guard (DA-2: no context bound = today's globals).
//!
//! Every test is `#[ignore]` (needs 2 Level Zero GPUs with peer access) and fails hard with fewer than 2 L0 GPUs
//! (no self-skip). Run serially (RT-29):
//!   cd laiath && cargo test -p laiath-multicard-kernels --features sycl --release --test mc_ctx_two_thread -- \
//!     bound_entry_points_two_threads pending_copies_per_context foreign_free_aborts \
//!     guard_aborts_on_unconverted_site single_card_tls_null_unchanged --exact --ignored --nocapture --test-threads=1
//! KD2b part (oneDNN engine / stream / primitive cache, pgq arenas and caches, qwen4moe kernel scratch per context):
//!   ZES_ENABLE_SYSMAN=1 cargo test -p laiath-multicard-kernels --features sycl --release --test mc_ctx_two_thread -- //!     two_ctx_two_threads_onednn alternating_two_card_no_leak --exact --ignored --nocapture --test-threads=1
//!
//! Positive controls: every byte check compares against the pattern the test wrote, with a distinct pattern per
//! iteration and thread, so a copy that lands on the wrong card, never lands, or reads a stale source fails.

#![cfg(feature = "sycl")]

use core::ffi::c_void;
use laiath_kernels::gpu::{DeviceArena, GpuDevice};
use laiath_multicard_kernels::mc_peer::{self, DeviceCtx, SharedCtx};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};

unsafe extern "C" {
    // sycl/gpu_runtime.cpp (routed through the bound context by KD2).
    fn laiath_gpu_malloc_device(bytes: i64) -> *mut u8;
    fn laiath_gpu_malloc_device_only(bytes: i64) -> *mut u8;
    fn laiath_gpu_free(ptr: *mut u8);
    fn laiath_gpu_sync() -> i32;
    fn laiath_gpu_global_mem_size() -> i64;
    fn laiath_gpu_is_integrated() -> i32;
    fn laiath_gpu_memcpy_h2d(dst: *mut u8, src: *const u8, bytes: i64) -> i32;
    fn laiath_gpu_memcpy_d2h(dst: *mut u8, src: *const u8, bytes: i64) -> i32;
    fn laiath_gpu_memcpy_d2d(dst: *mut u8, src: *const u8, bytes: i64) -> i32;
    fn laiath_gpu_memcpy_d2d_async(dst: *mut u8, src: *const u8, bytes: i64) -> i32;
    fn laiath_fwd_marker(kind: i32) -> i32;
    // Guarded (expert-streaming copy queue, scope A5 / S7): aborts when a context is bound.
    fn laiath_gpu_depend_on_copies() -> i32;
    // sycl/gpu_runtime_int4.cpp: &get_queue() (anchors the calling context's pending copies).
    fn laiath_get_active_queue_ptr() -> *mut c_void;
}

const READBACK_EU_MAX_BYTES: usize = 65536;

fn require_two() {
    let n = GpuDevice::device_count();
    assert!(n >= 2, "KD2 U1 needs >= 2 Level Zero GPUs, found {n}");
    assert_eq!(mc_peer::can_access_peer(0, 1), Ok(true), "peer access 0 -> 1");
    assert_eq!(mc_peer::can_access_peer(1, 0), Ok(true), "peer access 1 -> 0");
}

fn pattern(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 56) as u8
        })
        .collect()
}

fn owner(p: *const u8) -> i32 {
    mc_peer::ptr_device(p as *const c_void).expect("laiath_mc_ptr_device")
}

/// Runs `body` in a child process of this test binary (`child_env` set) and returns (success, stdout+stderr).
fn run_child(test: &str, child_env: &str) -> (bool, String) {
    let exe = std::env::current_exe().expect("current_exe");
    let out = std::process::Command::new(exe)
        .args(["--exact", test, "--ignored", "--test-threads=1", "--nocapture"])
        .env(child_env, "1")
        .output()
        .expect("spawn child");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    for l in text.lines() {
        println!("  [child] {l}");
    }
    (out.status.success(), text)
}

/// RT-25 / RT-55 / RT-56: two worker threads, each with a bound context and NO laiath_gpu_init, interleave the
/// GpuDevice entry points 10k times; every pointer is owned by the thread's card, sync never fails, bytes round-trip.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD2 U1)"]
fn bound_entry_points_two_threads() {
    require_two();
    // RT-55: the eu readback route of the bound contexts (decided at each context's first small readback).
    unsafe { std::env::set_var("LAIATH_READBACK_COPY_ENGINE", "0") };
    let sh = Arc::new(SharedCtx::new(&[0, 1]).expect("shared ctx"));
    let start = Arc::new(Barrier::new(2));
    let mut hs = Vec::new();
    for card in 0..2i32 {
        let sh = sh.clone();
        let start = start.clone();
        hs.push(std::thread::spawn(move || {
            let ctx = DeviceCtx::new(card, &sh).expect("ctx");
            ctx.bind().expect("bind");
            assert_eq!(mc_peer::ctx_bound(), ctx.as_ptr(), "bound slot");
            assert!(unsafe { laiath_gpu_global_mem_size() } > 0, "global_mem_size via the context");
            assert_eq!(unsafe { laiath_gpu_is_integrated() }, 0, "B70 is discrete");
            start.wait();
            let (mut allocs, mut frees) = (0u64, 0u64);
            for i in 0..10_000u64 {
                let bytes = 4096usize << (i % 5); // 4 KB .. 64 KB (<= READBACK_EU_MAX_BYTES)
                let dev_only = i % 2 == 1;
                let p = unsafe {
                    if dev_only { laiath_gpu_malloc_device_only(bytes as i64) } else { laiath_gpu_malloc_device(bytes as i64) }
                };
                assert!(!p.is_null(), "card {card} iter {i}: alloc {bytes} returned null");
                allocs += 1;
                assert_eq!(owner(p), card, "card {card} iter {i}: pointer owned by another card");
                let src = pattern(bytes, (card as u64) << 32 | i);
                assert_eq!(unsafe { laiath_gpu_memcpy_h2d(p, src.as_ptr(), bytes as i64) }, 0, "h2d");
                if i % 4 == 0 {
                    let mut back = vec![0u8; bytes];
                    assert_eq!(unsafe { laiath_gpu_memcpy_d2h(back.as_mut_ptr(), p, bytes as i64) }, 0, "d2h");
                    assert!(back == src, "card {card} iter {i}: d2h bytes differ ({bytes} B, eu route)");
                }
                assert_eq!(unsafe { laiath_gpu_sync() }, 0, "card {card} iter {i}: sync rc");
                if i % 1000 == 0 {
                    assert!(unsafe { laiath_gpu_global_mem_size() } > 0);
                    assert_eq!(unsafe { laiath_gpu_is_integrated() }, 0);
                    assert_eq!(unsafe { laiath_fwd_marker(4) }, 0, "card {card}: fwd marker (RT-55)");
                }
                unsafe { laiath_gpu_free(p) };
                frees += 1;
            }
            // RT-55: d2d of <= READBACK_EU_MAX_BYTES between device buffers (eu route) and the marker counter.
            let n = READBACK_EU_MAX_BYTES;
            let a = unsafe { laiath_gpu_malloc_device_only(n as i64) };
            let b = unsafe { laiath_gpu_malloc_device_only(n as i64) };
            allocs += 2;
            let src = pattern(n, 0xD2D0 + card as u64);
            assert_eq!(unsafe { laiath_gpu_memcpy_h2d(a, src.as_ptr(), n as i64) }, 0);
            assert_eq!(unsafe { laiath_gpu_memcpy_d2d(b, a, n as i64) }, 0, "d2d eu");
            let mut back = vec![0u8; n];
            assert_eq!(unsafe { laiath_gpu_memcpy_d2h(back.as_mut_ptr(), b, n as i64) }, 0);
            assert!(back == src, "card {card}: d2d eu bytes differ");
            // RT-56 revised (KD2c): under a bound context laiath_gpu_malloc_device returns device USM owned by this
            // card (never host-dereferenced); written by laiath_gpu_memcpy_h2d, read back equal by a kernel and by
            // laiath_gpu_memcpy_d2h.
            let sp = unsafe { laiath_gpu_malloc_device(n as i64) };
            allocs += 1;
            assert!(!sp.is_null(), "card {card}: bound malloc_device returned null");
            assert_eq!(owner(sp), card, "card {card}: bound malloc_device owner");
            let hs_src = pattern(n, 0x5A5A + card as u64);
            assert_eq!(unsafe { laiath_gpu_memcpy_h2d(sp, hs_src.as_ptr(), n as i64) }, 0, "h2d into device USM");
            let mut back_sp = vec![0u8; n];
            assert_eq!(unsafe { laiath_gpu_memcpy_d2h(back_sp.as_mut_ptr(), sp, n as i64) }, 0);
            assert!(back_sp == hs_src, "card {card}: bound malloc_device d2h bytes differ");
            unsafe { ctx.copy_d2d(b as *mut c_void, sp as *const c_void, n) }.expect("kernel copy");
            let mut back2 = vec![0u8; n];
            assert_eq!(unsafe { laiath_gpu_memcpy_d2h(back2.as_mut_ptr(), b, n as i64) }, 0);
            assert!(back2 == hs_src, "card {card}: h2d-written device USM not read back by the kernel");
            assert_eq!(unsafe { laiath_fwd_marker(0) }, 0);
            assert_eq!(unsafe { laiath_gpu_sync() }, 0);
            for p in [a, b, sp] {
                unsafe { laiath_gpu_free(p) };
                frees += 1;
            }
            assert_eq!(allocs, frees, "card {card}: frees == allocs");
            mc_peer::ctx_unbind().expect("unbind");
            println!("MC-KD2 bound_entry_points card={card} allocs={allocs} frees={frees}");
            drop(ctx);
        }));
    }
    for h in hs {
        h.join().expect("worker panicked");
    }
    unsafe { std::env::remove_var("LAIATH_READBACK_COPY_ENGINE") };
    println!("MC-KD2 bound_entry_points_two_threads PASS");
}

/// RT-46: card 1's get_queue() never drains card 0's async-copy anchors; card 0's reader always sees the copy.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD2 U1)"]
fn pending_copies_per_context() {
    require_two();
    let sh = Arc::new(SharedCtx::new(&[0, 1]).expect("shared ctx"));
    let stop = Arc::new(AtomicBool::new(false));
    let ready = Arc::new(Barrier::new(2));
    let b = {
        let (sh, stop, ready) = (sh.clone(), stop.clone(), ready.clone());
        std::thread::spawn(move || {
            let ctx = DeviceCtx::new(1, &sh).expect("ctx 1");
            ctx.bind().expect("bind 1");
            let q = unsafe { laiath_get_active_queue_ptr() };
            ready.wait();
            let mut calls = 0u64;
            while !stop.load(Ordering::Acquire) {
                assert_eq!(unsafe { laiath_get_active_queue_ptr() }, q, "card 1 queue changed");
                calls += 1;
            }
            assert_eq!(ctx.pending_copies(), 0, "card 1 never queued a copy");
            mc_peer::ctx_unbind().expect("unbind 1");
            drop(ctx);
            (q as usize, calls)
        })
    };
    const N: usize = 64 << 10;
    let ctx = DeviceCtx::new(0, &sh).expect("ctx 0");
    ctx.bind().expect("bind 0");
    let q0 = unsafe { laiath_get_active_queue_ptr() };
    let src = [unsafe { laiath_gpu_malloc_device_only(N as i64) }, unsafe { laiath_gpu_malloc_device_only(N as i64) }];
    let dst = unsafe { laiath_gpu_malloc_device_only(N as i64) };
    let out = unsafe { laiath_gpu_malloc_device_only(N as i64) };
    let pats = [pattern(N, 0xA0), pattern(N, 0xA1)];
    for k in 0..2 {
        assert_eq!(unsafe { laiath_gpu_memcpy_h2d(src[k], pats[k].as_ptr(), N as i64) }, 0);
    }
    ready.wait();
    let mut host = vec![0u8; N];
    for i in 0..1000usize {
        let k = i % 2;
        assert_eq!(unsafe { laiath_gpu_memcpy_d2d_async(dst, src[k], N as i64) }, 0, "d2d_async");
        assert_eq!(ctx.pending_copies(), 1, "iter {i}: copy not pending on card 0");
        for _ in 0..64 {
            std::thread::yield_now(); // card 1 keeps calling get_queue() meanwhile
        }
        assert_eq!(ctx.pending_copies(), 1, "iter {i}: card 0's pending copy drained while only card 1 ran");
        assert_eq!(unsafe { laiath_get_active_queue_ptr() }, q0, "card 0 queue");
        assert_eq!(ctx.pending_copies(), 0, "iter {i}: card 0's own get_queue() did not flush");
        unsafe { ctx.copy_d2d(out as *mut c_void, dst as *const c_void, N) }.expect("reader kernel");
        assert_eq!(unsafe { laiath_gpu_memcpy_d2h(host.as_mut_ptr(), out, N as i64) }, 0);
        assert!(host == pats[k], "iter {i}: reader saw stale bytes");
    }
    stop.store(true, Ordering::Release);
    let (q1, calls) = b.join().expect("card 1 thread");
    assert_ne!(q1, q0 as usize, "the two contexts share a queue");
    for p in [src[0], src[1], dst, out] {
        unsafe { laiath_gpu_free(p) };
    }
    mc_peer::ctx_unbind().expect("unbind 0");
    drop(ctx);
    println!("MC-KD2 pending_copies_per_context PASS card1_get_queue_calls={calls}");
}

/// RT-37: freeing a card-0 pointer on the card-1 context aborts (child process).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD2 U1)"]
fn foreign_free_aborts() {
    require_two();
    if std::env::var("MC_KD2_FOREIGN_FREE_CHILD").is_ok() {
        let sh = SharedCtx::new(&[0, 1]).expect("shared ctx");
        let c0 = DeviceCtx::new(0, &sh).expect("ctx 0");
        let c1 = DeviceCtx::new(1, &sh).expect("ctx 1");
        c0.bind().expect("bind 0");
        let p = unsafe { laiath_gpu_malloc_device(4096) };
        assert!(!p.is_null());
        c1.bind().expect("bind 1");
        println!("MC-KD2 child: freeing a card-0 pointer on the card-1 context");
        unsafe { laiath_gpu_free(p) }; // must abort here
        println!("MC-KD2 child: foreign free RETURNED");
        return;
    }
    let (ok, text) = run_child("foreign_free_aborts", "MC_KD2_FOREIGN_FREE_CHILD");
    assert!(!ok, "foreign free did not abort the child");
    assert!(text.contains("freeing a card-0 pointer"), "child did not reach the foreign free");
    assert!(text.contains("RT-37"), "child died without the RT-37 owner-check message");
    assert!(!text.contains("foreign free RETURNED"), "foreign free returned");
    println!("MC-KD2 foreign_free_aborts PASS");
}

/// An entry point not converted for multi-card (the expert-streaming copy-queue family) aborts when a context is
/// bound instead of using the global queue (child process).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD2 U1)"]
fn guard_aborts_on_unconverted_site() {
    require_two();
    if std::env::var("MC_KD2_GUARD_CHILD").is_ok() {
        let sh = SharedCtx::new(&[0, 1]).expect("shared ctx");
        let c0 = DeviceCtx::new(0, &sh).expect("ctx 0");
        c0.bind().expect("bind 0");
        println!("MC-KD2 child: calling a guarded entry point");
        let rc = unsafe { laiath_gpu_depend_on_copies() }; // must abort here
        println!("MC-KD2 child: guarded entry point RETURNED rc={rc}");
        return;
    }
    let (ok, text) = run_child("guard_aborts_on_unconverted_site", "MC_KD2_GUARD_CHILD");
    assert!(!ok, "guarded entry point did not abort the child");
    assert!(text.contains("calling a guarded entry point"), "child did not reach the guarded call");
    assert!(text.contains("laiath_gpu_depend_on_copies reached with a multi-card LaiathExecCtx bound"), "guard message");
    assert!(!text.contains("RETURNED"), "guarded entry point returned");
    println!("MC-KD2 guard_aborts_on_unconverted_site PASS");
}

/// DA-2: with no context bound on the calling thread, the runtime entry points use the single-card globals, also
/// while another thread has a multi-card context bound.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD2 U1)"]
fn single_card_tls_null_unchanged() {
    require_two();
    let gpu = GpuDevice::init_device(0).expect("single-card init on l0 0");
    assert!(mc_peer::ctx_bound().is_null(), "single-card thread sees a bound context");
    let q_global = unsafe { laiath_get_active_queue_ptr() };
    let round_trip = |seed: u64| {
        let n = 16 << 10;
        let p = unsafe { laiath_gpu_malloc_device(n as i64) };
        assert!(!p.is_null());
        let src = pattern(n, seed);
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), p, n) }; // single-card malloc_device = shared USM
        let mut back = vec![0u8; n];
        assert_eq!(unsafe { laiath_gpu_memcpy_d2h(back.as_mut_ptr(), p, n as i64) }, 0);
        assert!(back == src, "single-card round trip");
        assert_eq!(unsafe { laiath_gpu_sync() }, 0);
        unsafe { laiath_gpu_free(p) };
    };
    round_trip(1);
    let sh = Arc::new(SharedCtx::new(&[1, 1]).expect("shared ctx on l0 1 (loopback)"));
    let (bound_tx, bound_rx) = std::sync::mpsc::channel::<usize>();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let w = {
        let sh = sh.clone();
        std::thread::spawn(move || {
            let ctx = DeviceCtx::new(1, &sh).expect("ctx 1");
            ctx.bind().expect("bind");
            let q = unsafe { laiath_get_active_queue_ptr() } as usize;
            let p = unsafe { laiath_gpu_malloc_device_only(4096) };
            assert_eq!(owner(p), 1, "worker alloc owner");
            bound_tx.send(q).unwrap();
            done_rx.recv().unwrap();
            unsafe { laiath_gpu_free(p) };
            mc_peer::ctx_unbind().expect("unbind");
            drop(ctx);
        })
    };
    let q_worker = bound_rx.recv().unwrap();
    assert_ne!(q_worker, q_global as usize, "worker got the global queue");
    // While the worker is bound: this thread still sees null and the global queue, and its allocations work.
    assert!(mc_peer::ctx_bound().is_null());
    assert_eq!(unsafe { laiath_get_active_queue_ptr() }, q_global, "global queue changed under a bound worker");
    round_trip(2);
    done_tx.send(()).unwrap();
    w.join().expect("worker");
    assert_eq!(unsafe { laiath_get_active_queue_ptr() }, q_global);
    round_trip(3);
    drop(sh);
    drop(gpu);
    println!("MC-KD2 single_card_tls_null_unchanged PASS");
}

/// FIX3: a pointer still owned by a multi-card context when the context is destroyed is freed by the context
/// release; a later unbound `laiath_gpu_free` of it, after `laiath_gpu_init` built the single-card queue, is
/// skipped (no second free with the wrong context), and the single-card runtime keeps working (child process).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (FIX3 U1)"]
fn unbound_free_after_release_is_noop() {
    require_two();
    if std::env::var("MC_FIX3_UNBOUND_FREE_CHILD").is_ok() {
        let p = {
            let sh = SharedCtx::new(&[0, 1]).expect("shared ctx");
            let c1 = DeviceCtx::new(1, &sh).expect("ctx 1");
            c1.bind().expect("bind 1");
            let p = unsafe { laiath_gpu_malloc_device_only(64 << 10) };
            assert!(!p.is_null(), "bound alloc on card 1");
            assert_eq!(owner(p), 1, "bound alloc owner");
            mc_peer::ctx_unbind().expect("unbind 1");
            drop(c1); // laiath_mc_ctx_destroy -> laiath_internal_mc_ctx_release frees p
            drop(sh);
            p
        };
        let gpu = GpuDevice::init_device(0).expect("single-card init on l0 0");
        assert!(mc_peer::ctx_bound().is_null());
        println!("MC-FIX3 child: unbound free of the released pointer");
        unsafe { laiath_gpu_free(p) }; // must be skipped, not freed again with g_queue's context
        println!("MC-FIX3 child: unbound free RETURNED");
        // Card-0 single-card cycle: alloc, h2d, d2d copy, d2h, free, repeated (VA reuse is legal and must free).
        for seed in 0..4u64 {
            let n = 64 << 10;
            let a = unsafe { laiath_gpu_malloc_device_only(n as i64) };
            let b = unsafe { laiath_gpu_malloc_device(n as i64) };
            assert!(!a.is_null() && !b.is_null(), "single-card alloc");
            let src = pattern(n, 0xF1C3 + seed);
            assert_eq!(unsafe { laiath_gpu_memcpy_h2d(a, src.as_ptr(), n as i64) }, 0, "h2d");
            assert_eq!(unsafe { laiath_gpu_memcpy_d2d(b, a, n as i64) }, 0, "d2d");
            let mut back = vec![0u8; n];
            assert_eq!(unsafe { laiath_gpu_memcpy_d2h(back.as_mut_ptr(), b, n as i64) }, 0, "d2h");
            assert!(back == src, "seed {seed}: single-card bytes differ after the skipped free");
            assert_eq!(unsafe { laiath_gpu_sync() }, 0, "sync");
            unsafe { laiath_gpu_free(a) };
            unsafe { laiath_gpu_free(b) };
        }
        drop(gpu);
        println!("MC-FIX3 child: single-card cycle OK");
        return;
    }
    let (ok, text) = run_child("unbound_free_after_release_is_noop", "MC_FIX3_UNBOUND_FREE_CHILD");
    assert!(ok, "child failed (abort, crash or assertion)");
    assert!(text.contains("unbound free RETURNED"), "child did not pass the unbound free");
    assert!(text.contains("freed by its context release; skipped (FIX3)"), "the free was not recognised as multi-card");
    assert!(text.contains("single-card cycle OK"), "single-card cycle did not finish");
    println!("MC-FIX3 unbound_free_after_release_is_noop PASS");
}

// ------------------------------------------------------------------------------------------------------------------
// KD2b: oneDNN / pgq / qwen4moe kernel scratch per context.
// ------------------------------------------------------------------------------------------------------------------

unsafe extern "C" {
    fn laiath_gpu_device_free_bytes() -> i64;
}

/// One device buffer of the bound context (laiath_gpu_malloc_device_only), uploaded from `v`.
fn dev_upload<T: Copy>(v: &[T]) -> *mut u8 {
    let bytes = std::mem::size_of_val(v).max(16);
    let p = unsafe { laiath_gpu_malloc_device_only(bytes as i64) };
    assert!(!p.is_null(), "alloc {bytes}");
    if !v.is_empty() {
        let n = std::mem::size_of_val(v) as i64;
        assert_eq!(unsafe { laiath_gpu_memcpy_h2d(p, v.as_ptr() as *const u8, n) }, 0, "h2d");
    }
    p
}

fn dev_zeroed(bytes: usize) -> *mut u8 {
    dev_upload(&vec![0u8; bytes])
}

fn dev_read<T: Copy + Default>(p: *const u8, n: usize) -> Vec<T> {
    let mut v = vec![T::default(); n];
    let bytes = (n * std::mem::size_of::<T>()) as i64;
    assert_eq!(unsafe { laiath_gpu_memcpy_d2h(v.as_mut_ptr() as *mut u8, p, bytes) }, 0, "d2h");
    v
}

fn bits_f32(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Deterministic roughly normal f32 values (sum of four uniforms), scaled.
fn normals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let b = pattern(n * 4, seed);
    b.chunks_exact(4)
        .map(|c| ((c[0] as f32 + c[1] as f32 + c[2] as f32 + c[3] as f32) / 510.0 - 1.0) * scale)
        .collect()
}

fn bf16_bits(v: &[f32]) -> Vec<u16> {
    v.iter()
        .map(|x| {
            let b = x.to_bits();
            ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
        })
        .collect()
}

/// Finite small fp16 scales: exponent field 9..12 (about 2^-6 .. 2^-3), random mantissa.
fn halves(n: usize, seed: u64) -> Vec<u16> {
    let b = pattern(n * 2, seed);
    b.chunks_exact(2).map(|c| (((9 + (c[0] & 3)) as u16) << 10) | (((c[1] as u16) << 2) & 0x3FF)).collect()
}

/// oneDNN bf16 GEMM (engine / stream / primitive cache / bf16 staging scratch of onednn_ops.cpp) and the pgq Q4_0
/// dense prefill GEMM (engine / stream / zp / primitive cache / dequant + dnnl scratch of prefill_gemm_quant.cpp).
struct GemmCase {
    a: *mut u8,
    b: *mut u8,
    c: *mut u8,
    qsc: *mut u8,
    qs: *mut u8,
    qout: *mut u8,
    m: usize,
    k: usize,
    n: usize,
}

impl GemmCase {
    fn new(seed: u64) -> (Self, Vec<f32>, Vec<u16>) {
        let (m, k, n) = (64usize, 2048usize, 512usize);
        let a_h: Vec<f32> =
            bf16_bits(&normals(m * k, seed, 1.0)).iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
        let b_h = bf16_bits(&normals(n * k, seed ^ 0xB, 0.05));
        let g = GemmCase {
            a: dev_upload(&a_h),
            b: dev_upload(&b_h),
            c: dev_zeroed(m * n * 4),
            qsc: dev_upload(&halves(n * k / 32, seed ^ 0x5C)),
            qs: dev_upload(&pattern(n * k, seed ^ 0x95)), // >= N*K/2 (covers the SOA and AOS Q4_0 sizes)
            qout: dev_zeroed(m * n * 4),
            m,
            k,
            n,
        };
        (g, a_h, b_h)
    }

    /// Runs both GEMMs; returns (bf16 GEMM bits, Q4_0 GEMM bits).
    fn run(&self) -> (Vec<u32>, Vec<u32>) {
        let (m, k, n) = (self.m as i32, self.k as i32, self.n as i32);
        let rc = unsafe {
            laiath_kernels::onednn::laiath_onednn_matmul_bf16_bt_f32in(
                self.a as *const f32, self.b as *const u16, self.c as *mut f32, m, k, n)
        };
        assert_eq!(rc, 0, "oneDNN bf16_bt GEMM rc");
        let rc = unsafe {
            laiath_kernels::onednn::laiath_onednn_prefill_dense_q4_0_f32in(
                self.qsc as *const u16, self.qs as *const u8, self.a as *const f32, self.qout as *mut f32, m, n, k)
        };
        assert_eq!(rc, 0, "pgq Q4_0 dense GEMM rc");
        assert_eq!(unsafe { laiath_gpu_sync() }, 0);
        (bits_f32(&dev_read::<f32>(self.c, self.m * self.n)), bits_f32(&dev_read::<f32>(self.qout, self.m * self.n)))
    }

    fn free(self) {
        for p in [self.a, self.b, self.c, self.qsc, self.qs, self.qout] {
            unsafe { laiath_gpu_free(p) };
        }
    }
}

/// Positive control of the bf16 GEMM: C[i][j] = sum_k A[i][k] * B[j][k] (A already bf16-exact), tolerance 1e-3 of
/// the absolute-product sum.
fn check_gemm_ref(c_bits: &[u32], a: &[f32], b: &[u16], m: usize, k: usize, n: usize, who: &str) {
    let bf = |h: u16| f32::from_bits((h as u32) << 16) as f64;
    for &(i, j) in &[(0usize, 0usize), (m - 1, n - 1), (m / 2, n / 3), (7, 301)] {
        let want: f64 = (0..k).map(|t| a[i * k + t] as f64 * bf(b[j * k + t])).sum();
        let mag: f64 = (0..k).map(|t| (a[i * k + t] as f64 * bf(b[j * k + t])).abs()).sum();
        let got = f32::from_bits(c_bits[i * n + j]) as f64;
        let tol = 1e-3 * mag + 1e-6;
        assert!((got - want).abs() <= tol, "{who}: C[{i}][{j}] = {got}, want {want} (tol {tol})");
    }
}

/// S4 / S5: two contexts on two threads build and run their own oneDNN engines, streams, primitive caches and pgq
/// arenas concurrently; every result equals that card's solo (other thread idle) result, bit for bit.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD2 U1)"]
fn two_ctx_two_threads_onednn() {
    require_two();
    let sh = Arc::new(SharedCtx::new(&[0, 1]).expect("shared ctx"));
    let turn = Arc::new(Barrier::new(2));
    let mut hs = Vec::new();
    for card in 0..2i32 {
        let (sh, turn) = (sh.clone(), turn.clone());
        hs.push(std::thread::spawn(move || {
            let ctx = DeviceCtx::new(card, &sh).expect("ctx");
            ctx.bind().expect("bind");
            let (g, a_h, b_h) = GemmCase::new(0x0DD0 + card as u64);
            assert_eq!(owner(g.c), card, "card {card}: output buffer owner");
            // Solo phase: card 0 first, then card 1 (each card builds its oneDNN state with the other idle).
            let mut solo = (Vec::new(), Vec::new());
            for phase in 0..2 {
                if phase == card {
                    solo = g.run();
                }
                turn.wait();
            }
            check_gemm_ref(&solo.0, &a_h, &b_h, g.m, g.k, g.n, &format!("card {card} bf16 GEMM"));
            assert!(solo.1.iter().any(|&b| b != 0), "card {card}: Q4_0 GEMM wrote nothing");
            for i in 0..200 {
                let r = g.run();
                assert!(r.0 == solo.0, "card {card} iter {i}: oneDNN bf16 GEMM differs from the solo run");
                assert!(r.1 == solo.1, "card {card} iter {i}: pgq Q4_0 GEMM differs from the solo run");
            }
            g.free();
            mc_peer::ctx_unbind().expect("unbind");
            drop(ctx);
            println!("MC-KD2b two_ctx_two_threads_onednn card={card} iters=200");
            solo
        }));
    }
    let r: Vec<_> = hs.into_iter().map(|h| h.join().expect("worker panicked")).collect();
    assert!(r[0].0 != r[1].0, "per-card inputs differ, so the outputs must too");
    println!("MC-KD2b two_ctx_two_threads_onednn PASS");
}

/// Device buffers of one qwen4moe Q4_K/Q5_K/Q8_0 decode MoE block (MOE_Q4K_DECODE_SHAPE) and one hc_mix_decode_q8
/// (HC_MIX_DECODE_SHAPE) with synthetic finite weights, plus their outputs and scratch.
struct Q4mCase {
    // FFI argument order: x .. shexp_gate_inp (22 inputs), then out, logits, idx, wgt, act, sha, ssc, xr.
    moe: Vec<*mut u8>,
    // res, block_out, inj_prev, gamma, w_inject_d/q, w_down_d/q, w_up_d/q, scratch, mixed, inj_out.
    hc: Vec<*mut u8>,
}

impl Q4mCase {
    fn new(seed: u64) -> Self {
        let (hid, ffn, ne, k) = laiath_kernels::qwen4moe::MOE_Q4K_DECODE_SHAPE;
        let gblk = ne * ffn * (hid / 256); // Q4_K gate / up blocks
        let dblk = ne * hid * (ffn / 256); // Q5_K down blocks
        let s = |i: u64| seed.wrapping_mul(131) ^ (i << 20);
        let mut moe = vec![dev_upload(&normals(hid, s(1), 1.0)), dev_upload(&bf16_bits(&normals(ne * hid, s(2), 0.05)))];
        for t in 0..2u64 {
            moe.push(dev_upload(&halves(gblk, s(10 + t)))); // d
            moe.push(dev_upload(&halves(gblk, s(20 + t)))); // dmin
            moe.push(dev_upload(&pattern(gblk * 12, s(30 + t)))); // scales
            moe.push(dev_upload(&pattern(gblk * 128, s(40 + t)))); // qs
        }
        moe.push(dev_upload(&halves(dblk, s(50))));
        moe.push(dev_upload(&halves(dblk, s(51))));
        moe.push(dev_upload(&pattern(dblk * 12, s(52))));
        moe.push(dev_upload(&pattern(dblk * 32, s(53))));
        moe.push(dev_upload(&pattern(dblk * 128, s(54))));
        for (rows, cols, t) in [(ffn, hid, 60u64), (ffn, hid, 62), (hid, ffn, 64)] {
            moe.push(dev_upload(&halves(rows * cols / 32, s(t)))); // Q8_0 scales
            moe.push(dev_upload(&pattern(rows * cols, s(t + 1)))); // Q8_0 values
        }
        moe.push(dev_upload(&normals(hid, s(70), 0.05))); // shexp_gate_inp
        for bytes in [hid * 4, ne * 4, k * 4, k * 4, k * ffn * 4, ffn * 4, 16, hid * 4] {
            moe.push(dev_zeroed(bytes));
        }
        assert_eq!(moe.len(), 30);
        let (hc, hh, lr) = laiath_kernels::qwen4moe::HC_MIX_DECODE_SHAPE;
        let w = hc * hh;
        let hcv = vec![
            dev_zeroed(w * 4),                       // res (mode 2 INIT overwrites it)
            dev_upload(&normals(hh, s(80), 1.0)),    // block_out
            dev_upload(&normals(hc, s(81), 1.0)),    // inj_prev
            dev_upload(&normals(w, s(82), 1.0)),     // gamma
            dev_upload(&halves(hc * w / 32, s(83))), // w_inject_d
            dev_upload(&pattern(hc * w, s(84))),     // w_inject_q
            dev_upload(&halves(lr * w / 32, s(85))), // w_down_d
            dev_upload(&pattern(lr * w, s(86))),     // w_down_q
            dev_upload(&halves(w * lr / 32, s(87))), // w_up_d
            dev_upload(&pattern(w * lr, s(88))),     // w_up_q
            dev_zeroed(laiath_kernels::qwen4moe::HC_MIX_DECODE_SCRATCH * 4),
            dev_zeroed(hh * 4), // mixed
            dev_zeroed(64),     // inj_out
        ];
        Q4mCase { moe, hc: hcv }
    }

    /// Runs the MoE decode block and hc_mix; returns (MoE out bits, hc mixed + inj_out bits).
    fn run(&self) -> (Vec<u32>, Vec<u32>) {
        let (hid, ffn, ne, k) = laiath_kernels::qwen4moe::MOE_Q4K_DECODE_SHAPE;
        let p = &self.moe;
        let rc = unsafe {
            laiath_kernels::qwen4moe::laiath_qwen4moe_moe_q4k_decode(
                p[0] as _, p[1] as _, p[2] as _, p[3] as _, p[4] as _, p[5] as _, p[6] as _, p[7] as _, p[8] as _,
                p[9] as _, p[10] as _, p[11] as _, p[12] as _, p[13] as _, p[14] as _, p[15] as _, p[16] as _,
                p[17] as _, p[18] as _, p[19] as _, p[20] as _, p[21] as _, p[22] as _, p[23] as _, p[24] as _,
                p[25] as _, p[26] as _, p[27] as _, p[28] as _, p[29] as _, hid as i32, ffn as i32, ne as i32,
                k as i32)
        };
        assert_eq!(rc, 0, "qwen4moe MoE q4k decode rc");
        let (hc, hh, lr) = laiath_kernels::qwen4moe::HC_MIX_DECODE_SHAPE;
        let q = &self.hc;
        let rc = unsafe {
            laiath_kernels::qwen4moe::laiath_qwen4moe_hc_mix_decode_q8(
                2, q[0] as _, q[1] as _, q[2] as _, q[3] as _, q[4] as _, q[5] as _, q[6] as _, q[7] as _,
                q[8] as _, q[9] as _, q[10] as _, q[11] as _, q[12] as _, hc as i32, hh as i32, lr as i32, 1e-6)
        };
        assert_eq!(rc, 0, "qwen4moe hc_mix_decode_q8 rc");
        assert_eq!(unsafe { laiath_gpu_sync() }, 0);
        let mut hcb = bits_f32(&dev_read::<f32>(q[11], hh));
        hcb.extend(bits_f32(&dev_read::<f32>(q[12], hc)));
        (bits_f32(&dev_read::<f32>(p[22], hid)), hcb)
    }

    fn free(self) {
        for p in self.moe.into_iter().chain(self.hc) {
            unsafe { laiath_gpu_free(p) };
        }
    }
}

/// S9 / RT-6: two threads, each bound to its card, run qwen4moe MoE decode + pgq Q4_0 prefill GEMM + oneDNN bf16
/// GEMM + hc_mix_decode_q8 1000 times concurrently; every output equals that card's solo result bit for bit, and
/// the card's free device memory is flat after warm-up (no per-call or per-card-switch re-allocation).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD2 U1)"]
fn alternating_two_card_no_leak() {
    require_two();
    const ITERS: usize = 1000;
    const WARM: usize = 50;
    const LEAK_TOL: i64 = 8 << 20;
    let sh = Arc::new(SharedCtx::new(&[0, 1]).expect("shared ctx"));
    let turn = Arc::new(Barrier::new(2));
    let mut hs = Vec::new();
    for card in 0..2i32 {
        let (sh, turn) = (sh.clone(), turn.clone());
        hs.push(std::thread::spawn(move || {
            let ctx = DeviceCtx::new(card, &sh).expect("ctx");
            ctx.bind().expect("bind");
            let seed = 0xA17 + 7 * card as u64;
            let (g, _, _) = GemmCase::new(seed);
            let q = Q4mCase::new(seed);
            let mut solo = ((Vec::new(), Vec::new()), (Vec::new(), Vec::new()));
            for phase in 0..2 {
                if phase == card {
                    solo = (g.run(), q.run());
                }
                turn.wait();
            }
            assert!(solo.1 .0.iter().any(|&b| b != 0), "card {card}: MoE decode wrote nothing");
            assert!(solo.1 .1.iter().any(|&b| b != 0), "card {card}: hc_mix wrote nothing");
            let mut free0 = -1i64;
            for i in 0..ITERS {
                let r = (g.run(), q.run());
                assert!(r.0 .0 == solo.0 .0, "card {card} iter {i}: oneDNN bf16 GEMM differs from the solo run");
                assert!(r.0 .1 == solo.0 .1, "card {card} iter {i}: pgq Q4_0 GEMM differs from the solo run");
                assert!(r.1 .0 == solo.1 .0, "card {card} iter {i}: MoE decode differs from the solo run");
                assert!(r.1 .1 == solo.1 .1, "card {card} iter {i}: hc_mix differs from the solo run");
                if i == WARM {
                    free0 = unsafe { laiath_gpu_device_free_bytes() };
                    assert!(free0 > 0, "card {card}: device free bytes unavailable ({free0}); set ZES_ENABLE_SYSMAN=1");
                }
            }
            let free1 = unsafe { laiath_gpu_device_free_bytes() };
            let drop_bytes = free0 - free1;
            println!("MC-KD2b alternating card={card} iters={ITERS} free_after_warmup={free0} free_end={free1} drop={drop_bytes}");
            assert!(drop_bytes <= LEAK_TOL, "card {card}: device memory dropped {drop_bytes} B after warm-up (leak)");
            g.free();
            q.free();
            mc_peer::ctx_unbind().expect("unbind");
            drop(ctx);
        }));
    }
    for h in hs {
        h.join().expect("worker panicked");
    }
    println!("MC-KD2b alternating_two_card_no_leak PASS");
}

/// One BF16-weight GEMM call of esimd_bf16w_matvec.cpp: (m, nrows, ncols, grain). Covers the grain tiles with an
/// overlapping last tile (m = 2300), the padded single tile (m = 100 < G, f32 tile in the scratch), the grain-0
/// 512-row chunk body (m = 1500) and a second (K, N) whose larger staging need grows the scratch mid-loop.
const BF16W_CASES: [(usize, usize, usize, i32); 4] =
    [(2300, 512, 2048, 256), (100, 512, 2048, 256), (1500, 512, 2048, 0), (2300, 2048, 4096, 256)];

/// V09 fix (kernel-debug-handoff-3): the activation staging scratch of laiath_bf16w_gemm_f32io is per bound
/// context. Two threads, each bound to its card, run the four BF16W_CASES on different inputs concurrently 100
/// times; every output equals that card's solo result (other card idle) bit for bit, and the solo result matches a
/// host reference. A process-shared scratch fails this (one card's staging kernel overwrites rows the other card's
/// GEMM is reading, or a grow frees the buffer under it).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (V09 fix U1)"]
fn bf16w_gemm_two_threads() {
    require_two();
    const ITERS: usize = 100;
    let sh = Arc::new(SharedCtx::new(&[0, 1]).expect("shared ctx"));
    let turn = Arc::new(Barrier::new(2));
    let start = Arc::new(Barrier::new(2));
    let mut hs = Vec::new();
    for card in 0..2i32 {
        let (sh, turn, start) = (sh.clone(), turn.clone(), start.clone());
        hs.push(std::thread::spawn(move || {
            let ctx = DeviceCtx::new(card, &sh).expect("ctx");
            ctx.bind().expect("bind");
            // Per case: device weight / input / output and the host copies for the reference check.
            let mut bufs = Vec::new();
            for (ci, &(m, n, k, _)) in BF16W_CASES.iter().enumerate() {
                let seed = 0xBF16_0000 + ((card as u64) << 8) + ci as u64;
                // Inputs are bf16-exact, so the kernel's RNE staging is the identity and the reference is exact.
                let a_h: Vec<f32> =
                    bf16_bits(&normals(m * k, seed, 1.0)).iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
                let w_h = bf16_bits(&normals(n * k, seed ^ 0x5EED, 0.05));
                bufs.push((dev_upload(&w_h), dev_upload(&a_h), dev_zeroed(m * n * 4), a_h, w_h));
            }
            let run = |bufs: &Vec<(*mut u8, *mut u8, *mut u8, Vec<f32>, Vec<u16>)>| -> Vec<Vec<u32>> {
                let mut out = Vec::new();
                for (ci, &(m, n, k, g)) in BF16W_CASES.iter().enumerate() {
                    let (w, a, c, _, _) = &bufs[ci];
                    let rc = unsafe {
                        laiath_kernels::bf16w::laiath_bf16w_gemm_f32io(
                            *w as *const u16, *a as *const f32, *c as *mut f32, m as i32, n as i32, k as i32, g)
                    };
                    assert_eq!(rc, 0, "card {card} case {ci}: bf16w gemm rc");
                }
                assert_eq!(unsafe { laiath_gpu_sync() }, 0);
                for (ci, &(m, n, _, _)) in BF16W_CASES.iter().enumerate() {
                    out.push(bits_f32(&dev_read::<f32>(bufs[ci].2, m * n)));
                }
                out
            };
            // Solo phase: card 0 first, then card 1 (its scratch is allocated and grown with the other card idle).
            let mut solo = Vec::new();
            for phase in 0..2 {
                if phase == card {
                    solo = run(&bufs);
                }
                turn.wait();
            }
            for (ci, &(m, n, k, _)) in BF16W_CASES.iter().enumerate() {
                check_gemm_ref(&solo[ci], &bufs[ci].3, &bufs[ci].4, m, k, n, &format!("card {card} case {ci}"));
            }
            start.wait();
            for i in 0..ITERS {
                let r = run(&bufs);
                for ci in 0..BF16W_CASES.len() {
                    let bad = r[ci].iter().zip(&solo[ci]).filter(|(x, y)| x != y).count();
                    assert!(bad == 0, "card {card} iter {i} case {ci}: {bad} output elements differ from the solo run");
                }
            }
            for (w, a, c, _, _) in bufs {
                for p in [w, a, c] {
                    unsafe { laiath_gpu_free(p) };
                }
            }
            mc_peer::ctx_unbind().expect("unbind");
            drop(ctx);
            println!("MC-V09 bf16w_gemm_two_threads card={card} iters={ITERS} cases={}", BF16W_CASES.len());
            solo
        }));
    }
    let r: Vec<_> = hs.into_iter().map(|h| h.join().expect("worker panicked")).collect();
    assert!(r[0][0] != r[1][0], "per-card inputs differ, so the outputs must too");
    println!("MC-V09 bf16w_gemm_two_threads PASS");
}

/// KD2c (RT-56 revised): `DeviceArena::new` on a Bound view is device-only on the thread's card, also with
/// `LAIATH_ARENA_SHARED=1` set (the env override is ignored under a bound context).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD2c U4)"]
fn bound_arena_device_only() {
    require_two();
    let sh = Arc::new(SharedCtx::new(&[0, 1]).expect("shared ctx"));
    for env_shared in [false, true] {
        if env_shared {
            unsafe { std::env::set_var("LAIATH_ARENA_SHARED", "1") };
        }
        let start = Arc::new(Barrier::new(2));
        let mut hs = Vec::new();
        for card in 0..2i32 {
            let (sh, start) = (sh.clone(), start.clone());
            hs.push(std::thread::spawn(move || {
                let ctx = DeviceCtx::new(card, &sh).expect("ctx");
                ctx.bind().expect("bind");
                let view = GpuDevice::bound_view(card);
                start.wait();
                let arena = DeviceArena::new(&view, 1 << 20).expect("bound arena");
                assert!(!arena.is_shared(), "card {card} env_shared={env_shared}: bound arena reports shared");
                assert_eq!(owner(arena.base_ptr()), card, "card {card} env_shared={env_shared}: arena owner");
                drop(arena);
                assert_eq!(unsafe { laiath_gpu_sync() }, 0);
                mc_peer::ctx_unbind().expect("unbind");
                drop(view);
                drop(ctx);
                println!("MC-KD2c bound_arena card={card} env_shared={env_shared} shared=false owner={card}");
            }));
        }
        for h in hs {
            h.join().expect("worker panicked");
        }
    }
    unsafe { std::env::remove_var("LAIATH_ARENA_SHARED") };
    println!("MC-KD2c bound_arena_device_only PASS");
}
