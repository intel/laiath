// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Issue #507 race repro (diagnostic, GPU only, ignored by default).
//!
//! Two host threads enter Level Zero on one device and one queue (`g_queue`):
//! - "spill" thread (the HTTP-thread `GdnStatePool::copy_slot_to_host` shape): a loop of 2 MiB
//!   `laiath_gpu_memcpy_d2h` copies from a shared-USM arena (`laiath_gpu_malloc_device`) into a
//!   pageable `Vec<u8>`.
//! - "driver" thread (the `prefill.rs` GDN state hand-off shape): a GPU write into a 2 MiB
//!   shared-USM buffer (`laiath_gpu_memcpy_d2d`), then a copy out of that buffer through
//!   `laiath_gpu_memcpy_h2d_raw` (the 2 MiB pinned bounce: a CPU `memcpy` that reads the
//!   GPU-resident shared page) or, in the control variant, through `laiath_gpu_memcpy_d2d`.
//!
//! Variant (env `LAIATH_I507_VARIANT`):
//! - `h2d`     both threads, driver copy via `laiath_gpu_memcpy_h2d_raw` (issue #507 shape)
//! - `d2d`     both threads, driver copy via `laiath_gpu_memcpy_d2d` (no CPU read of shared USM)
//! - `nospill` driver thread only, `h2d` copy
//! - `same`    one thread runs the spill and the driver step alternately (no concurrency)
//! - `deferred` the shape of the issue #507 fix: a requester thread only posts spill requests
//!   to a pending counter (no GPU call); the driver thread keeps the `h2d` step (the faulting
//!   CPU read stays) and runs every posted spill itself between its steps.
//!
//! Bounded: each thread loops for `LAIATH_I507_SECS` seconds (default 30). A monitor prints
//! per-thread progress every 2 s; a thread whose counter does not move for 10 s is reported
//! as `STALL`. The outer watchdog (shell wrapper) kills the process when it does not exit and
//! captures all-thread stacks first. Exit line: `I507-RESULT variant=<v> ... verdict=PASS`.
//!
//! Run (one card, single-card unbound path, as the reporter's server):
//!   LAIATH_I507_VARIANT=h2d cargo test --release -p laiath-kernels --features sycl,mock-kernels \
//!     --test issue507_usm_fault_d2h_race -- --ignored --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{
    laiath_gpu_h2d_staged_reserve, laiath_gpu_memcpy_d2d, laiath_gpu_memcpy_d2h,
    laiath_gpu_memcpy_h2d_raw, raw_free_tracked, raw_malloc_device, GpuDevice,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const SLOT: usize = 2 * 1024 * 1024; // one GDN layer state (32x128x128 f32)
const SPILL_LAYERS: usize = 32; // copy_slot_to_host copies every GDN layer of a slot

#[derive(Clone, Copy)]
struct P(usize);
// SAFETY: plain device addresses handed to FFI copies; lifetimes are bounded by the test body.
unsafe impl Send for P {}

fn alloc_shared(bytes: usize) -> P {
    let p = raw_malloc_device(bytes);
    assert!(!p.is_null(), "raw_malloc_device({bytes}) failed");
    P(p as usize)
}

fn pattern(seed: u8) -> Vec<u8> {
    (0..SLOT).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect()
}

fn spill_once(arena: P, host: &mut [u8]) {
    for l in 0..SPILL_LAYERS {
        let src = (arena.0 + l * SLOT) as *const u8;
        // SAFETY: src is inside the arena (SPILL_LAYERS * SLOT bytes); host holds SLOT bytes.
        let rc = unsafe { laiath_gpu_memcpy_d2h(host.as_mut_ptr(), src, SLOT as i64) };
        assert_eq!(rc, 0, "d2h rc={rc}");
    }
}

fn driver_once(seed: P, state: P, gc: P, via_h2d: bool) {
    // SAFETY: all three are SLOT-byte shared-USM buffers owned by the test.
    unsafe {
        // GPU write into the state buffer (prefill GDN kernels write buf.gdn_state).
        let rc = laiath_gpu_memcpy_d2d(state.0 as *mut u8, seed.0 as *const u8, SLOT as i64);
        assert_eq!(rc, 0, "d2d(state<-seed) rc={rc}");
        if via_h2d {
            // prefill.rs:1169 shape: device src through the h2d entry (pinned bounce memcpy).
            laiath_gpu_memcpy_h2d_raw(gc.0 as *mut u8, state.0 as *const u8, SLOT as i64);
        } else {
            let rc = laiath_gpu_memcpy_d2d(gc.0 as *mut u8, state.0 as *const u8, SLOT as i64);
            assert_eq!(rc, 0, "d2d(gc<-state) rc={rc}");
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "GPU race repro for issue #507; run by hand with --ignored"]
fn issue507_usm_fault_vs_d2h_race() {
    let variant = std::env::var("LAIATH_I507_VARIANT").unwrap_or_else(|_| "h2d".into());
    let secs: u64 = std::env::var("LAIATH_I507_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(30);
    let (spill_on, driver_on, same, via_h2d) = match variant.as_str() {
        "h2d" | "deferred" => (true, true, false, true),
        "d2d" => (true, true, false, false),
        "nospill" => (false, true, false, true),
        "same" => (true, true, true, true),
        v => panic!("unknown LAIATH_I507_VARIANT={v}"),
    };
    let deferred = variant == "deferred";
    let _gpu = GpuDevice::init().expect("GPU init");
    // Same reserve as engine init (laiath-engine-base lib.rs: h2d_bounce = 2 MiB).
    assert_eq!(laiath_gpu_h2d_staged_reserve(SLOT as i64), 0, "h2d bounce reserve");

    let arena = alloc_shared(SPILL_LAYERS * SLOT);
    let seed = alloc_shared(SLOT);
    let state = alloc_shared(SLOT);
    let gc = alloc_shared(SLOT);
    let pat = pattern(7);
    // SAFETY: seed/arena are SLOT / SPILL_LAYERS*SLOT bytes; pat is SLOT bytes (host source).
    unsafe {
        laiath_gpu_memcpy_h2d_raw(seed.0 as *mut u8, pat.as_ptr(), SLOT as i64);
        for l in 0..SPILL_LAYERS {
            laiath_gpu_memcpy_h2d_raw((arena.0 + l * SLOT) as *mut u8, pat.as_ptr(), SLOT as i64);
        }
    }
    eprintln!(
        "I507-START variant={variant} secs={secs} pid={} slot={SLOT} spill_layers={SPILL_LAYERS} \
         arena=0x{:x} state=0x{:x} gc=0x{:x} alloc=laiath_gpu_malloc_device(unbound)",
        std::process::id(), arena.0, state.0, gc.0
    );

    let stop = Arc::new(AtomicBool::new(false));
    let spill_n = Arc::new(AtomicU64::new(0));
    let drv_n = Arc::new(AtomicU64::new(0));
    let deadline = Instant::now() + Duration::from_secs(secs);
    let mut handles = Vec::new();
    // `deferred`: spill requests posted by the requester thread and run by the driver thread.
    let pending = Arc::new(AtomicU64::new(0));
    let req_n = Arc::new(AtomicU64::new(0));

    if deferred {
        let (st, pd, rq) = (stop.clone(), pending.clone(), req_n.clone());
        handles.push(std::thread::Builder::new().name("i507-request".into()).spawn(move || {
            // No GPU call on this thread: post a request whenever fewer than 4 are pending.
            while Instant::now() < deadline && !st.load(Ordering::Relaxed) {
                if pd.load(Ordering::Acquire) < 4 {
                    pd.fetch_add(1, Ordering::AcqRel);
                    rq.fetch_add(1, Ordering::Relaxed);
                } else {
                    std::thread::yield_now();
                }
            }
        }).unwrap());
        let (st, sn, dn, pd) = (stop.clone(), spill_n.clone(), drv_n.clone(), pending.clone());
        handles.push(std::thread::Builder::new().name("i507-driver".into()).spawn(move || {
            let mut host = vec![0u8; SLOT];
            while Instant::now() < deadline && !st.load(Ordering::Relaxed) {
                driver_once(seed, state, gc, via_h2d);
                dn.fetch_add(1, Ordering::Relaxed);
                // Every spill copy runs here, on the driver thread, between driver steps.
                for _ in 0..pd.swap(0, Ordering::AcqRel) {
                    spill_once(arena, &mut host);
                    sn.fetch_add(1, Ordering::Relaxed);
                }
            }
        }).unwrap());
    } else if same {
        let (st, sn, dn) = (stop.clone(), spill_n.clone(), drv_n.clone());
        handles.push(std::thread::Builder::new().name("i507-same".into()).spawn(move || {
            let mut host = vec![0u8; SLOT];
            while Instant::now() < deadline && !st.load(Ordering::Relaxed) {
                spill_once(arena, &mut host);
                sn.fetch_add(1, Ordering::Relaxed);
                driver_once(seed, state, gc, via_h2d);
                dn.fetch_add(1, Ordering::Relaxed);
            }
        }).unwrap());
    } else {
        if spill_on {
            let (st, sn) = (stop.clone(), spill_n.clone());
            handles.push(std::thread::Builder::new().name("i507-spill".into()).spawn(move || {
                let mut host = vec![0u8; SLOT];
                while Instant::now() < deadline && !st.load(Ordering::Relaxed) {
                    spill_once(arena, &mut host);
                    sn.fetch_add(1, Ordering::Relaxed);
                }
            }).unwrap());
        }
        if driver_on {
            let (st, dn) = (stop.clone(), drv_n.clone());
            handles.push(std::thread::Builder::new().name("i507-driver".into()).spawn(move || {
                while Instant::now() < deadline && !st.load(Ordering::Relaxed) {
                    driver_once(seed, state, gc, via_h2d);
                    dn.fetch_add(1, Ordering::Relaxed);
                }
            }).unwrap());
        }
    }

    // Monitor: progress every 2 s; a counter frozen for 10 s while its thread is still due to
    // run is a STALL. The test keeps waiting (the outer watchdog captures stacks and kills).
    let t0 = Instant::now();
    let (mut last_s, mut last_d) = (0u64, 0u64);
    let (mut since_s, mut since_d) = (Instant::now(), Instant::now());
    let mut stalled = false;
    while handles.iter().any(|h| !h.is_finished()) {
        std::thread::sleep(Duration::from_secs(2));
        let (s, d) = (spill_n.load(Ordering::Relaxed), drv_n.load(Ordering::Relaxed));
        if s != last_s { last_s = s; since_s = Instant::now(); }
        if d != last_d { last_d = d; since_d = Instant::now(); }
        let frozen_s = spill_on && since_s.elapsed() >= Duration::from_secs(10);
        let frozen_d = driver_on && since_d.elapsed() >= Duration::from_secs(10);
        eprintln!("I507-PROGRESS t={:.0}s spill={s} driver={d}", t0.elapsed().as_secs_f64());
        if frozen_s || frozen_d {
            if !stalled {
                eprintln!(
                    "I507-STALL t={:.0}s spill={s} (frozen {:.0}s) driver={d} (frozen {:.0}s)",
                    t0.elapsed().as_secs_f64(), since_s.elapsed().as_secs_f64(), since_d.elapsed().as_secs_f64()
                );
            }
            stalled = true;
        }
    }
    for h in handles { h.join().expect("worker panicked"); }

    // Data check: gc must hold the seed pattern copied through state.
    let mut back = vec![0u8; SLOT];
    // SAFETY: gc is SLOT bytes; back is SLOT bytes.
    let rc = unsafe { laiath_gpu_memcpy_d2h(back.as_mut_ptr(), gc.0 as *const u8, SLOT as i64) };
    assert_eq!(rc, 0);
    let data_ok = !driver_on || back == pat;
    let (s, d) = (spill_n.load(Ordering::Relaxed), drv_n.load(Ordering::Relaxed));
    let verdict = if stalled {
        "STALL"
    } else if deferred && s == 0 {
        "NO-SPILL"
    } else if data_ok {
        "PASS"
    } else {
        "DATA-MISMATCH"
    };
    eprintln!(
        "I507-RESULT variant={variant} secs={secs} spill_iters={s} driver_iters={d} \
         requests={} elapsed={:.1}s data_ok={data_ok} verdict={verdict}",
        req_n.load(Ordering::Relaxed),
        t0.elapsed().as_secs_f64()
    );
    raw_free_tracked(arena.0 as *mut u8, SPILL_LAYERS * SLOT);
    for p in [seed, state, gc] { raw_free_tracked(p.0 as *mut u8, SLOT); }
    assert_eq!(verdict, "PASS");
}
