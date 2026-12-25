// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Copy-queue tier FFI (dGPU SMoE 3-tier, WP3): `raw_copy_swap` ordering,
//! copy-queue host waits, tagged (tier) vs legacy event lists, device free bytes.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise). Every buffer holds
//! distinct pseudo-random (incompressible) bytes, so an equality can only come
//! from the copy under test.
//!
//! Run:
//!   cargo test --offline -p laiath-kernels --features sycl \
//!     --test copy_queue_swap_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{
    copy_events_pending, depend_on_copies, depend_on_copies_tiers, device_free_memory_bytes,
    raw_copy_queue_wait, raw_copy_queue_wait_tiers, raw_copy_swap, raw_free_tracked,
    raw_malloc_device_only, raw_memcpy_d2h, raw_memcpy_d2h_copy_queue, raw_memcpy_h2d,
    raw_memcpy_h2d_copy_queue, raw_memcpy_h2d_copy_queue_tiers, GpuDevice, HostBuffer,
    prefill_bcs_init, raw_memcpy_h2d_bcs,
};
use laiath_kernels::elementwise::laiath_esimd_add;
use std::time::Instant;

const N: usize = 2 * 1024 * 1024; // one expert slot (~2.04 MB in the real pool)
const SLOTS: usize = 64;

/// xorshift64* fill; distinct seed per buffer.
fn fill(dst: &mut [u8], seed: u64) {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for chunk in dst.chunks_mut(8) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
        chunk.copy_from_slice(&v[..chunk.len()]);
    }
}

fn rand_vec(seed: u64) -> Vec<u8> {
    let mut v = vec![0u8; N];
    fill(&mut v, seed);
    v
}

fn host(seed: u64) -> HostBuffer {
    let h = HostBuffer::new(N).expect("malloc_host");
    fill(host_mut(&h), seed);
    h
}

fn host_mut(h: &HostBuffer) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr(), N) }
}

fn host_ref(h: &HostBuffer) -> &[u8] {
    unsafe { std::slice::from_raw_parts(h.as_ptr(), N) }
}

fn dev_alloc() -> *mut u8 {
    let p = raw_malloc_device_only(N);
    assert!(!p.is_null(), "raw_malloc_device_only({N}) returned null");
    p
}

fn dev_write(dev: *mut u8, data: &[u8]) {
    assert_eq!(raw_memcpy_h2d(dev, data.as_ptr(), data.len()), 0, "raw_memcpy_h2d");
}

fn dev_read(dev: *const u8) -> Vec<u8> {
    let mut v = vec![0u8; N];
    assert_eq!(raw_memcpy_d2h(v.as_mut_ptr(), dev, N), 0, "raw_memcpy_d2h");
    v
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Drain every list so a test starts from a known state.
fn drain_all(gpu: &GpuDevice) {
    assert_eq!(raw_copy_queue_wait(), 0);
    assert_eq!(depend_on_copies(), 0);
    assert_eq!(raw_copy_queue_wait_tiers(), 0);
    gpu.sync();
    assert_eq!(copy_events_pending(false), 0);
    assert_eq!(copy_events_pending(true), 0);
}

#[test]
fn copy_swap_orders_d2h_before_h2d() {
    let gpu = GpuDevice::init().expect("GPU init");
    drain_all(&gpu);

    // Row 1: 64 distinct slots, swaps issued back-to-back, one barrier + sync.
    let devs: Vec<*mut u8> = (0..SLOTS).map(|_| dev_alloc()).collect();
    let old: Vec<Vec<u8>> = (0..SLOTS).map(|i| rand_vec(1000 + i as u64)).collect();
    for (d, o) in devs.iter().zip(&old) {
        dev_write(*d, o);
    }
    let ins: Vec<HostBuffer> = (0..SLOTS).map(|i| host(2000 + i as u64)).collect();
    let outs: Vec<HostBuffer> = (0..SLOTS).map(|i| host(3000 + i as u64)).collect();
    for i in 0..SLOTS {
        assert_ne!(old[i].as_slice(), host_ref(&ins[i]), "slot {i}: dev == host_in before swap");
        assert_ne!(old[i].as_slice(), host_ref(&outs[i]), "slot {i}: dev == host_out before swap");
    }
    for i in 0..SLOTS {
        assert_eq!(raw_copy_swap(devs[i], outs[i].as_mut_ptr(), ins[i].as_ptr(), N), 0, "swap {i}");
    }
    assert_eq!(depend_on_copies(), 0); // legacy barrier also covers tier copies
    gpu.sync();
    for i in 0..SLOTS {
        assert!(host_ref(&outs[i]) == old[i].as_slice(), "slot {i}: host_out != OLD dev");
        assert!(dev_read(devs[i]) == host_ref(&ins[i]), "slot {i}: dev != host_in");
    }
    assert_eq!(raw_copy_queue_wait_tiers(), 0);
    eprintln!("[copy_swap] row1: {SLOTS} distinct slots ok");

    // Row 2: the SAME slot 64x in a row; each swap must read out exactly what the
    // previous swap wrote in. Swaps are ordered only within one call, so (as in
    // the tier code's begin_batch) a tier wait separates reuses of one slot.
    let slot = devs[0];
    let mut prev = dev_read(slot);
    let mut swap_us = Vec::with_capacity(SLOTS);
    for k in 0..SLOTS {
        let hin = host(5000 + k as u64);
        let hout = host(6000 + k as u64);
        assert_ne!(prev.as_slice(), host_ref(&hin), "reuse {k}: dev == host_in before swap");
        let t0 = Instant::now();
        assert_eq!(raw_copy_swap(slot, hout.as_mut_ptr(), hin.as_ptr(), N), 0, "reuse swap {k}");
        assert_eq!(raw_copy_queue_wait_tiers(), 0);
        swap_us.push(t0.elapsed().as_secs_f64() * 1e6);
        assert!(host_ref(&hout) == prev.as_slice(), "reuse {k}: host_out != previous dev content");
        prev = host_ref(&hin).to_vec();
    }
    assert!(dev_read(slot) == prev, "same-slot chain: final dev != last host_in");

    // One-direction reference cost (A4: swap is D2H+H2D).
    let mut h2d_us = Vec::with_capacity(SLOTS);
    for k in 0..SLOTS {
        let hin = host(7000 + k as u64);
        let t0 = Instant::now();
        assert_eq!(raw_memcpy_h2d_copy_queue_tiers(slot, hin.as_ptr(), N), 0);
        assert_eq!(raw_copy_queue_wait_tiers(), 0);
        h2d_us.push(t0.elapsed().as_secs_f64() * 1e6);
        assert!(dev_read(slot) == host_ref(&hin), "h2d_tiers {k}: dev != src");
    }
    eprintln!("SWAP_US med={:.1} bytes={N}", median(swap_us));
    eprintln!("H2D_US med={:.1} bytes={N}", median(h2d_us));

    for d in devs {
        raw_free_tracked(d, N);
    }
    eprintln!("copy_swap_orders_d2h_before_h2d GPU_RAN=1");
}

/// KR18: `host_in` null = D2H-only demotion, one tagged tier event, no wait;
/// retired by the tier host wait. Then the full swap path on the same slot.
#[test]
fn copy_swap_null_host_in_is_tier_d2h_only() {
    let gpu = GpuDevice::init().expect("GPU init");
    drain_all(&gpu);

    // Negative controls: null dev / host_out still rejected, nothing queued.
    let h = host(40_000);
    assert_eq!(raw_copy_swap(std::ptr::null_mut(), h.as_mut_ptr(), std::ptr::null(), N), -1);
    let d0 = dev_alloc();
    assert_eq!(raw_copy_swap(d0, std::ptr::null_mut(), std::ptr::null(), N), -1);
    assert_eq!(copy_events_pending(true), 0);
    raw_free_tracked(d0, N);

    // Row 1: SLOTS distinct demotions issued back-to-back, one tier wait.
    let devs: Vec<*mut u8> = (0..SLOTS).map(|_| dev_alloc()).collect();
    let old: Vec<Vec<u8>> = (0..SLOTS).map(|i| rand_vec(41_000 + i as u64)).collect();
    for (d, o) in devs.iter().zip(&old) {
        dev_write(*d, o);
    }
    let outs: Vec<HostBuffer> = (0..SLOTS).map(|i| host(42_000 + i as u64)).collect();
    for i in 0..SLOTS {
        assert_ne!(old[i].as_slice(), host_ref(&outs[i]), "slot {i}: dev == host_out before d2h");
    }
    for i in 0..SLOTS {
        assert_eq!(raw_copy_swap(devs[i], outs[i].as_mut_ptr(), std::ptr::null(), N), 0, "d2h {i}");
    }
    assert_eq!(copy_events_pending(true), SLOTS, "one tagged event per d2h-only call");
    assert_eq!(copy_events_pending(false), 0, "d2h-only must not touch the legacy list");
    assert_eq!(raw_copy_queue_wait_tiers(), 0);
    assert_eq!(copy_events_pending(true), 0);
    for i in 0..SLOTS {
        assert!(host_ref(&outs[i]) == old[i].as_slice(), "slot {i}: host_out != dev (d2h-only)");
        assert!(dev_read(devs[i]) == old[i], "slot {i}: d2h-only modified dev");
    }
    eprintln!("[copy_swap_null] row1: {SLOTS} d2h-only demotions ok");

    // Row 2: non-null host_in on the same slots is the unchanged swap
    // (two tagged events per call, D2H before H2D).
    let ins: Vec<HostBuffer> = (0..SLOTS).map(|i| host(43_000 + i as u64)).collect();
    let outs2: Vec<HostBuffer> = (0..SLOTS).map(|i| host(44_000 + i as u64)).collect();
    for i in 0..SLOTS {
        assert_eq!(raw_copy_swap(devs[i], outs2[i].as_mut_ptr(), ins[i].as_ptr(), N), 0, "swap {i}");
    }
    assert_eq!(copy_events_pending(true), 2 * SLOTS, "swap still tags two events per call");
    assert_eq!(raw_copy_queue_wait_tiers(), 0);
    for i in 0..SLOTS {
        assert!(host_ref(&outs2[i]) == old[i].as_slice(), "slot {i}: swap host_out != OLD dev");
        assert!(dev_read(devs[i]) == host_ref(&ins[i]), "slot {i}: swap dev != host_in");
    }
    eprintln!("[copy_swap_null] row2: {SLOTS} swaps unchanged");

    drain_all(&gpu);
    for d in devs {
        raw_free_tracked(d, N);
    }
    eprintln!("copy_swap_null_host_in_is_tier_d2h_only GPU_RAN=1");
}

#[test]
fn copy_queue_wait_retires_all() {
    let gpu = GpuDevice::init().expect("GPU init");
    drain_all(&gpu);
    let devs: Vec<*mut u8> = (0..SLOTS).map(|_| dev_alloc()).collect();

    // Row 1: 64 pending legacy H2D, then one host wait; no compute barrier.
    let srcs: Vec<HostBuffer> = (0..SLOTS).map(|i| host(10_000 + i as u64)).collect();
    for i in 0..SLOTS {
        assert_eq!(raw_memcpy_h2d_copy_queue(devs[i], srcs[i].as_ptr(), N), 0, "h2d {i}");
    }
    assert_eq!(raw_copy_queue_wait(), 0);
    for i in 0..SLOTS {
        assert!(dev_read(devs[i]) == host_ref(&srcs[i]), "h2d row slot {i}: dev != src");
    }
    eprintln!("[wait] row1: {SLOTS} H2D retired");

    // Row 2: 64 pending D2H on the copy queue from distinct device buffers.
    let vals: Vec<Vec<u8>> = (0..SLOTS).map(|i| rand_vec(11_000 + i as u64)).collect();
    for (d, v) in devs.iter().zip(&vals) {
        dev_write(*d, v);
    }
    let dsts: Vec<HostBuffer> = (0..SLOTS).map(|i| host(12_000 + i as u64)).collect();
    for i in 0..SLOTS {
        assert_ne!(host_ref(&dsts[i]), vals[i].as_slice());
        assert_eq!(raw_memcpy_d2h_copy_queue(dsts[i].as_mut_ptr(), devs[i], N), 0, "d2h {i}");
    }
    assert_eq!(raw_copy_queue_wait(), 0);
    for i in 0..SLOTS {
        assert!(host_ref(&dsts[i]) == vals[i].as_slice(), "d2h row slot {i}: host != dev");
    }
    eprintln!("[wait] row2: {SLOTS} D2H retired");

    // Row 3: 64 pending tier H2D, tier host wait drains the tier list.
    let srcs3: Vec<HostBuffer> = (0..SLOTS).map(|i| host(13_000 + i as u64)).collect();
    for i in 0..SLOTS {
        assert_eq!(raw_memcpy_h2d_copy_queue_tiers(devs[i], srcs3[i].as_ptr(), N), 0);
    }
    assert_eq!(copy_events_pending(true), SLOTS);
    assert_eq!(raw_copy_queue_wait_tiers(), 0);
    assert_eq!(copy_events_pending(true), 0);
    for i in 0..SLOTS {
        assert!(dev_read(devs[i]) == host_ref(&srcs3[i]), "tier row slot {i}: dev != src");
    }
    eprintln!("[wait] row3: {SLOTS} tier H2D retired");

    drain_all(&gpu);
    for d in devs {
        raw_free_tracked(d, N);
    }
    eprintln!("copy_queue_wait_retires_all GPU_RAN=1");
}

#[test]
fn tiers_events_isolated_from_legacy() {
    let gpu = GpuDevice::init().expect("GPU init");
    drain_all(&gpu);
    let (dev_l, dev_t, dev_t2) = (dev_alloc(), dev_alloc(), dev_alloc());
    let (src_l, src_t, src_t2) = (host(20_000), host(20_001), host(20_002));

    assert_eq!(raw_memcpy_h2d_copy_queue(dev_l, src_l.as_ptr(), N), 0);
    assert_eq!(raw_memcpy_h2d_copy_queue_tiers(dev_t, src_t.as_ptr(), N), 0);
    assert_eq!((copy_events_pending(false), copy_events_pending(true)), (1, 1));

    // Tier barrier: takes nothing from the legacy list, keeps its own list for
    // the later host wait.
    assert_eq!(depend_on_copies_tiers(), 0);
    assert_eq!((copy_events_pending(false), copy_events_pending(true)), (1, 1),
        "tier barrier must not drain the legacy list nor its own list");
    gpu.sync();
    assert!(dev_read(dev_t) == host_ref(&src_t), "tier barrier did not order the tier copy");

    // Legacy barrier: drains the legacy list, reads (not drains) the tier list.
    assert_eq!(depend_on_copies(), 0);
    assert_eq!((copy_events_pending(false), copy_events_pending(true)), (0, 1));
    gpu.sync();
    assert!(dev_read(dev_l) == host_ref(&src_l), "legacy barrier did not order the legacy copy");

    // Legacy barrier also waits a pending tier copy.
    assert_eq!(raw_memcpy_h2d_copy_queue_tiers(dev_t2, src_t2.as_ptr(), N), 0);
    assert_eq!(depend_on_copies(), 0);
    gpu.sync();
    assert!(dev_read(dev_t2) == host_ref(&src_t2), "legacy barrier did not order the tier copy");

    assert_eq!(raw_copy_queue_wait_tiers(), 0);
    assert_eq!((copy_events_pending(false), copy_events_pending(true)), (0, 0));
    for d in [dev_l, dev_t, dev_t2] {
        raw_free_tracked(d, N);
    }
    eprintln!("tiers_events_isolated_from_legacy GPU_RAN=1");
}

#[test]
fn device_free_bytes_reported() {
    let gpu = GpuDevice::init().expect("GPU init");
    let total = gpu.global_mem_size();
    let free = device_free_memory_bytes();
    eprintln!("[free] device_free={free:?} global_mem={total}");
    let free = free.expect("ext_intel_free_memory not reported (Level Zero needs ZES_ENABLE_SYSMAN=1)");
    assert!(free > 0 && free <= total, "free={free} total={total}");

    // Informational: delta after a touched 256 MB device-only allocation.
    let big = 256 * 1024 * 1024;
    let p = raw_malloc_device_only(big);
    assert!(!p.is_null());
    let ones = vec![1u8; big];
    assert_eq!(raw_memcpy_h2d(p, ones.as_ptr(), big), 0);
    let after = device_free_memory_bytes();
    eprintln!("[free] after 256MB alloc: device_free={after:?} (delta {:?} MB)",
        after.map(|a| (free as i128 - a as i128) / (1024 * 1024)));
    raw_free_tracked(p, big);
    eprintln!("device_free_bytes_reported GPU_RAN=1");
}

// ---------------------------------------------------------------------------
// WP-PF8 Step 0: prefill staged H2D on the copy-only (BCS) engine.
// ---------------------------------------------------------------------------

/// One prefill staging slot of the served model (bytes per expert record).
const PF8_REC: usize = 1_511_424;
const PF8_SLOTS: usize = 32;
/// Busy kernel: f32 add over 3 x 256 MB (~2 ms on B70 at ~500 GB/s).
const PF8_BUSY_N: usize = 64 * 1024 * 1024;

fn pf8_engine_line() -> Option<laiath_kernels::gpu::BcsEngine> {
    match prefill_bcs_init() {
        Ok(e) => {
            eprintln!("PF8-BCS-ENGINE ordinal={} index={} engines={} reason=ok", e.ordinal, e.index, e.engines);
            Some(e)
        }
        Err(rc) => {
            let reason = if rc == -1 { "no_copy_ordinal" } else { "init_failed" };
            eprintln!("PF8-BCS-ENGINE ordinal=-1 index=0 engines=0 reason={reason}");
            eprintln!("SKIP: no copy-only engine");
            None
        }
    }
}

struct Busy { a: *mut u8, b: *mut u8, d: *mut u8 }

impl Busy {
    fn new() -> Self {
        let bytes = PF8_BUSY_N * 4;
        let (a, b, d) = (raw_malloc_device_only(bytes), raw_malloc_device_only(bytes), raw_malloc_device_only(bytes));
        assert!(!a.is_null() && !b.is_null() && !d.is_null(), "busy alloc");
        let ones = vec![1.0f32; PF8_BUSY_N];
        let p = ones.as_ptr() as *const u8;
        assert_eq!(raw_memcpy_h2d(a, p, bytes), 0);
        assert_eq!(raw_memcpy_h2d(b, p, bytes), 0);
        Busy { a, b, d }
    }
    /// Enqueue the busy kernel on the compute queue (no wait).
    fn launch(&self) {
        let rc = unsafe {
            laiath_esimd_add(self.a as *const f32, self.b as *const f32, self.d as *mut f32, PF8_BUSY_N as i32)
        };
        assert_eq!(rc, 0, "laiath_esimd_add busy");
    }
    fn free(self) {
        for p in [self.a, self.b, self.d] {
            raw_free_tracked(p, PF8_BUSY_N * 4);
        }
    }
}

/// Host wait on every legacy-list copy (g_copy_queue and BCS): barrier + compute sync.
fn pf8_wait_copies(gpu: &GpuDevice) {
    assert_eq!(depend_on_copies(), 0);
    gpu.sync();
}

/// U1: BCS vs g_copy_queue H2D rate (32 x 1511424 B, pinned host), alone and
/// concurrent with a ~2 ms compute kernel. Timed on the host (median of 7);
/// asserts only that both paths ran.
#[test]
fn pf8_bcs_h2d_bench() {
    let gpu = GpuDevice::init().expect("GPU init");
    drain_all(&gpu);
    let Some(_eng) = pf8_engine_line() else { return; };

    let srcs: Vec<HostBuffer> = (0..PF8_SLOTS).map(|_| HostBuffer::new(PF8_REC).expect("malloc_host")).collect();
    for (i, h) in srcs.iter().enumerate() {
        fill(unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr(), PF8_REC) }, 90_000 + i as u64);
    }
    let dsts: Vec<*mut u8> = (0..PF8_SLOTS).map(|_| {
        let p = raw_malloc_device_only(PF8_REC);
        assert!(!p.is_null());
        p
    }).collect();
    let busy = Busy::new();
    let total = (PF8_REC * PF8_SLOTS) as f64;
    const REPS: usize = 7;

    let enqueue = |bcs: bool| {
        for i in 0..PF8_SLOTS {
            let rc = if bcs {
                raw_memcpy_h2d_bcs(dsts[i], srcs[i].as_ptr(), PF8_REC, false)
            } else {
                raw_memcpy_h2d_copy_queue(dsts[i], srcs[i].as_ptr(), PF8_REC)
            };
            assert_eq!(rc, 0, "h2d bcs={bcs} slot {i}");
        }
    };

    // Warm-up both paths and the kernel.
    for bcs in [false, true] {
        enqueue(bcs);
        pf8_wait_copies(&gpu);
        assert_eq!(raw_copy_queue_wait(), 0);
    }
    busy.launch();
    gpu.sync();

    // Kernel alone.
    let mut k_us = Vec::new();
    for _ in 0..REPS {
        let t0 = Instant::now();
        busy.launch();
        gpu.sync();
        k_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let kernel_alone = median(k_us);

    let mut ran = [false; 2];
    for (pi, bcs) in [false, true].into_iter().enumerate() {
        let path = if bcs { "bcs" } else { "copy_queue" };
        // Alone.
        let mut c_us = Vec::new();
        for _ in 0..REPS {
            let t0 = Instant::now();
            enqueue(bcs);
            if bcs { pf8_wait_copies(&gpu); } else { assert_eq!(raw_copy_queue_wait(), 0); }
            c_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        drain_all(&gpu);
        let alone = median(c_us);
        eprintln!("PF8-BCS path={path} concurrent=0 gbps={:.2} kernel_us={:.1}", total / alone / 1e3, kernel_alone);
        // Concurrent: kernel first, copies while it runs; kernel time = compute sync,
        // copy time = until the copies are also done.
        let (mut kc, mut cc) = (Vec::new(), Vec::new());
        for _ in 0..REPS {
            let t0 = Instant::now();
            busy.launch();
            enqueue(bcs);
            gpu.sync();
            let t1 = t0.elapsed().as_secs_f64() * 1e6;
            if bcs { pf8_wait_copies(&gpu); } else { assert_eq!(raw_copy_queue_wait(), 0); }
            let t2 = t0.elapsed().as_secs_f64() * 1e6;
            kc.push(t1);
            cc.push(t2);
        }
        drain_all(&gpu);
        eprintln!("PF8-BCS path={path} concurrent=1 gbps={:.2} kernel_us={:.1}",
            total / median(cc) / 1e3, median(kc));
        ran[pi] = true;
    }
    for i in 0..PF8_SLOTS {
        let mut v = vec![0u8; PF8_REC];
        assert_eq!(raw_memcpy_d2h(v.as_mut_ptr(), dsts[i], PF8_REC), 0);
        assert!(v.as_slice() == unsafe { std::slice::from_raw_parts(srcs[i].as_ptr(), PF8_REC) }, "slot {i}: dst != src");
    }
    assert!(ran[0] && ran[1], "both paths ran");
    busy.free();
    for d in dsts {
        raw_free_tracked(d, PF8_REC);
    }
    eprintln!("pf8_bcs_h2d_bench GPU_RAN=1");
}

/// Finite, positive f32 values (bit-exact through `x + 0.0`).
fn pf8_floats(seed: u64, n: usize) -> Vec<f32> {
    let mut b = vec![0u8; n * 4];
    fill(&mut b, seed);
    b.chunks(4).map(|c| 1.0 + (u32::from_le_bytes([c[0], c[1], c[2], c[3]]) >> 9) as f32 * 1e-3).collect()
}

/// U2: a BCS copy with `after_compute=1` overwrites buffer A only after the
/// compute that reads A (queued behind a ~2 ms busy kernel) has run, and the
/// compute after `depend_on_copies` sees the copied bytes. 8 runs. A control
/// with `after_compute=0` shows the race the barrier closes (informational).
#[test]
fn pf8_copy_after_compute_order() {
    let gpu = GpuDevice::init().expect("GPU init");
    drain_all(&gpu);
    if pf8_engine_line().is_none() { return; }

    let n = PF8_REC / 4;
    let old = pf8_floats(70_001, n);
    let new_h = HostBuffer::new(PF8_REC).expect("malloc_host");
    let newv = pf8_floats(70_002, n);
    unsafe { std::ptr::copy_nonoverlapping(newv.as_ptr() as *const u8, new_h.as_mut_ptr(), PF8_REC) };
    let zeros = vec![0.0f32; n];
    let (a, z, o1, o2) = (raw_malloc_device_only(PF8_REC), raw_malloc_device_only(PF8_REC),
                          raw_malloc_device_only(PF8_REC), raw_malloc_device_only(PF8_REC));
    assert!(!a.is_null() && !z.is_null() && !o1.is_null() && !o2.is_null());
    assert_eq!(raw_memcpy_h2d(z, zeros.as_ptr() as *const u8, PF8_REC), 0);
    let busy = Busy::new();
    let read_f32 = |p: *const u8| {
        let mut v = vec![0f32; n];
        assert_eq!(raw_memcpy_d2h(v.as_mut_ptr() as *mut u8, p, PF8_REC), 0);
        v
    };
    let bits_eq = |x: &[f32], y: &[f32]| x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits());

    let run = |after_compute: bool| -> (bool, bool) {
        assert_eq!(raw_memcpy_h2d(a, old.as_ptr() as *const u8, PF8_REC), 0);
        gpu.sync();
        busy.launch();
        // Reads A (queued behind the busy kernel).
        assert_eq!(unsafe { laiath_esimd_add(a as *const f32, z as *const f32, o1 as *mut f32, n as i32) }, 0);
        assert_eq!(raw_memcpy_h2d_bcs(a, new_h.as_ptr(), PF8_REC, after_compute), 0);
        assert_eq!(depend_on_copies(), 0);
        assert_eq!(unsafe { laiath_esimd_add(a as *const f32, z as *const f32, o2 as *mut f32, n as i32) }, 0);
        gpu.sync();
        (bits_eq(&read_f32(o1), &old), bits_eq(&read_f32(o2), &newv))
    };

    let mut mismatches = 0;
    for r in 0..8 {
        let (ok1, ok2) = run(true);
        if !ok1 || !ok2 {
            mismatches += 1;
            eprintln!("PF8-ORDER run={r} pre_read_ok={ok1} post_read_ok={ok2}");
        }
    }
    eprintln!("PF8-ORDER runs=8 mismatches={mismatches}");
    let mut ctrl = 0;
    for _ in 0..8 {
        let (ok1, ok2) = run(false);
        if !ok1 { ctrl += 1; }
        assert!(ok2, "control: compute after depend_on_copies must see the copy");
    }
    eprintln!("PF8-ORDER-CONTROL after_compute=0 runs=8 pre_read_overwritten={ctrl}");
    drain_all(&gpu);
    busy.free();
    for p in [a, z, o1, o2] {
        raw_free_tracked(p, PF8_REC);
    }
    assert_eq!(mismatches, 0, "BCS copy with after_compute=1 raced the compute that reads its dst");
    eprintln!("pf8_copy_after_compute_order GPU_RAN=1");
}

/// FIX8 finding 1: a GPU shutdown tears the BCS queue down (side_queue_teardown);
/// after a re-init the BCS copy re-creates it itself, with no second explicit
/// `prefill_bcs_init` call (the Rust engine choice is latched once per process).
#[test]
fn pf8_bcs_survives_reinit() {
    {
        let gpu = GpuDevice::init().expect("GPU init");
        drain_all(&gpu);
        if pf8_engine_line().is_none() { return; }
    } // drop -> laiath_gpu_shutdown -> BCS queue deleted
    let gpu = GpuDevice::init().expect("GPU re-init");
    drain_all(&gpu);

    let src = HostBuffer::new(PF8_REC).expect("malloc_host");
    fill(unsafe { std::slice::from_raw_parts_mut(src.as_mut_ptr(), PF8_REC) }, 95_001);
    let dst = raw_malloc_device_only(PF8_REC);
    assert!(!dst.is_null());
    let rc = raw_memcpy_h2d_bcs(dst, src.as_ptr(), PF8_REC, false);
    let mut bytes_eq = false;
    if rc == 0 {
        assert_eq!(depend_on_copies(), 0);
        gpu.sync();
        let mut v = vec![0u8; PF8_REC];
        assert_eq!(raw_memcpy_d2h(v.as_mut_ptr(), dst, PF8_REC), 0);
        bytes_eq = v.as_slice() == unsafe { std::slice::from_raw_parts(src.as_ptr(), PF8_REC) };
    }
    eprintln!("PF8-REINIT rc={rc} bytes_eq={}", bytes_eq as u8);
    drain_all(&gpu);
    raw_free_tracked(dst, PF8_REC);
    assert_eq!(rc, 0, "BCS h2d after GPU re-init");
    assert!(bytes_eq, "BCS h2d after GPU re-init: dst != src");
    eprintln!("pf8_bcs_survives_reinit GPU_RAN=1");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
