// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD1 ULT U1: Level Zero peer push + 2-rank all-reduce on 2 x B70 (sycl/mc_peer.cpp, plan.md section 2).
//!
//! Every test is `#[ignore]` (needs 2 Level Zero GPUs with peer access) and fails hard with fewer than 2 L0 GPUs
//! (no self-skip). Run serially (RT-29):
//!   cd laiath && cargo test -p laiath-multicard-kernels --features sycl --release --test mc_peer_two_card -- push_8k_m2 push_4m_m2 \
//!     push_rejects_peer_source reduce_waits_own_copy pool_is_host_visible loopback_allreduce_1card \
//!     ptr_device_reports_owner push_8k_m2_threaded --exact --ignored --nocapture --test-threads=1
//! `push_8k_m1` is written but deselected on a box where the probe printed `MC-PROBE-SUMMARY m1=no`:
//! a cross-device wait queued before its signaller never releases there, plan 2.6 note). `add_f32_r2r` is the
//! kernel R2R determinism check (run >= 2x).
//!
//! Positive controls: every exact check compares against a host reference built from the same inputs, and the
//! receive buffers are poisoned before each call, so a push that never lands or a reduce that reads a stale or
//! already-reduced partial fails.

#![cfg(feature = "sycl")]

#[allow(dead_code)]
#[path = "r2r_util.rs"]
mod r2r_util;

use core::ffi::c_void;
use laiath_kernels::gpu::GpuDevice;
use laiath_multicard_kernels::mc_peer::{self, DeviceCtx, SharedCtx, WaitMode};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

const N_EV: i32 = 16;
const POISON: u32 = 0x7FC0_DEAD; // a NaN pattern no sum produces

fn require_two() {
    let n = GpuDevice::device_count();
    assert!(n >= 2, "KD1 U1 needs >= 2 Level Zero GPUs, found {n}");
    assert_eq!(mc_peer::can_access_peer(0, 1), Ok(true), "peer access 0 -> 1");
    assert_eq!(mc_peer::can_access_peer(1, 0), Ok(true), "peer access 1 -> 0");
}

/// Device buffer freed on drop (the context outlives it by scope).
struct Buf<'a> {
    ctx: &'a DeviceCtx,
    p: *mut c_void,
    bytes: usize,
}
impl<'a> Buf<'a> {
    fn new(ctx: &'a DeviceCtx, bytes: usize) -> Self {
        Buf { ctx, p: ctx.rx_alloc(bytes).expect("rx_alloc"), bytes }
    }
    fn f(&self) -> *mut f32 {
        self.p as *mut f32
    }
    fn up_u32(&self, h: &[u32]) {
        assert_eq!(h.len() * 4, self.bytes);
        unsafe { self.ctx.copy_d2d(self.p, h.as_ptr() as *const c_void, self.bytes) }.expect("h2d");
    }
    fn up(&self, h: &[f32]) {
        assert_eq!(h.len() * 4, self.bytes);
        unsafe { self.ctx.copy_d2d(self.p, h.as_ptr() as *const c_void, self.bytes) }.expect("h2d");
    }
    fn down(&self) -> Vec<u32> {
        let mut h = vec![0u32; self.bytes / 4];
        unsafe { self.ctx.copy_d2d(h.as_mut_ptr() as *mut c_void, self.p, self.bytes) }.expect("d2h");
        h
    }
    fn poison(&self) {
        self.up_u32(&vec![POISON; self.bytes / 4]);
    }
}
impl Drop for Buf<'_> {
    fn drop(&mut self) {
        unsafe { self.ctx.free(self.p) }
    }
}

/// Deterministic non-integer floats in [-64, 64), no denormals (so host f32 add is the GPU reference).
fn data(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 40) as f32) / (1u64 << 24) as f32 * 128.0 - 64.0
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

/// One 2-rank all-reduce issued by one thread for both ranks (M2 needs no device-side ordering between them):
/// push both partials, then each rank waits on (E[peer][k], E[own][k]) and reduces in place with the fixed
/// operand order: rank 0 `P_0 + RX_0`, rank 1 `RX_1 + P_1` (DA-1).
fn allreduce_both(c: [&DeviceCtx; 2], p: [*mut f32; 2], rx: [[*mut c_void; 2]; 2], n: usize, k: i32, mode: WaitMode) {
    let s = (k & 1) as usize;
    for r in 0..2 {
        unsafe { c[r].push(rx[1 - r][s], p[r] as *const c_void, n * 4, r as i32, k) }
            .unwrap_or_else(|e| panic!("push rank {r} coll {k}: {e}"));
    }
    for r in 0..2 {
        c[r].wait_coll(r as i32, k, mode).unwrap_or_else(|e| panic!("wait_coll rank {r} coll {k}: {e}"));
        let rxp = rx[r][s] as *const f32;
        let (a, b) = if r == 0 { (p[0] as *const f32, rxp) } else { (rxp, p[1] as *const f32) };
        unsafe { c[r].add_f32(p[r], a, b, n) }.unwrap_or_else(|e| panic!("add rank {r}: {e}"));
    }
}

/// Push + all-reduce over `calls` forward calls of 2 collectives each (slots 0 and 1): after each call the
/// receive buffers hold exactly the peer's partials and both ranks hold bit-identical sums equal to the host sum.
fn push_allreduce(bytes: usize, calls: usize, mode: WaitMode) {
    require_two();
    let n = bytes / 4;
    let sh = SharedCtx::new(&[0, 1]).expect("shared ctx");
    sh.events_init(N_EV).expect("events_init");
    {
        let c0 = DeviceCtx::new(0, &sh).expect("ctx 0");
        let c1 = DeviceCtx::new(1, &sh).expect("ctx 1");
        let p = [Buf::new(&c0, bytes), Buf::new(&c1, bytes)];
        let rx = [[Buf::new(&c0, bytes), Buf::new(&c0, bytes)], [Buf::new(&c1, bytes), Buf::new(&c1, bytes)]];
        let c = [&c0, &c1];
        let pp = [p[0].f(), p[1].f()];
        let rxp = [[rx[0][0].p, rx[0][1].p], [rx[1][0].p, rx[1][1].p]];
        for call in 0..calls {
            let a = data(n, 2 * call as u64 + 1);
            let b = data(n, 2 * call as u64 + 2);
            p[0].up(&a);
            p[1].up(&b);
            for r in &rx {
                r[0].poison();
                r[1].poison();
            }
            allreduce_both(c, pp, rxp, n, 0, mode);
            allreduce_both(c, pp, rxp, n, 1, mode);
            for r in 0..2 {
                c[r].drain(r as i32, 1).unwrap_or_else(|e| panic!("drain rank {r}: {e}"));
            }
            mc_peer::events_reset(2).expect("events_reset");
            let s1: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
            let s2: Vec<f32> = s1.iter().map(|x| x + x).collect();
            assert_eq!(rx[0][0].down(), bits(&b), "call {call}: RX_0[0] != rank 1 partial");
            assert_eq!(rx[1][0].down(), bits(&a), "call {call}: RX_1[0] != rank 0 partial");
            assert_eq!(rx[0][1].down(), bits(&s1), "call {call}: RX_0[1] != rank 1 sum");
            assert_eq!(rx[1][1].down(), bits(&s1), "call {call}: RX_1[1] != rank 0 sum");
            let (r0, r1) = (p[0].down(), p[1].down());
            assert_eq!(r0, r1, "call {call}: rank 0 and rank 1 sums differ (DA-1)");
            assert_eq!(r0, bits(&s2), "call {call}: sum != host reference");
        }
        println!("MC-KD1 push_allreduce bytes={bytes} calls={calls} mode={mode:?} PASS");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD1 U1)"]
fn push_8k_m2() {
    push_allreduce(8 << 10, 1000, WaitMode::Host);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD1 U1)"]
fn push_4m_m2() {
    push_allreduce(4 << 20, 50, WaitMode::Host);
}

/// M1 (device-side dependency). Deselected on a box where the probe printed m1=no; here the waits are queued
/// after the signalling pushes, the order the probe showed working.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "M1 only where the probe printed m1=yes"]
fn push_8k_m1() {
    push_allreduce(8 << 10, 1000, WaitMode::Device);
}

/// DA-5: a push whose source is on the peer card, whose destination is on the source card (real pair, not
/// Loopback) or whose source is host memory is rejected (-3) before anything is enqueued.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD1 U1)"]
fn push_rejects_peer_source() {
    require_two();
    let bytes = 8 << 10;
    let sh = SharedCtx::new(&[0, 1]).expect("shared ctx");
    sh.events_init(N_EV).expect("events_init");
    {
        let c0 = DeviceCtx::new(0, &sh).expect("ctx 0");
        let c1 = DeviceCtx::new(1, &sh).expect("ctx 1");
        let on0 = Buf::new(&c0, bytes);
        let on0b = Buf::new(&c0, bytes);
        let on1 = Buf::new(&c1, bytes);
        let host = vec![0u8; bytes];
        let peer_src = unsafe { c0.push(on1.p, on1.p, bytes, 0, 0) };
        assert_eq!(peer_src, Err(mc_peer::ERR_PUSH_ONLY), "src on the peer card must be rejected");
        let own_dst = unsafe { c0.push(on0b.p, on0.p, bytes, 0, 0) };
        assert_eq!(own_dst, Err(mc_peer::ERR_PUSH_ONLY), "dst on the source card (real pair) must be rejected");
        let host_src = unsafe { c0.push(on1.p, host.as_ptr() as *const c_void, bytes, 0, 0) };
        assert_eq!(host_src, Err(mc_peer::ERR_PUSH_ONLY), "host source (staging) must be rejected");
        let wrong_rank = unsafe { c0.push(on0.p, on1.p, bytes, 1, 0) };
        assert_eq!(wrong_rank, Err(mc_peer::ERR_PUSH_ONLY), "rank 1 push from card 0 must be rejected");
        let overflow = unsafe { c0.push(on1.p, on0.p, bytes, 0, N_EV) };
        assert_eq!(overflow, Err(mc_peer::ERR_OVERFLOW), "coll_id >= n_ev must be an error");
        // the legal push still works afterwards
        unsafe { c0.push(on1.p, on0.p, bytes, 0, 0) }.expect("legal push");
        c0.drain(0, 0).expect("drain");
        mc_peer::events_reset(1).expect("events_reset");
        println!("MC-KD1 push_rejects_peer_source PASS");
    }
}

/// RT-1: comm list 0 preloaded with a 64 MB copy ahead of every push, so rank 0's own outgoing copy of P_0 lags;
/// the in-place reduce must still wait for it (E[0][k]), else rank 1 receives an already-reduced P_0.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD1 U1)"]
fn reduce_waits_own_copy() {
    require_two();
    let sh = SharedCtx::new(&[0, 1]).expect("shared ctx");
    sh.events_init(N_EV).expect("events_init");
    {
        let c0 = DeviceCtx::new(0, &sh).expect("ctx 0");
        let c1 = DeviceCtx::new(1, &sh).expect("ctx 1");
        let big = 64usize << 20;
        let big_src = Buf::new(&c0, big);
        let big_dst = Buf::new(&c1, big);
        big_src.up_u32(&vec![3u32; big / 4]);
        let preload_id = N_EV - 1;
        for &(bytes, iters) in &[(4usize << 20, 200usize), (16usize << 20, 50usize)] {
            let n = bytes / 4;
            let p = [Buf::new(&c0, bytes), Buf::new(&c1, bytes)];
            let rx = [[Buf::new(&c0, bytes), Buf::new(&c0, bytes)], [Buf::new(&c1, bytes), Buf::new(&c1, bytes)]];
            let rxp = [[rx[0][0].p, rx[0][1].p], [rx[1][0].p, rx[1][1].p]];
            for it in 0..iters {
                let a = data(n, 1000 + it as u64);
                let b = data(n, 5000 + it as u64);
                p[0].up(&a);
                p[1].up(&b);
                // the preload is a push into a scratch buffer on card 1 on the same in-order comm list (id N_EV-1)
                unsafe { c0.push(big_dst.p, big_src.p, big, 0, preload_id) }.expect("preload");
                allreduce_both([&c0, &c1], [p[0].f(), p[1].f()], rxp, n, 0, WaitMode::Host);
                c0.drain(0, 0).expect("drain 0");
                c1.drain(1, 0).expect("drain 1");
                mc_peer::events_reset(N_EV).expect("events_reset");
                let s: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
                let (r0, r1) = (p[0].down(), p[1].down());
                assert_eq!(r1, bits(&s), "bytes {bytes} iter {it}: rank 1 sum wrong (own-copy race?)");
                assert_eq!(r0, r1, "bytes {bytes} iter {it}: rank sums differ");
            }
            println!("MC-KD1 reduce_waits_own_copy bytes={bytes} iters={iters} PASS");
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD1 U1)"]
fn pool_is_host_visible() {
    require_two();
    let sh = SharedCtx::new(&[0, 1]).expect("shared ctx");
    sh.events_init(N_EV).expect("events_init");
    let f = sh.pool_flags().expect("pool flags");
    println!("MC-KD1 pool_is_host_visible flags=0x{f:x}");
    assert_ne!(f & mc_peer::POOL_FLAG_HOST_VISIBLE, 0, "event pool must be host visible (RT-14)");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD1 U1)"]
fn ptr_device_reports_owner() {
    require_two();
    let sh = SharedCtx::new(&[0, 1]).expect("shared ctx");
    let c0 = DeviceCtx::new(0, &sh).expect("ctx 0");
    let c1 = DeviceCtx::new(1, &sh).expect("ctx 1");
    {
        let b0 = Buf::new(&c0, 4096);
        let b1 = Buf::new(&c1, 4096);
        assert_eq!(mc_peer::ptr_device(b0.p), Ok(0));
        assert_eq!(mc_peer::ptr_device(b1.p), Ok(1));
        let host = [0u8; 16];
        assert!(mc_peer::ptr_device(host.as_ptr() as *const c_void).is_err(), "host memory has no owner device");
    }
    println!("MC-KD1 ptr_device_reports_owner PASS");
}

/// Condvar barrier with a bound, so a failing thread cannot hang its peer forever.
struct Rendezvous {
    m: Mutex<(usize, usize)>,
    cv: Condvar,
}
impl Rendezvous {
    fn new() -> Self {
        Rendezvous { m: Mutex::new((0, 0)), cv: Condvar::new() }
    }
    fn wait(&self) {
        let mut g = self.m.lock().unwrap();
        let generation = g.1;
        g.0 += 1;
        if g.0 == 2 {
            g.0 = 0;
            g.1 += 1;
            self.cv.notify_all();
            return;
        }
        let (g2, to) = self.cv.wait_timeout_while(g, Duration::from_secs(60), |s| s.1 == generation).unwrap();
        drop(g2);
        assert!(!to.timed_out(), "rendezvous timed out (peer thread failed)");
    }
}

/// Two threads (one per rank, rank r on l0 index `l0[r]`), 10k all-reduces (1250 calls x 8 chained in-place
/// collectives) with M2 waits; each call's result is exact on both ranks. The receive buffers are never written by
/// the host: every rx byte comes from a push, so a reduce that reads rx before the current push is visible to the
/// receiving card's kernel reads the previous collective's value and fails (the per-call host poison in
/// push_allreduce masked exactly that, kernel-debug-handoff.json 2026-12-13).
fn threaded_allreduce(l0: [i32; 2], label: &'static str) {
    const N: usize = 2048; // decode C_mix / C_moe size: 8 KB
    const CALLS: usize = 1250;
    const PER_CALL: i32 = 8;
    let sh = Arc::new(SharedCtx::new(&l0).expect("shared ctx"));
    sh.events_init(N_EV).expect("events_init");
    let ptrs = Arc::new(Mutex::new([0usize; 4])); // rx[r][slot] as usize, index r * 2 + slot
    let rv = Arc::new(Rendezvous::new());
    let mut hs = Vec::new();
    for rank in 0..2usize {
        let (sh, ptrs, rv) = (sh.clone(), ptrs.clone(), rv.clone());
        hs.push(std::thread::spawn(move || {
            let c = DeviceCtx::new(l0[rank], &sh).expect("ctx");
            c.bind().expect("bind");
            assert_eq!(mc_peer::ctx_bound(), c.as_ptr());
            let p = Buf::new(&c, N * 4);
            let rx = [Buf::new(&c, N * 4), Buf::new(&c, N * 4)];
            {
                let mut g = ptrs.lock().unwrap();
                g[rank * 2] = rx[0].p as usize;
                g[rank * 2 + 1] = rx[1].p as usize;
            }
            rv.wait();
            let peer_rx = {
                let g = ptrs.lock().unwrap();
                [g[(1 - rank) * 2] as *mut c_void, g[(1 - rank) * 2 + 1] as *mut c_void]
            };
            for call in 0..CALLS {
                // integer-valued partials: 8 chained doublings stay exact
                let a: Vec<f32> = (0..N).map(|i| ((i * 7 + call) % 251) as f32).collect();
                let b: Vec<f32> = (0..N).map(|i| ((i * 13 + 3 * call) % 241) as f32).collect();
                p.up(if rank == 0 { &a } else { &b });
                for k in 0..PER_CALL {
                    let s = (k & 1) as usize;
                    unsafe { c.push(peer_rx[s], p.p, N * 4, rank as i32, k) }
                        .unwrap_or_else(|e| panic!("rank {rank} call {call} push {k}: {e}"));
                    c.wait_coll(rank as i32, k, WaitMode::Host)
                        .unwrap_or_else(|e| panic!("rank {rank} call {call} wait {k}: {e}"));
                    let rxp = rx[s].p as *const f32;
                    let (x, y) = if rank == 0 { (p.f() as *const f32, rxp) } else { (rxp, p.f() as *const f32) };
                    unsafe { c.add_f32(p.f(), x, y, N) }.unwrap_or_else(|e| panic!("rank {rank} add: {e}"));
                }
                c.drain(rank as i32, PER_CALL - 1).unwrap_or_else(|e| panic!("rank {rank} drain: {e}"));
                rv.wait();
                if rank == 0 {
                    mc_peer::events_reset(PER_CALL).expect("events_reset");
                }
                let got = p.down();
                let want: Vec<u32> = a.iter().zip(&b).map(|(x, y)| ((x + y) * 128.0).to_bits()).collect();
                if got != want {
                    // localize: coefficients of (a+b) in P and in both RX slots (expected 128, 32, 64)
                    let coef = |v: &[u32], i: usize| f32::from_bits(v[i]) / (a[i] + b[i]);
                    let (r0, r1) = (rx[0].down(), rx[1].down());
                    let bad = got.iter().zip(&want).filter(|(g, w)| g != w).count();
                    panic!(
                        "{label} rank {rank} call {call}: all-reduce result wrong: bad={bad}/{N} coef P={} RX0={} RX1={} (want 128 32 64)",
                        coef(&got, 0), coef(&r0, 0), coef(&r1, 0)
                    );
                }
                rv.wait();
            }
            mc_peer::ctx_unbind().expect("unbind");
            assert!(mc_peer::ctx_bound().is_null());
            drop(rx);
            drop(p);
            drop(c);
        }));
    }
    for h in hs {
        h.join().expect("rank thread panicked");
    }
    println!("MC-KD1 {label} collectives={} PASS", CALLS * PER_CALL as usize);
}

/// RT-32 Loopback: shared context and pool from [0, 0], both ranks on card 0.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD1 U1)"]
fn loopback_allreduce_1card() {
    require_two();
    threaded_allreduce([0, 0], "loopback_allreduce_1card");
}

/// Two cards, one thread per rank, rx never host-written (M2 receive-visibility regression, mc_peer.cpp
/// laiath_mc_wait_coll mode 1 device barrier).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs 2 Level Zero GPUs with peer access (KD1 U1)"]
fn push_8k_m2_threaded() {
    require_two();
    threaded_allreduce([0, 1], "push_8k_m2_threaded");
}

/// Kernel R2R: `laiath_mc_add_f32` output is bit-identical across launches into a never-zeroed output.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs a Level Zero GPU (KD1 kernel R2R)"]
fn add_f32_r2r() {
    require_two();
    let n = 1 << 20;
    let sh = SharedCtx::new(&[0, 1]).expect("shared ctx");
    let c = DeviceCtx::new(1, &sh).expect("ctx 1");
    {
        let a = Buf::new(&c, n * 4);
        let b = Buf::new(&c, n * 4);
        let out = Buf::new(&c, n * 4);
        let ha = data(n, 77);
        let hb = data(n, 78);
        a.up(&ha);
        b.up(&hb);
        let want: Vec<u32> = ha.iter().zip(&hb).map(|(x, y)| (x + y).to_bits()).collect();
        r2r_util::assert_r2r_bitexact(8, || {
            unsafe { c.add_f32(out.f(), a.f(), b.f(), n) }.expect("add");
            let h = out.down();
            assert_eq!(h, want, "add_f32 != host sum");
            h.iter().flat_map(|w| w.to_le_bytes()).collect()
        });
    }
    println!("MC-KD1 add_f32_r2r PASS");
}
