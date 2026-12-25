// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! 2-card GPU tests of `PeerLink` (WP1b; RT-1, RT-8, RT-18). Needs the 2xB70 box: every test is `#[ignore]`
//! and asserts two devices (no self-skip). No `CardDevice`: each rank owns a `DeviceCtx` on its worker thread.
//!
//! Every spawn/wait here is bounded: two worker threads (scoped), fixed call counts, and a barrier that panics
//! after `BAR_TIMEOUT` instead of waiting for a peer that died.
#![cfg(feature = "sycl")]

use core::ffi::c_void;
use laiath_kernels::gpu::GpuDevice;
use laiath_multicard_kernels::mc_peer::{self, DeviceCtx, SharedCtx};
use laiath_multicard::comm::{Collective, McSync, PeerLink, StepComm};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

const BAR_TIMEOUT: Duration = Duration::from_secs(120);
/// Events per rank: covers the 81 collectives of one decode call (`StepComm::new(40, 1, 2048)`).
const N_EV: u32 = 81;

/// Two-party barrier with a timeout (a std `Barrier` would hang if the peer thread panicked).
struct Bar {
    m: Mutex<(u64, u32)>,
    cv: Condvar,
}

impl Bar {
    fn new() -> Self {
        Self { m: Mutex::new((0, 0)), cv: Condvar::new() }
    }
    fn wait(&self) {
        let mut g = self.m.lock().unwrap();
        let gen_ = g.0;
        g.1 += 1;
        if g.1 == 2 {
            g.1 = 0;
            g.0 += 1;
            self.cv.notify_all();
            return;
        }
        while g.0 == gen_ {
            let (ng, to) = self.cv.wait_timeout(g, BAR_TIMEOUT).unwrap();
            g = ng;
            assert!(!(to.timed_out() && g.0 == gen_), "barrier timeout: peer rank did not arrive");
        }
    }
}

struct Rank<'a> {
    link: PeerLink,
    bar: &'a Bar,
}

fn need_two_cards() {
    assert!(GpuDevice::device_count() >= 2, "2-card test needs >= 2 GPUs, found {}", GpuDevice::device_count());
}

/// Runs `f` on one worker thread per rank. Receive buffers are `rx_bytes` (x2 slots) and `gather_bytes`.
fn run_pair<F>(rx_bytes: usize, gather_bytes: usize, f: F)
where
    F: Fn(&mut Rank) + Sync,
{
    need_two_cards();
    let shared = SharedCtx::new(&[0, 1]).expect("shared ctx");
    shared.events_init(N_EV as i32).expect("events_init");
    let bar = Bar::new();
    let addrs: Mutex<[[usize; 3]; 2]> = Mutex::new([[0; 3]; 2]);
    std::thread::scope(|s| {
        for r in 0..2usize {
            let (shared, bar, addrs, f) = (&shared, &bar, &addrs, &f);
            s.spawn(move || {
                let ctx = DeviceCtx::new(r as i32, shared).expect("ctx create");
                let rx = [ctx.rx_alloc(rx_bytes).unwrap(), ctx.rx_alloc(rx_bytes).unwrap()];
                let g = ctx.rx_alloc(gather_bytes).unwrap();
                addrs.lock().unwrap()[r] = [rx[0] as usize, rx[1] as usize, g as usize];
                bar.wait();
                let p = addrs.lock().unwrap()[1 - r];
                let link = PeerLink {
                    rank: r,
                    ctx,
                    sync: McSync::M2,
                    own_rx: rx,
                    peer_rx: [p[0] as *mut c_void, p[1] as *mut c_void],
                    own_gather_rx: g,
                    peer_gather_rx: p[2] as *mut c_void,
                };
                let mut rk = Rank { link, bar };
                f(&mut rk);
                bar.wait();
                unsafe {
                    rk.link.ctx.free(rx[0]);
                    rk.link.ctx.free(rx[1]);
                    rk.link.ctx.free(g);
                }
            });
        }
    });
}

/// Deterministic per-(rank, pattern) data with mixed magnitudes so f32 rounding matters.
fn gen_data(rank: usize, pat: usize, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let h = (i as u32).wrapping_mul(2654435761).wrapping_add((pat as u32) * 977 + (rank as u32) * 131 + 1);
            let h = h ^ (h >> 15);
            ((h >> 4) & 0xFFFFF) as f32 * 1.0e-3 * (1u32 << ((h >> 24) & 7)) as f32
        })
        .collect()
}

fn expect_sum(pat: usize, len: usize) -> Vec<f32> {
    gen_data(0, pat, len).iter().zip(gen_data(1, pat, len).iter()).map(|(a, b)| a + b).collect()
}

fn upload(ctx: &DeviceCtx, dev: *mut c_void, host: &[f32]) {
    unsafe { ctx.copy_d2d(dev, host.as_ptr() as *const c_void, host.len() * 4).unwrap() }
}

fn download(ctx: &DeviceCtx, dev: *const c_void, n: usize) -> Vec<f32> {
    let mut v = vec![0f32; n];
    unsafe { ctx.copy_d2d(v.as_mut_ptr() as *mut c_void, dev, n * 4).unwrap() }
    v
}

fn assert_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len());
    if let Some(i) = (0..got.len()).find(|&i| got[i].to_bits() != want[i].to_bits()) {
        panic!("{what}: first mismatch at {i}: got {:#x} ({}) want {:#x} ({})", got[i].to_bits(), got[i], want[i].to_bits(), want[i]);
    }
}

/// Call end: drain this rank's pushes, then rank 0 resets E[*][k] once both ranks drained (plan 2.3f).
fn end_call(rk: &Rank, sc: &StepComm) {
    let last = sc.last_id().map(|x| x as i32).unwrap_or(-1);
    rk.link.ctx.drain(rk.link.rank as i32, last).unwrap();
    rk.bar.wait();
    if rk.link.rank == 0 {
        mc_peer::events_reset(sc.ids() as i32).unwrap();
    }
    rk.bar.wait();
}

/// `calls` in-place all-reduces of `n` f32 (4 rotating patterns). `check_every`: verify against the host sum
/// every that many calls and on the last call. `contend`: rank 0 queues a local copy of that many bytes on its
/// copy path before each push.
fn allreduce_run(n: usize, calls: usize, check_every: usize, contend: Option<usize>) {
    let exp: Vec<Vec<f32>> = (0..4).map(|p| expect_sum(p, n)).collect();
    run_pair(n * 4, 16, |rk| {
        let r = rk.link.rank;
        let ctx = &rk.link.ctx;
        let buf = ctx.rx_alloc(n * 4).unwrap();
        let pristine: Vec<*mut c_void> = (0..4).map(|_| ctx.rx_alloc(n * 4).unwrap()).collect();
        for (p, d) in pristine.iter().enumerate() {
            upload(ctx, *d, &gen_data(r, p, n));
        }
        let scratch = match (contend, r) {
            (Some(b), 0) => Some((ctx.rx_alloc(b).unwrap(), ctx.rx_alloc(b).unwrap(), b)),
            _ => None,
        };
        rk.bar.wait();
        for call in 0..calls {
            let p = call % 4;
            unsafe { ctx.copy_d2d(buf, pristine[p], n * 4).unwrap() };
            ctx.drain(r as i32, -1).unwrap();
            let mut sc = StepComm::new(40, 1, 2048);
            rk.bar.wait();
            if let Some((dst, src, b)) = scratch {
                unsafe { ctx.copy_d2d(dst, src as *const c_void, b).unwrap() };
            }
            rk.link.all_reduce2(&mut sc, buf as *mut f32, n).unwrap();
            end_call(rk, &sc);
            if call % check_every == 0 || call + 1 == calls {
                let got = download(ctx, buf, n);
                assert_bits(&got, &exp[p], &format!("rank {r} call {call}"));
            }
        }
        unsafe {
            ctx.free(buf);
            for d in &pristine {
                ctx.free(*d);
            }
            if let Some((a, b, _)) = scratch {
                ctx.free(a);
                ctx.free(b);
            }
        }
    });
}

#[test]
#[ignore]
fn allreduce_2card_8k() {
    // 2048 f32 = 8 KB, the decode m=1 shape; every call verified on both ranks (so rank0 == rank1 bitwise).
    allreduce_run(2048, 10_000, 1, None);
}

#[test]
#[ignore]
fn allreduce_2card_4m() {
    // 1,048,576 f32 = 4 MB (m=512 server chunk).
    allreduce_run(1 << 20, 10_000, 100, None);
}

#[test]
#[ignore]
fn allreduce_2card_contended() {
    // RT-1: rank 0's copy path holds a 64 MB local copy before each push.
    for n in [1usize << 20, 4usize << 20] {
        allreduce_run(n, 10_000, 100, Some(64 << 20));
    }
}

#[test]
#[ignore]
fn allreduce_2card_m2() {
    // RT-8: decode-shaped call = 81 collectives of 2048 f32 under M2; events reset between calls;
    // rank 1 delayed 0-200 us per call.
    const K: usize = 81;
    const N: usize = 2048;
    const CALLS: usize = 10_000;
    let exp: Vec<Vec<f32>> = (0..4).map(|p| expect_sum(p, K * N)).collect();
    run_pair(N * 4, 16, |rk| {
        let r = rk.link.rank;
        let ctx = &rk.link.ctx;
        let buf = ctx.rx_alloc(K * N * 4).unwrap();
        let pristine: Vec<*mut c_void> = (0..4).map(|_| ctx.rx_alloc(K * N * 4).unwrap()).collect();
        for (p, d) in pristine.iter().enumerate() {
            upload(ctx, *d, &gen_data(r, p, K * N));
        }
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        rk.bar.wait();
        for call in 0..CALLS {
            let p = call % 4;
            unsafe { ctx.copy_d2d(buf, pristine[p], K * N * 4).unwrap() };
            ctx.drain(r as i32, -1).unwrap();
            let mut sc = StepComm::new(40, 1, 2048);
            rk.bar.wait();
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            if r == 1 {
                std::thread::sleep(Duration::from_micros(seed % 201));
            }
            for k in 0..K {
                rk.link.all_reduce2(&mut sc, unsafe { (buf as *mut f32).add(k * N) }, N).unwrap();
            }
            assert_eq!(sc.ids(), K as u32);
            end_call(rk, &sc);
            let got = download(ctx, buf, K * N);
            assert_bits(&got, &exp[p], &format!("rank {r} call {call}"));
        }
        unsafe {
            ctx.free(buf);
            for d in &pristine {
                ctx.free(*d);
            }
        }
    });
}

#[test]
#[ignore]
fn gather_2card() {
    // RT-18: 10k steps of gather_rows of 124160 f32; rank 0 reads its destination right after its wait.
    const N: usize = 124_160;
    const STEPS: usize = 10_000;
    let exp: Vec<Vec<f32>> = (0..4).map(|p| gen_data(1, p, N)).collect();
    run_pair(16, N * 4, |rk| {
        let r = rk.link.rank;
        let ctx = &rk.link.ctx;
        let src = ctx.rx_alloc(N * 4).unwrap();
        let dst = ctx.rx_alloc(N * 4).unwrap();
        let pristine: Vec<*mut c_void> = (0..4).map(|_| ctx.rx_alloc(N * 4).unwrap()).collect();
        if r == 1 {
            for (p, d) in pristine.iter().enumerate() {
                upload(ctx, *d, &gen_data(1, p, N));
            }
        }
        rk.bar.wait();
        for step in 0..STEPS {
            let p = step % 4;
            if r == 1 {
                unsafe { ctx.copy_d2d(src, pristine[p], N * 4).unwrap() };
            }
            ctx.drain(r as i32, -1).unwrap();
            let mut sc = StepComm::new(40, 1, 2048);
            rk.bar.wait();
            rk.link.gather_rows(&mut sc, src as *const f32, dst as *mut f32, N * 4).unwrap();
            if r == 0 {
                let got = download(ctx, dst, N);
                assert_bits(&got, &exp[p], &format!("gather step {step}"));
            }
            end_call(rk, &sc);
        }
        unsafe {
            ctx.free(src);
            ctx.free(dst);
            for d in &pristine {
                ctx.free(*d);
            }
        }
    });
}
