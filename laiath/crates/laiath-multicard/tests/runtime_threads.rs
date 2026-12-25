// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Two-thread / two-card runtime tests (WP2b U2, U3; RT-28, RT-43, RT-53). Needs the 2xB70 box: every test is
//! `#[ignore]` and asserts two devices (no self-skip). Run serially (`--test-threads=1`, RT-29).
//!
//! Every spawn / wait here is bounded: scoped threads with fixed iteration counts, handshakes with timeouts,
//! and a runtime drain bound; nothing re-invokes itself.
#![cfg(feature = "sycl")]

use core::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use laiath_engine_base::model::utils::force_prefill_onednn_deterministic;
use laiath_kernels::gpu::GpuDevice;
use laiath_multicard_kernels::mc_peer::{self, DeviceCtx, SharedCtx};
use laiath_kernels::elementwise::laiath_esimd_add;
use laiath_kernels::onednn::laiath_onednn_matmul_bf16_bt_f32in;
use laiath_multicard::card::{CardBackend, RankOut};
use laiath_multicard::comm::{Collective, McSync, PeerLink, StepComm};
use laiath_multicard::control::{McBackend, McCmd, McConfig, McRuntime, StepOpts};

fn need_two_cards() {
    assert!(GpuDevice::device_count() >= 2, "2-card test needs >= 2 GPUs, found {}", GpuDevice::device_count());
}

const M: usize = 64;
const K: usize = 256;
const N: usize = 128;

fn gen_f32(seed: u32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let h = (i as u32).wrapping_mul(2654435761).wrapping_add(seed.wrapping_mul(977) + 1);
            let h = h ^ (h >> 15);
            ((h >> 4) & 0xFFFF) as f32 * 1.0e-4 - 3.0
        })
        .collect()
}

fn gen_bf16(seed: u32, len: usize) -> Vec<u16> {
    gen_f32(seed, len).iter().map(|f| (f.to_bits() >> 16) as u16).collect()
}

/// One GEMM (`[M,K] x [N,K]^T`, f32 activations, bf16 weights) plus one element-wise kernel on the calling
/// thread's bound card. Returns `(gemm_out, add_out)`.
fn gemm_and_kernel(gpu: &GpuDevice) -> (Vec<f32>, Vec<f32>) {
    let a = gen_f32(1, M * K);
    let w = gen_bf16(2, N * K);
    let da = gpu.alloc::<f32>(M * K).unwrap();
    let dw = gpu.alloc::<u16>(N * K).unwrap();
    let dc = gpu.alloc::<f32>(M * N).unwrap();
    let dd = gpu.alloc::<f32>(M * N).unwrap();
    da.copy_from_host(&a).unwrap();
    dw.copy_from_host(&w).unwrap();
    unsafe {
        assert_eq!(laiath_onednn_matmul_bf16_bt_f32in(da.as_ptr(), dw.as_ptr(), dc.as_mut_ptr(), M as i32, K as i32, N as i32), 0);
        assert_eq!(laiath_esimd_add(dc.as_ptr(), dc.as_ptr(), dd.as_mut_ptr(), (M * N) as i32), 0);
    }
    gpu.sync();
    let (mut c, mut d) = (vec![0f32; M * N], vec![0f32; M * N]);
    dc.copy_to_host(&mut c).unwrap();
    dd.copy_to_host(&mut d).unwrap();
    (c, d)
}

fn on_card<T>(shared: &SharedCtx, l0: i32, f: impl FnOnce(&GpuDevice) -> T) -> T {
    let ctx = DeviceCtx::new(l0, shared).expect("ctx create");
    ctx.bind().expect("bind");
    let gpu = GpuDevice::bound_view(l0);
    let out = f(&gpu);
    drop(gpu);
    mc_peer::ctx_unbind().expect("unbind");
    out
}

fn assert_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len());
    if let Some(i) = (0..a.len()).find(|&i| a[i].to_bits() != b[i].to_bits()) {
        panic!("{what}: first bit mismatch at {i}: {:#x} vs {:#x}", a[i].to_bits(), b[i].to_bits());
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn two_threads_two_cards_kernel_and_onednn() {
    need_two_cards();
    force_prefill_onednn_deterministic();
    let shared = SharedCtx::new(&[0, 1]).expect("shared ctx");
    shared.events_init(81).expect("events_init");
    // Single-thread reference on card 0.
    let (ref_c, ref_d) = on_card(&shared, 0, gemm_and_kernel);
    // Both cards at once, 20 rounds each (fixed count).
    let results: Vec<Vec<(Vec<f32>, Vec<f32>)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..2i32)
            .map(|r| {
                let shared = &shared;
                s.spawn(move || on_card(shared, r, |gpu| (0..20).map(|_| gemm_and_kernel(gpu)).collect::<Vec<_>>()))
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("card thread")).collect()
    });
    for (r, rounds) in results.iter().enumerate() {
        for (i, (c, d)) in rounds.iter().enumerate() {
            assert_bits(c, &ref_c, &format!("rank {r} round {i} gemm vs single-thread"));
            assert_bits(d, &ref_d, &format!("rank {r} round {i} kernel vs single-thread"));
        }
    }
    // RT-43: the replicated GEMM is bit-equal across the two cards.
    assert_bits(&results[0][0].0, &results[1][0].0, "replicated GEMM card0 vs card1");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn single_card_tls_null_unchanged() {
    need_two_cards();
    let shared = SharedCtx::new(&[0, 1]).expect("shared ctx");
    let owner = GpuDevice::init_device(0).expect("init_device(0)");
    let (bound_tx, bound_rx) = channel::<()>();
    let (done_tx, done_rx) = channel::<()>();
    std::thread::scope(|s| {
        // A second thread holds a bound context while this one stays a plain single-card thread.
        let shared = &shared;
        s.spawn(move || {
            let ctx = DeviceCtx::new(1, shared).expect("ctx create");
            ctx.bind().expect("bind");
            assert!(!mc_peer::ctx_bound().is_null());
            bound_tx.send(()).unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(60));
            mc_peer::ctx_unbind().unwrap();
        });
        bound_rx.recv_timeout(Duration::from_secs(60)).expect("other thread bound");
        assert!(mc_peer::ctx_bound().is_null(), "a thread that never bound sees a null context");
        // A single-card op on this thread uses the global queue.
        let a = gen_f32(3, 1024);
        let da = owner.alloc::<f32>(1024).unwrap();
        let dd = owner.alloc::<f32>(1024).unwrap();
        da.copy_from_host(&a).unwrap();
        unsafe { assert_eq!(laiath_esimd_add(da.as_ptr(), da.as_ptr(), dd.as_mut_ptr(), 1024), 0) };
        owner.sync();
        let mut got = vec![0f32; 1024];
        dd.copy_to_host(&mut got).unwrap();
        let want: Vec<f32> = a.iter().map(|x| x + x).collect();
        assert_bits(&got, &want, "single-card add");
        assert!(mc_peer::ctx_bound().is_null());
        done_tx.send(()).unwrap();
    });
}

// ---- U3: real-card error release ----------------------------------------------------------------------------

const AR_N: usize = 2048;
const N_COLL: u32 = 81;

/// Host-side exchange of the two ranks' receive-buffer addresses and a call barrier that an aborting rank breaks.
#[derive(Default)]
struct Xchg {
    addrs: Mutex<[[usize; 3]; 2]>,
    abort: AtomicBool,
    bar: Mutex<(u64, u32)>,
    cv: Condvar,
}

impl Xchg {
    fn barrier(&self) -> Result<()> {
        let mut g = self.bar.lock().unwrap();
        let gen_ = g.0;
        g.1 += 1;
        if g.1 == 2 {
            g.1 = 0;
            g.0 += 1;
            self.cv.notify_all();
            return Ok(());
        }
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            if g.0 != gen_ {
                return Ok(());
            }
            if self.abort.load(Ordering::SeqCst) {
                return Err(anyhow!("peer rank aborted the call"));
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(anyhow!("barrier timeout"));
            }
            g = self.cv.wait_timeout(g, left.min(Duration::from_millis(50))).unwrap().0;
        }
    }
}

struct RealBackend {
    rank: usize,
    l0: i32,
    shared: Arc<SharedCtx>,
    x: Arc<Xchg>,
    link: Option<PeerLink>,
    bufs: Vec<*mut c_void>,
    fail_at: Option<u32>,
}

// Raw USM pointers belong to the card owned by this backend's worker thread.
unsafe impl Send for RealBackend {}

impl RealBackend {
    fn new(rank: usize, l0: i32, shared: Arc<SharedCtx>, x: Arc<Xchg>) -> Self {
        Self { rank, l0, shared, x, link: None, bufs: Vec::new(), fail_at: None }
    }
}

fn e(rc: i32, what: &str) -> anyhow::Error {
    anyhow!("{what} rc={rc}")
}

impl CardBackend for RealBackend {
    type Cmd = McCmd;

    fn init(&mut self, rank: usize, _gpu: &GpuDevice) -> Result<()> {
        let ctx = DeviceCtx::new(self.l0, &self.shared).map_err(|rc| e(rc, "ctx create"))?;
        ctx.bind().map_err(|rc| e(rc, "bind"))?;
        let rx = [ctx.rx_alloc(AR_N * 4).map_err(|rc| e(rc, "rx"))?, ctx.rx_alloc(AR_N * 4).map_err(|rc| e(rc, "rx"))?];
        let g = ctx.rx_alloc(16).map_err(|rc| e(rc, "gather rx"))?;
        let buf = ctx.rx_alloc(AR_N * 4).map_err(|rc| e(rc, "buf"))?;
        let pristine = ctx.rx_alloc(AR_N * 4).map_err(|rc| e(rc, "pristine"))?;
        let host = gen_f32(10 + rank as u32, AR_N);
        unsafe { ctx.copy_d2d(pristine, host.as_ptr() as *const c_void, AR_N * 4).map_err(|rc| e(rc, "upload"))? };
        self.x.addrs.lock().unwrap()[rank] = [rx[0] as usize, rx[1] as usize, g as usize];
        let deadline = Instant::now() + Duration::from_secs(30);
        let p = loop {
            let p = self.x.addrs.lock().unwrap()[1 - rank];
            if p[0] != 0 {
                break p;
            }
            if Instant::now() > deadline {
                return Err(anyhow!("peer rx addresses never arrived"));
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        self.bufs = vec![buf, pristine, rx[0], rx[1], g];
        self.link = Some(PeerLink {
            rank,
            ctx,
            sync: McSync::M2,
            own_rx: rx,
            peer_rx: [p[0] as *mut c_void, p[1] as *mut c_void],
            own_gather_rx: g,
            peer_gather_rx: p[2] as *mut c_void,
        });
        Ok(())
    }

    fn exec(&mut self, rank: usize, _gpu: &GpuDevice, cmd: McCmd) -> Result<RankOut> {
        let McCmd::Decode { pos, .. } = cmd else { return Ok(RankOut::default()) };
        let link = self.link.as_ref().ok_or_else(|| anyhow!("backend not initialised"))?;
        let (buf, pristine) = (self.bufs[0], self.bufs[1]);
        unsafe { link.ctx.copy_d2d(buf, pristine as *const c_void, AR_N * 4).map_err(|rc| e(rc, "reset buf"))? };
        link.ctx.drain(rank as i32, -1).map_err(|rc| e(rc, "pre drain"))?;
        let mut sc = StepComm::new(40, 1, 2048);
        self.x.barrier()?;
        for k in 0..N_COLL {
            if self.fail_at == Some(k) {
                // Fails before pushing; the healthy rank is released by the runtime's host-signal.
                self.x.abort.store(true, Ordering::SeqCst);
                return Err(anyhow!("injected failure at collective {k} (rank {rank})"));
            }
            link.all_reduce2(&mut sc, buf as *mut f32, AR_N)?;
        }
        let last = sc.last_id().map(|x| x as i32).unwrap_or(-1);
        link.ctx.drain(rank as i32, last).map_err(|rc| e(rc, "drain"))?;
        self.x.barrier()?;
        if rank == 0 {
            mc_peer::events_reset(sc.ids() as i32).map_err(|rc| e(rc, "events_reset"))?;
        }
        self.x.barrier()?;
        let mut out = vec![0f32; 16];
        unsafe { link.ctx.copy_d2d(out.as_mut_ptr() as *mut c_void, buf as *const c_void, 64).map_err(|rc| e(rc, "download"))? };
        let h = out.iter().fold(0u32, |a, x| a.wrapping_mul(31).wrapping_add(x.to_bits()));
        Ok(RankOut { pos: pos + 1, tokens: vec![h] })
    }
}

impl McBackend for RealBackend {
    fn arm_coll_fault(&mut self, k: u32) {
        self.fail_at = Some(k);
    }
}

impl Drop for RealBackend {
    fn drop(&mut self) {
        if let Some(link) = self.link.take() {
            unsafe {
                for p in self.bufs.drain(..) {
                    link.ctx.free(p);
                }
            }
            let _ = mc_peer::ctx_unbind();
        }
    }
}

fn new_runtime() -> McRuntime<RealBackend> {
    let x = Arc::new(Xchg::default());
    let cfg = McConfig {
        devices: vec![0, 1],
        model: PathBuf::new(),
        cache_dir: PathBuf::new(),
        max_ctx: 1,
        total_blocks: 0,
        gdn_slots: 4,
        coord: None,
        loopback: false,
        check_replicated: false,
    };
    McRuntime::new(cfg, |_, _| Ok(PathBuf::new()), move |rank, l0, _file, shared| RealBackend::new(rank, l0, shared, x.clone()))
        .expect("McRuntime::new")
        .with_drain_bound(Duration::from_secs(60))
}

fn decode_token(rt: &mut McRuntime<RealBackend>) -> Result<u32> {
    let s = rt.decode(0, 1, 0, StepOpts::default())?;
    s.out.next_token.ok_or_else(|| anyhow!("no token"))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn worker_error_releases_peer_gpu() {
    need_two_cards();
    // Fresh reference (knob unset).
    unsafe { std::env::remove_var("LAIATH_MC_FAULT_INJECT") };
    let want = {
        let mut rt = new_runtime();
        decode_token(&mut rt).expect("fresh decode")
    };
    // rank 1 fails at collective 40: the call returns Err within the drain bound, rank 0 is released.
    unsafe { std::env::set_var("LAIATH_MC_FAULT_INJECT", "rank1:coll40") };
    {
        let mut rt = new_runtime();
        let t0 = Instant::now();
        let r = decode_token(&mut rt);
        assert!(r.is_err(), "coll40 fault must error the call");
        assert!(t0.elapsed() < Duration::from_secs(60), "returned within the drain bound");
        assert!(rt.is_failed());
        assert!(decode_token(&mut rt).is_err(), "a failed runtime refuses the next call");
    }
    // Re-created runtime (knob cleared) equals a fresh one.
    unsafe { std::env::remove_var("LAIATH_MC_FAULT_INJECT") };
    {
        let mut rt = new_runtime();
        assert_eq!(decode_token(&mut rt).expect("re-created decode"), want);
    }
    // RT-53: a latched view fault on rank 1 is an error of the call.
    unsafe { std::env::set_var("LAIATH_MC_FAULT_INJECT", "rank1:sync") };
    {
        let mut rt = new_runtime();
        assert!(decode_token(&mut rt).is_err(), "latched fault must error the call");
        assert!(rt.is_failed());
    }
    unsafe { std::env::remove_var("LAIATH_MC_FAULT_INJECT") };
}
