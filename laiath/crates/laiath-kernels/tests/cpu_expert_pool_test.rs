// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Host-CPU expert worker pool + §C1 window protocol (10-20 WP-C2): window result vs the single-thread
//! reference and an independent ascending-j weighted sum, park/wake, affinity readback, stuck-worker hold,
//! 1-vs-4-worker and M=3-vs-3xM=1 bit-exactness, and (GPU box, V10) the pinned-USM streaming-read row.
//!
//! Run:
//!   cargo test --offline -p laiath-kernels --features sycl \
//!     --test cpu_expert_pool_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::cpu_expert::*;
use std::mem::size_of;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

const HID: usize = 2048;
const FF: usize = 512;
const QK: usize = 256;
const CAP_SLOTS: usize = 64;
const SEQ_CAP: usize = 8;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 24) as u8
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
}

fn f16_plane(rng: &mut Rng, nb: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(2 * nb);
    for _ in 0..nb {
        let x = (rng.unit().abs() + 0.25) * 0.004;
        v.extend_from_slice(&half::f16::from_f32(x).to_bits().to_le_bytes());
    }
    v
}
fn rand_plane(rng: &mut Rng, len: usize) -> Vec<u8> {
    (0..len).map(|_| rng.byte()).collect()
}

struct Expert {
    _bufs: Vec<Vec<u8>>,
    planes: [u64; CPUEXP_NPLANES],
}

fn make_expert(rng: &mut Rng, down_dtype: u32) -> Expert {
    let mut bufs: Vec<Vec<u8>> = Vec::new();
    let mut planes = [0u64; CPUEXP_NPLANES];
    let mut put = |bufs: &mut Vec<Vec<u8>>, slot: usize, b: Vec<u8>| {
        planes[slot] = b.as_ptr() as u64;
        bufs.push(b);
    };
    let nb_gu = FF * (HID / QK);
    for base in [0usize, 4] {
        put(&mut bufs, base, f16_plane(rng, nb_gu));
        put(&mut bufs, base + 1, f16_plane(rng, nb_gu));
        put(&mut bufs, base + 2, rand_plane(rng, 12 * nb_gu));
        put(&mut bufs, base + 3, rand_plane(rng, 128 * nb_gu));
    }
    let nb_d = HID * (FF / QK);
    if down_dtype == DT_Q5K {
        put(&mut bufs, 8, f16_plane(rng, nb_d));
        put(&mut bufs, 9, f16_plane(rng, nb_d));
        put(&mut bufs, 10, rand_plane(rng, 12 * nb_d));
        put(&mut bufs, 11, rand_plane(rng, 32 * nb_d));
        put(&mut bufs, 12, rand_plane(rng, 128 * nb_d));
    } else {
        put(&mut bufs, 8, rand_plane(rng, 128 * nb_d));
        put(&mut bufs, 9, rand_plane(rng, 64 * nb_d));
        let sc: Vec<u8> = (0..16 * nb_d).map(|_| (((rng.next() >> 30) % 41) as i32 - 20) as i8 as u8).collect();
        put(&mut bufs, 10, sc);
        put(&mut bufs, 11, f16_plane(rng, nb_d));
    }
    Expert { _bufs: bufs, planes }
}

fn make_x(rng: &mut Rng) -> Vec<f32> {
    (0..HID).map(|_| rng.unit() * 2.0).collect()
}

/// Two parity desc buffers + two result buffers (what the engine allocates in pinned host USM).
struct Bufs {
    desc: [Vec<u64>; 2],
    res: [Vec<u64>; 2],
}
impl Bufs {
    fn new() -> Self {
        let dbytes = size_of::<CpuExpDescHdr>() + CAP_SLOTS * size_of::<CpuExpSlot>() + SEQ_CAP * HID * 4;
        let rbytes = size_of::<CpuExpResult>() + SEQ_CAP * HID * 4;
        let mk = |b: usize| vec![0u64; b.div_ceil(8)];
        Bufs { desc: [mk(dbytes), mk(dbytes)], res: [mk(rbytes), mk(rbytes)] }
    }
    fn dptr(&mut self, p: usize) -> *mut CpuExpDescHdr {
        self.desc[p].as_mut_ptr() as *mut CpuExpDescHdr
    }
    fn rptr(&mut self, p: usize) -> *mut CpuExpResult {
        self.res[p].as_mut_ptr() as *mut CpuExpResult
    }
    fn y(&mut self, p: usize, n: usize) -> Vec<f32> {
        unsafe { std::slice::from_raw_parts(self.rptr(p).add(1) as *const f32, n).to_vec() }
    }
    fn done_seq(&mut self, p: usize) -> u32 {
        unsafe { AtomicU32::from_ptr(&mut (*self.rptr(p)).done_seq).load(Ordering::Acquire) }
    }
    fn n_rows(&mut self, p: usize) -> u32 {
        unsafe { (*self.rptr(p)).n_rows }
    }
    fn arm(&mut self, seq: u32) {
        let d = [self.dptr(0), self.dptr(1)];
        let r = [self.rptr(0), self.rptr(1)];
        unsafe { pool_arm(d, r, seq).expect("arm") };
    }
    /// Producer side of one window (what the export kernel does): body first, `seq` LAST with release.
    /// `sel[t]` = (expert index, weight) per j; `order_rev` writes the slots in descending (t, j) order.
    fn publish(&mut self, seq: u32, experts: &[Expert], dt: u32, numerics: u32, sel: &[Vec<(usize, f32)>], xs: &[Vec<f32>], order_rev: bool) {
        let p = (seq & 1) as usize;
        let d = self.dptr(p);
        let mut slots: Vec<CpuExpSlot> = Vec::new();
        for (t, s) in sel.iter().enumerate() {
            for (j, &(e, wt)) in s.iter().enumerate() {
                slots.push(CpuExpSlot { tok: t as u32, j: j as u32, expert: e as u32, weight: wt, planes: experts[e].planes });
            }
        }
        if order_rev {
            slots.reverse();
        }
        assert!(slots.len() <= CAP_SLOTS && sel.len() <= SEQ_CAP);
        unsafe {
            (*d).seq = 0;
            (*d).n_slots = slots.len() as u32;
            (*d).seq_len = sel.len() as u32;
            (*d).hidden = HID as u32;
            (*d).ff = FF as u32;
            (*d).down_dtype = dt;
            (*d).numerics = numerics;
            (*d).cap_slots = CAP_SLOTS as u32;
            let sp = d.add(1) as *mut CpuExpSlot;
            for (i, s) in slots.iter().enumerate() {
                *sp.add(i) = *s;
            }
            let xp = sp.add(CAP_SLOTS) as *mut f32;
            for (t, x) in xs.iter().enumerate().take(sel.len()) {
                std::ptr::copy_nonoverlapping(x.as_ptr(), xp.add(t * HID), HID);
            }
            AtomicU32::from_ptr(&mut (*d).seq).store(seq, Ordering::Release);
        }
    }
    fn wait_done(&mut self, seq: u32, timeout: Duration) -> bool {
        let p = (seq & 1) as usize;
        let t0 = Instant::now();
        while self.done_seq(p) != seq {
            if t0.elapsed() > timeout {
                return false;
            }
            std::hint::spin_loop();
        }
        true
    }
    /// Single-thread reference for the window currently published in parity `p`.
    fn reference(&mut self, p: usize, n: usize) -> Vec<f32> {
        let mut y = vec![0f32; n];
        unsafe { cpu_expert_eval(self.dptr(p) as *const CpuExpDescHdr, &mut y).expect("eval") };
        y
    }
}

/// Stops the pool (and clears the hold flag) on every exit path.
struct PoolGuard;
impl Drop for PoolGuard {
    fn drop(&mut self) {
        pool_hold(false);
        pool_stop();
    }
}

fn test_cpus(n: usize) -> Vec<i32> {
    let avail = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1);
    if avail <= 1 {
        return vec![0; n.min(1).max(1)];
    }
    // never CPU 0; the last n logical CPUs (plan §3.3 default shape)
    let n = n.min(avail - 1);
    ((avail - n)..avail).map(|c| c as i32).collect()
}

fn skip() -> bool {
    if !isa_ok() {
        println!("[LAIATH] CPU_EXPERT_SKIP reason=no_avx2_fma_f16c_avxvnni");
        return true;
    }
    false
}

fn bits_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn fixture(dt: u32, seed: u64) -> (Vec<Expert>, Vec<Vec<f32>>, Vec<Vec<(usize, f32)>>) {
    let mut rng = Rng(seed ^ (dt as u64) << 4);
    let experts: Vec<Expert> = (0..4).map(|_| make_expert(&mut rng, dt)).collect();
    let xs: Vec<Vec<f32>> = (0..3).map(|_| make_x(&mut rng)).collect();
    // expert 1 shared by all tokens (M=3 group), 0 by two, 2/3 by one each
    let sel = vec![vec![(1, 0.4), (0, 0.35), (2, 0.25)], vec![(1, 0.5), (0, 0.5)], vec![(3, 0.2), (1, 0.8)]];
    (experts, xs, sel)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cpu_pool_window_weights() {
    if skip() {
        return;
    }
    let _g = PoolGuard;
    pool_start(&test_cpus(4), NUM_INT8).expect("pool_start");
    let mut seq = 0u32;
    let mut bufs = Bufs::new();
    for (dt, numerics) in [(DT_Q5K, NUM_INT8), (DT_Q6K, NUM_F32)] {
        let (experts, xs, sel) = fixture(dt, 0x5eed_0001);
        seq += 1;
        // slots written in descending (t, j) order: the pool must still sum ascending j
        bufs.publish(seq, &experts, dt, numerics, &sel, &xs, true);
        bufs.arm(seq);
        assert!(bufs.wait_done(seq, Duration::from_secs(10)), "window {seq} timed out");
        let p = (seq & 1) as usize;
        let y = bufs.y(p, 3 * HID);
        assert_eq!(bufs.n_rows(p), 3);
        assert!(bits_eq(&y, &bufs.reference(p, 3 * HID)), "pool != eval (dt={dt} numerics={numerics})");

        // independent: y[t] = sum over j ascending of w_j * z_j, z_j = the expert's unweighted output (weight 1).
        let mut want = vec![0f32; 3 * HID];
        for (t, s) in sel.iter().enumerate() {
            for &(e, wt) in s.iter() {
                let mut one = Bufs::new();
                one.publish(1, &experts, dt, numerics, &[vec![(e, 1.0)]], &[xs[t].clone()], false);
                let z = one.reference(1, HID);
                for r in 0..HID {
                    // §C4 combine step: fma(w, z, acc), ascending j
                    let acc = &mut want[t * HID + r];
                    *acc = wt.mul_add(z[r], *acc);
                }
            }
        }
        assert!(bits_eq(&y, &want), "weighted sum != ascending-j reference (dt={dt} numerics={numerics})");
    }
    // zero-slot window: done_seq only (y untouched, n_rows = 0)
    seq += 1;
    let p = (seq & 1) as usize;
    unsafe { std::ptr::write_bytes((bufs.rptr(p) as *mut u8).add(8), 0x77, 64) };
    let (experts, xs, _) = fixture(DT_Q5K, 1);
    bufs.publish(seq, &experts, DT_Q5K, NUM_INT8, &[vec![]], &xs[..1], false);
    bufs.arm(seq);
    assert!(bufs.wait_done(seq, Duration::from_secs(10)), "zero-slot window timed out");
    assert_eq!(bufs.n_rows(p), 0);
    let raw = unsafe { std::slice::from_raw_parts((bufs.rptr(p) as *const u8).add(8), 64) };
    assert!(raw.iter().all(|&b| b == 0x77), "zero-slot window wrote y");
    let st = pool_stats().unwrap();
    assert_eq!(st.windows, 3);
    assert_eq!(st.invalid, 0);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cpu_pool_park_wake() {
    if skip() {
        return;
    }
    let _g = PoolGuard;
    pool_start(&test_cpus(4), NUM_INT8).expect("pool_start");
    let workers = pool_stats().unwrap().workers as u64;
    // idle: every worker parks after ~5 ms
    let t0 = Instant::now();
    while pool_stats().unwrap().parks < workers && t0.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(2));
    }
    let st0 = pool_stats().unwrap();
    assert!(st0.parks >= workers, "workers did not park: parks={} workers={}", st0.parks, workers);
    let (experts, xs, sel) = fixture(DT_Q5K, 0x5eed_0002);
    let mut bufs = Bufs::new();
    bufs.publish(1, &experts, DT_Q5K, NUM_INT8, &sel, &xs, false);
    bufs.arm(1);
    assert!(bufs.wait_done(1, Duration::from_secs(10)), "window after park timed out");
    let st1 = pool_stats().unwrap();
    assert!(st1.wakes >= workers, "arm did not wake every worker: wakes={}", st1.wakes);
    assert!(bits_eq(&bufs.y(1, 3 * HID), &bufs.reference(1, 3 * HID)));
    // next window right away needs no new wake
    bufs.publish(2, &experts, DT_Q5K, NUM_INT8, &sel, &xs, false);
    bufs.arm(2);
    assert!(bufs.wait_done(2, Duration::from_secs(10)));
    assert_eq!(pool_stats().unwrap().windows, 2);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cpu_pool_affinity() {
    if skip() {
        return;
    }
    let _g = PoolGuard;
    let cpus = test_cpus(4);
    pool_start(&cpus, NUM_INT8).expect("pool_start");
    let bound = pool_bound();
    // no println here: V02 matches `test <name> ... ok` on one line (--nocapture would split it)
    assert_eq!(bound, cpus, "worker affinity readback != requested list");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cpu_pool_stuck_worker_timeout() {
    if skip() {
        return;
    }
    let _g = PoolGuard;
    pool_start(&test_cpus(4), NUM_INT8).expect("pool_start");
    let (experts, xs, sel) = fixture(DT_Q5K, 0x5eed_0003);
    let mut bufs = Bufs::new();
    pool_hold(true);
    bufs.publish(1, &experts, DT_Q5K, NUM_INT8, &sel, &xs, false);
    bufs.arm(1);
    // the join (engine side) would time out here: the window must stay pending and the pool busy, no hang
    assert!(!bufs.wait_done(1, Duration::from_millis(300)), "window completed while held");
    assert!(!pool_idle(), "pool reports idle while a window is pending");
    // release: leader stores done_seq and the pool reports idle (engine abandon rule, plan §3.5)
    pool_hold(false);
    assert!(bufs.wait_done(1, Duration::from_secs(10)), "window did not complete after release");
    let t0 = Instant::now();
    while !pool_idle() && t0.elapsed() < Duration::from_secs(2) {
        std::hint::spin_loop();
    }
    assert!(pool_idle(), "pool not idle after release");
    assert!(bits_eq(&bufs.y(1, 3 * HID), &bufs.reference(1, 3 * HID)));
}

/// R28: a worker held at the start of window 1 reports a non-idle phase on that window's seq, its in-phase time grows,
/// and an unstarted pool reports no workers. No println: V02 matches `test <name> ... ok` on one line.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cpu_pool_phases_report_held_window() {
    if skip() {
        return;
    }
    assert!(pool_phases().is_empty(), "unstarted pool must report 0 workers");
    let _g = PoolGuard;
    let cpus = test_cpus(4);
    pool_start(&cpus, NUM_INT8).expect("pool_start");
    let idle = pool_phases();
    assert_eq!(idle.len(), cpus.len());
    assert!(idle.iter().all(|w| w.kind() == Some(CpuExpPhase::Idle) || w.kind() == Some(CpuExpPhase::Parked)));
    let (experts, xs, sel) = fixture(DT_Q5K, 0x5eed_0013);
    let mut bufs = Bufs::new();
    pool_hold(true);
    bufs.publish(1, &experts, DT_Q5K, NUM_INT8, &sel, &xs, false);
    bufs.arm(1);
    // every worker reaches the hold loop of window 1 (bounded poll, 5 s)
    let t0 = Instant::now();
    let held = loop {
        let v = pool_phases();
        if v.len() == cpus.len() && v.iter().all(|w| w.kind() == Some(CpuExpPhase::Hold)) {
            break v;
        }
        assert!(t0.elapsed() < Duration::from_secs(5), "workers never reported hold: {v:?}");
        std::thread::sleep(Duration::from_millis(5));
    };
    assert!(held.iter().all(|w| w.seq == 1 && w.name() == "hold"));
    std::thread::sleep(Duration::from_millis(60));
    let later = pool_phases();
    for (a, b) in held.iter().zip(&later) {
        assert_eq!(b.kind(), Some(CpuExpPhase::Hold));
        assert_eq!(a.t_enter_ns, b.t_enter_ns, "phase entry time moved while held");
        assert!(b.in_phase_ns >= a.in_phase_ns + 40_000_000, "in-phase time did not grow: {} -> {}", a.in_phase_ns, b.in_phase_ns);
    }
    // release: the window completes and every worker leaves the window phases
    pool_hold(false);
    assert!(bufs.wait_done(1, Duration::from_secs(10)), "window did not complete after release");
    let t1 = Instant::now();
    loop {
        let v = pool_phases();
        if v.iter().all(|w| matches!(w.kind(), Some(CpuExpPhase::Idle) | Some(CpuExpPhase::Parked)) && w.seq == 1) {
            break;
        }
        assert!(t1.elapsed() < Duration::from_secs(5), "workers not idle on seq 1 after release: {v:?}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn run_three_windows(workers: usize, experts: &[Expert], xs: &[Vec<f32>], sel: &[Vec<(usize, f32)>], dt: u32, numerics: u32) -> (Vec<f32>, Vec<f32>) {
    let _g = PoolGuard;
    pool_start(&test_cpus(workers), numerics).expect("pool_start");
    let mut bufs = Bufs::new();
    // M=3 window, then three M=1 windows (seq 2..4)
    bufs.publish(1, experts, dt, numerics, sel, xs, false);
    bufs.arm(1);
    assert!(bufs.wait_done(1, Duration::from_secs(10)));
    let y3 = bufs.y(1, 3 * HID);
    let mut y1 = Vec::new();
    for t in 0..3 {
        let seq = 2 + t as u32;
        bufs.publish(seq, experts, dt, numerics, &[sel[t].clone()], &[xs[t].clone()], false);
        bufs.arm(seq);
        assert!(bufs.wait_done(seq, Duration::from_secs(10)));
        y1.extend(bufs.y((seq & 1) as usize, HID));
    }
    (y3, y1)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cpu_pool_invariance() {
    if skip() {
        return;
    }
    let mut all_m = true;
    let mut all_w = true;
    for numerics in [NUM_INT8, NUM_F32] {
        for dt in [DT_Q5K, DT_Q6K] {
            let (experts, xs, sel) = fixture(dt, 0x5eed_0004 ^ numerics as u64);
            let (a3, a1) = run_three_windows(1, &experts, &xs, &sel, dt, numerics);
            let (b3, b1) = run_three_windows(4, &experts, &xs, &sel, dt, numerics);
            let m = bits_eq(&a3, &a1) && bits_eq(&b3, &b1);
            let w = bits_eq(&a3, &b3) && bits_eq(&a1, &b1);
            all_m &= m;
            all_w &= w;
            assert!(m, "M=3 != 3 x M=1 (numerics={numerics} dt={dt})");
            assert!(w, "1 worker != 4 workers (numerics={numerics} dt={dt})");
        }
    }
    println!(
        "[LAIATH] CPU_EXPERT_INVARIANCE modes=int8,f32 m3_vs_m1={} workers1_vs_4={} ok={}",
        if all_m { "bitexact" } else { "DIFF" },
        if all_w { "bitexact" } else { "DIFF" },
        (all_m && all_w) as i32
    );
}

/// Linux: restrict the calling thread to `cpus`; returns the previous mask (None: not changed).
#[cfg(target_os = "linux")]
fn pin_this_thread(cpus: &[i32]) -> Option<[u64; 16]> {
    unsafe extern "C" {
        fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32;
        fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    }
    let mut old = [0u64; 16];
    let mut new = [0u64; 16];
    for &c in cpus {
        if (0..1024).contains(&c) {
            new[c as usize / 64] |= 1u64 << (c as usize % 64);
        }
    }
    unsafe {
        if sched_getaffinity(0, std::mem::size_of_val(&old), old.as_mut_ptr()) != 0 {
            return None;
        }
        if sched_setaffinity(0, std::mem::size_of_val(&new), new.as_ptr()) != 0 {
            return None;
        }
    }
    Some(old)
}

#[cfg(target_os = "linux")]
fn restore_this_thread(saved: Option<[u64; 16]>) {
    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    }
    if let Some(old) = saved {
        unsafe { sched_setaffinity(0, std::mem::size_of_val(&old), old.as_ptr()) };
    }
}

/// Linux, multi-node box: the last `n` CPUs (never CPU 0) of the NUMA node every DRM GPU reports; None when there is
/// no single such node (one-node box reports -1, GPUs on different nodes, no sysfs), so the caller keeps `test_cpus`.
#[cfg(target_os = "linux")]
fn gpu_node_cpus(n: usize) -> Option<Vec<i32>> {
    let mut node: Option<i64> = None;
    for e in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let Ok(s) = std::fs::read_to_string(e.path().join("device/numa_node")) else { continue };
        let v: i64 = s.trim().parse().ok()?;
        if v < 0 || node.is_some_and(|x| x != v) {
            return None;
        }
        node = Some(v);
    }
    let list = std::fs::read_to_string(format!("/sys/devices/system/node/node{}/cpulist", node?)).ok()?;
    let mut cpus = Vec::new();
    for part in list.trim().split(',').filter(|p| !p.is_empty()) {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        let (a, b): (i32, i32) = (a.parse().ok()?, b.parse().ok()?);
        cpus.extend((a..=b).filter(|&c| c != 0));
    }
    let k = cpus.len().saturating_sub(n);
    let out = cpus.split_off(k);
    (!out.is_empty()).then_some(out)
}

#[cfg(not(target_os = "linux"))]
fn gpu_node_cpus(_n: usize) -> Option<Vec<i32>> {
    None
}

#[cfg(not(target_os = "linux"))]
fn pin_this_thread(_cpus: &[i32]) -> Option<[u64; 16]> {
    None
}

#[cfg(not(target_os = "linux"))]
fn restore_this_thread(_saved: Option<[u64; 16]>) {}

/// D3 (V10, needs the B70/L0 device): 4-thread streaming read of a `malloc_host` buffer >= 0.85 x anonymous memory.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cpu_pinned_read() {
    use laiath_kernels::gpu::{GpuDevice, HostBuffer};
    if skip() {
        return;
    }
    let _gpu = GpuDevice::init().expect("GPU init (PINNED_READ needs the device)");
    const BYTES: usize = 512 << 20;
    const WORKERS: usize = 4;
    // The driver places malloc_host pages on the GPU's NUMA node whatever thread touches them, so readers on another
    // node measure remote vs local memory, not pinned vs anonymous (2-node box: pinned 56 GB/s from node 1, 70 from
    // node 0; debug-graph-2.json exp-5). Read from CPUs of the GPU node, and first-touch the anonymous buffer there.
    let cpus = gpu_node_cpus(WORKERS).unwrap_or_else(|| test_cpus(WORKERS));
    let saved = pin_this_thread(&cpus);
    let pinned = HostBuffer::new(BYTES).expect("malloc_host");
    unsafe { std::ptr::write_bytes(pinned.as_mut_ptr(), 0x5a, BYTES) };
    let anon = vec![0x5au8; BYTES];
    restore_this_thread(saved);
    // test_cpus never pins CPU 0, so a box with <= WORKERS logical CPUs gets fewer: one thread per pinned CPU
    // (bench_read needs cpus.len() >= threads).
    let workers = cpus.len().min(WORKERS);
    let (mut pg, mut ag) = (0f64, 0f64);
    // interleave so a thermal / contention drift hits both equally; best of rounds
    for _ in 0..3 {
        pg = pg.max(unsafe { bench_read(pinned.as_ptr(), BYTES, workers, 3, &cpus) });
        ag = ag.max(unsafe { bench_read(anon.as_ptr(), BYTES, workers, 3, &cpus) });
    }
    let ratio = pg / ag;
    let ok = ratio >= 0.85;
    println!("[LAIATH] PINNED_READ workers={workers} pinned_gbps={pg:.2} anon_gbps={ag:.2} ratio={ratio:.3} min=0.85 ok={}", ok as i32);
    assert!(ok, "pinned host read {pg:.2} GB/s < 0.85 x anon {ag:.2} GB/s");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
