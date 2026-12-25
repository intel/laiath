// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-F2 (plan §17.11.4, DA-28): dual router kernels.
//!
//! `laiath_matvec_f32w_bf16in_dual`, `laiath_matvec_f32_batched_dual` and
//! `laiath_top_k_softmax_batched_dual` compute the current layer's router (w0 / l0) and the next
//! layer's prediction (w1 / l1) in ONE launch each. Every output element uses the single kernel's
//! work-item body, so half 0 must be byte-equal to the single router kernels on (w0) and half 1
//! byte-equal to the single kernels on (w1) (today's predictor).
//!
//! - `router_dual_bitexact`: `ROUTER_DUAL_BITEXACT ... guard= bitexact=<0|1>`, asserts 1 for every
//!   row. Cases (WP-F2 A3): `rand` (independent w0 / w1), `same` (w1 == w0: the halves must match
//!   each other, catches swapped halves), `tie` (w0 rows j and j+32 equal -> exactly tied logits
//!   across the 32-lane stride; w1 all rows equal -> constant logits), plus `topk_ties` (dual
//!   top-k on crafted tie logits). Every dual output sits between 4 KiB sentinel guard bands
//!   (0x7FC0DEAD); idx1 / wgt1 are written at row 2 of a 4-row ring (PRED_ROWS style) whose other
//!   rows must stay sentinel.
//! - `router_dual_timing` (`#[ignore]`, B70): `ROUTER_DUAL_TIMING ...` (WP-F2 A1 / A2).
//!   Single-kernel back-compat hashes live in `gpu_router_single_hash_ult.rs` (A4).

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const K: usize = 8;

/// `GpuDevice` drop shuts the process-wide runtime down, so GPU tests of this binary run one at a
/// time (a parallel test's drop made the other's allocations fail on LNL).
fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
const HIDDEN: usize = 2048;
/// Guard band per side, in 4-byte words (4 KiB).
const GUARD: usize = 1024;
const SENTINEL: u32 = 0x7FC0_DEAD;
/// Ring slots / slot written for the prediction idx / wgt (PRED_ROWS-style row hand-out).
const RING_ROWS: usize = 4;
const RING_SLOT: usize = 2;

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Fixed-seed f32 values in [-scale, scale).
fn gen_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    // Bijective mix (never `seed | 1`: that collapses seeds differing only in bit 0).
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| ((xorshift(&mut s) % 2_000_000) as f32 / 1_000_000.0 - 1.0) * scale)
        .collect()
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + (((b >> 16) & 1) + 0x7FFF)) >> 16) as u16
}

fn bits_f32(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn d2h<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut v = vec![T::default(); n];
    b.copy_to_host(&mut v).expect("d2h");
    v
}

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).expect("alloc");
    b.copy_from_host(v).expect("h2d");
    b
}

/// A 4-byte-word device buffer pre-filled with SENTINEL, with a written window
/// `[GUARD + off, GUARD + off + len)` inside `GUARD + span + GUARD` words.
struct Guarded<T: Copy + Default> {
    buf: DeviceBuffer<T>,
    total: usize,
    lo: usize,
    len: usize,
}

impl<T: Copy + Default> Guarded<T> {
    fn new(gpu: &GpuDevice, span: usize, off: usize, len: usize, sentinel: T) -> Self {
        assert_eq!(std::mem::size_of::<T>(), 4);
        let total = 2 * GUARD + span;
        let buf = upload(gpu, &vec![sentinel; total]);
        Guarded { buf, total, lo: GUARD + off, len }
    }
    fn ptr(&self) -> *mut T {
        unsafe { self.buf.as_mut_ptr().add(self.lo) }
    }
    /// (written window, every word outside it still the sentinel).
    fn read(&self, sentinel_bits: u32) -> (Vec<T>, bool) {
        let all = d2h(&self.buf, self.total);
        let bits = |v: &T| unsafe { *(v as *const T as *const u32) };
        let intact = all
            .iter()
            .enumerate()
            .all(|(i, v)| (i >= self.lo && i < self.lo + self.len) || bits(v) == sentinel_bits);
        (all[self.lo..self.lo + self.len].to_vec(), intact)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Route {
    Bf16in,
    Batched,
}

impl Route {
    fn name(self) -> &'static str {
        match self {
            Route::Bf16in => "bf16in",
            Route::Batched => "batched",
        }
    }
}

struct Case {
    n: usize,
    m: usize,
    w0: DeviceBuffer<f32>,
    w1: DeviceBuffer<f32>,
    in_bf16: DeviceBuffer<u16>,
    in_f32: DeviceBuffer<f32>,
}

/// `kind`: "rand" | "same" | "tie" (see module docs).
fn make_case(gpu: &GpuDevice, n: usize, m: usize, kind: &str) -> Case {
    let seed = 0x5EED_0000 ^ ((n as u64) << 8) ^ (m as u64);
    let mut w0h = gen_f32(n * HIDDEN, seed ^ 0xA0, 0.05);
    let mut w1h = gen_f32(n * HIDDEN, seed ^ 0xA1, 0.05);
    match kind {
        "rand" => {}
        "same" => w1h = w0h.clone(),
        "tie" => {
            for j in 0..32 {
                let (a, b) = w0h.split_at_mut((j + 32) * HIDDEN);
                b[..HIDDEN].copy_from_slice(&a[j * HIDDEN..(j + 1) * HIDDEN]);
            }
            let row0 = w1h[..HIDDEN].to_vec();
            for r in 1..n {
                w1h[r * HIDDEN..(r + 1) * HIDDEN].copy_from_slice(&row0);
            }
        }
        _ => unreachable!(),
    }
    let xh = gen_f32(m * HIDDEN, seed ^ 0xB0, 2.0);
    let xbh: Vec<u16> = xh[..HIDDEN].iter().map(|&v| f32_to_bf16_bits(v)).collect();
    Case {
        n,
        m,
        w0: upload(gpu, &w0h),
        w1: upload(gpu, &w1h),
        in_bf16: upload(gpu, &xbh),
        in_f32: upload(gpu, &xh),
    }
}

fn rows_of(route: Route, m: usize) -> usize {
    if route == Route::Bf16in { 1 } else { m }
}

type Outs = (Vec<u32>, Vec<i32>, Vec<u32>);

/// Single top-k on device logits.
fn single_topk(gpu: &GpuDevice, logits: &DeviceBuffer<f32>, rows: usize, n: usize) -> (Vec<i32>, Vec<u32>) {
    let idx = gpu.alloc::<i32>(rows * K).expect("alloc idx");
    let wgt = gpu.alloc::<f32>(rows * K).expect("alloc wgt");
    let rc = unsafe { ew::laiath_top_k_softmax_batched(logits.as_ptr(), idx.as_mut_ptr(), wgt.as_mut_ptr(), rows as i32, n as i32, K as i32) };
    assert_eq!(rc, 0, "single top-k rc");
    gpu.sync();
    (d2h(&idx, rows * K), bits_f32(&d2h(&wgt, rows * K)))
}

/// Router outputs (logits, idx, wgt) of the SINGLE kernels for weight `w`.
fn run_single(gpu: &GpuDevice, c: &Case, route: Route, w: &DeviceBuffer<f32>) -> Outs {
    let rows = rows_of(route, c.m);
    let logits = gpu.alloc::<f32>(rows * c.n).expect("alloc logits");
    let rc = unsafe {
        match route {
            Route::Bf16in => ew::laiath_matvec_f32w_bf16in(w.as_ptr(), c.in_bf16.as_ptr(), logits.as_mut_ptr(), c.n as i32, HIDDEN as i32),
            Route::Batched => ew::laiath_matvec_f32_batched(w.as_ptr(), c.in_f32.as_ptr(), logits.as_mut_ptr(), rows as i32, c.n as i32, HIDDEN as i32),
        }
    };
    assert_eq!(rc, 0, "single matvec rc");
    gpu.sync();
    let (i, g) = single_topk(gpu, &logits, rows, c.n);
    (bits_f32(&d2h(&logits, rows * c.n)), i, g)
}

/// Guarded outputs of one dual top-k call on device logits l0 / l1 ([rows, n] each).
fn dual_topk_guarded(
    gpu: &GpuDevice,
    l0: *const f32,
    l1: *const f32,
    rows: usize,
    n: usize,
) -> ((Vec<i32>, Vec<u32>), (Vec<i32>, Vec<u32>), bool) {
    let sf = f32::from_bits(SENTINEL);
    let si = SENTINEL as i32;
    let rk = rows * K;
    let i0 = Guarded::new(gpu, rk, 0, rk, si);
    let g0 = Guarded::new(gpu, rk, 0, rk, sf);
    let i1 = Guarded::new(gpu, RING_ROWS * rk, RING_SLOT * rk, rk, si);
    let g1 = Guarded::new(gpu, RING_ROWS * rk, RING_SLOT * rk, rk, sf);
    let rc = unsafe {
        ew::laiath_top_k_softmax_batched_dual(l0, i0.ptr(), g0.ptr(), l1, i1.ptr(), g1.ptr(), rows as i32, n as i32, K as i32)
    };
    assert_eq!(rc, 0, "dual top-k rc");
    gpu.sync();
    let (a, ga) = i0.read(SENTINEL);
    let (b, gb) = g0.read(SENTINEL);
    let (c, gc) = i1.read(SENTINEL);
    let (d, gd) = g1.read(SENTINEL);
    ((a, bits_f32(&b)), (c, bits_f32(&d)), ga && gb && gc && gd)
}

/// Dual kernels with guarded outputs: (half 0, half 1, all guards intact).
fn run_dual(gpu: &GpuDevice, c: &Case, route: Route) -> (Outs, Outs, bool) {
    let rows = rows_of(route, c.m);
    let rn = rows * c.n;
    let sf = f32::from_bits(SENTINEL);
    let l0 = Guarded::new(gpu, rn, 0, rn, sf);
    let l1 = Guarded::new(gpu, rn, 0, rn, sf);
    let rc = unsafe {
        match route {
            Route::Bf16in => ew::laiath_matvec_f32w_bf16in_dual(
                c.w0.as_ptr(), c.w1.as_ptr(), c.in_bf16.as_ptr(), l0.ptr(), l1.ptr(), c.n as i32, HIDDEN as i32),
            Route::Batched => ew::laiath_matvec_f32_batched_dual(
                c.w0.as_ptr(), c.w1.as_ptr(), c.in_f32.as_ptr(), l0.ptr(), l1.ptr(), rows as i32, c.n as i32, HIDDEN as i32),
        }
    };
    assert_eq!(rc, 0, "dual matvec rc");
    gpu.sync();
    let (lo0, gl0) = l0.read(SENTINEL);
    let (lo1, gl1) = l1.read(SENTINEL);
    let ((i0, w0), (i1, w1), gt) = dual_topk_guarded(gpu, l0.ptr(), l1.ptr(), rows, c.n);
    ((bits_f32(&lo0), i0, w0), (bits_f32(&lo1), i1, w1), gl0 && gl1 && gt)
}

/// [out0, out1, idx0, idx1, wgt0, wgt1] byte-equal flags + guard.
fn bitexact_flags(gpu: &GpuDevice, c: &Case, route: Route) -> ([bool; 6], bool) {
    let s0 = run_single(gpu, c, route, &c.w0);
    let s1 = run_single(gpu, c, route, &c.w1);
    let (d0, d1, guard) = run_dual(gpu, c, route);
    ([d0.0 == s0.0, d1.0 == s1.0, d0.1 == s0.1, d1.1 == s1.1, d0.2 == s0.2, d1.2 == s1.2], guard)
}

fn print_row(n: usize, m: usize, route: &str, case: &str, f: [bool; 6], guard: bool) -> bool {
    let ok = guard && f.iter().all(|&b| b);
    let b = |x: bool| x as u8;
    println!(
        "ROUTER_DUAL_BITEXACT n={n} m={m} route={route} case={case} out0={} out1={} idx0={} idx1={} wgt0={} wgt1={} guard={} bitexact={}",
        b(f[0]), b(f[1]), b(f[2]), b(f[3]), b(f[4]), b(f[5]), b(guard), b(ok)
    );
    ok
}

#[test]
fn router_dual_bitexact() {
    let _serial = gpu_serial();
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    let mut all = true;
    for &n in &[144usize, 192, 256] {
        let mut shapes = vec![(Route::Bf16in, 1usize)];
        shapes.extend([1usize, 2, 3, 6].iter().map(|&m| (Route::Batched, m)));
        for (route, m) in shapes {
            for kind in ["rand", "same", "tie"] {
                let c = make_case(&gpu, n, m, kind);
                let (f, guard) = bitexact_flags(&gpu, &c, route);
                let mut ok = print_row(n, m, route.name(), kind, f, guard);
                if kind == "same" {
                    // Halves must equal each other (swapped / cross-wired halves cannot pass).
                    let (d0, d1, _) = run_dual(&gpu, &c, route);
                    let halves = d0 == d1;
                    println!("ROUTER_DUAL_SAME_HALVES n={n} m={m} route={} equal={}", route.name(), halves as u8);
                    ok &= halves;
                }
                all &= ok;
            }
        }
        // Dual top-k alone on crafted ties: l0 rows constant, l1 rows with value(idx) == value(idx + 32).
        for &m in &[1usize, 6] {
            let l0h = vec![0.25f32; m * n];
            let mut l1h = gen_f32(m * n, 0x71E5 ^ ((n as u64) << 4) ^ m as u64, 10.0);
            for row in l1h.chunks_mut(n) {
                for i in 0..32 {
                    row[i + 32] = row[i];
                }
            }
            let (l0, l1) = (upload(&gpu, &l0h), upload(&gpu, &l1h));
            let s0 = single_topk(&gpu, &l0, m, n);
            let s1 = single_topk(&gpu, &l1, m, n);
            let (d0, d1, guard) = dual_topk_guarded(&gpu, l0.as_ptr(), l1.as_ptr(), m, n);
            let f = [true, true, d0.0 == s0.0, d1.0 == s1.0, d0.1 == s0.1, d1.1 == s1.1];
            all &= print_row(n, m, "topk", "topk_ties", f, guard);
        }
    }
    assert!(all, "dual router kernels not bit-identical to the single kernels (or a guard band was written)");
}

// ---------------------------------------------------------------------------------------------
// Dual vs the PRE-WP-F2 single kernels (RT-93): recompute `gpu_router_single_hash_ult.rs`'s
// `ROUTER_SINGLE_HASH` lines (same seeds, same shapes, same hash) from the DUAL kernels' half 0
// and, with the halves swapped, half 1. With `ROUTER_HASH_EXPECT=<base log>` (a log of
// gpu_router_single_hash_ult run on the base commit) every line must be in the base log, so
// dual == OLD single directly, not only == the refactored single.
// ---------------------------------------------------------------------------------------------

fn fnv1a_words<T: Copy>(v: &[T]) -> u64 {
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Same combination as gpu_router_single_hash_ult.rs `topk_hash`.
fn topk_line_hash(idx: &[i32], wgt_bits: &[u32]) -> u64 {
    fnv1a_words(idx) ^ fnv1a_words(wgt_bits).rotate_left(1)
}

/// Dual top-k with the real logits in `half` and decoy logits in the other half.
fn dual_topk_half(gpu: &GpuDevice, lg: &DeviceBuffer<f32>, m: usize, n: usize, half: usize) -> u64 {
    let decoy = upload(gpu, &gen_f32(m * n, 0xDEC0, 10.0));
    let (a, b) = if half == 0 { (lg.as_ptr(), decoy.as_ptr()) } else { (decoy.as_ptr(), lg.as_ptr()) };
    let (h0, h1, guard) = dual_topk_guarded(gpu, a, b, m, n);
    assert!(guard, "guard band written");
    let (i, w) = if half == 0 { h0 } else { h1 };
    topk_line_hash(&i, &w)
}

fn dual_hash_lines(gpu: &GpuDevice, half: usize) -> Vec<String> {
    let mut out = Vec::new();
    for &(n, nc) in &[(144usize, 2048usize), (192, 2048), (256, 2048)] {
        let seed = 0x51_0000 ^ ((n as u64) << 12) ^ nc as u64;
        let w = upload(gpu, &gen_f32(n * nc, seed ^ 1, 0.05));
        let decoy = upload(gpu, &gen_f32(n * nc, 0xDEC1, 0.05));
        let xb: Vec<u16> = gen_f32(nc, seed ^ 2, 2.0).iter().map(|&v| f32_to_bf16_bits(v)).collect();
        let x = upload(gpu, &xb);
        let (l0, l1) = (gpu.alloc::<f32>(n).expect("l0"), gpu.alloc::<f32>(n).expect("l1"));
        let (a, b) = if half == 0 { (&w, &decoy) } else { (&decoy, &w) };
        let rc = unsafe { ew::laiath_matvec_f32w_bf16in_dual(a.as_ptr(), b.as_ptr(), x.as_ptr(), l0.as_mut_ptr(), l1.as_mut_ptr(), n as i32, nc as i32) };
        assert_eq!(rc, 0);
        gpu.sync();
        let lg = if half == 0 { &l0 } else { &l1 };
        out.push(format!("ROUTER_SINGLE_HASH kind=bf16in n={n} ncols={nc} m=1 hash={:016x}", fnv1a_words(&d2h(lg, n))));
        out.push(format!("ROUTER_SINGLE_HASH kind=topk_of_bf16in n={n} m=1 hash={:016x}", dual_topk_half(gpu, lg, 1, n, half)));
    }
    let batched: &[(usize, usize, usize)] = &[
        (144, 2048, 1), (144, 2048, 3), (192, 2048, 1), (192, 2048, 3),
        (256, 2048, 1), (256, 2048, 2), (256, 2048, 3), (256, 2048, 6), (256, 2048, 512),
        (128, 2816, 1), (128, 2816, 64),
        (32, 2048, 512),
    ];
    for &(n, nc, m) in batched {
        let seed = 0x52_0000 ^ ((n as u64) << 20) ^ ((nc as u64) << 8) ^ m as u64;
        let w = upload(gpu, &gen_f32(n * nc, seed ^ 1, 0.05));
        let decoy = upload(gpu, &gen_f32(n * nc, 0xDEC2, 0.05));
        let x = upload(gpu, &gen_f32(m * nc, seed ^ 2, 2.0));
        let (l0, l1) = (gpu.alloc::<f32>(m * n).expect("l0"), gpu.alloc::<f32>(m * n).expect("l1"));
        let (a, b) = if half == 0 { (&w, &decoy) } else { (&decoy, &w) };
        let rc = unsafe { ew::laiath_matvec_f32_batched_dual(a.as_ptr(), b.as_ptr(), x.as_ptr(), l0.as_mut_ptr(), l1.as_mut_ptr(), m as i32, n as i32, nc as i32) };
        assert_eq!(rc, 0);
        gpu.sync();
        let lg = if half == 0 { &l0 } else { &l1 };
        out.push(format!("ROUTER_SINGLE_HASH kind=batched n={n} ncols={nc} m={m} hash={:016x}", fnv1a_words(&d2h(lg, m * n))));
        if matches!(n, 144 | 192 | 256) {
            out.push(format!("ROUTER_SINGLE_HASH kind=topk_of_batched n={n} m={m} hash={:016x}", dual_topk_half(gpu, lg, m, n, half)));
        }
    }
    for &(n, m) in &[(256usize, 64usize), (256, 3), (256, 6), (192, 6), (144, 6)] {
        let mut l = gen_f32(m * n, 0x53_0000 ^ ((n as u64) << 8) ^ m as u64, 10.0);
        for (r, row) in l.chunks_mut(n).enumerate() {
            if r % 3 == 1 {
                row.iter_mut().for_each(|v| *v = 1.5);
            } else if r % 3 == 2 {
                for i in 0..32.min(n - 32) {
                    row[i + 32] = row[i];
                }
            }
        }
        let lg = upload(gpu, &l);
        out.push(format!("ROUTER_SINGLE_HASH kind=topk_raw n={n} m={m} hash={:016x}", dual_topk_half(gpu, &lg, m, n, half)));
    }
    out
}

#[test]
fn router_dual_vs_base_hash() {
    let _serial = gpu_serial();
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    let base = std::env::var("ROUTER_HASH_EXPECT").ok().map(|p| std::fs::read_to_string(&p).expect("read ROUTER_HASH_EXPECT"));
    let want: Vec<&str> = base.as_deref().map(|b| b.lines().map(str::trim).filter(|l| l.starts_with("ROUTER_SINGLE_HASH ")).collect()).unwrap_or_default();
    let mut all = true;
    for half in 0..2 {
        let lines = dual_hash_lines(&gpu, half);
        for l in &lines {
            println!("DUAL_HALF{half} {l}");
        }
        if base.is_some() {
            let matched = lines.iter().filter(|l| want.contains(&l.as_str())).count();
            println!("ROUTER_DUAL_VS_BASE half={half} lines={} matched={matched}", lines.len());
            all &= matched == lines.len() && lines.len() == want.len();
        }
    }
    assert!(all, "dual kernel outputs differ from the base single kernels' hashes");
}

/// Shape guards: same rc convention as the single kernels' guards (n outside {144,192,256},
/// k != 8, M <= 0 -> negative rc, nothing launched). The guards return before touching the
/// queue, so no GpuDevice is created here (a second concurrent GpuDevice init / drop in a
/// parallel test thread made the other test's allocations fail on LNL).
#[test]
fn router_dual_shape_guard() {
    let p = std::ptr::null_mut::<f32>();
    let q = std::ptr::null_mut::<i32>();
    let u = std::ptr::null::<u16>();
    for (m, n, k) in [(1, 128, 8), (1, 256, 4), (0, 256, 8)] {
        let rc = unsafe { ew::laiath_top_k_softmax_batched_dual(p, q, p, p, q, p, m, n, k) };
        assert!(rc < 0, "dual top-k must reject m={m} n={n} k={k}, rc={rc}");
    }
    assert!(unsafe { ew::laiath_matvec_f32w_bf16in_dual(p, p, u, p, p, 0, 2048) } < 0);
    assert!(unsafe { ew::laiath_matvec_f32_batched_dual(p, p, p, p, p, 0, 256, 2048) } < 0);
}

/// Device time per iteration (us) of `iters` calls of `body(i)`: two main-queue stamp kernels
/// bracket the window, elapsed = stamp2.start - stamp1.end (includes inter-kernel gaps).
fn device_us_per_iter(gpu: &GpuDevice, iters: usize, mut body: impl FnMut(usize)) -> f64 {
    use laiath_kernels::gpu::prefetch_test;
    gpu.sync();
    let _ = prefetch_test::times(1, 1 << 20); // clear stale stamps
    assert_eq!(prefetch_test::stamp(), 0);
    for i in 0..iters {
        body(i);
    }
    assert_eq!(prefetch_test::stamp(), 0);
    gpu.sync();
    let t = prefetch_test::times(1, 16).expect("stamp times");
    assert_eq!(t.len(), 2, "expected 2 stamps");
    (t[1].0.saturating_sub(t[0].1)) as f64 / 1000.0 / iters as f64
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// B70 timing row (WP-F2 Acceptance 2 + A1 / A2): n = 256, hidden 2048, m in {1, 3}; 200
/// back-to-back iterations each of single router (matvec + top-k), single router + today's
/// predictor (4 launches) and dual (2 launches). cache=cold: iteration i uses pair
/// (w0[i % 40], w1[i % 40]) from 80 distinct 2 MiB matrices (160 MiB, above L2), so every gate_inp
/// read comes from DRAM as in decode; dual_hot_us reuses pair 0 (L2-resident). Median of 5
/// interleaved repetitions. delta_us = dual - single (cold); pred_us = single_plus_pred - single
/// (cold); premise_ok = pred_us >= 14; ok = bitexact AND delta_us <= 3.0 (m = 1 decides).
#[test]
#[ignore]
fn router_dual_timing() {
    const PAIRS: usize = 40;
    const ITERS: usize = 200;
    const REPS: usize = 5;
    let n = 256usize;
    let _serial = gpu_serial();
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    let mk = |tag: u64, l: usize| upload(&gpu, &gen_f32(n * HIDDEN, 0x7151_0000 ^ (tag << 16) ^ l as u64, 0.05));
    let w0: Vec<DeviceBuffer<f32>> = (0..PAIRS).map(|l| mk(0, l)).collect();
    let w1: Vec<DeviceBuffer<f32>> = (0..PAIRS).map(|l| mk(1, l)).collect();
    println!(
        "ROUTER_DUAL_TIMING_SETUP pairs={PAIRS} distinct_mib={} iters={ITERS} reps={REPS} bracket=device_stamps_incl_gaps",
        2 * PAIRS * n * HIDDEN * 4 >> 20
    );
    for &m in &[1usize, 3] {
        let route = if m == 1 { Route::Bf16in } else { Route::Batched };
        let bitexact = ["rand", "same", "tie"].iter().all(|kind| {
            let c = make_case(&gpu, n, m, kind);
            let (f, guard) = bitexact_flags(&gpu, &c, route);
            guard && f.iter().all(|&b| b)
        });
        let c = make_case(&gpu, n, m, "rand");
        let rows = rows_of(route, m);
        let l0 = gpu.alloc::<f32>(rows * n).expect("l0");
        let l1 = gpu.alloc::<f32>(rows * n).expect("l1");
        let i0 = gpu.alloc::<i32>(rows * K).expect("i0");
        let i1 = gpu.alloc::<i32>(rows * K).expect("i1");
        let g0 = gpu.alloc::<f32>(rows * K).expect("g0");
        let g1 = gpu.alloc::<f32>(rows * K).expect("g1");
        let (n_, h_, r_) = (n as i32, HIDDEN as i32, rows as i32);
        let mv = |wp: *const f32, out: *mut f32| unsafe {
            let rc = match route {
                Route::Bf16in => ew::laiath_matvec_f32w_bf16in(wp, c.in_bf16.as_ptr(), out, n_, h_),
                Route::Batched => ew::laiath_matvec_f32_batched(wp, c.in_f32.as_ptr(), out, r_, n_, h_),
            };
            assert_eq!(rc, 0);
        };
        let tk = |l: *const f32, i: *mut i32, g: *mut f32| unsafe {
            assert_eq!(ew::laiath_top_k_softmax_batched(l, i, g, r_, n_, K as i32), 0);
        };
        let single = |it: usize| {
            let p = it % PAIRS;
            mv(w0[p].as_ptr(), l0.as_mut_ptr());
            tk(l0.as_ptr(), i0.as_mut_ptr(), g0.as_mut_ptr());
        };
        let single_pred = |it: usize| {
            let p = it % PAIRS;
            mv(w0[p].as_ptr(), l0.as_mut_ptr());
            tk(l0.as_ptr(), i0.as_mut_ptr(), g0.as_mut_ptr());
            mv(w1[p].as_ptr(), l1.as_mut_ptr());
            tk(l1.as_ptr(), i1.as_mut_ptr(), g1.as_mut_ptr());
        };
        let dual_at = |p: usize| unsafe {
            let rc = match route {
                Route::Bf16in => ew::laiath_matvec_f32w_bf16in_dual(
                    w0[p].as_ptr(), w1[p].as_ptr(), c.in_bf16.as_ptr(), l0.as_mut_ptr(), l1.as_mut_ptr(), n_, h_),
                Route::Batched => ew::laiath_matvec_f32_batched_dual(
                    w0[p].as_ptr(), w1[p].as_ptr(), c.in_f32.as_ptr(), l0.as_mut_ptr(), l1.as_mut_ptr(), r_, n_, h_),
            };
            assert_eq!(rc, 0);
            assert_eq!(
                ew::laiath_top_k_softmax_batched_dual(
                    l0.as_ptr(), i0.as_mut_ptr(), g0.as_mut_ptr(), l1.as_ptr(), i1.as_mut_ptr(), g1.as_mut_ptr(), r_, n_, K as i32),
                0
            );
        };
        let dual = |it: usize| dual_at(it % PAIRS);
        let dual_hot = |_it: usize| dual_at(0);
        // Warm-up (JIT / first touch) for each variant.
        device_us_per_iter(&gpu, ITERS, single);
        device_us_per_iter(&gpu, ITERS, single_pred);
        device_us_per_iter(&gpu, ITERS, dual);
        device_us_per_iter(&gpu, ITERS, dual_hot);
        let (mut s, mut sp, mut d, mut dh) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..REPS {
            s.push(device_us_per_iter(&gpu, ITERS, single));
            sp.push(device_us_per_iter(&gpu, ITERS, single_pred));
            d.push(device_us_per_iter(&gpu, ITERS, dual));
            dh.push(device_us_per_iter(&gpu, ITERS, dual_hot));
        }
        println!("ROUTER_DUAL_TIMING_RAW n={n} m={m} single={s:.2?} single_plus_pred={sp:.2?} dual={d:.2?} dual_hot={dh:.2?}");
        let (s, sp, d, dh) = (median(s), median(sp), median(d), median(dh));
        let delta = d - s;
        let pred = sp - s;
        let premise_ok = pred >= 14.0;
        let ok = bitexact && delta <= 3.0;
        println!(
            "ROUTER_DUAL_TIMING n={n} m={m} cache=cold single_us={s:.2} single_plus_pred_us={sp:.2} dual_us={d:.2} delta_us={delta:.2} dual_hot_us={dh:.2} pred_us={pred:.2} premise_ok={} bitexact={} ok={}",
            premise_ok as u8, bitexact as u8, ok as u8
        );
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
