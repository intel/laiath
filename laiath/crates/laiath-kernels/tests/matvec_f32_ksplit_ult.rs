// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ULT for the ESIMD K-split fast path of `laiath_matvec_f32` (element_wise.cpp,
//! `submit_matvec_f32_ksplit_esimd<8, 2>`, MiniCPM5 perf round 6: MoE router
//! 160 x 2048 decode GEMV).
//!
//! The fast path runs when `ncols % 64 == 0`; other widths keep the scalar
//! sub-group kernel. The test checks, over fast-path and fallback shapes:
//! error vs a CPU f64 oracle (bounded by the worst-case f32 summation error),
//! bit-exact output across repeated launches into a dirty output buffer, no
//! write past `nrows`, and prints us/call with the weight rotated over
//! >= 128 MB so every call reads the weight from DRAM.
//!
//! Run: cargo test -p laiath-kernels --features sycl --release \
//!        --test matvec_f32_ksplit_ult -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use std::time::Instant;

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        lo + ((hi - lo) as f64 * u) as f32
    }
    fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.f(lo, hi)).collect()
    }
}

fn up<T: Copy>(gpu: &GpuDevice, h: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(h.len()).expect("alloc");
    d.copy_from_host(h).expect("h2d");
    d
}

fn down<T: Copy + Default>(d: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    d.copy_to_host(&mut h).expect("d2h");
    h
}

/// (oracle, sum |w*x|) per row, in f64.
fn oracle(w: &[f32], x: &[f32], nrows: usize, ncols: usize) -> (Vec<f64>, Vec<f64>) {
    let mut o = vec![0f64; nrows];
    let mut a = vec![0f64; nrows];
    for r in 0..nrows {
        for c in 0..ncols {
            let p = w[r * ncols + c] as f64 * x[c] as f64;
            o[r] += p;
            a[r] += p.abs();
        }
    }
    (o, a)
}

/// One shape: weight at `w_off` floats and output at `y_off` floats into their
/// buffers. Checks the f64 oracle bound, bit-exact repeats into a dirty output,
/// and no write before the output start or past `nrows`.
fn check_case(gpu: &GpuDevice, rng: &mut Lcg, nrows: usize, ncols: usize, w_off: usize, y_off: usize, label: &str) {
    const GUARD: usize = 16;
    let w = rng.vec(nrows * ncols, -1.0, 1.0);
    let x = rng.vec(ncols, -2.0, 2.0);
    let (o, a) = oracle(&w, &x, nrows, ncols);
    let mut wpad = vec![0f32; w_off];
    wpad.extend_from_slice(&w);
    let d_w = up(gpu, &wpad);
    let d_x = up(gpu, &x);
    // Dirty output with a sentinel guard before the output start and past nrows.
    let sentinel = f32::from_bits(0x7FC0_1234);
    let total = y_off + nrows + GUARD;
    let d_y = up(gpu, &vec![sentinel; total]);
    let mut first: Option<Vec<u32>> = None;
    for run in 0..4 {
        let rc = unsafe {
            ew::laiath_matvec_f32(d_w.as_ptr().add(w_off), d_x.as_ptr(), d_y.as_mut_ptr().add(y_off),
                nrows as i32, ncols as i32)
        };
        assert_eq!(rc, 0, "{nrows}x{ncols} {label}: rc={rc}");
        gpu.sync();
        let yall = down(&d_y, total);
        for g in 0..y_off {
            assert_eq!(yall[g].to_bits(), sentinel.to_bits(), "{nrows}x{ncols} {label}: write before output at {g}");
        }
        let y = &yall[y_off..];
        for g in 0..GUARD {
            assert_eq!(y[nrows + g].to_bits(), sentinel.to_bits(), "{nrows}x{ncols} {label}: write past nrows at +{g}");
        }
        let bits: Vec<u32> = y[..nrows].iter().map(|v| v.to_bits()).collect();
        match &first {
            None => first = Some(bits),
            Some(f) => assert_eq!(f, &bits, "{nrows}x{ncols} {label}: run {run} differs from run 0"),
        }
        if run == 0 {
            let mut worst = 0f64;
            let mut worst_rel = 0f64;
            for r in 0..nrows {
                let e = (y[r] as f64 - o[r]).abs();
                // Worst-case f32 summation bound for ncols terms (holds for any order).
                let bound = ncols as f64 * f32::EPSILON as f64 * a[r] + 1e-30;
                assert!(y[r].is_finite() && e <= bound,
                    "{nrows}x{ncols} {label} row {r}: got {} oracle {} err {e:.3e} bound {bound:.3e}", y[r], o[r]);
                worst = worst.max(e);
                worst_rel = worst_rel.max(e / a[r].max(1e-30));
            }
            println!("  {nrows}x{ncols} ({label}): max_abs_err {worst:.3e} max_err/sum|wx| {worst_rel:.3e}");
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn matvec_f32_ksplit_matches_f64_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x5EED_0601);
    // (nrows, ncols, fast_path)
    let shapes: &[(usize, usize, bool)] = &[
        (160, 2048, true),  // MiniCPM5 router (target)
        (32, 2048, true),
        (256, 2048, true),
        (128, 4096, true),
        (1, 2048, true),    // single row: odd group, second row slot idle
        (7, 1088, true),    // 17 chunks: odd chunk count -> tail chunk
        (1, 64, true),      // ncols == 64 rows-in-lanes path: single row, masked store
        (2304, 64, true),   // inkling2 MessageGate forget/gain (rows-in-lanes target)
        (13, 64, true),     // one full 8-row thread + a 5-row tail thread
        (3, 192, true),     // 3 chunks < KS: threads k >= 3 add nothing
        (32, 2049, false),  // fallback widths
        (5, 17, false),
        (9, 100, false),
    ];
    for &(nrows, ncols, fast) in shapes {
        check_case(&gpu, &mut rng, nrows, ncols, 0, 0, if fast { "ksplit" } else { "fallback" });
    }
    // Misaligned pointers on the ncols == 64 rows-in-lanes gate: an output at +1 float
    // (4 B aligned, not 16 B) and a weight at +4 floats (16 B aligned, not 64 B) take
    // the K-split path and must still match the oracle with no stray writes.
    check_case(&gpu, &mut rng, 2304, 64, 0, 1, "ncols64 out+1f -> ksplit");
    check_case(&gpu, &mut rng, 13, 64, 0, 1, "ncols64 out+1f -> ksplit");
    check_case(&gpu, &mut rng, 13, 64, 4, 0, "ncols64 w+4f -> ksplit");
    // t506: alignment never changes the summation order (the rows-in-lanes body runs the
    // K-split fold, V25), so every (weight, output) alignment gives the same bits on the
    // same data, and _m / _m2 (K-split) stay bit-identical to the solo entry.
    for &(nrows, w_off, y_off) in &[(2304usize, 4usize, 1usize), (13, 4, 0), (13, 0, 1), (13, 1, 3), (1, 4, 1)] {
        let w = rng.vec(nrows * 64, -1.0, 1.0);
        let x = rng.vec(64, -2.0, 2.0);
        let run = |wo: usize, yo: usize| -> Vec<u32> {
            let mut wpad = vec![0f32; wo];
            wpad.extend_from_slice(&w);
            let (d_w, d_x) = (up(&gpu, &wpad), up(&gpu, &x));
            let d_y = up(&gpu, &vec![f32::NAN; yo + nrows]);
            let rc = unsafe {
                ew::laiath_matvec_f32(d_w.as_ptr().add(wo), d_x.as_ptr(), d_y.as_mut_ptr().add(yo), nrows as i32, 64)
            };
            assert_eq!(rc, 0);
            gpu.sync();
            down(&d_y, yo + nrows)[yo..].iter().map(|v| v.to_bits()).collect()
        };
        let base = run(0, 0);
        assert_eq!(base, run(w_off, y_off), "{nrows}x64: w+{w_off}f out+{y_off}f bits differ from aligned");
    }
    println!("*** PASS matvec_f32 K-split vs f64 oracle ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn matvec_f32_ksplit_timing() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x5EED_0602);
    for &(nrows, ncols) in &[(160usize, 2048usize), (32, 2048), (256, 2048), (128, 4096), (32, 2049)] {
        let wbytes = nrows * ncols * 4;
        let copies = ((128usize << 20) / wbytes).max(2);
        let w = rng.vec(nrows * ncols * copies, -1.0, 1.0);
        let x = rng.vec(ncols, -1.0, 1.0);
        let d_w = up(&gpu, &w);
        let d_x = up(&gpu, &x);
        let d_y = gpu.alloc::<f32>(nrows).expect("alloc y");
        let call = |i: usize| unsafe {
            let wp = d_w.as_ptr().add((i % copies) * nrows * ncols);
            let rc = ew::laiath_matvec_f32(wp, d_x.as_ptr(), d_y.as_mut_ptr(), nrows as i32, ncols as i32);
            assert_eq!(rc, 0);
        };
        for i in 0..20 { call(i); }
        gpu.sync();
        let iters = 1000;
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t = Instant::now();
            for i in 0..iters { call(i); }
            gpu.sync();
            best = best.min(t.elapsed().as_secs_f64() * 1e6 / iters as f64);
        }
        println!("  {nrows}x{ncols}: {best:.2} us/call ({copies} weight copies rotated, {:.1} GB/s)",
            wbytes as f64 / (best * 1e3));
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
