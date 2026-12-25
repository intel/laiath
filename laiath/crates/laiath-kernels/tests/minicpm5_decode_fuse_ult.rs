// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ULT for WP-DK1K (MiniCPM5 m=1 decode launch fusion, kernel half).
//!
//!   - K1 `laiath_fused_add_rms_norm_bf16_f32out` (esimd_fused.cpp): equals
//!     `laiath_fused_add_rms_norm_bf16` + `laiath_bf16_to_f32_copy(normed)`.
//!   - K2 `laiath_esimd_sigmoid_mul_bf16out` (esimd_elementwise.cpp): equals
//!     `laiath_esimd_sigmoid_mul` + `laiath_esimd_f32_to_bf16_copy`.
//!   - K0 `(1024, 2048)` in the Q4_K SoA m=1 fast-path gate
//!     (esimd_dequant_matvec.cpp): one 1024-row launch over [512 gate; 512 up]
//!     equals two 512-row launches on the sub-views.
//!
//! Every check is byte-for-byte. `dk1k_r2r_bitwise` runs each entry twice in
//! one process. Prints `dk1k_merge_us one=<a> two=<b>` (informational).
//!
//! Run: cargo test -p laiath-kernels --release --features sycl \
//!        --test minicpm5_decode_fuse_ult -- dk1k_ --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant;
use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use std::time::Instant;

const QK_K: usize = 256;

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
    fn bf16_vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<u16> {
        (0..n).map(|_| (self.f(lo, hi).to_bits() >> 16) as u16).collect()
    }
    fn byte(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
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

fn f32_mism(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn u16_mism(a: &[u16], b: &[u16]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

// ---------------------------------------------------------------------------
// K1
// ---------------------------------------------------------------------------

struct K1Out {
    h: Vec<u16>,
    out: Vec<u16>,
    f32: Vec<f32>,
}

/// Old two-launch sequence: fused_add_rms_norm_bf16 then bf16_to_f32_copy.
fn k1_old(gpu: &GpuDevice, h0: &[u16], add: &[u16], w: &[f32], rows: usize, dim: usize) -> K1Out {
    let n = rows * dim;
    let (dh, da, dw) = (up(gpu, h0), up(gpu, add), up(gpu, w));
    let dout = gpu.alloc::<u16>(n).unwrap();
    let df = gpu.alloc::<f32>(n).unwrap();
    unsafe {
        assert_eq!(ew::laiath_fused_add_rms_norm_bf16(dh.as_mut_ptr(), da.as_ptr(), dw.as_ptr(), dout.as_mut_ptr(), rows as i32, dim as i32, 1e-6), 0);
        assert_eq!(ew::laiath_bf16_to_f32_copy(dout.as_ptr(), df.as_mut_ptr(), n as i32), 0);
    }
    gpu.sync();
    K1Out { h: down(&dh, n), out: down(&dout, n), f32: down(&df, n) }
}

fn k1_new(gpu: &GpuDevice, h0: &[u16], add: &[u16], w: &[f32], rows: usize, dim: usize) -> K1Out {
    let n = rows * dim;
    let (dh, da, dw) = (up(gpu, h0), up(gpu, add), up(gpu, w));
    let dout = gpu.alloc::<u16>(n).unwrap();
    let df = gpu.alloc::<f32>(n).unwrap();
    unsafe {
        assert_eq!(ew::laiath_fused_add_rms_norm_bf16_f32out(dh.as_mut_ptr(), da.as_ptr(), dw.as_ptr(), dout.as_mut_ptr(), df.as_mut_ptr(), rows as i32, dim as i32, 1e-6), 0);
    }
    gpu.sync();
    K1Out { h: down(&dh, n), out: down(&dout, n), f32: down(&df, n) }
}

fn k1_inputs(seed: u64, rows: usize, dim: usize) -> (Vec<u16>, Vec<u16>, Vec<f32>) {
    let mut rng = Lcg(seed);
    (rng.bf16_vec(rows * dim, -4.0, 4.0), rng.bf16_vec(rows * dim, -2.0, 2.0), rng.vec(dim, 0.5, 1.5))
}

// dim 1000 exercises the single-thread fallback (dim % 512 != 0, with a tail).
const K1_SHAPES: &[(usize, usize)] = &[(1, 2048), (4, 2048), (1, 1000)];

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dk1k_add_rms_norm_f32out_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    for &(rows, dim) in K1_SHAPES {
        let (h0, add, w) = k1_inputs(0xD1C1_0000 ^ (rows * 7919 + dim) as u64, rows, dim);
        let old = k1_old(&gpu, &h0, &add, &w, rows, dim);
        let new = k1_new(&gpu, &h0, &add, &w, rows, dim);
        let widened: Vec<f32> = new.out.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        let (mh, mo, mf_old, mf_wide) = (
            u16_mism(&old.h, &new.h), u16_mism(&old.out, &new.out),
            f32_mism(&old.f32, &new.f32), f32_mism(&widened, &new.f32),
        );
        println!("dk1k_k1 rows={rows} dim={dim}: h mism={mh} out mism={mo} f32 vs old-copy mism={mf_old} f32 vs out<<16 mism={mf_wide}");
        assert_eq!(mh, 0, "hidden update differs from the existing entry");
        assert_eq!(mo, 0, "bf16 normed differs from the existing entry");
        assert_eq!(mf_old, 0, "f32 out differs from fused_add_rms_norm_bf16 + bf16_to_f32_copy");
        assert_eq!(mf_wide, 0, "f32 out is not the exact widening of the bf16 out");
    }
    let d = gpu.alloc::<u16>(2048).unwrap();
    let dw = gpu.alloc::<f32>(2048).unwrap();
    unsafe {
        assert_eq!(ew::laiath_fused_add_rms_norm_bf16_f32out(d.as_mut_ptr(), d.as_ptr(), dw.as_ptr(), d.as_mut_ptr(), std::ptr::null_mut(), 1, 2048, 1e-6), -4);
    }
}

// ---------------------------------------------------------------------------
// K2
// ---------------------------------------------------------------------------

fn k2_inputs(seed: u64, n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Lcg(seed);
    let mut g = rng.vec(n, -8.0, 8.0);
    let mut x = rng.vec(n, -3.0, 3.0);
    // Edge values: large |g| (exp overflow/underflow), zeros, denormals, large x.
    let gs = [100.0f32, -100.0, 88.8, -88.8, 1e30, -1e30, 0.0, -0.0, 1e-40, -1e-40, f32::MIN_POSITIVE];
    let xs = [0.0f32, -0.0, 1e-40, -1e-40, 3.0e38, -3.0e38, 65504.0, 1e-38, 1.0, -1.0, 7.0];
    for i in 0..gs.len() {
        for j in 0..xs.len() {
            let k = (i * xs.len() + j) * 29 % n;
            g[k] = gs[i];
            x[k] = xs[j];
        }
    }
    // Edge values in the tail chunk too (n not a multiple of 64).
    if n % 64 != 0 {
        g[n - 1] = -100.0;
        x[n - 1] = 1e-40;
    }
    (g, x)
}

fn k2_old(gpu: &GpuDevice, g: &[f32], x: &[f32]) -> Vec<u16> {
    let n = g.len();
    let (dg, dx) = (up(gpu, g), up(gpu, x));
    let df = gpu.alloc::<f32>(n).unwrap();
    let db = gpu.alloc::<u16>(n).unwrap();
    unsafe {
        assert_eq!(ew::laiath_esimd_sigmoid_mul(dg.as_ptr(), dx.as_ptr(), df.as_mut_ptr(), n as i32), 0);
        assert_eq!(ew::laiath_esimd_f32_to_bf16_copy(df.as_ptr(), db.as_mut_ptr(), n as i32), 0);
    }
    gpu.sync();
    down(&db, n)
}

fn k2_new(gpu: &GpuDevice, g: &[f32], x: &[f32]) -> Vec<u16> {
    let n = g.len();
    let (dg, dx) = (up(gpu, g), up(gpu, x));
    let db = gpu.alloc::<u16>(n).unwrap();
    unsafe {
        assert_eq!(ew::laiath_esimd_sigmoid_mul_bf16out(dg.as_ptr(), dx.as_ptr(), db.as_mut_ptr(), n as i32), 0);
    }
    gpu.sync();
    let gn = down(&dg, n);
    assert!(gn.iter().zip(g).all(|(a, b)| a.to_bits() == b.to_bits()), "gate was overwritten");
    down(&db, n)
}

const K2_SIZES: &[usize] = &[4096, 4097, 63];

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dk1k_sigmoid_mul_bf16out_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    for &n in K2_SIZES {
        let (g, x) = k2_inputs(0xD1C2_0000 ^ n as u64, n);
        let old = k2_old(&gpu, &g, &x);
        let new = k2_new(&gpu, &g, &x);
        let mism = u16_mism(&old, &new);
        println!("dk1k_k2 n={n}: bf16 mism={mism}");
        assert_eq!(mism, 0, "sigmoid_mul_bf16out differs from sigmoid_mul + f32_to_bf16_copy");
    }
    let d = gpu.alloc::<f32>(64).unwrap();
    let db = gpu.alloc::<u16>(64).unwrap();
    unsafe {
        let (p, b) = (d.as_ptr(), db.as_mut_ptr());
        assert_eq!(ew::laiath_esimd_sigmoid_mul_bf16out(p, p, b, 0), -4);
        assert_eq!(ew::laiath_esimd_sigmoid_mul_bf16out(std::ptr::null(), p, b, 8), -4);
        assert_eq!(ew::laiath_esimd_sigmoid_mul_bf16out(p, std::ptr::null(), b, 8), -4);
        assert_eq!(ew::laiath_esimd_sigmoid_mul_bf16out(p, p, std::ptr::null_mut(), 8), -4);
    }
}

// ---------------------------------------------------------------------------
// K0
// ---------------------------------------------------------------------------

struct Q4kSoa {
    d: DeviceBuffer<u16>,
    dmin: DeviceBuffer<u16>,
    sc: DeviceBuffer<u8>,
    qs: DeviceBuffer<u8>,
    input: DeviceBuffer<f32>,
    bpr: usize,
}

fn q4k_build(gpu: &GpuDevice, seed: u64, nrows: usize, ncols: usize) -> Q4kSoa {
    let bpr = ncols / QK_K;
    let plane = nrows * bpr;
    let mut rng = Lcg(seed);
    let d: Vec<u16> = (0..plane).map(|_| half::f16::from_f32(rng.f(0.003, 0.015)).to_bits()).collect();
    let dmin: Vec<u16> = (0..plane).map(|_| half::f16::from_f32(rng.f(0.001, 0.007)).to_bits()).collect();
    let sc: Vec<u8> = (0..plane * 12).map(|_| rng.byte()).collect();
    let qs: Vec<u8> = (0..plane * 128).map(|_| rng.byte()).collect();
    let input = rng.vec(ncols, -1.0, 1.0);
    Q4kSoa { d: up(gpu, &d), dmin: up(gpu, &dmin), sc: up(gpu, &sc), qs: up(gpu, &qs), input: up(gpu, &input), bpr }
}

/// Launch rows [row0, row0 + nrows) of `w` into `out`.
unsafe fn q4k_launch(w: &Q4kSoa, row0: usize, nrows: usize, ncols: usize, out: *mut f32) -> i32 {
    let b0 = row0 * w.bpr;
    unsafe {
        dequant::laiath_dequant_matvec_q4_k_soa_aosparity(
            w.d.as_ptr().add(b0) as *const u8,
            w.dmin.as_ptr().add(b0) as *const u8,
            w.sc.as_ptr().add(b0 * 12),
            w.qs.as_ptr().add(b0 * 128),
            w.input.as_ptr(),
            out,
            nrows as i32,
            ncols as i32,
        )
    }
}

/// (merged 1024-row output, concat of two 512-row outputs)
fn k0_run(gpu: &GpuDevice, w: &Q4kSoa) -> (Vec<f32>, Vec<f32>) {
    let one = gpu.alloc::<f32>(1024).unwrap();
    let two = gpu.alloc::<f32>(1024).unwrap();
    unsafe {
        assert_eq!(q4k_launch(w, 0, 1024, 2048, one.as_mut_ptr()), 0);
        assert_eq!(q4k_launch(w, 0, 512, 2048, two.as_mut_ptr()), 0);
        assert_eq!(q4k_launch(w, 512, 512, 2048, two.as_mut_ptr().add(512)), 0);
    }
    gpu.sync();
    (down(&one, 1024), down(&two, 1024))
}

fn median_us<F: FnMut()>(gpu: &GpuDevice, mut f: F) -> f64 {
    const INNER: usize = 20;
    for _ in 0..10 { f(); }
    gpu.sync();
    let mut s: Vec<f64> = (0..50).map(|_| {
        let t = Instant::now();
        for _ in 0..INNER { f(); }
        gpu.sync();
        t.elapsed().as_secs_f64() * 1e6 / INNER as f64
    }).collect();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[25]
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dk1k_q4k_m1_1024_merge_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    let w = q4k_build(&gpu, 0xD1C0_0001, 1024, 2048);
    let (one, two) = k0_run(&gpu, &w);
    let mism = f32_mism(&one, &two);

    // Positive control: (1023, 2048) is not gated, so it runs the scalar
    // kernel, which is not bit-identical to the fast path on random data.
    // Some rows must differ, else the 1024 equality could be scalar == scalar.
    let sc_out = gpu.alloc::<f32>(1023).unwrap();
    unsafe { assert_eq!(q4k_launch(&w, 0, 1023, 2048, sc_out.as_mut_ptr()), 0) };
    gpu.sync();
    let scalar = down(&sc_out, 1023);
    let ctrl = f32_mism(&scalar, &one[..1023]);
    let max_d = scalar.iter().zip(&one).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

    let ptr_one = gpu.alloc::<f32>(1024).unwrap();
    let us_one = median_us(&gpu, || unsafe { q4k_launch(&w, 0, 1024, 2048, ptr_one.as_mut_ptr()); });
    let us_two = median_us(&gpu, || unsafe {
        q4k_launch(&w, 0, 512, 2048, ptr_one.as_mut_ptr());
        q4k_launch(&w, 512, 512, 2048, ptr_one.as_mut_ptr().add(512));
    });
    println!("dk1k_k0 merged vs two-512 mism={mism}; scalar(1023) vs fast mism={ctrl} max|d|={max_d:.3e}");
    println!("dk1k_merge_us one={us_one:.1} two={us_two:.1}");
    assert_eq!(mism, 0, "1024-row launch differs from two 512-row launches");
    assert!(ctrl > 0, "positive control: scalar (1023,2048) equals fast path on every row; fast path engagement at 1024 unproven");
    assert!(max_d < 1e-3, "scalar vs fast path diff {max_d} beyond the known ~3e-5 class");
}

// ---------------------------------------------------------------------------
// R2R in-process
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dk1k_r2r_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    for &(rows, dim) in K1_SHAPES {
        let (h0, add, w) = k1_inputs(0xD1C3_0000 ^ (rows * 7919 + dim) as u64, rows, dim);
        let a = k1_new(&gpu, &h0, &add, &w, rows, dim);
        let b = k1_new(&gpu, &h0, &add, &w, rows, dim);
        assert_eq!(u16_mism(&a.h, &b.h) + u16_mism(&a.out, &b.out) + f32_mism(&a.f32, &b.f32), 0, "K1 R2R rows={rows} dim={dim}");
    }
    for &n in K2_SIZES {
        let (g, x) = k2_inputs(0xD1C4_0000 ^ n as u64, n);
        assert_eq!(u16_mism(&k2_new(&gpu, &g, &x), &k2_new(&gpu, &g, &x)), 0, "K2 R2R n={n}");
    }
    let w = q4k_build(&gpu, 0xD1C0_0002, 1024, 2048);
    let (a1, a2) = k0_run(&gpu, &w);
    let (b1, b2) = k0_run(&gpu, &w);
    assert_eq!(f32_mism(&a1, &b1) + f32_mism(&a2, &b2), 0, "K0 R2R");
    println!("dk1k_r2r: K1 {} shapes, K2 {} sizes, K0 1024-merge: 2 runs bit-exact", K1_SHAPES.len(), K2_SIZES.len());
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
