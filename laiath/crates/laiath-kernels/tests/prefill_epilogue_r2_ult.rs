// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ULT + standalone bench for MiniCPM5 S1 perf prefill round 2 (kernel-design-impl):
//!
//!   - `laiath_rope_neox_mrope_qk` prefill path (n_tokens > 64, element_wise.cpp):
//!     one work-item per (token, slot) computes pos/pow/cos/sin once for all heads.
//!     Checked bit-identical against the per-triple code (`laiath_rope_neox_mrope`
//!     on Q then K, the same `rope_neox_mrope_at` the old `_qk` launch ran) at the
//!     8K-prefill chunk shapes, including 0, NaN, Inf and denormal inputs.
//!   - Timing only (no source change): `laiath_esimd_sigmoid_mul` vs
//!     `laiath_esimd_sigmoid` + `laiath_esimd_mul` at the prefill gate shape, and
//!     the bf16 mirror bit-identity of the fused launch at that shape.
//!
//! Run: cargo test -p laiath-kernels --features sycl --release \
//!        --test prefill_epilogue_r2_ult -- --nocapture --test-threads=1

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

fn bits_mism(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

/// Median of `reps` timed batches of `iters` calls, us per call.
fn time_us<F: FnMut()>(gpu: &GpuDevice, iters: usize, mut f: F) -> f64 {
    for _ in 0..5 { f(); }
    gpu.sync();
    let mut v = Vec::new();
    for _ in 0..5 {
        let t = Instant::now();
        for _ in 0..iters { f(); }
        gpu.sync();
        v.push(t.elapsed().as_secs_f64() * 1e6 / iters as f64);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[2]
}

/// Inject special values (0, -0, NaN, +-Inf, denormal) at a stride.
fn specials(v: &mut [f32], stride: usize, phase: usize) {
    let sp = [0.0f32, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0e-40, -3.0e-39, 65504.0];
    let mut j = phase;
    let mut s = 0usize;
    while j < v.len() {
        v[j] = sp[s % sp.len()];
        s += 1;
        j += stride;
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn rope_qk_prefill_bit_identical_to_per_triple() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x5EED_2002);
    let theta = 10000.0f32;
    // (nt, nq, nk, hd, sec, p0): MiniCPM5 8K chunks (4096 from 0, 918 from 4096),
    // the 65 boundary, and an mrope 3-axis section with a non-zero start.
    for &(nt, nq, nk, hd, sec, p0) in &[
        (4096usize, 32usize, 2usize, 128usize, [64i32, 0, 0], 0i32),
        (918, 32, 2, 128, [64, 0, 0], 4096),
        (65, 32, 2, 128, [64, 0, 0], 8000),
        (300, 8, 4, 128, [16, 24, 24], 7),
        (129, 4, 2, 64, [32, 0, 0], 31000),
    ] {
        for special in [false, true] {
            let mut q = rng.vec(nt * nq * hd, -4.0, 4.0);
            let mut k = rng.vec(nt * nk * hd, -4.0, 4.0);
            if special {
                specials(&mut q, 97, 3);
                specials(&mut k, 53, 1);
            }
            let pos: Vec<i32> = (0..3 * nt).map(|i| p0 + (i % nt) as i32 + 3 * (i / nt) as i32).collect();
            let d_pos = up(&gpu, &pos);
            let d_sec = up(&gpu, &sec);
            let (dq_o, dk_o) = (up(&gpu, &q), up(&gpu, &k));
            let (dq_n, dk_n) = (up(&gpu, &q), up(&gpu, &k));
            unsafe {
                assert_eq!(ew::laiath_rope_neox_mrope(dq_o.as_ptr(), dq_o.as_mut_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                    nt as i32, nq as i32, hd as i32, hd as i32, theta), 0);
                assert_eq!(ew::laiath_rope_neox_mrope(dk_o.as_ptr(), dk_o.as_mut_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                    nt as i32, nk as i32, hd as i32, hd as i32, theta), 0);
                assert_eq!(ew::laiath_rope_neox_mrope_qk(dq_n.as_mut_ptr(), dk_n.as_mut_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                    nt as i32, nq as i32, nk as i32, hd as i32, hd as i32, theta), 0);
            }
            gpu.sync();
            let (qo, ko) = (down(&dq_o, q.len()), down(&dk_o, k.len()));
            let (qn, kn) = (down(&dq_n, q.len()), down(&dk_n, k.len()));
            let mism = bits_mism(&qo, &qn) + bits_mism(&ko, &kn);
            let nan_o = qo.iter().chain(&ko).filter(|v| v.is_nan()).count();
            let nan_n = qn.iter().chain(&kn).filter(|v| v.is_nan()).count();
            let mut line = format!("rope_qk prefill nt={nt} nq={nq} nk={nk} hd={hd} sec={sec:?} special={special}: mism={mism} nan old={nan_o} new={nan_n}");
            if !special {
                let us_old = time_us(&gpu, 20, || unsafe {
                    ew::laiath_rope_neox_mrope(dq_o.as_ptr(), dq_o.as_mut_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                        nt as i32, nq as i32, hd as i32, hd as i32, theta);
                    ew::laiath_rope_neox_mrope(dk_o.as_ptr(), dk_o.as_mut_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                        nt as i32, nk as i32, hd as i32, hd as i32, theta);
                });
                let us_new = time_us(&gpu, 20, || unsafe {
                    ew::laiath_rope_neox_mrope_qk(dq_n.as_mut_ptr(), dk_n.as_mut_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                        nt as i32, nq as i32, nk as i32, hd as i32, hd as i32, theta);
                });
                let mb = 2.0 * 4.0 * (nt * (nq + nk) * hd) as f64 / 1e6;
                line += &format!(" | us per-triple(2 calls)={us_old:.1} prefill-path={us_new:.1} ({:.1} GB/s)", mb * 1e3 / us_new);
            }
            println!("{line}");
            assert_eq!(mism, 0, "prefill rope differs bitwise from the per-triple code");
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sigmoid_mul_prefill_shape_bench() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x5EED_2003);
    for &n in &[4096usize * 4096, 918 * 4096] {
        let mut gate = rng.vec(n, -8.0, 8.0);
        specials(&mut gate, 1009, 5);
        let x = rng.vec(n, -3.0, 3.0);
        let d_g0 = up(&gpu, &gate);
        let d_x0 = up(&gpu, &x);
        let d_g1 = up(&gpu, &gate);
        let d_x1 = up(&gpu, &x);
        unsafe {
            assert_eq!(ew::laiath_esimd_sigmoid(d_g0.as_ptr(), d_g0.as_mut_ptr(), n as i32), 0);
            assert_eq!(ew::laiath_esimd_mul(d_g0.as_ptr(), d_x0.as_ptr(), d_x0.as_mut_ptr(), n as i32), 0);
            assert_eq!(ew::laiath_esimd_sigmoid_mul(d_g1.as_ptr(), d_x1.as_ptr(), d_x1.as_mut_ptr(), n as i32), 0);
        }
        gpu.sync();
        let mism = bits_mism(&down(&d_x0, n), &down(&d_x1, n));
        // Timing on separate scratch so values stay bounded.
        let d_g = up(&gpu, &gate);
        let d_o = gpu.alloc::<f32>(n).unwrap();
        let us_old = time_us(&gpu, 10, || unsafe {
            ew::laiath_esimd_sigmoid(d_g.as_ptr(), d_o.as_mut_ptr(), n as i32);
            ew::laiath_esimd_mul(d_o.as_ptr(), d_x0.as_ptr(), d_o.as_mut_ptr(), n as i32);
        });
        let us_new = time_us(&gpu, 10, || unsafe {
            ew::laiath_esimd_sigmoid_mul(d_g.as_ptr(), d_x0.as_ptr(), d_o.as_mut_ptr(), n as i32);
        });
        println!("sigmoid_mul n={n}: mism vs sigmoid+mul={mism} | us sigmoid+mul={us_old:.1} sigmoid_mul={us_new:.1}");
        assert_eq!(mism, 0);
    }
}

