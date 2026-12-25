// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ULT for the three decode small-kernel fusions (MiniCPM5 perf round 5):
//!
//!   - `laiath_moe_weighted_sum_f32_m` (element_wise.cpp): replaces
//!     `laiath_zero` + k x `laiath_scaled_add` (host weights) + shared
//!     `laiath_scaled_add(1.0)` + `laiath_esimd_f32_to_bf16_copy`.
//!   - `laiath_rope_neox_mrope_qk` (element_wise.cpp): replaces
//!     `laiath_rope_neox_mrope(Q)` + `laiath_rope_neox_mrope(K)`.
//!   - `laiath_esimd_sigmoid_mul` (esimd_elementwise.cpp): replaces
//!     `laiath_esimd_sigmoid(gate, gate)` + `laiath_esimd_mul(gate, x, x)`.
//!
//! Each test checks, over several shapes: bit-identity with the old launch
//! sequence, error vs a CPU f64 oracle, rc=-4 on bad arguments, and prints
//! us/call of the old sequence and the fused launch.
//!
//! Run: cargo test -p laiath-kernels --features sycl --release \
//!        --test decode_small_fusion_ult -- --nocapture --test-threads=1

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

fn bits_eq(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn max_err(a: &[f32], oracle: &[f64]) -> f64 {
    a.iter().zip(oracle).map(|(&x, &o)| (x as f64 - o).abs()).fold(0.0, f64::max)
}

fn time_us<F: FnMut()>(gpu: &GpuDevice, iters: usize, mut f: F) -> f64 {
    for _ in 0..10 { f(); }
    gpu.sync();
    let t = Instant::now();
    for _ in 0..iters { f(); }
    gpu.sync();
    t.elapsed().as_secs_f64() * 1e6 / iters as f64
}

// ---------------------------------------------------------------------------
// laiath_moe_weighted_sum_f32_m
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn moe_weighted_sum_matches_scaled_add_sequence() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x5EED_0001);
    for &(m, k, n) in &[(1usize, 16usize, 2048usize), (3, 16, 2048), (32, 16, 2048), (2, 8, 1001), (1, 1, 7)] {
        let src = rng.vec(m * k * n, -1.0, 1.0);
        let mut w = rng.vec(m * k, 0.0, 1.0);
        for t in 0..m {
            let s: f32 = w[t * k..(t + 1) * k].iter().sum();
            for j in 0..k { w[t * k + j] /= s; }
        }
        let add = rng.vec(m * n, -0.5, 0.5);
        let d_src = up(&gpu, &src);
        let d_w = up(&gpu, &w);
        let d_add = up(&gpu, &add);
        let d_old = gpu.alloc::<f32>(m * n).unwrap();
        let d_old_bf = gpu.alloc::<u16>(m * n).unwrap();
        let d_new = gpu.alloc::<f32>(m * n).unwrap();
        let d_new_bf = gpu.alloc::<u16>(m * n).unwrap();

        let old_seq = || unsafe {
            assert_eq!(ew::laiath_zero(d_old.as_mut_ptr(), (m * n) as i32), 0);
            for t in 0..m {
                for j in 0..k {
                    assert_eq!(ew::laiath_scaled_add(
                        d_old.as_mut_ptr().add(t * n), d_src.as_ptr().add((t * k + j) * n),
                        w[t * k + j], n as i32), 0);
                }
            }
            assert_eq!(ew::laiath_scaled_add(d_old.as_mut_ptr(), d_add.as_ptr(), 1.0, (m * n) as i32), 0);
            assert_eq!(ew::laiath_esimd_f32_to_bf16_copy(d_old.as_ptr(), d_old_bf.as_mut_ptr(), (m * n) as i32), 0);
        };
        let new_call = || unsafe {
            assert_eq!(ew::laiath_moe_weighted_sum_f32_m(
                d_src.as_ptr(), d_w.as_ptr(), d_add.as_ptr(), d_new.as_mut_ptr(), d_new_bf.as_mut_ptr(),
                m as i32, k as i32, n as i32), 0);
        };
        old_seq();
        new_call();
        gpu.sync();
        let old = down(&d_old, m * n);
        let new = down(&d_new, m * n);
        let old_bf = down(&d_old_bf, m * n);
        let new_bf = down(&d_new_bf, m * n);

        let oracle: Vec<f64> = (0..m * n).map(|g| {
            let (t, i) = (g / n, g % n);
            let mut a = 0.0f64;
            for j in 0..k { a += w[t * k + j] as f64 * src[(t * k + j) * n + i] as f64; }
            a + add[g] as f64
        }).collect();
        let (e_old, e_new) = (max_err(&old, &oracle), max_err(&new, &oracle));
        let mism = bits_eq(&old, &new);
        let bf_mism = old_bf.iter().zip(&new_bf).filter(|(a, b)| a != b).count();

        // Null add / null bf16 variant: accum only.
        let d_new2 = gpu.alloc::<f32>(m * n).unwrap();
        unsafe {
            assert_eq!(ew::laiath_moe_weighted_sum_f32_m(
                d_src.as_ptr(), d_w.as_ptr(), std::ptr::null(), d_new2.as_mut_ptr(), std::ptr::null_mut(),
                m as i32, k as i32, n as i32), 0);
        }
        gpu.sync();
        let new2 = down(&d_new2, m * n);
        let oracle2: Vec<f64> = oracle.iter().zip(&add).map(|(o, &a)| o - a as f64).collect();
        let e_new2 = max_err(&new2, &oracle2);

        let us_old = time_us(&gpu, 50, || old_seq());
        let us_new = time_us(&gpu, 200, || new_call());
        println!("moe_wsum m={m} k={k} n={n}: f32 mism={mism} bf16 mism={bf_mism} err old={e_old:.3e} new={e_new:.3e} noadd={e_new2:.3e} | us old-seq={us_old:.1} fused={us_new:.1}");
        assert_eq!(mism, 0, "fused f32 differs from zero+scaled_add sequence");
        assert_eq!(bf_mism, 0, "fused bf16 mirror differs from f32_to_bf16_copy");
        assert!(e_new <= e_old, "fused error {e_new} worse than old {e_old}");
        assert!(e_new2 < 1e-5, "no-add variant error {e_new2}");
    }
    // Bad arguments.
    let d = gpu.alloc::<f32>(64).unwrap();
    unsafe {
        let (p, mp) = (d.as_ptr(), d.as_mut_ptr());
        assert_eq!(ew::laiath_moe_weighted_sum_f32_m(p, p, p, mp, std::ptr::null_mut(), 0, 1, 1), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_f32_m(p, p, p, mp, std::ptr::null_mut(), 1, 0, 1), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_f32_m(p, p, p, mp, std::ptr::null_mut(), 1, 1, -3), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_f32_m(std::ptr::null(), p, p, mp, std::ptr::null_mut(), 1, 1, 1), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_f32_m(p, std::ptr::null(), p, mp, std::ptr::null_mut(), 1, 1, 1), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_f32_m(p, p, p, std::ptr::null_mut(), std::ptr::null_mut(), 1, 1, 1), -4);
    }
}

// ---------------------------------------------------------------------------
// laiath_rope_neox_mrope_qk
// ---------------------------------------------------------------------------

fn mrope_axis_of_slot(i: usize, sec: &[i32; 3]) -> usize {
    let mut count = [0i32; 3];
    let mut axis = 0usize;
    for s in 0..=i {
        axis = s % 3;
        if count[axis] == sec[axis] {
            for kk in 1..3 {
                let a2 = (axis + kk) % 3;
                if count[a2] < sec[a2] { axis = a2; break; }
            }
        }
        count[axis] += 1;
    }
    axis
}

#[allow(clippy::too_many_arguments)]
fn rope_oracle(x: &[f32], pos: &[i32], sec: &[i32; 3], nt: usize, nh: usize, hd: usize, nr: usize, theta: f32) -> Vec<f64> {
    let half = nr / 2;
    let mut out: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    for t in 0..nt {
        for h in 0..nh {
            let base = (t * nh + h) * hd;
            for i in 0..half {
                let p = pos[mrope_axis_of_slot(i, sec) * nt + t] as f64;
                let f = p * (theta as f64).powf(-2.0 * i as f64 / nr as f64);
                let (x0, x1) = (x[base + i] as f64, x[base + i + half] as f64);
                out[base + i] = x0 * f.cos() - x1 * f.sin();
                out[base + i + half] = x0 * f.sin() + x1 * f.cos();
            }
        }
    }
    out
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn rope_qk_matches_two_rope_calls() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x5EED_0002);
    let theta = 10000.0f32;
    for &(nt, nq, nk, hd, nr, sec, p0) in &[
        (1usize, 32usize, 2usize, 128usize, 128usize, [64i32, 0, 0], 8191i32),
        (7, 32, 2, 128, 128, [64, 0, 0], 100),
        (3, 8, 4, 128, 128, [16, 24, 24], 5),
        (2, 4, 2, 128, 64, [32, 0, 0], 33),
    ] {
        let q = rng.vec(nt * nq * hd, -2.0, 2.0);
        let k = rng.vec(nt * nk * hd, -2.0, 2.0);
        let pos: Vec<i32> = (0..3 * nt).map(|i| p0 + (i % nt) as i32 + (i / nt) as i32).collect();
        let d_pos = up(&gpu, &pos);
        let d_sec = up(&gpu, &sec);
        let (dq_o, dk_o) = (up(&gpu, &q), up(&gpu, &k));
        let (dq_n, dk_n) = (up(&gpu, &q), up(&gpu, &k));
        unsafe {
            assert_eq!(ew::laiath_rope_neox_mrope(dq_o.as_ptr(), dq_o.as_mut_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                nt as i32, nq as i32, hd as i32, nr as i32, theta), 0);
            assert_eq!(ew::laiath_rope_neox_mrope(dk_o.as_ptr(), dk_o.as_mut_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                nt as i32, nk as i32, hd as i32, nr as i32, theta), 0);
            assert_eq!(ew::laiath_rope_neox_mrope_qk(dq_n.as_mut_ptr(), dk_n.as_mut_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                nt as i32, nq as i32, nk as i32, hd as i32, nr as i32, theta), 0);
        }
        gpu.sync();
        let (qo, ko) = (down(&dq_o, q.len()), down(&dk_o, k.len()));
        let (qn, kn) = (down(&dq_n, q.len()), down(&dk_n, k.len()));
        let mism = bits_eq(&qo, &qn) + bits_eq(&ko, &kn);
        let eq = max_err(&qn, &rope_oracle(&q, &pos, &sec, nt, nq, hd, nr, theta));
        let ek = max_err(&kn, &rope_oracle(&k, &pos, &sec, nt, nk, hd, nr, theta));
        // Timing on the same buffers (in place, values drift; timing only).
        let us_old = time_us(&gpu, 200, || unsafe {
            ew::laiath_rope_neox_mrope(dq_o.as_ptr(), dq_o.as_mut_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                nt as i32, nq as i32, hd as i32, nr as i32, theta);
            ew::laiath_rope_neox_mrope(dk_o.as_ptr(), dk_o.as_mut_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                nt as i32, nk as i32, hd as i32, nr as i32, theta);
        });
        let us_new = time_us(&gpu, 200, || unsafe {
            ew::laiath_rope_neox_mrope_qk(dq_n.as_mut_ptr(), dk_n.as_mut_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                nt as i32, nq as i32, nk as i32, hd as i32, nr as i32, theta);
        });
        println!("rope_qk nt={nt} nq={nq} nk={nk} hd={hd} nr={nr} sec={sec:?}: mism={mism} err q={eq:.3e} k={ek:.3e} | us two-calls={us_old:.1} fused={us_new:.1}");
        assert_eq!(mism, 0, "fused rope differs from two rope calls");
        // f32 sin/cos/pow at position up to ~8K: absolute error bound vs f64.
        assert!(eq < 5e-3 && ek < 5e-3, "rope error vs f64 oracle too large q={eq} k={ek}");
    }
    let d = gpu.alloc::<f32>(256).unwrap();
    let di = gpu.alloc::<i32>(8).unwrap();
    unsafe {
        let (f, i) = (d.as_mut_ptr(), di.as_ptr());
        assert_eq!(ew::laiath_rope_neox_mrope_qk(f, f, i, i, 0, 1, 1, 2, 2, 1e4), -4);
        assert_eq!(ew::laiath_rope_neox_mrope_qk(f, f, i, i, 1, 0, 1, 2, 2, 1e4), -4);
        assert_eq!(ew::laiath_rope_neox_mrope_qk(f, f, i, i, 1, 1, 0, 2, 2, 1e4), -4);
        assert_eq!(ew::laiath_rope_neox_mrope_qk(f, f, i, i, 1, 1, 1, 4, 3, 1e4), -4);
        assert_eq!(ew::laiath_rope_neox_mrope_qk(f, f, i, i, 1, 1, 1, 4, 8, 1e4), -4);
        assert_eq!(ew::laiath_rope_neox_mrope_qk(std::ptr::null_mut(), f, i, i, 1, 1, 1, 2, 2, 1e4), -4);
        assert_eq!(ew::laiath_rope_neox_mrope_qk(f, f, std::ptr::null(), i, 1, 1, 1, 2, 2, 1e4), -4);
    }
}

// ---------------------------------------------------------------------------
// laiath_esimd_sigmoid_mul
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sigmoid_mul_matches_sigmoid_then_mul() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x5EED_0003);
    for &n in &[4096usize, 4096 * 7, 4099, 63, 1] {
        let g = rng.vec(n, -8.0, 8.0);
        let x = rng.vec(n, -3.0, 3.0);
        let (dg_o, dx_o) = (up(&gpu, &g), up(&gpu, &x));
        let (dg_n, dx_n) = (up(&gpu, &g), up(&gpu, &x));
        unsafe {
            assert_eq!(ew::laiath_esimd_sigmoid(dg_o.as_ptr(), dg_o.as_mut_ptr(), n as i32), 0);
            assert_eq!(ew::laiath_esimd_mul(dg_o.as_ptr(), dx_o.as_ptr(), dx_o.as_mut_ptr(), n as i32), 0);
            assert_eq!(ew::laiath_esimd_sigmoid_mul(dg_n.as_ptr(), dx_n.as_ptr(), dx_n.as_mut_ptr(), n as i32), 0);
        }
        gpu.sync();
        let (xo, xn, gn) = (down(&dx_o, n), down(&dx_n, n), down(&dg_n, n));
        let mism = bits_eq(&xo, &xn);
        let oracle: Vec<f64> = g.iter().zip(&x).map(|(&a, &b)| b as f64 / (1.0 + (-(a as f64)).exp())).collect();
        let (e_old, e_new) = (max_err(&xo, &oracle), max_err(&xn, &oracle));
        // Old path in a fresh pair each iteration is not needed for timing.
        let us_old = time_us(&gpu, 200, || unsafe {
            ew::laiath_esimd_sigmoid(dg_o.as_ptr(), dg_o.as_mut_ptr(), n as i32);
            ew::laiath_esimd_mul(dg_o.as_ptr(), dx_o.as_ptr(), dx_o.as_mut_ptr(), n as i32);
        });
        let us_new = time_us(&gpu, 200, || unsafe {
            ew::laiath_esimd_sigmoid_mul(dg_n.as_ptr(), dx_n.as_ptr(), dx_n.as_mut_ptr(), n as i32);
        });
        println!("sigmoid_mul n={n}: mism={mism} err old={e_old:.3e} new={e_new:.3e} | us two-calls={us_old:.1} fused={us_new:.1}");
        assert_eq!(mism, 0, "fused sigmoid*mul differs from sigmoid then mul");
        assert!(gn.iter().zip(&g).all(|(a, b)| a.to_bits() == b.to_bits()), "gate was overwritten");
        assert!(e_new <= e_old && e_new < 1e-5, "sigmoid_mul error {e_new} (old {e_old})");
    }
    let d = gpu.alloc::<f32>(64).unwrap();
    unsafe {
        let (p, mp) = (d.as_ptr(), d.as_mut_ptr());
        assert_eq!(ew::laiath_esimd_sigmoid_mul(p, p, mp, 0), -4);
        assert_eq!(ew::laiath_esimd_sigmoid_mul(std::ptr::null(), p, mp, 8), -4);
        assert_eq!(ew::laiath_esimd_sigmoid_mul(p, std::ptr::null(), mp, 8), -4);
        assert_eq!(ew::laiath_esimd_sigmoid_mul(p, p, std::ptr::null_mut(), 8), -4);
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
