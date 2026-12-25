// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-PF5K ULT (MiniCPM5 prefill round P5b, plan 8.8 ranks 2 and 3):
//!
//!   - `laiath_matvec_f32_batched_tiled` (element_wise_int4.cpp): token x row tiled router
//!     matvec, must equal `laiath_matvec_f32_batched` bitwise for every (t, row).
//!   - `laiath_moe_weighted_sum_f32_m_rows` (element_wise.cpp): weighted sum reading src row
//!     `row_idx[t*k+j]`, must equal `laiath_moe_weighted_sum_f32_m` on the gathered rows
//!     bitwise (f32 and bf16 mirror).
//!
//! U1 `router_tiled_bitexact` prints `ROUTER-DIFF m=<m> ncols=<c> diff=<n>`;
//! U2 `wsum_rows_bitexact` prints `WSUM-ROWS-DIFF ...`;
//! U3 `pf5_timing` prints `PF5-WALL kernel=router ...` and `PF5-WALL kernel=wsum_rows ...`.
//! `inkling2_matvec_tiled_bitexact` prints `INK2-TILED-DIFF nrows=<r> ncols=<c> m=<m> diff=<n>` and `INK2-TILED-SHAPES n=90`.
//! `inkling2_mix_wsum_bitexact` prints `INK2-WSUM-DIFF ns=<k> m=<m> diff=<n>` and `INK2-WSUM-SHAPES n=24`.
//! `inkling2_fused_add_rms_bitexact` prints `INK2-FUSED-DIFF m=<m> sum=<n> norm=<n>` and `INK2-FUSED-SHAPES n=6`.
//!
//! Run: cargo test -p laiath-kernels --features sycl --release \
//!        --test pf5_router_wsum_ult -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant_q4_0 as dq;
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
    fn perm(&mut self, n: usize) -> Vec<i32> {
        let mut p: Vec<i32> = (0..n as i32).collect();
        for i in (1..n).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            p.swap(i, j);
        }
        p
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

fn bits_diff(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

/// Mean wall us of `iters` launches, each followed by a sync, after `warm` warm-up launches.
fn wall_us<F: FnMut()>(gpu: &GpuDevice, warm: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warm { f(); }
    gpu.sync();
    let mut tot = 0.0f64;
    for _ in 0..iters {
        let t = Instant::now();
        f();
        gpu.sync();
        tot += t.elapsed().as_secs_f64();
    }
    tot * 1e6 / iters as f64
}

const NROWS: usize = 160;

// ---------------------------------------------------------------------------
// U1: router bit identity
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn router_tiled_bitexact() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x5EED_9F51);
    let mut sensitivity_seen = 0usize;
    for &ncols in &[2048usize, 2048 + 16 - 3] {
        let w = rng.vec(NROWS * ncols, -1.0, 1.0);
        let dw = up(&gpu, &w);
        for &m in &[1usize, 3, 64, 486, 512, 2048, 4096] {
            let x = rng.vec(m * ncols, -1.0, 1.0);
            let dx = up(&gpu, &x);
            let d_old = gpu.alloc::<f32>(m * NROWS).unwrap();
            let d_new = gpu.alloc::<f32>(m * NROWS).unwrap();
            unsafe {
                assert_eq!(ew::laiath_matvec_f32_batched(dw.as_ptr(), dx.as_ptr(), d_old.as_mut_ptr(),
                    m as i32, NROWS as i32, ncols as i32), 0);
                assert_eq!(ew::laiath_matvec_f32_batched_tiled(dw.as_ptr(), dx.as_ptr(), d_new.as_mut_ptr(),
                    m as i32, NROWS as i32, ncols as i32), 0);
            }
            gpu.sync();
            let old = down(&d_old, m * NROWS);
            let new = down(&d_new, m * NROWS);
            let diff = bits_diff(&old, &new);
            // Sensitivity control: host sequential-order f32 sum over the first token(s).
            let tchk = m.min(4);
            let mut seq = vec![0.0f32; tchk * NROWS];
            for t in 0..tchk {
                for r in 0..NROWS {
                    let mut s = 0.0f32;
                    for j in 0..ncols { s += w[r * ncols + j] * x[t * ncols + j]; }
                    seq[t * NROWS + r] = s;
                }
            }
            let sens = bits_diff(&seq, &old[..tchk * NROWS]);
            sensitivity_seen += sens;
            println!("ROUTER-DIFF m={m} ncols={ncols} diff={diff} (sensitivity host-seq diff={sens}/{})", tchk * NROWS);
            assert_eq!(diff, 0, "tiled router differs from laiath_matvec_f32_batched at m={m} ncols={ncols}");
        }
    }
    assert!(sensitivity_seen >= 1, "sensitivity control: host sequential sum never differed; compare is blind");
    let d = gpu.alloc::<f32>(64).unwrap();
    unsafe {
        let (p, mp) = (d.as_ptr(), d.as_mut_ptr());
        assert_eq!(ew::laiath_matvec_f32_batched_tiled(p, p, mp, 0, 4, 4), -4);
        assert_eq!(ew::laiath_matvec_f32_batched_tiled(p, p, mp, 1, 0, 4), -4);
        assert_eq!(ew::laiath_matvec_f32_batched_tiled(p, p, mp, 1, 4, -1), -4);
        assert_eq!(ew::laiath_matvec_f32_batched_tiled(std::ptr::null(), p, mp, 1, 4, 4), -4);
        assert_eq!(ew::laiath_matvec_f32_batched_tiled(p, std::ptr::null(), mp, 1, 4, 4), -4);
        assert_eq!(ew::laiath_matvec_f32_batched_tiled(p, p, std::ptr::null_mut(), 1, 4, 4), -4);
    }
}

// ---------------------------------------------------------------------------
// Inkling2 shapes: tiled == untiled bitwise (WP-PERF-R4)
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn inkling2_matvec_tiled_bitexact() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x1AC2_7ED4);
    let mut sensitivity_seen = 0usize;
    let mut shapes = 0usize;
    for &nrows in &[1usize, 24, 32, 64, 128, 2304] {
        for &ncols in &[64usize, 2304, 4608] {
            let w = rng.vec(nrows * ncols, -1.0, 1.0);
            let dw = up(&gpu, &w);
            for &m in &[8usize, 13, 259, 290, 512] {
                let x = rng.vec(m * ncols, -1.0, 1.0);
                let dx = up(&gpu, &x);
                let d_old = gpu.alloc::<f32>(m * nrows).unwrap();
                let d_new = gpu.alloc::<f32>(m * nrows).unwrap();
                unsafe {
                    assert_eq!(ew::laiath_matvec_f32_batched(dw.as_ptr(), dx.as_ptr(), d_old.as_mut_ptr(),
                        m as i32, nrows as i32, ncols as i32), 0);
                    assert_eq!(ew::laiath_matvec_f32_batched_tiled(dw.as_ptr(), dx.as_ptr(), d_new.as_mut_ptr(),
                        m as i32, nrows as i32, ncols as i32), 0);
                }
                gpu.sync();
                let old = down(&d_old, m * nrows);
                let new = down(&d_new, m * nrows);
                let diff = bits_diff(&old, &new);
                let tchk = m.min(4);
                let mut seq = vec![0.0f32; tchk * nrows];
                for t in 0..tchk {
                    for r in 0..nrows {
                        let mut s = 0.0f32;
                        for j in 0..ncols { s += w[r * ncols + j] * x[t * ncols + j]; }
                        seq[t * nrows + r] = s;
                    }
                }
                sensitivity_seen += bits_diff(&seq, &old[..tchk * nrows]);
                println!("INK2-TILED-DIFF nrows={nrows} ncols={ncols} m={m} diff={diff}");
                assert_eq!(diff, 0, "tiled differs from untiled at nrows={nrows} ncols={ncols} m={m}");
                shapes += 1;
            }
        }
    }
    assert!(sensitivity_seen >= 1, "sensitivity control: host sequential sum never differed; compare is blind");
    println!("INK2-TILED-SHAPES n={shapes}");
    assert_eq!(shapes, 90);
}

// ---------------------------------------------------------------------------
// S2 perf round 2 (commit 4a0bc9a1a): edge shapes of the ncols64 / lanepartial bodies of
// laiath_matvec_f32_batched_tiled, each bitwise vs laiath_matvec_f32_batched.
// Prints `R2-EDGE-DIFF case=<c> path=<p> nrows=<r> ncols=<c> m=<m> woff=<f> xoff=<f> ooff=<f>
// diff=<n> canary=<n>` and `R2-EDGE-SHAPES n=<k>`.
// ---------------------------------------------------------------------------

/// Host copy of the body gates in element_wise_int4.cpp (ncols64_ok / lanepartial_ok): the path the
/// shape and the actual pointers select. Used to assert each case reaches the body it targets.
fn r2_path(w: usize, x: usize, o: usize, m: usize, nrows: usize, ncols: usize) -> &'static str {
    let nc64 = ncols == 64 && (16..=512).contains(&m) && (16..=2304).contains(&nrows) && nrows % 4 == 0
        && w % 64 == 0 && x % 16 == 0 && o % 16 == 0
        && nrows.div_ceil(16) * m.div_ceil(8) >= 768;
    let lp = (8..=512).contains(&m) && (1..=160).contains(&nrows) && (1024..=4608).contains(&ncols)
        && ncols % 16 == 0 && w % 16 == 0 && x % 16 == 0;
    if nc64 { "ncols64" } else if lp { if nrows < 8 { "lp_rt1" } else { "lp_rt8" } } else if m >= 8 { "old8x8" } else { "old1x4" }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn matvec_tiled_r2_edges_bitexact() {
    const PAD: usize = 32; // floats of canary before and after every operand region
    const CANARY: u32 = 0x7FA5_A5A5;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x4A0B_C9A1);
    // (case, nrows, ncols, m list, weight / input / output offsets in floats, expected path)
    let cases: &[(&str, usize, usize, &[usize], usize, usize, usize, &str)] = &[
        // ncols64 partial tile: nrows % 16 in {4, 8, 12} -> last row block uses the guarded scalar stores.
        ("nc64_partial4", 2292, 64, &[64, 259, 512], 0, 0, 0, "ncols64"),
        ("nc64_partial8", 2296, 64, &[64, 259], 0, 0, 0, "ncols64"),
        ("nc64_partial12", 2300, 64, &[259, 512], 0, 0, 0, "ncols64"),
        ("nc64_partial4_1540", 1540, 64, &[64, 290], 0, 0, 0, "ncols64"),
        // ncols64 with 64 B-aligned sub-buffer offsets (weight +16 floats, input / output +4) stays on the body.
        ("nc64_offset_aligned", 2304, 64, &[259], 16, 4, 4, "ncols64"),
        // lanepartial KB=1 tail: ncols % 64 in {16, 48}.
        ("lp_tail16_1040", 160, 1040, &[8, 13, 259], 0, 0, 0, "lp_rt8"),
        ("lp_tail16_2320", 24, 2320, &[13, 290], 0, 0, 0, "lp_rt8"),
        ("lp_tail48_1072", 3, 1072, &[8, 259], 0, 0, 0, "lp_rt1"),
        // lanepartial RT=8 row clamp: nrows % 8 != 0.
        ("lp_rowclamp_100", 100, 2304, &[8, 13, 290], 0, 0, 0, "lp_rt8"),
        ("lp_rowclamp_157", 157, 2320, &[13, 512], 0, 0, 0, "lp_rt8"),
        ("lp_rowclamp_9", 9, 2048, &[8, 259], 0, 0, 0, "lp_rt8"),
        ("lp_rt1_5", 5, 2304, &[13, 290], 0, 0, 0, "lp_rt1"),
        // lanepartial with 16 B-aligned offsets (weight +4, input +4, output +1) stays on the body.
        ("lp_offset_aligned", 160, 2048, &[290], 4, 4, 1, "lp_rt8"),
        // Misaligned / offset pointers -> fallback to the old <8,8> body.
        ("nc64_w_plus1", 2304, 64, &[259], 1, 0, 0, "old8x8"),
        ("nc64_w_plus4", 2304, 64, &[259], 4, 0, 0, "old8x8"),
        ("nc64_x_plus1", 2304, 64, &[259], 0, 1, 0, "old8x8"),
        ("nc64_o_plus1", 2304, 64, &[259], 0, 0, 1, "old8x8"),
        ("lp_w_plus1", 160, 2048, &[290], 1, 0, 0, "old8x8"),
        ("lp_x_plus1", 160, 2048, &[290], 0, 1, 0, "old8x8"),
        // Shape fallbacks next to the gates: M in 8..15 with ncols 64, M > 512, ncols % 16 != 0.
        ("nc64_m13", 2304, 64, &[13], 0, 0, 0, "old8x8"),
        ("lp_m513", 160, 2048, &[513], 0, 0, 0, "old8x8"),
        ("lp_ncols_odd", 64, 2056 - 3, &[290], 0, 0, 0, "old8x8"),
    ];
    let mut shapes = 0usize;
    let mut sensitivity_seen = 0usize;
    for &(case, nrows, ncols, ms, woff, xoff, ooff, want_path) in cases {
        let w = rng.vec(nrows * ncols, -1.0, 1.0);
        let dw_ref = up(&gpu, &w);
        let mut wpad = vec![0.0f32; PAD + nrows * ncols + PAD];
        wpad[PAD + woff..PAD + woff + nrows * ncols].copy_from_slice(&w);
        let dw = up(&gpu, &wpad);
        for &m in ms {
            let x = rng.vec(m * ncols, -1.0, 1.0);
            let dx_ref = up(&gpu, &x);
            let mut xpad = vec![0.0f32; PAD + m * ncols + PAD];
            xpad[PAD + xoff..PAD + xoff + m * ncols].copy_from_slice(&x);
            let dx = up(&gpu, &xpad);
            let n_out = m * nrows;
            let d_ref = gpu.alloc::<f32>(n_out).unwrap();
            let opad = vec![f32::from_bits(CANARY); PAD + n_out + PAD];
            let d_new = up(&gpu, &opad);
            let (wp, xp, op) = unsafe {
                (dw.as_ptr().add(PAD + woff), dx.as_ptr().add(PAD + xoff), d_new.as_mut_ptr().add(PAD + ooff))
            };
            let path = r2_path(wp as usize, xp as usize, op as usize, m, nrows, ncols);
            unsafe {
                assert_eq!(ew::laiath_matvec_f32_batched(dw_ref.as_ptr(), dx_ref.as_ptr(), d_ref.as_mut_ptr(),
                    m as i32, nrows as i32, ncols as i32), 0);
                assert_eq!(ew::laiath_matvec_f32_batched_tiled(wp, xp, op, m as i32, nrows as i32, ncols as i32), 0);
            }
            gpu.sync();
            let refv = down(&d_ref, n_out);
            let all = down(&d_new, PAD + n_out + PAD);
            let newv = &all[PAD + ooff..PAD + ooff + n_out];
            let diff = bits_diff(&refv, newv);
            // Every float outside [PAD + ooff, PAD + ooff + n_out) must still hold the canary (no OOB write).
            let canary = all.iter().enumerate()
                .filter(|(i, v)| (*i < PAD + ooff || *i >= PAD + ooff + n_out) && v.to_bits() != CANARY)
                .count();
            let tchk = m.min(2);
            let mut seq = vec![0.0f32; tchk * nrows];
            for t in 0..tchk {
                for r in 0..nrows {
                    let mut s = 0.0f32;
                    for j in 0..ncols { s += w[r * ncols + j] * x[t * ncols + j]; }
                    seq[t * nrows + r] = s;
                }
            }
            sensitivity_seen += bits_diff(&seq, &refv[..tchk * nrows]);
            println!("R2-EDGE-DIFF case={case} path={path} nrows={nrows} ncols={ncols} m={m} woff={woff} xoff={xoff} ooff={ooff} diff={diff} canary={canary}");
            assert_eq!(path, want_path, "case {case} m={m}: pointers/shape select {path}, case targets {want_path}");
            assert_eq!(diff, 0, "case {case} m={m}: tiled differs from untiled");
            assert_eq!(canary, 0, "case {case} m={m}: write outside the output region");
            shapes += 1;
        }
    }
    assert!(sensitivity_seen >= 1, "sensitivity control: host sequential sum never differed; compare is blind");
    println!("R2-EDGE-SHAPES n={shapes}");
}

// ---------------------------------------------------------------------------
// U2: weighted sum by row index bit identity
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn wsum_rows_bitexact() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x5EED_9F52);
    let (k, n) = (16usize, 2048usize);
    for &m in &[1usize, 64, 512, 2048] {
        let rows = m * k;
        let src = rng.vec(rows * n, -1.0, 1.0);
        let mut w = rng.vec(rows, 0.0, 1.0);
        for t in 0..m {
            let s: f32 = w[t * k..(t + 1) * k].iter().sum();
            for j in 0..k { w[t * k + j] /= s; }
        }
        let add = rng.vec(m * n, -0.5, 0.5);
        let idx = rng.perm(rows);
        // Host gather: gathered[r] = src[idx[r]].
        let mut gathered = vec![0.0f32; rows * n];
        for r in 0..rows {
            let s = idx[r] as usize;
            gathered[r * n..(r + 1) * n].copy_from_slice(&src[s * n..(s + 1) * n]);
        }
        let d_src = up(&gpu, &src);
        let d_gat = up(&gpu, &gathered);
        drop(gathered);
        let d_idx = up(&gpu, &idx);
        let d_w = up(&gpu, &w);
        let d_add = up(&gpu, &add);
        let d_old = gpu.alloc::<f32>(m * n).unwrap();
        let d_new = gpu.alloc::<f32>(m * n).unwrap();
        let d_old_bf = gpu.alloc::<u16>(m * n).unwrap();
        let d_new_bf = gpu.alloc::<u16>(m * n).unwrap();
        for &with_add in &[false, true] {
            for &with_bf in &[false, true] {
                let ap = if with_add { d_add.as_ptr() } else { std::ptr::null() };
                let (bo, bn) = if with_bf {
                    (d_old_bf.as_mut_ptr(), d_new_bf.as_mut_ptr())
                } else {
                    (std::ptr::null_mut(), std::ptr::null_mut())
                };
                unsafe {
                    assert_eq!(ew::laiath_moe_weighted_sum_f32_m(d_gat.as_ptr(), d_w.as_ptr(), ap,
                        d_old.as_mut_ptr(), bo, m as i32, k as i32, n as i32), 0);
                    assert_eq!(ew::laiath_moe_weighted_sum_f32_m_rows(d_src.as_ptr(), d_idx.as_ptr(), d_w.as_ptr(), ap,
                        d_new.as_mut_ptr(), bn, m as i32, k as i32, n as i32), 0);
                }
                gpu.sync();
                let diff = bits_diff(&down(&d_old, m * n), &down(&d_new, m * n));
                let bf_diff = if with_bf {
                    let (a, b) = (down(&d_old_bf, m * n), down(&d_new_bf, m * n));
                    a.iter().zip(&b).filter(|(x, y)| x != y).count()
                } else { 0 };
                println!("WSUM-ROWS-DIFF m={m} k={k} n={n} add={with_add} bf16={with_bf} diff={diff} bf16_diff={bf_diff}");
                assert_eq!(diff, 0, "wsum_rows f32 differs from gather + old entry");
                assert_eq!(bf_diff, 0, "wsum_rows bf16 mirror differs from gather + old entry");
            }
        }
    }
    let d = gpu.alloc::<f32>(64).unwrap();
    let di = gpu.alloc::<i32>(64).unwrap();
    unsafe {
        let (p, mp, ip) = (d.as_ptr(), d.as_mut_ptr(), di.as_ptr());
        let nb = std::ptr::null_mut();
        assert_eq!(ew::laiath_moe_weighted_sum_f32_m_rows(p, std::ptr::null(), p, p, mp, nb, 1, 1, 1), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_f32_m_rows(p, ip, p, p, mp, nb, 0, 1, 1), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_f32_m_rows(p, ip, p, p, mp, nb, 1, 0, 1), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_f32_m_rows(p, ip, p, p, mp, nb, 1, 1, -2), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_f32_m_rows(std::ptr::null(), ip, p, p, mp, nb, 1, 1, 1), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_f32_m_rows(p, ip, std::ptr::null(), p, mp, nb, 1, 1, 1), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_f32_m_rows(p, ip, p, p, std::ptr::null_mut(), nb, 1, 1, 1), -4);
        // WP-PERF-R10K: the bf16-src sibling keeps the same -4 checks.
        let bp = d.as_ptr() as *const u16;
        assert_eq!(ew::laiath_moe_weighted_sum_m_rows_bf16src(bp, std::ptr::null(), p, p, mp, nb, 1, 1, 1), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_m_rows_bf16src(bp, ip, p, p, mp, nb, 0, 1, 1), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_m_rows_bf16src(bp, ip, p, p, mp, nb, 1, 0, 1), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_m_rows_bf16src(bp, ip, p, p, mp, nb, 1, 1, -2), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_m_rows_bf16src(std::ptr::null(), ip, p, p, mp, nb, 1, 1, 1), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_m_rows_bf16src(bp, ip, std::ptr::null(), p, mp, nb, 1, 1, 1), -4);
        assert_eq!(ew::laiath_moe_weighted_sum_m_rows_bf16src(bp, ip, p, p, std::ptr::null_mut(), nb, 1, 1, 1), -4);
    }
}

// ---------------------------------------------------------------------------
// U3: speed at m=512
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn pf5_timing() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x5EED_9F53);
    let m = 512usize;
    // Router: nrows 160, ncols 2048.
    {
        let ncols = 2048usize;
        let dw = up(&gpu, &rng.vec(NROWS * ncols, -1.0, 1.0));
        let dx = up(&gpu, &rng.vec(m * ncols, -1.0, 1.0));
        let dout = gpu.alloc::<f32>(m * NROWS).unwrap();
        let old_us = wall_us(&gpu, 5, 10, || unsafe {
            assert_eq!(ew::laiath_matvec_f32_batched(dw.as_ptr(), dx.as_ptr(), dout.as_mut_ptr(),
                m as i32, NROWS as i32, ncols as i32), 0);
        });
        let new_us = wall_us(&gpu, 5, 10, || unsafe {
            assert_eq!(ew::laiath_matvec_f32_batched_tiled(dw.as_ptr(), dx.as_ptr(), dout.as_mut_ptr(),
                m as i32, NROWS as i32, ncols as i32), 0);
        });
        let ratio = old_us / new_us;
        println!("PF5-WALL kernel=router m={m} old_us={old_us:.1} new_us={new_us:.1} ratio={ratio:.2}");
        assert!(ratio >= 1.5, "router tiled ratio {ratio:.2} < 1.5 (WP-PF5K fallback floor)");
        if ratio < 3.0 {
            println!("PF5-WALL-SHORTFALL kernel=router ratio={ratio:.2} < 3 (lands per Acceptance fallback, >= 1.5)");
        }
    }
    // Weighted sum: k 16, n 2048; baseline = row gather (raw f32 copy as u16 pairs) + old entry.
    {
        let (k, n) = (16usize, 2048usize);
        let rows = m * k;
        let d_src = up(&gpu, &rng.vec(rows * n, -1.0, 1.0));
        let d_gat = gpu.alloc::<f32>(rows * n).unwrap();
        let d_idx = up(&gpu, &rng.perm(rows));
        let d_w = up(&gpu, &rng.vec(rows, 0.0, 0.125));
        let d_add = up(&gpu, &rng.vec(m * n, -0.5, 0.5));
        let d_out = gpu.alloc::<f32>(m * n).unwrap();
        let d_bf = gpu.alloc::<u16>(m * n).unwrap();
        let old_us = wall_us(&gpu, 5, 10, || unsafe {
            assert_eq!(dq::laiath_gather_rows_bf16(d_src.as_ptr() as *const u16, d_idx.as_ptr(),
                d_gat.as_mut_ptr() as *mut u16, rows as i32, (2 * n) as i32), 0);
            assert_eq!(ew::laiath_moe_weighted_sum_f32_m(d_gat.as_ptr(), d_w.as_ptr(), d_add.as_ptr(),
                d_out.as_mut_ptr(), d_bf.as_mut_ptr(), m as i32, k as i32, n as i32), 0);
        });
        let new_us = wall_us(&gpu, 5, 10, || unsafe {
            assert_eq!(ew::laiath_moe_weighted_sum_f32_m_rows(d_src.as_ptr(), d_idx.as_ptr(), d_w.as_ptr(),
                d_add.as_ptr(), d_out.as_mut_ptr(), d_bf.as_mut_ptr(), m as i32, k as i32, n as i32), 0);
        });
        let ratio = old_us / new_us;
        println!("PF5-WALL kernel=wsum_rows m={m} gather_plus_old_us={old_us:.1} rows_us={new_us:.1} ratio={ratio:.2}");
        assert!(ratio >= 1.3, "wsum_rows ratio {ratio:.2} < 1.3");
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}

// ---------------------------------------------------------------------------
// Inkling2 prefill mix: gathered weighted sum == zero + ns x scaled_add_ptr_m (WP-PERF-R9)
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn inkling2_mix_wsum_bitexact() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x9A17_C0DE);
    let (cap, n) = (512usize, 2304usize);
    let mut shapes = 0usize;
    for ns in 2usize..=5 {
        let src = rng.vec(ns * cap * n, -1.0, 1.0);
        let dsrc = up(&gpu, &src);
        for &m in &[1usize, 8, 13, 259, 290, 512] {
            let w = rng.vec(m * ns, 0.0, 1.0); // [m][ns]
            let mut wt = vec![0.0f32; ns * m]; // [ns][m]
            for t in 0..m {
                for j in 0..ns { wt[j * m + t] = w[t * ns + j]; }
            }
            let mut idx = vec![0i32; m * ns];
            for t in 0..m {
                for j in 0..ns { idx[t * ns + j] = (j * cap + t) as i32; }
            }
            let (dw, dwt, didx) = (up(&gpu, &w), up(&gpu, &wt), up(&gpu, &idx));
            let d_ref = gpu.alloc::<f32>(m * n).unwrap();
            let d_new = gpu.alloc::<f32>(m * n).unwrap();
            unsafe {
                assert_eq!(laiath_kernels::elementwise::laiath_zero(d_ref.as_mut_ptr(), (m * n) as i32), 0);
                for j in 0..ns {
                    assert_eq!(laiath_kernels::elementwise::laiath_scaled_add_ptr_m(
                        d_ref.as_mut_ptr(), dsrc.as_ptr().add(j * cap * n), dwt.as_ptr().add(j * m), m as i32, n as i32), 0);
                }
                assert_eq!(ew::laiath_moe_weighted_sum_f32_m_rows(dsrc.as_ptr(), didx.as_ptr(), dw.as_ptr(),
                    std::ptr::null(), d_new.as_mut_ptr(), std::ptr::null_mut(), m as i32, ns as i32, n as i32), 0);
            }
            gpu.sync();
            let (r, c) = (down(&d_ref, m * n), down(&d_new, m * n));
            let diff = bits_diff(&r, &c);
            println!("INK2-WSUM-DIFF ns={ns} m={m} diff={diff}");
            assert_eq!(diff, 0, "weighted sum differs at ns={ns} m={m}");
            // Blindness control: swapping the weights of states 0 and 1 in row 0 must change row 0.
            let mut w2 = w.clone();
            w2.swap(0, 1);
            let dw2 = up(&gpu, &w2);
            let d_ctl = gpu.alloc::<f32>(m * n).unwrap();
            unsafe {
                assert_eq!(ew::laiath_moe_weighted_sum_f32_m_rows(dsrc.as_ptr(), didx.as_ptr(), dw2.as_ptr(),
                    std::ptr::null(), d_ctl.as_mut_ptr(), std::ptr::null_mut(), m as i32, ns as i32, n as i32), 0);
            }
            gpu.sync();
            let ctl = down(&d_ctl, m * n);
            assert!(bits_diff(&r, &ctl) > 0, "blindness control: swapped weights left the sum unchanged (ns={ns} m={m})");
            shapes += 1;
        }
    }
    println!("INK2-WSUM-SHAPES n={shapes}");
    assert_eq!(shapes, 24);
}

// ---------------------------------------------------------------------------
// Inkling2 prefill residual: fused add + rms == add then rms_norm_mt (WP-PERF-R9)
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn inkling2_fused_add_rms_bitexact() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0xFA5E_D001);
    let ncols = 2304usize;
    let eps = 1e-6f32;
    let ones = up(&gpu, &vec![1.0f32; ncols]);
    let mut shapes = 0usize;
    for &m in &[1usize, 8, 13, 259, 290, 512] {
        let n = m * ncols;
        let h = rng.vec(n, -1.0, 1.0);
        let a = rng.vec(n, -1.0, 1.0);
        let (dh, da) = (up(&gpu, &h), up(&gpu, &a));
        let d_sum_ref = gpu.alloc::<f32>(n).unwrap();
        let d_norm_ref = gpu.alloc::<f32>(n).unwrap();
        let d_hc = up(&gpu, &h);
        let d_norm_new = gpu.alloc::<f32>(n).unwrap();
        unsafe {
            assert_eq!(laiath_kernels::elementwise::laiath_esimd_add(dh.as_ptr(), da.as_ptr(), d_sum_ref.as_mut_ptr(), n as i32), 0);
            assert_eq!(laiath_kernels::elementwise::laiath_esimd_rms_norm_mt(d_sum_ref.as_ptr(), ones.as_ptr(), d_norm_ref.as_mut_ptr(),
                m as i32, ncols as i32, eps), 0);
            assert_eq!(ew::laiath_esimd_fused_add_rms_norm_f32(d_hc.as_mut_ptr(), da.as_ptr(), ones.as_ptr(), d_norm_new.as_mut_ptr(),
                m as i32, ncols as i32, eps), 0);
        }
        gpu.sync();
        let sum_diff = bits_diff(&down(&d_sum_ref, n), &down(&d_hc, n));
        let norm_diff = bits_diff(&down(&d_norm_ref, n), &down(&d_norm_new, n));
        println!("INK2-FUSED-DIFF m={m} sum={sum_diff} norm={norm_diff}");
        assert_eq!(sum_diff, 0, "fused sum differs at m={m}");
        assert_eq!(norm_diff, 0, "fused norm differs at m={m}");
        shapes += 1;
    }
    println!("INK2-FUSED-SHAPES n={shapes}");
    assert_eq!(shapes, 6);
}

// ---------------------------------------------------------------------------
// WP-PERF-R10K (plan §29.2 C-WSBF): bf16-src gathered weighted sum ==
// laiath_esimd_bf16_to_f32_copy(src) + laiath_moe_weighted_sum_f32_m_rows, bitwise.
// Prints `INK2-WSBF-DIFF m=<m> add=<0/1> bf=<0/1> dst=<n> dstbf=<n>`, `INK2-WSBF-SHAPES n=24`,
// `INK2-WSBF-CONTROL diff=<n>` and `INK2-WSBF-HASH <fnv64 of every cand output>`.
// ---------------------------------------------------------------------------

/// Host RNE f32 -> bf16 (input generation only; finite inputs).
fn wsbf_bf16_rne(x: f32) -> u16 {
    let b = x.to_bits();
    (b.wrapping_add(((b >> 16) & 1) + 0x7FFF) >> 16) as u16
}

/// bf16 specials: +-0, +-inf, quiet / signalling / max-payload NaN of both signs, bf16
/// denormals, +-65504 (RNE 0x4780 and truncated 0x477F), +-max finite, +-1.
const WSBF_SPECIALS: [u16; 22] = [
    0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFF81, 0x7FFF, 0xFFFF,
    0x0001, 0x8001, 0x007F, 0x807F, 0x4780, 0xC780, 0x477F, 0xC77F, 0x7F7F, 0xFF7F,
    0x3F80, 0xBF80,
];

fn wsbf_fnv64(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn inkling2_wsum_bf16src_bitexact() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0xB16F_5E5C);
    let (cap, k, n) = (512usize, 8usize, 2304usize);
    let src_rows = k * cap;
    // Specials row: src row 0, routed into every even token (slot t % k) of every m.
    const SPECIAL_ROW: usize = 0;
    let mut src: Vec<u16> = rng.vec(src_rows * n, -8.0, 8.0).iter().map(|&x| wsbf_bf16_rne(x)).collect();
    for i in 0..n {
        src[SPECIAL_ROW * n + i] = WSBF_SPECIALS[i % WSBF_SPECIALS.len()];
    }
    let d_src = up(&gpu, &src);
    let d_srcf = gpu.alloc::<f32>(src_rows * n).unwrap();
    unsafe {
        assert_eq!(ew::laiath_esimd_bf16_to_f32_copy(d_src.as_ptr(), d_srcf.as_mut_ptr(), (src_rows * n) as i32), 0);
    }
    gpu.sync();
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    let mut shapes = 0usize;
    let mut total = 0usize;
    for &m in &[1usize, 8, 13, 259, 290, 512] {
        let mut idx = rng.perm(m * k);
        for t in (0..m).step_by(2) {
            idx[t * k + t % k] = SPECIAL_ROW as i32;
        }
        let w = rng.vec(m * k, 0.0, 1.0);
        let add = rng.vec(m * n, -1.0, 1.0);
        let (d_idx, d_w, d_add) = (up(&gpu, &idx), up(&gpu, &w), up(&gpu, &add));
        for &with_add in &[false, true] {
            for &with_bf in &[false, true] {
                let ap = if with_add { d_add.as_ptr() } else { std::ptr::null() };
                let d_ref = up(&gpu, &vec![0.0f32; m * n]);
                let d_new = up(&gpu, &vec![f32::from_bits(0x7FA5_A5A5); m * n]);
                let d_ref_bf = up(&gpu, &vec![0u16; m * n]);
                let d_new_bf = up(&gpu, &vec![0x7FA5u16; m * n]);
                let (rb, nb) = if with_bf {
                    (d_ref_bf.as_mut_ptr(), d_new_bf.as_mut_ptr())
                } else {
                    (std::ptr::null_mut(), std::ptr::null_mut())
                };
                unsafe {
                    assert_eq!(ew::laiath_moe_weighted_sum_f32_m_rows(d_srcf.as_ptr(), d_idx.as_ptr(), d_w.as_ptr(), ap,
                        d_ref.as_mut_ptr(), rb, m as i32, k as i32, n as i32), 0);
                    assert_eq!(ew::laiath_moe_weighted_sum_m_rows_bf16src(d_src.as_ptr(), d_idx.as_ptr(), d_w.as_ptr(), ap,
                        d_new.as_mut_ptr(), nb, m as i32, k as i32, n as i32), 0);
                }
                gpu.sync();
                let (r, c) = (down(&d_ref, m * n), down(&d_new, m * n));
                let dst_diff = bits_diff(&r, &c);
                for v in &c {
                    wsbf_fnv64(&mut hash, &v.to_bits().to_le_bytes());
                }
                let bf_diff = if with_bf {
                    let (a, b) = (down(&d_ref_bf, m * n), down(&d_new_bf, m * n));
                    for v in &b {
                        wsbf_fnv64(&mut hash, &v.to_le_bytes());
                    }
                    a.iter().zip(&b).filter(|(x, y)| x != y).count()
                } else { 0 };
                println!("INK2-WSBF-DIFF m={m} add={} bf={} dst={dst_diff} dstbf={bf_diff}", with_add as u8, with_bf as u8);
                total += dst_diff + bf_diff;
                shapes += 1;
            }
        }
    }
    println!("INK2-WSBF-SHAPES n={shapes}");
    println!("INK2-WSBF-HASH {hash:016x}");
    // Blindness control: swap two row_idx entries of token 0 (different weights) at m=8.
    {
        let m = 8usize;
        let idx: Vec<i32> = (0..(m * k) as i32).collect();
        let mut idx2 = idx.clone();
        idx2.swap(1, 2);
        let w = rng.vec(m * k, 0.1, 1.0);
        let d_w = up(&gpu, &w);
        let run = |ix: &[i32]| {
            let d_ix = up(&gpu, ix);
            let d_o = gpu.alloc::<f32>(m * n).unwrap();
            unsafe {
                assert_eq!(ew::laiath_moe_weighted_sum_m_rows_bf16src(d_src.as_ptr(), d_ix.as_ptr(), d_w.as_ptr(),
                    std::ptr::null(), d_o.as_mut_ptr(), std::ptr::null_mut(), m as i32, k as i32, n as i32), 0);
            }
            gpu.sync();
            down(&d_o, m * n)
        };
        let ctl = bits_diff(&run(&idx), &run(&idx2));
        println!("INK2-WSBF-CONTROL diff={ctl}");
        assert!(ctl > 0, "blindness control: swapped row_idx entries left the sum unchanged");
    }
    assert_eq!(total, 0, "bf16-src weighted sum differs from widen + f32 _m_rows");
    assert_eq!(shapes, 24);
}
