// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Parity + microbench ULT for `laiath_esimd_rms_norm_mt` (multi-thread
//! f32 RMSNorm) vs the single-work-item `laiath_esimd_rms_norm`.
//!
//! Round-1 of the Gemma4 decode perf close-loop (S-025): the f32 RMSNorm
//! kernel launches with a degenerate `{1;1;1}{1;1;1}` shape at decode
//! (seq_len=1 -> nrows=1), reducing all `ncols` scalars on ONE EU thread
//! (~331 calls/round, ~11 ms/round, <1% roofline — anti-pattern F-F4). The
//! `_mt` variant runs one workgroup per row with T=8 threads collaborating
//! via an SLM partial-sum reduce (decode-opt F1, the shipped Qwen pattern).
//!
//! Math is identical (f32 sum-of-squares, same eps, same weight mul); only
//! the SUMMATION ORDER differs (tree-reduce across threads vs serial), so the
//! two kernels may differ by ~1 ULP. Pass criterion: max abs diff <= 1e-5.
//!
//! The microbench reports old-vs-new device us at the decode hidden-size
//! shape (nrows=1, ncols=2816) to confirm the launch-shape fix is real.
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test rms_norm_mt_parity -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0::{laiath_esimd_rms_norm, laiath_esimd_rms_norm_mt};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use std::time::Instant;

fn run_parity(nrows: usize, ncols: usize, gpu: &GpuDevice) -> (f32, usize, usize) {
    let n = nrows * ncols;

    // Deterministic synthetic inputs (LCG), values in [-1, 1).
    let mut rng: u32 = 0xBADC0DE_u32 ^ ((nrows as u32) << 16) ^ (ncols as u32);
    let mut next = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        rng
    };

    let mut h_x: Vec<f32> = Vec::with_capacity(n);
    for _ in 0..n {
        let r = next();
        h_x.push(((r >> 16) as f32 - 32768.0) / 32768.0);
    }
    // weight in [0.5, 1.5) (typical RMSNorm scale).
    let mut h_w: Vec<f32> = Vec::with_capacity(ncols);
    for _ in 0..ncols {
        let r = next();
        h_w.push(0.5 + ((r >> 16) as f32) / (u16::MAX as f32));
    }

    let eps = 1e-6_f32;

    let d_x: DeviceBuffer<f32> = gpu.alloc(n).expect("alloc x");
    d_x.copy_from_host(&h_x).expect("h2d x");
    let d_w: DeviceBuffer<f32> = gpu.alloc(ncols).expect("alloc w");
    d_w.copy_from_host(&h_w).expect("h2d w");

    let d_old: DeviceBuffer<f32> = gpu.alloc(n).expect("alloc old");
    let d_new: DeviceBuffer<f32> = gpu.alloc(n).expect("alloc new");

    let rc = unsafe {
        laiath_esimd_rms_norm(
            d_x.as_ptr(), d_w.as_ptr(), d_old.as_mut_ptr(),
            nrows as i32, ncols as i32, eps,
        )
    };
    assert_eq!(rc, 0, "old rms_norm failed (rc={rc})");

    let rc = unsafe {
        laiath_esimd_rms_norm_mt(
            d_x.as_ptr(), d_w.as_ptr(), d_new.as_mut_ptr(),
            nrows as i32, ncols as i32, eps,
        )
    };
    assert_eq!(rc, 0, "mt rms_norm failed (rc={rc})");
    gpu.sync();

    let mut h_old: Vec<f32> = vec![0.0; n];
    let mut h_new: Vec<f32> = vec![0.0; n];
    d_old.copy_to_host(&mut h_old).expect("d2h old");
    d_new.copy_to_host(&mut h_new).expect("d2h new");

    let mut max_abs = 0.0_f32;
    let mut diff_count = 0usize;
    for i in 0..n {
        let d = (h_old[i] - h_new[i]).abs();
        if d != 0.0 {
            diff_count += 1;
        }
        if d > max_abs {
            max_abs = d;
        }
    }
    (max_abs, diff_count, n)
}

fn check_shape(nrows: usize, ncols: usize) {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[rms_mt] device: {}", gpu.device_name());
    let (max_abs, diff_count, total) = run_parity(nrows, ncols, &gpu);
    eprintln!(
        "[rms_mt] nrows={nrows} ncols={ncols} max_abs_diff={max_abs:.3e} divergent={diff_count}/{total}"
    );
    assert!(
        max_abs <= 1e-5,
        "rms_norm_mt vs rms_norm divergent: nrows={nrows} ncols={ncols} \
         max_abs_diff={max_abs:.3e} > 1e-5 (divergent={diff_count}/{total})"
    );
}

// Decode hidden-size norm (the launch-bound hotspot): nrows=1, ncols=2816.
#[test]
fn rms_norm_mt_parity_decode_hidden() {
    check_shape(1, 2816);
}

// Decode q/k/v-norm shape (already nrows>1 in prod; verify correctness anyway).
#[test]
fn rms_norm_mt_parity_qkv_norm() {
    check_shape(16, 256);
}

// Prefill-ish multi-row shape (verify the drop-in is correct for nrows>1).
#[test]
fn rms_norm_mt_parity_prefill() {
    check_shape(64, 2816);
}

// Non-EPT-multiple ncols to exercise the scalar-tail path.
#[test]
fn rms_norm_mt_parity_tail() {
    check_shape(1, 2820);
}

// ---------------------------------------------------------------------------
// Inkling-2 shapes (S1 perf round 3: `rms_rows` in inkling2_loop/driver.rs now
// routes decode AND prefill through `_mt`). Realistic magnitudes: residual
// stream values at three scales (0.02 / 1 / 30) with a 50x outlier every 97th
// element, weights in [0, 3) or all-ones (message gate, KV norm).
//
// Tolerance (behavioral-guidelines section 9, numeric reformulation): both
// kernels are checked per element against an f64 host reference with
// RTOL = 1e-5 relative to |ref|, and `_mt` vs the single-work-item kernel with
// RTOL_PAIR = 2e-5. Only the f32 sum-of-squares order differs, so the per
// element relative error is the relative error of rms_inv (a few f32 ulp).
// ---------------------------------------------------------------------------
const RTOL: f64 = 1e-5;
const RTOL_PAIR: f64 = 2e-5;

fn inkling_inputs(nrows: usize, ncols: usize, scale: f32, ones_w: bool) -> (Vec<f32>, Vec<f32>) {
    let mut rng: u32 = 0x1A2B3C4D_u32 ^ ((nrows as u32) << 12) ^ (ncols as u32) ^ scale.to_bits();
    let mut unif = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        ((rng >> 8) as f32) / ((1u32 << 24) as f32) // [0, 1)
    };
    let mut x = Vec::with_capacity(nrows * ncols);
    for i in 0..nrows * ncols {
        // sum of 4 uniforms - 2: roughly normal, sd about 0.58
        let g = unif() + unif() + unif() + unif() - 2.0;
        let mut v = g * scale;
        if i % 97 == 13 {
            v *= 50.0;
        }
        x.push(v);
    }
    let w = if ones_w { vec![1.0f32; ncols] } else { (0..ncols).map(|_| 3.0 * unif()).collect() };
    (x, w)
}

fn check_inkling(nrows: usize, ncols: usize, scale: f32, ones_w: bool) {
    let gpu = GpuDevice::init().expect("GPU init");
    let n = nrows * ncols;
    let (h_x, h_w) = inkling_inputs(nrows, ncols, scale, ones_w);
    let eps = 1e-6_f32;

    let d_x: DeviceBuffer<f32> = gpu.alloc(n).expect("alloc x");
    d_x.copy_from_host(&h_x).expect("h2d x");
    let d_w: DeviceBuffer<f32> = gpu.alloc(ncols).expect("alloc w");
    d_w.copy_from_host(&h_w).expect("h2d w");
    let d_old: DeviceBuffer<f32> = gpu.alloc(n).expect("alloc old");
    let d_new: DeviceBuffer<f32> = gpu.alloc(n).expect("alloc new");
    let rc = unsafe { laiath_esimd_rms_norm(d_x.as_ptr(), d_w.as_ptr(), d_old.as_mut_ptr(), nrows as i32, ncols as i32, eps) };
    assert_eq!(rc, 0, "old rms_norm rc={rc}");
    let rc = unsafe { laiath_esimd_rms_norm_mt(d_x.as_ptr(), d_w.as_ptr(), d_new.as_mut_ptr(), nrows as i32, ncols as i32, eps) };
    assert_eq!(rc, 0, "mt rms_norm rc={rc}");
    gpu.sync();
    let mut h_old = vec![0f32; n];
    let mut h_new = vec![0f32; n];
    d_old.copy_to_host(&mut h_old).expect("d2h old");
    d_new.copy_to_host(&mut h_new).expect("d2h new");

    let (mut rel_old, mut rel_new, mut rel_pair) = (0f64, 0f64, 0f64);
    for r in 0..nrows {
        let row = &h_x[r * ncols..(r + 1) * ncols];
        let ss: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = 1.0 / (ss / ncols as f64 + eps as f64).sqrt();
        for c in 0..ncols {
            let i = r * ncols + c;
            let reference = row[c] as f64 * inv * h_w[c] as f64;
            let den = reference.abs().max(1e-30);
            rel_old = rel_old.max((h_old[i] as f64 - reference).abs() / den);
            rel_new = rel_new.max((h_new[i] as f64 - reference).abs() / den);
            let pden = (h_old[i] as f64).abs().max(1e-30);
            rel_pair = rel_pair.max((h_new[i] as f64 - h_old[i] as f64).abs() / pden);
            assert!(h_new[i].is_finite(), "non-finite mt output at row {r} col {c}");
        }
    }
    eprintln!(
        "[rms_mt inkling] nrows={nrows} ncols={ncols} scale={scale} ones_w={ones_w} \
         max_rel(old,f64)={rel_old:.3e} max_rel(mt,f64)={rel_new:.3e} max_rel(mt,old)={rel_pair:.3e}"
    );
    assert!(rel_new <= RTOL, "mt vs f64 ref: max_rel={rel_new:.3e} > {RTOL:e} (nrows={nrows} ncols={ncols} scale={scale})");
    assert!(rel_old <= RTOL, "old vs f64 ref: max_rel={rel_old:.3e} > {RTOL:e} (nrows={nrows} ncols={ncols} scale={scale})");
    assert!(rel_pair <= RTOL_PAIR, "mt vs old: max_rel={rel_pair:.3e} > {RTOL_PAIR:e} (nrows={nrows} ncols={ncols} scale={scale})");
}

// Decode hidden norm (774 calls/token at decode_8k): 1 x 2304.
#[test]
fn rms_norm_mt_parity_inkling_decode_hidden() {
    for &scale in &[0.02f32, 1.0, 30.0] {
        check_inkling(1, 2304, scale, false);
        check_inkling(1, 2304, scale, true);
    }
}

// Decode KV-norm (N_KV_HEADS x HEAD_DIM, ones weight): 8 x 128.
#[test]
fn rms_norm_mt_parity_inkling_kv_norm() {
    for &scale in &[0.02f32, 1.0, 30.0] {
        check_inkling(8, 128, scale, true);
    }
}

// Prefill / batched rows: m x 2304 (m = 2, 64, 257) and the prefill KV norm (64*8) x 128.
#[test]
fn rms_norm_mt_parity_inkling_prefill_rows() {
    for &m in &[2usize, 64, 257] {
        check_inkling(m, 2304, 1.0, false);
    }
    check_inkling(64, 2304, 30.0, false);
    check_inkling(64 * 8, 128, 1.0, true);
}

/// Microbench at the Inkling decode shape (1 x 2304).
#[test]
fn rms_norm_mt_microbench_inkling_decode() {
    let gpu = GpuDevice::init().expect("GPU init");
    let ncols = 2304usize;
    let (h_x, h_w) = inkling_inputs(1, ncols, 1.0, false);
    let d_x: DeviceBuffer<f32> = gpu.alloc(ncols).unwrap();
    d_x.copy_from_host(&h_x).unwrap();
    let d_w: DeviceBuffer<f32> = gpu.alloc(ncols).unwrap();
    d_w.copy_from_host(&h_w).unwrap();
    let d_out: DeviceBuffer<f32> = gpu.alloc(ncols).unwrap();
    let bench = |mt: bool| -> f64 {
        let f = || unsafe {
            if mt {
                laiath_esimd_rms_norm_mt(d_x.as_ptr(), d_w.as_ptr(), d_out.as_mut_ptr(), 1, ncols as i32, 1e-6);
            } else {
                laiath_esimd_rms_norm(d_x.as_ptr(), d_w.as_ptr(), d_out.as_mut_ptr(), 1, ncols as i32, 1e-6);
            }
        };
        for _ in 0..50 {
            f();
        }
        gpu.sync();
        let t0 = Instant::now();
        for _ in 0..500 {
            f();
        }
        gpu.sync();
        t0.elapsed().as_secs_f64() * 1e6 / 500.0
    };
    let old_us = bench(false);
    let new_us = bench(true);
    eprintln!(
        "[rms_mt] microbench inkling decode (1 x 2304): old={old_us:.2} us  new={new_us:.2} us  speedup={:.2}x",
        old_us / new_us.max(1e-9)
    );
}

/// Microbench: old vs new device us at the decode hidden-size shape.
#[test]
fn rms_norm_mt_microbench_decode() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (nrows, ncols) = (1usize, 2816usize);
    let n = nrows * ncols;
    let h_x: Vec<f32> = (0..n).map(|i| (i as f32 % 7.0) - 3.0).collect();
    let h_w: Vec<f32> = vec![1.0; ncols];
    let eps = 1e-6_f32;

    let d_x: DeviceBuffer<f32> = gpu.alloc(n).unwrap();
    d_x.copy_from_host(&h_x).unwrap();
    let d_w: DeviceBuffer<f32> = gpu.alloc(ncols).unwrap();
    d_w.copy_from_host(&h_w).unwrap();
    let d_out: DeviceBuffer<f32> = gpu.alloc(n).unwrap();

    let bench = |f: &dyn Fn(), warmup: usize, iters: usize| -> f64 {
        for _ in 0..warmup {
            f();
        }
        gpu.sync();
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        gpu.sync();
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    };

    let old_us = bench(
        &|| {
            unsafe {
                laiath_esimd_rms_norm(
                    d_x.as_ptr(), d_w.as_ptr(), d_out.as_mut_ptr(),
                    nrows as i32, ncols as i32, eps,
                );
            }
        },
        50, 500,
    );
    let new_us = bench(
        &|| {
            unsafe {
                laiath_esimd_rms_norm_mt(
                    d_x.as_ptr(), d_w.as_ptr(), d_out.as_mut_ptr(),
                    nrows as i32, ncols as i32, eps,
                );
            }
        },
        50, 500,
    );
    eprintln!("[rms_mt] device: {}", gpu.device_name());
    eprintln!(
        "[rms_mt] microbench decode shape (nrows=1, ncols=2816): old={old_us:.2} us  new={new_us:.2} us  speedup={:.2}x",
        old_us / new_us.max(1e-9)
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
