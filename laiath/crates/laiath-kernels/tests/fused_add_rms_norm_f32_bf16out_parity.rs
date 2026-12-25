// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Numerics-characterisation + microbench ULT for
//! `laiath_esimd_fused_add_rms_norm_f32_bf16out` (fused f32 residual-add +
//! multi-thread RMSNorm with BF16 normed output) vs the separate two-launch
//! `laiath_esimd_add` THEN `laiath_esimd_rms_norm_bf16_out` — i.e. exactly
//! the pre-fuse sequence DFlash2's draft forward used
//! (`model/drafts/dflash.rs`, ADR-015 fuse sites A and B).
//!
//! Unlike its all-f32 sibling ULT (`fused_add_rms_norm_f32_parity.rs`, which
//! asserts BIT-IDENTITY vs `add + rms_norm_mt`), this pair is deliberately
//! NOT bit-identical and the test does not pretend otherwise:
//!
//!   * `hidden` (the stored-back f32 residual) IS asserted bit-identical —
//!     it is a plain f32 add of the same values in both paths.
//!   * `normed` is NOT: the pre-fuse reference kernel
//!     (`laiath_esimd_rms_norm_bf16_out`) is the single-work-item-per-row
//!     variant and accumulates all `ncols/EPT` chunk partials SERIALLY on one
//!     thread, whereas the fused kernel splits them round-robin across T=8
//!     threads and SLM-tree-reduces the 8 partials. Same operations,
//!     different summation order => `rms_inv` may differ by ~1 ULP, which can
//!     flip the last BF16 mantissa bit. The test therefore REPORTS
//!     max_abs / max_rel / divergent-lane count and asserts only the
//!     1-BF16-ULP bound (2^-7 = 7.81e-3 relative), which is the largest
//!     divergence a last-mantissa-bit flip can produce.
//!
//! Shapes are DFlash2's actual fuse-site shapes: ncols=5120 (draft hidden),
//! nrows in {1, 8} (q_len=8 is DFlash2's fixed draft width; nrows=1 covers a
//! single-row edge case). DSpark/DFlash1 share this code path, so a
//! non-EPT-multiple ncols is covered too.
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test fused_add_rms_norm_f32_bf16out_parity -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise::{
    laiath_esimd_add, laiath_esimd_fused_add_rms_norm_f32_bf16out,
    laiath_esimd_rms_norm_bf16_out,
};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use std::time::Instant;

/// One BF16 ULP, relative: BF16 has an 8-bit mantissa (1 implicit + 7
/// stored), so consecutive representable values differ by <= 2^-7 relative;
/// a last-bit flip is at most half that away from the correctly-rounded
/// value on each side, i.e. <= 2^-7 apart between the two paths.
const BF16_ULP_REL: f32 = 1.0 / 128.0;

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

struct Stats {
    max_abs: f32,
    max_rel: f32,
    divergent: usize,
    total: usize,
}

/// Runs the two-launch reference and the fused kernel on identical inputs and
/// returns the `normed` divergence stats. Asserts the stored-back `hidden`
/// is bit-identical between the two paths (that part must be exact).
fn run_parity(nrows: usize, ncols: usize, gpu: &GpuDevice) -> Stats {
    let n = nrows * ncols;

    // Deterministic synthetic inputs (LCG), values in [-1, 1).
    let mut rng: u32 = 0xF00D_BABE_u32 ^ ((nrows as u32) << 16) ^ (ncols as u32);
    let mut next = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        rng
    };

    let mut h_hidden: Vec<f32> = Vec::with_capacity(n);
    for _ in 0..n {
        let r = next();
        h_hidden.push(((r >> 16) as f32 - 32768.0) / 32768.0);
    }
    let mut h_addend: Vec<f32> = Vec::with_capacity(n);
    for _ in 0..n {
        let r = next();
        h_addend.push(((r >> 16) as f32 - 32768.0) / 32768.0);
    }
    // weight in [0.5, 1.5) (typical RMSNorm scale).
    let mut h_w: Vec<f32> = Vec::with_capacity(ncols);
    for _ in 0..ncols {
        let r = next();
        h_w.push(0.5 + ((r >> 16) as f32) / (u16::MAX as f32));
    }

    let eps = 1e-6_f32;

    let d_w: DeviceBuffer<f32> = gpu.alloc(ncols).expect("alloc w");
    d_w.copy_from_host(&h_w).expect("h2d w");
    let d_addend: DeviceBuffer<f32> = gpu.alloc(n).expect("alloc addend");
    d_addend.copy_from_host(&h_addend).expect("h2d addend");

    // --- Reference: DFlash2's exact pre-fuse sequence. ---
    //   laiath_esimd_add(hidden, addend, hidden)
    //   laiath_esimd_rms_norm_bf16_out(hidden, weight, normed_bf16)
    let d_ref_hidden: DeviceBuffer<f32> = gpu.alloc(n).expect("alloc ref hidden");
    d_ref_hidden.copy_from_host(&h_hidden).expect("h2d ref hidden");
    let d_ref_normed: DeviceBuffer<u16> = gpu.alloc(n).expect("alloc ref normed");

    let rc = unsafe {
        laiath_esimd_add(
            d_ref_hidden.as_ptr(), d_addend.as_ptr(), d_ref_hidden.as_mut_ptr(),
            n as i32,
        )
    };
    assert_eq!(rc, 0, "ref add failed (rc={rc})");
    let rc = unsafe {
        laiath_esimd_rms_norm_bf16_out(
            d_ref_hidden.as_ptr(), d_w.as_ptr(), d_ref_normed.as_mut_ptr(),
            nrows as i32, ncols as i32, eps,
        )
    };
    assert_eq!(rc, 0, "ref rms_norm_bf16_out failed (rc={rc})");

    // --- Fused: one launch. ---
    let d_fused_hidden: DeviceBuffer<f32> = gpu.alloc(n).expect("alloc fused hidden");
    d_fused_hidden.copy_from_host(&h_hidden).expect("h2d fused hidden");
    let d_fused_normed: DeviceBuffer<u16> = gpu.alloc(n).expect("alloc fused normed");

    let rc = unsafe {
        laiath_esimd_fused_add_rms_norm_f32_bf16out(
            d_fused_hidden.as_mut_ptr(), d_addend.as_ptr(), d_w.as_ptr(),
            d_fused_normed.as_mut_ptr(),
            nrows as i32, ncols as i32, eps,
        )
    };
    assert_eq!(rc, 0, "fused kernel failed (rc={rc})");
    gpu.sync();

    // The stored-back f32 residual MUST be bit-identical.
    let mut h_ref_hidden: Vec<f32> = vec![0.0; n];
    let mut h_fused_hidden: Vec<f32> = vec![0.0; n];
    d_ref_hidden.copy_to_host(&mut h_ref_hidden).expect("d2h ref hidden");
    d_fused_hidden.copy_to_host(&mut h_fused_hidden).expect("d2h fused hidden");
    for i in 0..n {
        assert_eq!(
            h_ref_hidden[i].to_bits(), h_fused_hidden[i].to_bits(),
            "post-add hidden NOT bit-identical at i={i}: ref={} fused={}",
            h_ref_hidden[i], h_fused_hidden[i]
        );
    }

    let mut h_ref_normed: Vec<u16> = vec![0; n];
    let mut h_fused_normed: Vec<u16> = vec![0; n];
    d_ref_normed.copy_to_host(&mut h_ref_normed).expect("d2h ref normed");
    d_fused_normed.copy_to_host(&mut h_fused_normed).expect("d2h fused normed");

    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    let mut divergent = 0usize;
    for i in 0..n {
        if h_ref_normed[i] != h_fused_normed[i] {
            divergent += 1;
        }
        let r = bf16_to_f32(h_ref_normed[i]);
        let f = bf16_to_f32(h_fused_normed[i]);
        let d = (r - f).abs();
        if d > max_abs {
            max_abs = d;
        }
        let denom = r.abs().max(f.abs());
        if denom > 0.0 {
            let rel = d / denom;
            if rel > max_rel {
                max_rel = rel;
            }
        }
    }
    Stats { max_abs, max_rel, divergent, total: n }
}

fn check_shape(nrows: usize, ncols: usize) {
    let gpu = GpuDevice::init().expect("GPU init");
    let s = run_parity(nrows, ncols, &gpu);
    eprintln!(
        "[fused_add_rms_bf16out] device={} nrows={nrows} ncols={ncols} \
         max_abs_diff={:.3e} max_rel_diff={:.3e} divergent={}/{} ({:.4}%)",
        gpu.device_name(), s.max_abs, s.max_rel, s.divergent, s.total,
        100.0 * s.divergent as f64 / s.total as f64,
    );
    assert!(
        s.max_rel <= BF16_ULP_REL,
        "fused vs separate add+rms_norm_bf16_out exceeds 1 BF16 ULP: \
         nrows={nrows} ncols={ncols} max_rel={:.3e} (bound {:.3e}) \
         max_abs={:.3e} divergent={}/{}",
        s.max_rel, BF16_ULP_REL, s.max_abs, s.divergent, s.total,
    );
}

// DFlash2's per-layer fuse-site shape: q_len=8, hidden=5120.
#[test]
fn fused_add_rms_norm_bf16out_parity_dflash2_qlen8() {
    check_shape(8, 5120);
}

// Single-row edge case (incremental-decode style q_len=1).
#[test]
fn fused_add_rms_norm_bf16out_parity_dflash2_qlen1() {
    check_shape(1, 5120);
}

// Non-EPT-multiple ncols exercises the thread-0 scalar-tail path.
#[test]
fn fused_add_rms_norm_bf16out_parity_tail() {
    check_shape(8, 5124);
}

/// Microbench: two-launch (add + rms_norm_bf16_out) vs fused, at DFlash2's
/// fuse-site shape. Reports device us; the win is one fewer launch plus one
/// fewer full f32 `hidden` DRAM re-read.
#[test]
fn fused_add_rms_norm_bf16out_microbench_dflash2() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (nrows, ncols) = (8usize, 5120usize);
    let n = nrows * ncols;
    let h_hidden: Vec<f32> = (0..n).map(|i| (i as f32 % 7.0) - 3.0).collect();
    let h_addend: Vec<f32> = (0..n).map(|i| (i as f32 % 5.0) - 2.0).collect();
    let h_w: Vec<f32> = vec![1.0; ncols];
    let eps = 1e-6_f32;

    let d_w: DeviceBuffer<f32> = gpu.alloc(ncols).unwrap();
    d_w.copy_from_host(&h_w).unwrap();
    let d_addend: DeviceBuffer<f32> = gpu.alloc(n).unwrap();
    d_addend.copy_from_host(&h_addend).unwrap();

    let d_hidden_ref: DeviceBuffer<f32> = gpu.alloc(n).unwrap();
    d_hidden_ref.copy_from_host(&h_hidden).unwrap();
    let d_normed_ref: DeviceBuffer<u16> = gpu.alloc(n).unwrap();

    let d_hidden_fused: DeviceBuffer<f32> = gpu.alloc(n).unwrap();
    d_hidden_fused.copy_from_host(&h_hidden).unwrap();
    let d_normed_fused: DeviceBuffer<u16> = gpu.alloc(n).unwrap();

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

    let two_launch_us = bench(
        &|| {
            unsafe {
                laiath_esimd_add(
                    d_hidden_ref.as_ptr(), d_addend.as_ptr(), d_hidden_ref.as_mut_ptr(),
                    n as i32,
                );
                laiath_esimd_rms_norm_bf16_out(
                    d_hidden_ref.as_ptr(), d_w.as_ptr(), d_normed_ref.as_mut_ptr(),
                    nrows as i32, ncols as i32, eps,
                );
            }
        },
        50, 500,
    );
    let fused_us = bench(
        &|| {
            unsafe {
                laiath_esimd_fused_add_rms_norm_f32_bf16out(
                    d_hidden_fused.as_mut_ptr(), d_addend.as_ptr(), d_w.as_ptr(),
                    d_normed_fused.as_mut_ptr(),
                    nrows as i32, ncols as i32, eps,
                );
            }
        },
        50, 500,
    );
    eprintln!("[fused_add_rms_bf16out] device: {}", gpu.device_name());
    eprintln!(
        "[fused_add_rms_bf16out] microbench DFlash2 shape (nrows=8, ncols=5120): \
         two_launch={two_launch_us:.2} us  fused={fused_us:.2} us  speedup={:.2}x",
        two_launch_us / fused_us.max(1e-9)
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
