// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Bit-identity + microbench ULT for `laiath_esimd_fused_add_rms_norm_f32`
//! (fused residual-add + multi-thread f32 RMSNorm) vs the separate two-launch
//! `laiath_esimd_add` THEN `laiath_esimd_rms_norm_mt`.
//!
//! Round-2 of the Gemma4 decode perf close-loop (S-025): the layer forward
//! pass runs `hidden += addend` (one ESIMD add launch, writes hidden to DRAM)
//! immediately followed by `normed = rms_norm_mt(hidden) * weight` (which
//! re-reads hidden). Fusing keeps the post-add value in registers across the
//! sum-of-squares pass — one launch instead of two, one fewer full hidden
//! re-read.
//!
//! Because the fused kernel accumulates sum-of-squares on the SAME post-add
//! value `s` it stores to `hidden`, uses the SAME round-robin chunk order as
//! `_mt`, and Pass 2 RE-READS hidden after the barrier (correct under
//! `normed == hidden` aliasing), the result must be BIT-IDENTICAL (all-f32,
//! no rounding subtlety) to the separate add + `_mt` pair. Pass criterion:
//! max_abs_diff == 0.0 exactly.
//!
//! Two cases covered:
//!   (a) distinct buffers: normed is its own allocation (Gemma4 site A:
//!       hidden += attn_out then scratch2 = rms(hidden)).
//!   (b) in-place: normed aliases the hidden buffer (Gemma4 site B:
//!       shared_down += moe_accum then shared_down = rms(shared_down)).
//!
//! The microbench reports two-launch device us vs fused device us at the
//! decode hidden-size shape (nrows=1, ncols=2816).
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test fused_add_rms_norm_f32_parity -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0::{
    laiath_esimd_add, laiath_esimd_fused_add_rms_norm_f32, laiath_esimd_rms_norm_mt,
};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use std::time::Instant;

/// Returns (max_abs_diff, divergent_count, total) comparing the two-launch
/// reference against the fused kernel. `in_place` selects whether the fused
/// kernel's `normed` aliases its `hidden` buffer.
fn run_parity(nrows: usize, ncols: usize, in_place: bool, gpu: &GpuDevice) -> (f32, usize, usize) {
    let n = nrows * ncols;

    // Deterministic synthetic inputs (LCG), values in [-1, 1).
    let mut rng: u32 = 0xF00DBABE_u32 ^ ((nrows as u32) << 16) ^ (ncols as u32)
        ^ if in_place { 0x5A5A5A5A } else { 0 };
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

    // --- Reference: separate add (in-place into hidden) then rms_norm_mt. ---
    // Mirrors the engine's pre-fuse sequence exactly:
    //   laiath_esimd_add(hidden, addend, hidden)  (hidden holds post-add)
    //   laiath_esimd_rms_norm_mt(hidden, weight, normed)
    let d_ref_hidden: DeviceBuffer<f32> = gpu.alloc(n).expect("alloc ref hidden");
    d_ref_hidden.copy_from_host(&h_hidden).expect("h2d ref hidden");
    let d_ref_normed: DeviceBuffer<f32> = gpu.alloc(n).expect("alloc ref normed");

    let rc = unsafe {
        laiath_esimd_add(
            d_ref_hidden.as_ptr(), d_addend.as_ptr(), d_ref_hidden.as_mut_ptr(),
            n as i32,
        )
    };
    assert_eq!(rc, 0, "ref add failed (rc={rc})");
    let rc = unsafe {
        laiath_esimd_rms_norm_mt(
            d_ref_hidden.as_ptr(), d_w.as_ptr(), d_ref_normed.as_mut_ptr(),
            nrows as i32, ncols as i32, eps,
        )
    };
    assert_eq!(rc, 0, "ref rms_norm_mt failed (rc={rc})");

    // --- Fused: one launch. ---
    let d_fused_hidden: DeviceBuffer<f32> = gpu.alloc(n).expect("alloc fused hidden");
    d_fused_hidden.copy_from_host(&h_hidden).expect("h2d fused hidden");
    // In the in-place case `normed` aliases `hidden`; otherwise a separate buf.
    let d_fused_normed: Option<DeviceBuffer<f32>> = if in_place {
        None
    } else {
        Some(gpu.alloc(n).expect("alloc fused normed"))
    };
    let fused_normed_ptr = match &d_fused_normed {
        Some(b) => b.as_mut_ptr(),
        None => d_fused_hidden.as_mut_ptr(),
    };

    let rc = unsafe {
        laiath_esimd_fused_add_rms_norm_f32(
            d_fused_hidden.as_mut_ptr(), d_addend.as_ptr(), d_w.as_ptr(),
            fused_normed_ptr,
            nrows as i32, ncols as i32, eps,
        )
    };
    assert_eq!(rc, 0, "fused kernel failed (rc={rc})");
    gpu.sync();

    // Compare the normed outputs.
    let mut h_ref_normed: Vec<f32> = vec![0.0; n];
    let mut h_fused_normed: Vec<f32> = vec![0.0; n];
    d_ref_normed.copy_to_host(&mut h_ref_normed).expect("d2h ref normed");
    match &d_fused_normed {
        Some(b) => b.copy_to_host(&mut h_fused_normed).expect("d2h fused normed"),
        None => d_fused_hidden.copy_to_host(&mut h_fused_normed).expect("d2h fused normed (in-place)"),
    }

    // Also verify the post-add hidden stored back matches (only meaningful in
    // the distinct-buffer case; in-place hidden has been overwritten by normed).
    if !in_place {
        let mut h_ref_hidden: Vec<f32> = vec![0.0; n];
        let mut h_fused_hidden: Vec<f32> = vec![0.0; n];
        d_ref_hidden.copy_to_host(&mut h_ref_hidden).expect("d2h ref hidden");
        d_fused_hidden.copy_to_host(&mut h_fused_hidden).expect("d2h fused hidden");
        for i in 0..n {
            assert_eq!(
                h_ref_hidden[i].to_bits(), h_fused_hidden[i].to_bits(),
                "post-add hidden mismatch at i={i}: ref={} fused={}",
                h_ref_hidden[i], h_fused_hidden[i]
            );
        }
    }

    let mut max_abs = 0.0_f32;
    let mut diff_count = 0usize;
    for i in 0..n {
        let d = (h_ref_normed[i] - h_fused_normed[i]).abs();
        if d != 0.0 {
            diff_count += 1;
        }
        if d > max_abs {
            max_abs = d;
        }
    }
    (max_abs, diff_count, n)
}

fn check_shape(nrows: usize, ncols: usize, in_place: bool) {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[fused_add_rms] device: {}", gpu.device_name());
    let (max_abs, diff_count, total) = run_parity(nrows, ncols, in_place, &gpu);
    eprintln!(
        "[fused_add_rms] nrows={nrows} ncols={ncols} in_place={in_place} \
         max_abs_diff={max_abs:.3e} divergent={diff_count}/{total}"
    );
    assert_eq!(
        max_abs, 0.0,
        "fused_add_rms_norm_f32 vs separate add+rms_norm_mt NOT bit-identical: \
         nrows={nrows} ncols={ncols} in_place={in_place} \
         max_abs_diff={max_abs:.3e} (divergent={diff_count}/{total})"
    );
}

// Decode hidden-size shape (the Gemma4 fuse-site shape): nrows=1, ncols=2816.
#[test]
fn fused_add_rms_norm_f32_parity_decode_hidden() {
    check_shape(1, 2816, false);
}

// In-place case (site B: normed aliases hidden=shared_down), decode shape.
#[test]
fn fused_add_rms_norm_f32_parity_decode_hidden_inplace() {
    check_shape(1, 2816, true);
}

// Multi-row (prefill-ish) — verify drop-in correctness for nrows>1.
#[test]
fn fused_add_rms_norm_f32_parity_prefill() {
    check_shape(64, 2816, false);
}

// Non-EPT-multiple ncols to exercise the scalar-tail path.
#[test]
fn fused_add_rms_norm_f32_parity_tail() {
    check_shape(1, 2820, false);
}

/// Microbench: two-launch (add + rms_norm_mt) vs fused, at decode shape.
#[test]
fn fused_add_rms_norm_f32_microbench_decode() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (nrows, ncols) = (1usize, 2816usize);
    let n = nrows * ncols;
    let h_hidden: Vec<f32> = (0..n).map(|i| (i as f32 % 7.0) - 3.0).collect();
    let h_addend: Vec<f32> = (0..n).map(|i| (i as f32 % 5.0) - 2.0).collect();
    let h_w: Vec<f32> = vec![1.0; ncols];
    let eps = 1e-6_f32;

    let d_w: DeviceBuffer<f32> = gpu.alloc(ncols).unwrap();
    d_w.copy_from_host(&h_w).unwrap();
    let d_addend: DeviceBuffer<f32> = gpu.alloc(n).unwrap();
    d_addend.copy_from_host(&h_addend).unwrap();

    // Two-launch reference buffers.
    let d_hidden_ref: DeviceBuffer<f32> = gpu.alloc(n).unwrap();
    d_hidden_ref.copy_from_host(&h_hidden).unwrap();
    let d_normed_ref: DeviceBuffer<f32> = gpu.alloc(n).unwrap();

    // Fused buffers.
    let d_hidden_fused: DeviceBuffer<f32> = gpu.alloc(n).unwrap();
    d_hidden_fused.copy_from_host(&h_hidden).unwrap();
    let d_normed_fused: DeviceBuffer<f32> = gpu.alloc(n).unwrap();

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
                laiath_esimd_rms_norm_mt(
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
                laiath_esimd_fused_add_rms_norm_f32(
                    d_hidden_fused.as_mut_ptr(), d_addend.as_ptr(), d_w.as_ptr(),
                    d_normed_fused.as_mut_ptr(),
                    nrows as i32, ncols as i32, eps,
                );
            }
        },
        50, 500,
    );
    eprintln!("[fused_add_rms] device: {}", gpu.device_name());
    eprintln!(
        "[fused_add_rms] microbench decode shape (nrows=1, ncols=2816): \
         two_launch={two_launch_us:.2} us  fused={fused_us:.2} us  speedup={:.2}x",
        two_launch_us / fused_us.max(1e-9)
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
