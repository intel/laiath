// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Bit-identity parity ULT for the fused f32+bf16 add+rms_norm fuse.
//!
//! Round-3 of WL-01 AR decode optimization
//! (.laiath/tasks/05-19-ar-decode-opt-wl01/round3_fuse2_wireup.md):
//! we want to wire `laiath_fused_f32_add_rms_norm_bf16` (currently in tree
//! but unused) into the FA decode post-attn epilogue. Before any production
//! source edit, this test verifies that the fused kernel produces output
//! bit-equivalent (or within max_ulp ≤ 4) to the unfused two-kernel sequence
//! it would replace.
//!
//! Path A (unfused, what production runs today on the FA Tier A path):
//!   1. `laiath_esimd_f32_to_bf16_copy(attn_out_f32, attn_out_bf16, n)`
//!   2. `laiath_fused_add_rms_norm_bf16(hidden_bf16, attn_out_bf16, w, out_A, …)`
//!
//! Path B (fused, the proposed wire-up):
//!   1. `laiath_fused_f32_add_rms_norm_bf16(hidden_bf16, attn_out_f32, w, out_B, …)`
//!
//! Both paths reduce to `bf16(rms_norm(round_bf16(hidden_bf16) + round_bf16(attn_out_f32), w))`
//! given that the kernel implementations bf16-round both operands before the
//! add (Path A trivially; Path B by construction — see esimd_fused.cpp:597-602
//! which masks the add result down to bf16 bits before squaring).
//!
//! Pass criterion: max_ulp ≤ 4 (matches q8_0_multi_m_equiv_test.rs convention
//! since both paths run on GPU with the same reduction tree shape — rms_norm
//! kernel is shared internally).
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test fused_f32_add_rms_norm_bf16_parity -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0::{
    laiath_esimd_f32_to_bf16_copy,
    laiath_fused_add_rms_norm_bf16,
    laiath_fused_f32_add_rms_norm_bf16,
};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

#[inline]
fn f32_to_bf16(f: f32) -> u16 {
    // Round-to-nearest-even, matching sycl::bfloat16 conversion used inside
    // the kernel's scalar tail (esimd_fused.cpp:606-608).
    let bits = f.to_bits();
    let lsb = (bits >> 16) & 1;
    let rbias = 0x7FFFu32 + lsb;
    ((bits.wrapping_add(rbias)) >> 16) as u16
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Compare two u16 values (bf16 bit patterns) by ULP distance. Same-sign
/// values: |a - b|. Different-sign: 2× ulp_distance counted via 0. We are
/// strict about treating bf16 as a sortable integer mapping (matches the
/// monotone-mapping ULP convention used in IEEE-754 ULP measurements).
fn bf16_ulp_diff(a: u16, b: u16) -> u32 {
    // Map bf16 to a monotone signed key: positive zero / positive numbers
    // keep their bit pattern; negative numbers flip below zero.
    let map = |x: u16| -> i32 {
        if x & 0x8000 != 0 {
            // negative: flip the lower 15 bits, keep sign bit then negate
            -(((x & 0x7FFF) as i32) | 1) // anything below 0x8000 maps below 0
        } else {
            x as i32
        }
    };
    (map(a) - map(b)).unsigned_abs()
}

struct ParityResult {
    max_abs_diff: f32,
    max_rel_diff: f32,
    max_ulp_diff: u32,
    diff_count: usize,
    total: usize,
}

fn run_parity(nrows: usize, ncols: usize, gpu: &GpuDevice) -> ParityResult {
    let n = nrows * ncols;

    // Deterministic synthetic inputs.
    let mut rng: u32 = 0xC0FFEE_42 ^ ((nrows as u32) << 16) ^ (ncols as u32);
    let mut next = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        rng
    };

    // hidden_bf16: small bf16 values in [-1, 1).
    let mut h_hidden_bf16: Vec<u16> = Vec::with_capacity(n);
    for _ in 0..n {
        let r = next();
        let f = ((r >> 16) as f32 - 32768.0) / 32768.0;
        h_hidden_bf16.push(f32_to_bf16(f));
    }

    // attn_out_f32: f32 values in [-1, 1), pre-rounded to bf16 precision.
    // This matches the actual production data path: in the FA Tier A AR
    // decode path, attn_out_f32 is produced by `sync_from_bf16(attn_out_bf16
    // → attn_out_f32)` which is bit-equivalent to bf16-rounding the f32
    // value. Therefore the parity test must use bf16-precision f32 values
    // (not raw f32 with full 23-bit mantissa) — otherwise the unfused path's
    // f32→bf16 rounding loses precision that the fused path retains, and
    // the two paths diverge by up to 2 bf16 ULPs per element (which is
    // semantically correct — fused is MORE accurate — but not bit-identical).
    let mut h_attn_f32: Vec<f32> = Vec::with_capacity(n);
    for _ in 0..n {
        let r = next();
        let f = ((r >> 16) as f32 - 32768.0) / 32768.0;
        // Round to bf16 precision so f32→bf16 and the in-register round
        // produce identical mantissa.
        let bf = f32_to_bf16(f);
        h_attn_f32.push(bf16_to_f32(bf));
    }

    // norm weight: small positive values (typical post_attention_norm scale).
    let mut h_weight: Vec<f32> = Vec::with_capacity(ncols);
    for _ in 0..ncols {
        let r = next();
        let f = 0.5 + ((r >> 16) as f32) / (u16::MAX as f32) * 1.0; // [0.5, 1.5)
        h_weight.push(f);
    }

    let eps = 1e-6_f32;

    // Device buffers.
    let d_hidden_a: DeviceBuffer<u16> = gpu.alloc(n).expect("alloc hidden_a");
    let d_hidden_b: DeviceBuffer<u16> = gpu.alloc(n).expect("alloc hidden_b");
    d_hidden_a.copy_from_host(&h_hidden_bf16).expect("h2d hidden_a");
    d_hidden_b.copy_from_host(&h_hidden_bf16).expect("h2d hidden_b");

    let d_attn_f32: DeviceBuffer<f32> = gpu.alloc(n).expect("alloc attn_f32");
    d_attn_f32.copy_from_host(&h_attn_f32).expect("h2d attn_f32");

    let d_attn_bf16: DeviceBuffer<u16> = gpu.alloc(n).expect("alloc attn_bf16");

    let d_weight: DeviceBuffer<f32> = gpu.alloc(ncols).expect("alloc weight");
    d_weight.copy_from_host(&h_weight).expect("h2d weight");

    let d_out_a: DeviceBuffer<u16> = gpu.alloc(n).expect("alloc out_a");
    let d_out_b: DeviceBuffer<u16> = gpu.alloc(n).expect("alloc out_b");

    // ---- Path A: unfused (f32->bf16 copy + fused_add_rms_norm_bf16) ----
    let rc = unsafe {
        laiath_esimd_f32_to_bf16_copy(
            d_attn_f32.as_ptr(),
            d_attn_bf16.as_mut_ptr(),
            n as i32,
        )
    };
    assert_eq!(rc, 0, "Path A: f32_to_bf16_copy failed (rc={rc})");

    let rc = unsafe {
        laiath_fused_add_rms_norm_bf16(
            d_hidden_a.as_mut_ptr(),
            d_attn_bf16.as_ptr(),
            d_weight.as_ptr(),
            d_out_a.as_mut_ptr(),
            nrows as i32,
            ncols as i32,
            eps,
        )
    };
    assert_eq!(rc, 0, "Path A: fused_add_rms_norm_bf16 failed (rc={rc})");
    gpu.sync();

    // ---- Path B: fused (single laiath_fused_f32_add_rms_norm_bf16) ----
    let rc = unsafe {
        laiath_fused_f32_add_rms_norm_bf16(
            d_hidden_b.as_mut_ptr(),
            d_attn_f32.as_ptr(),
            d_weight.as_ptr(),
            d_out_b.as_mut_ptr(),
            nrows as i32,
            ncols as i32,
            eps,
        )
    };
    assert_eq!(rc, 0, "Path B: fused_f32_add_rms_norm_bf16 failed (rc={rc})");
    gpu.sync();

    // ---- Compare bf16 outputs ----
    let mut h_out_a: Vec<u16> = vec![0; n];
    d_out_a.copy_to_host(&mut h_out_a).expect("d2h out_a");
    let mut h_out_b: Vec<u16> = vec![0; n];
    d_out_b.copy_to_host(&mut h_out_b).expect("d2h out_b");

    let mut max_abs: f32 = 0.0;
    let mut max_rel: f32 = 0.0;
    let mut max_ulp: u32 = 0;
    let mut diff_count: usize = 0;
    let mut first_diffs: Vec<(usize, u16, u16, u32)> = Vec::new();
    for i in 0..n {
        let a16 = h_out_a[i];
        let b16 = h_out_b[i];
        if a16 != b16 {
            diff_count += 1;
            let af = bf16_to_f32(a16);
            let bf = bf16_to_f32(b16);
            let diff = (af - bf).abs();
            let denom = af.abs().max(bf.abs()).max(1e-6);
            let rel = diff / denom;
            let ulp = bf16_ulp_diff(a16, b16);
            if diff > max_abs { max_abs = diff; }
            if rel > max_rel { max_rel = rel; }
            if ulp > max_ulp { max_ulp = ulp; }
            if first_diffs.len() < 8 {
                first_diffs.push((i, a16, b16, ulp));
            }
        }
    }

    if !first_diffs.is_empty() {
        eprintln!("[parity] first {} diffs (idx, A_bf16, B_bf16, ulp):", first_diffs.len());
        for (idx, a, b, u) in &first_diffs {
            eprintln!(
                "  i={idx} A=0x{a:04X} ({:.6}) B=0x{b:04X} ({:.6}) ulp={u}",
                bf16_to_f32(*a), bf16_to_f32(*b),
            );
        }
    }

    ParityResult {
        max_abs_diff: max_abs,
        max_rel_diff: max_rel,
        max_ulp_diff: max_ulp,
        diff_count,
        total: n,
    }
}

fn check_shape(nrows: usize, ncols: usize) {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[parity] device: {}", gpu.device_name());
    eprintln!("[parity] running shape nrows={nrows} ncols={ncols}");
    let r = run_parity(nrows, ncols, &gpu);
    eprintln!(
        "[parity] nrows={nrows} ncols={ncols} divergent={}/{} max_abs_diff={:.6e} max_rel_diff={:.6e} max_ulp_diff={}",
        r.diff_count, r.total, r.max_abs_diff, r.max_rel_diff, r.max_ulp_diff,
    );
    // Pass criterion (matches q8_0_multi_m_equiv_test.rs convention for
    // GPU-vs-GPU same-tree comparisons): max_ulp ≤ 4. Both paths converge
    // to bf16(round_bf16(h)+round_bf16(a)) so we expect 0 in practice.
    assert!(
        r.max_ulp_diff <= 4,
        "fused vs unfused divergent: nrows={nrows} ncols={ncols} max_ulp={} > 4 \
         (max_abs={:.6e}, max_rel={:.6e}, divergent={}/{})",
        r.max_ulp_diff, r.max_abs_diff, r.max_rel_diff, r.diff_count, r.total,
    );
}

// AR decode (seq=1).
#[test]
fn fused_f32_add_rms_norm_bf16_parity_m1() {
    check_shape(1, 2048);
}

// MTP-verify-ish (seq=4).
#[test]
fn fused_f32_add_rms_norm_bf16_parity_m4() {
    check_shape(4, 2048);
}

// Larger seq (verify path).
#[test]
fn fused_f32_add_rms_norm_bf16_parity_m8() {
    check_shape(8, 2048);
}

// Largest realistic FA path (e.g., mixed batched verify).
#[test]
fn fused_f32_add_rms_norm_bf16_parity_m16() {
    check_shape(16, 2048);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
