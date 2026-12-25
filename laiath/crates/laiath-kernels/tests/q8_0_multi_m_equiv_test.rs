// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Bisect helper for the UD-Q4_K_M batched-decode wrong-output bug
//! (laiath-core/tests/cb_batch_n_ud_equiv_test.rs reveals divergence).
//!
//! Hypothesis under test: `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m`
//! (multi-M, the variant called by `utils::quant_matvec_bf16in_kq_m`
//! at N≥2) does NOT produce the same output as M sequential calls of
//! `laiath_esimd_dequant_matvec_q8_0_soa_bf16in` (single-M, used by N=1
//! decode path). If divergent, the multi-M kernel is the root cause of
//! the UD batched-decode regression.
//!
//! Test is dtype-isolated (synthetic Q8_0 weights) and weight-isolated
//! (same bytes feed both kernels) — narrows the bug to ESIMD multi-M
//! vs single-M arithmetic, eliminating session/dispatch confounds.
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test q8_0_multi_m_equiv_test -- --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::{
    laiath_esimd_dequant_matvec_q8_0_soa_bf16in,
    laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m,
};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const Q8_0_BLK: i32 = 32;

fn f32_to_fp16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = (((bits >> 23) & 0xff) as i32) - 127 + 15;
    let mant = bits & 0x7fffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let m10 = (mant >> 13) as u16;
    sign | ((exp as u16) << 10) | m10
}

fn f32_to_bf16(f: f32) -> u16 {
    (f.to_bits() >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[test]
fn q8_0_multi_m_matches_single_m_sequential() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[q8m] device: {}", gpu.device_name());

    // Shape mirrors a real Qwen3.6 GDN attn_qkv projection under UD-Q4_K_M:
    //   nrows = qkv_dim = 4096 (or any % 32, % 1024 ok)
    //   ncols = hidden = 2048
    //   m = 4 (WL-09 N=4)
    // Both nrows and ncols hit the dispatch_q8_0_bf16in_m<512, 2, float> arm.
    const NROWS: i32 = 4096;
    const NCOLS: i32 = 2048;
    const M: i32 = 4;
    let nrows_us = NROWS as usize;
    let ncols_us = NCOLS as usize;
    let m_us = M as usize;
    let blocks_per_row = (NCOLS / Q8_0_BLK) as usize;

    // ---- Synthetic Q8_0 weights ----
    // SOA layout (matches q8_0_kq_view in weights.rs):
    //   scales: fp16 [nrows, blocks_per_row]
    //   values: i8   [nrows, ncols]   (NCOLS values per row, 32 per block)
    let mut rng: u32 = 0xDEADBEEF;
    let next = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        *rng
    };
    let scales_count = nrows_us * blocks_per_row;
    let values_count = nrows_us * ncols_us;
    let mut h_scales: Vec<u16> = Vec::with_capacity(scales_count);
    for _ in 0..scales_count {
        let f = 0.005 + ((next(&mut rng) >> 16) as f32) / (u32::MAX as f32) * 0.01;
        h_scales.push(f32_to_fp16(f));
    }
    let mut h_values: Vec<i8> = Vec::with_capacity(values_count);
    for _ in 0..values_count {
        let r = next(&mut rng);
        let v = ((r >> 8) & 0xff) as i32 - 128; // signed [-128, 127]
        h_values.push(v as i8);
    }

    let d_scales: DeviceBuffer<u16> = gpu.alloc(scales_count).expect("alloc scales");
    d_scales.copy_from_host(&h_scales).expect("upload scales");
    let d_values: DeviceBuffer<i8> = gpu.alloc(values_count).expect("alloc values");
    d_values.copy_from_host(&h_values).expect("upload values");

    // ---- Synthetic input [M, NCOLS] in bf16 ----
    let mut h_input: Vec<u16> = Vec::with_capacity(m_us * ncols_us);
    for _ in 0..(m_us * ncols_us) {
        let r = next(&mut rng);
        let f = ((r >> 16) as f32 - 32768.0) / 32768.0; // [-1, 1)
        h_input.push(f32_to_bf16(f));
    }
    let d_input: DeviceBuffer<u16> = gpu.alloc(m_us * ncols_us).expect("alloc input");
    d_input.copy_from_host(&h_input).expect("upload input");

    // ---- Path A: single-M kernel called M times ----
    // Output layout per single-M call: [nrows] f32. Stack them into [M, nrows].
    let d_output_single: DeviceBuffer<f32> = gpu.alloc(m_us * nrows_us).expect("alloc out single");
    for mi in 0..M {
        let in_offset = (mi as usize) * ncols_us;
        let out_offset = (mi as usize) * nrows_us;
        let in_ptr = unsafe { d_input.as_ptr().add(in_offset) };
        let out_ptr = unsafe { d_output_single.as_mut_ptr().add(out_offset) };
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q8_0_soa_bf16in(
                d_scales.as_ptr() as *const u8,
                d_values.as_ptr() as *const u8,
                in_ptr,
                out_ptr,
                NROWS,
                NCOLS,
            )
        };
        assert_eq!(rc, 0, "single-M kernel returned rc={rc} at mi={mi}");
    }
    gpu.sync();

    // ---- Path B: multi-M kernel called once with M=4 ----
    // Output layout: [M, nrows] f32 — same as Path A's stacked output.
    let d_output_multi: DeviceBuffer<f32> = gpu.alloc(m_us * nrows_us).expect("alloc out multi");
    let rc = unsafe {
        laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
            d_scales.as_ptr() as *const u8,
            d_values.as_ptr() as *const u8,
            d_input.as_ptr(),
            d_output_multi.as_mut_ptr(),
            NROWS,
            NCOLS,
            M,
        )
    };
    assert_eq!(rc, 0, "multi-M kernel returned rc={rc}");
    gpu.sync();

    // ---- Compare ----
    let mut h_single: Vec<f32> = vec![0.0; m_us * nrows_us];
    d_output_single.copy_to_host(&mut h_single).expect("d2h single");
    let mut h_multi: Vec<f32> = vec![0.0; m_us * nrows_us];
    d_output_multi.copy_to_host(&mut h_multi).expect("d2h multi");

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut diff_count = 0usize;
    let mut first_diffs: Vec<(usize, usize, f32, f32)> = Vec::new();
    for mi in 0..m_us {
        for n in 0..nrows_us {
            let idx = mi * nrows_us + n;
            let s = h_single[idx];
            let mt = h_multi[idx];
            let diff = (s - mt).abs();
            let denom = s.abs().max(1e-6);
            let rel = diff / denom;
            if diff > 0.0 {
                diff_count += 1;
                if first_diffs.len() < 10 {
                    first_diffs.push((mi, n, s, mt));
                }
            }
            if diff > max_abs {
                max_abs = diff;
            }
            if rel > max_rel {
                max_rel = rel;
            }
        }
    }

    eprintln!(
        "[q8m] M={M} nrows={NROWS} ncols={NCOLS} total_elements={} divergent={} max_abs_diff={} max_rel_diff={}",
        m_us * nrows_us,
        diff_count,
        max_abs,
        max_rel
    );
    if !first_diffs.is_empty() {
        eprintln!("[q8m] first {} diffs (mi, n, single, multi):", first_diffs.len());
        for (mi, n, s, mt) in &first_diffs {
            eprintln!("  mi={mi} n={n} single={s} multi={mt} delta={}", (s - mt).abs());
        }
    }

    // bf16 ULP tolerance: any value with |delta| > 1e-3 * max(|single|, 1) is suspect.
    // For a clean (multi == sum-of-singles) implementation we expect delta == 0.0
    // (same input bytes, same op, deterministic GPU).
    assert_eq!(
        diff_count, 0,
        "Q8_0 multi-M and single-M produce divergent output — likely root cause of UD batched-decode bug. \
         {} of {} elements differ (max_abs={}, max_rel={})",
        diff_count,
        m_us * nrows_us,
        max_abs,
        max_rel,
    );

    // Sanity: outputs should not all be zero.
    let nonzero: usize = h_multi.iter().filter(|&&v| v != 0.0).count();
    assert!(
        nonzero > (m_us * nrows_us) / 4,
        "multi-M output looks dead: only {nonzero} non-zero elements out of {}",
        m_us * nrows_us
    );

    let _ = bf16_to_f32; // keep import live for future variants
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
