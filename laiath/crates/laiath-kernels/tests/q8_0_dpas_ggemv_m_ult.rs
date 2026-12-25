// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Correctness ULT for the DPAS-fp16 Q8_0 m-batched GEMV kernels widened to
//! m in 1..=32 by PR #906 (sdp-nsession-dpas-unify):
//!   `laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf`      (f32 output)
//!   `laiath_esimd_dpas_ggemv_q8_0_m_bf16io_fp16_lgrf` (bf16 output)
//! (source: `laiath/crates/laiath-kernels/sycl/esimd_dpas_ggemv_q8_0_m_lgrf.cpp`)
//!
//! Gap: PR #906 widened M_SUBS to {1,2} (m<=16 vs 17<=m<=32) but shipped with
//! NO correctness ULT covering the full m range or all three K_BLK selector
//! arms ({256,128,32} chosen from ncols%{256,128}, see
//! `laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf` dispatch). Only perf benches (since removed)
//! exercised this kernel family before this file.
//!
//! Idiom (same as `q4k_proj_m_harness.rs::correctness_q4k_proj_multi_m`): the
//! batched `_m` kernel dispatch must be BIT-IDENTICAL to running the m=1
//! kernel sequentially m times, for every m in 1..=32. This is stronger than
//! (and does not need) a CPU fp32 reference — the kernel's own comments
//! guarantee M_SUBS=1 reduces to the "original m<=16 kernel body bit-for-bit"
//! and M_SUBS=2 shares (not re-derives) the per-kb w_tile dequant across
//! sub-tiles, so any per-lane FMA reordering or dequant divergence between
//! m=1 and m>1 dispatch shows up as a nonzero bit diff here.
//!
//! K_BLK selector arms covered (dispatch_q8_0_dpas_m_fp16 in the .cpp):
//!   ncols=2048 (%256==0)              -> K_BLK=256
//!   ncols=384  (%128==0, %256!=0)     -> K_BLK=128
//!   ncols=96   (%32==0,  %128!=0)     -> K_BLK=32
//! nrows=64 (multiple of N_TILE=8) for all three shapes.
//!
//! Run:
//!   . <path-to>/oneapi_env.sh
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q8_0_dpas_ggemv_m_ult -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::{
    laiath_esimd_dpas_ggemv_q8_0_m_bf16io_fp16_lgrf, laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf,
};
use laiath_kernels::gpu::GpuDevice;

const Q8_0_BLK: usize = 32;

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

fn make_q8_0_soa(nrows: usize, ncols: usize, seed: u32) -> (Vec<u16>, Vec<i8>) {
    let blocks_per_row = ncols / Q8_0_BLK;
    let mut rng: u32 = seed;
    let mut next = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        *rng
    };
    let mut h_scales: Vec<u16> = Vec::with_capacity(nrows * blocks_per_row);
    for _ in 0..(nrows * blocks_per_row) {
        let f = 0.005 + ((next(&mut rng) >> 16) as f32) / (u32::MAX as f32) * 0.01;
        h_scales.push(f32_to_fp16(f));
    }
    let mut h_values: Vec<i8> = Vec::with_capacity(nrows * ncols);
    for _ in 0..(nrows * ncols) {
        let r = next(&mut rng);
        let v = ((r >> 8) & 0xff) as i32 - 128;
        h_values.push(v as i8);
    }
    (h_scales, h_values)
}

// ---------- multi-M correctness: DPAS _m kernel must be bit-identical to m=1
// sequential, swept across the full m range and all 3 K_BLK selector arms ----
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_q8_0_dpas_ggemv_multi_m_fp16() {
    let gpu = GpuDevice::init().unwrap();
    // Cover all 3 K_BLK selector arms: 256 (ncols%256==0), 128 (ncols%128==0,
    // %256!=0), 32 (fallback, ncols%32==0 only). nrows=64 is a multiple of
    // N_TILE=8 for all three.
    for &(nrows, ncols, k_blk) in &[
        (64usize, 2048usize, 256),
        (64usize, 384usize, 128),
        (64usize, 96usize, 32),
    ] {
        let (h_scales, h_values) = make_q8_0_soa(nrows, ncols, 0xD8A5 ^ (ncols as u32));
        let d_scales = gpu.alloc::<u16>(h_scales.len()).unwrap();
        d_scales.copy_from_host(&h_scales).unwrap();
        let d_values = gpu.alloc::<i8>(h_values.len()).unwrap();
        d_values.copy_from_host(&h_values).unwrap();

        // Full m sweep, 1..=32 (M_SUBS=1 for m<=16, M_SUBS=2 for 17<=m<=32).
        for m in 1usize..=32 {
            let mut input: Vec<u16> = Vec::with_capacity(m * ncols);
            for mi in 0..m {
                for i in 0..ncols {
                    input.push(f32_to_bf16((((i + mi * 7) as f32) * 0.013).sin()));
                }
            }
            let d_in = gpu.alloc::<u16>(m * ncols).unwrap();
            d_in.copy_from_host(&input).unwrap();
            let d_out_m = gpu.alloc::<f32>(m * nrows).unwrap();

            unsafe {
                let rc = laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf(
                    d_scales.as_ptr() as *const u8,
                    d_values.as_ptr() as *const u8,
                    d_in.as_ptr(),
                    d_out_m.as_mut_ptr(),
                    nrows as i32,
                    ncols as i32,
                    m as i32,
                );
                assert_eq!(rc, 0, "K_BLK={k_blk} m={m} multi-M DPAS kernel rc");
            }
            let mut out_m = vec![0f32; m * nrows];
            d_out_m.copy_to_host(&mut out_m).unwrap();

            // Reference: m=1 dispatch called sequentially, once per row.
            for mi in 0..m {
                let row_in = &input[mi * ncols..(mi + 1) * ncols];
                let d_in1 = gpu.alloc::<u16>(ncols).unwrap();
                d_in1.copy_from_host(row_in).unwrap();
                let d_out1 = gpu.alloc::<f32>(nrows).unwrap();
                unsafe {
                    let rc = laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf(
                        d_scales.as_ptr() as *const u8,
                        d_values.as_ptr() as *const u8,
                        d_in1.as_ptr(),
                        d_out1.as_mut_ptr(),
                        nrows as i32,
                        ncols as i32,
                        1,
                    );
                    assert_eq!(rc, 0);
                }
                let mut out1 = vec![0f32; nrows];
                d_out1.copy_to_host(&mut out1).unwrap();

                let mut mism = 0usize;
                let mut worst = 0f32;
                for n in 0..nrows {
                    let a = out_m[mi * nrows + n];
                    let b = out1[n];
                    if a.to_bits() != b.to_bits() {
                        mism += 1;
                        worst = worst.max((a - b).abs());
                    }
                }
                assert_eq!(
                    mism, 0,
                    "K_BLK={k_blk} ncols={ncols} m={m} row {mi}: {mism} bit-mismatches vs \
                     m=1 sequential (worst abs {worst:.3e}) — DPAS _m kernel is NOT \
                     bit-identical to m=1 sequential"
                );
            }
        }
        println!(
            "  [dpas_q8_0_fp16 K_BLK={k_blk} ncols={ncols}] m=1..32: bit-identical to \
             m=1 sequential"
        );
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_q8_0_dpas_ggemv_multi_m_bf16io() {
    let gpu = GpuDevice::init().unwrap();
    for &(nrows, ncols, k_blk) in &[
        (64usize, 2048usize, 256),
        (64usize, 384usize, 128),
        (64usize, 96usize, 32),
    ] {
        let (h_scales, h_values) = make_q8_0_soa(nrows, ncols, 0xB016 ^ (ncols as u32));
        let d_scales = gpu.alloc::<u16>(h_scales.len()).unwrap();
        d_scales.copy_from_host(&h_scales).unwrap();
        let d_values = gpu.alloc::<i8>(h_values.len()).unwrap();
        d_values.copy_from_host(&h_values).unwrap();

        for m in 1usize..=32 {
            let mut input: Vec<u16> = Vec::with_capacity(m * ncols);
            for mi in 0..m {
                for i in 0..ncols {
                    input.push(f32_to_bf16((((i + mi * 7) as f32) * 0.013).sin()));
                }
            }
            let d_in = gpu.alloc::<u16>(m * ncols).unwrap();
            d_in.copy_from_host(&input).unwrap();
            let d_out_m = gpu.alloc::<u16>(m * nrows).unwrap();

            unsafe {
                let rc = laiath_esimd_dpas_ggemv_q8_0_m_bf16io_fp16_lgrf(
                    d_scales.as_ptr() as *const u8,
                    d_values.as_ptr() as *const u8,
                    d_in.as_ptr(),
                    d_out_m.as_mut_ptr(),
                    nrows as i32,
                    ncols as i32,
                    m as i32,
                );
                assert_eq!(rc, 0, "K_BLK={k_blk} m={m} multi-M DPAS bf16io kernel rc");
            }
            let mut out_m = vec![0u16; m * nrows];
            d_out_m.copy_to_host(&mut out_m).unwrap();

            // Reference: m=1 dispatch called sequentially, once per row.
            for mi in 0..m {
                let row_in = &input[mi * ncols..(mi + 1) * ncols];
                let d_in1 = gpu.alloc::<u16>(ncols).unwrap();
                d_in1.copy_from_host(row_in).unwrap();
                let d_out1 = gpu.alloc::<u16>(nrows).unwrap();
                unsafe {
                    let rc = laiath_esimd_dpas_ggemv_q8_0_m_bf16io_fp16_lgrf(
                        d_scales.as_ptr() as *const u8,
                        d_values.as_ptr() as *const u8,
                        d_in1.as_ptr(),
                        d_out1.as_mut_ptr(),
                        nrows as i32,
                        ncols as i32,
                        1,
                    );
                    assert_eq!(rc, 0);
                }
                let mut out1 = vec![0u16; nrows];
                d_out1.copy_to_host(&mut out1).unwrap();

                let mut mism = 0usize;
                for n in 0..nrows {
                    if out_m[mi * nrows + n] != out1[n] {
                        mism += 1;
                    }
                }
                assert_eq!(
                    mism, 0,
                    "K_BLK={k_blk} ncols={ncols} m={m} row {mi}: {mism} bit-mismatches (bf16) \
                     vs m=1 sequential — DPAS bf16io _m kernel is NOT bit-identical to \
                     m=1 sequential"
                );
            }
        }
        println!(
            "  [dpas_q8_0_bf16io K_BLK={k_blk} ncols={ncols}] m=1..32: bit-identical to \
             m=1 sequential"
        );
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
