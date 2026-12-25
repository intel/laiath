// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Correctness A/B: naive vs ROWS=4-tiled Gemma 4 fused gate+up+GeGLU kernel.
//!
//! Targets:
//!   `laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in`        (naive)
//!   `laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4`  (ROWS=4)
//! Source: `laiath/crates/laiath-kernels/sycl/esimd_moe_batched.cpp:1193,4926`
//!
//! Shape: real Gemma 4 26B-A4B decode fast path (moe_gemma4.rs seq_len==1):
//!   rows_half = 704 (intermediate), ncols = 2816 (hidden, blocks_per_row=11),
//!   n_batch = top_k = 8, expert_indices random in [0, 128).
//! blocks_per_row=11 is deliberately odd/prime-ish to catch any K-split-style
//! truncation bug class (per the ROWS=4 kernel's design-doc concern).
//!
//! Not bit-identical by construction (different accumulation order/FMA
//! scheduling between the two kernels) — the bar is cossim > 0.999.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/2026.1/bin:/c/Program Files (x86)/Intel/oneAPI/compiler/2026.1/bin:/c/Program Files (x86)/Intel/oneAPI/ocloc/2026.1/bin:$PATH"
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test moe_gemma4_geglu_rows4_harness -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;

const ROWS_HALF: usize = 704;   // intermediate
const NCOLS: usize = 2816;      // hidden
const TOP_K: usize = 8;
const N_EXPERTS: usize = 128;
const QK_K: usize = 256;
const Q4K_BLK: usize = 144;

/// Raw bytes of a single Q4_K 256-element super-block — deterministic LCG.
fn make_q4k_block(seed: u64) -> [u8; 144] {
    let mut s = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    let mut out = [0u8; 144];
    let dbits: u16 = 0x3000 + (seed as u16 & 0x01FF);
    let dminbits: u16 = 0x2E00 + (seed as u16 & 0x01FF);
    out[0..2].copy_from_slice(&dbits.to_le_bytes());
    out[2..4].copy_from_slice(&dminbits.to_le_bytes());
    for i in 0..12 {
        s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
        out[4 + i] = (s >> 33) as u8;
    }
    for i in 0..128 {
        s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
        out[16 + i] = (s >> 33) as u8;
    }
    out
}

/// Packed [n_experts * rows_full * blocks_per_row] Q4_K tensor (fused
/// gate+up single-buffer layout: rows_full = 2 * rows_half per expert).
fn make_packed_tensor(n_experts: usize, rows_full: usize, ncols: usize, seed_base: u64) -> Vec<u8> {
    let blocks_per_row = ncols / QK_K;
    let n_blocks = n_experts * rows_full * blocks_per_row;
    let mut out = vec![0u8; n_blocks * Q4K_BLK];
    for b in 0..n_blocks {
        let blk = make_q4k_block(seed_base.wrapping_add(b as u64));
        out[b * Q4K_BLK..(b + 1) * Q4K_BLK].copy_from_slice(&blk);
    }
    out
}

fn split_q4k_to_soa(packed: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let n_blk = packed.len() / Q4K_BLK;
    let mut d    = Vec::with_capacity(n_blk * 2);
    let mut dmin = Vec::with_capacity(n_blk * 2);
    let mut sc   = Vec::with_capacity(n_blk * 12);
    let mut qs   = Vec::with_capacity(n_blk * 128);
    for b in 0..n_blk {
        let src = &packed[b * Q4K_BLK..(b + 1) * Q4K_BLK];
        d   .extend_from_slice(&src[0..2]);
        dmin.extend_from_slice(&src[2..4]);
        sc  .extend_from_slice(&src[4..16]);
        qs  .extend_from_slice(&src[16..144]);
    }
    (d, dmin, sc, qs)
}

fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }

/// Small deterministic PRNG for expert indices — no external rand crate dep.
struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
        (self.0 >> 33) as u32
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_gemma4_geglu_naive_vs_rows4() {
    let gpu = GpuDevice::init().expect("GPU init");

    let rows_full = 2 * ROWS_HALF;
    let packed = make_packed_tensor(N_EXPERTS, rows_full, NCOLS, 0xC0FFEE);
    let (d_h, dmin_h, sc_h, qs_h) = split_q4k_to_soa(&packed);

    // Random bf16 activation, [n_batch, ncols].
    let input_bf16: Vec<u16> = (0..TOP_K * NCOLS)
        .map(|i| f32_to_bf16(((i as f32) * 0.0037).sin() * 0.5))
        .collect();

    // Random expert indices in [0, N_EXPERTS).
    let mut rng = Lcg(0x5EED_1234_ABCD_EF01);
    let expert_indices: Vec<i32> = (0..TOP_K)
        .map(|_| (rng.next_u32() % N_EXPERTS as u32) as i32)
        .collect();

    let d_d    = gpu.alloc::<u8>(d_h.len()).unwrap();    d_d.copy_from_host(&d_h).unwrap();
    let d_dmin = gpu.alloc::<u8>(dmin_h.len()).unwrap(); d_dmin.copy_from_host(&dmin_h).unwrap();
    let d_sc   = gpu.alloc::<u8>(sc_h.len()).unwrap();   d_sc.copy_from_host(&sc_h).unwrap();
    let d_qs   = gpu.alloc::<u8>(qs_h.len()).unwrap();   d_qs.copy_from_host(&qs_h).unwrap();
    let d_idx  = gpu.alloc::<i32>(TOP_K).unwrap();       d_idx.copy_from_host(&expert_indices).unwrap();
    let d_in   = gpu.alloc::<u16>(input_bf16.len()).unwrap(); d_in.copy_from_host(&input_bf16).unwrap();
    let d_out_naive = gpu.alloc::<f32>(TOP_K * ROWS_HALF).unwrap();
    let d_out_rows4 = gpu.alloc::<f32>(TOP_K * ROWS_HALF).unwrap();

    unsafe {
        let rc = laiath_kernels::dequant_q4_0::laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in(
            d_d.as_ptr(), d_dmin.as_ptr(), d_sc.as_ptr(), d_qs.as_ptr(),
            d_idx.as_ptr(), d_in.as_ptr(), d_out_naive.as_mut_ptr(),
            ROWS_HALF as i32, NCOLS as i32, TOP_K as i32,
        );
        assert_eq!(rc, 0, "naive kernel rc={rc}");
    }
    unsafe {
        let rc = laiath_kernels::dequant_q4_0::laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4(
            d_d.as_ptr(), d_dmin.as_ptr(), d_sc.as_ptr(), d_qs.as_ptr(),
            d_idx.as_ptr(), d_in.as_ptr(), d_out_rows4.as_mut_ptr(),
            ROWS_HALF as i32, NCOLS as i32, TOP_K as i32,
        );
        assert_eq!(rc, 0, "rows4 kernel rc={rc}");
    }

    let mut out_naive = vec![0f32; TOP_K * ROWS_HALF];
    let mut out_rows4 = vec![0f32; TOP_K * ROWS_HALF];
    d_out_naive.copy_to_host(&mut out_naive).unwrap();
    d_out_rows4.copy_to_host(&mut out_rows4).unwrap();

    let nan_naive = out_naive.iter().filter(|v| v.is_nan()).count();
    let nan_rows4 = out_rows4.iter().filter(|v| v.is_nan()).count();
    assert_eq!(nan_naive, 0, "naive output has {} NaNs", nan_naive);
    assert_eq!(nan_rows4, 0, "rows4 output has {} NaNs", nan_rows4);

    let mut dot = 0f64;
    let mut norm_a = 0f64;
    let mut norm_b = 0f64;
    let mut sum_sq_diff = 0f64;
    let mut ref_sq = 0f64;
    for i in 0..out_naive.len() {
        let a = out_naive[i] as f64;
        let b = out_rows4[i] as f64;
        dot += a * b;
        norm_a += a * a;
        norm_b += b * b;
        sum_sq_diff += (a - b) * (a - b);
        ref_sq += a * a;
    }
    let cossim = dot / (norm_a.sqrt() * norm_b.sqrt() + 1e-30);
    let rel_rms = (sum_sq_diff / (ref_sq + 1e-30)).sqrt();

    println!(
        "correctness_gemma4_geglu_naive_vs_rows4: cossim={:.6} rel_rms={:.3e}  \
         (rows_half={ROWS_HALF} ncols={NCOLS} blocks_per_row={} top_k={TOP_K})",
        cossim, rel_rms, NCOLS / QK_K,
    );

    assert!(cossim > 0.999, "cossim {cossim} <= 0.999 threshold — suspect rows4 correctness bug");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
