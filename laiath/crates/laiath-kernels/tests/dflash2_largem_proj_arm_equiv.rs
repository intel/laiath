// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Cross-arm equivalence gate for ADR-011 Phase B's Q4_K projection dispatch.
//!
//! WHY THIS EXISTS: Phase B migrates DFlash2's three unbounded-M draft tensors
//! (`k_proj`, `v_proj`, `fc`) to Q4_K SOA-resident weights, dispatched by
//! `drafts/dflash.rs::run_proj_quant` across TWO different kernels depending on
//! M:
//!   * m <= 64  -> `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist`,
//!     chunked at 32 rows/dispatch (the Phase A SOA GEMV arm).
//!   * m >  64  -> `laiath_onednn_prefill_dense_q4_k` (the target model's own
//!     large-M prefill arm: dequant Q4_K -> bf16 scratch, then a
//!     oneDNN bf16 x bf16 GEMM).
//!
//! Phase B rests entirely on the claim that these two kernels compute the SAME
//! projection under the SAME `(nrows=N, ncols=K)` / `[m,K] in` / `[m,N] out`
//! layout convention. They were written for different call sites and take their
//! shape args in a DIFFERENT ORDER at the FFI boundary — the SOA kernel takes
//! `(nrows, ncols, m)`, the oneDNN one takes `(M, N, K)`. Getting that mapping
//! wrong is the single highest-risk failure mode of the whole change, and it is
//! SILENT: a transposed/swapped-dim dispatch still returns rc=0 and still fills
//! the output buffer, it just fills it with garbage. That garbage would then be
//! laundered through the draft's accept/reject step and show up only as a
//! degraded accept length, which is exactly the metric Phase B is supposed to
//! hold constant — i.e. the bug would be invisible to its own pass bar.
//!
//! The two arms are NOT bit-identical and are not expected to be: oneDNN rounds
//! the dequantized weight to bf16 (8 mantissa bits) before the GEMM, while the
//! ESIMD SOA kernel dequants at higher effective precision and accumulates in
//! f32. So the gate here is NOT bitwise. It is cosine similarity, which cleanly
//! separates the two regimes we care about:
//!   * a layout/orientation bug   -> cos ~ 0
//!   * honest bf16 weight rounding -> cos > 0.999
//!     The measured per-arm relative delta is also printed, so the numeric size of
//!     the discontinuity at the M=64/65 threshold is on the record rather than
//!     assumed.
//!
//! Run:
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test dflash2_largem_proj_arm_equiv -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;

const QK_K: usize = 256;

fn f32_to_f16(x: f32) -> u16 { half::f16::from_f32(x).to_bits() }
fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *seed
}

fn urand(seed: &mut u64) -> f32 {
    ((lcg(seed) >> 32) as u32 as f32) / (u32::MAX as f32)
}

/// Q4_K SOA fixture for `[nrows, ncols]` -> (d, dmin, scales, qs), matching
/// `weights::split_q4k_to_soa`'s plane layout: d/dmin are fp16 [n_blocks],
/// scales u8 [n_blocks*12], qs u8 [n_blocks*128].
fn make_q4k_soa(nrows: usize, ncols: usize, seed_base: u64)
    -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)
{
    let bpr = ncols / QK_K;
    let n_blk = nrows * bpr;
    let mut d    = Vec::with_capacity(n_blk * 2);
    let mut dmin = Vec::with_capacity(n_blk * 2);
    let mut sc   = Vec::with_capacity(n_blk * 12);
    let mut qs   = Vec::with_capacity(n_blk * 128);
    let mut s = seed_base;
    for _ in 0..n_blk {
        for _ in 0..12  { sc.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..128 { qs.push((lcg(&mut s) >> 24) as u8); }
        let dv  = 0.001_f32  + urand(&mut s) * 0.002;
        let dmv = 0.0005_f32 + urand(&mut s) * 0.001;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
        dmin.extend_from_slice(&f32_to_f16(dmv).to_le_bytes());
    }
    (d, dmin, sc, qs)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0f64;
    let mut na = 0f64;
    let mut nb = 0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na  += x as f64 * x as f64;
        nb  += y as f64 * y as f64;
    }
    if na == 0.0 || nb == 0.0 { return 0.0; }
    dot / (na.sqrt() * nb.sqrt())
}

/// Mean |a-b| / rms(a) — a scale-free size for the cross-arm delta.
fn rel_delta(a: &[f32], b: &[f32]) -> f64 {
    let mut abs = 0f64;
    let mut sq = 0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        abs += (x as f64 - y as f64).abs();
        sq  += x as f64 * x as f64;
    }
    let rms = (sq / a.len() as f64).sqrt();
    if rms == 0.0 { return f64::INFINITY; }
    (abs / a.len() as f64) / rms
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dflash2_q4k_proj_soa_vs_onednn_largem_equiv() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[phaseB-arm-equiv] device: {}", gpu.device_name());

    // DFlash2's real Phase B shapes (ADR-009 §5.4 / ADR-011 Phase B):
    //   k_proj / v_proj : nrows = n_kv*hd = 8*128 = 1024, ncols = hidden = 5120
    //   fc              : nrows = hidden  = 5120,         ncols = n_extract*hidden
    //                     = 5*5120 = 25600  (100 Q4_K blocks/row -- the deepest
    //                     K any Q4_K SOA call in this codebase performs, hence
    //                     worth covering explicitly rather than by analogy to
    //                     Phase A's deepest case, down_proj's K=17408)
    let shapes: [(usize, usize, &str); 2] = [
        (1024, 5120,  "k_proj/v_proj"),
        (5120, 25600, "fc"),
    ];

    // M values straddling `run_proj_quant`'s PROJ_ONEDNN_M_THRESHOLD = 64.
    // 8 = the noise-side q_len (Phase A's fixed width, must keep working on the
    // SOA arm); 64/65 = the exact threshold boundary, where a discontinuity
    // would live; 512 = a representative cold-request `new_rows`.
    let m_values: [usize; 5] = [8, 32, 64, 65, 512];

    let mut failures: Vec<String> = Vec::new();

    for &(nrows, ncols, label) in &shapes {
        let (d, dmin, sc, qs) = make_q4k_soa(nrows, ncols, 0x5EED_1234);
        let d_d    = gpu.alloc::<u8>(d.len()).unwrap();    d_d.copy_from_host(&d).unwrap();
        let d_dmin = gpu.alloc::<u8>(dmin.len()).unwrap(); d_dmin.copy_from_host(&dmin).unwrap();
        let d_sc   = gpu.alloc::<u8>(sc.len()).unwrap();   d_sc.copy_from_host(&sc).unwrap();
        let d_qs   = gpu.alloc::<u8>(qs.len()).unwrap();   d_qs.copy_from_host(&qs).unwrap();

        for &m in &m_values {
            // Activations: bf16 approx-normal rows, like a post-rms_norm hidden
            // state. `[m, ncols]` row-major -- the layout BOTH arms document.
            let mut s = 0xC0FFEE_u64 ^ (m as u64);
            let mut act: Vec<u16> = Vec::with_capacity(m * ncols);
            for _ in 0..(m * ncols) {
                let g = urand(&mut s) + urand(&mut s) + urand(&mut s) + urand(&mut s) - 2.0;
                act.push(f32_to_bf16(g));
            }
            let d_in = gpu.alloc::<u16>(m * ncols).unwrap();
            d_in.copy_from_host(&act).unwrap();

            // ---- leg A: SOA GEMV, chunked at 15 exactly as run_proj_quant's
            // PROJ_SOA_MAX_M_PER_DISPATCH does. 15 is the Q4_K `_bf16in_m`
            // kernel's true hard limit -- it returns rc=-1 at m=16+, which is
            // why the production dispatcher (`quant_matvec_bf16in_kq_m`)
            // recursively halves anything above it rather than passing it
            // through. Chunking is numerically free here: each output row is an
            // independent dot product, so which rows share a dispatch does not
            // change any row's result.
            let d_out_soa = gpu.alloc::<f32>(m * nrows).unwrap();
            {
                let mut row = 0usize;
                while row < m {
                    let chunk = (m - row).min(15);
                    let rc = unsafe {
                        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist(
                            d_d.as_ptr(), d_dmin.as_ptr(), d_sc.as_ptr(), d_qs.as_ptr(),
                            d_in.as_ptr().add(row * ncols),
                            d_out_soa.as_mut_ptr().add(row * nrows),
                            nrows as i32, ncols as i32, chunk as i32,
                        )
                    };
                    assert_eq!(rc, 0, "{label} m={m}: SOA arm rc (chunk={chunk})");
                    row += chunk;
                }
            }
            let mut host_soa = vec![0f32; m * nrows];
            d_out_soa.copy_to_host(&mut host_soa).unwrap();

            // ---- leg B: oneDNN large-M dense arm, ONE call for the whole m.
            // Note the deliberate arg-order difference: (M, N, K) here vs
            // (nrows, ncols, m) above. This IS the mapping under test.
            let d_out_dnn = gpu.alloc::<f32>(m * nrows).unwrap();
            let rc = unsafe {
                laiath_kernels::onednn::laiath_onednn_prefill_dense_q4_k(
                    d_d.as_ptr() as *const u16, d_dmin.as_ptr() as *const u16,
                    d_sc.as_ptr(), d_qs.as_ptr(),
                    d_in.as_ptr(), d_out_dnn.as_mut_ptr(),
                    m as i32, nrows as i32, ncols as i32,
                )
            };
            assert_eq!(rc, 0, "{label} m={m}: oneDNN large-M arm rc");
            let mut host_dnn = vec![0f32; m * nrows];
            d_out_dnn.copy_to_host(&mut host_dnn).unwrap();

            // ---- compare, per row, so a single transposed row can't hide in a
            // whole-tensor average.
            let mut worst_cos = 1.0f64;
            let mut worst_row = 0usize;
            let mut sum_rel = 0f64;
            for t in 0..m {
                let a = &host_soa[t * nrows..(t + 1) * nrows];
                let b = &host_dnn[t * nrows..(t + 1) * nrows];
                let c = cosine(a, b);
                if c < worst_cos { worst_cos = c; worst_row = t; }
                sum_rel += rel_delta(a, b);
            }
            let mean_rel = sum_rel / m as f64;
            let arm = if m > 64 { "oneDNN(prod)" } else { "SOA(prod)" };

            // cos > 0.999 admits bf16 weight rounding but not a layout bug.
            let ok = worst_cos > 0.999;
            eprintln!(
                "[phaseB-arm-equiv] {label:<14} nrows={nrows:<5} ncols={ncols:<5} m={m:<3} \
                 prod_arm={arm:<12} worst_cos={worst_cos:.6} (row {worst_row}) \
                 mean_rel_delta={mean_rel:.4e} {}",
                if ok { "OK" } else { "FAIL" },
            );
            if !ok {
                failures.push(format!(
                    "{label} nrows={nrows} ncols={ncols} m={m}: worst_cos={worst_cos:.6} \
                     at row {worst_row} (<= 0.999) -- the SOA and oneDNN arms disagree by more \
                     than bf16 weight rounding can explain, which points at a shape/layout \
                     mismatch in run_proj_quant's (nrows,ncols,m) -> (M,N,K) mapping"
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "ADR-011 Phase B cross-arm equivalence FAILED:\n  {}",
        failures.join("\n  "),
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
