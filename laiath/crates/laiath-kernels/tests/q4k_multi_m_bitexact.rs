// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! BIT-EXACTNESS gate for the Q4_K multi-M SOA GEMV
//! (`laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m`) vs `m` sequential seq=1
//! launches (`laiath_esimd_dequant_matvec_q4_k_soa_bf16in`).
//!
//! WHY THIS EXISTS: the Q4_K `_m` kernel's dequant was hoisted out of its
//! per-M loop (the block decode now runs ONCE per K-chunk via
//! `q4k_block_decode_bf16in` instead of once per m — the same transform
//! already applied to Q6_K (`q6k_block_accum_m`) and Q5_K
//! (`q5k_block_decode_bf16in`)). That transform is only legitimate if it is
//! BIT-IDENTICAL: each per-m `simd<float,32>` accumulator must still receive
//! the same 8 chunk FMAs per block, in the same order, reduced by the same
//! `detail::sum<float,float,32>` tree. Any change to the f32 summation order
//! perturbs logits by ~1e-4, which silently flips near-tied argmaxes and
//! breaks the "spec decode is lossless at temp=0" invariant for every driver
//! (MTP, DSpark) that routes m>=2 through this kernel. That exact failure
//! already happened once on the sibling Q6_K kernel — see the HISTORY note on
//! `submit_q6_k_soa_bf16in_m` and `tests/q6k_multi_m_argmax_flip_rate.rs`,
//! which this test is modelled on.
//!
//! Gate: 0 bitwise mismatches vs seq=1, for EVERY m in 2..=15 plus the
//! grid-split band 16, 33, 60, 64, 80, 128 (the FFI serves m <= 128 in ONE
//! launch; m>15 is no longer split host-side inside a `RowInvariantMultiM`
//! scope). This covers the shipped widths — DSpark `--dspark-block-size 3`
//! -> m=4, block_size=7 -> m=8, MTP -> m=2 — and the fused N x 16 verify
//! widths (60, 64, 80).
//!
//! Run:
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q4k_multi_m_bitexact -- --nocapture --test-threads=1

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

/// Q4_K SOA fixture for `[nrows, ncols]` -> (d_fp16_bytes, dmin_fp16_bytes,
/// scales_u8, qs_u8). Layout per `split_q4k_to_soa`:
///   d/dmin: fp16 [total_blocks]; scales: u8 [total_blocks*12];
///   qs: u8 [total_blocks*128].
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
        // Non-trivial 6-bit sub-block scales AND mins: random bytes exercise
        // every branch of `decode_q4k_scales_inline`'s 6-bit unpack.
        for _ in 0..12  { sc.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..128 { qs.push((lcg(&mut s) >> 24) as u8); }
        let dv = 0.001_f32 + urand(&mut s) * 0.002;
        let dmv = 0.0005_f32 + urand(&mut s) * 0.001;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
        dmin.extend_from_slice(&f32_to_f16(dmv).to_le_bytes());
    }
    (d, dmin, sc, qs)
}

fn argmax(v: &[f32]) -> usize {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv { bv = x; bi = i; }
    }
    bi
}

#[test]
fn q4k_multi_m_bitexact_vs_seq1() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[q4k-bitexact] device: {}", gpu.device_name());

    // Two (nrows, ncols) shape classes, chosen to hit BOTH VL/K_SPLIT ladder
    // arms the production DSpark verify round actually dispatches (from a
    // unitrace capture of `--dspark-block-size 3`, m=4):
    //   ncols=5120  -> `ncols>=1024 && ncols%1024==0`  -> VL=512, K_SPLIT=2
    //                  (the dominant arm: nrows 6144/10240/12288/17408)
    //   ncols=6144  -> `ncols>=4096 && ncols%2048==0`  -> VL=512, K_SPLIT=4
    // nrows is scaled down from the production 17408 to keep the weight
    // fixture small while preserving >1 work-group per row-group.
    //   ncols=17408 -> target ffn_down width (VL/K_SPLIT picked from ncols only)
    let shapes: [(usize, usize); 3] = [(1024, 5120), (1024, 6144), (1024, 17408)];
    // Independent activation draws (each stands for one verify row).
    let draws: usize = std::env::var("LAIATH_Q4K_DRAWS")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(128);

    let mut failures: Vec<String> = Vec::new();
    let mut total_mismatches = 0usize;

    for &(nrows, ncols) in &shapes {
        let (d, dmin, sc, qs) = make_q4k_soa(nrows, ncols, 0x4A53);
        let d_d    = gpu.alloc::<u8>(d.len()).unwrap();    d_d.copy_from_host(&d).unwrap();
        let d_dmin = gpu.alloc::<u8>(dmin.len()).unwrap(); d_dmin.copy_from_host(&dmin).unwrap();
        let d_sc   = gpu.alloc::<u8>(sc.len()).unwrap();   d_sc.copy_from_host(&sc).unwrap();
        let d_qs   = gpu.alloc::<u8>(qs.len()).unwrap();   d_qs.copy_from_host(&qs).unwrap();

        // Activations: bf16-rounded approx-normal rows, like a real
        // post-rms_norm hidden state.
        let mut s = 0xC0FFEEu64;
        let mut acts: Vec<Vec<u16>> = Vec::with_capacity(draws);
        for _ in 0..draws {
            let mut row = Vec::with_capacity(ncols);
            for _ in 0..ncols {
                let g = urand(&mut s) + urand(&mut s) + urand(&mut s) + urand(&mut s) - 2.0;
                row.push(f32_to_bf16(g));
            }
            acts.push(row);
        }

        // ---- reference leg: seq=1 kernel, one launch per draw --------------
        let mut out_seq1: Vec<Vec<f32>> = Vec::with_capacity(draws);
        for a in &acts {
            let d_in = gpu.alloc::<u16>(ncols).unwrap(); d_in.copy_from_host(a).unwrap();
            let d_out = gpu.alloc::<f32>(nrows).unwrap();
            unsafe {
                let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in(
                    d_d.as_ptr(), d_dmin.as_ptr(), d_sc.as_ptr(), d_qs.as_ptr(),
                    d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32,
                );
                assert_eq!(rc, 0, "q4_k seq=1 kernel rc");
            }
            let mut h = vec![0f32; nrows];
            d_out.copy_to_host(&mut h).unwrap();
            out_seq1.push(h);
        }

        // ---- multi-M leg at a given m -------------------------------------
        let run_multi_m = |m: usize| -> Vec<Vec<f32>> {
            let mut out: Vec<Vec<f32>> = vec![Vec::new(); draws];
            for chunk in 0..(draws / m) {
                let mut flat: Vec<u16> = Vec::with_capacity(m * ncols);
                for mi in 0..m { flat.extend_from_slice(&acts[chunk * m + mi]); }
                let d_in = gpu.alloc::<u16>(m * ncols).unwrap();
                d_in.copy_from_host(&flat).unwrap();
                let d_out = gpu.alloc::<f32>(m * nrows).unwrap();
                unsafe {
                    let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                        d_d.as_ptr(), d_dmin.as_ptr(), d_sc.as_ptr(), d_qs.as_ptr(),
                        d_in.as_ptr(), d_out.as_mut_ptr(),
                        nrows as i32, ncols as i32, m as i32,
                    );
                    assert_eq!(rc, 0, "q4_k multi-M kernel rc (m={m})");
                }
                let mut h = vec![0f32; m * nrows];
                d_out.copy_to_host(&mut h).unwrap();
                for mi in 0..m {
                    out[chunk * m + mi] = h[mi * nrows..(mi + 1) * nrows].to_vec();
                }
            }
            out
        };

        // ---- FULL-BAND gate: 2..=15 plus the grid-split band ---------------
        let band: Vec<usize> = (2usize..=15).chain([16usize, 33, 60, 64, 80, 128]).collect();
        for mm in band {
            let out = run_multi_m(mm);
            let usable = (draws / mm) * mm;
            assert!(usable > 0, "draws={draws} too small for m={mm}");
            let mut diff = 0usize;
            let mut worst = 0f32;
            let mut argmax_flips = 0usize;
            for t in 0..usable {
                for n in 0..nrows {
                    let a = out_seq1[t][n];
                    let b = out[t][n];
                    if a.to_bits() != b.to_bits() { diff += 1; }
                    let ad = (a - b).abs();
                    if ad > worst { worst = ad; }
                }
                if argmax(&out_seq1[t]) != argmax(&out[t]) { argmax_flips += 1; }
            }
            let verdict = if diff == 0 { "BIT-EQUAL" } else { "DIVERGENT" };
            eprintln!("[q4k-bitexact] nrows={nrows} ncols={ncols} m={mm:<2} {verdict} \
                       differing={diff}/{} worst_abs={worst:.4e} argmax_flips={argmax_flips}/{usable}",
                      usable * nrows);
            total_mismatches += diff;
            if diff != 0 {
                failures.push(format!(
                    "nrows={nrows} ncols={ncols} m={mm} differing={diff} worst_abs={worst:.3e}"));
            }
        }
    }

    eprintln!("Q4K_BITEXACT band=2-15,16,33,60,64,80,128 mismatches={total_mismatches}");
    assert!(failures.is_empty(),
        "Q4_K multi-M is NOT bit-identical to seq=1: {failures:?} — this is the \
         spec-decode-lossless-at-temp=0 contract the dequant hoist must preserve");
}

/// Per-m wall-time sweep at the DOMINANT production shape of the DSpark
/// `--dspark-block-size 3` verify round (nrows=17408, ncols=5120, m=4 — 128 of
/// the 264.9 ms/round Q4_K family device time came from this one shape).
///
/// Two jobs:
///   (a) report the per-launch time the dequant hoist buys at m=4;
///   (b) act as the GRF-SPILL DETECTOR for the M_MAX<=8 cap the hoist forced
///       on `dispatch_q4_k_bf16in_m`. A spill shows up as a step change, not a
///       gentle slope — the sibling Q6_K kernel measured 14.9 ms -> 61.0 ms
///       (4.1x) crossing its own cliff (`bench_q6k_multi_m_per_m_sweep`). m=9
///       and above are served by host-side tiling, so they should cost ~2
///       weight passes (~2x of m<=8), NOT 4x+.
#[test]
#[ignore = "perf sweep; run explicitly"]
fn bench_q4k_multi_m_per_m_sweep() {
    let gpu = GpuDevice::init().expect("GPU init");
    const NROWS: usize = 17408;
    const NCOLS: usize = 5120;
    let (d, dmin, sc, qs) = make_q4k_soa(NROWS, NCOLS, 0x4A53);
    let d_d    = gpu.alloc::<u8>(d.len()).unwrap();    d_d.copy_from_host(&d).unwrap();
    let d_dmin = gpu.alloc::<u8>(dmin.len()).unwrap(); d_dmin.copy_from_host(&dmin).unwrap();
    let d_sc   = gpu.alloc::<u8>(sc.len()).unwrap();   d_sc.copy_from_host(&sc).unwrap();
    let d_qs   = gpu.alloc::<u8>(qs.len()).unwrap();   d_qs.copy_from_host(&qs).unwrap();

    let mut s = 0xBEEFu64;
    let max_m = 15usize;
    let mut flat: Vec<u16> = Vec::with_capacity(max_m * NCOLS);
    for _ in 0..(max_m * NCOLS) {
        let g = urand(&mut s) + urand(&mut s) + urand(&mut s) + urand(&mut s) - 2.0;
        flat.push(f32_to_bf16(g));
    }
    let d_in = gpu.alloc::<u16>(max_m * NCOLS).unwrap(); d_in.copy_from_host(&flat).unwrap();
    let d_out = gpu.alloc::<f32>(max_m * NROWS).unwrap();

    let weight_mib = (qs.len() + sc.len() + d.len() + dmin.len()) as f64 / (1024.0 * 1024.0);
    eprintln!("\n[q4k-sweep] Q4_K multi-M {NROWS}x{NCOLS} ({weight_mib:.0} MiB/pass)");
    for m in 1usize..=15 {
        let iters = 5;
        // JIT/warm-up launch discarded (a rebuilt SYCL kernel JIT-compiles
        // SPIR-V -> asm on its first invocation).
        unsafe {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                d_d.as_ptr(), d_dmin.as_ptr(), d_sc.as_ptr(), d_qs.as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32);
        }
        gpu.sync();
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                    d_d.as_ptr(), d_dmin.as_ptr(), d_sc.as_ptr(), d_qs.as_ptr(),
                    d_in.as_ptr(), d_out.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32);
            }
            gpu.sync();
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("[q4k-sweep] m={m:<2} {:>9.0} us   {:>6.1} GB/s (weight stream)",
                  us, weight_mib * 1024.0 * 1024.0 / (us * 1e-6) / 1e9);
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
