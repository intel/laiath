// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! D-1 rank-cause quantification harness for the spec-decode-vs-AR token
//! divergence on Qwen3.8-27B-Q4_K_M (LM head = Q6_K, hidden = 5120).
//!
//! CLAIM UNDER TEST (from `esimd_dequant_matvec.cpp:2774-2779` and
//! `lm_head_q6k_harness.rs:287-291`): the multi-M SOA kernel
//! `laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m` is "argmax-identical" to
//! m sequential `laiath_esimd_dequant_matvec_q6_k_soa_bf16in` calls, differing
//! only in f32 summation order (~1e-4).
//!
//! The existing guard (`correctness_lm_head_q6k_multi_m`) validates that at
//! nrows=512 with a single smooth synthetic activation. This harness measures
//! the property that actually matters for the AR-vs-verify token contract:
//!   (P1) the per-draw ARGMAX FLIP RATE between seq=1 and multi-M at a
//!        realistic vocab row count, over many independent activations.
//!   (P2) M-INVARIANCE: multi-M at m=2 vs m=8 must be BITWISE identical per
//!        row (this is what makes every M>=2 spec-decode driver — DSpark
//!        width-2, DSpark width-8, MTP — produce byte-identical output while
//!        all three differ from the M=1 AR path).
//!
//! Run:
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q6k_multi_m_argmax_flip_rate -- --nocapture --test-threads=1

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

/// Q6_K SOA fixture for `[nrows, ncols]` -> (ql, qh, scales_i8_bytes, d_fp16_bytes).
fn make_q6k_soa(nrows: usize, ncols: usize, seed_base: u64)
    -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)
{
    let bpr = ncols / QK_K;
    let n_blk = nrows * bpr;
    let mut ql = Vec::with_capacity(n_blk * 128);
    let mut qh = Vec::with_capacity(n_blk * 64);
    let mut sc = Vec::with_capacity(n_blk * 16);
    let mut d  = Vec::with_capacity(n_blk * 2);
    let mut s = seed_base;
    for _ in 0..n_blk {
        for _ in 0..128 { ql.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..64  { qh.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..16  { sc.push((lcg(&mut s) >> 24) as u8); }
        let dv = 0.001_f32 + urand(&mut s) * 0.002;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
    }
    (ql, qh, sc, d)
}

fn argmax(v: &[f32]) -> usize {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv { bv = x; bi = i; }
    }
    bi
}

/// top-1 minus top-2, the near-tie margin that a perturbation must exceed to
/// flip the argmax.
fn top2_gap(v: &[f32]) -> f32 {
    let mut a = f32::NEG_INFINITY;
    let mut b = f32::NEG_INFINITY;
    for &x in v {
        if x > a { b = a; a = x; } else if x > b { b = x; }
    }
    a - b
}

#[test]
fn q6k_multi_m_argmax_flip_rate() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[flip] device: {}", gpu.device_name());

    // Real Qwen3.8-27B geometry for the hidden dim (5120). NOTE: ncols=5120
    // disqualifies BOTH DPAS arms in `utils::quant_matvec_bf16in_kq_m`
    // (Q6_K requires ncols<=2048, Q8_0 ncols<=4096), so on this model every
    // M>=2 LM-head call lands on the SOA `_m` kernel exercised here.
    const NCOLS: usize = 5120;
    // Vocab row counts: 512 = the row count the shipped guard uses; 65536 = a
    // realistic-density substitute for the true 248320 (kept under a 1 GB
    // weight fixture so the test stays runnable).
    let row_counts = [512usize, 65536usize];
    // Independent activation draws (each stands for one decode step).
    let draws: usize = std::env::var("LAIATH_FLIP_DRAWS")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(128);

    // (nrows, ncols) runs: the 5120 runs plus one target ffn_down width run.
    let mut runs: Vec<(usize, usize)> = row_counts.iter().map(|&r| (r, NCOLS)).collect();
    runs.push((512, 17408));
    let mut total_mismatches = 0usize;
    let mut all_band_fail: Vec<String> = Vec::new();

    for &(nrows, ncols) in &runs {
        let (ql, qh, sc, d) = make_q6k_soa(nrows, ncols, 0xA53);
        let d_ql = gpu.alloc::<u8>(ql.len()).unwrap(); d_ql.copy_from_host(&ql).unwrap();
        let d_qh = gpu.alloc::<u8>(qh.len()).unwrap(); d_qh.copy_from_host(&qh).unwrap();
        let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
        let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();

        // ---- activations: `draws` independent rows, unit-ish gaussian-ish ----
        let mut s = 0xC0FFEEu64;
        let mut acts: Vec<Vec<u16>> = Vec::with_capacity(draws);
        for _ in 0..draws {
            let mut row = Vec::with_capacity(ncols);
            for _ in 0..ncols {
                // sum of 4 uniforms - 2 => approx normal, bf16-rounded like a
                // real post-rms_norm hidden state.
                let g = urand(&mut s) + urand(&mut s) + urand(&mut s) + urand(&mut s) - 2.0;
                row.push(f32_to_bf16(g));
            }
            acts.push(row);
        }

        // ---- leg A: seq=1 kernel, one call per draw (the AR / M=1 path) ----
        let mut out_seq1: Vec<Vec<f32>> = Vec::with_capacity(draws);
        for a in &acts {
            let d_in = gpu.alloc::<u16>(ncols).unwrap(); d_in.copy_from_host(a).unwrap();
            let d_out = gpu.alloc::<f32>(nrows).unwrap();
            unsafe {
                let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in(
                    d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr(),
                    d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32,
                );
                assert_eq!(rc, 0, "seq=1 kernel rc");
            }
            let mut h = vec![0f32; nrows];
            d_out.copy_to_host(&mut h).unwrap();
            out_seq1.push(h);
        }

        // ---- legs B/C: multi-M kernel at m=2 and m=8 (the verify / M>=2 path) --
        // Each draw is placed at EVERY slot position across batches so a
        // slot-dependent effect (if any) would show; simplest sufficient form
        // is to batch consecutive draws and require draws % 8 == 0.
        assert_eq!(draws % 8, 0, "set LAIATH_FLIP_DRAWS to a multiple of 8");
        // Returns outputs for the first (draws/m)*m draws; trailing partial
        // chunk is left empty and skipped by callers.
        let run_multi_m = |m: usize| -> Vec<Vec<f32>> {
            let mut out: Vec<Vec<f32>> = vec![Vec::new(); draws];
            for chunk in 0..(draws / m) {
                let mut flat: Vec<u16> = Vec::with_capacity(m * ncols);
                for mi in 0..m { flat.extend_from_slice(&acts[chunk * m + mi]); }
                let d_in = gpu.alloc::<u16>(m * ncols).unwrap();
                d_in.copy_from_host(&flat).unwrap();
                let d_out = gpu.alloc::<f32>(m * nrows).unwrap();
                unsafe {
                    let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                        d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr(),
                        d_in.as_ptr(), d_out.as_mut_ptr(),
                        nrows as i32, ncols as i32, m as i32,
                    );
                    assert_eq!(rc, 0, "multi-M kernel rc (m={m})");
                }
                let mut h = vec![0f32; m * nrows];
                d_out.copy_to_host(&mut h).unwrap();
                for mi in 0..m {
                    out[chunk * m + mi] = h[mi * nrows..(mi + 1) * nrows].to_vec();
                }
            }
            out
        };
        // ---- FULL-BAND parity gate: every m the kernel is ever dispatched at --
        // `laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m` serves m <= 128 in ONE
        // launch (m>15 is no longer split host-side inside a `RowInvariantMultiM`
        // scope), so 2..=15 plus the grid-split band is the shippable band.
        // Every m must be BITWISE equal to seq=1.
        let mut band_fail: Vec<String> = Vec::new();
        let band: Vec<usize> = (2usize..=15).chain([16usize, 33, 60, 64, 80, 128]).collect();
        for mm in band {
            let out = run_multi_m(mm);
            let usable = (draws / mm) * mm;
            assert!(usable > 0, "draws={draws} too small for m={mm}");
            let mut diff = 0usize;
            let mut worst = 0f32;
            for t in 0..usable {
                for n in 0..nrows {
                    let a = out_seq1[t][n];
                    let b = out[t][n];
                    if a.to_bits() != b.to_bits() { diff += 1; }
                    let ad = (a - b).abs();
                    if ad > worst { worst = ad; }
                }
            }
            let verdict = if diff == 0 { "BIT-EQUAL" } else { "DIVERGENT" };
            eprintln!("[band] nrows={nrows} m={mm:<2} {verdict}  differing={diff}/{} worst_abs={worst:.4e}",
                      usable * nrows);
            total_mismatches += diff;
            if diff != 0 {
                band_fail.push(format!("m={mm} differing={diff} worst_abs={worst:.3e}"));
            }
        }
        // The band assertion is deferred until after all shapes so ONE summary
        // line is printed (it still fails the test).
        all_band_fail.extend(band_fail.iter().map(|f| format!("nrows={nrows} ncols={ncols} {f}")));

        let out_m2 = run_multi_m(2);
        let out_m8 = run_multi_m(8);

        // ---- P1: argmax flip rate seq=1 vs multi-M ----------------------------
        let mut flips_m2 = 0usize;
        let mut flips_m8 = 0usize;
        let mut worst_abs = 0f32;
        let mut worst_rel = 0f32;
        let mut min_gap = f32::INFINITY;
        let mut bit_equal_rows = 0usize;
        let mut total_rows = 0usize;
        for t in 0..draws {
            let a = &out_seq1[t];
            let b = &out_m2[t];
            let c = &out_m8[t];
            if argmax(a) != argmax(b) { flips_m2 += 1; }
            if argmax(a) != argmax(c) { flips_m8 += 1; }
            let g = top2_gap(a);
            if g < min_gap { min_gap = g; }
            for n in 0..nrows {
                total_rows += 1;
                if a[n].to_bits() == b[n].to_bits() { bit_equal_rows += 1; }
                let ad = (a[n] - b[n]).abs();
                if ad > worst_abs { worst_abs = ad; }
                let rd = ad / a[n].abs().max(1e-6);
                if rd > worst_rel { worst_rel = rd; }
            }
        }

        // ---- P2: m-invariance of the multi-M kernel ---------------------------
        let mut m2_vs_m8_bitdiff = 0usize;
        let mut m2_vs_m8_argmax_flips = 0usize;
        for t in 0..draws {
            if argmax(&out_m2[t]) != argmax(&out_m8[t]) { m2_vs_m8_argmax_flips += 1; }
            for n in 0..nrows {
                if out_m2[t][n].to_bits() != out_m8[t][n].to_bits() { m2_vs_m8_bitdiff += 1; }
            }
        }

        eprintln!("\n[flip] ===== nrows={nrows} ncols={ncols} draws={draws} =====");
        eprintln!("[flip] P1 seq=1 vs multi-M(m=2): argmax flips {flips_m2}/{draws} \
                   ({:.2}%/token)", 100.0 * flips_m2 as f64 / draws as f64);
        eprintln!("[flip] P1 seq=1 vs multi-M(m=8): argmax flips {flips_m8}/{draws} \
                   ({:.2}%/token)", 100.0 * flips_m8 as f64 / draws as f64);
        eprintln!("[flip]    bitwise-equal logits: {bit_equal_rows}/{total_rows} \
                   ({:.3}%)", 100.0 * bit_equal_rows as f64 / total_rows as f64);
        eprintln!("[flip]    worst_abs={worst_abs:.4e} worst_rel={worst_rel:.4e} \
                   min top1-top2 gap={min_gap:.4e}");
        eprintln!("[flip] P2 multi-M m=2 vs m=8: bitwise-differing logits \
                   {m2_vs_m8_bitdiff}/{total_rows}, argmax flips \
                   {m2_vs_m8_argmax_flips}/{draws}");
        if flips_m2 > 0 || flips_m8 > 0 {
            let p = (flips_m2 + flips_m8) as f64 / (2 * draws) as f64;
            eprintln!("[flip]    => expected first AR-divergence at decode token \
                       ~{:.0} (1/p)", 1.0 / p.max(1e-9));
        }
    }

    eprintln!("Q6K_BITEXACT band=2-15,16,33,60,64,80,128 mismatches={total_mismatches}");
    assert!(all_band_fail.is_empty(),
        "Q6_K multi-M is NOT bit-identical to seq=1: {all_band_fail:?} \
         — this is the spec-decode-vs-AR lossless-at-temp=0 contract");
    // The P1/P2 flip-rate numbers above are report-only; the band is the gate.
}

/// Head-shape row (d-s3q-wp2-ri-proj reviewer condition): the draft head
/// 248320 x 5120 at m=60 in ONE grid launch must be bitwise equal to four
/// m=15 launches (the n=1 path of each of 4 sessions x 15 rows). ~1.04 GB SOA
/// fixture: ptl-win only.
#[test]
fn q6k_head_m60_vs_m15() {
    let gpu = GpuDevice::init().expect("GPU init");
    const NROWS: usize = 248320;
    const NCOLS: usize = 5120;
    const M: usize = 60;
    const SESS: usize = 4;
    const M_SUB: usize = M / SESS; // 15
    let (ql, qh, sc, d) = make_q6k_soa(NROWS, NCOLS, 0xA53);
    let d_ql = gpu.alloc::<u8>(ql.len()).unwrap(); d_ql.copy_from_host(&ql).unwrap();
    let d_qh = gpu.alloc::<u8>(qh.len()).unwrap(); d_qh.copy_from_host(&qh).unwrap();
    let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
    let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();

    let mut s = 0xC0FFEEu64;
    let mut flat: Vec<u16> = Vec::with_capacity(M * NCOLS);
    for _ in 0..(M * NCOLS) {
        let g = urand(&mut s) + urand(&mut s) + urand(&mut s) + urand(&mut s) - 2.0;
        flat.push(f32_to_bf16(g));
    }
    let d_in = gpu.alloc::<u16>(M * NCOLS).unwrap(); d_in.copy_from_host(&flat).unwrap();

    // One m=60 launch.
    let d_out60 = gpu.alloc::<f32>(M * NROWS).unwrap();
    unsafe {
        let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
            d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr(),
            d_in.as_ptr(), d_out60.as_mut_ptr(),
            NROWS as i32, NCOLS as i32, M as i32,
        );
        assert_eq!(rc, 0, "q6_k head m=60 kernel rc");
    }
    let mut h60 = vec![0f32; M * NROWS];
    d_out60.copy_to_host(&mut h60).unwrap();

    // Four m=15 launches on rows s*15 .. s*15+14.
    let mut mismatches = 0usize;
    for sess in 0..SESS {
        let d_in15 = gpu.alloc::<u16>(M_SUB * NCOLS).unwrap();
        d_in15.copy_from_host(&flat[sess * M_SUB * NCOLS..(sess + 1) * M_SUB * NCOLS]).unwrap();
        let d_out15 = gpu.alloc::<f32>(M_SUB * NROWS).unwrap();
        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr(),
                d_in15.as_ptr(), d_out15.as_mut_ptr(),
                NROWS as i32, NCOLS as i32, M_SUB as i32,
            );
            assert_eq!(rc, 0, "q6_k head m=15 kernel rc (session {sess})");
        }
        let mut h15 = vec![0f32; M_SUB * NROWS];
        d_out15.copy_to_host(&mut h15).unwrap();
        let base = sess * M_SUB * NROWS;
        for i in 0..(M_SUB * NROWS) {
            if h60[base + i].to_bits() != h15[i].to_bits() { mismatches += 1; }
        }
    }
    eprintln!("Q6K_HEAD_M60 nrows={NROWS} ncols={NCOLS} vs_m15x4 mismatches={mismatches}");
    assert_eq!(mismatches, 0, "Q6_K head m=60 grid launch differs from 4 x m=15");
}

/// Per-m wall-time sweep of the Q6_K multi-M LM head at the production weight
/// shape used by `bench_lm_head_q6k_multi_m_scaling` (248320 x 2048, 398 MiB),
/// so the parity fix's cost can be read off at the m values the shipped
/// spec-decode configs actually use: MTP -> m=2, DSpark block_size=7 -> m=8.
/// (The existing bench only samples m=3 and m=9.)
#[test]
fn bench_q6k_multi_m_per_m_sweep() {
    let gpu = GpuDevice::init().expect("GPU init");
    const NROWS: usize = 248320;
    const NCOLS: usize = 2048;
    let (ql, qh, sc, d) = make_q6k_soa(NROWS, NCOLS, 0xA53);
    let d_ql = gpu.alloc::<u8>(ql.len()).unwrap(); d_ql.copy_from_host(&ql).unwrap();
    let d_qh = gpu.alloc::<u8>(qh.len()).unwrap(); d_qh.copy_from_host(&qh).unwrap();
    let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
    let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();

    let mut s = 0xBEEFu64;
    let max_m = 15usize;
    let mut flat: Vec<u16> = Vec::with_capacity(max_m * NCOLS);
    for _ in 0..(max_m * NCOLS) {
        let g = urand(&mut s) + urand(&mut s) + urand(&mut s) + urand(&mut s) - 2.0;
        flat.push(f32_to_bf16(g));
    }
    let d_in = gpu.alloc::<u16>(max_m * NCOLS).unwrap(); d_in.copy_from_host(&flat).unwrap();
    let d_out = gpu.alloc::<f32>(max_m * NROWS).unwrap();

    eprintln!("\n[sweep] Q6_K multi-M LM head {NROWS}x{NCOLS} (398 MiB/launch)");
    for m in 1usize..=15 {
        let iters = 5;
        // warmup
        unsafe {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32);
        }
        gpu.sync();
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                    d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr(),
                    d_in.as_ptr(), d_out.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32);
            }
            gpu.sync();
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("[sweep] m={m:<2} {:>9.0} us", us);
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
