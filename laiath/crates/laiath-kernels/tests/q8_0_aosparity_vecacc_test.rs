// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Correctness + perf harness for the round-2 VECTOR-ACCUMULATE Q8_0
//! AOS-parity ESIMD kernel `..._aosparity_vecacc_esimd(_m)`.
//!
//! CONTEXT (round-2 ADR): the round-1 scalar-accumulate AOS-parity kernel was
//! proven COMPUTE-bound on a 64-deep serial dependency (each block does a
//! 5-level cross-lane reduce whose scalar result feeds a loop-carried
//! `sum += d * reduce`). The vecacc kernel replaces that with a per-block
//! per-lane FMA into a running `simd<float,32>` accumulator plus ONE final
//! reduce, shortening each block's critical path to a single FMA. Its bit
//! pattern is INTENTIONALLY different from round-1 (device-independence only
//! requires "fixed across devices", not "identical to the old kernel"), so we
//! do NOT compare vecacc against round-1 numerically — only:
//!   (a) self-consistency: batched vecacc == vecacc M=1 sequential (the
//!       device-fixed-reduction guarantee #893 depends on),
//!   (b) determinism: two identical runs byte-for-byte equal,
//!   (c) sanity: no NaN/Inf,
//!   (d) speedup: wall-clock at seq_len=48 vs round-1's `..._esimd_m`.
//!
//! Shape mirrors Qwen3.6-35B GDN attn_qkv: hidden=2048 (ncols), qkv_dim=4096
//! (nrows). Prefill chunk sizes ≤ 64.
//!
//! Run:
//!   . <path-to>/oneapi_env.sh
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q8_0_aosparity_vecacc_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::{
    laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m,
    laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd,
    laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m,
    laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m_sweep,
    laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_prehoist_esimd_m_sweep,
};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use std::time::Instant;

const Q8_0_BLK: usize = 32;
const PEAK_BW_GBS: f64 = 112.0;

fn f32_to_f16(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *seed
}

/// Q8_0 SOA tensor for `[nrows, ncols]` (matches q8_0_kq_view in weights.rs):
///   scales: fp16 [nrows * blocks_per_row]
///   values: i8   [nrows * ncols]
fn make_q8_0_soa(nrows: usize, ncols: usize, seed_base: u64) -> (Vec<u8>, Vec<u8>) {
    let bpr = ncols / Q8_0_BLK;
    let mut scales = Vec::with_capacity(nrows * bpr * 2);
    let mut values = Vec::with_capacity(nrows * ncols);
    let mut s = seed_base;
    for _ in 0..(nrows * bpr) {
        let d = 0.005_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.01;
        scales.extend_from_slice(&f32_to_f16(d).to_le_bytes());
    }
    for _ in 0..(nrows * ncols) {
        let v = ((lcg(&mut s) >> 24) & 0xff) as i32 - 128;
        values.push(v as u8);
    }
    (scales, values)
}

/// Input [m, ncols] as f32.
fn make_input(m: usize, ncols: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(m * ncols);
    for mi in 0..m {
        for i in 0..ncols {
            v.push((((i + mi * 7) as f32) * 0.013).sin());
        }
    }
    v
}

// -------- SELF-CONSISTENCY + DETERMINISM + SANITY --------
#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "Nightly",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M3-batching",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn q8_0_aosparity_vecacc_m_self_consistent() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[q8vec_m] device: {}", gpu.device_name());

    const NROWS: usize = 4096; // qkv_dim
    const NCOLS: usize = 2048; // hidden

    let (scales, values) = make_q8_0_soa(NROWS, NCOLS, 0x8055 ^ NCOLS as u64);
    let d_scales = gpu.alloc::<u8>(scales.len()).unwrap();
    d_scales.copy_from_host(&scales).unwrap();
    let d_values = gpu.alloc::<u8>(values.len()).unwrap();
    d_values.copy_from_host(&values).unwrap();

    let check = |m: usize, tag: &str, out_m: &[f32], reference: &[f32]| {
        let mut mism = 0usize;
        let mut worst = 0f32;
        let mut first: Vec<(usize, f32, f32)> = Vec::new();
        for (i, (&a, &b)) in out_m.iter().zip(reference.iter()).enumerate() {
            // SANITY: NaN/Inf guard (checked FIRST, per esimd-kernel-testing).
            assert!(a.is_finite(), "m={m} {tag} idx={i}: vecacc output not finite ({a})");
            if a.to_bits() != b.to_bits() {
                mism += 1;
                if first.len() < 10 {
                    first.push((i, b, a));
                }
                worst = worst.max((a - b).abs());
            }
        }
        if mism != 0 {
            eprintln!("[q8vec_m] m={m} {tag}: {mism} bit-mismatches (worst abs {worst:.3e})");
            for (i, s, mt) in &first {
                eprintln!("  idx={i} seq1={s} batched={mt} delta={}", (s - mt).abs());
            }
        }
        assert_eq!(
            mism, 0,
            "m={m} {tag}: batched vecacc NOT bit-identical to vecacc M=1 x{m} \
             (worst abs {worst:.3e}) — breaks the device-fixed-reduction guarantee"
        );
    };

    for &m in &[1usize, 8, 16, 32, 48, 64] {
        let input = make_input(m, NCOLS);
        let d_in = gpu.alloc::<f32>(m * NCOLS).unwrap();
        d_in.copy_from_host(&input).unwrap();

        // ---- Reference: vecacc M=1 kernel called m times ----
        let mut reference = vec![0f32; m * NROWS];
        for mi in 0..m {
            let row_in = &input[mi * NCOLS..(mi + 1) * NCOLS];
            let d_in1 = gpu.alloc::<f32>(NCOLS).unwrap();
            d_in1.copy_from_host(row_in).unwrap();
            let d_out1 = gpu.alloc::<f32>(NROWS).unwrap();
            unsafe {
                let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd(
                    d_scales.as_ptr(),
                    d_values.as_ptr(),
                    d_in1.as_ptr(),
                    d_out1.as_mut_ptr(),
                    NROWS as i32,
                    NCOLS as i32,
                );
                assert_eq!(rc, 0, "m={m} mi={mi} vecacc single-M kernel rc");
            }
            gpu.sync();
            d_out1
                .copy_to_host(&mut reference[mi * NROWS..(mi + 1) * NROWS])
                .unwrap();
        }

        // ---- Shipped default (TM=4 internally), run TWICE for determinism ----
        let run_default = || {
            let d_out_m = gpu.alloc::<f32>(m * NROWS).unwrap();
            unsafe {
                let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m(
                    d_scales.as_ptr(),
                    d_values.as_ptr(),
                    d_in.as_ptr(),
                    d_out_m.as_mut_ptr(),
                    NROWS as i32,
                    NCOLS as i32,
                    m as i32,
                );
                assert_eq!(rc, 0, "m={m} vecacc batched kernel rc");
            }
            gpu.sync();
            let mut out = vec![0f32; m * NROWS];
            d_out_m.copy_to_host(&mut out).unwrap();
            out
        };
        let out_a = run_default();
        let out_b = run_default();
        check(m, "default", &out_a, &reference);
        // DETERMINISM: two identical runs must be byte-for-byte equal.
        let det_mism = out_a
            .iter()
            .zip(out_b.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(det_mism, 0, "m={m}: vecacc not deterministic ({det_mism} diffs across 2 runs)");

        // ---- Every TM tile ----
        for &tm in &[1i32, 2, 4, 8, 16] {
            let d_out_tm = gpu.alloc::<f32>(m * NROWS).unwrap();
            unsafe {
                let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m_sweep(
                    d_scales.as_ptr(),
                    d_values.as_ptr(),
                    d_in.as_ptr(),
                    d_out_tm.as_mut_ptr(),
                    NROWS as i32,
                    NCOLS as i32,
                    m as i32,
                    tm,
                );
                assert_eq!(rc, 0, "m={m} tm={tm} vecacc sweep kernel rc");
            }
            gpu.sync();
            let mut out_tm = vec![0f32; m * NROWS];
            d_out_tm.copy_to_host(&mut out_tm).unwrap();
            check(m, &format!("TM={tm}"), &out_tm, &reference);
        }

        println!(
            "  [self-consistency] m={m}: default(x2 deterministic) + TM{{1,2,4,8,16}} all == vecacc M=1 x{m}"
        );
    }
}

// -------- ROUND-3 GATE: hoisted vecacc == PRE-HOIST vecacc (bit-for-bit) ------
// The round-3 change is software pipelining (depth-1 load hoisting) of the
// batched vecacc `_m` kernel: block b+1's loads are issued before block b's
// FMA so load latency overlaps compute (VTune: TM=4 was 67% SBID/load-latency
// stall). It is issue-order ONLY — same block order, operands, accumulation and
// final reduce — so the f32 output must be BIT-FOR-BIT identical to the
// pre-hoist body. This test proves that directly against a verbatim snapshot of
// the pre-hoist kernel (`..._vecacc_prehoist_esimd_m_sweep`), for every TM tile
// and the shipped default, across the GDN prefill chunk sizes. (The M=1 kernel
// is intentionally left un-hoisted and doubles as the independent anchor in
// `q8_0_aosparity_vecacc_m_self_consistent`.)
#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "Nightly",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M3-batching",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn q8_0_aosparity_vecacc_hoist_bit_identical_to_prehoist() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[q8vec_hoist] device: {}", gpu.device_name());

    const NROWS: usize = 4096; // qkv_dim
    const NCOLS: usize = 2048; // hidden

    let (scales, values) = make_q8_0_soa(NROWS, NCOLS, 0x8055 ^ NCOLS as u64);
    let d_scales = gpu.alloc::<u8>(scales.len()).unwrap();
    d_scales.copy_from_host(&scales).unwrap();
    let d_values = gpu.alloc::<u8>(values.len()).unwrap();
    d_values.copy_from_host(&values).unwrap();

    for &m in &[1usize, 8, 16, 32, 48, 64] {
        let input = make_input(m, NCOLS);
        let d_in = gpu.alloc::<f32>(m * NCOLS).unwrap();
        d_in.copy_from_host(&input).unwrap();

        for &tm in &[1i32, 2, 4, 8, 16] {
            // Pre-hoist reference.
            let d_ref = gpu.alloc::<f32>(m * NROWS).unwrap();
            unsafe {
                let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_prehoist_esimd_m_sweep(
                    d_scales.as_ptr(), d_values.as_ptr(), d_in.as_ptr(),
                    d_ref.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32, tm);
                assert_eq!(rc, 0, "m={m} tm={tm} prehoist rc");
            }
            gpu.sync();
            let mut refv = vec![0f32; m * NROWS];
            d_ref.copy_to_host(&mut refv).unwrap();

            // Hoisted (round-3) kernel, same TM.
            let d_hoist = gpu.alloc::<f32>(m * NROWS).unwrap();
            unsafe {
                let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m_sweep(
                    d_scales.as_ptr(), d_values.as_ptr(), d_in.as_ptr(),
                    d_hoist.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32, tm);
                assert_eq!(rc, 0, "m={m} tm={tm} hoist rc");
            }
            gpu.sync();
            let mut hoistv = vec![0f32; m * NROWS];
            d_hoist.copy_to_host(&mut hoistv).unwrap();

            let mut mism = 0usize;
            let mut worst = 0f32;
            for (&h, &r) in hoistv.iter().zip(refv.iter()) {
                assert!(h.is_finite(), "m={m} tm={tm}: hoisted output not finite ({h})");
                if h.to_bits() != r.to_bits() {
                    mism += 1;
                    worst = worst.max((h - r).abs());
                }
            }
            assert_eq!(
                mism, 0,
                "m={m} tm={tm}: hoisted vecacc NOT bit-identical to PRE-HOIST vecacc \
                 ({mism} bit-mismatches, worst abs {worst:.3e}) — the load-hoisting \
                 change is supposed to be issue-order only"
            );
        }
        // Shipped default vs prehoist at the default's own tile. The public `_m`
        // (esimd_dequant_matvec.cpp:1050) routes m=1 to the un-hoisted M=1 kernel and
        // uses TM=16 for m>=2, so the hoist claim applies to m>=2 at TM=16; the m=1
        // route (M=1 kernel vs the TM template) is the self-consistency test's job.
        if m == 1 {
            println!("  [round-3 bit-identity] m=1: hoisted == pre-hoist for TM{{1,2,4,8,16}}");
            continue;
        }
        let d_ref = gpu.alloc::<f32>(m * NROWS).unwrap();
        unsafe {
            let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_prehoist_esimd_m_sweep(
                d_scales.as_ptr(), d_values.as_ptr(), d_in.as_ptr(),
                d_ref.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32, 16);
            assert_eq!(rc, 0);
        }
        gpu.sync();
        let mut refv = vec![0f32; m * NROWS];
        d_ref.copy_to_host(&mut refv).unwrap();
        let d_def = gpu.alloc::<f32>(m * NROWS).unwrap();
        unsafe {
            let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m(
                d_scales.as_ptr(), d_values.as_ptr(), d_in.as_ptr(),
                d_def.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32);
            assert_eq!(rc, 0);
        }
        gpu.sync();
        let mut defv = vec![0f32; m * NROWS];
        d_def.copy_to_host(&mut defv).unwrap();
        let dm = defv.iter().zip(refv.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(dm, 0, "m={m}: shipped default (hoisted) NOT bit-identical to PRE-HOIST TM=16 ({dm} diffs)");

        println!("  [round-3 bit-identity] m={m}: hoisted == pre-hoist for TM{{1,2,4,8,16}} + default");
    }
}

// -------- SPEEDUP: vecacc vs round-1 scalar-accumulate at seq_len=48 --------
#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "Nightly",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M3-batching",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn bench_q8_0_aosparity_vecacc_vs_round1() {
    let gpu = GpuDevice::init().unwrap();

    const NROWS: usize = 4096; // qkv_dim
    const NCOLS: usize = 2048; // hidden
    const M: usize = 48;
    const NBUF: usize = 4; // 4 x ~8.5 MB = ~34 MB > L3 → cold weight stream
    const WARMUP: usize = 20;
    const ITERS: usize = 100;

    let bpr = NCOLS / Q8_0_BLK;
    let weight_bytes = NROWS * bpr * 2 + NROWS * NCOLS;

    let mut bufs: Vec<(DeviceBuffer<u8>, DeviceBuffer<u8>)> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let (scales, values) = make_q8_0_soa(NROWS, NCOLS, 0x9000 + i as u64 * 17);
        let d_sc = gpu.alloc::<u8>(scales.len()).unwrap();
        d_sc.copy_from_host(&scales).unwrap();
        let d_vl = gpu.alloc::<u8>(values.len()).unwrap();
        d_vl.copy_from_host(&values).unwrap();
        bufs.push((d_sc, d_vl));
    }

    let input = make_input(M, NCOLS);
    let d_in = gpu.alloc::<f32>(M * NCOLS).unwrap();
    d_in.copy_from_host(&input).unwrap();
    let d_out = gpu.alloc::<f32>(M * NROWS).unwrap();

    let bench = |f: &dyn Fn(usize)| -> f64 {
        for _ in 0..WARMUP {
            for bi in 0..NBUF {
                f(bi);
            }
            gpu.sync();
        }
        let mut us: Vec<f64> = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let t0 = Instant::now();
            for bi in 0..NBUF {
                f(bi);
            }
            gpu.sync();
            us.push(t0.elapsed().as_secs_f64() * 1e6 / NBUF as f64);
        }
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        us[ITERS / 2]
    };

    let batched_bytes = weight_bytes + M * NCOLS * 4 + M * NROWS * 4;

    // ---- Round-1 scalar-accumulate kernel (baseline), best TM ----
    println!();
    println!("=== Q8_0 aosparity ROUND-1 (scalar-acc)  M={M}  ({NROWS} x {NCOLS})  TM sweep ===");
    let mut r1_best = (0i32, f64::MAX);
    for &tm in &[1i32, 2, 4, 8, 16] {
        let run = |bi: usize| unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m_sweep(
                bufs[bi].0.as_ptr(), bufs[bi].1.as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(),
                NROWS as i32, NCOLS as i32, M as i32, tm);
            assert_eq!(rc, 0);
        };
        let us = bench(&run);
        let bw = (batched_bytes as f64 / 1e9) / (us / 1e6);
        println!("  TM={tm:2}: {us:8.2} us  {bw:6.1} GB/s ({:4.1}%)", bw / PEAK_BW_GBS * 100.0);
        if us < r1_best.1 { r1_best = (tm, us); }
    }
    let r1_default = bench(&|bi: usize| unsafe {
        let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m(
            bufs[bi].0.as_ptr(), bufs[bi].1.as_ptr(),
            d_in.as_ptr(), d_out.as_mut_ptr(),
            NROWS as i32, NCOLS as i32, M as i32);
        assert_eq!(rc, 0);
    });
    println!("  ROUND-1 best TM={} at {:.2} us  (default TM=4: {:.2} us)", r1_best.0, r1_best.1, r1_default);

    // ---- Round-2 vector-accumulate kernel, best TM ----
    println!();
    println!("=== Q8_0 aosparity ROUND-2 (vecacc)  M={M}  ({NROWS} x {NCOLS})  TM sweep ===");
    let mut r2_best = (0i32, f64::MAX);
    for &tm in &[1i32, 2, 4, 8, 16] {
        let run = |bi: usize| unsafe {
            let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m_sweep(
                bufs[bi].0.as_ptr(), bufs[bi].1.as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(),
                NROWS as i32, NCOLS as i32, M as i32, tm);
            assert_eq!(rc, 0);
        };
        let us = bench(&run);
        let bw = (batched_bytes as f64 / 1e9) / (us / 1e6);
        println!(
            "  TM={tm:2}: {us:8.2} us  {bw:6.1} GB/s ({:4.1}%)  speedup vs R1-default={:.2}x",
            bw / PEAK_BW_GBS * 100.0, r1_default / us
        );
        if us < r2_best.1 { r2_best = (tm, us); }
    }
    let r2_default = bench(&|bi: usize| unsafe {
        let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m(
            bufs[bi].0.as_ptr(), bufs[bi].1.as_ptr(),
            d_in.as_ptr(), d_out.as_mut_ptr(),
            NROWS as i32, NCOLS as i32, M as i32);
        assert_eq!(rc, 0);
    });
    println!("  ROUND-2 best TM={} at {:.2} us  (default TM=4: {:.2} us)", r2_best.0, r2_best.1, r2_default);

    // ---- ROUND-3: pre-hoist vs hoisted vecacc (the change under test) ----
    // Both are the SAME vecacc math; the only difference is depth-1 load
    // hoisting (software pipelining) in the hoisted (production) kernel. This is
    // the honest speedup number the round is judged on: hoisted / pre-hoist at
    // each TM, and at the shipped default (TM=4).
    println!();
    println!("=== Q8_0 aosparity ROUND-3 (pre-hoist vs hoisted vecacc)  M={M}  TM sweep ===");
    let mut ph_best = (0i32, f64::MAX);
    let mut ho_best = (0i32, f64::MAX);
    for &tm in &[1i32, 2, 4, 8, 16] {
        let ph = bench(&|bi: usize| unsafe {
            let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_prehoist_esimd_m_sweep(
                bufs[bi].0.as_ptr(), bufs[bi].1.as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(),
                NROWS as i32, NCOLS as i32, M as i32, tm);
            assert_eq!(rc, 0);
        });
        let ho = bench(&|bi: usize| unsafe {
            let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m_sweep(
                bufs[bi].0.as_ptr(), bufs[bi].1.as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(),
                NROWS as i32, NCOLS as i32, M as i32, tm);
            assert_eq!(rc, 0);
        });
        println!(
            "  TM={tm:2}: pre-hoist {ph:8.2} us  →  hoisted {ho:8.2} us  =  {:.3}x  (hoisted {:.1} GB/s, {:.1}%)",
            ph / ho,
            (batched_bytes as f64 / 1e9) / (ho / 1e6),
            (batched_bytes as f64 / 1e9) / (ho / 1e6) / PEAK_BW_GBS * 100.0,
        );
        if ph < ph_best.1 { ph_best = (tm, ph); }
        if ho < ho_best.1 { ho_best = (tm, ho); }
    }
    let ph_default = bench(&|bi: usize| unsafe {
        let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_prehoist_esimd_m_sweep(
            bufs[bi].0.as_ptr(), bufs[bi].1.as_ptr(),
            d_in.as_ptr(), d_out.as_mut_ptr(),
            NROWS as i32, NCOLS as i32, M as i32, 4);
        assert_eq!(rc, 0);
    });
    println!(
        "  ROUND-3 default(TM=4): pre-hoist {:.2} us  →  hoisted {:.2} us  =  {:.3}x",
        ph_default, r2_default, ph_default / r2_default
    );
    println!(
        "  ROUND-3 best-TM: pre-hoist {:.2} us (TM={})  →  hoisted {:.2} us (TM={})  =  {:.3}x",
        ph_best.1, ph_best.0, ho_best.1, ho_best.0, ph_best.1 / ho_best.1
    );

    println!();
    println!("=== SPEEDUP (vecacc vs round-1 scalar-acc, M={M}) ===");
    println!("  default(TM=4): round-1 {:.2} us  →  vecacc {:.2} us  =  {:.3}x", r1_default, r2_default, r1_default / r2_default);
    println!("  best-TM:       round-1 {:.2} us (TM={})  →  vecacc {:.2} us (TM={})  =  {:.3}x",
        r1_best.1, r1_best.0, r2_best.1, r2_best.0, r1_best.1 / r2_best.1);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
