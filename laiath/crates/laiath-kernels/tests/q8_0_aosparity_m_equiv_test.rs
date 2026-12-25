// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Bit-identity + perf harness for the batched (multi-M) Q8_0 AOS-parity
//! ESIMD kernel `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m`.
//!
//! CONTEXT: PR #893 routes GDN's QKV projection (Q8_0 on the production
//! UD-Q4_K_M build) through the non-oneDNN "aosparity" kernel to kill a cross-device
//! numerical divergence (issues #841/#842). That kernel is called ONE TOKEN
//! AT A TIME in gdn.rs's prefill loop, re-reading the full ~8.5 MB weight
//! matrix every token → ~seq_len× the DRAM traffic. The batched kernel reads
//! each weight block once and fans it out across all M tokens.
//!
//! BIT-IDENTITY is the non-negotiable gate: the entire point of #893 is a
//! kernel whose reduction order is fixed and device-independent. The batched
//! output MUST be byte-for-byte equal to calling the M=1 kernel seq_len times.
//! If it isn't, the batched kernel is unsafe and must NOT be wired in.
//!
//! Shape mirrors Qwen3.6-35B GDN attn_qkv: hidden=2048 (ncols), qkv_dim=4096
//! (nrows). Prefill chunk sizes ≤ 64.
//!
//! Run (esimd-kernel-testing conventions: NBUF≥4 cache-bust, warmup=20,
//! iters=100, working set > L3):
//!   . <path-to>/oneapi_env.sh
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q8_0_aosparity_m_equiv_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::{
    laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd,
    laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m,
    laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m_sweep,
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

/// Build a Q8_0 SOA tensor for `[nrows, ncols]` in the exact layout the kernel
/// reads (matches q8_0_kq_view in weights.rs):
///   scales: fp16 [nrows * blocks_per_row]
///   values: i8   [nrows * ncols]   (32 per block, contiguous per row)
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
        let v = ((lcg(&mut s) >> 24) & 0xff) as i32 - 128; // signed [-128, 127]
        values.push(v as u8);
    }
    (scales, values)
}

/// Input [m, ncols] as f32 (the aosparity kernel is f32-in, unlike bf16in_m).
fn make_input(m: usize, ncols: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(m * ncols);
    for mi in 0..m {
        for i in 0..ncols {
            v.push((((i + mi * 7) as f32) * 0.013).sin());
        }
    }
    v
}

// ---------- BIT-IDENTITY: batched-M must equal M sequential M=1 calls ----------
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
fn q8_0_aosparity_m_bit_identical_to_seq1() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[q8aos_m] device: {}", gpu.device_name());

    const NROWS: usize = 4096; // qkv_dim
    const NCOLS: usize = 2048; // hidden

    let (scales, values) = make_q8_0_soa(NROWS, NCOLS, 0x8055 ^ NCOLS as u64);
    let d_scales = gpu.alloc::<u8>(scales.len()).unwrap();
    d_scales.copy_from_host(&scales).unwrap();
    let d_values = gpu.alloc::<u8>(values.len()).unwrap();
    d_values.copy_from_host(&values).unwrap();

    // Compare batched output vs the M=1 reference, byte-for-byte.
    let check = |m: usize, tag: &str, out_m: &[f32], reference: &[f32]| {
        let mut mism = 0usize;
        let mut worst = 0f32;
        let mut first: Vec<(usize, f32, f32)> = Vec::new();
        for (i, (&a, &b)) in out_m.iter().zip(reference.iter()).enumerate() {
            assert!(!a.is_nan(), "m={m} {tag} idx={i}: batched output is NaN");
            if a.to_bits() != b.to_bits() {
                mism += 1;
                if first.len() < 10 {
                    first.push((i, b, a));
                }
                worst = worst.max((a - b).abs());
            }
        }
        if mism != 0 {
            eprintln!("[q8aos_m] m={m} {tag}: {mism} bit-mismatches (worst abs {worst:.3e})");
            for (i, s, mt) in &first {
                eprintln!("  idx={i} seq1={s} batched={mt} delta={}", (s - mt).abs());
            }
        }
        assert_eq!(
            mism, 0,
            "m={m} {tag}: batched kernel is NOT bit-identical to M=1×{m} (worst abs {worst:.3e}) — \
             breaks the device-independent-reduction guarantee #893 depends on"
        );
    };

    // seq_len sweep spans the prefill chunk range. Every TM tile ∈ {1,2,4,8,16}
    // (plus the shipped default) must be byte-for-byte == the M=1 loop.
    for &m in &[1usize, 8, 16, 32, 48, 64] {
        let input = make_input(m, NCOLS);
        let d_in = gpu.alloc::<f32>(m * NCOLS).unwrap();
        d_in.copy_from_host(&input).unwrap();

        // ---- Reference: M=1 kernel called m times (the current gdn.rs loop) ----
        let mut reference = vec![0f32; m * NROWS];
        for mi in 0..m {
            let row_in = &input[mi * NCOLS..(mi + 1) * NCOLS];
            let d_in1 = gpu.alloc::<f32>(NCOLS).unwrap();
            d_in1.copy_from_host(row_in).unwrap();
            let d_out1 = gpu.alloc::<f32>(NROWS).unwrap();
            unsafe {
                let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
                    d_scales.as_ptr(),
                    d_values.as_ptr(),
                    d_in1.as_ptr(),
                    d_out1.as_mut_ptr(),
                    NROWS as i32,
                    NCOLS as i32,
                );
                assert_eq!(rc, 0, "m={m} mi={mi} single-M kernel rc");
            }
            gpu.sync();
            d_out1
                .copy_to_host(&mut reference[mi * NROWS..(mi + 1) * NROWS])
                .unwrap();
        }

        // ---- Shipped default (TM=4 internally) ----
        let d_out_m = gpu.alloc::<f32>(m * NROWS).unwrap();
        unsafe {
            let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m(
                d_scales.as_ptr(),
                d_values.as_ptr(),
                d_in.as_ptr(),
                d_out_m.as_mut_ptr(),
                NROWS as i32,
                NCOLS as i32,
                m as i32,
            );
            assert_eq!(rc, 0, "m={m} batched kernel rc");
        }
        gpu.sync();
        let mut out_m = vec![0f32; m * NROWS];
        d_out_m.copy_to_host(&mut out_m).unwrap();
        check(m, "default", &out_m, &reference);

        // ---- Every TM tile ----
        for &tm in &[1i32, 2, 4, 8, 16] {
            let d_out_tm = gpu.alloc::<f32>(m * NROWS).unwrap();
            unsafe {
                let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m_sweep(
                    d_scales.as_ptr(),
                    d_values.as_ptr(),
                    d_in.as_ptr(),
                    d_out_tm.as_mut_ptr(),
                    NROWS as i32,
                    NCOLS as i32,
                    m as i32,
                    tm,
                );
                assert_eq!(rc, 0, "m={m} tm={tm} sweep kernel rc");
            }
            gpu.sync();
            let mut out_tm = vec![0f32; m * NROWS];
            d_out_tm.copy_to_host(&mut out_tm).unwrap();
            check(m, &format!("TM={tm}"), &out_tm, &reference);
        }

        println!("  [bit-identity] m={m}: default + TM{{1,2,4,8,16}} all byte-for-byte == M=1 x {m}");
    }
}

// ---------- PERF: batched BW at seq_len=48 vs per-token-loop cost ----------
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
fn bench_q8_0_aosparity_m_bw() {
    let gpu = GpuDevice::init().unwrap();

    const NROWS: usize = 4096; // qkv_dim
    const NCOLS: usize = 2048; // hidden
    const M: usize = 48;
    const NBUF: usize = 4; // 4 x ~8.5 MB = ~34 MB > L3 → cold weight stream
    const WARMUP: usize = 20;
    const ITERS: usize = 100;

    let bpr = NCOLS / Q8_0_BLK;
    let weight_bytes = NROWS * bpr * 2 + NROWS * NCOLS; // scales fp16 + values i8

    // NBUF independent weight sets, each seeded differently (cache-busting).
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

    // ---- Path A: batched multi-M kernel (one launch) ----
    let run = |bi: usize| unsafe {
        let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m(
            bufs[bi].0.as_ptr(),
            bufs[bi].1.as_ptr(),
            d_in.as_ptr(),
            d_out.as_mut_ptr(),
            NROWS as i32,
            NCOLS as i32,
            M as i32,
        );
        assert_eq!(rc, 0);
    };

    // ---- Path B: current gdn.rs per-token loop (M sequential M=1 launches) ----
    let run_loop = |bi: usize| unsafe {
        for t in 0..M {
            let ip = d_in.as_ptr().add(t * NCOLS);
            let op = d_out.as_mut_ptr().add(t * NROWS);
            let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
                bufs[bi].0.as_ptr(),
                bufs[bi].1.as_ptr(),
                ip,
                op,
                NROWS as i32,
                NCOLS as i32,
            );
            assert_eq!(rc, 0);
        }
    };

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

    let loop_us = bench(&run_loop);

    // Sweep TM to find the best tile, then also time the shipped default kernel.
    println!();
    println!("=== Q8_0 aosparity_m  M={M}  ({NROWS} x {NCOLS})  TM sweep ===");
    let batched_bytes = weight_bytes + M * NCOLS * 4 + M * NROWS * 4;
    let mut best = (0i32, f64::MAX);
    for &tm in &[1i32, 2, 4, 8, 16] {
        let run_tm = |bi: usize| unsafe {
            let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m_sweep(
                bufs[bi].0.as_ptr(),
                bufs[bi].1.as_ptr(),
                d_in.as_ptr(),
                d_out.as_mut_ptr(),
                NROWS as i32,
                NCOLS as i32,
                M as i32,
                tm,
            );
            assert_eq!(rc, 0);
        };
        let us = bench(&run_tm);
        let bw = (batched_bytes as f64 / 1e9) / (us / 1e6);
        let reads = (M + tm as usize - 1) / tm as usize;
        println!(
            "  TM={tm:2}: {us:8.2} us   {bw:6.1} GB/s ({:4.1}% of {})   weight re-reads={reads}   speedup vs loop={:.2}x",
            bw / PEAK_BW_GBS * 100.0,
            PEAK_BW_GBS as u32,
            loop_us / us
        );
        if us < best.1 {
            best = (tm, us);
        }
    }
    println!("  BEST TM={} at {:.2} us", best.0, best.1);

    let med_us = bench(&run); // shipped default (TM=4)

    // Batched: weight read (per tile) + input + output.
    let bw = (batched_bytes as f64 / 1e9) / (med_us / 1e6);

    // Per-token loop: weight re-read M times + input + output (theoretical).
    let loop_bytes = weight_bytes * M + M * NCOLS * 4 + M * NROWS * 4;
    let loop_ratio = loop_bytes as f64 / batched_bytes as f64;

    println!();
    println!("=== Q8_0 aosparity_m  M={M}  ({NROWS} x {NCOLS}) ===");
    println!("  weight/launch:   {:.3} MB", weight_bytes as f64 / 1e6);
    println!("  batched traffic: {:.3} MB", batched_bytes as f64 / 1e6);
    println!("  median time:     {:.2} us", med_us);
    println!(
        "  BW:              {:.1} GB/s ({:.1}% of {})",
        bw,
        bw / PEAK_BW_GBS * 100.0,
        PEAK_BW_GBS as u32
    );
    println!(
        "  per-token loop moves {:.1} MB → batched is {:.1}x fewer bytes",
        loop_bytes as f64 / 1e6,
        loop_ratio
    );
    println!(
        "  per-token loop time: {:.2} us  →  batched speedup: {:.2}x (wall-clock)",
        loop_us,
        loop_us / med_us
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
