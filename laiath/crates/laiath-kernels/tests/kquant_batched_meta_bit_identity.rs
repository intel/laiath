// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gate + A/B bench for the BATCHED-METADATA load-issue transform
//! to the REMAINING multi-M k-quant SOA
//! GEMVs:
//!
//!   * `laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m`  (12 scalar scale bytes
//!     via `decode_q4k_scales_inline` + 2 scalar half d/dmin per block)
//!   * `laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m`  (16 scalar int8 scale
//!     bytes consumed by `q6k_decode_pair` + 1 scalar half d per block)
//!   * `laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_m` (both arms were
//!     still calling the scalar-metadata `q4k_block_accum_m`)
//!   * `laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_m` (K arm Q4_K
//!     scalar, V arm Q6_K scalar)
//!
//! Correctness reference is always `m` sequential seq=1 launches compared with
//! `to_bits()` — the seq=1 kernels keep the SCALAR metadata decode, so that
//! comparison is exactly what validates the vectorized/batched unpack. 0
//! mismatches required (these kernels back spec-decode verify; an argmax flip
//! is a correctness bug).
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:\
//!                /c/Program Files (x86)/Intel/oneAPI/2026.1/bin:$PATH"
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test kquant_batched_meta_bit_identity -- --nocapture --test-threads=1
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test kquant_batched_meta_bit_identity -- --nocapture --test-threads=1 \
//!     --ignored bench_kquant_meta

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const QK_K: usize = 256;

fn f32_to_f16(x: f32) -> u16 { half::f16::from_f32(x).to_bits() }
fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *seed
}
fn urand(seed: &mut u64) -> f32 {
    ((lcg(seed) >> 40) as u32 as f32) / (1u32 << 24) as f32
}

fn dev(gpu: &GpuDevice, h: &[u8]) -> DeviceBuffer<u8> {
    let b = gpu.alloc::<u8>(h.len()).unwrap();
    b.copy_from_host(h).unwrap();
    b
}

// ---------------------------------------------------------------- fixtures

/// Q4_K SOA: per block d:fp16, dmin:fp16, scales:12B (6-bit packed), qs:128B.
struct Q4k { d: DeviceBuffer<u8>, dm: DeviceBuffer<u8>, sc: DeviceBuffer<u8>, qs: DeviceBuffer<u8> }
fn make_q4k(gpu: &GpuDevice, nrows: usize, ncols: usize, seed: u64) -> Q4k {
    let n_blk = nrows * (ncols / QK_K);
    let (mut d, mut dm, mut sc, mut qs) = (vec![], vec![], vec![], vec![]);
    let mut s = seed;
    for _ in 0..n_blk {
        d.extend_from_slice(&f32_to_f16(0.001 + urand(&mut s) * 0.002).to_le_bytes());
        dm.extend_from_slice(&f32_to_f16(0.0005 + urand(&mut s) * 0.001).to_le_bytes());
        for _ in 0..12 { sc.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..128 { qs.push((lcg(&mut s) >> 24) as u8); }
    }
    Q4k { d: dev(gpu, &d), dm: dev(gpu, &dm), sc: dev(gpu, &sc), qs: dev(gpu, &qs) }
}

/// Q5_K SOA: per block d:fp16, dmin:fp16, scales:12B, qh:32B, qs:128B.
struct Q5k {
    d: DeviceBuffer<u8>, dm: DeviceBuffer<u8>, sc: DeviceBuffer<u8>,
    qh: DeviceBuffer<u8>, qs: DeviceBuffer<u8>,
}
fn make_q5k(gpu: &GpuDevice, nrows: usize, ncols: usize, seed: u64) -> Q5k {
    let n_blk = nrows * (ncols / QK_K);
    let (mut d, mut dm, mut sc, mut qh, mut qs) = (vec![], vec![], vec![], vec![], vec![]);
    let mut s = seed;
    for _ in 0..n_blk {
        d.extend_from_slice(&f32_to_f16(0.001 + urand(&mut s) * 0.002).to_le_bytes());
        dm.extend_from_slice(&f32_to_f16(0.0005 + urand(&mut s) * 0.001).to_le_bytes());
        for _ in 0..12 { sc.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..32 { qh.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..128 { qs.push((lcg(&mut s) >> 24) as u8); }
    }
    Q5k { d: dev(gpu, &d), dm: dev(gpu, &dm), sc: dev(gpu, &sc), qh: dev(gpu, &qh), qs: dev(gpu, &qs) }
}

/// Q6_K SOA: per block ql:128B, qh:64B, scales:16B (SIGNED int8), d:fp16.
struct Q6k { ql: DeviceBuffer<u8>, qh: DeviceBuffer<u8>, sc: DeviceBuffer<u8>, d: DeviceBuffer<u8> }
fn make_q6k(gpu: &GpuDevice, nrows: usize, ncols: usize, seed: u64) -> Q6k {
    let n_blk = nrows * (ncols / QK_K);
    let (mut ql, mut qh, mut sc, mut d) = (vec![], vec![], vec![], vec![]);
    let mut s = seed;
    for _ in 0..n_blk {
        for _ in 0..128 { ql.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..64 { qh.push((lcg(&mut s) >> 24) as u8); }
        // Full signed int8 range so the (float)int8 conversion is exercised
        // on both signs (the batched load must sign-extend identically).
        for _ in 0..16 { sc.push((lcg(&mut s) >> 24) as u8); }
        d.extend_from_slice(&f32_to_f16(0.001 + urand(&mut s) * 0.002).to_le_bytes());
    }
    Q6k { ql: dev(gpu, &ql), qh: dev(gpu, &qh), sc: dev(gpu, &sc), d: dev(gpu, &d) }
}

fn make_act(m: usize, ncols: usize, seed: u64) -> Vec<u16> {
    let mut s = seed;
    (0..m * ncols)
        .map(|_| f32_to_bf16(urand(&mut s) + urand(&mut s) + urand(&mut s) + urand(&mut s) - 2.0))
        .collect()
}

/// All four ncols dispatch bands (the band predicate IS the batched-load
/// row-straddle safety argument, so every band must be walked), even + ragged
/// nrows:
///   8192 -> VL=512 K_SPLIT=4 (BLOCKS_PER_ITER=2)
///   5120 -> VL=512 K_SPLIT=2 (dominant production arm)
///   1536 -> VL=512 K_SPLIT=1
///    768 -> VL=256 K_SPLIT=1 (BLOCKS_PER_ITER=1 -> narrower batched load)
const SHAPES: [(usize, usize); 8] = [
    (256, 8192), (258, 8192),
    (256, 5120), (258, 5120),
    (256, 1536), (258, 1536),
    (256, 768),  (258, 768),
];
/// Every M_SUB / M_MAX band boundary plus the >8 arms.
const MS: [usize; 8] = [2, 3, 4, 5, 6, 8, 9, 15];

fn cmp_bits(a: &[f32], b: &[f32]) -> (usize, f32) {
    let mut diff = 0usize;
    let mut worst = 0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        if x.to_bits() != y.to_bits() { diff += 1; worst = worst.max((x - y).abs()); }
    }
    (diff, worst)
}

// -------------------------------------------------------------- correctness

#[test]
fn q5k_batched_meta_bit_identical_to_seq1() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut failures = Vec::new();
    let mut checked = 0usize;

    for &(nrows, ncols) in &SHAPES {
        let f = make_q5k(&gpu, nrows, ncols, 0x5A53 ^ (ncols as u64) ^ (nrows as u64));
        for &m in &MS {
            let act = make_act(m, ncols, 0xBEEF ^ (m as u64) ^ (ncols as u64));
            let d_in = gpu.alloc::<u16>(m * ncols).unwrap();
            d_in.copy_from_host(&act).unwrap();
            let d_m = gpu.alloc::<f32>(m * nrows).unwrap();
            unsafe {
                let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(
                    f.d.as_ptr(), f.dm.as_ptr(), f.sc.as_ptr(), f.qh.as_ptr(), f.qs.as_ptr(),
                    d_in.as_ptr(), d_m.as_mut_ptr(), nrows as i32, ncols as i32, m as i32);
                assert_eq!(rc, 0, "q5k _m rc {nrows}x{ncols} m={m}");
            }
            let mut h_m = vec![0f32; m * nrows];
            d_m.copy_to_host(&mut h_m).unwrap();

            let mut diff = 0usize;
            let mut worst = 0f32;
            for mi in 0..m {
                let d1 = gpu.alloc::<u16>(ncols).unwrap();
                d1.copy_from_host(&act[mi * ncols..(mi + 1) * ncols]).unwrap();
                let o1 = gpu.alloc::<f32>(nrows).unwrap();
                unsafe {
                    let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_bf16in(
                        f.d.as_ptr(), f.dm.as_ptr(), f.sc.as_ptr(), f.qh.as_ptr(), f.qs.as_ptr(),
                        d1.as_ptr(), o1.as_mut_ptr(), nrows as i32, ncols as i32);
                    assert_eq!(rc, 0, "q5k seq1 rc");
                }
                let mut h1 = vec![0f32; nrows];
                o1.copy_to_host(&mut h1).unwrap();
                let (d_, w_) = cmp_bits(&h_m[mi * nrows..(mi + 1) * nrows], &h1);
                diff += d_; worst = worst.max(w_);
            }
            checked += 1;
            if diff != 0 {
                failures.push(format!("q5k {nrows}x{ncols} m={m}: {diff}/{} mismatches (worst {worst:.3e})", m * nrows));
            } else {
                eprintln!("[q5k-meta] {nrows:<4}x{ncols:<5} m={m:<2} BIT-IDENTICAL ({} vals)", m * nrows);
            }
        }
    }
    eprintln!("[q5k-meta] {checked} grid points checked");
    assert!(failures.is_empty(), "Q5_K multi-M batched-metadata NOT bit-identical: {failures:#?}");
}

#[test]
fn q6k_batched_meta_bit_identical_to_seq1() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut failures = Vec::new();
    let mut checked = 0usize;

    for &(nrows, ncols) in &SHAPES {
        let f = make_q6k(&gpu, nrows, ncols, 0x6A53 ^ (ncols as u64) ^ (nrows as u64));
        for &m in &MS {
            let act = make_act(m, ncols, 0xBEEF ^ (m as u64) ^ (ncols as u64));
            let d_in = gpu.alloc::<u16>(m * ncols).unwrap();
            d_in.copy_from_host(&act).unwrap();
            let d_m = gpu.alloc::<f32>(m * nrows).unwrap();
            unsafe {
                let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                    f.ql.as_ptr(), f.qh.as_ptr(), f.sc.as_ptr(), f.d.as_ptr(),
                    d_in.as_ptr(), d_m.as_mut_ptr(), nrows as i32, ncols as i32, m as i32);
                assert_eq!(rc, 0, "q6k _m rc {nrows}x{ncols} m={m}");
            }
            let mut h_m = vec![0f32; m * nrows];
            d_m.copy_to_host(&mut h_m).unwrap();

            let mut diff = 0usize;
            let mut worst = 0f32;
            for mi in 0..m {
                let d1 = gpu.alloc::<u16>(ncols).unwrap();
                d1.copy_from_host(&act[mi * ncols..(mi + 1) * ncols]).unwrap();
                let o1 = gpu.alloc::<f32>(nrows).unwrap();
                unsafe {
                    let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in(
                        f.ql.as_ptr(), f.qh.as_ptr(), f.sc.as_ptr(), f.d.as_ptr(),
                        d1.as_ptr(), o1.as_mut_ptr(), nrows as i32, ncols as i32);
                    assert_eq!(rc, 0, "q6k seq1 rc");
                }
                let mut h1 = vec![0f32; nrows];
                o1.copy_to_host(&mut h1).unwrap();
                let (d_, w_) = cmp_bits(&h_m[mi * nrows..(mi + 1) * nrows], &h1);
                diff += d_; worst = worst.max(w_);
            }
            checked += 1;
            if diff != 0 {
                failures.push(format!("q6k {nrows}x{ncols} m={m}: {diff}/{} mismatches (worst {worst:.3e})", m * nrows));
            } else {
                eprintln!("[q6k-meta] {nrows:<4}x{ncols:<5} m={m:<2} BIT-IDENTICAL ({} vals)", m * nrows);
            }
        }
    }
    eprintln!("[q6k-meta] {checked} grid points checked");
    assert!(failures.is_empty(), "Q6_K multi-M batched-metadata NOT bit-identical: {failures:#?}");
}

#[test]
fn fused_kv_batched_meta_bit_identical_to_seq1() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut failures = Vec::new();
    let mut checked = 0usize;

    for &(nrows, ncols) in &SHAPES {
        let k4 = make_q4k(&gpu, nrows, ncols, 0x4A53 ^ (ncols as u64) ^ (nrows as u64));
        let v4 = make_q4k(&gpu, nrows, ncols, 0x4B53 ^ (ncols as u64) ^ (nrows as u64));
        let v6 = make_q6k(&gpu, nrows, ncols, 0x6B53 ^ (ncols as u64) ^ (nrows as u64));
        for &m in &MS {
            let act = make_act(m, ncols, 0xBEEF ^ (m as u64) ^ (ncols as u64));
            let d_in = gpu.alloc::<u16>(m * ncols).unwrap();
            d_in.copy_from_host(&act).unwrap();

            // ---- Q4_K / Q4_K
            let ko = gpu.alloc::<f32>(m * nrows).unwrap();
            let vo = gpu.alloc::<f32>(m * nrows).unwrap();
            unsafe {
                let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_m(
                    k4.d.as_ptr(), k4.dm.as_ptr(), k4.sc.as_ptr(), k4.qs.as_ptr(),
                    v4.d.as_ptr(), v4.dm.as_ptr(), v4.sc.as_ptr(), v4.qs.as_ptr(),
                    d_in.as_ptr(), ko.as_mut_ptr(), vo.as_mut_ptr(),
                    nrows as i32, ncols as i32, m as i32);
                assert_eq!(rc, 0, "q4k_q4k kv_m rc {nrows}x{ncols} m={m}");
            }
            let mut hk = vec![0f32; m * nrows];
            let mut hv = vec![0f32; m * nrows];
            ko.copy_to_host(&mut hk).unwrap();
            vo.copy_to_host(&mut hv).unwrap();

            // ---- Q4_K / Q6_K
            let ko2 = gpu.alloc::<f32>(m * nrows).unwrap();
            let vo2 = gpu.alloc::<f32>(m * nrows).unwrap();
            unsafe {
                let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_m(
                    k4.d.as_ptr(), k4.dm.as_ptr(), k4.sc.as_ptr(), k4.qs.as_ptr(),
                    v6.ql.as_ptr(), v6.qh.as_ptr(), v6.sc.as_ptr(), v6.d.as_ptr(),
                    d_in.as_ptr(), ko2.as_mut_ptr(), vo2.as_mut_ptr(),
                    nrows as i32, ncols as i32, m as i32);
                assert_eq!(rc, 0, "q4k_q6k kv_m rc {nrows}x{ncols} m={m}");
            }
            let mut hk2 = vec![0f32; m * nrows];
            let mut hv2 = vec![0f32; m * nrows];
            ko2.copy_to_host(&mut hk2).unwrap();
            vo2.copy_to_host(&mut hv2).unwrap();

            // Reference: m sequential seq=1 launches per weight set.
            let mut acc = [(0usize, 0f32); 4];
            for mi in 0..m {
                let d1 = gpu.alloc::<u16>(ncols).unwrap();
                d1.copy_from_host(&act[mi * ncols..(mi + 1) * ncols]).unwrap();
                let o1 = gpu.alloc::<f32>(nrows).unwrap();
                let mut h1 = vec![0f32; nrows];

                for (idx, q) in [&k4, &v4].iter().enumerate() {
                    unsafe {
                        let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in(
                            q.d.as_ptr(), q.dm.as_ptr(), q.sc.as_ptr(), q.qs.as_ptr(),
                            d1.as_ptr(), o1.as_mut_ptr(), nrows as i32, ncols as i32);
                        assert_eq!(rc, 0, "q4k seq1 rc");
                    }
                    o1.copy_to_host(&mut h1).unwrap();
                    let got: &[f32] = if idx == 0 { &hk[mi * nrows..(mi + 1) * nrows] }
                                      else { &hv[mi * nrows..(mi + 1) * nrows] };
                    let (d_, w_) = cmp_bits(got, &h1);
                    acc[idx].0 += d_; acc[idx].1 = acc[idx].1.max(w_);
                    if idx == 0 {
                        // Same K weights back the Q4_K/Q6_K kernel's K arm.
                        let (d2, w2) = cmp_bits(&hk2[mi * nrows..(mi + 1) * nrows], &h1);
                        acc[2].0 += d2; acc[2].1 = acc[2].1.max(w2);
                    }
                }
                unsafe {
                    let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in(
                        v6.ql.as_ptr(), v6.qh.as_ptr(), v6.sc.as_ptr(), v6.d.as_ptr(),
                        d1.as_ptr(), o1.as_mut_ptr(), nrows as i32, ncols as i32);
                    assert_eq!(rc, 0, "q6k seq1 rc");
                }
                o1.copy_to_host(&mut h1).unwrap();
                let (d3, w3) = cmp_bits(&hv2[mi * nrows..(mi + 1) * nrows], &h1);
                acc[3].0 += d3; acc[3].1 = acc[3].1.max(w3);
            }

            let names = ["q4k/q4k K", "q4k/q4k V", "q4k/q6k K", "q4k/q6k V"];
            checked += 1;
            for (i, n) in names.iter().enumerate() {
                if acc[i].0 != 0 {
                    failures.push(format!("{n} {nrows}x{ncols} m={m}: {}/{} mismatches (worst {:.3e})",
                        acc[i].0, m * nrows, acc[i].1));
                }
            }
            if acc.iter().all(|a| a.0 == 0) {
                eprintln!("[kv-meta] {nrows:<4}x{ncols:<5} m={m:<2} all 4 arms BIT-IDENTICAL");
            }
        }
    }
    eprintln!("[kv-meta] {checked} grid points checked");
    assert!(failures.is_empty(), "fused-KV multi-M batched-metadata NOT bit-identical: {failures:#?}");
}

// ---------------------------------------------------------------- A/B bench

/// Enqueue `iters` back-to-back launches then sync ONCE. In-order queue
/// (`gpu_runtime.cpp`), so total/iters approximates per-launch device time.
/// Median of `reps`. Warmup discarded (first call after a SYCL rebuild JITs).
fn bench<F: FnMut()>(gpu: &GpuDevice, mut f: F) -> f64 {
    for _ in 0..3 { f(); }
    gpu.sync();
    let mut v = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        for _ in 0..10 { f(); }
        gpu.sync();
        v.push(t0.elapsed().as_secs_f64() * 1e6 / 10.0);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[2]
}

#[test]
#[ignore = "perf; run explicitly"]
fn bench_kquant_meta() {
    let gpu = GpuDevice::init().expect("GPU init");
    let ms: [usize; 5] = [2, 3, 4, 6, 8];

    // ---- Q5_K standalone _m
    for &(nrows, ncols) in &[(17408usize, 5120usize), (5120, 17408), (2048, 5120)] {
        let f = make_q5k(&gpu, nrows, ncols, 0x5A53);
        let bpr = ncols / QK_K;
        let wbytes = nrows * bpr * (2 + 2 + 12 + 32 + 128);
        eprintln!("\n=== Q5_K _m  {nrows}x{ncols}  ({:.1} MiB/pass) ===", wbytes as f64 / 1048576.0);
        let act = make_act(8, ncols, 0xBEEF);
        let d_in = gpu.alloc::<u16>(8 * ncols).unwrap(); d_in.copy_from_host(&act).unwrap();
        let d_out = gpu.alloc::<f32>(8 * nrows).unwrap();
        for &m in &ms {
            let t = bench(&gpu, || unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(
                    f.d.as_ptr(), f.dm.as_ptr(), f.sc.as_ptr(), f.qh.as_ptr(), f.qs.as_ptr(),
                    d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32, m as i32);
            });
            eprintln!("Q5K {nrows}x{ncols} m={m:<2} {t:>9.1} us  {:>7.1} GB/s",
                      wbytes as f64 / 1e9 / (t / 1e6));
        }
    }

    // ---- Q6_K standalone _m (incl. the lm_head shape)
    for &(nrows, ncols) in &[
        (17408usize, 5120usize), (5120, 17408), (151936, 2048),
        // Q6_K's actual production-reachable shapes: lm_head (above) and the
        // MoE routed-expert down-proj (`moe_qwen.rs` -> `_bf16io_m`), plus the
        // narrow-N sweep that isolates where the deep-K regression starts.
        (2048, 768), (2048, 2048), (2048, 5120), (512, 5120), (5120, 5120),
    ] {
        let f = make_q6k(&gpu, nrows, ncols, 0x6A53);
        let bpr = ncols / QK_K;
        let wbytes = nrows * bpr * 210;
        eprintln!("\n=== Q6_K _m  {nrows}x{ncols}  ({:.1} MiB/pass) ===", wbytes as f64 / 1048576.0);
        let act = make_act(8, ncols, 0xBEEF);
        let d_in = gpu.alloc::<u16>(8 * ncols).unwrap(); d_in.copy_from_host(&act).unwrap();
        let d_out = gpu.alloc::<f32>(8 * nrows).unwrap();
        for &m in &ms {
            let t = bench(&gpu, || unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                    f.ql.as_ptr(), f.qh.as_ptr(), f.sc.as_ptr(), f.d.as_ptr(),
                    d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32, m as i32);
            });
            eprintln!("Q6K {nrows}x{ncols} m={m:<2} {t:>9.1} us  {:>7.1} GB/s",
                      wbytes as f64 / 1e9 / (t / 1e6));
        }
    }

    // ---- fused KV (production K/V projection shapes: nrows = kv_dim)
    for &(nrows, ncols) in &[(512usize, 2048usize), (1024, 2048), (512, 5120), (1024, 5120)] {
        let k4 = make_q4k(&gpu, nrows, ncols, 0x4A53);
        let v4 = make_q4k(&gpu, nrows, ncols, 0x4B53);
        let v6 = make_q6k(&gpu, nrows, ncols, 0x6B53);
        let bpr = ncols / QK_K;
        let b44 = nrows * bpr * 144 * 2;
        let b46 = nrows * bpr * (144 + 210);
        eprintln!("\n=== fused KV {nrows}x{ncols} (q4k/q4k {:.2} MiB, q4k/q6k {:.2} MiB per pass) ===",
                  b44 as f64 / 1048576.0, b46 as f64 / 1048576.0);
        let act = make_act(8, ncols, 0xBEEF);
        let d_in = gpu.alloc::<u16>(8 * ncols).unwrap(); d_in.copy_from_host(&act).unwrap();
        let ko = gpu.alloc::<f32>(8 * nrows).unwrap();
        let vo = gpu.alloc::<f32>(8 * nrows).unwrap();
        for &m in &ms {
            let t44 = bench(&gpu, || unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_m(
                    k4.d.as_ptr(), k4.dm.as_ptr(), k4.sc.as_ptr(), k4.qs.as_ptr(),
                    v4.d.as_ptr(), v4.dm.as_ptr(), v4.sc.as_ptr(), v4.qs.as_ptr(),
                    d_in.as_ptr(), ko.as_mut_ptr(), vo.as_mut_ptr(),
                    nrows as i32, ncols as i32, m as i32);
            });
            let t46 = bench(&gpu, || unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_m(
                    k4.d.as_ptr(), k4.dm.as_ptr(), k4.sc.as_ptr(), k4.qs.as_ptr(),
                    v6.ql.as_ptr(), v6.qh.as_ptr(), v6.sc.as_ptr(), v6.d.as_ptr(),
                    d_in.as_ptr(), ko.as_mut_ptr(), vo.as_mut_ptr(),
                    nrows as i32, ncols as i32, m as i32);
            });
            eprintln!("KV {nrows}x{ncols} m={m:<2} q4k/q4k {t44:>8.1} us ({:>6.1} GB/s)  q4k/q6k {t46:>8.1} us ({:>6.1} GB/s)",
                      b44 as f64 / 1e9 / (t44 / 1e6), b46 as f64 / 1e9 / (t46 / 1e6));
        }
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
