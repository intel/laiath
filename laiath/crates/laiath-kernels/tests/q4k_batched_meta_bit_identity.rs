// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gate for the BATCHED-METADATA load-issue transform on the Q4_K multi-M SOA
//! GEMV (`submit_q4_k_soa_bf16in_m`, see its LOAD ISSUE / BATCHED METADATA
//! header block) --- kernel_optimizer run `q4k_opt_b390_v5`
//! node 10's load-issue delta on the post-#1263 kernel.
//!
//! The transform replaces the 14 narrow sub-dword metadata sends per Q4_K
//! block (12 scalar `scales[j]` bytes + 2 scalar `d`/`dmin` halves) with 3
//! wide `block_load`s per K-chunk plus a VECTORIZED 6-bit sc/mn unpack. Two
//! things need gating, and `tests/q4k_multi_m_bitexact.rs` covers neither
//! fully:
//!
//!   1. The vectorized unpack must be BITWISE equal to the scalar
//!      `decode_q4k_scales_inline` the seq=1 kernel still uses. Reference is
//!      therefore `m` sequential seq=1 launches, compared with `to_bits()` ---
//!      0 mismatches, same discipline as PR #1263/#1265, because this kernel
//!      backs spec-decode verify and an argmax flip is a correctness bug.
//!   2. The batched load spans `BLOCKS_PER_ITER` consecutive blocks from
//!      `blk_base`, so it must never straddle the end of a weight row. The
//!      invariant is `(ncols / K_SPLIT) % VL == 0`, which each ncols band
//!      predicate in the FFI encodes (modulus VL*K_SPLIT). This test walks
//!      ALL FOUR bands --- including the VL=256 / BLOCKS_PER_ITER=1 arm, whose
//!      batched load is a distinct width --- at even AND ragged nrows.
//!      `q4k_multi_m_bitexact.rs` only exercises 2 of the 4 bands at one even
//!      nrows.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:\
//!                /c/Program Files (x86)/Intel/oneAPI/2026.1/bin:$PATH"
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q4k_batched_meta_bit_identity -- --nocapture --test-threads=1
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q4k_batched_meta_bit_identity -- --nocapture --test-threads=1 \
//!     --ignored bench_q4k_meta_ab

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
    ((lcg(seed) >> 40) as u32 as f32) / (1u32 << 24) as f32
}

/// Q4_K SOA fixture in the exact layout the kernel reads: per block
/// d:fp16, dmin:fp16, scales:12B (6-bit packed sc/mn x8), qs:128B.
/// `scales` bytes are fully random so every 6-bit field --- including the
/// `>>6` high-bit halves the vectorized unpack recombines --- is exercised.
fn make_q4k_soa(nrows: usize, ncols: usize, seed_base: u64)
    -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)
{
    let bpr = ncols / QK_K;
    let n_blk = nrows * bpr;
    let mut d = Vec::with_capacity(n_blk * 2);
    let mut dm = Vec::with_capacity(n_blk * 2);
    let mut sc = Vec::with_capacity(n_blk * 12);
    let mut qs = Vec::with_capacity(n_blk * 128);
    let mut s = seed_base;
    for _ in 0..n_blk {
        let dv = 0.001_f32 + urand(&mut s) * 0.002;
        let dmv = 0.0005_f32 + urand(&mut s) * 0.001;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
        dm.extend_from_slice(&f32_to_f16(dmv).to_le_bytes());
        for _ in 0..12 { sc.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..128 { qs.push((lcg(&mut s) >> 24) as u8); }
    }
    (d, dm, sc, qs)
}

struct Fixture {
    d: laiath_kernels::gpu::DeviceBuffer<u8>,
    dm: laiath_kernels::gpu::DeviceBuffer<u8>,
    sc: laiath_kernels::gpu::DeviceBuffer<u8>,
    qs: laiath_kernels::gpu::DeviceBuffer<u8>,
}

fn upload(gpu: &GpuDevice, nrows: usize, ncols: usize, seed: u64) -> Fixture {
    let (d, dm, sc, qs) = make_q4k_soa(nrows, ncols, seed);
    let bd = gpu.alloc::<u8>(d.len()).unwrap(); bd.copy_from_host(&d).unwrap();
    let bdm = gpu.alloc::<u8>(dm.len()).unwrap(); bdm.copy_from_host(&dm).unwrap();
    let bsc = gpu.alloc::<u8>(sc.len()).unwrap(); bsc.copy_from_host(&sc).unwrap();
    let bqs = gpu.alloc::<u8>(qs.len()).unwrap(); bqs.copy_from_host(&qs).unwrap();
    Fixture { d: bd, dm: bdm, sc: bsc, qs: bqs }
}

fn make_act(m: usize, ncols: usize, seed: u64) -> Vec<u16> {
    let mut s = seed;
    let mut v = Vec::with_capacity(m * ncols);
    for _ in 0..(m * ncols) {
        let g = urand(&mut s) + urand(&mut s) + urand(&mut s) + urand(&mut s) - 2.0;
        v.push(f32_to_bf16(g));
    }
    v
}

// ---------------------------------------------------------------- correctness

#[test]
fn q4k_batched_meta_bit_identical_to_seq1() {
    let gpu = GpuDevice::init().expect("GPU init");

    // All four ncols dispatch bands (the band predicate IS the batched-load
    // row-straddle safety argument, so every band must be walked):
    //   8192 -> VL=512 K_SPLIT=4 (BLOCKS_PER_ITER=2)
    //   5120 -> VL=512 K_SPLIT=2 (the dominant production arm)
    //   1536 -> VL=512 K_SPLIT=1
    //    768 -> VL=256 K_SPLIT=1 (BLOCKS_PER_ITER=1 -> narrower batched load)
    // Even + ragged nrows (ragged exercises the `n < nrows` guard and the
    // partial trailing row-group).
    // Plus the literal DSpark K=5 verify (m=6) production shapes of the
    // MiniCPM-V-4.7-35B-A3B / qwen35moe backbone (WP-P11): 8192x2048 (GDN
    // attn_qkv / FA Q+gate), 4096x2048 (GDN attn_gate), 2048x4096 (GDN
    // ssm_out / o_proj), and an odd-ragged 515 rows that leaves a partial
    // row tile INSIDE one work-item (multi-row-per-thread tail guard).
    let shapes: [(usize, usize); 12] = [
        (512, 8192), (514, 8192),
        (512, 5120), (514, 5120),
        (512, 1536), (514, 1536),
        (512, 768),  (514, 768),
        (8192, 2048), (4096, 2048), (2048, 4096), (515, 2048),
    ];
    // Every M_SUB band boundary (2 | 3,4 | 5,6 | 7,8) plus the >M_SUB m-axis
    // grid split (9, 15).
    let ms: [usize; 8] = [2, 3, 4, 5, 6, 8, 9, 15];

    let mut failures: Vec<String> = Vec::new();
    let mut checked = 0usize;

    for &(nrows, ncols) in &shapes {
        let f = upload(&gpu, nrows, ncols, 0x4A53 ^ (ncols as u64) ^ (nrows as u64));
        for &m in &ms {
            let act = make_act(m, ncols, 0xBEEF ^ (m as u64) ^ (ncols as u64));
            let d_in = gpu.alloc::<u16>(m * ncols).unwrap();
            d_in.copy_from_host(&act).unwrap();

            // Multi-M kernel (batched metadata + vectorized unpack).
            let d_m = gpu.alloc::<f32>(m * nrows).unwrap();
            unsafe {
                let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                    f.d.as_ptr(), f.dm.as_ptr(), f.sc.as_ptr(), f.qs.as_ptr(),
                    d_in.as_ptr(), d_m.as_mut_ptr(), nrows as i32, ncols as i32, m as i32);
                assert_eq!(rc, 0, "_m rc nrows={nrows} ncols={ncols} m={m}");
            }
            let mut h_m = vec![0f32; m * nrows];
            d_m.copy_to_host(&mut h_m).unwrap();

            // Reference: `m` sequential seq=1 launches. The seq=1 kernel still
            // uses the SCALAR `decode_q4k_scales_inline`, so this comparison
            // is exactly what validates the vectorized unpack.
            let mut diff = 0usize;
            let mut worst = 0f32;
            for mi in 0..m {
                let d_in1 = gpu.alloc::<u16>(ncols).unwrap();
                d_in1.copy_from_host(&act[mi * ncols..(mi + 1) * ncols]).unwrap();
                let d_out1 = gpu.alloc::<f32>(nrows).unwrap();
                unsafe {
                    let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in(
                        f.d.as_ptr(), f.dm.as_ptr(), f.sc.as_ptr(), f.qs.as_ptr(),
                        d_in1.as_ptr(), d_out1.as_mut_ptr(), nrows as i32, ncols as i32);
                    assert_eq!(rc, 0, "seq1 rc nrows={nrows} ncols={ncols} m={m} mi={mi}");
                }
                let mut h1 = vec![0f32; nrows];
                d_out1.copy_to_host(&mut h1).unwrap();
                for n in 0..nrows {
                    let a = h_m[mi * nrows + n];
                    let b = h1[n];
                    if a.to_bits() != b.to_bits() {
                        diff += 1;
                        worst = worst.max((a - b).abs());
                    }
                }
            }

            checked += 1;
            if diff != 0 {
                failures.push(format!(
                    "nrows={nrows} ncols={ncols} m={m}: {diff}/{} bit-mismatches vs seq=1 \
                     (worst abs {worst:.3e})", m * nrows));
            } else {
                eprintln!("[q4k-meta] nrows={nrows:<4} ncols={ncols:<5} m={m:<2} \
                           BIT-IDENTICAL to seq=1 ({} values)", m * nrows);
            }
        }
    }

    eprintln!("[q4k-meta] {checked} grid points checked");
    assert!(failures.is_empty(),
        "Q4_K multi-M batched-metadata path is NOT bit-identical to seq=1: {failures:#?} \
         -- this breaks the spec-decode-lossless-at-temp=0 contract");
}

// ------------------------------------------------------------------ A/B bench

/// Enqueue `iters` back-to-back launches then sync ONCE. The queue is in-order
/// (`gpu_runtime.cpp`: `sycl::property::queue::in_order`), so with a deep
/// enough batch the host launch overhead is fully overlapped and total/iters
/// approximates device time per launch. Median of `reps`.
fn bench<F: FnMut()>(gpu: &GpuDevice, mut f: F, warmup: usize, iters: usize, reps: usize) -> f64 {
    // JIT/warm-up discarded: the FIRST invocation after a SYCL rebuild
    // JIT-compiles SPIR-V -> asm.
    for _ in 0..warmup { f(); }
    gpu.sync();
    let mut v = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = std::time::Instant::now();
        for _ in 0..iters { f(); }
        gpu.sync();
        v.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[reps / 2]
}

/// Production-shape per-launch timing of the `_m` kernel at the DSpark K=5
/// verify width (m=6) plus neighbours, WARM (one weight copy re-read
/// back-to-back, L3/SLC-resident) and COLD (round-robin over enough weight
/// copies to exceed the last-level cache, which is what the verify forward
/// sees: every projection reads a different tensor). WP-P11 before/after.
#[test]
#[ignore = "perf; run explicitly"]
fn bench_q4k_m_prod_shapes() {
    let gpu = GpuDevice::init().expect("GPU init");
    let shapes: [(&str, usize, usize); 3] = [
        ("attn_qkv/Q+gate", 8192, 2048),
        ("attn_gate",       4096, 2048),
        ("ssm_out/o_proj",  2048, 4096),
    ];
    let ms: [usize; 4] = [2, 4, 6, 8];
    const COPIES: usize = 16; // >= 75 MB of weights per shape

    for &(name, nrows, ncols) in &shapes {
        let fs: Vec<Fixture> = (0..COPIES)
            .map(|i| upload(&gpu, nrows, ncols, 0x4A53 + i as u64)).collect();
        let wbytes = nrows * (ncols / QK_K) * 144;
        eprintln!("\n=== {name}  {nrows}x{ncols}  ({:.2} MB weight) ===", wbytes as f64 / 1e6);
        eprintln!("{:>3} | {:>9} {:>8} | {:>9} {:>8}", "m", "warm us", "GB/s", "cold us", "GB/s");
        let act = make_act(8, ncols, 0xBEEF);
        let d_in = gpu.alloc::<u16>(8 * ncols).unwrap();
        d_in.copy_from_host(&act).unwrap();
        let d_out = gpu.alloc::<f32>(8 * nrows).unwrap();
        for &m in &ms {
            let launch = |f: &Fixture| unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                    f.d.as_ptr(), f.dm.as_ptr(), f.sc.as_ptr(), f.qs.as_ptr(),
                    d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32, m as i32);
            };
            let t_w = bench(&gpu, || launch(&fs[0]), 3, 64, 7);
            let mut i = 0usize;
            let t_c = bench(&gpu, || { launch(&fs[i % COPIES]); i += 1; }, COPIES, 64, 7);
            let gbs = |t: f64| wbytes as f64 / 1e9 / (t / 1e6);
            eprintln!("{:>3} | {:>9.1} {:>8.1} | {:>9.1} {:>8.1}", m, t_w, gbs(t_w), t_c, gbs(t_c));
        }
    }
}

/// Per-launch A/B of the batched-metadata `_m` kernel against the `_hoist`
/// kernel that `utils.rs::quant_matvec_bf16in_kq_m` still routes m<=3 to, at
/// the real production shapes and production M values (DSpark
/// `--dspark-block-size B` verify width = B+1, so B=3 -> m=4 and B=7 -> m=8;
/// DFlash2 verify width = block_size = 8; MTP m<=4).
#[test]
#[ignore = "perf A/B; run explicitly"]
fn bench_q4k_meta_ab() {
    let gpu = GpuDevice::init().expect("GPU init");

    let shapes: [(&str, usize, usize); 3] = [
        ("dense-FFN gate/up", 17408, 5120),
        ("kernel_optimizer shape", 6144, 5120),
        ("dense-FFN down", 5120, 17408),
    ];
    let ms: [usize; 5] = [2, 3, 4, 6, 8];

    for &(name, nrows, ncols) in &shapes {
        let f = upload(&gpu, nrows, ncols, 0x4A53);
        let bpr = ncols / QK_K;
        let wbytes = nrows * bpr * 144;
        eprintln!("\n=== {name}  {nrows}x{ncols}  ({:.1} MiB weight/pass) ===",
                  wbytes as f64 / (1024.0 * 1024.0));
        eprintln!("{:>4} | {:>10} {:>10} | {:>9} {:>10}",
                  "m", "_m us", "hoist us", "GB/s _m", "hoist/_m");

        let maxm = *ms.iter().max().unwrap();
        let act = make_act(maxm, ncols, 0xBEEF);
        let d_in = gpu.alloc::<u16>(maxm * ncols).unwrap();
        d_in.copy_from_host(&act).unwrap();
        let d_out = gpu.alloc::<f32>(maxm * nrows).unwrap();

        for &m in &ms {
            let t_m = bench(&gpu, || unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                    f.d.as_ptr(), f.dm.as_ptr(), f.sc.as_ptr(), f.qs.as_ptr(),
                    d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32, m as i32);
            }, 3, 10, 5);
            let t_h = bench(&gpu, || unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist(
                    f.d.as_ptr(), f.dm.as_ptr(), f.sc.as_ptr(), f.qs.as_ptr(),
                    d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32, m as i32);
            }, 3, 10, 5);
            eprintln!("{:>4} | {:>10.1} {:>10.1} | {:>9.1} {:>9.3}x",
                      m, t_m, t_h, wbytes as f64 / 1e9 / (t_m / 1e6), t_h / t_m);
        }
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
