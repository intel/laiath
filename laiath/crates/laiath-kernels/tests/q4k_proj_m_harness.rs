// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Correctness + M-scaling harness for a **Q4_K dense projection** GEMV,
//! synthetic-tensor-shaped to match GDN's qkv/gate/out dims (hidden=2048,
//! v_dim=4096) — NOT MoE-routed, so NO distinct-expert traffic; a
//! shared-weight dense GEMV at M tokens should scale ~flat in M.
//!
//! NOTE: on the production UD-Q4_K_M build (unsloth dynamic quant), GDN's
//! actual qkv/gate/out tensors are Q8_0, not Q4_K — Q4_K in that build is
//! used only for MoE gate/up experts. This harness
//! still exercises real GDN-shaped Q4_K GEMV correctness/perf; it's just not
//! representative of THIS model's actual GDN dtype.
//!
//! The verify-path GDN/SDP projections dispatch via
//!   `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m`
//!   (source: `laiath/crates/laiath-kernels/sycl/esimd_dequant_matvec.cpp`,
//!    dispatch_q4_k_bf16in_m → submit_q4_k_soa_bf16in_m).
//!
//! THE BUG (Finding #4): a mem-bound dense GEMV reading the Q4_K weight once
//! should scale ~flat in M (weight read + decode amortized; only the per-M dot
//! products add work). Pre-fix the Q4_K _m kernel re-ran the full dequant ALU
//! per M inside q4k_block_dot_bf16in_accum — the same per-M re-decode the
//! Q5_K-down (617b7503) and Q6_K LM-head (e647258e) siblings already fixed, and
//! the LAST multi-M K-quant kernel still carrying it. Fix: decode each block
//! ONCE into 8 simd<float,32> chunks (q4k_block_decode_bf16in) then fan out M
//! dots FMA-only (q4k_block_accum_decoded). Bit-identical to seq=1 (same
//! arithmetic + per-lane FMA order) → MTP argmax/accept contract preserved.
//!
//! Two real Q4_K projection shapes (Qwen3.6-35B GDN cfg: hidden=2048, v_dim=4096):
//!   gate proj : nrows=4096, ncols=2048  → VL=512, K_SPLIT=2, BLOCKS_PER_ITER=2
//!   out  proj : nrows=2048, ncols=4096  → VL=512, K_SPLIT=4, BLOCKS_PER_ITER=2
//!
//! Run:
//!   . <path-to>/oneapi_env.sh
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q4k_proj_m_harness -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;
use std::time::Instant;

const QK_K: usize = 256;
// Q4_K SOA bytes/block: d(2)+dmin(2)+scales(12)+qs(128) = 144 effective.
const Q4K_BLK_BYTES: usize = 144;
const PEAK_BW_GBS: f64 = 112.0;

fn f32_to_f16(x: f32) -> u16 { half::f16::from_f32(x).to_bits() }
fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *seed
}

/// Build a Q4_K SOA tensor for `[nrows, ncols]` in the exact layout the kernel
/// reads (see `split_q4k_to_soa` in weights.rs): per block d:fp16, dmin:fp16,
/// scales:12B (6-bit packed sc/mn × 8), qs:128B (low 4-bit nibbles, no qh).
fn make_q4k_soa(nrows: usize, ncols: usize, seed_base: u64)
    -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)
{
    let bpr = ncols / QK_K;
    let n_blk = nrows * bpr;
    let mut d  = Vec::with_capacity(n_blk * 2);
    let mut dm = Vec::with_capacity(n_blk * 2);
    let mut sc = Vec::with_capacity(n_blk * 12);
    let mut qs = Vec::with_capacity(n_blk * 128);
    let mut s = seed_base;
    for _ in 0..n_blk {
        let dv  = 0.001_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.002;
        let dmv = 0.0005_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.001;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
        dm.extend_from_slice(&f32_to_f16(dmv).to_le_bytes());
        for _ in 0..12  { sc.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..128 { qs.push((lcg(&mut s) >> 24) as u8); }
    }
    (d, dm, sc, qs)
}

fn bench_sweep<F: FnMut(usize)>(
    gpu: &GpuDevice,
    mut f: F, warmup_sweeps: usize, sweeps: usize, nbuf: usize,
) -> f64 {
    for _ in 0..warmup_sweeps {
        for bi in 0..nbuf { f(bi); }
        gpu.sync();
    }
    let mut per_call_us: Vec<f64> = Vec::with_capacity(sweeps);
    for _ in 0..sweeps {
        let t0 = Instant::now();
        for bi in 0..nbuf { f(bi); }
        gpu.sync();
        per_call_us.push(t0.elapsed().as_secs_f64() * 1e6 / nbuf as f64);
    }
    per_call_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    per_call_us[sweeps / 2]
}

// ---------- multi-M correctness: _m kernel must be bit-identical to seq=1 ----
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_q4k_proj_multi_m() {
    let gpu = GpuDevice::init().unwrap();
    // Cover both dispatch bands: ncols=2048 (K_SPLIT=2) and ncols=4096 (K_SPLIT=4).
    for &(nrows, ncols) in &[(512usize, 2048usize), (512usize, 4096usize)] {
        let (d, dm, sc, qs) = make_q4k_soa(nrows, ncols, 0xB44 ^ (ncols as u64));
        let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();
        let d_dm = gpu.alloc::<u8>(dm.len()).unwrap(); d_dm.copy_from_host(&dm).unwrap();
        let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
        let d_qs = gpu.alloc::<u8>(qs.len()).unwrap(); d_qs.copy_from_host(&qs).unwrap();

        // Every M_MAX template band: 2,4,8 (single-tile) + 9,15 (M_MAX=15).
        for &m in &[1usize, 2, 3, 4, 8, 9, 15] {
            let mut input: Vec<u16> = Vec::with_capacity(m * ncols);
            for mi in 0..m {
                for i in 0..ncols {
                    input.push(f32_to_bf16((((i + mi * 7) as f32) * 0.013).sin()));
                }
            }
            let d_in = gpu.alloc::<u16>(m * ncols).unwrap(); d_in.copy_from_host(&input).unwrap();
            let d_out_m = gpu.alloc::<f32>(m * nrows).unwrap();

            unsafe {
                let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                    d_d.as_ptr(), d_dm.as_ptr(), d_sc.as_ptr(), d_qs.as_ptr(),
                    d_in.as_ptr(), d_out_m.as_mut_ptr(),
                    nrows as i32, ncols as i32, m as i32,
                );
                assert_eq!(rc, 0, "m={m} multi-M kernel rc");
            }
            let mut out_m = vec![0f32; m * nrows];
            d_out_m.copy_to_host(&mut out_m).unwrap();

            // Reference: seq=1 kernel (the m=1 fallback path) per row.
            for mi in 0..m {
                let row_in = &input[mi * ncols..(mi + 1) * ncols];
                let d_in1 = gpu.alloc::<u16>(ncols).unwrap(); d_in1.copy_from_host(row_in).unwrap();
                let d_out1 = gpu.alloc::<f32>(nrows).unwrap();
                unsafe {
                    let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in(
                        d_d.as_ptr(), d_dm.as_ptr(), d_sc.as_ptr(), d_qs.as_ptr(),
                        d_in1.as_ptr(), d_out1.as_mut_ptr(), nrows as i32, ncols as i32,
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
                assert_eq!(mism, 0,
                    "ncols={ncols} m={m} row {mi}: {mism} bit-mismatches vs seq=1 \
                     (worst abs {worst:.3e}) — _m kernel is NOT bit-identical to seq=1; \
                     breaks MTP argmax/accept contract");
            }
            println!("  [multi_m ncols={ncols}] m={m}: bit-identical to seq=1 \
                      ({m} rows x {nrows} out)");
        }
    }
}

// ---------- M-scaling perf: m=3 (draft/1-sess verify) vs m=9 (3-sess verify) --
// Dense (non-MoE) Q4_K projection: shared weight, NO distinct-expert effect, so
// >3x scaling here IS a real kernel inefficiency (the per-M re-decode). Target
// after the decode-once hoist: m=9/m=3 <= ~2.6x (mem-bound), pre-fix ~3.4x.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_q4k_proj_multi_m_scaling() {
    let gpu = GpuDevice::init().unwrap();
    // gate proj nrows=4096 ncols=2048 (K_SPLIT=2); out proj nrows=2048 ncols=4096 (K_SPLIT=4)
    for &(name, nrows, ncols) in &[
        ("Q4_K GDN gate proj", 4096usize, 2048usize),
        ("Q4_K GDN out  proj", 2048usize, 4096usize),
    ] {
        // Cache-bust with NBUF independent weights so the weight stream is from
        // DRAM each launch (the thing that should be M-amortized, not re-decoded).
        const NBUF: usize = 8;
        let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 4]> = Vec::with_capacity(NBUF);
        for i in 0..NBUF {
            let (d, dm, sc, qs) = make_q4k_soa(nrows, ncols, 0xC400 + i as u64 + (ncols as u64) * 17);
            let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();
            let d_dm = gpu.alloc::<u8>(dm.len()).unwrap(); d_dm.copy_from_host(&dm).unwrap();
            let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
            let d_qs = gpu.alloc::<u8>(qs.len()).unwrap(); d_qs.copy_from_host(&qs).unwrap();
            bufs.push([d_d, d_dm, d_sc, d_qs]);
        }

        let bpr = ncols / QK_K;
        let weight_bytes = nrows * bpr * Q4K_BLK_BYTES;

        let mut t3 = 0f64;
        for &m in &[3usize, 9] {
            let mut input: Vec<u16> = Vec::with_capacity(m * ncols);
            for mi in 0..m {
                for i in 0..ncols {
                    input.push(f32_to_bf16((((i + mi) as f32) * 0.001).sin()));
                }
            }
            let d_in = gpu.alloc::<u16>(m * ncols).unwrap(); d_in.copy_from_host(&input).unwrap();
            let d_out = gpu.alloc::<f32>(m * nrows).unwrap();

            let avg_us = bench_sweep(&gpu, |bi| {
                unsafe {
                    let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                        bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(),
                        bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                        d_in.as_ptr(), d_out.as_mut_ptr(),
                        nrows as i32, ncols as i32, m as i32,
                    );
                    assert_eq!(rc, 0);
                }
            }, /*warmup*/4, /*sweeps*/20, NBUF);

            let data = weight_bytes + m * ncols * 2 + m * nrows * 4;
            let bw = (data as f64 / 1e9) / (avg_us / 1e6);
            println!();
            println!("=== {name} m={m} ({nrows} x {ncols}) ===");
            println!("  weight/launch: {:.3} MB", weight_bytes as f64 / 1e6);
            if avg_us >= 1000.0 { println!("  avg time:      {:.3} ms", avg_us / 1000.0); }
            else { println!("  avg time:      {:.2} us", avg_us); }
            println!("  BW:            {:.1} GB/s ({:.1}% of {})",
                     bw, bw / PEAK_BW_GBS * 100.0, PEAK_BW_GBS as u32);
            if m == 3 { t3 = avg_us; }
            if m == 9 {
                let ratio = avg_us / t3;
                println!("  [scaling] m=9 / m=3 = {:.2}x  (dense shared-weight target <= ~2.6x; \
                          pre-fix per-M re-decode was ~3.4x)", ratio);
            }
        }
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
