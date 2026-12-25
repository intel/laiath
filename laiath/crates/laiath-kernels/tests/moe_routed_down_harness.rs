// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! T5 correctness + perf harness for the routed-MoE down-projection
//! batched-perbatch kernels:
//!
//!   1. laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch
//!      Source: esimd_moe_batched.cpp:1819
//!
//!   2. laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch
//!      Source: esimd_moe_batched.cpp:2448
//!
//! Production shape for Qwen3.6 Q4_K_M (down projection of 8 selected experts):
//!   n_batch = 8          (top_k experts)
//!   nrows   = 2048       (hidden_size)
//!   ncols   = 512        (moe_intermediate_size)
//!
//! Per-launch weight = 8 experts × 2048 rows × (512/256) blocks × BLOCK_BYTES
//!   Q4_K: 8 × 2048 × 2 × 144 = 4.72 MB
//!   Q6_K: 8 × 2048 × 2 × 210 = 6.88 MB
//!
//! Call rate: 2/layer × 40 layers = 80/step for AR decode (shared across
//! Q4_K and Q6_K mix). m=3 verify goes through the _m variants.
//!
//! Run:
//!   . <path-to>/oneapi_env.sh
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test moe_routed_down_harness -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;
use std::time::Instant;

const HIDDEN: usize = 2048;
const INTER:  usize = 512;
const TOP_K:  usize = 8;
const N_EXP:  usize = 16;    // small expert pool for the harness
const QK_K:   usize = 256;
const Q4K_BLK: usize = 144;
const Q6K_BLK: usize = 210;

const PEAK_BW_GBS: f64 = 112.0;

fn f16_to_f32(bits: u16) -> f32 { half::f16::from_bits(bits).to_f32() }
fn f32_to_f16(x: f32) -> u16 { half::f16::from_f32(x).to_bits() }

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *seed
}

fn decode_q4k_scales(scales: &[u8]) -> ([f32; 8], [f32; 8]) {
    let mut sc = [0f32; 8];
    let mut mn = [0f32; 8];
    for j in 0..4 {
        sc[j] = (scales[j] & 63) as f32;
        mn[j] = (scales[j + 4] & 63) as f32;
    }
    for j in 4..8 {
        let j4 = j - 4;
        sc[j] = (((scales[j + 4] & 0x0F) | ((scales[j4] >> 6) << 4)) & 0xFF) as f32;
        mn[j] = (((scales[j + 4] >> 4)   | ((scales[j  ] >> 6) << 4)) & 0xFF) as f32;
    }
    (sc, mn)
}

// ---------- fixture builders ----------
fn make_q4k_packed(n_experts: usize, nrows: usize, ncols: usize, seed_base: u64) -> Vec<u8> {
    let bpr = ncols / QK_K;
    let n_blk = n_experts * nrows * bpr;
    let mut out = Vec::with_capacity(n_blk * Q4K_BLK);
    let mut s = seed_base;
    for _ in 0..n_blk {
        let dbits: u16 = 0x3000 + ((lcg(&mut s) as u16) & 0x01FF);
        let dmbits: u16 = 0x2E00 + ((lcg(&mut s) as u16) & 0x01FF);
        out.extend_from_slice(&dbits.to_le_bytes());
        out.extend_from_slice(&dmbits.to_le_bytes());
        for _ in 0..12 { out.push((lcg(&mut s) >> 33) as u8); }
        for _ in 0..128 { out.push((lcg(&mut s) >> 33) as u8); }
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

fn make_q6k_soa(n_experts: usize, nrows: usize, ncols: usize, seed_base: u64)
    -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)
{
    let bpr = ncols / QK_K;
    let n_blk = n_experts * nrows * bpr;
    let mut ql = Vec::with_capacity(n_blk * 128);
    let mut qh = Vec::with_capacity(n_blk * 64);
    let mut sc = Vec::with_capacity(n_blk * 16);
    let mut d  = Vec::with_capacity(n_blk * 2);
    let mut s = seed_base;
    for _ in 0..n_blk {
        for _ in 0..128 { ql.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..64  { qh.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..16  { sc.push((lcg(&mut s) >> 24) as u8); }
        let dv = 0.001_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.002;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
    }
    (ql, qh, sc, d)
}

// ---------- CPU references ----------
fn cpu_q4k_batched_perbatch(
    packed: &[u8],
    expert_indices: &[i32],
    input_base: &[f32],
    nrows: usize, ncols: usize, n_batch: usize,
) -> Vec<f32> {
    let bpr = ncols / QK_K;
    let total_rows = n_batch * nrows;
    let mut out = vec![0f32; total_rows];
    for global_row in 0..total_rows {
        let batch = global_row / nrows;
        let local_row = global_row % nrows;
        let eidx = expert_indices[batch] as usize;
        let row_blk_base = (eidx * nrows + local_row) * bpr;
        let input = &input_base[batch * ncols..(batch + 1) * ncols];
        let mut sum = 0f32;
        for b in 0..bpr {
            let blk = row_blk_base + b;
            let src = &packed[blk * Q4K_BLK..(blk + 1) * Q4K_BLK];
            let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([src[2], src[3]]));
            let (sc, mn) = decode_q4k_scales(&src[4..16]);
            let qs = &src[16..144];
            let col = b * QK_K;
            for chunk in 0..4usize {
                let is_lo = 2 * chunk;
                let is_hi = 2 * chunk + 1;
                let d_sc_lo = d * sc[is_lo]; let d_mn_lo = dmin * mn[is_lo];
                let d_sc_hi = d * sc[is_hi]; let d_mn_hi = dmin * mn[is_hi];
                for l in 0..32 {
                    let byte = qs[chunk * 32 + l];
                    let lo = (byte & 0x0F) as f32;
                    let hi = (byte >> 4)  as f32;
                    sum += (lo * d_sc_lo - d_mn_lo) * input[col + is_lo * 32 + l];
                    sum += (hi * d_sc_hi - d_mn_hi) * input[col + is_hi * 32 + l];
                }
            }
        }
        out[global_row] = sum;
    }
    out
}

fn cpu_q6k_dequant_block(ql: &[u8], qh: &[u8], sc: &[u8], d: f32) -> [f32; 256] {
    let mut out = [0f32; 256];
    for chunk in 0..2usize {
        let ql_base = &ql[chunk * 64..chunk * 64 + 64];
        let qh_slice = &qh[chunk * 32..chunk * 32 + 32];
        let sc_base  = chunk * 8;
        for l in 0..32 {
            let qll = ql_base[l]      as u32;
            let qlh = ql_base[32 + l] as u32;
            let qhc = qh_slice[l]     as u32;
            let iq1 = ((qll & 0x0F) | ((qhc & 0x03) << 4)) as i32 - 32;
            let iq2 = ((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) as i32 - 32;
            let iq3 = (((qll >> 4) & 0x0F) | (((qhc >> 4) & 0x03) << 4)) as i32 - 32;
            let iq4 = (((qlh >> 4) & 0x0F) | (((qhc >> 6) & 0x03) << 4)) as i32 - 32;
            let s_fq1 = if l < 16 { d * (sc[sc_base + 0] as i8) as f32 } else { d * (sc[sc_base + 1] as i8) as f32 };
            let s_fq2 = if l < 16 { d * (sc[sc_base + 2] as i8) as f32 } else { d * (sc[sc_base + 3] as i8) as f32 };
            let s_fq3 = if l < 16 { d * (sc[sc_base + 4] as i8) as f32 } else { d * (sc[sc_base + 5] as i8) as f32 };
            let s_fq4 = if l < 16 { d * (sc[sc_base + 6] as i8) as f32 } else { d * (sc[sc_base + 7] as i8) as f32 };
            let base = chunk * 128;
            out[base +  0 + l] = (iq1 as f32) * s_fq1;
            out[base + 32 + l] = (iq2 as f32) * s_fq2;
            out[base + 64 + l] = (iq3 as f32) * s_fq3;
            out[base + 96 + l] = (iq4 as f32) * s_fq4;
        }
    }
    out
}

fn cpu_q6k_batched_perbatch(
    ql: &[u8], qh: &[u8], sc: &[u8], d: &[u8],
    expert_indices: &[i32],
    input_base: &[f32],
    nrows: usize, ncols: usize, n_batch: usize,
) -> Vec<f32> {
    let bpr = ncols / QK_K;
    let total_rows = n_batch * nrows;
    let mut out = vec![0f32; total_rows];
    for global_row in 0..total_rows {
        let batch = global_row / nrows;
        let local_row = global_row % nrows;
        let eidx = expert_indices[batch] as usize;
        let row_blk_base = (eidx * nrows + local_row) * bpr;
        let input = &input_base[batch * ncols..(batch + 1) * ncols];
        let mut sum = 0f32;
        for b in 0..bpr {
            let blk = row_blk_base + b;
            let col = b * QK_K;
            let dv = f16_to_f32(u16::from_le_bytes([d[blk*2], d[blk*2+1]]));
            let w = cpu_q6k_dequant_block(&ql[blk*128..blk*128+128],
                                          &qh[blk*64..blk*64+64],
                                          &sc[blk*16..blk*16+16], dv);
            for l in 0..QK_K { sum += w[l] * input[col + l]; }
        }
        out[global_row] = sum;
    }
    out
}

// ---------- bench + reporting ----------
fn bench_sweep<F: FnMut(usize)>(
    gpu: &GpuDevice,
    mut f: F, warmup_sweeps: usize, sweeps: usize, nbuf: usize,
) -> f64 {
    for _ in 0..warmup_sweeps { for bi in 0..nbuf { f(bi); } gpu.sync(); }
    let mut v: Vec<f64> = Vec::with_capacity(sweeps);
    for _ in 0..sweeps {
        let t0 = Instant::now();
        for bi in 0..nbuf { f(bi); }
        gpu.sync();
        v.push(t0.elapsed().as_secs_f64() * 1e6 / nbuf as f64);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[sweeps / 2]
}

fn report(name: &str, avg_us: f64, weight_bytes: usize, act_in: usize, act_out: usize) {
    let data = weight_bytes + act_in + act_out;
    let bw = (data as f64 / 1e9) / (avg_us / 1e6);
    let pct = bw / PEAK_BW_GBS * 100.0;
    let bw_limit = (data as f64 / (PEAK_BW_GBS * 1e9)) * 1e6;
    println!();
    println!("=== {name} ===");
    println!("  weight/launch: {:.2} MB", weight_bytes as f64 / 1e6);
    println!("  avg time:      {:.2} us", avg_us);
    println!("  BW:            {:.1} GB/s ({:.1}% of {})", bw, pct, PEAK_BW_GBS as u32);
    println!("  BW-limit:      {:.2} us   ratio {:.2}x", bw_limit, avg_us / bw_limit);
}

fn accuracy_check(name: &str, gpu: &[f32], cpu: &[f32]) {
    let nan = gpu.iter().filter(|v| v.is_nan()).count();
    assert_eq!(nan, 0, "[{name}] {nan} NaNs");
    let mut max_rel = 0f32;
    let mut max_idx = 0usize;
    let mut sum_sq = 0f64; let mut ref_sq = 0f64;
    for i in 0..cpu.len() {
        let diff = (gpu[i] - cpu[i]).abs();
        let rel = diff / cpu[i].abs().max(1e-6);
        if rel > max_rel { max_rel = rel; max_idx = i; }
        sum_sq += (diff as f64).powi(2);
        ref_sq += (cpu[i] as f64).powi(2);
    }
    let rel_rms = (sum_sq / (ref_sq + 1e-30)).sqrt();
    println!("  [{name}] max_rel={:.2e} rel_rms={:.3e}  idx={} gpu={:.4} cpu={:.4}",
        max_rel, rel_rms, max_idx, gpu[max_idx], cpu[max_idx]);
    assert!(rel_rms < 1e-2, "[{name}] rel_rms {rel_rms} > 1e-2");
    assert!(max_rel < 5e-2, "[{name}] max_rel {max_rel} > 5e-2");
}

// ==================================================================
// T5.a Q4_K down
// ==================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_moe_down_q4k() {
    let gpu = GpuDevice::init().unwrap();
    let n_exp  = 4usize;
    let nrows  = 64usize;   // small subset of hidden
    let ncols  = 256usize;  // 1 block
    let n_batch = 3usize;
    let packed = make_q4k_packed(n_exp, nrows, ncols, 0xC1);
    let (d_h, dmin_h, sc_h, qs_h) = split_q4k_to_soa(&packed);
    let input: Vec<f32> = (0..n_batch * ncols).map(|i| ((i as f32) * 0.01).sin() * 0.5).collect();
    let expert_indices: Vec<i32> = (0..n_batch as i32).collect();

    let d_d    = gpu.alloc::<u8>(d_h.len()).unwrap();    d_d   .copy_from_host(&d_h).unwrap();
    let d_dmin = gpu.alloc::<u8>(dmin_h.len()).unwrap(); d_dmin.copy_from_host(&dmin_h).unwrap();
    let d_sc   = gpu.alloc::<u8>(sc_h.len()).unwrap();   d_sc  .copy_from_host(&sc_h).unwrap();
    let d_qs   = gpu.alloc::<u8>(qs_h.len()).unwrap();   d_qs  .copy_from_host(&qs_h).unwrap();
    let d_idx  = gpu.alloc::<i32>(n_batch).unwrap();     d_idx .copy_from_host(&expert_indices).unwrap();
    let d_in   = gpu.alloc::<f32>(input.len()).unwrap(); d_in  .copy_from_host(&input).unwrap();
    let d_out  = gpu.alloc::<f32>(n_batch * nrows).unwrap();

    unsafe {
        let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch(
            d_d.as_ptr(), d_dmin.as_ptr(), d_sc.as_ptr(), d_qs.as_ptr(),
            d_idx.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
            nrows as i32, ncols as i32, n_batch as i32);
        assert_eq!(rc, 0);
    }
    let mut gpu_out = vec![0f32; n_batch * nrows];
    d_out.copy_to_host(&mut gpu_out).unwrap();
    let cpu_out = cpu_q4k_batched_perbatch(&packed, &expert_indices, &input, nrows, ncols, n_batch);
    accuracy_check("moe_down_q4k", &gpu_out, &cpu_out);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_moe_down_q4k_production_shape() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = HIDDEN;        // 2048
    let ncols = INTER;         // 512
    let n_batch = TOP_K;       // 8

    // Per-launch weight ≈ 4.72 MB. Need NBUF × 4.72 MB >= 256 MB → NBUF >= 55.
    const NBUF: usize = 64;
    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 4]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let packed = make_q4k_packed(N_EXP, nrows, ncols, 0xC100 + i as u64);
        let (d_h, dmin_h, sc_h, qs_h) = split_q4k_to_soa(&packed);
        let d_d    = gpu.alloc::<u8>(d_h.len()).unwrap();    d_d   .copy_from_host(&d_h).unwrap();
        let d_dmin = gpu.alloc::<u8>(dmin_h.len()).unwrap(); d_dmin.copy_from_host(&dmin_h).unwrap();
        let d_sc   = gpu.alloc::<u8>(sc_h.len()).unwrap();   d_sc  .copy_from_host(&sc_h).unwrap();
        let d_qs   = gpu.alloc::<u8>(qs_h.len()).unwrap();   d_qs  .copy_from_host(&qs_h).unwrap();
        bufs.push([d_d, d_dmin, d_sc, d_qs]);
    }

    let input: Vec<f32> = (0..n_batch * ncols).map(|i| ((i as f32) * 0.001).sin() * 0.5).collect();
    let d_in = gpu.alloc::<f32>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_idx = gpu.alloc::<i32>(n_batch).unwrap();
    let d_out = gpu.alloc::<f32>(n_batch * nrows).unwrap();

    let avg_us = bench_sweep(&gpu, |bi| {
        let indices: Vec<i32> = (0..n_batch).map(|k| ((bi + k) % N_EXP) as i32).collect();
        d_idx.copy_from_host(&indices).unwrap();
        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch(
                bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(),
                bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                d_idx.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
                nrows as i32, ncols as i32, n_batch as i32);
            assert_eq!(rc, 0);
        }
    }, 2, 20, NBUF);

    let bpr = ncols / QK_K;
    let weight_bytes = TOP_K * nrows * bpr * Q4K_BLK;
    let act_in  = n_batch * ncols * 4;
    let act_out = n_batch * nrows * 4;
    report("T5.a MoE routed down (q4_k) m=1", avg_us, weight_bytes, act_in, act_out);
}

// ==================================================================
// T5.b Q6_K down
// ==================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_moe_down_q6k() {
    let gpu = GpuDevice::init().unwrap();
    let n_exp = 4usize;
    let nrows = 32usize;
    let ncols = 256usize;
    let n_batch = 3usize;
    let (ql, qh, sc, d) = make_q6k_soa(n_exp, nrows, ncols, 0xD1);
    let input: Vec<f32> = (0..n_batch * ncols).map(|i| ((i as f32) * 0.01).sin() * 0.5).collect();
    let expert_indices: Vec<i32> = (0..n_batch as i32).collect();

    let d_ql = gpu.alloc::<u8>(ql.len()).unwrap(); d_ql.copy_from_host(&ql).unwrap();
    let d_qh = gpu.alloc::<u8>(qh.len()).unwrap(); d_qh.copy_from_host(&qh).unwrap();
    let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
    let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();
    let d_idx = gpu.alloc::<i32>(n_batch).unwrap(); d_idx.copy_from_host(&expert_indices).unwrap();
    let d_in = gpu.alloc::<f32>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_out = gpu.alloc::<f32>(n_batch * nrows).unwrap();

    unsafe {
        let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch(
            d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr(),
            d_idx.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
            nrows as i32, ncols as i32, n_batch as i32);
        assert_eq!(rc, 0);
    }
    let mut gpu_out = vec![0f32; n_batch * nrows];
    d_out.copy_to_host(&mut gpu_out).unwrap();
    let cpu_out = cpu_q6k_batched_perbatch(&ql, &qh, &sc, &d, &expert_indices, &input, nrows, ncols, n_batch);
    accuracy_check("moe_down_q6k", &gpu_out, &cpu_out);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_moe_down_q6k_production_shape() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = HIDDEN; let ncols = INTER; let n_batch = TOP_K;

    // Per-launch weight ≈ 6.88 MB. NBUF × 6.88 MB >= 256 MB → NBUF >= 38.
    const NBUF: usize = 48;
    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 4]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let (ql, qh, sc, d) = make_q6k_soa(N_EXP, nrows, ncols, 0xD100 + i as u64);
        let d_ql = gpu.alloc::<u8>(ql.len()).unwrap(); d_ql.copy_from_host(&ql).unwrap();
        let d_qh = gpu.alloc::<u8>(qh.len()).unwrap(); d_qh.copy_from_host(&qh).unwrap();
        let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
        let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();
        bufs.push([d_ql, d_qh, d_sc, d_d]);
    }

    let input: Vec<f32> = (0..n_batch * ncols).map(|i| ((i as f32) * 0.001).sin() * 0.5).collect();
    let d_in = gpu.alloc::<f32>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_idx = gpu.alloc::<i32>(n_batch).unwrap();
    let d_out = gpu.alloc::<f32>(n_batch * nrows).unwrap();

    let avg_us = bench_sweep(&gpu, |bi| {
        let indices: Vec<i32> = (0..n_batch).map(|k| ((bi + k) % N_EXP) as i32).collect();
        d_idx.copy_from_host(&indices).unwrap();
        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch(
                bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(),
                bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                d_idx.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
                nrows as i32, ncols as i32, n_batch as i32);
            assert_eq!(rc, 0);
        }
    }, 2, 20, NBUF);

    let bpr = ncols / QK_K;
    let weight_bytes = TOP_K * nrows * bpr * Q6K_BLK;
    let act_in  = n_batch * ncols * 4;
    let act_out = n_batch * nrows * 4;
    report("T5.b MoE routed down (q6_k) m=1", avg_us, weight_bytes, act_in, act_out);
}

// ==================================================================
// T5 multi-M (MTP verify): q4_k and q6_k _m variants
// ==================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_moe_down_q4k_m3_production_shape() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = HIDDEN; let ncols = INTER; let n_batch = TOP_K;
    let m = 3usize;

    const NBUF: usize = 64;
    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 4]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let packed = make_q4k_packed(N_EXP, nrows, ncols, 0xC100 + i as u64);
        let (d_h, dmin_h, sc_h, qs_h) = split_q4k_to_soa(&packed);
        let d_d    = gpu.alloc::<u8>(d_h.len()).unwrap();    d_d   .copy_from_host(&d_h).unwrap();
        let d_dmin = gpu.alloc::<u8>(dmin_h.len()).unwrap(); d_dmin.copy_from_host(&dmin_h).unwrap();
        let d_sc   = gpu.alloc::<u8>(sc_h.len()).unwrap();   d_sc  .copy_from_host(&sc_h).unwrap();
        let d_qs   = gpu.alloc::<u8>(qs_h.len()).unwrap();   d_qs  .copy_from_host(&qs_h).unwrap();
        bufs.push([d_d, d_dmin, d_sc, d_qs]);
    }

    let input: Vec<f32> = (0..m * n_batch * ncols).map(|i| ((i as f32) * 0.001).sin() * 0.5).collect();
    let d_in = gpu.alloc::<f32>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_idx = gpu.alloc::<i32>(m * n_batch).unwrap();
    let d_out = gpu.alloc::<f32>(m * n_batch * nrows).unwrap();

    let avg_us = bench_sweep(&gpu, |bi| {
        let indices: Vec<i32> = (0..m * n_batch).map(|k| ((bi + k) % N_EXP) as i32).collect();
        d_idx.copy_from_host(&indices).unwrap();
        unsafe {
            let rc = laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_m(
                bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(),
                bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                d_idx.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
                nrows as i32, ncols as i32, n_batch as i32, m as i32);
            assert_eq!(rc, 0);
        }
    }, 2, 20, NBUF);

    let bpr = ncols / QK_K;
    let weight_bytes = TOP_K * nrows * bpr * Q4K_BLK;
    let act_in  = m * n_batch * ncols * 4;
    let act_out = m * n_batch * nrows * 4;
    report("T5.a.m3 MoE routed down (q4_k) m=3 verify", avg_us, weight_bytes, act_in, act_out);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_moe_down_q6k_m3_production_shape() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = HIDDEN; let ncols = INTER; let n_batch = TOP_K;
    let m = 3usize;

    const NBUF: usize = 48;
    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 4]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let (ql, qh, sc, d) = make_q6k_soa(N_EXP, nrows, ncols, 0xD100 + i as u64);
        let d_ql = gpu.alloc::<u8>(ql.len()).unwrap(); d_ql.copy_from_host(&ql).unwrap();
        let d_qh = gpu.alloc::<u8>(qh.len()).unwrap(); d_qh.copy_from_host(&qh).unwrap();
        let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
        let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();
        bufs.push([d_ql, d_qh, d_sc, d_d]);
    }

    let input: Vec<f32> = (0..m * n_batch * ncols).map(|i| ((i as f32) * 0.001).sin() * 0.5).collect();
    let d_in = gpu.alloc::<f32>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_idx = gpu.alloc::<i32>(m * n_batch).unwrap();
    let d_out = gpu.alloc::<f32>(m * n_batch * nrows).unwrap();

    let avg_us = bench_sweep(&gpu, |bi| {
        let indices: Vec<i32> = (0..m * n_batch).map(|k| ((bi + k) % N_EXP) as i32).collect();
        d_idx.copy_from_host(&indices).unwrap();
        unsafe {
            let rc = laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_m(
                bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(),
                bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                d_idx.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
                nrows as i32, ncols as i32, n_batch as i32, m as i32);
            assert_eq!(rc, 0);
        }
    }, 2, 20, NBUF);

    let bpr = ncols / QK_K;
    let weight_bytes = TOP_K * nrows * bpr * Q6K_BLK;
    let act_in  = m * n_batch * ncols * 4;
    let act_out = m * n_batch * nrows * 4;
    report("T5.b.m3 MoE routed down (q6_k) m=3 verify", avg_us, weight_bytes, act_in, act_out);
}

// ==================================================================
// Q5_K perbatch-M sweep (RPT × variant) at the verify m=9 down shape.
// Localizes WHY Q6_K perbatch_m beats Q5_K perbatch_m_rpt and finds the
// best (variant, RPT) for Q5_K down. Variant: 0=baseline _rpt,
// 1=v2-narrow (constexpr legacy, no branch), 2=v2-wide (Q6_K-style 128 chunk).
// ==================================================================
const Q5K_BLK: usize = 176; // 2(d)+2(dmin)+12(sc)+32(qh)+128(qs)

// SOA buffers in the kernel's expected split layout:
//   d[fp16 per blk], dmin[fp16 per blk], sc[12 per blk], qh[32 per blk], qs[128 per blk]
fn make_q5k_soa(n_experts: usize, nrows: usize, ncols: usize, seed_base: u64)
    -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)
{
    let bpr = ncols / QK_K;
    let n_blk = n_experts * nrows * bpr;
    let mut d    = Vec::with_capacity(n_blk * 2);
    let mut dmin = Vec::with_capacity(n_blk * 2);
    let mut sc   = Vec::with_capacity(n_blk * 12);
    let mut qh   = Vec::with_capacity(n_blk * 32);
    let mut qs   = Vec::with_capacity(n_blk * 128);
    let mut s = seed_base;
    for _ in 0..n_blk {
        let dbits: u16 = 0x3000 + ((lcg(&mut s) as u16) & 0x01FF);
        let dmbits: u16 = 0x2E00 + ((lcg(&mut s) as u16) & 0x01FF);
        d.extend_from_slice(&dbits.to_le_bytes());
        dmin.extend_from_slice(&dmbits.to_le_bytes());
        for _ in 0..12  { sc.push((lcg(&mut s) >> 33) as u8); }
        for _ in 0..32  { qh.push((lcg(&mut s) >> 33) as u8); }
        for _ in 0..128 { qs.push((lcg(&mut s) >> 33) as u8); }
    }
    (d, dmin, sc, qh, qs)
}

#[allow(clippy::too_many_arguments)]
fn cpu_q5k_batched_perbatch_m(
    d: &[u8], dmin: &[u8], sc_all: &[u8], qh: &[u8], qs: &[u8],
    expert_indices: &[i32], input_base: &[f32],
    nrows: usize, ncols: usize, n_batch: usize, m: usize,
) -> Vec<f32> {
    let bpr = ncols / QK_K;
    let rows_per_tok = n_batch * nrows;
    let total_rows = m * rows_per_tok;
    let mut out = vec![0f32; total_rows];
    for global_row in 0..total_rows {
        let tok = global_row / rows_per_tok;
        let within = global_row % rows_per_tok;
        let batch = within / nrows;
        let local_row = within % nrows;
        let eidx = expert_indices[tok * n_batch + batch] as usize;
        let row_blk_base = (eidx * nrows + local_row) * bpr;
        let input = &input_base[(tok * n_batch + batch) * ncols..(tok * n_batch + batch + 1) * ncols];
        let mut sum = 0f32;
        for b in 0..bpr {
            let blk = row_blk_base + b;
            let dv = f16_to_f32(u16::from_le_bytes([d[blk*2], d[blk*2+1]]));
            let dmv = f16_to_f32(u16::from_le_bytes([dmin[blk*2], dmin[blk*2+1]]));
            let (scv, mnv) = decode_q4k_scales(&sc_all[blk*12..blk*12+12]);
            let qh_b = &qh[blk*32..blk*32+32];
            let qs_b = &qs[blk*128..blk*128+128];
            let col = b * QK_K;
            for chunk in 0..4usize {
                let is_lo = 2 * chunk;
                let is_hi = 2 * chunk + 1;
                let dsc_lo = dv * scv[is_lo]; let dmn_lo = dmv * mnv[is_lo];
                let dsc_hi = dv * scv[is_hi]; let dmn_hi = dmv * mnv[is_hi];
                for l in 0..32 {
                    let byte = qs_b[chunk * 32 + l];
                    let lo = (byte & 0x0F) as f32;
                    let hi = (byte >> 4)  as f32;
                    let qhb = qh_b[l];
                    let blo = ((qhb >> (chunk * 2))     & 1) as f32;
                    let bhi = ((qhb >> (chunk * 2 + 1)) & 1) as f32;
                    sum += ((lo + blo * 16.0) * dsc_lo - dmn_lo) * input[col + is_lo * 32 + l];
                    sum += ((hi + bhi * 16.0) * dsc_hi - dmn_hi) * input[col + is_hi * 32 + l];
                }
            }
        }
        out[global_row] = sum;
    }
    out
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_moe_down_q5k_m9_variant_rpt_sweep() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = HIDDEN; let ncols = INTER; let n_batch = TOP_K;
    let m = 9usize; // verify m>8 path

    const NBUF: usize = 48;
    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 5]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let (d, dmin, sc, qh, qs) = make_q5k_soa(N_EXP, nrows, ncols, 0xE500 + i as u64);
        let dd = gpu.alloc::<u8>(d.len()).unwrap(); dd.copy_from_host(&d).unwrap();
        let dm = gpu.alloc::<u8>(dmin.len()).unwrap(); dm.copy_from_host(&dmin).unwrap();
        let ds = gpu.alloc::<u8>(sc.len()).unwrap(); ds.copy_from_host(&sc).unwrap();
        let dh = gpu.alloc::<u8>(qh.len()).unwrap(); dh.copy_from_host(&qh).unwrap();
        let dq = gpu.alloc::<u8>(qs.len()).unwrap(); dq.copy_from_host(&qs).unwrap();
        bufs.push([dd, dm, ds, dh, dq]);
    }

    let input: Vec<f32> = (0..m * n_batch * ncols).map(|i| ((i as f32) * 0.001).sin() * 0.5).collect();
    let d_in = gpu.alloc::<f32>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_idx = gpu.alloc::<i32>(m * n_batch).unwrap();
    let d_out = gpu.alloc::<f32>(m * n_batch * nrows).unwrap();

    // Correctness vs CPU ref for each variant at RPT=4 (config 0,4,8), using buf 0.
    {
        let (d, dmin, sc, qh, qs) = make_q5k_soa(N_EXP, nrows, ncols, 0xE500);
        let indices: Vec<i32> = (0..m * n_batch).map(|k| (k % N_EXP) as i32).collect();
        d_idx.copy_from_host(&indices).unwrap();
        let cpu = cpu_q5k_batched_perbatch_m(&d, &dmin, &sc, &qh, &qs, &indices, &input, nrows, ncols, n_batch, m);
        for &(cfg, label) in &[(0i32, "baseline"), (4, "v2-narrow"), (8, "v2-wide")] {
            unsafe {
                let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_m_sweep(
                    cfg, bufs[0][0].as_ptr(), bufs[0][1].as_ptr(), bufs[0][2].as_ptr(),
                    bufs[0][3].as_ptr(), bufs[0][4].as_ptr(),
                    d_idx.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
                    nrows as i32, ncols as i32, n_batch as i32, m as i32);
                assert_eq!(rc, 0, "cfg {cfg} launch");
            }
            gpu.sync();
            let mut g = vec![0f32; m * n_batch * nrows];
            d_out.copy_to_host(&mut g).unwrap();
            accuracy_check(label, &g, &cpu);
        }
    }

    let bpr = ncols / QK_K;
    let weight_bytes = TOP_K * nrows * bpr * Q5K_BLK;
    let act_in  = m * n_batch * ncols * 4;
    let act_out = m * n_batch * nrows * 4;

    for cfg in 0..12i32 {
        let (variant, rpt) = laiath_kernels::dequant::q5k_down_m_sweep_query(cfg).unwrap();
        let vname = ["baseline", "v2-narrow", "v2-wide"][variant as usize];
        let avg_us = bench_sweep(&gpu, |bi| {
            let indices: Vec<i32> = (0..m * n_batch).map(|k| ((bi + k) % N_EXP) as i32).collect();
            d_idx.copy_from_host(&indices).unwrap();
            unsafe {
                let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_m_sweep(
                    cfg, bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(), bufs[bi][2].as_ptr(),
                    bufs[bi][3].as_ptr(), bufs[bi][4].as_ptr(),
                    d_idx.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
                    nrows as i32, ncols as i32, n_batch as i32, m as i32);
                assert_eq!(rc, 0);
            }
        }, 2, 30, NBUF);
        report(&format!("Q5K down m=9 {vname} RPT={rpt} (cfg {cfg})"), avg_us, weight_bytes, act_in, act_out);
    }
}

// ==================================================================
// DIAGNOSTIC: Q5_K down m-scaling + DISTINCT-expert roofline.
// The existing sweep uses N_EXP=16 (heavy expert reuse → L2-resident
// weights, fixed 1-token weight_bytes in the report → artificially low
// roofline%). Production has m tokens each routing to 8 DISTINCT experts
// out of 256, so the real DRAM traffic is ~m*n_batch*nrows*bpr*BLK
// (every output row reads its own expert-row weight, mostly cold).
// This probe: large expert pool so all m*n_batch experts are distinct,
// report the CORRECTED roofline, and sweep m∈{1,3,9} to see if time
// scales with m (work-bound) or is fixed (launch/occupancy-bound).
// ==================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn diag_moe_down_q5k_distinct_expert_mscale() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = HIDDEN; let ncols = INTER; let n_batch = TOP_K;
    let bpr = ncols / QK_K;

    // Big enough pool that m*n_batch (up to 9*8=72) selected experts are all
    // distinct → genuine cold-weight DRAM traffic, not L2 reuse.
    const N_EXP_BIG: usize = 96;
    const NBUF: usize = 8; // each buf is N_EXP_BIG experts ≈ 69MB of Q5_K weight

    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 5]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let (d, dmin, sc, qh, qs) = make_q5k_soa(N_EXP_BIG, nrows, ncols, 0xE700 + i as u64);
        let dd = gpu.alloc::<u8>(d.len()).unwrap(); dd.copy_from_host(&d).unwrap();
        let dm = gpu.alloc::<u8>(dmin.len()).unwrap(); dm.copy_from_host(&dmin).unwrap();
        let ds = gpu.alloc::<u8>(sc.len()).unwrap(); ds.copy_from_host(&sc).unwrap();
        let dh = gpu.alloc::<u8>(qh.len()).unwrap(); dh.copy_from_host(&qh).unwrap();
        let dq = gpu.alloc::<u8>(qs.len()).unwrap(); dq.copy_from_host(&qs).unwrap();
        bufs.push([dd, dm, ds, dh, dq]);
    }

    // production config = v2-wide RPT=16 = cfg 10; also test narrow RPT=16 = cfg 6.
    for &(cfg, cname) in &[(10i32, "v2-wide RPT16"), (6, "v2-narrow RPT16"), (11, "v2-wide RPT32")] {
        for &m in &[1usize, 3, 9] {
            let input: Vec<f32> = (0..m * n_batch * ncols).map(|i| ((i as f32) * 0.001).sin() * 0.5).collect();
            let d_in = gpu.alloc::<f32>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();
            let d_idx = gpu.alloc::<i32>(m * n_batch).unwrap();
            let d_out = gpu.alloc::<f32>(m * n_batch * nrows).unwrap();

            let avg_us = bench_sweep(&gpu, |bi| {
                // distinct experts: token t batch k -> expert (t*n_batch+k) % N_EXP_BIG
                let indices: Vec<i32> = (0..m * n_batch)
                    .map(|j| ((bi + j) % N_EXP_BIG) as i32).collect();
                d_idx.copy_from_host(&indices).unwrap();
                unsafe {
                    let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_m_sweep(
                        cfg, bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(), bufs[bi][2].as_ptr(),
                        bufs[bi][3].as_ptr(), bufs[bi][4].as_ptr(),
                        d_idx.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
                        nrows as i32, ncols as i32, n_batch as i32, m as i32);
                    assert_eq!(rc, 0);
                }
            }, 3, 30, NBUF);

            // CORRECTED roofline: every output row reads its OWN expert-row weight.
            let distinct_weight = m * n_batch * nrows * bpr * Q5K_BLK;
            let act_in  = m * n_batch * ncols * 4;
            let act_out = m * n_batch * nrows * 4;
            let data = distinct_weight + act_in + act_out;
            let bw = (data as f64 / 1e9) / (avg_us / 1e6);
            let pct = bw / PEAK_BW_GBS * 100.0;
            let bw_limit = (data as f64 / (PEAK_BW_GBS * 1e9)) * 1e6;
            println!("[DISTINCT] {cname} m={m}: {:.1}us  distinct_w={:.1}MB  BW={:.1} GB/s ({:.1}% of 112)  bw_limit={:.1}us ratio={:.2}x  per_m={:.1}us",
                avg_us, distinct_weight as f64 / 1e6, bw, pct, bw_limit, avg_us / bw_limit, avg_us / m as f64);
        }
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
