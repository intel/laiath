// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! T1 correctness + perf harness for the MoE routed gate+up fused Q4_K kernel.
//!
//! Target: `laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit`
//! Source: `laiath/crates/laiath-kernels/sycl/esimd_moe_batched.cpp:566`
//!
//! Shape used in production Qwen3.6-35B-A3B Q4_K_M:
//!   rows_per_batch = 512 (moe_intermediate_size)
//!   ncols          = 2048 (hidden_size)
//!   n_batch        = 8    (top_k)
//!   n_experts      = 256  (routed)
//!
//! The kernel takes two SOA sets (gate + up), performs for each selected expert
//! the two dot products, applies SwiGLU (silu(gate) * up), and writes one f32
//! element per output row. Total launches per decode-step = 40 layers.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test moe_q4k_fused_harness -- --nocapture --test-threads=1
//!
//! T1 baseline (before optimization) captured in commit intro.

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;
use std::time::Instant;

const HIDDEN: usize = 2048;
const INTER:  usize = 512;
const TOP_K:  usize = 8;
const N_EXP:  usize = 16; // small pool for the harness — keeps memory down
const QK_K:   usize = 256;
const Q4K_BLK: usize = 144;

const PEAK_BW_GBS: f64 = 112.0; // PTL-class iGPU roofline per user

/// GGUF-exact Q4_K sub-block scale decode (matches `decode_q4k_scales`
/// at `esimd_moe_batched.cpp:37` bit-for-bit — see K-080 (deleted, no replacement, issue #1177) §8).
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

/// Raw bytes of a single Q4_K 256-element super-block. Test fixture — not
/// production data. Randomized via a simple LCG so the same seed yields
/// deterministic, non-zero output.
fn make_q4k_block(seed: u64) -> [u8; 144] {
    let mut s = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    let mut out = [0u8; 144];
    // d, dmin — pick small fp16 values so dequant stays in a sane range
    let dbits: u16 = 0x3000 + (seed as u16 & 0x01FF);   // ~0.125
    let dminbits: u16 = 0x2E00 + (seed as u16 & 0x01FF); // ~0.04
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

/// Make an entire Q4_K weight tensor for `[n_experts, nrows, ncols]` — raw
/// on-disk packed layout (before the SOA split).
fn make_packed_tensor(n_experts: usize, nrows: usize, ncols: usize, seed_base: u64) -> Vec<u8> {
    let blocks_per_row = ncols / QK_K;
    let n_blocks = n_experts * nrows * blocks_per_row;
    let mut out = vec![0u8; n_blocks * Q4K_BLK];
    for b in 0..n_blocks {
        let blk = make_q4k_block(seed_base.wrapping_add(b as u64));
        out[b * Q4K_BLK..(b + 1) * Q4K_BLK].copy_from_slice(&blk);
    }
    out
}

/// Split packed [n_experts * nrows * blocks_per_row * 144 B] into the 4 SOA
/// arrays the kernel expects.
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

fn f16_to_f32(bits: u16) -> f32 { half::f16::from_bits(bits).to_f32() }
fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }
fn bf16_to_f32(bits: u16) -> f32 { half::bf16::from_bits(bits).to_f32() }

/// CPU reference for the fused gate+up+SwiGLU kernel.
/// Returns one f32 per (batch, row).  Math matches the kernel bit-for-bit on
/// the deterministic side (weight dequant, reductions); the one lossy step is
/// the bf16 input load, which the kernel also consumes as bf16 (auto-upcast).
fn cpu_reference(
    gate_packed: &[u8], up_packed: &[u8],
    expert_indices: &[i32],
    input_bf16: &[u16],
    rows_per_batch: usize, ncols: usize, n_batch: usize,
) -> Vec<f32> {
    let blocks_per_row = ncols / QK_K;

    // Upcast bf16 input to f32 once (matches HW auto-upcast on block_load<bf16>)
    let input: Vec<f32> = input_bf16.iter().map(|&b| bf16_to_f32(b)).collect();

    let mut out = vec![0f32; n_batch * rows_per_batch];

    for batch in 0..n_batch {
        let eidx = expert_indices[batch] as usize;
        for row in 0..rows_per_batch {
            let row_blk_base = (eidx * rows_per_batch + row) * blocks_per_row;
            let mut g_sum = 0.0f32;
            let mut u_sum = 0.0f32;
            for b in 0..blocks_per_row {
                let blk = row_blk_base + b;
                for (w_packed, acc) in [(gate_packed, &mut g_sum), (up_packed, &mut u_sum)] {
                    let src = &w_packed[blk * Q4K_BLK..(blk + 1) * Q4K_BLK];
                    let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
                    let dmin = f16_to_f32(u16::from_le_bytes([src[2], src[3]]));
                    let (sc, mn) = decode_q4k_scales(&src[4..16]);
                    let qs = &src[16..144];
                    let col = b * QK_K;
                    // 4 chunks × 2 sub-blocks × 32 weights
                    for chunk in 0..4usize {
                        let is_lo = 2 * chunk;
                        let is_hi = 2 * chunk + 1;
                        let d_sc_lo = d * sc[is_lo]; let d_mn_lo = dmin * mn[is_lo];
                        let d_sc_hi = d * sc[is_hi]; let d_mn_hi = dmin * mn[is_hi];
                        for l in 0..32 {
                            let byte = qs[chunk * 32 + l];
                            let lo = (byte & 0x0F) as f32;
                            let hi = (byte >> 4)  as f32;
                            let w_lo = lo * d_sc_lo - d_mn_lo;
                            let w_hi = hi * d_sc_hi - d_mn_hi;
                            *acc += w_lo * input[col + is_lo * 32 + l];
                            *acc += w_hi * input[col + is_hi * 32 + l];
                        }
                    }
                }
            }
            let silu_g = g_sum / (1.0 + (-g_sum).exp());
            out[batch * rows_per_batch + row] = silu_g * u_sum;
        }
    }
    out
}

fn bench<F: FnMut()>(mut f: F, warmup: usize, iters: usize) -> f64 {
    for _ in 0..warmup { f(); }
    let t0 = Instant::now();
    for _ in 0..iters { f(); }
    let elapsed = t0.elapsed();
    elapsed.as_secs_f64() * 1e6 / iters as f64
}

/// bw_probe-style: each timed sweep calls the kernel NBUF times (one per
/// distinct buffer set) and ends with gpu.sync() so the host timer sees
/// real device time, not SYCL in-order submit overhead. Returns per-call
/// µs from the median sweep.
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
        let el = t0.elapsed();
        per_call_us.push(el.as_secs_f64() * 1e6 / nbuf as f64);
    }
    per_call_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    per_call_us[sweeps / 2]
}

// ============================================================================
// CORRECTNESS: small shape, CPU parity
// ============================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_moe_q4k_fused() {
    let gpu = GpuDevice::init().expect("GPU init");

    // Small shape to keep CPU reference fast
    let rows_per_batch = 32usize;
    let ncols = 512usize;
    let n_batch = 4usize;
    let n_experts = 8usize;

    let gate_packed = make_packed_tensor(n_experts, rows_per_batch, ncols, 0xA1);
    let up_packed   = make_packed_tensor(n_experts, rows_per_batch, ncols, 0xB2);
    let (gd_h, gdmin_h, gsc_h, gqs_h) = split_q4k_to_soa(&gate_packed);
    let (ud_h, udmin_h, usc_h, uqs_h) = split_q4k_to_soa(&up_packed);

    // Input: bf16 values in roughly [-1, 1] range
    let input_bf16: Vec<u16> = (0..ncols)
        .map(|i| f32_to_bf16(((i as f32) * 0.01).sin()))
        .collect();

    // Pick experts 0,1,2,3 — deterministic, exercises different weight rows
    let expert_indices: Vec<i32> = (0..n_batch as i32).collect();

    // Upload
    let d_gd    = gpu.alloc::<u8>(gd_h.len()).unwrap(); d_gd   .copy_from_host(&gd_h).unwrap();
    let d_gdmin = gpu.alloc::<u8>(gdmin_h.len()).unwrap(); d_gdmin.copy_from_host(&gdmin_h).unwrap();
    let d_gsc   = gpu.alloc::<u8>(gsc_h.len()).unwrap(); d_gsc  .copy_from_host(&gsc_h).unwrap();
    let d_gqs   = gpu.alloc::<u8>(gqs_h.len()).unwrap(); d_gqs  .copy_from_host(&gqs_h).unwrap();
    let d_ud    = gpu.alloc::<u8>(ud_h.len()).unwrap(); d_ud   .copy_from_host(&ud_h).unwrap();
    let d_udmin = gpu.alloc::<u8>(udmin_h.len()).unwrap(); d_udmin.copy_from_host(&udmin_h).unwrap();
    let d_usc   = gpu.alloc::<u8>(usc_h.len()).unwrap(); d_usc  .copy_from_host(&usc_h).unwrap();
    let d_uqs   = gpu.alloc::<u8>(uqs_h.len()).unwrap(); d_uqs  .copy_from_host(&uqs_h).unwrap();
    let d_idx   = gpu.alloc::<i32>(n_batch).unwrap();    d_idx  .copy_from_host(&expert_indices).unwrap();
    let d_in    = gpu.alloc::<u16>(ncols).unwrap();      d_in   .copy_from_host(&input_bf16).unwrap();
    let d_out   = gpu.alloc::<f32>(n_batch * rows_per_batch).unwrap();

    // Run GPU kernel
    unsafe {
        let rc = laiath_kernels::dequant_q4_0::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit(
            d_gd.as_ptr(), d_gdmin.as_ptr(), d_gsc.as_ptr(), d_gqs.as_ptr(),
            d_ud.as_ptr(), d_udmin.as_ptr(), d_usc.as_ptr(), d_uqs.as_ptr(),
            d_idx.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
            rows_per_batch as i32, ncols as i32, n_batch as i32,
        );
        assert_eq!(rc, 0, "kernel returned non-zero rc={rc}");
    }
    let mut gpu_out = vec![0f32; n_batch * rows_per_batch];
    d_out.copy_to_host(&mut gpu_out).unwrap();

    // CPU reference
    let cpu_out = cpu_reference(&gate_packed, &up_packed, &expert_indices, &input_bf16,
                                rows_per_batch, ncols, n_batch);

    // Stats
    let nan_count = gpu_out.iter().filter(|v| v.is_nan()).count();
    assert_eq!(nan_count, 0, "GPU output has {} NaNs", nan_count);

    let mut max_abs = 0f32; let mut max_rel = 0f32;
    let mut sum_sq = 0f64;  let mut ref_sq = 0f64;
    let mut max_idx = 0usize;
    for i in 0..cpu_out.len() {
        let diff = (gpu_out[i] - cpu_out[i]).abs();
        if diff > max_abs { max_abs = diff; max_idx = i; }
        let rel = diff / cpu_out[i].abs().max(1e-6);
        if rel > max_rel { max_rel = rel; }
        sum_sq += (diff as f64).powi(2);
        ref_sq += (cpu_out[i] as f64).powi(2);
    }
    let rel_rms = (sum_sq / (ref_sq + 1e-30)).sqrt();
    println!(
        "correctness: max_abs={:.4e} max_rel={:.2e} rel_rms={:.3e}  idx={} gpu={:.4} cpu={:.4}",
        max_abs, max_rel, rel_rms, max_idx, gpu_out[max_idx], cpu_out[max_idx]
    );

    // Threshold: Q4_K SOA fused with bf16 activation.
    // - rel_rms <= 1e-2 catches any bit-drift (K-080 (deleted, no replacement, issue #1177) §8 cross-byte scale bug class).
    // - max_rel  <= 1e-2 catches pointwise blow-up that a global rel_rms would smooth over.
    // max_abs is value-dependent (fixture has small fp16 d/dmin so outputs can be in
    // the millions); we compare relative, not absolute.
    assert!(rel_rms < 1e-2, "rel_rms {} exceeds 1e-2 threshold", rel_rms);
    assert!(max_rel < 1e-2, "max_rel {} exceeds 1e-2 threshold — suspect numerical regression",
            max_rel);
}

// ============================================================================
// PERF BENCH: production shape, cache-busted
// ============================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_moe_q4k_fused_production_shape() {
    let gpu = GpuDevice::init().expect("GPU init");

    let rows_per_batch = INTER;   // 512
    let ncols = HIDDEN;           // 2048
    let n_batch = TOP_K;          // 8
    let n_experts = N_EXP;        // 16 (small pool — keeps the whole fixture near 72 MB per SOA set)

    // Allocate NBUF independent weight sets to fully cache-bust L3/L2.
    // Machine roofline verified via bw_probe: ~112 GB/s DRAM at >= 256 MB
    // working set (drops to 128 GB/s at 32 MB = L3 hit). For T1's 9.44 MB
    // per-launch weight, NBUF=32 → 302 MB working set, comfortably past L3.
    const NBUF: usize = 32;
    let weight_bytes_packed = n_experts * rows_per_batch * (ncols / QK_K) * Q4K_BLK;
    eprintln!("[bench] weight_packed_bytes/set = {} KB  NBUF={}  total={} MB",
        weight_bytes_packed / 1024, NBUF, (NBUF * 2 * weight_bytes_packed) >> 20);

    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 8]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let gp = make_packed_tensor(n_experts, rows_per_batch, ncols, 0xA100 + i as u64);
        let up = make_packed_tensor(n_experts, rows_per_batch, ncols, 0xB200 + i as u64);
        let (gd, gdm, gsc, gqs) = split_q4k_to_soa(&gp);
        let (ud, udm, usc, uqs) = split_q4k_to_soa(&up);
        let d_gd   = gpu.alloc::<u8>(gd .len()).unwrap(); d_gd  .copy_from_host(&gd ).unwrap();
        let d_gdm  = gpu.alloc::<u8>(gdm.len()).unwrap(); d_gdm .copy_from_host(&gdm).unwrap();
        let d_gsc  = gpu.alloc::<u8>(gsc.len()).unwrap(); d_gsc .copy_from_host(&gsc).unwrap();
        let d_gqs  = gpu.alloc::<u8>(gqs.len()).unwrap(); d_gqs .copy_from_host(&gqs).unwrap();
        let d_ud   = gpu.alloc::<u8>(ud .len()).unwrap(); d_ud  .copy_from_host(&ud ).unwrap();
        let d_udm  = gpu.alloc::<u8>(udm.len()).unwrap(); d_udm .copy_from_host(&udm).unwrap();
        let d_usc  = gpu.alloc::<u8>(usc.len()).unwrap(); d_usc .copy_from_host(&usc).unwrap();
        let d_uqs  = gpu.alloc::<u8>(uqs.len()).unwrap(); d_uqs .copy_from_host(&uqs).unwrap();
        bufs.push([d_gd, d_gdm, d_gsc, d_gqs, d_ud, d_udm, d_usc, d_uqs]);
    }

    let input_bf16: Vec<u16> = (0..ncols)
        .map(|i| f32_to_bf16(((i as f32) * 0.001).sin()))
        .collect();
    let d_in = gpu.alloc::<u16>(ncols).unwrap();
    d_in.copy_from_host(&input_bf16).unwrap();

    // Expert indices: every call picks 8 experts, different pattern per iter.
    let d_idx = gpu.alloc::<i32>(n_batch).unwrap();
    let d_out = gpu.alloc::<f32>(n_batch * rows_per_batch).unwrap();

    let avg_us = bench_sweep(&gpu, |bidx| {
        // Rotate expert indices too so we stress the kernel across expert rows
        let indices: Vec<i32> = (0..n_batch)
            .map(|k| ((bidx + k) % n_experts) as i32)
            .collect();
        d_idx.copy_from_host(&indices).unwrap();
        unsafe {
            let rc = laiath_kernels::dequant_q4_0::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit(
                bufs[bidx][0].as_ptr(), bufs[bidx][1].as_ptr(), bufs[bidx][2].as_ptr(), bufs[bidx][3].as_ptr(),
                bufs[bidx][4].as_ptr(), bufs[bidx][5].as_ptr(), bufs[bidx][6].as_ptr(), bufs[bidx][7].as_ptr(),
                d_idx.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
                rows_per_batch as i32, ncols as i32, n_batch as i32,
            );
            assert_eq!(rc, 0, "kernel rc={rc}");
        }
    }, /*warmup_sweeps*/2, /*sweeps*/20, NBUF);

    // BW model: weight bytes (gate + up) + input + output. Weights are the
    // dominant term; the 8 selected experts' weight tiles must be fetched
    // each launch. Hence 8 * rows_per_batch * (ncols/QK_K) * 144 B * 2
    // (gate + up) + small activation + output.
    let weight_bytes_per_launch =
        TOP_K * rows_per_batch * (ncols / QK_K) * Q4K_BLK * 2;
    let data_bytes = weight_bytes_per_launch + ncols * 2 + n_batch * rows_per_batch * 4;

    let bw_gbs = (data_bytes as f64 / 1e9) / (avg_us / 1e6);
    let pct = bw_gbs / PEAK_BW_GBS * 100.0;
    println!();
    println!("=== T1: MoE routed gate+up fused (q4_k) — production shape ===");
    println!("  shape: n_batch={n_batch} rows_per_batch={rows_per_batch} ncols={ncols}");
    println!("  weight/launch: {:.2} MB (gate+up)", weight_bytes_per_launch as f64 / 1e6);
    println!("  avg time:      {:.2} us", avg_us);
    println!("  BW:            {:.1} GB/s ({:.1}% of {:.0})", bw_gbs, pct, PEAK_BW_GBS);
    println!("  BW-limit:      {:.2} us",
             (data_bytes as f64 / (PEAK_BW_GBS * 1e9)) * 1e6);
    println!("  ratio:         {:.2}x",
             avg_us / ((data_bytes as f64 / (PEAK_BW_GBS * 1e9)) * 1e6));
    println!();
}

// ============================================================================
// PERF BENCH: m=3 multi-M (MTP verify path), production shape
// ============================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_moe_q4k_fused_m3_production_shape() {
    let gpu = GpuDevice::init().expect("GPU init");

    let rows_per_batch = INTER;   // 512
    let ncols = HIDDEN;           // 2048
    let n_batch = TOP_K;          // 8 (per-token expert count)
    let n_experts = N_EXP;
    let m = 3usize;               // MTP verify-k=3 typical

    const NBUF: usize = 32;
    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 8]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let gp = make_packed_tensor(n_experts, rows_per_batch, ncols, 0xA100 + i as u64);
        let up = make_packed_tensor(n_experts, rows_per_batch, ncols, 0xB200 + i as u64);
        let (gd, gdm, gsc, gqs) = split_q4k_to_soa(&gp);
        let (ud, udm, usc, uqs) = split_q4k_to_soa(&up);
        let d_gd   = gpu.alloc::<u8>(gd .len()).unwrap(); d_gd  .copy_from_host(&gd ).unwrap();
        let d_gdm  = gpu.alloc::<u8>(gdm.len()).unwrap(); d_gdm .copy_from_host(&gdm).unwrap();
        let d_gsc  = gpu.alloc::<u8>(gsc.len()).unwrap(); d_gsc .copy_from_host(&gsc).unwrap();
        let d_gqs  = gpu.alloc::<u8>(gqs.len()).unwrap(); d_gqs .copy_from_host(&gqs).unwrap();
        let d_ud   = gpu.alloc::<u8>(ud .len()).unwrap(); d_ud  .copy_from_host(&ud ).unwrap();
        let d_udm  = gpu.alloc::<u8>(udm.len()).unwrap(); d_udm .copy_from_host(&udm).unwrap();
        let d_usc  = gpu.alloc::<u8>(usc.len()).unwrap(); d_usc .copy_from_host(&usc).unwrap();
        let d_uqs  = gpu.alloc::<u8>(uqs.len()).unwrap(); d_uqs .copy_from_host(&uqs).unwrap();
        bufs.push([d_gd, d_gdm, d_gsc, d_gqs, d_ud, d_udm, d_usc, d_uqs]);
    }

    let input: Vec<u16> = (0..m * ncols).map(|i| f32_to_bf16(((i as f32) * 0.001).sin())).collect();
    let d_in = gpu.alloc::<u16>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();

    // expert_indices for multi-M: flat [m * n_batch]. Filled each iter.
    let d_idx = gpu.alloc::<i32>(m * n_batch).unwrap();
    let d_out = gpu.alloc::<f32>(m * n_batch * rows_per_batch).unwrap();

    // bench_sweep helper defined in the m=1 bench above.
    let mut iter_idx = 0usize;
    // Reimplemented inline (harness-local) — re-uses the bench_sweep semantics
    // from the shexp/t5 harnesses.
    for _ in 0..2 { // warmup sweeps
        for bi in 0..NBUF {
            let indices: Vec<i32> = (0..m * n_batch)
                .map(|k| ((bi + k) % n_experts) as i32)
                .collect();
            d_idx.copy_from_host(&indices).unwrap();
            unsafe {
                let rc = laiath_kernels::dequant_q4_0::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit_m(
                    bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(), bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                    bufs[bi][4].as_ptr(), bufs[bi][5].as_ptr(), bufs[bi][6].as_ptr(), bufs[bi][7].as_ptr(),
                    d_idx.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
                    rows_per_batch as i32, ncols as i32, n_batch as i32, m as i32);
                assert_eq!(rc, 0);
            }
        }
        gpu.sync();
    }
    let mut per_call_us: Vec<f64> = Vec::with_capacity(20);
    for _ in 0..20 {
        let t0 = std::time::Instant::now();
        for bi in 0..NBUF {
            let indices: Vec<i32> = (0..m * n_batch)
                .map(|k| ((bi + iter_idx + k) % n_experts) as i32)
                .collect();
            iter_idx = iter_idx.wrapping_add(1);
            d_idx.copy_from_host(&indices).unwrap();
            unsafe {
                let rc = laiath_kernels::dequant_q4_0::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit_m(
                    bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(), bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                    bufs[bi][4].as_ptr(), bufs[bi][5].as_ptr(), bufs[bi][6].as_ptr(), bufs[bi][7].as_ptr(),
                    d_idx.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
                    rows_per_batch as i32, ncols as i32, n_batch as i32, m as i32);
                assert_eq!(rc, 0);
            }
        }
        gpu.sync();
        per_call_us.push(t0.elapsed().as_secs_f64() * 1e6 / NBUF as f64);
    }
    per_call_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let avg_us = per_call_us[per_call_us.len() / 2];

    // Per-launch weight: 8 experts × (gate+up) × rows × bpr × 144 B.
    let weight_bytes = TOP_K * 2 * rows_per_batch * (ncols / QK_K) * Q4K_BLK;
    // Input: m × ncols × bf16.
    let act_in = m * ncols * 2;
    // Output: m × n_batch × rows_per_batch × f32.
    let act_out = m * n_batch * rows_per_batch * 4;
    let data_bytes = weight_bytes + act_in + act_out;
    let bw = (data_bytes as f64 / 1e9) / (avg_us / 1e6);
    let pct = bw / PEAK_BW_GBS * 100.0;
    let bw_limit = (data_bytes as f64 / (PEAK_BW_GBS * 1e9)) * 1e6;
    println!();
    println!("=== T1.m3: MoE routed gate+up fused (q4_k) — m=3 MTP verify shape ===");
    println!("  n_batch={n_batch} rows_per_batch={rows_per_batch} ncols={ncols} m={m}");
    println!("  weight/launch: {:.2} MB", weight_bytes as f64 / 1e6);
    println!("  avg time:      {:.2} us", avg_us);
    println!("  BW:            {:.1} GB/s ({:.1}% of {:.0})", bw, pct, PEAK_BW_GBS);
    println!("  BW-limit:      {:.2} us   ratio {:.2}x", bw_limit, avg_us / bw_limit);
}

// ============================================================================
// DIAGNOSTIC: Q4_K gate/up DISTINCT-expert roofline + m-scaling.
// The benches above count weight_bytes for ONE token's 8 experts only,
// so the reported roofline% is artificially low (~33%). Production runs
// m tokens each routing to 8 DISTINCT experts → real DRAM weight traffic
// is m * n_batch * rows_per_batch * bpr * 144B * 2 (gate+up). Big pool so
// all m*n_batch experts are distinct; corrected roofline + per-m scaling.
// ============================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn diag_moe_q4k_gateup_distinct_expert_mscale() {
    let gpu = GpuDevice::init().expect("GPU init");
    let rows_per_batch = INTER;   // 512
    let ncols = HIDDEN;           // 2048
    let n_batch = TOP_K;          // 8
    let bpr = ncols / QK_K;       // 8

    const N_EXP_BIG: usize = 96;  // > 9*8=72 so all selected experts distinct
    const NBUF: usize = 6;        // each buf ~ 2*96*512*8*144 = 113MB; 6 → cold

    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 8]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let gp = make_packed_tensor(N_EXP_BIG, rows_per_batch, ncols, 0xA700 + i as u64);
        let up = make_packed_tensor(N_EXP_BIG, rows_per_batch, ncols, 0xB700 + i as u64);
        let (gd, gdm, gsc, gqs) = split_q4k_to_soa(&gp);
        let (ud, udm, usc, uqs) = split_q4k_to_soa(&up);
        let d_gd   = gpu.alloc::<u8>(gd .len()).unwrap(); d_gd  .copy_from_host(&gd ).unwrap();
        let d_gdm  = gpu.alloc::<u8>(gdm.len()).unwrap(); d_gdm .copy_from_host(&gdm).unwrap();
        let d_gsc  = gpu.alloc::<u8>(gsc.len()).unwrap(); d_gsc .copy_from_host(&gsc).unwrap();
        let d_gqs  = gpu.alloc::<u8>(gqs.len()).unwrap(); d_gqs .copy_from_host(&gqs).unwrap();
        let d_ud   = gpu.alloc::<u8>(ud .len()).unwrap(); d_ud  .copy_from_host(&ud ).unwrap();
        let d_udm  = gpu.alloc::<u8>(udm.len()).unwrap(); d_udm .copy_from_host(&udm).unwrap();
        let d_usc  = gpu.alloc::<u8>(usc.len()).unwrap(); d_usc .copy_from_host(&usc).unwrap();
        let d_uqs  = gpu.alloc::<u8>(uqs.len()).unwrap(); d_uqs .copy_from_host(&uqs).unwrap();
        bufs.push([d_gd, d_gdm, d_gsc, d_gqs, d_ud, d_udm, d_usc, d_uqs]);
    }

    for &m in &[1usize, 3, 9] {
        let input: Vec<u16> = (0..m * ncols).map(|i| f32_to_bf16(((i as f32) * 0.001).sin())).collect();
        let d_in = gpu.alloc::<u16>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();
        let d_idx = gpu.alloc::<i32>(m * n_batch).unwrap();
        let d_out = gpu.alloc::<f32>(m * n_batch * rows_per_batch).unwrap();

        // warmup
        for _ in 0..3 {
            for bi in 0..NBUF {
                let indices: Vec<i32> = (0..m * n_batch).map(|k| ((bi + k) % N_EXP_BIG) as i32).collect();
                d_idx.copy_from_host(&indices).unwrap();
                unsafe {
                    laiath_kernels::dequant_q4_0::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit_m(
                        bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(), bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                        bufs[bi][4].as_ptr(), bufs[bi][5].as_ptr(), bufs[bi][6].as_ptr(), bufs[bi][7].as_ptr(),
                        d_idx.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
                        rows_per_batch as i32, ncols as i32, n_batch as i32, m as i32);
                }
            }
            gpu.sync();
        }
        let mut v: Vec<f64> = Vec::with_capacity(30);
        let mut it = 0usize;
        for _ in 0..30 {
            let t0 = std::time::Instant::now();
            for bi in 0..NBUF {
                let indices: Vec<i32> = (0..m * n_batch).map(|k| ((bi + it + k) % N_EXP_BIG) as i32).collect();
                it = it.wrapping_add(1);
                d_idx.copy_from_host(&indices).unwrap();
                unsafe {
                    laiath_kernels::dequant_q4_0::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit_m(
                        bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(), bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                        bufs[bi][4].as_ptr(), bufs[bi][5].as_ptr(), bufs[bi][6].as_ptr(), bufs[bi][7].as_ptr(),
                        d_idx.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
                        rows_per_batch as i32, ncols as i32, n_batch as i32, m as i32);
                }
            }
            gpu.sync();
            v.push(t0.elapsed().as_secs_f64() * 1e6 / NBUF as f64);
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let avg_us = v[v.len() / 2];

        let distinct_weight = m * n_batch * rows_per_batch * bpr * Q4K_BLK * 2; // gate+up
        let act_in  = m * ncols * 2;
        let act_out = m * n_batch * rows_per_batch * 4;
        let data = distinct_weight + act_in + act_out;
        let bw = (data as f64 / 1e9) / (avg_us / 1e6);
        let pct = bw / PEAK_BW_GBS * 100.0;
        let bw_limit = (data as f64 / (PEAK_BW_GBS * 1e9)) * 1e6;
        println!("[DISTINCT-Q4K-GU] m={m}: {:.1}us  distinct_w={:.1}MB  BW={:.1} GB/s ({:.1}% of 112)  bw_limit={:.1}us ratio={:.2}x  per_m={:.1}us",
            avg_us, distinct_weight as f64 / 1e6, bw, pct, bw_limit, avg_us / bw_limit, avg_us / m as f64);
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
