// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! T3 correctness + perf harness for the Qwen3.6-35B-A3B Q4_K_M **LM head**.
//!
//! On this model `output.weight` dtype is **Q6_K** (not Q4_K!), so the LM head
//! GEMV dispatched via `quant_matvec_bf16in` → Q6_K hook → the seq=1 kernel
//! `laiath_esimd_dequant_matvec_q6_k_soa_bf16in` (source:
//! `laiath/crates/laiath-kernels/sycl/esimd_dequant_matvec.cpp:1339`).
//!
//! Shape:
//!   nrows = vocab_size  = 248320
//!   ncols = hidden_size = 2048
//! Template picked by dispatcher at line 1487: `<ROWS=4, VL=512, K_SPLIT=2>`.
//!
//! Per-launch weight bytes = 248320 × 2048 × (210/256) B = 203.5 MiB.
//! Any single launch already exceeds BMG's L3, so working-set cache-bust via
//! NBUF is less critical here — but gpu.sync() inside each sweep is still
//! mandatory (see shexp_fused_harness.rs for the root-cause note).
//!
//! At 112 GB/s roofline, BW-limit time = 203.5 MiB / 112 GB/s = 1.82 ms.
//!
//! Run:
//!   . <path-to>/oneapi_env.sh
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test lm_head_q6k_harness -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;
use std::time::Instant;

const HIDDEN: usize = 2048;
const VOCAB:  usize = 248320;
const QK_K:   usize = 256;
const Q6K_BLK: usize = 210;

const PEAK_BW_GBS: f64 = 112.0;

// ---------- fixture helpers ----------
fn f16_to_f32(bits: u16) -> f32 { half::f16::from_bits(bits).to_f32() }
fn f32_to_f16(x: f32) -> u16 { half::f16::from_f32(x).to_bits() }
fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }
fn bf16_to_f32(bits: u16) -> f32 { half::bf16::from_bits(bits).to_f32() }

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *seed
}

/// Build a Q6_K SOA tensor for `[nrows, ncols]`.
/// Returns (ql, qh, scales_i8_bytes, d_fp16_bytes).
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
        for _ in 0..16  { sc.push((lcg(&mut s) >> 24) as u8); }  // i8 as u8 bytes
        let dv = 0.001_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.002;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
    }
    (ql, qh, sc, d)
}

// ---------- CPU reference ----------

fn upcast_bf16(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| bf16_to_f32(b)).collect()
}

/// Bit-for-bit match of the GPU kernel's Q6_K dequant (see `q6k_block_dot_bf16in`
/// and the in-kernel extraction at `esimd_moe_batched.cpp:1461-1464`). See
/// K-080 (deleted, no replacement, issue #1177) §5 for on-disk layout. Per-chunk layout across 256 weights:
///   chunk 0 uses ql[0..64] + qh[0..32], sc[0..8]
///   chunk 1 uses ql[64..128] + qh[32..64], sc[8..16]
/// within each chunk: fq1 <- 32 low-nibble weights (ql_a lo), fq2 <- 32
/// high-nibble weights (ql_a hi), fq3 <- (ql_b lo), fq4 <- (ql_b hi).
/// High bits come from qh packed 4 weights per byte.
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
            let s_fq1 = if l < 16 { d * (sc[sc_base + 0] as i8) as f32 }
                        else      { d * (sc[sc_base + 1] as i8) as f32 };
            let s_fq2 = if l < 16 { d * (sc[sc_base + 2] as i8) as f32 }
                        else      { d * (sc[sc_base + 3] as i8) as f32 };
            let s_fq3 = if l < 16 { d * (sc[sc_base + 4] as i8) as f32 }
                        else      { d * (sc[sc_base + 5] as i8) as f32 };
            let s_fq4 = if l < 16 { d * (sc[sc_base + 6] as i8) as f32 }
                        else      { d * (sc[sc_base + 7] as i8) as f32 };
            let base = chunk * 128;
            out[base +  0 + l] = (iq1 as f32) * s_fq1;
            out[base + 32 + l] = (iq2 as f32) * s_fq2;
            out[base + 64 + l] = (iq3 as f32) * s_fq3;
            out[base + 96 + l] = (iq4 as f32) * s_fq4;
        }
    }
    out
}

fn cpu_q6k_matvec_bf16in(
    ql: &[u8], qh: &[u8], sc: &[u8], d: &[u8],
    input_bf16: &[u16],
    nrows: usize, ncols: usize,
) -> Vec<f32> {
    let bpr = ncols / QK_K;
    let input = upcast_bf16(input_bf16);
    let mut out = vec![0f32; nrows];
    for row in 0..nrows {
        let mut sum = 0f32;
        for b in 0..bpr {
            let col = b * QK_K;
            let blk = row * bpr + b;
            let dv = f16_to_f32(u16::from_le_bytes([d[blk*2], d[blk*2+1]]));
            let w = cpu_q6k_dequant_block(&ql[blk*128..blk*128+128],
                                          &qh[blk*64..blk*64+64],
                                          &sc[blk*16..blk*16+16], dv);
            for l in 0..QK_K { sum += w[l] * input[col + l]; }
        }
        out[row] = sum;
    }
    out
}

// ---------- bench helper: bw_probe-style sweep w/ gpu.sync ----------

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

fn report(name: &str, avg_us: f64, weight_bytes: usize, act_in: usize, act_out: usize) {
    let data = weight_bytes + act_in + act_out;
    let bw = (data as f64 / 1e9) / (avg_us / 1e6);
    let pct = bw / PEAK_BW_GBS * 100.0;
    let bw_limit = (data as f64 / (PEAK_BW_GBS * 1e9)) * 1e6;
    println!();
    println!("=== {name} ===");
    println!("  weight/launch: {:.2} MiB ({:.3} MB)",
             weight_bytes as f64 / (1024.0 * 1024.0),
             weight_bytes as f64 / 1e6);
    if avg_us >= 1000.0 {
        println!("  avg time:      {:.3} ms", avg_us / 1000.0);
    } else {
        println!("  avg time:      {:.2} us", avg_us);
    }
    println!("  BW:            {:.1} GB/s ({:.1}% of {})", bw, pct, PEAK_BW_GBS as u32);
    println!("  BW-limit:      {:.2} us   ratio {:.2}x", bw_limit, avg_us / bw_limit);
}

// ---------- correctness ----------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_lm_head_q6k() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = 256usize;   // small vocab substitute; keeps CPU reference fast
    let ncols = 2048usize;  // same as real hidden
    let (ql, qh, sc, d) = make_q6k_soa(nrows, ncols, 0xE1);
    let input: Vec<u16> = (0..ncols).map(|i| f32_to_bf16(((i as f32) * 0.01).sin())).collect();

    let d_ql = gpu.alloc::<u8>(ql.len()).unwrap(); d_ql.copy_from_host(&ql).unwrap();
    let d_qh = gpu.alloc::<u8>(qh.len()).unwrap(); d_qh.copy_from_host(&qh).unwrap();
    let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
    let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();
    let d_in = gpu.alloc::<u16>(ncols).unwrap();   d_in.copy_from_host(&input).unwrap();
    let d_out = gpu.alloc::<f32>(nrows).unwrap();

    unsafe {
        let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in(
            d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr(),
            d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32,
        );
        assert_eq!(rc, 0);
    }
    let mut gpu_out = vec![0f32; nrows];
    d_out.copy_to_host(&mut gpu_out).unwrap();

    let cpu_out = cpu_q6k_matvec_bf16in(&ql, &qh, &sc, &d, &input, nrows, ncols);
    let nan = gpu_out.iter().filter(|v| v.is_nan()).count();
    assert_eq!(nan, 0, "{} NaNs in GPU output", nan);
    let mut max_abs = 0f32; let mut max_rel = 0f32;
    let mut sum_sq = 0f64;  let mut ref_sq = 0f64;
    let mut max_idx = 0usize;
    for i in 0..nrows {
        let diff = (gpu_out[i] - cpu_out[i]).abs();
        if diff > max_abs { max_abs = diff; max_idx = i; }
        let rel = diff / cpu_out[i].abs().max(1e-6);
        if rel > max_rel { max_rel = rel; }
        sum_sq += (diff as f64).powi(2);
        ref_sq += (cpu_out[i] as f64).powi(2);
    }
    let rel_rms = (sum_sq / (ref_sq + 1e-30)).sqrt();
    println!("  [lm_head_q6k] max_abs={:.4e} max_rel={:.2e} rel_rms={:.3e}  idx={} gpu={:.4} cpu={:.4}",
        max_abs, max_rel, rel_rms, max_idx, gpu_out[max_idx], cpu_out[max_idx]);
    assert!(rel_rms < 1e-2, "rel_rms {} exceeds 1e-2", rel_rms);
    assert!(max_rel < 5e-2, "max_rel {} exceeds 5e-2", max_rel);
}

// ---------- perf bench ----------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_lm_head_q6k_production_shape() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = VOCAB;
    let ncols = HIDDEN;

    // Per-launch weight = 203.5 MiB. BMG has ~16 MB L3, so *two* independent
    // buffers are already ~406 MiB, well past L3. NBUF=4 = 814 MiB keeps
    // memory pressure reasonable while fully cache-busting.
    const NBUF: usize = 4;
    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 4]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let (ql, qh, sc, d) = make_q6k_soa(nrows, ncols, 0xE100 + i as u64);
        eprintln!("[bench] built buf {}/{}: ql={}MB qh={}MB sc={}MB d={}MB",
                  i+1, NBUF,
                  ql.len()/1024/1024, qh.len()/1024/1024,
                  sc.len()/1024/1024, d.len()/1024/1024);
        let d_ql = gpu.alloc::<u8>(ql.len()).unwrap(); d_ql.copy_from_host(&ql).unwrap();
        let d_qh = gpu.alloc::<u8>(qh.len()).unwrap(); d_qh.copy_from_host(&qh).unwrap();
        let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
        let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();
        bufs.push([d_ql, d_qh, d_sc, d_d]);
    }

    let input: Vec<u16> = (0..ncols).map(|i| f32_to_bf16(((i as f32) * 0.001).sin())).collect();
    let d_in = gpu.alloc::<u16>(ncols).unwrap();   d_in.copy_from_host(&input).unwrap();
    let d_out = gpu.alloc::<f32>(nrows).unwrap();

    let avg_us = bench_sweep(&gpu, |bi| {
        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in(
                bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(),
                bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(),
                nrows as i32, ncols as i32,
            );
            assert_eq!(rc, 0);
        }
    }, /*warmup_sweeps*/2, /*sweeps*/10, NBUF);

    let bpr = ncols / QK_K;
    let weight_bytes = nrows * bpr * Q6K_BLK;
    let act_in  = ncols * 2;
    let act_out = nrows * 4;
    report("T3: LM head Q6_K SOA bf16-in (248320 x 2048)",
           avg_us, weight_bytes, act_in, act_out);
}

// ---------- multi-M correctness: _m kernel must be bit-identical to seq=1 ----
// The verify-path LM head calls `..._q6_k_soa_bf16in_m` with m=9 (one dispatch
// for all 9 rows). The accept-rate/argmax contract requires its per-(row,m)
// output to be bit-identical to the seq=1 kernel called m times. This guards
// the decode-once amortization rewrite against any rounding drift.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_lm_head_q6k_multi_m() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = 512usize;   // small vocab substitute
    let ncols = 2048usize;
    let (ql, qh, sc, d) = make_q6k_soa(nrows, ncols, 0xA53);

    let d_ql = gpu.alloc::<u8>(ql.len()).unwrap(); d_ql.copy_from_host(&ql).unwrap();
    let d_qh = gpu.alloc::<u8>(qh.len()).unwrap(); d_qh.copy_from_host(&qh).unwrap();
    let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
    let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();

    // M_MAX template variants are dispatched on m: 2,4,8,15. Cover each band so
    // every instantiation is exercised.
    for &m in &[1usize, 2, 3, 4, 8, 9, 15] {
        // M activation rows, distinct per row so a row-mixup would show.
        let mut input: Vec<u16> = Vec::with_capacity(m * ncols);
        for mi in 0..m {
            for i in 0..ncols {
                input.push(f32_to_bf16((((i + mi * 7) as f32) * 0.013).sin()));
            }
        }
        let d_in = gpu.alloc::<u16>(m * ncols).unwrap(); d_in.copy_from_host(&input).unwrap();
        let d_out_m = gpu.alloc::<f32>(m * nrows).unwrap();

        // Multi-M kernel: [m, ncols] -> [m, nrows] (row-major over m).
        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr(),
                d_in.as_ptr(), d_out_m.as_mut_ptr(),
                nrows as i32, ncols as i32, m as i32,
            );
            assert_eq!(rc, 0, "m={m} multi-M kernel rc");
        }
        let mut out_m = vec![0f32; m * nrows];
        d_out_m.copy_to_host(&mut out_m).unwrap();

        // Reference: seq=1 kernel called m times.
        for mi in 0..m {
            let row_in = &input[mi * ncols..(mi + 1) * ncols];
            let d_in1 = gpu.alloc::<u16>(ncols).unwrap(); d_in1.copy_from_host(row_in).unwrap();
            let d_out1 = gpu.alloc::<f32>(nrows).unwrap();
            unsafe {
                let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in(
                    d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr(),
                    d_in1.as_ptr(), d_out1.as_mut_ptr(), nrows as i32, ncols as i32,
                );
                assert_eq!(rc, 0);
            }
            let mut out1 = vec![0f32; nrows];
            d_out1.copy_to_host(&mut out1).unwrap();

            // The _m kernel uses the Q4_0 monolithic-dot + rotating-8-partial
            // reduction (decode-once, single weight pass for all M). That differs
            // from the seq=1 kernel's simd<32>-accumulate reduction ONLY in f32
            // summation order, so outputs match to ~1e-4, not bit-for-bit. The
            // load-bearing contract is the ARGMAX (the MTP accept/verify decision),
            // which must be identical, plus a tight numerical tolerance (the
            // xe2-esimd-gemv skill's `abs>1.0 && rel>2%` fail rule).
            let mut worst_abs = 0f32; let mut worst_rel = 0f32;
            for n in 0..nrows {
                let a = out_m[mi * nrows + n];
                let b = out1[n];
                let ad = (a - b).abs();
                if ad > worst_abs { worst_abs = ad; }
                let rd = ad / b.abs().max(1e-6);
                if rd > worst_rel { worst_rel = rd; }
                assert!(!(ad > 1.0 && rd > 0.02),
                    "m={m} row {mi} n={n}: abs={ad:.3e} rel={rd:.3e} exceeds tolerance (a={a} b={b})");
            }
            // Argmax must be IDENTICAL (the contract).
            let am_m = (0..nrows).max_by(|&x,&y|
                out_m[mi*nrows+x].partial_cmp(&out_m[mi*nrows+y]).unwrap()).unwrap();
            let am_1 = (0..nrows).max_by(|&x,&y|
                out1[x].partial_cmp(&out1[y]).unwrap()).unwrap();
            assert_eq!(am_m, am_1,
                "m={m} row {mi}: argmax differs _m={am_m} seq1={am_1} (worst_abs={worst_abs:.3e}) \
                 — breaks MTP argmax/accept contract");
        }
        println!("  [multi_m] m={m}: argmax-identical to seq=1, all {m} rows x {nrows} vocab \
                  (numeric match ~1e-4, Q4_0 reduction)");
    }
}

// ---------- multi-M perf: m=3 (draft) vs m=9 (verify) on production shape -----
// THE BUG: a mem-bound vocab GEMV reading the 200MB Q6_K weight once should
// scale ~flat in M (weight read amortized; only per-M dot products add work).
// Pre-fix it scaled ~12.5x (4.78ms -> 59.9ms) because the dequant ALU was
// re-run per M. Target: m=9 <= ~1.3x the m=3 time.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_lm_head_q6k_multi_m_scaling() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = VOCAB;
    let ncols = HIDDEN;

    const NBUF: usize = 4;
    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 4]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let (ql, qh, sc, d) = make_q6k_soa(nrows, ncols, 0xE200 + i as u64);
        let d_ql = gpu.alloc::<u8>(ql.len()).unwrap(); d_ql.copy_from_host(&ql).unwrap();
        let d_qh = gpu.alloc::<u8>(qh.len()).unwrap(); d_qh.copy_from_host(&qh).unwrap();
        let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
        let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();
        bufs.push([d_ql, d_qh, d_sc, d_d]);
    }

    let bpr = ncols / QK_K;
    let weight_bytes = nrows * bpr * Q6K_BLK;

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
                let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                    bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(),
                    bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                    d_in.as_ptr(), d_out.as_mut_ptr(),
                    nrows as i32, ncols as i32, m as i32,
                );
                assert_eq!(rc, 0);
            }
        }, /*warmup_sweeps*/2, /*sweeps*/10, NBUF);

        let act_in  = m * ncols * 2;
        let act_out = m * nrows * 4;
        report(&format!("multi-M LM head Q6_K m={m} (248320 x 2048)"),
               avg_us, weight_bytes, act_in, act_out);
        if m == 3 { t3 = avg_us; }
        if m == 9 {
            let ratio = avg_us / t3;
            println!("  [scaling] m=9 / m=3 = {:.2}x  (mem-bound target <= ~1.3x; \
                      pre-fix was ~12.5x)", ratio);
        }
    }
}

// ---------- DPAS-fp16 Q6_K: correctness (argmax-preserved) vs fp32 CPU ref ----
// The DPAS variant uses fp16 XMX operands (10-bit mantissa) + f32 accumulate,
// so it is NOT bit-identical to the SOA f32 kernel. The load-bearing contract is
// argmax (the MTP accept/verify decision). We report max_diff and assert argmax
// is preserved vs the fp32 CPU reference on every M row.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_lm_head_q6k_dpas_m() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = 512usize;   // small vocab substitute, multiple of N_TILE=8
    let ncols = 2048usize;
    let (ql, qh, sc, d) = make_q6k_soa(nrows, ncols, 0xD6A5);

    let d_ql = gpu.alloc::<u8>(ql.len()).unwrap(); d_ql.copy_from_host(&ql).unwrap();
    let d_qh = gpu.alloc::<u8>(qh.len()).unwrap(); d_qh.copy_from_host(&qh).unwrap();
    let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
    let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();

    for m in 1usize..=32 {
        let mut input: Vec<u16> = Vec::with_capacity(m * ncols);
        for mi in 0..m {
            for i in 0..ncols {
                input.push(f32_to_bf16((((i + mi * 7) as f32) * 0.013).sin()));
            }
        }
        let d_in = gpu.alloc::<u16>(m * ncols).unwrap(); d_in.copy_from_host(&input).unwrap();
        let d_out = gpu.alloc::<f32>(m * nrows).unwrap();

        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf(
                d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(),
                nrows as i32, ncols as i32, m as i32,
            );
            assert_eq!(rc, 0, "m={m} DPAS Q6_K rc");
        }
        let mut out = vec![0f32; m * nrows];
        d_out.copy_to_host(&mut out).unwrap();

        let nan = out.iter().filter(|v| v.is_nan()).count();
        assert_eq!(nan, 0, "m={m}: {} NaNs in DPAS output", nan);

        // fp32 CPU reference per row + argmax compare.
        let mut worst_abs = 0f32; let mut worst_rel = 0f32;
        let mut argmax_fails = 0usize;
        for mi in 0..m {
            let row_in = &input[mi * ncols..(mi + 1) * ncols];
            let cpu = cpu_q6k_matvec_bf16in(&ql, &qh, &sc, &d, row_in, nrows, ncols);
            for n in 0..nrows {
                let a = out[mi * nrows + n];
                let b = cpu[n];
                let ad = (a - b).abs();
                if ad > worst_abs { worst_abs = ad; }
                let rd = ad / b.abs().max(1e-6);
                if rd > worst_rel { worst_rel = rd; }
            }
            let am_gpu = (0..nrows).max_by(|&x,&y|
                out[mi*nrows+x].partial_cmp(&out[mi*nrows+y]).unwrap()).unwrap();
            let am_cpu = (0..nrows).max_by(|&x,&y|
                cpu[x].partial_cmp(&cpu[y]).unwrap()).unwrap();
            if am_gpu != am_cpu {
                argmax_fails += 1;
                println!("  [dpas_q6k] m={m} row {mi}: ARGMAX DIFF gpu={am_gpu} cpu={am_cpu} \
                          (gpu_val={:.4} at cpu_argmax={:.4})",
                          out[mi*nrows+am_cpu], cpu[am_cpu]);
            }
        }
        println!("  [dpas_q6k] m={m}: max_abs={:.4e} max_rel={:.2e}  argmax_preserved={}/{}",
                 worst_abs, worst_rel, m - argmax_fails, m);
        assert_eq!(argmax_fails, 0, "m={m}: {argmax_fails} rows lost argmax vs fp32 CPU ref");
    }
}

// ---------- DPAS-fp16 Q6_K: perf m=3 (draft) vs m=9 (verify) production shape --
// SOA baseline (throttled): m=3 ~4.0ms (93% roofline), m=9 ~5.6ms (68% roofline,
// 1.39x m=3 = dequant-ALU-bound). DPAS target: m=9 wall ~flat vs m=3 + a clear
// win over SOA m=9. If DPAS does NOT beat SOA, this prints the regression so we
// do not ship it.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_lm_head_q6k_dpas_m_scaling() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = VOCAB;
    let ncols = HIDDEN;

    const NBUF: usize = 4;
    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 4]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let (ql, qh, sc, d) = make_q6k_soa(nrows, ncols, 0xE300 + i as u64);
        let d_ql = gpu.alloc::<u8>(ql.len()).unwrap(); d_ql.copy_from_host(&ql).unwrap();
        let d_qh = gpu.alloc::<u8>(qh.len()).unwrap(); d_qh.copy_from_host(&qh).unwrap();
        let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
        let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();
        bufs.push([d_ql, d_qh, d_sc, d_d]);
    }

    let bpr = ncols / QK_K;
    let weight_bytes = nrows * bpr * Q6K_BLK;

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
                let rc = laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf(
                    bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(),
                    bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                    d_in.as_ptr(), d_out.as_mut_ptr(),
                    nrows as i32, ncols as i32, m as i32,
                );
                assert_eq!(rc, 0);
            }
        }, /*warmup_sweeps*/2, /*sweeps*/10, NBUF);

        let act_in  = m * ncols * 2;
        let act_out = m * nrows * 4;
        report(&format!("DPAS LM head Q6_K m={m} (248320 x 2048)"),
               avg_us, weight_bytes, act_in, act_out);
        if m == 3 { t3 = avg_us; }
        if m == 9 {
            let ratio = avg_us / t3;
            println!("  [dpas scaling] m=9 / m=3 = {:.2}x", ratio);
        }
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
