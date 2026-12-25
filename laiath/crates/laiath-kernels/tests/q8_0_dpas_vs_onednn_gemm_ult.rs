// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! R98 (Gemma4 prefill TTFT) — Q8_0 DOWN head-to-head ULT.
//!
//! Sibling of q5_1_dpas_vs_onednn_gemm_ult.rs for the ONE Gemma4 MoE layer
//! (layer 29) whose down-proj is Q8_0. Make-or-break question: does the
//! weight-stationary in-register-dequant DPAS GEMM
//! (`laiath_esimd_dpas_ggemm_q8_0_soa_chunked_ws_lgrf`) match the vendor oneDNN
//! dequant-to-bf16-scratch + brgemm path (`laiath_onednn_moe_expert_q8_0_bf16io`)
//! numerically, and beat it at the Gemma4 MoE DOWN prefill regime
//! (M ≈ 16-256 tokens/expert)?
//!
//! Shape: Gemma4 MoE DOWN — N = hidden = 2816, K = intermediate = 704, single
//! expert, M ∈ {16, 64, 128, 256}. TRANSPOSED vs gate/up (N=704, K=2816).
//! Q8_0 block = 32 elems → bpr = 704/32 = 22.
//!
//! BOTH kernels consume the IDENTICAL per-expert Q8_0 SOA layout (scales fp16
//! [E,N,bpr] + values i8 [E,N,K]) the production oneDNN path consumes. The
//! WS-DPAS kernel dequants in-register (w = (float)s8 * fp16-scale); the oneDNN
//! path dequants to an N*K*2 bf16 DRAM scratch first.
//!
//! Buffer sweep (per the trace skill): NBUF=4 distinct >cache buffers rotated
//! per iter AND the read eid rotated per iter so consecutive launches touch cold
//! memory (defeats the L3-fake-BW trap).
//!
//! Run:
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q8_0_dpas_vs_onednn_gemm_ult -- --ignored --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::laiath_esimd_dpas_ggemm_q8_0_soa_chunked_ws_lgrf;
use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::onednn::laiath_onednn_moe_expert_q8_0_bf16io;
use std::time::Instant;

const QK8_0: usize = 32;

const WARMUP: usize = 20;
const ITERS: usize = 100;
const NBUF: usize = 4;

// ---- LCG + fp16/bf16 helpers ----
fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *s
}
fn f16_to_f32(b: u16) -> f32 { half::f16::from_bits(b).to_f32() }
fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }
fn bf16_to_f32(b: u16) -> f32 { half::bf16::from_bits(b).to_f32() }

// ---- Q8_0 SOA fixture (matches the SOA the oneDNN Q8_0 path + the chunked
// GGEMV both consume) ----
//
// Per stream, contiguous over experts:
//   scales : n_experts * N * bpr fp16 (u16 LE) — per-block scale
//   values : n_experts * N * K     i8 bytes    — quantized weights (one per elem)
//
// scales chosen in a plausible, numerically-sane fp16 range so dequanted
// weights are O(0.1) and the GEMM output stays in a sane bf16 range.
fn make_q8_0_soa(
    n_experts: usize, n: usize, k: usize, seed_base: u64,
) -> (Vec<u16>, Vec<u8>) {
    assert_eq!(k % QK8_0, 0);
    let bpr = k / QK8_0;
    let n_sc = n_experts * n * bpr;
    let n_v = n_experts * n * k;
    let mut scales = Vec::<u16>::with_capacity(n_sc);
    let mut values = Vec::<u8>::with_capacity(n_v);
    let mut s = seed_base;
    for _ in 0..n_sc {
        // d ~ 0.001 .. 0.01 (small, like a real Q8_0 down block scale).
        let dv = 0.001f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.009;
        scales.push(half::f16::from_f32(dv).to_bits());
    }
    for _ in 0..n_v {
        // int8 in [-127, 127].
        let q = ((lcg(&mut s) >> 33) as i32 % 255 - 127) as i8;
        values.push(q as u8);
    }
    (scales, values)
}

/// CPU reference: dequant Q8_0 SOA for ONE expert (eid) then matmul
/// out[mrow, n] = sum_k input[mrow, k] * W[n, k]  (W row-major [N, K], bf16 in).
/// Mirrors the s8×scale reconstruction:  w[i] = (float)v[i] * d.
#[allow(clippy::too_many_arguments)]
fn cpu_q8_0_gemm_ref(
    scales: &[u16], values: &[u8],
    eid: usize, input_bf16: &[u16],
    mrows: usize, n: usize, k: usize,
) -> Vec<f32> {
    let bpr = k / QK8_0;
    let input: Vec<f32> = input_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
    let exp_sc_base = eid * n * bpr;
    let exp_v_base = eid * n * k;
    let mut out = vec![0f32; mrows * n];
    for row in 0..n {
        let row_sc_base = exp_sc_base + row * bpr;
        let row_v_base = exp_v_base + row * k;
        for b in 0..bpr {
            let dv = f16_to_f32(scales[row_sc_base + b]);
            let col = b * QK8_0;
            for j in 0..QK8_0 {
                let q = values[row_v_base + col + j] as i8 as f32;
                let w = q * dv;
                let kk = col + j;
                for mrow in 0..mrows {
                    out[mrow * n + row] += w * input[mrow * k + kk];
                }
            }
        }
    }
    out
}

// ---- accuracy metrics ----
struct Acc {
    cos: f64,
    max_rel: f32,
    rel_rms: f32,
    worst_offender_ref_abs: f32,
    out_rms: f32,
    n_rel_gt_1e2: usize,
}

fn acc_stats(a: &[f32], b: &[f32]) -> Acc {
    assert_eq!(a.len(), b.len());
    let mut dot = 0f64; let mut na = 0f64; let mut nb = 0f64;
    let mut max_rel = 0f32;
    let mut sum_sq = 0f64; let mut ref_sq = 0f64;
    let mut worst_offender_ref_abs = 0f32;
    let mut max_rel_seen = 0f32;
    let mut n_rel_gt_1e2 = 0usize;
    for i in 0..a.len() {
        let (x, y) = (a[i] as f64, b[i] as f64);
        dot += x * y; na += x * x; nb += y * y;
        let diff = (a[i] - b[i]).abs();
        let rel = diff / b[i].abs().max(1e-6);
        if rel > max_rel { max_rel = rel; }
        if rel > 1e-2 {
            n_rel_gt_1e2 += 1;
            if rel > max_rel_seen {
                max_rel_seen = rel;
                worst_offender_ref_abs = b[i].abs();
            }
        }
        sum_sq += (diff as f64).powi(2);
        ref_sq += y * y;
    }
    let cos = dot / (na.sqrt() * nb.sqrt() + 1e-30);
    let rel_rms = (sum_sq / (ref_sq + 1e-30)).sqrt() as f32;
    let out_rms = (ref_sq / a.len() as f64).sqrt() as f32;
    Acc { cos, max_rel, rel_rms, worst_offender_ref_abs, out_rms, n_rel_gt_1e2 }
}

// median per-call us with NBUF rotation
fn bench_us<F: FnMut(usize)>(gpu: &GpuDevice, mut launch: F) -> f64 {
    for w in 0..WARMUP { launch(w % NBUF); }
    gpu.sync();
    let mut s: Vec<f64> = Vec::with_capacity(ITERS);
    for it in 0..ITERS {
        let t0 = Instant::now();
        launch(it % NBUF);
        gpu.sync();
        s.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[ITERS / 2]
}

struct Bufs {
    scales: laiath_kernels::gpu::DeviceBuffer<u16>,
    values: laiath_kernels::gpu::DeviceBuffer<u8>,
    // host copy of buf 0 for the CPU/oneDNN parity check
    host: Option<(Vec<u16>, Vec<u8>)>,
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "GPU head-to-head ULT; run on demand via --ignored. Not test-suite gated."]
fn q8_0_dpas_vs_onednn_gemm() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[q8_0_dpas_vs_onednn] device: {}", gpu.device_name());

    // Gemma4 MoE DOWN shape (TRANSPOSED vs gate/up).
    let n = 2816usize; // hidden (output rows)
    let k = 704usize; //  intermediate (contraction)
    let bpr = k / QK8_0; // 22
    assert_eq!(bpr, 22, "Gemma4 Q8_0 down bpr must be 22");

    // Bytes per expert (packed Q8_0 SOA): scales (fp16) per block + values (i8) per elem.
    let blocks_per_expert = n * bpr;
    let bytes_per_expert = blocks_per_expert * 2 /*scales*/ + n * k /*values i8*/; // ≈ 2.1 MB
    let e_per_buf = 52usize; // ≈ 107 MB / buffer (> LNL Arc 140V cache working set)
    let total_experts = e_per_buf * NBUF;
    eprintln!(
        "[q8_0_dpas_vs_onednn] N={n} K={k} bpr={bpr} bytes/expert={:.2}MB \
         E_PER_BUF={e_per_buf} ({:.0}MB/buf) NBUF={NBUF} total weight={:.0}MB",
        bytes_per_expert as f64 / 1e6,
        (e_per_buf * bytes_per_expert) as f64 / 1e6,
        (total_experts * bytes_per_expert) as f64 / 1e6,
    );

    // Build NBUF weight buffers, each holding E_PER_BUF experts (> cache).
    let mut bufs: Vec<Bufs> = Vec::with_capacity(NBUF);
    for bi in 0..NBUF {
        let (hsc, hv) =
            make_q8_0_soa(e_per_buf, n, k, 0xB800 + (bi as u64) * 0x9E3779B1);
        let d_sc = gpu.alloc::<u16>(hsc.len()).unwrap(); d_sc.copy_from_host(&hsc).unwrap();
        let d_v = gpu.alloc::<u8>(hv.len()).unwrap(); d_v.copy_from_host(&hv).unwrap();
        let host = if bi == 0 { Some((hsc, hv)) } else { None };
        bufs.push(Bufs { scales: d_sc, values: d_v, host });
    }

    let m_list = [16usize, 64, 128, 256];
    let m_max = *m_list.iter().max().unwrap();

    // bf16 activation for M_max rows × K; reused for all M (slice first M rows).
    let input_bf16: Vec<u16> = (0..m_max * k)
        .map(|i| f32_to_bf16(((i as f32) * 0.0007).sin() * 0.5))
        .collect();
    let d_in = gpu.alloc::<u16>(input_bf16.len()).unwrap();
    d_in.copy_from_host(&input_bf16).unwrap();

    // Output buffers (one per path), sized for M_max × N.
    let d_out_ws = gpu.alloc::<u16>(m_max * n).unwrap();
    let d_out_onednn = gpu.alloc::<u16>(m_max * n).unwrap();

    println!();
    println!("==== Q8_0 WEIGHT-STATIONARY DPAS GEMM  vs  oneDNN  (Gemma4 MoE DOWN) ====");
    println!("    shape N={n} K={k} (TRANSPOSED vs gate/up), single expert, bf16 I/O");
    println!("    buffer sweep: {NBUF} bufs × {e_per_buf} experts (>{:.0}MB each)",
        (e_per_buf * bytes_per_expert) as f64 / 1e6);
    println!("    WARMUP={WARMUP} ITERS={ITERS} (median reported)");
    println!();
    println!("  {:>4}  {:>11}  {:>13}  {:>9}  {:>10}   {:>9}  {:>9}",
        "M", "WS-Q8_0 us", "oneDNN-Q8_0 us", "speedup", "WS GB/s",
        "WS-cos", "WS-maxrel");
    println!("  ----  -----------  -------------  ---------  ----------   ---------  ---------");

    let mut worst_cos = 1.0f64;
    let mut worst_rel = 0.0f32;
    let mut worst_cos_vs_onednn = 1.0f64;
    let mut ws_us_by_m: Vec<(usize, f64)> = Vec::new();

    for &mm in &m_list {
        // Single chunk: (eid rotated per iter, t0=0, nt=mm). nt <= 256 = WS cap.
        let chunk_host = |eid: i32| -> Vec<i32> { vec![eid, 0, mm as i32] };
        let ring: usize = e_per_buf;
        let mut chunk_bufs: Vec<laiath_kernels::gpu::DeviceBuffer<i32>> = Vec::with_capacity(ring);
        for e in 0..ring {
            let cb = gpu.alloc::<i32>(3).unwrap();
            cb.copy_from_host(&chunk_host(e as i32)).unwrap();
            chunk_bufs.push(cb);
        }

        // ---- correctness (vs CPU ref AND vs oneDNN), using buf 0, eid 0 ----
        let (hsc, hv) = bufs[0].host.as_ref().unwrap();
        let cpu_ref = cpu_q8_0_gemm_ref(hsc, hv, 0, &input_bf16[..mm * k], mm, n, k);

        // WS (weight-stationary) launch (buf 0, eid 0) — kernel under test.
        let rc_ws = unsafe {
            laiath_esimd_dpas_ggemm_q8_0_soa_chunked_ws_lgrf(
                chunk_bufs[0].as_ptr(), 1,
                bufs[0].scales.as_ptr() as *const u8, bufs[0].values.as_ptr(),
                d_in.as_ptr(), d_out_ws.as_mut_ptr(),
                n as i32, k as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc_ws, 0, "WS Q8_0 kernel rc != 0 at M={mm}");
        let mut out_ws = vec![0u16; mm * n];
        d_out_ws.copy_to_host(&mut out_ws[..]).unwrap();
        let out_ws_f: Vec<f32> = out_ws.iter().map(|&b| bf16_to_f32(b)).collect();

        // oneDNN launch (buf 0, eid 0). Weight pointers offset to expert 0 (=base).
        let rc_o = unsafe {
            laiath_onednn_moe_expert_q8_0_bf16io(
                bufs[0].scales.as_ptr(), bufs[0].values.as_ptr() as *const i8,
                d_in.as_ptr(), d_out_onednn.as_mut_ptr(),
                mm as i32, n as i32, k as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc_o, 0, "oneDNN Q8_0 kernel rc != 0 at M={mm}");
        let mut out_onednn = vec![0u16; mm * n];
        d_out_onednn.copy_to_host(&mut out_onednn[..]).unwrap();
        let out_onednn_f: Vec<f32> = out_onednn.iter().map(|&b| bf16_to_f32(b)).collect();

        // Correctness is measured on the WS kernel (under test) vs CPU + vs oneDNN.
        let acc_cpu = acc_stats(&out_ws_f, &cpu_ref);
        let acc_vs_onednn = acc_stats(&out_ws_f, &out_onednn_f);
        if acc_cpu.cos < worst_cos { worst_cos = acc_cpu.cos; }
        if acc_cpu.max_rel > worst_rel { worst_rel = acc_cpu.max_rel; }
        if acc_vs_onednn.cos < worst_cos_vs_onednn { worst_cos_vs_onednn = acc_vs_onednn.cos; }

        // ---- perf: WS / weight-stationary (rotate buf AND eid per iter) ----
        let mut rot_ws = 0usize;
        let us_ws = bench_us(&gpu, |bi| {
            let eid = rot_ws % e_per_buf;
            rot_ws += 1;
            let _ = unsafe {
                laiath_esimd_dpas_ggemm_q8_0_soa_chunked_ws_lgrf(
                    chunk_bufs[eid].as_ptr(), 1,
                    bufs[bi].scales.as_ptr() as *const u8, bufs[bi].values.as_ptr(),
                    d_in.as_ptr(), d_out_ws.as_mut_ptr(),
                    n as i32, k as i32,
                )
            };
        });
        ws_us_by_m.push((mm, us_ws));

        // ---- perf: oneDNN (rotate buf AND eid per iter) ----
        let mut rot2 = 0usize;
        let us_onednn = bench_us(&gpu, |bi| {
            let eid = rot2 % e_per_buf;
            rot2 += 1;
            let sc_off = eid * blocks_per_expert; // u16 elems
            let v_off = eid * n * k;              // i8 bytes
            let _ = unsafe {
                laiath_onednn_moe_expert_q8_0_bf16io(
                    bufs[bi].scales.as_ptr().add(sc_off),
                    (bufs[bi].values.as_ptr() as *const i8).add(v_off),
                    d_in.as_ptr(), d_out_onednn.as_mut_ptr(),
                    mm as i32, n as i32, k as i32,
                )
            };
        });

        // ---- effective bytes / BW ----
        let act_in = mm * k * 2;
        let act_out = mm * n * 2;
        // WS reads packed Q8_0 once + activation + output. NO bf16 scratch.
        let ws_bytes = bytes_per_expert + act_in + act_out;
        let ws_gbs = (ws_bytes as f64 / 1e9) / (us_ws / 1e6);
        let ws_vs_onednn = us_onednn / us_ws;

        println!(
            "  {mm:>4}  {us_ws:>11.2}  {us_onednn:>13.2}  {ws_vs_onednn:>8.2}x  \
             {ws_gbs:>10.1}   {:>9.6}  {:>9.2e}",
            acc_vs_onednn.cos, acc_cpu.max_rel
        );
        eprintln!(
            "    [diag M={mm}] vs-CPU: rel_rms={:.3e}  max-rel offender |ref|={:.3e}  \
             out_rms={:.3e}  ({} of {} elems rel>1e-2)  | vs-oneDNN: rel_rms={:.3e} cos={:.6}",
            acc_cpu.rel_rms, acc_cpu.worst_offender_ref_abs, acc_cpu.out_rms,
            acc_cpu.n_rel_gt_1e2, mm * n, acc_vs_onednn.rel_rms, acc_vs_onednn.cos
        );
    }

    // ---- flatness check: WS time should be near-FLAT with M (dequant amortized) ----
    let us_at_16 = ws_us_by_m.iter().find(|(m, _)| *m == 16).map(|(_, u)| *u).unwrap();
    let us_at_256 = ws_us_by_m.iter().find(|(m, _)| *m == 256).map(|(_, u)| *u).unwrap();
    let m_scale = us_at_256 / us_at_16;
    println!();
    println!("[q8_0_dpas_vs_onednn] WS flatness: us(M=256)/us(M=16) = {m_scale:.2}x \
              (16× the M; near-1× ⟹ dequant amortized, NOT linear-in-M)");

    println!();
    println!("[q8_0_dpas_vs_onednn] correctness vs CPU dequant+matmul (worst over M):");
    println!("    cosine-sim = {worst_cos:.6}  max-rel-err = {worst_rel:.3e}");
    println!("    worst cos vs oneDNN = {worst_cos_vs_onednn:.6}");
    println!("    GEMM-numeric bar: cos >= 0.9999 OR max-rel < 1e-2");

    // Correctness gate (GEMM-numeric bar; NOT bit-exact — DPAS f32-accumulate
    // vs oneDNN/CPU may differ in low bits). Also require close parity vs the
    // legacy oneDNN path this replaces (MoE-affecting change).
    assert!(
        worst_cos >= 0.9999 || worst_rel < 1e-2,
        "DPAS Q8_0 GEMM failed GEMM-numeric bar vs CPU: cos={worst_cos:.6} max_rel={worst_rel:.3e}"
    );
    assert!(
        worst_cos_vs_onednn >= 0.9999,
        "DPAS Q8_0 GEMM diverges from legacy oneDNN Q8_0: cos={worst_cos_vs_onednn:.6}"
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
