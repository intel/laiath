// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! R98 (Gemma4 prefill TTFT, Round 6) — Q5_1 DOWN head-to-head ULT.
//!
//! Make-or-break question: does the weight-stationary in-register-dequant DPAS
//! GEMM (`laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_lgrf`) BEAT the
//! vendor-tuned oneDNN dequant-to-bf16-scratch + brgemm path
//! (`laiath_onednn_moe_expert_q5_1_bf16io`) at the Gemma4 MoE DOWN prefill
//! regime (M ≈ 16-256 tokens/expert)?
//!
//! Shape: Gemma4 MoE DOWN — N = hidden = 2816, K = intermediate = 704, single
//! expert, M ∈ {16, 64, 128, 256}. NOTE this is TRANSPOSED vs gate/up
//! (N=704, K=2816). Q5_1 block = 32 elems → bpr = 704/32 = 22.
//!
//! BOTH kernels consume the IDENTICAL per-expert Q5_1 SOA layout (d/m/qh/qs)
//! that the production oneDNN path consumes via dequant_q5_1_to_bf16
//! (prefill_gemm_quant.cpp). The WS-DPAS kernel dequants in-register; the oneDNN
//! path dequants to an N*K*2 bf16 DRAM scratch first.
//!
//! Buffer sweep (MANDATORY per the trace skill): each Q5_1 weight buffer holds
//! E_PER_BUF experts so it exceeds the LNL Arc 140V L2/L3 working set; NBUF=4
//! distinct buffers are rotated per iter AND the read eid is rotated per iter so
//! consecutive launches touch cold memory. This defeats the L3-fake-BW trap.
//!
//! Run:
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q5_1_dpas_vs_onednn_gemm_ult -- --ignored --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_lgrf;
use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::onednn::laiath_onednn_moe_expert_q5_1_bf16io;
use std::time::Instant;

const QK5_1: usize = 32;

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

// ---- Q5_1 SOA fixture (matches dequant_q5_1_to_bf16 / Q5_1SoaExperts) ----
//
// Per stream, contiguous over experts, layout [N, bpr]:
//   d/m : n_experts * N * bpr fp16 (u16 LE) — scale / min
//   qh  : n_experts * N * bpr * 4 bytes     — high-bit bitmap (1 bit/elem)
//   qs  : n_experts * N * bpr * 16 bytes    — low nibbles (lo=elem b, hi=elem b+16)
//
// d/m chosen in a plausible, numerically-sane fp16 range so dequanted weights
// are O(0.1) and the GEMM output stays in a sane bf16 range.
fn make_q5_1_soa(
    n_experts: usize, n: usize, k: usize, seed_base: u64,
) -> (Vec<u16>, Vec<u16>, Vec<u8>, Vec<u8>) {
    assert_eq!(k % QK5_1, 0);
    let bpr = k / QK5_1;
    let n_blk = n_experts * n * bpr;
    let mut d = Vec::<u16>::with_capacity(n_blk);
    let mut m = Vec::<u16>::with_capacity(n_blk);
    let mut qh = Vec::<u8>::with_capacity(n_blk * 4);
    let mut qs = Vec::<u8>::with_capacity(n_blk * 16);
    let mut s = seed_base;
    for _ in 0..n_blk {
        // d ~ 0.001 .. 0.05 ; m ~ -0.05 .. +0.05 (small, like real Q5_1 down)
        let dv = 0.001f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.05;
        let mv = -0.05f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.10;
        d.push(half::f16::from_f32(dv).to_bits());
        m.push(half::f16::from_f32(mv).to_bits());
        for _ in 0..4 { qh.push((lcg(&mut s) >> 33) as u8); }
        for _ in 0..16 { qs.push((lcg(&mut s) >> 33) as u8); }
    }
    (d, m, qh, qs)
}

/// CPU reference: dequant Q5_1 SOA for ONE expert (eid) then matmul
/// out[mrow, n] = sum_k input[mrow, k] * W[n, k]  (W row-major [N, K], bf16 in).
/// Mirrors dequant_q5_1_to_bf16 math exactly:
///   q5[i] = lo_or_hi_nibble | (qh_bit_i << 4),  w[i] = q5[i] * d + m.
#[allow(clippy::too_many_arguments)]
fn cpu_q5_1_gemm_ref(
    d: &[u16], m: &[u16], qh: &[u8], qs: &[u8],
    eid: usize, input_bf16: &[u16],
    mrows: usize, n: usize, k: usize,
) -> Vec<f32> {
    let bpr = k / QK5_1;
    let input: Vec<f32> = input_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
    let exp_blk_base = eid * n * bpr;
    let mut out = vec![0f32; mrows * n];
    for row in 0..n {
        let row_blk_base = exp_blk_base + row * bpr;
        for b in 0..bpr {
            let blk = row_blk_base + b;
            let dv = f16_to_f32(d[blk]);
            let mv = f16_to_f32(m[blk]);
            let qh_p = &qh[blk * 4..blk * 4 + 4];
            let qs_p = &qs[blk * 16..blk * 16 + 16];
            let qh_u32 = (qh_p[0] as u32)
                | ((qh_p[1] as u32) << 8)
                | ((qh_p[2] as u32) << 16)
                | ((qh_p[3] as u32) << 24);
            let col = b * QK5_1;
            for j in 0..16usize {
                let lo_n = (qs_p[j] & 0x0F) as i32;
                let hi_n = ((qs_p[j] >> 4) & 0x0F) as i32;
                let lo_bit = ((qh_u32 >> j) & 0x01) as i32;
                let hi_bit = ((qh_u32 >> (j + 16)) & 0x01) as i32;
                let q5_lo = (lo_n | (lo_bit << 4)) as f32;
                let q5_hi = (hi_n | (hi_bit << 4)) as f32;
                let w_lo = q5_lo * dv + mv;
                let w_hi = q5_hi * dv + mv;
                let kl = col + j;       // elem j
                let kh = col + j + 16;  // elem j+16
                for mrow in 0..mrows {
                    out[mrow * n + row] += w_lo * input[mrow * k + kl];
                    out[mrow * n + row] += w_hi * input[mrow * k + kh];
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
    d: laiath_kernels::gpu::DeviceBuffer<u16>,
    m: laiath_kernels::gpu::DeviceBuffer<u16>,
    qh: laiath_kernels::gpu::DeviceBuffer<u8>,
    qs: laiath_kernels::gpu::DeviceBuffer<u8>,
    // host copy of buf 0 for the CPU/oneDNN parity check
    host: Option<(Vec<u16>, Vec<u16>, Vec<u8>, Vec<u8>)>,
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "GPU head-to-head ULT; run on demand via --ignored. Not test-suite gated."]
fn q5_1_dpas_vs_onednn_gemm() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[q5_1_dpas_vs_onednn] device: {}", gpu.device_name());

    // Gemma4 MoE DOWN shape (TRANSPOSED vs gate/up).
    let n = 2816usize; // hidden (output rows)
    let k = 704usize; //  intermediate (contraction)
    let bpr = k / QK5_1; // 22
    assert_eq!(bpr, 22, "Gemma4 Q5_1 down bpr must be 22");

    // Bytes per expert (packed Q5_1 SOA): d+m (fp16) + qh(4) + qs(16) per block.
    let blocks_per_expert = n * bpr;
    let bytes_per_expert =
        blocks_per_expert * (2 /*d*/ + 2 /*m*/ + 4 /*qh*/ + 16 /*qs*/); // ≈ 1.49 MB
    // Size each sweep buffer well over the LNL Arc 140V cache working set.
    let e_per_buf = 72usize; // ≈ 107 MB / buffer
    let total_experts = e_per_buf * NBUF;
    eprintln!(
        "[q5_1_dpas_vs_onednn] N={n} K={k} bpr={bpr} bytes/expert={:.2}MB \
         E_PER_BUF={e_per_buf} ({:.0}MB/buf) NBUF={NBUF} total weight={:.0}MB",
        bytes_per_expert as f64 / 1e6,
        (e_per_buf * bytes_per_expert) as f64 / 1e6,
        (total_experts * bytes_per_expert) as f64 / 1e6,
    );

    // Build NBUF weight buffers, each holding E_PER_BUF experts (> cache).
    let mut bufs: Vec<Bufs> = Vec::with_capacity(NBUF);
    for bi in 0..NBUF {
        let (hd, hm, hqh, hqs) =
            make_q5_1_soa(e_per_buf, n, k, 0xB100 + (bi as u64) * 0x9E3779B1);
        let d_d = gpu.alloc::<u16>(hd.len()).unwrap(); d_d.copy_from_host(&hd).unwrap();
        let d_m = gpu.alloc::<u16>(hm.len()).unwrap(); d_m.copy_from_host(&hm).unwrap();
        let d_qh = gpu.alloc::<u8>(hqh.len()).unwrap(); d_qh.copy_from_host(&hqh).unwrap();
        let d_qs = gpu.alloc::<u8>(hqs.len()).unwrap(); d_qs.copy_from_host(&hqs).unwrap();
        let host = if bi == 0 { Some((hd, hm, hqh, hqs)) } else { None };
        bufs.push(Bufs { d: d_d, m: d_m, qh: d_qh, qs: d_qs, host });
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
    println!("==== Q5_1 WEIGHT-STATIONARY DPAS GEMM  vs  oneDNN  (Gemma4 MoE DOWN) ====");
    println!("    shape N={n} K={k} (TRANSPOSED vs gate/up), single expert, bf16 I/O");
    println!("    buffer sweep: {NBUF} bufs × {e_per_buf} experts (>{:.0}MB each)",
        (e_per_buf * bytes_per_expert) as f64 / 1e6);
    println!("    WARMUP={WARMUP} ITERS={ITERS} (median reported)");
    println!();
    println!("  {:>4}  {:>11}  {:>13}  {:>9}  {:>10}   {:>9}  {:>9}",
        "M", "WS-Q5_1 us", "oneDNN-Q5_1 us", "speedup", "WS GB/s",
        "WS-cos", "WS-maxrel");
    println!("  ----  -----------  -------------  ---------  ----------   ---------  ---------");

    let mut worst_cos = 1.0f64;
    let mut worst_rel = 0.0f32;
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
        let (hd, hm, hqh, hqs) = bufs[0].host.as_ref().unwrap();
        let cpu_ref = cpu_q5_1_gemm_ref(hd, hm, hqh, hqs, 0, &input_bf16[..mm * k], mm, n, k);

        // WS (weight-stationary) launch (buf 0, eid 0) — kernel under test.
        let rc_ws = unsafe {
            laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_lgrf(
                chunk_bufs[0].as_ptr(), 1,
                bufs[0].d.as_ptr() as *const u8, bufs[0].m.as_ptr() as *const u8,
                bufs[0].qh.as_ptr(), bufs[0].qs.as_ptr(),
                d_in.as_ptr(), d_out_ws.as_mut_ptr(),
                n as i32, k as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc_ws, 0, "WS Q5_1 kernel rc != 0 at M={mm}");
        let mut out_ws = vec![0u16; mm * n];
        d_out_ws.copy_to_host(&mut out_ws[..]).unwrap();
        let out_ws_f: Vec<f32> = out_ws.iter().map(|&b| bf16_to_f32(b)).collect();

        // oneDNN launch (buf 0, eid 0). Weight pointers offset to expert 0 (=base).
        let rc_o = unsafe {
            laiath_onednn_moe_expert_q5_1_bf16io(
                bufs[0].d.as_ptr(), bufs[0].m.as_ptr(),
                bufs[0].qh.as_ptr(), bufs[0].qs.as_ptr(),
                d_in.as_ptr(), d_out_onednn.as_mut_ptr(),
                mm as i32, n as i32, k as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc_o, 0, "oneDNN Q5_1 kernel rc != 0 at M={mm}");
        let mut out_onednn = vec![0u16; mm * n];
        d_out_onednn.copy_to_host(&mut out_onednn[..]).unwrap();
        let out_onednn_f: Vec<f32> = out_onednn.iter().map(|&b| bf16_to_f32(b)).collect();

        // Correctness is measured on the WS kernel (under test) vs CPU + vs oneDNN.
        let acc_cpu = acc_stats(&out_ws_f, &cpu_ref);
        let acc_vs_onednn = acc_stats(&out_ws_f, &out_onednn_f);
        if acc_cpu.cos < worst_cos { worst_cos = acc_cpu.cos; }
        if acc_cpu.max_rel > worst_rel { worst_rel = acc_cpu.max_rel; }

        // ---- perf: WS / weight-stationary (rotate buf AND eid per iter) ----
        let mut rot_ws = 0usize;
        let us_ws = bench_us(&gpu, |bi| {
            let eid = rot_ws % e_per_buf;
            rot_ws += 1;
            let _ = unsafe {
                laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_lgrf(
                    chunk_bufs[eid].as_ptr(), 1,
                    bufs[bi].d.as_ptr() as *const u8, bufs[bi].m.as_ptr() as *const u8,
                    bufs[bi].qh.as_ptr(), bufs[bi].qs.as_ptr(),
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
            let d_off = eid * blocks_per_expert;     // u16 elems
            let qh_off = eid * blocks_per_expert * 4; // bytes
            let qs_off = eid * blocks_per_expert * 16; // bytes
            let _ = unsafe {
                laiath_onednn_moe_expert_q5_1_bf16io(
                    bufs[bi].d.as_ptr().add(d_off),
                    bufs[bi].m.as_ptr().add(d_off),
                    bufs[bi].qh.as_ptr().add(qh_off),
                    bufs[bi].qs.as_ptr().add(qs_off),
                    d_in.as_ptr(), d_out_onednn.as_mut_ptr(),
                    mm as i32, n as i32, k as i32,
                )
            };
        });

        // ---- effective bytes / BW ----
        let act_in = mm * k * 2;
        let act_out = mm * n * 2;
        // WS reads packed Q5_1 once + activation + output. NO bf16 scratch.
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
    println!("[q5_1_dpas_vs_onednn] WS flatness: us(M=256)/us(M=16) = {m_scale:.2}x \
              (16× the M; near-1× ⟹ dequant amortized, NOT linear-in-M)");

    println!();
    println!("[q5_1_dpas_vs_onednn] correctness vs CPU dequant+matmul (worst over M):");
    println!("    cosine-sim = {worst_cos:.6}  max-rel-err = {worst_rel:.3e}");
    println!("    GEMM-numeric bar: cos >= 0.9999 OR max-rel < 1e-2");

    // Correctness gate (GEMM-numeric bar; NOT bit-exact — DPAS f32-accumulate
    // vs oneDNN/CPU may differ in low bits).
    assert!(
        worst_cos >= 0.9999 || worst_rel < 1e-2,
        "DPAS Q5_1 GEMM failed GEMM-numeric bar: cos={worst_cos:.6} max_rel={worst_rel:.3e}"
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
