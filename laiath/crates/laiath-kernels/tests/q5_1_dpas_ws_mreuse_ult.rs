// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! R98 Lever A — Q5_1 DOWN weight-reuse (in-thread M-loop) head-to-head ULT.
//!
//! Make-or-break question: does raising the WS-DPAS per-chunk M cap past 256 via
//! an in-thread m-block loop (`..._ws_mreuse_lgrf`, cap 1024) actually cut the
//! per-chunk global weight RE-READ that the M=256-capped WS kernel
//! (`..._ws_lgrf`) pays when an expert's nt>256 is host-split into ceil(nt/256)
//! chunks — WITHOUT losing occupancy / spilling registers?
//!
//! Comparison at each M (a single expert's token count):
//!   OLD (ws)     : chunks of 256  → ceil(M/256) chunks, each re-reads weights.
//!   NEW (mreuse) : chunks of 1024 → ceil(M/1024) chunks (m-block loop inside).
//! So OLD does ceil(M/256)/ceil(M/1024)× more GLOBAL weight reads than NEW.
//!
//! Shape: Gemma4 MoE DOWN — N = hidden = 2816, K = intermediate = 704, single
//! expert, M ∈ {256, 512, 1024, 2048}. Q5_1 block=32 → bpr = 704/32 = 22.
//!
//! Buffer sweep (MANDATORY per the trace skill): NBUF=4 distinct weight buffers
//! each holding E_PER_BUF experts (> LNL Arc 140V L2/L3 working set); rotate buf
//! AND eid per iter so consecutive launches touch cold weight memory (defeats the
//! L3-fake-BW trap — the whole point is to measure real DRAM weight traffic).
//!
//! Run:
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q5_1_dpas_ws_mreuse_ult -- --ignored --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_lgrf;
use laiath_kernels::dequant::laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_mreuse_lgrf;
use laiath_kernels::gpu::GpuDevice;
use std::time::Instant;

const QK5_1: usize = 32;
const WS_CAP: usize = 256;       // old kernel per-chunk M cap
const MREUSE_CAP: usize = 1024;  // new kernel per-chunk M cap (M_BLOCKS=4)

const WARMUP: usize = 20;
const ITERS: usize = 100;
const NBUF: usize = 4;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *s
}
fn f16_to_f32(b: u16) -> f32 { half::f16::from_bits(b).to_f32() }
fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }
fn bf16_to_f32(b: u16) -> f32 { half::bf16::from_bits(b).to_f32() }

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
        let dv = 0.001f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.05;
        let mv = -0.05f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.10;
        d.push(half::f16::from_f32(dv).to_bits());
        m.push(half::f16::from_f32(mv).to_bits());
        for _ in 0..4 { qh.push((lcg(&mut s) >> 33) as u8); }
        for _ in 0..16 { qs.push((lcg(&mut s) >> 33) as u8); }
    }
    (d, m, qh, qs)
}

/// CPU reference: dequant Q5_1 SOA for ONE expert then matmul.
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
                let kl = col + j;
                let kh = col + j + 16;
                for mrow in 0..mrows {
                    out[mrow * n + row] += w_lo * input[mrow * k + kl];
                    out[mrow * n + row] += w_hi * input[mrow * k + kh];
                }
            }
        }
    }
    out
}

fn cos_maxrel(a: &[f32], b: &[f32]) -> (f64, f32) {
    let mut dot = 0f64; let mut na = 0f64; let mut nb = 0f64;
    let mut max_rel = 0f32;
    for i in 0..a.len() {
        let (x, y) = (a[i] as f64, b[i] as f64);
        dot += x * y; na += x * x; nb += y * y;
        let rel = (a[i] - b[i]).abs() / b[i].abs().max(1e-6);
        if rel > max_rel { max_rel = rel; }
    }
    (dot / (na.sqrt() * nb.sqrt() + 1e-30), max_rel)
}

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
    host: Option<(Vec<u16>, Vec<u16>, Vec<u8>, Vec<u8>)>,
}

// Build a flat [eid,t0,nt] chunk descriptor splitting `mm` rows at `cap`.
fn split_chunks(eid: i32, mm: usize, cap: usize) -> Vec<i32> {
    let mut v = Vec::new();
    let mut off = 0usize;
    while off < mm {
        let this = (mm - off).min(cap);
        v.push(eid);
        v.push(off as i32);
        v.push(this as i32);
        off += this;
    }
    v
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "GPU head-to-head ULT; run on demand via --ignored. Not test-suite gated."]
fn q5_1_dpas_ws_mreuse() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[q5_1_ws_mreuse] device: {}", gpu.device_name());

    let n = 2816usize; // hidden (output rows)
    let k = 704usize;  // intermediate (contraction)
    let bpr = k / QK5_1; // 22
    assert_eq!(bpr, 22, "Gemma4 Q5_1 down bpr must be 22");

    let blocks_per_expert = n * bpr;
    let bytes_per_expert = blocks_per_expert * (2 + 2 + 4 + 16); // ≈ 1.49 MB
    let e_per_buf = 72usize; // ≈ 107 MB / buffer (> L2/L3)
    let total_experts = e_per_buf * NBUF;
    eprintln!(
        "[q5_1_ws_mreuse] N={n} K={k} bpr={bpr} bytes/expert={:.2}MB \
         E_PER_BUF={e_per_buf} ({:.0}MB/buf) NBUF={NBUF} total weight={:.0}MB",
        bytes_per_expert as f64 / 1e6,
        (e_per_buf * bytes_per_expert) as f64 / 1e6,
        (total_experts * bytes_per_expert) as f64 / 1e6,
    );

    let mut bufs: Vec<Bufs> = Vec::with_capacity(NBUF);
    for bi in 0..NBUF {
        let (hd, hm, hqh, hqs) =
            make_q5_1_soa(e_per_buf, n, k, 0xB1A0 + (bi as u64) * 0x9E3779B1);
        let d_d = gpu.alloc::<u16>(hd.len()).unwrap(); d_d.copy_from_host(&hd).unwrap();
        let d_m = gpu.alloc::<u16>(hm.len()).unwrap(); d_m.copy_from_host(&hm).unwrap();
        let d_qh = gpu.alloc::<u8>(hqh.len()).unwrap(); d_qh.copy_from_host(&hqh).unwrap();
        let d_qs = gpu.alloc::<u8>(hqs.len()).unwrap(); d_qs.copy_from_host(&hqs).unwrap();
        let host = if bi == 0 { Some((hd, hm, hqh, hqs)) } else { None };
        bufs.push(Bufs { d: d_d, m: d_m, qh: d_qh, qs: d_qs, host });
    }

    let m_list = [256usize, 512, 1024, 2048];
    let m_max = *m_list.iter().max().unwrap();

    let input_bf16: Vec<u16> = (0..m_max * k)
        .map(|i| f32_to_bf16(((i as f32) * 0.0007).sin() * 0.5))
        .collect();
    let d_in = gpu.alloc::<u16>(input_bf16.len()).unwrap();
    d_in.copy_from_host(&input_bf16).unwrap();

    let d_out_new = gpu.alloc::<u16>(m_max * n).unwrap();
    let d_out_old = gpu.alloc::<u16>(m_max * n).unwrap();

    println!();
    println!("==== Q5_1 WS M-REUSE (cap {MREUSE_CAP}) vs WS (cap {WS_CAP})  [Gemma4 MoE DOWN] ====");
    println!("    shape N={n} K={k}, single expert, bf16 I/O");
    println!("    buffer sweep: {NBUF} bufs × {e_per_buf} experts (>{:.0}MB each)",
        (e_per_buf * bytes_per_expert) as f64 / 1e6);
    println!("    WARMUP={WARMUP} ITERS={ITERS} (median reported)");
    println!();
    println!("  {:>5}  {:>7} {:>7}  {:>10} {:>10}  {:>8}  {:>10} {:>10}  {:>9} {:>9}",
        "M", "old ch", "new ch", "OLD us", "NEW us", "speedup",
        "OLD Wgt-MB", "NEW Wgt-MB", "new-cos", "new-maxrel");
    println!("  -----  ------- -------  ---------- ----------  --------  ---------- ----------  --------- ----------");

    let mut worst_cos = 1.0f64;
    let mut worst_rel = 0.0f32;
    let mut all_bit_identical_le256 = true;

    for &mm in &m_list {
        let n_old = mm.div_ceil(WS_CAP);
        let n_new = mm.div_ceil(MREUSE_CAP);

        // Per-eid chunk descriptors (rotated with eid at bench time).
        let mut old_chunks: Vec<laiath_kernels::gpu::DeviceBuffer<i32>> = Vec::new();
        let mut new_chunks: Vec<laiath_kernels::gpu::DeviceBuffer<i32>> = Vec::new();
        for e in 0..e_per_buf {
            let oc = split_chunks(e as i32, mm, WS_CAP);
            let nc = split_chunks(e as i32, mm, MREUSE_CAP);
            let ob = gpu.alloc::<i32>(oc.len()).unwrap(); ob.copy_from_host(&oc).unwrap();
            let nb = gpu.alloc::<i32>(nc.len()).unwrap(); nb.copy_from_host(&nc).unwrap();
            old_chunks.push(ob);
            new_chunks.push(nb);
        }

        // ---- correctness: NEW vs CPU ref (buf0/eid0); NEW vs OLD byte-compare ----
        let (hd, hm, hqh, hqs) = bufs[0].host.as_ref().unwrap();
        let cpu_ref = cpu_q5_1_gemm_ref(hd, hm, hqh, hqs, 0, &input_bf16[..mm * k], mm, n, k);

        let rc_new = unsafe {
            laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_mreuse_lgrf(
                new_chunks[0].as_ptr(), n_new as i32,
                bufs[0].d.as_ptr() as *const u8, bufs[0].m.as_ptr() as *const u8,
                bufs[0].qh.as_ptr(), bufs[0].qs.as_ptr(),
                d_in.as_ptr(), d_out_new.as_mut_ptr(),
                n as i32, k as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc_new, 0, "mreuse Q5_1 kernel rc != 0 at M={mm}");
        let mut out_new = vec![0u16; mm * n];
        d_out_new.copy_to_host(&mut out_new[..]).unwrap();
        let out_new_f: Vec<f32> = out_new.iter().map(|&b| bf16_to_f32(b)).collect();

        let rc_old = unsafe {
            laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_lgrf(
                old_chunks[0].as_ptr(), n_old as i32,
                bufs[0].d.as_ptr() as *const u8, bufs[0].m.as_ptr() as *const u8,
                bufs[0].qh.as_ptr(), bufs[0].qs.as_ptr(),
                d_in.as_ptr(), d_out_old.as_mut_ptr(),
                n as i32, k as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc_old, 0, "ws Q5_1 kernel rc != 0 at M={mm}");
        let mut out_old = vec![0u16; mm * n];
        d_out_old.copy_to_host(&mut out_old[..]).unwrap();

        let (cos, maxrel) = cos_maxrel(&out_new_f, &cpu_ref);
        if cos < worst_cos { worst_cos = cos; }
        if maxrel > worst_rel { worst_rel = maxrel; }

        // NEW must be BIT-IDENTICAL to OLD (per-row DPAS order is designed
        // identical; the m-block loop only adds independent rows).
        let ndiff = out_new.iter().zip(out_old.iter()).filter(|(a, b)| a != b).count();
        if ndiff != 0 { all_bit_identical_le256 = false; }

        // ---- perf: NEW (rotate buf AND eid). The eid is carried in the chunk
        // descriptor (kernel advances the weight base by eid*stride internally),
        // so pass the BASE weight pointers — do NOT also offset them. ----
        let mut rot = 0usize;
        let us_new = bench_us(&gpu, |bi| {
            let eid = rot % e_per_buf; rot += 1;
            let _ = unsafe {
                laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_mreuse_lgrf(
                    new_chunks[eid].as_ptr(), n_new as i32,
                    bufs[bi].d.as_ptr() as *const u8,
                    bufs[bi].m.as_ptr() as *const u8,
                    bufs[bi].qh.as_ptr(),
                    bufs[bi].qs.as_ptr(),
                    d_in.as_ptr(), d_out_new.as_mut_ptr(),
                    n as i32, k as i32,
                )
            };
        });

        // ---- perf: OLD (eid in descriptor, base pointers) ----
        let mut rot2 = 0usize;
        let us_old = bench_us(&gpu, |bi| {
            let eid = rot2 % e_per_buf; rot2 += 1;
            let _ = unsafe {
                laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_lgrf(
                    old_chunks[eid].as_ptr(), n_old as i32,
                    bufs[bi].d.as_ptr() as *const u8,
                    bufs[bi].m.as_ptr() as *const u8,
                    bufs[bi].qh.as_ptr(),
                    bufs[bi].qs.as_ptr(),
                    d_in.as_ptr(), d_out_old.as_mut_ptr(),
                    n as i32, k as i32,
                )
            };
        });

        // Global weight bytes read = (#chunks) × bytes_per_expert (each chunk's
        // WGs cooperatively read the full expert weight from global once).
        let old_wgt_mb = (n_old * bytes_per_expert) as f64 / 1e6;
        let new_wgt_mb = (n_new * bytes_per_expert) as f64 / 1e6;
        let speedup = us_old / us_new;

        println!(
            "  {mm:>5}  {n_old:>7} {n_new:>7}  {us_old:>10.2} {us_new:>10.2}  {speedup:>7.2}x  \
             {old_wgt_mb:>10.2} {new_wgt_mb:>10.2}  {cos:>9.6} {maxrel:>10.2e}   diff={ndiff}"
        );
    }

    println!();
    println!("[q5_1_ws_mreuse] correctness: worst cos={worst_cos:.6} worst max-rel={worst_rel:.3e}");
    println!("    bar: cos>=0.9999 OR max-rel<1e-2 (vs CPU) AND NEW bit-identical to OLD");

    assert!(all_bit_identical_le256,
        "mreuse output NOT bit-identical to WS kernel — per-row numerics diverged");
    assert!(worst_cos >= 0.9999 || worst_rel < 1e-2,
        "mreuse Q5_1 failed GEMM-numeric bar: cos={worst_cos:.6} max_rel={worst_rel:.3e}");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
