// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-PF1K ULT: Q3_K AOS in-register-dequant DPAS grouped GEMM (MoE prefill).
//!
//!   laiath_esimd_dpas_ggemm_q3k_aos_gate_up_swiglu_lgrf   (gate+up+SwiGLU)
//!   laiath_esimd_dpas_ggemm_q3k_aos_down_lgrf             (down)
//!   Source: sycl/esimd_dpas_ggemm_q3k_lgrf.cpp (LGRF satellite DLL).
//!
//! U1: f64 CPU oracle (ggml dequantize_row_q3_K, aux-word scale unpack, copied
//!     from moe_kq_aos_harness.rs `deq_q3k_block`), 160 experts, ragged rows per
//!     expert from {0, 1, 7, 49, 205, 2048}; gate: global cos >= 0.9999 AND
//!     per-output-row min cos >= 0.999 (worst row/expert and max-rel printed).
//! U2: R2R bit-identical, 4 runs per kernel, output buffer never re-zeroed.
//! Timing (opt-in, LAIATH_PF1K_TIMING=1): per-call time at prefill chunks of
//!     512 and 2048 tokens (x16 routed rows) vs today's path (32-token groups of
//!     kq_aos_m gate_up + perbatch down).
//!
//! Run:
//!   cargo test -p laiath-kernels --release --features sycl \
//!     --test moe_q3k_dpas_ggemm_ult -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::dequant as dq;
use laiath_kernels::gpu::GpuDevice;

const QK_K: usize = 256;
const Q3K_BLK: usize = 110;
const DT_Q3K: i32 = 11;
const HIDDEN: usize = 2048;
const FFN: usize = 512;
const N_EXP: usize = 160;
const N_USED: usize = 16;
const COS_GLOBAL: f64 = 0.9999;
const COS_ROW: f64 = 0.999;

fn f16_to_f32(bits: u16) -> f32 { half::f16::from_bits(bits).to_f32() }
fn f32_to_f16(x: f32) -> u16 { half::f16::from_f32(x).to_bits() }
fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}
fn bf16_to_f32(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}
fn rnd_byte(s: &mut u64) -> u8 { (lcg(s) >> 33) as u8 }
fn rnd_unit(s: &mut u64) -> f32 { ((lcg(s) >> 40) as f32) / ((1u64 << 24) as f32) }

/// Q3_K AOS expert tensor [n_experts][nrows][ncols/256 blocks], random qs/scales.
fn make_weights(n_experts: usize, nrows: usize, ncols: usize, seed: u64) -> Vec<u8> {
    let n_blk = n_experts * nrows * (ncols / QK_K);
    let mut out = Vec::with_capacity(n_blk * Q3K_BLK);
    let mut s = seed;
    for _ in 0..n_blk {
        for _ in 0..108 { out.push(rnd_byte(&mut s)); }
        let d = 0.0005 + rnd_unit(&mut s) * 0.002;
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
    }
    out
}

fn make_input_bf16(n: usize, seed: u64) -> Vec<u16> {
    let mut s = seed;
    (0..n).map(|_| f32_to_bf16(rnd_unit(&mut s) * 2.0 - 1.0)).collect()
}

// ---------------- CPU oracle (ggml dequantize_row_q3_K) ----------------
fn deq_q3k_block(src: &[u8], y: &mut [f32]) {
    let hm = &src[0..32];
    let qs = &src[32..96];
    let mut aux = [0u32; 4];
    for i in 0..3 {
        aux[i] = u32::from_le_bytes([src[96 + 4 * i], src[97 + 4 * i], src[98 + 4 * i], src[99 + 4 * i]]);
    }
    let (km1, km2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    aux[0] = (aux[0] & km2) | ((tmp & km1) << 4);
    aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
    let mut scales = [0i32; 16];
    for i in 0..16 { scales[i] = ((aux[i / 4] >> (8 * (i % 4))) & 0xFF) as i8 as i32 - 32; }
    let d = f16_to_f32(u16::from_le_bytes([src[108], src[109]]));
    let mut m: u8 = 1;
    let mut is = 0usize;
    let mut yi = 0usize;
    for n in 0..2 {
        let q = &qs[32 * n..32 * n + 32];
        let mut shift = 0;
        for _j in 0..4 {
            let dl = d * scales[is] as f32; is += 1;
            for l in 0..16 {
                let v = ((q[l] >> shift) & 3) as i32 - if hm[l] & m != 0 { 0 } else { 4 };
                y[yi] = dl * v as f32; yi += 1;
            }
            let dl = d * scales[is] as f32; is += 1;
            for l in 0..16 {
                let v = ((q[l + 16] >> shift) & 3) as i32 - if hm[l + 16] & m != 0 { 0 } else { 4 };
                y[yi] = dl * v as f32; yi += 1;
            }
            shift += 2;
            m <<= 1;
        }
    }
}

/// Dequantized expert matrix [nrows][ncols] as f64.
fn deq_expert(w: &[u8], e: usize, nrows: usize, ncols: usize) -> Vec<f64> {
    let bpr = ncols / QK_K;
    let mut y = vec![0f32; ncols];
    let mut out = Vec::with_capacity(nrows * ncols);
    for r in 0..nrows {
        let base = (e * nrows + r) * bpr * Q3K_BLK;
        for b in 0..bpr {
            deq_q3k_block(&w[base + b * Q3K_BLK..base + (b + 1) * Q3K_BLK], &mut y[b * QK_K..(b + 1) * QK_K]);
        }
        out.extend(y.iter().map(|v| *v as f64));
    }
    out
}

fn silu(x: f64) -> f64 { x / (1.0 + (-x).exp()) }

fn cosine(a: &[f32], b: &[f64]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let x = *x as f64;
        ab += x * y; aa += x * x; bb += y * y;
    }
    if aa == 0.0 && bb == 0.0 { return 1.0; }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
}

fn h2d<T: Copy>(gpu: &GpuDevice, h: &[T]) -> laiath_kernels::gpu::DeviceBuffer<T> {
    let d = gpu.alloc::<T>(h.len()).unwrap();
    d.copy_from_host(h).unwrap();
    d
}

/// U1 ragged row map: 160 experts, counts from {0, 1, 7, 49, 205, 2048}.
fn ragged_counts() -> Vec<usize> {
    (0..N_EXP)
        .map(|e| {
            if e == N_EXP - 1 { 2048 }                  // far end of the pool, 8 M passes
            else if e % 40 == 3 { 205 }                 // partial pass, last thread nv=13
            else if e % 40 == 21 { 49 }                 // thread 1 nv=17 (second b_tile partial)
            else { [0usize, 1, 7, 0, 1][e % 5] }
        })
        .collect()
}

fn offsets(counts: &[usize]) -> Vec<i32> {
    let mut off = vec![0i32; counts.len() + 1];
    for (e, c) in counts.iter().enumerate() { off[e + 1] = off[e] + *c as i32; }
    off
}

struct Check { global: f64, worst_cos: f64, worst_row: usize, worst_exp: usize, max_rel: f64, nonfinite: usize }

fn check(name: &str, gpu: &[f32], cpu: &[f64], n: usize, off: &[i32]) -> Check {
    assert_eq!(gpu.len(), cpu.len());
    let nonfinite = gpu.iter().filter(|v| !v.is_finite()).count();
    let global = cosine(gpu, cpu);
    let ref_max = cpu.iter().fold(0f64, |m, v| m.max(v.abs()));
    let max_rel = gpu.iter().zip(cpu).fold(0f64, |m, (a, b)| m.max((*a as f64 - b).abs())) / ref_max.max(1e-30);
    let (mut worst_cos, mut worst_row) = (2f64, 0usize);
    for r in 0..gpu.len() / n {
        let c = cosine(&gpu[r * n..(r + 1) * n], &cpu[r * n..(r + 1) * n]);
        if c < worst_cos { worst_cos = c; worst_row = r; }
    }
    let worst_exp = (0..off.len() - 1).find(|e| (off[*e] as usize) <= worst_row && worst_row < off[e + 1] as usize).unwrap_or(0);
    println!("[{name}] rows={} N={n} global_cos={global:.8} min_row_cos={worst_cos:.8} (row {worst_row}, expert {worst_exp}) \
              max_rel={max_rel:.3e} (|err|max / |ref|max, ref_max={ref_max:.3e}) nonfinite={nonfinite}",
             gpu.len() / n);
    Check { global, worst_cos, worst_row, worst_exp, max_rel, nonfinite }
}

fn assert_check(name: &str, c: &Check) {
    assert_eq!(c.nonfinite, 0, "{name}: non-finite output");
    assert!(c.global >= COS_GLOBAL, "{name}: global cos {} < {COS_GLOBAL}", c.global);
    assert!(c.worst_cos >= COS_ROW, "{name}: row {} (expert {}) cos {} < {COS_ROW} (max_rel {})",
            c.worst_row, c.worst_exp, c.worst_cos, c.max_rel);
}

const CANARY: usize = 256;
const CANARY_BITS: u32 = 0x7FC0_DEAD;

/// Output buffer with CANARY trailing f32 sentinels (OOB-write guard).
fn alloc_canary(gpu: &GpuDevice, n: usize) -> laiath_kernels::gpu::DeviceBuffer<f32> {
    let d = gpu.alloc::<f32>(n + CANARY).unwrap();
    let h = vec![f32::from_bits(CANARY_BITS); n + CANARY];
    d.copy_from_host(&h).unwrap();
    d
}

fn assert_canary(gpu: &GpuDevice, d: &laiath_kernels::gpu::DeviceBuffer<f32>, n: usize, name: &str) {
    gpu.sync();
    let mut h = vec![0f32; n + CANARY];
    d.copy_to_host(&mut h).unwrap();
    assert!(h[n..].iter().all(|v| v.to_bits() == CANARY_BITS), "{name}: write past n_rows*N");
    println!("[{name}] tail canary intact ({CANARY} f32)");
}

fn r2r_bytes_f32(gpu: &GpuDevice, d: &laiath_kernels::gpu::DeviceBuffer<f32>, n: usize) -> Vec<u8> {
    gpu.sync();
    let mut h = vec![0f32; n + CANARY];
    d.copy_to_host(&mut h).unwrap();
    h.iter().flat_map(|v| v.to_le_bytes()).collect()
}

// ---------------- U1 + U2: gate_up + SwiGLU ----------------
fn run_gate_up_u1_u2() {
    let gpu = GpuDevice::init().unwrap();
    let (n, k) = (FFN, HIDDEN);
    let counts = ragged_counts();
    let off = offsets(&counts);
    let n_rows = *off.last().unwrap() as usize;
    let gw = make_weights(N_EXP, n, k, 0x51A1);
    let uw = make_weights(N_EXP, n, k, 0x51A2);
    let xin = make_input_bf16(n_rows * k, 0x51A3);
    let xf: Vec<f64> = xin.iter().map(|b| bf16_to_f32(*b) as f64).collect();
    let stride = (n * (k / QK_K) * Q3K_BLK) as i64;
    let (d_g, d_u, d_off, d_in) = (h2d(&gpu, &gw), h2d(&gpu, &uw), h2d(&gpu, &off), h2d(&gpu, &xin));
    let d_out = alloc_canary(&gpu, n_rows * n);
    let d_outb = gpu.alloc::<u16>(n_rows * n).unwrap();
    let launch = |bf: i32, out: *mut u8| unsafe {
        dq::laiath_esimd_dpas_ggemm_q3k_aos_gate_up_swiglu_lgrf(
            d_g.as_ptr(), d_u.as_ptr(), stride, stride, d_off.as_ptr(), N_EXP as i32,
            d_in.as_ptr(), out, bf, n_rows as i32, n as i32, k as i32)
    };
    assert_eq!(launch(0, d_out.as_mut_ptr() as *mut u8), 0);
    assert_eq!(launch(1, d_outb.as_mut_ptr() as *mut u8), 0);
    gpu.sync();
    assert_canary(&gpu, &d_out, n_rows * n, "gate_up f32");
    let mut out = vec![0f32; n_rows * n + CANARY];
    d_out.copy_to_host(&mut out).unwrap();
    out.truncate(n_rows * n);
    let mut ob = vec![0u16; n_rows * n];
    d_outb.copy_to_host(&mut ob).unwrap();
    let outb: Vec<f32> = ob.iter().map(|b| bf16_to_f32(*b)).collect();

    let t0 = std::time::Instant::now();
    let deq = |e: usize| vec![deq_expert(&gw, e, n, k), deq_expert(&uw, e, n, k)];
    let cpu = oracle_gate_up(&counts, &off, n, k, &xf, &deq);
    println!("[gate_up] oracle {:.1} s, n_rows={n_rows}", t0.elapsed().as_secs_f64());
    let c = check("U1 gate_up f32", &out, &cpu, n, &off);
    assert_check("U1 gate_up f32", &c);
    let c = check("U1 gate_up bf16-out", &outb, &cpu, n, &off);
    assert_check("U1 gate_up bf16-out", &c);

    r2r_util::assert_r2r_bitexact(4, || {
        assert_eq!(launch(0, d_out.as_mut_ptr() as *mut u8), 0);
        r2r_bytes_f32(&gpu, &d_out, n_rows * n)
    });
    r2r_util::assert_r2r_bitexact(4, || {
        assert_eq!(launch(1, d_outb.as_mut_ptr() as *mut u8), 0);
        gpu.sync();
        let mut h = vec![0u16; n_rows * n];
        d_outb.copy_to_host(&mut h).unwrap();
        h.iter().flat_map(|v| v.to_le_bytes()).collect()
    });
    println!("[U2 gate_up] R2R 4/4 bit-exact (f32 and bf16 out)");
}

fn oracle_gate_up(counts: &[usize], off: &[i32], n: usize, k: usize, x: &[f64],
                  deq: &(dyn Fn(usize) -> Vec<Vec<f64>> + Sync)) -> Vec<f64> {
    oracle_rows(counts, off, n, k, x, deq, |mats, xr, row| {
        let (g, u) = (&mats[0], &mats[1]);
        for j in 0..n {
            let gs: f64 = g[j * k..(j + 1) * k].iter().zip(xr).map(|(a, b)| a * b).sum();
            let us: f64 = u[j * k..(j + 1) * k].iter().zip(xr).map(|(a, b)| a * b).sum();
            row[j] = silu(gs) * us;
        }
    })
}

fn oracle_down(counts: &[usize], off: &[i32], n: usize, k: usize, x: &[f64],
               deq: &(dyn Fn(usize) -> Vec<Vec<f64>> + Sync)) -> Vec<f64> {
    oracle_rows(counts, off, n, k, x, deq, |mats, xr, row| {
        let w = &mats[0];
        for j in 0..n {
            row[j] = w[j * k..(j + 1) * k].iter().zip(xr).map(|(a, b)| a * b).sum();
        }
    })
}

/// Per-expert parallel oracle: dequantize each active expert once, then fill its rows.
fn oracle_rows<F: Fn(&[Vec<f64>], &[f64], &mut [f64]) + Sync>(
    counts: &[usize], off: &[i32], n: usize, k: usize, x: &[f64],
    deq: &(dyn Fn(usize) -> Vec<Vec<f64>> + Sync), f: F,
) -> Vec<f64> {
    let n_rows = *off.last().unwrap() as usize;
    let mut out = vec![0f64; n_rows * n];
    // Work items: (expert, row block) so the 2048-row expert spreads over threads.
    const RB: usize = 64;
    let mut items: Vec<(usize, usize, &mut [f64])> = Vec::new();
    {
        let mut rest: &mut [f64] = &mut out;
        for e in 0..counts.len() {
            let mut r = off[e] as usize;
            let r1 = off[e + 1] as usize;
            while r < r1 {
                let nb = RB.min(r1 - r);
                let (mine, tail) = std::mem::take(&mut rest).split_at_mut(nb * n);
                items.push((e, r, mine));
                rest = tail;
                r += nb;
            }
        }
    }
    let mut by_exp: Vec<Vec<(usize, &mut [f64])>> = (0..counts.len()).map(|_| Vec::new()).collect();
    for (e, r, s) in items { by_exp[e].push((r, s)); }
    let mats: Vec<std::sync::OnceLock<Vec<Vec<f64>>>> = (0..counts.len()).map(|_| std::sync::OnceLock::new()).collect();
    let mut flat: Vec<(usize, usize, &mut [f64])> = Vec::new();
    for (e, v) in by_exp.into_iter().enumerate() { for (r, s) in v { flat.push((e, r, s)); } }
    flat.reverse();
    let work = std::sync::Mutex::new(flat);
    let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(16);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let item = work.lock().unwrap().pop();
                let Some((e, r0, dst)) = item else { break };
                let m = mats[e].get_or_init(|| deq(e));
                for (i, row) in dst.chunks_mut(n).enumerate() {
                    f(m, &x[(r0 + i) * k..(r0 + i + 1) * k], row);
                }
            });
        }
    });
    out
}

// ---------------- U1 + U2: down ----------------
fn run_down_u1_u2() {
    let gpu = GpuDevice::init().unwrap();
    let (n, k) = (HIDDEN, FFN);
    let counts = ragged_counts();
    let off = offsets(&counts);
    let n_rows = *off.last().unwrap() as usize;
    let w = make_weights(N_EXP, n, k, 0x52B1);
    let xin = make_input_bf16(n_rows * k, 0x52B2);
    let xf: Vec<f64> = xin.iter().map(|b| bf16_to_f32(*b) as f64).collect();
    let stride = (n * (k / QK_K) * Q3K_BLK) as i64;
    let (d_w, d_off, d_in) = (h2d(&gpu, &w), h2d(&gpu, &off), h2d(&gpu, &xin));
    let d_out = alloc_canary(&gpu, n_rows * n);
    let launch = || unsafe {
        dq::laiath_esimd_dpas_ggemm_q3k_aos_down_lgrf(
            d_w.as_ptr(), stride, d_off.as_ptr(), N_EXP as i32,
            d_in.as_ptr(), d_out.as_mut_ptr(), n_rows as i32, n as i32, k as i32)
    };
    assert_eq!(launch(), 0);
    gpu.sync();
    assert_canary(&gpu, &d_out, n_rows * n, "down");
    let mut out = vec![0f32; n_rows * n + CANARY];
    d_out.copy_to_host(&mut out).unwrap();
    out.truncate(n_rows * n);
    let t0 = std::time::Instant::now();
    let deq = |e: usize| vec![deq_expert(&w, e, n, k)];
    let cpu = oracle_down(&counts, &off, n, k, &xf, &deq);
    println!("[down] oracle {:.1} s, n_rows={n_rows}", t0.elapsed().as_secs_f64());
    let c = check("U1 down", &out, &cpu, n, &off);
    assert_check("U1 down", &c);
    r2r_util::assert_r2r_bitexact(4, || {
        assert_eq!(launch(), 0);
        r2r_bytes_f32(&gpu, &d_out, n_rows * n)
    });
    println!("[U2 down] R2R 4/4 bit-exact");
}

// ---------------- host checks ----------------
fn run_rejects() {
    let gpu = GpuDevice::init().unwrap();
    let w = gpu.alloc::<u8>(4096).unwrap();
    let off = h2d(&gpu, &[0i32, 1]);
    let x = gpu.alloc::<u16>(4096).unwrap();
    let o = gpu.alloc::<f32>(4096).unwrap();
    unsafe {
        // K not a multiple of 512.
        assert_eq!(dq::laiath_esimd_dpas_ggemm_q3k_aos_down_lgrf(
            w.as_ptr(), 0, off.as_ptr(), 1, x.as_ptr(), o.as_mut_ptr(), 1, 32, 256), -4);
        // down N not a multiple of 32.
        assert_eq!(dq::laiath_esimd_dpas_ggemm_q3k_aos_down_lgrf(
            w.as_ptr(), 0, off.as_ptr(), 1, x.as_ptr(), o.as_mut_ptr(), 1, 48, 512), -4);
        // gate_up N not a multiple of 16; misaligned stride.
        assert_eq!(dq::laiath_esimd_dpas_ggemm_q3k_aos_gate_up_swiglu_lgrf(
            w.as_ptr(), w.as_ptr(), 0, 0, off.as_ptr(), 1, x.as_ptr(), o.as_mut_ptr() as *mut u8, 0, 1, 24, 512), -4);
        assert_eq!(dq::laiath_esimd_dpas_ggemm_q3k_aos_gate_up_swiglu_lgrf(
            w.as_ptr(), w.as_ptr(), 2, 2, off.as_ptr(), 1, x.as_ptr(), o.as_mut_ptr() as *mut u8, 0, 1, 16, 512), -4);
        // n_rows == 0 is a no-op.
        assert_eq!(dq::laiath_esimd_dpas_ggemm_q3k_aos_down_lgrf(
            w.as_ptr(), 0, off.as_ptr(), 1, x.as_ptr(), o.as_mut_ptr(), 0, 32, 512), 0);
    }
}

// ---------------- timing (opt-in) ----------------
fn time_chunk(gpu: &GpuDevice, tokens: usize) {
    let iters = 10usize;
    let n_rows = tokens * N_USED;
    // Routing: top-16 distinct random experts per token; sorted row map.
    let mut s = 0x7A11u64 ^ tokens as u64;
    let mut ids = Vec::with_capacity(n_rows);
    for _ in 0..tokens {
        let mut ch: Vec<i32> = Vec::new();
        while ch.len() < N_USED {
            let e = ((lcg(&mut s) >> 33) as usize % N_EXP) as i32;
            if !ch.contains(&e) { ch.push(e); }
        }
        ids.extend(ch);
    }
    let mut counts = vec![0usize; N_EXP];
    for e in &ids { counts[*e as usize] += 1; }
    let off = offsets(&counts);
    let gw = make_weights(N_EXP, FFN, HIDDEN, 1);
    let uw = make_weights(N_EXP, FFN, HIDDEN, 2);
    let dw = make_weights(N_EXP, HIDDEN, FFN, 3);
    let gs = (FFN * (HIDDEN / QK_K) * Q3K_BLK) as i64;
    let ds = (HIDDEN * (FFN / QK_K) * Q3K_BLK) as i64;
    let (d_g, d_u, d_d, d_off, d_ids) = (h2d(gpu, &gw), h2d(gpu, &uw), h2d(gpu, &dw), h2d(gpu, &off), h2d(gpu, &ids));
    let d_xs = h2d(gpu, &make_input_bf16(n_rows * HIDDEN, 9));      // sorted bf16 rows
    let d_h = gpu.alloc::<u16>(n_rows * FFN).unwrap();                // bf16 swiglu
    let d_hf = gpu.alloc::<f32>(n_rows * FFN).unwrap();               // f32 swiglu
    let d_y = gpu.alloc::<f32>(n_rows * HIDDEN).unwrap();
    let xf: Vec<f32> = make_input_bf16(tokens * HIDDEN, 10).iter().map(|b| bf16_to_f32(*b)).collect();
    let d_xf = h2d(gpu, &xf);

    let timeit = |f: &dyn Fn()| -> f64 {
        f(); f(); gpu.sync();
        let t = std::time::Instant::now();
        for _ in 0..iters { f(); }
        gpu.sync();
        t.elapsed().as_secs_f64() * 1e3 / iters as f64
    };
    let gu_f32 = timeit(&|| unsafe {
        assert_eq!(dq::laiath_esimd_dpas_ggemm_q3k_aos_gate_up_swiglu_lgrf(
            d_g.as_ptr(), d_u.as_ptr(), gs, gs, d_off.as_ptr(), N_EXP as i32, d_xs.as_ptr(),
            d_hf.as_mut_ptr() as *mut u8, 0, n_rows as i32, FFN as i32, HIDDEN as i32), 0);
    });
    let gu_bf = timeit(&|| unsafe {
        assert_eq!(dq::laiath_esimd_dpas_ggemm_q3k_aos_gate_up_swiglu_lgrf(
            d_g.as_ptr(), d_u.as_ptr(), gs, gs, d_off.as_ptr(), N_EXP as i32, d_xs.as_ptr(),
            d_h.as_mut_ptr() as *mut u8, 1, n_rows as i32, FFN as i32, HIDDEN as i32), 0);
    });
    let dn = timeit(&|| unsafe {
        assert_eq!(dq::laiath_esimd_dpas_ggemm_q3k_aos_down_lgrf(
            d_d.as_ptr(), ds, d_off.as_ptr(), N_EXP as i32, d_h.as_ptr(), d_y.as_mut_ptr(),
            n_rows as i32, HIDDEN as i32, FFN as i32), 0);
    });
    // Today's path (moe_forward_minicpm5): per 32-token group, kq_aos_m gate_up + perbatch down.
    const CH: usize = 32;
    let d_gu_old = gpu.alloc::<f32>(CH * N_USED * FFN).unwrap();
    let d_dn_old = gpu.alloc::<f32>(CH * N_USED * HIDDEN).unwrap();
    let base_gu = timeit(&|| unsafe {
        for g in 0..tokens / CH {
            assert_eq!(dq::laiath_esimd_moe_gate_up_swiglu_kq_aos_m(
                d_g.as_ptr(), d_u.as_ptr(), d_ids.as_ptr().add(g * CH * N_USED), gs, gs, N_EXP as i32,
                d_xf.as_ptr().add(g * CH * HIDDEN), d_gu_old.as_mut_ptr(),
                FFN as i32, HIDDEN as i32, N_USED as i32, CH as i32, DT_Q3K), 0);
        }
    });
    let base_dn = timeit(&|| unsafe {
        for g in 0..tokens / CH {
            assert_eq!(dq::laiath_esimd_dequant_matvec_kq_aos_batched_perbatch(
                d_d.as_ptr(), d_ids.as_ptr().add(g * CH * N_USED), ds, N_EXP as i32,
                d_gu_old.as_ptr(), d_dn_old.as_mut_ptr(),
                HIDDEN as i32, FFN as i32, (CH * N_USED) as i32, DT_Q3K), 0);
        }
    });
    let active = counts.iter().filter(|c| **c > 0).count();
    let maxc = counts.iter().max().unwrap();
    println!("[timing chunk={tokens}] rows={n_rows} active_experts={active} max_rows/expert={maxc}");
    println!("  new gate_up+swiglu (f32 out) {gu_f32:8.3} ms   (bf16 out) {gu_bf:8.3} ms   down {dn:8.3} ms   total(bf16 gu + down) {:8.3} ms",
             gu_bf + dn);
    println!("  old kq_aos_m gate_up x{}     {base_gu:8.3} ms   perbatch down x{} {base_dn:8.3} ms   total {:8.3} ms   speedup {:.2}x",
             tokens / CH, tokens / CH, base_gu + base_dn, (base_gu + base_dn) / (gu_bf + dn));
    let flop = 2.0 * n_rows as f64 * (2.0 * FFN as f64 * HIDDEN as f64 + HIDDEN as f64 * FFN as f64);
    println!("  new achieved {:.2} TFLOP/s", flop / ((gu_bf + dn) * 1e-3) / 1e12);
}

fn run_timing() {
    if std::env::var("LAIATH_PF1K_TIMING").ok().as_deref() != Some("1") {
        println!("[timing] skipped (set LAIATH_PF1K_TIMING=1)");
        return;
    }
    let gpu = GpuDevice::init().unwrap();
    time_chunk(&gpu, 512);
    time_chunk(&gpu, 2048);
}

macro_rules! pf1k_test {
    ($name:ident, $body:expr) => {
        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
            model="model-agnostic", feature="M3-batching", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn $name() { $body }
    };
}

pf1k_test!(pf1k_u1_u2_gate_up_swiglu_e160_ragged, run_gate_up_u1_u2());
pf1k_test!(pf1k_u1_u2_down_e160_ragged, run_down_u1_u2());
pf1k_test!(pf1k_rejects_bad_shapes, run_rejects());
pf1k_test!(pf1k_timing_chunk_512_2048, run_timing());

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
