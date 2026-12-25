// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Correctness + R2R harness for the AoS K-quant routed-MoE kernels
//! (MiniCPM5 S1 item K1: Q3_K routed experts, GGUF block layout, no repack).
//!
//!   laiath_esimd_moe_gate_up_swiglu_kq_aos_m          (decode gate+up+SwiGLU)
//!   laiath_esimd_dequant_matvec_kq_aos_batched_perbatch (decode down)
//!   laiath_dequant_matvec_q3_k                        (dense matvec)
//!   Source: sycl/esimd_moe_batched.cpp (K-quant AoS section, end of file).
//!
//! Oracle: scalar CPU dequant written from ggml dequantize_row_q3_K /
//! dequantize_row_q4_K (aux-word scale unpack, independent of the kernel's
//! per-index formula). Gate: cosine >= 0.9999 per shape, bad expert id -> 0,
//! R2R bit-exact over 4 runs with the output buffer never re-zeroed.
//!
//! Run:
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test moe_kq_aos_harness -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::dequant as dq;
use laiath_kernels::gpu::GpuDevice;

const QK_K: usize = 256;
const Q3K_BLK: usize = 110;
const Q4K_BLK: usize = 144;
const DT_Q3K: i32 = 11;
const DT_Q4K: i32 = 12;
const HIDDEN: usize = 2048;
const FFN: usize = 512;
const N_USED: usize = 16;
const COS_MIN: f64 = 0.9999;

fn f16_to_f32(bits: u16) -> f32 { half::f16::from_bits(bits).to_f32() }
fn f32_to_f16(x: f32) -> u16 { half::f16::from_f32(x).to_bits() }

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}
fn rnd_byte(s: &mut u64) -> u8 { (lcg(s) >> 33) as u8 }
fn rnd_unit(s: &mut u64) -> f32 { ((lcg(s) >> 40) as f32) / ((1u64 << 24) as f32) }

fn blk_bytes(dt: i32) -> usize { if dt == DT_Q3K { Q3K_BLK } else { Q4K_BLK } }

// ---------------- fixtures ----------------
fn make_weights(dt: i32, n_experts: usize, nrows: usize, ncols: usize, seed: u64) -> Vec<u8> {
    let n_blk = n_experts * nrows * (ncols / QK_K);
    let bb = blk_bytes(dt);
    let mut out = Vec::with_capacity(n_blk * bb);
    let mut s = seed;
    for _ in 0..n_blk {
        if dt == DT_Q3K {
            for _ in 0..108 { out.push(rnd_byte(&mut s)); }
            let d = 0.0005 + rnd_unit(&mut s) * 0.002;
            out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        } else {
            let d = 0.0005 + rnd_unit(&mut s) * 0.002;
            let dm = 0.0002 + rnd_unit(&mut s) * 0.001;
            out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            out.extend_from_slice(&f32_to_f16(dm).to_le_bytes());
            for _ in 0..140 { out.push(rnd_byte(&mut s)); }
        }
    }
    out
}

fn make_input(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n).map(|_| rnd_unit(&mut s) * 2.0 - 1.0).collect()
}

// ---------------- CPU oracle (ggml dequantize_row_*) ----------------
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

fn deq_q4k_block(src: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([src[2], src[3]]));
    let sc = &src[4..16];
    let qs = &src[16..144];
    let get = |j: usize| -> (f32, f32) {
        if j < 4 { ((sc[j] & 63) as f32, (sc[j + 4] & 63) as f32) }
        else {
            (((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)) as f32,
             ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as f32)
        }
    };
    for j in 0..4 {
        let (s1, m1) = get(2 * j);
        let (s2, m2) = get(2 * j + 1);
        for l in 0..32 {
            y[64 * j + l] = d * s1 * (qs[32 * j + l] & 0xF) as f32 - dmin * m1;
            y[64 * j + 32 + l] = d * s2 * (qs[32 * j + l] >> 4) as f32 - dmin * m2;
        }
    }
}

/// Dequantized row `r` of expert `e` (f64 accumulation is done by the caller).
fn deq_row(dt: i32, w: &[u8], e: usize, nrows: usize, ncols: usize, r: usize) -> Vec<f32> {
    let bpr = ncols / QK_K;
    let bb = blk_bytes(dt);
    let mut y = vec![0f32; ncols];
    let base = (e * nrows + r) * bpr * bb;
    for b in 0..bpr {
        let src = &w[base + b * bb..base + (b + 1) * bb];
        if dt == DT_Q3K { deq_q3k_block(src, &mut y[b * QK_K..(b + 1) * QK_K]); }
        else { deq_q4k_block(src, &mut y[b * QK_K..(b + 1) * QK_K]); }
    }
    y
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>() as f32
}
fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        ab += *x as f64 * *y as f64; aa += (*x as f64).powi(2); bb += (*y as f64).powi(2);
    }
    if aa == 0.0 && bb == 0.0 { return 1.0; }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
}

fn check(name: &str, gpu: &[f32], cpu: &[f32]) {
    assert_eq!(gpu.len(), cpu.len());
    let nan = gpu.iter().filter(|v| !v.is_finite()).count();
    let cos = cosine(gpu, cpu);
    let max_abs = gpu.iter().zip(cpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let ref_max = cpu.iter().map(|v| v.abs()).fold(0f32, f32::max);
    println!("[{name}] n={} cos={cos:.8} max_abs_err={max_abs:.3e} ref_max={ref_max:.3e} nonfinite={nan}",
             gpu.len());
    assert_eq!(nan, 0, "{name}: non-finite output");
    assert!(cos >= COS_MIN, "{name}: cosine {cos} < {COS_MIN}");
}

fn h2d<T: Copy>(gpu: &GpuDevice, h: &[T]) -> laiath_kernels::gpu::DeviceBuffer<T> {
    let d = gpu.alloc::<T>(h.len()).unwrap();
    d.copy_from_host(h).unwrap();
    d
}

/// Expert ids for `m` tokens x N_USED slots; slot `bad_slot` gets an out-of-range id.
fn make_ids(m: usize, n_experts: usize, bad_slot: Option<usize>, seed: u64) -> Vec<i32> {
    let mut s = seed;
    let mut ids = Vec::with_capacity(m * N_USED);
    for _ in 0..m {
        let mut chosen: Vec<i32> = Vec::new();
        while chosen.len() < N_USED.min(n_experts) {
            let e = (lcg(&mut s) >> 33) as usize % n_experts;
            if !chosen.contains(&(e as i32)) { chosen.push(e as i32); }
        }
        while chosen.len() < N_USED { chosen.push(chosen[chosen.len() % n_experts]); }
        ids.extend(chosen);
    }
    // Always exercise the last expert so the far end of the 160-expert pool is read.
    ids[0] = (n_experts - 1) as i32;
    if let Some(b) = bad_slot { ids[b] = if b % 2 == 0 { -1 } else { n_experts as i32 }; }
    ids
}

// ---------------- decode gate+up+SwiGLU ----------------
fn run_gate_up(dt: i32, n_experts: usize, m: usize, seed: u64) {
    let gpu = GpuDevice::init().unwrap();
    let (rows, k) = (FFN, HIDDEN);
    let gw = make_weights(dt, n_experts, rows, k, seed);
    let uw = make_weights(dt, n_experts, rows, k, seed ^ 0x55);
    let input = make_input(m * k, seed + 1);
    let bad = Some(m * N_USED - 1);
    let ids = make_ids(m, n_experts, bad, seed + 2);
    let stride = (rows * (k / QK_K) * blk_bytes(dt)) as i64;

    let (d_g, d_u, d_ids, d_in) = (h2d(&gpu, &gw), h2d(&gpu, &uw), h2d(&gpu, &ids), h2d(&gpu, &input));
    let n_out = m * N_USED * rows;
    let d_out = gpu.alloc::<f32>(n_out).unwrap();
    let launch = || unsafe {
        dq::laiath_esimd_moe_gate_up_swiglu_kq_aos_m(
            d_g.as_ptr(), d_u.as_ptr(), d_ids.as_ptr(), stride, stride, n_experts as i32,
            d_in.as_ptr(), d_out.as_mut_ptr(), rows as i32, k as i32, N_USED as i32, m as i32, dt)
    };
    assert_eq!(launch(), 0);
    gpu.sync();
    let mut out = vec![0f32; n_out];
    d_out.copy_to_host(&mut out).unwrap();

    let mut cpu = vec![0f32; n_out];
    for slot in 0..m * N_USED {
        let e = ids[slot];
        if e < 0 || e as usize >= n_experts { continue; }
        let x = &input[(slot / N_USED) * k..(slot / N_USED + 1) * k];
        for r in 0..rows {
            let g = dot(&deq_row(dt, &gw, e as usize, rows, k, r), x);
            let u = dot(&deq_row(dt, &uw, e as usize, rows, k, r), x);
            cpu[slot * rows + r] = silu(g) * u;
        }
    }
    let b = bad.unwrap();
    assert!(out[b * rows..(b + 1) * rows].iter().all(|v| *v == 0.0), "bad expert id slot not zero");
    check(&format!("gate_up dt={dt} E={n_experts} m={m}"), &out, &cpu);

    r2r_util::assert_r2r_bitexact(4, || {
        assert_eq!(launch(), 0);
        gpu.sync();
        let mut h = vec![0f32; n_out];
        d_out.copy_to_host(&mut h).unwrap();
        h.iter().flat_map(|v| v.to_le_bytes()).collect()
    });
    println!("[gate_up dt={dt} E={n_experts} m={m}] R2R 4/4 bit-exact");
}

// ---------------- decode down ----------------
fn run_down(dt: i32, n_experts: usize, m: usize, seed: u64) {
    let gpu = GpuDevice::init().unwrap();
    let (nrows, k) = (HIDDEN, FFN);
    let n_batch = m * N_USED;
    let w = make_weights(dt, n_experts, nrows, k, seed);
    let input = make_input(n_batch * k, seed + 1);
    let bad = Some(1usize);
    let ids = make_ids(m, n_experts, bad, seed + 2);
    let stride = (nrows * (k / QK_K) * blk_bytes(dt)) as i64;
    let (d_w, d_ids, d_in) = (h2d(&gpu, &w), h2d(&gpu, &ids), h2d(&gpu, &input));
    let n_out = n_batch * nrows;
    let d_out = gpu.alloc::<f32>(n_out).unwrap();
    let launch = || unsafe {
        dq::laiath_esimd_dequant_matvec_kq_aos_batched_perbatch(
            d_w.as_ptr(), d_ids.as_ptr(), stride, n_experts as i32,
            d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, k as i32, n_batch as i32, dt)
    };
    assert_eq!(launch(), 0);
    gpu.sync();
    let mut out = vec![0f32; n_out];
    d_out.copy_to_host(&mut out).unwrap();
    let mut cpu = vec![0f32; n_out];
    for bi in 0..n_batch {
        let e = ids[bi];
        if e < 0 || e as usize >= n_experts { continue; }
        let x = &input[bi * k..(bi + 1) * k];
        for r in 0..nrows { cpu[bi * nrows + r] = dot(&deq_row(dt, &w, e as usize, nrows, k, r), x); }
    }
    assert!(out[nrows..2 * nrows].iter().all(|v| *v == 0.0), "bad expert id slot not zero");
    check(&format!("down dt={dt} E={n_experts} m={m}"), &out, &cpu);
    r2r_util::assert_r2r_bitexact(4, || {
        assert_eq!(launch(), 0);
        gpu.sync();
        let mut h = vec![0f32; n_out];
        d_out.copy_to_host(&mut h).unwrap();
        h.iter().flat_map(|v| v.to_le_bytes()).collect()
    });
    println!("[down dt={dt} E={n_experts} m={m}] R2R 4/4 bit-exact");
}

// ---------------- decode down: Q3_K leader fan-out vs per-slot fallback ----------------
// The dtype-11 ncols-512 path takes the expert-grouped leader kernel for 16 < n_batch <= 64
// and the per-slot kernel otherwise. Calling the same data in chunks of <= 16 slots forces the
// per-slot path, so the two outputs must match bit for bit. Output buffers start as a NaN
// sentinel so an unwritten (slot, row) is caught; invalid ids must give 0.0.
fn run_down_leader_vs_fallback(n_experts: usize, ids: &[i32], seed: u64) {
    let gpu = GpuDevice::init().unwrap();
    let (nrows, k) = (HIDDEN, FFN);
    let n_batch = ids.len();
    let w = make_weights(DT_Q3K, n_experts, nrows, k, seed);
    let input = make_input(n_batch * k, seed + 1);
    let stride = (nrows * (k / QK_K) * Q3K_BLK) as i64;
    let (d_w, d_ids, d_in) = (h2d(&gpu, &w), h2d(&gpu, ids), h2d(&gpu, &input));
    let n_out = n_batch * nrows;
    let sentinel = vec![f32::from_bits(0x7fc0_0001); n_out];
    let d_fast = h2d(&gpu, &sentinel);
    let d_ref = h2d(&gpu, &sentinel);
    let fast = || unsafe {
        dq::laiath_esimd_dequant_matvec_kq_aos_batched_perbatch(
            d_w.as_ptr(), d_ids.as_ptr(), stride, n_experts as i32,
            d_in.as_ptr(), d_fast.as_mut_ptr(), nrows as i32, k as i32, n_batch as i32, DT_Q3K)
    };
    assert_eq!(fast(), 0);
    let mut c0 = 0usize;
    while c0 < n_batch {
        let cn = (n_batch - c0).min(16);
        let rc = unsafe {
            dq::laiath_esimd_dequant_matvec_kq_aos_batched_perbatch(
                d_w.as_ptr(), d_ids.as_ptr().add(c0), stride, n_experts as i32,
                d_in.as_ptr().add(c0 * k), d_ref.as_mut_ptr().add(c0 * nrows),
                nrows as i32, k as i32, cn as i32, DT_Q3K)
        };
        assert_eq!(rc, 0);
        c0 += cn;
    }
    gpu.sync();
    let mut out = vec![0f32; n_out];
    let mut refo = vec![0f32; n_out];
    d_fast.copy_to_host(&mut out).unwrap();
    d_ref.copy_to_host(&mut refo).unwrap();
    for bi in 0..n_batch {
        let e = ids[bi];
        let row = &out[bi * nrows..(bi + 1) * nrows];
        if e < 0 || e as usize >= n_experts {
            assert!(row.iter().all(|v| v.to_bits() == 0), "n_batch={n_batch} slot {bi} id {e}: not zero");
        } else {
            assert!(row.iter().all(|v| v.is_finite()), "n_batch={n_batch} slot {bi}: unwritten/non-finite");
        }
    }
    let mism = out.iter().zip(&refo).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(mism, 0, "n_batch={n_batch} E={n_experts}: {mism} values differ from per-slot path");
    // Oracle spot check on the first valid slot.
    if let Some(bi) = ids.iter().position(|e| *e >= 0 && (*e as usize) < n_experts) {
        let x = &input[bi * k..(bi + 1) * k];
        let cpu: Vec<f32> = (0..nrows).map(|r| dot(&deq_row(DT_Q3K, &w, ids[bi] as usize, nrows, k, r), x)).collect();
        check(&format!("leader n_batch={n_batch} slot {bi}"), &out[bi * nrows..(bi + 1) * nrows], &cpu);
    }
    r2r_util::assert_r2r_bitexact(2, || {
        assert_eq!(fast(), 0);
        gpu.sync();
        let mut h = vec![0f32; n_out];
        d_fast.copy_to_host(&mut h).unwrap();
        h.iter().flat_map(|v| v.to_le_bytes()).collect()
    });
    println!("[leader-vs-fallback n_batch={n_batch} E={n_experts}] bit-identical, R2R 2/2");
}

fn ids_random(n: usize, n_experts: usize, seed: u64) -> Vec<i32> {
    let mut s = seed;
    (0..n).map(|_| ((lcg(&mut s) >> 33) as usize % n_experts) as i32).collect()
}

macro_rules! kq_test {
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

kq_test!(kq_q3k_gate_up_m1_e160, run_gate_up(DT_Q3K, 160, 1, 0xA1));
kq_test!(kq_q3k_gate_up_m2_e160, run_gate_up(DT_Q3K, 160, 2, 0xA2));
kq_test!(kq_q3k_gate_up_m4_e32, run_gate_up(DT_Q3K, 32, 4, 0xA3));
kq_test!(kq_q4k_gate_up_m2_e16, run_gate_up(DT_Q4K, 16, 2, 0xA4));
kq_test!(kq_q3k_down_m1_e160, run_down(DT_Q3K, 160, 1, 0xB1));
kq_test!(kq_q3k_down_m4_e32, run_down(DT_Q3K, 32, 4, 0xB2));
kq_test!(kq_q4k_down_m2_e16, run_down(DT_Q4K, 16, 2, 0xB3));
kq_test!(kq_q3k_down_leader_n16_gate_boundary, {
    run_down_leader_vs_fallback(160, &ids_random(16, 160, 0xE0), 0xE0)
});
kq_test!(kq_q3k_down_leader_n17_repeats_invalid, {
    let mut ids = ids_random(17, 8, 0xE1);
    ids[3] = -1;
    ids[16] = 160;
    run_down_leader_vs_fallback(160, &ids, 0xE1)
});
kq_test!(kq_q3k_down_leader_n33_all_same, {
    run_down_leader_vs_fallback(32, &[31i32; 33], 0xE2)
});
kq_test!(kq_q3k_down_leader_n64_16_distinct, {
    let ids: Vec<i32> = (0..64).map(|i| ((i % 16) * 10 + 9) as i32).collect();
    run_down_leader_vs_fallback(160, &ids, 0xE3)
});
kq_test!(kq_q3k_down_leader_n64_random_invalid, {
    let mut ids = ids_random(64, 32, 0xE4);
    ids[0] = 31;
    ids[5] = -7;
    ids[40] = i32::MAX;
    ids[63] = 32;
    run_down_leader_vs_fallback(32, &ids, 0xE4)
});
kq_test!(kq_q3k_down_leader_n47_all_invalid, {
    let ids: Vec<i32> = (0..47).map(|i| if i % 2 == 0 { -1 } else { 1000 }).collect();
    run_down_leader_vs_fallback(32, &ids, 0xE5)
});
kq_test!(kq_q3k_down_leader_n50_e160_spread, {
    let mut ids = ids_random(50, 160, 0xE6);
    ids[49] = 159;
    run_down_leader_vs_fallback(160, &ids, 0xE6)
});
kq_test!(kq_q3k_dense_matvec, {
    let gpu = GpuDevice::init().unwrap();
    let (nrows, k) = (FFN, HIDDEN);
    let w = make_weights(DT_Q3K, 1, nrows, k, 0xD1);
    let x = make_input(k, 0xD2);
    let (d_w, d_x) = (h2d(&gpu, &w), h2d(&gpu, &x));
    let d_out = gpu.alloc::<f32>(nrows).unwrap();
    let rc = unsafe { dq::laiath_dequant_matvec_q3_k(d_w.as_ptr(), d_x.as_ptr(), d_out.as_mut_ptr(), nrows as i32, k as i32) };
    assert_eq!(rc, 0);
    gpu.sync();
    let mut out = vec![0f32; nrows];
    d_out.copy_to_host(&mut out).unwrap();
    let cpu: Vec<f32> = (0..nrows).map(|r| dot(&deq_row(DT_Q3K, &w, 0, nrows, k, r), &x)).collect();
    check("dense q3_k", &out, &cpu);
});

kq_test!(kq_rejects_bad_dtype_and_k, {
    let gpu = GpuDevice::init().unwrap();
    let w = gpu.alloc::<u8>(4096).unwrap();
    let ids = h2d(&gpu, &[0i32; 16]);
    let x = gpu.alloc::<f32>(1024).unwrap();
    let o = gpu.alloc::<f32>(1024).unwrap();
    unsafe {
        assert_eq!(dq::laiath_esimd_dequant_matvec_kq_aos_batched_perbatch(
            w.as_ptr(), ids.as_ptr(), 0, 1, x.as_ptr(), o.as_mut_ptr(), 4, 256, 1, 13), -4);
        assert_eq!(dq::laiath_esimd_dequant_matvec_kq_aos_batched_perbatch(
            w.as_ptr(), ids.as_ptr(), 0, 1, x.as_ptr(), o.as_mut_ptr(), 4, 300, 1, DT_Q3K), -4);
    }
});

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
