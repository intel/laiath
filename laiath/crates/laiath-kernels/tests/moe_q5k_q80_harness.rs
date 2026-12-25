// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Correctness harness for the Q5_K (ggml 13) / Q8_0 (ggml 8) routed-MoE by-id kernels
//! (KD5 host side, task 12-08-inkling-2-mini-enable-s1-quality, layers 20-23):
//!
//!   laiath_esimd_moe_q5k_q80_matvec_byid     (decode, f32 I/O, nullable per-expert scale)
//!   laiath_esimd_moe_q5k_q80_chunked_bf16io  (prefill grouped GEMM, bf16 I/O)
//!   Source: sycl/esimd_moe_batched.cpp; contract: kd5-design.md sections 1, 10, 12.
//!
//! Oracle: inline scalar copy of ggml `dequantize_row_q5_K` / `dequantize_row_q8_0`
//! (kd5-design.md section 9; the test has no engine-base dev-dependency). Gate: cosine
//! >= 0.9999 per shape, bad expert id -> zero row, scaled == null-scale x s bit-exact
//! (decode), power-of-two scale exact (prefill), re-chunk and expert-to-slot move
//! bit-identical (C-ORDER), -4 on unsupported arguments (kd5-design.md:18).
//!
//! Run:
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test moe_q5k_q80_harness -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant as dq;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const DT_Q8_0: i32 = 8;
const DT_Q5_K: i32 = 13;
const N_USED: usize = 8;
const N_EXPERTS: usize = 4;
const HIDDEN: usize = 2304;
const FFN_X2: usize = 2304; // gate_up nrows
const FFN: usize = 1152; // down ncols
const COS_MIN: f64 = 0.9999;

/// (values per block, bytes per block) of a dtype.
fn geom(dt: i32) -> (usize, usize) {
    if dt == DT_Q5_K { (256, 176) } else { (32, 34) }
}
fn row_bytes(dt: i32, ncols: usize) -> usize { let (q, b) = geom(dt); ncols / q * b }

fn f16_to_f32(bits: u16) -> f32 { half::f16::from_bits(bits).to_f32() }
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
/// Positive fp16 in roughly [2^-11, 2^-4): a sane block scale.
fn rnd_f16_scale(s: &mut u64) -> [u8; 2] {
    let r = lcg(s) >> 33;
    let bits: u16 = ((4 + (r % 7) as u16) << 10) | ((r >> 8) & 0x3ff) as u16;
    bits.to_le_bytes()
}

// ---------------- inline oracle (ggml dequantize_row_*) ----------------
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

fn deq_q5k_block(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
    let scales = &b[4..16];
    let qh = &b[16..48];
    let ql_all = &b[48..176];
    let (mut is, mut u1, mut u2) = (0usize, 1u8, 2u8);
    for j in 0..4 {
        let ql = &ql_all[j * 32..(j + 1) * 32];
        let (sc, m) = scale_min_k4(is, scales);
        let (d1, m1) = (d * sc as f32, dmin * m as f32);
        let (sc, m) = scale_min_k4(is + 1, scales);
        let (d2, m2) = (d * sc as f32, dmin * m as f32);
        for l in 0..32 {
            let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
            y[j * 64 + l] = d1 * ((ql[l] & 0xF) as i32 + hi) as f32 - m1;
        }
        for l in 0..32 {
            let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
            y[j * 64 + 32 + l] = d2 * ((ql[l] >> 4) as i32 + hi) as f32 - m2;
        }
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

fn deq_q80_block(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    for l in 0..32 { y[l] = d * (b[2 + l] as i8) as f32; }
}

/// Random weights `[n_experts, nrows, ncols]` in GGUF AoS layout, sane block scales.
fn make_weights(dt: i32, n_experts: usize, nrows: usize, ncols: usize, seed: u64) -> Vec<u8> {
    let (qk, bb) = geom(dt);
    let n_blk = n_experts * nrows * (ncols / qk);
    let mut out = Vec::with_capacity(n_blk * bb);
    let mut s = seed;
    for _ in 0..n_blk {
        let start = out.len();
        for _ in 0..bb { out.push(rnd_byte(&mut s)); }
        out[start..start + 2].copy_from_slice(&rnd_f16_scale(&mut s));
        if dt == DT_Q5_K { out[start + 2..start + 4].copy_from_slice(&rnd_f16_scale(&mut s)); }
    }
    out
}

/// Dequantized f32 matrix `[nrows, ncols]` of every expert.
fn deq_experts(dt: i32, w: &[u8], n_experts: usize, nrows: usize, ncols: usize) -> Vec<Vec<f32>> {
    let (qk, bb) = geom(dt);
    let rb = row_bytes(dt, ncols);
    (0..n_experts).map(|e| {
        let mut m = vec![0f32; nrows * ncols];
        for r in 0..nrows {
            let base = (e * nrows + r) * rb;
            for b in 0..ncols / qk {
                let src = &w[base + b * bb..base + (b + 1) * bb];
                let dst = &mut m[r * ncols + b * qk..r * ncols + (b + 1) * qk];
                if dt == DT_Q5_K { deq_q5k_block(src, dst) } else { deq_q80_block(src, dst) }
            }
        }
        m
    }).collect()
}

fn make_input(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n).map(|_| rnd_unit(&mut s) * 2.0 - 1.0).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>() as f32
}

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

fn h2d<T: Copy>(gpu: &GpuDevice, h: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(h.len()).unwrap();
    d.copy_from_host(h).unwrap();
    d
}

fn d2h<T: Copy + Default>(d: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    d.copy_to_host(&mut h).unwrap();
    h
}

macro_rules! q58_test {
    ($name:ident, $body:block) => {
        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
            model="model-agnostic", feature="M3-batching", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn $name() $body
    };
}

// ---------------- decode (matvec_byid) ----------------
/// One decode launch. Returns (rc, output).
#[allow(clippy::too_many_arguments)]
fn decode_launch(gpu: &GpuDevice, dt: i32, w: &[u8], ids: &[i32], input: &[f32], scales: Option<&[f32]>,
                 nrows: usize, ncols: usize, in_div: usize, n_pairs: usize) -> (i32, Vec<f32>) {
    let stride = (nrows * row_bytes(dt, ncols)) as i64;
    let (d_w, d_ids, d_in) = (h2d(gpu, w), h2d(gpu, ids), h2d(gpu, input));
    let d_sc = scales.map(|s| h2d(gpu, s));
    let sc = d_sc.as_ref().map_or(std::ptr::null(), |d| d.as_ptr());
    let n_out = n_pairs * nrows;
    let d_out = h2d(gpu, &vec![f32::from_bits(0x7fc0_0001); n_out]);
    let rc = unsafe {
        dq::laiath_esimd_moe_q5k_q80_matvec_byid(
            d_w.as_ptr(), d_ids.as_ptr(), stride, N_EXPERTS as i32, sc, d_in.as_ptr(),
            in_div as i32, d_out.as_mut_ptr(), nrows as i32, ncols as i32, n_pairs as i32, dt)
    };
    gpu.sync();
    (rc, d2h(&d_out, n_out))
}

/// `nt` tokens x N_USED pairs. `in_div` = N_USED (shared token input, gate_up) or 1 (down).
fn run_decode(name: &str, dt: i32, nrows: usize, ncols: usize, in_div: usize, nt: usize, seed: u64) {
    let gpu = GpuDevice::init().unwrap();
    let n_pairs = nt * N_USED;
    let n_in = n_pairs / in_div;
    let w = make_weights(dt, N_EXPERTS, nrows, ncols, seed);
    let deq = deq_experts(dt, &w, N_EXPERTS, nrows, ncols);
    let input = make_input(n_in * ncols, seed + 1);
    let mut ids: Vec<i32> = (0..n_pairs).map(|p| ((p * 3 + p / N_USED) % N_EXPERTS) as i32).collect();
    ids[1] = N_EXPERTS as i32; // bad id above range
    ids[n_pairs - 1] = -1; // bad id below range
    let scales: Vec<f32> = (0..N_EXPERTS).map(|e| 0.37 + 0.11 * e as f32).collect();
    let n_out = n_pairs * nrows;

    let (rc0, out) = decode_launch(&gpu, dt, &w, &ids, &input, None, nrows, ncols, in_div, n_pairs);
    let (rc1, outs) = decode_launch(&gpu, dt, &w, &ids, &input, Some(&scales), nrows, ncols, in_div, n_pairs);
    assert_eq!((rc0, rc1), (0, 0), "{name}: rc");

    let mut cpu = vec![0f32; n_out];
    for p in 0..n_pairs {
        let e = ids[p];
        if e < 0 || e as usize >= N_EXPERTS { continue; }
        let x = &input[(p / in_div) * ncols..(p / in_div + 1) * ncols];
        for r in 0..nrows {
            cpu[p * nrows + r] = dot(&deq[e as usize][r * ncols..(r + 1) * ncols], x);
        }
    }
    for bad in [1usize, n_pairs - 1] {
        assert!(out[bad * nrows..(bad + 1) * nrows].iter().all(|v| v.to_bits() == 0), "{name}: bad id pair {bad} (null scale) not zero");
        assert!(outs[bad * nrows..(bad + 1) * nrows].iter().all(|v| v.to_bits() == 0), "{name}: bad id pair {bad} (scaled) not zero");
    }
    check(&format!("{name} decode nt={nt}"), &out, &cpu);

    // scaled == null-scale x s, bit-exact, scale indexed by the pair's expert id
    let mut mism = 0usize;
    for p in 0..n_pairs {
        let e = ids[p];
        for r in 0..nrows {
            let i = p * nrows + r;
            let want = if e < 0 || e as usize >= N_EXPERTS { 0.0 } else { out[i] * scales[e as usize] };
            if outs[i].to_bits() != want.to_bits() { mism += 1; }
        }
    }
    assert_eq!(mism, 0, "{name} nt={nt}: {mism} scaled outputs differ from null-scale x s");
    println!("[{name} decode nt={nt}] scaled == null x s bit-exact");

    // C-ORDER: moving every expert to another weight slot (ids remapped) leaves the bits unchanged.
    let eb = nrows * row_bytes(dt, ncols);
    let perm = [2usize, 0, 3, 1];
    let mut w2 = vec![0u8; w.len()];
    for e in 0..N_EXPERTS { w2[perm[e] * eb..(perm[e] + 1) * eb].copy_from_slice(&w[e * eb..(e + 1) * eb]); }
    let ids2: Vec<i32> = ids.iter().map(|&e| if e < 0 || e as usize >= N_EXPERTS { e } else { perm[e as usize] as i32 }).collect();
    let (rc2, out2) = decode_launch(&gpu, dt, &w2, &ids2, &input, None, nrows, ncols, in_div, n_pairs);
    assert_eq!(rc2, 0);
    assert!(out2 == out, "{name} nt={nt}: expert-to-slot move changed the decode output bits");
    println!("[{name} decode nt={nt}] expert-to-slot move bit-identical");
}

q58_test!(q58_decode_gate_up_q5k, {
    for nt in [1usize, 4] { run_decode("gate_up_q5k", DT_Q5_K, FFN_X2, HIDDEN, N_USED, nt, 0x1100 + nt as u64); }
});

q58_test!(q58_decode_down_q80, {
    for nt in [1usize, 4] { run_decode("down_q80", DT_Q8_0, HIDDEN, FFN, 1, nt, 0x2200 + nt as u64); }
});

// ---------------- prefill (chunked_bf16io) ----------------
struct Prefill {
    gpu: GpuDevice,
    dt: i32,
    d_w: DeviceBuffer<u8>,
    d_in: DeviceBuffer<u16>,
    nrows: usize,
    ncols: usize,
    rows: usize,
    stride: i64,
}

impl Prefill {
    fn new(dt: i32, w: &[u8], input_bf16: &[u16], nrows: usize, ncols: usize, rows: usize) -> Self {
        let gpu = GpuDevice::init().unwrap();
        let d_w = h2d(&gpu, w);
        let d_in = h2d(&gpu, input_bf16);
        Prefill { gpu, dt, d_w, d_in, nrows, ncols, rows, stride: (nrows * row_bytes(dt, ncols)) as i64 }
    }

    /// chunks = (slot eid, t0, nt). Returns bf16 output `[rows, nrows]`, unwritten rows = 0xFFFF.
    fn run(&self, chunks: &[(i32, i32, i32)], scales: Option<&[f32]>) -> (i32, Vec<u16>) {
        let flat: Vec<i32> = chunks.iter().flat_map(|c| [c.0, c.1, c.2]).collect();
        let d_ch = h2d(&self.gpu, &flat);
        let d_sc = scales.map(|s| h2d(&self.gpu, s));
        let n_out = self.rows * self.nrows;
        let d_out = h2d(&self.gpu, &vec![0xFFFFu16; n_out]);
        let sc = d_sc.as_ref().map_or(std::ptr::null(), |d| d.as_ptr());
        let rc = unsafe {
            dq::laiath_esimd_moe_q5k_q80_chunked_bf16io(
                d_ch.as_ptr(), chunks.len() as i32, self.d_w.as_ptr(), self.stride,
                N_EXPERTS as i32, sc, self.d_in.as_ptr(), d_out.as_mut_ptr(),
                self.nrows as i32, self.ncols as i32, self.dt)
        };
        self.gpu.sync();
        (rc, d2h(&d_out, n_out))
    }
}

fn run_prefill(name: &str, dt: i32, nrows: usize, ncols: usize, nt: usize, seed: u64) {
    let w = make_weights(dt, N_EXPERTS, nrows, ncols, seed);
    let deq = deq_experts(dt, &w, N_EXPERTS, nrows, ncols);
    let input: Vec<u16> = make_input(nt * ncols, seed + 1).iter().map(|v| f32_to_bf16(*v)).collect();
    let input_f: Vec<f32> = input.iter().map(|b| bf16_to_f32(*b)).collect();
    let pf = Prefill::new(dt, &w, &input, nrows, ncols, nt);

    // two chunks on different experts (one chunk when nt == 1)
    let a = (nt / 2).max(1);
    let mut chunks = vec![(1i32, 0i32, a as i32)];
    if nt > a { chunks.push((3, a as i32, (nt - a) as i32)); }
    let (rc, out) = pf.run(&chunks, None);
    assert_eq!(rc, 0, "{name} nt={nt}: rc");
    let outf: Vec<f32> = out.iter().map(|b| bf16_to_f32(*b)).collect();
    let mut cpu = vec![0f32; nt * nrows];
    for &(e, t0, n) in &chunks {
        for t in t0 as usize..(t0 + n) as usize {
            let x = &input_f[t * ncols..(t + 1) * ncols];
            for r in 0..nrows { cpu[t * nrows + r] = dot(&deq[e as usize][r * ncols..(r + 1) * ncols], x); }
        }
    }
    check(&format!("{name} prefill nt={nt}"), &outf, &cpu);

    // power-of-two per-expert scale is exact on the bf16 output
    let pow2 = [1.0f32, 0.5, 2.0, 0.25];
    let (rc, outs) = pf.run(&chunks, Some(&pow2));
    assert_eq!(rc, 0);
    for &(e, t0, n) in &chunks {
        for i in t0 as usize * nrows..(t0 + n) as usize * nrows {
            let want = bf16_to_f32(out[i]) * pow2[e as usize];
            assert_eq!(bf16_to_f32(outs[i]).to_bits(), want.to_bits(), "{name} nt={nt}: pow2 scale not exact at {i}");
        }
    }
    println!("[{name} prefill nt={nt}] pow2 scale exact");

    // C-ORDER: re-chunk one expert's run (nt -> b + (nt - b)) is bit-identical
    let whole = [(2i32, 0i32, nt as i32)];
    let (rc, o_whole) = pf.run(&whole, None);
    assert_eq!(rc, 0);
    if nt > 1 {
        let mut splits = vec![nt / 2];
        if nt / 2 != 1 { splits.push(1); }
        for b in splits {
            let split = [(2i32, 0i32, b as i32), (2, b as i32, (nt - b) as i32)];
            let (rc, o_split) = pf.run(&split, None);
            assert_eq!(rc, 0);
            assert!(o_whole == o_split, "{name} nt={nt}: re-chunk {b}+{} differs from whole chunk", nt - b);
        }
    }
    println!("[{name} prefill nt={nt}] re-chunk bit-identical");
}

/// C-ORDER: moving an expert to another weight slot (with its scale) leaves the output bits unchanged.
fn run_slot_move(dt: i32, nrows: usize, ncols: usize, nt: usize, seed: u64) {
    let w = make_weights(dt, N_EXPERTS, nrows, ncols, seed);
    let eb = nrows * row_bytes(dt, ncols);
    let perm = [2usize, 0, 3, 1]; // expert e lives at slot perm[e] in the moved pool
    let mut w2 = vec![0u8; w.len()];
    for e in 0..N_EXPERTS { w2[perm[e] * eb..(perm[e] + 1) * eb].copy_from_slice(&w[e * eb..(e + 1) * eb]); }
    let scales = [0.37f32, 0.48, 0.59, 0.70];
    let mut scales2 = [0f32; N_EXPERTS];
    for e in 0..N_EXPERTS { scales2[perm[e]] = scales[e]; }
    let input: Vec<u16> = make_input(nt * ncols, seed + 1).iter().map(|v| f32_to_bf16(*v)).collect();
    let pf1 = Prefill::new(dt, &w, &input, nrows, ncols, nt);
    let pf2 = Prefill::new(dt, &w2, &input, nrows, ncols, nt);
    let a = (nt / 2).max(1);
    let mut c1 = vec![(1i32, 0i32, a as i32)];
    if nt > a { c1.push((3, a as i32, (nt - a) as i32)); }
    let c2: Vec<(i32, i32, i32)> = c1.iter().map(|c| (perm[c.0 as usize] as i32, c.1, c.2)).collect();
    let (rc1, o1) = pf1.run(&c1, Some(&scales));
    let (rc2, o2) = pf2.run(&c2, Some(&scales2));
    assert_eq!((rc1, rc2), (0, 0));
    assert!(o1 == o2, "nt={nt}: expert-to-slot move changed the output bits");
    println!("[prefill dt={dt} nt={nt}] expert-to-slot move bit-identical");
}

q58_test!(q58_prefill_gate_up_q5k, {
    for nt in [1usize, 17, 37] { run_prefill("gate_up_q5k", DT_Q5_K, FFN_X2, HIDDEN, nt, 0x3300 + nt as u64); }
});

q58_test!(q58_prefill_down_q80, {
    for nt in [1usize, 17, 37] { run_prefill("down_q80", DT_Q8_0, HIDDEN, FFN, nt, 0x4400 + nt as u64); }
});

q58_test!(q58_prefill_slot_move, {
    for nt in [17usize, 37] {
        run_slot_move(DT_Q5_K, FFN_X2, HIDDEN, nt, 0x5500 + nt as u64);
        run_slot_move(DT_Q8_0, HIDDEN, FFN, nt, 0x5600 + nt as u64);
    }
});

// ---------------- unsupported arguments -> -4 ----------------
q58_test!(q58_unsupported_returns_minus4, {
    let gpu = GpuDevice::init().unwrap();
    let nrows = 8usize;
    let ncols_buf = 1536usize; // multiple of 256 and 64: the only valid shape here is a buffer, nothing launches on -4
    let w = vec![0u8; nrows * row_bytes(DT_Q5_K, ncols_buf) + 8];
    let input = vec![0.5f32; ncols_buf];
    let ids = [0i32];
    let (d_w, d_in, d_ids) = (h2d(&gpu, &w), h2d(&gpu, &input), h2d(&gpu, &ids));
    let d_out = gpu.alloc::<f32>(nrows).unwrap();
    let good_stride = (nrows * row_bytes(DT_Q5_K, ncols_buf)) as i64;
    let call = |base: *const u8, stride: i64, ncols: usize, dtype: i32, in_div: i32| unsafe {
        dq::laiath_esimd_moe_q5k_q80_matvec_byid(
            base, d_ids.as_ptr(), stride, 1, std::ptr::null(), d_in.as_ptr(), in_div,
            d_out.as_mut_ptr(), nrows as i32, ncols as i32, 1, dtype)
    };
    let base = d_w.as_ptr();
    assert_eq!(call(base, good_stride, 1152, DT_Q5_K, 1), -4, "Q5_K ncols 1152 (% 256 != 0)");
    assert_eq!(call(base, good_stride, 1000, DT_Q8_0, 1), -4, "Q8_0 ncols % 64 != 0");
    assert_eq!(call(base, good_stride, 1024, 12, 1), -4, "dtype 12 (Q4_K)");
    assert_eq!(call(base, good_stride, 1024, 40, 1), -4, "dtype 40 (NVFP4)");
    assert_eq!(call(base, good_stride, 1024, DT_Q5_K, 0), -4, "in_div <= 0");
    assert_eq!(call(unsafe { base.add(2) }, good_stride, 1024, DT_Q5_K, 1), -4, "weight_base not a multiple of 4");
    assert_eq!(call(base, good_stride + 2, 1024, DT_Q5_K, 1), -4, "expert_stride not a multiple of 4");

    // prefill: ncols, dtype, nrows % 8, base, stride
    let chunks = [0i32, 0, 1];
    let d_ch = h2d(&gpu, &chunks);
    let in_b = vec![0u16; ncols_buf];
    let d_inb = h2d(&gpu, &in_b);
    let d_outb = gpu.alloc::<u16>(nrows).unwrap();
    let pcall = |base: *const u8, stride: i64, nr: usize, ncols: usize, dtype: i32| unsafe {
        dq::laiath_esimd_moe_q5k_q80_chunked_bf16io(
            d_ch.as_ptr(), 1, base, stride, 1, std::ptr::null(), d_inb.as_ptr(),
            d_outb.as_mut_ptr(), nr as i32, ncols as i32, dtype)
    };
    assert_eq!(pcall(base, good_stride, nrows, 1152, DT_Q5_K), -4, "prefill Q5_K ncols 1152");
    assert_eq!(pcall(base, good_stride, nrows, 1000, DT_Q8_0), -4, "prefill Q8_0 ncols % 64 != 0");
    assert_eq!(pcall(base, good_stride, nrows, 1024, 12), -4, "prefill dtype 12");
    assert_eq!(pcall(base, good_stride, 4, 1024, DT_Q5_K), -4, "prefill nrows % 8 != 0");
    assert_eq!(pcall(unsafe { base.add(2) }, good_stride, nrows, 1024, DT_Q5_K), -4, "prefill base % 4");
    assert_eq!(pcall(base, good_stride + 2, nrows, 1024, DT_Q5_K), -4, "prefill stride % 4");
    println!("[unsupported] -4 for Q5_K ncols 1152, Q8_0 ncols 1000, dtype 12/40, in_div 0, base/stride % 4, prefill nrows 4");
});

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
