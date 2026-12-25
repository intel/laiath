// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Correctness harness for the NVFP4 (dtype 40) routed-MoE by-id kernels (KD1 host side):
//!
//!   laiath_esimd_moe_fp4_matvec_byid     (decode, f32 I/O, nullable per-expert scale)
//!   laiath_esimd_moe_fp4_chunked_bf16io  (prefill grouped GEMM, bf16 I/O)
//!   Source: sycl/esimd_moe_batched.cpp; contract: kd1-design.md section 12.
//!
//! Oracle: inline copy of the CPU NVFP4 dequant of
//! `laiath-engine-base/src/model/quant/nvfp4.rs` (contract C-NVFP4; the test has no
//! engine-base dev-dependency). Gate: cosine >= 0.9999 per shape, bad expert id -> zero
//! row, scaled == null-scale x s bit-exact (decode), power-of-two scale exact (prefill),
//! re-chunk and expert-to-slot move bit-identical (C-ORDER), -4 on unsupported args.
//!
//! Run:
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test moe_fp4_harness -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant as dq;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const DT_NVFP4: i32 = 40;
const BLK_E: usize = 64;
const BLK_B: usize = 36;
const N_USED: usize = 8;
const N_EXPERTS: usize = 4;
const HIDDEN: usize = 2304;
const FFN_X2: usize = 2304; // gate_up nrows
const FFN: usize = 1152; // down ncols
const COS_MIN: f64 = 0.9999;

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

// ---------------- inline oracle (C-NVFP4) ----------------
const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn ue4m3_to_f32(s: u8) -> f32 {
    if s == 0 || s == 0x7F { return 0.0; }
    let exp = ((s >> 3) & 0x0F) as i32;
    let man = (s & 0x07) as f32;
    if exp == 0 { man * 2f32.powi(-9) } else { (1.0 + man / 8.0) * 2f32.powi(exp - 7) }
}
fn nib(n: u8) -> f32 {
    let v = E2M1[(n & 7) as usize];
    if n & 8 != 0 { -v } else { v }
}
fn deq_block(b: &[u8], out: &mut [f32]) {
    for g in 0..4 {
        let scale = ue4m3_to_f32(b[g]);
        for j in 0..8 {
            let byte = b[4 + 8 * g + j];
            out[16 * g + j] = nib(byte & 0x0F) * scale;
            out[16 * g + 8 + j] = nib(byte >> 4) * scale;
        }
    }
}

fn row_bytes(ncols: usize) -> usize { ncols / BLK_E * BLK_B }

/// Random NVFP4 weights `[n_experts, nrows, ncols]`; group scales in a sane UE4M3 range.
fn make_weights(n_experts: usize, nrows: usize, ncols: usize, seed: u64) -> Vec<u8> {
    let n_blk = n_experts * nrows * (ncols / BLK_E);
    let mut out = Vec::with_capacity(n_blk * BLK_B);
    let mut s = seed;
    for _ in 0..n_blk {
        for _ in 0..4 { out.push(0x28 + (rnd_byte(&mut s) % 0x18)); }
        for _ in 0..32 { out.push(rnd_byte(&mut s)); }
    }
    out
}

/// Dequantized f32 matrix `[nrows, ncols]` of every expert.
fn deq_experts(w: &[u8], n_experts: usize, nrows: usize, ncols: usize) -> Vec<Vec<f32>> {
    let rb = row_bytes(ncols);
    (0..n_experts).map(|e| {
        let mut m = vec![0f32; nrows * ncols];
        for r in 0..nrows {
            let base = (e * nrows + r) * rb;
            for b in 0..ncols / BLK_E {
                deq_block(&w[base + b * BLK_B..base + (b + 1) * BLK_B],
                          &mut m[r * ncols + b * BLK_E..r * ncols + (b + 1) * BLK_E]);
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

macro_rules! fp4_test {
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
/// `nt` tokens x N_USED pairs. `in_div` = N_USED (shared token input, gate_up) or 1 (down).
fn run_decode(name: &str, nrows: usize, ncols: usize, in_div: usize, nt: usize, seed: u64) {
    let gpu = GpuDevice::init().unwrap();
    let n_pairs = nt * N_USED;
    let n_in = n_pairs / in_div;
    let w = make_weights(N_EXPERTS, nrows, ncols, seed);
    let deq = deq_experts(&w, N_EXPERTS, nrows, ncols);
    let input = make_input(n_in * ncols, seed + 1);
    let mut ids: Vec<i32> = (0..n_pairs).map(|p| ((p * 3 + p / N_USED) % N_EXPERTS) as i32).collect();
    ids[1] = N_EXPERTS as i32; // bad id above range
    ids[n_pairs - 1] = -1; // bad id below range
    let stride = (nrows * row_bytes(ncols)) as i64;
    let scales: Vec<f32> = (0..N_EXPERTS).map(|e| 0.37 + 0.11 * e as f32).collect();

    let (d_w, d_ids, d_in, d_sc) = (h2d(&gpu, &w), h2d(&gpu, &ids), h2d(&gpu, &input), h2d(&gpu, &scales));
    let n_out = n_pairs * nrows;
    let sentinel = vec![f32::from_bits(0x7fc0_0001); n_out];
    let d_null = h2d(&gpu, &sentinel);
    let d_scaled = h2d(&gpu, &sentinel);
    let launch = |sc: *const f32, out: *mut f32| unsafe {
        dq::laiath_esimd_moe_fp4_matvec_byid(
            d_w.as_ptr(), d_ids.as_ptr(), stride, N_EXPERTS as i32, sc, d_in.as_ptr(),
            in_div as i32, out, nrows as i32, ncols as i32, n_pairs as i32, DT_NVFP4)
    };
    assert_eq!(launch(std::ptr::null(), d_null.as_mut_ptr()), 0);
    assert_eq!(launch(d_sc.as_ptr(), d_scaled.as_mut_ptr()), 0);
    gpu.sync();
    let out = d2h(&d_null, n_out);
    let outs = d2h(&d_scaled, n_out);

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
}

fp4_test!(fp4_decode_gate_up, {
    for nt in [1usize, 4] { run_decode("gate_up", FFN_X2, HIDDEN, N_USED, nt, 0x1100 + nt as u64); }
});

fp4_test!(fp4_decode_down, {
    for nt in [1usize, 4] { run_decode("down", HIDDEN, FFN, 1, nt, 0x2200 + nt as u64); }
});

/// Tile-height and K-tail coverage of the by-id kernel at short K (bpr <= 18: the short-K
/// config, R=1): nrows % 8 == 0, nrows % 8 != 0 even and nrows odd, with an odd block count
/// per row (the bpr % NB tail) and a single-block row (no full NB step).
fp4_test!(fp4_decode_odd_tiles, {
    for (nrows, ncols) in [(1160usize, 1088usize), (1150, 1088), (1151, 192), (1151, 64)] {
        for nt in [1usize, 4] {
            run_decode(&format!("odd_{nrows}x{ncols}"), nrows, ncols, 1, nt,
                       0x6600 + (nrows * 7 + ncols + nt) as u64);
        }
    }
});

/// Long-K (blocks per row > 18) row-tile fallbacks of the by-id kernel: every case of
/// fp4_decode_odd_tiles has bpr <= 18 and takes the short-K config, so the NB 2 path's R=2
/// (nrows % 8 != 0, even) and R=1 (odd nrows) tiles run here, with bpr 19 (one NB-tail block).
fp4_test!(fp4_decode_odd_tiles_long_k, {
    for (nrows, ncols) in [(1150usize, 1216usize), (1151, 1216)] {
        for nt in [1usize, 4] {
            run_decode(&format!("odd_lk_{nrows}x{ncols}"), nrows, ncols, 1, nt,
                       0x6700 + (nrows * 7 + ncols + nt) as u64);
        }
    }
});

// ---------------- prefill (chunked_bf16io) ----------------
struct Prefill {
    gpu: GpuDevice,
    d_w: DeviceBuffer<u8>,
    d_in: DeviceBuffer<u16>,
    nrows: usize,
    ncols: usize,
    rows: usize,
    stride: i64,
}

impl Prefill {
    fn new(w: &[u8], input_bf16: &[u16], nrows: usize, ncols: usize, rows: usize) -> Self {
        let gpu = GpuDevice::init().unwrap();
        let d_w = h2d(&gpu, w);
        let d_in = h2d(&gpu, input_bf16);
        Prefill { gpu, d_w, d_in, nrows, ncols, rows, stride: (nrows * row_bytes(ncols)) as i64 }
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
            dq::laiath_esimd_moe_fp4_chunked_bf16io(
                d_ch.as_ptr(), chunks.len() as i32, self.d_w.as_ptr(), self.stride,
                N_EXPERTS as i32, sc, self.d_in.as_ptr(), d_out.as_mut_ptr(),
                self.nrows as i32, self.ncols as i32, DT_NVFP4)
        };
        self.gpu.sync();
        (rc, d2h(&d_out, n_out))
    }
}

fn run_prefill(name: &str, nrows: usize, ncols: usize, nt: usize, seed: u64) {
    let w = make_weights(N_EXPERTS, nrows, ncols, seed);
    let deq = deq_experts(&w, N_EXPERTS, nrows, ncols);
    let input: Vec<u16> = make_input(nt * ncols, seed + 1).iter().map(|v| f32_to_bf16(*v)).collect();
    let input_f: Vec<f32> = input.iter().map(|b| bf16_to_f32(*b)).collect();
    let pf = Prefill::new(&w, &input, nrows, ncols, nt);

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

    // C-ORDER: re-chunk one expert's run (nt -> a + (nt - a)) is bit-identical
    let whole = [(2i32, 0i32, nt as i32)];
    let (rc, o_whole) = pf.run(&whole, None);
    assert_eq!(rc, 0);
    if nt > 1 {
        let b = nt / 2;
        let split = [(2i32, 0i32, b as i32), (2, b as i32, (nt - b) as i32)];
        let (rc, o_split) = pf.run(&split, None);
        assert_eq!(rc, 0);
        assert!(o_whole == o_split, "{name} nt={nt}: re-chunk {b}+{} differs from whole chunk", nt - b);
    }
    println!("[{name} prefill nt={nt}] re-chunk bit-identical");
}

/// C-ORDER: moving an expert to another weight slot (with its scale) leaves the output bits unchanged.
fn run_slot_move(nrows: usize, ncols: usize, nt: usize, seed: u64) {
    let w = make_weights(N_EXPERTS, nrows, ncols, seed);
    let eb = nrows * row_bytes(ncols);
    let perm = [2usize, 0, 3, 1]; // expert e lives at slot perm[e] in the moved pool
    let mut w2 = vec![0u8; w.len()];
    for e in 0..N_EXPERTS { w2[perm[e] * eb..(perm[e] + 1) * eb].copy_from_slice(&w[e * eb..(e + 1) * eb]); }
    let scales = [0.37f32, 0.48, 0.59, 0.70];
    let mut scales2 = [0f32; N_EXPERTS];
    for e in 0..N_EXPERTS { scales2[perm[e]] = scales[e]; }
    let input: Vec<u16> = make_input(nt * ncols, seed + 1).iter().map(|v| f32_to_bf16(*v)).collect();
    let pf1 = Prefill::new(&w, &input, nrows, ncols, nt);
    let pf2 = Prefill::new(&w2, &input, nrows, ncols, nt);
    let a = (nt / 2).max(1);
    let mut c1 = vec![(1i32, 0i32, a as i32)];
    if nt > a { c1.push((3, a as i32, (nt - a) as i32)); }
    let c2: Vec<(i32, i32, i32)> = c1.iter().map(|c| (perm[c.0 as usize] as i32, c.1, c.2)).collect();
    let (rc1, o1) = pf1.run(&c1, Some(&scales));
    let (rc2, o2) = pf2.run(&c2, Some(&scales2));
    assert_eq!((rc1, rc2), (0, 0));
    assert!(o1 == o2, "nt={nt}: expert-to-slot move changed the output bits");
    println!("[prefill nt={nt}] expert-to-slot move bit-identical");
}

fp4_test!(fp4_prefill_gate_up, {
    for nt in [1usize, 17, 37] { run_prefill("gate_up", FFN_X2, HIDDEN, nt, 0x3300 + nt as u64); }
});

fp4_test!(fp4_prefill_down, {
    for nt in [1usize, 17, 37] { run_prefill("down", HIDDEN, FFN, nt, 0x4400 + nt as u64); }
});

fp4_test!(fp4_prefill_slot_move, {
    for nt in [17usize, 37] { run_slot_move(FFN_X2, HIDDEN, nt, 0x5500 + nt as u64); }
});

// ---------------- unsupported arguments -> -4 ----------------
fp4_test!(fp4_unsupported_returns_minus4, {
    let gpu = GpuDevice::init().unwrap();
    let nrows = 8usize;
    let ncols_buf = 1024usize;
    let w = vec![0u8; nrows * row_bytes(ncols_buf)];
    let input = vec![0.5f32; ncols_buf];
    let ids = [0i32];
    let (d_w, d_in, d_ids) = (h2d(&gpu, &w), h2d(&gpu, &input), h2d(&gpu, &ids));
    let d_out = gpu.alloc::<f32>(nrows).unwrap();
    let call = |ncols: usize, dtype: i32, in_div: i32| unsafe {
        dq::laiath_esimd_moe_fp4_matvec_byid(
            d_w.as_ptr(), d_ids.as_ptr(), (nrows * row_bytes(ncols_buf)) as i64, 1,
            std::ptr::null(), d_in.as_ptr(), in_div, d_out.as_mut_ptr(),
            nrows as i32, ncols as i32, 1, dtype)
    };
    assert_eq!(call(1000, DT_NVFP4, 1), -4, "ncols % 64 != 0");
    assert_eq!(call(64, 13, 1), -4, "dtype 13");
    assert_eq!(call(64, DT_NVFP4, 0), -4, "in_div <= 0");

    // prefill: ncols % 64 and nrows % 8
    let chunks = [0i32, 0, 1];
    let d_ch = h2d(&gpu, &chunks);
    let in_b = vec![0u16; ncols_buf];
    let d_inb = h2d(&gpu, &in_b);
    let d_outb = gpu.alloc::<u16>(nrows).unwrap();
    let pcall = |nr: usize, ncols: usize, dtype: i32| unsafe {
        dq::laiath_esimd_moe_fp4_chunked_bf16io(
            d_ch.as_ptr(), 1, d_w.as_ptr(), (nrows * row_bytes(ncols_buf)) as i64, 1,
            std::ptr::null(), d_inb.as_ptr(), d_outb.as_mut_ptr(), nr as i32, ncols as i32, dtype)
    };
    assert_eq!(pcall(nrows, 1000, DT_NVFP4), -4, "prefill ncols % 64 != 0");
    assert_eq!(pcall(nrows, 64, 13), -4, "prefill dtype 13");
    assert_eq!(pcall(4, 64, DT_NVFP4), -4, "prefill nrows % 8 != 0");
    println!("[unsupported] -4 for ncols 1000, dtype 13, in_div 0, prefill nrows 4");
});

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
