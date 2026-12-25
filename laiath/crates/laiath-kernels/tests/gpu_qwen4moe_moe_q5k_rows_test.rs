// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP verify MoE block of a Q5_K gate/up, Q6_K down, Q8_0 shared-expert layer for m = 2..5 rows
//! (`laiath_qwen4moe_moe_q5k_decode_rows`, sycl/esimd_qwen4moe_moe_q5k_rows.cpp) against m calls of the AR m = 1
//! kernel (`laiath_qwen4moe_moe_q5k_decode`, sycl/esimd_qwen4moe_moe_q5k_decode.cpp).
//!
//! Real weights of Q5_K layers 32, 35, 37, 39 of the GGUF named by `LAIATH_Q4M_GGUF` (first shard), engine layout.
//! For every layer and m = 2..5, three input sets: independent N(0,1) rows (little expert overlap), correlated rows
//! (one base + 0.3 N(0,1) per row: partial overlap) and identical rows (full overlap); the expert union size of each
//! case is printed. Two contracts:
//! - Verify contract (dGPU kernel, 2 <= m <= 8, the union-major path; `LAIATH_Q4M_MOE_Q5K_ROWS_FMA=0` selects the bit-equal path
//!   instead): per row the top-8 expert SET equals the m = 1 call's and every field (out, logits, idx, wgt, act (8 x 512), sha, ssc, xr and xs) is within
//!   REL_TOL (of the row's largest magnitude per field) of the m = 1 call (tolerance, NOT bit-equal; xs, launch 1's
//!   32-group sums of xr for the bit-equal path's launch 2, is scratch the union-major path does not write and is
//!   not compared); row r is bitwise
//!   independent of m (m = 2..7 vs the m = 8 call on the same first rows) and of the other rows' contents (other rows
//!   replaced); a second call is bit-identical (R2R).
//! - Every other m (and the PTL iGPU kernel): every field has the same bits as the m = 1 call on that row; a second
//!   rows call is bit-identical.
//! m = 81 returns -4. Duplicate-expert case: m = 3 with row 1 all NaN (its top-8 falls back to expert 0 in all 8
//! slots), rows scratch pre-filled with a sentinel: every slot of every row is written and matches the m = 1 call
//! (bitwise or within REL_TOL, per contract). After every rows call the arrival tickets are 0.
//! `qwen4moe_moe_q5k_decode_rows_timing`: layer 35, 200 queued rows calls against 200 x m queued m = 1 calls (wall
//! time over a final sync, per call), printed as `Q5K-ROWS-TIMING`.
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_qwen4moe_moe_q5k_rows_test -- --ignored --nocapture --test-threads 1

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::{laiath_qwen4moe_moe_q5k_decode, laiath_qwen4moe_moe_q5k_decode_rows, MOE_Q5K_DECODE_SHAPE,
    Q4M_MOE_CTR_WORDS};
use laiath_model::gguf::GgufFile;

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const HIDDEN: usize = 2048;
const FFN: usize = 512;
const NEXP: usize = 256;
const K: usize = 8;
const Q5_BLK: usize = 176;
const Q6_BLK: usize = 210;
const Q8_BLK: usize = 34;
const DT_Q5_K: u32 = 13;
const DT_Q6_K: u32 = 14;
const DT_Q8_0: u32 = 8;
const M_MAX: usize = 20;
/// Row counts checked (KD-MOE: the row cap 20 by row groups of 5; 6, 12 and 20 cross group boundaries).
const MS: [usize; 9] = [2, 3, 4, 5, 6, 7, 8, 12, 20];
const SENTINEL: u32 = 0x7fa5_a5a5;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn normal(&mut self) -> f32 {
        let u1 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}

fn d2h<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).unwrap();
    h
}

fn read_tensor(gguf: &GgufFile, name: &str, dtype: u32, nbytes: usize) -> Vec<u8> {
    let t = gguf.tensor_info(name).unwrap_or_else(|| panic!("tensor {name} missing"));
    assert_eq!(t.dtype, dtype, "{name}: dtype {} != {dtype}", t.dtype);
    let (path, off) = gguf.tensor_location(t);
    let mut f = std::fs::File::open(path).expect("open shard");
    f.seek(SeekFrom::Start(off)).unwrap();
    let mut b = vec![0u8; nbytes];
    f.read_exact(&mut b).unwrap();
    b
}

fn planes(b: &[u8], blk: usize, fields: &[(usize, usize)]) -> Vec<Vec<u8>> {
    assert_eq!(b.len() % blk, 0);
    fields.iter().map(|&(o, w)| b.chunks_exact(blk).flat_map(|c| c[o..o + w].iter().copied()).collect()).collect()
}

fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

/// One layer on the device in the engine's layout (bf16 router, Q5_K SOA planes with legacy qh, Q6_K SOA, Q8_0 SOA).
struct Layer {
    router: DeviceBuffer<u16>,
    gate: Vec<DeviceBuffer<u8>>, // d, dmin, scales, qh, qs
    up: Vec<DeviceBuffer<u8>>,
    down: Vec<DeviceBuffer<u8>>, // ql, qh, scales, d
    shg: Vec<DeviceBuffer<u8>>,  // scales, values
    shu: Vec<DeviceBuffer<u8>>,
    shd: Vec<DeviceBuffer<u8>>,
    gis: DeviceBuffer<f32>,
}

const Q5K_FIELDS: [(usize, usize); 5] = [(0, 2), (2, 2), (4, 12), (16, 32), (48, 128)];
const Q6K_FIELDS: [(usize, usize); 4] = [(0, 128), (128, 64), (192, 16), (208, 2)];

fn load_layer(gpu: &GpuDevice, gguf: &GgufFile, l: usize) -> Layer {
    let n = |s: &str| format!("blk.{l}.{s}.weight");
    let gub = NEXP * FFN * (HIDDEN / 256) * Q5_BLK;
    let up8 = |v: Vec<Vec<u8>>| v.iter().map(|p| upload(gpu, p)).collect::<Vec<_>>();
    let q8 = |b: Vec<u8>| up8(planes(&b, Q8_BLK, &[(0, 2), (2, 32)]));
    let router_f32 = upload(gpu, &f32s(&read_tensor(gguf, &n("ffn_gate_inp"), 0, NEXP * HIDDEN * 4)));
    let router = gpu.alloc::<u16>(NEXP * HIDDEN).unwrap();
    // Engine router layout: gate_inp_bf16 = laiath_esimd_f32_to_bf16_copy(gate_inp) (weights.rs).
    assert_eq!(unsafe { ew::laiath_esimd_f32_to_bf16_copy(router_f32.as_ptr(), router.as_mut_ptr(), (NEXP * HIDDEN) as i32) }, 0);
    gpu.sync();
    Layer {
        router,
        gate: up8(planes(&read_tensor(gguf, &n("ffn_gate_exps"), DT_Q5_K, gub), Q5_BLK, &Q5K_FIELDS)),
        up: up8(planes(&read_tensor(gguf, &n("ffn_up_exps"), DT_Q5_K, gub), Q5_BLK, &Q5K_FIELDS)),
        down: up8(planes(&read_tensor(gguf, &n("ffn_down_exps"), DT_Q6_K, NEXP * HIDDEN * (FFN / 256) * Q6_BLK), Q6_BLK, &Q6K_FIELDS)),
        shg: q8(read_tensor(gguf, &n("ffn_gate_shexp"), DT_Q8_0, FFN * (HIDDEN / 32) * Q8_BLK)),
        shu: q8(read_tensor(gguf, &n("ffn_up_shexp"), DT_Q8_0, FFN * (HIDDEN / 32) * Q8_BLK)),
        shd: q8(read_tensor(gguf, &n("ffn_down_shexp"), DT_Q8_0, HIDDEN * (FFN / 32) * Q8_BLK)),
        gis: upload(gpu, &f32s(&read_tensor(gguf, &n("ffn_gate_inp_shexp"), 0, HIDDEN * 4))),
    }
}

/// Scratch for `rows` rows (the m = 1 call uses rows = 1).
struct Scratch {
    out: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    idx: DeviceBuffer<i32>,
    wgt: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    sha: DeviceBuffer<f32>,
    ssc: DeviceBuffer<f32>,
    xr: DeviceBuffer<f32>,
    xs: DeviceBuffer<f32>,
    ctr: DeviceBuffer<u32>,
}

impl Scratch {
    fn new(gpu: &GpuDevice, rows: usize) -> Self {
        Scratch {
            out: gpu.alloc(rows * HIDDEN).unwrap(), logits: gpu.alloc(rows * NEXP).unwrap(),
            idx: gpu.alloc(rows * K).unwrap(), wgt: gpu.alloc(rows * K).unwrap(), act: gpu.alloc(rows * K * FFN).unwrap(),
            sha: gpu.alloc(rows * FFN).unwrap(), ssc: gpu.alloc(rows).unwrap(), xr: gpu.alloc(rows * HIDDEN).unwrap(),
            xs: gpu.alloc(rows * (HIDDEN / 32)).unwrap(), ctr: upload(gpu, &[0u32; Q4M_MOE_CTR_WORDS]),
        }
    }
    /// Every buffer filled with the SENTINEL bit pattern (idx with -1; the tickets stay 0).
    fn poison(&self, rows: usize) {
        let f = |b: &DeviceBuffer<f32>, n: usize| b.copy_from_host(&vec![f32::from_bits(SENTINEL); n]).unwrap();
        f(&self.out, rows * HIDDEN); f(&self.logits, rows * NEXP); f(&self.wgt, rows * K);
        f(&self.act, rows * K * FFN); f(&self.sha, rows * FFN); f(&self.ssc, rows); f(&self.xr, rows * HIDDEN);
        f(&self.xs, rows * (HIDDEN / 32));
        self.idx.copy_from_host(&vec![-1i32; rows * K]).unwrap();
    }
    /// Host copy of row r of every buffer, in a fixed field order.
    fn row(&self, rows: usize, r: usize) -> Vec<(&'static str, Vec<u32>)> {
        fn sl<T: Copy + Default>(b: &DeviceBuffer<T>, rows: usize, w: usize, r: usize, f: impl Fn(T) -> u32) -> Vec<u32> {
            d2h(b, rows * w)[r * w..(r + 1) * w].iter().map(|&v| f(v)).collect()
        }
        vec![
            ("out", sl(&self.out, rows, HIDDEN, r, f32::to_bits)),
            ("logits", sl(&self.logits, rows, NEXP, r, f32::to_bits)),
            ("idx", sl(&self.idx, rows, K, r, |v: i32| v as u32)),
            ("wgt", sl(&self.wgt, rows, K, r, f32::to_bits)),
            ("act", sl(&self.act, rows, K * FFN, r, f32::to_bits)),
            ("sha", sl(&self.sha, rows, FFN, r, f32::to_bits)),
            ("ssc", sl(&self.ssc, rows, 1, r, f32::to_bits)),
            ("xr", sl(&self.xr, rows, HIDDEN, r, f32::to_bits)),
            ("xs", sl(&self.xs, rows, HIDDEN / 32, r, f32::to_bits)),
        ]
    }
}

/// m = 0: the AR m = 1 kernel on one row; m >= 1: the rows kernel.
fn call(w: &Layer, s: &Scratch, x: *const f32, m: usize) -> i32 {
    let (hidden, ffn, n_experts, k) = MOE_Q5K_DECODE_SHAPE;
    let h = |v: &Vec<DeviceBuffer<u8>>, i: usize| v[i].as_ptr() as *const u16;
    let b = |v: &Vec<DeviceBuffer<u8>>, i: usize| v[i].as_ptr();
    let c = |v: &Vec<DeviceBuffer<u8>>| v[1].as_ptr() as *const i8;
    unsafe {
        if m == 0 {
            laiath_qwen4moe_moe_q5k_decode(
                x, w.router.as_ptr(),
                h(&w.gate, 0), h(&w.gate, 1), b(&w.gate, 2), b(&w.gate, 3), b(&w.gate, 4),
                h(&w.up, 0), h(&w.up, 1), b(&w.up, 2), b(&w.up, 3), b(&w.up, 4),
                b(&w.down, 0), b(&w.down, 1), w.down[2].as_ptr() as *const i8, h(&w.down, 3),
                h(&w.shg, 0), c(&w.shg), h(&w.shu, 0), c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(),
                s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), s.act.as_mut_ptr(),
                s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), s.xs.as_mut_ptr(), s.ctr.as_mut_ptr(),
                hidden as i32, ffn as i32, n_experts as i32, k as i32)
        } else {
            laiath_qwen4moe_moe_q5k_decode_rows(
                x, w.router.as_ptr(),
                h(&w.gate, 0), h(&w.gate, 1), b(&w.gate, 2), b(&w.gate, 3), b(&w.gate, 4),
                h(&w.up, 0), h(&w.up, 1), b(&w.up, 2), b(&w.up, 3), b(&w.up, 4),
                b(&w.down, 0), b(&w.down, 1), w.down[2].as_ptr() as *const i8, h(&w.down, 3),
                h(&w.shg, 0), c(&w.shg), h(&w.shu, 0), c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(),
                s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), s.act.as_mut_ptr(),
                s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), s.xs.as_mut_ptr(), s.ctr.as_mut_ptr(),
                hidden as i32, ffn as i32, n_experts as i32, k as i32, m as i32)
        }
    }
}

/// m input rows of one of the three sets (0 independent, 1 correlated, 2 identical).
fn inputs(set: usize, m: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let base: Vec<f32> = (0..HIDDEN).map(|_| rng.normal()).collect();
    let mut v = Vec::with_capacity(m * HIDDEN);
    for r in 0..m {
        for i in 0..HIDDEN {
            v.push(match set {
                0 => if r == 0 { base[i] } else { rng.normal() },
                1 => base[i] + 0.3 * rng.normal(),
                _ => base[i],
            });
        }
    }
    v
}

fn open() -> (GgufFile, GpuDevice) {
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    (GgufFile::open(&path).expect("open gguf"), GpuDevice::init().expect("GPU init"))
}

/// Verify contract (tolerance + m-invariance + R2R) instead of bit-equal-to-m = 1: the dGPU kernel's union-major
/// path for 2 <= m <= 8 (on unless `LAIATH_Q4M_MOE_Q5K_ROWS_FMA=0`).
fn relaxed(m: usize) -> bool {
    !laiath_kernels::gpu::q4m_igpu_batch_kernels()
        && (2..=8).contains(&m)
        && std::env::var("LAIATH_Q4M_MOE_Q5K_ROWS_FMA").map(|v| !v.starts_with('0')).unwrap_or(true)
}

/// Relative tolerance of the verify contract (measured max deviation of the rows path vs the f64 oracle ~2e-6
/// absolute / ~5e-7 of the row's largest output, same order as the m = 1 kernel's).
const REL_TOL: f32 = 1e-5;

/// Field-level tolerance check: NaN positions equal, max |a - b| <= REL_TOL * max(|a|) (+ tiny absolute floor).
fn within_tol(name: &str, a: &[u32], b: &[u32]) -> Option<String> {
    let fa: Vec<f32> = a.iter().map(|&v| f32::from_bits(v)).collect();
    let fb: Vec<f32> = b.iter().map(|&v| f32::from_bits(v)).collect();
    let scale = fa.iter().filter(|v| v.is_finite()).fold(0.0f32, |m, v| m.max(v.abs()));
    let mut worst = 0.0f32;
    for (i, (p, q)) in fa.iter().zip(&fb).enumerate() {
        if p.is_nan() != q.is_nan() { return Some(format!("{name}: NaN mismatch at {i} (m=1 {p} rows {q})")); }
        if p.is_nan() { continue; }
        worst = worst.max((p - q).abs());
    }
    if worst > REL_TOL * scale + 1e-30 { Some(format!("{name}: max |diff| {worst:e} > {REL_TOL:e} x {scale:e}")) } else { None }
}

/// Field the union-major path does not write (launch-1 scratch of the bit-equal path; the engine passes a generic MoE
/// scratch buffer and never reads it back): not part of the verify contract.
const UNCHECKED: &str = "xs";

/// Row r of the m = 1 call (want) vs row r of the rows call (got) under the verify contract: same top-8 set, every
/// slot written, every field within tolerance.
fn check_relaxed(want: &[(&'static str, Vec<u32>)], got: &[(&'static str, Vec<u32>)]) -> Vec<String> {
    let mut diffs = Vec::new();
    let (wi, gi) = (&want[2].1, &got[2].1);
    let (mut ws, mut gs) = (wi.clone(), gi.clone());
    ws.sort_unstable();
    gs.sort_unstable();
    if ws != gs { diffs.push(format!("idx sets differ: m=1 {wi:?} rows {gi:?}")); return diffs; }
    for ((name, a), (_, b)) in want.iter().zip(got) {
        if *name == "idx" || *name == UNCHECKED { continue; }
        if let Some(i) = b.iter().position(|&v| v == SENTINEL) { diffs.push(format!("{name}: element {i} never written (sentinel)")); }
        if let Some(d) = within_tol(name, a, b) { diffs.push(d); }
    }
    diffs
}

/// Verify contract, row side: row r of the m = 8 call is bitwise equal to row r of the m = 2..7 calls on the same first
/// rows, and to row r of an m = 8 call whose other rows were replaced by another input set.
fn check_invariance(gpu: &GpuDevice, w: &Layer, sm: &Scratch, sm2: &Scratch, l: usize) {
    for set in 0..3 {
        let x8h = inputs(set, 8, (9000 + l * 10 + set) as u64);
        let x8 = upload(gpu, &x8h);
        assert_eq!(call(w, sm, x8.as_ptr(), 8), 0);
        gpu.sync();
        let refr: Vec<_> = (0..8).map(|r| sm.row(M_MAX, r)).collect();
        for m in 2..8 {
            if !relaxed(m) { continue; }
            sm2.poison(M_MAX);
            assert_eq!(call(w, sm2, x8.as_ptr(), m), 0);
            gpu.sync();
            for r in 0..m {
                for ((name, a), (_, b)) in refr[r].iter().zip(sm2.row(M_MAX, r).iter()) {
                    if *name == UNCHECKED { continue; }
                    assert_eq!(a, b, "m-invariance: layer {l} set {set} m {m} row {r} field {name} differs from the m = 8 call");
                }
            }
        }
        for r in [0usize, 3, 7] {
            let mut xo = inputs((set + 1) % 3, 8, (7777 + l * 10 + r) as u64);
            xo[r * HIDDEN..(r + 1) * HIDDEN].copy_from_slice(&x8h[r * HIDDEN..(r + 1) * HIDDEN]);
            let xod = upload(gpu, &xo);
            assert_eq!(call(w, sm2, xod.as_ptr(), 8), 0);
            gpu.sync();
            for ((name, a), (_, b)) in refr[r].iter().zip(sm2.row(M_MAX, r).iter()) {
                if *name == UNCHECKED { continue; }
                assert_eq!(a, b, "row independence: layer {l} set {set} row {r} field {name} changed with the other rows");
            }
        }
        println!("Q5K-ROWS-INV layer={l} set={set} m-invariance (2..8) + other-row independence bitwise");
    }
    // Verify contract, serving case: row r of a verify batch must not depend on its position in the batch, on m or
    // on the other rows, while every row has its OWN top-8 (serving: the rows of a DFlash2 / MTP verify are
    // different tokens, and a token verified at row 3 of an m = 7 call is re-verified at row 0 of the next call).
    // The m-invariance check above keeps row r at index r and the other-row check keeps m = 8, so neither saw that
    // the union-major path computed row 0 differently from rows >= 1 (per-row mul + add fused into a mad only in
    // some unrolled row copies). Here: target rows placed at every position of m = 2..8 calls, the other rows drawn
    // from a pool of independent rows (distinct experts) and near-duplicates of the targets (shared experts); every
    // field of the target row bitwise equal to the (m = 2, position 0) call.
    if relaxed(2) {
        let mut rng = Rng::new(0x5eed_0000 + l as u64);
        const NPOOL: usize = 32;
        let mut pool = vec![0.0f32; NPOOL * HIDDEN];
        for p in 0..NPOOL {
            for i in 0..HIDDEN {
                pool[p * HIDDEN + i] = if p < 24 { rng.normal() } else { pool[(p - 24) * HIDDEN + i] + 0.2 * rng.normal() };
            }
        }
        let mut union = std::collections::BTreeSet::new();
        for t in 0..2usize {
            let mut batch = |m: usize, pos: usize, rng: &mut Rng| -> Vec<(&'static str, Vec<u32>)> {
                let mut xh = vec![0.0f32; m * HIDDEN];
                for q in 0..m {
                    let src = if q == pos { t } else { let s = (rng.next() % NPOOL as u64) as usize; if s == t { (s + 1) % NPOOL } else { s } };
                    xh[q * HIDDEN..(q + 1) * HIDDEN].copy_from_slice(&pool[src * HIDDEN..(src + 1) * HIDDEN]);
                }
                let x = upload(gpu, &xh);
                sm2.poison(M_MAX);
                assert_eq!(call(w, sm2, x.as_ptr(), m), 0, "row-position rc layer {l} m {m} pos {pos}");
                gpu.sync();
                for r in 0..m { for &e in &sm2.row(M_MAX, r)[2].1 { union.insert(e); } }
                sm2.row(M_MAX, pos)
            };
            let refr = batch(2, 0, &mut rng);
            for m in 2..=8usize {
                if !relaxed(m) { continue; }
                for pos in 0..m {
                    let got = batch(m, pos, &mut rng);
                    for ((name, a), (_, b)) in refr.iter().zip(got.iter()) {
                        let n = a.iter().zip(b).filter(|(p, q)| p != q).count();
                        assert_eq!(n, 0, "row-position invariance: layer {l} target {t} m {m} pos {pos} field {name}: {n} of {} words differ from the (m = 2, pos 0) call", a.len());
                    }
                }
            }
        }
        println!("Q5K-ROWS-POS layer={l} distinct-routing rows at every position of m = 2..8 (union {} experts): bitwise", union.len());
    }
}

/// Rows call on `x` (m rows) twice (poisoned scratch first), then the m = 1 call per row: every field of every row
/// bit-equal (within tolerance under the verify contract) and the second rows call identical (R2R). Returns the
/// expert union size.
fn check_case(gpu: &GpuDevice, w: &Layer, s1: &Scratch, sm: &Scratch, sm2: &Scratch, xh: &[f32], m: usize, tag: &str) -> usize {
    let x = upload(gpu, xh);
    sm.poison(M_MAX);
    sm2.poison(M_MAX);
    assert_eq!(call(w, sm, x.as_ptr(), m), 0, "rows rc {tag}");
    assert_eq!(call(w, sm2, x.as_ptr(), m), 0);
    gpu.sync();
    assert!(d2h(&sm.ctr, Q4M_MOE_CTR_WORDS).iter().all(|&c| c == 0), "{tag}: arrival tickets not reset");
    let mut union = std::collections::BTreeSet::new();
    for r in 0..m {
        assert_eq!(call(w, s1, unsafe { x.as_ptr().add(r * HIDDEN) }, 0), 0);
        gpu.sync();
        let want = s1.row(1, 0);
        let got = sm.row(M_MAX, r);
        let again = sm2.row(M_MAX, r);
        let mut diffs = if relaxed(m) { check_relaxed(&want, &got) } else { Vec::new() };
        for ((name, a), ((_, b), (_, c))) in want.iter().zip(got.iter().zip(again.iter())) {
            if !relaxed(m) {
                let n = a.iter().zip(b).filter(|(p, q)| p != q).count();
                if let Some(i) = a.iter().zip(b).position(|(p, q)| p != q) {
                    diffs.push(format!("{name}: {n} of {} differ, first at {i} (m=1 {:#x} rows {:#x})", a.len(), a[i], b[i]));
                }
            }
            assert_eq!(b, c, "{tag} row {r} field {name}: second rows call differs (R2R)");
        }
        assert!(diffs.is_empty(), "{tag} row {r}: {}", diffs.join(" | "));
        for &e in &want[2].1 { union.insert(e); }
    }
    union.len()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_moe_q5k_decode_rows_bit_equal_m1() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(MOE_Q5K_DECODE_SHAPE, (HIDDEN, FFN, NEXP, K));
    let (gguf, gpu) = open();
    let s1 = Scratch::new(&gpu, 1);
    let sm = Scratch::new(&gpu, M_MAX);
    let sm2 = Scratch::new(&gpu, M_MAX);
    let mut cases = 0;
    for &l in &[32usize, 35, 37, 39] {
        let w = load_layer(&gpu, &gguf, l);
        for m in MS {
            for set in 0..3 {
                let xh = inputs(set, m, (l * 100 + m * 10 + set) as u64);
                let tag = format!("layer {l} m {m} set {set}");
                let u = check_case(&gpu, &w, &s1, &sm, &sm2, &xh, m, &tag);
                println!("Q5K-ROWS-EQ layer={l} m={m} set={set} union={u} of {} {}", m * K,
                         if relaxed(m) { "within tolerance + R2R" } else { "bit-equal" });
                cases += 1;
            }
        }
        if relaxed(8) {
            check_invariance(&gpu, &w, &sm, &sm2, l);
        }
        if l == 32 {
            // Duplicate experts: row 1 all NaN -> its top-8 is expert 0 in every slot.
            let mut xh = inputs(1, 3, 4242);
            for v in &mut xh[HIDDEN..2 * HIDDEN] { *v = f32::NAN; }
            check_case(&gpu, &w, &s1, &sm, &sm2, &xh, 3, "layer 32 m 3 nan-row");
            let idx = d2h(&sm.idx, M_MAX * K);
            assert!(idx[K..2 * K].iter().all(|&e| e == 0), "nan row: expected the expert-0 fallback in all slots, got {:?}", &idx[K..2 * K]);
            println!("Q5K-ROWS-EQ layer=32 m=3 nan-row duplicate-expert slots {}",
                     if relaxed(3) { "within tolerance" } else { "bit-equal" });
            cases += 1;
        }
    }
    // -4 contract: m outside 2..=20.
    let x = upload(&gpu, &inputs(0, M_MAX + 1, 1));
    let w = load_layer(&gpu, &gguf, 32);
    let big = Scratch::new(&gpu, M_MAX + 1);
    // KB2 (MTP batch) raised the range to 1..=80 (gpu_qwen4moe_batch_moe_test.rs covers m = 1 and 6..=80).
    assert_eq!(call(&w, &big, x.as_ptr(), 81), -4, "m = 81 must be refused (no launch)");
    // d-b70-igpu-dgpu-split: main's kernel (`*_dgpu`, every device but PTL) keeps main's 2..=20 contract.
    if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        assert_eq!(call(&w, &big, x.as_ptr(), 1), -4, "dGPU kernel: m = 1 must be refused");
        assert_eq!(call(&w, &big, x.as_ptr(), M_MAX + 1), -4, "dGPU kernel: m = 21 must be refused");
        println!("dGPU kernel: m 1 and 21 refused (main's contract)");
    }
    println!("Q5K-ROWS-EQ cases={cases} all pass (verify contract for dGPU 2..=8, bit-equal otherwise)");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="structural",
)]
#[test]
#[ignore]
fn qwen4moe_moe_q5k_decode_rows_timing() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (gguf, gpu) = open();
    let w = load_layer(&gpu, &gguf, 35);
    let s1 = Scratch::new(&gpu, 1);
    let sm = Scratch::new(&gpu, M_MAX);
    const N: usize = 200;
    for m in MS {
        for set in [0usize, 1] {
            let x = upload(&gpu, &inputs(set, m, 77 + m as u64));
            for _ in 0..10 {
                assert_eq!(call(&w, &sm, x.as_ptr(), m), 0);
            }
            gpu.sync();
            let t = std::time::Instant::now();
            for _ in 0..N {
                assert_eq!(call(&w, &sm, x.as_ptr(), m), 0);
            }
            gpu.sync();
            let rows_us = t.elapsed().as_secs_f64() * 1e6 / N as f64;
            let t = std::time::Instant::now();
            for _ in 0..N {
                for r in 0..m {
                    assert_eq!(call(&w, &s1, unsafe { x.as_ptr().add(r * HIDDEN) }, 0), 0);
                }
            }
            gpu.sync();
            let per_row_us = t.elapsed().as_secs_f64() * 1e6 / N as f64;
            let idx = d2h(&sm.idx, M_MAX * K);
            let union: std::collections::BTreeSet<i32> = idx[..m * K].iter().copied().collect();
            println!("Q5K-ROWS-TIMING layer=35 m={m} set={set} union={} rows_us={rows_us:.1} m_x_m1_us={per_row_us:.1} ratio={:.3}",
                     union.len(), rows_us / per_row_us);
        }
    }
}
