// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP verify MoE block of a Q4_K gate/up, Q5_K down, Q8_0 shared-expert layer for m = 2..20 rows
//! (`laiath_qwen4moe_moe_q4k_decode_rows`, sycl/esimd_qwen4moe_moe_kq_rows.cpp; dGPU: dgpu_esimd_qwen4moe_moe_kq_rows.cpp)
//! against m calls of the AR m = 1 kernel (`laiath_qwen4moe_moe_q4k_decode`, sycl/esimd_qwen4moe_moe_kq_decode.cpp,
//! unchanged).
//!
//! Real weights of Q4_K layers 8, 19, 25, 31 of the GGUF named by `LAIATH_Q4M_GGUF` (first shard), engine layout.
//! For every layer and m, three input sets: independent N(0,1) rows (little expert overlap), correlated rows
//! (one base + 0.3 N(0,1) per row: partial overlap) and identical rows (full overlap); the expert union size of each
//! case is printed. Two contracts:
//! - Verify contract (dGPU kernel, 2 <= m <= 8, the union-major FMA path; `LAIATH_Q4M_MOE_ROWS_FMA=0` selects the
//!   bit-equal path instead): per row the top-8 expert SET equals the m = 1 call's, and out / logits / wgt / act /
//!   sha / ssc / xr are within REL_TOL (of the row's largest magnitude per field) of the m = 1 call (tolerance, NOT
//!   bit-equal); row r is bitwise independent of m (m = 2..7 vs the m = 8 call on the same first rows) and of the
//!   other rows' contents (other rows replaced); a second call is bit-identical (R2R).
//! - Every other m (and the PTL iGPU kernel): out, idx, wgt, act, sha, ssc, xr and logits have the same bits as the
//!   m = 1 call on that row; a second rows call is bit-identical.
//! m = 81 returns -4. Duplicate-expert case: m = 3 with row 1 all NaN (top-8 falls back to expert 0 in all 8 slots),
//! rows scratch poisoned: every slot is written and matches the m = 1 call (bitwise or within REL_TOL, per contract).
//! `qwen4moe_moe_q4k_decode_rows_timing`: layer 19, correlated rows, 200 queued calls of the rows kernel against
//! 200 x m queued m = 1 calls (wall time over a final sync, per call), printed as `ROWS-TIMING`.
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_qwen4moe_moe_kq_rows_test -- --ignored --nocapture --test-threads 1

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::{
    laiath_qwen4moe_moe_q4k_decode, laiath_qwen4moe_moe_q4k_decode_rows, q4k_rows_test_launch_mask, MOE_Q4K_DECODE_SHAPE,
};
use laiath_model::gguf::GgufFile;

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const HIDDEN: usize = 2048;
const FFN: usize = 512;
const NEXP: usize = 256;
const K: usize = 8;
const Q4_BLK: usize = 144;
const Q5_BLK: usize = 176;
const Q8_BLK: usize = 34;
const DT_Q4_K: u32 = 12;
const DT_Q5_K: u32 = 13;
const DT_Q8_0: u32 = 8;
const M_MAX: usize = 20;
/// Row counts checked (KD-MOE: the row cap 20 by row groups of 5; 6, 12 and 20 cross group boundaries).
const MS: [usize; 9] = [2, 3, 4, 5, 6, 7, 8, 12, 20];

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

/// One layer on the device in the engine's layout.
struct Layer {
    router: DeviceBuffer<u16>,
    gate: Vec<DeviceBuffer<u8>>, // d, dmin, scales, qs
    up: Vec<DeviceBuffer<u8>>,
    down: Vec<DeviceBuffer<u8>>, // d, dmin, scales, qh, qs
    shg: Vec<DeviceBuffer<u8>>,  // scales, values
    shu: Vec<DeviceBuffer<u8>>,
    shd: Vec<DeviceBuffer<u8>>,
    gis: DeviceBuffer<f32>,
}

const Q4K_FIELDS: [(usize, usize); 4] = [(0, 2), (2, 2), (4, 12), (16, 128)];
const Q5K_FIELDS: [(usize, usize); 5] = [(0, 2), (2, 2), (4, 12), (16, 32), (48, 128)];

fn load_layer(gpu: &GpuDevice, gguf: &GgufFile, l: usize) -> Layer {
    let n = |s: &str| format!("blk.{l}.{s}.weight");
    let gub = NEXP * FFN * (HIDDEN / 256) * Q4_BLK;
    let up8 = |v: Vec<Vec<u8>>| v.iter().map(|p| upload(gpu, p)).collect::<Vec<_>>();
    let q8 = |b: &[u8]| up8(planes(b, Q8_BLK, &[(0, 2), (2, 32)]));
    let router_host = f32s(&read_tensor(gguf, &n("ffn_gate_inp"), 0, NEXP * HIDDEN * 4));
    let router_f32 = upload(gpu, &router_host);
    let router = gpu.alloc::<u16>(NEXP * HIDDEN).unwrap();
    // Engine router layout: gate_inp_bf16 = laiath_esimd_f32_to_bf16_copy(gate_inp) (weights.rs).
    assert_eq!(unsafe { ew::laiath_esimd_f32_to_bf16_copy(router_f32.as_ptr(), router.as_mut_ptr(), (NEXP * HIDDEN) as i32) }, 0);
    gpu.sync();
    Layer {
        router,
        gate: up8(planes(&read_tensor(gguf, &n("ffn_gate_exps"), DT_Q4_K, gub), Q4_BLK, &Q4K_FIELDS)),
        up: up8(planes(&read_tensor(gguf, &n("ffn_up_exps"), DT_Q4_K, gub), Q4_BLK, &Q4K_FIELDS)),
        down: up8(planes(&read_tensor(gguf, &n("ffn_down_exps"), DT_Q5_K, NEXP * HIDDEN * (FFN / 256) * Q5_BLK), Q5_BLK, &Q5K_FIELDS)),
        shg: q8(&read_tensor(gguf, &n("ffn_gate_shexp"), DT_Q8_0, FFN * (HIDDEN / 32) * Q8_BLK)),
        shu: q8(&read_tensor(gguf, &n("ffn_up_shexp"), DT_Q8_0, FFN * (HIDDEN / 32) * Q8_BLK)),
        shd: q8(&read_tensor(gguf, &n("ffn_down_shexp"), DT_Q8_0, HIDDEN * (FFN / 32) * Q8_BLK)),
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
}

impl Scratch {
    fn new(gpu: &GpuDevice, rows: usize) -> Self {
        Scratch {
            out: gpu.alloc(rows * HIDDEN).unwrap(), logits: gpu.alloc(rows * NEXP).unwrap(),
            idx: gpu.alloc(rows * K).unwrap(), wgt: gpu.alloc(rows * K).unwrap(), act: gpu.alloc(rows * K * FFN).unwrap(),
            sha: gpu.alloc(rows * FFN).unwrap(), ssc: gpu.alloc(rows).unwrap(), xr: gpu.alloc(rows * HIDDEN).unwrap(),
        }
    }
    /// Every buffer filled with a sentinel bit pattern (idx with -1), so a slot the kernel never writes shows.
    fn poison(&self, rows: usize) {
        let f = |b: &DeviceBuffer<f32>, n: usize| b.copy_from_host(&vec![f32::from_bits(0x7fa5_a5a5); n]).unwrap();
        f(&self.out, rows * HIDDEN); f(&self.logits, rows * NEXP); f(&self.wgt, rows * K);
        f(&self.act, rows * K * FFN); f(&self.sha, rows * FFN); f(&self.ssc, rows); f(&self.xr, rows * HIDDEN);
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
        ]
    }
}

fn call(w: &Layer, s: &Scratch, x: *const f32, m: usize) -> i32 {
    let (hidden, ffn, n_experts, k) = MOE_Q4K_DECODE_SHAPE;
    let h = |v: &Vec<DeviceBuffer<u8>>, i: usize| v[i].as_ptr() as *const u16;
    let b = |v: &Vec<DeviceBuffer<u8>>, i: usize| v[i].as_ptr();
    let c = |v: &Vec<DeviceBuffer<u8>>| v[1].as_ptr() as *const i8;
    unsafe {
        if m == 0 {
            laiath_qwen4moe_moe_q4k_decode(
                x, w.router.as_ptr(),
                h(&w.gate, 0), h(&w.gate, 1), b(&w.gate, 2), b(&w.gate, 3),
                h(&w.up, 0), h(&w.up, 1), b(&w.up, 2), b(&w.up, 3),
                h(&w.down, 0), h(&w.down, 1), b(&w.down, 2), b(&w.down, 3), b(&w.down, 4),
                h(&w.shg, 0), c(&w.shg), h(&w.shu, 0), c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(),
                s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), s.act.as_mut_ptr(),
                s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(),
                hidden as i32, ffn as i32, n_experts as i32, k as i32)
        } else {
            laiath_qwen4moe_moe_q4k_decode_rows(
                x, w.router.as_ptr(),
                h(&w.gate, 0), h(&w.gate, 1), b(&w.gate, 2), b(&w.gate, 3),
                h(&w.up, 0), h(&w.up, 1), b(&w.up, 2), b(&w.up, 3),
                h(&w.down, 0), h(&w.down, 1), b(&w.down, 2), b(&w.down, 3), b(&w.down, 4),
                h(&w.shg, 0), c(&w.shg), h(&w.shu, 0), c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(),
                s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), s.act.as_mut_ptr(),
                s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(),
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
/// path for 2 <= m <= 8 (on unless `LAIATH_Q4M_MOE_ROWS_FMA=0`).
fn relaxed(m: usize) -> bool {
    !laiath_kernels::gpu::q4m_igpu_batch_kernels()
        && (2..=8).contains(&m)
        && std::env::var("LAIATH_Q4M_MOE_ROWS_FMA").map(|v| !v.starts_with('0')).unwrap_or(true)
}

/// Relative tolerance of the verify contract (measured max deviation vs the f64 oracle ~5e-7 of the row's largest
/// output, same order as the m = 1 kernel's ~4e-7).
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

/// Row r of the m = 1 call (want) vs row r of the rows call (got) under the verify contract: same top-8 set,
/// every field within tolerance (act compared slot by slot in the m = 1 call's slot order).
fn check_relaxed(want: &[(&'static str, Vec<u32>)], got: &[(&'static str, Vec<u32>)]) -> Vec<String> {
    let mut diffs = Vec::new();
    let (wi, gi) = (&want[2].1, &got[2].1);
    let (mut ws, mut gs) = (wi.clone(), gi.clone());
    ws.sort_unstable();
    gs.sort_unstable();
    if ws != gs { diffs.push(format!("idx sets differ: m=1 {wi:?} rows {gi:?}")); return diffs; }
    for ((name, a), (_, b)) in want.iter().zip(got) {
        if *name == "idx" { continue; }
        if let Some(i) = b.iter().position(|&v| v == 0x7fa5_a5a5) { diffs.push(format!("{name}: element {i} never written (poison)")); }
        if let Some(d) = within_tol(name, a, b) { diffs.push(d); }
    }
    diffs
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_moe_q4k_decode_rows_bit_equal_m1() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(MOE_Q4K_DECODE_SHAPE, (HIDDEN, FFN, NEXP, K));
    let (gguf, gpu) = open();
    let s1 = Scratch::new(&gpu, 1);
    let sm = Scratch::new(&gpu, M_MAX);
    let sm2 = Scratch::new(&gpu, M_MAX);
    let mut cases = 0;
    for &l in &[8usize, 19, 25, 31] {
        let w = load_layer(&gpu, &gguf, l);
        for m in MS {
            for set in 0..3 {
                let xh = inputs(set, m, (l * 100 + m * 10 + set) as u64);
                let x = upload(&gpu, &xh);
                assert_eq!(call(&w, &sm, x.as_ptr(), m), 0, "rows rc layer {l} m {m} set {set}");
                assert_eq!(call(&w, &sm2, x.as_ptr(), m), 0);
                gpu.sync();
                let mut union = std::collections::BTreeSet::new();
                for r in 0..m {
                    assert_eq!(call(&w, &s1, unsafe { x.as_ptr().add(r * HIDDEN) }, 0), 0);
                    gpu.sync();
                    let want = s1.row(1, 0);
                    let got = sm.row(M_MAX, r);
                    let again = sm2.row(M_MAX, r);
                    let mut diffs = if relaxed(m) { check_relaxed(&want, &got) } else { Vec::new() };
                    for ((name, a), ((_, b), (_, c))) in want.iter().zip(got.iter().zip(again.iter())) {
                        let n = a.iter().zip(b).filter(|(p, q)| p != q).count();
                        if !relaxed(m) {
                            if let Some(i) = a.iter().zip(b).position(|(p, q)| p != q) {
                                diffs.push(format!("{name}: {n} of {} differ, first at {i} (m=1 {:#x} rows {:#x})", a.len(), a[i], b[i]));
                            }
                        }
                        assert_eq!(b, c, "layer {l} m {m} set {set} row {r} field {name}: second rows call differs (R2R)");
                    }
                    assert!(diffs.is_empty(), "layer {l} m {m} set {set} row {r}: {}", diffs.join(" | "));
                    for &e in &want[2].1 { union.insert(e); }
                }
                println!("ROWS-EQ layer={l} m={m} set={set} union={} of {} {}", union.len(), m * K,
                         if relaxed(m) { "within tolerance + R2R" } else { "bit-equal" });
                cases += 1;
            }
        }
        // Verify contract: row r bitwise independent of m (m = 2..7 vs the m = 8 call on the same first rows) and of
        // the other rows' contents (rows != r replaced by another input set).
        if relaxed(8) {
            for set in 0..3 {
                let x8h = inputs(set, 8, (9000 + l * 10 + set) as u64);
                let x8 = upload(&gpu, &x8h);
                assert_eq!(call(&w, &sm, x8.as_ptr(), 8), 0);
                gpu.sync();
                let refr: Vec<_> = (0..8).map(|r| sm.row(M_MAX, r)).collect();
                for m in 2..8 {
                    if !relaxed(m) { continue; }
                    assert_eq!(call(&w, &sm2, x8.as_ptr(), m), 0);
                    gpu.sync();
                    for r in 0..m {
                        for ((name, a), (_, b)) in refr[r].iter().zip(sm2.row(M_MAX, r).iter()) {
                            assert_eq!(a, b, "m-invariance: layer {l} set {set} m {m} row {r} field {name} differs from the m = 8 call");
                        }
                    }
                }
                for r in [0usize, 3, 7] {
                    let mut xo = inputs((set + 1) % 3, 8, (7777 + l * 10 + r) as u64);
                    xo[r * HIDDEN..(r + 1) * HIDDEN].copy_from_slice(&x8h[r * HIDDEN..(r + 1) * HIDDEN]);
                    let xod = upload(&gpu, &xo);
                    assert_eq!(call(&w, &sm2, xod.as_ptr(), 8), 0);
                    gpu.sync();
                    for ((name, a), (_, b)) in refr[r].iter().zip(sm2.row(M_MAX, r).iter()) {
                        assert_eq!(a, b, "row independence: layer {l} set {set} row {r} field {name} changed with the other rows");
                    }
                }
                println!("ROWS-INV layer={l} set={set} m-invariance (2..8) + other-row independence bitwise");
            }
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
                    let x = upload(&gpu, &xh);
                    sm2.poison(M_MAX);
                    assert_eq!(call(&w, &sm2, x.as_ptr(), m), 0, "row-position rc layer {l} m {m} pos {pos}");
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
            println!("ROWS-POS layer={l} distinct-routing rows at every position of m = 2..8 (union {} experts): bitwise", union.len());
        }
    }
    // Duplicate experts: m = 3, row 1 all NaN (its top-8 falls back to expert 0 in every slot), rows scratch
    // poisoned: every slot of every row is written and equals the m = 1 call bit for bit.
    let w = load_layer(&gpu, &gguf, 8);
    {
        let mut xh = inputs(1, 3, 4242);
        for v in &mut xh[HIDDEN..2 * HIDDEN] { *v = f32::NAN; }
        let x = upload(&gpu, &xh);
        sm.poison(M_MAX);
        assert_eq!(call(&w, &sm, x.as_ptr(), 3), 0, "rows rc nan-row");
        gpu.sync();
        let idx = d2h(&sm.idx, M_MAX * K);
        assert!(idx[K..2 * K].iter().all(|&e| e == 0), "nan row: expected the expert-0 fallback in all slots, got {:?}", &idx[K..2 * K]);
        for r in 0..3 {
            assert_eq!(call(&w, &s1, unsafe { x.as_ptr().add(r * HIDDEN) }, 0), 0);
            gpu.sync();
            let (want, got) = (s1.row(1, 0), sm.row(M_MAX, r));
            if relaxed(3) {
                let d = check_relaxed(&want, &got);
                assert!(d.is_empty(), "nan-row case row {r}: {}", d.join(" | "));
            } else {
                for ((name, a), (_, b)) in want.iter().zip(got.iter()) {
                    assert_eq!(a, b, "nan-row case row {r} field {name}: rows differ from m = 1");
                }
            }
        }
        println!("ROWS-EQ layer=8 m=3 nan-row duplicate-expert slots {}", if relaxed(3) { "within tolerance" } else { "bit-equal" });
        cases += 1;
    }
    // -4 contract: m outside 2..=20.
    let x = upload(&gpu, &inputs(0, M_MAX + 1, 1));
    let big = Scratch::new(&gpu, M_MAX + 1);
    // KB2 (MTP batch) raised the range to 1..=80 (gpu_qwen4moe_batch_moe_test.rs covers m = 1 and 6..=80).
    assert_eq!(call(&w, &big, x.as_ptr(), 81), -4, "m = 81 must be refused (no launch)");
    // d-b70-igpu-dgpu-split: main's kernel (`*_dgpu`, every device but PTL) keeps main's 2..=20 contract.
    if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        assert_eq!(call(&w, &big, x.as_ptr(), 1), -4, "dGPU kernel: m = 1 must be refused");
        assert_eq!(call(&w, &big, x.as_ptr(), M_MAX + 1), -4, "dGPU kernel: m = 21 must be refused");
        println!("dGPU kernel: m 1 and 21 refused (main's contract)");
    }
    println!("ROWS-EQ cases={cases} all pass (verify contract for dGPU 2..=8, bit-equal otherwise)");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="structural",
)]
#[test]
#[ignore]
fn qwen4moe_moe_q4k_decode_rows_timing() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (gguf, gpu) = open();
    let w = load_layer(&gpu, &gguf, 19);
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
            // Each launch alone on the scratch the full calls left (L1 re-routes the same rows).
            let mut per_launch = [0f64; 3];
            for (li, mask) in [1i32, 2, 4].into_iter().enumerate() {
                q4k_rows_test_launch_mask(mask);
                for _ in 0..5 {
                    assert_eq!(call(&w, &sm, x.as_ptr(), m), 0);
                }
                gpu.sync();
                let t = std::time::Instant::now();
                for _ in 0..N {
                    assert_eq!(call(&w, &sm, x.as_ptr(), m), 0);
                }
                gpu.sync();
                per_launch[li] = t.elapsed().as_secs_f64() * 1e6 / N as f64;
            }
            q4k_rows_test_launch_mask(7);
            println!("ROWS-LAUNCH layer=19 m={m} set={set} l1_us={:.1} l2_us={:.1} l3_us={:.1}", per_launch[0], per_launch[1], per_launch[2]);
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
            println!("ROWS-TIMING layer=19 m={m} set={set} union={} rows_us={rows_us:.1} m_x_m1_us={per_row_us:.1} ratio={:.3}",
                     union.len(), rows_us / per_row_us);
        }
    }
}

// ------------------------------------------------ L3 arithmetic probe ------------------------------------------------

fn h2f32(b: &[u8]) -> f32 { half::f16::from_le_bytes([b[0], b[1]]).to_f32() }

/// detail::sum<float, float, N> as a halving tree (v[0:N/2] + v[N/2:N], recursively).
fn tree_sum(v: &[f32]) -> f32 {
    if v.len() == 1 { return v[0]; }
    let h = v.len() / 2;
    let w: Vec<f32> = (0..h).map(|i| v[i] + v[h + i]).collect();
    tree_sum(&w)
}

fn madd(fma: bool, acc: f32, a: f32, b: f32) -> f32 { if fma { a.mul_add(b, acc) } else { acc + a * b } }

/// Host f32 emulation of launch 3 of the m = 1 kernel for output i0 of one row; `f` = fma at
/// (acc update, lo/hi dequant, routed combine, shexp update).
#[allow(clippy::too_many_arguments)]
fn l3_host(down: &[u8], shd: &[u8], idx: &[i32], wgt: &[f32], act: &[f32], sha: &[f32], ssc: f32, i0: usize, f: [bool; 4]) -> f32 {
    let mut comb = 0.0f32;
    for j in 0..K {
        let e = idx[j] as usize;
        let mut acc = [0.0f32; 32];
        for b in 0..2 {
            let blk = &down[(((e * HIDDEN + i0) * 2) + b) * Q5_BLK..][..Q5_BLK];
            let (d, dm) = (h2f32(&blk[0..2]), h2f32(&blk[2..4]));
            let s = &blk[4..16];
            let (mut sc, mut mn) = ([0f32; 8], [0f32; 8]);
            for t in 0..4 {
                let (a, c, dd) = (s[t] as i32, s[4 + t] as i32, s[8 + t] as i32);
                sc[t] = (a & 63) as f32; mn[t] = (c & 63) as f32;
                sc[4 + t] = ((dd & 0x0F) | ((a >> 6) << 4)) as f32; mn[4 + t] = ((dd >> 4) | ((c >> 6) << 4)) as f32;
            }
            let qh = &blk[16..48];
            let qs = &blk[48..176];
            for c4 in 0..4 {
                let (ds0, dm0, ds1, dm1) = (sc[2 * c4] * d, mn[2 * c4] * dm, sc[2 * c4 + 1] * d, mn[2 * c4 + 1] * dm);
                for l in 0..32 {
                    let p = qs[c4 * 32 + l] as i32;
                    let h = qh[l] as i32;
                    let lq = ((p & 0x0F) | (((h >> (c4 * 2)) & 1) << 4)) as f32;
                    let hq = (((p >> 4) & 0x0F) | (((h >> (c4 * 2 + 1)) & 1) << 4)) as f32;
                    let (lo, hi) = if f[1] { (lq.mul_add(ds0, -dm0), hq.mul_add(ds1, -dm1)) } else { (lq * ds0 - dm0, hq * ds1 - dm1) };
                    let base = j * FFN + b * 256 + c4 * 64;
                    acc[l] = madd(f[0], acc[l], lo, act[base + l]);
                    acc[l] = madd(f[0], acc[l], hi, act[base + 32 + l]);
                }
            }
        }
        comb = madd(f[2], comb, wgt[j], tree_sum(&acc));
    }
    let row = &shd[i0 * (FFN / 32) * Q8_BLK..][..(FFN / 32) * Q8_BLK];
    let mut sacc = [0.0f32; 32];
    for b in 0..8 {
        for (half, off) in [(b, 0usize), (8 + b, 256usize)] {
            let blk = &row[half * Q8_BLK..][..Q8_BLK];
            let dsc = h2f32(&blk[0..2]);
            for l in 0..32 {
                let t = (blk[2 + l] as i8) as f32 * sha[off + b * 32 + l];
                sacc[l] = madd(f[3], sacc[l], t, dsc);
            }
        }
    }
    comb + ssc * tree_sum(&sacc)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="structural",
)]
#[test]
#[ignore]
fn qwen4moe_moe_q4k_rows_l3_probe() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (gguf, gpu) = open();
    let l = 8;
    let w = load_layer(&gpu, &gguf, l);
    let n = |s: &str| format!("blk.{l}.{s}.weight");
    let down = read_tensor(&gguf, &n("ffn_down_exps"), DT_Q5_K, NEXP * HIDDEN * (FFN / 256) * Q5_BLK);
    let shd = read_tensor(&gguf, &n("ffn_down_shexp"), DT_Q8_0, HIDDEN * (FFN / 32) * Q8_BLK);
    let s1 = Scratch::new(&gpu, 1);
    let sm = Scratch::new(&gpu, M_MAX);
    let x = upload(&gpu, &inputs(0, 2, (l * 100 + 20) as u64));
    assert_eq!(call(&w, &sm, x.as_ptr(), 2), 0);
    assert_eq!(call(&w, &s1, x.as_ptr(), 0), 0);
    gpu.sync();
    let (o1, om) = (d2h(&s1.out, HIDDEN), d2h(&sm.out, M_MAX * HIDDEN));
    let (idx, wgt, act, sha, ssc) = (d2h(&s1.idx, K), d2h(&s1.wgt, K), d2h(&s1.act, K * FFN), d2h(&s1.sha, FFN), d2h(&s1.ssc, 1)[0]);
    for v in 0..16u32 {
        let f = [v & 1 != 0, v & 2 != 0, v & 4 != 0, v & 8 != 0];
        let h: Vec<f32> = (0..HIDDEN).map(|i| l3_host(&down, &shd, &idx, &wgt, &act, &sha, ssc, i, f)).collect();
        let eq1 = h.iter().zip(&o1).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        let eqm = h.iter().zip(&om[..HIDDEN]).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        println!("L3-PROBE fma[acc,lo,comb,shexp]={f:?} match_m1={eq1}/2048 match_rows={eqm}/2048");
    }
}
