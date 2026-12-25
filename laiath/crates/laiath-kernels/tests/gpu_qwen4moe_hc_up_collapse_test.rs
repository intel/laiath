// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe prefill hc mix: the fused up + collapse (`laiath_esimd_hc_up_collapse`, XMX DPAS, xn recomputed
//! from R * rms_inv * gamma) + `laiath_esimd_hc_combine_norm_rms` (no xn f32) against the 3-kernel chain they
//! replace in forward/qwen4moe_prefill.rs (combine_norm with xn f32 -> oneDNN bf16 up GEMM -> hc_pre).
//!
//! Real hc weights of the GGUF named by `LAIATH_Q4M_GGUF` (first shard; Q8_0 widened to BF16 as the engine
//! loads them): hc_attn of block 3 and hc_ffn of the last Q8_0 hc block. Both paths run the same COMBINE +
//! inject + down GEMM + lowrank_act on their own copy of the residual; m = 1, 7, 64, 500, 2048, 2549, 4096.
//!
//! Gates (NaN guard first, on every output):
//!   1. combine_norm_rms vs combine_norm: res, xn_bf16, inj_out, and (after the shared down + act) lo_bf16 are
//!      bit-identical (the rms output changes nothing else).
//!   2. xn bit-identity: with W_up = 0 both gates are exactly +-0, sigmoid = 0.5 exactly, so the two collapses
//!      run the same f32 ops on the same operands iff the recomputed xn equals combine_norm's xn f32 bit for
//!      bit: mixed must be bit-identical (m = 64, 2549, 4096).
//!   3. Real W_up: the only remaining difference is the order of the K = 256 f32 accumulation of the exact
//!      bf16 x bf16 products (oneDNN's vs the DPAS one). Per element the tolerance is the rigorous bound
//!        |d mixed[t,j]| <= (1/4) sum_s |xn[t,s,j]| * ( (1/4) * 2 * g_K * S[t,s,j] + 2 * eps_exp/4 ) + 8 u (1/4) sum_s |xn|
//!      with S = sum_k |lo_k * W_up[s*H+j, k]|, g_K = K u / (1 - K u) (u = 2^-24, the classic recursive-sum
//!      bound, applied to each path), sigmoid' <= 1/4, eps_exp = 2^-20 the relative error allowance of the
//!      device exp evaluated at two different gate values, and 8 u for the collapse's own roundings.
//!      Every element must be within its bound; worst ratio and rel-L2 are printed.
//!   4. NaN control: a NaN planted in one residual element of token 13 (m = 64) turns exactly row 13 of both
//!      outputs non-finite; every other row is bit-identical to the clean run (no cross-token leak).
//!   5. Determinism: 3 runs at m = 4096 bit-identical; each output row depends only on its own token: the fused
//!      kernel over ntok = 1, 7, 64, 500, 2048, 2549 on the m = 4096 buffers reproduces the first ntok rows bit for
//!      bit; the row past ntok (sentinel) is never written.
//!   6. The -4 argument contract; the fused kernel's mixed_bf16 output is bit-equal to RNE(mixed) (every run).
//! Timing (informational): m = 2048 up GEMM + hc_pre vs fused; combine_norm with vs without xn f32.
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_qwen4moe_hc_up_collapse_test -- --ignored --nocapture

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::hc_mix::{
    laiath_esimd_hc_combine_norm, laiath_esimd_hc_combine_norm_rms, laiath_esimd_hc_lowrank_act,
    laiath_esimd_hc_pre, laiath_esimd_hc_up_collapse, HC_MODE_COMBINE,
};
use laiath_kernels::onednn::laiath_onednn_matmul_bf16_batched_bt_det;
use laiath_model::gguf::GgufFile;

const HC: usize = 4;
const HIDDEN: usize = 2048;
const LOW_RANK: usize = 256;
const WIDE: usize = HC * HIDDEN;
const Q8_BLK: usize = 34;
const DT_F32: u32 = 0;
const DT_Q8_0: u32 = 8;
const M_MAX: usize = 4096;
const MS: [usize; 7] = [1, 7, 64, 500, 2048, 2549, 4096];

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
    fn normals(&mut self, n: usize, scale: f32) -> Vec<f32> { (0..n).map(|_| self.normal() * scale).collect() }
}

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}

fn d2h<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h[..n]).unwrap();
    h
}

fn read_raw(gguf: &GgufFile, name: &str, dtype: u32, dims: &[u64], nbytes: usize) -> Vec<u8> {
    let t = gguf.tensor_info(name).unwrap_or_else(|| panic!("tensor {name} missing"));
    assert_eq!(t.dtype, dtype, "{name}: dtype {} != {dtype}", t.dtype);
    assert_eq!(t.dims, dims, "{name}: dims {:?} != {dims:?}", t.dims);
    let (path, off) = gguf.tensor_location(t);
    let mut f = std::fs::File::open(path).expect("open shard");
    f.seek(SeekFrom::Start(off)).unwrap();
    let mut b = vec![0u8; nbytes];
    f.read_exact(&mut b).unwrap();
    b
}

fn f16_to_f32(h: u16) -> f32 { half::f16::from_bits(h).to_f32() }

fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}
fn bf16_f32(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }

/// Q8_0 rows -> BF16 (d * q in f32, then RNE), as weights_qwen4moe.rs `q8_0_rows_to_bf16`.
fn q8_0_to_bf16(b: &[u8]) -> Vec<u16> {
    let mut out = Vec::with_capacity(b.len() / Q8_BLK * 32);
    for blk in b.chunks_exact(Q8_BLK) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for &q in &blk[2..] {
            out.push(bf16_bits(d * (q as i8) as f32));
        }
    }
    out
}

fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

struct WSet {
    name: String,
    gamma: DeviceBuffer<f32>,
    w_down: DeviceBuffer<u16>,
    w_up: DeviceBuffer<u16>,
    w_up_h: Vec<u16>,
    w_inject: DeviceBuffer<u16>,
}

fn load_set(gguf: &GgufFile, gpu: &GpuDevice, l: usize, g: &str) -> WSet {
    let rb = WIDE / 32 * Q8_BLK;
    let di = read_raw(gguf, &format!("blk.{l}.{g}_down_inject.weight"), DT_Q8_0, &[WIDE as u64, (LOW_RANK + HC) as u64],
        (LOW_RANK + HC) * rb);
    let up = read_raw(gguf, &format!("blk.{l}.{g}_up.weight"), DT_Q8_0, &[LOW_RANK as u64, WIDE as u64],
        WIDE * (LOW_RANK / 32) * Q8_BLK);
    let gm = read_raw(gguf, &format!("blk.{l}.{g}_norm.weight"), DT_F32, &[WIDE as u64], WIDE * 4);
    let w_up_h = q8_0_to_bf16(&up);
    WSet {
        name: format!("blk.{l}.{g}"),
        gamma: upload(gpu, &f32s(&gm)),
        w_down: upload(gpu, &q8_0_to_bf16(&di[..LOW_RANK * rb])),
        w_up: upload(gpu, &w_up_h),
        w_up_h,
        w_inject: upload(gpu, &q8_0_to_bf16(&di[LOW_RANK * rb..])),
    }
}

/// Device buffers of one path, sized for M_MAX (+1 sentinel row on the mixed output).
struct Bufs {
    res: DeviceBuffer<f32>,
    blk: DeviceBuffer<f32>,
    inj_prev: DeviceBuffer<f32>,
    inj_out: DeviceBuffer<f32>,
    xn: DeviceBuffer<f32>,
    xn_b: DeviceBuffer<u16>,
    lo: DeviceBuffer<f32>,
    lo_b: DeviceBuffer<u16>,
    gate: DeviceBuffer<f32>,
    rms: DeviceBuffer<f32>,
    mixed: DeviceBuffer<f32>,
    mixed_b: DeviceBuffer<u16>,
}

fn alloc_bufs(gpu: &GpuDevice) -> Bufs {
    Bufs {
        res: gpu.alloc(M_MAX * WIDE).unwrap(),
        blk: gpu.alloc(M_MAX * HIDDEN).unwrap(),
        inj_prev: gpu.alloc(M_MAX * HC).unwrap(),
        inj_out: gpu.alloc(M_MAX * HC).unwrap(),
        xn: gpu.alloc(M_MAX * WIDE).unwrap(),
        xn_b: gpu.alloc(M_MAX * WIDE).unwrap(),
        lo: gpu.alloc(M_MAX * LOW_RANK).unwrap(),
        lo_b: gpu.alloc(M_MAX * LOW_RANK).unwrap(),
        gate: gpu.alloc(M_MAX * WIDE).unwrap(),
        rms: gpu.alloc(M_MAX * HC).unwrap(),
        mixed: gpu.alloc((M_MAX + 1) * HIDDEN).unwrap(),
        mixed_b: gpu.alloc((M_MAX + 1) * HIDDEN).unwrap(),
    }
}

struct Inputs {
    res: Vec<f32>,
    blk: Vec<f32>,
    inj: Vec<f32>,
}

const SENT: u32 = 0x7F80_00A5;

/// Results of one path for m rows.
struct Out {
    mixed: Vec<f32>,
    sentinel_row: Vec<f32>,
    res: Vec<f32>,
    xn_b: Vec<u16>,
    inj: Vec<f32>,
    lo_b: Vec<u16>,
    xn: Vec<f32>, // old path only
}

fn upload_inputs(b: &Bufs, inp: &Inputs, m: usize) {
    b.res.copy_from_host(&inp.res[..m * WIDE]).unwrap();
    b.blk.copy_from_host(&inp.blk[..m * HIDDEN]).unwrap();
    b.inj_prev.copy_from_host(&inp.inj[..m * HC]).unwrap();
    b.mixed.copy_from_host(&vec![f32::from_bits(SENT); (m + 1) * HIDDEN]).unwrap();
}

/// Steps A-C shared by both paths (A with or without the xn f32 / rms outputs).
unsafe fn steps_abc(b: &Bufs, w: &WSet, w_down: *const u16, m: usize, eps: f32, fused: bool) {
    let rc = unsafe {
        if fused {
            laiath_esimd_hc_combine_norm_rms(HC_MODE_COMBINE, b.res.as_mut_ptr(), b.blk.as_ptr(), b.inj_prev.as_ptr(),
                w.gamma.as_ptr(), w.w_inject.as_ptr(), std::ptr::null_mut(), b.xn_b.as_mut_ptr(), b.inj_out.as_mut_ptr(),
                b.rms.as_mut_ptr(), m as i32, HC as i32, HIDDEN as i32, eps)
        } else {
            laiath_esimd_hc_combine_norm(HC_MODE_COMBINE, b.res.as_mut_ptr(), b.blk.as_ptr(), b.inj_prev.as_ptr(),
                w.gamma.as_ptr(), w.w_inject.as_ptr(), b.xn.as_mut_ptr(), b.xn_b.as_mut_ptr(), b.inj_out.as_mut_ptr(),
                m as i32, HC as i32, HIDDEN as i32, eps)
        }
    };
    assert_eq!(rc, 0, "combine_norm (fused={fused})");
    let rc = unsafe {
        laiath_onednn_matmul_bf16_batched_bt_det(b.xn_b.as_ptr(), w_down, b.lo.as_mut_ptr(), 1, m as i32, WIDE as i32,
            LOW_RANK as i32)
    };
    assert_eq!(rc, 0, "down gemm");
    let rc = unsafe { laiath_esimd_hc_lowrank_act(b.lo.as_mut_ptr(), b.lo_b.as_mut_ptr(), (m * LOW_RANK) as i32, HC as i32) };
    assert_eq!(rc, 0, "lowrank_act");
}

unsafe fn step_de_old(b: &Bufs, w_up: *const u16, m: usize) {
    let rc = unsafe {
        laiath_onednn_matmul_bf16_batched_bt_det(b.lo_b.as_ptr(), w_up, b.gate.as_mut_ptr(), 1, m as i32, LOW_RANK as i32,
            WIDE as i32)
    };
    assert_eq!(rc, 0, "up gemm");
    let rc = unsafe {
        laiath_esimd_hc_pre(b.xn.as_ptr(), b.gate.as_ptr(), b.mixed.as_mut_ptr(), std::ptr::null_mut(), m as i32, HC as i32,
            HIDDEN as i32)
    };
    assert_eq!(rc, 0, "hc_pre");
}

unsafe fn step_de_new(b: &Bufs, w: &WSet, w_up: *const u16, m: usize) {
    let rc = unsafe {
        laiath_esimd_hc_up_collapse(b.res.as_ptr(), b.rms.as_ptr(), w.gamma.as_ptr(), b.lo_b.as_ptr(), w_up,
            b.mixed.as_mut_ptr(), b.mixed_b.as_mut_ptr(), m as i32, HC as i32, HIDDEN as i32, LOW_RANK as i32)
    };
    assert_eq!(rc, 0, "up_collapse");
}

fn run_path(gpu: &GpuDevice, b: &Bufs, w: &WSet, w_up: *const u16, inp: &Inputs, m: usize, eps: f32, fused: bool) -> Out {
    upload_inputs(b, inp, m);
    unsafe {
        steps_abc(b, w, w.w_down.as_ptr(), m, eps, fused);
        if fused { step_de_new(b, w, w_up, m) } else { step_de_old(b, w_up, m) }
    }
    gpu.sync();
    let all = d2h(&b.mixed, (m + 1) * HIDDEN);
    if fused {
        let mb: Vec<u16> = d2h(&b.mixed_b, m * HIDDEN);
        let bad = all[..m * HIDDEN].iter().zip(&mb).filter(|(f, h)| bf16_bits(**f) != **h && !f.is_nan()).count();
        assert_eq!(bad, 0, "m={m}: mixed_bf16 != RNE(mixed) in {bad} elements");
    }
    Out {
        mixed: all[..m * HIDDEN].to_vec(),
        sentinel_row: all[m * HIDDEN..].to_vec(),
        res: d2h(&b.res, m * WIDE),
        xn_b: d2h(&b.xn_b, m * WIDE),
        inj: d2h(&b.inj_out, m * HC),
        lo_b: d2h(&b.lo_b, m * LOW_RANK),
        xn: if fused { Vec::new() } else { d2h(&b.xn, m * WIDE) },
    }
}

fn bits_eq(a: &[f32], b: &[f32]) -> usize { a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() }

fn nan_guard(tag: &str, v: &[f32]) {
    let bad = v.iter().filter(|x| !x.is_finite()).count();
    assert_eq!(bad, 0, "{tag}: {bad} non-finite outputs");
}

/// Gate 3: per-element rigorous bound (see the module doc). Returns (worst |d|, worst |d| / bound, worst row rel-L2).
fn check_bound(tag: &str, new: &[f32], old: &[f32], xn: &[f32], lo_b: &[u16], w_up: &[u16], m: usize) -> (f64, f64, f64) {
    let u = 2f64.powi(-24);
    let gk = LOW_RANK as f64 * u / (1.0 - LOW_RANK as f64 * u);
    let eps_exp = 2f64.powi(-20);
    let wabs: Vec<f32> = w_up.iter().map(|&b| bf16_f32(b).abs()).collect();
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(48);
    let chunk = m.div_ceil(nthreads);
    let results: Vec<(f64, f64, f64, usize)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..nthreads)
            .map(|ti| {
                let wabs = &wabs;
                sc.spawn(move || {
                    let (mut wa, mut wr, mut wl, mut viol) = (0f64, 0f64, 0f64, 0usize);
                    let mut s_row = vec![0f32; WIDE];
                    for t in (ti * chunk)..((ti + 1) * chunk).min(m) {
                        let lo: Vec<f32> = lo_b[t * LOW_RANK..(t + 1) * LOW_RANK].iter().map(|&b| bf16_f32(b).abs()).collect();
                        for (r, sr) in s_row.iter_mut().enumerate() {
                            let wr_ = &wabs[r * LOW_RANK..(r + 1) * LOW_RANK];
                            *sr = lo.iter().zip(wr_).map(|(a, b)| a * b).sum::<f32>();
                        }
                        let (mut e2, mut r2) = (0f64, 0f64);
                        for j in 0..HIDDEN {
                            let mut bound = 0f64;
                            let mut sx = 0f64;
                            for s in 0..HC {
                                let x = (xn[t * WIDE + s * HIDDEN + j] as f64).abs();
                                sx += x;
                                bound += x * (0.25 * 2.0 * gk * (s_row[s * HIDDEN + j] as f64) * 1.0001 + 2.0 * eps_exp * 0.25);
                            }
                            bound = 0.25 * bound + 8.0 * u * 0.25 * sx + 1e-30;
                            let d = (new[t * HIDDEN + j] as f64 - old[t * HIDDEN + j] as f64).abs();
                            e2 += d * d;
                            r2 += (old[t * HIDDEN + j] as f64).powi(2);
                            wa = wa.max(d);
                            wr = wr.max(d / bound);
                            if d > bound { viol += 1; }
                        }
                        wl = wl.max((e2 / r2.max(1e-30)).sqrt());
                    }
                    (wa, wr, wl, viol)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let wa = results.iter().map(|r| r.0).fold(0.0, f64::max);
    let wr = results.iter().map(|r| r.1).fold(0.0, f64::max);
    let wl = results.iter().map(|r| r.2).fold(0.0, f64::max);
    let viol: usize = results.iter().map(|r| r.3).sum();
    println!("  {tag}: worst |d| {wa:.3e}, worst |d|/bound {wr:.4}, worst row rel-L2 {wl:.3e}, violations {viol}");
    assert_eq!(viol, 0, "{tag}: {viol} elements outside the accumulation-order bound");
    (wa, wr, wl)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_hc_up_collapse_matches_chain() {
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let arch = gguf.get_str("general.architecture").expect("arch").to_string();
    let eps = gguf.get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
    let n_layers = gguf.get_u32(&format!("{arch}.block_count")).expect("block_count") as usize;
    let q8_hc = |l: usize| gguf.tensor_info(&format!("blk.{l}.hc_attn_down_inject.weight")).is_some_and(|t| t.dtype == DT_Q8_0);
    let last = (0..n_layers).rev().find(|&l| q8_hc(l)).expect("no Q8_0 hc layer");
    let sets = [load_set(&gguf, &gpu, 3, "hc_attn"), load_set(&gguf, &gpu, last, "hc_ffn")];

    let mut rng = Rng::new(0x4843_5550);
    let inp = Inputs {
        res: rng.normals(M_MAX * WIDE, 0.7),
        blk: rng.normals(M_MAX * HIDDEN, 0.4),
        inj: rng.normals(M_MAX * HC, 3.0),
    };
    let bo = alloc_bufs(&gpu);
    let bn = alloc_bufs(&gpu);
    let zero_up = upload(&gpu, &vec![0u16; WIDE * LOW_RANK]);

    for w in &sets {
        println!("set {}", w.name);
        for &m in &MS {
            let old = run_path(&gpu, &bo, w, w.w_up.as_ptr(), &inp, m, eps, false);
            let new = run_path(&gpu, &bn, w, w.w_up.as_ptr(), &inp, m, eps, true);
            let tag = format!("{} m={m}", w.name);
            nan_guard(&format!("{tag} old"), &old.mixed);
            nan_guard(&format!("{tag} new"), &new.mixed);
            // 1. combine_norm_rms leaves everything else bit-identical.
            assert_eq!(bits_eq(&old.res, &new.res), 0, "{tag}: res differs");
            assert!(old.xn_b == new.xn_b, "{tag}: xn_bf16 differs");
            assert_eq!(bits_eq(&old.inj, &new.inj), 0, "{tag}: inj differs");
            assert!(old.lo_b == new.lo_b, "{tag}: lo_bf16 differs");
            assert!(new.sentinel_row.iter().all(|x| x.to_bits() == SENT), "{tag}: wrote past ntok");
            // 3. accumulation-order bound.
            check_bound(&tag, &new.mixed, &old.mixed, &old.xn, &old.lo_b, &w.w_up_h, m);
            // 2. xn bit-identity through W_up = 0.
            if w.name == sets[0].name && (m == 64 || m == 2549 || m == M_MAX) {
                let oz = run_path(&gpu, &bo, w, zero_up.as_ptr(), &inp, m, eps, false);
                let nz = run_path(&gpu, &bn, w, zero_up.as_ptr(), &inp, m, eps, true);
                nan_guard(&format!("{tag} W_up=0"), &nz.mixed);
                let d = bits_eq(&oz.mixed, &nz.mixed);
                println!("  {tag}: W_up = 0 -> {d} of {} mixed elements differ bitwise", m * HIDDEN);
                assert_eq!(d, 0, "{tag}: recomputed xn is not bit-identical to combine_norm's xn f32");
            }
        }
    }

    // 4. NaN control (m = 64, token 13, stream 2, column 100).
    {
        let w = &sets[0];
        let m = 64;
        let clean_o = run_path(&gpu, &bo, w, w.w_up.as_ptr(), &inp, m, eps, false);
        let clean_n = run_path(&gpu, &bn, w, w.w_up.as_ptr(), &inp, m, eps, true);
        let mut bad = Inputs { res: inp.res[..m * WIDE].to_vec(), blk: inp.blk[..m * HIDDEN].to_vec(), inj: inp.inj[..m * HC].to_vec() };
        bad.res[13 * WIDE + 2 * HIDDEN + 100] = f32::NAN;
        for (fused, clean, b) in [(false, &clean_o, &bo), (true, &clean_n, &bn)] {
            let o = run_path(&gpu, b, w, w.w_up.as_ptr(), &bad, m, eps, fused);
            for t in 0..m {
                let row = &o.mixed[t * HIDDEN..(t + 1) * HIDDEN];
                if t == 13 {
                    assert!(row.iter().all(|x| !x.is_finite()), "NaN control fused={fused}: row 13 not all non-finite");
                } else {
                    assert_eq!(bits_eq(row, &clean.mixed[t * HIDDEN..(t + 1) * HIDDEN]), 0,
                        "NaN control fused={fused}: row {t} changed");
                }
            }
        }
        println!("NaN control: row 13 non-finite in both paths, other 63 rows bit-identical to the clean runs");
    }

    // 5. Determinism + row independence.
    {
        let w = &sets[1];
        let r0 = run_path(&gpu, &bn, w, w.w_up.as_ptr(), &inp, M_MAX, eps, true);
        for rep in 1..3 {
            let r = run_path(&gpu, &bn, w, w.w_up.as_ptr(), &inp, M_MAX, eps, true);
            assert_eq!(bits_eq(&r.mixed, &r0.mixed), 0, "run {rep} differs from run 0");
        }
        // bn now holds the m = M_MAX steps A-C; rerun only the fused kernel over prefixes.
        for &m in &MS[..6] {
            bn.mixed.copy_from_host(&vec![f32::from_bits(SENT); (m + 1) * HIDDEN]).unwrap();
            unsafe { step_de_new(&bn, w, w.w_up.as_ptr(), m) };
            gpu.sync();
            let all = d2h(&bn.mixed, (m + 1) * HIDDEN);
            assert_eq!(bits_eq(&all[..m * HIDDEN], &r0.mixed[..m * HIDDEN]), 0, "ntok={m}: prefix rows differ");
            assert!(all[m * HIDDEN..].iter().all(|x| x.to_bits() == SENT), "ntok={m}: wrote past ntok");
        }
        println!("determinism: 3 runs at m={M_MAX} bit-identical; ntok prefixes 1..2048 bit-identical rows");
    }

    // 6. -4 contract.
    unsafe {
        let w = &sets[0];
        let b = &bn;
        let ok = |res: *const f32, lo: *const u16, wu: *const u16, m: i32, hc: i32, n: i32, lr: i32| {
            laiath_esimd_hc_up_collapse(res, b.rms.as_ptr(), w.gamma.as_ptr(), lo, wu, b.mixed.as_mut_ptr(),
                std::ptr::null_mut(), m, hc, n, lr)
        };
        assert_eq!(ok(b.res.as_ptr(), b.lo_b.as_ptr(), w.w_up.as_ptr(), 0, 4, 2048, 256), 0);
        assert_eq!(ok(b.res.as_ptr(), b.lo_b.as_ptr(), w.w_up.as_ptr(), 8, 3, 2048, 256), -4);
        assert_eq!(ok(b.res.as_ptr(), b.lo_b.as_ptr(), w.w_up.as_ptr(), 8, 4, 2048, 128), -4);
        assert_eq!(ok(b.res.as_ptr(), b.lo_b.as_ptr(), w.w_up.as_ptr(), 8, 4, 2044, 256), -4);
        assert_eq!(ok(b.res.as_ptr(), b.lo_b.as_ptr(), w.w_up.as_ptr(), -1, 4, 2048, 256), -4);
        assert_eq!(ok(b.res.as_ptr().add(1), b.lo_b.as_ptr(), w.w_up.as_ptr(), 8, 4, 2048, 256), -4);
        assert_eq!(ok(b.res.as_ptr(), b.lo_b.as_ptr().add(8), w.w_up.as_ptr(), 8, 4, 2048, 256), -4);
        assert_eq!(ok(b.res.as_ptr(), b.lo_b.as_ptr(), w.w_up.as_ptr().add(16), 8, 4, 2048, 256), -4);
        assert_eq!(ok(std::ptr::null(), b.lo_b.as_ptr(), w.w_up.as_ptr(), 8, 4, 2048, 256), -4);
        assert_eq!(laiath_esimd_hc_combine_norm_rms(HC_MODE_COMBINE, b.res.as_mut_ptr(), b.blk.as_ptr(), b.inj_prev.as_ptr(),
            std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
            b.rms.as_mut_ptr(), 8, 4, 2048, eps), -4, "rms_out without gamma");
        println!("-4 contract ok");
    }
}

/// Timing only (informational, no asserts on numbers): m = 2548 and 4096 (`LAIATH_HC_T_M` overrides, comma list),
/// real weights of blk.3.hc_attn, COMBINE mode as in the forward. Prints per kernel bytes, flops and % of the
/// B70 roofline (587 GB/s sustained DRAM read, 155 TFLOP/s bf16 XMX, skills/HW/bmg-b70). Run with
/// `LAIATH_HC_UPC_VARIANT=<v>` to A/B launch shapes / diagnostic variants of the fused kernel.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_hc_up_collapse_timing() {
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let arch = gguf.get_str("general.architecture").expect("arch").to_string();
    let eps = gguf.get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
    let w = load_set(&gguf, &gpu, 3, "hc_attn");
    let mut rng = Rng::new(0x4843_5550);
    let inp = Inputs {
        res: rng.normals(M_MAX * WIDE, 0.7),
        blk: rng.normals(M_MAX * HIDDEN, 0.4),
        inj: rng.normals(M_MAX * HC, 3.0),
    };
    let bo = alloc_bufs(&gpu);
    let bn = alloc_bufs(&gpu);
    let ms: Vec<usize> = std::env::var("LAIATH_HC_T_M").ok()
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![2548, 4096]);
    const BW: f64 = 587e9;
    const XMX: f64 = 155e12;
    for &m in &ms {
        let iters = 30;
        upload_inputs(&bo, &inp, m);
        upload_inputs(&bn, &inp, m);
        unsafe {
            steps_abc(&bo, &w, w.w_down.as_ptr(), m, eps, false);
            steps_abc(&bn, &w, w.w_down.as_ptr(), m, eps, true);
        }
        let time = |f: &dyn Fn()| {
            for _ in 0..3 { f(); }
            gpu.sync();
            let t = std::time::Instant::now();
            for _ in 0..iters { f(); }
            gpu.sync();
            t.elapsed().as_secs_f64() / iters as f64
        };
        // COMBINE mode rewrites res in place each call (res += blk * w): timing only, values drift harmlessly.
        let t_cn_old = time(&|| unsafe {
            laiath_esimd_hc_combine_norm(HC_MODE_COMBINE, bo.res.as_mut_ptr(), bo.blk.as_ptr(), bo.inj_prev.as_ptr(),
                w.gamma.as_ptr(), w.w_inject.as_ptr(), bo.xn.as_mut_ptr(), bo.xn_b.as_mut_ptr(), bo.inj_out.as_mut_ptr(),
                m as i32, 4, 2048, eps);
        });
        let t_cn_new = time(&|| unsafe {
            laiath_esimd_hc_combine_norm_rms(HC_MODE_COMBINE, bn.res.as_mut_ptr(), bn.blk.as_ptr(), bn.inj_prev.as_ptr(),
                w.gamma.as_ptr(), w.w_inject.as_ptr(), std::ptr::null_mut(), bn.xn_b.as_mut_ptr(), bn.inj_out.as_mut_ptr(),
                bn.rms.as_mut_ptr(), m as i32, 4, 2048, eps);
        });
        let t_down = time(&|| unsafe {
            laiath_onednn_matmul_bf16_batched_bt_det(bn.xn_b.as_ptr(), w.w_down.as_ptr(), bn.lo.as_mut_ptr(), 1, m as i32,
                WIDE as i32, LOW_RANK as i32);
        });
        let t_act = time(&|| unsafe {
            laiath_esimd_hc_lowrank_act(bn.lo.as_mut_ptr(), bn.lo_b.as_mut_ptr(), (m * LOW_RANK) as i32, HC as i32);
        });
        // re-run steps A-C so lo_bf16 is the real activation again before timing D + E
        unsafe { steps_abc(&bn, &w, w.w_down.as_ptr(), m, eps, true) };
        let t_old = time(&|| unsafe { step_de_old(&bo, w.w_up.as_ptr(), m) });
        let t_new = time(&|| unsafe { step_de_new(&bn, &w, w.w_up.as_ptr(), m) });
        let t_new_nob = time(&|| unsafe {
            laiath_esimd_hc_up_collapse(bn.res.as_ptr(), bn.rms.as_ptr(), w.gamma.as_ptr(), bn.lo_b.as_ptr(),
                w.w_up.as_ptr(), bn.mixed.as_mut_ptr(), std::ptr::null_mut(), m as i32, HC as i32, HIDDEN as i32,
                LOW_RANK as i32);
        });
        let mf = m as f64;
        let gemm_fl = 2.0 * mf * WIDE as f64 * LOW_RANK as f64;
        let row = |name: &str, t: f64, bytes: f64, flops: f64| {
            let floor = (bytes / BW).max(flops / XMX);
            println!("  m={m} {name:<34} {:8.1} us  {:7.1} MB  {:6.2} GFLOP  floor {:7.1} us  roofline {:5.1}%",
                t * 1e6, bytes / 1e6, flops / 1e9, floor * 1e6, floor / t * 100.0);
        };
        println!("timing m={m} (variant {:?}):", std::env::var("LAIATH_HC_UPC_VARIANT").ok());
        // combine (COMBINE + inject): R rd + wr, block_out rd, + xn f32 wr (old) or rms (new), xn_bf16 wr; W_inject /
        // gamma (256 KB) L3-resident.
        row("combine_norm old (xn f32+bf16)", t_cn_old, mf * (2.0 * WIDE as f64 * 4.0 + HIDDEN as f64 * 4.0 + WIDE as f64 * 6.0), 0.0);
        row("combine_norm_rms new (bf16+rms)", t_cn_new, mf * (2.0 * WIDE as f64 * 4.0 + HIDDEN as f64 * 4.0 + WIDE as f64 * 2.0 + 16.0), 0.0);
        row("down GEMM (oneDNN bf16)", t_down, mf * (WIDE as f64 * 2.0 + LOW_RANK as f64 * 4.0) + (WIDE * LOW_RANK * 2) as f64, gemm_fl);
        row("lowrank_act", t_act, mf * LOW_RANK as f64 * 10.0, 0.0);
        row("old up GEMM + hc_pre", t_old, mf * (WIDE as f64 * 4.0 * 3.0 + LOW_RANK as f64 * 2.0 + HIDDEN as f64 * 4.0) + (WIDE * LOW_RANK * 2) as f64, gemm_fl);
        row("fused up_collapse (+ bf16 copy)", t_new, mf * (WIDE as f64 * 4.0 + LOW_RANK as f64 * 2.0 + HIDDEN as f64 * 6.0 + 16.0) + (WIDE * LOW_RANK * 2) as f64, gemm_fl);
        row("fused up_collapse (f32 only)", t_new_nob, mf * (WIDE as f64 * 4.0 + LOW_RANK as f64 * 2.0 + HIDDEN as f64 * 4.0 + 16.0) + (WIDE * LOW_RANK * 2) as f64, gemm_fl);
    }
}

