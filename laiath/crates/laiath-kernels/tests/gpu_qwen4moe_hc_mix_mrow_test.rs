// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe m-row hc mix (`laiath_qwen4moe_hc_mix_mrow_q8`, sycl/esimd_qwen4moe_hc_mix_mrow.cpp; S2 perf round 3,
//! hc track) against `m` AR decode mixes (`laiath_qwen4moe_hc_mix_decode_q8`, one per row), on the real Q8_0 hc
//! weights of the GGUF named by `LAIATH_Q4M_GGUF` (first shard), split to SOA as weights.rs `split_q8_to_soa`.
//!
//! `qwen4moe_hc_mix_mrow_matches_ar`: for m = 2..cap (2..8 = the iGPU one-pass band of task 12-13 KD4), each row its own residual / inject state, the decode-order plan
//! (INIT + inject, COMBINE + inject, the PLE pattern: shared COMBINE with gamma null then NORM_ONLY + inject, more
//! COMBINE + inject over the rotating weight sets, the head COMBINE without inject): mixed, res and inj_out of every
//! row BIT-IDENTICAL to the per-row AR mix after every mix. Control: rows differ from each other (a row mix-up would
//! be seen). Then the -4 contract.
//! `qwen4moe_hc_mix_mrow_verify_tolerance`: the solo-verify entry `laiath_qwen4moe_hc_mix_mrow_verify_q8` (on a dGPU
//! the XMX kernel, sycl/dgpu_esimd_qwen4moe_hc_mix_mrow_dpas.cpp; relaxed verify contract, tolerance vs the m = 1 AR
//! mix): per weight set and mode, vs an f64 host oracle of the exact Q8_0 product (xn / lo rounded to bf16 as the
//! kernels do) on rows 0 and 3, error <= max(1.5 x (AR mix error vs the oracle), 1e-3) rel-to-max for mixed, res and
//! inj_out; every row bitwise independent of m (2..=8, 12, 16, 20) and of the other rows' contents; R2R bitwise. Then
//! the -4 contract and the -5 fallback (W_down q 16 B but not 64 B aligned -> the `_dgpu` kernel's bits on the same
//! pointers).
//! `qwen4moe_hc_mix_mrow_bench`: device time of one m-row launch, m = 1..8 (`[hc-mrow-bench] m= us= us_per_row=` and
//! `ratio_m8_m5`, task 12-13 KD4), and vs m AR launches (COMBINE + inject), m = 2..8.
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_qwen4moe_hc_mix_mrow_test -- --ignored --nocapture --test-threads 1

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::hc_mix::{laiath_esimd_hc_combine_norm, HC_MODE_COMBINE, HC_MODE_INIT, HC_MODE_NORM_ONLY};
use laiath_kernels::qwen4moe::{
    laiath_qwen4moe_hc_mix_decode_q8, laiath_qwen4moe_hc_mix_decode_q8_m, laiath_qwen4moe_hc_mix_mrow_q8,
    laiath_qwen4moe_hc_mix_mrow_verify_q8, HC_MIX_DECODE_Q8_M_MAX, HC_MIX_DECODE_SCRATCH, HC_MIX_MROW_ROWS_MAX,
};
use laiath_model::gguf::GgufFile;

const HC: usize = 4;
const HIDDEN: usize = 2048;
const LOW_RANK: usize = 256;
const WIDE: usize = HC * HIDDEN;
const Q8_BLK: usize = 34;
const DT_F32: u32 = 0;
const DT_Q8_0: u32 = 8;
const MM: usize = HC_MIX_MROW_ROWS_MAX;

/// Rows the m-row entry takes on this device: `MM` on the PTL iGPU, main's 20 with the dGPU kernel
/// (d-b70-igpu-dgpu-split).
fn mm_dev() -> usize {
    laiath_kernels::qwen4moe::q4m_cap(MM, laiath_kernels::qwen4moe::dgpu_caps::HC_MIX_MROW_ROWS_MAX)
}

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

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

fn d2h(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
    let mut h = vec![0f32; n];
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

fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

/// weights.rs `split_q8_to_soa`: AOS Q8_0 blocks -> (fp16 scales, int8 values).
fn split_q8_to_soa(packed: &[u8]) -> (Vec<u16>, Vec<i8>) {
    let mut scales = Vec::with_capacity(packed.len() / Q8_BLK);
    let mut values = Vec::with_capacity(packed.len() / Q8_BLK * 32);
    for blk in packed.chunks_exact(Q8_BLK) {
        scales.push(u16::from_le_bytes([blk[0], blk[1]]));
        values.extend(blk[2..].iter().map(|&q| q as i8));
    }
    (scales, values)
}

struct Soa {
    d: DeviceBuffer<u16>,
    q: DeviceBuffer<i8>,
}

fn upload_soa(gpu: &GpuDevice, packed: &[u8]) -> Soa {
    let (d, q) = split_q8_to_soa(packed);
    Soa { d: upload(gpu, &d), q: upload(gpu, &q) }
}

struct Set {
    name: String,
    gamma: DeviceBuffer<f32>,
    down: Soa,
    up: Soa,
    inject: Option<Soa>,
}

fn load_set(gguf: &GgufFile, gpu: &GpuDevice, l: usize, g: &str) -> Set {
    let rb = WIDE / 32 * Q8_BLK;
    let di = read_raw(gguf, &format!("blk.{l}.{g}_down_inject.weight"), DT_Q8_0, &[WIDE as u64, (LOW_RANK + HC) as u64],
        (LOW_RANK + HC) * rb);
    let up = read_raw(gguf, &format!("blk.{l}.{g}_up.weight"), DT_Q8_0, &[LOW_RANK as u64, WIDE as u64],
        WIDE * (LOW_RANK / 32) * Q8_BLK);
    let gm = read_raw(gguf, &format!("blk.{l}.{g}_norm.weight"), DT_F32, &[WIDE as u64], WIDE * 4);
    Set {
        name: format!("blk.{l}.{g}"),
        gamma: upload(gpu, &f32s(&gm)),
        down: upload_soa(gpu, &di[..LOW_RANK * rb]),
        up: upload_soa(gpu, &up),
        inject: Some(upload_soa(gpu, &di[LOW_RANK * rb..])),
    }
}

fn load_head(gguf: &GgufFile, gpu: &GpuDevice) -> Set {
    let dn = read_raw(gguf, "output_hc_down.weight", DT_Q8_0, &[WIDE as u64, LOW_RANK as u64], LOW_RANK * (WIDE / 32) * Q8_BLK);
    let up = read_raw(gguf, "output_hc_up.weight", DT_Q8_0, &[LOW_RANK as u64, WIDE as u64], WIDE * (LOW_RANK / 32) * Q8_BLK);
    let gm = read_raw(gguf, "output_hc_norm.weight", DT_F32, &[WIDE as u64], WIDE * 4);
    Set { name: "output_hc".into(), gamma: upload(gpu, &f32s(&gm)), down: upload_soa(gpu, &dn), up: upload_soa(gpu, &up),
        inject: None }
}

fn load_sets(gguf: &GgufFile, gpu: &GpuDevice) -> (Vec<Set>, Set, f32) {
    let arch = gguf.get_str("general.architecture").expect("arch").to_string();
    let eps = gguf.get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
    let n_layers = gguf.get_u32(&format!("{arch}.block_count")).expect("block_count") as usize;
    let q8_hc = |l: usize| gguf.tensor_info(&format!("blk.{l}.hc_attn_down_inject.weight")).is_some_and(|t| t.dtype == DT_Q8_0);
    let last = (0..n_layers).rev().find(|&l| q8_hc(l)).expect("no Q8_0 hc layer");
    let mut sets = Vec::new();
    for l in [3usize, last] {
        sets.push(load_set(gguf, gpu, l, "hc_attn"));
        sets.push(load_set(gguf, gpu, l, "hc_ffn"));
    }
    (sets, load_head(gguf, gpu), eps)
}

/// m rows of residual + inject ping-pong + output, contiguous ([m, ...] row-major as the verify scratch).
struct State {
    res: DeviceBuffer<f32>,
    inj: [DeviceBuffer<f32>; 2],
    mixed: DeviceBuffer<f32>,
    sc: DeviceBuffer<f32>,
}

impl State {
    fn new(gpu: &GpuDevice) -> Self {
        State {
            res: upload(gpu, &vec![0f32; MM * WIDE]),
            inj: [upload(gpu, &vec![0f32; MM * HC]), upload(gpu, &vec![0f32; MM * HC])],
            mixed: upload(gpu, &vec![0f32; MM * HIDDEN]),
            sc: upload(gpu, &vec![0f32; MM * LOW_RANK + HC_MIX_DECODE_SCRATCH]),
        }
    }
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }
fn n_bit_diff(a: &[f32], b: &[f32]) -> usize { a.iter().zip(b).filter(|(p, q)| p.to_bits() != q.to_bits()).count() }

/// Per-row AR mixes on rows 0..m of `st`.
unsafe fn ar_rows(st: &State, w: &Set, mode: i32, bo: *const f32, p: usize, m: usize, eps: f32) {
    let (wid, wiq) = w.inject.as_ref().map_or((std::ptr::null(), std::ptr::null()), |s| (s.d.as_ptr(), s.q.as_ptr()));
    for t in 0..m {
        let io = if wiq.is_null() { std::ptr::null_mut() } else { unsafe { st.inj[1 - p].as_mut_ptr().add(t * HC) } };
        let rc = unsafe {
            laiath_qwen4moe_hc_mix_decode_q8(
                mode, st.res.as_mut_ptr().add(t * WIDE), if bo.is_null() { bo } else { bo.add(t * HIDDEN) },
                st.inj[p].as_ptr().add(t * HC), w.gamma.as_ptr(), wid, wiq, w.down.d.as_ptr(), w.down.q.as_ptr(),
                w.up.d.as_ptr(), w.up.q.as_ptr(), st.sc.as_mut_ptr(), st.mixed.as_mut_ptr().add(t * HIDDEN), io,
                HC as i32, HIDDEN as i32, LOW_RANK as i32, eps)
        };
        assert_eq!(rc, 0, "hc_mix_decode_q8 row {t} rc={rc}");
    }
}

/// One m-row launch on rows 0..m of `st`.
unsafe fn mrow(st: &State, w: &Set, mode: i32, bo: *const f32, p: usize, m: usize, eps: f32) -> i32 {
    let (wid, wiq) = w.inject.as_ref().map_or((std::ptr::null(), std::ptr::null()), |s| (s.d.as_ptr(), s.q.as_ptr()));
    let io = if wiq.is_null() { std::ptr::null_mut() } else { st.inj[1 - p].as_mut_ptr() };
    unsafe {
        laiath_qwen4moe_hc_mix_mrow_q8(
            mode, m as i32, st.res.as_mut_ptr(), bo, st.inj[p].as_ptr(), w.gamma.as_ptr(), wid, wiq, w.down.d.as_ptr(),
            w.down.q.as_ptr(), w.up.d.as_ptr(), w.up.q.as_ptr(), st.sc.as_mut_ptr(), st.mixed.as_mut_ptr(), io,
            HC as i32, HIDDEN as i32, LOW_RANK as i32, eps)
    }
}

/// Host copy of one weight set (the oracle's input).
struct HostSet {
    gamma: Vec<f32>,
    down: (Vec<u16>, Vec<i8>),
    up: (Vec<u16>, Vec<i8>),
    inject: Option<(Vec<u16>, Vec<i8>)>,
}

fn host_sets(gguf: &GgufFile) -> Vec<HostSet> {
    let arch = gguf.get_str("general.architecture").expect("arch").to_string();
    let n_layers = gguf.get_u32(&format!("{arch}.block_count")).expect("block_count") as usize;
    let q8_hc = |l: usize| gguf.tensor_info(&format!("blk.{l}.hc_attn_down_inject.weight")).is_some_and(|t| t.dtype == DT_Q8_0);
    let last = (0..n_layers).rev().find(|&l| q8_hc(l)).expect("no Q8_0 hc layer");
    let rb = WIDE / 32 * Q8_BLK;
    let mut v = Vec::new();
    for l in [3usize, last] {
        for g in ["hc_attn", "hc_ffn"] {
            let di = read_raw(gguf, &format!("blk.{l}.{g}_down_inject.weight"), DT_Q8_0,
                &[WIDE as u64, (LOW_RANK + HC) as u64], (LOW_RANK + HC) * rb);
            let up = read_raw(gguf, &format!("blk.{l}.{g}_up.weight"), DT_Q8_0, &[LOW_RANK as u64, WIDE as u64],
                WIDE * (LOW_RANK / 32) * Q8_BLK);
            let gm = read_raw(gguf, &format!("blk.{l}.{g}_norm.weight"), DT_F32, &[WIDE as u64], WIDE * 4);
            v.push(HostSet { gamma: f32s(&gm), down: split_q8_to_soa(&di[..LOW_RANK * rb]), up: split_q8_to_soa(&up),
                inject: Some(split_q8_to_soa(&di[LOW_RANK * rb..])) });
        }
    }
    let dn = read_raw(gguf, "output_hc_down.weight", DT_Q8_0, &[WIDE as u64, LOW_RANK as u64], LOW_RANK * (WIDE / 32) * Q8_BLK);
    let up = read_raw(gguf, "output_hc_up.weight", DT_Q8_0, &[LOW_RANK as u64, WIDE as u64], WIDE * (LOW_RANK / 32) * Q8_BLK);
    let gm = read_raw(gguf, "output_hc_norm.weight", DT_F32, &[WIDE as u64], WIDE * 4);
    v.push(HostSet { gamma: f32s(&gm), down: split_q8_to_soa(&dn), up: split_q8_to_soa(&up), inject: None });
    v
}

fn bf16r(v: f32) -> f32 {
    let u = v.to_bits();
    f32::from_bits(u.wrapping_add(0x7FFF + ((u >> 16) & 1)) & 0xFFFF_0000)
}

fn h2f(h: u16) -> f64 {
    let (s, e, m) = ((h >> 15) as i32, ((h >> 10) & 31) as i32, (h & 1023) as f64);
    let v = if e == 0 { m * 2f64.powi(-24) } else { (1.0 + m / 1024.0) * 2f64.powi(e - 15) };
    if s == 1 { -v } else { v }
}

/// f64 oracle of one row's mix: the exact Q8_0 product (q * s, no weight rounding), xn and lo rounded to bf16 where
/// the kernels feed them to a matrix product (as both kernels do), inject on the unrounded xn. Returns (mixed, res, inj).
fn oracle(w: &HostSet, mode: i32, res: &[f32], bo: &[f32], ip: &[f32], eps: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let wv: Vec<f64> =
        (0..HC).map(|s| if mode == HC_MODE_COMBINE { 2.0 / (1.0 + (-(ip[s] as f64) * 0.25).exp()) } else { 1.0 }).collect();
    let mut rn = vec![0f64; WIDE];
    let mut ri = [0f64; HC];
    for s in 0..HC {
        let mut ss = 0.0;
        for j in 0..HIDDEN {
            let r = if mode == HC_MODE_INIT {
                bo[j] as f64
            } else {
                res[s * HIDDEN + j] as f64 + if mode == HC_MODE_COMBINE { bo[j] as f64 * wv[s] } else { 0.0 }
            };
            rn[s * HIDDEN + j] = r;
            ss += r * r;
        }
        ri[s] = 1.0 / (ss / HIDDEN as f64 + eps).sqrt();
    }
    let xn: Vec<f64> = (0..WIDE).map(|k| rn[k] * ri[k / HIDDEN] * w.gamma[k] as f64).collect();
    let xb: Vec<f64> = xn.iter().map(|&x| bf16r(x as f32) as f64).collect();
    let dq = |m: &(Vec<u16>, Vec<i8>), n: usize, row: usize, k: usize| h2f(m.0[row * (n / 32) + k / 32]) * m.1[row * n + k] as f64;
    let lo: Vec<f64> = (0..LOW_RANK)
        .map(|r| {
            let a: f64 = (0..WIDE).map(|k| dq(&w.down, WIDE, r, k) * xb[k]).sum();
            let x = a * 0.25;
            bf16r((x / (1.0 + (-x).exp())) as f32) as f64
        })
        .collect();
    let inj: Vec<f64> = match &w.inject {
        Some(wi) => (0..HC).map(|s| (0..WIDE).map(|k| dq(wi, WIDE, s, k) * xn[k]).sum()).collect(),
        None => vec![0.0; HC],
    };
    let mixed: Vec<f64> = (0..HIDDEN)
        .map(|j| {
            let acc: f64 = (0..HC)
                .map(|s| {
                    let g: f64 = (0..LOW_RANK).map(|i| dq(&w.up, LOW_RANK, s * HIDDEN + j, i) * lo[i]).sum();
                    xn[s * HIDDEN + j] / (1.0 + (-g).exp())
                })
                .sum();
            0.25 * acc
        })
        .collect();
    (mixed, rn, inj)
}

/// max |a - o| / max(max |o|, floor).
fn rel_err(a: &[f32], o: &[f64], floor: f64) -> f64 {
    let sm = o.iter().fold(0f64, |m, v| m.max(v.abs())).max(floor);
    a.iter().zip(o).fold(0f64, |m, (x, y)| m.max((*x as f64 - y).abs())) / sm
}

/// One verify-entry call on rows 0..m of `st` (scratch / weights as `mrow`).
unsafe fn mrow_verify(st: &State, w: &Set, mode: i32, bo: *const f32, p: usize, m: usize, eps: f32) -> i32 {
    let (wid, wiq) = w.inject.as_ref().map_or((std::ptr::null(), std::ptr::null()), |s| (s.d.as_ptr(), s.q.as_ptr()));
    let io = if wiq.is_null() { std::ptr::null_mut() } else { st.inj[1 - p].as_mut_ptr() };
    unsafe {
        laiath_qwen4moe_hc_mix_mrow_verify_q8(
            mode, m as i32, st.res.as_mut_ptr(), bo, st.inj[p].as_ptr(), w.gamma.as_ptr(), wid, wiq, w.down.d.as_ptr(),
            w.down.q.as_ptr(), w.up.d.as_ptr(), w.up.q.as_ptr(), st.sc.as_mut_ptr(), st.mixed.as_mut_ptr(), io,
            HC as i32, HIDDEN as i32, LOW_RANK as i32, eps)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Step {
    Mix(i32),
    PleCombine,
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_hc_mix_mrow_matches_ar() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let (sets, head, eps) = load_sets(&gguf, &gpu);
    println!("eps {eps}, sets {:?} + {}", sets.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), head.name);

    let mut plan: Vec<Step> = vec![Step::Mix(HC_MODE_INIT)];
    plan.extend([Step::Mix(HC_MODE_COMBINE); 5]);
    plan.extend([Step::PleCombine, Step::Mix(HC_MODE_NORM_ONLY)]);
    plan.extend([Step::Mix(HC_MODE_COMBINE); 6]);
    let head_step = plan.len();
    plan.push(Step::Mix(HC_MODE_COMBINE));

    let bo = upload(&gpu, &vec![0f32; MM * HIDDEN]);
    // Forced dGPU kernels on an iGPU (LAIATH_Q4M_FORCE_DGPU_KERNELS=1): main's m-row kernel refuses -5 when its persistent grid is
    // not co-resident (sized for the B70); that is its documented contract, so the walk stops there. On a discrete device rc == 0.
    let dgpu_on_igpu = !laiath_kernels::gpu::q4m_igpu_batch_kernels() && unsafe { laiath_kernels::gpu::laiath_gpu_is_integrated() } == 1;
    'rows: for m in 2..=mm_dev() {
        let (a, b) = (State::new(&gpu), State::new(&gpu));
        let mut rng = Rng::new(20261209 + m as u64);
        let mut p = 0usize;
        let (mut n_mix, mut n_inj) = (0usize, 0usize);
        for (t, &step) in plan.iter().enumerate() {
            let scale = if t == 0 { 1.0 } else { 0.5 };
            let bo_h: Vec<f32> = (0..MM * HIDDEN).map(|_| rng.normal() * scale).collect();
            bo.copy_from_host(&bo_h).unwrap();
            if step == Step::PleCombine {
                for st in [&a, &b] {
                    let rc = unsafe {
                        laiath_esimd_hc_combine_norm(HC_MODE_COMBINE, st.res.as_mut_ptr(), bo.as_ptr(), st.inj[p].as_ptr(),
                            std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(),
                            std::ptr::null_mut(), m as i32, HC as i32, HIDDEN as i32, eps)
                    };
                    assert_eq!(rc, 0, "ple combine rc={rc}");
                }
                gpu.sync();
                continue;
            }
            let Step::Mix(mode) = step else { unreachable!() };
            let w = if t == head_step { &head } else { &sets[n_mix % sets.len()] };
            let bo_p = if mode == HC_MODE_NORM_ONLY { std::ptr::null() } else { bo.as_ptr() };
            unsafe {
                ar_rows(&a, w, mode, bo_p, p, m, eps);
                let rc = mrow(&b, w, mode, bo_p, p, m, eps);
                if rc == -5 && dgpu_on_igpu && t == 0 {
                    println!("DGPU-NONRESIDENT m={m}: dGPU m-row kernel grid not co-resident on this iGPU (rc -5 contract); rows 2..{} checked", m - 1);
                    break 'rows;
                }
                assert_eq!(rc, 0, "m={m} mix {t}: hc_mix_mrow_q8 rc={rc}");
            }
            gpu.sync();
            let (ma, mb) = (d2h(&a.mixed, m * HIDDEN), d2h(&b.mixed, m * HIDDEN));
            let (ra, rb) = (d2h(&a.res, m * WIDE), d2h(&b.res, m * WIDE));
            assert!(ma.iter().chain(&ra).all(|v| v.is_finite()), "m={m} mix {t}: non-finite AR output");
            assert!(ma[..HIDDEN] != ma[HIDDEN..2 * HIDDEN], "m={m} mix {t}: rows 0 and 1 equal, row control vacuous");
            let mut inj_txt = String::from("-");
            if w.inject.is_some() {
                let (ia, ib) = (d2h(&a.inj[1 - p], m * HC), d2h(&b.inj[1 - p], m * HC));
                inj_txt = format!("bitdiff={}", n_bit_diff(&ia, &ib));
                if bits(&ib) != bits(&ia) {
                    println!("m={m} mix {t}: inj_out AR {ia:?} vs m-row {ib:?}; mixed per-row bitdiff {:?}",
                        (0..m).map(|r| n_bit_diff(&ma[r * HIDDEN..(r + 1) * HIDDEN], &mb[r * HIDDEN..(r + 1) * HIDDEN]))
                            .collect::<Vec<_>>());
                }
                assert_eq!(bits(&ib), bits(&ia), "m={m} mix {t} ({}): inj_out not bit-identical", w.name);
                n_inj += 1;
                p = 1 - p;
            }
            println!("m={m} mix {t:2} mode {mode} {:13} mixed bitdiff={} res bitdiff={} inj {inj_txt}",
                w.name, n_bit_diff(&ma, &mb), n_bit_diff(&ra, &rb));
            if bits(&mb) != bits(&ma) || bits(&rb) != bits(&ra) {
                let per_row: Vec<(usize, usize)> = (0..m)
                    .map(|r| (n_bit_diff(&ma[r * HIDDEN..(r + 1) * HIDDEN], &mb[r * HIDDEN..(r + 1) * HIDDEN]),
                              n_bit_diff(&ra[r * WIDE..(r + 1) * WIDE], &rb[r * WIDE..(r + 1) * WIDE])))
                    .collect();
                let first = ma.iter().zip(&mb).position(|(a, b)| a.to_bits() != b.to_bits());
                println!("m={m} mix {t}: per-row (mixed, res) bitdiff {per_row:?}, first mixed diff at {first:?}");
            }
            assert_eq!(bits(&mb), bits(&ma), "m={m} mix {t} ({}): mixed not bit-identical", w.name);
            assert_eq!(bits(&rb), bits(&ra), "m={m} mix {t} ({}): res not bit-identical", w.name);
            n_mix += 1;
        }
        assert!(n_mix >= 8 && n_inj >= 8);
        println!("HC-MIX-MROW m={m}: mixed, res, inj_out of every row bit-identical to the per-row AR mix over {n_mix} mixes");
    }

    // Bad arguments: -4, no launch.
    let st = State::new(&gpu);
    let w = &sets[0];
    let wi = w.inject.as_ref().unwrap();
    let call = |mode: i32, m: i32, res: *mut f32, wid: *const u16, wiq: *const i8, mixed: *mut f32, io: *mut f32, hc: i32,
                e: f32| unsafe {
        laiath_qwen4moe_hc_mix_mrow_q8(mode, m, res, bo.as_ptr(), st.inj[0].as_ptr(), w.gamma.as_ptr(), wid, wiq,
            w.down.d.as_ptr(), w.down.q.as_ptr(), w.up.d.as_ptr(), w.up.q.as_ptr(), st.sc.as_mut_ptr(), mixed, io, hc,
            HIDDEN as i32, LOW_RANK as i32, e)
    };
    let (r, io, mx) = (st.res.as_mut_ptr(), st.inj[1].as_mut_ptr(), st.mixed.as_mut_ptr());
    let (wid, wiq) = (wi.d.as_ptr(), wi.q.as_ptr());
    let c = HC_MODE_COMBINE;
    let h4 = HC as i32;
    assert_eq!(call(c, 0, r, wid, wiq, mx, io, h4, eps), -4, "m 0");
    assert_eq!(call(c, 81, r, wid, wiq, mx, io, h4, eps), -4, "m 81");
    // d-b70-igpu-dgpu-split: main's kernel (`*_dgpu`, every device but PTL) keeps main's 2..=20 contract.
    if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        assert_eq!(call(c, 1, r, wid, wiq, mx, io, h4, eps), -4, "dGPU kernel: m 1");
        assert_eq!(call(c, 21, r, wid, wiq, mx, io, h4, eps), -4, "dGPU kernel: m 21");
    }
    assert_eq!(call(c, 3, r, wid, wiq, mx, io, 2, eps), -4, "hc 2");
    assert_eq!(call(3, 3, r, wid, wiq, mx, io, h4, eps), -4, "mode 3");
    assert_eq!(call(c, 3, r, std::ptr::null(), wiq, mx, io, h4, eps), -4, "w_inject_d null only");
    assert_eq!(call(c, 3, r, wid, wiq, mx, std::ptr::null_mut(), h4, eps), -4, "inject without inj_out");
    assert_eq!(call(c, 3, unsafe { r.add(1) }, wid, wiq, mx, io, h4, eps), -4, "misaligned res");
    assert_eq!(call(c, 3, r, wid, wiq, unsafe { mx.add(2) }, io, h4, eps), -4, "misaligned mixed");
    assert_eq!(call(c, 3, r, wid, wiq, mx, st.inj[0].as_mut_ptr(), h4, eps), -4, "inj_out == inj_prev");
    assert_eq!(call(c, 3, r, wid, wiq, unsafe { r.add(WIDE) }, io, h4, eps), -4, "mixed overlaps res");
    assert_eq!(call(c, 3, r, wid, wiq, mx, io, h4, 0.0), -4, "eps 0");
    gpu.sync();
    println!("*** PASS (qwen4moe hc_mix_mrow_q8 rows bit-identical to the AR mix, m = 2..{}) ***", mm_dev());
    // KD4 (task 12-13 R18): the m band the iGPU one-pass path (launch_o) serves is inside the loop above.
    assert!(mm_dev() >= 8, "m-row cap {} below the one-pass band", mm_dev());
    println!("*** PASS (qwen4moe hc_mix_mrow_q8 one-pass band bit-identical to the AR mix, m = 2..8) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_hc_mix_mrow_verify_tolerance() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let (mut sets, head, eps) = load_sets(&gguf, &gpu);
    sets.push(head);
    let hs = host_sets(&gguf);
    assert_eq!(hs.len(), sets.len());
    let mmax = mm_dev().min(20);
    let ms: Vec<usize> = (2..=8).chain([12, 16, 20]).filter(|&m| m <= mmax).collect();
    let mut rng = Rng::new(20261216);
    let res0: Vec<f32> = (0..MM * WIDE).map(|_| rng.normal() * 0.7).collect();
    let bo0: Vec<f32> = (0..MM * HIDDEN).map(|_| rng.normal() * 0.5).collect();
    let ip0: Vec<f32> = (0..MM * HC).map(|_| rng.normal() * 2.0).collect();
    let bo = upload(&gpu, &bo0);
    let (a, b) = (State::new(&gpu), State::new(&gpu));
    let load = |st: &State, res: &[f32]| {
        st.res.copy_from_host(res).unwrap();
        st.inj[0].copy_from_host(&ip0).unwrap();
        st.mixed.copy_from_host(&vec![f32::NAN; MM * HIDDEN]).unwrap();
        st.inj[1].copy_from_host(&vec![f32::NAN; MM * HC]).unwrap();
    };
    let (mut worst_k, mut worst_ar) = (0f64, 0f64);
    let mut n_case = 0;
    for (si, (w, hw)) in sets.iter().zip(&hs).enumerate() {
        let is_head = si + 1 == sets.len();
        for mode in [HC_MODE_COMBINE, HC_MODE_NORM_ONLY, HC_MODE_INIT] {
            if is_head && mode != HC_MODE_COMBINE {
                continue;
            }
            let bo_p = if mode == HC_MODE_NORM_ONLY { std::ptr::null() } else { bo.as_ptr() };
            let has_inj = w.inject.is_some();
            // AR m = 1 mixes on rows 0..mmax.
            load(&a, &res0);
            unsafe { ar_rows(&a, w, mode, bo_p, 0, mmax, eps) };
            gpu.sync();
            let (am, ar, ai) = (d2h(&a.mixed, mmax * HIDDEN), d2h(&a.res, mmax * WIDE), d2h(&a.inj[1], mmax * HC));
            // Canonical rows: the verify entry at m = mmax.
            load(&b, &res0);
            let rc = unsafe { mrow_verify(&b, w, mode, bo_p, 0, mmax, eps) };
            assert_eq!(rc, 0, "set {si} mode {mode} m={mmax}: verify rc={rc}");
            gpu.sync();
            let (km, kr, ki) = (d2h(&b.mixed, mmax * HIDDEN), d2h(&b.res, mmax * WIDE), d2h(&b.inj[1], mmax * HC));
            assert!(km.iter().chain(&kr).all(|v| v.is_finite()), "set {si} mode {mode}: non-finite verify output");
            assert!(km[..HIDDEN] != km[HIDDEN..2 * HIDDEN], "set {si} mode {mode}: rows 0 and 1 equal, row control vacuous");
            let (mut minv, mut r2r) = (0usize, 0usize);
            for &m in &ms {
                for rep in 0..3 {
                    // rep 0 / 2: the base input (rep 2 = R2R of rep 0); rep 1: rows >= 1 perturbed, row 0 must not change.
                    let mut r1 = res0.clone();
                    if rep == 1 {
                        let mut g2 = Rng::new(m as u64 * 7 + 1);
                        for e in &mut r1[WIDE..] {
                            *e += g2.normal() * 0.1;
                        }
                    }
                    load(&b, &r1);
                    let rc = unsafe { mrow_verify(&b, w, mode, bo_p, 0, m, eps) };
                    assert_eq!(rc, 0, "set {si} mode {mode} m={m}: verify rc={rc}");
                    gpu.sync();
                    let (bm, br, bi) = (d2h(&b.mixed, m * HIDDEN), d2h(&b.res, m * WIDE), d2h(&b.inj[1], m * HC));
                    let rows = if rep == 1 { 1 } else { m };
                    let same = bits(&bm[..rows * HIDDEN]) == bits(&km[..rows * HIDDEN])
                        && bits(&br[..rows * WIDE]) == bits(&kr[..rows * WIDE])
                        && (!has_inj || bits(&bi[..rows * HC]) == bits(&ki[..rows * HC]));
                    if !same {
                        if rep == 2 { r2r += 1 } else { minv += 1 }
                        let first = (0..rows * HIDDEN).find(|&j| bm[j].to_bits() != km[j].to_bits());
                        println!("set {si} mode {mode} m={m} rep {rep}: rows differ from the m={mmax} rows (mixed bitdiff {}, res bitdiff {}, inj bitdiff {}; first mixed diff {:?})",
                            n_bit_diff(&bm[..rows * HIDDEN], &km[..rows * HIDDEN]), n_bit_diff(&br[..rows * WIDE], &kr[..rows * WIDE]),
                            if has_inj { n_bit_diff(&bi[..rows * HC], &ki[..rows * HC]) } else { 0 },
                            first.map(|j| (j / HIDDEN, j % HIDDEN, km[j], bm[j])));
                    }
                }
            }
            assert_eq!(minv, 0, "set {si} mode {mode}: row bits depend on m or on the other rows");
            assert_eq!(r2r, 0, "set {si} mode {mode}: not run-to-run deterministic");
            // Accuracy vs the f64 oracle on rows 0 and 3.
            for r in [0usize, 3] {
                let (om, or, oi) = oracle(hw, mode, &res0[r * WIDE..(r + 1) * WIDE], &bo0[r * HIDDEN..(r + 1) * HIDDEN],
                    &ip0[r * HC..(r + 1) * HC], eps as f64);
                let ek = rel_err(&km[r * HIDDEN..(r + 1) * HIDDEN], &om, 0.0);
                let ea = rel_err(&am[r * HIDDEN..(r + 1) * HIDDEN], &om, 0.0);
                let ekr = rel_err(&kr[r * WIDE..(r + 1) * WIDE], &or, 1.0);
                let ear = rel_err(&ar[r * WIDE..(r + 1) * WIDE], &or, 1.0);
                let (eki, eai) = if has_inj {
                    (rel_err(&ki[r * HC..(r + 1) * HC], &oi, 1.0), rel_err(&ai[r * HC..(r + 1) * HC], &oi, 1.0))
                } else {
                    (0.0, 0.0)
                };
                // vs AR (observation only): mixed max_abs / max_rel.
                let (mut mabs, mut mrel) = (0f64, 0f64);
                for j in 0..HIDDEN {
                    let (x, y) = (km[r * HIDDEN + j] as f64, am[r * HIDDEN + j] as f64);
                    mabs = mabs.max((x - y).abs());
                    mrel = mrel.max((x - y).abs() / y.abs().max(1e-3));
                }
                println!("HC-MROW-VERIFY set {si} mode {mode} row {r}: vs oracle mixed K {ek:.3e} AR {ea:.3e} | res K {ekr:.3e} AR {ear:.3e} | inj K {eki:.3e} AR {eai:.3e} | vs AR mixed max_abs {mabs:.3e} max_rel(|y|>=1e-3) {mrel:.3e}");
                let lim = |e_ar: f64| (1.5 * e_ar).max(1e-3);
                assert!(ek <= lim(ea), "set {si} mode {mode} row {r}: mixed error vs oracle {ek:.3e} > max(1.5 x AR {ea:.3e}, 1e-3)");
                assert!(ekr <= lim(ear), "set {si} mode {mode} row {r}: res error vs oracle {ekr:.3e} > max(1.5 x AR {ear:.3e}, 1e-3)");
                assert!(eki <= lim(eai), "set {si} mode {mode} row {r}: inj error vs oracle {eki:.3e} > max(1.5 x AR {eai:.3e}, 1e-3)");
                worst_k = worst_k.max(ek);
                worst_ar = worst_ar.max(ea);
            }
            n_case += 1;
        }
    }
    assert!(n_case >= 13);

    // -4 contract of the verify entry (no launch).
    let st = State::new(&gpu);
    let w = &sets[0];
    let wi = w.inject.as_ref().unwrap();
    let call = |mode: i32, m: i32, res: *mut f32, wdq: *const i8, mixed: *mut f32, e: f32| unsafe {
        laiath_qwen4moe_hc_mix_mrow_verify_q8(mode, m, res, bo.as_ptr(), st.inj[0].as_ptr(), w.gamma.as_ptr(), wi.d.as_ptr(),
            wi.q.as_ptr(), w.down.d.as_ptr(), wdq, w.up.d.as_ptr(), w.up.q.as_ptr(), st.sc.as_mut_ptr(), mixed,
            st.inj[1].as_mut_ptr(), HC as i32, HIDDEN as i32, LOW_RANK as i32, e)
    };
    let (r, mx, c) = (st.res.as_mut_ptr(), st.mixed.as_mut_ptr(), HC_MODE_COMBINE);
    let dq = w.down.q.as_ptr();
    assert_eq!(call(c, 0, r, dq, mx, eps), -4, "m 0");
    assert_eq!(call(c, mmax as i32 + 1, r, dq, mx, eps), -4, "m above the band");
    assert_eq!(call(3, 3, r, dq, mx, eps), -4, "mode 3");
    assert_eq!(call(c, 3, unsafe { r.add(1) }, dq, mx, eps), -4, "misaligned res");
    assert_eq!(call(c, 3, r, dq, unsafe { r.add(WIDE) }, eps), -4, "mixed overlaps res");
    assert_eq!(call(c, 3, r, dq, mx, 0.0), -4, "eps 0");
    // -5 fallback: W_down q at a 16 B (not 64 B) offset -> the `_dgpu` kernel runs: bits equal to the old entry on the
    // same pointers.
    let qh = {
        let mut v = vec![0i8; LOW_RANK * WIDE];
        w.down.q.copy_to_host(&mut v).unwrap();
        v
    };
    let mut padded = vec![0i8; 64];
    padded.extend(&qh);
    let qd = upload(&gpu, &padded);
    let dq16 = unsafe { qd.as_ptr().add(16) };
    if (qd.as_ptr() as usize) % 64 == 0 {
        let m = 3;
        let (x, y) = (State::new(&gpu), State::new(&gpu));
        for st2 in [&x, &y] {
            st2.res.copy_from_host(&res0).unwrap();
            st2.inj[0].copy_from_host(&ip0).unwrap();
        }
        let rc = unsafe {
            laiath_qwen4moe_hc_mix_mrow_verify_q8(c, m, x.res.as_mut_ptr(), bo.as_ptr(), x.inj[0].as_ptr(), w.gamma.as_ptr(),
                wi.d.as_ptr(), wi.q.as_ptr(), w.down.d.as_ptr(), dq16, w.up.d.as_ptr(), w.up.q.as_ptr(), x.sc.as_mut_ptr(),
                x.mixed.as_mut_ptr(), x.inj[1].as_mut_ptr(), HC as i32, HIDDEN as i32, LOW_RANK as i32, eps)
        };
        assert_eq!(rc, 0, "verify entry with a 16 B aligned W_down q: rc={rc}");
        let rc = unsafe {
            laiath_qwen4moe_hc_mix_mrow_q8(c, m, y.res.as_mut_ptr(), bo.as_ptr(), y.inj[0].as_ptr(), w.gamma.as_ptr(),
                wi.d.as_ptr(), wi.q.as_ptr(), w.down.d.as_ptr(), dq16, w.up.d.as_ptr(), w.up.q.as_ptr(), y.sc.as_mut_ptr(),
                y.mixed.as_mut_ptr(), y.inj[1].as_mut_ptr(), HC as i32, HIDDEN as i32, LOW_RANK as i32, eps)
        };
        assert_eq!(rc, 0, "old entry (same 16 B aligned W_down q) rc={rc}");
        gpu.sync();
        let n = m as usize * HIDDEN;
        assert_eq!(bits(&d2h(&x.mixed, n)), bits(&d2h(&y.mixed, n)), "-5 fallback: mixed differs from the `_dgpu` kernel");
        println!("HC-MROW-VERIFY -5 fallback (16 B aligned W_down q) = `_dgpu` kernel bits");
    }
    gpu.sync();
    println!("*** PASS (qwen4moe hc_mix_mrow_verify_q8: vs f64 oracle mixed worst K {worst_k:.3e} / AR {worst_ar:.3e}, m-invariant over {ms:?}, R2R) ***");
}

/// Cross-call hand-off stress of the verify entry (the serving pattern: many calls back to back in the queue, inputs
/// and weights changing every call, no host sync in between). Per round, `NV` states each get one call (own res /
/// block_out / outputs; random weight set, mode INIT or NORM_ONLY (both leave the inputs unchanged, so a state can be
/// re-run), m mostly 2..=8 (one launch) and sometimes 12 / 16 / 20), with AR decode mixes on a side state in between;
/// then one sync and every row is compared bitwise with that state's canonical rows (same set + mode at m = mmax, run
/// alone with a sync). A launch that read another launch's cross-WG partials shows up as a bit difference.
/// `HC_MROW_STRESS_ROUNDS` (default 150).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_hc_mix_mrow_verify_stress() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let (mut sets, head, eps) = load_sets(&gguf, &gpu);
    sets.push(head);
    let rounds: usize = std::env::var("HC_MROW_STRESS_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(150);
    let mmax = mm_dev().min(20);
    const NV: usize = 8;
    let modes = [HC_MODE_INIT, HC_MODE_NORM_ONLY];
    let mut rng = Rng::new(20261217);
    let res0: Vec<Vec<f32>> = (0..NV).map(|_| (0..MM * WIDE).map(|_| rng.normal() * 0.7).collect()).collect();
    let bos: Vec<DeviceBuffer<f32>> =
        (0..NV).map(|_| upload(&gpu, &(0..MM * HIDDEN).map(|_| rng.normal() * 0.5).collect::<Vec<f32>>())).collect();
    let sts: Vec<State> = (0..NV).map(|_| State::new(&gpu)).collect();
    let side = State::new(&gpu);
    for (v, st) in sts.iter().enumerate() {
        st.res.copy_from_host(&res0[v]).unwrap();
    }
    let bo_of = |v: usize, mode: i32| if mode == HC_MODE_NORM_ONLY { std::ptr::null() } else { bos[v].as_ptr() };
    // canonical[v][set][mode] = (mixed, res, inj) rows 0..mmax
    let mut canon = Vec::new();
    for v in 0..NV {
        let mut per_set = Vec::new();
        for w in &sets {
            let mut per_mode = Vec::new();
            for &mode in &modes {
                let rc = unsafe { mrow_verify(&sts[v], w, mode, bo_of(v, mode), 0, mmax, eps) };
                assert_eq!(rc, 0);
                gpu.sync();
                per_mode.push((bits(&d2h(&sts[v].mixed, mmax * HIDDEN)), bits(&d2h(&sts[v].res, mmax * WIDE)),
                    bits(&d2h(&sts[v].inj[1], mmax * HC))));
            }
            per_set.push(per_mode);
        }
        canon.push(per_set);
    }
    let mlist: Vec<usize> = [2usize, 3, 4, 5, 6, 7, 8, 3, 5, 8, 3, 5, 8, 12, 16, 20].into_iter().filter(|&m| m <= mmax).collect();
    let (mut n_single, mut n_multi, mut f_single, mut f_multi) = (0usize, 0usize, 0usize, 0usize);
    for round in 0..rounds {
        let mut plan = Vec::new();
        for v in 0..NV {
            let si = (rng.next() % sets.len() as u64) as usize;
            let mi = (rng.next() % 2) as usize;
            let m = mlist[(rng.next() % mlist.len() as u64) as usize];
            let w = &sets[si];
            let rc = unsafe { mrow_verify(&sts[v], w, modes[mi], bo_of(v, modes[mi]), 0, m, eps) };
            assert_eq!(rc, 0);
            if rng.next() % 3 == 0 {
                unsafe { ar_rows(&side, &sets[(si + 1) % sets.len()], HC_MODE_INIT, bos[v].as_ptr(), 0, 1, eps) };
            }
            plan.push((si, mi, m));
        }
        gpu.sync();
        for (v, &(si, mi, m)) in plan.iter().enumerate() {
            let has_inj = sets[si].inject.is_some();
            let (cm, cr, ci) = &canon[v][si][mi];
            let bm = bits(&d2h(&sts[v].mixed, m * HIDDEN));
            let br = bits(&d2h(&sts[v].res, m * WIDE));
            let bi = bits(&d2h(&sts[v].inj[1], m * HC));
            let ok = bm[..] == cm[..m * HIDDEN] && br[..] == cr[..m * WIDE] && (!has_inj || bi[..] == ci[..m * HC]);
            if m <= 8 { n_single += 1 } else { n_multi += 1 }
            if !ok {
                if m <= 8 { f_single += 1 } else { f_multi += 1 }
                let nd = bm.iter().zip(&cm[..m * HIDDEN]).filter(|(a, b)| a != b).count();
                let rows: Vec<usize> = (0..m).filter(|&r| bm[r * HIDDEN..(r + 1) * HIDDEN] != cm[r * HIDDEN..(r + 1) * HIDDEN]).collect();
                println!("STRESS round {round} state {v} set {si} mode {} m={m}: mixed bitdiff {nd} rows {rows:?}", modes[mi]);
            }
        }
    }
    println!("HC-MROW-STRESS calls single-launch {n_single} (fail {f_single}), multi-launch {n_multi} (fail {f_multi})");
    assert_eq!(f_single + f_multi, 0, "verify entry: cross-call hand-off race");
    println!("*** PASS (qwen4moe hc_mix_mrow_verify stress: {} calls back to back, bitwise = canonical) ***", n_single + n_multi);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="structural",
)]
#[test]
#[ignore]
fn qwen4moe_hc_mix_mrow_bench() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let (sets, _head, eps) = load_sets(&gguf, &gpu);
    let iters: usize = std::env::var("HC_MROW_BENCH_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(400);
    let st = State::new(&gpu);
    let mut rng = Rng::new(7);
    let bo = upload(&gpu, &(0..MM * HIDDEN).map(|_| rng.normal() * 0.01).collect::<Vec<f32>>());
    unsafe { ar_rows(&st, &sets[0], HC_MODE_INIT, bo.as_ptr(), 0, MM, eps) };
    gpu.sync();
    // Rotate over the 4 layer weight sets (as decode does: each mix reads other weights than the last one).
    let time = |f: &dyn Fn(usize)| -> f64 {
        for k in 0..20 {
            f(k);
        }
        gpu.sync();
        let t0 = std::time::Instant::now();
        for k in 0..iters {
            f(k);
        }
        gpu.sync();
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    };
    let ar1 = time(&|k| unsafe { ar_rows(&st, &sets[k % sets.len()], HC_MODE_COMBINE, bo.as_ptr(), k & 1, 1, eps) });
    println!("HC-MROW-BENCH m=1 AR {ar1:.2} us/mix");
    // KD4 (task 12-13 R18, RT-244): per-row cost of one m-row call, m = 1..=8 (information, no threshold). On the
    // iGPU m = 2..8 is the one-pass launch (each W_down / W_up / W_inject element loaded into registers once per
    // consuming thread; kernel-design-kd4.md), m = 1 the row-tiled launch.
    let mut us_m = [0f64; 9];
    for m in 1..=8usize {
        let t = time(&|k| unsafe {
            let rc = mrow(&st, &sets[k % sets.len()], HC_MODE_COMBINE, bo.as_ptr(), k & 1, m, eps);
            assert_eq!(rc, 0, "mrow rc={rc}");
        });
        us_m[m] = t;
        println!("[hc-mrow-bench] m={m} us={t:.2} us_per_row={:.2}", t / m as f64);
    }
    println!("[hc-mrow-bench] ratio_m8_m5={:.3}", us_m[8] / us_m[5]);
    if laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        println!("[hc-mrow-bench] weight_fetch_per_consuming_thread=1 (W_down, W_up, W_inject; one pass, m = 2..8)");
    }
    for m in 2..=8usize.min(MM) {
        let ar = time(&|k| unsafe { ar_rows(&st, &sets[k % sets.len()], HC_MODE_COMBINE, bo.as_ptr(), k & 1, m, eps) });
        let mr = time(&|k| unsafe {
            let rc = mrow(&st, &sets[k % sets.len()], HC_MODE_COMBINE, bo.as_ptr(), k & 1, m, eps);
            assert_eq!(rc, 0, "mrow rc={rc}");
        });
        // K-M5 two-launch m-row path of the decode entry (LAIATH_Q4M_VERIFY_PTL_KERNELS=1 arm), for the A/B; that
        // entry takes m <= HC_MIX_DECODE_Q8_M_MAX rows only.
        if m <= HC_MIX_DECODE_Q8_M_MAX {
            let km5 = time(&|k| unsafe {
                let w = &sets[k % sets.len()];
                let (wid, wiq) = w.inject.as_ref().map_or((std::ptr::null(), std::ptr::null()), |s| (s.d.as_ptr(), s.q.as_ptr()));
                let rc = laiath_qwen4moe_hc_mix_decode_q8_m(
                    HC_MODE_COMBINE, st.res.as_mut_ptr(), bo.as_ptr(), st.inj[k & 1].as_ptr(), w.gamma.as_ptr(), wid, wiq,
                    w.down.d.as_ptr(), w.down.q.as_ptr(), w.up.d.as_ptr(), w.up.q.as_ptr(), st.sc.as_mut_ptr(),
                    st.mixed.as_mut_ptr(), st.inj[1 - (k & 1)].as_mut_ptr(), m as i32, HC as i32, HIDDEN as i32,
                    LOW_RANK as i32, eps);
                assert_eq!(rc, 0, "decode_q8_m rc={rc}");
            });
            println!("HC-MROW-BENCH m={m} AR x{m} {ar:.2} us | m-row {mr:.2} us | m-row / AR-one {:.2}x | saving {:.2} us/mix             | K-M5 decode_q8_m {km5:.2} us", mr / ar1, ar - mr);
        } else {
            println!("HC-MROW-BENCH m={m} AR x{m} {ar:.2} us | m-row {mr:.2} us | m-row / AR-one {:.2}x | saving {:.2} us/mix",
                mr / ar1, ar - mr);
        }
        // One call then a device sync per iteration (the LAIATH_TRACE_SYNC=1 view of a call: queue + launch + sync).
        let n_sync = 200usize;
        let t0 = std::time::Instant::now();
        for k in 0..n_sync {
            let rc = unsafe { mrow(&st, &sets[k % sets.len()], HC_MODE_COMBINE, bo.as_ptr(), k & 1, m, eps) };
            assert_eq!(rc, 0, "mrow rc={rc}");
            gpu.sync();
        }
        println!("HC-MROW-BENCH-SYNC m={m} m-row call + sync {:.2} us", t0.elapsed().as_secs_f64() * 1e6 / n_sync as f64);
    }
}

/// Device time per mix with the hc weights cold in L2, as in decode (each mix of a forward reads another layer's
/// weights, ~4.3 MB per set): the calls rotate over `HC_MROW_COLD_COPIES` (default 24, ~105 MB) device copies of the
/// 4 layer weight sets, so every call reads its weights from memory. m = 1 (AR), 2..=8, 16 and 20.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="structural",
)]
#[test]
#[ignore]
fn qwen4moe_hc_mix_mrow_bench_cold() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let copies: usize = std::env::var("HC_MROW_COLD_COPIES").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let iters: usize = std::env::var("HC_MROW_BENCH_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(400);
    let mut sets = Vec::new();
    let mut eps = 0.0;
    while sets.len() < copies {
        let (s, _head, e) = load_sets(&gguf, &gpu);
        eps = e;
        sets.extend(s);
    }
    sets.truncate(copies);
    let st = State::new(&gpu);
    let mut rng = Rng::new(11);
    let bo = upload(&gpu, &(0..MM * HIDDEN).map(|_| rng.normal() * 0.01).collect::<Vec<f32>>());
    unsafe { ar_rows(&st, &sets[0], HC_MODE_INIT, bo.as_ptr(), 0, MM, eps) };
    gpu.sync();
    let time = |f: &dyn Fn(usize)| -> f64 {
        for k in 0..copies {
            f(k);
        }
        gpu.sync();
        let t0 = std::time::Instant::now();
        for k in 0..iters {
            f(k);
        }
        gpu.sync();
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    };
    let ar1 = time(&|k| unsafe { ar_rows(&st, &sets[k % copies], HC_MODE_COMBINE, bo.as_ptr(), k & 1, 1, eps) });
    println!("HC-MROW-COLD copies={copies} m=1 AR {ar1:.2} us/mix");
    // HC_MROW_COLD_MS=3,5,8 limits the m list (e.g. for per-kernel counter runs).
    let ms: Vec<usize> = std::env::var("HC_MROW_COLD_MS").ok().map_or_else(
        || (2..=8).chain([16, 20]).collect(),
        |v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect());
    for m in ms {
        let mr = time(&|k| unsafe {
            let rc = mrow(&st, &sets[k % copies], HC_MODE_COMBINE, bo.as_ptr(), k & 1, m, eps);
            assert_eq!(rc, 0, "mrow rc={rc}");
        });
        let mv = time(&|k| unsafe {
            let rc = mrow_verify(&st, &sets[k % copies], HC_MODE_COMBINE, bo.as_ptr(), k & 1, m, eps);
            assert_eq!(rc, 0, "mrow_verify rc={rc}");
        });
        println!("HC-MROW-COLD copies={copies} m={m} m-row {mr:.2} us/mix | per row {:.2} us | / AR-one {:.2}x | verify entry {mv:.2} us/mix",
            mr / m as f64, mr / ar1);
    }
}
