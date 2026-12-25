// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP batch, KB2: the MoE blocks raised to `1..=80` rows (16 sessions x 5 verify rows) in one call of
//! three device submissions, each distinct routed expert of the union of all rows' top-8 read once per call:
//!  - `laiath_qwen4moe_moe_q4k_decode_rows` (real Q4_K / Q5_K / Q8_0 layer 19 of `LAIATH_Q4M_GGUF`),
//!  - `laiath_qwen4moe_moe_iq4xs_decode_rows` (real IQ4_XS layer 4),
//!  - `laiath_qwen4moe_moe_q5k_decode_rows` (real Q5_K / Q6_K layer 35),
//!  - `laiath_qwen4moe_mtp_moe_q5k` (the MTP block all-Q5_K MoE; random Q5_K weights of the block-40 shape).
//!
//! `batch_moe_bitident`: 80 input rows laid out as 16 "sessions" of 5 rows: sessions whose rows are close to one
//! base (overlapping expert sets inside the session), sessions of independent rows (little overlap), sessions that
//! repeat an earlier session (full overlap across sessions) or perturb it (partial overlap), and one all-NaN row (the
//! top-8 falls back to expert 0 in all 8 slots: duplicate slots). For every kernel and R in {1, 2, 5, 6, 8, 12, 24,
//! 40, 80}: ONE call over rows 0 .. R-1 on poisoned scratch; every per-row field (out, logits, idx, wgt, act, and the
//! kernel's other scratch rows) of row r equals the m = 1 call on row r bit for bit (the AR m = 1 kernel for the
//! three decode MoE kernels, the entry's own m = 1 call for the MTP MoE), and no row >= R is written. Every call
//! raises `laiath_kernels::submit_count()` by exactly 3 at every R (three launches: router + shared expert, routed
//! gate/up over the expert union, down + combine; DA-13: no loop over rows / sessions around a submit). R = 0 and
//! R = 81 are refused without a submission.
//!
//! `r2r_qwen4moe_batch_moe`: each kernel at R in {12, 24, 30, 31, 80} (the Q4_K kernel's row-group launch 2 at
//! m = 6..30 and its R-row launch 2 at m = 31..80), twice, on buffers never cleared between the runs: every output
//! and scratch field bitwise equal (`tests/r2r_util.rs`).
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips). Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_qwen4moe_batch_moe_test -- --include-ignored <name> --exact --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use std::collections::BTreeSet;
use std::io::{Read, Seek, SeekFrom};
use std::sync::Mutex;

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::{
    laiath_qwen4moe_moe_iq4xs_decode, laiath_qwen4moe_moe_iq4xs_decode_rows, laiath_qwen4moe_moe_q4k_decode,
    laiath_qwen4moe_moe_q4k_decode_rows, laiath_qwen4moe_moe_q5k_decode, laiath_qwen4moe_moe_q5k_decode_rows,
    MOE_Q4K_DECODE_ROWS_M_MAX,
};
use laiath_kernels::qwen4moe_mtp_moe::{laiath_qwen4moe_mtp_moe_q5k, MtpMoeScratch, Q5View, MTP_MOE_M_MAX};
use laiath_kernels::submit_count;
use laiath_model::gguf::GgufFile;
use laiath_test_macros::laiath_test;

const RS: [usize; 9] = [1, 2, 5, 6, 8, 12, 24, 40, 80];
const RMAX: usize = 80;
/// R2R row counts: the row-group launch 2 of the Q4_K kernel (m = 6..30: last group partial at 12 and 24, full at
/// the 30 cap) and the R-row launch 2 (31 at the boundary, 80 at the cap).
const R2R_RS: [usize; 5] = [12, 24, 30, 31, 80];
const HID: usize = 2048;
const FFN: usize = 512;
const NEXP: usize = 256;
const K: usize = 8;
const SUBMITS: u64 = 3;
const SENTINEL: u32 = 0x7fa5_a5a5;
const NAN_ROW: usize = 13;

const Q4_BLK: usize = 144;
const Q5_BLK: usize = 176;
const Q6_BLK: usize = 210;
const Q8_BLK: usize = 34;
const IQ4_BLK: usize = 136;
const DT_Q4_K: u32 = 12;
const DT_Q5_K: u32 = 13;
const DT_Q6_K: u32 = 14;
const DT_Q8_0: u32 = 8;
const DT_IQ4_XS: u32 = 23;
const Q4K_FIELDS: [(usize, usize); 4] = [(0, 2), (2, 2), (4, 12), (16, 128)];
const Q5K_FIELDS: [(usize, usize); 5] = [(0, 2), (2, 2), (4, 12), (16, 32), (48, 128)];
const Q6K_FIELDS: [(usize, usize); 4] = [(0, 128), (128, 64), (192, 16), (208, 2)];

/// The two tests share the process-wide submit counter and the union buffer: one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 { (self.next() >> 40) as f32 / (1u64 << 24) as f32 }
    fn normal(&mut self) -> f32 {
        let u1 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> { (0..n).map(|_| (self.next() >> 56) as u8).collect() }
}

fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}
fn rd<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h[..n]).unwrap();
    h
}

/// 80 rows = 16 sessions x 5 rows (see the file comment); row NAN_ROW all NaN.
fn session_rows() -> Vec<f32> {
    let mut rng = Rng::new(0xB2);
    let mut v = vec![0.0f32; RMAX * HID];
    let mut bases: Vec<Vec<f32>> = Vec::new();
    for s in 0..16 {
        let base: Vec<f32> = (0..HID).map(|_| rng.normal()).collect();
        bases.push(base.clone());
        for t in 0..5 {
            let r = s * 5 + t;
            for i in 0..HID {
                v[r * HID + i] = match s % 4 {
                    0 => base[i] + 0.3 * rng.normal(),
                    1 => rng.normal(),
                    2 => v[(r - 10) * HID + i],
                    _ => bases[s - 3][i] + 0.5 * rng.normal(),
                };
            }
        }
    }
    for i in 0..HID {
        v[NAN_ROW * HID + i] = f32::NAN;
    }
    v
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

// ---------------------------------------------------------------- per-row fields (u32 bit views)
/// The per-row output and scratch buffers of one kernel, `rows` rows each, as raw 32-bit words.
struct Fields {
    names: Vec<&'static str>,
    width: Vec<usize>,
    bufs: Vec<DeviceBuffer<u32>>,
    rows: usize,
}
impl Fields {
    fn new(gpu: &GpuDevice, rows: usize, spec: &[(&'static str, usize)]) -> Self {
        Fields {
            names: spec.iter().map(|s| s.0).collect(),
            width: spec.iter().map(|s| s.1).collect(),
            bufs: spec.iter().map(|s| gpu.alloc::<u32>(rows * s.1).unwrap()).collect(),
            rows,
        }
    }
    fn p(&self, name: &str) -> *mut u32 {
        let i = self.names.iter().position(|n| *n == name).unwrap_or_else(|| panic!("no field {name}"));
        self.bufs[i].as_mut_ptr()
    }
    fn f(&self, name: &str) -> *mut f32 { self.p(name) as *mut f32 }
    fn poison(&self) {
        for (b, w) in self.bufs.iter().zip(&self.width) {
            b.copy_from_host(&vec![SENTINEL; self.rows * w]).unwrap();
        }
    }
    /// Host copy: per field, all rows.
    fn host(&self) -> Vec<Vec<u32>> { self.bufs.iter().zip(&self.width).map(|(b, w)| rd(b, self.rows * w)).collect() }
    fn bytes(&self, rows: usize) -> Vec<u8> {
        self.bufs.iter().zip(&self.width).flat_map(|(b, w)| rd(b, rows * w)).flat_map(|v| v.to_le_bytes()).collect()
    }
}

// ---------------------------------------------------------------- the four kernels
struct KqLayer {
    router: DeviceBuffer<u16>,
    gate: Vec<DeviceBuffer<u8>>,
    up: Vec<DeviceBuffer<u8>>,
    down: Vec<DeviceBuffer<u8>>,
    shg: Vec<DeviceBuffer<u8>>,
    shu: Vec<DeviceBuffer<u8>>,
    shd: Vec<DeviceBuffer<u8>>,
    gis: DeviceBuffer<f32>,
}
struct Iq4Layer {
    router: DeviceBuffer<f32>,
    gate: DeviceBuffer<u8>,
    up: DeviceBuffer<u8>,
    down: Vec<DeviceBuffer<u8>>,
    shg: Vec<DeviceBuffer<u8>>,
    shu: Vec<DeviceBuffer<u8>>,
    shd: Vec<DeviceBuffer<u8>>,
    gis: DeviceBuffer<f32>,
}
struct W5 {
    d: DeviceBuffer<u16>,
    dmin: DeviceBuffer<u16>,
    sc: DeviceBuffer<u8>,
    qh: DeviceBuffer<u8>,
    qs: DeviceBuffer<u8>,
}
impl W5 {
    fn view(&self) -> Q5View {
        Q5View {
            d: self.d.as_ptr() as *const u8, dmin: self.dmin.as_ptr() as *const u8, sc: self.sc.as_ptr(),
            qh: self.qh.as_ptr(), qs: self.qs.as_ptr(),
        }
    }
}
struct MtpBlock {
    router: DeviceBuffer<f32>,
    sgate_w: DeviceBuffer<f32>,
    w: [W5; 6], // routed gate, up, down; shared gate, up, down
}

fn bf16_router(gpu: &GpuDevice, gguf: &GgufFile, name: &str) -> DeviceBuffer<u16> {
    let f = up(gpu, &f32s(&read_tensor(gguf, name, 0, NEXP * HID * 4)));
    let r = gpu.alloc::<u16>(NEXP * HID).unwrap();
    assert_eq!(unsafe { ew::laiath_esimd_f32_to_bf16_copy(f.as_ptr(), r.as_mut_ptr(), (NEXP * HID) as i32) }, 0);
    gpu.sync();
    r
}
fn q8(gpu: &GpuDevice, b: Vec<u8>) -> Vec<DeviceBuffer<u8>> {
    planes(&b, Q8_BLK, &[(0, 2), (2, 32)]).iter().map(|p| up(gpu, p)).collect()
}
fn pl(gpu: &GpuDevice, b: Vec<u8>, blk: usize, f: &[(usize, usize)]) -> Vec<DeviceBuffer<u8>> {
    planes(&b, blk, f).iter().map(|p| up(gpu, p)).collect()
}
fn shexp(gpu: &GpuDevice, gguf: &GgufFile, l: usize) -> [Vec<DeviceBuffer<u8>>; 3] {
    let n = |s: &str| format!("blk.{l}.{s}.weight");
    [
        q8(gpu, read_tensor(gguf, &n("ffn_gate_shexp"), DT_Q8_0, FFN * (HID / 32) * Q8_BLK)),
        q8(gpu, read_tensor(gguf, &n("ffn_up_shexp"), DT_Q8_0, FFN * (HID / 32) * Q8_BLK)),
        q8(gpu, read_tensor(gguf, &n("ffn_down_shexp"), DT_Q8_0, HID * (FFN / 32) * Q8_BLK)),
    ]
}

fn load_kq(gpu: &GpuDevice, gguf: &GgufFile, l: usize, dt_gu: u32, blk: usize, f_gu: &[(usize, usize)], dt_d: u32,
           dblk: usize, f_d: &[(usize, usize)]) -> KqLayer {
    let n = |s: &str| format!("blk.{l}.{s}.weight");
    let gub = NEXP * FFN * (HID / 256) * blk;
    let [shg, shu, shd] = shexp(gpu, gguf, l);
    KqLayer {
        router: bf16_router(gpu, gguf, &n("ffn_gate_inp")),
        gate: pl(gpu, read_tensor(gguf, &n("ffn_gate_exps"), dt_gu, gub), blk, f_gu),
        up: pl(gpu, read_tensor(gguf, &n("ffn_up_exps"), dt_gu, gub), blk, f_gu),
        down: pl(gpu, read_tensor(gguf, &n("ffn_down_exps"), dt_d, NEXP * HID * (FFN / 256) * dblk), dblk, f_d),
        shg, shu, shd,
        gis: up(gpu, &f32s(&read_tensor(gguf, &n("ffn_gate_inp_shexp"), 0, HID * 4))),
    }
}
fn load_iq4(gpu: &GpuDevice, gguf: &GgufFile, l: usize) -> Iq4Layer {
    let n = |s: &str| format!("blk.{l}.{s}.weight");
    let iqb = NEXP * FFN * (HID / 256) * IQ4_BLK;
    let [shg, shu, shd] = shexp(gpu, gguf, l);
    Iq4Layer {
        router: up(gpu, &f32s(&read_tensor(gguf, &n("ffn_gate_inp"), 0, NEXP * HID * 4))),
        gate: up(gpu, &read_tensor(gguf, &n("ffn_gate_exps"), DT_IQ4_XS, iqb)),
        up: up(gpu, &read_tensor(gguf, &n("ffn_up_exps"), DT_IQ4_XS, iqb)),
        down: pl(gpu, read_tensor(gguf, &n("ffn_down_exps"), DT_Q5_K, NEXP * HID * (FFN / 256) * Q5_BLK), Q5_BLK,
                 &Q5K_FIELDS),
        shg, shu, shd,
        gis: up(gpu, &f32s(&read_tensor(gguf, &n("ffn_gate_inp_shexp"), 0, HID * 4))),
    }
}
fn make_w5(gpu: &GpuDevice, rows: usize, cols: usize, r: &mut Rng) -> W5 {
    let nb = rows * cols / 256;
    let mut f16 = |lo: f32, span: f32| half::f16::from_f32(10f32.powf(lo + span * r.unit())).to_bits();
    let d: Vec<u16> = (0..nb).map(|i| if i == 3 { 0 } else { f16(-3.0, 1.0) }).collect();
    let dmin: Vec<u16> = (0..nb).map(|_| f16(-3.5, 1.0)).collect();
    W5 {
        d: up(gpu, &d), dmin: up(gpu, &dmin), sc: up(gpu, &r.bytes(nb * 12)), qh: up(gpu, &r.bytes(nb * 32)),
        qs: up(gpu, &r.bytes(nb * 128)),
    }
}
fn make_mtp(gpu: &GpuDevice) -> MtpBlock {
    let mut r = Rng::new(0x40);
    let router: Vec<f32> = (0..NEXP * HID).map(|_| (r.unit() - 0.5) * 0.05).collect();
    let sgate: Vec<f32> = (0..HID).map(|_| (r.unit() - 0.5) * 0.05).collect();
    MtpBlock {
        router: up(gpu, &router), sgate_w: up(gpu, &sgate),
        w: [
            make_w5(gpu, NEXP * FFN, HID, &mut r), make_w5(gpu, NEXP * FFN, HID, &mut r),
            make_w5(gpu, NEXP * HID, FFN, &mut r), make_w5(gpu, FFN, HID, &mut r), make_w5(gpu, FFN, HID, &mut r),
            make_w5(gpu, HID, FFN, &mut r),
        ],
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Kq,
    Iq4,
    Q5k,
    Mtp,
}
const KINDS: [Kind; 4] = [Kind::Kq, Kind::Iq4, Kind::Q5k, Kind::Mtp];

fn spec(k: Kind) -> Vec<(&'static str, usize)> {
    let mut v = vec![("out", HID), ("logits", NEXP), ("idx", K), ("wgt", K), ("act", K * FFN)];
    match k {
        Kind::Kq => v.extend([("sha", FFN), ("ssc", 1), ("xr", HID)]),
        Kind::Iq4 => v.extend([("sha", FFN), ("ssc", 1)]),
        Kind::Q5k => v.extend([("sha", FFN), ("ssc", 1), ("xr", HID), ("xs", HID / 32)]),
        Kind::Mtp => v.extend([("sh_gate", FFN), ("sh_up", FFN), ("sh_act", FFN), ("sh_scalar", 1)]),
    }
    v
}

struct Fix {
    gpu: GpuDevice,
    x: DeviceBuffer<f32>,
    kq: KqLayer,
    iq4: Iq4Layer,
    q5k: KqLayer,
    mtp: MtpBlock,
    ctr: DeviceBuffer<u32>,
}

fn fixture() -> Fix {
    assert_eq!(MOE_Q4K_DECODE_ROWS_M_MAX, RMAX);
    assert_eq!(MTP_MOE_M_MAX, RMAX);
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let kq = load_kq(&gpu, &gguf, 19, DT_Q4_K, Q4_BLK, &Q4K_FIELDS, DT_Q5_K, Q5_BLK, &Q5K_FIELDS);
    let iq4 = load_iq4(&gpu, &gguf, 4);
    let q5k = load_kq(&gpu, &gguf, 35, DT_Q5_K, Q5_BLK, &Q5K_FIELDS, DT_Q6_K, Q6_BLK, &Q6K_FIELDS);
    let mtp = make_mtp(&gpu);
    println!("BATCH-MOE layers kq=19 iq4=4 q5k=35 mtp=synthetic ({path})");
    Fix { x: up(&gpu, &session_rows()), kq, iq4, q5k, mtp, ctr: up(&gpu, &vec![0u32; 2 * RMAX]), gpu }
}

/// One call of kernel `k` on rows x[0 .. m) into `f` (rows 0 .. m). `ar`: the AR m = 1 kernel (m must be 1).
fn call(fx: &Fix, k: Kind, x: *const f32, f: &Fields, m: usize, ar: bool) -> i32 {
    let h = |v: &Vec<DeviceBuffer<u8>>, i: usize| v[i].as_ptr() as *const u16;
    let b = |v: &Vec<DeviceBuffer<u8>>, i: usize| v[i].as_ptr();
    let c = |v: &Vec<DeviceBuffer<u8>>| v[1].as_ptr() as *const i8;
    let (hd, ff, ne, kk) = (HID as i32, FFN as i32, NEXP as i32, K as i32);
    let ctr = fx.ctr.as_mut_ptr();
    let (out, lg, idx, wgt, act) = (f.f("out"), f.f("logits"), f.p("idx") as *mut i32, f.f("wgt"), f.f("act"));
    unsafe {
        match k {
            Kind::Kq => {
                let w = &fx.kq;
                if ar {
                    laiath_qwen4moe_moe_q4k_decode(x, w.router.as_ptr(), h(&w.gate, 0), h(&w.gate, 1), b(&w.gate, 2),
                        b(&w.gate, 3), h(&w.up, 0), h(&w.up, 1), b(&w.up, 2), b(&w.up, 3), h(&w.down, 0), h(&w.down, 1),
                        b(&w.down, 2), b(&w.down, 3), b(&w.down, 4), h(&w.shg, 0), c(&w.shg), h(&w.shu, 0), c(&w.shu),
                        h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(), out, lg, idx, wgt, act, f.f("sha"), f.f("ssc"),
                        f.f("xr"), hd, ff, ne, kk)
                } else {
                    laiath_qwen4moe_moe_q4k_decode_rows(x, w.router.as_ptr(), h(&w.gate, 0), h(&w.gate, 1),
                        b(&w.gate, 2), b(&w.gate, 3), h(&w.up, 0), h(&w.up, 1), b(&w.up, 2), b(&w.up, 3), h(&w.down, 0),
                        h(&w.down, 1), b(&w.down, 2), b(&w.down, 3), b(&w.down, 4), h(&w.shg, 0), c(&w.shg),
                        h(&w.shu, 0), c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(), out, lg, idx, wgt, act,
                        f.f("sha"), f.f("ssc"), f.f("xr"), hd, ff, ne, kk, m as i32)
                }
            }
            Kind::Iq4 => {
                let w = &fx.iq4;
                if ar {
                    laiath_qwen4moe_moe_iq4xs_decode(x, w.router.as_ptr(), w.gate.as_ptr(), w.up.as_ptr(),
                        h(&w.down, 0), h(&w.down, 1), b(&w.down, 2), b(&w.down, 3), b(&w.down, 4), h(&w.shg, 0),
                        c(&w.shg), h(&w.shu, 0), c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(), out, lg, idx, wgt,
                        act, f.f("sha"), f.f("ssc"), hd, ff, ne, kk)
                } else {
                    laiath_qwen4moe_moe_iq4xs_decode_rows(x, w.router.as_ptr(), w.gate.as_ptr(), w.up.as_ptr(),
                        h(&w.down, 0), h(&w.down, 1), b(&w.down, 2), b(&w.down, 3), b(&w.down, 4), h(&w.shg, 0),
                        c(&w.shg), h(&w.shu, 0), c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(), out, lg, idx, wgt,
                        act, f.f("sha"), f.f("ssc"), hd, ff, ne, kk, m as i32)
                }
            }
            Kind::Q5k => {
                let w = &fx.q5k;
                let dsc = w.down[2].as_ptr() as *const i8;
                if ar {
                    laiath_qwen4moe_moe_q5k_decode(x, w.router.as_ptr(), h(&w.gate, 0), h(&w.gate, 1), b(&w.gate, 2),
                        b(&w.gate, 3), b(&w.gate, 4), h(&w.up, 0), h(&w.up, 1), b(&w.up, 2), b(&w.up, 3), b(&w.up, 4),
                        b(&w.down, 0), b(&w.down, 1), dsc, h(&w.down, 3), h(&w.shg, 0), c(&w.shg), h(&w.shu, 0),
                        c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(), out, lg, idx, wgt, act, f.f("sha"),
                        f.f("ssc"), f.f("xr"), f.f("xs"), ctr, hd, ff, ne, kk)
                } else {
                    laiath_qwen4moe_moe_q5k_decode_rows(x, w.router.as_ptr(), h(&w.gate, 0), h(&w.gate, 1),
                        b(&w.gate, 2), b(&w.gate, 3), b(&w.gate, 4), h(&w.up, 0), h(&w.up, 1), b(&w.up, 2), b(&w.up, 3),
                        b(&w.up, 4), b(&w.down, 0), b(&w.down, 1), dsc, h(&w.down, 3), h(&w.shg, 0), c(&w.shg),
                        h(&w.shu, 0), c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(), out, lg, idx, wgt, act,
                        f.f("sha"), f.f("ssc"), f.f("xr"), f.f("xs"), ctr, hd, ff, ne, kk, m as i32)
                }
            }
            Kind::Mtp => {
                let md = &fx.mtp;
                let s = MtpMoeScratch {
                    logits: lg, idx, wgt, sh_gate: f.f("sh_gate"), sh_up: f.f("sh_up"), sh_act: f.f("sh_act"),
                    sh_scalar: f.f("sh_scalar"), act, ctr,
                };
                let v = |i: usize| md.w[i].view();
                laiath_qwen4moe_mtp_moe_q5k([v(0), v(1), v(2)], [v(3), v(4), v(5)], md.router.as_ptr(),
                    md.sgate_w.as_ptr(), x, out, m as i32, s, hd, ff, ne, kk)
            }
        }
    }
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn batch_moe_bitident() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    let gpu = &fx.gpu;
    let xp = |t: usize| unsafe { fx.x.as_ptr().add(t * HID) };
    for k in KINDS {
        let sp = spec(k);
        // Reference: the m = 1 call on each of the 80 rows (AR kernel; the MTP MoE: its own m = 1 call).
        let f1 = Fields::new(gpu, 1, &sp);
        let mut want: Vec<Vec<Vec<u32>>> = Vec::with_capacity(RMAX); // [row][field][width]
        for t in 0..RMAX {
            f1.poison();
            assert_eq!(call(&fx, k, xp(t), &f1, 1, k != Kind::Mtp), 0, "{k:?} m=1 reference row {t}");
            gpu.sync();
            want.push(f1.host());
        }
        let idx_i = sp.iter().position(|s| s.0 == "idx").unwrap();
        assert!(want[NAN_ROW][idx_i].iter().all(|&e| e == 0), "{k:?}: NaN row expected the expert-0 fallback");
        let fr = Fields::new(gpu, RMAX, &sp);
        for &r in RS.iter() {
            fr.poison();
            let c0 = submit_count();
            let rc = call(&fx, k, fx.x.as_ptr(), &fr, r, false);
            let c1 = submit_count();
            assert_eq!(rc, 0, "{k:?} R={r}: rc");
            assert_eq!(c1 - c0, SUBMITS, "{k:?} R={r}: submit_count delta");
            gpu.sync();
            let got = fr.host();
            for (fi, name) in sp.iter().map(|s| s.0).enumerate() {
                let w = sp[fi].1;
                for row in 0..r {
                    let g = &got[fi][row * w..(row + 1) * w];
                    if g != want[row][fi].as_slice() {
                        let i = g.iter().zip(&want[row][fi]).position(|(a, b)| a != b).unwrap();
                        let n = g.iter().zip(&want[row][fi]).filter(|(a, b)| a != b).count();
                        panic!("{k:?} R={r} row={row} field={name}: {n} of {w} differ, first at {i} (got {:#x} want {:#x})",
                               g[i], want[row][fi][i]);
                    }
                }
                assert!(got[fi][r * w..].iter().all(|&v| v == SENTINEL), "{k:?} R={r} field={name}: wrote past row R");
            }
            let union: BTreeSet<u32> = (0..r).flat_map(|row| want[row][idx_i].iter().copied()).collect();
            println!("BATCH-MOE {k:?} R={r} union={} of {} slots: bit-equal to m=1, submits={}", union.len(), r * K, c1 - c0);
        }
        // Refused without a submission.
        let c0 = submit_count();
        assert_eq!(call(&fx, k, fx.x.as_ptr(), &fr, 0, false), -4, "{k:?} R=0");
        assert_eq!(call(&fx, k, fx.x.as_ptr(), &fr, RMAX + 1, false), -4, "{k:?} R=81");
        assert_eq!(submit_count(), c0, "{k:?}: a refused call made a submission");
    }
    println!("*** PASS batch_moe_bitident (R in {RS:?}) ***");
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn r2r_qwen4moe_batch_moe() {
    use r2r_util::assert_r2r_bitexact;
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    for k in KINDS {
        for &r in R2R_RS.iter() {
            let f = Fields::new(&fx.gpu, r, &spec(k));
            // Buffers allocated once and never cleared between the runs.
            assert_r2r_bitexact(2, || {
                assert_eq!(call(&fx, k, fx.x.as_ptr(), &f, r, false), 0);
                fx.gpu.sync();
                f.bytes(r)
            });
            println!("R2R-BATCH-MOE {k:?} R={r} ok");
        }
    }
    println!("*** PASS r2r_qwen4moe_batch_moe (R in {R2R_RS:?}) ***");
}

// ---------------------------------------------------------------- 12-11 S2 KR-K1a: the MoE R-row entries
// Helpers of `gpu_qwen4moe_df2b_test.rs` (`df2b_rrow_bitident`, `df2b_r2r_rrow`, `df2b_budget`): the four
// `laiath_kernels::qwen4moe_moe_rrow` entries on this file's fixture (real layers 19 / 4 / 35, synthetic MTP block).

/// Row cap of the R-row entries (R_SERVE_MAX).
#[allow(dead_code)]
const RR_MAX: usize = laiath_kernels::qwen4moe_moe_rrow::MOE_RROW_R_MAX;

/// One R-row call of kernel `k` on rows x[0 .. m) into `f` (rows 0 .. m).
#[allow(dead_code)]
fn call_rrow(fx: &Fix, k: Kind, x: *const f32, f: &Fields, m: usize) -> i32 {
    use laiath_kernels::qwen4moe_moe_rrow as rr;
    let h = |v: &Vec<DeviceBuffer<u8>>, i: usize| v[i].as_ptr() as *const u16;
    let b = |v: &Vec<DeviceBuffer<u8>>, i: usize| v[i].as_ptr();
    let c = |v: &Vec<DeviceBuffer<u8>>| v[1].as_ptr() as *const i8;
    let (hd, ff, ne, kk) = (HID as i32, FFN as i32, NEXP as i32, K as i32);
    let ctr = fx.ctr.as_mut_ptr();
    let (out, lg, idx, wgt, act) = (f.f("out"), f.f("logits"), f.p("idx") as *mut i32, f.f("wgt"), f.f("act"));
    unsafe {
        match k {
            Kind::Kq => {
                let w = &fx.kq;
                rr::laiath_qwen4moe_moe_q4k_rrow_dgpu(x, w.router.as_ptr(), h(&w.gate, 0), h(&w.gate, 1), b(&w.gate, 2),
                    b(&w.gate, 3), h(&w.up, 0), h(&w.up, 1), b(&w.up, 2), b(&w.up, 3), h(&w.down, 0), h(&w.down, 1),
                    b(&w.down, 2), b(&w.down, 3), b(&w.down, 4), h(&w.shg, 0), c(&w.shg), h(&w.shu, 0), c(&w.shu),
                    h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(), out, lg, idx, wgt, act, f.f("sha"), f.f("ssc"),
                    f.f("xr"), hd, ff, ne, kk, m as i32)
            }
            Kind::Iq4 => {
                let w = &fx.iq4;
                rr::laiath_qwen4moe_moe_iq4xs_rrow_dgpu(x, w.router.as_ptr(), w.gate.as_ptr(), w.up.as_ptr(), h(&w.down, 0),
                    h(&w.down, 1), b(&w.down, 2), b(&w.down, 3), b(&w.down, 4), h(&w.shg, 0), c(&w.shg), h(&w.shu, 0),
                    c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(), out, lg, idx, wgt, act, f.f("sha"), f.f("ssc"),
                    hd, ff, ne, kk, m as i32)
            }
            Kind::Q5k => {
                let w = &fx.q5k;
                let dsc = w.down[2].as_ptr() as *const i8;
                rr::laiath_qwen4moe_moe_q5k_rrow_dgpu(x, w.router.as_ptr(), h(&w.gate, 0), h(&w.gate, 1), b(&w.gate, 2),
                    b(&w.gate, 3), b(&w.gate, 4), h(&w.up, 0), h(&w.up, 1), b(&w.up, 2), b(&w.up, 3), b(&w.up, 4),
                    b(&w.down, 0), b(&w.down, 1), dsc, h(&w.down, 3), h(&w.shg, 0), c(&w.shg), h(&w.shu, 0), c(&w.shu),
                    h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(), out, lg, idx, wgt, act, f.f("sha"), f.f("ssc"), f.f("xr"),
                    f.f("xs"), ctr, hd, ff, ne, kk, m as i32)
            }
            Kind::Mtp => {
                let md = &fx.mtp;
                let s = MtpMoeScratch {
                    logits: lg, idx, wgt, sh_gate: f.f("sh_gate"), sh_up: f.f("sh_up"), sh_act: f.f("sh_act"),
                    sh_scalar: f.f("sh_scalar"), act, ctr,
                };
                let v = |i: usize| md.w[i].view();
                rr::laiath_qwen4moe_mtp_moe_q5k_rrow_dgpu([v(0), v(1), v(2)], [v(3), v(4), v(5)], md.router.as_ptr(),
                    md.sgate_w.as_ptr(), x, out, m as i32, s, hd, ff, ne, kk)
            }
        }
    }
}

/// The solo verify of one session of `n` rows: the AR m = 1 kernel at n = 1 (the MTP MoE: its m = 1 call), else the
/// solo rows entry (dGPU on B70).
#[allow(dead_code)]
fn call_solo(fx: &Fix, k: Kind, x: *const f32, f: &Fields, n: usize) -> i32 {
    call(fx, k, x, f, n, n == 1 && k != Kind::Mtp)
}

#[allow(dead_code)]
fn kind_name(k: Kind) -> &'static str {
    match k {
        Kind::Kq => "q4k",
        Kind::Iq4 => "iq4xs",
        Kind::Q5k => "q5k",
        Kind::Mtp => "mtp_q5k",
    }
}

#[allow(dead_code)]
fn starts_of(ns: &[usize]) -> Vec<usize> {
    ns.iter().scan(0usize, |a, &n| { let s = *a; *a += n; Some(s) }).collect()
}

/// The ragged tables of `df2b_rrow_bitident` (the KR-K1c list).
#[allow(dead_code)]
const DF2B_TABLES: [&[usize]; 6] = [&[1], &[8], &[1, 1, 1, 1], &[8, 8, 2, 3], &[4, 4, 4, 4], &[8, 8, 8, 8]];

/// `df2b_rrow_bitident` rows of KR-K1a: per kernel, every R in 1..=32 (one call over rows 0 .. R-1 of the fixture
/// sessions on poisoned scratch) bit-equal to the m = 1 call on each row, rows >= R untouched, the submission count
/// fixed inside each route band (at most 4); the ragged tables vs the solo verify on each session's rows alone,
/// bitwise; R = 0 and R = 33 refused without a submission.
#[allow(dead_code)]
pub(crate) fn df2b_rrow_check() {
    let fx = fixture();
    let gpu = &fx.gpu;
    let xp = |t: usize| unsafe { fx.x.as_ptr().add(t * HID) };
    for k in KINDS {
        let sp = spec(k);
        let f1 = Fields::new(gpu, 1, &sp);
        let mut want: Vec<Vec<Vec<u32>>> = Vec::with_capacity(RR_MAX);
        for t in 0..RR_MAX {
            f1.poison();
            assert_eq!(call(&fx, k, xp(t), &f1, 1, k != Kind::Mtp), 0, "{k:?} m=1 reference row {t}");
            gpu.sync();
            want.push(f1.host());
        }
        let idx_i = sp.iter().position(|s| s.0 == "idx").unwrap();
        let fr = Fields::new(gpu, RR_MAX, &sp);
        let mut subs: Vec<u64> = Vec::new();
        for r in 1..=RR_MAX {
            fr.poison();
            let c0 = submit_count();
            assert_eq!(call_rrow(&fx, k, fx.x.as_ptr(), &fr, r), 0, "{k:?} R={r}: rc");
            subs.push(submit_count() - c0);
            gpu.sync();
            let got = fr.host();
            for (fi, (name, w)) in sp.iter().enumerate() {
                for row in 0..r {
                    let g = &got[fi][row * w..(row + 1) * w];
                    let wv = &want[row][fi];
                    if g != wv.as_slice() {
                        let i = g.iter().zip(wv).position(|(a, b)| a != b).unwrap();
                        let n = g.iter().zip(wv).filter(|(a, b)| a != b).count();
                        panic!("{k:?} R={r} row={row} field={name}: {n} of {w} differ, first at {i} (got {:#x} want {:#x})",
                               g[i], wv[i]);
                    }
                }
                assert!(got[fi][r * w..].iter().all(|&v| v == SENTINEL), "{k:?} R={r} field={name}: wrote past row R");
            }
            let union: BTreeSet<u32> = (0..r).flat_map(|row| want[row][idx_i].iter().copied()).collect();
            println!("DF2B-RROW-MOE {} R={r} union={} bit-equal to m=1 submits={}", kind_name(k), union.len(),
                     subs[r - 1]);
        }
        // Fixed submissions: the R-row band (from the last R whose count differs, at most R = 11) has one count,
        // 1..=4 (the routed m = 1 / solo entries of the dGPU files count none); no count grows with R.
        let top = *subs.last().unwrap();
        let band = subs.iter().rposition(|&s| s != top).map_or(0, |i| i + 1);
        assert!(band <= 11 && (1..=4).contains(&top) && subs.iter().all(|&s| s <= 4), "{k:?}: submissions {subs:?}");
        // Ragged tables vs the solo verify per session (one call over all sessions' rows).
        for ns in DF2B_TABLES {
            let r: usize = ns.iter().sum();
            fr.poison();
            assert_eq!(call_rrow(&fx, k, fx.x.as_ptr(), &fr, r), 0, "{k:?} table {ns:?}");
            gpu.sync();
            let got = fr.host();
            for (si, (&n, s0)) in ns.iter().zip(starts_of(ns)).enumerate() {
                let fs = Fields::new(gpu, n, &sp);
                fs.poison();
                assert_eq!(call_solo(&fx, k, xp(s0), &fs, n), 0, "{k:?} table {ns:?} solo session {si}");
                gpu.sync();
                let solo = fs.host();
                for (fi, (name, w)) in sp.iter().enumerate() {
                    assert!(got[fi][s0 * w..(s0 + n) * w] == solo[fi][..n * w],
                            "{k:?} table {ns:?} session {si} field={name}: R-row call differs from the solo verify");
                }
            }
            println!("DF2B-RROW-MOE {} table={ns:?} R={r}: every session bit-equal to its solo verify", kind_name(k));
        }
        let c0 = submit_count();
        assert_eq!(call_rrow(&fx, k, fx.x.as_ptr(), &fr, 0), -4, "{k:?} R=0");
        assert_eq!(call_rrow(&fx, k, fx.x.as_ptr(), &fr, RR_MAX + 1), -4, "{k:?} R=33");
        assert_eq!(submit_count(), c0, "{k:?}: a refused call made a submission");
    }
}

/// `df2b_r2r_rrow` rows of KR-K1a: each kernel at R in {6, 11, 21, 32} twice on buffers never cleared, bitwise equal.
#[allow(dead_code)]
pub(crate) fn df2b_rrow_r2r() {
    let fx = fixture();
    for k in KINDS {
        for r in [6usize, 11, 21, 32] {
            let f = Fields::new(&fx.gpu, r, &spec(k));
            r2r_util::assert_r2r_bitexact(2, || {
                assert_eq!(call_rrow(&fx, k, fx.x.as_ptr(), &f, r), 0);
                fx.gpu.sync();
                f.bytes(r)
            });
            println!("R2R-DF2B-RROW-MOE {} R={r} ok", kind_name(k));
        }
    }
}

/// One `df2b_budget` measurement of KR-K1a: dtype, table, R, union U, t_us of one R-row call, the sum of the solo
/// verify calls over the same sessions' rows (warm back-to-back, same run).
#[allow(dead_code)]
pub(crate) struct MoeTime {
    pub dtype: &'static str,
    pub table: Vec<usize>,
    pub r: usize,
    pub u: usize,
    pub t: f64,
    pub solo: f64,
}

/// `df2b_budget` rows of KR-K1a for every kernel and table in `tables`.
#[allow(dead_code)]
pub(crate) fn df2b_rrow_time(tables: &[&[usize]], tm: fn(&GpuDevice, &mut dyn FnMut() -> i32) -> f64) -> Vec<MoeTime> {
    let fx = fixture();
    let gpu = &fx.gpu;
    let mut v = Vec::new();
    for k in KINDS {
        let sp = spec(k);
        let idx_i = sp.iter().position(|s| s.0 == "idx").unwrap();
        let fr = Fields::new(gpu, RR_MAX, &sp);
        for &ns in tables {
            let r: usize = ns.iter().sum();
            let fs: Vec<Fields> = ns.iter().map(|&n| Fields::new(gpu, n, &sp)).collect();
            let st = starts_of(ns);
            let solo = tm(gpu, &mut || {
                let mut acc = 0;
                for (si, &n) in ns.iter().enumerate() {
                    acc |= call_solo(&fx, k, unsafe { fx.x.as_ptr().add(st[si] * HID) }, &fs[si], n);
                }
                acc
            });
            let t = tm(gpu, &mut || call_rrow(&fx, k, fx.x.as_ptr(), &fr, r));
            let u: BTreeSet<u32> = fr.host()[idx_i][..r * K].iter().copied().collect();
            v.push(MoeTime { dtype: kind_name(k), table: ns.to_vec(), r, u: u.len(), t, solo });
        }
    }
    v
}
