// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MoE expert offload kernels (task 12-10-qwen4-moe-offload-16g KD1, plan C-PTR / C-EQ): the route +
//! experts pairs of sycl/esimd_qwen4moe_moe_{iq4,kq,q5k}_rows.cpp against the resident fused kernels, BIT FOR BIT.
//!
//! Synthetic weights per band (IQ4_XS + Q5_K, Q4_K + Q5_K, Q5_K + Q6_K; Q8_0 shared expert), generated once as one
//! C-PTR record per expert ([gate][up][down], store plane order) and scattered into the resident plane-major layout
//! (plane p of the resident tensor = concat over experts of each record's plane p), so both layouts hold the same
//! bytes. Per band and m in {1, 2, 3, 5}, three input sets (independent, correlated, identical rows):
//!   route(m) -> idx read back -> one device allocation per distinct expert (a pool slot) -> token-major record table
//!   -> experts(m). Every scratch field (logits, idx, wgt, sha, ssc, act, xr, xs) and out of the offload pair has the
//!   bits of the resident rows kernel (m >= 2) and of the resident m = 1 kernel on each row; a second offload run
//!   with poisoned scratch and a table of per-(row, slot) record copies (distinct addresses) is bit-identical (R2R).
//! Duplicate-expert case: m = 3 with row 1 all NaN (top-8 falls back to expert 0 in every slot).
//! -4 contract: m = 0, m = 6, null record table.
//! `OFFLOAD-TIMING` lines: route + experts vs the resident m = 1 call (records already resident, no SSD).
//!
//! Needs a GPU (fails otherwise, never self-skips). Run:
//!   cargo test --release -p laiath-kernels --features sycl -- qwen4moe_offload --nocapture

#![cfg(feature = "sycl")]

use std::collections::BTreeMap;

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe as q;

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const HIDDEN: usize = 2048;
const FFN: usize = 512;
const NEXP: usize = 256;
const K: usize = 8;
const NB: usize = 4096; // quant blocks per expert matrix (512 x 8 and 2048 x 2)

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
    fn fill(&mut self, b: &mut [u8]) {
        for c in b.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
    }
    /// A small positive fp16 scale (0.001 .. 0.008).
    fn scale16(&mut self) -> [u8; 2] { half::f16::from_f32(0.001 + 0.007 * self.unit()).to_le_bytes() }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind { Raw, F16, Iq4Aos }

#[derive(Clone, Copy, PartialEq, Debug)]
enum Band { Iq4, Q4k, Q5k }

/// Record planes of one band in record order: (kind, bytes).
fn planes(band: Band) -> Vec<(Kind, usize)> {
    let q4k = [(Kind::F16, NB * 2), (Kind::F16, NB * 2), (Kind::Raw, NB * 12), (Kind::Raw, NB * 128)];
    let q5k = [(Kind::F16, NB * 2), (Kind::F16, NB * 2), (Kind::Raw, NB * 12), (Kind::Raw, NB * 32), (Kind::Raw, NB * 128)];
    let q6k = [(Kind::Raw, NB * 128), (Kind::Raw, NB * 64), (Kind::Raw, NB * 16), (Kind::F16, NB * 2)];
    let iq4 = [(Kind::Iq4Aos, NB * 136)];
    match band {
        Band::Iq4 => [&iq4[..], &iq4[..], &q5k[..]].concat(),
        Band::Q4k => [&q4k[..], &q4k[..], &q5k[..]].concat(),
        Band::Q5k => [&q5k[..], &q5k[..], &q6k[..]].concat(),
    }
}

fn rec_lens(band: Band) -> (usize, usize, usize) {
    match band {
        Band::Iq4 => q::MOE_OFFLOAD_REC_IQ4XS,
        Band::Q4k => q::MOE_OFFLOAD_REC_Q4K,
        Band::Q5k => q::MOE_OFFLOAD_REC_Q5K,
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

fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + (((u >> 16) & 1) + 0x7fff)) >> 16) as u16
}

/// One synthetic layer: host records (C-PTR) plus the resident device layout built from them.
struct Layer {
    band: Band,
    recs: Vec<Vec<u8>>,          // [NEXP] record bytes
    resident: Vec<DeviceBuffer<u8>>, // one device buffer per record plane, plane-major over experts
    router_f32: DeviceBuffer<f32>,
    router_bf16: DeviceBuffer<u16>,
    shg: (DeviceBuffer<u16>, DeviceBuffer<i8>),
    shu: (DeviceBuffer<u16>, DeviceBuffer<i8>),
    shd: (DeviceBuffer<u16>, DeviceBuffer<i8>),
    gis: DeviceBuffer<f32>,
}

fn make_layer(gpu: &GpuDevice, band: Band, seed: u64) -> Layer {
    let mut rng = Rng::new(seed);
    let pl = planes(band);
    let (g, u, d) = rec_lens(band);
    let rec_len: usize = pl.iter().map(|p| p.1).sum();
    assert_eq!(rec_len, g + u + d, "{band:?}: plane table != C-PTR record lengths");
    let mut recs = Vec::with_capacity(NEXP);
    for _ in 0..NEXP {
        let mut r = vec![0u8; rec_len];
        rng.fill(&mut r);
        let mut off = 0;
        for &(kind, len) in &pl {
            match kind {
                Kind::Raw => {}
                Kind::F16 => for c in r[off..off + len].chunks_exact_mut(2) { c.copy_from_slice(&rng.scale16()); },
                Kind::Iq4Aos => for c in r[off..off + len].chunks_exact_mut(136) { c[0..2].copy_from_slice(&rng.scale16()); },
            }
            off += len;
        }
        recs.push(r);
    }
    let mut resident = Vec::new();
    let mut off = 0;
    for &(_, len) in &pl {
        let mut plane = Vec::with_capacity(NEXP * len);
        for r in &recs { plane.extend_from_slice(&r[off..off + len]); }
        resident.push(upload(gpu, &plane));
        off += len;
    }
    let router: Vec<f32> = (0..NEXP * HIDDEN).map(|_| 0.05 * rng.normal()).collect();
    let router_bf: Vec<u16> = router.iter().map(|&v| bf16_bits(v)).collect();
    let mut q8 = |rows: usize, cols: usize| {
        let sc: Vec<u16> = (0..rows * cols / 32).map(|_| u16::from_le_bytes(rng.scale16())).collect();
        let mut va = vec![0u8; rows * cols];
        rng.fill(&mut va);
        let va: Vec<i8> = va.into_iter().map(|b| b as i8).collect();
        (upload(gpu, &sc), upload(gpu, &va))
    };
    let shg = q8(FFN, HIDDEN);
    let shu = q8(FFN, HIDDEN);
    let shd = q8(HIDDEN, FFN);
    let gis: Vec<f32> = (0..HIDDEN).map(|_| 0.05 * rng.normal()).collect();
    Layer {
        band, recs, resident, router_f32: upload(gpu, &router), router_bf16: upload(gpu, &router_bf),
        shg, shu, shd, gis: upload(gpu, &gis),
    }
}

/// Scratch for `rows` rows (fields a band does not use stay unread).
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
    rows: usize,
}

impl Scratch {
    fn new(gpu: &GpuDevice, rows: usize) -> Self {
        let s = Scratch {
            out: gpu.alloc(rows * HIDDEN).unwrap(), logits: gpu.alloc(rows * NEXP).unwrap(),
            idx: gpu.alloc(rows * K).unwrap(), wgt: gpu.alloc(rows * K).unwrap(), act: gpu.alloc(rows * K * FFN).unwrap(),
            sha: gpu.alloc(rows * FFN).unwrap(), ssc: gpu.alloc(rows).unwrap(), xr: gpu.alloc(rows * HIDDEN).unwrap(),
            xs: gpu.alloc(rows * HIDDEN / 32).unwrap(), ctr: gpu.alloc(16).unwrap(), rows,
        };
        s.ctr.copy_from_host(&[0u32; 16]).unwrap();
        s.poison();
        s
    }
    /// Every data buffer filled with a sentinel bit pattern (idx with -1), so an entry never written shows.
    fn poison(&self) {
        let rows = self.rows;
        let f = |b: &DeviceBuffer<f32>, n: usize| b.copy_from_host(&vec![f32::from_bits(0x7fa5_a5a5); n]).unwrap();
        f(&self.out, rows * HIDDEN); f(&self.logits, rows * NEXP); f(&self.wgt, rows * K);
        f(&self.act, rows * K * FFN); f(&self.sha, rows * FFN); f(&self.ssc, rows); f(&self.xr, rows * HIDDEN);
        f(&self.xs, rows * HIDDEN / 32);
        self.idx.copy_from_host(&vec![-1i32; rows * K]).unwrap();
    }
    /// Row r of every field the band writes, as bits.
    fn row(&self, band: Band, r: usize) -> Vec<(&'static str, Vec<u32>)> {
        let rows = self.rows;
        fn sl<T: Copy + Default>(b: &DeviceBuffer<T>, rows: usize, w: usize, r: usize, f: impl Fn(T) -> u32) -> Vec<u32> {
            d2h(b, rows * w)[r * w..(r + 1) * w].iter().map(|&v| f(v)).collect()
        }
        let mut v = vec![
            ("out", sl(&self.out, rows, HIDDEN, r, f32::to_bits)),
            ("logits", sl(&self.logits, rows, NEXP, r, f32::to_bits)),
            ("idx", sl(&self.idx, rows, K, r, |x: i32| x as u32)),
            ("wgt", sl(&self.wgt, rows, K, r, f32::to_bits)),
            ("act", sl(&self.act, rows, K * FFN, r, f32::to_bits)),
            ("sha", sl(&self.sha, rows, FFN, r, f32::to_bits)),
            ("ssc", sl(&self.ssc, rows, 1, r, f32::to_bits)),
        ];
        if band != Band::Iq4 { v.push(("xr", sl(&self.xr, rows, HIDDEN, r, f32::to_bits))); }
        if band == Band::Q5k { v.push(("xs", sl(&self.xs, rows, HIDDEN / 32, r, f32::to_bits))); }
        v
    }
}

const SH: (i32, i32, i32, i32) = (HIDDEN as i32, FFN as i32, NEXP as i32, K as i32);

/// Resident fused kernel: m = 1 -> the AR kernel, m >= 2 -> the rows kernel.
fn resident(w: &Layer, s: &Scratch, x: *const f32, m: usize) -> i32 {
    let p = |i: usize| w.resident[i].as_ptr();
    let h = |i: usize| w.resident[i].as_ptr() as *const u16;
    let (hd, ff, ne, k) = SH;
    let mi = m as i32;
    unsafe {
        match w.band {
            Band::Iq4 => {
                let a = (x, w.router_f32.as_ptr(), p(0), p(1), h(2), h(3), p(4), p(5), p(6));
                if m == 1 {
                    q::laiath_qwen4moe_moe_iq4xs_decode(a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8,
                        w.shg.0.as_ptr(), w.shg.1.as_ptr(), w.shu.0.as_ptr(), w.shu.1.as_ptr(), w.shd.0.as_ptr(), w.shd.1.as_ptr(),
                        w.gis.as_ptr(), s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(),
                        s.act.as_mut_ptr(), s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), hd, ff, ne, k)
                } else {
                    q::laiath_qwen4moe_moe_iq4xs_decode_rows(a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8,
                        w.shg.0.as_ptr(), w.shg.1.as_ptr(), w.shu.0.as_ptr(), w.shu.1.as_ptr(), w.shd.0.as_ptr(), w.shd.1.as_ptr(),
                        w.gis.as_ptr(), s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(),
                        s.act.as_mut_ptr(), s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), hd, ff, ne, k, mi)
                }
            }
            Band::Q4k => {
                if m == 1 {
                    q::laiath_qwen4moe_moe_q4k_decode(x, w.router_bf16.as_ptr(), h(0), h(1), p(2), p(3), h(4), h(5), p(6), p(7),
                        h(8), h(9), p(10), p(11), p(12),
                        w.shg.0.as_ptr(), w.shg.1.as_ptr(), w.shu.0.as_ptr(), w.shu.1.as_ptr(), w.shd.0.as_ptr(), w.shd.1.as_ptr(),
                        w.gis.as_ptr(), s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(),
                        s.act.as_mut_ptr(), s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), hd, ff, ne, k)
                } else {
                    q::laiath_qwen4moe_moe_q4k_decode_rows(x, w.router_bf16.as_ptr(), h(0), h(1), p(2), p(3), h(4), h(5), p(6), p(7),
                        h(8), h(9), p(10), p(11), p(12),
                        w.shg.0.as_ptr(), w.shg.1.as_ptr(), w.shu.0.as_ptr(), w.shu.1.as_ptr(), w.shd.0.as_ptr(), w.shd.1.as_ptr(),
                        w.gis.as_ptr(), s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(),
                        s.act.as_mut_ptr(), s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), hd, ff, ne, k, mi)
                }
            }
            Band::Q5k => {
                let c = |i: usize| w.resident[i].as_ptr() as *const i8;
                if m == 1 {
                    q::laiath_qwen4moe_moe_q5k_decode(x, w.router_bf16.as_ptr(), h(0), h(1), p(2), p(3), p(4), h(5), h(6), p(7), p(8), p(9),
                        p(10), p(11), c(12), h(13),
                        w.shg.0.as_ptr(), w.shg.1.as_ptr(), w.shu.0.as_ptr(), w.shu.1.as_ptr(), w.shd.0.as_ptr(), w.shd.1.as_ptr(),
                        w.gis.as_ptr(), s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(),
                        s.act.as_mut_ptr(), s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), s.xs.as_mut_ptr(),
                        s.ctr.as_mut_ptr(), hd, ff, ne, k)
                } else {
                    q::laiath_qwen4moe_moe_q5k_decode_rows(x, w.router_bf16.as_ptr(), h(0), h(1), p(2), p(3), p(4), h(5), h(6), p(7), p(8), p(9),
                        p(10), p(11), c(12), h(13),
                        w.shg.0.as_ptr(), w.shg.1.as_ptr(), w.shu.0.as_ptr(), w.shu.1.as_ptr(), w.shd.0.as_ptr(), w.shd.1.as_ptr(),
                        w.gis.as_ptr(), s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(),
                        s.act.as_mut_ptr(), s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), s.xs.as_mut_ptr(),
                        s.ctr.as_mut_ptr(), hd, ff, ne, k, mi)
                }
            }
        }
    }
}

fn route(w: &Layer, s: &Scratch, x: *const f32, m: i32) -> i32 {
    let (hd, ff, ne, k) = SH;
    unsafe {
        match w.band {
            Band::Iq4 => q::laiath_qwen4moe_moe_iq4xs_route(x, w.router_f32.as_ptr(), w.shg.0.as_ptr(), w.shg.1.as_ptr(),
                w.shu.0.as_ptr(), w.shu.1.as_ptr(), w.gis.as_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(),
                s.wgt.as_mut_ptr(), s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), hd, ff, ne, k, m),
            Band::Q4k => q::laiath_qwen4moe_moe_q4k_route(x, w.router_bf16.as_ptr(), w.shg.0.as_ptr(), w.shg.1.as_ptr(),
                w.shu.0.as_ptr(), w.shu.1.as_ptr(), w.gis.as_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(),
                s.wgt.as_mut_ptr(), s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), hd, ff, ne, k, m),
            Band::Q5k => q::laiath_qwen4moe_moe_q5k_route(x, w.router_bf16.as_ptr(), w.shg.0.as_ptr(), w.shg.1.as_ptr(),
                w.shu.0.as_ptr(), w.shu.1.as_ptr(), w.shd.0.as_ptr(), w.shd.1.as_ptr(), w.gis.as_ptr(),
                s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(),
                s.xr.as_mut_ptr(), s.xs.as_mut_ptr(), s.ctr.as_mut_ptr(), hd, ff, ne, k, m),
        }
    }
}

fn experts(w: &Layer, s: &Scratch, x: *const f32, rec: *const *const u8, m: i32) -> i32 {
    let (hd, ff, ne, k) = SH;
    unsafe {
        match w.band {
            Band::Iq4 => q::laiath_qwen4moe_moe_iq4xs_experts(x, rec, w.shd.0.as_ptr(), w.shd.1.as_ptr(), s.out.as_mut_ptr(),
                s.idx.as_ptr(), s.wgt.as_ptr(), s.act.as_mut_ptr(), s.sha.as_ptr(), s.ssc.as_ptr(), hd, ff, ne, k, m),
            Band::Q4k => q::laiath_qwen4moe_moe_q4k_experts(rec, w.shd.0.as_ptr(), w.shd.1.as_ptr(), s.out.as_mut_ptr(),
                s.idx.as_ptr(), s.wgt.as_ptr(), s.act.as_mut_ptr(), s.sha.as_ptr(), s.ssc.as_ptr(), s.xr.as_ptr(),
                hd, ff, ne, k, m),
            Band::Q5k => q::laiath_qwen4moe_moe_q5k_experts(rec, w.shd.0.as_ptr(), w.shd.1.as_ptr(), s.out.as_mut_ptr(),
                s.idx.as_ptr(), s.wgt.as_ptr(), s.act.as_mut_ptr(), s.sha.as_ptr(), s.ssc.as_ptr(), s.xr.as_ptr(),
                s.xs.as_ptr(), hd, ff, ne, k, m),
        }
    }
}

/// Device record slots for one offload call: `per_pair` false = one allocation per distinct expert (the pool),
/// true = one copy per (row, slot) (distinct addresses for a repeated expert). Keeps the slots alive.
struct Table {
    _slots: Vec<DeviceBuffer<u8>>,
    table: DeviceBuffer<u64>,
}

fn build_table(gpu: &GpuDevice, w: &Layer, idx: &[i32], per_pair: bool) -> Table {
    let mut slots: Vec<DeviceBuffer<u8>> = Vec::new();
    let mut by_e: BTreeMap<i32, usize> = BTreeMap::new();
    let mut ptrs = Vec::with_capacity(idx.len());
    for &e in idx {
        assert!((0..NEXP as i32).contains(&e), "route idx {e} out of range");
        let si = if per_pair { None } else { by_e.get(&e).copied() };
        let si = si.unwrap_or_else(|| {
            slots.push(upload(gpu, &w.recs[e as usize]));
            by_e.insert(e, slots.len() - 1);
            slots.len() - 1
        });
        let p = slots[si].as_ptr() as u64;
        assert_eq!(p as usize % q::MOE_OFFLOAD_REC_ALIGN, 0, "slot allocation not {}-aligned", q::MOE_OFFLOAD_REC_ALIGN);
        ptrs.push(p);
    }
    Table { table: upload(gpu, &ptrs), _slots: slots }
}

/// route -> idx readback -> table -> experts, as the WP3 arm runs it.
fn offload(gpu: &GpuDevice, w: &Layer, s: &Scratch, x: *const f32, m: usize, per_pair: bool) -> Table {
    assert_eq!(route(w, s, x, m as i32), 0, "{:?} route rc m={m}", w.band);
    gpu.sync();
    let idx = d2h(&s.idx, s.rows * K)[..m * K].to_vec();
    let t = build_table(gpu, w, &idx, per_pair);
    assert_eq!(experts(w, s, x, t.table.as_ptr() as *const *const u8, m as i32), 0, "{:?} experts rc m={m}", w.band);
    gpu.sync();
    t
}

fn inputs(set: usize, m: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let base: Vec<f32> = (0..HIDDEN).map(|_| rng.normal()).collect();
    let mut v = Vec::with_capacity(m * HIDDEN);
    for r in 0..m {
        for &b in &base {
            v.push(match set {
                0 => if r == 0 { b } else { rng.normal() },
                1 => b + 0.3 * rng.normal(),
                _ => b,
            });
        }
    }
    v
}

fn compare(what: &str, want: &[(&'static str, Vec<u32>)], got: &[(&'static str, Vec<u32>)]) {
    let mut diffs = Vec::new();
    for ((name, a), (_, b)) in want.iter().zip(got) {
        if let Some(i) = a.iter().zip(b).position(|(p, q)| p != q) {
            let n = a.iter().zip(b).filter(|(p, q)| p != q).count();
            diffs.push(format!("{name}: {n} of {} differ, first at {i} (want {:#x} got {:#x})", a.len(), a[i], b[i]));
        }
    }
    assert!(diffs.is_empty(), "{what}: {}", diffs.join(" | "));
}

fn run_band(band: Band, seed: u64) {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(q::MOE_IQ4XS_DECODE_SHAPE, (HIDDEN, FFN, NEXP, K));
    let gpu = GpuDevice::init().expect("GPU init");
    let w = make_layer(&gpu, band, seed);
    let mx = q::MOE_OFFLOAD_M_MAX;
    let s1 = Scratch::new(&gpu, 1);
    let sres = Scratch::new(&gpu, mx);
    let soff = Scratch::new(&gpu, mx);
    let soff2 = Scratch::new(&gpu, mx);
    let mut cases = 0;
    for &m in &[1usize, 2, 3, 5] {
        for set in 0..3 {
            let xh = inputs(set, m, seed * 1000 + (m * 10 + set) as u64);
            let x = upload(&gpu, &xh);
            assert_eq!(resident(&w, &sres, x.as_ptr(), m), 0, "{band:?} resident rc m={m}");
            gpu.sync();
            let _t1 = offload(&gpu, &w, &soff, x.as_ptr(), m, false);
            soff2.poison();
            let _t2 = offload(&gpu, &w, &soff2, x.as_ptr(), m, true);
            let mut union = std::collections::BTreeSet::new();
            for r in 0..m {
                let got = soff.row(band, r);
                compare(&format!("{band:?} m={m} set={set} row={r} offload vs resident"), &sres.row(band, r), &got);
                compare(&format!("{band:?} m={m} set={set} row={r} R2R (poisoned, per-pair copies)"), &got, &soff2.row(band, r));
                if m > 1 {
                    s1.poison();
                    assert_eq!(resident(&w, &s1, unsafe { x.as_ptr().add(r * HIDDEN) }, 1), 0);
                    gpu.sync();
                    compare(&format!("{band:?} m={m} set={set} row={r} offload vs resident m=1"), &s1.row(band, 0), &got);
                }
                for &e in &got[2].1 { union.insert(e); }
            }
            println!("OFFLOAD-EQ band={band:?} m={m} set={set} union={} of {} bit-equal (resident, m=1 rows, R2R)", union.len(), m * K);
            cases += 1;
        }
    }
    // Duplicate experts: m = 3, row 1 all NaN -> the expert-0 fallback in all 8 slots of that row.
    {
        let mut xh = inputs(1, 3, seed + 4242);
        for v in &mut xh[HIDDEN..2 * HIDDEN] { *v = f32::NAN; }
        let x = upload(&gpu, &xh);
        sres.poison();
        soff.poison();
        assert_eq!(resident(&w, &sres, x.as_ptr(), 3), 0);
        gpu.sync();
        let _t = offload(&gpu, &w, &soff, x.as_ptr(), 3, false);
        let idx = d2h(&soff.idx, mx * K);
        assert!(idx[K..2 * K].iter().all(|&e| e == 0), "{band:?} nan row: expected expert 0 in all slots, got {:?}", &idx[K..2 * K]);
        for r in 0..3 {
            compare(&format!("{band:?} nan-row case row {r}"), &sres.row(band, r), &soff.row(band, r));
        }
        println!("OFFLOAD-EQ band={band:?} m=3 nan-row duplicate-expert slots bit-equal");
        cases += 1;
    }
    // -4 contract.
    {
        let x = upload(&gpu, &inputs(0, mx + 1, 1));
        let big = Scratch::new(&gpu, mx + 1);
        assert_eq!(route(&w, &big, x.as_ptr(), 0), -4, "{band:?} route m=0");
        assert_eq!(route(&w, &big, x.as_ptr(), mx as i32 + 1), -4, "{band:?} route m=6");
        let t = offload(&gpu, &w, &soff, x.as_ptr(), 1, false);
        assert_eq!(experts(&w, &big, x.as_ptr(), std::ptr::null(), 1), -4, "{band:?} experts null rec");
        assert_eq!(experts(&w, &big, x.as_ptr(), t.table.as_ptr() as *const *const u8, 0), -4, "{band:?} experts m=0");
        assert_eq!(experts(&w, &big, x.as_ptr(), t.table.as_ptr() as *const *const u8, mx as i32 + 1), -4, "{band:?} experts m=6");
    }
    // Timing (records already in device memory; the engine adds the idx readback and the pool fetch).
    {
        const N: usize = 100;
        let x = upload(&gpu, &inputs(1, 1, 99));
        let t = offload(&gpu, &w, &soff, x.as_ptr(), 1, false);
        let tp = t.table.as_ptr() as *const *const u8;
        for _ in 0..10 { assert_eq!(resident(&w, &s1, x.as_ptr(), 1), 0); }
        gpu.sync();
        let t0 = std::time::Instant::now();
        for _ in 0..N { assert_eq!(resident(&w, &s1, x.as_ptr(), 1), 0); }
        gpu.sync();
        let res_us = t0.elapsed().as_secs_f64() * 1e6 / N as f64;
        let t0 = std::time::Instant::now();
        for _ in 0..N {
            assert_eq!(route(&w, &soff, x.as_ptr(), 1), 0);
            assert_eq!(experts(&w, &soff, x.as_ptr(), tp, 1), 0);
        }
        gpu.sync();
        let off_us = t0.elapsed().as_secs_f64() * 1e6 / N as f64;
        println!("OFFLOAD-TIMING band={band:?} m=1 resident_us={res_us:.1} route+experts_us={off_us:.1} ratio={:.3}", off_us / res_us);
    }
    println!("OFFLOAD-EQ band={band:?} cases={cases} all bit-equal");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_offload_iq4xs_bit_equal() { run_band(Band::Iq4, 11); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_offload_q4k_bit_equal() { run_band(Band::Q4k, 22); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_offload_q5k_bit_equal() { run_band(Band::Q5k, 33); }
