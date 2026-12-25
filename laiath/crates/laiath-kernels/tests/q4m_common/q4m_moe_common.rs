// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD-MOE (task 12-09-qwen4-35b-a3b-concurrent-decode-s1-quality, wp/KD-MOE.md): synthetic seeded weights of the
//! served shape for the four qwen4moe MoE row symbols, a superset scratch and one call helper, shared by
//! gpu_q4m_rows_test.rs (U1 / U3 / U4) and gpu_r2r_determinism_test.rs (U2).
//!   Kq  = laiath_qwen4moe_moe_q4k_decode_rows  (Q4_K gate/up, Q5_K down, Q8_0 shared expert)  vs ..._q4k_decode
//!   Q5k = laiath_qwen4moe_moe_q5k_decode_rows  (Q5_K gate/up, Q6_K down, Q8_0 shared expert)  vs ..._q5k_decode
//!   Iq4 = laiath_qwen4moe_moe_iq4xs_decode_rows (IQ4_XS gate/up, Q5_K down, Q8_0 shared)       vs ..._iq4xs_decode
//!   Mtp = laiath_qwen4moe_mtp_moe_q5k (block-40 all-Q5_K) at m rows vs the same symbol at m = 1
//! The router rows are bf16-exact N(0, 0.05); an input row built as 2 * sum of the router rows of an expert set S
//! (+ 0.05 N(0, 1)) has S as its top-8 by a wide margin, so the overlap of the rows' expert sets is chosen by the
//! case (full / partial / none / per-row-group disjoint) and checked from the idx output.
#![allow(dead_code)]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::*;
use laiath_kernels::qwen4moe_mtp_moe::{laiath_qwen4moe_mtp_moe_q5k, MtpMoeScratch, Q5View};

pub const H: usize = 2048;
pub const F: usize = 512;
pub const E: usize = 256;
pub const K: usize = 8;
/// Scratch rows of the rows calls: above the cap (20) + 1, so rows >= m can be checked untouched.
pub const ROWS: usize = 24;
pub const SENT: u32 = 0x7fa5_a5a5;
pub const CTR_GUARD: u32 = 0xdead_beef;
/// Row counts of U1 (wp/KD-MOE.md).
pub const U1_MS: [usize; 5] = [2, 5, 6, 12, 20];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fam {
    Kq,
    Q5k,
    Iq4,
    Mtp,
}

impl Fam {
    pub const ALL: [Fam; 4] = [Fam::Kq, Fam::Q5k, Fam::Iq4, Fam::Mtp];
    pub fn name(self) -> &'static str {
        match self {
            Fam::Kq => "kq",
            Fam::Q5k => "q5k",
            Fam::Iq4 => "iq4",
            Fam::Mtp => "mtp",
        }
    }
    /// Device kernel-name fragment of the family's rows launches (unitrace rows).
    pub fn kernel_ns(self) -> &'static str {
        match self {
            Fam::Kq => "q4m_moe_kq_rows",
            Fam::Q5k => "q4m_moe_q5k_rows",
            Fam::Iq4 => "q4m_moe_iq4_rows",
            Fam::Mtp => "q4m_mtp_moe",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Case {
    /// Every row has the same expert set (different noise).
    Full,
    /// 4 shared experts + 4 per-row experts.
    Part,
    /// Pairwise disjoint sets.
    None,
    /// N(0, 1) rows (natural overlap).
    Rand,
    /// Row r in group g = r / 5 draws from experts [64 g, 64 g + 64) (partial overlap inside a group, groups
    /// disjoint): the RT-173 stress set.
    Groups,
}

impl Case {
    pub const U1: [Case; 4] = [Case::Full, Case::Part, Case::None, Case::Rand];
}

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn unit(&mut self) -> f32 { (self.next() >> 40) as f32 / (1u64 << 24) as f32 }
    pub fn normal(&mut self) -> f32 {
        let u1 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(n + 8);
        while v.len() < n {
            v.extend_from_slice(&self.next().to_le_bytes());
        }
        v.truncate(n);
        v
    }
    /// `n` fp16 values 10^(lo + span * u), little-endian bytes.
    pub fn f16s(&mut self, n: usize, lo: f32, span: f32) -> Vec<u8> {
        (0..n).flat_map(|_| half::f16::from_f32(10f32.powf(lo + span * self.unit())).to_bits().to_le_bytes()).collect()
    }
}

pub fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}

pub fn dn<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).unwrap();
    h
}

pub fn fnv(words: &[u32]) -> u64 {
    words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &w| (h ^ w as u64).wrapping_mul(0x100_0000_01b3))
}

fn ups(gpu: &GpuDevice, v: Vec<Vec<u8>>) -> Vec<DeviceBuffer<u8>> { v.iter().map(|p| up(gpu, p)).collect() }

/// Q4_K SOA planes (d, dmin, scales, qs) of `nb` blocks.
fn q4k(r: &mut Rng, nb: usize) -> Vec<Vec<u8>> {
    vec![r.f16s(nb, -3.0, 1.0), r.f16s(nb, -3.5, 1.0), r.bytes(nb * 12), r.bytes(nb * 128)]
}
/// Q5_K SOA planes (d, dmin, scales, qh, qs; legacy qh) of `nb` blocks.
fn q5k(r: &mut Rng, nb: usize) -> Vec<Vec<u8>> {
    vec![r.f16s(nb, -3.0, 1.0), r.f16s(nb, -3.5, 1.0), r.bytes(nb * 12), r.bytes(nb * 32), r.bytes(nb * 128)]
}
/// Q6_K SOA planes (ql, qh, int8 scales, d) of `nb` blocks.
fn q6k(r: &mut Rng, nb: usize) -> Vec<Vec<u8>> {
    vec![r.bytes(nb * 128), r.bytes(nb * 64), r.bytes(nb * 16), r.f16s(nb, -4.0, 1.0)]
}
/// Q8_0 SOA planes (fp16 scales, int8 values) of `nb` 32-blocks.
fn q8(r: &mut Rng, nb: usize) -> Vec<Vec<u8>> { vec![r.f16s(nb, -3.0, 1.0), r.bytes(nb * 32)] }
/// IQ4_XS raw GGUF rows of `nb` blocks (136 B: fp16 d, scales_h, scales_l, qs).
fn iq4(r: &mut Rng, nb: usize) -> Vec<u8> {
    let mut b = r.bytes(nb * 136);
    let d = r.f16s(nb, -4.5, 1.0);
    for i in 0..nb {
        b[i * 136..i * 136 + 2].copy_from_slice(&d[2 * i..2 * i + 2]);
    }
    b
}

/// One synthetic MoE layer of family `fam` on the device.
pub struct MoeW {
    pub fam: Fam,
    /// Host router rows [E, H], bf16-exact.
    pub router: Vec<f32>,
    pub router_bf16: DeviceBuffer<u16>,
    pub router_f32: DeviceBuffer<f32>,
    pub gate: Vec<DeviceBuffer<u8>>,
    pub up: Vec<DeviceBuffer<u8>>,
    pub down: Vec<DeviceBuffer<u8>>,
    pub shg: Vec<DeviceBuffer<u8>>,
    pub shu: Vec<DeviceBuffer<u8>>,
    pub shd: Vec<DeviceBuffer<u8>>,
    pub gis: DeviceBuffer<f32>,
}

impl MoeW {
    pub fn new(gpu: &GpuDevice, fam: Fam, seed: u64) -> Self {
        let mut r = Rng::new(seed ^ (fam as u64 + 1) * 0x1000_0001);
        let rb: Vec<u16> = (0..E * H).map(|_| ((r.normal() * 0.05).to_bits() >> 16) as u16).collect();
        let router: Vec<f32> = rb.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        let gis: Vec<f32> = (0..H).map(|_| r.normal() * 0.05).collect();
        let nb_gu = E * F * H / 256;
        let nb_dn = E * H * F / 256;
        let (gate, upw, down, shg, shu, shd) = match fam {
            Fam::Kq => (q4k(&mut r, nb_gu), q4k(&mut r, nb_gu), q5k(&mut r, nb_dn),
                        q8(&mut r, F * H / 32), q8(&mut r, F * H / 32), q8(&mut r, H * F / 32)),
            Fam::Q5k => (q5k(&mut r, nb_gu), q5k(&mut r, nb_gu), q6k(&mut r, nb_dn),
                         q8(&mut r, F * H / 32), q8(&mut r, F * H / 32), q8(&mut r, H * F / 32)),
            Fam::Iq4 => (vec![iq4(&mut r, nb_gu)], vec![iq4(&mut r, nb_gu)], q5k(&mut r, nb_dn),
                         q8(&mut r, F * H / 32), q8(&mut r, F * H / 32), q8(&mut r, H * F / 32)),
            Fam::Mtp => (q5k(&mut r, nb_gu), q5k(&mut r, nb_gu), q5k(&mut r, nb_dn),
                         q5k(&mut r, F * H / 256), q5k(&mut r, F * H / 256), q5k(&mut r, H * F / 256)),
        };
        MoeW {
            fam, router_bf16: up(gpu, &rb), router_f32: up(gpu, &router), router,
            gate: ups(gpu, gate), up: ups(gpu, upw), down: ups(gpu, down),
            shg: ups(gpu, shg), shu: ups(gpu, shu), shd: ups(gpu, shd), gis: up(gpu, &gis),
        }
    }
}

/// Expert sets of the rows of `case` (None for Rand).
pub fn sets(case: Case, m: usize) -> Option<Vec<Vec<usize>>> {
    let s = |r: usize| -> Vec<usize> {
        match case {
            Case::Full => (0..K).map(|j| 3 + 29 * j).collect(),
            Case::Part => (0..4).map(|j| 7 + 31 * j).chain((0..4).map(|j| 130 + 4 * r + j)).collect(),
            Case::None => (0..K).map(|j| K * r + j).collect(),
            Case::Groups => {
                let g = r / 5;
                (0..K).map(|j| 64 * g + (3 * (r % 5) + 5 * j) % 64).collect()
            }
            Case::Rand => unreachable!(),
        }
    };
    if case == Case::Rand { None } else { Some((0..m).map(s).collect()) }
}

/// Host input rows [m, H] of `case`.
pub fn inputs(w: &MoeW, case: Case, m: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed);
    let mut x = vec![0f32; m * H];
    match sets(case, m) {
        None => x.iter_mut().for_each(|v| *v = r.normal()),
        Some(ss) => {
            for (row, set) in ss.iter().enumerate() {
                let xr = &mut x[row * H..(row + 1) * H];
                for &e in set {
                    for (c, v) in xr.iter_mut().enumerate() {
                        *v += 2.0 * w.router[e * H + c];
                    }
                }
                xr.iter_mut().for_each(|v| *v += 0.05 * r.normal());
            }
        }
    }
    x
}

/// Superset scratch of `rows` rows for every family (+ a guard word after the ticket array).
pub struct Scr {
    pub rows: usize,
    pub out: DeviceBuffer<f32>,
    pub logits: DeviceBuffer<f32>,
    pub idx: DeviceBuffer<i32>,
    pub wgt: DeviceBuffer<f32>,
    pub act: DeviceBuffer<f32>,
    pub sha: DeviceBuffer<f32>,
    pub ssc: DeviceBuffer<f32>,
    pub xr: DeviceBuffer<f32>,
    pub xs: DeviceBuffer<f32>,
    pub shg: DeviceBuffer<f32>,
    pub shu: DeviceBuffer<f32>,
    /// `Q4M_MOE_CTR_WORDS` tickets (zero) + one guard word (`CTR_GUARD`).
    pub ctr: DeviceBuffer<u32>,
}

impl Scr {
    pub fn new(gpu: &GpuDevice, rows: usize) -> Self {
        let a = |n: usize| gpu.alloc::<f32>(n).unwrap();
        let mut c = vec![0u32; Q4M_MOE_CTR_WORDS + 1];
        c[Q4M_MOE_CTR_WORDS] = CTR_GUARD;
        Scr {
            rows, out: a(rows * H), logits: a(rows * E), idx: gpu.alloc::<i32>(rows * K).unwrap(), wgt: a(rows * K),
            act: a(rows * K * F), sha: a(rows * F), ssc: a(rows), xr: a(rows * H), xs: a(rows * (H / 32)),
            shg: a(rows * F), shu: a(rows * F), ctr: up(gpu, &c),
        }
    }
    /// Every float buffer to SENT bits, idx to -1 (the tickets keep their value).
    pub fn poison(&self) {
        let n = self.rows;
        let f = |b: &DeviceBuffer<f32>, w: usize| b.copy_from_host(&vec![f32::from_bits(SENT); n * w]).unwrap();
        f(&self.out, H); f(&self.logits, E); f(&self.wgt, K); f(&self.act, K * F); f(&self.sha, F); f(&self.ssc, 1);
        f(&self.xr, H); f(&self.xs, H / 32); f(&self.shg, F); f(&self.shu, F);
        self.idx.copy_from_host(&vec![-1i32; n * K]).unwrap();
    }
    pub fn ctr(&self) -> Vec<u32> { dn(&self.ctr, Q4M_MOE_CTR_WORDS + 1) }
    /// Host copies (all rows) of the fields `fam` writes: (name, row width, bits).
    pub fn fields(&self, fam: Fam) -> Vec<(&'static str, usize, Vec<u32>)> {
        let n = self.rows;
        let fb = |b: &DeviceBuffer<f32>, w: usize| dn(b, n * w).iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let mut v = vec![
            ("out", H, fb(&self.out, H)),
            ("logits", E, fb(&self.logits, E)),
            ("idx", K, dn(&self.idx, n * K).iter().map(|&i| i as u32).collect()),
            ("wgt", K, fb(&self.wgt, K)),
            ("act", K * F, fb(&self.act, K * F)),
            ("sha", F, fb(&self.sha, F)),
            ("ssc", 1, fb(&self.ssc, 1)),
        ];
        match fam {
            Fam::Kq => v.push(("xr", H, fb(&self.xr, H))),
            Fam::Q5k => {
                v.push(("xr", H, fb(&self.xr, H)));
                v.push(("xs", H / 32, fb(&self.xs, H / 32)));
            }
            Fam::Iq4 => {}
            Fam::Mtp => {
                v.push(("sh_gate", F, fb(&self.shg, F)));
                v.push(("sh_up", F, fb(&self.shu, F)));
            }
        }
        v
    }
}

/// Bits of every field of rows 0..m, hashed in field order.
pub fn hash_rows(f: &[(&'static str, usize, Vec<u32>)], m: usize) -> u64 {
    let all: Vec<u32> = f.iter().flat_map(|(_, w, b)| b[..m * w].iter().copied()).collect();
    fnv(&all)
}

/// `m == 0`: the m = 1 entry on one row (the AR decode symbol; for Mtp the same symbol at m = 1); else the rows
/// symbol at `m` rows.
pub fn call(w: &MoeW, s: &Scr, x: *const f32, m: usize) -> i32 {
    let (hd, ff, ne, kk) = (H as i32, F as i32, E as i32, K as i32);
    let h = |v: &Vec<DeviceBuffer<u8>>, i: usize| v[i].as_ptr() as *const u16;
    let b = |v: &Vec<DeviceBuffer<u8>>, i: usize| v[i].as_ptr();
    let c = |v: &Vec<DeviceBuffer<u8>>| v[1].as_ptr() as *const i8;
    unsafe {
        match (w.fam, m) {
            (Fam::Kq, 0) => laiath_qwen4moe_moe_q4k_decode(
                x, w.router_bf16.as_ptr(),
                h(&w.gate, 0), h(&w.gate, 1), b(&w.gate, 2), b(&w.gate, 3),
                h(&w.up, 0), h(&w.up, 1), b(&w.up, 2), b(&w.up, 3),
                h(&w.down, 0), h(&w.down, 1), b(&w.down, 2), b(&w.down, 3), b(&w.down, 4),
                h(&w.shg, 0), c(&w.shg), h(&w.shu, 0), c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(),
                s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), s.act.as_mut_ptr(),
                s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), hd, ff, ne, kk),
            (Fam::Kq, _) => laiath_qwen4moe_moe_q4k_decode_rows(
                x, w.router_bf16.as_ptr(),
                h(&w.gate, 0), h(&w.gate, 1), b(&w.gate, 2), b(&w.gate, 3),
                h(&w.up, 0), h(&w.up, 1), b(&w.up, 2), b(&w.up, 3),
                h(&w.down, 0), h(&w.down, 1), b(&w.down, 2), b(&w.down, 3), b(&w.down, 4),
                h(&w.shg, 0), c(&w.shg), h(&w.shu, 0), c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(),
                s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), s.act.as_mut_ptr(),
                s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), hd, ff, ne, kk, m as i32),
            (Fam::Q5k, 0) => laiath_qwen4moe_moe_q5k_decode(
                x, w.router_bf16.as_ptr(),
                h(&w.gate, 0), h(&w.gate, 1), b(&w.gate, 2), b(&w.gate, 3), b(&w.gate, 4),
                h(&w.up, 0), h(&w.up, 1), b(&w.up, 2), b(&w.up, 3), b(&w.up, 4),
                b(&w.down, 0), b(&w.down, 1), w.down[2].as_ptr() as *const i8, h(&w.down, 3),
                h(&w.shg, 0), c(&w.shg), h(&w.shu, 0), c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(),
                s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), s.act.as_mut_ptr(),
                s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), s.xs.as_mut_ptr(), s.ctr.as_mut_ptr(),
                hd, ff, ne, kk),
            (Fam::Q5k, _) => laiath_qwen4moe_moe_q5k_decode_rows(
                x, w.router_bf16.as_ptr(),
                h(&w.gate, 0), h(&w.gate, 1), b(&w.gate, 2), b(&w.gate, 3), b(&w.gate, 4),
                h(&w.up, 0), h(&w.up, 1), b(&w.up, 2), b(&w.up, 3), b(&w.up, 4),
                b(&w.down, 0), b(&w.down, 1), w.down[2].as_ptr() as *const i8, h(&w.down, 3),
                h(&w.shg, 0), c(&w.shg), h(&w.shu, 0), c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(),
                s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), s.act.as_mut_ptr(),
                s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), s.xs.as_mut_ptr(), s.ctr.as_mut_ptr(),
                hd, ff, ne, kk, m as i32),
            (Fam::Iq4, 0) => laiath_qwen4moe_moe_iq4xs_decode(
                x, w.router_f32.as_ptr(), w.gate[0].as_ptr(), w.up[0].as_ptr(),
                h(&w.down, 0), h(&w.down, 1), b(&w.down, 2), b(&w.down, 3), b(&w.down, 4),
                h(&w.shg, 0), c(&w.shg), h(&w.shu, 0), c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(),
                s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), s.act.as_mut_ptr(),
                s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), hd, ff, ne, kk),
            (Fam::Iq4, _) => laiath_qwen4moe_moe_iq4xs_decode_rows(
                x, w.router_f32.as_ptr(), w.gate[0].as_ptr(), w.up[0].as_ptr(),
                h(&w.down, 0), h(&w.down, 1), b(&w.down, 2), b(&w.down, 3), b(&w.down, 4),
                h(&w.shg, 0), c(&w.shg), h(&w.shu, 0), c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(),
                s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), s.act.as_mut_ptr(),
                s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), hd, ff, ne, kk, m as i32),
            (Fam::Mtp, _) => {
                let v = |p: &Vec<DeviceBuffer<u8>>| Q5View {
                    d: p[0].as_ptr(), dmin: p[1].as_ptr(), sc: p[2].as_ptr(), qh: p[3].as_ptr(), qs: p[4].as_ptr(),
                };
                let scr = MtpMoeScratch {
                    logits: s.logits.as_mut_ptr(), idx: s.idx.as_mut_ptr(), wgt: s.wgt.as_mut_ptr(),
                    sh_gate: s.shg.as_mut_ptr(), sh_up: s.shu.as_mut_ptr(), sh_act: s.sha.as_mut_ptr(),
                    sh_scalar: s.ssc.as_mut_ptr(), act: s.act.as_mut_ptr(), ctr: s.ctr.as_mut_ptr(),
                };
                laiath_qwen4moe_mtp_moe_q5k(
                    [v(&w.gate), v(&w.up), v(&w.down)], [v(&w.shg), v(&w.shu), v(&w.shd)], w.router_f32.as_ptr(),
                    w.gis.as_ptr(), x, s.out.as_mut_ptr(), m.max(1) as i32, scr, hd, ff, ne, kk)
            }
        }
    }
}

/// The U1 call sequence of one family (every m of `U1_MS` x every case of `Case::U1`, then the m = 20 Groups case):
/// one hash of rows 0..m of every field per call. U2 runs it twice per process.
pub fn u1_sequence(gpu: &GpuDevice, w: &MoeW, s: &Scr) -> Vec<u64> {
    let mut v = Vec::new();
    let mut run = |m: usize, case: Case, seed: u64| {
        let x = up(gpu, &inputs(w, case, m, seed));
        s.poison();
        assert_eq!(call(w, s, x.as_ptr(), m), 0, "{} m {m} {case:?}: rc", w.fam.name());
        gpu.sync();
        v.push(hash_rows(&s.fields(w.fam), m));
    };
    for &m in &U1_MS {
        for (ci, &case) in Case::U1.iter().enumerate() {
            run(m, case, (m * 10 + ci) as u64 + 0x4D0E);
        }
    }
    run(20, Case::Groups, 0x4D0E_0173);
    v
}
