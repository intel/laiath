// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD-GDNIN (task 12-09-qwen4-35b-a3b-concurrent-decode-s1-quality, wp/KD-GDNIN.md): synthetic seeded data of the
//! served shapes and one call helper per kernel for the four row kernels whose row cap KD-GDNIN raises to 20, shared
//! by gpu_q4m_rows_test.rs (U1 / U3 / U4) and gpu_r2r_determinism_test.rs (U2):
//!   Inproj = laiath_qwen4moe_gdn_inproj_rows   (m 2..=20)  vs laiath_qwen4moe_gdn_inproj_decode on the row
//!   LmHead = laiath_qwen4moe_lm_head_rows_q8_0 (m 1..=20)  vs laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd +
//!            laiath_argmax_f32 on the row (248320 x 2048 Q8_0 SOA; some rows tie at the argmax)
//!   Q5k    = laiath_qwen4moe_q5k_mrow          (m 1..=20)  vs the same symbol at m = 1 on the row; two calls per
//!            run: block-40 Q+gate / K / V (8192, 512, 512 x 2048, one launch) and eh_proj (2048 x 4096)
//!   Hc     = laiath_q4m_hc_mix_rows_q8         (rows 1..=20) vs laiath_qwen4moe_hc_mix_decode_q8 on the row
//!            (combine + inject, q4m_hc_common data; the device path is the caller's selector)
//! Includers also include `#[path = "q4m_hc_common.rs"] mod q4m_hc_common;` at the crate root.
#![allow(dead_code)]

use laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd;
use laiath_kernels::elementwise_q4_0::laiath_argmax_f32;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::*;
use laiath_kernels::qwen4moe_lm_head::laiath_qwen4moe_lm_head_rows_q8_0;
use laiath_kernels::qwen4moe_mtp_rows::{laiath_qwen4moe_q5k_mrow, Q5kMrowMat};

use super::q4m_hc_common as hcc;

/// Rows of every buffer: above the cap (20) + 1, so rows >= m can be checked untouched.
pub const ROWS: usize = 24;
pub const SENT: u32 = 0x7fa5_a5a5;
const K: usize = 2048;
const IP_N: [usize; 4] = [8192, 32, 32, 4096]; // qkv, alpha, beta, gate
const LM_N: usize = 248320;
const LM_BPR: usize = K / 32;
/// LM head rows that copy row LM_DUP_SRC (equal logits: argmax ties to the lowest index).
const LM_DUP_SRC: usize = 7;
const LM_DUPS: [usize; 2] = [1000, 200_000];
const Q5_QKV: [usize; 3] = [8192, 512, 512];
const EH_N: usize = 2048;
const EH_K: usize = 4096;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kern {
    Inproj,
    LmHead,
    Q5k,
    Hc,
}

impl Kern {
    pub const ALL: [Kern; 4] = [Kern::Inproj, Kern::LmHead, Kern::Q5k, Kern::Hc];
    pub fn name(self) -> &'static str {
        match self {
            Kern::Inproj => "inproj",
            Kern::LmHead => "lm_head",
            Kern::Q5k => "q5k",
            Kern::Hc => "hc",
        }
    }
    /// Row cap before KD-GDNIN.
    pub fn cap_old(self) -> usize {
        match self {
            Kern::Inproj | Kern::LmHead => 5,
            Kern::Q5k => 12,
            Kern::Hc => 16,
        }
    }
    /// Row cap of the rows symbol after the merge of feat/qwen4-mtp-batch (its R-row paths take up to
    /// BATCH_ROWS_MAX rows, q5k m-row 4 x BATCH_ROWS_MAX per launch; hc rows q8 keeps the 20-row cap).
    pub fn cap(self) -> usize {
        match self {
            Kern::Inproj => GDN_INPROJ_ROWS_M_MAX,
            Kern::LmHead => laiath_kernels::qwen4moe_lm_head::LM_HEAD_ROWS_M_MAX,
            // one launch takes up to 4 x 80 rows (KB8 batched draft eh_proj)
            Kern::Q5k => laiath_kernels::qwen4moe_mtp_rows::Q5K_MROW_ROWS_MAX,
            Kern::Hc => Q4M_HC_ROWS_CAP,
        }
    }
    /// Smallest row count the rows symbol takes.
    pub fn m_min(self) -> usize { if self == Kern::Inproj { 2 } else { 1 } }
    /// U1 row counts (wp/KD-GDNIN.md U1): {cap_old, cap_old + 1, 12, 20}, plus 2 for in-proj / hc.
    pub fn u1_ms(self) -> Vec<usize> {
        let mut v = vec![self.cap_old(), self.cap_old() + 1, 8, 12, 20];
        if matches!(self, Kern::Inproj | Kern::Hc) { v.push(2); }
        v.sort_unstable();
        v.dedup();
        v
    }
    /// Device kernel-name fragment of the rows launches (unitrace rows) and launches per run.
    pub fn kernel_ns(self) -> (&'static str, usize) {
        match self {
            Kern::Inproj => ("q4m_gvr_inproj", 1),
            Kern::LmHead => ("q4m_lm_head_rows", 3),
            Kern::Q5k => ("q4m_mtp_rows::launch_q5k", 2),
            Kern::Hc => ("q4m_hc_mix_rows", 2),
        }
    }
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
    pub fn sym(&mut self, a: f32) -> f32 { a * (2.0 * self.unit() - 1.0) }
    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(n + 8);
        while v.len() < n {
            v.extend_from_slice(&self.next().to_le_bytes());
        }
        v.truncate(n);
        v
    }
    pub fn i8s(&mut self, n: usize) -> Vec<i8> { self.bytes(n).into_iter().map(|b| b as i8).collect() }
    /// `n` fp16 values 10^(lo + span * u).
    pub fn f16s(&mut self, n: usize, lo: f32, span: f32) -> Vec<u16> {
        (0..n).map(|_| half::f16::from_f32(10f32.powf(lo + span * self.unit())).to_bits()).collect()
    }
}

pub fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    assert_eq!(b.as_ptr() as usize % 64, 0, "device alloc not 64 B aligned");
    b
}

pub fn dn<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).unwrap();
    h
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }
fn sent(n: usize) -> Vec<f32> { vec![f32::from_bits(SENT); n] }

pub fn fnv(words: &[u32]) -> u64 {
    words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &w| (h ^ w as u64).wrapping_mul(0x100_0000_01b3))
}

/// One output field: (name, words per row, words of all ROWS rows).
pub type Field = (&'static str, usize, Vec<u32>);

/// Hash of rows 0..m of every field.
pub fn hash_rows(f: &[Field], m: usize) -> u64 {
    let mut h = 0u64;
    for (_, w, v) in f {
        h = h.rotate_left(11) ^ fnv(&v[..m * w]);
    }
    h
}

pub enum Fix {
    Inproj { sc: Vec<DeviceBuffer<u16>>, va: Vec<DeviceBuffer<i8>>, x: DeviceBuffer<f32>, out: Vec<DeviceBuffer<f32>>, out1: Vec<DeviceBuffer<f32>> },
    LmHead { sc: DeviceBuffer<u16>, va: DeviceBuffer<i8>, signs: Vec<i8>, x: DeviceBuffer<f32>, lg: DeviceBuffer<f32>, am: DeviceBuffer<i32>, lg1: DeviceBuffer<f32>, am1: DeviceBuffer<i32> },
    Q5k { w: Vec<[DeviceBuffer<u8>; 5]>, xq: DeviceBuffer<f32>, xe: DeviceBuffer<f32>, out: Vec<DeviceBuffer<f32>>, out1: Vec<DeviceBuffer<f32>> },
    Hc { w: hcc::HcW, m1: hcc::M1Bufs, b: hcc::RowsBufs, x: hcc::HcIn },
}

fn q5k_planes(gpu: &GpuDevice, r: &mut Rng, nrows: usize, ncols: usize) -> [DeviceBuffer<u8>; 5] {
    let nb = nrows * ncols / 256;
    let d: Vec<u8> = r.f16s(nb, -3.5, 1.5).iter().flat_map(|h| h.to_le_bytes()).collect();
    let dmin: Vec<u8> = r.f16s(nb, -4.0, 1.5).iter().flat_map(|h| h.to_le_bytes()).collect();
    [up(gpu, &d), up(gpu, &dmin), up(gpu, &r.bytes(nb * 12)), up(gpu, &r.bytes(nb * 32)), up(gpu, &r.bytes(nb * 128))]
}

fn q5k_mat(p: &[DeviceBuffer<u8>; 5], out: *mut f32, nrows: usize) -> Q5kMrowMat {
    Q5kMrowMat { d: p[0].as_ptr(), dmin: p[1].as_ptr(), sc: p[2].as_ptr(), qh: p[3].as_ptr(), qs: p[4].as_ptr(), out, nrows: nrows as i32 }
}

impl Fix {
    /// Weights (seeded by `seed`) and buffers of ROWS rows; inputs from `set_inputs`.
    pub fn new(gpu: &GpuDevice, k: Kern, seed: u64) -> Fix {
        let mut r = Rng::new(0x4B44_474E ^ seed);
        let f = match k {
            Kern::Inproj => Fix::Inproj {
                sc: IP_N.iter().map(|&n| up(gpu, &r.f16s(n * (K / 32), -3.0, 1.0))).collect(),
                va: IP_N.iter().map(|&n| up(gpu, &r.i8s(n * K))).collect(),
                x: up(gpu, &sent(ROWS * K)),
                out: IP_N.iter().map(|&n| up(gpu, &sent(ROWS * n))).collect(),
                out1: IP_N.iter().map(|&n| up(gpu, &sent(n))).collect(),
            },
            Kern::LmHead => {
                let mut sc = r.f16s(LM_N * LM_BPR, -2.7, 0.7);
                let mut va = r.i8s(LM_N * K);
                for b in 0..LM_BPR {
                    sc[LM_DUP_SRC * LM_BPR + b] = half::f16::from_f32(0.05).to_bits();
                }
                for &d in &LM_DUPS {
                    let s: Vec<u16> = sc[LM_DUP_SRC * LM_BPR..(LM_DUP_SRC + 1) * LM_BPR].to_vec();
                    sc[d * LM_BPR..(d + 1) * LM_BPR].copy_from_slice(&s);
                    let s: Vec<i8> = va[LM_DUP_SRC * K..(LM_DUP_SRC + 1) * K].to_vec();
                    va[d * K..(d + 1) * K].copy_from_slice(&s);
                }
                let signs = va[LM_DUP_SRC * K..(LM_DUP_SRC + 1) * K].to_vec();
                Fix::LmHead {
                    sc: up(gpu, &sc), va: up(gpu, &va), signs, x: up(gpu, &sent(ROWS * K)),
                    lg: up(gpu, &sent(ROWS * LM_N)), am: up(gpu, &vec![-7i32; ROWS]),
                    lg1: up(gpu, &sent(LM_N)), am1: up(gpu, &vec![-7i32; 1]),
                }
            }
            Kern::Q5k => {
                let mut w: Vec<[DeviceBuffer<u8>; 5]> = Q5_QKV.iter().map(|&n| q5k_planes(gpu, &mut r, n, K)).collect();
                w.push(q5k_planes(gpu, &mut r, EH_N, EH_K));
                let ns = [Q5_QKV[0], Q5_QKV[1], Q5_QKV[2], EH_N];
                Fix::Q5k {
                    w, xq: up(gpu, &sent(ROWS * K)), xe: up(gpu, &sent(ROWS * EH_K)),
                    out: ns.iter().map(|&n| up(gpu, &sent(ROWS * n))).collect(),
                    out1: ns.iter().map(|&n| up(gpu, &sent(n))).collect(),
                }
            }
            Kern::Hc => {
                let x = hcc::hc_rows_in(0x4744_4E00 ^ seed, ROWS);
                Fix::Hc { w: hcc::hc_weights(gpu), m1: hcc::m1_bufs(gpu), b: hcc::rows_bufs(gpu, &x), x }
            }
        };
        gpu.sync();
        f
    }

    pub fn kern(&self) -> Kern {
        match self {
            Fix::Inproj { .. } => Kern::Inproj,
            Fix::LmHead { .. } => Kern::LmHead,
            Fix::Q5k { .. } => Kern::Q5k,
            Fix::Hc { .. } => Kern::Hc,
        }
    }

    /// Seeded inputs for all ROWS rows (distinct per row).
    pub fn set_inputs(&mut self, seed: u64) {
        let mut r = Rng::new(0x1A9 ^ seed.wrapping_mul(0x1000_0001));
        match self {
            Fix::Inproj { x, .. } => x.copy_from_host(&(0..ROWS * K).map(|i| r.sym(1.0 + (i / K) as f32 * 0.25)).collect::<Vec<_>>()).unwrap(),
            Fix::LmHead { x, signs, .. } => {
                // rows 0, 4, 8, ... follow the strong row's signs: their argmax is a 3-way tie (LM_DUP_SRC and LM_DUPS)
                let v: Vec<f32> = (0..ROWS * K)
                    .map(|i| {
                        let u = r.unit() - 0.5;
                        if (i / K) % 4 == 0 { u * 0.1 + 0.5 * (signs[i % K] as f32).signum() } else { u * 2.0 }
                    })
                    .collect();
                x.copy_from_host(&v).unwrap();
            }
            Fix::Q5k { xq, xe, .. } => {
                let mut g = |n: usize| -> Vec<f32> {
                    (0..ROWS * n).map(|i| if i % 211 == 7 { 0.0 } else { (r.unit() - 0.5) * (1.0 + (i / n) as f32) }).collect()
                };
                xq.copy_from_host(&g(K)).unwrap();
                xe.copy_from_host(&g(EH_K)).unwrap();
            }
            Fix::Hc { x, .. } => *x = hcc::hc_rows_in(0x4744_4E00 ^ seed, ROWS),
        }
    }

    /// Every output to the sentinel (hc: res back to the input rows).
    pub fn poison(&self) {
        match self {
            Fix::Inproj { out, out1, .. } => {
                for (b, &n) in out.iter().zip(&IP_N) { b.copy_from_host(&sent(ROWS * n)).unwrap(); }
                for (b, &n) in out1.iter().zip(&IP_N) { b.copy_from_host(&sent(n)).unwrap(); }
            }
            Fix::LmHead { lg, am, lg1, am1, .. } => {
                lg.copy_from_host(&sent(ROWS * LM_N)).unwrap();
                am.copy_from_host(&vec![-7i32; ROWS]).unwrap();
                lg1.copy_from_host(&sent(LM_N)).unwrap();
                am1.copy_from_host(&[-7i32]).unwrap();
            }
            Fix::Q5k { out, out1, .. } => {
                for b in out.iter().chain(out1.iter()) {
                    let n = b.len();
                    b.copy_from_host(&sent(n)).unwrap();
                }
            }
            Fix::Hc { b, x, .. } => hcc::rows_reset(b, x),
        }
    }

    /// The rows call at `m` (lm head: `logits` false passes a null logits pointer). Returns the rc of the last call.
    pub fn run(&self, m: usize, logits: bool) -> i32 {
        let mi = m as i32;
        unsafe {
            match self {
                Fix::Inproj { sc, va, x, out, .. } => laiath_qwen4moe_gdn_inproj_rows(
                    x.as_ptr(), sc[0].as_ptr(), va[0].as_ptr(), sc[1].as_ptr(), va[1].as_ptr(), sc[2].as_ptr(),
                    va[2].as_ptr(), sc[3].as_ptr(), va[3].as_ptr(), out[0].as_mut_ptr(), out[1].as_mut_ptr(),
                    out[2].as_mut_ptr(), out[3].as_mut_ptr(), mi, IP_N[0] as i32, IP_N[1] as i32, IP_N[3] as i32, K as i32),
                Fix::LmHead { sc, va, x, lg, am, .. } => laiath_qwen4moe_lm_head_rows_q8_0(
                    sc.as_ptr(), va.as_ptr(), x.as_ptr(), if logits { lg.as_mut_ptr() } else { std::ptr::null_mut() },
                    am.as_mut_ptr(), LM_N as i32, K as i32, mi),
                Fix::Q5k { w, xq, xe, out, .. } => {
                    let rc = laiath_qwen4moe_q5k_mrow(
                        [q5k_mat(&w[0], out[0].as_mut_ptr(), Q5_QKV[0]), q5k_mat(&w[1], out[1].as_mut_ptr(), Q5_QKV[1]),
                         q5k_mat(&w[2], out[2].as_mut_ptr(), Q5_QKV[2])], xq.as_ptr(), K as i32, mi);
                    if rc != 0 { return rc; }
                    laiath_qwen4moe_q5k_mrow([q5k_mat(&w[3], out[3].as_mut_ptr(), EH_N), Q5kMrowMat::NONE, Q5kMrowMat::NONE],
                                             xe.as_ptr(), EH_K as i32, mi)
                }
                Fix::Hc { w, b, .. } => hcc::rows_call(w, b, hcc::MODE_COMBINE, true, 0, mi, None),
            }
        }
    }

    /// Every output of the rows call over all ROWS rows.
    pub fn fields(&self) -> Vec<Field> {
        match self {
            Fix::Inproj { out, .. } => ["qkv", "alpha", "beta", "gate"].iter().zip(out).zip(&IP_N)
                .map(|((nm, b), &n)| (*nm, n, bits(&dn(b, ROWS * n)))).collect(),
            Fix::LmHead { lg, am, .. } => vec![
                ("logits", LM_N, bits(&dn(lg, ROWS * LM_N))),
                ("argmax", 1, dn(am, ROWS).iter().map(|&v| v as u32).collect()),
            ],
            Fix::Q5k { out, .. } => ["q", "k", "v", "eh"].iter().zip(out).zip([Q5_QKV[0], Q5_QKV[1], Q5_QKV[2], EH_N])
                .map(|((nm, b), n)| (*nm, n, bits(&dn(b, ROWS * n)))).collect(),
            Fix::Hc { b, .. } => {
                let a = hcc::rows_all(b);
                vec![("res", hcc::WIDE, bits(&a.0)), ("mixed", hcc::HIDDEN, bits(&a.1)), ("inj_out", hcc::HC, bits(&a.2))]
            }
        }
    }

    /// The m = 1 reference outputs of input row `r`, in the order and widths of `fields`.
    pub fn ref_row(&self, gpu: &GpuDevice, r: usize) -> Vec<Field> {
        let f = unsafe {
            match self {
                Fix::Inproj { sc, va, x, out1, .. } => {
                    let rc = laiath_qwen4moe_gdn_inproj_decode(
                        x.as_ptr().add(r * K), sc[0].as_ptr(), va[0].as_ptr(), sc[1].as_ptr(), va[1].as_ptr(),
                        sc[2].as_ptr(), va[2].as_ptr(), sc[3].as_ptr(), va[3].as_ptr(), out1[0].as_mut_ptr(),
                        out1[1].as_mut_ptr(), out1[2].as_mut_ptr(), out1[3].as_mut_ptr(), IP_N[0] as i32,
                        IP_N[1] as i32, IP_N[3] as i32, K as i32);
                    assert_eq!(rc, 0, "gdn_inproj_decode rc");
                    gpu.sync();
                    ["qkv", "alpha", "beta", "gate"].iter().zip(out1).zip(&IP_N)
                        .map(|((nm, b), &n)| (*nm, n, bits(&dn(b, n)))).collect()
                }
                Fix::LmHead { sc, va, x, lg1, am1, .. } => {
                    let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
                        sc.as_ptr() as *const u8, va.as_ptr() as *const u8, x.as_ptr().add(r * K), lg1.as_mut_ptr(),
                        LM_N as i32, K as i32);
                    assert_eq!(rc, 0, "aosparity matvec rc");
                    assert_eq!(laiath_argmax_f32(lg1.as_ptr(), LM_N as i32, 0, 0, am1.as_mut_ptr()), 0, "argmax rc");
                    gpu.sync();
                    vec![("logits", LM_N, bits(&dn(lg1, LM_N))), ("argmax", 1, vec![dn(am1, 1)[0] as u32])]
                }
                Fix::Q5k { w, xq, xe, out1, .. } => {
                    let rc = laiath_qwen4moe_q5k_mrow(
                        [q5k_mat(&w[0], out1[0].as_mut_ptr(), Q5_QKV[0]), q5k_mat(&w[1], out1[1].as_mut_ptr(), Q5_QKV[1]),
                         q5k_mat(&w[2], out1[2].as_mut_ptr(), Q5_QKV[2])], xq.as_ptr().add(r * K), K as i32, 1);
                    assert_eq!(rc, 0, "q5k_mrow m = 1 rc");
                    let rc = laiath_qwen4moe_q5k_mrow([q5k_mat(&w[3], out1[3].as_mut_ptr(), EH_N), Q5kMrowMat::NONE, Q5kMrowMat::NONE],
                                                      xe.as_ptr().add(r * EH_K), EH_K as i32, 1);
                    assert_eq!(rc, 0, "q5k_mrow eh m = 1 rc");
                    gpu.sync();
                    ["q", "k", "v", "eh"].iter().zip(out1).zip([Q5_QKV[0], Q5_QKV[1], Q5_QKV[2], EH_N])
                        .map(|((nm, b), n)| (*nm, n, bits(&dn(b, n)))).collect()
                }
                Fix::Hc { w, m1, x, .. } => {
                    let o = hcc::m1_row(w, m1, hcc::MODE_COMBINE, true, x, r);
                    vec![("res", hcc::WIDE, bits(&o.res)), ("mixed", hcc::HIDDEN, bits(&o.mixed)), ("inj_out", hcc::HC, bits(&o.io))]
                }
            }
        };
        f
    }

    /// Hash of rows 0..m after one rows call on the inputs of `seed`.
    pub fn hash_at(&mut self, gpu: &GpuDevice, m: usize, seed: u64) -> u64 {
        use std::io::Write;
        let kn = self.kern().name();
        self.set_inputs(seed);
        self.poison();
        // Step markers go to stderr outside the libtest capture so the last call before a process death (DEVICE_LOST,
        // PR 323 Kernel ULT on LNL) shows in the CI log; hc also names the device path the call took (1 fused, 2 two-launch).
        gpu.sync();
        let stale = gpu.take_fault(); // a latch left by an earlier test of the same process is not this call's
        let _ = writeln!(std::io::stderr(), "CAP20-STEP kern={kn} m={m} seed={seed:#x} launch stale_fault={stale}");
        assert_eq!(self.run(m, true), 0, "{kn} m {m} rc");
        gpu.sync();
        let path = if self.kern() == Kern::Hc { q4m_hc_mix_rows_q8_test_path(-1) } else { 0 };
        if gpu.take_fault() {
            let _ = writeln!(std::io::stderr(), "CAP20-FAULT kern={kn} m={m} seed={seed:#x} hc_path={path}");
            panic!("{kn} m {m}: GPU sync fault after the rows call (hc_path {path})");
        }
        let _ = writeln!(std::io::stderr(), "CAP20-STEP kern={kn} m={m} seed={seed:#x} synced hc_path={path}");
        hash_rows(&self.fields(), m)
    }
}

/// U3 golden value of a kernel at m: hashes of two seeded input sets (hc: default two-launch path, then the fused
/// path), chained.
pub fn golden_of(gpu: &GpuDevice, f: &mut Fix, m: usize) -> u64 {
    let mut h = 0u64;
    for ci in 0..2u64 {
        if f.kern() == Kern::Hc { q4m_hc_mix_rows_q8_test_path(if ci == 0 { 0 } else { 1 }); }
        h = h.rotate_left(17) ^ f.hash_at(gpu, m, 0x601D + m as u64 * 10 + ci);
    }
    if f.kern() == Kern::Hc { q4m_hc_mix_rows_q8_test_path(0); }
    h
}

/// U1 call sequence of one kernel (U2 runs it twice): per U1 m, the rows hash of one seeded call (hc: both paths).
pub fn u1_sequence(gpu: &GpuDevice, f: &mut Fix) -> Vec<u64> {
    let mut v = Vec::new();
    let paths: &[i32] = if f.kern() == Kern::Hc { &[0, 1] } else { &[0] };
    for &p in paths {
        if f.kern() == Kern::Hc { q4m_hc_mix_rows_q8_test_path(p); }
        for m in f.kern().u1_ms() {
            v.push(f.hash_at(gpu, m, 0xC020 + m as u64));
        }
    }
    if f.kern() == Kern::Hc { q4m_hc_mix_rows_q8_test_path(0); }
    v
}
