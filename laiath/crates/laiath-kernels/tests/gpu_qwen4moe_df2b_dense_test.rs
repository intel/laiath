// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! 12-11 S2 KR-K1b (`paths/S2/kernel-routing.md` #kr-k1b): the dense R-row kernels of the B70 ragged DFlash2 verify
//! (sycl/dgpu_esimd_qwen4moe_df2b_dense_rrow.cpp, src/qwen4moe_df2b_rrow.rs) against the solo entries the S1 solo
//! verify runs per session (`m` = that session's rows):
//!   - FA Q+gate / K / V: `laiath_qwen4moe_df2b_fa_qkv_rrow` vs `..._q8_0_soa_bf16in_decode_order_m` (Q+gate) and
//!     `..._q8_0_soa_bf16in_kv_decode_order_m` (K, V);
//!   - FA o: `laiath_qwen4moe_df2b_fa_o_rrow` vs `..._q8_0_soa_bf16io_f32_decode_order_m`;
//!   - GDN in-proj: `laiath_qwen4moe_df2b_gdn_inproj_rrow` vs `qwen4moe::laiath_qwen4moe_gdn_inproj_rows` (dGPU m-row,
//!     n_s >= 2) / `laiath_qwen4moe_gdn_inproj_decode` (n_s = 1);
//!   - LM head: `laiath_qwen4moe_df2b_lm_head_rrow_q8_0` vs `qwen4moe_lm_head::laiath_qwen4moe_lm_head_rows_q8_0`
//!     (dGPU, logits and argmax; 248320 x 2048 synthetic Q8_0 with duplicated rows for argmax ties).
//! Shapes = the Qwen4Moe layers (FA Q+gate 8192 x 2048, K / V 512 x 2048, o 2048 x 4096; GDN qkv 8192 / gate 4096 /
//! alpha, beta 32 x 2048; output 248320 x 2048; Q8_0 SOA). Weights and inputs
//! are synthetic (every arithmetic path of the kernels is shape-, not value-dependent); no GGUF needed.
//!
//! The helpers `df2b_rrow_check`, `df2b_rrow_time`, `df2b_rrow_r2r`, `df2b_p2_lines` are called by
//! `gpu_qwen4moe_df2b_test.rs` (`df2b_rrow_bitident`, `df2b_budget`, `df2b_r2r_rrow`); the tests below run the same
//! helpers standalone:
//!   cargo test --release -p laiath-kernels --features sycl --test gpu_qwen4moe_df2b_dense_test -- \
//!     --include-ignored --nocapture --test-threads=1

#![cfg(feature = "sycl")]
#![allow(dead_code, clippy::too_many_arguments)]

use laiath_kernels::dequant as dq;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe as q4m;
use laiath_kernels::qwen4moe_df2b_rrow as k1b;
use laiath_kernels::qwen4moe_lm_head as lmh;
use laiath_test_macros::laiath_test;

const R_MAX: usize = k1b::DF2B_RROW_R_MAX;
const H: usize = 2048;
const NQ: usize = 8192;
const NKV: usize = 512;
const NO: usize = 2048;
const KO: usize = 4096;
/// FA schedules (rw * 16 + tt); 0 = shipped.
const SCHEDS: [i32; 5] = [0, 0x11, 0x12, 0x21, 0x22];
/// In-proj schedules (group * 16 + big_grf). LM head: one schedule (0); other values are refused with -4.
const INP_SCHEDS: [i32; 5] = [0, 0x50, 0x104, 0x105, 0x106];
const LMH_SCHEDS: [i32; 1] = [0];
const VOCAB: usize = 248320;

/// Session tables of the brief (DA-1): every R in 1..=32 (sessions of <= 8 rows) plus the named mixed tables.
pub fn tables() -> Vec<Vec<usize>> {
    let mut t: Vec<Vec<usize>> = (1..=R_MAX)
        .map(|r| {
            let mut v = vec![8usize; r / 8];
            if r % 8 != 0 {
                v.push(r % 8);
            }
            v
        })
        .collect();
    for n in [vec![1], vec![8], vec![1, 1, 1, 1], vec![8, 8, 2, 3], vec![4; 4], vec![8; 4], vec![3, 5, 1, 7],
              vec![2, 6, 8, 4]] {
        t.push(n);
    }
    t
}

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}
fn unif(s: &mut u64) -> f32 {
    (lcg(s) >> 40) as f32 / 16777216.0
}

pub struct Q8 {
    pub sc: DeviceBuffer<u16>,
    pub va: DeviceBuffer<i8>,
}
pub fn q8(gpu: &GpuDevice, n: usize, k: usize, seed: u64) -> Q8 {
    let mut s = seed;
    let sc: Vec<u16> = (0..n * k / 32).map(|_| half::f16::from_f32(0.002 + unif(&mut s) * 0.01).to_bits()).collect();
    let va: Vec<i8> = (0..n * k).map(|_| (lcg(&mut s) >> 56) as u8 as i8).collect();
    let a = gpu.alloc::<u16>(sc.len()).unwrap();
    a.copy_from_host(&sc).unwrap();
    let b = gpu.alloc::<i8>(va.len()).unwrap();
    b.copy_from_host(&va).unwrap();
    Q8 { sc: a, va: b }
}
fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(v.len()).unwrap();
    d.copy_from_host(v).unwrap();
    d
}
fn host<T: Copy + Default>(b: &DeviceBuffer<T>) -> Vec<T> {
    let mut v = vec![T::default(); b.len()];
    b.copy_to_host(&mut v).unwrap();
    v
}
/// bf16 rows [R_MAX, n] and their exact f32 widening.
fn bf16_rows(n: usize, seed: u64) -> (Vec<u16>, Vec<f32>) {
    let mut s = seed;
    let b: Vec<u16> = (0..R_MAX * n).map(|_| half::bf16::from_f32((unif(&mut s) - 0.5) * 4.0).to_bits()).collect();
    let f: Vec<f32> = b.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect();
    (b, f)
}
fn diff_bits<T: Copy + PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b).filter(|(p, q)| p != q).count()
}
fn fill<T: Copy>(b: &DeviceBuffer<T>, v: T) {
    b.copy_from_host(&vec![v; b.len()]).unwrap();
}

/// The FA fixture: weights, inputs, solo and R-row outputs.
pub struct Fa {
    q: Q8,
    k: Q8,
    v: Q8,
    o: Q8,
    x16: DeviceBuffer<u16>,
    x32: DeviceBuffer<f32>,
    g16: DeviceBuffer<u16>,
    sq: DeviceBuffer<f32>,
    sk: DeviceBuffer<f32>,
    sv: DeviceBuffer<f32>,
    so16: DeviceBuffer<u16>,
    so32: DeviceBuffer<f32>,
    rq: DeviceBuffer<f32>,
    rk: DeviceBuffer<f32>,
    rv: DeviceBuffer<f32>,
    ro16: DeviceBuffer<u16>,
    ro32: DeviceBuffer<f32>,
}
impl Fa {
    pub fn new(gpu: &GpuDevice) -> Fa {
        let (xb, xf) = bf16_rows(H, 0x51);
        let (gb, _) = bf16_rows(KO, 0x52);
        let f = |n: usize| gpu.alloc::<f32>(R_MAX * n).unwrap();
        let u = |n: usize| gpu.alloc::<u16>(R_MAX * n).unwrap();
        Fa {
            q: q8(gpu, NQ, H, 11),
            k: q8(gpu, NKV, H, 12),
            v: q8(gpu, NKV, H, 13),
            o: q8(gpu, NO, KO, 14),
            x16: up(gpu, &xb),
            x32: up(gpu, &xf),
            g16: up(gpu, &gb),
            sq: f(NQ), sk: f(NKV), sv: f(NKV), so16: u(NO), so32: f(NO),
            rq: f(NQ), rk: f(NKV), rv: f(NKV), ro16: u(NO), ro32: f(NO),
        }
    }
    /// Solo verify calls, one per session on that session's rows (Q+gate, K/V, o: 3 calls per session).
    pub fn solo(&self, ns: &[usize]) -> i32 {
        let mut r0 = 0usize;
        let mut rc = 0;
        for &m in ns {
            unsafe {
                rc |= dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m(
                    self.q.sc.as_ptr() as *const u8, self.q.va.as_ptr() as *const u8, self.x16.as_ptr().add(r0 * H),
                    self.sq.as_mut_ptr().add(r0 * NQ), NQ as i32, H as i32, m as i32);
                rc |= dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m(
                    self.k.sc.as_ptr() as *const u8, self.k.va.as_ptr() as *const u8, self.v.sc.as_ptr() as *const u8,
                    self.v.va.as_ptr() as *const u8, self.x16.as_ptr().add(r0 * H), self.sk.as_mut_ptr().add(r0 * NKV),
                    self.sv.as_mut_ptr().add(r0 * NKV), NKV as i32, H as i32, m as i32);
                rc |= dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m(
                    self.o.sc.as_ptr() as *const u8, self.o.va.as_ptr() as *const u8, self.g16.as_ptr().add(r0 * KO),
                    self.so16.as_mut_ptr().add(r0 * NO), self.so32.as_mut_ptr().add(r0 * NO), NO as i32, KO as i32,
                    m as i32);
            }
            r0 += m;
        }
        rc
    }
    pub fn qkv(&self, r: usize, sched: i32) -> i32 {
        unsafe {
            k1b::laiath_qwen4moe_df2b_fa_qkv_rrow(self.x32.as_ptr(), self.q.sc.as_ptr(), self.q.va.as_ptr(),
                self.rq.as_mut_ptr(), NQ as i32, self.k.sc.as_ptr(), self.k.va.as_ptr(), self.rk.as_mut_ptr(),
                self.v.sc.as_ptr(), self.v.va.as_ptr(), self.rv.as_mut_ptr(), NKV as i32, r as i32, sched)
        }
    }
    pub fn qgate_only(&self, r: usize, sched: i32) -> i32 {
        unsafe {
            k1b::laiath_qwen4moe_df2b_fa_qkv_rrow(self.x32.as_ptr(), self.q.sc.as_ptr(), self.q.va.as_ptr(),
                self.rq.as_mut_ptr(), NQ as i32, std::ptr::null(), std::ptr::null(), std::ptr::null_mut(),
                std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), 0, r as i32, sched)
        }
    }
    pub fn kv_only(&self, r: usize, sched: i32) -> i32 {
        unsafe {
            k1b::laiath_qwen4moe_df2b_fa_qkv_rrow(self.x32.as_ptr(), std::ptr::null(), std::ptr::null(),
                std::ptr::null_mut(), 0, self.k.sc.as_ptr(), self.k.va.as_ptr(), self.rk.as_mut_ptr(),
                self.v.sc.as_ptr(), self.v.va.as_ptr(), self.rv.as_mut_ptr(), NKV as i32, r as i32, sched)
        }
    }
    pub fn o(&self, r: usize, sched: i32) -> i32 {
        unsafe {
            k1b::laiath_qwen4moe_df2b_fa_o_rrow(self.g16.as_ptr(), self.o.sc.as_ptr(), self.o.va.as_ptr(),
                self.ro16.as_mut_ptr(), self.ro32.as_mut_ptr(), NO as i32, r as i32, sched)
        }
    }
    /// Bit compare of the first r rows; rows >= r of the R-row outputs must keep the sentinel.
    fn compare(&self, r: usize) -> Vec<String> {
        let mut bad = Vec::new();
        let chk_f = |name: &str, a: &DeviceBuffer<f32>, b: &DeviceBuffer<f32>, n: usize, bad: &mut Vec<String>| {
            let (a, b) = (host(a), host(b));
            let d = diff_bits(&a[..r * n].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                              &b[..r * n].iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            if d != 0 {
                bad.push(format!("{name} diff={d}"));
            }
            if a[r * n..].iter().any(|v| v.to_bits() != 0x7fc0_dead) {
                bad.push(format!("{name} wrote rows >= {r}"));
            }
        };
        chk_f("qgate", &self.rq, &self.sq, NQ, &mut bad);
        chk_f("k", &self.rk, &self.sk, NKV, &mut bad);
        chk_f("v", &self.rv, &self.sv, NKV, &mut bad);
        chk_f("o_f32", &self.ro32, &self.so32, NO, &mut bad);
        let (a, b) = (host(&self.ro16), host(&self.so16));
        let d = diff_bits(&a[..r * NO], &b[..r * NO]);
        if d != 0 {
            bad.push(format!("o_bf16 diff={d}"));
        }
        if a[r * NO..].iter().any(|&v| v != 0xdead) {
            bad.push(format!("o_bf16 wrote rows >= {r}"));
        }
        bad
    }
    fn sentinel(&self) {
        for b in [&self.rq, &self.rk, &self.rv, &self.ro32] {
            fill(b, f32::from_bits(0x7fc0_dead));
        }
        fill(&self.ro16, 0xdeadu16);
    }
}

/// GDN in-proj fixture.
pub struct Inp {
    w: [Q8; 4], // qkv, alpha, beta, gate
    x: DeviceBuffer<f32>,
    s: [DeviceBuffer<f32>; 4],
    r: [DeviceBuffer<f32>; 4],
}
const INP_N: [usize; 4] = [8192, 32, 32, 4096];
impl Inp {
    pub fn new(gpu: &GpuDevice) -> Inp {
        let (_, xf) = bf16_rows(H, 0x61);
        let mut s = 0x62u64;
        let xf: Vec<f32> = xf.iter().map(|v| v + (unif(&mut s) - 0.5) * 1e-3).collect();
        let o = |n: usize| gpu.alloc::<f32>(R_MAX * n).unwrap();
        Inp {
            w: [q8(gpu, 8192, H, 21), q8(gpu, 32, H, 22), q8(gpu, 32, H, 23), q8(gpu, 4096, H, 24)],
            x: up(gpu, &xf),
            s: [o(8192), o(32), o(32), o(4096)],
            r: [o(8192), o(32), o(32), o(4096)],
        }
    }
    pub fn solo(&self, ns: &[usize]) -> i32 {
        let mut r0 = 0usize;
        let mut rc = 0;
        let w = &self.w;
        for &m in ns {
            let xp = unsafe { self.x.as_ptr().add(r0 * H) };
            let op = |i: usize| unsafe { self.s[i].as_mut_ptr().add(r0 * INP_N[i]) };
            rc |= unsafe {
                if m == 1 {
                    q4m::laiath_qwen4moe_gdn_inproj_decode(xp, w[0].sc.as_ptr(), w[0].va.as_ptr(), w[1].sc.as_ptr(),
                        w[1].va.as_ptr(), w[2].sc.as_ptr(), w[2].va.as_ptr(), w[3].sc.as_ptr(), w[3].va.as_ptr(), op(0),
                        op(1), op(2), op(3), 8192, 32, 4096, H as i32)
                } else {
                    q4m::laiath_qwen4moe_gdn_inproj_rows(xp, w[0].sc.as_ptr(), w[0].va.as_ptr(), w[1].sc.as_ptr(),
                        w[1].va.as_ptr(), w[2].sc.as_ptr(), w[2].va.as_ptr(), w[3].sc.as_ptr(), w[3].va.as_ptr(), op(0),
                        op(1), op(2), op(3), m as i32, 8192, 32, 4096, H as i32)
                }
            };
            r0 += m;
        }
        rc
    }
    pub fn rrow(&self, r: usize, sched: i32) -> i32 {
        let w = &self.w;
        unsafe {
            k1b::laiath_qwen4moe_df2b_gdn_inproj_rrow(self.x.as_ptr(), w[0].sc.as_ptr(), w[0].va.as_ptr(),
                w[1].sc.as_ptr(), w[1].va.as_ptr(), w[2].sc.as_ptr(), w[2].va.as_ptr(), w[3].sc.as_ptr(),
                w[3].va.as_ptr(), self.r[0].as_mut_ptr(), self.r[1].as_mut_ptr(), self.r[2].as_mut_ptr(),
                self.r[3].as_mut_ptr(), r as i32, sched)
        }
    }
    fn sentinel(&self) {
        for b in &self.r {
            fill(b, f32::from_bits(0x7fc0_dead));
        }
    }
    fn compare(&self, r: usize) -> Vec<String> {
        let mut bad = Vec::new();
        for (i, name) in ["qkv", "alpha", "beta", "gate"].iter().enumerate() {
            let (a, b) = (host(&self.r[i]), host(&self.s[i]));
            let n = INP_N[i];
            let d = a[..r * n].iter().zip(&b[..r * n]).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            if d != 0 {
                bad.push(format!("inproj {name} diff={d}"));
            }
            if a[r * n..].iter().any(|v| v.to_bits() != 0x7fc0_dead) {
                bad.push(format!("inproj {name} wrote rows >= {r}"));
            }
        }
        bad
    }
}

/// LM head fixture: random Q8_0 head; rows 1001..1003, 77777, 200000 and the last row copy row 1000 (argmax ties
/// inside a work-item, across work-items and at the grid tail); input rows 0 and 17 favour row 1000.
pub struct Lmh {
    w: Q8,
    x: DeviceBuffer<f32>,
    sl: DeviceBuffer<f32>,
    sa: DeviceBuffer<i32>,
    rl: DeviceBuffer<f32>,
    ra: DeviceBuffer<i32>,
}
impl Lmh {
    pub fn new(gpu: &GpuDevice) -> Lmh {
        let mut s = 0x4c4du64;
        let bpr = H / 32;
        let mut sc: Vec<u16> =
            (0..VOCAB * bpr).map(|_| half::f16::from_f32(0.002 + unif(&mut s) * 0.01).to_bits()).collect();
        let mut va: Vec<i8> = (0..VOCAB * H).map(|_| (lcg(&mut s) >> 56) as u8 as i8).collect();
        let src = 1000usize;
        for b in 0..bpr {
            sc[src * bpr + b] = half::f16::from_f32(0.05).to_bits();
        }
        for r in [1001usize, 1002, 1003, 77777, 200000, VOCAB - 1] {
            let a: Vec<u16> = sc[src * bpr..(src + 1) * bpr].to_vec();
            sc[r * bpr..(r + 1) * bpr].copy_from_slice(&a);
            let a: Vec<i8> = va[src * H..(src + 1) * H].to_vec();
            va[r * H..(r + 1) * H].copy_from_slice(&a);
        }
        let signs: Vec<i8> = va[src * H..(src + 1) * H].to_vec();
        let x: Vec<f32> = (0..R_MAX * H)
            .map(|i| {
                let u = unif(&mut s) - 0.5;
                let strong = i < H || (17 * H..18 * H).contains(&i);
                if strong { u * 0.1 + 0.5 * (signs[i % H] as f32).signum() } else { u * 2.0 }
            })
            .collect();
        Lmh {
            w: Q8 { sc: up(gpu, &sc), va: up(gpu, &va) },
            x: up(gpu, &x),
            sl: gpu.alloc::<f32>(R_MAX * VOCAB).unwrap(),
            sa: gpu.alloc::<i32>(R_MAX).unwrap(),
            rl: gpu.alloc::<f32>(R_MAX * VOCAB).unwrap(),
            ra: gpu.alloc::<i32>(R_MAX).unwrap(),
        }
    }
    pub fn solo(&self, ns: &[usize], logits: bool) -> i32 {
        let mut r0 = 0usize;
        let mut rc = 0;
        for &m in ns {
            rc |= unsafe {
                lmh::laiath_qwen4moe_lm_head_rows_q8_0(self.w.sc.as_ptr(), self.w.va.as_ptr(),
                    self.x.as_ptr().add(r0 * H),
                    if logits { self.sl.as_mut_ptr().add(r0 * VOCAB) } else { std::ptr::null_mut() },
                    self.sa.as_mut_ptr().add(r0), VOCAB as i32, H as i32, m as i32)
            };
            r0 += m;
        }
        rc
    }
    pub fn rrow(&self, r: usize, logits: bool, sched: i32) -> i32 {
        unsafe {
            k1b::laiath_qwen4moe_df2b_lm_head_rrow_q8_0(self.w.sc.as_ptr(), self.w.va.as_ptr(), self.x.as_ptr(),
                if logits { self.rl.as_mut_ptr() } else { std::ptr::null_mut() }, self.ra.as_mut_ptr(), VOCAB as i32,
                H as i32, r as i32, sched)
        }
    }
    fn sentinel(&self) {
        fill(&self.rl, f32::from_bits(0x7fc0_dead));
        fill(&self.ra, -7);
    }
    fn compare(&self, r: usize) -> Vec<String> {
        let mut bad = Vec::new();
        let (a, b) = (host(&self.rl), host(&self.sl));
        let d = a[..r * VOCAB].iter().zip(&b[..r * VOCAB]).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
        if d != 0 {
            bad.push(format!("lm_head logits diff={d}"));
        }
        if a[r * VOCAB..].iter().any(|v| v.to_bits() != 0x7fc0_dead) {
            bad.push(format!("lm_head logits wrote rows >= {r}"));
        }
        let (a, b) = (host(&self.ra), host(&self.sa));
        if a[..r] != b[..r] {
            bad.push(format!("lm_head argmax {:?} vs solo {:?}", &a[..r], &b[..r]));
        }
        if a[r..].iter().any(|&v| v != -7) {
            bad.push(format!("lm_head argmax wrote rows >= {r}"));
        }
        bad
    }
    /// Grid tail: the first `nrows` rows of the head as an [nrows x H] head (nrows not a multiple of the 256-row
    /// work-group), rrow vs the solo head in sessions of <= 8 rows, logits on / off; rows >= r untouched.
    pub fn tail_check(&self, nrows: usize, r: usize, logits: bool) -> Vec<String> {
        let mut bad = Vec::new();
        self.sentinel();
        fill(&self.sl, 0.0f32);
        let mut r0 = 0usize;
        while r0 < r {
            let m = (r - r0).min(8);
            let rc = unsafe {
                lmh::laiath_qwen4moe_lm_head_rows_q8_0(self.w.sc.as_ptr(), self.w.va.as_ptr(),
                    self.x.as_ptr().add(r0 * H), self.sl.as_mut_ptr().add(r0 * nrows),
                    self.sa.as_mut_ptr().add(r0), nrows as i32, H as i32, m as i32)
            };
            assert_eq!(rc, 0, "tail solo rc nrows={nrows} r0={r0} m={m}");
            r0 += m;
        }
        let rc = unsafe {
            k1b::laiath_qwen4moe_df2b_lm_head_rrow_q8_0(self.w.sc.as_ptr(), self.w.va.as_ptr(), self.x.as_ptr(),
                if logits { self.rl.as_mut_ptr() } else { std::ptr::null_mut() }, self.ra.as_mut_ptr(),
                nrows as i32, H as i32, r as i32, 0)
        };
        assert_eq!(rc, 0, "tail rrow rc nrows={nrows} r={r}");
        let tag = format!("tail nrows={nrows} r={r} logits={logits}");
        let (a, b) = (host(&self.rl), host(&self.sl));
        if logits {
            let d = a[..r * nrows].iter().zip(&b[..r * nrows]).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            if d != 0 {
                bad.push(format!("{tag}: logits diff={d}"));
            }
        }
        let from = if logits { r * nrows } else { 0 };
        if a[from..].iter().any(|v| v.to_bits() != 0x7fc0_dead) {
            bad.push(format!("{tag}: logits written outside [0, r * nrows)"));
        }
        let (a, b) = (host(&self.ra), host(&self.sa));
        if a[..r] != b[..r] {
            bad.push(format!("{tag}: argmax {:?} vs solo {:?}", &a[..r], &b[..r]));
        }
        if a[r..].iter().any(|&v| v != -7) {
            bad.push(format!("{tag}: argmax wrote rows >= {r}"));
        }
        bad
    }
}

/// Bitwise check of every KR-K1b entry on every table (and the ULT schedules), one submission per call, refusals.
pub fn df2b_rrow_check(gpu: &GpuDevice) {
    let fa = Fa::new(gpu);
    let mut fails = Vec::new();
    for ns in tables() {
        let r: usize = ns.iter().sum();
        assert_eq!(fa.solo(&ns), 0, "solo rc");
        for sched in SCHEDS {
            fa.sentinel();
            gpu.sync();
            let s0 = laiath_kernels::submit_count();
            assert_eq!(fa.qkv(r, sched), 0, "fa_qkv_rrow rc r={r} sched={sched:#x}");
            assert_eq!(fa.o(r, sched), 0, "fa_o_rrow rc r={r} sched={sched:#x}");
            let subs = laiath_kernels::submit_count() - s0;
            gpu.sync();
            if subs != 2 {
                fails.push(format!("{ns:?} sched={sched:#x}: {subs} submissions for 2 calls"));
            }
            for b in fa.compare(r) {
                fails.push(format!("{ns:?} sched={sched:#x}: {b}"));
            }
        }
    }
    // Q+gate-only and K/V-only modes (nkv = 0 / nq = 0): the same rows.
    for ns in [vec![8usize, 8, 2, 3], vec![1]] {
        let r: usize = ns.iter().sum();
        assert_eq!(fa.solo(&ns), 0);
        fa.sentinel();
        assert_eq!(fa.qgate_only(r, 0), 0);
        assert_eq!(fa.kv_only(r, 0), 0);
        assert_eq!(fa.o(r, 0), 0);
        gpu.sync();
        for b in fa.compare(r) {
            fails.push(format!("{ns:?} split modes: {b}"));
        }
    }
    // Refusals: no submission, rc -4.
    let s0 = laiath_kernels::submit_count();
    for r in [0usize, R_MAX + 1] {
        assert_eq!(fa.qkv(r, 0), -4);
        assert_eq!(fa.o(r, 0), -4);
    }
    assert_eq!(fa.qkv(4, 0x34), -4, "unsupported schedule");
    let bad_x = unsafe {
        k1b::laiath_qwen4moe_df2b_fa_qkv_rrow(fa.x32.as_ptr().add(1), fa.q.sc.as_ptr(), fa.q.va.as_ptr(),
            fa.rq.as_mut_ptr(), NQ as i32, fa.k.sc.as_ptr(), fa.k.va.as_ptr(), fa.rk.as_mut_ptr(), fa.v.sc.as_ptr(),
            fa.v.va.as_ptr(), fa.rv.as_mut_ptr(), NKV as i32, 4, 0)
    };
    assert_eq!(bad_x, -4, "misaligned x");
    assert_eq!(laiath_kernels::submit_count() - s0, 0, "a refusal submitted");
    drop(fa);
    let inp = Inp::new(gpu);
    for ns in tables() {
        let r: usize = ns.iter().sum();
        assert_eq!(inp.solo(&ns), 0, "inproj solo rc");
        for sched in INP_SCHEDS {
            inp.sentinel();
            gpu.sync();
            let s0 = laiath_kernels::submit_count();
            assert_eq!(inp.rrow(r, sched), 0, "gdn_inproj_rrow rc r={r} sched={sched:#x}");
            let subs = laiath_kernels::submit_count() - s0;
            gpu.sync();
            if subs != 1 {
                fails.push(format!("{ns:?} inproj sched={sched:#x}: {subs} submissions"));
            }
            for b in inp.compare(r) {
                fails.push(format!("{ns:?} sched={sched:#x}: {b}"));
            }
        }
    }
    let s0 = laiath_kernels::submit_count();
    assert_eq!(inp.rrow(0, 0), -4);
    assert_eq!(inp.rrow(R_MAX + 1, 0), -4);
    assert_eq!(inp.rrow(4, 0x71), -4, "unsupported in-proj schedule");
    assert_eq!(laiath_kernels::submit_count() - s0, 0, "an in-proj refusal submitted");
    drop(inp);
    let lm = Lmh::new(gpu);
    for ns in tables() {
        let r: usize = ns.iter().sum();
        assert_eq!(lm.solo(&ns, true), 0, "lm_head solo rc");
        for sched in LMH_SCHEDS {
            lm.sentinel();
            gpu.sync();
            let s0 = laiath_kernels::submit_count();
            assert_eq!(lm.rrow(r, true, sched), 0, "lm_head_rrow rc r={r} sched={sched:#x}");
            let subs = laiath_kernels::submit_count() - s0;
            gpu.sync();
            if subs != 1 {
                fails.push(format!("{ns:?} lm_head sched={sched:#x}: {subs} counted submissions (rows pass)"));
            }
            for b in lm.compare(r) {
                fails.push(format!("{ns:?} sched={sched:#x}: {b}"));
            }
        }
        // logits = null: the argmax alone.
        lm.sentinel();
        assert_eq!(lm.rrow(r, false, 0), 0);
        gpu.sync();
        let (a, b) = (host(&lm.ra), host(&lm.sa));
        if a[..r] != b[..r] {
            fails.push(format!("{ns:?} lm_head (no logits) argmax {:?} vs {:?}", &a[..r], &b[..r]));
        }
    }
    let s0 = laiath_kernels::submit_count();
    assert_eq!(lm.rrow(0, true, 0), -4);
    assert_eq!(lm.rrow(R_MAX + 1, true, 0), -4);
    assert_eq!(lm.rrow(4, true, 0x330), -4, "unsupported lm_head schedule");
    assert_eq!(lm.rrow(4, true, 1), -4, "unsupported lm_head schedule 1");
    assert_eq!(lm.rrow(20, false, 0x480), -4, "unsupported lm_head schedule 0x480");
    assert_eq!(laiath_kernels::submit_count() - s0, 0, "an lm_head refusal submitted");
    for nrows in [4097usize, 1000, 257] {
        for r in [1usize, 3, 4, 20, 32] {
            for logits in [true, false] {
                fails.extend(lm.tail_check(nrows, r, logits));
            }
        }
    }
    for f in &fails {
        println!("DF2B-K1B-FAIL {f}");
    }
    assert!(fails.is_empty(), "KR-K1b bit-exactness: {} failures", fails.len());
    println!("DF2B-K1B bitident: fa_qkv_rrow, fa_o_rrow, gdn_inproj_rrow, lm_head_rrow_q8_0 == solo entries on {} \
              tables (FA / in-proj x 5 schedules, lm_head sched 0) + lm_head grid tails nrows 4097 / 1000 / 257",
             tables().len());
}

/// Two calls from the same inputs, bitwise equal.
pub fn df2b_rrow_r2r(gpu: &GpuDevice) {
    let fa = Fa::new(gpu);
    for r in [1usize, 13, 32] {
        let run = || {
            fa.sentinel();
            assert_eq!(fa.qkv(r, 0), 0);
            assert_eq!(fa.o(r, 0), 0);
            gpu.sync();
            (host(&fa.rq), host(&fa.rk), host(&fa.rv), host(&fa.ro16), host(&fa.ro32))
        };
        let a = run();
        let b = run();
        let eq = a.0.iter().zip(&b.0).all(|(p, q)| p.to_bits() == q.to_bits())
            && a.1.iter().zip(&b.1).all(|(p, q)| p.to_bits() == q.to_bits())
            && a.2.iter().zip(&b.2).all(|(p, q)| p.to_bits() == q.to_bits())
            && a.3 == b.3
            && a.4.iter().zip(&b.4).all(|(p, q)| p.to_bits() == q.to_bits());
        assert!(eq, "KR-K1b r2r r={r}");
    }
    drop(fa);
    let inp = Inp::new(gpu);
    let lm = Lmh::new(gpu);
    for r in [1usize, 13, 32] {
        let run = || {
            inp.sentinel();
            lm.sentinel();
            assert_eq!(inp.rrow(r, 0), 0);
            assert_eq!(lm.rrow(r, true, 0), 0);
            gpu.sync();
            let v: Vec<u32> = inp.r.iter().flat_map(host).chain(host(&lm.rl)).map(|f| f.to_bits()).collect();
            (v, host(&lm.ra))
        };
        assert!(run() == run(), "KR-K1b r2r inproj / lm_head r={r}");
    }
    println!("DF2B-K1B r2r: fa_qkv_rrow / fa_o_rrow / gdn_inproj_rrow / lm_head_rrow bitwise equal over 2 runs at R 1, \
              13, 32");
}

/// S2-B timing rows of KR-K1b for one session table: (op, t_us, solo_us, abs budget index) per kernel.
/// `tm` = the caller's warm back-to-back timer (first call rc 0).
pub fn df2b_rrow_time(gpu: &GpuDevice, fa: &Fa, ns: &[usize], tm: &mut dyn FnMut(&mut dyn FnMut() -> i32) -> f64)
                      -> Vec<(&'static str, f64, f64)> {
    let r: usize = ns.iter().sum();
    let _ = gpu;
    let t_qg = tm(&mut || fa.qgate_only(r, 0));
    let t_kv = tm(&mut || fa.kv_only(r, 0));
    let t_qkv = tm(&mut || fa.qkv(r, 0));
    let t_o = tm(&mut || fa.o(r, 0));
    let s_qg = tm(&mut || {
        let mut r0 = 0;
        let mut rc = 0;
        for &m in ns {
            rc |= unsafe {
                dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m(fa.q.sc.as_ptr() as *const u8,
                    fa.q.va.as_ptr() as *const u8, fa.x16.as_ptr().add(r0 * H), fa.sq.as_mut_ptr().add(r0 * NQ),
                    NQ as i32, H as i32, m as i32)
            };
            r0 += m;
        }
        rc
    });
    let s_kv = tm(&mut || {
        let mut r0 = 0;
        let mut rc = 0;
        for &m in ns {
            rc |= unsafe {
                dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m(fa.k.sc.as_ptr() as *const u8,
                    fa.k.va.as_ptr() as *const u8, fa.v.sc.as_ptr() as *const u8, fa.v.va.as_ptr() as *const u8,
                    fa.x16.as_ptr().add(r0 * H), fa.sk.as_mut_ptr().add(r0 * NKV), fa.sv.as_mut_ptr().add(r0 * NKV),
                    NKV as i32, H as i32, m as i32)
            };
            r0 += m;
        }
        rc
    });
    let s_o = tm(&mut || {
        let mut r0 = 0;
        let mut rc = 0;
        for &m in ns {
            rc |= unsafe {
                dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m(fa.o.sc.as_ptr() as *const u8,
                    fa.o.va.as_ptr() as *const u8, fa.g16.as_ptr().add(r0 * KO), fa.so16.as_mut_ptr().add(r0 * NO),
                    fa.so32.as_mut_ptr().add(r0 * NO), NO as i32, KO as i32, m as i32)
            };
            r0 += m;
        }
        rc
    });
    // Q+gate alone and K/V alone (their own S2-B rows) and the fused launch the forward uses (both solo calls).
    vec![
        ("fa_qgate_rrow", t_qg, s_qg),
        ("fa_kv_rrow", t_kv, s_kv),
        ("fa_qkv_rrow(fused)", t_qkv, s_qg + s_kv),
        ("fa_o_rrow", t_o, s_o),
    ]
}

/// S2-B timing rows of the in-proj and LM head R-row entries (LM head without logits, argmax only, as the verify).
pub fn df2b_rrow_time2(inp: &Inp, lm: &Lmh, ns: &[usize], tm: &mut dyn FnMut(&mut dyn FnMut() -> i32) -> f64)
                       -> Vec<(&'static str, f64, f64)> {
    let r: usize = ns.iter().sum();
    let t_i = tm(&mut || inp.rrow(r, 0));
    let s_i = tm(&mut || inp.solo(ns));
    let t_l = tm(&mut || lm.rrow(r, false, 0));
    let s_l = tm(&mut || lm.solo(ns, false));
    vec![("gdn_inproj_rrow", t_i, s_i), ("lm_head_rrow_q8_0", t_l, s_l)]
}

/// S2-B absolute budgets (B16, B32, B1) per KR-K1b op (`paths/S2/plan.md` "S2-B"); the fused Q+gate+K/V launch is
/// held to the sum of the two rows.
pub fn abs_budget(op: &str, bi: usize) -> Option<f64> {
    let b = match op {
        "fa_qgate_rrow" => [78.0, 132.0, 37.4],
        "fa_kv_rrow" => [18.5, 32.0, 8.5],
        "fa_qkv_rrow(fused)" => [96.5, 164.0, 45.9],
        "fa_o_rrow" => [43.0, 72.0, 20.7],
        "gdn_inproj_rrow" => [74.0, 140.0, 25.2],
        "lm_head_rrow_q8_0" => [1699.0, 2659.0, 978.6],
        _ => return None,
    };
    Some(b[bi])
}

fn tm_b2b(gpu: &GpuDevice, f: &mut dyn FnMut() -> i32) -> f64 {
    let rc = f();
    gpu.sync();
    assert_eq!(rc, 0, "timed call rc");
    for _ in 0..5 {
        f();
    }
    gpu.sync();
    let mut reps: Vec<f64> = (0..7)
        .map(|_| {
            let t = std::time::Instant::now();
            for _ in 0..20 {
                f();
            }
            gpu.sync();
            t.elapsed().as_secs_f64() * 1e6 / 20.0
        })
        .collect();
    reps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    reps[3]
}

/// Standalone budget table + the report lines the brief asks for (`KR-K1-PERF item=K1b ...`) and the P2 lines.
pub fn df2b_budget_rows(gpu: &GpuDevice) -> Vec<(String, String, usize, f64, f64, Option<f64>)> {
    let fa = Fa::new(gpu);
    let mut out = Vec::new();
    let inp = Inp::new(gpu);
    let lm = Lmh::new(gpu);
    let mut tm = |f: &mut dyn FnMut() -> i32| tm_b2b(gpu, f);
    for (ns, bi) in [(vec![4usize; 4], 0usize), (vec![8; 4], 1), (vec![1], 2)] {
        let r: usize = ns.iter().sum();
        let label = if ns.len() > 1 { format!("{}x{}", ns.len(), ns[0]) } else { format!("N1{ns:?}") };
        let mut rows = df2b_rrow_time(gpu, &fa, &ns, &mut tm);
        rows.extend(df2b_rrow_time2(&inp, &lm, &ns, &mut tm));
        for (op, t, solo) in rows {
            out.push((op.to_string(), label.clone(), r, t, solo, abs_budget(op, bi)));
        }
    }
    out
}

/// P2 design-target lines (report only, d-df2-osp1-design-target) at the P2 row counts 6 / 12 / 9 / 18.
pub fn df2b_p2_lines(gpu: &GpuDevice) {
    let fa = Fa::new(gpu);
    let inp = Inp::new(gpu);
    let lm = Lmh::new(gpu);
    let mut tm = |f: &mut dyn FnMut() -> i32| tm_b2b(gpu, f);
    for r in [6usize, 9, 12, 18] {
        let t = tm(&mut || inp.rrow(r, 0));
        let b = 53.2 + 0.5 * r as f64;
        println!("KR-K1-PERF item=K1b comp=inproj r={r} t_us={t:.2} budget_us={b:.1} ratio={:.3} basis=warm-b2b \
                  (warm back-to-back, not comparable 1:1 to the served P2 budget, ~35% above warm)", t / b);
        let t = tm(&mut || lm.rrow(r, false, 0));
        let b = 910.0 + 60.0 * r as f64;
        println!("KR-K1-PERF item=K1b comp=lmhead r={r} t_us={t:.2} budget_us={b:.1} ratio={:.3} basis=warm-b2b \
                  (warm back-to-back, not comparable 1:1 to the served P2 budget, ~35% above warm)", t / b);
    }
    for r in [6usize, 9, 12, 18] {
        let t = tm(&mut || fa.qkv(r, 0)) + tm(&mut || fa.o(r, 0));
        let b = 81.7 + 1.5 * r as f64;
        println!("KR-K1-PERF item=K1b comp=fa_proj r={r} t_us={t:.2} budget_us={b:.1} ratio={:.3} basis=warm-b2b \
                  (fa_qkv_rrow + fa_o_rrow; warm back-to-back microbench, weights of small kernels L2-resident: not \
                  comparable 1:1 to the served-round P2 budget, which P2b puts ~35% above warm)", t / b);
    }
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn df2b_dense_rrow_bitident() {
    let gpu = GpuDevice::init().expect("GPU init");
    df2b_rrow_check(&gpu);
    println!("*** PASS df2b_dense_rrow_bitident ***");
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn df2b_dense_rrow_r2r() {
    let gpu = GpuDevice::init().expect("GPU init");
    df2b_rrow_r2r(&gpu);
    println!("*** PASS df2b_dense_rrow_r2r ***");
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn df2b_dense_rrow_budget() {
    let gpu = GpuDevice::init().expect("GPU init");
    let rows = df2b_budget_rows(&gpu);
    let mut bad = Vec::new();
    // Gate (d-df2-t463-s2b-budget-treatment): rule (a) within the 5 % noise band (d-df2-t460-delegated-rows-noise);
    // the absolute budget is a design target, printed report-only (`abs_ok=`).
    for (op, table, r, t, solo, abs) in &rows {
        let ok = *t <= *solo * 1.05;
        let abs_s = abs.map_or("-".to_string(), |b| format!("{b:.1}"));
        let abs_ok = abs.map_or("-".to_string(), |b| ((*t <= b) as i32).to_string());
        println!("DF2B-BUDGET op={op} table={table} R={r} t_us={t:.2} solo_us={solo:.2} rule_a_us={solo:.2} band=1.05 \
                  abs_us={abs_s} abs_ok={abs_ok} (abs report-only) ok={}", ok as i32);
        println!("KR-K1-PERF item=K1b kernel={op} R={r} t={t:.2} solo_x_N={solo:.2} budget={abs_s} abs_ok={abs_ok} \
                  ok={} basis=warm-b2b", ok as i32);
        if !ok {
            bad.push(format!("{op} {table}"));
        }
    }
    println!("KR-K1b note: warm back-to-back numbers (weights L2-warm, synthetic) are not comparable 1:1 to the served \
              P2 budgets, which P2b puts ~35% above the warm time");
    df2b_p2_lines(&gpu);
    let fa = Fa::new(&gpu);
    for r in [1usize, 16, 32] {
        for sched in &SCHEDS[1..] {
            let tq = tm_b2b(&gpu, &mut || fa.qkv(r, *sched));
            let to = tm_b2b(&gpu, &mut || fa.o(r, *sched));
            println!("DF2B-K1B-SWEEP fa r={r} sched={sched:#x} qkv_us={tq:.2} o_us={to:.2}");
        }
    }
    drop(fa);
    let inp = Inp::new(&gpu);
    for r in [1usize, 16, 32] {
        for sched in &INP_SCHEDS[1..] {
            let t = tm_b2b(&gpu, &mut || inp.rrow(r, *sched));
            println!("DF2B-K1B-SWEEP inproj r={r} sched={sched:#x} us={t:.2}");
        }
    }
    drop(inp);
    assert!(bad.is_empty(), "S2-B budget missed: {bad:?}");
    println!("*** PASS df2b_dense_rrow_budget ***");
}
