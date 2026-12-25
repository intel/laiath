// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD-FA shared synthetic data and GPU helpers for `laiath_qwen4moe_fa_verify_glue` (split + Q/K norm/RoPE +
//! optional K/V pool writes over m rows; task 12-09-qwen4-35b-a3b-concurrent-decode-s1-quality, wp/KD-FA.md).
//! Included via `#[path = "q4m_fa_glue_common.rs"] mod q4m_fa_glue_common;` by gpu_q4m_rows_test (U1, U3) and
//! gpu_r2r_determinism_test (U2), so the U1 oracle, the U2 sequence and the U3 golden hash see the same bytes.
//! Host data: deterministic xorshift, no GGUF. Shapes: production qwen4moe FA (16 q heads, 2 kv heads, 256 / 64).
#![allow(dead_code)]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::laiath_qwen4moe_fa_verify_glue;

pub const NH: usize = 16;
pub const NKV: usize = 2;
pub const HD: usize = 256;
pub const KVS: usize = NKV * HD;
pub const QG_ROW: usize = NH * 2 * HD;
pub const Q_ROW: usize = NH * HD;
pub const PAGE: usize = 64;
pub const NB: usize = 8;
pub const POOL_ROWS: usize = NB * PAGE;
pub const BT: [i32; NB] = [5, 2, 7, 0, 3, 6, 1, 4];
/// Row buffers hold one row more than the cap, so the m = cap + 1 contract call reads in bounds.
pub const RBUF: usize = 21;
/// Bit pattern written into every f32 output before a call (a quiet NaN no kernel produces).
pub const SENT: u32 = 0xFFC0_5A5A;
/// bf16 canary of the pools (a quiet NaN no bf16 RNE of a finite value produces).
pub const SENT16: u16 = 0xFFC5;
/// Session base positions (rows of one session take consecutive positions from its base).
pub const SESSION_POS: [usize; 4] = [37, 130, 515, 20003];
/// U1 / U2 row layouts: rows per session for R = 1, 4, 8, 12 (ragged), 20 (= Q4M_ROWS_FA_CAP, 4 x 5).
pub const LAYOUTS: [&[usize]; 5] = [&[1], &[1, 1, 1, 1], &[2, 2, 2, 2], &[2, 3, 5, 2], &[5, 5, 5, 5]];

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// uniform in [-a, a)
    pub fn uni(&mut self, a: f32) -> f32 { a * (2.0 * ((self.next() >> 40) as f32 / (1u64 << 24) as f32) - 1.0) }
    pub fn vec(&mut self, n: usize, a: f32) -> Vec<f32> { (0..n).map(|_| self.uni(a)).collect() }
}

pub fn bf16_rne(v: f32) -> u16 { ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16 }

pub fn fnv_bytes(h: u64, b: &[u8]) -> u64 { b.iter().fold(h, |h, x| (h ^ *x as u64).wrapping_mul(0x100_0000_01b3)) }
pub fn fnv_f32(h: u64, v: &[f32]) -> u64 { v.iter().fold(h, |h, x| fnv_bytes(h, &x.to_bits().to_le_bytes())) }
pub fn fnv_u16(h: u64, v: &[u16]) -> u64 { v.iter().fold(h, |h, x| fnv_bytes(h, &x.to_le_bytes())) }
pub const FNV0: u64 = 0xcbf2_9ce4_8422_2325;

pub fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len().max(1)).unwrap();
    b.copy_from_host(v).unwrap();
    b
}
pub fn dn<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).unwrap();
    h
}

/// Per-model weights: q_norm, k_norm, mrope_section.
pub struct FaW { pub qn: DeviceBuffer<f32>, pub kn: DeviceBuffer<f32>, pub sec: DeviceBuffer<i32> }
pub fn weights(gpu: &GpuDevice) -> FaW {
    let mut rng = Rng::new(0xFA_0001);
    let qn: Vec<f32> = rng.vec(HD, 0.25).iter().map(|x| 1.0 + x).collect();
    let kn: Vec<f32> = rng.vec(HD, 0.25).iter().map(|x| 1.0 + x).collect();
    FaW { qn: up(gpu, &qn), kn: up(gpu, &kn), sec: up(gpu, &[11, 11, 10]) }
}

/// m-row inputs; `pos` is the `[3 * m]` section-major positions layout (`pos[a * m + t]`).
#[derive(Clone)]
pub struct FaIn { pub m: usize, pub qg: Vec<f32>, pub k: Vec<f32>, pub v: Vec<f32>, pub pos: Vec<i32> }

/// Row positions of a layout: session s contributes `len` consecutive positions from `SESSION_POS[s]`.
pub fn layout_positions(lay: &[usize]) -> Vec<usize> {
    lay.iter().enumerate().flat_map(|(s, &len)| (0..len).map(move |t| SESSION_POS[s] + t)).collect()
}

/// Inputs for rows at `rows_pos` (the T / H / W axes differ: p, p + 7, p + 14, so every axis is exercised).
pub fn fa_in(seed: u64, rows_pos: &[usize]) -> FaIn {
    let m = rows_pos.len();
    let mut rng = Rng::new(seed);
    let qg = rng.vec(m * QG_ROW, 3.0);
    let k = rng.vec(m * KVS, 3.0);
    let v = rng.vec(m * KVS, 3.0);
    let mut pos = Vec::with_capacity(3 * m);
    for a in 0..3 {
        for &p in rows_pos {
            pos.push((p + 7 * a) as i32);
        }
    }
    FaIn { m, qg, k, v, pos }
}

impl FaIn {
    /// Row t of this input as a one-row input.
    pub fn row(&self, t: usize) -> FaIn {
        FaIn {
            m: 1,
            qg: self.qg[t * QG_ROW..(t + 1) * QG_ROW].to_vec(),
            k: self.k[t * KVS..(t + 1) * KVS].to_vec(),
            v: self.v[t * KVS..(t + 1) * KVS].to_vec(),
            pos: (0..3).map(|a| self.pos[a * self.m + t]).collect(),
        }
    }
}

/// Full RBUF-row outputs of one call (rows >= m keep the sentinel when nothing wrote them).
pub struct FaOut { pub q: Vec<f32>, pub gate: Vec<f32>, pub k: Vec<f32> }
impl FaOut {
    pub fn q_row(&self, t: usize) -> &[f32] { &self.q[t * Q_ROW..(t + 1) * Q_ROW] }
    pub fn gate_row(&self, t: usize) -> &[f32] { &self.gate[t * Q_ROW..(t + 1) * Q_ROW] }
    pub fn k_row(&self, t: usize) -> &[f32] { &self.k[t * KVS..(t + 1) * KVS] }
    /// q, gate, roped k of rows [0, m).
    pub fn hash(&self, h: u64, m: usize) -> u64 {
        fnv_f32(fnv_f32(fnv_f32(h, &self.q[..m * Q_ROW]), &self.gate[..m * Q_ROW]), &self.k[..m * KVS])
    }
}

fn padded(v: &[f32], n: usize) -> Vec<f32> {
    let mut o = v.to_vec();
    o.resize(n, f32::from_bits(SENT));
    o
}

/// Pools (K, V bf16 [POOL_ROWS, KVS]) and the block table, every pool element `fill`.
pub struct Pools { pub k: DeviceBuffer<u16>, pub v: DeviceBuffer<u16>, pub bt: DeviceBuffer<i32> }
pub fn pools(gpu: &GpuDevice, k: &[u16], v: &[u16]) -> Pools { Pools { k: up(gpu, k), v: up(gpu, v), bt: up(gpu, &BT) } }
pub fn pool_init(seed: u64) -> (Vec<u16>, Vec<u16>) {
    let mut rng = Rng::new(seed);
    let k = (0..POOL_ROWS * KVS).map(|_| bf16_rne(rng.uni(1.0))).collect();
    let v = (0..POOL_ROWS * KVS).map(|_| bf16_rne(rng.uni(1.0))).collect();
    (k, v)
}

/// Which pools the call gets: none (null / null), both, or exactly one (contract test).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum PoolArg { None, Both, KOnly, VOnly }

/// One `laiath_qwen4moe_fa_verify_glue` call with `m_arg` rows over `x` (inputs padded to RBUF rows).
pub fn call(gpu: &GpuDevice, w: &FaW, x: &FaIn, m_arg: i32, p: Option<&Pools>, which: PoolArg, pos_start: i32) -> (i32, FaOut) {
    let dqg = up(gpu, &padded(&x.qg, RBUF * QG_ROW));
    let dk = up(gpu, &padded(&x.k, RBUF * KVS));
    let dv = up(gpu, &padded(&x.v, RBUF * KVS));
    let mut pos = x.pos.clone();
    pos.resize(3 * RBUF, 0);
    let dpos = up(gpu, &pos);
    let dq = up(gpu, &vec![f32::from_bits(SENT); RBUF * Q_ROW]);
    let dg = up(gpu, &vec![f32::from_bits(SENT); RBUF * Q_ROW]);
    let (kp, vp, bt) = match p {
        Some(p) => (p.k.as_mut_ptr(), p.v.as_mut_ptr(), p.bt.as_ptr()),
        None => (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null()),
    };
    let (kp, vp) = match which {
        PoolArg::None => (std::ptr::null_mut(), std::ptr::null_mut()),
        PoolArg::Both => (kp, vp),
        PoolArg::KOnly => (kp, std::ptr::null_mut()),
        PoolArg::VOnly => (std::ptr::null_mut(), vp),
    };
    // Null pools: the block table is not read either; pass null to prove it.
    let bt = if which == PoolArg::None { std::ptr::null() } else { bt };
    let rc = unsafe {
        laiath_qwen4moe_fa_verify_glue(
            m_arg, dqg.as_ptr(), dq.as_mut_ptr(), dg.as_mut_ptr(), dk.as_mut_ptr(), dv.as_ptr(), w.qn.as_ptr(),
            w.kn.as_ptr(), dpos.as_ptr(), w.sec.as_ptr(), kp, vp, bt, 0, NB as i32, PAGE as i32, pos_start,
            NH as i32, NKV as i32, HD as i32, 64, 1.0e7, 1e-6)
    };
    gpu.sync();
    (rc, FaOut { q: dn(&dq, RBUF * Q_ROW), gate: dn(&dg, RBUF * Q_ROW), k: dn(&dk, RBUF * KVS) })
}

/// The U1 / U2 no-write sequence: every layout of `LAYOUTS` in null-pool mode; returns the FNV of the outputs.
pub fn nowrite_sequence(gpu: &GpuDevice, w: &FaW) -> u64 {
    let mut h = FNV0;
    for (li, lay) in LAYOUTS.iter().enumerate() {
        let x = fa_in(0xFA_1000 + li as u64, &layout_positions(lay));
        let (rc, o) = call(gpu, w, &x, x.m as i32, None, PoolArg::None, 0);
        assert_eq!(rc, 0, "no-write R={} rc", x.m);
        h = o.hash(h, x.m);
    }
    h
}

/// The U3 golden set (write mode, the pre-KD-FA contract): m in {1, 2, 5} at pos_start 62 and 325 (62 crosses
/// the page boundary at 64); hashes q, gate, roped k and both whole pools.
pub fn golden_hash(gpu: &GpuDevice, w: &FaW) -> u64 {
    let mut h = FNV0;
    for (mi, &m) in [1usize, 2, 5].iter().enumerate() {
        for &p0 in &[62usize, 325] {
            let rows: Vec<usize> = (0..m).map(|t| p0 + t).collect();
            let x = fa_in(0xFA_2000 + (mi * 1000 + p0) as u64, &rows);
            let (k0, v0) = pool_init(0xFA_3000 + (mi * 1000 + p0) as u64);
            let p = pools(gpu, &k0, &v0);
            let (rc, o) = call(gpu, w, &x, m as i32, Some(&p), PoolArg::Both, p0 as i32);
            assert_eq!(rc, 0, "golden m={m} pos={p0} rc");
            h = o.hash(h, m);
            h = fnv_u16(fnv_u16(h, &dn(&p.k, POOL_ROWS * KVS)), &dn(&p.v, POOL_ROWS * KVS));
        }
    }
    h
}
