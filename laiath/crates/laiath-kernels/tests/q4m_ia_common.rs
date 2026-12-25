// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD-1b shared synthetic data for `laiath_q4m_idx_attn_rows` (fused R-row indexer + sparse FA) and its m = 1
//! oracle `laiath_qwen4moe_idx_attn_decode` (task 12-09-qwen4-35b-a3b-concurrent-decode-s1-quality, wp/KD-1b.md).
//! Included via `#[path = "q4m_ia_common.rs"] mod q4m_ia_common;` by gpu_q4m_rows_test (U1, U5),
//! gpu_r2r_determinism_test (U3) and gpu_qwen4moe_idx_attn_decode_test (U4 golden hash), so the U4 hash and the
//! U1 oracle see the same bytes. Host-only generation (deterministic xorshift), no GPU call here.
//!
//! Layout: SESS sessions, each with its own block table of NB pages (a random permutation of all SESS * NB pages,
//! so the tables are non-contiguous and disjoint), per-layer pre-offset pools (fa_rank 0) of POOL_ROWS rows:
//! index pool bf16 [POOL_ROWS, 256] (random raw and pooled halves), K / V bf16 [POOL_ROWS, 512].
#![allow(dead_code)]

pub const HIDDEN: usize = 2048;
pub const NH: usize = 16;
pub const NKV: usize = 2;
pub const HD: usize = 256;
pub const KVS: usize = NKV * HD;
pub const PAGE: usize = 64;
pub const TOP_G: usize = 512;
pub const IDX_ROW: usize = 256;
pub const NROT: i32 = 64;
pub const FREQ: f32 = 1.0e7;
pub const EPS: f32 = 1e-6;
pub const SCALE: f32 = 0.0625;
pub const SESS: usize = 4;
pub const NB: usize = 320; // pos < 20480 per session
pub const POOL_ROWS: usize = SESS * NB * PAGE;

/// Position tables (one session per row, m = 1): R = 1..4 with ragged positions, then the RT-103 mixed-path set.
/// 37: n_vis <= top_g; 515: pos % 4 == 3 (pooled key); 1023: page end, pooled, identity; 4099: rank path (top_g <
/// n_vis = 1025 <= 4096), pooled; 20003: radix path (n_vis 5001 > 4096), pooled; 2: n_vis 0 (tail cells only).
pub fn ia_tables() -> Vec<(&'static str, Vec<usize>)> {
    vec![
        ("r1", vec![20003]),
        ("r2", vec![37, 4099]),
        ("r3", vec![515, 20003, 1023]),
        ("r4", vec![1023, 37, 4099, 515]),
        ("mixed", vec![2, 1023, 4099, 20003]),
    ]
}

pub struct IaRng(u64);
impl IaRng {
    pub fn new(seed: u64) -> Self { IaRng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [-a, a).
    pub fn sym(&mut self, a: f32) -> f32 { a * (2.0 * ((self.next() >> 40) as f32 / (1u64 << 24) as f32) - 1.0) }
    pub fn vec(&mut self, n: usize, a: f32) -> Vec<f32> { (0..n).map(|_| self.sym(a)).collect() }
    pub fn bf16v(&mut self, n: usize, a: f32) -> Vec<u16> { (0..n).map(|_| bf16(self.sym(a))).collect() }
}

pub fn bf16(v: f32) -> u16 { ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16 }

/// Weights, pools and block tables shared by every table (seed fixed).
pub struct IaData {
    pub iq: Vec<u16>,
    pub ik: Vec<u16>,
    pub qn: Vec<f32>,
    pub kn: Vec<f32>,
    pub idx: Vec<u16>,
    pub k: Vec<u16>,
    pub v: Vec<u16>,
    pub bt: Vec<Vec<i32>>,
}

pub fn ia_data() -> IaData {
    let mut rng = IaRng::new(0x0D1B_2026);
    let iq = rng.bf16v(512 * HIDDEN, 0.05);
    let ik = rng.bf16v(128 * HIDDEN, 0.05);
    let qn: Vec<f32> = rng.vec(128, 0.25).into_iter().map(|v| 1.0 + v).collect();
    let kn: Vec<f32> = rng.vec(128, 0.25).into_iter().map(|v| 1.0 + v).collect();
    let mut perm: Vec<i32> = (0..(SESS * NB) as i32).collect();
    for i in (1..perm.len()).rev() {
        perm.swap(i, (rng.next() % (i as u64 + 1)) as usize);
    }
    let bt: Vec<Vec<i32>> = (0..SESS).map(|s| perm[s * NB..(s + 1) * NB].to_vec()).collect();
    let idx = rng.bf16v(POOL_ROWS * IDX_ROW, 1.0);
    let k = rng.bf16v(POOL_ROWS * KVS, 1.0);
    let v = rng.bf16v(POOL_ROWS * KVS, 1.0);
    IaData { iq, ik, qn, kn, idx, k, v, bt }
}

/// Per-row inputs of table `ti` with `n` rows: x [n, 2048], fa_q [n, 16, 256] (row-major).
pub fn ia_rows(ti: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut rng = IaRng::new(0x0D1B_0100 + ti as u64);
    (rng.vec(n * HIDDEN, 2.0), rng.vec(n * NH * HD, 6.0))
}

/// Physical pool row of position p in session s.
pub fn ia_row(d: &IaData, s: usize, p: usize) -> usize { d.bt[s][p / PAGE] as usize * PAGE + p % PAGE }

/// FNV-1a 64 over bytes, continued from `h`.
pub fn fnv_bytes(mut h: u64, b: &[u8]) -> u64 {
    for &x in b {
        h = (h ^ x as u64).wrapping_mul(0x100_0000_01b3);
    }
    h
}
pub const FNV0: u64 = 0xcbf2_9ce4_8422_2325;
