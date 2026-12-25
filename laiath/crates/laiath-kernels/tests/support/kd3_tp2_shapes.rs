// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// KD3 (multi-card) kernel proof for pytorch_reference_test.rs (included there in `mod kd3_tp2`): the LM-head rows
// kernel at the rank-local vocabulary of 124160 rows against the single-card rows of the same kernel on identical
// (synthetic, seeded) inputs, bit for bit (a row split leaves every output's arithmetic unchanged), plus one repeat of
// the per-card call requiring the same bits.

use laiath_kernels::dequant;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn normal(&mut self) -> f32 {
        let u1 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
    pub fn normals(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.normal() * s).collect()
    }
    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(n + 8);
        while v.len() < n {
            v.extend_from_slice(&self.next().to_le_bytes());
        }
        v.truncate(n);
        v
    }
    /// A positive fp16 in [2^(e-15), 2^(e-14)) where `base` = e << 10.
    pub fn small_f16(&mut self, base: u16) -> u16 {
        base + (self.next() % 0x400) as u16
    }
}

/// `n` bytes tiled from `pool` with a rotating start (large weight planes without per-byte host RNG cost).
pub fn tiled(pool: &[u8], n: usize, salt: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n);
    let mut off = (salt * 7919) % pool.len();
    while v.len() < n {
        let take = (pool.len() - off).min(n - v.len());
        v.extend_from_slice(&pool[off..off + take]);
        off = (off + take + 4099) % pool.len();
    }
    v
}

pub fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(v.len().max(1)).expect("alloc");
    if !v.is_empty() {
        d.copy_from_host(v).expect("h2d");
    }
    d
}

pub fn d2h<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).expect("d2h");
    h
}

pub fn bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

pub fn assert_bits(tag: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{tag}: length");
    let bad: Vec<usize> = (0..got.len()).filter(|&i| got[i].to_bits() != want[i].to_bits()).collect();
    if let Some(&i) = bad.first() {
        panic!("{tag}: {} of {} elements differ; first at {i}: got {} want {}", bad.len(), got.len(), got[i], want[i]);
    }
}

pub struct Planes {
    b: Vec<DeviceBuffer<u8>>,
    per: Vec<usize>,
}

const Q6K: &[(usize, bool)] = &[(128, false), (64, false), (16, false), (2, true)];

impl Planes {
    pub fn make(gpu: &GpuDevice, rng: &mut Rng, pool: &[u8], nblocks: usize, layout: &[(usize, bool)], salt: usize) -> Self {
        let mut b = Vec::new();
        let mut per = Vec::new();
        for (i, &(p, f16)) in layout.iter().enumerate() {
            let v: Vec<u8> = if f16 {
                let mut v = Vec::with_capacity(nblocks * 2);
                for _ in 0..nblocks {
                    v.extend_from_slice(&rng.small_f16(0x0800).to_le_bytes());
                }
                v
            } else {
                tiled(pool, nblocks * p, salt * 31 + i)
            };
            b.push(up(gpu, &v));
            per.push(p);
        }
        Planes { b, per }
    }
    pub fn p(&self, i: usize, blk: usize) -> *const u8 {
        unsafe { self.b[i].as_ptr().add(blk * self.per[i]) }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// LM head: rank-local vocab 124160 rows (the shard's half of output.weight) == single-card rows.
// ------------------------------------------------------------------------------------------------------------------

pub fn lm_head_rows_124160() {
    const V: usize = 248_320;
    const R: usize = V / 2;
    const K: usize = 2048;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0x4D39);
    let pool = rng.bytes(1 << 22);
    let x = up(&gpu, &rng.normals(K, 1.0));
    let run = |f: &dyn Fn(usize, *mut f32, i32) -> i32, rows: usize, start: usize| -> Vec<f32> {
        let out = up(&gpu, &vec![f32::NAN; rows]);
        assert_eq!(f(start, out.as_mut_ptr(), rows as i32), 0, "matvec rc rows {rows} start {start}");
        d2h(&out, rows)
    };
    // Q8_0 SOA (m = 1 aosparity entry of quant_matvec_batched_soa_kq).
    {
        let sc = up(&gpu, &(0..V * K / 32).map(|_| rng.small_f16(0x1000)).collect::<Vec<u16>>());
        let va = up(&gpu, &tiled(&pool, V * K, 9));
        let f = |start: usize, o: *mut f32, rows: i32| unsafe {
            dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
                (sc.as_ptr() as *const u8).add(start * (K / 32) * 2), va.as_ptr().add(start * K), x.as_ptr(), o, rows, K as i32)
        };
        let full = run(&f, V, 0);
        assert!(full.iter().all(|v| v.is_finite()));
        for h in 0..2 {
            assert_bits(&format!("lm head q8_0 half {h}"), &run(&f, R, h * R), &full[h * R..(h + 1) * R]);
        }
        assert_bits("lm head q8_0 r2r", &run(&f, R, R), &run(&f, R, R));
    }
    // Q6_K SOA.
    {
        let p = Planes::make(&gpu, &mut rng, &pool, V * (K / 256), Q6K, 7);
        let f = |start: usize, o: *mut f32, rows: i32| unsafe {
            let b = start * (K / 256);
            dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity(p.p(0, b), p.p(1, b), p.p(2, b), p.p(3, b), x.as_ptr(), o, rows, K as i32)
        };
        let full = run(&f, V, 0);
        assert!(full.iter().all(|v| v.is_finite()));
        for h in 0..2 {
            assert_bits(&format!("lm head q6_k half {h}"), &run(&f, R, h * R), &full[h * R..(h + 1) * R]);
        }
    }
    println!("*** PASS *** LM head 124160 rows (Q8_0 + Q6_K SOA m=1 entries) == single-card rows, both halves, bit-exact");
}
