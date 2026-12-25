// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! IQ2_XXS (ggml 16), IQ2_S (22) and IQ1_M (29) ESIMD kernels vs the C-DEQ CPU oracle (task
//! 11-10-qwen38-flash-next-iq2xs-s1-quality, plan.md s7 K2; design doc
//! LAIATH PR #1795, K2-design.md).
//!
//! Oracle: `laiath_model::dequant_ref::dequant_row(dtype, ..)` (f32 weights) and an f64 dot.
//! Gates per output row (one token's nrows outputs): rel-L2 err <= 1e-3 (C-DEQ) and
//! cosine >= 0.9999; one-hot inputs reproduce the oracle weights bit-exactly (element order);
//! grouped rows outside every chunk keep their sentinel; run-to-run bit-exact (8 runs);
//! shape guard rc = -4.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_iq2_family_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::dequant_iq2::{
    laiath_esimd_dequant_matvec_iq1_m, laiath_esimd_dequant_matvec_iq2_s,
    laiath_esimd_dequant_matvec_iq2_xxs, laiath_esimd_moe_gate_up_swiglu_iq_grouped,
};
use laiath_kernels::gpu::GpuDevice;
use laiath_model::dequant_ref::dequant_row;

const QK: usize = 256;
// Qwen3.8 flash-next ffn_{gate,up}_exps: nrows 640 (expert FFN), ncols 2560 (hidden).
const N_EXP: usize = 640;
const K_HID: usize = 2560;
const R2R_RUNS: usize = 8;

type MatvecFn = unsafe fn(*const u8, *const f32, *mut f32, i32, i32) -> i32;

/// (ggml id, name, block bytes, matvec entry)
const FORMATS: [(u32, &str, usize, MatvecFn); 3] = [
    (16, "IQ2_XXS", 66, laiath_esimd_dequant_matvec_iq2_xxs),
    (22, "IQ2_S", 82, laiath_esimd_dequant_matvec_iq2_s),
    (29, "IQ1_M", 56, laiath_esimd_dequant_matvec_iq1_m),
];

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 { ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
    fn f32s(&mut self, n: usize) -> Vec<f32> { (0..n).map(|_| self.unit()).collect() }
    /// Signed normal fp16 with |d| in 2^-7..2^-3.
    fn f16_bits(&mut self) -> u16 {
        let e = 8 + (self.next() % 5) as u16;
        let m = (self.next() & 0x3FF) as u16;
        let s = ((self.next() & 1) as u16) << 15;
        s | (e << 10) | m
    }
}

/// Random matrix of `dtype` raw blocks: random payload bytes (every bit pattern of the grid
/// ids / signs / scales is a valid encoding) with a finite normal fp16 super-block scale.
fn gen_iq(rng: &mut Rng, dtype: u32, bb: usize, nrows: usize, ncols: usize) -> Vec<u8> {
    let nb = nrows * ncols / QK;
    let mut w = vec![0u8; nb * bb];
    for blk in w.chunks_mut(bb) {
        for b in blk.iter_mut() { *b = rng.next() as u8; }
        let d = rng.f16_bits();
        if dtype == 29 {
            // IQ1_M: d is spread over the top nibbles of the four u16 scales at [48, 56).
            for i in 0..4 {
                let o = 48 + 2 * i;
                let sc = u16::from_le_bytes([blk[o], blk[o + 1]]);
                let nib = (d >> (4 * i)) & 0xF;
                blk[o..o + 2].copy_from_slice(&((sc & 0x0FFF) | (nib << 12)).to_le_bytes());
            }
        } else {
            blk[..2].copy_from_slice(&d.to_le_bytes());
        }
    }
    w
}

fn dequant_matrix(dtype: u32, bb: usize, w: &[u8], nrows: usize, ncols: usize) -> Vec<f32> {
    let rb = ncols / QK * bb;
    let mut out = vec![0f32; nrows * ncols];
    for r in 0..nrows {
        dequant_row(dtype, &w[r * rb..(r + 1) * rb], &mut out[r * ncols..(r + 1) * ncols]).expect("dequant_row");
    }
    out
}

fn dot64(a: &[f32], b: &[f32]) -> f64 { a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum() }

/// Per output row: NaN guard, rel-L2 err, cosine. Returns (worst rel-L2, worst cosine).
fn check_rows(tag: &str, gpu: &[f32], refv: &[f64], m: usize, nrows: usize) -> (f64, f64) {
    let nan = gpu.iter().filter(|v| !v.is_finite()).count();
    assert_eq!(nan, 0, "{tag}: {nan} non-finite outputs");
    let (mut worst_rel, mut worst_cos) = (0f64, 1f64);
    for t in 0..m {
        let g = &gpu[t * nrows..(t + 1) * nrows];
        let r = &refv[t * nrows..(t + 1) * nrows];
        let (mut e2, mut r2, mut g2, mut gr) = (0f64, 0f64, 0f64, 0f64);
        for i in 0..nrows {
            let gi = g[i] as f64;
            e2 += (gi - r[i]) * (gi - r[i]);
            r2 += r[i] * r[i];
            g2 += gi * gi;
            gr += gi * r[i];
        }
        let rel = (e2 / r2.max(1e-30)).sqrt();
        let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
        worst_rel = worst_rel.max(rel);
        worst_cos = worst_cos.min(cos);
        assert!(rel <= 1e-3, "{tag}: token {t} rel-L2 err {rel:.3e} > 1e-3");
        assert!(cos >= 0.9999, "{tag}: token {t} cosine {cos:.6} < 0.9999");
    }
    println!("  {tag}: worst rel-L2 {worst_rel:.3e} worst cosine {worst_cos:.8}");
    (worst_rel, worst_cos)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iq2_family_matvec_vs_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(22);
    for &(dtype, name, bb, mv) in &FORMATS {
        for &(nrows, ncols) in &[(N_EXP, K_HID), (37, 256), (5, 1024), (2048, 2560)] {
            let w = gen_iq(&mut rng, dtype, bb, nrows, ncols);
            let wf = dequant_matrix(dtype, bb, &w, nrows, ncols);
            let x = rng.f32s(ncols);
            let refv: Vec<f64> = (0..nrows).map(|r| dot64(&wf[r * ncols..(r + 1) * ncols], &x)).collect();
            let dw = gpu.alloc::<u8>(w.len()).unwrap();
            let dx = gpu.alloc::<f32>(ncols).unwrap();
            let dy = gpu.alloc::<f32>(nrows).unwrap();
            dw.copy_from_host(&w).unwrap();
            dx.copy_from_host(&x).unwrap();
            let launch = |h: &mut Vec<f32>| {
                let rc = unsafe { mv(dw.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32) };
                assert_eq!(rc, 0, "{name} matvec rc");
                dy.copy_to_host(h).unwrap();
            };
            let mut h = vec![0f32; nrows];
            launch(&mut h);
            check_rows(&format!("{name} matvec {nrows}x{ncols}"), &h, &refv, 1, nrows);
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || { let mut v = vec![0f32; nrows]; launch(&mut v); f32_bytes(&v) });

            // Element order: one-hot x = e_k returns column k of the oracle bit-exactly.
            if nrows == N_EXP {
                for &k in &[0usize, 7, 15, 16, 31, 32, 100, 255, 256, 1023, ncols - 1] {
                    let mut e = vec![0f32; ncols];
                    e[k] = 1.0;
                    dx.copy_from_host(&e).unwrap();
                    launch(&mut h);
                    for r in 0..nrows {
                        assert_eq!(h[r].to_bits(), wf[r * ncols + k].to_bits(),
                                   "{name} one-hot k={k} row {r}: gpu {} oracle {}", h[r], wf[r * ncols + k]);
                    }
                }
                println!("  {name}: one-hot columns bit-exact vs oracle");
            }
        }
    }
    let d = gpu.alloc::<f32>(1024).unwrap();
    for &(_, name, _, mv) in &FORMATS {
        let rc = unsafe { mv(d.as_ptr() as *const u8, d.as_ptr(), d.as_mut_ptr(), 4, 96) };
        assert_eq!(rc, -4, "{name} shape guard rc");
    }
    println!("*** PASS iq2 family matvec ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iq2_family_grouped_gate_up_swiglu_vs_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(29);
    const SLOTS: usize = 3;
    const SENTINEL: f32 = 7.25;
    for &(dtype, name, bb, _) in &FORMATS {
        for &(nrows, ncols) in &[(N_EXP, K_HID), (70, 512)] {
            // Per-slot gate/up matrices in separate allocations (pointer arrays, as offload does).
            let mut wg_f = Vec::new();
            let mut wu_f = Vec::new();
            let mut bufs = Vec::new();
            for _ in 0..SLOTS {
                let g = gen_iq(&mut rng, dtype, bb, nrows, ncols);
                let u = gen_iq(&mut rng, dtype, bb, nrows, ncols);
                wg_f.push(dequant_matrix(dtype, bb, &g, nrows, ncols));
                wu_f.push(dequant_matrix(dtype, bb, &u, nrows, ncols));
                let dg = gpu.alloc::<u8>(g.len()).unwrap();
                let du = gpu.alloc::<u8>(u.len()).unwrap();
                dg.copy_from_host(&g).unwrap();
                du.copy_from_host(&u).unwrap();
                bufs.push((dg, du));
            }
            let gp: Vec<u64> = bufs.iter().map(|(g, _)| g.as_ptr() as u64).collect();
            let up: Vec<u64> = bufs.iter().map(|(_, u)| u.as_ptr() as u64).collect();
            let dgp = gpu.alloc::<u64>(SLOTS).unwrap();
            let dup = gpu.alloc::<u64>(SLOTS).unwrap();
            dgp.copy_from_host(&gp).unwrap();
            dup.copy_from_host(&up).unwrap();

            // Case list: (tag, chunks {slot, x_row, out_row, nt}, input rows, output rows).
            // Decode: top-k slots over one token. Prefill: expert-sorted tokens, nt = 1 / 23 / 16
            // (23 > 16 exercises the in-kernel token-tile loop); output row 40 is in no chunk.
            let cases: Vec<(&str, Vec<i32>, usize, usize)> = vec![
                ("decode", vec![0, 0, 0, 1, 1, 0, 1, 1, 2, 0, 2, 1], 1, SLOTS + 1),
                ("prefill", vec![1, 0, 0, 1, 0, 1, 1, 23, 2, 24, 24, 16], 40, 41),
            ];
            for (tag, chunks, xr, orows) in cases {
                let n_chunks = chunks.len() / 4;
                let x = rng.f32s(xr * ncols);
                let mut refv = vec![SENTINEL as f64; orows * nrows];
                for c in 0..n_chunks {
                    let (s, x0, o0, nt) = (chunks[4 * c] as usize, chunks[4 * c + 1] as usize,
                                           chunks[4 * c + 2] as usize, chunks[4 * c + 3] as usize);
                    for t in 0..nt {
                        let xt = &x[(x0 + t) * ncols..(x0 + t + 1) * ncols];
                        for n in 0..nrows {
                            let g = dot64(&wg_f[s][n * ncols..(n + 1) * ncols], xt);
                            let u = dot64(&wu_f[s][n * ncols..(n + 1) * ncols], xt);
                            refv[(o0 + t) * nrows + n] = g / (1.0 + (-g).exp()) * u;
                        }
                    }
                }
                let dc = gpu.alloc::<i32>(chunks.len()).unwrap();
                let dx = gpu.alloc::<f32>(x.len()).unwrap();
                let dy = gpu.alloc::<f32>(orows * nrows).unwrap();
                dc.copy_from_host(&chunks).unwrap();
                dx.copy_from_host(&x).unwrap();
                let launch = |h: &mut Vec<f32>| {
                    dy.copy_from_host(&vec![SENTINEL; orows * nrows]).unwrap();
                    let rc = unsafe {
                        laiath_esimd_moe_gate_up_swiglu_iq_grouped(
                            dtype as i32, dgp.as_ptr() as *const *const u8, dup.as_ptr() as *const *const u8,
                            dc.as_ptr(), n_chunks as i32, dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32)
                    };
                    assert_eq!(rc, 0, "{name} grouped rc");
                    dy.copy_to_host(h).unwrap();
                };
                let mut h = vec![0f32; orows * nrows];
                launch(&mut h);
                // Rows outside every chunk: sentinel untouched (OOB write guard).
                let covered: usize = (0..n_chunks).map(|c| chunks[4 * c + 3] as usize).sum();
                for (i, (&g, &r)) in h.iter().zip(&refv).enumerate().skip(covered * nrows) {
                    assert_eq!(g, r as f32, "{name} {tag}: output {i} outside every chunk was written");
                }
                check_rows(&format!("{name} grouped {tag} {nrows}x{ncols}"), &h[..covered * nrows],
                           &refv[..covered * nrows], covered, nrows);
                r2r_util::assert_r2r_bitexact(R2R_RUNS, || { let mut v = vec![0f32; orows * nrows]; launch(&mut v); f32_bytes(&v) });
            }
        }
    }
    // Arg guards: unsupported dtype (17 = IQ2_XS) and ncols % 256 != 0 -> -4; n_chunks 0 -> 0.
    let d = gpu.alloc::<u64>(64).unwrap();
    let p = d.as_ptr() as *const *const u8;
    let f = d.as_ptr() as *const f32;
    let rc1 = unsafe { laiath_esimd_moe_gate_up_swiglu_iq_grouped(17, p, p, d.as_ptr() as *const i32, 1, f, d.as_mut_ptr() as *mut f32, 4, 256) };
    let rc2 = unsafe { laiath_esimd_moe_gate_up_swiglu_iq_grouped(22, p, p, d.as_ptr() as *const i32, 1, f, d.as_mut_ptr() as *mut f32, 4, 96) };
    let rc3 = unsafe { laiath_esimd_moe_gate_up_swiglu_iq_grouped(22, p, p, d.as_ptr() as *const i32, 0, f, d.as_mut_ptr() as *mut f32, 4, 256) };
    assert_eq!((rc1, rc2, rc3), (-4, -4, 0), "grouped arg guard rc");
    println!("*** PASS iq2 family grouped gate/up swiglu ***");
}
