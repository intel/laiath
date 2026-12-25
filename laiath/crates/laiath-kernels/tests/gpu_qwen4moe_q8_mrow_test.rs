// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP verify m-row Q8_0 matvec (sycl/esimd_qwen4moe_q8_mrow.cpp): bit-identity and
//! micro-benchmark against the per-row loop it replaces (M=1 Q8_0 SOA aosparity matvec, once per
//! row and per matrix; utils.rs quant_matvec_batched_soa_kq_no_onednn Q8_0 arm).
//!
//! Shapes: the Qwen4Moe FA layer projections of the normed hidden state, Q+gate 8192 x 2048,
//! K 512 x 2048, V 512 x 2048, alone and fused in one launch (the production call), plus 32 x 2048
//! (smallest grid). m = 2..5 (the verify chunk is m = K + 1 <= 5; m = 1 is the M=1 kernel). Timing rotates 4 weight copies
//! so a call does not find its weight in L2 / L3 from the previous call (each verify layer reads
//! a different weight).
//!
//! Run (box with a GPU):
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_qwen4moe_q8_mrow_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe_q8_mrow::{laiath_qwen4moe_q8_0_mrow, Q8MrowMat};
use std::time::Instant;

const NCOLS: usize = 2048;
const BPR: usize = NCOLS / 32;
const M_MAX: usize = 5;
const COPIES: usize = 4;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}

struct Weight {
    sc: DeviceBuffer<u16>,
    va: DeviceBuffer<i8>,
    out: DeviceBuffer<f32>,
    nrows: usize,
}

impl Weight {
    fn mat(&self) -> Q8MrowMat {
        Q8MrowMat { sc: self.sc.as_ptr(), va: self.va.as_ptr(), out: self.out.as_mut_ptr(), nrows: self.nrows as i32 }
    }
}

fn make_weight(gpu: &GpuDevice, nrows: usize, seed: u64) -> Weight {
    let mut s = seed;
    // Scales 10^U(-3.7, -2), a few negative, one zero block; int8 in [-128, 127].
    let mut sc = vec![0u16; nrows * BPR];
    for (i, v) in sc.iter_mut().enumerate() {
        let u = (lcg(&mut s) >> 40) as f32 / (1u64 << 24) as f32;
        let mut d = 10f32.powf(-3.7 + 1.7 * u);
        if i % 97 == 5 {
            d = -d;
        }
        if i == 3 {
            d = 0.0;
        }
        *v = half::f16::from_f32(d).to_bits();
    }
    let va: Vec<i8> = (0..nrows * NCOLS).map(|_| (lcg(&mut s) >> 56) as u8 as i8).collect();
    let d_sc = gpu.alloc::<u16>(sc.len()).unwrap();
    d_sc.copy_from_host(&sc).unwrap();
    let d_va = gpu.alloc::<i8>(va.len()).unwrap();
    d_va.copy_from_host(&va).unwrap();
    let out = gpu.alloc::<f32>(M_MAX * nrows).unwrap();
    Weight { sc: d_sc, va: d_va, out, nrows }
}

fn make_x(gpu: &GpuDevice) -> DeviceBuffer<f32> {
    let mut s = 0x51u64;
    // Normed-hidden-like activations, row t scaled differently; some exact zeros / large values.
    let x: Vec<f32> = (0..M_MAX * NCOLS)
        .map(|i| {
            let u = (lcg(&mut s) >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            let t = i / NCOLS;
            if i % 211 == 7 { 0.0 } else if i % 503 == 11 { 40.0 * u } else { u * (1.0 + t as f32) }
        })
        .collect();
    let d = gpu.alloc::<f32>(x.len()).unwrap();
    d.copy_from_host(&x).unwrap();
    d
}

/// The loop the kernel replaces: per matrix, per row, the M=1 aosparity matvec (into `outs`).
fn per_row(mats: &[Q8MrowMat], outs: &[*mut f32], x: &DeviceBuffer<f32>, m: usize) {
    for (w, &o) in mats.iter().zip(outs) {
        for t in 0..m {
            let rc = unsafe {
                laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
                    w.sc as *const u8, w.va as *const u8, x.as_ptr().add(t * NCOLS), o.add(t * w.nrows as usize),
                    w.nrows, NCOLS as i32)
            };
            assert_eq!(rc, 0);
        }
    }
}

fn mats3(ws: &[&Weight]) -> [Q8MrowMat; 3] {
    let mut m = [Q8MrowMat::NONE; 3];
    for (i, w) in ws.iter().enumerate() {
        m[i] = w.mat();
    }
    m
}

fn time_us<F: FnMut(usize)>(gpu: &GpuDevice, iters: usize, mut f: F) -> f64 {
    for i in 0..4 {
        f(i);
    }
    gpu.sync();
    let t = Instant::now();
    for i in 0..iters {
        f(i);
    }
    gpu.sync();
    t.elapsed().as_secs_f64() * 1e6 / iters as f64
}

fn read(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
    let mut h = vec![0f32; n];
    b.copy_to_host(&mut h).unwrap();
    h
}

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "Nightly",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M3-batching",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn qwen4moe_q8_mrow_bit_identical_and_faster() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[q8_mrow] device: {}", gpu.device_name());
    let x = make_x(&gpu);
    // COPIES sets of (Q+gate, K, V, small) for the timing rotation; set 0 also checks bits.
    let sets: Vec<[Weight; 4]> = (0..COPIES as u64)
        .map(|c| {
            [
                make_weight(&gpu, 8192, 0x100 + c),
                make_weight(&gpu, 512, 0x200 + c),
                make_weight(&gpu, 512, 0x300 + c),
                make_weight(&gpu, 32, 0x400 + c),
            ]
        })
        .collect();
    // Reference outputs (separate buffers per matrix).
    let refs: Vec<DeviceBuffer<f32>> = sets[0].iter().map(|w| gpu.alloc::<f32>(M_MAX * w.nrows).unwrap()).collect();

    // Cases: (name, indices into a set).
    let cases: [(&str, &[usize]); 5] =
        [("qkv-fused", &[0, 1, 2]), ("q8192", &[0]), ("k512", &[1]), ("kv512x2", &[1, 2]), ("r32", &[3])];

    let mut fails = Vec::new();
    for m in 2..=M_MAX {
        for (cname, idx) in cases {
            let ws: Vec<&Weight> = idx.iter().map(|&i| &sets[0][i]).collect();
            let wm: Vec<Q8MrowMat> = ws.iter().map(|w| w.mat()).collect();
            let ro: Vec<*mut f32> = idx.iter().map(|&i| refs[i].as_mut_ptr()).collect();
            per_row(&wm, &ro, &x, m);
            gpu.sync();
            let rv: Vec<Vec<f32>> = idx.iter().map(|&i| read(&refs[i], m * sets[0][i].nrows)).collect();
            let bytes: usize = ws.iter().map(|w| w.nrows * (NCOLS + BPR * 2)).sum();

            let t_ref = time_us(&gpu, 40, |it| {
                let s = &sets[it % COPIES];
                let wm: Vec<Q8MrowMat> = idx.iter().map(|&i| s[i].mat()).collect();
                let ro: Vec<*mut f32> = idx.iter().map(|&i| s[i].out.as_mut_ptr()).collect();
                per_row(&wm, &ro, &x, m);
            });
            eprintln!("[q8_mrow] m={m} {cname:>9} per-row loop ({} launches): {t_ref:7.1} us ({:.0} GB/s per weight read)",
                m * idx.len(), bytes as f64 / (t_ref / m as f64) / 1e3);

            {
                let vname = "default";
                let launch = |s: &[Weight; 4]| -> i32 {
                    let mm = mats3(&idx.iter().map(|&i| &s[i]).collect::<Vec<_>>());
                    unsafe { laiath_qwen4moe_q8_0_mrow(mm, x.as_ptr(), NCOLS as i32, m as i32) }
                };
                for w in &ws {
                    w.out.copy_from_host(&vec![f32::NAN; M_MAX * w.nrows]).unwrap();
                }
                assert_eq!(launch(&sets[0]), 0, "m={m} {cname} {vname} rc");
                gpu.sync();
                let mut mism = 0usize;
                for (k, w) in ws.iter().enumerate() {
                    let o = read(&w.out, m * w.nrows);
                    let bad: Vec<usize> =
                        (0..o.len()).filter(|&i| o[i].to_bits() != rv[k][i].to_bits()).collect();
                    if !bad.is_empty() {
                        for &i in bad.iter().take(6) {
                            eprintln!("[q8_mrow]   mism m={m} {cname} mat{k} row_t={} n={} got {:e} ({:08x}) ref {:e} ({:08x})",
                                i / w.nrows, i % w.nrows, o[i], o[i].to_bits(), rv[k][i], rv[k][i].to_bits());
                        }
                    }
                    mism += bad.len();
                    // Rows past m untouched.
                    let tail = read(&w.out, M_MAX * w.nrows);
                    if tail[m * w.nrows..].iter().any(|v| !v.is_nan()) {
                        fails.push(format!("m={m} {cname} {vname}: wrote past row m"));
                    }
                }
                let t = time_us(&gpu, 40, |it| {
                    launch(&sets[it % COPIES]);
                });
                eprintln!("[q8_mrow] m={m} {cname:>9} {vname:>8}: {t:7.1} us  {:.0} GB/s  speedup {:.2}x  bit_mism={mism}",
                    bytes as f64 / t / 1e3, t_ref / t);
                if mism != 0 {
                    fails.push(format!("m={m} {cname} {vname}: {mism} values differ from the per-row loop"));
                }
            }
        }
    }
    // Bad args are refused without launching.
    unsafe {
        let s = &sets[0];
        let ok = mats3(&[&s[0]]);
        assert_eq!(laiath_qwen4moe_q8_0_mrow(ok, x.as_ptr(), NCOLS as i32, 81), -4);
        assert_eq!(laiath_qwen4moe_q8_0_mrow(ok, x.as_ptr(), NCOLS as i32, 0), -4);
        assert_eq!(laiath_qwen4moe_q8_0_mrow(ok, x.as_ptr(), 4096, 2), -4);
        assert_eq!(laiath_qwen4moe_q8_0_mrow(ok, x.as_ptr().add(1), NCOLS as i32, 2), -4);
        let mut odd = ok;
        odd[0].nrows = 8188;
        assert_eq!(laiath_qwen4moe_q8_0_mrow(odd, x.as_ptr(), NCOLS as i32, 2), -4);
        assert_eq!(laiath_qwen4moe_q8_0_mrow([Q8MrowMat::NONE; 3], x.as_ptr(), NCOLS as i32, 2), -4);
    }
    assert!(fails.is_empty(), "failures:\n{}", fails.join("\n"));
    eprintln!("*** PASS (qwen4moe q8_0 m-row: bit-identical to the per-row loop, m = 2..{M_MAX}) ***");
}
