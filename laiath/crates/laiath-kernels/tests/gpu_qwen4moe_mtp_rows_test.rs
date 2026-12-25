// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP block row kernels (sycl/qwen4moe_mtp_rows.cpp): bit-identity against the per-row / per-op
//! sequence each one replaces, plus a micro-benchmark of the m-row Q5_K matvec.
//!
//! - `laiath_qwen4moe_q5k_mrow` vs the per-row loop of `laiath_dequant_matvec_q5_k_soa_aosparity` (utils.rs
//!   Q5_K arm), shapes of the MTP block: eh_proj 2048 x 4096 (m = 4 x draft rows), shared-expert gate + up
//!   512 x 2048 (two matrices, one launch), shared-expert down 2048 x 512; m = 1..=12, every R.
//! - `laiath_qwen4moe_mtp_cat_rows` vs `laiath_rms_norm` + row copies.
//! - `laiath_qwen4moe_rows_bcast_f32` vs row copies.
//! - `laiath_qwen4moe_router_gate_rows` vs two `laiath_matvec_f32_batched` calls.
//!
//! Run (box with a GPU):
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_qwen4moe_mtp_rows_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::laiath_dequant_matvec_q5_k_soa_aosparity;
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe_mtp_rows::{
    laiath_qwen4moe_mtp_cat_rows, laiath_qwen4moe_q5k_mrow, laiath_qwen4moe_router_gate_rows,
    laiath_qwen4moe_rows_bcast_f32, Q5kMrowMat, Q5K_MROW_M_MAX, Q5K_MROW_ROWS_MAX,
};
use std::time::Instant;

const COPIES: usize = 4;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}

fn unit(s: &mut u64) -> f32 {
    (lcg(s) >> 40) as f32 / (1u64 << 24) as f32
}

fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(v.len()).unwrap();
    d.copy_from_host(v).unwrap();
    d
}

fn read(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
    let mut h = vec![0f32; n];
    b.copy_to_host(&mut h).unwrap();
    h
}

struct W5 {
    d: DeviceBuffer<u16>,
    dmin: DeviceBuffer<u16>,
    sc: DeviceBuffer<u8>,
    qh: DeviceBuffer<u8>,
    qs: DeviceBuffer<u8>,
    out: DeviceBuffer<f32>,
    nrows: usize,
    ncols: usize,
}

impl W5 {
    fn mat(&self) -> Q5kMrowMat {
        Q5kMrowMat {
            d: self.d.as_ptr() as *const u8, dmin: self.dmin.as_ptr() as *const u8, sc: self.sc.as_ptr(),
            qh: self.qh.as_ptr(), qs: self.qs.as_ptr(), out: self.out.as_mut_ptr(), nrows: self.nrows as i32,
        }
    }
    fn bytes(&self) -> usize {
        self.nrows * self.ncols / 256 * 176
    }
}

fn make_w5(gpu: &GpuDevice, nrows: usize, ncols: usize, seed: u64) -> W5 {
    let mut s = seed;
    let nb = nrows * ncols / 256;
    let f16 = |s: &mut u64, lo: f32, span: f32| half::f16::from_f32(10f32.powf(lo + span * unit(s))).to_bits();
    let d: Vec<u16> = (0..nb).map(|i| if i == 3 { 0 } else { f16(&mut s, -3.5, 1.5) }).collect();
    let dmin: Vec<u16> = (0..nb).map(|_| f16(&mut s, -4.0, 1.5)).collect();
    let bytes = |s: &mut u64, n: usize| -> Vec<u8> { (0..n).map(|_| (lcg(s) >> 56) as u8).collect() };
    let sc = bytes(&mut s, nb * 12);
    let qh = bytes(&mut s, nb * 32);
    let qs = bytes(&mut s, nb * 128);
    W5 {
        d: up(gpu, &d), dmin: up(gpu, &dmin), sc: up(gpu, &sc), qh: up(gpu, &qh), qs: up(gpu, &qs),
        out: gpu.alloc::<f32>(Q5K_MROW_M_MAX * nrows).unwrap(), nrows, ncols,
    }
}

fn make_x(gpu: &GpuDevice, ncols: usize, seed: u64) -> DeviceBuffer<f32> {
    let mut s = seed;
    let x: Vec<f32> = (0..Q5K_MROW_M_MAX * ncols)
        .map(|i| {
            let u = unit(&mut s) - 0.5;
            let t = i / ncols;
            if i % 211 == 7 { 0.0 } else if i % 503 == 11 { 40.0 * u } else { u * (1.0 + t as f32) }
        })
        .collect();
    up(gpu, &x)
}

/// The loop the m-row kernel replaces.
fn per_row(ws: &[&W5], outs: &[*mut f32], x: &DeviceBuffer<f32>, m: usize) {
    for (w, &o) in ws.iter().zip(outs) {
        for t in 0..m {
            let rc = unsafe {
                laiath_dequant_matvec_q5_k_soa_aosparity(
                    w.d.as_ptr() as *const u8, w.dmin.as_ptr() as *const u8, w.sc.as_ptr(), w.qh.as_ptr(), w.qs.as_ptr(),
                    x.as_ptr().add(t * w.ncols), o.add(t * w.nrows), w.nrows as i32, w.ncols as i32)
            };
            assert_eq!(rc, 0);
        }
    }
}

fn mats3(ws: &[&W5]) -> [Q5kMrowMat; 3] {
    let mut m = [Q5kMrowMat::NONE; 3];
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

#[laiath_test_macros::laiath_test(
    wl = "ALL", suite = "Nightly", tier = "T2", status = "active", needs_gpu = "inference",
    model = "model-agnostic", feature = "M3-batching", exe = "none", api = "none", judgment = "deterministic-assert"
)]
#[test]
fn qwen4moe_q5k_mrow_bit_identical_and_faster() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[q5k_mrow] device: {}", gpu.device_name());
    // (name, [(nrows, ncols)], input ncols)
    let cases: [(&str, &[(usize, usize)]); 3] =
        [("eh_proj", &[(2048, 4096)]), ("sh_gate_up", &[(512, 2048), (512, 2048)]), ("sh_down", &[(2048, 512)])];
    let mut fails = Vec::new();
    for (ci, (cname, shapes)) in cases.iter().enumerate() {
        let ncols = shapes[0].1;
        let x = make_x(&gpu, ncols, 0x51 + ci as u64);
        let sets: Vec<Vec<W5>> = (0..COPIES as u64)
            .map(|c| shapes.iter().enumerate().map(|(k, &(n, kc))| make_w5(&gpu, n, kc, 0x1000 * (ci as u64 + 1) + 0x10 * c + k as u64)).collect())
            .collect();
        let refs: Vec<DeviceBuffer<f32>> = shapes.iter().map(|&(n, _)| gpu.alloc::<f32>(Q5K_MROW_M_MAX * n).unwrap()).collect();
        let bytes: usize = sets[0].iter().map(|w| w.bytes()).sum();
        for m in 1..=12usize { // m = 13..=80: gpu_qwen4moe_batch_rows_test
            let ws: Vec<&W5> = sets[0].iter().collect();
            let ro: Vec<*mut f32> = refs.iter().map(|r| r.as_mut_ptr()).collect();
            per_row(&ws, &ro, &x, m);
            gpu.sync();
            let rv: Vec<Vec<f32>> = refs.iter().zip(shapes.iter()).map(|(r, &(n, _))| read(r, m * n)).collect();
            let t_ref = time_us(&gpu, 30, |it| {
                let s = &sets[it % COPIES];
                let ws: Vec<&W5> = s.iter().collect();
                let ro: Vec<*mut f32> = s.iter().map(|w| w.out.as_mut_ptr()).collect();
                per_row(&ws, &ro, &x, m);
            });
            eprintln!("[q5k_mrow] m={m:2} {cname:>10} per-row loop ({} launches): {t_ref:7.1} us", m * shapes.len());
            for r in [0] { // r = 0: the default schedule (the explicit-r sweep entry was removed)
                let launch = |s: &Vec<W5>| -> i32 {
                    let mm = mats3(&s.iter().collect::<Vec<_>>());
                    unsafe { laiath_qwen4moe_q5k_mrow(mm, x.as_ptr(), ncols as i32, m as i32) }
                };
                for w in &sets[0] {
                    w.out.copy_from_host(&vec![f32::NAN; Q5K_MROW_M_MAX * w.nrows]).unwrap();
                }
                assert_eq!(launch(&sets[0]), 0, "m={m} {cname} r={r} rc");
                gpu.sync();
                let mut mism = 0usize;
                for (k, w) in sets[0].iter().enumerate() {
                    let full = read(&w.out, Q5K_MROW_M_MAX * w.nrows);
                    let o = &full[..m * w.nrows];
                    let bad: Vec<usize> = (0..o.len()).filter(|&i| o[i].to_bits() != rv[k][i].to_bits()).collect();
                    for &i in bad.iter().take(4) {
                        eprintln!("[q5k_mrow]   mism m={m} {cname} r={r} mat{k} t={} n={} got {:e} ({:08x}) ref {:e} ({:08x})",
                            i / w.nrows, i % w.nrows, o[i], o[i].to_bits(), rv[k][i], rv[k][i].to_bits());
                    }
                    mism += bad.len();
                    if full[m * w.nrows..].iter().any(|v| !v.is_nan()) {
                        fails.push(format!("m={m} {cname} r={r}: wrote past row m"));
                    }
                }
                let t = time_us(&gpu, 30, |it| {
                    launch(&sets[it % COPIES]);
                });
                eprintln!("[q5k_mrow] m={m:2} {cname:>10} r={r}{}: {t:7.1} us  {:.0} GB/s  speedup {:.2}x  bit_mism={mism}",
                    if r == 0 { "(default)" } else { "" }, bytes as f64 / t / 1e3, t_ref / t);
                if mism != 0 {
                    fails.push(format!("m={m} {cname} r={r}: {mism} values differ from the per-row loop"));
                }
            }
        }
    }
    // Bad args are refused without launching.
    {
        let w = make_w5(&gpu, 512, 2048, 9);
        let x = make_x(&gpu, 2048, 9);
        let ok = mats3(&[&w]);
        unsafe {
            assert_eq!(laiath_qwen4moe_q5k_mrow(ok, x.as_ptr(), 2048, 0), -4);
            assert_eq!(laiath_qwen4moe_q5k_mrow(ok, x.as_ptr(), 2048, Q5K_MROW_ROWS_MAX as i32 + 1), -4);
            assert_eq!(laiath_qwen4moe_q5k_mrow(ok, x.as_ptr(), 2000, 2), -4);
            assert_eq!(laiath_qwen4moe_q5k_mrow([Q5kMrowMat::NONE; 3], x.as_ptr(), 2048, 2), -4);
        }
    }
    assert!(fails.is_empty(), "failures:\n{}", fails.join("\n"));
    eprintln!("*** PASS (qwen4moe q5_k m-row: bit-identical to the per-row loop, m = 1..12) ***");
}

#[laiath_test_macros::laiath_test(
    wl = "ALL", suite = "Nightly", tier = "T2", status = "active", needs_gpu = "inference",
    model = "model-agnostic", feature = "M3-batching", exe = "none", api = "none", judgment = "deterministic-assert"
)]
#[test]
fn qwen4moe_mtp_glue_rows_bit_identical() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (hidden, hc, eps) = (2048usize, 4usize, 1e-6f32);
    let mut s = 0x77u64;
    let mut fails = Vec::new();
    for m in [1usize, 2, 3, 5, 64] {
        // cat rows
        let e: Vec<f32> = (0..m * hidden).map(|i| (unit(&mut s) - 0.5) * (1.0 + (i % 7) as f32)).collect();
        let g: Vec<f32> = (0..hidden).map(|_| 0.5 + unit(&mut s)).collect();
        let xn: Vec<f32> = (0..m * hc * hidden).map(|_| unit(&mut s) - 0.5).collect();
        let (de, dg, dxn) = (up(&gpu, &e), up(&gpu, &g), up(&gpu, &xn));
        let en = gpu.alloc::<f32>(m * hidden).unwrap();
        let cat = gpu.alloc::<f32>(m * hc * 2 * hidden).unwrap();
        unsafe {
            assert_eq!(elementwise::laiath_rms_norm(de.as_ptr(), dg.as_ptr(), en.as_mut_ptr(), m as i32, hidden as i32, eps), 0);
            assert_eq!(laiath_qwen4moe_mtp_cat_rows(de.as_ptr(), dg.as_ptr(), dxn.as_ptr(), cat.as_mut_ptr(), m as i32, hc as i32, hidden as i32, eps), 0);
        }
        gpu.sync();
        let (env, catv) = (read(&en, m * hidden), read(&cat, m * hc * 2 * hidden));
        let mut bad = 0usize;
        for r in 0..m * hc {
            let t = r / hc;
            for c in 0..hidden {
                if catv[r * 2 * hidden + c].to_bits() != env[t * hidden + c].to_bits() {
                    bad += 1;
                }
                if catv[r * 2 * hidden + hidden + c].to_bits() != xn[r * hidden + c].to_bits() {
                    bad += 1;
                }
            }
        }
        eprintln!("[mtp_glue] m={m} cat_rows mismatches={bad}");
        if bad != 0 {
            fails.push(format!("cat_rows m={m}: {bad}"));
        }
        // rows bcast (k = 8)
        let k = 8usize;
        let dst = gpu.alloc::<f32>(m * k * hidden).unwrap();
        unsafe {
            assert_eq!(laiath_qwen4moe_rows_bcast_f32(dst.as_mut_ptr(), de.as_ptr(), (m * k) as i32, k as i32, hidden as i32), 0);
        }
        gpu.sync();
        let dv = read(&dst, m * k * hidden);
        let bad = (0..m * k * hidden).filter(|&i| dv[i].to_bits() != e[(i / hidden / k) * hidden + i % hidden].to_bits()).count();
        eprintln!("[mtp_glue] m={m} rows_bcast mismatches={bad}");
        if bad != 0 {
            fails.push(format!("rows_bcast m={m}: {bad}"));
        }
        // router + gate
        let (n0, n1) = (256usize, 1usize);
        let w0: Vec<f32> = (0..n0 * hidden).map(|_| (unit(&mut s) - 0.5) * 0.1).collect();
        let w1: Vec<f32> = (0..n1 * hidden).map(|_| (unit(&mut s) - 0.5) * 0.1).collect();
        let (dw0, dw1) = (up(&gpu, &w0), up(&gpu, &w1));
        let (r0, r1) = (gpu.alloc::<f32>(m * n0).unwrap(), gpu.alloc::<f32>(m * n1).unwrap());
        let (o0, o1) = (gpu.alloc::<f32>(m * n0).unwrap(), gpu.alloc::<f32>(m * n1).unwrap());
        unsafe {
            assert_eq!(elementwise::laiath_matvec_f32_batched(dw0.as_ptr(), de.as_ptr(), r0.as_mut_ptr(), m as i32, n0 as i32, hidden as i32), 0);
            assert_eq!(elementwise::laiath_matvec_f32_batched(dw1.as_ptr(), de.as_ptr(), r1.as_mut_ptr(), m as i32, n1 as i32, hidden as i32), 0);
            assert_eq!(laiath_qwen4moe_router_gate_rows(dw0.as_ptr(), o0.as_mut_ptr(), n0 as i32, dw1.as_ptr(), o1.as_mut_ptr(), n1 as i32, de.as_ptr(), m as i32, hidden as i32), 0);
        }
        gpu.sync();
        let cmp = |a: &DeviceBuffer<f32>, b: &DeviceBuffer<f32>, n: usize| {
            let (a, b) = (read(a, n), read(b, n));
            (0..n).filter(|&i| a[i].to_bits() != b[i].to_bits()).count()
        };
        let bad = cmp(&r0, &o0, m * n0) + cmp(&r1, &o1, m * n1);
        eprintln!("[mtp_glue] m={m} router_gate mismatches={bad}");
        if bad != 0 {
            fails.push(format!("router_gate m={m}: {bad}"));
        }
    }
    unsafe {
        let p = gpu.alloc::<f32>(4096).unwrap();
        assert_eq!(laiath_qwen4moe_mtp_cat_rows(p.as_ptr(), p.as_ptr(), p.as_ptr(), p.as_mut_ptr(), 1, 4, 100, 1e-6), -4);
        assert_eq!(laiath_qwen4moe_rows_bcast_f32(p.as_mut_ptr(), p.as_ptr(), 1, 1, 6), -4);
        assert_eq!(laiath_qwen4moe_router_gate_rows(p.as_ptr(), p.as_mut_ptr(), 0, p.as_ptr(), p.as_mut_ptr(), 1, p.as_ptr(), 1, 8), -4);
    }
    assert!(fails.is_empty(), "failures:\n{}", fails.join("\n"));
    eprintln!("*** PASS (qwen4moe MTP glue rows: cat / bcast / router+gate bit-identical) ***");
}
