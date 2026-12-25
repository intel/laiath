// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! f32 router matvec checks (the KD-13 tile was dropped, d-q4e-kd13-drop): this file checks main's
//! `laiath_matvec_f32` (m = 1), `laiath_matvec_f32_batched` and `laiath_matvec_f32_batched_dual`
//! for the f64 bound and the row invariance the qwen4exp router relies on.
//!
//! - `kd13_matvec_f32_bound` / `kd13_matvec_f32_batched_bound`: every checked output against an f64
//!   reference under C-FUSE-NUM (b), n = ncols: `|gpu - ref| <= 2 * gamma_n * sum|w*x|`. The
//!   batched rows include the `gpu_router_single_hash_ult.rs` grid shapes on that test's own
//!   inputs, so a hash re-base is backed by a bound on the same shapes.
//! - `kd13_row_invariance`: 512-row == rows 0..511 of a 513-row call, batched (t, row) at
//!   m = 7 (also at a token offset) == the m = 2048 call, dual == two batched calls, all `to_bits`;
//!   `M1-VS-BATCHED bit_equal=<0|1> rows=<n>` is always printed and asserted only when main's
//!   kernels showed it (`M1_VS_BATCHED_BASE_BIT_EQUAL`).
//! - `kd13_router_bench` (`#[ignore]`): served shapes, decode 513x2560 m=1 over 48 rotating weight
//!   copies (not L2-resident) and prefill 512x2560 m=2048; prints us/call, GB/s and GFLOPS.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --test gpu_kd13_router_matvec_test -- \
//!     kd13_matvec_f32_bound kd13_matvec_f32_batched_bound kd13_row_invariance --exact \
//!     --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

/// Measured result of the `M1-VS-BATCHED` row on main's kernels.
/// false on this tree: `laiath_matvec_f32` takes the K-split ESIMD fast path for
/// ncols % 64 == 0 (element_wise.cpp `submit_matvec_f32_ksplit_esimd`, kept unchanged so
/// non-qwen4exp m = 1 bits stay as on main), which sums in a different order than batched.
const M1_VS_BATCHED_BASE_BIT_EQUAL: bool = false;

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Same generator as `gpu_router_single_hash_ult.rs::gen_f32`.
fn gen_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| ((xorshift(&mut s) % 2_000_000) as f32 / 1_000_000.0 - 1.0) * scale)
        .collect()
}

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).expect("alloc");
    b.copy_from_host(v).expect("h2d");
    b
}

fn d2h(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
    let mut v = vec![0f32; n];
    b.copy_to_host(&mut v).expect("d2h");
    v
}

fn m1(gpu: &GpuDevice, w: &DeviceBuffer<f32>, x: *const f32, nrows: usize, ncols: usize) -> Vec<f32> {
    let out = gpu.alloc::<f32>(nrows).expect("alloc out");
    let rc = unsafe { ew::laiath_matvec_f32(w.as_ptr(), x, out.as_mut_ptr(), nrows as i32, ncols as i32) };
    assert_eq!(rc, 0, "matvec_f32 rc nrows={nrows} ncols={ncols}");
    gpu.sync();
    d2h(&out, nrows)
}

fn batched(gpu: &GpuDevice, w: &DeviceBuffer<f32>, x: *const f32, m: usize, nrows: usize, ncols: usize) -> Vec<f32> {
    let out = gpu.alloc::<f32>(m * nrows).expect("alloc out");
    let rc = unsafe { ew::laiath_matvec_f32_batched(w.as_ptr(), x, out.as_mut_ptr(), m as i32, nrows as i32, ncols as i32) };
    assert_eq!(rc, 0, "matvec_f32_batched rc m={m} nrows={nrows} ncols={ncols}");
    gpu.sync();
    d2h(&out, m * nrows)
}

/// C-FUSE-NUM (b) per output for tokens `ts`; returns the max err/bound ratio. Panics past 1.
fn check_bound(tag: &str, w: &[f32], x: &[f32], got: &[f32], nrows: usize, ncols: usize, ts: &[usize]) -> f64 {
    let u = (2.0f64).powi(-24);
    let nu = ncols as f64 * u;
    let gamma = nu / (1.0 - nu);
    let mut worst = 0.0f64;
    for &t in ts {
        let xr = &x[t * ncols..(t + 1) * ncols];
        for r in 0..nrows {
            let wr = &w[r * ncols..(r + 1) * ncols];
            let (mut s, mut a) = (0.0f64, 0.0f64);
            for k in 0..ncols {
                let p = wr[k] as f64 * xr[k] as f64;
                s += p;
                a += p.abs();
            }
            let g = got[t * nrows + r] as f64;
            assert!(g.is_finite(), "{tag}: non-finite output t={t} row={r}");
            let bound = 2.0 * gamma * a;
            let err = (g - s).abs();
            assert!(err <= bound, "{tag}: t={t} row={r} |gpu-ref|={err:e} > bound {bound:e} (gpu={g} ref={s})");
            if bound > 0.0 {
                worst = worst.max(err / bound);
            }
        }
    }
    worst
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd13_matvec_f32_bound() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    for &nrows in &[512usize, 513, 17, 256] {
        for &ncols in &[2560usize, 2561, 2048] {
            let seed = 0x6B_D130_0000 ^ ((nrows as u64) << 16) ^ ncols as u64;
            let w = gen_f32(nrows * ncols, seed ^ 1, 0.05);
            let x = gen_f32(ncols, seed ^ 2, 2.0);
            let (dw, dx) = (upload(&gpu, &w), upload(&gpu, &x));
            let got = m1(&gpu, &dw, dx.as_ptr(), nrows, ncols);
            let worst = check_bound("m1", &w, &x, &got, nrows, ncols, &[0]);
            println!("KD13_BOUND entry=m1 nrows={nrows} ncols={ncols} m=1 worst_err_over_bound={worst:.3e}");
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd13_matvec_f32_batched_bound() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    // Served qwen4exp prefill shape; m = 2048 checks every 8th token plus the last one.
    let (nrows, ncols) = (512usize, 2560usize);
    for &m in &[1usize, 7, 2048] {
        let seed = 0x6B_D131_0000 ^ m as u64;
        let w = gen_f32(nrows * ncols, seed ^ 1, 0.05);
        let x = gen_f32(m * ncols, seed ^ 2, 2.0);
        let (dw, dx) = (upload(&gpu, &w), upload(&gpu, &x));
        let got = batched(&gpu, &dw, dx.as_ptr(), m, nrows, ncols);
        let mut ts: Vec<usize> = if m > 64 { (0..m).step_by(8).collect() } else { (0..m).collect() };
        if *ts.last().unwrap() != m - 1 {
            ts.push(m - 1);
        }
        let worst = check_bound("batched", &w, &x, &got, nrows, ncols, &ts);
        println!("KD13_BOUND entry=batched nrows={nrows} ncols={ncols} m={m} tokens_checked={} worst_err_over_bound={worst:.3e}", ts.len());
    }
    // `router_single_hash` batched grid, on that test's inputs (seed formula and scales).
    let grid: &[(usize, usize, usize)] = &[
        (144, 2048, 1), (144, 2048, 3), (192, 2048, 1), (192, 2048, 3),
        (256, 2048, 1), (256, 2048, 2), (256, 2048, 3), (256, 2048, 6), (256, 2048, 512),
        (128, 2816, 1), (128, 2816, 64),
        (32, 2048, 512),
    ];
    for &(n, nc, m) in grid {
        let seed = 0x52_0000 ^ ((n as u64) << 20) ^ ((nc as u64) << 8) ^ m as u64;
        let w = gen_f32(n * nc, seed ^ 1, 0.05);
        let x = gen_f32(m * nc, seed ^ 2, 2.0);
        let (dw, dx) = (upload(&gpu, &w), upload(&gpu, &x));
        let got = batched(&gpu, &dw, dx.as_ptr(), m, n, nc);
        let ts: Vec<usize> = (0..m).collect();
        let worst = check_bound("hash-grid", &w, &x, &got, n, nc, &ts);
        println!("KD13_BOUND entry=batched grid=router_single_hash nrows={n} ncols={nc} m={m} worst_err_over_bound={worst:.3e}");
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd13_row_invariance() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let ncols = 2560usize;
    let w = gen_f32(513 * ncols, 0x6B_D132_0001, 0.05);
    let x = gen_f32(2048 * ncols, 0x6B_D132_0002, 2.0);
    let (dw, dx) = (upload(&gpu, &w), upload(&gpu, &x));
    let dw512 = upload(&gpu, &w[..512 * ncols]);

    // 512 vs 513 rows (WP21 router row), m = 1 entry and batched m = 7.
    let a = m1(&gpu, &dw, dx.as_ptr(), 513, ncols);
    let b = m1(&gpu, &dw512, dx.as_ptr(), 512, ncols);
    assert_eq!(bits(&a[..512]), bits(&b), "m1: rows 0..511 of 513 != 512-row call");
    let a = batched(&gpu, &dw, dx.as_ptr(), 7, 513, ncols);
    let b = batched(&gpu, &dw512, dx.as_ptr(), 7, 512, ncols);
    for t in 0..7 {
        assert_eq!(bits(&a[t * 513..t * 513 + 512]), bits(&b[t * 512..(t + 1) * 512]), "batched t={t}: 513 vs 512 rows");
    }
    println!("KD13_INVARIANCE nrows513_vs_512 ok");

    // Batched (t, row) independent of M and of the token position.
    let full = batched(&gpu, &dw512, dx.as_ptr(), 2048, 512, ncols);
    let m7 = batched(&gpu, &dw512, dx.as_ptr(), 7, 512, ncols);
    assert_eq!(bits(&m7), bits(&full[..7 * 512]), "batched m=7 != m=2048 tokens 0..6");
    let off = 1001usize;
    let m7o = batched(&gpu, &dw512, unsafe { dx.as_ptr().add(off * ncols) }, 7, 512, ncols);
    assert_eq!(bits(&m7o), bits(&full[off * 512..(off + 7) * 512]), "batched m=7 at token {off} != m=2048");
    println!("KD13_INVARIANCE m7_vs_m2048 ok (offsets 0, {off})");

    // Dual == two batched calls.
    let w1 = gen_f32(512 * ncols, 0x6B_D132_0003, 0.05);
    let dw1 = upload(&gpu, &w1);
    for &m in &[7usize, 64] {
        let o0 = gpu.alloc::<f32>(m * 512).expect("o0");
        let o1 = gpu.alloc::<f32>(m * 512).expect("o1");
        let rc = unsafe {
            ew::laiath_matvec_f32_batched_dual(dw512.as_ptr(), dw1.as_ptr(), dx.as_ptr(), o0.as_mut_ptr(), o1.as_mut_ptr(), m as i32, 512, ncols as i32)
        };
        assert_eq!(rc, 0, "dual rc m={m}");
        gpu.sync();
        let s0 = batched(&gpu, &dw512, dx.as_ptr(), m, 512, ncols);
        let s1 = batched(&gpu, &dw1, dx.as_ptr(), m, 512, ncols);
        assert_eq!(bits(&d2h(&o0, m * 512)), bits(&s0), "dual half0 != batched m={m}");
        assert_eq!(bits(&d2h(&o1, m * 512)), bits(&s1), "dual half1 != batched m={m}");
    }
    println!("KD13_INVARIANCE dual_vs_batched ok");

    // m = 1 entry vs batched m = 1 (two translation units).
    let mut rows = 0usize;
    let mut equal = true;
    for &(nrows, nc) in &[(513usize, 2560usize), (512, 2561), (17, 2048), (256, 2048)] {
        let wv = gen_f32(nrows * nc, 0x6B_D133_0000 ^ ((nrows as u64) << 16) ^ nc as u64, 0.05);
        let xv = gen_f32(nc, 0x6B_D133_0001 ^ nc as u64, 2.0);
        let (dwv, dxv) = (upload(&gpu, &wv), upload(&gpu, &xv));
        let p = m1(&gpu, &dwv, dxv.as_ptr(), nrows, nc);
        let q = batched(&gpu, &dwv, dxv.as_ptr(), 1, nrows, nc);
        let eq = bits(&p) == bits(&q);
        println!("M1-VS-BATCHED shape nrows={nrows} ncols={nc} bit_equal={}", eq as u8);
        equal &= eq;
        rows += nrows;
    }
    println!("M1-VS-BATCHED bit_equal={} rows={rows}", equal as u8);
    if M1_VS_BATCHED_BASE_BIT_EQUAL {
        assert!(equal, "m=1 entry and batched m=1 were bit-equal at base and differ now");
    }
}

/// Kernel bench at the served shapes (design doc "Bench"); asserts rc only.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn kd13_router_bench() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let ncols = 2560usize;
    // Decode: 513 x 2560, m = 1, 48 weight copies (one per layer, 252 MB > L2).
    let copies: Vec<DeviceBuffer<f32>> = (0..48).map(|l| upload(&gpu, &gen_f32(513 * ncols, 0x6B_D134_0000 ^ l, 0.05))).collect();
    let x = upload(&gpu, &gen_f32(2048 * ncols, 0x6B_D134_1000, 2.0));
    let out = gpu.alloc::<f32>(2048 * 513).expect("out");
    let time = |iters: usize, f: &mut dyn FnMut(usize)| -> f64 {
        for i in 0..8 { f(i); }
        gpu.sync();
        let t = std::time::Instant::now();
        for i in 0..iters { f(i); }
        gpu.sync();
        t.elapsed().as_secs_f64() * 1e6 / iters as f64
    };
    let mut dec = |i: usize| {
        let rc = unsafe { ew::laiath_matvec_f32(copies[i % 48].as_ptr(), x.as_ptr(), out.as_mut_ptr(), 513, ncols as i32) };
        assert_eq!(rc, 0);
    };
    let mut v: Vec<f64> = (0..5).map(|_| time(960, &mut dec)).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let bytes = (513 * ncols * 4) as f64;
    println!("KD13_BENCH entry=m1 nrows=513 ncols={ncols} m=1 us_per_call={:.2} GBps={:.1} x48_ms_per_token={:.3} raw={v:.2?}",
             v[2], bytes / v[2] / 1e3, v[2] * 48.0 / 1e3);
    // Prefill: 512 x 2560, m = 2048 (one rows_chunked chunk).
    for &m in &[2048usize, 512, 64] {
        let mut pre = |i: usize| {
            let rc = unsafe { ew::laiath_matvec_f32_batched(copies[i % 48].as_ptr(), x.as_ptr(), out.as_mut_ptr(), m as i32, 512, ncols as i32) };
            assert_eq!(rc, 0);
        };
        let iters = if m >= 2048 { 48 } else { 240 };
        let mut v: Vec<f64> = (0..5).map(|_| time(iters, &mut pre)).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let flops = 2.0 * (m * 512 * ncols) as f64;
        println!("KD13_BENCH entry=batched nrows=512 ncols={ncols} m={m} us_per_call={:.1} GFLOPS={:.0} raw={v:.1?}",
                 v[2], flops / v[2] / 1e3);
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
