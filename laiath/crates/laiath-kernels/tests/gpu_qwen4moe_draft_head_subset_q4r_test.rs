// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP draft LM head over the vocabulary subset with the 4-bit pre-pass
//! (sycl/esimd_qwen4moe_draft_head_subset.cpp, `laiath_qwen4moe_draft_head_subset_q4r_q8_0`, K-M18): the returned
//! token equals the Q8_0 subset kernel's (`laiath_qwen4moe_draft_head_subset_q8_0`, the shipped K-M11 draft head)
//! on 2000 random hidden rows with every row rescored (tau = inf: rescore numerics, tie rule, range mapping), the
//! tie / gap fixture at the shipped tau, run-to-run determinism of the 2000-row sweep, bad arguments, and a
//! micro-benchmark of both subset heads. At the shipped tau = 2 the synthetic weight (uniform int8, far flatter
//! than the real output weight) is reported, not asserted; the real-weight check is
//! `LAIATH_Q4M_DRAFT_HEAD_Q4_CHECK=1` end to end (every draft call compared with the Q8_0 subset kernel).
//!
//! Shape = the Qwen4Moe output weight: 248320 x 2048 Q8_0; hi_lo = 248044.
//!
//! Run (box with a GPU):
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_qwen4moe_draft_head_subset_q4r_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe_lm_head::{
    draft_subset_q4_len, laiath_qwen4moe_draft_head_subset_q4r_q8_0, laiath_qwen4moe_draft_head_subset_q8_0,
    laiath_qwen4moe_draft_subset_q4_build,
};
use std::time::Instant;

const NROWS: usize = 248320;
const NCOLS: usize = 2048;
const BPR: usize = NCOLS / 32;
const HI_LO: usize = 248044;
const TAU: f32 = 2.0;
const N_RANDOM: usize = 2000;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}

fn unif(s: &mut u64) -> f32 {
    (lcg(s) >> 40) as f32 / (1u64 << 24) as f32
}

struct Shadow {
    q4: DeviceBuffer<u8>,
    d4: DeviceBuffer<u16>,
    n_lo: usize,
    hi_lo: usize,
}

fn shadow(gpu: &GpuDevice, sc: &DeviceBuffer<u16>, va: &DeviceBuffer<i8>, n_lo: usize, hi_lo: usize) -> Shadow {
    let (n4, nd) = draft_subset_q4_len(n_lo + NROWS - hi_lo, NCOLS);
    let s = Shadow { q4: gpu.alloc::<u8>(n4).unwrap(), d4: gpu.alloc::<u16>(nd).unwrap(), n_lo, hi_lo };
    let rc = unsafe {
        laiath_qwen4moe_draft_subset_q4_build(sc.as_ptr(), va.as_ptr(), s.q4.as_mut_ptr(), s.d4.as_mut_ptr(),
            NROWS as i32, NCOLS as i32, n_lo as i32, hi_lo as i32)
    };
    assert_eq!(rc, 0, "shadow build {n_lo},{hi_lo}");
    s
}

fn read1(b: &DeviceBuffer<i32>) -> i32 {
    let mut a = [0i32; 1];
    b.copy_to_host(&mut a).unwrap();
    a[0]
}

fn q8(sc: &DeviceBuffer<u16>, va: &DeviceBuffer<i8>, x: *const f32, am: &DeviceBuffer<i32>, n_lo: usize, hi_lo: usize) -> i32 {
    am.copy_from_host(&[-1i32]).unwrap();
    let rc = unsafe {
        laiath_qwen4moe_draft_head_subset_q8_0(sc.as_ptr(), va.as_ptr(), x, am.as_mut_ptr(), NROWS as i32, NCOLS as i32,
            n_lo as i32, hi_lo as i32)
    };
    assert_eq!(rc, 0);
    read1(am)
}

fn q4r(sc: &DeviceBuffer<u16>, va: &DeviceBuffer<i8>, sh: &Shadow, x: *const f32, am: &DeviceBuffer<i32>, tau: f32) -> i32 {
    am.copy_from_host(&[-1i32]).unwrap();
    let rc = unsafe {
        laiath_qwen4moe_draft_head_subset_q4r_q8_0(sc.as_ptr(), va.as_ptr(), sh.q4.as_ptr(), sh.d4.as_ptr(), x,
            am.as_mut_ptr(), NROWS as i32, NCOLS as i32, sh.n_lo as i32, sh.hi_lo as i32, tau)
    };
    assert_eq!(rc, 0);
    read1(am)
}

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "Nightly",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "qwen4moe-arch",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn qwen4moe_draft_head_subset_q4r_equals_q8_subset() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x4b4d3138u64;
    let mut sc = vec![0u16; NROWS * BPR];
    for v in sc.iter_mut() {
        *v = half::f16::from_f32(0.002 + unif(&mut s) * 0.01).to_bits();
    }
    let mut va = vec![0i8; NROWS * NCOLS];
    for v in va.iter_mut() {
        *v = (lcg(&mut s) >> 56) as u8 as i8;
    }
    // Strong row 70000 (in the gap for n_lo <= 70000) with exact copies at 32767 (last low row of n_lo = 32768),
    // 248050 (tail) and 100 (low): tie rule and gap exclusion are visible in the expected index.
    let src = 70000usize;
    for b in 0..BPR {
        sc[src * BPR + b] = half::f16::from_f32(0.05).to_bits();
    }
    for &r in &[32767usize, 248050, 100] {
        let v: Vec<u16> = sc[src * BPR..(src + 1) * BPR].to_vec();
        sc[r * BPR..(r + 1) * BPR].copy_from_slice(&v);
        let v: Vec<i8> = va[src * NCOLS..(src + 1) * NCOLS].to_vec();
        va[r * NCOLS..(r + 1) * NCOLS].copy_from_slice(&v);
    }
    let d_sc = gpu.alloc::<u16>(sc.len()).unwrap();
    d_sc.copy_from_host(&sc).unwrap();
    let d_va = gpu.alloc::<i8>(va.len()).unwrap();
    d_va.copy_from_host(&va).unwrap();
    let a_ref = gpu.alloc::<i32>(1).unwrap();
    let a_new = gpu.alloc::<i32>(1).unwrap();
    let xd = gpu.alloc::<f32>(NCOLS).unwrap();
    let signs: Vec<f32> = va[src * NCOLS..(src + 1) * NCOLS].iter().map(|&q| (q as f32).signum()).collect();

    // 1. Fixture per subset: aligned x (strong row + copies = max: tie / gap rule) at tau = inf and the shipped tau,
    //    one noise x at tau = inf. (n_lo, hi_lo): K-M18 candidates, odd sizes (partial work-items in both ranges),
    //    tail of 3 rows, tiny low ranges, no tail (= full vocabulary).
    for &(n_lo, hi_lo) in &[(32768usize, HI_LO), (24576, HI_LO), (16384, HI_LO), (65536, HI_LO), (65537, 248043),
                            (32771, NROWS - 3), (1, HI_LO), (101, HI_LO), (NROWS, NROWS)] {
        let sh = shadow(&gpu, &d_sc, &d_va, n_lo, hi_lo);
        for xi in 0..2usize {
            let xh: Vec<f32> = (0..NCOLS)
                .map(|c| {
                    let u = unif(&mut s) - 0.5;
                    if xi == 0 { u * 0.1 + 0.5 * signs[c] } else { u * 2.0 }
                })
                .collect();
            xd.copy_from_host(&xh).unwrap();
            let r = q8(&d_sc, &d_va, xd.as_ptr(), &a_ref, n_lo, hi_lo);
            let n_inf = q4r(&d_sc, &d_va, &sh, xd.as_ptr(), &a_new, f32::INFINITY);
            assert_eq!(n_inf, r, "[x{xi} {n_lo},{hi_lo}] tau=inf q4r {n_inf} != q8 subset {r}");
            if xi == 0 {
                let exp = if n_lo > 100 { 100 } else if hi_lo <= 248050 { 248050 } else { r };
                assert_eq!(r, exp as i32, "[{n_lo},{hi_lo}] tie/gap fixture (q8 subset)");
                let n_tau = q4r(&d_sc, &d_va, &sh, xd.as_ptr(), &a_new, TAU);
                assert_eq!(n_tau, r, "[x0 {n_lo},{hi_lo}] tau={TAU} q4r {n_tau} != q8 subset {r}");
            }
            println!("SUBQ4R fixture x{xi} n_lo={n_lo} hi_lo={hi_lo} q8={r} q4r_inf={n_inf}");
        }
    }

    // 2. 2000 random hidden rows on each K-M18 candidate subset: tau = inf asserted equal; tau = 2 reported.
    //    Rows alternate flat noise / noise with a weak bias towards the strong row (near ties). The sweep runs twice:
    //    the q4r results of the two passes must be identical (R2R x2).
    for &(n_lo, hi_lo) in &[(32768usize, HI_LO), (24576, HI_LO), (16384, HI_LO)] {
        let sh = shadow(&gpu, &d_sc, &d_va, n_lo, hi_lo);
        let mut passes: Vec<Vec<i32>> = Vec::new();
        for pass in 0..2 {
            let mut s = 0x5852_0000u64 + n_lo as u64;
            let (mut mism_inf, mut mism_tau) = (0usize, 0usize);
            let mut got = Vec::with_capacity(2 * N_RANDOM);
            for i in 0..N_RANDOM {
                let xh: Vec<f32> = (0..NCOLS)
                    .map(|c| {
                        let u = unif(&mut s) - 0.5;
                        if i % 2 == 0 { u * 2.0 } else { u * 2.0 + 0.02 * signs[c] }
                    })
                    .collect();
                xd.copy_from_host(&xh).unwrap();
                let r = q8(&d_sc, &d_va, xd.as_ptr(), &a_ref, n_lo, hi_lo);
                let a = q4r(&d_sc, &d_va, &sh, xd.as_ptr(), &a_new, f32::INFINITY);
                let b = q4r(&d_sc, &d_va, &sh, xd.as_ptr(), &a_new, TAU);
                mism_inf += (a != r) as usize;
                mism_tau += (b != r) as usize;
                got.push(a);
                got.push(b);
            }
            println!("SUBQ4R random n_lo={n_lo} pass={pass} rows={N_RANDOM} mismatches_tau_inf={mism_inf} mismatches_tau{TAU}={mism_tau}");
            assert_eq!(mism_inf, 0, "[{n_lo},{hi_lo}] tau=inf q4r differs from the q8 subset kernel");
            passes.push(got);
        }
        assert_eq!(passes[0], passes[1], "[{n_lo},{hi_lo}] q4r 2000-row sweep differs between passes (R2R)");
        println!("SUBQ4R r2r n_lo={n_lo} passes=2 results={} identical", passes[0].len());
    }

    // 3. Bad arguments: -4 without launching.
    let sh = shadow(&gpu, &d_sc, &d_va, 32768, HI_LO);
    let bad = |n_lo: i32, hi_lo: i32, ncols: i32, xoff: usize, q4off: usize| unsafe {
        laiath_qwen4moe_draft_head_subset_q4r_q8_0(d_sc.as_ptr(), d_va.as_ptr(), sh.q4.as_ptr().add(q4off),
            sh.d4.as_ptr(), xd.as_ptr().add(xoff), a_new.as_mut_ptr(), NROWS as i32, ncols, n_lo, hi_lo, TAU)
    };
    assert_eq!(bad(0, HI_LO as i32, NCOLS as i32, 0, 0), -4);
    assert_eq!(bad(70000, 60000, NCOLS as i32, 0, 0), -4);
    assert_eq!(bad(1000, NROWS as i32 + 1, NCOLS as i32, 0, 0), -4);
    assert_eq!(bad(1000, HI_LO as i32, 2000, 0, 0), -4);
    assert_eq!(bad(1000, HI_LO as i32, NCOLS as i32, 1, 0), -4);
    assert_eq!(bad(1000, HI_LO as i32, NCOLS as i32, 0, 1), -4);
    let rc = unsafe {
        laiath_qwen4moe_draft_subset_q4_build(d_sc.as_ptr(), d_va.as_ptr(), std::ptr::null_mut(), sh.d4.as_mut_ptr(),
            NROWS as i32, NCOLS as i32, 32768, HI_LO as i32)
    };
    assert_eq!(rc, -4);

    // 4. Micro-benchmark (device time per call, one sync per batch): Q8_0 subset vs q4r subset.
    let iters = 50;
    let time = |f: &dyn Fn()| {
        for _ in 0..3 {
            f();
        }
        gpu.sync();
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        gpu.sync();
        t.elapsed().as_secs_f64() * 1e6 / iters as f64
    };
    let xh: Vec<f32> = (0..NCOLS).map(|_| (unif(&mut s) - 0.5) * 2.0).collect();
    xd.copy_from_host(&xh).unwrap();
    for &n_lo in &[65536usize, 32768, 24576, 16384] {
        let sh = shadow(&gpu, &d_sc, &d_va, n_lo, HI_LO);
        let q8_us = time(&|| unsafe {
            laiath_qwen4moe_draft_head_subset_q8_0(d_sc.as_ptr(), d_va.as_ptr(), xd.as_ptr(), a_ref.as_mut_ptr(),
                NROWS as i32, NCOLS as i32, n_lo as i32, HI_LO as i32);
        });
        let q4_us = time(&|| unsafe {
            laiath_qwen4moe_draft_head_subset_q4r_q8_0(d_sc.as_ptr(), d_va.as_ptr(), sh.q4.as_ptr(), sh.d4.as_ptr(),
                xd.as_ptr(), a_new.as_mut_ptr(), NROWS as i32, NCOLS as i32, n_lo as i32, HI_LO as i32, TAU);
        });
        println!("SUBQ4R bench n_lo={n_lo} q8_subset_us={q8_us:.1} q4r_subset_us={q4_us:.1} (x{:.2})", q8_us / q4_us);
    }
}
