// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP draft LM head, 4-bit coarse pass + exact Q8_0 rescore (sycl/esimd_qwen4moe_draft_head_q4r.cpp):
//! argmax equality against the m = 1 Q8_0 head it replaces (laiath_qwen4moe_lm_head_rows_q8_0, the shipped draft
//! head), the tie rule, run-to-run determinism and a micro-benchmark, on the Qwen4Moe output shape 248320 x 2048.
//!
//! Run (box with a GPU):
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_qwen4moe_draft_head_q4r_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe_draft_head_q4r::laiath_qwen4moe_draft_head_q4r_q8_0;
use laiath_kernels::qwen4moe_lm_head::laiath_qwen4moe_lm_head_rows_q8_0;
use std::time::Instant;

const NROWS: usize = 248320;
const NCOLS: usize = 2048;
const BPR: usize = NCOLS / 32;
const TAU: f32 = 2.0;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}

fn unif(s: &mut u64) -> f32 {
    (lcg(s) >> 40) as f32 / (1u64 << 24) as f32
}

/// Random Q8_0 SOA weight; rows `dup` copy row `dup_src` (equal logits: argmax ties to the lowest index).
fn make_weight(gpu: &GpuDevice, dup_src: usize, dup: &[usize]) -> (DeviceBuffer<u16>, DeviceBuffer<i8>, Vec<i8>) {
    let mut s = 0x6468713472u64;
    let mut sc = vec![0u16; NROWS * BPR];
    for v in sc.iter_mut() {
        *v = half::f16::from_f32(0.002 + unif(&mut s) * 0.01).to_bits();
    }
    let mut va = vec![0i8; NROWS * NCOLS];
    for v in va.iter_mut() {
        *v = (lcg(&mut s) >> 56) as u8 as i8;
    }
    for b in 0..BPR {
        sc[dup_src * BPR + b] = half::f16::from_f32(0.05).to_bits();
    }
    for &r in dup {
        let src: Vec<u16> = sc[dup_src * BPR..(dup_src + 1) * BPR].to_vec();
        sc[r * BPR..(r + 1) * BPR].copy_from_slice(&src);
        let src: Vec<i8> = va[dup_src * NCOLS..(dup_src + 1) * NCOLS].to_vec();
        va[r * NCOLS..(r + 1) * NCOLS].copy_from_slice(&src);
    }
    let d_sc = gpu.alloc::<u16>(sc.len()).unwrap();
    d_sc.copy_from_host(&sc).unwrap();
    let d_va = gpu.alloc::<i8>(va.len()).unwrap();
    d_va.copy_from_host(&va).unwrap();
    let signs = va[dup_src * NCOLS..(dup_src + 1) * NCOLS].to_vec();
    (d_sc, d_va, signs)
}

fn argmax_q8(sc: &DeviceBuffer<u16>, va: &DeviceBuffer<i8>, x: *const f32, out: &DeviceBuffer<i32>) -> i32 {
    let rc = unsafe {
        laiath_qwen4moe_lm_head_rows_q8_0(sc.as_ptr(), va.as_ptr(), x, std::ptr::null_mut(), out.as_mut_ptr(), NROWS as i32, NCOLS as i32, 1)
    };
    assert_eq!(rc, 0);
    let mut a = [0i32; 1];
    out.copy_to_host(&mut a).unwrap();
    a[0]
}

fn argmax_q4r(sc: &DeviceBuffer<u16>, va: &DeviceBuffer<i8>, x: *const f32, out: &DeviceBuffer<i32>, tau: f32) -> i32 {
    let rc = unsafe {
        laiath_qwen4moe_draft_head_q4r_q8_0(sc.as_ptr(), va.as_ptr(), x, out.as_mut_ptr(), NROWS as i32, NCOLS as i32, tau)
    };
    assert_eq!(rc, 0);
    let mut a = [0i32; 1];
    out.copy_to_host(&mut a).unwrap();
    a[0]
}

#[laiath_test_macros::laiath_test(
    wl = "ALL", suite = "Nightly", tier = "T2", status = "active", needs_gpu = "inference",
    model = "model-agnostic", feature = "M3-batching", exe = "none", api = "none", judgment = "deterministic-assert"
)]
#[test]
fn qwen4moe_draft_head_q4r_argmax_equal() {
    let gpu = GpuDevice::init().expect("GPU init");
    let dup_src = 1000;
    let dup = [1000usize + 77_000, 1000 + 150_001, NROWS - 1];
    let (sc, va, signs) = make_weight(&gpu, dup_src, &dup);
    let a_ref = gpu.alloc::<i32>(1).unwrap();
    let a_new = gpu.alloc::<i32>(1).unwrap();
    let xd = gpu.alloc::<f32>(NCOLS).unwrap();
    let n_inputs = 48;
    // tau = inf rescores every row: the result must be the Q8_0 head's exactly (rescore numerics + tie rule).
    // tau = 2 (the shipped default) on this synthetic weight (uniform int8, far flatter / noisier than the real
    // output weight) is reported, not asserted; the real-weight check is LAIATH_Q4M_DRAFT_HEAD_Q4_CHECK=1 e2e.
    for tau in [f32::INFINITY, TAU] {
    let mut s = 0x7861u64;
    let mut mism = 0;
    for i in 0..n_inputs {
        // i = 0: aligned with the strong row (its exact duplicates are the max: tie rule, lowest index 1000);
        // i odd: hidden-state-like noise; i even: noise plus a weak bias towards the strong row (near ties).
        let x: Vec<f32> = (0..NCOLS)
            .map(|c| {
                let u = unif(&mut s) - 0.5;
                match i {
                    0 => u * 0.1 + 0.5 * (signs[c] as f32).signum(),
                    _ if i % 2 == 1 => u * 2.0,
                    _ => u * 2.0 + 0.02 * (signs[c] as f32).signum(),
                }
            })
            .collect();
        xd.copy_from_host(&x).unwrap();
        let r = argmax_q8(&sc, &va, xd.as_ptr(), &a_ref);
        let n = argmax_q4r(&sc, &va, xd.as_ptr(), &a_new, tau);
        if i == 0 {
            assert_eq!(r, dup_src as i32, "reference tie rule");
        }
        if r != n {
            mism += 1;
            println!("DH_Q4R input={i} ref={r} new={n} MISMATCH");
        }
    }
    println!("DH_Q4R argmax inputs={n_inputs} mismatches={mism} tau={tau}");
    if tau.is_infinite() {
        assert_eq!(mism, 0, "q4r draft head (all rows rescored) differs from the Q8_0 head");
    }
    }
    let mut s = 0x7862u64;

    // Run-to-run: the same input 8 times gives the same index.
    let x: Vec<f32> = (0..NCOLS).map(|_| (unif(&mut s) - 0.5) * 2.0).collect();
    xd.copy_from_host(&x).unwrap();
    let first = argmax_q4r(&sc, &va, xd.as_ptr(), &a_new, TAU);
    for _ in 0..7 {
        assert_eq!(argmax_q4r(&sc, &va, xd.as_ptr(), &a_new, TAU), first, "run-to-run");
    }
    println!("DH_Q4R r2r runs=8 argmax={first} (= q8 {})", argmax_q8(&sc, &va, xd.as_ptr(), &a_ref));

    // Micro-benchmark: 200 calls each, one blocking readback at the end (device time per call).
    for (name, q4) in [("q8_0_m1", false), ("q4r", true), ("q8_0_m1", false), ("q4r", true)] {
        let n = 200;
        let t = Instant::now();
        for _ in 0..n {
            let rc = unsafe {
                if q4 {
                    laiath_qwen4moe_draft_head_q4r_q8_0(sc.as_ptr(), va.as_ptr(), xd.as_ptr(), a_new.as_mut_ptr(), NROWS as i32, NCOLS as i32, TAU)
                } else {
                    laiath_qwen4moe_lm_head_rows_q8_0(sc.as_ptr(), va.as_ptr(), xd.as_ptr(), std::ptr::null_mut(), a_ref.as_mut_ptr(), NROWS as i32, NCOLS as i32, 1)
                }
            };
            assert_eq!(rc, 0);
        }
        let mut a = [0i32; 1];
        a_new.copy_to_host(&mut a).unwrap();
        a_ref.copy_to_host(&mut a).unwrap();
        println!("DH_Q4R bench {name} us_per_call={:.1}", t.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
}
