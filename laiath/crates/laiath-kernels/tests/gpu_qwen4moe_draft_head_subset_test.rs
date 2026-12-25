// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP draft LM head over a vocabulary subset (sycl/esimd_qwen4moe_draft_head_subset.cpp, K-M11):
//! the subset argmax equals the argmax of the full-head logits (`laiath_qwen4moe_lm_head_rows_q8_0`, m = 1) with
//! every row outside [0, n_lo) U [hi_lo, nrows) removed (lowest index of the maximum), bad arguments return -4,
//! and a micro-benchmark of the subset against the full head.
//!
//! Shape = the Qwen4Moe output weight: 248320 x 2048 Q8_0 (540 MB); hi_lo = 248044 (the 276 control / unused
//! tokens of the Qwen4 tokenizer).
//!
//! Run (box with a GPU):
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_qwen4moe_draft_head_subset_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::qwen4moe_lm_head::{laiath_qwen4moe_draft_head_subset_q8_0, laiath_qwen4moe_lm_head_rows_q8_0};
use std::time::Instant;

const NROWS: usize = 248320;
const NCOLS: usize = 2048;
const BPR: usize = NCOLS / 32;
const HI_LO: usize = 248044;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}

/// Host reference: lowest index of the maximum over the subset rows of the full logits (strict `>` scan from
/// (-inf, 0), NaN never taken), the laiath_argmax_f32 rule.
fn subset_argmax(l: &[f32], n_lo: usize, hi_lo: usize) -> i32 {
    let (mut bv, mut bi) = (f32::NEG_INFINITY, 0usize);
    for i in (0..n_lo).chain(hi_lo..l.len()) {
        if l[i] > bv {
            bv = l[i];
            bi = i;
        }
    }
    bi as i32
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
fn qwen4moe_draft_head_subset_equals_full_head_restricted() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x4b4d3131u64;
    let mut sc = vec![0u16; NROWS * BPR];
    for v in sc.iter_mut() {
        let d = 0.002f32 + ((lcg(&mut s) >> 40) as f32 / (1u64 << 24) as f32) * 0.01;
        *v = half::f16::from_f32(d).to_bits();
    }
    let mut va = vec![0i8; NROWS * NCOLS];
    for v in va.iter_mut() {
        *v = (lcg(&mut s) >> 56) as u8 as i8;
    }
    // Strong row 70000 (in the gap for n_lo <= 70000) with exact copies at 65535 (last low row of n_lo = 65536),
    // 248050 (tail) and 100 (low): the tie rule and the gap exclusion are both visible in the expected index.
    let src = 70000usize;
    for b in 0..BPR {
        sc[src * BPR + b] = half::f16::from_f32(0.05).to_bits();
    }
    for &r in &[65535usize, 248050, 100] {
        let v: Vec<u16> = sc[src * BPR..(src + 1) * BPR].to_vec();
        sc[r * BPR..(r + 1) * BPR].copy_from_slice(&v);
        let v: Vec<i8> = va[src * NCOLS..(src + 1) * NCOLS].to_vec();
        va[r * NCOLS..(r + 1) * NCOLS].copy_from_slice(&v);
    }
    let d_sc = gpu.alloc::<u16>(sc.len()).unwrap();
    d_sc.copy_from_host(&sc).unwrap();
    let d_va = gpu.alloc::<i8>(va.len()).unwrap();
    d_va.copy_from_host(&va).unwrap();
    let logits = gpu.alloc::<f32>(NROWS).unwrap();
    let am = gpu.alloc::<i32>(1).unwrap();
    let x = gpu.alloc::<f32>(NCOLS).unwrap();

    // x0 aligned with the strong row, x1 / x2 noise.
    for xi in 0..3usize {
        let xh: Vec<f32> = (0..NCOLS)
            .map(|i| {
                let u = (lcg(&mut s) >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                if xi == 0 { u * 0.1 + 0.5 * (va[src * NCOLS + i] as f32).signum() } else { u * 2.0 }
            })
            .collect();
        x.copy_from_host(&xh).unwrap();
        let rc = unsafe {
            laiath_qwen4moe_lm_head_rows_q8_0(d_sc.as_ptr(), d_va.as_ptr(), x.as_ptr(), logits.as_mut_ptr(),
                am.as_mut_ptr(), NROWS as i32, NCOLS as i32, 1)
        };
        assert_eq!(rc, 0);
        gpu.sync();
        let mut full = vec![0f32; NROWS];
        logits.copy_to_host(&mut full).unwrap();
        // (n_lo, hi_lo): shipped default, tail-only gap of one row, odd sizes (partial work-items in both ranges),
        // no tail, contiguous (= full head), tiny low range.
        for &(n_lo, hi_lo) in &[(65536usize, HI_LO), (32768, HI_LO), (65537, 248043), (65531, NROWS - 3),
                                (65536, NROWS), (NROWS, NROWS), (1, HI_LO), (100, HI_LO), (101, HI_LO)] {
            am.copy_from_host(&[-1i32]).unwrap();
            let rc = unsafe {
                laiath_qwen4moe_draft_head_subset_q8_0(d_sc.as_ptr(), d_va.as_ptr(), x.as_ptr(), am.as_mut_ptr(),
                    NROWS as i32, NCOLS as i32, n_lo as i32, hi_lo as i32)
            };
            assert_eq!(rc, 0, "[x{xi} {n_lo},{hi_lo}] rc={rc}");
            gpu.sync();
            let mut a = [0i32; 1];
            am.copy_to_host(&mut a).unwrap();
            let want = subset_argmax(&full, n_lo, hi_lo);
            assert_eq!(a[0], want, "[x{xi} n_lo={n_lo} hi_lo={hi_lo}] subset argmax {} != restricted full {want}", a[0]);
            if xi == 0 {
                let exp = if n_lo > 100 { 100 } else if n_lo == NROWS { 100 } else if hi_lo <= 248050 { 248050 } else { want };
                assert_eq!(a[0], exp as i32, "[x0 n_lo={n_lo} hi_lo={hi_lo}] tie/gap fixture");
            }
            println!("SUBSET x{xi} n_lo={n_lo} hi_lo={hi_lo} argmax={} (= restricted full head)", a[0]);
        }
    }

    // Bad arguments: -4 without launching.
    let bad = |n_lo: i32, hi_lo: i32, ncols: i32, off: usize| unsafe {
        laiath_qwen4moe_draft_head_subset_q8_0(d_sc.as_ptr(), d_va.as_ptr(), x.as_ptr().add(off), am.as_mut_ptr(),
            NROWS as i32, ncols, n_lo, hi_lo)
    };
    assert_eq!(bad(0, HI_LO as i32, NCOLS as i32, 0), -4);
    assert_eq!(bad(70000, 60000, NCOLS as i32, 0), -4);
    assert_eq!(bad(1000, NROWS as i32 + 1, NCOLS as i32, 0), -4);
    assert_eq!(bad(1000, HI_LO as i32, 2000, 0), -4);
    assert_eq!(bad(1000, HI_LO as i32, NCOLS as i32, 1), -4);

    // Micro-benchmark: full head (m = 1, no logits) vs subsets.
    let iters = 20;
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
    let full_us = time(&|| unsafe {
        laiath_qwen4moe_lm_head_rows_q8_0(d_sc.as_ptr(), d_va.as_ptr(), x.as_ptr(), std::ptr::null_mut(),
            am.as_mut_ptr(), NROWS as i32, NCOLS as i32, 1);
    });
    let gbs = |rows: usize, us: f64| (rows * (NCOLS + 2 * BPR)) as f64 / us / 1e3;
    println!("BENCH full rows={NROWS} {full_us:.1} us {:.1} GB/s", gbs(NROWS, full_us));
    for &n_lo in &[16384usize, 32768, 49152, 65536, 98304] {
        let us = time(&|| unsafe {
            laiath_qwen4moe_draft_head_subset_q8_0(d_sc.as_ptr(), d_va.as_ptr(), x.as_ptr(), am.as_mut_ptr(),
                NROWS as i32, NCOLS as i32, n_lo as i32, HI_LO as i32);
        });
        let rows = n_lo + NROWS - HI_LO;
        println!("BENCH subset n_lo={n_lo} rows={rows} {us:.1} us {:.1} GB/s (x{:.2} vs full)", gbs(rows, us), full_us / us);
    }
}
