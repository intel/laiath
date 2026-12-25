// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Acceptance test for `laiath_top_k_softmax_batched_smoe` (K=16 SMOE
//! expert-SSD-offload router kernel), n=144 enablement plus n=192/256
//! regression coverage. Cloned from `gpu_top_k_softmax_batched_144_ult.rs`
//! per PR #1411 (closes #1410)
//! Field 10 / Field 12(B).
//!
//! Differences from the sibling K=8 ULT (both mandatory, per the design
//! doc's F1/§Field 9):
//! - K=16, not 8, and there is a third output (`raw_logits`, the un-normalized
//!   top-16 values).
//! - Input logits MUST be guaranteed-distinct per row. This kernel's
//!   `merge(-inf, data[best_c] == best_v)` collapses ALL lanes equal to the
//!   running max within a 32-wide chunk while only recording ONE position via
//!   `fbl` (element_wise_int4.cpp:1569-1575) -- a pre-existing, n-independent,
//!   out-of-scope property. The sibling ULT's 20000-distinct-value generator
//!   would make the m=513 case an ~1-in-3 flake (design doc §10.1 arithmetic),
//!   so this file uses a distinct-value-ladder + per-row-shuffle generator
//!   instead, and asserts distinctness explicitly.

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::GpuDevice;

const N144: usize = 144;
const N192: usize = 192;
const N256: usize = 256;
const K: usize = 16;
const K8: usize = 8;

/// CPU f64 reference: top-16 by value (descending; ties -> smaller index),
/// then softmax over only those 16 survivors. Also returns the 16 raw
/// (un-normalized) values. Generic over `n`.
fn top16_softmax_cpu(logits: &[f32], n: usize) -> (Vec<i32>, Vec<f32>, Vec<f32>) {
    assert_eq!(logits.len(), n);
    let mut idx_v: Vec<(usize, f64)> =
        logits.iter().enumerate().map(|(i, &v)| (i, v as f64)).collect();
    idx_v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    let topk: Vec<(usize, f64)> = idx_v.into_iter().take(K).collect();

    let max_v = topk[0].1;
    let exps: Vec<f64> = topk.iter().map(|&(_, v)| (v - max_v).exp()).collect();
    let sum: f64 = exps.iter().sum();
    let indices: Vec<i32> = topk.iter().map(|&(i, _)| i as i32).collect();
    let weights: Vec<f32> = exps.iter().map(|&e| (e / sum) as f32).collect();
    let raw: Vec<f32> = topk.iter().map(|&(_, v)| v as f32).collect();
    (indices, weights, raw)
}

/// xorshift64 PRNG, matching the family's generator shape.
struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

/// Guaranteed-distinct-per-row logits (design doc §10.1 mandatory deviation
/// from the shared family `gen_logits`). Builds a fixed distinct value ladder
/// spanning `[-10, 10)` and Fisher-Yates-shuffles its positions independently
/// per row with a fixed seed derived from `seed`/`row`. Asserts distinctness
/// of each generated row before returning (defense against a future
/// accidental regression to a lossy generator).
fn gen_logits_distinct(m: usize, n: usize, seed: u64) -> Vec<f32> {
    let ladder: Vec<f32> = (0..n).map(|i| -10.0 + i as f32 * (20.0 / n as f32)).collect();

    let mut out = vec![0f32; m * n];
    for row in 0..m {
        let mut vals = ladder.clone();
        let mut rng = XorShift64(seed ^ (row as u64).wrapping_mul(0x9E3779B97F4A7C15) | 1);
        // Fisher-Yates shuffle.
        for i in (1..n).rev() {
            let j = (rng.next() as usize) % (i + 1);
            vals.swap(i, j);
        }

        // Assert full distinctness within this row (guards the generator
        // itself against a future accidental change).
        let mut seen = std::collections::HashSet::new();
        for &v in &vals {
            assert!(
                seen.insert(v.to_bits()),
                "row {row}: generator produced a duplicate value {v} -- \
                 distinct-value invariant violated"
            );
        }

        out[row * n..(row + 1) * n].copy_from_slice(&vals);
    }
    out
}

/// Shared assertion block for the K=16 SMOE kernel: OOB/padding-leak check,
/// distinctness, rank-by-value, raw_logits-is-a-copy check, weight tolerance,
/// and the softmax-over-16 (not 8) normalization sanity check.
fn assert_row_matches(
    row: usize,
    n: usize,
    row_logits: &[f32],
    out_idx: &[i32],
    out_w: &[f32],
    out_raw: &[f32],
    ref_idx: &[i32],
    ref_w: &[f32],
    ref_raw: &[f32],
) {
    let mut seen = std::collections::HashSet::new();
    let mut w_sum = 0.0f64;
    for j in 0..K {
        let gi = out_idx[j];
        assert!(
            (gi as usize) < n,
            "row {row} rank j={j}: index {gi} out of range [0,{n}) -- OOB/padding leak"
        );
        assert!(seen.insert(gi), "row {row} rank j={j}: duplicate index {gi}");
        assert_eq!(
            row_logits[gi as usize], row_logits[ref_idx[j] as usize],
            "row {row} rank j={j}: got idx={gi} (logit={}) but rank-{j} logit should be {}",
            row_logits[gi as usize], row_logits[ref_idx[j] as usize]
        );
        assert_eq!(
            out_raw[j], row_logits[gi as usize],
            "row {row} rank j={j}: raw_logits[{j}]={} is not a copy of logits[{gi}]={}",
            out_raw[j], row_logits[gi as usize]
        );
        let abs = (out_w[j] - ref_w[j]).abs();
        assert!(
            abs < 1e-5,
            "row {row} weight mismatch at j={j}: got={} want={} (abs={abs})",
            out_w[j], ref_w[j]
        );
        assert_eq!(
            ref_raw[j], row_logits[ref_idx[j] as usize],
            "row {row} rank j={j}: golden raw value inconsistent with golden index"
        );
        w_sum += out_w[j] as f64;
    }
    assert!(
        (w_sum - 1.0).abs() < 1e-5,
        "row {row}: sum of 16 weights = {w_sum}, expected ~1.0 -- \
         this pins softmax-over-16, not softmax-over-8"
    );
}

/// Run one SMOE kernel case with distinct-valued logits and compare against
/// the CPU f64 golden (§10.1).
fn run_case(n: usize, m: usize, seed: u64) {
    let gpu = GpuDevice::init().expect("GPU init");

    let logits_host = gen_logits_distinct(m, n, seed);

    let logits = gpu.alloc::<f32>(m * n).expect("alloc logits");
    let indices = gpu.alloc::<i32>(m * K).expect("alloc indices");
    let weights = gpu.alloc::<f32>(m * K).expect("alloc weights");
    let raw_logits = gpu.alloc::<f32>(m * K).expect("alloc raw_logits");
    logits.copy_from_host(&logits_host).expect("h2d");

    let rc = unsafe {
        ew::laiath_top_k_softmax_batched_smoe(
            logits.as_ptr(),
            indices.as_mut_ptr(),
            weights.as_mut_ptr(),
            raw_logits.as_mut_ptr(),
            m as i32,
            n as i32,
        )
    };
    assert_eq!(rc, 0, "rc={rc} for n={n} m={m}");
    gpu.sync();

    let mut out_idx = vec![0i32; m * K];
    let mut out_w = vec![0.0f32; m * K];
    let mut out_raw = vec![0.0f32; m * K];
    indices.copy_to_host(&mut out_idx).expect("d2h idx");
    weights.copy_to_host(&mut out_w).expect("d2h w");
    raw_logits.copy_to_host(&mut out_raw).expect("d2h raw");

    for row in 0..m {
        let row_logits = &logits_host[row * n..(row + 1) * n];
        let (ref_idx, ref_w, ref_raw) = top16_softmax_cpu(row_logits, n);
        assert_row_matches(
            row,
            n,
            row_logits,
            &out_idx[row * K..(row + 1) * K],
            &out_w[row * K..(row + 1) * K],
            &out_raw[row * K..(row + 1) * K],
            &ref_idx,
            &ref_w,
            &ref_raw,
        );
    }
}

// ---------------------------------------------------------------------------
// §10.3 shape / case table, n=144.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="smoe-substitution", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoe144_m1() {
    run_case(N144, 1, 0x5A0F_0E ^ 1);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="smoe-substitution", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoe144_m2() {
    run_case(N144, 2, 0x5A0F_0E ^ 2);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="smoe-substitution", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoe144_m8() {
    run_case(N144, 8, 0x5A0F_0E ^ 8);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="smoe-substitution", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoe144_m81() {
    run_case(N144, 81, 0x5A0F_0E ^ 81);
}

/// Large prefill chunk; exercises the last row's padded-tail read (the
/// §Field 8 OOB hardening site).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="smoe-substitution", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoe144_m513() {
    run_case(N144, 513, 0x5A0F_0E ^ 513);
}

/// DISCRIMINATING CASE -- mandatory (design doc §10.3). Place the 16 largest
/// values at indices [128, 144), entirely inside the half-padded chunk 4
/// (chunks: 0-3 full real, chunk 4 = 128..159 with 16 real + 16 -inf, chunks
/// 5-7 fully -inf). Passes with the fixed NC=8; fails under a *floor*-derived
/// `NC = n/32 = 4` (which drops chunk 4 -- indices 128..143 -- entirely) or a
/// mis-signed `idx < n` guard. Does NOT (and structurally cannot) catch a
/// *ceil*-derived `NC = ceil(n/32) = 5`: that variant still -inf-fills chunks
/// 5-7, which can never win under the kernel's strict `cm > best_v`
/// selection, so it is output-identical to NC=8 and unobservable by any
/// black-box test -- it is rejected on compile-time/GRF-residency grounds
/// instead (see the design doc's R2).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="smoe-substitution", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoe144_top16_in_tail() {
    let gpu = GpuDevice::init().expect("GPU init");
    let m = 4usize;

    // Base logits: distinct values well below the tail spike.
    let mut logits_host = gen_logits_distinct(m, N144, 0xBEEF_144);
    for row in logits_host.chunks_mut(N144) {
        for v in row.iter_mut() {
            *v = v.min(1.0); // clamp base range well under the spike values
        }
        // Place 16 strictly-descending large, distinct values at [128, 144).
        for (j, idx) in (128..144).enumerate() {
            row[idx] = 100.0 + (16 - j) as f32; // 116, 115, ..., 101 descending
        }
    }

    let logits = gpu.alloc::<f32>(m * N144).expect("alloc logits");
    let indices = gpu.alloc::<i32>(m * K).expect("alloc indices");
    let weights = gpu.alloc::<f32>(m * K).expect("alloc weights");
    let raw_logits = gpu.alloc::<f32>(m * K).expect("alloc raw_logits");
    logits.copy_from_host(&logits_host).expect("h2d");

    let rc = unsafe {
        ew::laiath_top_k_softmax_batched_smoe(
            logits.as_ptr(),
            indices.as_mut_ptr(),
            weights.as_mut_ptr(),
            raw_logits.as_mut_ptr(),
            m as i32,
            N144 as i32,
        )
    };
    assert_eq!(rc, 0, "rc={rc}");
    gpu.sync();

    let mut out_idx = vec![0i32; m * K];
    let mut out_w = vec![0.0f32; m * K];
    let mut out_raw = vec![0.0f32; m * K];
    indices.copy_to_host(&mut out_idx).expect("d2h idx");
    weights.copy_to_host(&mut out_w).expect("d2h w");
    raw_logits.copy_to_host(&mut out_raw).expect("d2h raw");

    for row in 0..m {
        let row_logits = &logits_host[row * N144..(row + 1) * N144];
        let (ref_idx, ref_w, ref_raw) = top16_softmax_cpu(row_logits, N144);
        // Sanity: the golden itself must have picked all 16 winners from the
        // tail span [128,144) -- otherwise the case is mis-constructed.
        assert!(
            ref_idx.iter().all(|&i| (128..144).contains(&(i as usize))),
            "row {row}: golden reference did not select the tail span -- case mis-constructed"
        );
        assert_row_matches(
            row,
            N144,
            row_logits,
            &out_idx[row * K..(row + 1) * K],
            &out_w[row * K..(row + 1) * K],
            &out_raw[row * K..(row + 1) * K],
            &ref_idx,
            &ref_w,
            &ref_raw,
        );
    }
}

/// 8 of the 16 winners at [136,144) (real, in the half-padded chunk 4) and 8
/// at [0,8) (chunk 0) -- pins that a half-padded chunk contributes its real
/// lanes AND that its -inf lanes never win.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="smoe-substitution", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoe144_top16_straddle() {
    let gpu = GpuDevice::init().expect("GPU init");
    let m = 4usize;

    let mut logits_host = gen_logits_distinct(m, N144, 0xFACE_144);
    for row in logits_host.chunks_mut(N144) {
        for v in row.iter_mut() {
            *v = v.min(1.0);
        }
        // 8 large distinct values in chunk 4's real span [136, 144).
        for (j, idx) in (136..144).enumerate() {
            row[idx] = 100.0 + (16 - j) as f32; // 116..109 descending
        }
        // 8 large distinct values in chunk 0's span [0, 8).
        for (j, idx) in (0..8).enumerate() {
            row[idx] = 100.0 + (8 - j) as f32; // 108..101 descending
        }
    }

    let logits = gpu.alloc::<f32>(m * N144).expect("alloc logits");
    let indices = gpu.alloc::<i32>(m * K).expect("alloc indices");
    let weights = gpu.alloc::<f32>(m * K).expect("alloc weights");
    let raw_logits = gpu.alloc::<f32>(m * K).expect("alloc raw_logits");
    logits.copy_from_host(&logits_host).expect("h2d");

    let rc = unsafe {
        ew::laiath_top_k_softmax_batched_smoe(
            logits.as_ptr(),
            indices.as_mut_ptr(),
            weights.as_mut_ptr(),
            raw_logits.as_mut_ptr(),
            m as i32,
            N144 as i32,
        )
    };
    assert_eq!(rc, 0, "rc={rc}");
    gpu.sync();

    let mut out_idx = vec![0i32; m * K];
    let mut out_w = vec![0.0f32; m * K];
    let mut out_raw = vec![0.0f32; m * K];
    indices.copy_to_host(&mut out_idx).expect("d2h idx");
    weights.copy_to_host(&mut out_w).expect("d2h w");
    raw_logits.copy_to_host(&mut out_raw).expect("d2h raw");

    for row in 0..m {
        let row_logits = &logits_host[row * N144..(row + 1) * N144];
        let (ref_idx, ref_w, ref_raw) = top16_softmax_cpu(row_logits, N144);
        // Sanity: the golden must have picked exactly the two spans.
        let expected: std::collections::HashSet<usize> =
            (0..8).chain(136..144).collect();
        assert!(
            ref_idx.iter().all(|&i| expected.contains(&(i as usize))),
            "row {row}: golden reference did not select the two straddle spans -- \
             case mis-constructed"
        );
        assert_row_matches(
            row,
            N144,
            row_logits,
            &out_idx[row * K..(row + 1) * K],
            &out_w[row * K..(row + 1) * K],
            &out_raw[row * K..(row + 1) * K],
            &ref_idx,
            &ref_w,
            &ref_raw,
        );
    }
}

// ---------------------------------------------------------------------------
// §10.3 `smoe192_regression` / `smoe256_regression` -- no test of any kind
// existed for this kernel at any width before this change; these are new
// coverage for widths that ship in production today.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="smoe-substitution", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoe192_regression_m1() {
    run_case(N192, 1, 0x5A0F_0E ^ (1 + 0x192));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="smoe-substitution", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoe192_regression_m8() {
    run_case(N192, 8, 0x5A0F_0E ^ (8 + 0x192));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="smoe-substitution", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoe192_regression_m81() {
    run_case(N192, 81, 0x5A0F_0E ^ (81 + 0x192));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="smoe-substitution", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoe256_regression_m1() {
    run_case(N256, 1, 0x5A0F_0E ^ (1 + 0x256));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="smoe-substitution", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoe256_regression_m8() {
    run_case(N256, 8, 0x5A0F_0E ^ (8 + 0x256));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="smoe-substitution", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoe256_regression_m81() {
    run_case(N256, 81, 0x5A0F_0E ^ (81 + 0x256));
}

// ---------------------------------------------------------------------------
// §10.3 `smoe_reject_shapes` -- allowlist stays closed for n not in
// {144,192,256}, and, critically, n=320 (>256=NC*CS) must stay a hard reject,
// not a silent truncation.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="smoe-substitution", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoe_reject_shapes() {
    let gpu = GpuDevice::init().expect("GPU init");
    let m = 1usize;

    for &n in &[128usize, 320] {
        let logits_host = gen_logits_distinct(m, n, 0x5A0F_0E ^ (n as u64));
        let logits = gpu.alloc::<f32>(m * n).expect("alloc logits");
        let indices = gpu.alloc::<i32>(m * K).expect("alloc indices");
        let weights = gpu.alloc::<f32>(m * K).expect("alloc weights");
        let raw_logits = gpu.alloc::<f32>(m * K).expect("alloc raw_logits");
        logits.copy_from_host(&logits_host).expect("h2d");

        let rc = unsafe {
            ew::laiath_top_k_softmax_batched_smoe(
                logits.as_ptr(),
                indices.as_mut_ptr(),
                weights.as_mut_ptr(),
                raw_logits.as_mut_ptr(),
                m as i32,
                n as i32,
            )
        };
        assert_ne!(
            rc, 0,
            "n={n} should be rejected (rc != 0), got rc=0 -- allowlist opened too wide \
             or (for n=320>256=NC*CS) a silent-truncation regression"
        );
    }
}

// ---------------------------------------------------------------------------
// §10.2 differential golden -- the SMOE kernel's top-8 (of its top-16) must
// value-rank-agree with the n=144-enabled top-8 kernel's own top-8, for
// byte-identical input. Weights are NOT comparable (16-way vs 8-way softmax);
// only indices (by value-rank) are asserted.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="smoe-substitution", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoe144_vs_top8_kernel_differential() {
    let gpu = GpuDevice::init().expect("GPU init");
    let m = 8usize;
    let logits_host = gen_logits_distinct(m, N144, 0xD1FF_144);

    let logits = gpu.alloc::<f32>(m * N144).expect("alloc logits");

    // SMOE kernel (K=16).
    let smoe_idx = gpu.alloc::<i32>(m * K).expect("alloc smoe indices");
    let smoe_w = gpu.alloc::<f32>(m * K).expect("alloc smoe weights");
    let smoe_raw = gpu.alloc::<f32>(m * K).expect("alloc smoe raw");
    logits.copy_from_host(&logits_host).expect("h2d logits");

    let rc = unsafe {
        ew::laiath_top_k_softmax_batched_smoe(
            logits.as_ptr(),
            smoe_idx.as_mut_ptr(),
            smoe_w.as_mut_ptr(),
            smoe_raw.as_mut_ptr(),
            m as i32,
            N144 as i32,
        )
    };
    assert_eq!(rc, 0, "smoe rc={rc}");
    gpu.sync();

    let mut out_smoe_idx = vec![0i32; m * K];
    smoe_idx.copy_to_host(&mut out_smoe_idx).expect("d2h smoe idx");

    // Top-8 kernel (K=8), byte-identical logits.
    let top8_idx = gpu.alloc::<i32>(m * K8).expect("alloc top8 indices");
    let top8_w = gpu.alloc::<f32>(m * K8).expect("alloc top8 weights");

    let rc = unsafe {
        ew::laiath_top_k_softmax_batched(
            logits.as_ptr(),
            top8_idx.as_mut_ptr(),
            top8_w.as_mut_ptr(),
            m as i32,
            N144 as i32,
            K8 as i32,
        )
    };
    assert_eq!(rc, 0, "top8 rc={rc}");
    gpu.sync();

    let mut out_top8_idx = vec![0i32; m * K8];
    top8_idx.copy_to_host(&mut out_top8_idx).expect("d2h top8 idx");

    for row in 0..m {
        let row_logits = &logits_host[row * N144..(row + 1) * N144];
        let smoe_row = &out_smoe_idx[row * K..(row + 1) * K];
        let top8_row = &out_top8_idx[row * K8..(row + 1) * K8];

        for j in 0..K8 {
            let smoe_val = row_logits[smoe_row[j] as usize];
            let top8_val = row_logits[top8_row[j] as usize];
            assert_eq!(
                smoe_val, top8_val,
                "row {row} rank j={j}: SMOE's first-8-of-16 value {smoe_val} \
                 disagrees with top-8 kernel's rank-{j} value {top8_val}"
            );
        }
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
