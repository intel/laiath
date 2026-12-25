// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Acceptance test for the n=144, k=8 path of `laiath_top_k_softmax_batched`
//! (Qwen3.6-35B-A3B-Lite-Pruned-v1 router, 144 routed experts). Cloned from
//! `gpu_top_k_softmax_batched_192_ult.rs` per PR #1411 (closes #1410)
//! Field 10 / Field 12(B).
//!
//! Top-k FIRST (by value, descending, tie-break smaller index), then softmax
//! over only the surviving k logits. n=144 is not a multiple of NT=32
//! (144/32 = 4.5), so the kernel's `ELEM_PER_T` is now `ceil(n/32) = 5` with an
//! index-clamp + insertion-gate on the padding lanes (design doc §Field 4/8);
//! this file's `n144_top8_in_tail` case is the mandatory discriminator that
//! fails under the old `floor(144/32) = 4` behaviour (design doc §10.3/R2).
//!
//! Also carries the n=256 regression cases (§10.3 `n256_regression`), since no
//! n=256 ULT existed before this change, and the §10.2 differential golden
//! against the generic scalar `laiath_top_k_softmax` (the decode-path kernel,
//! which already handles n=144 correctly and must agree with the batched
//! kernel's prefill routing decision).

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::GpuDevice;

const N144: usize = 144;
const N256: usize = 256;
const K: usize = 8;

/// CPU f64 reference: top-K by value (descending; ties -> smaller index),
/// then softmax over only those K survivors. Generic over `n`.
fn top_k_softmax_cpu(logits: &[f32], n: usize) -> (Vec<i32>, Vec<f32>) {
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
    (indices, weights)
}

/// Fixed-seed deterministic pseudo-random logits (xorshift64), identical
/// generator shape to the 192 ULT's `gen_logits`, generalized over `n`.
/// No timestamp/thread seeding (R2R and reproducibility depend on this).
fn gen_logits(m: usize, n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    (0..m * n)
        .map(|_| {
            let bits = next();
            ((bits % 20000) as f32 / 1000.0) - 10.0 // in [-10, 10)
        })
        .collect()
}

/// Shared assertion block: tie-agnostic rank-by-value + distinctness +
/// weight tolerance, mirroring the 192 ULT's checks verbatim (generalized
/// over `n`).
fn assert_row_matches(
    row: usize,
    n: usize,
    row_logits: &[f32],
    out_idx: &[i32],
    out_w: &[f32],
    ref_idx: &[i32],
    ref_w: &[f32],
) {
    let mut seen = std::collections::HashSet::new();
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
        let abs = (out_w[j] - ref_w[j]).abs();
        assert!(
            abs < 1e-5,
            "row {row} weight mismatch at j={j}: got={} want={} (abs={abs})",
            out_w[j], ref_w[j]
        );
    }
}

/// Run one batched-kernel case with random logits and compare against the CPU
/// f64 golden (§10.1).
fn run_case(n: usize, m: usize, seed: u64) {
    let gpu = GpuDevice::init().expect("GPU init");

    let logits_host = gen_logits(m, n, seed);

    let logits = gpu.alloc::<f32>(m * n).expect("alloc logits");
    let indices = gpu.alloc::<i32>(m * K).expect("alloc indices");
    let weights = gpu.alloc::<f32>(m * K).expect("alloc weights");
    logits.copy_from_host(&logits_host).expect("h2d");

    let rc = unsafe {
        ew::laiath_top_k_softmax_batched(
            logits.as_ptr(),
            indices.as_mut_ptr(),
            weights.as_mut_ptr(),
            m as i32,
            n as i32,
            K as i32,
        )
    };
    assert_eq!(rc, 0, "rc={rc} for n={n} m={m}");
    gpu.sync();

    let mut out_idx = vec![0i32; m * K];
    let mut out_w = vec![0.0f32; m * K];
    indices.copy_to_host(&mut out_idx).expect("d2h idx");
    weights.copy_to_host(&mut out_w).expect("d2h w");

    for row in 0..m {
        let row_logits = &logits_host[row * n..(row + 1) * n];
        let (ref_idx, ref_w) = top_k_softmax_cpu(row_logits, n);
        assert_row_matches(
            row,
            n,
            row_logits,
            &out_idx[row * K..(row + 1) * K],
            &out_w[row * K..(row + 1) * K],
            &ref_idx,
            &ref_w,
        );
    }
}

// ---------------------------------------------------------------------------
// §10.3 shape / case table, n=144.
// ---------------------------------------------------------------------------

#[test]
fn top_k_softmax_batched_144_m1() {
    run_case(N144, 1, 0xC0FFEE ^ 1);
}

#[test]
fn top_k_softmax_batched_144_m2() {
    run_case(N144, 2, 0xC0FFEE ^ 2);
}

#[test]
fn top_k_softmax_batched_144_m8() {
    run_case(N144, 8, 0xC0FFEE ^ 8);
}

#[test]
fn top_k_softmax_batched_144_m81() {
    run_case(N144, 81, 0xC0FFEE ^ 81);
}

#[test]
fn top_k_softmax_batched_144_m513() {
    run_case(N144, 513, 0xC0FFEE ^ 513);
}

/// DISCRIMINATING CASE — mandatory (design doc §10.3, R2). All 8 largest
/// logits are placed at indices [128, 144), the tail span the old
/// `ELEM_PER_T = floor(144/32) = 4` would never scan (lanes 0..15 would only
/// own elements at idx = tid + e*32 for e in 0..4, i.e. idx < 128). With the
/// fixed `ceil(144/32) = 5`, lanes 0..15 additionally own idx = tid + 128,
/// which covers exactly [128, 144). Without this case the harness cannot
/// distinguish the fix from the pre-fix bug.
#[test]
fn top_k_softmax_batched_144_top8_in_tail() {
    let gpu = GpuDevice::init().expect("GPU init");
    let m = 4usize;

    // Base logits: modest random values well below the tail spike, so the
    // real top-8 is unambiguously the tail.
    let mut logits_host = gen_logits(m, N144, 0xBEEF_144);
    for row in logits_host.chunks_mut(N144) {
        for v in row.iter_mut() {
            *v = v.min(1.0); // clamp base range well under the spike values
        }
        // Place 8 strictly-descending large values at [128, 144), spaced so
        // there are no accidental ties with each other.
        for (j, idx) in (128..144).step_by(2).enumerate().take(8) {
            row[idx] = 100.0 + (8 - j) as f32; // 108, 107, ..., 101 descending
        }
    }

    let logits = gpu.alloc::<f32>(m * N144).expect("alloc logits");
    let indices = gpu.alloc::<i32>(m * K).expect("alloc indices");
    let weights = gpu.alloc::<f32>(m * K).expect("alloc weights");
    logits.copy_from_host(&logits_host).expect("h2d");

    let rc = unsafe {
        ew::laiath_top_k_softmax_batched(
            logits.as_ptr(),
            indices.as_mut_ptr(),
            weights.as_mut_ptr(),
            m as i32,
            N144 as i32,
            K as i32,
        )
    };
    assert_eq!(rc, 0, "rc={rc}");
    gpu.sync();

    let mut out_idx = vec![0i32; m * K];
    let mut out_w = vec![0.0f32; m * K];
    indices.copy_to_host(&mut out_idx).expect("d2h idx");
    weights.copy_to_host(&mut out_w).expect("d2h w");

    for row in 0..m {
        let row_logits = &logits_host[row * N144..(row + 1) * N144];
        let (ref_idx, ref_w) = top_k_softmax_cpu(row_logits, N144);
        // Sanity: the golden itself must have picked all 8 winners from the
        // tail span [128,144) -- otherwise the case is mis-constructed (R2).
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
            &ref_idx,
            &ref_w,
        );
    }
}

/// Exact-tie handling: all 144 logits equal -> any 8 distinct indices,
/// weights all 1/8 within 1e-5.
#[test]
fn top_k_softmax_batched_144_all_equal() {
    let gpu = GpuDevice::init().expect("GPU init");
    let m = 2usize;
    let logits_host = vec![3.5f32; m * N144];

    let logits = gpu.alloc::<f32>(m * N144).expect("alloc logits");
    let indices = gpu.alloc::<i32>(m * K).expect("alloc indices");
    let weights = gpu.alloc::<f32>(m * K).expect("alloc weights");
    logits.copy_from_host(&logits_host).expect("h2d");

    let rc = unsafe {
        ew::laiath_top_k_softmax_batched(
            logits.as_ptr(),
            indices.as_mut_ptr(),
            weights.as_mut_ptr(),
            m as i32,
            N144 as i32,
            K as i32,
        )
    };
    assert_eq!(rc, 0, "rc={rc}");
    gpu.sync();

    let mut out_idx = vec![0i32; m * K];
    let mut out_w = vec![0.0f32; m * K];
    indices.copy_to_host(&mut out_idx).expect("d2h idx");
    weights.copy_to_host(&mut out_w).expect("d2h w");

    for row in 0..m {
        let mut seen = std::collections::HashSet::new();
        for j in 0..K {
            let gi = out_idx[row * K + j];
            assert!((gi as usize) < N144, "row {row} j={j}: index {gi} OOB");
            assert!(seen.insert(gi), "row {row} j={j}: duplicate index {gi}");
            let w = out_w[row * K + j];
            assert!(
                (w - 1.0 / K as f32).abs() < 1e-5,
                "row {row} j={j}: weight {w} not ~= 1/{K}"
            );
        }
    }
}

/// ~20 duplicated values straddling the rank-8 boundary: distinctness + no
/// padding leak, values not all equal.
#[test]
fn top_k_softmax_batched_144_ties_partial() {
    let gpu = GpuDevice::init().expect("GPU init");
    let m = 4usize;
    let mut logits_host = gen_logits(m, N144, 0xFACE_144);
    for row in logits_host.chunks_mut(N144) {
        // Force ~20 indices straddling the rank-8 boundary to the same value
        // so the top-8 selection must break ties correctly.
        for idx in 4..24 {
            row[idx] = 7.0;
        }
    }

    let logits = gpu.alloc::<f32>(m * N144).expect("alloc logits");
    let indices = gpu.alloc::<i32>(m * K).expect("alloc indices");
    let weights = gpu.alloc::<f32>(m * K).expect("alloc weights");
    logits.copy_from_host(&logits_host).expect("h2d");

    let rc = unsafe {
        ew::laiath_top_k_softmax_batched(
            logits.as_ptr(),
            indices.as_mut_ptr(),
            weights.as_mut_ptr(),
            m as i32,
            N144 as i32,
            K as i32,
        )
    };
    assert_eq!(rc, 0, "rc={rc}");
    gpu.sync();

    let mut out_idx = vec![0i32; m * K];
    let mut out_w = vec![0.0f32; m * K];
    indices.copy_to_host(&mut out_idx).expect("d2h idx");
    weights.copy_to_host(&mut out_w).expect("d2h w");

    for row in 0..m {
        let row_logits = &logits_host[row * N144..(row + 1) * N144];
        let (ref_idx, ref_w) = top_k_softmax_cpu(row_logits, N144);
        assert_row_matches(
            row,
            N144,
            row_logits,
            &out_idx[row * K..(row + 1) * K],
            &out_w[row * K..(row + 1) * K],
            &ref_idx,
            &ref_w,
        );
    }
}

// ---------------------------------------------------------------------------
// §10.3 `n256_regression` -- no n=256 ULT existed prior to this change, so it
// is added here alongside n=144 (the existing n=192 ULT stays unedited as its
// own regression gate, per design doc §12(B)).
// ---------------------------------------------------------------------------

#[test]
fn top_k_softmax_batched_256_m1() {
    run_case(N256, 1, 0xC0FFEE ^ (1 + 0x256));
}

#[test]
fn top_k_softmax_batched_256_m8() {
    run_case(N256, 8, 0xC0FFEE ^ (8 + 0x256));
}

#[test]
fn top_k_softmax_batched_256_m81() {
    run_case(N256, 81, 0xC0FFEE ^ (81 + 0x256));
}

// ---------------------------------------------------------------------------
// §10.2 differential golden -- prefill (batched) vs decode (scalar) must
// agree on routing for the same hidden state, n=144. Feeds byte-identical
// logits to the per-row scalar `laiath_top_k_softmax` (the live decode path
// for n=144, `element_wise.cpp:2199`) and to `laiath_top_k_softmax_batched`
// over the same M rows, and asserts the same value-rank + distinctness +
// weight tolerance.
// ---------------------------------------------------------------------------

#[test]
fn top_k_softmax_batched_vs_scalar_144_differential() {
    let gpu = GpuDevice::init().expect("GPU init");
    let m = 8usize;
    let logits_host = gen_logits(m, N144, 0xD1FF_144);

    // Batched kernel, all M rows in one launch.
    let logits = gpu.alloc::<f32>(m * N144).expect("alloc logits");
    let b_idx = gpu.alloc::<i32>(m * K).expect("alloc batched indices");
    let b_w = gpu.alloc::<f32>(m * K).expect("alloc batched weights");
    logits.copy_from_host(&logits_host).expect("h2d logits");

    let rc = unsafe {
        ew::laiath_top_k_softmax_batched(
            logits.as_ptr(),
            b_idx.as_mut_ptr(),
            b_w.as_mut_ptr(),
            m as i32,
            N144 as i32,
            K as i32,
        )
    };
    assert_eq!(rc, 0, "batched rc={rc}");
    gpu.sync();

    let mut batched_idx = vec![0i32; m * K];
    let mut batched_w = vec![0.0f32; m * K];
    b_idx.copy_to_host(&mut batched_idx).expect("d2h batched idx");
    b_w.copy_to_host(&mut batched_w).expect("d2h batched w");

    // Scalar per-row decode-path kernel, one launch per row, byte-identical
    // input.
    for row in 0..m {
        let row_logits = &logits_host[row * N144..(row + 1) * N144];
        let row_logits_dev = gpu.alloc::<f32>(N144).expect("alloc row logits");
        let s_idx = gpu.alloc::<i32>(K).expect("alloc scalar indices");
        let s_w = gpu.alloc::<f32>(K).expect("alloc scalar weights");
        row_logits_dev.copy_from_host(row_logits).expect("h2d row logits");

        let rc = unsafe {
            ew::laiath_top_k_softmax(
                row_logits_dev.as_ptr(),
                s_idx.as_mut_ptr(),
                s_w.as_mut_ptr(),
                N144 as i32,
                K as i32,
            )
        };
        assert_eq!(rc, 0, "scalar rc={rc} row={row}");
        gpu.sync();

        let mut scalar_idx = vec![0i32; K];
        let mut scalar_w = vec![0.0f32; K];
        s_idx.copy_to_host(&mut scalar_idx).expect("d2h scalar idx");
        s_w.copy_to_host(&mut scalar_w).expect("d2h scalar w");

        // Compare batched-row output against scalar output directly (both
        // are candidate "truths" here; rank-by-value + distinctness avoids
        // asserting a specific tie order between the two kernels' merge
        // strategies).
        let mut seen = std::collections::HashSet::new();
        for j in 0..K {
            let gi = batched_idx[row * K + j];
            assert!((gi as usize) < N144, "row {row} j={j}: batched index {gi} OOB");
            assert!(seen.insert(gi), "row {row} j={j}: duplicate batched index {gi}");
            assert_eq!(
                row_logits[gi as usize], row_logits[scalar_idx[j] as usize],
                "row {row} j={j}: batched/scalar rank-{j} logit mismatch (batched={}, scalar={})",
                row_logits[gi as usize], row_logits[scalar_idx[j] as usize]
            );
            let abs = (batched_w[row * K + j] - scalar_w[j]).abs();
            assert!(
                abs < 1e-5,
                "row {row} j={j}: batched/scalar weight mismatch (batched={}, scalar={}, abs={abs})",
                batched_w[row * K + j], scalar_w[j]
            );
        }
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
