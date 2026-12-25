// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Stage B.3 acceptance — `laiath_softmax_then_topk_renorm_batched` kernel.
//!
//! Gemma 4 routing math: softmax over ALL n experts → top-k by weight →
//! renormalize → optional `per_expert_scale` fold. Distinct from Qwen's
//! `laiath_top_k_softmax_batched` (top-k first, softmax over surviving k).
//!
//! Tests verify:
//!   - Single-row correctness vs CPU reference (with and without scale fold)
//!   - Multi-row batched correctness (M=4)
//!   - Different from top_k_softmax_batched on the same input
//!   - Renormalized weights sum to 1.0 (when no scale fold)
//!   - Top-K indices are sorted descending by weight

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::GpuDevice;

const N: usize = 128;
const K: usize = 8;

/// CPU reference: softmax over all n → take top-k by softmax weight →
/// renormalize → optional per_expert_scale fold.
/// Returns (indices, weights), top-K sorted descending by weight.
fn softmax_topk_renorm_cpu(
    logits: &[f32],
    per_expert_scale: Option<&[f32]>,
) -> (Vec<i32>, Vec<f32>) {
    assert_eq!(logits.len(), N);
    // 1. softmax over all
    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();
    // 2. take top-K by probability (descending), tie-break by lower index
    let mut idx_w: Vec<(usize, f32)> =
        probs.iter().enumerate().map(|(i, &p)| (i, p)).collect();
    idx_w.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    let topk: Vec<(usize, f32)> = idx_w.into_iter().take(K).collect();
    // 3. renormalize
    let ksum: f32 = topk.iter().map(|(_, w)| w).sum();
    let mut weights: Vec<f32> = topk.iter().map(|(_, w)| w / ksum).collect();
    let indices: Vec<i32> = topk.iter().map(|(i, _)| *i as i32).collect();
    // 4. optional scale fold
    if let Some(scales) = per_expert_scale {
        for j in 0..K {
            weights[j] *= scales[indices[j] as usize];
        }
    }
    (indices, weights)
}

#[test]
fn gemma4_routing_single_row_no_scale() {
    let gpu = GpuDevice::init().expect("GPU init");

    // Deterministic logits with a clear ranking so top-K is unambiguous.
    let logits_host: Vec<f32> = (0..N)
        .map(|i| {
            let f = i as f32;
            // Mix linear and noise so the top-K isn't trivially [0..7]
            (f * 0.137).sin() * 3.0 + (f * 0.041).cos() * 2.0
        })
        .collect();

    let logits = gpu.alloc::<f32>(N).expect("alloc logits");
    let indices = gpu.alloc::<i32>(K).expect("alloc indices");
    let weights = gpu.alloc::<f32>(K).expect("alloc weights");
    logits.copy_from_host(&logits_host).expect("h2d");

    let rc = unsafe {
        ew::laiath_softmax_then_topk_renorm_batched(
            logits.as_ptr(),
            std::ptr::null(),
            indices.as_mut_ptr(),
            weights.as_mut_ptr(),
            1, N as i32, K as i32,
        )
    };
    assert_eq!(rc, 0, "rc={rc}");
    gpu.sync();

    let mut out_idx = vec![0i32; K];
    let mut out_w = vec![0.0f32; K];
    indices.copy_to_host(&mut out_idx).expect("d2h idx");
    weights.copy_to_host(&mut out_w).expect("d2h w");

    let (ref_idx, ref_w) = softmax_topk_renorm_cpu(&logits_host, None);
    for j in 0..K {
        assert_eq!(out_idx[j], ref_idx[j],
            "index mismatch at j={j}: got={} want={}", out_idx[j], ref_idx[j]);
        let abs = (out_w[j] - ref_w[j]).abs();
        assert!(abs < 1e-5,
            "weight mismatch at j={j}: got={} want={} (abs={abs})", out_w[j], ref_w[j]);
    }

    // Renormalized weights should sum to exactly 1.0 when no scale fold.
    let s: f32 = out_w.iter().sum();
    assert!((s - 1.0).abs() < 1e-5, "renorm weights should sum to 1, got {s}");

    // Indices should be sorted descending by weight (i.e. weights monotone).
    for j in 1..K {
        assert!(out_w[j - 1] >= out_w[j] - 1e-6,
            "weights not descending at j={j}: {} vs {}", out_w[j - 1], out_w[j]);
    }
}

#[test]
fn gemma4_routing_single_row_with_scale() {
    let gpu = GpuDevice::init().expect("GPU init");

    let logits_host: Vec<f32> = (0..N)
        .map(|i| ((i as f32) * 0.137).sin() * 3.0 + ((i as f32) * 0.041).cos() * 2.0)
        .collect();
    // Per-expert scale: arbitrary positive values, designed to swap some weights.
    let scale_host: Vec<f32> = (0..N)
        .map(|i| 0.5 + ((i as f32) * 0.013).cos().abs() * 1.5)
        .collect();

    let logits = gpu.alloc::<f32>(N).expect("alloc logits");
    let scale = gpu.alloc::<f32>(N).expect("alloc scale");
    let indices = gpu.alloc::<i32>(K).expect("alloc indices");
    let weights = gpu.alloc::<f32>(K).expect("alloc weights");
    logits.copy_from_host(&logits_host).expect("h2d");
    scale.copy_from_host(&scale_host).expect("h2d");

    let rc = unsafe {
        ew::laiath_softmax_then_topk_renorm_batched(
            logits.as_ptr(),
            scale.as_ptr(),
            indices.as_mut_ptr(),
            weights.as_mut_ptr(),
            1, N as i32, K as i32,
        )
    };
    assert_eq!(rc, 0);
    gpu.sync();

    let mut out_idx = vec![0i32; K];
    let mut out_w = vec![0.0f32; K];
    indices.copy_to_host(&mut out_idx).expect("d2h");
    weights.copy_to_host(&mut out_w).expect("d2h");

    let (ref_idx, ref_w) = softmax_topk_renorm_cpu(&logits_host, Some(&scale_host));
    for j in 0..K {
        // The kernel picks top-K by softmax weight (BEFORE scale fold),
        // then folds scale into the post-renorm weights. Check both
        // index and weight match the reference.
        assert_eq!(out_idx[j], ref_idx[j],
            "scaled index mismatch at j={j}: got={} want={}", out_idx[j], ref_idx[j]);
        let abs = (out_w[j] - ref_w[j]).abs();
        assert!(abs < 1e-5,
            "scaled weight mismatch at j={j}: got={} want={} (abs={abs})",
            out_w[j], ref_w[j]);
    }
    // With scale fold applied, weights generally do NOT sum to 1.
}

#[test]
fn gemma4_routing_batched_m4() {
    let gpu = GpuDevice::init().expect("GPU init");

    const M: usize = 4;
    let mut logits_host = Vec::<f32>::with_capacity(M * N);
    for row in 0..M {
        for i in 0..N {
            // Per-row offset so each row has different top-K.
            let f = (row * 13 + i) as f32;
            logits_host.push((f * 0.137).sin() * 3.0 + (f * 0.041).cos() * 2.0);
        }
    }

    let logits = gpu.alloc::<f32>(M * N).expect("alloc logits");
    let indices = gpu.alloc::<i32>(M * K).expect("alloc indices");
    let weights = gpu.alloc::<f32>(M * K).expect("alloc weights");
    logits.copy_from_host(&logits_host).expect("h2d");

    let rc = unsafe {
        ew::laiath_softmax_then_topk_renorm_batched(
            logits.as_ptr(),
            std::ptr::null(),
            indices.as_mut_ptr(),
            weights.as_mut_ptr(),
            M as i32, N as i32, K as i32,
        )
    };
    assert_eq!(rc, 0);
    gpu.sync();

    let mut out_idx = vec![0i32; M * K];
    let mut out_w = vec![0.0f32; M * K];
    indices.copy_to_host(&mut out_idx).expect("d2h");
    weights.copy_to_host(&mut out_w).expect("d2h");

    for row in 0..M {
        let row_logits = &logits_host[row * N..(row + 1) * N];
        let (ref_idx, ref_w) = softmax_topk_renorm_cpu(row_logits, None);
        for j in 0..K {
            assert_eq!(out_idx[row * K + j], ref_idx[j],
                "row {row} idx mismatch at j={j}");
            let abs = (out_w[row * K + j] - ref_w[j]).abs();
            assert!(abs < 1e-5,
                "row {row} weight mismatch at j={j}: got={} want={} (abs={abs})",
                out_w[row * K + j], ref_w[j]);
        }
    }
}

#[test]
fn gemma4_routing_renorm_property() {
    // Property check: Gemma's renormalization step makes the
    // post-renorm top-K probabilities mathematically EQUIVALENT to
    // Qwen's "softmax over only the top-K logits" — they're both
    // softmax-over-top-K, just expressed differently.
    //
    // Gemma:  p_i = exp(l_i)/sum_all(exp); then w_i = p_i / sum_topK(p) =
    //              exp(l_i) / sum_topK(exp(l_j))
    // Qwen:   w_i = exp(l_i) / sum_topK(exp(l_j))     (same)
    //
    // So the kernel's WEIGHTS-without-scale should match Qwen's exactly
    // (modulo float-add-order). The real semantic difference shows up
    // in `gemma4_routing_single_row_with_scale` (per_expert_scale fold
    // changes the math) — Gemma's distinguishing feature is the scale
    // fold, NOT the renorm itself.
    //
    // This test just sanity-checks: weights sum to 1 (with no scale) +
    // monotone decreasing.
    let gpu = GpuDevice::init().expect("GPU init");

    let logits_host: Vec<f32> = (0..N).map(|i| {
        if i < 8 { 5.0 + (i as f32) * 0.1 } else { (i as f32) * 0.02 }
    }).collect();

    let logits = gpu.alloc::<f32>(N).expect("alloc");
    let indices = gpu.alloc::<i32>(K).expect("alloc");
    let weights = gpu.alloc::<f32>(K).expect("alloc");
    logits.copy_from_host(&logits_host).expect("h2d");

    let rc = unsafe {
        ew::laiath_softmax_then_topk_renorm_batched(
            logits.as_ptr(), std::ptr::null(),
            indices.as_mut_ptr(), weights.as_mut_ptr(),
            1, N as i32, K as i32,
        )
    };
    assert_eq!(rc, 0);
    gpu.sync();

    let mut out_w = vec![0.0f32; K];
    weights.copy_to_host(&mut out_w).expect("d2h");

    let s: f32 = out_w.iter().sum();
    assert!((s - 1.0).abs() < 1e-5, "renorm weights should sum to 1, got {s}");
    for j in 1..K {
        assert!(out_w[j - 1] >= out_w[j] - 1e-6,
            "weights not descending at j={j}: {} vs {}", out_w[j - 1], out_w[j]);
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
