// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ULT gap-fill (Category 7, task 9/12): additional coverage for three
//! elementwise kernels that already had targeted acceptance tests
//! (`gemma4_simple_kernels_test.rs` Stage B.2, `gemma4_routing_kernel_test.rs`
//! Stage B.3) but not a randomized-input / LCG-seeded pass. This file adds
//! that missing angle rather than duplicating the deterministic-fixture
//! coverage already in place:
//!
//!   - `laiath_esimd_geglu`    (esimd_elementwise.cpp:212) — out-of-place,
//!     `dst[i] = gate[i] * gelu_tanh(up[i])`, PyTorch `gelu(approximate="tanh")`.
//!   - `laiath_esimd_logit_softcap` (esimd_elementwise.cpp:265) — IN-PLACE,
//!     `dst[i] = softcap * tanh(dst[i] / softcap)`.
//!   - `laiath_softmax_then_topk_renorm_batched` (element_wise_int4.cpp:1550)
//!     — fixed shape n=128/k=8 (Gemma 4 fast path): softmax over all 128
//!     logits -> top-8 by weight -> renormalize to sum 1 -> optional
//!     per_expert_scale fold. Output indices/weights are sorted descending
//!     by (pre-scale) weight; ties broken toward the lower SIMT-lane/thread
//!     index per `merge_topk`'s `take_a` rule, so we use random logits with
//!     enough separation to avoid exact float ties.
//!
//! Run: cargo test -p laiath-kernels --release --features sycl \
//!        --test esimd_elementwise_misc_ult -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise as ew;
use laiath_kernels::elementwise_q4_0 as ewq;
use laiath_kernels::gpu::GpuDevice;

// Deterministic LCG (matches gpu_turboquant_paged_sdp_ult.rs's convention).
struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f32_uniform(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() as f64) / (u64::MAX as f64);
        lo + ((hi - lo) as f64 * u) as f32
    }
}

fn gelu_tanh_ref(x: f32) -> f32 {
    let k = 0.7978845608028654_f32; // sqrt(2/pi)
    let c = 0.044715_f32;
    let inner = k * (x + c * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

#[test]
fn geglu_random_input_matches_cpu_reference() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x9E3779B97F4A7C15);

    let n = 64 * 6 + 23; // exercise EPT=64 fast path + scalar tail
    let gate_host: Vec<f32> = (0..n).map(|_| rng.next_f32_uniform(-3.0, 3.0)).collect();
    let up_host: Vec<f32> = (0..n).map(|_| rng.next_f32_uniform(-6.0, 6.0)).collect();

    let gate = gpu.alloc::<f32>(n).expect("alloc gate");
    let up = gpu.alloc::<f32>(n).expect("alloc up");
    let dst = gpu.alloc::<f32>(n).expect("alloc dst");
    gate.copy_from_host(&gate_host).expect("h2d gate");
    up.copy_from_host(&up_host).expect("h2d up");

    let rc = unsafe {
        ew::laiath_esimd_geglu(gate.as_ptr(), up.as_ptr(), dst.as_mut_ptr(), n as i32)
    };
    assert_eq!(rc, 0, "geglu rc={rc}");
    gpu.sync();

    let mut out = vec![0.0f32; n];
    dst.copy_to_host(&mut out).expect("d2h");

    let mut max_err: f32 = 0.0;
    for i in 0..n {
        let want = gate_host[i] * gelu_tanh_ref(up_host[i]);
        let err = (out[i] - want).abs();
        if err > max_err { max_err = err; }
    }
    println!("geglu random n={n}: max_err={:.2e}", max_err);
    assert!(max_err < 1e-4, "geglu random max_err={max_err} exceeds threshold");
}

#[test]
fn logit_softcap_random_input_matches_cpu_reference() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0xD1B54A32D192ED03);

    let softcap = 50.0_f32;
    let n = 64 * 4 + 31;
    // Include values well beyond the kernel's internal +/-20 saturation
    // point (in units of x/softcap) to exercise the clamp branch too.
    let init: Vec<f32> = (0..n).map(|_| rng.next_f32_uniform(-2000.0, 2000.0)).collect();

    let buf = gpu.alloc::<f32>(n).expect("alloc");
    buf.copy_from_host(&init).expect("h2d");

    let rc = unsafe { ew::laiath_esimd_logit_softcap(buf.as_mut_ptr(), softcap, n as i32) };
    assert_eq!(rc, 0, "logit_softcap rc={rc}");
    gpu.sync();

    let mut out = vec![0.0f32; n];
    buf.copy_to_host(&mut out).expect("d2h");

    let mut max_err: f32 = 0.0;
    for i in 0..n {
        let want = softcap * ((init[i] / softcap) as f64).tanh() as f32;
        let err = (out[i] - want).abs();
        if err > max_err { max_err = err; }
    }
    println!("logit_softcap random n={n}: max_err={:.2e}", max_err);
    assert!(max_err < 1e-3, "logit_softcap random max_err={max_err} exceeds threshold");
}

/// CPU reference for the Gemma 4 routing kernel: softmax over all n=128 ->
/// top-8 by weight -> renormalize -> optional per_expert_scale fold.
/// Returns (indices, weights) sorted descending by pre-scale weight.
fn softmax_topk_renorm_cpu(logits: &[f32], per_expert_scale: Option<&[f32]>) -> (Vec<i32>, Vec<f32>) {
    const K: usize = 8;
    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();
    let mut idx_w: Vec<(usize, f32)> = probs.iter().enumerate().map(|(i, &p)| (i, p)).collect();
    idx_w.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    let topk: Vec<(usize, f32)> = idx_w.into_iter().take(K).collect();
    let ksum: f32 = topk.iter().map(|(_, w)| w).sum();
    let mut weights: Vec<f32> = topk.iter().map(|(_, w)| w / ksum).collect();
    let indices: Vec<i32> = topk.iter().map(|(i, _)| *i as i32).collect();
    if let Some(scales) = per_expert_scale {
        for j in 0..K {
            weights[j] *= scales[indices[j] as usize];
        }
    }
    (indices, weights)
}

#[test]
fn softmax_topk_renorm_random_logits_matches_cpu_reference() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x2545F4914F6CDD1D);

    const N: usize = 128;
    const K: usize = 8;
    const M: usize = 3;

    // Random-but-well-separated logits: wide range keeps adjacent softmax
    // weights far enough apart that f32 rounding won't create exact ties
    // at the top-8 boundary.
    let mut logits_host = vec![0.0f32; M * N];
    for v in logits_host.iter_mut() {
        *v = rng.next_f32_uniform(-10.0, 10.0);
    }
    let scale_host: Vec<f32> = (0..N).map(|_| rng.next_f32_uniform(0.2, 2.0)).collect();

    let logits = gpu.alloc::<f32>(M * N).expect("alloc logits");
    let scale = gpu.alloc::<f32>(N).expect("alloc scale");
    let indices = gpu.alloc::<i32>(M * K).expect("alloc indices");
    let weights = gpu.alloc::<f32>(M * K).expect("alloc weights");
    logits.copy_from_host(&logits_host).expect("h2d logits");
    scale.copy_from_host(&scale_host).expect("h2d scale");

    // Pass 1: no per_expert_scale.
    let rc = unsafe {
        ewq::laiath_softmax_then_topk_renorm_batched(
            logits.as_ptr(), std::ptr::null(),
            indices.as_mut_ptr(), weights.as_mut_ptr(),
            M as i32, N as i32, K as i32,
        )
    };
    assert_eq!(rc, 0, "softmax_then_topk_renorm_batched (no scale) rc={rc}");
    gpu.sync();

    let mut out_idx = vec![0i32; M * K];
    let mut out_w = vec![0.0f32; M * K];
    indices.copy_to_host(&mut out_idx).expect("d2h idx");
    weights.copy_to_host(&mut out_w).expect("d2h w");

    for row in 0..M {
        let row_logits = &logits_host[row * N..(row + 1) * N];
        let (ref_idx, ref_w) = softmax_topk_renorm_cpu(row_logits, None);

        // Set-equality on indices (order is a documented kernel contract —
        // descending by weight — but we verify the set first to separate
        // "wrong topk selection" from "order/tie-break mismatch").
        let mut got_set: Vec<i32> = out_idx[row * K..(row + 1) * K].to_vec();
        let mut want_set = ref_idx.clone();
        got_set.sort();
        want_set.sort();
        assert_eq!(got_set, want_set, "row {row}: top-8 index SET mismatch");

        // Then verify order + weight values (kernel contract: descending).
        for j in 0..K {
            assert_eq!(out_idx[row * K + j], ref_idx[j],
                "row {row}: index order mismatch at j={j}");
            let abs = (out_w[row * K + j] - ref_w[j]).abs();
            assert!(abs < 1e-5,
                "row {row}: weight mismatch at j={j}: got={} want={} (abs={abs})",
                out_w[row * K + j], ref_w[j]);
        }
        let s: f32 = out_w[row * K..(row + 1) * K].iter().sum();
        assert!((s - 1.0).abs() < 1e-5, "row {row}: renorm weights should sum to 1, got {s}");
    }

    // Pass 2: with per_expert_scale fold, same logits.
    let rc = unsafe {
        ewq::laiath_softmax_then_topk_renorm_batched(
            logits.as_ptr(), scale.as_ptr(),
            indices.as_mut_ptr(), weights.as_mut_ptr(),
            M as i32, N as i32, K as i32,
        )
    };
    assert_eq!(rc, 0, "softmax_then_topk_renorm_batched (scaled) rc={rc}");
    gpu.sync();
    indices.copy_to_host(&mut out_idx).expect("d2h idx (scaled)");
    weights.copy_to_host(&mut out_w).expect("d2h w (scaled)");

    for row in 0..M {
        let row_logits = &logits_host[row * N..(row + 1) * N];
        let (ref_idx, ref_w) = softmax_topk_renorm_cpu(row_logits, Some(&scale_host));
        for j in 0..K {
            assert_eq!(out_idx[row * K + j], ref_idx[j],
                "row {row} (scaled): index mismatch at j={j}");
            let abs = (out_w[row * K + j] - ref_w[j]).abs();
            assert!(abs < 1e-5,
                "row {row} (scaled): weight mismatch at j={j}: got={} want={} (abs={abs})",
                out_w[row * K + j], ref_w[j]);
        }
    }
    println!("softmax_then_topk_renorm_batched: M={M} N={N} K={K} random logits, scale+no-scale both OK");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
