// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! GPU integration tests (ULT gap-fill, task 8/12) for 3 currently-0%-covered
//! RoPE-family kernels:
//!
//!   `laiath_rope_neox_proportional` (element_wise.cpp:325) — Gemma4
//!     per-head-proportional NeoX RoPE (FA layers). Pair partner offset is
//!     `head_dim/2` (NOT `n_rot/2`); frequency exponent denominator is
//!     `head_dim` (NOT `n_rot`); dims `i in [n_rot/2, head_dim/2)` get an
//!     identity rotation (cos=1, sin=0) instead of a passthrough copy.
//!
//!   `laiath_rms_norm_rope_neox_per_head_mrope` (element_wise.cpp) — fused
//!     RMSNorm + NeoX RoPE, hard-coded HD=256/n_rot=64 fast path (Qwen3.6),
//!     run with the same position on all three M-RoPE axes.
//!     RMSNorm the full 256-dim head first (mean-of-squares over ALL 256
//!     dims, GGUF weight convention — no extra `+1`), then apply STANDARD
//!     NeoX RoPE (pair offset `n_rot/2`, denominator `n_rot`) to only the
//!     first 64 dims; dims [64, 256) are the normalized (but non-rotated)
//!     values.
//!
//!   `laiath_rms_norm_rope_neox_per_head_mrope_bf16` (element_wise.cpp) — same
//!     fused kernel, bf16 in/out. Per the kernel's own doc comment, compute
//!     stays f32-identical to the f32 kernel; the ONLY difference is one RTE
//!     bf16 round at load (widen) and store. We therefore reuse the f32 CPU
//!     reference and RTE-round its output to bf16 for the oracle, matching
//!     the "representation-consistency" convention the kernel author used.
//!
//! `laiath_rope_neox` (the standard non-proportional, non-fused variant) is
//! already covered by `gpu_elementwise_test.rs:308`, `pytorch_reference_test.rs`
//! (:344,:442), and used as an oracle inside `gpu_rope_asymmetric_test.rs:346`
//! — NOT re-tested here (plan Correction 6).
//!
//! Run (one test name per process — a pre-existing, unrelated bug crashes if
//! more than one GPU-init test runs in the same process):
//!
//!   cargo test -p laiath-kernels --release --features sycl \
//!     --test rope_neox_variants_ult -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use laiath_kernels::elementwise;
use laiath_kernels::elementwise_q4_0;
use laiath_kernels::gpu::GpuDevice;

/// M-RoPE section of the fused per-head tests (sums to n_rot / 2 = 32). Every test feeds the same position on all
/// three axes, so the M-RoPE entries compute the single-axis rotation of the CPU reference.
const MROPE_SECTION: [i32; 3] = [11, 11, 10];

// ---------------------------------------------------------------------------
// bf16 helpers (same convention as shexp_fused_harness.rs).
// ---------------------------------------------------------------------------

fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }
fn bf16_to_f32(bits: u16) -> f32 { half::bf16::from_bits(bits).to_f32() }

// ---------------------------------------------------------------------------
// Deterministic synth (xorshift64 -> Box-Muller, scaled 0.5). Same generator
// as gpu_rope_asymmetric_test.rs::synth, duplicated here (integration tests
// can't share code across files without a shared test-support crate).
// ---------------------------------------------------------------------------

fn synth(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15);
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let mut next_u = || -> f32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (((state >> 11) as f64 / (1u64 << 53) as f64) as f32).max(1e-9)
        };
        let u1 = next_u();
        let u2 = next_u();
        let r = (-2.0f32 * u1.ln()).sqrt();
        let th = 2.0f32 * std::f32::consts::PI * u2;
        out.push(r * th.cos() * 0.5);
        if out.len() < n { out.push(r * th.sin() * 0.5); }
    }
    out
}

// ===========================================================================
// CPU references
// ===========================================================================

/// CPU reference for `laiath_rope_neox_proportional` (f64 internal).
///
/// One thread per (token, head, i) with `i in [0, head_dim/2)`. Pair partner
/// is `i + head_dim/2` (full-head pairing, NOT n_rot/2 pairing). For
/// `i < n_rot/2`: real rotation with exponent denominator `head_dim`. For
/// `i >= n_rot/2`: identity rotation (cos=1, sin=0) — still writes through
/// the rotation formula (reduces to `dst[i]=x0, dst[i+half_head]=x1`).
#[allow(clippy::too_many_arguments)]
fn rope_proportional_ref_f64(
    x: &[f32], dst: &mut [f32],
    n_tokens: usize, n_heads: usize, head_dim: usize, n_rot: usize,
    theta_base: f32, positions: &[i32],
) {
    assert_eq!(x.len(), n_tokens * n_heads * head_dim);
    assert_eq!(dst.len(), x.len());
    assert_eq!(positions.len(), n_tokens);
    assert!(n_rot <= head_dim && n_rot % 2 == 0 && head_dim % 2 == 0);

    let half_head = head_dim / 2;
    let half_rot = n_rot / 2;
    let theta = theta_base as f64;
    let head_dim_f = head_dim as f64;

    for t in 0..n_tokens {
        let pos = positions[t] as f64;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for i in 0..half_head {
                let (cos_t, sin_t) = if i < half_rot {
                    let freq = pos * theta.powf(-2.0 * (i as f64) / head_dim_f);
                    (freq.cos(), freq.sin())
                } else {
                    (1.0f64, 0.0f64)
                };
                let x0 = x[base + i] as f64;
                let x1 = x[base + i + half_head] as f64;
                dst[base + i]             = (x0 * cos_t - x1 * sin_t) as f32;
                dst[base + i + half_head] = (x0 * sin_t + x1 * cos_t) as f32;
            }
        }
    }
}

/// CPU reference for the fused RMSNorm + standard-NeoX-RoPE per-head kernels
/// (f32 and bf16 I/O variants share this f64-internal math per the kernel's
/// own doc comment: "byte-for-byte the SAME math ... the only difference is
/// one bf16 round at the store"). HD/n_rot are parametrized but the FFI only
/// accepts the 256/64 Qwen3.6 fast path.
///
/// Step 1: RMSNorm over the FULL head_dim vector (GGUF weight convention, no
/// extra `+1`), using the crate's existing `rms_norm` CPU reference
/// (laiath_model::reference::elementwise::rms_norm, re-exported via
/// laiath_core::reference) for the norm itself — confirmed identical math
/// (f64 sum-of-squares, `x * scale * weight`).
/// Step 2: apply STANDARD NeoX RoPE (pair offset n_rot/2, denominator n_rot)
/// to the first n_rot dims of the normalized vector; dims [n_rot, head_dim)
/// stay as the normalized (non-rotated) values.
#[allow(clippy::too_many_arguments)]
fn rms_norm_rope_neox_per_head_ref_f64(
    x: &[f32], weight: &[f32], positions: &[i32], dst: &mut [f32],
    n_tokens: usize, n_heads: usize, head_dim: usize, n_rot: usize,
    theta_base: f32, eps: f32,
) {
    assert_eq!(x.len(), n_tokens * n_heads * head_dim);
    assert_eq!(weight.len(), head_dim);
    assert_eq!(positions.len(), n_tokens);
    assert_eq!(dst.len(), x.len());

    let half_rot = n_rot / 2;
    let theta = theta_base as f64;
    let n_rot_f = n_rot as f64;

    let mut normed = vec![0f32; head_dim];
    for t in 0..n_tokens {
        let pos = positions[t] as f64;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            let row = &x[base..base + head_dim];

            // RMSNorm (matches laiath_model::reference::elementwise::rms_norm).
            laiath_core::reference::elementwise::rms_norm(row, weight, &mut normed, eps);

            // RoPE first n_rot dims of the normalized vector.
            for i in 0..half_rot {
                let freq = pos * theta.powf(-2.0 * (i as f64) / n_rot_f);
                let cos_t = freq.cos();
                let sin_t = freq.sin();
                let x0 = normed[i] as f64;
                let x1 = normed[i + half_rot] as f64;
                dst[base + i]             = (x0 * cos_t - x1 * sin_t) as f32;
                dst[base + i + half_rot]  = (x0 * sin_t + x1 * cos_t) as f32;
            }
            // Passthrough (normalized, non-rotated) dims.
            for i in n_rot..head_dim {
                dst[base + i] = normed[i];
            }
        }
    }
}

// ===========================================================================
// Test 1 — laiath_rope_neox_proportional vs CPU f64 ref.
// ===========================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_rope_neox_proportional_vs_cpu_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    struct Shape { tag: &'static str, n_heads: usize, head_dim: usize, n_rot: usize, tokens: usize, seed: u64, theta: f32 }
    let shapes = [
        Shape { tag: "tiny_h2_d16_r8_t3",   n_heads: 2, head_dim: 16,  n_rot: 8,   tokens: 3,  seed: 5000, theta: 1.0e6 },
        Shape { tag: "gemma4_h8_d64_r16_t5", n_heads: 8, head_dim: 64,  n_rot: 16,  tokens: 5,  seed: 5001, theta: 1.0e6 },
        // Production Gemma4 26B-A4B FA shape: head_dim=512, n_rot=128 (partial_rotary_factor=0.25).
        Shape { tag: "prod_h4_d512_r128_t4", n_heads: 4, head_dim: 512, n_rot: 128, tokens: 4,  seed: 5002, theta: 1.0e6 },
        // Edge: n_rot == head_dim (fully rotated, no identity pairs).
        Shape { tag: "full_h4_d32_r32_t6",  n_heads: 4, head_dim: 32,  n_rot: 32,  tokens: 6,  seed: 5003, theta: 1.0e4 },
    ];

    for s in &shapes {
        let n = s.tokens * s.n_heads * s.head_dim;
        let x = synth(n, s.seed);
        let positions: Vec<i32> = (0..s.tokens as i32).collect();

        let mut cpu_out = vec![0f32; n];
        rope_proportional_ref_f64(&x, &mut cpu_out, s.tokens, s.n_heads, s.head_dim, s.n_rot, s.theta, &positions);

        let d_x = gpu.alloc::<f32>(n).expect("alloc x");
        let d_pos = gpu.alloc::<i32>(s.tokens).expect("alloc positions");
        let d_o = gpu.alloc::<f32>(n).expect("alloc dst");
        d_x.copy_from_host(&x).expect("h2d x");
        d_pos.copy_from_host(&positions).expect("h2d positions");

        let rc = unsafe {
            elementwise::laiath_rope_neox_proportional(
                d_x.as_ptr(), d_o.as_mut_ptr(), d_pos.as_ptr(),
                s.tokens as i32, s.n_heads as i32, s.head_dim as i32, s.n_rot as i32, s.theta,
            )
        };
        assert_eq!(rc, 0, "[{}] kernel rc={rc}", s.tag);

        let mut gpu_out = vec![0f32; n];
        d_o.copy_to_host(&mut gpu_out).expect("d2h");

        let mut max_err = 0f32;
        let mut max_err_idx = 0usize;
        for i in 0..n {
            let e = (gpu_out[i] - cpu_out[i]).abs();
            if e > max_err { max_err = e; max_err_idx = i; }
        }
        println!("[{}] n={n}  max_err={max_err:.3e} @ {max_err_idx}", s.tag);

        // f32 kernel vs f32 (f64-internal) reference: strict gate per S-302 Rule 3.
        assert!(max_err < 1e-5, "[{}] max_err {max_err:.3e} exceeds 1e-5 f32 gate", s.tag);
    }
    println!("*** PASS ***");
}

// ===========================================================================
// Test 2 — laiath_rms_norm_rope_neox_per_head_mrope (f32), the same position on
// all three axes (= the single-axis rotation), vs CPU f64 ref.
// ===========================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_rms_norm_rope_neox_per_head_mrope_vs_cpu_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Kernel FFI hard-rejects anything but head_dim=256, n_rot=64 (Qwen3.6 fast path).
    const HEAD_DIM: usize = 256;
    const N_ROT: usize = 64;
    const THETA: f32 = 1.0e6;
    const EPS: f32 = 1e-6;

    struct Shape { tag: &'static str, n_heads: usize, tokens: usize, seed: u64 }
    let shapes = [
        Shape { tag: "t1_h1",  n_heads: 1,  tokens: 1,  seed: 6000 },
        Shape { tag: "t3_h4",  n_heads: 4,  tokens: 3,  seed: 6001 },
        Shape { tag: "t8_h16", n_heads: 16, tokens: 8,  seed: 6002 }, // Qwen3.6-adjacent head count
    ];

    for s in &shapes {
        let n = s.tokens * s.n_heads * HEAD_DIM;
        let x = synth(n, s.seed);
        let weight: Vec<f32> = (0..HEAD_DIM).map(|i| 1.0 + (i as f32) * 0.0005).collect();
        let positions: Vec<i32> = (0..s.tokens as i32).map(|t| t * 7 + 2).collect(); // non-trivial offsets

        let mut cpu_out = vec![0f32; n];
        rms_norm_rope_neox_per_head_ref_f64(
            &x, &weight, &positions, &mut cpu_out,
            s.tokens, s.n_heads, HEAD_DIM, N_ROT, THETA, EPS,
        );

        let d_x = gpu.alloc::<f32>(n).expect("alloc x");
        let d_w = gpu.alloc::<f32>(HEAD_DIM).expect("alloc weight");
        let d_pos = gpu.alloc::<i32>(3 * s.tokens).expect("alloc positions");
        let d_sec = gpu.alloc::<i32>(3).expect("alloc mrope_section");
        let d_o = gpu.alloc::<f32>(n).expect("alloc dst");
        d_x.copy_from_host(&x).expect("h2d x");
        d_w.copy_from_host(&weight).expect("h2d weight");
        d_pos.copy_from_host(&positions.repeat(3)).expect("h2d positions");
        d_sec.copy_from_host(&MROPE_SECTION).expect("h2d mrope_section");

        let rc = unsafe {
            elementwise_q4_0::laiath_rms_norm_rope_neox_per_head_mrope(
                d_x.as_ptr(), d_w.as_ptr(), d_pos.as_ptr(), d_sec.as_ptr(), d_o.as_mut_ptr(),
                s.tokens as i32, s.n_heads as i32, HEAD_DIM as i32, N_ROT as i32, THETA, EPS,
            )
        };
        assert_eq!(rc, 0, "[{}] kernel rc={rc}", s.tag);

        let mut gpu_out = vec![0f32; n];
        d_o.copy_to_host(&mut gpu_out).expect("d2h");

        let mut max_err = 0f32;
        let mut max_err_idx = 0usize;
        for i in 0..n {
            let e = (gpu_out[i] - cpu_out[i]).abs();
            if e > max_err { max_err = e; max_err_idx = i; }
        }
        println!("[{}] n={n}  max_err={max_err:.3e} @ {max_err_idx}", s.tag);

        // Fused RMSNorm+RoPE: f32 compute, ESIMD detail::sum reduction order
        // may differ slightly from the scalar f64 CPU ref, so use a slightly
        // looser (but still strict) f32 gate than the pure-RoPE kernels.
        assert!(max_err < 1e-4, "[{}] max_err {max_err:.3e} exceeds 1e-4 f32 gate", s.tag);
    }
    println!("*** PASS ***");
}

// ===========================================================================
// Test 3 — laiath_rms_norm_rope_neox_per_head_mrope_bf16, the same position on
// all three axes, vs CPU f64 ref (RTE-rounded).
// ===========================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_rms_norm_rope_neox_per_head_mrope_bf16_vs_cpu_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const HEAD_DIM: usize = 256;
    const N_ROT: usize = 64;
    const THETA: f32 = 1.0e6;
    const EPS: f32 = 1e-6;

    struct Shape { tag: &'static str, n_heads: usize, tokens: usize, seed: u64 }
    let shapes = [
        Shape { tag: "t1_h1",  n_heads: 1,  tokens: 1,  seed: 7000 },
        Shape { tag: "t4_h8",  n_heads: 8,  tokens: 4,  seed: 7001 },
        Shape { tag: "t9_h16", n_heads: 16, tokens: 9,  seed: 7002 },
    ];

    for s in &shapes {
        let n = s.tokens * s.n_heads * HEAD_DIM;

        // bf16 input activation: round f32 synth data to bf16 first, so the
        // "widen back to f32" the kernel performs recovers the EXACT value
        // fed to the f32 CPU reference (no extra rounding-error source).
        let x_f32 = synth(n, s.seed);
        let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        let x_f32_roundtripped: Vec<f32> = x_bf16.iter().map(|&b| bf16_to_f32(b)).collect();

        let weight: Vec<f32> = (0..HEAD_DIM).map(|i| 1.0 + (i as f32) * 0.0005).collect();
        let positions: Vec<i32> = (0..s.tokens as i32).map(|t| t * 5 + 1).collect();

        // f32 CPU reference on the bf16-roundtripped input (matches what the
        // GPU kernel actually consumes after its bf16->f32 widen).
        let mut cpu_out_f32 = vec![0f32; n];
        rms_norm_rope_neox_per_head_ref_f64(
            &x_f32_roundtripped, &weight, &positions, &mut cpu_out_f32,
            s.tokens, s.n_heads, HEAD_DIM, N_ROT, THETA, EPS,
        );
        let cpu_out_bf16: Vec<u16> = cpu_out_f32.iter().map(|&v| f32_to_bf16(v)).collect();

        let d_x = gpu.alloc::<u16>(n).expect("alloc x");
        let d_w = gpu.alloc::<f32>(HEAD_DIM).expect("alloc weight");
        let d_pos = gpu.alloc::<i32>(3 * s.tokens).expect("alloc positions");
        let d_sec = gpu.alloc::<i32>(3).expect("alloc mrope_section");
        let d_o = gpu.alloc::<u16>(n).expect("alloc dst");
        d_x.copy_from_host(&x_bf16).expect("h2d x");
        d_w.copy_from_host(&weight).expect("h2d weight");
        d_pos.copy_from_host(&positions.repeat(3)).expect("h2d positions");
        d_sec.copy_from_host(&MROPE_SECTION).expect("h2d mrope_section");

        let rc = unsafe {
            elementwise_q4_0::laiath_rms_norm_rope_neox_per_head_mrope_bf16(
                d_x.as_ptr(), d_w.as_ptr(), d_pos.as_ptr(), d_sec.as_ptr(), d_o.as_mut_ptr(),
                s.tokens as i32, s.n_heads as i32, HEAD_DIM as i32, N_ROT as i32, THETA, EPS,
            )
        };
        assert_eq!(rc, 0, "[{}] kernel rc={rc}", s.tag);

        let mut gpu_out_bf16 = vec![0u16; n];
        d_o.copy_to_host(&mut gpu_out_bf16).expect("d2h");

        // bf16-vs-bf16 comparator (same convention as shexp_fused_harness.rs
        // accuracy_check_bf16): allow a small tie-rounding bit-diff rate, but
        // gate the resulting f32 magnitude tightly.
        let mut diffs = 0usize;
        let mut max_abs_bf16 = 0f32;
        let mut max_idx = 0usize;
        for i in 0..n {
            if gpu_out_bf16[i] != cpu_out_bf16[i] {
                diffs += 1;
                let abs = (bf16_to_f32(gpu_out_bf16[i]) - bf16_to_f32(cpu_out_bf16[i])).abs();
                if abs > max_abs_bf16 { max_abs_bf16 = abs; max_idx = i; }
            }
        }
        let bad = (diffs as f64) / (n as f64);
        println!(
            "[{}] n={n}  bf16 bit-diffs={diffs}/{n} ({:.4}%)  max_abs={:.3e} @ {max_idx}",
            s.tag, bad * 100.0, max_abs_bf16
        );
        assert!(bad < 0.005, "[{}] bf16 diff rate {:.4}% > 0.5%", s.tag, bad * 100.0);
        assert!(max_abs_bf16 < 1e-2, "[{}] bf16 max_abs {max_abs_bf16} > 1e-2", s.tag);
    }
    println!("*** PASS ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
