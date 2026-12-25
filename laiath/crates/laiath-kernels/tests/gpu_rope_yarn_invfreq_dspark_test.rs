// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! GPU integration tests for `laiath_rope_neox_asymmetric_invfreq` (ADR-008
//! DSpark YaRN-scaled RoPE, `008-dspark-qwen38-27b-speculative-decoding.md` (removed)
//! §5.7 item 1).
//!
//! Drives the real FFI entry point declared in
//! `laiath-kernels/src/elementwise.rs` (`kernel_rope_neox_invfreq` in
//! `laiath-kernels/sycl/element_wise.cpp`) against a host CPU f64 reference,
//! using DSpark's actual production geometry and YaRN parameters computed by
//! the already-unit-tested `yarn_inv_freq` / `yarn_attention_factor` in
//! `laiath-engine-base/src/model/drafts/yarn_rope.rs` (re-exported via the
//! `laiath-core` dev-dependency).
//!
//! `rope_neox_asymmetric_invfreq_ref` in `elementwise.rs` is `#[cfg(test)]
//! pub(crate)`, so it is not reachable from this integration test crate;
//! the CPU reference below is a deliberate line-for-line duplicate (f64
//! internal, same NeoX pairing / tail-passthrough contract).
//!
//! Four sub-cases, matching the DSpark dual-source-KV attention (Q at
//! `pos_offset=ctx_len`, K at `pos_offset=0`, per ADR-008 §0.1):
//!   1. `pos_offset=0` at DSpark's real geometry (n_tokens=8, n_heads=40,
//!      head_dim=128, n_rot=128 — full rotary, no tail).
//!   2. `pos_offset=137` (nonzero mid-sequence position), same geometry.
//!   3. Tail-passthrough: synthetic `n_rot=64 < head_dim=128` proving dims
//!      `[n_rot..head_dim)` are left untouched by the kernel's passthrough
//!      path.
//!   4. In-place (`x == dst`): must match the out-of-place result exactly,
//!      since the design report claims safety by construction (disjoint
//!      per-work-item writes).
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_rope_yarn_invfreq_dspark_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_core::model::drafts::yarn_rope::{yarn_attention_factor, yarn_inv_freq};
use laiath_kernels::elementwise;
use laiath_kernels::gpu::GpuDevice;

// ---------------------------------------------------------------------------
// CPU f64 reference — deliberate duplicate of `elementwise::
// rope_neox_asymmetric_invfreq_ref` (which is `#[cfg(test)] pub(crate)` in
// the kernel crate and therefore not importable from an integration test).
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn rope_invfreq_ref_f64(
    x: &[f32], dst: &mut [f32],
    n_tokens: usize, n_heads: usize, head_dim: usize, n_rot: usize,
    inv_freq: &[f32], pos_offset: i32, out_scale: f32,
) {
    assert_eq!(x.len(), n_tokens * n_heads * head_dim);
    assert_eq!(dst.len(), n_tokens * n_heads * head_dim);
    assert!(n_rot <= head_dim && n_rot % 2 == 0);
    let half_rot = n_rot / 2;
    assert_eq!(inv_freq.len(), half_rot, "inv_freq must have n_rot/2 entries");

    let scale = out_scale as f64;
    for t in 0..n_tokens {
        let pos = (pos_offset + t as i32) as f64;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for i in 0..half_rot {
                let freq = pos * inv_freq[i] as f64;
                let cos_t = freq.cos() * scale;
                let sin_t = freq.sin() * scale;
                let x0 = x[base + i] as f64;
                let x1 = x[base + i + half_rot] as f64;
                dst[base + i]            = (x0 * cos_t - x1 * sin_t) as f32;
                dst[base + i + half_rot] = (x0 * sin_t + x1 * cos_t) as f32;
            }
            for d in n_rot..head_dim {
                dst[base + d] = x[base + d];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic, reproducible host fill — simple formula per index, no RNG.
// ---------------------------------------------------------------------------

fn synth(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i as f32) * 0.017 + 0.031).sin() * 0.5).collect()
}

fn max_abs_err(a: &[f32], b: &[f32]) -> (f32, usize) {
    let mut max_err = 0f32;
    let mut max_idx = 0usize;
    for (i, (p, q)) in a.iter().zip(b).enumerate() {
        let e = (p - q).abs();
        if e > max_err {
            max_err = e;
            max_idx = i;
        }
    }
    (max_err, max_idx)
}

// DSpark's real config.json RoPE-scaling parameters
// (`008-dspark-qwen38-27b-speculative-decoding.md` (removed), ADR-008
// §5.7 item 1 / `yarn_rope.rs` module doc).
const HEAD_DIM: usize = 128;
const ROPE_THETA: f64 = 1.0e7;
const YARN_FACTOR: f64 = 32.0;
const BETA_FAST: f64 = 32.0;
const BETA_SLOW: f64 = 1.0;
const ORIG_MAX_POS: usize = 8192;

// DSpark's real draft geometry: block_size=7 + anchor = verify width 8,
// 40 Q heads x 128 head_dim, full rotary (n_rot == head_dim).
const N_TOKENS: usize = 8;
const N_HEADS: usize = 40;

fn dspark_inv_freq() -> Vec<f32> {
    yarn_inv_freq(HEAD_DIM, ROPE_THETA, YARN_FACTOR, BETA_FAST, BETA_SLOW, ORIG_MAX_POS, true)
        .expect("yarn_inv_freq")
}

// ---------------------------------------------------------------------------
// Sub-cases 1 & 2 — DSpark real geometry, pos_offset=0 (K path) and
// pos_offset=137 (Q path, mid-sequence context length) vs CPU f64 ref.
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dspark_yarn_rope_invfreq_vs_cpu_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let inv_freq = dspark_inv_freq();
    let out_scale = yarn_attention_factor(YARN_FACTOR);
    println!("out_scale (attention_factor) = {out_scale:.10}");
    assert!(
        (out_scale as f64 - 1.346_573_590_279_972_7).abs() < 1e-6,
        "attention_factor sanity check"
    );

    let n = N_TOKENS * N_HEADS * HEAD_DIM;
    let x = synth(n);

    let d_x = gpu.alloc::<f32>(n).expect("alloc x");
    let d_o = gpu.alloc::<f32>(n).expect("alloc dst");
    let d_inv = gpu.alloc::<f32>(inv_freq.len()).expect("alloc inv_freq");
    d_x.copy_from_host(&x).expect("h2d x");
    d_inv.copy_from_host(&inv_freq).expect("h2d inv_freq");

    for pos_offset in [0i32, 137i32] {
        let mut cpu_out = vec![0f32; n];
        rope_invfreq_ref_f64(
            &x, &mut cpu_out,
            N_TOKENS, N_HEADS, HEAD_DIM, HEAD_DIM,
            &inv_freq, pos_offset, out_scale,
        );

        let rc = unsafe {
            elementwise::laiath_rope_neox_asymmetric_invfreq(
                d_x.as_ptr(), d_o.as_mut_ptr(),
                N_TOKENS as i32, N_HEADS as i32, HEAD_DIM as i32, HEAD_DIM as i32,
                d_inv.as_ptr(), pos_offset, out_scale,
            )
        };
        assert_eq!(rc, 0, "pos_offset={pos_offset} kernel rc={rc}");

        let mut gpu_out = vec![0f32; n];
        d_o.copy_to_host(&mut gpu_out).expect("d2h");

        let (max_err, max_idx) = max_abs_err(&gpu_out, &cpu_out);
        println!("[pos_offset={pos_offset}] n={n} max_abs_err={max_err:.3e} @ {max_idx}");
        assert!(
            max_err < 1e-5,
            "pos_offset={pos_offset} max_abs_err {max_err:.3e} exceeds 1e-5 gate"
        );
    }
    println!("*** PASS ***");
}

// ---------------------------------------------------------------------------
// Sub-case 3 — tail passthrough: n_rot=64 < head_dim=128. Dims
// [n_rot..head_dim) must be bit-for-bit untouched (kernel routes them
// through `kernel_rope_passthrough`, unscaled).
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dspark_yarn_rope_invfreq_tail_passthrough() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const N_ROT: usize = 64; // < HEAD_DIM = 128 — synthetic, general-correctness case.
    let half_rot = N_ROT / 2;

    // inv_freq table sized for n_rot=64 (still YaRN, same DSpark theta/factor,
    // just a smaller rotary fraction to exercise the tail path).
    let inv_freq = yarn_inv_freq(N_ROT, ROPE_THETA, YARN_FACTOR, BETA_FAST, BETA_SLOW, ORIG_MAX_POS, true)
        .expect("yarn_inv_freq");
    assert_eq!(inv_freq.len(), half_rot);
    let out_scale = yarn_attention_factor(YARN_FACTOR);

    let n = N_TOKENS * N_HEADS * HEAD_DIM;
    let x = synth(n);
    let pos_offset = 137i32;

    let mut cpu_out = vec![0f32; n];
    rope_invfreq_ref_f64(
        &x, &mut cpu_out,
        N_TOKENS, N_HEADS, HEAD_DIM, N_ROT,
        &inv_freq, pos_offset, out_scale,
    );

    let d_x = gpu.alloc::<f32>(n).expect("alloc x");
    let d_o = gpu.alloc::<f32>(n).expect("alloc dst");
    let d_inv = gpu.alloc::<f32>(inv_freq.len()).expect("alloc inv_freq");
    d_x.copy_from_host(&x).expect("h2d x");
    d_inv.copy_from_host(&inv_freq).expect("h2d inv_freq");

    let rc = unsafe {
        elementwise::laiath_rope_neox_asymmetric_invfreq(
            d_x.as_ptr(), d_o.as_mut_ptr(),
            N_TOKENS as i32, N_HEADS as i32, HEAD_DIM as i32, N_ROT as i32,
            d_inv.as_ptr(), pos_offset, out_scale,
        )
    };
    assert_eq!(rc, 0, "tail-passthrough kernel rc={rc}");

    let mut gpu_out = vec![0f32; n];
    d_o.copy_to_host(&mut gpu_out).expect("d2h");

    let (max_err, max_idx) = max_abs_err(&gpu_out, &cpu_out);
    println!("[tail_passthrough n_rot={N_ROT}] n={n} max_abs_err={max_err:.3e} @ {max_idx}");
    assert!(max_err < 1e-5, "tail_passthrough max_abs_err {max_err:.3e} exceeds 1e-5 gate");

    // Explicit tail-untouched check: dims [n_rot..head_dim) must be
    // bit-identical to the input `x` (unscaled passthrough, not just "close").
    let mut tail_mismatches = 0usize;
    for t in 0..N_TOKENS {
        for h in 0..N_HEADS {
            let base = (t * N_HEADS + h) * HEAD_DIM;
            for d in N_ROT..HEAD_DIM {
                if gpu_out[base + d].to_bits() != x[base + d].to_bits() {
                    tail_mismatches += 1;
                }
            }
        }
    }
    assert_eq!(
        tail_mismatches, 0,
        "{tail_mismatches} tail dim(s) [n_rot..head_dim) were modified by the kernel"
    );
    println!("*** PASS (tail dims [{N_ROT}..{HEAD_DIM}) bit-identical to input) ***");
}

// ---------------------------------------------------------------------------
// Sub-case 4 — in-place (`x` and `dst` point to the same device buffer) must
// match the out-of-place result exactly. Safe by construction: each
// work-item reads and writes exactly the disjoint pair (base+i, base+i+half).
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dspark_yarn_rope_invfreq_inplace_matches_out_of_place() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let inv_freq = dspark_inv_freq();
    let out_scale = yarn_attention_factor(YARN_FACTOR);
    let n = N_TOKENS * N_HEADS * HEAD_DIM;
    let x = synth(n);
    let pos_offset = 137i32;

    let d_inv = gpu.alloc::<f32>(inv_freq.len()).expect("alloc inv_freq");
    d_inv.copy_from_host(&inv_freq).expect("h2d inv_freq");

    // Out-of-place.
    let d_x_oop = gpu.alloc::<f32>(n).expect("alloc x (oop)");
    let d_o_oop = gpu.alloc::<f32>(n).expect("alloc dst (oop)");
    d_x_oop.copy_from_host(&x).expect("h2d x (oop)");
    let rc = unsafe {
        elementwise::laiath_rope_neox_asymmetric_invfreq(
            d_x_oop.as_ptr(), d_o_oop.as_mut_ptr(),
            N_TOKENS as i32, N_HEADS as i32, HEAD_DIM as i32, HEAD_DIM as i32,
            d_inv.as_ptr(), pos_offset, out_scale,
        )
    };
    assert_eq!(rc, 0, "out-of-place kernel rc={rc}");
    let mut out_oop = vec![0f32; n];
    d_o_oop.copy_to_host(&mut out_oop).expect("d2h (oop)");

    // In-place: same buffer as both `x` and `dst`.
    let d_xy_ip = gpu.alloc::<f32>(n).expect("alloc x/dst (ip)");
    d_xy_ip.copy_from_host(&x).expect("h2d x (ip)");
    let rc = unsafe {
        elementwise::laiath_rope_neox_asymmetric_invfreq(
            d_xy_ip.as_ptr(), d_xy_ip.as_mut_ptr(),
            N_TOKENS as i32, N_HEADS as i32, HEAD_DIM as i32, HEAD_DIM as i32,
            d_inv.as_ptr(), pos_offset, out_scale,
        )
    };
    assert_eq!(rc, 0, "in-place kernel rc={rc}");
    let mut out_ip = vec![0f32; n];
    d_xy_ip.copy_to_host(&mut out_ip).expect("d2h (ip)");

    let (max_err, max_idx) = max_abs_err(&out_ip, &out_oop);
    println!("[inplace vs out-of-place] n={n} max_abs_err={max_err:.3e} @ {max_idx}");
    assert!(
        max_err < 1e-5,
        "in-place result diverges from out-of-place by {max_err:.3e} @ {max_idx}"
    );

    // Also cross-check against the CPU reference directly, so this test is
    // not solely a GPU-vs-GPU comparison.
    let mut cpu_out = vec![0f32; n];
    rope_invfreq_ref_f64(
        &x, &mut cpu_out,
        N_TOKENS, N_HEADS, HEAD_DIM, HEAD_DIM,
        &inv_freq, pos_offset, out_scale,
    );
    let (max_err_cpu, max_idx_cpu) = max_abs_err(&out_ip, &cpu_out);
    println!("[inplace vs cpu_ref] n={n} max_abs_err={max_err_cpu:.3e} @ {max_idx_cpu}");
    assert!(
        max_err_cpu < 1e-5,
        "in-place vs CPU ref max_abs_err {max_err_cpu:.3e} exceeds 1e-5 gate"
    );
    println!("*** PASS ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
