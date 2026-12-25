// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! GPU integration tests for `laiath_rope_neox_asymmetric` (M5).
//!
//! Three test cases:
//!
//!   `test_rope_asymmetric_vs_cpu_ref` — small shapes, GPU f32 vs CPU f64.
//!     Gate: max_abs_err < 1e-5. RoPE is a pure-f32 pipeline (no BF16
//!     intermediate), so the strict f32 gate applies.
//!
//!   `test_rope_asymmetric_vs_pytorch` — production Qwen3-8B-DFlash
//!     shapes, GPU f32 vs PyTorch f32 out_*.npy. Gate: max rel err < 1e-5.
//!     Skips cleanly if fixtures are missing.
//!
//!   `test_rope_asymmetric_matches_canonical_pos_offset_zero` —
//!     `laiath_rope_neox_asymmetric(pos_offset=0)` must match
//!     `laiath_rope_neox(positions=[0, 1, ..., T-1])` BIT-EXACTLY. This
//!     prevents the asymmetric kernel from silently drifting for the K
//!     path, which DFlash uses with pos_offset=0.
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_rope_asymmetric_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use std::path::{Path, PathBuf};

use laiath_kernels::elementwise;
use laiath_kernels::gpu::GpuDevice;

// ---------------------------------------------------------------------------
// CPU f64 reference — replica of `laiath_kernels::elementwise::
// rope_neox_asymmetric_ref` (which is `#[cfg(test)]` in the crate and
// therefore not importable from an integration test).
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn rope_ref_f64(
    x: &[f32], dst: &mut [f32],
    n_tokens: usize, n_heads: usize, head_dim: usize, n_rot: usize,
    theta_base: f32, pos_offset: i32,
) {
    assert_eq!(x.len(), n_tokens * n_heads * head_dim);
    assert_eq!(dst.len(), n_tokens * n_heads * head_dim);
    assert!(n_rot <= head_dim && n_rot % 2 == 0);

    let half_rot = n_rot / 2;
    let theta = theta_base as f64;
    let n_rot_f = n_rot as f64;
    for t in 0..n_tokens {
        let pos = (pos_offset + t as i32) as f64;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for i in 0..half_rot {
                let freq = pos * theta.powf(-2.0 * (i as f64) / n_rot_f);
                let cos_t = freq.cos();
                let sin_t = freq.sin();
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
// Small-shape deterministic synth (xorshift64 -> Box-Muller, scaled 0.5).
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

// ---------------------------------------------------------------------------
// Minimal .npy reader (float32).
// ---------------------------------------------------------------------------

fn read_npy_header(data: &[u8]) -> (usize, String) {
    assert_eq!(&data[..6], b"\x93NUMPY", "not a .npy file");
    let major = data[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    };
    let header_offset = if major == 1 { 10 } else { 12 };
    let header = std::str::from_utf8(&data[header_offset..header_offset + header_len])
        .unwrap()
        .to_string();
    (header_offset + header_len, header)
}

fn load_npy_f32(path: &Path) -> Vec<f32> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let (data_start, header) = read_npy_header(&data);
    assert!(
        header.contains("'<f4'") || header.contains("'float32'"),
        "{path:?} expected float32, got: {header}"
    );
    data[data_start..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn rope_fixtures_dir() -> PathBuf {
    let manifest = laiath_test_meta::manifest_dir!();
    manifest
        .parent().unwrap()
        .parent().unwrap()
        .join("reference_data_dflash")
        .join("rope_asymmetric")
}

// ---------------------------------------------------------------------------
// Shape tables
// ---------------------------------------------------------------------------

struct RopeShape {
    tag: &'static str,
    n_heads: usize,
    head_dim: usize,
    tokens: usize,
    pos_off: i32,
    seed: u64,
    theta: f32,
}

// Small GPU-vs-CPU coverage. Theta varied so a bug that ignores theta_base
// would be caught too.
const SMALL_SHAPES: &[RopeShape] = &[
    RopeShape { tag: "tiny_h4_d16_t3_off0",   n_heads: 4, head_dim: 16, tokens: 3, pos_off: 0,  seed: 3000, theta: 1.0e6 },
    RopeShape { tag: "tiny_h4_d16_t3_off5",   n_heads: 4, head_dim: 16, tokens: 3, pos_off: 5,  seed: 3001, theta: 1.0e6 },
    RopeShape { tag: "small_h8_d32_t8_off33", n_heads: 8, head_dim: 32, tokens: 8, pos_off: 33, seed: 3002, theta: 1.0e6 },
    RopeShape { tag: "small_h8_d32_t8_theta10k", n_heads: 8, head_dim: 32, tokens: 8, pos_off: 0, seed: 3003, theta: 1.0e4 },
];

// PyTorch fixture tags — must match the names the export script writes.
const PYTORCH_TAGS: &[(&str, usize, usize, usize, i32)] = &[
    // tag, n_heads, head_dim, tokens, pos_off
    ("tiny_h4_d16_t3_off0",    4,  16,  3,   0),
    ("tiny_h4_d16_t3_off5",    4,  16,  3,   5),
    ("prodQ_h32_d128_t4_off0",   32, 128, 4,   0),
    ("prodQ_h32_d128_t4_off17",  32, 128, 4,   17),
    ("prodQ_h32_d128_t4_off128", 32, 128, 4,   128),
    ("prodQ_h32_d128_t16_off32", 32, 128, 16,  32),
    ("prodK_h8_d128_t17_off0",   8,  128, 17,  0),
    ("prodK_h8_d128_t32_off0",   8,  128, 32,  0),
    ("prodK_h8_d128_t128_off0",  8,  128, 128, 0),
    ("prodK_h8_d128_t144_off0",  8,  128, 144, 0),
];

// ---------------------------------------------------------------------------
// Test 1 — GPU vs CPU f64 ref on small shapes (strict f32 gate).
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,dflash2,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_rope_asymmetric_vs_cpu_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for s in SMALL_SHAPES {
        let n = s.tokens * s.n_heads * s.head_dim;
        let x = synth(n, s.seed);

        // CPU reference (f64 internal).
        let mut cpu_out = vec![0f32; n];
        rope_ref_f64(
            &x, &mut cpu_out,
            s.tokens, s.n_heads, s.head_dim, s.head_dim, // n_rot = head_dim
            s.theta, s.pos_off,
        );

        // GPU kernel.
        let d_x = gpu.alloc::<f32>(n).expect("alloc x");
        let d_o = gpu.alloc::<f32>(n).expect("alloc dst");
        d_x.copy_from_host(&x).expect("h2d x");

        let rc = unsafe {
            elementwise::laiath_rope_neox_asymmetric(
                d_x.as_ptr(), d_o.as_mut_ptr(),
                s.tokens as i32, s.n_heads as i32, s.head_dim as i32,
                s.head_dim as i32, s.theta, s.pos_off,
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
        let ref_peak = cpu_out.iter().cloned()
            .fold(0f32, |m, x| m.max(x.abs())).max(1e-12);
        let rel = max_err / ref_peak;

        println!(
            "[{}] n={n}  max_err={max_err:.3e} @ {max_err_idx}  \
             |ref|_inf={ref_peak:.3e}  rel={rel:.3e}",
            s.tag);

        // f32 gate per K-026 (deleted, no replacement, issue #1177) ("f32 kernel vs f32 reference: max_err < 1e-5 expected").
        assert!(max_err < 1e-5,
            "[{}] max_err {max_err:.3e} exceeds 1e-5 f32 gate",
            s.tag);
    }
    println!("*** PASS ***");
}

// ---------------------------------------------------------------------------
// Test 2 — GPU vs PyTorch `.npy` (f32 = f32; strict gate).
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,dflash2,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_rope_asymmetric_vs_pytorch() {
    let dir = rope_fixtures_dir();
    let meta = dir.join("meta.json");
    if !meta.exists() {
        eprintln!(
            "SKIP: RoPE fixtures missing at {dir:?}. Regenerate with \
             a PyTorch export script (hook Qwen3-8B noncausal attention layer, capture Q/K/V/output as .npy with NeoX RoPE reference)."
        );
        return;
    }

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const THETA: f32 = 1.0e6;

    for (tag, n_heads, head_dim, tokens, pos_off) in PYTORCH_TAGS {
        let x = load_npy_f32(&dir.join(format!("x_{tag}.npy")));
        let out_ref = load_npy_f32(&dir.join(format!("out_{tag}.npy")));
        let n = tokens * n_heads * head_dim;
        assert_eq!(x.len(), n, "[{tag}] x shape mismatch");
        assert_eq!(out_ref.len(), n, "[{tag}] out shape mismatch");

        let d_x = gpu.alloc::<f32>(n).expect("alloc");
        let d_o = gpu.alloc::<f32>(n).expect("alloc");
        d_x.copy_from_host(&x).expect("h2d");

        let rc = unsafe {
            elementwise::laiath_rope_neox_asymmetric(
                d_x.as_ptr(), d_o.as_mut_ptr(),
                *tokens as i32, *n_heads as i32, *head_dim as i32,
                *head_dim as i32, THETA, *pos_off,
            )
        };
        assert_eq!(rc, 0, "[{tag}] kernel rc={rc}");

        let mut gpu_out = vec![0f32; n];
        d_o.copy_to_host(&mut gpu_out).expect("d2h");

        let mut max_err = 0f32;
        let mut max_err_idx = 0usize;
        for i in 0..n {
            let e = (gpu_out[i] - out_ref[i]).abs();
            if e > max_err { max_err = e; max_err_idx = i; }
        }
        let ref_peak = out_ref.iter().cloned()
            .fold(0f32, |m, x| m.max(x.abs())).max(1e-12);
        let rel = max_err / ref_peak;

        println!(
            "[{tag}] n={n}  max_err={max_err:.3e} @ {max_err_idx}  \
             |ref|_inf={ref_peak:.3e}  rel={rel:.3e}");

        // PyTorch reference runs the same f32 pair rotation; kernel should
        // match within 1 ULP of per-element f32 roundoff from cos/sin. Gate
        // at 1e-5 rel; 1e-5 abs is too tight for peak=2.6, so use rel.
        assert!(rel < 1e-5,
            "[{tag}] rel {rel:.3e} exceeds 1e-5 PyTorch gate (max_err {max_err:.3e}, peak {ref_peak:.3e})");
    }
    println!("*** PASS (f32 tol, 10/10 PyTorch shapes) ***");
}

// ---------------------------------------------------------------------------
// Test 3 — asymmetric(pos_offset=0) bit-identical to canonical laiath_rope_neox.
//
// Guards against silent drift between the two kernels. The DFlash K path uses
// `laiath_rope_neox_asymmetric(pos_offset=0)`, so if this ever regresses it
// will corrupt the K path in every DFlash round.
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,dflash2,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_rope_asymmetric_matches_canonical_pos_offset_zero() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Pick production-adjacent dims so a pathological vectorization bug
    // would still be visible. NeoX pairs + full rotation.
    let tokens = 17;
    let n_heads = 8;
    let head_dim = 128;
    let n_rot = 128;
    let theta = 1.0e6f32;
    let n = tokens * n_heads * head_dim;

    let x = synth(n, 4242);
    let positions: Vec<i32> = (0..tokens as i32).collect();

    // Canonical path.
    let d_x = gpu.alloc::<f32>(n).expect("alloc x");
    let d_pos = gpu.alloc::<i32>(tokens).expect("alloc positions");
    let d_canon = gpu.alloc::<f32>(n).expect("alloc canon dst");
    d_x.copy_from_host(&x).expect("h2d x");
    d_pos.copy_from_host(&positions).expect("h2d positions");
    let rc = unsafe {
        elementwise::laiath_rope_neox(
            d_x.as_ptr(), d_canon.as_mut_ptr(), d_pos.as_ptr(),
            tokens as i32, n_heads as i32, head_dim as i32, n_rot as i32, theta,
        )
    };
    assert_eq!(rc, 0, "canonical rope_neox rc={rc}");

    // Asymmetric path, pos_offset=0.
    let d_asym = gpu.alloc::<f32>(n).expect("alloc asym dst");
    let rc = unsafe {
        elementwise::laiath_rope_neox_asymmetric(
            d_x.as_ptr(), d_asym.as_mut_ptr(),
            tokens as i32, n_heads as i32, head_dim as i32, n_rot as i32,
            theta, /*pos_offset=*/0,
        )
    };
    assert_eq!(rc, 0, "asymmetric rope_neox_asymmetric rc={rc}");

    let mut host_canon = vec![0f32; n];
    let mut host_asym = vec![0f32; n];
    d_canon.copy_to_host(&mut host_canon).expect("d2h canon");
    d_asym.copy_to_host(&mut host_asym).expect("d2h asym");

    // Bit-identical: same instructions executed on the same GPU with the
    // same inputs. If this ever diverges, the two kernels have drifted.
    let mut first_diff = None;
    for i in 0..n {
        if host_canon[i].to_bits() != host_asym[i].to_bits() {
            first_diff = Some(i);
            break;
        }
    }
    if let Some(i) = first_diff {
        panic!(
            "asymmetric(pos_offset=0) diverges from canonical at idx {i}: \
             canon={:.6e} (0x{:08x})  asym={:.6e} (0x{:08x})",
            host_canon[i], host_canon[i].to_bits(),
            host_asym[i], host_asym[i].to_bits(),
        );
    }
    println!("asymmetric(pos_offset=0) is bit-identical to canonical rope_neox over {n} elements");
    println!("*** PASS ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
