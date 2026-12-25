// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration test: element-wise SYCL kernels on Intel iGPU.
//!
//! Run: cargo test -p laiath-kernels --features sycl --release --test gpu_elementwise_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use laiath_kernels::elementwise;
use laiath_kernels::gpu::GpuDevice;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_rms_norm() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let ncols = 2048; // matches Qwen3.5 hidden_size
    let nrows = 4;
    let n = nrows * ncols;

    // Input: varying values
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.001).sin()).collect();
    let weight: Vec<f32> = (0..ncols).map(|i| 1.0 + (i as f32) * 0.0001).collect();
    let eps = 1e-6_f32;

    // CPU reference
    let mut expected = vec![0.0f32; n];
    for row in 0..nrows {
        let start = row * ncols;
        let end = start + ncols;
        laiath_core::reference::elementwise::rms_norm(
            &x[start..end], &weight, &mut expected[start..end], eps,
        );
    }

    // GPU
    let d_x = gpu.alloc::<f32>(n).expect("alloc");
    let d_w = gpu.alloc::<f32>(ncols).expect("alloc");
    let d_dst = gpu.alloc::<f32>(n).expect("alloc");

    d_x.copy_from_host(&x).expect("h2d");
    d_w.copy_from_host(&weight).expect("h2d");
    d_dst.copy_from_host(&vec![0.0f32; n]).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_rms_norm(
            d_x.as_ptr(), d_w.as_ptr(), d_dst.as_mut_ptr(),
            nrows as i32, ncols as i32, eps,
        )
    };
    assert_eq!(rc, 0, "rms_norm kernel failed");

    let mut result = vec![0.0f32; n];
    d_dst.copy_to_host(&mut result).expect("d2h");

    let mut max_err: f32 = 0.0;
    for i in 0..n {
        let err = (result[i] - expected[i]).abs();
        if err > max_err { max_err = err; }
    }
    println!("RMSNorm {}×{}: max_err={:.2e}", nrows, ncols, max_err);
    println!("  Sample: GPU[0]={:.6}, CPU[0]={:.6}", result[0], expected[0]);
    println!("  Sample: GPU[100]={:.6}, CPU[100]={:.6}", result[100], expected[100]);
    assert!(max_err < 1e-4, "RMSNorm max error {max_err} exceeds threshold");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_silu() {
    let gpu = GpuDevice::init().expect("GPU init");

    let n = 4096;
    let x: Vec<f32> = (0..n).map(|i| (i as f32 - 2048.0) * 0.01).collect();

    let mut expected = vec![0.0f32; n];
    laiath_core::reference::elementwise::silu(&x, &mut expected);

    let d_x = gpu.alloc::<f32>(n).expect("alloc");
    let d_dst = gpu.alloc::<f32>(n).expect("alloc");
    d_x.copy_from_host(&x).expect("h2d");
    d_dst.copy_from_host(&vec![0.0f32; n]).expect("h2d");

    let rc = unsafe { elementwise::laiath_silu(d_x.as_ptr(), d_dst.as_mut_ptr(), n as i32) };
    assert_eq!(rc, 0);

    let mut result = vec![0.0f32; n];
    d_dst.copy_to_host(&mut result).expect("d2h");

    let mut max_err: f32 = 0.0;
    for i in 0..n {
        let err = (result[i] - expected[i]).abs();
        if err > max_err { max_err = err; }
    }
    println!("SiLU n={n}: max_err={:.2e}", max_err);
    assert!(max_err < 1e-5, "SiLU max error {max_err} exceeds threshold");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_add() {
    let gpu = GpuDevice::init().expect("GPU init");

    let n = 2048;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.1).collect();
    let b: Vec<f32> = (0..n).map(|i| -(i as f32) * 0.05).collect();

    let mut expected = vec![0.0f32; n];
    laiath_core::reference::elementwise::add(&a, &b, &mut expected);

    let d_a = gpu.alloc::<f32>(n).expect("alloc");
    let d_b = gpu.alloc::<f32>(n).expect("alloc");
    let d_dst = gpu.alloc::<f32>(n).expect("alloc");
    d_a.copy_from_host(&a).expect("h2d");
    d_b.copy_from_host(&b).expect("h2d");
    d_dst.copy_from_host(&vec![0.0f32; n]).expect("h2d");

    let rc = unsafe { elementwise::laiath_add(d_a.as_ptr(), d_b.as_ptr(), d_dst.as_mut_ptr(), n as i32) };
    assert_eq!(rc, 0);

    let mut result = vec![0.0f32; n];
    d_dst.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    println!("Add n={n}: max_err={:.2e}", max_err);
    assert!(max_err < 1e-6, "Add max error {max_err}");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_swiglu() {
    let gpu = GpuDevice::init().expect("GPU init");

    let n = 2048;
    let gate: Vec<f32> = (0..n).map(|i| (i as f32 * 0.01).sin()).collect();
    let up: Vec<f32> = (0..n).map(|i| (i as f32 * 0.007).cos()).collect();

    let mut expected = vec![0.0f32; n];
    laiath_core::reference::elementwise::swiglu(&gate, &up, &mut expected);

    let d_gate = gpu.alloc::<f32>(n).expect("alloc");
    let d_up = gpu.alloc::<f32>(n).expect("alloc");
    let d_dst = gpu.alloc::<f32>(n).expect("alloc");
    d_gate.copy_from_host(&gate).expect("h2d");
    d_up.copy_from_host(&up).expect("h2d");
    d_dst.copy_from_host(&vec![0.0f32; n]).expect("h2d");

    let rc = unsafe { elementwise::laiath_swiglu(d_gate.as_ptr(), d_up.as_ptr(), d_dst.as_mut_ptr(), n as i32) };
    assert_eq!(rc, 0);

    let mut result = vec![0.0f32; n];
    d_dst.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    println!("SwiGLU n={n}: max_err={:.2e}", max_err);
    assert!(max_err < 1e-5, "SwiGLU max error {max_err}");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_softmax() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Attention-scale softmax: typical attention score matrix
    let nrows = 16; // n_heads
    let ncols = 512; // seq_len
    let n = nrows * ncols;

    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.003).sin() * 5.0).collect();

    // CPU reference
    let mut expected = vec![0.0f32; n];
    laiath_core::reference::elementwise::softmax(&x, &mut expected, nrows, ncols);

    // GPU
    let d_x = gpu.alloc::<f32>(n).expect("alloc");
    let d_dst = gpu.alloc::<f32>(n).expect("alloc");
    d_x.copy_from_host(&x).expect("h2d");
    d_dst.copy_from_host(&vec![0.0f32; n]).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_softmax(d_x.as_ptr(), d_dst.as_mut_ptr(), nrows as i32, ncols as i32)
    };
    assert_eq!(rc, 0, "softmax kernel failed");

    let mut result = vec![0.0f32; n];
    d_dst.copy_to_host(&mut result).expect("d2h");

    // Verify each row sums to ~1.0
    for row in 0..nrows {
        let sum: f32 = result[row * ncols..(row + 1) * ncols].iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "row {row} sum={sum}");
    }

    let mut max_err: f32 = 0.0;
    for i in 0..n {
        let err = (result[i] - expected[i]).abs();
        if err > max_err { max_err = err; }
    }
    println!("Softmax {}x{}: max_err={:.2e}", nrows, ncols, max_err);
    assert!(max_err < 1e-5, "Softmax max error {max_err} exceeds threshold");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_softmax_large_ncols() {
    // Test with ncols > WARP_SIZE * many strides (realistic attention matrix)
    let gpu = GpuDevice::init().expect("GPU init");

    let nrows = 16;
    let ncols = 2048;
    let n = nrows * ncols;
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.001 - 1.0).tanh() * 10.0).collect();

    let mut expected = vec![0.0f32; n];
    laiath_core::reference::elementwise::softmax(&x, &mut expected, nrows, ncols);

    let d_x = gpu.alloc::<f32>(n).expect("alloc");
    let d_dst = gpu.alloc::<f32>(n).expect("alloc");
    d_x.copy_from_host(&x).expect("h2d");
    d_dst.copy_from_host(&vec![0.0f32; n]).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_softmax(d_x.as_ptr(), d_dst.as_mut_ptr(), nrows as i32, ncols as i32)
    };
    assert_eq!(rc, 0);

    let mut result = vec![0.0f32; n];
    d_dst.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    println!("Softmax {}x{}: max_err={:.2e}", nrows, ncols, max_err);
    assert!(max_err < 1e-4, "Softmax large max error {max_err}");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_rope_neox() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Qwen3.5 params: head_dim=256, n_rot=64 (partial_rotary_factor=0.25), 16 heads
    let head_dim = 256;
    let n_rot = 64;
    let n_heads = 16;
    let n_tokens = 5;
    let theta_base = 10_000_000.0_f64;

    let n = n_tokens * n_heads * head_dim;
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.001).sin()).collect();
    let positions: Vec<i32> = (0..n_tokens as i32).collect();

    // CPU reference
    let mut expected = vec![0.0f32; n];
    laiath_core::reference::elementwise::rope_neox(
        &x, &mut expected, head_dim, n_rot, &positions, n_heads, theta_base,
    );

    // GPU
    let d_x = gpu.alloc::<f32>(n).expect("alloc");
    let d_dst = gpu.alloc::<f32>(n).expect("alloc");
    let d_pos = gpu.alloc::<i32>(n_tokens).expect("alloc");

    d_x.copy_from_host(&x).expect("h2d");
    d_dst.copy_from_host(&vec![0.0f32; n]).expect("h2d");
    d_pos.copy_from_host(&positions).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_rope_neox(
            d_x.as_ptr(), d_dst.as_mut_ptr(), d_pos.as_ptr() as *const i32,
            n_tokens as i32, n_heads as i32, head_dim as i32, n_rot as i32,
            theta_base as f32,
        )
    };
    assert_eq!(rc, 0, "rope_neox kernel failed");

    let mut result = vec![0.0f32; n];
    d_dst.copy_to_host(&mut result).expect("d2h");

    let mut max_err: f32 = 0.0;
    let mut max_err_idx = 0;
    for i in 0..n {
        let err = (result[i] - expected[i]).abs();
        if err > max_err {
            max_err = err;
            max_err_idx = i;
        }
    }
    println!("RoPE NeoX {}tok×{}heads×{}dim (n_rot={}): max_err={:.2e} at [{}]",
             n_tokens, n_heads, head_dim, n_rot, max_err, max_err_idx);
    println!("  Sample: GPU[0]={:.6}, CPU[0]={:.6}", result[0], expected[0]);
    println!("  Sample: GPU[100]={:.6}, CPU[100]={:.6}", result[100], expected[100]);

    // Pass-through dims should be exact
    let pass_start = n_rot;
    for t in 0..n_tokens {
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for d in pass_start..head_dim {
                assert_eq!(result[base + d], x[base + d],
                    "pass-through mismatch at token={t} head={h} dim={d}");
            }
        }
    }
    println!("  Pass-through dims verified exact.");

    // Rotated dims: allow small float error (f32 trig)
    assert!(max_err < 1e-3, "RoPE max error {max_err} exceeds threshold");
    println!("*** PASS ***");
}

// Part B (ULT gap-fill, task 8/12, Correction 1): `laiath_esimd_rms_norm_bf16_out`
// (esimd_elementwise.cpp:707) was genuinely untested. Reuses `test_gpu_rms_norm`'s
// CPU-ref structure above; output is bf16, so RTE-round the f32 CPU reference
// to bf16 and compare bit patterns (same convention as shexp_fused_harness.rs's
// `accuracy_check_bf16`).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_esimd_rms_norm_bf16_out() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let ncols = 2048; // matches Qwen3.5 hidden_size; even (bf16 store alignment req.)
    let nrows = 4;
    let n = nrows * ncols;

    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.001).sin()).collect();
    let weight: Vec<f32> = (0..ncols).map(|i| 1.0 + (i as f32) * 0.0001).collect();
    let eps = 1e-6_f32;

    // CPU reference (f32, f64-internal), then RTE-round to bf16.
    let mut expected_f32 = vec![0.0f32; n];
    for row in 0..nrows {
        let start = row * ncols;
        let end = start + ncols;
        laiath_core::reference::elementwise::rms_norm(
            &x[start..end], &weight, &mut expected_f32[start..end], eps,
        );
    }
    let expected_bf16: Vec<u16> = expected_f32.iter()
        .map(|&v| half::bf16::from_f32(v).to_bits())
        .collect();

    let d_x = gpu.alloc::<f32>(n).expect("alloc");
    let d_w = gpu.alloc::<f32>(ncols).expect("alloc");
    let d_dst = gpu.alloc::<u16>(n).expect("alloc");
    d_x.copy_from_host(&x).expect("h2d");
    d_w.copy_from_host(&weight).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm_bf16_out(
            d_x.as_ptr(), d_w.as_ptr(), d_dst.as_mut_ptr(),
            nrows as i32, ncols as i32, eps,
        )
    };
    assert_eq!(rc, 0, "esimd_rms_norm_bf16_out kernel failed");

    let mut result_bf16 = vec![0u16; n];
    d_dst.copy_to_host(&mut result_bf16).expect("d2h");

    let mut diffs = 0usize;
    let mut max_abs = 0f32;
    for i in 0..n {
        if result_bf16[i] != expected_bf16[i] {
            diffs += 1;
            let abs = (half::bf16::from_bits(result_bf16[i]).to_f32()
                - half::bf16::from_bits(expected_bf16[i]).to_f32()).abs();
            if abs > max_abs { max_abs = abs; }
        }
    }
    let bad = (diffs as f64) / (n as f64);
    println!("ESIMD RMSNorm(bf16 out) {}x{}: bf16 bit-diffs={}/{} ({:.4}%)  max_abs={:.3e}",
        nrows, ncols, diffs, n, bad * 100.0, max_abs);
    assert!(bad < 0.005, "bf16 diff rate {:.4}% > 0.5%", bad * 100.0);
    assert!(max_abs < 1e-2, "bf16 max_abs {max_abs} > 1e-2");
    println!("*** PASS ***");
}

// ---------------------------------------------------------------------------
// laiath_gelu_tanh_bias_bf16 — isolated CPU-f64-reference vs GPU correctness.
//
// Closes an audit-identified coverage gap: this fused broadcast-bias-add +
// gelu_pytorch_tanh kernel (bf16 src / f32 bias / bf16 dst) was previously
// validated only indirectly via the model-level ViT oracle test. Per S-310
// kernel-validation, this is the isolated CPU-vs-GPU check (the PyTorch
// ground-truth cross-check is already satisfied at the model level).
//
// Signature: laiath_gelu_tanh_bias_bf16(src_bf16, bias, dst_bf16, m, n)
//   total = m*n elements, bias broadcast over columns: bias[idx % n].
//   y = gelu_tanh( bf16_to_f32(src[idx]) + bias[idx % n] ), stored bf16 (RTE).
// ---------------------------------------------------------------------------

fn bf16_rte(x: f32) -> u16 {
    // Round-to-nearest-even, matching the kernel's f32_to_bf16_rte helper.
    let bits = x.to_bits();
    let rounding_bias = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

fn bf16_to_f32(x: u16) -> f32 {
    // Widen bf16 -> f32 by placing the 16 bits in the high half (bits << 16),
    // matching the kernel's src widening exactly.
    f32::from_bits((x as u32) << 16)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_gelu_tanh_bias_bf16() {
    // The f64 CPU reference below is the transformers `gelu_pytorch_tanh`
    // formula (`F.gelu(x, approximate='tanh')`, same tanh-approx constants); the
    // test exercises the bias-add + bf16-in/out path against it.
    const SQRT_2_OVER_PI: f64 = 0.7978845608028654; // (2.0/PI).sqrt()
    const COEFF: f64 = 0.044715;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Deterministic synthetic input: m rows x n cols, activation range
    // roughly [-6, 6] so gelu saturates on both tails. No RNG.
    let m = 7usize; // non-power-of-2 to exercise the idx % n broadcast + tail guard
    let n = 129usize;
    let total = m * n;

    // src linspace over [-6, 6] laid out row-major, rounded to bf16 so both
    // GPU and CPU reference see the *same* bf16-representable values (isolates
    // hardware bf16 rounding from feeding different numbers to the two paths).
    let src_f32: Vec<f32> = (0..total)
        .map(|i| -6.0 + 12.0 * (i as f32) / ((total - 1) as f32))
        .collect();
    let src_bf16: Vec<u16> = src_f32.iter().map(|&x| bf16_rte(x)).collect();
    let src_rt: Vec<f32> = src_bf16.iter().map(|&x| bf16_to_f32(x)).collect();

    // f32 bias, one per column, spanning a small +/- range.
    let bias: Vec<f32> = (0..n)
        .map(|j| -0.5 + (j as f32) / (n as f32))
        .collect();

    // CPU f64 reference: mirror the kernel exactly, math in f64, RTE to bf16.
    let expected_bf16: Vec<u16> = (0..total)
        .map(|idx| {
            let v = src_rt[idx] as f64 + bias[idx % n] as f64;
            let inner = SQRT_2_OVER_PI * (v + COEFF * v * v * v);
            let y = 0.5 * v * (1.0 + inner.tanh());
            bf16_rte(y as f32)
        })
        .collect();

    // GPU
    let d_src = gpu.alloc::<u16>(total).expect("alloc src");
    let d_bias = gpu.alloc::<f32>(n).expect("alloc bias");
    let d_dst = gpu.alloc::<u16>(total).expect("alloc dst");
    d_src.copy_from_host(&src_bf16).expect("h2d src");
    d_bias.copy_from_host(&bias).expect("h2d bias");
    d_dst.copy_from_host(&vec![0u16; total]).expect("h2d dst");

    let rc = unsafe {
        elementwise::laiath_gelu_tanh_bias_bf16(
            d_src.as_ptr(), d_bias.as_ptr(), d_dst.as_mut_ptr(),
            m as i32, n as i32,
        )
    };
    assert_eq!(rc, 0, "laiath_gelu_tanh_bias_bf16 failed: rc={rc}");

    let mut result_bf16 = vec![0u16; total];
    d_dst.copy_to_host(&mut result_bf16).expect("d2h dst");

    // Compare decoded to f32. bf16 dst carries ~3 decimal digits, so a tight
    // relative tolerance on the max-magnitude scale (with a small abs floor
    // for near-zero outputs) is the bf16-appropriate check.
    let mut max_abs = 0f32;
    let mut ref_peak = 0f32;
    for idx in 0..total {
        let got = bf16_to_f32(result_bf16[idx]);
        let exp = bf16_to_f32(expected_bf16[idx]);
        let abs = (got - exp).abs();
        if abs > max_abs { max_abs = abs; }
        if exp.abs() > ref_peak { ref_peak = exp.abs(); }
    }
    let rel = max_abs / ref_peak.max(1e-3);
    println!(
        "gelu_tanh_bias_bf16 {m}x{n}: max_abs_err={max_abs:.3e}  ref_peak={ref_peak:.3e}  rel={rel:.2e}"
    );
    // bf16 dst quantization step at the output peak dominates; 1e-2 relative
    // matches the project's established bf16 tolerance convention.
    assert!(
        rel < 1e-2,
        "gelu_tanh_bias_bf16 rel error {rel} > 1e-2 (max_abs {max_abs}, peak {ref_peak})"
    );
    println!("*** PASS ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
