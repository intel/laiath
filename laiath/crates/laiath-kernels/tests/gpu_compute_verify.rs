// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Verification test: prove that GPU kernel is actually computing, not just memcpy.
//!
//! Strategy: output buffer is initialized to SENTINEL values.
//! If kernel runs, output will be overwritten with correct dot-product results.
//! If kernel doesn't run, output will still be SENTINEL → test fails.
//!
//! Also measures kernel execution time.

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use laiath_kernels::dequant;
use laiath_kernels::gpu::GpuDevice;
use std::time::Instant;

fn f32_to_f16_le(val: f32) -> [u8; 2] {
    half::f16::from_f32(val).to_bits().to_le_bytes()
}

const SENTINEL: f32 = -999.999;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_compute_actually_runs() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("Device: {}", gpu.device_name());
    println!("Sub-group sizes: {:?}", gpu.sub_group_sizes());

    // Matrix: 8 rows × 256 cols (8 Q8_0 blocks per row)
    let nrows = 8;
    let ncols = 256;
    let blocks_per_row = ncols / 32;

    // Build weight: scale=0.1, quants=[1,2,3,...,32] repeated
    let mut weight_data = Vec::new();
    for _row in 0..nrows {
        for _b in 0..blocks_per_row {
            let d = f32_to_f16_le(0.1);
            weight_data.extend_from_slice(&d);
            for i in 0..32i8 {
                weight_data.push((i + 1) as u8);
            }
        }
    }

    // Input: all 2.0
    let input = vec![2.0f32; ncols];

    // CPU reference calculation
    let mut expected = vec![0.0f32; nrows];
    laiath_core::reference::dequant::dequant_matvec_q8_0(
        &weight_data, &input, &mut expected, nrows, ncols,
    );

    println!("CPU reference results:");
    for (i, &v) in expected.iter().enumerate() {
        println!("  row {i}: {v:.4}");
    }

    // GPU execution
    let d_weight = gpu.alloc::<u8>(weight_data.len()).expect("alloc weight");
    let d_input = gpu.alloc::<f32>(ncols).expect("alloc input");
    let d_output = gpu.alloc::<f32>(nrows).expect("alloc output");

    d_weight.copy_from_host(&weight_data).expect("h2d weight");
    d_input.copy_from_host(&input).expect("h2d input");

    // CRITICAL: Initialize output to SENTINEL values
    let sentinels = vec![SENTINEL; nrows];
    d_output.copy_from_host(&sentinels).expect("h2d sentinels");

    // Verify sentinels are on device
    let mut check = vec![0.0f32; nrows];
    d_output.copy_to_host(&mut check).expect("d2h check");
    assert!(
        check.iter().all(|&v| v == SENTINEL),
        "Sentinels not correctly uploaded: {check:?}"
    );
    println!("Output initialized with sentinel={SENTINEL} (verified on device)");

    // Run kernel with timing
    let start = Instant::now();
    unsafe {
        dequant::dispatch_dequant_matvec(
            dequant::QuantFormat::Q8_0,
            d_weight.as_ptr() as *const u8,
            d_input.as_ptr(),
            d_output.as_mut_ptr(),
            nrows,
            ncols,
        )
        .expect("Q8_0 kernel dispatch failed");
    }
    let kernel_time = start.elapsed();
    println!("Kernel execution time: {:.3} ms", kernel_time.as_secs_f64() * 1000.0);

    // Download result
    let mut result = vec![0.0f32; nrows];
    d_output.copy_to_host(&mut result).expect("d2h result");

    // VERIFY 1: Output must NOT be sentinel (proves kernel wrote something)
    println!("\nGPU results:");
    for (i, &v) in result.iter().enumerate() {
        println!("  row {i}: GPU={v:.4}, CPU={:.4}, sentinel={SENTINEL}", expected[i]);
        assert_ne!(
            v, SENTINEL,
            "Row {i} is still SENTINEL! Kernel did NOT write output."
        );
    }

    // VERIFY 2: Output must match CPU reference (proves kernel computed correctly)
    let mut max_err: f32 = 0.0;
    for i in 0..nrows {
        let err = (result[i] - expected[i]).abs();
        if err > max_err {
            max_err = err;
        }
    }
    println!("\nMax error vs CPU reference: {max_err:.2e}");
    assert!(
        max_err < 1e-2,
        "Max error {max_err} exceeds threshold — kernel output incorrect"
    );

    // VERIFY 3: Result must be non-zero (sanity check)
    assert!(
        result.iter().any(|&v| v.abs() > 0.01),
        "All outputs near zero — suspicious"
    );

    println!("\n*** PASS *** GPU kernel compute verified:");
    println!("  - Output overwritten (not sentinel)");
    println!("  - Matches CPU reference (err={max_err:.2e})");
    println!("  - Non-trivial values computed");
    println!("  - Kernel time: {:.3} ms", kernel_time.as_secs_f64() * 1000.0);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_q4_0_larger_matrix() {
    let gpu = GpuDevice::init().expect("GPU init failed");

    // Larger matrix: 128 rows × 1024 cols
    let nrows = 128;
    let ncols = 1024;
    let blocks_per_row = ncols / 32;

    let mut weight_data = Vec::new();
    for row in 0..nrows {
        for b in 0..blocks_per_row {
            let d = f32_to_f16_le(0.02 * ((row % 10) + 1) as f32);
            weight_data.extend_from_slice(&d);
            let mut nibbles = [0u8; 16];
            for i in 0..16 {
                let lo = ((b + i) % 16) as u8;
                let hi = ((b + i + 5) % 16) as u8;
                nibbles[i] = lo | (hi << 4);
            }
            weight_data.extend_from_slice(&nibbles);
        }
    }

    // Random-ish input
    let input: Vec<f32> = (0..ncols).map(|i| (i as f32 * 0.01).sin()).collect();

    // CPU reference
    let mut expected = vec![0.0f32; nrows];
    laiath_core::reference::dequant::dequant_matvec_q4_0(
        &weight_data, &input, &mut expected, nrows, ncols,
    );

    // GPU
    let d_weight = gpu.alloc::<u8>(weight_data.len()).expect("alloc");
    let d_input = gpu.alloc::<f32>(ncols).expect("alloc");
    let d_output = gpu.alloc::<f32>(nrows).expect("alloc");

    d_weight.copy_from_host(&weight_data).expect("h2d");
    d_input.copy_from_host(&input).expect("h2d");
    d_output.copy_from_host(&vec![SENTINEL; nrows]).expect("h2d");

    let start = Instant::now();
    unsafe {
        dequant::dispatch_dequant_matvec(
            dequant::QuantFormat::Q4_0,
            d_weight.as_ptr() as *const u8,
            d_input.as_ptr(),
            d_output.as_mut_ptr(),
            nrows,
            ncols,
        )
        .expect("Q4_0 kernel failed");
    }
    let kernel_time = start.elapsed();

    let mut result = vec![0.0f32; nrows];
    d_output.copy_to_host(&mut result).expect("d2h");

    // Verify not sentinel
    assert!(
        result.iter().all(|&v| v != SENTINEL),
        "Some outputs still sentinel!"
    );

    // Verify correctness
    let mut max_err: f32 = 0.0;
    for i in 0..nrows {
        let err = (result[i] - expected[i]).abs();
        if err > max_err {
            max_err = err;
        }
    }

    println!("Q4_0 128×1024: kernel={:.3}ms, max_err={:.2e}",
             kernel_time.as_secs_f64() * 1000.0, max_err);
    println!("  Sample: GPU[0]={:.4}, CPU[0]={:.4}", result[0], expected[0]);
    println!("  Sample: GPU[63]={:.4}, CPU[63]={:.4}", result[63], expected[63]);

    assert!(max_err < 1e-2, "Q4_0 max error {max_err} exceeds threshold");
    println!("*** PASS ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
