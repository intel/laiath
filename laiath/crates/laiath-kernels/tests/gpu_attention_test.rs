// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration test: GQA Attention SYCL kernel on Intel iGPU.
//!
//! Run: cargo test -p laiath-kernels --features sycl --release --test gpu_attention_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use laiath_kernels::attention;
use laiath_kernels::gpu::GpuDevice;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_gqa_attention_basic() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Small test: seq_len=8, 2 Q heads, 1 KV head, head_dim=64
    let seq_len = 8;
    let n_q_heads = 2;
    let n_kv_heads = 1;
    let head_dim = 64;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let q_size = seq_len * n_q_heads * head_dim;
    let kv_size = seq_len * n_kv_heads * head_dim;

    let q: Vec<f32> = (0..q_size).map(|i| ((i as f32) * 0.01).sin()).collect();
    let k: Vec<f32> = (0..kv_size).map(|i| ((i as f32) * 0.013).cos()).collect();
    let v: Vec<f32> = (0..kv_size).map(|i| ((i as f32) * 0.007).sin()).collect();

    // CPU reference
    let mut expected = vec![0.0f32; q_size];
    laiath_core::reference::attention::gqa_attention(
        &q, &k, &v, &mut expected, seq_len, n_q_heads, n_kv_heads, head_dim, 0,
    );

    // GPU
    let d_q = gpu.alloc::<f32>(q_size).expect("alloc");
    let d_k = gpu.alloc::<f32>(kv_size).expect("alloc");
    let d_v = gpu.alloc::<f32>(kv_size).expect("alloc");
    let d_dst = gpu.alloc::<f32>(q_size).expect("alloc");

    d_q.copy_from_host(&q).expect("h2d");
    d_k.copy_from_host(&k).expect("h2d");
    d_v.copy_from_host(&v).expect("h2d");
    d_dst.copy_from_host(&vec![0.0f32; q_size]).expect("h2d");

    let rc = unsafe {
        attention::laiath_gqa_attention(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_dst.as_mut_ptr(),
            seq_len as i32, seq_len as i32,
            n_q_heads as i32, n_kv_heads as i32, head_dim as i32, scale, 0,
        )
    };
    assert_eq!(rc, 0, "gqa_attention kernel failed");

    let mut result = vec![0.0f32; q_size];
    d_dst.copy_to_host(&mut result).expect("d2h");

    let mut max_err: f32 = 0.0;
    let mut max_err_idx = 0;
    for i in 0..q_size {
        let err = (result[i] - expected[i]).abs();
        if err > max_err {
            max_err = err;
            max_err_idx = i;
        }
    }

    println!("GQA Attention (seq={}, q_heads={}, kv_heads={}, dim={}):",
             seq_len, n_q_heads, n_kv_heads, head_dim);
    println!("  max_err={:.2e} at [{}]", max_err, max_err_idx);
    println!("  Sample: GPU[0]={:.6}, CPU[0]={:.6}", result[0], expected[0]);
    assert!(max_err < 1e-4, "max error {max_err} exceeds threshold");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_gqa_attention_qwen_dims() {
    // Qwen3.5 dimensions: 16 Q heads, 2 KV heads, head_dim=256
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let seq_len = 16;
    let n_q_heads = 16;
    let n_kv_heads = 2;
    let head_dim = 256;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let q_size = seq_len * n_q_heads * head_dim;
    let kv_size = seq_len * n_kv_heads * head_dim;

    let q: Vec<f32> = (0..q_size).map(|i| ((i as f32) * 0.001).sin() * 0.5).collect();
    let k: Vec<f32> = (0..kv_size).map(|i| ((i as f32) * 0.0013).cos() * 0.5).collect();
    let v: Vec<f32> = (0..kv_size).map(|i| ((i as f32) * 0.0007).sin()).collect();

    // CPU reference
    let mut expected = vec![0.0f32; q_size];
    laiath_core::reference::attention::gqa_attention(
        &q, &k, &v, &mut expected, seq_len, n_q_heads, n_kv_heads, head_dim, 0,
    );

    // GPU
    let d_q = gpu.alloc::<f32>(q_size).expect("alloc");
    let d_k = gpu.alloc::<f32>(kv_size).expect("alloc");
    let d_v = gpu.alloc::<f32>(kv_size).expect("alloc");
    let d_dst = gpu.alloc::<f32>(q_size).expect("alloc");

    d_q.copy_from_host(&q).expect("h2d");
    d_k.copy_from_host(&k).expect("h2d");
    d_v.copy_from_host(&v).expect("h2d");
    d_dst.copy_from_host(&vec![0.0f32; q_size]).expect("h2d");

    let rc = unsafe {
        attention::laiath_gqa_attention(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_dst.as_mut_ptr(),
            seq_len as i32, seq_len as i32,
            n_q_heads as i32, n_kv_heads as i32, head_dim as i32, scale, 0,
        )
    };
    assert_eq!(rc, 0, "gqa_attention kernel failed");

    let mut result = vec![0.0f32; q_size];
    d_dst.copy_to_host(&mut result).expect("d2h");

    let mut max_err: f32 = 0.0;
    let mut max_err_idx = 0;
    let mut sum_sq: f64 = 0.0;
    for i in 0..q_size {
        let err = (result[i] - expected[i]).abs();
        sum_sq += (err as f64) * (err as f64);
        if err > max_err {
            max_err = err;
            max_err_idx = i;
        }
    }
    let rmse = (sum_sq / q_size as f64).sqrt();

    let d = max_err_idx % head_dim;
    let h = (max_err_idx / head_dim) % n_q_heads;
    let t = max_err_idx / (n_q_heads * head_dim);

    println!("GQA Attention Qwen dims (seq={}, q_heads={}, kv_heads={}, dim={}):",
             seq_len, n_q_heads, n_kv_heads, head_dim);
    println!("  max_err={:.2e} (token={t}, head={h}, dim={d})", max_err);
    println!("  RMSE={:.2e}", rmse);
    println!("  Worst: GPU={:.6}, CPU={:.6}", result[max_err_idx], expected[max_err_idx]);
    assert!(max_err < 1e-3, "max error {max_err} exceeds threshold");
    println!("*** PASS ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
