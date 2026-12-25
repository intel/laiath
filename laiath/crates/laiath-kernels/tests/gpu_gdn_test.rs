// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration test: Gated DeltaNet SYCL kernel on Intel iGPU.
//!
//! Run: cargo test -p laiath-kernels --features sycl --release --test gpu_gdn_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use laiath_kernels::gated_delta_net;
use laiath_kernels::gpu::GpuDevice;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_gdn_basic() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let n_tokens = 4;
    let n_heads = 2;
    let s_k = 128;
    let s_v = 128;
    let scale = 1.0 / (s_k as f32).sqrt();

    let q_size = n_tokens * n_heads * s_k;
    let v_size = n_tokens * n_heads * s_v;
    let state_size = n_heads * s_k * s_v;
    let dst_size = n_tokens * n_heads * s_v;

    let q: Vec<f32> = (0..q_size).map(|i| ((i as f32) * 0.01).sin() * 0.1).collect();
    let k: Vec<f32> = (0..q_size).map(|i| ((i as f32) * 0.013).cos() * 0.1).collect();
    let v: Vec<f32> = (0..v_size).map(|i| ((i as f32) * 0.007).sin()).collect();
    let g: Vec<f32> = vec![-0.1; n_tokens * n_heads];
    let beta: Vec<f32> = vec![0.5; n_tokens * n_heads];

    // CPU reference
    let mut state_cpu = vec![0.0f32; state_size];
    let mut dst_cpu = vec![0.0f32; dst_size];
    laiath_core::reference::gated_delta_net::gated_delta_net(
        &q, &k, &v, &g, &beta, &mut state_cpu, &mut dst_cpu,
        n_tokens, n_heads, s_k, s_v,
    );

    // GPU
    let d_q = gpu.alloc::<f32>(q_size).expect("alloc");
    let d_k = gpu.alloc::<f32>(q_size).expect("alloc");
    let d_v = gpu.alloc::<f32>(v_size).expect("alloc");
    let d_g = gpu.alloc::<f32>(n_tokens * n_heads).expect("alloc");
    let d_beta = gpu.alloc::<f32>(n_tokens * n_heads).expect("alloc");
    let d_state = gpu.alloc::<f32>(state_size).expect("alloc");
    let d_dst = gpu.alloc::<f32>(dst_size).expect("alloc");

    d_q.copy_from_host(&q).expect("h2d");
    d_k.copy_from_host(&k).expect("h2d");
    d_v.copy_from_host(&v).expect("h2d");
    d_g.copy_from_host(&g).expect("h2d");
    d_beta.copy_from_host(&beta).expect("h2d");
    d_state.copy_from_host(&vec![0.0f32; state_size]).expect("h2d");
    d_dst.copy_from_host(&vec![0.0f32; dst_size]).expect("h2d");

    let rc = unsafe {
        gated_delta_net::laiath_gated_delta_net(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(),
            d_g.as_ptr(), d_beta.as_ptr(),
            d_state.as_mut_ptr(), d_dst.as_mut_ptr(),
            n_tokens as i32, n_heads as i32, n_heads as i32,
            s_k as i32, s_v as i32, scale,
        )
    };
    assert_eq!(rc, 0, "gdn kernel failed");

    let mut result = vec![0.0f32; dst_size];
    d_dst.copy_to_host(&mut result).expect("d2h");

    let mut state_gpu = vec![0.0f32; state_size];
    d_state.copy_to_host(&mut state_gpu).expect("d2h");

    let max_err: f32 = result.iter().zip(dst_cpu.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    let state_err: f32 = state_gpu.iter().zip(state_cpu.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);

    println!("GDN basic: output max_err={:.2e}, state max_err={:.2e}", max_err, state_err);
    assert!(max_err < 1e-3, "output {max_err}");
    assert!(state_err < 1e-3, "state {state_err}");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_gdn_qwen_dims() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let n_tokens = 8;
    let n_heads = 32; // all heads unified
    let s_k = 128;
    let s_v = 128;
    let scale = 1.0 / (s_k as f32).sqrt();

    let q_size = n_tokens * n_heads * s_k;
    let v_size = n_tokens * n_heads * s_v;
    let state_size = n_heads * s_k * s_v;
    let dst_size = n_tokens * n_heads * s_v;

    let q: Vec<f32> = (0..q_size).map(|i| ((i as f32) * 0.001).sin() * 0.5).collect();
    let k: Vec<f32> = (0..q_size).map(|i| ((i as f32) * 0.0013).cos() * 0.5).collect();
    let v: Vec<f32> = (0..v_size).map(|i| ((i as f32) * 0.0007).sin() * 2.0).collect();
    let g: Vec<f32> = (0..n_tokens * n_heads).map(|i| -0.05 - (i as f32) * 0.001).collect();
    let beta: Vec<f32> = vec![0.3; n_tokens * n_heads];

    let mut state_cpu = vec![0.0f32; state_size];
    let mut dst_cpu = vec![0.0f32; dst_size];
    laiath_core::reference::gated_delta_net::gated_delta_net(
        &q, &k, &v, &g, &beta, &mut state_cpu, &mut dst_cpu,
        n_tokens, n_heads, s_k, s_v,
    );

    let d_q = gpu.alloc::<f32>(q_size).expect("alloc");
    let d_k = gpu.alloc::<f32>(q_size).expect("alloc");
    let d_v = gpu.alloc::<f32>(v_size).expect("alloc");
    let d_g = gpu.alloc::<f32>(n_tokens * n_heads).expect("alloc");
    let d_beta = gpu.alloc::<f32>(n_tokens * n_heads).expect("alloc");
    let d_state = gpu.alloc::<f32>(state_size).expect("alloc");
    let d_dst = gpu.alloc::<f32>(dst_size).expect("alloc");

    d_q.copy_from_host(&q).expect("h2d");
    d_k.copy_from_host(&k).expect("h2d");
    d_v.copy_from_host(&v).expect("h2d");
    d_g.copy_from_host(&g).expect("h2d");
    d_beta.copy_from_host(&beta).expect("h2d");
    d_state.copy_from_host(&vec![0.0f32; state_size]).expect("h2d");
    d_dst.copy_from_host(&vec![0.0f32; dst_size]).expect("h2d");

    let rc = unsafe {
        gated_delta_net::laiath_gated_delta_net(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(),
            d_g.as_ptr(), d_beta.as_ptr(),
            d_state.as_mut_ptr(), d_dst.as_mut_ptr(),
            n_tokens as i32, n_heads as i32, n_heads as i32,
            s_k as i32, s_v as i32, scale,
        )
    };
    assert_eq!(rc, 0);

    let mut result = vec![0.0f32; dst_size];
    d_dst.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(dst_cpu.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);

    println!("GDN Qwen (tok={}, heads={}, s={}): max_err={:.2e}", n_tokens, n_heads, s_k, max_err);
    assert!(max_err < 1e-2, "output {max_err}");
    println!("*** PASS ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
