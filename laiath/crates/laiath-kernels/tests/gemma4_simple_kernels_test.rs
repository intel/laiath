// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Stage B.2 acceptance — three simple ESIMD kernels for Gemma 4:
//!
//!   - `laiath_esimd_geglu`         (gate × gelu_tanh(up))
//!   - `laiath_esimd_logit_softcap` (in-place: c * tanh(x/c))
//!   - `laiath_esimd_mul_scalar`    (in-place: x *= s)
//!
//! Each kernel is tested against a CPU reference on a small fixture.
//! Tolerance is bf16-tight (atol = 1e-5 for these single-pass ops).

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise as ew;
use laiath_kernels::gpu::GpuDevice;

/// PyTorch's `gelu(approximate="tanh")`.
fn gelu_tanh_ref(x: f32) -> f32 {
    let k = 0.7978845608028654_f32; // sqrt(2/pi)
    let c = 0.044715_f32;
    let inner = k * (x + c * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

#[test]
fn gemma4_geglu_matches_cpu_reference() {
    let gpu = GpuDevice::init().expect("GPU init");

    // Use a size that exercises both the EPT=64 fast path AND the tail loop.
    let n = 64 * 3 + 17;
    let gate_host: Vec<f32> = (0..n).map(|i| (i as f32) * 0.013 - 1.0).collect();
    let up_host:   Vec<f32> = (0..n).map(|i| (i as f32) * 0.027 - 0.5).collect();

    let gate = gpu.alloc::<f32>(n).expect("alloc gate");
    let up   = gpu.alloc::<f32>(n).expect("alloc up");
    let dst  = gpu.alloc::<f32>(n).expect("alloc dst");
    gate.copy_from_host(&gate_host).expect("h2d gate");
    up.copy_from_host(&up_host).expect("h2d up");

    let rc = unsafe {
        ew::laiath_esimd_geglu(gate.as_ptr(), up.as_ptr(), dst.as_mut_ptr(), n as i32)
    };
    assert_eq!(rc, 0, "geglu kernel returned rc={rc}");
    gpu.sync();

    let mut out = vec![0.0f32; n];
    dst.copy_to_host(&mut out).expect("d2h");

    for i in 0..n {
        let want = gate_host[i] * gelu_tanh_ref(up_host[i]);
        let got = out[i];
        let abs_err = (got - want).abs();
        assert!(
            abs_err < 1e-5,
            "geglu mismatch at i={i}: got={got} want={want} (abs_err={abs_err})"
        );
    }
}

#[test]
fn gemma4_logit_softcap_matches_cpu_reference() {
    let gpu = GpuDevice::init().expect("GPU init");

    let softcap = 30.0_f32;
    let n = 64 * 5 + 9;
    // Mix small, medium, and saturating values.
    let init: Vec<f32> = (0..n).map(|i| {
        let f = (i as f32) - (n as f32) / 2.0;
        f * 0.1
    }).collect();

    let buf = gpu.alloc::<f32>(n).expect("alloc");
    buf.copy_from_host(&init).expect("h2d");

    let rc = unsafe {
        ew::laiath_esimd_logit_softcap(buf.as_mut_ptr(), softcap, n as i32)
    };
    assert_eq!(rc, 0, "logit_softcap kernel returned rc={rc}");
    gpu.sync();

    let mut out = vec![0.0f32; n];
    buf.copy_to_host(&mut out).expect("d2h");

    for i in 0..n {
        let want = softcap * (init[i] / softcap).tanh();
        let got = out[i];
        let abs_err = (got - want).abs();
        assert!(
            abs_err < 1e-5,
            "logit_softcap mismatch at i={i}: got={got} want={want} (abs_err={abs_err})"
        );
    }
}

#[test]
fn gemma4_logit_softcap_saturates_at_softcap() {
    // Sanity: very large positive/negative values clamp toward +/- softcap.
    let gpu = GpuDevice::init().expect("GPU init");
    let softcap = 30.0_f32;
    let init: Vec<f32> = vec![1000.0, -1000.0, 0.0, softcap, -softcap, 5.0];
    let n = init.len();
    let buf = gpu.alloc::<f32>(n).expect("alloc");
    buf.copy_from_host(&init).expect("h2d");
    let rc = unsafe { ew::laiath_esimd_logit_softcap(buf.as_mut_ptr(), softcap, n as i32) };
    assert_eq!(rc, 0);
    gpu.sync();
    let mut out = vec![0.0f32; n];
    buf.copy_to_host(&mut out).expect("d2h");
    // Both ±1000 saturate to within bf16-roundoff of ±softcap.
    assert!((out[0] - softcap).abs() < 1e-3, "+1000 -> {} (expected ~{softcap})", out[0]);
    assert!((out[1] + softcap).abs() < 1e-3, "-1000 -> {} (expected ~{})", out[1], -softcap);
    // Zero stays zero.
    assert!(out[2].abs() < 1e-6, "0 -> {} (expected 0)", out[2]);
}

#[test]
fn gemma4_mul_scalar_matches_cpu_reference() {
    let gpu = GpuDevice::init().expect("GPU init");

    let s = 0.987_f32;
    let n = 64 * 4 + 5;
    let init: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 - 100.0).collect();

    let buf = gpu.alloc::<f32>(n).expect("alloc");
    buf.copy_from_host(&init).expect("h2d");

    let rc = unsafe { ew::laiath_esimd_mul_scalar(buf.as_mut_ptr(), s, n as i32) };
    assert_eq!(rc, 0);
    gpu.sync();

    let mut out = vec![0.0f32; n];
    buf.copy_to_host(&mut out).expect("d2h");

    for i in 0..n {
        let want = init[i] * s;
        let got = out[i];
        let abs_err = (got - want).abs();
        assert!(
            abs_err < 1e-5,
            "mul_scalar mismatch at i={i}: got={got} want={want} (abs_err={abs_err})"
        );
    }
}

#[test]
fn gemma4_geglu_zero_input_zero_output() {
    // Sanity: gate=0 ⇒ output=0 regardless of up.
    let gpu = GpuDevice::init().expect("GPU init");
    let n = 100;
    let gate_host = vec![0.0f32; n];
    let up_host: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01).collect();
    let gate = gpu.alloc::<f32>(n).expect("alloc");
    let up = gpu.alloc::<f32>(n).expect("alloc");
    let dst = gpu.alloc::<f32>(n).expect("alloc");
    gate.copy_from_host(&gate_host).expect("h2d");
    up.copy_from_host(&up_host).expect("h2d");
    let rc = unsafe {
        ew::laiath_esimd_geglu(gate.as_ptr(), up.as_ptr(), dst.as_mut_ptr(), n as i32)
    };
    assert_eq!(rc, 0);
    gpu.sync();
    let mut out = vec![0.0f32; n];
    dst.copy_to_host(&mut out).expect("d2h");
    for (i, v) in out.iter().enumerate() {
        assert_eq!(*v, 0.0, "geglu(0, *) at i={i} should be 0, got {v}");
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
