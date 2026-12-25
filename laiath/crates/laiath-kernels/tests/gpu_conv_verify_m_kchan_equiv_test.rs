// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Decisive K-channel repro for the MTP-verify≠AR GDN divergence.
//!
//! Background: at the reasoning→tool-call transition the batched verify (m>=2)
//! recurrence INPUT row-0 diverges from golden AR (m=1): k_expanded cos ~0.56
//! (worst), q_expanded ~0.97, v ~0.998, gate/beta bit-identical. The existing
//! `gpu_conv_verify_m_equiv_test.rs` uses smooth seeded inputs and PASSES, so it
//! misses whatever is data-dependent.
//!
//! This test isolates the KERNEL question from the INPUT question: it feeds
//! BYTE-IDENTICAL inputs (including adversarial large-magnitude K-channel
//! activations that push conv-acc through the SiLU saturation / bf16 rounding
//! boundaries) to BOTH
//!   * `laiath_conv1d_silu_split_gate_sigmoid_bf16`          (AR m=1)
//!   * `laiath_conv1d_silu_split_gate_sigmoid_bf16_verify_m` (verify, row 0)
//!     and asserts k_exp / q_exp / v row-0 are byte-identical.
//!
//! If this PASSES, the two kernels are NOT the divergence source for row 0 given
//! identical inputs — the production divergence must live in the conv INPUT
//! (upstream qkv_bf16), not these kernels.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/2026.1/bin:$PATH"
//!   cargo test -p laiath-kernels --features sycl --release \
//!       --test gpu_conv_verify_m_kchan_equiv_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::GpuDevice;

fn f32_to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b.wrapping_add(0x7FFF + ((b >> 16) & 1))) >> 16) as u16
}
fn bf16_to_f32(v: u16) -> f32 { f32::from_bits((v as u32) << 16) }

/// Adversarial input generator: large-magnitude, sign-alternating K channels
/// that drive conv acc near SiLU's steep region and bf16-round boundaries.
fn adversarial(t: usize, c: usize, q_dim: usize, k_dim: usize) -> f32 {
    let base = ((c as f32) * 0.017 + t as f32 * 0.11).sin();
    if c >= q_dim && c < q_dim + k_dim {
        // K channels: push magnitude up + alternate sign per lane.
        let s = if (c & 1) == 0 { 1.0 } else { -1.0 };
        s * (2.5 + 3.0 * base) // range roughly [-0.5, 5.5]/[0.5,-5.5]
    } else {
        0.4 * base
    }
}

#[test]
fn test_conv_verify_m_kchan_byte_identical_row0() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Qwen3.6-35B-A3B GDN shape (task): n_v_heads=32, s_k=s_v=128, n_qk=16.
    const N_QK: usize = 16;
    const N_V: usize = 32;
    const S_K: usize = 128;
    const M: usize = 3; // batched verify M=3 (task repro)
    let q_dim = N_QK * S_K;
    let k_dim = N_QK * S_K;
    let v_dim = N_V * S_K;
    let qkv_dim = q_dim + k_dim + v_dim;
    let exp_dim = N_V * S_K;

    // Adversarial per-token conv input.
    let mut input = vec![0u16; M * qkv_dim];
    for t in 0..M {
        for c in 0..qkv_dim {
            input[t * qkv_dim + c] = f32_to_bf16(adversarial(t, c, q_dim, k_dim));
        }
    }
    // Non-trivial conv state (also adversarial in K range).
    let mut conv_state = vec![0u16; qkv_dim * 3];
    for c in 0..qkv_dim {
        for j in 0..3 {
            conv_state[c * 3 + j] = f32_to_bf16(adversarial(j, c, q_dim, k_dim) * 0.5);
        }
    }
    // Conv weights spanning both signs, moderate magnitude.
    let conv_weight: Vec<f32> =
        (0..qkv_dim * 4).map(|i| ((i as f32) * 0.0009).sin() * 0.6).collect();
    let ssm_a: Vec<f32> = (0..N_V).map(|i| 0.5 + (i as f32) * 0.001).collect();
    let dt_bias: Vec<f32> = (0..N_V).map(|i| -0.1 + (i as f32) * 0.002).collect();
    let mut alpha = vec![0u16; M * N_V];
    let mut beta_in = vec![0u16; M * N_V];
    for t in 0..M {
        for i in 0..N_V {
            alpha[t * N_V + i] = f32_to_bf16(0.1 + (i as f32) * 0.003 + t as f32 * 0.01);
            beta_in[t * N_V + i] = f32_to_bf16(0.2 + (i as f32) * 0.002 - t as f32 * 0.005);
        }
    }

    let d_cw = gpu.alloc::<f32>(conv_weight.len()).unwrap();
    d_cw.copy_from_host(&conv_weight).unwrap();
    let d_ssm = gpu.alloc::<f32>(N_V).unwrap(); d_ssm.copy_from_host(&ssm_a).unwrap();
    let d_dtb = gpu.alloc::<f32>(N_V).unwrap(); d_dtb.copy_from_host(&dt_bias).unwrap();

    // ---- Golden: single AR m=1 call on TOKEN 0 only. ----
    let mut g_qexp = vec![0u16; exp_dim];
    let mut g_kexp = vec![0u16; exp_dim];
    let mut g_v = vec![0u16; v_dim];
    let mut g_gate = vec![0u16; N_V];
    let mut g_beta = vec![0u16; N_V];
    {
        let cur = gpu.alloc::<u16>(qkv_dim * 3).unwrap(); cur.copy_from_host(&conv_state).unwrap();
        let nxt = gpu.alloc::<u16>(qkv_dim * 3).unwrap();
        let d_in = gpu.alloc::<u16>(qkv_dim).unwrap();
        d_in.copy_from_host(&input[0..qkv_dim]).unwrap();
        let d_q = gpu.alloc::<u16>(exp_dim).unwrap();
        let d_k = gpu.alloc::<u16>(exp_dim).unwrap();
        let d_v = gpu.alloc::<u16>(v_dim).unwrap();
        let d_al = gpu.alloc::<u16>(N_V).unwrap(); d_al.copy_from_host(&alpha[0..N_V]).unwrap();
        let d_bi = gpu.alloc::<u16>(N_V).unwrap(); d_bi.copy_from_host(&beta_in[0..N_V]).unwrap();
        let d_gate = gpu.alloc::<u16>(N_V).unwrap();
        let d_bo = gpu.alloc::<u16>(N_V).unwrap();
        let rc = unsafe {
            ew::laiath_conv1d_silu_split_gate_sigmoid_bf16(
                cur.as_ptr(), d_in.as_ptr(), d_cw.as_ptr(),
                nxt.as_mut_ptr(),
                d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(),
                d_al.as_ptr(), d_ssm.as_ptr(), d_dtb.as_ptr(),
                d_gate.as_mut_ptr(),
                d_bi.as_ptr(), d_bo.as_mut_ptr(),
                N_QK as i32, N_V as i32, S_K as i32,
            )
        };
        assert_eq!(rc, 0, "AR m=1 conv failed");
        d_q.copy_to_host(&mut g_qexp).unwrap();
        d_k.copy_to_host(&mut g_kexp).unwrap();
        d_v.copy_to_host(&mut g_v).unwrap();
        d_gate.copy_to_host(&mut g_gate).unwrap();
        d_bo.copy_to_host(&mut g_beta).unwrap();
    }

    // ---- Verify: ONE _verify_m launch over M tokens; compare ROW 0. ----
    let d_state = gpu.alloc::<u16>(qkv_dim * 3).unwrap(); d_state.copy_from_host(&conv_state).unwrap();
    let d_input = gpu.alloc::<u16>(M * qkv_dim).unwrap(); d_input.copy_from_host(&input).unwrap();
    let d_new = gpu.alloc::<u16>(qkv_dim * 3).unwrap();
    let d_pertok = gpu.alloc::<u16>(M * qkv_dim * 3).unwrap();
    let d_qexp = gpu.alloc::<u16>(M * exp_dim).unwrap();
    let d_kexp = gpu.alloc::<u16>(M * exp_dim).unwrap();
    let d_v = gpu.alloc::<u16>(M * v_dim).unwrap();
    let d_al = gpu.alloc::<u16>(M * N_V).unwrap(); d_al.copy_from_host(&alpha).unwrap();
    let d_bi = gpu.alloc::<u16>(M * N_V).unwrap(); d_bi.copy_from_host(&beta_in).unwrap();
    let d_gate = gpu.alloc::<u16>(M * N_V).unwrap();
    let d_bo = gpu.alloc::<u16>(M * N_V).unwrap();
    let rc = unsafe {
        ew::laiath_conv1d_silu_split_gate_sigmoid_bf16_verify_m(
            d_state.as_ptr(), d_input.as_ptr(), d_cw.as_ptr(),
            d_new.as_mut_ptr(), d_pertok.as_mut_ptr(),
            d_qexp.as_mut_ptr(), d_kexp.as_mut_ptr(), d_v.as_mut_ptr(),
            d_al.as_ptr(), d_ssm.as_ptr(), d_dtb.as_ptr(),
            d_gate.as_mut_ptr(),
            d_bi.as_ptr(), d_bo.as_mut_ptr(),
            N_QK as i32, N_V as i32, S_K as i32, M as i32,
        )
    };
    assert_eq!(rc, 0, "_verify_m failed");
    let mut v_qexp = vec![0u16; exp_dim]; d_qexp.copy_to_host(&mut v_qexp).unwrap(); // row 0
    let mut v_kexp = vec![0u16; exp_dim]; d_kexp.copy_to_host(&mut v_kexp).unwrap();
    let mut v_v = vec![0u16; v_dim]; d_v.copy_to_host(&mut v_v).unwrap();
    let mut v_gate = vec![0u16; N_V]; d_gate.copy_to_host(&mut v_gate).unwrap();
    let mut v_beta = vec![0u16; N_V]; d_bo.copy_to_host(&mut v_beta).unwrap();

    let cmp = |name: &str, a: &[u16], b: &[u16]| -> (usize, f32) {
        let mut d = 0usize; let mut maxabs = 0f32;
        for i in 0..a.len() {
            if a[i] != b[i] {
                d += 1;
                let e = (bf16_to_f32(a[i]) - bf16_to_f32(b[i])).abs();
                if e > maxabs { maxabs = e; }
            }
        }
        println!("  {name}: {d}/{} diffs, max_abs={maxabs:.4e}", a.len());
        (d, maxabs)
    };

    println!("--- row-0: AR m=1 vs verify_m (adversarial K channels) ---");
    let (dq, _) = cmp("q_exp", &g_qexp, &v_qexp);
    let (dk, _) = cmp("k_exp", &g_kexp, &v_kexp);
    let (dv, _) = cmp("v    ", &g_v, &v_v);
    let (dg, _) = cmp("gate ", &g_gate, &v_gate);
    let (db, _) = cmp("beta ", &g_beta, &v_beta);
    assert_eq!(dq + dk + dv + dg + db, 0,
        "row-0 diverges between AR m=1 and verify_m under IDENTICAL inputs — \
         the kernels themselves are the bug");
    println!("[kchan] PASS — row-0 byte-identical AR m=1 vs verify_m under identical inputs");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
