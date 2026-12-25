// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! fix (b) localization: byte-diff the multi-M verify conv+split+gate+sigmoid
//! fuse (`laiath_conv1d_silu_split_gate_sigmoid_bf16_verify_m`, ONE launch over
//! M tokens) against M sequential seq=1 calls of
//! `laiath_conv1d_silu_split_gate_sigmoid_bf16` (exactly what golden AR
//! decode_step_fast runs per token, ping-ponging conv state).
//!
//! If the two diverge, this reproduces the MTP-verify≠AR conv contribution the
//! server A/B (LAIATH_VERIFY_CONV_PERTOKEN) exposed — deterministically, no
//! model noise. Compares q_exp / k_exp / v / gate_out / beta_out per token.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/2026.1/bin:$PATH"
//!   cargo test -p laiath-kernels --features sycl --release \
//!       --test gpu_conv_verify_m_equiv_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::GpuDevice;

fn f32_to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b.wrapping_add(0x7FFF + ((b >> 16) & 1))) >> 16) as u16
}
fn bf16_to_f32(v: u16) -> f32 { f32::from_bits((v as u32) << 16) }

#[test]
fn test_conv_verify_m_matches_sequential_seq1() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Qwen3.6 GDN shape.
    const N_QK: usize = 16;
    const N_V: usize = 32;
    const S_K: usize = 128;
    const M: usize = 4;
    let q_dim = N_QK * S_K;
    let k_dim = N_QK * S_K;
    let v_dim = N_V * S_K;
    let qkv_dim = q_dim + k_dim + v_dim;
    let exp_dim = N_V * S_K;

    // Seeded inputs.
    let mut input = vec![0u16; M * qkv_dim];
    for t in 0..M {
        for c in 0..qkv_dim {
            let x = ((c as f32) * 0.001 + t as f32 * 0.03).sin() * 0.5;
            input[t * qkv_dim + c] = f32_to_bf16(x);
        }
    }
    let mut conv_state = vec![0u16; qkv_dim * 3];
    for i in 0..qkv_dim * 3 {
        conv_state[i] = f32_to_bf16(((i as f32) * 0.0007).cos() * 0.3);
    }
    let conv_weight: Vec<f32> = (0..qkv_dim * 4).map(|i| ((i as f32) * 0.0003).sin() * 0.2).collect();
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

    // ---- Reference: M sequential seq=1 calls, ping-pong conv state. ----
    let d_cw = gpu.alloc::<f32>(conv_weight.len()).unwrap(); d_cw.copy_from_host(&conv_weight).unwrap();
    let d_ssm = gpu.alloc::<f32>(N_V).unwrap(); d_ssm.copy_from_host(&ssm_a).unwrap();
    let d_dtb = gpu.alloc::<f32>(N_V).unwrap(); d_dtb.copy_from_host(&dt_bias).unwrap();

    let mut ref_qexp = vec![0u16; M * exp_dim];
    let mut ref_kexp = vec![0u16; M * exp_dim];
    let mut ref_v = vec![0u16; M * v_dim];
    let mut ref_gate = vec![0u16; M * N_V];
    let mut ref_beta = vec![0u16; M * N_V];
    {
        let mut cur = gpu.alloc::<u16>(qkv_dim * 3).unwrap(); cur.copy_from_host(&conv_state).unwrap();
        let mut nxt = gpu.alloc::<u16>(qkv_dim * 3).unwrap();
        for t in 0..M {
            let d_in = gpu.alloc::<u16>(qkv_dim).unwrap();
            d_in.copy_from_host(&input[t * qkv_dim..(t + 1) * qkv_dim]).unwrap();
            let d_q = gpu.alloc::<u16>(exp_dim).unwrap();
            let d_k = gpu.alloc::<u16>(exp_dim).unwrap();
            let d_v = gpu.alloc::<u16>(v_dim).unwrap();
            let d_al = gpu.alloc::<u16>(N_V).unwrap();
            d_al.copy_from_host(&alpha[t * N_V..(t + 1) * N_V]).unwrap();
            let d_bi = gpu.alloc::<u16>(N_V).unwrap();
            d_bi.copy_from_host(&beta_in[t * N_V..(t + 1) * N_V]).unwrap();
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
            assert_eq!(rc, 0, "seq=1 conv failed at t={t}");
            d_q.copy_to_host(&mut ref_qexp[t * exp_dim..(t + 1) * exp_dim]).unwrap();
            d_k.copy_to_host(&mut ref_kexp[t * exp_dim..(t + 1) * exp_dim]).unwrap();
            d_v.copy_to_host(&mut ref_v[t * v_dim..(t + 1) * v_dim]).unwrap();
            d_gate.copy_to_host(&mut ref_gate[t * N_V..(t + 1) * N_V]).unwrap();
            d_bo.copy_to_host(&mut ref_beta[t * N_V..(t + 1) * N_V]).unwrap();
            std::mem::swap(&mut cur, &mut nxt);
        }
    }

    // ---- Test: ONE _verify_m launch over M tokens. ----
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
    let mut t_qexp = vec![0u16; M * exp_dim]; d_qexp.copy_to_host(&mut t_qexp).unwrap();
    let mut t_kexp = vec![0u16; M * exp_dim]; d_kexp.copy_to_host(&mut t_kexp).unwrap();
    let mut t_v = vec![0u16; M * v_dim]; d_v.copy_to_host(&mut t_v).unwrap();
    let mut t_gate = vec![0u16; M * N_V]; d_gate.copy_to_host(&mut t_gate).unwrap();
    let mut t_beta = vec![0u16; M * N_V]; d_bo.copy_to_host(&mut t_beta).unwrap();

    let cmp = |name: &str, a: &[u16], b: &[u16], per: usize| -> usize {
        let mut total = 0;
        for t in 0..M {
            let mut d = 0usize; let mut maxabs = 0f32;
            for i in 0..per {
                let x = a[t * per + i]; let y = b[t * per + i];
                if x != y { d += 1; let e = (bf16_to_f32(x) - bf16_to_f32(y)).abs(); if e > maxabs { maxabs = e; } }
            }
            if d > 0 { println!("  {name} t={t}: {d}/{per} diffs, max_abs={maxabs:.4e}"); }
            total += d;
        }
        total
    };
    println!("--- _verify_m vs M sequential seq=1 ---");
    let dq = cmp("q_exp", &ref_qexp, &t_qexp, exp_dim);
    let dk = cmp("k_exp", &ref_kexp, &t_kexp, exp_dim);
    let dv = cmp("v    ", &ref_v, &t_v, v_dim);
    let dg = cmp("gate ", &ref_gate, &t_gate, N_V);
    let db = cmp("beta ", &ref_beta, &t_beta, N_V);
    println!("TOTAL diffs: q_exp={dq} k_exp={dk} v={dv} gate={dg} beta={db}");
    assert_eq!(dq + dk + dv + dg + db, 0,
        "_verify_m diverges from M sequential seq=1 conv (this is the fix-(b) conv contribution)");
    println!("[conv-verify-m] PASS — byte-identical to sequential seq=1");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
