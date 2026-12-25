// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! CB Phase 4b Step 9: math-equivalence test for the BATCH-N + multi-M
//! conv1d_silu_split_gate_sigmoid mega-fuse kernel.
//!
//! Verifies `laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m` produces
//! output bit-identical (per session, per token, per element) to running the
//! single-session `_bf16` mega-fuse kernel `seq_q[i]` times sequentially per
//! session, with the rolling 3-tap conv state carried across calls.
//!
//! With heterogeneous seq_q[i], this catches per-session offset arithmetic
//! bugs in the gather/scatter of the flat M_total layout AND the rolling
//! conv state ordering across the inner M loop.
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!       --test gpu_conv1d_silu_batch_n_m_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0;
use laiath_kernels::gpu::GpuDevice;

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let rounding_bias = 0x7FFFu32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

#[test]
fn test_gpu_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_equivalence() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let seq_q: [usize; 4] = [2, 3, 4, 1];
    let n_batch: usize = seq_q.len();
    let m_total: usize = seq_q.iter().sum();
    let cumsum: Vec<i32> = {
        let mut v = vec![0i32; n_batch + 1];
        for i in 0..n_batch { v[i + 1] = v[i] + seq_q[i] as i32; }
        v
    };
    let seq_q_i32: Vec<i32> = seq_q.iter().map(|&s| s as i32).collect();

    const N_QK_HEADS: i32 = 16;
    const N_V_HEADS: i32 = 32;
    const S_K: i32 = 128;
    let q_dim = (N_QK_HEADS * S_K) as usize;
    let k_dim = q_dim;
    let v_dim = (N_V_HEADS * S_K) as usize;
    let qkv_dim = q_dim + k_dim + v_dim;
    let exp_dim = (N_V_HEADS * S_K) as usize;
    let n_v_heads_us = N_V_HEADS as usize;

    // Generate per-token inputs flat across sessions.
    let mut input = vec![0u16; m_total * qkv_dim];
    let mut alpha = vec![0u16; m_total * n_v_heads_us];
    let mut beta = vec![0u16; m_total * n_v_heads_us];
    let mut init_state = vec![0u16; n_batch * qkv_dim * 3];
    for b in 0..n_batch {
        let seed = (b as f32 + 1.0) * 0.013;
        let t_off = cumsum[b] as usize;
        for t_local in 0..seq_q[b] {
            let t = t_off + t_local;
            for c in 0..qkv_dim {
                input[t * qkv_dim + c] = f32_to_bf16(((c as f32) * 0.001 + seed + t_local as f32 * 0.07).sin() * 0.5);
            }
            for h in 0..n_v_heads_us {
                alpha[t * n_v_heads_us + h] = f32_to_bf16(0.1 + seed + h as f32 * 0.001);
                beta[t * n_v_heads_us + h] = f32_to_bf16(0.2 - seed + h as f32 * 0.0007);
            }
        }
        for c in 0..qkv_dim {
            init_state[b * qkv_dim * 3 + c * 3 + 0] = f32_to_bf16((c as f32 * 0.0011 + seed).cos() * 0.3);
            init_state[b * qkv_dim * 3 + c * 3 + 1] = f32_to_bf16((c as f32 * 0.0017 + seed).sin() * 0.3);
            init_state[b * qkv_dim * 3 + c * 3 + 2] = f32_to_bf16((c as f32 * 0.0023 + seed).cos() * 0.2);
        }
    }
    let conv_weight: Vec<f32> = (0..qkv_dim * 4).map(|i| ((i as f32) * 0.0001).sin() * 0.1).collect();
    let ssm_a: Vec<f32> = (0..n_v_heads_us).map(|i| -((i as f32) * 0.01 + 0.5).abs()).collect();
    let dt_bias: Vec<f32> = (0..n_v_heads_us).map(|i| (i as f32) * 0.001).collect();

    // Upload shared weights to GPU.
    let d_conv_w = gpu.alloc::<f32>(qkv_dim * 4).unwrap();
    d_conv_w.copy_from_host(&conv_weight).unwrap();
    let d_ssm_a = gpu.alloc::<f32>(n_v_heads_us).unwrap();
    d_ssm_a.copy_from_host(&ssm_a).unwrap();
    let d_dt_bias = gpu.alloc::<f32>(n_v_heads_us).unwrap();
    d_dt_bias.copy_from_host(&dt_bias).unwrap();

    // ----- Reference: per-session, per-token sequential calls of the M=1 mega-fuse. -----
    // Carries rolling state across the M loop within each session.
    let mut ref_state = init_state.clone();
    let mut ref_q_exp = vec![0u16; m_total * exp_dim];
    let mut ref_k_exp = vec![0u16; m_total * exp_dim];
    let mut ref_v = vec![0u16; m_total * v_dim];
    let mut ref_gate_out = vec![0u16; m_total * n_v_heads_us];
    let mut ref_beta_out = vec![0u16; m_total * n_v_heads_us];

    for b in 0..n_batch {
        // Track this session's rolling state across its M loop.
        let s_off = b * qkv_dim * 3;
        let mut cur_state = ref_state[s_off .. s_off + qkv_dim * 3].to_vec();
        for t_local in 0..seq_q[b] {
            let t = (cumsum[b] as usize) + t_local;

            // Allocate device buffers for ONE token of session b.
            let d_state = gpu.alloc::<u16>(qkv_dim * 3).unwrap();
            d_state.copy_from_host(&cur_state).unwrap();
            let d_input = gpu.alloc::<u16>(qkv_dim).unwrap();
            d_input.copy_from_host(&input[t * qkv_dim .. (t + 1) * qkv_dim]).unwrap();
            let d_new_state = gpu.alloc::<u16>(qkv_dim * 3).unwrap();
            let d_q_exp = gpu.alloc::<u16>(exp_dim).unwrap();
            let d_k_exp = gpu.alloc::<u16>(exp_dim).unwrap();
            let d_v = gpu.alloc::<u16>(v_dim).unwrap();
            let d_alpha = gpu.alloc::<u16>(n_v_heads_us).unwrap();
            d_alpha.copy_from_host(&alpha[t * n_v_heads_us .. (t + 1) * n_v_heads_us]).unwrap();
            let d_gate_out = gpu.alloc::<u16>(n_v_heads_us).unwrap();
            let d_beta_in = gpu.alloc::<u16>(n_v_heads_us).unwrap();
            d_beta_in.copy_from_host(&beta[t * n_v_heads_us .. (t + 1) * n_v_heads_us]).unwrap();
            let d_beta_out = gpu.alloc::<u16>(n_v_heads_us).unwrap();

            let rc = unsafe {
                elementwise_q4_0::laiath_conv1d_silu_split_gate_sigmoid_bf16(
                    d_state.as_ptr(), d_input.as_ptr(), d_conv_w.as_ptr(),
                    d_new_state.as_mut_ptr(),
                    d_q_exp.as_mut_ptr(), d_k_exp.as_mut_ptr(), d_v.as_mut_ptr(),
                    d_alpha.as_ptr(), d_ssm_a.as_ptr(), d_dt_bias.as_ptr(),
                    d_gate_out.as_mut_ptr(),
                    d_beta_in.as_ptr(), d_beta_out.as_mut_ptr(),
                    N_QK_HEADS, N_V_HEADS, S_K,
                )
            };
            assert_eq!(rc, 0, "ref _bf16 mega-fuse failed at b={b} t_local={t_local}");

            // Pull new state, q_exp, k_exp, v, gate_out, beta_out.
            let mut tmp_state = vec![0u16; qkv_dim * 3];
            d_new_state.copy_to_host(&mut tmp_state).unwrap();
            cur_state = tmp_state;

            let mut tmp_q = vec![0u16; exp_dim];
            d_q_exp.copy_to_host(&mut tmp_q).unwrap();
            ref_q_exp[t * exp_dim .. (t + 1) * exp_dim].copy_from_slice(&tmp_q);
            let mut tmp_k = vec![0u16; exp_dim];
            d_k_exp.copy_to_host(&mut tmp_k).unwrap();
            ref_k_exp[t * exp_dim .. (t + 1) * exp_dim].copy_from_slice(&tmp_k);
            let mut tmp_v = vec![0u16; v_dim];
            d_v.copy_to_host(&mut tmp_v).unwrap();
            ref_v[t * v_dim .. (t + 1) * v_dim].copy_from_slice(&tmp_v);
            let mut tmp_g = vec![0u16; n_v_heads_us];
            d_gate_out.copy_to_host(&mut tmp_g).unwrap();
            ref_gate_out[t * n_v_heads_us .. (t + 1) * n_v_heads_us].copy_from_slice(&tmp_g);
            let mut tmp_b = vec![0u16; n_v_heads_us];
            d_beta_out.copy_to_host(&mut tmp_b).unwrap();
            ref_beta_out[t * n_v_heads_us .. (t + 1) * n_v_heads_us].copy_from_slice(&tmp_b);
        }
        // After this session's M loop, save final rolling state as new_state for session b.
        ref_state[s_off .. s_off + qkv_dim * 3].copy_from_slice(&cur_state);
    }

    // ----- Test: ONE batch-N + multi-M call. -----
    let d_init_state_per_session: Vec<_> = (0..n_batch)
        .map(|b| {
            let s_off = b * qkv_dim * 3;
            let buf = gpu.alloc::<u16>(qkv_dim * 3).unwrap();
            buf.copy_from_host(&init_state[s_off .. s_off + qkv_dim * 3]).unwrap();
            buf
        })
        .collect();
    let d_new_state_per_session: Vec<_> = (0..n_batch)
        .map(|_| gpu.alloc::<u16>(qkv_dim * 3).unwrap())
        .collect();
    let init_state_ptrs: Vec<u64> = d_init_state_per_session.iter().map(|b| b.as_ptr() as u64).collect();
    let new_state_ptrs: Vec<u64> = d_new_state_per_session.iter().map(|b| b.as_ptr() as u64).collect();
    let d_init_ptr_arr = gpu.alloc::<u64>(n_batch).unwrap();
    d_init_ptr_arr.copy_from_host(&init_state_ptrs).unwrap();
    let d_new_ptr_arr = gpu.alloc::<u64>(n_batch).unwrap();
    d_new_ptr_arr.copy_from_host(&new_state_ptrs).unwrap();

    let d_input_all = gpu.alloc::<u16>(m_total * qkv_dim).unwrap();
    d_input_all.copy_from_host(&input).unwrap();
    let d_alpha_all = gpu.alloc::<u16>(m_total * n_v_heads_us).unwrap();
    d_alpha_all.copy_from_host(&alpha).unwrap();
    let d_beta_all = gpu.alloc::<u16>(m_total * n_v_heads_us).unwrap();
    d_beta_all.copy_from_host(&beta).unwrap();

    let d_q_exp_all = gpu.alloc::<u16>(m_total * exp_dim).unwrap();
    let d_k_exp_all = gpu.alloc::<u16>(m_total * exp_dim).unwrap();
    let d_v_all = gpu.alloc::<u16>(m_total * v_dim).unwrap();
    let d_gate_out_all = gpu.alloc::<u16>(m_total * n_v_heads_us).unwrap();
    let d_beta_out_all = gpu.alloc::<u16>(m_total * n_v_heads_us).unwrap();
    let d_seq_q = gpu.alloc::<i32>(n_batch).unwrap();
    let d_cumsum = gpu.alloc::<i32>(n_batch + 1).unwrap();
    d_seq_q.copy_from_host(&seq_q_i32).unwrap();
    d_cumsum.copy_from_host(&cumsum).unwrap();

    let rc = unsafe {
        elementwise_q4_0::laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m(
            d_init_ptr_arr.as_ptr() as *const *const u16,
            d_input_all.as_ptr(),
            d_conv_w.as_ptr(),
            d_new_ptr_arr.as_ptr() as *const *mut u16,
            d_q_exp_all.as_mut_ptr(),
            d_k_exp_all.as_mut_ptr(),
            d_v_all.as_mut_ptr(),
            d_alpha_all.as_ptr(),
            d_ssm_a.as_ptr(), d_dt_bias.as_ptr(),
            d_gate_out_all.as_mut_ptr(),
            d_beta_all.as_ptr(), d_beta_out_all.as_mut_ptr(),
            d_seq_q.as_ptr(), d_cumsum.as_ptr(),
            N_QK_HEADS, N_V_HEADS, S_K, n_batch as i32,
        )
    };
    assert_eq!(rc, 0, "batch_n_m mega-fuse kernel failed");

    // Read back outputs.
    let mut batch_q = vec![0u16; m_total * exp_dim];
    let mut batch_k = vec![0u16; m_total * exp_dim];
    let mut batch_v = vec![0u16; m_total * v_dim];
    let mut batch_gate = vec![0u16; m_total * n_v_heads_us];
    let mut batch_beta = vec![0u16; m_total * n_v_heads_us];
    d_q_exp_all.copy_to_host(&mut batch_q).unwrap();
    d_k_exp_all.copy_to_host(&mut batch_k).unwrap();
    d_v_all.copy_to_host(&mut batch_v).unwrap();
    d_gate_out_all.copy_to_host(&mut batch_gate).unwrap();
    d_beta_out_all.copy_to_host(&mut batch_beta).unwrap();
    let mut batch_state = vec![0u16; n_batch * qkv_dim * 3];
    for b in 0..n_batch {
        let s_off = b * qkv_dim * 3;
        let mut tmp = vec![0u16; qkv_dim * 3];
        d_new_state_per_session[b].copy_to_host(&mut tmp).unwrap();
        batch_state[s_off .. s_off + qkv_dim * 3].copy_from_slice(&tmp);
    }

    // ----- Compare bit-identical. -----
    fn count_diff(a: &[u16], b: &[u16]) -> (usize, f32) {
        let mut diffs = 0; let mut max_abs = 0.0f32;
        for i in 0..a.len() {
            if a[i] != b[i] {
                diffs += 1;
                let d = (bf16_to_f32(a[i]) - bf16_to_f32(b[i])).abs();
                if d > max_abs { max_abs = d; }
            }
        }
        (diffs, max_abs)
    }
    let (q_d, q_m) = count_diff(&ref_q_exp, &batch_q);
    let (k_d, k_m) = count_diff(&ref_k_exp, &batch_k);
    let (v_d, v_m) = count_diff(&ref_v, &batch_v);
    let (g_d, g_m) = count_diff(&ref_gate_out, &batch_gate);
    let (be_d, be_m) = count_diff(&ref_beta_out, &batch_beta);
    let (s_d, s_m) = count_diff(&ref_state, &batch_state);

    println!("seq_q={seq_q:?} m_total={m_total}");
    println!("q_exp:    {q_d}/{} diffs max_abs={q_m:.6e}", ref_q_exp.len());
    println!("k_exp:    {k_d}/{} diffs max_abs={k_m:.6e}", ref_k_exp.len());
    println!("v:        {v_d}/{} diffs max_abs={v_m:.6e}", ref_v.len());
    println!("gate_out: {g_d}/{} diffs max_abs={g_m:.6e}", ref_gate_out.len());
    println!("beta_out: {be_d}/{} diffs max_abs={be_m:.6e}", ref_beta_out.len());
    println!("new_state: {s_d}/{} diffs max_abs={s_m:.6e}", ref_state.len());

    assert_eq!(q_d, 0, "q_exp diverges (max_abs={q_m:.6e})");
    assert_eq!(k_d, 0, "k_exp diverges (max_abs={k_m:.6e})");
    assert_eq!(v_d, 0, "v diverges (max_abs={v_m:.6e})");
    assert_eq!(g_d, 0, "gate_out diverges (max_abs={g_m:.6e})");
    assert_eq!(be_d, 0, "beta_out diverges (max_abs={be_m:.6e})");
    assert_eq!(s_d, 0, "new_state diverges (max_abs={s_m:.6e})");
    println!("[conv1d-batch-n-m] PASS — bit-identical to per-token _bf16 across N sessions");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
