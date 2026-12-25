// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for the qwen4exp GDN decode core over m rows (sycl/esimd_qwen4exp_gdn_core_rows.cpp, task
// 12-11-qwen38-flash-iq2-mtp perf fusion F1) and the launch-shape entry of `laiath_esimd_sigmoid`
// (sycl/esimd_elementwise.cpp). Return codes: 0 ok, -4 bad shape / argument, -1..-3 SYCL / std / foreign
// exception. Global queue.

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_qwen4exp_gdn_core_rows(
            x: *const f32, w_alpha: *const u16, w_beta: *const u16, qkv: *const f32, gate: *const f32,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            conv_state: *const f32, conv_state_new: *mut f32, state: *mut f32, out: *mut f32,
            slot_state: *const *mut f32, slot_conv: *const *mut f32,
            n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32, m: i32, scale: f32, eps: f32,
        ) -> i32;
        pub fn laiath_qwen4exp_gdn_core_rows_probe(
            x: *const f32, w_alpha: *const u16, w_beta: *const u16, qkv: *const f32, gate: *const f32,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            conv_state: *const f32, conv_state_new: *mut f32, state: *mut f32, out: *mut f32,
            slot_state: *const *mut f32, slot_conv: *const *mut f32,
            n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32, m: i32, scale: f32, eps: f32, dbg: *mut f32,
        ) -> i32;
        pub fn laiath_esimd_sigmoid_mode(x: *const f32, dst: *mut f32, n: i32, mode: i32) -> i32;
    }
}

/// Host-trace wrapper (same shape as the other kernel modules' `traced!`).
#[cfg(feature = "sycl")]
macro_rules! traced {
    ($name:literal, $in:literal, $out:literal, $shape:expr, $call:expr) => {{
        if !crate::trace::enabled() {
            return unsafe { $call };
        }
        let t0 = crate::trace::now_ns();
        let rc = unsafe { $call };
        crate::trace::sync_if_enabled();
        let dur = crate::trace::now_ns() - t0;
        crate::trace::record($name, $in, $out, &$shape, t0, dur);
        rc
    }};
}

/// (n_qk_heads, n_v_heads, s_k (= s_v), hidden) that [`laiath_qwen4exp_gdn_core_rows`] supports.
pub const GDN_CORE_ROWS_SHAPE: (usize, usize, usize, usize) = (16, 48, 128, 2560);
/// Largest m of [`laiath_qwen4exp_gdn_core_rows`].
pub const GDN_CORE_ROWS_MAX_M: usize = 5;

/// qwen4exp GDN decode core of one layer over `m` rows (1..=5) in ONE launch: per row the F32 decode chain after
/// the attn_qkv / attn_gate projections, bit for bit (alpha = bf16w(ssm_alpha) . rne(x), beta likewise,
/// conv1d + SiLU with the ping-pong conv state, q / k / v split (v head h <- qk head h % 16), gdn_gate, beta
/// sigmoid, gated delta rule on the f32 state in place, RMSNorm(ssm_norm, eps) * sigmoid(gate)).
/// Rows run in order on one state: row t equals the chain on row t at the state after rows 0..t-1.
/// x [m][2560] (alpha / beta input, the attn-norm rows), w_alpha / w_beta BF16 [48][2560], qkv [m][10240],
/// gate [m][6144] (raw projections), conv_w [10240*4], ssm_a / dt_bias [48], ssm_norm [128], conv_state
/// [10240*3] (read), conv_state_new [10240*3] (the conv tail after row m-1), state [48*128*128] (in place),
/// out [m][6144] (the ssm_out input). `slot_state` / `slot_conv`: host arrays of m-1 device pointers (both
/// null = off): slot t = the state / conv tail after row t. `scale` = 1/sqrt(s_k) as the chain computes it,
/// `eps` = the gated-norm epsilon (1e-6).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4exp_gdn_core_rows(
    x: *const f32, w_alpha: *const u16, w_beta: *const u16, qkv: *const f32, gate: *const f32,
    conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
    conv_state: *const f32, conv_state_new: *mut f32, state: *mut f32, out: *mut f32,
    slot_state: *const *mut f32, slot_conv: *const *mut f32,
    n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32, m: i32, scale: f32, eps: f32,
) -> i32 {
    traced!("laiath_qwen4exp_gdn_core_rows", "f32,bf16", "f32",
        format!("n_qk_heads={n_qk_heads} n_v_heads={n_v_heads} s_k={s_k} hidden={hidden} m={m} slots={}",
            !slot_state.is_null()),
        raw::laiath_qwen4exp_gdn_core_rows(
            x, w_alpha, w_beta, qkv, gate, conv_w, ssm_a, dt_bias, ssm_norm, conv_state, conv_state_new, state,
            out, slot_state, slot_conv, n_qk_heads, n_v_heads, s_k, hidden, m, scale, eps))
}

/// Test probe of [`laiath_qwen4exp_gdn_core_rows`]: the same launch, plus per row into `dbg` [m][48*4 + 10240]:
/// (alpha, beta raw projections, g = ssm_a softplus(alpha + dt_bias), sigmoid(beta)) per head, then the conv + SiLU
/// output of every qkv channel.
#[cfg(feature = "sycl")]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4exp_gdn_core_rows_probe(
    x: *const f32, w_alpha: *const u16, w_beta: *const u16, qkv: *const f32, gate: *const f32,
    conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
    conv_state: *const f32, conv_state_new: *mut f32, state: *mut f32, out: *mut f32,
    slot_state: *const *mut f32, slot_conv: *const *mut f32,
    n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32, m: i32, scale: f32, eps: f32, dbg: *mut f32,
) -> i32 {
    unsafe {
        raw::laiath_qwen4exp_gdn_core_rows_probe(
            x, w_alpha, w_beta, qkv, gate, conv_w, ssm_a, dt_bias, ssm_norm, conv_state, conv_state_new, state,
            out, slot_state, slot_conv, n_qk_heads, n_v_heads, s_k, hidden, m, scale, eps, dbg)
    }
}

/// `laiath_esimd_sigmoid` with an explicit launch shape: mode 0 = legacy (one work-item per 64-element block,
/// the n % 64 tail walked by one work-item), 1 = the tail one element per work-item (the default shape).
/// Same per-element expressions in both. Any other mode returns -4.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_sigmoid_mode(x: *const f32, dst: *mut f32, n: i32, mode: i32) -> i32 {
    unsafe { raw::laiath_esimd_sigmoid_mode(x, dst, n, mode) }
}
