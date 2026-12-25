// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI binding for the qwen4moe MTP batch GDN core (sycl/esimd_qwen4moe_gdn_core1_rows.cpp, task
// 12-10-qwen4-mtp-batch-ptl KB4): `laiath_qwen4moe_gdn_core1_rows_lazy_sess`, the lazy GDN conv + recurrence + ssm_out
// over R rows of M sessions in one K1 launch and one R-row K2 launch.

/// Most sessions one [`laiath_qwen4moe_gdn_core1_rows_lazy_sess`] call takes (`n_sess` in `1..=16`).
pub const GDN_CORE_SESS_N_MAX: usize = 16;
/// Most rows one [`laiath_qwen4moe_gdn_core1_rows_lazy_sess`] call takes (`rows` in `0..=80`; the engine's
/// `Q4M_BATCH_ROWS_MAX`).
pub const GDN_CORE_SESS_ROWS_M_MAX: usize = 80;
/// Most rows of one session in one call (`sess_row0[s + 1] - sess_row0[s]` in `0..=8`; 12-11 S2 KR-K1c raised 5 -> 8,
/// the DFlash2 verify width = the single-session entry's m cap; the C++ `SESS_MMAX` pins the same value).
pub const GDN_CORE_SESS_ROWS_PER_SESS_MAX: usize = 8;
/// Device submissions of one successful call with `rows > 0` (K1 over all sessions, K2 over all rows); a call with
/// `rows == 0` (every session a pure replay) makes 1. Independent of `n_sess` and `rows` (DA-13).
pub const GDN_CORE_SESS_SUBMITS: u64 = 2;

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_gdn_core1_rows_lazy_sess(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            conv_in: *const *const f32, conv_out: *const *mut f32,
            state_base: *const *mut f32, state_final: *const *mut f32,
            log_rd: *const *const f32, log_wr: *const *mut f32,
            n_rep: *const i32, log_off: *const i32, write_base: *const i32, sess_row0: *const i32, n_sess: i32,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            rows: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32;
        // The dGPU copy (sycl/dgpu_esimd_qwen4moe_gdn_core1_rows.cpp), picked on every device but the PTL iGPU, as
        // the other core1 wrappers in qwen4moe.rs: the same K1 / K2 code as `laiath_qwen4moe_gdn_core1_rows_lazy` there.
        pub fn laiath_qwen4moe_gdn_core1_rows_lazy_sess_dgpu(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            conv_in: *const *const f32, conv_out: *const *mut f32,
            state_base: *const *mut f32, state_final: *const *mut f32,
            log_rd: *const *const f32, log_wr: *const *mut f32,
            n_rep: *const i32, log_off: *const i32, write_base: *const i32, sess_row0: *const i32, n_sess: i32,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            rows: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32;
    }
}

/// KB4. [`crate::qwen4moe::laiath_qwen4moe_gdn_core1_rows_lazy`] over R rows of `n_sess` sessions in ONE recurrence
/// launch (work-groups (session, v-head, slice)) and ONE R-row ssm_out Q8_0 matvec launch (each weight row read once
/// for all R rows): [`GDN_CORE_SESS_SUBMITS`] submissions per call whatever `n_sess` / `rows`.
///
/// Rows of session s are `sess_row0[s] .. sess_row0[s + 1]` (`sess_row0[0] == 0`, `sess_row0[n_sess] == rows`,
/// `0..=8` rows per session); the row inputs `qkv` / `alpha` / `beta` / `gate` and the outputs `out` / `o_scratch` /
/// `part_scratch` are indexed by the global row. Per session s: replay log rows `[0, n_rep[s])` of `log_rd[s]` onto
/// `state_base[s]` (stored back with `write_base[s] != 0`), walk its rows in order (conv taps from
/// `conv_in[sess_row0[s]]`, the rows chain: `conv_in[r] == conv_out[r - 1]` inside a session), store only the state
/// after its last row into `state_final[s]` and write row t's log row `log_off[s] + t` of `log_wr[s]`. A session may
/// have 1 row, or 0 rows (pure replay: needs `n_rep > 0` and `write_base`). Every output row, log row and state written
/// for session s is bitwise equal to the single-session lazy call on that session's rows alone.
///
/// The tables (`conv_in` / `conv_out` `[rows]`, `state_base` .. `write_base` `[n_sess]`, `sess_row0` `[n_sess + 1]`)
/// are read by the host (validation) and by the kernel: pinned host (`HostBuffer`) or shared USM, unchanged until the
/// launch has run. Returns 0; -4 without launching on a bad argument or an overlap (the single-session rule per
/// session, extended across sessions: no written range overlaps another written range or any read range, except a
/// session's in-place `state_base` write); -1/-2/-3 SYCL / std / foreign exception.
///
/// # Safety
/// Every pointer (and every table entry) addresses device-visible memory of the documented size.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_gdn_core1_rows_lazy_sess(
    qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
    conv_in: *const *const f32, conv_out: *const *mut f32,
    state_base: *const *mut f32, state_final: *const *mut f32,
    log_rd: *const *const f32, log_wr: *const *mut f32,
    n_rep: *const i32, log_off: *const i32, write_base: *const i32, sess_row0: *const i32, n_sess: i32,
    conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
    ssm_out_scales: *const u16, ssm_out_values: *const i8,
    out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
    rows: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32 {
    // KD2 kernel split (as laiath_qwen4moe_gdn_core1_rows_lazy): PTL iGPU variant / dGPU copy.
    let f = if crate::gpu::q4m_igpu_batch_kernels() {
        raw::laiath_qwen4moe_gdn_core1_rows_lazy_sess
    } else {
        raw::laiath_qwen4moe_gdn_core1_rows_lazy_sess_dgpu
    };
    let call = || unsafe {
        f(qkv, alpha, beta, gate, conv_in, conv_out, state_base, state_final, log_rd, log_wr, n_rep, log_off,
            write_base, sess_row0, n_sess, conv_w, ssm_a, dt_bias, ssm_norm, ssm_out_scales, ssm_out_values, out,
            o_scratch, part_scratch, rows, n_qk_heads, n_v_heads, s_k, hidden)
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record(
        "laiath_qwen4moe_gdn_core1_rows_lazy_sess", "f32,q8_0", "f32", &format!("n_sess={n_sess} rows={rows}"), t0,
        dur,
    );
    rc
}
