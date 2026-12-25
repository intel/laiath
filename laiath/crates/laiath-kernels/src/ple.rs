// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI binding for the qwen4exp PLE mix kernel in sycl/ple_mix.cpp.
//
// Design: LAIATH PR #1795 (task 11-10-qwen38-flash-next-iq2xs-s1-quality, K7-ple.md)
// (plan.md section 7 item K7, contract C-PLE). One entry point serves decode
// (n_tokens = 1) and prefill (n_tokens = T, seq-major rows). Returns 0 on success,
// -4 on an invalid argument (null pointer, n_tokens < 1, conv_k < 2, dilation < 1,
// T*S*D > i32::MAX), -1..-3 on a SYCL / std / foreign exception. Global in-order queue.

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_ple_mix_f32(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, conv_state: *mut f32, gate_scratch: *mut f32,
            n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32,
        ) -> i32;
        pub fn laiath_ple_mix_rows_snap_f32(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, conv_state: *mut f32, gate_scratch: *mut f32,
            n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32,
            snap: *const *mut f32, n_snap: i32,
        ) -> i32;
        pub fn laiath_ple_mix_rows_snap_sess_f32(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, conv_in: *const *const f32, conv_out: *const *mut f32, gate_scratch: *mut f32,
            n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32,
        ) -> i32;
        pub fn laiath_ple_mix_rrow_f32(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, conv_in: *const *const f32, conv_out: *const *mut f32, gate_scratch: *mut f32,
            n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32,
        ) -> i32;
        pub fn laiath_ple_mix_f32_tb(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, conv_state: *mut f32, gate_scratch: *mut f32,
            n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32,
        ) -> i32;
    }
}

#[cfg(feature = "sycl")]
mod raw_dgpu {
    // KD3 (task 12-13-qwen4-dflash2-ptl, plan.md 19.4): c91df580d's exact snap entry (sycl/dgpu_ple_mix.cpp, cap 4),
    // called by the wrapper when `crate::gpu::q4m_igpu_batch_kernels()` is false.
    unsafe extern "C" {
        #[link_name = "laiath_ple_mix_rows_snap_f32_dgpu"]
        pub fn laiath_ple_mix_rows_snap_f32(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, conv_state: *mut f32, gate_scratch: *mut f32,
            n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32,
            snap: *const *mut f32, n_snap: i32,
        ) -> i32;
    }
}

/// Most conv-state snapshots the dGPU [`laiath_ple_mix_rows_snap_f32`] writes (c91df580d's cap, B70).
pub const PLE_MIX_SNAP_MAX: usize = 4;

/// Most conv-state snapshots the PTL iGPU [`laiath_ple_mix_rows_snap_f32`] writes (KD3: verify m = 1..=8 rows).
pub const PLE_MIX_SNAP_MAX_IGPU: usize = 7;

/// C-PLE8: most conv-state snapshots one [`laiath_ple_mix_rows_snap_f32`] call takes on this device:
/// [`PLE_MIX_SNAP_MAX_IGPU`] (7) on every device. 12-11 S2 KR-K1c (B70 DFlash2 verify width 8 = 7 slots in one call):
/// off the iGPU a call of at most [`PLE_MIX_SNAP_MAX`] (4) slots still runs c91df580d's kernel (sycl/dgpu_ple_mix.cpp),
/// a call of 5..=7 slots runs the 7-slot kernel of sycl/ple_mix.cpp; both equal the per-row calls bitwise.
#[cfg(feature = "sycl")]
#[inline]
pub fn ple_mix_snap_max() -> usize {
    PLE_MIX_SNAP_MAX_IGPU
}

/// K-M13: [`laiath_ple_mix_f32`] over `n_tokens` rows that also writes the conv state after row t into
/// `snap[t]` for every `t < snap.len()` (`snap.len() <= min(n_tokens - 1, ple_mix_snap_max())`, each buffer shaped
/// like `conv_state`, disjoint from it, from `key_x` and from each other). Every output equals `n_tokens` calls
/// with `n_tokens = 1` in row order, each followed by a device copy `conv_state -> snap[t]`, in three launches
/// (three device submissions on the iGPU, `crate::submit_count`). -4 without launching for
/// `snap.len() > ple_mix_snap_max()`. iGPU: sycl/ple_mix.cpp; every other device: c91df580d's kernel
/// (sycl/dgpu_ple_mix.cpp) for `snap.len() <= PLE_MIX_SNAP_MAX`, sycl/ple_mix.cpp above that (12-11 S2 KR-K1c).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_ple_mix_rows_snap_f32(
    key_x: *mut f32, value: *const f32, hidden: *mut f32,
    norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
    conv_w_f16: *const u16, conv_state: *mut f32, gate_scratch: *mut f32,
    n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32,
    snap: &[*mut f32],
) -> i32 {
    if snap.len() > ple_mix_snap_max() {
        return -4;
    }
    let call = || unsafe {
        if crate::gpu::q4m_igpu_batch_kernels() || snap.len() > PLE_MIX_SNAP_MAX {
            raw::laiath_ple_mix_rows_snap_f32(
                key_x, value, hidden, norm_key, norm_query, norm_conv, conv_w_f16, conv_state,
                gate_scratch, n_tokens, n_streams, dim, conv_k, dilation, eps, snap.as_ptr(), snap.len() as i32,
            )
        } else {
            raw_dgpu::laiath_ple_mix_rows_snap_f32(
                key_x, value, hidden, norm_key, norm_query, norm_conv, conv_w_f16, conv_state,
                gate_scratch, n_tokens, n_streams, dim, conv_k, dilation, eps, snap.as_ptr(), snap.len() as i32,
            )
        }
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("T={n_tokens} S={n_streams} D={dim} K={conv_k} dil={dilation} snaps={}", snap.len());
    crate::trace::record("laiath_ple_mix_rows_snap_f32", "f32,f16", "f32", &shape, t0, dur);
    rc
}

/// Most rows one [`laiath_ple_mix_rows_snap_sess_f32`] call takes (= the batch row cap, 16 sessions x 5 rows).
pub const PLE_MIX_SESS_ROWS_MAX: usize = 80;

/// KB6: [`laiath_ple_mix_rows_snap_f32`] over `n_tokens` = R rows of several sessions (rows of a session contiguous)
/// in ONE launch (one device submission, `crate::submit_count`). `conv_state` / `snap` are replaced by two `[R]`
/// tables in device-visible memory (pinned host `HostBuffer` or shared USM; read by the host for the checks and by
/// the kernel): `conv_in[r]` is the conv state row r reads (a session's first row: its live state; a later row: the
/// previous row's `conv_out`, which links the rows of a session: row r continues row r - 1 iff
/// `conv_in[r] == conv_out[r - 1]`), `conv_out[r]` where the state after row r goes (slot t, the live state for the
/// session's last row). Per session every output equals [`laiath_ple_mix_rows_snap_f32`] on that session's rows
/// alone with `snap` = its slots, bitwise. -4 without launching on a null pointer / table entry,
/// R outside `1..=`[`PLE_MIX_SESS_ROWS_MAX`], or overlapping buffers (every `conv_out`, `key_x`, `hidden`, `gate`
/// pairwise disjoint; a session's live state disjoint from all of them except its own last `conv_out`, which names it
/// exactly).
///
/// # Safety
/// Device pointers as [`laiath_ple_mix_f32`]; the tables hold R entries and stay unchanged until the launch has run.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_ple_mix_rows_snap_sess_f32(
    key_x: *mut f32, value: *const f32, hidden: *mut f32,
    norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
    conv_w_f16: *const u16, conv_in: *const *const f32, conv_out: *const *mut f32, gate_scratch: *mut f32,
    n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_ple_mix_rows_snap_sess_f32(
            key_x, value, hidden, norm_key, norm_query, norm_conv, conv_w_f16, conv_in, conv_out, gate_scratch,
            n_tokens, n_streams, dim, conv_k, dilation, eps,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("R={n_tokens} S={n_streams} D={dim} K={conv_k} dil={dilation}");
    crate::trace::record("laiath_ple_mix_rows_snap_sess_f32", "f32,f16", "f32", &shape, t0, dur);
    rc
}

/// Most rows one [`laiath_ple_mix_rrow_f32`] call takes (`R_SERVE_MAX`, 4 sessions x 8 rows; same on every device).
pub const PLE_MIX_RROW_ROWS_MAX: usize = 32;
/// Most rows of one session (one conv chain) in a [`laiath_ple_mix_rrow_f32`] call (the DFlash2 verify width).
pub const PLE_MIX_RROW_SESS_ROWS_MAX: usize = 8;

/// 12-11 S2 KR-K1c. B70 R-row PLE mix of the ragged DFlash2 verify (sycl/ple_mix.cpp): R = `n_tokens` rows
/// (`1..=`[`PLE_MIX_RROW_ROWS_MAX`]) of several sessions (rows of a session contiguous, at most
/// [`PLE_MIX_RROW_SESS_ROWS_MAX`]) in ONE launch (one device submission, `crate::submit_count`). Same arguments, conv
/// chain rule (row r continues row r - 1 iff `conv_in[r] == conv_out[r - 1]`), overlap rules and per-session result as
/// [`laiath_ple_mix_rows_snap_sess_f32`], but the two `[R]` tables need only be HOST-readable (plain host memory is
/// fine): the entry resolves the chains on the host and passes them to the kernel by value, so the kernel reads no
/// table and the arrays may be reused when the call returns. Per session every output equals
/// [`laiath_ple_mix_rows_snap_f32`] on that session's rows alone with `snap` = its slots, bitwise. -4 without launching
/// on a null pointer / table entry, R outside `1..=32`, a chain longer than 8 rows, or overlapping buffers; -5
/// without launching when the residency query of its persistent grid fails.
///
/// # Safety
/// Device pointers as [`laiath_ple_mix_f32`]; `conv_in` / `conv_out` host-readable arrays of R entries whose entries
/// are device pointers of conv-state size.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_ple_mix_rrow_f32(
    key_x: *mut f32, value: *const f32, hidden: *mut f32,
    norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
    conv_w_f16: *const u16, conv_in: *const *const f32, conv_out: *const *mut f32, gate_scratch: *mut f32,
    n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_ple_mix_rrow_f32(
            key_x, value, hidden, norm_key, norm_query, norm_conv, conv_w_f16, conv_in, conv_out, gate_scratch,
            n_tokens, n_streams, dim, conv_k, dilation, eps,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("R={n_tokens} S={n_streams} D={dim} K={conv_k} dil={dilation}");
    crate::trace::record("laiath_ple_mix_rrow_f32", "f32,f16", "f32", &shape, t0, dur);
    rc
}

/// PLE mix over `n_tokens` consecutive tokens (all device pointers, f32 unless noted):
/// - `key_x` `[T, S*D]`: in = `ple_key . emb` (K4 output); out = the conv input x (clobbered).
/// - `value` `[T, D]`: `ple_value . emb`, broadcast to the S streams.
/// - `hidden` `[T, S*D]`: in/out hc residual stream; `hidden += gated + silu(conv)`.
/// - `norm_key` / `norm_query` / `norm_conv` `[S*D]`: grouped RMSNorm weights (stats per stream).
/// - `conv_w_f16` `[S*D, K]` raw F16 bits (`ple_conv1d`, GGUF ne = [K, S*D]).
/// - `conv_state` `[S*D, (K-1)*dilation]` channels-first, column 0 oldest; read and advanced.
/// - `gate_scratch` `[T, S]`: receives the per-(token, stream) gate.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_ple_mix_f32(
    key_x: *mut f32, value: *const f32, hidden: *mut f32,
    norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
    conv_w_f16: *const u16, conv_state: *mut f32, gate_scratch: *mut f32,
    n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_ple_mix_f32(
            key_x, value, hidden, norm_key, norm_query, norm_conv, conv_w_f16, conv_state,
            gate_scratch, n_tokens, n_streams, dim, conv_k, dilation, eps,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("T={n_tokens} S={n_streams} D={dim} K={conv_k} dil={dilation}");
    crate::trace::record("laiath_ple_mix_f32", "f32,f16", "f32", &shape, t0, dur);
    rc
}

/// `laiath_ple_mix_f32` with the token-blocked conv/output kernel (qwen4moe prefill; bit-identical; conv_k <= 8).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_ple_mix_f32_tb(
    key_x: *mut f32, value: *const f32, hidden: *mut f32,
    norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
    conv_w_f16: *const u16, conv_state: *mut f32, gate_scratch: *mut f32,
    n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32,
) -> i32 {
    unsafe {
        raw::laiath_ple_mix_f32_tb(
            key_x, value, hidden, norm_key, norm_query, norm_conv, conv_w_f16, conv_state,
            gate_scratch, n_tokens, n_streams, dim, conv_k, dilation, eps,
        )
    }
}
