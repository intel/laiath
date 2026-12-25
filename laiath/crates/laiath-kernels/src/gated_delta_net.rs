// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for Gated DeltaNet SYCL kernel.
// @laiath-trace-BEGIN (auto-generated; regenerate by parsing extern "C" blocks and generating mod raw + timing wrappers)
#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_gated_delta_net(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, state: *mut f32, dst: *mut f32, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32;
        /// ESIMD Gated DeltaNet (32 threads/head, V=4/thread, block_load).
        pub fn laiath_esimd_gated_delta_net(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, state: *mut f32, dst: *mut f32, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32;
        /// C-GDNV: f32 MTP verify variant of `laiath_esimd_gated_delta_net`
        /// (sibling entry, copied body). Additionally writes the f32 state after
        /// every token into `state_per_tok` `[n_tokens, n_v_heads, s_v, s_k]`;
        /// per token bit-identical to n_tokens=1 calls of the plain entry.
        pub fn laiath_esimd_gated_delta_net_verify_f32(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, state: *mut f32, state_per_tok: *mut f32, dst: *mut f32, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32;
        /// BF16 I/O variant. Q/K/V/g/beta/state/dst are all bf16 (u16).
        /// Internal accumulation uses f32 GRF. Symbol defined in
        /// sycl/bf16_gdn_kernels.cpp (already compiled into the main DLL).
        pub fn laiath_esimd_gated_delta_net_bf16(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state: *mut u16, dst: *mut u16, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32;
        /// BF16 I/O with f32 persistent state. Identical math to `_bf16` but
        /// `state` is `*mut f32` — eliminates per-token bf16 truncation of the
        /// recurrent state during AR decode.
        pub fn laiath_esimd_gated_delta_net_bf16_f32state(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state: *mut f32, dst: *mut u16, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32;
        /// Verify variant of the bf16 GDN kernel. Same math, additionally writes
        /// per-token state snapshots into `state_per_tok` so speculative-decode
        /// rollback can D→D memcpy from a committed position.
        pub fn laiath_esimd_gated_delta_net_bf16_verify(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state: *mut u16, state_per_tok: *mut u16, dst: *mut u16, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32;
        /// Verify variant with F32 PERSISTENT STATE (#819 parity). Same as
        /// `_bf16_verify` but `state` and `state_per_tok` are `*mut f32` — the
        /// recurrent carrier stays f32 across tokens (no per-token bf16
        /// round-trip), matching the AR `_bf16_f32state` path. Snapshots are f32
        /// so rollback into the f32 state shadow is bit-exact.
        pub fn laiath_esimd_gated_delta_net_bf16_verify_f32state(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state: *mut f32, state_per_tok: *mut f32, dst: *mut u16, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32;
        /// WP-P5a: f32-state verify with separate `state_in` / `state_out`
        /// (equal = in place; must not partially overlap) and nullable
        /// `state_per_tok` (null = no snapshot stores). Same math as
        /// `_verify_f32state`; a replay with `n_tokens = c+1` from the same
        /// pre-state reproduces snapshot[c] and dst rows 0..c bit-exactly.
        pub fn laiath_esimd_gated_delta_net_bf16_verify_f32state_io(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state_in: *const f32, state_out: *mut f32, state_per_tok: *mut f32, dst: *mut u16, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32;
        /// CB Phase 4b Step 9: BATCH-N + multi-M variant. Each session i
        /// runs `seq_q[i]` tokens through the recurrence. The token loop
        /// lives INSIDE each (session, head) workgroup (sequential per
        /// (session, head) — recurrence reads previous step's state).
        /// q/k/v/g/beta/dst are flat [M_total, ...] across sessions.
        /// `seq_q[batch_n]` and `cumsum[batch_n+1]` describe per-session
        /// boundaries. Math per session bit-identical to `_bf16(n_tokens=seq_q[i])`.
        pub fn laiath_esimd_gated_delta_net_bf16_batch_n_m(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state_ptrs: *const *mut u16, dst: *mut u16, seq_q: *const i32, cumsum: *const i32, batch_n: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32;
        /// CB Phase 4b: BATCH-N + multi-M GDN recurrence VERIFY variant.
        /// Same math as `_batch_n_m`, additionally writes per-token state
        /// snapshots into `state_per_tok_ptrs[b]` so MTP rejection rollback
        /// can D→D memcpy from a committed position. Mirrors `_verify` but
        /// across N sessions × M tokens.
        pub fn laiath_esimd_gated_delta_net_bf16_batch_n_m_verify(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state_ptrs: *const *mut u16, state_per_tok_ptrs: *const *mut u16, dst: *mut u16, seq_q: *const i32, cumsum: *const i32, batch_n: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32;
        /// BATCH-N + multi-M GDN VERIFY variant with F32 PERSISTENT STATE
        /// (#819 parity, N-session). Same as `_batch_n_m_verify` but the
        /// per-session `state_ptrs` and `state_per_tok_ptrs` are `*mut f32` —
        /// f32 recurrent carrier, no per-token bf16 round-trip; f32 snapshots.
        pub fn laiath_esimd_gated_delta_net_bf16_batch_n_m_verify_f32state(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state_ptrs: *const *mut f32, state_per_tok_ptrs: *const *mut f32, dst: *mut u16, seq_q: *const i32, cumsum: *const i32, batch_n: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32;
        /// KB1: N-session x M-row f32 form of `laiath_esimd_gated_delta_net_verify_f32`.
        pub fn laiath_esimd_gated_delta_net_verify_f32_batch_n(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, state_ptrs: *const *mut f32, state_per_tok_ptrs: *const *mut f32, dst: *mut f32, seq_q: *const i32, cumsum: *const i32, batch_n: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32;
        /// t269: as `_verify_f32_batch_n`, but sessions with a snapshot base skip the
        /// final state store (zero-copy live row); null `state_per_tok_ptrs` -> -1.
        pub fn laiath_esimd_gated_delta_net_verify_f32_batch_n_skipfinal(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, state_ptrs: *const *mut f32, state_per_tok_ptrs: *const *mut f32, dst: *mut f32, seq_q: *const i32, cumsum: *const i32, batch_n: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32;
        /// t309: deferred-replay verify / materialize (no per-token snapshots).
        pub fn laiath_esimd_gated_delta_net_verify_f32_batch_n_replay(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, state_ptrs: *const *mut f32, pend_in_ptrs: *const *const f32, pend_n: *const i32, pend_out_ptrs: *const *mut f32, dst: *mut f32, seq_q: *const i32, cumsum: *const i32, batch_n: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32;
        /// t309: floats per packed replay row for `n_heads` (-1 if n_heads <= 0).
        pub fn laiath_gdn_replay_row_floats(n_heads: i32) -> i32;
    }
}

#[cfg(not(feature = "sycl"))]
#[allow(dead_code)]
mod raw {}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gated_delta_net(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, state: *mut f32, dst: *mut f32, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gated_delta_net(q, k, v, g, beta, state, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gated_delta_net(q, k, v, g, beta, state, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tokens={n_tokens} n_v_heads={n_v_heads} n_qk_heads={n_qk_heads} s_k={s_k} s_v={s_v} scale={scale}");
    crate::trace::record("laiath_gated_delta_net", "f32", "f32", &shape, t0, dur);
    rc
}

        /// ESIMD Gated DeltaNet (32 threads/head, V=4/thread, block_load).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_delta_net(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, state: *mut f32, dst: *mut f32, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_delta_net(q, k, v, g, beta, state, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_delta_net(q, k, v, g, beta, state, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tokens={n_tokens} n_v_heads={n_v_heads} n_qk_heads={n_qk_heads} s_k={s_k} s_v={s_v} scale={scale}");
    crate::trace::record("laiath_esimd_gated_delta_net", "f32", "f32", &shape, t0, dur);
    rc
}

        /// C-GDNV: f32 verify with per-token f32 state snapshots.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_delta_net_verify_f32(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, state: *mut f32, state_per_tok: *mut f32, dst: *mut f32, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_delta_net_verify_f32(q, k, v, g, beta, state, state_per_tok, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_delta_net_verify_f32(q, k, v, g, beta, state, state_per_tok, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tokens={n_tokens} n_v_heads={n_v_heads} n_qk_heads={n_qk_heads} s_k={s_k} s_v={s_v} scale={scale}");
    crate::trace::record("laiath_esimd_gated_delta_net_verify_f32", "f32", "f32", &shape, t0, dur);
    rc
}

        /// BF16 I/O variant. Q/K/V/g/beta/state/dst are all bf16 (u16).
        /// Internal accumulation uses f32 GRF. Symbol defined in
        /// sycl/bf16_gdn_kernels.cpp (already compiled into the main DLL).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_delta_net_bf16(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state: *mut u16, dst: *mut u16, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_delta_net_bf16(q, k, v, g, beta, state, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_delta_net_bf16(q, k, v, g, beta, state, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tokens={n_tokens} n_v_heads={n_v_heads} n_qk_heads={n_qk_heads} s_k={s_k} s_v={s_v} scale={scale}");
    crate::trace::record("laiath_esimd_gated_delta_net_bf16", "u16", "u16", &shape, t0, dur);
    rc
}

        /// BF16 I/O with f32 persistent state. Eliminates per-token bf16
        /// truncation of the recurrent state during AR decode.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_delta_net_bf16_f32state(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state: *mut f32, dst: *mut u16, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_delta_net_bf16_f32state(q, k, v, g, beta, state, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_delta_net_bf16_f32state(q, k, v, g, beta, state, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tokens={n_tokens} n_v_heads={n_v_heads} n_qk_heads={n_qk_heads} s_k={s_k} s_v={s_v} scale={scale}");
    crate::trace::record("laiath_esimd_gated_delta_net_bf16_f32state", "u16", "f32_state", &shape, t0, dur);
    rc
}

        /// Verify variant of the bf16 GDN kernel. Same math, additionally writes
        /// per-token state snapshots into `state_per_tok` so speculative-decode
        /// rollback can D→D memcpy from a committed position.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_delta_net_bf16_verify(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state: *mut u16, state_per_tok: *mut u16, dst: *mut u16, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_delta_net_bf16_verify(q, k, v, g, beta, state, state_per_tok, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_delta_net_bf16_verify(q, k, v, g, beta, state, state_per_tok, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tokens={n_tokens} n_v_heads={n_v_heads} n_qk_heads={n_qk_heads} s_k={s_k} s_v={s_v} scale={scale}");
    crate::trace::record("laiath_esimd_gated_delta_net_bf16_verify", "u16", "u16", &shape, t0, dur);
    rc
}

        /// Verify variant with f32 persistent state (#819 parity for MTP verify).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_delta_net_bf16_verify_f32state(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state: *mut f32, state_per_tok: *mut f32, dst: *mut u16, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_delta_net_bf16_verify_f32state(q, k, v, g, beta, state, state_per_tok, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_delta_net_bf16_verify_f32state(q, k, v, g, beta, state, state_per_tok, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tokens={n_tokens} n_v_heads={n_v_heads} n_qk_heads={n_qk_heads} s_k={s_k} s_v={s_v} scale={scale}");
    crate::trace::record("laiath_esimd_gated_delta_net_bf16_verify_f32state", "u16", "f32_state", &shape, t0, dur);
    rc
}

        /// WP-P5a: verify f32-state with separate state_in/state_out and nullable
        /// state_per_tok (null = no-snapshot mode; also the partial-accept replay).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_delta_net_bf16_verify_f32state_io(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state_in: *const f32, state_out: *mut f32, state_per_tok: *mut f32, dst: *mut u16, n_tokens: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_delta_net_bf16_verify_f32state_io(q, k, v, g, beta, state_in, state_out, state_per_tok, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_delta_net_bf16_verify_f32state_io(q, k, v, g, beta, state_in, state_out, state_per_tok, dst, n_tokens, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let snap = !state_per_tok.is_null();
    let shape = format!("n_tokens={n_tokens} n_v_heads={n_v_heads} n_qk_heads={n_qk_heads} s_k={s_k} s_v={s_v} scale={scale} snap={snap}");
    crate::trace::record("laiath_esimd_gated_delta_net_bf16_verify_f32state_io", "u16", "f32_state", &shape, t0, dur);
    rc
}

/// CB Phase 4b Step 9: BATCH-N + multi-M variant.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_delta_net_bf16_batch_n_m(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state_ptrs: *const *mut u16, dst: *mut u16, seq_q: *const i32, cumsum: *const i32, batch_n: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_delta_net_bf16_batch_n_m(q, k, v, g, beta, state_ptrs, dst, seq_q, cumsum, batch_n, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_delta_net_bf16_batch_n_m(q, k, v, g, beta, state_ptrs, dst, seq_q, cumsum, batch_n, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("batch_n={batch_n} n_v_heads={n_v_heads} n_qk_heads={n_qk_heads} s_k={s_k} s_v={s_v} scale={scale}");
    crate::trace::record("laiath_esimd_gated_delta_net_bf16_batch_n_m", "u16", "u16", &shape, t0, dur);
    rc
}

/// CB Phase 4b: BATCH-N + multi-M GDN recurrence VERIFY variant.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_delta_net_bf16_batch_n_m_verify(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state_ptrs: *const *mut u16, state_per_tok_ptrs: *const *mut u16, dst: *mut u16, seq_q: *const i32, cumsum: *const i32, batch_n: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_delta_net_bf16_batch_n_m_verify(q, k, v, g, beta, state_ptrs, state_per_tok_ptrs, dst, seq_q, cumsum, batch_n, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_delta_net_bf16_batch_n_m_verify(q, k, v, g, beta, state_ptrs, state_per_tok_ptrs, dst, seq_q, cumsum, batch_n, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("batch_n={batch_n} n_v_heads={n_v_heads} n_qk_heads={n_qk_heads} s_k={s_k} s_v={s_v} scale={scale}");
    crate::trace::record("laiath_esimd_gated_delta_net_bf16_batch_n_m_verify", "u16", "u16", &shape, t0, dur);
    rc
}

/// CB Phase 4b: BATCH-N + multi-M GDN VERIFY variant with f32 persistent state.
///
/// `state_per_tok_ptrs` may be null: no per-token snapshot is written. With
/// `seq_q[b] = 1` for every session this is the f32-carrier batch-N AR step,
/// bit-equal per (session, head) to `laiath_esimd_gated_delta_net_bf16_f32state`
/// (FIX7 2a-c1a, reuse before new: no separate `_batch_n_f32state` kernel).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_delta_net_bf16_batch_n_m_verify_f32state(q: *const u16, k: *const u16, v: *const u16, g: *const u16, beta: *const u16, state_ptrs: *const *mut f32, state_per_tok_ptrs: *const *mut f32, dst: *mut u16, seq_q: *const i32, cumsum: *const i32, batch_n: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_delta_net_bf16_batch_n_m_verify_f32state(q, k, v, g, beta, state_ptrs, state_per_tok_ptrs, dst, seq_q, cumsum, batch_n, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_delta_net_bf16_batch_n_m_verify_f32state(q, k, v, g, beta, state_ptrs, state_per_tok_ptrs, dst, seq_q, cumsum, batch_n, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("batch_n={batch_n} n_v_heads={n_v_heads} n_qk_heads={n_qk_heads} s_k={s_k} s_v={s_v} scale={scale}");
    crate::trace::record("laiath_esimd_gated_delta_net_bf16_batch_n_m_verify_f32state", "u16", "f32_state", &shape, t0, dur);
    rc
}

/// KB1 (task 12-12-bonsai27b-batch-decode): N-session x M-row f32 GDN
/// recurrence, ONE launch over `batch_n * n_v_heads` work-groups. Session `b`
/// owns rows `cumsum[b] .. cumsum[b] + seq_q[b]` of the session-major
/// `q/k/v/dst` `[rows, n_v_heads, 128]` and `g/beta` `[rows, n_v_heads]`, its
/// state `state_ptrs[b]` (`[n_v_heads, 128, 128]` f32, updated in place) and,
/// when snapshots are on, `state_per_tok_ptrs[b]` laid out as a GdnPertokPool
/// f32 row (snapshot `t` at `+ t * n_v_heads * 128 * 128`). A null
/// `state_per_tok_ptrs` (or a null entry) = no per-token store (AR step).
/// `state_ptrs`, `state_per_tok_ptrs`, `seq_q`, `cumsum` are DEVICE arrays.
/// Per row bit-identical to solo `laiath_esimd_gated_delta_net_verify_f32` /
/// an n_tokens=1 loop of `laiath_esimd_gated_delta_net` on that session.
/// rc: 0 ok, -1 bad args (s_k/s_v != 128, null state_ptrs/seq_q/cumsum), -1/-2/-3 launch error.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_delta_net_verify_f32_batch_n(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, state_ptrs: *const *mut f32, state_per_tok_ptrs: *const *mut f32, dst: *mut f32, seq_q: *const i32, cumsum: *const i32, batch_n: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_delta_net_verify_f32_batch_n(q, k, v, g, beta, state_ptrs, state_per_tok_ptrs, dst, seq_q, cumsum, batch_n, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_delta_net_verify_f32_batch_n(q, k, v, g, beta, state_ptrs, state_per_tok_ptrs, dst, seq_q, cumsum, batch_n, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("batch_n={batch_n} n_v_heads={n_v_heads} n_qk_heads={n_qk_heads} s_k={s_k} s_v={s_v} scale={scale} snap={}", !state_per_tok_ptrs.is_null());
    crate::trace::record("laiath_esimd_gated_delta_net_verify_f32_batch_n", "f32", "f32", &shape, t0, dur);
    rc
}

/// t269 (kernel-design/gdn-zero-copy-host.md): `laiath_esimd_gated_delta_net_verify_f32_batch_n`
/// where every session with a non-null snapshot base does NOT store the post-m state back to
/// `state_ptrs[b]` (snapshot row `seq_q[b]-1` holds it), so `state_ptrs[b]` may alias one of
/// session b's own snapshot rows. dst and snapshots are bit-identical to the non-skip entry.
/// rc: as the non-skip entry, plus -1 when `state_per_tok_ptrs` is null.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_delta_net_verify_f32_batch_n_skipfinal(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, state_ptrs: *const *mut f32, state_per_tok_ptrs: *const *mut f32, dst: *mut f32, seq_q: *const i32, cumsum: *const i32, batch_n: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_delta_net_verify_f32_batch_n_skipfinal(q, k, v, g, beta, state_ptrs, state_per_tok_ptrs, dst, seq_q, cumsum, batch_n, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_delta_net_verify_f32_batch_n_skipfinal(q, k, v, g, beta, state_ptrs, state_per_tok_ptrs, dst, seq_q, cumsum, batch_n, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("batch_n={batch_n} n_v_heads={n_v_heads} n_qk_heads={n_qk_heads} s_k={s_k} s_v={s_v} scale={scale} snap={}", !state_per_tok_ptrs.is_null());
    crate::trace::record("laiath_esimd_gated_delta_net_verify_f32_batch_n_skipfinal", "f32", "f32", &shape, t0, dur);
    rc
}

/// t309 (kernel-design/gdn-deferred-replay.md section 2.3): deferred-replay form of
/// `laiath_esimd_gated_delta_net_verify_f32_batch_n`. Raw entry; prefer
/// [`gdn_verify_f32_batch_n_replay`], which adds the host-side contract checks.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_delta_net_verify_f32_batch_n_replay(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, state_ptrs: *const *mut f32, pend_in_ptrs: *const *const f32, pend_n: *const i32, pend_out_ptrs: *const *mut f32, dst: *mut f32, seq_q: *const i32, cumsum: *const i32, batch_n: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_delta_net_verify_f32_batch_n_replay(q, k, v, g, beta, state_ptrs, pend_in_ptrs, pend_n, pend_out_ptrs, dst, seq_q, cumsum, batch_n, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_delta_net_verify_f32_batch_n_replay(q, k, v, g, beta, state_ptrs, pend_in_ptrs, pend_n, pend_out_ptrs, dst, seq_q, cumsum, batch_n, n_v_heads, n_qk_heads, s_k, s_v, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("batch_n={batch_n} n_v_heads={n_v_heads} n_qk_heads={n_qk_heads} s_k={s_k} s_v={s_v} scale={scale} replay=true pend={} capture={} mat={}", !pend_n.is_null(), !pend_out_ptrs.is_null(), dst.is_null());
    crate::trace::record("laiath_esimd_gated_delta_net_verify_f32_batch_n_replay", "f32", "f32", &shape, t0, dur);
    rc
}

/// t309: floats per packed replay row (C side, for cross-checking [`gdn_replay_row_floats`]).
#[cfg(feature = "sycl")]
#[inline]
pub fn laiath_gdn_replay_row_floats(n_heads: i32) -> i32 {
    unsafe { raw::laiath_gdn_replay_row_floats(n_heads) }
}

// @laiath-trace-END

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::*;
    use crate::gpu::{DeviceBuffer, GpuDevice};

    /// `GpuDevice` drop shuts the process-wide runtime down: GPU tests of this binary run one at a time.
    fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// FAIL (never skip) without a device.
    fn gpu_required(test: &str) -> GpuDevice {
        match GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN={test}");
                g
            }
            Err(e) => panic!("{test}: GPU init failed (cov tests never skip): {e:?}"),
        }
    }

    fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let b = gpu.alloc::<T>(v.len()).expect("alloc");
        b.copy_from_host(v).expect("h2d");
        b
    }

    fn max_err(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len());
        got.iter()
            .zip(want)
            .map(|(g, w)| {
                assert!(g.is_finite(), "non-finite output {g}");
                (g - w).abs()
            })
            .fold(0.0, f32::max)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_step_matches_cpu() {
        let _serial = gpu_serial();
        let gpu = gpu_required("gdn_step_matches_cpu");
        let (n_tokens, n_heads, s_k, s_v) = (4usize, 4usize, 128usize, 128usize);
        let scale = 1.0 / (s_k as f32).sqrt();
        let q: Vec<f32> = (0..n_tokens * n_heads * s_k).map(|i| ((i as f32) * 0.01).sin() * 0.2).collect();
        let k: Vec<f32> = (0..n_tokens * n_heads * s_k).map(|i| ((i as f32) * 0.013).cos() * 0.2).collect();
        let v: Vec<f32> = (0..n_tokens * n_heads * s_v).map(|i| ((i as f32) * 0.007).sin()).collect();
        let g: Vec<f32> = (0..n_tokens * n_heads).map(|i| -0.05 - (i as f32) * 0.01).collect();
        let beta: Vec<f32> = vec![0.5; n_tokens * n_heads];
        let state_n = n_heads * s_k * s_v;
        let dst_n = n_tokens * n_heads * s_v;

        let mut state_cpu = vec![0f32; state_n];
        let mut want = vec![0f32; dst_n];
        laiath_model::reference::gated_delta_net::gated_delta_net(
            &q, &k, &v, &g, &beta, &mut state_cpu, &mut want, n_tokens, n_heads, s_k, s_v,
        );

        let d_q = upload(&gpu, &q);
        let d_k = upload(&gpu, &k);
        let d_v = upload(&gpu, &v);
        let d_g = upload(&gpu, &g);
        let d_beta = upload(&gpu, &beta);
        let (nt, nh, sk, sv) = (n_tokens as i32, n_heads as i32, s_k as i32, s_v as i32);

        type Entry = unsafe fn(*const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, i32, i32, i32, i32, i32, f32) -> i32;
        // The scalar kernel keeps state[h] as [s_k, s_v] like the CPU reference (gated_delta_net.cpp:48); the ESIMD
        // kernel keeps it as [s_v, s_k], one 128-float row per v (esimd_gated_delta_net.cpp:69, :79, :159).
        let mut state_cpu_vk = vec![0f32; state_n];
        for h in 0..n_heads {
            for ik in 0..s_k {
                for iv in 0..s_v {
                    state_cpu_vk[h * s_k * s_v + iv * s_k + ik] = state_cpu[h * s_k * s_v + ik * s_v + iv];
                }
            }
        }
        let entries: [(&str, Entry, &[f32]); 2] = [
            ("laiath_gated_delta_net", laiath_gated_delta_net, &state_cpu),
            ("laiath_esimd_gated_delta_net", laiath_esimd_gated_delta_net, &state_cpu_vk),
        ];
        for (name, f, state_want) in entries {
            let d_state = upload(&gpu, &vec![0f32; state_n]);
            let d_dst = upload(&gpu, &vec![0f32; dst_n]);
            let rc = unsafe { f(d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_beta.as_ptr(), d_state.as_mut_ptr(), d_dst.as_mut_ptr(), nt, nh, nh, sk, sv, scale) };
            assert_eq!(rc, 0, "{name} rc");
            gpu.sync();
            let mut got = vec![0f32; dst_n];
            d_dst.copy_to_host(&mut got).expect("d2h dst");
            let mut state_gpu = vec![0f32; state_n];
            d_state.copy_to_host(&mut state_gpu).expect("d2h state");
            let (e_out, e_state) = (max_err(&got, &want), max_err(&state_gpu, state_want));
            assert!(e_out < 1e-3, "{name}: output max err {e_out}");
            assert!(e_state < 1e-3, "{name}: state max err {e_state}");
        }
        drop(gpu);
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests_w2 {
    // WP19a (t180 wave 2): batch-N GDN wrapper rows. With one token per session the three batch kernels run the
    // same per-(session, head) recurrence (sycl/bf16_gdn_kernels.cpp comments at batch_n / batch_n_m), so their
    // outputs must agree; the verify variant also snapshots the post-token state, equal to the final state at seq_q=1.
    use super::*;
    use crate::gpu::{DeviceBuffer, GpuDevice};

    fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn bf(x: f32) -> u16 {
        let b = x.to_bits();
        (b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16
    }

    fn unbf(u: u16) -> f32 {
        f32::from_bits((u as u32) << 16)
    }

    fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let b = gpu.alloc::<T>(v.len()).expect("alloc");
        b.copy_from_host(v).expect("h2d");
        b
    }

    fn fetch<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
        let mut out = vec![T::default(); n];
        b.copy_to_host(&mut out).expect("d2h");
        out
    }

    fn agree(name: &str, a: &[u16], b: &[u16]) {
        assert_eq!(a.len(), b.len(), "{name}: len");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            let (x, y) = (unbf(*x), unbf(*y));
            assert!(x.is_finite() && y.is_finite() && (x - y).abs() <= 2e-2 * (1.0 + y.abs()), "{name}[{i}]: {x} vs {y}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp19a_gdn_batch_n_variants_agree_at_one_token() {
        let _serial = gpu_serial();
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("wp19a: GPU init failed (cov tests never skip): {e:?}"));
        let (batch, nh, sk, sv) = (2usize, 4usize, 128usize, 128usize);
        let scale = 1.0 / (sk as f32).sqrt();
        let qk_n = batch * nh * sk;
        let v_n = batch * nh * sv;
        let state_n = nh * sk * sv;
        let q: Vec<u16> = (0..qk_n).map(|i| bf(((i as f32) * 0.01).sin() * 0.1)).collect();
        let k: Vec<u16> = (0..qk_n).map(|i| bf(((i as f32) * 0.013).cos() * 0.1)).collect();
        let v: Vec<u16> = (0..v_n).map(|i| bf(((i as f32) * 0.007).sin())).collect();
        let g: Vec<u16> = (0..batch * nh).map(|i| bf(-0.1 - (i as f32) * 0.01)).collect();
        let beta: Vec<u16> = vec![bf(0.5); batch * nh];
        let init: Vec<Vec<u16>> = (0..batch).map(|b| (0..state_n).map(|i| bf(((i as f32) * 0.001 + b as f32).sin() * 0.01)).collect()).collect();
        let (dq, dk, dv, dg, dbeta) = (upload(&gpu, &q), upload(&gpu, &k), upload(&gpu, &v), upload(&gpu, &g), upload(&gpu, &beta));
        let seq_q = upload(&gpu, &[1i32, 1]);
        let cumsum = upload(&gpu, &[0i32, 1, 2]);
        let (nhi, nqk, ski, svi, bn) = (nh as i32, nh as i32, sk as i32, sv as i32, batch as i32);

        // One fresh pair of session states + pointer table per kernel variant.
        let fresh_states = || {
            let bufs: Vec<DeviceBuffer<u16>> = init.iter().map(|s| upload(&gpu, s)).collect();
            let ptrs = upload(&gpu, &bufs.iter().map(|b| b.as_ptr() as u64).collect::<Vec<u64>>());
            (bufs, ptrs)
        };

        let (st_b, pt_b) = fresh_states();
        let dst_b = upload(&gpu, &vec![0u16; v_n]);
        let rc = unsafe { laiath_esimd_gated_delta_net_bf16_batch_n_m(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_ptr(), dbeta.as_ptr(), pt_b.as_ptr() as *const *mut u16, dst_b.as_mut_ptr(), seq_q.as_ptr(), cumsum.as_ptr(), bn, nhi, nqk, ski, svi, scale) };
        assert_eq!(rc, 0, "batch_n_m rc");

        let (st_c, pt_c) = fresh_states();
        let snaps: Vec<DeviceBuffer<u16>> = (0..batch).map(|_| upload(&gpu, &vec![0u16; state_n])).collect();
        let snap_pt = upload(&gpu, &snaps.iter().map(|b| b.as_ptr() as u64).collect::<Vec<u64>>());
        let dst_c = upload(&gpu, &vec![0u16; v_n]);
        let rc = unsafe { laiath_esimd_gated_delta_net_bf16_batch_n_m_verify(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_ptr(), dbeta.as_ptr(), pt_c.as_ptr() as *const *mut u16, snap_pt.as_ptr() as *const *mut u16, dst_c.as_mut_ptr(), seq_q.as_ptr(), cumsum.as_ptr(), bn, nhi, nqk, ski, svi, scale) };
        assert_eq!(rc, 0, "batch_n_m_verify rc");
        gpu.sync();

        let (ob, oc) = (fetch(&dst_b, v_n), fetch(&dst_c, v_n));
        assert!(ob.iter().any(|u| unbf(*u) != 0.0), "batch_n_m output must be non-trivial");
        agree("batch_n_m vs verify dst", &ob, &oc);
        for b in 0..batch {
            let (sb, sc, snap) = (fetch(&st_b[b], state_n), fetch(&st_c[b], state_n), fetch(&snaps[b], state_n));
            agree("batch_n_m vs verify state", &sb, &sc);
            // seq_q=1: the per-token snapshot is the final state.
            agree("verify snapshot vs state", &sc, &snap);
        }

        // Only s_k = s_v = 128 is supported: every entry returns -1 without a launch.
        let rc = unsafe { laiath_esimd_gated_delta_net_bf16_batch_n_m(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_ptr(), dbeta.as_ptr(), pt_b.as_ptr() as *const *mut u16, dst_b.as_mut_ptr(), seq_q.as_ptr(), cumsum.as_ptr(), bn, nhi, nqk, 64, 64, scale) };
        assert_eq!(rc, -1, "batch_n_m unsupported s_k");
        let rc = unsafe { laiath_esimd_gated_delta_net_bf16_batch_n_m_verify(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_ptr(), dbeta.as_ptr(), pt_c.as_ptr() as *const *mut u16, snap_pt.as_ptr() as *const *mut u16, dst_c.as_mut_ptr(), seq_q.as_ptr(), cumsum.as_ptr(), bn, nhi, nqk, 64, 64, scale) };
        assert_eq!(rc, -1, "batch_n_m_verify unsupported s_k");
    }
}

/// t309: floats per packed GDN replay row (`ROW`): `[q | k | v]` (`n_heads * 128` each,
/// head-major) then `g[n_heads]`, `beta[n_heads]`, rounded up to 16 floats (64 B).
/// Row `r` of a pend buffer starts at `r * gdn_replay_row_floats(n_heads)`. n_heads = 48: 18528.
pub const fn gdn_replay_row_floats(n_heads: usize) -> usize {
    (3 * n_heads * 128 + 2 * n_heads + 15) & !15
}

/// t309 (kernel-design/gdn-deferred-replay.md 2.3): checked deferred-replay launch.
///
/// Per session `b` (all pointer arrays are DEVICE arrays of length `batch_n`):
/// 1. replay `pend_n[b]` committed rows from `pend_in_ptrs[b]` (packed raw rows, see
///    [`gdn_replay_row_floats`]) and store the committed state in place into
///    `state_ptrs[b]` after the last replayed row (`pend_n[b] == 0`: state untouched);
/// 2. run the `seq_q[b]` new rows `cumsum[b]..` of q/k/v/g/beta (session-major, as the plain
///    entry), writing dst, and copy their RAW inputs into `pend_out_ptrs[b]` rows
///    `0..seq_q[b]` (array or entry null = no capture). The capture is taken inside the
///    kernel, so a later in-place overwrite of `v` (e.g. the gated rms_norm writing over the
///    GDN output buffer) does not affect it.
/// No per-token snapshots, no final store: on return `state_ptrs[b]` holds the state after
/// the replayed rows only; the new rows are carried by the capture.
///
/// Materialize: `seq_q[b] = 0` for every b, `dst` null, `pend_out_ptrs` null, `total_rows = 0`.
/// Batch may stand for layers of one session (one `state_ptrs`/`pend_in_ptrs` entry per layer).
///
/// Host contract: `pend_n` nullable (= all 0); when non-null, `pend_in_ptrs` must be non-null
/// and `pend_in_ptrs[b]` non-null wherever `pend_n[b] > 0`; `pend_in_ptrs[b] != pend_out_ptrs[b]`
/// (alternate parity); `pend_n[b] <= cap` and `seq_q[b] <= cap` for the pend buffers' row cap;
/// `seq_q`/`cumsum` non-null (`cumsum[batch_n] == total_rows`).
///
/// `total_rows` = `cumsum[batch_n]` (host value): returns -1 when `dst` is null and
/// `total_rows > 0`. `host_pend` = host copies of the `(pend_in, pend_out)` pointer arrays,
/// when the caller has them: panics when an entry pair aliases (non-null and equal).
/// rc: 0 ok, -1 bad args, -1/-2/-3 launch error.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gdn_verify_f32_batch_n_replay(
    q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32,
    state_ptrs: *const *mut f32,
    pend_in_ptrs: *const *const f32, pend_n: *const i32, pend_out_ptrs: *const *mut f32,
    dst: *mut f32, seq_q: *const i32, cumsum: *const i32,
    batch_n: i32, n_v_heads: i32, n_qk_heads: i32, s_k: i32, s_v: i32, scale: f32,
    total_rows: usize, host_pend: Option<(&[u64], &[u64])>,
) -> i32 {
    if let Some((pin, pout)) = host_pend {
        for (b, (i, o)) in pin.iter().zip(pout.iter()).enumerate() {
            assert!(*i == 0 || i != o, "gdn replay: pend_in_ptrs[{b}] == pend_out_ptrs[{b}] ({i:#x}): parity must alternate");
        }
    }
    if dst.is_null() && total_rows > 0 {
        return -1;
    }
    unsafe {
        laiath_esimd_gated_delta_net_verify_f32_batch_n_replay(
            q, k, v, g, beta, state_ptrs, pend_in_ptrs, pend_n, pend_out_ptrs, dst, seq_q, cumsum,
            batch_n, n_v_heads, n_qk_heads, s_k, s_v, scale)
    }
}
