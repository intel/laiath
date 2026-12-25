// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for the Q2_0 (ggml type 42) ESIMD kernels in sycl/esimd_q2_0.cpp.
//
// Design: LAIATH PR #1795 (task 11-10-qwen38-flash-next-iq2xs-s1-quality, K1-q2_0.md)
// (plan.md section 7 item K1). Weights are raw GGUF AOS bytes (18 B per
// 64-element block). Every entry point requires `ncols % 64 == 0` and
// `nrows % 4 == 0` and returns -4 otherwise; 0 on success, -1..-3 on a SYCL /
// std / foreign exception. Uses the global queue (no queue parameter).

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_esimd_dequant_matvec_q2_0(
            weight: *const u8, input: *const f32, output: *mut f32,
            nrows: i32, ncols: i32,
        ) -> i32;
        pub fn laiath_esimd_dequant_matvec_q2_0_m(
            weight: *const u8, input: *const f32, output: *mut f32,
            m: i32, nrows: i32, ncols: i32,
        ) -> i32;
        pub fn laiath_esimd_dequant_matvec_q2_0_scattered_m(
            w_ptrs: *const *const u8, input_base: *const f32, output_base: *mut f32,
            nrows: i32, ncols: i32, n_batch: i32, m: i32,
        ) -> i32;
        pub fn laiath_esimd_ggemm_q2_0_bf16io_chunked(
            chunks: *const i32, num_chunks: i32,
            w_ptrs: *const *const u8, w_base: *const u8, expert_stride_bytes: i64,
            input_bf16: *const u16, output_bf16: *mut u16,
            nrows: i32, ncols: i32,
        ) -> i32;
        pub fn laiath_esimd_moe_down_q2_0_dpas(
            w_ptrs: *const *const u8, tiles: *const i32, n_tiles: i32,
            in_bf16: *const u16, out_idx: *const i32, output: *mut f32,
            nrows: i32, ncols: i32,
        ) -> i32;
    }
}

/// Dense / decode matvec: `output[nrows]` (f32) = W (Q2_0, `nrows x ncols`) * `input[ncols]` (f32).
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_dequant_matvec_q2_0(
    weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q2_0(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q2_0(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q2_0", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Batched dense matvec (prefill / verify): `output[m, nrows]` (f32) = `input[m, ncols]` (f32) x W^T.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_dequant_matvec_q2_0_m(
    weight: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q2_0_m(weight, input, output, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q2_0_m(weight, input, output, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q2_0_m", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// MoE down over scattered slots: slot = tok * n_batch + batch (`m * n_batch` slots);
/// W_slot = `w_ptrs[slot]` (device array of device pointers), input row at
/// `input_base + slot*ncols`, output row at `output_base + slot*nrows` (f32).
/// A null slot pointer writes +0.0 rows and reads nothing.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q2_0_scattered_m(
    w_ptrs: *const *const u8, input_base: *const f32, output_base: *mut f32,
    nrows: i32, ncols: i32, n_batch: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_dequant_matvec_q2_0_scattered_m(w_ptrs, input_base, output_base, nrows, ncols, n_batch, m)
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_dequant_matvec_q2_0_scattered_m(w_ptrs, input_base, output_base, nrows, ncols, n_batch, m)
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} n_batch={n_batch} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q2_0_scattered_m", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// MoE down prefill grouped GEMM over `(eid, t0, nt)` chunk triples (device i32 array),
/// bf16 in `[rows, ncols]` / bf16 out `[rows, nrows]`. Expert weights come from
/// `w_ptrs[eid]` when `w_ptrs` is non-null, else `w_base + eid * expert_stride_bytes`.
/// Any `nt >= 1` per chunk is handled.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_ggemm_q2_0_bf16io_chunked(
    chunks: *const i32, num_chunks: i32,
    w_ptrs: *const *const u8, w_base: *const u8, expert_stride_bytes: i64,
    input_bf16: *const u16, output_bf16: *mut u16,
    nrows: i32, ncols: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_ggemm_q2_0_bf16io_chunked(
                chunks, num_chunks, w_ptrs, w_base, expert_stride_bytes,
                input_bf16, output_bf16, nrows, ncols)
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_ggemm_q2_0_bf16io_chunked(
            chunks, num_chunks, w_ptrs, w_base, expert_stride_bytes,
            input_bf16, output_bf16, nrows, ncols)
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("num_chunks={num_chunks} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_ggemm_q2_0_bf16io_chunked", "u8,bf16", "bf16", &shape, t0, dur);
    rc
}

/// KD-6 MoE down prefill DPAS grouped GEMM (task 11-10-qwen38-flash-next-iq2xs-s1-perf,
/// `kd/KD-6-design.md`). For each tile `c = tiles[3c..3c+3] = {slot, off, nt}` and `t < nt`:
/// `output[out_idx[off+t] * nrows + n] = W[slot][n] . in_bf16[off+t]` (f32 accumulate).
/// A null `w_ptrs[slot]` writes +0.0 rows. Any `nt` is fully written.
/// Requires `nrows % 8 == 0`, `ncols % 64 == 0`; returns -4 otherwise.
///
/// # Safety
/// All arrays are device-readable USM (`output` device-writable); `in_bf16` covers every row
/// `off+t` (`ncols` bf16 each, byte offset < 2^32), `out_idx` every index `off+t`, `output`
/// every row `out_idx[..]`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_down_q2_0_dpas(
    w_ptrs: *const *const u8, tiles: *const i32, n_tiles: i32,
    in_bf16: *const u16, out_idx: *const i32, output: *mut f32,
    nrows: i32, ncols: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_moe_down_q2_0_dpas(w_ptrs, tiles, n_tiles, in_bf16, out_idx, output, nrows, ncols)
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tiles={n_tiles} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_moe_down_q2_0_dpas", "u8,bf16", "f32", &shape, t0, dur);
    rc
}
