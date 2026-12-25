// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! IQ2_S (ggml 22), IQ2_XXS (16) and IQ1_M (29) GPU kernels over raw GGUF AOS super-blocks
//! (`sycl/esimd_dequant_iq2.cpp`, task K2 design `kernels/K2-design.md`).
//!
//! All pointers are device-readable USM. Return codes: 0 ok, -1/-2/-3 exception, -4 bad args.

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_esimd_dequant_matvec_iq2_s(
            weight: *const u8,
            input: *const f32,
            output: *mut f32,
            nrows: i32,
            ncols: i32,
        ) -> i32;
        pub fn laiath_esimd_dequant_matvec_iq2_xxs(
            weight: *const u8,
            input: *const f32,
            output: *mut f32,
            nrows: i32,
            ncols: i32,
        ) -> i32;
        pub fn laiath_esimd_dequant_matvec_iq1_m(
            weight: *const u8,
            input: *const f32,
            output: *mut f32,
            nrows: i32,
            ncols: i32,
        ) -> i32;
        pub fn laiath_esimd_moe_gate_up_swiglu_iq_grouped(
            dtype: i32,
            gate_ptrs: *const *const u8,
            up_ptrs: *const *const u8,
            chunks: *const i32,
            n_chunks: i32,
            input: *const f32,
            output: *mut f32,
            nrows: i32,
            ncols: i32,
        ) -> i32;
        pub fn laiath_esimd_moe_gate_up_swiglu_iq_rows(
            dtype: i32,
            gate_ptrs: *const *const u8,
            up_ptrs: *const *const u8,
            chunks: *const i32,
            m: i32,
            k: i32,
            input: *const f32,
            output: *mut f32,
            nrows: i32,
            ncols: i32,
        ) -> i32;
        pub fn laiath_esimd_moe_gate_up_swiglu_iq_dpas(
            dtype: i32,
            gate_ptrs: *const *const u8,
            up_ptrs: *const *const u8,
            tiles: *const i32,
            n_tiles: i32,
            tok_idx: *const i32,
            x_bf16: *const u16,
            gu_bf16: *mut u16,
            nrows: i32,
            ncols: i32,
        ) -> i32;
    }
}

#[cfg(feature = "sycl")]
macro_rules! iq_matvec_wrapper {
    ($name:ident) => {
        /// `output[nrows] = W[nrows, ncols] . input[ncols]`, W raw GGUF blocks, ncols % 256 == 0.
        ///
        /// # Safety
        /// `weight` holds `nrows * ncols / 256` blocks, `input` `ncols` f32, `output` `nrows` f32,
        /// all device-readable (output device-writable) USM.
        #[inline]
        pub unsafe fn $name(
            weight: *const u8,
            input: *const f32,
            output: *mut f32,
            nrows: i32,
            ncols: i32,
        ) -> i32 {
            if !crate::trace::enabled() {
                return unsafe { raw::$name(weight, input, output, nrows, ncols) };
            }
            let t0 = crate::trace::now_ns();
            let rc = unsafe { raw::$name(weight, input, output, nrows, ncols) };
            crate::trace::sync_if_enabled();
            let dur = crate::trace::now_ns() - t0;
            let shape = format!("nrows={nrows} ncols={ncols}");
            crate::trace::record(stringify!($name), "u8,f32", "f32", &shape, t0, dur);
            rc
        }
    };
}

#[cfg(feature = "sycl")]
iq_matvec_wrapper!(laiath_esimd_dequant_matvec_iq2_s);
#[cfg(feature = "sycl")]
iq_matvec_wrapper!(laiath_esimd_dequant_matvec_iq2_xxs);
#[cfg(feature = "sycl")]
iq_matvec_wrapper!(laiath_esimd_dequant_matvec_iq1_m);

/// Routed gate/up + SwiGLU for IQ2_S / IQ2_XXS / IQ1_M experts, decode and prefill.
/// `dtype = 42` (Q2_0) runs the KD1 row-tiled Q2_0 kernel (task 12-11-qwen38-flash-iq2-mtp,
/// qwen4exp MTP head experts): same contract, requires `nrows % 8 == 0` and `ncols % 64 == 0`
/// (rc -4 otherwise). A fused Q2_0 gate_up tensor `[E, 2*ffn, ncols]` is passed as
/// `up_ptrs[slot] = gate_ptrs[slot] + ffn * (ncols / 64) * 18` (no stride parameter).
///
/// For each chunk `c = chunks[4c..4c+4] = {slot, x_row, out_row, nt}` and token `t < nt`:
/// `output[(out_row + t) * nrows + n] = silu(Wg[slot][n] . x[x_row + t]) * (Wu[slot][n] . x[x_row + t])`.
/// Decode: chunks `{i, 0, i, 1}` per selected expert i. Prefill: chunks `{e, t0, t0, nt}` over an
/// expert-sorted gathered input. Any `nt` is fully written.
///
/// # Safety
/// `gate_ptrs`/`up_ptrs` hold device-readable pointers, one per slot, each to a raw GGUF
/// `[nrows, ncols]` matrix of type `dtype`; `chunks` holds `4 * n_chunks` i32; all arrays are
/// device-readable USM; `input`/`output` cover every addressed row.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_gate_up_swiglu_iq_grouped(
    dtype: i32,
    gate_ptrs: *const *const u8,
    up_ptrs: *const *const u8,
    chunks: *const i32,
    n_chunks: i32,
    input: *const f32,
    output: *mut f32,
    nrows: i32,
    ncols: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_moe_gate_up_swiglu_iq_grouped(
            dtype, gate_ptrs, up_ptrs, chunks, n_chunks, input, output, nrows, ncols,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("dtype={dtype} n_chunks={n_chunks} nrows={nrows} ncols={ncols}");
    crate::trace::record(
        "laiath_esimd_moe_gate_up_swiglu_iq_grouped",
        "u8,f32",
        "f32",
        &shape,
        t0,
        dur,
    );
    rc
}

/// m-row verify gate/up + SwiGLU with cross-row expert dedup (task 12-11-qwen38-flash-iq2-mtp,
/// GV2). Slots `p = r * k + j` (`r < m`, `j < k`): x row `r`, output row `p`; an expert selected by
/// several rows (equal gate AND up slot pointers) is decoded once and applied to each of its rows.
/// Output row `p` is bit-equal to the decode entry [`laiath_esimd_moe_gate_up_swiglu_iq_grouped`]
/// with chunk `{j, 0, j, 1}` over x row `r` and the same slot pointers. `chunks` must hold the
/// verify layout `{p, p / k, p, 1}` for `p < m * k`; it is read only by the K2 fallback
/// (`LAIATH_GU2=0`, `m > 8`, `m * k > 64`, KD-12 opt-in, dtype 42).
///
/// # Safety
/// As [`laiath_esimd_moe_gate_up_swiglu_iq_grouped`] with `n_chunks = m * k`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_gate_up_swiglu_iq_rows(
    dtype: i32,
    gate_ptrs: *const *const u8,
    up_ptrs: *const *const u8,
    chunks: *const i32,
    m: i32,
    k: i32,
    input: *const f32,
    output: *mut f32,
    nrows: i32,
    ncols: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_moe_gate_up_swiglu_iq_rows(
            dtype, gate_ptrs, up_ptrs, chunks, m, k, input, output, nrows, ncols,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("dtype={dtype} m={m} k={k} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_moe_gate_up_swiglu_iq_rows", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// KD-6 prefill DPAS gate/up + SwiGLU (task 11-10-qwen38-flash-next-iq2xs-s1-perf,
/// `kd/KD-6-design.md`). For each tile `c = tiles[3c..3c+3] = {slot, off, nt}` and `t < nt`:
/// `gu_bf16[(off+t) * nrows + n] = bf16(silu(Wg[slot][n] . x[tok_idx[off+t]]) * (Wu[slot][n] . x[tok_idx[off+t]]))`,
/// weights rounded to bf16 (RNE), fp32 accumulate. A null slot writes +0 rows.
/// Requires `nrows % 8 == 0`, `ncols % 256 == 0`, dtype 22/16/29; returns -4 otherwise.
///
/// # Safety
/// All arrays are device-readable USM (`gu_bf16` device-writable); `x_bf16` covers every row
/// `tok_idx[..]` (`ncols` bf16 each, byte offset < 2^32); `gu_bf16` covers rows `off+t`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_gate_up_swiglu_iq_dpas(
    dtype: i32,
    gate_ptrs: *const *const u8,
    up_ptrs: *const *const u8,
    tiles: *const i32,
    n_tiles: i32,
    tok_idx: *const i32,
    x_bf16: *const u16,
    gu_bf16: *mut u16,
    nrows: i32,
    ncols: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_moe_gate_up_swiglu_iq_dpas(
            dtype, gate_ptrs, up_ptrs, tiles, n_tiles, tok_idx, x_bf16, gu_bf16, nrows, ncols,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("dtype={dtype} n_tiles={n_tiles} nrows={nrows} ncols={ncols}");
    crate::trace::record(
        "laiath_esimd_moe_gate_up_swiglu_iq_dpas",
        "u8,bf16",
        "bf16",
        &shape,
        t0,
        dur,
    );
    rc
}
