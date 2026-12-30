// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for the IQ4_XS (ggml 23) / IQ4_NL (ggml 20) / IQ3_S (ggml 21) / IQ3_XXS (ggml 18)
// kernels in sycl/dequant_matvec_iq.cpp and the IQ dense prefill entry in
// sycl/prefill_gemm_quant.cpp (task 11-10-qwen38-flash-next-iq2xs-s1-quality,
// plan.md s7 row K3).
//
// Layouts: packed GGUF AOS blocks, row-major [nrows, ncols]; IQ4_NL needs
// ncols % 32 == 0, IQ4_XS / IQ3_S / IQ3_XXS need ncols % 256 == 0. Every entry returns
// 0 on success, -4 for a shape/dtype the layout cannot express, -1..-3 for a
// SYCL / std / foreign exception.

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_dequant_matvec_iq4_xs(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_dequant_matvec_iq4_nl(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_dequant_matvec_iq3_s(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_dequant_matvec_iq3_xxs(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_dequant_matvec_iq_m(dtype: i32, weight: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_dequant_iq_to_bf16(dtype: i32, packed: *const u8, out_bf16: *mut u16, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_dequant_iq_rows_f32(dtype: i32, packed: *const u8, ids: *const i32, out: *mut f32, n_ids: i32, nrows_src: i32, ncols: i32) -> i32;
        pub fn laiath_onednn_prefill_dense_iq_f32in(dtype: i32, packed: *const u8, input_f32: *const f32, output_f32: *mut f32, m: i32, n: i32, k: i32, grain: i32) -> i32;
        pub fn laiath_muse_glimmer_prefill_iq3xxs_gemm_f32in(dtype: i32, packed: *const u8, input_f32: *const f32, output_f32: *mut f32, m: i32, n: i32, k: i32, grain: i32) -> i32;
    }
}

#[allow(unused_macros)]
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

/// IQ4_XS decode matvec: `output[nrows] = dequant(weight[nrows, ncols]) @ input[ncols]`, f32 in/out.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_dequant_matvec_iq4_xs(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    traced!("laiath_dequant_matvec_iq4_xs", "u8,f32", "f32", format!("nrows={nrows} ncols={ncols}"),
        raw::laiath_dequant_matvec_iq4_xs(weight, input, output, nrows, ncols))
}

/// IQ4_NL decode matvec (same contract as IQ4_XS; ncols % 32 == 0).
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_dequant_matvec_iq4_nl(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    traced!("laiath_dequant_matvec_iq4_nl", "u8,f32", "f32", format!("nrows={nrows} ncols={ncols}"),
        raw::laiath_dequant_matvec_iq4_nl(weight, input, output, nrows, ncols))
}

/// IQ3_S decode matvec (same contract as IQ4_XS; ncols % 256 == 0).
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_dequant_matvec_iq3_s(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    traced!("laiath_dequant_matvec_iq3_s", "u8,f32", "f32", format!("nrows={nrows} ncols={ncols}"),
        raw::laiath_dequant_matvec_iq3_s(weight, input, output, nrows, ncols))
}

/// IQ3_XXS decode matvec (same contract as IQ3_S; 98-byte blocks of 256 weights, ncols % 256 == 0).
/// Reuse before new: a format variant of the shared IQ kernel body, not a new kernel family.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_dequant_matvec_iq3_xxs(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    traced!("laiath_dequant_matvec_iq3_xxs", "u8,f32", "f32", format!("nrows={nrows} ncols={ncols}"),
        raw::laiath_dequant_matvec_iq3_xxs(weight, input, output, nrows, ncols))
}

/// Largest `m` of [`laiath_dequant_matvec_iq_m`].
pub const IQ_MROW_MAX: usize = 8;

/// KD2 m-row decode matvec (dtype 18 / 20 / 21 / 23): `output[m, nrows] = input[m, ncols] @ dequant(weight)^T`,
/// `1 <= m <= IQ_MROW_MAX`. Row t is bit-identical to the dtype's decode matvec on input row t (m = 1 runs
/// that decode entry); the weight is read once for the m rows. -4 on a bad dtype, shape or m.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_dequant_matvec_iq_m(dtype: i32, weight: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    traced!("laiath_dequant_matvec_iq_m", "u8,f32", "f32", format!("dtype={dtype} m={m} nrows={nrows} ncols={ncols}"),
        raw::laiath_dequant_matvec_iq_m(dtype, weight, input, output, m, nrows, ncols))
}

/// Dequantise a whole IQ tensor (`dtype` 18 / 20 / 21 / 23) to bf16 `[nrows, ncols]` (device pointers).
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_dequant_iq_to_bf16(dtype: i32, packed: *const u8, out_bf16: *mut u16, nrows: i32, ncols: i32) -> i32 {
    traced!("laiath_dequant_iq_to_bf16", "u8", "bf16", format!("dtype={dtype} nrows={nrows} ncols={ncols}"),
        raw::laiath_dequant_iq_to_bf16(dtype, packed, out_bf16, nrows, ncols))
}

/// Gather rows `ids[0..n_ids)` (device i32, or null for rows `0..n_ids`) of an IQ tensor with
/// `nrows_src` rows and dequantise them to f32 `[n_ids, ncols]`; an out-of-range id gives a zero row.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_dequant_iq_rows_f32(dtype: i32, packed: *const u8, ids: *const i32, out: *mut f32, n_ids: i32, nrows_src: i32, ncols: i32) -> i32 {
    traced!("laiath_dequant_iq_rows_f32", "u8,i32", "f32", format!("dtype={dtype} n_ids={n_ids} ncols={ncols}"),
        raw::laiath_dequant_iq_rows_f32(dtype, packed, ids, out, n_ids, nrows_src, ncols))
}

/// IQ dense prefill GEMM: `output[m, n] = input[m, k] @ dequant(packed[n, k])^T` through the pgq
/// bf16 + oneDNN path. Returns -4 (caller keeps the per-token matvec loop) when the bf16 weight
/// staging would exceed 256 MiB or the dtype/shape is not an IQ layout.
///
/// `grain` (KD-16, C-GRAIN): 0 = one oneDNN primitive keyed by `m` (legacy; a row's bits depend
/// on `m`). `grain = G > 0` = one cached `(G, k, n)` primitive over `ceil(m/G)` row tiles
/// (`m < G`: one zero-padded tile), weight dequantised once per call; output row r is then
/// bit-identical for any `m`, start row and position in the tile. Negative `grain` returns -4.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_onednn_prefill_dense_iq_f32in(dtype: i32, packed: *const u8, input_f32: *const f32, output_f32: *mut f32, m: i32, n: i32, k: i32, grain: i32) -> i32 {
    traced!("laiath_onednn_prefill_dense_iq_f32in", "u8,f32", "f32", format!("dtype={dtype} m={m} n={n} k={k} grain={grain}"),
        raw::laiath_onednn_prefill_dense_iq_f32in(dtype, packed, input_f32, output_f32, m, n, k, grain))
}

/// Muse-Glimmer prefill dense IQ3_XXS GEMM (sycl/esimd_muse_glimmer_prefill_iq3xxs_gemm_lgrf.cpp, LGRF lib), the
/// argument list of `laiath_onednn_prefill_dense_iq_f32in`: `output[m, n] = input[m, k] @ dequant(packed[n, k])^T`,
/// fp32 in / out, output overwritten. Serves dtype 18, grain 256, m >= 2 (any m), (n, k) one of (19968, 6656),
/// (6656, 19968), (4096, 6656), (6656, 4096), packed 4-byte and input / output 64-byte aligned; returns 1 for
/// anything else before any launch (nothing written; the caller runs the shared entry), -1..-3 on an exception.
/// Output row r depends only on input row r (never on m or the row's position), run-to-run deterministic.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_muse_glimmer_prefill_iq3xxs_gemm_f32in(dtype: i32, packed: *const u8, input_f32: *const f32, output_f32: *mut f32, m: i32, n: i32, k: i32, grain: i32) -> i32 {
    traced!("laiath_muse_glimmer_prefill_iq3xxs_gemm_f32in", "u8,f32", "f32", format!("dtype={dtype} m={m} n={n} k={k} grain={grain}"),
        raw::laiath_muse_glimmer_prefill_iq3xxs_gemm_f32in(dtype, packed, input_f32, output_f32, m, n, k, grain))
}
