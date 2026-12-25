// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for OSCAR INT2 KV-cache compression SYCL kernel (issue #528).
//
// OSCAR = Offline Spectral Covariance-Aware Rotation for 2-bit KV Cache
// Quantization (arXiv 2605.17757). See sycl/oscar_compress.cpp.
//
// Compression (one entry for K or V; caller passes the matching rotation):
//   f32 -> loaded-rotation matmul (R: head_dim x head_dim) -> per-vector
//   asymmetric INT2 (4 levels) -> pack 4 idx/byte (64 bytes/vector).
//
// Scale buffer: 2 fp16 per (token, head) — (scale, zero) affine pair, matching
// reference::oscar::quantize_int2_asym_indices. Buffer u16 size:
// [n_positions, n_heads] * 2.
//
// Parity oracle: laiath_model::reference::oscar (f64 CPU reference). The
// kernel output is validated against it (see laiath-kernels integration test).
//
// This module covers BOTH compress (write) and decompress (read):
// laiath_oscar_{compress,decompress}[_paged]. The decode READ path is two-stage
// today — laiath_oscar_decompress* unpacks INT2 -> inverse-rotates -> writes a
// full bf16 scratch, which then feeds the STANDARD bf16 SDP. There is NO fused
// dequant-during-attention OSCAR kernel yet (TurboQuant has one;
// esimd_attention_turboquant_decode_paged_v2_lgrf.cpp). The OSCAR fused kernel
// is a perf follow-up; until it lands OSCAR decode buys KV capacity, not decode
// throughput. The fused-path math is proven in reference::oscar (oscar_fused_*)
// and the prize is measured by the oscar_fused_perf_probe test (~98% of
// decode-attention is the removable decompress step on B390).

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_oscar_compress(
            src: *const f32,
            rotation: *const f32,
            packed_out: *mut u8,
            scale_out: *mut u16,
            start_pos: i32,
            n_positions: i32,
            n_heads: i32,
            head_dim: i32,
            kv_stride: i32,
        ) -> i32;

        pub fn laiath_oscar_decompress(
            packed: *const u8,
            scale_in: *const u16,
            rotation: *const f32,
            scratch_bf16: *mut u16,
            start_pos: i32,
            end_pos: i32,
            n_heads: i32,
            head_dim: i32,
        ) -> i32;

        pub fn laiath_oscar_compress_paged(
            src: *const f32,
            rotation: *const f32,
            packed_pool: *mut u8,
            scale_pool: *mut u16,
            block_table: *const i32,
            page_size: i32,
            pos: i32,
            n_heads: i32,
            head_dim: i32,
            kv_stride: i32,
        ) -> i32;

        pub fn laiath_oscar_decompress_paged(
            packed_pool: *const u8,
            scale_pool: *const u16,
            block_table: *const i32,
            rotation: *const f32,
            scratch_bf16: *mut u16,
            page_size: i32,
            start_pos: i32,
            end_pos: i32,
            n_heads: i32,
            head_dim: i32,
        ) -> i32;
    }
}

/// Bytes of packed INT2 output per (token, head) vector at head_dim=256:
/// 256 elems * 2 bits / 8 = 64 bytes.
pub const OSCAR_INT2_PACKED_BYTES: usize = 64;

/// Compress one K or V slab to OSCAR INT2 packed form.
///
/// # Arguments
/// * `src` — f32 KV projection output, `[n_positions, kv_stride]`,
///   `kv_stride = n_heads * head_dim`.
/// * `rotation` — the per-layer, per-{K,V} orthogonal rotation matrix,
///   `[head_dim, head_dim]` row-major f32 (loaded from the offline `.pt`).
/// * `packed_out` — `[n_positions * n_heads * OSCAR_INT2_PACKED_BYTES]` u8.
/// * `scale_out` — `[n_positions * n_heads * 2]` u16 (fp16 (scale, zero) pairs).
///
/// Returns 0 on success, negative on error (see kernel). `head_dim` must be 256.
///
/// # Safety
/// All pointers must be valid device allocations of the documented sizes for
/// the lifetime of the call; `src`/`rotation` read-only, `packed_out`/`scale_out`
/// written.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_oscar_compress(
    src: *const f32,
    rotation: *const f32,
    packed_out: *mut u8,
    scale_out: *mut u16,
    start_pos: i32,
    n_positions: i32,
    n_heads: i32,
    head_dim: i32,
    kv_stride: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_oscar_compress(
                src, rotation, packed_out, scale_out,
                start_pos, n_positions, n_heads, head_dim, kv_stride,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_oscar_compress(
            src, rotation, packed_out, scale_out,
            start_pos, n_positions, n_heads, head_dim, kv_stride,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("pos=[{start_pos},+{n_positions}) heads={n_heads} dim={head_dim}");
    crate::trace::record("laiath_oscar_compress", "f32", "u8", &shape, t0, dur);
    rc
}

/// Decompress one OSCAR INT2 K or V slab to a bf16 scratch buffer, applying the
/// inverse of the per-layer rotation. Output is `[n_positions * n_heads *
/// head_dim]` bf16 (u16), consumed by the standard SDP attention path.
///
/// # Safety
/// All pointers valid device allocations of the documented sizes for the call;
/// `packed`/`scale_in`/`rotation` read-only, `scratch_bf16` written.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_oscar_decompress(
    packed: *const u8,
    scale_in: *const u16,
    rotation: *const f32,
    scratch_bf16: *mut u16,
    start_pos: i32,
    end_pos: i32,
    n_heads: i32,
    head_dim: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_oscar_decompress(
                packed, scale_in, rotation, scratch_bf16,
                start_pos, end_pos, n_heads, head_dim,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_oscar_decompress(
            packed, scale_in, rotation, scratch_bf16,
            start_pos, end_pos, n_heads, head_dim,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("pos=[{start_pos},{end_pos}) heads={n_heads} dim={head_dim}");
    crate::trace::record("laiath_oscar_decompress", "u8", "bf16", &shape, t0, dur);
    rc
}

/// Paged compress: write one position's K or V into the block-table-indexed
/// packed pool. `src` is `[n_heads, head_dim]` for `pos`. The engine decode
/// path uses this (mirrors `laiath_turboquant_compress_keys_paged`).
///
/// # Safety
/// All pointers valid device allocations; `block_table` length >= page count.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_oscar_compress_paged(
    src: *const f32,
    rotation: *const f32,
    packed_pool: *mut u8,
    scale_pool: *mut u16,
    block_table: *const i32,
    page_size: i32,
    pos: i32,
    n_heads: i32,
    head_dim: i32,
    kv_stride: i32,
) -> i32 {
    unsafe {
        raw::laiath_oscar_compress_paged(
            src, rotation, packed_pool, scale_pool, block_table,
            page_size, pos, n_heads, head_dim, kv_stride,
        )
    }
}

/// Paged decompress: read `[start_pos, end_pos)` from the block-table-indexed
/// pool into a contiguous bf16 scratch `[n_positions, n_heads, head_dim]` for
/// the standard SDP path.
///
/// # Safety
/// All pointers valid device allocations; `block_table` covers the pos range.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_oscar_decompress_paged(
    packed_pool: *const u8,
    scale_pool: *const u16,
    block_table: *const i32,
    rotation: *const f32,
    scratch_bf16: *mut u16,
    page_size: i32,
    start_pos: i32,
    end_pos: i32,
    n_heads: i32,
    head_dim: i32,
) -> i32 {
    unsafe {
        raw::laiath_oscar_decompress_paged(
            packed_pool, scale_pool, block_table, rotation, scratch_bf16,
            page_size, start_pos, end_pos, n_heads, head_dim,
        )
    }
}
