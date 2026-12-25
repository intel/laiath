// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI binding for the qwen4moe MTP / DFlash verify m-row indexer + sparse FA, positional variant
// (sycl/esimd_qwen4moe_idx_attn_vrow.cpp; df2-idx-opt).

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_idx_attn_vrow(
            m: i32, x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
            idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
            fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
            pos: i32, top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32,
            scale: f32, out: *mut f32, scratch: *mut f32, max_ctx: i32, ctr: *mut u32) -> i32;
    }
}

/// Rows per call of [`laiath_qwen4moe_idx_attn_vrow`].
pub const IDX_ATTN_VROW_MAX: usize = 8;
/// Fixed part (f32) of the scratch of [`laiath_qwen4moe_idx_attn_vrow`] (static_assert in the .cpp).
pub const IDX_ATTN_VROW_SCRATCH_FIXED_F32: usize = 5_420_032;
/// Ticket counters (u32, zeroed once at allocation) of [`laiath_qwen4moe_idx_attn_vrow`].
pub const IDX_ATTN_VROW_CTR_U32: usize = 128;

/// Selection read-back (tests): byte offset in the scratch of the long-row selected physical rows, i32 [8][4096]
/// (row t at `t * 4096`, `4 * min(nv, top_g) + (pos_t + 1) % 4` entries, rank order; pos_t >= [`IDX_ATTN_VROW_VPOS_MAX`]).
pub const IDX_ATTN_VROW_SEL_BYTE: usize = 36_864;
/// Selection read-back (tests): byte offset of the short-row group flags, u8 [8][[`IDX_ATTN_VROW_FLROW`]] (row t, group
/// g < (pos_t + 1) / 4 selected iff non-zero; the tail positions >= 4 * ((pos_t + 1) / 4) are always attended).
pub const IDX_ATTN_VROW_FL_BYTE: usize = 4_755_456;
/// Flag bytes per row of the short-row selection flags.
pub const IDX_ATTN_VROW_FLROW: usize = 2048;
/// Rows with pos_t < this take the positional (XMX) sparse FA; the others the rank-chunk FA of mrow2.
pub const IDX_ATTN_VROW_VPOS_MAX: usize = 8192;

/// Scores row stride (f32) of [`laiath_qwen4moe_idx_attn_vrow`] for `max_ctx` (= the .cpp `vrow_ld_s`).
pub fn idx_attn_vrow_ld_s(max_ctx: usize) -> usize { (max_ctx / 4).div_ceil(64) * 64 + 64 }

/// Scratch element counts (f32, u32) of [`laiath_qwen4moe_idx_attn_vrow`] for `max_ctx`.
pub fn idx_attn_vrow_scratch(max_ctx: usize) -> (usize, usize) {
    (IDX_ATTN_VROW_SCRATCH_FIXED_F32 + IDX_ATTN_VROW_MAX * idx_attn_vrow_ld_s(max_ctx), IDX_ATTN_VROW_CTR_U32)
}

/// m = 1..[`IDX_ATTN_VROW_MAX`] verify rows at pos .. pos + m - 1 in ONE call, same layouts / pools / index-pool writes
/// as `qwen4moe_idx_attn_mrow2::laiath_qwen4moe_idx_attn_mrow2` (row t = the AR decode entry at pos + t, selected
/// cells identical). Numeric contract (tests/gpu_qwen4moe_idx_attn_vrow_test.rs): output within tolerance of the
/// m = 1 AR kernel (not bit-equal: the sparse FA of rows with pos + t < 8192 runs position-major on XMX with q split
/// into 3 bf16 parts and P into 3 bf16 parts hi + lo + lo2, i.e. the f32 q and P exactly; f32 accumulation order
/// differs), row t bitwise independent of m and of the other rows, R2R bitwise.
/// Scratch f32 [`idx_attn_vrow_scratch`]`(max_ctx).0`, ctr u32 `.1` zeroed once; `max_ctx` = the value the scratch was
/// sized for. -4 for out-of-contract arguments (nothing launched).
///
/// # Safety
/// As `qwen4moe::laiath_qwen4moe_idx_attn_mrow`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_idx_attn_vrow(
    m: i32, x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
    idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
    fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
    pos: i32, top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32,
    scale: f32, out: *mut f32, scratch: *mut f32, max_ctx: i32, ctr: *mut u32) -> i32 {
    let call = || unsafe {
        raw::laiath_qwen4moe_idx_attn_vrow(
            m, x, iq_w, ik_w, q_norm, k_norm, idx_pool, block_table, fa_rank, n_blocks, page_size,
            fa_q, k_pool, v_pool, kv_stride, pool_rows, pos, top_g, n_heads, n_kv, hidden, n_rot, freq_base, eps,
            scale, out, scratch, max_ctx, ctr)
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_idx_attn_vrow", "f32,bf16,i32", "f32,bf16",
        &format!("m={m} pos={pos} top_g={top_g} n_heads={n_heads} n_kv={n_kv}"), t0, dur);
    rc
}
