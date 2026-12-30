// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for the qwen4exp k-pool indexer + sparse paged GQA attention
// kernels in sycl/esimd_attention_qwen4exp_indexer.cpp.
//
// Design: LAIATH PR #1795 (task 11-10-qwen38-flash-next-iq2xs-s1-quality, K6-indexer-sparse-fa.md)
// (plan.md section 7 item K6). All entry points use the global in-order queue,
// return 0 on success, -4 on a shape / bound guard, -1..-3 on a SYCL / std /
// foreign exception. Decode is `m = 1` of the same entry points.
//
// Call order per FA layer and token batch [pos_start, pos_start + m):
//   1. `laiath_qwen4exp_idx_kwrite_pool_m` (raw index keys + completed groups' pooled keys)
//   2. `laiath_qwen4exp_idx_q_prep_m`      (indexer query norm + rope, in place)
//   3. `laiath_qwen4exp_idx_score_m`       (lightning-indexer scores)
//   4. `laiath_qwen4exp_idx_select_m`      (top groups + tail -> cell list)
//   5. `laiath_qwen4exp_sparse_fa_m`       (sparse attention; K/V of the batch already written)

/// Index-pool row width in bf16 elements: raw key [0,128) | pooled key [128,256).
pub const IDX_ROW: usize = 256;
/// Cells per pooled group.
pub const KPOOL: usize = 4;
/// Selected cells per split-K partial of `laiath_qwen4exp_sparse_fa_m`.
pub const SPARSE_FA_CHUNK: usize = 64;
/// Attention head dim the sparse FA kernel is built for.
pub const SPARSE_FA_HEAD_DIM: usize = 256;

/// Minimum `ld_sel` (i32 per token) of the selected-cell list for `top_g` groups.
pub fn sel_stride(top_g: usize) -> usize {
    KPOOL * top_g + KPOOL - 1
}

/// Selected cells of the token at position `pos` (`top_g` group cap): 4*min(n_vis, top_g) + tail.
pub fn n_sel(pos: usize, top_g: usize) -> usize {
    let n_vis = (pos + 1) / KPOOL;
    KPOOL * n_vis.min(top_g) + (pos + 1) % KPOOL
}

/// Split-K chunks per (token, head) of the sparse FA scratch.
pub fn sparse_fa_max_chunks(top_g: usize) -> usize {
    sel_stride(top_g).div_ceil(SPARSE_FA_CHUNK)
}

/// Scratch floats: (`part_acc`, `part_ml`) for `m` tokens, `n_heads` q heads, `top_g` groups.
pub fn sparse_fa_scratch_floats(m: usize, n_heads: usize, top_g: usize) -> (usize, usize) {
    let p = m * n_heads * sparse_fa_max_chunks(top_g);
    (p * SPARSE_FA_HEAD_DIM, p * 2)
}

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_qwen4exp_idx_kwrite_pool_m(
            idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
            pos_start: i32, m: i32, k_raw: *const f32, k_norm: *const f32,
            n_rot: i32, freq_base: f32, eps: f32,
        ) -> i32;
        pub fn laiath_qwen4exp_idx_pool_m(
            idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
            pos_start: i32, m: i32, k_norm: *const f32, n_rot: i32, freq_base: f32, eps: f32,
        ) -> i32;
        pub fn laiath_qwen4exp_idx_q_prep_m(
            q: *mut f32, q_norm: *const f32, pos_start: i32, m: i32, n_rot: i32, freq_base: f32, eps: f32,
        ) -> i32;
        pub fn laiath_qwen4exp_idx_score_m(
            q: *const f32, idx_pool: *const u16, block_table: *const i32,
            fa_rank: i32, n_blocks: i32, page_size: i32, pos_start: i32, m: i32,
            scores: *mut f32, ld_s: i32,
        ) -> i32;
        pub fn laiath_qwen4exp_idx_select_m(
            scores: *const f32, ld_s: i32, pos_start: i32, m: i32, top_g: i32,
            sel: *mut i32, ld_sel: i32,
        ) -> i32;
        pub fn laiath_qwen4exp_idx_score2_m(
            q: *const f32, idx_pool: *const u16, block_table: *const i32,
            fa_rank: i32, n_blocks: i32, page_size: i32, pos_start: i32, m: i32,
            scores: *mut f32, ld_s: i32,
        ) -> i32;
        pub fn laiath_qwen4exp_idx_score3_m(
            q: *const f32, idx_pool: *const u16, block_table: *const i32,
            fa_rank: i32, n_blocks: i32, page_size: i32, pos_start: i32, m: i32,
            scores: *mut f32, ld_s: i32,
        ) -> i32;
        pub fn laiath_qwen4exp_idx_score4_m(
            q: *const f32, idx_pool: *const u16, block_table: *const i32,
            fa_rank: i32, n_blocks: i32, page_size: i32, pos_start: i32, m: i32,
            scores: *mut f32, ld_s: i32, variant: i32,
        ) -> i32;
        pub fn laiath_qwen4exp_idx_select2_m(
            scores: *const f32, ld_s: i32, pos_start: i32, m: i32, top_g: i32,
            sel: *mut i32, ld_sel: i32,
        ) -> i32;
        pub fn laiath_qwen4exp_sparse_fa_m(
            q: *const f32, k_pool: *const u16, v_pool: *const u16, block_table: *const i32,
            fa_rank: i32, n_blocks: i32, page_size: i32, kv_stride: i32,
            sel: *const i32, ld_sel: i32, pos_start: i32, m: i32, top_g: i32,
            n_heads: i32, n_kv: i32, scale: f32, out: *mut f32, part_acc: *mut f32, part_ml: *mut f32,
        ) -> i32;
    }
}

#[cfg(feature = "sycl")]
fn traced<F: FnOnce() -> i32>(name: &'static str, shape: impl FnOnce() -> String, f: F) -> i32 {
    if !crate::trace::enabled() {
        return f();
    }
    let t0 = crate::trace::now_ns();
    let rc = f();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record(name, "f32,bf16", "f32", &shape(), t0, dur);
    rc
}

/// Write the raw index keys `k_raw[m, 128]` (f32 -> bf16) of positions
/// `[pos_start, pos_start + m)` into the paged index pool and, for every group
/// whose last member is in the range, its pooled key (mean -> RMSNorm * `k_norm`
/// -> NEOX rope at the group's first position). Requires `page_size % 4 == 0`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4exp_idx_kwrite_pool_m(
    idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
    pos_start: i32, m: i32, k_raw: *const f32, k_norm: *const f32,
    n_rot: i32, freq_base: f32, eps: f32,
) -> i32 {
    traced("laiath_qwen4exp_idx_kwrite_pool_m", || format!("pos_start={pos_start} m={m}"), || unsafe {
        raw::laiath_qwen4exp_idx_kwrite_pool_m(
            idx_pool, block_table, fa_rank, n_blocks, page_size, pos_start, m, k_raw, k_norm, n_rot, freq_base, eps)
    })
}

/// Group pooling only (the second launch of [`laiath_qwen4exp_idx_kwrite_pool_m`], verbatim): for every
/// group whose last member is in `[pos_start, pos_start + m)`, the pooled key from the raw keys already in
/// the pool. Launches nothing when no group completes in the range. Same checks and return codes.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4exp_idx_pool_m(
    idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
    pos_start: i32, m: i32, k_norm: *const f32, n_rot: i32, freq_base: f32, eps: f32,
) -> i32 {
    traced("laiath_qwen4exp_idx_pool_m", || format!("pos_start={pos_start} m={m}"), || unsafe {
        raw::laiath_qwen4exp_idx_pool_m(idx_pool, block_table, fa_rank, n_blocks, page_size, pos_start, m, k_norm, n_rot, freq_base, eps)
    })
}

/// In place: `q[m, 4, 128]` -> per head RMSNorm * `q_norm` -> NEOX rope at `pos_start + t`.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_qwen4exp_idx_q_prep_m(
    q: *mut f32, q_norm: *const f32, pos_start: i32, m: i32, n_rot: i32, freq_base: f32, eps: f32,
) -> i32 {
    traced("laiath_qwen4exp_idx_q_prep_m", || format!("pos_start={pos_start} m={m}"), || unsafe {
        raw::laiath_qwen4exp_idx_q_prep_m(q, q_norm, pos_start, m, n_rot, freq_base, eps)
    })
}

/// `scores[t, g]` (row stride `ld_s`) = sum_h relu(q[t,h] . pooled_g) / sqrt(128) for
/// `g < (pos_start + t + 1) / 4`. `ld_s >= (pos_start + m) / 4`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4exp_idx_score_m(
    q: *const f32, idx_pool: *const u16, block_table: *const i32,
    fa_rank: i32, n_blocks: i32, page_size: i32, pos_start: i32, m: i32,
    scores: *mut f32, ld_s: i32,
) -> i32 {
    traced("laiath_qwen4exp_idx_score_m", || format!("pos_start={pos_start} m={m} ld_s={ld_s}"), || unsafe {
        raw::laiath_qwen4exp_idx_score_m(q, idx_pool, block_table, fa_rank, n_blocks, page_size, pos_start, m, scores, ld_s)
    })
}

/// Top `min(n_vis, top_g)` groups (ties: lower group index) expanded to cells,
/// ascending, then the tail cells: `sel[t, 0..n_sel(pos_start + t, top_g))`.
/// `ld_sel >= sel_stride(top_g)`.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_qwen4exp_idx_select_m(
    scores: *const f32, ld_s: i32, pos_start: i32, m: i32, top_g: i32, sel: *mut i32, ld_sel: i32,
) -> i32 {
    traced("laiath_qwen4exp_idx_select_m", || format!("pos_start={pos_start} m={m} top_g={top_g}"), || unsafe {
        raw::laiath_qwen4exp_idx_select_m(scores, ld_s, pos_start, m, top_g, sel, ld_sel)
    })
}

/// v2 of [`laiath_qwen4exp_idx_score_m`] (same bits; block-table rows gathered and K rows loaded ahead).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4exp_idx_score2_m(
    q: *const f32, idx_pool: *const u16, block_table: *const i32,
    fa_rank: i32, n_blocks: i32, page_size: i32, pos_start: i32, m: i32,
    scores: *mut f32, ld_s: i32,
) -> i32 {
    traced("laiath_qwen4exp_idx_score2_m", || format!("pos_start={pos_start} m={m} ld_s={ld_s}"), || unsafe {
        raw::laiath_qwen4exp_idx_score2_m(q, idx_pool, block_table, fa_rank, n_blocks, page_size, pos_start, m, scores, ld_s)
    })
}

/// v3 of [`laiath_qwen4exp_idx_score_m`] (q4m_dec I3): bitwise equal to v2, last 4 tree levels + relu / head sum
/// vectorized over the work-item's 16 groups.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4exp_idx_score3_m(
    q: *const f32, idx_pool: *const u16, block_table: *const i32,
    fa_rank: i32, n_blocks: i32, page_size: i32, pos_start: i32, m: i32,
    scores: *mut f32, ld_s: i32,
) -> i32 {
    traced("laiath_qwen4exp_idx_score3_m", || format!("pos_start={pos_start} m={m} ld_s={ld_s}"), || unsafe {
        raw::laiath_qwen4exp_idx_score3_m(q, idx_pool, block_table, fa_rank, n_blocks, page_size, pos_start, m, scores, ld_s)
    })
}

/// DPAS idx score (q4m_dec I4): fp32 q split into `variant / 10` bf16 terms (exact residuals), bf16 keys exact, fp32
/// DPAS accumulation; NOT bitwise vs v2 (accumulation order). `variant` = 10 * terms + tokens per work item (22, 21, 31).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4exp_idx_score4_m(
    q: *const f32, idx_pool: *const u16, block_table: *const i32,
    fa_rank: i32, n_blocks: i32, page_size: i32, pos_start: i32, m: i32,
    scores: *mut f32, ld_s: i32, variant: i32,
) -> i32 {
    traced("laiath_qwen4exp_idx_score4_m", || format!("pos_start={pos_start} m={m} ld_s={ld_s} v={variant}"), || unsafe {
        raw::laiath_qwen4exp_idx_score4_m(q, idx_pool, block_table, fa_rank, n_blocks, page_size, pos_start, m, scores, ld_s, variant)
    })
}

/// v2 of [`laiath_qwen4exp_idx_select_m`] (same result; radix bin search as a group scan, not one lane).
#[cfg(feature = "sycl")]
pub unsafe fn laiath_qwen4exp_idx_select2_m(
    scores: *const f32, ld_s: i32, pos_start: i32, m: i32, top_g: i32, sel: *mut i32, ld_sel: i32,
) -> i32 {
    traced("laiath_qwen4exp_idx_select2_m", || format!("pos_start={pos_start} m={m} top_g={top_g}"), || unsafe {
        raw::laiath_qwen4exp_idx_select2_m(scores, ld_s, pos_start, m, top_g, sel, ld_sel)
    })
}

/// Sparse paged GQA attention over the selected cells: `out[m, n_heads, 256]`
/// = softmax(`scale` q.K) V. `n_heads == 12 * n_kv`; scratch sizes from
/// [`sparse_fa_scratch_floats`].
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4exp_sparse_fa_m(
    q: *const f32, k_pool: *const u16, v_pool: *const u16, block_table: *const i32,
    fa_rank: i32, n_blocks: i32, page_size: i32, kv_stride: i32,
    sel: *const i32, ld_sel: i32, pos_start: i32, m: i32, top_g: i32,
    n_heads: i32, n_kv: i32, scale: f32, out: *mut f32, part_acc: *mut f32, part_ml: *mut f32,
) -> i32 {
    traced("laiath_qwen4exp_sparse_fa_m", || format!("pos_start={pos_start} m={m} top_g={top_g} n_heads={n_heads}"), || unsafe {
        raw::laiath_qwen4exp_sparse_fa_m(
            q, k_pool, v_pool, block_table, fa_rank, n_blocks, page_size, kv_stride,
            sel, ld_sel, pos_start, m, top_g, n_heads, n_kv, scale, out, part_acc, part_ml)
    })
}
