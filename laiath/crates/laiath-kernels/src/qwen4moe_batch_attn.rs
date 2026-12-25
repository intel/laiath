// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings of the qwen4moe MTP batch attention `_sess` entries (task 12-10-qwen4-mtp-batch-ptl, KB5):
// `laiath_qwen4moe_fa_verify_glue_sess` (sycl/esimd_qwen4moe_fa_verify_glue.cpp) and
// `laiath_qwen4moe_idx_attn_mrow2_sess` (sycl/esimd_qwen4moe_idx_attn_mrow2.cpp): R rows of M sessions in one call,
// each row against its own session's block table / position; per session bit-identical to the solo entries.

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_fa_verify_glue_sess(
            rows: i32, qg: *const f32, q_out: *mut f32, gate: *mut f32, k: *mut f32, v: *const f32,
            q_norm: *const f32, k_norm: *const f32, positions: *const i32, mrope_section: *const i32,
            k_pool: *mut u16, v_pool: *mut u16, block_tables: *const *const i32, n_blocks: *const i32,
            row_sess: *const i32, fa_rank: i32, page_size: i32, n_heads: i32, n_kv: i32, head_dim: i32, n_rot: i32,
            theta_base: f32, eps: f32) -> i32;
        pub fn laiath_qwen4moe_idx_attn_mrow2_sess(
            rows: i32, x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
            idx_pool: *mut u16, block_tables: *const *const i32, n_blocks: *const i32, row_sess: *const i32,
            row_pos: *const i32, sess_row0: *const i32, n_sess: i32, fa_rank: i32, page_size: i32,
            fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
            top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32, scale: f32,
            out: *mut f32, scratch: *mut f32, ld_s: i32, ctr: *mut u32, rpt: i32, split: i32) -> i32;
    }
}

/// Rows per `_sess` call: `1..=BATCH_ATTN_ROWS_MAX` (= `qwen4moe::BATCH_ROWS_MAX`).
pub const BATCH_ATTN_ROWS_MAX: usize = 80;
/// Sessions per `_sess` indexer call: `1..=BATCH_ATTN_SESS_MAX` (and <= rows).
pub const BATCH_ATTN_SESS_MAX: usize = 16;
/// Rows of one session in an indexer `_sess` call: `1..=BATCH_ATTN_SESS_ROWS_MAX` (12-11 S2 KR-K1c: 5 -> 8, the
/// DFlash2 verify width; the solo verify runs such a session as its <= 5-row mrow2 chunks, which the rows equal; the
/// C++ `SESS_MMAX` pins the same value).
pub const BATCH_ATTN_SESS_ROWS_MAX: usize = 8;
/// Per-row fixed f32 of the `_sess` indexer scratch (y | qp | sel | split-K partials | m/l); the C++ static_assert
/// `SESS_ROW_FIXED_F32` pins the same value.
pub const IDX_MROW2_SESS_ROW_FIXED_F32: usize = 142_464;
/// Device submissions of one [`laiath_qwen4moe_fa_verify_glue_sess`] call (at every R and M).
pub const FA_VERIFY_GLUE_SESS_SUBMITS: u64 = 1;

/// Device submissions of one [`laiath_qwen4moe_idx_attn_mrow2_sess`] call at schedule `split` (at every R and M):
/// projection, tails, scores, rank select, radix select, sparse FA (+ the split-K combine when `split` = 1).
pub const fn idx_mrow2_sess_submits(split: i32) -> u64 {
    if split != 0 { 7 } else { 6 }
}

/// Scores row stride (f32) of [`laiath_qwen4moe_idx_attn_mrow2_sess`] valid for every session with pos + n_s <=
/// `max_ctx` (the solo `qwen4moe::idx_attn_mrow_ld_s`).
pub fn idx_attn_mrow2_sess_ld_s(max_ctx: usize) -> usize {
    crate::qwen4moe::idx_attn_mrow_ld_s(max_ctx)
}

/// Scratch element counts of [`laiath_qwen4moe_idx_attn_mrow2_sess`] for calls of up to `rows` rows: (scratch f32,
/// ctr u32). The ctr holds the per-row split-K tickets (8 u32 per row), zeroed once at allocation.
pub fn idx_attn_mrow2_sess_scratch(max_ctx: usize, rows: usize) -> (usize, usize) {
    (rows * (IDX_MROW2_SESS_ROW_FIXED_F32 + idx_attn_mrow2_sess_ld_s(max_ctx)), rows * 8)
}

/// KB5. FA glue (Q split + q/k RMSNorm + NEOX M-RoPE + bf16 K/V pool writes) over `rows` rows of several sessions
/// in ONE launch. Row r is roped at its own position triple (`positions[a * rows + r]`, the `[3 * rows]` layout) and
/// its K/V rows go to pool row `positions[r]` of the block table `block_tables[row_sess[r]]`
/// (`n_blocks[row_sess[r]]` pages). Per session, outputs and pool writes equal `qwen4moe::laiath_qwen4moe_fa_verify_glue`
/// on that session's rows alone, bit for bit. `rows` in `1..=80`; head_dim 256 / n_rot 64. Returns 0, -1
/// head_dim/n_rot, -2 bad shape / rows / null (no launch), -5 SYCL exception. A row with a negative position or a
/// page past its session's `n_blocks` writes no pool row (device-side guard).
///
/// # Safety
/// All pointers device-visible; `block_tables` / `n_blocks` hold one entry per session, `row_sess` / `positions`
/// `rows` / `3 * rows` entries with every `row_sess[r]` a valid session index; rows of different sessions map to
/// disjoint physical pool rows; row buffers sized for `rows` rows.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_fa_verify_glue_sess(
    rows: i32, qg: *const f32, q_out: *mut f32, gate: *mut f32, k: *mut f32, v: *const f32,
    q_norm: *const f32, k_norm: *const f32, positions: *const i32, mrope_section: *const i32,
    k_pool: *mut u16, v_pool: *mut u16, block_tables: *const *const i32, n_blocks: *const i32,
    row_sess: *const i32, fa_rank: i32, page_size: i32, n_heads: i32, n_kv: i32, head_dim: i32, n_rot: i32,
    theta_base: f32, eps: f32) -> i32 {
    let call = || unsafe {
        raw::laiath_qwen4moe_fa_verify_glue_sess(
            rows, qg, q_out, gate, k, v, q_norm, k_norm, positions, mrope_section, k_pool, v_pool, block_tables,
            n_blocks, row_sess, fa_rank, page_size, n_heads, n_kv, head_dim, n_rot, theta_base, eps)
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_fa_verify_glue_sess", "f32", "f32,bf16",
        &format!("rows={rows} n_heads={n_heads} n_kv={n_kv} head_dim={head_dim}"), t0, dur);
    rc
}

/// KB5. Indexer group + sparse FA (+ combine) over `rows` rows of `n_sess` sessions in one call of
/// [`idx_mrow2_sess_submits`]`(split)` launches, each launch covering all rows (no per-session or per-row launch).
/// Session s owns rows `sess_row0[s] .. sess_row0[s + 1]` (1..=8 rows at consecutive positions `row_pos[r]`, with
/// `row_sess[r] == s`), its index-pool rows through `block_tables[s]` (`n_blocks[s]` pages). Row r of `out` and the
/// index-pool rows it writes equal `qwen4moe_idx_attn_mrow2::laiath_qwen4moe_idx_attn_mrow2` (= `qwen4moe::
/// laiath_qwen4moe_idx_attn_mrow`) called on its session's rows alone, bit for bit. Used by the verify (trunk pools)
/// and by the draft (per-session MTP pools). Scratch f32 [`idx_attn_mrow2_sess_scratch`]`(max_ctx, rows).0` with
/// `ld_s` = [`idx_attn_mrow2_sess_ld_s`]`(max_ctx)`, ctr u32 `.1` zeroed once (own tickets; one call at a time per
/// scratch set). `rpt` / `split` as the solo mrow2 entry. Same model limits as the solo entry, `rows` in `1..=80`,
/// `n_sess` in `1..=min(16, rows)`; -4 bad args (nothing launched). A session failing the device-side descriptor
/// check (row counts, consecutive positions, pages, `ld_s`) writes no pool row and its out rows are NaN.
///
/// # Safety
/// All pointers device-visible; per-session arrays have `n_sess` (+1 for `sess_row0`) entries, per-row arrays
/// `rows`; sessions write disjoint physical pool rows; row buffers sized for `rows` rows.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_idx_attn_mrow2_sess(
    rows: i32, x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
    idx_pool: *mut u16, block_tables: *const *const i32, n_blocks: *const i32, row_sess: *const i32,
    row_pos: *const i32, sess_row0: *const i32, n_sess: i32, fa_rank: i32, page_size: i32,
    fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
    top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32, scale: f32,
    out: *mut f32, scratch: *mut f32, ld_s: i32, ctr: *mut u32, rpt: i32, split: i32) -> i32 {
    let call = || unsafe {
        raw::laiath_qwen4moe_idx_attn_mrow2_sess(
            rows, x, iq_w, ik_w, q_norm, k_norm, idx_pool, block_tables, n_blocks, row_sess, row_pos, sess_row0,
            n_sess, fa_rank, page_size, fa_q, k_pool, v_pool, kv_stride, pool_rows, top_g, n_heads, n_kv, hidden,
            n_rot, freq_base, eps, scale, out, scratch, ld_s, ctr, rpt, split)
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_idx_attn_mrow2_sess", "f32,bf16,i32", "f32,bf16",
        &format!("rows={rows} n_sess={n_sess} top_g={top_g} rpt={rpt} split={split}"), t0, dur);
    rc
}
