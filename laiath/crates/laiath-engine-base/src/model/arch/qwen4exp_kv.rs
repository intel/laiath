// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp compressed KV layout and indexer selection bookkeeping (WP7, plan C-KV).
//!
//! Per FA layer, per token: raw K and V (2 x 256 x 2 heads, bf16 RNE), the 128-wide
//! index key (bf16) and one pooled key per `KPOOL` tokens (the last partial group
//! is always kept). The index rows live in a separate paged bf16 pool of
//! `IDX_ROW` u16 per token, addressed by the same block ids as K/V.
//! `top_k` counts tokens: the indexer selects `top_k / KPOOL`
//! pooled groups plus the partial tail group. The sparse FA kernel (K6) is not
//! here; this module owns layout and selection bookkeeping only.

use std::sync::atomic::{AtomicBool, Ordering};

/// Full-attention layers carrying KV.
pub const N_FA_LAYERS: usize = 12;
/// Compress ratio: tokens per pooled key.
pub use laiath_kernels::qwen4exp_indexer::KPOOL;
use laiath_kernels::qwen4exp_indexer::{sel_stride, sparse_fa_scratch_floats, IDX_ROW};
/// Indexer top-k, in tokens.
pub const TOP_K: usize = 2048;
/// Q heads of the sparse FA kernel (K6 caller constant).
pub const N_Q_HEADS: usize = 24;
/// Bytes per token per FA layer of raw K+V (bf16): 2048.
pub const KV_BYTES_PER_TOKEN_PER_LAYER: usize = 2048;
/// Bytes per token per FA layer of the index pool (bf16 row): 512 = raw key 256 + pooled key 256.
pub const IDX_BYTES_PER_TOKEN_PER_LAYER: usize = IDX_ROW * 2;
/// Bytes per token per FA layer: raw K+V 2048 plus the index row 512.
pub const BYTES_PER_TOKEN_PER_LAYER: usize =
    KV_BYTES_PER_TOKEN_PER_LAYER + IDX_BYTES_PER_TOKEN_PER_LAYER;
/// Bytes per token over all FA layers (plan C-KV): 30720.
pub const BYTES_PER_TOKEN: usize = N_FA_LAYERS * BYTES_PER_TOKEN_PER_LAYER;
/// Live reserve blocks added to the context blocks (plan 6.4).
pub const LIVE_RESERVE_BLOCKS: usize = 8;

/// Bytes of one pool block holding `page_size` tokens.
pub fn block_bytes(page_size: usize) -> usize {
    page_size * BYTES_PER_TOKEN
}

/// u16 elements of one FA layer's index pool: `total_blocks * page_size * IDX_ROW`.
pub fn idx_pool_elems(total_blocks: usize, page_size: usize) -> usize {
    total_blocks * page_size * IDX_ROW
}

/// Attention scratch sizes WP5c2 allocates for `max_ctx` tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttnScratchSizes {
    /// Pooled-key columns per token row of the score buffer: `max_ctx / KPOOL` (>= 1).
    pub ld_s: usize,
    /// Selected-cell list stride (i32 per token).
    pub ld_sel: usize,
    /// Sparse FA partial accumulator floats (m = 1).
    pub part_acc: usize,
    /// Sparse FA partial max/sum floats (m = 1).
    pub part_ml: usize,
}

pub fn attn_scratch_sizes(max_ctx: usize) -> AttnScratchSizes {
    let top_g = TOP_K / KPOOL;
    let (part_acc, part_ml) = sparse_fa_scratch_floats(1, N_Q_HEADS, top_g);
    AttnScratchSizes {
        ld_s: (max_ctx / KPOOL).max(1),
        ld_sel: sel_stride(top_g),
        part_acc,
        part_ml,
    }
}

/// Prompt rows per indexer sub-batch (plan C-ATTN-PF, DA-20): the largest multiple of 4 (>= 4) with
/// `rows x (ld_s + ld_sel + ld_mask) x 4 <= budget_bytes` (scores + selected cells + prefill group mask per row,
/// no split-K partials: the prefill FA is the DPAS core, WP-S1q25b). The caller caps it at the chunk's row count.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn idx_prefill_rows(max_ctx: usize, budget_bytes: usize) -> usize {
    let sz = attn_scratch_sizes(max_ctx);
    let ld_mask = laiath_kernels::qwen4moe::fa_prefill_mask_words(max_ctx);
    let per_row = (sz.ld_s + sz.ld_sel + ld_mask) * 4;
    ((budget_bytes / per_row) / 4 * 4).max(4)
}

/// Pool blocks for `max_ctx` tokens: ceil(max_ctx / page_size) + live reserve.
pub fn pool_blocks(max_ctx: usize, page_size: usize) -> usize {
    max_ctx.div_ceil(page_size) + LIVE_RESERVE_BLOCKS
}

/// Pooled-group count for a sequence of `len` tokens (last partial group kept).
pub fn pooled_groups(len: usize) -> usize {
    len.div_ceil(KPOOL)
}

/// True when the last pooled group is partial (`len % KPOOL != 0`).
pub fn has_tail_group(len: usize) -> bool {
    len % KPOOL != 0
}

/// Indexer selection for one query over `len` cached tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Selection {
    pub groups_total: usize,
    /// Groups chosen by score (`min(groups_total, top_k / KPOOL)`, tail excluded).
    pub groups_selected: usize,
    /// The partial tail group is attended in addition (when present).
    pub tail: bool,
}

/// Selection bookkeeping: groups chosen by score never exceed `top_k / KPOOL`;
/// the partial tail group is always attended on top of them. Below `top_k`
/// tokens every group is selected (exact attention).
pub fn select(len: usize, top_k: usize) -> Selection {
    let groups_total = pooled_groups(len);
    let cap = top_k / KPOOL;
    let tail = has_tail_group(len);
    // The tail group is attended unconditionally, so it is not part of the scored budget.
    let scored_total = groups_total - tail as usize;
    Selection { groups_total, groups_selected: scored_total.min(cap), tail }
}

static INDEXER_LOGGED: AtomicBool = AtomicBool::new(false);

/// Print the C-LOG indexer line once, at the first query whose pooled-group
/// count exceeds `top_k / KPOOL`. Returns true when this call printed it.
pub fn note_query(len: usize, top_k: usize) -> bool {
    let groups_total = pooled_groups(len);
    let cap = top_k / KPOOL;
    if groups_total <= cap {
        return false;
    }
    if INDEXER_LOGGED.swap(true, Ordering::Relaxed) {
        return false;
    }
    eprintln!("[indexer] top_k={top_k} groups_selected={cap} groups_total={groups_total}");
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn idx_row_and_attn_scratch_sizes() {
        assert_eq!(IDX_BYTES_PER_TOKEN_PER_LAYER, 512);
        assert_eq!(IDX_BYTES_PER_TOKEN_PER_LAYER, IDX_ROW * 2);
        assert_eq!(KPOOL, 4);
        assert_eq!(BYTES_PER_TOKEN, 30720);
        assert_eq!(
            attn_scratch_sizes(8192),
            AttnScratchSizes { ld_s: 2048, ld_sel: 2051, part_acc: 202752, part_ml: 1584 }
        );
        assert_eq!(attn_scratch_sizes(262144).ld_s, 65536);
        assert_eq!(attn_scratch_sizes(1).ld_s, 1);
        assert_eq!(idx_pool_elems(136, 64), 136 * 64 * 256);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-kv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn idx_prefill_rows_budget() {
        const MIB64: usize = 64 << 20;
        // per row (ld_s + ld_sel + ld_mask) x 4: 262144 -> (65536 + 2051 + 2048) x 4, 8192 -> (2048 + 2051 + 64) x 4,
        // 17408 -> (4352 + 2051 + 136) x 4.
        assert_eq!(idx_prefill_rows(262144, MIB64), 240);
        assert_eq!(idx_prefill_rows(8192, MIB64), 4028);
        assert_eq!(idx_prefill_rows(17408, MIB64), 2564);
        // Below one 4-row group the floor is 4.
        assert_eq!(idx_prefill_rows(262144, 1 << 20), 4);
        assert_eq!(idx_prefill_rows(8192, 0), 4);
        for (ctx, b) in [(262144usize, MIB64), (8192, MIB64), (4096, 1 << 30), (1, MIB64), (65536, 5 << 20)] {
            let r = idx_prefill_rows(ctx, b);
            assert_eq!(r % 4, 0, "ctx {ctx} budget {b}");
            assert!(r >= 4);
        }
        // Monotone in the budget.
        assert!(idx_prefill_rows(8192, 128 << 20) >= idx_prefill_rows(8192, MIB64));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-kv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tail_group_and_pool_bytes() {
        for k in [1usize, 2, 100, 512] {
            let len = 4 * k;
            assert_eq!(pooled_groups(len), k);
            assert!(!has_tail_group(len));
            for r in 1..=3 {
                let l = len + r;
                assert_eq!(pooled_groups(l), k + 1, "len {l}");
                assert!(has_tail_group(l));
                assert!(select(l, TOP_K).tail);
            }
        }
        // Past top_k/4 = 512 groups: 512 scored + tail, never dense.
        let s = select(4 * 1000 + 1, TOP_K);
        assert_eq!((s.groups_total, s.groups_selected, s.tail), (1001, 512, true));
        let s = select(1000, TOP_K);
        assert_eq!((s.groups_total, s.groups_selected, s.tail), (250, 250, false));
        // Pool bytes for max_ctx 8192 (V10).
        assert_eq!(block_bytes(64), 1966080);
        assert_eq!(pool_blocks(8192, 64), 136);
        assert_eq!(pool_blocks(8192, 64) * block_bytes(64), 267386880);
        assert_eq!(pool_blocks(32768, 64), 520);
        assert_eq!(pool_blocks(262144, 64), 4104);
    }
}
