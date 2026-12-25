// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe compressed KV layout and indexer selection bookkeeping (a separate copy of `qwen4exp_kv`, adapted; C-SEP).
//!
//! Same per-token layout as Flash Next (raw K and V, bf16, plus one `IDX_ROW` index row per token in a
//! separate paged pool addressed by the same block ids), but the model-dependent numbers (FA layer count,
//! Q heads, indexer top-k) are read from the model, not compiled in. `top_k` counts tokens: the indexer
//! selects `top_k / KPOOL` pooled groups plus the partial tail group.

use std::sync::atomic::{AtomicBool, Ordering};

pub use laiath_kernels::qwen4exp_indexer::KPOOL;
use laiath_kernels::qwen4exp_indexer::{sel_stride, sparse_fa_scratch_floats, IDX_ROW};

/// Bytes per token per FA layer of raw K+V (bf16): 2048.
pub const KV_BYTES_PER_TOKEN_PER_LAYER: usize = 2048;
/// Bytes per token per FA layer of the index pool (bf16 row): 512.
pub const IDX_BYTES_PER_TOKEN_PER_LAYER: usize = IDX_ROW * 2;
/// Bytes per token per FA layer: raw K+V 2048 plus the index row 512.
pub const BYTES_PER_TOKEN_PER_LAYER: usize = KV_BYTES_PER_TOKEN_PER_LAYER + IDX_BYTES_PER_TOKEN_PER_LAYER;
/// Live reserve blocks added to the context blocks.
pub const LIVE_RESERVE_BLOCKS: usize = 8;

/// Model-dependent KV numbers of one loaded qwen4moe model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4MoeKv {
    pub n_fa_layers: usize,
    pub n_q_heads: usize,
    /// Indexer top-k, in tokens.
    pub top_k: usize,
}

impl Qwen4MoeKv {
    pub fn new(n_fa_layers: usize, n_q_heads: usize, top_k: usize) -> Self {
        Self { n_fa_layers, n_q_heads, top_k }
    }

    /// FA layer count from `layer_types`, Q heads from `config.n_heads`, top-k from
    /// `{arch}.attention.indexer.top_k` (2048 in the Qwen4-35B-A3B header).
    pub fn from_gguf(
        gguf: &crate::model::gguf::GgufFile,
        config: &crate::model::config::ModelConfig,
    ) -> Result<Self, String> {
        let arch = gguf
            .get_str("general.architecture")
            .map_err(|e| format!("qwen4moe kv metadata: {e}"))?
            .to_string();
        let key = format!("{arch}.attention.indexer.top_k");
        let top_k = gguf.get_u32(&key).map_err(|e| format!("qwen4moe kv metadata: {e}"))? as usize;
        if top_k == 0 {
            return Err(format!("qwen4moe kv metadata: {key} is 0"));
        }
        let n_fa_layers = config
            .layer_types
            .iter()
            .filter(|t| matches!(t, crate::model::weights::LayerType::FullAttention))
            .count();
        Ok(Self::new(n_fa_layers, config.n_heads, top_k))
    }

    /// Bytes per token over all FA layers (25600 at 10 layers).
    pub fn bytes_per_token(&self) -> usize {
        self.n_fa_layers * BYTES_PER_TOKEN_PER_LAYER
    }

    /// Attention scratch sizes for `max_ctx` tokens.
    pub fn attn_scratch_sizes(&self, max_ctx: usize) -> AttnScratchSizes {
        let top_g = self.top_k / KPOOL;
        let (part_acc, part_ml) = sparse_fa_scratch_floats(1, self.n_q_heads, top_g);
        AttnScratchSizes {
            ld_s: (max_ctx / KPOOL).max(1),
            ld_sel: sel_stride(top_g),
            part_acc,
            part_ml,
        }
    }

    /// Prompt rows per indexer sub-batch: the largest multiple of 4 (>= 4) whose scratch fits `budget_bytes`.
    pub fn idx_prefill_rows(&self, max_ctx: usize, budget_bytes: usize) -> usize {
        let sz = self.attn_scratch_sizes(max_ctx);
        let per_row = (sz.ld_s + sz.ld_sel + sz.part_acc + sz.part_ml) * 4;
        ((budget_bytes / per_row) / 4 * 4).max(4)
    }

    /// Indexer selection for one query over `len` cached tokens.
    pub fn select(&self, len: usize) -> Selection {
        select(len, self.top_k)
    }
}

/// Bytes of one pool block holding `page_size` tokens over `n_fa` FA layers.
pub fn block_bytes(page_size: usize, n_fa: usize) -> usize {
    page_size * n_fa * BYTES_PER_TOKEN_PER_LAYER
}

/// u16 elements of one FA layer's index pool: `total_blocks * page_size * IDX_ROW`.
pub fn idx_pool_elems(total_blocks: usize, page_size: usize) -> usize {
    total_blocks * page_size * IDX_ROW
}

/// Attention scratch sizes for `max_ctx` tokens.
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

/// Selection bookkeeping: groups chosen by score never exceed `top_k / KPOOL`; the partial tail group is
/// always attended on top of them.
pub fn select(len: usize, top_k: usize) -> Selection {
    let groups_total = pooled_groups(len);
    let cap = top_k / KPOOL;
    let tail = has_tail_group(len);
    let scored_total = groups_total - tail as usize;
    Selection { groups_total, groups_selected: scored_total.min(cap), tail }
}

static INDEXER_LOGGED: AtomicBool = AtomicBool::new(false);

/// Print the indexer line once, at the first query whose pooled-group count exceeds `top_k / KPOOL`.
/// Returns true when this call printed it.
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

    const KV: Qwen4MoeKv = Qwen4MoeKv { n_fa_layers: 10, n_q_heads: 16, top_k: 2048 };

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-kv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn block_bytes_and_scratch_at_16_heads() {
        assert_eq!(IDX_BYTES_PER_TOKEN_PER_LAYER, 512);
        assert_eq!(KPOOL, 4);
        assert_eq!(KV.bytes_per_token(), 25600);
        assert_eq!(block_bytes(64, 10), 1_638_400);
        assert_eq!(block_bytes(64, 10), 64 * KV.bytes_per_token());
        // 16 heads, top_g 512: sel_stride 2051, 33 chunks, p = 16 * 33 = 528.
        assert_eq!(
            KV.attn_scratch_sizes(8192),
            AttnScratchSizes { ld_s: 2048, ld_sel: 2051, part_acc: 528 * 256, part_ml: 528 * 2 }
        );
        // Differs from the 24-head Flash Next value (202752 / 1584).
        assert_ne!(KV.attn_scratch_sizes(8192).part_acc, 202752);
        assert_eq!(KV.attn_scratch_sizes(262144).ld_s, 65536);
        assert_eq!(KV.attn_scratch_sizes(1).ld_s, 1);
        assert_eq!(idx_pool_elems(136, 64), 136 * 64 * 256);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-kv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn idx_prefill_rows_budget() {
        const MIB64: usize = 64 << 20;
        assert_eq!(KV.idx_prefill_rows(8192, MIB64), 116);
        assert_eq!(KV.idx_prefill_rows(262144, MIB64), 80);
        assert_eq!(KV.idx_prefill_rows(8192, 0), 4);
        for (ctx, b) in [(262144usize, MIB64), (8192, MIB64), (4096, 1 << 30), (1, MIB64), (65536, 5 << 20)] {
            let r = KV.idx_prefill_rows(ctx, b);
            assert_eq!(r % 4, 0, "ctx {ctx} budget {b}");
            assert!(r >= 4);
        }
        assert!(KV.idx_prefill_rows(8192, 128 << 20) >= KV.idx_prefill_rows(8192, MIB64));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-kv", exe="none", api="none",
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
                assert!(KV.select(l).tail);
            }
        }
        let s = KV.select(4 * 1000 + 1);
        assert_eq!((s.groups_total, s.groups_selected, s.tail), (1001, 512, true));
        let s = KV.select(1000);
        assert_eq!((s.groups_total, s.groups_selected, s.tail), (250, 250, false));
        assert_eq!(pool_blocks(8192, 64), 136);
        assert_eq!(pool_blocks(8192, 64) * block_bytes(64, 10), 136 * 1_638_400);
    }
}
