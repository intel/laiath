// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Host-only unit tests of the multi-card forward's pure logic (no GPU, no sycl types). `memory.rs` is included by
//! path: its host half (geometry, cross-rank check records) names no SYCL type, and its device half is
//! `cfg(feature = "sycl")` and uses external crate paths only, so the include compiles with or without the feature.
//! WP4b adds `ep_mask_weights` to this file.
#![allow(dead_code)]

#[path = "../src/memory.rs"]
mod memory;

use memory::{
    expert_hist_line, join_idx_lines, join_moe_lines, max_over_mean, pool_geometry as geometry_of, GdnGeom, IdxRow, McChecks, MoeRow, PAGE,
};

/// Per-card GDN geometry of the 2-card Qwen4-35B-A3B split: 8 qk and 16 v heads of 128, conv kernel 4.
const CARD_GDN: GdnGeom = GdnGeom { n_qk_heads: 8, n_v_heads: 16, s_k: 128, s_v: 128, conv_kernel: 4 };
/// The single-card geometry: 16 qk and 32 v heads.
const FULL_GDN: GdnGeom = GdnGeom { n_qk_heads: 16, n_v_heads: 32, s_k: 128, s_v: 128, conv_kernel: 4 };

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn pool_geometry() {
    // 10 FA layers, 1 kv head x 256 per card, 30 GDN layers.
    let g = geometry_of(10, PAGE, 1, 256, 30, CARD_GDN, 0);
    assert_eq!(g.kv_stride, 256);
    assert_eq!(g.kv_bytes_per_token_layer, 1024, "K + V bf16 of one token of one layer");
    assert_eq!(g.idx_bytes_per_token_layer, 512);
    assert_eq!(g.block_bytes, 983_040, "64 tokens x 10 layers x (1024 + 512) B (single card: 1,638,400 via block_bytes)");
    assert_eq!(15_360 * PAGE, g.block_bytes, "15,360 B per token per card (plan section 5)");
    // GDN: 16 v heads x 128 x 128 state, conv = qkv_dim 4096 x 3.
    assert_eq!(g.gdn_state_elems, 16 * 128 * 128);
    assert_eq!(g.gdn_conv_elems, 4096 * 3);
    assert_eq!(g.gdn_slot_bytes, 4 * 30 * (262_144 + 12_288));

    // A card holds exactly half of the single-card GDN slot (62.8 MiB single card).
    let full = geometry_of(10, PAGE, 2, 256, 30, FULL_GDN, 0);
    assert_eq!(full.gdn_slot_bytes, 2 * g.gdn_slot_bytes);
    assert_eq!(full.gdn_slot_bytes, 65_863_680);
    assert_eq!(full.block_bytes, 64 * 10 * (2048 + 512), "single card keeps K + V 2048 B per token per layer");

    // The PLE slab is replicated: it adds the same bytes on both.
    let g_ple = geometry_of(10, PAGE, 1, 256, 30, CARD_GDN, 1000);
    assert_eq!(g_ple.gdn_slot_bytes, g.gdn_slot_bytes + 4000);

    // Mutation (non-vacuous control): a wrong head count gives a different block size, so the asserts bind.
    let wrong = geometry_of(10, PAGE, 2, 256, 30, CARD_GDN, 0);
    assert_ne!(wrong.block_bytes, 983_040);
}

fn sample(layer: u32, hash: u64) -> McChecks {
    McChecks {
        idx: vec![IdxRow { layer: 3, sparse: true, hash }, IdxRow { layer: 7, sparse: false, hash: 5 }],
        moe: vec![MoeRow { layer, hash: hash ^ 1 }],
        expert_counts: vec![3, 0, 5],
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn checks_words_roundtrip_and_join() {
    let a = sample(0, 0x1122_3344_5566_7788);
    let words = a.to_words();
    assert_eq!(McChecks::from_words(&words), Some(a.clone()));
    assert_eq!(McChecks::from_words(&words[..words.len() - 1]), None, "truncated word list is rejected");

    let (lines, equal, sparse) = join_idx_lines(&a, &a);
    assert_eq!((lines.len(), equal, sparse), (2, 2, 1));
    assert!(lines[0].starts_with("MC-IDX layer=3 sparse=1 hash0=1122334455667788 hash1=1122334455667788"));
    // A differing hash on one layer is counted as not equal (positive control of the comparison).
    let mut b = a.clone();
    b.idx[1].hash ^= 1;
    let (_, equal_b, _) = join_idx_lines(&a, &b);
    assert_eq!(equal_b, 1);
    let (_, moe_equal) = join_moe_lines(&a, &a);
    assert_eq!(moe_equal, 1);
    b.moe[0].hash ^= 8;
    assert_eq!(join_moe_lines(&a, &b).1, 0);

    let mut m = a.clone();
    m.merge(a);
    assert_eq!(m.expert_counts, vec![6, 0, 10]);
    assert_eq!(m.idx.len(), 4);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn expert_hist_max_over_mean() {
    assert_eq!(max_over_mean(&[2, 2, 2, 2]), 1.0);
    assert_eq!(max_over_mean(&[4, 0, 0, 0]), 4.0);
    assert_eq!(max_over_mean(&[]), 0.0);
    assert_eq!(expert_hist_line(1, &[4, 0, 0, 0]), "MC-EXPERT-HIST rank=1 max_over_mean=4.000");
}

// ---- WP4b: EP mask arithmetic (host reference of the KD3 rule) ----------------------------------------------------

/// Experts per rank on the 2-card split (256 router experts, 128 local per card).
const EP_LOCAL: usize = 128;
const EP_ROUTER: usize = 256;
const EP_K: usize = 8;

/// Top-8 of the router logits with the softmax over ALL 256 logits (global weights, DA-7), ids ascending by rank.
fn router_top8(logits: &[f64]) -> Vec<(usize, f64)> {
    let mx = logits.iter().cloned().fold(f64::MIN, f64::max);
    let z: f64 = logits.iter().map(|l| (l - mx).exp()).sum();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b)));
    idx.truncate(EP_K);
    idx.into_iter().map(|e| (e, (logits[e] - mx).exp() / z)).collect()
}

/// One rank's partial: only ids in `[base, base + EP_LOCAL)` contribute, with the weight kept as the global softmax value.
fn rank_partial(top: &[(usize, f64)], base: usize, expert_out: &dyn Fn(usize) -> f64) -> f64 {
    top.iter().filter(|(e, _)| *e >= base && *e < base + EP_LOCAL).map(|(e, w)| w * expert_out(*e)).sum()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn ep_mask_weights() {
    // Deterministic pseudo-random router logits and per-expert scalar outputs.
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut both_ranks_hit = 0;
    for _ in 0..200 {
        let logits: Vec<f64> = (0..EP_ROUTER).map(|_| next() * 8.0 - 4.0).collect();
        let outs: Vec<f64> = (0..EP_ROUTER).map(|_| next() * 2.0 - 1.0).collect();
        let f = |e: usize| outs[e];
        let top = router_top8(&logits);
        let full: f64 = top.iter().map(|(e, w)| w * f(*e)).sum();
        let (p0, p1) = (rank_partial(&top, 0, &f), rank_partial(&top, EP_LOCAL, &f));
        // The two partials sum to the single-card result.
        assert!((p0 + p1 - full).abs() < 1e-12, "partials {p0} + {p1} != full {full}");
        // Ids outside the rank's range contribute zero: a rank whose range holds none of the 8 ids returns exactly 0.
        let n_lo = top.iter().filter(|(e, _)| *e < EP_LOCAL).count();
        if n_lo == 0 {
            assert_eq!(p0, 0.0);
        }
        if n_lo == EP_K {
            assert_eq!(p1, 0.0);
        }
        both_ranks_hit += (n_lo > 0 && n_lo < EP_K) as usize;
        // The weights keep the global softmax value: the 8 weights sum to < 1 (mass outside top-8 stays outside) and a
        // rank's local weights sum to at most the total, never renormalised to 1.
        let total: f64 = top.iter().map(|(_, w)| w).sum();
        let local0: f64 = top.iter().filter(|(e, _)| *e < EP_LOCAL).map(|(_, w)| w).sum();
        assert!(total < 1.0 && local0 <= total + 1e-15);
        // Non-vacuous control: renormalising each rank's weights over its own ids breaks the sum (when both ranks hold ids).
        if n_lo > 0 && n_lo < EP_K {
            let renorm = |lo: bool| -> f64 {
                let sel: Vec<&(usize, f64)> = top.iter().filter(|(e, _)| (*e < EP_LOCAL) == lo).collect();
                let z: f64 = sel.iter().map(|(_, w)| w).sum();
                sel.iter().map(|(e, w)| w / z * f(*e)).sum()
            };
            let wrong = renorm(true) + renorm(false);
            assert!((wrong - full).abs() > 1e-9 || full.abs() < 1e-9, "renormalised weights must differ from the global-weight sum");
        }
    }
    assert!(both_ranks_hit > 100, "the sample must exercise tokens routed to both ranks, got {both_ranks_hit}");
}
