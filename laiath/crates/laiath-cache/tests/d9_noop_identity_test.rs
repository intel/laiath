// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! D9 gate 3: with no verb (`acquire_session_ref` / `release_session_ref` /
//! `pin_with_ttl` / a non-default `kv_evict_policy`) ever invoked, the
//! Wave B/C additions to `RadixTree` (3-state pin, `expire_pins` fast path,
//! `RawLruPolicy` score, priority immunity, session_ref tiebreak) must all
//! sit at their inert/zero default and produce EXACTLY the same match
//! result and eviction order a pre-Wave-C tree would have.
//!
//! Scope limit (confirmed with the task that added this file): this is a
//! PRACTICAL gate -- match-result-identical and eviction-victim-identical
//! at default state -- not a literal whole-tree bit-for-bit diff against a
//! hypothetical pre-Wave-C build (no such build artifact exists to diff
//! against).
//!
//! `make_entry_with` mirrors `radix_eviction_test.rs`'s helper of the same
//! name (kept local rather than shared, matching that file's own pattern of
//! not exporting a shared test-fixture module).
//!
//! `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: D9 gate 3 is
//! a layering/backward-compatibility invariant (no verb called -> identical
//! pre-Wave-C behavior) with no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md`
//! §P1 exemption, matching the sibling `d9_layering_gate_test.rs` (gate 1)
//! rationale.

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree, ResourceKind};
use laiath_cache::GdnSlotId;

fn make_entry_with(
    token_len: usize,
    block_refs: Vec<Vec<BlockId>>,
    gdn_slot_ids: Vec<(usize, GdnSlotId)>,
    kv_bytes: usize,
    gdn_bytes: usize,
) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes, gdn_bytes, ..Default::default() },
        block_refs,
        gdn_slot_ids,
        page_size: 64,
        mtp_filled: false,
        gdn_disk_ids: Vec::new(),
        gdn_host_ids: Vec::new(),
        kv_disk_id: None,
        kv_host_id: None,
        swa_window_ids: Vec::new(),
        mtp_block_refs: Vec::new(),
    }
}

/// Six disjoint single-token leaves, inserted in order. `insert` stamps
/// `last_access` via the tree's own logical clock (`self.tick()`), which is
/// strictly increasing per call -- no extra "touch" is needed to establish
/// insertion order as access order.
///
/// Survival/absence is checked via `session_ref_for_test` (a genuinely
/// non-touching exact-match lookup, per its own doc comment), NOT
/// `match_prefix_and_lock` -- the latter updates `last_access` on every
/// call (see its node-touch stores), which would itself perturb the very
/// LRU order this test is trying to observe.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d9_untouched_tree_evicts_in_strict_lru_order() {
    let tree = RadixTree::new();
    let paths: Vec<[u32; 1]> = (1..=6u32).map(|t| [t]).collect();
    for (i, p) in paths.iter().enumerate() {
        tree.insert(p, make_entry_with(1, vec![vec![(i as u32 + 1) * 10]], vec![], 10, 0));
    }

    for (i, p) in paths.iter().enumerate() {
        assert!(
            tree.evict_one_lru(ResourceKind::FaBlocks),
            "step {i}: an evictable leaf must remain"
        );
        assert!(
            tree.session_ref_for_test(p).is_none(),
            "step {i}: path {p:?} (insert order {i}) must be the LRU victim -- \
             oldest-first, untouched"
        );
        for later in &paths[i + 1..] {
            assert!(
                tree.session_ref_for_test(later).is_some(),
                "step {i}: path {later:?} must not be evicted before its turn"
            );
        }
    }
    assert!(
        !tree.evict_one_lru(ResourceKind::FaBlocks),
        "tree must be fully drained after 6 evictions of 6 leaves"
    );
}

/// `match_prefix_and_lock`'s result (matched length + entry identity) must
/// be byte-identical before and after a `high`-priority `acquire_session_ref`
/// on the same path -- the D9 claim that priority/session_ref are invisible
/// to the matching path itself, not merely to eviction order.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d9_prefix_match_is_blind_to_priority_and_session_ref() {
    let tree = RadixTree::new();
    // Two overlapping paths: [1,2] (parent-ish shared prefix) and its
    // extension [1,2,3,4].
    tree.insert(&[1, 2], make_entry_with(2, vec![vec![10, 11]], vec![], 20, 0));
    tree.insert(
        &[1, 2, 3, 4],
        make_entry_with(4, vec![vec![10, 11, 12, 13]], vec![], 40, 0),
    );

    let before = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
    let before_matched_len = before.matched_len;
    let before_aligned_len = before.aligned_matched_len;
    let before_entry_ptr = before.entry.as_ref().map(std::sync::Arc::as_ptr);
    tree.unlock(&before);

    assert!(
        tree.acquire_session_ref(&[1, 2, 3, 4], PrefixMeta::PRIO_HIGH),
        "sanity: the exact-match entry must exist for acquire_session_ref to hit it"
    );

    let after = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
    assert_eq!(after.matched_len, before_matched_len, "matched_len must be unaffected");
    assert_eq!(
        after.aligned_matched_len, before_aligned_len,
        "aligned_matched_len must be unaffected"
    );
    assert_eq!(
        after.entry.as_ref().map(std::sync::Arc::as_ptr),
        before_entry_ptr,
        "the matched entry's identity must be unaffected by priority/session_ref"
    );
    tree.unlock(&after);
}

/// After a full insert/match/evict cycle with NO verb ever called, pin
/// count, pinned bytes, and every surviving path's `(priority, session_ref)`
/// must be exactly the untouched default: `(PRIO_NORMAL, 0)`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d9_no_verb_leaves_no_trace() {
    let tree = RadixTree::new();
    tree.insert(&[1], make_entry_with(1, vec![vec![10]], vec![], 10, 0));
    tree.insert(&[2], make_entry_with(1, vec![vec![20]], vec![], 10, 0));
    tree.insert(&[3], make_entry_with(1, vec![vec![30]], vec![], 10, 0));

    // Touch [1] so it becomes the newest by `last_access`, making [2] the
    // LRU victim below -- matching (a read-only verb) is exercised here
    // too, not just insert/evict.
    let r = tree.match_prefix_and_lock(&[1]);
    tree.unlock(&r);
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
    assert!(
        tree.session_ref_for_test(&[2u32]).is_none(),
        "sanity: [2] is the oldest-by-last_access leaf and must be the victim"
    );

    assert_eq!(tree.pin_count_for_test(), 0, "no verb ever pinned anything");
    assert_eq!(tree.pinned_bytes_for_test(), 0, "no verb ever pinned anything");

    for p in [[1u32], [3u32]] {
        assert_eq!(
            tree.session_ref_for_test(&p),
            Some((PrefixMeta::PRIO_NORMAL, 0)),
            "surviving path {p:?} must be untouched: (PRIO_NORMAL, 0)"
        );
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
