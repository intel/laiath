// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! D15a regression guards: the SWA-window locator index (`SwaWindowId` /
//! `PrefixEntry::swa_window_ids`) added on top of D16's F-1 landing.
//!
//! D15a lays an INERT read-only index alongside the pre-existing `kv_disk_id`
//! slot: `swa_window_id_at` / `swa_window_boundaries` let a caller resolve
//! WHICH boundary's window a `DiskKind::KvSwaWindow` object belongs to,
//! something `kv_disk_id_at` alone cannot do (a plain `kv_disk_id` cannot
//! distinguish "this is a SWA window" from "this is the FA-full blob" —
//! that's the OQ-10/F-6 aliasing gap this index makes detectable). Nothing
//! in production READS the new index yet (D15b, deferred); these tests pin
//! the WRITE-side invariant (INV-SW-1) and the two read-only walk APIs
//! directly against `RadixTree`.

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{DiskId, PrefixEntry, PrefixMeta, RadixTree, SwaWindowId, Tier, TokenId};
use laiath_cache::GdnSlotId;

/// KV-only Resident entry (no GDN) with one FA layer of `blocks` — the shape
/// the P7 SWA publish / a plain FA-full backup both back up. Mirrors
/// `g_new_o_swa_window_kind_per_invocation_test.rs`'s `kv_entry`.
fn kv_entry(token_len: usize, blocks: Vec<BlockId>) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta {
            kv_bytes: 10,
            gdn_bytes: 0,
            tier: Tier::Resident,
            ..Default::default()
        },
        block_refs: vec![blocks],
        gdn_slot_ids: Vec::new(),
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

/// Directly-constructed entry carrying an explicit (`kv_disk_id`,
/// `swa_window_ids`) pair, for tests that probe the carry-vs-drop rewrite
/// logic without going through a spill hook. `tier=Backed` (GPU + disk both
/// hold the KV) matches the shape `request_backup_node` actually produces
/// for a window-backed entry.
fn backed_entry_with_window(
    token_len: usize,
    blocks: Vec<BlockId>,
    disk_id: DiskId,
) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta {
            kv_bytes: 10,
            gdn_bytes: 0,
            tier: Tier::Backed,
            ..Default::default()
        },
        block_refs: vec![blocks],
        gdn_slot_ids: Vec::new(),
        page_size: 64,
        mtp_filled: false,
        gdn_disk_ids: Vec::new(),
        gdn_host_ids: Vec::new(),
        kv_disk_id: Some(disk_id),
        kv_host_id: None,
        swa_window_ids: vec![(token_len, SwaWindowId(disk_id.0))],
        mtp_block_refs: Vec::new(),
    }
}

/// P7 chunked-prefill shape: boundary entries published at 3 different
/// depths on ONE shared token path, each backed up SWA-window-only. Each
/// boundary must resolve to its OWN window object via `swa_window_id_at` —
/// not the (usually deeper) matched entry's — and a non-boundary depth must
/// resolve to `None` (falsified first: a stub returning the deepest node's
/// window unconditionally would wrongly answer `Some` at every boundary <=
/// the deepest and would collapse all three to the same id).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d15_non_deepest_boundary_resolves_its_own_window() {
    let tree = RadixTree::new();
    let tokens: Vec<TokenId> = (0..16u32).collect();

    let next_id = std::sync::atomic::AtomicU64::new(1);
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, swa_window_only| {
        assert!(swa_window_only, "this test only drives the SWA-window path");
        Some(DiskId(next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed)))
    })));

    // Shallow -> deep, as a chunked prefill publishes boundaries.
    tree.insert(&tokens[..4], kv_entry(4, vec![10, 11]));
    tree.insert(&tokens[..8], kv_entry(8, vec![10, 11, 12, 13]));
    tree.insert(&tokens[..12], kv_entry(12, vec![10, 11, 12, 13, 14, 15]));

    assert!(tree.request_backup_swa_window_forced(&tokens[..4]));
    assert!(tree.request_backup_swa_window_forced(&tokens[..8]));
    assert!(tree.request_backup_swa_window_forced(&tokens[..12]));

    let w4 = tree.swa_window_id_at(&tokens[..4]);
    let w8 = tree.swa_window_id_at(&tokens[..8]);
    let w12 = tree.swa_window_id_at(&tokens[..12]);
    assert!(w4.is_some(), "boundary at 4 must have its own window");
    assert!(w8.is_some(), "boundary at 8 must have its own window");
    assert!(w12.is_some(), "boundary at 12 must have its own window");
    assert_ne!(w4, w8, "each boundary's window must be a DISTINCT object");
    assert_ne!(w8, w12, "each boundary's window must be a DISTINCT object");
    assert_ne!(w4, w12, "each boundary's window must be a DISTINCT object");

    // A depth that is not a node boundary has no window object of its own.
    assert_eq!(
        tree.swa_window_id_at(&tokens[..6]),
        None,
        "non-boundary depth must not resolve to any boundary's window"
    );
}

/// The key discriminating test (OQ-10/F-6): a REGULAR (non-SWA) backup sets
/// `kv_disk_id` but must leave `swa_window_ids` empty — `kv_disk_id` alone
/// cannot tell a window blob from an FA-full blob, but `swa_window_id_at`
/// now can. Falsified first: a stub that populated `swa_window_ids`
/// whenever `kv_disk_id` was set (regardless of `swa_window_only`) would
/// wrongly return `Some` here.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d15_fa_full_backup_is_not_indexed_as_a_window() {
    let tree = RadixTree::new();
    let tokens: Vec<TokenId> = (0..6u32).collect();

    let next_id = std::sync::atomic::AtomicU64::new(1);
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, swa_window_only| {
        assert!(!swa_window_only, "this test only drives the FA-full path");
        Some(DiskId(next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed)))
    })));

    tree.insert(&tokens, kv_entry(6, vec![20, 21]));
    assert!(tree.request_backup_forced(&tokens), "FA-full backup must succeed");

    let r = tree.match_prefix_and_lock(&tokens);
    let entry = r.entry.as_ref().unwrap();
    assert!(entry.kv_disk_id.is_some(), "FA-full backup must set kv_disk_id");
    assert!(
        entry.swa_window_ids.is_empty(),
        "an FA-full (non-window) backup must NOT populate swa_window_ids: {:?}",
        entry.swa_window_ids
    );
    tree.unlock(&r);

    assert_eq!(
        tree.swa_window_id_at(&tokens),
        None,
        "swa_window_id_at must not resolve a window for an FA-full-only entry"
    );
}

/// `swa_window_boundaries` collects every boundary along a root-to-node
/// descent, ascending by position — not just the deepest node's window —
/// and a path that only shares a PREFIX with the indexed path must return
/// only the shared-ancestor boundaries. Falsified first: a stub returning
/// only the deepest node's single-element window list would fail the
/// 3-element ascending assertion below.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d15_boundaries_walk_returns_all_candidates_ascending() {
    let tree = RadixTree::new();
    let tokens: Vec<TokenId> = (0..16u32).collect();

    let next_id = std::sync::atomic::AtomicU64::new(1);
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, swa_window_only| {
        assert!(swa_window_only);
        Some(DiskId(next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed)))
    })));

    tree.insert(&tokens[..4], kv_entry(4, vec![10, 11]));
    tree.insert(&tokens[..8], kv_entry(8, vec![10, 11, 12, 13]));
    tree.insert(&tokens[..12], kv_entry(12, vec![10, 11, 12, 13, 14, 15]));
    assert!(tree.request_backup_swa_window_forced(&tokens[..4]));
    assert!(tree.request_backup_swa_window_forced(&tokens[..8]));
    assert!(tree.request_backup_swa_window_forced(&tokens[..12]));

    // Full descent to the deepest boundary sees all 3, ascending by pos.
    let all = tree.swa_window_boundaries(&tokens[..12]);
    assert_eq!(all.len(), 3, "expected all 3 boundaries: {all:?}");
    assert_eq!(all[0].0, 4);
    assert_eq!(all[1].0, 8);
    assert_eq!(all[2].0, 12);
    assert!(all[0].0 < all[1].0 && all[1].0 < all[2].0, "must be ascending");

    // A query that diverges right after the shared [..8] prefix only sees
    // the two shared-ancestor boundaries, not the (unrelated) 3rd.
    let mut diverging = tokens[..8].to_vec();
    diverging.extend_from_slice(&[999, 998, 997, 996]);
    let shared = tree.swa_window_boundaries(&diverging);
    assert_eq!(
        shared.len(),
        2,
        "a path sharing only [..8] must see only the 4/8 boundaries: {shared:?}"
    );
    assert_eq!(shared[0].0, 4);
    assert_eq!(shared[1].0, 8);
}

/// INV-SW-1 spot-check: the index tracks `kv_disk_id` — carried when
/// `kv_disk_id` is unchanged across a rewrite, dropped the moment it
/// changes. Two production rewrite sites stand in for "changed" /
/// "unchanged": the insert-overwrite `can_inherit` branch (radix.rs) drops
/// `kv_disk_id` (hence the window) when the fresh overwrite carries no KV
/// blocks of its own; `record_restored_gdn_slot` never touches `kv_disk_id`
/// at all, so the window must survive it untouched.
///
/// Falsified first: replacing the insert-overwrite carry/drop guard
/// (`radix.rs`'s `let swa_window_ids = if carry_kv == old.kv_disk_id {
/// old.swa_window_ids.clone() } else { Vec::new() };`) with an
/// unconditional `old.swa_window_ids.clone()` makes Part A's assertion
/// fail (`left: Some(SwaWindowId(500)), right: None`), confirming this
/// test actually exercises the drop branch and isn't vacuously true.
/// Restored and re-confirmed passing before landing.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d15_index_follows_kv_disk_id_across_rewrites() {
    // --- Part A: kv_disk_id CHANGES (insert-overwrite, new entry has no KV
    // blocks of its own) -> the window index must be dropped. ---
    let tree_a = RadixTree::new();
    tree_a.set_block_release_hook(Some(Box::new(move |_ids, _mtp| {})));
    tree_a.set_disk_release_hook(Some(Box::new(move |_ids| {})));
    let old = backed_entry_with_window(4, vec![30, 31], DiskId(500));
    tree_a.insert(&[1, 2, 3, 4], old);
    assert_eq!(
        tree_a.swa_window_id_at(&[1, 2, 3, 4]),
        Some(SwaWindowId(500)),
        "sanity: window indexed before the overwrite"
    );

    // Fresh overwrite at the SAME path/token_len with NO KV blocks of its
    // own (a GDN-only re-finalize shape) -> can_inherit's new_has_kv=false
    // -> carry_kv=None, which differs from the old kv_disk_id -> both
    // kv_disk_id and swa_window_ids must be dropped, not just the former.
    // The fresh entry carries its OWN (non-empty) `gdn_disk_ids` so the
    // insert-overwrite rewrite actually executes (`carry_kv.is_some() ||
    // !carried_gdn.is_empty()` must be true) rather than short-circuiting on
    // an all-empty fresh entry, which would trivially "clear" the window via
    // the fresh entry's own already-empty field instead of exercising the
    // carry-vs-drop decision this test targets.
    let fresh = PrefixEntry {
        token_len: 4,
        meta: PrefixMeta { tier: Tier::Resident, ..Default::default() },
        block_refs: Vec::new(),
        gdn_slot_ids: Vec::new(),
        page_size: 64,
        mtp_filled: false,
        gdn_disk_ids: vec![(2, DiskId(999))],
        gdn_host_ids: Vec::new(),
        kv_disk_id: None,
        kv_host_id: None,
        swa_window_ids: Vec::new(),
        mtp_block_refs: Vec::new(),
    };
    tree_a.insert(&[1, 2, 3, 4], fresh);
    assert_eq!(
        tree_a.swa_window_id_at(&[1, 2, 3, 4]),
        None,
        "kv_disk_id changed (dropped) across the overwrite -> window index must be dropped too"
    );

    // --- Part B: kv_disk_id UNCHANGED (record_restored_gdn_slot only
    // touches the GDN dimension) -> the window index must survive. ---
    let tree_b = RadixTree::new();
    let old_b = backed_entry_with_window(4, vec![40, 41], DiskId(600));
    tree_b.insert(&[5, 6, 7, 8], old_b);
    assert_eq!(tree_b.swa_window_id_at(&[5, 6, 7, 8]), Some(SwaWindowId(600)));

    let recorded = tree_b.record_restored_gdn_slot(&[5, 6, 7, 8], 4, GdnSlotId(1));
    assert!(recorded, "record_restored_gdn_slot must succeed on a fresh pos");
    assert_eq!(
        tree_b.swa_window_id_at(&[5, 6, 7, 8]),
        Some(SwaWindowId(600)),
        "kv_disk_id is untouched by record_restored_gdn_slot -> window index must survive"
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
