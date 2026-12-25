// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Regression tests for the three Wave-3 host-KV-tier gaps found by an
//! independent `task-done-audit` (docs/architecture/adr-host-kv-tier.md
//! §3.1 INV-H1/H3, §4.3(5) single-owner release discipline, §6.4
//! byte-accounting-symmetric trap):
//!
//! Gap 1 — a `HostResident` entry's `kv_host_id` was never released on
//! `remove_leaf` / `remove_leaf_inline` / the entry-overwrite (re-finalize)
//! path — only the lost-race cleanup inside `demote_leaf_kv_to_host_core`
//! fired `HostReleaseCallback`.
//!
//! Gap 2 — `total_bytes` was decremented once at host-demote time (a tier
//! MOVE, not a free — the bytes reappear as `host_bytes`, still counted in
//! `byte_size()`) AND again at reclaim time (`freed = entry.byte_size()`
//! already includes that same `host_bytes` charge), double-subtracting and
//! risking a `usize` underflow.
//!
//! Gap 3 — verified ALREADY CLOSED by `host_blob_store.rs`'s regression
//! test (`kind_mismatch_kvobject_vs_swawindow_is_rejected`) as a side effect
//! of Wave 4's kind-tagging discipline; nothing to add here.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{
    DemoteOutcome, DiskId, HostBlobId, PrefixEntry, PrefixMeta, RadixTree, ResourceKind,
    SpillPolicy, Tier, TokenId,
};
use laiath_cache::GdnSlotId;

fn make_entry(
    token_len: usize,
    kv_bytes: usize,
    block_refs: Vec<Vec<BlockId>>,
    gdn_slot_ids: Vec<(usize, GdnSlotId)>,
) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes, ..Default::default() },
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

/// Installs the host-spill (monotone id) + host-release (counting) hook
/// pair, mirroring `radix_host_demote_test.rs::install_hooks`'s host half.
struct HostHooks {
    release_count: Arc<Mutex<usize>>,
    released_ids: Arc<Mutex<Vec<u64>>>,
}

fn install_host_hooks(tree: &RadixTree) -> HostHooks {
    let next_id = Arc::new(Mutex::new(0u64));
    let ni = next_id.clone();
    tree.set_kv_host_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        let mut n = ni.lock().unwrap();
        let id = *n;
        *n += 1;
        Some(HostBlobId(id))
    })));

    let release_count = Arc::new(Mutex::new(0usize));
    let released_ids = Arc::new(Mutex::new(Vec::<u64>::new()));
    let rc = release_count.clone();
    let ri = released_ids.clone();
    tree.set_host_release_hook(Some(Box::new(move |ids| {
        if !ids.is_empty() {
            *rc.lock().unwrap() += 1;
        }
        ri.lock().unwrap().extend(ids.iter().map(|h| h.0));
    })));

    // Required side hooks so eviction doesn't panic / no-ops safely.
    tree.set_block_release_hook(Some(Box::new(move |_ids: &HashSet<BlockId>, _mtp| {})));
    tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));
    tree.set_disk_release_hook(Some(Box::new(move |_ids: &[DiskId]| {})));

    HostHooks { release_count, released_ids }
}

// ---------------------------------------------------------------------
// Gap 1a: `remove_leaf` (non-inline, `evict_one_lru`) releases a dropping
// `HostResident` entry's `kv_host_id`.
// ---------------------------------------------------------------------
#[test]
fn remove_leaf_releases_host_blob() {
    let tree = RadixTree::new();
    let hooks = install_host_hooks(&tree);

    let tokens: Vec<TokenId> = vec![1, 2, 3];
    // Carries a GDN slot so the HostResident leaf (block_refs empty by
    // construction) is still selectable via `AnyEvictable`'s `has_slots`
    // filter — a HostResident leaf never sets `has_blocks`.
    tree.insert(&tokens, make_entry(3, 64, vec![vec![100, 101]], vec![(256, GdnSlotId(9))]));

    let outcome = tree.demote_path_kv_to_host(&tokens, false);
    assert_eq!(outcome, DemoteOutcome::Demoted);
    {
        let r = tree.match_prefix_and_lock(&tokens);
        let e = r.entry.as_ref().unwrap();
        assert_eq!(e.meta.tier, Tier::HostResident);
        assert!(e.kv_host_id.is_some());
        tree.unlock(&r);
    }
    assert_eq!(*hooks.release_count.lock().unwrap(), 0, "host blob still live pre-reclaim");

    assert!(
        tree.evict_one_lru(ResourceKind::AnyEvictable),
        "the HostResident+GDN leaf must be selected and reclaimed"
    );

    assert_eq!(
        *hooks.release_count.lock().unwrap(),
        1,
        "remove_leaf must fire HostReleaseCallback for the dropping entry's kv_host_id \
         (Wave-3-audit Gap 1)"
    );
    assert_eq!(hooks.released_ids.lock().unwrap().as_slice(), &[0u64]);
}

// ---------------------------------------------------------------------
// Gap 1b: `remove_leaf_inline` (`evict_one_lru_inline`) releases a
// dropping `HostResident` entry's `kv_host_id`.
// ---------------------------------------------------------------------
#[test]
fn remove_leaf_inline_releases_host_blob() {
    let tree = RadixTree::new();
    let hooks = install_host_hooks(&tree);

    let tokens: Vec<TokenId> = vec![4, 5, 6];
    tree.insert(&tokens, make_entry(3, 64, vec![vec![200, 201]], vec![(256, GdnSlotId(11))]));

    let outcome = tree.demote_path_kv_to_host(&tokens, false);
    assert_eq!(outcome, DemoteOutcome::Demoted);

    let evicted = tree.evict_one_lru_inline(ResourceKind::AnyEvictable);
    assert!(evicted.is_some(), "the HostResident+GDN leaf must be selected and reclaimed");

    assert_eq!(
        *hooks.release_count.lock().unwrap(),
        1,
        "remove_leaf_inline must fire HostReleaseCallback for the dropping entry's \
         kv_host_id (Wave-3-audit Gap 1)"
    );
    assert_eq!(hooks.released_ids.lock().unwrap().as_slice(), &[0u64]);
}

// ---------------------------------------------------------------------
// Gap 1c: the entry-overwrite (re-finalize) path releases the OLD entry's
// `kv_host_id` when the old entry is `HostResident` (never inheritable —
// `old_has_gpu_copy` is false for `HostResident`, so it always takes the
// "cannot inherit -> release" branch).
// ---------------------------------------------------------------------
#[test]
fn overwrite_releases_old_host_blob() {
    let tree = RadixTree::new();
    let hooks = install_host_hooks(&tree);

    let tokens: Vec<TokenId> = vec![7, 8, 9];
    tree.insert(&tokens, make_entry(3, 64, vec![vec![300, 301]], Vec::new()));

    let outcome = tree.demote_path_kv_to_host(&tokens, false);
    assert_eq!(outcome, DemoteOutcome::Demoted);
    assert_eq!(*hooks.release_count.lock().unwrap(), 0);

    // Fresh re-finalize at the SAME path (same token_len) — content
    // superseded, old entry (HostResident) cannot be inherited from.
    tree.insert(&tokens, make_entry(3, 32, vec![vec![400, 401]], Vec::new()));

    assert_eq!(
        *hooks.release_count.lock().unwrap(),
        1,
        "insert-overwrite must release the OLD entry's kv_host_id when it cannot be \
         inherited (Wave-3-audit Gap 1)"
    );
    assert_eq!(hooks.released_ids.lock().unwrap().as_slice(), &[0u64]);

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::Resident, "new entry replaces the old wholesale");
    assert!(e.kv_host_id.is_none());
    tree.unlock(&r);
}

// ---------------------------------------------------------------------
// Gap 2: byte-accounting net-zero round trip. Insert with known kv_bytes,
// host-demote (must NOT change `used_bytes()` — tier move, budget-neutral),
// then reclaim (must return `used_bytes()` to exactly its pre-insert
// value, not double-subtract / underflow).
// ---------------------------------------------------------------------
#[test]
fn host_demote_then_reclaim_is_byte_neutral_round_trip() {
    let tree = RadixTree::new();
    let _hooks = install_host_hooks(&tree);

    assert_eq!(tree.used_bytes(), 0);

    let tokens: Vec<TokenId> = vec![10, 11, 12];
    let kv_bytes = 128usize;
    // Carries a GDN slot purely so the HostResident leaf stays selectable
    // for reclaim via `AnyEvictable` (see the `remove_leaf_releases_host_blob`
    // comment above) — its GDN byte charge is 0 so it doesn't muddy the KV
    // byte-accounting assertions.
    tree.insert(&tokens, make_entry(3, kv_bytes, vec![vec![500, 501]], vec![(256, GdnSlotId(21))]));
    assert_eq!(tree.used_bytes(), kv_bytes, "insert charges kv_bytes to used_bytes()");

    let outcome = tree.demote_path_kv_to_host(&tokens, false);
    assert_eq!(outcome, DemoteOutcome::Demoted);
    assert_eq!(
        tree.used_bytes(),
        kv_bytes,
        "host-demote is a tier MOVE (kv_bytes -> host_bytes), not a free — \
         used_bytes() must stay exactly what it was before the demote \
         (Wave-3-audit Gap 2: the pre-fix code wrongly decremented here)"
    );

    assert!(
        tree.evict_one_lru(ResourceKind::AnyEvictable),
        "the HostResident+GDN leaf must be reclaimed"
    );
    assert_eq!(
        tree.used_bytes(),
        0,
        "reclaiming the host-demoted entry must return used_bytes() to EXACTLY its \
         pre-insert value (net zero) — the pre-fix code double-subtracted kv_bytes \
         (once at demote, once at reclaim), which for a real workload would \
         underflow the usize/AtomicUsize counter (Wave-3-audit Gap 2)"
    );
}

// ---------------------------------------------------------------------
// Gap 2 (T3 leg, found while tracing every `total_bytes` mutation site per
// the task's instruction): `demote_coldest_host_kv_to_disk` (HostResident
// -> OnDisk) must decrement `used_bytes()` by the vacating `host_bytes` —
// unlike T1/T2 this transition is NOT budget-neutral (an `OnDisk` entry's
// `byte_size()` is defined as 0), so the bytes really do leave
// `total_bytes`'s domain here.
// ---------------------------------------------------------------------
#[test]
fn t3_host_to_disk_demote_decrements_used_bytes() {
    let tree = RadixTree::new();
    let _host_hooks = install_host_hooks(&tree);
    let next_disk_id = Arc::new(Mutex::new(0u64));
    let ndi = next_disk_id.clone();
    tree.set_host_kv_to_disk_hook(Some(Box::new(move |_host_id, _kind, _full_path| {
        let mut n = ndi.lock().unwrap();
        let id = *n;
        *n += 1;
        Some(DiskId(id))
    })));

    let tokens: Vec<TokenId> = vec![13, 14, 15];
    let kv_bytes = 96usize;
    tree.insert(&tokens, make_entry(3, kv_bytes, vec![vec![600, 601]], Vec::new()));
    assert_eq!(tree.used_bytes(), kv_bytes);

    assert_eq!(tree.demote_path_kv_to_host(&tokens, false), DemoteOutcome::Demoted);
    assert_eq!(tree.used_bytes(), kv_bytes, "T1 host-demote is budget-neutral");

    assert!(
        tree.demote_coldest_host_kv_to_disk(),
        "T3 must select and demote the sole HostResident candidate"
    );
    assert_eq!(
        tree.used_bytes(),
        0,
        "T3 (HostResident -> OnDisk) must decrement used_bytes() by the vacating \
         host_bytes charge — OnDisk entries are permanently zero-charged \
         (Wave-3-audit Gap 2, T3 leg)"
    );

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::OnDisk);
    assert!(e.kv_host_id.is_none());
    assert!(e.kv_disk_id.is_some());
    tree.unlock(&r);
}

// ---------------------------------------------------------------------
// G-3 (found by a 3rd independent task-done-audit round, adr-host-kv-tier.md
// §8 Wave 5): `strip_gdn_from_node` (the GDN-only strip of an INTERNAL node,
// keeps KV) used to swap in a replacement entry with
// `gdn_host_ids: Vec::new()` WITHOUT releasing the OLD entry's
// `gdn_host_ids` first — dropping, not releasing, any host-spilled GDN
// snapshot ids. This is the identical leak class already fixed at the
// insert-overwrite site (`old_host` in the main insert loop) and at
// `demote_leaf_kv_to_disk_core`'s full-GDN-to-disk demote (`old_gdn_host_ids`
// there).
//
// `gdn_host_ids` has no real producer until Wave 5 (nothing currently spills
// GDN snapshots to the host tier), so this test hand-constructs a
// `PrefixEntry` with the field populated directly — bypassing the
// not-yet-existing T1-GDN-spill path — purely to exercise the otherwise-inert
// defensive release.
// ---------------------------------------------------------------------
#[test]
fn strip_gdn_from_node_releases_old_gdn_host_ids() {
    let mut tree = RadixTree::new();
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    // Decline disk spill so the strip's disk side stays a no-op — isolates
    // the host-release assertion below to the `gdn_host_ids` path.
    tree.set_gdn_spill_hook(Some(Box::new(|_slots, _path, _positions| Vec::new())));
    tree.set_disk_release_hook(Some(Box::new(|_ids: &[DiskId]| {})));
    tree.set_gdn_release_hook(Some(Box::new(|_slots| {})));
    let hooks = install_host_hooks(&tree);

    // [20, 20] carries the GDN slot (+ hand-set `gdn_host_ids`) and becomes
    // INTERNAL once [20, 20, 20, 20] exists — mirrors
    // `radix_strip_gdn_manifest_test.rs`'s harness for driving
    // `strip_gdn_from_node` via `evict_one_lru(ResourceKind::GdnSlots)`.
    let internal_path = [20u32, 20];
    let mut e = make_entry(2, 10, vec![vec![700]], vec![(0usize, GdnSlotId(31))]);
    e.gdn_host_ids = vec![(0usize, HostBlobId(999))];
    e.meta.gdn_bytes = 1;
    tree.insert(&internal_path[..], e);
    tree.insert(&[20u32, 20, 20, 20][..], make_entry(4, 10, vec![vec![701]], Vec::new()));

    assert!(
        tree.evict_one_lru(ResourceKind::GdnSlots),
        "precondition: the internal node must actually be GDN-stripped"
    );

    assert_eq!(
        *hooks.release_count.lock().unwrap(),
        1,
        "strip_gdn_from_node must release the OLD entry's gdn_host_ids (G-3)"
    );
    assert_eq!(hooks.released_ids.lock().unwrap().as_slice(), &[999u64]);
}

// ---------------------------------------------------------------------
// Gap register (adr-host-kv-tier.md, "Gap-register entries carried forward
// from round 5", entry 1): `strip_gdn_from_node` adjusts `self.gdn_bytes`
// for the GDN dimension it strips but does NOT touch `self.total_bytes`
// for that same change — a pre-existing asymmetry that predates the host
// tier work entirely. Round 5's audit proved this produces a
// **non-negative overcount** of `total_bytes` (never an undercount, so
// `fetch_sub`/`saturating_sub` underflow is not reachable via this path)
// — i.e. `used_bytes()` can end up reporting MORE bytes than the true
// `Σ byte_size()` sum across the tree, never less.
//
// This test locks in that proven-safe direction, with an EXACT (not just
// `>=`) assertion of the overcount amount, since the exact value is
// computable here: `used_bytes()` after the strip must equal the true
// post-strip byte sum PLUS the stripped `gdn_bytes` charge that
// `total_bytes` failed to release. This is intentionally asserting a
// known, documented imprecision's SAFE direction — not chasing a bug.
// ---------------------------------------------------------------------
#[test]
fn strip_gdn_from_node_overcounts_total_bytes_by_stripped_gdn_bytes() {
    let mut tree = RadixTree::new();
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    // Decline both disk and host GDN spill so the stripped `gdn_bytes`
    // charge vanishes from the surviving entry entirely (no
    // `gdn_disk_ids`/`gdn_host_ids` replacement value muddying the sum) —
    // isolates the assertion to the `total_bytes` asymmetry itself.
    tree.set_gdn_spill_hook(Some(Box::new(|_slots, _path, _positions| Vec::new())));
    tree.set_disk_release_hook(Some(Box::new(|_ids: &[DiskId]| {})));
    tree.set_gdn_release_hook(Some(Box::new(|_slots| {})));
    let _hooks = install_host_hooks(&tree); // no gdn_host_spill_hook set -> host declines too

    // [30, 30] carries both a non-zero kv_bytes AND a non-zero gdn_bytes
    // charge, and becomes INTERNAL once [30, 30, 30, 30] exists — same
    // harness shape as `strip_gdn_from_node_releases_old_gdn_host_ids`
    // above, driving the strip via `evict_one_lru(ResourceKind::GdnSlots)`.
    let internal_path = [30u32, 30];
    let kv_bytes = 500usize;
    let gdn_bytes = 137usize;
    let child_kv_bytes = 20usize; // non-zero: `remove_leaf`'s freed_bytes>0 signal requires it
    let mut e = make_entry(2, kv_bytes, vec![vec![800]], vec![(0usize, GdnSlotId(41))]);
    e.meta.gdn_bytes = gdn_bytes;
    tree.insert(&internal_path[..], e);
    tree.insert(
        &[30u32, 30, 30, 30][..],
        make_entry(4, child_kv_bytes, vec![vec![801]], Vec::new()),
    );

    let before = tree.used_bytes();
    assert_eq!(
        before,
        kv_bytes + gdn_bytes + child_kv_bytes,
        "sanity: both charges counted before the strip"
    );

    assert!(
        tree.evict_one_lru(ResourceKind::GdnSlots),
        "precondition: the internal node must actually be GDN-stripped"
    );

    // The surviving entries' TRUE byte_size() sum is now kv_bytes-only for
    // the (ex-)internal node (gdn_bytes was stripped to 0 and nothing
    // replaced it, since both spill hooks declined) plus the child leaf's
    // own kv_bytes -> the true tree-wide sum is `kv_bytes + child_kv_bytes`.
    // But `total_bytes` was never decremented for the stripped `gdn_bytes`
    // charge, so `used_bytes()` must still report the OLD, larger total —
    // an exact, non-negative overcount of exactly `gdn_bytes`.
    assert_eq!(
        tree.used_bytes(),
        kv_bytes + gdn_bytes + child_kv_bytes,
        "Gap-register #1: strip_gdn_from_node must leave total_bytes UNCHANGED (the known \
         reconciliation asymmetry) — used_bytes() overcounts the true kv_bytes-only sum by \
         exactly the stripped gdn_bytes, never undercounts it"
    );
    assert!(
        tree.used_bytes() >= kv_bytes + child_kv_bytes,
        "safe-direction invariant: used_bytes() must never fall BELOW the true byte sum \
         (that would risk a fetch_sub underflow elsewhere) — only overcounting is proven safe"
    );

    // Optional (per the gap's own "proven safe, no underflow reachable"
    // claim): fully reclaim what remains and confirm no panic / wraparound.
    // Remove the child leaf first, then the now-leaf (ex-internal) node.
    assert!(
        tree.evict_one_lru(ResourceKind::AnyEvictable),
        "child leaf must be reclaimable"
    );
    assert!(
        tree.evict_one_lru(ResourceKind::AnyEvictable),
        "the ex-internal node (now a KV-only leaf) must be reclaimable"
    );
    let after_full_reclaim = tree.used_bytes();
    assert!(
        after_full_reclaim < before,
        "no wraparound to a huge usize: reclaiming released exactly the true kv_bytes charge"
    );
    assert_eq!(
        after_full_reclaim, gdn_bytes,
        "the known-safe residual left behind is exactly the stripped gdn_bytes that \
         total_bytes never released — a permanent but bounded, non-underflowing overcount \
         (Gap-register #1's proven-safe direction), not a leak that grows unbounded"
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
