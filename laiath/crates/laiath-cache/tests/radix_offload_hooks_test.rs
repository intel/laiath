// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! NVMe-offload cache-layer contract tests (merged offload task, prd slice A).
//! Anchors: pool-redesign §5.3 (spill on GDN evict), §7.5 (disk_release covers
//! all reclaim paths — orphan-free), §C7 (cache holds opaque DiskId, all I/O in
//! the L4 closure — here mocked). These run with NO GPU: the spill/disk hooks
//! are pure Rust closures that simulate the L4 NVMe store with in-memory maps.
//!
//! What we assert (the leaf-layer half of the contract):
//!  1. GDN eviction of an INTERNAL node OFFERS its snapshots to the spill hook,
//!     records the returned DiskIds into the surviving KV-only entry, and frees
//!     the slot (strip).
//!  2. When the spill hook DECLINES (returns empty), the snapshot is dropped and
//!     the surviving entry carries NO disk ids.
//!  3. Every reclaim path that drops a disk-id-bearing entry fires disk_release
//!     exactly once per object (orphan-free): leaf remove, overwrite, re-strip.
//!  4. A spilled router that is later removed releases its on-disk objects.

use std::sync::{Arc, Mutex};

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{DiskId, PrefixEntry, PrefixMeta, RadixTree, ResourceKind, SpillPolicy, TokenId};
use laiath_cache::GdnSlotId;

fn make_entry_kv_only(token_len: usize, blocks: Vec<BlockId>) -> PrefixEntry {
    make_entry_mixed(token_len, blocks, Vec::new())
}

fn make_entry_mixed(
    token_len: usize,
    blocks: Vec<BlockId>,
    gdn: Vec<(usize, GdnSlotId)>,
) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta {
            kv_bytes: 10,
            gdn_bytes: if token_len > 0 { 1 } else { 0 },
            ..Default::default()
        },
        block_refs: vec![blocks],
        gdn_slot_ids: gdn,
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

/// Mock L4 NVMe store: a spill hook that assigns monotonic DiskIds and records
/// which objects are "on disk", plus a disk_release hook that unlinks them. The
/// shared `live` set lets a test assert orphan-free (every spilled id released).
#[derive(Default)]
struct MockDisk {
    next_id: u64,
    live: std::collections::HashSet<u64>,
    spill_calls: usize,
    release_calls: usize,
}

fn install_mock_disk(tree: &RadixTree) -> Arc<Mutex<MockDisk>> {
    let disk = Arc::new(Mutex::new(MockDisk::default()));
    // GDN release hook (slots) — required so eviction actually "frees" slots.
    tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));
    let d_spill = disk.clone();
    tree.set_gdn_spill_hook(Some(Box::new(move |slots, _path, positions| {
        let mut d = d_spill.lock().unwrap();
        d.spill_calls += 1;
        let mut out = Vec::new();
        // One DiskId per (slot, pos) pair the hook accepts. Mirror the L4
        // contract: accept all, assign fresh ids, mark them live.
        for (i, _slot) in slots.iter().enumerate() {
            let pos = positions.get(i).copied().unwrap_or(0);
            let id = d.next_id;
            d.next_id += 1;
            d.live.insert(id);
            out.push((pos, DiskId(id)));
        }
        out
    })));
    let d_rel = disk.clone();
    tree.set_disk_release_hook(Some(Box::new(move |ids| {
        let mut d = d_rel.lock().unwrap();
        d.release_calls += 1;
        for id in ids {
            d.live.remove(&id.0);
        }
    })));
    disk
}

/// A spill hook that DECLINES (returns empty) — models L4 backpressure / spill
/// disabled. GDN release still frees the slot; the snapshot is dropped.
fn install_declining_disk(tree: &RadixTree) -> Arc<Mutex<MockDisk>> {
    let disk = Arc::new(Mutex::new(MockDisk::default()));
    tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));
    let d_spill = disk.clone();
    tree.set_gdn_spill_hook(Some(Box::new(move |_slots, _path, _positions| {
        d_spill.lock().unwrap().spill_calls += 1;
        Vec::new() // decline
    })));
    let d_rel = disk.clone();
    tree.set_disk_release_hook(Some(Box::new(move |ids| {
        let mut d = d_rel.lock().unwrap();
        d.release_calls += 1;
        for id in ids {
            d.live.remove(&id.0);
        }
    })));
    disk
}

// ===== 1. internal-node GDN evict spills + records disk ids on survivor =====

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn internal_strip_spills_and_records_disk_ids_on_survivor() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let disk = install_mock_disk(&tree);

    // Build a shared-prefix internal node carrying GDN slots: insert a deep
    // leaf then a divergent sibling so the shared prefix becomes an internal
    // GDN-bearing router (issue #494 shape).
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_mixed(4, vec![10], vec![(2, GdnSlotId(100))]));
    // Make [1,2] an internal node WITH a GDN entry by inserting the prefix
    // itself (so the node at [1,2] has an entry), then a divergent child.
    tree.insert(&[1u32, 2][..], make_entry_mixed(2, vec![11], vec![(2, GdnSlotId(200))]));
    tree.insert(&[1u32, 2, 9, 9][..], make_entry_mixed(4, vec![12], vec![(2, GdnSlotId(300))]));

    let chain_before = tree.mamba_lru_len();
    assert!(chain_before >= 1);

    // Drain GDN by pressure WITHOUT probing mid-loop — a `match_prefix` probe
    // bumps `hit_count` and after `protect_threshold` (2) hits the SLRU policy
    // would protect the node and never strip it (the probe would corrupt the
    // eviction it observes). Evict #1 removes the [1,2,3,4] leaf (slot 100);
    // evict #2 strips the [1,2] internal router (slot 200) → SPILL.
    let mut guard = 0;
    while tree.evict_one_lru(ResourceKind::GdnSlots) {
        tree.verify_inv_sync().unwrap();
        guard += 1;
        assert!(guard < 50, "GDN eviction did not terminate");
    }

    // Now inspect (single match, post-drain — no eviction left to corrupt).
    let r = tree.match_prefix_and_lock(&[1, 2]);
    let internal_stripped = r
        .entry
        .as_ref()
        .is_some_and(|e| e.gdn_slot_ids.is_empty() && !e.gdn_disk_ids.is_empty());
    tree.unlock(&r);

    let d = disk.lock().unwrap();
    assert!(d.spill_calls > 0, "spill hook must be offered on internal strip");
    assert!(
        internal_stripped,
        "internal node should survive as KV-only router carrying gdn_disk_ids"
    );
    // Spilled objects that are STILL referenced by a survivor must remain live.
    assert!(!d.live.is_empty(), "at least one spilled snapshot stays live on disk");
}

// ===== 2. declining spill hook → snapshot dropped, no disk ids on survivor ===

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn declining_spill_drops_snapshot_no_disk_ids() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let disk = install_declining_disk(&tree);

    tree.insert(&[1u32, 2, 3, 4][..], make_entry_mixed(4, vec![10], vec![(2, GdnSlotId(100))]));
    tree.insert(&[1u32, 2][..], make_entry_mixed(2, vec![11], vec![(2, GdnSlotId(200))]));
    tree.insert(&[1u32, 2, 9, 9][..], make_entry_mixed(4, vec![12], vec![(2, GdnSlotId(300))]));

    for _ in 0..8 {
        if !tree.evict_one_lru(ResourceKind::GdnSlots) {
            break;
        }
        tree.verify_inv_sync().unwrap();
    }

    // The [1,2] router (if stripped) must carry NO disk ids (spill declined).
    let r = tree.match_prefix_and_lock(&[1, 2]);
    if let Some(e) = r.entry.as_ref() {
        if e.gdn_slot_ids.is_empty() {
            assert!(
                e.gdn_disk_ids.is_empty(),
                "declined spill must leave gdn_disk_ids empty"
            );
        }
    }
    tree.unlock(&r);

    let d = disk.lock().unwrap();
    assert!(d.spill_calls > 0, "hook still OFFERED even when it declines");
    assert!(d.live.is_empty(), "nothing accepted → nothing live on disk");
}

// ===== 3. orphan-free: removing a spilled router releases its disk objects ===

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn removing_spilled_router_releases_disk_objects_orphan_free() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let disk = install_mock_disk(&tree);

    // Two leaves under shared prefix [1,2] which itself bears a GDN entry.
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_mixed(4, vec![10], vec![(2, GdnSlotId(100))]));
    tree.insert(&[1u32, 2][..], make_entry_mixed(2, vec![11], vec![(2, GdnSlotId(200))]));
    tree.insert(&[1u32, 2, 9, 9][..], make_entry_mixed(4, vec![12], vec![(2, GdnSlotId(300))]));

    // Drain ALL GDN via pressure — internal nodes spill, leaves drop.
    let mut guard = 0;
    while tree.evict_one_lru(ResourceKind::GdnSlots) {
        tree.verify_inv_sync().unwrap();
        guard += 1;
        assert!(guard < 50, "GDN eviction did not terminate");
    }

    // Now drain ALL FA blocks (removes the surviving KV-only routers/leaves,
    // which carry the spilled gdn_disk_ids) — every spilled object must be
    // released. After full drain the disk must hold ZERO live objects.
    guard = 0;
    while tree.evict_one_lru(ResourceKind::AnyEvictable) {
        tree.verify_inv_sync().unwrap();
        guard += 1;
        assert!(guard < 100, "FA eviction did not terminate");
    }

    let d = disk.lock().unwrap();
    assert_eq!(
        d.live.len(),
        0,
        "orphan leak: {} spilled objects never released (spill_calls={}, release_calls={})",
        d.live.len(),
        d.spill_calls,
        d.release_calls
    );
}

// ===== 4. overwrite of a spilled entry releases the OLD disk objects =========

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn overwrite_releases_old_disk_objects() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let disk = install_mock_disk(&tree);

    // Insert a leaf, force it to spill by GDN pressure with a sibling, then
    // overwrite the surviving router with a fresh entry — old disk ids release.
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_mixed(4, vec![10], vec![(2, GdnSlotId(100))]));
    tree.insert(&[1u32, 2][..], make_entry_mixed(2, vec![11], vec![(2, GdnSlotId(200))]));
    tree.insert(&[1u32, 2, 9, 9][..], make_entry_mixed(4, vec![12], vec![(2, GdnSlotId(300))]));

    let mut guard = 0;
    while tree.evict_one_lru(ResourceKind::GdnSlots) {
        guard += 1;
        assert!(guard < 50);
    }
    let live_after_spill = disk.lock().unwrap().live.len();
    assert!(live_after_spill > 0, "precondition: something spilled and is live");

    // Overwrite the [1,2] prefix with a fresh KV-only entry (no disk ids). The
    // old entry's gdn_disk_ids must be released by the overwrite path.
    tree.insert(&[1u32, 2][..], make_entry_mixed(2, vec![11], Vec::new()));
    tree.verify_inv_sync().unwrap();

    let d = disk.lock().unwrap();
    assert!(
        d.live.len() < live_after_spill,
        "overwrite must release the old entry's on-disk objects \
         (live {} -> {}, release_calls={})",
        live_after_spill,
        d.live.len(),
        d.release_calls
    );
    let _ = TokenId::default();
}

// ===== 5. no spill hook installed → eviction still works (drop, no panic) ====

// ===== 6. KV demote: spill leaf blocks, keep node as OnDisk router =========

/// Mock KV disk: spill hook assigns a DiskId per demoted leaf; tracks live
/// objects; block-release records freed blocks; disk-release unlinks.
#[derive(Default)]
struct MockKvDisk {
    next_id: u64,
    live: std::collections::HashSet<u64>,
    freed_blocks: Vec<BlockId>,
    spill_calls: usize,
    /// The exact block-id ORDER the demote passed to the spill hook (the order
    /// the on-disk object is laid out in). Must equal the entry's logical
    /// block_refs order, or restore scrambles KV (audit P0 #2).
    last_spill_blocks: Vec<BlockId>,
}

fn install_mock_kv_disk(tree: &RadixTree) -> Arc<Mutex<MockKvDisk>> {
    let disk = Arc::new(Mutex::new(MockKvDisk::default()));
    // Block release records freed block ids (models pool.free).
    let d_blk = disk.clone();
    tree.set_block_release_hook(Some(Box::new(move |ids, _mtp| {
        let mut d = d_blk.lock().unwrap();
        for id in ids {
            d.freed_blocks.push(*id);
        }
    })));
    let d_spill = disk.clone();
    tree.set_kv_spill_hook(Some(Box::new(move |blocks, _path, _mtp, _swa_only| {
        let mut d = d_spill.lock().unwrap();
        d.spill_calls += 1;
        d.last_spill_blocks = blocks.to_vec();
        let id = d.next_id;
        d.next_id += 1;
        d.live.insert(id);
        Some(DiskId(id))
    })));
    let d_rel = disk.clone();
    tree.set_disk_release_hook(Some(Box::new(move |ids| {
        let mut d = d_rel.lock().unwrap();
        for id in ids {
            d.live.remove(&id.0);
        }
    })));
    disk
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kv_demote_spills_and_keeps_node_ondisk() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let disk = install_mock_kv_disk(&tree);

    // KV-only leaf (no GDN). FA pressure should DEMOTE it (spill + keep) rather
    // than delete it.
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_kv_only(4, vec![10, 11]));
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks), "demote frees blocks → true");

    let d = disk.lock().unwrap();
    assert_eq!(d.spill_calls, 1, "KV spill hook offered once");
    assert_eq!(d.live.len(), 1, "one KV object live on disk");
    assert!(!d.freed_blocks.is_empty(), "demote returned the blocks to the pool");
    drop(d);

    // The node SURVIVES as an OnDisk router: a match still finds the entry, now
    // with empty block_refs + kv_disk_id set + tier=OnDisk.
    let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
    let e = r.entry.as_ref().expect("OnDisk node still matchable");
    assert!(e.block_refs.iter().all(|l| l.is_empty()), "block_refs cleared on demote");
    assert!(e.kv_disk_id.is_some(), "kv_disk_id recorded");
    tree.unlock(&r);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kv_demoted_node_not_repicked_for_fa_pressure() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let _disk = install_mock_kv_disk(&tree);
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_kv_only(4, vec![10]));
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks), "first demote");
    // Now the only leaf is OnDisk (no resident blocks) → FA pressure finds
    // nothing to free → false (fail-fast, no infinite loop).
    assert!(
        !tree.evict_one_lru(ResourceKind::FaBlocks),
        "demoted OnDisk node must not be re-picked for FA pressure"
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn deleting_ondisk_node_releases_kv_disk_object() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let disk = install_mock_kv_disk(&tree);
    // Two sibling leaves so one can be demoted and the parent has a child to
    // keep it from being a leaf-tombstone reclaim.
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_kv_only(4, vec![10]));
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks), "demote leaf");
    assert_eq!(disk.lock().unwrap().live.len(), 1);
    // Overwrite the demoted prefix with a fresh resident entry → the old
    // OnDisk entry's kv_disk_id must be released (orphan-free).
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_kv_only(4, vec![20]));
    assert_eq!(
        disk.lock().unwrap().live.len(),
        0,
        "overwriting an OnDisk node must release its kv_disk_id"
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn spill_policy_gates_by_hit_count() {
    // Proves SpillPolicy is LOAD-BEARING (not dead config): the three variants
    // make genuinely different spill decisions at eviction time, gated on the
    // node's hit_count (§5.3 step 4 / §C8). Build a KV-only leaf with a known
    // hit_count and check whether demote spills under each policy.
    let mk = |policy: SpillPolicy, hits: u64| -> bool {
        let mut tree = RadixTree::new();
        tree.set_spill_policy_for_test(policy);
        let disk = install_mock_kv_disk(&tree);
        tree.insert(&[1u32, 2, 3, 4][..], make_entry_kv_only(4, vec![10]));
        // Bump hit_count via match-touches (each match increments it).
        for _ in 0..hits {
            let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
            tree.unlock(&r);
        }
        let _ = tree.evict_one_lru_inline(ResourceKind::FaBlocks);
        disk.lock().unwrap().spill_calls > 0
    };

    // WriteBack: spill iff hit_count > 0.
    assert!(!mk(SpillPolicy::WriteBack, 0), "WriteBack must NOT spill a never-reused leaf");
    assert!(mk(SpillPolicy::WriteBack, 1), "WriteBack must spill a reused leaf");
    // WriteThroughSelective{2}: spill iff hit_count >= 2.
    assert!(!mk(SpillPolicy::WriteThroughSelective { threshold: 2 }, 1), "selective<thr must NOT spill");
    assert!(mk(SpillPolicy::WriteThroughSelective { threshold: 2 }, 2), "selective>=thr must spill");
    // WriteThrough: always spill, even hit_count 0.
    assert!(mk(SpillPolicy::WriteThrough, 0), "WriteThrough must spill regardless of hits");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kv_demote_gathers_in_logical_block_order_not_hashset() {
    // AUDIT P0 #2 regression: the demote must pass blocks to the spill hook in
    // LOGICAL block_refs order (the order restore relabels them in), NOT
    // arbitrary HashSet order. A scrambled order silently corrupts KV on
    // restore (wrong block at each logical position; byte-count check can't
    // catch a same-size reorder). Use enough blocks that a HashSet would very
    // likely reorder, and multiple FA layers sharing the same id sequence
    // (ADR-12 index-alias) to exercise cross-layer dedup order-preservation.
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let disk = install_mock_kv_disk(&tree);

    // Logical block order 50,40,30,20,10 across 3 FA layers (all share the same
    // sequence per index-alias). HashSet iteration would almost certainly NOT
    // preserve this descending order.
    let logical: Vec<BlockId> = vec![50, 40, 30, 20, 10];
    let entry = PrefixEntry {
        token_len: 5 * 64,
        meta: PrefixMeta { kv_bytes: 10, ..Default::default() },
        block_refs: vec![logical.clone(), logical.clone(), logical.clone()],
        gdn_slot_ids: Vec::new(),
        page_size: 64,
        mtp_filled: false,
        gdn_disk_ids: Vec::new(),
        gdn_host_ids: Vec::new(),
        kv_disk_id: None,
        kv_host_id: None,
        swa_window_ids: Vec::new(),
        mtp_block_refs: Vec::new(),
    };
    tree.insert(&[1u32, 2, 3, 4, 5][..], entry);
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks), "demote");

    let d = disk.lock().unwrap();
    assert_eq!(
        d.last_spill_blocks, logical,
        "demote MUST gather in logical block_refs order (audit P0 #2); got {:?} want {:?}",
        d.last_spill_blocks, logical
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kv_demote_fires_on_inline_eviction_path() {
    // REGRESSION (audit): production KV-pressure eviction goes through
    // evict_one_lru_inline (coord holds the lock), NOT evict_one_lru. This test
    // exercises THE production path — demote must fire there, return the freed
    // blocks in the EvictedEntry (for the caller to free), and leave the node as
    // a tier=OnDisk router. Earlier tests only hit evict_one_lru(FaBlocks),
    // which production never calls — masking that demote wasn't wired inline.
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let disk = install_mock_kv_disk(&tree);
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_kv_only(4, vec![10, 11]));

    let evicted = tree.evict_one_lru_inline(ResourceKind::FaBlocks);
    let ev = evicted.expect("inline eviction must return an EvictedEntry");
    // Inline contract: blocks returned to the CALLER (not freed via hook).
    assert!(!ev.block_ids.is_empty(), "inline demote must hand blocks back to caller");
    let d = disk.lock().unwrap();
    assert_eq!(d.spill_calls, 1, "KV spill hook fired on the inline path");
    assert_eq!(d.live.len(), 1, "KV object live on disk");
    // block_release hook must NOT have fired (would deadlock under coord lock).
    assert!(d.freed_blocks.is_empty(), "inline path must NOT fire block_release");
    drop(d);

    // Node survives as OnDisk router.
    let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
    let e = r.entry.as_ref().expect("OnDisk node still matchable");
    assert!(e.kv_disk_id.is_some());
    assert!(e.block_refs.iter().all(|l| l.is_empty()));
    tree.unlock(&r);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn restore_kv_entry_rebuilds_mtp_block_refs_from_fresh_fa0() {
    // AUDIT §7.3 (was UNCOVERED — mtp_filled never true through restore): when
    // restoring an mtp_filled entry, mtp_block_refs MUST be rebuilt from the
    // FRESH FA[0] blocks (index-alias), NOT left as the stale pre-demote ids.
    // Wrong refs → MTP draft accept-rate collapse.
    let tree = RadixTree::new();
    let _disk = install_mock_kv_disk(&tree);
    // Insert an mtp_filled OnDisk entry with STALE mtp_block_refs (old ids).
    let entry = PrefixEntry {
        token_len: 2 * 64,
        meta: PrefixMeta { tier: laiath_cache::radix::Tier::OnDisk, ..Default::default() },
        block_refs: Vec::new(), // OnDisk → no resident blocks
        gdn_slot_ids: Vec::new(),
        page_size: 64,
        mtp_filled: true,
        gdn_disk_ids: Vec::new(),
        gdn_host_ids: Vec::new(),
        kv_disk_id: Some(DiskId(7)),
        kv_host_id: None,
        swa_window_ids: Vec::new(),
        mtp_block_refs: vec![888, 999], // STALE freed ids
    };
    tree.insert(&[1u32, 2][..], entry);

    // Restore with FRESH FA blocks {21,22} across 2 layers.
    let fresh: Vec<BlockId> = vec![21, 22];
    let restored = vec![fresh.clone(), fresh.clone()];
    let old = tree.restore_kv_entry(&[1, 2], restored, 100);
    assert_eq!(old, Some(DiskId(7)), "returns the superseded disk id");

    let r = tree.match_prefix_and_lock(&[1, 2]);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, laiath_cache::radix::Tier::Resident);
    // §7.3: mtp_block_refs rebuilt from fresh FA[0], NOT the stale [888,999].
    assert_eq!(e.mtp_block_refs, fresh, "mtp_block_refs must rebuild from fresh FA[0]");
    assert!(e.mtp_filled, "mtp_filled preserved");
    tree.unlock(&r);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn restore_kv_entry_non_mtp_leaves_mtp_refs_empty() {
    // Symmetric: a non-mtp_filled entry's mtp_block_refs stays empty on restore.
    let tree = RadixTree::new();
    let _disk = install_mock_kv_disk(&tree);
    let mut e = make_entry_kv_only(2 * 64, vec![]);
    e.meta.tier = laiath_cache::radix::Tier::OnDisk;
    e.kv_disk_id = Some(DiskId(3));
    e.mtp_filled = false;
    e.block_refs = Vec::new();
    tree.insert(&[9u32, 9][..], e);
    let _ = tree.restore_kv_entry(&[9, 9], vec![vec![5]], 10);
    let r = tree.match_prefix_and_lock(&[9, 9]);
    assert!(r.entry.as_ref().unwrap().mtp_block_refs.is_empty(), "non-mtp → empty mtp refs");
    tree.unlock(&r);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kv_demote_then_restore_entry_roundtrip() {
    // demote → entry OnDisk → restore_kv_entry swaps back to Resident with the
    // rebuilt block_refs and returns the old disk id for release (orphan-free).
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let disk = install_mock_kv_disk(&tree);
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_kv_only(4, vec![10]));
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks), "demote");
    assert_eq!(disk.lock().unwrap().live.len(), 1);

    // Simulate the L4 restore: fresh blocks scattered, swap entry to Resident.
    let restored_refs = vec![vec![99 as BlockId]];
    let old = tree.restore_kv_entry(&[1u32, 2, 3, 4], restored_refs, 10);
    assert!(old.is_some(), "restore returns the superseded disk id");
    // Release the old object (engine does this after restore is durable).
    tree.release_disk_objects(&[old.unwrap()]);
    assert_eq!(
        disk.lock().unwrap().live.len(),
        0,
        "restored object's old disk id released (orphan-free)"
    );

    // Entry is Resident again with the rebuilt block_refs + no kv_disk_id.
    let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.block_refs, vec![vec![99 as BlockId]]);
    assert!(e.kv_disk_id.is_none(), "kv_disk_id cleared on restore");
    tree.unlock(&r);

    // A second restore on a now-Resident node is a no-op (returns None).
    assert!(tree.restore_kv_entry(&[1, 2, 3, 4], vec![vec![1]], 10).is_none());
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gdn_restore_recorded_slot_is_tree_owned_and_releases_on_evict() {
    // Audit Gap 1: a restored GDN slot must be recorded into the entry so the
    // TREE owns its refcount — else it leaks (forked-from but owned by nobody).
    // After record, the node is a chain member; eviction releases the slot via
    // the gdn_release hook (proving tree ownership).
    //
    // Wave-5-audit-round-4 Fix 6 note: this test's very next line evicts the
    // just-restored slot IMMEDIATELY (no ticks elapse). That only succeeds
    // because `SlruConfig::min_residency_ticks` defaults to 0 (no env var
    // set here) — the anti-thrash protection `record_restored_gdn_slot`'s
    // `gdn_restored_at` stamp feeds into `DefaultSlruPolicy` is OFF by
    // default. If a future change raises the default (or this test starts
    // setting `LAIATH_EVICT_MIN_RESIDENCY_TICKS` for another reason), the
    // `evict_one_lru` call below would start legitimately declining this
    // freshly-restored candidate — don't "fix" that by ripping out the
    // residency protection; adjust this test's expectations instead.
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let released = Arc::new(Mutex::new(Vec::<GdnSlotId>::new()));
    let r2 = released.clone();
    tree.set_gdn_release_hook(Some(Box::new(move |ids| {
        r2.lock().unwrap().extend_from_slice(ids);
    })));
    // KV-only entry that was GDN-stripped (resident KV router, no GDN slots).
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_kv_only(4, vec![10]));
    assert_eq!(tree.mamba_lru_len(), 0, "KV-only node not in chain");

    // Simulate the restore: record a fresh slot at snap_pos=2.
    let ok = tree.record_restored_gdn_slot(&[1, 2, 3, 4], 2, GdnSlotId(77));
    assert!(ok, "record must succeed on a node missing this snap_pos");
    assert_eq!(tree.mamba_lru_len(), 1, "node now holds a GDN slot → chain member");
    tree.verify_inv_sync().unwrap();

    // A second record at the SAME pos must fail (caller would free its slot).
    assert!(!tree.record_restored_gdn_slot(&[1, 2, 3, 4], 2, GdnSlotId(88)));

    // GDN-pressure eviction releases the tree-owned restored slot (no leak).
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
    assert!(
        released.lock().unwrap().contains(&GdnSlotId(77)),
        "restored slot must be released on eviction (tree owned it)"
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn node_split_does_not_orphan_disk_objects() {
    // Phase-1 acceptance (c) / §7.5 (audit-mandated, not long-run): splitting a
    // node whose entry carries gdn_disk_ids must NOT orphan them — the entry
    // (incl. disk ids) rides the suffix child (same Arc), the mid is a tombstone
    // (entry=None). After a split, the spilled object is still live + reachable
    // and NO spurious disk_release fired.
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let disk = install_mock_disk(&tree);

    // Build [1,2,3,4] as a GDN leaf, then strip-spill it so it becomes a
    // KV-only router carrying gdn_disk_ids. Force the strip via a sibling +
    // GDN pressure.
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_mixed(4, vec![10], vec![(2, GdnSlotId(100))]));
    tree.insert(&[1u32, 2][..], make_entry_mixed(2, vec![11], vec![(2, GdnSlotId(200))]));
    tree.insert(&[1u32, 2, 9, 9][..], make_entry_mixed(4, vec![12], vec![(2, GdnSlotId(300))]));
    let mut guard = 0;
    while tree.evict_one_lru(ResourceKind::GdnSlots) {
        guard += 1;
        assert!(guard < 50);
    }
    let live_before = disk.lock().unwrap().live.len();
    let releases_before = disk.lock().unwrap().release_calls;
    assert!(live_before > 0, "precondition: something spilled and is live");

    // Force a split at a node that carries disk ids: insert a divergent sibling
    // under a spilled prefix. Find a spilled router first.
    // [1,2] is the internal router most likely to carry disk ids after strip.
    let had_disk = {
        let r = tree.match_prefix_and_lock(&[1, 2]);
        let h = r.entry.as_ref().is_some_and(|e| !e.gdn_disk_ids.is_empty());
        tree.unlock(&r);
        h
    };
    // Insert a divergent child to force a split somewhere on the [1,2,*] path.
    tree.insert(&[1u32, 2, 3, 7, 7][..], make_entry_kv_only(5, vec![55]));
    tree.verify_inv_sync().unwrap();

    let d = disk.lock().unwrap();
    // Split must not have released any disk object (no orphan, no spurious free).
    assert_eq!(
        d.release_calls, releases_before,
        "node split must not fire disk_release (no orphan)"
    );
    assert_eq!(d.live.len(), live_before, "spilled objects still live after split");
    let _ = had_disk;
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gdn_dual_state_restrip_reuses_disk_id_no_collision() {
    // AUDIT #3: a restored GDN snap is dual-state (resident slot + on-disk id at
    // the same pos). On re-strip, the demote must REUSE the existing disk_id for
    // that pos — NOT spill a fresh object to the same content-addressed path
    // (which would collide: new write + stale unlink on one filename → deleted
    // file + byte-accounting drift). Assert: re-strip does NOT spill again for
    // an already-on-disk pos, and does NOT release the still-referenced object.
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let disk = install_mock_disk(&tree);

    // Construct a DUAL-STATE internal router directly: [1,2] carries a GDN slot
    // at pos 2 AND already has a disk_id at pos 2 (as if restored from disk),
    // and has a child so it's an INTERNAL node (→ strip path, not remove_leaf).
    let mut e = make_entry_mixed(2, vec![11], vec![(2, GdnSlotId(200))]);
    e.gdn_disk_ids = vec![(2, DiskId(42))]; // already on disk at pos 2
    tree.insert(&[1u32, 2][..], e);
    tree.insert(&[1u32, 2, 9, 9][..], make_entry_kv_only(4, vec![12])); // child → [1,2] internal
    // Mark the disk object live in the mock (as if a prior spill wrote it).
    disk.lock().unwrap().live.insert(42);

    let spills_before = disk.lock().unwrap().spill_calls;
    let releases_before = disk.lock().unwrap().release_calls;

    // Strip [1,2]'s GDN. pos 2 is ALREADY on disk → must REUSE DiskId(42),
    // NOT spill a fresh colliding object, NOT release the live object.
    let mut guard = 0;
    while tree.evict_one_lru(ResourceKind::GdnSlots) {
        guard += 1;
        assert!(guard < 50);
    }
    let d = disk.lock().unwrap();
    assert_eq!(
        d.spill_calls, spills_before,
        "re-strip of an already-on-disk pos must NOT spill a fresh (colliding) object"
    );
    assert_eq!(
        d.release_calls, releases_before,
        "the still-referenced disk object must NOT be released on re-strip"
    );
    assert!(d.live.contains(&42), "the original disk object stays live");
    drop(d);
    // The stripped router still names the reused disk id at pos 2.
    let r = tree.match_prefix_and_lock(&[1, 2]);
    let e = r.entry.as_ref().expect("router survives");
    assert_eq!(e.gdn_disk_ids, vec![(2, DiskId(42))], "reused disk id carried forward");
    tree.unlock(&r);
}

// ===== W1: unified leaf demote — GDN-bearing leaf spills KV+GDN, survives ====

/// Combined mock L4 store handling BOTH KV-object spill AND GDN-snapshot spill
/// on the same tree, with one shared disk-release hook. W1 demotes a leaf that
/// carries BOTH dimensions, so both spill hooks fire on the same eviction.
#[derive(Default)]
struct MockMixedDisk {
    next_id: u64,
    live: std::collections::HashSet<u64>,
    kv_spill_calls: usize,
    gdn_spill_calls: usize,
    gdn_released: Vec<GdnSlotId>,
    freed_blocks: Vec<BlockId>,
    /// disk ids classified by kind, so a test can assert a KV object + N GDN
    /// objects both went live.
    kv_ids: Vec<u64>,
    gdn_ids: Vec<u64>,
}

fn install_mock_mixed_disk(tree: &RadixTree) -> Arc<Mutex<MockMixedDisk>> {
    let disk = Arc::new(Mutex::new(MockMixedDisk::default()));
    let d_blk = disk.clone();
    tree.set_block_release_hook(Some(Box::new(move |ids, _mtp| {
        let mut d = d_blk.lock().unwrap();
        for id in ids {
            d.freed_blocks.push(*id);
        }
    })));
    let d_grel = disk.clone();
    tree.set_gdn_release_hook(Some(Box::new(move |slots| {
        d_grel.lock().unwrap().gdn_released.extend_from_slice(slots);
    })));
    let d_kv = disk.clone();
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        let mut d = d_kv.lock().unwrap();
        d.kv_spill_calls += 1;
        let id = d.next_id;
        d.next_id += 1;
        d.live.insert(id);
        d.kv_ids.push(id);
        Some(DiskId(id))
    })));
    let d_gdn = disk.clone();
    tree.set_gdn_spill_hook(Some(Box::new(move |slots, _path, positions| {
        let mut d = d_gdn.lock().unwrap();
        d.gdn_spill_calls += 1;
        let mut out = Vec::new();
        for (i, _s) in slots.iter().enumerate() {
            let pos = positions.get(i).copied().unwrap_or(0);
            let id = d.next_id;
            d.next_id += 1;
            d.live.insert(id);
            d.gdn_ids.push(id);
            out.push((pos, DiskId(id)));
        }
        out
    })));
    let d_rel = disk.clone();
    tree.set_disk_release_hook(Some(Box::new(move |ids| {
        let mut d = d_rel.lock().unwrap();
        for id in ids {
            d.live.remove(&id.0);
        }
    })));
    disk
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn w1_gdn_bearing_leaf_demotes_on_fa_pressure_inline_path() {
    // W1 core: the production KV-pressure path (evict_one_lru_inline, coord lock
    // held) must DEMOTE a GDN-bearing leaf — spill BOTH its KV blocks and GDN
    // snapshots, keep the node as a tier=OnDisk router. Before W1 the
    // `!gdn_slot_ids.is_empty()` gate declined every hybrid leaf → delete → KV
    // offload structurally dead on hybrid models.
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let disk = install_mock_mixed_disk(&tree);

    // Mixed leaf: KV blocks 10,11 + a GDN snapshot at pos 2 (slot 100).
    tree.insert(
        &[1u32, 2, 3, 4][..],
        make_entry_mixed(4, vec![10, 11], vec![(2, GdnSlotId(100))]),
    );
    assert_eq!(tree.mamba_lru_len(), 1, "GDN-bearing leaf is a chain member");

    let evicted = tree.evict_one_lru_inline(ResourceKind::FaBlocks);
    let ev = evicted.expect("GDN-bearing leaf must DEMOTE (not return None)");

    {
        let d = disk.lock().unwrap();
        assert_eq!(d.kv_spill_calls, 1, "KV object spilled");
        assert_eq!(d.gdn_spill_calls, 1, "GDN snapshot spilled");
        assert_eq!(d.kv_ids.len(), 1, "one KV object live");
        assert_eq!(d.gdn_ids.len(), 1, "one GDN object live");
        // Inline contract: KV blocks returned to caller, NOT freed via hook.
        assert!(d.freed_blocks.is_empty(), "inline path must NOT fire block_release");
        // GDN slot released via hook (lock-safe — only dec_refs).
        assert_eq!(d.gdn_released, vec![GdnSlotId(100)], "GDN slot released");
    }
    assert!(!ev.block_ids.is_empty(), "inline demote hands blocks back to caller");

    // INV-SYNC: the demoted node no longer holds GDN slots → off the chain.
    assert_eq!(tree.mamba_lru_len(), 0, "demoted node detached from mamba_lru");
    tree.verify_inv_sync().unwrap();

    // Node survives as a FULLY-OnDisk router: kv_disk_id + gdn_disk_ids both set,
    // both resident dimensions cleared.
    let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
    let e = r.entry.as_ref().expect("OnDisk node still matchable");
    assert_eq!(e.meta.tier, laiath_cache::radix::Tier::OnDisk);
    assert!(e.kv_disk_id.is_some(), "kv_disk_id recorded");
    assert!(!e.gdn_disk_ids.is_empty(), "gdn_disk_ids recorded");
    assert!(e.block_refs.iter().all(|l| l.is_empty()), "resident KV cleared");
    assert!(e.gdn_slot_ids.is_empty(), "resident GDN cleared");
    tree.unlock(&r);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn w1_gdn_bearing_leaf_demotes_on_gdn_pressure_chain_path() {
    // W1: the GDN-pressure path (evict_one_gdn_from_chain leaf branch) must
    // DEMOTE the leaf (KV+GDN spilled, node survives) instead of remove_leaf
    // (delete). This path does NOT hold the coord lock → non-inline demote
    // (fires block_release directly).
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let disk = install_mock_mixed_disk(&tree);

    // A single GDN-bearing leaf. GDN pressure picks it as the coldest chain
    // member; the leaf branch now demotes rather than deletes.
    tree.insert(
        &[1u32, 2, 3, 4][..],
        make_entry_mixed(4, vec![10, 11], vec![(2, GdnSlotId(100))]),
    );
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots), "GDN-pressure demote frees → true");

    {
        let d = disk.lock().unwrap();
        assert_eq!(d.kv_spill_calls, 1, "KV spilled on GDN-pressure leaf demote");
        assert_eq!(d.gdn_spill_calls, 1, "GDN spilled on GDN-pressure leaf demote");
        // Non-inline contract: block_release FIRES (caller doesn't hold coord).
        assert_eq!(d.freed_blocks.len(), 2, "non-inline demote frees blocks via hook");
        assert_eq!(d.gdn_released, vec![GdnSlotId(100)], "GDN slot released");
    }
    assert_eq!(tree.mamba_lru_len(), 0, "demoted node off the chain");
    tree.verify_inv_sync().unwrap();

    // Node SURVIVES (the whole point of W1 vs the old remove_leaf delete).
    let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
    let e = r.entry.as_ref().expect("demoted leaf must SURVIVE as OnDisk router");
    assert_eq!(e.meta.tier, laiath_cache::radix::Tier::OnDisk);
    assert!(e.kv_disk_id.is_some() && !e.gdn_disk_ids.is_empty());
    tree.unlock(&r);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn w1_demoted_mixed_leaf_is_orphan_free_on_removal() {
    // W1 + §7.5: a leaf demoted with BOTH kv_disk_id and gdn_disk_ids, when
    // later removed/overwritten, must release BOTH classes of disk object — no
    // orphan. (remove_leaf already releases gdn_disk_ids + kv_disk_id; this
    // proves the W1 demote populates them such that the reclaim path frees all.)
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let disk = install_mock_mixed_disk(&tree);

    tree.insert(
        &[1u32, 2, 3, 4][..],
        make_entry_mixed(4, vec![10, 11], vec![(2, GdnSlotId(100))]),
    );
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots), "demote");
    let live_after_demote = disk.lock().unwrap().live.len();
    assert_eq!(live_after_demote, 2, "1 KV + 1 GDN object live after demote");

    // Overwrite the demoted prefix with a fresh resident entry → the OnDisk
    // entry's kv_disk_id AND gdn_disk_ids must all be released.
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_kv_only(4, vec![20]));
    tree.verify_inv_sync().unwrap();
    assert_eq!(
        disk.lock().unwrap().live.len(),
        0,
        "overwriting a demoted mixed leaf must release BOTH kv + gdn disk objects"
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn no_spill_hook_falls_back_to_drop() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    // Only the GDN release hook, NO spill / disk-release hooks.
    tree.set_gdn_release_hook(Some(Box::new(|_| {})));

    tree.insert(&[1u32, 2, 3, 4][..], make_entry_mixed(4, vec![10], vec![(2, GdnSlotId(100))]));
    tree.insert(&[1u32, 2][..], make_entry_mixed(2, vec![11], vec![(2, GdnSlotId(200))]));
    tree.insert(&[1u32, 2, 9, 9][..], make_entry_mixed(4, vec![12], vec![(2, GdnSlotId(300))]));

    let mut guard = 0;
    while tree.evict_one_lru(ResourceKind::GdnSlots) {
        tree.verify_inv_sync().unwrap();
        guard += 1;
        assert!(guard < 50);
    }
    // Survivors carry NO disk ids (nothing spilled — hook absent).
    let r = tree.match_prefix_and_lock(&[1, 2]);
    if let Some(e) = r.entry.as_ref() {
        assert!(e.gdn_disk_ids.is_empty(), "no spill hook ⇒ no disk ids recorded");
    }
    tree.unlock(&r);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
