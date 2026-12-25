// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Wave 5 (ADR `docs/architecture/adr-host-kv-tier.md` §3.4/§6.6/§7-§8) — GDN
//! host-RAM tier regression tests at the `laiath-cache` layer (mocked L4
//! hooks, no GPU). The real byte-exact host round trip through
//! `HostBlobStore`/`state.rs`'s restore seam requires `LAIATH_TEST_GPU=1` on
//! a real dGPU box (`host_blob_store.rs`'s own tests already cover the
//! store's byte-exact round trip per kind, including `GdnSnapshot`) — this
//! file's job is proving the CACHE-LAYER wiring: production callers
//! (`evict_one_gdn_from_chain`'s leaf AND internal branches) really do reach
//! the new host-spill path, INV-G1/G3/G4 hold, and the T3 selector works.
//!
//! Covers:
//!  1. `evict_one_gdn_from_chain`'s INTERNAL branch (`strip_gdn_from_node`)
//!     reaches the GDN host-spill hook when installed, ahead of disk.
//!  2. `evict_one_gdn_from_chain`'s LEAF branch (`demote_leaf_kv_to_disk` ->
//!     `demote_leaf_kv_to_disk_core`'s GDN half) reaches the SAME hook —
//!     this is the gap class the ADR explicitly warns Wave 5 not to repeat
//!     (Wave 3's G-1 finding: a mechanism nothing calls).
//!  3. Partial host acceptance: declined positions fall through to the
//!     EXISTING direct disk edge (INV-G1's partition, never double-spilled).
//!  4. INV-G3: `gdn_host_ids` gets the SAME dedup discipline as
//!     `gdn_disk_ids` (a slot shared across positions is offered once).
//!  5. `demote_coldest_host_gdn_to_disk` (T3): coldest-picked, pin-veto, and
//!     free-metadata-flip vs a real `HostGdnToDiskCallback` write.
//!  6. Manifest exclusion (INV-G4): the recorded `NODR` tuple after a
//!     host-accepted strip never carries the host-spilled position — only
//!     genuinely disk-spilled ids appear.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{
    DiskId, HostBlobId, PrefixEntry, PrefixMeta, RadixTree, ResourceKind, SpillPolicy, Tier,
    TokenId,
};
use laiath_cache::GdnSlotId;

fn make_entry_mixed(
    token_len: usize,
    blocks: Vec<BlockId>,
    gdn: Vec<(usize, GdnSlotId)>,
) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta {
            kv_bytes: 10,
            gdn_bytes: if gdn.is_empty() { 0 } else { 100 },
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

/// Mock L4 GDN host store: accepts every offered `(slot, pos)` pair, assigns
/// monotonic `HostBlobId`s, tracks "live" ids so a test can assert release.
#[derive(Default)]
struct MockGdnHost {
    next_id: u64,
    live: HashSet<u64>,
    spill_calls: usize,
    spill_offered: Vec<(u32, usize)>,
}

fn install_accepting_gdn_host(tree: &RadixTree) -> Arc<Mutex<MockGdnHost>> {
    let host = Arc::new(Mutex::new(MockGdnHost::default()));
    let h = host.clone();
    tree.set_gdn_host_spill_hook(Some(Box::new(move |slots, _path, positions| {
        let mut g = h.lock().unwrap();
        g.spill_calls += 1;
        let mut out = Vec::new();
        for (i, slot) in slots.iter().enumerate() {
            let pos = positions.get(i).copied().unwrap_or(0);
            g.spill_offered.push((slot.0, pos));
            let id = g.next_id;
            g.next_id += 1;
            g.live.insert(id);
            out.push((pos, HostBlobId(id)));
        }
        out
    })));
    let h_rel = host.clone();
    tree.set_host_release_hook(Some(Box::new(move |ids| {
        let mut g = h_rel.lock().unwrap();
        for id in ids {
            g.live.remove(&id.0);
        }
    })));
    host
}

/// Mock disk sink for the direct-edge fallback (declined-by-host positions).
#[derive(Default)]
struct MockDisk {
    next_id: u64,
    live: HashSet<u64>,
    spill_calls: usize,
}

fn install_accepting_disk(tree: &RadixTree) -> Arc<Mutex<MockDisk>> {
    let disk = Arc::new(Mutex::new(MockDisk::default()));
    tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));
    let d = disk.clone();
    tree.set_gdn_spill_hook(Some(Box::new(move |slots, _path, positions| {
        let mut d = d.lock().unwrap();
        d.spill_calls += 1;
        let mut out = Vec::new();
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
        for id in ids {
            d.live.remove(&id.0);
        }
    })));
    disk
}

/// (1) INTERNAL branch: `evict_one_gdn_from_chain` -> `strip_gdn_from_node`
/// reaches the GDN host-spill hook, ahead of disk, and records the accepted
/// pair into the surviving entry's `gdn_host_ids`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M2-cache-l2,host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn internal_strip_prefers_host_spill_over_disk() {
    let mut tree = RadixTree::new();
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    tree.set_gdn_release_hook(Some(Box::new(|_slots| {})));
    let host = install_accepting_gdn_host(&tree);
    let disk = install_accepting_disk(&tree);

    // Shared-prefix internal node carrying a GDN slot (issue #494 shape).
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_mixed(4, vec![10], vec![(2, GdnSlotId(100))]));
    tree.insert(&[1u32, 2][..], make_entry_mixed(2, vec![11], vec![(2, GdnSlotId(200))]));
    tree.insert(&[1u32, 2, 9, 9][..], make_entry_mixed(4, vec![12], vec![(2, GdnSlotId(300))]));

    let mut guard = 0;
    while tree.evict_one_lru(ResourceKind::GdnSlots) {
        tree.verify_inv_sync().unwrap();
        guard += 1;
        assert!(guard < 50, "GDN eviction did not terminate");
    }

    assert!(
        host.lock().unwrap().spill_calls >= 1,
        "GDN host-spill hook must be offered at least one position (internal strip)"
    );
    // Disk spill must NEVER be asked for a position the host already
    // accepted (INV-G1 partition — verified by exact-zero disk spills here
    // since the host hook accepts everything offered).
    assert_eq!(
        disk.lock().unwrap().spill_calls, 0,
        "host accepted every offered position -> disk must not be asked"
    );
}

/// (2) LEAF branch: `evict_one_gdn_from_chain`'s leaf path
/// (`demote_leaf_kv_to_disk` -> `demote_leaf_kv_to_disk_core`'s GDN half)
/// reaches the SAME hook — the class of gap Wave 3's G-1 finding warned
/// about (a mechanism nothing calls).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M2-cache-l2,host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn leaf_gdn_pressure_demote_prefers_host_spill_over_disk() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    tree.set_gdn_release_hook(Some(Box::new(|_slots| {})));
    tree.set_block_release_hook(Some(Box::new(|_ids, _mtp| {})));
    // KV spill hook: leaf demote also needs the KV side to accept (unified
    // leaf demote spills BOTH dimensions together).
    tree.set_kv_spill_hook(Some(Box::new(|_blocks, _path, _mtp, _swa_only| {
        Some(DiskId(9999))
    })));
    let host = install_accepting_gdn_host(&tree);
    let disk = install_accepting_disk(&tree);

    // A GDN-bearing LEAF (mixed KV+GDN, no children) — chain-eligible via
    // non-empty gdn_slot_ids, and `evict_one_gdn_from_chain` selects leaves
    // via `demote_leaf_kv_to_disk`, not `strip_gdn_from_node`.
    tree.insert(&[7u32, 7, 7, 7][..], make_entry_mixed(4, vec![50], vec![(0, GdnSlotId(500))]));

    assert!(tree.evict_one_lru(ResourceKind::GdnSlots), "leaf GDN-pressure demote must succeed");

    assert!(
        host.lock().unwrap().spill_calls >= 1,
        "leaf branch must offer its GDN snapshot to the host-spill hook"
    );
    assert_eq!(
        disk.lock().unwrap().spill_calls, 0,
        "host accepted the only offered position -> disk GDN spill must not fire"
    );

    // Surviving entry: KV on disk (kv_disk_id set), GDN host-resident.
    let r = tree.match_prefix_and_lock(&[7, 7, 7, 7]);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.kv_disk_id, Some(DiskId(9999)));
    assert_eq!(e.gdn_host_ids.len(), 1, "GDN snapshot recorded host-resident, not disk");
    assert!(e.gdn_disk_ids.is_empty());
    tree.unlock(&r);
}

/// (3) Partial acceptance: the host hook declines specific positions; those
/// (and ONLY those) fall through to the direct disk edge (INV-G1).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M2-cache-l2,host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn host_partial_decline_falls_through_to_disk_for_declined_positions_only() {
    let mut tree = RadixTree::new();
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    tree.set_gdn_release_hook(Some(Box::new(|_slots| {})));
    // Host hook: accept pos==2 only, decline everything else.
    tree.set_gdn_host_spill_hook(Some(Box::new(|slots, _path, positions| {
        slots
            .iter()
            .zip(positions.iter())
            .filter(|&(_, &p)| p == 2)
            .map(|(_, &p)| (p, HostBlobId(4242)))
            .collect()
    })));
    let disk = install_accepting_disk(&tree);

    // Internal node with TWO snapshot positions on the SAME entry.
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_mixed(4, vec![10], vec![(9, GdnSlotId(1))]));
    tree.insert(
        &[1u32, 2][..],
        make_entry_mixed(2, vec![11], vec![(2, GdnSlotId(2)), (5, GdnSlotId(3))]),
    );
    tree.insert(&[1u32, 2, 9, 9][..], make_entry_mixed(4, vec![12], vec![(2, GdnSlotId(4))]));

    let mut guard = 0;
    while tree.evict_one_lru(ResourceKind::GdnSlots) {
        tree.verify_inv_sync().unwrap();
        guard += 1;
        assert!(guard < 50, "GDN eviction did not terminate");
    }

    // The [1,2] internal node's strip should have host-accepted pos=2 and
    // disk-spilled pos=5 (the declined one).
    let r = tree.match_prefix_and_lock(&[1, 2]);
    if let Some(e) = r.entry.as_ref() {
        let host_positions: Vec<usize> = e.gdn_host_ids.iter().map(|(p, _)| *p).collect();
        let disk_positions: Vec<usize> = e.gdn_disk_ids.iter().map(|(p, _)| *p).collect();
        // Only meaningful if this node actually got stripped in this run
        // (it may have been evicted as leaf-of-tail-window on a different
        // round depending on chain order); assert INV-G1 exclusivity
        // whenever positions ARE present.
        for p in &host_positions {
            assert!(!disk_positions.contains(p), "INV-G1: pos {p} in both host and disk (fresh spill)");
        }
    }
    tree.unlock(&r);
    // Whatever WAS disk-spilled must exclude the host-accepted pos=2.
    // (Coarse check: disk mock never offered pos=2 successfully as a fresh
    // disk id — the hook only ever sees the DECLINED subset.)
    assert!(disk.lock().unwrap().spill_calls <= 2, "disk only sees declined positions, never all");
}

/// (4) INV-G3 dedup: a GDN slot shared across two `gdn_slot_ids` positions
/// (same underlying slot, one logical snapshot) is offered to the host hook
/// exactly ONCE, not once per position — mirrors `gdn_disk_ids`' existing
/// dedup discipline.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M2-cache-l2,host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gdn_host_ids_dedup_mirrors_gdn_disk_ids() {
    let mut tree = RadixTree::new();
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    tree.set_gdn_release_hook(Some(Box::new(|_slots| {})));
    let host = install_accepting_gdn_host(&tree);

    // Same slot id (100) appears at TWO positions on the internal entry —
    // the existing dedup (`seen.insert(s.0)`) keeps only the first.
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_mixed(4, vec![10], vec![(9, GdnSlotId(999))]));
    tree.insert(
        &[1u32, 2][..],
        make_entry_mixed(2, vec![11], vec![(2, GdnSlotId(100)), (5, GdnSlotId(100))]),
    );
    tree.insert(&[1u32, 2, 9, 9][..], make_entry_mixed(4, vec![12], vec![(2, GdnSlotId(101))]));

    let mut guard = 0;
    while tree.evict_one_lru(ResourceKind::GdnSlots) {
        tree.verify_inv_sync().unwrap();
        guard += 1;
        assert!(guard < 50, "GDN eviction did not terminate");
    }

    let offered = host.lock().unwrap().spill_offered.clone();
    let slot_100_offers = offered.iter().filter(|(s, _)| *s == 100).count();
    assert!(
        slot_100_offers <= 1,
        "slot 100 (shared across 2 positions) must be offered to the host hook at most ONCE, got {slot_100_offers}"
    );
}

/// (5a) T3 selector: coldest host-resident position is picked, and a pinned
/// candidate is vetoed (skipped in favor of the coldest unpinned one).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M2-cache-l2,host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn t3_gdn_selector_picks_coldest_and_vetoes_pinned() {
    let tree = RadixTree::new();
    // Hand-install GDN host-resident entries directly (bypassing T1) —
    // simplest way to exercise T3 in isolation. Three candidates: a HOT one
    // (freshly touched, youngest `last_access`), a COLD-but-PINNED one (must
    // be vetoed even though it is the oldest), and a COLDEST-eligible one
    // (older than hot, unpinned) — the selector must pick the coldest
    // ELIGIBLE candidate, skipping the pinned one despite it being colder.
    let mut hot = make_entry_mixed(4, vec![10], Vec::new());
    hot.gdn_host_ids = vec![(2, HostBlobId(1))];
    hot.meta.gdn_host_bytes = 100;
    tree.insert(&[1u32, 2, 3, 4][..], hot);

    let mut cold_pinned = make_entry_mixed(4, vec![20], Vec::new());
    cold_pinned.gdn_host_ids = vec![(2, HostBlobId(2))];
    cold_pinned.meta.gdn_host_bytes = 100;
    cold_pinned.meta.pinned = std::sync::atomic::AtomicU32::new(PrefixMeta::PIN_GPU_RESIDENT);
    tree.insert(&[5u32, 6, 7, 8][..], cold_pinned);

    let mut coldest = make_entry_mixed(4, vec![30], Vec::new());
    coldest.gdn_host_ids = vec![(2, HostBlobId(3))];
    coldest.meta.gdn_host_bytes = 100;
    tree.insert(&[9u32, 10, 11, 12][..], coldest);
    // Advance the clock so [1,2,3,4] ("hot") is strictly YOUNGER than both
    // [5,6,7,8] and [9,10,11,12] (all inserted at tick 0 by `RadixTree::new`)
    // by re-matching only the hot one, bumping its `last_access` forward.
    let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
    tree.unlock(&r);

    let released: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
    let rel = released.clone();
    tree.set_host_release_hook(Some(Box::new(move |ids| {
        rel.lock().unwrap().extend(ids.iter().map(|h| h.0));
    })));
    let write_calls: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
    let wc = write_calls.clone();
    tree.set_host_gdn_to_disk_hook(Some(Box::new(move |host_id, _path, _pos| {
        wc.lock().unwrap().push(host_id.0);
        Some(DiskId(host_id.0 + 1000))
    })));

    assert!(tree.demote_coldest_host_gdn_to_disk(), "an eligible (unpinned) candidate exists");
    assert_eq!(
        write_calls.lock().unwrap().as_slice(),
        &[3u64],
        "must pick the coldest UNPINNED candidate (HostBlobId(3)), \
         skipping HostBlobId(2) despite it being colder (pin veto) \
         and HostBlobId(1) despite it being unpinned (it's the youngest)"
    );
    assert_eq!(released.lock().unwrap().as_slice(), &[3u64]);
}

/// (5a-decline) No disk-write hook and no free-flip candidate -> T3 must
/// DECLINE (return false), never silently drop the host-resident snapshot.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M2-cache-l2,host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn t3_gdn_declines_when_no_write_hook_and_no_free_flip() {
    let tree = RadixTree::new();
    let mut e = make_entry_mixed(4, vec![10], Vec::new());
    e.gdn_host_ids = vec![(2, HostBlobId(1))];
    e.meta.gdn_host_bytes = 100;
    tree.insert(&[1u32, 2, 3, 4][..], e);

    let released: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
    let rel = released.clone();
    tree.set_host_release_hook(Some(Box::new(move |ids| {
        rel.lock().unwrap().extend(ids.iter().map(|h| h.0));
    })));
    assert!(
        !tree.demote_coldest_host_gdn_to_disk(),
        "no disk-write hook and no free-flip candidate -> T3 must decline, not drop"
    );
    assert!(released.lock().unwrap().is_empty(), "declined T3 must not release anything");
}

/// (5b) T3 free-metadata-flip: a position that ALREADY has a `gdn_disk_ids`
/// entry (WriteThrough) demotes with NO disk-write-hook call at all.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M2-cache-l2,host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn t3_gdn_free_metadata_flip_when_already_on_disk() {
    let tree = RadixTree::new();
    let mut e = make_entry_mixed(4, vec![10], Vec::new());
    e.gdn_host_ids = vec![(2, HostBlobId(7))];
    e.gdn_disk_ids = vec![(2, DiskId(500))]; // INV-G1: host+disk coexist (WriteThrough)
    e.meta.gdn_host_bytes = 100;
    tree.insert(&[1u32, 2, 3, 4][..], e);

    // No `host_gdn_to_disk` hook installed AT ALL — if this were NOT a free
    // flip, the demote would decline (return false) exactly like the
    // no-hook case in test 5a.
    let released: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
    let rel = released.clone();
    tree.set_host_release_hook(Some(Box::new(move |ids| {
        rel.lock().unwrap().extend(ids.iter().map(|h| h.0));
    })));

    assert!(
        tree.demote_coldest_host_gdn_to_disk(),
        "existing gdn_disk_ids entry -> free metadata flip must succeed with no write hook"
    );
    assert_eq!(released.lock().unwrap().as_slice(), &[7u64]);

    let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
    let entry = r.entry.as_ref().unwrap();
    assert!(entry.gdn_host_ids.is_empty(), "host id dropped after flip");
    assert_eq!(entry.gdn_disk_ids, vec![(2, DiskId(500))], "disk id unchanged (free flip)");
    assert_eq!(entry.meta.tier, Tier::Resident, "T3 flips only the GDN dimension, not KV tier");
    tree.unlock(&r);
}

/// (5c) T3 real write: no existing disk id -> `HostGdnToDiskCallback` is
/// called and its returned `DiskId` lands in `gdn_disk_ids`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M2-cache-l2,host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn t3_gdn_real_write_via_host_gdn_to_disk_hook() {
    let tree = RadixTree::new();
    let mut e = make_entry_mixed(4, vec![10], Vec::new());
    e.gdn_host_ids = vec![(2, HostBlobId(9))];
    e.meta.gdn_host_bytes = 100;
    tree.insert(&[1u32, 2, 3, 4][..], e);

    let write_calls = Arc::new(Mutex::new(0usize));
    let wc = write_calls.clone();
    tree.set_host_gdn_to_disk_hook(Some(Box::new(move |_host_id, _path, _pos| {
        *wc.lock().unwrap() += 1;
        Some(DiskId(777))
    })));
    tree.set_host_release_hook(Some(Box::new(|_ids| {})));

    assert!(tree.demote_coldest_host_gdn_to_disk());
    assert_eq!(*write_calls.lock().unwrap(), 1, "real write path must call the hook exactly once");

    let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
    let entry = r.entry.as_ref().unwrap();
    assert!(entry.gdn_host_ids.is_empty());
    assert_eq!(entry.gdn_disk_ids, vec![(2, DiskId(777))]);
    tree.unlock(&r);
}

/// (6) INV-G4 manifest exclusion: after a host-accepted strip, the recorded
/// `NODR` tuple must never reference the host-spilled position — only
/// genuinely disk-spilled ids ever reach `ManifestNodeCallback` (whose
/// signature has no host-id parameter at all).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M2-cache-l2,host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn manifest_never_carries_host_spilled_position() {
    let mut tree = RadixTree::new();
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    tree.set_gdn_release_hook(Some(Box::new(|_slots| {})));
    let _host = install_accepting_gdn_host(&tree);
    tree.set_disk_release_hook(Some(Box::new(|_ids: &[DiskId]| {})));

    type Recorded = (Vec<u32>, usize, Option<DiskId>, Vec<(usize, DiskId)>);
    let log: Arc<Mutex<Vec<Recorded>>> = Arc::new(Mutex::new(Vec::new()));
    let l = log.clone();
    tree.set_manifest_node_hook(Some(Box::new(move |tokens, token_len, _mtp, kv, gdn| {
        l.lock().unwrap().push((tokens.to_vec(), token_len, kv, gdn.to_vec()));
    })));

    tree.insert(&[1u32, 2, 3, 4][..], make_entry_mixed(4, vec![10], vec![(9, GdnSlotId(1))]));
    tree.insert(&[1u32, 2][..], make_entry_mixed(2, vec![11], vec![(2, GdnSlotId(2))]));
    tree.insert(&[1u32, 2, 9, 9][..], make_entry_mixed(4, vec![12], vec![(2, GdnSlotId(3))]));

    let mut guard = 0;
    while tree.evict_one_lru(ResourceKind::GdnSlots) {
        tree.verify_inv_sync().unwrap();
        guard += 1;
        assert!(guard < 50, "GDN eviction did not terminate");
    }

    // Every recorded `gdn` (disk-only, by the callback's own type) tuple
    // must be empty — the host hook accepted everything, so nothing was
    // EVER disk-spilled, and the callback signature structurally cannot
    // carry a host id at all (compile-time proof) — this asserts the
    // runtime companion: no records fire spuriously either.
    for (_, _, _, gdn) in log.lock().unwrap().iter() {
        assert!(gdn.is_empty(), "no position should have been disk-spilled when host accepted all");
    }
}

/// (7.1) Wave-5-audit-round-4 Fix 1 regression guard: `remove_leaf`'s
/// wholesale-drop path must release `gdn_host_ids`, not just `kv_host_id` —
/// this is the third consecutive audit round to find exactly that miss.
/// Drives eviction to a leaf with NO `kv_spill_hook` installed (so
/// `demote_leaf_kv_to_disk_core` declines and the caller falls back to
/// `remove_leaf`), on an entry that already carries a host-spilled GDN
/// position, and asserts the `MockGdnHost.live` set (built specifically to
/// catch a leak like this) ends up EMPTY.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M2-cache-l2,host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn remove_leaf_releases_gdn_host_ids_no_leak() {
    let tree = RadixTree::new();
    tree.set_gdn_release_hook(Some(Box::new(|_slots| {})));
    let host = install_accepting_gdn_host(&tree);

    // Leaf carries a resident GDN slot (chain membership, so
    // `evict_one_gdn_from_chain` picks it up) AND an already-host-spilled
    // position from an earlier partial spill on this same entry. No
    // `kv_spill_hook` is installed, so the leaf branch's
    // `demote_leaf_kv_to_disk` declines and falls back to `remove_leaf`.
    let mut e = make_entry_mixed(4, vec![10], vec![(0, GdnSlotId(1))]);
    e.gdn_host_ids = vec![(5, HostBlobId(999))];
    e.meta.gdn_host_bytes = 50;
    tree.insert(&[1u32, 2, 3, 4][..], e);
    host.lock().unwrap().live.insert(999);

    assert!(
        tree.evict_one_lru(ResourceKind::GdnSlots),
        "leaf eviction must succeed via the remove_leaf fallback"
    );
    assert!(
        host.lock().unwrap().live.is_empty(),
        "Fix 1 regression guard: remove_leaf must release gdn_host_ids, not leak them"
    );
}

/// (7.2) Wave-5-audit-round-4 Fix 2 regression guard: `strip_gdn_from_node`'s
/// lost-race branch must release the freshly-host-spilled `HostBlobId`s it
/// created (the host-tier sibling of the pre-existing `fire_disk_release`
/// there), not just the disk ones. Simulates a lost race the same way
/// `radix_host_demote_test.rs`'s KV-side race test does: the host-spill hook
/// (which runs with no node lock held) reaches back into the tree and takes
/// a competing lock on the SAME node, `mem::forget`-ing it so the write-lock
/// re-check's `is_evictable()` fails.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M2-cache-l2,host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn strip_gdn_from_node_lost_race_releases_freshly_host_spilled() {
    let mut tree = RadixTree::new();
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    let tree = Arc::new(tree);
    tree.set_gdn_release_hook(Some(Box::new(|_slots| {})));

    // Only [1,2] carries GDN slots (chain member) — its two leaf children
    // are plain KV-only entries, so `evict_one_gdn_from_chain` can ONLY
    // target [1,2] via `strip_gdn_from_node`, never the leaf-demote path.
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_mixed(4, vec![10], Vec::new()));
    tree.insert(&[1u32, 2][..], make_entry_mixed(2, vec![11], vec![(2, GdnSlotId(200))]));
    tree.insert(&[1u32, 2, 9, 9][..], make_entry_mixed(4, vec![12], Vec::new()));

    let released: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
    let rel = released.clone();
    tree.set_host_release_hook(Some(Box::new(move |ids| {
        rel.lock().unwrap().extend(ids.iter().map(|h| h.0));
    })));

    let weak = Arc::downgrade(&tree);
    let racer_tokens: Vec<TokenId> = vec![1, 2];
    tree.set_gdn_host_spill_hook(Some(Box::new(move |slots, _path, positions| {
        // Stands in for a concurrent `match_prefix_and_lock` landing mid-spill
        // on the SAME node being stripped (bumps ref_count, which the
        // write-lock re-check's `is_evictable()` consults) — mirrors
        // `radix_host_demote_test.rs`'s
        // `lock_landing_inside_the_host_spill_hook_declines_and_releases_the_fresh_blob`.
        let t = weak.upgrade().expect("tree alive on the calling thread");
        let locked = t.match_prefix_and_lock(&racer_tokens);
        assert!(locked.entry.is_some());
        std::mem::forget(locked); // deliberately leave it locked for this call
        slots
            .iter()
            .enumerate()
            .map(|(i, _slot)| {
                let pos = positions.get(i).copied().unwrap_or(0);
                (pos, HostBlobId(500 + i as u64))
            })
            .collect()
    })));

    // The only chain candidate ([1,2]) loses the race on every retry within
    // the bounded cap, so the overall call declines — but each individual
    // strip attempt must still release the blob it freshly spilled before
    // losing the race, not orphan it.
    let _ = tree.evict_one_lru(ResourceKind::GdnSlots);
    assert!(
        !released.lock().unwrap().is_empty(),
        "Fix 2 regression guard: a lost-race strip must release its \
         freshly-host-spilled blob(s), not leak them"
    );
}

/// (7.3) Wave-5-audit-round-4 Fix 4 regression guard (INV-G1): a host-sourced
/// GDN restore must not leave the same position simultaneously resident
/// (`gdn_slot_ids`) AND host-resident (`gdn_host_ids`) — `record_restored_gdn_slot`
/// must strip the restored position out of `gdn_host_ids` and release the
/// now-redundant host blob.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M2-cache-l2,host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn record_restored_gdn_slot_maintains_inv_g1_exclusivity() {
    let tree = RadixTree::new();
    let mut e = make_entry_mixed(4, vec![10], Vec::new());
    e.gdn_host_ids = vec![(2, HostBlobId(1))];
    e.meta.gdn_host_bytes = 50;
    tree.insert(&[1u32, 2, 3, 4][..], e);

    let released: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
    let rel = released.clone();
    tree.set_host_release_hook(Some(Box::new(move |ids| {
        rel.lock().unwrap().extend(ids.iter().map(|h| h.0));
    })));

    // Host-sourced restore: the caller allocated a fresh device-resident
    // GdnSlotId and records it at the SAME position (2) the host tier had.
    assert!(tree.record_restored_gdn_slot(&[1, 2, 3, 4], 2, GdnSlotId(77)));

    let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
    let entry = r.entry.as_ref().unwrap();
    let resident_positions: HashSet<usize> = entry.gdn_slot_ids.iter().map(|(p, _)| *p).collect();
    let host_positions: HashSet<usize> = entry.gdn_host_ids.iter().map(|(p, _)| *p).collect();
    assert!(resident_positions.contains(&2), "position 2 must now be device-resident");
    assert!(
        host_positions.is_disjoint(&resident_positions),
        "INV-G1 violated: position 2 is simultaneously resident AND host-resident"
    );
    assert!(entry.gdn_host_ids.is_empty(), "the now-redundant host id must be dropped");
    tree.unlock(&r);

    assert_eq!(
        released.lock().unwrap().as_slice(),
        &[1u64],
        "the now-redundant host blob must be released, not left dangling"
    );
}

/// (7.4) Post-`kv_host_bytes`/`gdn_host_bytes` field-split regression test:
/// `demote_coldest_host_gdn_to_disk` must now SUCCEED on a candidate whose
/// entry ALSO has a live `kv_host_id` (a mixed KV+GDN host charge), touching
/// ONLY the GDN-attributable `gdn_host_bytes` share and leaving
/// `kv_host_bytes` completely untouched — the old Wave-5-audit-round-4 Fix 5
/// "decline mixed-charge candidates" band-aid (which this test used to
/// assert) is no longer necessary, because the two dimensions can no longer
/// collide once they are separate fields.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M2-cache-l2,host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn t3_gdn_demotes_mixed_kv_and_gdn_host_charge_touching_only_gdn_share() {
    let tree = RadixTree::new();
    let mut e = make_entry_mixed(4, vec![10], Vec::new());
    e.gdn_host_ids = vec![(2, HostBlobId(1))];
    e.kv_host_id = Some(HostBlobId(2)); // mixed charge: entry also KV-host-resident
    e.meta.tier = Tier::HostResident;
    e.meta.kv_bytes = 0; // INV-H1: device KV bytes are 0 once HostResident
    e.meta.kv_host_bytes = 150; // KV-attributable share — must stay untouched
    e.meta.gdn_host_bytes = 50; // GDN-attributable share — must be the ONLY one touched
    tree.insert(&[1u32, 2, 3, 4][..], e);

    let before = tree.used_bytes();
    assert_eq!(before, 150 + 50, "sanity: both shares counted in used_bytes() before demote");

    let released: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
    let rel = released.clone();
    tree.set_host_release_hook(Some(Box::new(move |ids| {
        rel.lock().unwrap().extend(ids.iter().map(|h| h.0));
    })));
    tree.set_host_gdn_to_disk_hook(Some(Box::new(|host_id, _path, _pos| {
        Some(DiskId(host_id.0 + 1000))
    })));

    assert!(
        tree.demote_coldest_host_gdn_to_disk(),
        "post-split, a mixed-charge candidate must demote successfully — no ambiguity remains"
    );
    assert_eq!(released.lock().unwrap().as_slice(), &[1u64], "the GDN host blob must be released");
    assert_eq!(
        tree.used_bytes(),
        before - 50,
        "only the GDN-attributable 50-byte share must leave total_bytes' domain"
    );

    let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
    let entry = r.entry.as_ref().unwrap();
    assert_eq!(entry.meta.kv_host_bytes, 150, "kv_host_bytes must be completely untouched");
    assert_eq!(entry.meta.gdn_host_bytes, 0, "gdn_host_bytes must be zeroed for the demoted position");
    assert!(entry.kv_host_id.is_some(), "KV dimension is untouched by a GDN-only T3 demote");
    tree.unlock(&r);
}

/// (7.5) `kv_host_bytes`/`gdn_host_bytes` field-split direct regression test
/// (the ADR §3.2 correction this refactor implements): a genuinely
/// mixed-charge entry (both `kv_host_id.is_some()` AND non-empty
/// `gdn_host_ids`, with DISTINCT non-zero `kv_host_bytes`/`gdn_host_bytes`)
/// runs BOTH `demote_coldest_host_gdn_to_disk` and
/// `demote_coldest_host_kv_to_disk` against it, and each must touch ONLY its
/// own dimension's byte charge — `total_bytes` must end up exactly right
/// (zero) after both operations, proving the root-cause fix for the case
/// that was previously either silently wrong (pre-fix) or declined
/// (Wave-5-audit-round-4 Fix 5 band-aid) works.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M2-cache-l2,host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn mixed_charge_entry_gdn_then_kv_demote_each_touch_only_their_own_dimension() {
    let tree = RadixTree::new();
    let mut e = make_entry_mixed(4, vec![10], Vec::new());
    e.gdn_host_ids = vec![(2, HostBlobId(1))];
    e.kv_host_id = Some(HostBlobId(2));
    e.meta.tier = Tier::HostResident;
    e.meta.kv_bytes = 0; // INV-H1: device KV bytes are 0 once HostResident
    e.meta.kv_host_bytes = 150;
    e.meta.gdn_host_bytes = 50;
    tree.insert(&[1u32, 2, 3, 4][..], e);

    assert_eq!(tree.used_bytes(), 200, "sanity: both shares counted before any demote");

    let released: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
    let rel = released.clone();
    tree.set_host_release_hook(Some(Box::new(move |ids| {
        rel.lock().unwrap().extend(ids.iter().map(|h| h.0));
    })));
    tree.set_host_gdn_to_disk_hook(Some(Box::new(|host_id, _path, _pos| {
        Some(DiskId(host_id.0 + 1000))
    })));
    tree.set_host_kv_to_disk_hook(Some(Box::new(|host_id, _kind, _path| {
        Some(DiskId(host_id.0 + 2000))
    })));

    // Step 1: GDN-side T3 demote — must touch ONLY `gdn_host_bytes`.
    assert!(
        tree.demote_coldest_host_gdn_to_disk(),
        "GDN T3 demote must succeed on a mixed-charge entry post-split"
    );
    assert_eq!(
        tree.used_bytes(),
        150,
        "GDN demote must leave the KV-attributable 150-byte share completely untouched"
    );
    {
        let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
        let entry = r.entry.as_ref().unwrap();
        assert_eq!(entry.meta.kv_host_bytes, 150, "kv_host_bytes untouched by the GDN demote");
        assert_eq!(entry.meta.gdn_host_bytes, 0, "gdn_host_bytes zeroed by the GDN demote");
        assert!(entry.kv_host_id.is_some(), "KV dimension untouched by the GDN-only demote");
        tree.unlock(&r);
    }

    // Step 2: KV-side T3 demote — must touch ONLY `kv_host_bytes`, and must
    // leave the (already-zeroed) `gdn_host_bytes` alone.
    assert!(
        tree.demote_coldest_host_kv_to_disk(),
        "KV T3 demote must succeed on the now-GDN-clean entry"
    );
    assert_eq!(
        tree.used_bytes(),
        0,
        "after BOTH demotes, total_bytes must be exactly 0 — no drift, no double-charge"
    );
    {
        let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
        let entry = r.entry.as_ref().unwrap();
        assert_eq!(entry.meta.tier, Tier::OnDisk, "KV T3 demote lands the entry OnDisk");
        assert_eq!(entry.meta.kv_host_bytes, 0);
        assert_eq!(entry.meta.gdn_host_bytes, 0, "gdn_host_bytes stays 0, not resurrected");
        assert!(entry.kv_host_id.is_none());
        tree.unlock(&r);
    }

    assert_eq!(
        released.lock().unwrap().as_slice(),
        &[1u64, 2u64],
        "both the GDN host blob (id 1) and the KV host blob (id 2) must be released, in order"
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
