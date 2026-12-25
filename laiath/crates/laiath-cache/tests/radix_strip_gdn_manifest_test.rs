// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! G-NEW-S regression guard: `strip_gdn_from_node` must record the node's
//! POST-STRIP disk membership into the durable manifest (`fire_manifest_node`
//! → `DiskBackingStore::record_node` → a `NODR` record).
//!
//! Pre-fix, `strip_gdn_from_node` was the ONE entry-rewriting site in
//! `radix.rs` that mutates a node's `gdn_disk_ids` (it both ADOPTS freshly
//! spilled objects and RELEASES dropped ones) yet fired no `manifest_node`
//! hook at all. That leaves the durable manifest's last `NODR` tuple for the
//! path describing a membership the live entry no longer has, in BOTH
//! directions:
//!
//!   * ADOPT direction (test 1): the freshly-spilled `DiskId`s are named by
//!     nothing in the manifest. On the next process start `replay_manifest`
//!     reseeds `path_refs` to 0 and only `reinsert_ondisk` re-raises it, so
//!     those objects get zero referents and no `DELR` ever reclaims them —
//!     a permanent orphan (bounded only by NVMe budget eviction).
//!   * DROP direction (test 2): the stale ids the strip releases DO get a
//!     `DELR`, but the surviving `NODR` tuple still names them, so
//!     `replay_manifest`'s end-of-replay `nodes.retain` drops the WHOLE node
//!     — orphaning every OTHER id the node referenced too.
//!
//! Harness mirrors `radix_hook_outside_node_lock_test.rs`'s site-D test
//! (`evict_one_lru(ResourceKind::GdnSlots)` on an INTERNAL node).

use std::sync::{Arc, Mutex};

use laiath_cache::radix::{DiskId, PrefixEntry, PrefixMeta, RadixTree, ResourceKind, SpillPolicy};
use laiath_cache::GdnSlotId;

fn make_entry_kv_only(token_len: usize, blocks: Vec<laiath_cache::memory::BlockId>) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes: 10, ..Default::default() },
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

/// One recorded `NODR` tuple: (tokens, entry_token_len, kv_disk_id, gdn_disk_ids).
type Recorded = (Vec<u32>, usize, Option<DiskId>, Vec<(usize, DiskId)>);

fn install_manifest_recorder(tree: &RadixTree) -> Arc<Mutex<Vec<Recorded>>> {
    let log = Arc::new(Mutex::new(Vec::<Recorded>::new()));
    let l = log.clone();
    tree.set_manifest_node_hook(Some(Box::new(move |tokens, token_len, _mtp, kv, gdn| {
        l.lock().unwrap().push((tokens.to_vec(), token_len, kv, gdn.to_vec()));
    })));
    log
}

/// ADOPT direction. An internal node's GDN snapshot is freshly spilled by the
/// strip; the surviving entry adopts the new `DiskId`. The manifest must learn
/// about it, otherwise that object has no referent after a restart.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn strip_records_freshly_spilled_gdn_ids_in_manifest() {
    let mut tree = RadixTree::new();
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    tree.set_gdn_release_hook(Some(Box::new(|_ids| {})));
    // No KV spill hook: the internal-node KV demote (which DOES record a NODR)
    // must decline so `evict_one_lru` falls through to the GDN strip — this
    // isolates the strip path as the only possible recorder.
    let tree = Arc::new(tree);
    let manifest = install_manifest_recorder(&tree);
    let released: Arc<Mutex<Vec<DiskId>>> = Arc::new(Mutex::new(Vec::new()));
    let r = released.clone();
    tree.set_disk_release_hook(Some(Box::new(move |ids| {
        r.lock().unwrap().extend(ids.iter().copied());
    })));
    tree.set_gdn_spill_hook(Some(Box::new(|_slots, _path, positions| {
        positions.iter().map(|p| (*p, DiskId(100))).collect()
    })));

    // [9,9] carries the GDN slot and becomes INTERNAL once [9,9,9,9] exists.
    let internal_path = vec![9u32, 9];
    let mut e = make_entry_kv_only(2, vec![30]);
    e.gdn_slot_ids = vec![(0usize, GdnSlotId(7))];
    e.meta.gdn_bytes = 1;
    tree.insert(&internal_path[..], e);
    tree.insert(&[9u32, 9, 9, 9][..], make_entry_kv_only(4, vec![31]));

    assert!(
        tree.evict_one_lru(ResourceKind::GdnSlots),
        "precondition: the internal node must actually be GDN-stripped"
    );
    assert!(
        released.lock().unwrap().is_empty(),
        "precondition: the fresh object must be ADOPTED by the surviving entry, \
         not released — got {:?}",
        released.lock().unwrap()
    );

    let log = manifest.lock().unwrap();
    let tuple = log
        .iter()
        .find(|(toks, ..)| toks == &internal_path)
        .unwrap_or_else(|| {
            panic!(
                "G-NEW-S: strip_gdn_from_node adopted a freshly-spilled DiskId but \
                 recorded NO manifest NODR tuple for {:?} — the object is orphaned \
                 on the next replay (path_refs reseeded to 0, no reinsert, no DELR). \
                 Recorded tuples: {:?}",
                internal_path, *log
            )
        });
    assert!(
        tuple.3.contains(&(0usize, DiskId(100))),
        "the recorded NODR tuple must name the freshly-spilled GDN object, got {:?}",
        tuple.3
    );
}

/// DROP direction. The entry names an on-disk GDN object at a position that is
/// NOT carried forward (no resident slot at that pos), so the strip releases it
/// (→ `DELR`). The manifest must be re-recorded WITHOUT that id, otherwise
/// `replay_manifest`'s `nodes.retain` drops the whole node — and here the node
/// still owns a KV object, so dropping it would orphan THAT too.
///
/// The node deliberately carries `kv_disk_id = Some(..)`: that is what makes
/// the post-strip membership non-empty and therefore recordable. When a strip
/// leaves a node with NO disk membership at all, `fire_manifest_node`
/// early-returns on the empty tuple and replay correctly drops the node — it
/// references nothing, so there is nothing to orphan. That sub-case is not a
/// leak and is intentionally not covered here.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn strip_records_dropped_gdn_ids_out_of_manifest() {
    let mut tree = RadixTree::new();
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    tree.set_gdn_release_hook(Some(Box::new(|_ids| {})));
    let tree = Arc::new(tree);
    let manifest = install_manifest_recorder(&tree);
    let released: Arc<Mutex<Vec<DiskId>>> = Arc::new(Mutex::new(Vec::new()));
    let r = released.clone();
    tree.set_disk_release_hook(Some(Box::new(move |ids| {
        r.lock().unwrap().extend(ids.iter().copied());
    })));
    // Spill hook declines (returns nothing) so the ONLY disk-membership change
    // is the DROP of the stale pos-5 object.
    tree.set_gdn_spill_hook(Some(Box::new(|_slots, _path, _positions| Vec::new())));

    let internal_path = vec![8u32, 8];
    let mut e = make_entry_kv_only(2, vec![40]);
    e.gdn_slot_ids = vec![(0usize, GdnSlotId(3))]; // resident slot at pos 0 only
    e.gdn_disk_ids = vec![(5usize, DiskId(500))]; // on-disk object at pos 5 — not carried
    e.kv_disk_id = Some(DiskId(501)); // KV object the node KEEPS across the strip
    e.meta.gdn_bytes = 1;
    tree.insert(&internal_path[..], e);
    tree.insert(&[8u32, 8, 8, 8][..], make_entry_kv_only(4, vec![41]));

    assert!(
        tree.evict_one_lru(ResourceKind::GdnSlots),
        "precondition: the internal node must actually be GDN-stripped"
    );
    assert!(
        released.lock().unwrap().contains(&DiskId(500)),
        "precondition: the dropped pos-5 object must be released (→ DELR), got {:?}",
        released.lock().unwrap()
    );

    let log = manifest.lock().unwrap();
    let tuple = log
        .iter()
        .find(|(toks, ..)| toks == &internal_path)
        .unwrap_or_else(|| {
            panic!(
                "G-NEW-S: strip_gdn_from_node released a DiskId (→ DELR) but recorded \
                 NO manifest NODR tuple for {:?} — any surviving NODR still names the \
                 deleted id, so replay's `nodes.retain` drops the WHOLE node. \
                 Recorded tuples: {:?}",
                internal_path, *log
            )
        });
    assert!(
        !tuple.3.iter().any(|(_, d)| *d == DiskId(500)),
        "the re-recorded NODR tuple must NOT name the released object, got {:?}",
        tuple.3
    );
    assert_eq!(
        tuple.2,
        Some(DiskId(501)),
        "the re-recorded NODR tuple must still name the KV object the node kept"
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
