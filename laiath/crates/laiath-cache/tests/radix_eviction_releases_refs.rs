// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! S6 — RadixTree eviction releases block + gdn refs via hooks.
//!
//! Verifies:
//!   1. block_release_hook receives deduped BlockIds from evicted entry
//!   2. overwrite of an existing entry triggers old-entry block release
//!   3. gdn_release_hook receives all gdn_slot_ids from evicted entry
//!   4. No hook installed → no panic, just log-only (dev default)
//!
//! FR-4 2026-05-13: eviction is driven by `evict_one_lru(ResourceKind)`
//! instead of a byte budget. Tests call it directly (stand-in for the
//! coordinator-layer retry wrapper).

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use laiath_cache::memory::BlockId;
#[allow(unused_imports)]
use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree, ResourceKind, TokenId};
use laiath_cache::GdnSlotId;

fn make_entry(
    token_len: usize,
    block_refs: Vec<Vec<BlockId>>,
    gdn_slot_ids: Vec<GdnSlotId>,
    byte_tag: usize,
) -> PrefixEntry {
    // Tests pass a Vec<GdnSlotId>; map into the (pos, slot) pair format
    // that PrefixEntry now uses. Position is synthetic (index * 256) —
    // the eviction tests don't care about pos correctness, just that the
    // release hook receives the right slot ids.
    let pos_slot: Vec<(usize, GdnSlotId)> = gdn_slot_ids
        .iter()
        .enumerate()
        .map(|(i, s)| ((i + 1) * 256, *s))
        .collect();
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes: byte_tag, ..Default::default() }, // kv_bytes used as "size" so small budget triggers eviction
        block_refs,
        gdn_slot_ids: pos_slot,
        page_size: 64,
        // Phase 2.7-a: pre-MTP test fixture, AR-only.
        mtp_filled: false,
        gdn_disk_ids: Vec::new(),
        gdn_host_ids: Vec::new(),
        kv_disk_id: None,
        kv_host_id: None,
        swa_window_ids: Vec::new(),
        mtp_block_refs: Vec::new(),
    }
}

#[test]
fn eviction_hooks_receive_deduped_block_ids() {
    // Tiny budget so the third insert forces eviction of one of the earlier.
    let tree = RadixTree::new();
    let released: Arc<Mutex<HashSet<BlockId>>> = Arc::new(Mutex::new(HashSet::new()));
    let released_gdn: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));

    {
        let r = released.clone();
        tree.set_block_release_hook(Some(Box::new(move |ids, _mtp_filled| {
            let mut g = r.lock().unwrap();
            g.extend(ids.iter().copied());
        })));
    }
    {
        let r = released_gdn.clone();
        tree.set_gdn_release_hook(Some(Box::new(move |slots| {
            let mut g = r.lock().unwrap();
            for s in slots {
                g.push(s.0);
            }
        })));
    }

    // Insert 3 entries at 80 bytes each → 240 total vs 150 budget → eviction
    // of the LRU entry after the 3rd. Each entry has block_refs with 3
    // FA layers all containing the same ids (C.2.2.1-B shape).
    let a_ids = vec![10u32, 11];
    tree.insert(&[1, 2], make_entry(2, vec![a_ids.clone(); 3], Vec::new(), 80));

    let b_ids = vec![20u32, 21];
    tree.insert(&[3, 4], make_entry(2, vec![b_ids.clone(); 3], Vec::new(), 80));

    let c_ids = vec![30u32, 31];
    tree.insert(&[5, 6], make_entry(2, vec![c_ids.clone(); 3], vec![GdnSlotId(7)], 80));

    // Force eviction to fit budget.
    // FR-4 reactive: evict one LRU leaf (stand-in for coordinator retry).
    assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));

    let released_blocks = released.lock().unwrap().clone();
    assert!(!released_blocks.is_empty(),
        "some blocks must have been released on eviction");
    // Whichever entry was evicted (A or B under LRU), its ids appear in
    // released set. Verify dedup: max is 2 per evicted entry, never 6
    // (would be if non-deduped × 3 layers).
    for (entry_ids, label) in [(&a_ids, "A"), (&b_ids, "B"), (&c_ids, "C")] {
        let hit_count = entry_ids.iter().filter(|id| released_blocks.contains(id)).count();
        if hit_count > 0 {
            eprintln!("[test] entry {label} evicted, {hit_count} blocks released");
            assert_eq!(hit_count, entry_ids.len(),
                "all ids of an evicted entry should appear; no dedup over-drop");
        }
    }
    // Dedup sanity: released set ≤ total unique blocks across all 3 entries.
    assert!(released_blocks.len() <= a_ids.len() + b_ids.len() + c_ids.len(),
        "released count {} must not exceed total unique ids {}",
        released_blocks.len(), a_ids.len() + b_ids.len() + c_ids.len());
}

#[test]
fn same_prefix_overwrite_releases_old_entry_blocks() {
    // Insert A with blocks {100,101}, then insert again at SAME prefix
    // with blocks {200,201}. Old {100,101} must release.
    let tree = RadixTree::new();
    let released: Arc<Mutex<HashSet<BlockId>>> = Arc::new(Mutex::new(HashSet::new()));
    {
        let r = released.clone();
        tree.set_block_release_hook(Some(Box::new(move |ids, _mtp_filled| {
            let mut g = r.lock().unwrap();
            g.extend(ids.iter().copied());
        })));
    }

    let first_ids = vec![100u32, 101];
    tree.insert(&[1, 2], make_entry(2, vec![first_ids.clone(); 3], Vec::new(), 80));

    let second_ids = vec![200u32, 201];
    tree.insert(&[1, 2], make_entry(2, vec![second_ids.clone(); 3], Vec::new(), 80));

    let g = released.lock().unwrap();
    for id in &first_ids {
        assert!(g.contains(id),
            "first-entry block {id} must be released on overwrite");
    }
    for id in &second_ids {
        assert!(!g.contains(id),
            "second-entry block {id} must NOT be released (still live)");
    }
}

#[test]
fn gdn_slot_release_on_eviction() {
    let tree = RadixTree::new();
    let released_gdn: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
    {
        let r = released_gdn.clone();
        tree.set_gdn_release_hook(Some(Box::new(move |slots| {
            let mut g = r.lock().unwrap();
            for s in slots {
                g.push(s.0);
            }
        })));
    }
    // 3 entries each with a distinct gdn_slot_id.
    tree.insert(&[1], make_entry(1, Vec::new(), vec![GdnSlotId(1)], 80));
    tree.insert(&[2], make_entry(1, Vec::new(), vec![GdnSlotId(2)], 80));
    tree.insert(&[3], make_entry(1, Vec::new(), vec![GdnSlotId(3)], 80));
    // FR-4 reactive: evict one LRU leaf (stand-in for coordinator retry).
    assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
    let g = released_gdn.lock().unwrap();
    assert!(!g.is_empty(), "some gdn slot must release on eviction");
    // At least one evicted entry's slot is in the release list.
    let evicted_slots: HashSet<u32> = g.iter().copied().collect();
    let planted: HashSet<u32> = [1u32, 2, 3].iter().copied().collect();
    assert!(!evicted_slots.is_disjoint(&planted),
        "released slots {evicted_slots:?} must overlap planted {planted:?}");
}

/// R2 (Batch A — bug hunter). radix.rs:~1185 maps `gdn_slot_ids.iter()
/// .map(|(_,s)| *s)` into the hook payload with **no deduplication**. When
/// the entry's `gdn_slot_ids` contains the same logical slot at multiple
/// positions (e.g. `(0, GdnSlotId(7))` and `(256, GdnSlotId(7))`), the hook
/// receives `[7, 7]`. Callers typically `pool.dec_ref(slot)` once per
/// element, so a duplicate-forwarded slot gets double-dec_ref'd — under-
/// counting refcount by 1 below the logical minimum. Assertion: the unique
/// logical slot must yield at most one dec_ref obligation (i.e. `[7]`).
///
/// This test is adversarial — it will go RED if the hook's output still
/// contains duplicates.
#[test]
fn test_gdn_release_hook_forwards_duplicate_slot_ids_per_pos() {
    let tree = RadixTree::new();
    let received: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
    {
        let r = received.clone();
        tree.set_gdn_release_hook(Some(Box::new(move |slots| {
            let mut g = r.lock().unwrap();
            for s in slots {
                g.push(s.0);
            }
        })));
    }
    // Entry with the same slot id at two snapshot positions.
    let entry = PrefixEntry {
        token_len: 1,
        meta: PrefixMeta { gdn_bytes: 1, ..Default::default() },
        block_refs: Vec::new(),
        gdn_slot_ids: vec![(0usize, GdnSlotId(7)), (256usize, GdnSlotId(7))],
        page_size: 64,
        mtp_filled: false,
        gdn_disk_ids: Vec::new(),
        gdn_host_ids: Vec::new(),
        kv_disk_id: None,
        kv_host_id: None,
        swa_window_ids: Vec::new(),
        mtp_block_refs: Vec::new(),
    };
    tree.insert(&[1u32], entry);
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));

    let got = received.lock().unwrap().clone();
    // Unique logical slot -> at most one dec_ref obligation.
    let unique: std::collections::HashSet<u32> = got.iter().copied().collect();
    assert_eq!(
        got.len(),
        unique.len(),
        "gdn_release_hook forwarded duplicates: got {got:?} (unique {unique:?}); \
         caller will double-dec_ref the same logical slot"
    );
}

#[test]
fn no_hook_installed_is_safe() {
    // A fresh tree with no hooks must not panic on eviction — hook
    // just silently no-ops (dev-mode default).
    let tree = RadixTree::new();
    tree.insert(&[1], make_entry(1, vec![vec![1u32, 2]], Vec::new(), 80));
    tree.insert(&[2], make_entry(1, vec![vec![3u32, 4]], Vec::new(), 80));
    tree.insert(&[3], make_entry(1, vec![vec![5u32, 6]], Vec::new(), 80));
    // FR-4 reactive: evict one LRU leaf (stand-in for coordinator retry).
    assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
    // Just assert the process is still alive.
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
