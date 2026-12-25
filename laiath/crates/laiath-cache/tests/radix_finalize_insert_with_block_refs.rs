// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Phase 2.6-d — finalize-side radix insert with real BlockId refs.
//!
//! Verifies the contract the engine driver (`state.rs::finalize`) relies
//! on:
//!
//!   1. After a session runs under Paged, the finalize path calls
//!      `BlockPool::inc_ref` on every BlockId in `fa_block_tables`, then
//!      builds a `PrefixEntry` with the SAME BlockId sequences and
//!      inserts it. The entry's `ref_count` starts at 0 (its refcount
//!      ownership is the per-block inc_ref we just made, not a
//!      tree-level counter).
//!
//!   2. A subsequent `match_prefix_and_lock` on the same token sequence
//!      returns a `MatchResult` with `entry = Some(_)`, exposing the
//!      populated `block_refs` — proving the radix index is observable
//!      end-to-end and not a skeleton.
//!
//!   3. When eviction runs under budget pressure, the block_release_hook
//!      receives the deduped BlockIds that were in the entry (i.e. the
//!      inc_ref from step 1 is released). That matches pool bookkeeping:
//!      the session's original alloc_n produced refcount=1, finalize's
//!      inc_ref made it 2, eviction's release brings it back to 1, and
//!      the session drop eventually zeroes it.
//!
//! Under LAIATH_RADIX_CACHE=0 this code path isn't reached (finalize
//! skips the whole block when `slot.radix_match` is None), so this test
//! is only meaningful as a Paged-backend regression gate. That's fine —
//! the hooks and the RadixTree are both pure data structures and don't
//! depend on GPU / SYCL. Runs on any host.

use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use laiath_cache::memory::{BlockId, BlockPool};
use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree, TokenId};

fn install_release_counter(rt: &RadixTree) -> Arc<Mutex<Vec<BlockId>>> {
    let seen: Arc<Mutex<Vec<BlockId>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_hook = Arc::clone(&seen);
    rt.set_block_release_hook(Some(Box::new(move |ids: &HashSet<BlockId>, _mtp_filled: bool| {
        seen_hook.lock().unwrap().extend(ids.iter().copied());
    })));
    seen
}

#[test]
fn finalize_insert_exposes_real_block_refs() {
    // Arrange: a 64 KB pool with 8 blocks × 8 KB each.
    let mut pool = BlockPool::with_blocks(8, 8 * 1024, 64);

    // 2 FA layers × 2 blocks per layer = 4 alloc. Simulates an 80-token
    // prompt on a page_size=64 pool (ceil(80/64) = 2 blocks per layer).
    let layer_a = pool.alloc_n(2).expect("alloc FA[0]");
    let layer_b = pool.alloc_n(2).expect("alloc FA[1]");
    let block_refs = vec![layer_a.clone(), layer_b.clone()];

    // 2.6-d inc_ref transfer: each BlockId in the entry gets +1 refcount.
    for tbl in &block_refs {
        for &bid in tbl {
            pool.inc_ref(bid).expect("inc_ref");
        }
    }

    // Build and insert the entry.
    let rt = RadixTree::new();
    let tokens: Vec<TokenId> = (0..80).map(|i| i as TokenId).collect();
    let entry = PrefixEntry {
        token_len: 80,
        meta: PrefixMeta {
            kv_bytes: 2 * 2 * 64 * 2048 * 2, // 2 layers × (K+V) × pagesize × kv_stride × bf16
            ..Default::default()
        },
        block_refs: block_refs.clone(),
        gdn_slot_ids: Vec::new(),
        page_size: 64,
        // Phase 2.7-a: pre-MTP fixture, AR-only finalize path.
        mtp_filled: false,
        gdn_disk_ids: Vec::new(),
        gdn_host_ids: Vec::new(),
        kv_disk_id: None,
        kv_host_id: None,
        swa_window_ids: Vec::new(),
        mtp_block_refs: Vec::new(),
    };
    rt.insert(&tokens, entry);

    // Act: a subsequent matcher on the same tokens must see the entry
    // with populated block_refs.
    let result = rt.match_prefix_and_lock(&tokens);
    assert!(result.entry.is_some(), "P2.6-d insert must be observable");
    let hit_entry = result.entry.as_ref().unwrap();
    assert_eq!(hit_entry.token_len, 80);
    assert_eq!(hit_entry.block_refs.len(), 2, "2 FA layers");
    assert_eq!(hit_entry.block_refs[0], layer_a);
    assert_eq!(hit_entry.block_refs[1], layer_b);
    assert_eq!(hit_entry.page_size, 64);
    // aligned_matched_len = floor(matched_len / page_size) * page_size.
    // matched_len = 80 (full prefix), page_size = 64 → aligned = 64.
    // matched_blocks covers only the fully-aligned prefix (1 block per
    // layer) even though block_refs has 2 per layer.
    assert_eq!(
        result.aligned_matched_len, 64,
        "aligned_matched_len = floor(80/64)*64"
    );
    assert_eq!(result.matched_len, 80, "full-token-prefix matched");
    rt.unlock(&result);
}

#[test]
fn finalize_insert_release_hook_receives_block_refs_on_eviction() {
    // FR-4 reactive model: construct tree, insert two entries, call
    // `evict_one_lru(FaBlocks)` once. The hook must receive one
    // entry's ids.
    let rt = RadixTree::new();
    let seen = install_release_counter(&rt);

    // Insert two entries with distinct prefixes each with their own
    // BlockIds. Budget (kv_bytes sum) > 200 forces eviction of the
    // oldest once the second one goes in.
    let entry_a = PrefixEntry {
        token_len: 64,
        meta: PrefixMeta { kv_bytes: 150, ..Default::default() },
        block_refs: vec![vec![10, 11], vec![20, 21]],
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
    let entry_b = PrefixEntry {
        token_len: 64,
        meta: PrefixMeta { kv_bytes: 150, ..Default::default() },
        block_refs: vec![vec![30, 31], vec![40, 41]],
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

    let toks_a: Vec<TokenId> = (0..64).map(|i| i as TokenId).collect();
    let toks_b: Vec<TokenId> = (0..64).map(|i| (1000 + i) as TokenId).collect();
    rt.insert(&toks_a, entry_a);
    rt.insert(&toks_b, entry_b);

    // Force one eviction via the FR-4 reactive API.
    assert!(rt.evict_one_lru(laiath_cache::radix::ResourceKind::FaBlocks));

    // The release hook should have seen the BlockIds of one of the
    // entries — whichever was oldest. Because both are distinct, the
    // union of seen IDs must be a strict subset of {10,11,20,21,30,31,40,41}
    // and match either entry_a's or entry_b's ids (not both).
    let seen_set: HashSet<BlockId> = seen.lock().unwrap().iter().copied().collect();
    let a_set: HashSet<BlockId> = [10, 11, 20, 21].iter().copied().collect();
    let b_set: HashSet<BlockId> = [30, 31, 40, 41].iter().copied().collect();
    assert!(
        seen_set == a_set || seen_set == b_set,
        "release hook saw {seen_set:?}; expected either {a_set:?} or {b_set:?}",
    );
}

#[test]
fn finalize_insert_bumps_refcount_as_expected() {
    // Arrange: single block pool, refcount starts at 1 after alloc, +1
    // after inc_ref. After free() it drops back to 1. After one more
    // free it goes to 0 and the block becomes available again.
    let mut pool = BlockPool::with_blocks(4, 8 * 1024, 64);
    let ids = pool.alloc_n(1).expect("alloc_n");
    assert_eq!(pool.free_count(), 3, "1 of 4 blocks in use");
    let bid = ids[0];

    pool.inc_ref(bid).expect("inc_ref should succeed on in-use block");
    // After inc_ref, refcount = 2. First free drops to 1 (no physical
    // release).
    pool.free(bid).expect("first free");
    assert_eq!(pool.free_count(), 3, "block still held after first free");
    // Second free drops to 0 → block returned to freelist tail.
    pool.free(bid).expect("second free");
    assert_eq!(pool.free_count(), 4, "block released after matching frees");
    // Freelist is FIFO (pop_front / push_back). After alloc of id=0 and
    // then two frees of id=0, the queue is [1,2,3,0]. So the next alloc_n(4)
    // ends with our originally-freed id at the end.
    let reuse = pool.alloc_n(4).expect("realloc");
    assert_eq!(
        *reuse.last().unwrap(),
        bid,
        "freed id reappears at tail of FIFO"
    );
    let _ = Ordering::SeqCst;
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
