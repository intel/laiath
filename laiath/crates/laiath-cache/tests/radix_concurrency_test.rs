// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Radix concurrency tests (spec radix-attention.md §lock-free reads,
//! ~L950). `match_prefix_and_lock` uses `RwLock` at the node level but
//! is advertised as contention-free under concurrent readers touching
//! the same prefix.

use std::sync::Arc;
use std::time::{Duration, Instant};

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree};

fn make_entry(token_len: usize, blocks: Vec<BlockId>) -> PrefixEntry {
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

/// B1 (spec radix-attention.md:950). 10 threads hammer the same prefix
/// with `match_prefix_and_lock`; every match must succeed, all unlocks
/// balance, no panic / deadlock, and the whole test completes within 5s.
#[test]
fn test_concurrent_match_prefix_no_contention() {
    let tree = Arc::new(RadixTree::new());
    tree.insert(&[1u32, 2, 3, 4][..], make_entry(4, vec![100, 101, 102, 103]));

    const THREADS: usize = 10;
    const ITERS_PER_THREAD: usize = 1000;
    let start = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..THREADS {
        let tree_c = Arc::clone(&tree);
        handles.push(std::thread::spawn(move || {
            for _ in 0..ITERS_PER_THREAD {
                let r = tree_c.match_prefix_and_lock(&[1, 2, 3, 4]);
                assert!(r.entry.is_some(), "match must succeed");
                tree_c.unlock(&r);
            }
        }));
    }
    for h in handles {
        assert!(h.join().is_ok(), "joined thread panicked");
    }
    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_secs(5),
        "took {elapsed:?}; regression in lock-path contention?"
    );
    // After all threads finish, the entry's ref_count must be 0 (every
    // match was paired with unlock).
    let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
    let rc_after_final_match = r.entry.as_ref().unwrap()
        .meta.ref_count.load(std::sync::atomic::Ordering::Relaxed);
    // This single match incremented rc to 1.
    assert_eq!(rc_after_final_match, 1,
        "all concurrent matches balanced; only this match's +1 remains");
    tree.unlock(&r);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
