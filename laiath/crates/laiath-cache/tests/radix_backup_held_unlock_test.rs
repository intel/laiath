// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! A W2 backup (`request_backup_*`, Resident -> Backed entry swap) that runs
//! while a matcher holds the entry must not strand the matcher's hold on the
//! replacement entry. The matcher's `unlock` decrements the Arc it captured at
//! match time; a `ref_count` copied into the replacement was never released,
//! so the replacement stayed unevictable and a later same-path `insert`
//! deferred the old block release to a holder that does not exist (the refs
//! leaked). Task 12-23-prio-default-on N11: the cold t2 reference found 81 of
//! the 82 cached blocks still at ref 1 after their entry was evicted.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{DiskId, PrefixEntry, PrefixMeta, RadixTree, Tier, TokenId};

fn make_fa_entry(token_len: usize, blocks: Vec<BlockId>) -> PrefixEntry {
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

fn tree_with_hooks() -> (RadixTree, Arc<Mutex<Vec<BlockId>>>) {
    let tree = RadixTree::new();
    let released = Arc::new(Mutex::new(Vec::<BlockId>::new()));
    let rb = released.clone();
    tree.set_block_release_hook(Some(Box::new(move |ids: &HashSet<BlockId>, _mtp| {
        rb.lock().unwrap().extend(ids.iter().copied());
    })));
    tree.set_gdn_release_hook(Some(Box::new(|_slots| {})));
    let next = Arc::new(Mutex::new(0u64));
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        let mut n = next.lock().unwrap();
        *n += 1;
        Some(DiskId(*n))
    })));
    tree.set_disk_release_hook(Some(Box::new(|_ids| {})));
    (tree, released)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn backup_while_held_leaves_no_stranded_hold() {
    let (tree, released) = tree_with_hooks();
    let p: Vec<TokenId> = vec![7, 7, 7];
    tree.insert(&p, make_fa_entry(3, vec![10, 11]));

    // The request's admission match holds the entry; the decode-loop backup
    // swaps a Backed replacement in while the hold is live.
    let held = tree.match_prefix_and_lock(&p);
    assert!(tree.request_backup_forced(&p), "forced backup must succeed");
    tree.unlock(&held);

    // Only this probe may hold the installed (Backed) entry now.
    let probe = tree.match_prefix_and_lock(&p);
    let e = probe.entry.as_ref().expect("entry");
    assert_eq!(e.meta.tier, Tier::Backed);
    assert_eq!(
        e.meta.ref_count.load(std::sync::atomic::Ordering::Relaxed),
        1,
        "the finished matcher's hold must not survive on the replacement entry",
    );
    tree.unlock(&probe);

    // Same-path re-finalize (the AR reference's publish): the old entry's
    // blocks are released inline, not deferred to a holder that never comes.
    tree.insert(&p, make_fa_entry(3, vec![10, 11]));
    let mut got = released.lock().unwrap().clone();
    got.sort_unstable();
    assert_eq!(got, vec![10, 11], "old entry's block refs must be released by the overwrite");
}

mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
