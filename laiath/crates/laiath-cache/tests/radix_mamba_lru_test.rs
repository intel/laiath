// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Task 1 (offload Phase 0a) acceptance tests for the independent `mamba_lru`
//! GDN-eviction chain. Anchors: pool-redesign §2.1/§5.3/§5.5, prd checkpoints
//! A-V3 (chain routing, O(1) head), A-V4 (INV-SYNC), A-V5 (split no-op, D-2),
//! A-V7 (dangling cap). See design-code-deltas.md D-1..D-6.

use std::sync::{Arc, Mutex};

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree, ResourceKind, TokenId};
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

fn make_entry_kv_only(token_len: usize, blocks: Vec<BlockId>) -> PrefixEntry {
    make_entry_mixed(token_len, blocks, Vec::new())
}

/// Install a GDN release hook that records released slot ids (so eviction
/// actually frees, mirroring production wiring).
fn record_gdn_hook(tree: &RadixTree) -> Arc<Mutex<Vec<GdnSlotId>>> {
    let released = Arc::new(Mutex::new(Vec::new()));
    let r2 = released.clone();
    tree.set_gdn_release_hook(Some(Box::new(move |ids| {
        r2.lock().unwrap().extend_from_slice(ids);
    })));
    released
}

// ===== A-V4: INV-SYNC — in_mamba_lru membership tracks gdn_slot_ids =====

/// A node inserted WITH gdn slots joins the chain; a KV-only node does not.
#[test]
fn av4_insert_links_only_gdn_nodes() {
    let tree = RadixTree::new();
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_kv_only(4, vec![10]));
    assert_eq!(tree.mamba_lru_len(), 0, "KV-only node must not join mamba_lru");

    tree.insert(&[5u32, 6, 7, 8][..], make_entry_mixed(4, vec![20], vec![(0, GdnSlotId(1))]));
    assert_eq!(tree.mamba_lru_len(), 1, "GDN node must join mamba_lru");
}

/// Insert-overwrite re-syncs membership: KV-only→GDN links, GDN→KV-only detaches.
#[test]
fn av4_overwrite_resyncs_membership() {
    let tree = RadixTree::new();
    let _h = record_gdn_hook(&tree);
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_kv_only(4, vec![10]));
    assert_eq!(tree.mamba_lru_len(), 0);

    // Overwrite with a GDN-bearing entry → links.
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_mixed(4, vec![10], vec![(0, GdnSlotId(2))]));
    assert_eq!(tree.mamba_lru_len(), 1, "overwrite KV→GDN must link");

    // Overwrite back to KV-only → detaches.
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_kv_only(4, vec![10]));
    assert_eq!(tree.mamba_lru_len(), 0, "overwrite GDN→KV must detach");
}

// ===== A-V3: GDN eviction routes through the chain head (O(1)) =====

/// `evict_one_lru(GdnSlots)` removes the COLDEST chain node (head) and frees
/// its slot. Insert order = LRU order; the first-inserted (coldest) goes first.
#[test]
fn av3_gdn_evict_pops_coldest_chain_head() {
    let tree = RadixTree::new();
    let released = record_gdn_hook(&tree);

    // Three GDN leaves, distinct prefixes. Insert order a, b, c → a coldest.
    tree.insert(&[1u32, 1][..], make_entry_mixed(2, vec![10], vec![(0, GdnSlotId(100))]));
    tree.insert(&[2u32, 2][..], make_entry_mixed(2, vec![20], vec![(0, GdnSlotId(200))]));
    tree.insert(&[3u32, 3][..], make_entry_mixed(2, vec![30], vec![(0, GdnSlotId(300))]));
    assert_eq!(tree.mamba_lru_len(), 3);

    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
    // Coldest (slot 100) evicted first.
    assert_eq!(released.lock().unwrap().as_slice(), &[GdnSlotId(100)]);
    assert_eq!(tree.mamba_lru_len(), 2, "chain shrinks by one on evict");
}

/// A match-hit touches the node to the tail, changing eviction order: after
/// touching the coldest, the NEXT-coldest is evicted instead.
#[test]
fn av3_match_touch_reorders_eviction() {
    let tree = RadixTree::new();
    let released = record_gdn_hook(&tree);
    tree.insert(&[1u32, 1][..], make_entry_mixed(2, vec![10], vec![(0, GdnSlotId(100))]));
    tree.insert(&[2u32, 2][..], make_entry_mixed(2, vec![20], vec![(0, GdnSlotId(200))]));

    // Touch the coldest (slot 100) via a match → moves it to tail.
    let r = tree.match_prefix_and_lock(&[1, 1]);
    tree.unlock(&r);

    // Now slot 200 is coldest and evicted first.
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
    assert_eq!(released.lock().unwrap().as_slice(), &[GdnSlotId(200)]);
}

/// GDN eviction returns false (no spin) when the chain is empty.
#[test]
fn av3_gdn_evict_empty_chain_returns_false() {
    let tree = RadixTree::new();
    let _h = record_gdn_hook(&tree);
    tree.insert(&[1u32, 2][..], make_entry_kv_only(2, vec![10])); // KV-only, not in chain
    assert!(!tree.evict_one_lru(ResourceKind::GdnSlots));
}

// ===== A-V5: split is a no-op for mamba_lru (D-2) =====

/// Splitting a GDN-bearing node must NOT change chain membership/length: the
/// entry (and its slots) stays on the suffix child (same Arc identity); the
/// new mid-node is a tombstone never linked. No "migration" occurs.
#[test]
fn av5_split_is_noop_for_mamba_lru() {
    let tree = RadixTree::new();
    let _h = record_gdn_hook(&tree);
    // One GDN leaf at [1,2,3,4].
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_mixed(4, vec![10], vec![(0, GdnSlotId(50))]));
    assert_eq!(tree.mamba_lru_len(), 1);

    // Insert a divergent sibling [1,2,5,6] → forces a split at [1,2].
    tree.insert(&[1u32, 2, 5, 6][..], make_entry_mixed(4, vec![20], vec![(0, GdnSlotId(60))]));

    // Both GDN leaves are in the chain; the mid-node tombstone is NOT.
    // Chain length = 2 (the two leaves), proving no spurious link/migration.
    assert_eq!(tree.mamba_lru_len(), 2, "split must not add/migrate chain entries");

    // Eviction still works on both; coldest (slot 50) first.
    let released = record_gdn_hook(&tree);
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
    assert_eq!(released.lock().unwrap().as_slice(), &[GdnSlotId(50)]);
}

// ===== A-V7: dangling reaped, chain stays authoritative after removes =====

/// After leaves are removed via eviction, the chain length reflects only live
/// GDN nodes (no leaked danglers within the scan budget).
#[test]
fn av7_chain_len_tracks_live_gdn_nodes_after_evictions() {
    let tree = RadixTree::new();
    let _h = record_gdn_hook(&tree);
    for i in 0..10u32 {
        tree.insert(&[i, i + 100][..], make_entry_mixed(2, vec![i], vec![(0, GdnSlotId(i))]));
    }
    assert_eq!(tree.mamba_lru_len(), 10);

    // Evict 4 → chain shrinks to 6 live.
    for _ in 0..4 {
        assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
    }
    let after = tree.mamba_lru_len();
    assert_eq!(after, 6, "chain length must track live GDN nodes (got {after})");

    // Sweep is a no-op now (no danglers) — proves no leak.
    assert_eq!(tree.mamba_lru_sweep(), 0, "no dangling entries expected");
}

/// Mixed FA + GDN pressure: FaBlocks eviction (leaf scan, unchanged path) and
/// GdnSlots eviction (chain) coexist; the GDN chain stays consistent when a
/// leaf is removed by FA pressure (its chain membership is detached).
#[test]
fn av7_fa_eviction_detaches_gdn_chain_membership() {
    let tree = RadixTree::new();
    let released = record_gdn_hook(&tree);
    // Two GDN+KV leaves.
    tree.insert(&[1u32, 1][..], make_entry_mixed(2, vec![10], vec![(0, GdnSlotId(100))]));
    tree.insert(&[2u32, 2][..], make_entry_mixed(2, vec![20], vec![(0, GdnSlotId(200))]));
    assert_eq!(tree.mamba_lru_len(), 2);

    // Evict via FA pressure (leaf removal, not the chain path). The removed
    // leaf must also leave the GDN chain (INV-SYNC mount #4).
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
    assert_eq!(tree.mamba_lru_len(), 1, "FA-evicted leaf must detach from GDN chain");
    // Its GDN slot was released by the leaf-removal hook.
    assert_eq!(released.lock().unwrap().len(), 1);
    let _ = TokenId::default();
}

// ===== A-V4: INV-SYNC whole-tree invariant survives every mutation path =====

/// Drive insert / match-touch / strip / split / remove / reclaim and assert
/// `verify_inv_sync()` holds after EACH step (pool-redesign §5.5, prd A-V4).
#[test]
fn av4_inv_sync_holds_across_all_mutation_paths() {
    let tree = RadixTree::new();
    let _h = record_gdn_hook(&tree);
    let ok = |t: &RadixTree, label: &str| {
        t.verify_inv_sync()
            .unwrap_or_else(|e| panic!("INV-SYNC broken after {label}: {e}"));
    };

    // insert (new leaf, with + without GDN)
    tree.insert(&[1u32, 2, 3, 4][..], make_entry_mixed(4, vec![10], vec![(0, GdnSlotId(1))]));
    ok(&tree, "insert-gdn-leaf");
    tree.insert(&[9u32, 9][..], make_entry_kv_only(2, vec![90]));
    ok(&tree, "insert-kv-only-leaf");

    // split (insert divergent sibling forces a split at a shared prefix)
    tree.insert(&[1u32, 2, 5, 6][..], make_entry_mixed(4, vec![20], vec![(0, GdnSlotId(2))]));
    ok(&tree, "split");

    // match-touch (hit moves the matched GDN node to chain tail)
    let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
    tree.unlock(&r);
    ok(&tree, "match-touch");

    // insert-overwrite GDN→KV-only (detaches) and KV-only→GDN (links)
    tree.insert(&[9u32, 9][..], make_entry_mixed(2, vec![90], vec![(0, GdnSlotId(3))]));
    ok(&tree, "overwrite-kv-to-gdn");
    tree.insert(&[9u32, 9][..], make_entry_kv_only(2, vec![90]));
    ok(&tree, "overwrite-gdn-to-kv");

    // strip (internal-node GDN strip via GdnSlots pressure) + remove (leaf)
    // Evict until the chain drains; INV-SYNC must hold at every step.
    let mut guard = 0;
    while tree.evict_one_lru(ResourceKind::GdnSlots) {
        ok(&tree, "evict-step");
        guard += 1;
        assert!(guard < 100, "eviction did not terminate");
    }
    ok(&tree, "post-drain");
    // Drain FA leaves too (triggers remove_leaf + reclaim_empty_tombstones).
    while tree.evict_one_lru(ResourceKind::AnyEvictable) {
        ok(&tree, "fa-evict-step");
        guard += 1;
        assert!(guard < 200, "fa eviction did not terminate");
    }
    ok(&tree, "final");
}

// ===== A-V8: INV-ORDER — concurrent eviction of adjacent chain nodes =====

/// D-5 lock architecture: the chain lives behind a single Mutex, links never
/// require locking neighbour nodes. Hammer the tree from multiple threads
/// (inserts + GDN-pressure evictions + matches) and assert no deadlock, no
/// lock_ref violation, and INV-SYNC intact at the end (prd A-V8).
#[test]
fn av8_concurrent_evict_adjacent_nodes_no_deadlock() {
    // Repeat the storm so CI re-exercises the (scheduling-dependent) ABA +
    // raced-strip race windows — a single run can pass on a lucky schedule.
    for _round in 0..5 {
        av8_one_storm();
    }
}

fn av8_one_storm() {
    use std::sync::Arc;
    use std::thread;

    let tree = Arc::new(RadixTree::new());
    let released = Arc::new(Mutex::new(Vec::<GdnSlotId>::new()));
    {
        let r2 = released.clone();
        tree.set_gdn_release_hook(Some(Box::new(move |ids| {
            r2.lock().unwrap().extend_from_slice(ids);
        })));
    }

    // Seed adjacent GDN nodes sharing a prefix so the chain has neighbours
    // that different threads will race to evict.
    for i in 0..40u32 {
        tree.insert(
            &[7u32, i][..],
            make_entry_mixed(2, vec![i], vec![(0, GdnSlotId(1000 + i))]),
        );
    }

    let mut handles = Vec::new();
    // Writer threads: keep inserting fresh GDN nodes.
    for t in 0..2u32 {
        let tree = tree.clone();
        handles.push(thread::spawn(move || {
            for i in 0..60u32 {
                let k = 100 + t * 1000 + i;
                tree.insert(
                    &[7u32, k][..],
                    make_entry_mixed(2, vec![k], vec![(0, GdnSlotId(5000 + k))]),
                );
            }
        }));
    }
    // Evictor threads: hammer GDN-pressure eviction (chain-head pops).
    for _ in 0..2 {
        let tree = tree.clone();
        handles.push(thread::spawn(move || {
            for _ in 0..200 {
                let _ = tree.evict_one_lru(ResourceKind::GdnSlots);
            }
        }));
    }
    // Reader thread: match-touch (moves nodes to tail concurrently).
    {
        let tree = tree.clone();
        handles.push(thread::spawn(move || {
            for i in 0..100u32 {
                let r = tree.match_prefix_and_lock(&[7u32, i % 40]);
                tree.unlock(&r);
            }
        }));
    }

    for h in handles {
        assert!(h.join().is_ok(), "joined thread panicked");
    }

    // No lock_ref violations (structurally-zero counter, §5.2 / metric #10).
    assert_eq!(
        tree.lock_ref_violations(),
        0,
        "lock_ref eviction invariant violated under concurrency"
    );
    // INV-SYNC intact after the storm.
    tree.verify_inv_sync()
        .expect("INV-SYNC broken after concurrent storm");
}

// ===== D4: bounded-window GDN priority sampling =====

/// At the shipped default (W=1), eviction must be byte-identical to the old
/// head-of-chain-only pick (D9 neutrality).
#[test]
fn d4_window_w1_evicts_chain_head_unchanged() {
    let tree = RadixTree::new();
    let released = record_gdn_hook(&tree);

    tree.insert(&[11u32, 11][..], make_entry_mixed(2, vec![10], vec![(0, GdnSlotId(100))]));
    tree.insert(&[12u32, 12][..], make_entry_mixed(2, vec![20], vec![(0, GdnSlotId(200))]));
    tree.insert(&[13u32, 13][..], make_entry_mixed(2, vec![30], vec![(0, GdnSlotId(300))]));
    assert_eq!(tree.mamba_lru_len(), 3);

    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
    // Coldest (slot 100, chain head) evicted first — unchanged behavior.
    assert_eq!(released.lock().unwrap().as_slice(), &[GdnSlotId(100)]);
    assert_eq!(tree.mamba_lru_len(), 2, "chain shrinks by one on evict");
}

/// With W=2, a lower-priority second-in-window candidate is evicted instead
/// of a PRIO_HIGH chain head — proving the window actually changes the
/// outcome. At the default W=1 there would be only one in-window candidate
/// (the head), so the head would always be picked regardless of priority;
/// here the tie is broken by the lowest `priority` among the two in-window
/// candidates.
#[test]
fn d4_window_w2_prefers_lower_priority_bucket_in_window() {
    let mut tree = RadixTree::new();
    tree.set_gdn_sample_window_for_test(2);
    let released = record_gdn_hook(&tree);

    // Head: raised to PRIO_HIGH via acquire_session_ref. Second: default
    // PRIO_NORMAL.
    tree.insert(&[21u32, 21][..], make_entry_mixed(2, vec![10], vec![(0, GdnSlotId(100))]));
    assert!(tree.acquire_session_ref(&[21u32, 21], PrefixMeta::PRIO_HIGH));
    tree.insert(&[22u32, 22][..], make_entry_mixed(2, vec![20], vec![(0, GdnSlotId(200))]));
    assert_eq!(tree.mamba_lru_len(), 2);

    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
    // The lower-priority second node (slot 200) is evicted, NOT the
    // PRIO_HIGH head (slot 100).
    assert_eq!(released.lock().unwrap().as_slice(), &[GdnSlotId(200)]);
    assert_eq!(tree.mamba_lru_len(), 1, "only the selected in-window candidate is evicted");
}

/// A window larger than 1, with every in-window candidate locked
/// (`is_evictable() == false`), must still terminate via the independent
/// `cap` retry bound — `gdn_sample_window` does not extend it.
#[test]
fn d4_window_does_not_extend_the_retry_cap() {
    let mut tree = RadixTree::new();
    tree.set_gdn_sample_window_for_test(4);
    let _h = record_gdn_hook(&tree);

    // 4 distinct-prefix GDN leaves, each held locked via an active
    // (never-unlocked) `match_prefix_and_lock` so `is_evictable()` is false
    // for every in-window candidate every round.
    let mut locks = Vec::new();
    for i in 0..4u32 {
        let toks = [100 + i, 200 + i];
        tree.insert(&toks[..], make_entry_mixed(2, vec![i], vec![(0, GdnSlotId(900 + i))]));
        locks.push(tree.match_prefix_and_lock(&toks));
    }
    assert_eq!(tree.mamba_lru_len(), 4);

    // Must return false (no evictable candidate found) and terminate —
    // proving `cap` (the #494 regression backstop) bounds the retry loop
    // independently of `gdn_sample_window`.
    assert!(!tree.evict_one_lru(ResourceKind::GdnSlots));
    // `MatchResult` is NOT RAII — `lock_ref` is only decremented by an
    // explicit `tree.unlock(&result)`, which this test deliberately never
    // calls, so every node stays locked across the assertion above. Holding
    // the vec just keeps the matched-path `Arc`s (and thus the nodes)
    // alive; verified load-bearing by probe (adding `tree.unlock` here makes
    // the assertion flip to an eviction success).
    drop(locks);
}

/// R6: non-selected in-window evictable candidates must be left COMPLETELY
/// untouched (chain order unperturbed) — a 3-node discriminator. The
/// existing `d4_window_w2_...` test only has 2 nodes, so the survivor's
/// *position* is unobservable after the first eviction (a buggy
/// implementation that moved every non-winner to the tail would still pass
/// there, since there's only one non-winner). Here a 3rd node (`tail`,
/// deliberately outside round 1's W=2 window) makes an incorrect move of
/// the in-window non-winner (`head`) observable in round 2's tie-break.
#[test]
fn d4_window_survivor_position_unperturbed_across_rounds() {
    let mut tree = RadixTree::new();
    tree.set_gdn_sample_window_for_test(2);
    let released = record_gdn_hook(&tree);

    // Chain head→tail order after inserts: head, middle, tail.
    tree.insert(&[31u32, 31][..], make_entry_mixed(2, vec![10], vec![(0, GdnSlotId(100))]));
    assert!(tree.acquire_session_ref(&[31u32, 31], PrefixMeta::PRIO_HIGH)); // head
    tree.insert(&[32u32, 32][..], make_entry_mixed(2, vec![20], vec![(0, GdnSlotId(200))])); // middle: PRIO_NORMAL
    tree.insert(&[33u32, 33][..], make_entry_mixed(2, vec![30], vec![(0, GdnSlotId(300))]));
    assert!(tree.acquire_session_ref(&[33u32, 33], PrefixMeta::PRIO_HIGH)); // tail
    assert_eq!(tree.mamba_lru_len(), 3);

    // Round 1: window = {head, middle} (W=2, `tail` is outside the window).
    // `middle` (PRIO_NORMAL, lowest in-window) is the winner and is evicted.
    // `head` is the in-window NON-winner and must be left untouched (no
    // move_to_tail) — GDN has no priority-immunity veto, only within-window
    // ordering, so being PRIO_HIGH does not protect it from a future round.
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
    assert_eq!(released.lock().unwrap().as_slice(), &[GdnSlotId(200)]);
    assert_eq!(tree.mamba_lru_len(), 2);

    // Round 2: chain should now be {head, tail} in that order, both
    // PRIO_HIGH — a genuine tie broken by "first encountered / head-most
    // wins". If `head` had been silently moved to the tail in round 1 (the
    // bug this test guards against), the chain order would instead be
    // {tail, head} and this round would evict `tail` first. Correct
    // (untouched) behavior evicts `head`.
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
    assert_eq!(
        released.lock().unwrap().as_slice(),
        &[GdnSlotId(200), GdnSlotId(100)],
        "head must win the tie — chain order must be unperturbed by round 1"
    );
    assert_eq!(tree.mamba_lru_len(), 1);

    // Round 3: only `tail` remains — confirms it was never silently touched
    // or evicted out of its original order.
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
    assert_eq!(
        released.lock().unwrap().as_slice(),
        &[GdnSlotId(200), GdnSlotId(100), GdnSlotId(300)]
    );
    assert_eq!(tree.mamba_lru_len(), 0);
}

// ===== B-V1: single-session per-chunk publish keeps GDN bounded =====

/// Simulate single-session per-chunk publish (Phase 0b unified path): a growing
/// prefix is published every "chunk", each publish carrying a GDN snapshot at
/// the chunk boundary. With a bounded GDN pool, the independent mamba_lru must
/// evict cold snapshots so live GDN occupancy stays ≤ pool capacity — the
/// regression Phase 0b targets (old T-07 latch existed because intermediate
/// entries pinned GDN slots on internal nodes and exhausted the pool).
///
/// prd B-V1: "GDN pool not pinned by internal nodes; occupancy ≤ 16 - max_concurrent".
/// Here max_concurrent=1 (single session), pool cap = 16 → bound = 15.
#[test]
fn bv1_single_session_per_chunk_publish_bounds_gdn() {
    const POOL_CAP: usize = 16;
    const MAX_CONCURRENT: usize = 1;
    const BOUND: usize = POOL_CAP - MAX_CONCURRENT; // 15

    let tree = RadixTree::new();
    // Hook that simulates the engine returning a GDN slot to a 16-slot pool:
    // we model the pool by capping mamba_lru occupancy via eviction below.
    let _h = record_gdn_hook(&tree);

    // 64 chunks of a single growing single-session prefix. Each chunk publishes
    // tokens[0..(i+1)*4] with a fresh GDN snapshot pinned at the chunk end.
    // These intermediate entries share a prefix → node-merge, so they stack on
    // the SAME path (internal nodes gain GDN slots) — exactly the old livelock
    // setup. The mamba_lru must keep the live set bounded.
    let mut slot_id = 0u32;
    for chunk in 0..64usize {
        let prefix_len = (chunk + 1) * 4;
        let toks: Vec<TokenId> = (0..prefix_len as u32).collect();
        // Before each publish, keep BOUND slots free for cache snapshots —
        // the remaining MAX_CONCURRENT slots are reserved for live working
        // state (not modelled here). This mirrors GdnStatePool::alloc_with_evict
        // driving evict_one_lru(GdnSlots) once the cache region fills.
        while tree.mamba_lru_len() >= BOUND {
            assert!(
                tree.evict_one_lru(ResourceKind::GdnSlots),
                "pool full but eviction made no progress (livelock!) at chunk {chunk}"
            );
        }
        slot_id += 1;
        tree.insert(
            &toks,
            make_entry_mixed(prefix_len, vec![chunk as BlockId], vec![(prefix_len, GdnSlotId(slot_id))]),
        );
        // INV-SYNC must hold after every publish.
        tree.verify_inv_sync()
            .unwrap_or_else(|e| panic!("INV-SYNC broken at chunk {chunk}: {e}"));
    }

    // The key assertion: live GDN occupancy is bounded — the pool is NOT pinned
    // full by internal-node snapshots (which is what the old T-07 latch feared).
    let occ = tree.mamba_lru_len();
    assert!(
        occ <= BOUND,
        "single-session per-chunk publish left GDN occupancy {occ} > bound {BOUND} \
         (pool pinned by internal nodes — Phase 0b regression)"
    );

    // And eviction can still drain to empty (no permanently-pinned internal slot).
    let mut guard = 0;
    while tree.evict_one_lru(ResourceKind::GdnSlots) {
        guard += 1;
        assert!(guard < 100, "GDN eviction did not terminate (livelock)");
    }
    assert_eq!(tree.mamba_lru_len(), 0, "GDN chain must drain fully — no pinned slot");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
