// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Publish-at-prefill-end lifecycle tests (WP2, V02). A radix entry published
//! mid-flight (before finalize) must be released exactly once by the later
//! same-path insert (even with readers / splits in between), survive a cancel
//! as a self-owned entry, and never steal the session's own slot refs.
//!
//! The pool is modelled as a refcount ledger driven by the release hooks. The
//! user shape is 25519 tokens, page 64, 399 blocks, 3 GDN snapshots.

use crate::memory::BlockId;
use crate::radix::{PrefixEntry, PrefixMeta, RadixTree, ResourceKind, TokenId};
use crate::GdnSlotId;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const TOKENS: usize = 25519;
const BLOCKS: u32 = 399;
const SNAPS: [(usize, u32); 3] = [(7168, 0), (24576, 1), (25088, 2)];

#[derive(Default)]
struct Ledger {
    blocks: HashMap<u32, i64>,
    gdn: HashMap<u32, i64>,
    block_releases: HashMap<u32, u32>,
    gdn_releases: HashMap<u32, u32>,
}

type L = Arc<Mutex<Ledger>>;

fn new_tree() -> (RadixTree, L) {
    let tree = RadixTree::new();
    let l: L = Arc::new(Mutex::new(Ledger::default()));
    let lb = l.clone();
    tree.set_block_release_hook(Some(Box::new(move |ids, _mtp| {
        let mut g = lb.lock().unwrap();
        for id in ids {
            *g.blocks.entry(*id).or_default() -= 1;
            *g.block_releases.entry(*id).or_default() += 1;
        }
    })));
    let lg = l.clone();
    tree.set_gdn_release_hook(Some(Box::new(move |ids| {
        let mut g = lg.lock().unwrap();
        for id in ids {
            *g.gdn.entry(id.0).or_default() -= 1;
            *g.gdn_releases.entry(id.0).or_default() += 1;
        }
    })));
    (tree, l)
}

fn path(len: usize) -> Vec<TokenId> {
    (0..len as u32).map(|i| i + 1).collect()
}

fn blocks(base: u32, n: u32) -> Vec<BlockId> {
    (base..base + n).collect()
}

fn snaps(base: u32) -> Vec<(usize, GdnSlotId)> {
    SNAPS.iter().map(|(p, s)| (*p, GdnSlotId(base + s))).collect()
}

fn entry(token_len: usize, blk: Vec<BlockId>, gdn: Vec<(usize, GdnSlotId)>) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta {
            kv_bytes: 10,
            gdn_bytes: if gdn.is_empty() { 0 } else { 1 },
            ..Default::default()
        },
        block_refs: vec![blk],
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

/// Take `n` refs (an owner: request, publish, finalize) on blocks and slots.
fn inc(l: &L, blk: &[BlockId], gdn: &[(usize, GdnSlotId)], n: i64) {
    let mut g = l.lock().unwrap();
    for b in blk {
        *g.blocks.entry(*b).or_default() += n;
    }
    for (_, s) in gdn {
        *g.gdn.entry(s.0).or_default() += n;
    }
}

/// The request drops its own refs (what the live session does at teardown).
fn request_release(l: &L, blk: &[BlockId], gdn: &[(usize, GdnSlotId)]) {
    inc(l, blk, gdn, -1);
}

fn assert_counts(l: &L, blk: &[BlockId], gdn: &[(usize, GdnSlotId)], want: i64, what: &str) {
    let g = l.lock().unwrap();
    for b in blk {
        assert_eq!(g.blocks.get(b).copied().unwrap_or(0), want, "{what}: block {b}");
    }
    for (_, s) in gdn {
        assert_eq!(g.gdn.get(&s.0).copied().unwrap_or(0), want, "{what}: slot {}", s.0);
    }
}

/// Hook release counts for the given ids must all equal `want`.
fn assert_released(l: &L, blk: &[BlockId], gdn: &[(usize, GdnSlotId)], want: u32, what: &str) {
    let g = l.lock().unwrap();
    for b in blk {
        assert_eq!(g.block_releases.get(b).copied().unwrap_or(0), want, "{what}: block {b} releases");
    }
    for (_, s) in gdn {
        assert_eq!(g.gdn_releases.get(&s.0).copied().unwrap_or(0), want, "{what}: slot {} releases", s.0);
    }
}

fn drain(tree: &RadixTree) {
    let mut n = 0;
    while tree.evict_one_lru(ResourceKind::AnyEvictable) {
        n += 1;
        assert!(n < 100, "evict loop did not terminate");
    }
}

fn assert_tree_clean(tree: &RadixTree) {
    let (_, active, _) = tree.walk_node_stats();
    assert_eq!(active, 0, "active_references");
    assert_eq!(tree.lock_ref_violations(), 0, "lock_ref_violations");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn publish_then_finalize_overwrite_balances_refs() {
    let (tree, l) = new_tree();
    let (blk, gdn) = (blocks(1000, BLOCKS), snaps(50));
    let toks = path(TOKENS);
    inc(&l, &blk, &gdn, 1); // request
    inc(&l, &blk, &gdn, 1); // publish
    tree.insert(&toks, entry(TOKENS, blk.clone(), gdn.clone()));
    assert_counts(&l, &blk, &gdn, 2, "after publish");

    inc(&l, &blk, &gdn, 1); // finalize takes its own refs
    tree.insert(&toks, entry(TOKENS, blk.clone(), gdn.clone()));
    assert_counts(&l, &blk, &gdn, 2, "after finalize overwrite");
    assert_released(&l, &blk, &gdn, 1, "published refs released once");

    request_release(&l, &blk, &gdn);
    drain(&tree);
    assert_counts(&l, &blk, &gdn, 0, "baseline");
    assert_released(&l, &blk, &gdn, 2, "published + finalize each released once");
    assert_tree_clean(&tree);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn reader_locked_during_overwrite_defers_release() {
    let (tree, l) = new_tree();
    let (blk, gdn) = (blocks(1000, BLOCKS), snaps(50));
    let toks = path(TOKENS);
    inc(&l, &blk, &gdn, 2); // request + publish
    tree.insert(&toks, entry(TOKENS, blk.clone(), gdn.clone()));

    let reader = tree.match_prefix_and_lock(&toks);
    assert!(reader.entry.is_some(), "reader must hit the published entry");
    inc(&l, &blk, &gdn, 1); // reader's own fork ref
    inc(&l, &blk, &gdn, 1); // finalize
    tree.insert(&toks, entry(TOKENS, blk.clone(), gdn.clone()));
    assert_released(&l, &blk, &gdn, 0, "no release while reader holds the lock");
    assert_counts(&l, &blk, &gdn, 4, "deferred");

    tree.unlock(&reader);
    assert_released(&l, &blk, &gdn, 1, "released once at last unlock");
    assert_counts(&l, &blk, &gdn, 3, "after unlock");
    // reader's fork ref + request drop
    request_release(&l, &blk, &gdn);
    request_release(&l, &blk, &gdn);
    drain(&tree);
    assert_counts(&l, &blk, &gdn, 0, "baseline");
    assert_released(&l, &blk, &gdn, 2, "published + finalize each released once");
    assert_tree_clean(&tree);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cancel_after_publish_entry_self_owned_evicts_to_baseline() {
    let (tree, l) = new_tree();
    let (blk, gdn) = (blocks(1000, BLOCKS), snaps(50));
    let toks = path(TOKENS);
    inc(&l, &blk, &gdn, 2); // request + publish
    tree.insert(&toks, entry(TOKENS, blk.clone(), gdn.clone()));
    // Cancel: no finalize; request releases its refs.
    request_release(&l, &blk, &gdn);
    assert_counts(&l, &blk, &gdn, 1, "self-owned");
    assert_released(&l, &blk, &gdn, 0, "nothing released by cancel");
    assert_tree_clean(&tree);
    drain(&tree);
    assert_counts(&l, &blk, &gdn, 0, "baseline");
    assert_released(&l, &blk, &gdn, 1, "published released once by eviction");
    assert_tree_clean(&tree);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn double_publish_same_path_no_leak() {
    let (tree, l) = new_tree();
    let (blk, gdn) = (blocks(1000, BLOCKS), snaps(50));
    let toks = path(TOKENS);
    inc(&l, &blk, &gdn, 1); // request
    for _ in 0..2 {
        inc(&l, &blk, &gdn, 1);
        tree.insert(&toks, entry(TOKENS, blk.clone(), gdn.clone()));
    }
    assert_counts(&l, &blk, &gdn, 2, "after second publish");
    assert_released(&l, &blk, &gdn, 1, "first publish released once");
    request_release(&l, &blk, &gdn);
    drain(&tree);
    assert_counts(&l, &blk, &gdn, 0, "baseline");
    assert_released(&l, &blk, &gdn, 2, "each publish released once");
    assert_tree_clean(&tree);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn finalize_longer_path_extends_published_node() {
    let (tree, l) = new_tree();
    let (pblk, pgdn) = (blocks(1000, BLOCKS), snaps(50));
    let (fblk, fgdn) = (blocks(5000, BLOCKS + 2), snaps(90));
    let toks = path(TOKENS + 100);
    inc(&l, &pblk, &pgdn, 2); // request + publish
    tree.insert(&toks[..TOKENS], entry(TOKENS, pblk.clone(), pgdn.clone()));
    inc(&l, &fblk, &fgdn, 2); // request + finalize
    tree.insert(&toks, entry(TOKENS + 100, fblk.clone(), fgdn.clone()));
    assert_released(&l, &pblk, &pgdn, 0, "extend releases nothing");
    assert_counts(&l, &pblk, &pgdn, 2, "published stays owned");
    let (nodes, _, _) = tree.walk_node_stats();
    assert!(nodes >= 2, "published node is now an internal node, got {nodes}");

    request_release(&l, &pblk, &pgdn);
    request_release(&l, &fblk, &fgdn);
    drain(&tree);
    assert_counts(&l, &pblk, &pgdn, 0, "published baseline");
    assert_counts(&l, &fblk, &fgdn, 0, "finalize baseline");
    assert_released(&l, &pblk, &pgdn, 1, "published released once");
    assert_released(&l, &fblk, &fgdn, 1, "finalize released once");
    assert_tree_clean(&tree);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn reader_split_then_finalize_overwrite_balances() {
    let (tree, l) = new_tree();
    let (blk, gdn) = (blocks(1000, BLOCKS), snaps(50));
    let toks = path(TOKENS);
    inc(&l, &blk, &gdn, 2); // A request + publish
    tree.insert(&toks, entry(TOKENS, blk.clone(), gdn.clone()));

    // B: unaligned 3936-token prefix match, then unlock, then own finalize
    // diverging at 3936 (splits A's node).
    let split_at = 3936;
    assert_ne!(split_at % 64, 0, "prefix is page-unaligned"); // 3936 = 61*64 + 32
    let b = tree.match_prefix_and_lock(&toks[..split_at]);
    tree.unlock(&b);
    let mut bt = toks[..split_at].to_vec();
    bt.extend((0..200u32).map(|i| 900_000 + i));
    let (bblk, bgdn) = (blocks(3000, 70), Vec::new());
    inc(&l, &bblk, &bgdn, 2);
    tree.insert(&bt, entry(bt.len(), bblk.clone(), bgdn.clone()));

    // C: same, different divergence.
    let c = tree.match_prefix_and_lock(&toks[..split_at]);
    tree.unlock(&c);
    let mut ct = toks[..split_at].to_vec();
    ct.extend((0..200u32).map(|i| 950_000 + i));
    let (cblk, cgdn) = (blocks(4000, 70), Vec::new());
    inc(&l, &cblk, &cgdn, 2);
    tree.insert(&ct, entry(ct.len(), cblk.clone(), cgdn.clone()));
    assert_released(&l, &blk, &gdn, 0, "splits release nothing of A");
    assert_counts(&l, &blk, &gdn, 2, "A intact after splits");

    // A's finalize: same-path overwrite on the (now split) suffix child.
    inc(&l, &blk, &gdn, 1);
    tree.insert(&toks, entry(TOKENS, blk.clone(), gdn.clone()));
    assert_released(&l, &blk, &gdn, 1, "A published released exactly once");
    assert_counts(&l, &blk, &gdn, 2, "after A overwrite");
    assert_tree_clean(&tree);

    request_release(&l, &blk, &gdn);
    request_release(&l, &bblk, &bgdn);
    request_release(&l, &cblk, &cgdn);
    drain(&tree);
    assert_counts(&l, &blk, &gdn, 0, "A baseline");
    assert_counts(&l, &bblk, &bgdn, 0, "B baseline");
    assert_counts(&l, &cblk, &cgdn, 0, "C baseline");
    assert_released(&l, &blk, &gdn, 2, "A published + finalize each once");
    assert_released(&l, &bblk, &bgdn, 1, "B once");
    assert_released(&l, &cblk, &cgdn, 1, "C once");
    assert_tree_clean(&tree);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gdn_strip_published_node_keeps_request_slots() {
    let (tree, l) = new_tree();
    let (blk, gdn) = (blocks(1000, BLOCKS), snaps(50));
    let toks = path(TOKENS);
    inc(&l, &blk, &gdn, 1); // request
    inc(&l, &blk, &gdn, 1); // publish
    tree.insert(&toks, entry(TOKENS, blk.clone(), gdn.clone()));

    assert!(
        tree.evict_one_lru(ResourceKind::GdnSlots),
        "GDN chain evictor must strip the published node"
    );
    {
        let g = l.lock().unwrap();
        for (_, s) in &gdn {
            assert_eq!(g.gdn.get(&s.0).copied(), Some(1), "request slot {} must stay live", s.0);
            assert_eq!(g.gdn_releases.get(&s.0).copied(), Some(1), "strip releases publish ref once");
        }
    }

    // Finalize: fresh entry with its own refs overwrites the stripped one.
    inc(&l, &blk, &gdn, 1);
    tree.insert(&toks, entry(TOKENS, blk.clone(), gdn.clone()));
    {
        let g = l.lock().unwrap();
        for (_, s) in &gdn {
            assert_eq!(g.gdn.get(&s.0).copied(), Some(2), "request + finalize");
            assert_eq!(g.gdn_releases.get(&s.0).copied(), Some(1), "no second release of published ref");
        }
    }
    request_release(&l, &blk, &gdn);
    drain(&tree);
    assert_counts(&l, &blk, &gdn, 0, "baseline");
    assert_released(&l, &blk, &gdn, 2, "published (strip) + finalize (evict) each once");
    assert_tree_clean(&tree);
}

// ---------------------------------------------------------------------------
// t39 / WP4: a forked leader publishes at prefill end while it holds the lock
// on its admission node (the parent entry). b01 fork-decode shape: page 64,
// parent entry 3081 tokens with snaps [1024, 2048, 3072].
// ---------------------------------------------------------------------------

const PARENT_LEN: usize = 3081;

fn s(v: &[(usize, u32)]) -> Vec<(usize, GdnSlotId)> {
    v.iter().map(|(p, id)| (*p, GdnSlotId(*id))).collect()
}

/// Insert the parent entry P = [0, 3081): blocks 100..149, slots 10/11/12.
/// Owner: the parent entry only.
fn insert_parent(tree: &RadixTree, l: &L) -> (Vec<BlockId>, Vec<(usize, GdnSlotId)>) {
    let (pblk, pgdn) = (blocks(100, 49), s(&[(1024, 10), (2048, 11), (3072, 12)]));
    inc(l, &pblk, &pgdn, 1);
    tree.insert(&path(PARENT_LEN), entry(PARENT_LEN, pblk.clone(), pgdn.clone()));
    (pblk, pgdn)
}

fn assert_ledger_baseline(l: &L, what: &str) {
    let g = l.lock().unwrap();
    for (b, n) in &g.blocks {
        assert_eq!(*n, 0, "{what}: block {b} not at baseline");
    }
    for (sl, n) in &g.gdn {
        assert_eq!(*n, 0, "{what}: slot {sl} not at baseline");
    }
}

/// Free count of a modelled pool: ids of the universe with no owner.
fn free_count(l: &L, blk: &[BlockId], gdn: &[(usize, GdnSlotId)]) -> usize {
    let g = l.lock().unwrap();
    blk.iter().filter(|b| g.blocks.get(b).copied().unwrap_or(0) == 0).count()
        + gdn.iter().filter(|(_, x)| g.gdn.get(&x.0).copied().unwrap_or(0) == 0).count()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn forked_publish_extends_locked_parent_seeded_rungs_balance() {
    let (tree, l) = new_tree();
    let (_pblk, pgdn) = insert_parent(&tree, &l);
    let toks = path(4636);

    // Leader: forks from P (matched 3081), holds the lock on P.
    let leader = tree.match_prefix_and_lock(&toks);
    assert_eq!(leader.matched_len, PARENT_LEN, "leader matches the parent entry");
    assert_eq!(leader.entry.as_ref().unwrap().token_len, PARENT_LEN);
    assert_eq!(leader.aligned_matched_len, 3072);
    let shared = blocks(100, 48); // matched_blocks of P
    assert_eq!(leader.matched_blocks[0], shared);
    let seeded = pgdn.clone(); // 1024, 2048, 3072 (all <= matched_len)
    let (nblk, ngdn) = (blocks(200, 25), s(&[(4096, 13)]));
    inc(&l, &shared, &seeded, 1); // request: seeded refs
    inc(&l, &nblk, &ngdn, 1); // request: own new blocks / snap
    assert_eq!(tree.walk_node_stats().1, 1, "only P locked before publish");

    // Prefill-end publish [0, 4636): +1 per kept block / snap.
    let mut pub_blk = shared.clone();
    pub_blk.extend(nblk.clone());
    let mut pub_gdn = seeded.clone();
    pub_gdn.extend(ngdn.clone());
    inc(&l, &pub_blk, &pub_gdn, 1);
    tree.insert(&toks, entry(4636, pub_blk.clone(), pub_gdn.clone()));
    assert_eq!(tree.walk_node_stats().1, 1, "P keeps lock_ref 1 across the publish");
    assert_counts(&l, &shared, &seeded, 3, "seeded rungs: parent + request + publish");
    assert_counts(&l, &nblk, &ngdn, 2, "new rungs: request + publish");
    assert_released(&l, &pub_blk, &pub_gdn, 0, "publish releases nothing");

    // Follower matches past 4096.
    let follower = tree.match_prefix_and_lock(&toks);
    assert!(follower.matched_len >= 4096, "follower matched {}", follower.matched_len);
    assert!(follower.aligned_matched_len >= 4096);
    tree.unlock(&follower);
    assert_eq!(tree.walk_node_stats().1, 1, "follower unlock leaves the leader lock");
    tree.unlock(&leader);
    assert_eq!(tree.walk_node_stats().1, 0, "leader unlock releases P");

    // Finalize: same-path insert releases the published refs exactly once.
    inc(&l, &pub_blk, &pub_gdn, 1);
    tree.insert(&toks, entry(4636, pub_blk.clone(), pub_gdn.clone()));
    assert_released(&l, &nblk, &ngdn, 1, "published new refs released once");
    assert_released(&l, &shared, &seeded, 1, "published seeded refs released once");
    assert_counts(&l, &shared, &seeded, 3, "parent + request + finalize");
    assert_counts(&l, &nblk, &ngdn, 2, "request + finalize");

    // Request release, then evict all.
    request_release(&l, &shared, &seeded);
    request_release(&l, &nblk, &ngdn);
    drain(&tree);
    assert_ledger_baseline(&l, "after evict all");
    assert_released(&l, &nblk, &ngdn, 2, "publish + finalize each once");
    assert_released(&l, &shared, &seeded, 3, "parent + publish + finalize each once");
    assert_tree_clean(&tree);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn forked_publish_splits_locked_parent_keeps_lock() {
    let (tree, l) = new_tree();
    insert_parent(&tree, &l);
    // Leader shares 3000 tokens with P (page-unaligned, inside P node), then diverges.
    let mut toks = path(3000);
    toks.extend((0..1636u32).map(|i| 700_000 + i));
    assert_eq!(toks.len(), 4636);
    assert_ne!(3000 % 64, 0);

    let leader = tree.match_prefix_and_lock(&toks);
    assert_eq!(leader.matched_len, 3000);
    assert_eq!(tree.walk_node_stats().1, 1, "P locked");
    let shared = blocks(100, 46); // 3000 / 64 = 46 aligned blocks
    let seeded = s(&[(1024, 10), (2048, 11)]); // pos <= matched_len
    let (nblk, ngdn) = (blocks(400, 27), s(&[(3072, 20), (4096, 21)]));
    inc(&l, &shared, &seeded, 1);
    inc(&l, &nblk, &ngdn, 1);
    let mut pub_blk = shared.clone();
    pub_blk.extend(nblk.clone());
    let mut pub_gdn = seeded.clone();
    pub_gdn.extend(ngdn.clone());
    inc(&l, &pub_blk, &pub_gdn, 1);
    tree.insert(&toks, entry(4636, pub_blk.clone(), pub_gdn.clone()));

    // P was split at 3000 while locked: the lock stays on the suffix (P node).
    assert_eq!(tree.walk_node_stats().1, 1, "lock survives the split");
    assert_eq!(tree.eviction_debug_stats().2, 1, "exactly one locked node");
    assert_counts(&l, &shared, &seeded, 3, "seeded: parent + request + publish");
    assert_counts(&l, &nblk, &ngdn, 2, "new: request + publish");
    assert_released(&l, &pub_blk, &pub_gdn, 0, "split releases nothing");

    tree.unlock(&leader);
    assert_eq!(tree.walk_node_stats().1, 0, "unlock releases the lock");
    request_release(&l, &shared, &seeded);
    request_release(&l, &nblk, &ngdn);
    drain(&tree);
    assert_ledger_baseline(&l, "after evict all");
    assert_released(&l, &nblk, &ngdn, 1, "published new refs released once");
    assert_released(&l, &shared, &seeded, 2, "parent + publish each once");
    assert_tree_clean(&tree);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn forked_publish_splits_locked_parent_at_lcp_b01_numbers() {
    let (tree, l) = new_tree();
    insert_parent(&tree, &l);
    // Leader prompt shares 2056 tokens with P (3081), then diverges; 4615 total.
    let mut toks = path(2056);
    toks.extend((0..2559u32).map(|i| 700_000 + i));
    assert_eq!(toks.len(), 4615);

    let leader = tree.match_prefix_and_lock(&toks);
    assert_eq!(leader.matched_len, 2056, "leader locks P at the LCP");
    let shared = blocks(100, 32); // 2056 / 64 = 32 aligned blocks
    let seeded = s(&[(1024, 10), (2048, 11)]);
    let (nblk, ngdn) = (blocks(300, 41), s(&[(3072, 20), (4096, 21)]));
    inc(&l, &shared, &seeded, 1); // request seeds slot@1024, slot@2048
    inc(&l, &nblk, &ngdn, 1);

    let mut pub_blk = shared.clone();
    pub_blk.extend(nblk.clone());
    let mut pub_gdn = seeded.clone();
    pub_gdn.extend(ngdn.clone());
    inc(&l, &pub_blk, &pub_gdn, 1);
    tree.insert(&toks, entry(4615, pub_blk.clone(), pub_gdn.clone()));

    assert_counts(&l, &shared, &seeded, 3, "seeded rungs: parent + request + publish");
    assert_counts(&l, &nblk, &ngdn, 2, "new rungs: request + publish");
    assert_eq!(tree.walk_node_stats().1, 1, "lock stays on P suffix node");
    // The [0, 2056) node is a tombstone: only the two real entries exist.
    assert_eq!(tree.eviction_debug_stats().0, 2, "mid node has no entry");
    let mut lens: Vec<usize> = tree.gdn_node_dump().iter().map(|d| d.0).collect();
    lens.sort_unstable();
    assert_eq!(lens, vec![PARENT_LEN, 4615], "no entry at token_len 2056");

    // P full prompt still resolves to P at snap 3072.
    let again = tree.match_prefix_and_lock(&path(PARENT_LEN));
    let e = again.entry.as_ref().expect("P resolves after the split");
    assert_eq!(e.token_len, PARENT_LEN);
    assert_eq!(again.matched_len, PARENT_LEN);
    let snap = e.gdn_slot_ids.iter().map(|(p, _)| *p).filter(|p| *p <= again.matched_len).max();
    assert_eq!(snap, Some(3072));
    tree.unlock(&again);

    // Finalize: same-path insert releases the published refs once.
    inc(&l, &pub_blk, &pub_gdn, 1);
    tree.insert(&toks, entry(4615, pub_blk.clone(), pub_gdn.clone()));
    assert_released(&l, &nblk, &ngdn, 1, "published new refs released once");
    assert_released(&l, &shared, &seeded, 1, "published seeded refs released once");
    // Finalize takes its own refs in this ledger model (as WP2 tests do), so
    // the count stays 3 (parent + request + finalize); the brief says 2.
    assert_counts(&l, &shared, &seeded, 3, "after finalize overwrite");

    tree.unlock(&leader);
    request_release(&l, &shared, &seeded);
    request_release(&l, &nblk, &ngdn);
    drain(&tree);
    assert_ledger_baseline(&l, "after evict all");
    assert_released(&l, &nblk, &ngdn, 2, "publish + finalize each once");
    assert_released(&l, &shared, &seeded, 3, "parent + publish + finalize each once");
    assert_tree_clean(&tree);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn forked_publish_same_path_overwrite_sibling_locked_balances() {
    const PATH_LEN: usize = 4096;
    let (tree, l) = new_tree();
    let (ablk, agdn) = (blocks(1000, 64), s(&[(1024, 50), (2048, 51), (3072, 52), (4096, 53)]));
    let (bblk, bgdn) = (blocks(2000, 64), s(&[(1024, 60), (2048, 61), (3072, 62), (4096, 63)]));
    let mut all_blk = ablk.clone();
    all_blk.extend(bblk.clone());
    let mut all_gdn = agdn.clone();
    all_gdn.extend(bgdn.clone());
    let free0 = free_count(&l, &all_blk, &all_gdn);
    assert_eq!(free0, 136);
    let toks = path(PATH_LEN);

    // Slot A publishes and locks its path.
    inc(&l, &ablk, &agdn, 1); // A publish
    tree.insert(&toks, entry(PATH_LEN, ablk.clone(), agdn.clone()));
    let a_lock = tree.match_prefix_and_lock(&toks);
    assert_eq!(a_lock.matched_len, PATH_LEN);
    inc(&l, &ablk, &agdn, 1); // A request ref (fork)

    // Slot B (no lock) inserts the same path with its own blocks / slots.
    inc(&l, &bblk, &bgdn, 1);
    tree.insert(&toks, entry(PATH_LEN, bblk.clone(), bgdn.clone()));
    assert_released(&l, &ablk, &agdn, 0, "no old release while A holds the lock");
    assert_counts(&l, &ablk, &agdn, 2, "old entry orphaned, deferred");
    assert_eq!(tree.walk_node_stats().1, 1, "A still holds the lock");

    tree.unlock(&a_lock);
    assert_released(&l, &ablk, &agdn, 1, "old FA blocks / slots released once at A unlock");
    assert_counts(&l, &ablk, &agdn, 1, "after A unlock");
    assert_released(&l, &bblk, &bgdn, 0, "B untouched");
    assert_eq!(tree.lock_ref_violations(), 0);

    request_release(&l, &ablk, &agdn);
    drain(&tree);
    assert_ledger_baseline(&l, "after evict all");
    assert_released(&l, &ablk, &agdn, 1, "A refs: no double dec_ref");
    assert_released(&l, &bblk, &bgdn, 1, "B released once by eviction");
    assert_eq!(free_count(&l, &all_blk, &all_gdn), free0, "pool free count back to baseline");
    assert_tree_clean(&tree);
}
