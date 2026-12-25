// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! G-NEW-Y breadth stress test: lock-order-inversion deadlock between
//! `split_node` (child-then-parent write locks, pre-fix) and this file's
//! read-only tree scanners (`collect_evictable_leaves` reached via
//! `evict_one_lru`, `walk_node_stats` reached via `metrics()`,
//! `eviction_debug_stats`, `gdn_node_dump` — all parent-then-child read
//! locks held across a recursive descent).
//!
//! Two-thread deadlock, no third thread required: thread A
//! (`insert` -> `split_node`) takes `write(child)` then blocks on
//! `write(parent)`; thread B (any scanner) takes `read(parent)` then blocks
//! on `read(child)` (queued behind A's pending writer). Neither backs off.
//!
//! The fix inverts `split_node` to acquire `parent.write()` FIRST, matching
//! every scanner's ancestor-first order — the whole file now uses one
//! consistent root->leaf node-lock order (see `RadixTree::split_node`'s doc
//! comment, INV-NODE-ORDER, in `laiath-cache/src/radix.rs`).
//!
//! This test drives all four affected read-paths concurrently against a
//! continuous stream of splits, plus `verify_inv_sync` once all workers have
//! stopped (that function has its own, unrelated lock-order caveat — G-NEW-X,
//! chain-then-node — documented on `verify_inv_sync` itself; it is safe here
//! specifically because it only runs after every worker thread has already
//! fully stopped touching the tree).
//!
//! WHAT THIS TEST IS: a probabilistic BREADTH guard. It is the only coverage
//! of the three diagnostic scanners (`metrics`, `eviction_debug_stats`,
//! `gdn_node_dump`), and it is what caught the SECONDARY hazard — the
//! `split_pos` OOB panic — which no deterministic test reproduces. It is
//! NOT the primary regression guard: real thread racing means a single
//! round can miss. The deterministic guard is
//! `radix::tests::split_node_does_not_deadlock_against_eviction_scan` in
//! `laiath-cache/src/radix.rs`, which forces the exact two-thread park
//! ordering with a held lock instead of hoping for it.
//!
//! WATCHDOG = NO PROGRESS, NOT A WALL-CLOCK BUDGET. Every splitter counts
//! its completed inserts; the round fails when an unfinished splitter's
//! count has not moved for `STALL` (20 s), or when no worker finishes for
//! `STALL` after the stop signal. A deadlock freezes the involved threads
//! for good (parked on the node locks), so it trips exactly as before; a
//! slow agent keeps the counters moving and does not. The failure message
//! prints every splitter's count and the total scan loops, so a CI failure
//! shows which of the two it was. The previous watchdog (all 4 splitters
//! done within 20 s of the round start) failed 3 of 5 runs on the 160-CPU
//! CI agent ("0/9 threads done") and 0 of 5 there with
//! the process limited to 8 CPUs: with the readers looping back-to-back on
//! that many cores, the writers can lose the root/upper-node locks to them
//! for seconds at a time (writer starvation; every node-lock acquisition in
//! these paths is root->leaf, so no lock-order cycle exists to deadlock on).
//!
//! READER PACING. Each scanner/walker sleeps `READER_PAUSE` between scans,
//! so a writer woken by the last reader's unlock finds the lock free before
//! the next scan grabs it. Production readers (eviction under pool
//! pressure, metrics scrapes) are not back-to-back loops.
//!
//! Sensitivity, measured against the pre-fix (child-then-parent) lock order
//! on an 8-CPU workstation with `READER_PAUSE` in place (re-measure if you
//! change `ROUNDS`/`SPLITTER_ITERS`/`READER_PAUSE`): ~25% catch per round
//! (10/40; ~60% per round without the pause), so `ROUNDS = 16` puts a
//! single `cargo test` invocation at ~99%. Both failure signatures were
//! observed pre-fix: the watchdog (deadlock) and a worker-thread OOB panic
//! in `split_node`.

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree, ResourceKind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

fn make_entry(token_len: usize, tag: BlockId) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta {
            kv_bytes: 10,
            ..Default::default()
        },
        block_refs: vec![vec![tag]],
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

const SPLITTER_ITERS: usize = 300;
/// No-progress bound: an unfinished splitter whose insert count has not
/// moved for this long (or, after the stop signal, no worker finishing for
/// this long) fails the round as deadlocked. Local rounds take ~0.1 s.
const STALL: Duration = Duration::from_secs(20);
/// Hard per-round ceiling for a live but pathologically slow agent, so the
/// suite cannot hang; it is reported as slow, not as a deadlock.
const CEILING: Duration = Duration::from_secs(600);
/// Pause between two scans of one reader thread (see READER PACING above).
const READER_PAUSE: Duration = Duration::from_micros(100);

/// Independent rounds, each on a FRESH tree. The inversion window is an
/// EARLY-window phenomenon (a splitter must be mid-split while a scanner is
/// mid-descent, which is most likely while the tree is still small and
/// splits are still dense), so per-run sensitivity is governed by how many
/// fresh starts we take — NOT by `SPLITTER_ITERS`. Measured against the
/// pre-fix (child-then-parent) code on this workstation: a single round
/// caught the bug in roughly half of runs, and raising `SPLITTER_ITERS`
/// 5x did NOT help (it made the tree saturate, so splits thinned out and
/// the catch rate went DOWN); adding rounds is what compounds. Measured
/// catch rate against the pre-fix code: 5/10 runs at 1 round, 10/10 at 6
/// without `READER_PAUSE`; ~25% per round with it, hence 16 rounds.
const ROUNDS: usize = 16;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn splitters_scanners_and_walkers_do_not_deadlock() {
    for round in 0..ROUNDS {
        stress_round(round);
    }
}

/// One independent round on a fresh tree: 4 splitter threads (bounded
/// iterations) against 2 `evict_one_lru` scanners + 3 diagnostic walkers
/// (unbounded, stopped by flag). Panics when the no-progress watchdog
/// trips, on any worker panic, or on a post-quiesce INV-SYNC violation.
fn stress_round(round: usize) {
    let tree = Arc::new(RadixTree::new());

    // Base shared prefix so splitter threads collide on overlapping edges.
    let base_prefix: Vec<u32> = (1u32..=32).collect();
    tree.insert(&base_prefix, make_entry(base_prefix.len(), 0));

    let panicked = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicUsize::new(0));
    // Completed inserts per splitter and total scan loops, read by the
    // no-progress watchdog below and printed when it trips.
    let progress: Arc<Vec<AtomicUsize>> = Arc::new((0..4).map(|_| AtomicUsize::new(0)).collect());
    let scans = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::new();

    // 4 splitter threads: insert paths that share `base_prefix` but diverge
    // mid-edge at varying depths, forcing `split_node` to fire repeatedly.
    for t in 0..4u32 {
        let tree = tree.clone();
        let done = done.clone();
        let panicked = panicked.clone();
        let base_prefix = base_prefix.clone();
        let progress = progress.clone();
        handles.push(thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                for i in 0..SPLITTER_ITERS {
                    let j = 1 + (i % (base_prefix.len() - 1)); // divergence depth
                    let mut path = base_prefix[..j].to_vec();
                    path.push(900 + t * 1000 + (i as u32));
                    let tag = (t * 100_000 + i as u32) as BlockId;
                    tree.insert(&path, make_entry(path.len(), tag));
                    progress[t as usize].fetch_add(1, Ordering::SeqCst);
                }
            }));
            if result.is_err() {
                panicked.store(true, Ordering::SeqCst);
            }
            done.fetch_add(1, Ordering::SeqCst);
        }));
    }

    // 2 scanner threads: eviction path (production regime).
    for _ in 0..2 {
        let tree = tree.clone();
        let done = done.clone();
        let panicked = panicked.clone();
        let stop = stop.clone();
        let scans = scans.clone();
        handles.push(thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                while !stop.load(Ordering::Relaxed) {
                    tree.evict_one_lru(ResourceKind::FaBlocks);
                    scans.fetch_add(1, Ordering::Relaxed);
                    thread::sleep(READER_PAUSE);
                }
            }));
            if result.is_err() {
                panicked.store(true, Ordering::SeqCst);
            }
            done.fetch_add(1, Ordering::SeqCst);
        }));
    }

    // 3 walker threads: the three other diagnostic/read-only scan paths.
    {
        let tree = tree.clone();
        let done = done.clone();
        let panicked = panicked.clone();
        let stop = stop.clone();
        let scans = scans.clone();
        handles.push(thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                while !stop.load(Ordering::Relaxed) {
                    let _ = tree.metrics();
                    scans.fetch_add(1, Ordering::Relaxed);
                    thread::sleep(READER_PAUSE);
                }
            }));
            if result.is_err() {
                panicked.store(true, Ordering::SeqCst);
            }
            done.fetch_add(1, Ordering::SeqCst);
        }));
    }
    {
        let tree = tree.clone();
        let done = done.clone();
        let panicked = panicked.clone();
        let stop = stop.clone();
        let scans = scans.clone();
        handles.push(thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                while !stop.load(Ordering::Relaxed) {
                    let _ = tree.eviction_debug_stats();
                    scans.fetch_add(1, Ordering::Relaxed);
                    thread::sleep(READER_PAUSE);
                }
            }));
            if result.is_err() {
                panicked.store(true, Ordering::SeqCst);
            }
            done.fetch_add(1, Ordering::SeqCst);
        }));
    }
    {
        let tree = tree.clone();
        let done = done.clone();
        let panicked = panicked.clone();
        let stop = stop.clone();
        let scans = scans.clone();
        handles.push(thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                while !stop.load(Ordering::Relaxed) {
                    let _ = tree.gdn_node_dump();
                    scans.fetch_add(1, Ordering::Relaxed);
                    thread::sleep(READER_PAUSE);
                }
            }));
            if result.is_err() {
                panicked.store(true, Ordering::SeqCst);
            }
            done.fetch_add(1, Ordering::SeqCst);
        }));
    }

    // Splitter threads run a fixed iteration count; once all 4 are done,
    // signal the unbounded scanner/walker threads to stop. Watchdog: an
    // unfinished splitter whose insert count has not moved for `STALL` is
    // reported as deadlocked (see WATCHDOG in the module doc).
    let start = Instant::now();
    let counts = || -> Vec<usize> { progress.iter().map(|p| p.load(Ordering::SeqCst)).collect() };
    let mut last = counts();
    let mut last_change = vec![start; last.len()];
    loop {
        if done.load(Ordering::SeqCst) >= 4 {
            stop.store(true, Ordering::SeqCst);
            break;
        }
        let now = Instant::now();
        let cur = counts();
        for t in 0..cur.len() {
            if cur[t] != last[t] {
                last[t] = cur[t];
                last_change[t] = now;
            } else if cur[t] < SPLITTER_ITERS && now.duration_since(last_change[t]) > STALL {
                panic!(
                    "G-NEW-Y regression (round {round}): splitter {t} made no progress \
                     for {STALL:?} (likely deadlocked: split_node vs. a read-only tree \
                     scanner) — splitter inserts {cur:?}/{SPLITTER_ITERS}, scan loops {}, \
                     {}/9 threads done, {:.1}s into the round",
                    scans.load(Ordering::SeqCst),
                    done.load(Ordering::SeqCst),
                    start.elapsed().as_secs_f64()
                );
            }
        }
        if start.elapsed() > CEILING {
            panic!(
                "round {round}: splitters still progressing but not done within \
                 {CEILING:?} (slow agent, not a stall) — splitter inserts \
                 {cur:?}/{SPLITTER_ITERS}, scan loops {}",
                scans.load(Ordering::SeqCst)
            );
        }
        thread::sleep(Duration::from_millis(10));
    }

    // Now wait (no blocking join()) for all 9 threads to report done. After
    // the stop signal each reader finishes at most its current scan, so the
    // done count must move within `STALL`.
    let mut last_done = done.load(Ordering::SeqCst);
    let mut last_done_change = Instant::now();
    loop {
        let d = done.load(Ordering::SeqCst);
        if d == 9 {
            break;
        }
        if d != last_done {
            last_done = d;
            last_done_change = Instant::now();
        } else if last_done_change.elapsed() > STALL {
            panic!(
                "G-NEW-Y regression (round {round}): {d}/9 threads done and none \
                 finished for {STALL:?} after the stop signal (likely deadlocked: \
                 split_node vs. a read-only tree scanner) — splitter inserts \
                 {:?}/{SPLITTER_ITERS}, scan loops {}",
                counts(),
                scans.load(Ordering::SeqCst)
            );
        }
        thread::sleep(Duration::from_millis(10));
    }

    // All 9 threads confirmed done via the watchdog above — join is now
    // near-instant, just to propagate any panic payloads / clean up.
    for h in handles {
        let _ = h.join();
    }

    assert!(
        !panicked.load(Ordering::SeqCst),
        "round {round}: a worker thread panicked (see stderr above) — this \
         also covers the secondary split_pos OOB-panic hazard the G-NEW-Y \
         fix closes (pre-fix this fired as \"index out of bounds: the len \
         is 0 but the index is 0\" at split_node's `suffix_tokens[0]`)"
    );

    // Safe only because every worker thread above is already confirmed
    // fully stopped (via the watchdog, not join-then-trust) — verify_inv_sync
    // has its own unrelated lock-order caveat (G-NEW-X) that requires a
    // quiescent tree.
    let result = tree.verify_inv_sync();
    assert!(
        result.is_ok(),
        "round {round}: verify_inv_sync failed after concurrent \
         split/evict/scan stress: {result:?}"
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
